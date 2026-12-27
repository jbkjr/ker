//! Post-inference termination pass for functions and closures.
//!
//! Reads `Resolved` and `Typed` (including recorded written types and loop
//! sites) without mutating either.

pub mod graph;
pub mod judge;
pub mod qty;
pub mod sub;
pub mod summary;
pub mod walk;

use std::collections::{HashMap, HashSet};

use crate::ids::DefId;
use crate::infer::{LoopOwner, LoopSite, Typed, WrittenKey};
use crate::resolve::{DefKind, Resolved, DEFAULT_PREFIX};
use crate::span::{SourceId, SourceMap};
use crate::types::{Ty, DIVERGE};

use graph::{Graph, QId, SeedInfo, SeedKind, SummaryOrigin};
use judge::Objection;
use qty::{zonk_ty, zonk_tys, QTy};
use summary::{solve_summary, Summary};
use walk::{
    is_closed_total_fn, judge_and_close_callable, prepare_callable, BodyWalker, CallableSpec,
    PreparedCallable,
};

/// A language construct that the termination pass does not yet have a rule for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unsupported {
    pub kind: &'static str,
    pub line: usize,
}

impl Unsupported {
    pub fn new(kind: &'static str, line: usize) -> Self {
        Self { kind, line }
    }
}

/// Verdict of the termination pass on a checked program.
#[derive(Clone, Debug, Default)]
pub struct CheckResult {
    pub objections: Vec<Objection>,
    pub unsupported: Vec<Unsupported>,
}

impl CheckResult {
    pub fn is_unsupported(&self) -> bool {
        !self.unsupported.is_empty()
    }

    pub fn is_accepted(&self) -> bool {
        self.unsupported.is_empty() && self.objections.is_empty()
    }
}

/// Run the termination pass on a type-checked program.
///
/// When `labels_off` is true, verifies that no `Diverge` label survives in
/// `Typed`'s final tables (reporting `leftover_diverge` if one does).
pub fn check(r: &Resolved, t: &Typed, sources: &SourceMap, labels_off: bool) -> CheckResult {
    let mut out = CheckResult::default();

    if labels_off && any_diverge_label_in_typed(t) {
        out.unsupported.push(Unsupported::new("leftover_diverge", 0));
        return out;
    }

    // Index recorded loop sites by innermost enclosing callable, rejecting any
    // seed-kind loop site in a user file that lacks an owner.
    let std_sources: HashSet<SourceId> = r
        .modules
        .iter()
        .filter(|m| m.is_std())
        .map(|m| m.source)
        .collect();
    let mut loop_sites_by_owner: HashMap<LoopOwner, Vec<&LoopSite>> = HashMap::new();
    let mut user_seed_sites: Vec<(LoopOwner, usize)> = Vec::new();
    for site in &t.loop_sites {
        let is_seed = SeedKind::from_loop_kind(site.kind).is_some();
        let is_user = !std_sources.contains(&site.source);
        match site.owner {
            Some(owner) => {
                loop_sites_by_owner.entry(owner).or_default().push(site);
                if is_seed && is_user {
                    let line = sources.get(site.source).line_col(site.span.start).line;
                    user_seed_sites.push((owner, line));
                }
            }
            None if is_seed && is_user => {
                let line = sources.get(site.source).line_col(site.span.start).line;
                out.unsupported.push(Unsupported::new("loop_site_no_owner", line));
            }
            None => {}
        }
    }

    // Check every non-std top-level definition is handled.
    let mut user_fns: HashSet<DefId> = HashSet::new();
    for def in &r.defs {
        if def.is_std {
            continue;
        }
        let line = sources.get(def.source).line_col(def.span.start).line;
        match def.kind {
            DefKind::Fn => {
                if def.name.starts_with(DEFAULT_PREFIX) {
                    out.unsupported.push(Unsupported::new("default_param", line));
                    continue;
                }
                let Some(f) = r.fn_decl(def.id) else {
                    out.unsupported.push(Unsupported::new("missing_fn_decl", line));
                    continue;
                };
                if f.ext.is_some() {
                    out.unsupported.push(Unsupported::new("extern_fn", line));
                    continue;
                }
                if !f.contracts.is_empty() {
                    out.unsupported.push(Unsupported::new("contract", line));
                    continue;
                }
                user_fns.insert(def.id);
            }
            // Type and row aliases are already expanded into `Typed.written_*`.
            DefKind::Alias => {}
            DefKind::Type => out.unsupported.push(Unsupported::new("type_decl", line)),
            DefKind::Effect => out.unsupported.push(Unsupported::new("effect_decl", line)),
            DefKind::Trait => out.unsupported.push(Unsupported::new("trait_decl", line)),
            DefKind::Impl => out.unsupported.push(Unsupported::new("impl_decl", line)),
            DefKind::ImplMethod => out.unsupported.push(Unsupported::new("impl_method", line)),
            DefKind::Let => out.unsupported.push(Unsupported::new("top_level_let", line)),
            DefKind::Test => out.unsupported.push(Unsupported::new("test_decl", line)),
            DefKind::Prop => out.unsupported.push(Unsupported::new("prop_decl", line)),
        }
    }

    if !out.unsupported.is_empty() {
        return out;
    }

    // Walk SCCs of the final call graph in dependency order (callees first).
    let mut summaries: HashMap<DefId, Summary> = HashMap::new();
    let mut visited_owners: HashSet<LoopOwner> = HashSet::new();
    for scc in &r.graph_with_dispatch().sccs {
        let members: Vec<DefId> = scc.iter().copied().filter(|d| user_fns.contains(d)).collect();
        if members.is_empty() {
            continue;
        }
        analyze_scc(
            r,
            t,
            sources,
            &members,
            &loop_sites_by_owner,
            &mut visited_owners,
            &mut summaries,
            &mut out,
        );
        if !out.unsupported.is_empty() {
            return out;
        }
    }

    for (owner, line) in user_seed_sites {
        if !visited_owners.contains(&owner) {
            out.unsupported.push(Unsupported::new("loop_site_unvisited_owner", line));
        }
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn analyze_scc(
    r: &Resolved,
    t: &Typed,
    sources: &SourceMap,
    members: &[DefId],
    loop_sites_by_owner: &HashMap<LoopOwner, Vec<&LoopSite>>,
    visited_owners: &mut HashSet<LoopOwner>,
    summaries: &mut HashMap<DefId, Summary>,
    out: &mut CheckResult,
) {
    let mut g = Graph::new();
    let empty_gen = HashMap::new();
    let mut specs: Vec<(DefId, CallableSpec<'_>)> = Vec::with_capacity(members.len());
    let mut scc_sigs: HashMap<DefId, PreparedCallable> = HashMap::with_capacity(members.len());

    // Pass 1: build the descriptor and qualified interface for each member.
    for &d in members {
        let di = r.def(d);
        let f = r.fn_decl(d).expect("user fn has FnDecl");
        let Some(sc) = t.schemes.get(&d) else {
            let line = sources.get(di.source).line_col(f.name_span.start).line;
            out.unsupported.push(Unsupported::new("missing_scheme", line));
            return;
        };

        let gvs: Vec<Ty> = t
            .generic_vars
            .get(&d)
            .map(|vs| zonk_tys(t, vs))
            .unwrap_or_default();
        let body_fty = if gvs.is_empty() { sc.ty.clone() } else { sc.ty.instantiate(&gvs) };
        let (param_tys, ret_ty) = match body_fty {
            Ty::Fn(ps, rt, _) => (ps, *rt),
            _ => {
                let line = sources.get(di.source).line_col(f.name_span.start).line;
                out.unsupported.push(Unsupported::new("non_fn_scheme", line));
                return;
            }
        };

        let own_params = sc
            .kinds
            .iter()
            .enumerate()
            .map(|(i, &k)| (gvs.get(i).cloned(), i as u32, k))
            .collect();
        let is_total = r.must_finish(f).is_some();
        let is_closed = is_closed_total_fn(r, t, f);
        let boundary_pub = di.is_pub || di.vis.is_pkg_visible();
        let implicit_seed = (!is_total && boundary_pub).then_some(SeedInfo {
            kind: SeedKind::PubFn,
            source: di.source,
            span: f.name_span,
        });

        let spec = CallableSpec {
            origin: Some(SummaryOrigin::Def(d)),
            name: &f.name,
            name_span: f.name_span,
            source: di.source,
            params: &f.params,
            body: &f.body,
            param_tys,
            ret_ty,
            ret_written: f.ret.as_ref().map(|te| (WrittenKey::FnRet(f.id), te.span())),
            row_written: f.row.as_ref().map(|rw| (WrittenKey::FnRow(f.id), rw.span)),
            is_total,
            is_closed,
            implicit_seed,
            loop_owner: LoopOwner::Def(d),
            own_params,
            next_param_idx: sc.kinds.len() as u32,
            capture_mark: 2,
            self_binder: None,
        };
        let prep = match prepare_callable(
            &spec,
            &empty_gen,
            t,
            sources,
            loop_sites_by_owner,
            visited_owners,
            &mut g,
        ) {
            Ok(p) => p,
            Err(u) => {
                out.unsupported.push(u);
                return;
            }
        };
        scc_sigs.insert(d, prep);
        specs.push((d, spec));
    }

    // Pass 2: walk every member's body in the shared SCC graph.
    for &(d, ref spec) in &specs {
        let prep = &scc_sigs[&d];
        let mut walker = BodyWalker {
            r,
            t,
            sources,
            source: spec.source,
            summaries,
            scc_sigs: &scc_sigs,
            loop_sites_by_owner,
            visited_owners,
            g: &mut g,
            gen_map: HashMap::new(),
            next_param_idx: 0,
            ambient: QId::FINISHES,
            ret_target: QTy::Plain,
            must_finish: prep.must_finish,
            env: HashMap::new(),
            local_summaries: HashMap::new(),
            let_fn_aliases: HashMap::new(),
            objections: &mut out.objections,
            unsupported: &mut out.unsupported,
        };
        walker.walk_callable_body(spec, prep);
        if !out.unsupported.is_empty() {
            return;
        }
    }

    // Pass 3: judge each member and wire closed-owner edges for accepted ones.
    let may_loop_bfs = g.bfs_from(QId::MAY_LOOP);
    let mut refused: HashSet<DefId> = HashSet::new();
    for &(d, ref spec) in &specs {
        let prep = &scc_sigs[&d];
        if judge_and_close_callable(spec, prep, &may_loop_bfs, sources, &mut g, &mut out.objections)
        {
            refused.insert(d);
        }
    }

    // Pass 4: extract solved summaries for every member of the SCC.
    let active_sinks: Vec<QId> = members
        .iter()
        .filter(|d| !refused.contains(d))
        .map(|d| scc_sigs[d].must_finish)
        .collect();
    for &d in members {
        let prep = &scc_sigs[&d];
        let summary = solve_summary(
            SummaryOrigin::Def(d),
            prep.interface.clone(),
            prep.own_params.clone(),
            prep.own,
            &active_sinks,
            prep.mark,
            refused.contains(&d),
            &may_loop_bfs,
            &g,
        );
        summaries.insert(d, summary);
    }
}

/// Check that no `Diverge` label remains anywhere in `Typed` when running with
/// `labels_off`.
pub fn any_diverge_label_in_typed(t: &Typed) -> bool {
    fn ty_has_div(ty: &Ty) -> bool {
        let mut found = false;
        ty.walk(&mut |x| {
            if let Ty::RowExt(l, _, _) = x {
                if crate::types::label_base(l).0 == DIVERGE {
                    found = true;
                }
            }
        });
        found
    }
    t.schemes.values().any(|s| ty_has_div(&s.ty))
        || t.expr_types.values().any(ty_has_div)
        || t.binder_types.values().any(ty_has_div)
        || t.pat_types.values().any(ty_has_div)
        || t.fn_rows.values().any(ty_has_div)
        || t.insts.values().any(|i| ty_has_div(&i.ty) || i.args.iter().any(ty_has_div))
        || t.extra_inst_args.values().any(|args| args.iter().any(|a| ty_has_div(&zonk_ty(t, a))))
        || t.local_insts.values().any(|args| args.iter().any(|a| ty_has_div(&zonk_ty(t, a))))
        || t.method_schemes.values().any(|s| ty_has_div(&s.ty))
        || t.builtin_schemes.iter().any(|s| ty_has_div(&s.ty))
        || t.op_schemes.iter().any(|s| ty_has_div(&s.ty))
        || t.ctor_schemes.iter().any(|s| ty_has_div(&s.ty))
        || t.impl_heads.values().any(|s| ty_has_div(&s.ty))
}
