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

use crate::ast::ItemKind;
use crate::ids::DefId;
use crate::infer::{LoopOwner, LoopSite, Typed, WrittenKey};
use crate::resolve::{DefKind, LoadedModule, Resolved, ValueRef, DEFAULT_PREFIX, STD_MODULE};
use crate::span::{SourceId, SourceMap};
use crate::types::{Ty, DIVERGE};

use graph::{Graph, QId, SeedInfo, SeedKind, StampBfs, SummaryOrigin};
use judge::{judge_owner, Objection};
use qty::{zonk_ty, zonk_tys, QTy};
use summary::{apply_summary, solve_summary, solve_summary_edges, Summary};
use walk::{
    prepare_callable, BodyWalker, CallableId, CallableSpec, GroupState, PreparedCallable, Returns,
    SpecBody, SpecParam,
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

/// Whether a loaded module belongs to the standard library (the prelude or one
/// of the embedded `std` modules) and is read by declaration rather than
/// walked.
pub fn is_library_module(m: &LoadedModule) -> bool {
    m.origin.package.as_deref() == Some(STD_MODULE) && !m.origin.is_dep
}

/// Whether top-level definition `d` belongs to a standard-library module.
pub fn is_library_def(r: &Resolved, d: DefId) -> bool {
    is_library_module(&r.modules[r.def(d).module])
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
    let lib_sources: HashSet<SourceId> = r
        .modules
        .iter()
        .filter(|m| is_library_module(m))
        .map(|m| m.source)
        .collect();
    let mut loop_sites_by_owner: HashMap<LoopOwner, Vec<&LoopSite>> = HashMap::new();
    let mut user_seed_sites: Vec<(LoopOwner, usize)> = Vec::new();
    for site in &t.loop_sites {
        let is_seed = SeedKind::from_loop_kind(site.kind).is_some();
        let is_user = !lib_sources.contains(&site.source);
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

    // Check every non-library top-level definition is handled.
    let mut user_fns: HashSet<DefId> = HashSet::new();
    for def in &r.defs {
        if is_library_module(&r.modules[def.module]) {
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
            DefKind::Type => {
                let has_invariant = match &r.item(def.id).kind {
                    ItemKind::Type(td) => !td.invariants.is_empty(),
                    ItemKind::Struct(sd) => !sd.invariants.is_empty(),
                    _ => false,
                };
                if has_invariant {
                    out.unsupported.push(Unsupported::new("type_invariant", line));
                }
            }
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
    let mut summaries: HashMap<ValueRef, Summary> = HashMap::new();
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

    out.objections.sort_by(|a, b| {
        (a.owner_source, a.owner_span.start, a.owner_span.end, a.owner_name.as_str()).cmp(&(
            b.owner_source,
            b.owner_span.start,
            b.owner_span.end,
            b.owner_name.as_str(),
        ))
    });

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
    summaries: &mut HashMap<ValueRef, Summary>,
    out: &mut CheckResult,
) {
    let mut g = Graph::new();
    let mut group = GroupState::new();
    let empty_gen = HashMap::new();
    let mut top_entries: Vec<(DefId, CallableId, CallableSpec<'_>, PreparedCallable)> =
        Vec::with_capacity(members.len());

    // Pass 1: prepare and register each top-level member of the group.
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
        let body_fty = zonk_ty(t, &body_fty);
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
        let boundary_pub = di.is_pub || di.vis.is_pkg_visible();
        let implicit_seed = (!is_total && boundary_pub).then_some(SeedInfo {
            kind: SeedKind::PubFn,
            source: di.source,
            span: f.name_span,
        });

        let spec = CallableSpec {
            origin: SummaryOrigin::Def(d),
            name: &f.name,
            name_span: f.name_span,
            source: di.source,
            params: f.params.iter().map(SpecParam::Decl).collect(),
            body: SpecBody::Block(&f.body),
            param_tys,
            ret_ty,
            ret_written: f.ret.as_ref().map(|te| (WrittenKey::FnRet(f.id), te.span())),
            row_written: f.row.as_ref().map(|rw| (WrittenKey::FnRow(f.id), rw.span)),
            is_total,
            implicit_seed,
            loop_owner: Some(LoopOwner::Def(d)),
            own_params,
            next_param_idx: sc.kinds.len() as u32,
            capture_mark: 2,
            returns: Returns::Own,
        };
        let prep = match prepare_callable(
            &spec,
            &empty_gen,
            r,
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
        let cid = group.register_callable(&spec, &prep, None, HashSet::new(), &t.param_flow);
        group.scc_defs.insert(d, cid);
        top_entries.push((d, cid, spec, prep));
    }

    // Pass 2: walk every member's body once, recording nested callables and uses.
    for &(_, cid, ref spec, ref prep) in &top_entries {
        let mut walker = BodyWalker {
            r,
            t,
            sources,
            source: spec.source,
            summaries,
            group: &mut group,
            loop_sites_by_owner,
            visited_owners,
            g: &mut g,
            current_callable: None,
            current_handed_in: HashSet::new(),
            active_local_fns: HashMap::new(),
            gen_map: HashMap::new(),
            next_param_idx: 0,
            ambient: QId::FINISHES,
            ret_target: QTy::Plain,
            must_finish: prep.must_finish,
            env: HashMap::new(),
            let_fn_bindings: HashMap::new(),
            ctor_field_index: HashMap::new(),
            unsupported: &mut out.unsupported,
        };
        walker.walk_callable_body(cid, spec, prep);
        if !out.unsupported.is_empty() {
            return;
        }
    }

    // Precompute nested sinks per callable and uses indexed by callee.
    let n_callables = group.callables.len();
    let mut nested_sinks: Vec<Vec<QId>> = vec![Vec::new(); n_callables];
    for rec in &group.callables {
        let mut cur = Some(rec.id);
        while let Some(cid) = cur {
            nested_sinks[cid.0].push(rec.sink);
            cur = group.callables[cid.0].parent;
        }
    }
    let mut uses_by_callee: Vec<Vec<usize>> = vec![Vec::new(); n_callables];
    for (idx, u) in group.uses.iter().enumerate() {
        uses_by_callee[u.callee.0].push(idx);
    }
    let any_local_used = group.callables.iter().any(|c| c.has_use && c.mark > 2);

    // Pass 3: iteratively recompute summaries and apply them to recorded uses
    // until no new edge is added.
    let mut scratch = StampBfs::new(g.len() as usize);
    loop {
        let may_loop_bfs = g.bfs_from(QId::MAY_LOOP);
        let rev = any_local_used.then(|| g.reverse_adj());
        let mut changed = false;
        for rec in &group.callables {
            if !rec.has_use {
                continue;
            }
            let solved = solve_summary_edges(
                rec.origin,
                &rec.slots,
                rec.own,
                rec.is_total,
                &rec.handed_in,
                &nested_sinks[rec.id.0],
                rec.mark,
                &may_loop_bfs,
                rev.as_deref(),
                &g,
                &mut scratch,
            );
            for &use_idx in &uses_by_callee[rec.id.0] {
                let u = &group.uses[use_idx];
                changed |= apply_summary(&solved, &u.fresh_slots, u.sink, u.span, &mut g);
            }
        }
        if !changed {
            break;
        }
    }

    // Pass 4: judge every callable once on the finished graph, then save the
    // finalized summaries of the top-level members for later groups.
    let final_bfs = g.bfs_from(QId::MAY_LOOP);
    for rec in &group.callables {
        let targets: &[QId] = if rec.is_total {
            &[rec.own, rec.sink]
        } else {
            &[rec.sink]
        };
        if let Some(obj) = judge_owner(
            &final_bfs,
            targets,
            &rec.name,
            rec.source,
            rec.name_span,
            sources,
        ) {
            out.objections.push(obj);
        }
    }

    for &(d, cid, _, _) in &top_entries {
        let rec = &group.callables[cid.0];
        let summary = solve_summary(
            rec.origin,
            rec.interface.clone(),
            rec.own_params.clone(),
            rec.slots.clone(),
            rec.own,
            rec.is_total,
            &rec.handed_in,
            &nested_sinks[rec.id.0],
            rec.mark,
            &final_bfs,
            None,
            &g,
            &mut scratch,
        );
        summaries.insert(ValueRef::Def(d), summary);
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
        || t.for_items.values().any(|ty| ty_has_div(&zonk_ty(t, ty)))
        || t.method_schemes.values().any(|s| ty_has_div(&s.ty))
        || t.builtin_schemes.iter().any(|s| ty_has_div(&s.ty))
        || t.op_schemes.iter().any(|s| ty_has_div(&s.ty))
        || t.ctor_schemes.iter().any(|s| ty_has_div(&s.ty))
        || t.impl_heads.values().any(|s| ty_has_div(&s.ty))
        || t.with_info.values().any(|(cb, ret)| ty_has_div(cb) || ty_has_div(ret))
}
