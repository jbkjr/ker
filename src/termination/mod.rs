//! Post-inference termination pass for functions and closures.
//!
//! Reads `Resolved` and `Typed` (including recorded written types and loop
//! sites) without mutating either.

pub mod explain;
pub mod goals;
pub mod graph;
pub mod id_ty;
pub mod judge;
pub mod qty;
pub mod solve;
pub mod sub;
pub mod summary;
pub mod walk;

use std::cmp::Reverse;
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::rc::Rc;

/// Hash map with a fixed, unseeded hasher so table growth and slot reuse after
/// removals depend only on the input program, keeping byte counts identical
/// across runs of the same binary on the same file.
///
/// Only maps and sets that remove entries and are keyed solely by compiler-assigned
/// ids (`NodeId`, `CallableId`, `EffectId`, a `Gen` index, or a callable index)
/// may use this fixed hasher. Any map or set whose key contains a `Ty`, a
/// program-written `String`/`&str`, or anything built from them must keep the
/// standard seeded `HashMap`/`HashSet` and never remove entries (growing strictly
/// by entry count), or use `BTreeMap`/`BTreeSet`.
pub(crate) type DetHashMap<K, V> = HashMap<K, V, BuildHasherDefault<DefaultHasher>>;

/// Hash set with a fixed, unseeded hasher; follows the same key and removal
/// discipline as [`DetHashMap`].
pub(crate) type DetHashSet<T> = HashSet<T, BuildHasherDefault<DefaultHasher>>;

use crate::ast::{Block, FnDecl, Invariant, ItemKind, LetDecl, NodeId, OpSig, PropDecl, TestDecl};
use crate::ids::{DefId, TraitId, TypeId};
use crate::infer::{
    answer, effect_law_eq_impls, Answer, By, HandlerPart, LoopOwner, LoopSite, Typed, WhereKey,
    WrittenArg, WrittenKey, WrittenRow, WrittenTy,
};
use crate::resolve::{
    law_of, type_invariants, DefKind, ImplInfo, LoadedModule, MustFinish, Resolved, TraitInfo,
    ValueRef, STD_MODULE,
};
use crate::span::{SourceId, SourceMap, Span};
use crate::types::{label_base, Kind, Pred, Scheme, Subst, Ty, TyCon, DIVERGE};

use explain::{Explainer, PendingWay};
use goals::{
    check_proof_nets, eq_ty, impl_clause, meet_goals, read_builtin_assoc, read_impl_assoc,
    read_impl_head, scheme_goals, scheme_scope_bounds, BoundFrame, Clause, Goal, GoalState,
    SchemeGoals,
};
use graph::{Budget, EdgeWhy, Graph, LoopReach, QId, SeedInfo, SeedKind, SummaryOrigin};
use judge::{judge_owner, judge_owner_with_target, Objection, OwnerKind, Step};
use qty::{
    identity, is_ignored_effect_label, qualify_args, zonk_ty, zonk_tys, ArgsOf, ELabel, ERow, QArg,
    QArgs, QRow, QTy, QualCtx,
};
use solve::{close_group, NestedSinks, Solved};
use summary::{
    build_extern_fn_summary_solved, init_decl_params, instantiate_summary, read_method_decl,
    solve_summary, Summary,
};
use walk::{
    owner_is_closed, prepare_callable, BodyWalker, CallableId, CallableSpec, GroupState,
    PreparedCallable, Returns, SpecBody, SpecParam, SpecParamTypes, SpecRow,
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
    /// Shortest expanded way for each objection in [`Self::objections`], in
    /// the same order; populated only when explanation is requested.
    pub ways: Vec<Vec<Step>>,
}

impl CheckResult {
    pub fn is_unsupported(&self) -> bool {
        !self.unsupported.is_empty()
    }

    pub fn is_accepted(&self) -> bool {
        self.unsupported.is_empty() && self.objections.is_empty()
    }
}

/// Allocation units allowed per type node recorded by inference (all loaded
/// modules, the library included).
pub const UNITS_PER_TYPE_NODE: u64 = 8;

/// Peak live bytes above start allowed per type node recorded by inference.
pub const BYTES_LIVE_PER_TYPE_NODE: u64 = 512;

/// Cumulative bytes requested allowed per type node recorded by inference.
pub const BYTES_REQUESTED_PER_TYPE_NODE: u64 = 4_096;

/// Measured type-node count, unit limit and count, and byte limits and counts
/// for one pass run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunBudget {
    pub type_nodes: u64,
    pub limit: u64,
    pub used: u64,
    pub limit_requested: u64,
    pub requested: u64,
    pub limit_peak: u64,
    pub peak: u64,
}

struct TypeNodeCounter<'a> {
    bindings: &'a [Option<Ty>],
    var_sizes: Vec<u64>,
    stack: Vec<&'a Ty>,
}

impl<'a> TypeNodeCounter<'a> {
    #[inline(always)]
    fn push_child(&mut self, ty: &'a Ty, total: &mut u64) {
        match ty {
            Ty::Con(_, args) | Ty::Tuple(args) if args.is_empty() => {
                *total = total.saturating_add(1);
            }
            Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => {
                *total = total.saturating_add(1);
            }
            Ty::Var(v) => {
                let idx = *v as usize;
                if let Some(&c) = self.var_sizes.get(idx) {
                    if c != 0 {
                        *total = total.saturating_add(c);
                        return;
                    }
                }
                if let Some(Some(_)) = self.bindings.get(idx) {
                    self.stack.push(ty);
                } else {
                    *total = total.saturating_add(1);
                }
            }
            _ => self.stack.push(ty),
        }
    }

    fn count_bound_var(&mut self, v: u32) -> u64 {
        let idx = v as usize;
        if self.var_sizes.is_empty() {
            self.var_sizes.resize(self.bindings.len(), 0);
        }
        let cached = self.var_sizes[idx];
        if cached != 0 {
            return cached;
        }
        self.var_sizes[idx] = u64::MAX;
        let bound = self.bindings[idx].as_ref().expect("bound variable");
        let saved_len = self.stack.len();
        let n = self.count_ty_from(bound, saved_len);
        self.var_sizes[idx] = n;
        n
    }

    fn count_ty_from(&mut self, mut cur: &'a Ty, base_len: usize) -> u64 {
        let mut total = 0u64;
        loop {
            match cur {
                Ty::RowExt(_, args, rest) => {
                    total = total.saturating_add(1);
                    for a in args {
                        self.push_child(a, &mut total);
                    }
                    cur = rest;
                    continue;
                }
                Ty::Con(_, args) | Ty::Tuple(args) => {
                    total = total.saturating_add(1);
                    if let Some((first, rest)) = args.split_first() {
                        for a in rest {
                            self.push_child(a, &mut total);
                        }
                        cur = first;
                        continue;
                    }
                }
                Ty::Fn(params, ret, row) => {
                    total = total.saturating_add(1);
                    for p in params {
                        self.push_child(p, &mut total);
                    }
                    self.push_child(ret, &mut total);
                    cur = row;
                    continue;
                }
                Ty::Record(row) => {
                    total = total.saturating_add(1);
                    cur = row;
                    continue;
                }
                Ty::Var(v) => {
                    if let Some(Some(_)) = self.bindings.get(*v as usize) {
                        let n = self.count_bound_var(*v);
                        total = total.saturating_add(n);
                    } else {
                        total = total.saturating_add(1);
                    }
                }
                Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => {
                    total = total.saturating_add(1);
                }
            }
            if self.stack.len() == base_len {
                return total;
            }
            cur = self.stack.pop().expect("stack above base_len");
        }
    }

    #[inline(always)]
    fn count_ty(&mut self, ty: &'a Ty) -> u64 {
        match ty {
            Ty::Con(_, args) | Ty::Tuple(args) if args.is_empty() => 1,
            Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => 1,
            Ty::Var(v) => {
                let idx = *v as usize;
                if let Some(&c) = self.var_sizes.get(idx) {
                    if c != 0 {
                        return c;
                    }
                }
                if let Some(Some(_)) = self.bindings.get(idx) {
                    self.count_bound_var(*v)
                } else {
                    1
                }
            }
            _ => {
                let base_len = self.stack.len();
                self.count_ty_from(ty, base_len)
            }
        }
    }

    fn count_scheme(&mut self, sc: &'a Scheme) -> u64 {
        let mut total = self.count_ty(&sc.ty);
        for (_, bty) in &sc.bounds {
            total = total.saturating_add(self.count_ty(bty));
        }
        for pred in &sc.preds {
            match pred {
                Pred::Trait(_, ty)
                | Pred::OneShot(ty)
                | Pred::ThreadSafe(ty)
                | Pred::Pure(ty)
                | Pred::Send(ty)
                | Pred::Data(ty) => {
                    total = total.saturating_add(self.count_ty(ty));
                }
                Pred::AssocEq(_, a, _, b) | Pred::Carries(a, b) => {
                    total = total.saturating_add(self.count_ty(a));
                    total = total.saturating_add(self.count_ty(b));
                }
            }
        }
        total
    }
}

/// Total number of type nodes recorded by inference across all loaded modules
/// (the standard library included), counting each type as a tree after
/// substitution without building zonked copies.
///
/// Tables counted in [`Typed`]:
/// - Expression, pattern, binding, and definition types: `expr_types`,
///   `pat_types`, `binder_types`, `def_types`.
/// - Definition and declaration schemes (type, bounds, and predicates):
///   `schemes`, `local_fn_schemes`, `method_schemes`, `ctor_schemes`,
///   `op_schemes`, `builtin_schemes`, `impl_heads`, and `impl_assoc`.
/// - Recorded instantiations: `insts` (both instantiated `ty` and `args`),
///   `extra_inst_args`, and `local_insts`.
/// - Written `where` clauses: `written_where` (each bound's `ty` and each
///   equation's `ty`).
pub fn typed_type_nodes(t: &Typed) -> u64 {
    let mut counter = TypeNodeCounter {
        bindings: t.subst.bindings(),
        var_sizes: Vec::new(),
        stack: Vec::with_capacity(64),
    };
    let mut total = 0u64;
    for ty in t.expr_types.values() {
        total = total.saturating_add(counter.count_ty(ty));
    }
    for ty in t.pat_types.values() {
        total = total.saturating_add(counter.count_ty(ty));
    }
    for ty in t.binder_types.values() {
        total = total.saturating_add(counter.count_ty(ty));
    }
    for ty in t.def_types.values() {
        total = total.saturating_add(counter.count_ty(ty));
    }
    for sc in t.schemes.values() {
        total = total.saturating_add(counter.count_scheme(sc));
    }
    for sc in t.local_fn_schemes.values() {
        total = total.saturating_add(counter.count_scheme(sc));
    }
    for sc in t.method_schemes.values() {
        total = total.saturating_add(counter.count_scheme(sc));
    }
    for sc in &t.ctor_schemes {
        total = total.saturating_add(counter.count_scheme(sc));
    }
    for sc in &t.op_schemes {
        total = total.saturating_add(counter.count_scheme(sc));
    }
    for sc in &t.builtin_schemes {
        total = total.saturating_add(counter.count_scheme(sc));
    }
    for sc in t.impl_heads.values() {
        total = total.saturating_add(counter.count_scheme(sc));
    }
    for ty in t.impl_assoc.values() {
        total = total.saturating_add(counter.count_ty(ty));
    }
    for inst in t.insts.values() {
        total = total.saturating_add(counter.count_ty(&inst.ty));
        for a in &inst.args {
            total = total.saturating_add(counter.count_ty(a));
        }
    }
    for args in t.extra_inst_args.values() {
        for a in args {
            total = total.saturating_add(counter.count_ty(a));
        }
    }
    for args in t.local_insts.values() {
        for a in args {
            total = total.saturating_add(counter.count_ty(a));
        }
    }
    for bounds in t.written_where.values() {
        for wb in bounds {
            total = total.saturating_add(counter.count_ty(&wb.ty));
            for eq in &wb.equations {
                total = total.saturating_add(counter.count_ty(&eq.ty));
            }
        }
    }
    total
}

/// Allocation limit for a program whose recorded types total `type_nodes` nodes.
pub fn unit_limit(type_nodes: u64) -> u64 {
    type_nodes.saturating_mul(UNITS_PER_TYPE_NODE)
}

/// Cumulative requested-bytes limit for `type_nodes` recorded type nodes.
pub fn bytes_requested_limit(type_nodes: u64) -> u64 {
    type_nodes.saturating_mul(BYTES_REQUESTED_PER_TYPE_NODE)
}

/// Peak live-bytes limit for `type_nodes` recorded type nodes.
pub fn bytes_live_limit(type_nodes: u64) -> u64 {
    type_nodes.saturating_mul(BYTES_LIVE_PER_TYPE_NODE)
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

/// Recorded loop sites indexed by innermost callable or check and by
/// enclosing `handle` expression, both preserving [`Typed::loop_sites`] order.
/// Each `(handle, part)` scope keeps the first seed site reaching it.
pub struct LoopSites<'a> {
    pub by_owner: HashMap<LoopOwner, Vec<&'a LoopSite>>,
    pub by_handle: HashMap<NodeId, Vec<(HandlerPart, SeedInfo)>>,
}

/// Run the termination pass on a type-checked program.
///
/// When `labels_off` is true, verifies that no `Diverge` label survives in
/// `Typed`'s final tables (reporting `leftover_diverge` if one does).
pub fn check(r: &Resolved, t: &Typed, sources: &SourceMap, labels_off: bool) -> CheckResult {
    check_with_units(r, t, sources, labels_off).0
}

/// Run the termination pass and explain each objection by the shortest
/// expanded way from the loop the pass named for it.
pub fn check_with_ways(
    r: &Resolved,
    t: &Typed,
    sources: &SourceMap,
    labels_off: bool,
) -> CheckResult {
    check_with_units_and_ways(r, t, sources, labels_off).0
}

/// Run the termination pass and return both the verdict and the budget counts
/// (type nodes, unit and byte limits, and amounts spent).
pub fn check_with_units(
    r: &Resolved,
    t: &Typed,
    sources: &SourceMap,
    labels_off: bool,
) -> (CheckResult, RunBudget) {
    check_with_units_inner(r, t, sources, labels_off, false, None)
}

/// Run the termination pass with objection way explanation enabled and return
/// both the verdict (with `ways`) and the budget counts.
pub fn check_with_units_and_ways(
    r: &Resolved,
    t: &Typed,
    sources: &SourceMap,
    labels_off: bool,
) -> (CheckResult, RunBudget) {
    check_with_units_inner(r, t, sources, labels_off, true, None)
}

/// Run the termination pass with way explanation enabled and optionally collect
/// the opened graphs' edges for external breadth-first verification.
#[doc(hidden)]
pub fn check_with_units_and_ways_edges(
    r: &Resolved,
    t: &Typed,
    sources: &SourceMap,
    labels_off: bool,
    dump_edges: Option<&mut Vec<String>>,
) -> (CheckResult, RunBudget) {
    check_with_units_inner(r, t, sources, labels_off, true, dump_edges)
}

fn check_with_units_inner(
    r: &Resolved,
    t: &Typed,
    sources: &SourceMap,
    labels_off: bool,
    record_ways: bool,
    dump_edges: Option<&mut Vec<String>>,
) -> (CheckResult, RunBudget) {
    let type_nodes = typed_type_nodes(t);
    let budget = Budget::with_byte_limits_and_ways(
        unit_limit(type_nodes),
        bytes_requested_limit(type_nodes),
        bytes_live_limit(type_nodes),
        record_ways,
    );
    let res = check_with_budget_inner(r, t, sources, labels_off, budget.clone(), dump_edges);
    (
        res,
        RunBudget {
            type_nodes,
            limit: budget.limit(),
            used: budget.used(),
            limit_requested: budget.limit_requested(),
            requested: budget.requested(),
            limit_peak: budget.limit_peak(),
            peak: budget.peak(),
        },
    )
}

/// Run the termination pass with a flag-off budget and report whether the
/// pass retained way-explanation state when it finished.
#[doc(hidden)]
pub fn check_has_way_state(
    r: &Resolved,
    t: &Typed,
    sources: &SourceMap,
    labels_off: bool,
) -> bool {
    let type_nodes = typed_type_nodes(t);
    let budget = Budget::with_byte_limits(
        unit_limit(type_nodes),
        bytes_requested_limit(type_nodes),
        bytes_live_limit(type_nodes),
    );
    let _count_guard = budget.begin_count();
    check_with_budget_body(r, t, sources, labels_off, &budget, None).1
}

/// Run the termination pass with a caller-supplied [`Budget`].
pub fn check_with_budget(
    r: &Resolved,
    t: &Typed,
    sources: &SourceMap,
    labels_off: bool,
    budget: Budget,
) -> CheckResult {
    check_with_budget_inner(r, t, sources, labels_off, budget, None)
}

fn check_with_budget_inner(
    r: &Resolved,
    t: &Typed,
    sources: &SourceMap,
    labels_off: bool,
    budget: Budget,
    mut dump_edges: Option<&mut Vec<String>>,
) -> CheckResult {
    let dump_start = dump_edges.as_ref().map_or(0, |b| b.len());
    let _count_guard = budget.begin_count();
    let (res, _) =
        check_with_budget_body(r, t, sources, labels_off, &budget, dump_edges.as_deref_mut());
    if budget.over_limit() {
        if let Some(buf) = dump_edges {
            buf.truncate(dump_start);
        }
        return CheckResult {
            objections: Vec::new(),
            unsupported: vec![Unsupported::new("too_large", 1)],
            ways: Vec::new(),
        };
    }
    res
}

fn check_with_budget_body(
    r: &Resolved,
    t: &Typed,
    sources: &SourceMap,
    labels_off: bool,
    budget: &Budget,
    dump_edges: Option<&mut Vec<String>>,
) -> (CheckResult, bool) {
    let mut out = CheckResult::default();

    if labels_off && any_diverge_label_in_typed(t) {
        out.unsupported.push(Unsupported::new("leftover_diverge", 0));
        return (out, false);
    }

    // Index recorded loop sites by innermost enclosing callable, rejecting any
    // seed-kind loop site in a user file that lacks an owner.
    let lib_sources: HashSet<SourceId> = r
        .modules
        .iter()
        .filter(|m| is_library_module(m))
        .map(|m| m.source)
        .collect();
    let mut by_owner: HashMap<LoopOwner, Vec<&LoopSite>> = HashMap::new();
    let mut by_handle: HashMap<NodeId, Vec<(HandlerPart, SeedInfo)>> = HashMap::new();
    let mut seen_scopes: HashSet<(NodeId, HandlerPart)> = HashSet::new();
    let mut scope_err: HashMap<NodeId, &'static str> = HashMap::new();
    let mut user_seed_sites: Vec<(LoopOwner, usize)> = Vec::new();
    let mut seen_handles: DetHashSet<NodeId> = DetHashSet::default();
    let mut walked_handles: Vec<NodeId> = Vec::new();
    for site in &t.loop_sites {
        let seed_kind = SeedKind::from_loop_kind(site.kind);
        let is_seed = seed_kind.is_some();
        let is_user = !lib_sources.contains(&site.source);
        match site.owner {
            Some(owner) => {
                by_owner.entry(owner).or_default().push(site);
                if is_seed && is_user {
                    let line = sources.get(site.source).line(site.span.start);
                    user_seed_sites.push((owner, line));
                }
            }
            None if is_seed && is_user => {
                let line = sources.get(site.source).line(site.span.start);
                out.unsupported.push(Unsupported::new("loop_site_no_owner", line));
            }
            None => {}
        }
        let Some(kind) = seed_kind else {
            continue;
        };
        let seed = SeedInfo { kind, source: site.source, span: site.span };
        let mut place = site.part;
        if place.is_some() {
            seen_handles.clear();
            walked_handles.clear();
        }
        while let Some(p) = place {
            if !budget.step() {
                return (
                    CheckResult {
                        objections: Vec::new(),
                        unsupported: vec![Unsupported::new("too_large", 1)],
                        ways: Vec::new(),
                    },
                    false,
                );
            }
            // Inference always records the enclosing handle, so a cycle cannot
            // occur; stop and report `handler_within_cycle` as a safety net.
            if !seen_handles.insert(p.handle) {
                for &h in &walked_handles {
                    scope_err.insert(h, "handler_within_cycle");
                }
                if is_user {
                    let line = sources.get(site.source).line(site.span.start);
                    out.unsupported.push(Unsupported::new("handler_within_cycle", line));
                }
                break;
            }
            if !seen_scopes.insert((p.handle, p.part)) {
                if let Some(&err) = scope_err.get(&p.handle) {
                    for &h in &walked_handles {
                        scope_err.insert(h, err);
                    }
                    if is_user {
                        let line = sources.get(site.source).line(site.span.start);
                        out.unsupported.push(Unsupported::new(err, line));
                    }
                }
                break;
            }
            walked_handles.push(p.handle);
            by_handle.entry(p.handle).or_default().push((p.part, seed));
            place = match t.handlers.get(&p.handle) {
                Some(info) => info.within,
                None => {
                    for &h in &walked_handles {
                        scope_err.insert(h, "handler_without_info");
                    }
                    if is_user {
                        let line = sources.get(site.source).line(site.span.start);
                        out.unsupported.push(Unsupported::new("handler_without_info", line));
                    }
                    break;
                }
            };
        }
    }
    let loop_sites = LoopSites { by_owner, by_handle };

    // Check every non-library top-level definition is handled.
    let mut extern_defs: Vec<DefId> = Vec::new();
    let mut walked_defs: HashMap<DefId, WalkedDef<'_>> = HashMap::new();
    let mut type_inv_defs: HashMap<DefId, (TypeId, &[Invariant])> = HashMap::new();
    let mut impl_method_decls: HashMap<DefId, &FnDecl> = HashMap::new();
    for def in &r.defs {
        if is_library_module(&r.modules[def.module]) {
            continue;
        }
        let line = sources.get(def.source).line(def.span.start);
        match def.kind {
            DefKind::Fn => {
                let Some(f) = r.fn_decl(def.id) else {
                    out.unsupported.push(Unsupported::new("missing_fn_decl", line));
                    continue;
                };
                if f.ext.is_some() {
                    extern_defs.push(def.id);
                    continue;
                }
                walked_defs.insert(def.id, WalkedDef::Fn(def.id, f));
            }
            // Type and row aliases are already expanded into `Typed.written_*`.
            DefKind::Alias => {}
            DefKind::Type => {
                let invs = type_invariants(r, def.id);
                if !invs.is_empty() {
                    // Defensive net: no program that passed inference is known
                    // to lack a `type_id` on a `DefKind::Type`.
                    let Some(tid) = def.type_id else {
                        out.unsupported.push(Unsupported::new("missing_type_id", line));
                        continue;
                    };
                    type_inv_defs.insert(def.id, (tid, invs));
                }
            }
            DefKind::Effect => {}
            DefKind::Trait | DefKind::Impl => {}
            DefKind::ImplMethod => {
                let Some(f) = r.fn_decl(def.id) else {
                    out.unsupported.push(Unsupported::new("missing_fn_decl", line));
                    continue;
                };
                impl_method_decls.insert(def.id, f);
            }
            DefKind::Let => {
                let ItemKind::Let(ld) = &r.item(def.id).kind else {
                    out.unsupported.push(Unsupported::new("missing_let_decl", line));
                    continue;
                };
                walked_defs.insert(def.id, WalkedDef::Let(def.id, ld));
            }
            DefKind::Test => {
                let ItemKind::Test(td) = &r.item(def.id).kind else {
                    out.unsupported.push(Unsupported::new("missing_test_decl", line));
                    continue;
                };
                walked_defs.insert(def.id, WalkedDef::Test(def.id, td));
            }
            DefKind::Prop => {
                let ItemKind::Prop(pd) = &r.item(def.id).kind else {
                    // Net: no program is known to reach this.
                    out.unsupported.push(Unsupported::new("missing_prop_decl", line));
                    continue;
                };
                walked_defs.insert(def.id, WalkedDef::Prop(def.id, pd));
            }
        }
    }

    if !out.unsupported.is_empty() {
        return (out, false);
    }

    let mut goals = GoalState::with_budget(r, t, budget.clone());
    // An effect law's structural comparison may run any hand-written `Eq` impl
    // without type parameters (`effect_law_eq_impls`). Report every effect law
    // when any such impl can reach a marked impl, or report the search's own
    // kind on a search error.
    if let Some(eq) = r.trait_named("Eq") {
        let mut law_report: Option<&'static str> = None;
        let mut eq_impls = effect_law_eq_impls(r, t);
        eq_impls.sort_by_cached_key(|&imp| impl_order_key(r, t, &r.impls[imp.index()]));
        for imp in eq_impls {
            let Some(head_sc) = t.impl_heads.get(&imp) else {
                continue;
            };
            match goals.may_run_marked(r, t, eq, &head_sc.ty) {
                Ok(true) => {
                    law_report = Some("law_eq_fn_impl");
                    break;
                }
                Ok(false) => {}
                Err("too_large") => {
                    return (
                        CheckResult {
                            objections: Vec::new(),
                            unsupported: vec![Unsupported::new("too_large", 1)],
                            ways: Vec::new(),
                        },
                        false,
                    );
                }
                Err(kind) => {
                    law_report = Some(kind);
                    break;
                }
            }
        }
        if let Some(kind) = law_report {
            for def in &r.defs {
                if let Some(WalkedDef::Prop(_, pd)) = walked_defs.get(&def.id) {
                    if pd.law.as_ref().is_some_and(|l| l.is_effect) {
                        let line = sources.get(def.source).line(def.span.start);
                        out.unsupported.push(Unsupported::new(kind, line));
                    }
                }
            }
            if !out.unsupported.is_empty() {
                return (out, false);
            }
        }
    }

    // Walk SCCs of the final call graph in dependency order (callees first),
    // then impl methods and trait default bodies (uses read the declaration, so
    // no group waits for them).
    let mut pass = PassCtx {
        r,
        t,
        sources,
        loop_sites: &loop_sites,
        visited_owners: HashSet::new(),
        summaries: HashMap::new(),
        ways: budget.record_ways().then(|| Box::new(WayState::new())),
        goals,
        budget: budget.clone(),
        out,
    };
    let run_res = pass.run(&extern_defs, &walked_defs, &type_inv_defs, &impl_method_decls);
    let had_way_state = pass.ways.is_some();
    if pass.budget.over_limit() {
        return (
            CheckResult {
                objections: Vec::new(),
                unsupported: vec![Unsupported::new("too_large", 1)],
                ways: Vec::new(),
            },
            had_way_state,
        );
    }
    if let Err(u) = run_res {
        pass.out.unsupported.push(u);
        return (pass.out, had_way_state);
    }
    if !pass.out.unsupported.is_empty() {
        return (pass.out, had_way_state);
    }

    let PassCtx { visited_owners, ways, mut goals, mut out, .. } = pass;
    for (owner, line) in user_seed_sites {
        if !visited_owners.contains(&owner) {
            out.unsupported.push(Unsupported::new("loop_site_unvisited_owner", line));
        }
    }
    out.unsupported.extend(contracts_not_walked(r, sources, &visited_owners));
    match check_proof_nets(r, t, sources, &mut goals) {
        Ok(reports) => out.unsupported.extend(reports),
        Err(u) => {
            return (
                CheckResult { objections: Vec::new(), unsupported: vec![u], ways: Vec::new() },
                had_way_state,
            );
        }
    }

    if !budget.record_ways() {
        out.objections.sort_by(|a, b| objection_sort_key(a).cmp(&objection_sort_key(b)));
        return (out, had_way_state);
    }

    if out.unsupported.is_empty() && !out.objections.is_empty() {
        let ways_state = ways.expect("way state must exist when way recording is enabled");
        let mut explainer = Explainer::new(r, sources, &ways_state.solved_summaries, budget);
        let mut ways_by_idx: Vec<Vec<Step>> = vec![Vec::new(); out.objections.len()];
        for pw in &ways_state.pending_ways {
            match explainer.explain(pw) {
                Ok(way) => ways_by_idx[pw.obj_index] = way,
                Err(_) => {
                    return (
                        CheckResult {
                            objections: Vec::new(),
                            unsupported: vec![Unsupported::new("too_large", 1)],
                            ways: Vec::new(),
                        },
                        had_way_state,
                    );
                }
            }
        }
        let mut order: Vec<usize> = (0..out.objections.len()).collect();
        order.sort_by(|&ia, &ib| {
            objection_sort_key(&out.objections[ia]).cmp(&objection_sort_key(&out.objections[ib]))
        });
        if let Some(buf) = dump_edges {
            let mut pw_by_idx: Vec<Option<usize>> = vec![None; out.objections.len()];
            for (pi, pw) in ways_state.pending_ways.iter().enumerate() {
                pw_by_idx[pw.obj_index] = Some(pi);
            }
            if explainer.dump_graphs(buf).is_err() {
                return (
                    CheckResult {
                        objections: Vec::new(),
                        unsupported: vec![Unsupported::new("too_large", 1)],
                        ways: Vec::new(),
                    },
                    had_way_state,
                );
            }
            for (sorted_idx, &orig_idx) in order.iter().enumerate() {
                if let Some(pi) = pw_by_idx[orig_idx] {
                    let pw = &ways_state.pending_ways[pi];
                    if let Some(gid) = explainer.graph_index(&pw.solved) {
                        buf.push(format!(
                            "TARGET {sorted_idx} {gid} {} {} {} {} {}",
                            pw.target.0,
                            pw.seed.kind.as_str(),
                            pw.seed.source.0,
                            pw.seed.span.start,
                            pw.seed.span.end
                        ));
                    }
                }
            }
        }
        let mut old_objs: Vec<Option<Objection>> = out.objections.into_iter().map(Some).collect();
        let mut old_ways: Vec<Option<Vec<Step>>> = ways_by_idx.into_iter().map(Some).collect();
        out.objections = order.iter().map(|&i| old_objs[i].take().unwrap()).collect();
        out.ways = order.iter().map(|&i| old_ways[i].take().unwrap()).collect();
    }

    (out, had_way_state)
}

/// Sort key for ordering [`Objection`] entries consistently across flag-off
/// and flag-on runs.
fn objection_sort_key(o: &Objection) -> (SourceId, usize, usize, &str) {
    (o.owner_source, o.owner_span.start, o.owner_span.end, o.owner_name())
}

/// The contract clauses of the walked functions and the invariants of the
/// non-library types that no check was walked for: one report at each, in the
/// order of their lines. Only walked functions are in `visited`, and library
/// types are skipped, so nothing in the standard library is asked about.
pub fn contracts_not_walked(
    r: &Resolved,
    sources: &SourceMap,
    visited: &HashSet<LoopOwner>,
) -> Vec<Unsupported> {
    let mut out = Vec::new();
    let mut check_fn = |f: &FnDecl, source: SourceId| {
        for c in &f.contracts {
            if !visited.contains(&LoopOwner::Check(c.expr.id)) {
                let line = sources.get(source).line(c.span.start);
                out.push(Unsupported::new("contract_not_walked", line));
            }
        }
    };
    for def in &r.defs {
        if visited.contains(&LoopOwner::Def(def.id)) {
            if let Some(f) = r.fn_decl(def.id) {
                check_fn(f, def.source);
            }
        }
    }
    let is_visited_local = |binder: NodeId| visited.contains(&LoopOwner::LocalFn(binder));
    let local_count = r.local_fns.keys().filter(|&&binder| is_visited_local(binder)).count();
    if local_count > 0 {
        let mut local_fns: Vec<(NodeId, DefId)> = Vec::with_capacity(local_count);
        for (&binder, &owner_def) in &r.local_fns {
            if is_visited_local(binder) {
                local_fns.push((binder, owner_def));
            }
        }
        local_fns.sort_unstable_by_key(|&(binder, _)| binder.0);
        for (binder, owner_def) in local_fns {
            if let Some(f) = r.local_fn(binder) {
                check_fn(f, r.def(owner_def).source);
            }
        }
    }
    for def in &r.defs {
        if def.kind == DefKind::Type && !is_library_module(&r.modules[def.module]) {
            for inv in type_invariants(r, def.id) {
                if !visited.contains(&LoopOwner::Check(inv.expr.id)) {
                    let line = sources.get(def.source).line(inv.span.start);
                    out.push(Unsupported::new("invariant_not_walked", line));
                }
            }
        }
    }
    // Sort in place with no scratch allocation; `(line, kind)` orders every entry fully.
    out.sort_unstable_by_key(|u| (u.line, u.kind));
    out
}

/// A callable definition walked by the termination pass: a top-level `fn`
/// (including a law's hidden function), a top-level `let`, a `test`, a
/// property (including a law's property), or an impl method, each validated in
/// [`check`], or a trait default method body.
#[derive(Clone, Copy)]
enum WalkedDef<'a> {
    Fn(DefId, &'a FnDecl),
    Let(DefId, &'a LetDecl),
    Test(DefId, &'a TestDecl),
    Prop(DefId, &'a PropDecl),
    ImplMethod { def: DefId, f: &'a FnDecl, tr: &'a TraitInfo },
    TraitDefault { tr: &'a TraitInfo, mi: u32, m: &'a OpSig, body: &'a Block },
}

/// Build the [`CallableSpec`] for a top-level definition or impl method that
/// [`check`] validated, or for a trait default body, whose tables are looked
/// up here.
fn spec_of_def<'a>(
    r: &'a Resolved,
    t: &'a Typed,
    sources: &SourceMap,
    walked: WalkedDef<'a>,
    budget: &Budget,
) -> Result<CallableSpec<'a>, Unsupported> {
    match walked {
        WalkedDef::Fn(d, f) | WalkedDef::ImplMethod { def: d, f, .. } => {
            let di = r.def(d);
            let name_line = sources.get(di.source).line(f.name_span.start);
            let sc = t
                .schemes
                .get(&d)
                .ok_or_else(|| Unsupported::new("missing_scheme", name_line))?;
            let gvs = def_generic_vars(t, d);
            let BodySig { param_tys, ret_ty, row_ty, own_params } =
                scheme_body_sig(t, sc, &gvs, name_line)?;
            let is_total = r.must_finish(f).is_some();
            let owner = match walked {
                WalkedDef::ImplMethod { tr, .. } => OwnerKind::method(&tr.name, &f.name),
                _ => match law_of(&f.name).as_deref().and_then(|s| s.split_once("::")) {
                    Some((owner, law)) => OwnerKind::law(owner, law),
                    None => OwnerKind::default_of_helper(&f.name)
                        .unwrap_or_else(|| OwnerKind::Fn(f.name.clone())),
                },
            };
            let implicit_seed = (matches!(walked, WalkedDef::Fn(..))
                && !is_total
                && r.declares_that_it_may_loop(d))
            .then_some(SeedInfo {
                kind: SeedKind::PubFn,
                source: di.source,
                span: f.name_span,
            });

            let clause = match walked {
                WalkedDef::Fn(_, f) => Clause {
                    scheme: Some(sc),
                    written: t.written_where.get(&WhereKey::Fn(f.id)).map_or(&[], Vec::as_slice),
                    written_in_gen: false,
                    body_vars: gvs.clone(),
                    source: Some(di.source),
                },
                WalkedDef::ImplMethod { .. } => match di.impl_id {
                    Some(id) => impl_clause(r, t, id, sc, gvs.clone()),
                    None => Clause {
                        scheme: Some(sc),
                        written: &[],
                        written_in_gen: true,
                        body_vars: gvs.clone(),
                        source: Some(di.source),
                    },
                },
                _ => unreachable!(),
            };

            Ok(CallableSpec {
                origin: SummaryOrigin::Def(d),
                owner,
                name_span: f.name_span,
                source: di.source,
                params: f.params.iter().map(SpecParam::Decl).collect(),
                fields_of: None,
                contracts: &f.contracts,
                body: SpecBody::Block(&f.body),
                param_types: SpecParamTypes::Tys(param_tys),
                ret_ty,
                row: SpecRow::Own(row_ty),
                ret_written: f.ret.as_ref().map(|te| (WrittenKey::FnRet(f.id), te.span())),
                row_written: f.row.as_ref().map(|rw| (WrittenKey::FnRow(f.id), rw.span)),
                is_total,
                closed: owner_is_closed(
                    is_total,
                    f.ret.is_some(),
                    t.written_rows.get(&WrittenKey::FnRow(f.id)),
                ),
                implicit_seed,
                loop_owner: Some(LoopOwner::Def(d)),
                own_params,
                next_param_idx: sc.kinds.len() as u32,
                clause,
                scope_bounds: scheme_scope_bounds(r, t, sc, &gvs, budget),
                capture_mark: 2,
                returns: Returns::Own,
                shares_sink: None,
            })
        }
        WalkedDef::Let(d, l) => {
            let di = r.def(d);
            let name_line = sources.get(di.source).line(l.name_span.start);
            // Net: inference inserts every `DefKind::Let` into `def_types`; no
            // program is known to get here.
            let ret_ty = t
                .def_types
                .get(&d)
                .map(|ty| zonk_ty(t, ty))
                .ok_or_else(|| Unsupported::new("missing_def_type", name_line))?;
            Ok(CallableSpec {
                origin: SummaryOrigin::Def(d),
                owner: OwnerKind::Const(l.name.clone()),
                name_span: l.name_span,
                source: di.source,
                params: Vec::new(),
                fields_of: None,
                contracts: &[],
                body: SpecBody::Expr(&l.value),
                param_types: SpecParamTypes::Tys(Vec::new()),
                ret_ty,
                row: SpecRow::Own(Ty::RowEmpty),
                ret_written: l.ty.as_ref().map(|te| (WrittenKey::TopLet(d), te.span())),
                row_written: None,
                is_total: true,
                // A constant is handed nothing: `is_total` judges its own
                // qualifier and written marks reach its sink, whereas an
                // `own -> sink` edge would export demands from running its
                // value during initialisation to plain callers.
                closed: false,
                implicit_seed: None,
                loop_owner: Some(LoopOwner::Def(d)),
                own_params: Vec::new(),
                next_param_idx: 0,
                clause: Clause::empty(),
                scope_bounds: Vec::new(),
                capture_mark: 2,
                returns: Returns::Own,
                shares_sink: None,
            })
        }
        WalkedDef::Test(..) | WalkedDef::Prop(..) => {
            let (d, owner, params, param_tys, ret_ty, row_ty, body) = match walked {
                WalkedDef::Test(d, td) => (
                    d,
                    OwnerKind::Test(td.name.clone()),
                    Vec::new(),
                    Vec::new(),
                    Ty::unit(),
                    Ty::RowEmpty,
                    &td.body,
                ),
                WalkedDef::Prop(d, pd) => {
                    let di = r.def(d);
                    let line = sources.get(di.source).line(di.span.start);
                    let Some(Ty::Fn(param_tys, ret_ty, row_ty)) = t.def_types.get(&d).cloned()
                    else {
                        // Net: no program is known to reach this.
                        return Err(Unsupported::new("missing_prop_type", line));
                    };
                    let owner = match &pd.law {
                        Some(meta) => OwnerKind::law(&meta.owner, &meta.law),
                        None => OwnerKind::Test(pd.name.clone()),
                    };
                    (
                        d,
                        owner,
                        pd.params.iter().map(SpecParam::Decl).collect(),
                        param_tys,
                        *ret_ty,
                        *row_ty,
                        &pd.body,
                    )
                }
                _ => unreachable!(),
            };
            let di = r.def(d);
            Ok(CallableSpec {
                origin: SummaryOrigin::Def(d),
                owner,
                name_span: di.span,
                source: di.source,
                params,
                fields_of: None,
                contracts: &[],
                body: SpecBody::Block(body),
                param_types: SpecParamTypes::Tys(param_tys),
                ret_ty,
                row: SpecRow::Own(row_ty),
                ret_written: None,
                row_written: None,
                is_total: false,
                closed: false,
                implicit_seed: None,
                loop_owner: Some(LoopOwner::Def(d)),
                own_params: Vec::new(),
                next_param_idx: 0,
                clause: Clause::empty(),
                scope_bounds: Vec::new(),
                capture_mark: 2,
                returns: Returns::Own,
                shares_sink: None,
            })
        }
        WalkedDef::TraitDefault { tr, mi, m, body } => {
            let source = r.modules[tr.module].source;
            let line = sources.get(source).line(m.name_span.start);
            let ms = t
                .method_schemes
                .get(&(tr.id, mi))
                .ok_or_else(|| Unsupported::new("missing_method_scheme", line))?;
            let param_ids = r
                .default_params
                .get(&(tr.id, mi))
                .ok_or_else(|| Unsupported::new("missing_default_params", line))?;
            let raw_gvs = t
                .default_generic_vars
                .get(&(tr.id, mi))
                .ok_or_else(|| Unsupported::new("missing_default_generic_vars", line))?;
            let gvs = zonk_tys(t, raw_gvs);
            let BodySig { param_tys, ret_ty, row_ty, own_params } =
                scheme_body_sig(t, ms, &gvs, line)?;
            let params = param_ids
                .iter()
                .enumerate()
                .map(|(k, &id)| {
                    SpecParam::Binder(id, m.params.get(k).map_or(m.name_span, |(_, te)| te.span()))
                })
                .collect();
            let written_row = t.written_methods.get(&(tr.id, mi)).and_then(|wm| wm.row.as_ref());

            Ok(CallableSpec {
                origin: SummaryOrigin::Value(ValueRef::Method(tr.id, mi)),
                owner: OwnerKind::method(&tr.name, &m.name),
                name_span: m.name_span,
                source,
                params,
                fields_of: None,
                contracts: &[],
                body: SpecBody::Block(body),
                param_types: SpecParamTypes::Tys(param_tys),
                ret_ty,
                row: SpecRow::Own(row_ty),
                ret_written: None,
                row_written: None,
                is_total: m.is_total,
                // A trait's method always writes its return type.
                closed: owner_is_closed(m.is_total, true, written_row),
                implicit_seed: None,
                loop_owner: Some(LoopOwner::Default(tr.id, mi)),
                own_params,
                next_param_idx: ms.kinds.len() as u32,
                clause: Clause {
                    scheme: Some(ms),
                    written: &[],
                    written_in_gen: false,
                    body_vars: gvs.clone(),
                    source: Some(source),
                },
                scope_bounds: scheme_scope_bounds(r, t, ms, &gvs, budget),
                capture_mark: 2,
                returns: Returns::Own,
                shares_sink: None,
            })
        }
    }
}

/// Result of preparing, registering, and walking one group of callables.
struct WalkedGroup<'a> {
    g: Graph,
    group: GroupState,
    entries: Vec<(CallableId, CallableSpec<'a>, PreparedCallable)>,
}

/// Pass-level state kept only when way explanation is enabled: finished
/// summary graphs and judged objections waiting for their shortest way.
pub(crate) struct WayState {
    solved_summaries: HashMap<ValueRef, (Rc<Solved>, CallableId)>,
    pending_ways: Vec<PendingWay>,
}

impl WayState {
    fn new() -> Self {
        Self { solved_summaries: HashMap::new(), pending_ways: Vec::new() }
    }

    /// Retain the finished graph of a summarized callable.
    pub(crate) fn record_summary(&mut self, v: ValueRef, solved: Rc<Solved>, cid: CallableId) {
        self.solved_summaries.insert(v, (solved, cid));
    }

    /// Queue pending ways for every objection judged in one finished group.
    fn record_group_pending_ways(
        &mut self,
        solved: &Rc<Solved>,
        hits: Vec<(usize, QId, SeedInfo)>,
    ) {
        for (obj_index, target, seed) in hits {
            self.pending_ways.push(PendingWay {
                obj_index,
                target,
                seed,
                solved: Rc::clone(solved),
            });
        }
    }

    /// Retain a single-sink graph for one judged objection.
    fn record_single_sink_pending_way(
        &mut self,
        obj_index: usize,
        mut g: Graph,
        sink: QId,
        seed: SeedInfo,
    ) {
        let sinks = NestedSinks::new(&[(None, sink)], g.len() as usize);
        let id = g.budget().next_solved_id();
        g.release_solver_tables();
        let solved = Rc::new(Solved { id, graph: g, sinks, slots: Vec::new() });
        self.pending_ways.push(PendingWay { obj_index, target: sink, seed, solved });
    }
}

/// Shared state across the top-level groups, impl methods, and trait default
/// bodies of one termination pass run.
struct PassCtx<'a> {
    r: &'a Resolved,
    t: &'a Typed,
    sources: &'a SourceMap,
    loop_sites: &'a LoopSites<'a>,
    visited_owners: HashSet<LoopOwner>,
    summaries: HashMap<ValueRef, Summary>,
    /// Optional pass-level way state, allocated only when way recording is on.
    ways: Option<Box<WayState>>,
    goals: GoalState,
    budget: Budget,
    out: CheckResult,
}

impl<'a> PassCtx<'a> {
    fn line(&self, source: SourceId, span: Span) -> usize {
        self.sources.get(source).line(span.start)
    }

    fn walker<'w>(
        &'w mut self,
        source: SourceId,
        group: &'w mut GroupState,
        g: &'w mut Graph,
        must_finish: QId,
    ) -> BodyWalker<'w> {
        BodyWalker::new(
            self.r,
            self.t,
            self.sources,
            source,
            &mut self.summaries,
            self.ways.as_deref_mut(),
            group,
            self.loop_sites,
            &mut self.visited_owners,
            &mut self.goals,
            g,
            must_finish,
            &mut self.out.unsupported,
        )
    }

    /// Close `group` to a fixpoint and judge every owner in it once on the
    /// finished graph. Returns `(obj_index, target, seed)` triples only when
    /// way state is present.
    fn close_and_judge(
        &mut self,
        group: &GroupState,
        g: &mut Graph,
    ) -> (NestedSinks, LoopReach, Vec<(usize, QId, SeedInfo)>) {
        let sinks = NestedSinks::of_group(&group.callables, g);
        let loops = close_group(group, &sinks, g);
        let mut hits = Vec::new();
        if g.over_limit() {
            return (sinks, loops, hits);
        }
        let has_ways = self.ways.is_some();
        for rec in &group.callables {
            if !rec.judge {
                continue;
            }
            let targets: &[QId] = if rec.is_total { &[rec.own, rec.sink] } else { &[rec.sink] };
            if let Some((obj, target)) = judge_owner_with_target(
                &loops,
                targets,
                &rec.owner,
                rec.source,
                rec.name_span,
                self.sources,
            ) {
                let obj_index = self.out.objections.len();
                let seed = obj.seed;
                self.out.objections.push(obj);
                if has_ways {
                    hits.push((obj_index, target, seed));
                }
            }
        }
        (sinks, loops, hits)
    }

    fn record_summary(&mut self, v: ValueRef, solved: Option<Rc<Solved>>, cid: CallableId) {
        if let (Some(ways), Some(solved)) = (&mut self.ways, solved) {
            ways.record_summary(v, solved, cid);
        }
    }

    fn record_group_pending_ways(
        &mut self,
        solved: &Rc<Solved>,
        hits: Vec<(usize, QId, SeedInfo)>,
    ) {
        if let Some(ways) = &mut self.ways {
            ways.record_group_pending_ways(solved, hits);
        }
    }

    fn record_single_sink_pending_way(
        &mut self,
        obj_index: usize,
        g: Graph,
        sink: QId,
        seed: SeedInfo,
    ) {
        if let Some(ways) = &mut self.ways {
            ways.record_single_sink_pending_way(obj_index, g, sink, seed);
        }
    }

    /// Walk every non-library extern, SCC (in canonical topological order),
    /// entry-`Throw` formatting check, impl, and trait default body.
    ///
    /// Independent definitions are visited in canonical order by module, kind,
    /// and name (and for impls, by impl module, trait module and name, and
    /// canonical head type) rather than source order. When more than one
    /// independent definition has no answer, the canonically first one is
    /// reported so the verdict, report kind, and units do not depend on
    /// definition order.
    fn run(
        &mut self,
        extern_defs: &[DefId],
        walked_defs: &HashMap<DefId, WalkedDef<'a>>,
        type_inv_defs: &HashMap<DefId, (TypeId, &'a [Invariant])>,
        impl_method_decls: &HashMap<DefId, &'a FnDecl>,
    ) -> Result<(), Unsupported> {
        let mut sorted_externs = extern_defs.to_vec();
        sorted_externs.sort_by_key(|&d| (module_key(&self.r.modules[self.r.def(d).module]), self.r.def(d).qualified.as_str()));
        for d in sorted_externs {
            let di = self.r.def(d);
            let span = self.r.fn_decl(d).map_or(di.span, |f| f.name_span);
            // C ABI rules (`infer::ffi`) reject function types and generics on
            // `extern "C"`, so one extern cannot be wide in functions; the shared
            // budget still bounds the loop over all extern declarations.
            let (summary, solved) = build_extern_fn_summary_solved(self.r, self.t, d, self.line(di.source, span), self.budget.clone())?;
            if self.budget.over_limit() { return Ok(()); }
            self.summaries.insert(ValueRef::Def(d), summary);
            self.record_summary(ValueRef::Def(d), solved, CallableId(0));
        }
        let dep = self.r.graph_with_dispatch();
        let n = dep.sccs.len();
        let mut scc_data: Vec<_> =
            dep.sccs.iter().map(|scc| {
                let mut ms: Vec<_> = scc.iter().filter_map(|d| walked_defs.get(d).copied()).collect();
                ms.sort_by_key(|&w| def_order_key(self.r, w));
                let mut invs: Vec<_> = scc.iter().filter_map(|d| type_inv_defs.get(d).map(|&(tid, i)| (*d, tid, i))).collect();
                invs.sort_by_key(|&(d, _, _)| (module_key(&self.r.modules[self.r.def(d).module]), self.r.def(d).qualified.as_str()));
                let key = ms.first().map(|&w| def_order_key(self.r, w)).or_else(|| {
                    invs.first().map(|&(d, _, _)| (module_key(&self.r.modules[self.r.def(d).module]), 6, self.r.def(d).qualified.as_str(), ""))
                });
                (ms, invs, key)
            }).collect();
        let (mut dependents, mut in_degree) = (vec![Vec::new(); n], vec![0usize; n]);
        for (i, scc) in dep.sccs.iter().enumerate() {
            let mut seen = HashSet::new();
            for &d in scc {
                for &callee in dep.calls.get(d.index()).into_iter().flatten() {
                    let c = dep.scc_of[callee.index()];
                    if c != i && seen.insert(c) { dependents[c].push(i); in_degree[i] += 1; }
                }
            }
        }
        let mut ready: BTreeSet<(Option<DefOrderKey<'a>>, usize)> =
            (0..n).filter(|&i| in_degree[i] == 0).map(|i| (scc_data[i].2, i)).collect();
        while let Some((_, i)) = ready.pop_first() {
            let (members, inv_types, _) = &mut scc_data[i];
            if !members.is_empty() || !inv_types.is_empty() {
                self.analyze_scc(members, inv_types)?;
                if self.budget.over_limit() || !self.out.unsupported.is_empty() { return Ok(()); }
            }
            for &caller in &dependents[i] {
                in_degree[caller] -= 1;
                if in_degree[caller] == 0 { ready.insert((scc_data[caller].2, caller)); }
            }
        }
        self.check_entry_goals()?;
        if !self.out.unsupported.is_empty() {
            return Ok(());
        }
        self.check_entry_throws()?;
        if self.budget.over_limit() || !self.out.unsupported.is_empty() { return Ok(()); }
        let mut user_impls: Vec<_> = self.r.impls.iter()
            .filter(|imp| !is_library_module(&self.r.modules[imp.module]))
            .map(|imp| (impl_order_key(self.r, self.t, imp), imp))
            .collect();
        user_impls.sort_by(|(a, _), (b, _)| a.cmp(b));
        for (_, imp) in user_impls {
            self.analyze_impl(imp, impl_method_decls)?;
            if self.budget.over_limit() || !self.out.unsupported.is_empty() { return Ok(()); }
        }
        let mut user_traits: Vec<_> = self.r.traits.iter()
            .filter(|tr| !is_library_module(&self.r.modules[tr.module]))
            .collect();
        user_traits.sort_by_key(|tr| (module_key(&self.r.modules[tr.module]), tr.name.as_str()));
        for tr in user_traits {
            self.analyze_default_bodies(tr)?;
            if self.budget.over_limit() || !self.out.unsupported.is_empty() { return Ok(()); }
        }
        Ok(())
    }

    /// Build specs for `members`, prepare and register each in a fresh graph
    /// and group, and walk every member's body once. Returns `None` if walking
    /// recorded any `Unsupported`.
    fn walk_group(&mut self, members: &[WalkedDef<'a>]) -> Result<Option<WalkedGroup<'a>>, Unsupported> {
        let mut g = Graph::with_budget(self.budget.clone());
        let mut group = GroupState::new();
        let empty_gen = Rc::new(HashMap::new());
        let mut entries = Vec::with_capacity(members.len());

        for &walked in members {
            let spec = spec_of_def(self.r, self.t, self.sources, walked, &self.budget)?;
            if self.budget.over_limit() {
                return Err(Unsupported::new("too_large", 1));
            }
            let prep = prepare_callable(
                &spec,
                &empty_gen,
                self.r,
                self.t,
                self.sources,
                self.loop_sites,
                &mut self.visited_owners,
                &mut g,
            )?;
            let cid = group.register_callable(&spec, &prep, None, &self.t.param_flow);
            if let WalkedDef::Fn(d, _) | WalkedDef::Test(d, _) | WalkedDef::Prop(d, _) = walked {
                group.scc_defs.insert(d, cid);
            }
            entries.push((cid, spec, prep));
        }

        for &(cid, ref spec, ref prep) in &entries {
            self.walker(spec.source, &mut group, &mut g, prep.must_finish)
                .walk_callable_body(cid, spec, prep);
            if self.budget.over_limit() || !self.out.unsupported.is_empty() {
                return Ok(None);
            }
        }

        Ok(Some(WalkedGroup { g, group, entries }))
    }

    fn analyze_scc(
        &mut self,
        members: &[WalkedDef<'a>],
        inv_types: &[(DefId, TypeId, &'a [Invariant])],
    ) -> Result<(), Unsupported> {
        let Some(WalkedGroup { mut g, mut group, entries }) = self.walk_group(members)? else {
            return Ok(());
        };
        for &(def_id, tid, invs) in inv_types {
            let source = self.r.def(def_id).source;
            self.walker(source, &mut group, &mut g, QId::FINISHES)
                .walk_type_invariants(tid, invs);
            if self.budget.over_limit() || !self.out.unsupported.is_empty() {
                return Ok(());
            }
        }
        let (mut sinks, loops, hits) = self.close_and_judge(&group, &mut g);
        if self.budget.over_limit() {
            return Ok(());
        }
        let mut def_entries = Vec::new();
        for &(cid, ref spec, _) in &entries {
            let SummaryOrigin::Def(d) = spec.origin else { continue };
            let rec = &group.callables[cid.0];
            let summary = solve_summary(
                rec.origin,
                rec.interface.clone(),
                rec.goals.clone(),
                rec.own_params.clone(),
                rec.slots.clone(),
                rec.own,
                rec.is_total,
                |u| sinks.is_handed_in(rec.id, u),
                |q| sinks.is_nested(rec.id, q),
                rec.mark,
                &loops,
                &g,
            );
            if g.over_limit() {
                return Ok(());
            }
            self.summaries.insert(ValueRef::Def(d), summary);
            if self.ways.is_some() {
                def_entries.push((d, rec.id));
            }
        }
        if !def_entries.is_empty() || !hits.is_empty() {
            let slots =
                group.callables.iter().map(|rec| rec.slots.iter().map(|s| s.q).collect()).collect();
            let id = g.budget().next_solved_id();
            g.release_solver_tables();
            sinks.release_solver_tables();
            let inside = Rc::new(Solved { id, graph: g, sinks, slots });
            for (d, cid) in def_entries {
                self.record_summary(ValueRef::Def(d), Some(Rc::clone(&inside)), cid);
            }
            self.record_group_pending_ways(&inside, hits);
        }
        Ok(())
    }

    /// Meet the scheme goals of the program's entry `main` once at its default
    /// arguments, as the runtime entry wrapper invokes `main` without any
    /// source call site.
    fn check_entry_goals(&mut self) -> Result<(), Unsupported> {
        let Some(main_def) = self.r.entry_main() else {
            return Ok(());
        };
        let di = self.r.def(main_def);
        if is_library_module(&self.r.modules[di.module]) {
            return Ok(());
        }
        let Some(f) = self.r.fn_decl(main_def) else {
            return Ok(());
        };
        let Some(summary) = self.summaries.get(&ValueRef::Def(main_def)).cloned() else {
            return Ok(());
        };
        if summary.goals.is_empty() {
            return Ok(());
        }
        let line = self.line(di.source, f.name_span);
        let sc = self
            .t
            .schemes
            .get(&main_def)
            .ok_or_else(|| Unsupported::new("missing_scheme", line))?;
        let default_args: Vec<Ty> = sc
            .kinds
            .iter()
            .map(|k| if k.is_row() { Ty::RowEmpty } else { Ty::unit() })
            .collect();
        let mut g = Graph::with_budget(self.budget.clone());
        g.set_source(di.source);
        let sink = g.fresh();
        if g.over_limit() {
            return Err(Unsupported::new("too_large", 1));
        }
        let empty_gen = HashMap::new();
        let mut ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &empty_gen,
            must_finish: sink,
            source: di.source,
            span: f.name_span,
            line,
            decl_args: None,
            from_two_decls: false,
        };
        let (_, main_goals) =
            instantiate_summary(&summary, &default_args, f.name_span, false, &mut ctx, &mut g)?;
        meet_goals(main_goals, sink, &[], None, &ctx, &mut self.goals, &mut g)?;
        let loops = LoopReach::of(&g);
        if g.over_limit() {
            return Err(Unsupported::new("too_large", 1));
        }
        let owner = OwnerKind::Fn(f.name.clone());
        if let Some(obj) = judge_owner(&loops, &[sink], &owner, di.source, f.name_span, self.sources)
        {
            let already = self.out.objections.iter().any(|o| {
                o.owner == obj.owner
                    && o.owner_source == obj.owner_source
                    && o.owner_span == obj.owner_span
            });
            if !already {
                let obj_index = self.out.objections.len();
                let seed = obj.seed;
                self.out.objections.push(obj);
                self.record_single_sink_pending_way(obj_index, g, sink, seed);
            }
        }
        Ok(())
    }

    /// Meet `Display` for each non-`String` `Throw[t]` error type that the
    /// program's entry `main` lets escape, matching the entry wrapper's error
    /// formatting without adding that demand to `main`'s summary for ordinary
    /// callers.
    fn check_entry_throws(&mut self) -> Result<(), Unsupported> {
        let Some(main_def) = self.r.entry_main() else {
            return Ok(());
        };
        let di = self.r.def(main_def);
        if is_library_module(&self.r.modules[di.module]) {
            return Ok(());
        }
        let Some(f) = self.r.fn_decl(main_def) else {
            return Ok(());
        };
        let line = self.line(di.source, f.name_span);
        let sc = self
            .t
            .schemes
            .get(&main_def)
            .ok_or_else(|| Unsupported::new("missing_scheme", line))?;
        let default_args: Vec<Ty> = sc
            .kinds
            .iter()
            .map(|k| if k.is_row() { Ty::RowEmpty } else { Ty::unit() })
            .collect();
        let fty = zonk_ty(self.t, &sc.ty.instantiate(&default_args)).map_vars(&mut |x| match x {
            Ty::Var(v) => Some(match self.t.subst.var_kind(*v) {
                Kind::RecordRow | Kind::EffectRow => Ty::RowEmpty,
                Kind::Type => Ty::unit(),
            }),
            _ => None,
        });
        let shown = self.r.uncaught_throw_types(Some(&fty));
        if shown.is_empty() {
            return Ok(());
        }
        let Some(throw_id) = self.r.std_throw_effect() else {
            return Ok(());
        };
        let Some(summary) = self.summaries.get(&ValueRef::Def(main_def)).cloned() else {
            return Err(Unsupported::new("missing_entry_summary", line));
        };
        let Ty::Fn(_, _, row) = &fty else {
            return Err(Unsupported::new("non_fn_scheme", line));
        };

        let mut g = Graph::with_budget(self.budget.clone());
        g.set_source(di.source);
        let mut group = GroupState::new();
        let sink = g.fresh();
        if g.over_limit() {
            return Ok(());
        }
        let empty_gen = HashMap::new();
        let mut ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &empty_gen,
            must_finish: sink,
            source: di.source,
            span: f.name_span,
            line,
            decl_args: None,
            from_two_decls: false,
        };
        let (main_copy, _) =
            instantiate_summary(&summary, &default_args, f.name_span, false, &mut ctx, &mut g)?;
        let QTy::Fn(main_fn) = main_copy else {
            return Err(Unsupported::new("non_fn_scheme", line));
        };
        let main_erow = main_fn.row();

        let (mut row_labels, _) = row.row_parts();
        row_labels.retain(|(l, args)| {
            !is_ignored_effect_label(self.r, l) && !args.is_empty() && !label_base(l).1
        });
        if row_labels.len() != main_erow.len() {
            return Err(Unsupported::new("entry_row_mismatch", line));
        }

        for ((_, args), elabel) in row_labels.iter().zip(main_erow.iter_labels()) {
            if elabel.effect != throw_id {
                continue;
            }
            let ([err_ty], [QArg::Ty(err_qty)]) = (args.as_slice(), &*elabel.args.nodes)
            else {
                return Err(Unsupported::new("malformed_effect_label", line));
            };
            if !shown.contains(err_ty) {
                continue;
            }
            self.walker(di.source, &mut group, &mut g, sink)
                .meet_display(err_ty, err_qty.clone(), None, f.name_span);
            if self.budget.over_limit() || !self.out.unsupported.is_empty() {
                return Ok(());
            }
        }

        let loops = LoopReach::of(&g);
        if g.over_limit() {
            return Ok(());
        }
        let owner = OwnerKind::Fn(f.name.clone());
        if let Some(obj) = judge_owner(&loops, &[sink], &owner, di.source, f.name_span, self.sources)
        {
            let already = self.out.objections.iter().any(|o| {
                o.owner == obj.owner
                    && o.owner_source == obj.owner_source
                    && o.owner_span == obj.owner_span
            });
            if !already {
                let obj_index = self.out.objections.len();
                let seed = obj.seed;
                self.out.objections.push(obj);
                self.record_single_sink_pending_way(obj_index, g, sink, seed);
            }
        }
        Ok(())
    }

    /// Prepare and walk one impl method or default body in its own group, build
    /// the declaration arguments for trait method `(tr, mi)`, fit one synthetic
    /// copy into the method's declared type, and close and judge the group.
    ///
    /// When `written_total_only` is true (an impl method wrote `total` on a
    /// trait method that is not `total`), the copy's own qualifier is also
    /// directed into `prep.must_finish` so parameters or head types from the
    /// declaration cannot loop through the impl's own `total` promise.
    fn walk_and_fit_method(
        &mut self,
        walked: WalkedDef<'a>,
        tr: TraitId,
        mi: u32,
        written_total_only: bool,
        build_decl_args: impl FnOnce(QId, &[Ty], &mut Graph) -> Result<(QArgs, Vec<Goal>), Unsupported>,
    ) -> Result<(), Unsupported> {
        let Some(WalkedGroup { mut g, mut group, entries }) = self.walk_group(&[walked])? else {
            return Ok(());
        };
        let (cid, spec, prep) = &entries[0];
        let line = self.line(spec.source, spec.name_span);
        let gvs: Vec<Ty> = spec.own_params.iter().filter_map(|(v, _, _)| v.clone()).collect();
        let (decl_args, decl_goals) = build_decl_args(prep.must_finish, &gvs, &mut g)?;
        let declared =
            read_method_decl(self.r, self.t, tr, mi, &decl_args, prep.must_finish, line, &mut g)?;
        {
            let mut walker = self.walker(spec.source, &mut group, &mut g, prep.must_finish);
            // The copy's type arguments are the method's own body variables, so
            // the method's `gen_map` must be active while allocating the copy.
            walker.gen_map = Rc::clone(&prep.gen_map);
            if !decl_goals.is_empty() {
                walker.bound_frames.push(BoundFrame::new(decl_goals));
            }
            let copy = walker.use_group_callable(*cid, &gvs, prep.must_finish, None, spec.name_span);
            if walker.g.over_limit() || !walker.unsupported.is_empty() {
                return Ok(());
            }
            walker.fit(&copy, &declared, EdgeWhy::Annotation(spec.name_span), spec.name_span);
            if written_total_only && !walker.g.over_limit() {
                if let QTy::Fn(f) = &copy {
                    walker.g.edge(f.own(), prep.must_finish, EdgeWhy::ClosedOwner(spec.name_span));
                }
            }
        }
        if self.budget.over_limit() || !self.out.unsupported.is_empty() {
            return Ok(());
        }
        let (mut sinks, _, hits) = self.close_and_judge(&group, &mut g);
        if !self.budget.over_limit() && !hits.is_empty() {
            let slots =
                group.callables.iter().map(|rec| rec.slots.iter().map(|s| s.q).collect()).collect();
            let id = g.budget().next_solved_id();
            g.release_solver_tables();
            sinks.release_solver_tables();
            let solved = Rc::new(Solved { id, graph: g, sinks, slots });
            self.record_group_pending_ways(&solved, hits);
        }
        Ok(())
    }

    /// Walk and judge every method of a non-library `impl` against its trait
    /// declaration at the impl's written head and associated types.
    fn analyze_impl(
        &mut self,
        imp: &ImplInfo,
        impl_method_decls: &HashMap<DefId, &'a FnDecl>,
    ) -> Result<(), Unsupported> {
        let imp_def = self.r.def(imp.def);
        let imp_source = self.r.modules[imp.module].source;
        let imp_line = self.line(imp_source, imp_def.span);
        let tr = imp.trait_id.ok_or_else(|| Unsupported::new("missing_impl_trait", imp_line))?;
        let head_sc = self
            .t
            .impl_heads
            .get(&imp.id)
            .ok_or_else(|| Unsupported::new("missing_impl_head", imp_line))?;
        let ItemKind::Impl(_) = &self.r.item(imp.def).kind else {
            return Err(Unsupported::new("missing_impl_decl", imp_line));
        };

        let ti = self.r.trait_(tr);
        // Read the impl's own `where` clause once before walking methods so
        // clause checks hold whether or not the impl writes any method.
        {
            let mut g = Graph::with_budget(self.budget.clone());
            g.set_source(imp_source);
            let sink = g.fresh();
            if g.over_limit() {
                return Err(Unsupported::new("too_large", 1));
            }
            let (_, p_args) = init_decl_params(&head_sc.kinds, Some((sink, imp_def.span)), &mut g);
            if g.over_limit() {
                return Err(Unsupported::new("too_large", 1));
            }
            let clause = impl_clause(self.r, self.t, imp.id, head_sc, Vec::new());
            let empty_gen = HashMap::new();
            let mut clause_ctx = QualCtx {
                r: self.r,
                t: self.t,
                gen_map: &empty_gen,
                must_finish: sink,
                source: imp_source,
                span: imp_def.span,
                line: imp_line,
                decl_args: Some(&p_args),
                from_two_decls: false,
            };
            let sg = scheme_goals(&clause, &[], &mut clause_ctx, &mut g)?;
            if !sg.unproved.is_empty() {
                meet_goals(sg.unproved, sink, &[], None, &clause_ctx, &mut self.goals, &mut g)?;
            }
            let loops = LoopReach::of(&g);
            if g.over_limit() {
                return Err(Unsupported::new("too_large", 1));
            }
            let owner = OwnerKind::Impl(ti.name.clone());
            if let Some(obj) =
                judge_owner(&loops, &[sink], &owner, imp_source, imp_def.span, self.sources)
            {
                let obj_index = self.out.objections.len();
                let seed = obj.seed;
                self.out.objections.push(obj);
                self.record_single_sink_pending_way(obj_index, g, sink, seed);
            }
        }
        let impl_ctx = ImplDeclCtx {
            r: self.r,
            t: self.t,
            imp,
            impl_trait: tr,
            head_sc,
        };
        let mut methods: Vec<(&str, DefId)> =
            imp.methods.iter().map(|(name, d)| (name.as_str(), *d)).collect();
        methods.sort_by_key(|&(name, _)| name);
        for (method_name, d) in methods {
            let di = self.r.def(d);
            let f = impl_method_decls[&d];
            let method_line = self.line(di.source, f.name_span);
            let mi = ti
                .methods
                .iter()
                .position(|m| m.name == method_name)
                .ok_or_else(|| Unsupported::new("missing_trait_method", method_line))?
                as u32;
            let ms = self
                .t
                .method_schemes
                .get(&(tr, mi))
                .ok_or_else(|| Unsupported::new("missing_method_scheme", method_line))?;
            let t = self.t;
            self.walk_and_fit_method(
                WalkedDef::ImplMethod { def: d, f, tr: ti },
                tr,
                mi,
                self.r.must_finish(f) == Some(MustFinish::Written),
                |sink, gvs, g| {
                    let sc = &t.schemes[&d];
                    impl_ctx.method_decl_args(sc, ms, gvs, f.name_span, sink, method_line, g)
                },
            )?;
            if self.budget.over_limit() || !self.out.unsupported.is_empty() {
                return Ok(());
            }
        }
        Ok(())
    }

    /// Walk and judge every default method body of a non-library `trait`
    /// against its declaration at the trait's own variables (checked once
    /// whether or not any impl inherits it), in canonical method-name order
    /// while preserving each method's original index for `method_schemes` and
    /// [`WalkedDef::TraitDefault`].
    fn analyze_default_bodies(&mut self, tr: &'a TraitInfo) -> Result<(), Unsupported> {
        let mut defaults: Vec<_> = tr
            .methods
            .iter()
            .enumerate()
            .filter_map(|(i, m)| m.default_body.as_ref().map(|body| (i as u32, m, body)))
            .collect();
        defaults.sort_by_key(|&(_, m, _)| m.name.as_str());
        for (mi, m, body) in defaults {
            let t = self.t;
            self.walk_and_fit_method(
                WalkedDef::TraitDefault { tr, mi, m, body },
                tr.id,
                mi,
                false,
                |sink, _, g| {
                    let ms = &t.method_schemes[&(tr.id, mi)];
                    let args = init_decl_params(&ms.kinds, Some((sink, m.name_span)), g).1;
                    if g.over_limit() {
                        return Err(Unsupported::new("too_large", 1));
                    }
                    Ok((args, Vec::new()))
                },
            )?;
            if self.budget.over_limit() || !self.out.unsupported.is_empty() {
                return Ok(());
            }
        }
        Ok(())
    }
}

/// Canonical identity of a loaded module, independent of load order or spans.
pub(crate) type ModuleKey<'a> = (Option<&'a str>, bool, &'a [String]);

pub(crate) fn module_key(m: &LoadedModule) -> ModuleKey<'_> {
    (m.origin.package.as_deref(), m.origin.is_dep, m.path.as_slice())
}

type OwnedModuleKey = (Option<String>, bool, Vec<String>);

fn owned_module_key(m: &LoadedModule) -> OwnedModuleKey {
    (m.origin.package.clone(), m.origin.is_dep, m.path.clone())
}

/// Canonical identity of an effect label inside an effect row.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum CanonEffectLabel {
    Effect {
        module: OwnedModuleKey,
        name: String,
        instanced: bool,
    },
    Special {
        label: String,
        instanced: bool,
    },
}

/// Canonical structural key for a type after substitution.
///
/// Built directly from `Ty` rather than a diagnostic printer so no module
/// qualifier, effect identity, or deep subtree is dropped or truncated, and no
/// allocation-order variable id or source position breaks a tie.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum CanonTy {
    Var(u32),
    Rigid(u32),
    Gen(u32),
    Builtin(TyCon, Vec<CanonTy>),
    Adt {
        module: OwnedModuleKey,
        name: String,
        args: Vec<CanonTy>,
    },
    Cap {
        module: OwnedModuleKey,
        name: String,
        args: Vec<CanonTy>,
    },
    Fn(Vec<CanonTy>, Box<CanonTy>, Box<CanonTy>),
    Tuple(Vec<CanonTy>),
    Record(Box<CanonTy>),
    RecordRow(Vec<(String, Vec<CanonTy>)>, Box<CanonTy>),
    EffectRow(Vec<(CanonEffectLabel, Vec<CanonTy>)>, Box<CanonTy>),
    RowEmpty,
    Error,
}

fn resolve_ty<'a>(subst: &'a Subst, mut ty: &'a Ty) -> &'a Ty {
    while let Ty::Var(v) = ty {
        match subst.var_binding(*v) {
            Some(bound) => ty = bound,
            None => break,
        }
    }
    ty
}

struct CanonTyCtx<'a> {
    r: &'a Resolved,
    subst: &'a Subst,
    vars: HashMap<u32, u32>,
    rigids: HashMap<u32, u32>,
    base_gens: Option<&'a HashMap<u32, u32>>,
    gens: HashMap<u32, u32>,
    newly_numbered: Option<Vec<u32>>,
}

impl<'a> CanonTyCtx<'a> {
    fn var_idx(&mut self, v: u32) -> u32 {
        let next = self.vars.len() as u32;
        *self.vars.entry(v).or_insert(next)
    }

    fn rigid_idx(&mut self, v: u32) -> u32 {
        let next = self.rigids.len() as u32;
        *self.rigids.entry(v).or_insert(next)
    }

    fn gen_idx(&mut self, i: u32) -> u32 {
        if let Some(base) = self.base_gens {
            if let Some(&idx) = base.get(&i) {
                return idx;
            }
            let base_len = base.len() as u32;
            let next = base_len + self.gens.len() as u32;
            return *self.gens.entry(i).or_insert(next);
        }
        let next = self.gens.len() as u32;
        match self.gens.entry(i) {
            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(next);
                if let Some(newly) = &mut self.newly_numbered {
                    newly.push(i);
                }
                next
            }
        }
    }

    fn effect_label(&self, raw: &str) -> CanonEffectLabel {
        let (base, instanced) = label_base(raw);
        if let Some(eid) = self.r.effect_by_label(base) {
            let ei = self.r.effect(eid);
            CanonEffectLabel::Effect {
                module: owned_module_key(&self.r.modules[ei.module]),
                name: ei.name.clone(),
                instanced,
            }
        } else {
            CanonEffectLabel::Special { label: base.to_string(), instanced }
        }
    }

    fn build(&mut self, ty: &'a Ty, is_record_row: bool) -> CanonTy {
        let subst = self.subst;
        let ty = resolve_ty(subst, ty);
        match ty {
            Ty::Var(v) => CanonTy::Var(self.var_idx(*v)),
            Ty::Rigid(v) => CanonTy::Rigid(self.rigid_idx(*v)),
            Ty::Gen(i) => CanonTy::Gen(self.gen_idx(*i)),
            Ty::Error => CanonTy::Error,
            Ty::RowEmpty => CanonTy::RowEmpty,
            Ty::Con(TyCon::Adt(tid), args) => {
                let ti = self.r.ty(*tid);
                let module = owned_module_key(&self.r.modules[ti.module]);
                let name = ti.name.clone();
                let cargs = args
                    .iter()
                    .enumerate()
                    .map(|(i, a)| self.build(a, ti.param_kinds.get(i) == Some(&Kind::RecordRow)))
                    .collect();
                CanonTy::Adt { module, name, args: cargs }
            }
            Ty::Con(TyCon::Cap(eid), args) => {
                let ei = self.r.effect(*eid);
                let module = owned_module_key(&self.r.modules[ei.module]);
                let name = ei.name.clone();
                let cargs = args
                    .iter()
                    .enumerate()
                    .map(|(i, a)| self.build(a, ei.param_kinds.get(i) == Some(&Kind::RecordRow)))
                    .collect();
                CanonTy::Cap { module, name, args: cargs }
            }
            Ty::Con(con, args) => {
                CanonTy::Builtin(*con, args.iter().map(|a| self.build(a, false)).collect())
            }
            Ty::Tuple(items) if items.is_empty() => CanonTy::Builtin(TyCon::Unit, Vec::new()),
            Ty::Tuple(items) => {
                CanonTy::Tuple(items.iter().map(|a| self.build(a, false)).collect())
            }
            Ty::Fn(params, ret, row) => CanonTy::Fn(
                params.iter().map(|p| self.build(p, false)).collect(),
                Box::new(self.build(ret, false)),
                Box::new(self.build(row, false)),
            ),
            Ty::Record(row) => CanonTy::Record(Box::new(self.build(row, true))),
            Ty::RowExt(..) => {
                let mut cur = ty;
                if is_record_row {
                    let mut raw_fields: Vec<(&str, &'a [Ty])> = Vec::new();
                    while let Ty::RowExt(label, args, rest) = cur {
                        raw_fields.push((label.as_str(), args.as_slice()));
                        cur = resolve_ty(subst, rest);
                    }
                    raw_fields.sort_by_key(|&(label, _)| label);
                    let fields = raw_fields
                        .into_iter()
                        .map(|(label, args)| {
                            (label.to_string(), args.iter().map(|a| self.build(a, false)).collect())
                        })
                        .collect();
                    let tail = self.build(cur, true);
                    CanonTy::RecordRow(fields, Box::new(tail))
                } else {
                    let mut raw_labels: Vec<(CanonEffectLabel, &'a [Ty])> = Vec::new();
                    while let Ty::RowExt(label, args, rest) = cur {
                        raw_labels.push((self.effect_label(label), args.as_slice()));
                        cur = resolve_ty(subst, rest);
                    }
                    raw_labels.sort_by(|(a, _), (b, _)| a.cmp(b));
                    let mut labels: Vec<(CanonEffectLabel, Vec<CanonTy>)> = raw_labels
                        .into_iter()
                        .map(|(clabel, args)| {
                            (clabel, args.iter().map(|a| self.build(a, false)).collect())
                        })
                        .collect();
                    labels.sort();
                    let tail = self.build(cur, false);
                    CanonTy::EffectRow(labels, Box::new(tail))
                }
            }
        }
    }
}

pub(crate) fn canonical_ty_key<'a>(r: &'a Resolved, subst: &'a Subst, ty: &'a Ty) -> CanonTy {
    let mut ctx = CanonTyCtx {
        r,
        subst,
        vars: HashMap::new(),
        rigids: HashMap::new(),
        base_gens: None,
        gens: HashMap::new(),
        newly_numbered: None,
    };
    ctx.build(ty, false)
}

/// Canonical sort key for an `impl` block, independent of source position and
/// allocation-order ids.
///
/// Two distinct valid impls cannot share a key:
/// - `impl_module`: distinguishes impls declared in different modules (including
///   across packages and dependencies).
/// - `trait_key`: holds the trait's own `(package, is_dep, module path)` and
///   name, distinguishing same-named traits from different modules.
/// - `head`: structural key of the impl's head type after substitution. Data
///   types (`TyCon::Adt`) carry their own module and name; type and row aliases
///   are already expanded into `Typed.impl_heads` by inference; capabilities
///   (`TyCon::Cap`) carry their effect's module and name; effect labels in rows
///   are resolved through `Resolved::effect_by_label` to their effect's own
///   module, name, and instance flag (never display names or `#n` suffixes);
///   record fields and effect labels are sorted canonically; and type/row
///   parameters are normalized by first appearance. Coherence forbids two
///   distinct impls of the same trait with the same head type.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ImplOrderKey {
    impl_module: OwnedModuleKey,
    trait_key: Option<(OwnedModuleKey, String)>,
    head: Option<CanonTy>,
}

/// Canonical sort key for a trait, independent of `TraitId` numbering.
fn trait_order_key(r: &Resolved, tr: TraitId) -> (OwnedModuleKey, String) {
    let ti = r.trait_(tr);
    (owned_module_key(&r.modules[ti.module]), ti.name.clone())
}

/// Canonical sort key for one bound or associated-type entry of a [`Scheme`]:
/// trait `(module, name)`, subject structural key (with the scheme's own
/// quantified parameters normalized by first appearance in `sc.ty`), and
/// associated-type name (plus value structural key when present).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SchemeGoalOrderKey {
    trait_key: (OwnedModuleKey, String),
    subject: CanonTy,
    assoc_name: Option<String>,
    assoc_val: Option<CanonTy>,
}

/// Collect every distinct `Ty::Gen` reachable in `ty` (after substitution)
/// that does not yet have a number in `numbered`.
fn unnumbered_gens(subst: &Subst, ty: &Ty, numbered: &HashMap<u32, u32>) -> Vec<u32> {
    let mut out = Vec::new();
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        match resolve_ty(subst, cur) {
            Ty::Gen(i) => {
                if !numbered.contains_key(i) {
                    out.push(*i);
                }
            }
            Ty::Var(_) | Ty::Rigid(_) | Ty::RowEmpty | Ty::Error => {}
            Ty::Con(_, args) | Ty::Tuple(args) => stack.extend(args.iter()),
            Ty::Fn(ps, ret, row) => {
                stack.extend(ps.iter());
                stack.push(ret);
                stack.push(row);
            }
            Ty::Record(row) => stack.push(row),
            Ty::RowExt(_, args, rest) => {
                stack.extend(args.iter());
                stack.push(rest);
            }
        }
    }
    if out.len() > 1 {
        out.sort_unstable();
        out.dedup();
    }
    out
}

/// Build a canonical key closure for goal entries of `sc`, numbering `Gen`
/// variables by first appearance in `sc.ty` and then via a canonical priority
/// queue over associated-type equations whose subject is fully numbered.
/// Lookups read the completed table by reference without copying it per bound.
pub(crate) fn scheme_goal_order_key<'a>(
    r: &'a Resolved,
    t: &'a Typed,
    sc: &'a Scheme,
) -> impl Fn(TraitId, &Ty, Option<(&str, &Ty)>) -> SchemeGoalOrderKey + 'a {
    let mut base = CanonTyCtx {
        r,
        subst: &t.subst,
        vars: HashMap::new(),
        rigids: HashMap::new(),
        base_gens: None,
        gens: HashMap::new(),
        newly_numbered: None,
    };
    let _ = base.build(&sc.ty, false);
    let mut base_gens = base.gens;

    let eqs: Vec<(TraitId, &Ty, &str, &Ty)> = sc
        .preds
        .iter()
        .filter_map(|pred| match pred {
            Pred::AssocEq(owner, subj, name, val) => Some((*owner, subj, name.as_str(), val)),
            _ => None,
        })
        .collect();
    if !eqs.is_empty() {
        type ReadyAssocEq<'b> = ((OwnedModuleKey, String), CanonTy, &'b str, usize);
        let mut remaining: Vec<usize> = vec![0; eqs.len()];
        let mut waiters: DetHashMap<u32, Vec<usize>> = DetHashMap::default();
        let mut ready: BinaryHeap<Reverse<ReadyAssocEq<'_>>> = BinaryHeap::new();

        let make_ready_key = |idx: usize, numbered: &HashMap<u32, u32>| {
            let (owner, subj, name, _) = eqs[idx];
            let mut ctx = CanonTyCtx {
                r,
                subst: &t.subst,
                vars: HashMap::new(),
                rigids: HashMap::new(),
                base_gens: Some(numbered),
                gens: HashMap::new(),
                newly_numbered: None,
            };
            let subj_key = ctx.build(subj, false);
            Reverse((trait_order_key(r, owner), subj_key, name, idx))
        };

        for (idx, &(_, subj, _, _)) in eqs.iter().enumerate() {
            let missing = unnumbered_gens(&t.subst, subj, &base_gens);
            if missing.is_empty() {
                ready.push(make_ready_key(idx, &base_gens));
            } else {
                remaining[idx] = missing.len();
                for g in missing {
                    waiters.entry(g).or_default().push(idx);
                }
            }
        }

        while let Some(Reverse((_, _, _, idx))) = ready.pop() {
            let (_, _, _, val) = eqs[idx];
            let mut num_ctx = CanonTyCtx {
                r,
                subst: &t.subst,
                vars: HashMap::new(),
                rigids: HashMap::new(),
                base_gens: None,
                gens: base_gens,
                newly_numbered: Some(Vec::new()),
            };
            let _ = num_ctx.build(val, false);
            base_gens = num_ctx.gens;
            let newly = num_ctx.newly_numbered.unwrap_or_default();
            for g in newly {
                if let Some(waiting_eqs) = waiters.remove(&g) {
                    for w_idx in waiting_eqs {
                        remaining[w_idx] -= 1;
                        if remaining[w_idx] == 0 {
                            ready.push(make_ready_key(w_idx, &base_gens));
                        }
                    }
                }
            }
        }
    }

    move |tr, subject, assoc| {
        let mut ctx = CanonTyCtx {
            r,
            subst: &t.subst,
            vars: HashMap::new(),
            rigids: HashMap::new(),
            base_gens: Some(&base_gens),
            gens: HashMap::new(),
            newly_numbered: None,
        };
        let subject = ctx.build(subject, false);
        let (assoc_name, assoc_val) = match assoc {
            Some((name, val)) => (Some(name.to_string()), Some(ctx.build(val, false))),
            None => (None, None),
        };
        SchemeGoalOrderKey { trait_key: trait_order_key(r, tr), subject, assoc_name, assoc_val }
    }
}

pub(crate) fn impl_order_key(r: &Resolved, t: &Typed, imp: &ImplInfo) -> ImplOrderKey {
    let impl_module = owned_module_key(&r.modules[imp.module]);
    let trait_key = imp.trait_id.map(|tr| trait_order_key(r, tr));
    let head = t.impl_heads.get(&imp.id).map(|sc| canonical_ty_key(r, &t.subst, &sc.ty));
    ImplOrderKey { impl_module, trait_key, head }
}

/// Canonical order key for a walked definition that does not depend on source
/// position or `DefId` numbering.
pub(crate) type DefOrderKey<'a> = (ModuleKey<'a>, u8, &'a str, &'a str);

pub(crate) fn def_id_order_key<'a>(r: &'a Resolved, d: DefId) -> DefOrderKey<'a> {
    let di = r.def(d);
    let m = module_key(&r.modules[di.module]);
    match di.kind {
        DefKind::Fn => (m, 0, di.qualified.as_str(), ""),
        DefKind::Let => (m, 1, di.qualified.as_str(), ""),
        DefKind::Test => match &r.item(d).kind {
            ItemKind::Test(td) => (m, 2, td.name.as_str(), ""),
            _ => (m, 2, di.qualified.as_str(), ""),
        },
        DefKind::Prop => match &r.item(d).kind {
            ItemKind::Prop(pd) => (m, 3, pd.name.as_str(), ""),
            _ => (m, 3, di.qualified.as_str(), ""),
        },
        DefKind::ImplMethod => (m, 4, di.qualified.as_str(), ""),
        _ => (m, 6, di.qualified.as_str(), ""),
    }
}

pub(crate) fn proof_owner_order_key<'a>(
    r: &'a Resolved,
    sp: &crate::infer::SiteProof,
) -> (Option<DefOrderKey<'a>>, usize) {
    if let Some((tr, mi)) = sp.default {
        let ti = r.trait_(tr);
        let m = module_key(&r.modules[ti.module]);
        let (mname, start) =
            ti.methods.get(mi as usize).map_or(("", 0), |tm| (tm.name.as_str(), tm.span.start));
        return (Some((m, 5, ti.name.as_str(), mname)), start);
    }
    if let Some(d) = sp.def {
        return (Some(def_id_order_key(r, d)), r.def(d).span.start);
    }
    (None, 0)
}

fn def_order_key<'a>(r: &'a Resolved, walked: WalkedDef<'a>) -> DefOrderKey<'a> {
    match walked {
        WalkedDef::Fn(d, _)
        | WalkedDef::Let(d, _)
        | WalkedDef::Test(d, _)
        | WalkedDef::Prop(d, _)
        | WalkedDef::ImplMethod { def: d, .. } => def_id_order_key(r, d),
        WalkedDef::TraitDefault { tr, m, .. } => {
            (module_key(&r.modules[tr.module]), 5, tr.name.as_str(), m.name.as_str())
        }
    }
}

fn def_generic_vars(t: &Typed, d: DefId) -> Vec<Ty> {
    t.generic_vars.get(&d).map(|vs| zonk_tys(t, vs)).unwrap_or_default()
}

struct BodySig {
    param_tys: Vec<Ty>,
    ret_ty: Ty,
    row_ty: Ty,
    own_params: Vec<(Option<Ty>, u32, Kind)>,
}

/// Instantiate `sc` with its body variables `gvs`, split into `(params, ret,
/// row)`, and pair each quantified parameter with its body variable.
fn scheme_body_sig(
    t: &Typed,
    sc: &Scheme,
    gvs: &[Ty],
    line: usize,
) -> Result<BodySig, Unsupported> {
    let body_fty = if gvs.is_empty() { sc.ty.clone() } else { sc.ty.instantiate(gvs) };
    let Ty::Fn(ps, rt, row) = zonk_ty(t, &body_fty) else {
        return Err(Unsupported::new("non_fn_scheme", line));
    };
    let own_params = sc
        .kinds
        .iter()
        .enumerate()
        .map(|(i, &k)| (gvs.get(i).cloned(), i as u32, k))
        .collect();
    Ok(BodySig { param_tys: ps, ret_ty: *rt, row_ty: *row, own_params })
}

fn ty_mentions_gen(ty: &Ty, idx: u32) -> bool {
    let mut found = false;
    ty.walk(&mut |t| {
        if matches!(t, Ty::Gen(i) if *i == idx) {
            found = true;
        }
    });
    found
}

/// Shared impl-side context for reading an impl's written head and associated
/// types when building declaration arguments for its methods.
struct ImplDeclCtx<'a> {
    r: &'a Resolved,
    t: &'a Typed,
    imp: &'a ImplInfo,
    impl_trait: TraitId,
    head_sc: &'a Scheme,
}

/// Record `arg` for parameter `idx` of an owner impl's head, reporting
/// `owner_head_arg_conflict` if the same parameter is met twice with different
/// nodes.
fn bind_matched_arg(
    idx: u32,
    expected: Kind,
    arg: QArg,
    kinds: &[Kind],
    matched: &mut [Option<QArg>],
    line: usize,
) -> Result<(), Unsupported> {
    let i = idx as usize;
    if kinds.get(i) != Some(&expected) {
        return Err(Unsupported::new("owner_head_shape_mismatch", line));
    }
    match &matched[i] {
        None => {
            matched[i] = Some(arg);
            Ok(())
        }
        Some(prev) if *prev == arg => Ok(()),
        Some(_) => Err(Unsupported::new("owner_head_arg_conflict", line)),
    }
}

/// Match an owner impl's head `pat` against a subtrait impl's already-read
/// written head `q`, binding the owner's parameters directly to `q`'s nodes so
/// written marks on a more specific subtrait head are preserved without
/// re-qualifying unwritten function types. Reports any shape mismatch or
/// duplicate variable bound to different nodes.
fn match_head_args(
    r: &Resolved,
    pat: &Ty,
    actual: Option<&Ty>,
    q: &QTy,
    kinds: &[Kind],
    matched: &mut [Option<QArg>],
    line: usize,
) -> Result<(), Unsupported> {
    match pat {
        Ty::Gen(i) => bind_matched_arg(*i, Kind::Type, QArg::Ty(q.clone()), kinds, matched, line),
        Ty::Con(TyCon::Array, a1) => match q {
            QTy::Array(a) if a1.len() == 1 => {
                let act = match actual {
                    Some(Ty::Con(TyCon::Array, b1)) => b1.first(),
                    _ => None,
                };
                match_head_args(r, &a1[0], act, a.elem(), kinds, matched, line)
            }
            // `Plain` arm: reads `actual` as `TyCon::Array`, reporting `owner_head_shape_mismatch`.
            QTy::Plain if a1.len() == 1 => match actual {
                Some(Ty::Con(TyCon::Array, b1)) if b1.len() == 1 => {
                    match_head_args(r, &a1[0], Some(&b1[0]), &QTy::Plain, kinds, matched, line)
                }
                _ => Err(Unsupported::new("owner_head_shape_mismatch", line)),
            },
            _ => Err(Unsupported::new("owner_head_shape_mismatch", line)),
        },
        Ty::Con(
            con @ (TyCon::Unit
            | TyCon::Int
            | TyCon::Float
            | TyCon::I8
            | TyCon::I16
            | TyCon::I32
            | TyCon::F32
            | TyCon::U8
            | TyCon::U16
            | TyCon::U32
            | TyCon::U64
            | TyCon::Char
            | TyCon::Bytes
            | TyCon::Never
            | TyCon::Bool
            | TyCon::String
            | TyCon::BF16
            | TyCon::F16
            | TyCon::Fin(_)),
            a1,
        ) => {
            // `Plain` arm: reads `actual` as the same primitive constructor
            // (or empty tuple for `Unit`), reporting `owner_head_shape_mismatch`.
            let actual_ok = match actual {
                None => true,
                Some(Ty::Con(c2, a2)) => c2 == con && a2.is_empty(),
                Some(Ty::Tuple(bs)) if *con == TyCon::Unit && bs.is_empty() => true,
                Some(_) => false,
            };
            if a1.is_empty() && matches!(q, QTy::Plain) && actual_ok {
                Ok(())
            } else {
                Err(Unsupported::new("owner_head_shape_mismatch", line))
            }
        }
        Ty::Con(TyCon::Cap(eff), a1) => match q {
            QTy::Con(c) if c.con() == TyCon::Cap(*eff) && a1.len() == c.args().nodes.len() + 1 => {
                let a2 = c.args();
                let act_args = match actual {
                    Some(Ty::Con(TyCon::Cap(e), bs)) if e == eff => Some(bs.as_slice()),
                    _ => None,
                };
                for (i, (t, qa)) in a1.iter().zip(a2.nodes.iter()).enumerate() {
                    let act = act_args.and_then(|bs| bs.get(i)).or_else(|| a2.tys.get(i));
                    match_head_qarg(r, t, act, qa, kinds, matched, line)?;
                }
                Ok(())
            }
            _ => Err(Unsupported::new("owner_head_shape_mismatch", line)),
        },
        Ty::Con(c1 @ (TyCon::Adt(_) | TyCon::Cont | TyCon::Tensor | TyCon::DynFin), a1) => {
            match q {
                QTy::Con(c) if *c1 == c.con() && a1.len() == c.args().nodes.len() => {
                    let a2 = c.args();
                    let act_args = match actual {
                        Some(Ty::Con(c, bs)) if c == c1 => Some(bs.as_slice()),
                        _ => None,
                    };
                    for (i, (t, qa)) in a1.iter().zip(a2.nodes.iter()).enumerate() {
                        let act = act_args.and_then(|bs| bs.get(i)).or_else(|| a2.tys.get(i));
                        match_head_qarg(r, t, act, qa, kinds, matched, line)?;
                    }
                    Ok(())
                }
                _ => Err(Unsupported::new("owner_head_shape_mismatch", line)),
            }
        }
        Ty::Tuple(a1) => {
            if a1.is_empty() {
                // `Plain` arm: reads `actual` as an empty tuple (or `Unit`),
                // reporting `owner_head_shape_mismatch`.
                let actual_ok = match actual {
                    None => true,
                    Some(Ty::Tuple(bs)) if bs.is_empty() => true,
                    Some(Ty::Con(TyCon::Unit, a2)) if a2.is_empty() => true,
                    Some(_) => false,
                };
                if matches!(q, QTy::Plain) && actual_ok {
                    return Ok(());
                }
                return Err(Unsupported::new("owner_head_shape_mismatch", line));
            }
            match q {
                QTy::Tuple(t) if a1.len() == t.items().len() => {
                    let act_elems = match actual {
                        Some(Ty::Tuple(bs)) if bs.len() == a1.len() => Some(bs.as_slice()),
                        _ => None,
                    };
                    for (i, (pat_t, qt)) in a1.iter().zip(t.items()).enumerate() {
                        match_head_args(r, pat_t, act_elems.map(|bs| &bs[i]), qt, kinds, matched, line)?;
                    }
                    Ok(())
                }
                // `Plain` arm: reads `actual` as `Ty::Tuple` of the same arity,
                // reporting `owner_head_shape_mismatch`.
                QTy::Plain => match actual {
                    Some(Ty::Tuple(bs)) if bs.len() == a1.len() => {
                        for (t, b) in a1.iter().zip(bs) {
                            match_head_args(r, t, Some(b), &QTy::Plain, kinds, matched, line)?;
                        }
                        Ok(())
                    }
                    _ => Err(Unsupported::new("owner_head_shape_mismatch", line)),
                },
                _ => Err(Unsupported::new("owner_head_shape_mismatch", line)),
            }
        }
        Ty::Fn(p1, r1, row1) => match q {
            QTy::Fn(f) if p1.len() == f.params().len() => {
                let (act_ps, act_ret) = match actual {
                    Some(Ty::Fn(ps, rt, _)) if ps.len() == p1.len() => (Some(ps.as_slice()), Some(rt.as_ref())),
                    _ => (None, None),
                };
                for (i, (t, qt)) in p1.iter().zip(f.params()).enumerate() {
                    match_head_args(r, t, act_ps.map(|ps| &ps[i]), qt, kinds, matched, line)?;
                }
                match_head_args(r, r1, act_ret, f.ret(), kinds, matched, line)?;
                match_head_effect_row(r, row1, Some(f.own()), f.row(), kinds, matched, line)
            }
            _ => Err(Unsupported::new("owner_head_shape_mismatch", line)),
        },
        Ty::Record(row1) => match q {
            QTy::Record(rec) => {
                let act_row = match actual {
                    Some(Ty::Record(r2)) => Some(r2.as_ref()),
                    _ => None,
                };
                match_head_record_row(r, row1, act_row, rec.row(), kinds, matched, line)
            }
            // `Plain` arm: reads `actual` as a closed/unmapped `Ty::Record`,
            // reporting `owner_head_shape_mismatch`.
            QTy::Plain => match actual {
                Some(Ty::Record(r2)) => {
                    let (labels, tail) = r2.row_parts();
                    if !matches!(tail, Ty::RowEmpty | Ty::Var(_) | Ty::Rigid(_)) {
                        return Err(Unsupported::new("owner_head_shape_mismatch", line));
                    }
                    let mut fields = BTreeMap::new();
                    for (l, args) in &labels {
                        if args.len() != 1 || fields.insert(l.clone(), QTy::Plain).is_some() {
                            return Err(Unsupported::new("owner_head_shape_mismatch", line));
                        }
                    }
                    let plain_qrow = QRow { fields, tail: None };
                    match_head_record_row(r, row1, Some(r2.as_ref()), &plain_qrow, kinds, matched, line)
                }
                _ => Err(Unsupported::new("owner_head_shape_mismatch", line)),
            },
            _ => Err(Unsupported::new("owner_head_shape_mismatch", line)),
        },
        Ty::Var(_) | Ty::Rigid(_) | Ty::RowEmpty | Ty::RowExt(..) | Ty::Error => {
            Err(Unsupported::new("owner_head_shape_mismatch", line))
        }
    }
}

fn match_head_qarg(
    r: &Resolved,
    pat: &Ty,
    actual: Option<&Ty>,
    qa: &QArg,
    kinds: &[Kind],
    matched: &mut [Option<QArg>],
    line: usize,
) -> Result<(), Unsupported> {
    match qa {
        QArg::Ty(qt) => match_head_args(r, pat, actual, qt, kinds, matched, line),
        QArg::EffectRow(qid, erow) => {
            match_head_effect_row(r, pat, Some(*qid), erow, kinds, matched, line)
        }
        QArg::RecordRow(qrow) => match_head_record_row(r, pat, actual, qrow, kinds, matched, line),
    }
}

fn match_head_effect_row(
    r: &Resolved,
    pat_row: &Ty,
    own: Option<QId>,
    qrow: &Rc<ERow>,
    kinds: &[Kind],
    matched: &mut [Option<QArg>],
    line: usize,
) -> Result<(), Unsupported> {
    if let Ty::Gen(i) = pat_row {
        let Some(qid) = own else {
            return Err(Unsupported::new("owner_head_shape_mismatch", line));
        };
        return bind_matched_arg(
            *i,
            Kind::EffectRow,
            QArg::EffectRow(qid, Rc::clone(qrow)),
            kinds,
            matched,
            line,
        );
    }
    let (labels, tail) = pat_row.row_parts();
    let arg_labels: Vec<_> = labels
        .iter()
        .filter(|(l, args)| !args.is_empty() && !label_base(l).1)
        .collect();
    let qlabels: Vec<&ELabel> = qrow.iter_labels().collect();
    if arg_labels.len() != qlabels.len() {
        return Err(Unsupported::new("owner_head_shape_mismatch", line));
    }
    let mut used = vec![false; qlabels.len()];
    for (l, args) in arg_labels {
        let Some(eff) = r.effect_by_label(l) else {
            return Err(Unsupported::new("owner_head_shape_mismatch", line));
        };
        let candidates: Vec<usize> = qlabels
            .iter()
            .enumerate()
            .filter(|&(idx, el)| !used[idx] && el.effect == eff)
            .map(|(idx, _)| idx)
            .collect();
        match candidates.as_slice() {
            [] => return Err(Unsupported::new("owner_head_shape_mismatch", line)),
            &[idx] => {
                let el = qlabels[idx];
                if args.len() != el.args.nodes.len() {
                    return Err(Unsupported::new("owner_head_shape_mismatch", line));
                }
                for (i, (t, qa)) in args.iter().zip(el.args.nodes.iter()).enumerate() {
                    match_head_qarg(r, t, el.args.tys.get(i), qa, kinds, matched, line)?;
                }
                used[idx] = true;
            }
            _ => {
                let mut fitting: Vec<(usize, Vec<(usize, QArg)>)> = Vec::new();
                for &idx in &candidates {
                    let el = qlabels[idx];
                    if args.len() != el.args.nodes.len() {
                        continue;
                    }
                    let was_none: Vec<usize> = matched
                        .iter()
                        .enumerate()
                        .filter_map(|(i, m)| m.is_none().then_some(i))
                        .collect();
                    let ok = args
                        .iter()
                        .zip(el.args.nodes.iter())
                        .enumerate()
                        .try_for_each(|(i, (t, qa))| {
                            match_head_qarg(r, t, el.args.tys.get(i), qa, kinds, matched, line)
                        })
                        .is_ok();
                    let mut deltas = Vec::new();
                    for i in was_none {
                        if let Some(val) = matched[i].take() {
                            if ok {
                                deltas.push((i, val));
                            }
                        }
                    }
                    if ok {
                        fitting.push((idx, deltas));
                    }
                }
                if fitting.len() != 1 {
                    return Err(Unsupported::new("owner_head_shape_mismatch", line));
                }
                let (idx, deltas) = fitting.pop().unwrap();
                for (i, val) in deltas {
                    matched[i] = Some(val);
                }
                used[idx] = true;
            }
        }
    }
    match tail {
        Ty::RowEmpty if qrow.tail().is_none() => Ok(()),
        // Open tail behind explicit labels: leave unbound so the caller
        // qualifies it from `owner_args` under `head_params`.
        Ty::Gen(i) if kinds.get(i as usize) == Some(&Kind::EffectRow) => Ok(()),
        _ => Err(Unsupported::new("owner_head_shape_mismatch", line)),
    }
}

fn match_head_record_row(
    r: &Resolved,
    pat_row: &Ty,
    actual_row: Option<&Ty>,
    qrow: &QRow,
    kinds: &[Kind],
    matched: &mut [Option<QArg>],
    line: usize,
) -> Result<(), Unsupported> {
    let actual_fields: HashMap<String, Ty> = actual_row
        .map(|row| {
            row.row_parts()
                .0
                .into_iter()
                .filter_map(|(l, mut a)| (a.len() == 1).then(|| (l, a.pop().unwrap())))
                .collect()
        })
        .unwrap_or_default();
    let (labels, tail) = pat_row.row_parts();
    let mut seen: HashSet<&str> = HashSet::with_capacity(labels.len());
    for (label, args) in &labels {
        if args.len() != 1 || !seen.insert(label.as_str()) {
            return Err(Unsupported::new("owner_head_shape_mismatch", line));
        }
        let Some(fq) = qrow.fields.get(label) else {
            return Err(Unsupported::new("owner_head_shape_mismatch", line));
        };
        match_head_args(r, &args[0], actual_fields.get(label), fq, kinds, matched, line)?;
    }
    match tail {
        Ty::RowEmpty => {
            if qrow.tail.is_none() && qrow.fields.len() == seen.len() {
                Ok(())
            } else {
                Err(Unsupported::new("owner_head_shape_mismatch", line))
            }
        }
        Ty::Gen(i) => {
            let rest_fields: BTreeMap<String, QTy> = qrow
                .fields
                .iter()
                .filter(|(k, _)| !seen.contains(k.as_str()))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            let rest = QRow { fields: rest_fields, tail: qrow.tail };
            bind_matched_arg(i, Kind::RecordRow, QArg::RecordRow(rest), kinds, matched, line)
        }
        _ => Err(Unsupported::new("owner_head_shape_mismatch", line)),
    }
}

impl<'a> ImplDeclCtx<'a> {
    /// Read associated type `name`, owned by `owner`, at the impl head's
    /// qualified parameters `head_params`.
    ///
    /// When `owner == self.impl_trait`, reads the impl's own written associated
    /// type via [`read_impl_assoc`]. When `owner` is a supertrait, checks the
    /// impl's own equations already read by [`scheme_goals`] in `clause_goals`,
    /// then asks [`answer`] for the owner's instance at the same head: a
    /// hand-written impl is read via [`read_impl_assoc`] with its arguments
    /// qualified under `head_params`, a built-in instance via [`builtin_assoc`]
    /// at `head_q`'s arguments, and an abstract bound stays a plain variable
    /// without marks.
    #[allow(clippy::too_many_arguments)]
    fn read_assoc_by_owner(
        &self,
        owner: TraitId,
        name: &str,
        head_q: &QTy,
        head_params: &QArgs,
        clause_goals: &SchemeGoals,
        head_gvs: &[Ty],
        sink: QId,
        method_line: usize,
        g: &mut Graph,
    ) -> Result<(QTy, Ty), Unsupported> {
        if owner == self.impl_trait {
            return read_impl_assoc(
                self.r,
                self.t,
                self.imp.id,
                name,
                head_params,
                sink,
                method_line,
                g,
            );
        }
        let head_ty = zonk_ty(self.t, &self.head_sc.ty);
        let head_ty_gvs = if head_gvs.is_empty() {
            head_ty.clone()
        } else {
            zonk_ty(self.t, &head_ty.instantiate(head_gvs))
        };
        for goal in clause_goals.scheme.iter().chain(&clause_goals.unproved) {
            if !g.budget().step() {
                return Err(Unsupported::new("too_large", 1));
            }
            if goal.tr == owner && eq_ty(&goal.ty, &head_ty_gvs, g.budget())? {
                if let Some((_, eq_ty, eq_q)) = goal.assoc.iter().find(|(n, _, _)| n == name) {
                    let gen_eq_ty = if head_gvs.is_empty() {
                        eq_ty.clone()
                    } else {
                        eq_ty.map_vars(&mut |x| {
                            head_gvs.iter().position(|v| v == x).map(|i| Ty::Gen(i as u32))
                        })
                    };
                    return Ok((eq_q.clone(), identity(&gen_eq_ty)));
                }
            }
        }
        let imp_source = self.r.modules[self.imp.module].source;
        let imp_span = self.r.def(self.imp.def).span;
        let empty_gen = HashMap::new();
        let mut head_ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &empty_gen,
            must_finish: sink,
            source: imp_source,
            span: imp_span,
            line: method_line,
            decl_args: Some(head_params),
            from_two_decls: false,
        };
        match answer(self.r, self.t, owner, &head_ty) {
            Some(Answer::Impl(owner_imp, owner_args)) => {
                let owner_head = self
                    .t
                    .impl_heads
                    .get(&owner_imp)
                    .ok_or_else(|| Unsupported::new("missing_impl_head", method_line))?;
                if owner_args.len() != owner_head.kinds.len() {
                    return Err(Unsupported::new("malformed_impl_head", method_line));
                }
                let owner_head_ty = zonk_ty(self.t, &owner_head.ty);
                let mut matched = vec![None; owner_head.kinds.len()];
                match_head_args(
                    self.r,
                    &owner_head_ty,
                    Some(&head_ty),
                    head_q,
                    &owner_head.kinds,
                    &mut matched,
                    method_line,
                )?;
                let mut nodes = Vec::with_capacity(owner_head.kinds.len());
                let mut tys = Vec::with_capacity(owner_args.len());
                for (i, (arg_ty, &kind)) in owner_args.iter().zip(&owner_head.kinds).enumerate() {
                    let node = match matched[i].take() {
                        Some(qa) => qa,
                        None => {
                            let one = qualify_args(
                                ArgsOf::ImplHead,
                                std::slice::from_ref(arg_ty),
                                &[kind],
                                None,
                                &mut head_ctx,
                                g,
                            )?;
                            one.nodes[0].clone()
                        }
                    };
                    nodes.push(node);
                    tys.push(head_ctx.recorded(arg_ty));
                }
                let owner_qargs = QArgs { nodes: Rc::from(nodes), tys: Rc::from(tys) };
                read_impl_assoc(
                    self.r,
                    self.t,
                    owner_imp,
                    name,
                    &owner_qargs,
                    sink,
                    method_line,
                    g,
                )
            }
            Some(Answer::Builtin(_)) => read_builtin_assoc(
                self.r,
                self.t,
                owner,
                name,
                &head_ty,
                head_q,
                sink,
                imp_source,
                imp_span,
                method_line,
                g,
            ),
            Some(Answer::Derived(..)) => Err(Unsupported::new("missing_impl_assoc", method_line)),
            None => Ok((QTy::Plain, Ty::unit())),
        }
    }

    /// Build the declaration arguments for trait method scheme `ms` on the
    /// impl's side: slot 0 is the impl's written head read at `P`, slots
    /// `1..=assoc` are associated types read by owner at `P` (only where
    /// mentioned by `ms.ty`), and the trailing slots are the method's own
    /// variables from `P`.
    #[allow(clippy::too_many_arguments)]
    fn method_decl_args(
        &self,
        method_sc: &Scheme,
        ms: &Scheme,
        gvs: &[Ty],
        method_span: Span,
        sink: QId,
        method_line: usize,
        g: &mut Graph,
    ) -> Result<(QArgs, Vec<Goal>), Unsupported> {
        let (_, p_args) = init_decl_params(&method_sc.kinds, Some((sink, method_span)), g);
        if g.over_limit() {
            return Err(Unsupported::new("too_large", 1));
        }
        let head_q = read_impl_head(self.r, self.t, self.imp.id, &p_args, sink, method_line, g)?;
        let assoc_eqs: Vec<(TraitId, &str, u32)> = ms
            .preds
            .iter()
            .filter_map(|p| match p {
                Pred::AssocEq(owner, Ty::Gen(0), name, Ty::Gen(k)) => {
                    Some((*owner, name.as_str(), *k))
                }
                _ => None,
            })
            .collect();
        let own_count = ms.kinds.len().saturating_sub(1 + assoc_eqs.len());
        if method_sc.kinds.len() != self.head_sc.kinds.len() + own_count {
            return Err(Unsupported::new("decl_arg_mismatch", method_line));
        }
        let imp_source = self.r.modules[self.imp.module].source;
        let imp_clause = impl_clause(self.r, self.t, self.imp.id, self.head_sc, Vec::new());
        let empty_gen = HashMap::new();
        let mut clause_ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &empty_gen,
            must_finish: sink,
            source: imp_source,
            span: method_span,
            line: method_line,
            decl_args: Some(&p_args),
            from_two_decls: false,
        };
        let head_gvs = &gvs[..self.head_sc.kinds.len().min(gvs.len())];
        let clause_goals = scheme_goals(&imp_clause, head_gvs, &mut clause_ctx, g)?;

        let mut decl_nodes: Vec<QArg> = Vec::with_capacity(ms.kinds.len());
        let mut decl_tys: Vec<Ty> = Vec::with_capacity(ms.kinds.len());
        decl_nodes.push(QArg::Ty(head_q.clone()));
        decl_tys.push(identity(&self.head_sc.ty));
        for &(owner, name, k) in &assoc_eqs {
            if k as usize != decl_nodes.len() {
                return Err(Unsupported::new("decl_arg_mismatch", method_line));
            }
            if !ty_mentions_gen(&ms.ty, k) {
                decl_nodes.push(QArg::Ty(QTy::Plain));
                decl_tys.push(Ty::unit());
                continue;
            }
            let (q_assoc, assoc_id) = self.read_assoc_by_owner(
                owner,
                name,
                &head_q,
                &p_args,
                &clause_goals,
                head_gvs,
                sink,
                method_line,
                g,
            )?;
            decl_nodes.push(QArg::Ty(q_assoc));
            decl_tys.push(assoc_id);
        }
        decl_nodes.extend(p_args.nodes[self.head_sc.kinds.len()..].iter().cloned());
        decl_tys.extend(p_args.tys[self.head_sc.kinds.len()..].iter().cloned());
        Ok((QArgs { nodes: Rc::from(decl_nodes), tys: Rc::from(decl_tys) }, clause_goals.scheme))
    }
}

/// Check that no `Diverge` label remains anywhere in the tables of `Typed`
/// that the termination pass reads when running with `labels_off`.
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
    let zonked_has_div = |ty: &Ty| ty_has_div(&zonk_ty(t, ty));
    fn wrow_has_div(t: &Typed, r: &WrittenRow) -> bool {
        r.tail.as_ref().is_some_and(|ty| ty_has_div(&zonk_ty(t, ty)))
            || r.labels.iter().any(|(_, args)| args.iter().any(|a| warg_has_div(t, a)))
    }
    fn warg_has_div(t: &Typed, a: &WrittenArg) -> bool {
        match a {
            WrittenArg::Ty(w) => wty_has_div(t, w),
            WrittenArg::Row(ty) => ty_has_div(&zonk_ty(t, ty)),
        }
    }
    fn wty_has_div(t: &Typed, w: &WrittenTy) -> bool {
        match w {
            WrittenTy::Var(ty) | WrittenTy::Opaque(ty) => ty_has_div(&zonk_ty(t, ty)),
            WrittenTy::Infer => false,
            WrittenTy::Tuple(items) => items.iter().any(|i| wty_has_div(t, i)),
            WrittenTy::Fn { params, ret, row, .. } => {
                params.iter().any(|p| wty_has_div(t, p))
                    || wty_has_div(t, ret)
                    || row.as_ref().is_some_and(|r| wrow_has_div(t, r))
            }
            WrittenTy::Record { fields, rest } => {
                fields.iter().any(|(_, f)| wty_has_div(t, f))
                    || rest.as_ref().is_some_and(|ty| ty_has_div(&zonk_ty(t, ty)))
            }
            WrittenTy::Con(_, args) => args.iter().any(|a| warg_has_div(t, a)),
        }
    }
    let scheme_has_div = |s: &Scheme| {
        zonked_has_div(&s.ty)
            || s.bounds.iter().any(|(_, b)| zonked_has_div(b))
            || s.preds.iter().any(|p| match p {
                Pred::AssocEq(_, a, _, b) => zonked_has_div(a) || zonked_has_div(b),
                other => zonked_has_div(other.subject()),
            })
    };
    /// Reads every entry whether or not one has matched, so the bytes asked for do not depend on the map's order.
    fn any_all<I: Iterator<Item = bool>>(iter: I) -> bool {
        iter.fold(false, |acc, hit| hit | acc)
    }
    any_all(t.schemes.values().map(scheme_has_div))
        || t.def_types.values().any(ty_has_div)
        || any_all(t.prop_collections.values().flatten().map(zonked_has_div))
        || any_all(t.local_fn_schemes.values().map(scheme_has_div))
        || any_all(t.generic_vars.values().flatten().map(zonked_has_div))
        || any_all(t.default_generic_vars.values().flatten().map(zonked_has_div))
        || any_all(t.invariant_vars.values().flatten().map(zonked_has_div))
        || t.expr_types.values().any(ty_has_div)
        || t.binder_types.values().any(ty_has_div)
        || t.pat_types.values().any(ty_has_div)
        || any_all(t.fn_rows.values().map(zonked_has_div))
        || any_all(t.written_types.values().map(|w| wty_has_div(t, w)))
        || any_all(t.written_rows.values().map(|r| wrow_has_div(t, r)))
        || any_all(t.written_where.values().flatten().map(|wb| {
            zonked_has_div(&wb.ty)
                || wty_has_div(t, &wb.written)
                || wb.equations.iter().any(|eq| zonked_has_div(&eq.ty) || wty_has_div(t, &eq.written))
        }))
        || any_all(t.written_methods.values().map(|wm| {
            wm.params.iter().any(|p| wty_has_div(t, p))
                || wty_has_div(t, &wm.ret)
                || wm.row.as_ref().is_some_and(|r| wrow_has_div(t, r))
        }))
        || any_all(t.written_impl_heads.values().map(|w| wty_has_div(t, w)))
        || any_all(t.written_impl_assoc.values().map(|w| wty_has_div(t, w)))
        || t.written_builtins.iter().any(|w| wty_has_div(t, w))
        || t.written_ctors.iter().flatten().any(|w| wty_has_div(t, w))
        || t.written_ops
            .iter()
            .any(|(ps, ret)| ps.iter().any(|p| wty_has_div(t, p)) || wty_has_div(t, ret))
        || t.insts.values().any(|i| ty_has_div(&i.ty) || i.args.iter().any(ty_has_div))
        || any_all(t.extra_inst_args.values().flatten().map(zonked_has_div))
        || any_all(t.local_insts.values().flatten().map(zonked_has_div))
        || any_all(t.for_items.values().map(zonked_has_div))
        || any_all(t.method_schemes.values().map(scheme_has_div))
        || t.builtin_schemes.iter().any(scheme_has_div)
        || t.op_schemes.iter().any(scheme_has_div)
        || t.ctor_schemes.iter().any(scheme_has_div)
        || any_all(t.impl_heads.values().map(scheme_has_div))
        || t.impl_assoc.values().any(ty_has_div)
        || t.with_info.values().any(|(cb, ret)| ty_has_div(cb) || ty_has_div(ret))
        || t.handlers.values().any(|h| {
            h.effect_args.iter().any(ty_has_div)
                || h.state_ty.as_ref().is_some_and(ty_has_div)
                || ty_has_div(&h.body_ty)
                || ty_has_div(&h.result_ty)
                || ty_has_div(&h.outer_row)
        })
        || t.clause_op_vars.values().flatten().any(ty_has_div)
        || t.coercions.values().flatten().any(|c| {
            c.amb
                .iter()
                .chain(c.callee.iter().map(|(l, _)| l))
                .any(|l| l.args.iter().any(ty_has_div) || l.instance.as_ref().is_some_and(ty_has_div))
        })
        || any_all(t.throw_conversions.values().flatten().map(zonked_has_div))
        || any_all(t.proofs.values().flat_map(|sp| &sp.steps).map(|st| match &st.by {
            By::Impl(_, ty) | By::Given(_, ty) | By::Index(ty) => zonked_has_div(ty),
        }))
}
