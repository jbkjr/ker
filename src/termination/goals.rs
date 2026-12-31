//! Trait goals of a use and of an impl's head: building goals from a scheme's
//! bounds and equations, reading impl heads and associated types, linking uses
//! with selected impls and built-in instances, following derived instances into
//! their parts, checking unseen marked impls, and checking both proof nets
//! against `Typed::proofs`.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::rc::Rc;

use crate::ast::{ItemKind, NodeId, TypeExpr};
use crate::ids::{ImplId, TraitId, TypeId};
use crate::infer::payload::{hides_contents, Payload, Step};
use crate::infer::{
    answer, assoc_gives, builtin_assoc, builtin_instance, is_derived_answer, on_parts, shows_with,
    with_supers, Answer, By, ParamFlow, Reach, SiteProof, Typed, WhereKey, WrittenBound,
    WrittenTy, MAX_GOAL_STEPS,
};
use crate::resolve::{Resolved, UseAt};
use crate::span::{SourceId, SourceMap, Span};
use crate::types::{Kind, Pred, Scheme, Ty, TyCon};

use super::graph::{Budget, EdgeWhy, Graph, QId};
use super::qty::{
    declared_field_with_ty, identity, qualify_args, qualify_ty, zonk_ty, ArgsOf, Dir, QArg, QArgs,
    QTy, QualCtx, SlotMap, UseArgs,
};
use super::sub::sub;
use super::{
    impl_order_key, is_library_def, is_library_module, module_key, scheme_goal_order_key,
    Unsupported,
};

/// A trait that must hold of a type at a use. `at` is the type as it stands
/// there; `assoc` gives, for each associated type of `tr` that the scheme
/// names, its recorded type and qualified nodes. Both are nodes of the use
/// itself.
#[derive(Clone, Debug)]
pub struct Goal {
    pub tr: TraitId,
    pub ty: Ty,
    pub at: QTy,
    pub assoc: Vec<(String, Ty, QTy)>,
    /// Whether this goal came from a written `where` bound or equation that
    /// itself carried a function type before instantiation.
    pub written_carries: bool,
}

/// Resolve leading `Ty::Var` indirections in `subst`.
#[inline]
fn resolve_head<'a>(subst: &'a crate::types::Subst, mut ty: &'a Ty) -> &'a Ty {
    while let Ty::Var(v) = ty {
        match subst.var_binding(*v) {
            Some(b) => ty = b,
            None => break,
        }
    }
    ty
}

/// Count the `Ty` nodes in `ty` (following `subst`) without allocating copies.
fn count_ty_nodes_resolved(subst: &crate::types::Subst, ty: &Ty) -> u64 {
    let root = resolve_head(subst, ty);
    match root {
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => return 1,
        Ty::Con(_, args) | Ty::Tuple(args) if args.is_empty() => return 1,
        _ => {}
    }
    let mut total = 0u64;
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        let cur = resolve_head(subst, cur);
        total = total.saturating_add(1);
        match cur {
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
            Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => {}
        }
    }
    total
}

/// Count the `Ty` nodes that `ty.instantiate(args)` followed by `zonk_ty` will
/// build, without allocating the result. Each referenced `args[i]` is counted
/// at most once, without sizing any table to `args.len()`.
fn instantiated_ty_nodes(subst: &crate::types::Subst, ty: &Ty, args: &[Ty]) -> u64 {
    let root = resolve_head(subst, ty);
    match root {
        Ty::Gen(i) => {
            return args
                .get(*i as usize)
                .map_or(1, |arg| count_ty_nodes_resolved(subst, arg));
        }
        Ty::Var(_) | Ty::Rigid(_) | Ty::RowEmpty | Ty::Error => return 1,
        Ty::Con(_, a) | Ty::Tuple(a) if a.is_empty() => return 1,
        _ => {}
    }
    let mut arg_sizes: Option<HashMap<u32, u64>> = None;
    let mut total = 0u64;
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        let cur = resolve_head(subst, cur);
        match cur {
            Ty::Gen(i) => {
                let n = if let Some(arg) = args.get(*i as usize) {
                    let cache = arg_sizes.get_or_insert_with(HashMap::new);
                    if let Some(&cached) = cache.get(i) {
                        cached
                    } else {
                        let s = count_ty_nodes_resolved(subst, arg);
                        cache.insert(*i, s);
                        s
                    }
                } else {
                    1
                };
                total = total.saturating_add(n);
            }
            Ty::Con(_, a) | Ty::Tuple(a) => {
                total = total.saturating_add(1);
                stack.extend(a.iter());
            }
            Ty::Fn(ps, ret, row) => {
                total = total.saturating_add(1);
                stack.extend(ps.iter());
                stack.push(ret);
                stack.push(row);
            }
            Ty::Record(row) => {
                total = total.saturating_add(1);
                stack.push(row);
            }
            Ty::RowExt(_, a, rest) => {
                total = total.saturating_add(1);
                stack.extend(a.iter());
                stack.push(rest);
            }
            Ty::Var(_) | Ty::Rigid(_) | Ty::RowEmpty | Ty::Error => {
                total = total.saturating_add(1);
            }
        }
    }
    total
}

/// Instantiate `ty` with `args` and zonk through `t.subst`, pre-checking the
/// minimum byte size against `budget` before building the result. Charges no
/// units; returns `None` (marking `budget` spent) if the allocation would pass
/// either byte limit.
pub fn instantiate_ty_checked(t: &Typed, ty: &Ty, args: &[Ty], budget: &Budget) -> Option<Ty> {
    if budget.has_byte_limits() && !args.is_empty() {
        let nodes = instantiated_ty_nodes(&t.subst, ty, args);
        let min_bytes = nodes.saturating_mul(std::mem::size_of::<Ty>() as u64);
        if !budget.reserve_bytes(min_bytes) {
            return None;
        }
    }
    let inst = if args.is_empty() { ty.clone() } else { ty.instantiate(args) };
    Some(zonk_ty(t, &inst))
}

impl Goal {
    /// Collect every qualifier node carried by this goal with `Dir::Both`
    /// (both given and taken by the callable's interface).
    pub fn collect_slots_from(
        &self,
        min_q: u32,
        param_flow: &[Vec<ParamFlow>],
        out: &mut Vec<(QId, Dir)>,
    ) {
        self.at.collect_slots_from(min_q, Dir::Both, param_flow, out);
        for (_, _, q) in &self.assoc {
            q.collect_slots_from(min_q, Dir::Both, param_flow, out);
        }
    }

    /// Instantiate this goal for one copy of a callable using the copy's
    /// `slot_map`, `use_args`, and recorded instantiation type arguments.
    #[allow(clippy::too_many_arguments)]
    pub fn instantiate(
        &self,
        slot_map: &SlotMap,
        use_args: &UseArgs,
        owned_params: &[(u32, Kind)],
        inst_args: &[Ty],
        t: &Typed,
        line: usize,
        g: &mut Graph,
    ) -> Result<Goal, Unsupported> {
        if !g.budget().step() {
            return Err(Unsupported::new("too_large", 1));
        }
        let ty = instantiate_ty_checked(t, &self.ty, inst_args, g.budget())
            .ok_or_else(|| Unsupported::new("too_large", 1))?;
        let at = self.at.instantiate(slot_map, use_args, owned_params, line, g)?;
        let mut assoc = Vec::with_capacity(self.assoc.len());
        for (name, aty, aq) in &self.assoc {
            let inst_aty = instantiate_ty_checked(t, aty, inst_args, g.budget())
                .ok_or_else(|| Unsupported::new("too_large", 1))?;
            assoc.push((
                name.clone(),
                inst_aty,
                aq.instantiate(slot_map, use_args, owned_params, line, g)?,
            ));
        }
        Ok(Goal { tr: self.tr, ty, at, assoc, written_carries: self.written_carries })
    }
}

/// The `where` clause of a callable or impl, pairing its inferred `Scheme` (if
/// any) with the bounds and equations written in source.
#[derive(Clone, Default)]
pub struct Clause<'a> {
    pub scheme: Option<&'a Scheme>,
    pub written: &'a [WrittenBound],
    /// Whether `written` types are over the scheme's `Gen` variables (an impl)
    /// rather than over the body's variables (a function).
    pub written_in_gen: bool,
    /// Body variables in scheme `Gen` order (`0..scheme.kinds.len()`).
    pub body_vars: Vec<Ty>,
    /// Source file where `written` stands.
    pub source: Option<SourceId>,
}

/// Output of [`scheme_goals`]: the goals that belong to the callable's scheme
/// (instantiated at every use and pushed onto the body's bound stack) and any
/// written bounds that belong to no scheme (met once at the definition).
#[derive(Clone, Debug, Default)]
pub struct SchemeGoals {
    pub scheme: Vec<Goal>,
    pub unproved: Vec<Goal>,
}

/// Indexed stack of trait bounds currently in scope, supporting O(1)
/// membership lookup in [`goal_proved_in_scope`] and O(k) push/truncate on
/// callable entry and exit without removing map entries.
#[derive(Clone, Debug, Default)]
pub struct ScopeBounds {
    entries: Vec<(TraitId, Ty)>,
    counts: HashMap<(TraitId, Ty), usize>,
}

impl ScopeBounds {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn extend_slice(&mut self, bounds: &[(TraitId, Ty)]) {
        self.entries.reserve(bounds.len());
        for entry in bounds {
            self.entries.push(entry.clone());
            *self.counts.entry(entry.clone()).or_insert(0) += 1;
        }
    }

    pub fn truncate(&mut self, len: usize) {
        while self.entries.len() > len {
            if let Some(entry) = self.entries.pop() {
                if let Some(c) = self.counts.get_mut(&entry) {
                    *c = c.saturating_sub(1);
                }
            }
        }
    }

    pub fn contains(&self, key: &(TraitId, Ty)) -> bool {
        self.counts.get(key).copied().unwrap_or(0) > 0
    }
}

/// Structural type equality modulo record-row and effect-row label order,
/// charging the comparison's reported work (entered type-node pairs, row
/// reading of the longer length `L`, and—once equal non-empty lengths and equal
/// tails pass—the sort formula `2 * L * ceil(log2(max(L, 2)))`, sorted walk,
/// and probes inside equal-name runs) to `budget` in units.
///
/// One label string comparison counts as one unit because row labels are
/// bounded on entry: record fields are `.` plus a name within
/// `lexer::MAX_IDENT_BYTES`, effects are an optional module path (within
/// `driver::MAX_MODULE_PATH_BYTES`) with `::`, name (within
/// `lexer::MAX_IDENT_BYTES`), and at most twelve compiler-added bytes (`#<u32>`
/// for colliding names and `@` for named instances), and every other label is a
/// constant compiler word.
///
/// The comparison runs before charging so `crate::infer` stays free of the
/// pass's budget. Each zonked type built by the checker has at most
/// `MAX_TYPE_NODES` (`32_768`) nodes: for a row of `L` labels, reading, the
/// two sorts, and the walk cost `2 * L * (1 + ceil(log2(max(L, 2))))` (on the
/// order of `L * log L` per row), a run of `g` same-name labels probes at most
/// `g * g` times (`g * (g + 1) / 2` when all labels match), and recursive node
/// pairs are bounded by the two types' sizes, giving at most
/// `33 * MAX_TYPE_NODES * MAX_TYPE_NODES` units for one comparison.
pub(crate) fn eq_ty(a: &Ty, b: &Ty, budget: &Budget) -> Result<bool, Unsupported> {
    let (eq, work) = crate::infer::ty_eq_norm_counted(a, b);
    if !budget.steps(work) {
        return Err(Unsupported::new("too_large", 1));
    }
    Ok(eq)
}

/// One frame of enclosing `where`-clause goals in body-variable space, indexed
/// by `(trait, identity(subject))` so lookup is constant-time per frame.
#[derive(Clone, Debug, Default)]
pub struct BoundFrame {
    pub goals: Vec<Goal>,
    index: HashMap<(TraitId, Ty), Vec<usize>>,
}

impl BoundFrame {
    pub fn new(goals: Vec<Goal>) -> Self {
        let mut index: HashMap<(TraitId, Ty), Vec<usize>> = HashMap::new();
        for (i, goal) in goals.iter().enumerate() {
            index.entry((goal.tr, identity(&goal.ty))).or_default().push(i);
        }
        Self { goals, index }
    }

    /// Goals in this frame matching `(tr, ty)` modulo row label order
    /// ([`eq_ty`]).
    pub fn matching<'a>(
        &'a self,
        tr: TraitId,
        ty: &Ty,
        budget: &Budget,
    ) -> Result<Vec<&'a Goal>, Unsupported> {
        let Some(indices) = self.index.get(&(tr, identity(ty))) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for &i in indices {
            let g = &self.goals[i];
            if eq_ty(&g.ty, ty, budget)? {
                out.push(g);
            }
        }
        Ok(out)
    }
}

/// Return the goals in the innermost frame of `frames` that matches `(tr, ty)`
/// modulo row label order ([`eq_ty`]), or `None` if no frame matches.
///
/// Frames are searched innermost-first; two frames in reach cannot match the
/// same goal because a bound stays in a local function's scheme only when it
/// names that function's own variables, which no enclosing frame can mention.
/// Charges `budget` once per enclosing frame inspected past the first and for
/// each type comparison performed on a bucket entry.
fn innermost_matching_frame<'a>(
    frames: &'a [BoundFrame],
    tr: TraitId,
    ty: &Ty,
    budget: &Budget,
) -> Result<Option<Vec<&'a Goal>>, Unsupported> {
    if frames.is_empty() {
        return Ok(None);
    }
    let key = (tr, identity(ty));
    for (frame_idx, frame) in frames.iter().rev().enumerate() {
        if frame_idx > 0 && !budget.step() {
            return Err(Unsupported::new("too_large", 1));
        }
        let Some(indices) = frame.index.get(&key) else {
            continue;
        };
        let mut matches = Vec::new();
        for &i in indices {
            let goal = &frame.goals[i];
            if eq_ty(&goal.ty, ty, budget)? {
                matches.push(goal);
            }
        }
        if !matches.is_empty() {
            return Ok(Some(matches));
        }
    }
    Ok(None)
}

/// Whether any frame in `frames` holds a bound matching `(tr, ty)` modulo row
/// label order ([`eq_ty`]).
pub fn has_matching_frame(
    frames: &[BoundFrame],
    tr: TraitId,
    ty: &Ty,
    budget: &Budget,
) -> Result<bool, Unsupported> {
    Ok(innermost_matching_frame(frames, tr, ty, budget)?.is_some())
}

/// Look up the recorded type of associated type `name` on `(tr, ty)` from the
/// innermost matching frame in `frames`. Duplicate entries of one associated
/// type name in a bound are tied both ways when the clause is read, so the
/// first matching entry carries the same type and marks as any other.
pub fn frame_assoc_ty(
    frames: &[BoundFrame],
    tr: TraitId,
    ty: &Ty,
    name: &str,
    budget: &Budget,
) -> Result<Option<Ty>, Unsupported> {
    let Some(matches) = innermost_matching_frame(frames, tr, ty, budget)? else {
        return Ok(None);
    };
    for fg in matches {
        if let Some((_, aty, _)) = fg.assoc.iter().find(|(n, _, _)| n == name) {
            return Ok(Some(aty.clone()));
        }
    }
    Ok(None)
}

/// Proof-site tracking entry recorded during goal meeting for the proof nets.
pub struct MetProof {
    pub linked: HashSet<ImplId>,
    pub source: SourceId,
    pub span: Span,
}

/// Shared state for goal meeting, unseen-impl queries, and proof nets across
/// one termination pass run.
pub struct GoalState {
    /// Non-library impls of the program whose written head, `where` clause, or
    /// associated type carries a qualifier.
    pub marked_impls: HashSet<ImplId>,
    /// Maximum number of goal steps permitted in one goal-meeting or
    /// unseen-impl search.
    limit: usize,
    /// Shared allocation budget for the pass run.
    budget: Budget,
    /// Cached answers of unseen-impl reachability per `(tr, ty, proved)` with
    /// variables renamed in order of first occurrence. Bounded by `budget.limit()`
    /// because each miss charges at least one unit in [`search_marked_impls`]
    /// and entries are inserted only while `!budget.over_limit()`.
    marked_cache: HashMap<(TraitId, Ty, bool), Result<bool, &'static str>>,
    /// Cached answers of [`standin_may_run_marked_impl`] per `(tr, ty)` with
    /// variables renamed in order of first occurrence; no `proved` flag is
    /// needed because every caller in [`meet_goals`] holds a proved goal.
    /// Bounded by `budget.limit()` because each query corresponds to a goal
    /// popped in [`meet_goals`] and entries are inserted only while
    /// `!budget.over_limit()`.
    standin_marked_cache: HashMap<(TraitId, Ty), Result<bool, &'static str>>,
    /// For each proof site met during the walk, the impls linked for it and
    /// the source location of the use that met it.
    pub met_proofs: HashMap<(NodeId, UseAt), MetProof>,
}

impl GoalState {
    pub fn new(r: &Resolved, t: &Typed) -> Self {
        Self::build(r, t, MAX_GOAL_STEPS, Budget::unbounded())
    }

    /// Build a [`GoalState`] sharing `budget` with the pass run.
    pub fn with_budget(r: &Resolved, t: &Typed, budget: Budget) -> Self {
        Self::build(r, t, MAX_GOAL_STEPS, budget)
    }

    /// Build a [`GoalState`] with an explicit goal-step limit (used by unit
    /// tests of `bound_goal_limit`).
    pub fn with_limit(r: &Resolved, t: &Typed, limit: usize) -> Self {
        Self::build(r, t, limit, Budget::unbounded())
    }

    fn build(r: &Resolved, t: &Typed, limit: usize, budget: Budget) -> Self {
        let mut marked_impls = HashSet::new();
        for imp in &r.impls {
            if is_library_module(&r.modules[imp.module]) {
                continue;
            }
            if let Some(head_sc) = t.impl_heads.get(&imp.id) {
                if ty_carries_fn(r, t, &head_sc.ty)
                    || names_fn_in_bounds(r, t, head_sc)
                    || imp.trait_id.is_some_and(|tr| writes_fn_in_assoc(r, t, imp.id, tr))
                {
                    marked_impls.insert(imp.id);
                }
            }
        }
        Self {
            marked_impls,
            limit,
            budget,
            marked_cache: HashMap::new(),
            standin_marked_cache: HashMap::new(),
            met_proofs: HashMap::new(),
        }
    }

    /// Ask whether a proved goal `(tr, ty)` could reach a marked impl unseen,
    /// caching the answer per `(tr, ty, true)`.
    pub fn may_run_marked(
        &mut self,
        r: &Resolved,
        t: &Typed,
        tr: TraitId,
        ty: &Ty,
    ) -> Result<bool, &'static str> {
        self.may_run_marked_with_proved(r, t, tr, ty, true)
    }

    /// Ask whether an unproved goal `(tr, ty)` could reach a marked impl
    /// unseen, caching the answer per `(tr, ty, false)`.
    pub fn may_run_marked_unproved(
        &mut self,
        r: &Resolved,
        t: &Typed,
        tr: TraitId,
        ty: &Ty,
    ) -> Result<bool, &'static str> {
        self.may_run_marked_with_proved(r, t, tr, ty, false)
    }

    fn may_run_marked_with_proved(
        &mut self,
        r: &Resolved,
        t: &Typed,
        tr: TraitId,
        ty: &Ty,
        proved: bool,
    ) -> Result<bool, &'static str> {
        if self.marked_impls.is_empty() {
            return Ok(false);
        }
        let ty_z = zonk_ty(t, ty);
        let key = (tr, rename_type_vars(&ty_z), proved);
        if let Some(&cached) = self.marked_cache.get(&key) {
            return cached;
        }
        let res = search_marked_impls(r, t, &self.marked_impls, VecDeque::from([(tr, ty_z, proved)]), self.limit, &self.budget);
        if !self.budget.over_limit() { self.marked_cache.insert(key, res); }
        res
    }

    /// Ask whether a stand-in impl may answer `(tr, ty)` in place of `ans`
    /// once more is known about the type or the trait, caching per `(tr, ty)`
    /// with variables renamed in order of first occurrence.
    fn standin_may_run_marked(
        &mut self,
        r: &Resolved,
        t: &Typed,
        tr: TraitId,
        ty: &Ty,
        ans: AnswerKind,
    ) -> Result<bool, &'static str> {
        if self.marked_impls.is_empty() {
            return Ok(false);
        }
        let key = (tr, rename_type_vars(ty));
        if let Some(&cached) = self.standin_marked_cache.get(&key) {
            return cached;
        }
        let res = standin_may_run_marked_impl(r, t, &self.marked_impls, tr, ty, ans, self.limit, &self.budget);
        if !self.budget.over_limit() { self.standin_marked_cache.insert(key, res); }
        res
    }
}

/// Rename `Var`, `Rigid`, and `Gen` variables in `ty` to `0, 1, ...` in order
/// of first occurrence while keeping each variant distinct.
///
/// Used only as a cache key for [`GoalState::marked_cache`] and
/// [`GoalState::standin_marked_cache`]: the input type is already zonked
/// through `Typed::subst` (so every remaining `Var` is unbound, and `Rigid` /
/// `Gen` are never bound there), and every check in `search_marked_impls` and
/// `standin_may_run_marked_impl` depends only on variable variant and variable
/// equality within the type, never on numeric variable IDs.
fn rename_type_vars(ty: &Ty) -> Ty {
    let mut vars: Vec<u32> = Vec::new();
    let mut rigids: Vec<u32> = Vec::new();
    let mut gens: Vec<u32> = Vec::new();
    let index_of = |list: &mut Vec<u32>, id: u32| -> u32 {
        if let Some(pos) = list.iter().position(|&x| x == id) {
            pos as u32
        } else {
            let pos = list.len() as u32;
            list.push(id);
            pos
        }
    };
    ty.map_vars(&mut |t| match t {
        Ty::Var(v) => Some(Ty::Var(index_of(&mut vars, *v))),
        Ty::Rigid(v) => Some(Ty::Rigid(index_of(&mut rigids, *v))),
        Ty::Gen(v) => Some(Ty::Gen(index_of(&mut gens, *v))),
        _ => None,
    })
}

/// Walk the payload of a derived structural instance `(field_tr, ty)` once,
/// charging `budget` one unit per visited node and leaving immediately if the
/// budget runs out.
///
/// Collects the same `subs` and `unknown` data types as [`answer`]'s derived
/// branch, and (when `var_adts` is `Some`) every inner data type reached with
/// a variable.
#[allow(clippy::too_many_arguments)]
fn walk_derived_payload(
    r: &Resolved,
    t: &Typed,
    field_tr: TraitId,
    ty: &Ty,
    budget: &Budget,
    subs: &mut Vec<(TraitId, Ty)>,
    unknown: &mut HashSet<TypeId>,
    mut var_adts: Option<&mut HashSet<TypeId>>,
) -> Result<(), &'static str> {
    let decls = t.decls(r);
    let mut w = Payload::new(ty.clone(), ());
    while let Some(n) = w.next() {
        if !budget.step() {
            return Err("too_large");
        }
        if n.effect_row {
            w.step(decls, &n, Step::Over);
            continue;
        }
        if n.approx {
            if let Ty::Con(TyCon::Adt(u), _) = n.ty {
                unknown.insert(u);
            }
            w.step(decls, &n, Step::Into);
            continue;
        }
        let is_explicit = n.ty != *ty
            && matches!(n.ty, Ty::Con(TyCon::Adt(_), _))
            && t.explicit_instance(r, field_tr, &n.ty).is_some();
        if matches!(n.ty, Ty::Var(_) | Ty::Rigid(_)) || is_explicit {
            subs.push((field_tr, n.ty.clone()));
        }
        if let Some(ref mut adts) = var_adts {
            if n.ty != *ty && ty_has_var(&n.ty) {
                if let Ty::Con(TyCon::Adt(u), _) = n.ty {
                    adts.insert(u);
                }
            }
        }
        w.step(decls, &n, if is_explicit { Step::Over } else { Step::Into });
    }
    Ok(())
}

/// Which kind of instance answered a goal, without the derived instance's
/// collected inner impls and goals.
#[derive(Clone, Copy)]
enum AnswerKind {
    Impl(ImplId),
    Builtin,
    Derived,
}

impl AnswerKind {
    fn of(ans: &Answer) -> Self {
        match ans {
            Answer::Impl(imp, _) => Self::Impl(*imp),
            Answer::Builtin(_) => Self::Builtin,
            Answer::Derived(..) => Self::Derived,
        }
    }
}

/// Whether `ty` (settled through `Typed.subst`) contains a function type or an
/// effect-row argument (the type-level counterpart of [`QTy::contains_fn`]).
pub fn ty_carries_fn(r: &Resolved, t: &Typed, ty: &Ty) -> bool {
    let mut found = false;
    zonk_ty(t, ty).walk(&mut |x| match x {
        Ty::Fn(..) => found = true,
        Ty::Con(TyCon::Adt(tid), _) if r.ty(*tid).param_kinds.contains(&Kind::EffectRow) => {
            found = true;
        }
        Ty::Con(TyCon::Cap(eff), _) if r.effect(*eff).param_kinds.contains(&Kind::EffectRow) => {
            found = true;
        }
        _ => {}
    });
    found
}

/// Whether `ty` contains any type, effect-row, or record-row variable.
pub(crate) fn ty_has_var(ty: &Ty) -> bool {
    let mut found = false;
    ty.walk(&mut |x| {
        if matches!(x, Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_)) {
            found = true;
        }
    });
    found
}

/// One goal entry listed directly by a `Scheme`: its trait, its subject type,
/// and (when from `Pred::AssocEq`) the associated type name and value type.
struct SchemeGoalEntry<'a> {
    tr: TraitId,
    subject: &'a Ty,
    assoc: Option<(&'a str, &'a Ty)>,
}

/// List every goal a scheme asks for in canonical order: its bounds, its trait
/// predicates, and the owners and equations of its associated-type predicates,
/// sorted by `(trait module, trait name, canonical subject type, assoc name,
/// canonical assoc value)` via [`scheme_goal_order_key`].
fn scheme_goal_entries<'a>(
    r: &Resolved,
    t: &Typed,
    sc: &'a Scheme,
) -> Vec<SchemeGoalEntry<'a>> {
    let bounds = sc.bounds.iter().map(|(tr, bty)| SchemeGoalEntry {
        tr: *tr,
        subject: bty,
        assoc: None,
    });
    let preds = sc.preds.iter().filter_map(|pred| match pred {
        Pred::Trait(tr, bty) => Some(SchemeGoalEntry { tr: *tr, subject: bty, assoc: None }),
        Pred::AssocEq(owner, subj, name, val) => Some(SchemeGoalEntry {
            tr: *owner,
            subject: subj,
            assoc: Some((name.as_str(), val)),
        }),
        Pred::OneShot(_)
        | Pred::ThreadSafe(_)
        | Pred::Pure(_)
        | Pred::Carries(..)
        | Pred::Send(_)
        | Pred::Data(_) => None,
    });
    let mut entries: Vec<SchemeGoalEntry<'a>> = bounds.chain(preds).collect();
    if entries.len() > 1 {
        let key_of = scheme_goal_order_key(r, t, sc);
        let mut keyed: Vec<_> = entries
            .into_iter()
            .map(|e| (key_of(e.tr, e.subject, e.assoc), e))
            .collect();
        keyed.sort_by(|(a, _), (b, _)| a.cmp(b));
        entries = keyed.into_iter().map(|(_, e)| e).collect();
    }
    entries
}

/// Whether an associated type that the impl `imp` of trait `tr` writes carries
/// a function type or an effect-row argument, with types settled through
/// `Typed.subst`. The types are read by the trait's declared names in order.
fn writes_fn_in_assoc(r: &Resolved, t: &Typed, imp: ImplId, tr: TraitId) -> bool {
    r.trait_(tr).assoc_types.iter().any(|name| {
        t.impl_assoc.get(&(imp, name.clone())).is_some_and(|ty| ty_carries_fn(r, t, ty))
    })
}

/// Whether a scheme's own bounds or equations name a function type or an
/// effect-row argument before any argument of a use is put in, with types
/// settled through `Typed.subst`.
pub fn names_fn_in_bounds(r: &Resolved, t: &Typed, sc: &Scheme) -> bool {
    scheme_goal_entries(r, t, sc).into_iter().any(|entry| {
        ty_carries_fn(r, t, entry.subject)
            || entry.assoc.is_some_and(|(_, val)| ty_carries_fn(r, t, val))
    })
}

impl<'a> Clause<'a> {
    pub fn empty() -> Self {
        Self::default()
    }
}

/// Build the [`Clause`] for `imp`, paired with `scheme` (the impl head's own
/// scheme or one of its methods' schemes) and `body_vars`.
pub fn impl_clause<'a>(
    r: &'a Resolved,
    t: &'a Typed,
    imp: ImplId,
    scheme: &'a Scheme,
    body_vars: Vec<Ty>,
) -> Clause<'a> {
    Clause {
        scheme: Some(scheme),
        written: t.written_where.get(&WhereKey::Impl(imp)).map_or(&[], Vec::as_slice),
        written_in_gen: true,
        body_vars,
        source: Some(r.modules[r.impls[imp.index()].module].source),
    }
}

/// Qualify a settled type appearing in a scheme bound or equation, reading a
/// bare record row as the record made of it.
fn qualify_goal_ty(
    ty: &Ty,
    written: Option<&WrittenTy>,
    sc_kinds: Option<&[Kind]>,
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<QTy, Unsupported> {
    let is_record_row = match ty {
        Ty::RowEmpty | Ty::RowExt(..) => true,
        Ty::Gen(i) => match ctx.decl_args {
            Some(d) => matches!(d.nodes.get(*i as usize), Some(QArg::RecordRow(_))),
            None => sc_kinds.and_then(|ks| ks.get(*i as usize)) == Some(&Kind::RecordRow),
        },
        Ty::Var(v) => ctx.t.subst.var_kind(*v) == Kind::RecordRow,
        Ty::Rigid(v) => ctx.t.subst.rigid_kind(*v) == Kind::RecordRow,
        _ => false,
    };
    if is_record_row {
        qualify_ty(&Ty::Record(Box::new(ty.clone())), written, ctx, g)
    } else {
        qualify_ty(ty, written, ctx, g)
    }
}

/// Bucket key for a goal in a clause, keyed by its trait and its written
/// subject type before any use arguments are substituted.
fn clause_goal_key(tr: TraitId, written_ty: &Ty) -> (TraitId, Ty) {
    (tr, identity(written_ty))
}

/// Tie duplicate entries within a clause both ways so conflicting duplicate
/// written bounds or equations are caught even when unused:
/// - two entries of the same associated type name inside one bound, and
/// - two bounds that share `(tr, written_ty)` modulo [`eq_ty`], on their
///   subjects and on every associated type name both carry.
fn link_duplicate_goals(
    goals: &[Goal],
    written_tys: &[Ty],
    ctx: &QualCtx<'_>,
    g: &mut Graph,
) -> Result<(), Unsupported> {
    let mut bucket_index: HashMap<(TraitId, Ty), usize> = HashMap::new();
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    for (i, (goal, wty)) in goals.iter().zip(written_tys).enumerate() {
        for pos_a in 0..goal.assoc.len() {
            let (na, ta, qa) = &goal.assoc[pos_a];
            for (nb, tb, qb) in &goal.assoc[pos_a + 1..] {
                if !g.budget().step() {
                    return Err(Unsupported::new("too_large", 1));
                }
                if na == nb && eq_ty(ta, tb, g.budget())? && (qa.contains_fn() || qb.contains_fn()) {
                    link_both(qa, qb, ctx, g)?;
                }
            }
        }
        let key = clause_goal_key(goal.tr, wty);
        let idx = *bucket_index.entry(key).or_insert_with(|| {
            let idx = buckets.len();
            buckets.push(Vec::new());
            idx
        });
        buckets[idx].push(i);
    }
    for indices in &buckets {
        if indices.len() < 2 {
            continue;
        }
        for pos_a in 0..indices.len() {
            let idx_a = indices[pos_a];
            let a = &goals[idx_a];
            for &idx_b in &indices[pos_a + 1..] {
                if !eq_ty(&written_tys[idx_a], &written_tys[idx_b], g.budget())? {
                    continue;
                }
                let b = &goals[idx_b];
                if a.at.contains_fn() || b.at.contains_fn() {
                    link_both(&a.at, &b.at, ctx, g)?;
                }
                for (na, ta, qa) in &a.assoc {
                    for (nb, tb, qb) in &b.assoc {
                        if !g.budget().step() {
                            return Err(Unsupported::new("too_large", 1));
                        }
                        if na == nb
                            && eq_ty(ta, tb, g.budget())?
                            && (qa.contains_fn() || qb.contains_fn())
                        {
                            link_both(qa, qb, ctx, g)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Turn the written bounds and inferred scheme entries of `clause` into
/// [`SchemeGoals`].
///
/// Written bounds are qualified first, each on its own (keeping distinct marks
/// when the same bound is written twice) with seeds and marks placed at each
/// entry's span in the clause's source. Each written equation attaches to the
/// goal of its declaring owner trait (`eq.owner`). Written bounds that belong
/// to the scheme go into `SchemeGoals::scheme` (in scheme `Gen` space when
/// reading a callable body, or at `args_ty` when `ctx.decl_args` is `Some`);
/// written bounds in no scheme go into `SchemeGoals::unproved` (in body
/// variable space) to be met once at the definition.
///
/// Any entry of `clause.scheme` not covered by a written entry is read without
/// marks, or reports `bound_fn_type` if it carries a function type or an
/// effect-row argument.
pub fn scheme_goals(
    clause: &Clause<'_>,
    args_ty: &[Ty],
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<SchemeGoals, Unsupported> {
    if clause.scheme.is_none() && clause.written.is_empty() {
        return Ok(SchemeGoals::default());
    }

    let has_decl_args = ctx.decl_args.is_some();
    let sc_kinds = clause.scheme.map(|sc| sc.kinds.as_slice());
    let clause_source = clause.source.unwrap_or(ctx.source);

    let body_to_gen = |ty: &Ty| -> Ty {
        if clause.body_vars.is_empty() {
            ty.clone()
        } else {
            ty.map_vars(&mut |x| {
                clause.body_vars.iter().position(|v| v == x).map(|i| Ty::Gen(i as u32))
            })
        }
    };
    let written_to_gen = |ty: &Ty, t: &Typed| -> Ty {
        let z = zonk_ty(t, ty);
        if clause.written_in_gen { z } else { body_to_gen(&z) }
    };
    let written_to_qual = |ty: &Ty, t: &Typed| -> Ty {
        let z = zonk_ty(t, ty);
        if !has_decl_args && clause.written_in_gen && !clause.body_vars.is_empty() {
            zonk_ty(t, &z.instantiate(&clause.body_vars))
        } else {
            z
        }
    };
    let written_to_goal = |ty: &Ty, gen_ty: &Ty, qual_ty: &Ty, in_scheme: bool, t: &Typed| -> Ty {
        if has_decl_args {
            if args_ty.is_empty() {
                zonk_ty(t, ty)
            } else {
                zonk_ty(t, &zonk_ty(t, ty).instantiate(args_ty))
            }
        } else if in_scheme {
            gen_ty.clone()
        } else {
            qual_ty.clone()
        }
    };

    // Index scheme entries by `(tr, identity(subject))` to check membership
    // and coverage in constant time.
    type EqBuckets<'b> = HashMap<(TraitId, Ty), Vec<(&'b str, Ty, Ty)>>;
    type CoveredEqs = HashMap<(TraitId, Ty), Vec<(String, Ty, Ty)>>;
    let mut sc_bound_buckets: HashMap<(TraitId, Ty), Vec<Ty>> = HashMap::new();
    let mut sc_eq_buckets: EqBuckets<'_> = HashMap::new();
    if let Some(sc) = clause.scheme {
        for entry in scheme_goal_entries(ctx.r, ctx.t, sc) {
            let subj = zonk_ty(ctx.t, entry.subject);
            let key = (entry.tr, identity(&subj));
            match entry.assoc {
                None => sc_bound_buckets.entry(key).or_default().push(subj),
                Some((name, val)) => {
                    sc_eq_buckets.entry(key).or_default().push((name, subj, zonk_ty(ctx.t, val)));
                }
            }
        }
    }

    let mut scheme_out: Vec<Goal> = Vec::new();
    let mut scheme_written: Vec<Ty> = Vec::new();
    let mut scheme_buckets: HashMap<(TraitId, Ty), Vec<usize>> = HashMap::new();
    let mut unproved_out: Vec<Goal> = Vec::new();
    let mut unproved_written: Vec<Ty> = Vec::new();
    let mut covered_bounds: HashMap<(TraitId, Ty), Vec<Ty>> = HashMap::new();
    let mut covered_eqs: CoveredEqs = HashMap::new();

    for wb in clause.written {
        let wb_gen_ty = written_to_gen(&wb.ty, ctx.t);
        let wb_qual_ty = written_to_qual(&wb.ty, ctx.t);
        let wb_key = (wb.tr, identity(&wb_gen_ty));
        let mut in_scheme = false;
        if clause.scheme.is_some() {
            if let Some(tys) = sc_bound_buckets.get(&wb_key) {
                for bty in tys {
                    if eq_ty(bty, &wb_gen_ty, g.budget())? {
                        in_scheme = true;
                        break;
                    }
                }
            }
            if !in_scheme {
                'eq_check: for eq in &wb.equations {
                    let eq_gen_ty = written_to_gen(&eq.ty, ctx.t);
                    if let Some(eqs) = sc_eq_buckets.get(&(eq.owner, identity(&wb_gen_ty))) {
                        for (n, s, v) in eqs {
                            if *n != eq.name {
                                if !g.budget().step() {
                                    return Err(Unsupported::new("too_large", 1));
                                }
                                continue;
                            }
                            if eq_ty(s, &wb_gen_ty, g.budget())?
                                && eq_ty(v, &eq_gen_ty, g.budget())?
                            {
                                in_scheme = true;
                                break 'eq_check;
                            }
                        }
                    }
                }
            }
        }

        let wb_goal_ty = written_to_goal(&wb.ty, &wb_gen_ty, &wb_qual_ty, in_scheme, ctx.t);
        let mut wb_ctx = QualCtx {
            r: ctx.r,
            t: ctx.t,
            gen_map: ctx.gen_map,
            must_finish: ctx.must_finish,
            source: clause_source,
            span: wb.span,
            line: ctx.line,
            decl_args: ctx.decl_args,
            from_two_decls: false,
        };
        let at = qualify_goal_ty(&wb_qual_ty, Some(&wb.written), sc_kinds, &mut wb_ctx, g)?;

        let mut eq_items: Vec<(TraitId, String, Ty, Ty, QTy)> =
            Vec::with_capacity(wb.equations.len());
        for eq in &wb.equations {
            let eq_gen_ty = written_to_gen(&eq.ty, ctx.t);
            let eq_qual_ty = written_to_qual(&eq.ty, ctx.t);
            let eq_goal_ty = written_to_goal(&eq.ty, &eq_gen_ty, &eq_qual_ty, in_scheme, ctx.t);
            let mut eq_ctx = QualCtx {
                r: ctx.r,
                t: ctx.t,
                gen_map: ctx.gen_map,
                must_finish: ctx.must_finish,
                source: clause_source,
                span: eq.span,
                line: ctx.line,
                decl_args: ctx.decl_args,
                from_two_decls: false,
            };
            let eq_q = qualify_goal_ty(&eq_qual_ty, Some(&eq.written), sc_kinds, &mut eq_ctx, g)?;
            eq_items.push((eq.owner, eq.name.clone(), eq_gen_ty, eq_goal_ty, eq_q));
        }

        let wb_written_carries = ty_carries_fn(ctx.r, ctx.t, &wb_gen_ty)
            || eq_items
                .iter()
                .any(|(_, _, eq_gen_ty, _, _)| ty_carries_fn(ctx.r, ctx.t, eq_gen_ty));
        let (target, target_written) = if in_scheme {
            (&mut scheme_out, &mut scheme_written)
        } else {
            (&mut unproved_out, &mut unproved_written)
        };
        let start = target.len();
        for s in with_supers(ctx.r, wb.tr) {
            if !g.budget().step() {
                return Err(Unsupported::new("too_large", 1));
            }
            let pos = target.len();
            target.push(Goal {
                tr: s,
                ty: wb_goal_ty.clone(),
                at: at.clone(),
                assoc: Vec::new(),
                written_carries: wb_written_carries,
            });
            target_written.push(wb_gen_ty.clone());
            if in_scheme {
                scheme_buckets.entry(clause_goal_key(s, &wb_gen_ty)).or_default().push(pos);
                covered_bounds
                    .entry(clause_goal_key(s, &wb_gen_ty))
                    .or_default()
                    .push(wb_gen_ty.clone());
            }
        }
        for (owner, name, eq_gen_ty, eq_goal_ty, eq_q) in eq_items {
            if in_scheme {
                covered_eqs.entry(clause_goal_key(owner, &wb_gen_ty)).or_default().push((
                    name.clone(),
                    wb_gen_ty.clone(),
                    eq_gen_ty,
                ));
            }
            if let Some(goal) = target[start..].iter_mut().find(|g| g.tr == owner) {
                goal.assoc.push((name, eq_goal_ty, eq_q));
            } else {
                let mut owner_pos = None;
                for s in with_supers(ctx.r, owner) {
                    if !g.budget().step() {
                        return Err(Unsupported::new("too_large", 1));
                    }
                    let pos = target.len();
                    target.push(Goal {
                        tr: s,
                        ty: wb_goal_ty.clone(),
                        at: at.clone(),
                        assoc: Vec::new(),
                        written_carries: wb_written_carries,
                    });
                    target_written.push(wb_gen_ty.clone());
                    if in_scheme {
                        scheme_buckets
                            .entry(clause_goal_key(s, &wb_gen_ty))
                            .or_default()
                            .push(pos);
                        covered_bounds
                            .entry(clause_goal_key(s, &wb_gen_ty))
                            .or_default()
                            .push(wb_gen_ty.clone());
                    }
                    if s == owner {
                        owner_pos = Some(pos);
                    }
                }
                if let Some(pos) = owner_pos {
                    target[pos].assoc.push((name, eq_goal_ty, eq_q));
                }
            }
        }
    }

    // Add scheme entries not covered by any written bound/equation.
    if let Some(sc) = clause.scheme {
        let to_qual_ty = |ty: &Ty, t: &Typed| -> Ty {
            if has_decl_args || clause.body_vars.is_empty() {
                ty.clone()
            } else {
                zonk_ty(t, &ty.instantiate(&clause.body_vars))
            }
        };
        let to_goal_ty = |ty: &Ty, t: &Typed| -> Ty {
            if has_decl_args && !args_ty.is_empty() {
                zonk_ty(t, &ty.instantiate(args_ty))
            } else {
                ty.clone()
            }
        };
        let find_scheme_goal = |buckets: &HashMap<(TraitId, Ty), Vec<usize>>,
                                written_tys: &[Ty],
                                tr: TraitId,
                                written_ty: &Ty,
                                budget: &Budget|
         -> Result<Option<usize>, Unsupported> {
            let Some(indices) = buckets.get(&clause_goal_key(tr, written_ty)) else {
                return Ok(None);
            };
            for &pos in indices {
                if eq_ty(&written_tys[pos], written_ty, budget)? {
                    return Ok(Some(pos));
                }
            }
            Ok(None)
        };

        for entry in scheme_goal_entries(ctx.r, ctx.t, sc) {
            let bty_z = zonk_ty(ctx.t, entry.subject);
            let bty_key = clause_goal_key(entry.tr, &bty_z);
            match entry.assoc {
                None => {
                    let mut is_covered = false;
                    if let Some(tys) = covered_bounds.get(&bty_key) {
                        for k in tys {
                            if eq_ty(k, &bty_z, g.budget())? {
                                is_covered = true;
                                break;
                            }
                        }
                    }
                    if is_covered {
                        continue;
                    }
                    if ty_carries_fn(ctx.r, ctx.t, &bty_z) {
                        return Err(Unsupported::new("bound_fn_type", ctx.line));
                    }
                    if find_scheme_goal(
                        &scheme_buckets,
                        &scheme_written,
                        entry.tr,
                        &bty_z,
                        g.budget(),
                    )?
                    .is_some()
                    {
                        continue;
                    }
                    let ty = to_goal_ty(&bty_z, ctx.t);
                    let bty_qual = to_qual_ty(&bty_z, ctx.t);
                    let at = qualify_goal_ty(&bty_qual, None, sc_kinds, ctx, g)?;
                    for s in with_supers(ctx.r, entry.tr) {
                        if !g.budget().step() {
                            return Err(Unsupported::new("too_large", 1));
                        }
                        if find_scheme_goal(
                            &scheme_buckets,
                            &scheme_written,
                            s,
                            &bty_z,
                            g.budget(),
                        )?
                        .is_none()
                        {
                            let pos = scheme_out.len();
                            scheme_out.push(Goal {
                                tr: s,
                                ty: ty.clone(),
                                at: at.clone(),
                                assoc: Vec::new(),
                                written_carries: false,
                            });
                            scheme_written.push(bty_z.clone());
                            scheme_buckets
                                .entry(clause_goal_key(s, &bty_z))
                                .or_default()
                                .push(pos);
                        }
                    }
                }
                Some((name, val)) => {
                    let val_z = zonk_ty(ctx.t, val);
                    let mut is_covered = false;
                    if let Some(eqs) = covered_eqs.get(&bty_key) {
                        for (n, s, v) in eqs {
                            if n != name {
                                if !g.budget().step() {
                                    return Err(Unsupported::new("too_large", 1));
                                }
                                continue;
                            }
                            if eq_ty(s, &bty_z, g.budget())? && eq_ty(v, &val_z, g.budget())? {
                                is_covered = true;
                                break;
                            }
                        }
                    }
                    if is_covered {
                        continue;
                    }
                    if ty_carries_fn(ctx.r, ctx.t, &bty_z) || ty_carries_fn(ctx.r, ctx.t, &val_z)
                    {
                        return Err(Unsupported::new("bound_fn_type", ctx.line));
                    }
                    let val_qual = to_qual_ty(&val_z, ctx.t);
                    let val_q = qualify_goal_ty(&val_qual, None, sc_kinds, ctx, g)?;
                    let val_goal_ty = to_goal_ty(&val_z, ctx.t);
                    let triple = (name.to_string(), val_goal_ty, val_q);
                    if let Some(pos) = find_scheme_goal(
                        &scheme_buckets,
                        &scheme_written,
                        entry.tr,
                        &bty_z,
                        g.budget(),
                    )? {
                        scheme_out[pos].assoc.push(triple);
                        continue;
                    }
                    let ty = to_goal_ty(&bty_z, ctx.t);
                    let bty_qual = to_qual_ty(&bty_z, ctx.t);
                    let at = qualify_goal_ty(&bty_qual, None, sc_kinds, ctx, g)?;
                    let mut own_pos = 0;
                    for s in with_supers(ctx.r, entry.tr) {
                        if !g.budget().step() {
                            return Err(Unsupported::new("too_large", 1));
                        }
                        let pos = if let Some(p) = find_scheme_goal(
                            &scheme_buckets,
                            &scheme_written,
                            s,
                            &bty_z,
                            g.budget(),
                        )? {
                            p
                        } else {
                            let p = scheme_out.len();
                            scheme_out.push(Goal {
                                tr: s,
                                ty: ty.clone(),
                                at: at.clone(),
                                assoc: Vec::new(),
                                written_carries: false,
                            });
                            scheme_written.push(bty_z.clone());
                            scheme_buckets
                                .entry(clause_goal_key(s, &bty_z))
                                .or_default()
                                .push(p);
                            p
                        };
                        if s == entry.tr {
                            own_pos = pos;
                        }
                    }
                    scheme_out[own_pos].assoc.push(triple);
                }
            }
        }
    }

    link_duplicate_goals(&scheme_out, &scheme_written, ctx, g)?;
    link_duplicate_goals(&unproved_out, &unproved_written, ctx, g)?;

    Ok(SchemeGoals { scheme: scheme_out, unproved: unproved_out })
}

/// Read the written head of `imp` at `imp_args`, holding its written marks
/// against `sink`.
pub fn read_impl_head(
    r: &Resolved,
    t: &Typed,
    imp: ImplId,
    imp_args: &QArgs,
    sink: QId,
    line: usize,
    g: &mut Graph,
) -> Result<QTy, Unsupported> {
    let head_sc = t
        .impl_heads
        .get(&imp)
        .ok_or_else(|| Unsupported::new("missing_impl_head", line))?;
    let whead = t
        .written_impl_heads
        .get(&imp)
        .ok_or_else(|| Unsupported::new("missing_written_type", line))?;
    let imp_info = &r.impls[imp.index()];
    let head_span = match &r.item(imp_info.def).kind {
        ItemKind::Impl(d) => d.ty.span(),
        _ => r.def(imp_info.def).span,
    };
    let empty_gen = HashMap::new();
    let mut ctx = QualCtx {
        r,
        t,
        gen_map: &empty_gen,
        must_finish: sink,
        source: r.modules[imp_info.module].source,
        span: head_span,
        line,
        decl_args: Some(imp_args),
        from_two_decls: false,
    };
    qualify_ty(&head_sc.ty, Some(whead), &mut ctx, g)
}

/// Read the written associated type `name` of `imp` at `imp_args`, holding its
/// written marks against `sink`. Returns `(qualified_ty, recorded_identity)`.
///
/// Shared by the impl-side method declaration reader and the use-side goal
/// linker so both read an impl's associated type through one path.
#[allow(clippy::too_many_arguments)]
pub fn read_impl_assoc(
    r: &Resolved,
    t: &Typed,
    imp: ImplId,
    name: &str,
    imp_args: &QArgs,
    sink: QId,
    line: usize,
    g: &mut Graph,
) -> Result<(QTy, Ty), Unsupported> {
    let assoc_ty = t
        .impl_assoc
        .get(&(imp, name.to_string()))
        .ok_or_else(|| Unsupported::new("missing_impl_assoc", line))?;
    let wassoc = t
        .written_impl_assoc
        .get(&(imp, name.to_string()))
        .ok_or_else(|| Unsupported::new("missing_written_type", line))?;
    let imp_info = &r.impls[imp.index()];
    let assoc_span = match &r.item(imp_info.def).kind {
        ItemKind::Impl(d) => d
            .assoc_types
            .iter()
            .find(|(n, _, _)| n == name)
            .map_or(r.def(imp_info.def).span, |(_, te, _)| te.span()),
        _ => r.def(imp_info.def).span,
    };
    let empty_gen = HashMap::new();
    let mut ctx = QualCtx {
        r,
        t,
        gen_map: &empty_gen,
        must_finish: sink,
        source: r.modules[imp_info.module].source,
        span: assoc_span,
        line,
        decl_args: Some(imp_args),
        from_two_decls: false,
    };
    let q_assoc = qualify_ty(assoc_ty, Some(wassoc), &mut ctx, g)?;
    Ok((q_assoc, ctx.recorded(assoc_ty)))
}

/// Extract `(template_ty, at_args)` from a goal's type and qualified nodes so
/// `builtin_assoc` and `builtin_instance` can be queried at `Gen(0)..` and
/// read back with `at`'s own arguments as `decl_args`.
fn builtin_template(ty: &Ty, at: &QTy) -> Option<(Ty, QArgs)> {
    match (ty, at) {
        (Ty::Con(TyCon::Array, ty_args), QTy::Array(a)) if ty_args.len() == 1 => {
            let qargs = QArgs {
                nodes: Rc::from([QArg::Ty(a.elem().clone())]),
                tys: Rc::from([identity(&ty_args[0])]),
            };
            Some((Ty::Con(TyCon::Array, vec![Ty::Gen(0)]), qargs))
        }
        // `Plain` arm: reads `ty` as `TyCon::Array`; other shapes return `None` (`builtin_goal_mismatch`).
        (Ty::Con(TyCon::Array, ty_args), QTy::Plain) if ty_args.len() == 1 => {
            let qargs = QArgs {
                nodes: Rc::from([QArg::Ty(QTy::Plain)]),
                tys: Rc::from([identity(&ty_args[0])]),
            };
            Some((Ty::Con(TyCon::Array, vec![Ty::Gen(0)]), qargs))
        }
        (Ty::Con(con, ty_args), QTy::Con(c))
            if *con == c.con() && ty_args.len() == c.args().nodes.len() =>
        {
            let gens = (0..ty_args.len() as u32).map(Ty::Gen).collect();
            Some((Ty::Con(*con, gens), c.args().clone()))
        }
        _ => None,
    }
}

/// Read the associated type `name` of a built-in instance of `tr` at `(ty, at)`
/// by qualifying `builtin_assoc` against `at`'s own arguments. Returns
/// `(qualified_ty, recorded_identity)`.
///
/// Shared by `meet_goals` (use-side) and the impl-side associated-type reader
/// so both read a built-in associated type through one path.
#[allow(clippy::too_many_arguments)]
pub fn read_builtin_assoc(
    r: &Resolved,
    t: &Typed,
    tr: TraitId,
    name: &str,
    ty: &Ty,
    at: &QTy,
    sink: QId,
    source: SourceId,
    span: Span,
    line: usize,
    g: &mut Graph,
) -> Result<(QTy, Ty), Unsupported> {
    let Some((tmpl_ty, at_args)) = builtin_template(ty, at) else {
        return Err(Unsupported::new("builtin_goal_mismatch", line));
    };
    let Some(tmpl_assoc) = builtin_assoc(r, tr, name, &tmpl_ty) else {
        return Err(Unsupported::new("missing_builtin_assoc", line));
    };
    let concrete = builtin_assoc(r, tr, name, ty)
        .ok_or_else(|| Unsupported::new("missing_builtin_assoc", line))?;
    let empty_gen = HashMap::new();
    let mut tmpl_ctx = QualCtx {
        r,
        t,
        gen_map: &empty_gen,
        must_finish: sink,
        source,
        span,
        line,
        decl_args: Some(&at_args),
        from_two_decls: false,
    };
    let q_assoc = qualify_ty(&tmpl_assoc, None, &mut tmpl_ctx, g)?;
    Ok((q_assoc, identity(&concrete)))
}

fn link_dir(
    actual: &QTy,
    expected: &QTy,
    dir: Dir,
    ctx: &QualCtx<'_>,
    g: &mut Graph,
) -> Result<(), Unsupported> {
    let prev = g.set_source(ctx.source);
    let res = sub(actual, expected, dir, &ctx.t.param_flow, EdgeWhy::Annotation(ctx.span), g);
    g.set_source(prev);
    res.map_err(|kind| Unsupported::new(kind, ctx.line))
}

fn link_both(a: &QTy, b: &QTy, ctx: &QualCtx<'_>, g: &mut Graph) -> Result<(), Unsupported> {
    link_dir(a, b, Dir::Both, ctx, g)
}

/// Associated type names declared by both `from_tr` and `to_tr`.
fn shared_assoc_names(r: &Resolved, from_tr: TraitId, to_tr: TraitId) -> Vec<String> {
    let to_assocs = &r.trait_(to_tr).assoc_types;
    r.trait_(from_tr)
        .assoc_types
        .iter()
        .filter(|name| to_assocs.contains(name))
        .cloned()
        .collect()
}

/// Internal worklist entry for [`meet_goals`], carrying the flow direction for
/// the subject (`Dir::Both` for direct goals; `Dir::Forward` from a giving
/// instance's written associated type into the given trait's head or enclosing
/// bound) and for each associated-type link (`Dir::Both` for equations on a
/// goal; `Dir::Forward` from a given trait's shared associated type into the
/// giving instance's).
struct WorkGoal {
    tr: TraitId,
    ty: Ty,
    at: QTy,
    at_dir: Dir,
    assoc: Vec<(String, QTy, Dir)>,
    written_carries: bool,
    from_derived: bool,
}

impl From<Goal> for WorkGoal {
    fn from(goal: Goal) -> Self {
        Self {
            tr: goal.tr,
            ty: goal.ty,
            at: goal.at,
            at_dir: Dir::Both,
            assoc: goal.assoc.into_iter().map(|(n, _, q)| (n, q, Dir::Both)).collect(),
            written_carries: goal.written_carries,
            from_derived: false,
        }
    }
}

/// Flow direction from a constructor's declared field into the part goal for a
/// derived structural trait `tr`: `Dir::Forward` when methods only take values
/// of the type ([`on_parts`]) and `Dir::Back` when methods only return values
/// of the type (`Arbitrary`). The final `Dir::Both` arm is a net for a
/// structural trait that both takes and gives values of the type.
fn derived_part_dir(r: &Resolved, tr: TraitId) -> Dir {
    if on_parts(r, tr) {
        return Dir::Forward;
    }
    let ti = r.trait_(tr);
    let is_a = |t: &TypeExpr| matches!(t, TypeExpr::Var(v, _) if *v == ti.param);
    if ti.structural
        && ti.methods.iter().all(|m| m.params.iter().all(|(_, t)| !is_a(t)) && is_a(&m.ret))
    {
        Dir::Back
    } else {
        Dir::Both
    }
}

/// The goals of the parts of a value that a derived instance of `tr` at `ty`
/// runs on (part trait `shows_with(ctx.r, tr)`, empty `assoc`).
///
/// - Nested data types report `derived_fn_instance`.
/// - Other data types emit each field of each constructor via
///   [`declared_field_with_ty`] with marks held against `sink`. Only nodes
///   allocated for the field declaration (`>= before`) are copied and fitted
///   against the part in [`derived_part_dir`]—one way because structural
///   methods either only take values of the type (`Dir::Forward`) or only give
///   them (`Dir::Back`), while nodes from the use's arguments stay shared.
/// - When [`hides_contents`] holds, the type's fields do not show what it
///   holds, so its type and record-row arguments are also emitted with their
///   own nodes.
/// - Tuples, arrays, tensors (first argument only), records, and bare rows
///   emit their own nodes; `DynFin` has no parts.
/// - Non-derived or qualifier-free constructors report `derived_fn_instance`
///   as a net; shape or label mismatches report `derived_goal_mismatch`.
fn derived_parts(
    tr: TraitId,
    ty: &Ty,
    at: &QTy,
    sink: QId,
    ctx: &QualCtx<'_>,
    g: &mut Graph,
) -> Result<Vec<Goal>, Unsupported> {
    let part_tr = shows_with(ctx.r, tr);
    let mut out = Vec::new();
    let part_goal = |ty: Ty, at: QTy| Goal {
        tr: part_tr,
        ty,
        at,
        assoc: Vec::new(),
        written_carries: false,
    };
    match (ty, at) {
        (Ty::Con(TyCon::Adt(tid), ty_args), QTy::Con(c))
            if c.con() == TyCon::Adt(*tid) && ty_args.len() == c.args().nodes.len() =>
        {
            let qargs = c.args();
            if ctx.t.nested_types.contains_key(tid) {
                return Err(Unsupported::new("derived_fn_instance", ctx.line));
            }
            let ti = ctx.r.ty(*tid);
            if ty_args.len() != ti.param_kinds.len() {
                return Err(Unsupported::new("derived_goal_mismatch", ctx.line));
            }
            let field_ctx = QualCtx {
                r: ctx.r, t: ctx.t, gen_map: ctx.gen_map, must_finish: sink,
                source: ctx.source, span: ctx.span, line: ctx.line, decl_args: None,
                from_two_decls: false,
            };
            let dir = derived_part_dir(ctx.r, tr);
            for &ctor in &ti.ctors {
                for i in 0..ctx.r.ctor(ctor).fields.len() {
                    let before = g.len();
                    let (declared, field_ty) = declared_field_with_ty(ctor, i, qargs, &field_ctx, g)?;
                    let mut slots = Vec::new();
                    declared.collect_slots(Dir::Forward, &ctx.t.param_flow, &mut slots);
                    let mut copy = SlotMap::new();
                    for (q, _) in slots {
                        // Keep nodes from the use's arguments shared so a
                        // self-containing type reaches the same key in `opened`.
                        if q.0 >= before && !copy.contains_key(&q) {
                            let fresh = g.fresh();
                            if g.over_limit() { return Err(Unsupported::new("too_large", 1)); }
                            copy.insert(q, fresh);
                        }
                    }
                    let part = declared.instantiate(&copy, &UseArgs::default(), &[], ctx.line, g)?;
                    let prev = g.set_source(ctx.source);
                    let res = sub(&declared, &part, dir, &ctx.t.param_flow, EdgeWhy::Annotation(ctx.span), g);
                    g.set_source(prev);
                    res.map_err(|kind| Unsupported::new(kind, ctx.line))?;
                    out.push(part_goal(zonk_ty(ctx.t, &field_ty.instantiate(ty_args)), part));
                }
            }
            if hides_contents(ti) {
                for ((arg_ty, qarg), kind) in
                    ty_args.iter().zip(qargs.nodes.iter()).zip(&ti.param_kinds)
                {
                    match (kind, qarg) {
                        (Kind::Type, QArg::Ty(q)) => out.push(part_goal(zonk_ty(ctx.t, arg_ty), q.clone())),
                        (Kind::RecordRow, QArg::RecordRow(qrow)) => out.push(part_goal(
                            Ty::Record(Box::new(zonk_ty(ctx.t, arg_ty))),
                            QTy::record(qrow.clone(), g),
                        )),
                        (Kind::EffectRow, QArg::EffectRow(..)) => {}
                        _ => return Err(Unsupported::new("derived_goal_mismatch", ctx.line)),
                    }
                }
            }
            Ok(out)
        }
        (Ty::Tuple(items), QTy::Tuple(t)) if items.len() == t.items().len() => {
            for (item_ty, item_q) in items.iter().zip(t.items()) {
                out.push(part_goal(zonk_ty(ctx.t, item_ty), item_q.clone()));
            }
            Ok(out)
        }
        // `Plain` arm: reads `ty` as a non-empty `Ty::Tuple`; empty/other shapes report `derived_fn_instance`/`derived_goal_mismatch`.
        (Ty::Tuple(items), QTy::Plain) if !items.is_empty() => {
            for item_ty in items {
                out.push(part_goal(zonk_ty(ctx.t, item_ty), QTy::Plain));
            }
            Ok(out)
        }
        (Ty::Con(TyCon::Array, ty_args), QTy::Array(a)) if ty_args.len() == 1 => {
            out.push(part_goal(zonk_ty(ctx.t, &ty_args[0]), a.elem().clone()));
            Ok(out)
        }
        // `Plain` arm: reads `ty` as 1-arg `TyCon::Array`; other shapes report `derived_goal_mismatch`.
        (Ty::Con(TyCon::Array, ty_args), QTy::Plain) if ty_args.len() == 1 => {
            out.push(part_goal(zonk_ty(ctx.t, &ty_args[0]), QTy::Plain));
            Ok(out)
        }
        (Ty::Con(TyCon::Tensor, ty_args), QTy::Con(c))
            if c.con() == TyCon::Tensor && ty_args.len() == c.args().nodes.len() =>
        {
            if let Some(elem_ty) = ty_args.first() {
                let Some(QArg::Ty(qelem)) = c.args().nodes.first() else {
                    return Err(Unsupported::new("derived_goal_mismatch", ctx.line));
                };
                out.push(part_goal(zonk_ty(ctx.t, elem_ty), qelem.clone()));
            }
            Ok(out)
        }
        (Ty::Con(TyCon::DynFin, ty_args), QTy::Con(c))
            if c.con() == TyCon::DynFin && ty_args.len() == c.args().nodes.len() =>
        {
            Ok(out)
        }
        (Ty::Record(_) | Ty::RowExt(..) | Ty::RowEmpty, QTy::Record(rec)) => {
            let qrow = rec.row();
            let row = match ty { Ty::Record(r) => &**r, r => r };
            let (labels, tail) = row.row_parts();
            if labels.len() != qrow.fields.len() {
                return Err(Unsupported::new("derived_goal_mismatch", ctx.line));
            }
            for (label, args) in labels {
                let Some(fq) = (args.len() == 1).then(|| qrow.fields.get(&label)).flatten() else {
                    return Err(Unsupported::new("derived_goal_mismatch", ctx.line));
                };
                out.push(part_goal(zonk_ty(ctx.t, &args[0]), fq.clone()));
            }
            match tail {
                Ty::RowEmpty | Ty::Var(_) | Ty::Rigid(_) => Ok(out),
                _ => Err(Unsupported::new("derived_goal_mismatch", ctx.line)),
            }
        }
        // `Plain` arm: reads `ty` as `Ty::Record`/`RowExt`/`RowEmpty`, reporting `derived_goal_mismatch` on malformed fields or tail.
        (Ty::Record(_) | Ty::RowExt(..) | Ty::RowEmpty, QTy::Plain) => {
            let row = match ty { Ty::Record(r) => &**r, r => r };
            let (labels, tail) = row.row_parts();
            for (_, args) in labels {
                if args.len() != 1 {
                    return Err(Unsupported::new("derived_goal_mismatch", ctx.line));
                }
                out.push(part_goal(zonk_ty(ctx.t, &args[0]), QTy::Plain));
            }
            match tail {
                Ty::RowEmpty | Ty::Var(_) | Ty::Rigid(_) => Ok(out),
                _ => Err(Unsupported::new("derived_goal_mismatch", ctx.line)),
            }
        }
        // Net: inference gives no derived instance here, or the type never carries a qualifier.
        (
            Ty::Fn(..)
            | Ty::Con(
                TyCon::Cont | TyCon::Cap(_) | TyCon::Int | TyCon::Float | TyCon::I8 | TyCon::I16
                | TyCon::I32 | TyCon::F32 | TyCon::U8 | TyCon::U16 | TyCon::U32 | TyCon::U64
                | TyCon::Char | TyCon::Bytes | TyCon::Never | TyCon::Bool | TyCon::String
                | TyCon::Unit | TyCon::Fin(_) | TyCon::BF16 | TyCon::F16,
                _,
            ),
            _,
        ) => Err(Unsupported::new("derived_fn_instance", ctx.line)),
        (Ty::Tuple(items), QTy::Plain) if items.is_empty() => {
            Err(Unsupported::new("derived_fn_instance", ctx.line))
        }
        (
            Ty::Con(TyCon::Adt(_) | TyCon::Array | TyCon::Tensor | TyCon::DynFin, _)
            | Ty::Tuple(_) | Ty::Record(_) | Ty::RowExt(..) | Ty::RowEmpty | Ty::Var(_)
            | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error,
            _,
        ) => Err(Unsupported::new("derived_goal_mismatch", ctx.line)),
    }
}

/// Queue every trait goal an answering impl or built-in instance gives at one
/// of its associated types (`assoc_gives`), flowing the subject forward from
/// the giving instance's written associated type into the given trait's head
/// (`Dir::Forward`; `Dir::Both` on supertraits) and tying each shared
/// associated type forward from the given trait into the giving one.
fn enqueue_given_goals(
    r: &Resolved,
    from_tr: TraitId,
    from_derived: bool,
    gives_assoc: &[(TraitId, &str)],
    work: &mut VecDeque<WorkGoal>,
    g: &mut Graph,
    mut read_assoc: impl FnMut(&str, &mut Graph) -> Result<Option<(Ty, QTy)>, Unsupported>,
) -> Result<(), Unsupported> {
    for (given_tr, assoc_name) in gives_assoc {
        let Some((given_ty, given_at)) = read_assoc(assoc_name, g)? else {
            continue;
        };
        let mut shared_assoc = Vec::new();
        for shared_name in shared_assoc_names(r, from_tr, *given_tr) {
            if !g.budget().step() {
                return Err(Unsupported::new("too_large", 1));
            }
            if let Some((_, shared_q)) = read_assoc(&shared_name, g)? {
                shared_assoc.push((shared_name, shared_q, Dir::Forward));
            }
        }
        for s in with_supers(r, *given_tr) {
            if !g.budget().step() {
                return Err(Unsupported::new("too_large", 1));
            }
            let at_dir = if s == *given_tr { Dir::Forward } else { Dir::Both };
            let assoc = if s == *given_tr { shared_assoc.clone() } else { Vec::new() };
            work.push_back(WorkGoal {
                tr: s,
                ty: given_ty.clone(),
                at: given_at.clone(),
                at_dir,
                assoc,
                written_carries: false,
                from_derived,
            });
        }
    }
    Ok(())
}

/// Read `imp`'s `where` clause at `imp_args` / `imp_qargs` and push its scheme
/// goals onto `work`, carrying `from_derived`.
#[allow(clippy::too_many_arguments)]
fn enqueue_impl_goals(
    imp: ImplId,
    head_sc: &Scheme,
    imp_args: &[Ty],
    imp_qargs: &QArgs,
    sink: QId,
    from_derived: bool,
    ctx: &QualCtx<'_>,
    work: &mut VecDeque<WorkGoal>,
    g: &mut Graph,
) -> Result<(), Unsupported> {
    let imp_clause = impl_clause(ctx.r, ctx.t, imp, head_sc, Vec::new());
    let mut imp_ctx = QualCtx {
        r: ctx.r,
        t: ctx.t,
        gen_map: ctx.gen_map,
        must_finish: sink,
        source: ctx.source,
        span: ctx.span,
        line: ctx.line,
        decl_args: Some(imp_qargs),
        from_two_decls: false,
    };
    let sub_goals = scheme_goals(&imp_clause, imp_args, &mut imp_ctx, g)?.scheme;
    work.extend(sub_goals.into_iter().map(|sg| {
        let mut wg = WorkGoal::from(sg);
        wg.from_derived = from_derived;
        wg
    }));
    Ok(())
}

/// Meet the trait goals of a use against `sink`, checking enclosing
/// [`BoundFrame`]s first, then linking each carrying goal with the selected
/// impl's written head and associated types (or built-in instance), following
/// derived instances into their parts, following each selected impl's own
/// scheme goals and every goal an answering instance gives at one of its
/// associated types (`assoc_gives`), and checking unseen marked impls.
///
/// Every impl of the program is walked and held to its declaration whether
/// used or not, and every use reads the trait declaration. What use and impl
/// communicate beyond the declaration stands in the impl's written head and
/// written associated types:
/// - An enclosing bound in `frames` is asked first via
///   [`innermost_matching_frame`]. When one matches (and neither a stand-in
///   nor a carrying derived answer blocks it), carrying goals link their
///   subject in `goal.at_dir` (both ways for direct goals; forward from a
///   giving instance's written associated type into the frame) and their named
///   equations against the frame, reporting `bound_fn_type` when a carrying
///   equation is absent from a matching bound, and no given trait
///   (`assoc_gives`) is queued at that place.
/// - A goal whose type and associated types carry no qualifier is dropped
///   unless an unseen marked impl could run behind it ([`GoalState::may_run_marked`]),
///   in which case it is followed like a carrying goal, except that a goal
///   whose trait gives another trait at an associated type (`assoc_gives`)
///   still queues that given goal whenever an impl or built-in instance
///   answers, while treating the giving goal itself as a non-carrying goal.
/// - For every goal with an instance answer, [`GoalState::standin_may_run_marked`]
///   checks whether a stand-in impl that may be selected once more is known about
///   the type or trait could reach a marked impl (`derived_fn_instance`).
/// - An impl's head arguments are qualified once, its written head and named
///   associated types are linked against the use's nodes with marks held
///   against `sink`, and its own scheme goals are queued.
/// - Where an impl or built-in instance answers a trait with `assoc_gives`,
///   the associated type it writes (read once if the goal also names it) is
///   queued as the given trait's goal with its subject flowing forward into the
///   given trait's head (`Dir::Forward`; `Dir::Both` on supertraits) and each
///   shared associated type tied forward from the given trait's instance into
///   the giving instance's.
/// - A built-in instance links its associated types (`read_builtin_assoc`) and
///   queues the goals it needs (`builtin_instance`) at `at`'s own nodes.
/// - A derived instance queues the goals of its parts ([`derived_parts`]) once
///   per `(trait, type, nodes)` in this meeting, reporting `derived_fn_instance`
///   for nested data types and `derived_goal_mismatch` on a shape mismatch or
///   non-empty `assoc`.
/// - A carrying goal answered by neither a frame in reach nor an instance
///   reports `bound_fn_type`, and a non-carrying one is dropped.
/// - Exceeding `state.limit` reports `bound_goal_limit`.
///
/// Records every linked impl under `proof_key` in `state.met_proofs` for the
/// proof nets ([`check_proof_nets`]).
#[allow(clippy::too_many_arguments)]
pub fn meet_goals(
    goals: Vec<Goal>,
    sink: QId,
    frames: &[BoundFrame],
    proof_key: Option<(NodeId, UseAt)>,
    ctx: &QualCtx<'_>,
    state: &mut GoalState,
    g: &mut Graph,
) -> Result<(), Unsupported> {
    let mut work: VecDeque<WorkGoal> = goals.into_iter().map(WorkGoal::from).collect();
    let mut linked_impls: HashSet<ImplId> = HashSet::new();
    let mut opened: HashSet<(TraitId, Ty, Vec<QId>)> = HashSet::new();
    let mut steps = 0usize;

    while let Some(goal) = work.pop_front() {
        if !g.budget().step() { return Err(Unsupported::new("too_large", 1)); }
        steps += 1;
        if steps > state.limit {
            return Err(Unsupported::new("bound_goal_limit", ctx.line));
        }
        let goal_ty = zonk_ty(ctx.t, &goal.ty);
        let carries = goal.at.contains_fn() || goal.assoc.iter().any(|(_, q, _)| q.contains_fn());
        let gives_assoc = assoc_gives(ctx.r, goal.tr);
        // 1. A bound in reach, innermost frame first.
        if let Some(frame_matches) =
            innermost_matching_frame(frames, goal.tr, &goal_ty, g.budget())?
        {
            let mut fall_through_derived = false;
            let ans_kind = if is_derived_answer(ctx.r, ctx.t, goal.tr, &goal_ty) {
                Some(AnswerKind::Derived)
            } else {
                answer(ctx.r, ctx.t, goal.tr, &goal_ty).map(|ans| {
                    if matches!(ans, Answer::Derived(..)) {
                        unreachable!("is_derived_answer is checked before calling answer");
                    }
                    AnswerKind::of(&ans)
                })
            };
            if let Some(ans_kind) = ans_kind {
                match state.standin_may_run_marked(ctx.r, ctx.t, goal.tr, &goal_ty, ans_kind) {
                    Ok(true) => return Err(Unsupported::new("derived_fn_instance", ctx.line)),
                    Ok(false) => {}
                    Err(kind) => return Err(Unsupported::new(kind, ctx.line)),
                }
                if matches!(ans_kind, AnswerKind::Derived) {
                    if carries {
                        return Err(Unsupported::new("derived_fn_instance", ctx.line));
                    }
                    if gives_assoc.is_empty() {
                        fall_through_derived = true;
                    }
                }
            }
            if !fall_through_derived {
                if carries {
                    for fg in &frame_matches {
                        link_dir(&goal.at, &fg.at, goal.at_dir, ctx, g)?;
                        for (name, assoc_q, dir) in &goal.assoc {
                            if !assoc_q.contains_fn() {
                                continue;
                            }
                            let mut found = false;
                            // Duplicate entries of one name in `fg.assoc` are
                            // tied both ways when the clause is read.
                            for (an, _, fg_q) in &fg.assoc {
                                if !g.budget().step() {
                                    return Err(Unsupported::new("too_large", 1));
                                }
                                if an == name {
                                    link_dir(fg_q, assoc_q, *dir, ctx, g)?;
                                    found = true;
                                }
                            }
                            if !found {
                                return Err(Unsupported::new("bound_fn_type", ctx.line));
                            }
                        }
                    }
                }
                continue;
            }
        }

        let follow_plain = if !carries && gives_assoc.is_empty() {
            match state.may_run_marked(ctx.r, ctx.t, goal.tr, &goal_ty) {
                Ok(true) => true,
                Ok(false) => continue,
                Err(kind) => return Err(Unsupported::new(kind, ctx.line)),
            }
        } else {
            false
        };

        let ans = if is_derived_answer(ctx.r, ctx.t, goal.tr, &goal_ty) {
            None
        } else {
            let Some(ans) = answer(ctx.r, ctx.t, goal.tr, &goal_ty) else {
                if carries {
                    return Err(Unsupported::new("bound_fn_type", ctx.line));
                }
                continue;
            };
            if matches!(ans, Answer::Derived(..)) {
                unreachable!("is_derived_answer is checked before calling answer");
            }
            Some(ans)
        };
        let ans_kind = ans.as_ref().map_or(AnswerKind::Derived, AnswerKind::of);
        match state.standin_may_run_marked(ctx.r, ctx.t, goal.tr, &goal_ty, ans_kind) {
            Ok(true) => return Err(Unsupported::new("derived_fn_instance", ctx.line)),
            Ok(false) => {}
            Err(kind) => return Err(Unsupported::new(kind, ctx.line)),
        }

        match ans {
            Some(Answer::Impl(imp, imp_args)) => {
                let head_sc = ctx
                    .t
                    .impl_heads
                    .get(&imp)
                    .ok_or_else(|| Unsupported::new("missing_impl_head", ctx.line))?;
                if goal.from_derived && names_fn_in_bounds(ctx.r, ctx.t, head_sc) {
                    return Err(Unsupported::new("derived_fn_instance", ctx.line));
                }
                let mut arg_ctx = QualCtx {
                    r: ctx.r,
                    t: ctx.t,
                    gen_map: ctx.gen_map,
                    must_finish: sink,
                    source: ctx.source,
                    span: ctx.span,
                    line: ctx.line,
                    decl_args: None,
                    from_two_decls: false,
                };
                let imp_qargs = qualify_args(
                    ArgsOf::ImplHead,
                    &imp_args,
                    &head_sc.kinds,
                    None,
                    &mut arg_ctx,
                    g,
                )?;
                let mut assoc_cache: HashMap<String, QTy> = HashMap::new();
                let mut read_assoc = |name: &str, g: &mut Graph| -> Result<QTy, Unsupported> {
                    if let Some(q) = assoc_cache.get(name) {
                        return Ok(q.clone());
                    }
                    let (q, _) =
                        read_impl_assoc(ctx.r, ctx.t, imp, name, &imp_qargs, sink, ctx.line, g)?;
                    assoc_cache.insert(name.to_string(), q.clone());
                    Ok(q)
                };

                if carries || follow_plain {
                    let head_q =
                        read_impl_head(ctx.r, ctx.t, imp, &imp_qargs, sink, ctx.line, g)?;
                    link_dir(&goal.at, &head_q, goal.at_dir, ctx, g)?;
                    for (name, assoc_q, dir) in &goal.assoc {
                        let written_assoc = read_assoc(name, g)?;
                        link_dir(&written_assoc, assoc_q, *dir, ctx, g)?;
                    }
                    linked_impls.insert(imp);
                    enqueue_impl_goals(
                        imp,
                        head_sc,
                        &imp_args,
                        &imp_qargs,
                        sink,
                        goal.from_derived,
                        ctx,
                        &mut work,
                        g,
                    )?;
                } else if names_fn_in_bounds(ctx.r, ctx.t, head_sc) {
                    if ty_carries_fn(ctx.r, ctx.t, &head_sc.ty) {
                        return Err(Unsupported::new("derived_fn_instance", ctx.line));
                    }
                    for s in with_supers(ctx.r, goal.tr) {
                        if s != goal.tr {
                            if !g.budget().step() {
                                return Err(Unsupported::new("too_large", 1));
                            }
                            match state.may_run_marked(ctx.r, ctx.t, s, &goal_ty) {
                                Ok(true) => {
                                    return Err(Unsupported::new("derived_fn_instance", ctx.line));
                                }
                                Ok(false) => {}
                                Err(kind) => return Err(Unsupported::new(kind, ctx.line)),
                            }
                        }
                    }
                    linked_impls.insert(imp);
                    enqueue_impl_goals(
                        imp,
                        head_sc,
                        &imp_args,
                        &imp_qargs,
                        sink,
                        goal.from_derived,
                        ctx,
                        &mut work,
                        g,
                    )?;
                } else {
                    if ty_carries_fn(ctx.r, ctx.t, &head_sc.ty) {
                        return Err(Unsupported::new("derived_fn_instance", ctx.line));
                    }
                    for s in with_supers(ctx.r, goal.tr) {
                        if s != goal.tr {
                            if !g.budget().step() {
                                return Err(Unsupported::new("too_large", 1));
                            }
                            match state.may_run_marked(ctx.r, ctx.t, s, &goal_ty) {
                                Ok(true) => {
                                    return Err(Unsupported::new("derived_fn_instance", ctx.line));
                                }
                                Ok(false) => {}
                                Err(kind) => return Err(Unsupported::new(kind, ctx.line)),
                            }
                        }
                    }
                    for (bt, bty) in impl_scheme_type_goals(ctx.r, ctx.t, imp, &imp_args, g.budget())
                        .map_err(|kind| Unsupported::new(kind, 1))?
                    {
                        match state.may_run_marked(ctx.r, ctx.t, bt, &bty) {
                            Ok(true) => {
                                return Err(Unsupported::new("derived_fn_instance", ctx.line))
                            }
                            Ok(false) => {}
                            Err(kind) => return Err(Unsupported::new(kind, ctx.line)),
                        }
                    }
                }

                enqueue_given_goals(
                    ctx.r,
                    goal.tr,
                    goal.from_derived,
                    &gives_assoc,
                    &mut work,
                    g,
                    |name, g| {
                    let raw_assoc_ty = ctx
                        .t
                        .impl_assoc
                        .get(&(imp, name.to_string()))
                        .ok_or_else(|| Unsupported::new("missing_impl_assoc", ctx.line))?;
                    let ty = zonk_ty(ctx.t, &raw_assoc_ty.instantiate(&imp_args));
                    let q = read_assoc(name, g)?;
                    Ok(Some((ty, q)))
                })?;
            }
            Some(Answer::Builtin(needs)) => {
                let mut assoc_cache: HashMap<String, QTy> = HashMap::new();
                let at_for_builtin = if carries || builtin_template(&goal_ty, &goal.at).is_some() {
                    goal.at.clone()
                } else {
                    let mut arg_ctx = QualCtx {
                        r: ctx.r,
                        t: ctx.t,
                        gen_map: ctx.gen_map,
                        must_finish: sink,
                        source: ctx.source,
                        span: ctx.span,
                        line: ctx.line,
                        decl_args: None,
                        from_two_decls: false,
                    };
                    qualify_ty(&goal_ty, None, &mut arg_ctx, g)?
                };
                let mut read_assoc = |name: &str, g: &mut Graph| -> Result<QTy, Unsupported> {
                    if let Some(q) = assoc_cache.get(name) {
                        return Ok(q.clone());
                    }
                    let (q, _) = read_builtin_assoc(
                        ctx.r,
                        ctx.t,
                        goal.tr,
                        name,
                        &goal_ty,
                        &at_for_builtin,
                        sink,
                        ctx.source,
                        ctx.span,
                        ctx.line,
                        g,
                    )?;
                    assoc_cache.insert(name.to_string(), q.clone());
                    Ok(q)
                };

                if carries || follow_plain {
                    for (name, assoc_q, dir) in &goal.assoc {
                        let q_assoc = read_assoc(name, g)?;
                        link_dir(&q_assoc, assoc_q, *dir, ctx, g)?;
                    }
                    if !needs.is_empty() {
                        let Some((tmpl_ty, at_args)) = builtin_template(&goal_ty, &at_for_builtin)
                        else {
                            return Err(Unsupported::new("builtin_goal_mismatch", ctx.line));
                        };
                        let empty_gen = HashMap::new();
                        let mut tmpl_ctx = QualCtx {
                            r: ctx.r,
                            t: ctx.t,
                            gen_map: &empty_gen,
                            must_finish: sink,
                            source: ctx.source,
                            span: ctx.span,
                            line: ctx.line,
                            decl_args: Some(&at_args),
                            from_two_decls: false,
                        };
                        let Some(tmpl_needs) = builtin_instance(ctx.r, goal.tr, &tmpl_ty) else {
                            return Err(Unsupported::new("builtin_goal_mismatch", ctx.line));
                        };
                        if tmpl_needs.len() != needs.len() {
                            return Err(Unsupported::new("builtin_goal_mismatch", ctx.line));
                        }
                        for ((need_tr, need_ty), (tmpl_tr, tmpl_need_ty)) in
                            needs.into_iter().zip(tmpl_needs)
                        {
                            if need_tr != tmpl_tr {
                                return Err(Unsupported::new("builtin_goal_mismatch", ctx.line));
                            }
                            let need_at = qualify_ty(&tmpl_need_ty, None, &mut tmpl_ctx, g)?;
                            work.push_back(WorkGoal {
                                tr: need_tr,
                                ty: zonk_ty(ctx.t, &need_ty),
                                at: need_at,
                                at_dir: Dir::Both,
                                assoc: Vec::new(),
                                written_carries: false,
                                from_derived: goal.from_derived,
                            });
                        }
                    }
                } else {
                    for (need_tr, need_ty) in needs {
                        let need_ty = zonk_ty(ctx.t, &need_ty);
                        match state.may_run_marked(ctx.r, ctx.t, need_tr, &need_ty) {
                            Ok(true) => {
                                return Err(Unsupported::new("derived_fn_instance", ctx.line))
                            }
                            Ok(false) => {}
                            Err(kind) => return Err(Unsupported::new(kind, ctx.line)),
                        }
                    }
                }

                enqueue_given_goals(
                    ctx.r,
                    goal.tr,
                    goal.from_derived,
                    &gives_assoc,
                    &mut work,
                    g,
                    |name, g| {
                    let ty = builtin_assoc(ctx.r, goal.tr, name, &goal_ty)
                        .ok_or_else(|| Unsupported::new("missing_builtin_assoc", ctx.line))?;
                    let ty = zonk_ty(ctx.t, &ty);
                    let q = read_assoc(name, g)?;
                    Ok(Some((ty, q)))
                })?;
            }
            Some(Answer::Derived(..)) => {
                unreachable!("is_derived_answer is checked before calling answer");
            }
            None => {
                if goal.written_carries {
                    return Err(Unsupported::new("derived_fn_instance", ctx.line));
                }
                if !carries && !follow_plain {
                    match state.may_run_marked(ctx.r, ctx.t, goal.tr, &goal_ty) {
                        Ok(true) => return Err(Unsupported::new("derived_fn_instance", ctx.line)),
                        Ok(false) => continue,
                        Err(kind) => return Err(Unsupported::new(kind, ctx.line)),
                    }
                }
                if !goal.assoc.is_empty() {
                    return Err(Unsupported::new("derived_goal_mismatch", ctx.line));
                }
                let mut slots = Vec::new();
                goal.at.collect_slots(Dir::Forward, &ctx.t.param_flow, &mut slots);
                let nodes: Vec<QId> = slots.into_iter().map(|(q, _)| q).collect();
                if opened.insert((goal.tr, goal_ty.clone(), nodes)) {
                    work.extend(
                        derived_parts(goal.tr, &goal_ty, &goal.at, sink, ctx, g)?.into_iter().map(
                            |pg| {
                                let mut wg = WorkGoal::from(pg);
                                wg.from_derived = true;
                                wg
                            },
                        ),
                    );
                }
            }
        }
    }

    if let Some(key) = proof_key {
        let entry = state.met_proofs.entry(key).or_insert_with(|| MetProof {
            linked: HashSet::new(),
            source: ctx.source,
            span: ctx.span,
        });
        entry.linked.extend(linked_impls);
    }

    Ok(())
}

/// Synthetic rigid variables for an impl head's own parameters when expanding
/// its scheme goals without concrete head arguments.
fn head_var_rigids(kinds: &[Kind]) -> Vec<Ty> {
    (0..kinds.len()).map(|i| Ty::Rigid(u32::MAX - i as u32)).collect()
}

/// Expand a scheme's bounds and trait/equation predicates at its body
/// variables `gvs`, including supertraits, as the `(TraitId, Ty)` facts in
/// scope while walking its body.
pub fn scheme_scope_bounds(
    r: &Resolved,
    t: &Typed,
    sc: &Scheme,
    gvs: &[Ty],
    budget: &Budget,
) -> Vec<(TraitId, Ty)> {
    let mut out = Vec::new();
    for entry in scheme_goal_entries(r, t, sc) {
        let subj = zonk_ty(t, &zonk_ty(t, entry.subject).instantiate(gvs));
        for tr in with_supers(r, entry.tr) {
            if !budget.step() {
                return out;
            }
            out.push((tr, subj.clone()));
        }
    }
    out
}

/// Whether `scope_bounds` proves `(tr, ty)` directly or through the sub-goals
/// of `answer` (for instance `Ord[Option[k]]` from `where Ord[k]`).
///
/// Charges `budget` once per goal taken from the queue; returns `false`
/// immediately if `budget` passes its limit.
pub fn goal_proved_in_scope(
    r: &Resolved,
    t: &Typed,
    tr: TraitId,
    ty: &Ty,
    scope_bounds: &ScopeBounds,
    budget: &Budget,
) -> bool {
    let mut work = VecDeque::from([(tr, zonk_ty(t, ty))]);
    let mut seen = HashSet::new();
    let mut steps = 0usize;
    while let Some((cur_tr, cur_ty)) = work.pop_front() {
        if !budget.step() {
            return false;
        }
        if !seen.insert((cur_tr, cur_ty.clone())) {
            continue;
        }
        steps += 1;
        if steps > MAX_GOAL_STEPS {
            return false;
        }
        if scope_bounds.contains(&(cur_tr, cur_ty.clone())) {
            continue;
        }
        if !ty_has_var(&cur_ty) {
            continue;
        }
        if is_derived_answer(r, t, cur_tr, &cur_ty) {
            let mut subs = Vec::new();
            let mut unknown = HashSet::new();
            if walk_derived_payload(
                r,
                t,
                shows_with(r, cur_tr),
                &cur_ty,
                budget,
                &mut subs,
                &mut unknown,
                None,
            )
            .is_err()
            {
                return false;
            }
            for (st, sty) in subs {
                work.push_back((st, zonk_ty(t, &sty)));
            }
            continue;
        }
        match answer(r, t, cur_tr, &cur_ty) {
            Some(Answer::Impl(imp, args)) => {
                let Ok(sub_goals) = impl_scheme_type_goals(r, t, imp, &args, budget) else {
                    return false;
                };
                for (bt, bty) in sub_goals {
                    work.push_back((bt, bty));
                }
            }
            Some(Answer::Builtin(subs)) => {
                for (st, sty) in subs {
                    work.push_back((st, zonk_ty(t, &sty)));
                }
            }
            Some(Answer::Derived(..)) => {
                unreachable!("is_derived_answer is checked before calling answer");
            }
            None => return false,
        }
    }
    true
}

/// Every goal of `imp`'s own scheme at `args`: its bounds, trait predicates,
/// and equation owners. Pre-checks each instantiated type's minimum byte size
/// against `budget` before building it.
fn impl_scheme_type_goals(
    r: &Resolved,
    t: &Typed,
    imp: ImplId,
    args: &[Ty],
    budget: &Budget,
) -> Result<Vec<(TraitId, Ty)>, &'static str> {
    let Some(head_sc) = t.impl_heads.get(&imp) else {
        return Ok(Vec::new());
    };
    let entries = scheme_goal_entries(r, t, head_sc);
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let Some(ty) = instantiate_ty_checked(t, entry.subject, args, budget) else {
            return Err("too_large");
        };
        out.push((entry.tr, ty));
    }
    Ok(out)
}

/// Whether an unproved goal with no answer is searched by selecting every
/// impl of `tr` rather than assuming it may reach a marked impl: structural
/// traits and traits declared outside the library.
fn search_all_impls_when_unproved(r: &Resolved, tr: TraitId) -> bool {
    let ti = r.trait_(tr);
    ti.structural || !is_library_module(&r.modules[ti.module])
}

/// Select every impl of `tr` (filtered to data type `adt` when `Some`),
/// queueing its own scheme goals at the variables of its head. Each queued
/// goal is marked proved only when `trust_checked` is true and inference
/// recorded the impl in [`Typed::checked_specialized_overrides`]; otherwise it
/// stays unproved. Returns `Ok(true)` immediately if any selected impl is
/// marked.
#[allow(clippy::too_many_arguments)]
fn enqueue_impls(
    r: &Resolved,
    t: &Typed,
    marked: &HashSet<ImplId>,
    tr: TraitId,
    adt: Option<TypeId>,
    trust_checked: bool,
    work: &mut VecDeque<(TraitId, Ty, bool)>,
    budget: &Budget,
) -> Result<bool, &'static str> {
    let mut matching = Vec::new();
    let ids = match adt {
        Some(u) => t.impl_index.for_con(tr, TyCon::Adt(u)),
        None => t.impl_index.for_trait(tr),
    };
    for &imp_id in ids {
        if marked.contains(&imp_id) {
            return Ok(true);
        }
        if let Some(head_sc) = t.impl_heads.get(&imp_id) {
            matching.push((&r.impls[imp_id.index()], head_sc));
        }
    }
    if matching.len() > 1 {
        let mut keyed: Vec<_> = matching
            .into_iter()
            .map(|(imp, sc)| (impl_order_key(r, t, imp), imp, sc))
            .collect();
        keyed.sort_by(|(a, _, _), (b, _, _)| a.cmp(b));
        matching = keyed.into_iter().map(|(_, imp, sc)| (imp, sc)).collect();
    }
    for (imp, head_sc) in matching {
        let bound_proved = trust_checked && t.checked_specialized_overrides.contains(&imp.id);
        let rigids = head_var_rigids(&head_sc.kinds);
        for (bt, bty) in impl_scheme_type_goals(r, t, imp.id, &rigids, budget)? {
            work.push_back((bt, bty, bound_proved));
        }
    }
    Ok(false)
}

/// Queue the impls that may answer `(tr, ty)` in place of `ans` once more is
/// known about the type or the trait via [`enqueue_impls`]. Returns
/// `Ok(true)` if one of them is marked.
///
/// - `Answer::Impl(imp, _)` when `shows_with(r, tr) != tr` (`Display`):
///   - answered by an impl of `tr`: queue `shows_with(r, tr)` at `ty`, unproved;
///   - answered by an impl of `shows_with(r, tr)` at a type with a variable:
///     select every impl of `tr` for that data type, unproved.
/// - `Answer::Derived(..)` at a data type with a variable: select every impl
///   of that data type for `tr` (trusting checked overrides when `proved` is
///   true) and for `shows_with(r, tr)` (unproved).
/// - `Answer::Builtin(_)`: nothing.
#[allow(clippy::too_many_arguments)]
fn enqueue_standins(
    r: &Resolved,
    t: &Typed,
    marked: &HashSet<ImplId>,
    tr: TraitId,
    ty: &Ty,
    ans: AnswerKind,
    proved: bool,
    work: &mut VecDeque<(TraitId, Ty, bool)>,
    budget: &Budget,
) -> Result<bool, &'static str> {
    let field_tr = shows_with(r, tr);
    match ans {
        AnswerKind::Impl(imp) => {
            if field_tr == tr {
                return Ok(false);
            }
            if r.impls[imp.index()].trait_id == Some(tr) {
                work.push_back((field_tr, ty.clone(), false));
            } else if ty_has_var(ty) {
                if let Ty::Con(TyCon::Adt(u), _) = ty {
                    return enqueue_impls(r, t, marked, tr, Some(*u), false, work, budget);
                }
            }
            Ok(false)
        }
        AnswerKind::Derived => {
            if ty_has_var(ty) {
                if let Ty::Con(TyCon::Adt(u), _) = ty {
                    if enqueue_impls(r, t, marked, tr, Some(*u), proved, work, budget)? {
                        return Ok(true);
                    }
                    if field_tr != tr
                        && enqueue_impls(r, t, marked, field_tr, Some(*u), false, work, budget)?
                    {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        }
        AnswerKind::Builtin => Ok(false),
    }
}

/// Ask whether a stand-in impl that may answer `(tr, ty)` in place of `ans`
/// could reach a marked impl.
#[allow(clippy::too_many_arguments)]
fn standin_may_run_marked_impl(
    r: &Resolved,
    t: &Typed,
    marked: &HashSet<ImplId>,
    tr: TraitId,
    ty: &Ty,
    ans: AnswerKind,
    limit: usize,
    budget: &Budget,
) -> Result<bool, &'static str> {
    let mut work = VecDeque::new();
    if enqueue_standins(r, t, marked, tr, ty, ans, true, &mut work, budget)? {
        return Ok(true);
    }
    if work.is_empty() {
        return Ok(false);
    }
    search_marked_impls(r, t, marked, work, limit, budget)
}

/// Core type-only reachability search for unseen marked impls.
///
/// Follows:
/// - The impl, built-in needs, or derived impls and needs of [`answer`],
///   along with each selected impl's bounds and equation owners.
/// - The trait's supertraits (`with_supers`) at the same type.
/// - Every trait an impl or built-in answer gives at one of its associated
///   types (`assoc_gives`, read via [`Typed::assoc_type`]).
/// - Stand-in impls that may answer `(tr, ty)` once more is known about the
///   type or trait ([`enqueue_standins`]).
/// - Behind a derived answer: every impl of `shows_with(tr)` at each data type
///   `reach_core` reaches with a variable (trusting checked overrides when
///   `proved` and `shows_with(tr) == tr`) or in approximation mode (unproved).
/// - A goal with no answer: ends if proved by a bound; if unproved, selects
///   every impl of a structural or non-library trait (and `shows_with`)
///   unproved, or answers `true` for a non-structural library trait.
fn search_marked_impls(
    r: &Resolved,
    t: &Typed,
    marked: &HashSet<ImplId>,
    mut work: VecDeque<(TraitId, Ty, bool)>,
    limit: usize,
    budget: &Budget,
) -> Result<bool, &'static str> {
    let mut seen: HashSet<(TraitId, Ty, bool)> = HashSet::new();
    let mut steps = 0usize;

    while let Some((tr, ty, proved)) = work.pop_front() {
        if !budget.step() { return Err("too_large"); }
        if (proved && seen.contains(&(tr, ty.clone(), false)))
            || !seen.insert((tr, ty.clone(), proved))
        {
            continue;
        }
        steps += 1;
        if steps > limit {
            return Err("bound_goal_limit");
        }
        for s in with_supers(r, tr) {
            if s != tr {
                if !budget.step() {
                    return Err("too_large");
                }
                work.push_back((s, ty.clone(), proved));
            }
        }
        let field_tr = shows_with(r, tr);
        if is_derived_answer(r, t, tr, &ty) {
            let mut subs = Vec::new();
            let mut unknown = HashSet::new();
            let mut reached_var_adts = HashSet::new();
            walk_derived_payload(
                r,
                t,
                field_tr,
                &ty,
                budget,
                &mut subs,
                &mut unknown,
                Some(&mut reached_var_adts),
            )?;
            if unknown.iter().any(|&u| {
                t.impl_index
                    .for_con(field_tr, TyCon::Adt(u))
                    .iter()
                    .any(|imp_id| marked.contains(imp_id))
            }) {
                return Ok(true);
            }
            for (st, sty) in subs {
                work.push_back((st, zonk_ty(t, &sty), proved));
            }
            if enqueue_standins(r, t, marked, tr, &ty, AnswerKind::Derived, proved, &mut work, budget)? {
                return Ok(true);
            }
            let mut adts: Vec<TypeId> = reached_var_adts.union(&unknown).copied().collect();
            // Sort in place with no scratch allocation; `(module, name)` is unique per type.
            adts.sort_unstable_by_key(|&u| (module_key(&r.modules[r.ty(u).module]), r.ty(u).name.as_str()));
            for u in adts {
                let trust = proved && field_tr == tr && !unknown.contains(&u);
                if enqueue_impls(r, t, marked, field_tr, Some(u), trust, &mut work, budget)? {
                    return Ok(true);
                }
            }
            continue;
        }
        match answer(r, t, tr, &ty) {
            Some(ans) => match &ans {
                Answer::Impl(imp, args) => {
                    if marked.contains(imp) {
                        return Ok(true);
                    }
                    for (bt, bty) in impl_scheme_type_goals(r, t, *imp, args, budget)? {
                        work.push_back((bt, bty, proved));
                    }
                    for (given_tr, assoc_name) in assoc_gives(r, tr) {
                        if let Some(raw_assoc) = t.impl_assoc.get(&(*imp, assoc_name.to_string())) {
                            let Some(assoc_ty) =
                                instantiate_ty_checked(t, raw_assoc, args, budget)
                            else {
                                return Err("too_large");
                            };
                            work.push_back((given_tr, assoc_ty, proved));
                        } else if let Some(assoc_ty) = t.assoc_type(r, tr, assoc_name, &ty) {
                            work.push_back((given_tr, zonk_ty(t, &assoc_ty), proved));
                        }
                    }
                    if enqueue_standins(
                        r,
                        t,
                        marked,
                        tr,
                        &ty,
                        AnswerKind::of(&ans),
                        false,
                        &mut work,
                        budget,
                    )? {
                        return Ok(true);
                    }
                }
                Answer::Builtin(subs) => {
                    for (st, sty) in subs {
                        work.push_back((*st, zonk_ty(t, sty), proved));
                    }
                    for (given_tr, assoc_name) in assoc_gives(r, tr) {
                        if let Some(assoc_ty) = t.assoc_type(r, tr, assoc_name, &ty) {
                            work.push_back((given_tr, zonk_ty(t, &assoc_ty), proved));
                        }
                    }
                }
                Answer::Derived(..) => {
                    unreachable!("is_derived_answer is checked before calling answer");
                }
            },
            None => {
                if !proved {
                    if search_all_impls_when_unproved(r, tr) {
                        if enqueue_impls(r, t, marked, tr, None, false, &mut work, budget)? {
                            return Ok(true);
                        }
                        if field_tr != tr
                            && enqueue_impls(r, t, marked, field_tr, None, false, &mut work, budget)?
                        {
                            return Ok(true);
                        }
                    } else {
                        return Ok(true);
                    }
                }
            }
        }
    }

    Ok(false)
}

fn proof_in_program(r: &Resolved, sp: &SiteProof) -> bool {
    if let Some((tr, _)) = sp.default {
        return !is_library_module(&r.modules[r.trait_(tr).module]);
    }
    if let Some(d) = sp.def {
        return !is_library_def(r, d);
    }
    true
}

fn proof_line(r: &Resolved, sources: &SourceMap, sp: &SiteProof) -> usize {
    if let Some((tr, mi)) = sp.default {
        let ti = r.trait_(tr);
        let source = r.modules[ti.module].source;
        let span = ti.methods.get(mi as usize).map_or(Span::DUMMY, |m| m.span);
        return sources.get(source).line(span.start);
    }
    if let Some(d) = sp.def {
        let di = r.def(d);
        return sources.get(di.source).line(di.span.start);
    }
    0
}

/// Check both proof nets against `Typed::proofs` once a clean walk completes:
/// - At each met use: every recorded `By::Impl` step at a type carrying a
///   qualifier must be among the impls linked for that use, else
///   `derived_fn_instance`. A non-root step (`st.reach != Reach::Root`) whose
///   trait and type cannot reach any marked impl (`may_run_marked == Ok(false)`)
///   is permitted.
/// - Over all program entries in `Typed::proofs`: every entry containing a
///   `By::Impl` step at a type carrying a qualifier, or reaching a marked impl,
///   must have been met by some use, else `goal_not_met`.
pub fn check_proof_nets(
    r: &Resolved,
    t: &Typed,
    sources: &SourceMap,
    state: &mut GoalState,
) -> Result<Vec<Unsupported>, Unsupported> {
    let use_at_tag = |at: UseAt| match at {
        UseAt::Expr => 0u8,
        UseAt::Interp => 1,
        UseAt::Place => 2,
    };

    let mut met_entries = Vec::with_capacity(state.met_proofs.len());
    for (&key, met) in &state.met_proofs {
        let Some(sp) = t.proofs.get(&key) else { continue };
        let (owner_key, owner_start) = super::proof_owner_order_key(r, sp);
        let rel_offset = met.span.start.saturating_sub(owner_start);
        let at_tag = use_at_tag(key.1);
        let line = sources.get(met.source).line(met.span.start);
        met_entries.push(((owner_key, rel_offset, at_tag, key.0.0), key, line, sp));
    }
    met_entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let mut use_reports: BTreeMap<(usize, u32), &'static str> = BTreeMap::new();
    for ((_, _, _, node_id), key, line, sp) in met_entries {
        if use_reports.contains_key(&(line, node_id)) {
            continue;
        }
        for st in &sp.steps {
            let By::Impl(imp, ty) = &st.by else { continue };
            if !ty_carries_fn(r, t, ty)
                || state.met_proofs.get(&key).is_some_and(|m| m.linked.contains(imp))
            {
                continue;
            }
            let kind = if st.reach == Reach::Root {
                Some("derived_fn_instance")
            } else if let Some(tr) = r.impls[imp.index()].trait_id {
                match state.may_run_marked(r, t, tr, ty) {
                    Ok(true) => Some("derived_fn_instance"),
                    Ok(false) => None,
                    Err("too_large") => return Err(Unsupported::new("too_large", 1)),
                    Err(k) => Some(k),
                }
            } else {
                Some("derived_fn_instance")
            };
            if let Some(k) = kind {
                use_reports.insert((line, node_id), k);
                break;
            }
        }
    }
    let mut out: Vec<Unsupported> = use_reports
        .into_iter()
        .map(|((line, _), kind)| Unsupported::new(kind, line))
        .collect();

    let is_unmet = |key: &(NodeId, UseAt), sp: &SiteProof| {
        proof_in_program(r, sp) && !state.met_proofs.contains_key(key)
    };
    let unmet_count = t.proofs.iter().filter(|(key, sp)| is_unmet(key, sp)).count();
    let mut unmet_entries = Vec::with_capacity(unmet_count);
    if unmet_count > 0 {
        for (key, sp) in &t.proofs {
            if !is_unmet(key, sp) {
                continue;
            }
            let (owner_key, _) = super::proof_owner_order_key(r, sp);
            unmet_entries.push(((owner_key, use_at_tag(key.1), key.0.0), sp));
        }
        unmet_entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    }

    let mut unmet_lines: Vec<usize> = Vec::new();
    for (_, sp) in unmet_entries {
        let mut has_marked = false;
        for st in &sp.steps {
            let By::Impl(imp, ty) = &st.by else { continue };
            if ty_carries_fn(r, t, ty) {
                has_marked = true;
                break;
            }
            if let Some(tr) = r.impls[imp.index()].trait_id {
                match state.may_run_marked(r, t, tr, ty) {
                    Ok(true) => {
                        has_marked = true;
                        break;
                    }
                    Ok(false) => {}
                    Err("too_large") => return Err(Unsupported::new("too_large", 1)),
                    Err(_) => {
                        has_marked = true;
                        break;
                    }
                }
            }
        }
        if has_marked {
            unmet_lines.push(proof_line(r, sources, sp));
        }
    }
    unmet_lines.sort_unstable();
    out.extend(unmet_lines.into_iter().map(|line| Unsupported::new("goal_not_met", line)));
    Ok(out)
}
