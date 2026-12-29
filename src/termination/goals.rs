//! Trait goals of a use and of an impl's head: building goals from a scheme's
//! bounds and equations, reading impl heads and associated types, linking uses
//! with selected impls and built-in instances, checking unseen marked impls,
//! and checking both proof nets against `Typed::proofs`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::rc::Rc;

use crate::ast::{ItemKind, NodeId};
use crate::ids::{ImplId, TraitId, TypeId};
use crate::infer::{
    answer, builtin_assoc, builtin_instance, shows_with, with_supers, Answer, By, Reach, SiteProof,
    Typed, MAX_GOAL_STEPS,
};
use crate::resolve::{Resolved, UseAt};
use crate::span::{SourceId, SourceMap, Span};
use crate::types::{Kind, Pred, Scheme, Ty, TyCon};

use super::graph::{EdgeWhy, Graph, QId};
use super::qty::{
    identity, qualify_args, qualify_ty, zonk_ty, ArgsOf, Dir, QArg, QArgs, QTy, QualCtx, UseArgs,
};
use super::sub::sub;
use super::{is_library_def, is_library_module, Unsupported};

/// A trait that must hold of a type at a use. `at` is the type as it stands
/// there; `assoc` gives, for each associated type of `tr` that the scheme
/// names, the type it has there. Both are nodes of the use itself.
pub struct Goal {
    pub tr: TraitId,
    pub ty: Ty,
    pub at: QTy,
    pub assoc: Vec<(String, QTy)>,
}

/// Shared state for goal meeting, unseen-impl queries, and proof nets across
/// one termination pass run.
pub struct GoalState {
    /// Non-library impls of the program whose written head carries a qualifier.
    pub marked_impls: HashSet<ImplId>,
    /// Cached answers of [`may_run_marked_impl`] per `(tr, ty)`.
    marked_cache: HashMap<(TraitId, Ty), Result<bool, &'static str>>,
    /// Cached answers of the `Display`-specific check at a carrying goal per
    /// `(tr, ty, imp)`.
    display_marked_cache: HashMap<(TraitId, Ty, ImplId), Result<bool, &'static str>>,
    /// For each proof site met during the walk, the impls linked for it,
    /// whether any goal at the site carried a qualifier, and the source
    /// location of the use that met it.
    pub met_proofs: HashMap<(NodeId, UseAt), (HashSet<ImplId>, bool, SourceId, Span)>,
}

impl GoalState {
    pub fn new(r: &Resolved, t: &Typed) -> Self {
        let mut marked_impls = HashSet::new();
        for imp in &r.impls {
            if is_library_module(&r.modules[imp.module]) {
                continue;
            }
            if let Some(head_sc) = t.impl_heads.get(&imp.id) {
                if ty_carries_fn(r, t, &head_sc.ty) {
                    marked_impls.insert(imp.id);
                }
            }
        }
        Self {
            marked_impls,
            marked_cache: HashMap::new(),
            display_marked_cache: HashMap::new(),
            met_proofs: HashMap::new(),
        }
    }

    /// Ask whether a goal `(tr, ty)` could reach a marked impl unseen, caching
    /// the answer per `(tr, ty)`.
    pub fn may_run_marked(&mut self, r: &Resolved, t: &Typed, tr: TraitId, ty: &Ty) -> Result<bool, &'static str> {
        if self.marked_impls.is_empty() {
            return Ok(false);
        }
        let key = (tr, ty.clone());
        if let Some(&cached) = self.marked_cache.get(&key) {
            return cached;
        }
        let res = may_run_marked_impl_with_limit(r, t, &self.marked_impls, tr, ty, MAX_GOAL_STEPS);
        self.marked_cache.insert(key, res);
        res
    }

    /// Ask the two `Display`-specific unseen-impl questions for a carrying
    /// goal of `Display` answered by `imp`, caching per `(tr, ty, imp)`.
    fn display_may_run_marked(
        &mut self,
        r: &Resolved,
        t: &Typed,
        tr: TraitId,
        ty: &Ty,
        imp: ImplId,
        limit: usize,
    ) -> Result<bool, &'static str> {
        if self.marked_impls.is_empty() || shows_with(r, tr) == tr {
            return Ok(false);
        }
        let key = (tr, ty.clone(), imp);
        if limit == MAX_GOAL_STEPS {
            if let Some(&cached) = self.display_marked_cache.get(&key) {
                return cached;
            }
        }
        let res = display_may_run_marked_impl(r, t, &self.marked_impls, tr, ty, imp, limit);
        if limit == MAX_GOAL_STEPS {
            self.display_marked_cache.insert(key, res);
        }
        res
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
fn ty_has_var(ty: &Ty) -> bool {
    let mut found = false;
    ty.walk(&mut |x| {
        if matches!(x, Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_)) {
            found = true;
        }
    });
    found
}

/// Whether a scheme's own bounds or equations name a function type or an
/// effect-row argument before any argument of a use is put in, with types
/// settled through `Typed.subst`.
pub fn names_fn_in_bounds(r: &Resolved, t: &Typed, sc: &Scheme) -> bool {
    if sc.bounds.iter().any(|(_, ty)| ty_carries_fn(r, t, ty)) {
        return true;
    }
    sc.preds.iter().any(|pred| match pred {
        Pred::Trait(_, ty) => ty_carries_fn(r, t, ty),
        Pred::AssocEq(_, subject, _, val) => {
            ty_carries_fn(r, t, subject) || ty_carries_fn(r, t, val)
        }
        Pred::OneShot(_)
        | Pred::ThreadSafe(_)
        | Pred::Pure(_)
        | Pred::Carries(..)
        | Pred::Send(_)
        | Pred::Data(_) => false,
    })
}

/// Build declaration arguments in scheme order (`0..own_params.len()`) from
/// the [`UseArgs`] allocated for a copy.
pub fn use_args_to_qargs(
    own_params: &[(u32, Kind)],
    use_args: &UseArgs,
    line: usize,
    g: &mut Graph,
) -> Result<QArgs, Unsupported> {
    let mut nodes = Vec::with_capacity(own_params.len());
    let mut tys = Vec::with_capacity(own_params.len());
    for &(param_idx, kind) in own_params {
        let Some(ty) = use_args.tys.get(&param_idx) else {
            return Err(Unsupported::new("missing_inst_arg", line));
        };
        let arg = match kind {
            Kind::Type | Kind::RecordRow => use_args
                .nodes
                .get(&param_idx)
                .cloned()
                .ok_or_else(|| Unsupported::new("missing_inst_arg", line))?,
            Kind::EffectRow => {
                let row = use_args
                    .rows
                    .get(&param_idx)
                    .cloned()
                    .ok_or_else(|| Unsupported::new("missing_inst_arg", line))?;
                // A bound or equation can name a scheme's own effect-row
                // variable only inside a function type or an effect-row
                // argument, in which case `names_fn_in_bounds` has already
                // reported the scheme; no goal ever reads this node.
                QArg::EffectRow(g.fresh(), row)
            }
        };
        nodes.push(arg);
        tys.push(ty.clone());
    }
    Ok(QArgs { nodes, tys: Rc::from(tys) })
}

/// Qualify a settled type appearing in a scheme bound or equation, reading a
/// bare record row as the record made of it.
fn qualify_goal_ty(ty: &Ty, ctx: &mut QualCtx<'_>, g: &mut Graph) -> Result<QTy, Unsupported> {
    let is_record_row = match ty {
        Ty::RowEmpty | Ty::RowExt(..) => true,
        Ty::Gen(i) => matches!(
            ctx.decl_args.and_then(|d| d.nodes.get(*i as usize)),
            Some(QArg::RecordRow(_))
        ),
        Ty::Var(v) => ctx.t.subst.var_kind(*v) == Kind::RecordRow,
        _ => false,
    };
    if is_record_row {
        qualify_ty(&Ty::Record(Box::new(ty.clone())), None, ctx, g)
    } else {
        qualify_ty(ty, None, ctx, g)
    }
}

/// Turn the bounds and equations of `sc` into [`Goal`]s at `args_ty` (recorded
/// types with effects) and `decl_args` (qualified nodes in scheme order).
///
/// Each bound produces a goal for its trait and every supertrait
/// (`with_supers`) at the same type and nodes. Each equation
/// `Owner[s]::Name = v` attaches `v` to the goal of `Owner` at `s`, creating
/// that goal (and its supertraits) if no bound gave it. Reports
/// `bound_fn_type` before reading any type if `sc` names a function type or an
/// effect-row argument in its own bounds or equations.
pub fn scheme_goals(
    sc: &Scheme,
    args_ty: &[Ty],
    decl_args: &QArgs,
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<Vec<Goal>, Unsupported> {
    if names_fn_in_bounds(ctx.r, ctx.t, sc) {
        return Err(Unsupported::new("bound_fn_type", ctx.line));
    }
    let has_any = !sc.bounds.is_empty()
        || sc
            .preds
            .iter()
            .any(|p| matches!(p, Pred::Trait(..) | Pred::AssocEq(..)));
    if !has_any {
        return Ok(Vec::new());
    }

    let mut goal_ctx = QualCtx {
        r: ctx.r,
        t: ctx.t,
        gen_map: ctx.gen_map,
        must_finish: ctx.must_finish,
        source: ctx.source,
        span: ctx.span,
        line: ctx.line,
        decl_args: Some(decl_args),
    };
    // Track each goal's settled pre-instantiation subject so equations attach
    // to the exact goal of the scheme parameter they name.
    let mut keys: Vec<(TraitId, Ty)> = Vec::new();
    let mut goals: Vec<Goal> = Vec::new();

    let mut add_bound = |tr: TraitId,
                         bty: &Ty,
                         goal_ctx: &mut QualCtx<'_>,
                         g: &mut Graph|
     -> Result<(), Unsupported> {
        let bty_z = zonk_ty(goal_ctx.t, bty);
        let ty = zonk_ty(goal_ctx.t, &bty_z.instantiate(args_ty));
        let at = qualify_goal_ty(&bty_z, goal_ctx, g)?;
        for s in with_supers(goal_ctx.r, tr) {
            if !keys.iter().any(|(kt, kty)| *kt == s && *kty == bty_z) {
                keys.push((s, bty_z.clone()));
                goals.push(Goal { tr: s, ty: ty.clone(), at: at.clone(), assoc: Vec::new() });
            }
        }
        Ok(())
    };

    for (tr, bty) in &sc.bounds {
        add_bound(*tr, bty, &mut goal_ctx, g)?;
    }
    for pred in &sc.preds {
        if let Pred::Trait(tr, bty) = pred {
            add_bound(*tr, bty, &mut goal_ctx, g)?;
        }
    }

    for pred in &sc.preds {
        let Pred::AssocEq(owner, subj, name, val) = pred else { continue };
        let subj_z = zonk_ty(goal_ctx.t, subj);
        let val_z = zonk_ty(goal_ctx.t, val);
        let val_q = qualify_goal_ty(&val_z, &mut goal_ctx, g)?;
        if let Some(pos) = keys.iter().position(|(kt, kty)| *kt == *owner && *kty == subj_z) {
            goals[pos].assoc.push((name.clone(), val_q));
        } else {
            let ty = zonk_ty(goal_ctx.t, &subj_z.instantiate(args_ty));
            let at = qualify_goal_ty(&subj_z, &mut goal_ctx, g)?;
            for s in with_supers(goal_ctx.r, *owner) {
                if !keys.iter().any(|(kt, kty)| *kt == s && *kty == subj_z) {
                    let assoc =
                        if s == *owner { vec![(name.clone(), val_q.clone())] } else { Vec::new() };
                    keys.push((s, subj_z.clone()));
                    goals.push(Goal { tr: s, ty: ty.clone(), at: at.clone(), assoc });
                }
            }
        }
    }

    Ok(goals)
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
    };
    qualify_ty(&head_sc.ty, Some(whead), &mut ctx, g)
}

/// Read the written associated type `name` of `imp` at `imp_args`, holding its
/// written marks against `sink`. Returns `(qualified_ty, recorded_identity)`.
///
/// Shared by the impl-side method declaration reader and the use-side goal
/// linker so both read an impl's associated type through one path.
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
    };
    let q_assoc = qualify_ty(assoc_ty, Some(wassoc), &mut ctx, g)?;
    Ok((q_assoc, identity(assoc_ty)))
}

/// Extract `(template_ty, at_args)` from a goal's type and qualified nodes so
/// `builtin_assoc` and `builtin_instance` can be queried at `Gen(0)..` and
/// read back with `at`'s own arguments as `decl_args`.
pub(crate) fn builtin_template(ty: &Ty, at: &QTy) -> Option<(Ty, QArgs)> {
    match (ty, at) {
        (Ty::Con(TyCon::Array, ty_args), QTy::Array(elem)) if ty_args.len() == 1 => {
            let qargs = QArgs {
                nodes: vec![QArg::Ty((**elem).clone())],
                tys: Rc::from([identity(&ty_args[0])]),
            };
            Some((Ty::Con(TyCon::Array, vec![Ty::Gen(0)]), qargs))
        }
        (Ty::Con(con, ty_args), QTy::Con { con: qcon, args })
            if con == qcon && ty_args.len() == args.nodes.len() =>
        {
            let gens = (0..ty_args.len() as u32).map(Ty::Gen).collect();
            Some((Ty::Con(*con, gens), args.clone()))
        }
        _ => None,
    }
}

/// Meet the trait goals of a use against `sink`, linking each carrying goal
/// with the selected impl's written head and associated types (or built-in
/// instance), following the impl's own scheme goals, and checking unseen
/// marked impls.
///
/// Every impl of the program is walked and held to its declaration whether
/// used or not, and every use reads the trait declaration. What use and impl
/// communicate beyond the declaration stands in the impl's written head and
/// written associated types:
/// - A goal whose type and associated types carry no qualifier is dropped
///   unless an unseen marked impl could run behind it (`derived_fn_instance`).
/// - An impl's head arguments are qualified once, its written head and named
///   associated types are linked in both directions (`Dir::Both`) against the
///   use's nodes with marks held against `sink`, and its own scheme goals are
///   queued. For `Display`, the two unseen-impl checks (`Display` via `Show`,
///   and `Show` behind `Display`) are also asked.
/// - A built-in instance links its associated types (`builtin_assoc`) and
///   queues the goals it needs (`builtin_instance`) at `at`'s own nodes.
/// - A derived instance at a carrying type reports `derived_fn_instance`.
/// - A goal with no single instance answer (met by an enclosing bound) reports
///   `bound_fn_type`.
/// - Exceeding `MAX_GOAL_STEPS` reports `bound_goal_limit`.
///
/// Records every linked impl under `proof_key` in `state.met_proofs` for the
/// proof nets ([`check_proof_nets`]).
#[allow(clippy::too_many_arguments)]
pub fn meet_goals(
    goals: Vec<Goal>,
    sink: QId,
    proof_key: Option<(NodeId, UseAt)>,
    report_carrying: bool,
    ctx: &QualCtx<'_>,
    state: &mut GoalState,
    g: &mut Graph,
) -> Result<(), Unsupported> {
    meet_goals_with_limit(goals, sink, proof_key, report_carrying, MAX_GOAL_STEPS, ctx, state, g)
}

/// Same as [`meet_goals`] with an explicit goal-step limit (used directly by
/// unit tests of `bound_goal_limit`).
#[allow(clippy::too_many_arguments)]
pub fn meet_goals_with_limit(
    goals: Vec<Goal>,
    sink: QId,
    proof_key: Option<(NodeId, UseAt)>,
    report_carrying: bool,
    limit: usize,
    ctx: &QualCtx<'_>,
    state: &mut GoalState,
    g: &mut Graph,
) -> Result<(), Unsupported> {
    let mut work: VecDeque<Goal> = goals.into();
    let mut linked_impls: HashSet<ImplId> = HashSet::new();
    let mut steps = 0usize;
    let mut saw_carrying = false;

    while let Some(goal) = work.pop_front() {
        steps += 1;
        if steps > limit {
            return Err(Unsupported::new("bound_goal_limit", ctx.line));
        }
        let goal_ty = zonk_ty(ctx.t, &goal.ty);
        let carries = goal.at.contains_fn() || goal.assoc.iter().any(|(_, q)| q.contains_fn());
        if !carries {
            let unseen = if limit == MAX_GOAL_STEPS {
                state.may_run_marked(ctx.r, ctx.t, goal.tr, &goal_ty)
            } else {
                may_run_marked_impl_with_limit(
                    ctx.r,
                    ctx.t,
                    &state.marked_impls,
                    goal.tr,
                    &goal_ty,
                    limit,
                )
            };
            match unseen {
                Ok(true) => return Err(Unsupported::new("derived_fn_instance", ctx.line)),
                Ok(false) => continue,
                Err(kind) => return Err(Unsupported::new(kind, ctx.line)),
            }
        }
        saw_carrying = true;

        match answer(ctx.r, ctx.t, goal.tr, &goal_ty) {
            Some(Answer::Impl(imp, imp_args)) => {
                let head_sc = ctx
                    .t
                    .impl_heads
                    .get(&imp)
                    .ok_or_else(|| Unsupported::new("missing_impl_head", ctx.line))?;
                let mut arg_ctx = QualCtx {
                    r: ctx.r,
                    t: ctx.t,
                    gen_map: ctx.gen_map,
                    must_finish: sink,
                    source: ctx.source,
                    span: ctx.span,
                    line: ctx.line,
                    decl_args: None,
                };
                let imp_qargs = qualify_args(
                    ArgsOf::ImplHead,
                    &imp_args,
                    &head_sc.kinds,
                    None,
                    &mut arg_ctx,
                    g,
                )?;
                let head_q = read_impl_head(ctx.r, ctx.t, imp, &imp_qargs, sink, ctx.line, g)?;
                if let Err(kind) = sub(
                    &head_q,
                    &goal.at,
                    Dir::Both,
                    &ctx.t.param_flow,
                    EdgeWhy::WrittenMark(ctx.span),
                    g,
                ) {
                    return Err(Unsupported::new(kind, ctx.line));
                }
                for (name, assoc_q) in &goal.assoc {
                    let (written_assoc, _) =
                        read_impl_assoc(ctx.r, ctx.t, imp, name, &imp_qargs, sink, ctx.line, g)?;
                    if let Err(kind) = sub(
                        &written_assoc,
                        assoc_q,
                        Dir::Both,
                        &ctx.t.param_flow,
                        EdgeWhy::WrittenMark(ctx.span),
                        g,
                    ) {
                        return Err(Unsupported::new(kind, ctx.line));
                    }
                }
                linked_impls.insert(imp);

                let sub_goals = scheme_goals(head_sc, &imp_args, &imp_qargs, &mut arg_ctx, g)?;
                work.extend(sub_goals);

                match state.display_may_run_marked(ctx.r, ctx.t, goal.tr, &goal_ty, imp, limit) {
                    Ok(true) => return Err(Unsupported::new("derived_fn_instance", ctx.line)),
                    Ok(false) => {}
                    Err(kind) => return Err(Unsupported::new(kind, ctx.line)),
                }
            }
            Some(Answer::Builtin(needs)) => {
                if !goal.assoc.is_empty() || !needs.is_empty() {
                    let Some((tmpl_ty, at_args)) = builtin_template(&goal_ty, &goal.at) else {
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
                    };
                    for (name, assoc_q) in &goal.assoc {
                        let Some(tmpl_assoc) = builtin_assoc(ctx.r, goal.tr, name, &tmpl_ty) else {
                            return Err(Unsupported::new("missing_builtin_assoc", ctx.line));
                        };
                        let q_assoc = qualify_ty(&tmpl_assoc, None, &mut tmpl_ctx, g)?;
                        if let Err(kind) = sub(
                            &q_assoc,
                            assoc_q,
                            Dir::Both,
                            &ctx.t.param_flow,
                            EdgeWhy::WrittenMark(ctx.span),
                            g,
                        ) {
                            return Err(Unsupported::new(kind, ctx.line));
                        }
                    }
                    if !needs.is_empty() {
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
                            work.push_back(Goal {
                                tr: need_tr,
                                ty: zonk_ty(ctx.t, &need_ty),
                                at: need_at,
                                assoc: Vec::new(),
                            });
                        }
                    }
                }
            }
            Some(Answer::Derived(..)) => {
                return Err(Unsupported::new("derived_fn_instance", ctx.line));
            }
            None => {
                return Err(Unsupported::new("bound_fn_type", ctx.line));
            }
        }
    }

    if let Some(key) = proof_key {
        let entry = state
            .met_proofs
            .entry(key)
            .or_insert_with(|| (HashSet::new(), false, ctx.source, ctx.span));
        entry.0.extend(linked_impls);
        entry.1 |= saw_carrying;
    }

    if report_carrying && saw_carrying {
        return Err(Unsupported::new("trait_fn_type", ctx.line));
    }

    Ok(())
}

/// Synthetic rigid variables for an impl head's own parameters when expanding
/// its scheme goals without concrete head arguments.
fn head_var_rigids(kinds: &[Kind]) -> Vec<Ty> {
    (0..kinds.len()).map(|i| Ty::Rigid(u32::MAX - i as u32)).collect()
}

/// Every goal of `imp`'s own scheme at `args`: its bounds and the owners of
/// its equations.
fn impl_scheme_type_goals(t: &Typed, imp: ImplId, args: &[Ty]) -> Vec<(TraitId, Ty)> {
    let Some(head_sc) = t.impl_heads.get(&imp) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (bt, bty) in &head_sc.bounds {
        out.push((*bt, zonk_ty(t, &zonk_ty(t, bty).instantiate(args))));
    }
    for pred in &head_sc.preds {
        match pred {
            Pred::Trait(bt, bty) => {
                out.push((*bt, zonk_ty(t, &zonk_ty(t, bty).instantiate(args))));
            }
            Pred::AssocEq(owner, subj, _, _) => {
                out.push((*owner, zonk_ty(t, &zonk_ty(t, subj).instantiate(args))));
            }
            Pred::OneShot(_)
            | Pred::ThreadSafe(_)
            | Pred::Pure(_)
            | Pred::Carries(..)
            | Pred::Send(_)
            | Pred::Data(_) => {}
        }
    }
    out
}

/// Select every impl of `tr` whose head is of data type `u`, queueing its own
/// scheme goals at the variables of its head. Returns `true` immediately if
/// any selected impl is marked.
fn enqueue_adt_impls(
    r: &Resolved,
    t: &Typed,
    marked: &HashSet<ImplId>,
    tr: TraitId,
    u: TypeId,
    proved: bool,
    work: &mut VecDeque<(TraitId, Ty, bool)>,
) -> bool {
    for imp in &r.impls {
        if imp.trait_id != Some(tr) {
            continue;
        }
        let Some(head_sc) = t.impl_heads.get(&imp.id) else {
            continue;
        };
        if !matches!(&head_sc.ty, Ty::Con(TyCon::Adt(v), _) if *v == u) {
            continue;
        }
        if marked.contains(&imp.id) {
            return true;
        }
        let rigids = head_var_rigids(&head_sc.kinds);
        for (bt, bty) in impl_scheme_type_goals(t, imp.id, &rigids) {
            work.push_back((bt, bty, proved));
        }
    }
    false
}

/// Select every impl of `tr`, queueing its own scheme goals at the variables
/// of its head. Returns `true` immediately if any selected impl is marked.
fn enqueue_trait_impls(
    r: &Resolved,
    t: &Typed,
    marked: &HashSet<ImplId>,
    tr: TraitId,
    proved: bool,
    work: &mut VecDeque<(TraitId, Ty, bool)>,
) -> bool {
    for imp in &r.impls {
        if imp.trait_id != Some(tr) {
            continue;
        }
        if marked.contains(&imp.id) {
            return true;
        }
        if let Some(head_sc) = t.impl_heads.get(&imp.id) {
            let rigids = head_var_rigids(&head_sc.kinds);
            for (bt, bty) in impl_scheme_type_goals(t, imp.id, &rigids) {
                work.push_back((bt, bty, proved));
            }
        }
    }
    false
}

/// Decide on types alone whether a goal `(tr, ty)` could reach a marked impl
/// (one whose written head carries a qualifier) without a goal that the pass
/// links with that head.
pub fn may_run_marked_impl_with_limit(
    r: &Resolved,
    t: &Typed,
    marked: &HashSet<ImplId>,
    tr: TraitId,
    ty: &Ty,
    limit: usize,
) -> Result<bool, &'static str> {
    if marked.is_empty() {
        return Ok(false);
    }
    search_marked_impls(r, t, marked, vec![(tr, zonk_ty(t, ty), true)], limit)
}

/// The two `Display`-specific unseen-impl checks asked at a carrying goal of
/// `Display` answered by `imp`:
/// - `Display` answered by `Display`: check `Show` at `ty`, unproved.
/// - `Display` answered by `Show` at a type with a variable: select every
///   `Display` impl of that data type, unproved.
fn display_may_run_marked_impl(
    r: &Resolved,
    t: &Typed,
    marked: &HashSet<ImplId>,
    tr: TraitId,
    ty: &Ty,
    imp: ImplId,
    limit: usize,
) -> Result<bool, &'static str> {
    let field_tr = shows_with(r, tr);
    if field_tr == tr || marked.is_empty() {
        return Ok(false);
    }
    let mut initial = Vec::new();
    if r.impls[imp.index()].trait_id == Some(tr) {
        initial.push((field_tr, ty.clone(), false));
    } else if ty_has_var(ty) {
        if let Ty::Con(TyCon::Adt(u), _) = ty {
            let mut work = VecDeque::new();
            if enqueue_adt_impls(r, t, marked, tr, *u, false, &mut work) {
                return Ok(true);
            }
            initial.extend(work);
        }
    }
    if initial.is_empty() {
        return Ok(false);
    }
    search_marked_impls(r, t, marked, initial, limit)
}

/// Core type-only reachability search for unseen marked impls.
///
/// Follows:
/// 1. The impl, built-in needs, or derived impls and needs of [`answer`],
///    along with each selected impl's bounds and equation owners.
/// 2. The trait's supertraits (`with_supers`) at the same type.
/// 3. Behind a derived answer at a type with a variable: every impl of that
///    data type (for `tr` and `shows_with(tr)` at the goal's own type; for
///    `shows_with(tr)` at each data type `reach_core` reaches with a variable
///    or in approximation mode).
/// 4. `Display` answered by an impl of `Show` at a type with a variable: every
///    impl of `Display` of that data type, unproved.
/// 5. `Display` answered by an impl of `Display`: `Show` at the same type,
///    unproved.
/// 6. A goal with no answer: ends if proved by a bound; if unproved, selects
///    every impl of a structural trait (and `shows_with`) unproved, or answers
///    `true` for a non-structural trait.
fn search_marked_impls(
    r: &Resolved,
    t: &Typed,
    marked: &HashSet<ImplId>,
    initial: Vec<(TraitId, Ty, bool)>,
    limit: usize,
) -> Result<bool, &'static str> {
    let mut work: VecDeque<(TraitId, Ty, bool)> = initial.into();
    let mut seen: HashSet<(TraitId, Ty, bool)> = HashSet::new();
    let mut steps = 0usize;

    while let Some((tr, ty, proved)) = work.pop_front() {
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
                work.push_back((s, ty.clone(), proved));
            }
        }
        let field_tr = shows_with(r, tr);
        match answer(r, t, tr, &ty) {
            Some(Answer::Impl(imp, args)) => {
                if marked.contains(&imp) {
                    return Ok(true);
                }
                for (bt, bty) in impl_scheme_type_goals(t, imp, &args) {
                    work.push_back((bt, bty, proved));
                }
                if field_tr != tr {
                    if r.impls[imp.index()].trait_id == Some(tr) {
                        work.push_back((field_tr, ty.clone(), false));
                    } else if ty_has_var(&ty) {
                        if let Ty::Con(TyCon::Adt(u), _) = &ty {
                            if enqueue_adt_impls(r, t, marked, tr, *u, false, &mut work) {
                                return Ok(true);
                            }
                        }
                    }
                }
            }
            Some(Answer::Builtin(subs)) => {
                for (st, sty) in subs {
                    work.push_back((st, zonk_ty(t, &sty), proved));
                }
            }
            Some(Answer::Derived(imps, subs)) => {
                for imp in imps {
                    if marked.contains(&imp) {
                        return Ok(true);
                    }
                }
                for (st, sty) in subs {
                    work.push_back((st, zonk_ty(t, &sty), proved));
                }
                if ty_has_var(&ty) {
                    if let Ty::Con(TyCon::Adt(u), _) = &ty {
                        if enqueue_adt_impls(r, t, marked, tr, *u, proved, &mut work) {
                            return Ok(true);
                        }
                        if field_tr != tr
                            && enqueue_adt_impls(r, t, marked, field_tr, *u, proved, &mut work)
                        {
                            return Ok(true);
                        }
                    }
                }
                let mut reached_var_adts: HashSet<TypeId> = HashSet::new();
                let unknown = t.reach_core(r, field_tr, &ty, true, &mut |x| {
                    if x != &ty && ty_has_var(x) {
                        if let Ty::Con(TyCon::Adt(u), _) = x {
                            reached_var_adts.insert(*u);
                        }
                    }
                });
                reached_var_adts.extend(unknown);
                for u in reached_var_adts {
                    if enqueue_adt_impls(r, t, marked, field_tr, u, proved, &mut work) {
                        return Ok(true);
                    }
                }
            }
            None => {
                if !proved {
                    if r.trait_(tr).structural {
                        if enqueue_trait_impls(r, t, marked, tr, false, &mut work) {
                            return Ok(true);
                        }
                        if field_tr != tr
                            && enqueue_trait_impls(r, t, marked, field_tr, false, &mut work)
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
        return sources.get(source).line_col(span.start).line;
    }
    if let Some(d) = sp.def {
        let di = r.def(d);
        return sources.get(di.source).line_col(di.span.start).line;
    }
    0
}

/// Check both proof nets against `Typed::proofs` once a clean walk completes:
/// - At each met use: every recorded `By::Impl` step at a type carrying a
///   qualifier must be among the impls linked for that use, else
///   `derived_fn_instance`. An unmarked impl reached unseen behind a dropped
///   plain goal (or through a derived part) carries no head marks and is
///   permitted.
/// - Over all program entries in `Typed::proofs`: every entry containing a
///   `By::Impl` step at a type carrying a qualifier must have been met by some
///   use, else `goal_not_met`.
pub fn check_proof_nets(
    r: &Resolved,
    t: &Typed,
    sources: &SourceMap,
    state: &GoalState,
) -> Vec<Unsupported> {
    let mut use_reports: Vec<(usize, u32)> = Vec::new();
    for (key, (linked, saw_carrying, source, span)) in &state.met_proofs {
        let Some(sp) = t.proofs.get(key) else { continue };
        let missed = sp.steps.iter().any(|st| match &st.by {
            By::Impl(imp, ty) => {
                if !ty_carries_fn(r, t, ty) || linked.contains(imp) {
                    return false;
                }
                if !state.marked_impls.contains(imp)
                    && (!*saw_carrying || st.reach == Reach::Parts)
                {
                    return false;
                }
                true
            }
            By::Given(..) | By::Index(..) => false,
        });
        if missed {
            let line = sources.get(*source).line_col(span.start).line;
            use_reports.push((line, key.0.0));
        }
    }
    use_reports.sort_unstable();
    let mut out: Vec<Unsupported> = use_reports
        .into_iter()
        .map(|(line, _)| Unsupported::new("derived_fn_instance", line))
        .collect();

    let mut unmet_lines: Vec<usize> = Vec::new();
    for (key, sp) in &t.proofs {
        if !proof_in_program(r, sp) || state.met_proofs.contains_key(key) {
            continue;
        }
        let has_carrying_impl = sp.steps.iter().any(|st| match &st.by {
            By::Impl(_, ty) => ty_carries_fn(r, t, ty),
            By::Given(..) | By::Index(..) => false,
        });
        if has_carrying_impl {
            unmet_lines.push(proof_line(r, sources, sp));
        }
    }
    unmet_lines.sort_unstable();
    out.extend(unmet_lines.into_iter().map(|line| Unsupported::new("goal_not_met", line)));
    out
}
