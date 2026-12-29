//! Trait goals of a use and of an impl's head: building goals from a scheme's
//! bounds and equations, checking schemes that name function types directly,
//! and meeting goals.

use std::rc::Rc;

use crate::ids::TraitId;
use crate::infer::{with_supers, Typed};
use crate::resolve::Resolved;
use crate::types::{Kind, Pred, Scheme, Ty, TyCon};

use super::graph::{Graph, QId};
use super::qty::{qualify_ty, zonk_ty, QArg, QArgs, QTy, QualCtx, UseArgs};
use super::Unsupported;

/// A trait that must hold of a type at a use. `at` is the type as it stands
/// there; `assoc` gives, for each associated type of `tr` that the scheme
/// names, the type it has there. Both are nodes of the use itself.
pub struct Goal {
    pub tr: TraitId,
    pub ty: Ty,
    pub at: QTy,
    pub assoc: Vec<(String, QTy)>,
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
/// that goal (and its supertraits) if no bound gave it.
pub fn scheme_goals(
    sc: &Scheme,
    args_ty: &[Ty],
    decl_args: &QArgs,
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<Vec<Goal>, Unsupported> {
    if names_fn_in_bounds(ctx.r, ctx.t, sc) {
        return Err(Unsupported::new("trait_fn_type", ctx.line));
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
                    let assoc = if s == *owner { vec![(name.clone(), val_q.clone())] } else { Vec::new() };
                    keys.push((s, subj_z.clone()));
                    goals.push(Goal { tr: s, ty: ty.clone(), at: at.clone(), assoc });
                }
            }
        }
    }

    Ok(goals)
}

/// Meet the trait goals of a use, reporting `trait_fn_type` for any goal whose
/// type or associated type carries a qualifier.
pub fn meet_goals(goals: Vec<Goal>, _sink: QId, line: usize) -> Result<(), Unsupported> {
    for goal in goals {
        if goal.at.contains_fn() || goal.assoc.iter().any(|(_, q)| q.contains_fn()) {
            return Err(Unsupported::new("trait_fn_type", line));
        }
    }
    Ok(())
}
