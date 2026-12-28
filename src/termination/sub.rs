//! The single directed subtyping ("fits") relation for qualified types:
//! `sub(actual, expected, dir, ...)` records flow between `actual` and
//! `expected` in one walk carrying `dir` (`Forward`, `Back`, or `Both`).

use std::collections::HashMap;
use std::rc::Rc;

use crate::ids::EffectId;
use crate::infer::ParamFlow;
use crate::types::{CoercionTarget, RowCoercion, Ty};

use super::graph::{EdgeWhy, Graph, QId};
use super::qty::{con_param_dir, Dir, ELabel, ERow, QArg, QArgs, QRow, QTy};

/// Add qualifier flow edge(s) between `a` and `b` according to `dir`.
pub fn sub_q(a: QId, b: QId, dir: Dir, why: EdgeWhy, g: &mut Graph) {
    match dir {
        Dir::Forward => {
            g.edge(a, b, why);
        }
        Dir::Back => {
            g.edge(b, a, why);
        }
        Dir::Both => {
            g.edge(a, b, why);
            g.edge(b, a, why);
        }
    }
}

/// Record directed flow between `actual` and `expected` in direction `dir`:
/// - `Fn`: parameters flip `dir`, result and own qualifier keep `dir`, and
///   effect rows match labels by identity (`sub_effect_row`).
/// - `Tuple` and `Array`: keep `dir` element by element.
/// - `Con`: each argument in the direction its parameter is used.
/// - `Record` and a record-row argument: label by label; the field sets and
///   the tails must be equal.
/// - `Plain` fits anything only under `Forward` on the actual side and `Back`
///   on the expected side; under `Both`, `Plain` against a non-plain type is
///   `sub_shape_mismatch`.
/// - Any mismatched shape/arity returns an explicit unsupported kind instead
///   of silently dropping flow.
pub fn sub(
    actual: &QTy,
    expected: &QTy,
    dir: Dir,
    param_flow: &[Vec<ParamFlow>],
    why: EdgeWhy,
    g: &mut Graph,
) -> Result<(), &'static str> {
    match (actual, expected) {
        (QTy::Plain, QTy::Plain) => Ok(()),
        (QTy::Plain, _) => match dir {
            Dir::Forward => Ok(()),
            Dir::Back => Err("sub_into_plain"),
            Dir::Both => Err("sub_shape_mismatch"),
        },
        (_, QTy::Plain) => match dir {
            Dir::Forward => Err("sub_into_plain"),
            Dir::Back => Ok(()),
            Dir::Both => Err("sub_shape_mismatch"),
        },
        (QTy::Param(a), QTy::Param(b)) if a == b => Ok(()),
        (
            QTy::Fn { params: p1, ret: r1, own: q1, row: row1 },
            QTy::Fn { params: p2, ret: r2, own: q2, row: row2 },
        ) if p1.len() == p2.len() => {
            let pdir = dir.flip();
            for (a, b) in p1.iter().zip(p2.iter()) {
                sub(a, b, pdir, param_flow, why, g)?;
            }
            sub(r1, r2, dir, param_flow, why, g)?;
            sub_effect_row(row1, row2, dir, param_flow, why, g)?;
            sub_q(*q1, *q2, dir, why, g);
            Ok(())
        }
        (QTy::Tuple(a), QTy::Tuple(b)) if a.len() == b.len() => {
            for (x, y) in a.iter().zip(b.iter()) {
                sub(x, y, dir, param_flow, why, g)?;
            }
            Ok(())
        }
        (QTy::Array(a), QTy::Array(b)) => sub(a, b, dir, param_flow, why, g),
        (
            QTy::Con { con: c1, args: a1 },
            QTy::Con { con: c2, args: a2 },
        ) if c1 == c2 && a1.nodes.len() == a2.nodes.len() => {
            for (i, (x, y)) in a1.nodes.iter().zip(a2.nodes.iter()).enumerate() {
                let arg_dir = dir.combine(con_param_dir(*c1, i, param_flow));
                sub_qarg(x, y, arg_dir, param_flow, why, g)?;
            }
            Ok(())
        }
        (QTy::Record(rx), QTy::Record(ry)) => sub_row(rx, ry, dir, param_flow, why, g),
        _ => Err("sub_shape_mismatch"),
    }
}

/// Record directed flow between two qualified type/row arguments.
fn sub_qarg(
    x: &QArg,
    y: &QArg,
    dir: Dir,
    param_flow: &[Vec<ParamFlow>],
    why: EdgeWhy,
    g: &mut Graph,
) -> Result<(), &'static str> {
    match (x, y) {
        (QArg::Ty(tx), QArg::Ty(ty)) => sub(tx, ty, dir, param_flow, why, g),
        (QArg::EffectRow(qx, rx), QArg::EffectRow(qy, ry)) => {
            sub_q(*qx, *qy, dir, why, g);
            sub_effect_row(rx, ry, dir, param_flow, why, g)
        }
        (QArg::RecordRow(rx), QArg::RecordRow(ry)) => sub_row(rx, ry, dir, param_flow, why, g),
        _ => Err("sub_shape_mismatch"),
    }
}

/// Link two effect label argument lists pairwise in both directions.
pub fn sub_label_args(
    a: &QArgs,
    b: &QArgs,
    param_flow: &[Vec<ParamFlow>],
    why: EdgeWhy,
    g: &mut Graph,
) -> Result<(), &'static str> {
    if a.nodes.len() != b.nodes.len() {
        return Err("sub_shape_mismatch");
    }
    for (x, y) in a.nodes.iter().zip(b.nodes.iter()) {
        sub_qarg(x, y, Dir::Both, param_flow, why, g)?;
    }
    Ok(())
}

/// Labels of an [`ERow`] indexed by `(effect, argument identities)`, keeping
/// occurrences of each identity in innermost-first row order.
#[derive(Default)]
pub struct RowIndex {
    by_key: HashMap<(EffectId, Rc<[Ty]>), Vec<usize>>,
}

impl RowIndex {
    pub fn of(row: &ERow) -> Self {
        let mut by_key: HashMap<(EffectId, Rc<[Ty]>), Vec<usize>> = HashMap::new();
        for (i, label) in row.labels.iter().enumerate() {
            by_key
                .entry((label.effect, Rc::clone(&label.args.tys)))
                .or_default()
                .push(i);
        }
        Self { by_key }
    }

    /// The `nth` (0-based, innermost-first) label of `(effect, tys)` in `row`.
    pub fn get<'a>(
        &self,
        row: &'a ERow,
        effect: EffectId,
        tys: &Rc<[Ty]>,
        nth: usize,
    ) -> Option<&'a ELabel> {
        let &idx = self.by_key.get(&(effect, Rc::clone(tys)))?.get(nth)?;
        row.labels.get(idx)
    }
}

/// Whether `ty` contains an unsettled unification variable (`Ty::Var`).
pub fn ty_has_unsettled_var(ty: &Ty) -> bool {
    let mut found = false;
    ty.walk(&mut |x| {
        if matches!(x, Ty::Var(_)) {
            found = true;
        }
    });
    found
}

/// Choose `effect_label_ambiguous` instead of `fallback` whenever `tys`, any
/// type in `extra`, or any label of `effect` in `other` still contains an
/// unsettled variable (`Ty::Var`).
pub fn label_mismatch_kind(
    effect: EffectId,
    tys: &[Ty],
    extra: &[Ty],
    other: &ERow,
    fallback: &'static str,
) -> &'static str {
    let has_var = tys.iter().chain(extra).any(ty_has_unsettled_var)
        || other
            .labels
            .iter()
            .any(|l| l.effect == effect && l.args.tys.iter().any(ty_has_unsettled_var));
    if has_var {
        "effect_label_ambiguous"
    } else {
        fallback
    }
}

/// Link the labels of two effect rows: the n-th label of one identity
/// `(effect, tys)` with the n-th of that identity, linked in both directions.
///
/// Under `Forward`, every label of `actual` must have a partner in `expected`;
/// under `Back`, every label of `expected` must have a partner in `actual`;
/// under `Both`, every label on either side must have a partner. Row variables
/// are not compared.
pub fn sub_effect_row(
    actual: &ERow,
    expected: &ERow,
    dir: Dir,
    param_flow: &[Vec<ParamFlow>],
    why: EdgeWhy,
    g: &mut Graph,
) -> Result<(), &'static str> {
    if (actual.labels.is_empty() && expected.labels.is_empty())
        || (actual.labels.is_empty() && dir == Dir::Forward)
        || (expected.labels.is_empty() && dir == Dir::Back)
    {
        return Ok(());
    }
    let expected_idx = RowIndex::of(expected);
    let mut seen: HashMap<(EffectId, Rc<[Ty]>), usize> = HashMap::new();
    for a in &actual.labels {
        let nth = {
            let count = seen.entry((a.effect, Rc::clone(&a.args.tys))).or_default();
            let n = *count;
            *count += 1;
            n
        };
        match expected_idx.get(expected, a.effect, &a.args.tys, nth) {
            Some(b) => sub_label_args(&a.args, &b.args, param_flow, why, g)?,
            None if dir == Dir::Back => {}
            None => {
                return Err(label_mismatch_kind(
                    a.effect,
                    &a.args.tys,
                    &[],
                    expected,
                    "effect_label_mismatch",
                ));
            }
        }
    }
    if dir != Dir::Forward {
        let actual_idx = RowIndex::of(actual);
        let mut seen_exp: HashMap<(EffectId, Rc<[Ty]>), usize> = HashMap::new();
        for b in &expected.labels {
            let nth = {
                let count = seen_exp.entry((b.effect, Rc::clone(&b.args.tys))).or_default();
                let n = *count;
                *count += 1;
                n
            };
            if actual_idx.get(actual, b.effect, &b.args.tys, nth).is_none() {
                return Err(label_mismatch_kind(
                    b.effect,
                    &b.args.tys,
                    &[],
                    actual,
                    "effect_label_mismatch",
                ));
            }
        }
    }
    Ok(())
}

/// Pre-indexed view of one [`RowCoercion`] entry, keyed by recorded argument
/// identities, skipping instanced labels of named handlers.
struct CoercionIndex {
    /// For each slot `j` in `c.amb`: `Some((recorded_tys, nth_of_that_identity))`
    /// for unnamed labels, `None` for instanced labels.
    amb_slots: Vec<Option<(Vec<Ty>, usize)>>,
    /// Count `q` of unnamed labels of each identity in `c.amb`.
    amb_counts: HashMap<Vec<Ty>, usize>,
    /// For each identity, targets of unnamed callee labels of that identity in
    /// innermost-first order.
    callee_targets: HashMap<Vec<Ty>, Vec<CoercionTarget>>,
}

impl CoercionIndex {
    fn of(c: &RowCoercion, record_ty: &impl Fn(&Ty) -> Ty) -> Self {
        let mut amb_counts: HashMap<Vec<Ty>, usize> = HashMap::new();
        let mut amb_slots = Vec::with_capacity(c.amb.len());
        for el in &c.amb {
            if el.instance.is_some() {
                amb_slots.push(None);
                continue;
            }
            let tys: Vec<Ty> = el.args.iter().map(record_ty).collect();
            let count = amb_counts.entry(tys.clone()).or_default();
            let pos = *count;
            *count += 1;
            amb_slots.push(Some((tys, pos)));
        }
        let mut callee_targets: HashMap<Vec<Ty>, Vec<CoercionTarget>> = HashMap::new();
        for (el, target) in &c.callee {
            if el.instance.is_some() {
                continue;
            }
            let tys: Vec<Ty> = el.args.iter().map(record_ty).collect();
            callee_targets.entry(tys).or_default().push(target.clone());
        }
        Self { amb_slots, amb_counts, callee_targets }
    }
}

/// Link each label of `callee_row` with the ambient label it lands on at a
/// call, using `coercions` where an entry exists for an effect and order within
/// one identity otherwise.
///
/// For each label `L` of `callee_row`, let `m` be its 0-based index among
/// labels of the same `(effect, tys)` in `callee_row`:
/// - No entry for `L.effect` in `coercions`: lands on ambient number `m`.
/// - Entry `c` has more than `m` unnamed entries of this identity in `c.callee`
///   and the `m`-th targets `Amb(j)`: `c.amb[j]` must be unnamed with `L`'s
///   identity, and `L` lands on the number `c.amb[j]` has among unnamed labels
///   of that identity in `c.amb`.
/// - The `m`-th targets `Converted(_)`: no link (`ToError` converts the value).
/// - Entry `c` has `p <= m` unnamed entries of this identity in `c.callee`:
///   lands on ambient number `q + m - p`, where `q` counts unnamed labels of
///   that identity in `c.amb`.
#[allow(clippy::too_many_arguments)]
pub fn link_effect_row(
    callee_row: &ERow,
    ambient_row: &ERow,
    ambient_index: &RowIndex,
    coercions: &[RowCoercion],
    record_ty: &impl Fn(&Ty) -> Ty,
    param_flow: &[Vec<ParamFlow>],
    why: EdgeWhy,
    g: &mut Graph,
) -> Result<(), &'static str> {
    if callee_row.labels.is_empty() {
        return Ok(());
    }
    let mut coercion_by_effect: HashMap<EffectId, CoercionIndex> = HashMap::new();
    for c in coercions {
        let eff = c
            .amb
            .first()
            .map(|l| l.effect)
            .or_else(|| c.callee.first().map(|(l, _)| l.effect));
        let Some(eff) = eff else { continue };
        if callee_row.labels.iter().any(|l| l.effect == eff) {
            coercion_by_effect.entry(eff).or_insert_with(|| CoercionIndex::of(c, record_ty));
        }
    }

    let mut seen: HashMap<(EffectId, Rc<[Ty]>), usize> = HashMap::new();
    for label in &callee_row.labels {
        let m = {
            let count = seen.entry((label.effect, Rc::clone(&label.args.tys))).or_default();
            let n = *count;
            *count += 1;
            n
        };
        let target_nth = match coercion_by_effect.get(&label.effect) {
            None => m,
            Some(ci) => {
                let targets = ci
                    .callee_targets
                    .get(label.args.tys.as_ref())
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let p = targets.len();
                if m < p {
                    match &targets[m] {
                        CoercionTarget::Converted(_) => continue,
                        CoercionTarget::Amb(j) => match ci.amb_slots.get(*j).and_then(Option::as_ref) {
                            Some((amb_tys, pos)) if amb_tys.as_slice() == label.args.tys.as_ref() => *pos,
                            Some((amb_tys, _)) => {
                                return Err(label_mismatch_kind(
                                    label.effect,
                                    &label.args.tys,
                                    amb_tys,
                                    ambient_row,
                                    "effect_label_mismatch",
                                ));
                            }
                            None => {
                                return Err(label_mismatch_kind(
                                    label.effect,
                                    &label.args.tys,
                                    &[],
                                    ambient_row,
                                    "effect_label_mismatch",
                                ));
                            }
                        },
                    }
                } else {
                    let q = ci.amb_counts.get(label.args.tys.as_ref()).copied().unwrap_or(0);
                    q + m - p
                }
            }
        };
        match ambient_index.get(ambient_row, label.effect, &label.args.tys, target_nth) {
            Some(amb_label) => sub_label_args(&label.args, &amb_label.args, param_flow, why, g)?,
            None => {
                return Err(label_mismatch_kind(
                    label.effect,
                    &label.args.tys,
                    &[],
                    ambient_row,
                    "effect_label_unmatched",
                ));
            }
        }
    }
    Ok(())
}

/// Record directed flow between two qualified record rows label by label;
/// field sets and tails must match.
fn sub_row(
    actual: &QRow,
    expected: &QRow,
    dir: Dir,
    param_flow: &[Vec<ParamFlow>],
    why: EdgeWhy,
    g: &mut Graph,
) -> Result<(), &'static str> {
    if actual.tail != expected.tail || actual.fields.len() != expected.fields.len() {
        return Err("sub_shape_mismatch");
    }
    for ((ka, va), (kb, vb)) in actual.fields.iter().zip(expected.fields.iter()) {
        if ka != kb {
            return Err("sub_shape_mismatch");
        }
        sub(va, vb, dir, param_flow, why, g)?;
    }
    Ok(())
}
