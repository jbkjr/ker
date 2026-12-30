//! The single directed subtyping ("fits") relation for qualified types:
//! `sub(actual, expected, dir, ...)` records flow between `actual` and
//! `expected` in one walk carrying `dir` (`Forward`, `Back`, or `Both`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::ids::EffectId;
use crate::infer::ParamFlow;
use crate::types::{CoercionTarget, EffectLabel, RowCoercion, Ty};

use super::graph::{EdgeWhy, Graph, QId};
use super::qty::{con_param_dir, Dir, ELabel, ERow, QArg, QArgs, QRow, QTy};

/// Add qualifier flow edge(s) between `a` and `b` according to `dir`.
pub fn sub_q(a: QId, b: QId, dir: Dir, why: EdgeWhy, g: &mut Graph) -> Result<(), &'static str> {
    match dir {
        Dir::Forward => { g.edge(a, b, why); }
        Dir::Back => { g.edge(b, a, why); }
        Dir::Both => {
            g.edge(a, b, why);
            if !g.over_limit() { g.edge(b, a, why); }
        }
    }
    if g.over_limit() { Err("too_large") } else { Ok(()) }
}

/// Record directed flow between `actual` and `expected` in direction `dir`:
/// - `Fn`: parameters flip `dir`, result and own qualifier keep `dir`, and
///   effect rows match labels by identity (`sub_effect_row`).
/// - `Tuple` and `Array`: keep `dir` element by element.
/// - `Con`: each argument in the direction its parameter is used.
/// - `Record` and a record-row argument: label by label; the field sets and
///   the tails must be equal.
/// - `Plain` carries no qualifier slots and no shape: two `Plain` values always
///   fit; against a non-plain type, `Plain` fits only under `Forward` on the
///   actual side and `Back` on the expected side, reporting `sub_into_plain` in
///   the opposite direction and `sub_shape_mismatch` under `Both`.
/// - Any mismatched shape/arity between two non-plain nodes returns an explicit
///   unsupported kind instead of silently dropping flow.
pub fn sub(
    actual: &QTy,
    expected: &QTy,
    dir: Dir,
    param_flow: &[Vec<ParamFlow>],
    why: EdgeWhy,
    g: &mut Graph,
) -> Result<(), &'static str> {
    if g.over_limit() { return Err("too_large"); }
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
        (QTy::Param(a), QTy::Param(b)) if a.index() == b.index() => Ok(()),
        (QTy::Fn(f1), QTy::Fn(f2)) if f1.params().len() == f2.params().len() => {
            let pdir = dir.flip();
            for (a, b) in f1.params().iter().zip(f2.params().iter()) {
                sub(a, b, pdir, param_flow, why, g)?;
            }
            sub(f1.ret(), f2.ret(), dir, param_flow, why, g)?;
            sub_effect_row(f1.row(), f2.row(), dir, param_flow, why, g)?;
            sub_q(f1.own(), f2.own(), dir, why, g)
        }
        (QTy::Tuple(a), QTy::Tuple(b)) if a.items().len() == b.items().len() => {
            for (x, y) in a.items().iter().zip(b.items().iter()) {
                sub(x, y, dir, param_flow, why, g)?;
            }
            Ok(())
        }
        (QTy::Array(a), QTy::Array(b)) => sub(a.elem(), b.elem(), dir, param_flow, why, g),
        (QTy::Con(c1), QTy::Con(c2))
            if c1.con() == c2.con() && c1.args().nodes.len() == c2.args().nodes.len() =>
        {
            for (i, (x, y)) in c1.args().nodes.iter().zip(c2.args().nodes.iter()).enumerate() {
                let arg_dir = dir.combine(con_param_dir(c1.con(), i, param_flow));
                sub_qarg(x, y, arg_dir, param_flow, why, g)?;
            }
            Ok(())
        }
        (QTy::Record(rx), QTy::Record(ry)) => sub_row(rx.row(), ry.row(), dir, param_flow, why, g),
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
            sub_q(*qx, *qy, dir, why, g)?;
            sub_effect_row(rx, ry, dir, param_flow, why, g)
        }
        (QArg::RecordRow(rx), QArg::RecordRow(ry)) => sub_row(rx, ry, dir, param_flow, why, g),
        _ => Err("sub_shape_mismatch"),
    }
}

/// Link two effect label argument lists pairwise in both directions.
fn sub_label_args(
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

/// What two labels share when they are the same label: the effect and the
/// identities of the arguments. For the label of a named handler the instance
/// comes last among them, so it never equals a label without one.
type LabelIdentity = (EffectId, Rc<[Ty]>);

/// Which label of a row a label is: its identity, and its number among the
/// row's labels of that identity, counted from 0 at the innermost.
///
/// This is the one rule for labels that meet, whether a function value is
/// fitted into another or a call lands on the row around it: a label meets the
/// label with its key, and never one that merely has the same place in a row.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct LabelKey {
    identity: LabelIdentity,
    nth: usize,
}

/// The labels of a row by [`LabelKey`].
struct NumberedLabels {
    /// The key of each label, in the order of the row.
    keys: Vec<LabelKey>,
    /// How many labels of the row have each identity.
    counts: HashMap<LabelIdentity, usize>,
}

impl NumberedLabels {
    /// Number `labels`, given innermost first.
    fn of(labels: impl Iterator<Item = LabelIdentity>) -> Self {
        let mut counts: HashMap<LabelIdentity, usize> = HashMap::new();
        let keys = labels
            .map(|identity| {
                let count = counts.entry(identity.clone()).or_default();
                let nth = *count;
                *count += 1;
                LabelKey { identity, nth }
            })
            .collect();
        Self { keys, counts }
    }

    fn of_row(row: &ERow) -> Self {
        Self::of(row.iter_labels().map(|l| (l.effect, Rc::clone(&l.args.tys))))
    }

    fn count(&self, identity: &LabelIdentity) -> usize {
        self.counts.get(identity).copied().unwrap_or(0)
    }

    /// The place in the row of the label with each key.
    fn places(self) -> HashMap<LabelKey, usize> {
        self.keys.into_iter().enumerate().map(|(i, key)| (key, i)).collect()
    }
}

/// The effect row that calls land on: that of the function or the handled body
/// around them. Pushing and popping a handled effect label updates the row and
/// any built lookup stacks in O(1) without copying outer labels.
#[derive(Default)]
pub struct AmbientRow {
    row: Rc<ERow>,
    /// Lazily built stack per `LabelIdentity` (outermost first, innermost at top).
    stacks: RefCell<Option<HashMap<LabelIdentity, Vec<ELabel>>>>,
}

impl AmbientRow {
    /// `row` as the ambient row, not indexed yet.
    pub fn of(row: Rc<ERow>) -> Self {
        Self { row, stacks: RefCell::new(None) }
    }

    pub fn row(&self) -> &Rc<ERow> {
        &self.row
    }

    /// Push one handled effect label onto the front of this ambient row in O(1).
    /// Returns the previous row and identity key needed by [`Self::pop_label`].
    pub fn push_label(&mut self, label: ELabel, watermark: u32) -> (Rc<ERow>, LabelIdentity) {
        let prev = Rc::clone(&self.row);
        let id: LabelIdentity = (label.effect, Rc::clone(&label.args.tys));
        self.row = ERow::prepend(label.clone(), Rc::clone(&self.row), watermark);
        if let Some(map) = self.stacks.get_mut() {
            map.entry(id.clone()).or_default().push(label);
        }
        (prev, id)
    }

    /// Pop the label pushed by the matching [`Self::push_label`] in O(1).
    pub fn pop_label(&mut self, prev: Rc<ERow>, id: &LabelIdentity) {
        self.row = prev;
        if let Some(map) = self.stacks.get_mut() {
            if let Some(stack) = map.get_mut(id) {
                stack.pop();
                if stack.is_empty() {
                    map.remove(id);
                }
            }
        }
    }

    fn get(&self, key: &LabelKey) -> Option<ELabel> {
        let mut guard = self.stacks.borrow_mut();
        let map = guard.get_or_insert_with(|| {
            let all: Vec<&ELabel> = self.row.iter_labels().collect();
            let mut m: HashMap<LabelIdentity, Vec<ELabel>> = HashMap::new();
            for l in all.into_iter().rev() {
                m.entry((l.effect, Rc::clone(&l.args.tys))).or_default().push(l.clone());
            }
            m
        });
        let stack = map.get(&key.identity)?;
        let idx = stack.len().checked_sub(1 + key.nth)?;
        Some(stack[idx].clone())
    }
}

/// Whether `ty` contains an unsettled unification variable (`Ty::Var`).
fn ty_has_unsettled_var(ty: &Ty) -> bool {
    let mut found = false;
    ty.walk(&mut |x| {
        if matches!(x, Ty::Var(_)) {
            found = true;
        }
    });
    found
}

/// The kind to report for `label`, which has no partner in `other`: `fallback`,
/// or `effect_label_ambiguous` if an argument of `label`, a type in `extra`, or
/// an argument of a label of the same effect in `other` contains an unsettled
/// variable (`Ty::Var`).
fn label_mismatch_kind(
    label: &ELabel,
    extra: &[Ty],
    other: &ERow,
    fallback: &'static str,
) -> &'static str {
    let has_var = label.args.tys.iter().chain(extra).any(ty_has_unsettled_var)
        || other
            .iter_labels()
            .any(|l| l.effect == label.effect && l.args.tys.iter().any(ty_has_unsettled_var));
    if has_var {
        "effect_label_ambiguous"
    } else {
        fallback
    }
}

/// Link the labels of two effect rows: each with the label of the same
/// [`LabelKey`], in both directions.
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
    if g.over_limit() { return Err("too_large"); }
    let exp_labels: Vec<&ELabel> = expected.iter_labels().collect();
    let places = NumberedLabels::of_row(expected).places();
    let mut met = vec![false; exp_labels.len()];
    for (a, key) in actual.iter_labels().zip(&NumberedLabels::of_row(actual).keys) {
        match places.get(key) {
            Some(&i) => {
                met[i] = true;
                sub_label_args(&a.args, &exp_labels[i].args, param_flow, why, g)?;
            }
            None if dir == Dir::Back => {}
            None => return Err(label_mismatch_kind(a, &[], expected, "effect_label_mismatch")),
        }
    }
    if dir == Dir::Forward {
        return Ok(());
    }
    match exp_labels.into_iter().zip(met).find(|&(_, met)| !met) {
        Some((b, _)) => Err(label_mismatch_kind(b, &[], actual, "effect_label_mismatch")),
        None => Ok(()),
    }
}

/// What inference recorded about the labels of one effect at a call, by the
/// keys of the labels as they stood in the recorded entry.
struct CallTable<'c> {
    ambient: NumberedLabels,
    callee: NumberedLabels,
    targets: HashMap<LabelKey, (&'c EffectLabel, &'c CoercionTarget)>,
}

impl<'c> CallTable<'c> {
    fn of(entry: &'c RowCoercion, record_ty: &impl Fn(&Ty) -> Ty) -> Self {
        let identity = |l: &EffectLabel| -> LabelIdentity {
            (l.effect, l.args.iter().chain(&l.instance).map(record_ty).collect())
        };
        let callee = NumberedLabels::of(entry.callee.iter().map(|(l, _)| identity(l)));
        let landings = entry.callee.iter().map(|(l, target)| (l, target));
        let targets = callee.keys.iter().cloned().zip(landings).collect();
        Self { ambient: NumberedLabels::of(entry.amb.iter().map(identity)), callee, targets }
    }
}

/// Link each label of `callee_row` with the label of the ambient row it lands
/// on at a call, in both directions, and return `(thrown_ty, thrown_qty)` for
/// every label whose target is `Converted(_)`.
///
/// Take a label of the callee with number `m` in its identity. Where it lands is
/// a [`LabelKey`] again, always of the same identity:
/// - `coercions` has no entry for its effect: number `m`.
/// - The entry has a target for it, `Amb(j)`: the number that label `j` has among
///   the entry's ambient labels.
/// - The target is `Converted(_)`, which there is only where a function declares
///   `Throw[Error]`: not linked into the ambient row directly. Instead, its
///   recorded error type and qualified value are returned so the caller
///   (`link_row`) invokes `ToError.to_error` on them.
/// - The entry has no target for it, because it lists only `p <= m` callee labels
///   of this identity: number `q + m - p`, where `q` counts the entry's ambient
///   labels of it.
///
/// `coercions` lists the labels in the order the rows had when the call was
/// recorded, which can differ from the order of the two rows given here. Keys are
/// the same in both.
///
/// It has at most one entry for an effect, and none where every label of the
/// effect lands on the one with its own number, which is why number `m` is right
/// without an entry. Of two entries for one effect neither can be trusted to say
/// where a label lands: `duplicate_row_coercion`.
pub fn link_effect_row(
    callee_row: &ERow,
    ambient: &AmbientRow,
    coercions: &[RowCoercion],
    record_ty: &impl Fn(&Ty) -> Ty,
    param_flow: &[Vec<ParamFlow>],
    why: EdgeWhy,
    g: &mut Graph,
) -> Result<Vec<(Ty, QTy)>, &'static str> {
    if g.over_limit() { return Err("too_large"); }
    if callee_row.is_empty() {
        return Ok(Vec::new());
    }
    let mut tables: HashMap<EffectId, CallTable<'_>> = HashMap::new();
    for entry in coercions {
        if callee_row.iter_labels().any(|l| l.effect == entry.effect)
            && tables.insert(entry.effect, CallTable::of(entry, record_ty)).is_some()
        {
            return Err("duplicate_row_coercion");
        }
    }
    let mut converted = Vec::new();
    for (label, key) in callee_row.iter_labels().zip(NumberedLabels::of_row(callee_row).keys) {
        let lands_on = match tables.get(&label.effect) {
            None => key,
            Some(table) => match table.targets.get(&key) {
                Some((callee_label, CoercionTarget::Converted(_))) => {
                    match (callee_label.args.as_slice(), &*label.args.nodes) {
                        ([thrown_ty], [QArg::Ty(thrown_qty)]) => {
                            converted.push((thrown_ty.clone(), thrown_qty.clone()));
                            continue;
                        }
                        _ => return Err("malformed_effect_label"),
                    }
                }
                Some((_, CoercionTarget::Amb(j))) => match table.ambient.keys.get(*j) {
                    Some(target) if target.identity == key.identity => target.clone(),
                    target => {
                        let tys = target.map_or(&[][..], |t| &t.identity.1);
                        return Err(label_mismatch_kind(
                            label,
                            tys,
                            ambient.row(),
                            "effect_label_mismatch",
                        ));
                    }
                },
                None => {
                    let (q, p) =
                        (table.ambient.count(&key.identity), table.callee.count(&key.identity));
                    LabelKey { nth: q + key.nth - p, ..key }
                }
            },
        };
        match ambient.get(&lands_on) {
            Some(amb_label) => sub_label_args(&label.args, &amb_label.args, param_flow, why, g)?,
            None => {
                let row = ambient.row();
                return Err(label_mismatch_kind(label, &[], row, "effect_label_unmatched"));
            }
        }
    }
    Ok(converted)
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
