//! Qualified types (`QTy`) mirroring final `Ty` shapes with one qualifier
//! node per function type occurrence, built from `Ty` and the written marks
//! recorded during inference (`Typed.written_*`).

use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use crate::ast::{RowExpr, TypeExpr};
use crate::ids::{CtorId, EffectId, OpId};
use crate::infer::{ParamFlow, Typed, WrittenArg, WrittenRow, WrittenTy};
use crate::resolve::Resolved;
use crate::span::{SourceId, Span};
use crate::types::{field_label, label_base, Kind, Ty, TyCon, DIVERGE, FIELD_PREFIX, FOREIGN_UNSYNC};

use super::graph::{EdgeWhy, Graph, QId, SeedInfo, SeedKind};
use super::Unsupported;

/// Resolve a recorded type through `Typed.subst` without mutating `Typed`.
pub fn zonk_ty(t: &Typed, ty: &Ty) -> Ty {
    t.subst.zonk(ty)
}

/// `ty` with the variables at its top followed through `Typed.subst`. Nothing
/// is copied, and what stands under the top is as recorded.
pub fn head_ty<'t>(t: &'t Typed, mut ty: &'t Ty) -> &'t Ty {
    while let Ty::Var(v) = ty {
        match t.subst.binding(*v) {
            Some(bound) => ty = bound,
            None => break,
        }
    }
    ty
}

/// Resolve a slice of recorded types through `Typed.subst`.
pub fn zonk_tys(t: &Typed, tys: &[Ty]) -> Vec<Ty> {
    tys.iter().map(|ty| zonk_ty(t, ty)).collect()
}

/// What tells two labels of one effect apart: a type without its effects,
/// with record fields in label order and `()` as `Unit`.
pub fn identity(ty: &Ty) -> Ty {
    match ty {
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => ty.clone(),
        Ty::Tuple(ts) if ts.is_empty() => Ty::unit(),
        Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(identity).collect()),
        Ty::Con(c, a) => Ty::Con(*c, a.iter().map(identity).collect()),
        Ty::Fn(p, r, _) => Ty::Fn(
            p.iter().map(identity).collect(),
            Box::new(identity(r)),
            Box::new(Ty::RowEmpty),
        ),
        Ty::Record(row) => Ty::Record(Box::new(identity(row))),
        Ty::RowExt(..) => {
            // Of an effect row only the variable stays, of a record row the fields.
            let (mut labels, tail) = ty.row_parts();
            labels.retain(|(l, _)| l.starts_with(FIELD_PREFIX));
            labels.sort_by(|a, b| a.0.cmp(&b.0));
            Ty::row(
                labels
                    .into_iter()
                    .map(|(l, a)| (l, a.iter().map(identity).collect()))
                    .collect(),
                tail,
            )
        }
    }
}

/// What the parameters of a definition stand for at one use.
#[derive(Default)]
pub struct UseArgs {
    /// Qualified nodes for `Kind::Type` and `Kind::RecordRow` parameters.
    pub nodes: HashMap<u32, QArg>,
    /// Qualified effect rows for `Kind::EffectRow` parameters.
    pub rows: HashMap<u32, Rc<ERow>>,
    /// Recorded identity (`QualCtx::recorded`) for every parameter kind.
    pub tys: HashMap<u32, Ty>,
}

/// Qualify each instantiation argument once and map each parameter index to its
/// qualified argument and recorded type identity.
pub fn qualify_type_args(
    params: &[(u32, Kind)],
    inst_args: &[Ty],
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<UseArgs, Unsupported> {
    let mut use_args = UseArgs::default();
    for (i, &(param_idx, kind)) in params.iter().enumerate() {
        let Some(t) = inst_args.get(i) else {
            return Err(Unsupported::new("missing_inst_arg", ctx.line));
        };
        match kind {
            Kind::Type => {
                let q = qualify_ty(t, None, ctx, g)?;
                use_args.nodes.insert(param_idx, QArg::Ty(q));
            }
            Kind::EffectRow => {
                let row = qualify_effect_row(t, None, ctx, g)?;
                use_args.rows.insert(param_idx, Rc::new(row));
            }
            Kind::RecordRow => {
                let row = qualify_record_row(t, None, false, ctx, g)?;
                use_args.nodes.insert(param_idx, QArg::RecordRow(row));
            }
        }
        use_args.tys.insert(param_idx, ctx.recorded(t));
    }
    Ok(use_args)
}

/// Classification of a written function or declaration mark.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WrittenMark {
    /// Seed added to the function's qualifier, if any (`WrittenDiverge` or `WrittenFn`).
    pub seed: Option<SeedKind>,
    /// Whether the mark requires the function to finish (`total` or a closed
    /// row without `Diverge`).
    pub must_finish: bool,
    /// Whether the written row has an open tail (`! e`).
    pub is_open: bool,
}

/// Classify a written mark from `(is_total, row)`.
///
/// - When `allow_total_open` is false (function types and built-ins), `total`
///   with an open row (`! e`) is unsupported regardless of other labels.
/// - When `allow_total_open` is true (function declarations), `total fn` with
///   an open row is an open total owner (`must_finish = false`, `is_open = true`).
/// - Otherwise `Diverge` and `total` compose independently: `total` with a
///   closed row containing `Diverge` produces both a seed and `must_finish = true`.
pub fn classify_written_mark(
    is_total: bool,
    row: Option<&WrittenRow>,
    allow_total_open: bool,
) -> Result<WrittenMark, &'static str> {
    if let Some(wr) = row {
        if wr.tail.is_some() {
            if is_total && !allow_total_open {
                return Err("total_fn_type_open_row");
            }
            return Ok(WrittenMark {
                seed: wr.has_diverge.then_some(SeedKind::WrittenDiverge),
                must_finish: false,
                is_open: true,
            });
        }
        let seed = wr.has_diverge.then_some(SeedKind::WrittenDiverge);
        let must_finish = is_total || !wr.has_diverge;
        return Ok(WrittenMark { seed, must_finish, is_open: false });
    }
    if is_total {
        Ok(WrittenMark { seed: None, must_finish: true, is_open: false })
    } else {
        Ok(WrittenMark { seed: Some(SeedKind::WrittenFn), must_finish: false, is_open: false })
    }
}

/// Flow direction carried down subtyping and interface slot collection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    /// Covariant: actual flows into expected; interface gives the value out.
    Forward,
    /// Contravariant: expected flows into actual; interface takes the value in.
    Back,
    /// Invariant: flows in both directions; interface both gives and takes.
    Both,
}

impl Dir {
    pub fn flip(self) -> Dir {
        match self {
            Dir::Forward => Dir::Back,
            Dir::Back => Dir::Forward,
            Dir::Both => Dir::Both,
        }
    }

    pub fn from_param_flow(flow: ParamFlow) -> Dir {
        match (flow.gives, flow.takes) {
            (true, false) => Dir::Forward,
            (false, true) => Dir::Back,
            (true, true) | (false, false) => Dir::Both,
        }
    }

    pub fn combine(self, other: Dir) -> Dir {
        match (self, other) {
            (Dir::Both, _) | (_, Dir::Both) => Dir::Both,
            (Dir::Forward, d) => d,
            (Dir::Back, Dir::Forward) => Dir::Back,
            (Dir::Back, Dir::Back) => Dir::Forward,
        }
    }

    pub fn flags(self) -> (bool, bool) {
        match self {
            Dir::Forward => (true, false),
            Dir::Back => (false, true),
            Dir::Both => (true, true),
        }
    }
}

/// Flow direction of parameter `idx` of type constructor `con`, read from
/// `Typed.param_flow`. Built-in constructors without a definition are both ways.
pub fn con_param_dir(con: TyCon, idx: usize, param_flow: &[Vec<ParamFlow>]) -> Dir {
    match con {
        TyCon::Adt(tid) => param_flow
            .get(tid.index())
            .and_then(|entries| entries.get(idx))
            .copied()
            .map(Dir::from_param_flow)
            .unwrap_or(Dir::Both),
        TyCon::Cont => Dir::Forward,
        _ => Dir::Both,
    }
}

/// Qualified record row mirroring a zonked record row (`Ty::RowExt` /
/// `Ty::RowEmpty` / row tail parameter). Field keys keep the `field_label`
/// prefix (`.x`) used by `Ty::Record`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QRow {
    pub fields: BTreeMap<String, QTy>,
    pub tail: Option<u32>,
}

impl QRow {
    pub fn collect_slots(&self, dir: Dir, param_flow: &[Vec<ParamFlow>], out: &mut Vec<(QId, Dir)>) {
        for ft in self.fields.values() {
            ft.collect_slots(dir, param_flow, out);
        }
    }

    pub fn instantiate(
        &self,
        slot_map: &HashMap<QId, QId>,
        use_args: &UseArgs,
        owned_params: &[(u32, Kind)],
        line: usize,
    ) -> Result<QRow, Unsupported> {
        let mut fields = BTreeMap::new();
        for (k, v) in &self.fields {
            fields.insert(k.clone(), v.instantiate(slot_map, use_args, owned_params, line)?);
        }
        let tail = match self.tail {
            None => None,
            Some(i) => {
                if let Some(arg) = use_args.nodes.get(&i) {
                    match arg {
                        QArg::RecordRow(extra) => {
                            for (k, v) in &extra.fields {
                                if fields.insert(k.clone(), v.clone()).is_some() {
                                    return Err(Unsupported::new("duplicate_record_field", line));
                                }
                            }
                            extra.tail
                        }
                        _ => return Err(Unsupported::new("record_row_arg_mismatch", line)),
                    }
                } else if owned_params.iter().any(|&(idx, k)| idx == i && k == Kind::RecordRow) {
                    return Err(Unsupported::new("missing_record_row_arg", line));
                } else {
                    Some(i)
                }
            }
        };
        Ok(QRow { fields, tail })
    }

    pub fn contains_fn(&self) -> bool {
        self.fields.values().any(QTy::contains_fn)
    }

    pub fn is_plain(&self) -> bool {
        self.tail.is_none() && self.fields.values().all(QTy::is_plain)
    }
}

/// An effect label with arguments (nodes and recorded type identities).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ELabel {
    pub effect: EffectId,
    pub args: QArgs,
}

/// An effect row: its unnamed labels that carry arguments, innermost first,
/// and its open row variable parameter index if any.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ERow {
    pub labels: Vec<ELabel>,
    pub tail: Option<u32>,
}

impl ERow {
    /// Collect all qualifier slots inside the row's label arguments in order,
    /// always with `Dir::Both` (given and taken).
    pub fn collect_slots(&self, param_flow: &[Vec<ParamFlow>], out: &mut Vec<(QId, Dir)>) {
        for label in &self.labels {
            for arg in &label.args.nodes {
                arg.collect_slots(Dir::Both, param_flow, out);
            }
        }
    }

    /// Instantiate each label's arguments and splice an owned tail variable
    /// from `use_args.rows` behind the row's own labels, in order.
    pub fn instantiate(
        &self,
        slot_map: &HashMap<QId, QId>,
        use_args: &UseArgs,
        owned_params: &[(u32, Kind)],
        line: usize,
    ) -> Result<ERow, Unsupported> {
        let mut labels = Vec::with_capacity(self.labels.len());
        for label in &self.labels {
            labels.push(ELabel {
                effect: label.effect,
                args: label.args.instantiate(slot_map, use_args, owned_params, line)?,
            });
        }
        let tail = match self.tail {
            None => None,
            Some(i) => {
                if let Some(extra) = use_args.rows.get(&i) {
                    labels.extend(extra.labels.iter().cloned());
                    extra.tail
                } else if owned_params.iter().any(|&(idx, k)| idx == i && k == Kind::EffectRow) {
                    return Err(Unsupported::new("missing_inst_arg", line));
                } else {
                    Some(i)
                }
            }
        };
        Ok(ERow { labels, tail })
    }
}

/// One argument of a qualified type constructor (`QTy::Con`) or effect label,
/// classified by parameter kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QArg {
    Ty(QTy),
    EffectRow(QId, Rc<ERow>),
    RecordRow(QRow),
}

impl QArg {
    /// Collect every qualifier slot occurring in `self` with flow direction
    /// `dir`. Label arguments carried inside an effect-row argument are always
    /// collected with `Dir::Both`.
    pub fn collect_slots(&self, dir: Dir, param_flow: &[Vec<ParamFlow>], out: &mut Vec<(QId, Dir)>) {
        match self {
            QArg::Ty(t) => t.collect_slots(dir, param_flow, out),
            QArg::EffectRow(q, row) => {
                out.push((*q, dir));
                row.collect_slots(param_flow, out);
            }
            QArg::RecordRow(row) => row.collect_slots(dir, param_flow, out),
        }
    }
}

/// Type arguments: a node for each, and the recorded type identity each was
/// read from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QArgs {
    pub nodes: Vec<QArg>,
    /// `QualCtx::recorded` of each argument. In the type of a named handler the
    /// last entry is the instance, which has no node. The value `resume` has none.
    pub tys: Rc<[Ty]>,
}

impl Default for QArgs {
    fn default() -> Self {
        Self { nodes: Vec::new(), tys: Rc::from([]) }
    }
}

impl QArgs {
    /// Instantiate each node, and the identities with [`instantiate_tys`].
    pub fn instantiate(
        &self,
        slot_map: &HashMap<QId, QId>,
        use_args: &UseArgs,
        owned_params: &[(u32, Kind)],
        line: usize,
    ) -> Result<QArgs, Unsupported> {
        let nodes = self
            .nodes
            .iter()
            .map(|a| match a {
                QArg::Ty(t) => Ok(QArg::Ty(t.instantiate(slot_map, use_args, owned_params, line)?)),
                QArg::EffectRow(q, row) => Ok(QArg::EffectRow(
                    *slot_map.get(q).unwrap_or(q),
                    Rc::new(row.instantiate(slot_map, use_args, owned_params, line)?),
                )),
                QArg::RecordRow(row) => Ok(QArg::RecordRow(row.instantiate(
                    slot_map,
                    use_args,
                    owned_params,
                    line,
                )?)),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let tys = instantiate_tys(&self.tys, use_args);
        Ok(QArgs { nodes, tys })
    }
}

/// The recorded identities `tys` in a copy: each parameter the definition owns is
/// replaced by what it stands for at the use, and `identity` is taken again,
/// because a record row may have gained fields. A parameter of a definition
/// around it stays. Without an owned parameter this is the same `Rc`.
fn instantiate_tys(tys: &Rc<[Ty]>, use_args: &UseArgs) -> Rc<[Ty]> {
    let mut replaced = false;
    let new_tys: Rc<[Ty]> = tys
        .iter()
        .map(|ty| {
            identity(&ty.map_vars(&mut |x| match x {
                Ty::Gen(i) => use_args.tys.get(i).cloned().inspect(|_| replaced = true),
                _ => None,
            }))
        })
        .collect();
    if replaced {
        new_tys
    } else {
        Rc::clone(tys)
    }
}

/// Qualified mirror of a zonked [`Ty`].
///
/// Function type occurrences always carry their own [`QId`] allocated per
/// source occurrence, never keyed by inference unification variables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QTy {
    /// Primitive or non-function value with no embedded qualifiers.
    Plain,
    /// Quantified type parameter (`Gen(idx)`) inside a generic body or summary.
    Param(u32),
    /// Function type `(params) -> ret ! own` with its effect row.
    Fn {
        params: Vec<QTy>,
        ret: Box<QTy>,
        own: QId,
        row: Rc<ERow>,
    },
    /// Tuple `(T0, T1, ...)`.
    Tuple(Vec<QTy>),
    /// Immutable array `Array[T]`.
    Array(Box<QTy>),
    /// User-defined type (`Adt(id)`), built-in parametric type (`Tensor`,
    /// `DynFin`), continuation (`Cont`, whose one argument is the type of
    /// `resume` as a function), or named handler of an effect (`Cap(id)`).
    Con {
        con: TyCon,
        args: QArgs,
    },
    /// Structural record `{ f: T, ... [| s] }`.
    Record(Rc<QRow>),
}

impl QTy {
    /// Collect every [`QId`] occurring in `self` together with its flow
    /// direction, in a deterministic structural order.
    pub fn collect_slots(&self, dir: Dir, param_flow: &[Vec<ParamFlow>], out: &mut Vec<(QId, Dir)>) {
        match self {
            QTy::Plain | QTy::Param(_) => {}
            QTy::Fn { params, ret, own, row } => {
                let pdir = dir.flip();
                for p in params {
                    p.collect_slots(pdir, param_flow, out);
                }
                ret.collect_slots(dir, param_flow, out);
                row.collect_slots(param_flow, out);
                out.push((*own, dir));
            }
            QTy::Tuple(items) => {
                for it in items {
                    it.collect_slots(dir, param_flow, out);
                }
            }
            QTy::Array(elem) => elem.collect_slots(dir, param_flow, out),
            QTy::Con { con, args } => {
                for (i, arg) in args.nodes.iter().enumerate() {
                    let arg_dir = dir.combine(con_param_dir(*con, i, param_flow));
                    arg.collect_slots(arg_dir, param_flow, out);
                }
            }
            QTy::Record(row) => row.collect_slots(dir, param_flow, out),
        }
    }

    /// Replace every `QId` using `slot_map` (allocating fresh qualifiers for a
    /// summary's interface), every `Param(i)` present in `use_args`, and every
    /// record tail present in `use_args` (leaving any outer parameter not owned
    /// by `owned_params` untouched). Returns an error if an owned `Kind::Type`
    /// or `Kind::RecordRow` parameter has no argument in `use_args`.
    pub fn instantiate(
        &self,
        slot_map: &HashMap<QId, QId>,
        use_args: &UseArgs,
        owned_params: &[(u32, Kind)],
        line: usize,
    ) -> Result<QTy, Unsupported> {
        Ok(match self {
            QTy::Plain => QTy::Plain,
            QTy::Param(i) => {
                if let Some(arg) = use_args.nodes.get(i) {
                    match arg {
                        QArg::Ty(qt) => qt.clone(),
                        _ => return Err(Unsupported::new("type_param_arg_mismatch", line)),
                    }
                } else if owned_params.iter().any(|&(idx, k)| idx == *i && k == Kind::Type) {
                    return Err(Unsupported::new("missing_type_param_arg", line));
                } else {
                    QTy::Param(*i)
                }
            }
            QTy::Fn { params, ret, own, row } => QTy::Fn {
                params: params
                    .iter()
                    .map(|p| p.instantiate(slot_map, use_args, owned_params, line))
                    .collect::<Result<Vec<_>, _>>()?,
                ret: Box::new(ret.instantiate(slot_map, use_args, owned_params, line)?),
                own: *slot_map.get(own).unwrap_or(own),
                row: Rc::new(row.instantiate(slot_map, use_args, owned_params, line)?),
            },
            QTy::Tuple(items) => QTy::Tuple(
                items
                    .iter()
                    .map(|it| it.instantiate(slot_map, use_args, owned_params, line))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            QTy::Array(elem) => QTy::Array(Box::new(elem.instantiate(
                slot_map,
                use_args,
                owned_params,
                line,
            )?)),
            QTy::Con { con, args } => QTy::Con {
                con: *con,
                args: args.instantiate(slot_map, use_args, owned_params, line)?,
            },
            QTy::Record(row) => {
                QTy::Record(Rc::new(row.instantiate(slot_map, use_args, owned_params, line)?))
            }
        })
    }

    /// Whether a function type or an effect-row argument appears in `self`.
    /// An open record row answers for its named fields only; its tail may
    /// bring more.
    pub fn contains_fn(&self) -> bool {
        match self {
            QTy::Plain | QTy::Param(_) => false,
            QTy::Fn { .. } => true,
            QTy::Tuple(items) => items.iter().any(QTy::contains_fn),
            QTy::Array(elem) => elem.contains_fn(),
            QTy::Con { args, .. } => args.nodes.iter().any(|a| match a {
                QArg::Ty(t) => t.contains_fn(),
                QArg::EffectRow(_, _) => true,
                QArg::RecordRow(row) => row.contains_fn(),
            }),
            QTy::Record(row) => row.contains_fn(),
        }
    }

    /// Whether `self` contains no `Fn`, `Param`, or non-plain qualifier argument.
    pub fn is_plain(&self) -> bool {
        match self {
            QTy::Plain => true,
            QTy::Param(_) | QTy::Fn { .. } => false,
            QTy::Tuple(items) => items.iter().all(QTy::is_plain),
            QTy::Array(elem) => elem.is_plain(),
            QTy::Con { args, .. } => args.nodes.iter().all(|a| match a {
                QArg::Ty(t) => t.is_plain(),
                QArg::EffectRow(_, _) => false,
                QArg::RecordRow(row) => row.is_plain(),
            }),
            QTy::Record(row) => row.is_plain(),
        }
    }
}

/// Context for qualifying a [`Ty`] with optional recorded [`WrittenTy`] marks.
pub struct QualCtx<'a> {
    pub r: &'a Resolved,
    pub t: &'a Typed,
    /// Body variables (`Ty::Var` / `Ty::Rigid`) mapped to their `Param(i)`
    /// index in the enclosing generic definition or local `fn`.
    pub gen_map: &'a HashMap<Ty, u32>,
    /// Sink node for written must-finish annotations (`total () -> T`,
    /// `() -> T ! {}`) in the current owner.
    pub must_finish: QId,
    pub source: SourceId,
    pub span: Span,
    pub line: usize,
    /// Arguments of the enclosing declaration when qualifying a declaration
    /// that is read without a body: a declared constructor field
    /// (`declared_field`), an operand or the result of an effect operation
    /// (`declared_op_type`), or the signature of a library function, built-in,
    /// or trait method.
    pub decl_args: Option<&'a QArgs>,
}

impl<'a> QualCtx<'a> {
    /// The identity of `ty` here: a variable of the surrounding definition is
    /// its `Gen`, a parameter of a declaration read without a body is what it
    /// stands for.
    pub fn recorded(&self, ty: &Ty) -> Ty {
        let arg = |i: u32| match self.decl_args {
            None => Some(Ty::Gen(i)),
            Some(d) => d.tys.get(i as usize).cloned(),
        };
        identity(&ty.map_vars(&mut |x| self.param_index(x).and_then(arg)))
    }

    /// The parameter that `var` is here: `Gen(i)`, or a body variable that
    /// `gen_map` maps to one. `None` for a variable nothing names and for a type
    /// that is no variable.
    fn param_index(&self, var: &Ty) -> Option<u32> {
        match var {
            Ty::Gen(i) => Some(*i),
            Ty::Var(_) | Ty::Rigid(_) => self.gen_map.get(var).copied(),
            _ => None,
        }
    }

    /// What the variable `var` of an effect row stands for in a declaration read
    /// without a body: the effect-row argument in `decl_args`, as the node that all
    /// places of the variable share and the row it brings. A row that ends in no
    /// variable has no such node: `decl_arg_mismatch`.
    pub fn decl_effect_row(&self, var: &Ty) -> Result<(QId, Rc<ERow>), Unsupported> {
        let index = self.param_index(var);
        if index.is_none() && matches!(var, Ty::Var(_) | Ty::Rigid(_)) {
            return Err(Unsupported::new("decl_type_var_unnamed", self.line));
        }
        match index.and_then(|i| self.decl_args?.nodes.get(i as usize)) {
            Some(QArg::EffectRow(q, row)) => Ok((*q, Rc::clone(row))),
            _ => Err(Unsupported::new("decl_arg_mismatch", self.line)),
        }
    }
}

/// Whether an effect row label is ignored when matching or checking effects
/// (`Diverge`, `Foreign~unsync`, and captured-`var` local state).
pub fn is_ignored_effect_label(r: &Resolved, label: &str) -> bool {
    let local_state_base = label_base(&r.effect(r.local_state_effect).label).0;
    let base = label_base(label).0;
    base == DIVERGE || base == FOREIGN_UNSYNC || base == local_state_base
}

/// Split `row` into its non-ignored effect labels (dropping `Diverge`,
/// `Foreign~unsync`, and captured-`var` local state) and its tail.
fn non_ignored_row_parts(r: &Resolved, row: &Ty) -> (Vec<(String, Vec<Ty>)>, Ty) {
    let (mut labels, tail) = row.row_parts();
    labels.retain(|(l, _)| !is_ignored_effect_label(r, l));
    (labels, tail)
}

/// How a written effect row's labels must line up with a typed row's labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowFit {
    /// An impl method's written row against its trait's declared row: the
    /// trait's row carries only its declared labels (never labels solved onto
    /// an open tail), so the label count must be exact even when the written
    /// row is open.
    ImplExact,
    /// A written row on a function, declaration, or nested function type: an
    /// open tail may have been solved to additional labels, so the written
    /// labels need only match a leading prefix of the typed row.
    NestedPrefix,
}

/// Check that `wr`'s labels match `labels` in count, name, and argument arity
/// under `fit`.
fn written_row_header_matches(
    labels: &[(String, Vec<Ty>)],
    wr: &WrittenRow,
    fit: RowFit,
) -> bool {
    let len_ok = match fit {
        RowFit::ImplExact => labels.len() == wr.labels.len(),
        RowFit::NestedPrefix => {
            labels.len() >= wr.labels.len()
                && (wr.tail.is_some() || labels.len() == wr.labels.len())
        }
    };
    len_ok
        && labels
            .iter()
            .zip(&wr.labels)
            .all(|((l, args), (wl, wargs))| l == wl && args.len() == wargs.len())
}

fn is_written_unit(wty: &WrittenTy) -> bool {
    matches!(wty, WrittenTy::Con(TyCon::Unit, _))
        || matches!(wty, WrittenTy::Tuple(ws) if ws.is_empty())
}

fn is_ty_unit(ty: &Ty) -> bool {
    matches!(ty, Ty::Con(TyCon::Unit, _)) || matches!(ty, Ty::Tuple(ts) if ts.is_empty())
}

/// Read an effect row into its unnamed labels with arguments and its row
/// variable.
///
/// Drops the labels that a written row does not list: `Foreign~unsync` and the
/// captured `var` effect, which nobody writes, and `Diverge`, which can be
/// written but is kept apart (`WrittenRow::has_diverge`). Labels without
/// arguments and instanced labels of named handlers are skipped.
///
/// When `written` is given, verifies that the written prefix matches the leading
/// labels of `row` in name and arity (and that a closed written row has no extra
/// labels) before reading marks onto the written prefix only; labels brought by a
/// solved open tail are read without marks. In a declaration read without a body
/// the row's variable brings the labels and the variable of the row it stands for
/// (`decl_effect_row`).
pub fn qualify_effect_row(
    row: &Ty,
    written: Option<&WrittenRow>,
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<ERow, Unsupported> {
    let (labels, tail) = non_ignored_row_parts(ctx.r, row);

    if let Some(wr) = written {
        if !written_row_header_matches(&labels, wr, RowFit::NestedPrefix) {
            return Err(Unsupported::new("written_shape_mismatch", ctx.line));
        }
    }

    let mut elabels = Vec::new();
    for (idx, (l, args)) in labels.iter().enumerate() {
        if args.is_empty() || label_base(l).1 {
            continue;
        }
        let Some(effect) = ctx.r.effect_by_label(l) else {
            return Err(Unsupported::new("unknown_effect_label", ctx.line));
        };
        let param_kinds = &ctx.r.effect(effect).param_kinds;
        let marks = written.and_then(|wr| wr.labels.get(idx)).map(|(_, wa)| wa.as_slice());
        let qargs = qualify_args(ArgsOf::Label, args, param_kinds, marks, ctx, g)?;
        elabels.push(ELabel { effect, args: qargs });
    }

    let qtail = match tail {
        Ty::RowEmpty => None,
        Ty::Error => return Err(Unsupported::new("error_type", ctx.line)),
        Ty::Gen(_) | Ty::Var(_) | Ty::Rigid(_) if ctx.decl_args.is_some() => {
            let (_, brought) = ctx.decl_effect_row(&tail)?;
            elabels.extend(brought.labels.iter().cloned());
            brought.tail
        }
        Ty::Gen(_) | Ty::Var(_) | Ty::Rigid(_) => {
            // A closed written row on an impl method leaves out its trait's
            // open tail, matching `owner_is_closed`.
            if written.is_some_and(|wr| wr.tail.is_none()) {
                None
            } else {
                ctx.param_index(&tail)
            }
        }
        _ => return Err(Unsupported::new("malformed_effect_row", ctx.line)),
    };

    Ok(ERow { labels: elabels, tail: qtail })
}

/// Whether `rw` contains a written `_` placeholder (`TypeExpr::Infer`) of
/// either type or row kind. Aliases are lowered in `Mode::Fixed`, which forbids
/// `_`, so every `_` written in a checked impl method's row appears in `rw`.
fn row_expr_has_infer(rw: &RowExpr) -> bool {
    fn ty_has_infer(te: &TypeExpr) -> bool {
        match te {
            TypeExpr::Infer(_) => true,
            TypeExpr::Named { args, .. } => args.iter().any(ty_has_infer),
            TypeExpr::Tuple(items, _) => items.iter().any(ty_has_infer),
            TypeExpr::Fn { params, ret, row, .. } => {
                params.iter().any(ty_has_infer)
                    || ty_has_infer(ret)
                    || row.as_ref().is_some_and(row_expr_has_infer)
            }
            TypeExpr::Record { fields, rest, .. } => {
                rest.as_deref() == Some("_") || fields.iter().any(|(_, t)| ty_has_infer(t))
            }
            TypeExpr::Var(_, _) | TypeExpr::Nat(_, _) => false,
        }
    }
    rw.rest.as_deref() == Some("_")
        || rw.labels.iter().any(|l| {
            l.args.iter().any(ty_has_infer) || l.instance.as_ref().is_some_and(ty_has_infer)
        })
}

/// Whether any label paired with a written prefix of length `written_len`
/// shares its effect name and erased argument [`identity`] (marks and effect
/// rows left out) with another label of `labels`.
fn written_label_has_duplicate_identity(
    t: &Typed,
    labels: &[(String, Vec<Ty>)],
    written_len: usize,
) -> bool {
    if written_len == 0 {
        return false;
    }
    let mut counts: HashMap<(&str, Vec<Ty>), usize> = HashMap::with_capacity(labels.len());
    let keys: Vec<(&str, Vec<Ty>)> = labels
        .iter()
        .map(|(l, args)| {
            let key = (l.as_str(), args.iter().map(|a| identity(&zonk_ty(t, a))).collect());
            *counts.entry(key.clone()).or_default() += 1;
            key
        })
        .collect();
    keys[..written_len].iter().any(|k| counts[k] > 1)
}

/// Whether an impl method's written row `wr` (parsed from `row_expr`) can be
/// laid over its trait's declared row `row` position by position.
///
/// The pairing rules for an impl method's written row:
/// - **Exact labels:** `RowFit::ImplExact` requires equal non-ignored label
///   counts even when `wr.tail.is_some()`, with matching names and argument
///   types at every position.
/// - **Open tail:** an impl method may leave out its trait's open tail (`wr.tail`
///   is `None`), because the body then performs none of the tail's effects and
///   no label is paired wrongly; `qualify_effect_row` drops the tail to match
///   `owner_is_closed`. When `wr.tail` is `Some`, its zonked [`identity`] must
///   match `row`'s tail.
/// - **No written `_`:** any `_` placeholder of type or row kind in `row_expr`
///   (`row_expr_has_infer`) or `wr` (`WrittenTy::Infer`) is refused, because
///   inference can settle `_` differently when marks are absent.
/// - **No repeated effect with equal erased arguments:** if a row (the method's
///   row or any row written inside its arguments) names one effect more than
///   once with arguments that share the same [`identity`] (marks and effect
///   rows left out), the fit is refused even when the written labels are
///   identical as written, because inference keeps every trait copy that a
///   written label matches and the pass cannot tell which written label stood
///   for which trait label. Labels of one effect whose arguments differ in more
///   than marks and rows (such as `Ask[Int]` and `Ask[Bool]`) have distinct
///   identities and are accepted.
///
/// A plain `fn`'s own row needs none of this: its scheme row is lowered
/// directly from its own `f.row` in the exact order written, never filtered or
/// reordered against a separate trait declaration.
pub fn written_row_matches_exact(
    r: &Resolved,
    t: &Typed,
    row: &Ty,
    wr: &WrittenRow,
    row_expr: Option<&RowExpr>,
) -> bool {
    if row_expr.is_some_and(row_expr_has_infer) {
        return false;
    }
    let zrow = zonk_ty(t, row);
    let (labels, tail) = non_ignored_row_parts(r, &zrow);
    if !written_row_header_matches(&labels, wr, RowFit::ImplExact) {
        return false;
    }
    if written_label_has_duplicate_identity(t, &labels, wr.labels.len()) {
        return false;
    }
    for ((_, args), (_, wargs)) in labels.iter().zip(&wr.labels) {
        if !args.iter().zip(wargs).all(|(a, wa)| written_arg_matches_ty(r, t, a, wa)) {
            return false;
        }
    }
    if let Some(wtail) = &wr.tail {
        let ztail = zonk_ty(t, wtail);
        if ztail.has_error() || identity(&ztail) != identity(&tail) {
            return false;
        }
    }
    true
}

/// Check a written row nested inside a function type against its typed row
/// under `RowFit::NestedPrefix`.
///
/// Unlike an impl method's outer row against its trait declaration, a nested
/// open function row may have had additional labels solved onto its tail during
/// inference; those trailing labels carry no written marks and are permitted,
/// while every written prefix label must match in name, arity, and argument
/// types, and no written prefix label may share its effect name and erased
/// argument [`identity`] with another label of the row.
fn written_row_matches_prefix(r: &Resolved, t: &Typed, row: &Ty, wr: &WrittenRow) -> bool {
    let zrow = zonk_ty(t, row);
    let (labels, _) = non_ignored_row_parts(r, &zrow);
    if !written_row_header_matches(&labels, wr, RowFit::NestedPrefix) {
        return false;
    }
    if written_label_has_duplicate_identity(t, &labels, wr.labels.len()) {
        return false;
    }
    labels
        .iter()
        .zip(&wr.labels)
        .all(|((_, args), (_, wargs))| {
            args.iter().zip(wargs).all(|(a, wa)| written_arg_matches_ty(r, t, a, wa))
        })
}

/// Check that a single written type or row argument `warg` stands for `ty`.
///
/// `WrittenArg::Ty` checks structurally via [`written_ty_matches_ty`].
/// `WrittenArg::Row` compares by zonked [`identity`]: `identity` erases effect
/// labels on function types and effect rows while preserving type/row variables
/// and sorted record fields, which tells row-variable arguments apart (a
/// written `_` of row kind is already refused by [`row_expr_has_infer`]) but
/// cannot tell marks apart (enforced by [`written_label_has_duplicate_identity`]
/// on the enclosing row).
fn written_arg_matches_ty(r: &Resolved, t: &Typed, ty: &Ty, warg: &WrittenArg) -> bool {
    match warg {
        WrittenArg::Ty(wty) => written_ty_matches_ty(r, t, ty, wty),
        WrittenArg::Row(wt) => {
            let zw = zonk_ty(t, wt);
            let zt = zonk_ty(t, ty);
            !zw.has_error() && !zt.has_error() && identity(&zw) == identity(&zt)
        }
    }
}

/// Check that a written type `wty` stands for `ty` in an impl method's effect
/// label argument.
///
/// - `WrittenTy::Infer` (`_`) is refused because `_` records no type or
///   variable, so the pass cannot tell which label of a row it matches.
/// - `WrittenTy::Var` and `WrittenTy::Opaque` compare by zonked [`identity`]:
///   `identity` leaves out function effects and marks while keeping constructors,
///   variables, and record fields, which tells distinct type arguments apart
///   (such as `b` vs `c`) without reading marks; duplicate labels with equal
///   erased arguments are refused at every row level by
///   [`written_label_has_duplicate_identity`].
/// - `WrittenTy::Fn` checks parameters, result, and its nested row via
///   [`written_row_matches_prefix`] (or an empty non-ignored row when no `!`
///   clause was written).
fn written_ty_matches_ty(r: &Resolved, t: &Typed, ty: &Ty, wty: &WrittenTy) -> bool {
    let zt = zonk_ty(t, ty);
    if zt.has_error() {
        return false;
    }
    match wty {
        WrittenTy::Var(wt) | WrittenTy::Opaque(wt) => {
            let zw = zonk_ty(t, wt);
            !zw.has_error() && identity(&zw) == identity(&zt)
        }
        WrittenTy::Infer => false,
        w if is_written_unit(w) => is_ty_unit(&zt),
        WrittenTy::Tuple(ws) => match &zt {
            Ty::Tuple(ts) if ts.len() == ws.len() => {
                ts.iter().zip(ws).all(|(a, b)| written_ty_matches_ty(r, t, a, b))
            }
            _ => false,
        },
        WrittenTy::Con(wc, wargs) => match &zt {
            Ty::Con(c, args) if c == wc && args.len() == wargs.len() => {
                args.iter().zip(wargs).all(|(a, wa)| written_arg_matches_ty(r, t, a, wa))
            }
            _ => false,
        },
        WrittenTy::Fn { params: wp, ret: wr, row: wrow, .. } => match &zt {
            Ty::Fn(ps, rt, row) if ps.len() == wp.len() => {
                if !ps.iter().zip(wp).all(|(p, wp)| written_ty_matches_ty(r, t, p, wp)) {
                    return false;
                }
                if !written_ty_matches_ty(r, t, rt, wr) {
                    return false;
                }
                match wrow {
                    Some(wr_inner) => written_row_matches_prefix(r, t, row, wr_inner),
                    None => {
                        let zrow = zonk_ty(t, row);
                        let (labels, tail) = non_ignored_row_parts(r, &zrow);
                        labels.is_empty() && matches!(tail, Ty::RowEmpty)
                    }
                }
            }
            _ => false,
        },
        WrittenTy::Record { fields, rest } => match &zt {
            Ty::Record(row) => {
                let (rlabels, rtail) = row.row_parts();
                let mut rmap: HashMap<&str, &Ty> = HashMap::with_capacity(rlabels.len());
                for (label, args) in &rlabels {
                    if args.len() != 1 || rmap.insert(label.as_str(), &args[0]).is_some() {
                        return false;
                    }
                }
                for (name, wft) in fields {
                    let key = field_label(name);
                    let Some(ft) = rmap.remove(key.as_str()) else {
                        return false;
                    };
                    if !written_ty_matches_ty(r, t, ft, wft) {
                        return false;
                    }
                }
                match rest {
                    None => rmap.is_empty() && matches!(rtail, Ty::RowEmpty),
                    Some(wrest) => {
                        let zw = zonk_ty(t, wrest);
                        if zw.has_error() {
                            return false;
                        }
                        let mut rem = rtail;
                        for (label, ft) in rmap {
                            rem = Ty::RowExt(label.to_string(), vec![ft.clone()], Box::new(rem));
                        }
                        identity(&zw) == identity(&rem)
                    }
                }
            }
            _ => false,
        },
    }
}

/// What a list of type arguments belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgsOf {
    /// A label of an effect, in a row or at a `handle`.
    Label,
    /// The type of a named handler: the arguments of its label, then its instance.
    Cap,
    /// A user-defined or built-in data type.
    Data,
    /// The type of `resume` as a value.
    Cont,
    /// The head arguments of an `impl` answering a goal.
    ImplHead,
}

impl ArgsOf {
    /// The kind reported for a list of another length than its parameters.
    fn malformed(self) -> &'static str {
        match self {
            ArgsOf::Label => "malformed_effect_label",
            ArgsOf::Cap => "malformed_cap_type",
            ArgsOf::Data => "malformed_adt_type",
            ArgsOf::Cont => "malformed_cont_type",
            ArgsOf::ImplHead => "malformed_impl_head",
        }
    }
}

/// Qualify type arguments by the kinds of their parameters, keeping the
/// recorded identity of every argument alongside its qualified node.
///
/// There is one argument for each parameter, and for a `Cap` the instance after
/// them, of which only the identity is kept. A list of another length is reported
/// here for everything that has type arguments, so whoever gets a [`QArgs`] can
/// rely on its length.
pub fn qualify_args(
    of: ArgsOf,
    args: &[Ty],
    kinds: &[Kind],
    written: Option<&[WrittenArg]>,
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<QArgs, Unsupported> {
    if args.len() != kinds.len() + usize::from(of == ArgsOf::Cap) {
        return Err(Unsupported::new(of.malformed(), ctx.line));
    }
    let mut nodes = Vec::with_capacity(kinds.len());
    let mut tys = Vec::with_capacity(args.len());
    for (i, (arg_ty, &kind)) in args.iter().zip(kinds).enumerate() {
        let warg = written.and_then(|ws| ws.get(i));
        match kind {
            Kind::Type => {
                let w = match warg {
                    None => None,
                    Some(WrittenArg::Ty(wt)) => Some(wt),
                    Some(WrittenArg::Row(_)) => {
                        return Err(Unsupported::new("written_shape_mismatch", ctx.line));
                    }
                };
                nodes.push(QArg::Ty(qualify_ty(arg_ty, w, ctx, g)?));
            }
            Kind::EffectRow => {
                match warg {
                    None | Some(WrittenArg::Row(_)) => {}
                    Some(WrittenArg::Ty(_)) => {
                        return Err(Unsupported::new("written_shape_mismatch", ctx.line));
                    }
                }
                let erow = Rc::new(qualify_effect_row(arg_ty, None, ctx, g)?);
                let q = if ctx.decl_args.is_some() {
                    let (labels, tail) = arg_ty.row_parts();
                    let has_div = labels.iter().any(|(l, _)| label_base(l).0 == DIVERGE);
                    if has_div {
                        return Err(Unsupported::new("decl_arg_mismatch", ctx.line));
                    }
                    ctx.decl_effect_row(&tail)?.0
                } else {
                    g.fresh()
                };
                nodes.push(QArg::EffectRow(q, erow));
            }
            Kind::RecordRow => {
                match warg {
                    None | Some(WrittenArg::Row(_)) => {}
                    Some(WrittenArg::Ty(_)) => {
                        return Err(Unsupported::new("written_shape_mismatch", ctx.line));
                    }
                }
                nodes.push(QArg::RecordRow(qualify_record_row(arg_ty, None, false, ctx, g)?));
            }
        }
        tys.push(ctx.recorded(arg_ty));
    }
    tys.extend(args[kinds.len()..].iter().map(|instance| ctx.recorded(instance)));
    Ok(QArgs { nodes, tys: Rc::from(tys) })
}

/// Build a [`QTy`] from a final [`Ty`] and its optional recorded [`WrittenTy`].
/// Never reads `TypeExpr` or expands aliases.
pub fn qualify_ty(ty: &Ty, written: Option<&WrittenTy>, ctx: &mut QualCtx<'_>, g: &mut Graph) -> Result<QTy, Unsupported> {
    // `WrittenTy::Infer` and `WrittenTy::Var` carry no marks: qualify `ty`
    // alone (preserving `Param` lookup on `ty`). `WrittenTy::Opaque(wt)` stands
    // for an associated-type projection `a::Out`: a variable has no marks of
    // its own and is read like `WrittenTy::Var`; a settled type is read without
    // marks and reported if it carries a qualifier (whose marks stand in a
    // `where`-clause equation rather than the projection) or is an error type.
    let written = match written {
        Some(WrittenTy::Opaque(wt)) => {
            let wt = zonk_ty(ctx.t, wt);
            match wt {
                Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) => None,
                Ty::Error => return Err(Unsupported::new("opaque_written_type", ctx.line)),
                _ => {
                    let q = qualify_ty(ty, None, ctx, g)?;
                    if q.contains_fn() {
                        return Err(Unsupported::new("opaque_written_type", ctx.line));
                    }
                    return Ok(q);
                }
            }
        }
        Some(WrittenTy::Infer | WrittenTy::Var(_)) => None,
        other => other,
    };

    match ty {
        Ty::Error => Err(Unsupported::new("error_type", ctx.line)),
        Ty::Gen(i) => {
            if written.is_some() {
                return Err(Unsupported::new("written_shape_mismatch", ctx.line));
            }
            if let Some(decl_args) = ctx.decl_args {
                match decl_args.nodes.get(*i as usize) {
                    Some(QArg::Ty(qt)) => Ok(qt.clone()),
                    _ => Err(Unsupported::new("decl_arg_mismatch", ctx.line)),
                }
            } else {
                Ok(QTy::Param(*i))
            }
        }
        Ty::Var(_) | Ty::Rigid(_) => {
            if written.is_some() {
                return Err(Unsupported::new("written_shape_mismatch", ctx.line));
            }
            if let Some(&idx) = ctx.gen_map.get(ty) {
                Ok(QTy::Param(idx))
            } else if ctx.decl_args.is_some() {
                // A declaration read without its body names every variable
                // of its type: one it does not name is reported.
                Err(Unsupported::new("decl_type_var_unnamed", ctx.line))
            } else {
                // Unconstrained type variable (e.g. element type of `[]` or
                // result of a `Never` expression): no function structure.
                Ok(QTy::Plain)
            }
        }
        Ty::Tuple(items) => {
            if items.is_empty() {
                if written.is_none_or(is_written_unit) {
                    return Ok(QTy::Plain);
                }
                return Err(Unsupported::new("written_shape_mismatch", ctx.line));
            }
            let witems = match written {
                None => None,
                Some(WrittenTy::Tuple(ws)) if ws.len() == items.len() => Some(ws.as_slice()),
                _ => return Err(Unsupported::new("written_shape_mismatch", ctx.line)),
            };
            let mut out = Vec::with_capacity(items.len());
            for (i, it) in items.iter().enumerate() {
                let w = witems.and_then(|ws| ws.get(i));
                out.push(qualify_ty(it, w, ctx, g)?);
            }
            Ok(QTy::Tuple(out))
        }
        Ty::Fn(params, ret, row) => {
            let (wparams, wret, wmark) = match written {
                None => (None, None, None),
                Some(WrittenTy::Fn { params: wp, ret: wr, is_total, row: wrw })
                    if wp.len() == params.len() =>
                {
                    (Some(wp.as_slice()), Some(wr.as_ref()), Some((*is_total, wrw.as_ref())))
                }
                _ => return Err(Unsupported::new("written_shape_mismatch", ctx.line)),
            };
            let mut qparams = Vec::with_capacity(params.len());
            for (i, p) in params.iter().enumerate() {
                let wp = wparams.and_then(|ws| ws.get(i));
                qparams.push(qualify_ty(p, wp, ctx, g)?);
            }
            let qret = qualify_ty(ret, wret, ctx, g)?;
            let wrow_opt = wmark.and_then(|(_, wrow)| wrow);
            let qrow = Rc::new(qualify_effect_row(row, wrow_opt, ctx, g)?);
            let own = match wmark {
                // A declaration read without its body has only what is
                // written to go by, so a function type nobody wrote is
                // reported rather than given a node nothing flows into.
                None if ctx.decl_args.is_some() => {
                    return Err(Unsupported::new("decl_fn_type_unwritten", ctx.line));
                }
                None => g.fresh(),
                Some((is_total, wrow)) => {
                    let mark = classify_written_mark(is_total, wrow, false)
                        .map_err(|kind| Unsupported::new(kind, ctx.line))?;
                    let tail = wrow.and_then(|wr| wr.tail.as_ref());
                    if let (Some(_), Some(tail), None) = (ctx.decl_args, tail, mark.seed) {
                        // An open row in a declaration ends in one of the
                        // declaration's own effect-row parameters.
                        ctx.decl_effect_row(tail)?.0
                    } else {
                        let q = g.fresh();
                        if let Some(kind) = mark.seed {
                            g.seed(q, SeedInfo { kind, source: ctx.source, span: ctx.span });
                        }
                        if mark.must_finish {
                            g.edge(q, ctx.must_finish, EdgeWhy::WrittenMark(ctx.span));
                        }
                        q
                    }
                }
            };
            Ok(QTy::Fn { params: qparams, ret: Box::new(qret), own, row: qrow })
        }
        Ty::Con(con, args) => match con {
            TyCon::Unit => {
                if written.is_none_or(is_written_unit) {
                    Ok(QTy::Plain)
                } else {
                    Err(Unsupported::new("written_shape_mismatch", ctx.line))
                }
            }
            TyCon::Int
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
            | TyCon::Fin(_) => match written {
                None => Ok(QTy::Plain),
                Some(WrittenTy::Con(wcon, _)) if wcon == con => Ok(QTy::Plain),
                _ => Err(Unsupported::new("written_shape_mismatch", ctx.line)),
            },
            TyCon::Array => {
                if args.len() != 1 {
                    return Err(Unsupported::new("malformed_array_type", ctx.line));
                }
                let elem_ty = &args[0];
                let welem = match written {
                    None => None,
                    Some(WrittenTy::Con(TyCon::Array, wargs)) if wargs.len() == 1 => {
                        match &wargs[0] {
                            WrittenArg::Ty(w) => Some(w),
                            WrittenArg::Row(_) => {
                                return Err(Unsupported::new("written_shape_mismatch", ctx.line))
                            }
                        }
                    }
                    _ => return Err(Unsupported::new("written_shape_mismatch", ctx.line)),
                };
                let qelem = qualify_ty(elem_ty, welem, ctx, g)?;
                Ok(QTy::Array(Box::new(qelem)))
            }
            TyCon::Adt(tid) => {
                let ti = ctx.r.ty(*tid);
                let wargs = match written {
                    None => None,
                    Some(WrittenTy::Con(wcon, ws)) if wcon == con && ws.len() == args.len() => {
                        Some(ws.as_slice())
                    }
                    _ => return Err(Unsupported::new("written_shape_mismatch", ctx.line)),
                };
                let qargs = qualify_args(ArgsOf::Data, args, &ti.param_kinds, wargs, ctx, g)?;
                Ok(QTy::Con { con: *con, args: qargs })
            }
            TyCon::Cont => {
                let wargs = match written {
                    None => None,
                    Some(WrittenTy::Con(TyCon::Cont, ws)) if ws.len() == args.len() => {
                        Some(ws.as_slice())
                    }
                    _ => return Err(Unsupported::new("written_shape_mismatch", ctx.line)),
                };
                let qargs = qualify_args(ArgsOf::Cont, args, &[Kind::Type], wargs, ctx, g)?;
                Ok(QTy::Con { con: TyCon::Cont, args: qargs })
            }
            TyCon::Cap(eff) => {
                if written.is_some() {
                    return Err(Unsupported::new("written_shape_mismatch", ctx.line));
                }
                let param_kinds = &ctx.r.effect(*eff).param_kinds;
                let qargs = qualify_args(ArgsOf::Cap, args, param_kinds, None, ctx, g)?;
                Ok(QTy::Con { con: *con, args: qargs })
            }
            TyCon::Tensor | TyCon::DynFin => {
                let wargs = match written {
                    None => None,
                    Some(WrittenTy::Con(wcon, ws)) if wcon == con && ws.len() == args.len() => {
                        Some(ws.as_slice())
                    }
                    _ => return Err(Unsupported::new("written_shape_mismatch", ctx.line)),
                };
                let kinds = vec![Kind::Type; args.len()];
                let qargs = qualify_args(ArgsOf::Data, args, &kinds, wargs, ctx, g)?;
                Ok(QTy::Con { con: *con, args: qargs })
            }
        },
        Ty::Record(row) => {
            let (wfields, whas_rest) = match written {
                None => (None, false),
                Some(WrittenTy::Record { fields, rest }) => {
                    (Some(fields.as_slice()), rest.is_some())
                }
                _ => return Err(Unsupported::new("written_shape_mismatch", ctx.line)),
            };
            Ok(QTy::Record(Rc::new(qualify_record_row(row, wfields, whas_rest, ctx, g)?)))
        }
        Ty::RowEmpty | Ty::RowExt(..) => Err(Unsupported::new("row_in_value_position", ctx.line)),
    }
}

/// Qualify a record row (`Ty::RowEmpty`, `Ty::RowExt`, or a row tail variable)
/// with optional written field marks from `WrittenTy::Record`.
pub fn qualify_record_row(
    row: &Ty,
    written_fields: Option<&[(String, WrittenTy)]>,
    written_has_rest: bool,
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<QRow, Unsupported> {
    let mut wmap: Option<HashMap<String, &WrittenTy>> = match written_fields {
        None => None,
        Some(wfs) => {
            let mut m = HashMap::with_capacity(wfs.len());
            for (name, wty) in wfs {
                if m.insert(field_label(name), wty).is_some() {
                    return Err(Unsupported::new("duplicate_record_field", ctx.line));
                }
            }
            Some(m)
        }
    };
    let (labels, tail) = row.row_parts();
    let mut fields: BTreeMap<String, QTy> = BTreeMap::new();
    for (label, args) in &labels {
        if args.len() != 1 {
            return Err(Unsupported::new("malformed_record_field", ctx.line));
        }
        if fields.contains_key(label) {
            return Err(Unsupported::new("duplicate_record_field", ctx.line));
        }
        let wf = match &mut wmap {
            None => None,
            Some(m) => match m.remove(label) {
                Some(w) => Some(w),
                None if written_has_rest => None,
                None => return Err(Unsupported::new("written_shape_mismatch", ctx.line)),
            },
        };
        let fq = qualify_ty(&args[0], wf, ctx, g)?;
        fields.insert(label.clone(), fq);
    }
    if wmap.as_ref().is_some_and(|m| !m.is_empty()) {
        return Err(Unsupported::new("written_shape_mismatch", ctx.line));
    }
    if written_fields.is_some() && !written_has_rest && !matches!(tail, Ty::RowEmpty) {
        return Err(Unsupported::new("written_shape_mismatch", ctx.line));
    }
    let qtail = match tail {
        Ty::RowEmpty => None,
        Ty::Error => return Err(Unsupported::new("error_type", ctx.line)),
        Ty::Gen(i) => {
            if let Some(decl_args) = ctx.decl_args {
                match decl_args.nodes.get(i as usize) {
                    Some(QArg::RecordRow(extra)) => {
                        for (k, v) in &extra.fields {
                            if fields.insert(k.clone(), v.clone()).is_some() {
                                return Err(Unsupported::new("duplicate_record_field", ctx.line));
                            }
                        }
                        extra.tail
                    }
                    _ => return Err(Unsupported::new("decl_arg_mismatch", ctx.line)),
                }
            } else {
                Some(i)
            }
        }
        Ty::Var(_) | Ty::Rigid(_) => match ctx.gen_map.get(&tail) {
            Some(&idx) => Some(idx),
            None if ctx.decl_args.is_some() => return Err(Unsupported::new("decl_type_var_unnamed", ctx.line)),
            None => None,
        },
        _ => return Err(Unsupported::new("malformed_record_row", ctx.line)),
    };
    Ok(QRow { fields, tail: qtail })
}

/// Qualify field `field` of constructor `ctor` at the type's qualified
/// arguments `args`, returning both the qualified field and its uninstantiated
/// scheme field type.
///
/// Seeds written in the field's declaration are reported at the constructor's
/// declaration (`CtorInfo.span`); written marks are held against
/// `ctx.must_finish`; unsupported forms in the field are reported at `ctx.line`.
pub fn declared_field_with_ty<'a>(
    ctor: CtorId,
    field: usize,
    args: &QArgs,
    ctx: &QualCtx<'a>,
    g: &mut Graph,
) -> Result<(QTy, &'a Ty), Unsupported> {
    let sc = ctx
        .t
        .ctor_schemes
        .get(ctor.index())
        .ok_or_else(|| Unsupported::new("missing_ctor_scheme", ctx.line))?;
    let field_ty = match &sc.ty {
        Ty::Fn(fields, _, _) => fields
            .get(field)
            .ok_or_else(|| Unsupported::new("missing_ctor_field", ctx.line))?,
        _ => return Err(Unsupported::new("missing_ctor_field", ctx.line)),
    };
    let wfield = ctx
        .t
        .written_ctors
        .get(ctor.index())
        .and_then(|fs| fs.get(field))
        .ok_or_else(|| Unsupported::new("missing_written_type", ctx.line))?;
    let ci = ctx.r.ctor(ctor);
    let ti = ctx.r.ty(ci.type_id);
    let empty_gen = HashMap::new();
    let mut field_ctx = QualCtx {
        r: ctx.r,
        t: ctx.t,
        gen_map: &empty_gen,
        must_finish: ctx.must_finish,
        source: ctx.r.modules[ti.module].source,
        span: ci.span,
        line: ctx.line,
        decl_args: Some(args),
    };
    let q = qualify_ty(field_ty, Some(wfield), &mut field_ctx, g)?;
    Ok((q, field_ty))
}

/// Qualify field `field` of constructor `ctor` at the type's qualified
/// arguments `args` (see [`declared_field_with_ty`]).
pub fn declared_field(
    ctor: CtorId,
    field: usize,
    args: &QArgs,
    ctx: &QualCtx<'_>,
    g: &mut Graph,
) -> Result<QTy, Unsupported> {
    Ok(declared_field_with_ty(ctor, field, args, ctx, g)?.0)
}

/// One place in the declaration of an effect operation that holds a type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpSlot {
    /// The operand at this index.
    Operand(usize),
    Result,
}

/// Qualify the type declared at `slot` of effect operation `op`, at the
/// arguments `args` for the variables of its scheme.
///
/// Seeds written in the type are reported where the type is written; written
/// marks are held against `ctx.must_finish`; unsupported forms are reported at
/// `ctx.line`.
pub fn declared_op_type(
    op: OpId,
    slot: OpSlot,
    args: &QArgs,
    ctx: &QualCtx<'_>,
    g: &mut Graph,
) -> Result<QTy, Unsupported> {
    let sc = ctx
        .t
        .op_schemes
        .get(op.index())
        .ok_or_else(|| Unsupported::new("missing_op_scheme", ctx.line))?;
    let Ty::Fn(params, ret, _) = &sc.ty else {
        return Err(Unsupported::new("malformed_op_scheme", ctx.line));
    };
    let (wparams, wret) = ctx
        .t
        .written_ops
        .get(op.index())
        .ok_or_else(|| Unsupported::new("missing_written_type", ctx.line))?;
    let oi = ctx.r.op(op);
    let (ty, written, span) = match slot {
        OpSlot::Operand(i) => match (params.get(i), wparams.get(i), oi.sig.params.get(i)) {
            (Some(ty), Some(written), Some((_, te))) => (ty, written, te.span()),
            _ => return Err(Unsupported::new("missing_op_operand", ctx.line)),
        },
        OpSlot::Result => (ret.as_ref(), wret, oi.sig.ret.span()),
    };
    let empty_gen = HashMap::new();
    let mut slot_ctx = QualCtx {
        r: ctx.r,
        t: ctx.t,
        gen_map: &empty_gen,
        must_finish: ctx.must_finish,
        source: ctx.r.modules[ctx.r.effect(oi.effect).module].source,
        span,
        line: ctx.line,
        decl_args: Some(args),
    };
    qualify_ty(ty, Some(written), &mut slot_ctx, g)
}
