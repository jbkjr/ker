//! Qualified types (`QTy`) mirroring final `Ty` shapes with one qualifier
//! node per function type occurrence, built from `Ty` and the written marks
//! recorded during inference (`Typed.written_*`).

use std::collections::{BTreeMap, HashMap, HashSet};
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

/// Substitution map from interface qualifier nodes to fresh copy nodes,
/// tracking the smallest substituted `QId` once as entries are inserted so
/// [`ERow::is_unchanged`] checks a row's watermark in O(1).
#[derive(Clone, Debug)]
pub struct SlotMap {
    map: HashMap<QId, QId>,
    min_key: u32,
}

impl Default for SlotMap {
    fn default() -> Self {
        Self::new()
    }
}

impl SlotMap {
    pub fn new() -> Self {
        Self { map: HashMap::new(), min_key: u32::MAX }
    }

    pub fn insert(&mut self, from: QId, to: QId) {
        self.min_key = self.min_key.min(from.0);
        self.map.insert(from, to);
    }

    pub fn contains_key(&self, q: &QId) -> bool {
        self.map.contains_key(q)
    }

    pub fn get(&self, q: &QId) -> Option<QId> {
        self.map.get(q).copied()
    }

    pub fn min_key(&self) -> u32 {
        self.min_key
    }
}

impl FromIterator<(QId, QId)> for SlotMap {
    fn from_iter<T: IntoIterator<Item = (QId, QId)>>(iter: T) -> Self {
        let mut out = Self::new();
        for (from, to) in iter {
            out.insert(from, to);
        }
        out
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
    pub fn collect_slots_from(
        &self,
        min_q: u32,
        dir: Dir,
        param_flow: &[Vec<ParamFlow>],
        out: &mut Vec<(QId, Dir)>,
    ) {
        for ft in self.fields.values() {
            ft.collect_slots_from(min_q, dir, param_flow, out);
        }
    }

    pub fn collect_slots(&self, dir: Dir, param_flow: &[Vec<ParamFlow>], out: &mut Vec<(QId, Dir)>) {
        self.collect_slots_from(0, dir, param_flow, out);
    }

    pub fn instantiate(
        &self,
        slot_map: &SlotMap,
        use_args: &UseArgs,
        owned_params: &[(u32, Kind)],
        line: usize,
        g: &mut Graph,
    ) -> Result<QRow, Unsupported> {
        let mut fields = BTreeMap::new();
        for (k, v) in &self.fields {
            fields.insert(k.clone(), v.instantiate(slot_map, use_args, owned_params, line, g)?);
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
/// and its open row variable parameter index if any. Nested `handle` bodies
/// prepend one label onto a shared outer `ERow` via `rest` without copying
/// the outer labels.
#[derive(Clone, Default, Eq)]
pub struct ERow {
    labels: Vec<ELabel>,
    tail: Option<u32>,
    rest: Option<Rc<ERow>>,
    /// Exclusive upper bound on `QId`s inside this row (`0` when empty,
    /// `u32::MAX` when unknown, or the graph watermark at `prepend`).
    max_qid: u32,
}

impl std::fmt::Debug for ERow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        struct Labels<'a>(&'a ERow);
        impl std::fmt::Debug for Labels<'_> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_list().entries(self.0.iter_labels()).finish()
            }
        }
        f.debug_struct("ERow")
            .field("labels", &Labels(self))
            .field("tail", &self.tail)
            .finish()
    }
}

impl PartialEq for ERow {
    fn eq(&self, other: &Self) -> bool {
        self.tail == other.tail
            && self.len() == other.len()
            && self.iter_labels().eq(other.iter_labels())
    }
}

impl Drop for ERow {
    fn drop(&mut self) {
        let mut cur = self.rest.take();
        while let Some(rc) = cur {
            cur = Rc::try_unwrap(rc).ok().and_then(|mut row| row.rest.take());
        }
    }
}

/// Innermost-first iterator over the labels of an [`ERow`], following shared
/// `rest` links iteratively.
pub struct ERowIter<'a> {
    cur: Option<&'a ERow>,
    idx: usize,
}

impl<'a> Iterator for ERowIter<'a> {
    type Item = &'a ELabel;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let row = self.cur?;
            if self.idx < row.labels.len() {
                let item = &row.labels[self.idx];
                self.idx += 1;
                return Some(item);
            }
            self.cur = row.rest.as_deref();
            self.idx = 0;
        }
    }
}

impl ERow {
    /// Build a flat effect row from `labels` and `tail`.
    pub fn new(labels: Vec<ELabel>, tail: Option<u32>) -> Self {
        let max_qid = if labels.is_empty() { 0 } else { u32::MAX };
        Self { labels, tail, rest: None, max_qid }
    }

    /// Build a flat effect row whose `QId`s all lie strictly below `watermark`.
    pub(crate) fn with_watermark(labels: Vec<ELabel>, tail: Option<u32>, watermark: u32) -> Self {
        let max_qid = if labels.is_empty() { 0 } else { watermark };
        Self { labels, tail, rest: None, max_qid }
    }

    /// Prepend one `label` onto `outer` without copying `outer`'s labels.
    /// `watermark` is an exclusive upper bound on every `QId` in `label` and `outer`.
    pub fn prepend(label: ELabel, outer: Rc<ERow>, watermark: u32) -> Rc<ERow> {
        let tail = outer.tail;
        let rest = if outer.is_empty() { None } else { Some(outer) };
        Rc::new(Self { labels: vec![label], tail, rest, max_qid: watermark })
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty() && self.rest.as_ref().is_none_or(|r| r.is_empty())
    }

    pub fn len(&self) -> usize {
        let mut total = 0;
        let mut cur = Some(self);
        while let Some(r) = cur {
            total += r.labels.len();
            cur = r.rest.as_deref();
        }
        total
    }

    pub fn tail(&self) -> Option<u32> {
        self.tail
    }

    pub fn iter_labels(&self) -> ERowIter<'_> {
        ERowIter { cur: Some(self), idx: 0 }
    }

    /// True when `instantiate` cannot change any node, parameter, or tail in `self`.
    pub fn is_unchanged(
        &self,
        slot_map: &SlotMap,
        use_args: &UseArgs,
        owned_params: &[(u32, Kind)],
    ) -> bool {
        !self.tail.is_some_and(|i| use_args.rows.contains_key(&i))
            && owned_params.is_empty()
            && use_args.nodes.is_empty()
            && use_args.tys.is_empty()
            && (self.max_qid == 0
                || (self.max_qid < u32::MAX && self.max_qid <= slot_map.min_key()))
    }

    /// Collect all qualifier slots inside the row's label arguments in order,
    /// always with `Dir::Both` (given and taken), skipping any segment whose
    /// `QId`s all lie strictly below `min_q`.
    pub fn collect_slots_from(
        &self,
        min_q: u32,
        param_flow: &[Vec<ParamFlow>],
        out: &mut Vec<(QId, Dir)>,
    ) {
        let mut cur = Some(self);
        while let Some(row) = cur {
            if row.max_qid <= min_q {
                break;
            }
            for label in &row.labels {
                for arg in label.args.nodes.iter() {
                    arg.collect_slots_from(min_q, Dir::Both, param_flow, out);
                }
            }
            cur = row.rest.as_deref();
        }
    }

    /// Collect all qualifier slots inside the row's label arguments in order,
    /// always with `Dir::Both` (given and taken).
    pub fn collect_slots(&self, param_flow: &[Vec<ParamFlow>], out: &mut Vec<(QId, Dir)>) {
        self.collect_slots_from(0, param_flow, out);
    }

    /// Instantiate each label's arguments and splice an owned tail variable
    /// from `use_args.rows` behind the row's own labels, in order.
    pub fn instantiate(
        &self,
        slot_map: &SlotMap,
        use_args: &UseArgs,
        owned_params: &[(u32, Kind)],
        line: usize,
        g: &mut Graph,
    ) -> Result<ERow, Unsupported> {
        let mut labels = Vec::with_capacity(self.len());
        for label in self.iter_labels() {
            labels.push(ELabel {
                effect: label.effect,
                args: label.args.instantiate(slot_map, use_args, owned_params, line, g)?,
            });
        }
        let tail = match self.tail {
            None => None,
            Some(i) => {
                if let Some(extra) = use_args.rows.get(&i) {
                    labels.extend(extra.iter_labels().cloned());
                    extra.tail
                } else if owned_params.iter().any(|&(idx, k)| idx == i && k == Kind::EffectRow) {
                    return Err(Unsupported::new("missing_inst_arg", line));
                } else {
                    Some(i)
                }
            }
        };
        Ok(ERow::new(labels, tail))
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
    pub fn collect_slots_from(
        &self,
        min_q: u32,
        dir: Dir,
        param_flow: &[Vec<ParamFlow>],
        out: &mut Vec<(QId, Dir)>,
    ) {
        match self {
            QArg::Ty(t) => t.collect_slots_from(min_q, dir, param_flow, out),
            QArg::EffectRow(q, row) => {
                out.push((*q, dir));
                row.collect_slots_from(min_q, param_flow, out);
            }
            QArg::RecordRow(row) => row.collect_slots_from(min_q, dir, param_flow, out),
        }
    }

    /// Collect every qualifier slot occurring in `self` with flow direction
    /// `dir`. Label arguments carried inside an effect-row argument are always
    /// collected with `Dir::Both`.
    pub fn collect_slots(&self, dir: Dir, param_flow: &[Vec<ParamFlow>], out: &mut Vec<(QId, Dir)>) {
        self.collect_slots_from(0, dir, param_flow, out);
    }
}

/// Type arguments: a shared slice of nodes for each, and the recorded type
/// identity each was read from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QArgs {
    pub nodes: Rc<[QArg]>,
    /// `QualCtx::recorded` of each argument. In the type of a named handler the
    /// last entry is the instance, which has no node. The value `resume` has none.
    pub tys: Rc<[Ty]>,
}

impl Default for QArgs {
    fn default() -> Self {
        Self { nodes: Rc::from([]), tys: Rc::from([]) }
    }
}

impl QArgs {
    /// Instantiate each node, and the identities with [`instantiate_tys`].
    pub fn instantiate(
        &self,
        slot_map: &SlotMap,
        use_args: &UseArgs,
        owned_params: &[(u32, Kind)],
        line: usize,
        g: &mut Graph,
    ) -> Result<QArgs, Unsupported> {
        let nodes = self
            .nodes
            .iter()
            .map(|a| match a {
                QArg::Ty(t) => Ok(QArg::Ty(t.instantiate(slot_map, use_args, owned_params, line, g)?)),
                QArg::EffectRow(q, row) => Ok(QArg::EffectRow(
                    slot_map.get(q).unwrap_or(*q),
                    if row.is_unchanged(slot_map, use_args, owned_params) {
                        Rc::clone(row)
                    } else {
                        Rc::new(row.instantiate(slot_map, use_args, owned_params, line, g)?)
                    },
                )),
                QArg::RecordRow(row) => Ok(QArg::RecordRow(row.instantiate(
                    slot_map,
                    use_args,
                    owned_params,
                    line,
                    g,
                )?)),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let tys = instantiate_tys(&self.tys, use_args);
        Ok(QArgs { nodes: Rc::from(nodes), tys })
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

/// Type parameter node carrying its quantified index (`Gen(idx)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParamNode(u32);

impl ParamNode {
    pub fn index(self) -> u32 {
        self.0
    }
}

/// Qualified function type node `(params) -> ret ! own` with its effect row.
#[derive(Debug, PartialEq, Eq)]
pub struct FnNode {
    params: Vec<QTy>,
    ret: QTy,
    own: QId,
    row: Rc<ERow>,
}

impl FnNode {
    pub fn params(&self) -> &[QTy] {
        &self.params
    }

    pub fn ret(&self) -> &QTy {
        &self.ret
    }

    pub fn own(&self) -> QId {
        self.own
    }

    pub fn row(&self) -> &Rc<ERow> {
        &self.row
    }
}

/// Qualified tuple node `(T0, T1, ...)`.
#[derive(Debug, PartialEq, Eq)]
pub struct TupleNode(Vec<QTy>);

impl TupleNode {
    pub fn items(&self) -> &[QTy] {
        &self.0
    }
}

/// Qualified array node `Array[T]`.
#[derive(Debug, PartialEq, Eq)]
pub struct ArrayNode(QTy);

impl ArrayNode {
    pub fn elem(&self) -> &QTy {
        &self.0
    }
}

/// Qualified named-constructor node (`Adt`, `Tensor`, `DynFin`, `Cont`, `Cap`).
#[derive(Debug, PartialEq, Eq)]
pub struct ConNode {
    con: TyCon,
    args: QArgs,
}

impl ConNode {
    pub fn con(&self) -> TyCon {
        self.con
    }

    pub fn args(&self) -> &QArgs {
        &self.args
    }
}

/// Qualified structural record node `{ f: T, ... [| s] }`.
#[derive(Debug, PartialEq, Eq)]
pub struct RecordNode(QRow);

impl RecordNode {
    pub fn row(&self) -> &QRow {
        &self.0
    }
}

/// Qualified mirror of a zonked [`Ty`].
///
/// Function type occurrences always carry their own [`QId`] allocated per
/// source occurrence, never keyed by inference unification variables. Every
/// non-`Plain` variant wraps an immutable node struct with private fields
/// (shared behind [`Rc`] for compound nodes), so code outside this module can
/// construct nodes only through [`QTy::param`], [`QTy::fn_ty`], [`QTy::tuple`],
/// [`QTy::array`], [`QTy::record`], and [`QTy::con`], and cloning allocates
/// nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QTy {
    /// A type with no qualifier slot: no function type, no type parameter, and
    /// no named type anywhere inside it (a scalar, a compound of such parts, or
    /// a value that never arrives). The pass keeps no shape for `Plain`.
    Plain,
    /// Quantified type parameter (`Gen(idx)`) inside a generic body or summary.
    Param(ParamNode),
    /// Function type `(params) -> ret ! own` with its effect row.
    Fn(Rc<FnNode>),
    /// Tuple `(T0, T1, ...)`.
    Tuple(Rc<TupleNode>),
    /// Immutable array `Array[T]`.
    Array(Rc<ArrayNode>),
    /// User-defined type (`Adt(id)`), built-in parametric type (`Tensor`,
    /// `DynFin`), continuation (`Cont`, whose one argument is the type of
    /// `resume` as a function), or named handler of an effect (`Cap(id)`).
    Con(Rc<ConNode>),
    /// Structural record `{ f: T, ... [| s] }`.
    Record(Rc<RecordNode>),
}

impl QTy {
    /// Build a quantified type parameter node `Param(idx)`. Never collapses to
    /// `Plain`; this is the one place a `Param` node is constructed.
    pub fn param(idx: u32, _g: &mut Graph) -> QTy {
        QTy::Param(ParamNode(idx))
    }

    /// Build a shared function type node `(params) -> ret ! own` with effect
    /// row `row`, taking the qualifier `own` already allocated for it. Never
    /// collapses to `Plain`; this is the one place a `Fn` node is constructed.
    pub fn fn_ty(params: Vec<QTy>, ret: QTy, own: QId, row: Rc<ERow>) -> QTy {
        QTy::Fn(Rc::new(FnNode { params, ret, own, row }))
    }

    /// Build a shared tuple node from `items`, or return `QTy::Plain` when
    /// every item is `QTy::Plain` (including an empty slice). This is the one
    /// place a `Tuple` node is constructed.
    pub fn tuple(items: Vec<QTy>, _g: &mut Graph) -> QTy {
        if items.iter().all(|t| matches!(t, QTy::Plain)) {
            return QTy::Plain;
        }
        QTy::Tuple(Rc::new(TupleNode(items)))
    }

    /// Build a shared array node for element `elem`, or return `QTy::Plain`
    /// when `elem` is `QTy::Plain`. This is the one place an `Array` node is
    /// constructed.
    pub fn array(elem: QTy, _g: &mut Graph) -> QTy {
        if matches!(elem, QTy::Plain) {
            return QTy::Plain;
        }
        QTy::Array(Rc::new(ArrayNode(elem)))
    }

    /// Build a shared record node for `row`, or return `QTy::Plain` when `row`
    /// is closed (`row.tail.is_none()`) and every field is `QTy::Plain`. This
    /// is the one place a `Record` node is constructed.
    pub fn record(row: QRow, _g: &mut Graph) -> QTy {
        if row.tail.is_none() && row.fields.values().all(|t| matches!(t, QTy::Plain)) {
            return QTy::Plain;
        }
        QTy::Record(Rc::new(RecordNode(row)))
    }

    /// Build a shared named-constructor node for `con` and `args`. Named types
    /// never collapse to `Plain`; this is the one place a `Con` node is
    /// constructed.
    pub fn con(con: TyCon, args: QArgs, _g: &mut Graph) -> QTy {
        QTy::Con(Rc::new(ConNode { con, args }))
    }

    fn build_tuple<E>(
        len: usize,
        g: &mut Graph,
        mut elem: impl FnMut(usize, &mut Graph) -> Result<QTy, E>,
    ) -> Result<QTy, E> {
        let mut out: Option<Vec<QTy>> = None;
        for i in 0..len {
            let q = elem(i, g)?;
            if let Some(ref mut v) = out {
                v.push(q);
            } else if !matches!(q, QTy::Plain) {
                let mut v = Vec::with_capacity(len);
                v.resize(i, QTy::Plain);
                v.push(q);
                out = Some(v);
            }
        }
        // `Vec::new()` allocates nothing and passes through `QTy::tuple`'s collapse check.
        Ok(QTy::tuple(out.unwrap_or_default(), g))
    }

    /// Collect every [`QId`] occurring in `self` together with its flow
    /// direction, skipping `ERow` chains whose `QId`s all lie strictly below `min_q`.
    pub fn collect_slots_from(
        &self,
        min_q: u32,
        dir: Dir,
        param_flow: &[Vec<ParamFlow>],
        out: &mut Vec<(QId, Dir)>,
    ) {
        match self {
            QTy::Plain | QTy::Param(_) => {}
            QTy::Fn(f) => {
                let pdir = dir.flip();
                for p in f.params() {
                    p.collect_slots_from(min_q, pdir, param_flow, out);
                }
                f.ret().collect_slots_from(min_q, dir, param_flow, out);
                f.row().collect_slots_from(min_q, param_flow, out);
                out.push((f.own(), dir));
            }
            QTy::Tuple(t) => {
                for it in t.items() {
                    it.collect_slots_from(min_q, dir, param_flow, out);
                }
            }
            QTy::Array(a) => a.elem().collect_slots_from(min_q, dir, param_flow, out),
            QTy::Con(c) => {
                for (i, arg) in c.args().nodes.iter().enumerate() {
                    let arg_dir = dir.combine(con_param_dir(c.con(), i, param_flow));
                    arg.collect_slots_from(min_q, arg_dir, param_flow, out);
                }
            }
            QTy::Record(r) => r.row().collect_slots_from(min_q, dir, param_flow, out),
        }
    }

    /// Collect every [`QId`] occurring in `self` together with its flow
    /// direction, in a deterministic structural order.
    pub fn collect_slots(&self, dir: Dir, param_flow: &[Vec<ParamFlow>], out: &mut Vec<(QId, Dir)>) {
        self.collect_slots_from(0, dir, param_flow, out);
    }

    /// Replace every `QId` using `slot_map` (allocating fresh qualifiers for a
    /// summary's interface), every `Param(i)` present in `use_args`, and every
    /// record tail present in `use_args` (leaving any outer parameter not owned
    /// by `owned_params` untouched). Returns an error if an owned `Kind::Type`
    /// or `Kind::RecordRow` parameter has no argument in `use_args`.
    pub fn instantiate(
        &self,
        slot_map: &SlotMap,
        use_args: &UseArgs,
        owned_params: &[(u32, Kind)],
        line: usize,
        g: &mut Graph,
    ) -> Result<QTy, Unsupported> {
        Ok(match self {
            QTy::Plain => QTy::Plain,
            QTy::Param(p) => {
                let i = p.index();
                if let Some(arg) = use_args.nodes.get(&i) {
                    match arg {
                        QArg::Ty(qt) => qt.clone(),
                        _ => return Err(Unsupported::new("type_param_arg_mismatch", line)),
                    }
                } else if owned_params.iter().any(|&(idx, k)| idx == i && k == Kind::Type) {
                    return Err(Unsupported::new("missing_type_param_arg", line));
                } else {
                    QTy::param(i, g)
                }
            }
            QTy::Fn(f) => QTy::fn_ty(
                f.params()
                    .iter()
                    .map(|p| p.instantiate(slot_map, use_args, owned_params, line, g))
                    .collect::<Result<Vec<_>, _>>()?,
                f.ret().instantiate(slot_map, use_args, owned_params, line, g)?,
                slot_map.get(&f.own()).unwrap_or(f.own()),
                if f.row().is_unchanged(slot_map, use_args, owned_params) {
                    Rc::clone(f.row())
                } else {
                    Rc::new(f.row().instantiate(slot_map, use_args, owned_params, line, g)?)
                },
            ),
            QTy::Tuple(t) => QTy::build_tuple(t.items().len(), g, |i, g| {
                t.items()[i].instantiate(slot_map, use_args, owned_params, line, g)
            })?,
            QTy::Array(a) => {
                let e = a.elem().instantiate(slot_map, use_args, owned_params, line, g)?;
                QTy::array(e, g)
            }
            QTy::Con(c) => {
                let a = c.args().instantiate(slot_map, use_args, owned_params, line, g)?;
                QTy::con(c.con(), a, g)
            }
            QTy::Record(r) => {
                let row = r.row().instantiate(slot_map, use_args, owned_params, line, g)?;
                QTy::record(row, g)
            }
        })
    }

    /// Whether a function type or an effect-row argument appears in `self`.
    /// An open record row answers for its named fields only; its tail may
    /// bring more.
    pub fn contains_fn(&self) -> bool {
        match self {
            QTy::Plain | QTy::Param(_) => false,
            QTy::Fn(_) => true,
            QTy::Tuple(t) => t.items().iter().any(QTy::contains_fn),
            QTy::Array(a) => a.elem().contains_fn(),
            QTy::Con(c) => c.args().nodes.iter().any(|a| match a {
                QArg::Ty(t) => t.contains_fn(),
                QArg::EffectRow(_, _) => true,
                QArg::RecordRow(row) => row.contains_fn(),
            }),
            QTy::Record(r) => r.row().contains_fn(),
        }
    }

    /// Whether `self` contains no `Fn`, `Param`, or non-plain qualifier argument.
    pub fn is_plain(&self) -> bool {
        match self {
            QTy::Plain => true,
            QTy::Param(_) | QTy::Fn(_) => false,
            QTy::Tuple(t) => t.items().iter().all(QTy::is_plain),
            QTy::Array(a) => a.elem().is_plain(),
            QTy::Con(c) => c.args().nodes.iter().all(|a| match a {
                QArg::Ty(t) => t.is_plain(),
                QArg::EffectRow(_, _) => false,
                QArg::RecordRow(row) => row.is_plain(),
            }),
            QTy::Record(r) => r.row().is_plain(),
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
    /// Whether the written type or row being qualified comes from a separate
    /// declaration than the settled type (an impl method's own signature against
    /// its trait's declared signature, including every nested row within it).
    pub from_two_decls: bool,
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

/// Canonical identity of an effect label: its unique resolved label base
/// (`EffectInfo.label`, or a special label name) together with whether it is
/// instanced (`E@s`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct EffectKey<'a> {
    base: &'a str,
    instanced: bool,
}

fn effect_key(raw: &str) -> EffectKey<'_> {
    let (base, instanced) = label_base(raw);
    EffectKey { base, instanced }
}

/// Settled positions sharing one `(EffectKey, erased arguments)` key, in row
/// order, with the cursor of the next position to check.
enum LabelSlots {
    One(usize),
    Many { positions: Vec<usize>, next: usize },
}

impl LabelSlots {
    fn push(&mut self, pos: usize) {
        match self {
            LabelSlots::One(first) => {
                *self = LabelSlots::Many { positions: vec![*first, pos], next: 0 };
            }
            LabelSlots::Many { positions, .. } => positions.push(pos),
        }
    }

    fn has_multiple(&self) -> bool {
        matches!(self, LabelSlots::Many { .. })
    }

    fn take_next(&mut self, paired: &[Option<&[WrittenArg]>]) -> Option<usize> {
        match self {
            LabelSlots::One(pos) => paired[*pos].is_none().then_some(*pos),
            LabelSlots::Many { positions, next } => {
                while *next < positions.len() && paired[positions[*next]].is_some() {
                    *next += 1;
                }
                let pos = *positions.get(*next)?;
                *next += 1;
                Some(pos)
            }
        }
    }
}

enum KeyMiss {
    HasInfer,
    Invalid,
}

/// Compute the erased argument key of `wargs` for O(1) lookup, returning
/// `Err(KeyMiss::HasInfer)` when a `_` placeholder requires scanning the
/// effect's bucket, or `Err(KeyMiss::Invalid)` on an error or malformed type.
fn written_args_key(ctx: &QualCtx<'_>, wargs: &[WrittenArg]) -> Result<Vec<Ty>, KeyMiss> {
    let mut out = Vec::with_capacity(wargs.len());
    let mut has_infer = false;
    for wa in wargs {
        match written_arg_key(ctx, wa) {
            Ok(t) => out.push(t),
            Err(KeyMiss::HasInfer) => has_infer = true,
            Err(KeyMiss::Invalid) => return Err(KeyMiss::Invalid),
        }
    }
    if has_infer {
        Err(KeyMiss::HasInfer)
    } else {
        Ok(out)
    }
}

fn written_arg_key(ctx: &QualCtx<'_>, warg: &WrittenArg) -> Result<Ty, KeyMiss> {
    match warg {
        WrittenArg::Ty(wty) => written_ty_key(ctx, wty),
        WrittenArg::Row(wt) => {
            let zw = zonk_ty(ctx.t, wt);
            if zw.has_error() {
                Err(KeyMiss::Invalid)
            } else {
                Ok(ctx.recorded(&zw))
            }
        }
    }
}

fn written_ty_key(ctx: &QualCtx<'_>, wty: &WrittenTy) -> Result<Ty, KeyMiss> {
    match wty {
        WrittenTy::Var(wt) | WrittenTy::Opaque(wt) => {
            let zw = zonk_ty(ctx.t, wt);
            if zw.has_error() {
                Err(KeyMiss::Invalid)
            } else {
                Ok(ctx.recorded(&zw))
            }
        }
        WrittenTy::Infer => Err(KeyMiss::HasInfer),
        w if is_written_unit(w) => Ok(Ty::unit()),
        WrittenTy::Tuple(ws) => {
            let mut out = Vec::with_capacity(ws.len());
            let mut has_infer = false;
            for w in ws {
                match written_ty_key(ctx, w) {
                    Ok(t) => out.push(t),
                    Err(KeyMiss::HasInfer) => has_infer = true,
                    Err(KeyMiss::Invalid) => return Err(KeyMiss::Invalid),
                }
            }
            if has_infer {
                Err(KeyMiss::HasInfer)
            } else {
                Ok(Ty::Tuple(out))
            }
        }
        WrittenTy::Con(wc, wargs) => Ok(Ty::Con(*wc, written_args_key(ctx, wargs)?)),
        WrittenTy::Fn { params, ret, .. } => {
            let mut ps = Vec::with_capacity(params.len());
            let mut has_infer = false;
            for p in params {
                match written_ty_key(ctx, p) {
                    Ok(t) => ps.push(t),
                    Err(KeyMiss::HasInfer) => has_infer = true,
                    Err(KeyMiss::Invalid) => return Err(KeyMiss::Invalid),
                }
            }
            let rt = match written_ty_key(ctx, ret) {
                Ok(t) => t,
                Err(KeyMiss::HasInfer) => return Err(KeyMiss::HasInfer),
                Err(KeyMiss::Invalid) => return Err(KeyMiss::Invalid),
            };
            if has_infer {
                Err(KeyMiss::HasInfer)
            } else {
                Ok(Ty::Fn(ps, Box::new(rt), Box::new(Ty::RowEmpty)))
            }
        }
        WrittenTy::Record { fields, rest } => {
            let mut seen: HashSet<String> = HashSet::with_capacity(fields.len());
            let mut rlabels: Vec<(String, Vec<Ty>)> = Vec::with_capacity(fields.len());
            let mut has_infer = false;
            for (name, wft) in fields {
                let key = field_label(name);
                if !seen.insert(key.clone()) {
                    return Err(KeyMiss::Invalid);
                }
                match written_ty_key(ctx, wft) {
                    Ok(t) => rlabels.push((key, vec![t])),
                    Err(KeyMiss::HasInfer) => has_infer = true,
                    Err(KeyMiss::Invalid) => return Err(KeyMiss::Invalid),
                }
            }
            let tail = match rest {
                None => Ty::RowEmpty,
                Some(wrest) => {
                    let zw = zonk_ty(ctx.t, wrest);
                    if zw.has_error() {
                        return Err(KeyMiss::Invalid);
                    }
                    ctx.recorded(&zw)
                }
            };
            if has_infer {
                Err(KeyMiss::HasInfer)
            } else {
                Ok(identity(&Ty::Record(Box::new(Ty::row(rlabels, tail)))))
            }
        }
    }
}

/// Pair each written label of `wr` with a settled label of `(labels, tail)` by
/// effect identity and erased argument types, returning for each settled label
/// the written arguments that supply its marks (or `None` when unpaired).
///
/// - Each written label pairs in written order with the first matching settled
///   label not yet paired.
/// - When `from_two_decls` is true (an impl method's signature against its
///   trait's), any written label matching more than one settled label is
///   refused.
/// - Settled labels left unpaired are allowed only when `wr` is open or on an
///   impl method's own row (`is_impl_own`).
/// - On an impl method's own row (`is_impl_own`), an open written tail must
///   match the settled tail's identity, a closed written row may drop an open
///   tail, and `_` placeholders are refused.
fn pair_written_row<'w>(
    ctx: &QualCtx<'_>,
    labels: &[(String, Vec<Ty>)],
    tail: &Ty,
    wr: &'w WrittenRow,
    from_two_decls: bool,
    is_impl_own: bool,
    budget: &super::graph::Budget,
) -> Option<Vec<Option<&'w [WrittenArg]>>> {
    if is_impl_own {
        if let Some(wtail) = &wr.tail {
            let ztail = zonk_ty(ctx.t, wtail);
            if ztail.has_error() || ctx.recorded(&ztail) != ctx.recorded(tail) {
                return None;
            }
        }
    }

    let allow_unpaired = is_impl_own || wr.tail.is_some();
    if !allow_unpaired && wr.labels.len() != labels.len() {
        return None;
    }

    let mut paired: Vec<Option<&'w [WrittenArg]>> = vec![None; labels.len()];
    if wr.labels.is_empty() {
        return Some(paired);
    }

    let mut index: HashMap<(EffectKey<'_>, Vec<Ty>), LabelSlots> =
        HashMap::with_capacity(labels.len());
    let mut valid_labels = vec![false; labels.len()];
    for (i, (l, args)) in labels.iter().enumerate() {
        let mut erased = Vec::with_capacity(args.len());
        let mut valid = true;
        for a in args {
            if a.has_error() {
                valid = false;
                break;
            }
            erased.push(ctx.recorded(a));
        }
        if !valid {
            continue;
        }
        valid_labels[i] = true;
        let key = (effect_key(l), erased);
        match index.get_mut(&key) {
            Some(slots) => slots.push(i),
            None => {
                index.insert(key, LabelSlots::One(i));
            }
        }
    }

    let mut by_effect: Option<HashMap<EffectKey<'_>, Vec<usize>>> = None;

    for (wl, wargs) in &wr.labels {
        let wkey = effect_key(wl);
        let pos = match written_args_key(ctx, wargs) {
            Err(KeyMiss::Invalid) => return None,
            Ok(key_args) => {
                let slots = index.get_mut(&(wkey, key_args))?;
                if from_two_decls && slots.has_multiple() {
                    return None;
                }
                slots.take_next(&paired)?
            }
            Err(KeyMiss::HasInfer) => {
                if is_impl_own {
                    return None;
                }
                let eff_map = by_effect.get_or_insert_with(|| {
                    let mut m: HashMap<EffectKey<'_>, Vec<usize>> = HashMap::new();
                    for (i, (l, _)) in labels.iter().enumerate() {
                        m.entry(effect_key(l)).or_default().push(i);
                    }
                    m
                });
                let candidates = eff_map.get(&wkey)?;
                let mut total_matches = 0usize;
                let mut first_unpaired: Option<usize> = None;
                for &i in candidates {
                    if !budget.step() {
                        return None;
                    }
                    if !from_two_decls && paired[i].is_some() {
                        continue;
                    }
                    if !valid_labels[i] {
                        continue;
                    }
                    let (_, args) = &labels[i];
                    if args.len() != wargs.len() {
                        continue;
                    }
                    if args
                        .iter()
                        .zip(wargs)
                        .all(|(a, wa)| written_arg_matches_ty(ctx, a, wa, budget))
                    {
                        total_matches += 1;
                        if first_unpaired.is_none() && paired[i].is_none() {
                            first_unpaired = Some(i);
                        }
                        if from_two_decls && total_matches > 1 {
                            return None;
                        }
                        if !from_two_decls && first_unpaired.is_some() {
                            break;
                        }
                    } else if budget.over_limit() {
                        return None;
                    }
                }
                first_unpaired?
            }
        };
        paired[pos] = Some(wargs.as_slice());
    }

    if !allow_unpaired && paired.iter().any(Option::is_none) {
        return None;
    }

    Some(paired)
}

fn is_written_unit(wty: &WrittenTy) -> bool {
    matches!(wty, WrittenTy::Con(TyCon::Unit, _))
        || matches!(wty, WrittenTy::Tuple(ws) if ws.is_empty())
}

fn is_ty_unit(ty: &Ty) -> bool {
    matches!(ty, Ty::Con(TyCon::Unit, _)) || matches!(ty, Ty::Tuple(ts) if ts.is_empty())
}

fn written_row_has_mark(wr: &WrittenRow) -> bool {
    wr.labels.iter().any(|(_, args)| args.iter().any(written_arg_has_mark))
}

fn written_arg_has_mark(arg: &WrittenArg) -> bool {
    match arg {
        WrittenArg::Ty(wt) => written_ty_has_mark(wt),
        WrittenArg::Row(_) => false,
    }
}

fn written_ty_has_mark(wt: &WrittenTy) -> bool {
    match wt {
        WrittenTy::Var(_) | WrittenTy::Infer | WrittenTy::Opaque(_) => false,
        WrittenTy::Tuple(items) => items.iter().any(written_ty_has_mark),
        WrittenTy::Fn { params, ret, is_total, row } => {
            !matches!(classify_written_mark(*is_total, row.as_ref(), false), Ok(m) if !m.must_finish)
                || params.iter().any(written_ty_has_mark)
                || written_ty_has_mark(ret)
                || row.as_ref().is_some_and(written_row_has_mark)
        }
        WrittenTy::Record { fields, .. } => fields.iter().any(|(_, f)| written_ty_has_mark(f)),
        WrittenTy::Con(_, args) => args.iter().any(written_arg_has_mark),
    }
}

/// Read an effect row into its unnamed labels with arguments and its row
/// variable.
///
/// Drops the labels that a written row does not list: `Foreign~unsync` and the
/// captured `var` effect, which nobody writes, and `Diverge`, which can be
/// written but is kept apart (`WrittenRow::has_diverge`). Labels without
/// arguments and instanced labels of named handlers are skipped; when
/// `ctx.from_two_decls` is set, an instanced label whose paired written
/// arguments carry a must-finish mark reports `instanced_label_mark`.
///
/// When `written` is given, pairs each written label with a settled label by
/// effect identity and erased argument types (`pair_written_row`) before
/// reading marks onto paired labels only; unpaired settled labels are read
/// without marks. In a declaration read without a body the row's variable
/// brings the labels and the variable of the row it stands for
/// (`decl_effect_row`).
pub fn qualify_effect_row(
    row: &Ty,
    written: Option<&WrittenRow>,
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<ERow, Unsupported> {
    qualify_effect_row_inner(row, written, false, ctx, g)
}

/// Qualify an impl method's own effect row against its trait's settled row.
///
/// Refuses any `_` placeholder of type or row kind in `row_expr`, pairs
/// written labels by effect identity and erased argument types, allows the
/// impl to omit any subset of the trait's labels or close its open tail, and
/// refuses any written label matching more than one settled label.
pub fn qualify_impl_effect_row(
    row: &Ty,
    written: Option<&WrittenRow>,
    row_expr: Option<&RowExpr>,
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<ERow, Unsupported> {
    if written.is_some() && row_expr.is_some_and(row_expr_has_infer) {
        return Err(Unsupported::new("written_shape_mismatch", ctx.line));
    }
    qualify_effect_row_inner(row, written, true, ctx, g)
}

fn qualify_effect_row_inner(
    row: &Ty,
    written: Option<&WrittenRow>,
    is_impl_own: bool,
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<ERow, Unsupported> {
    let zrow = zonk_ty(ctx.t, row);
    let (labels, tail) = non_ignored_row_parts(ctx.r, &zrow);

    let paired = match written {
        None => None,
        Some(wr) => {
            match pair_written_row(
                ctx,
                &labels,
                &tail,
                wr,
                ctx.from_two_decls,
                is_impl_own,
                g.budget(),
            ) {
                Some(p) => Some(p),
                None if g.over_limit() => return Err(Unsupported::new("too_large", 1)),
                None => return Err(Unsupported::new("written_shape_mismatch", ctx.line)),
            }
        }
    };

    let mut elabels = Vec::new();
    for (idx, (l, args)) in labels.iter().enumerate() {
        if args.is_empty() {
            continue;
        }
        let marks = paired.as_ref().and_then(|p| p[idx]);
        if label_base(l).1 {
            if ctx.from_two_decls && marks.is_some_and(|ws| ws.iter().any(written_arg_has_mark)) {
                return Err(Unsupported::new("instanced_label_mark", ctx.line));
            }
            continue;
        }
        let Some(effect) = ctx.r.effect_by_label(l) else {
            return Err(Unsupported::new("unknown_effect_label", ctx.line));
        };
        let param_kinds = &ctx.r.effect(effect).param_kinds;
        let qargs = qualify_args(ArgsOf::Label, args, param_kinds, marks, ctx, g)?;
        elabels.push(ELabel { effect, args: qargs });
    }

    let qtail = match tail {
        Ty::RowEmpty => None,
        Ty::Error => return Err(Unsupported::new("error_type", ctx.line)),
        Ty::Gen(_) | Ty::Var(_) | Ty::Rigid(_) if ctx.decl_args.is_some() => {
            let (_, brought) = ctx.decl_effect_row(&tail)?;
            elabels.extend(brought.iter_labels().cloned());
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

    Ok(ERow::with_watermark(elabels, qtail, g.len()))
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

/// Charge one budget unit per node of `ty`, stopping immediately when the
/// budget is spent.
fn pay_ty_nodes(ty: &Ty, budget: &super::graph::Budget) -> bool {
    if !budget.step() {
        return false;
    }
    match ty {
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => true,
        Ty::Con(_, args) | Ty::Tuple(args) => args.iter().all(|a| pay_ty_nodes(a, budget)),
        Ty::Fn(ps, r, e) => {
            ps.iter().all(|p| pay_ty_nodes(p, budget))
                && pay_ty_nodes(r, budget)
                && pay_ty_nodes(e, budget)
        }
        Ty::Record(r) => pay_ty_nodes(r, budget),
        Ty::RowExt(_, args, rest) => {
            args.iter().all(|a| pay_ty_nodes(a, budget)) && pay_ty_nodes(rest, budget)
        }
    }
}

/// Resolve `ty` through `Typed.subst`, paying one budget unit per variable
/// binding followed and per resolved type node before visiting it. Returns
/// `None` when `budget` is spent.
fn zonk_ty_budgeted(t: &Typed, ty: &Ty, budget: &super::graph::Budget) -> Option<Ty> {
    fn go(
        t: &Typed,
        ty: &Ty,
        node_cap: &mut usize,
        depth: usize,
        budget: &super::graph::Budget,
    ) -> Option<Result<Ty, ()>> {
        let mut cur = ty;
        while let Ty::Var(v) = cur {
            match t.subst.binding(*v) {
                Some(b) => {
                    if !budget.step() {
                        return None;
                    }
                    cur = b;
                }
                None => break,
            }
        }
        if !budget.step() {
            return None;
        }
        if *node_cap == 0 || depth > crate::types::MAX_TYPE_DEPTH {
            return Some(Err(()));
        }
        *node_cap -= 1;
        let d = depth + 1;
        let out = match cur {
            Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => cur.clone(),
            Ty::Con(c, a) => {
                let mut args = Vec::with_capacity(a.len());
                for x in a {
                    match go(t, x, node_cap, d, budget)? {
                        Ok(zx) => args.push(zx),
                        Err(()) => return Some(Err(())),
                    }
                }
                Ty::Con(*c, args)
            }
            Ty::Tuple(a) => {
                let mut args = Vec::with_capacity(a.len());
                for x in a {
                    match go(t, x, node_cap, d, budget)? {
                        Ok(zx) => args.push(zx),
                        Err(()) => return Some(Err(())),
                    }
                }
                Ty::Tuple(args)
            }
            Ty::Fn(p, r, e) => {
                let mut ps = Vec::with_capacity(p.len());
                for x in p {
                    match go(t, x, node_cap, d, budget)? {
                        Ok(zx) => ps.push(zx),
                        Err(()) => return Some(Err(())),
                    }
                }
                let zr = match go(t, r, node_cap, d, budget)? {
                    Ok(zr) => zr,
                    Err(()) => return Some(Err(())),
                };
                let ze = match go(t, e, node_cap, d, budget)? {
                    Ok(ze) => ze,
                    Err(()) => return Some(Err(())),
                };
                Ty::Fn(ps, Box::new(zr), Box::new(ze))
            }
            Ty::Record(r) => {
                let zr = match go(t, r, node_cap, d, budget)? {
                    Ok(zr) => zr,
                    Err(()) => return Some(Err(())),
                };
                Ty::Record(Box::new(zr))
            }
            Ty::RowExt(l, a, r) => {
                let mut args = Vec::with_capacity(a.len());
                for x in a {
                    match go(t, x, node_cap, d, budget)? {
                        Ok(zx) => args.push(zx),
                        Err(()) => return Some(Err(())),
                    }
                }
                let zr = match go(t, r, node_cap, depth, budget)? {
                    Ok(zr) => zr,
                    Err(()) => return Some(Err(())),
                };
                Ty::RowExt(l.clone(), args, Box::new(zr))
            }
        };
        Some(Ok(out))
    }
    let mut node_cap = crate::types::MAX_TYPE_NODES;
    match go(t, ty, &mut node_cap, 0, budget)? {
        Ok(z) => Some(z),
        Err(()) => Some(Ty::Error),
    }
}

/// Check that a single written type or row argument `warg` matches an already
/// zonked, error-free `ty` with marks and function effect rows erased (`_`
/// matches any type), charging `budget` before visiting each type node.
fn written_arg_matches_ty(
    ctx: &QualCtx<'_>,
    ty: &Ty,
    warg: &WrittenArg,
    budget: &super::graph::Budget,
) -> bool {
    match warg {
        WrittenArg::Ty(wty) => written_ty_matches_ty(ctx, ty, wty, budget),
        WrittenArg::Row(wt) => {
            let Some(zw) = zonk_ty_budgeted(ctx.t, wt, budget) else {
                return false;
            };
            if !pay_ty_nodes(ty, budget) {
                return false;
            }
            !zw.has_error() && ctx.recorded(&zw) == ctx.recorded(ty)
        }
    }
}

/// Check that a written type `wty` matches an already zonked, error-free `ty`
/// with marks and function effect rows erased (`_` matches any non-error type),
/// charging `budget` one unit before visiting each type node.
fn written_ty_matches_ty(
    ctx: &QualCtx<'_>,
    ty: &Ty,
    wty: &WrittenTy,
    budget: &super::graph::Budget,
) -> bool {
    if !budget.step() {
        return false;
    }
    match wty {
        WrittenTy::Var(wt) | WrittenTy::Opaque(wt) => {
            let Some(zw) = zonk_ty_budgeted(ctx.t, wt, budget) else {
                return false;
            };
            if !pay_ty_nodes(ty, budget) {
                return false;
            }
            !zw.has_error() && ctx.recorded(&zw) == ctx.recorded(ty)
        }
        WrittenTy::Infer => true,
        w if is_written_unit(w) => is_ty_unit(ty),
        WrittenTy::Tuple(ws) => match ty {
            Ty::Tuple(ts) if ts.len() == ws.len() => {
                ts.iter().zip(ws).all(|(a, b)| written_ty_matches_ty(ctx, a, b, budget))
            }
            _ => false,
        },
        WrittenTy::Con(wc, wargs) => match ty {
            Ty::Con(c, args) if c == wc && args.len() == wargs.len() => {
                args.iter().zip(wargs).all(|(a, wa)| written_arg_matches_ty(ctx, a, wa, budget))
            }
            _ => false,
        },
        WrittenTy::Fn { params: wp, ret: wr, .. } => match ty {
            Ty::Fn(ps, rt, _) if ps.len() == wp.len() => {
                ps.iter().zip(wp).all(|(p, wp)| written_ty_matches_ty(ctx, p, wp, budget))
                    && written_ty_matches_ty(ctx, rt, wr, budget)
            }
            _ => false,
        },
        WrittenTy::Record { fields, rest } => match ty {
            Ty::Record(row) => {
                let (rlabels, rtail) = row.row_parts();
                let mut rmap: BTreeMap<&str, &Ty> = BTreeMap::new();
                for (label, args) in &rlabels {
                    if !budget.step() {
                        return false;
                    }
                    if args.len() != 1 || rmap.insert(label.as_str(), &args[0]).is_some() {
                        return false;
                    }
                }
                for (name, wft) in fields {
                    let key = field_label(name);
                    let Some(ft) = rmap.remove(key.as_str()) else {
                        return false;
                    };
                    if !written_ty_matches_ty(ctx, ft, wft, budget) {
                        return false;
                    }
                }
                match rest {
                    None => rmap.is_empty() && matches!(rtail, Ty::RowEmpty),
                    Some(wrest) => {
                        let Some(zw) = zonk_ty_budgeted(ctx.t, wrest, budget) else {
                            return false;
                        };
                        if zw.has_error() {
                            return false;
                        }
                        if !pay_ty_nodes(&rtail, budget) {
                            return false;
                        }
                        let mut rem = rtail;
                        for (label, ft) in rmap {
                            if !budget.step() || !pay_ty_nodes(ft, budget) {
                                return false;
                            }
                            rem = Ty::RowExt(label.to_string(), vec![ft.clone()], Box::new(rem));
                        }
                        ctx.recorded(&zw) == ctx.recorded(&rem)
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
                    let q = g.fresh();
                    if g.over_limit() { return Err(Unsupported::new("too_large", 1)); }
                    q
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
    Ok(QArgs { nodes: Rc::from(nodes), tys: Rc::from(tys) })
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
                Ok(QTy::param(*i, g))
            }
        }
        Ty::Var(_) | Ty::Rigid(_) => {
            if written.is_some() {
                return Err(Unsupported::new("written_shape_mismatch", ctx.line));
            }
            if let Some(&idx) = ctx.gen_map.get(ty) {
                Ok(QTy::param(idx, g))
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
            QTy::build_tuple(items.len(), g, |i, g| {
                qualify_ty(&items[i], witems.and_then(|ws| ws.get(i)), ctx, g)
            })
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
                            g.edge_in(ctx.source, q, ctx.must_finish, EdgeWhy::WrittenMark(ctx.span));
                        }
                        q
                    }
                }
            };
            if g.over_limit() { return Err(Unsupported::new("too_large", 1)); }
            Ok(QTy::fn_ty(qparams, qret, own, qrow))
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
                Ok(QTy::array(qelem, g))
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
                Ok(QTy::con(*con, qargs, g))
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
                Ok(QTy::con(TyCon::Cont, qargs, g))
            }
            TyCon::Cap(eff) => {
                if written.is_some() {
                    return Err(Unsupported::new("written_shape_mismatch", ctx.line));
                }
                let param_kinds = &ctx.r.effect(*eff).param_kinds;
                let qargs = qualify_args(ArgsOf::Cap, args, param_kinds, None, ctx, g)?;
                Ok(QTy::con(*con, qargs, g))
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
                Ok(QTy::con(*con, qargs, g))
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
            Ok(QTy::record(qualify_record_row(row, wfields, whas_rest, ctx, g)?, g))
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
    let mut wmap: Option<BTreeMap<String, &WrittenTy>> = match written_fields {
        None => None,
        Some(wfs) => {
            let mut m = BTreeMap::new();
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
        from_two_decls: false,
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
        from_two_decls: false,
    };
    qualify_ty(ty, Some(written), &mut slot_ctx, g)
}
