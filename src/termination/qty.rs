//! Qualified types (`QTy`) mirroring final `Ty` shapes with one qualifier
//! node per function type occurrence, built from `Ty` and the written marks
//! recorded during inference (`Typed.written_*`).

use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use crate::ids::{CtorId, OpId};
use crate::infer::{ParamFlow, Typed, WrittenArg, WrittenRow, WrittenTy};
use crate::resolve::Resolved;
use crate::span::{SourceId, Span};
use crate::types::{field_label, Kind, Ty, TyCon, DIVERGE};

use super::graph::{EdgeWhy, Graph, QId, SeedInfo, SeedKind};
use super::Unsupported;

/// Resolve a recorded type through `Typed.subst` without mutating `Typed`.
pub fn zonk_ty(t: &Typed, ty: &Ty) -> Ty {
    t.subst.zonk(ty)
}

/// Resolve a slice of recorded types through `Typed.subst`.
pub fn zonk_tys(t: &Typed, tys: &[Ty]) -> Vec<Ty> {
    tys.iter().map(|ty| zonk_ty(t, ty)).collect()
}

/// Whether `label` belongs to the internal effect used for a captured `var`
/// (`Resolved.local_state_effect`).
fn is_local_state_label(r: &Resolved, label: &str) -> bool {
    r.effect_of_label(label) == Some(r.local_state_effect)
}

/// Reject any effect label carrying type/row arguments in an effect row type,
/// passing over the captured `var` effect (`Resolved.local_state_effect`).
pub fn check_effect_row_ty(r: &Resolved, ty: &Ty, line: usize) -> Result<(), Unsupported> {
    let (labels, _tail) = ty.row_parts();
    for (label, args) in &labels {
        if !args.is_empty() && !is_local_state_label(r, label) {
            return Err(Unsupported::new("parametric_effect", line));
        }
    }
    Ok(())
}

/// Qualify each `Kind::Type` and `Kind::RecordRow` instantiation argument once
/// and map each parameter index to its qualified argument.
pub fn qualify_type_args(
    params: &[(u32, Kind)],
    inst_args: &[Ty],
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<HashMap<u32, QArg>, Unsupported> {
    let mut ty_args: HashMap<u32, QArg> = HashMap::new();
    for (i, &(param_idx, kind)) in params.iter().enumerate() {
        match kind {
            Kind::Type => {
                let Some(t) = inst_args.get(i) else {
                    return Err(Unsupported::new("missing_inst_arg", ctx.line));
                };
                let q = qualify_ty(t, None, ctx, g)?;
                ty_args.insert(param_idx, QArg::Ty(q));
            }
            Kind::EffectRow => {
                if let Some(t) = inst_args.get(i) {
                    check_effect_row_ty(ctx.r, t, ctx.line)?;
                }
            }
            Kind::RecordRow => {
                let Some(t) = inst_args.get(i) else {
                    return Err(Unsupported::new("missing_inst_arg", ctx.line));
                };
                let row = qualify_record_row(t, None, false, ctx, g)?;
                ty_args.insert(param_idx, QArg::RecordRow(row));
            }
        }
    }
    Ok(ty_args)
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
#[derive(Clone, Debug)]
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
        ty_args: &HashMap<u32, QArg>,
        owned_params: &[(u32, Kind)],
        line: usize,
    ) -> Result<QRow, Unsupported> {
        let mut fields = BTreeMap::new();
        for (k, v) in &self.fields {
            fields.insert(k.clone(), v.instantiate(slot_map, ty_args, owned_params, line)?);
        }
        let tail = match self.tail {
            None => None,
            Some(i) => {
                if let Some(arg) = ty_args.get(&i) {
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

/// One argument of a qualified type constructor (`QTy::Con`), classified by
/// parameter kind.
#[derive(Clone, Debug)]
pub enum QArg {
    Ty(QTy),
    EffectRow(QId),
    RecordRow(QRow),
}

/// Qualified mirror of a zonked [`Ty`].
///
/// Function type occurrences always carry their own [`QId`] allocated per
/// source occurrence, never keyed by inference unification variables.
#[derive(Clone, Debug)]
pub enum QTy {
    /// Primitive or non-function value with no embedded qualifiers.
    Plain,
    /// Quantified type parameter (`Gen(idx)`) inside a generic body or summary.
    Param(u32),
    /// Function type `(params) -> ret ! own`.
    Fn {
        params: Vec<QTy>,
        ret: Box<QTy>,
        own: QId,
    },
    /// Tuple `(T0, T1, ...)`.
    Tuple(Vec<QTy>),
    /// Immutable array `Array[T]`.
    Array(Box<QTy>),
    /// User-defined type (`Adt(id)`) or built-in parametric type (`Tensor`, `DynFin`).
    Con {
        con: TyCon,
        args: Vec<QArg>,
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
            QTy::Fn { params, ret, own } => {
                let pdir = dir.flip();
                for p in params {
                    p.collect_slots(pdir, param_flow, out);
                }
                ret.collect_slots(dir, param_flow, out);
                out.push((*own, dir));
            }
            QTy::Tuple(items) => {
                for it in items {
                    it.collect_slots(dir, param_flow, out);
                }
            }
            QTy::Array(elem) => elem.collect_slots(dir, param_flow, out),
            QTy::Con { con, args } => {
                for (i, arg) in args.iter().enumerate() {
                    let arg_dir = dir.combine(con_param_dir(*con, i, param_flow));
                    match arg {
                        QArg::Ty(t) => t.collect_slots(arg_dir, param_flow, out),
                        QArg::EffectRow(q) => out.push((*q, arg_dir)),
                        QArg::RecordRow(row) => row.collect_slots(arg_dir, param_flow, out),
                    }
                }
            }
            QTy::Record(row) => row.collect_slots(dir, param_flow, out),
        }
    }

    /// Replace every `QId` using `slot_map` (allocating fresh qualifiers for a
    /// summary's interface), every `Param(i)` present in `ty_args`, and every
    /// record tail present in `ty_args` (leaving any outer parameter not owned
    /// by `owned_params` untouched). Returns an error if an owned `Kind::Type`
    /// or `Kind::RecordRow` parameter has no argument in `ty_args`.
    pub fn instantiate(
        &self,
        slot_map: &HashMap<QId, QId>,
        ty_args: &HashMap<u32, QArg>,
        owned_params: &[(u32, Kind)],
        line: usize,
    ) -> Result<QTy, Unsupported> {
        Ok(match self {
            QTy::Plain => QTy::Plain,
            QTy::Param(i) => {
                if let Some(arg) = ty_args.get(i) {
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
            QTy::Fn { params, ret, own } => QTy::Fn {
                params: params
                    .iter()
                    .map(|p| p.instantiate(slot_map, ty_args, owned_params, line))
                    .collect::<Result<Vec<_>, _>>()?,
                ret: Box::new(ret.instantiate(slot_map, ty_args, owned_params, line)?),
                own: *slot_map.get(own).unwrap_or(own),
            },
            QTy::Tuple(items) => QTy::Tuple(
                items
                    .iter()
                    .map(|it| it.instantiate(slot_map, ty_args, owned_params, line))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            QTy::Array(elem) => QTy::Array(Box::new(elem.instantiate(
                slot_map,
                ty_args,
                owned_params,
                line,
            )?)),
            QTy::Con { con, args } => QTy::Con {
                con: *con,
                args: args
                    .iter()
                    .map(|a| match a {
                        QArg::Ty(t) => Ok(QArg::Ty(t.instantiate(
                            slot_map,
                            ty_args,
                            owned_params,
                            line,
                        )?)),
                        QArg::EffectRow(q) => Ok(QArg::EffectRow(*slot_map.get(q).unwrap_or(q))),
                        QArg::RecordRow(row) => Ok(QArg::RecordRow(row.instantiate(
                            slot_map,
                            ty_args,
                            owned_params,
                            line,
                        )?)),
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            },
            QTy::Record(row) => {
                QTy::Record(Rc::new(row.instantiate(slot_map, ty_args, owned_params, line)?))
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
            QTy::Con { args, .. } => args.iter().any(|a| match a {
                QArg::Ty(t) => t.contains_fn(),
                QArg::EffectRow(_) => true,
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
            QTy::Con { args, .. } => args.iter().all(|a| match a {
                QArg::Ty(t) => t.is_plain(),
                QArg::EffectRow(_) => false,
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
    /// (`declared_field`) or the signature of a library function or built-in.
    pub decl_args: Option<&'a [QArg]>,
}

impl<'a> QualCtx<'a> {
    /// Check that a written row contains no parametric effect label arguments.
    /// The captured `var` effect has no exception here: no program can write it.
    pub fn check_written_row(&self, wr: &WrittenRow) -> Result<(), Unsupported> {
        for (_, args) in &wr.labels {
            if !args.is_empty() {
                return Err(Unsupported::new("parametric_effect", self.line));
            }
        }
        Ok(())
    }

    /// Resolve an effect-row variable tail (`Gen(k)`, or a body variable in
    /// `gen_map`) to its shared qualifier node in `decl_args`.
    pub fn decl_effect_row(&self, tail: Option<&Ty>) -> Result<QId, Unsupported> {
        let decl_args = self
            .decl_args
            .ok_or_else(|| Unsupported::new("decl_arg_mismatch", self.line))?;
        let idx = match tail {
            Some(Ty::Gen(k)) => Some(*k),
            Some(t @ (Ty::Var(_) | Ty::Rigid(_))) => self.gen_map.get(t).copied(),
            _ => None,
        };
        match idx.and_then(|k| decl_args.get(k as usize)) {
            Some(QArg::EffectRow(q)) => Ok(*q),
            _ => Err(Unsupported::new("decl_arg_mismatch", self.line)),
        }
    }
}

/// Build a [`QTy`] from a final [`Ty`] and its optional recorded [`WrittenTy`].
/// Never reads `TypeExpr` or expands aliases.
pub fn qualify_ty(ty: &Ty, written: Option<&WrittenTy>, ctx: &mut QualCtx<'_>, g: &mut Graph) -> Result<QTy, Unsupported> {
    // `WrittenTy::Infer` and `WrittenTy::Var` carry no marks: qualify `ty`
    // alone (preserving `Param` lookup on `ty`). An opaque written type is
    // unsupported.
    let written = match written {
        Some(WrittenTy::Opaque(_)) => return Err(Unsupported::new("opaque_written_type", ctx.line)),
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
                match decl_args.get(*i as usize) {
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
                match written {
                    None | Some(WrittenTy::Con(TyCon::Unit, _)) => return Ok(QTy::Plain),
                    Some(WrittenTy::Tuple(ws)) if ws.is_empty() => return Ok(QTy::Plain),
                    _ => return Err(Unsupported::new("written_shape_mismatch", ctx.line)),
                }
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
        Ty::Fn(params, ret, _row) => {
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
            let own = match wmark {
                // A declaration read without its body has only what is
                // written to go by, so a function type nobody wrote is
                // reported rather than given a node nothing flows into.
                None if ctx.decl_args.is_some() => {
                    return Err(Unsupported::new("decl_fn_type_unwritten", ctx.line));
                }
                None => g.fresh(),
                Some((is_total, wrow)) => {
                    if let Some(wr) = wrow {
                        ctx.check_written_row(wr)?;
                    }
                    let mark = classify_written_mark(is_total, wrow, false)
                        .map_err(|kind| Unsupported::new(kind, ctx.line))?;
                    if let (Some(_), true, None) = (ctx.decl_args, mark.is_open, mark.seed) {
                        // An open row in a declaration ends in one of the
                        // declaration's own effect-row parameters.
                        ctx.decl_effect_row(wrow.and_then(|wr| wr.tail.as_ref()))?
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
            Ok(QTy::Fn { params: qparams, ret: Box::new(qret), own })
        }
        Ty::Con(con, args) => match con {
            TyCon::Unit => match written {
                None | Some(WrittenTy::Con(TyCon::Unit, _)) => Ok(QTy::Plain),
                Some(WrittenTy::Tuple(ws)) if ws.is_empty() => Ok(QTy::Plain),
                _ => Err(Unsupported::new("written_shape_mismatch", ctx.line)),
            },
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
                if args.len() != ti.param_kinds.len() {
                    return Err(Unsupported::new("malformed_adt_type", ctx.line));
                }
                let wargs = match written {
                    None => None,
                    Some(WrittenTy::Con(wcon, ws)) if wcon == con && ws.len() == args.len() => {
                        Some(ws.as_slice())
                    }
                    _ => return Err(Unsupported::new("written_shape_mismatch", ctx.line)),
                };
                let mut qargs = Vec::with_capacity(args.len());
                for (i, (arg_ty, &kind)) in args.iter().zip(&ti.param_kinds).enumerate() {
                    let warg = wargs.and_then(|ws| ws.get(i));
                    match kind {
                        Kind::Type => {
                            let w = match warg {
                                None => None,
                                Some(WrittenArg::Ty(wt)) => Some(wt),
                                Some(WrittenArg::Row(_)) => {
                                    return Err(Unsupported::new("written_shape_mismatch", ctx.line));
                                }
                            };
                            qargs.push(QArg::Ty(qualify_ty(arg_ty, w, ctx, g)?));
                        }
                        Kind::EffectRow => {
                            match warg {
                                None | Some(WrittenArg::Row(_)) => {}
                                Some(WrittenArg::Ty(_)) => {
                                    return Err(Unsupported::new("written_shape_mismatch", ctx.line));
                                }
                            }
                            check_effect_row_ty(ctx.r, arg_ty, ctx.line)?;
                            let q = if ctx.decl_args.is_some() {
                                let (labels, tail) = arg_ty.row_parts();
                                let has_div = labels
                                    .iter()
                                    .any(|(l, _)| crate::types::label_base(l).0 == DIVERGE);
                                if has_div {
                                    return Err(Unsupported::new("decl_arg_mismatch", ctx.line));
                                }
                                ctx.decl_effect_row(Some(&tail))?
                            } else {
                                g.fresh()
                            };
                            qargs.push(QArg::EffectRow(q));
                        }
                        Kind::RecordRow => {
                            match warg {
                                None | Some(WrittenArg::Row(_)) => {}
                                Some(WrittenArg::Ty(_)) => {
                                    return Err(Unsupported::new("written_shape_mismatch", ctx.line));
                                }
                            }
                            qargs.push(QArg::RecordRow(qualify_record_row(
                                arg_ty, None, false, ctx, g,
                            )?));
                        }
                    }
                }
                Ok(QTy::Con { con: *con, args: qargs })
            }
            TyCon::Cont => {
                if args.len() != 1 {
                    return Err(Unsupported::new("malformed_cont_type", ctx.line));
                }
                let inner_w = match written {
                    None => None,
                    Some(WrittenTy::Con(TyCon::Cont, wargs)) if wargs.len() == 1 => match &wargs[0] {
                        WrittenArg::Ty(w) => Some(w),
                        WrittenArg::Row(_) => {
                            return Err(Unsupported::new("written_shape_mismatch", ctx.line));
                        }
                    },
                    _ => return Err(Unsupported::new("written_shape_mismatch", ctx.line)),
                };
                let qinner = qualify_ty(&args[0], inner_w, ctx, g)?;
                Ok(QTy::Con { con: TyCon::Cont, args: vec![QArg::Ty(qinner)] })
            }
            TyCon::Cap(eff) => {
                if !ctx.r.effect(*eff).params.is_empty() {
                    return Err(Unsupported::new("cap_type", ctx.line));
                }
                if written.is_some() {
                    return Err(Unsupported::new("written_shape_mismatch", ctx.line));
                }
                Ok(QTy::Con { con: TyCon::Cap(*eff), args: Vec::new() })
            }
            TyCon::Tensor | TyCon::DynFin => {
                let wargs = match written {
                    None => None,
                    Some(WrittenTy::Con(wcon, ws)) if wcon == con && ws.len() == args.len() => {
                        Some(ws.as_slice())
                    }
                    _ => return Err(Unsupported::new("written_shape_mismatch", ctx.line)),
                };
                let mut qargs = Vec::with_capacity(args.len());
                for (i, arg_ty) in args.iter().enumerate() {
                    let w = match wargs.and_then(|ws| ws.get(i)) {
                        None => None,
                        Some(WrittenArg::Ty(wt)) => Some(wt),
                        Some(WrittenArg::Row(_)) => {
                            return Err(Unsupported::new("written_shape_mismatch", ctx.line));
                        }
                    };
                    qargs.push(QArg::Ty(qualify_ty(arg_ty, w, ctx, g)?));
                }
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
                match decl_args.get(i as usize) {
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
/// arguments `args`.
///
/// Seeds written in the field's declaration are reported at the constructor's
/// declaration (`CtorInfo.span`); written marks are held against
/// `ctx.must_finish`; unsupported forms in the field are reported at `ctx.line`.
pub fn declared_field(
    ctor: CtorId,
    field: usize,
    args: &[QArg],
    ctx: &QualCtx<'_>,
    g: &mut Graph,
) -> Result<QTy, Unsupported> {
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
    qualify_ty(field_ty, Some(wfield), &mut field_ctx, g)
}

/// Qualify the declared operand types of effect operation `op` at `args`.
///
/// Seeds written in the operation's declaration are reported at the parameter's
/// declaration span; written marks are held against `ctx.must_finish`;
/// unsupported forms are reported at `ctx.line`.
pub fn declared_op_params(
    op: OpId,
    args: &[QArg],
    ctx: &QualCtx<'_>,
    g: &mut Graph,
) -> Result<Vec<QTy>, Unsupported> {
    let sc = ctx
        .t
        .op_schemes
        .get(op.index())
        .ok_or_else(|| Unsupported::new("missing_op_scheme", ctx.line))?;
    let param_tys = match &sc.ty {
        Ty::Fn(ps, _, _) => ps,
        _ => return Err(Unsupported::new("malformed_op_scheme", ctx.line)),
    };
    let (wparams, _) = ctx
        .t
        .written_ops
        .get(op.index())
        .ok_or_else(|| Unsupported::new("missing_written_type", ctx.line))?;
    if param_tys.len() != wparams.len() {
        return Err(Unsupported::new("written_shape_mismatch", ctx.line));
    }
    let op_info = ctx.r.op(op);
    let eff = ctx.r.effect(op_info.effect);
    let source = ctx.r.modules[eff.module].source;
    let empty_gen = HashMap::new();
    let mut out = Vec::with_capacity(param_tys.len());
    for (i, (pt, wp)) in param_tys.iter().zip(wparams.iter()).enumerate() {
        let span = op_info.sig.params.get(i).map(|(_, te)| te.span()).unwrap_or(op_info.sig.span);
        let mut op_ctx = QualCtx {
            r: ctx.r,
            t: ctx.t,
            gen_map: &empty_gen,
            must_finish: ctx.must_finish,
            source,
            span,
            line: ctx.line,
            decl_args: Some(args),
        };
        out.push(qualify_ty(pt, Some(wp), &mut op_ctx, g)?);
    }
    Ok(out)
}

/// Qualify the declared result type of effect operation `op` at `args`.
pub fn declared_op_result(
    op: OpId,
    args: &[QArg],
    ctx: &QualCtx<'_>,
    g: &mut Graph,
) -> Result<QTy, Unsupported> {
    let sc = ctx
        .t
        .op_schemes
        .get(op.index())
        .ok_or_else(|| Unsupported::new("missing_op_scheme", ctx.line))?;
    let ret_ty = match &sc.ty {
        Ty::Fn(_, rt, _) => rt.as_ref(),
        _ => return Err(Unsupported::new("malformed_op_scheme", ctx.line)),
    };
    let (_, wret) = ctx
        .t
        .written_ops
        .get(op.index())
        .ok_or_else(|| Unsupported::new("missing_written_type", ctx.line))?;
    let op_info = ctx.r.op(op);
    let eff = ctx.r.effect(op_info.effect);
    let empty_gen = HashMap::new();
    let mut op_ctx = QualCtx {
        r: ctx.r,
        t: ctx.t,
        gen_map: &empty_gen,
        must_finish: ctx.must_finish,
        source: ctx.r.modules[eff.module].source,
        span: op_info.sig.ret.span(),
        line: ctx.line,
        decl_args: Some(args),
    };
    qualify_ty(ret_ty, Some(wret), &mut op_ctx, g)
}

/// Qualify both the declared operand types and result type of effect operation
/// `op` at `args`.
pub fn declared_op_types(
    op: OpId,
    args: &[QArg],
    ctx: &QualCtx<'_>,
    g: &mut Graph,
) -> Result<(Vec<QTy>, QTy), Unsupported> {
    let params = declared_op_params(op, args, ctx, g)?;
    let ret = declared_op_result(op, args, ctx, g)?;
    Ok((params, ret))
}
