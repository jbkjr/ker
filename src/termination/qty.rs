//! Qualified types (`QTy`) mirroring final `Ty` shapes with one qualifier
//! node per function type occurrence, built from `Ty` and the written marks
//! recorded during inference (`Typed.written_*`).

use std::collections::HashMap;

use crate::infer::{Typed, WrittenArg, WrittenRow, WrittenTy};
use crate::span::{SourceId, Span};
use crate::types::{Kind, Ty, TyCon};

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

/// Qualify each `Kind::Type` instantiation argument once and map each
/// parameter index to its qualified argument type.
pub fn qualify_type_args(
    params: &[(u32, Kind)],
    inst_args: &[Ty],
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<HashMap<u32, QTy>, Unsupported> {
    let mut ty_args: HashMap<u32, QTy> = HashMap::new();
    for (i, &(param_idx, kind)) in params.iter().enumerate() {
        if kind == Kind::Type {
            let Some(t) = inst_args.get(i) else {
                return Err(Unsupported::new("missing_inst_arg", ctx.line));
            };
            let q = qualify_ty(t, None, ctx, g)?;
            ty_args.insert(param_idx, q);
        }
    }
    Ok(ty_args)
}

/// Polarity of a qualifier position relative to an enclosing function interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotPol {
    /// Covariant output position (function's own qualifier, return type).
    Pos,
    /// Contravariant input position (parameter type).
    Neg,
}

impl SlotPol {
    pub fn flip(self) -> SlotPol {
        match self {
            SlotPol::Pos => SlotPol::Neg,
            SlotPol::Neg => SlotPol::Pos,
        }
    }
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
}

impl QTy {
    /// Collect every [`QId`] occurring in `self` together with its polarity,
    /// in a deterministic structural order.
    pub fn collect_slots(&self, pol: SlotPol, out: &mut Vec<(QId, SlotPol)>) {
        match self {
            QTy::Plain | QTy::Param(_) => {}
            QTy::Fn { params, ret, own } => {
                for p in params {
                    p.collect_slots(pol.flip(), out);
                }
                ret.collect_slots(pol, out);
                out.push((*own, pol));
            }
            QTy::Tuple(items) => {
                for it in items {
                    it.collect_slots(pol, out);
                }
            }
            QTy::Array(elem) => elem.collect_slots(pol, out),
        }
    }

    /// Replace every `QId` using `slot_map` (allocating fresh qualifiers for a
    /// summary's interface) and every `Param(i)` present in `ty_args` (leaving
    /// any outer `Param` untouched).
    pub fn instantiate(&self, slot_map: &HashMap<QId, QId>, ty_args: &HashMap<u32, QTy>) -> QTy {
        match self {
            QTy::Plain => QTy::Plain,
            QTy::Param(i) => ty_args.get(i).cloned().unwrap_or(QTy::Param(*i)),
            QTy::Fn { params, ret, own } => QTy::Fn {
                params: params.iter().map(|p| p.instantiate(slot_map, ty_args)).collect(),
                ret: Box::new(ret.instantiate(slot_map, ty_args)),
                own: *slot_map.get(own).unwrap_or(own),
            },
            QTy::Tuple(items) => QTy::Tuple(items.iter().map(|it| it.instantiate(slot_map, ty_args)).collect()),
            QTy::Array(elem) => QTy::Array(Box::new(elem.instantiate(slot_map, ty_args))),
        }
    }

    /// Whether `self` contains any concrete function type `QTy::Fn`.
    pub fn contains_fn(&self) -> bool {
        match self {
            QTy::Plain | QTy::Param(_) => false,
            QTy::Fn { .. } => true,
            QTy::Tuple(items) => items.iter().any(QTy::contains_fn),
            QTy::Array(elem) => elem.contains_fn(),
        }
    }

    /// Whether `self` contains no `Fn`, `Param`, or non-plain container.
    pub fn is_plain(&self) -> bool {
        match self {
            QTy::Plain => true,
            QTy::Param(_) | QTy::Fn { .. } => false,
            QTy::Tuple(items) => items.iter().all(QTy::is_plain),
            QTy::Array(elem) => elem.is_plain(),
        }
    }
}

/// Context for qualifying a [`Ty`] with optional recorded [`WrittenTy`] marks.
pub struct QualCtx<'a> {
    /// Body variables (`Ty::Var` / `Ty::Rigid`) mapped to their `Param(i)`
    /// index in the enclosing generic definition or local `fn`.
    pub gen_map: &'a HashMap<Ty, u32>,
    /// Sink node for written must-finish annotations (`total () -> T`,
    /// `() -> T ! {}`) in the current owner.
    pub must_finish: QId,
    pub source: SourceId,
    pub span: Span,
    pub line: usize,
}

impl<'a> QualCtx<'a> {
    /// Check that a written row contains no parametric effect label arguments.
    pub fn check_written_row(&self, wr: &WrittenRow) -> Result<(), Unsupported> {
        for (_, args) in &wr.labels {
            if !args.is_empty() {
                return Err(Unsupported::new("parametric_effect", self.line));
            }
        }
        Ok(())
    }
}

/// Build a [`QTy`] from a final [`Ty`] and its optional recorded [`WrittenTy`].
/// Never reads `TypeExpr` or expands aliases.
pub fn qualify_ty(ty: &Ty, written: Option<&WrittenTy>, ctx: &mut QualCtx<'_>, g: &mut Graph) -> Result<QTy, Unsupported> {
    // Unwrap `WrittenTy::Infer` / `WrittenTy::Var` / `WrittenTy::Opaque` to
    // no-mark qualification of `ty` (preserving `Param` lookup on `ty`).
    let written = match written {
        Some(WrittenTy::Opaque(_)) => return Err(Unsupported::new("opaque_written_type", ctx.line)),
        Some(WrittenTy::Infer | WrittenTy::Var(_)) => None,
        other => other,
    };

    match ty {
        Ty::Error => Err(Unsupported::new("error_type", ctx.line)),
        Ty::Gen(i) => Ok(QTy::Param(*i)),
        Ty::Var(_) | Ty::Rigid(_) => {
            if let Some(&idx) = ctx.gen_map.get(ty) {
                Ok(QTy::Param(idx))
            } else {
                // Unconstrained type variable (e.g. element type of `[]` or
                // result of a `Never` expression): no function structure.
                Ok(QTy::Plain)
            }
        }
        Ty::Tuple(items) => {
            if items.is_empty() {
                return Ok(QTy::Plain);
            }
            let witems = match written {
                Some(WrittenTy::Tuple(ws)) if ws.len() == items.len() => Some(ws.as_slice()),
                _ => None,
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
                Some(WrittenTy::Fn { params: wp, ret: wr, is_total, row: wrw }) if wp.len() == params.len() => {
                    (Some(wp.as_slice()), Some(wr.as_ref()), Some((*is_total, wrw.as_ref())))
                }
                _ => (None, None, None),
            };
            let mut qparams = Vec::with_capacity(params.len());
            for (i, p) in params.iter().enumerate() {
                let wp = wparams.and_then(|ws| ws.get(i));
                qparams.push(qualify_ty(p, wp, ctx, g)?);
            }
            let qret = qualify_ty(ret, wret, ctx, g)?;
            let own = match wmark {
                None => g.fresh(),
                Some((is_total, wrow)) => {
                    if let Some(wr) = wrow {
                        ctx.check_written_row(wr)?;
                    }
                    match (is_total, wrow) {
                        (_, Some(wr)) if wr.has_diverge => {
                            let q = g.fresh();
                            g.seed(q, SeedInfo { kind: SeedKind::WrittenDiverge, source: ctx.source, span: ctx.span });
                            q
                        }
                        // `total (...) -> ... ! e` is deferred until written
                        // `total` on open function types is added.
                        (true, Some(wr)) if wr.tail.is_some() => {
                            return Err(Unsupported::new("total_fn_type_open_row", ctx.line));
                        }
                        // Closed finishing function type: `total (...) -> ...` or `(...) -> ... ! {}` / `! {Stdout}`.
                        (true, _) => {
                            let q = g.fresh();
                            g.edge(q, ctx.must_finish, EdgeWhy::WrittenMark(ctx.span));
                            q
                        }
                        (false, Some(wr)) if wr.tail.is_none() => {
                            let q = g.fresh();
                            g.edge(q, ctx.must_finish, EdgeWhy::WrittenMark(ctx.span));
                            q
                        }
                        // Open effect row `! e`: each function type occurrence
                        // gets its own fresh qualifier; `! e` shares nothing
                        // between occurrences when a body is present.
                        (false, Some(_)) => g.fresh(),
                        // Unmarked function type `(...) -> ...` without row: may loop.
                        (false, None) => {
                            let q = g.fresh();
                            g.seed(q, SeedInfo { kind: SeedKind::WrittenFn, source: ctx.source, span: ctx.span });
                            q
                        }
                    }
                }
            };
            Ok(QTy::Fn { params: qparams, ret: Box::new(qret), own })
        }
        Ty::Con(con, args) => match con {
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
            | TyCon::Unit
            | TyCon::BF16
            | TyCon::F16
            | TyCon::Fin(_) => Ok(QTy::Plain),
            TyCon::Array => {
                if args.len() != 1 {
                    return Err(Unsupported::new("malformed_array_type", ctx.line));
                }
                let elem_ty = &args[0];
                let welem = match written {
                    Some(WrittenTy::Con(TyCon::Array, wargs)) => match wargs.first() {
                        Some(WrittenArg::Ty(w)) => Some(w),
                        _ => None,
                    },
                    _ => None,
                };
                let qelem = qualify_ty(elem_ty, welem, ctx, g)?;
                Ok(QTy::Array(Box::new(qelem)))
            }
            TyCon::Adt(_) => Err(Unsupported::new("adt_type", ctx.line)),
            TyCon::Cont => Err(Unsupported::new("cont_type", ctx.line)),
            TyCon::Cap(_) => Err(Unsupported::new("cap_type", ctx.line)),
            TyCon::Tensor | TyCon::DynFin => Err(Unsupported::new("tensor_type", ctx.line)),
        },
        Ty::Record(_) => Err(Unsupported::new("record_type", ctx.line)),
        Ty::RowEmpty | Ty::RowExt(..) => Err(Unsupported::new("row_in_value_position", ctx.line)),
    }
}
