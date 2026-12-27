//! Qualified types (`QTy`) mirroring final `Ty` shapes with one qualifier
//! node per function type occurrence, built from `Ty` and the written marks
//! recorded during inference (`Typed.written_*`).

use std::collections::HashMap;

use crate::infer::{ParamFlow, Typed, WrittenArg, WrittenRow, WrittenTy};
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
        _ => Dir::Both,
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
        }
    }

    /// Replace every `QId` using `slot_map` (allocating fresh qualifiers for a
    /// summary's interface) and every `Param(i)` present in `ty_args` (leaving
    /// any outer `Param` not owned by `owned_params` untouched). Returns an
    /// error if an owned `Kind::Type` parameter has no argument in `ty_args`.
    pub fn instantiate(
        &self,
        slot_map: &HashMap<QId, QId>,
        ty_args: &HashMap<u32, QTy>,
        owned_params: &[(u32, Kind)],
        line: usize,
    ) -> Result<QTy, Unsupported> {
        Ok(match self {
            QTy::Plain => QTy::Plain,
            QTy::Param(i) => {
                if let Some(arg) = ty_args.get(i) {
                    arg.clone()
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
        })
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
            Ok(QTy::Param(*i))
        }
        Ty::Var(_) | Ty::Rigid(_) => {
            if written.is_some() {
                return Err(Unsupported::new("written_shape_mismatch", ctx.line));
            }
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
                None => g.fresh(),
                Some((is_total, wrow)) => {
                    if let Some(wr) = wrow {
                        ctx.check_written_row(wr)?;
                    }
                    let mark = classify_written_mark(is_total, wrow, false)
                        .map_err(|kind| Unsupported::new(kind, ctx.line))?;
                    let q = g.fresh();
                    if let Some(kind) = mark.seed {
                        g.seed(q, SeedInfo { kind, source: ctx.source, span: ctx.span });
                    }
                    if mark.must_finish {
                        g.edge(q, ctx.must_finish, EdgeWhy::WrittenMark(ctx.span));
                    }
                    q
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
            TyCon::Adt(_) => Err(Unsupported::new("adt_type", ctx.line)),
            TyCon::Cont => Err(Unsupported::new("cont_type", ctx.line)),
            TyCon::Cap(_) => Err(Unsupported::new("cap_type", ctx.line)),
            TyCon::Tensor | TyCon::DynFin => Err(Unsupported::new("tensor_type", ctx.line)),
        },
        Ty::Record(_) => Err(Unsupported::new("record_type", ctx.line)),
        Ty::RowEmpty | Ty::RowExt(..) => Err(Unsupported::new("row_in_value_position", ctx.line)),
    }
}
