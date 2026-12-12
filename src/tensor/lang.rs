//! v0.8 Wave 8-2A: the language side of `std::tensor` / `std::ad`.
//!
//! - Index sets and shapes as types: [`dtype_of_ty`], [`shape_axes`],
//!   [`static_size`] (the sealed `Ix` instances: `Fin[n]`, fieldless enums
//!   with `derive(Ix)`, flat tuples, and runtime sets opened by
//!   `tensor::sized`).
//! - The compile-time AD pass ([`ad_pass`]): every `ad::grad` /
//!   `ad::value_and_grad` / `ad::jvp` / `ad::vjp` site in Core IR is traced
//!   on the reference evaluator into a [`DiffGraph`](super::DiffGraph),
//!   differentiated there, and replaced by a closure over an ordinary Core
//!   IR function made of tensor primitives, so the evaluator and the native
//!   back end run the same derivative code.
//! - [`trace_kernels`]: the `@kernel` functions as graphs, for
//!   `ker build --emit-stablehlo`.

use crate::resolve::Resolved;
use crate::types::{Ty, TyCon};

use super::DType;

/// The dtype of a tensor element type (`Float` is `F64`, `Int` is `I64`).
pub fn dtype_of_ty(t: &Ty) -> Option<DType> {
    Some(match t {
        Ty::Con(TyCon::Float, _) => DType::F64,
        Ty::Con(TyCon::F32, _) => DType::F32,
        Ty::Con(TyCon::BF16, _) => DType::BF16,
        Ty::Con(TyCon::F16, _) => DType::F16,
        Ty::Con(TyCon::Int, _) => DType::I64,
        Ty::Con(TyCon::I32, _) => DType::I32,
        Ty::Con(TyCon::Bool, _) => DType::Bool,
        _ => return None,
    })
}

/// The element type of a dtype.
pub fn ty_of_dtype(d: DType) -> Ty {
    match d {
        DType::F64 => Ty::float(),
        DType::F32 => Ty::Con(TyCon::F32, vec![]),
        DType::BF16 => Ty::Con(TyCon::BF16, vec![]),
        DType::F16 => Ty::Con(TyCon::F16, vec![]),
        DType::I64 => Ty::int(),
        DType::I32 => Ty::Con(TyCon::I32, vec![]),
        DType::Bool => Ty::bool(),
    }
}

/// The axes of a shape: `()` has none, a tuple one per component, anything
/// else is a single axis.
pub fn shape_axes(t: &Ty) -> Vec<Ty> {
    match t {
        Ty::Con(TyCon::Unit, _) => vec![],
        Ty::Tuple(items) => items.clone(),
        other => vec![other.clone()],
    }
}

/// Check only contradictions. A whole vector may have unknown rank, and
/// each entry may independently be unknown. Used again after specialization.
pub(crate) fn slice_error(
    input: Option<&[Option<u64>]>,
    output: Option<&[Option<u64>]>,
    starts: Option<&[Option<i64>]>,
    lengths: Option<&[Option<i64>]>,
) -> Option<String> {
    let mut ranks = [input.map(<[_]>::len), output.map(<[_]>::len), starts.map(<[_]>::len), lengths.map(<[_]>::len)].into_iter().flatten();
    let rank = ranks.next()?;
    if ranks.any(|n| n != rank) {
        return Some("`tensor::slice` needs one start and length per input axis and preserves rank.".into());
    }
    for i in 0..rank {
        let start = starts.and_then(|xs| xs[i]);
        let len = lengths.and_then(|xs| xs[i]);
        if start.is_some_and(|n| n < 0) || len.is_some_and(|n| n < 0) {
            return Some(format!("`tensor::slice` needs nonnegative starts and lengths (axis {i})."));
        }
        let len = len.map(|n| n as u64);
        let result = output.and_then(|xs| xs[i]);
        if let (Some(n), Some(d)) = (len, result) {
            if n != d {
                return Some(format!("`tensor::slice` length {n} on axis {i} disagrees with result size {d}."));
            }
        }
        // Even the smallest possible unknown start/length may not fit.
        let lo = start.unwrap_or(0) as u64;
        let size = len.or(result).unwrap_or(0);
        if let Some(d) = input.and_then(|xs| xs[i]) {
            if lo.checked_add(size).is_none_or(|end| end > d) {
                return Some(format!("`tensor::slice` exceeds input size {d} on axis {i} (needs at least {lo} + {size})."));
            }
        }
    }
    None
}

/// Is `tid` a fieldless enum that derives `Ix`?
pub fn is_ix_enum(r: &Resolved, tid: crate::ids::TypeId) -> bool {
    let ti = r.ty(tid);
    ti.derives.iter().any(|d| d == "Ix") && !ti.ctors.is_empty() && ti.ctors.iter().all(|c| r.ctor(*c).fields.is_empty())
}

/// The number of elements of a static index set (`Fin[n]`, a `derive(Ix)`
/// enum, or a tuple of static sets); `None` for a runtime set or a type
/// that is not an index set.
pub fn static_size(r: &Resolved, t: &Ty) -> Option<u64> {
    match t {
        Ty::Con(TyCon::Fin(n), _) => Some(*n),
        Ty::Con(TyCon::Adt(tid), _) if is_ix_enum(r, *tid) => Some(r.ty(*tid).ctors.len() as u64),
        Ty::Tuple(items) => items.iter().try_fold(1u64, |acc, x| acc.checked_mul(static_size(r, x)?)),
        _ => None,
    }
}

/// Is `t` an index set (static or opened at run time)? Products are flat
/// (rc2, Astra H3): `((Fin[2], Fin[3]), Fin[4])` is not one.
pub fn is_index_set(r: &Resolved, t: &Ty) -> bool {
    match t {
        Ty::Tuple(items) => !items.is_empty() && items.iter().all(|x| is_axis_set(r, x)),
        other => is_axis_set(r, other),
    }
}

/// A single-axis index set: `Fin[n]`, a runtime set or a `derive(Ix)` enum.
pub fn is_axis_set(r: &Resolved, t: &Ty) -> bool {
    match t {
        Ty::Con(TyCon::Fin(_) | TyCon::DynFin, _) => true,
        Ty::Con(TyCon::Adt(tid), _) => is_ix_enum(r, *tid),
        _ => false,
    }
}

/// Static dims of a shape. An axis known only at run time is negative:
/// `-(v + 2)` for the runtime set `DynFin[v]` opened by a `with` (so two
/// axes over the same set compare equal), `-1` otherwise.
pub fn static_dims(r: &Resolved, shape: &Ty) -> Vec<i64> {
    shape_axes(shape).iter().map(|a| axis_dim(r, a)).collect()
}

/// The shapes of one diagnostic, each as `(a, b, ...)`. Distinct runtime
/// index sets opened under the same name (two `with`s both binding `r`)
/// are told apart as `r#1`, `r#2`, so a message never reads `(r, c) and
/// (r, c)` for two different sets.
pub fn shapes_text(shapes: &[&[Ty]], show: &mut dyn FnMut(&Ty) -> String) -> Vec<String> {
    let rigid = |t: &Ty| match t {
        Ty::Con(TyCon::DynFin, args) => match args.first() {
            Some(Ty::Rigid(v)) => Some(*v),
            _ => None,
        },
        _ => None,
    };
    // Each display name's distinct runtime sets, in order of appearance.
    let mut seen: Vec<(String, Vec<u32>)> = Vec::new();
    for t in shapes.iter().flat_map(|s| s.iter()) {
        if let Some(v) = rigid(t) {
            let name = show(t);
            match seen.iter_mut().find(|(n, _)| *n == name) {
                Some((_, vs)) if !vs.contains(&v) => vs.push(v),
                Some(_) => {}
                None => seen.push((name, vec![v])),
            }
        }
    }
    shapes
        .iter()
        .map(|s| {
            let axes: Vec<String> = s
                .iter()
                .map(|t| {
                    let name = show(t);
                    match (rigid(t), seen.iter().find(|(n, _)| *n == name)) {
                        (Some(v), Some((_, vs))) if vs.len() > 1 => {
                            format!("{}#{}", name, vs.iter().position(|x| *x == v).map_or(0, |k| k + 1))
                        }
                        _ => name,
                    }
                })
                .collect();
            format!("({})", axes.join(", "))
        })
        .collect()
}

/// [`static_dims`] of one axis.
pub fn axis_dim(r: &Resolved, a: &Ty) -> i64 {
    match (static_size(r, a), a) {
        (Some(n), _) => n as i64,
        (None, Ty::Con(TyCon::DynFin, args)) => match args.first() {
            Some(Ty::Rigid(v)) => -(*v as i64) - 2,
            _ => -1,
        },
        _ => -1,
    }
}
