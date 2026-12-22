//! v0.8 Wave 8-2A: the language side of `std::tensor` / `std::ad`.
//!
//! - Index sets and shapes as types: [`dtype_of_ty`], [`shape_axes`],
//!   [`axis_static_size`], [`is_index_set`] (the sealed `Ix` instances:
//!   `Fin[n]`, fieldless enums with `derive(Ix)`, flat tuples, and runtime
//!   sets opened by `tensor::sized`).
//! - The compile-time AD pass ([`ad_pass`]): every `ad::grad` /
//!   `ad::value_and_grad` / `ad::jvp` / `ad::vjp` site in Core IR is traced
//!   on the reference evaluator into a [`DiffGraph`](super::DiffGraph),
//!   differentiated there, and replaced by a closure over an ordinary Core
//!   IR function made of tensor primitives, so the evaluator and the native
//!   back end run the same derivative code.
//! - [`trace_kernels`]: the `@kernel` functions as graphs, for
//!   `ker build --emit-stablehlo`.

use std::collections::HashMap;

use crate::ids::{EffectId, TypeId};
use crate::resolve::Resolved;
use crate::types::{Kind, Scheme, Ty, TyCon};

use super::DType;

/// The tensor parameters of every data type and effect: those a field or
/// operation uses in a tensor's dtype or shape, directly or as the
/// argument of another tensor parameter. The running program keeps such an
/// argument exactly (its dtype and the size of each axis); any other
/// argument is carried as its value type ([`TyCon::carried_as`]). Lowering
/// and the type checker's comparison of effect labels both read this table.
#[derive(Clone, Debug, Default)]
pub struct TensorParams {
    types: HashMap<TypeId, Vec<bool>>,
    effects: HashMap<EffectId, Vec<bool>>,
}

impl TensorParams {
    /// The table for `r`, from the field types of its constructors and the
    /// types of its operations.
    pub fn find(r: &Resolved, ctor_schemes: &[Scheme], op_schemes: &[Scheme]) -> TensorParams {
        let mut tp = TensorParams::default();
        loop {
            let mut changed = false;
            for ti in &r.types {
                let found = tp.uses(ti.ctors.iter().map(|c| &ctor_schemes[c.index()].ty), ti.params.len());
                if found.contains(&true) && tp.types.get(&ti.id) != Some(&found) {
                    tp.types.insert(ti.id, found);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for e in &r.effects {
            let found = tp.uses(e.ops.iter().map(|o| &op_schemes[o.index()].ty), e.params.len());
            if found.contains(&true) {
                tp.effects.insert(e.id, found);
            }
        }
        tp
    }

    /// Whether parameter `idx` of data type `tid` is a tensor parameter.
    pub fn of_type(&self, tid: TypeId, idx: usize) -> bool {
        self.types.get(&tid).and_then(|f| f.get(idx)) == Some(&true)
    }

    /// Whether parameter `idx` of effect `e` is a tensor parameter.
    pub fn of_effect(&self, e: EffectId, idx: usize) -> bool {
        self.effects.get(&e).and_then(|f| f.get(idx)) == Some(&true)
    }

    /// What an effect label keeps of argument `idx` of effect `e` at run
    /// time ([`LabelArg`]).
    pub fn effect_arg(&self, r: &Resolved, e: EffectId, idx: usize) -> LabelArg {
        match r.effect(e).param_kinds.get(idx) {
            Some(Kind::EffectRow) => LabelArg::Nothing,
            Some(Kind::RecordRow) => LabelArg::RecordRow,
            _ if self.of_effect(e, idx) => LabelArg::Exact,
            _ => LabelArg::Value,
        }
    }

    /// What an effect label keeps of argument `idx` of data type `tid` at
    /// run time ([`LabelArg`]).
    pub fn type_arg(&self, r: &Resolved, tid: TypeId, idx: usize) -> LabelArg {
        match r.types[tid.index()].param_kinds.get(idx) {
            Some(Kind::EffectRow) => LabelArg::Nothing,
            _ if is_device_tensor_session(r, tid, idx) => LabelArg::Nothing,
            Some(Kind::RecordRow) => LabelArg::RecordRow,
            _ if self.of_type(tid, idx) => LabelArg::Exact,
            _ => LabelArg::Value,
        }
    }

    /// Which parameters of data type `tid` are tensor parameters (empty
    /// when none is).
    pub fn type_flags(&self, tid: TypeId) -> Vec<bool> {
        self.types.get(&tid).cloned().unwrap_or_default()
    }

    /// Which parameters of effect `e` are tensor parameters (empty when
    /// none is).
    pub fn effect_flags(&self, e: EffectId) -> Vec<bool> {
        self.effects.get(&e).cloned().unwrap_or_default()
    }

    /// Which of `n` parameters the types `tys` use in a tensor parameter's
    /// position.
    fn uses<'a>(&self, tys: impl Iterator<Item = &'a Ty>, n: usize) -> Vec<bool> {
        let mut found = vec![false; n];
        tys.for_each(|t| self.mark(t, false, &mut found));
        found
    }

    /// Mark each `Gen(i)` in `t` that is in a tensor parameter's position
    /// (`rich`: a tensor's dtype or shape, a component of a tuple shape, or
    /// the argument of a tensor parameter).
    fn mark(&self, t: &Ty, rich: bool, found: &mut [bool]) {
        match t {
            Ty::Gen(i) if rich => {
                if let Some(f) = found.get_mut(*i as usize) {
                    *f = true;
                }
            }
            Ty::Tuple(items) => items.iter().for_each(|x| self.mark(x, rich, found)),
            Ty::Con(TyCon::Tensor, args) => args.iter().for_each(|x| self.mark(x, true, found)),
            Ty::Con(TyCon::Adt(tid), args) => args.iter().enumerate().for_each(|(j, x)| self.mark(x, self.of_type(*tid, j), found)),
            Ty::Con(_, args) => args.iter().for_each(|x| self.mark(x, false, found)),
            Ty::Fn(ps, ret, _) => ps.iter().chain([&**ret]).for_each(|x| self.mark(x, false, found)),
            Ty::RowExt(_, args, rest) => args.iter().chain([&**rest]).for_each(|x| self.mark(x, false, found)),
            Ty::Record(row) => self.mark(row, false, found),
            _ => {}
        }
    }
}

/// What the running program keeps of an argument of an effect or of a data
/// type inside an effect label: the one rule that lowering follows to give
/// a label its run-time arguments, and that type checking follows to decide
/// when two labels are one at run time (a function value can't list such
/// labels in the other order than the function it holds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabelArg {
    /// Nothing: an argument of kind effect row (an effect's own, as in
    /// `Run[e]`, or a data type's) and a `DeviceTensor`'s session. Every
    /// site gives it as `()`, so labels that differ only there are one.
    Nothing,
    /// A record over a row parameter, kept as its closed record type.
    RecordRow,
    /// A tensor parameter: its dtype and index sets, exactly.
    Exact,
    /// A value of the argument's type ([`TyCon::carried_as`]).
    Value,
}

/// Whether a handle of effect `e` is the standard library's device session
/// (`Device[d]`), which the running program carries as the session's
/// number, an `Int`.
pub fn is_device_session(r: &Resolved, e: EffectId) -> bool {
    r.effect(e).name == "Device" && r.modules[r.effect(e).module].is_std()
}

/// Whether argument `idx` of data type `tid` is the session of a standard
/// library `DeviceTensor[t, s, d]`, which the running program does not
/// keep.
pub fn is_device_tensor_session(r: &Resolved, tid: TypeId, idx: usize) -> bool {
    idx == 2 && r.types[tid.index()].name == "DeviceTensor" && r.modules[r.types[tid.index()].module].is_std()
}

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

/// `tensor::layernorm` over an input whose last axis `axis` has `m` points,
/// with gamma and beta of shape `gamma` with `n`.
pub fn layernorm_size_mismatch(axis: &str, m: u64, gamma: &str, n: u64) -> String {
    format!("`tensor::layernorm` over last axis `{axis}` (size {m}) does not match gamma/beta shape `{gamma}` (size {n}).")
}

/// The number of elements of a single static axis (`Fin[n]` or a `derive(Ix)`
/// enum); `None` for tuples, runtime sets, or non-index types.
pub fn axis_static_size(r: &Resolved, t: &Ty) -> Option<u64> {
    match t {
        Ty::Con(TyCon::Fin(n), _) => Some(*n),
        Ty::Con(TyCon::Adt(tid), _) if is_ix_enum(r, *tid) => Some(r.ty(*tid).ctors.len() as u64),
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

/// If `t` is a rank-1 tensor shape (either a single axis set or a 1-tuple
/// `(ax,)` of one), return its single axis.
pub fn single_axis_of<'a>(r: &Resolved, t: &'a Ty) -> Option<&'a Ty> {
    match t {
        Ty::Tuple(items) => match items.as_slice() {
            [ax] if is_axis_set(r, ax) => Some(ax),
            _ => None,
        },
        other if is_axis_set(r, other) => Some(other),
        _ => None,
    }
}

/// Validate a single axis inside a tensor shape (including a tuple component).
/// Polymorphic / unresolved variables are checked at their instantiations.
pub fn invalid_axis_reason(r: &Resolved, t: &Ty) -> Option<(&'static str, String, Option<String>)> {
    match t {
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error => None,
        x if is_axis_set(r, x) => None,
        Ty::Tuple(_) | Ty::Con(TyCon::Unit, _) => Some((
            "E_NESTED_INDEX_SET",
            "A tensor shape is an index set or a flat tuple of them, such as `(Fin[2], Fin[3], Fin[4])`; a tuple or `()` inside the shape is not an axis.".to_string(),
            Some("Flatten the shape: `((Fin[2], Fin[3]), Fin[4])` is `(Fin[2], Fin[3], Fin[4])`, and rank-0 `()` cannot be an axis of a tuple shape.".to_string()),
        )),
        _ => Some((
            "E_NESTED_INDEX_SET",
            "A tensor axis must be an index set (`Fin[n]`, a runtime set opened by `tensor::sized`, or a `derive(Ix)` enum).".to_string(),
            Some("Use `Fin[n]`, a fieldless `derive(Ix)` enum, or a runtime index set from `with x <- tensor::sized(...)`.".to_string()),
        )),
    }
}

/// Validate a whole tensor shape `s` in `Tensor[t, s]` / `DeviceTensor[t, s, d]`:
/// `()` (rank 0), any single-axis index set (rank 1), or a flat tuple of
/// single-axis index sets (rank >= 2).
pub fn invalid_tensor_shape(r: &Resolved, shape: &Ty) -> Option<(&'static str, String, Option<String>)> {
    match shape {
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error | Ty::Con(TyCon::Unit, _) => None,
        Ty::Tuple(items) => {
            for item in items {
                if let Some(err) = invalid_axis_reason(r, item) {
                    return Some(err);
                }
            }
            None
        }
        other => invalid_axis_reason(r, other),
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
    match (axis_static_size(r, a), a) {
        (Some(n), _) => n as i64,
        (None, Ty::Con(TyCon::DynFin, args)) => match args.first() {
            Some(Ty::Rigid(v)) => -(*v as i64) - 2,
            _ => -1,
        },
        _ => -1,
    }
}
