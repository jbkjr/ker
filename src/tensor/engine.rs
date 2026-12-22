//! Pure value CPU tensor reference engine: the semantic oracle for
//! `std::tensor` (PLAN_V1.md §3, §8.2 L4).
//!
//! A [`TensorVal`] is an immutable value: a [`DType`], a flat tuple-indexed
//! shape (`Tensor[F32, (b, h, s, d)]` is shape `[b, h, s, d]`, locked Choice
//! 2A) and canonical row-major storage. No operation aliases or mutates an
//! operand; every result is a fresh value.
//!
//! Floating dtypes are computed in `f64` and rounded to the dtype after every
//! primitive operation (IEEE round-to-nearest-even), so `F32`, `BF16` and
//! `F16` results equal what a correctly rounded implementation of that dtype
//! produces for `+ - * / sqrt` (double rounding through `f64` is innocuous
//! because `53 >= 2p + 2` for `p <= 24`; the `f64 -> bf16/f16` conversions go
//! through a round-to-odd `f32` step, so they are correctly rounded too).
//! Integer arithmetic is checked: overflow is an error, never a silent wrap.
//!
//! Law Zero (PLAN_V1.md §8.2): `==` and `cmp` on tensors use the NumPy total
//! order of [`crate::eval::numpy_cmp`] (`-0.0 == 0.0`, every `NaN` equals every
//! `NaN` and sorts last). [`TensorVal::same_bits`] is the bit-exact check.
//!
//! Strict sums ([`TensorVal::sum_strict`]) run in exact row-major index order
//! starting from `-0.0` when non-empty (so `sum([-0.0])` is `-0.0` bit for bit
//! and `sum([-0.0, 0.0])` is `+0.0`), and an empty sum is `+0.0`. The explicit
//! reassociating sum is [`TensorVal::reduce_sum`] (pairwise tree order).

use std::cmp::Ordering;
use std::fmt;

use crate::eval::numpy_cmp;

// ---------------------------------------------------------------------------
// Dtypes and exact low-precision conversions
// ---------------------------------------------------------------------------

/// Element type of a tensor. The default float dtype is `F64`; nothing in the
/// engine assumes `F32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DType {
    F64,
    F32,
    BF16,
    F16,
    I64,
    I32,
    Bool,
}

// Large BF16 magnitudes move from [2^48, 2^128) to [2^-40, 2^40).
// Even squared, with a full tensor's worth of terms, these fit in F32.
// Small rows with tiny eps use the reciprocal scale.
pub(super) const LN_BIG: f64 = (1u64 << 48) as f64;
pub(super) const LN_SCALE: f64 = (1u128 << 88) as f64;

impl DType {
    /// Every dtype, in total-order rank.
    pub const ALL: [DType; 7] = [DType::F64, DType::F32, DType::BF16, DType::F16, DType::I64, DType::I32, DType::Bool];

    pub fn is_float(self) -> bool {
        matches!(self, DType::F64 | DType::F32 | DType::BF16 | DType::F16)
    }

    /// Keep half-precision kernels portable to devices without f64.
    pub(super) fn layernorm_compute(self) -> Self {
        match self {
            DType::F16 | DType::BF16 => DType::F32,
            other => other,
        }
    }

    pub fn is_int(self) -> bool {
        matches!(self, DType::I64 | DType::I32)
    }

    /// Ker-facing name (`F64`, `BF16`, `Bool`, ...).
    pub fn name(self) -> &'static str {
        match self {
            DType::F64 => "F64",
            DType::F32 => "F32",
            DType::BF16 => "BF16",
            DType::F16 => "F16",
            DType::I64 => "I64",
            DType::I32 => "I32",
            DType::Bool => "Bool",
        }
    }

    /// MLIR element type (`f64`, `bf16`, `i1`, ...).
    pub fn mlir(self) -> &'static str {
        match self {
            DType::F64 => "f64",
            DType::F32 => "f32",
            DType::BF16 => "bf16",
            DType::F16 => "f16",
            DType::I64 => "i64",
            DType::I32 => "i32",
            DType::Bool => "i1",
        }
    }

    fn byte_width(self) -> usize {
        match self {
            DType::F64 | DType::I64 => 8,
            DType::F32 | DType::I32 => 4,
            DType::BF16 | DType::F16 => 2,
            DType::Bool => 1,
        }
    }

    /// Unit roundoff `u = 2^-p` (`p` counts the implicit bit); `0` for exact
    /// integer and boolean dtypes.
    pub fn unit_roundoff(self) -> f64 {
        match self {
            DType::F64 => 2f64.powi(-53),
            DType::F32 => 2f64.powi(-24),
            DType::F16 => 2f64.powi(-11),
            DType::BF16 => 2f64.powi(-8),
            DType::I64 | DType::I32 | DType::Bool => 0.0,
        }
    }

    /// Round an `f64` to the nearest value of this float dtype (ties to even),
    /// returned as the exactly representable `f64`. Identity on `F64` and on
    /// non-float dtypes.
    pub fn round(self, x: f64) -> f64 {
        match self {
            DType::F32 => x as f32 as f64,
            DType::BF16 => bf16_to_f32(f64_to_bf16(x)) as f64,
            DType::F16 => f16_to_f32(f64_to_f16(x)) as f64,
            _ => x,
        }
    }

    fn int_range(self) -> (i128, i128) {
        match self {
            DType::I32 => (i32::MIN as i128, i32::MAX as i128),
            DType::Bool => (0, 1),
            _ => (i64::MIN as i128, i64::MAX as i128),
        }
    }

    fn checked_add_int(self, a: i64, b: i64) -> Option<i64> {
        match self {
            DType::I32 => i32::try_from(a).ok()?.checked_add(i32::try_from(b).ok()?).map(i64::from),
            DType::I64 => a.checked_add(b),
            _ => None,
        }
    }

    fn checked_mul_int(self, a: i64, b: i64) -> Option<i64> {
        match self {
            DType::I32 => i32::try_from(a).ok()?.checked_mul(i32::try_from(b).ok()?).map(i64::from),
            DType::I64 => a.checked_mul(b),
            _ => None,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// `f32 -> bf16` with IEEE round-to-nearest-even. `NaN` stays a quiet `NaN`
/// with its sign; overflow rounds to `±Inf`; subnormals round on the bf16
/// subnormal grid (bf16 shares the f32 exponent range).
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// Exact `bf16 -> f32`.
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// `f32 -> f16` with IEEE round-to-nearest-even, including the f16 subnormal
/// range, overflow to `±Inf`, and quiet `NaN` (sign and top payload kept).
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x7f_ffff;
    if exp == 0xff {
        if man == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((man >> 13) as u16 & 0x03ff);
    }
    let e = exp - 127;
    if e > 15 {
        return sign | 0x7c00;
    }
    if e >= -14 {
        let mut h = (((e + 15) as u32) << 10) | (man >> 13);
        let rem = man & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
            h += 1; // a carry rolls correctly into the exponent (or to Inf)
        }
        return sign | h as u16;
    }
    if e < -25 {
        return sign; // below half the smallest subnormal (also f32 subnormals)
    }
    let full = man | 0x80_0000;
    let shift = (-(e + 1)) as u32; // 14..=24
    let mut h = full >> shift;
    let rem = full & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    if rem > half || (rem == half && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

/// Exact `f16 -> f32` (subnormals, `±Inf`, `NaN` payloads).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    if exp == 0 {
        let v = man as f32 * 2f32.powi(-24);
        return if sign != 0 { -v } else { v };
    }
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (man << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (man << 13))
}

/// `f64 -> f32` rounding to odd: truncate toward zero and set the last bit
/// when inexact. Followed by a round-to-nearest-even to a format with at least
/// two fewer significand bits it yields the correctly rounded result.
fn f64_to_f32_round_odd(x: f64) -> f32 {
    if !x.is_finite() {
        return x as f32;
    }
    let t = x as f32;
    if t as f64 == x {
        return t;
    }
    let mut bits = t.to_bits();
    if (t as f64).abs() > x.abs() {
        bits -= 1; // step toward zero (sign-magnitude); Inf steps to MAX
    }
    f32::from_bits(bits | 1)
}

/// `i64 -> f64` rounding to odd: exact for `|x| < 2^53`, otherwise keeps the
/// top 53 bits and sets bit 0 when any shifted-out bit was 1. Followed by RNE
/// (or another round-to-odd + RNE) to `f32`/`bf16`/`f16`, it yields the
/// single-rounded IEEE 754 result for all 2^64 `i64` inputs.
fn i64_to_f64_round_odd(x: i64) -> f64 {
    let mut u = x.unsigned_abs();
    if u < (1u64 << 53) {
        return x as f64;
    }
    let mut shift = 0u32;
    let mut rem = 0u64;
    while u >= (1u64 << 53) {
        rem |= u & 1;
        u >>= 1;
        shift += 1;
    }
    if rem != 0 {
        u |= 1;
    }
    let d = (u as f64) * ((1u64 << shift) as f64);
    if x < 0 { -d } else { d }
}

/// Correctly rounded `f64 -> bf16` (no double-rounding error).
pub fn f64_to_bf16(x: f64) -> u16 {
    f32_to_bf16(f64_to_f32_round_odd(x))
}

/// Correctly rounded `f64 -> f16` (no double-rounding error).
pub fn f64_to_f16(x: f64) -> u16 {
    f32_to_f16(f64_to_f32_round_odd(x))
}

// ---------------------------------------------------------------------------
// Errors, scalars, shapes
// ---------------------------------------------------------------------------

/// A tensor operation that cannot produce a value. Never a panic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensorError {
    Shape(String),
    /// An index outside `0 <= index < dim` (gather never clamps).
    Bounds { axis: usize, index: i64, dim: usize },
    DType(String),
    Overflow(String),
    DivZero(String),
    Conversion(String),
    Invalid(String),
}

impl TensorError {
    pub fn code(&self) -> &'static str {
        match self {
            TensorError::Shape(_) => "E_TENSOR_SHAPE",
            TensorError::Bounds { .. } => "E_TENSOR_BOUNDS",
            TensorError::DType(_) => "E_TENSOR_DTYPE",
            TensorError::Overflow(_) => "E_TENSOR_OVERFLOW",
            TensorError::DivZero(_) => "E_TENSOR_DIVZERO",
            TensorError::Conversion(_) => "E_TENSOR_CONVERSION",
            TensorError::Invalid(_) => "E_TENSOR_INVALID",
        }
    }
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorError::Shape(m)
            | TensorError::DType(m)
            | TensorError::Overflow(m)
            | TensorError::DivZero(m)
            | TensorError::Conversion(m)
            | TensorError::Invalid(m) => {
                write!(f, "{}: {}", self.code(), m)
            }
            TensorError::Bounds { axis, index, dim } => {
                write!(f, "{}: index {} out of bounds for axis {} of size {}", self.code(), index, axis, dim)
            }
        }
    }
}

impl std::error::Error for TensorError {}

pub type TResult<T> = Result<T, TensorError>;

fn shape_err<T>(msg: String) -> TResult<T> {
    Err(TensorError::Shape(msg))
}

/// One element of a tensor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    F(f64),
    I(i64),
    B(bool),
}

impl Scalar {
    pub fn as_f64(self) -> f64 {
        match self {
            Scalar::F(x) => x,
            Scalar::I(i) => i as f64,
            Scalar::B(b) => b as u8 as f64,
        }
    }
}

/// Overflow-checked element count of a shape (any zero dim gives 0).
pub fn numel(shape: &[usize]) -> TResult<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    let mut n: usize = 1;
    for &d in shape {
        n = n
            .checked_mul(d)
            .ok_or_else(|| TensorError::Overflow(format!("element count of shape {:?} overflows", shape)))?;
    }
    if n > (isize::MAX as usize) / 16 {
        return Err(TensorError::Overflow(format!("element count of shape {:?} exceeds the address space", shape)));
    }
    Ok(n)
}

fn max_tensor_bytes() -> usize {
    let mut cap: usize = if usize::BITS >= 64 {
        4usize << 30
    } else {
        usize::MAX / 4
    };
    if let Ok(s) = std::env::var("KER_MEM_LIMIT_MB") {
        if let Ok(mb) = s.trim().parse::<u64>() {
            if mb > 0 {
                let lim = mb.saturating_mul(1024 * 1024);
                if let Ok(lim_u) = usize::try_from(lim) {
                    cap = cap.min(lim_u);
                }
            }
        }
    }
    cap
}

fn alloc_numel(shape: &[usize]) -> TResult<usize> {
    let n = numel(shape)?;
    if n > max_tensor_bytes() / 8 {
        return Err(TensorError::Overflow(format!(
            "tensor allocation for shape {:?} exceeds memory limit",
            shape
        )));
    }
    Ok(n)
}

/// Row-major strides (in elements).
pub fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1].saturating_mul(shape[i + 1]);
    }
    s
}

/// NumPy broadcasting of two shapes.
pub fn broadcast_shapes(a: &[usize], b: &[usize]) -> TResult<Vec<usize>> {
    let r = a.len().max(b.len());
    let mut out = vec![0; r];
    for i in 0..r {
        let da = if i + a.len() >= r { a[i + a.len() - r] } else { 1 };
        let db = if i + b.len() >= r { b[i + b.len() - r] } else { 1 };
        out[i] = if da == db || db == 1 {
            da
        } else if da == 1 {
            db
        } else {
            return shape_err(format!("shapes {:?} and {:?} do not broadcast", a, b));
        };
    }
    numel(&out)?;
    Ok(out)
}

/// The operands of a surface elementwise operation (the operators, `lt`,
/// `gt`, `select`) have one shape, as their types say. Only an operation
/// that asks for it stretches a tensor (`BroadcastTo`, `Scale`, `Full`);
/// the methods of [`TensorVal`] below broadcast, for [`super::DiffGraph`].
pub fn one_shape(op: &str, shapes: &[&[usize]]) -> TResult<()> {
    match shapes.windows(2).find(|w| w[0] != w[1]) {
        None => Ok(()),
        Some(w) => shape_err(format!("`{}` needs tensors of one shape, got {:?} and {:?}", op, w[0], w[1])),
    }
}

/// Whether `from` broadcasts to `to` under NumPy rules.
pub fn broadcasts_to(from: &[usize], to: &[usize]) -> bool {
    from.len() <= to.len()
        && from.iter().enumerate().all(|(i, &d)| d == 1 || d == to[i + to.len() - from.len()])
}

fn bump(idx: &mut [usize], shape: &[usize]) {
    for d in (0..shape.len()).rev() {
        idx[d] += 1;
        if idx[d] < shape[d] {
            return;
        }
        idx[d] = 0;
    }
}

/// For each row-major element of `out`, the flat index of the broadcast
/// source element of a tensor of shape `inp`.
fn bcast_map(inp: &[usize], out: &[usize]) -> Vec<usize> {
    let n: usize = out.iter().product();
    let off = out.len() - inp.len();
    let st = row_major_strides(inp);
    let mut idx = vec![0usize; out.len()];
    let mut map = Vec::with_capacity(n);
    for _ in 0..n {
        let mut f = 0;
        for d in 0..inp.len() {
            if inp[d] != 1 {
                f += idx[d + off] * st[d];
            }
        }
        map.push(f);
        bump(&mut idx, out);
    }
    map
}

/// Comparison direction of an elementwise compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpDir {
    Lt,
    Le,
    Eq,
    Ne,
    Gt,
    Ge,
}

impl CmpDir {
    pub fn holds(self, o: Ordering) -> bool {
        match self {
            CmpDir::Lt => o == Ordering::Less,
            CmpDir::Le => o != Ordering::Greater,
            CmpDir::Eq => o == Ordering::Equal,
            CmpDir::Ne => o != Ordering::Equal,
            CmpDir::Gt => o == Ordering::Greater,
            CmpDir::Ge => o != Ordering::Less,
        }
    }

    pub fn mlir(self) -> &'static str {
        match self {
            CmpDir::Lt => "LT",
            CmpDir::Le => "LE",
            CmpDir::Eq => "EQ",
            CmpDir::Ne => "NE",
            CmpDir::Gt => "GT",
            CmpDir::Ge => "GE",
        }
    }
}

/// Summation order of a reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SumMode {
    /// Exact left-to-right row-major order from `-0.0` (empty: `+0.0`).
    Strict,
    /// Explicitly reassociating pairwise tree (models a parallel `reduce`).
    Pairwise,
}

/// Dimension numbers of a `dot_general` (StableHLO semantics: the result is
/// `batch ++ lhs free ++ rhs free`, free dims in ascending order).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct DotDims {
    pub lhs_batch: Vec<usize>,
    pub rhs_batch: Vec<usize>,
    pub lhs_contract: Vec<usize>,
    pub rhs_contract: Vec<usize>,
}

impl DotDims {
    /// Plain 2-D matmul `[m, k] x [k, n]`.
    pub fn matmul() -> Self {
        DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }
    }

    /// Free (non-batch, non-contracting) dims of a side, ascending.
    pub fn free(rank: usize, batch: &[usize], contract: &[usize]) -> Vec<usize> {
        (0..rank).filter(|d| !batch.contains(d) && !contract.contains(d)).collect()
    }
}

/// Result shape of a `dot_general`, validating every dimension number.
pub fn dot_general_shape(a: &[usize], b: &[usize], dims: &DotDims) -> TResult<Vec<usize>> {
    if dims.lhs_batch.len() != dims.rhs_batch.len() || dims.lhs_contract.len() != dims.rhs_contract.len() {
        return shape_err("dot_general: batch/contracting dimension lists differ in length".into());
    }
    let check_side = |rank: usize, batch: &[usize], contract: &[usize], side: &str| -> TResult<()> {
        let mut seen = vec![false; rank];
        for &d in batch.iter().chain(contract) {
            if d >= rank || seen[d] {
                return shape_err(format!("dot_general: invalid or repeated {} dimension {}", side, d));
            }
            seen[d] = true;
        }
        Ok(())
    };
    check_side(a.len(), &dims.lhs_batch, &dims.lhs_contract, "lhs")?;
    check_side(b.len(), &dims.rhs_batch, &dims.rhs_contract, "rhs")?;
    for (&l, &r) in dims.lhs_batch.iter().zip(&dims.rhs_batch).chain(dims.lhs_contract.iter().zip(&dims.rhs_contract)) {
        if a[l] != b[r] {
            return shape_err(format!("dot_general: lhs dim {} (size {}) does not match rhs dim {} (size {})", l, a[l], r, b[r]));
        }
    }
    let mut out: Vec<usize> = dims.lhs_batch.iter().map(|&d| a[d]).collect();
    out.extend(DotDims::free(a.len(), &dims.lhs_batch, &dims.lhs_contract).iter().map(|&d| a[d]));
    out.extend(DotDims::free(b.len(), &dims.rhs_batch, &dims.rhs_contract).iter().map(|&d| b[d]));
    numel(&out)?;
    Ok(out)
}

/// 2-D convolution configuration (NCHW input, OIHW kernel).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConvCfg {
    pub stride: [usize; 2],
    /// `(low, high)` zero padding per spatial dim.
    pub padding: [(usize, usize); 2],
}

impl ConvCfg {
    pub fn new(stride: [usize; 2], padding: [(usize, usize); 2]) -> Self {
        ConvCfg { stride, padding }
    }

    /// Output spatial size for an input size and kernel size along `axis`.
    pub fn out_size(&self, axis: usize, input: usize, kernel: usize) -> TResult<usize> {
        let s = self.stride[axis];
        if s == 0 {
            return Err(TensorError::Invalid("conv2d: stride must be positive".into()));
        }
        let (lo, hi) = self.padding[axis];
        let padded = input
            .checked_add(lo)
            .and_then(|v| v.checked_add(hi))
            .ok_or_else(|| TensorError::Overflow("conv2d: padded size overflows".into()))?;
        if kernel == 0 || padded < kernel {
            return shape_err(format!("conv2d: kernel {} larger than padded input {} (or empty)", kernel, padded));
        }
        Ok((padded - kernel) / s + 1)
    }
}

/// `[N, C_in, H, W] x [C_out, C_in, KH, KW] -> [N, C_out, Ho, Wo]`.
pub fn conv2d_shape(x: &[usize], w: &[usize], cfg: &ConvCfg) -> TResult<Vec<usize>> {
    if x.len() != 4 || w.len() != 4 {
        return shape_err(format!("conv2d expects NCHW x OIHW, got {:?} and {:?}", x, w));
    }
    if x[1] != w[1] {
        return shape_err(format!("conv2d: input channels {} != kernel input channels {}", x[1], w[1]));
    }
    let ho = cfg.out_size(0, x[2], w[2])?;
    let wo = cfg.out_size(1, x[3], w[3])?;
    let out = vec![x[0], w[0], ho, wo];
    numel(&out)?;
    Ok(out)
}

/// `take`-style gather shape: `x[..axis] ++ indices ++ x[axis+1..]`.
pub fn gather_shape(x: &[usize], idx: &[usize], axis: usize) -> TResult<Vec<usize>> {
    if axis >= x.len() {
        return shape_err(format!("gather: axis {} out of range for rank {}", axis, x.len()));
    }
    let mut out = x[..axis].to_vec();
    out.extend_from_slice(idx);
    out.extend_from_slice(&x[axis + 1..]);
    numel(&out)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Storage and the tensor value
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Data {
    F(Vec<f64>),
    I(Vec<i64>),
    B(Vec<bool>),
}

impl Data {
    fn len(&self) -> usize {
        match self {
            Data::F(v) => v.len(),
            Data::I(v) => v.len(),
            Data::B(v) => v.len(),
        }
    }

    fn take(&self, idx: &[usize]) -> Data {
        match self {
            Data::F(v) => Data::F(idx.iter().map(|&i| v[i]).collect()),
            Data::I(v) => Data::I(idx.iter().map(|&i| v[i]).collect()),
            Data::B(v) => Data::B(idx.iter().map(|&i| v[i]).collect()),
        }
    }
}

/// Numeric view used by contractions (`dot_general`, convolutions).
///
/// The locked accumulation rule (v1.1-rc2, Fable FB-1), shared bit for bit
/// by the C runtime and the device plugins' reference evaluator: a float
/// contraction accumulates its products in `f64` from `0.0`, in row-major
/// contracting order, and rounds to the result dtype once per output
/// element (`finish`). Integers accumulate in checked `i64` at their width.
trait Ring: Copy {
    fn zero() -> Self;
    fn mul(self, o: Self, dt: DType) -> Option<Self>;
    fn add(self, o: Self, dt: DType) -> Option<Self>;
    /// The accumulated value at the result dtype.
    fn finish(self, dt: DType) -> Self;
}

impl Ring for f64 {
    fn zero() -> Self {
        0.0
    }
    fn mul(self, o: Self, _: DType) -> Option<Self> {
        Some(self * o)
    }
    fn add(self, o: Self, _: DType) -> Option<Self> {
        Some(self + o)
    }
    fn finish(self, dt: DType) -> Self {
        dt.round(self)
    }
}

impl Ring for i64 {
    fn zero() -> Self {
        0
    }
    fn finish(self, _: DType) -> Self {
        self
    }
    fn mul(self, o: Self, dt: DType) -> Option<Self> {
        dt.checked_mul_int(self, o)
    }
    fn add(self, o: Self, dt: DType) -> Option<Self> {
        dt.checked_add_int(self, o)
    }
}

enum Nums {
    F(Vec<f64>),
    I(Vec<i64>),
}

// Widen a narrow IEEE NaN by shifting the sign and fraction directly.
// A floating-point cast can quiet signaling NaNs and change their wire bits.
fn widen_wire_nan(raw: u64, fraction_bits: u32, sign_bit: u32) -> f64 {
    let sign = (raw >> sign_bit) << 63;
    let fraction = (raw & ((1 << fraction_bits) - 1)) << (52 - fraction_bits);
    f64::from_bits(sign | 0x7ff0_0000_0000_0000 | fraction)
}

fn narrow_wire_nan(value: f64, fraction_bits: u32, sign_bit: u32) -> u64 {
    let raw = value.to_bits();
    let sign = (raw >> 63) << sign_bit;
    let fraction = ((raw & 0x000f_ffff_ffff_ffff) >> (52 - fraction_bits)).max(1);
    let exponent = ((1 << (sign_bit - fraction_bits)) - 1) << fraction_bits;
    sign | exponent | fraction
}

/// An immutable tensor value with canonical row-major storage.
#[derive(Clone, Debug)]
pub struct TensorVal {
    dtype: DType,
    shape: Vec<usize>,
    data: Data,
}

impl TensorVal {
    fn build(dtype: DType, shape: Vec<usize>, data: Data) -> TResult<Self> {
        let n = numel(&shape)?;
        if data.len() != n {
            return shape_err(format!("shape {:?} needs {} elements, got {}", shape, n, data.len()));
        }
        let data = match (dtype, data) {
            (dt, Data::F(v)) if dt.is_float() => Data::F(v.into_iter().map(|x| dt.round(x)).collect()),
            (dt, Data::I(v)) if dt.is_int() => {
                let (lo, hi) = dt.int_range();
                if let Some(x) = v.iter().find(|&&x| (x as i128) < lo || (x as i128) > hi) {
                    return Err(TensorError::Overflow(format!("{} does not fit {}", x, dt)));
                }
                Data::I(v)
            }
            (DType::Bool, Data::B(v)) => Data::B(v),
            (dt, _) => return Err(TensorError::DType(format!("storage does not match dtype {}", dt))),
        };
        Ok(TensorVal { dtype, shape, data })
    }

    /// Decode exact row-major bits in the little-endian wire representation.
    pub fn from_le_bytes(dtype: DType, shape: &[usize], bytes: &[u8]) -> TResult<Self> {
        let n = numel(shape)?;
        let width = dtype.byte_width();
        if n.checked_mul(width) != Some(bytes.len()) {
            return shape_err(format!("shape {shape:?} with dtype {dtype} needs {n} elements of {width} bytes, got {} bytes", bytes.len()));
        }
        alloc_numel(shape)?;
        let chunks = bytes.chunks_exact(width);
        let data = match dtype {
            DType::F64 => Data::F(chunks.map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect()),
            DType::F32 => Data::F(chunks.map(|b| {
                let bits = u32::from_le_bytes(b.try_into().unwrap());
                if bits & 0x7fff_ffff > 0x7f80_0000 {
                    widen_wire_nan(u64::from(bits), 23, 31)
                } else {
                    f32::from_bits(bits) as f64
                }
            }).collect()),
            DType::BF16 | DType::F16 => Data::F(chunks.map(|b| {
                let bits = u16::from_le_bytes(b.try_into().unwrap());
                if dtype == DType::BF16 {
                    if bits & 0x7fff > 0x7f80 { widen_wire_nan(u64::from(bits), 7, 15) } else { bf16_to_f32(bits) as f64 }
                } else if bits & 0x7fff > 0x7c00 {
                    widen_wire_nan(u64::from(bits), 10, 15)
                } else {
                    f16_to_f32(bits) as f64
                }
            }).collect()),
            DType::I64 => Data::I(chunks.map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect()),
            DType::I32 => Data::I(chunks.map(|b| i64::from(i32::from_le_bytes(b.try_into().unwrap()))).collect()),
            DType::Bool => {
                if bytes.iter().any(|&b| b > 1) {
                    return shape_err("Bool tensor bytes must be 0 or 1".into());
                }
                Data::B(bytes.iter().map(|&b| b == 1).collect())
            }
        };
        // `build` rounds arithmetic results, which would quiet wire NaNs.
        Ok(Self { dtype, shape: shape.to_vec(), data })
    }

    /// Encode exact row-major bits in the little-endian wire representation.
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let width = self.dtype.byte_width();
        let mut bytes = Vec::with_capacity(self.numel() * width);
        for i in 0..self.numel() {
            bytes.extend_from_slice(&self.bits(i).to_le_bytes()[..width]);
        }
        bytes
    }

    /// An `F64` tensor.
    pub fn from_f64(shape: &[usize], data: Vec<f64>) -> TResult<Self> {
        Self::build(DType::F64, shape.to_vec(), Data::F(data))
    }

    /// A tensor of any dtype from `f64` values: floats are rounded to the
    /// dtype, integers must be integral and in range, `Bool` is `x != 0`.
    pub fn from_f64_as(dtype: DType, shape: &[usize], data: Vec<f64>) -> TResult<Self> {
        let d = if dtype.is_float() {
            Data::F(data)
        } else if dtype.is_int() {
            let mut out = Vec::with_capacity(data.len());
            for x in data {
                if !x.is_finite() || x.fract() != 0.0 || x < -9.223372036854776e18 || x >= 9.223372036854776e18 {
                    return Err(TensorError::Invalid(format!("{} is not an {} value", x, dtype)));
                }
                out.push(x as i64);
            }
            Data::I(out)
        } else {
            Data::B(data.into_iter().map(|x| x != 0.0).collect())
        };
        Self::build(dtype, shape.to_vec(), d)
    }

    pub fn from_f32(shape: &[usize], data: Vec<f32>) -> TResult<Self> {
        Self::build(DType::F32, shape.to_vec(), Data::F(data.into_iter().map(|x| x as f64).collect()))
    }

    pub fn from_i64(shape: &[usize], data: Vec<i64>) -> TResult<Self> {
        Self::build(DType::I64, shape.to_vec(), Data::I(data))
    }

    pub fn from_i32(shape: &[usize], data: Vec<i32>) -> TResult<Self> {
        Self::build(DType::I32, shape.to_vec(), Data::I(data.into_iter().map(|x| x as i64).collect()))
    }

    pub fn from_bool(shape: &[usize], data: Vec<bool>) -> TResult<Self> {
        Self::build(DType::Bool, shape.to_vec(), Data::B(data))
    }

    /// A rank-0 tensor.
    pub fn scalar(dtype: DType, x: f64) -> TResult<Self> {
        Self::from_f64_as(dtype, &[], vec![x])
    }

    /// A rank-0 `F64` tensor.
    pub fn scalar_f64(x: f64) -> Self {
        TensorVal { dtype: DType::F64, shape: vec![], data: Data::F(vec![x]) }
    }

    pub fn full(dtype: DType, shape: &[usize], value: f64) -> TResult<Self> {
        let n = alloc_numel(shape)?;
        Self::from_f64_as(dtype, shape, vec![value; n])
    }

    pub fn full_i64(dtype: DType, shape: &[usize], value: i64) -> TResult<Self> {
        if !dtype.is_int() {
            return Err(TensorError::DType(format!("full_i64 needs an integer dtype, got {}", dtype)));
        }
        let (lo, hi) = dtype.int_range();
        if (value as i128) < lo || (value as i128) > hi {
            return Err(TensorError::Overflow(format!("{} does not fit {}", value, dtype)));
        }
        let n = alloc_numel(shape)?;
        Self::build(dtype, shape.to_vec(), Data::I(vec![value; n]))
    }

    pub fn scalar_i64(dtype: DType, value: i64) -> TResult<Self> {
        Self::full_i64(dtype, &[], value)
    }

    /// `+0.0` / `0` / `false` everywhere.
    pub fn zeros(dtype: DType, shape: &[usize]) -> TResult<Self> {
        Self::full(dtype, shape, 0.0)
    }

    pub fn ones(dtype: DType, shape: &[usize]) -> TResult<Self> {
        Self::full(dtype, shape, 1.0)
    }

    /// `[0, 1, ..., n-1]` as a rank-1 tensor.
    pub fn arange(dtype: DType, n: usize) -> TResult<Self> {
        if dtype == DType::Bool && n > 2 {
            return Err(TensorError::DType("arange over Bool needs n <= 2".into()));
        }
        alloc_numel(&[n])?;
        Self::from_f64_as(dtype, &[n], (0..n).map(|i| i as f64).collect())
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.len() == 0
    }

    /// Every element as `f64` (`Bool` as `0`/`1`).
    pub fn to_f64_vec(&self) -> Vec<f64> {
        match &self.data {
            Data::F(v) => v.clone(),
            Data::I(v) => v.iter().map(|&x| x as f64).collect(),
            Data::B(v) => v.iter().map(|&b| b as u8 as f64).collect(),
        }
    }

    pub fn f64_data(&self) -> Option<&[f64]> {
        match &self.data {
            Data::F(v) => Some(v),
            _ => None,
        }
    }

    pub fn i64_data(&self) -> Option<&[i64]> {
        match &self.data {
            Data::I(v) => Some(v),
            _ => None,
        }
    }

    pub fn bool_data(&self) -> Option<&[bool]> {
        match &self.data {
            Data::B(v) => Some(v),
            _ => None,
        }
    }

    fn at(&self, i: usize) -> Scalar {
        match &self.data {
            Data::F(v) => Scalar::F(v[i]),
            Data::I(v) => Scalar::I(v[i]),
            Data::B(v) => Scalar::B(v[i]),
        }
    }

    /// The element at a multi-index (bounds-checked).
    pub fn get(&self, index: &[usize]) -> TResult<Scalar> {
        if index.len() != self.rank() {
            return shape_err(format!("index {:?} has wrong rank for shape {:?}", index, self.shape));
        }
        let st = row_major_strides(&self.shape);
        let mut f = 0;
        for (axis, (&i, &d)) in index.iter().zip(&self.shape).enumerate() {
            if i >= d {
                return Err(TensorError::Bounds { axis, index: i as i64, dim: d });
            }
            f += i * st[axis];
        }
        Ok(self.at(f))
    }

    /// The single element of a one-element tensor.
    pub fn item(&self) -> Option<Scalar> {
        (self.numel() == 1).then(|| self.at(0))
    }

    /// The bit pattern of element `i` in the dtype's own width.
    pub fn bits(&self, i: usize) -> u64 {
        match (&self.data, self.dtype) {
            (Data::F(v), DType::F64) => v[i].to_bits(),
            (Data::F(v), DType::F32) if v[i].is_nan() => narrow_wire_nan(v[i], 23, 31),
            (Data::F(v), DType::BF16) if v[i].is_nan() => narrow_wire_nan(v[i], 7, 15),
            (Data::F(v), DType::F16) if v[i].is_nan() => narrow_wire_nan(v[i], 10, 15),
            (Data::F(v), DType::F32) => (v[i] as f32).to_bits() as u64,
            (Data::F(v), DType::BF16) => f64_to_bf16(v[i]) as u64,
            (Data::F(v), _) => f64_to_f16(v[i]) as u64,
            (Data::I(v), _) => v[i] as u64,
            (Data::B(v), _) => v[i] as u64,
        }
    }

    /// Bit-exact equality: same dtype, shape and element bit patterns
    /// (distinguishes `-0.0` from `0.0` and `NaN` payloads).
    pub fn same_bits(&self, other: &TensorVal) -> bool {
        self.dtype == other.dtype
            && self.shape == other.shape
            && (0..self.numel()).all(|i| self.bits(i) == other.bits(i))
    }

    fn elem_cmp(&self, other: &TensorVal, i: usize, j: usize) -> Ordering {
        match (&self.data, &other.data) {
            (Data::F(a), Data::F(b)) => numpy_cmp(a[i], b[j]),
            (Data::I(a), Data::I(b)) => a[i].cmp(&b[j]),
            (Data::B(a), Data::B(b)) => a[i].cmp(&b[j]),
            _ => self.at(i).as_f64().partial_cmp(&other.at(j).as_f64()).unwrap_or(Ordering::Equal),
        }
    }

    fn with_data(&self, shape: Vec<usize>, data: Data) -> TensorVal {
        TensorVal { dtype: self.dtype, shape, data }
    }

    fn floats(&self, op: &str) -> TResult<&[f64]> {
        match &self.data {
            Data::F(v) => Ok(v),
            _ => Err(TensorError::DType(format!("{} needs a float tensor, got {}", op, self.dtype))),
        }
    }

    fn nums(&self, op: &str) -> TResult<Nums> {
        match &self.data {
            Data::F(v) => Ok(Nums::F(v.clone())),
            Data::I(v) => Ok(Nums::I(v.clone())),
            Data::B(_) => Err(TensorError::DType(format!("{} is not defined on Bool tensors", op))),
        }
    }

    fn from_nums(dtype: DType, shape: Vec<usize>, n: Nums, op: &str) -> TResult<Self> {
        match n {
            Nums::F(v) => Self::build(dtype, shape, Data::F(v)),
            Nums::I(v) => {
                let (lo, hi) = dtype.int_range();
                for &x in &v {
                    if (x as i128) < lo || (x as i128) > hi {
                        return Err(TensorError::Overflow(format!("{}: {} overflows {}", op, x, dtype)));
                    }
                }
                Self::build(dtype, shape, Data::I(v))
            }
        }
    }

    fn same_dtype(&self, other: &TensorVal, op: &str) -> TResult<()> {
        if self.dtype != other.dtype {
            return Err(TensorError::DType(format!("{}: dtype {} vs {}", op, self.dtype, other.dtype)));
        }
        Ok(())
    }

    // -- elementwise ------------------------------------------------------

    fn unary_float(&self, op: &str, f: impl Fn(f64) -> f64) -> TResult<Self> {
        let v = self.floats(op)?;
        Self::build(self.dtype, self.shape.clone(), Data::F(v.iter().map(|&x| f(x)).collect()))
    }

    fn unary_num(&self, op: &str, ff: impl Fn(f64) -> f64, fi: impl Fn(i64) -> Option<i64>) -> TResult<Self> {
        match &self.data {
            Data::F(v) => Self::build(self.dtype, self.shape.clone(), Data::F(v.iter().map(|&x| ff(x)).collect())),
            Data::I(v) => {
                let mut out = Vec::with_capacity(v.len());
                for &x in v {
                    out.push(fi(x).ok_or_else(|| TensorError::Overflow(format!("{}({}) overflows", op, x)))?);
                }
                Self::build(self.dtype, self.shape.clone(), Data::I(out))
            }
            Data::B(_) => Err(TensorError::DType(format!("{} is not defined on Bool tensors", op))),
        }
    }

    pub fn neg(&self) -> TResult<Self> {
        self.unary_num("neg", |x| -x, |x| x.checked_neg())
    }

    pub fn abs(&self) -> TResult<Self> {
        self.unary_num("abs", f64::abs, |x| x.checked_abs())
    }

    /// `max(x, 0)`; `NaN` propagates; `relu(-0.0)` is `+0.0`.
    pub fn relu(&self) -> TResult<Self> {
        self.unary_num("relu", |x| if x > 0.0 || x.is_nan() { x } else { 0.0 }, |x| Some(x.max(0)))
    }

    pub fn exp(&self) -> TResult<Self> {
        self.unary_float("exp", f64::exp)
    }

    pub fn log(&self) -> TResult<Self> {
        self.unary_float("log", f64::ln)
    }

    pub fn sqrt(&self) -> TResult<Self> {
        self.unary_float("sqrt", f64::sqrt)
    }

    pub fn tanh(&self) -> TResult<Self> {
        self.unary_float("tanh", f64::tanh)
    }

    pub fn sin(&self) -> TResult<Self> {
        self.unary_float("sin", f64::sin)
    }

    pub fn cos(&self) -> TResult<Self> {
        self.unary_float("cos", f64::cos)
    }

    fn binary(
        &self,
        other: &TensorVal,
        op: &str,
        ff: impl Fn(f64, f64) -> f64,
        fi: impl Fn(i64, i64) -> TResult<i64>,
    ) -> TResult<Self> {
        self.same_dtype(other, op)?;
        let shape = broadcast_shapes(&self.shape, &other.shape)?;
        alloc_numel(&shape)?;
        let ma = bcast_map(&self.shape, &shape);
        let mb = bcast_map(&other.shape, &shape);
        let data = match (&self.data, &other.data) {
            (Data::F(a), Data::F(b)) => Data::F(ma.iter().zip(&mb).map(|(&i, &j)| ff(a[i], b[j])).collect()),
            (Data::I(a), Data::I(b)) => {
                let mut out = Vec::with_capacity(ma.len());
                for (&i, &j) in ma.iter().zip(&mb) {
                    out.push(fi(a[i], b[j])?);
                }
                Data::I(out)
            }
            _ => return Err(TensorError::DType(format!("{} is not defined on Bool tensors", op))),
        };
        Self::build(self.dtype, shape, data)
    }

    pub fn add(&self, other: &TensorVal) -> TResult<Self> {
        self.binary(other, "add", |a, b| a + b, |a, b| a.checked_add(b).ok_or_else(|| ovf("add", a, b)))
    }

    pub fn sub(&self, other: &TensorVal) -> TResult<Self> {
        self.binary(other, "sub", |a, b| a - b, |a, b| a.checked_sub(b).ok_or_else(|| ovf("sub", a, b)))
    }

    pub fn mul(&self, other: &TensorVal) -> TResult<Self> {
        self.binary(other, "mul", |a, b| a * b, |a, b| a.checked_mul(b).ok_or_else(|| ovf("mul", a, b)))
    }

    /// Float division is IEEE; integer division truncates toward zero
    /// (StableHLO `divide`) and division by zero is an error.
    pub fn div(&self, other: &TensorVal) -> TResult<Self> {
        self.binary(other, "div", |a, b| a / b, |a, b| {
            if b == 0 {
                Err(TensorError::DivZero("integer division by zero".into()))
            } else {
                a.checked_div(b).ok_or_else(|| ovf("div", a, b))
            }
        })
    }

    /// `x^p`; integer powers need a non-negative exponent.
    pub fn pow(&self, other: &TensorVal) -> TResult<Self> {
        self.binary(other, "pow", f64::powf, |a, b| {
            let e = u32::try_from(b).map_err(|_| TensorError::Invalid(format!("integer pow exponent {} must be in 0..2^32", b)))?;
            a.checked_pow(e).ok_or_else(|| ovf("pow", a, b))
        })
    }

    /// Elementwise maximum under the NumPy total order (`NaN` wins).
    pub fn maximum(&self, other: &TensorVal) -> TResult<Self> {
        self.binary(other, "maximum", |a, b| if numpy_cmp(a, b) == Ordering::Less { b } else { a }, |a, b| Ok(a.max(b)))
    }

    /// Elementwise minimum under the NumPy total order (`NaN` loses).
    pub fn minimum(&self, other: &TensorVal) -> TResult<Self> {
        self.binary(other, "minimum", |a, b| if numpy_cmp(a, b) == Ordering::Greater { b } else { a }, |a, b| Ok(a.min(b)))
    }

    /// Elementwise comparison under Law Zero (NumPy total order), returning a
    /// `Bool` tensor. Broadcasting.
    pub fn compare(&self, other: &TensorVal, dir: CmpDir) -> TResult<Self> {
        self.same_dtype(other, "compare")?;
        let shape = broadcast_shapes(&self.shape, &other.shape)?;
        alloc_numel(&shape)?;
        let ma = bcast_map(&self.shape, &shape);
        let mb = bcast_map(&other.shape, &shape);
        let out = ma.iter().zip(&mb).map(|(&i, &j)| dir.holds(self.elem_cmp(other, i, j))).collect();
        Self::build(DType::Bool, shape, Data::B(out))
    }

    pub fn lt(&self, other: &TensorVal) -> TResult<Self> {
        self.compare(other, CmpDir::Lt)
    }

    pub fn le(&self, other: &TensorVal) -> TResult<Self> {
        self.compare(other, CmpDir::Le)
    }

    pub fn eq_elem(&self, other: &TensorVal) -> TResult<Self> {
        self.compare(other, CmpDir::Eq)
    }

    pub fn gt(&self, other: &TensorVal) -> TResult<Self> {
        self.compare(other, CmpDir::Gt)
    }

    pub fn ge(&self, other: &TensorVal) -> TResult<Self> {
        self.compare(other, CmpDir::Ge)
    }

    /// `cond ? a : b` elementwise with broadcasting. Pure selection: the
    /// unselected value never enters arithmetic, so `inf`/`NaN` in the
    /// unselected branch cannot leak (no `0 * inf`).
    pub fn select(cond: &TensorVal, a: &TensorVal, b: &TensorVal) -> TResult<Self> {
        if cond.dtype != DType::Bool {
            return Err(TensorError::DType(format!("select condition must be Bool, got {}", cond.dtype)));
        }
        a.same_dtype(b, "select")?;
        let shape = broadcast_shapes(&broadcast_shapes(&cond.shape, &a.shape)?, &b.shape)?;
        alloc_numel(&shape)?;
        let mc = bcast_map(&cond.shape, &shape);
        let ma = bcast_map(&a.shape, &shape);
        let mb = bcast_map(&b.shape, &shape);
        let c = cond.bool_data().unwrap_or(&[]);
        let pick: Vec<(bool, usize)> = (0..mc.len()).map(|k| if c[mc[k]] { (true, ma[k]) } else { (false, mb[k]) }).collect();
        let data = match (&a.data, &b.data) {
            (Data::F(x), Data::F(y)) => Data::F(pick.iter().map(|&(s, i)| if s { x[i] } else { y[i] }).collect()),
            (Data::I(x), Data::I(y)) => Data::I(pick.iter().map(|&(s, i)| if s { x[i] } else { y[i] }).collect()),
            (Data::B(x), Data::B(y)) => Data::B(pick.iter().map(|&(s, i)| if s { x[i] } else { y[i] }).collect()),
            _ => return Err(TensorError::DType("select: branch storage mismatch".into())),
        };
        Self::build(a.dtype, shape, data)
    }

    /// Convert to another dtype. Float -> int truncates toward zero and
    /// rejects non-finite or out-of-range values; anything -> `Bool` is `x != 0`.
    pub fn cast(&self, dtype: DType) -> TResult<Self> {
        if dtype == self.dtype {
            return Ok(self.clone());
        }
        let data = match (&self.data, dtype) {
            (Data::B(v), d) if d.is_float() => Data::F(v.iter().map(|&b| b as u8 as f64).collect()),
            (Data::B(v), _) if dtype.is_int() => Data::I(v.iter().map(|&b| b as i64).collect()),
            (Data::I(v), d) if d.is_float() => Data::F(
                v.iter()
                    .map(|&x| if d == DType::F64 { x as f64 } else { i64_to_f64_round_odd(x) })
                    .collect(),
            ),
            (Data::I(v), DType::Bool) => Data::B(v.iter().map(|&x| x != 0).collect()),
            (Data::I(v), _) => {
                let (lo, hi) = dtype.int_range();
                for &x in v {
                    if (x as i128) < lo || (x as i128) > hi {
                        return Err(TensorError::Conversion(format!("cast: {} does not fit {}", x, dtype)));
                    }
                }
                Data::I(v.clone())
            }
            (Data::F(v), d) if d.is_float() => Data::F(
                v.iter()
                    .map(|&x| {
                        if x.is_nan() {
                            // Cross-dtype float casts quiet signaling NaNs, matching IEEE hardware conversions.
                            f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000)
                        } else {
                            x
                        }
                    })
                    .collect(),
            ),
            (Data::F(v), DType::Bool) => Data::B(v.iter().map(|&x| x != 0.0).collect()),
            (Data::F(v), _) => {
                let (lo, hi) = dtype.int_range();
                let mut out = Vec::with_capacity(v.len());
                for &x in v {
                    let t = x.trunc();
                    if !t.is_finite() || t < -9.223372036854776e18 || t >= 9.223372036854776e18 {
                        return Err(TensorError::Conversion(format!("cast: {} has no {} value", x, dtype)));
                    }
                    let iv = t as i64;
                    if (iv as i128) < lo || (iv as i128) > hi {
                        return Err(TensorError::Conversion(format!("cast: {} does not fit {}", x, dtype)));
                    }
                    out.push(iv);
                }
                Data::I(out)
            }
            (Data::B(_), _) => unreachable!("Bool -> Bool handled by the identity case"),
        };
        Self::build(dtype, self.shape.clone(), data)
    }

    // -- data movement ----------------------------------------------------

    fn take_flat(&self, idx: &[usize], shape: Vec<usize>) -> TensorVal {
        self.with_data(shape, self.data.take(idx))
    }

    pub fn reshape(&self, shape: &[usize]) -> TResult<Self> {
        if numel(shape)? != self.numel() {
            return shape_err(format!("reshape {:?} -> {:?} changes the element count", self.shape, shape));
        }
        Ok(self.with_data(shape.to_vec(), self.data.clone()))
    }

    /// Result dim `i` is operand dim `perm[i]`.
    pub fn transpose(&self, perm: &[usize]) -> TResult<Self> {
        let r = self.rank();
        let mut seen = vec![false; r];
        if perm.len() != r || perm.iter().any(|&p| p >= r || std::mem::replace(&mut seen[p], true)) {
            return shape_err(format!("tensor::permute: {:?} is not a permutation of rank {}", perm, r));
        }
        let shape: Vec<usize> = perm.iter().map(|&p| self.shape[p]).collect();
        let st = row_major_strides(&self.shape);
        let n = self.numel();
        let mut idx = vec![0; r];
        let mut src = Vec::with_capacity(n);
        for _ in 0..n {
            src.push((0..r).map(|i| idx[i] * st[perm[i]]).sum());
            bump(&mut idx, &shape);
        }
        Ok(self.take_flat(&src, shape))
    }

    /// The sub-block starting at `starts` with extents `lens` (bounds-checked).
    pub fn window(&self, starts: &[usize], lens: &[usize]) -> TResult<Self> {
        let r = self.rank();
        if starts.len() != r || lens.len() != r {
            return shape_err(format!("tensor::slice: rank mismatch for shape {:?}", self.shape));
        }
        for a in 0..r {
            if starts[a].checked_add(lens[a]).map_or(true, |e| e > self.shape[a]) {
                let bad_idx = starts[a].saturating_add(lens[a].min(1)).min(i64::MAX as usize) as i64;
                return Err(TensorError::Bounds { axis: a, index: bad_idx, dim: self.shape[a] });
            }
        }
        let shape = lens.to_vec();
        let n = alloc_numel(&shape)?;
        let st = row_major_strides(&self.shape);
        let mut idx = vec![0; r];
        let mut src = Vec::with_capacity(n);
        for _ in 0..n {
            src.push((0..r).map(|a| (starts[a] + idx[a]) * st[a]).sum());
            bump(&mut idx, &shape);
        }
        Ok(self.take_flat(&src, shape))
    }

    /// `x[starts..limits]` along every axis.
    pub fn slice(&self, starts: &[usize], limits: &[usize]) -> TResult<Self> {
        if starts.len() != limits.len() || starts.iter().zip(limits).any(|(s, l)| l < s) {
            return shape_err("slice: limits must be >= starts".into());
        }
        let lens: Vec<usize> = starts.iter().zip(limits).map(|(s, l)| l - s).collect();
        self.window(starts, &lens)
    }

    /// Zero padding: `lo[a]` before and `hi[a]` after each axis.
    pub fn pad(&self, lo: &[usize], hi: &[usize]) -> TResult<Self> {
        let r = self.rank();
        if lo.len() != r || hi.len() != r {
            return shape_err("pad: rank mismatch".into());
        }
        let mut shape = Vec::with_capacity(r);
        for a in 0..r {
            shape.push(
                self.shape[a]
                    .checked_add(lo[a])
                    .and_then(|v| v.checked_add(hi[a]))
                    .ok_or_else(|| TensorError::Overflow("pad overflows".into()))?,
            );
        }
        let mut out = TensorVal::zeros(self.dtype, &shape)?;
        let st = row_major_strides(&shape);
        let mut idx = vec![0; r];
        let n = self.numel();
        for k in 0..n {
            let dst: usize = (0..r).map(|a| (idx[a] + lo[a]) * st[a]).sum();
            match (&mut out.data, &self.data) {
                (Data::F(o), Data::F(s)) => o[dst] = s[k],
                (Data::I(o), Data::I(s)) => o[dst] = s[k],
                (Data::B(o), Data::B(s)) => o[dst] = s[k],
                _ => {}
            }
            bump(&mut idx, &self.shape);
        }
        Ok(out)
    }

    /// NumPy broadcast to `shape` (materialized; still a fresh value).
    pub fn broadcast_to(&self, shape: &[usize]) -> TResult<Self> {
        if !broadcasts_to(&self.shape, shape) {
            return shape_err(format!("cannot broadcast {:?} to {:?}", self.shape, shape));
        }
        alloc_numel(shape)?;
        Ok(self.take_flat(&bcast_map(&self.shape, shape), shape.to_vec()))
    }

    /// The adjoint of [`broadcast_to`](Self::broadcast_to): reduce all
    /// expanded axes together. Floats use one pairwise `f64` sum per
    /// output element, rounded once. Integer addition stays checked.
    pub fn unbroadcast_to(&self, shape: &[usize]) -> TResult<Self> {
        if !broadcasts_to(shape, &self.shape) {
            return shape_err(format!("cannot unbroadcast {:?} to {:?}", self.shape, shape));
        }
        let off = self.rank() - shape.len();
        let axes: Vec<usize> = (0..self.rank()).filter(|&a| a < off || (shape[a - off] == 1 && self.shape[a] != 1)).collect();
        self.reduce_sum(&axes)?.reshape(shape)
    }

    /// Join tensors along `axis` (all other dims equal).
    pub fn concatenate(parts: &[&TensorVal], axis: usize) -> TResult<Self> {
        let first = parts.first().ok_or_else(|| TensorError::Invalid("concatenate needs at least one tensor".into()))?;
        let r = first.rank();
        if axis >= r {
            return shape_err(format!("concatenate: axis {} out of range for rank {}", axis, r));
        }
        let mut total = 0usize;
        for p in parts {
            first.same_dtype(p, "concatenate")?;
            if p.rank() != r || (0..r).any(|a| a != axis && p.shape[a] != first.shape[a]) {
                return shape_err(format!("concatenate: {:?} incompatible with {:?} on axis {}", p.shape, first.shape, axis));
            }
            total = total.checked_add(p.shape[axis]).ok_or_else(|| TensorError::Overflow("concatenate".into()))?;
        }
        let mut shape = first.shape.clone();
        shape[axis] = total;
        let n = alloc_numel(&shape)?;
        let outer: usize = shape[..axis].iter().product();
        let inner: usize = shape[axis + 1..].iter().product();
        let mut data = match first.data {
            Data::F(_) => Data::F(Vec::with_capacity(n)),
            Data::I(_) => Data::I(Vec::with_capacity(n)),
            Data::B(_) => Data::B(Vec::with_capacity(n)),
        };
        for o in 0..outer {
            for p in parts {
                let chunk = p.shape[axis] * inner;
                let range = o * chunk..(o + 1) * chunk;
                match (&mut data, &p.data) {
                    (Data::F(d), Data::F(s)) => d.extend_from_slice(&s[range]),
                    (Data::I(d), Data::I(s)) => d.extend_from_slice(&s[range]),
                    (Data::B(d), Data::B(s)) => d.extend_from_slice(&s[range]),
                    _ => {}
                }
            }
        }
        Self::build(first.dtype, shape, data)
    }

    // -- reductions -------------------------------------------------------

    /// Sum over `axes` (removed from the shape) in the given order mode.
    /// `Strict`: exact row-major order over the reduced indices, from `-0.0`
    /// when non-empty, `+0.0` when empty. `Pairwise`: reassociating tree.
    pub fn sum_axes(&self, axes: &[usize], mode: SumMode) -> TResult<Self> {
        let r = self.rank();
        let mut red = vec![false; r];
        for &a in axes {
            if a >= r || std::mem::replace(&mut red[a], true) {
                return shape_err(format!("sum: invalid or repeated axis {} for rank {}", a, r));
            }
        }
        let keep: Vec<usize> = (0..r).filter(|&a| !red[a]).collect();
        let rax: Vec<usize> = (0..r).filter(|&a| red[a]).collect();
        let oshape: Vec<usize> = keep.iter().map(|&a| self.shape[a]).collect();
        let rshape: Vec<usize> = rax.iter().map(|&a| self.shape[a]).collect();
        let on = alloc_numel(&oshape)?;
        let rn = alloc_numel(&rshape)?;
        let st = row_major_strides(&self.shape);
        let nums = self.nums("sum")?;
        let mut oidx = vec![0; oshape.len()];
        let (mut fo, mut io) = (Vec::new(), Vec::new());
        let mut gathered_f = Vec::with_capacity(rn);
        let mut gathered_i = Vec::with_capacity(rn);
        for _ in 0..on {
            let base: usize = keep.iter().zip(&oidx).map(|(&a, &i)| i * st[a]).sum();
            let mut ridx = vec![0; rshape.len()];
            gathered_f.clear();
            gathered_i.clear();
            for _ in 0..rn {
                let f = base + rax.iter().zip(&ridx).map(|(&a, &i)| i * st[a]).sum::<usize>();
                match &nums {
                    Nums::F(v) => gathered_f.push(v[f]),
                    Nums::I(v) => gathered_i.push(v[f]),
                }
                bump(&mut ridx, &rshape);
            }
            match &nums {
                Nums::F(_) => fo.push(match mode {
                    SumMode::Strict => strict_sum(&gathered_f, self.dtype),
                    SumMode::Pairwise => pairwise_sum(&gathered_f, self.dtype),
                }),
                Nums::I(_) => {
                    let mut acc: i64 = 0;
                    for &x in &gathered_i {
                        acc = self.dtype.checked_add_int(acc, x).ok_or_else(|| TensorError::Overflow("sum overflows".into()))?;
                    }
                    io.push(acc);
                }
            }
            bump(&mut oidx, &oshape);
        }
        match nums {
            Nums::F(_) => Self::build(self.dtype, oshape, Data::F(fo)),
            Nums::I(_) => Self::from_nums(self.dtype, oshape, Nums::I(io), "sum"),
        }
    }

    /// Strict left-to-right sum of every element (rank-0 result).
    pub fn sum_strict(&self) -> TResult<Self> {
        let axes: Vec<usize> = (0..self.rank()).collect();
        self.sum_axes(&axes, SumMode::Strict)
    }

    /// Strict left-to-right sum along one axis.
    pub fn sum_axis_strict(&self, axis: usize) -> TResult<Self> {
        self.sum_axes(&[axis], SumMode::Strict)
    }

    /// Explicitly reassociating (pairwise) sum over `axes`.
    pub fn reduce_sum(&self, axes: &[usize]) -> TResult<Self> {
        self.sum_axes(axes, SumMode::Pairwise)
    }

    /// Explicitly reassociating sum of every element.
    pub fn reduce_sum_all(&self) -> TResult<Self> {
        let axes: Vec<usize> = (0..self.rank()).collect();
        self.reduce_sum(&axes)
    }

    fn extreme_index(&self, want: Ordering) -> Option<usize> {
        if self.is_empty() {
            return None;
        }
        let mut best = 0;
        for i in 1..self.numel() {
            if self.elem_cmp(self, i, best) == want {
                best = i;
            }
        }
        Some(best)
    }

    /// Flat index of the first maximum (NumPy order: `NaN` is largest);
    /// `None` on an empty tensor.
    pub fn argmax_opt(&self) -> Option<usize> {
        self.extreme_index(Ordering::Greater)
    }

    /// Flat index of the first minimum; `None` on an empty tensor.
    pub fn argmin_opt(&self) -> Option<usize> {
        self.extreme_index(Ordering::Less)
    }

    /// The maximum element as a rank-0 tensor; `None` on an empty tensor.
    pub fn max_opt(&self) -> Option<Self> {
        self.argmax_opt().map(|i| self.take_flat(&[i], vec![]))
    }

    /// The minimum element as a rank-0 tensor; `None` on an empty tensor.
    pub fn min_opt(&self) -> Option<Self> {
        self.argmin_opt().map(|i| self.take_flat(&[i], vec![]))
    }

    /// Maximum along `axis` (removed); `Ok(None)` when that axis has size 0.
    pub fn reduce_max_opt(&self, axis: usize) -> TResult<Option<Self>> {
        if axis >= self.rank() {
            return shape_err(format!("reduce_max: axis {} out of range for rank {}", axis, self.rank()));
        }
        if self.shape[axis] == 0 {
            return Ok(None);
        }
        let moved = self.move_axis_last(axis)?;
        let d = self.shape[axis];
        let outer = moved.numel() / d;
        let mut src = Vec::with_capacity(outer);
        for o in 0..outer {
            let mut best = o * d;
            for k in 1..d {
                if moved.elem_cmp(&moved, o * d + k, best) == Ordering::Greater {
                    best = o * d + k;
                }
            }
            src.push(best);
        }
        let mut shape = self.shape.clone();
        shape.remove(axis);
        Ok(Some(moved.take_flat(&src, shape)))
    }

    /// Strict mean of every element (float dtypes); `Ok(None)` when empty.
    pub fn mean_opt(&self) -> TResult<Option<Self>> {
        self.floats("mean")?;
        if self.is_empty() {
            return Ok(None);
        }
        let s = self.sum_strict()?;
        let n = TensorVal::scalar(self.dtype, self.numel() as f64)?;
        Ok(Some(s.div(&n)?))
    }

    fn move_axis_last(&self, axis: usize) -> TResult<Self> {
        let mut perm: Vec<usize> = (0..self.rank()).filter(|&a| a != axis).collect();
        perm.push(axis);
        self.transpose(&perm)
    }

    /// Row maxima broadcast back to the input. Match StableHLO maximum:
    /// NaN propagates, and +0 wins a tie with -0.
    pub fn row_max_detached(&self) -> TResult<Self> {
        let xs = self.floats("row_max_detached")?;
        let [_, width] = self.shape[..] else {
            return shape_err("row_max_detached needs a matrix".into());
        };
        let mut out = Vec::with_capacity(xs.len());
        for row in xs.chunks(width.max(1)) {
            let m = row.iter().copied().fold(f64::NEG_INFINITY, |m, x| {
                if x.is_nan() || x > m || (x == 0.0 && m == 0.0 && x.is_sign_positive()) { x } else { m }
            });
            out.extend(std::iter::repeat_n(m, width));
        }
        Self::from_f64_as(self.dtype, &self.shape, out)
    }

    /// Numerically stable softmax along `axis`: `exp(x - max) / sum`, with the
    /// sum under the locked pairwise rule (`f64`, rounded once; see
    /// `Ring`), as every backend's StableHLO `reduce` computes it.
    pub fn softmax(&self, axis: usize) -> TResult<Self> {
        self.floats("softmax")?;
        let Some(m) = self.reduce_max_opt(axis)? else {
            return Ok(self.clone()); // empty along axis: nothing to normalize
        };
        let mut keep = self.shape.clone();
        keep[axis] = 1;
        let e = self.sub(&m.reshape(&keep)?)?.exp()?;
        let s = e.sum_axes(&[axis], SumMode::Pairwise)?.reshape(&keep)?;
        e.div(&s)
    }

    /// Layer normalization over the last axis:
    /// `(x - mean) / sqrt(var + eps) * gamma + beta` with the biased variance,
    /// sums under the locked pairwise rule (as in [`softmax`](Self::softmax)),
    /// and optional `gamma`/`beta` of shape `[D]`.
    pub fn layernorm(&self, eps: f64, gamma: Option<&TensorVal>, beta: Option<&TensorVal>) -> TResult<Self> {
        self.floats("layernorm")?;
        let compute = self.dtype.layernorm_compute();
        if compute == self.dtype {
            return self.layernorm_inner(&Self::scalar(compute, eps)?, gamma, beta);
        }

        let widen = |p: &TensorVal| {
            self.same_dtype(p, "layernorm")?;
            p.cast(compute)
        };
        let g = gamma.map(widen).transpose()?;
        let b = beta.map(widen).transpose()?;
        let mut x = self.cast(compute)?;
        let eps = self.dtype.round(eps);
        let ep = if self.dtype == DType::BF16 && !self.is_empty() && self.rank() > 0 {
            // Match DiffGraph::bf16_layernorm, including the detached
            // shift for large constant rows. Keep one epsilon per row.
            let width = self.shape[self.rank() - 1];
            let mut keep = self.shape.clone();
            keep[self.rank() - 1] = 1;
            let mut adjusted = Vec::with_capacity(self.numel() / width);
            let Data::F(xs) = &mut x.data else { unreachable!() };
            for row in xs.chunks_exact_mut(width) {
                let peak = row.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                let constant = peak > LN_BIG && row.iter().all(|&v| v == row[0]);
                let shift = if constant { row[0] } else { 0.0 };
                let scale = if peak > LN_BIG && !constant {
                    LN_SCALE
                } else if peak < 1.0 / LN_BIG && eps.abs() < 1.0 / (LN_BIG * LN_BIG) {
                    1.0 / LN_SCALE
                } else {
                    1.0
                };
                for v in row {
                    *v = compute.round((*v - shift) / scale);
                }
                adjusted.push(eps / scale / scale);
            }
            Self::from_f64_as(compute, &keep, adjusted)?
        } else {
            Self::scalar(compute, eps)?
        };
        x.layernorm_inner(&ep, g.as_ref(), b.as_ref())?.cast(self.dtype)
    }

    fn layernorm_inner(&self, eps: &Self, gamma: Option<&Self>, beta: Option<&Self>) -> TResult<Self> {
        let r = self.rank();
        if r == 0 {
            return shape_err("layernorm needs rank >= 1".into());
        }
        let d = self.shape[r - 1];
        let mut keep = self.shape.clone();
        keep[r - 1] = 1;
        let dn = TensorVal::scalar(self.dtype, d as f64)?;
        let mu = self.sum_axes(&[r - 1], SumMode::Pairwise)?.reshape(&keep)?.div(&dn)?;
        let xc = self.sub(&mu)?;
        let var = xc.mul(&xc)?.sum_axes(&[r - 1], SumMode::Pairwise)?.reshape(&keep)?.div(&dn)?;
        let den = var.add(eps)?.sqrt()?;
        let mut y = xc.div(&den)?;
        for (p, what) in [(gamma, "gamma"), (beta, "beta")] {
            if let Some(p) = p {
                if p.shape != [d] {
                    return shape_err(format!("layernorm {} must have shape [{}], got {:?}", what, d, p.shape));
                }
            }
        }
        if let Some(g) = gamma {
            y = y.mul(g)?;
        }
        if let Some(b) = beta {
            y = y.add(b)?;
        }
        Ok(y)
    }

    // -- contractions -----------------------------------------------------

    /// General contraction (StableHLO `dot_general` semantics); the strict
    /// accumulation runs over the contracting multi-index in row-major order.
    pub fn dot_general(&self, rhs: &TensorVal, dims: &DotDims) -> TResult<Self> {
        self.same_dtype(rhs, "dot_general")?;
        let shape = dot_general_shape(&self.shape, &rhs.shape, dims)?;
        alloc_numel(&shape)?;
        let out = match (self.nums("dot_general")?, rhs.nums("dot_general")?) {
            (Nums::F(a), Nums::F(b)) => Nums::F(dot_general_impl(&a, &self.shape, &b, &rhs.shape, dims, &shape, self.dtype)?),
            (Nums::I(a), Nums::I(b)) => Nums::I(dot_general_impl(&a, &self.shape, &b, &rhs.shape, dims, &shape, self.dtype)?),
            _ => return Err(TensorError::DType("dot_general: mixed storage".into())),
        };
        Self::from_nums(self.dtype, shape, out, "dot_general")
    }

    /// `[m, k] x [k, n] -> [m, n]`; size-0 axes give empty or zero results.
    pub fn matmul(&self, rhs: &TensorVal) -> TResult<Self> {
        if self.rank() != 2 || rhs.rank() != 2 {
            return shape_err(format!("matmul expects rank-2 operands, got {:?} and {:?}", self.shape, rhs.shape));
        }
        self.dot_general(rhs, &DotDims::matmul())
    }

    /// Inner product of two rank-1 tensors (rank-0 result).
    pub fn dot(&self, rhs: &TensorVal) -> TResult<Self> {
        if self.rank() != 1 || rhs.rank() != 1 {
            return shape_err("dot expects rank-1 operands".into());
        }
        self.dot_general(rhs, &DotDims { lhs_contract: vec![0], rhs_contract: vec![0], ..DotDims::default() })
    }

    /// Batched matmul `[..., m, k] x [..., k, n]` with NumPy-broadcast batch dims.
    pub fn bmm(&self, rhs: &TensorVal) -> TResult<Self> {
        let (a, b, dims) = bmm_prepare(&self.shape, &rhs.shape)?;
        self.broadcast_to(&a)?.dot_general(&rhs.broadcast_to(&b)?, &dims)
    }

    /// NCHW x OIHW convolution with stride, zero padding and optional bias `[C_out]`.
    pub fn conv2d(&self, w: &TensorVal, bias: Option<&TensorVal>, cfg: &ConvCfg) -> TResult<Self> {
        self.same_dtype(w, "conv2d")?;
        let shape = conv2d_shape(&self.shape, &w.shape, cfg)?;
        alloc_numel(&shape)?;
        let out = match (self.nums("conv2d")?, w.nums("conv2d")?) {
            (Nums::F(x), Nums::F(k)) => Nums::F(conv_fwd(&x, &self.shape, &k, &w.shape, cfg, &shape, self.dtype)?),
            (Nums::I(x), Nums::I(k)) => Nums::I(conv_fwd(&x, &self.shape, &k, &w.shape, cfg, &shape, self.dtype)?),
            _ => return Err(TensorError::DType("conv2d: mixed storage".into())),
        };
        let y = Self::from_nums(self.dtype, shape, out, "conv2d")?;
        match bias {
            None => Ok(y),
            Some(b) => {
                if b.shape != [w.shape[0]] {
                    return shape_err(format!("conv2d bias must have shape [{}], got {:?}", w.shape[0], b.shape));
                }
                y.add(&b.reshape(&[w.shape[0], 1, 1])?)
            }
        }
    }

    /// Gradient of `conv2d` with respect to its input: `self` is the output
    /// cotangent `[N, C_out, Ho, Wo]`; result `[N, C_in, H, W]`.
    pub fn conv2d_backward_input(&self, w: &TensorVal, cfg: &ConvCfg, input_hw: [usize; 2]) -> TResult<Self> {
        self.same_dtype(w, "conv2d_backward_input")?;
        if self.rank() != 4 || w.rank() != 4 || self.shape[1] != w.shape[0] {
            return shape_err(format!("conv2d_backward_input: {:?} vs kernel {:?}", self.shape, w.shape));
        }
        let xshape = vec![self.shape[0], w.shape[1], input_hw[0], input_hw[1]];
        if conv2d_shape(&xshape, &w.shape, cfg)? != self.shape {
            return shape_err(format!("conv2d_backward_input: cotangent {:?} does not match input {:?}", self.shape, xshape));
        }
        let out = match (self.nums("conv")?, w.nums("conv")?) {
            (Nums::F(g), Nums::F(k)) => Nums::F(conv_bwd_input(&g, &self.shape, &k, &w.shape, cfg, &xshape, self.dtype)?),
            (Nums::I(g), Nums::I(k)) => Nums::I(conv_bwd_input(&g, &self.shape, &k, &w.shape, cfg, &xshape, self.dtype)?),
            _ => return Err(TensorError::DType("conv: mixed storage".into())),
        };
        Self::from_nums(self.dtype, xshape, out, "conv2d_backward_input")
    }

    /// Gradient of `conv2d` with respect to its kernel: `self` is the input
    /// `[N, C_in, H, W]`, `g` the output cotangent; result `[C_out, C_in, KH, KW]`.
    pub fn conv2d_backward_weight(&self, g: &TensorVal, cfg: &ConvCfg, kernel_hw: [usize; 2]) -> TResult<Self> {
        self.same_dtype(g, "conv2d_backward_weight")?;
        if self.rank() != 4 || g.rank() != 4 || self.shape[0] != g.shape[0] {
            return shape_err(format!("conv2d_backward_weight: {:?} vs cotangent {:?}", self.shape, g.shape));
        }
        let wshape = vec![g.shape[1], self.shape[1], kernel_hw[0], kernel_hw[1]];
        if conv2d_shape(&self.shape, &wshape, cfg)? != g.shape {
            return shape_err(format!("conv2d_backward_weight: cotangent {:?} does not match kernel {:?}", g.shape, wshape));
        }
        let out = match (self.nums("conv")?, g.nums("conv")?) {
            (Nums::F(x), Nums::F(gg)) => Nums::F(conv_bwd_weight(&x, &self.shape, &gg, &g.shape, cfg, &wshape, self.dtype)?),
            (Nums::I(x), Nums::I(gg)) => Nums::I(conv_bwd_weight(&x, &self.shape, &gg, &g.shape, cfg, &wshape, self.dtype)?),
            _ => return Err(TensorError::DType("conv: mixed storage".into())),
        };
        Self::from_nums(self.dtype, wshape, out, "conv2d_backward_weight")
    }

    fn index_list(indices: &TensorVal) -> TResult<&[i64]> {
        indices
            .i64_data()
            .ok_or_else(|| TensorError::DType(format!("indices must be I64 or I32, got {}", indices.dtype)))
    }

    /// `take` along `axis`: result `x[..axis] ++ indices ++ x[axis+1..]`.
    /// Every index must satisfy `0 <= i < dim`; otherwise `Err(Bounds)` —
    /// never a silent clamp.
    pub fn gather(&self, indices: &TensorVal, axis: usize) -> TResult<Self> {
        let ix = Self::index_list(indices)?;
        let shape = gather_shape(&self.shape, &indices.shape, axis)?;
        alloc_numel(&shape)?;
        let dim = self.shape[axis];
        if let Some(&bad) = ix.iter().find(|&&i| i < 0 || i as u64 >= dim as u64) {
            return Err(TensorError::Bounds { axis, index: bad, dim });
        }
        let outer: usize = self.shape[..axis].iter().product();
        let inner: usize = self.shape[axis + 1..].iter().product();
        let mut src = Vec::with_capacity(outer * ix.len() * inner);
        for o in 0..outer {
            for &i in ix {
                let base = (o * dim + i as usize) * inner;
                src.extend(base..base + inner);
            }
        }
        Ok(self.take_flat(&src, shape))
    }

    /// `self` plus `updates` added at `indices` along `axis` (the adjoint of
    /// [`gather`](Self::gather)). Updates are applied in row-major order of
    /// `updates`, so duplicate indices accumulate deterministically. Under
    /// the locked accumulation rule (see `Ring`), a float destination
    /// cell accumulates its value and every update into it in `f64` and
    /// rounds to the dtype once, after the last update.
    pub fn scatter_add(&self, indices: &TensorVal, updates: &TensorVal, axis: usize) -> TResult<Self> {
        self.same_dtype(updates, "scatter_add")?;
        let ix = Self::index_list(indices)?;
        let ushape = gather_shape(&self.shape, &indices.shape, axis)?;
        if updates.shape != ushape {
            return shape_err(format!("scatter_add: updates {:?} must have shape {:?}", updates.shape, ushape));
        }
        let dim = self.shape[axis];
        if let Some(&bad) = ix.iter().find(|&&i| i < 0 || i as u64 >= dim as u64) {
            return Err(TensorError::Bounds { axis, index: bad, dim });
        }
        let outer: usize = self.shape[..axis].iter().product();
        let inner: usize = self.shape[axis + 1..].iter().product();
        let mut acc = self.nums("scatter_add")?;
        let upd = updates.nums("scatter_add")?;
        let mut touched = vec![false; if matches!(acc, Nums::F(_)) { self.numel() } else { 0 }];
        let mut u = 0;
        for o in 0..outer {
            for &i in ix {
                let base = (o * dim + i as usize) * inner;
                for k in 0..inner {
                    match (&mut acc, &upd) {
                        (Nums::F(a), Nums::F(b)) => {
                            a[base + k] += b[u];
                            touched[base + k] = true;
                        }
                        (Nums::I(a), Nums::I(b)) => {
                            a[base + k] = self.dtype.checked_add_int(a[base + k], b[u]).ok_or_else(|| TensorError::Overflow("scatter_add".into()))?
                        }
                        _ => return Err(TensorError::DType("scatter_add: mixed storage".into())),
                    }
                    u += 1;
                }
            }
        }
        if let Nums::F(a) = &mut acc {
            for (x, _) in a.iter_mut().zip(&touched).filter(|(_, t)| **t) {
                *x = self.dtype.round(*x);
            }
        }
        Self::from_nums(self.dtype, self.shape.clone(), acc, "scatter_add")
    }
}

fn ovf(op: &str, a: i64, b: i64) -> TensorError {
    TensorError::Overflow(format!("{}({}, {}) overflows", op, a, b))
}

fn strict_sum(xs: &[f64], dt: DType) -> f64 {
    let mut acc = if xs.is_empty() { 0.0 } else { -0.0 };
    for &x in xs {
        acc = dt.round(acc + x);
    }
    acc
}

/// `reduce_sum`'s pairwise tree, under the locked accumulation rule (see
/// [`Ring`]): the tree sums in `f64` and rounds to `dt` once.
fn pairwise_sum(xs: &[f64], dt: DType) -> f64 {
    fn tree(xs: &[f64]) -> f64 {
        match xs.len() {
            0 => 0.0,
            n if n <= 4 => xs[1..].iter().fold(xs[0], |acc, &x| acc + x),
            n => tree(&xs[..n / 2]) + tree(&xs[n / 2..]),
        }
    }
    dt.round(tree(xs))
}

/// Shapes and dimension numbers for a broadcasting batched matmul.
pub fn bmm_prepare(a: &[usize], b: &[usize]) -> TResult<(Vec<usize>, Vec<usize>, DotDims)> {
    if a.len() < 2 || b.len() < 2 {
        return shape_err(format!("bmm expects rank >= 2 operands, got {:?} and {:?}", a, b));
    }
    let batch = broadcast_shapes(&a[..a.len() - 2], &b[..b.len() - 2])?;
    let nb = batch.len();
    let mut sa = batch.clone();
    sa.extend_from_slice(&a[a.len() - 2..]);
    let mut sb = batch;
    sb.extend_from_slice(&b[b.len() - 2..]);
    let dims = DotDims {
        lhs_batch: (0..nb).collect(),
        rhs_batch: (0..nb).collect(),
        lhs_contract: vec![nb + 1],
        rhs_contract: vec![nb],
    };
    dot_general_shape(&sa, &sb, &dims)?;
    Ok((sa, sb, dims))
}

fn dot_general_impl<T: Ring>(
    a: &[T],
    ash: &[usize],
    b: &[T],
    bsh: &[usize],
    dims: &DotDims,
    out: &[usize],
    dt: DType,
) -> TResult<Vec<T>> {
    let (sa, sb) = (row_major_strides(ash), row_major_strides(bsh));
    let lf = DotDims::free(ash.len(), &dims.lhs_batch, &dims.lhs_contract);
    let rf = DotDims::free(bsh.len(), &dims.rhs_batch, &dims.rhs_contract);
    let cshape: Vec<usize> = dims.lhs_contract.iter().map(|&d| ash[d]).collect();
    let cn: usize = cshape.iter().product();
    let n: usize = out.iter().product();
    let nb = dims.lhs_batch.len();
    let mut oidx = vec![0; out.len()];
    let mut res = Vec::with_capacity(n);
    for _ in 0..n {
        let mut ab = 0;
        let mut bb = 0;
        for i in 0..nb {
            ab += oidx[i] * sa[dims.lhs_batch[i]];
            bb += oidx[i] * sb[dims.rhs_batch[i]];
        }
        for (k, &d) in lf.iter().enumerate() {
            ab += oidx[nb + k] * sa[d];
        }
        for (k, &d) in rf.iter().enumerate() {
            bb += oidx[nb + lf.len() + k] * sb[d];
        }
        let mut acc = T::zero();
        let mut cidx = vec![0; cshape.len()];
        for _ in 0..cn {
            let mut ai = ab;
            let mut bi = bb;
            for j in 0..cshape.len() {
                ai += cidx[j] * sa[dims.lhs_contract[j]];
                bi += cidx[j] * sb[dims.rhs_contract[j]];
            }
            let p = a[ai].mul(b[bi], dt).ok_or_else(|| TensorError::Overflow("dot_general product".into()))?;
            acc = acc.add(p, dt).ok_or_else(|| TensorError::Overflow("dot_general sum".into()))?;
            bump(&mut cidx, &cshape);
        }
        res.push(acc.finish(dt));
        bump(&mut oidx, out);
    }
    Ok(res)
}

fn conv_src(o: usize, k: usize, cfg: &ConvCfg, axis: usize, size: usize) -> Option<usize> {
    let pos = (o * cfg.stride[axis] + k) as isize - cfg.padding[axis].0 as isize;
    (pos >= 0 && (pos as usize) < size).then_some(pos as usize)
}

fn conv_fwd<T: Ring>(x: &[T], xs: &[usize], w: &[T], ws: &[usize], cfg: &ConvCfg, ys: &[usize], dt: DType) -> TResult<Vec<T>> {
    let (n, ci, h, wd) = (xs[0], xs[1], xs[2], xs[3]);
    let (co, kh, kw) = (ws[0], ws[2], ws[3]);
    let (ho, wo) = (ys[2], ys[3]);
    let mut out = Vec::with_capacity(n * co * ho * wo);
    let err = || TensorError::Overflow("conv2d".into());
    for b in 0..n {
        for o in 0..co {
            for i in 0..ho {
                for j in 0..wo {
                    let mut acc = T::zero();
                    for c in 0..ci {
                        for p in 0..kh {
                            for q in 0..kw {
                                // Zero padding participates (0 * w), exactly like a padded convolution.
                                let xv = match (conv_src(i, p, cfg, 0, h), conv_src(j, q, cfg, 1, wd)) {
                                    (Some(hh), Some(ww)) => x[((b * ci + c) * h + hh) * wd + ww],
                                    _ => T::zero(),
                                };
                                let prod = xv.mul(w[((o * ci + c) * kh + p) * kw + q], dt).ok_or_else(err)?;
                                acc = acc.add(prod, dt).ok_or_else(err)?;
                            }
                        }
                    }
                    out.push(acc.finish(dt));
                }
            }
        }
    }
    Ok(out)
}

fn conv_bwd_input<T: Ring>(g: &[T], gs: &[usize], w: &[T], ws: &[usize], cfg: &ConvCfg, xs: &[usize], dt: DType) -> TResult<Vec<T>> {
    let (n, ci, h, wd) = (xs[0], xs[1], xs[2], xs[3]);
    let (co, kh, kw) = (ws[0], ws[2], ws[3]);
    let (ho, wo) = (gs[2], gs[3]);
    let mut out = vec![T::zero(); n * ci * h * wd];
    let err = || TensorError::Overflow("conv2d_backward_input".into());
    for b in 0..n {
        for o in 0..co {
            for i in 0..ho {
                for j in 0..wo {
                    let gv = g[((b * co + o) * ho + i) * wo + j];
                    for c in 0..ci {
                        for p in 0..kh {
                            for q in 0..kw {
                                if let (Some(hh), Some(ww)) = (conv_src(i, p, cfg, 0, h), conv_src(j, q, cfg, 1, wd)) {
                                    let k = ((b * ci + c) * h + hh) * wd + ww;
                                    let prod = gv.mul(w[((o * ci + c) * kh + p) * kw + q], dt).ok_or_else(err)?;
                                    out[k] = out[k].add(prod, dt).ok_or_else(err)?;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out.into_iter().map(|x| x.finish(dt)).collect())
}

fn conv_bwd_weight<T: Ring>(x: &[T], xs: &[usize], g: &[T], gs: &[usize], cfg: &ConvCfg, ws: &[usize], dt: DType) -> TResult<Vec<T>> {
    let (n, ci, h, wd) = (xs[0], xs[1], xs[2], xs[3]);
    let (co, kh, kw) = (ws[0], ws[2], ws[3]);
    let (ho, wo) = (gs[2], gs[3]);
    let mut out = Vec::with_capacity(co * ci * kh * kw);
    let err = || TensorError::Overflow("conv2d_backward_weight".into());
    for o in 0..co {
        for c in 0..ci {
            for p in 0..kh {
                for q in 0..kw {
                    let mut acc = T::zero();
                    for b in 0..n {
                        for i in 0..ho {
                            for j in 0..wo {
                                let xv = match (conv_src(i, p, cfg, 0, h), conv_src(j, q, cfg, 1, wd)) {
                                    (Some(hh), Some(ww)) => x[((b * ci + c) * h + hh) * wd + ww],
                                    _ => T::zero(),
                                };
                                let prod = g[((b * co + o) * ho + i) * wo + j].mul(xv, dt).ok_or_else(err)?;
                                acc = acc.add(prod, dt).ok_or_else(err)?;
                            }
                        }
                    }
                    out.push(acc.finish(dt));
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Law Zero equality and total order
// ---------------------------------------------------------------------------

impl PartialEq for TensorVal {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for TensorVal {}

impl PartialOrd for TensorVal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Total order: dtype rank, then shape (lexicographic), then elements in
/// row-major order under the NumPy total order (`-0.0 == 0.0`, `NaN` last).
impl Ord for TensorVal {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dtype
            .cmp(&other.dtype)
            .then_with(|| self.shape.cmp(&other.shape))
            .then_with(|| {
                (0..self.numel())
                    .map(|i| self.elem_cmp(other, i, i))
                    .find(|o| *o != Ordering::Equal)
                    .unwrap_or(Ordering::Equal)
            })
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn f64t(shape: &[usize], v: &[f64]) -> TensorVal {
        TensorVal::from_f64(shape, v.to_vec()).unwrap()
    }

    #[test]
    fn bf16_rne_ties_inf_nan_subnormal() {
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8000)), 0x3f80); // tie -> even
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f81_8000)), 0x3f82); // tie -> even (up)
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8001)), 0x3f81);
        assert_eq!(f32_to_bf16(f32::INFINITY), 0x7f80);
        assert_eq!(f32_to_bf16(f32::NEG_INFINITY), 0xff80);
        assert_eq!(f32_to_bf16(f32::MAX), 0x7f80); // overflow rounds to Inf
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
        assert_eq!(f32_to_bf16(-0.0), 0x8000);
        assert_eq!(f32_to_bf16(f32::from_bits(0x0000_8000)), 0x0000); // subnormal tie -> even
        assert_eq!(f32_to_bf16(f32::from_bits(0x0001_8000)), 0x0002);
        assert_eq!(f32_to_bf16(f32::from_bits(0x0000_8001)), 0x0001);
        // Exhaustive: every non-NaN bf16 survives the round trip.
        for h in 0..=u16::MAX {
            let f = bf16_to_f32(h);
            if f.is_nan() {
                assert!(bf16_to_f32(f32_to_bf16(f)).is_nan());
            } else {
                assert_eq!(f32_to_bf16(f), h, "bf16 {:#06x}", h);
            }
        }
    }

    #[test]
    fn f16_rne_ties_inf_nan_subnormal() {
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(65519.0), 0x7bff);
        assert_eq!(f32_to_f16(65520.0), 0x7c00); // tie -> even is Inf
        assert_eq!(f32_to_f16(1.0e9), 0x7c00);
        assert_eq!(f32_to_f16(-1.0e9), 0xfc00);
        assert_eq!(f32_to_f16(2f32.powi(-24)), 0x0001); // smallest subnormal
        assert_eq!(f32_to_f16(2f32.powi(-25)), 0x0000); // tie -> even (zero)
        assert_eq!(f32_to_f16(1.5 * 2f32.powi(-25)), 0x0001);
        assert_eq!(f32_to_f16(3.0 * 2f32.powi(-25)), 0x0002); // 1.5 ulp tie -> even 2
        assert_eq!(f32_to_f16(2f32.powi(-14)), 0x0400); // smallest normal
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(f32::from_bits(1)), 0x0000); // f32 subnormal underflows
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        for h in 0..=u16::MAX {
            let f = f16_to_f32(h);
            if f.is_nan() {
                assert!(f16_to_f32(f32_to_f16(f)).is_nan());
            } else {
                assert_eq!(f32_to_f16(f), h, "f16 {:#06x}", h);
            }
        }
    }

    #[test]
    fn f64_to_low_precision_avoids_double_rounding() {
        // Just above the bf16 tie 1 + 2^-8: naive f64 -> f32 -> bf16 rounds
        // to the tie and then to even (1.0); the correct answer rounds up.
        let x = 1.0 + 2f64.powi(-8) + 2f64.powi(-30);
        assert_eq!(f32_to_bf16(x as f32), 0x3f80, "naive double rounding is wrong");
        assert_eq!(f64_to_bf16(x), 0x3f81);
        let y = 1.0 + 2f64.powi(-11) + 2f64.powi(-40);
        assert_eq!(f64_to_f16(y), 0x3c01);
        assert_eq!(f64_to_bf16(1.0 + 2f64.powi(-8)), 0x3f80); // exact tie stays even
        assert_eq!(f64_to_f16(1e300), 0x7c00);
        assert_eq!(f64_to_bf16(-1e-300), 0x8000);
    }

    #[test]
    fn all_seven_dtypes_construct_compute_and_cast() {
        let base = [1.5, -2.25, 3.0];
        for dt in DType::ALL {
            let vals: Vec<f64> = match dt {
                DType::Bool => vec![1.0, 0.0, 1.0],
                d if d.is_int() => vec![1.0, -2.0, 3.0],
                _ => base.to_vec(),
            };
            let t = TensorVal::from_f64_as(dt, &[3], vals.clone()).unwrap();
            assert_eq!(t.dtype(), dt);
            assert_eq!(t.shape(), &[3]);
            assert_eq!(t.to_f64_vec(), vals, "{} exact small values", dt);
            if dt != DType::Bool {
                let s = t.add(&t).unwrap();
                assert_eq!(s.to_f64_vec(), vals.iter().map(|v| v * 2.0).collect::<Vec<_>>());
                assert_eq!(t.sum_strict().unwrap().item().unwrap().as_f64(), vals.iter().sum::<f64>());
            } else {
                assert!(t.add(&t).is_err(), "Bool arithmetic is rejected");
            }
            let c = t.lt(&t).unwrap();
            assert_eq!(c.dtype(), DType::Bool);
            assert_eq!(c.bool_data().unwrap(), &[false, false, false]);
            for to in DType::ALL {
                let r = t.cast(to).unwrap();
                assert_eq!(r.dtype(), to);
                assert_eq!(r.shape(), &[3]);
            }
        }
        // Low-precision rounding on construction.
        let b = TensorVal::from_f64_as(DType::BF16, &[1], vec![1.0 + 2f64.powi(-9)]).unwrap();
        assert_eq!(b.to_f64_vec(), vec![1.0]);
        let h = TensorVal::from_f64_as(DType::F16, &[1], vec![70000.0]).unwrap();
        assert_eq!(h.to_f64_vec(), vec![f64::INFINITY]);
        let f = TensorVal::from_f32(&[1], vec![0.1]).unwrap();
        assert_eq!(f.to_f64_vec(), vec![0.1f32 as f64]);
        // F32 arithmetic rounds per operation.
        let one = TensorVal::from_f64_as(DType::F32, &[], vec![1.0]).unwrap();
        let tiny = TensorVal::from_f64_as(DType::F32, &[], vec![2f64.powi(-30)]).unwrap();
        assert_eq!(one.add(&tiny).unwrap().to_f64_vec(), vec![1.0]);
        // Integer overflow is an error, never a wrap.
        let big = TensorVal::from_i32(&[1], vec![i32::MAX]).unwrap();
        assert_eq!(big.add(&TensorVal::from_i32(&[1], vec![1]).unwrap()).unwrap_err().code(), "E_TENSOR_OVERFLOW");
        let big64 = TensorVal::from_i64(&[1], vec![i64::MAX]).unwrap();
        assert!(big64.mul(&big64).is_err());
        assert!(TensorVal::from_i64(&[1], vec![1]).unwrap().div(&TensorVal::from_i64(&[1], vec![0]).unwrap()).is_err());
        assert!(TensorVal::from_f64(&[1], vec![f64::NAN]).unwrap().cast(DType::I64).is_err());
        assert!(TensorVal::from_f64_as(DType::I32, &[1], vec![1e12]).is_err());
        assert!(f64t(&[1], &[1.0]).add(&TensorVal::from_i64(&[1], vec![1]).unwrap()).is_err(), "no implicit promotion");
    }

    #[test]
    fn strict_sum_negative_zero_bit_exact() {
        let s = f64t(&[1], &[-0.0]).sum_strict().unwrap();
        assert_eq!(s.f64_data().unwrap()[0].to_bits(), (-0.0f64).to_bits());
        let s = f64t(&[2], &[-0.0, 0.0]).sum_strict().unwrap();
        assert_eq!(s.f64_data().unwrap()[0].to_bits(), 0.0f64.to_bits());
        let s = f64t(&[2], &[-0.0, -0.0]).sum_strict().unwrap();
        assert_eq!(s.f64_data().unwrap()[0].to_bits(), (-0.0f64).to_bits());
        let s = f64t(&[0], &[]).sum_strict().unwrap();
        assert_eq!(s.f64_data().unwrap()[0].to_bits(), 0.0f64.to_bits());
        for dt in [DType::F32, DType::BF16, DType::F16] {
            let s = TensorVal::from_f64_as(dt, &[1], vec![-0.0]).unwrap().sum_strict().unwrap();
            assert!(s.same_bits(&TensorVal::from_f64_as(dt, &[], vec![-0.0]).unwrap()), "{}", dt);
        }
        // Left-to-right order is observable: (1e16 + 1) + -1e16 vs pairwise.
        let t = f64t(&[3], &[1e16, 1.0, -1e16]);
        assert_eq!(t.sum_strict().unwrap().f64_data().unwrap()[0], 0.0);
        // Axis sums keep strict order and the -0.0 start per output.
        let m = f64t(&[2, 2], &[-0.0, -0.0, 1.0, 2.0]);
        let s0 = m.sum_axis_strict(1).unwrap();
        assert_eq!(s0.f64_data().unwrap()[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(s0.f64_data().unwrap()[1], 3.0);
        let e = TensorVal::zeros(DType::F64, &[2, 0]).unwrap().sum_axis_strict(1).unwrap();
        assert_eq!(e.shape(), &[2]);
        assert!(e.f64_data().unwrap().iter().all(|x| x.to_bits() == 0));
    }

    #[test]
    fn contractions_and_sums_accumulate_in_f64_and_round_once() {
        // The locked rule (Fable FB-1): per-operation half-precision
        // rounding would stall these at 2048 (F16) and 256 (BF16).
        let a = TensorVal::ones(DType::F16, &[1, 4096]).unwrap();
        let b = TensorVal::ones(DType::F16, &[4096, 1]).unwrap();
        assert_eq!(a.matmul(&b).unwrap().f64_data().unwrap()[0], 4096.0);
        let sum = |t: TensorVal| t.reduce_sum_all().unwrap().f64_data().unwrap()[0];
        assert_eq!(sum(TensorVal::ones(DType::F16, &[4096]).unwrap()), 4096.0);
        assert_eq!(sum(TensorVal::from_f64_as(DType::F16, &[4096], vec![0.1; 4096]).unwrap()), 409.5);
        assert_eq!(sum(TensorVal::ones(DType::BF16, &[512]).unwrap()), 512.0);
        // One rounding at the end: 1 + 2^-24 + 2^-24 is 1 + 2^-23 in F32
        // (per-operation rounding would lose both halves to ties-to-even).
        let h = 2f64.powi(-24);
        let x = TensorVal::from_f64_as(DType::F32, &[1, 3], vec![1.0, h, h]).unwrap();
        let ones = TensorVal::ones(DType::F32, &[3, 1]).unwrap();
        assert_eq!(x.matmul(&ones).unwrap().f64_data().unwrap()[0], 1.0 + 2f64.powi(-23));
        assert_eq!(sum(TensorVal::from_f64_as(DType::F32, &[3], vec![1.0, h, h]).unwrap()), 1.0 + 2f64.powi(-23));
        // The accumulator starts from +0.0.
        let z = TensorVal::from_f64(&[1, 1], vec![-0.0]).unwrap();
        assert_eq!(z.matmul(&f64t(&[1, 1], &[1.0])).unwrap().f64_data().unwrap()[0].to_bits(), 0.0f64.to_bits());
        // Strict sums keep their per-step rounding and -0.0 start.
        assert_eq!(TensorVal::ones(DType::F16, &[4096]).unwrap().sum_strict().unwrap().f64_data().unwrap()[0], 2048.0);
    }

    #[test]
    fn reduce_sum_reassociates_explicitly() {
        let v: Vec<f64> = (0..64).map(|i| if i % 2 == 0 { 1e16 } else { 1.0 }).collect();
        let t = f64t(&[64], &v);
        let strict = t.sum_strict().unwrap().f64_data().unwrap()[0];
        let fast = t.reduce_sum_all().unwrap().f64_data().unwrap()[0];
        assert_eq!(strict, 3.2e17);
        assert!(fast >= strict, "pairwise keeps more of the small terms");
        assert_eq!(f64t(&[0], &[]).reduce_sum_all().unwrap().f64_data().unwrap()[0].to_bits(), 0);
    }

    #[test]
    fn empty_axes_are_safe() {
        let e = TensorVal::zeros(DType::F64, &[0]).unwrap();
        assert!(e.max_opt().is_none());
        assert!(e.min_opt().is_none());
        assert!(e.argmax_opt().is_none());
        assert!(e.argmin_opt().is_none());
        assert!(e.mean_opt().unwrap().is_none());
        assert!(TensorVal::zeros(DType::F64, &[3, 0]).unwrap().reduce_max_opt(1).unwrap().is_none());
        let r = TensorVal::zeros(DType::F64, &[0, 3]).unwrap().reduce_max_opt(1).unwrap().unwrap();
        assert_eq!(r.shape(), &[0]);
        // Size-0 matmul axes.
        let a = TensorVal::zeros(DType::F64, &[0, 3]).unwrap();
        let b = TensorVal::ones(DType::F64, &[3, 2]).unwrap();
        assert_eq!(a.matmul(&b).unwrap().shape(), &[0, 2]);
        let a = TensorVal::ones(DType::F64, &[2, 0]).unwrap();
        let b = TensorVal::ones(DType::F64, &[0, 3]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), &[2, 3]);
        assert!(c.f64_data().unwrap().iter().all(|x| x.to_bits() == 0), "empty contraction is +0.0");
        let ai = TensorVal::zeros(DType::I64, &[2, 0]).unwrap();
        let bi = TensorVal::zeros(DType::I64, &[0, 2]).unwrap();
        assert_eq!(ai.matmul(&bi).unwrap().i64_data().unwrap(), &[0, 0, 0, 0]);
        assert_eq!(TensorVal::zeros(DType::F64, &[0]).unwrap().dot(&TensorVal::zeros(DType::F64, &[0]).unwrap()).unwrap().shape(), &[] as &[usize]);
        // max/argmax under NumPy order.
        let t = f64t(&[4], &[1.0, f64::NAN, 3.0, f64::NAN]);
        assert_eq!(t.argmax_opt(), Some(1));
        assert_eq!(t.argmin_opt(), Some(0));
        assert!(t.max_opt().unwrap().f64_data().unwrap()[0].is_nan());
        let m = f64t(&[2, 3], &[1.0, 5.0, 2.0, -1.0, -3.0, -2.0]);
        assert_eq!(m.reduce_max_opt(1).unwrap().unwrap().to_f64_vec(), vec![5.0, -1.0]);
        assert_eq!(m.reduce_max_opt(0).unwrap().unwrap().to_f64_vec(), vec![1.0, 5.0, 2.0]);
        // numel overflow is checked, but any zero dim gives an empty tensor.
        assert_eq!(numel(&[usize::MAX, 2]).unwrap_err().code(), "E_TENSOR_OVERFLOW");
        assert_eq!(numel(&[usize::MAX, usize::MAX, 0]).unwrap(), 0);
    }

    #[test]
    fn law_zero_equality_and_total_order() {
        let a = f64t(&[2], &[-0.0, f64::NAN]);
        let b = f64t(&[2], &[0.0, -f64::NAN]);
        assert_eq!(a, b, "-0.0 == 0.0 and NaN == NaN");
        assert!(!a.same_bits(&b), "same_bits sees the sign and payload");
        assert!(a.same_bits(&a.clone()));
        let mut v = [f64t(&[1], &[f64::NAN]), f64t(&[1], &[f64::INFINITY]), f64t(&[1], &[-1.0]), f64t(&[1], &[f64::NEG_INFINITY])];
        v.sort();
        let order: Vec<f64> = v.iter().map(|t| t.f64_data().unwrap()[0]).collect();
        assert_eq!(&order[..3], &[f64::NEG_INFINITY, -1.0, f64::INFINITY]);
        assert!(order[3].is_nan());
        // Agrees with the evaluator's float order elementwise.
        for (x, y) in [(1.0, f64::NAN), (-0.0, 0.0), (2.0, 1.0)] {
            assert_eq!(f64t(&[1], &[x]).cmp(&f64t(&[1], &[y])), crate::eval::numpy_cmp(x, y));
        }
        // dtype and shape participate.
        assert_ne!(f64t(&[1], &[1.0]), TensorVal::from_f64_as(DType::F32, &[1], vec![1.0]).unwrap());
        assert!(f64t(&[1], &[9.0]) < f64t(&[2], &[0.0, 0.0]));
        // Elementwise comparisons follow Law Zero too.
        let c = f64t(&[3], &[f64::NAN, -0.0, 1.0]).eq_elem(&f64t(&[3], &[f64::NAN, 0.0, 2.0])).unwrap();
        assert_eq!(c.bool_data().unwrap(), &[true, true, false]);
        let c = f64t(&[2], &[1.0, f64::NAN]).lt(&f64t(&[2], &[f64::NAN, 1.0])).unwrap();
        assert_eq!(c.bool_data().unwrap(), &[true, false]);
    }

    #[test]
    fn pure_value_semantics_never_alias() {
        let a = f64t(&[2], &[1.0, 2.0]);
        let b = a.reshape(&[2, 1]).unwrap();
        let c = a.add(&a).unwrap();
        assert_eq!(a.to_f64_vec(), vec![1.0, 2.0]);
        assert_eq!(b.to_f64_vec(), vec![1.0, 2.0]);
        assert_eq!(c.to_f64_vec(), vec![2.0, 4.0]);
        let mut v = a.to_f64_vec();
        v[0] = 99.0;
        assert_eq!(a.to_f64_vec(), vec![1.0, 2.0]);
    }

    #[test]
    fn data_movement_ops() {
        let t = f64t(&[2, 3], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(t.transpose(&[1, 0]).unwrap().to_f64_vec(), vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
        assert!(t.transpose(&[0, 0]).is_err());
        assert_eq!(t.window(&[0, 1], &[2, 2]).unwrap().to_f64_vec(), vec![1.0, 2.0, 4.0, 5.0]);
        assert_eq!(t.slice(&[1, 0], &[2, 3]).unwrap().to_f64_vec(), vec![3.0, 4.0, 5.0]);
        assert_eq!(t.window(&[1, 2], &[1, 2]).unwrap_err().code(), "E_TENSOR_BOUNDS");
        let p = f64t(&[2], &[1.0, 2.0]).pad(&[1], &[2]).unwrap();
        assert_eq!(p.to_f64_vec(), vec![0.0, 1.0, 2.0, 0.0, 0.0]);
        let b = f64t(&[3], &[1.0, 2.0, 3.0]).broadcast_to(&[2, 3]).unwrap();
        assert_eq!(b.to_f64_vec(), vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
        assert_eq!(b.unbroadcast_to(&[3]).unwrap().to_f64_vec(), vec![2.0, 4.0, 6.0]);
        assert_eq!(b.unbroadcast_to(&[2, 1]).unwrap().to_f64_vec(), vec![6.0, 6.0]);
        assert!(b.unbroadcast_to(&[2]).is_err());
        let c = TensorVal::concatenate(&[&t, &f64t(&[2, 1], &[9.0, 8.0])], 1).unwrap();
        assert_eq!(c.shape(), &[2, 4]);
        assert_eq!(c.to_f64_vec(), vec![0.0, 1.0, 2.0, 9.0, 3.0, 4.0, 5.0, 8.0]);
        assert_eq!(TensorVal::arange(DType::I32, 4).unwrap().i64_data().unwrap(), &[0, 1, 2, 3]);
        assert_eq!(TensorVal::full(DType::BF16, &[2], 0.1).unwrap().to_f64_vec()[0], bf16_to_f32(f64_to_bf16(0.1)) as f64);
    }

    #[test]
    fn gather_bounds_checked_and_scatter_deterministic() {
        let e = f64t(&[3, 2], &[0.0, 1.0, 10.0, 11.0, 20.0, 21.0]);
        let idx = TensorVal::from_i64(&[2, 2], vec![2, 0, 1, 1]).unwrap();
        let g = e.gather(&idx, 0).unwrap();
        assert_eq!(g.shape(), &[2, 2, 2]);
        assert_eq!(g.to_f64_vec(), vec![20.0, 21.0, 0.0, 1.0, 10.0, 11.0, 10.0, 11.0]);
        let g1 = e.gather(&TensorVal::from_i32(&[1], vec![1]).unwrap(), 1).unwrap();
        assert_eq!(g1.to_f64_vec(), vec![1.0, 11.0, 21.0]);
        assert_eq!(e.gather(&TensorVal::from_i64(&[1], vec![3]).unwrap(), 0).unwrap_err(), TensorError::Bounds { axis: 0, index: 3, dim: 3 });
        assert_eq!(e.gather(&TensorVal::from_i64(&[1], vec![-1]).unwrap(), 0).unwrap_err().code(), "E_TENSOR_BOUNDS");
        assert!(e.gather(&f64t(&[1], &[0.0]), 0).is_err());
        let z = TensorVal::zeros(DType::F64, &[3, 2]).unwrap();
        let s = z.scatter_add(&idx, &g, 0).unwrap();
        assert_eq!(s.to_f64_vec(), vec![0.0, 1.0, 20.0, 22.0, 20.0, 21.0]);
        // Deterministic order with duplicates: (1e16 + 1) + -1e16 == 0 in strict order.
        let base = TensorVal::zeros(DType::F64, &[1]).unwrap();
        let ix = TensorVal::from_i64(&[3], vec![0, 0, 0]).unwrap();
        let up = f64t(&[3], &[1e16, 1.0, -1e16]);
        assert_eq!(base.scatter_add(&ix, &up, 0).unwrap().to_f64_vec(), vec![0.0]);
        assert!(base.scatter_add(&TensorVal::from_i64(&[1], vec![1]).unwrap(), &f64t(&[1], &[1.0]), 0).is_err());
    }

    /// v1.1-final H3: duplicate-index updates of a half-precision cell
    /// accumulate in `f64` from the cell's value and round once. Rounding
    /// to BF16 after each of 1,024 updates of 0.0718 stalls well short of
    /// the exact 73.5.
    #[test]
    fn scatter_add_half_precision_accumulates_in_f64_and_rounds_once() {
        let step = 147.0 / 2048.0; // 0.07177734375, exact in BF16 and F16
        let n = 1024;
        for dt in [DType::BF16, DType::F16] {
            let base = TensorVal::from_f64_as(dt, &[2, 1], vec![0.0, 1.0]).unwrap();
            let ix = TensorVal::from_i64(&[n + 1], (0..=n as i64).map(|i| if i == n as i64 { 1 } else { 0 }).collect()).unwrap();
            let up = TensorVal::from_f64_as(dt, &[n + 1, 1], vec![step; n + 1]).unwrap();
            let s = base.scatter_add(&ix, &up, 0).unwrap();
            assert_eq!(s.dtype(), dt);
            assert_eq!(s.to_f64_vec(), vec![73.5, dt.round(1.0 + step)], "{dt}");
            let mut stepwise = 0.0;
            for _ in 0..n {
                stepwise = dt.round(stepwise + step);
            }
            assert_ne!(stepwise, 73.5, "{dt}: per-step rounding must differ for this test to bite");
        }
        // A cell no update reaches keeps its value bit for bit.
        let base = TensorVal::from_f64_as(DType::BF16, &[2], vec![-0.0, 3.0]).unwrap();
        let s = base.scatter_add(&TensorVal::from_i64(&[1], vec![1]).unwrap(), &TensorVal::from_f64_as(DType::BF16, &[1], vec![0.5]).unwrap(), 0).unwrap();
        assert_eq!(s.to_f64_vec()[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(s.to_f64_vec()[1], 3.5);
    }

    #[test]
    fn select_never_mixes_unselected_inf_or_nan() {
        let c = TensorVal::from_bool(&[3], vec![true, false, true]).unwrap();
        let a = f64t(&[3], &[1.0, f64::INFINITY, 3.0]);
        let b = f64t(&[3], &[f64::NAN, 2.0, f64::NEG_INFINITY]);
        let r = TensorVal::select(&c, &a, &b).unwrap();
        assert_eq!(r.to_f64_vec(), vec![1.0, 2.0, 3.0]);
        let r = TensorVal::select(&TensorVal::from_bool(&[], vec![false]).unwrap(), &a, &f64t(&[], &[0.0])).unwrap();
        assert_eq!(r.to_f64_vec(), vec![0.0, 0.0, 0.0]);
        assert!(TensorVal::select(&a, &a, &a).is_err());
    }

    #[test]
    fn contractions_matmul_bmm_dot_general_conv() {
        let a = f64t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = f64t(&[3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        assert_eq!(a.matmul(&b).unwrap().to_f64_vec(), vec![58.0, 64.0, 139.0, 154.0]);
        assert!(a.matmul(&a).is_err());
        assert_eq!(f64t(&[3], &[1.0, 2.0, 3.0]).dot(&f64t(&[3], &[4.0, 5.0, 6.0])).unwrap().to_f64_vec(), vec![32.0]);
        // bmm with a broadcast batch: [2, 2, 3] x [3, 2] (batch broadcast).
        let a3 = TensorVal::concatenate(&[&a.reshape(&[1, 2, 3]).unwrap(), &a.reshape(&[1, 2, 3]).unwrap()], 0).unwrap();
        let r = a3.bmm(&b).unwrap();
        assert_eq!(r.shape(), &[2, 2, 2]);
        assert_eq!(r.to_f64_vec(), vec![58.0, 64.0, 139.0, 154.0, 58.0, 64.0, 139.0, 154.0]);
        let r = a3.bmm(&b.reshape(&[1, 3, 2]).unwrap()).unwrap();
        assert_eq!(r.shape(), &[2, 2, 2]);
        // dot_general with batch and contracting dims == bmm.
        let dg = a3
            .dot_general(
                &TensorVal::concatenate(&[&b.reshape(&[1, 3, 2]).unwrap(), &b.reshape(&[1, 3, 2]).unwrap()], 0).unwrap(),
                &DotDims { lhs_batch: vec![0], rhs_batch: vec![0], lhs_contract: vec![2], rhs_contract: vec![1] },
            )
            .unwrap();
        assert_eq!(dg, r);
        // Integer matmul is exact and checked.
        let ai = TensorVal::from_i64(&[1, 2], vec![2, 3]).unwrap();
        let bi = TensorVal::from_i64(&[2, 1], vec![4, 5]).unwrap();
        assert_eq!(ai.matmul(&bi).unwrap().i64_data().unwrap(), &[23]);
        // conv2d: 1x1x3x3 input, 1x1x2x2 ones kernel, stride 1, no pad.
        let x = f64t(&[1, 1, 3, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let w = TensorVal::ones(DType::F64, &[1, 1, 2, 2]).unwrap();
        let cfg = ConvCfg::new([1, 1], [(0, 0), (0, 0)]);
        assert_eq!(x.conv2d(&w, None, &cfg).unwrap().to_f64_vec(), vec![12.0, 16.0, 24.0, 28.0]);
        let bias = f64t(&[1], &[0.5]);
        assert_eq!(x.conv2d(&w, Some(&bias), &cfg).unwrap().to_f64_vec(), vec![12.5, 16.5, 24.5, 28.5]);
        let cfg2 = ConvCfg::new([2, 2], [(1, 1), (1, 1)]);
        let y = x.conv2d(&w, None, &cfg2).unwrap();
        assert_eq!(y.shape(), &[1, 1, 2, 2]);
        assert_eq!(y.to_f64_vec(), vec![1.0, 5.0, 11.0, 28.0]);
        // Adjoint identities: <conv(x, w), g> == <x, bwd_input(g, w)> == <w, bwd_weight(x, g)>.
        let g = f64t(&[1, 1, 2, 2], &[0.5, -1.0, 2.0, 0.25]);
        let ip = |p: &TensorVal, q: &TensorVal| p.mul(q).unwrap().sum_strict().unwrap().to_f64_vec()[0];
        let lhs = ip(&y, &g);
        let gx = g.conv2d_backward_input(&w, &cfg2, [3, 3]).unwrap();
        let gw = x.conv2d_backward_weight(&g, &cfg2, [2, 2]).unwrap();
        assert!((lhs - ip(&x, &gx)).abs() < 1e-12);
        assert!((lhs - ip(&w, &gw)).abs() < 1e-12);
        // Padding participates: an infinite kernel against zero padding gives NaN like real hardware.
        let winf = f64t(&[1, 1, 1, 1], &[f64::INFINITY]);
        let yp = f64t(&[1, 1, 1, 1], &[1.0]).conv2d(&winf, None, &ConvCfg::new([1, 1], [(1, 0), (0, 0)])).unwrap();
        assert!(yp.to_f64_vec()[0].is_nan());
        assert!(x.conv2d(&w, None, &ConvCfg::new([0, 1], [(0, 0), (0, 0)])).is_err());
    }

    #[test]
    fn softmax_layernorm_mean() {
        let x = f64t(&[2, 3], &[1.0, 2.0, 3.0, 1000.0, 1000.0, f64::NEG_INFINITY]);
        let s = x.softmax(1).unwrap();
        let v = s.to_f64_vec();
        assert!((v[0] + v[1] + v[2] - 1.0).abs() < 1e-15);
        assert_eq!(&v[3..], &[0.5, 0.5, 0.0]);
        let ln = x.window(&[0, 0], &[1, 3]).unwrap().layernorm(1e-5, None, None).unwrap();
        let lv = ln.to_f64_vec();
        assert!(lv.iter().sum::<f64>().abs() < 1e-12);
        let g = f64t(&[3], &[2.0, 2.0, 2.0]);
        let b = f64t(&[3], &[1.0, 1.0, 1.0]);
        let ln2 = x.window(&[0, 0], &[1, 3]).unwrap().layernorm(1e-5, Some(&g), Some(&b)).unwrap();
        assert!((ln2.to_f64_vec()[0] - (2.0 * lv[0] + 1.0)).abs() < 1e-12);
        assert!(x.layernorm(1e-5, Some(&f64t(&[2], &[1.0, 1.0])), None).is_err());
        assert_eq!(f64t(&[4], &[1.0, 2.0, 3.0, 4.0]).mean_opt().unwrap().unwrap().to_f64_vec(), vec![2.5]);
        assert!(TensorVal::from_i64(&[1], vec![1]).unwrap().mean_opt().is_err());
    }
}
