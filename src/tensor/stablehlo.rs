//! StableHLO MLIR export for `@kernel` graphs (PLAN_V1.md §3, §7) and a
//! zero-dependency structural validator.
//!
//! [`emit_stablehlo`] lowers a [`DiffGraph`] — a forward model or any graph
//! produced by [`jvp_graph`](super::ad::jvp_graph),
//! [`vjp_graph`](super::ad::vjp_graph) or
//! [`value_and_grad_graph`](super::ad::value_and_grad_graph) — to one
//! `module @<name> { func.func @<fn>(...) -> (...) { ... } }`. Complex ops use
//! MLIR's generic form (`"stablehlo.dot_general"(...) {...} : (...) -> ...`),
//! elementwise ops the short form, and convolutions StableHLO's documented
//! pretty form with explicit `dim_numbers` and `window`.
//!
//! Semantics carried across the boundary:
//!
//! - Law Zero: float comparisons lower to the NumPy total order
//!   (`-0.0 == 0.0`, `NaN == NaN` sorted last) built from IEEE compares, so the
//!   exported kernel agrees with the CPU oracle.
//! - `stablehlo.gather` silently clamps out-of-range indices, which the oracle
//!   never does; every gather (and scatter) therefore also computes an `i1`
//!   flag `all(0 <= idx && idx < dim)`, and the conjunction of all flags is an
//!   extra trailing `tensor<i1>` function result the host must check.
//! - Locked Council Choice 4A: a strict left-to-right `sum` has no parallel
//!   lowering, so it is rejected inside `@kernel` with `E_KERNEL_STRICT_SUM`;
//!   the program must choose `reduce_sum` (parallel) or `scan` (sequential,
//!   lowered to `stablehlo.while`).
//!
//! [`validate_stablehlo_mlir`] re-parses MLIR text in this canonical style and
//! checks balanced regions, SSA def-before-use and uniqueness, tensor types,
//! per-op shape rules, region signatures, the gather validity guard and the
//! function's return types.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use super::ad::{BinaryOp, DiffGraph, DiffOp, ScanSpec, UnaryOp};
use super::engine::{dot_general_shape, f64_to_bf16, f64_to_f16, CmpDir, DType, DotDims, TensorVal};

/// Why a graph has no `@kernel` StableHLO lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StableHloError {
    /// A strict left-to-right `sum` inside `@kernel` (Council Choice 4A).
    StrictSumInKernel { graph: String, node: usize },
    Unsupported(String),
}

impl StableHloError {
    pub fn code(&self) -> &'static str {
        match self {
            StableHloError::StrictSumInKernel { .. } => "E_KERNEL_STRICT_SUM",
            StableHloError::Unsupported(_) => "E_STABLEHLO_UNSUPPORTED",
        }
    }
}

impl fmt::Display for StableHloError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StableHloError::StrictSumInKernel { graph, node } => write!(
                f,
                "{}: strict left-to-right `sum` (node {} of `{}`) has no parallel lowering inside `@kernel`; \
                 use `reduce_sum` for an explicitly reassociating parallel sum or `scan` for a sequential one",
                self.code(),
                node,
                graph
            ),
            StableHloError::Unsupported(m) => write!(f, "{}: {}", self.code(), m),
        }
    }
}

impl std::error::Error for StableHloError {}

type HResult<T> = Result<T, StableHloError>;

fn unsupported<T>(m: String) -> HResult<T> {
    Err(StableHloError::Unsupported(m))
}

fn is_int_arith(dt: DType, op: &DiffOp) -> bool {
    dt.is_int()
        && matches!(
            op,
            DiffOp::Binary(_)
                | DiffOp::Unary(UnaryOp::Neg | UnaryOp::Abs)
                | DiffOp::DotGeneral(_)
                | DiffOp::Conv2d(_)
                | DiffOp::Conv2dBackInput { .. }
                | DiffOp::Conv2dBackWeight { .. }
                | DiffOp::ReduceSum { .. }
                | DiffOp::SumStrict { .. }
                | DiffOp::UnbroadcastTo(_)
                | DiffOp::ScatterAdd { .. }
                | DiffOp::ScatterAddInto { .. }
                | DiffOp::FiniteEnum { .. }
        )
}

/// `tensor<2x3xf64>`, `tensor<f32>`, `tensor<0x4xi1>`.
pub fn tensor_type(dtype: DType, shape: &[usize]) -> String {
    let mut s = String::from("tensor<");
    for d in shape {
        s.push_str(&d.to_string());
        s.push('x');
    }
    s.push_str(dtype.mlir());
    s.push('>');
    s
}

fn arr<T: fmt::Display>(v: &[T]) -> String {
    if v.is_empty() {
        "array<i64>".into()
    } else {
        format!("array<i64: {}>", join(v))
    }
}

fn join<T: fmt::Display>(v: &[T]) -> String {
    v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")
}

fn list<T: fmt::Display>(v: &[T]) -> String {
    format!("[{}]", join(v))
}

/// An MLIR float literal: decimal with a mandatory `.` when finite (exactly
/// representable in the dtype), the dtype-width hex bit pattern otherwise.
fn float_lit(x: f64, dt: DType) -> String {
    if !x.is_finite() {
        return match dt {
            DType::F32 => format!("0x{:08X}", (x as f32).to_bits()),
            DType::BF16 => format!("0x{:04X}", f64_to_bf16(x)),
            DType::F16 => format!("0x{:04X}", f64_to_f16(x)),
            _ => format!("0x{:016X}", x.to_bits()),
        };
    }
    let s = format!("{:e}", x);
    match s.split_once('e') {
        Some((m, e)) if !m.contains('.') => format!("{}.0e{}", m, e),
        _ => s,
    }
}

fn scalar_lit(dt: DType, x: f64) -> String {
    match dt {
        DType::Bool => (x != 0.0).to_string(),
        DType::I64 | DType::I32 => (x as i64).to_string(),
        _ => float_lit(x, dt),
    }
}

fn elem_lit(t: &TensorVal, i: usize) -> String {
    if let Some(b) = t.bool_data() {
        b[i].to_string()
    } else if let Some(v) = t.i64_data() {
        v[i].to_string()
    } else {
        float_lit(t.f64_data().map_or(0.0, |v| v[i]), t.dtype())
    }
}

fn dense(t: &TensorVal) -> String {
    let n = t.numel();
    if n == 0 || (0..n).all(|i| t.bits(i) == t.bits(0)) {
        return if n == 0 { scalar_lit(t.dtype(), 0.0) } else { elem_lit(t, 0) };
    }
    fn rec(t: &TensorVal, dims: &[usize], off: &mut usize) -> String {
        match dims.split_first() {
            None => {
                let s = elem_lit(t, *off);
                *off += 1;
                s
            }
            Some((&d, rest)) => {
                let parts: Vec<String> = (0..d).map(|_| rec(t, rest, off)).collect();
                format!("[{}]", parts.join(", "))
            }
        }
    }
    let mut off = 0;
    rec(t, t.shape(), &mut off)
}

fn valid_symbol(s: &str) -> bool {
    let mut c = s.chars();
    matches!(c.next(), Some(ch) if ch.is_ascii_alphabetic() || ch == '_') && c.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

struct Emitter {
    out: String,
    next: usize,
    indent: usize,
    guards: Vec<String>,
    region_depth: usize,
}

impl Emitter {
    fn fresh(&mut self) -> String {
        let s = format!("%v{}", self.next);
        self.next += 1;
        s
    }

    fn line(&mut self, s: &str) {
        for _ in 0..self.indent {
            self.out.push_str("  ");
        }
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn op(&mut self, rhs: String) -> String {
        let v = self.fresh();
        self.line(&format!("{} = {}", v, rhs));
        v
    }

    fn splat(&mut self, dt: DType, shape: &[usize], x: f64) -> String {
        self.op(format!("stablehlo.constant dense<{}> : {}", scalar_lit(dt, x), tensor_type(dt, shape)))
    }

    fn bin(&mut self, name: &str, a: &str, b: &str, t: &str) -> String {
        self.op(format!("stablehlo.{} {}, {} : {}", name, a, b, t))
    }

    fn un(&mut self, name: &str, a: &str, t: &str) -> String {
        self.op(format!("stablehlo.{} {} : {}", name, a, t))
    }

    fn bcast_dims(&mut self, v: &str, dt: DType, from: &[usize], dims: &[usize], to: &[usize]) -> String {
        if from == to && dims.iter().enumerate().all(|(i, &d)| i == d) {
            return v.to_string();
        }
        self.op(format!(
            "\"stablehlo.broadcast_in_dim\"({}) {{broadcast_dimensions = {}}} : ({}) -> {}",
            v,
            arr(dims),
            tensor_type(dt, from),
            tensor_type(dt, to)
        ))
    }

    /// NumPy-style broadcast (trailing alignment).
    fn bcast(&mut self, v: &str, dt: DType, from: &[usize], to: &[usize]) -> String {
        let off = to.len() - from.len();
        let dims: Vec<usize> = (0..from.len()).map(|i| i + off).collect();
        self.bcast_dims(v, dt, from, &dims, to)
    }

    fn reshape(&mut self, v: &str, dt: DType, from: &[usize], to: &[usize]) -> String {
        if from == to {
            return v.to_string();
        }
        self.op(format!("stablehlo.reshape {} : ({}) -> {}", v, tensor_type(dt, from), tensor_type(dt, to)))
    }

    // The host pairwise tree starts at its first element. Use -0 for
    // nonempty float slices to preserve an all-negative-zero sum, and
    // +0 for empty slices (the result is the initializer itself).
    fn sum_init(&mut self, dt: DType, from: &[usize], axes: &[usize]) -> String {
        let negative = dt.is_float() && axes.iter().all(|&a| from[a] != 0);
        self.splat(dt, &[], if negative { -0.0 } else { 0.0 })
    }

    /// `stablehlo.reduce` with an explicit `^bb0` region applying `kind`.
    fn reduce(&mut self, v: &str, dt: DType, from: &[usize], axes: &[usize], kind: &str, init: &str) -> String {
        let to: Vec<usize> = from.iter().enumerate().filter(|(i, _)| !axes.contains(i)).map(|(_, &d)| d).collect();
        let s = tensor_type(dt, &[]);
        let r = self.fresh();
        self.line(&format!("{} = \"stablehlo.reduce\"({}, {}) ({{", r, v, init));
        let (a, b) = (self.fresh(), self.fresh());
        self.line(&format!("^bb0({}: {}, {}: {}):", a, s, b, s));
        self.indent += 1;
        let c = self.bin(kind, &a, &b, &s);
        self.line(&format!("stablehlo.return {} : {}", c, s));
        self.indent -= 1;
        self.line(&format!(
            "}}) {{dimensions = {}}} : ({}, {}) -> {}",
            arr(axes),
            tensor_type(dt, from),
            s,
            tensor_type(dt, &to)
        ));
        r
    }

    fn compare_raw(&mut self, dir: &str, a: &str, b: &str, dt: DType, shape: &[usize]) -> String {
        let tin = tensor_type(dt, shape);
        self.op(format!(
            "\"stablehlo.compare\"({}, {}) {{comparison_direction = #stablehlo<comparison_direction {}>}} : ({}, {}) -> {}",
            a,
            b,
            dir,
            tin,
            tin,
            tensor_type(DType::Bool, shape)
        ))
    }

    /// Law Zero comparison: the NumPy total order on floats.
    fn compare(&mut self, dir: CmpDir, a: &str, b: &str, dt: DType, shape: &[usize]) -> String {
        if !dt.is_float() {
            return self.compare_raw(dir.mlir(), a, b, dt, shape);
        }
        let tb = tensor_type(DType::Bool, shape);
        let na = self.compare_raw("NE", a, a, dt, shape);
        let nb = self.compare_raw("NE", b, b, dt, shape);
        match dir {
            CmpDir::Eq | CmpDir::Ne => {
                let e = self.compare_raw("EQ", a, b, dt, shape);
                let both = self.bin("and", &na, &nb, &tb);
                let eq = self.bin("or", &e, &both, &tb);
                if dir == CmpDir::Eq {
                    eq
                } else {
                    self.un("not", &eq, &tb)
                }
            }
            CmpDir::Lt => {
                let l = self.compare_raw("LT", a, b, dt, shape);
                let nna = self.un("not", &na, &tb);
                let t = self.bin("and", &nb, &nna, &tb);
                self.bin("or", &l, &t, &tb)
            }
            CmpDir::Gt => {
                let l = self.compare_raw("GT", a, b, dt, shape);
                let nnb = self.un("not", &nb, &tb);
                let t = self.bin("and", &na, &nnb, &tb);
                self.bin("or", &l, &t, &tb)
            }
            CmpDir::Le => {
                let l = self.compare_raw("LE", a, b, dt, shape);
                self.bin("or", &l, &nb, &tb)
            }
            CmpDir::Ge => {
                let l = self.compare_raw("GE", a, b, dt, shape);
                self.bin("or", &l, &na, &tb)
            }
        }
    }

    fn slice(&mut self, v: &str, dt: DType, from: &[usize], starts: &[usize], lens: &[usize]) -> String {
        let limits: Vec<usize> = starts.iter().zip(lens).map(|(s, l)| s + l).collect();
        let strides = vec![1usize; from.len()];
        self.op(format!(
            "\"stablehlo.slice\"({}) {{limit_indices = {}, start_indices = {}, strides = {}}} : ({}) -> {}",
            v,
            arr(&limits),
            arr(starts),
            arr(&strides),
            tensor_type(dt, from),
            tensor_type(dt, lens)
        ))
    }

    /// `all(0 <= idx && idx < dim)` as a `tensor<i1>`, recorded as a guard.
    fn guard(&mut self, idx: &str, idt: DType, ishape: &[usize], dim: usize) -> HResult<()> {
        if self.region_depth > 0 {
            return unsupported("gather/scatter inside a scan body cannot export its index-validity guard".into());
        }
        let z = self.splat(idt, ishape, 0.0);
        let d = self.splat(idt, ishape, dim as f64);
        let ge = self.compare_raw("GE", idx, &z, idt, ishape);
        let lt = self.compare_raw("LT", idx, &d, idt, ishape);
        let ok = self.bin("and", &ge, &lt, &tensor_type(DType::Bool, ishape));
        let all = if ishape.is_empty() {
            ok
        } else {
            let t = self.splat(DType::Bool, &[], 1.0);
            let axes: Vec<usize> = (0..ishape.len()).collect();
            self.reduce(&ok, DType::Bool, ishape, &axes, "and", &t)
        };
        self.guards.push(all);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(
        &mut self,
        lhs: &str,
        rhs: &str,
        dn: &str,
        stride: [i64; 2],
        pad: [(i64, i64); 2],
        lhs_dil: [i64; 2],
        rhs_dil: [i64; 2],
        tl: &str,
        tr: &str,
        tout: &str,
    ) -> String {
        self.op(format!(
            "stablehlo.convolution({}, {}) dim_numbers = {}, window = {{stride = [{}, {}], pad = [[{}, {}], [{}, {}]], \
             lhs_dilate = [{}, {}], rhs_dilate = [{}, {}]}} {{batch_group_count = 1 : i64, feature_group_count = 1 : i64}} : ({}, {}) -> {}",
            lhs, rhs, dn, stride[0], stride[1], pad[0].0, pad[0].1, pad[1].0, pad[1].1, lhs_dil[0], lhs_dil[1], rhs_dil[0], rhs_dil[1], tl, tr, tout
        ))
    }

    fn emit_graph(&mut self, g: &DiffGraph, args: &[String]) -> HResult<Vec<String>> {
        let mut live = g.live();
        // A dead node stays when running it could stop the program (an index
        // out of range, integer overflow or division by zero, an effect, or a
        // `Scan` whose body may hold one of these), so that a device stops
        // where the host does. A dead float strict sum cannot stop, so a
        // kernel that never uses one does not need the ordered reduction
        // StableHLO lacks: it is dropped, and a live one is refused.
        for (id, n) in g.nodes().iter().enumerate() {
            if is_int_arith(n.dtype, &n.op)
                || matches!(
                    &n.op,
                    DiffOp::Gather { .. }
                        | DiffOp::ScatterAdd { .. }
                        | DiffOp::ScatterAddInto { .. }
                        | DiffOp::OuterEffect { .. }
                        | DiffOp::Scan(_)
                )
            {
                live[id] = true;
            }
        }
        for id in (0..g.nodes().len()).rev() {
            if live[id] {
                for i in &g.nodes()[id].inputs {
                    live[i.0] = true;
                }
            }
        }
        let mut vals: Vec<Option<String>> = vec![None; g.nodes().len()];
        for id in 0..g.nodes().len() {
            if live[id] {
                vals[id] = Some(self.emit_node(g, id, &vals, args)?);
            }
        }
        g.outputs()
            .iter()
            .map(|o| vals[o.0].clone().ok_or_else(|| StableHloError::Unsupported("internal: output not emitted".into())))
            .collect()
    }

    fn emit_node(&mut self, g: &DiffGraph, id: usize, vals: &[Option<String>], args: &[String]) -> HResult<String> {
        let n = &g.nodes()[id];
        let ins: Vec<String> = n.inputs.iter().map(|i| vals[i.0].clone().unwrap_or_default()).collect();
        let ish: Vec<Vec<usize>> = n.inputs.iter().map(|i| g.shape(*i).to_vec()).collect();
        let idt: Vec<DType> = n.inputs.iter().map(|i| g.dtype(*i)).collect();
        let (dt, shape) = (n.dtype, n.shape.clone());
        let t = tensor_type(dt, &shape);
        // rc2 (Astra H5 / Neon M3): Ker's integer arithmetic traps on
        // overflow (and on division by zero); StableHLO's wraps (or is
        // undefined), so an exported kernel would silently disagree.
        // Integer indices, gathers, comparisons, selects and shape ops are
        // exact and stay.
        if is_int_arith(dt, &n.op) {
            return unsupported(format!(
                "integer `{}` ({}) traps on overflow in Ker but wraps in StableHLO; compute in a float dtype inside a `@kernel` (cast with `tensor::cast_f64` / `cast_f32`)",
                n.op.name(),
                dt
            ));
        }
        Ok(match &n.op {
            DiffOp::Input { index, .. } => args[*index].clone(),
            DiffOp::Const(c) => self.op(format!("stablehlo.constant dense<{}> : {}", dense(c), t)),
            DiffOp::Unary(u) => {
                let name = match u {
                    UnaryOp::Neg => "negate",
                    UnaryOp::Abs => "abs",
                    UnaryOp::Exp => "exponential",
                    UnaryOp::Log => "log",
                    UnaryOp::Sqrt => "sqrt",
                    UnaryOp::Tanh => "tanh",
                    UnaryOp::Sin => "sine",
                    UnaryOp::Cos => "cosine",
                    UnaryOp::Relu => {
                        let z = self.splat(dt, &shape, 0.0);
                        return Ok(self.bin("maximum", &ins[0], &z, &t));
                    }
                };
                self.un(name, &ins[0], &t)
            }
            DiffOp::Binary(b) => {
                let a = self.bcast(&ins[0], dt, &ish[0], &shape);
                let c = self.bcast(&ins[1], dt, &ish[1], &shape);
                let name = match b {
                    BinaryOp::Add => "add",
                    BinaryOp::Sub => "subtract",
                    BinaryOp::Mul => "multiply",
                    BinaryOp::Div => "divide",
                    BinaryOp::Pow => "power",
                };
                self.bin(name, &a, &c, &t)
            }
            DiffOp::Compare(dir) => {
                let a = self.bcast(&ins[0], idt[0], &ish[0], &shape);
                let b = self.bcast(&ins[1], idt[1], &ish[1], &shape);
                self.compare(*dir, &a, &b, idt[0], &shape)
            }
            DiffOp::Select => {
                let c = self.bcast(&ins[0], DType::Bool, &ish[0], &shape);
                let a = self.bcast(&ins[1], dt, &ish[1], &shape);
                let b = self.bcast(&ins[2], dt, &ish[2], &shape);
                self.op(format!("\"stablehlo.select\"({}, {}, {}) : ({}, {}, {}) -> {}", c, a, b, tensor_type(DType::Bool, &shape), t, t, t))
            }
            DiffOp::StopGradient => ins[0].clone(),
            DiffOp::OuterEffect { effect } => {
                return unsupported(format!("effect `{}` cannot run inside a pure `@kernel`", effect));
            }
            DiffOp::Cast(to) => {
                if *to == idt[0] {
                    ins[0].clone()
                } else {
                    self.op(format!("stablehlo.convert {} : ({}) -> {}", ins[0], tensor_type(idt[0], &shape), t))
                }
            }
            DiffOp::Reshape(_) => self.reshape(&ins[0], dt, &ish[0], &shape),
            DiffOp::Transpose(p) => self.op(format!(
                "\"stablehlo.transpose\"({}) {{permutation = {}}} : ({}) -> {}",
                ins[0],
                arr(p),
                tensor_type(dt, &ish[0]),
                t
            )),
            DiffOp::Window { starts, lens } => self.slice(&ins[0], dt, &ish[0], starts, lens),
            DiffOp::Pad { lo, hi } => {
                let z = self.splat(dt, &[], 0.0);
                let interior = vec![0usize; lo.len()];
                self.op(format!(
                    "\"stablehlo.pad\"({}, {}) {{edge_padding_high = {}, edge_padding_low = {}, interior_padding = {}}} : ({}, {}) -> {}",
                    ins[0],
                    z,
                    arr(hi),
                    arr(lo),
                    arr(&interior),
                    tensor_type(dt, &ish[0]),
                    tensor_type(dt, &[]),
                    t
                ))
            }
            DiffOp::BroadcastTo(_) => self.bcast(&ins[0], dt, &ish[0], &shape),
            DiffOp::UnbroadcastTo(target) => {
                let from = &ish[0];
                let off = from.len() - target.len();
                let axes: Vec<usize> = (0..from.len()).filter(|&a| a < off || (target[a - off] == 1 && from[a] != 1)).collect();
                let z = self.sum_init(dt, from, &axes);
                let r = self.reduce(&ins[0], dt, from, &axes, "add", &z);
                let mid: Vec<usize> = from.iter().enumerate().filter(|(i, _)| !axes.contains(i)).map(|(_, &d)| d).collect();
                self.reshape(&r, dt, &mid, target)
            }
            DiffOp::Concatenate { axis } => {
                let types: Vec<String> = ish.iter().map(|s| tensor_type(dt, s)).collect();
                self.op(format!(
                    "\"stablehlo.concatenate\"({}) {{dimension = {} : i64}} : ({}) -> {}",
                    ins.join(", "),
                    axis,
                    types.join(", "),
                    t
                ))
            }
            DiffOp::SumStrict { .. } => return Err(StableHloError::StrictSumInKernel { graph: g.name.clone(), node: id }),
            DiffOp::ReduceSum { axes } => {
                let z = self.sum_init(dt, &ish[0], axes);
                self.reduce(&ins[0], dt, &ish[0], axes, "add", &z)
            }
            DiffOp::RowMaxDetached => {
                let init = self.splat(dt, &[], f64::NEG_INFINITY);
                let m = self.reduce(&ins[0], dt, &shape, &[1], "maximum", &init);
                self.bcast_dims(&m, dt, &shape[..1], &[0], &shape)
            }
            DiffOp::Softmax { axis } => {
                let s = &ish[0];
                let keep: Vec<usize> = (0..s.len()).filter(|a| a != axis).collect();
                let red: Vec<usize> = keep.iter().map(|&a| s[a]).collect();
                let ninf = self.splat(dt, &[], f64::NEG_INFINITY);
                let m = self.reduce(&ins[0], dt, s, &[*axis], "maximum", &ninf);
                let mb = self.bcast_dims(&m, dt, &red, &keep, s);
                let xm = self.bin("subtract", &ins[0], &mb, &t);
                let e = self.un("exponential", &xm, &t);
                let z = self.splat(dt, &[], 0.0);
                let sm = self.reduce(&e, dt, s, &[*axis], "add", &z);
                let sb = self.bcast_dims(&sm, dt, &red, &keep, s);
                self.bin("divide", &e, &sb, &t)
            }
            DiffOp::LayerNorm { eps } => {
                let s = &ish[0];
                let last = s.len() - 1;
                let keep: Vec<usize> = (0..last).collect();
                let red: Vec<usize> = s[..last].to_vec();
                let tr = tensor_type(dt, &red);
                let z = self.sum_init(dt, s, &[last]);
                let s1 = self.reduce(&ins[0], dt, s, &[last], "add", &z);
                let dn = self.splat(dt, &red, s[last] as f64);
                let mu = self.bin("divide", &s1, &dn, &tr);
                let mub = self.bcast_dims(&mu, dt, &red, &keep, s);
                let xc = self.bin("subtract", &ins[0], &mub, &t);
                let sq = self.bin("multiply", &xc, &xc, &t);
                let s2 = self.reduce(&sq, dt, s, &[last], "add", &z);
                let var = self.bin("divide", &s2, &dn, &tr);
                let ep = self.splat(dt, &red, *eps);
                let ve = self.bin("add", &var, &ep, &tr);
                let den = self.un("sqrt", &ve, &tr);
                let denb = self.bcast_dims(&den, dt, &red, &keep, s);
                let xh = self.bin("divide", &xc, &denb, &t);
                let gb = self.bcast_dims(&ins[1], dt, &[s[last]], &[last], s);
                let bb = self.bcast_dims(&ins[2], dt, &[s[last]], &[last], s);
                let y1 = self.bin("multiply", &xh, &gb, &t);
                self.bin("add", &y1, &bb, &t)
            }
            DiffOp::DotGeneral(dims) => self.dot_general(&ins[0], &ins[1], dims, dt, &ish[0], &ish[1], &shape),
            DiffOp::Conv2d(cfg) => {
                let pad = [(cfg.padding[0].0 as i64, cfg.padding[0].1 as i64), (cfg.padding[1].0 as i64, cfg.padding[1].1 as i64)];
                let (tl, tr) = (tensor_type(dt, &ish[0]), tensor_type(dt, &ish[1]));
                self.conv(
                    &ins[0],
                    &ins[1],
                    "[b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1]",
                    [cfg.stride[0] as i64, cfg.stride[1] as i64],
                    pad,
                    [1, 1],
                    [1, 1],
                    &tl,
                    &tr,
                    &t,
                )
            }
            DiffOp::Conv2dBackInput { cfg, input_hw } => {
                let (gs, ws) = (&ish[0], &ish[1]);
                let mut pad = [(0i64, 0i64); 2];
                for a in 0..2 {
                    let (k, s, o, h) = (ws[2 + a] as i64, cfg.stride[a] as i64, gs[2 + a] as i64, input_hw[a] as i64);
                    if o == 0 {
                        return unsupported("conv2d_backward_input with an empty output".into());
                    }
                    let lo = k - 1 - cfg.padding[a].0 as i64;
                    pad[a] = (lo, h + k - 1 - lo - ((o - 1) * s + 1));
                }
                let tw = tensor_type(dt, ws);
                let wr = self.op(format!("\"stablehlo.reverse\"({}) {{dimensions = array<i64: 2, 3>}} : ({}) -> {}", ins[1], tw, tw));
                let tg = tensor_type(dt, gs);
                self.conv(
                    &ins[0],
                    &wr,
                    "[b, f, 0, 1]x[i, o, 0, 1]->[b, f, 0, 1]",
                    [1, 1],
                    pad,
                    [cfg.stride[0] as i64, cfg.stride[1] as i64],
                    [1, 1],
                    &tg,
                    &tw,
                    &t,
                )
            }
            DiffOp::Conv2dBackWeight { cfg, kernel_hw } => {
                let (xs, gs) = (&ish[0], &ish[1]);
                let mut pad = [(0i64, 0i64); 2];
                for a in 0..2 {
                    let (k, s, o, h) = (kernel_hw[a] as i64, cfg.stride[a] as i64, gs[2 + a] as i64, xs[2 + a] as i64);
                    if o == 0 {
                        return unsupported("conv2d_backward_weight with an empty output".into());
                    }
                    let lo = cfg.padding[a].0 as i64;
                    pad[a] = (lo, k + (o - 1) * s - h - lo);
                }
                let (tx, tg) = (tensor_type(dt, xs), tensor_type(dt, gs));
                self.conv(
                    &ins[0],
                    &ins[1],
                    "[f, b, 0, 1]x[i, o, 0, 1]->[f, b, 0, 1]",
                    [1, 1],
                    pad,
                    [1, 1],
                    [cfg.stride[0] as i64, cfg.stride[1] as i64],
                    &tx,
                    &tg,
                    &t,
                )
            }
            DiffOp::Gather { axis } => {
                let (xs, is) = (&ish[0], &ish[1]);
                self.guard(&ins[1], idt[1], is, xs[*axis])?;
                if xs[*axis] == 0 {
                    // Empty gathered axis: `guard` already fails whenever `is`
                    // has any index and succeeds vacuously when `is` is empty,
                    // while `stablehlo.gather` forbids `slice_sizes[axis] = 1`
                    // on a length-0 operand dimension.
                    return Ok(self.splat(dt, &shape, 0.0));
                }
                let (q, r) = (is.len(), xs.len());
                let offset: Vec<usize> = (0..*axis).chain(axis + q..q + r - 1).collect();
                let mut sizes = xs.clone();
                sizes[*axis] = 1;
                let off = if offset.is_empty() { String::new() } else { format!("offset_dims = {}, ", list(&offset)) };
                self.op(format!(
                    "\"stablehlo.gather\"({}, {}) {{dimension_numbers = #stablehlo.gather<{}collapsed_slice_dims = [{}], start_index_map = [{}], index_vector_dim = {}>, indices_are_sorted = false, slice_sizes = {}}} : ({}, {}) -> {}",
                    ins[0], ins[1], off, axis, axis, q, arr(&sizes), tensor_type(dt, xs), tensor_type(idt[1], is), t
                ))
            }
            DiffOp::ScatterAdd { axis, .. } | DiffOp::ScatterAddInto { axis } => {
                // `ScatterAdd` adds into zeros of its shape; `ScatterAddInto`
                // (rc2) into its first operand.
                let into = matches!(n.op, DiffOp::ScatterAddInto { .. });
                let k = into as usize;
                let base = shape.clone();
                let (is, us, ix, up, it) = (&ish[k], &ish[k + 1], &ins[k], &ins[k + 1], idt[k]);
                self.guard(ix, it, is, base[*axis])?;
                let (q, r) = (is.len(), base.len());
                let window: Vec<usize> = (0..*axis).chain(axis + q..q + r - 1).collect();
                let z = if into { ins[0].clone() } else { self.splat(dt, &base, 0.0) };
                let res = self.fresh();
                self.line(&format!("{} = \"stablehlo.scatter\"({}, {}, {}) ({{", res, z, ix, up));
                let s = tensor_type(dt, &[]);
                let (a, b) = (self.fresh(), self.fresh());
                self.line(&format!("^bb0({}: {}, {}: {}):", a, s, b, s));
                self.indent += 1;
                let c = self.bin("add", &a, &b, &s);
                self.line(&format!("stablehlo.return {} : {}", c, s));
                self.indent -= 1;
                let uw = if window.is_empty() { String::new() } else { format!("update_window_dims = {}, ", list(&window)) };
                self.line(&format!(
                    "}}) {{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<{}inserted_window_dims = [{}], scatter_dims_to_operand_dims = [{}], index_vector_dim = {}>, unique_indices = false}} : ({}, {}, {}) -> {}",
                    uw, axis, axis, q, t, tensor_type(it, is), tensor_type(dt, us), t
                ));
                res
            }
            DiffOp::FiniteEnum { .. } => {
                let k = ins.len() - 1;
                let mut acc: Option<String> = None;
                for i in 0..k {
                    let w1 = self.slice(&ins[0], dt, &[k], &[i], &[1]);
                    let w0 = self.reshape(&w1, dt, &[1], &[]);
                    let wb = self.bcast(&w0, dt, &[], &shape);
                    let term = self.bin("multiply", &wb, &ins[i + 1], &t);
                    acc = Some(match acc {
                        None => term,
                        Some(a) => self.bin("add", &a, &term, &t),
                    });
                }
                acc.unwrap_or_default()
            }
            DiffOp::Scan(spec) => self.emit_scan(spec, &ins, &ish, &idt, &shape, dt)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dot_general(&mut self, a: &str, b: &str, dims: &DotDims, dt: DType, sa: &[usize], sb: &[usize], out: &[usize]) -> String {
        let t = tensor_type(dt, out);
        if dims.lhs_batch.is_empty() && dims.lhs_contract.is_empty() {
            // A pure outer product: broadcast both sides and multiply.
            let ra = sa.len();
            let da: Vec<usize> = (0..ra).collect();
            let db: Vec<usize> = (ra..ra + sb.len()).collect();
            let ab = self.bcast_dims(a, dt, sa, &da, out);
            let bb = self.bcast_dims(b, dt, sb, &db, out);
            return self.bin("multiply", &ab, &bb, &t);
        }
        let mut fields = Vec::new();
        if !dims.lhs_batch.is_empty() {
            fields.push(format!("lhs_batching_dimensions = {}", list(&dims.lhs_batch)));
            fields.push(format!("rhs_batching_dimensions = {}", list(&dims.rhs_batch)));
        }
        if !dims.lhs_contract.is_empty() {
            fields.push(format!("lhs_contracting_dimensions = {}", list(&dims.lhs_contract)));
            fields.push(format!("rhs_contracting_dimensions = {}", list(&dims.rhs_contract)));
        }
        self.op(format!(
            "\"stablehlo.dot_general\"({}, {}) {{dot_dimension_numbers = #stablehlo.dot<{}>}} : ({}, {}) -> {}",
            a,
            b,
            fields.join(", "),
            tensor_type(dt, sa),
            tensor_type(dt, sb),
            t
        ))
    }

    /// A scan as `stablehlo.while` over `(t, carries, trajectory, xs, params)`.
    fn emit_scan(&mut self, spec: &ScanSpec, ins: &[String], ish: &[Vec<usize>], idt: &[DType], out: &[usize], dt: DType) -> HResult<String> {
        let (nc, nx, tl) = (spec.n_carry, spec.n_xs, spec.length);
        let comp = spec.component;
        let cshape = &ish[comp];
        let tt = tensor_type(dt, out);
        let i64t = tensor_type(DType::I64, &[]);
        let zero_traj = self.splat(dt, out, 0.0);
        let pos0 = self.splat(DType::I64, &[], if spec.reverse { tl as f64 } else { 0.0 });
        let zi = self.splat(DType::I64, &[], 0.0);
        let mut row = vec![1];
        row.extend_from_slice(cshape);
        let c_r = self.reshape(&ins[comp], dt, cshape, &row);
        let idx_tail: Vec<String> = std::iter::repeat(zi.clone()).take(cshape.len()).collect();
        let idx_types: Vec<String> = std::iter::repeat(i64t.clone()).take(cshape.len() + 1).collect();
        let mut ops0 = vec![zero_traj, c_r, pos0];
        ops0.extend(idx_tail.iter().cloned());
        let traj1 = self.op(format!(
            "\"stablehlo.dynamic_update_slice\"({}) : ({}, {}, {}) -> {}",
            ops0.join(", "),
            tt,
            tensor_type(dt, &row),
            idx_types.join(", "),
            tt
        ));
        let t0 = self.splat(DType::I64, &[], 0.0);
        // Loop state: [t, carries (nc), traj, xs (nx), params].
        let mut operands = vec![t0];
        let mut types = vec![i64t.clone()];
        for k in 0..nc {
            operands.push(ins[k].clone());
            types.push(tensor_type(idt[k], &ish[k]));
        }
        operands.push(traj1);
        types.push(tt.clone());
        for k in nc..ins.len() {
            operands.push(ins[k].clone());
            types.push(tensor_type(idt[k], &ish[k]));
        }
        let count = operands.len();
        let w = self.fresh();
        self.line(&format!("{}:{} = \"stablehlo.while\"({}) ({{", w, count, operands.join(", ")));
        // Condition region.
        let cargs: Vec<String> = (0..count).map(|_| self.fresh()).collect();
        let decl: Vec<String> = cargs.iter().zip(&types).map(|(a, ty)| format!("{}: {}", a, ty)).collect();
        self.line(&format!("^bb0({}):", decl.join(", ")));
        self.indent += 1;
        self.region_depth += 1;
        let tc = self.splat(DType::I64, &[], tl as f64);
        let c = self.compare_raw("LT", &cargs[0], &tc, DType::I64, &[]);
        self.line(&format!("stablehlo.return {} : {}", c, tensor_type(DType::Bool, &[])));
        self.indent -= 1;
        self.line("}, {");
        // Body region.
        let bargs: Vec<String> = (0..count).map(|_| self.fresh()).collect();
        let decl: Vec<String> = bargs.iter().zip(&types).map(|(a, ty)| format!("{}: {}", a, ty)).collect();
        self.line(&format!("^bb0({}):", decl.join(", ")));
        self.indent += 1;
        let one = self.splat(DType::I64, &[], 1.0);
        let idx = if spec.reverse {
            let tm1 = self.splat(DType::I64, &[], tl as f64 - 1.0);
            self.bin("subtract", &tm1, &bargs[0], &i64t)
        } else {
            bargs[0].clone()
        };
        let z2 = self.splat(DType::I64, &[], 0.0);
        let carries: Vec<String> = bargs[1..1 + nc].to_vec();
        let traj = bargs[1 + nc].clone();
        let xs: Vec<String> = bargs[2 + nc..2 + nc + nx].to_vec();
        let params: Vec<String> = bargs[2 + nc + nx..].to_vec();
        let mut body_args = carries.clone();
        for (k, x) in xs.iter().enumerate() {
            let xshape = &ish[nc + k];
            let mut sizes = xshape.clone();
            sizes[0] = 1;
            let mut ops = vec![x.clone(), idx.clone()];
            ops.extend(std::iter::repeat(z2.clone()).take(xshape.len() - 1));
            let itypes: Vec<String> = std::iter::repeat(i64t.clone()).take(xshape.len()).collect();
            let ds = self.op(format!(
                "\"stablehlo.dynamic_slice\"({}) {{slice_sizes = {}}} : ({}, {}) -> {}",
                ops.join(", "),
                arr(&sizes),
                tensor_type(idt[nc + k], xshape),
                itypes.join(", "),
                tensor_type(idt[nc + k], &sizes)
            ));
            body_args.push(self.reshape(&ds, idt[nc + k], &sizes, &xshape[1..]));
        }
        body_args.extend(params.iter().cloned());
        let newc = self.emit_graph(&spec.body, &body_args)?;
        let wpos = if spec.reverse { idx.clone() } else { self.bin("add", &idx, &one, &i64t) };
        let upd = self.reshape(&newc[comp], dt, cshape, &row);
        let mut uops = vec![traj, upd, wpos];
        uops.extend(std::iter::repeat(z2.clone()).take(cshape.len()));
        let traj2 = self.op(format!(
            "\"stablehlo.dynamic_update_slice\"({}) : ({}, {}, {}) -> {}",
            uops.join(", "),
            tt,
            tensor_type(dt, &row),
            idx_types.join(", "),
            tt
        ));
        let tn = self.bin("add", &bargs[0], &one, &i64t);
        let mut rets = vec![tn];
        rets.extend(newc);
        rets.push(traj2);
        rets.extend(xs);
        rets.extend(params);
        self.line(&format!("stablehlo.return {} : {}", rets.join(", "), types.join(", ")));
        self.indent -= 1;
        self.region_depth -= 1;
        self.line(&format!("}}) : ({}) -> ({})", types.join(", "), types.join(", ")));
        Ok(format!("{}#{}", w, 1 + nc))
    }
}

/// Lower a pure `@kernel` graph to a StableHLO MLIR module. Graphs with a
/// gather or scatter get one extra trailing `tensor<i1>` result: the
/// conjunction of every index-validity guard.
pub fn emit_stablehlo(g: &DiffGraph, module: &str, func: &str) -> HResult<String> {
    if !valid_symbol(module) || !valid_symbol(func) {
        return unsupported(format!("`{}` / `{}` are not valid MLIR symbol names", module, func));
    }
    if g.outputs().is_empty() {
        return unsupported(format!("`{}` has no outputs", g.name));
    }
    let mut e = Emitter { out: String::new(), next: 0, indent: 2, guards: Vec::new(), region_depth: 0 };
    let args: Vec<String> = (0..g.inputs().len()).map(|i| format!("%arg{}", i)).collect();
    let mut outs = e.emit_graph(g, &args)?;
    let mut rtypes: Vec<String> = g.outputs().iter().map(|o| tensor_type(g.dtype(*o), g.shape(*o))).collect();
    if let Some((first, rest)) = e.guards.clone().split_first() {
        let tb = tensor_type(DType::Bool, &[]);
        let mut acc = first.clone();
        for gd in rest {
            acc = e.bin("and", &acc, gd, &tb);
        }
        outs.push(acc);
        rtypes.push(tb);
    }
    let sig: Vec<String> = g.inputs().iter().zip(&args).map(|(i, a)| format!("{}: {}", a, tensor_type(g.dtype(*i), g.shape(*i)))).collect();
    let mut s = format!("module @{} {{\n  func.func @{}({}) -> ({}) {{\n", module, func, sig.join(", "), rtypes.join(", "));
    s.push_str(&e.out);
    s.push_str(&format!("    return {} : {}\n  }}\n}}\n", outs.join(", "), rtypes.join(", ")));
    Ok(s)
}

// ---------------------------------------------------------------------------
// Structural validator
// ---------------------------------------------------------------------------

/// A parsed ranked tensor type.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TType {
    pub dims: Vec<usize>,
    pub elem: String,
}

const ELEMS: [&str; 7] = ["f64", "f32", "bf16", "f16", "i64", "i32", "i1"];

impl TType {
    pub fn parse(s: &str) -> Option<TType> {
        let inner = s.trim().strip_prefix("tensor<")?.strip_suffix('>')?;
        let parts: Vec<&str> = inner.split('x').collect();
        let (elem, dims) = parts.split_last()?;
        if !ELEMS.contains(elem) {
            return None;
        }
        let dims = dims
            .iter()
            .map(|d| if !d.is_empty() && d.bytes().all(|c| c.is_ascii_digit()) { d.parse().ok() } else { None })
            .collect::<Option<Vec<usize>>>()?;
        Some(TType { dims, elem: elem.to_string() })
    }

    fn render(&self) -> String {
        let mut s = String::from("tensor<");
        for d in &self.dims {
            s.push_str(&format!("{}x", d));
        }
        s.push_str(&self.elem);
        s.push('>');
        s
    }

    fn numel(&self) -> Option<usize> {
        self.dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d))
    }

    fn is_scalar_of(&self, elem: &str) -> bool {
        self.dims.is_empty() && self.elem == elem
    }
}

/// What a successfully validated module contains.
#[derive(Clone, Debug, Default)]
pub struct ValidatedModule {
    pub module_name: String,
    pub func_name: String,
    pub arg_types: Vec<String>,
    pub result_types: Vec<String>,
    /// Op name (e.g. `stablehlo.dot_general`) -> occurrences.
    pub op_counts: BTreeMap<String, usize>,
    pub gathers: usize,
    /// Gathers whose indices feed a returned `i1` `0 <= idx < dim` guard.
    pub guarded_gathers: usize,
    pub scatters: usize,
    /// Scatters whose indices feed a returned `i1` `0 <= idx < dim` guard.
    pub guarded_scatters: usize,
    /// v1.1-rc2: every element type any value in the module has (`f64`,
    /// `i1`, ...): arguments, results, intermediates, constants and region
    /// values, so a device's dtype check sees an internal `f64` cast.
    pub elems: BTreeSet<String>,
}

/// A gather or scatter whose indices must be guarded.
#[derive(Clone, Debug)]
struct Indexed {
    line: usize,
    kind: &'static str,
    idx: String,
    bound: Option<usize>,
}

impl ValidatedModule {
    pub fn count(&self, op: &str) -> usize {
        self.op_counts.get(op).copied().unwrap_or(0)
    }

    /// Number of gathers plus scatters (each needs an index-validity guard).
    pub fn indexed_ops(&self) -> usize {
        self.gathers + self.scatters
    }
}

#[derive(Clone, Debug, Default)]
struct RegionInfo {
    args: Vec<TType>,
    returns: Option<Vec<TType>>,
    /// v1.1: the values the region's `stablehlo.return` names (so a guard
    /// `reduce` can be checked to combine with `and`).
    ret_names: Vec<String>,
}

#[derive(Clone, Debug)]
struct Pending {
    line: usize,
    base: String,
    count: usize,
    name: String,
    operands: Vec<String>,
    regions: Vec<RegionInfo>,
}

#[derive(Clone, Debug)]
enum Frame {
    Module,
    Func,
    Region(Pending),
}

#[derive(Clone, Debug)]
struct OpRec {
    name: String,
    operands: Vec<String>,
    attrs: Attrs,
    /// v1.1: for an op with a region (`reduce`), the op that computes the
    /// first region's returned value (`stablehlo.and` for a guard).
    body: Option<String>,
}

#[derive(Default)]
struct Validator {
    errors: Vec<String>,
    types: HashMap<String, TType>,
    multi: HashMap<String, usize>,
    defined: HashSet<String>,
    defs: HashMap<String, OpRec>,
    scopes: Vec<HashSet<String>>,
    frames: Vec<Frame>,
    module: ValidatedModule,
    func_results: Vec<TType>,
    returned: Vec<String>,
    indexed: Vec<Indexed>,
    modules_seen: usize,
    funcs_seen: usize,
}

/// Depth-aware scan: `(`, `[`, `{`, `<` open; `->` is not a bracket.
fn depth_positions(s: &str) -> Vec<(usize, char, i32)> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut depth = 0i32;
    let mut i = 0;
    while i < b.len() {
        let c = b[i] as char;
        if c == '-' && i + 1 < b.len() && b[i + 1] == b'>' {
            out.push((i, c, depth));
            out.push((i + 1, '>', depth));
            i += 2;
            continue;
        }
        match c {
            '(' | '[' | '{' | '<' => {
                out.push((i, c, depth));
                depth += 1;
            }
            ')' | ']' | '}' | '>' => {
                depth -= 1;
                out.push((i, c, depth));
            }
            _ => out.push((i, c, depth)),
        }
        i += 1;
    }
    out
}

fn split_top(s: &str, sep: char) -> Vec<String> {
    let mut parts = Vec::new();
    let mut start = 0;
    for (i, c, d) in depth_positions(s) {
        if c == sep && d == 0 {
            parts.push(s[start..i].trim().to_string());
            start = i + 1;
        }
    }
    let last = s[start..].trim();
    if !last.is_empty() || !parts.is_empty() {
        parts.push(last.to_string());
    }
    parts
}

fn rfind_top_colon(s: &str) -> Option<usize> {
    let pos = depth_positions(s);
    let b = s.as_bytes();
    pos.iter()
        .rev()
        .find(|&&(i, c, d)| c == ':' && d == 0 && i > 0 && b[i - 1] == b' ' && i + 1 < b.len() && b[i + 1] == b' ')
        .map(|&(i, _, _)| i - 1)
}

fn value_tokens(s: &str) -> Vec<String> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let st = i;
            i += 1;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'#') {
                i += 1;
            }
            if i > st + 1 {
                out.push(s[st..i].to_string());
            }
        } else {
            i += 1;
        }
    }
    out
}

fn parse_types(s: &str) -> Option<Vec<TType>> {
    split_top(s, ',').iter().map(|t| TType::parse(t)).collect()
}

/// `(T, T) -> T`, `(T) -> (T, T)` or a single `T` (operands default to it).
fn parse_sig(sig: &str) -> Option<(Option<Vec<TType>>, Vec<TType>)> {
    let sig = sig.trim();
    if sig.starts_with('(') {
        let pos = depth_positions(sig);
        let close = pos.iter().find(|&&(_, c, d)| c == ')' && d == 0)?.0;
        let ops = if close == 1 { Vec::new() } else { parse_types(&sig[1..close])? };
        let rest = sig[close + 1..].trim().strip_prefix("->")?.trim();
        let res = match rest.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
            Some(inner) => parse_types(inner)?,
            None => vec![TType::parse(rest)?],
        };
        Some((Some(ops), res))
    } else {
        Some((None, vec![TType::parse(sig)?]))
    }
}

/// A parsed attribute value. v1.1-rc2: op attributes are parsed into a
/// typed map rather than searched as text, so a decoy key, a duplicate key
/// or a value hidden inside another attribute cannot satisfy a check.
#[derive(Clone, Debug, PartialEq)]
enum AttrVal {
    /// `N` or `N : i64`.
    Int(i64),
    Bool(bool),
    /// `array<i64: ...>`.
    Arr(Vec<i64>),
    /// `[...]`.
    List(Vec<i64>),
    /// `[[lo, hi], ...]` (convolution padding).
    Pairs(Vec<(i64, i64)>),
    /// `#stablehlo<comparison_direction XX>`.
    Dir(&'static str),
    /// `dense<...>`: the literal's text.
    Dense(String),
    /// A nested attribute (`#stablehlo.gather<...>`, `#stablehlo.scatter<...>`,
    /// `#stablehlo.dot<...>`, or a convolution `window = {...}`) by kind.
    Dict(&'static str, Attrs),
    /// A convolution's `dim_numbers = [..]x[..]->[..]`.
    ConvDims(Box<[Vec<String>; 3]>),
}

/// An op's (or a nested attribute's) entries by key; every key is one the
/// op accepts, and none repeats.
#[derive(Clone, Debug, Default, PartialEq)]
struct Attrs(BTreeMap<String, AttrVal>);

impl Attrs {
    fn get(&self, k: &str) -> Option<&AttrVal> {
        self.0.get(k)
    }

    fn arr(&self, k: &str) -> Option<Vec<i64>> {
        match self.get(k) {
            Some(AttrVal::Arr(v)) => Some(v.clone()),
            _ => None,
        }
    }

    fn list(&self, k: &str) -> Option<Vec<i64>> {
        match self.get(k) {
            Some(AttrVal::List(v)) => Some(v.clone()),
            _ => None,
        }
    }

    /// An optional `[...]` entry: absent gives `default`, any other form is
    /// an error (never silently the default).
    fn list_or(&self, k: &str, default: Vec<i64>, what: &str) -> Result<Vec<i64>, String> {
        match self.get(k) {
            None => Ok(default),
            Some(AttrVal::List(v)) => Ok(v.clone()),
            Some(_) => Err(format!("{}: malformed {}", what, k)),
        }
    }

    fn int(&self, k: &str) -> Option<i64> {
        match self.get(k) {
            Some(AttrVal::Int(v)) => Some(*v),
            _ => None,
        }
    }

    /// An optional boolean entry (absent is `false`, as in MLIR).
    fn flag(&self, k: &str, what: &str) -> Result<bool, String> {
        match self.get(k) {
            None => Ok(false),
            Some(AttrVal::Bool(b)) => Ok(*b),
            Some(_) => Err(format!("{}: malformed {}", what, k)),
        }
    }

    fn dict(&self, k: &str, kind: &str) -> Option<&Attrs> {
        match self.get(k) {
            Some(AttrVal::Dict(d, a)) if *d == kind => Some(a),
            _ => None,
        }
    }

    fn dir(&self) -> Option<&'static str> {
        match self.get("comparison_direction") {
            Some(AttrVal::Dir(d)) => Some(d),
            _ => None,
        }
    }

    fn dense(&self) -> Option<&str> {
        match self.get("value") {
            Some(AttrVal::Dense(s)) => Some(s),
            _ => None,
        }
    }
}

const CMP_DIRS: [&str; 6] = ["EQ", "NE", "LT", "LE", "GT", "GE"];

/// The attribute keys each op accepts; any other key is rejected.
fn op_attr_keys(short: &str) -> &'static [&'static str] {
    match short {
        "constant" => &["value"],
        "compare" => &["comparison_direction"],
        "transpose" => &["permutation"],
        "broadcast_in_dim" => &["broadcast_dimensions"],
        "slice" => &["start_indices", "limit_indices", "strides"],
        "concatenate" => &["dimension"],
        "dot_general" => &["dot_dimension_numbers"],
        "convolution" => &["dim_numbers", "window", "batch_group_count", "feature_group_count"],
        "reverse" | "reduce" => &["dimensions"],
        "pad" => &["edge_padding_low", "edge_padding_high", "interior_padding"],
        "gather" => &["dimension_numbers", "indices_are_sorted", "slice_sizes"],
        "scatter" => &["indices_are_sorted", "scatter_dimension_numbers", "unique_indices"],
        "dynamic_slice" => &["slice_sizes"],
        _ => &[],
    }
}

/// The keys a nested attribute of each kind accepts.
fn nested_attr_keys(kind: &str) -> &'static [&'static str] {
    match kind {
        "gather" => &["offset_dims", "collapsed_slice_dims", "start_index_map", "index_vector_dim"],
        "scatter" => &["update_window_dims", "inserted_window_dims", "scatter_dims_to_operand_dims", "index_vector_dim"],
        "dot" => &["lhs_batching_dimensions", "rhs_batching_dimensions", "lhs_contracting_dimensions", "rhs_contracting_dimensions"],
        "window" => &["stride", "pad", "lhs_dilate", "rhs_dilate"],
        _ => &[],
    }
}

fn parse_int(s: &str) -> Option<i64> {
    let d = s.strip_prefix('-').unwrap_or(s);
    if d.is_empty() || !d.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

fn parse_ints(s: &str) -> Option<Vec<i64>> {
    let s = s.trim();
    if s.is_empty() {
        return Some(Vec::new());
    }
    s.split(',').map(|x| parse_int(x.trim())).collect()
}

/// `s` starts with an opening bracket: its contents and the text after the
/// matching close (of the same kind).
fn split_group(s: &str) -> Option<(&str, &str)> {
    let pos = depth_positions(s);
    let &(_, open, d) = pos.first()?;
    let want = match open {
        '(' => ')',
        '[' => ']',
        '{' => '}',
        '<' => '>',
        _ => return None,
    };
    let &(at, close, _) = pos.iter().skip(1).find(|&&(_, c, dd)| dd == d && matches!(c, ')' | ']' | '}' | '>'))?;
    (close == want).then(|| (&s[1..at], &s[at + 1..]))
}

/// `prefix` ends with an opening bracket whose match ends `s`: the text
/// between them.
fn enclosed<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let open = prefix.len().checked_sub(1)?;
    let rest = s.strip_prefix(&prefix[..open])?;
    if !rest.starts_with(&prefix[open..]) {
        return None;
    }
    let (inner, after) = split_group(rest)?;
    after.is_empty().then_some(inner)
}

fn is_attr_key(k: &str) -> bool {
    k.bytes().next().is_some_and(|c| c.is_ascii_lowercase()) && k.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
}

/// `k = v, k = v` -> a map, rejecting malformed entries, keys outside
/// `allowed` and repeated keys.
fn parse_entries(s: &str, allowed: &[&str], what: &str) -> Result<Attrs, String> {
    let mut m = BTreeMap::new();
    if s.trim().is_empty() {
        return Ok(Attrs(m));
    }
    for part in split_top(s, ',') {
        let (k, v) = part.split_once(" = ").ok_or_else(|| format!("{}: malformed attribute `{}`", what, part))?;
        let k = k.trim();
        if !is_attr_key(k) || !allowed.contains(&k) {
            return Err(format!("{}: unknown attribute `{}`", what, k));
        }
        let v = parse_attr_value(v.trim(), what, k)?;
        if m.insert(k.to_string(), v).is_some() {
            return Err(format!("{}: duplicate attribute `{}`", what, k));
        }
    }
    Ok(Attrs(m))
}

fn parse_attr_value(v: &str, what: &str, key: &str) -> Result<AttrVal, String> {
    let bad = || format!("{}: malformed value for attribute `{}`", what, key);
    if v == "true" || v == "false" {
        return Ok(AttrVal::Bool(v == "true"));
    }
    if let Some(n) = parse_int(v.strip_suffix(" : i64").unwrap_or(v)) {
        return Ok(AttrVal::Int(n));
    }
    if v == "array<i64>" {
        return Ok(AttrVal::Arr(Vec::new()));
    }
    if let Some(inner) = enclosed(v, "array<") {
        return inner.strip_prefix("i64:").and_then(parse_ints).map(AttrVal::Arr).ok_or_else(bad);
    }
    if let Some(inner) = enclosed(v, "#stablehlo<") {
        let d = inner.strip_prefix("comparison_direction ").ok_or_else(bad)?;
        return CMP_DIRS.iter().find(|x| **x == d).map(|x| AttrVal::Dir(x)).ok_or_else(bad);
    }
    if let Some(lit) = enclosed(v, "dense<") {
        let ok = !lit.trim().is_empty() && lit.bytes().all(|c| c.is_ascii_alphanumeric() || b"[], .+-".contains(&c));
        return if ok { Ok(AttrVal::Dense(lit.trim().to_string())) } else { Err(bad()) };
    }
    for kind in ["gather", "scatter", "dot"] {
        if let Some(inner) = enclosed(v, &format!("#stablehlo.{}<", kind)) {
            return Ok(AttrVal::Dict(kind, parse_entries(inner, nested_attr_keys(kind), &format!("{} {}", what, key))?));
        }
    }
    if let Some(inner) = enclosed(v, "{") {
        return Ok(AttrVal::Dict("window", parse_entries(inner, nested_attr_keys("window"), &format!("{} {}", what, key))?));
    }
    if let Some((lr, o)) = v.split_once("->") {
        let group = |g: &str| -> Option<Vec<String>> {
            let toks: Vec<String> = enclosed(g.trim(), "[")?.split(',').map(|t| t.trim().to_string()).collect();
            toks.iter().all(|t| matches!(t.as_str(), "b" | "f" | "i" | "o") || parse_int(t).is_some_and(|n| n >= 0)).then_some(toks)
        };
        let (l, r) = lr.split_once('x').ok_or_else(bad)?;
        return match [group(l), group(r), group(o)] {
            [Some(l), Some(r), Some(o)] => Ok(AttrVal::ConvDims(Box::new([l, r, o]))),
            _ => Err(bad()),
        };
    }
    if let Some(inner) = enclosed(v, "[") {
        if inner.trim_start().starts_with('[') {
            let pairs: Option<Vec<(i64, i64)>> = split_top(inner, ',')
                .iter()
                .map(|p| match parse_ints(enclosed(p, "[")?)?[..] {
                    [a, b] => Some((a, b)),
                    _ => None,
                })
                .collect();
            return pairs.map(AttrVal::Pairs).ok_or_else(bad);
        }
        return parse_ints(inner).map(AttrVal::List).ok_or_else(bad);
    }
    Err(bad())
}

/// `{k = v, ...}` (or nothing) after an op's operands.
fn attr_dict(short: &str, s: &str) -> Result<Attrs, String> {
    let s = s.trim();
    if s.is_empty() {
        return Ok(Attrs::default());
    }
    let inner = enclosed(s, "{").ok_or_else(|| format!("{}: unexpected text `{}` where an attribute dictionary belongs", short, s))?;
    parse_entries(inner, op_attr_keys(short), short)
}

/// `%a, %b` -> the values (each element exactly one value).
fn value_list(s: &str) -> Option<Vec<String>> {
    if s.trim().is_empty() {
        return Some(Vec::new());
    }
    split_top(s, ',').into_iter().map(|p| (value_tokens(&p) == [p.clone()]).then_some(p)).collect()
}

/// An op's text before its type signature -> its operands and attributes:
/// generic form `"name"(%a, %b) {attrs}`, or the pretty forms the emitter
/// writes (`name %a, %b`, `stablehlo.constant dense<..>`,
/// `stablehlo.convolution(%a, %b) dim_numbers = .., window = {..} {..}`).
fn parse_op_head(name: &str, head: &str) -> Result<(Vec<String>, Attrs), String> {
    let short = name.strip_prefix("stablehlo.").unwrap_or(name);
    let bad = |what: &str| format!("{}: malformed {}", short, what);
    let operand_group = |s: &str| -> Result<(Vec<String>, String), String> {
        let (ops, after) = split_group(s).filter(|_| s.starts_with('(')).ok_or_else(|| bad("operand list"))?;
        Ok((value_list(ops).ok_or_else(|| bad("operand list"))?, after.to_string()))
    };
    let head = head.trim();
    if let Some(q) = head.strip_prefix('"') {
        let rest = q.strip_prefix(name).and_then(|r| r.strip_prefix('"')).ok_or_else(|| bad("op name"))?;
        let (ops, after) = operand_group(rest)?;
        return Ok((ops, attr_dict(short, &after)?));
    }
    let rest = head.strip_prefix(name).ok_or_else(|| bad("op name"))?;
    match short {
        "constant" => match parse_attr_value(rest.trim(), short, "value")? {
            v @ AttrVal::Dense(_) => Ok((Vec::new(), Attrs(BTreeMap::from([("value".to_string(), v)])))),
            _ => Err(bad("dense value")),
        },
        "convolution" => {
            let (ops, after) = operand_group(rest)?;
            let after = after.trim();
            // `dim_numbers = .., window = {..}` then an optional `{..}`.
            let last = depth_positions(after).into_iter().filter(|&(_, c, d)| c == '{' && d == 0).last().map(|p| p.0);
            let (main, tail) = match last {
                Some(p) if !after[..p].trim_end().ends_with('=') => (&after[..p], &after[p..]),
                _ => (after, ""),
            };
            let mut attrs = parse_entries(main, op_attr_keys(short), short)?;
            for (k, v) in attr_dict(short, tail)?.0 {
                if attrs.0.insert(k.clone(), v).is_some() {
                    return Err(format!("{}: duplicate attribute `{}`", short, k));
                }
            }
            Ok((ops, attrs))
        }
        _ if rest.is_empty() || rest.starts_with(' ') => Ok((value_list(rest).ok_or_else(|| bad("operand list"))?, Attrs::default())),
        _ => Err(bad("op")),
    }
}

fn as_usizes(v: &[i64]) -> Option<Vec<usize>> {
    v.iter().map(|&x| usize::try_from(x).ok()).collect()
}

fn is_perm(v: &[usize], n: usize) -> bool {
    let mut seen = vec![false; n];
    v.len() == n && v.iter().all(|&p| p < n && !std::mem::replace(&mut seen[p], true))
}

fn is_int_elem(e: &str) -> bool {
    e == "i64" || e == "i32"
}

fn check_conv(o: &[TType], r: &TType, attrs: &Attrs) -> Result<(), String> {
    let [ls, rs, os] = match attrs.get("dim_numbers") {
        Some(AttrVal::ConvDims(d)) => (**d).clone(),
        _ => return Err("convolution: malformed dim_numbers".into()),
    };
    let (lhs, rhs) = (&o[0], &o[1]);
    let n = lhs.dims.len();
    if rhs.dims.len() != n || r.dims.len() != n || ls.len() != n || rs.len() != n || os.len() != n {
        return Err("convolution: rank mismatch".into());
    }
    let sp = n - 2;
    let pos = |spec: &[String], tok: &str| spec.iter().position(|t| t == tok);
    let (lb, lf) = (pos(&ls, "b").ok_or("lhs has no b")?, pos(&ls, "f").ok_or("lhs has no f")?);
    let (ri, ro) = (pos(&rs, "i").ok_or("rhs has no i")?, pos(&rs, "o").ok_or("rhs has no o")?);
    let (ob, of) = (pos(&os, "b").ok_or("out has no b")?, pos(&os, "f").ok_or("out has no f")?);
    let one = vec![1i64; sp];
    let empty = Attrs::default();
    let w = match attrs.get("window") {
        None => &empty,
        Some(_) => attrs.dict("window", "window").ok_or("convolution: malformed window")?,
    };
    let stride = w.list_or("stride", one.clone(), "convolution")?;
    let pad = match w.get("pad") {
        None => vec![(0, 0); sp],
        Some(AttrVal::Pairs(p)) => p.clone(),
        Some(_) => return Err("convolution: malformed pad".into()),
    };
    let ld = w.list_or("lhs_dilate", one.clone(), "convolution")?;
    let rd = w.list_or("rhs_dilate", one.clone(), "convolution")?;
    if stride.len() != sp || pad.len() != sp || ld.len() != sp || rd.len() != sp || stride.iter().chain(&ld).chain(&rd).any(|&x| x < 1) {
        return Err("convolution: malformed window".into());
    }
    if attrs.int("feature_group_count") != Some(1) || attrs.int("batch_group_count") != Some(1) {
        return Err("convolution: group counts must be 1".into());
    }
    if lhs.elem != rhs.elem || lhs.elem != r.elem {
        return Err("convolution: element types differ".into());
    }
    if lhs.dims[lf] != rhs.dims[ri] {
        return Err(format!("convolution: lhs features {} != rhs input features {}", lhs.dims[lf], rhs.dims[ri]));
    }
    let mut want = vec![0usize; n];
    want[ob] = lhs.dims[lb];
    want[of] = rhs.dims[ro];
    for s in 0..sp {
        let tok = s.to_string();
        let (li, rk, oi) = (pos(&ls, &tok).ok_or("lhs spatial")?, pos(&rs, &tok).ok_or("rhs spatial")?, pos(&os, &tok).ok_or("out spatial")?);
        let l = lhs.dims[li] as i64;
        let k = rhs.dims[rk] as i64;
        let dl = if l == 0 { 0 } else { (l - 1) * ld[s] + 1 };
        let padded = dl + pad[s].0 + pad[s].1;
        let dk = (k - 1) * rd[s] + 1;
        if k == 0 || padded < dk {
            return Err(format!("convolution: window larger than padded input on spatial dim {}", s));
        }
        want[oi] = ((padded - dk) / stride[s] + 1) as usize;
    }
    if want != r.dims {
        return Err(format!("convolution: result {:?} but window arithmetic gives {:?}", r.dims, want));
    }
    Ok(())
}

fn check_gather(o: &[TType], r: &TType, attrs: &Attrs) -> Result<(), String> {
    let (x, idx) = (&o[0], &o[1]);
    if !is_int_elem(&idx.elem) || x.elem != r.elem {
        return Err("gather: indices must be integers and the result must keep the operand element type".into());
    }
    // A sortedness promise the guard cannot check would let a backend
    // assume it: refuse it.
    if attrs.flag("indices_are_sorted", "gather")? {
        return Err("gather: indices_are_sorted = true is not supported".into());
    }
    let dn = attrs.dict("dimension_numbers", "gather").ok_or("gather: missing dimension_numbers")?;
    let offset = dn.list_or("offset_dims", Vec::new(), "gather")?;
    let collapsed = as_usizes(&dn.list_or("collapsed_slice_dims", Vec::new(), "gather")?).ok_or("gather: bad collapsed_slice_dims")?;
    let sim = dn.list("start_index_map").ok_or("gather: missing start_index_map")?;
    let ivd = usize::try_from(dn.int("index_vector_dim").ok_or("gather: missing index_vector_dim")?).map_err(|_| "gather: bad index_vector_dim")?;
    let sizes = as_usizes(&attrs.arr("slice_sizes").ok_or("gather: missing slice_sizes")?).ok_or("gather: bad slice_sizes")?;
    if sizes.len() != x.dims.len() || sizes.iter().zip(&x.dims).any(|(s, d)| s > d) || collapsed.iter().any(|&c| c >= sizes.len() || sizes[c] > 1) {
        return Err("gather: slice_sizes inconsistent with the operand".into());
    }
    let ivsize = if ivd < idx.dims.len() { idx.dims[ivd] } else { 1 };
    if sim.len() != ivsize || ivd > idx.dims.len() {
        return Err("gather: start_index_map does not match the index vector".into());
    }
    let batch: Vec<usize> = idx.dims.iter().enumerate().filter(|(i, _)| *i != ivd).map(|(_, &d)| d).collect();
    let offs: Vec<usize> = (0..sizes.len()).filter(|d| !collapsed.contains(d)).map(|d| sizes[d]).collect();
    let rank = batch.len() + offs.len();
    let offset = as_usizes(&offset).ok_or("gather: bad offset_dims")?;
    if offset.len() != offs.len() || offset.windows(2).any(|w| w[0] >= w[1]) || offset.iter().any(|&d| d >= rank) {
        return Err("gather: offset_dims inconsistent".into());
    }
    let (mut bi, mut oi) = (0, 0);
    let mut want = Vec::with_capacity(rank);
    for p in 0..rank {
        if offset.contains(&p) {
            want.push(offs[oi]);
            oi += 1;
        } else {
            want.push(batch[bi]);
            bi += 1;
        }
    }
    if want != r.dims {
        return Err(format!("gather: result {:?} but dimension numbers give {:?}", r.dims, want));
    }
    Ok(())
}

fn check_scatter(o: &[TType], r: &TType, attrs: &Attrs, regions: &[RegionInfo]) -> Result<(), String> {
    if o.len() != 3 || *r != o[0] {
        return Err("scatter: result must equal the operand type".into());
    }
    let (x, idx, upd) = (&o[0], &o[1], &o[2]);
    if !is_int_elem(&idx.elem) || upd.elem != x.elem {
        return Err("scatter: integer indices and matching update element type required".into());
    }
    // `unique_indices = true` would let a backend drop the accumulation a
    // scatter-add needs; sortedness is likewise unchecked.
    if attrs.flag("unique_indices", "scatter")? || attrs.flag("indices_are_sorted", "scatter")? {
        return Err("scatter: unique_indices / indices_are_sorted = true is not supported".into());
    }
    let dn = attrs.dict("scatter_dimension_numbers", "scatter").ok_or("scatter: missing scatter_dimension_numbers")?;
    let uwd = as_usizes(&dn.list_or("update_window_dims", Vec::new(), "scatter")?).ok_or("scatter: bad update_window_dims")?;
    let iwd = as_usizes(&dn.list_or("inserted_window_dims", Vec::new(), "scatter")?).ok_or("scatter: bad inserted_window_dims")?;
    let sdod = dn.list("scatter_dims_to_operand_dims").ok_or("scatter: missing scatter_dims_to_operand_dims")?;
    let ivd = usize::try_from(dn.int("index_vector_dim").ok_or("scatter: missing index_vector_dim")?).map_err(|_| "scatter: bad index_vector_dim")?;
    let ivsize = if ivd < idx.dims.len() { idx.dims[ivd] } else { 1 };
    let batch: Vec<usize> = idx.dims.iter().enumerate().filter(|(i, _)| *i != ivd).map(|(_, &d)| d).collect();
    if sdod.len() != ivsize || uwd.len() + iwd.len() != x.dims.len() || upd.dims.len() != batch.len() + uwd.len() {
        return Err("scatter: dimension numbers inconsistent with operand/updates ranks".into());
    }
    let window_dims: Vec<usize> = (0..x.dims.len()).filter(|d| !iwd.contains(d)).collect();
    for (k, &u) in uwd.iter().enumerate() {
        if u >= upd.dims.len() || upd.dims[u] > x.dims[window_dims[k]] {
            return Err("scatter: update window exceeds the operand".into());
        }
    }
    let scatter_dims: Vec<usize> = (0..upd.dims.len()).filter(|d| !uwd.contains(d)).map(|d| upd.dims[d]).collect();
    if scatter_dims != batch {
        return Err(format!("scatter: update scatter dims {:?} != index batch dims {:?}", scatter_dims, batch));
    }
    check_binary_region(regions, &x.elem, "scatter")
}

fn check_binary_region(regions: &[RegionInfo], elem: &str, what: &str) -> Result<(), String> {
    let [reg] = regions else { return Err(format!("{}: needs exactly one region", what)) };
    let ok_args = reg.args.len() == 2 && reg.args.iter().all(|a| a.is_scalar_of(elem));
    let ok_ret = matches!(&reg.returns, Some(v) if v.len() == 1 && v[0].is_scalar_of(elem));
    if !ok_args || !ok_ret {
        return Err(format!("{}: region must map two tensor<{}> scalars to one", what, elem));
    }
    Ok(())
}

fn check_op(name: &str, o: &[TType], res: &[TType], attrs: &Attrs, regions: &[RegionInfo]) -> Result<(), String> {
    let short = name.strip_prefix("stablehlo.").ok_or_else(|| format!("unknown op `{}`", name))?;
    let r = || res.first().ok_or_else(|| format!("{}: missing result type", name));
    let need = |k: usize| if o.len() == k { Ok(()) } else { Err(format!("{}: expected {} operands, got {}", name, k, o.len())) };
    match short {
        "constant" => {
            need(0)?;
            if res.len() != 1 || attrs.dense().is_none() {
                return Err("constant: needs one result and a dense value".into());
            }
        }
        "add" | "subtract" | "multiply" | "divide" | "maximum" | "minimum" | "power" | "and" | "or" => {
            need(2)?;
            let r = r()?;
            if o[0] != *r || o[1] != *r {
                return Err(format!("{}: operand types {} and {} must equal the result {}", short, o[0].render(), o[1].render(), r.render()));
            }
            if (short == "and" || short == "or") && r.elem.starts_with('f') {
                return Err(format!("{} needs integer or i1 operands", short));
            }
        }
        "negate" | "abs" | "exponential" | "log" | "sqrt" | "tanh" | "sine" | "cosine" | "not" => {
            need(1)?;
            if o[0] != *r()? {
                return Err(format!("{}: operand and result types differ", short));
            }
        }
        "convert" => {
            need(1)?;
            if o[0].dims != r()?.dims {
                return Err("convert: shapes differ".into());
            }
        }
        "compare" => {
            need(2)?;
            let r = r()?;
            if o[0] != o[1] || r.dims != o[0].dims || r.elem != "i1" {
                return Err("compare: operands must match and the result must be i1 of the same shape".into());
            }
            if attrs.dir().is_none() {
                return Err("compare: missing or invalid comparison_direction".into());
            }
        }
        "select" => {
            need(3)?;
            let r = r()?;
            if o[0].elem != "i1" || !(o[0].dims == r.dims || o[0].dims.is_empty()) || o[1] != *r || o[2] != *r {
                return Err("select: needs an i1 predicate and branches equal to the result".into());
            }
        }
        "reshape" => {
            need(1)?;
            let r = r()?;
            if o[0].numel() != r.numel() || o[0].elem != r.elem {
                return Err(format!("reshape: {} -> {} changes the element count", o[0].render(), r.render()));
            }
        }
        "transpose" => {
            need(1)?;
            let p = as_usizes(&attrs.arr("permutation").ok_or("transpose: missing permutation")?).ok_or("transpose: bad permutation")?;
            let r = r()?;
            if !is_perm(&p, o[0].dims.len()) || r.elem != o[0].elem || p.iter().map(|&i| o[0].dims[i]).collect::<Vec<_>>() != r.dims {
                return Err("transpose: result is not the permuted operand".into());
            }
        }
        "broadcast_in_dim" => {
            need(1)?;
            let d = as_usizes(&attrs.arr("broadcast_dimensions").ok_or("broadcast_in_dim: missing broadcast_dimensions")?)
                .ok_or("broadcast_in_dim: bad dims")?;
            let r = r()?;
            let mut seen = HashSet::new();
            let ok = d.len() == o[0].dims.len()
                && r.elem == o[0].elem
                && d.iter().all(|&x| x < r.dims.len() && seen.insert(x))
                && d.iter().enumerate().all(|(i, &x)| o[0].dims[i] == 1 || o[0].dims[i] == r.dims[x]);
            if !ok {
                return Err(format!("broadcast_in_dim: {} does not broadcast to {} along {:?}", o[0].render(), r.render(), d));
            }
        }
        "slice" => {
            need(1)?;
            let st = attrs.arr("start_indices").ok_or("slice: missing start_indices")?;
            let li = attrs.arr("limit_indices").ok_or("slice: missing limit_indices")?;
            let sd = attrs.arr("strides").ok_or("slice: missing strides")?;
            let x = &o[0];
            let n = x.dims.len();
            if st.len() != n || li.len() != n || sd.len() != n {
                return Err("slice: index lists must match the rank".into());
            }
            let mut want = Vec::with_capacity(n);
            for d in 0..n {
                if st[d] < 0 || st[d] > li[d] || li[d] > x.dims[d] as i64 || sd[d] < 1 {
                    return Err(format!("slice: [{}:{}:{}] out of bounds for dim {} of size {}", st[d], li[d], sd[d], d, x.dims[d]));
                }
                want.push(((li[d] - st[d] + sd[d] - 1) / sd[d]) as usize);
            }
            let r = r()?;
            if want != r.dims || r.elem != x.elem {
                return Err(format!("slice: result {:?} but indices give {:?}", r.dims, want));
            }
        }
        "concatenate" => {
            let d = usize::try_from(attrs.int("dimension").ok_or("concatenate: missing dimension")?).map_err(|_| "concatenate: bad dimension")?;
            let r = r()?;
            let first = o.first().ok_or("concatenate: no operands")?;
            if d >= first.dims.len() || o.iter().any(|t| t.elem != r.elem || t.dims.len() != first.dims.len() || (0..t.dims.len()).any(|a| a != d && t.dims[a] != first.dims[a])) {
                return Err("concatenate: operands disagree off the concatenation dimension".into());
            }
            let mut want = first.dims.clone();
            want[d] = o.iter().map(|t| t.dims[d]).sum();
            if want != r.dims {
                return Err(format!("concatenate: result {:?} but operands give {:?}", r.dims, want));
            }
        }
        "dot_general" => {
            need(2)?;
            let dn = attrs.dict("dot_dimension_numbers", "dot").ok_or("dot_general: missing dot_dimension_numbers")?;
            let get = |k: &str| dn.list_or(k, Vec::new(), "dot_general").ok().and_then(|v| as_usizes(&v));
            let dims = DotDims {
                lhs_batch: get("lhs_batching_dimensions").ok_or("dot_general: bad dims")?,
                rhs_batch: get("rhs_batching_dimensions").ok_or("dot_general: bad dims")?,
                lhs_contract: get("lhs_contracting_dimensions").ok_or("dot_general: bad dims")?,
                rhs_contract: get("rhs_contracting_dimensions").ok_or("dot_general: bad dims")?,
            };
            let want = dot_general_shape(&o[0].dims, &o[1].dims, &dims).map_err(|e| format!("dot_general: {}", e))?;
            let r = r()?;
            if want != r.dims || o[0].elem != r.elem || o[1].elem != r.elem {
                return Err(format!("dot_general: result {} but dimension numbers give {:?}", r.render(), want));
            }
        }
        "convolution" => {
            need(2)?;
            check_conv(o, r()?, attrs)?;
        }
        "reverse" => {
            need(1)?;
            let d = attrs.arr("dimensions").ok_or("reverse: missing dimensions")?;
            if o[0] != *r()? || d.iter().any(|&x| x < 0 || x as usize >= o[0].dims.len()) {
                return Err("reverse: bad dimensions or type change".into());
            }
        }
        "pad" => {
            need(2)?;
            let lo = attrs.arr("edge_padding_low").ok_or("pad: missing edge_padding_low")?;
            let hi = attrs.arr("edge_padding_high").ok_or("pad: missing edge_padding_high")?;
            let it = attrs.arr("interior_padding").ok_or("pad: missing interior_padding")?;
            let x = &o[0];
            if !o[1].is_scalar_of(&x.elem) || lo.len() != x.dims.len() || hi.len() != x.dims.len() || it.len() != x.dims.len() {
                return Err("pad: malformed padding".into());
            }
            let want: Vec<i64> = (0..x.dims.len())
                .map(|d| {
                    let n = x.dims[d] as i64;
                    lo[d] + hi[d] + n + if n > 0 { (n - 1) * it[d] } else { 0 }
                })
                .collect();
            let r = r()?;
            if want.iter().any(|&w| w < 0) || want.iter().map(|&w| w as usize).collect::<Vec<_>>() != r.dims || r.elem != x.elem {
                return Err(format!("pad: result {:?} but padding gives {:?}", r.dims, want));
            }
        }
        "reduce" => {
            need(2)?;
            let d = as_usizes(&attrs.arr("dimensions").ok_or("reduce: missing dimensions")?).ok_or("reduce: bad dimensions")?;
            let (x, init) = (&o[0], &o[1]);
            if !init.is_scalar_of(&x.elem) || d.iter().any(|&a| a >= x.dims.len()) {
                return Err("reduce: init must be a scalar of the operand element type".into());
            }
            let want: Vec<usize> = x.dims.iter().enumerate().filter(|(i, _)| !d.contains(i)).map(|(_, &s)| s).collect();
            let r = r()?;
            if want != r.dims || r.elem != x.elem {
                return Err(format!("reduce: result {:?} but dimensions give {:?}", r.dims, want));
            }
            check_binary_region(regions, &x.elem, "reduce")?;
        }
        "gather" => {
            need(2)?;
            check_gather(o, r()?, attrs)?;
        }
        "scatter" => check_scatter(o, r()?, attrs, regions)?,
        "dynamic_slice" => {
            let x = o.first().ok_or("dynamic_slice: no operand")?;
            let sizes = as_usizes(&attrs.arr("slice_sizes").ok_or("dynamic_slice: missing slice_sizes")?).ok_or("dynamic_slice: bad sizes")?;
            let r = r()?;
            if o.len() != 1 + x.dims.len()
                || o[1..].iter().any(|t| !t.dims.is_empty() || !is_int_elem(&t.elem))
                || sizes.len() != x.dims.len()
                || sizes.iter().zip(&x.dims).any(|(s, d)| s > d)
                || r.dims != sizes
                || r.elem != x.elem
            {
                return Err("dynamic_slice: operands, slice_sizes and result disagree".into());
            }
        }
        "dynamic_update_slice" => {
            let x = o.first().ok_or("dynamic_update_slice: no operand")?;
            let r = r()?;
            let ok = o.len() == 2 + x.dims.len()
                && *r == *x
                && o[1].elem == x.elem
                && o[1].dims.len() == x.dims.len()
                && o[1].dims.iter().zip(&x.dims).all(|(u, d)| u <= d)
                && o[2..].iter().all(|t| t.dims.is_empty() && is_int_elem(&t.elem));
            if !ok {
                return Err("dynamic_update_slice: operands and result disagree".into());
            }
        }
        "while" => {
            if res != o {
                return Err("while: result types must equal the loop-carried operand types".into());
            }
            let [cond, body] = regions else { return Err("while: needs a cond and a body region".into()) };
            let i1 = vec![TType { dims: vec![], elem: "i1".into() }];
            if cond.args != o || cond.returns.as_ref() != Some(&i1) {
                return Err("while: cond region must take the loop state and return tensor<i1>".into());
            }
            if body.args != o || body.returns.as_deref() != Some(o) {
                return Err("while: body region must map the loop state to itself".into());
            }
        }
        _ => return Err(format!("unknown or unsupported op `{}`", name)),
    }
    Ok(())
}

impl Validator {
    fn err(&mut self, line: usize, msg: impl Into<String>) {
        self.errors.push(format!("line {}: {}", line, msg.into()));
    }

    fn visible(&self, base: &str) -> bool {
        self.scopes.iter().any(|s| s.contains(base))
    }

    fn use_value(&mut self, line: usize, tok: &str) -> Option<TType> {
        let (base, idx) = match tok.split_once('#') {
            Some((b, i)) => (b, i.parse::<usize>().ok()),
            None => (tok, None),
        };
        if !self.visible(base) {
            self.err(line, format!("use of undefined value {}", tok));
            return None;
        }
        match (idx, self.multi.get(base).copied()) {
            (Some(i), Some(n)) if i < n => self.types.get(tok).cloned(),
            (None, None) => self.types.get(tok).cloned(),
            (None, Some(_)) => {
                self.err(line, format!("{} has several results; use {}#k", tok, tok));
                None
            }
            _ => {
                self.err(line, format!("invalid result index in {}", tok));
                None
            }
        }
    }

    fn define(&mut self, line: usize, name: &str, ty: TType) {
        self.module.elems.insert(ty.elem.clone());
        if !self.defined.insert(name.to_string()) {
            self.err(line, format!("redefinition of {}", name));
            return;
        }
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.to_string());
        }
        self.types.insert(name.to_string(), ty);
    }

    fn run(&mut self, text: &str) {
        self.check_balance(text);
        self.check_tensor_types(text);
        for (k, raw) in text.lines().enumerate() {
            let line = k + 1;
            let s = raw.trim();
            if s.is_empty() || s.starts_with("//") {
                continue;
            }
            self.statement(line, s);
        }
        if !self.frames.is_empty() {
            self.err(text.lines().count(), "unterminated module, function or region");
        }
        if self.modules_seen != 1 || self.funcs_seen != 1 {
            self.errors.push(format!("expected exactly one module and one func.func, found {} and {}", self.modules_seen, self.funcs_seen));
        }
        self.check_guards();
    }

    fn check_balance(&mut self, text: &str) {
        let mut stack: Vec<(char, usize)> = Vec::new();
        for (ln, l) in text.lines().enumerate() {
            let b = l.as_bytes();
            let mut i = 0;
            while i < b.len() {
                let c = b[i] as char;
                if c == '-' && i + 1 < b.len() && b[i + 1] == b'>' {
                    i += 2;
                    continue;
                }
                match c {
                    '(' | '[' | '{' | '<' => stack.push((c, ln + 1)),
                    ')' | ']' | '}' | '>' => {
                        let want = match c {
                            ')' => '(',
                            ']' => '[',
                            '}' => '{',
                            _ => '<',
                        };
                        match stack.pop() {
                            Some((o, _)) if o == want => {}
                            _ => {
                                self.err(ln + 1, format!("unbalanced `{}`", c));
                                return;
                            }
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
        }
        if let Some((c, ln)) = stack.pop() {
            self.err(ln, format!("unclosed `{}`", c));
        }
    }

    fn check_tensor_types(&mut self, text: &str) {
        for (ln, l) in text.lines().enumerate() {
            let mut rest = l;
            while let Some(p) = rest.find("tensor<") {
                let tail = &rest[p..];
                match tail.find('>') {
                    Some(e) if TType::parse(&tail[..=e]).is_some() => rest = &tail[e + 1..],
                    _ => {
                        let shown: String = tail.chars().take(32).collect();
                        self.err(ln + 1, format!("invalid tensor type `{}`", shown));
                        break;
                    }
                }
            }
        }
    }

    fn statement(&mut self, line: usize, s: &str) {
        if let Some(rest) = s.strip_prefix("module") {
            if !self.frames.is_empty() || !rest.trim_end().ends_with('{') {
                self.err(line, "module must be the outermost op and open a region");
            }
            let name = rest.trim().trim_end_matches('{').trim();
            self.module.module_name = name.trim_start_matches('@').to_string();
            self.modules_seen += 1;
            self.frames.push(Frame::Module);
            return;
        }
        if let Some(rest) = s.strip_prefix("func.func ") {
            self.func(line, rest);
            return;
        }
        if s == "}" {
            match self.frames.pop() {
                Some(Frame::Func) => {
                    self.scopes.pop();
                }
                Some(Frame::Module) => {}
                _ => self.err(line, "`}` does not close a module or function"),
            }
            return;
        }
        if let Some(rest) = s.strip_prefix("return").or_else(|| s.strip_prefix("func.return")) {
            if !matches!(self.frames.last(), Some(Frame::Func)) {
                self.err(line, "return outside a function body");
                return;
            }
            self.func_return(line, rest.trim());
            return;
        }
        if let Some(rest) = s.strip_prefix("stablehlo.return") {
            self.region_return(line, rest.trim());
            return;
        }
        if s.starts_with("^bb") {
            self.block_args(line, s);
            return;
        }
        if s == "}, {" {
            let ok = matches!(self.frames.last(), Some(Frame::Region(_)));
            if !ok {
                self.err(line, "region separator outside a region op");
                return;
            }
            self.scopes.pop();
            self.scopes.push(HashSet::new());
            if let Some(Frame::Region(p)) = self.frames.last_mut() {
                p.regions.push(RegionInfo::default());
            }
            return;
        }
        if let Some(rest) = s.strip_prefix("})") {
            match self.frames.pop() {
                Some(Frame::Region(p)) => {
                    self.scopes.pop();
                    let (attrs, sig) = match rfind_top_colon(rest) {
                        Some(c) => (attr_dict(p.name.strip_prefix("stablehlo.").unwrap_or(&p.name), &rest[..c]), rest[c + 3..].to_string()),
                        None => {
                            self.err(line, "region op without a type signature");
                            return;
                        }
                    };
                    let attrs = match attrs {
                        Ok(a) => a,
                        Err(e) => {
                            self.err(line, e);
                            return;
                        }
                    };
                    self.finish_op(p.line, &p.base, p.count, &p.name, &p.operands, &attrs, &sig, &p.regions);
                }
                _ => self.err(line, "`})` does not close a region op"),
            }
            return;
        }
        if s.starts_with('%') {
            self.op_line(line, s);
            return;
        }
        self.err(line, format!("unrecognized statement `{}`", s));
    }

    fn func(&mut self, line: usize, rest: &str) {
        if !matches!(self.frames.last(), Some(Frame::Module)) {
            self.err(line, "func.func must be directly inside the module");
        }
        self.funcs_seen += 1;
        let Some(name_end) = rest.find('(') else {
            self.err(line, "malformed func.func");
            return;
        };
        self.module.func_name = rest[..name_end].trim().trim_start_matches('@').to_string();
        let sig = &rest[name_end..];
        let pos = depth_positions(sig);
        let Some(close) = pos.iter().find(|&&(_, c, d)| c == ')' && d == 0).map(|&(i, _, _)| i) else {
            self.err(line, "malformed func.func arguments");
            return;
        };
        self.frames.push(Frame::Func);
        self.scopes.push(HashSet::new());
        for a in split_top(&sig[1..close], ',') {
            let Some((n, t)) = a.split_once(':') else {
                self.err(line, format!("malformed argument `{}`", a));
                continue;
            };
            match TType::parse(t) {
                Some(tt) => {
                    self.module.arg_types.push(tt.render());
                    self.define(line, n.trim(), tt);
                }
                None => self.err(line, format!("invalid argument type `{}`", t.trim())),
            }
        }
        let tail = sig[close + 1..].trim().trim_end_matches('{').trim();
        let res = match tail.strip_prefix("->") {
            None => Some(Vec::new()),
            Some(r) => {
                let r = r.trim();
                match r.strip_prefix('(').and_then(|x| x.strip_suffix(')')) {
                    Some(inner) => parse_types(inner),
                    None => TType::parse(r).map(|t| vec![t]),
                }
            }
        };
        match res {
            Some(r) => {
                self.module.result_types = r.iter().map(|t| t.render()).collect();
                self.func_results = r;
            }
            None => self.err(line, "invalid function result types"),
        }
    }

    fn operands_and_types(&mut self, line: usize, s: &str) -> Option<(Vec<String>, Vec<TType>)> {
        let Some(c) = rfind_top_colon(s) else {
            self.err(line, "missing type list");
            return None;
        };
        let names = value_tokens(&s[..c]);
        let Some(types) = parse_types(&s[c + 3..]) else {
            self.err(line, "invalid type list");
            return None;
        };
        if names.len() != types.len() {
            self.err(line, format!("{} values but {} types", names.len(), types.len()));
            return None;
        }
        for (n, t) in names.iter().zip(&types) {
            if let Some(actual) = self.use_value(line, n) {
                if actual != *t {
                    self.err(line, format!("{} has type {}, declared {}", n, actual.render(), t.render()));
                }
            }
        }
        Some((names, types))
    }

    fn func_return(&mut self, line: usize, rest: &str) {
        if rest.is_empty() {
            if !self.func_results.is_empty() {
                self.err(line, "return without values in a function with results");
            }
            return;
        }
        if let Some((names, types)) = self.operands_and_types(line, rest) {
            if types != self.func_results {
                self.err(line, "return types do not match the func.func signature");
            }
            self.returned = names;
        }
    }

    fn region_return(&mut self, line: usize, rest: &str) {
        if !matches!(self.frames.last(), Some(Frame::Region(_))) {
            self.err(line, "stablehlo.return outside a region");
            return;
        }
        if let Some((names, types)) = self.operands_and_types(line, rest) {
            if let Some(Frame::Region(p)) = self.frames.last_mut() {
                if let Some(r) = p.regions.last_mut() {
                    if r.returns.replace(types).is_some() {
                        self.errors.push(format!("line {}: region returns twice", line));
                    }
                    r.ret_names = names;
                }
            }
        }
    }

    fn block_args(&mut self, line: usize, s: &str) {
        if !matches!(self.frames.last(), Some(Frame::Region(_))) {
            self.err(line, "block outside a region");
            return;
        }
        let (Some(open), Some(close)) = (s.find('('), s.rfind(')')) else {
            self.err(line, "malformed block header");
            return;
        };
        let mut args = Vec::new();
        for a in split_top(&s[open + 1..close], ',') {
            match a.split_once(':').and_then(|(n, t)| TType::parse(t).map(|tt| (n.trim().to_string(), tt))) {
                Some((n, tt)) => {
                    self.define(line, &n, tt.clone());
                    args.push(tt);
                }
                None => self.err(line, format!("malformed block argument `{}`", a)),
            }
        }
        if let Some(Frame::Region(p)) = self.frames.last_mut() {
            if let Some(r) = p.regions.last_mut() {
                r.args = args;
            }
        }
    }

    fn op_line(&mut self, line: usize, s: &str) {
        let Some(eq) = s.find(" = ") else {
            self.err(line, "malformed op");
            return;
        };
        let (lhs, rhs) = (&s[..eq], &s[eq + 3..]);
        let (base, count) = match lhs.split_once(':') {
            Some((b, n)) => match n.parse::<usize>() {
                Ok(n) if n >= 1 => (b.to_string(), n),
                _ => {
                    self.err(line, "bad result count");
                    return;
                }
            },
            None => (lhs.to_string(), 1),
        };
        if value_tokens(&base) != [base.clone()] || base.contains('#') {
            self.err(line, format!("bad result name `{}`", lhs));
            return;
        }
        let name = if let Some(q) = rhs.strip_prefix('"') {
            q.split('"').next().unwrap_or("").to_string()
        } else {
            rhs.split(|c: char| c == ' ' || c == '(').next().unwrap_or("").to_string()
        };
        if let Some(head) = rhs.strip_suffix("({") {
            let operands = match parse_op_head(&name, head) {
                Ok((ops, attrs)) if attrs.0.is_empty() && head.starts_with('"') => ops,
                Ok(_) => {
                    self.err(line, format!("`{}`: a region op is written `\"name\"(operands) ({{` with its attributes after its regions", name));
                    Vec::new()
                }
                Err(e) => {
                    self.err(line, e);
                    Vec::new()
                }
            };
            for o in &operands {
                self.use_value(line, o);
            }
            self.frames.push(Frame::Region(Pending { line, base, count, name, operands, regions: vec![RegionInfo::default()] }));
            self.scopes.push(HashSet::new());
            return;
        }
        let Some(c) = rfind_top_colon(rhs) else {
            self.err(line, format!("`{}` has no type signature", name));
            return;
        };
        let (operands, attrs) = match parse_op_head(&name, &rhs[..c]) {
            Ok(x) => x,
            Err(e) => {
                self.err(line, e);
                return;
            }
        };
        self.finish_op(line, &base, count, &name, &operands, &attrs, &rhs[c + 3..], &[]);
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_op(&mut self, line: usize, base: &str, count: usize, name: &str, operands: &[String], attrs: &Attrs, sig: &str, regions: &[RegionInfo]) {
        *self.module.op_counts.entry(name.to_string()).or_insert(0) += 1;
        let mut actual = Vec::with_capacity(operands.len());
        for o in operands {
            match self.use_value(line, o) {
                Some(t) => actual.push(t),
                None => return,
            }
        }
        let Some((declared, results)) = parse_sig(sig) else {
            self.err(line, format!("`{}`: invalid type signature `{}`", name, sig.trim()));
            return;
        };
        match &declared {
            Some(d) if *d != actual => self.err(line, format!("`{}`: operand types do not match the signature", name)),
            None if actual.iter().any(|t| Some(t) != results.first()) => {
                self.err(line, format!("`{}`: operand types differ from the result type", name))
            }
            _ => {}
        }
        for t in results.iter().chain(&actual) {
            self.module.elems.insert(t.elem.clone());
        }
        if results.len() != count {
            self.err(line, format!("`{}` declares {} results but defines {}", name, results.len(), count));
            return;
        }
        if let Err(e) = check_op(name, &actual, &results, attrs, regions) {
            self.err(line, e);
        }
        let body = regions.first().and_then(|r| r.ret_names.first()).and_then(|v| self.defs.get(v)).map(|d| d.name.clone());
        let rec = OpRec { name: name.to_string(), operands: operands.to_vec(), attrs: attrs.clone(), body };
        if count == 1 {
            self.define(line, base, results[0].clone());
            self.defs.insert(base.to_string(), rec);
        } else {
            self.define(line, base, results[0].clone());
            self.types.remove(base);
            self.multi.insert(base.to_string(), count);
            for (k, t) in results.into_iter().enumerate() {
                let key = format!("{}#{}", base, k);
                self.types.insert(key.clone(), t);
                self.defs.insert(key, rec.clone());
            }
        }
        let (kind, dn_key, map_key) = match name {
            "stablehlo.gather" => ("gather", "dimension_numbers", "start_index_map"),
            "stablehlo.scatter" => ("scatter", "scatter_dimension_numbers", "scatter_dims_to_operand_dims"),
            _ => return,
        };
        // The bound a guard must check: the operand extent along the indexed
        // dimension (single-component index vectors, as emitted here).
        let bound = attrs
            .dict(dn_key, kind)
            .and_then(|dn| dn.list(map_key))
            .and_then(|m| if let [d] = m[..] { usize::try_from(d).ok() } else { None })
            .and_then(|d| actual.first().and_then(|x| x.dims.get(d).copied()));
        if let Some(idx) = operands.get(1) {
            self.indexed.push(Indexed { line, kind, idx: idx.clone(), bound });
        }
        self.module.gathers = self.indexed.iter().filter(|a| a.kind == "gather").count();
        self.module.scatters = self.indexed.iter().filter(|a| a.kind == "scatter").count();
    }

    /// Every gather's (and scatter's) indices must feed `compare GE 0` and
    /// `compare LT dim` ops that the *trailing* returned `tensor<i1>` is a
    /// conjunction of (v1.1): from that flag down to each compare, the only
    /// ops allowed are `stablehlo.and`, a `stablehlo.reduce` whose body is
    /// `stablehlo.and` with a `dense<true>` init, and `dense<true>`
    /// constants. A compare reached through `or`, `xor`, `not`, `select` or
    /// anything else guards nothing (`or` is true when either side is), so
    /// such a flag is rejected rather than counted.
    fn check_guards(&mut self) {
        if self.indexed.is_empty() {
            return;
        }
        let i1 = TType { dims: vec![], elem: "i1".into() };
        let Some(root) = self.returned.last().filter(|v| self.types.get(*v) == Some(&i1)).cloned() else {
            self.errors.push("stablehlo.gather/scatter is emitted but the function returns no trailing tensor<i1> index-validity guard".into());
            return;
        };
        let mut seen: HashSet<String> = HashSet::new();
        let mut stack = vec![root];
        let mut compares: Vec<OpRec> = Vec::new();
        let mut broken: Option<String> = None;
        let is_true = |defs: &HashMap<String, OpRec>, v: &str| defs.get(v).is_some_and(|r| r.name == "stablehlo.constant" && r.attrs.dense() == Some("true"));
        while let Some(v) = stack.pop() {
            if !seen.insert(v.clone()) {
                continue;
            }
            let Some(rec) = self.defs.get(&v) else {
                // A function argument or block argument: not a conjunction
                // of index checks.
                broken.get_or_insert_with(|| format!("{} (not computed by a guard op)", v));
                continue;
            };
            match rec.name.as_str() {
                "stablehlo.compare" => compares.push(rec.clone()),
                "stablehlo.and" => stack.extend(rec.operands.iter().cloned()),
                "stablehlo.reduce" if rec.body.as_deref() == Some("stablehlo.and") && rec.operands.get(1).is_some_and(|i| is_true(&self.defs, i)) => {
                    stack.extend(rec.operands.first().cloned());
                }
                "stablehlo.constant" if rec.attrs.dense() == Some("true") => {}
                other => {
                    let what = if other == "stablehlo.reduce" { format!("{} (a reduce that is not an `and` from `dense<true>`)", other) } else { other.to_string() };
                    broken.get_or_insert(what);
                }
            }
        }
        if let Some(op) = broken {
            self.errors.push(format!("the trailing tensor<i1> index-validity guard must be a conjunction (`stablehlo.and` / an `and` reduce) of `0 <= idx` and `idx < dim` compares, but it is combined through {}", op));
            return;
        }
        let defs = &self.defs;
        let is_const = |v: &str, val: usize| {
            defs.get(v).is_some_and(|r| r.name == "stablehlo.constant" && r.attrs.dense() == Some(val.to_string().as_str()))
        };
        let has = |idx: &str, dir: &str, val: usize| {
            compares.iter().any(|c| {
                c.operands.first().map(String::as_str) == Some(idx)
                    && c.operands.get(1).is_some_and(|b| is_const(b, val))
                    && c.attrs.dir() == Some(dir)
            })
        };
        let mut missing = Vec::new();
        let (mut gathers, mut scatters) = (0, 0);
        for a in &self.indexed {
            match a.bound {
                Some(dim) if has(&a.idx, "GE", 0) && has(&a.idx, "LT", dim) => {
                    if a.kind == "gather" {
                        gathers += 1;
                    } else {
                        scatters += 1;
                    }
                }
                _ => missing.push(format!(
                    "line {}: stablehlo.{} indices {} have no `0 <= idx < {}` guard in the returned i1 flag",
                    a.line,
                    a.kind,
                    a.idx,
                    a.bound.map_or("dim".to_string(), |d| d.to_string())
                )),
            }
        }
        self.errors.extend(missing);
        self.module.guarded_gathers = gathers;
        self.module.guarded_scatters = scatters;
    }
}

/// Parse StableHLO MLIR text (in the canonical style [`emit_stablehlo`]
/// writes) and verify its structure. Returns every problem found.
pub fn validate_stablehlo_mlir(mlir: &str) -> Result<ValidatedModule, Vec<String>> {
    let mut v = Validator::default();
    v.run(mlir);
    if v.errors.is_empty() {
        Ok(v.module)
    } else {
        Err(v.errors)
    }
}

/// Emit and validate in one step (the emitted module must always validate).
pub fn emit_validated(g: &DiffGraph, module: &str, func: &str) -> Result<(String, ValidatedModule), String> {
    let text = emit_stablehlo(g, module, func).map_err(|e| e.to_string())?;
    match validate_stablehlo_mlir(&text) {
        Ok(m) => Ok((text, m)),
        Err(errs) => Err(format!("emitted MLIR failed validation:\n{}\n---\n{}", errs.join("\n"), text)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::ad::tests::{cases, graph_of};
    use crate::tensor::ad::{jvp_graph, value_and_grad_graph, vjp_graph};
    use crate::tensor::engine::ConvCfg;

    #[test]
    fn every_op_forward_jvp_and_vjp_graph_emits_valid_mlir() {
        let mut total = BTreeMap::new();
        for c in cases() {
            let g = graph_of(&c);
            if c.name == "sum_strict" {
                let e = emit_stablehlo(&g, "m", "main").unwrap_err();
                assert_eq!(e.code(), "E_KERNEL_STRICT_SUM");
                continue;
            }
            for (tag, graph) in [("fwd", g.clone()), ("jvp", jvp_graph(&g).unwrap()), ("vjp", vjp_graph(&g).unwrap())] {
                let (text, m) = emit_validated(&graph, &format!("{}_{}", c.name, tag), "main").unwrap_or_else(|e| panic!("{} {}: {}", c.name, tag, e));
                assert_eq!(m.result_types.len(), graph.outputs().len() + usize::from(m.indexed_ops() > 0), "{} {}", c.name, tag);
                assert_eq!((m.gathers, m.scatters), (m.guarded_gathers, m.guarded_scatters));
                if m.indexed_ops() > 0 {
                    assert_eq!(m.result_types.last().map(String::as_str), Some("tensor<i1>"));
                }
                assert!(text.starts_with(&format!("module @{}_{} {{", c.name, tag)));
                for (k, v) in m.op_counts {
                    *total.entry(k).or_insert(0) += v;
                }
            }
        }
        for op in [
            "dot_general",
            "reduce",
            "broadcast_in_dim",
            "slice",
            "reshape",
            "transpose",
            "add",
            "subtract",
            "multiply",
            "divide",
            "negate",
            "abs",
            "exponential",
            "log",
            "sqrt",
            "tanh",
            "sine",
            "cosine",
            "maximum",
            "power",
            "compare",
            "gather",
            "scatter",
            "concatenate",
            "select",
            "convolution",
            "while",
            "pad",
            "reverse",
            "dynamic_slice",
            "dynamic_update_slice",
        ] {
            assert!(total.get(&format!("stablehlo.{}", op)).copied().unwrap_or(0) > 0, "no stablehlo.{} emitted", op);
        }
    }

    #[test]
    fn strict_sum_is_rejected_in_kernel() {
        let mut g = DiffGraph::new("strict");
        let x = g.input("x", DType::F64, &[4]);
        let s = g.sum_strict_all(x).unwrap();
        g.set_outputs(&[s]).unwrap();
        let e = emit_stablehlo(&g, "m", "main").unwrap_err();
        assert_eq!(e, StableHloError::StrictSumInKernel { graph: "strict".into(), node: 1 });
        let msg = e.to_string();
        assert!(msg.starts_with("E_KERNEL_STRICT_SUM") && msg.contains("reduce_sum") && msg.contains("scan"));
        // reduce_sum is the explicit parallel alternative.
        let mut h = DiffGraph::new("fast");
        let x = h.input("x", DType::F64, &[4]);
        let s = h.reduce_sum_all(x).unwrap();
        h.set_outputs(&[s]).unwrap();
        let (_, m) = emit_validated(&h, "m", "main").unwrap();
        assert_eq!(m.count("stablehlo.reduce"), 1);
        // Gradients of a strict program inherit the rejection through the primal.
        assert_eq!(emit_stablehlo(&value_and_grad_graph(&g).unwrap(), "m", "main").unwrap_err().code(), "E_KERNEL_STRICT_SUM");
        // Effects never enter a kernel.
        let mut k = DiffGraph::new("eff");
        let x = k.input("x", DType::F64, &[]);
        let e = k.outer_effect("Rand", x).unwrap();
        k.set_outputs(&[e]).unwrap();
        assert_eq!(emit_stablehlo(&k, "m", "main").unwrap_err().code(), "E_STABLEHLO_UNSUPPORTED");
        assert!(emit_stablehlo(&h, "bad name", "main").is_err());
    }

    #[test]
    fn emitted_text_shape_for_conv_and_gather() {
        let mut g = DiffGraph::new("cg");
        let x = g.input("x", DType::F32, &[1, 2, 5, 5]);
        let w = g.input("w", DType::F32, &[3, 2, 3, 3]);
        let y = g.conv2d(x, w, None, ConvCfg::new([2, 1], [(1, 0), (1, 1)])).unwrap();
        let t = g.input("t", DType::F32, &[4, 2]);
        let i = g.input("i", DType::I64, &[3]);
        let e = g.gather(t, i, 0).unwrap();
        g.set_outputs(&[y, e]).unwrap();
        let (text, m) = emit_validated(&g, "cg", "main").unwrap();
        assert!(text.contains(
            "stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {stride = [2, 1], pad = [[1, 0], [1, 1]]"
        ));
        // H: (5 + 1 + 0 - 3) / 2 + 1 = 2; W: (5 + 1 + 1 - 3) / 1 + 1 = 5.
        assert!(text.contains("-> tensor<1x3x2x5xf32>"));
        assert!(text.contains("#stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>"));
        assert!(text.contains("comparison_direction GE") && text.contains("comparison_direction LT"));
        assert_eq!(m.result_types, vec!["tensor<1x3x2x5xf32>", "tensor<3x2xf32>", "tensor<i1>"]);
        assert_eq!(m.arg_types.len(), 4);
        assert_eq!((m.gathers, m.guarded_gathers), (1, 1));
    }

    #[test]
    fn float_literals_are_exact_and_well_formed() {
        assert_eq!(float_lit(1.0, DType::F64), "1.0e0");
        assert_eq!(float_lit(-0.0, DType::F64), "-0.0e0");
        assert_eq!(float_lit(0.1, DType::F64), "1e-1".replace("1e", "1.0e"));
        assert_eq!(float_lit(1.5e-7, DType::F64), "1.5e-7");
        assert_eq!(float_lit(f64::INFINITY, DType::F64), "0x7FF0000000000000");
        assert_eq!(float_lit(f64::NEG_INFINITY, DType::F32), "0xFF800000");
        assert_eq!(float_lit(f64::INFINITY, DType::BF16), "0x7F80");
        assert_eq!(float_lit(f64::NEG_INFINITY, DType::F16), "0xFC00");
        let c = TensorVal::from_f64(&[2, 2], vec![1.0, -2.5, f64::NAN, 0.0]).unwrap();
        assert_eq!(dense(&c), "[[1.0e0, -2.5e0], [0x7FF8000000000000, 0.0e0]]");
        let b = TensorVal::from_bool(&[2], vec![true, false]).unwrap();
        assert_eq!(dense(&b), "[true, false]");
        assert_eq!(dense(&TensorVal::full(DType::I32, &[3], 7.0).unwrap()), "7");
        assert_eq!(tensor_type(DType::BF16, &[0, 3]), "tensor<0x3xbf16>");
        assert_eq!(tensor_type(DType::Bool, &[]), "tensor<i1>");
    }

    const GOLDEN: &str = r#"module @golden {
  func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3xf32>, %arg2: tensor<4xi64>) -> (tensor<2xf32>, tensor<4x3xf32>, tensor<i1>) {
    %0 = "stablehlo.broadcast_in_dim"(%arg1) {broadcast_dimensions = array<i64: 1>} : (tensor<3xf32>) -> tensor<2x3xf32>
    %1 = stablehlo.add %arg0, %0 : tensor<2x3xf32>
    %2 = stablehlo.constant dense<0.0e0> : tensor<f32>
    %3 = "stablehlo.reduce"(%1, %2) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %c = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %c : tensor<f32>
    }) {dimensions = array<i64: 1>} : (tensor<2x3xf32>, tensor<f32>) -> tensor<2xf32>
    %4 = "stablehlo.concatenate"(%arg0, %arg0) {dimension = 0 : i64} : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<4x3xf32>
    %5 = stablehlo.constant dense<0> : tensor<4xi64>
    %6 = stablehlo.constant dense<4> : tensor<4xi64>
    %7 = "stablehlo.compare"(%arg2, %5) {comparison_direction = #stablehlo<comparison_direction GE>} : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
    %8 = "stablehlo.compare"(%arg2, %6) {comparison_direction = #stablehlo<comparison_direction LT>} : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
    %9 = stablehlo.and %7, %8 : tensor<4xi1>
    %10 = stablehlo.constant dense<true> : tensor<i1>
    %11 = "stablehlo.reduce"(%9, %10) ({
    ^bb0(%p: tensor<i1>, %q: tensor<i1>):
      %r = stablehlo.and %p, %q : tensor<i1>
      stablehlo.return %r : tensor<i1>
    }) {dimensions = array<i64: 0>} : (tensor<4xi1>, tensor<i1>) -> tensor<i1>
    %12 = "stablehlo.gather"(%4, %arg2) {dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 3>} : (tensor<4x3xf32>, tensor<4xi64>) -> tensor<4x3xf32>
    return %3, %12, %11 : tensor<2xf32>, tensor<4x3xf32>, tensor<i1>
  }
}
"#;

    #[test]
    fn hand_written_module_validates() {
        let m = validate_stablehlo_mlir(GOLDEN).unwrap();
        assert_eq!(m.module_name, "golden");
        assert_eq!(m.func_name, "main");
        assert_eq!(m.count("stablehlo.reduce"), 2);
        assert_eq!((m.gathers, m.guarded_gathers), (1, 1));
    }

    fn rejects(text: &str, needle: &str) {
        match validate_stablehlo_mlir(text) {
            Ok(_) => panic!("expected rejection containing `{}`:\n{}", needle, text),
            Err(errs) => assert!(errs.iter().any(|e| e.contains(needle)), "no error containing `{}` in {:?}", needle, errs),
        }
    }

    /// v1.1-rc2: attributes are parsed into a typed map, so a decoy key, a
    /// repeated key or a value smuggled next to the real one is rejected
    /// instead of satisfying a substring check.
    #[test]
    fn validator_rejects_decoy_and_duplicate_attributes() {
        let ge = "{comparison_direction = #stablehlo<comparison_direction GE>}";
        let lt = "{comparison_direction = #stablehlo<comparison_direction LT>}";
        let decoy = "{comparison_direction = #stablehlo<comparison_direction GE>, decoy = #stablehlo<comparison_direction LT>}";
        assert!(GOLDEN.contains(ge) && GOLDEN.contains(lt));
        rejects(&GOLDEN.replace(ge, decoy), "unknown attribute `decoy`");
        // The upper-bound compare is really GE: a decoy `LT` beside it must
        // not count as the `idx < dim` guard.
        rejects(&GOLDEN.replace(lt, decoy), "unknown attribute `decoy`");
        let dup = "{comparison_direction = #stablehlo<comparison_direction GE>, comparison_direction = #stablehlo<comparison_direction LT>}";
        rejects(&GOLDEN.replace(lt, dup), "duplicate attribute `comparison_direction`");
        rejects(&GOLDEN.replace(lt, "{comparison_direction = #stablehlo<comparison_direction LT> }x"), "compare");
        // Nested and attribute-free ops get the same treatment.
        rejects(&GOLDEN.replace("index_vector_dim = 1>", "index_vector_dim = 1, decoy = [0]>"), "unknown attribute `decoy`");
        rejects(&GOLDEN.replace("{dimension = 0 : i64}", "{dimension = 0 : i64, decoy = 1 : i64}"), "unknown attribute `decoy`");
        rejects(&GOLDEN.replace("stablehlo.add %arg0, %0 :", "stablehlo.add %arg0, %0 {decoy = 1} :"), "malformed operand list");
        rejects(&GOLDEN.replace("indices_are_sorted = false", "indices_are_sorted = true"), "indices_are_sorted");
        // A constant's value is its one `dense<..>`: none smuggled beside it.
        let c4 = "%6 = stablehlo.constant dense<4> : tensor<4xi64>";
        assert!(GOLDEN.contains(c4));
        let generic = "%6 = \"stablehlo.constant\"() {value = dense<4>} : () -> tensor<4xi64>";
        assert!(validate_stablehlo_mlir(&GOLDEN.replace(c4, generic)).is_ok());
        rejects(&GOLDEN.replace(c4, "%6 = \"stablehlo.constant\"() {value = dense<5>, value = dense<4>} : () -> tensor<4xi64>"), "duplicate attribute `value`");
        rejects(&GOLDEN.replace(c4, "%6 = stablehlo.constant dense<5> {value = dense<4>} : tensor<4xi64>"), "malformed value");
    }

    #[test]
    fn validator_rejects_broken_modules() {
        rejects(&GOLDEN.replace("stablehlo.add %arg0, %0", "stablehlo.add %arg0, %99"), "undefined value %99");
        rejects(&GOLDEN.replace("%5 = stablehlo.constant dense<0>", "%4 = stablehlo.constant dense<0>"), "redefinition of %4");
        rejects(&GOLDEN.replace("%arg0: tensor<2x3xf32>,", "%arg0: tensor<2x3xf65>,"), "invalid");
        rejects(&GOLDEN.replace("-> tensor<2x3xf32>\n    %1", "-> tensor<2x?xf32>\n    %1"), "invalid tensor type");
        // The guard must check the real bound, not just any compare.
        rejects(&GOLDEN.replace("%6 = stablehlo.constant dense<4>", "%6 = stablehlo.constant dense<5>"), "0 <= idx < 4");
        rejects(&GOLDEN.replace("-> tensor<2xf32>\n", "-> tensor<3xf32>\n"), "reduce");
        rejects(&GOLDEN.replace("broadcast_dimensions = array<i64: 1>", "broadcast_dimensions = array<i64: 0>"), "broadcast_in_dim");
        rejects(&GOLDEN.replace("{dimension = 0 : i64}", "{dimension = 1 : i64}"), "concatenate");
        rejects(&GOLDEN.replace("slice_sizes = array<i64: 1, 3>", "slice_sizes = array<i64: 1, 2>"), "gather");
        rejects(&GOLDEN.replace("return %3, %12, %11 : tensor<2xf32>, tensor<4x3xf32>, tensor<i1>", "return %3, %12, %3 : tensor<2xf32>, tensor<4x3xf32>, tensor<2xf32>"), "guard");
        rejects(&GOLDEN.replace("%7 = \"stablehlo.compare\"(%arg2, %5) {comparison_direction = #stablehlo<comparison_direction GE>}", "%7 = \"stablehlo.compare\"(%arg2, %5) {comparison_direction = #stablehlo<comparison_direction NE>}"), "guard");
        rejects(&GOLDEN.replace("return %3, %12, %11", "return %12, %3, %11"), "type");
        // v1.1: the guard must be a conjunction: `or` (elementwise or as the
        // reduce combiner) and a `false` reduce init guard nothing.
        rejects(&GOLDEN.replace("%9 = stablehlo.and %7, %8", "%9 = stablehlo.or %7, %8"), "conjunction");
        rejects(&GOLDEN.replace("%r = stablehlo.and %p, %q", "%r = stablehlo.or %p, %q"), "conjunction");
        rejects(&GOLDEN.replace("%10 = stablehlo.constant dense<true>", "%10 = stablehlo.constant dense<false>"), "conjunction");
        rejects(GOLDEN.trim_end().trim_end_matches('}'), "unclosed");
        rejects(&GOLDEN.replace("%1 = stablehlo.add", "%1 = stablehlo.frobnicate"), "unknown");
        rejects(&GOLDEN.replace("stablehlo.return %c : tensor<f32>", "stablehlo.return %c, %c : tensor<f32>, tensor<f32>"), "reduce");
        rejects(&GOLDEN.replace("%c = stablehlo.add %a, %b : tensor<f32>\n      stablehlo.return %c", "%c = stablehlo.add %a, %b : tensor<f32>\n      stablehlo.return %r"), "undefined value %r");
        // A value defined inside a region is not visible after it.
        rejects(&GOLDEN.replace("%4 = \"stablehlo.concatenate\"(%arg0, %arg0)", "%4 = \"stablehlo.concatenate\"(%arg0, %c)"), "undefined value %c");
        // dot_general shape arithmetic.
        let dg = "module @d {\n  func.func @main(%arg0: tensor<2x3xf64>, %arg1: tensor<3x4xf64>) -> (tensor<2x4xf64>) {\n    %0 = \"stablehlo.dot_general\"(%arg0, %arg1) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<2x3xf64>, tensor<3x4xf64>) -> tensor<2x4xf64>\n    return %0 : tensor<2x4xf64>\n  }\n}\n";
        assert!(validate_stablehlo_mlir(dg).is_ok());
        rejects(&dg.replace("-> tensor<2x4xf64>\n    return", "-> tensor<4x2xf64>\n    return"), "dot_general");
        rejects(&dg.replace("rhs_contracting_dimensions = [0]", "rhs_contracting_dimensions = [1]"), "dot_general");
    }
}
