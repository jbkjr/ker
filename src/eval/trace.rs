//! v0.8 compile-time AD tracing: the evaluator runs a function whose tensor
//! (and `Float`) parameters are [`Value::Traced`] nodes, recording every
//! primitive it applies to them in a [`DiffGraph`]. Values that do not
//! depend on a traced input are computed concretely as usual, so shapes,
//! loops over index sets, handlers and finite `multi` resumptions all run
//! for real and only the differentiable data flow is recorded.

use std::rc::Rc;

use crate::core_ir::{BuiltinOp, FnId, IrExpr, LocalId, NumOp, Program, ScalarKind, TensorOp};
use crate::tensor::ad::{BinaryOp, DiffOp, UnaryOp};
use crate::tensor::{ConvCfg, DType, DiffGraph, DotDims, NodeId};

use super::machine::{Machine, R};
use super::trap::TrapCategory;
use super::value::Value;

/// The graph being recorded and the evaluation budget of one trace.
pub(crate) struct Tracer {
    pub(crate) graph: DiffGraph,
    /// The first error the trace hit (reported as a compile-time error).
    pub(crate) error: Option<(String, String)>,
    /// The local that the step being evaluated binds, if it binds one.
    at: Option<LocalId>,
}

impl Tracer {
    pub(crate) fn new(name: &str) -> Self {
        Tracer { graph: DiffGraph::new(name), error: None, at: None }
    }
}

impl<'p, 'h> Machine<'p, 'h> {
    pub(super) fn tracing(&self) -> bool {
        self.tracer.is_some()
    }

    /// rc2: `E_AD_UNSUPPORTED` for a differentiated value that decides
    /// control flow (a structural comparison, a `match` on it).
    pub(super) fn ad_unsupported(&mut self, msg: String) -> super::trap::EvalError {
        self.ad_fail("E_AD_UNSUPPORTED", msg)
    }

    fn ad_fail(&mut self, code: &str, msg: String) -> super::trap::EvalError {
        // What the user wrote there may be a clause far from the call that
        // is differentiated.
        let msg = match self.check_around(self.tracer.as_ref().and_then(|t| t.at)) {
            Some(check) => format!("in {check}, {msg}"),
            None => msg,
        };
        if let Some(t) = self.tracer.as_mut() {
            if t.error.is_none() {
                t.error = Some((code.to_string(), msg.clone()));
            }
        }
        self.trap(TrapCategory::Internal, code, msg)
    }

    /// The graph node of an operand: a traced node, or a constant.
    fn node(&mut self, v: &Value<'p>) -> R<NodeId> {
        let r = match v {
            Value::Traced(n) => return Ok(*n),
            Value::Tensor(t) => Ok(self.tracer.as_mut().unwrap().graph.constant((**t).clone())),
            Value::Float(x) => self.tracer.as_mut().unwrap().graph.scalar(DType::F64, *x),
            Value::F32(x) => self.tracer.as_mut().unwrap().graph.scalar(DType::F32, *x as f64),
            Value::Int(i) => self.tracer.as_mut().unwrap().graph.scalar(DType::I64, *i as f64),
            Value::Bool(b) => self.tracer.as_mut().unwrap().graph.scalar(DType::Bool, *b as u8 as f64),
            _ => return Err(self.ad_fail("E_AD_UNSUPPORTED", "a non-numeric value flows into a differentiated computation".into())),
        };
        r.map_err(|e| self.ad_fail("E_AD_UNSUPPORTED", e.to_string()))
    }

    /// [`one_shape`](crate::tensor::engine::one_shape) while tracing, where
    /// every shape is known: an error of the compile, with the same code.
    fn one_node_shape(&mut self, op: &str, ns: &[NodeId]) -> R<()> {
        let g = &self.tracer.as_ref().unwrap().graph;
        let shapes: Vec<&[usize]> = ns.iter().map(|n| g.shape(*n)).collect();
        crate::tensor::engine::one_shape(op, &shapes).map_err(|e| self.ad_fail(e.code(), e.to_string()))
    }

    fn g(&mut self) -> &mut DiffGraph {
        &mut self.tracer.as_mut().unwrap().graph
    }

    fn rec(&mut self, r: Result<NodeId, crate::tensor::AdError>) -> R<Value<'p>> {
        match r {
            Ok(n) => Ok(Value::Traced(n)),
            Err(e) => Err(self.ad_fail(e.code(), e.to_string())),
        }
    }

    /// A scalar primitive applied to a traced operand.
    pub(super) fn trace_scalar_op(&mut self, op: BuiltinOp, a: Value<'p>, b: Value<'p>) -> R<Value<'p>> {
        // rc2 (Neon M2): `F32` scalars differentiate like `Float` ones.
        let bin = match op {
            BuiltinOp::FloatAdd | BuiltinOp::Num(NumOp::Add, ScalarKind::F64 | ScalarKind::F32) => Some(BinaryOp::Add),
            BuiltinOp::FloatSub | BuiltinOp::Num(NumOp::Sub, ScalarKind::F64 | ScalarKind::F32) => Some(BinaryOp::Sub),
            BuiltinOp::FloatMul | BuiltinOp::Num(NumOp::Mul, ScalarKind::F64 | ScalarKind::F32) => Some(BinaryOp::Mul),
            BuiltinOp::FloatDiv | BuiltinOp::Num(NumOp::Div, ScalarKind::F64 | ScalarKind::F32) => Some(BinaryOp::Div),
            _ => None,
        };
        if let Some(bo) = bin {
            let (x, y) = (self.node(&a)?, self.node(&b)?);
            let r = self.g().binary(bo, x, y);
            return self.rec(r);
        }
        let un = match op {
            BuiltinOp::FloatNeg | BuiltinOp::Num(NumOp::Neg, ScalarKind::F64 | ScalarKind::F32) => Some(UnaryOp::Neg),
            BuiltinOp::Sqrt | BuiltinOp::Num(NumOp::Sqrt, ScalarKind::F64 | ScalarKind::F32) => Some(UnaryOp::Sqrt),
            BuiltinOp::Exp | BuiltinOp::Num(NumOp::Exp, ScalarKind::F64 | ScalarKind::F32) => Some(UnaryOp::Exp),
            BuiltinOp::Log | BuiltinOp::Num(NumOp::Log, ScalarKind::F64 | ScalarKind::F32) => Some(UnaryOp::Log),
            _ => None,
        };
        if let Some(uo) = un {
            let x = self.node(&a)?;
            let r = self.g().unary(uo, x);
            return self.rec(r);
        }
        if matches!(op, BuiltinOp::AdStopGradient) {
            let x = self.node(&a)?;
            let r = self.g().stop_gradient(x);
            return self.rec(r);
        }
        Err(self.ad_fail(
            "E_AD_UNSUPPORTED",
            format!("`{}` cannot be differentiated: a differentiated value decides control flow or reaches a non-differentiable primitive", op.name()),
        ))
    }

    /// A tensor primitive applied while tracing.
    pub(super) fn trace_tensor_op(&mut self, op: TensorOp, v: Vec<Value<'p>>) -> R<Value<'p>> {
        use TensorOp::*;
        if matches!(op, FromBytes(_) | ToBytes) {
            let name = if matches!(op, FromBytes(_)) { "from_bytes" } else { "to_bytes" };
            return Err(self.ad_unsupported(format!("`tensor::{name}` cannot be used in a traced function")));
        }
        if !v.iter().any(has_traced) {
            return self.tensor_apply(op, &v);
        }
        let shape_of = |m: &mut Self, x: &Value<'p>| -> Vec<usize> {
            match x {
                Value::Traced(n) => m.g().shape(*n).to_vec(),
                Value::Tensor(t) => t.shape().to_vec(),
                _ => vec![],
            }
        };
        let r = match op {
            Shape => {
                let s = shape_of(self, &v[0]);
                return Ok(Value::Array(Rc::new(s.iter().map(|&d| Value::Int(d as i64)).collect())));
            }
            Dim => {
                let s = shape_of(self, &v[0]);
                let ax = self.usize_of(&v[1])?;
                return Ok(Value::Int(s.get(ax).copied().unwrap_or(0) as i64));
            }
            Numel => {
                let s = shape_of(self, &v[0]);
                return Ok(Value::Int(s.iter().product::<usize>() as i64));
            }
            FromScalar(dt) => {
                let x = self.node(&v[0])?;
                if self.g().dtype(x) == dt {
                    return Ok(Value::Traced(x));
                }
                self.g().cast(x, dt)
            }
            ToScalar => {
                let x = self.node(&v[0])?;
                if self.g().shape(x).iter().product::<usize>() != 1 {
                    return Err(self.ad_fail("E_TENSOR_SHAPE", "expected one element".into()));
                }
                if self.g().shape(x).is_empty() {
                    return Ok(Value::Traced(x));
                }
                self.g().reshape(x, &[])
            }
            Cast(dt) => {
                let x = self.node(&v[0])?;
                self.g().cast(x, dt)
            }
            Reshape => {
                let x = self.node(&v[0])?;
                let d = self.usizes_of(&v[1])?;
                self.g().reshape(x, &d)
            }
            Permute => {
                let x = self.node(&v[0])?;
                let d = self.usizes_of(&v[1])?;
                self.g().transpose(x, &d)
            }
            BroadcastTo => {
                let x = self.node(&v[0])?;
                let d = self.usizes_of(&v[1])?;
                self.g().broadcast_to(x, &d)
            }
            UnbroadcastTo => {
                let x = self.node(&v[0])?;
                let d = self.usizes_of(&v[1])?;
                self.g().unbroadcast_to(x, &d)
            }
            Concat => {
                let (a, b) = (self.node(&v[0])?, self.node(&v[1])?);
                let ax = self.usize_of(&v[2])?;
                self.g().concatenate(&[a, b], ax)
            }
            Slice => {
                let x = self.node(&v[0])?;
                let (s, l) = (self.usizes_of(&v[1])?, self.usizes_of(&v[2])?);
                self.g().window(x, &s, &l)
            }
            Pad => {
                let x = self.node(&v[0])?;
                let (lo, hi) = (self.usizes_of(&v[1])?, self.usizes_of(&v[2])?);
                self.g().pad(x, &lo, &hi)
            }
            Gather => {
                let (s, i) = (self.node(&v[0])?, self.node(&v[1])?);
                let ax = self.usize_of(&v[2])?;
                self.g().gather(s, i, ax)
            }
            ScatterAdd => {
                let (i, u) = (self.node(&v[0])?, self.node(&v[1])?);
                let ax = self.usize_of(&v[2])?;
                let d = self.usizes_of(&v[3])?;
                self.g().scatter_add(i, u, ax, &d)
            }
            Select => {
                let (c, a, b) = (self.node(&v[0])?, self.node(&v[1])?, self.node(&v[2])?);
                self.one_node_shape("select", &[c, a, b])?;
                self.g().select(c, a, b)
            }
            Unary(u) => {
                let x = self.node(&v[0])?;
                self.g().unary(u, x)
            }
            Binary(b) => {
                let (x, y) = (self.node(&v[0])?, self.node(&v[1])?);
                self.one_node_shape(DiffOp::Binary(b).name(), &[x, y])?;
                self.g().binary(b, x, y)
            }
            Compare(d) => {
                let (x, y) = (self.node(&v[0])?, self.node(&v[1])?);
                self.one_node_shape("compare", &[x, y])?;
                self.g().compare(d, x, y)
            }
            Scale => {
                let t = self.node(&v[1])?;
                let dt = self.g().dtype(t);
                let s = match &v[0] {
                    Value::Traced(n) => *n,
                    other => {
                        let x = self.scalar_of(other)?;
                        match self.g().scalar(dt, x) {
                            Ok(n) => n,
                            Err(e) => return Err(self.ad_fail(e.code(), e.to_string())),
                        }
                    }
                };
                self.g().mul(s, t)
            }
            RowMaxDetached => {
                let x = self.node(&v[0])?;
                self.g().row_max_detached(x)
            }
            Softmax => {
                let x = self.node(&v[0])?;
                if self.g().shape(x).is_empty() {
                    return Err(self.ad_fail("E_TENSOR_SHAPE", "E_TENSOR_SHAPE: softmax needs rank >= 1".into()));
                }
                let ax = self.usize_of(&v[1])?;
                self.g().softmax(x, ax)
            }
            LayerNorm => {
                let (x, g, b) = (self.node(&v[0])?, self.node(&v[1])?, self.node(&v[2])?);
                let eps = self.scalar_of(&v[3])?;
                self.g().layernorm(x, g, b, eps)
            }
            MatMul => {
                let (x, y) = (self.node(&v[0])?, self.node(&v[1])?);
                self.g().matmul(x, y)
            }
            Bmm => {
                let (x, y) = (self.node(&v[0])?, self.node(&v[1])?);
                self.g().bmm(x, y)
            }
            Dot => {
                let (x, y) = (self.node(&v[0])?, self.node(&v[1])?);
                self.g().dot(x, y)
            }
            DotGeneral => {
                let (x, y) = (self.node(&v[0])?, self.node(&v[1])?);
                let dims = DotDims { lhs_contract: self.usizes_of(&v[2])?, rhs_contract: self.usizes_of(&v[3])?, lhs_batch: self.usizes_of(&v[4])?, rhs_batch: self.usizes_of(&v[5])? };
                self.g().dot_general(x, y, dims)
            }
            Conv2d => {
                let (x, w) = (self.node(&v[0])?, self.node(&v[1])?);
                let c = self.usizes_of(&v[2])?;
                let cfg = ConvCfg::new([c[0], c[1]], [(c[2], c[3]), (c[4], c[5])]);
                self.g().conv2d(x, w, None, cfg)
            }
            SumStrict => {
                let x = self.node(&v[0])?;
                self.g().sum_strict_all(x)
            }
            ReduceSum => {
                let x = self.node(&v[0])?;
                self.g().reduce_sum_all(x)
            }
            SumAxes(strict) => {
                let x = self.node(&v[0])?;
                let ax = self.usizes_of(&v[1])?;
                if strict {
                    self.g().sum_strict(x, &ax)
                } else {
                    self.g().reduce_sum(x, &ax)
                }
            }
            FromArray(dt) => {
                let xs: Vec<Value<'p>> = match &v[0] {
                    Value::Array(xs) => xs.iter().cloned().collect(),
                    _ => return Err(self.ad_fail("E_AD_UNSUPPORTED", "from_array of a non-array".into())),
                };
                let dims = self.usizes_of(&v[1])?;
                if xs.is_empty() {
                    let r = self.g().full(dt, &dims, 0.0);
                    return self.rec(r);
                }
                let mut parts = Vec::with_capacity(xs.len());
                for x in &xs {
                    let mut n = self.node(x)?;
                    if self.g().dtype(n) != dt {
                        let r = self.g().cast(n, dt);
                        n = self.rec(r).map(|v| if let Value::Traced(n) = v { n } else { n })?;
                    }
                    let r = self.g().reshape(n, &[1]);
                    match r {
                        Ok(p) => parts.push(p),
                        Err(e) => return Err(self.ad_fail(e.code(), e.to_string())),
                    }
                }
                let c = match self.g().concatenate(&parts, 0) {
                    Ok(c) => c,
                    Err(e) => return Err(self.ad_fail(e.code(), e.to_string())),
                };
                self.g().reshape(c, &dims)
            }
            ToArray => {
                let x = self.node(&v[0])?;
                let shape = self.g().shape(x).to_vec();
                let n: usize = shape.iter().product();
                let mut out = Vec::with_capacity(n);
                for k in 0..n {
                    let idx = unravel_ix(k, &shape);
                    let e = self.traced_elem(x, &idx)?;
                    out.push(e);
                }
                return Ok(Value::Array(Rc::new(out)));
            }
            Get(_) => {
                let x = self.node(&v[0])?;
                let mut idx = Vec::with_capacity(v.len() - 1);
                for i in &v[1..] {
                    idx.push(self.usize_of(i)?);
                }
                return self.traced_elem(x, &idx);
            }
            Full(dt) => {
                let mut s = self.node(&v[0])?;
                let dims = self.usizes_of(&v[1])?;
                if self.g().dtype(s) != dt {
                    match self.g().cast(s, dt) {
                        Ok(c) => s = c,
                        Err(e) => return Err(self.ad_fail(e.code(), e.to_string())),
                    }
                }
                self.g().broadcast_to(s, &dims)
            }
            // rc2 (Fable H7): one node, so the primal adds in the order
            // `tensor::scatter_add` does (not `b + scatter_add(zeros, ...)`).
            ScatterAddInto => {
                let (b, i, u) = (self.node(&v[0])?, self.node(&v[1])?, self.node(&v[2])?);
                let ax = self.usize_of(&v[3])?;
                self.g().scatter_add_into(b, i, u, ax)
            }
            Conv2dBackInput => {
                let (gy, w) = (self.node(&v[0])?, self.node(&v[1])?);
                let c = self.usizes_of(&v[2])?;
                let hw = self.usizes_of(&v[3])?;
                let cfg = ConvCfg::new([c[0], c[1]], [(c[2], c[3]), (c[4], c[5])]);
                self.g().conv2d_backward_input(gy, w, cfg, [hw[0], hw[1]])
            }
            Conv2dBackWeight => {
                let (x, gy) = (self.node(&v[0])?, self.node(&v[1])?);
                let c = self.usizes_of(&v[2])?;
                let hw = self.usizes_of(&v[3])?;
                let cfg = ConvCfg::new([c[0], c[1]], [(c[2], c[3]), (c[4], c[5])]);
                self.g().conv2d_backward_weight(x, gy, cfg, [hw[0], hw[1]])
            }
            _ => {
                return Err(self.ad_fail(
                    "E_AD_UNSUPPORTED",
                    format!("`tensor::{}` cannot be differentiated (it reads elements or makes a data-dependent choice)", format!("{:?}", op).to_lowercase()),
                ))
            }
        };
        self.rec(r)
    }

    /// Element `idx` of traced tensor `x` as a rank-0 traced value.
    fn traced_elem(&mut self, x: NodeId, idx: &[usize]) -> R<Value<'p>> {
        let ones = vec![1usize; idx.len()];
        let w = match self.g().window(x, idx, &ones) {
            Ok(w) => w,
            Err(e) => return Err(self.ad_fail(e.code(), e.to_string())),
        };
        let r = self.g().reshape(w, &[]);
        self.rec(r)
    }

    fn usize_of(&mut self, v: &Value<'p>) -> R<usize> {
        match v {
            Value::Int(n) if *n >= 0 => Ok(*n as usize),
            _ => Err(self.ad_fail("E_AD_UNSUPPORTED", "a shape or axis depends on a differentiated value".into())),
        }
    }

    fn usizes_of(&mut self, v: &Value<'p>) -> R<Vec<usize>> {
        match v {
            Value::Array(xs) => {
                let xs: Vec<Value<'p>> = xs.iter().cloned().collect();
                xs.iter().map(|x| self.usize_of(x)).collect()
            }
            _ => Err(self.ad_fail("E_AD_UNSUPPORTED", "a shape depends on a differentiated value".into())),
        }
    }

    fn scalar_of(&mut self, v: &Value<'p>) -> R<f64> {
        match v {
            Value::Float(x) => Ok(*x),
            Value::F32(x) => Ok(*x as f64),
            Value::Int(i) => Ok(*i as f64),
            _ => Err(self.ad_fail("E_AD_UNSUPPORTED", "a non-differentiable parameter depends on a differentiated value".into())),
        }
    }
}

/// Whether `v` holds a traced node at any depth: inside arrays, tuples,
/// records and constructors (`Some(x)`, `P { a: x }`, list cells, maps).
/// Iterative, so a long constructor chain cannot exhaust the host stack.
pub(super) fn has_traced(v: &Value) -> bool {
    let mut stack: Vec<&Value> = vec![v];
    while let Some(v) = stack.pop() {
        match v {
            Value::Traced(_) => return true,
            Value::Array(xs) => stack.extend(xs.iter()),
            Value::Tuple(xs) | Value::Ctor(_, _, xs) => stack.extend(xs.iter()),
            Value::Record(fs) => stack.extend(fs.iter().map(|(_, x)| x)),
            _ => {}
        }
    }
    false
}

fn unravel_ix(mut k: usize, shape: &[usize]) -> Vec<usize> {
    let mut idx = vec![0; shape.len()];
    for a in (0..shape.len()).rev() {
        let d = shape[a].max(1);
        idx[a] = k % d;
        k /= d;
    }
    idx
}

/// The shape of a traced function's argument or result: graph leaves
/// (tensors, and `Float`/`F32` scalars as rank-0 nodes) inside tuples.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ArgTree {
    Leaf { dtype: DType, shape: Vec<usize>, scalar: bool },
    Tuple(Vec<ArgTree>),
}

impl ArgTree {
    /// The leaves, depth first.
    pub(crate) fn leaves(&self, out: &mut Vec<(DType, Vec<usize>, bool)>) {
        match self {
            ArgTree::Leaf { dtype, shape, scalar } => out.push((*dtype, shape.clone(), *scalar)),
            ArgTree::Tuple(ts) => ts.iter().for_each(|t| t.leaves(out)),
        }
    }
}

/// Steps one trace may take before it is reported as an unbounded
/// (non-terminating or exponentially branching) `multi` enumeration.
const TRACE_STEP_BUDGET: u64 = 20_000_000;

/// Record `func(args)` as a [`DiffGraph`] whose inputs are the leaves of
/// `args` (in order) and whose outputs are the leaves of its `ret`-shaped
/// result. Errors are `(code, message)`.
pub(crate) fn trace_call(prog: &Program, func: FnId, name: &str, args: &[ArgTree], ret: &ArgTree) -> Result<DiffGraph, (String, String)> {
    // Runs on the caller's thread (the graph holds `Rc`s): the machine's
    // evaluation stack is explicit, so tracing small kernels needs no big stack.
    {
        let moves = super::machine::Moves::build(prog);
        let mut host = crate::host::CaptureHost::new();
        let mut m = Machine::new(prog, &moves, &mut host);
        // Top-level constants a traced function reads (any failure here
        // surfaces as an uninitialized read only if the trace needs it).
        let _ = m.init_globals();
        m.tracer = Some(Box::new(Tracer::new(name)));
        m.trace_budget = m.stats.steps + TRACE_STEP_BUDGET;
        let mut vals = Vec::with_capacity(args.len());
        let mut k = 0usize;
        for a in args {
            vals.push(m.make_traced_arg(a, &mut k));
        }
        let r = m.call(func, vals);
        let mut tracer = m.tracer.take().expect("tracer");
        let v = match r {
            Ok(v) => v,
            Err(e) => return Err(tracer.error.take().unwrap_or((e.code.clone(), e.message.clone()))),
        };
        let mut outs = Vec::new();
        flatten_traced(&mut tracer.graph, &v, ret, &mut outs)?;
        tracer.graph.set_outputs(&outs).map_err(|e| (e.code().to_string(), e.to_string()))?;
        Ok(tracer.graph)
    }
}

fn flatten_traced(g: &mut DiffGraph, v: &Value, t: &ArgTree, outs: &mut Vec<NodeId>) -> Result<(), (String, String)> {
    let bad = || ("E_AD_UNSUPPORTED".to_string(), "a differentiated function's result must be built from tensors and floats".to_string());
    match t {
        ArgTree::Tuple(ts) => match v {
            Value::Tuple(xs) if xs.len() == ts.len() => {
                for (x, s) in xs.iter().zip(ts) {
                    flatten_traced(g, x, s, outs)?;
                }
                Ok(())
            }
            _ => Err(bad()),
        },
        ArgTree::Leaf { dtype, shape, .. } => {
            let n = match v {
                Value::Traced(n) => Ok(*n),
                Value::Tensor(x) => Ok(g.constant((**x).clone())),
                Value::Float(x) => g.scalar(*dtype, *x),
                Value::F32(x) => g.scalar(*dtype, *x as f64),
                // A kernel's `Int` / `Bool` result (a rank-0 tensor).
                Value::Int(i) if *dtype == DType::I64 => Ok(g.constant(crate::tensor::TensorVal::scalar_i64(DType::I64, *i).map_err(|e| ("E_AD_UNSUPPORTED".to_string(), format!("{e:?}")))?)),
                Value::Bool(b) if *dtype == DType::Bool => g.scalar(DType::Bool, *b as u8 as f64),
                _ => return Err(bad()),
            };
            let id = n.map_err(|e| (e.code().to_string(), e.to_string()))?;
            if g.dtype(id) != *dtype || g.shape(id) != shape.as_slice() {
                return Err((
                    "E_TENSOR_SHAPE".to_string(),
                    format!("traced output has dtype {:?} and shape {:?}, expected {:?} and {:?}", g.dtype(id), g.shape(id), dtype, shape),
                ));
            }
            outs.push(id);
            Ok(())
        }
    }
}

impl<'p, 'h> Machine<'p, 'h> {
    fn make_traced_arg(&mut self, a: &ArgTree, k: &mut usize) -> Value<'p> {
        match a {
            ArgTree::Leaf { dtype, shape, .. } => {
                let n = self.g().input(&format!("x{}", *k), *dtype, shape);
                *k += 1;
                Value::Traced(n)
            }
            ArgTree::Tuple(ts) => {
                let xs: Vec<Value<'p>> = ts.iter().map(|t| self.make_traced_arg(t, k)).collect();
                Value::Tuple(xs.into())
            }
        }
    }

    /// Called once per evaluation step while tracing, before `e` is
    /// evaluated: notes where the trace is, and stops one that goes on for
    /// too long.
    pub(super) fn trace_step(&mut self, e: &IrExpr) -> R<()> {
        if let Some(t) = self.tracer.as_mut() {
            t.at = if let IrExpr::Let { var, .. } = e { Some(*var) } else { None };
        }
        if self.stats.steps > self.trace_budget {
            return Err(self.ad_fail(
                "E_AD_UNBOUNDED_MULTI",
                "the differentiated computation does not finish within the static unrolling budget; a `multi` handler that enumerates an unbounded index set (or recurses) cannot be differentiated exactly".into(),
            ));
        }
        Ok(())
    }
}
