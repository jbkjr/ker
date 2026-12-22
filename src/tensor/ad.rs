//! Compile-time differentiable graph IR and AD (`std::ad`, PLAN_V1.md §3).
//!
//! A [`DiffGraph`] is a typed, shape-checked SSA graph of pure tensor ops that
//! mirrors [`TensorVal`](super::engine::TensorVal): it evaluates on the CPU
//! oracle ([`DiffGraph::eval`]) and lowers to StableHLO MLIR
//! ([`super::stablehlo`]).
//!
//! The AD transforms are graph-to-graph:
//!
//! - [`jvp_graph`]: forward mode. Inputs `primals ++ tangents`, outputs
//!   `primal outs ++ tangent outs`.
//! - [`vjp_graph`]: reverse mode by symbolic transposition. Inputs
//!   `primals ++ output cotangents`, outputs `primal outs ++ input cotangents`.
//! - [`value_and_grad_graph`] / [`grad_graph`]: scalar-loss reverse mode.
//!
//! Because every transform emits a `DiffGraph` built only from differentiable
//! ops, they compose: `grad_graph(&grad_graph(&f, 0)?, 0)?` is the second
//! derivative. Backward rules never multiply by a mask: `select` routes the
//! cotangent with a second `select` against zero (so `0 * inf` can never turn
//! an unselected `inf`/`NaN` into a `NaN`), and every broadcasting binary op
//! reduces its operand gradients with `unbroadcast_to`.
//!
//! Finite `multi` handlers (Council Choice 3, Pareto refinement) are unrolled
//! by [`enumerate_multi`] into [`DiffOp::FiniteEnum`] nodes computing the exact
//! weighted marginal `sum_k w_k * f_k`, differentiable in both the weights and
//! the model parameters. Unbounded or recursive continuations are rejected
//! with `E_AD_UNBOUNDED_MULTI`; an unhandled outer effect on a differentiated
//! path is rejected with `E_AD_OUTER_EFFECT` unless the program states
//! `stop_gradient` explicitly (the REINFORCE pattern) — outer effects are never
//! silently treated as constants.
//!
//! [`validate_exact`] is the `@exact` check: it rejects every op tagged
//! [`DiffOp::is_fast_contraction`] (reassociating reductions and contractions),
//! which is also what `ker audit` reports.

use std::fmt;
use std::rc::Rc;

use super::engine::{
    bmm_prepare, broadcast_shapes, broadcasts_to, conv2d_shape, dot_general_shape, gather_shape, numel, CmpDir, ConvCfg,
    DType, DotDims, SumMode, TensorError, TensorVal,
};

/// A node of a [`DiffGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    Tanh,
    Sin,
    Cos,
    Relu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

/// A fixed-length scan. Inputs are `carries (n_carry) ++ xs (n_xs, each with
/// leading dim length) ++ params`; the body maps `carries ++ x_t ++ params` to
/// the new carries. The node's value is the stacked trajectory of carry
/// `component`, shape `[length + 1] ++ carry shape`: forward scans have
/// `out[0] = init, out[t+1] = f(out[t], x_t)`; reverse scans have
/// `out[length] = init, out[t] = f(out[t+1], x_t)`.
#[derive(Clone, Debug)]
pub struct ScanSpec {
    pub body: Rc<DiffGraph>,
    pub length: usize,
    pub n_carry: usize,
    pub n_xs: usize,
    pub reverse: bool,
    pub component: usize,
}

/// The ops of the differentiable IR. Binary ops, `compare` and `select`
/// broadcast NumPy-style.
#[derive(Clone, Debug)]
pub enum DiffOp {
    Input { index: usize, name: String },
    Const(TensorVal),
    Unary(UnaryOp),
    Binary(BinaryOp),
    Compare(CmpDir),
    /// Inputs `cond, a, b`.
    Select,
    StopGradient,
    Cast(DType),
    Reshape(Vec<usize>),
    /// Result dim `i` is operand dim `perm[i]`.
    Transpose(Vec<usize>),
    Window { starts: Vec<usize>, lens: Vec<usize> },
    Pad { lo: Vec<usize>, hi: Vec<usize> },
    BroadcastTo(Vec<usize>),
    UnbroadcastTo(Vec<usize>),
    Concatenate { axis: usize },
    /// Strict left-to-right sum (bit-exact; rejected inside `@kernel`).
    SumStrict { axes: Vec<usize> },
    /// Explicitly reassociating parallel sum.
    ReduceSum { axes: Vec<usize> },
    RowMaxDetached,
    Softmax { axis: usize },
    /// Inputs `x, gamma, beta`; normalizes the last axis.
    LayerNorm { eps: f64 },
    DotGeneral(DotDims),
    Conv2d(ConvCfg),
    /// Inputs `output cotangent, kernel`.
    Conv2dBackInput { cfg: ConvCfg, input_hw: [usize; 2] },
    /// Inputs `input, output cotangent`.
    Conv2dBackWeight { cfg: ConvCfg, kernel_hw: [usize; 2] },
    /// Inputs `operand, indices`.
    Gather { axis: usize },
    /// Inputs `indices, updates`; adds into zeros of `shape`.
    ScatterAdd { axis: usize, shape: Vec<usize> },
    /// Inputs `base, indices, updates`: `updates` added into `base` at
    /// `indices` along `axis`, in the order of `tensor::scatter_add` (rc2,
    /// Fable H7: `base + scatter_add(zeros, ...)` rounds differently).
    ScatterAddInto { axis: usize },
    /// Exact finite `multi` marginal `sum_k weights[k] * branches[k]`.
    FiniteEnum { weights: NodeId, branches: Vec<NodeId> },
    Scan(ScanSpec),
    /// A value produced by an effect no enclosing handler of the
    /// differentiated region interprets (input: the host's sample).
    OuterEffect { effect: String },
}

impl DiffOp {
    /// Stable op name (used by diagnostics and `ker audit`).
    pub fn name(&self) -> &'static str {
        match self {
            DiffOp::Input { .. } => "input",
            DiffOp::Const(_) => "const",
            DiffOp::Unary(u) => match u {
                UnaryOp::Neg => "neg",
                UnaryOp::Abs => "abs",
                UnaryOp::Exp => "exp",
                UnaryOp::Log => "log",
                UnaryOp::Sqrt => "sqrt",
                UnaryOp::Tanh => "tanh",
                UnaryOp::Sin => "sin",
                UnaryOp::Cos => "cos",
                UnaryOp::Relu => "relu",
            },
            DiffOp::Binary(b) => match b {
                BinaryOp::Add => "add",
                BinaryOp::Sub => "sub",
                BinaryOp::Mul => "mul",
                BinaryOp::Div => "div",
                BinaryOp::Pow => "pow",
            },
            DiffOp::Compare(_) => "compare",
            DiffOp::Select => "select",
            DiffOp::StopGradient => "stop_gradient",
            DiffOp::Cast(_) => "cast",
            DiffOp::Reshape(_) => "reshape",
            DiffOp::Transpose(_) => "transpose",
            DiffOp::Window { .. } => "window",
            DiffOp::Pad { .. } => "pad",
            DiffOp::BroadcastTo(_) => "broadcast_to",
            DiffOp::UnbroadcastTo(_) => "unbroadcast_to",
            DiffOp::Concatenate { .. } => "concatenate",
            DiffOp::SumStrict { .. } => "sum",
            DiffOp::ReduceSum { .. } => "reduce_sum",
            DiffOp::RowMaxDetached => "row_max_detached",
            DiffOp::Softmax { .. } => "softmax",
            DiffOp::LayerNorm { .. } => "layernorm",
            DiffOp::DotGeneral(_) => "dot_general",
            DiffOp::Conv2d(_) => "conv2d",
            DiffOp::Conv2dBackInput { .. } => "conv2d_backward_input",
            DiffOp::Conv2dBackWeight { .. } => "conv2d_backward_weight",
            DiffOp::Gather { .. } => "gather",
            DiffOp::ScatterAdd { .. } => "scatter_add",
            DiffOp::ScatterAddInto { .. } => "scatter_add_into",
            DiffOp::FiniteEnum { .. } => "finite_enum",
            DiffOp::Scan(_) => "scan",
            DiffOp::OuterEffect { .. } => "outer_effect",
        }
    }

    /// Whether a backend may reassociate this op's floating-point additions
    /// (parallel reductions, BLAS/StableHLO contractions, scatter-add with
    /// duplicate indices, and the reductions inside softmax/layernorm). The
    /// CPU oracle evaluates them in a fixed order, but `@exact` code and
    /// `ker audit` must treat their rounding as unspecified.
    pub fn is_fast_contraction(&self) -> bool {
        matches!(
            self,
            DiffOp::ReduceSum { .. }
                | DiffOp::UnbroadcastTo(_)
                | DiffOp::DotGeneral(_)
                | DiffOp::Conv2d(_)
                | DiffOp::Conv2dBackInput { .. }
                | DiffOp::Conv2dBackWeight { .. }
                | DiffOp::ScatterAdd { .. }
                | DiffOp::ScatterAddInto { .. }
                | DiffOp::Softmax { .. }
                | DiffOp::LayerNorm { .. }
        )
    }

    /// Positions of the inputs a derivative flows through (before the float
    /// dtype filter).
    fn diff_positions(&self, n_inputs: usize) -> Vec<usize> {
        match self {
            DiffOp::Input { .. } | DiffOp::Const(_) | DiffOp::Compare(_) | DiffOp::RowMaxDetached | DiffOp::StopGradient | DiffOp::OuterEffect { .. } => vec![],
            DiffOp::Select => vec![1, 2],
            DiffOp::Gather { .. } => vec![0],
            DiffOp::ScatterAdd { .. } => vec![1],
            DiffOp::ScatterAddInto { .. } => vec![0, 2],
            _ => (0..n_inputs).collect(),
        }
    }
}

/// A node: op, operand nodes, static shape and dtype.
#[derive(Clone, Debug)]
pub struct Node {
    pub op: DiffOp,
    pub inputs: Vec<NodeId>,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

/// Errors of graph construction, evaluation and differentiation.
#[derive(Clone, Debug, PartialEq)]
pub enum AdError {
    Tensor(TensorError),
    Graph(String),
    UnboundedMulti(String),
    OuterEffect(String),
    NotScalar(String),
}

impl AdError {
    pub fn code(&self) -> &'static str {
        match self {
            AdError::Tensor(e) => e.code(),
            AdError::Graph(_) => "E_AD_GRAPH",
            AdError::UnboundedMulti(_) => "E_AD_UNBOUNDED_MULTI",
            AdError::OuterEffect(_) => "E_AD_OUTER_EFFECT",
            AdError::NotScalar(_) => "E_AD_NOT_SCALAR",
        }
    }
}

impl fmt::Display for AdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AdError::Tensor(e) => write!(f, "{}", e),
            AdError::Graph(m) | AdError::UnboundedMulti(m) | AdError::OuterEffect(m) | AdError::NotScalar(m) => {
                write!(f, "{}: {}", self.code(), m)
            }
        }
    }
}

impl std::error::Error for AdError {}

impl From<TensorError> for AdError {
    fn from(e: TensorError) -> Self {
        AdError::Tensor(e)
    }
}

type AResult<T> = Result<T, AdError>;

fn gerr<T>(msg: String) -> AResult<T> {
    Err(AdError::Graph(msg))
}

/// `@exact` violation: a fast (reassociating) contraction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExactError {
    FastContraction { graph: String, node: NodeId, op: &'static str },
}

impl ExactError {
    pub fn code(&self) -> &'static str {
        "E_EXACT_FAST_CONTRACTION"
    }
}

impl fmt::Display for ExactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ExactError::FastContraction { graph, node, op } = self;
        write!(
            f,
            "{}: `{}` (node {} of `{}`) may reassociate floating-point additions; `@exact` code must use strict `sum` or `scan`",
            self.code(),
            op,
            node.0,
            graph
        )
    }
}

impl std::error::Error for ExactError {}

/// A typed, shape-checked differentiable graph.
#[derive(Clone, Debug)]
pub struct DiffGraph {
    pub name: String,
    nodes: Vec<Node>,
    inputs: Vec<NodeId>,
    outputs: Vec<NodeId>,
}

fn sorted_axes(axes: &[usize], rank: usize, what: &str) -> AResult<Vec<usize>> {
    let mut v = axes.to_vec();
    v.sort_unstable();
    if v.windows(2).any(|w| w[0] == w[1]) || v.iter().any(|&a| a >= rank) {
        return gerr(format!("{}: invalid or repeated axes {:?} for rank {}", what, axes, rank));
    }
    Ok(v)
}

fn removed_axes(shape: &[usize], axes: &[usize]) -> Vec<usize> {
    shape.iter().enumerate().filter(|(i, _)| !axes.contains(i)).map(|(_, &d)| d).collect()
}

fn keepdims(shape: &[usize], axes: &[usize]) -> Vec<usize> {
    shape.iter().enumerate().map(|(i, &d)| if axes.contains(&i) { 1 } else { d }).collect()
}

impl DiffGraph {
    pub fn new(name: &str) -> Self {
        DiffGraph { name: name.to_string(), nodes: Vec::new(), inputs: Vec::new(), outputs: Vec::new() }
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.0]
    }

    pub fn inputs(&self) -> &[NodeId] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[NodeId] {
        &self.outputs
    }

    pub fn shape(&self, id: NodeId) -> &[usize] {
        &self.nodes[id.0].shape
    }

    pub fn dtype(&self, id: NodeId) -> DType {
        self.nodes[id.0].dtype
    }

    pub fn set_outputs(&mut self, outs: &[NodeId]) -> AResult<()> {
        for &o in outs {
            self.check(o)?;
        }
        self.outputs = outs.to_vec();
        Ok(())
    }

    fn check(&self, id: NodeId) -> AResult<()> {
        if id.0 >= self.nodes.len() {
            return gerr(format!("node {} is not in graph `{}`", id.0, self.name));
        }
        Ok(())
    }

    fn push(&mut self, op: DiffOp, inputs: Vec<NodeId>, shape: Vec<usize>, dtype: DType) -> NodeId {
        self.nodes.push(Node { op, inputs, shape, dtype });
        NodeId(self.nodes.len() - 1)
    }

    fn float(&self, id: NodeId, what: &str) -> AResult<()> {
        self.check(id)?;
        if !self.dtype(id).is_float() {
            return gerr(format!("{} needs a float operand, got {}", what, self.dtype(id)));
        }
        Ok(())
    }

    fn numeric(&self, id: NodeId, what: &str) -> AResult<()> {
        self.check(id)?;
        if self.dtype(id) == DType::Bool {
            return gerr(format!("{} is not defined on Bool", what));
        }
        Ok(())
    }

    fn same_dtype(&self, a: NodeId, b: NodeId, what: &str) -> AResult<()> {
        self.check(a)?;
        self.check(b)?;
        if self.dtype(a) != self.dtype(b) {
            return gerr(format!("{}: dtype {} vs {}", what, self.dtype(a), self.dtype(b)));
        }
        Ok(())
    }

    // -- leaves -----------------------------------------------------------

    /// Declare the next positional input.
    pub fn input(&mut self, name: &str, dtype: DType, shape: &[usize]) -> NodeId {
        let index = self.inputs.len();
        let id = self.push(DiffOp::Input { index, name: name.to_string() }, vec![], shape.to_vec(), dtype);
        self.inputs.push(id);
        id
    }

    pub fn constant(&mut self, t: TensorVal) -> NodeId {
        let (shape, dtype) = (t.shape().to_vec(), t.dtype());
        self.push(DiffOp::Const(t), vec![], shape, dtype)
    }

    pub fn full(&mut self, dtype: DType, shape: &[usize], x: f64) -> AResult<NodeId> {
        Ok(self.constant(TensorVal::full(dtype, shape, x)?))
    }

    pub fn scalar(&mut self, dtype: DType, x: f64) -> AResult<NodeId> {
        self.full(dtype, &[], x)
    }

    pub fn zeros_like(&mut self, id: NodeId) -> AResult<NodeId> {
        self.check(id)?;
        let (dt, sh) = (self.dtype(id), self.shape(id).to_vec());
        self.full(dt, &sh, 0.0)
    }

    // -- elementwise ------------------------------------------------------

    pub fn unary(&mut self, op: UnaryOp, x: NodeId) -> AResult<NodeId> {
        match op {
            UnaryOp::Neg | UnaryOp::Abs | UnaryOp::Relu => self.numeric(x, "unary op")?,
            _ => self.float(x, DiffOp::Unary(op).name())?,
        }
        let (sh, dt) = (self.shape(x).to_vec(), self.dtype(x));
        Ok(self.push(DiffOp::Unary(op), vec![x], sh, dt))
    }

    pub fn neg(&mut self, x: NodeId) -> AResult<NodeId> {
        self.unary(UnaryOp::Neg, x)
    }
    pub fn abs(&mut self, x: NodeId) -> AResult<NodeId> {
        self.unary(UnaryOp::Abs, x)
    }
    pub fn exp(&mut self, x: NodeId) -> AResult<NodeId> {
        self.unary(UnaryOp::Exp, x)
    }
    pub fn log(&mut self, x: NodeId) -> AResult<NodeId> {
        self.unary(UnaryOp::Log, x)
    }
    pub fn sqrt(&mut self, x: NodeId) -> AResult<NodeId> {
        self.unary(UnaryOp::Sqrt, x)
    }
    pub fn tanh(&mut self, x: NodeId) -> AResult<NodeId> {
        self.unary(UnaryOp::Tanh, x)
    }
    pub fn sin(&mut self, x: NodeId) -> AResult<NodeId> {
        self.unary(UnaryOp::Sin, x)
    }
    pub fn cos(&mut self, x: NodeId) -> AResult<NodeId> {
        self.unary(UnaryOp::Cos, x)
    }
    pub fn relu(&mut self, x: NodeId) -> AResult<NodeId> {
        self.unary(UnaryOp::Relu, x)
    }

    pub fn binary(&mut self, op: BinaryOp, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.same_dtype(a, b, DiffOp::Binary(op).name())?;
        self.numeric(a, DiffOp::Binary(op).name())?;
        let sh = broadcast_shapes(self.shape(a), self.shape(b))?;
        let dt = self.dtype(a);
        Ok(self.push(DiffOp::Binary(op), vec![a, b], sh, dt))
    }

    pub fn add(&mut self, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.binary(BinaryOp::Add, a, b)
    }
    pub fn sub(&mut self, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.binary(BinaryOp::Sub, a, b)
    }
    pub fn mul(&mut self, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.binary(BinaryOp::Mul, a, b)
    }
    pub fn div(&mut self, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.binary(BinaryOp::Div, a, b)
    }
    pub fn pow(&mut self, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.binary(BinaryOp::Pow, a, b)
    }

    pub fn compare(&mut self, dir: CmpDir, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.same_dtype(a, b, "compare")?;
        let sh = broadcast_shapes(self.shape(a), self.shape(b))?;
        Ok(self.push(DiffOp::Compare(dir), vec![a, b], sh, DType::Bool))
    }

    pub fn lt(&mut self, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.compare(CmpDir::Lt, a, b)
    }
    pub fn le(&mut self, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.compare(CmpDir::Le, a, b)
    }
    pub fn gt(&mut self, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.compare(CmpDir::Gt, a, b)
    }
    pub fn ge(&mut self, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.compare(CmpDir::Ge, a, b)
    }
    pub fn eq(&mut self, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.compare(CmpDir::Eq, a, b)
    }

    pub fn select(&mut self, cond: NodeId, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.check(cond)?;
        self.same_dtype(a, b, "select")?;
        if self.dtype(cond) != DType::Bool {
            return gerr(format!("select condition must be Bool, got {}", self.dtype(cond)));
        }
        let sh = broadcast_shapes(&broadcast_shapes(self.shape(cond), self.shape(a))?, self.shape(b))?;
        let dt = self.dtype(a);
        Ok(self.push(DiffOp::Select, vec![cond, a, b], sh, dt))
    }

    /// Identity on values, zero on tangents and cotangents.
    pub fn stop_gradient(&mut self, x: NodeId) -> AResult<NodeId> {
        self.check(x)?;
        let (sh, dt) = (self.shape(x).to_vec(), self.dtype(x));
        Ok(self.push(DiffOp::StopGradient, vec![x], sh, dt))
    }

    pub fn cast(&mut self, x: NodeId, dtype: DType) -> AResult<NodeId> {
        self.check(x)?;
        let sh = self.shape(x).to_vec();
        Ok(self.push(DiffOp::Cast(dtype), vec![x], sh, dtype))
    }

    // -- shape ops --------------------------------------------------------

    pub fn reshape(&mut self, x: NodeId, shape: &[usize]) -> AResult<NodeId> {
        self.check(x)?;
        if numel(shape)? != numel(self.shape(x))? {
            return gerr(format!("reshape {:?} -> {:?} changes the element count", self.shape(x), shape));
        }
        let dt = self.dtype(x);
        Ok(self.push(DiffOp::Reshape(shape.to_vec()), vec![x], shape.to_vec(), dt))
    }

    pub fn transpose(&mut self, x: NodeId, perm: &[usize]) -> AResult<NodeId> {
        self.check(x)?;
        let r = self.shape(x).len();
        let mut seen = vec![false; r];
        if perm.len() != r || perm.iter().any(|&p| p >= r || std::mem::replace(&mut seen[p], true)) {
            return gerr(format!("transpose: {:?} is not a permutation of rank {}", perm, r));
        }
        let sh: Vec<usize> = perm.iter().map(|&p| self.shape(x)[p]).collect();
        let dt = self.dtype(x);
        Ok(self.push(DiffOp::Transpose(perm.to_vec()), vec![x], sh, dt))
    }

    pub fn window(&mut self, x: NodeId, starts: &[usize], lens: &[usize]) -> AResult<NodeId> {
        self.check(x)?;
        let s = self.shape(x);
        if starts.len() != s.len() || lens.len() != s.len() || (0..s.len()).any(|a| starts[a].checked_add(lens[a]).map_or(true, |e| e > s[a])) {
            return gerr(format!("window {:?}+{:?} out of bounds for {:?}", starts, lens, s));
        }
        let dt = self.dtype(x);
        Ok(self.push(DiffOp::Window { starts: starts.to_vec(), lens: lens.to_vec() }, vec![x], lens.to_vec(), dt))
    }

    pub fn slice(&mut self, x: NodeId, starts: &[usize], limits: &[usize]) -> AResult<NodeId> {
        if starts.len() != limits.len() || starts.iter().zip(limits).any(|(s, l)| l < s) {
            return gerr("slice: limits must be >= starts".into());
        }
        let lens: Vec<usize> = starts.iter().zip(limits).map(|(s, l)| l - s).collect();
        self.window(x, starts, &lens)
    }

    pub fn pad(&mut self, x: NodeId, lo: &[usize], hi: &[usize]) -> AResult<NodeId> {
        self.check(x)?;
        let s = self.shape(x).to_vec();
        if lo.len() != s.len() || hi.len() != s.len() {
            return gerr("pad: rank mismatch".into());
        }
        let sh: Vec<usize> = (0..s.len()).map(|a| s[a] + lo[a] + hi[a]).collect();
        numel(&sh)?;
        let dt = self.dtype(x);
        Ok(self.push(DiffOp::Pad { lo: lo.to_vec(), hi: hi.to_vec() }, vec![x], sh, dt))
    }

    pub fn broadcast_to(&mut self, x: NodeId, shape: &[usize]) -> AResult<NodeId> {
        self.check(x)?;
        if !broadcasts_to(self.shape(x), shape) {
            return gerr(format!("cannot broadcast {:?} to {:?}", self.shape(x), shape));
        }
        numel(shape)?;
        let dt = self.dtype(x);
        Ok(self.push(DiffOp::BroadcastTo(shape.to_vec()), vec![x], shape.to_vec(), dt))
    }

    pub fn unbroadcast_to(&mut self, x: NodeId, shape: &[usize]) -> AResult<NodeId> {
        self.check(x)?;
        if !broadcasts_to(shape, self.shape(x)) {
            return gerr(format!("cannot unbroadcast {:?} to {:?}", self.shape(x), shape));
        }
        let dt = self.dtype(x);
        Ok(self.push(DiffOp::UnbroadcastTo(shape.to_vec()), vec![x], shape.to_vec(), dt))
    }

    fn bc(&mut self, x: NodeId, shape: &[usize]) -> AResult<NodeId> {
        if self.shape(x) == shape {
            Ok(x)
        } else {
            self.broadcast_to(x, shape)
        }
    }

    fn ub(&mut self, x: NodeId, shape: &[usize]) -> AResult<NodeId> {
        if self.shape(x) == shape {
            Ok(x)
        } else {
            self.unbroadcast_to(x, shape)
        }
    }

    pub fn concatenate(&mut self, parts: &[NodeId], axis: usize) -> AResult<NodeId> {
        let first = *parts.first().ok_or_else(|| AdError::Graph("concatenate needs at least one operand".into()))?;
        self.check(first)?;
        let base = self.shape(first).to_vec();
        if axis >= base.len() {
            return gerr(format!("concatenate: axis {} out of range for rank {}", axis, base.len()));
        }
        let mut total = 0;
        for &p in parts {
            self.same_dtype(first, p, "concatenate")?;
            let s = self.shape(p);
            if s.len() != base.len() || (0..s.len()).any(|a| a != axis && s[a] != base[a]) {
                return gerr(format!("concatenate: {:?} incompatible with {:?}", s, base));
            }
            total += s[axis];
        }
        let mut sh = base;
        sh[axis] = total;
        let dt = self.dtype(first);
        Ok(self.push(DiffOp::Concatenate { axis }, parts.to_vec(), sh, dt))
    }

    // -- reductions -------------------------------------------------------

    fn sum_op(&mut self, x: NodeId, axes: &[usize], strict: bool) -> AResult<NodeId> {
        self.numeric(x, "sum")?;
        let ax = sorted_axes(axes, self.shape(x).len(), "sum")?;
        let sh = removed_axes(self.shape(x), &ax);
        let dt = self.dtype(x);
        let op = if strict { DiffOp::SumStrict { axes: ax } } else { DiffOp::ReduceSum { axes: ax } };
        Ok(self.push(op, vec![x], sh, dt))
    }

    /// Strict left-to-right sum over `axes` (rejected in `@kernel`).
    pub fn sum_strict(&mut self, x: NodeId, axes: &[usize]) -> AResult<NodeId> {
        self.sum_op(x, axes, true)
    }

    pub fn sum_strict_all(&mut self, x: NodeId) -> AResult<NodeId> {
        self.check(x)?;
        let axes: Vec<usize> = (0..self.shape(x).len()).collect();
        self.sum_strict(x, &axes)
    }

    /// Explicitly reassociating parallel sum over `axes`.
    pub fn reduce_sum(&mut self, x: NodeId, axes: &[usize]) -> AResult<NodeId> {
        self.sum_op(x, axes, false)
    }

    pub fn reduce_sum_all(&mut self, x: NodeId) -> AResult<NodeId> {
        self.check(x)?;
        let axes: Vec<usize> = (0..self.shape(x).len()).collect();
        self.reduce_sum(x, &axes)
    }

    /// Mean over `axes` keeping them as size-1 dims (parallel sum).
    pub fn mean_keep(&mut self, x: NodeId, axes: &[usize]) -> AResult<NodeId> {
        let s = self.reduce_sum(x, axes)?;
        let keep = keepdims(self.shape(x), axes);
        let s = self.reshape(s, &keep)?;
        let n: usize = axes.iter().map(|&a| self.shape(x)[a]).product();
        let dn = self.scalar(self.dtype(x), n as f64)?;
        self.div(s, dn)
    }

    pub fn row_max_detached(&mut self, x: NodeId) -> AResult<NodeId> {
        self.float(x, "row_max_detached")?;
        if self.shape(x).len() != 2 {
            return gerr("row_max_detached needs a matrix".into());
        }
        Ok(self.push(DiffOp::RowMaxDetached, vec![x], self.shape(x).to_vec(), self.dtype(x)))
    }

    pub fn softmax(&mut self, x: NodeId, axis: usize) -> AResult<NodeId> {
        self.float(x, "softmax")?;
        if axis >= self.shape(x).len() {
            return gerr(format!("softmax axis {} out of range", axis));
        }
        let (sh, dt) = (self.shape(x).to_vec(), self.dtype(x));
        Ok(self.push(DiffOp::Softmax { axis }, vec![x], sh, dt))
    }

    /// Layer norm over the last axis with affine `gamma`, `beta` of shape `[D]`.
    pub fn layernorm(&mut self, x: NodeId, gamma: NodeId, beta: NodeId, eps: f64) -> AResult<NodeId> {
        self.float(x, "layernorm")?;
        self.same_dtype(x, gamma, "layernorm")?;
        self.same_dtype(x, beta, "layernorm")?;
        let sh = self.shape(x).to_vec();
        let Some(&d) = sh.last() else { return gerr("layernorm needs rank >= 1".into()) };
        if self.shape(gamma) != [d] || self.shape(beta) != [d] {
            return gerr(format!("layernorm gamma/beta must have shape [{}]", d));
        }
        let dt = self.dtype(x);
        // Put the casts in the graph so the primal, JVP and VJP (including
        // affine terms and their reductions) all use the same wide math.
        let compute = dt.layernorm_compute();
        if compute != dt {
            let x = self.cast(x, compute)?;
            let gamma = self.cast(gamma, compute)?;
            let beta = self.cast(beta, compute)?;
            let eps = dt.round(eps);
            let y = if dt == DType::BF16 && !sh.contains(&0) {
                self.bf16_layernorm(x, gamma, beta, eps)?
            } else {
                self.push(DiffOp::LayerNorm { eps }, vec![x, gamma, beta], sh, compute)
            };
            return self.cast(y, dt);
        }
        Ok(self.push(DiffOp::LayerNorm { eps }, vec![x, gamma, beta], sh, dt))
    }

    /// BF16 shares F32's exponent range. Rescale extreme rows before
    /// squaring and adjust epsilon by the square of the same factor.
    /// The shift and scale are detached: they only change coordinates.
    fn bf16_layernorm(&mut self, x: NodeId, gamma: NodeId, beta: NodeId, eps: f64) -> AResult<NodeId> {
        use super::engine::{LN_BIG, LN_SCALE};
        let sh = self.shape(x).to_vec();
        let last = sh.len() - 1;
        let matrix = self.reshape(x, &[numel(&sh[..last])?, sh[last]])?;
        let max = self.row_max_detached(matrix)?;
        let neg = self.neg(matrix)?;
        let neg_min = self.row_max_detached(neg)?;
        let min = self.neg(neg_min)?;
        let positive = self.gt(max, neg_min)?;
        let peak = self.select(positive, max, neg_min)?;
        let big = self.scalar(DType::F32, LN_BIG)?;
        let large = self.gt(peak, big)?;
        // Shift large constant rows to zero instead: scaling would lose
        // epsilon, yet their derivative depends entirely on epsilon.
        let same = self.eq(max, min)?;
        let zero = self.scalar(DType::F32, 0.0)?;
        let shift = self.select(same, max, zero)?;
        let shift = self.select(large, shift, zero)?;
        let shifted = self.sub(matrix, shift)?;
        let one = self.scalar(DType::F32, 1.0)?;
        let high = self.scalar(DType::F32, LN_SCALE)?;
        let high = self.select(same, one, high)?;
        let mut scale = self.select(large, high, one)?;
        if eps.abs() < 1.0 / (LN_BIG * LN_BIG) {
            let threshold = self.scalar(DType::F32, 1.0 / LN_BIG)?;
            let small = self.lt(peak, threshold)?;
            let low = self.scalar(DType::F32, 1.0 / LN_SCALE)?;
            scale = self.select(small, low, scale)?;
        }
        let scaled = self.div(shifted, scale)?;
        let mu = self.mean_keep(scaled, &[1])?;
        let xc = self.sub(scaled, mu)?;
        let sq = self.mul(xc, xc)?;
        let var = self.mean_keep(sq, &[1])?;
        let eps = self.scalar(DType::F32, eps)?;
        let eps = self.div(eps, scale)?;
        let eps = self.div(eps, scale)?;
        let ve = self.add(var, eps)?;
        let den = self.sqrt(ve)?;
        let norm = self.div(xc, den)?;
        let affine = self.mul(norm, gamma)?;
        let y = self.add(affine, beta)?;
        self.reshape(y, &sh)
    }

    // -- contractions -----------------------------------------------------

    pub fn dot_general(&mut self, a: NodeId, b: NodeId, dims: DotDims) -> AResult<NodeId> {
        self.same_dtype(a, b, "dot_general")?;
        self.numeric(a, "dot_general")?;
        let sh = dot_general_shape(self.shape(a), self.shape(b), &dims)?;
        let dt = self.dtype(a);
        Ok(self.push(DiffOp::DotGeneral(dims), vec![a, b], sh, dt))
    }

    pub fn matmul(&mut self, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.check(a)?;
        self.check(b)?;
        if self.shape(a).len() != 2 || self.shape(b).len() != 2 {
            return gerr("matmul expects rank-2 operands".into());
        }
        self.dot_general(a, b, DotDims::matmul())
    }

    pub fn dot(&mut self, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.check(a)?;
        self.check(b)?;
        if self.shape(a).len() != 1 || self.shape(b).len() != 1 {
            return gerr("dot expects rank-1 operands".into());
        }
        self.dot_general(a, b, DotDims { lhs_contract: vec![0], rhs_contract: vec![0], ..DotDims::default() })
    }

    /// Batched matmul with NumPy-broadcast batch dims (broadcasts first).
    pub fn bmm(&mut self, a: NodeId, b: NodeId) -> AResult<NodeId> {
        self.check(a)?;
        self.check(b)?;
        let (sa, sb, dims) = bmm_prepare(self.shape(a), self.shape(b))?;
        let a2 = self.bc(a, &sa)?;
        let b2 = self.bc(b, &sb)?;
        self.dot_general(a2, b2, dims)
    }

    /// NCHW x OIHW convolution; an optional `[C_out]` bias is broadcast-added.
    pub fn conv2d(&mut self, x: NodeId, w: NodeId, bias: Option<NodeId>, cfg: ConvCfg) -> AResult<NodeId> {
        self.same_dtype(x, w, "conv2d")?;
        self.numeric(x, "conv2d")?;
        let sh = conv2d_shape(self.shape(x), self.shape(w), &cfg)?;
        let dt = self.dtype(x);
        let y = self.push(DiffOp::Conv2d(cfg), vec![x, w], sh.clone(), dt);
        match bias {
            None => Ok(y),
            Some(b) => {
                self.same_dtype(x, b, "conv2d bias")?;
                if self.shape(b) != [sh[1]] {
                    return gerr(format!("conv2d bias must have shape [{}]", sh[1]));
                }
                let b4 = self.reshape(b, &[sh[1], 1, 1])?;
                self.add(y, b4)
            }
        }
    }

    pub fn conv2d_backward_input(&mut self, gy: NodeId, w: NodeId, cfg: ConvCfg, input_hw: [usize; 2]) -> AResult<NodeId> {
        self.same_dtype(gy, w, "conv2d_backward_input")?;
        let (gs, ws) = (self.shape(gy).to_vec(), self.shape(w).to_vec());
        if gs.len() != 4 || ws.len() != 4 {
            return gerr("conv2d_backward_input expects rank-4 operands".into());
        }
        let xs = vec![gs[0], ws[1], input_hw[0], input_hw[1]];
        if conv2d_shape(&xs, &ws, &cfg)? != gs {
            return gerr(format!("conv2d_backward_input: cotangent {:?} does not match input {:?}", gs, xs));
        }
        let dt = self.dtype(gy);
        Ok(self.push(DiffOp::Conv2dBackInput { cfg, input_hw }, vec![gy, w], xs, dt))
    }

    pub fn conv2d_backward_weight(&mut self, x: NodeId, gy: NodeId, cfg: ConvCfg, kernel_hw: [usize; 2]) -> AResult<NodeId> {
        self.same_dtype(x, gy, "conv2d_backward_weight")?;
        let (xs, gs) = (self.shape(x).to_vec(), self.shape(gy).to_vec());
        if xs.len() != 4 || gs.len() != 4 {
            return gerr("conv2d_backward_weight expects rank-4 operands".into());
        }
        let ws = vec![gs[1], xs[1], kernel_hw[0], kernel_hw[1]];
        if conv2d_shape(&xs, &ws, &cfg)? != gs {
            return gerr(format!("conv2d_backward_weight: cotangent {:?} does not match kernel {:?}", gs, ws));
        }
        let dt = self.dtype(x);
        Ok(self.push(DiffOp::Conv2dBackWeight { cfg, kernel_hw }, vec![x, gy], ws, dt))
    }

    fn index_operand(&self, idx: NodeId) -> AResult<()> {
        self.check(idx)?;
        if !self.dtype(idx).is_int() {
            return gerr(format!("indices must be I64 or I32, got {}", self.dtype(idx)));
        }
        Ok(())
    }

    /// Bounds-checked `take` along `axis` (out-of-range is an error, never a clamp).
    pub fn gather(&mut self, x: NodeId, idx: NodeId, axis: usize) -> AResult<NodeId> {
        self.check(x)?;
        self.index_operand(idx)?;
        let sh = gather_shape(self.shape(x), self.shape(idx), axis)?;
        let dt = self.dtype(x);
        Ok(self.push(DiffOp::Gather { axis }, vec![x, idx], sh, dt))
    }

    /// Zeros of `shape` plus `updates` scattered (added) at `idx` along `axis`.
    pub fn scatter_add(&mut self, idx: NodeId, updates: NodeId, axis: usize, shape: &[usize]) -> AResult<NodeId> {
        self.index_operand(idx)?;
        self.numeric(updates, "scatter_add")?;
        if gather_shape(shape, self.shape(idx), axis)? != self.shape(updates) {
            return gerr(format!("scatter_add: updates {:?} do not match shape {:?} along axis {}", self.shape(updates), shape, axis));
        }
        let dt = self.dtype(updates);
        Ok(self.push(DiffOp::ScatterAdd { axis, shape: shape.to_vec() }, vec![idx, updates], shape.to_vec(), dt))
    }

    /// `base` plus `updates` scattered (added) at `idx` along `axis`, in the
    /// order `tensor::scatter_add` adds them (bit-identical to the primal).
    pub fn scatter_add_into(&mut self, base: NodeId, idx: NodeId, updates: NodeId, axis: usize) -> AResult<NodeId> {
        self.numeric(base, "scatter_add")?;
        self.index_operand(idx)?;
        self.same_dtype(base, updates, "scatter_add")?;
        let shape = self.shape(base).to_vec();
        if axis >= shape.len() {
            return gerr(format!("scatter_add: axis {} out of range for rank {}", axis, shape.len()));
        }
        if gather_shape(&shape, self.shape(idx), axis)? != self.shape(updates) {
            return gerr(format!("scatter_add: updates {:?} do not match shape {:?} along axis {}", self.shape(updates), shape, axis));
        }
        let dt = self.dtype(base);
        Ok(self.push(DiffOp::ScatterAddInto { axis }, vec![base, idx, updates], shape, dt))
    }

    /// Exact finite marginal `sum_k weights[k] * branches[k]` (weights `[K]`).
    pub fn finite_enum(&mut self, weights: NodeId, branches: &[NodeId]) -> AResult<NodeId> {
        self.float(weights, "finite_enum weights")?;
        if self.shape(weights) != [branches.len()] || branches.is_empty() {
            return gerr(format!("finite_enum: weights {:?} need one entry per branch ({})", self.shape(weights), branches.len()));
        }
        let sh = self.shape(branches[0]).to_vec();
        for &b in branches {
            self.same_dtype(weights, b, "finite_enum")?;
            if self.shape(b) != sh.as_slice() {
                return gerr(format!("finite_enum: branch shapes differ ({:?} vs {:?})", self.shape(b), sh));
            }
        }
        let dt = self.dtype(weights);
        let mut ins = vec![weights];
        ins.extend_from_slice(branches);
        Ok(self.push(DiffOp::FiniteEnum { weights, branches: branches.to_vec() }, ins, sh, dt))
    }

    /// A fixed-length scan (see [`ScanSpec`]).
    #[allow(clippy::too_many_arguments)]
    pub fn scan(
        &mut self,
        body: Rc<DiffGraph>,
        carries: &[NodeId],
        xs: &[NodeId],
        params: &[NodeId],
        length: usize,
        reverse: bool,
        component: usize,
    ) -> AResult<NodeId> {
        let (nc, nx, np) = (carries.len(), xs.len(), params.len());
        if body.inputs.len() != nc + nx + np || body.outputs.len() != nc || component >= nc {
            return gerr(format!(
                "scan: body `{}` has {} inputs / {} outputs for {} carries, {} xs, {} params (component {})",
                body.name,
                body.inputs.len(),
                body.outputs.len(),
                nc,
                nx,
                np,
                component
            ));
        }
        let bin = |k: usize| body.node(body.inputs[k]);
        for (i, &c) in carries.iter().enumerate() {
            self.check(c)?;
            let out = body.node(body.outputs[i]);
            if bin(i).shape != self.shape(c) || bin(i).dtype != self.dtype(c) || out.shape != self.shape(c) || out.dtype != self.dtype(c) {
                return gerr(format!("scan: carry {} type does not match the body", i));
            }
        }
        for (k, &x) in xs.iter().enumerate() {
            self.check(x)?;
            let s = self.shape(x);
            if s.first() != Some(&length) || bin(nc + k).shape != s[1..] || bin(nc + k).dtype != self.dtype(x) {
                return gerr(format!("scan: xs {} has shape {:?}, needs [{}] ++ {:?}", k, s, length, bin(nc + k).shape));
            }
        }
        for (j, &p) in params.iter().enumerate() {
            self.check(p)?;
            if bin(nc + nx + j).shape != self.shape(p) || bin(nc + nx + j).dtype != self.dtype(p) {
                return gerr(format!("scan: param {} type does not match the body", j));
            }
        }
        let mut sh = vec![length + 1];
        sh.extend_from_slice(self.shape(carries[component]));
        numel(&sh)?;
        let dt = self.dtype(carries[component]);
        let mut ins = carries.to_vec();
        ins.extend_from_slice(xs);
        ins.extend_from_slice(params);
        let spec = ScanSpec { body, length, n_carry: nc, n_xs: nx, reverse, component };
        Ok(self.push(DiffOp::Scan(spec), ins, sh, dt))
    }

    /// The value of an effect performed outside every enclosing handler of the
    /// differentiated region; `sample` is what the host returned.
    pub fn outer_effect(&mut self, effect: &str, sample: NodeId) -> AResult<NodeId> {
        self.check(sample)?;
        let (sh, dt) = (self.shape(sample).to_vec(), self.dtype(sample));
        Ok(self.push(DiffOp::OuterEffect { effect: effect.to_string() }, vec![sample], sh, dt))
    }

    // -- analysis ---------------------------------------------------------

    /// Nodes the outputs depend on.
    pub fn live(&self) -> Vec<bool> {
        let mut live = vec![false; self.nodes.len()];
        for o in &self.outputs {
            live[o.0] = true;
        }
        for id in (0..self.nodes.len()).rev() {
            if live[id] {
                for i in &self.nodes[id].inputs {
                    live[i.0] = true;
                }
            }
        }
        live
    }

    fn diff_edges(&self, id: usize) -> impl Iterator<Item = (usize, NodeId)> + '_ {
        let n = &self.nodes[id];
        let float = n.dtype.is_float();
        n.op
            .diff_positions(n.inputs.len())
            .into_iter()
            .map(move |k| (k, n.inputs[k]))
            .filter(move |(_, i)| float && self.nodes[i.0].dtype.is_float())
    }

    /// Nodes whose value depends differentiably on a float input.
    fn forward_active(&self) -> Vec<bool> {
        let mut act = vec![false; self.nodes.len()];
        for id in 0..self.nodes.len() {
            act[id] = match self.nodes[id].op {
                DiffOp::Input { .. } => self.nodes[id].dtype.is_float(),
                _ => self.diff_edges(id).any(|(_, i)| act[i.0]),
            };
        }
        act
    }

    /// Reject an outer effect that reaches a differentiated output through a
    /// differentiable path (no `stop_gradient` in between).
    fn check_outer_effects(&self) -> AResult<()> {
        let mut reach = vec![false; self.nodes.len()];
        for o in &self.outputs {
            reach[o.0] = self.nodes[o.0].dtype.is_float();
        }
        for id in (0..self.nodes.len()).rev() {
            if !reach[id] {
                continue;
            }
            if let DiffOp::OuterEffect { effect } = &self.nodes[id].op {
                return Err(AdError::OuterEffect(format!(
                    "effect `{}` is not handled inside the differentiated region of `{}` and reaches its output; \
                     handle it, or write `stop_gradient` explicitly (e.g. for a REINFORCE estimator)",
                    effect, self.name
                )));
            }
            let ins: Vec<NodeId> = self.diff_edges(id).map(|(_, i)| i).collect();
            for i in ins {
                reach[i.0] = true;
            }
        }
        Ok(())
    }

    /// Every fast (reassociating) contraction, including inside scan bodies.
    pub fn fast_contractions(&self) -> Vec<(String, NodeId, &'static str)> {
        let live = self.live();
        let mut out = Vec::new();
        for (id, n) in self.nodes.iter().enumerate() {
            if !live[id] {
                continue;
            }
            if n.op.is_fast_contraction() {
                out.push((self.name.clone(), NodeId(id), n.op.name()));
            }
            if let DiffOp::Scan(s) = &n.op {
                out.extend(s.body.fast_contractions());
            }
        }
        out
    }

    // -- evaluation -------------------------------------------------------

    /// Evaluate on the CPU oracle.
    pub fn eval(&self, args: &[TensorVal]) -> AResult<Vec<TensorVal>> {
        if args.len() != self.inputs.len() {
            return gerr(format!("`{}` takes {} inputs, got {}", self.name, self.inputs.len(), args.len()));
        }
        for (k, (a, &i)) in args.iter().zip(&self.inputs).enumerate() {
            let n = self.node(i);
            if a.dtype() != n.dtype || a.shape() != n.shape.as_slice() {
                return gerr(format!(
                    "input {} of `{}` must be {}{:?}, got {}{:?}",
                    k,
                    self.name,
                    n.dtype,
                    n.shape,
                    a.dtype(),
                    a.shape()
                ));
            }
        }
        let live = self.live();
        let mut vals: Vec<Option<TensorVal>> = vec![None; self.nodes.len()];
        for id in 0..self.nodes.len() {
            if !live[id] {
                continue;
            }
            let v = self.eval_node(id, &vals, args)?;
            let n = &self.nodes[id];
            if v.shape() != n.shape.as_slice() || v.dtype() != n.dtype {
                return gerr(format!("internal: node {} ({}) produced {:?}, declared {:?}", id, n.op.name(), v.shape(), n.shape));
            }
            vals[id] = Some(v);
        }
        self.outputs.iter().map(|o| fetch(&vals, *o).cloned()).collect()
    }

    fn eval_node(&self, id: usize, vals: &[Option<TensorVal>], args: &[TensorVal]) -> AResult<TensorVal> {
        let n = &self.nodes[id];
        let x = |k: usize| fetch(vals, n.inputs[k]);
        Ok(match &n.op {
            DiffOp::Input { index, .. } => args[*index].clone(),
            DiffOp::Const(t) => t.clone(),
            DiffOp::Unary(u) => {
                let a = x(0)?;
                match u {
                    UnaryOp::Neg => a.neg()?,
                    UnaryOp::Abs => a.abs()?,
                    UnaryOp::Exp => a.exp()?,
                    UnaryOp::Log => a.log()?,
                    UnaryOp::Sqrt => a.sqrt()?,
                    UnaryOp::Tanh => a.tanh()?,
                    UnaryOp::Sin => a.sin()?,
                    UnaryOp::Cos => a.cos()?,
                    UnaryOp::Relu => a.relu()?,
                }
            }
            DiffOp::Binary(b) => {
                let (a, c) = (x(0)?, x(1)?);
                match b {
                    BinaryOp::Add => a.add(c)?,
                    BinaryOp::Sub => a.sub(c)?,
                    BinaryOp::Mul => a.mul(c)?,
                    BinaryOp::Div => a.div(c)?,
                    BinaryOp::Pow => a.pow(c)?,
                }
            }
            DiffOp::Compare(dir) => x(0)?.compare(x(1)?, *dir)?,
            DiffOp::Select => TensorVal::select(x(0)?, x(1)?, x(2)?)?,
            DiffOp::StopGradient | DiffOp::OuterEffect { .. } => x(0)?.clone(),
            DiffOp::Cast(dt) => x(0)?.cast(*dt)?,
            DiffOp::Reshape(s) => x(0)?.reshape(s)?,
            DiffOp::Transpose(p) => x(0)?.transpose(p)?,
            DiffOp::Window { starts, lens } => x(0)?.window(starts, lens)?,
            DiffOp::Pad { lo, hi } => x(0)?.pad(lo, hi)?,
            DiffOp::BroadcastTo(s) => x(0)?.broadcast_to(s)?,
            DiffOp::UnbroadcastTo(s) => x(0)?.unbroadcast_to(s)?,
            DiffOp::Concatenate { axis } => {
                let parts: Vec<&TensorVal> = n.inputs.iter().map(|&i| fetch(vals, i)).collect::<AResult<_>>()?;
                TensorVal::concatenate(&parts, *axis)?
            }
            DiffOp::SumStrict { axes } => x(0)?.sum_axes(axes, SumMode::Strict)?,
            DiffOp::ReduceSum { axes } => x(0)?.sum_axes(axes, SumMode::Pairwise)?,
            DiffOp::RowMaxDetached => x(0)?.row_max_detached()?,
            DiffOp::Softmax { axis } => x(0)?.softmax(*axis)?,
            DiffOp::LayerNorm { eps } => x(0)?.layernorm(*eps, Some(x(1)?), Some(x(2)?))?,
            DiffOp::DotGeneral(d) => x(0)?.dot_general(x(1)?, d)?,
            DiffOp::Conv2d(cfg) => x(0)?.conv2d(x(1)?, None, cfg)?,
            DiffOp::Conv2dBackInput { cfg, input_hw } => x(0)?.conv2d_backward_input(x(1)?, cfg, *input_hw)?,
            DiffOp::Conv2dBackWeight { cfg, kernel_hw } => x(0)?.conv2d_backward_weight(x(1)?, cfg, *kernel_hw)?,
            DiffOp::Gather { axis } => x(0)?.gather(x(1)?, *axis)?,
            DiffOp::ScatterAdd { axis, shape } => TensorVal::zeros(n.dtype, shape)?.scatter_add(x(0)?, x(1)?, *axis)?,
            DiffOp::ScatterAddInto { axis } => x(0)?.scatter_add(x(1)?, x(2)?, *axis)?,
            DiffOp::FiniteEnum { .. } => {
                let w = x(0)?;
                let mut acc: Option<TensorVal> = None;
                for k in 0..n.inputs.len() - 1 {
                    let wk = w.window(&[k], &[1])?.reshape(&[])?;
                    let term = wk.mul(x(k + 1)?)?;
                    acc = Some(match acc {
                        None => term,
                        Some(a) => a.add(&term)?,
                    });
                }
                acc.ok_or_else(|| AdError::Graph("finite_enum without branches".into()))?
            }
            DiffOp::Scan(s) => {
                let ins: Vec<TensorVal> = n.inputs.iter().map(|&i| fetch(vals, i).cloned()).collect::<AResult<_>>()?;
                run_scan(s, &ins)?
            }
        })
    }
}

fn fetch(vals: &[Option<TensorVal>], id: NodeId) -> AResult<&TensorVal> {
    vals.get(id.0)
        .and_then(|v| v.as_ref())
        .ok_or_else(|| AdError::Graph(format!("internal: node {} used before it was evaluated", id.0)))
}

fn run_scan(s: &ScanSpec, ins: &[TensorVal]) -> AResult<TensorVal> {
    let (nc, nx) = (s.n_carry, s.n_xs);
    let mut state: Vec<TensorVal> = ins[..nc].to_vec();
    let xs = &ins[nc..nc + nx];
    let params = &ins[nc + nx..];
    let cshape = state[s.component].shape().to_vec();
    let mut traj: Vec<Option<TensorVal>> = vec![None; s.length + 1];
    let init_pos = if s.reverse { s.length } else { 0 };
    traj[init_pos] = Some(state[s.component].clone());
    let steps: Vec<usize> = if s.reverse { (0..s.length).rev().collect() } else { (0..s.length).collect() };
    for t in steps {
        let mut args = state.clone();
        for x in xs {
            let mut starts = vec![0; x.rank()];
            starts[0] = t;
            let mut lens = x.shape().to_vec();
            lens[0] = 1;
            args.push(x.window(&starts, &lens)?.reshape(&x.shape()[1..])?);
        }
        args.extend_from_slice(params);
        state = s.body.eval(&args)?;
        let pos = if s.reverse { t } else { t + 1 };
        traj[pos] = Some(state[s.component].clone());
    }
    let mut rows = Vec::with_capacity(s.length + 1);
    let mut one = vec![1];
    one.extend_from_slice(&cshape);
    for t in traj {
        rows.push(t.ok_or_else(|| AdError::Graph("internal: scan trajectory hole".into()))?.reshape(&one)?);
    }
    let refs: Vec<&TensorVal> = rows.iter().collect();
    Ok(TensorVal::concatenate(&refs, 0)?)
}

// ---------------------------------------------------------------------------
// Graph copying and inlining
// ---------------------------------------------------------------------------

fn remap_op(op: &DiffOp, ins: &[NodeId]) -> DiffOp {
    match op {
        DiffOp::FiniteEnum { .. } => DiffOp::FiniteEnum { weights: ins[0], branches: ins[1..].to_vec() },
        other => other.clone(),
    }
}

/// Copy the live nodes of `src` into `dst`, binding `src`'s inputs to `args`.
fn copy_nodes(src: &DiffGraph, dst: &mut DiffGraph, args: &[NodeId], live: &[bool]) -> AResult<Vec<Option<NodeId>>> {
    let mut map: Vec<Option<NodeId>> = vec![None; src.nodes.len()];
    for (id, n) in src.nodes.iter().enumerate() {
        if !live[id] {
            continue;
        }
        map[id] = Some(match &n.op {
            DiffOp::Input { index, .. } => {
                let a = args[*index];
                if dst.shape(a) != n.shape.as_slice() || dst.dtype(a) != n.dtype {
                    return gerr(format!("inlining `{}`: argument {} has the wrong type", src.name, index));
                }
                a
            }
            op => {
                let ins: Vec<NodeId> = n.inputs.iter().map(|i| mapped(&map, *i)).collect::<AResult<_>>()?;
                let op2 = remap_op(op, &ins);
                dst.push(op2, ins, n.shape.clone(), n.dtype)
            }
        });
    }
    Ok(map)
}

fn mapped(map: &[Option<NodeId>], id: NodeId) -> AResult<NodeId> {
    map.get(id.0)
        .copied()
        .flatten()
        .ok_or_else(|| AdError::Graph(format!("internal: node {} has no image", id.0)))
}

/// Inline `src` into `dst` with its inputs bound to `args`; returns the images
/// of `src`'s outputs.
pub fn inline_graph(dst: &mut DiffGraph, src: &DiffGraph, args: &[NodeId]) -> AResult<Vec<NodeId>> {
    if args.len() != src.inputs.len() {
        return gerr(format!("inlining `{}`: {} arguments for {} inputs", src.name, args.len(), src.inputs.len()));
    }
    for &a in args {
        dst.check(a)?;
    }
    let live = src.live();
    let map = copy_nodes(src, dst, args, &live)?;
    src.outputs.iter().map(|o| mapped(&map, *o)).collect()
}

fn declare_inputs(src: &DiffGraph, dst: &mut DiffGraph, suffix: &str) -> Vec<NodeId> {
    src.inputs
        .iter()
        .map(|&i| {
            let n = src.node(i);
            let name = match &n.op {
                DiffOp::Input { name, .. } => format!("{}{}", name, suffix),
                _ => format!("in{}{}", i.0, suffix),
            };
            dst.input(&name, n.dtype, &n.shape)
        })
        .collect()
}

fn add_opt(d: &mut DiffGraph, a: Option<NodeId>, b: Option<NodeId>) -> AResult<Option<NodeId>> {
    Ok(match (a, b) {
        (Some(a), Some(b)) => Some(d.add(a, b)?),
        (a, None) => a,
        (None, b) => b,
    })
}

// ---------------------------------------------------------------------------
// Forward mode
// ---------------------------------------------------------------------------

/// Forward-mode transform: inputs `primals ++ tangents` (one tangent per
/// input, same type; integer tangents are ignored), outputs
/// `primal outs ++ tangent outs`.
pub fn jvp_graph(g: &DiffGraph) -> AResult<DiffGraph> {
    g.check_outer_effects()?;
    let mut d = DiffGraph::new(&format!("{}_jvp", g.name));
    let prim = declare_inputs(g, &mut d, "");
    let tans = declare_inputs(g, &mut d, "_dot");
    let live = g.live();
    let map = copy_nodes(g, &mut d, &prim, &live)?;
    let active = g.forward_active();
    let mut tan: Vec<Option<NodeId>> = vec![None; g.nodes.len()];
    for (k, &i) in g.inputs.iter().enumerate() {
        if active[i.0] {
            tan[i.0] = Some(tans[k]);
        }
    }
    for id in 0..g.nodes.len() {
        if !live[id] || !active[id] || matches!(g.nodes[id].op, DiffOp::Input { .. }) {
            continue;
        }
        let t = jvp_rule(g, &mut d, id, &map, &tan)?;
        tan[id] = match t {
            Some(t) if d.shape(t) != g.nodes[id].shape.as_slice() => Some(d.broadcast_to(t, &g.nodes[id].shape)?),
            t => t,
        };
    }
    let mut outs: Vec<NodeId> = g.outputs.iter().map(|o| mapped(&map, *o)).collect::<AResult<_>>()?;
    for o in &g.outputs {
        let t = match tan[o.0] {
            Some(t) => t,
            None => {
                let n = g.node(*o);
                d.full(n.dtype, &n.shape.clone(), 0.0)?
            }
        };
        outs.push(t);
    }
    d.outputs = outs;
    Ok(d)
}

fn jvp_rule(g: &DiffGraph, d: &mut DiffGraph, id: usize, map: &[Option<NodeId>], tan: &[Option<NodeId>]) -> AResult<Option<NodeId>> {
    let n = &g.nodes[id];
    let p = |k: usize| mapped(map, n.inputs[k]);
    let t = |k: usize| -> Option<NodeId> {
        let i = n.inputs[k];
        if n.dtype.is_float() && g.nodes[i.0].dtype.is_float() {
            tan[i.0]
        } else {
            None
        }
    };
    let y = mapped(map, NodeId(id))?;
    let dt = n.dtype;
    let out_shape = n.shape.clone();
    Ok(match &n.op {
        DiffOp::Input { .. } | DiffOp::Const(_) | DiffOp::Compare(_) | DiffOp::RowMaxDetached | DiffOp::StopGradient | DiffOp::OuterEffect { .. } => None,
        DiffOp::Unary(u) => {
            let Some(tx) = t(0) else { return Ok(None) };
            let x = p(0)?;
            Some(match u {
                UnaryOp::Neg => d.neg(tx)?,
                UnaryOp::Abs => sign_route(d, x, tx)?,
                UnaryOp::Exp => d.mul(tx, y)?,
                UnaryOp::Log => d.div(tx, x)?,
                UnaryOp::Sqrt => {
                    let two = d.scalar(dt, 2.0)?;
                    let den = d.mul(two, y)?;
                    d.div(tx, den)?
                }
                UnaryOp::Tanh => {
                    let s = one_minus_sq(d, y)?;
                    d.mul(tx, s)?
                }
                UnaryOp::Sin => {
                    let c = d.cos(x)?;
                    d.mul(tx, c)?
                }
                UnaryOp::Cos => {
                    let s = d.sin(x)?;
                    let m = d.mul(tx, s)?;
                    d.neg(m)?
                }
                UnaryOp::Relu => relu_route(d, x, tx)?,
            })
        }
        DiffOp::Binary(b) => {
            let (a, c) = (p(0)?, p(1)?);
            let (ta, tc) = (t(0), t(1));
            match b {
                BinaryOp::Add => add_opt(d, ta, tc)?,
                BinaryOp::Sub => {
                    let ntc = match tc {
                        Some(tc) => Some(d.neg(tc)?),
                        None => None,
                    };
                    add_opt(d, ta, ntc)?
                }
                BinaryOp::Mul => {
                    let l = match ta {
                        Some(ta) => Some(d.mul(ta, c)?),
                        None => None,
                    };
                    let r = match tc {
                        Some(tc) => Some(d.mul(a, tc)?),
                        None => None,
                    };
                    add_opt(d, l, r)?
                }
                BinaryOp::Div => {
                    let l = match ta {
                        Some(ta) => Some(d.div(ta, c)?),
                        None => None,
                    };
                    let r = match tc {
                        Some(tc) => {
                            let m = d.mul(y, tc)?;
                            let q = d.div(m, c)?;
                            Some(d.neg(q)?)
                        }
                        None => None,
                    };
                    add_opt(d, l, r)?
                }
                BinaryOp::Pow => {
                    let l = match ta {
                        Some(ta) => {
                            let dx = pow_dbase(d, a, c)?;
                            Some(d.mul(ta, dx)?)
                        }
                        None => None,
                    };
                    let r = match tc {
                        Some(tc) => {
                            let de = pow_dexp(d, a, y)?;
                            Some(d.mul(tc, de)?)
                        }
                        None => None,
                    };
                    add_opt(d, l, r)?
                }
            }
        }
        DiffOp::Select => {
            let (ta, tb) = (t(1), t(2));
            if ta.is_none() && tb.is_none() {
                return Ok(None);
            }
            let z = d.scalar(dt, 0.0)?;
            // Double-masked: the unselected tangent is never multiplied by 0.
            Some(d.select(p(0)?, ta.unwrap_or(z), tb.unwrap_or(z))?)
        }
        DiffOp::Cast(to) => match t(0) {
            Some(tx) => Some(d.cast(tx, *to)?),
            None => None,
        },
        DiffOp::Reshape(s) => opt_map(t(0), |tx| d.reshape(tx, s))?,
        DiffOp::Transpose(pm) => opt_map(t(0), |tx| d.transpose(tx, pm))?,
        DiffOp::Window { starts, lens } => opt_map(t(0), |tx| d.window(tx, starts, lens))?,
        DiffOp::Pad { lo, hi } => opt_map(t(0), |tx| d.pad(tx, lo, hi))?,
        DiffOp::BroadcastTo(s) => opt_map(t(0), |tx| d.broadcast_to(tx, s))?,
        DiffOp::UnbroadcastTo(s) => opt_map(t(0), |tx| d.unbroadcast_to(tx, s))?,
        DiffOp::SumStrict { axes } => opt_map(t(0), |tx| d.sum_strict(tx, axes))?,
        DiffOp::ReduceSum { axes } => opt_map(t(0), |tx| d.reduce_sum(tx, axes))?,
        DiffOp::Concatenate { axis } => {
            let mut parts = Vec::with_capacity(n.inputs.len());
            for k in 0..n.inputs.len() {
                parts.push(match t(k) {
                    Some(tk) => tk,
                    None => {
                        let s = g.node(n.inputs[k]).shape.clone();
                        d.full(dt, &s, 0.0)?
                    }
                });
            }
            Some(d.concatenate(&parts, *axis)?)
        }
        DiffOp::Softmax { axis } => {
            let Some(tx) = t(0) else { return Ok(None) };
            Some(softmax_lin(d, y, tx, *axis)?)
        }
        DiffOp::LayerNorm { eps } => {
            let (x, gamma) = (p(0)?, p(1)?);
            let (xh, r) = ln_parts(d, x, *eps)?;
            let mut acc = None;
            if let Some(tx) = t(0) {
                let dxh = ln_dxhat(d, tx, xh, r)?;
                acc = Some(d.mul(dxh, gamma)?);
            }
            if let Some(tg) = t(1) {
                let m = d.mul(xh, tg)?;
                acc = add_opt(d, acc, Some(m))?;
            }
            if let Some(tb) = t(2) {
                let b = d.broadcast_to(tb, &out_shape)?;
                acc = add_opt(d, acc, Some(b))?;
            }
            acc
        }
        DiffOp::DotGeneral(dims) => {
            let (a, b) = (p(0)?, p(1)?);
            let l = match t(0) {
                Some(ta) => Some(d.dot_general(ta, b, dims.clone())?),
                None => None,
            };
            let r = match t(1) {
                Some(tb) => Some(d.dot_general(a, tb, dims.clone())?),
                None => None,
            };
            add_opt(d, l, r)?
        }
        DiffOp::Conv2d(cfg) => {
            let (x, w) = (p(0)?, p(1)?);
            let l = match t(0) {
                Some(tx) => Some(d.conv2d(tx, w, None, *cfg)?),
                None => None,
            };
            let r = match t(1) {
                Some(tw) => Some(d.conv2d(x, tw, None, *cfg)?),
                None => None,
            };
            add_opt(d, l, r)?
        }
        DiffOp::Conv2dBackInput { cfg, input_hw } => {
            let (gy, w) = (p(0)?, p(1)?);
            let l = match t(0) {
                Some(tg) => Some(d.conv2d_backward_input(tg, w, *cfg, *input_hw)?),
                None => None,
            };
            let r = match t(1) {
                Some(tw) => Some(d.conv2d_backward_input(gy, tw, *cfg, *input_hw)?),
                None => None,
            };
            add_opt(d, l, r)?
        }
        DiffOp::Conv2dBackWeight { cfg, kernel_hw } => {
            let (x, gy) = (p(0)?, p(1)?);
            let l = match t(0) {
                Some(tx) => Some(d.conv2d_backward_weight(tx, gy, *cfg, *kernel_hw)?),
                None => None,
            };
            let r = match t(1) {
                Some(tg) => Some(d.conv2d_backward_weight(x, tg, *cfg, *kernel_hw)?),
                None => None,
            };
            add_opt(d, l, r)?
        }
        DiffOp::Gather { axis } => {
            let idx = p(1)?;
            opt_map(t(0), |tx| d.gather(tx, idx, *axis))?
        }
        DiffOp::ScatterAdd { axis, shape } => {
            let idx = p(0)?;
            opt_map(t(1), |tu| d.scatter_add(idx, tu, *axis, shape))?
        }
        // Linear in `base` and `updates`: `db` with `du` scattered into it.
        DiffOp::ScatterAddInto { axis } => {
            let idx = p(1)?;
            match (t(0), t(2)) {
                (Some(tb), Some(tu)) => Some(d.scatter_add_into(tb, idx, tu, *axis)?),
                (Some(tb), None) => Some(tb),
                (None, Some(tu)) => {
                    let s = g.node(n.inputs[0]).shape.clone();
                    Some(d.scatter_add(idx, tu, *axis, &s)?)
                }
                (None, None) => None,
            }
        }
        DiffOp::FiniteEnum { .. } => {
            let w = p(0)?;
            let k_count = n.inputs.len() - 1;
            let mut acc = None;
            for k in 0..k_count {
                let bk = p(k + 1)?;
                if let Some(tw) = t(0) {
                    let twk = scalar_at(d, tw, k)?;
                    let m = d.mul(twk, bk)?;
                    acc = add_opt(d, acc, Some(m))?;
                }
                if let Some(tb) = t(k + 1) {
                    let wk = scalar_at(d, w, k)?;
                    let m = d.mul(wk, tb)?;
                    acc = add_opt(d, acc, Some(m))?;
                }
            }
            acc
        }
        DiffOp::Scan(spec) => scan_jvp(g, d, id, spec, map, tan)?,
    })
}

fn opt_map(t: Option<NodeId>, f: impl FnOnce(NodeId) -> AResult<NodeId>) -> AResult<Option<NodeId>> {
    t.map(f).transpose()
}

/// `w[k]` as a rank-0 node.
fn scalar_at(d: &mut DiffGraph, w: NodeId, k: usize) -> AResult<NodeId> {
    let s = d.window(w, &[k], &[1])?;
    d.reshape(s, &[])
}

/// `select(x > 0, t, select(x < 0, -t, 0))`: the derivative of `abs`.
fn sign_route(d: &mut DiffGraph, x: NodeId, t: NodeId) -> AResult<NodeId> {
    let dt = d.dtype(x);
    let zero = d.scalar(dt, 0.0)?;
    let pos = d.gt(x, zero)?;
    let neg = d.lt(x, zero)?;
    let nt = d.neg(t)?;
    let z = d.zeros_like(t)?;
    let inner = d.select(neg, nt, z)?;
    d.select(pos, t, inner)
}

/// `select(x > 0, t, 0)`: the derivative of `relu`.
fn relu_route(d: &mut DiffGraph, x: NodeId, t: NodeId) -> AResult<NodeId> {
    let dt = d.dtype(x);
    let zero = d.scalar(dt, 0.0)?;
    let pos = d.gt(x, zero)?;
    let z = d.zeros_like(t)?;
    d.select(pos, t, z)
}

fn one_minus_sq(d: &mut DiffGraph, y: NodeId) -> AResult<NodeId> {
    let one = d.scalar(d.dtype(y), 1.0)?;
    let yy = d.mul(y, y)?;
    d.sub(one, yy)
}

/// `p * x^(p - 1)`.
fn pow_dbase(d: &mut DiffGraph, x: NodeId, p: NodeId) -> AResult<NodeId> {
    let one = d.scalar(d.dtype(x), 1.0)?;
    let pm1 = d.sub(p, one)?;
    let xp = d.pow(x, pm1)?;
    d.mul(p, xp)
}

/// `x^p * log(x)` for `x > 0` and `0` elsewhere, with the logarithm's input
/// masked too (double `select`), so `x <= 0` never yields `NaN`.
fn pow_dexp(d: &mut DiffGraph, x: NodeId, y: NodeId) -> AResult<NodeId> {
    let dt = d.dtype(x);
    let zero = d.scalar(dt, 0.0)?;
    let pos = d.gt(x, zero)?;
    let xs = d.shape(x).to_vec();
    let ones = d.full(dt, &xs, 1.0)?;
    let safe = d.select(pos, x, ones)?;
    let lg = d.log(safe)?;
    let m = d.mul(y, lg)?;
    let z = d.zeros_like(m)?;
    d.select(pos, m, z)
}

/// The linear map of softmax at output `y`: `y * (t - sum(t * y, axis))`.
fn softmax_lin(d: &mut DiffGraph, y: NodeId, t: NodeId, axis: usize) -> AResult<NodeId> {
    let ty = d.mul(t, y)?;
    let s = d.reduce_sum(ty, &[axis])?;
    let keep = keepdims(d.shape(y), &[axis]);
    let sk = d.reshape(s, &keep)?;
    let diff = d.sub(t, sk)?;
    d.mul(y, diff)
}

/// Recompute layer-norm internals: `xhat` (full shape) and `r = 1/sqrt(var+eps)`
/// (keep-dims shape).
fn ln_parts(d: &mut DiffGraph, x: NodeId, eps: f64) -> AResult<(NodeId, NodeId)> {
    let last = d.shape(x).len() - 1;
    let dt = d.dtype(x);
    let mu = d.mean_keep(x, &[last])?;
    let xc = d.sub(x, mu)?;
    let sq = d.mul(xc, xc)?;
    let var = d.mean_keep(sq, &[last])?;
    let e = d.scalar(dt, eps)?;
    let ve = d.add(var, e)?;
    let den = d.sqrt(ve)?;
    let one = d.scalar(dt, 1.0)?;
    let r = d.div(one, den)?;
    let xh = d.mul(xc, r)?;
    Ok((xh, r))
}

/// `r * (u - mean(u) - xhat * mean(u * xhat))` over the last axis.
fn ln_dxhat(d: &mut DiffGraph, u: NodeId, xh: NodeId, r: NodeId) -> AResult<NodeId> {
    let last = d.shape(u).len() - 1;
    let m1 = d.mean_keep(u, &[last])?;
    let ux = d.mul(u, xh)?;
    let m2 = d.mean_keep(ux, &[last])?;
    let a = d.sub(u, m1)?;
    let b = d.mul(xh, m2)?;
    let c = d.sub(a, b)?;
    d.mul(r, c)
}

fn scan_jvp(
    g: &DiffGraph,
    d: &mut DiffGraph,
    id: usize,
    spec: &ScanSpec,
    map: &[Option<NodeId>],
    tan: &[Option<NodeId>],
) -> AResult<Option<NodeId>> {
    let n = &g.nodes[id];
    let (nc, nx) = (spec.n_carry, spec.n_xs);
    let np = n.inputs.len() - nc - nx;
    let bj = jvp_graph(&spec.body)?;
    // Wrapper body with inputs [c, dc, x, dx, p, dp] (carries, xs, params).
    let mut w = DiffGraph::new(&format!("{}_jvp_scan", spec.body.name));
    let body_in = |k: usize| spec.body.node(spec.body.inputs[k]).clone();
    let decl = |w: &mut DiffGraph, range: std::ops::Range<usize>, sfx: &str| -> Vec<NodeId> {
        range.map(|k| {
            let b = body_in(k);
            w.input(&format!("s{}{}", k, sfx), b.dtype, &b.shape)
        })
        .collect()
    };
    let c = decl(&mut w, 0..nc, "");
    let dc = decl(&mut w, 0..nc, "_dot");
    let x = decl(&mut w, nc..nc + nx, "");
    let dx = decl(&mut w, nc..nc + nx, "_dot");
    let pp = decl(&mut w, nc + nx..nc + nx + np, "");
    let dp = decl(&mut w, nc + nx..nc + nx + np, "_dot");
    let args: Vec<NodeId> = c.iter().chain(&x).chain(&pp).chain(&dc).chain(&dx).chain(&dp).copied().collect();
    let outs = inline_graph(&mut w, &bj, &args)?;
    w.outputs = outs; // [c'.., dc'..]
    let tangent_or_zero = |d: &mut DiffGraph, k: usize| -> AResult<NodeId> {
        let i = n.inputs[k];
        match tan[i.0] {
            Some(t) if g.nodes[i.0].dtype.is_float() => Ok(t),
            _ => {
                let s = g.node(i).shape.clone();
                d.full(g.node(i).dtype, &s, 0.0)
            }
        }
    };
    let mut carries = Vec::new();
    for k in 0..nc {
        carries.push(mapped(map, n.inputs[k])?);
    }
    for k in 0..nc {
        carries.push(tangent_or_zero(d, k)?);
    }
    let mut xs = Vec::new();
    for k in nc..nc + nx {
        xs.push(mapped(map, n.inputs[k])?);
    }
    for k in nc..nc + nx {
        xs.push(tangent_or_zero(d, k)?);
    }
    let mut params = Vec::new();
    for k in nc + nx..n.inputs.len() {
        params.push(mapped(map, n.inputs[k])?);
    }
    for k in nc + nx..n.inputs.len() {
        params.push(tangent_or_zero(d, k)?);
    }
    Ok(Some(d.scan(Rc::new(w), &carries, &xs, &params, spec.length, spec.reverse, nc + spec.component)?))
}

// ---------------------------------------------------------------------------
// Reverse mode
// ---------------------------------------------------------------------------

fn accumulate(d: &mut DiffGraph, ct: &mut [Option<NodeId>], at: NodeId, c: NodeId) -> AResult<()> {
    ct[at.0] = Some(match ct[at.0] {
        None => c,
        Some(prev) => d.add(prev, c)?,
    });
    Ok(())
}

/// Symbolically transpose `g` into `d` (whose node images are `map`), seeded
/// with `(output node, cotangent node in d)` pairs.
fn vjp_core(g: &DiffGraph, d: &mut DiffGraph, map: &[Option<NodeId>], seeds: &[(NodeId, NodeId)], live: &[bool]) -> AResult<Vec<Option<NodeId>>> {
    let active = g.forward_active();
    let mut ct: Vec<Option<NodeId>> = vec![None; g.nodes.len()];
    for &(s, c) in seeds {
        if active[s.0] {
            accumulate(d, &mut ct, s, c)?;
        }
    }
    for id in (0..g.nodes.len()).rev() {
        if !live[id] || !active[id] || matches!(g.nodes[id].op, DiffOp::Input { .. }) {
            continue;
        }
        let Some(c) = ct[id] else { continue };
        for (k, contrib) in vjp_rule(g, d, id, map, c, &active)? {
            let src = g.nodes[id].inputs[k];
            if d.shape(contrib) != g.node(src).shape.as_slice() {
                return gerr(format!(
                    "internal: {} cotangent for input {} has shape {:?}, expected {:?}",
                    g.nodes[id].op.name(),
                    k,
                    d.shape(contrib),
                    g.node(src).shape
                ));
            }
            accumulate(d, &mut ct, src, contrib)?;
        }
    }
    Ok(ct)
}

fn vjp_graph_inner(g: &DiffGraph, include_primal: bool) -> AResult<DiffGraph> {
    g.check_outer_effects()?;
    let mut d = DiffGraph::new(&format!("{}_vjp", g.name));
    let prim = declare_inputs(g, &mut d, "");
    let cts: Vec<NodeId> = g
        .outputs
        .iter()
        .enumerate()
        .map(|(k, &o)| {
            let n = g.node(o);
            d.input(&format!("out{}_bar", k), n.dtype, &n.shape)
        })
        .collect();
    let live = g.live();
    let map = copy_nodes(g, &mut d, &prim, &live)?;
    let seeds: Vec<(NodeId, NodeId)> = g.outputs.iter().copied().zip(cts.iter().copied()).collect();
    let ct = vjp_core(g, &mut d, &map, &seeds, &live)?;
    let mut outs = Vec::new();
    if include_primal {
        for o in &g.outputs {
            outs.push(mapped(&map, *o)?);
        }
    }
    for &i in &g.inputs {
        outs.push(match ct[i.0] {
            Some(c) => c,
            None => {
                let n = g.node(i);
                d.full(n.dtype, &n.shape.clone(), 0.0)?
            }
        });
    }
    d.outputs = outs;
    Ok(d)
}

/// Reverse-mode transform: inputs `primals ++ output cotangents`, outputs
/// `primal outs ++ input cotangents` (zeros for integer/Bool inputs).
pub fn vjp_graph(g: &DiffGraph) -> AResult<DiffGraph> {
    vjp_graph_inner(g, true)
}

fn scalar_loss(g: &DiffGraph) -> AResult<NodeId> {
    match g.outputs.as_slice() {
        [o] if g.node(*o).shape.is_empty() && g.node(*o).dtype.is_float() => Ok(*o),
        _ => Err(AdError::NotScalar(format!("`{}` must have exactly one rank-0 float output to take a gradient", g.name))),
    }
}

fn grad_core(g: &DiffGraph, suffix: &str) -> AResult<(DiffGraph, Vec<Option<NodeId>>, Vec<Option<NodeId>>)> {
    g.check_outer_effects()?;
    let loss = scalar_loss(g)?;
    let mut d = DiffGraph::new(&format!("{}_{}", g.name, suffix));
    let prim = declare_inputs(g, &mut d, "");
    let live = g.live();
    let map = copy_nodes(g, &mut d, &prim, &live)?;
    let one = d.scalar(g.node(loss).dtype, 1.0)?;
    let ct = vjp_core(g, &mut d, &map, &[(loss, one)], &live)?;
    Ok((d, map, ct))
}

fn grad_or_zero(g: &DiffGraph, d: &mut DiffGraph, ct: &[Option<NodeId>], input: NodeId) -> AResult<NodeId> {
    match ct[input.0] {
        Some(c) => Ok(c),
        None => {
            let n = g.node(input);
            d.full(n.dtype, &n.shape.clone(), 0.0)
        }
    }
}

/// Scalar-loss reverse mode: same inputs, outputs `[loss, grad per input]`.
pub fn value_and_grad_graph(g: &DiffGraph) -> AResult<DiffGraph> {
    let (mut d, map, ct) = grad_core(g, "value_and_grad")?;
    let mut outs = vec![mapped(&map, g.outputs[0])?];
    for &i in &g.inputs {
        outs.push(grad_or_zero(g, &mut d, &ct, i)?);
    }
    d.outputs = outs;
    Ok(d)
}

/// Scalar-loss gradient with respect to input `wrt`: same inputs, one output.
/// Compose it for higher derivatives: `grad_graph(&grad_graph(&f, 0)?, 0)?`.
pub fn grad_graph(g: &DiffGraph, wrt: usize) -> AResult<DiffGraph> {
    if wrt >= g.inputs.len() {
        return gerr(format!("`{}` has no input {}", g.name, wrt));
    }
    let (mut d, _, ct) = grad_core(g, "grad")?;
    let out = grad_or_zero(g, &mut d, &ct, g.inputs[wrt])?;
    d.outputs = vec![out];
    Ok(d)
}

fn vjp_rule(
    g: &DiffGraph,
    d: &mut DiffGraph,
    id: usize,
    map: &[Option<NodeId>],
    ct: NodeId,
    active: &[bool],
) -> AResult<Vec<(usize, NodeId)>> {
    let n = &g.nodes[id];
    let p = |k: usize| mapped(map, n.inputs[k]);
    let act = |k: usize| n.dtype.is_float() && g.nodes[n.inputs[k].0].dtype.is_float() && active[n.inputs[k].0];
    let ishape = |k: usize| g.nodes[n.inputs[k].0].shape.clone();
    let y = mapped(map, NodeId(id))?;
    let dt = n.dtype;
    let mut out: Vec<(usize, NodeId)> = Vec::new();
    match &n.op {
        DiffOp::Input { .. } | DiffOp::Const(_) | DiffOp::Compare(_) | DiffOp::RowMaxDetached | DiffOp::StopGradient | DiffOp::OuterEffect { .. } => {}
        DiffOp::Unary(u) => {
            if act(0) {
                let x = p(0)?;
                let gx = match u {
                    UnaryOp::Neg => d.neg(ct)?,
                    UnaryOp::Abs => sign_route(d, x, ct)?,
                    UnaryOp::Exp => d.mul(ct, y)?,
                    UnaryOp::Log => d.div(ct, x)?,
                    UnaryOp::Sqrt => {
                        let two = d.scalar(dt, 2.0)?;
                        let den = d.mul(two, y)?;
                        d.div(ct, den)?
                    }
                    UnaryOp::Tanh => {
                        let s = one_minus_sq(d, y)?;
                        d.mul(ct, s)?
                    }
                    UnaryOp::Sin => {
                        let c = d.cos(x)?;
                        d.mul(ct, c)?
                    }
                    UnaryOp::Cos => {
                        let s = d.sin(x)?;
                        let m = d.mul(ct, s)?;
                        d.neg(m)?
                    }
                    UnaryOp::Relu => relu_route(d, x, ct)?,
                };
                out.push((0, gx));
            }
        }
        DiffOp::Binary(b) => {
            let (a, c) = (p(0)?, p(1)?);
            let (sa, sc) = (ishape(0), ishape(1));
            match b {
                BinaryOp::Add | BinaryOp::Sub => {
                    if act(0) {
                        out.push((0, d.ub(ct, &sa)?));
                    }
                    if act(1) {
                        let gb = if *b == BinaryOp::Sub { d.neg(ct)? } else { ct };
                        out.push((1, d.ub(gb, &sc)?));
                    }
                }
                BinaryOp::Mul => {
                    if act(0) {
                        let m = d.mul(ct, c)?;
                        out.push((0, d.ub(m, &sa)?));
                    }
                    if act(1) {
                        let m = d.mul(ct, a)?;
                        out.push((1, d.ub(m, &sc)?));
                    }
                }
                BinaryOp::Div => {
                    if act(0) {
                        let q = d.div(ct, c)?;
                        out.push((0, d.ub(q, &sa)?));
                    }
                    if act(1) {
                        let m = d.mul(ct, y)?;
                        let q = d.div(m, c)?;
                        let nq = d.neg(q)?;
                        out.push((1, d.ub(nq, &sc)?));
                    }
                }
                BinaryOp::Pow => {
                    if act(0) {
                        let dx = pow_dbase(d, a, c)?;
                        let m = d.mul(ct, dx)?;
                        out.push((0, d.ub(m, &sa)?));
                    }
                    if act(1) {
                        let de = pow_dexp(d, a, y)?;
                        let m = d.mul(ct, de)?;
                        out.push((1, d.ub(m, &sc)?));
                    }
                }
            }
        }
        DiffOp::Select => {
            // Double-masked routing: never `cond * ct`, which turns 0 * inf into NaN.
            let cond = p(0)?;
            let z = d.zeros_like(ct)?;
            if act(1) {
                let ga = d.select(cond, ct, z)?;
                out.push((1, d.ub(ga, &ishape(1))?));
            }
            if act(2) {
                let gb = d.select(cond, z, ct)?;
                out.push((2, d.ub(gb, &ishape(2))?));
            }
        }
        DiffOp::Cast(_) => {
            if act(0) {
                let from = g.nodes[n.inputs[0].0].dtype;
                out.push((0, d.cast(ct, from)?));
            }
        }
        DiffOp::Reshape(_) => {
            if act(0) {
                out.push((0, d.reshape(ct, &ishape(0))?));
            }
        }
        DiffOp::Transpose(perm) => {
            if act(0) {
                let mut inv = vec![0; perm.len()];
                for (i, &q) in perm.iter().enumerate() {
                    inv[q] = i;
                }
                out.push((0, d.transpose(ct, &inv)?));
            }
        }
        DiffOp::Window { starts, lens } => {
            if act(0) {
                let s = ishape(0);
                let hi: Vec<usize> = (0..s.len()).map(|a| s[a] - starts[a] - lens[a]).collect();
                out.push((0, d.pad(ct, starts, &hi)?));
            }
        }
        DiffOp::Pad { lo, .. } => {
            if act(0) {
                out.push((0, d.window(ct, lo, &ishape(0))?));
            }
        }
        DiffOp::BroadcastTo(_) => {
            if act(0) {
                out.push((0, d.unbroadcast_to(ct, &ishape(0))?));
            }
        }
        DiffOp::UnbroadcastTo(_) => {
            if act(0) {
                out.push((0, d.broadcast_to(ct, &ishape(0))?));
            }
        }
        DiffOp::Concatenate { axis } => {
            let mut off = 0;
            for k in 0..n.inputs.len() {
                let s = ishape(k);
                if act(k) {
                    let mut starts = vec![0; s.len()];
                    starts[*axis] = off;
                    out.push((k, d.window(ct, &starts, &s)?));
                }
                off += s[*axis];
            }
        }
        DiffOp::SumStrict { axes } | DiffOp::ReduceSum { axes } => {
            if act(0) {
                let s = ishape(0);
                let r = d.reshape(ct, &keepdims(&s, axes))?;
                out.push((0, d.broadcast_to(r, &s)?));
            }
        }
        DiffOp::Softmax { axis } => {
            if act(0) {
                out.push((0, softmax_lin(d, y, ct, *axis)?));
            }
        }
        DiffOp::LayerNorm { eps } => {
            let (x, gamma) = (p(0)?, p(1)?);
            let (xh, r) = ln_parts(d, x, *eps)?;
            let dshape = ishape(1);
            if act(0) {
                let u = d.mul(ct, gamma)?;
                out.push((0, ln_dxhat(d, u, xh, r)?));
            }
            if act(1) {
                let m = d.mul(ct, xh)?;
                out.push((1, d.ub(m, &dshape)?));
            }
            if act(2) {
                out.push((2, d.ub(ct, &dshape)?));
            }
        }
        DiffOp::DotGeneral(dims) => {
            let (a, b) = (p(0)?, p(1)?);
            let (sa, sb) = (ishape(0), ishape(1));
            let nb = dims.lhs_batch.len();
            let lf = DotDims::free(sa.len(), &dims.lhs_batch, &dims.lhs_contract);
            let rf = DotDims::free(sb.len(), &dims.rhs_batch, &dims.rhs_contract);
            let nfl = lf.len();
            if act(0) {
                // ct[B, Fl, Fr] . rhs[B, C, Fr] over Fr -> [B, Fl, C(sorted rhs order)].
                let dd = DotDims {
                    lhs_batch: (0..nb).collect(),
                    rhs_batch: dims.rhs_batch.clone(),
                    lhs_contract: (nb + nfl..nb + nfl + rf.len()).collect(),
                    rhs_contract: rf.clone(),
                };
                let r = d.dot_general(ct, b, dd)?;
                let mut rc_sorted = dims.rhs_contract.clone();
                rc_sorted.sort_unstable();
                let perm: Vec<usize> = (0..sa.len())
                    .map(|dim| {
                        if let Some(i) = dims.lhs_batch.iter().position(|&x| x == dim) {
                            i
                        } else if let Some(k) = lf.iter().position(|&x| x == dim) {
                            nb + k
                        } else {
                            let j = dims.lhs_contract.iter().position(|&x| x == dim).unwrap_or(0);
                            let pos = rc_sorted.iter().position(|&x| x == dims.rhs_contract[j]).unwrap_or(0);
                            nb + nfl + pos
                        }
                    })
                    .collect();
                out.push((0, d.transpose(r, &perm)?));
            }
            if act(1) {
                // lhs[B, Fl, C] . ct[B, Fl, Fr] over Fl -> [B, C(sorted lhs order), Fr].
                let dd = DotDims {
                    lhs_batch: dims.lhs_batch.clone(),
                    rhs_batch: (0..nb).collect(),
                    lhs_contract: lf.clone(),
                    rhs_contract: (nb..nb + nfl).collect(),
                };
                let r = d.dot_general(a, ct, dd)?;
                let mut lc_sorted = dims.lhs_contract.clone();
                lc_sorted.sort_unstable();
                let nc = dims.lhs_contract.len();
                let perm: Vec<usize> = (0..sb.len())
                    .map(|dim| {
                        if let Some(i) = dims.rhs_batch.iter().position(|&x| x == dim) {
                            i
                        } else if let Some(j) = dims.rhs_contract.iter().position(|&x| x == dim) {
                            nb + lc_sorted.iter().position(|&x| x == dims.lhs_contract[j]).unwrap_or(0)
                        } else {
                            nb + nc + rf.iter().position(|&x| x == dim).unwrap_or(0)
                        }
                    })
                    .collect();
                out.push((1, d.transpose(r, &perm)?));
            }
        }
        DiffOp::Conv2d(cfg) => {
            let (x, w) = (p(0)?, p(1)?);
            let (sx, sw) = (ishape(0), ishape(1));
            if act(0) {
                out.push((0, d.conv2d_backward_input(ct, w, *cfg, [sx[2], sx[3]])?));
            }
            if act(1) {
                out.push((1, d.conv2d_backward_weight(x, ct, *cfg, [sw[2], sw[3]])?));
            }
        }
        DiffOp::Conv2dBackInput { cfg, .. } => {
            let (gy, w) = (p(0)?, p(1)?);
            let sw = ishape(1);
            if act(0) {
                out.push((0, d.conv2d(ct, w, None, *cfg)?));
            }
            if act(1) {
                out.push((1, d.conv2d_backward_weight(ct, gy, *cfg, [sw[2], sw[3]])?));
            }
        }
        DiffOp::Conv2dBackWeight { cfg, .. } => {
            let (x, gy) = (p(0)?, p(1)?);
            let sx = ishape(0);
            if act(0) {
                out.push((0, d.conv2d_backward_input(gy, ct, *cfg, [sx[2], sx[3]])?));
            }
            if act(1) {
                out.push((1, d.conv2d(x, ct, None, *cfg)?));
            }
        }
        DiffOp::Gather { axis } => {
            if act(0) {
                let idx = p(1)?;
                out.push((0, d.scatter_add(idx, ct, *axis, &ishape(0))?));
            }
        }
        DiffOp::ScatterAdd { axis, .. } => {
            if act(1) {
                let idx = p(0)?;
                out.push((1, d.gather(ct, idx, *axis)?));
            }
        }
        DiffOp::ScatterAddInto { axis } => {
            if act(0) {
                out.push((0, ct));
            }
            if act(2) {
                let idx = p(1)?;
                out.push((2, d.gather(ct, idx, *axis)?));
            }
        }
        DiffOp::FiniteEnum { .. } => {
            let w = p(0)?;
            let k_count = n.inputs.len() - 1;
            if act(0) {
                let mut parts = Vec::with_capacity(k_count);
                for k in 0..k_count {
                    let bk = p(k + 1)?;
                    let m = d.mul(ct, bk)?;
                    let s = d.reduce_sum_all(m)?;
                    parts.push(d.reshape(s, &[1])?);
                }
                out.push((0, d.concatenate(&parts, 0)?));
            }
            for k in 0..k_count {
                if act(k + 1) {
                    let wk = scalar_at(d, w, k)?;
                    out.push((k + 1, d.mul(wk, ct)?));
                }
            }
        }
        DiffOp::Scan(spec) => out = scan_vjp(g, d, id, spec, map, ct, &act)?,
    }
    Ok(out)
}

/// Reverse mode through a scan: a scan in the opposite direction whose body is
/// the body's VJP, carrying the state cotangent, the parameter-gradient
/// accumulators and the per-step `xs` gradients.
fn scan_vjp(
    g: &DiffGraph,
    d: &mut DiffGraph,
    id: usize,
    spec: &ScanSpec,
    map: &[Option<NodeId>],
    ct: NodeId,
    act: &dyn Fn(usize) -> bool,
) -> AResult<Vec<(usize, NodeId)>> {
    let n = &g.nodes[id];
    let (nc, nx, t_len) = (spec.n_carry, spec.n_xs, spec.length);
    let np = n.inputs.len() - nc - nx;
    let body = &spec.body;
    let bin = |k: usize| body.node(body.inputs[k]).clone();
    let ins: Vec<NodeId> = n.inputs.iter().map(|i| mapped(map, *i)).collect::<AResult<_>>()?;
    let (carries, xs, params) = (&ins[..nc], &ins[nc..nc + nx], &ins[nc + nx..]);
    let y = mapped(map, NodeId(id))?;
    // Forward trajectories of every carry component.
    let mut traj = Vec::with_capacity(nc);
    for i in 0..nc {
        traj.push(if i == spec.component {
            y
        } else {
            d.scan(body.clone(), carries, xs, params, t_len, spec.reverse, i)?
        });
    }
    let (prev_lo, init_idx, final_idx) = if spec.reverse { (1, 0, t_len) } else { (0, t_len, 0) };
    let row = |d: &mut DiffGraph, t: NodeId, at: usize| -> AResult<NodeId> {
        let s = d.shape(t).to_vec();
        let mut starts = vec![0; s.len()];
        starts[0] = at;
        let mut lens = s.clone();
        lens[0] = 1;
        let w = d.window(t, &starts, &lens)?;
        d.reshape(w, &s[1..])
    };
    let rows = |d: &mut DiffGraph, t: NodeId, lo: usize| -> AResult<NodeId> {
        let s = d.shape(t).to_vec();
        let mut starts = vec![0; s.len()];
        starts[0] = lo;
        let mut lens = s.clone();
        lens[0] = t_len;
        d.window(t, &starts, &lens)
    };
    let prev: Vec<NodeId> = traj.iter().map(|&t| rows(d, t, prev_lo)).collect::<AResult<_>>()?;
    let g_steps = rows(d, ct, prev_lo)?;
    let g_init = row(d, ct, init_idx)?;
    // Backward body: inputs [lam (nc), gp_acc (np), gx (nx), s_t (nc), x_t (nx), G_t, p (np)].
    let bv = vjp_graph_inner(body, false)?;
    let mut w = DiffGraph::new(&format!("{}_vjp_scan", body.name));
    let lam: Vec<NodeId> = (0..nc).map(|i| w.input(&format!("lam{}", i), bin(i).dtype, &bin(i).shape)).collect();
    let gpa: Vec<NodeId> = (0..np).map(|j| w.input(&format!("gp{}", j), bin(nc + nx + j).dtype, &bin(nc + nx + j).shape)).collect();
    for k in 0..nx {
        w.input(&format!("gx{}", k), bin(nc + k).dtype, &bin(nc + k).shape);
    }
    let st: Vec<NodeId> = (0..nc).map(|i| w.input(&format!("s{}", i), bin(i).dtype, &bin(i).shape)).collect();
    let xt: Vec<NodeId> = (0..nx).map(|k| w.input(&format!("x{}", k), bin(nc + k).dtype, &bin(nc + k).shape)).collect();
    let cb = bin(spec.component);
    let gt = w.input("g_t", cb.dtype, &cb.shape);
    let pw: Vec<NodeId> = (0..np).map(|j| w.input(&format!("p{}", j), bin(nc + nx + j).dtype, &bin(nc + nx + j).shape)).collect();
    let args: Vec<NodeId> = st.iter().chain(&xt).chain(&pw).chain(&lam).copied().collect();
    let bo = inline_graph(&mut w, &bv, &args)?; // [ct carries (nc), ct xs (nx), ct params (np)]
    let mut wouts = Vec::with_capacity(nc + np + nx);
    for i in 0..nc {
        wouts.push(if i == spec.component { w.add(bo[i], gt)? } else { bo[i] });
    }
    for j in 0..np {
        wouts.push(w.add(gpa[j], bo[nc + nx + j])?);
    }
    // The gx slots are write-only: each step overwrites them with its x_t cotangent.
    wouts.extend((0..nx).map(|k| bo[nc + k]));
    w.outputs = wouts;
    let w = Rc::new(w);
    // Initial backward carries.
    let mut init = Vec::with_capacity(nc + np + nx);
    for i in 0..nc {
        init.push(if i == spec.component {
            g_init
        } else {
            let b = bin(i);
            d.full(b.dtype, &b.shape, 0.0)?
        });
    }
    for j in 0..np {
        let b = bin(nc + nx + j);
        init.push(d.full(b.dtype, &b.shape, 0.0)?);
    }
    for k in 0..nx {
        let b = bin(nc + k);
        init.push(d.full(b.dtype, &b.shape, 0.0)?);
    }
    let mut bxs = prev.clone();
    bxs.extend_from_slice(xs);
    bxs.push(g_steps);
    let mut out = Vec::new();
    for i in 0..nc {
        if act(i) {
            let r = d.scan(w.clone(), &init, &bxs, params, t_len, !spec.reverse, i)?;
            out.push((i, row(d, r, final_idx)?));
        }
    }
    for k in 0..nx {
        if act(nc + k) {
            let r = d.scan(w.clone(), &init, &bxs, params, t_len, !spec.reverse, nc + np + k)?;
            out.push((nc + k, rows(d, r, prev_lo)?));
        }
    }
    for j in 0..np {
        if act(nc + nx + j) {
            let r = d.scan(w.clone(), &init, &bxs, params, t_len, !spec.reverse, nc + j)?;
            out.push((nc + nx + j, row(d, r, final_idx)?));
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Numeric entry points
// ---------------------------------------------------------------------------

/// `(primal outputs, tangent outputs)` of `g` at `primals` along `tangents`.
pub fn jvp(g: &DiffGraph, primals: &[TensorVal], tangents: &[TensorVal]) -> AResult<(Vec<TensorVal>, Vec<TensorVal>)> {
    let j = jvp_graph(g)?;
    let mut args = primals.to_vec();
    args.extend_from_slice(tangents);
    let mut outs = j.eval(&args)?;
    let tans = outs.split_off(g.outputs.len());
    Ok((outs, tans))
}

/// `(primal outputs, input cotangents)` of `g` at `primals` for output
/// cotangents `cotangents`.
pub fn vjp(g: &DiffGraph, primals: &[TensorVal], cotangents: &[TensorVal]) -> AResult<(Vec<TensorVal>, Vec<TensorVal>)> {
    let v = vjp_graph(g)?;
    let mut args = primals.to_vec();
    args.extend_from_slice(cotangents);
    let mut outs = v.eval(&args)?;
    let cts = outs.split_off(g.outputs.len());
    Ok((outs, cts))
}

/// Scalar loss and its gradient with respect to every input.
pub fn value_and_grad(g: &DiffGraph, primals: &[TensorVal]) -> AResult<(TensorVal, Vec<TensorVal>)> {
    let mut outs = value_and_grad_graph(g)?.eval(primals)?;
    let grads = outs.split_off(1);
    let value = outs.pop().ok_or_else(|| AdError::Graph("value_and_grad produced no value".into()))?;
    Ok((value, grads))
}

/// Gradient of a scalar loss with respect to every input.
pub fn grad(g: &DiffGraph, primals: &[TensorVal]) -> AResult<Vec<TensorVal>> {
    Ok(value_and_grad(g, primals)?.1)
}

/// The `@exact` check: every live op must be strict (no reassociating
/// contraction), including inside scan bodies.
pub fn validate_exact(g: &DiffGraph) -> Result<(), ExactError> {
    match g.fast_contractions().into_iter().next() {
        None => Ok(()),
        Some((graph, node, op)) => Err(ExactError::FastContraction { graph, node, op }),
    }
}

// ---------------------------------------------------------------------------
// Finite `multi` enumeration
// ---------------------------------------------------------------------------

/// A continuation of a `multi` program, building graph nodes for one branch.
pub type Cont<T> = Rc<dyn Fn(&mut DiffGraph, T) -> AResult<Multi>>;

/// A `multi`-effect program as the compiler sees it after handler
/// resolution: a tree of `multi` ops over finite index sets and pure results.
pub enum Multi {
    /// A pure result.
    Pure(NodeId),
    /// `flip(p)` over `Fin[2]` (`true` has weight `p`).
    Flip { p: NodeId, k: Cont<bool> },
    /// `categorical(probs)` over `Fin[K]` (`probs` has static shape `[K]`).
    Categorical { probs: NodeId, k: Cont<usize> },
    /// A `multi` op whose index set is unbounded (e.g. `geometric`, `poisson`).
    Unbounded { op: String },
    /// A continuation that re-enters the handled computation recursively.
    Recurse { op: String },
    /// An effect the finite handler does not interpret. Only allowed with an
    /// explicit `stop_gradient` (its value then enters as data).
    Outer { effect: String, sample: NodeId, stop_gradient: bool, k: Cont<NodeId> },
}

/// A static finite `multi` handler that enumerates every branch.
#[derive(Clone, Copy, Debug)]
pub struct FiniteMulti {
    /// Bound on the total number of enumerated branches.
    pub max_branches: usize,
}

impl Default for FiniteMulti {
    fn default() -> Self {
        FiniteMulti { max_branches: 4096 }
    }
}

/// Unroll a finite `multi` program into exact [`DiffOp::FiniteEnum`] marginals.
pub fn enumerate_multi(g: &mut DiffGraph, prog: Multi, h: &FiniteMulti) -> AResult<NodeId> {
    let mut count = 0;
    enum_rec(g, prog, h, &mut count)
}

fn enum_rec(g: &mut DiffGraph, prog: Multi, h: &FiniteMulti, count: &mut usize) -> AResult<NodeId> {
    let mut grow = |k: usize| -> AResult<()> {
        *count = count.saturating_add(k);
        if *count > h.max_branches {
            return Err(AdError::UnboundedMulti(format!(
                "finite `multi` enumeration exceeds the static bound of {} branches",
                h.max_branches
            )));
        }
        Ok(())
    };
    match prog {
        Multi::Pure(n) => {
            g.check(n)?;
            Ok(n)
        }
        Multi::Flip { p, k } => {
            g.float(p, "flip probability")?;
            if !g.shape(p).is_empty() {
                return gerr("flip probability must be rank 0".into());
            }
            grow(2)?;
            let one = g.scalar(g.dtype(p), 1.0)?;
            let q = g.sub(one, p)?;
            let p1 = g.reshape(p, &[1])?;
            let q1 = g.reshape(q, &[1])?;
            let w = g.concatenate(&[p1, q1], 0)?;
            let t = k(g, true)?;
            let bt = enum_rec(g, t, h, count)?;
            let f = k(g, false)?;
            let bf = enum_rec(g, f, h, count)?;
            g.finite_enum(w, &[bt, bf])
        }
        Multi::Categorical { probs, k } => {
            g.float(probs, "categorical probabilities")?;
            let kk = match g.shape(probs) {
                [kk] => *kk,
                s => return gerr(format!("categorical probabilities must be rank 1, got {:?}", s)),
            };
            grow(kk)?;
            let mut branches = Vec::with_capacity(kk);
            for i in 0..kk {
                let b = k(g, i)?;
                branches.push(enum_rec(g, b, h, count)?);
            }
            g.finite_enum(probs, &branches)
        }
        Multi::Unbounded { op } => Err(AdError::UnboundedMulti(format!(
            "`multi` op `{}` ranges over an unbounded index set; exact enumeration needs a finite `Ix` such as `Fin[K]`",
            op
        ))),
        Multi::Recurse { op } => Err(AdError::UnboundedMulti(format!(
            "recursive `multi` continuation through `{}` cannot be statically unrolled; enumerate a bounded, non-recursive handler",
            op
        ))),
        Multi::Outer { effect, sample, stop_gradient, k } => {
            if !stop_gradient {
                return Err(AdError::OuterEffect(format!(
                    "effect `{}` escapes the finite `multi` handler; handle it or write `stop_gradient` explicitly (REINFORCE)",
                    effect
                )));
            }
            let e = g.outer_effect(&effect, sample)?;
            let s = g.stop_gradient(e)?;
            let next = k(g, s)?;
            enum_rec(g, next, h, count)
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Deterministic generator in `[-1, 1)`.
    pub(crate) struct Lcg(pub u64);

    impl Lcg {
        pub(crate) fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }

        pub(crate) fn tensor(&mut self, shape: &[usize], lo: f64, hi: f64) -> TensorVal {
            let n: usize = shape.iter().product();
            let v = (0..n).map(|_| lo + (self.next() + 1.0) * 0.5 * (hi - lo)).collect();
            TensorVal::from_f64(shape, v).unwrap()
        }

        /// Values with magnitude in `[lo, hi]` and random sign (away from kinks).
        pub(crate) fn signed(&mut self, shape: &[usize], lo: f64, hi: f64) -> TensorVal {
            let n: usize = shape.iter().product();
            let v = (0..n)
                .map(|_| {
                    let m = lo + (self.next() + 1.0) * 0.5 * (hi - lo);
                    if self.next() < 0.0 {
                        -m
                    } else {
                        m
                    }
                })
                .collect();
            TensorVal::from_f64(shape, v).unwrap()
        }
    }

    pub(crate) fn inner(a: &TensorVal, b: &TensorVal) -> f64 {
        a.to_f64_vec().iter().zip(b.to_f64_vec()).map(|(x, y)| x * y).sum()
    }

    pub(crate) fn perturb(t: &TensorVal, i: usize, h: f64) -> TensorVal {
        let mut v = t.to_f64_vec();
        v[i] += h;
        TensorVal::from_f64(t.shape(), v).unwrap()
    }

    /// Central finite-difference gradient of a scalar graph w.r.t. every float
    /// input, compared with the AD gradient (`|fd - ad| <= tol * max(1, |fd|)`).
    pub(crate) fn check_grad_fd(g: &DiffGraph, args: &[TensorVal], tol: f64) -> Vec<TensorVal> {
        let (_, grads) = value_and_grad(g, args).unwrap();
        let h = 1e-6;
        for (k, a) in args.iter().enumerate() {
            if a.dtype() != DType::F64 {
                continue;
            }
            for i in 0..a.numel() {
                let mut plus = args.to_vec();
                plus[k] = perturb(a, i, h);
                let mut minus = args.to_vec();
                minus[k] = perturb(a, i, -h);
                let fp = g.eval(&plus).unwrap()[0].to_f64_vec()[0];
                let fm = g.eval(&minus).unwrap()[0].to_f64_vec()[0];
                let fd = (fp - fm) / (2.0 * h);
                let ad = grads[k].to_f64_vec()[i];
                assert!(
                    (fd - ad).abs() <= tol * fd.abs().max(1.0),
                    "`{}` input {} elem {}: fd {} vs ad {}",
                    g.name,
                    k,
                    i,
                    fd,
                    ad
                );
            }
        }
        grads
    }

    pub(crate) struct Case {
        pub(crate) name: &'static str,
        pub(crate) args: Vec<TensorVal>,
        build: Box<dyn Fn(&mut DiffGraph, &[NodeId]) -> AResult<NodeId>>,
    }

    pub(crate) fn graph_of(c: &Case) -> DiffGraph {
        let mut g = DiffGraph::new(c.name);
        let ins: Vec<NodeId> = c.args.iter().enumerate().map(|(i, a)| g.input(&format!("a{}", i), a.dtype(), a.shape())).collect();
        let out = (c.build)(&mut g, &ins).unwrap_or_else(|e| panic!("{}: {}", c.name, e));
        g.set_outputs(&[out]).unwrap();
        g
    }

    pub(crate) fn cases() -> Vec<Case> {
        let mut r = Lcg(42);
        let c = |name: &'static str, args: Vec<TensorVal>, f: Box<dyn Fn(&mut DiffGraph, &[NodeId]) -> AResult<NodeId>>| Case {
            name,
            args,
            build: f,
        };
        let idx = TensorVal::from_i64(&[4], vec![3, 0, 3, 1]).unwrap();
        let idx2 = idx.clone();
        let idx3 = idx.clone();
        let cond = TensorVal::from_bool(&[2, 3], vec![true, false, true, false, false, true]).unwrap();
        let body = {
            let mut b = DiffGraph::new("rnn_cell");
            let h = b.input("h", DType::F64, &[3]);
            let x = b.input("x", DType::F64, &[3]);
            let w = b.input("w", DType::F64, &[3, 3]);
            let hw = b.dot_general(h, w, DotDims { lhs_contract: vec![0], rhs_contract: vec![0], ..DotDims::default() }).unwrap();
            let s = b.add(hw, x).unwrap();
            let o = b.tanh(s).unwrap();
            b.set_outputs(&[o]).unwrap();
            Rc::new(b)
        };
        let body2 = body.clone();
        vec![
            c("add_bcast", vec![r.tensor(&[2, 3], -1.0, 1.0), r.tensor(&[3], -1.0, 1.0)], Box::new(|g, a| g.add(a[0], a[1]))),
            c("sub_bcast", vec![r.tensor(&[2, 1], -1.0, 1.0), r.tensor(&[3], -1.0, 1.0)], Box::new(|g, a| g.sub(a[0], a[1]))),
            c("mul_bcast", vec![r.tensor(&[2, 3], -1.0, 1.0), r.tensor(&[1, 3], -1.0, 1.0)], Box::new(|g, a| g.mul(a[0], a[1]))),
            c("div_bcast", vec![r.tensor(&[2, 3], -1.0, 1.0), r.tensor(&[3], 0.5, 2.0)], Box::new(|g, a| g.div(a[0], a[1]))),
            c("neg", vec![r.tensor(&[4], -1.0, 1.0)], Box::new(|g, a| g.neg(a[0]))),
            c("abs", vec![r.signed(&[5], 0.1, 1.0)], Box::new(|g, a| g.abs(a[0]))),
            c("exp", vec![r.tensor(&[4], -1.0, 1.0)], Box::new(|g, a| g.exp(a[0]))),
            c("log", vec![r.tensor(&[4], 0.5, 2.0)], Box::new(|g, a| g.log(a[0]))),
            c("sqrt", vec![r.tensor(&[4], 0.5, 2.0)], Box::new(|g, a| g.sqrt(a[0]))),
            c("tanh", vec![r.tensor(&[4], -1.0, 1.0)], Box::new(|g, a| g.tanh(a[0]))),
            c("sin", vec![r.tensor(&[4], -2.0, 2.0)], Box::new(|g, a| g.sin(a[0]))),
            c("cos", vec![r.tensor(&[4], -2.0, 2.0)], Box::new(|g, a| g.cos(a[0]))),
            c("relu", vec![r.signed(&[6], 0.1, 1.0)], Box::new(|g, a| g.relu(a[0]))),
            c("pow", vec![r.tensor(&[2, 3], 0.5, 2.0), r.tensor(&[3], -1.5, 2.5)], Box::new(|g, a| g.pow(a[0], a[1]))),
            c("matmul", vec![r.tensor(&[2, 3], -1.0, 1.0), r.tensor(&[3, 4], -1.0, 1.0)], Box::new(|g, a| g.matmul(a[0], a[1]))),
            c("bmm_bcast", vec![r.tensor(&[2, 2, 3], -1.0, 1.0), r.tensor(&[3, 2], -1.0, 1.0)], Box::new(|g, a| g.bmm(a[0], a[1]))),
            c("dot", vec![r.tensor(&[3], -1.0, 1.0), r.tensor(&[3], -1.0, 1.0)], Box::new(|g, a| g.dot(a[0], a[1]))),
            c(
                "dot_general",
                vec![r.tensor(&[2, 3, 4], -1.0, 1.0), r.tensor(&[4, 2, 5], -1.0, 1.0)],
                Box::new(|g, a| g.dot_general(a[0], a[1], DotDims { lhs_batch: vec![0], rhs_batch: vec![1], lhs_contract: vec![2], rhs_contract: vec![0] })),
            ),
            c(
                "dot_general_multi_contract",
                vec![r.tensor(&[3, 2, 4], -1.0, 1.0), r.tensor(&[4, 5, 3], -1.0, 1.0)],
                Box::new(|g, a| g.dot_general(a[0], a[1], DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![2, 0], rhs_contract: vec![0, 2] })),
            ),
            c(
                "conv2d_bias",
                vec![r.tensor(&[2, 2, 5, 5], -1.0, 1.0), r.tensor(&[3, 2, 3, 3], -1.0, 1.0), r.tensor(&[3], -1.0, 1.0)],
                Box::new(|g, a| g.conv2d(a[0], a[1], Some(a[2]), ConvCfg::new([2, 1], [(1, 0), (1, 1)]))),
            ),
            c(
                "conv2d_backward_input",
                vec![r.tensor(&[1, 2, 2, 3], -1.0, 1.0), r.tensor(&[2, 3, 2, 2], -1.0, 1.0)],
                Box::new(|g, a| g.conv2d_backward_input(a[0], a[1], ConvCfg::new([2, 1], [(1, 0), (0, 1)]), [3, 3])),
            ),
            c(
                "conv2d_backward_weight",
                vec![r.tensor(&[1, 3, 3, 3], -1.0, 1.0), r.tensor(&[1, 2, 2, 3], -1.0, 1.0)],
                Box::new(|g, a| g.conv2d_backward_weight(a[0], a[1], ConvCfg::new([2, 1], [(1, 0), (0, 1)]), [2, 2])),
            ),
            c(
                "gather_axis0",
                vec![r.tensor(&[5, 3], -1.0, 1.0)],
                Box::new(move |g, a| {
                    let i = g.constant(idx.clone());
                    g.gather(a[0], i, 0)
                }),
            ),
            c(
                "gather_axis1",
                vec![r.tensor(&[2, 5], -1.0, 1.0)],
                Box::new(move |g, a| {
                    let i = g.constant(idx2.clone());
                    g.gather(a[0], i, 1)
                }),
            ),
            c(
                "scatter_add",
                vec![r.tensor(&[4, 3], -1.0, 1.0)],
                Box::new(move |g, a| {
                    let i = g.constant(idx3.clone());
                    g.scatter_add(i, a[0], 0, &[5, 3])
                }),
            ),
            c("concatenate", vec![r.tensor(&[2, 3], -1.0, 1.0), r.tensor(&[2, 2], -1.0, 1.0)], Box::new(|g, a| g.concatenate(&[a[0], a[1], a[0]], 1))),
            c(
                "select_bcast",
                vec![r.tensor(&[2, 3], -1.0, 1.0), r.tensor(&[3], -1.0, 1.0)],
                Box::new(move |g, a| {
                    let k = g.constant(cond.clone());
                    g.select(k, a[0], a[1])
                }),
            ),
            c("reshape", vec![r.tensor(&[2, 3], -1.0, 1.0)], Box::new(|g, a| g.reshape(a[0], &[3, 2]))),
            c("transpose", vec![r.tensor(&[2, 3, 4], -1.0, 1.0)], Box::new(|g, a| g.transpose(a[0], &[2, 0, 1]))),
            c("window", vec![r.tensor(&[4, 5], -1.0, 1.0)], Box::new(|g, a| g.window(a[0], &[1, 2], &[2, 3]))),
            c("pad", vec![r.tensor(&[2, 3], -1.0, 1.0)], Box::new(|g, a| g.pad(a[0], &[1, 0], &[0, 2]))),
            c("broadcast_to", vec![r.tensor(&[3, 1], -1.0, 1.0)], Box::new(|g, a| g.broadcast_to(a[0], &[2, 3, 4]))),
            c("unbroadcast_to", vec![r.tensor(&[2, 3, 4], -1.0, 1.0)], Box::new(|g, a| g.unbroadcast_to(a[0], &[3, 1]))),
            c("sum_strict", vec![r.tensor(&[2, 3, 2], -1.0, 1.0)], Box::new(|g, a| g.sum_strict(a[0], &[1]))),
            c("reduce_sum", vec![r.tensor(&[2, 3, 2], -1.0, 1.0)], Box::new(|g, a| g.reduce_sum(a[0], &[0, 2]))),
            c("softmax", vec![r.tensor(&[2, 4], -2.0, 2.0)], Box::new(|g, a| g.softmax(a[0], 1))),
            c("softmax_axis0", vec![r.tensor(&[3, 2], -2.0, 2.0)], Box::new(|g, a| g.softmax(a[0], 0))),
            c(
                "layernorm",
                vec![r.tensor(&[2, 4], -2.0, 2.0), r.tensor(&[4], 0.5, 1.5), r.tensor(&[4], -0.5, 0.5)],
                Box::new(|g, a| g.layernorm(a[0], a[1], a[2], 1e-5)),
            ),
            c(
                "finite_enum",
                vec![r.tensor(&[3], 0.1, 0.6), r.tensor(&[2], -1.0, 1.0)],
                Box::new(|g, a| {
                    let two = g.scalar(DType::F64, 2.0)?;
                    let b0 = g.mul(a[1], two)?;
                    let b1 = g.sin(a[1])?;
                    let b2 = g.mul(a[1], a[1])?;
                    g.finite_enum(a[0], &[b0, b1, b2])
                }),
            ),
            c(
                "scan_forward",
                vec![r.tensor(&[3], -0.5, 0.5), r.tensor(&[4, 3], -0.5, 0.5), r.tensor(&[3, 3], -0.8, 0.8)],
                Box::new(move |g, a| g.scan(body.clone(), &[a[0]], &[a[1]], &[a[2]], 4, false, 0)),
            ),
            c(
                "scan_reverse",
                vec![r.tensor(&[3], -0.5, 0.5), r.tensor(&[3, 3], -0.5, 0.5), r.tensor(&[3, 3], -0.8, 0.8)],
                Box::new(move |g, a| g.scan(body2.clone(), &[a[0]], &[a[1]], &[a[2]], 3, true, 0)),
            ),
        ]
    }

    /// Every op: the VJP matches central finite differences of `<w, F(x)>`, and
    /// forward and reverse mode agree: `<w, J v> == <J^T w, v>`.
    #[test]
    fn every_op_vjp_matches_fd_and_jvp_agrees() {
        let cs = cases();
        assert!(cs.len() >= 40);
        for c in &cs {
            let g = graph_of(c);
            let out = g.eval(&c.args).unwrap();
            let mut r = Lcg(7);
            let w = r.tensor(out[0].shape(), -1.0, 1.0);
            // Scalarized graph L(x) = sum(F(x) * w) for the FD check.
            let mut s = graph_of(c);
            let f = s.outputs()[0];
            let wn = s.constant(w.clone());
            let m = s.mul(f, wn).unwrap();
            let l = s.reduce_sum_all(m).unwrap();
            s.set_outputs(&[l]).unwrap();
            let grads = check_grad_fd(&s, &c.args, 1e-6);
            // VJP graph agrees with the scalarized gradient.
            let (_, cts) = vjp(&g, &c.args, &[w.clone()]).unwrap();
            for (a, b) in cts.iter().zip(&grads) {
                assert!(a.to_f64_vec().iter().zip(b.to_f64_vec()).all(|(x, y)| (x - y).abs() < 1e-12), "{}", c.name);
            }
            // JVP/VJP dot-product test.
            let tangents: Vec<TensorVal> = c.args.iter().map(|a| r.tensor(a.shape(), -1.0, 1.0)).collect();
            let (prim, tans) = jvp(&g, &c.args, &tangents).unwrap();
            assert_eq!(prim[0], out[0], "{}: jvp primal", c.name);
            let lhs = inner(&w, &tans[0]);
            let rhs: f64 = cts.iter().zip(&tangents).map(|(a, b)| inner(a, b)).sum();
            assert!((lhs - rhs).abs() <= 1e-10 * lhs.abs().max(1.0), "{}: <w, Jv> {} vs <J^T w, v> {}", c.name, lhs, rhs);
        }
    }

    #[test]
    fn stop_gradient_zeroes_tangent_and_cotangent() {
        let mut g = DiffGraph::new("sg");
        let x = g.input("x", DType::F64, &[3]);
        let s = g.stop_gradient(x).unwrap();
        let m = g.mul(x, s).unwrap();
        let l = g.reduce_sum_all(m).unwrap();
        g.set_outputs(&[l]).unwrap();
        let xv = TensorVal::from_f64(&[3], vec![1.0, -2.0, 3.0]).unwrap();
        let gr = grad(&g, &[xv.clone()]).unwrap();
        assert_eq!(gr[0].to_f64_vec(), vec![1.0, -2.0, 3.0], "d/dx x*sg(x) = sg(x), not 2x");
        let (_, t) = jvp(&g, &[xv.clone()], &[TensorVal::ones(DType::F64, &[3]).unwrap()]).unwrap();
        assert_eq!(t[0].to_f64_vec(), vec![2.0]);
        let mut h = DiffGraph::new("sg_only");
        let x = h.input("x", DType::F64, &[3]);
        let s = h.stop_gradient(x).unwrap();
        let l = h.reduce_sum_all(s).unwrap();
        h.set_outputs(&[l]).unwrap();
        assert_eq!(grad(&h, &[xv.clone()]).unwrap()[0].to_f64_vec(), vec![0.0; 3]);
        let (_, t) = jvp(&h, &[xv.clone()], &[TensorVal::ones(DType::F64, &[3]).unwrap()]).unwrap();
        assert_eq!(t[0].to_f64_vec(), vec![0.0]);
    }

    /// Council Stage-2 falsifier: the unselected branch holds `inf` and `NaN`,
    /// so the downstream cotangent there is `inf`/`NaN`. A multiplicative mask
    /// would give `0 * NaN = NaN`; the double-masked select gives exact zeros.
    #[test]
    fn double_masked_select_grad_with_inf_and_nan_in_unselected_branch() {
        let cond = TensorVal::from_bool(&[4], vec![true, false, true, false]).unwrap();
        let bad = TensorVal::from_f64(&[4], vec![0.0, f64::INFINITY, 0.0, f64::NAN]).unwrap();
        let xv = TensorVal::from_f64(&[4], vec![1.5, 2.0, -0.5, 3.0]).unwrap();
        for square in [true, false] {
            let mut g = DiffGraph::new("masked");
            let x = g.input("x", DType::F64, &[4]);
            let c = g.constant(cond.clone());
            let b = g.constant(bad.clone());
            let s = g.select(c, x, b).unwrap();
            let h = if square { g.mul(s, s).unwrap() } else { g.sin(s).unwrap() };
            let l = g.reduce_sum_all(h).unwrap();
            g.set_outputs(&[l]).unwrap();
            let (v, gr) = value_and_grad(&g, &[xv.clone()]).unwrap();
            assert!(!v.to_f64_vec()[0].is_finite(), "the loss itself is poisoned");
            let gv = gr[0].to_f64_vec();
            assert!(gv.iter().all(|x| x.is_finite()), "gradient must have zero NaNs: {:?}", gv);
            let expect: Vec<f64> = if square { vec![3.0, 0.0, -1.0, 0.0] } else { vec![1.5f64.cos(), 0.0, (-0.5f64).cos(), 0.0] };
            assert_eq!(gv, expect);
            // The naive multiplicative mask is the falsifier.
            let naive = 0.0 * f64::NAN;
            assert!(naive.is_nan());
        }
        // Double `where` through a log: unselected y <= 0 stays out of the gradient.
        let mut g = DiffGraph::new("double_where");
        let x = g.input("x", DType::F64, &[4]);
        let y = g.input("y", DType::F64, &[4]);
        let c = g.constant(cond.clone());
        let ones = g.full(DType::F64, &[4], 1.0).unwrap();
        let safe = g.select(c, ones, y).unwrap();
        let lg = g.log(safe).unwrap();
        let s = g.select(c, x, lg).unwrap();
        let l = g.reduce_sum_all(s).unwrap();
        g.set_outputs(&[l]).unwrap();
        let yv = TensorVal::from_f64(&[4], vec![0.0, 2.0, -1.0, 4.0]).unwrap();
        let gr = grad(&g, &[xv.clone(), yv.clone()]).unwrap();
        assert_eq!(gr[0].to_f64_vec(), vec![1.0, 0.0, 1.0, 0.0]);
        assert_eq!(gr[1].to_f64_vec(), vec![0.0, 0.5, 0.0, 0.25]);
        // Forward mode: the unselected tangent dy/0 = inf never mixes in.
        let mut g = DiffGraph::new("jvp_masked");
        let x = g.input("x", DType::F64, &[4]);
        let y = g.input("y", DType::F64, &[4]);
        let c = g.constant(cond);
        let lg = g.log(y).unwrap();
        let s = g.select(c, x, lg).unwrap();
        g.set_outputs(&[s]).unwrap();
        let (_, t) = jvp(&g, &[xv, yv], &[TensorVal::ones(DType::F64, &[4]).unwrap(), TensorVal::ones(DType::F64, &[4]).unwrap()]).unwrap();
        assert_eq!(t[0].to_f64_vec(), vec![1.0, 0.5, 1.0, 0.25]);
    }

    #[test]
    fn higher_order_grad_of_grad() {
        // d2/dx2 x^3 = 6x
        let mut f = DiffGraph::new("cube");
        let x = f.input("x", DType::F64, &[]);
        let three = f.scalar(DType::F64, 3.0).unwrap();
        let y = f.pow(x, three).unwrap();
        f.set_outputs(&[y]).unwrap();
        let g1 = grad_graph(&f, 0).unwrap();
        let g2 = grad_graph(&g1, 0).unwrap();
        let g3 = grad_graph(&g2, 0).unwrap();
        for xv in [1.7, -0.3, 2.0] {
            let a = [TensorVal::scalar_f64(xv)];
            assert!((g1.eval(&a).unwrap()[0].to_f64_vec()[0] - 3.0 * xv * xv).abs() < 1e-12);
            assert!((g2.eval(&a).unwrap()[0].to_f64_vec()[0] - 6.0 * xv).abs() < 1e-12, "x^3'' at {}", xv);
            assert!((g3.eval(&a).unwrap()[0].to_f64_vec()[0] - 6.0).abs() < 1e-12);
        }
        // d2/dx2 exp(x) = exp(x)
        let mut e = DiffGraph::new("exp");
        let x = e.input("x", DType::F64, &[]);
        let y = e.exp(x).unwrap();
        e.set_outputs(&[y]).unwrap();
        let e2 = grad_graph(&grad_graph(&e, 0).unwrap(), 0).unwrap();
        for xv in [0.0, 1.3, -2.0] {
            let got = e2.eval(&[TensorVal::scalar_f64(xv)]).unwrap()[0].to_f64_vec()[0];
            assert!((got - xv.exp()).abs() < 1e-12 * xv.exp().max(1.0));
        }
        // Hessian-vector product via jvp of grad, on a tensor function.
        let mut h = DiffGraph::new("quartic");
        let x = h.input("x", DType::F64, &[3]);
        let sq = h.mul(x, x).unwrap();
        let q = h.mul(sq, sq).unwrap();
        let s = h.sin(x).unwrap();
        let t = h.add(q, s).unwrap();
        let l = h.reduce_sum_all(t).unwrap();
        h.set_outputs(&[l]).unwrap();
        let gh = grad_graph(&h, 0).unwrap();
        let xv = TensorVal::from_f64(&[3], vec![0.5, -1.0, 2.0]).unwrap();
        let v = TensorVal::from_f64(&[3], vec![1.0, 2.0, -1.0]).unwrap();
        let (_, hv) = jvp(&gh, &[xv.clone()], &[v.clone()]).unwrap();
        let want: Vec<f64> = xv.to_f64_vec().iter().zip(v.to_f64_vec()).map(|(x, v)| (12.0 * x * x - x.sin()) * v).collect();
        for (a, b) in hv[0].to_f64_vec().iter().zip(&want) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn outer_effect_requires_explicit_stop_gradient() {
        let mut g = DiffGraph::new("reinforce");
        let theta = g.input("theta", DType::F64, &[2]);
        let sample = g.input("sample", DType::F64, &[2]);
        let e = g.outer_effect("Rand", sample).unwrap();
        let m = g.mul(theta, e).unwrap();
        let l = g.reduce_sum_all(m).unwrap();
        g.set_outputs(&[l]).unwrap();
        for err in [vjp_graph(&g).unwrap_err(), jvp_graph(&g).unwrap_err(), value_and_grad_graph(&g).unwrap_err()] {
            assert_eq!(err.code(), "E_AD_OUTER_EFFECT");
            assert!(err.to_string().contains("stop_gradient"));
        }
        // Evaluation itself is fine (the host supplied the sample).
        let args = [TensorVal::from_f64(&[2], vec![1.0, 2.0]).unwrap(), TensorVal::from_f64(&[2], vec![3.0, 4.0]).unwrap()];
        assert_eq!(g.eval(&args).unwrap()[0].to_f64_vec(), vec![11.0]);
        // With an explicit stop_gradient the sample is data: d/dtheta = sample.
        let mut h = DiffGraph::new("reinforce_sg");
        let theta = h.input("theta", DType::F64, &[2]);
        let sample = h.input("sample", DType::F64, &[2]);
        let e = h.outer_effect("Rand", sample).unwrap();
        let s = h.stop_gradient(e).unwrap();
        let m = h.mul(theta, s).unwrap();
        let l = h.reduce_sum_all(m).unwrap();
        h.set_outputs(&[l]).unwrap();
        let gr = grad(&h, &args).unwrap();
        assert_eq!(gr[0].to_f64_vec(), vec![3.0, 4.0]);
        assert_eq!(gr[1].to_f64_vec(), vec![0.0, 0.0]);
    }

    #[test]
    fn finite_multi_rejects_unbounded_recursive_and_outer() {
        let h = FiniteMulti::default();
        let mut g = DiffGraph::new("m");
        let err = enumerate_multi(&mut g, Multi::Unbounded { op: "geometric".into() }, &h).unwrap_err();
        assert_eq!(err.code(), "E_AD_UNBOUNDED_MULTI");
        let p = g.input("p", DType::F64, &[]);
        let prog = Multi::Flip { p, k: Rc::new(|_, _| Ok(Multi::Recurse { op: "walk".into() })) };
        assert_eq!(enumerate_multi(&mut g, prog, &h).unwrap_err().code(), "E_AD_UNBOUNDED_MULTI");
        // Exponential blow-up past the static bound is unbounded too.
        fn chain(depth: usize, p: NodeId) -> Multi {
            if depth == 0 {
                return Multi::Pure(p);
            }
            Multi::Flip { p, k: Rc::new(move |_, _| Ok(chain(depth - 1, p))) }
        }
        let small = FiniteMulti { max_branches: 64 };
        assert_eq!(enumerate_multi(&mut g, chain(10, p), &small).unwrap_err().code(), "E_AD_UNBOUNDED_MULTI");
        assert!(enumerate_multi(&mut g, chain(4, p), &small).is_ok());
        let s = g.input("s", DType::F64, &[]);
        let outer = |sg: bool| Multi::Outer {
            effect: "Rand".into(),
            sample: s,
            stop_gradient: sg,
            k: Rc::new(|_, v| Ok(Multi::Pure(v))),
        };
        assert_eq!(enumerate_multi(&mut g, outer(false), &h).unwrap_err().code(), "E_AD_OUTER_EFFECT");
        assert!(enumerate_multi(&mut g, outer(true), &h).is_ok());
    }

    #[test]
    fn flip_enumeration_is_exact_and_differentiable() {
        // E[f] with b ~ flip(p): f(true) = theta^2, f(false) = 3 theta.
        let mut g = DiffGraph::new("flip");
        let p = g.input("p", DType::F64, &[]);
        let theta = g.input("theta", DType::F64, &[]);
        let prog = Multi::Flip {
            p,
            k: Rc::new(move |g, b| {
                Ok(Multi::Pure(if b {
                    g.mul(theta, theta)?
                } else {
                    let three = g.scalar(DType::F64, 3.0)?;
                    g.mul(three, theta)?
                }))
            }),
        };
        let m = enumerate_multi(&mut g, prog, &FiniteMulti::default()).unwrap();
        g.set_outputs(&[m]).unwrap();
        let (pv, tv) = (0.3, 1.5);
        let args = [TensorVal::scalar_f64(pv), TensorVal::scalar_f64(tv)];
        let (v, gr) = value_and_grad(&g, &args).unwrap();
        assert!((v.to_f64_vec()[0] - (pv * tv * tv + (1.0 - pv) * 3.0 * tv)).abs() < 1e-15);
        assert!((gr[0].to_f64_vec()[0] - (tv * tv - 3.0 * tv)).abs() < 1e-12);
        assert!((gr[1].to_f64_vec()[0] - (2.0 * pv * tv + 3.0 * (1.0 - pv))).abs() < 1e-12);
        check_grad_fd(&g, &args, 1e-6);
    }

    #[test]
    fn exact_rejects_fast_contractions() {
        let mut g = DiffGraph::new("strict");
        let x = g.input("x", DType::F64, &[3]);
        let y = g.mul(x, x).unwrap();
        let s = g.sum_strict_all(y).unwrap();
        g.set_outputs(&[s]).unwrap();
        assert_eq!(validate_exact(&g), Ok(()));
        assert!(!DiffOp::SumStrict { axes: vec![0] }.is_fast_contraction());
        let mut h = DiffGraph::new("fast");
        let a = h.input("a", DType::F64, &[2, 2]);
        let m = h.matmul(a, a).unwrap();
        let s = h.sum_strict_all(m).unwrap();
        h.set_outputs(&[s]).unwrap();
        let err = validate_exact(&h).unwrap_err();
        assert_eq!(err.code(), "E_EXACT_FAST_CONTRACTION");
        assert!(err.to_string().contains("dot_general"));
        let mut k = DiffGraph::new("fast_sum");
        let a = k.input("a", DType::F64, &[4]);
        let s = k.reduce_sum_all(a).unwrap();
        k.set_outputs(&[s]).unwrap();
        assert!(validate_exact(&k).is_err());
        // Fast ops hidden inside a scan body are found too.
        let mut b = DiffGraph::new("body");
        let c = b.input("c", DType::F64, &[2]);
        let w = b.input("w", DType::F64, &[2, 2]);
        let cw = b.dot_general(c, w, DotDims { lhs_contract: vec![0], rhs_contract: vec![0], ..DotDims::default() }).unwrap();
        b.set_outputs(&[cw]).unwrap();
        let mut sc = DiffGraph::new("scan_outer");
        let c0 = sc.input("c0", DType::F64, &[2]);
        let w = sc.input("w", DType::F64, &[2, 2]);
        let t = sc.scan(Rc::new(b), &[c0], &[], &[w], 3, false, 0).unwrap();
        sc.set_outputs(&[t]).unwrap();
        match validate_exact(&sc) {
            Err(ExactError::FastContraction { graph, op, .. }) => {
                assert_eq!(graph, "body");
                assert_eq!(op, "dot_general");
            }
            other => panic!("expected a fast contraction, got {:?}", other),
        }
        // The gradient of a strict, broadcast-free program stays exact; the
        // gradient of a contraction inherits the rejection.
        assert_eq!(validate_exact(&value_and_grad_graph(&g).unwrap()), Ok(()));
        assert!(validate_exact(&value_and_grad_graph(&h).unwrap()).is_err());
    }

    #[test]
    fn graph_construction_and_eval_errors_are_values() {
        let mut g = DiffGraph::new("bad");
        let a = g.input("a", DType::F64, &[2, 3]);
        let b = g.input("b", DType::F64, &[4]);
        let i = g.input("i", DType::I64, &[2]);
        assert_eq!(g.add(a, b).unwrap_err().code(), "E_TENSOR_SHAPE");
        assert_eq!(g.matmul(a, a).unwrap_err().code(), "E_TENSOR_SHAPE");
        assert_eq!(g.exp(i).unwrap_err().code(), "E_AD_GRAPH");
        assert_eq!(g.add(a, i).unwrap_err().code(), "E_AD_GRAPH");
        assert_eq!(g.gather(a, a, 0).unwrap_err().code(), "E_AD_GRAPH");
        assert!(g.reshape(a, &[5]).is_err());
        assert!(g.window(a, &[1, 1], &[2, 2]).is_err());
        let gi = g.gather(a, i, 0).unwrap();
        g.set_outputs(&[gi]).unwrap();
        let args = [
            TensorVal::zeros(DType::F64, &[2, 3]).unwrap(),
            TensorVal::zeros(DType::F64, &[4]).unwrap(),
            TensorVal::from_i64(&[2], vec![0, 2]).unwrap(),
        ];
        assert_eq!(g.eval(&args).unwrap_err().code(), "E_TENSOR_BOUNDS", "gather never clamps");
        assert_eq!(g.eval(&args[..2]).unwrap_err().code(), "E_AD_GRAPH");
        let mut v = DiffGraph::new("vec");
        let x = v.input("x", DType::F64, &[2]);
        v.set_outputs(&[x]).unwrap();
        assert_eq!(value_and_grad_graph(&v).unwrap_err().code(), "E_AD_NOT_SCALAR");
        // Gradients w.r.t. integer inputs are zeros of that dtype.
        let mut e = DiffGraph::new("emb");
        let t = e.input("table", DType::F64, &[3, 2]);
        let ix = e.input("ix", DType::I64, &[2]);
        let r = e.gather(t, ix, 0).unwrap();
        let l = e.reduce_sum_all(r).unwrap();
        e.set_outputs(&[l]).unwrap();
        let gr = grad(&e, &[TensorVal::ones(DType::F64, &[3, 2]).unwrap(), TensorVal::from_i64(&[2], vec![2, 2]).unwrap()]).unwrap();
        assert_eq!(gr[0].to_f64_vec(), vec![0.0, 0.0, 0.0, 0.0, 2.0, 2.0]);
        assert_eq!(gr[1].dtype(), DType::I64);
    }

    #[test]
    fn scan_matches_unrolled_loop_and_reverse_scan_gradients() {
        let mut b = DiffGraph::new("affine");
        let c = b.input("c", DType::F64, &[2]);
        let acc = b.input("acc", DType::F64, &[]);
        let x = b.input("x", DType::F64, &[2]);
        let w = b.input("w", DType::F64, &[2]);
        let cw = b.mul(c, w).unwrap();
        let s = b.add(cw, x).unwrap();
        let n = b.sin(s).unwrap();
        let ss = b.reduce_sum_all(n).unwrap();
        let a2 = b.add(acc, ss).unwrap();
        b.set_outputs(&[n, a2]).unwrap();
        let body = Rc::new(b);
        let mut g = DiffGraph::new("two_carry_scan");
        let c0 = g.input("c0", DType::F64, &[2]);
        let a0 = g.input("a0", DType::F64, &[]);
        let xs = g.input("xs", DType::F64, &[3, 2]);
        let w = g.input("w", DType::F64, &[2]);
        let tr = g.scan(body, &[c0, a0], &[xs], &[w], 3, false, 1).unwrap();
        let last = g.window(tr, &[3], &[1]).unwrap();
        let l = g.reduce_sum_all(last).unwrap();
        g.set_outputs(&[l]).unwrap();
        let mut r = Lcg(3);
        let args = [r.tensor(&[2], -1.0, 1.0), TensorVal::scalar_f64(0.25), r.tensor(&[3, 2], -1.0, 1.0), r.tensor(&[2], -1.0, 1.0)];
        // Unrolled reference.
        let (mut cv, mut av) = (args[0].to_f64_vec(), 0.25);
        let (xv, wv) = (args[2].to_f64_vec(), args[3].to_f64_vec());
        for t in 0..3 {
            let n: Vec<f64> = (0..2).map(|i| (cv[i] * wv[i] + xv[t * 2 + i]).sin()).collect();
            av += n.iter().sum::<f64>();
            cv = n;
        }
        assert!((g.eval(&args).unwrap()[0].to_f64_vec()[0] - av).abs() < 1e-12);
        check_grad_fd(&g, &args, 1e-6);
        // First-order AD through the backward scan is itself differentiable (JVP of the grad).
        let gg = grad_graph(&g, 3).unwrap();
        let v = r.tensor(&[2], -1.0, 1.0);
        let tangents = [TensorVal::zeros(DType::F64, &[2]).unwrap(), TensorVal::scalar_f64(0.0), TensorVal::zeros(DType::F64, &[3, 2]).unwrap(), v.clone()];
        let (_, hv) = jvp(&gg, &args, &tangents).unwrap();
        let h = 1e-6;
        let gp = gg.eval(&[args[0].clone(), args[1].clone(), args[2].clone(), args[3].add(&v.mul(&TensorVal::scalar_f64(h)).unwrap()).unwrap()]).unwrap();
        let gm = gg.eval(&[args[0].clone(), args[1].clone(), args[2].clone(), args[3].sub(&v.mul(&TensorVal::scalar_f64(h)).unwrap()).unwrap()]).unwrap();
        for i in 0..2 {
            let fd = (gp[0].to_f64_vec()[i] - gm[0].to_f64_vec()[i]) / (2.0 * h);
            assert!((fd - hv[0].to_f64_vec()[i]).abs() < 1e-5, "hvp through scan: {} vs {}", fd, hv[0].to_f64_vec()[i]);
        }
    }
}
