//! v0.8 `std::tensor` primitives in the evaluator, over the Rust tensor
//! oracle ([`crate::tensor::TensorVal`]). Shapes, axes and permutations
//! arrive as `Array[Int]` operands (see [`TensorOp`]); results never depend
//! on the static types, so the evaluator and the native back end agree on
//! every program the checker accepts.

use std::rc::Rc;

use crate::core_ir::{Atom, TensorOp};
use crate::tensor::ad::{BinaryOp, DiffOp, UnaryOp};
use crate::tensor::engine::one_shape;
use crate::tensor::{ConvCfg, DType, DotDims, Scalar, SumMode, TensorError, TensorVal};

use super::machine::{Machine, R};
use super::trap::TrapCategory;
use super::value::Value;

/// One tensor element as the Ker value its dtype lowers to (`BF16`/`F16`
/// travel as `F32`, `I32` as `Int`).
pub(super) fn scalar_value<'p>(dt: DType, s: Scalar) -> Value<'p> {
    match (dt, s) {
        (DType::F64, s) => Value::Float(s.as_f64()),
        (DType::F32 | DType::BF16 | DType::F16, s) => Value::F32(s.as_f64() as f32),
        (DType::I64 | DType::I32, Scalar::I(i)) => Value::Int(i),
        (DType::I64 | DType::I32, s) => Value::Int(s.as_f64() as i64),
        (DType::Bool, Scalar::B(b)) => Value::Bool(b),
        (DType::Bool, s) => Value::Bool(s.as_f64() != 0.0),
    }
}

impl<'p, 'h> Machine<'p, 'h> {
    fn tensor_err(&self, e: TensorError) -> super::trap::EvalError {
        let cat = match &e {
            TensorError::Bounds { .. } | TensorError::Shape(_) => TrapCategory::Bounds,
            TensorError::Overflow(_) | TensorError::DivZero(_) => TrapCategory::Arithmetic,
            TensorError::Conversion(_) => TrapCategory::Conversion,
            TensorError::DType(_) | TensorError::Invalid(_) => TrapCategory::Internal,
        };
        self.trap(cat, e.code(), e.to_string())
    }

    fn tval(&self, v: &Value<'p>) -> R<Rc<TensorVal>> {
        match v {
            Value::Tensor(t) => Ok(t.clone()),
            _ => Err(self.internal("expected a Tensor")),
        }
    }

    fn ints(&self, v: &Value<'p>) -> R<Vec<i64>> {
        match v {
            Value::Array(xs) => xs.iter().map(|x| match x {
                Value::Int(n) => Ok(*n),
                _ => Err(self.internal("expected an Array[Int]")),
            }).collect(),
            _ => Err(self.internal("expected an Array[Int]")),
        }
    }

    fn usizes(&self, v: &Value<'p>) -> R<Vec<usize>> {
        let xs = self.ints(v)?;
        let mut out = Vec::with_capacity(xs.len());
        for x in xs {
            if x < 0 {
                return Err(self.trap(TrapCategory::Bounds, "E_TENSOR_SHAPE", format!("E_TENSOR_SHAPE: negative size or axis {}", x)));
            }
            out.push(x as usize);
        }
        Ok(out)
    }

    fn usize1(&self, v: &Value<'p>) -> R<usize> {
        match v {
            Value::Int(n) if *n >= 0 => Ok(*n as usize),
            Value::Int(n) => Err(self.trap(TrapCategory::Bounds, "E_TENSOR_BOUNDS", format!("E_TENSOR_BOUNDS: index {} is negative", n))),
            _ => Err(self.internal("expected an Int")),
        }
    }

    fn scalar_f64(&self, v: &Value<'p>) -> R<f64> {
        Ok(match v {
            Value::Float(x) => *x,
            Value::F32(x) => *x as f64,
            Value::Int(i) => *i as f64,
            Value::Bool(b) => *b as u8 as f64,
            _ => return Err(self.internal("expected a tensor element")),
        })
    }

    fn tensor_of(&self, dt: DType, dims: &[usize], xs: &[Value<'p>]) -> R<TensorVal> {
        let r = if dt.is_int() {
            let mut v = Vec::with_capacity(xs.len());
            for x in xs {
                match x {
                    Value::Int(i) => v.push(*i),
                    _ => return Err(self.internal("expected an Int element")),
                }
            }
            match dt {
                DType::I32 => match v.iter().map(|&x| i32::try_from(x)).collect::<Result<Vec<i32>, _>>() {
                    Ok(w) => TensorVal::from_i32(dims, w),
                    Err(_) => Err(TensorError::Overflow("an element does not fit I32".into())),
                },
                _ => TensorVal::from_i64(dims, v),
            }
        } else if dt == DType::Bool {
            let mut v = Vec::with_capacity(xs.len());
            for x in xs {
                match x {
                    Value::Bool(b) => v.push(*b),
                    _ => return Err(self.internal("expected a Bool element")),
                }
            }
            TensorVal::from_bool(dims, v)
        } else {
            let mut v = Vec::with_capacity(xs.len());
            for x in xs {
                v.push(self.scalar_f64(x)?);
            }
            TensorVal::from_f64_as(dt, dims, v)
        };
        r.map_err(|e| self.tensor_err(e))
    }

    fn t(&self, r: Result<TensorVal, TensorError>) -> R<Value<'p>> {
        match r {
            Ok(t) => {
                self.note_tensor_alloc();
                Ok(Value::Tensor(Rc::new(t)))
            }
            Err(e) => Err(self.tensor_err(e)),
        }
    }

    fn note_tensor_alloc(&self) {}

    /// Stop unless elementwise operands have one shape.
    fn one_shape(&self, op: &str, ts: &[&TensorVal]) -> R<()> {
        let shapes: Vec<&[usize]> = ts.iter().map(|t| t.shape()).collect();
        one_shape(op, &shapes).map_err(|e| self.tensor_err(e))
    }

    fn item(&self, t: &TensorVal) -> R<Value<'p>> {
        match t.item() {
            Some(s) => Ok(scalar_value(t.dtype(), s)),
            None => Err(self.trap(TrapCategory::Bounds, "E_TENSOR_SHAPE", format!("E_TENSOR_SHAPE: expected one element, got shape {:?}", t.shape()))),
        }
    }

    /// Run one `std::tensor` primitive.
    pub(super) fn tensor_builtin(&mut self, op: TensorOp, args: &'p [Atom], mv: Option<&[u32]>) -> R<Value<'p>> {
        let v: Vec<Value<'p>> = args.iter().map(|x| self.arg(x, mv)).collect();
        if self.tracing() && (matches!(op, TensorOp::FromBytes(_) | TensorOp::ToBytes) || v.iter().any(super::trace::has_traced)) {
            return self.trace_tensor_op(op, v);
        }
        self.tensor_apply(op, &v)
    }

    /// [`Self::tensor_builtin`] on evaluated operands.
    pub(super) fn tensor_apply(&mut self, op: TensorOp, v: &[Value<'p>]) -> R<Value<'p>> {
        use TensorOp::*;
        let a = || v.first().ok_or(());
        let _ = a;
        Ok(match op {
            FromArray(dt) => {
                let dims = self.usizes(&v[1])?;
                let Value::Array(xs) = &v[0] else { return Err(self.internal("expected an Array")) };
                let t = self.tensor_of(dt, &dims, xs)?;
                self.t(Ok(t))?
            }
            FromBytes(dt) => {
                let dims = self.usizes(&v[1])?;
                let Value::Bytes(bytes) = &v[0] else { return Err(self.internal("expected Bytes")) };
                self.t(TensorVal::from_le_bytes(dt, &dims, bytes))?
            }
            ToBytes => Value::Bytes(Rc::from(self.tval(&v[0])?.to_le_bytes())),
            ToArray => {
                let t = self.tval(&v[0])?;
                let dt = t.dtype();
                let xs: Vec<Value<'p>> = (0..t.numel()).map(|i| {
                    let idx = unravel(i, t.shape());
                    scalar_value(dt, t.get(&idx).unwrap_or(Scalar::F(0.0)))
                }).collect();
                Value::Array(Rc::new(xs))
            }
            Full(dt) => {
                let dims = self.usizes(&v[1])?;
                if let (true, Value::Int(i)) = (dt.is_int(), &v[0]) {
                    self.t(TensorVal::full_i64(dt, &dims, *i))?
                } else {
                    let x = self.scalar_f64(&v[0])?;
                    self.t(TensorVal::full(dt, &dims, x))?
                }
            }
            FromScalar(dt) => {
                let t = self.tensor_of(dt, &[], &v[..1])?;
                self.t(Ok(t))?
            }
            Shape => {
                let t = self.tval(&v[0])?;
                Value::Array(Rc::new(t.shape().iter().map(|&d| Value::Int(d as i64)).collect()))
            }
            Dim => {
                let t = self.tval(&v[0])?;
                let ax = self.usize1(&v[1])?;
                match t.shape().get(ax) {
                    Some(d) => Value::Int(*d as i64),
                    None => return Err(self.tensor_err(TensorError::Bounds { axis: ax, index: ax as i64, dim: t.rank() })),
                }
            }
            Numel => Value::Int(self.tval(&v[0])?.numel() as i64),
            Get(r) => {
                let t = self.tval(&v[0])?;
                let mut idx = Vec::with_capacity(r as usize);
                for x in &v[1..=r as usize] {
                    let Value::Int(i) = x else { return Err(self.internal("expected an Int index")) };
                    if *i < 0 {
                        return Err(self.tensor_err(TensorError::Bounds { axis: idx.len(), index: *i, dim: t.shape().get(idx.len()).copied().unwrap_or(0) }));
                    }
                    idx.push(*i as usize);
                }
                match t.get(&idx) {
                    Ok(s) => scalar_value(t.dtype(), s),
                    Err(e) => return Err(self.tensor_err(e)),
                }
            }
            ToScalar => {
                let t = self.tval(&v[0])?;
                self.item(&t)?
            }
            Cast(dt) => {
                let t = self.tval(&v[0])?;
                self.t(t.cast(dt))?
            }
            Reshape => {
                let t = self.tval(&v[0])?;
                let d = self.usizes(&v[1])?;
                self.t(t.reshape(&d))?
            }
            Permute => {
                let t = self.tval(&v[0])?;
                let d = self.usizes(&v[1])?;
                self.t(t.transpose(&d))?
            }
            BroadcastTo => {
                let t = self.tval(&v[0])?;
                let d = self.usizes(&v[1])?;
                self.t(t.broadcast_to(&d))?
            }
            UnbroadcastTo => {
                let t = self.tval(&v[0])?;
                let d = self.usizes(&v[1])?;
                self.t(t.unbroadcast_to(&d))?
            }
            Concat => {
                let (a, b) = (self.tval(&v[0])?, self.tval(&v[1])?);
                let ax = self.usize1(&v[2])?;
                self.t(TensorVal::concatenate(&[&a, &b], ax))?
            }
            Slice => {
                let t = self.tval(&v[0])?;
                let (s, l) = (self.usizes(&v[1])?, self.usizes(&v[2])?);
                self.t(t.window(&s, &l))?
            }
            Pad => {
                let t = self.tval(&v[0])?;
                let (lo, hi) = (self.usizes(&v[1])?, self.usizes(&v[2])?);
                self.t(t.pad(&lo, &hi))?
            }
            Gather => {
                let (s, i) = (self.tval(&v[0])?, self.tval(&v[1])?);
                let ax = self.usize1(&v[2])?;
                self.t(s.gather(&i, ax))?
            }
            ScatterAdd => {
                let (i, u) = (self.tval(&v[0])?, self.tval(&v[1])?);
                let ax = self.usize1(&v[2])?;
                let d = self.usizes(&v[3])?;
                let base = TensorVal::zeros(u.dtype(), &d).map_err(|e| self.tensor_err(e))?;
                self.t(base.scatter_add(&i, &u, ax))?
            }
            ScatterAddInto => {
                let (b, i, u) = (self.tval(&v[0])?, self.tval(&v[1])?, self.tval(&v[2])?);
                let ax = self.usize1(&v[3])?;
                self.t(b.scatter_add(&i, &u, ax))?
            }
            Select => {
                let (c, a, b) = (self.tval(&v[0])?, self.tval(&v[1])?, self.tval(&v[2])?);
                self.one_shape("select", &[&c, &a, &b])?;
                self.t(TensorVal::select(&c, &a, &b))?
            }
            Unary(u) => {
                let t = self.tval(&v[0])?;
                self.t(match u {
                    UnaryOp::Neg => t.neg(),
                    UnaryOp::Abs => t.abs(),
                    UnaryOp::Exp => t.exp(),
                    UnaryOp::Log => t.log(),
                    UnaryOp::Sqrt => t.sqrt(),
                    UnaryOp::Tanh => t.tanh(),
                    UnaryOp::Sin => t.sin(),
                    UnaryOp::Cos => t.cos(),
                    UnaryOp::Relu => t.relu(),
                })?
            }
            Binary(b) => {
                let (x, y) = (self.tval(&v[0])?, self.tval(&v[1])?);
                self.one_shape(DiffOp::Binary(b).name(), &[&x, &y])?;
                self.t(match b {
                    BinaryOp::Add => x.add(&y),
                    BinaryOp::Sub => x.sub(&y),
                    BinaryOp::Mul => x.mul(&y),
                    BinaryOp::Div => x.div(&y),
                    BinaryOp::Pow => x.pow(&y),
                    #[allow(unreachable_patterns)]
                    _ => Err(TensorError::Invalid("unsupported binary op".into())),
                })?
            }
            Compare(d) => {
                let (x, y) = (self.tval(&v[0])?, self.tval(&v[1])?);
                self.one_shape("compare", &[&x, &y])?;
                self.t(x.compare(&y, d))?
            }
            Scale => {
                let t = self.tval(&v[1])?;
                let st = if t.dtype().is_int() {
                    match &v[0] {
                        Value::Int(i) => TensorVal::scalar_i64(t.dtype(), *i),
                        _ => TensorVal::scalar(t.dtype(), self.scalar_f64(&v[0])?),
                    }
                } else {
                    TensorVal::scalar(t.dtype(), self.scalar_f64(&v[0])?)
                }
                .map_err(|e| self.tensor_err(e))?;
                self.t(st.mul(&t))?
            }
            RowMaxDetached => {
                let x = self.tval(&v[0])?;
                self.t(x.row_max_detached())?
            }
            Softmax => {
                let t = self.tval(&v[0])?;
                if t.rank() == 0 {
                    return Err(self.tensor_err(TensorError::Shape("softmax needs rank >= 1".into())));
                }
                let ax = self.usize1(&v[1])?;
                self.t(t.softmax(ax))?
            }
            LayerNorm => {
                let (x, g, b) = (self.tval(&v[0])?, self.tval(&v[1])?, self.tval(&v[2])?);
                let eps = self.scalar_f64(&v[3])?;
                self.t(x.layernorm(eps, Some(&g), Some(&b)))?
            }
            MatMul => {
                let (x, y) = (self.tval(&v[0])?, self.tval(&v[1])?);
                self.t(x.matmul(&y))?
            }
            Bmm => {
                let (x, y) = (self.tval(&v[0])?, self.tval(&v[1])?);
                self.t(x.bmm(&y))?
            }
            Dot => {
                let (x, y) = (self.tval(&v[0])?, self.tval(&v[1])?);
                let r = x.dot(&y).map_err(|e| self.tensor_err(e))?;
                self.item(&r)?
            }
            DotGeneral => {
                let (x, y) = (self.tval(&v[0])?, self.tval(&v[1])?);
                let dims = DotDims { lhs_contract: self.usizes(&v[2])?, rhs_contract: self.usizes(&v[3])?, lhs_batch: self.usizes(&v[4])?, rhs_batch: self.usizes(&v[5])? };
                self.t(x.dot_general(&y, &dims))?
            }
            Conv2d => {
                let (x, w) = (self.tval(&v[0])?, self.tval(&v[1])?);
                let cfg = self.conv_cfg(&v[2])?;
                self.t(x.conv2d(&w, None, &cfg))?
            }
            Conv2dBackInput => {
                let (gy, w) = (self.tval(&v[0])?, self.tval(&v[1])?);
                let cfg = self.conv_cfg(&v[2])?;
                let hw = self.usizes(&v[3])?;
                self.t(gy.conv2d_backward_input(&w, &cfg, [hw[0], hw[1]]))?
            }
            Conv2dBackWeight => {
                let (x, gy) = (self.tval(&v[0])?, self.tval(&v[1])?);
                let cfg = self.conv_cfg(&v[2])?;
                let hw = self.usizes(&v[3])?;
                self.t(x.conv2d_backward_weight(&gy, &cfg, [hw[0], hw[1]]))?
            }
            SumStrict => {
                let t = self.tval(&v[0])?;
                let r = t.sum_strict().map_err(|e| self.tensor_err(e))?;
                self.item(&r)?
            }
            ReduceSum => {
                let t = self.tval(&v[0])?;
                let r = t.reduce_sum_all().map_err(|e| self.tensor_err(e))?;
                self.item(&r)?
            }
            SumAxes(strict) => {
                let t = self.tval(&v[0])?;
                let ax = self.usizes(&v[1])?;
                self.t(t.sum_axes(&ax, if strict { SumMode::Strict } else { SumMode::Pairwise }))?
            }
            MaxOpt => {
                let t = self.tval(&v[0])?;
                let r = match t.max_opt() {
                    Some(m) => Some(self.item(&m)?),
                    None => None,
                };
                self.option(r)?
            }
            ArgmaxOpt => {
                let t = self.tval(&v[0])?;
                let r = t.argmax_opt().map(|i| Value::Int(i as i64));
                self.option(r)?
            }
            MeanOpt => {
                let t = self.tval(&v[0])?;
                let r = match t.mean_opt().map_err(|e| self.tensor_err(e))? {
                    Some(m) => Some(self.item(&m)?),
                    None => None,
                };
                self.option(r)?
            }
        })
    }

    fn conv_cfg(&self, v: &Value<'p>) -> R<ConvCfg> {
        let c = self.usizes(v)?;
        if c.len() != 6 {
            return Err(self.internal("conv2d config needs 6 entries"));
        }
        Ok(ConvCfg::new([c[0], c[1]], [(c[2], c[3]), (c[4], c[5])]))
    }
}

/// Row-major multi-index of flat position `i`.
pub(super) fn unravel(mut i: usize, shape: &[usize]) -> Vec<usize> {
    let mut idx = vec![0; shape.len()];
    for ax in (0..shape.len()).rev() {
        let d = shape[ax].max(1);
        idx[ax] = i % d;
        i /= d;
    }
    idx
}
