//! v0.8 lowering of `std::tensor`, `std::ad`, `std::ix` and
//! `float::same_bits` calls. Everything type-directed happens here: result
//! dims come from the (monomorphic) types, runtime index-set sizes from a
//! tensor in scope over the same set (its `Dim`), index values become their
//! `Int` ordinals (`Fin`/runtime sets already are; a `derive(Ix)` enum value
//! by its constructor tag). Back ends only ever see [`TensorOp`]s whose
//! shapes travel as `Array[Int]` operands.

use super::*;
use crate::tensor::lang::{axis_dim, dtype_of_ty, is_ix_enum, shape_axes, static_size};
use crate::tensor::DType;

impl<'r> Lowerer<'r> {
    /// Is builtin `bi` one this module lowers?
    pub(super) fn is_tensor_builtin(&self, bi: crate::resolve::BuiltinId) -> bool {
        let b = &self.r.builtins[bi.index()];
        matches!(b.module, Some("tensor" | "ad" | "ix")) || (b.module == Some("float") && b.name == "same_bits")
    }

    fn terr(&mut self, cx: &FnCx, code: &str, span: Span, msg: String) {
        let src = self.r.def(cx.def).source;
        self.diags.push(Diagnostic::error(code, src, span, msg));
    }

    fn top(&mut self, cx: &mut FnCx, op: TensorOp, args: Vec<Atom>, ty: IrType, b: &mut Binds) -> Atom {
        self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Tensor(op), args, arg_types: vec![] }, ty, b)
    }

    fn int_array(&mut self, cx: &mut FnCx, xs: Vec<Atom>, b: &mut Binds) -> Atom {
        self.bind_rhs(cx, IrRhs::ArrayLit(xs), IrType::Array(Box::new(IrType::Int)), b)
    }

    fn consts(&mut self, cx: &mut FnCx, xs: &[i64], b: &mut Binds) -> Atom {
        let v = xs.iter().map(|&x| Atom::Int(x)).collect();
        self.int_array(cx, v, b)
    }

    /// The runtime size of the axis with (negative) static dim `d`: the
    /// `Dim` of a tensor over the same set among `extra` or the locals.
    fn witness(&mut self, cx: &mut FnCx, d: i64, extra: &[(Atom, IrType)], b: &mut Binds) -> Option<Atom> {
        if d >= 0 {
            return Some(Atom::Int(d));
        }
        if d == -1 {
            return None;
        }
        let mut found: Option<(Atom, usize)> = None;
        for (a, t) in extra {
            if let IrType::Tensor(_, ds) = t {
                if let Some(k) = ds.iter().position(|x| *x == d) {
                    found = Some((a.clone(), k));
                    break;
                }
            }
        }
        if found.is_none() {
            let mut keys: Vec<(&NodeId, &Bind)> = cx.env.iter().collect();
            keys.sort_by_key(|(k, _)| k.0);
            for (_, bind) in keys {
                if let Bind::Local(l, IrType::Tensor(_, ds)) = bind {
                    if let Some(k) = ds.iter().position(|x| *x == d) {
                        found = Some((Atom::Local(*l), k));
                        break;
                    }
                }
            }
        }
        let (t, k) = found?;
        Some(self.top(cx, TensorOp::Dim, vec![t, Atom::Int(k as i64)], IrType::Int, b))
    }

    /// The dims of shape `s` as an `Array[Int]` atom.
    fn dims_atom(&mut self, cx: &mut FnCx, s: &Ty, extra: &[(Atom, IrType)], span: Span, b: &mut Binds) -> Atom {
        let mut out = Vec::new();
        for ax in shape_axes(s) {
            let d = axis_dim(self.r, &ax);
            match self.witness(cx, d, extra, b) {
                Some(a) => out.push(a),
                None => {
                    let msg = format!("The size of the index set `{}` is not known here: give the result a static shape (`Fin[n]` or a `derive(Ix)` enum) or open it with `with x <- tensor::sized(xs)` in scope.", self.ty_text(&ax));
                    self.terr(cx, "E_TENSOR_DYNAMIC_SHAPE", span, msg);
                    out.push(Atom::Int(0));
                }
            }
        }
        self.int_array(cx, out, b)
    }

    fn ty_text(&self, t: &Ty) -> String {
        crate::types::TyPrinter::new(self.r, &self.t.subst).ty(t)
    }

    /// Every value of index set `ax`, in ordinal order.
    fn ix_values(&mut self, cx: &mut FnCx, ax: &Ty, extra: &[(Atom, IrType)], span: Span, b: &mut Binds) -> Atom {
        if let Ty::Con(TyCon::Adt(tid), _) = ax {
            if is_ix_enum(self.r, *tid) {
                let ctors = self.r.ty(*tid).ctors.clone();
                let mut vals = Vec::new();
                let mut ety = IrType::Erased;
                for c in ctors {
                    let (ty, tag, _) = self.ctor_info(c);
                    ety = IrType::Adt(ty, vec![]);
                    vals.push(self.bind_rhs(cx, IrRhs::Construct { ty, tag, args: vec![] }, ety.clone(), b));
                }
                return self.bind_rhs(cx, IrRhs::ArrayLit(vals), IrType::Array(Box::new(ety)), b);
            }
        }
        let d = axis_dim(self.r, ax);
        let n = match self.witness(cx, d, extra, b) {
            Some(n) => n,
            None => {
                let msg = format!("`{}` is not an index set whose size is known here (use `Fin[n]`, a `derive(Ix)` enum, or a set opened by `with x <- tensor::sized(xs)` with a tensor over it in scope).", self.ty_text(ax));
                self.terr(cx, "E_TENSOR_DYNAMIC_SHAPE", span, msg);
                Atom::Int(0)
            }
        };
        self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Range, args: vec![Atom::Int(0), n], arg_types: vec![IrType::Int, IrType::Int] }, IrType::Array(Box::new(IrType::Int)), b)
    }

    /// The `Int` ordinal of index value `v` of set `ax`.
    pub(super) fn ix_ordinal(&mut self, cx: &mut FnCx, ax: &Ty, v: Atom, b: &mut Binds) -> Atom {
        if let Ty::Con(TyCon::Adt(tid), _) = ax {
            if is_ix_enum(self.r, *tid) {
                let ctors = self.r.ty(*tid).ctors.clone();
                let mut arms = Vec::new();
                let mut sty = IrType::Erased;
                for c in ctors {
                    let (ty, tag, _) = self.ctor_info(c);
                    sty = IrType::Adt(ty, vec![]);
                    arms.push(SwitchArm { pat: SwitchPat::Ctor { ty, tag }, bindings: vec![], body: IrExpr::Atom(Atom::Int(tag as i64)) });
                }
                let sw = IrExpr::Switch { scrut: v, ty: sty, arms, default: None };
                return self.bind_expr(cx, sw, IrType::Int, b);
            }
        }
        v
    }

    /// `a[k]` on a tensor: `Get` of the ordinals of `k`'s components.
    pub(super) fn tensor_index(&mut self, cx: &mut FnCx, self_ty: &Ty, t: Atom, k: Atom, ret: IrType, b: &mut Binds) -> Atom {
        let shape = match self_ty {
            Ty::Con(TyCon::Tensor, a) => a.get(1).cloned().unwrap_or(Ty::unit()),
            _ => Ty::unit(),
        };
        let axes = shape_axes(&shape);
        let mut args = vec![t];
        if axes.len() == 1 {
            let o = self.ix_ordinal(cx, &axes[0], k, b);
            args.push(o);
        } else {
            let kt = self.ir(&shape);
            let kl = self.as_local(cx, k, kt, b);
            for (i, ax) in axes.iter().enumerate() {
                let it = self.ir(ax);
                let c = self.bind_rhs(cx, IrRhs::FieldGet { base: Atom::Local(kl), field: Field::Index(i as u32) }, it, b);
                let o = self.ix_ordinal(cx, ax, c, b);
                args.push(o);
            }
        }
        let r = axes.len() as u8;
        self.top(cx, TensorOp::Get(r), args, ret, b)
    }

    fn elem_dtype(&mut self, cx: &FnCx, t: &Ty, span: Span) -> DType {
        let elem = match t {
            Ty::Con(TyCon::Tensor, a) => a.first().cloned().unwrap_or(Ty::Error),
            other => other.clone(),
        };
        match dtype_of_ty(&elem) {
            Some(d) => d,
            None => {
                let msg = format!("`{}` is not a tensor element type (the dtypes are Float, F32, BF16, F16, Int, I32 and Bool).", self.ty_text(&elem));
                self.terr(cx, "E_TENSOR_DTYPE", span, msg);
                DType::F64
            }
        }
    }

    fn shape_of(t: &Ty) -> Ty {
        match t {
            Ty::Con(TyCon::Tensor, a) => a.get(1).cloned().unwrap_or(Ty::unit()),
            _ => Ty::unit(),
        }
    }

    fn static_shape(&self, t: &Ty) -> Option<Vec<u64>> {
        shape_axes(&Self::shape_of(t)).iter().map(|a| static_size(self.r, a)).collect()
    }

    fn mismatch(&mut self, cx: &FnCx, span: Span, msg: String) {
        self.terr(cx, "E_TYPE_MISMATCH", span, msg);
    }

    /// A call of a tensor builtin `bi` at the instantiated type `inst`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tensor_call(&mut self, cx: &mut FnCx, bi: crate::resolve::BuiltinId, inst: &Ty, args: Vec<Atom>, arg_tys: Vec<IrType>, ret: IrType, span: Span, b: &mut Binds) -> Atom {
        use crate::tensor::ad::{BinaryOp as Bo, UnaryOp as Uo};
        let r = self.r;
        let (name, module) = (r.builtins[bi.index()].name, r.builtins[bi.index()].module.unwrap_or(""));
        let fty = self.conc(cx, inst);
        let (ps, rt) = match &fty {
            Ty::Fn(ps, rt, _) => (ps.clone(), (**rt).clone()),
            _ => (vec![], Ty::Error),
        };
        let extra: Vec<(Atom, IrType)> = args.iter().cloned().zip(arg_tys.iter().cloned()).collect();
        let a = |i: usize| args.get(i).cloned().unwrap_or(Atom::Unit);
        let rt_dt = |s: &mut Self, cx: &FnCx| s.elem_dtype(cx, &rt, span);
        macro_rules! op {
            ($op:expr, $args:expr) => {{
                let args = $args;
                self.top(cx, $op, args, ret.clone(), b)
            }};
        }
        match (module, name) {
            ("float", "same_bits") => self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::FloatSameBits, args, arg_types: arg_tys }, ret, b),
            ("ad", "stop_gradient") => self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::AdStopGradient, args, arg_types: arg_tys }, ret, b),
            ("ad", _) => self.ad_call(cx, name, &ps, args, arg_tys, ret, span, b),
            ("ix", "ordinal") => {
                let ax = ps.first().cloned().unwrap_or(Ty::Error);
                self.ix_ordinal(cx, &ax, a(0), b)
            }
            ("ix", "from_int") => {
                let ax = match &rt {
                    Ty::Con(_, xs) => xs.first().cloned().unwrap_or(Ty::Error),
                    _ => Ty::Error,
                };
                let vals = self.ix_values(cx, &ax, &extra, span, b);
                let f = Ty::Fn(vec![Ty::int(), Ty::Con(TyCon::Array, vec![ax.clone()])], Box::new(rt.clone()), Box::new(Ty::RowEmpty));
                self.std_call(cx, "ix_from_int_in", f, vec![a(0), vals], b)
            }
            (_, "zeros" | "ones") => {
                let dt = rt_dt(self, cx);
                let dims = self.dims_atom(cx, &Self::shape_of(&rt), &extra, span, b);
                let v = if name == "zeros" { 0 } else { 1 };
                let x = match dt {
                    DType::F64 => Atom::Float(v as f64),
                    DType::I64 | DType::I32 => Atom::Int(v),
                    DType::Bool => Atom::Bool(v == 1),
                    _ => {
                        let f = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Num(NumOp::FromFloat, ScalarKind::F32), args: vec![Atom::Float(v as f64)], arg_types: vec![IrType::Float] }, IrType::F32, b);
                        f
                    }
                };
                op!(TensorOp::Full(dt), vec![x, dims])
            }
            (_, "full") => {
                let dt = rt_dt(self, cx);
                let dims = self.dims_atom(cx, &Self::shape_of(&rt), &extra, span, b);
                op!(TensorOp::Full(dt), vec![a(0), dims])
            }
            (_, "from_array") => {
                let dt = rt_dt(self, cx);
                let dims = self.dims_atom(cx, &Self::shape_of(&rt), &extra, span, b);
                op!(TensorOp::FromArray(dt), vec![a(0), dims])
            }
            (_, "to_array") => op!(TensorOp::ToArray, vec![a(0)]),
            (_, "shape") => op!(TensorOp::Shape, vec![a(0)]),
            (_, "len") => op!(TensorOp::Numel, vec![a(0)]),
            (_, "sized" | "refine_shape" | "window") => {
                // `with x <- tensor::sized(xs)`: build the tensor, then run
                // the rest of the block (the last argument) on it.
                let k = args.last().cloned().unwrap_or(Atom::Unit);
                let bound = match ps.last() {
                    Some(Ty::Fn(bp, _, _)) => bp.first().cloned().unwrap_or(Ty::Error),
                    _ => Ty::Error,
                };
                let bt = self.ir(&bound);
                let dt = self.elem_dtype(cx, &bound, span);
                let t = match name {
                    "sized" => {
                        let n = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayLen, args: vec![a(0)], arg_types: vec![arg_tys[0].clone()] }, IrType::Int, b);
                        let dims = self.int_array(cx, vec![n], b);
                        self.top(cx, TensorOp::FromArray(dt), vec![a(0), dims], bt.clone(), b)
                    }
                    "refine_shape" => {
                        let pt = arg_tys.get(1).cloned().unwrap_or(IrType::Erased);
                        let pl = self.as_local(cx, a(1), pt, b);
                        let r0 = self.bind_rhs(cx, IrRhs::FieldGet { base: Atom::Local(pl), field: Field::Index(0) }, IrType::Int, b);
                        let c0 = self.bind_rhs(cx, IrRhs::FieldGet { base: Atom::Local(pl), field: Field::Index(1) }, IrType::Int, b);
                        let dims = self.int_array(cx, vec![r0, c0], b);
                        self.top(cx, TensorOp::FromArray(dt), vec![a(0), dims], bt.clone(), b)
                    }
                    _ => {
                        let st = self.int_array(cx, vec![a(1)], b);
                        let ln = self.int_array(cx, vec![a(2)], b);
                        self.top(cx, TensorOp::Slice, vec![a(0), st, ln], bt.clone(), b)
                    }
                };
                self.bind_rhs(cx, IrRhs::CallIndirect { callee: k, args: vec![t] }, ret, b)
            }
            (_, "cast_f32" | "cast_f64" | "cast_bf16" | "cast_f16" | "cast_i64") => {
                let dt = match name {
                    "cast_f32" => DType::F32,
                    "cast_f64" => DType::F64,
                    "cast_bf16" => DType::BF16,
                    "cast_f16" => DType::F16,
                    _ => DType::I64,
                };
                op!(TensorOp::Cast(dt), vec![a(0)])
            }
            (_, "reshape") => {
                if let (Some(x), Some(y)) = (self.static_shape(&ps[0]), self.static_shape(&rt)) {
                    if x.iter().product::<u64>() != y.iter().product::<u64>() {
                        let msg = format!("`tensor::reshape` from shape {:?} to {:?} changes the number of elements.", x, y);
                        self.mismatch(cx, span, msg);
                    }
                }
                let dims = self.dims_atom(cx, &Self::shape_of(&rt), &extra, span, b);
                op!(TensorOp::Reshape, vec![a(0), dims])
            }
            (_, "transpose") => {
                let p = self.consts(cx, &[1, 0], b);
                op!(TensorOp::Permute, vec![a(0), p])
            }
            (_, "broadcast") => {
                if let (Some(x), Some(y)) = (self.static_shape(&ps[0]), self.static_shape(&rt)) {
                    let xs: Vec<usize> = x.iter().map(|&d| d as usize).collect();
                    let ys: Vec<usize> = y.iter().map(|&d| d as usize).collect();
                    if !crate::tensor::engine::broadcasts_to(&xs, &ys) {
                        let msg = format!("`tensor::broadcast` cannot broadcast shape {:?} to {:?}.", x, y);
                        self.mismatch(cx, span, msg);
                    }
                }
                let dims = self.dims_atom(cx, &Self::shape_of(&rt), &extra, span, b);
                op!(TensorOp::BroadcastTo, vec![a(0), dims])
            }
            (_, "concatenate") => {
                if let (Some(x), Some(y), Some(z)) = (self.static_shape(&ps[0]), self.static_shape(&ps[1]), self.static_shape(&rt)) {
                    let ok = x.len() == y.len() && x.len() == z.len() && !x.is_empty() && x[1..] == y[1..] && x[1..] == z[1..] && x[0] + y[0] == z[0];
                    if !ok {
                        let msg = format!("`tensor::concatenate` of shapes {:?} and {:?} along the first axis does not give {:?}.", x, y, z);
                        self.mismatch(cx, span, msg);
                    }
                }
                op!(TensorOp::Concat, vec![a(0), a(1), Atom::Int(0)])
            }
            (_, "gather") => op!(TensorOp::Gather, vec![a(0), a(1), Atom::Int(0)]),
            (_, "scatter_add") => op!(TensorOp::ScatterAddInto, vec![a(0), a(1), a(2), Atom::Int(0)]),
            (_, "select") => op!(TensorOp::Select, vec![a(0), a(1), a(2)]),
            (_, "lt") => op!(TensorOp::Compare(crate::tensor::CmpDir::Lt), vec![a(0), a(1)]),
            (_, "gt") => op!(TensorOp::Compare(crate::tensor::CmpDir::Gt), vec![a(0), a(1)]),
            (_, "add") => op!(TensorOp::Binary(Bo::Add), vec![a(0), a(1)]),
            (_, "sub") => op!(TensorOp::Binary(Bo::Sub), vec![a(0), a(1)]),
            (_, "mul") => op!(TensorOp::Binary(Bo::Mul), vec![a(0), a(1)]),
            (_, "div") => op!(TensorOp::Binary(Bo::Div), vec![a(0), a(1)]),
            (_, "scale") => op!(TensorOp::Scale, vec![a(0), a(1)]),
            (_, "neg") => op!(TensorOp::Unary(Uo::Neg), vec![a(0)]),
            (_, "abs") => op!(TensorOp::Unary(Uo::Abs), vec![a(0)]),
            (_, "exp") => op!(TensorOp::Unary(Uo::Exp), vec![a(0)]),
            (_, "log") => op!(TensorOp::Unary(Uo::Log), vec![a(0)]),
            (_, "sqrt") => op!(TensorOp::Unary(Uo::Sqrt), vec![a(0)]),
            (_, "tanh") => op!(TensorOp::Unary(Uo::Tanh), vec![a(0)]),
            (_, "relu") => op!(TensorOp::Unary(Uo::Relu), vec![a(0)]),
            (_, "softmax") => {
                let rank = shape_axes(&Self::shape_of(&rt)).len().max(1);
                op!(TensorOp::Softmax, vec![a(0), Atom::Int(rank as i64 - 1)])
            }
            (_, "layernorm") => {
                if let (Some(x), Some(g)) = (self.static_shape(&ps[0]), self.static_shape(&ps[1])) {
                    if g.len() != 1 || x.last() != g.first() {
                        let msg = format!("`tensor::layernorm` over shape {:?} needs gamma and beta of shape [{}], not {:?}.", x, x.last().copied().unwrap_or(0), g);
                        self.mismatch(cx, span, msg);
                    }
                }
                op!(TensorOp::LayerNorm, vec![a(0), a(1), a(2), a(3)])
            }
            (_, "matmul") => op!(TensorOp::MatMul, vec![a(0), a(1)]),
            (_, "bmm") => op!(TensorOp::Bmm, vec![a(0), a(1)]),
            (_, "dot") => op!(TensorOp::Dot, vec![a(0), a(1)]),
            (_, "conv2d") => {
                if let (Some(x), Some(w), Some(y)) = (self.static_shape(&ps[0]), self.static_shape(&ps[1]), self.static_shape(&rt)) {
                    let ok = x.len() == 4 && w.len() == 4 && y.len() == 4 && x[2] >= w[2] && x[3] >= w[3] && y[2] == x[2] - w[2] + 1 && y[3] == x[3] - w[3] + 1;
                    if !ok {
                        let msg = format!("`tensor::conv2d` of input {:?} and kernel {:?} (stride 1, no padding) does not give {:?}.", x, w, y);
                        self.mismatch(cx, span, msg);
                    }
                }
                let cfg = self.consts(cx, &[1, 1, 0, 0, 0, 0], b);
                op!(TensorOp::Conv2d, vec![a(0), a(1), cfg])
            }
            (_, "sum_strict") => op!(TensorOp::SumStrict, vec![a(0)]),
            (_, "reduce_sum") => op!(TensorOp::ReduceSum, vec![a(0)]),
            (_, "max_opt") => op!(TensorOp::MaxOpt, vec![a(0)]),
            (_, "argmax_opt") => op!(TensorOp::ArgmaxOpt, vec![a(0)]),
            (_, "mean_opt") => op!(TensorOp::MeanOpt, vec![a(0)]),
            (_, n) if n.starts_with("__comp") || n.starts_with("__sum_for") || n.starts_with("__reduce_sum_for") => {
                let (fps, elem, frow) = match ps.first() {
                    Some(Ty::Fn(fp, fr, row)) => (fp.clone(), (**fr).clone(), (**row).clone()),
                    _ => (vec![], Ty::Error, Ty::RowEmpty),
                };
                let mut ixs = Vec::new();
                for ax in &fps {
                    ixs.push(self.ix_values(cx, ax, &extra, span, b));
                }
                let k = fps.len();
                let arrs: Vec<Ty> = fps.iter().map(|ax| Ty::Con(TyCon::Array, vec![ax.clone()])).collect();
                if n.starts_with("__sum_for") {
                    let (z, e0) = match &elem {
                        Ty::Con(TyCon::Float, _) => (Atom::Float(-0.0), Atom::Float(0.0)),
                        Ty::Con(TyCon::Int, _) => (Atom::Int(0), Atom::Int(0)),
                        other => {
                            let msg = format!("`sum(for ...)` adds `Float`s or `Int`s, not `{}` (cast first, or use `reduce_sum`).", self.ty_text(other));
                            self.terr(cx, "E_TYPE_MISMATCH", span, msg);
                            (Atom::Float(-0.0), Atom::Float(0.0))
                        }
                    };
                    let mut fp = vec![elem.clone(), elem.clone()];
                    fp.extend(arrs);
                    fp.push(ps[0].clone());
                    let f = Ty::Fn(fp, Box::new(elem.clone()), Box::new(frow));
                    let mut cargs = vec![z, e0];
                    cargs.extend(ixs);
                    cargs.push(a(0));
                    return self.std_call(cx, &format!("tensor_sum_for{}", k), f, cargs, b);
                }
                let mut fp = arrs;
                fp.push(ps[0].clone());
                let arr_ty = Ty::Con(TyCon::Array, vec![elem.clone()]);
                let f = Ty::Fn(fp, Box::new(arr_ty), Box::new(frow));
                let mut cargs = ixs;
                cargs.push(a(0));
                let xs = self.std_call(cx, &format!("tensor_build{}", k), f, cargs, b);
                let shape = if k == 1 { fps[0].clone() } else { Ty::Tuple(fps.clone()) };
                let tt = Ty::Con(TyCon::Tensor, vec![elem.clone(), shape.clone()]);
                let tir = self.ir(&tt);
                let dt = self.elem_dtype(cx, &elem, span);
                let dims = self.dims_atom(cx, &shape, &extra, span, b);
                if n.starts_with("__comp") {
                    return self.top(cx, TensorOp::FromArray(dt), vec![xs, dims], ret, b);
                }
                let t = self.top(cx, TensorOp::FromArray(dt), vec![xs, dims], tir, b);
                self.top(cx, TensorOp::ReduceSum, vec![t], ret, b)
            }
            _ => {
                let msg = format!("`{}::{}` cannot be lowered.", module, name);
                self.terr(cx, "E_UNSUPPORTED", span, msg);
                Atom::Unit
            }
        }
    }

    /// `ad::grad(f)` and friends: kept as `Ad*` builtins until the
    /// compile-time AD pass replaces them.
    #[allow(clippy::too_many_arguments)]
    fn ad_call(&mut self, cx: &mut FnCx, name: &str, ps: &[Ty], args: Vec<Atom>, arg_tys: Vec<IrType>, ret: IrType, span: Span, b: &mut Binds) -> Atom {
        if let Some(Ty::Fn(_, _, row)) = ps.first() {
            let row = self.conc(cx, row);
            // Possible non-termination (`Diverge`) has no runtime presence;
            // every other label is an effect the derivative cannot see.
            let mut outer = false;
            let mut cur = &row;
            while let Ty::RowExt(l, _, rest) = cur {
                outer |= l != "Diverge";
                cur = rest;
            }
            if outer {
                let msg = format!("`ad::{}` differentiates a function with outer effects (`{}`); handle them inside the function, or differentiate a pure one.", name, self.ty_text(&row));
                self.terr(cx, "E_AD_OUTER_EFFECT", span, msg);
            }
        }
        let op = match name {
            "grad" => BuiltinOp::AdGrad,
            "value_and_grad" => BuiltinOp::AdValueAndGrad,
            "jvp" => BuiltinOp::AdJvp,
            _ => BuiltinOp::AdVjp,
        };
        let a = self.bind_rhs(cx, IrRhs::Builtin { op, args, arg_types: arg_tys }, ret, b);
        if let Atom::Local(l) = &a {
            self.ad_spans.insert((cx.name.clone(), l.0), span);
        }
        a
    }
}
