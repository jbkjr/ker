//! v0.8 lowering of `std::tensor`, `std::ad`, `std::ix` and
//! `float::same_bits` calls. Everything type-directed happens here: result
//! dims come from the (monomorphic) types, runtime index-set sizes from a
//! tensor in scope over the same set (its `Dim`), index values become their
//! `Int` ordinals (`Fin`/runtime sets already are; a `derive(Ix)` enum value
//! by its constructor tag). Back ends only ever see [`TensorOp`]s whose
//! shapes travel as `Array[Int]` operands.

use super::*;
use crate::tensor::lang::{axis_dim, axis_static_size, dtype_of_ty, invalid_tensor_shape, is_ix_enum, layernorm_size_mismatch, shape_axes};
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
        if let Some((code, msg, _)) = invalid_tensor_shape(self.r, s) {
            self.terr(cx, code, span, msg);
            return self.int_array(cx, vec![], b);
        }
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
                let ety = self.ir(ax);
                let mut vals = Vec::new();
                for c in ctors {
                    let (ty, tag, _) = self.ctor_info(c);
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

    /// The number of values of the single-axis index set `ax`.
    fn ix_size(&mut self, cx: &mut FnCx, ax: &Ty, extra: &[(Atom, IrType)], span: Span, b: &mut Binds) -> Atom {
        match self.witness(cx, axis_dim(self.r, ax), extra, b) {
            Some(n) => n,
            None => {
                let msg = format!("`{}` is not an index set whose size is known here (use `Fin[n]`, a `derive(Ix)` enum, or a set opened by `with x <- tensor::sized(xs)` with a tensor over it in scope).", self.ty_text(ax));
                self.terr(cx, "E_TENSOR_DYNAMIC_SHAPE", span, msg);
                Atom::Int(0)
            }
        }
    }

    fn int_op(&mut self, cx: &mut FnCx, op: BuiltinOp, x: Atom, y: Atom, b: &mut Binds) -> Atom {
        let ty = if matches!(op, BuiltinOp::Compare(_)) { IrType::Bool } else { IrType::Int };
        self.bind_rhs(cx, IrRhs::Builtin { op, args: vec![x, y], arg_types: vec![IrType::Int, IrType::Int] }, ty, b)
    }

    /// rc2 (Neon H2 / Fable H3): `ix::from_int(n)` at a flat tuple of index
    /// sets: the row-major unflattening of `n` (the last axis varies
    /// fastest), `None` unless `0 <= n < size`.
    fn ix_from_int_tuple(&mut self, cx: &mut FnCx, axes: &[Ty], n: Atom, ret: &Ty, extra: &[(Atom, IrType)], span: Span, b: &mut Binds) -> Atom {
        let rty = self.ir(ret);
        let Some(otid) = self.std_tid("Option") else { return self.missing(cx, "std `Option`") };
        let oidx = self.type_map[&otid];
        let sizes: Vec<Atom> = axes.iter().map(|ax| self.ix_size(cx, ax, extra, span, b)).collect();
        let mut total = Atom::Int(1);
        for s in &sizes {
            total = self.int_op(cx, BuiltinOp::IntMul, total, s.clone(), b);
        }
        let nonneg = self.int_op(cx, BuiltinOp::Compare(CmpOp::Ge), n.clone(), Atom::Int(0), b);
        let below = self.int_op(cx, BuiltinOp::Compare(CmpOp::Lt), n.clone(), total, b);
        // In range: the components, last axis first.
        let mut ib: Binds = Vec::new();
        let mut rem = n;
        let mut comps: Vec<Atom> = vec![Atom::Unit; axes.len()];
        for k in (0..axes.len()).rev() {
            let c = self.int_op(cx, BuiltinOp::IntRem, rem.clone(), sizes[k].clone(), &mut ib);
            rem = self.int_op(cx, BuiltinOp::IntQuot, rem, sizes[k].clone(), &mut ib);
            comps[k] = match &axes[k] {
                Ty::Con(TyCon::Adt(tid), _) if is_ix_enum(self.r, *tid) => {
                    let vals = self.ix_values(cx, &axes[k], extra, span, &mut ib);
                    let ety = self.ir(&axes[k]);
                    self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayGet, args: vec![vals, c], arg_types: vec![IrType::Array(Box::new(ety.clone())), IrType::Int] }, ety, &mut ib)
                }
                _ => c,
            };
        }
        let tty = IrType::Tuple(axes.iter().map(|a| self.ir(a)).collect());
        let tup = self.bind_rhs(cx, IrRhs::Tuple(comps), tty, &mut ib);
        let some = self.bind_rhs(cx, IrRhs::Construct { ty: oidx, tag: 1, args: vec![tup] }, rty.clone(), &mut ib);
        let none = |cx: &mut FnCx| {
            let var = cx.fresh_typed(rty.clone());
            IrExpr::Let { var, ty: rty.clone(), rhs: IrRhs::Construct { ty: oidx, tag: 0, args: vec![] }, body: Box::new(IrExpr::Atom(Atom::Local(var))) }
        };
        let (none_hi, none_lo) = (none(cx), none(cx));
        let in_range = wrap(ib, IrExpr::Atom(some));
        let inner = IrExpr::Switch { scrut: below, ty: IrType::Bool, arms: vec![SwitchArm { pat: SwitchPat::Bool(true), bindings: vec![], body: in_range }], default: Some(Box::new(none_hi)) };
        let sw = IrExpr::Switch { scrut: nonneg, ty: IrType::Bool, arms: vec![SwitchArm { pat: SwitchPat::Bool(true), bindings: vec![], body: inner }], default: Some(Box::new(none_lo)) };
        self.bind_expr(cx, sw, rty, b)
    }

    /// The `Int` ordinal of index value `v` of set `ax` (row-major for a
    /// flat tuple of sets, rc2).
    pub(super) fn ix_ordinal(&mut self, cx: &mut FnCx, ax: &Ty, v: Atom, b: &mut Binds) -> Atom {
        if let Ty::Tuple(axes) = ax {
            let vt = self.ir(ax);
            let vl = self.as_local(cx, v, vt, b);
            let mut acc = Atom::Int(0);
            for (k, a) in axes.iter().enumerate() {
                let it = self.ir(a);
                let c = self.bind_rhs(cx, IrRhs::FieldGet { base: Atom::Local(vl), field: Field::Index(k as u32) }, it, b);
                let o = self.ix_ordinal(cx, a, c, b);
                if k == 0 {
                    acc = o;
                } else {
                    let s = self.ix_size(cx, a, &[], Span::DUMMY, b);
                    let m = self.int_op(cx, BuiltinOp::IntMul, acc, s, b);
                    acc = self.int_op(cx, BuiltinOp::IntAdd, m, o, b);
                }
            }
            return acc;
        }
        if let Ty::Con(TyCon::Adt(tid), _) = ax {
            if is_ix_enum(self.r, *tid) {
                let ctors = self.r.ty(*tid).ctors.clone();
                let sty = self.ir(ax);
                let mut arms = Vec::new();
                for c in ctors {
                    let (ty, tag, _) = self.ctor_info(c);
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
        shape_axes(&Self::shape_of(t)).iter().map(|a| axis_static_size(self.r, a)).collect()
    }

    /// Whether nothing determined the shape of tensor type `t`: a type
    /// variable, which `conc` defaults to `()`. Such a type claims nothing
    /// about the tensor's dims, so what an operation needs of them is
    /// checked when it runs.
    fn free_shape(&self, cx: &FnCx, t: &Ty) -> bool {
        match self.t.subst.zonk(t) {
            Ty::Con(TyCon::Tensor, a) => matches!(a.get(1), Some(Ty::Var(v)) if !cx.mono.contains_key(&(false, *v))),
            _ => false,
        }
    }

    /// Whether shape `s` cannot be a single axis. `()` can: inference has
    /// refused a rank-0 operand, so here it is a shape nothing determined,
    /// perhaps by way of a generic caller, and the operation checks the
    /// rank when it runs.
    fn known_not_rank1(&self, s: &Ty) -> bool {
        !shape_axes(s).is_empty() && crate::tensor::lang::single_axis_of(self.r, s).is_none()
    }

    fn mismatch(&mut self, cx: &FnCx, span: Span, msg: String) {
        self.terr(cx, "E_TYPE_MISMATCH", span, msg);
    }

    // Inspect literal arrays in this binding list. Atom bindings can read
    // mutable slots, so their initializers do not establish a constant.
    fn const_int_array(atom: &Atom, binds: &Binds) -> Option<Vec<i64>> {
        let Atom::Local(id) = atom else { return None };
        let (_, _, rhs) = binds.iter().rev().find(|(bound, _, _)| bound == id)?;
        match rhs {
            IrRhs::ArrayLit(xs) => xs.iter().map(|x| match x {
                Atom::Int(n) => Some(*n),
                _ => None,
            }).collect(),
            _ => None,
        }
    }

    /// A call of a tensor builtin `bi` at the instantiated type `inst`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tensor_call(&mut self, cx: &mut FnCx, bi: crate::resolve::BuiltinId, inst: &Ty, args: Vec<Atom>, arg_tys: Vec<IrType>, ret: IrType, span: Span, b: &mut Binds) -> Atom {
        use crate::tensor::ad::{BinaryOp as Bo, UnaryOp as Uo};
        let r = self.r;
        let (name, module) = (r.builtins[bi.index()].name, r.builtins[bi.index()].module.unwrap_or(""));
        let fty = self.conc(cx, inst);
        if let Some(msg) = crate::infer::tensor_dtype_error(&r.builtins[bi.index()], &fty, r, &self.t.subst) {
            self.terr(cx, "E_TENSOR_DTYPE", span, msg);
            return Atom::Unit;
        }
        let (ps, rt) = match &fty {
            Ty::Fn(ps, rt, _) => (ps.clone(), (**rt).clone()),
            _ => (vec![], Ty::Error),
        };
        // Which operands, and whether the result, have no determined shape.
        let (free_arg, free): (Vec<bool>, bool) = match self.t.subst.zonk(inst) {
            Ty::Fn(ps, rt, _) => (ps.iter().map(|p| self.free_shape(cx, p)).collect(), self.free_shape(cx, &rt)),
            _ => (vec![], false),
        };
        let free_arg = |i: usize| free_arg.get(i).copied().unwrap_or(false);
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
                if let Ty::Tuple(axes) = &ax {
                    return self.ix_from_int_tuple(cx, axes, a(0), &rt, &extra, span, b);
                }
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
            (_, "from_array" | "from_bytes") => {
                let dt = rt_dt(self, cx);
                let dims = self.dims_atom(cx, &Self::shape_of(&rt), &extra, span, b);
                let op = if name == "from_bytes" { TensorOp::FromBytes(dt) } else { TensorOp::FromArray(dt) };
                op!(op, vec![a(0), dims])
            }
            (_, "to_bytes") => op!(TensorOp::ToBytes, vec![a(0)]),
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
                        let sh = Self::shape_of(&ps[0]);
                        if self.known_not_rank1(&sh) {
                            self.mismatch(cx, span, format!("`tensor::window` requires a rank-1 tensor, got shape `{}`.", self.ty_text(&sh)));
                            return Atom::Unit;
                        }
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
                if let (false, Some(x), Some(y)) = (free_arg(0), self.static_shape(&ps[0]), self.static_shape(&rt)) {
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
            (_, "permute" | "slice") => {
                // The size of each axis, for a shape something determined.
                let dims = |free: bool, t: &Ty| -> Option<Vec<Option<u64>>> {
                    (!free).then(|| shape_axes(&Self::shape_of(t)).iter().map(|ax| axis_static_size(self.r, ax)).collect())
                };
                let (input, output) = (dims(free_arg(0), &ps[0]), dims(free, &rt));
                if let (Some(x), Some(y)) = (&input, &output) {
                    if x.len() != y.len() {
                        self.mismatch(cx, span, format!("`tensor::{name}` preserves rank, but the input rank is {} and the result rank is {}.", x.len(), y.len()));
                        return Atom::Unit;
                    }
                }
                let first = Self::const_int_array(&a(1), b);
                let all_static = [&input, &output].iter().all(|ds| ds.as_ref().is_some_and(|ds| ds.iter().all(Option::is_some)));
                let (op, proven, bad) = if name == "permute" {
                    let size = |ds: &Option<Vec<Option<u64>>>, i: usize| ds.as_ref().and_then(|ds| ds[i]);
                    let bad = first.as_ref().is_some_and(|perm| {
                        let rank = input.as_ref().or(output.as_ref()).map_or(perm.len(), Vec::len);
                        let mut seen = vec![false; rank];
                        perm.len() != rank || perm.iter().enumerate().any(|(i, &p)| {
                            let Ok(p) = usize::try_from(p) else { return true };
                            p >= rank || std::mem::replace(&mut seen[p], true) || size(&input, p).zip(size(&output, i)).is_some_and(|(x, y)| x != y)
                        })
                    });
                    (TensorOp::Permute, first.is_some() && all_static, bad)
                } else {
                    let lengths = Self::const_int_array(&a(2), b);
                    let known = |xs: &Vec<i64>| xs.iter().copied().map(Some).collect::<Vec<_>>();
                    if let Some(msg) = crate::tensor::lang::slice_error(
                        input.as_deref(), output.as_deref(),
                        first.as_ref().map(known).as_deref(), lengths.as_ref().map(known).as_deref(),
                    ) {
                        self.mismatch(cx, span, msg);
                        return Atom::Unit;
                    }
                    (TensorOp::Slice, first.is_some() && lengths.is_some() && all_static, false)
                };
                if bad {
                    let fmt_dims = |ds: &Option<Vec<Option<u64>>>| match ds {
                        Some(ds) => {
                            let inner: Vec<String> = ds.iter().map(|d| d.map_or_else(|| "?".to_string(), |n| n.to_string())).collect();
                            format!("[{}]", inner.join(", "))
                        }
                        None => "(not determined)".to_string(),
                    };
                    self.mismatch(cx, span, format!("`tensor::{name}` arguments are inconsistent with input shape {} and result shape {}.", fmt_dims(&input), fmt_dims(&output)));
                    return Atom::Unit;
                }
                let x = op!(op, args);
                if free || proven {
                    x
                } else {
                    self.checked_dims(cx, x, &rt, &extra, ret, span, b)
                }
            }
            (_, "broadcast") => {
                if let (false, Some(x), Some(y)) = (free_arg(0), self.static_shape(&ps[0]), self.static_shape(&rt)) {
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
                let shapes = [(!free_arg(0)).then_some(&ps[0]), (!free_arg(1)).then_some(&ps[1]), (!free).then_some(&rt)];
                self.concatenate(cx, shapes, a(0), a(1), &extra, ret, span, b)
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
            (_, "row_max_detached") => op!(TensorOp::RowMaxDetached, vec![a(0)]),
            (_, "softmax") => {
                // The last axis. `()` is rank 0 or a shape nothing
                // determined, perhaps by way of a generic caller: count the
                // axes when it runs.
                let axis = match shape_axes(&Self::shape_of(&rt)).len() {
                    0 => {
                        let ints = IrType::Array(Box::new(IrType::Int));
                        let dims = self.top(cx, TensorOp::Shape, vec![a(0)], ints.clone(), b);
                        let rank = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayLen, args: vec![dims], arg_types: vec![ints] }, IrType::Int, b);
                        self.int_op(cx, BuiltinOp::IntSub, rank, Atom::Int(1), b)
                    }
                    rank => Atom::Int(rank as i64 - 1),
                };
                op!(TensorOp::Softmax, vec![a(0), axis])
            }
            (_, "layernorm") => {
                let x_axes = shape_axes(&Self::shape_of(&ps[0]));
                let g_axes = shape_axes(&Self::shape_of(&ps[1]));
                match (x_axes.last(), &g_axes[..]) {
                    (Some(l), [g]) => {
                        if let Some((m, n)) = axis_static_size(self.r, l).zip(axis_static_size(self.r, g)).filter(|(m, n)| m != n) {
                            let msg = layernorm_size_mismatch(&self.ty_text(l), m, &self.ty_text(g), n);
                            self.mismatch(cx, span, msg);
                        }
                    }
                    _ => {
                        let shown = crate::tensor::lang::shapes_text(&[&x_axes, &g_axes], &mut |t| self.ty_text(t));
                        let msg = format!("`tensor::layernorm` over shape {} needs rank-1 gamma and beta matching its last axis, not {}.", shown[0], shown[1]);
                        self.mismatch(cx, span, msg);
                    }
                }
                op!(TensorOp::LayerNorm, vec![a(0), a(1), a(2), a(3)])
            }
            (_, "matmul") => op!(TensorOp::MatMul, vec![a(0), a(1)]),
            (_, "bmm") => op!(TensorOp::Bmm, vec![a(0), a(1)]),
            (_, "dot") => {
                let sh = Self::shape_of(&ps[0]);
                if self.known_not_rank1(&sh) {
                    self.mismatch(cx, span, format!("`tensor::dot` requires rank-1 tensors, got shape `{}`.", self.ty_text(&sh)));
                    return Atom::Unit;
                }
                op!(TensorOp::Dot, vec![a(0), a(1)])
            }
            (_, "conv2d") => {
                let statics = (self.static_shape(&ps[0]), self.static_shape(&ps[1]), self.static_shape(&rt));
                if let (Some(x), Some(w), Some(y)) = &statics {
                    let ok = x.len() == 4 && w.len() == 4 && y.len() == 4 && w[2] > 0 && w[3] > 0 && x[2] >= w[2] && x[3] >= w[3] && y[2] == x[2] - w[2] + 1 && y[3] == x[3] - w[3] + 1;
                    if !ok {
                        let msg = format!("`tensor::conv2d` of input {:?} and kernel {:?} (stride 1, no padding) does not give {:?}.", x, w, y);
                        self.mismatch(cx, span, msg);
                    }
                }
                let cfg = self.consts(cx, &[1, 1, 0, 0, 0, 0], b);
                let all_static = matches!(statics, (Some(_), Some(_), Some(_)));
                if all_static || free {
                    op!(TensorOp::Conv2d, vec![a(0), a(1), cfg])
                } else {
                    // v0.8-final (Fable H5): some size is known only at run
                    // time, so the declared result shape is checked when the
                    // program runs (`E_TENSOR_SHAPE` on a mismatch).
                    let rank = shape_axes(&Self::shape_of(&rt)).len();
                    if rank != 4 {
                        let msg = format!("`tensor::conv2d` gives a rank-4 tensor (batch, channels, height, width), not one of shape {}.", self.ty_text(&Self::shape_of(&rt)));
                        self.mismatch(cx, span, msg);
                        return Atom::Unit;
                    }
                    let c = self.top(cx, TensorOp::Conv2d, vec![a(0), a(1), cfg], ret.clone(), b);
                    self.checked_dims(cx, c, &rt, &extra, ret, span, b)
                }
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
                // rc2 (Fable H3): one binder per axis; a binder over a whole
                // tuple shape (`[p => m[p]]` on a matrix) has no single range.
                if let Some(ax) = fps.iter().find(|ax| matches!(ax, Ty::Tuple(_))) {
                    let names: Vec<&str> = ["i", "j", "k", "l", "m", "n"].into_iter().take(shape_axes(ax).len()).collect();
                    let msg = format!(
                        "A comprehension binds one index per axis, but this binder ranges over the whole shape `{}`: write `[{} => ...]` (and index with `m[{}]`).",
                        self.ty_text(ax),
                        names.join(", "),
                        names.join(", ")
                    );
                    self.terr(cx, "E_COMPREHENSION_SHAPE", span, msg);
                    return Atom::Unit;
                }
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

    /// `tensor::concatenate(x, y)` along the first axis (rc2, Astra B2). The
    /// builtin's type leaves the result shape free (there is no type-level
    /// arithmetic), so the shapes are checked here: statically when every
    /// size is known, and otherwise at run time, trapping `E_TENSOR_SHAPE`
    /// before a tensor whose dims contradict its type can exist.
    ///
    /// `shapes` are the types of `x`, `y` and the result, `None` for one whose
    /// shape nothing determined: it claims nothing, and the runtime op checks
    /// that the ranks and the other axes agree.
    #[allow(clippy::too_many_arguments)]
    fn concatenate(&mut self, cx: &mut FnCx, shapes: [Option<&Ty>; 3], x: Atom, y: Atom, extra: &[(Atom, IrType)], ret: IrType, span: Span, b: &mut Binds) -> Atom {
        let axes = shapes.map(|t| t.map(|t| shape_axes(&Self::shape_of(t))));
        let known: Vec<&[Ty]> = axes.iter().flatten().map(Vec::as_slice).collect();
        let shown = |s: &Self| {
            let mut texts = crate::tensor::lang::shapes_text(&known, &mut |t| s.ty_text(t)).into_iter();
            axes.each_ref().map(|a| a.as_ref().and_then(|_| texts.next()).unwrap_or_else(|| "(not determined)".to_string()))
        };
        if known.iter().any(|s| s.is_empty() || s.len() != known[0].len()) {
            let t = shown(self);
            let msg = format!(
                "`tensor::concatenate` joins two tensors of the same rank (at least 1) into one of that rank, but here the shapes are {}, {} and the result {} (annotate the result's type).",
                t[0], t[1], t[2]
            );
            self.mismatch(cx, span, msg);
            return Atom::Unit;
        }
        // v0.8-final (Fable H1): only two static sizes can be told apart
        // here. A runtime set may have any size, also when it is another
        // set or a static one, so those are checked when the program runs.
        let sizes: Vec<Vec<Option<u64>>> = known.iter().map(|s| s.iter().map(|t| axis_static_size(self.r, t)).collect()).collect();
        let rank = known.first().map_or(0, |s| s.len());
        let mut bad = (1..rank).any(|k| {
            let mut ns = sizes.iter().filter_map(|s| s[k]);
            ns.next().is_some_and(|n| ns.any(|m| m != n))
        });
        if let [x, y, z] = &sizes[..] {
            bad |= matches!((x[0], y[0], z[0]), (Some(m), Some(n), Some(k)) if m.checked_add(n) != Some(k));
        }
        if bad {
            let t = shown(self);
            let msg = match shapes[2] {
                Some(_) => format!("`tensor::concatenate` of shapes {} and {} along the first axis does not give {}.", t[0], t[1], t[2]),
                None => format!("`tensor::concatenate` of shapes {} and {} along the first axis: the other axes differ.", t[0], t[1]),
            };
            self.mismatch(cx, span, msg);
            return Atom::Unit;
        }
        let all_static = known.len() == 3 && sizes.iter().flatten().all(Option::is_some);
        let Some(rt) = shapes[2].filter(|_| !all_static) else {
            return self.top(cx, TensorOp::Concat, vec![x, y, Atom::Int(0)], ret, b);
        };
        // Some size is known only at run time: compare the joined dims with
        // the result type's.
        // (The witnesses for runtime sizes come from the operands and the
        // locals, never from the joined tensor itself.)
        let c = self.top(cx, TensorOp::Concat, vec![x, y, Atom::Int(0)], ret.clone(), b);
        self.checked_dims(cx, c, rt, extra, ret, span, b)
    }

    /// `c`, the result of a tensor op whose type leaves the result shape
    /// free (`concatenate`, `conv2d`), checked against the declared result
    /// type `rt` at run time: equal dims pass `c` through; any other dims
    /// trap `E_TENSOR_SHAPE` before a tensor whose dims contradict its type
    /// can exist. (The witnesses for runtime sizes come from the operands
    /// and the locals, never from `c` itself.)
    #[allow(clippy::too_many_arguments)]
    fn checked_dims(&mut self, cx: &mut FnCx, c: Atom, rt: &Ty, extra: &[(Atom, IrType)], ret: IrType, span: Span, b: &mut Binds) -> Atom {
        let want = self.dims_atom(cx, &Self::shape_of(rt), extra, span, b);
        let ints = IrType::Array(Box::new(IrType::Int));
        let got = self.top(cx, TensorOp::Shape, vec![c.clone()], ints.clone(), b);
        let same = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Eq), args: vec![got.clone(), want.clone()], arg_types: vec![ints.clone(), ints] }, IrType::Bool, b);
        // Mismatch (the ranks agree): broadcasting the actual dims to the
        // declared ones and back traps `E_TENSOR_SHAPE: cannot broadcast
        // ...`, since two shapes of one rank that broadcast both ways are
        // equal.
        let mut fb: Binds = Vec::new();
        let bc = self.top(cx, TensorOp::BroadcastTo, vec![c.clone(), want], ret.clone(), &mut fb);
        let trap = self.top(cx, TensorOp::BroadcastTo, vec![bc, got], ret.clone(), &mut fb);
        let sw = IrExpr::Switch {
            scrut: same,
            ty: IrType::Bool,
            arms: vec![SwitchArm { pat: SwitchPat::Bool(true), bindings: vec![], body: IrExpr::Atom(c) }],
            default: Some(Box::new(wrap(fb, IrExpr::Atom(trap)))),
        };
        self.bind_expr(cx, sw, ret, b)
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
        self.bind_rhs(cx, IrRhs::Builtin { op, args, arg_types: arg_tys }, ret, b)
    }
}
