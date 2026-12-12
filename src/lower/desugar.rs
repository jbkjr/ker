//! Desugaring: function contracts and termination checks, operator,
//! builtin and trait-method dispatch, `for` loops, pipes and special call
//! shapes, std helpers.

use super::*;
use super::expr::bool_switch;
use super::matching::ArmBody;

impl<'r> Lowerer<'r> {
    // -----------------------------------------------------------------------
    // Function bodies and contracts

    #[allow(clippy::too_many_arguments)]
    pub(super) fn fn_body(&mut self, cx: &mut FnCx, f: &'r FnDecl, plocals: &[LocalId], params: &[(LocalId, IrType)], ret: &IrType, target: RecTarget, def: Option<DefId>, own_captures: &[NodeId]) -> IrExpr {
        if f.params.iter().all(|p| p.pat.is_none()) {
            return self.fn_body_core(cx, f, plocals, params, ret, target, def, own_captures);
        }
        let (pl, ps, rt, oc) = (plocals.to_vec(), params.to_vec(), ret.clone(), own_captures.to_vec());
        self.with_param_pats(cx, &f.params, Box::new(move |s: &mut Lowerer<'r>, c: &mut FnCx| s.fn_body_core(c, f, &pl, &ps, &rt, target, def, &oc)))
    }

    #[allow(clippy::too_many_arguments)]
    fn fn_body_core(&mut self, cx: &mut FnCx, f: &'r FnDecl, plocals: &[LocalId], params: &[(LocalId, IrType)], ret: &IrType, target: RecTarget, def: Option<DefId>, own_captures: &[NodeId]) -> IrExpr {
        let mut b: Binds = Vec::new();
        let status = |s: &Self, i: usize| def.and_then(|d| s.status.get(&(d, i)).copied()).unwrap_or(ContractStatus::RuntimeCheck);
        for (i, c) in f.contracts.iter().enumerate() {
            match c.kind {
                ast::ContractKind::Requires | ast::ContractKind::SpecRequires => {
                    let is_spec = c.kind.is_spec();
                    if is_spec && self.release {
                        continue;
                    }
                    let is_proved = !is_spec && status(self, i) == ContractStatus::Proved;
                    if is_proved && !self.verify_proved {
                        continue;
                    }
                    let a = self.atom(cx, &c.expr, &mut b);
                    let msg = format!("precondition of `{}` failed: {} {}", f.name, c.kind.as_str(), crate::fmt::expr_to_string(&c.expr));
                    self.check_with(cx, ContractKind::Requires, a, msg, c.span, is_spec, is_proved, &mut b);
                }
                ast::ContractKind::Decreases => {
                    // Measure function over the same parameters (and captures).
                    let ptys: Vec<(Option<NodeId>, IrType)> = f.params.iter().zip(params).map(|(p, (_, t))| (Some(p.id), t.clone())).collect();
                    let (mf, mcaps) = self.lift(cx, FnKind::Measure, "measure", own_captures, ptys, IrType::Int, c.span, |s, mc, _, _| s.tail(mc, &c.expr));
                    let m = cx.fresh();
                    let mut args = mcaps;
                    args.extend(plocals.iter().map(|l| Atom::Local(*l)));
                    b.push((m, IrType::Int, IrRhs::CallDirect { func: mf, args }));
                    cx.env.insert(c.result_id, Bind::Local(m, IrType::Int));
                    cx.measure = Some(Measure {
                        func: mf,
                        key: c.result_id,
                        target,
                        captures: own_captures.to_vec(),
                        message: format!("termination measure of `{}` did not decrease: decreases {}", f.name, crate::fmt::expr_to_string(&c.expr)),
                        blame: c.span,
                        // Neon H4: a proved measure keeps its run-time
                        // checks; under `verify-proved` they are `proved`.
                        proved: self.verify_proved && status(self, i) == ContractStatus::Proved,
                    });
                }
                _ => {}
            }
        }
        let ensures: Vec<(usize, &Contract, bool, bool)> = f
            .contracts
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                if !c.kind.is_ensures() {
                    return None;
                }
                let is_spec = c.kind.is_spec();
                if is_spec && self.release {
                    return None;
                }
                let is_proved = !is_spec && status(self, i) == ContractStatus::Proved;
                if is_proved && !self.verify_proved {
                    return None;
                }
                Some((i, c, is_spec, is_proved))
            })
            .collect();
        if ensures.is_empty() {
            let tail = self.fn_block(cx, &f.body, ret.clone());
            return wrap(b, tail);
        }
        let body = self.fn_block(cx, &f.body, ret.clone());
        let res = self.bind_expr(cx, body, ret.clone(), &mut b);
        let res_local = self.as_local(cx, res.clone(), ret.clone(), &mut b);
        for (_, c, is_spec, is_proved) in ensures {
            cx.env.insert(c.result_id, Bind::Local(res_local, ret.clone()));
            let a = self.atom(cx, &c.expr, &mut b);
            let msg = format!("postcondition of `{}` failed: {} {}", f.name, c.kind.as_str(), crate::fmt::expr_to_string(&c.expr));
            self.check_with(cx, ContractKind::Ensures, a, msg, c.span, is_spec, is_proved, &mut b);
        }
        wrap(b, IrExpr::Atom(res))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_with(&mut self, cx: &mut FnCx, kind: ContractKind, cond: Atom, message: String, blame: Span, spec: bool, proved: bool, b: &mut Binds) {
        let l = cx.fresh();
        b.push((l, IrType::Unit, IrRhs::ContractCheck { kind, cond, message, source: cx.source, blame, caller: None, spec, proved }));
    }

    /// `--contracts=verify-proved`: the domain obligation the prover
    /// discharged at `node` (an index read, `%`, `int::quot`/`int::rem`,
    /// `array::dot`), if any.
    pub(super) fn proved_domain(&self, node: NodeId) -> Option<DomainKind> {
        self.proved_domain_at(node, 0)
    }

    /// `proved_domain` for obligation `sub` of `node` (`1 + segment` for an
    /// index in an assignment target, see `DomainSite::sub`).
    pub(super) fn proved_domain_at(&self, node: NodeId, sub: u32) -> Option<DomainKind> {
        if !self.verify_proved {
            return None;
        }
        self.proved_domain.get(&(node, sub)).copied()
    }

    /// `verify-proved` guard for a proved key read `base[idx]` on a std
    /// `Dict` / `SortedDict` (`t`, its surface type): `base.has(idx)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_dict_key(&mut self, cx: &mut FnCx, t: &Ty, x: &Atom, k: &Atom, base: &Expr, idx: &Expr, blame: Span, b: &mut Binds) {
        let (b_s, k_s) = (crate::fmt::expr_to_string(base), crate::fmt::expr_to_string(idx));
        self.verify_dict_key_s(cx, t, x, k, &b_s, &k_s, blame, b);
    }

    /// `verify_dict_key` with the base and key already shown.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_dict_key_s(&mut self, cx: &mut FnCx, t: &Ty, x: &Atom, k: &Atom, b_s: &str, k_s: &str, blame: Span, b: &mut Binds) {
        let sorted = match self.std_head(t) {
            Some("Dict") => false,
            Some("SortedDict") => true,
            _ => return,
        };
        let kt = match t {
            Ty::Con(_, a) => a.first().cloned().unwrap_or(Ty::Error),
            _ => Ty::Error,
        };
        let f = Ty::Fn(vec![t.clone(), kt], Box::new(Ty::bool()), Box::new(Ty::RowEmpty));
        let has = self.std_call(cx, if sorted { "sorted_dict__contains" } else { "dict__contains" }, f, vec![x.clone(), k.clone()], b);
        self.proved_domain_check(cx, has, format!("{b_s}.has({k_s}) for `{b_s}[{k_s}]`"), blame, b);
    }

    /// A `proved` check of a statically discharged domain obligation:
    /// firing it is a prover soundness bug, reported before the operation's
    /// own run-time check (bounds, key, divisor, length) could trap.
    pub(super) fn proved_domain_check(&mut self, cx: &mut FnCx, cond: Atom, what: String, blame: Span, b: &mut Binds) {
        let msg = format!("statically proved domain obligation failed: {}", what);
        self.check_with(cx, ContractKind::Assert, cond, msg, blame, false, true, b);
    }

    /// `verify-proved` guard for a proved `xs[i]` on an array.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_array_index(&mut self, cx: &mut FnCx, xs: &Atom, i: &Atom, arr_ty: IrType, base: &Expr, idx: &Expr, blame: Span, b: &mut Binds) {
        let (b_s, i_s) = (crate::fmt::expr_to_string(base), crate::fmt::expr_to_string(idx));
        self.verify_array_index_s(cx, xs, i, arr_ty, &b_s, &i_s, blame, b);
    }

    /// `verify_array_index` with the base and index already shown.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_array_index_s(&mut self, cx: &mut FnCx, xs: &Atom, i: &Atom, arr_ty: IrType, b_s: &str, i_s: &str, blame: Span, b: &mut Binds) {
        let nonneg = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Ge), args: vec![i.clone(), Atom::Int(0)], arg_types: vec![IrType::Int, IrType::Int] }, IrType::Bool, b);
        self.proved_domain_check(cx, nonneg, format!("0 <= {i_s} for `{b_s}[{i_s}]`"), blame, b);
        let len = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayLen, args: vec![xs.clone()], arg_types: vec![arr_ty] }, IrType::Int, b);
        let below = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Lt), args: vec![i.clone(), len], arg_types: vec![IrType::Int, IrType::Int] }, IrType::Bool, b);
        self.proved_domain_check(cx, below, format!("{i_s} < len({b_s}) for `{b_s}[{i_s}]`"), blame, b);
    }

    /// `verify-proved` guards for a call whose divisor (`int::quot`,
    /// `int::rem`), `array::dot` lengths or `Index::index` index / key the
    /// prover discharged. `args` are the call's arguments as the prover
    /// sees them (a dot-call's receiver first, a pipe's left side in its
    /// placeholder's position).
    pub(super) fn verify_proved_call(&mut self, cx: &mut FnCx, e: &'r Expr, args: &[&'r Expr], atoms: &[Atom], tys: &[IrType], b: &mut Binds) {
        if atoms.len() != 2 || args.len() != 2 {
            return;
        }
        match self.proved_domain(e.id) {
            Some(DomainKind::ArrayIndex) if matches!(tys[0], IrType::Array(_)) && tys[1] == IrType::Int => {
                self.verify_array_index(cx, &atoms[0], &atoms[1], tys[0].clone(), args[0], args[1], e.span, b);
            }
            Some(DomainKind::KeyIndex) => {
                let t = self.ety_surface(cx, args[0]);
                self.verify_dict_key(cx, &t, &atoms[0], &atoms[1], args[0], args[1], e.span, b);
            }
            Some(DomainKind::Divisor) if tys[1] == IrType::Int => {
                let d_s = crate::fmt::expr_to_string(args[1]);
                let ne = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Ne), args: vec![atoms[1].clone(), Atom::Int(0)], arg_types: vec![IrType::Int, IrType::Int] }, IrType::Bool, b);
                self.proved_domain_check(cx, ne, format!("{d_s} != 0"), e.span, b);
            }
            Some(DomainKind::DotLength) if matches!(tys[0], IrType::Array(_)) && matches!(tys[1], IrType::Array(_)) => {
                let (a_s, b_s) = (crate::fmt::expr_to_string(args[0]), crate::fmt::expr_to_string(args[1]));
                let la = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayLen, args: vec![atoms[0].clone()], arg_types: vec![tys[0].clone()] }, IrType::Int, b);
                let lb = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayLen, args: vec![atoms[1].clone()], arg_types: vec![tys[1].clone()] }, IrType::Int, b);
                let eq = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Eq), args: vec![la, lb], arg_types: vec![IrType::Int, IrType::Int] }, IrType::Bool, b);
                self.proved_domain_check(cx, eq, format!("len({a_s}) == len({b_s})"), e.span, b);
            }
            _ => {}
        }
    }

    pub(super) fn decreases_check(&mut self, cx: &mut FnCx, target: RecTarget, args: &[Atom], b: &mut Binds) {
        let Some(m) = cx.measure.clone() else { return };
        if m.target != target {
            return;
        }
        let Some(Bind::Local(cur, _)) = cx.env.get(&m.key).cloned() else { return };
        let mut margs = self.capture_atoms(cx, &m.captures);
        margs.extend(args.iter().cloned());
        let m2 = self.bind_rhs(cx, IrRhs::CallDirect { func: m.func, args: margs }, IrType::Int, b);
        let nonneg = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Ge), args: vec![m2.clone(), Atom::Int(0)], arg_types: vec![IrType::Int, IrType::Int] }, IrType::Bool, b);
        self.check_with(cx, ContractKind::Decreases, nonneg, format!("{} (measure became negative)", m.message), m.blame, false, m.proved, b);
        let smaller = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Lt), args: vec![m2, Atom::Local(cur)], arg_types: vec![IrType::Int, IrType::Int] }, IrType::Bool, b);
        self.check_with(cx, ContractKind::Decreases, smaller, m.message.clone(), m.blame, false, m.proved, b);
    }

    /// Instantiation of a trait method's own type variables at a use (they
    /// follow the impl head's variables in an impl method's scheme).
    fn method_extra_args(&self, cx: &FnCx, tr: TraitId, i: u32, inst: &Ty) -> Vec<Ty> {
        let Some(sc) = self.t.method_schemes.get(&(tr, i)) else { return vec![] };
        let cty = self.conc(cx, inst);
        let mut out = Vec::new();
        match_gen(&sc.ty, &cty, &mut out);
        (1..sc.kinds.len())
            .map(|j| match sc.kinds[j] {
                Kind::RecordRow | Kind::EffectRow => Ty::RowEmpty,
                Kind::Type => out.get(j).cloned().flatten().filter(|t| !matches!(t, Ty::RowEmpty | Ty::RowExt(..))).unwrap_or(Ty::unit()),
            })
            .collect()
    }

    /// The type a trait method is used at (the trait's parameter).
    pub(super) fn method_self_ty(&self, cx: &FnCx, tr: TraitId, i: u32, inst: &Ty) -> Ty {
        let cty = self.conc(cx, inst);
        match self.t.method_schemes.get(&(tr, i)) {
            Some(sc) => {
                let mut out = Vec::new();
                match_gen(&sc.ty, &cty, &mut out);
                out.first().cloned().flatten().unwrap_or(Ty::unit())
            }
            None => Ty::unit(),
        }
    }

    /// Report that a use of a derived core trait can't run because a type
    /// inside it has a hand-written impl the structural runtime can't call.
    pub(super) fn core_override_unsupported(&mut self, d: DefId, span: Span, what: &str) {
        self.diags.push(
            Diagnostic::error("E_UNSUPPORTED_RUNTIME", self.r.def(d).source, span, format!("{} type-checks in Ker v0.2a, but running it is not supported yet (the evaluator support lands in Wave 3).", what))
                .with_hint("Hand-written `Eq`/`Ord`/`Show` impls run when the value itself is compared or shown; inside a container or a built-in collection they need Wave 3. Use `ker check` for now."),
        );
    }

    /// `==`, `!=`, `<`, ... at a type whose owner wrote `impl Eq` / `impl
    /// Ord`: call that impl (`<` is `cmp(x, y) == Less`, `<=` is
    /// `cmp(x, y) != Greater`, ...). `None` means the derived structural
    /// comparison applies.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn core_compare(&mut self, cx: &mut FnCx, op: BinOp, x: &Atom, y: &Atom, l: &Expr, span: Span, b: &mut Binds) -> Option<Atom> {
        let r = self.r;
        let is_eq = matches!(op, BinOp::Eq | BinOp::Ne);
        let tr = r.trait_named(if is_eq { "Eq" } else { "Ord" })?;
        let lt_s = self.ety_surface(cx, l);
        let lt = self.ety(cx, l);
        if !matches!(self.t.instance_for(r, tr, &lt_s), Some(Instance::Impl(..))) {
            let ct = if is_eq { CoreTrait::Eq } else { CoreTrait::Ord };
            if self.core_override(tr, &lt_s, true) && !self.register_core_impls(tr, ct, &lt_s, cx.def) {
                let what = if is_eq { "Comparing values that contain a type with a hand-written `Eq` impl" } else { "Ordering values that contain a type with a hand-written `Ord` impl" };
                self.core_override_unsupported(cx.def, span, what);
            }
            return None;
        }
        let ord = match r.lookup_type(r.std_module, &Path::simple("Ordering", Span::DUMMY)) {
            Some(crate::resolve::TypeRef::Type(tid)) => Ty::Con(TyCon::Adt(tid), vec![]),
            _ => return None,
        };
        let ret = if is_eq { Ty::bool() } else { ord.clone() };
        let fty = Ty::Fn(vec![lt_s.clone(), lt_s], Box::new(ret.clone()), Box::new(Ty::RowEmpty));
        let rhs = self.method_call(cx, tr, 0, &fty, vec![x.clone(), y.clone()], vec![lt.clone(), lt]);
        let ret_ir = self.cty(cx, &ret);
        let res = self.bind_rhs(cx, rhs, ret_ir.clone(), b);
        let (want, cmp) = match op {
            BinOp::Eq => return Some(res),
            BinOp::Ne => return Some(self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Eq), args: vec![res, Atom::Bool(false)], arg_types: vec![IrType::Bool, IrType::Bool] }, IrType::Bool, b)),
            BinOp::Lt => ("Less", CmpOp::Eq),
            BinOp::Gt => ("Greater", CmpOp::Eq),
            BinOp::Le => ("Greater", CmpOp::Ne),
            _ => ("Less", CmpOp::Ne),
        };
        let Some(ValueRef::Ctor(c)) = r.lookup_value(r.std_module, &Path::simple(want, Span::DUMMY)) else { return None };
        let (ty, tag, _) = self.ctor_info(c);
        let k = self.bind_rhs(cx, IrRhs::Construct { ty, tag, args: vec![] }, ret_ir.clone(), b);
        Some(self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(cmp), args: vec![res, k], arg_types: vec![ret_ir.clone(), ret_ir] }, IrType::Bool, b))
    }

    /// `show(x)` where `x`'s type has a hand-written `impl Show`: the impl's
    /// function (called instead of the builtin). Any other builtin bounded
    /// by `Eq`/`Ord`/`Show` (maps, sorting, ...) at a type that mentions
    /// such an impl is reported as not runnable yet.
    pub(super) fn core_builtin(&mut self, cx: &FnCx, bi: crate::resolve::BuiltinId, inst: &Ty, span: Span) -> Option<FnId> {
        let r = self.r;
        let bf = &r.builtins[bi.index()];
        if bf.bounds.is_empty() {
            return None;
        }
        let cinst = self.conc(cx, inst);
        // `show(x)` / `cmp(x, y)` where `x`'s type has a hand-written `Show`
        // / `Ord` impl: call it. With such impls only nested inside `x`, the
        // builtin runs and calls them through the registered core impls.
        for (bname, trn, ct) in [("show", "Show", CoreTrait::Show), ("cmp", "Ord", CoreTrait::Ord)] {
            if bf.name != bname || bf.module.is_some() {
                continue;
            }
            let (Some(tr), Ty::Fn(ps, ..)) = (r.trait_named(trn), &cinst) else { continue };
            let Some(p) = ps.first() else { continue };
            if let Some(Instance::Impl(imp, iargs)) = self.t.instance_for(r, tr, p) {
                if let Some((_, md)) = r.impls[imp.index()].methods.iter().find(|(n, _)| n == bname) {
                    return Some(self.instance(*md, iargs));
                }
            }
            if !self.core_override(tr, p, false) || self.register_core_impls(tr, ct, p, cx.def) {
                return None;
            }
        }
        for (trn, _) in bf.bounds {
            let Some(tr) = r.trait_named(trn) else { continue };
            if r.trait_(tr).structural && self.core_override(tr, &cinst, false) {
                self.core_override_unsupported(cx.def, span, "This built-in, at a type with a hand-written core-trait impl,");
                break;
            }
        }
        None
    }

    pub(super) fn method_call(&mut self, cx: &FnCx, tr: TraitId, i: u32, inst: &Ty, args: Vec<Atom>, arg_tys: Vec<IrType>) -> IrRhs {
        let r = self.r;
        let self_ty = self.method_self_ty(cx, tr, i, inst);
        let mname = r.trait_(tr).methods.get(i as usize).map(|m| m.name.clone()).unwrap_or_default();
        match self.t.instance_for(r, tr, &self_ty) {
            Some(Instance::Builtin) => {
                let tn = r.trait_(tr).name.as_str();
                // `from_int` at `Int` and `from_float` at `Float` are the
                // identity.
                let identity = matches!((tn, &self_ty), ("FromInt", Ty::Con(TyCon::Int | TyCon::Fin(_), _)) | ("FromFloat", Ty::Con(TyCon::Float, _)));
                if identity && args.len() == 1 {
                    return IrRhs::Atom(args[0].clone());
                }
                if let Ty::Con(TyCon::Tensor, _) = &self_ty {
                    use crate::tensor::ad::{BinaryOp as Bo, UnaryOp as Uo};
                    let top = match mname.as_str() {
                        "add" => TensorOp::Binary(Bo::Add),
                        "sub" => TensorOp::Binary(Bo::Sub),
                        "mul" => TensorOp::Binary(Bo::Mul),
                        "div" => TensorOp::Binary(Bo::Div),
                        _ => TensorOp::Unary(Uo::Neg),
                    };
                    return IrRhs::Builtin { op: BuiltinOp::Tensor(top), args, arg_types: arg_tys };
                }
                let op = builtin_method_op(tn, &mname, &self_ty);
                IrRhs::Builtin { op, args, arg_types: arg_tys }
            }
            Some(Instance::Impl(imp, mut iargs)) => match r.impls[imp.index()].methods.iter().find(|(n, _)| *n == mname) {
                Some((_, md)) => {
                    iargs.extend(self.method_extra_args(cx, tr, i, inst));
                    let fid = self.instance(*md, iargs);
                    IrRhs::CallDirect { func: fid, args }
                }
                None => match self.default_method(cx, tr, i, inst) {
                    Some(fid) => IrRhs::CallDirect { func: fid, args },
                    None => IrRhs::Atom(Atom::Unit),
                },
            },
            None => IrRhs::Atom(Atom::Unit),
        }
    }

    /// A closure-ready function for a constructor, operation, builtin or
    /// trait method used as a value.
    pub(super) fn wrapper_for(&mut self, cx: &FnCx, v: ValueRef, inst: &Ty, fty: &IrType) -> FnId {
        let r = self.r;
        let (ptys, ret) = match fty {
            IrType::Fn(ps, rt) => (ps.clone(), (**rt).clone()),
            _ => (vec![], fty.clone()),
        };
        if let ValueRef::Builtin(bi) = v {
            if let Some(f) = self.core_builtin(cx, bi, inst, Span::DUMMY) {
                return f;
            }
        }
        if let ValueRef::Method(tr, i) = v {
            let self_ty = self.method_self_ty(cx, tr, i, inst);
            if let Some(Instance::Impl(imp, mut iargs)) = self.t.instance_for(r, tr, &self_ty) {
                let mname = r.trait_(tr).methods.get(i as usize).map(|m| m.name.clone()).unwrap_or_default();
                if let Some((_, md)) = r.impls[imp.index()].methods.iter().find(|(n, _)| *n == mname) {
                    iargs.extend(self.method_extra_args(cx, tr, i, inst));
                    return self.instance(*md, iargs);
                }
                if let Some(f) = self.default_method(cx, tr, i, inst) {
                    return f;
                }
            }
        }
        let key = format!("{:?}|{}{}", v, fty, super::mono::ix_key(&self.conc(cx, inst)));
        if let Some(f) = self.wrappers.get(&key) {
            return *f;
        }
        let label = match v {
            ValueRef::Ctor(c) => format!("ctor#{}", r.ctor(c).name),
            ValueRef::Op(o) => format!("op#{}.{}", r.effect(r.op(o).effect).name, r.op(o).name),
            ValueRef::Builtin(bi) => format!("builtin#{}", r.builtins[bi.index()].name),
            ValueRef::Method(tr, i) => format!("method#{}.{}", r.trait_(tr).name, r.trait_(tr).methods.get(i as usize).map(|m| m.name.as_str()).unwrap_or("?")),
            ValueRef::Def(d) => format!("def#{}", r.def(d).name),
        };
        let name = self.unique(&format!("{}<{}>", label, self.type_name(fty)));
        let fid = self.alloc_fn();
        self.wrappers.insert(key, fid);
        let mut wcx = FnCx { name: name.clone(), def: cx.def, source: cx.source, next: 0, env: HashMap::new(), mono: cx.mono.clone(), measure: None, fn_keys: Vec::new(), vars: HashSet::new(), loops: Vec::new(), ret_loop: None, escape: None, cell_keys: Vec::new() };
        let params: Vec<(LocalId, IrType)> = ptys.iter().map(|t| (wcx.fresh(), t.clone())).collect();
        let args: Vec<Atom> = params.iter().map(|(l, _)| Atom::Local(*l)).collect();
        let rhs = match v {
            ValueRef::Ctor(c) => {
                let (ty, tag, _) = self.ctor_info(c);
                IrRhs::Construct { ty, tag, args }
            }
            ValueRef::Op(o) => {
                let op = r.op(o);
                let effect_args = self.op_effect_args(cx, o, inst);
                IrRhs::Perform { effect: self.effect_map[&op.effect], op: op.index as u32, args, effect_args, target: None }
            }
            ValueRef::Builtin(bi) if self.is_tensor_builtin(bi) => {
                let mut wb: Binds = Vec::new();
                let a = self.tensor_call(&mut wcx, bi, inst, args, ptys.clone(), ret.clone(), Span::DUMMY, &mut wb);
                IrRhs::Expr(Box::new(wrap(wb, IrExpr::Atom(a))))
            }
            ValueRef::Builtin(bi) => IrRhs::Builtin { op: builtin_op(r.builtins[bi.index()].name, r.builtins[bi.index()].module), args, arg_types: ptys.clone() },
            ValueRef::Method(tr, i) => {
                let mut wb: Binds = Vec::new();
                if let Some(a) = self.builtin_index_method(&mut wcx, tr, i, inst, &args, &ptys, &ret, Span::DUMMY, &mut wb) {
                    IrRhs::Expr(Box::new(wrap(wb, IrExpr::Atom(a))))
                } else {
                    self.method_call(cx, tr, i, inst, args, ptys.clone())
                }
            }
            ValueRef::Def(_) => IrRhs::Atom(Atom::Unit),
        };
        let res = wcx.fresh();
        let body = IrExpr::Let { var: res, ty: ret.clone(), rhs, body: Box::new(IrExpr::Atom(Atom::Local(res))) };
        let origin = Some(label);
        let span = r.def(cx.def).span;
        self.set_fn(fid, name, origin, FnKind::Lambda, vec![], params, ret, body, &wcx, span);
        fid
    }

    /// `index` / `has` / `set_at` of the built-in `Index` / `IndexSet`
    /// instances (`Array`, `Dict`, `SortedDict`) called by name
    /// (`index(xs, i)`, `xs.has(i)`, a method value), with the semantics of
    /// `xs[i]` / `xs[i] = v`. `None` for every other method. (Before, these
    /// fell through `builtin_method_op` to `Show` and failed IR validation.)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn builtin_index_method(&mut self, cx: &mut FnCx, tr: TraitId, i: u32, inst: &Ty, args: &[Atom], arg_tys: &[IrType], ret: &IrType, span: Span, b: &mut Binds) -> Option<Atom> {
        let r = self.r;
        let t = r.trait_(tr);
        if !matches!(t.name.as_str(), "Index" | "IndexSet") || !r.modules[t.module].is_std() {
            return None;
        }
        let mname = t.methods.get(i as usize)?.name.clone();
        let self_ty = self.method_self_ty(cx, tr, i, inst);
        if !matches!(self.t.instance_for(r, tr, &self_ty), Some(Instance::Builtin)) {
            return None;
        }
        let targs = match &self_ty {
            Ty::Con(_, a) => a.clone(),
            _ => return None,
        };
        if matches!(self_ty, Ty::Con(TyCon::Tensor, _)) {
            return Some(match (mname.as_str(), args) {
                ("index", [t, k]) => self.tensor_index(cx, &self_ty, t.clone(), k.clone(), ret.clone(), b),
                ("has", [_, _]) => Atom::Bool(true),
                _ => return None,
            });
        }
        if matches!(self_ty, Ty::Con(TyCon::Array, _)) {
            let elem = targs.first().cloned().unwrap_or(Ty::Error);
            return Some(match (mname.as_str(), args) {
                ("index", [xs, k]) => self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayGet, args: vec![xs.clone(), k.clone()], arg_types: vec![arg_tys[0].clone(), IrType::Int] }, ret.clone(), b),
                ("has", [xs, k]) => {
                    let f = Ty::Fn(vec![self_ty.clone(), Ty::int()], Box::new(Ty::bool()), Box::new(Ty::RowEmpty));
                    self.std_call(cx, "array__has", f, vec![xs.clone(), k.clone()], b)
                }
                ("set_at", [xs, k, v]) => {
                    let et = self.ir(&elem);
                    self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArraySet, args: vec![xs.clone(), k.clone(), v.clone()], arg_types: vec![arg_tys[0].clone(), IrType::Int, et] }, ret.clone(), b)
                }
                _ => return None,
            });
        }
        let sorted = match self.std_head(&self_ty) {
            Some("Dict") => false,
            Some("SortedDict") => true,
            _ => return None,
        };
        let (kt, vt) = (targs.first().cloned().unwrap_or(Ty::Error), targs.get(1).cloned().unwrap_or(Ty::Error));
        let p = if sorted { "sorted_dict__" } else { "dict__" };
        Some(match (mname.as_str(), args) {
            ("index", [d, k]) => {
                let opt = self.option_ty(vt);
                let f = Ty::Fn(vec![self_ty.clone(), kt], Box::new(opt), Box::new(Ty::RowEmpty));
                let o = self.std_call(cx, &format!("{p}get"), f, vec![d.clone(), k.clone()], b);
                self.unwrap_or_trap(cx, o, ret.clone(), "KeyError: the key is not in the dict".into(), span, b)
            }
            ("has", [d, k]) => {
                let f = Ty::Fn(vec![self_ty.clone(), kt], Box::new(Ty::bool()), Box::new(Ty::RowEmpty));
                self.std_call(cx, &format!("{p}contains"), f, vec![d.clone(), k.clone()], b)
            }
            ("set_at", [d, k, v]) => {
                let f = Ty::Fn(vec![self_ty.clone(), kt, vt], Box::new(self_ty.clone()), Box::new(Ty::RowEmpty));
                self.std_call(cx, &format!("{p}insert"), f, vec![d.clone(), k.clone(), v.clone()], b)
            }
            _ => return None,
        })
    }

    /// A std definition by its prelude name (`dict__get`).
    fn std_def(&self, name: &str) -> Option<DefId> {
        let r = self.r;
        match r.scopes[r.std_module].values.get(name) {
            Some(ValueRef::Def(d)) => Some(*d),
            _ => r.defs.iter().find(|d| d.is_std && d.name == name).map(|d| d.id),
        }
    }

    /// The std type named `name` (`Option`, `Result`, `Ordering`).
    pub(super) fn std_tid(&self, name: &str) -> Option<TypeId> {
        let r = self.r;
        match r.lookup_type(r.std_module, &Path::simple(name, Span::DUMMY)) {
            Some(crate::resolve::TypeRef::Type(t)) => Some(t),
            _ => r.types.iter().find(|t| t.name == name && r.modules[t.module].is_std()).map(|t| t.id),
        }
    }

    /// Call std function `name` at the (concrete) function type `fty`.
    pub(super) fn std_call(&mut self, cx: &mut FnCx, name: &str, fty: Ty, args: Vec<Atom>, b: &mut Binds) -> Atom {
        let ret = match &fty {
            Ty::Fn(_, r, _) => self.ir(r),
            _ => IrType::Erased,
        };
        let Some(d) = self.std_def(name) else {
            return self.bind_rhs(cx, IrRhs::Atom(Atom::Unit), ret, b);
        };
        let targs = self.inst_args(cx, d, &fty);
        let fid = self.instance(d, targs);
        self.bind_rhs(cx, IrRhs::CallDirect { func: fid, args }, ret, b)
    }

    /// The name of the std data type at the head of `t`.
    pub(super) fn std_head<'a>(&'a self, t: &Ty) -> Option<&'a str> {
        let r = self.r;
        match t {
            Ty::Con(TyCon::Adt(tid), _) if r.modules[r.ty(*tid).module].is_std() => Some(r.ty(*tid).name.as_str()),
            _ => None,
        }
    }

    /// `for pat in iter { body }`: arrays (and maps, lists, dicts, sets,
    /// through a snapshot of their elements) by index; ranges by counter;
    /// anything else through `Iterable::iter` / `Iterator::next`.
    pub(super) fn for_loop(&mut self, cx: &mut FnCx, e: &'r Expr, pat: &'r Pat, iter: &'r Expr, body: &'r Block, b: &mut Binds) -> Atom {
        let it_ty = self.ety_surface(cx, iter);
        let item_ty = self.t.for_items.get(&e.id).map(|t| self.conc(cx, t)).unwrap_or(Ty::Error);
        let item_ir = self.ir(&item_ty);
        let coll = self.atom(cx, iter, b);
        let head = self.std_head(&it_ty).map(|s| s.to_string());
        let id = self.new_loop();
        // Counter loops over a snapshot array or a range.
        let counter = |s: &mut Self, cx: &mut FnCx, b: &mut Binds, arr: Option<Atom>, lo: Atom, hi: Atom| -> Atom {
            let i = cx.fresh();
            b.push((i, IrType::Int, IrRhs::Atom(lo)));
            cx.loops.push(id);
            let mut lb = Vec::new();
            let c = s.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Lt), args: vec![Atom::Local(i), hi], arg_types: vec![IrType::Int, IrType::Int] }, IrType::Bool, &mut lb);
            let mut yb = Vec::new();
            let x = match &arr {
                Some(a) => s.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayGet, args: vec![a.clone(), Atom::Local(i)], arg_types: vec![IrType::Array(Box::new(item_ir.clone())), IrType::Int] }, item_ir.clone(), &mut yb),
                None => s.bind_rhs(cx, IrRhs::Atom(Atom::Local(i)), IrType::Int, &mut yb),
            };
            let i1 = s.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::IntAdd, args: vec![Atom::Local(i), Atom::Int(1)], arg_types: vec![IrType::Int, IrType::Int] }, IrType::Int, &mut yb);
            s.bind_rhs(cx, IrRhs::Assign { var: i, value: i1 }, IrType::Unit, &mut yb);
            let xl = s.as_local(cx, x, item_ir.clone(), &mut yb);
            let m = s.compile_match(cx, xl, item_ty.clone(), vec![(pat, None, ArmBody::Rest(body, 0))]);
            let yes = wrap(yb, m);
            let mut nb = Vec::new();
            s.bind_rhs(cx, IrRhs::Break { id, value: Atom::Unit }, IrType::Unit, &mut nb);
            let no = wrap(nb, IrExpr::Atom(Atom::Unit));
            cx.loops.pop();
            let lbody = wrap(lb, bool_switch(c, yes, no));
            s.bind_rhs(cx, IrRhs::Loop { id, body: Box::new(lbody) }, IrType::Unit, b)
        };
        let to_array = |s: &mut Self, cx: &mut FnCx, b: &mut Binds, name: &str| -> Atom {
            let f = Ty::Fn(vec![it_ty.clone()], Box::new(Ty::array(item_ty.clone())), Box::new(Ty::RowEmpty));
            s.std_call(cx, name, f, vec![coll.clone()], b)
        };
        let arr = match (&it_ty, head.as_deref()) {
            (Ty::Con(TyCon::Array, _), _) => Some(coll.clone()),
            (_, Some("Dict")) => Some(to_array(self, cx, b, "dict__entries")),
            (_, Some("SortedDict")) => Some(to_array(self, cx, b, "sorted_dict__entries")),
            (_, Some("Set")) => Some(to_array(self, cx, b, "set__to_array")),
            (_, Some("List")) => Some(to_array(self, cx, b, "list__to_array")),
            _ => None,
        };
        if let Some(arr) = arr {
            let n = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayLen, args: vec![arr.clone()], arg_types: vec![IrType::Array(Box::new(item_ir.clone()))] }, IrType::Int, b);
            return counter(self, cx, b, Some(arr), Atom::Int(0), n);
        }
        if head.as_deref() == Some("Range") {
            let lo = self.bind_rhs(cx, IrRhs::FieldGet { base: coll.clone(), field: Field::Ctor(0) }, IrType::Int, b);
            let hi = self.bind_rhs(cx, IrRhs::FieldGet { base: coll.clone(), field: Field::Ctor(1) }, IrType::Int, b);
            return counter(self, cx, b, None, lo, hi);
        }
        // The general protocol: `var it = iter(c); loop { match next(it) ... }`.
        let r = self.r;
        let (Some(itr), Some(nxt)) = (r.trait_named("Iterable"), r.trait_named("Iterator")) else { return Atom::Unit };
        let Some(Instance::Impl(imp, iargs)) = self.t.instance_for(r, itr, &it_ty) else { return Atom::Unit };
        let Some((_, iter_md)) = r.impls[imp.index()].methods.iter().find(|(n, _)| n == "iter").cloned() else { return Atom::Unit };
        let iter_ret = match self.t.schemes.get(&iter_md).map(|sc| sc.ty.instantiate(&iargs)) {
            Some(Ty::Fn(_, rt, _)) => self.conc(cx, &rt),
            _ => Ty::Error,
        };
        let iter_fid = self.instance(iter_md, iargs);
        let it0 = self.bind_rhs(cx, IrRhs::CallDirect { func: iter_fid, args: vec![coll] }, self.ir(&iter_ret), b);
        let Some(Instance::Impl(nimp, nargs)) = self.t.instance_for(r, nxt, &iter_ret) else { return Atom::Unit };
        let Some((_, next_md)) = r.impls[nimp.index()].methods.iter().find(|(n, _)| n == "next").cloned() else { return Atom::Unit };
        let next_fid = self.instance(next_md, nargs);
        let it = cx.fresh();
        b.push((it, self.ir(&iter_ret), IrRhs::Atom(it0)));
        cx.loops.push(id);
        let mut lb = Vec::new();
        let o = self.bind_rhs(cx, IrRhs::CallDirect { func: next_fid, args: vec![Atom::Local(it)] }, IrType::Erased, &mut lb);
        let ol = self.as_local(cx, o, IrType::Erased, &mut lb);
        let Some(otid) = self.std_tid("Option") else { return Atom::Unit };
        let oidx = self.type_map[&otid];
        let pair = cx.fresh();
        let mut yb = Vec::new();
        let x = self.bind_rhs(cx, IrRhs::FieldGet { base: Atom::Local(pair), field: Field::Index(0) }, item_ir.clone(), &mut yb);
        let nx = self.bind_rhs(cx, IrRhs::FieldGet { base: Atom::Local(pair), field: Field::Index(1) }, self.ir(&iter_ret), &mut yb);
        self.bind_rhs(cx, IrRhs::Assign { var: it, value: nx }, IrType::Unit, &mut yb);
        let xl = self.as_local(cx, x, item_ir.clone(), &mut yb);
        let m = self.compile_match(cx, xl, item_ty.clone(), vec![(pat, None, ArmBody::Rest(body, 0))]);
        let yes = wrap(yb, m);
        let mut nb = Vec::new();
        self.bind_rhs(cx, IrRhs::Break { id, value: Atom::Unit }, IrType::Unit, &mut nb);
        let no = wrap(nb, IrExpr::Atom(Atom::Unit));
        cx.loops.pop();
        let sw = IrExpr::Switch {
            scrut: Atom::Local(ol),
            ty: IrType::Erased,
            arms: vec![SwitchArm { pat: SwitchPat::Ctor { ty: oidx, tag: 1 }, bindings: vec![(pair, IrType::Erased)], body: yes }],
            default: Some(Box::new(no)),
        };
        let lbody = wrap(lb, sw);
        self.bind_rhs(cx, IrRhs::Loop { id, body: Box::new(lbody) }, IrType::Unit, b)
    }

    /// Calls with v0.2a shapes: `x |> f(a, _)`, a capability operation
    /// `h.op(args)` (performed at the handle), a receiver dot-call
    /// `x.f(args)`.
    pub(super) fn special_call(&mut self, cx: &mut FnCx, e: &'r Expr, b: &mut Binds) -> Option<Atom> {
        let r = self.r;
        // A method is resolved on the whole call (or pipe), whereas
        // `(x.f)(...)` reads a function field and stays indirect.
        if let Some(dc) = self.t.dot_calls.get(&e.id).copied() {
            let (callee, mut srcs) = e.resolved_call_parts(r)?;
            let ExprKind::Field(base, ..) = &callee.kind else { return None };
            // Evaluate the input once before the receiver, then reuse it
            // in its parameter slot, as in the contract prover.
            let piped = match &e.kind {
                ExprKind::Binary(BinOp::Pipe, lhs, _) => Some((lhs.id, self.atom(cx, lhs, b))),
                _ => None,
            };
            srcs.insert(0, base);
            let mut atoms = Vec::with_capacity(srcs.len());
            let mut tys = Vec::with_capacity(srcs.len());
            for a in &srcs {
                atoms.push(match &piped {
                    Some((id, atom)) if *id == a.id => atom.clone(),
                    _ => self.atom(cx, a, b),
                });
                tys.push(self.ety(cx, a));
            }
            self.verify_proved_call(cx, e, &srcs, &atoms, &tys, b);
            let ret = self.ety(cx, e);
            let v = match dc {
                crate::infer::DotCall::Fn(v) => v,
                crate::infer::DotCall::Method(tr, i) => ValueRef::Method(tr, i),
            };
            return Some(self.call_value(cx, callee, v, atoms, tys, ret, e.span, b));
        }
        if let ExprKind::Binary(BinOp::Pipe, lhs, rhs) = &e.kind {
            if !r.pipe_placeholders.contains(&e.id) {
                return None;
            }
            let ExprKind::Call(f, args) = &rhs.kind else { return None };
            let la = self.atom(cx, lhs, b);
            let lt = self.ety(cx, lhs);
            let is_name = matches!(f.kind, ExprKind::Var(_) | ExprKind::Ctor(_));
            let pre = if is_name { None } else { Some(self.atom(cx, f, b)) };
            let (mut atoms, mut tys, mut srcs) = (Vec::new(), Vec::new(), Vec::new());
            for a in args {
                if matches!(a.kind, ExprKind::Placeholder) {
                    atoms.push(la.clone());
                    tys.push(lt.clone());
                    srcs.push(&**lhs);
                } else {
                    atoms.push(self.atom(cx, a, b));
                    tys.push(self.ety(cx, a));
                    srcs.push(a);
                }
            }
            if pre.is_none() {
                // Neon H4: a placeholder pipe's proved divisor / `dot`
                // length / index gets its `verify-proved` guard too.
                self.verify_proved_call(cx, e, &srcs, &atoms, &tys, b);
            }
            let ret = self.ety(cx, e);
            return Some(match pre {
                Some(c) => self.bind_rhs(cx, IrRhs::CallIndirect { callee: c, args: atoms }, ret, b),
                None => self.call_resolved(cx, f, atoms, tys, ret, e.span, b),
            });
        }
        let ExprKind::Call(callee, args) = &e.kind else { return None };
        let ExprKind::Field(base, _, _) = &callee.kind else { return None };
        if let Some(Inst { target: Target::Value(ValueRef::Op(o)), ty }) = self.t.insts.get(&callee.id).cloned() {
            let h = self.atom(cx, base, b);
            let atoms: Vec<Atom> = args.iter().map(|a| self.atom(cx, a, b)).collect();
            let op = r.op(o);
            let effect = self.effect_map[&op.effect];
            let effect_args = self.op_effect_args(cx, o, &ty);
            let ret = self.ety(cx, e);
            return Some(self.bind_rhs(cx, IrRhs::Perform { effect, op: op.index as u32, args: atoms, effect_args, target: Some(h) }, ret, b));
        }
        None
    }
}

pub(super) fn builtin_op(name: &str, module: Option<&str>) -> BuiltinOp {
    use BuiltinOp::*;
    match (module, name) {
        (Some("str"), "len") => StrByteLen,
        (Some("str"), "char_len") => StrCharLen,
        (Some("str"), "chars") => StrChars,
        (Some("str"), "slice") => StrSlice,
        (Some("str"), "starts_with") => StrStartsWith,
        (Some("str"), "ends_with") => StrEndsWith,
        (Some("str"), "contains") => StrContains,
        (Some("str"), "trim") => StrTrim,
        (Some("prim"), "codepoint_str") => StrFromCodepoint,
        (Some("prim"), "bytes_from_array") => BytesFromArray,
        (Some("prim"), "bytes_get") => BytesGet,
        (Some("prim"), "bytes_slice") => BytesSlice,
        (Some("prim"), "bytes_to_array") => BytesToArray,
        (Some("prim"), "bytes_from_str") => BytesFromStr,
        (Some("prim"), "bytes_is_utf8") => BytesIsUtf8,
        (Some("prim"), "bytes_to_str") => BytesToStr,
        (Some("prim"), "panic") => Panic,
        (Some("prim"), "isolate_run") => IsolateRun,
        (Some("prim"), "task_scope") => TaskScope,
        (Some("prim"), "shared_new") => SharedNew,
        (Some("prim"), "shared_read") => SharedRead,
        (Some("prim"), "shared_swap") => SharedSwap,
        (Some("prim"), "device_open") => DeviceOpen,
        (Some("prim"), "device_close") => DeviceClose,
        (Some("prim"), "device_take_handle") => DeviceTakeHandle,
        (Some("prim"), "device_take_err") => DeviceTakeErr,
        (Some("prim"), "device_take_tensor") => DeviceTakeTensor,
        (Some("prim"), "device_take_outputs") => DeviceTakeOutputs,
        (Some("prim"), "device_upload") => DeviceUpload,
        (Some("prim"), "device_download") => DeviceDownload,
        (Some("prim"), "device_sync") => DeviceSync,
        (Some("prim"), "device_info") => DeviceInfo,
        (Some("prim"), "device_kernel") => DeviceKernel,
        (Some("prim"), "device_compile") => DeviceCompile,
        (Some("prim"), "device_run") => DeviceRun,
        (Some("prim"), "device_take_dev") => DeviceTakeDev,
        (Some("ffi"), "close") => FfiClose,
        (Some("str"), "split") => StrSplit,
        (Some("str"), "join") => StrJoin,
        (Some("prim"), "parse_int") => ParseInt,
        (Some("prim"), "parse_float") => ParseFloat,
        (Some("prim"), "set") => ArraySet,
        (_, "show") => Show,
        (None, "cmp") => TotalCmp,
        (_, "approx") => Approx,
        (_, "to_float") => ToFloat,
        (_, "to_int") => ToInt,
        (_, "quot") => IntQuot,
        (_, "rem") => IntRem,
        (_, "sqrt") => Sqrt,
        (_, "exp") => Exp,
        (_, "log") => Log,
        (_, "wrapping_add") => WrappingAdd,
        (_, "wrapping_sub") => WrappingSub,
        (_, "wrapping_mul") => WrappingMul,
        (_, "bit_xor") => BitXor,
        (_, "bit_and") => BitAnd,
        (_, "bit_shr") => BitShr,
        (_, "bit_shl") => BitShl,
        (_, "debug_trace") => DebugTrace,
        (Some("fs"), "open_read_dir") => OpenReadDir,
        (Some("fs"), "open_write_dir") => OpenWriteDir,
        (_, "len") => ArrayLen,
        (_, "range") => Range,
        (_, "sum") => Sum,
        (_, "dot") => Dot,
        (_, "scale") => Scale,
        (_, "push") => ArrayPush,
        _ => Show,
    }
}

fn scalar_kind(t: &Ty) -> Option<ScalarKind> {
    Some(match t {
        Ty::Con(TyCon::I8, _) => ScalarKind::I8,
        Ty::Con(TyCon::I16, _) => ScalarKind::I16,
        Ty::Con(TyCon::I32, _) => ScalarKind::I32,
        Ty::Con(TyCon::U8, _) => ScalarKind::U8,
        Ty::Con(TyCon::U16, _) => ScalarKind::U16,
        Ty::Con(TyCon::U32, _) => ScalarKind::U32,
        Ty::Con(TyCon::U64, _) => ScalarKind::U64,
        Ty::Con(TyCon::F32, _) => ScalarKind::F32,
        _ => return None,
    })
}

fn builtin_method_op(trait_name: &str, method: &str, t: &Ty) -> BuiltinOp {
    use BuiltinOp::*;
    if let Some(k) = scalar_kind(t) {
        let op = match method {
            "add" => NumOp::Add,
            "sub" => NumOp::Sub,
            "mul" => NumOp::Mul,
            "div" => NumOp::Div,
            "neg" => NumOp::Neg,
            "from_int" => NumOp::FromInt,
            "from_float" => NumOp::FromFloat,
            "wrapping_add" => NumOp::WrappingAdd,
            "wrapping_sub" => NumOp::WrappingSub,
            "wrapping_mul" => NumOp::WrappingMul,
            "checked_add" => NumOp::CheckedAdd,
            "checked_sub" => NumOp::CheckedSub,
            "checked_mul" => NumOp::CheckedMul,
            "saturating_add" => NumOp::SaturatingAdd,
            "saturating_sub" => NumOp::SaturatingSub,
            "saturating_mul" => NumOp::SaturatingMul,
            "sqrt" => NumOp::Sqrt,
            "exp" => NumOp::Exp,
            "log" => NumOp::Log,
            _ => return Show,
        };
        let _ = trait_name;
        return Num(op, k);
    }
    let float = matches!(t, Ty::Con(TyCon::Float, _));
    match (trait_name, method) {
        ("Add", "add") => if float { FloatAdd } else { IntAdd },
        ("Sub", "sub") => if float { FloatSub } else { IntSub },
        ("Mul", "mul") => if float { FloatMul } else { IntMul },
        ("Neg", "neg") => if float { FloatNeg } else { IntNeg },
        ("Div", "div") => FloatDiv,
        ("Real", "sqrt") => Sqrt,
        ("Real", "exp") => Exp,
        ("Real", "log") => Log,
        ("FromInt", "from_int") => ToFloat,
        ("Wrapping", "wrapping_add") => WrappingAdd,
        ("Wrapping", "wrapping_sub") => WrappingSub,
        ("Wrapping", "wrapping_mul") => WrappingMul,
        ("Concat", _) => if matches!(t, Ty::Con(TyCon::Array, _)) { ArrayConcat } else { StrConcat },
        ("Len", _) => if matches!(t, Ty::Con(TyCon::Array, _)) { ArrayLen } else { StrByteLen },
        _ => Show,
    }
}
