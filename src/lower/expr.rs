//! Expressions and statements: A-normalization, closure conversion of
//! lambdas and local functions, names and calls, literals, interpolation,
//! mutable locals, places, loops and control transfer.

use super::*;
use super::matching::ArmBody;
use super::desugar::builtin_op;

/// One step of an assignable place, with the types it moves between.
enum PlaceStep {
    /// `xs[i]` on an `Array`.
    ArrayIndex(Atom),
    /// `d[k]` on a `Dict` / `SortedDict` (std function names).
    DictIndex { key: Atom, get: &'static str, insert: &'static str },
    /// `.f` on a record.
    Label(String),
    /// `.0` on a tuple of `n` components.
    TupleIndex(u32, usize),
    /// `.f` on the single constructor of a nominal type: field `i` of `n`.
    CtorField { ty: TypeIdx, tag: u32, index: u32, n: usize },
}

impl<'r> Lowerer<'r> {
    /// Bind a nested expression, splicing a plain `Let` chain.
    pub(super) fn bind_expr(&mut self, cx: &mut FnCx, e: IrExpr, ty: IrType, b: &mut Binds) -> Atom {
        let mut cur = e;
        loop {
            match cur {
                IrExpr::Let { var, ty: t, rhs, body } => {
                    b.push((var, t, rhs));
                    cur = *body;
                }
                IrExpr::Atom(a) => return a,
                other => {
                    let l = cx.fresh();
                    b.push((l, ty, IrRhs::Expr(Box::new(other))));
                    return Atom::Local(l);
                }
            }
        }
    }

    pub(super) fn bind_rhs(&mut self, cx: &mut FnCx, rhs: IrRhs, ty: IrType, b: &mut Binds) -> Atom {
        let l = cx.fresh();
        b.push((l, ty, rhs));
        Atom::Local(l)
    }

    pub(super) fn as_local(&mut self, cx: &mut FnCx, a: Atom, ty: IrType, b: &mut Binds) -> LocalId {
        match a {
            Atom::Local(l) => l,
            other => {
                let l = cx.fresh();
                b.push((l, ty, IrRhs::Atom(other)));
                l
            }
        }
    }

    // -----------------------------------------------------------------------
    // Free variables and lifting

    /// Surface binders bound outside a region and referenced inside it.
    pub(super) fn captures_of(&self, cx: &FnCx, visit: &dyn Fn(&mut dyn FnMut(&Expr))) -> Vec<NodeId> {
        self.captures_of_stmts(cx, visit, &|_| {})
    }

    /// [`Lowerer::captures_of`], where the region also has the top-level
    /// statements `stmts` visits (a body block or the rest of a block):
    /// assignment targets count as references, since an assigned captured
    /// `var` (TT-2B) is a cell reached through its handle.
    pub(super) fn captures_of_stmts(&self, cx: &FnCx, visit: &dyn Fn(&mut dyn FnMut(&Expr)), stmts: &dyn Fn(&mut dyn FnMut(&Stmt))) -> Vec<NodeId> {
        let r = self.r;
        let mut refs: Vec<NodeId> = Vec::new();
        let measure_target = cx.measure.as_ref().map(|m| (m.target, m.key));
        // Assignment targets of a statement (and everything in a local
        // `fn` body, whose statements no expression contains).
        let place = |s: &Stmt, refs: &mut Vec<NodeId>| match s {
            Stmt::Assign { target, .. } => {
                if let Some(Res::Local(RLocal(b))) = r.res.get(&target.id) {
                    refs.push(*b);
                }
            }
            Stmt::Fn(fd) => crate::infer::for_each_stmt(&fd.body, &mut |s2| {
                if let Stmt::Assign { target, .. } = s2 {
                    if let Some(Res::Local(RLocal(b))) = r.res.get(&target.id) {
                        refs.push(*b);
                    }
                }
            }),
            _ => {}
        };
        stmts(&mut |s: &Stmt| place(s, &mut refs));
        visit(&mut |e: &Expr| {
            crate::totality::for_each_child(e, &mut |c| {
                if let crate::totality::Child::Block(blk) = c {
                    for s in &blk.stmts {
                        place(s, &mut refs);
                    }
                }
            });
            let b = match &e.kind {
                ExprKind::Var(_) => match r.res.get(&e.id) {
                    Some(Res::Local(RLocal(b))) => Some(*b),
                    Some(Res::Value(ValueRef::Def(d))) => {
                        if let Some((RecTarget::Def(t), key)) = measure_target {
                            if t == *d {
                                refs.push(key);
                            }
                        }
                        None
                    }
                    _ => None,
                },
                ExprKind::Resume(_) => {
                    let k = r.resume_of.get(&e.id).copied();
                    if let Some(st) = k.and_then(|k| self.resume_state.get(&k)) {
                        refs.push(*st);
                    }
                    k
                }
                _ => None,
            };
            if let Some(b) = b {
                if let Some((RecTarget::Local(t), key)) = measure_target {
                    if t == b {
                        refs.push(key);
                    }
                }
                refs.push(b);
            }
        });
        let mut out: Vec<NodeId> = Vec::new();
        let mut stack = refs;
        stack.reverse();
        while let Some(b) = stack.pop() {
            match cx.env.get(&b) {
                Some(Bind::Local(..)) => {
                    if !out.contains(&b) {
                        out.push(b);
                    }
                }
                Some(Bind::LocalFn { captures, .. } | Bind::PolyLocalFn { captures, .. }) => {
                    for c in captures.iter().rev() {
                        if !out.contains(c) {
                            stack.push(*c);
                        }
                    }
                }
                Some(Bind::Cell { key, .. }) => {
                    if !out.contains(key) {
                        stack.push(*key);
                    }
                }
                None => {}
            }
        }
        out
    }

    /// Lift a region into a new function. `params` may name the surface
    /// binders they bind. Returns the function and the capture atoms.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lift(
        &mut self,
        cx: &FnCx,
        kind: FnKind,
        suffix: &str,
        captures: &[NodeId],
        params: Vec<(Option<NodeId>, IrType)>,
        ret: IrType,
        span: Span,
        body: impl FnOnce(&mut Self, &mut FnCx, &[LocalId], FnId) -> IrExpr,
    ) -> (FnId, Vec<Atom>) {
        let fid = self.alloc_fn();
        let name = self.child_name(&cx.name, suffix);
        let mut child = FnCx { name: name.clone(), def: cx.def, source: cx.source, next: 0, env: HashMap::new(), mono: cx.mono.clone(), measure: cx.measure.clone(), fn_keys: Vec::new(), vars: HashSet::new(), loops: Vec::new(), ret_loop: None, escape: None, cell_keys: Vec::new() };
        for k in &cx.fn_keys {
            if let Some(v @ (Bind::LocalFn { .. } | Bind::PolyLocalFn { .. })) = cx.env.get(k) {
                if child.env.insert(*k, v.clone()).is_none() {
                    child.fn_keys.push(*k);
                }
            }
        }
        for k in &cx.cell_keys {
            if let Some(v @ Bind::Cell { .. }) = cx.env.get(k) {
                if child.env.insert(*k, v.clone()).is_none() {
                    child.cell_keys.push(*k);
                }
            }
        }
        let mut caps = Vec::new();
        let mut cap_atoms = Vec::new();
        // v1.1: the captures' and parameters' `F16` / `BF16` scalars.
        let mut fh = super::ad_pass::FnHalf::default();
        for id in captures {
            if let Some(Bind::Local(l, t)) = cx.env.get(id) {
                let nl = child.fresh();
                child.env.insert(*id, Bind::Local(nl, t.clone()));
                caps.push((nl, t.clone()));
                cap_atoms.push(Atom::Local(*l));
                fh.caps.push(self.binder_half(cx, *id));
            }
        }
        let mut ps = Vec::new();
        let mut plocals = Vec::new();
        for (id, t) in params {
            let nl = child.fresh();
            if let Some(id) = id {
                child.env.insert(id, Bind::Local(nl, t.clone()));
                fh.params.push(self.binder_half(cx, id));
            } else {
                fh.params.push(super::ad_pass::Half::No);
            }
            ps.push((nl, t));
            plocals.push(nl);
        }
        if !fh.is_empty() {
            self.halves.insert(fid, fh);
        }
        let b = body(self, &mut child, &plocals, fid);
        let origin = Some(self.r.def(cx.def).qualified.clone());
        self.set_fn(fid, name, origin, kind, caps, ps, ret, b, &child, span);
        (fid, cap_atoms)
    }

    // -----------------------------------------------------------------------
    // Expressions

    pub(super) fn tail(&mut self, cx: &mut FnCx, e: &'r Expr) -> IrExpr {
        match &e.kind {
            ExprKind::If(c, then, els) => {
                let mut b = Vec::new();
                let a = self.atom(cx, c, &mut b);
                let yes = self.block_tail(cx, then, 0);
                let no = match els {
                    Some(x) => self.tail(cx, x),
                    None => IrExpr::Atom(Atom::Unit),
                };
                wrap(b, bool_switch(a, yes, no))
            }
            ExprKind::Match(s, arms) => {
                let mut b = Vec::new();
                // `match (e1, .., ek)`: evaluate the components left to
                // right and match on them directly, never building the
                // tuple (unless an arm binds all of it).
                if let ExprKind::Tuple(items) = &s.kind {
                    let sty = self.ety_surface(cx, s);
                    let k = items.len();
                    let split: Option<Vec<_>> = arms.iter().map(|arm| super::matching::split_tuple_pat(&arm.pat, k)).collect();
                    if let (Ty::Tuple(ts), Some(split)) = (&sty, split) {
                        if k > 0 && k == ts.len() {
                            let atoms: Vec<Atom> = items.iter().map(|x| self.atom(cx, x, &mut b)).collect();
                            let comps: Vec<(LocalId, Ty)> = atoms.into_iter().zip(ts).map(|(a, t)| (self.as_local(cx, a, self.ir(t), &mut b), t.clone())).collect();
                            let rows: Vec<(&'r Pat, Option<&'r Expr>, ArmBody<'r>)> = arms.iter().map(|arm| (&arm.pat, arm.guard.as_ref(), ArmBody::Expr(&arm.body))).collect();
                            let m = self.compile_match_tuple(cx, comps, sty.clone(), split, rows);
                            return wrap(b, m);
                        }
                    }
                }
                let a = self.atom(cx, s, &mut b);
                let sty = self.ety_surface(cx, s);
                let l = self.as_local(cx, a, self.ir(&sty), &mut b);
                let rows: Vec<(&'r Pat, Option<&'r Expr>, ArmBody<'r>)> = arms.iter().map(|arm| (&arm.pat, arm.guard.as_ref(), ArmBody::Expr(&arm.body))).collect();
                let m = self.compile_match(cx, l, sty, rows);
                wrap(b, m)
            }
            ExprKind::Block(blk) => self.block_tail(cx, blk, 0),
            ExprKind::Binary(op @ (BinOp::And | BinOp::Or), l, rhs) => {
                let mut b = Vec::new();
                let a = self.atom(cx, l, &mut b);
                let other = self.tail(cx, rhs);
                let sw = if *op == BinOp::And { bool_switch(a, other, IrExpr::Atom(Atom::Bool(false))) } else { bool_switch(a, IrExpr::Atom(Atom::Bool(true)), other) };
                wrap(b, sw)
            }
            ExprKind::Hole(name) => IrExpr::Hole { name: name.clone(), ty: self.ety(cx, e), source: cx.source, span: e.span },
            ExprKind::Ascribe(x, _) => self.tail(cx, x),
            _ => {
                let mut b = Vec::new();
                let a = self.atom(cx, e, &mut b);
                wrap(b, IrExpr::Atom(a))
            }
        }
    }

    pub(super) fn block_tail(&mut self, cx: &mut FnCx, blk: &'r Block, start: usize) -> IrExpr {
        let mut b: Binds = Vec::new();
        for i in start..blk.stmts.len() {
            match &blk.stmts[i] {
                Stmt::Let { pat, value, .. } => {
                    let a = self.atom(cx, value, &mut b);
                    let sty = self.ety_surface(cx, value);
                    match &pat.kind {
                        PatKind::Var(_) => {
                            let ty = self.ir(&sty);
                            let l = self.as_local(cx, a, ty.clone(), &mut b);
                            cx.env.insert(pat.id, Bind::Local(l, ty));
                        }
                        PatKind::Wild => {}
                        _ => {
                            let ty = self.ir(&sty);
                            let l = self.as_local(cx, a, ty, &mut b);
                            let rest = self.compile_match(cx, l, sty, vec![(pat, None, ArmBody::Rest(blk, i + 1))]);
                            return wrap(b, rest);
                        }
                    }
                }
                Stmt::Var { id, value, .. } if self.r.captured_vars.contains(id) => {
                    let res = self.var_scope(cx, blk, i, *id, value, &mut b);
                    return wrap(b, IrExpr::Atom(res));
                }
                Stmt::Var { id, value, .. } => self.var_stmt(cx, *id, value, &mut b),
                Stmt::Assign { target, op, value, span } => self.assign_stmt(cx, target, *op, value, *span, &mut b),
                Stmt::With { expr, pat, .. } => {
                    let r = self.r;
                    let mut wc = self.t.with_crossings.get(&expr.id).or(r.with_crossings.get(&expr.id)).cloned().unwrap_or_default();
                    // TT-2B: a `var` assigned in the continuation is
                    // captured, a cell the continuation reaches through its
                    // handle; only handler state is threaded through here.
                    wc.vars.retain(|v| !matches!(cx.env.get(v), Some(Bind::Cell { .. })) && !r.captured_vars.contains(v));
                    if !wc.vars.is_empty() || wc.breaks || wc.continues || wc.returns {
                        let res = self.with_crossing(cx, blk, i, expr, pat.as_ref(), &wc, &mut b);
                        return wrap(b, IrExpr::Atom(res));
                    }
                    let (callee, args): (&'r Expr, Vec<&'r Expr>) = match &expr.kind {
                        ExprKind::Call(f, a) => (f, a.iter().collect()),
                        _ => (expr, vec![]),
                    };
                    let (lam_ty, ret_ty) = match self.t.with_info.get(&expr.id) {
                        Some((l, rt)) => (self.cty(cx, l), self.cty(cx, rt)),
                        None => (IrType::Erased, IrType::Erased),
                    };
                    let lam_ret = match &lam_ty {
                        IrType::Fn(_, rt) => (**rt).clone(),
                        _ => IrType::Erased,
                    };
                    let caps = self.captures_of_stmts(
                        cx,
                        &|f| {
                            for s in &blk.stmts[i + 1..] {
                                visit_stmt(s, f);
                            }
                            if let Some(t) = &blk.tail {
                                crate::totality::visit_expr(t, f);
                            }
                        },
                        &|g| blk.stmts[i + 1..].iter().for_each(|s| g(s)),
                    );
                    // Evaluate the explicit arguments before building the closure.
                    let mut arg_atoms = Vec::new();
                    let mut arg_tys = Vec::new();
                    for a in &args {
                        arg_atoms.push(self.atom(cx, a, &mut b));
                        arg_tys.push(self.ety(cx, a));
                    }
                    let (lam_params, pat_ty) = match self.t.with_info.get(&expr.id).map(|(l, _)| self.conc(cx, l)) {
                        Some(Ty::Fn(ps, ..)) if pat.is_some() => {
                            let pt = ps.first().cloned().unwrap_or(Ty::Error);
                            (vec![(None, self.ir(&pt))], pt)
                        }
                        _ => (vec![], Ty::Error),
                    };
                    let (fid, cap_atoms) = self.lift(cx, FnKind::Lambda, "with", &caps, lam_params, lam_ret, expr.span, |s, c, ps, _| match pat {
                        Some(p) => s.compile_match(c, ps[0], pat_ty, vec![(p, None, ArmBody::Rest(blk, i + 1))]),
                        None => s.block_tail(c, blk, i + 1),
                    });
                    let clo = self.bind_rhs(cx, IrRhs::MakeClosure { func: fid, captures: cap_atoms }, lam_ty.clone(), &mut b);
                    arg_atoms.push(clo);
                    arg_tys.push(lam_ty);
                    let res = self.call_resolved(cx, callee, arg_atoms, arg_tys, ret_ty, expr.span, &mut b);
                    self.evidence_last(cx, expr.id, &res, &mut b);
                    return wrap(b, IrExpr::Atom(res));
                }
                Stmt::Fn(f) => self.local_fn(cx, f),
                Stmt::Expr(x) => {
                    self.atom(cx, x, &mut b);
                }
            }
        }
        match &blk.tail {
            Some(t) => {
                let tail = self.tail(cx, t);
                wrap(b, tail)
            }
            None => wrap(b, IrExpr::Atom(Atom::Unit)),
        }
    }

    fn local_fn(&mut self, cx: &mut FnCx, f: &'r FnDecl) {
        let caps = self.captures_of_stmts(
            cx,
            &|v| {
                for c in &f.contracts {
                    crate::totality::visit_expr(&c.expr, v);
                }
                crate::totality::visit_block(&f.body, v);
            },
            &|g| f.body.stmts.iter().for_each(|s| g(s)),
        );
        if self.t.local_schemes.contains_key(&f.id) {
            // Generalized: each use picks (and lifts) its own instance.
            self.poly_decls.insert(f.id, f);
            self.poly_tokens += 1;
            cx.env.insert(f.id, Bind::PolyLocalFn { captures: caps, token: self.poly_tokens });
            cx.fn_keys.push(f.id);
            return;
        }
        let fid = self.lift_local_fn(cx, f, &caps);
        cx.env.insert(f.id, Bind::LocalFn { func: fid, captures: caps });
        cx.fn_keys.push(f.id);
    }

    /// Lift local `fn` `f` at the types `cx.mono` gives it.
    fn lift_local_fn(&mut self, cx: &mut FnCx, f: &'r FnDecl, caps: &[NodeId]) -> FnId {
        let (ptys, ret) = match self.t.binder_types.get(&f.id).map(|t| self.conc(cx, t)) {
            Some(Ty::Fn(ps, r, _)) => (ps.iter().map(|x| self.ir(x)).collect::<Vec<_>>(), self.ir(&r)),
            _ => (f.params.iter().map(|_| IrType::Erased).collect(), IrType::Erased),
        };
        let params: Vec<(Option<NodeId>, IrType)> = f.params.iter().zip(&ptys).map(|(p, t)| (Some(p.id), t.clone())).collect();
        let caps2 = caps.to_vec();
        let fid_slot = FnId(self.prog.functions.len() as u32);
        // The binding is visible inside its own body (recursion) and after it.
        let outer = cx.env.insert(f.id, Bind::LocalFn { func: fid_slot, captures: caps.to_vec() });
        cx.fn_keys.push(f.id);
        let (fid, _) = self.lift(cx, FnKind::Local, &f.name, caps, params, ret.clone(), f.span, move |s, c, plocals, fid| {
            c.env.insert(f.id, Bind::LocalFn { func: fid, captures: caps2.clone() });
            c.fn_keys.push(f.id);
            c.measure = None;
            let ps: Vec<(LocalId, IrType)> = plocals.iter().copied().zip(ptys.iter().cloned()).collect();
            s.fn_body(c, f, plocals, &ps, &ret, RecTarget::Local(f.id), None, &caps2)
        });
        debug_assert_eq!(fid, fid_slot);
        self.prog.functions[fid.index()].fbip = fbip_of(&f.attrs);
        self.prog.functions[fid.index()].tco = crate::core_ir::tco_of(&f.attrs);
        match outer {
            Some(b) => cx.env.insert(f.id, b),
            None => cx.env.remove(&f.id),
        };
        fid
    }

    /// The instance of generalized local `fn` `b` used by expression `use_id`.
    fn poly_instance(&mut self, cx: &mut FnCx, b: NodeId, token: u32, captures: &[NodeId], use_id: NodeId) -> FnId {
        let f = self.poly_decls[&b];
        let gens = self.t.local_schemes.get(&b).cloned().unwrap_or_default();
        let args: Vec<Ty> = match self.t.local_insts.get(&use_id) {
            Some(a) => a.iter().map(|t| self.conc(cx, t)).collect(),
            None => gens.iter().map(|v| self.conc(cx, &Ty::Var(*v))).collect(),
        };
        let key = (token, format!("{:?}", args));
        if let Some(fid) = self.poly_insts.get(&key) {
            return *fid;
        }
        let saved: Vec<(u32, Option<Ty>)> = gens.iter().zip(&args).map(|(v, a)| (*v, cx.mono.insert((false, *v), a.clone()))).collect();
        let fid = self.lift_local_fn(cx, f, captures);
        for (v, old) in saved {
            match old {
                Some(t) => cx.mono.insert((false, v), t),
                None => cx.mono.remove(&(false, v)),
            };
        }
        self.poly_insts.insert(key, fid);
        fid
    }

    pub(super) fn atom(&mut self, cx: &mut FnCx, e: &'r Expr, b: &mut Binds) -> Atom {
        let r = self.r;
        match &e.kind {
            ExprKind::Int(n) => self.literal(cx, e, Atom::Int(*n), b),
            ExprKind::BigInt(_) => unreachable!("an out-of-range integer literal reached lowering; the checker rejects it"),
            ExprKind::Float(x) => self.literal(cx, e, Atom::Float(*x), b),
            ExprKind::Str(s) => Atom::Str(s.clone()),
            ExprKind::Bool(v) => Atom::Bool(*v),
            ExprKind::Unit => Atom::Unit,
            ExprKind::Var(_) | ExprKind::Ctor(_) => self.var_ref(cx, e, b),
            ExprKind::If(..) | ExprKind::Match(..) | ExprKind::Block(_) | ExprKind::Binary(BinOp::And | BinOp::Or, ..) | ExprKind::Hole(_) => {
                let ty = self.ety(cx, e);
                let t = self.tail(cx, e);
                self.bind_expr(cx, t, ty, b)
            }
            ExprKind::Ascribe(x, _) => self.atom(cx, x, b),
            ExprKind::Call(..) | ExprKind::Binary(BinOp::Pipe, ..) => {
                if let Some(a) = self.special_call(cx, e, b) {
                    self.evidence_last(cx, e.id, &a, b);
                    return a;
                }
                let (callee, args) = e.call_parts().unwrap();
                let mut atoms = Vec::new();
                let mut tys = Vec::new();
                let callee_is_name = matches!(callee.kind, ExprKind::Var(_) | ExprKind::Ctor(_));
                let pre_callee = if callee_is_name { None } else { Some(self.atom(cx, callee, b)) };
                for a in &args {
                    atoms.push(self.atom(cx, a, b));
                    tys.push(self.ety(cx, a));
                }
                if pre_callee.is_none() {
                    self.verify_proved_call(cx, e, &args, &atoms, &tys, b);
                }
                let ret = self.ety(cx, e);
                let res = match pre_callee {
                    Some(c) => self.bind_rhs(cx, IrRhs::CallIndirect { callee: c, args: atoms }, ret, b),
                    None => self.call_resolved(cx, callee, atoms, tys, ret, e.span, b),
                };
                self.evidence_last(cx, e.id, &res, b);
                res
            }
            ExprKind::Binary(BinOp::Mod, l, rhs) => {
                let x = self.atom(cx, l, b);
                let y = self.atom(cx, rhs, b);
                let lt = self.ety(cx, l);
                if self.proved_domain(e.id) == Some(DomainKind::Divisor) && lt == IrType::Int {
                    let ne = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Ne), args: vec![y.clone(), Atom::Int(0)], arg_types: vec![IrType::Int, IrType::Int] }, IrType::Bool, b);
                    self.proved_domain_check(cx, ne, format!("{} != 0", crate::fmt::expr_to_string(rhs)), e.span, b);
                }
                let ret = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::FloorMod, args: vec![x, y], arg_types: vec![lt.clone(), lt] }, ret, b)
            }
            ExprKind::Binary(op, l, rhs) => {
                let x = self.atom(cx, l, b);
                let y = self.atom(cx, rhs, b);
                let lt = self.ety(cx, l);
                let ret = self.ety(cx, e);
                match self.t.insts.get(&e.id).cloned() {
                    Some(inst) => match inst.target {
                        Target::Compare(_) => {
                            if let Some(a) = self.core_compare(cx, *op, &x, &y, l, e.span, b) {
                                return a;
                            }
                            let cmp = match op {
                                BinOp::Eq => CmpOp::Eq,
                                BinOp::Ne => CmpOp::Ne,
                                BinOp::Lt => CmpOp::Lt,
                                BinOp::Le => CmpOp::Le,
                                BinOp::Gt => CmpOp::Gt,
                                _ => CmpOp::Ge,
                            };
                            self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(cmp), args: vec![x, y], arg_types: vec![lt.clone(), lt] }, IrType::Bool, b)
                        }
                        Target::Value(ValueRef::Method(tr, i)) => {
                            let rhs = self.method_call(cx, tr, i, &inst.ty, vec![x, y], vec![lt.clone(), lt]);
                            self.bind_rhs(cx, rhs, ret, b)
                        }
                        _ => Atom::Unit,
                    },
                    None => Atom::Unit,
                }
            }
            ExprKind::Unary(UnOp::Neg, x) => {
                // Fold `-literal` at the literal's own type.
                if !self.t.insts.contains_key(&x.id) {
                    match &x.kind {
                        ExprKind::Int(n) => return Atom::Int(n.wrapping_neg()),
                        ExprKind::Float(f) => return Atom::Float(-f),
                        _ => {}
                    }
                }
                // Fable Low: `-128` at a built-in sized integer is the
                // literal `from_int(-128)`, not `neg(from_int(128))` (whose
                // `128` overflows `I8`). User types keep their `Neg` impl.
                if let (ExprKind::Int(n), Some(Inst { target: Target::Value(ValueRef::Method(tr, i)), ty: lty })) = (&x.kind, self.t.insts.get(&x.id).cloned()) {
                    let st = self.method_self_ty(cx, tr, i, &lty);
                    if matches!(self.t.instance_for(self.r, tr, &st), Some(Instance::Builtin)) {
                        return self.literal(cx, x, Atom::Int(n.wrapping_neg()), b);
                    }
                }
                let a = self.atom(cx, x, b);
                let ty = self.ety(cx, x);
                match self.t.insts.get(&e.id).cloned() {
                    Some(Inst { target: Target::Value(ValueRef::Method(tr, i)), ty: ity }) => {
                        let rhs = self.method_call(cx, tr, i, &ity, vec![a], vec![ty.clone()]);
                        self.bind_rhs(cx, rhs, ty, b)
                    }
                    _ => a,
                }
            }
            ExprKind::Unary(UnOp::Not, x) => {
                let a = self.atom(cx, x, b);
                self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Eq), args: vec![a, Atom::Bool(false)], arg_types: vec![IrType::Bool, IrType::Bool] }, IrType::Bool, b)
            }
            ExprKind::Field(base, name, _) => {
                let a = self.atom(cx, base, b);
                let bt = self.ety_surface(cx, base);
                let field = match &bt {
                    Ty::Tuple(_) => Field::Index(name.parse().unwrap_or(0)),
                    Ty::Con(TyCon::Adt(_), _) => match self.field_step(&bt, name).0 {
                        PlaceStep::CtorField { index, .. } => Field::Ctor(index),
                        _ => Field::Label(name.clone()),
                    },
                    _ => Field::Label(name.clone()),
                };
                let ty = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::FieldGet { base: a, field }, ty, b)
            }
            ExprKind::Index(base, idx) => {
                let bt = self.ety_surface(cx, base);
                if matches!(bt, Ty::Con(TyCon::Tensor, _)) {
                    let x = self.atom(cx, base, b);
                    let i = self.atom(cx, idx, b);
                    let ty = self.ety(cx, e);
                    return self.tensor_index(cx, &bt, x, i, ty, b);
                }
                if !matches!(bt, Ty::Con(TyCon::Array, _) | Ty::Error) {
                    return self.index_read(cx, e, base, idx, b);
                }
                let x = self.atom(cx, base, b);
                let i = self.atom(cx, idx, b);
                let at = self.ety(cx, base);
                if self.proved_domain(e.id) == Some(DomainKind::ArrayIndex) && matches!(at, IrType::Array(_)) {
                    self.verify_array_index(cx, &x, &i, at.clone(), base, idx, e.span, b);
                }
                let ty = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayGet, args: vec![x, i], arg_types: vec![at, IrType::Int] }, ty, b)
            }
            ExprKind::Lambda(params, body) => {
                let caps = self.captures_of_stmts(cx, &|v| crate::totality::visit_block(body, v), &|f| body.stmts.iter().for_each(|s| f(s)));
                let fty = self.ety(cx, e);
                let (ptys, ret) = match &fty {
                    IrType::Fn(ps, rt) => (ps.clone(), (**rt).clone()),
                    _ => (params.iter().map(|_| IrType::Erased).collect(), IrType::Erased),
                };
                let ps: Vec<(Option<NodeId>, IrType)> = params.iter().zip(ptys).map(|(p, t)| (Some(p.id), t)).collect();
                let ret2 = ret.clone();
                let (fid, cap_atoms) = self.lift(cx, FnKind::Lambda, "lambda", &caps, ps, ret, e.span, |s, c, _, _| s.with_param_pats(c, params, Box::new(move |s2: &mut Lowerer<'r>, c2: &mut FnCx| s2.fn_block(c2, body, ret2))));
                self.bind_rhs(cx, IrRhs::MakeClosure { func: fid, captures: cap_atoms }, fty, b)
            }
            ExprKind::Handle(body, h) => self.handle(cx, e, body, h, b),
            ExprKind::Record(fields) => {
                let mut fs: Vec<(String, Atom)> = fields.iter().map(|f| (f.name.clone(), self.atom(cx, &f.value, b))).collect();
                fs.sort_by(|a, b| a.0.cmp(&b.0));
                let ty = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::Record(fs), ty, b)
            }
            ExprKind::RecordUpdate(base, fields) => {
                let a = self.atom(cx, base, b);
                let mut fs: Vec<(String, Atom)> = fields.iter().map(|f| (f.name.clone(), self.atom(cx, &f.value, b))).collect();
                fs.sort_by(|a, b| a.0.cmp(&b.0));
                let ty = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::RecordUpdate { base: a, fields: fs }, ty, b)
            }
            ExprKind::Array(items) => {
                let xs = items.iter().map(|x| self.atom(cx, x, b)).collect();
                let ty = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::ArrayLit(xs), ty, b)
            }
            ExprKind::Tuple(items) => {
                let xs = items.iter().map(|x| self.atom(cx, x, b)).collect();
                let ty = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::Tuple(xs), ty, b)
            }
            ExprKind::Assert(x) => {
                let msg = format!("assertion failed: {}", crate::fmt::expr_to_string(x));
                // Neon H4: under `verify-proved`, an `assert` the prover
                // discharged is a `proved` check.
                let proved = self.proved_domain(e.id) == Some(DomainKind::Assert);
                // Law Zero: `==` on `Dict` sees insertion order. When two
                // Dicts differ only in that order, say so.
                if let ExprKind::Binary(BinOp::Eq, l, rhs) = &x.kind {
                    let lt = self.ety_surface(cx, l);
                    if self.std_head(&lt) == Some("Dict") {
                        let la = self.atom(cx, l, b);
                        let ra = self.atom(cx, rhs, b);
                        let fty = Ty::Fn(vec![lt.clone(), lt], Box::new(Ty::bool()), Box::new(Ty::RowEmpty));
                        let order_ok = self.std_call(cx, "dict_assert_order_ok", fty.clone(), vec![la.clone(), ra.clone()], b);
                        let note = format!("{}\nnote: both Dicts have the same entries in a different order; use `dict::same_bindings(a, b)` or `SortedDict`", msg);
                        self.check_with(cx, ContractKind::Assert, order_ok, note, e.span, false, proved, b);
                        let eq = self.std_call(cx, "dict_assert_eq", fty, vec![la, ra], b);
                        self.check_with(cx, ContractKind::Assert, eq, msg, e.span, false, proved, b);
                        return Atom::Unit;
                    }
                }
                let a = self.atom(cx, x, b);
                self.check_with(cx, ContractKind::Assert, a, msg, e.span, false, proved, b);
                Atom::Unit
            }
            ExprKind::Interp(parts) => self.interp(cx, parts, b),
            ExprKind::For { pat, iter, body } => self.for_loop(cx, e, pat, iter, body, b),
            ExprKind::While { cond, body } => self.while_loop(cx, cond, body, b),
            ExprKind::Break | ExprKind::Continue => {
                self.emit_loop_exit(cx, matches!(e.kind, ExprKind::Break), b);
                Atom::Unit
            }
            ExprKind::Return(x) => {
                let v = match x {
                    Some(x) => self.atom(cx, x, b),
                    None => Atom::Unit,
                };
                self.emit_return(cx, v, b);
                Atom::Unit
            }
            ExprKind::Try(x) => self.try_expr(cx, e, x, b),
            ExprKind::NamedArg { value, .. } => self.atom(cx, value, b),
            ExprKind::Comprehension { .. } => Atom::Unit,
            ExprKind::Placeholder => Atom::Unit,
            ExprKind::StructLit { base, fields, .. } => self.struct_lit(cx, e, base.as_deref(), fields, b),
            ExprKind::Dict(entries) => self.dict_lit(cx, e, entries, b),
            ExprKind::Resume(args) => {
                let k = match r.resume_of.get(&e.id).and_then(|id| cx.env.get(id)) {
                    Some(Bind::Local(l, _)) => Atom::Local(*l),
                    _ => Atom::Unit,
                };
                let mut xs: Vec<Atom> = args.iter().map(|x| self.atom(cx, x, b)).collect();
                // `resume()` is `resume(())`.
                if xs.is_empty() {
                    xs.push(Atom::Unit);
                }
                // C1: pass the clause's current state on to the continuation.
                if let Some(st) = r.resume_of.get(&e.id).and_then(|k| self.resume_state.get(k)) {
                    match cx.env.get(st) {
                        Some(Bind::Local(l, _)) => xs.push(Atom::Local(*l)),
                        // Threaded through a scoped handler (a `with`
                        // continuation or a captured `var`'s scope).
                        Some(Bind::Cell { .. }) => {
                            let st = *st;
                            let v = self.read_binder(cx, st, b);
                            xs.push(v);
                        }
                        _ => xs.push(Atom::Unit),
                    }
                }
                let ty = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::Resume { k, args: xs }, ty, b)
            }
        }
    }

    // -----------------------------------------------------------------------
    // Names and calls

    fn var_ref(&mut self, cx: &mut FnCx, e: &'r Expr, b: &mut Binds) -> Atom {
        let r = self.r;
        match r.res.get(&e.id).copied() {
            Some(Res::Local(RLocal(id))) if r.clause_op.contains_key(&id) => self.resume_value(cx, e, id, b),
            Some(Res::Local(RLocal(id))) => match cx.env.get(&id).cloned() {
                Some(Bind::Local(..) | Bind::Cell { .. }) => self.read_binder(cx, id, b),
                Some(Bind::LocalFn { func, captures }) => {
                    let caps = self.capture_atoms(cx, &captures);
                    let ty = self.ety(cx, e);
                    self.bind_rhs(cx, IrRhs::MakeClosure { func, captures: caps }, ty, b)
                }
                Some(Bind::PolyLocalFn { captures, token }) => {
                    let func = self.poly_instance(cx, id, token, &captures, e.id);
                    let caps = self.capture_atoms(cx, &captures);
                    let ty = self.ety(cx, e);
                    self.bind_rhs(cx, IrRhs::MakeClosure { func, captures: caps }, ty, b)
                }
                None => Atom::Unit,
            },
            Some(Res::Value(v)) => {
                let ty = self.ety(cx, e);
                let inst = self.t.insts.get(&e.id).map(|i| i.ty.clone()).unwrap_or(Ty::Error);
                match v {
                    ValueRef::Def(d) if r.def(d).kind == DefKind::Let => Atom::Global(self.global(d)),
                    ValueRef::Def(d) => {
                        let args = self.inst_args(cx, d, &inst);
                        let fid = self.instance(d, args);
                        self.bind_rhs(cx, IrRhs::MakeClosure { func: fid, captures: vec![] }, ty, b)
                    }
                    ValueRef::Ctor(c) => {
                        let (tyidx, tag, nfields) = self.ctor_info(c);
                        if nfields == 0 {
                            self.bind_rhs(cx, IrRhs::Construct { ty: tyidx, tag, args: vec![] }, ty, b)
                        } else {
                            let f = self.wrapper_for(cx, v, &inst, &ty);
                            self.bind_rhs(cx, IrRhs::MakeClosure { func: f, captures: vec![] }, ty, b)
                        }
                    }
                    _ => {
                        let f = self.wrapper_for(cx, v, &inst, &ty);
                        self.bind_rhs(cx, IrRhs::MakeClosure { func: f, captures: vec![] }, ty, b)
                    }
                }
            }
            None => Atom::Unit,
        }
    }

    pub(super) fn capture_atoms(&self, cx: &FnCx, ids: &[NodeId]) -> Vec<Atom> {
        ids.iter()
            .map(|id| match cx.env.get(id) {
                Some(Bind::Local(l, _)) => Atom::Local(*l),
                _ => Atom::Unit,
            })
            .collect()
    }

    pub(super) fn ctor_info(&self, c: CtorId) -> (TypeIdx, u32, usize) {
        let ci = self.r.ctor(c);
        (self.type_map[&ci.type_id], ci.tag as u32, ci.fields.len())
    }

    /// Call a named callee with evaluated arguments.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn call_resolved(&mut self, cx: &mut FnCx, callee: &'r Expr, args: Vec<Atom>, arg_tys: Vec<IrType>, ret: IrType, span: Span, b: &mut Binds) -> Atom {
        let r = self.r;
        match r.res.get(&callee.id).copied() {
            Some(Res::Local(RLocal(id))) => match cx.env.get(&id).cloned() {
                Some(Bind::LocalFn { func, captures }) => {
                    let mut all = self.capture_atoms(cx, &captures);
                    all.extend(args.iter().cloned());
                    self.decreases_check(cx, RecTarget::Local(id), &args, b);
                    self.bind_rhs(cx, IrRhs::CallDirect { func, args: all }, ret, b)
                }
                Some(Bind::PolyLocalFn { captures, token }) => {
                    let func = self.poly_instance(cx, id, token, &captures, callee.id);
                    let mut all = self.capture_atoms(cx, &captures);
                    all.extend(args.iter().cloned());
                    self.bind_rhs(cx, IrRhs::CallDirect { func, args: all }, ret, b)
                }
                Some(Bind::Local(..) | Bind::Cell { .. }) => {
                    let f = self.read_binder(cx, id, b);
                    self.bind_rhs(cx, IrRhs::CallIndirect { callee: f, args }, ret, b)
                }
                None => Atom::Unit,
            },
            Some(Res::Value(v)) => self.call_value(cx, callee, v, args, arg_tys, ret, span, b),
            None => Atom::Unit,
        }
    }

    /// Call value `v` named by `callee` (whose instantiation the checker
    /// recorded) with evaluated arguments.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn call_value(&mut self, cx: &mut FnCx, callee: &'r Expr, v: ValueRef, args: Vec<Atom>, arg_tys: Vec<IrType>, ret: IrType, span: Span, b: &mut Binds) -> Atom {
        let r = self.r;
        let inst = self.t.insts.get(&callee.id).map(|i| i.ty.clone()).unwrap_or(Ty::Error);
        // A head-type `std` call (`map` on a `List`) runs the
        // variant the checker selected (`list::map`).
        let v = match self.t.insts.get(&callee.id).map(|i| i.target) {
            Some(Target::Value(t)) => t,
            _ => v,
        };
        match v {
            ValueRef::Def(d) if r.def(d).kind == DefKind::Let => {
                let g = self.global(d);
                self.bind_rhs(cx, IrRhs::CallIndirect { callee: Atom::Global(g), args }, ret, b)
            }
            ValueRef::Def(d) => {
                let targs = self.inst_args(cx, d, &inst);
                let fid = self.instance(d, targs);
                self.decreases_check(cx, RecTarget::Def(d), &args, b);
                self.bind_rhs(cx, IrRhs::CallDirect { func: fid, args }, ret, b)
            }
            ValueRef::Ctor(c) => {
                let (ty, tag, _) = self.ctor_info(c);
                self.bind_rhs(cx, IrRhs::Construct { ty, tag, args }, ret, b)
            }
            ValueRef::Op(o) => {
                let op = r.op(o);
                let eff = self.effect_map[&op.effect];
                let effect_args = self.op_effect_args(cx, o, &inst);
                self.bind_rhs(cx, IrRhs::Perform { effect: eff, op: op.index as u32, args, effect_args, target: None }, ret, b)
            }
            ValueRef::Builtin(bi) if matches!(r.builtins[bi.index()].name, "open_read_dir" | "open_write_dir") && args.len() == 2 => {
                // `match open(path) { Ok(dir) => k(dir), Err(e) => throw(e) }`:
                // a directory that cannot be opened throws its `IoError`.
                let op = builtin_op(r.builtins[bi.index()].name, r.builtins[bi.index()].module);
                let (Some(rtid), Some(etid)) = (self.std_tid("Result"), self.std_tid("IoError")) else { return Atom::Unit };
                let ridx = self.type_map[&rtid];
                let io_ty = IrType::Adt(self.type_map[&etid], vec![]);
                let res_ty = IrType::Adt(ridx, vec![IrType::Erased, io_ty.clone()]);
                let opened = self.bind_rhs(cx, IrRhs::Builtin { op, args: vec![args[0].clone()], arg_types: vec![IrType::String] }, res_ty.clone(), b);
                let l = self.as_local(cx, opened, res_ty.clone(), b);
                let throw_eff = r.effects.iter().find(|ef| ef.name == "Throw" && r.modules[ef.module].is_std()).map(|ef| ef.id);
                let Some(teff) = throw_eff.and_then(|t| self.effect_map.get(&t).copied()) else { return Atom::Unit };
                let (dv, ev) = (cx.fresh(), cx.fresh());
                let mut okb = Vec::new();
                let called = self.bind_rhs(cx, IrRhs::CallIndirect { callee: args[1].clone(), args: vec![Atom::Local(dv)] }, ret.clone(), &mut okb);
                let mut errb = Vec::new();
                let thrown = self.bind_rhs(cx, IrRhs::Perform { effect: teff, op: 0, args: vec![Atom::Local(ev)], effect_args: vec![io_ty.clone()], target: None }, ret.clone(), &mut errb);
                let sw = IrExpr::Switch {
                    scrut: Atom::Local(l),
                    ty: res_ty,
                    arms: vec![
                        SwitchArm { pat: SwitchPat::Ctor { ty: ridx, tag: 0 }, bindings: vec![(dv, IrType::Erased)], body: wrap(okb, IrExpr::Atom(called)) },
                        SwitchArm { pat: SwitchPat::Ctor { ty: ridx, tag: 1 }, bindings: vec![(ev, io_ty)], body: wrap(errb, IrExpr::Atom(thrown)) },
                    ],
                    default: None,
                };
                self.bind_expr(cx, sw, ret, b)
            }
            ValueRef::Builtin(bi) if crate::resolve::is_device_op(r.builtins[bi.index()].module, r.builtins[bi.index()].name) => self.device_call(cx, callee, bi, &inst, args, span, b),
            ValueRef::Builtin(bi) if self.is_tensor_builtin(bi) => self.tensor_call(cx, bi, &inst, args, arg_tys, ret, span, b),
            ValueRef::Builtin(bi) => {
                if let Some(f) = self.core_builtin(cx, bi, &inst, span) {
                    return self.bind_rhs(cx, IrRhs::CallDirect { func: f, args }, ret, b);
                }
                let op = builtin_op(r.builtins[bi.index()].name, r.builtins[bi.index()].module);
                self.bind_rhs(cx, IrRhs::Builtin { op, args, arg_types: arg_tys }, ret, b)
            }
            ValueRef::Method(tr, i) => {
                if let Some(a) = self.builtin_index_method(cx, tr, i, &inst, &args, &arg_tys, &ret, span, b) {
                    return a;
                }
                let rhs = self.method_call(cx, tr, i, &inst, args, arg_tys);
                self.bind_rhs(cx, rhs, ret, b)
            }
        }
    }

    /// A numeric literal: itself at its own type, otherwise its recorded
    /// `from_int`/`from_float` conversion (folded for `Float`, an impl call
    /// for a user type such as `Dual`).
    fn literal(&mut self, cx: &mut FnCx, e: &'r Expr, lit: Atom, b: &mut Binds) -> Atom {
        let Some(Inst { target: Target::Value(ValueRef::Method(tr, i)), ty }) = self.t.insts.get(&e.id).cloned() else { return lit };
        let self_ty = self.method_self_ty(cx, tr, i, &ty);
        match (&lit, &self_ty) {
            (Atom::Int(n), Ty::Con(TyCon::Float, _)) => return Atom::Float(*n as f64),
            (_, Ty::Con(TyCon::Int | TyCon::Float, _)) => return lit,
            _ => {}
        }
        let (lit_ty, ret) = (if matches!(lit, Atom::Float(_)) { IrType::Float } else { IrType::Int }, self.ety(cx, e));
        let rhs = self.method_call(cx, tr, i, &ty, vec![lit], vec![lit_ty]);
        self.bind_rhs(cx, rhs, ret, b)
    }

    pub(super) fn new_loop(&mut self) -> u32 {
        self.next_loop += 1;
        self.next_loop
    }

    /// `opt` (an `Option[v]`) unwrapped, trapping with `message` on `None`.
    pub(super) fn unwrap_or_trap(&mut self, cx: &mut FnCx, opt: Atom, vty: IrType, message: String, span: Span, b: &mut Binds) -> Atom {
        let Some(otid) = self.std_tid("Option") else { return opt };
        let oidx = self.type_map[&otid];
        let l = self.as_local(cx, opt, IrType::Adt(oidx, vec![vty.clone()]), b);
        let x = cx.fresh();
        let sw = IrExpr::Switch {
            scrut: Atom::Local(l),
            ty: IrType::Adt(oidx, vec![vty.clone()]),
            arms: vec![SwitchArm { pat: SwitchPat::Ctor { ty: oidx, tag: 1 }, bindings: vec![(x, vty.clone())], body: IrExpr::Atom(Atom::Local(x)) }],
            default: Some(Box::new(IrExpr::Trap { message, source: cx.source, span })),
        };
        self.bind_expr(cx, sw, vty, b)
    }

    // ---- variables ------------------------------------------------------

    /// Read binder `id` (a `var` is copied, so later assignments don't
    /// change an operand already computed).
    pub(super) fn read_binder(&mut self, cx: &mut FnCx, id: NodeId, b: &mut Binds) -> Atom {
        match cx.env.get(&id).cloned() {
            Some(Bind::Local(l, t)) => {
                if cx.vars.contains(&id) {
                    self.bind_rhs(cx, IrRhs::Atom(Atom::Local(l)), t, b)
                } else {
                    Atom::Local(l)
                }
            }
            Some(Bind::Cell { key, effect, get, ty, .. }) => {
                let h = self.cell_handle(cx, key);
                self.bind_rhs(cx, IrRhs::Perform { effect, op: get, args: vec![], effect_args: vec![], target: Some(h) }, ty, b)
            }
            _ => Atom::Unit,
        }
    }

    /// Overwrite binder `id` with `v`.
    pub(super) fn write_binder(&mut self, cx: &mut FnCx, id: NodeId, v: Atom, b: &mut Binds) {
        match cx.env.get(&id).cloned() {
            // A handler clause's SSA state: rebind it.
            Some(Bind::Local(_, t)) if !cx.vars.contains(&id) => {
                let l = self.as_local(cx, v, t.clone(), b);
                cx.env.insert(id, Bind::Local(l, t));
            }
            Some(Bind::Local(l, _)) => {
                self.bind_rhs(cx, IrRhs::Assign { var: l, value: v }, IrType::Unit, b);
            }
            Some(Bind::Cell { key, effect, set, .. }) => {
                let h = self.cell_handle(cx, key);
                self.bind_rhs(cx, IrRhs::Perform { effect, op: set, args: vec![v], effect_args: vec![], target: Some(h) }, IrType::Unit, b);
            }
            _ => {}
        }
    }

    fn var_stmt(&mut self, cx: &mut FnCx, id: NodeId, value: &'r Expr, b: &mut Binds) {
        let a = self.atom(cx, value, b);
        let ty = self.binder_ty(cx, id);
        // A fresh slot of its own (never an alias of the initializer's local).
        let l = cx.fresh();
        b.push((l, ty.clone(), IrRhs::Atom(a)));
        cx.env.insert(id, Bind::Local(l, ty));
        cx.vars.insert(id);
    }

    /// `x = v`, `x op= v`, `xs[i] = v`, `q[i].pos.x += dx`, `cfg.port = p`:
    /// read the path, compute the new leaf, rebuild each level bottom-up
    /// (value semantics: nothing else sharing a level sees the change) and
    /// store the root.
    fn assign_stmt(&mut self, cx: &mut FnCx, target: &'r Place, op: Option<AssignOp>, value: &'r Expr, span: Span, b: &mut Binds) {
        let r = self.r;
        let Some(Res::Local(RLocal(root))) = r.res.get(&target.id).copied() else { return };
        let root_ty = self.t.binder_types.get(&root).map(|t| self.conc(cx, t)).unwrap_or(Ty::Error);
        // Index operands first, left to right, then the value.
        let mut steps: Vec<(PlaceStep, Ty, Ty)> = Vec::new();
        let mut cur_ty = root_ty.clone();
        for seg in &target.segs {
            let (step, next) = match seg {
                PlaceSeg::Index(ix) => {
                    let k = self.atom(cx, ix, b);
                    match &cur_ty {
                        Ty::Con(TyCon::Array, a) => (PlaceStep::ArrayIndex(k), a.first().cloned().unwrap_or(Ty::Error)),
                        t => {
                            let sorted = self.std_head(t) == Some("SortedDict");
                            let v = match t {
                                Ty::Con(_, a) => a.get(1).cloned().unwrap_or(Ty::Error),
                                _ => Ty::Error,
                            };
                            let (get, insert) = if sorted { ("sorted_dict__get", "sorted_dict__insert") } else { ("dict__get", "dict__insert") };
                            (PlaceStep::DictIndex { key: k, get, insert }, v)
                        }
                    }
                }
                PlaceSeg::Field(name, _) => self.field_step(&cur_ty, name),
            };
            steps.push((step, cur_ty.clone(), next.clone()));
            cur_ty = next;
        }
        let v = self.atom(cx, value, b);
        // Read down the path.
        let mut levels: Vec<Atom> = vec![self.read_binder(cx, root, b)];
        for (i, (step, from, to)) in steps.iter().enumerate() {
            // Neon H4: a proved index / key of segment `i` is re-checked
            // under `verify-proved` before the slot is read or written.
            self.verify_assign_index(cx, target, i, step, &levels[i], from, span, b);
            // The leaf is read only for a compound assignment.
            if i + 1 == steps.len() && op.is_none() {
                break;
            }
            let base = levels[i].clone();
            let x = self.place_get(cx, step, base, from, to, span, b);
            levels.push(x);
        }
        let leaf_ty = cur_ty.clone();
        let mut new = match op {
            None => v,
            Some(op) => {
                let cur = levels.last().cloned().unwrap_or(Atom::Unit);
                self.compound(cx, op, cur, v, &leaf_ty, b)
            }
        };
        // Rebuild bottom-up.
        for (i, (step, from, to)) in steps.iter().enumerate().rev() {
            let base = levels[i].clone();
            new = self.place_set(cx, step, base, new, from, to, b);
        }
        self.write_binder(cx, root, new, b);
    }

    /// `verify-proved` guard for the index of segment `i` of an assignment
    /// target (`xs[i] = v`, `xs[i] += v`, `d[k] += v`, `a[i].x = v`), when
    /// the prover discharged it (`DomainSite::sub == 1 + i`). `base` is the
    /// value being indexed, of type `from`.
    #[allow(clippy::too_many_arguments)]
    fn verify_assign_index(&mut self, cx: &mut FnCx, target: &'r Place, i: usize, step: &PlaceStep, base: &Atom, from: &Ty, span: Span, b: &mut Binds) {
        let Some(PlaceSeg::Index(ix)) = target.segs.get(i) else { return };
        let Some(kind) = self.proved_domain_at(target.id, 1 + i as u32) else { return };
        let mut b_s = target.name.clone();
        for seg in &target.segs[..i] {
            match seg {
                PlaceSeg::Index(x) => b_s.push_str(&format!("[{}]", crate::fmt::expr_to_string(x))),
                PlaceSeg::Field(n, _) => b_s.push_str(&format!(".{n}")),
            }
        }
        let i_s = crate::fmt::expr_to_string(ix);
        match (kind, step) {
            (DomainKind::ArrayIndex, PlaceStep::ArrayIndex(k)) => {
                let at = self.ir(from);
                self.verify_array_index_s(cx, base, k, at, &b_s, &i_s, span, b);
            }
            (DomainKind::KeyIndex, PlaceStep::DictIndex { key, .. }) => self.verify_dict_key_s(cx, from, base, key, &b_s, &i_s, span, b),
            _ => {}
        }
    }

    fn field_step(&self, t: &Ty, name: &str) -> (PlaceStep, Ty) {
        let r = self.r;
        match t {
            Ty::Tuple(ts) => {
                let i: u32 = name.parse().unwrap_or(0);
                (PlaceStep::TupleIndex(i, ts.len()), ts.get(i as usize).cloned().unwrap_or(Ty::Error))
            }
            Ty::Record(row) => {
                let (labels, _) = row.row_parts();
                let ft = labels.into_iter().find(|(l, _)| label_display(l) == name).and_then(|(_, a)| a.into_iter().next()).unwrap_or(Ty::Error);
                (PlaceStep::Label(name.to_string()), ft)
            }
            Ty::Con(TyCon::Adt(tid), args) => {
                let c = r.ty(*tid).ctors.first().copied();
                match c {
                    Some(c) => {
                        let names = r.ctor(c).field_names.clone().unwrap_or_default();
                        let i = names.iter().position(|n| n == name).unwrap_or(0);
                        let fields = self.fields_of(c, args);
                        let (ty, tag, n) = self.ctor_info(c);
                        (PlaceStep::CtorField { ty, tag, index: i as u32, n }, fields.get(i).cloned().unwrap_or(Ty::Error))
                    }
                    None => (PlaceStep::Label(name.to_string()), Ty::Error),
                }
            }
            _ => (PlaceStep::Label(name.to_string()), Ty::Error),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn place_get(&mut self, cx: &mut FnCx, step: &PlaceStep, base: Atom, from: &Ty, to: &Ty, span: Span, b: &mut Binds) -> Atom {
        let (fty, tty) = (self.ir(from), self.ir(to));
        match step {
            PlaceStep::ArrayIndex(i) => self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayGet, args: vec![base, i.clone()], arg_types: vec![fty, IrType::Int] }, tty, b),
            PlaceStep::DictIndex { key, get, .. } => {
                let kt = match from {
                    Ty::Con(_, a) => a[0].clone(),
                    _ => Ty::Error,
                };
                let opt = self.option_ty(to.clone());
                let f = Ty::Fn(vec![from.clone(), kt], Box::new(opt), Box::new(Ty::RowEmpty));
                let o = self.std_call(cx, get, f, vec![base, key.clone()], b);
                self.unwrap_or_trap(cx, o, tty, "KeyError: the key is not in the dict".into(), span, b)
            }
            PlaceStep::Label(l) => self.bind_rhs(cx, IrRhs::FieldGet { base, field: Field::Label(l.clone()) }, tty, b),
            PlaceStep::TupleIndex(i, _) => self.bind_rhs(cx, IrRhs::FieldGet { base, field: Field::Index(*i) }, tty, b),
            PlaceStep::CtorField { index, .. } => self.bind_rhs(cx, IrRhs::FieldGet { base, field: Field::Ctor(*index) }, tty, b),
        }
    }

    fn place_set(&mut self, cx: &mut FnCx, step: &PlaceStep, base: Atom, v: Atom, from: &Ty, to: &Ty, b: &mut Binds) -> Atom {
        let fty = self.ir(from);
        match step {
            PlaceStep::ArrayIndex(i) => self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArraySet, args: vec![base, i.clone(), v], arg_types: vec![fty.clone(), IrType::Int, self.ir(to)] }, fty, b),
            PlaceStep::DictIndex { key, insert, .. } => {
                let kt = match from {
                    Ty::Con(_, a) => a[0].clone(),
                    _ => Ty::Error,
                };
                let f = Ty::Fn(vec![from.clone(), kt, to.clone()], Box::new(from.clone()), Box::new(Ty::RowEmpty));
                self.std_call(cx, insert, f, vec![base, key.clone(), v], b)
            }
            PlaceStep::Label(l) => self.bind_rhs(cx, IrRhs::RecordUpdate { base, fields: vec![(l.clone(), v)] }, fty, b),
            PlaceStep::TupleIndex(i, n) => {
                let mut items = Vec::new();
                for j in 0..*n as u32 {
                    if j == *i {
                        items.push(v.clone());
                    } else {
                        items.push(self.bind_rhs(cx, IrRhs::FieldGet { base: base.clone(), field: Field::Index(j) }, IrType::Erased, b));
                    }
                }
                self.bind_rhs(cx, IrRhs::Tuple(items), fty, b)
            }
            PlaceStep::CtorField { ty, tag, index, n } => {
                let mut items = Vec::new();
                for j in 0..*n as u32 {
                    if j == *index {
                        items.push(v.clone());
                    } else {
                        items.push(self.bind_rhs(cx, IrRhs::FieldGet { base: base.clone(), field: Field::Ctor(j) }, IrType::Erased, b));
                    }
                }
                self.bind_rhs(cx, IrRhs::Construct { ty: *ty, tag: *tag, args: items }, fty, b)
            }
        }
    }

    pub(super) fn option_ty(&self, t: Ty) -> Ty {
        match self.std_tid("Option") {
            Some(o) => Ty::Con(TyCon::Adt(o), vec![t]),
            None => Ty::Error,
        }
    }

    /// `cur op v` through the operator's trait at type `t`.
    fn compound(&mut self, cx: &mut FnCx, op: AssignOp, cur: Atom, v: Atom, t: &Ty, b: &mut Binds) -> Atom {
        let r = self.r;
        let ty = self.ir(t);
        let trn = match op {
            AssignOp::Add => "Add",
            AssignOp::Sub => "Sub",
            AssignOp::Mul => "Mul",
            AssignOp::Div => "Div",
        };
        match r.trait_named(trn) {
            Some(tr) => {
                let fty = Ty::Fn(vec![t.clone(), t.clone()], Box::new(t.clone()), Box::new(Ty::RowEmpty));
                let rhs = self.method_call(cx, tr, 0, &fty, vec![cur, v], vec![ty.clone(), ty.clone()]);
                self.bind_rhs(cx, rhs, ty, b)
            }
            None => v,
        }
    }

    // ---- control --------------------------------------------------------

    /// Leave the function with `v` (`return v`).
    pub(super) fn emit_return(&mut self, cx: &mut FnCx, v: Atom, b: &mut Binds) {
        if let Some(id) = cx.ret_loop {
            self.bind_rhs(cx, IrRhs::Break { id, value: v }, IrType::Unit, b);
        } else if let Some(esc) = cx.escape.clone() {
            self.escape(cx, &esc, 1, v, b);
        }
    }

    /// `break` / `continue` of the innermost loop (`kind` 2 / 3 when it is
    /// outside a `with` continuation).
    pub(super) fn emit_loop_exit(&mut self, cx: &mut FnCx, is_break: bool, b: &mut Binds) {
        match cx.loops.last().copied() {
            Some(id) => {
                let rhs = if is_break { IrRhs::Break { id, value: Atom::Unit } } else { IrRhs::Continue { id } };
                self.bind_rhs(cx, rhs, IrType::Unit, b);
            }
            None => {
                if let Some(esc) = cx.escape.clone() {
                    self.escape(cx, &esc, if is_break { 2 } else { 3 }, Atom::Unit, b);
                }
            }
        }
    }

    /// A function body block, wrapped in the `return` loop when it returns
    /// early.
    pub(super) fn fn_block(&mut self, cx: &mut FnCx, blk: &'r Block, ret: IrType) -> IrExpr {
        if !block_has_return(blk) {
            return self.block_tail(cx, blk, 0);
        }
        let id = self.new_loop();
        let saved = cx.ret_loop.replace(id);
        let saved_loops = std::mem::take(&mut cx.loops);
        let inner = self.block_tail(cx, blk, 0);
        cx.loops = saved_loops;
        cx.ret_loop = saved;
        let mut lb = Vec::new();
        let v = self.bind_expr(cx, inner, ret.clone(), &mut lb);
        self.bind_rhs(cx, IrRhs::Break { id, value: v }, IrType::Unit, &mut lb);
        let body = wrap(lb, IrExpr::Atom(Atom::Unit));
        let l = cx.fresh();
        IrExpr::Let { var: l, ty: ret, rhs: IrRhs::Loop { id, body: Box::new(body) }, body: Box::new(IrExpr::Atom(Atom::Local(l))) }
    }

    fn while_loop(&mut self, cx: &mut FnCx, cond: &'r Expr, body: &'r Block, b: &mut Binds) -> Atom {
        let id = self.new_loop();
        cx.loops.push(id);
        let mut lb = Vec::new();
        let c = self.atom(cx, cond, &mut lb);
        let yes = self.block_tail(cx, body, 0);
        let mut nb = Vec::new();
        self.bind_rhs(cx, IrRhs::Break { id, value: Atom::Unit }, IrType::Unit, &mut nb);
        let no = wrap(nb, IrExpr::Atom(Atom::Unit));
        cx.loops.pop();
        let lbody = wrap(lb, bool_switch(c, yes, no));
        self.bind_rhs(cx, IrRhs::Loop { id, body: Box::new(lbody) }, IrType::Unit, b)
    }

    // ---- literals and reads ---------------------------------------------

    fn struct_lit(&mut self, cx: &mut FnCx, e: &'r Expr, base: Option<&'r Expr>, fields: &'r [FieldInit], b: &mut Binds) -> Atom {
        let r = self.r;
        let ty = self.ety(cx, e);
        let Some(c) = r.struct_ctor.get(&e.id).copied() else { return Atom::Unit };
        let (tyidx, tag, n) = self.ctor_info(c);
        let names = r.ctor(c).field_names.clone().unwrap_or_default();
        let base_atom = base.map(|x| self.atom(cx, x, b));
        let mut given: Vec<(usize, Atom)> = Vec::new();
        for f in fields {
            let a = self.atom(cx, &f.value, b);
            given.push((names.iter().position(|n| *n == f.name).unwrap_or(0), a));
        }
        let mut args = Vec::with_capacity(n);
        for i in 0..n {
            match given.iter().rev().find(|(j, _)| *j == i) {
                Some((_, a)) => args.push(a.clone()),
                None => match &base_atom {
                    Some(ba) => args.push(self.bind_rhs(cx, IrRhs::FieldGet { base: ba.clone(), field: Field::Ctor(i as u32) }, IrType::Erased, b)),
                    None => args.push(Atom::Unit),
                },
            }
        }
        self.bind_rhs(cx, IrRhs::Construct { ty: tyidx, tag, args }, ty, b)
    }

    fn dict_lit(&mut self, cx: &mut FnCx, e: &'r Expr, entries: &'r [(Expr, Expr)], b: &mut Binds) -> Atom {
        let ty = self.ety_surface(cx, e);
        let (kt, vt) = match &ty {
            Ty::Con(_, a) if a.len() == 2 => (a[0].clone(), a[1].clone()),
            _ => (Ty::Error, Ty::Error),
        };
        let pair_ty = Ty::Tuple(vec![kt.clone(), vt.clone()]);
        let mut pairs = Vec::new();
        for (k, v) in entries {
            let ka = self.atom(cx, k, b);
            let va = self.atom(cx, v, b);
            pairs.push(self.bind_rhs(cx, IrRhs::Tuple(vec![ka, va]), self.ir(&pair_ty), b));
        }
        let arr = self.bind_rhs(cx, IrRhs::ArrayLit(pairs), IrType::Array(Box::new(self.ir(&pair_ty))), b);
        let name = if self.std_head(&ty) == Some("SortedDict") { "sorted_dict__from_array" } else { "dict__from_array" };
        let f = Ty::Fn(vec![Ty::array(pair_ty)], Box::new(ty.clone()), Box::new(Ty::RowEmpty));
        self.std_call(cx, name, f, vec![arr], b)
    }

    /// `c[k]` on a dict (an array index is a plain `ArrayGet`).
    fn index_read(&mut self, cx: &mut FnCx, e: &'r Expr, base: &'r Expr, idx: &'r Expr, b: &mut Binds) -> Atom {
        let bt = self.ety_surface(cx, base);
        let x = self.atom(cx, base, b);
        let i = self.atom(cx, idx, b);
        let vt = self.ety_surface(cx, e);
        let step = match &bt {
            Ty::Con(TyCon::Array, _) | Ty::Error => PlaceStep::ArrayIndex(i),
            t => {
                let sorted = self.std_head(t) == Some("SortedDict");
                if self.proved_domain(e.id) == Some(DomainKind::KeyIndex) {
                    // `verify-proved`: the prover discharged `c.has(k)`.
                    self.verify_dict_key(cx, t, &x, &i, base, idx, e.span, b);
                }
                PlaceStep::DictIndex { key: i, get: if sorted { "sorted_dict__get" } else { "dict__get" }, insert: "" }
            }
        };
        self.place_get(cx, &step, x, &bt, &vt, e.span, b)
    }

    /// `"text {x} more {y:.2f}"`.
    fn interp(&mut self, cx: &mut FnCx, parts: &'r [InterpPart], b: &mut Binds) -> Atom {
        let mut acc: Option<Atom> = None;
        for p in parts {
            let piece = match p {
                InterpPart::Lit(s) => Atom::Str(s.clone()),
                InterpPart::Expr { expr, spec } => {
                    let v = self.atom(cx, expr, b);
                    let t = self.ety_surface(cx, expr);
                    let ty = self.ir(&t);
                    match spec {
                        Some(sp) => self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::FormatSpec, args: vec![v, Atom::Str(sp.clone())], arg_types: vec![ty, IrType::String] }, IrType::String, b),
                        None => self.display(cx, v, &t, b),
                    }
                }
            };
            acc = Some(match acc {
                None => piece,
                Some(a) => self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::StrConcat, args: vec![a, piece], arg_types: vec![IrType::String, IrType::String] }, IrType::String, b),
            });
        }
        acc.unwrap_or(Atom::Str(String::new()))
    }

    /// `Display` of a value: a hand-written `display`, the text itself for a
    /// `String`, otherwise `show`.
    pub(super) fn display(&mut self, cx: &mut FnCx, v: Atom, t: &Ty, b: &mut Binds) -> Atom {
        let r = self.r;
        if let Ty::Con(TyCon::String, _) = t {
            return v;
        }
        let ty = self.ir(t);
        for (trn, m) in [("Display", "display"), ("Show", "show")] {
            if let Some(tr) = r.trait_named(trn) {
                if let Some(Instance::Impl(imp, iargs)) = self.t.instance_for(r, tr, t) {
                    if let Some((_, md)) = r.impls[imp.index()].methods.iter().find(|(n, _)| n == m).cloned() {
                        let f = self.instance(md, iargs);
                        return self.bind_rhs(cx, IrRhs::CallDirect { func: f, args: vec![v] }, IrType::String, b);
                    }
                }
            }
        }
        if let Some(tr) = r.trait_named("Show") {
            if self.core_override(tr, t, false) && !self.register_core_impls(tr, CoreTrait::Show, t, cx.def) {
                self.core_override_unsupported(cx.def, Span::DUMMY, "Showing a value that contains a generic type with a hand-written `Show` impl");
            }
        }
        self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Show, args: vec![v], arg_types: vec![ty] }, IrType::String, b)
    }

    /// `x?` on a `Result[a, e]`: `Ok(v)` gives `v`, `Err(err)` performs
    /// `Throw[e].throw(err)`.
    fn try_expr(&mut self, cx: &mut FnCx, e: &'r Expr, x: &'r Expr, b: &mut Binds) -> Atom {
        let r = self.r;
        let rt = self.ety_surface(cx, x);
        let a = self.atom(cx, x, b);
        let (ok_t, err_t) = match &rt {
            Ty::Con(_, args) if args.len() == 2 => (args[0].clone(), args[1].clone()),
            _ => (Ty::Error, Ty::Error),
        };
        let (ok_ir, err_ir) = (self.ir(&ok_t), self.ir(&err_t));
        let Some(rtid) = self.std_tid("Result") else { return Atom::Unit };
        let ridx = self.type_map[&rtid];
        let throw_eff = r.effects.iter().find(|ef| ef.name == "Throw" && r.modules[ef.module].is_std()).map(|ef| ef.id);
        let Some(teff) = throw_eff.and_then(|t| self.effect_map.get(&t).copied()) else { return Atom::Unit };
        let l = self.as_local(cx, a, self.ir(&rt), b);
        let (okv, errv) = (cx.fresh(), cx.fresh());
        let mut eb = Vec::new();
        let perform = IrRhs::Perform { effect: teff, op: 0, args: vec![Atom::Local(errv)], effect_args: vec![err_ir.clone()], target: None };
        let perform = self.with_evidence(cx, e.id, perform);
        let res = self.bind_rhs(cx, perform, ok_ir.clone(), &mut eb);
        let sw = IrExpr::Switch {
            scrut: Atom::Local(l),
            ty: self.ir(&rt),
            arms: vec![
                SwitchArm { pat: SwitchPat::Ctor { ty: ridx, tag: 0 }, bindings: vec![(okv, ok_ir.clone())], body: IrExpr::Atom(Atom::Local(okv)) },
                SwitchArm { pat: SwitchPat::Ctor { ty: ridx, tag: 1 }, bindings: vec![(errv, err_ir)], body: wrap(eb, IrExpr::Atom(res)) },
            ],
            default: None,
        };
        self.bind_expr(cx, sw, ok_ir, b)
    }
}

pub(super) fn bool_switch(cond: Atom, yes: IrExpr, no: IrExpr) -> IrExpr {
    IrExpr::Switch {
        scrut: cond,
        ty: IrType::Bool,
        arms: vec![SwitchArm { pat: SwitchPat::Bool(true), bindings: vec![], body: yes }, SwitchArm { pat: SwitchPat::Bool(false), bindings: vec![], body: no }],
        default: None,
    }
}

pub(super) fn visit_stmt(s: &Stmt, f: &mut dyn FnMut(&Expr)) {
    let blk = Block { stmts: vec![s.clone()], tail: None, span: Span::DUMMY };
    crate::totality::visit_block(&blk, f);
}

/// Does `b` contain a `return` of its own function (not inside a nested
/// lambda or local `fn`)?
fn block_has_return(b: &Block) -> bool {
    fn expr(e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Return(_) => true,
            ExprKind::Lambda(..) => false,
            _ => {
                let mut found = false;
                crate::totality::for_each_child(e, &mut |c| {
                    found |= match c {
                        crate::totality::Child::Expr(x) => expr(x),
                        crate::totality::Child::Block(b) => block(b),
                    }
                });
                found
            }
        }
    }
    fn block(b: &Block) -> bool {
        b.stmts.iter().any(|s| match s {
            Stmt::Let { value, .. } | Stmt::Var { value, .. } => expr(value),
            Stmt::Assign { target, value, .. } => expr(value) || target.segs.iter().any(|g| matches!(g, PlaceSeg::Index(i) if expr(i))),
            Stmt::With { expr: x, .. } => expr(x),
            Stmt::Expr(x) => expr(x),
            Stmt::Fn(_) => false,
        }) || b.tail.as_ref().is_some_and(|t| expr(t))
    }
    block(b)
}

/// Does `e` transfer control (`break`/`continue`/`return`) or assign a
/// variable? Such a match arm is inlined at each use instead of lifted
/// into a join function.
pub(super) fn has_control_or_assign(e: &Expr) -> bool {
    let mut found = false;
    crate::totality::visit_expr(e, &mut |x: &Expr| {
        found |= matches!(x.kind, ExprKind::Break | ExprKind::Continue | ExprKind::Return(_));
        if let ExprKind::Block(b) | ExprKind::If(_, b, _) | ExprKind::For { body: b, .. } | ExprKind::While { body: b, .. } = &x.kind {
            found |= b.stmts.iter().any(|s| matches!(s, Stmt::Assign { .. } | Stmt::With { .. }));
        }
    });
    found
}
