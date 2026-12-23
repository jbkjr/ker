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
    /// `c[k]` / `c[k] = v` through a user `impl Index` / `impl IndexSet`.
    TraitIndex { key: Atom, key_ty: Ty },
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
                    cx.note_local(var, t.clone());
                    b.push((var, t, rhs));
                    cur = *body;
                }
                IrExpr::Atom(a) => return a,
                other => {
                    let l = cx.fresh_typed(ty.clone());
                    b.push((l, ty, IrRhs::Expr(Box::new(other))));
                    return Atom::Local(l);
                }
            }
        }
    }

    pub(super) fn bind_rhs(&mut self, cx: &mut FnCx, rhs: IrRhs, ty: IrType, b: &mut Binds) -> Atom {
        let l = cx.fresh_typed(ty.clone());
        if reported_later(&rhs) {
            self.call_spans.insert((cx.name.clone(), l.0), self.at);
        }
        b.push((l, ty, rhs));
        Atom::Local(l)
    }

    /// Read `field` of `base`, a value of type `bt`.
    fn field_get(&mut self, cx: &mut FnCx, base: &Atom, bt: &IrType, field: Field, b: &mut Binds) -> Atom {
        let ty = self.prog.field_type(bt, &field).unwrap_or_else(|| {
            self.internal_error(cx, format!("a value of type `{bt}` has no field `{field:?}`"));
            IrType::Erased
        });
        self.bind_rhs(cx, IrRhs::FieldGet { base: base.clone(), field }, ty, b)
    }

    pub(super) fn as_local(&mut self, cx: &mut FnCx, a: Atom, ty: IrType, b: &mut Binds) -> LocalId {
        match a {
            Atom::Local(l) => l,
            other => {
                let l = cx.fresh_typed(ty.clone());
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
        let measures: Vec<(RecTarget, NodeId)> = cx.measures.iter().map(|m| (m.target, m.key)).collect();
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
                    Some(Res::Local(RLocal(b))) => {
                        // `resume` as a value passes the clause's state on.
                        refs.extend(self.resume_state.get(b));
                        Some(*b)
                    }
                    Some(Res::Value(ValueRef::Def(d))) => {
                        refs.extend(measures.iter().filter(|(t, _)| *t == RecTarget::Def(*d)).map(|(_, key)| *key));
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
            // A call the measure is checked at needs the measure's key,
            // however it names the function (a dot-call too).
            if let Some(c) = r.direct_callee(e) {
                refs.extend(measures.iter().filter(|(t, _)| t.is(c)).map(|(_, key)| *key));
            }
            if let Some(b) = b {
                refs.extend(measures.iter().filter(|(t, _)| *t == RecTarget::Local(b)).map(|(_, key)| *key));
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
        let mut child = FnCx { name: name.clone(), def: cx.def, callable: cx.callable, source: cx.source, next: 0, env: HashMap::new(), mono: cx.mono.clone(), measures: cx.measures.clone(), fn_keys: Vec::new(), vars: HashSet::new(), loops: Vec::new(), ret_loop: None, escape: None, cell_keys: Vec::new(), local_tys: HashMap::new(), ev_applied: HashSet::new() };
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
                let nl = child.fresh_typed(t.clone());
                child.env.insert(*id, Bind::Local(nl, t.clone()));
                if let Some(st) = self.frozen_state.get(id) {
                    child.env.insert(*st, Bind::Local(nl, t.clone()));
                }
                caps.push((nl, t.clone()));
                cap_atoms.push(Atom::Local(*l));
                fh.caps.push(self.binder_half(cx, *id));
            }
        }
        let mut ps = Vec::new();
        let mut plocals = Vec::new();
        for (id, t) in params {
            let nl = child.fresh_typed(t.clone());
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
        let outer = std::mem::replace(&mut self.at, e.span);
        let t = self.tail_of(cx, e);
        self.at = outer;
        t
    }

    fn tail_of(&mut self, cx: &mut FnCx, e: &'r Expr) -> IrExpr {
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
                    wc.vars.retain(|v| !r.captured_vars.contains(v));
                    let assigns_state = !wc.vars.is_empty();
                    wc.vars.retain(|v| !matches!(cx.env.get(v), Some(Bind::Cell { .. })));
                    if !wc.vars.is_empty() || wc.breaks || wc.continues || wc.returns {
                        let res = self.with_crossing(cx, blk, i, expr, pat.as_ref(), &wc, &mut b);
                        return wrap(b, IrExpr::Atom(res));
                    }
                    let (callee, args): (&'r Expr, Vec<&'r Expr>) = match &expr.kind {
                        ExprKind::Call(f, a) => (f, a.iter().collect()),
                        _ => (expr, vec![]),
                    };
                    let (lam_sty, rest_sty) = self.with_types(cx, expr);
                    let (lam_ty, ret_ty) = (self.ir(&lam_sty), self.ir(&rest_sty));
                    let (_, lam_ret) = self.fn_parts(cx, Some(&lam_sty), 1, "the rest of a `with` block");
                    let mut caps = self.captures_of_stmts(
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
                    // Evaluate the callee before explicit arguments, then build
                    // the continuation closure.
                    let wcallee = self.with_callee(cx, callee, &[], &mut b);
                    let mut arg_atoms = Vec::new();
                    let mut arg_tys = Vec::new();
                    for a in &args {
                        arg_atoms.push(self.atom(cx, a, &mut b));
                        arg_tys.push(self.ety(cx, a));
                    }
                    let (mut arg_atoms, mut arg_tys) = self.place_args(cx, expr.id, arg_atoms, arg_tys, &mut b);
                    if !assigns_state {
                        self.freeze_state(cx, &mut caps, &mut b);
                    }
                    let (lam_params, pat_ty) = match (&lam_sty, pat) {
                        (Ty::Fn(ps, ..), Some(_)) if ps.len() == 1 => (vec![(None, self.ir(&ps[0]))], ps[0].clone()),
                        (_, Some(_)) => {
                            self.internal_error(cx, "the rest of a `with` block that binds a pattern takes no value".into());
                            (vec![(None, IrType::Erased)], Ty::Error)
                        }
                        (_, None) => (vec![], Ty::Error),
                    };
                    let (fid, cap_atoms) = self.lift(cx, FnKind::Lambda, "with", &caps, lam_params, lam_ret, expr.span, |s, c, ps, _| match pat {
                        Some(p) => s.compile_match(c, ps[0], pat_ty, vec![(p, None, ArmBody::Rest(blk, i + 1))]),
                        None => s.block_tail(c, blk, i + 1),
                    });
                    let clo = self.bind_rhs(cx, IrRhs::MakeClosure { func: fid, captures: cap_atoms }, lam_ty.clone(), &mut b);
                    arg_atoms.push(clo);
                    arg_tys.push(lam_ty);
                    let res = self.call_with_callee(cx, expr, callee, wcallee, arg_atoms, arg_tys, ret_ty, &mut b);
                    return wrap(b, IrExpr::Atom(res));
                }
                Stmt::Fn(f) => self.local_fn(cx, f, &mut b),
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

    fn local_fn(&mut self, cx: &mut FnCx, f: &'r FnDecl, b: &mut Binds) {
        let mut caps = self.captures_of_stmts(
            cx,
            &|v| {
                for c in &f.contracts {
                    crate::totality::visit_expr(&c.expr, v);
                }
                crate::totality::visit_block(&f.body, v);
            },
            &|g| f.body.stmts.iter().for_each(|s| g(s)),
        );
        if caps.iter().any(|c| self.resume_state.contains_key(c)) {
            self.freeze_state(cx, &mut caps, b);
        }
        if self.t.local_schemes.contains_key(&f.id) {
            // Generalized: each use picks (and lifts) its own instance.
            self.poly_decls.insert(f.id, f);
            self.poly_tokens += 1;
            let held = |v: &NodeId| match cx.env.get(v) {
                Some(cell @ Bind::Cell { key, .. }) if caps.contains(key) => Some((*v, cell.clone())),
                _ => None,
            };
            let cells = cx.cell_keys.iter().filter_map(held).collect();
            cx.env.insert(f.id, Bind::PolyLocalFn { captures: caps, cells, token: self.poly_tokens });
            cx.fn_keys.push(f.id);
            return;
        }
        let fid = self.lift_local_fn(cx, f, &caps);
        cx.env.insert(f.id, Bind::LocalFn { func: fid, captures: caps });
        cx.fn_keys.push(f.id);
    }

    /// Lift local `fn` `f` at the types `cx.mono` gives it.
    fn lift_local_fn(&mut self, cx: &mut FnCx, f: &'r FnDecl, caps: &[NodeId]) -> FnId {
        let sfty = self.t.binder_types.get(&f.id).map(|t| self.conc(cx, t));
        let (ptys, ret) = self.fn_parts(cx, sfty.as_ref(), f.params.len(), &format!("local function `{}`", f.name));
        let params: Vec<(Option<NodeId>, IrType)> = f.params.iter().zip(&ptys).map(|(p, t)| (Some(p.id), t.clone())).collect();
        let caps2 = caps.to_vec();
        let fid_slot = FnId(self.prog.functions.len() as u32);
        // The binding is visible inside its own body (recursion) and after it.
        let outer = cx.env.insert(f.id, Bind::LocalFn { func: fid_slot, captures: caps.to_vec() });
        cx.fn_keys.push(f.id);
        let (fid, _) = self.lift(cx, FnKind::Local, &f.name, caps, params, ret.clone(), f.span, move |s, c, plocals, fid| {
            c.callable = Some(crate::resolve::CallableId::Local(f.id));
            c.env.insert(f.id, Bind::LocalFn { func: fid, captures: caps2.clone() });
            c.fn_keys.push(f.id);
            let ps: Vec<(LocalId, IrType)> = plocals.iter().copied().zip(ptys.iter().cloned()).collect();
            s.fn_body(c, f, plocals, &ps, &ret, RecTarget::Local(f.id), None, &caps2)
        });
        if let Some(sfty) = &sfty {
            self.set_fn_sig_half(fid, sfty);
        }
        debug_assert_eq!(fid, fid_slot);
        self.set_fn_attrs(fid, FnAttrs::of(&f.attrs), CallableId::Local(f.id));
        match outer {
            Some(b) => cx.env.insert(f.id, b),
            None => cx.env.remove(&f.id),
        };
        fid
    }

    /// The instance of generalized local `fn` `b` used by expression `use_id`.
    fn poly_instance(&mut self, cx: &mut FnCx, b: NodeId, token: u32, captures: &[NodeId], cells: Vec<(NodeId, Bind)>, use_id: NodeId) -> FnId {
        let f = self.poly_decls[&b];
        let gens = self.t.local_schemes.get(&b).cloned().unwrap_or_default();
        let args: Vec<Ty> = match self.t.local_insts.get(&use_id) {
            Some(a) => a.iter().map(|t| self.conc(cx, t)).collect(),
            None => gens.iter().map(|v| self.conc(cx, &Ty::Var(*v))).collect(),
        };
        let key = (token, args.iter().map(|t| self.canon(t)).collect::<Vec<_>>());
        if let Some(fid) = self.poly_insts.get(&key) {
            return *fid;
        }
        let saved: Vec<(u32, Option<Ty>)> = gens.iter().zip(&args).map(|(v, a)| (*v, cx.mono.insert((false, *v), a.clone()))).collect();
        // `f` finds each variable where it was when `f` was declared. A clause's
        // state may have moved into a cell since (each use passes `f` what the
        // cell holds), or be a value here that `f` reads from its cell.
        let outer = (cx.env.clone(), cx.cell_keys.clone());
        for c in captures {
            if let Some(Bind::Cell { ty, .. }) = cx.env.get(c).cloned() {
                let l = cx.fresh_typed(ty.clone());
                cx.env.insert(*c, Bind::Local(l, ty));
            }
        }
        for (v, cell) in cells {
            cx.env.insert(v, cell);
            cx.cell_keys.push(v);
        }
        let fid = self.lift_local_fn(cx, f, captures);
        (cx.env, cx.cell_keys) = outer;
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
        let outer = std::mem::replace(&mut self.at, e.span);
        let a = self.atom_of(cx, e, b);
        self.at = outer;
        a
    }

    fn atom_of(&mut self, cx: &mut FnCx, e: &'r Expr, b: &mut Binds) -> Atom {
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
                let res = self.lower_call(cx, e, b);
                self.evidence_last(cx, e.id, &res, e.span, b);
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
                            let rhs = self.method_call(cx, tr, i, &inst.ty, &inst.args, vec![x, y], vec![lt.clone(), lt]);
                            self.bind_rhs(cx, rhs, ret, b)
                        }
                        _ => self.missing(cx, "the comparison or trait method of an operator"),
                    },
                    None => self.missing(cx, "the instance of an operator"),
                }
            }
            ExprKind::Unary(UnOp::Neg, x) => {
                // Fold `-literal` at the literal's own type.
                if !self.t.insts.contains_key(&x.id) {
                    match &x.kind {
                        ExprKind::Int(n) if *n != i64::MIN => return Atom::Int(-n),
                        ExprKind::Float(f) => return Atom::Float(-f),
                        _ => {}
                    }
                }
                // Fable Low: `-128` at a built-in sized integer is the
                // literal `from_int(-128)`, not `neg(from_int(128))` (whose
                // `128` overflows `I8`). User types keep their `Neg` impl.
                if let (ExprKind::Int(n), Some(Inst { target: Target::Value(ValueRef::Method(tr, _)), args, .. })) = (&x.kind, self.t.insts.get(&x.id)) {
                    let st = self.method_self_ty(cx, args);
                    // `-0` (a float's `-0.0`) and a second `-` on `Int`'s minimum
                    // are real negations.
                    if !matches!(*n, 0 | i64::MIN) && matches!(self.t.instance_for(self.r, *tr, &st), Some(Instance::Builtin)) {
                        return self.literal(cx, x, Atom::Int(-n), b);
                    }
                }
                let a = self.atom(cx, x, b);
                let ty = self.ety(cx, x);
                match self.t.insts.get(&e.id).cloned() {
                    Some(Inst { target: Target::Value(ValueRef::Method(tr, i)), ty: ity, args }) => {
                        let rhs = self.method_call(cx, tr, i, &ity, &args, vec![a], vec![ty.clone()]);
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
                if let Some((cap_base, o, eargs)) = self.cap_op_of(cx, e) {
                    return self.cap_op_closure(cx, e, cap_base, o, eargs, b);
                }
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
                let mut caps = self.captures_of_stmts(cx, &|v| crate::totality::visit_block(body, v), &|f| body.stmts.iter().for_each(|s| f(s)));
                self.freeze_state(cx, &mut caps, b);
                let sfty = self.ety_surface(cx, e);
                let fty = self.ir(&sfty);
                let (ptys, ret) = self.fn_parts(cx, Some(&sfty), params.len(), "a lambda");
                let ps: Vec<(Option<NodeId>, IrType)> = params.iter().zip(ptys).map(|(p, t)| (Some(p.id), t)).collect();
                let ret2 = ret.clone();
                let (fid, cap_atoms) = self.lift(cx, FnKind::Lambda, "lambda", &caps, ps, ret, e.span, |s, c, _, _| s.with_param_pats(c, params, Box::new(move |s2: &mut Lowerer<'r>, c2: &mut FnCx| s2.fn_block(c2, body, ret2))));
                self.set_fn_sig_half(fid, &sfty);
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
                let ty = self.ety(cx, e);
                self.emit_loop_exit(cx, matches!(e.kind, ExprKind::Break), ty, e.span, b)
            }
            ExprKind::Return(x) => {
                let v = match x {
                    Some(x) => self.atom(cx, x, b),
                    None => Atom::Unit,
                };
                let ty = self.ety(cx, e);
                self.emit_return(cx, v, ty, e.span, b)
            }
            ExprKind::Try(x) => self.try_expr(cx, e, x, b),
            ExprKind::NamedArg { value, .. } => self.atom(cx, value, b),
            ExprKind::Comprehension { .. } => self.missing(cx, "the loops of a tensor comprehension"),
            ExprKind::Placeholder => self.missing(cx, "the parameter that `_` stands for"),
            ExprKind::StructLit { base, fields, .. } => self.struct_lit(cx, e, base.as_deref(), fields, b),
            ExprKind::Dict(entries) => self.dict_lit(cx, e, entries, b),
            ExprKind::Resume(args) => {
                let xs: Vec<Atom> = args.iter().map(|x| self.atom(cx, x, b)).collect();
                let ty = self.ety(cx, e);
                let res = self.lower_resume(cx, r.resume_of.get(&e.id).copied(), xs, ty, b);
                self.evidence_last(cx, e.id, &res, e.span, b);
                res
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
                    let caps = self.capture_atoms(cx, &captures, b);
                    let ty = self.ety(cx, e);
                    self.bind_rhs(cx, IrRhs::MakeClosure { func, captures: caps }, ty, b)
                }
                Some(Bind::PolyLocalFn { captures, cells, token }) => {
                    let func = self.poly_instance(cx, id, token, &captures, cells, e.id);
                    let caps = self.capture_atoms(cx, &captures, b);
                    let ty = self.ety(cx, e);
                    self.bind_rhs(cx, IrRhs::MakeClosure { func, captures: caps }, ty, b)
                }
                None => self.missing(cx, "the value of a local variable"),
            },
            Some(Res::Value(v)) => {
                let ty = self.ety(cx, e);
                let t = self.t;
                let (inst, targs) = t.insts.get(&e.id).map_or((&Ty::Error, &[][..]), |i| (&i.ty, i.args.as_slice()));
                match v {
                    ValueRef::Def(d) if r.def(d).kind == DefKind::Let => Atom::Global(self.global(d)),
                    ValueRef::Def(d) => {
                        let args = self.inst_args(cx, d, e.id);
                        let fid = self.instance(d, args);
                        self.bind_rhs(cx, IrRhs::MakeClosure { func: fid, captures: vec![] }, ty, b)
                    }
                    ValueRef::Ctor(c) => {
                        let (tyidx, tag, nfields) = self.ctor_info(c);
                        if nfields == 0 {
                            self.bind_rhs(cx, IrRhs::Construct { ty: tyidx, tag, args: vec![] }, ty, b)
                        } else {
                            let f = self.wrapper_for(cx, v, inst, targs, &ty, e.span);
                            self.bind_rhs(cx, IrRhs::MakeClosure { func: f, captures: vec![] }, ty, b)
                        }
                    }
                    _ => {
                        let f = self.wrapper_for(cx, v, inst, targs, &ty, e.span);
                        self.bind_rhs(cx, IrRhs::MakeClosure { func: f, captures: vec![] }, ty, b)
                    }
                }
            }
            None => self.missing(cx, "what a name refers to"),
        }
    }

    pub(super) fn capture_atoms(&mut self, cx: &mut FnCx, ids: &[NodeId], b: &mut Binds) -> Vec<Atom> {
        ids.iter().map(|id| self.capture_atom(cx, *id, b)).collect()
    }

    /// The value of binder `id` where it is used, for a function that takes
    /// it as a capture. A handler clause's state may have moved into a cell
    /// since the function was declared (a captured `var` or a `with` holds
    /// what the rest of the clause assigns): it is read from there.
    fn capture_atom(&mut self, cx: &mut FnCx, id: NodeId, b: &mut Binds) -> Atom {
        match cx.env.get(&id) {
            Some(Bind::Local(l, _)) => Atom::Local(*l),
            Some(Bind::Cell { .. }) => self.read_binder(cx, id, b),
            _ => self.missing(cx, "the local a function captures"),
        }
    }

    pub(super) fn ctor_info(&self, c: CtorId) -> (TypeIdx, u32, usize) {
        let ci = self.r.ctor(c);
        (self.type_map[&ci.type_id], ci.tag as u32, ci.fields.len())
    }

    /// Lower a direct `resume(...)` or piped/called `resume` identifier,
    /// passing the clause's current handler state along.
    pub(super) fn lower_resume(&mut self, cx: &mut FnCx, resume_id: Option<NodeId>, mut xs: Vec<Atom>, ty: IrType, b: &mut Binds) -> Atom {
        let k = match resume_id.and_then(|id| cx.env.get(&id)) {
            Some(Bind::Local(l, _)) => Atom::Local(*l),
            _ => self.missing(cx, "the continuation of a `resume`"),
        };
        // `resume()` is `resume(())`.
        if xs.is_empty() {
            xs.push(Atom::Unit);
        }
        // C1: pass the clause's current state on to the continuation.
        if let Some(st) = resume_id.and_then(|id| self.resume_state.get(&id).copied()) {
            xs.push(self.capture_atom(cx, st, b));
        }
        self.bind_rhs(cx, IrRhs::Resume { k, args: xs }, ty, b)
    }

    /// Call a named callee with evaluated arguments.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn call_resolved(&mut self, cx: &mut FnCx, call_id: NodeId, callee: &'r Expr, args: Vec<Atom>, arg_tys: Vec<IrType>, ret: IrType, span: Span, b: &mut Binds) -> Atom {
        let r = self.r;
        match r.res.get(&callee.id).copied() {
            Some(Res::Local(RLocal(id))) if r.clause_op.contains_key(&id) => self.lower_resume(cx, Some(id), args, ret, b),
            Some(Res::Local(RLocal(id))) => match cx.env.get(&id).cloned() {
                Some(Bind::LocalFn { func, captures }) => {
                    let mut all = self.capture_atoms(cx, &captures, b);
                    all.extend(args.iter().cloned());
                    self.decreases_check(cx, call_id, callee, &args, b);
                    self.bind_rhs(cx, IrRhs::CallDirect { func, args: all }, ret, b)
                }
                Some(Bind::PolyLocalFn { captures, cells, token }) => {
                    let func = self.poly_instance(cx, id, token, &captures, cells, callee.id);
                    let mut all = self.capture_atoms(cx, &captures, b);
                    all.extend(args.iter().cloned());
                    self.decreases_check(cx, call_id, callee, &args, b);
                    self.bind_rhs(cx, IrRhs::CallDirect { func, args: all }, ret, b)
                }
                Some(Bind::Local(..) | Bind::Cell { .. }) => {
                    let f = self.read_binder(cx, id, b);
                    self.bind_rhs(cx, IrRhs::CallIndirect { callee: f, args }, ret, b)
                }
                None => self.missing(cx, "the local function of a call"),
            },
            Some(Res::Value(v)) => self.call_value(cx, call_id, callee, v, args, arg_tys, ret, span, b),
            None => {
                let f = self.atom(cx, callee, b);
                self.bind_rhs(cx, IrRhs::CallIndirect { callee: f, args }, ret, b)
            }
        }
    }

    /// Call value `v` named by `callee` (whose instantiation the checker
    /// recorded) with evaluated arguments.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn call_value(&mut self, cx: &mut FnCx, call_id: NodeId, callee: &'r Expr, v: ValueRef, args: Vec<Atom>, arg_tys: Vec<IrType>, ret: IrType, span: Span, b: &mut Binds) -> Atom {
        let r = self.r;
        let t = self.t;
        let (inst, targs) = t.insts.get(&callee.id).map_or((&Ty::Error, &[][..]), |i| (&i.ty, i.args.as_slice()));
        // A head-type `std` call (`map` on a `List`) runs the
        // variant the checker selected (`list::map`).
        let v = match t.insts.get(&callee.id).map(|i| i.target) {
            Some(Target::Value(t)) => t,
            _ => v,
        };
        match v {
            ValueRef::Def(d) if r.def(d).kind == DefKind::Let => {
                let g = self.global(d);
                self.bind_rhs(cx, IrRhs::CallIndirect { callee: Atom::Global(g), args }, ret, b)
            }
            ValueRef::Def(d) => {
                self.decreases_check(cx, call_id, callee, &args, b);
                self.call_def(cx, callee.id, d, args, ret, b)
            }
            ValueRef::Ctor(c) => {
                let (ty, tag, _) = self.ctor_info(c);
                self.bind_rhs(cx, IrRhs::Construct { ty, tag, args }, ret, b)
            }
            ValueRef::Op(o) => {
                let op = r.op(o);
                let eff = self.effect_map[&op.effect];
                let effect_args = self.op_effect_args(cx, o, targs, false, span);
                self.bind_rhs(cx, IrRhs::Perform { effect: eff, op: op.index as u32, args, effect_args, target: None }, ret, b)
            }
            ValueRef::Builtin(bi) if matches!(r.builtins[bi.index()].name, "open_read_dir" | "open_write_dir") && args.len() == 2 => {
                // `match open(path) { Ok(dir) => k(dir), Err(e) => throw(e) }`:
                // a directory that cannot be opened throws its `IoError`.
                let Some(op) = builtin_op(r.builtins[bi.index()].name, r.builtins[bi.index()].module) else {
                    self.internal_error(cx, format!("unhandled builtin `{}` during lowering", r.builtins[bi.index()].name));
                    return Atom::Unit;
                };
                let is_write = r.builtins[bi.index()].name == "open_write_dir";
                let dir_eff = r
                    .effects
                    .iter()
                    .find(|ef| ef.name == if is_write { "WriteDir" } else { "ReadDir" } && r.modules[ef.module].is_std())
                    .and_then(|ef| self.effect_map.get(&ef.id).copied());
                let (Some(dir_eff), Some(rtid), Some(etid), Some(teff)) = (dir_eff, self.std_tid("Result"), self.std_tid("IoError"), self.throw_effect()) else {
                    self.internal_error(cx, "the standard library lacks a declaration that opening a directory needs".into());
                    return Atom::Unit;
                };
                let dir_ty = IrType::Cap(dir_eff);
                let ridx = self.type_map[&rtid];
                let io_ty = IrType::Adt(self.type_map[&etid], vec![]);
                let res_ty = IrType::Adt(ridx, vec![dir_ty.clone(), io_ty.clone()]);
                let opened = self.bind_rhs(cx, IrRhs::Builtin { op, args: vec![args[0].clone()], arg_types: vec![IrType::String] }, res_ty.clone(), b);
                let l = self.as_local(cx, opened, res_ty.clone(), b);
                let (dv, ev) = (cx.fresh_typed(dir_ty.clone()), cx.fresh_typed(io_ty.clone()));
                let mut ok_ws = self.throw_conversions_for(cx, call_id);
                let io_surface = Ty::Con(TyCon::Adt(etid), vec![]);
                let err_ws = match ok_ws.iter().position(|t| *t == io_surface) {
                    Some(pos) => vec![ok_ws.remove(pos)],
                    None => vec![],
                };
                let mut okb = Vec::new();
                let called = self.bind_rhs(cx, IrRhs::CallIndirect { callee: args[1].clone(), args: vec![Atom::Local(dv)] }, ret.clone(), &mut okb);
                self.apply_evidence_and_throws(cx, call_id, ok_ws, &called, span, &mut okb);
                let mut errb = Vec::new();
                let io_label = self.throw_label_args(cx, &io_surface, false, span);
                let thrown = self.bind_rhs(cx, IrRhs::Perform { effect: teff, op: 0, args: vec![Atom::Local(ev)], effect_args: io_label, target: None }, ret.clone(), &mut errb);
                self.apply_evidence_and_throws(cx, call_id, err_ws, &thrown, span, &mut errb);
                let sw = IrExpr::Switch {
                    scrut: Atom::Local(l),
                    ty: res_ty,
                    arms: vec![
                        SwitchArm { pat: SwitchPat::Ctor { ty: ridx, tag: 0 }, bindings: vec![(dv, dir_ty)], body: wrap(okb, IrExpr::Atom(called)) },
                        SwitchArm { pat: SwitchPat::Ctor { ty: ridx, tag: 1 }, bindings: vec![(ev, io_ty)], body: wrap(errb, IrExpr::Atom(thrown)) },
                    ],
                    default: None,
                };
                self.bind_expr(cx, sw, ret, b)
            }
            ValueRef::Builtin(bi) if crate::resolve::is_device_op(r.builtins[bi.index()].module, r.builtins[bi.index()].name) => self.device_call(cx, call_id, callee, bi, &inst, args, span, b),
            ValueRef::Builtin(bi) if self.is_tensor_builtin(bi) => self.tensor_call(cx, bi, &inst, args, arg_tys, ret, span, b),
            ValueRef::Builtin(bi) => {
                if let Some(f) = self.core_builtin(cx, bi, &inst, span) {
                    return self.bind_rhs(cx, IrRhs::CallDirect { func: f, args }, ret, b);
                }
                let Some(op) = builtin_op(r.builtins[bi.index()].name, r.builtins[bi.index()].module) else {
                    self.internal_error(cx, format!("unhandled builtin `{}` during lowering", r.builtins[bi.index()].name));
                    return Atom::Unit;
                };
                self.bind_rhs(cx, IrRhs::Builtin { op, args, arg_types: arg_tys }, ret, b)
            }
            ValueRef::Method(tr, i) => {
                if let Some(a) = self.builtin_index_method(cx, tr, i, targs, &args, &arg_tys, &ret, span, b) {
                    return a;
                }
                let rhs = self.method_call(cx, tr, i, inst, targs, args, arg_tys);
                self.bind_rhs(cx, rhs, ret, b)
            }
        }
    }

    /// Call definition `d`, referenced at node `callee` (whose instantiation
    /// the checker recorded), with evaluated arguments.
    pub(super) fn call_def(&mut self, cx: &mut FnCx, callee: NodeId, d: DefId, args: Vec<Atom>, ret: IrType, b: &mut Binds) -> Atom {
        let targs = self.inst_args(cx, d, callee);
        let fid = self.instance(d, targs);
        self.bind_rhs(cx, IrRhs::CallDirect { func: fid, args }, ret, b)
    }

    /// A numeric literal: itself at its own type, otherwise its recorded
    /// `from_int`/`from_float` conversion (folded for `Float`, an impl call
    /// for a user type such as `Dual`).
    fn literal(&mut self, cx: &mut FnCx, e: &'r Expr, lit: Atom, b: &mut Binds) -> Atom {
        let Some(Inst { target: Target::Value(ValueRef::Method(tr, i)), ty, args }) = self.t.insts.get(&e.id).cloned() else { return lit };
        let self_ty = self.method_self_ty(cx, &args);
        match (&lit, &self_ty) {
            (Atom::Int(n), Ty::Con(TyCon::Float, _)) => return Atom::Float(*n as f64),
            (_, Ty::Con(TyCon::Int | TyCon::Float, _)) => return lit,
            _ => {}
        }
        let (lit_ty, ret) = (if matches!(lit, Atom::Float(_)) { IrType::Float } else { IrType::Int }, self.ety(cx, e));
        let rhs = self.method_call(cx, tr, i, &ty, &args, vec![lit], vec![lit_ty]);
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
        let x = cx.fresh_typed(vty.clone());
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
            _ => self.missing(cx, "the value of a local variable"),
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
            _ => {
                self.missing(cx, "the variable an assignment writes");
            }
        }
    }

    fn var_stmt(&mut self, cx: &mut FnCx, id: NodeId, value: &'r Expr, b: &mut Binds) {
        let a = self.atom(cx, value, b);
        let ty = self.binder_ty(cx, id);
        // A fresh slot of its own (never an alias of the initializer's local).
        let l = cx.fresh_typed(ty.clone());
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
        let Some(Res::Local(RLocal(root))) = r.res.get(&target.id).copied() else {
            self.missing(cx, "the variable an assignment writes");
            return;
        };
        // A plain overwrite needs no read of the old value. Reading after
        // the RHS keeps xs live across xs = push(xs, x), forcing a copy.
        if target.segs.is_empty() && op.is_none() {
            let v = self.atom(cx, value, b);
            self.write_binder(cx, root, v, b);
            return;
        }
        let root_ty = self.t.binder_types.get(&root).map(|t| self.conc(cx, t)).unwrap_or(Ty::Error);
        // Index operands first, left to right, then the value.
        let mut steps: Vec<(PlaceStep, Ty, Ty)> = Vec::new();
        let mut cur_ty = root_ty.clone();
        for seg in &target.segs {
            let (step, next) = match seg {
                PlaceSeg::Index(ix) => {
                    let k = self.atom(cx, ix, b);
                    let kt = self.ety_surface(cx, ix);
                    match &cur_ty {
                        Ty::Con(TyCon::Array, a) => (PlaceStep::ArrayIndex(k), a.first().cloned().unwrap_or(Ty::Error)),
                        t if matches!(self.std_head(t), Some("Dict" | "SortedDict")) => {
                            let sorted = self.std_head(t) == Some("SortedDict");
                            let v = match t {
                                Ty::Con(_, a) if a.len() >= 2 => a[1].clone(),
                                _ => {
                                    let shown = crate::types::TyPrinter::new(self.r, &self.t.subst).ty(t);
                                    self.internal_error(cx, format!("expected 2 type arguments on `{}` during place indexing", shown));
                                    Ty::Error
                                }
                            };
                            let (get, insert) = if sorted { ("sorted_dict__get", "sorted_dict__insert") } else { ("dict__get", "dict__insert") };
                            (PlaceStep::DictIndex { key: k, get, insert }, v)
                        }
                        Ty::Error => (PlaceStep::TraitIndex { key: k, key_ty: kt }, Ty::Error),
                        t => {
                            let index_tr = r.trait_named("Index");
                            let set_tr = r.trait_named("IndexSet");
                            let val_ty = index_tr.and_then(|tr| self.t.assoc_type(r, tr, "Val", t));
                            let has_set = set_tr.is_some_and(|tr| matches!(self.t.instance_for(r, tr, t), Some(Instance::Impl(..))));
                            if let (true, Some(v)) = (has_set, val_ty) {
                                (PlaceStep::TraitIndex { key: k, key_ty: kt }, v)
                            } else {
                                if let Some(tr) = set_tr {
                                    self.missing_instance_ice(cx, tr, "set_at", t);
                                } else {
                                    let shown = crate::types::TyPrinter::new(self.r, &self.t.subst).ty(t);
                                    self.internal_error(cx, format!("missing `IndexSet` instance for `{}` during lowering", shown));
                                }
                                (PlaceStep::TraitIndex { key: k, key_ty: kt }, Ty::Error)
                            }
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
            (DomainKind::KeyIndex, PlaceStep::DictIndex { key, .. } | PlaceStep::TraitIndex { key, .. }) => self.verify_dict_key_s(cx, from, base, key, &b_s, &i_s, span, b),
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
                    Ty::Con(_, a) if !a.is_empty() => a[0].clone(),
                    _ => {
                        let shown = crate::types::TyPrinter::new(self.r, &self.t.subst).ty(from);
                        self.internal_error(cx, format!("expected key type argument on `{}` during dict read", shown));
                        return Atom::Unit;
                    }
                };
                let opt = self.option_ty(to.clone());
                let f = Ty::Fn(vec![from.clone(), kt], Box::new(opt), Box::new(Ty::RowEmpty));
                let o = self.std_call(cx, get, f, vec![base, key.clone()], b);
                self.unwrap_or_trap(cx, o, tty, "KeyError: the key is not in the dict".into(), span, b)
            }
            PlaceStep::TraitIndex { key, key_ty } => {
                if *from == Ty::Error || *to == Ty::Error {
                    return Atom::Unit;
                }
                let Some(tr) = self.r.trait_named("Index") else {
                    self.internal_error(cx, "missing `Index` trait during lowering".into());
                    return Atom::Unit;
                };
                let Some(mi) = self.r.trait_(tr).methods.iter().position(|m| m.name == "index") else {
                    self.internal_error(cx, "missing `Index::index` method during lowering".into());
                    return Atom::Unit;
                };
                let ft = Ty::Fn(vec![from.clone(), key_ty.clone()], Box::new(to.clone()), Box::new(Ty::RowEmpty));
                let targs = self.lowered_method_args(cx, tr, from);
                let rhs = self.method_call(cx, tr, mi as u32, &ft, &targs, vec![base, key.clone()], vec![fty, self.ir(key_ty)]);
                self.bind_rhs(cx, rhs, tty, b)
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
                    Ty::Con(_, a) if !a.is_empty() => a[0].clone(),
                    _ => {
                        let shown = crate::types::TyPrinter::new(self.r, &self.t.subst).ty(from);
                        self.internal_error(cx, format!("expected key type argument on `{}` during dict write", shown));
                        return Atom::Unit;
                    }
                };
                let f = Ty::Fn(vec![from.clone(), kt, to.clone()], Box::new(from.clone()), Box::new(Ty::RowEmpty));
                self.std_call(cx, insert, f, vec![base, key.clone(), v], b)
            }
            PlaceStep::TraitIndex { key, key_ty } => {
                if *from == Ty::Error || *to == Ty::Error {
                    return Atom::Unit;
                }
                let Some(tr) = self.r.trait_named("IndexSet") else {
                    self.internal_error(cx, "missing `IndexSet` trait during lowering".into());
                    return Atom::Unit;
                };
                let Some(mi) = self.r.trait_(tr).methods.iter().position(|m| m.name == "set_at") else {
                    self.internal_error(cx, "missing `IndexSet::set_at` method during lowering".into());
                    return Atom::Unit;
                };
                let ft = Ty::Fn(vec![from.clone(), key_ty.clone(), to.clone()], Box::new(from.clone()), Box::new(Ty::RowEmpty));
                let targs = self.lowered_method_args(cx, tr, from);
                let rhs = self.method_call(cx, tr, mi as u32, &ft, &targs, vec![base, key.clone(), v], vec![fty.clone(), self.ir(key_ty), self.ir(to)]);
                self.bind_rhs(cx, rhs, fty, b)
            }
            PlaceStep::Label(l) => self.bind_rhs(cx, IrRhs::RecordUpdate { base, fields: vec![(l.clone(), v)] }, fty, b),
            PlaceStep::TupleIndex(i, n) => {
                let mut items = Vec::new();
                for j in 0..*n as u32 {
                    if j == *i {
                        items.push(v.clone());
                    } else {
                        items.push(self.field_get(cx, &base, &fty, Field::Index(j), b));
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
                        items.push(self.field_get(cx, &base, &fty, Field::Ctor(j), b));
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
                let targs = self.lowered_method_args(cx, tr, &t);
                let rhs = self.method_call(cx, tr, 0, &fty, &targs, vec![cur, v], vec![ty.clone(), ty.clone()]);
                self.bind_rhs(cx, rhs, ty, b)
            }
            None => self.missing(cx, "the operator trait of a compound assignment"),
        }
    }

    // ---- control --------------------------------------------------------

    /// Leave the function with `v` (`return v`).
    pub(super) fn emit_return(&mut self, cx: &mut FnCx, v: Atom, ty: IrType, span: Span, b: &mut Binds) -> Atom {
        if let Some((id, _)) = cx.ret_loop {
            self.bind_rhs(cx, IrRhs::Break { id, value: v }, IrType::Unit, b);
            return Atom::Unit;
        }
        if let Some(esc) = cx.escape.clone() {
            if let Some((op, _)) = esc.ret_op {
                return self.escape(cx, &esc, op, vec![v], ty, span, b);
            }
        }
        self.internal_error(cx, "`return` with no enclosing function body or escape to return through".into());
        Atom::Unit
    }

    /// `break` / `continue` of the innermost loop (performed as a typed escape
    /// op when outside a `with` / `var_scope` continuation).
    pub(super) fn emit_loop_exit(&mut self, cx: &mut FnCx, is_break: bool, ty: IrType, span: Span, b: &mut Binds) -> Atom {
        match cx.loops.last().copied() {
            Some(id) => {
                let rhs = if is_break { IrRhs::Break { id, value: Atom::Unit } } else { IrRhs::Continue { id } };
                self.bind_rhs(cx, rhs, IrType::Unit, b);
                Atom::Unit
            }
            None => {
                if let Some(esc) = cx.escape.clone() {
                    let op = if is_break { esc.break_op } else { esc.continue_op };
                    if let Some(op) = op {
                        return self.escape(cx, &esc, op, vec![], ty, span, b);
                    }
                }
                self.internal_error(cx, format!("`{}` with no enclosing loop or escape to leave through", if is_break { "break" } else { "continue" }));
                Atom::Unit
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
        let saved = cx.ret_loop.replace((id, ret.clone()));
        let saved_loops = std::mem::take(&mut cx.loops);
        let inner = self.block_tail(cx, blk, 0);
        cx.loops = saved_loops;
        cx.ret_loop = saved;
        let mut lb = Vec::new();
        let v = self.bind_expr(cx, inner, ret.clone(), &mut lb);
        self.bind_rhs(cx, IrRhs::Break { id, value: v }, IrType::Unit, &mut lb);
        let body = wrap(lb, IrExpr::Atom(Atom::Unit));
        let l = cx.fresh_typed(ret.clone());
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
        let Some(c) = r.struct_ctor.get(&e.id).copied() else { return self.missing(cx, "the constructor of a struct literal") };
        let (tyidx, tag, n) = self.ctor_info(c);
        let names = r.ctor(c).field_names.clone().unwrap_or_default();
        let base_atom = base.map(|x| (self.atom(cx, x, b), self.ety(cx, x)));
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
                    Some((ba, bt)) => args.push(self.field_get(cx, ba, bt, Field::Ctor(i as u32), b)),
                    None => args.push(self.missing(cx, "a field of a struct literal")),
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

    /// `c[k]` on a dict or user `impl Index` (an array index is a plain `ArrayGet`).
    fn index_read(&mut self, cx: &mut FnCx, e: &'r Expr, base: &'r Expr, idx: &'r Expr, b: &mut Binds) -> Atom {
        let bt = self.ety_surface(cx, base);
        let x = self.atom(cx, base, b);
        let i = self.atom(cx, idx, b);
        let vt = self.ety_surface(cx, e);
        let step = match &bt {
            Ty::Con(TyCon::Array, _) | Ty::Error => PlaceStep::ArrayIndex(i),
            t if matches!(self.std_head(t), Some("Dict" | "SortedDict")) => {
                let sorted = self.std_head(t) == Some("SortedDict");
                if self.proved_domain(e.id) == Some(DomainKind::KeyIndex) {
                    // `verify-proved`: the prover discharged `c.has(k)`.
                    self.verify_dict_key(cx, t, &x, &i, base, idx, e.span, b);
                }
                PlaceStep::DictIndex { key: i, get: if sorted { "sorted_dict__get" } else { "dict__get" }, insert: "" }
            }
            t => {
                let Some(tr) = self.r.trait_named("Index") else {
                    self.internal_error(cx, "missing `Index` trait during lowering".into());
                    return Atom::Unit;
                };
                if !matches!(self.t.instance_for(self.r, tr, t), Some(Instance::Impl(..))) {
                    self.missing_instance_ice(cx, tr, "index", t);
                    return Atom::Unit;
                }
                if self.proved_domain(e.id) == Some(DomainKind::KeyIndex) {
                    self.verify_dict_key(cx, t, &x, &i, base, idx, e.span, b);
                }
                PlaceStep::TraitIndex { key: i, key_ty: self.ety_surface(cx, idx) }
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
                    match spec {
                        Some(sp) => {
                            let is_fmt_prim = matches!(
                                &t,
                                Ty::Con(
                                    TyCon::Int
                                        | TyCon::I8
                                        | TyCon::I16
                                        | TyCon::I32
                                        | TyCon::U8
                                        | TyCon::U16
                                        | TyCon::U32
                                        | TyCon::U64
                                        | TyCon::Float
                                        | TyCon::F32
                                        | TyCon::BF16
                                        | TyCon::F16
                                        | TyCon::Bool
                                        | TyCon::String
                                        | TyCon::Fin(_)
                                        | TyCon::DynFin,
                                    _
                                )
                            );
                            if is_fmt_prim {
                                let ty = self.ir(&t);
                                self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::FormatSpec, args: vec![v, Atom::Str(sp.clone())], arg_types: vec![ty, IrType::String] }, IrType::String, b)
                            } else {
                                let s = self.display(cx, v, &t, b);
                                self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::FormatSpec, args: vec![s, Atom::Str(sp.clone())], arg_types: vec![IrType::String, IrType::String] }, IrType::String, b)
                            }
                        }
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
            if self.core_site(tr, CoreTrait::Show, t, false) == super::mono::CoreReg::Nested {
                self.core_depth_unsupported(cx.def, Span::DUMMY, tr, t);
            }
        }
        self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Show, args: vec![v], arg_types: vec![ty] }, IrType::String, b)
    }

    /// `x?` on a `Result[a, e]`: `Ok(v)` gives `v`, `Err(err)` performs
    /// `Throw[e].throw(err)`.
    fn try_expr(&mut self, cx: &mut FnCx, e: &'r Expr, x: &'r Expr, b: &mut Binds) -> Atom {
        let rt = self.ety_surface(cx, x);
        let a = self.atom(cx, x, b);
        let (ok_t, err_t) = match &rt {
            Ty::Con(_, args) if args.len() == 2 => (args[0].clone(), args[1].clone()),
            _ => (Ty::Error, Ty::Error),
        };
        let (ok_ir, err_ir) = (self.ir(&ok_t), self.ir(&err_t));
        let Some(rtid) = self.std_tid("Result") else { return self.missing(cx, "std `Result`") };
        let ridx = self.type_map[&rtid];
        let Some(teff) = self.throw_effect() else { return self.missing(cx, "std `Throw`") };
        let l = self.as_local(cx, a, self.ir(&rt), b);
        let (okv, errv) = (cx.fresh_typed(ok_ir.clone()), cx.fresh_typed(err_ir.clone()));
        let mut eb = Vec::new();
        let effect_args = self.throw_label_args(cx, &err_t, false, e.span);
        let perform = IrRhs::Perform { effect: teff, op: 0, args: vec![Atom::Local(errv)], effect_args, target: None };
        let res = self.bind_rhs(cx, perform, ok_ir.clone(), &mut eb);
        self.evidence_last(cx, e.id, &res, e.span, &mut eb);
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
