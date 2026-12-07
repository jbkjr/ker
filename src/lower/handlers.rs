//! Effect handlers: `handle` lowering and clause closure conversion,
//! `resume` classification, handler state, `Throw` boundaries and `with`
//! crossings (scoped cell and escape handlers).

use super::*;
use super::expr::visit_stmt;
use super::matching::ArmBody;

impl<'r> Lowerer<'r> {
    // -----------------------------------------------------------------------
    // Handlers

    pub(super) fn handle(&mut self, cx: &mut FnCx, e: &'r Expr, body: &'r Expr, h: &'r Handler, b: &mut Binds) -> Atom {
        let r = self.r;
        let Some(info) = self.t.handlers.get(&e.id) else { return Atom::Unit };
        let result_ty = self.cty(cx, &info.result_ty);
        let body_ty = self.cty(cx, &info.body_ty);
        let body_sty = self.conc(cx, &info.body_ty);
        let state = match (&h.state, &info.state_ty) {
            (Some((_, _, init)), Some(st)) => {
                let a = self.atom(cx, init, b);
                Some((self.cty(cx, st), a))
            }
            _ => None,
        };
        let state_ty = state.as_ref().map(|(t, _)| t.clone());
        if h.state.is_some() {
            for c in &h.clauses {
                self.resume_state.insert(c.resume_id, c.state_id);
            }
        }
        let Some(eff) = info.effect else {
            // No operation clauses: run the body, then the return clause.
            let v = self.atom(cx, body, b);
            return match &h.ret {
                Some((p, rb)) => {
                    if let (Some((id, _, _)), Some((t, a))) = (&h.state, &state) {
                        let l = self.as_local(cx, a.clone(), t.clone(), b);
                        cx.env.insert(*id, Bind::Local(l, t.clone()));
                    }
                    let l = self.as_local(cx, v, body_ty.clone(), b);
                    let m = self.compile_match(cx, l, body_sty, vec![(p, None, ArmBody::Expr(rb))]);
                    self.bind_expr(cx, m, result_ty, b)
                }
                None => v,
            };
        };
        let n = self.child_name(&cx.name, "handle");
        let suffix = n.rsplit('#').next().unwrap_or("handle").to_string();
        // Body thunk.
        let caps = self.captures_of(cx, &|v| crate::totality::visit_expr(body, v));
        // A named handler's body takes its handle.
        let scoped = h.as_name.is_some() || r.effect(eff).is_cap;
        let bparams: Vec<(Option<NodeId>, IrType)> = if scoped { vec![(h.as_name.as_ref().map(|(id, _, _)| *id), IrType::Erased)] } else { vec![] };
        let (bf, bcaps) = self.lift(cx, FnKind::HandlerBody, &format!("{}.body", suffix), &caps, bparams, body_ty.clone(), body.span, |s, c, _, _| s.tail(c, body));
        // `finally`: `fn(captures [, state]) -> Unit`.
        let finally = h.finally.as_ref().map(|fin| {
            let caps = self.captures_of(cx, &|v| crate::totality::visit_expr(&fin.body, v));
            let mut params = Vec::new();
            if let (Some((id, _, _)), Some(st)) = (&h.state, &state_ty) {
                params.push((Some(*id), st.clone()));
            }
            let (f, fc) = self.lift(cx, FnKind::HandlerFinally, &format!("{}.finally", suffix), &caps, params, IrType::Unit, fin.span, |s, c, _, _| {
                let mut b = Vec::new();
                s.atom(c, &fin.body, &mut b);
                wrap(b, IrExpr::Atom(Atom::Unit))
            });
            Closure { func: f, captures: fc }
        });
        // Return clause.
        let ret = h.ret.as_ref().map(|(p, rb)| {
            let caps = self.captures_of(cx, &|v| crate::totality::visit_expr(rb, v));
            let mut params = vec![(None, body_ty.clone())];
            if let (Some((id, _, _)), Some(st)) = (&h.state, &state_ty) {
                params.push((Some(*id), st.clone()));
            }
            let bsty = body_sty.clone();
            let (f, fc) = self.lift(cx, FnKind::HandlerReturn, &format!("{}.return", suffix), &caps, params, result_ty.clone(), rb.span, move |s, c, ps, _| {
                let v = ps[0];
                s.compile_match(c, v, bsty, vec![(p, None, ArmBody::Expr(rb))])
            });
            Closure { func: f, captures: fc }
        });
        // Operation clauses, in operation order.
        let mut clauses = Vec::new();
        for (oi, o) in r.effect(eff).ops.iter().enumerate() {
            let Some(c) = h.clauses.iter().find(|c| r.clause_op.get(&c.resume_id) == Some(o)) else { continue };
            let caps = self.captures_of(cx, &|v| crate::totality::visit_expr(&c.body, v));
            let mut params: Vec<(Option<NodeId>, IrType)> = Vec::new();
            let mut psty: Vec<Ty> = Vec::new();
            for p in &c.params {
                let st = self.t.pat_types.get(&p.id).map(|t| self.conc(cx, t)).unwrap_or(Ty::Error);
                params.push((None, self.ir(&st)));
                psty.push(st);
            }
            let mut kty = match self.t.binder_types.get(&c.resume_id).map(|t| self.cty(cx, t)) {
                Some(IrType::Fn(ps, rt)) => IrType::Cont(ps, rt),
                _ => IrType::Cont(vec![IrType::Erased], Box::new(result_ty.clone())),
            };
            // The surface `resume(v)` takes only the result; in Core IR the
            // continuation also takes the clause's final state.
            if let (IrType::Cont(ps, _), Some(st)) = (&mut kty, &state_ty) {
                ps.push(st.clone());
            }
            params.push((Some(c.resume_id), kty));
            if let Some(st) = &state_ty {
                params.push((Some(c.state_id), st.clone()));
            }
            let resume = resume_kind(&c.body);
            let opname = r.op(*o).name.clone();
            let has_state = state_ty.is_some();
            let (f, fc) = self.lift(cx, FnKind::HandlerClause, &format!("{}.{}", suffix, opname), &caps, params, result_ty.clone(), c.span, move |s, lc, ps, _| {
                // State assigned only by the clause's own top-level
                // statements stays SSA (rebound); assigned anywhere deeper
                // (a branch, a loop) it is a mutable slot.
                if has_state && state_assigned_nested(&c.body, c.state_id, s.r) {
                    lc.vars.insert(c.state_id);
                }
                s.bind_params_then(lc, &c.params, ps, psty, ArmBody::Expr(&c.body))
            });
            clauses.push(OpClause { op: oi as u32, handler: Closure { func: f, captures: fc }, resume });
        }
        let effect_args: Vec<IrType> = info.effect_args.iter().map(|t| self.cty(cx, t)).collect();
        let handler = IrHandler { effect: self.effect_map[&eff], effect_args, scoped, finally, state, body: Closure { func: bf, captures: bcaps }, body_ty, ret, clauses, result_ty: result_ty.clone() };
        self.bind_rhs(cx, IrRhs::Handle(Box::new(handler)), result_ty, b)
    }

    pub(super) fn cell_handle(&self, cx: &FnCx, key: NodeId) -> Atom {
        match cx.env.get(&key) {
            Some(Bind::Local(l, _)) => Atom::Local(*l),
            _ => Atom::Unit,
        }
    }

    pub(super) fn escape(&mut self, cx: &mut FnCx, esc: &Escape, tag: i64, v: Atom, b: &mut Binds) {
        let h = self.cell_handle(cx, esc.key);
        self.bind_rhs(cx, IrRhs::Perform { effect: esc.effect, op: esc.op, args: vec![Atom::Int(tag), v], effect_args: vec![], target: Some(h) }, IrType::Erased, b);
    }

    /// Wrap a call `rhs` of expression `id` in its `Mask` / `Dup` evidence.
    pub(super) fn with_evidence(&self, cx: &FnCx, id: NodeId, rhs: IrRhs) -> IrRhs {
        let key = |s: &Self, l: &crate::types::EffectLabel| -> Option<EffectKey> {
            let effect = *s.effect_map.get(&l.effect)?;
            Some(EffectKey { effect, args: l.args.iter().map(|t| s.cty(cx, t)).collect() })
        };
        let mut out = rhs;
        if let Some(ms) = self.t.masks.get(&id) {
            for l in ms {
                if let Some(k) = key(self, l) {
                    out = IrRhs::Mask { label: k, body: Box::new(out) };
                }
            }
        }
        if let Some(ds) = self.t.dups.get(&id) {
            for l in ds {
                if let Some(k) = key(self, l) {
                    out = IrRhs::Dup { label: k, body: Box::new(out) };
                }
            }
        }
        out
    }

    /// Apply the evidence of call expression `id` to the call just bound
    /// as `res` (the last binding of `b`).
    pub(super) fn evidence_last(&self, cx: &FnCx, id: NodeId, res: &Atom, b: &mut Binds) {
        if !self.t.masks.contains_key(&id) && !self.t.dups.contains_key(&id) {
            return;
        }
        let Atom::Local(l) = res else { return };
        let Some(last) = b.iter_mut().rev().find(|(v, _, _)| v == l) else { return };
        if matches!(last.2, IrRhs::CallDirect { .. } | IrRhs::CallIndirect { .. } | IrRhs::Perform { .. } | IrRhs::Handle(_) | IrRhs::Resume { .. }) {
            let rhs = std::mem::replace(&mut last.2, IrRhs::Atom(Atom::Unit));
            last.2 = self.with_evidence(cx, id, rhs);
        }
    }

    /// The std `Throw` effect.
    fn throw_effect(&self) -> Option<EffectIdx> {
        let r = self.r;
        let id = r.effects.iter().find(|ef| ef.name == "Throw" && r.modules[ef.module].is_std()).map(|ef| ef.id)?;
        self.effect_map.get(&id).copied()
    }

    /// Run `inner` under one handler per witness `t`, each converting
    /// `Throw[t].throw(err)` to `Throw[Error].throw(to_error(err))`.
    #[allow(clippy::type_complexity)]
    pub(super) fn throw_boundary(&mut self, cx: &mut FnCx, ws: Vec<Ty>, caps: Vec<NodeId>, ret: IrType, span: Span, inner: Box<dyn FnOnce(&mut Lowerer<'r>, &mut FnCx) -> IrExpr + 'r>) -> IrExpr {
        let r = self.r;
        let (Some(t), Some(throw), Some(tr), Some(err_tid)) = (ws.first().cloned(), self.throw_effect(), r.trait_named("ToError"), self.std_tid("Error")) else {
            return inner(self, cx);
        };
        let rest = ws[1..].to_vec();
        let (caps2, ret2) = (caps.clone(), ret.clone());
        let (bf, bcaps) = self.lift(cx, FnKind::HandlerBody, "throw.body", &caps, vec![], ret.clone(), span, move |s, c, _, _| s.throw_boundary(c, rest, caps2, ret2, span, inner));
        let tt = self.ir(&t);
        let err = Ty::Con(TyCon::Adt(err_tid), vec![]);
        let err_ir = self.ir(&err);
        let kty = IrType::Cont(vec![IrType::Erased], Box::new(ret.clone()));
        let (tt2, ret3) = (tt.clone(), ret.clone());
        let (cf, ccaps) = self.lift(cx, FnKind::HandlerClause, "throw.convert", &[], vec![(None, tt.clone()), (None, kty)], ret.clone(), span, move |s, c, ps, _| {
            let mut b = Vec::new();
            let fty = Ty::Fn(vec![t], Box::new(err), Box::new(Ty::RowEmpty));
            let rhs = s.method_call(c, tr, 0, &fty, vec![Atom::Local(ps[0])], vec![tt2]);
            let e2 = s.bind_rhs(c, rhs, err_ir.clone(), &mut b);
            let res = s.bind_rhs(c, IrRhs::Perform { effect: throw, op: 0, args: vec![e2], effect_args: vec![err_ir], target: None }, ret3, &mut b);
            wrap(b, IrExpr::Atom(res))
        });
        let h = IrHandler {
            effect: throw,
            effect_args: vec![tt],
            state: None,
            scoped: false,
            body: Closure { func: bf, captures: bcaps },
            body_ty: ret.clone(),
            ret: None,
            clauses: vec![OpClause { op: 0, handler: Closure { func: cf, captures: ccaps }, resume: ResumeKind::Never }],
            finally: None,
            result_ty: ret.clone(),
        };
        let l = cx.fresh();
        IrExpr::Let { var: l, ty: ret, rhs: IrRhs::Handle(Box::new(h)), body: Box::new(IrExpr::Atom(Atom::Local(l))) }
    }

    fn synth_key(&mut self) -> NodeId {
        self.next_synth += 1;
        NodeId(u32::MAX - self.next_synth)
    }

    /// Fable Twist B: `with [pat <-] f(args); rest` where `var`s declared
    /// outside cross into `rest`, or `break` / `continue` / `return` leave
    /// it. A scoped handler of a synthetic effect (`get_i` / `set_i` per
    /// var, an abortive `escape`) holds the vars as its state while `f`
    /// runs the continuation; afterwards the vars are written back and the
    /// escape (if any) is replayed here.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_crossing(&mut self, cx: &mut FnCx, blk: &'r Block, i: usize, expr: &'r Expr, pat: Option<&'r Pat>, wc: &crate::resolve::WithCrossing, b: &mut Binds) -> Atom {
        let (callee, args): (&'r Expr, Vec<&'r Expr>) = match &expr.kind {
            ExprKind::Call(f, a) => (f, a.iter().collect()),
            _ => (expr, vec![]),
        };
        let (lam_sty, ret_ty) = match self.t.with_info.get(&expr.id) {
            Some((l, rt)) => (self.conc(cx, l), self.cty(cx, rt)),
            None => (Ty::Error, IrType::Erased),
        };
        let lam_ty = self.ir(&lam_sty);
        let lam_ret = match &lam_ty {
            IrType::Fn(_, rt) => (**rt).clone(),
            _ => IrType::Erased,
        };
        // The synthetic effect.
        let var_tys: Vec<IrType> = wc.vars.iter().map(|v| match cx.env.get(v) {
            Some(Bind::Local(_, t)) | Some(Bind::Cell { ty: t, .. }) => t.clone(),
            _ => self.binder_ty(cx, *v),
        }).collect();
        let n = wc.vars.len() as u32;
        let effect = EffectIdx(self.prog.effects.len() as u32);
        let mut ops = Vec::new();
        for (j, t) in var_tys.iter().enumerate() {
            ops.push(OpDef { name: format!("get_{}", j), params: vec![], ret: t.clone(), multi: false });
            ops.push(OpDef { name: format!("set_{}", j), params: vec![t.clone()], ret: IrType::Unit, multi: false });
        }
        ops.push(OpDef { name: "escape".into(), params: vec![IrType::Int, IrType::Erased], ret: IrType::Erased, multi: false });
        let ename = format!("{}#with", cx.name);
        self.prog.effects.push(EffectDef { id: effect, name: ename, params: vec![], ops, host: false, cap: true });
        let st_ty = IrType::Tuple(var_tys.clone());
        let res_ty = IrType::Tuple(vec![IrType::Int, IrType::Erased, st_ty.clone()]);
        // Initial state: the vars' current values; explicit arguments next.
        let init: Vec<Atom> = wc.vars.iter().map(|v| self.read_binder(cx, *v, b)).collect();
        let init = self.bind_rhs(cx, IrRhs::Tuple(init), st_ty.clone(), b);
        let mut arg_keys = Vec::new();
        let mut arg_tys = Vec::new();
        for a in &args {
            let at = self.atom(cx, a, b);
            let ty = self.ety(cx, a);
            let l = self.as_local(cx, at, ty.clone(), b);
            let k = self.synth_key();
            cx.env.insert(k, Bind::Local(l, ty.clone()));
            arg_keys.push(k);
            arg_tys.push(ty);
        }
        let mut caps = self.captures_of(cx, &|f| {
            crate::totality::visit_expr(callee, f);
            for s in &blk.stmts[i + 1..] {
                visit_stmt(s, f);
            }
            if let Some(t) = &blk.tail {
                crate::totality::visit_expr(t, f);
            }
        });
        caps.retain(|c| !wc.vars.contains(c));
        let rest_caps = caps.clone();
        caps.extend(arg_keys.iter().copied());
        let hkey = self.synth_key();
        let crossing = wc.vars.clone();
        let var_tys2 = var_tys.clone();
        let (pat_ty, lam_params) = match &lam_sty {
            Ty::Fn(ps, ..) if pat.is_some() => {
                let pt = ps.first().cloned().unwrap_or(Ty::Error);
                let it = self.ir(&pt);
                (pt, vec![(None, it)])
            }
            _ => (Ty::Error, vec![]),
        };
        let span = expr.span;
        let ret_ty2 = ret_ty.clone();
        // Body thunk: build the continuation closure and make the call.
        let (bf, bcaps) = self.lift(cx, FnKind::HandlerBody, "with.body", &caps, vec![(Some(hkey), IrType::Erased)], ret_ty.clone(), span, move |s, c, _, _| {
            let mut bb = Vec::new();
            let mut kcaps = rest_caps.clone();
            kcaps.push(hkey);
            let (kf, kc) = s.lift(c, FnKind::Lambda, "with", &kcaps, lam_params, lam_ret, span, move |s2, k, ps, _| {
                for (j, v) in crossing.iter().enumerate() {
                    k.env.insert(*v, Bind::Cell { key: hkey, effect, get: 2 * j as u32, set: 2 * j as u32 + 1, ty: var_tys2[j].clone() });
                    k.cell_keys.push(*v);
                }
                k.escape = Some(Escape { key: hkey, effect, op: 2 * n });
                match pat {
                    Some(p) => s2.compile_match(k, ps[0], pat_ty, vec![(p, None, ArmBody::Rest(blk, i + 1))]),
                    None => s2.block_tail(k, blk, i + 1),
                }
            });
            let clo = s.bind_rhs(c, IrRhs::MakeClosure { func: kf, captures: kc }, lam_ty.clone(), &mut bb);
            let mut atoms: Vec<Atom> = arg_keys.iter().map(|k| s.cell_handle(c, *k)).collect();
            atoms.push(clo);
            let mut tys = arg_tys.clone();
            tys.push(lam_ty);
            let res = s.call_resolved(c, callee, atoms, tys, ret_ty2, span, &mut bb);
            s.evidence_last(c, expr.id, &res, &mut bb);
            wrap(bb, IrExpr::Atom(res))
        });
        // Clauses: fn(captures, op args..., k, state) -> result.
        let kty = IrType::Cont(vec![IrType::Erased, st_ty.clone()], Box::new(res_ty.clone()));
        let mut clauses = Vec::new();
        for j in 0..n {
            let (st, rt, kt) = (st_ty.clone(), res_ty.clone(), kty.clone());
            let (gf, _) = self.lift(cx, FnKind::HandlerClause, &format!("with.get_{}", j), &[], vec![(None, kt.clone()), (None, st.clone())], rt.clone(), span, move |s, c, ps, _| {
                let mut bb = Vec::new();
                let x = s.bind_rhs(c, IrRhs::FieldGet { base: Atom::Local(ps[1]), field: Field::Index(j) }, IrType::Erased, &mut bb);
                let r2 = s.bind_rhs(c, IrRhs::Resume { k: Atom::Local(ps[0]), args: vec![x, Atom::Local(ps[1])] }, rt, &mut bb);
                wrap(bb, IrExpr::Atom(r2))
            });
            clauses.push(OpClause { op: 2 * j, handler: Closure { func: gf, captures: vec![] }, resume: ResumeKind::Tail });
            let (st, rt, nv) = (st_ty.clone(), res_ty.clone(), n);
            let (sf, _) = self.lift(cx, FnKind::HandlerClause, &format!("with.set_{}", j), &[], vec![(None, IrType::Erased), (None, kt), (None, st.clone())], rt.clone(), span, move |s, c, ps, _| {
                let mut bb = Vec::new();
                let mut items = Vec::new();
                for q in 0..nv {
                    if q == j {
                        items.push(Atom::Local(ps[0]));
                    } else {
                        items.push(s.bind_rhs(c, IrRhs::FieldGet { base: Atom::Local(ps[2]), field: Field::Index(q) }, IrType::Erased, &mut bb));
                    }
                }
                let ns = s.bind_rhs(c, IrRhs::Tuple(items), st, &mut bb);
                let r2 = s.bind_rhs(c, IrRhs::Resume { k: Atom::Local(ps[1]), args: vec![Atom::Unit, ns] }, rt, &mut bb);
                wrap(bb, IrExpr::Atom(r2))
            });
            clauses.push(OpClause { op: 2 * j + 1, handler: Closure { func: sf, captures: vec![] }, resume: ResumeKind::Tail });
        }
        let rt = res_ty.clone();
        let (ef, _) = self.lift(cx, FnKind::HandlerClause, "with.escape", &[], vec![(None, IrType::Int), (None, IrType::Erased), (None, kty), (None, st_ty.clone())], res_ty.clone(), span, move |s, c, ps, _| {
            let mut bb = Vec::new();
            let r2 = s.bind_rhs(c, IrRhs::Tuple(vec![Atom::Local(ps[0]), Atom::Local(ps[1]), Atom::Local(ps[3])]), rt, &mut bb);
            wrap(bb, IrExpr::Atom(r2))
        });
        clauses.push(OpClause { op: 2 * n, handler: Closure { func: ef, captures: vec![] }, resume: ResumeKind::Never });
        let rt = res_ty.clone();
        let (rf, _) = self.lift(cx, FnKind::HandlerReturn, "with.return", &[], vec![(None, ret_ty.clone()), (None, st_ty.clone())], res_ty.clone(), span, move |s, c, ps, _| {
            let mut bb = Vec::new();
            let r2 = s.bind_rhs(c, IrRhs::Tuple(vec![Atom::Int(0), Atom::Local(ps[0]), Atom::Local(ps[1])]), rt, &mut bb);
            wrap(bb, IrExpr::Atom(r2))
        });
        let h = IrHandler {
            effect,
            effect_args: vec![],
            state: Some((st_ty.clone(), init)),
            scoped: true,
            body: Closure { func: bf, captures: bcaps },
            body_ty: ret_ty.clone(),
            ret: Some(Closure { func: rf, captures: vec![] }),
            clauses,
            finally: None,
            result_ty: res_ty.clone(),
        };
        let out = self.bind_rhs(cx, IrRhs::Handle(Box::new(h)), res_ty, b);
        // Write the vars back.
        let st = self.bind_rhs(cx, IrRhs::FieldGet { base: out.clone(), field: Field::Index(2) }, st_ty, b);
        for (j, v) in wc.vars.iter().enumerate() {
            let x = self.bind_rhs(cx, IrRhs::FieldGet { base: st.clone(), field: Field::Index(j as u32) }, var_tys[j].clone(), b);
            self.write_binder(cx, *v, x, b);
        }
        let val = self.bind_rhs(cx, IrRhs::FieldGet { base: out.clone(), field: Field::Index(1) }, ret_ty.clone(), b);
        if !(wc.breaks || wc.continues || wc.returns) {
            return val;
        }
        let tag = self.bind_rhs(cx, IrRhs::FieldGet { base: out, field: Field::Index(0) }, IrType::Int, b);
        let mut arms = Vec::new();
        for (t, want) in [(1i64, wc.returns), (2, wc.breaks), (3, wc.continues)] {
            if !want {
                continue;
            }
            let mut ab = Vec::new();
            match t {
                1 => self.emit_return(cx, val.clone(), &mut ab),
                _ => self.emit_loop_exit(cx, t == 2, &mut ab),
            }
            arms.push(SwitchArm { pat: SwitchPat::Int(t), bindings: vec![], body: wrap(ab, IrExpr::Atom(val.clone())) });
        }
        let sw = IrExpr::Switch { scrut: tag, ty: IrType::Int, arms, default: Some(Box::new(IrExpr::Atom(val))) };
        self.bind_expr(cx, sw, ret_ty, b)
    }

    /// `resume` used as a value: a closure that resumes the continuation
    /// (passing the clause's current state along, as `resume(v)` does).
    pub(super) fn resume_value(&mut self, cx: &mut FnCx, e: &'r Expr, k: NodeId, b: &mut Binds) -> Atom {
        let fty = self.ety(cx, e);
        let (ptys, ret) = match &fty {
            IrType::Fn(ps, rt) => (ps.clone(), (**rt).clone()),
            _ => (vec![IrType::Erased], IrType::Erased),
        };
        let st = self.resume_state.get(&k).copied();
        let mut caps = vec![k];
        caps.extend(st);
        let params: Vec<(Option<NodeId>, IrType)> = ptys.iter().map(|t| (None, t.clone())).collect();
        let (f, fc) = self.lift(cx, FnKind::Lambda, "resume", &caps, params, ret.clone(), e.span, move |s, c, ps, _| {
            let mut bb = Vec::new();
            let mut args: Vec<Atom> = ps.iter().map(|l| Atom::Local(*l)).collect();
            if args.is_empty() {
                args.push(Atom::Unit);
            }
            let kv = s.cell_handle(c, k);
            if let Some(st) = st {
                args.push(s.cell_handle(c, st));
            }
            let r = s.bind_rhs(c, IrRhs::Resume { k: kv, args }, ret, &mut bb);
            wrap(bb, IrExpr::Atom(r))
        });
        self.bind_rhs(cx, IrRhs::MakeClosure { func: f, captures: fc }, fty, b)
    }
}

/// How an operation clause uses `resume` (syntactic and conservative).
fn resume_kind(body: &Expr) -> ResumeKind {
    let (max, stored) = resume_count(body);
    if stored || max > 1 {
        return ResumeKind::Many;
    }
    if max == 0 {
        return ResumeKind::Never;
    }
    if resume_tail(body) {
        ResumeKind::Tail
    } else {
        ResumeKind::Once
    }
}

/// (maximum resumes along any path, continuation used inside a lambda).
fn resume_count(e: &Expr) -> (usize, bool) {
    let mut stored = false;
    let n = rc_expr(e, &mut stored);
    (n, stored)
}

/// Most resumes along any path through `e` (review S6: every
/// sub-expression is walked structurally, so a `resume` inside a call
/// argument, a `with` block or a lambda is seen and classified).
fn rc_expr(e: &Expr, stored: &mut bool) -> usize {
    match &e.kind {
        ExprKind::Resume(args) => 1 + args.iter().map(|a| rc_expr(a, stored)).sum::<usize>(),
        // `resume` as a first-class value may be called any number of times.
        ExprKind::Var(p) if p.qual.is_empty() && p.name == "resume" => {
            *stored = true;
            0
        }
        // A closure that uses the continuation may be called any number of
        // times (or kept): multi-shot, wherever the closure appears.
        ExprKind::Lambda(_, b) => {
            if rc_block(b, stored) > 0 {
                *stored = true;
            }
            0
        }
        ExprKind::If(c, t, els) => rc_expr(c, stored) + rc_block(t, stored).max(els.as_ref().map(|x| rc_expr(x, stored)).unwrap_or(0)),
        // Guards run in order until one succeeds, so a path through arm `i`
        // may have run the guards of every earlier arm too.
        ExprKind::Match(s, arms) => {
            let mut guards = 0;
            let mut best = 0;
            for a in arms {
                if let Some(g) = &a.guard {
                    guards += rc_expr(g, stored);
                }
                best = best.max(guards + rc_expr(&a.body, stored));
            }
            rc_expr(s, stored) + best.max(guards)
        }
        ExprKind::Block(b) => rc_block(b, stored),
        // Inside a nested handler, code may be re-entered through that
        // handler's continuations: any use there counts as multi-shot.
        ExprKind::Handle(..) => {
            let mut inner = 0;
            crate::totality::for_each_child(e, &mut |c| {
                inner += match c {
                    crate::totality::Child::Expr(x) => rc_expr(x, stored),
                    crate::totality::Child::Block(b) => rc_block(b, stored),
                }
            });
            if inner > 0 {
                *stored = true;
            }
            0
        }
        // Everything else evaluates its children once, in order.
        _ => {
            let mut n = 0;
            crate::totality::for_each_child(e, &mut |c| {
                n += match c {
                    crate::totality::Child::Expr(x) => rc_expr(x, stored),
                    crate::totality::Child::Block(b) => rc_block(b, stored),
                }
            });
            n
        }
    }
}

fn rc_block(b: &Block, stored: &mut bool) -> usize {
    let mut n = 0;
    for (i, s) in b.stmts.iter().enumerate() {
        n += match s {
            Stmt::Let { value, .. } | Stmt::Var { value, .. } => rc_expr(value, stored),
            Stmt::Assign { target, value, .. } => {
                target
                    .segs
                    .iter()
                    .filter_map(|seg| match seg {
                        PlaceSeg::Index(i) => Some(rc_expr(i, stored)),
                        PlaceSeg::Field(..) => None,
                    })
                    .sum::<usize>()
                    + rc_expr(value, stored)
            }
            Stmt::With { expr, .. } => {
                // The rest of the block becomes a lambda handed to `expr`,
                // which may call it any number of times (or keep it): a
                // `resume` in there is a captured continuation (A6).
                let rest = Block { stmts: b.stmts[i + 1..].to_vec(), tail: b.tail.clone(), span: b.span };
                let inner = rc_expr(expr, stored);
                if rc_block(&rest, stored) > 0 {
                    *stored = true;
                }
                return n + inner;
            }
            Stmt::Expr(x) => rc_expr(x, stored),
            Stmt::Fn(f) => {
                if rc_block(&f.body, stored) > 0 {
                    *stored = true;
                }
                0
            }
        };
    }
    n + b.tail.as_ref().map(|t| rc_expr(t, stored)).unwrap_or(0)
}

fn resume_tail(e: &Expr) -> bool {
    let none = |x: &Expr| resume_count(x) == (0, false);
    match &e.kind {
        ExprKind::Resume(args) => args.iter().all(none),
        ExprKind::Block(b) => {
            let stmts_free = b.stmts.iter().all(|s| {
                let mut st = false;
                let blk = Block { stmts: vec![s.clone()], tail: None, span: Span::DUMMY };
                rc_block(&blk, &mut st) == 0 && !st
            });
            stmts_free && b.tail.as_ref().map(|t| resume_tail(t)).unwrap_or(false)
        }
        ExprKind::If(c, t, Some(els)) => none(c) && t.stmts.is_empty() && t.tail.as_ref().map(|x| resume_tail(x)).unwrap_or(false) && resume_tail(els),
        ExprKind::Match(s, arms) => none(s) && arms.iter().all(|a| a.guard.as_ref().map(|g| none(g)).unwrap_or(true) && resume_tail(&a.body)),
        _ => false,
    }
}

/// Is handler state `st` assigned anywhere but a top-level statement of
/// clause body `body`?
fn state_assigned_nested(body: &Expr, st: NodeId, r: &Resolved) -> bool {
    let assigns = |b: &Block| b.stmts.iter().any(|s| matches!(s, Stmt::Assign { target, .. } if r.res.get(&target.id) == Some(&Res::Local(RLocal(st)))));
    let top: Option<&Block> = match &body.kind {
        ExprKind::Block(b) => Some(b),
        _ => None,
    };
    let mut found = false;
    crate::totality::visit_expr(body, &mut |x: &Expr| {
        if let ExprKind::Block(b) | ExprKind::If(_, b, _) | ExprKind::Lambda(_, b) | ExprKind::For { body: b, .. } | ExprKind::While { body: b, .. } = &x.kind {
            if !top.is_some_and(|t| std::ptr::eq(t, b)) && assigns(b) {
                found = true;
            }
        }
    });
    found
}
