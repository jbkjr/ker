//! Effect handlers: `handle` lowering and clause closure conversion,
//! `resume` classification, handler state, `Throw` boundaries and `with`
//! crossings (scoped cell and escape handlers).

use super::*;
use super::expr::visit_stmt;
use super::mono::LabelSite;
use super::matching::ArmBody;
use super::mono::handle_ty;

/// What a `Throw` conversion ([`Lowerer::convert_throw`]) throws on.
#[derive(Clone, Copy)]
pub(super) enum ThrowAs {
    /// `Throw[Error]`, by the thrown value's `ToError`.
    Error,
    /// `Throw[String]`, the thrown value's `Display`, or its `Show` without
    /// one (`main`'s uncaught errors).
    Text,
}

impl<'r> Lowerer<'r> {
    // -----------------------------------------------------------------------
    // Handlers

    pub(super) fn handle(&mut self, cx: &mut FnCx, e: &'r Expr, body: &'r Expr, h: &'r Handler, b: &mut Binds) -> Atom {
        let r = self.r;
        let Some(info) = self.t.handlers.get(&e.id) else { return self.missing(cx, "the type of a handler") };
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
        if info.effect.is_none() && h.finally.is_none() {
            // No operation clauses and no `finally`: run the body, then the return clause.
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
        }
        let n = self.child_name(&cx.name, "handle");
        let suffix = n.rsplit('#').next().unwrap_or("handle").to_string();
        // Body thunk.
        let caps = self.captures_of(cx, &|v| crate::totality::visit_expr(body, v));
        // A named handler's body takes its handle.
        let scoped = h.as_name.is_some() || info.effect.is_some_and(|eff| r.effect(eff).is_cap);
        let ir_effect = match info.effect {
            Some(eff) => self.effect_map[&eff],
            None => {
                // `finally`-only handler (no operation clauses): install a synthetic 0-op
                // effect prompt so normal return, abortive unwinds, and traps all run `finally`.
                let id = EffectIdx(self.prog.effects.len() as u32);
                self.prog.effects.push(EffectDef { id, name: format!("{}#finally", n), params: vec![], ops: vec![], host: false, cap: false, is_std: false });
                id
            }
        };
        let bparams: Vec<(Option<NodeId>, IrType)> = if scoped { vec![(h.as_name.as_ref().map(|(id, _, _)| *id), IrType::Cap(ir_effect))] } else { vec![] };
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
        let effect_args = match info.effect {
            Some(eff) => {
                for (oi, o) in r.effect(eff).ops.iter().enumerate() {
                    let Some(c) = h.clauses.iter().find(|c| r.clause_op.get(&c.resume_id) == Some(o)) else { continue };
                    let caps = self.captures_of(cx, &|v| crate::totality::visit_expr(&c.body, v));
                    let mut params: Vec<(Option<NodeId>, IrType)> = Vec::new();
                    let mut psty: Vec<Ty> = Vec::new();
                    for p in &c.params {
                        let st = match self.t.pat_types.get(&p.id) {
                            Some(t) => self.conc(cx, t),
                            None => {
                                self.internal_error(cx, format!("no type recorded for a parameter of clause `{}`", r.op(*o).name));
                                Ty::Error
                            }
                        };
                        params.push((None, self.ir(&st)));
                        psty.push(st);
                    }
                    let rty = self.binder_ty(cx, c.resume_id);
                    let (kps, kret) = self.resume_parts(cx, rty);
                    let mut kty = IrType::Cont(kps, Box::new(kret));
                    // The surface `resume(v)` takes only the result; in Core IR the
                    // continuation also takes the clause's final state.
                    if let (IrType::Cont(ps, _), Some(st)) = (&mut kty, &state_ty) {
                        ps.push(st.clone());
                    }
                    params.push((Some(c.resume_id), kty));
                    if let Some(st) = &state_ty {
                        params.push((Some(c.state_id), st.clone()));
                    }
                    let opname = r.op(*o).name.clone();
                    let (f, fc) = self.lift(cx, FnKind::HandlerClause, &format!("{}.{}", suffix, opname), &caps, params, result_ty.clone(), c.span, move |s, lc, ps, _| {
                        // State assigned only by the clause's own top-level
                        // statements stays SSA (rebound); assigned anywhere deeper
                        // (a branch, a loop) it is a mutable slot.
                        if h.state.is_some() && state_assigned_nested(&c.body, c.state_id, s.r) {
                            lc.vars.insert(c.state_id);
                        }
                        s.bind_params_then(lc, &c.params, ps, psty, ArmBody::Expr(&c.body))
                    });
                    clauses.push(OpClause { op: oi as u32, handler: Closure { func: f, captures: fc } });
                }
                self.label_args(cx, eff, &info.effect_args, if scoped { LabelSite::Named } else { LabelSite::Handle }, e.span)
            }
            None => vec![],
        };
        let handler = IrHandler { effect: ir_effect, effect_args, scoped, finally, state, body: Closure { func: bf, captures: bcaps }, body_ty, ret, clauses, result_ty: result_ty.clone() };
        self.bind_rhs(cx, IrRhs::Handle(Box::new(handler)), result_ty, b)
    }

    pub(super) fn cell_handle(&mut self, cx: &FnCx, key: NodeId) -> Atom {
        match cx.env.get(&key) {
            Some(Bind::Local(l, _)) => Atom::Local(*l),
            _ => self.missing(cx, "the handler that holds a captured variable"),
        }
    }

    pub(super) fn escape(&mut self, cx: &mut FnCx, esc: &Escape, op: u32, args: Vec<Atom>, ty: IrType, span: Span, b: &mut Binds) -> Atom {
        let h = self.cell_handle(cx, esc.key);
        self.bind_rhs(cx, IrRhs::Perform { effect: esc.effect, op, args, effect_args: vec![], target: Some(h) }, IrType::Unit, b);
        self.bind_expr(cx, IrExpr::Trap { message: "unreachable escape".into(), source: cx.source, span }, ty, b)
    }

    /// Wrap a call `rhs` of expression `id` in its monomorphized row-coercion
    /// evidence (`Mask` / `Reindex`).
    ///
    /// Routing rule (applied identically by the evaluator and native backend):
    /// For each concrete ambient `EffectKey` `K`, let `amb_K` be the ambient
    /// prefix slots matching `K` (innermost first), shifted by `conv_shift`
    /// if `throw_convert_at` wraps `rhs` in boundary `Throw[t] -> Throw[Error]`
    /// converter handlers matching `K`. Let `callee_K` be the callee prefix
    /// slots matching `K` (innermost first), with `p = callee_K.len()`.
    /// A perform of `K` at callee depth `d` routes to ambient depth:
    /// - `map[d]` when `d < p`
    /// - `tail_base + (d - p)` when `d >= p`
    /// Identity coercions emit nothing; plain shifts `map == [0..b], tail_base == b + 1`
    /// specialize to `IrRhs::Mask { label: K, behind: b }`, and all other
    /// coercions emit `IrRhs::Reindex { label: K, map, tail_base }`.
    pub(super) fn with_evidence(&mut self, cx: &FnCx, id: NodeId, ws: &[Ty], rhs: IrRhs, span: Span) -> IrRhs {
        let key = |s: &mut Self, l: &crate::types::EffectLabel| -> Option<EffectKey> {
            // Scoped/instanced handlers (`E@s`) dispatch by handle, never via
            // ambient evidence skip-depths.
            if l.instance.is_some() {
                return None;
            }
            let effect = *s.effect_map.get(&l.effect)?;
            Some(EffectKey { effect, args: s.label_args(cx, l.effect, &l.args, LabelSite::Call, span) })
        };
        let t = self.t;
        let Some(coercions) = t.coercions.get(&id) else { return rhs };
        let conv_keys: Vec<EffectKey> = match self.throw_effect() {
            Some(effect) => ws.iter().map(|t| EffectKey { effect, args: self.throw_label_args(cx, t, false, span) }).collect(),
            None => Vec::new(),
        };
        let mut out = rhs;
        for c in coercions.iter().rev() {
            let amb_keys: Vec<Option<EffectKey>> = c.amb.iter().map(|l| key(self, l)).collect();
            let callee_keys: Vec<(Option<EffectKey>, &crate::types::CoercionTarget)> =
                c.callee.iter().map(|(l, t)| (key(self, l), t)).collect();
            let mut distinct: Vec<EffectKey> = Vec::new();
            for k in amb_keys.iter().chain(callee_keys.iter().map(|(k, _)| k)).flatten() {
                if !distinct.contains(k) {
                    distinct.push(k.clone());
                }
            }
            for k in distinct.into_iter().rev() {
                let conv_shift = conv_keys.iter().filter(|ck| **ck == k).count() as u32;
                let mut amb_depth = vec![0u32; amb_keys.len()];
                let mut total_amb_k = 0u32;
                for (j, ak) in amb_keys.iter().enumerate() {
                    amb_depth[j] = total_amb_k;
                    if ak.as_ref() == Some(&k) {
                        total_amb_k += 1;
                    }
                }
                let mut map: Vec<u32> = Vec::new();
                let mut conv_seen = 0u32;
                for (ck, target) in &callee_keys {
                    if ck.as_ref() != Some(&k) {
                        continue;
                    }
                    let d = match **target {
                        crate::types::CoercionTarget::Amb(j) => conv_shift + amb_depth[j],
                        crate::types::CoercionTarget::Converted(ej) => {
                            if conv_shift == 0 {
                                amb_depth[ej]
                            } else {
                                let slot = conv_seen.min(conv_shift - 1);
                                conv_seen += 1;
                                slot
                            }
                        }
                    };
                    map.push(d);
                }
                let tail_base = conv_shift + total_amb_k;
                let map_is_ident = map.iter().enumerate().all(|(i, &d)| d as usize == i);
                if (!c.has_tail && (map.is_empty() || map_is_ident))
                    || (c.has_tail && map_is_ident && tail_base == map.len() as u32)
                {
                    continue;
                }
                if map_is_ident && tail_base == map.len() as u32 + 1 {
                    out = IrRhs::Mask { label: k, behind: map.len() as u32, body: Box::new(out) };
                } else {
                    out = IrRhs::Reindex { label: k, map, tail_base, body: Box::new(out) };
                }
            }
        }
        out
    }

    /// Concrete `Throw[t]` types converted via `ToError[t]` at call site `id`.
    pub(super) fn throw_conversions_for(&self, cx: &FnCx, id: NodeId) -> Vec<Ty> {
        let Some(ws) = self.t.throw_conversions.get(&id) else { return Vec::new() };
        let err_ty = self.std_tid("Error").map(|tid| Ty::Con(TyCon::Adt(tid), vec![]));
        ws.iter()
            .map(|t| self.conc(cx, t))
            .filter(|t| !matches!(t, Ty::Error) && err_ty.as_ref() != Some(t))
            .collect()
    }

    /// Apply the evidence and per-call `ToError` conversions of
    /// call expression `id` to the call just bound as `res` in `b`.
    pub(super) fn evidence_last(&mut self, cx: &mut FnCx, id: NodeId, res: &Atom, span: Span, b: &mut Binds) {
        let ws = self.throw_conversions_for(cx, id);
        self.apply_evidence_and_throws(cx, id, ws, res, span, b);
    }

    /// Apply the evidence of call `id` and explicit `Throw[t] -> Throw[Error]`
    /// conversions `ws` to the call binding `res` in `b`.
    pub(super) fn apply_evidence_and_throws(&mut self, cx: &mut FnCx, id: NodeId, ws: Vec<Ty>, res: &Atom, span: Span, b: &mut Binds) {
        let has_ev = self.t.coercions.contains_key(&id);
        if !has_ev && ws.is_empty() {
            return;
        }
        let pos = match res {
            Atom::Local(l) => b.iter().rposition(|(v, _, _)| v == l),
            _ => None,
        };
        let call = pos.filter(|&p| matches!(b[p].2, IrRhs::CallDirect { .. } | IrRhs::CallIndirect { .. } | IrRhs::Perform { .. } | IrRhs::Handle(_) | IrRhs::Resume { .. }));
        let Some(pos) = call else {
            // Evidence that reorders nothing and no conversion need no call.
            // A call whose lowering applied them to the calls it makes itself
            // (`fs::open_read_dir`, `device::compile`) is done. Anything else
            // would drop them.
            let identity = ws.is_empty() && matches!(self.with_evidence(cx, id, &ws, IrRhs::Atom(Atom::Unit), span), IrRhs::Atom(Atom::Unit));
            if !identity && !cx.ev_applied.contains(&id) {
                self.internal_error(cx, "a call with effect evidence or a `Throw` conversion lowered to no call to apply them to".into());
            }
            return;
        };
        cx.ev_applied.insert(id);
        if has_ev {
            let rhs = std::mem::replace(&mut b[pos].2, IrRhs::Atom(Atom::Unit));
            b[pos].2 = self.with_evidence(cx, id, &ws, rhs, span);
        }
        if !ws.is_empty() {
            self.throw_convert_at(cx, ws, pos, span, b);
        }
    }

    fn throw_convert_at(&mut self, cx: &mut FnCx, ws: Vec<Ty>, pos: usize, span: Span, b: &mut Binds) {
        let (l, ty, rhs) = std::mem::replace(&mut b[pos], (LocalId(0), IrType::Unit, IrRhs::Atom(Atom::Unit)));
        // Fast path: a direct `Throw[t].throw(err)` (with no evidence around
        // it) converts `err` inline and performs `Throw[Error]` directly.
        if let ([t], IrRhs::Perform { effect, op: 0, args, target: None, .. }) = (&ws[..], &rhs) {
            if Some(*effect) == self.throw_effect() && args.len() == 1 {
                let mut extra = Vec::new();
                let perform = self.convert_throw(cx, ThrowAs::Error, t, args[0].clone(), &mut extra);
                extra.push((l, ty, perform));
                b.splice(pos..=pos, extra);
                return;
            }
        }
        let mut locals = Vec::new();
        rhs_local_ids(&rhs, &mut locals);
        let mut caps = Vec::with_capacity(locals.len());
        for id in locals {
            let Some(lt) = cx.local_tys.get(&id).cloned() else {
                self.internal_error(cx, format!("missing type for local %{} during Throw conversion", id.0));
                b[pos] = (l, ty, rhs);
                return;
            };
            caps.push((id, lt));
        }
        let wrapped = self.throw_boundary(cx, &ws, ThrowAs::Error, caps, rhs, ty.clone(), span);
        b[pos] = (l, ty, wrapped);
    }

    /// The perform that throws `err`, of type `t`, on as `to` says; the
    /// conversion is bound in `b`.
    fn convert_throw(&mut self, cx: &mut FnCx, to: ThrowAs, t: &Ty, err: Atom, b: &mut Binds) -> IrRhs {
        let (Some(throw), Some(tr), Some(err_tid)) = (self.throw_effect(), self.r.trait_named("ToError"), self.std_tid("Error")) else {
            self.internal_error(cx, "a `Throw` conversion without the std `Throw`, `ToError` and `Error`".into());
            return IrRhs::Atom(Atom::Unit);
        };
        let (target, e) = match to {
            ThrowAs::Text => (IrType::String, self.display(cx, err, t, b)),
            ThrowAs::Error => {
                let error = Ty::Con(TyCon::Adt(err_tid), vec![]);
                let (tt, target) = (self.ir(t), self.ir(&error));
                let fty = Ty::Fn(vec![t.clone()], Box::new(error), Box::new(Ty::RowEmpty));
                let targs = self.lowered_method_args(cx, tr, t);
                let m = self.method_call(cx, tr, 0, &fty, &targs, vec![err], vec![tt]);
                (target.clone(), self.bind_rhs(cx, m, target, b))
            }
        };
        IrRhs::Perform { effect: throw, op: 0, args: vec![e], effect_args: vec![target], target: None }
    }

    /// `rhs` (a call already wrapped in its evidence), which uses the locals
    /// `caps`, under one handler per thrown type in `ws`, each converting
    /// `Throw[t]` as `to` says.
    pub(super) fn throw_boundary(&mut self, cx: &mut FnCx, ws: &[Ty], to: ThrowAs, caps: Vec<(LocalId, IrType)>, mut rhs: IrRhs, ret: IrType, span: Span) -> IrRhs {
        let (Some((t, rest)), Some(throw)) = (ws.split_first(), self.throw_effect()) else {
            return rhs;
        };
        let t = t.clone();
        let t_label = t.clone();
        let tt = self.ir(&t);
        let bf = self.alloc_fn();
        let bname = self.child_name(&cx.name, "throw.body");
        let mut bcx = FnCx::child(cx, bname.clone());
        let mut b_caps = Vec::with_capacity(caps.len());
        let mut cap_atoms = Vec::with_capacity(caps.len());
        let mut remap = HashMap::with_capacity(caps.len());
        for (ol, ot) in &caps {
            let nl = bcx.fresh_typed(ot.clone());
            b_caps.push((nl, ot.clone()));
            cap_atoms.push(Atom::Local(*ol));
            remap.insert(*ol, nl);
        }
        remap_rhs_locals(&mut rhs, &remap);
        let body_rhs = self.throw_boundary(&mut bcx, rest, to, b_caps.clone(), rhs, ret.clone(), span);
        let res_l = bcx.fresh_typed(ret.clone());
        let body_expr = IrExpr::Let { var: res_l, ty: ret.clone(), rhs: body_rhs, body: Box::new(IrExpr::Atom(Atom::Local(res_l))) };
        let origin = Some(self.r.def(cx.def).qualified.clone());
        self.set_fn(bf, bname, origin, FnKind::HandlerBody, b_caps, vec![], ret.clone(), body_expr, &bcx, span);
        let kty = IrType::Cont(vec![IrType::Erased], Box::new(ret.clone()));
        let ret3 = ret.clone();
        let (cf, ccaps) = self.lift(cx, FnKind::HandlerClause, "throw.convert", &[], vec![(None, tt.clone()), (None, kty)], ret.clone(), span, move |s, c, ps, _| {
            let mut bb = Vec::new();
            let perform = s.convert_throw(c, to, &t, Atom::Local(ps[0]), &mut bb);
            let res = s.bind_rhs(c, perform, ret3, &mut bb);
            wrap(bb, IrExpr::Atom(res))
        });
        let effect_args = self.throw_label_args(cx, &t_label, true, span);
        let h = IrHandler {
            effect: throw,
            effect_args,
            state: None,
            scoped: false,
            body: Closure { func: bf, captures: cap_atoms },
            body_ty: ret.clone(),
            ret: None,
            clauses: vec![OpClause { op: 0, handler: Closure { func: cf, captures: ccaps } }],
            finally: None,
            result_ty: ret,
        };
        IrRhs::Handle(Box::new(h))
    }

    /// The std `Throw` effect.
    pub(super) fn throw_effect(&self) -> Option<EffectIdx> {
        self.prog.throw_effect
    }

    /// The std `Throw` effect's row label.
    pub(super) fn throw_label(&self) -> Option<String> {
        self.std_throw.map(|id| self.r.effect(id).label.clone())
    }

    fn synth_key(&mut self) -> NodeId {
        self.next_synth += 1;
        NodeId(u32::MAX - self.next_synth)
    }

    /// TT-2B: `var x = v; rest` where `x` is captured (used by a closure,
    /// local `fn`, `with` continuation or handler): the rest of the block
    /// runs inside a scoped `LocalState@x` handler holding `x` as its state
    /// (`get_0` / `set_0`), and every use of `x` there (in nested closures
    /// too, through the captured handle) is a `Bind::Cell`. Installed here,
    /// at the declaration, the state is shared by everything inside the
    /// block, while a `multi` handler outside it copies it per branch only
    /// if the block itself runs inside that handler's continuation.
    ///
    /// The rest of the block becomes the handler body (a lifted function),
    /// so outer `var`s or handler state it assigns are threaded through the
    /// same handler's state (`get_j` / `set_j`, written back afterwards),
    /// and `break` / `continue` / `return` leaving it go through an abortive
    /// `escape`, replayed after the handler (as for a `with` crossing).
    pub(super) fn var_scope(&mut self, cx: &mut FnCx, blk: &'r Block, i: usize, id: NodeId, value: &'r Expr, b: &mut Binds) -> Atom {
        let span = blk.stmts[i].span();
        let init_v = self.atom(cx, value, b);
        let vty = self.binder_ty(cx, id);
        // Outer assignables the rest of the block writes (and doesn't
        // declare): threaded through the state after `x`.
        let mut declared: HashSet<NodeId> = HashSet::new();
        let mut assigned: Vec<NodeId> = Vec::new();
        crate::infer::for_each_stmt_from(blk, i + 1, &mut |s| match s {
            Stmt::Var { id, .. } => {
                declared.insert(*id);
            }
            Stmt::Assign { target, .. } => {
                if let Some(Res::Local(RLocal(t))) = self.r.res.get(&target.id) {
                    if !assigned.contains(t) {
                        assigned.push(*t);
                    }
                }
            }
            _ => {}
        });
        let threaded: Vec<NodeId> = assigned.into_iter().filter(|v| *v != id && !declared.contains(v) && matches!(cx.env.get(v), Some(Bind::Local(..)))).collect();
        let mut vars = vec![id];
        vars.extend(threaded.iter().copied());
        let mut var_tys = vec![vty];
        for v in &threaded {
            var_tys.push(match cx.env.get(v) {
                Some(Bind::Local(_, t)) => t.clone(),
                _ => self.binder_ty(cx, *v),
            });
        }
        let (breaks, continues, returns) = rest_control(blk, i + 1);
        let rest = self.rest_ty(cx, blk, i + 1);
        let (body_ty, diverges) = self.block_ty(cx, &rest);
        // The synthetic scoped effect and typed result representation.
        let effect = EffectIdx(self.prog.effects.len() as u32);
        let name = self.r.binders.get(&id).cloned().unwrap_or_default();
        let ename = format!("{}#var.{}", cx.name, name);
        let st_ty = IrType::Tuple(var_tys.clone());
        let plan = self.build_cell_effect(cx, effect, &ename, &var_tys, &st_ty, &body_ty, returns, breaks, continues);
        let res_ty = plan.res_ty.clone();
        // Initial state: `x`'s initializer, then the threaded values.
        let mut init = vec![init_v];
        for v in &threaded {
            init.push(self.read_binder(cx, *v, b));
        }
        let init = self.bind_rhs(cx, IrRhs::Tuple(init), st_ty.clone(), b);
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
        caps.retain(|c| !vars.contains(c));
        let hkey = self.synth_key();
        let cells = vars.clone();
        let cell_tys = var_tys.clone();
        let esc = plan.escape(hkey, effect);
        let (bf, bcaps) = self.lift(cx, FnKind::HandlerBody, "var", &caps, vec![(Some(hkey), handle_ty(effect))], body_ty.clone(), span, move |s, c, _, _| {
            for (j, v) in cells.iter().enumerate() {
                c.env.insert(*v, Bind::Cell { key: hkey, effect, get: 2 * j as u32, set: 2 * j as u32 + 1, ty: cell_tys[j].clone() });
                c.cell_keys.push(*v);
            }
            c.escape = esc;
            s.block_tail(c, blk, i + 1)
        });
        let clauses = self.cell_clauses(cx, &var_tys, &st_ty, &plan, span, "var");
        let rf = self.cell_return(cx, &body_ty, &st_ty, &plan, span, "var.return");
        let h = IrHandler {
            effect,
            effect_args: vec![],
            state: Some((st_ty.clone(), init)),
            scoped: true,
            body: Closure { func: bf, captures: bcaps },
            body_ty: body_ty.clone(),
            ret: Some(Closure { func: rf, captures: vec![] }),
            clauses,
            finally: None,
            result_ty: res_ty.clone(),
        };
        let out = self.bind_rhs(cx, IrRhs::Handle(Box::new(h)), res_ty, b);
        // Write the threaded values back (`x` itself goes out of scope) and replay any escape.
        self.unpack_cell_result(cx, out, &plan, &body_ty, diverges, &st_ty, &threaded, &var_tys[1..], 1, span, b)
    }

    /// Build the synthetic scoped effect (typed `get_j`/`set_j` plus typed
    /// abortive `escape_*` ops when needed) and its concrete result type:
    /// `(body_ty, st_ty)` when no control leaves the block, or a synthetic ADT
    /// `Normal(body_ty, st_ty) | Return(fn_ret_ty, st_ty) | Break(st_ty) | Continue(st_ty)`
    /// so every exit carries its own exact type with no erased payload.
    #[allow(clippy::too_many_arguments)]
    fn build_cell_effect(
        &mut self,
        cx: &FnCx,
        effect: EffectIdx,
        ename: &str,
        var_tys: &[IrType],
        st_ty: &IrType,
        body_ty: &IrType,
        returns: bool,
        breaks: bool,
        continues: bool,
    ) -> CellEscapePlan {
        let mut ops = Vec::new();
        for (j, t) in var_tys.iter().enumerate() {
            ops.push(OpDef { name: format!("get_{}", j), params: vec![], ret: t.clone(), multi: false, abort: false });
            ops.push(OpDef { name: format!("set_{}", j), params: vec![t.clone()], ret: IrType::Unit, multi: false, abort: false });
        }
        if !(returns || breaks || continues) {
            self.prog.effects.push(EffectDef { id: effect, name: ename.to_string(), params: vec![], ops, host: false, cap: true, is_std: false });
            return CellEscapePlan {
                res_ty: IrType::Tuple(vec![body_ty.clone(), st_ty.clone()]),
                adt: None,
                ret_esc: None,
                brk_esc: None,
                cont_esc: None,
            };
        }
        let mut ctors = vec![CtorDef {
            name: "Normal".into(),
            tag: 0,
            fields: vec![body_ty.clone(), st_ty.clone()],
            field_names: None,
            is_struct: false,
        }];
        let ret_esc = returns.then(|| {
            let fn_ret_ty = concrete_or_unit(&enclosing_return_ty(cx));
            let op = ops.len() as u32;
            ops.push(OpDef { name: "escape_return".into(), params: vec![fn_ret_ty.clone()], ret: IrType::Unit, multi: false, abort: false });
            let tag = ctors.len() as u32;
            ctors.push(CtorDef {
                name: "Return".into(),
                tag,
                fields: vec![fn_ret_ty.clone(), st_ty.clone()],
                field_names: None,
                is_struct: false,
            });
            (op, tag, fn_ret_ty)
        });
        let brk_esc = breaks.then(|| {
            let op = ops.len() as u32;
            ops.push(OpDef { name: "escape_break".into(), params: vec![], ret: IrType::Unit, multi: false, abort: false });
            let tag = ctors.len() as u32;
            ctors.push(CtorDef {
                name: "Break".into(),
                tag,
                fields: vec![st_ty.clone()],
                field_names: None,
                is_struct: false,
            });
            (op, tag)
        });
        let cont_esc = continues.then(|| {
            let op = ops.len() as u32;
            ops.push(OpDef { name: "escape_continue".into(), params: vec![], ret: IrType::Unit, multi: false, abort: false });
            let tag = ctors.len() as u32;
            ctors.push(CtorDef {
                name: "Continue".into(),
                tag,
                fields: vec![st_ty.clone()],
                field_names: None,
                is_struct: false,
            });
            (op, tag)
        });
        let tid = TypeIdx(self.prog.types.len() as u32);
        self.prog.types.push(TypeDef {
            id: tid,
            name: format!("{ename}#res"),
            params: vec![],
            ctors,
            is_std: false,
            nested: None,
        });
        self.prog.effects.push(EffectDef { id: effect, name: ename.to_string(), params: vec![], ops, host: false, cap: true, is_std: false });
        CellEscapePlan {
            res_ty: IrType::Adt(tid, vec![]),
            adt: Some(tid),
            ret_esc,
            brk_esc,
            cont_esc,
        }
    }

    fn cell_return(&mut self, cx: &FnCx, body_ty: &IrType, st_ty: &IrType, plan: &CellEscapePlan, span: Span, what: &str) -> FnId {
        let rt = plan.res_ty.clone();
        let adt = plan.adt;
        let (rf, _) = self.lift(cx, FnKind::HandlerReturn, what, &[], vec![(None, body_ty.clone()), (None, st_ty.clone())], rt.clone(), span, move |s, c, ps, _| {
            let mut bb = Vec::new();
            let rhs = match adt {
                Some(ty) => IrRhs::Construct { ty, tag: 0, args: vec![Atom::Local(ps[0]), Atom::Local(ps[1])] },
                None => IrRhs::Tuple(vec![Atom::Local(ps[0]), Atom::Local(ps[1])]),
            };
            let r2 = s.bind_rhs(c, rhs, rt, &mut bb);
            wrap(bb, IrExpr::Atom(r2))
        });
        rf
    }

    fn write_back_state(&mut self, cx: &mut FnCx, st: Atom, vars: &[NodeId], tys: &[IrType], offset: u32, b: &mut Binds) {
        for (j, v) in vars.iter().enumerate() {
            let x = self.bind_rhs(cx, IrRhs::FieldGet { base: st.clone(), field: Field::Index(j as u32 + offset) }, tys[j].clone(), b);
            self.write_binder(cx, *v, x, b);
        }
    }

    /// Unpack the result of a scoped `var_scope` / `with_crossing` handler,
    /// write back threaded outer variables, and replay any control escape
    /// using the exact type carried by that arm.
    #[allow(clippy::too_many_arguments)]
    fn unpack_cell_result(
        &mut self,
        cx: &mut FnCx,
        out: Atom,
        plan: &CellEscapePlan,
        body_ty: &IrType,
        diverges: bool,
        st_ty: &IrType,
        vars: &[NodeId],
        var_tys: &[IrType],
        offset: u32,
        span: Span,
        b: &mut Binds,
    ) -> Atom {
        let Some(ty) = plan.adt else {
            if !vars.is_empty() {
                let st = self.bind_rhs(cx, IrRhs::FieldGet { base: out.clone(), field: Field::Index(1) }, st_ty.clone(), b);
                self.write_back_state(cx, st, vars, var_tys, offset, b);
            }
            if diverges {
                return self.bind_expr(cx, IrExpr::Trap { message: "unreachable normal exit".into(), source: cx.source, span }, body_ty.clone(), b);
            }
            return self.bind_rhs(cx, IrRhs::FieldGet { base: out, field: Field::Index(0) }, body_ty.clone(), b);
        };
        let mut arms = Vec::new();
        {
            let val_l = cx.fresh_typed(body_ty.clone());
            let st_l = cx.fresh_typed(st_ty.clone());
            let mut nb = Vec::new();
            self.write_back_state(cx, Atom::Local(st_l), vars, var_tys, offset, &mut nb);
            let normal_tail = if diverges {
                IrExpr::Trap { message: "unreachable normal exit".into(), source: cx.source, span }
            } else {
                IrExpr::Atom(Atom::Local(val_l))
            };
            arms.push(SwitchArm {
                pat: SwitchPat::Ctor { ty, tag: 0 },
                bindings: vec![(val_l, body_ty.clone()), (st_l, st_ty.clone())],
                body: wrap(nb, normal_tail),
            });
        }
        if let Some((_, tag, fn_ret_ty)) = &plan.ret_esc {
            let rv_l = cx.fresh_typed(fn_ret_ty.clone());
            let st_l = cx.fresh_typed(st_ty.clone());
            let mut ab = Vec::new();
            self.write_back_state(cx, Atom::Local(st_l), vars, var_tys, offset, &mut ab);
            self.emit_return(cx, Atom::Local(rv_l), body_ty.clone(), span, &mut ab);
            arms.push(SwitchArm {
                pat: SwitchPat::Ctor { ty, tag: *tag },
                bindings: vec![(rv_l, fn_ret_ty.clone()), (st_l, st_ty.clone())],
                body: wrap(ab, IrExpr::Trap { message: "unreachable escape".into(), source: cx.source, span }),
            });
        }
        for (esc, is_break) in [(plan.brk_esc, true), (plan.cont_esc, false)] {
            let Some((_, tag)) = esc else { continue };
            let st_l = cx.fresh_typed(st_ty.clone());
            let mut ab = Vec::new();
            self.write_back_state(cx, Atom::Local(st_l), vars, var_tys, offset, &mut ab);
            self.emit_loop_exit(cx, is_break, body_ty.clone(), span, &mut ab);
            arms.push(SwitchArm {
                pat: SwitchPat::Ctor { ty, tag },
                bindings: vec![(st_l, st_ty.clone())],
                body: wrap(ab, IrExpr::Trap { message: "unreachable escape".into(), source: cx.source, span }),
            });
        }
        let sw = IrExpr::Switch { scrut: out, ty: plan.res_ty.clone(), arms, default: None };
        self.bind_expr(cx, sw, body_ty.clone(), b)
    }

    /// The callee lambda's and the rest's types type checking recorded for
    /// the `with` statement `expr`; a miss is an internal error.
    pub(super) fn with_types(&mut self, cx: &FnCx, expr: &Expr) -> (Ty, Ty) {
        match self.t.with_info.get(&expr.id) {
            Some((l, rt)) => (self.conc(cx, l), self.conc(cx, rt)),
            None => {
                self.internal_error(cx, "no types recorded for a `with` statement".into());
                (Ty::Error, Ty::Error)
            }
        }
    }

    /// The resume value and result types of a continuation whose recorded
    /// type is `t` (a `Cont` or, as a value, a function).
    fn resume_parts(&mut self, cx: &FnCx, t: IrType) -> (Vec<IrType>, IrType) {
        match t {
            IrType::Fn(ps, rt) | IrType::Cont(ps, rt) => (ps, *rt),
            _ => {
                self.internal_error(cx, "a continuation's recorded type is not a function".into());
                (vec![IrType::Erased], IrType::Erased)
            }
        }
    }

    /// The type of the value of statements `start..` of `blk` and its tail:
    /// the first `with` there produces the rest's value, otherwise the
    /// tail does (`()` without one).
    fn rest_ty(&mut self, cx: &FnCx, blk: &'r Block, start: usize) -> Ty {
        for s in &blk.stmts[start.min(blk.stmts.len())..] {
            if let Stmt::With { expr, .. } = s {
                return self.with_types(cx, expr).1;
            }
        }
        match &blk.tail {
            Some(t) => self.ety_surface(cx, t),
            None => Ty::unit(),
        }
    }

    /// The IR type of code of surface type `t` run by a scoped cell handler,
    /// and whether its normal exit is unreachable (`t` is `Never`).
    ///
    /// `t` comes from [`Self::conc`], so a type variable left in it is an
    /// operation's own, inside its clause: no instance gives it a type, and
    /// the block's value is a dynamic one. Any other `t` without an IR type is
    /// a type that type checking did not record.
    fn block_ty(&mut self, cx: &FnCx, t: &Ty) -> (IrType, bool) {
        let ty = self.ir(t);
        if matches!(ty, IrType::Erased) && !matches!(t, Ty::Rigid(_)) {
            self.internal_error(cx, "the value type of a `var` scope or crossing `with` is unknown".into());
        }
        (ty, matches!(t, Ty::Con(TyCon::Never, _)))
    }

    /// The `get_j` / `set_j` clauses (tail-resumptive) and any typed abortive
    /// `escape_*` clauses of a scoped cell handler.
    fn cell_clauses(&mut self, cx: &FnCx, var_tys: &[IrType], st_ty: &IrType, plan: &CellEscapePlan, span: Span, what: &str) -> Vec<OpClause> {
        let n = var_tys.len() as u32;
        let res_ty = &plan.res_ty;
        let mut clauses = Vec::new();
        for (ji, vty) in var_tys.iter().enumerate() {
            let j = ji as u32;
            let (st, rt, vt) = (st_ty.clone(), res_ty.clone(), vty.clone());
            let get_kty = IrType::Cont(vec![vt.clone(), st.clone()], Box::new(rt.clone()));
            let (gf, _) = self.lift(cx, FnKind::HandlerClause, &format!("{}.get_{}", what, j), &[], vec![(None, get_kty), (None, st.clone())], rt.clone(), span, move |s, c, ps, _| {
                let mut bb = Vec::new();
                let x = s.bind_rhs(c, IrRhs::FieldGet { base: Atom::Local(ps[1]), field: Field::Index(j) }, vt, &mut bb);
                let r2 = s.bind_rhs(c, IrRhs::Resume { k: Atom::Local(ps[0]), args: vec![x, Atom::Local(ps[1])] }, rt, &mut bb);
                wrap(bb, IrExpr::Atom(r2))
            });
            clauses.push(OpClause { op: 2 * j, handler: Closure { func: gf, captures: vec![] } });
            let (st, rt, nv) = (st_ty.clone(), res_ty.clone(), n);
            let set_kty = IrType::Cont(vec![IrType::Unit, st.clone()], Box::new(rt.clone()));
            let all_tys = var_tys.to_vec();
            let (sf, _) = self.lift(cx, FnKind::HandlerClause, &format!("{}.set_{}", what, j), &[], vec![(None, vty.clone()), (None, set_kty), (None, st.clone())], rt.clone(), span, move |s, c, ps, _| {
                let mut bb = Vec::new();
                let mut items = Vec::new();
                for q in 0..nv {
                    if q == j {
                        items.push(Atom::Local(ps[0]));
                    } else {
                        items.push(s.bind_rhs(c, IrRhs::FieldGet { base: Atom::Local(ps[2]), field: Field::Index(q) }, all_tys[q as usize].clone(), &mut bb));
                    }
                }
                let ns = s.bind_rhs(c, IrRhs::Tuple(items), st, &mut bb);
                let r2 = s.bind_rhs(c, IrRhs::Resume { k: Atom::Local(ps[1]), args: vec![Atom::Unit, ns] }, rt, &mut bb);
                wrap(bb, IrExpr::Atom(r2))
            });
            clauses.push(OpClause { op: 2 * j + 1, handler: Closure { func: sf, captures: vec![] } });
        }
        if let Some(ty) = plan.adt {
            let esc_kty = IrType::Cont(vec![IrType::Unit, st_ty.clone()], Box::new(res_ty.clone()));
            if let Some((op, tag, fn_ret_ty)) = &plan.ret_esc {
                let (rt, tag) = (res_ty.clone(), *tag);
                let (ef, _) = self.lift(cx, FnKind::HandlerClause, &format!("{}.escape_return", what), &[], vec![(None, fn_ret_ty.clone()), (None, esc_kty.clone()), (None, st_ty.clone())], rt.clone(), span, move |s, c, ps, _| {
                    let mut bb = Vec::new();
                    let r2 = s.bind_rhs(c, IrRhs::Construct { ty, tag, args: vec![Atom::Local(ps[0]), Atom::Local(ps[2])] }, rt, &mut bb);
                    wrap(bb, IrExpr::Atom(r2))
                });
                clauses.push(OpClause { op: *op, handler: Closure { func: ef, captures: vec![] } });
            }
            for (esc, suffix) in [(plan.brk_esc, "escape_break"), (plan.cont_esc, "escape_continue")] {
                let Some((op, tag)) = esc else { continue };
                let rt = res_ty.clone();
                let (ef, _) = self.lift(cx, FnKind::HandlerClause, &format!("{}.{}", what, suffix), &[], vec![(None, esc_kty.clone()), (None, st_ty.clone())], rt.clone(), span, move |s, c, ps, _| {
                    let mut bb = Vec::new();
                    let r2 = s.bind_rhs(c, IrRhs::Construct { ty, tag, args: vec![Atom::Local(ps[1])] }, rt, &mut bb);
                    wrap(bb, IrExpr::Atom(r2))
                });
                clauses.push(OpClause { op, handler: Closure { func: ef, captures: vec![] } });
            }
        }
        clauses
    }

    /// Fable Twist B: `with [pat <-] f(args); rest` where `var`s declared
    /// outside cross into `rest`, or `break` / `continue` / `return` leave
    /// it. A scoped handler of a synthetic effect (`get_i` / `set_i` per
    /// var, plus typed abortive `escape_*` ops) holds the vars as its state
    /// while `f` runs the continuation; afterwards the vars are written back
    /// and the escape (if any) is replayed here.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_crossing(&mut self, cx: &mut FnCx, blk: &'r Block, i: usize, expr: &'r Expr, pat: Option<&'r Pat>, wc: &crate::resolve::WithCrossing, b: &mut Binds) -> Atom {
        let (callee, args): (&'r Expr, Vec<&'r Expr>) = match &expr.kind {
            ExprKind::Call(f, a) => (f, a.iter().collect()),
            _ => (expr, vec![]),
        };
        let (lam_sty, rest) = self.with_types(cx, expr);
        let (body_ty, diverges) = self.block_ty(cx, &rest);
        let lam_ty = self.ir(&lam_sty);
        let (_, lam_ret) = self.fn_parts(cx, Some(&lam_sty), 1, "the rest of a `with` block");
        // The synthetic effect and typed result representation.
        let var_tys: Vec<IrType> = wc.vars.iter().map(|v| match cx.env.get(v) {
            Some(Bind::Local(_, t)) | Some(Bind::Cell { ty: t, .. }) => t.clone(),
            _ => self.binder_ty(cx, *v),
        }).collect();
        let effect = EffectIdx(self.prog.effects.len() as u32);
        let ename = format!("{}#with", cx.name);
        let st_ty = IrType::Tuple(var_tys.clone());
        let plan = self.build_cell_effect(cx, effect, &ename, &var_tys, &st_ty, &body_ty, wc.returns, wc.breaks, wc.continues);
        let res_ty = plan.res_ty.clone();
        // Evaluate the callee and explicit arguments first, then snapshot the
        // crossing vars' initial state. They cross into the body thunk under
        // synthetic keys.
        let wcallee = match self.with_callee(cx, callee, &wc.vars, b) {
            WithCallee::Cap(h, o, eargs) => {
                let ty = IrType::Cap(self.effect_map[&self.r.op(o).effect]);
                WithCallee::Cap(self.synth_bind(cx, h, ty, b), o, eargs)
            }
            WithCallee::Value(f) => {
                let ty = self.ety(cx, callee);
                WithCallee::Value(self.synth_bind(cx, f, ty, b))
            }
            WithCallee::Named => WithCallee::Named,
        };
        let mut arg_keys = Vec::new();
        let (arg_atoms, arg_tys) = self.with_args(cx, expr, &args, b);
        for (at, ty) in arg_atoms.into_iter().zip(&arg_tys) {
            arg_keys.push(self.synth_bind(cx, at, ty.clone(), b));
        }
        let init: Vec<Atom> = wc.vars.iter().map(|v| self.read_binder(cx, *v, b)).collect();
        let init = self.bind_rhs(cx, IrRhs::Tuple(init), st_ty.clone(), b);
        let visit_callee = matches!(wcallee, WithCallee::Named);
        let mut caps = self.captures_of_stmts(
            cx,
            &|f| {
                if visit_callee {
                    crate::totality::visit_expr(callee, f);
                }
                for s in &blk.stmts[i + 1..] {
                    visit_stmt(s, f);
                }
                if let Some(t) = &blk.tail {
                    crate::totality::visit_expr(t, f);
                }
            },
            &|g| blk.stmts[i + 1..].iter().for_each(|s| g(s)),
        );
        caps.retain(|c| !wc.vars.contains(c));
        let rest_caps = caps.clone();
        if let WithCallee::Cap(k, ..) | WithCallee::Value(k) = &wcallee {
            caps.push(*k);
        }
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
        let ret_ty2 = body_ty.clone();
        let esc = plan.escape(hkey, effect);
        // Body thunk: build the continuation closure and make the call.
        let (bf, bcaps) = self.lift(cx, FnKind::HandlerBody, "with.body", &caps, vec![(Some(hkey), handle_ty(effect))], body_ty.clone(), span, move |s, c, _, _| {
            let mut bb = Vec::new();
            let mut kcaps = rest_caps.clone();
            kcaps.push(hkey);
            let (kf, kc) = s.lift(c, FnKind::Lambda, "with", &kcaps, lam_params, lam_ret, span, move |s2, k, ps, _| {
                for (j, v) in crossing.iter().enumerate() {
                    k.env.insert(*v, Bind::Cell { key: hkey, effect, get: 2 * j as u32, set: 2 * j as u32 + 1, ty: var_tys2[j].clone() });
                    k.cell_keys.push(*v);
                }
                k.escape = esc;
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
            let wcallee = match &wcallee {
                WithCallee::Cap(k, o, eargs) => WithCallee::Cap(s.cell_handle(c, *k), *o, eargs.clone()),
                WithCallee::Value(k) => WithCallee::Value(s.cell_handle(c, *k)),
                WithCallee::Named => WithCallee::Named,
            };
            let res = s.call_with_callee(c, expr, callee, wcallee, atoms, tys, ret_ty2, &mut bb);
            wrap(bb, IrExpr::Atom(res))
        });
        // Clauses: fn(captures, op args..., k, state) -> result.
        let clauses = self.cell_clauses(cx, &var_tys, &st_ty, &plan, span, "with");
        let rf = self.cell_return(cx, &body_ty, &st_ty, &plan, span, "with.return");
        let h = IrHandler {
            effect,
            effect_args: vec![],
            state: Some((st_ty.clone(), init)),
            scoped: true,
            body: Closure { func: bf, captures: bcaps },
            body_ty: body_ty.clone(),
            ret: Some(Closure { func: rf, captures: vec![] }),
            clauses,
            finally: None,
            result_ty: res_ty.clone(),
        };
        let out = self.bind_rhs(cx, IrRhs::Handle(Box::new(h)), res_ty, b);
        self.unpack_cell_result(cx, out, &plan, &body_ty, diverges, &st_ty, &wc.vars, &var_tys, 0, span, b)
    }

    /// Bind `a` to a fresh synthetic key in `cx`, so a lifted function can
    /// capture it.
    fn synth_bind(&mut self, cx: &mut FnCx, a: Atom, ty: IrType, b: &mut Binds) -> NodeId {
        let l = self.as_local(cx, a, ty.clone(), b);
        let k = self.synth_key();
        cx.env.insert(k, Bind::Local(l, ty));
        k
    }

    /// Evaluate the callee of `with callee(args)` before its arguments: a
    /// capability operation's handle, or the function value unless it is a
    /// name that cannot change meanwhile (a `var`, or one of `crossing`,
    /// can).
    pub(super) fn with_callee(&mut self, cx: &mut FnCx, callee: &'r Expr, crossing: &[NodeId], b: &mut Binds) -> WithCallee<Atom> {
        if let Some((base, o, eargs)) = self.cap_op_of(cx, callee) {
            return WithCallee::Cap(self.atom(cx, base, b), o, eargs);
        }
        let r = self.r;
        let named = matches!(callee.kind, ExprKind::Var(_) | ExprKind::Ctor(_));
        let mutable = matches!(r.res.get(&callee.id), Some(Res::Local(RLocal(id))) if r.var_binders.contains(id) || crossing.contains(id));
        if named && !mutable {
            WithCallee::Named
        } else {
            WithCallee::Value(self.atom(cx, callee, b))
        }
    }

    /// Evaluate the explicit arguments of a `with` statement (`with f(args)`),
    /// placing any named or default arguments recorded at `expr.id`. When
    /// `expr` is not a call (e.g. `with (x |> r.f(a))`), `expr` was already
    /// evaluated as the callee value (including its own `dot_args`), so no
    /// arguments remain to place here.
    pub(super) fn with_args(&mut self, cx: &mut FnCx, expr: &'r Expr, args: &[&'r Expr], b: &mut Binds) -> (Vec<Atom>, Vec<IrType>) {
        if !matches!(expr.kind, ExprKind::Call(..)) {
            return (Vec::new(), Vec::new());
        }
        let mut atoms = Vec::with_capacity(args.len());
        let mut tys = Vec::with_capacity(args.len());
        for a in args {
            atoms.push(self.atom(cx, a, b));
            tys.push(self.ety(cx, a));
        }
        self.place_args(cx, expr.id, atoms, tys, b)
    }

    /// Call the callee `with_callee` evaluated with `args` (the continuation
    /// last), applying the call's evidence.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn call_with_callee(&mut self, cx: &mut FnCx, expr: &'r Expr, callee: &'r Expr, wc: WithCallee<Atom>, args: Vec<Atom>, arg_tys: Vec<IrType>, ret: IrType, b: &mut Binds) -> Atom {
        let res = match wc {
            WithCallee::Cap(h, o, eargs) => self.perform_cap_op(cx, o, eargs, h, args, ret, b),
            WithCallee::Value(f) => self.bind_rhs(cx, IrRhs::CallIndirect { callee: f, args }, ret, b),
            WithCallee::Named => self.call_resolved(cx, expr.id, callee, args, arg_tys, ret, expr.span, b),
        };
        self.evidence_last(cx, expr.id, &res, expr.span, b);
        res
    }

    /// `resume` used as a value: a closure over the continuation and the
    /// clause's state as it is now.
    pub(super) fn resume_value(&mut self, cx: &mut FnCx, e: &'r Expr, k: NodeId, b: &mut Binds) -> Atom {
        let rty = self.ety(cx, e);
        let (ptys, ret) = self.resume_parts(cx, rty);
        let fty = IrType::Fn(ptys.clone(), Box::new(ret.clone()));
        let mut caps = vec![k];
        caps.extend(self.resume_state.get(&k));
        self.freeze_state(cx, &mut caps, b);
        let params: Vec<(Option<NodeId>, IrType)> = ptys.iter().map(|t| (None, t.clone())).collect();
        let (f, fc) = self.lift(cx, FnKind::Lambda, "resume", &caps, params, ret.clone(), e.span, move |s, c, ps, _| {
            let mut bb = Vec::new();
            let r = s.lower_resume(c, Some(k), ps.iter().map(|l| Atom::Local(*l)).collect(), ret, &mut bb);
            wrap(bb, IrExpr::Atom(r))
        });
        self.bind_rhs(cx, IrRhs::MakeClosure { func: f, captures: fc }, fty, b)
    }

    /// A closure with captures `caps` sees the handler state as it is where the
    /// closure is made. State in a cell (a `with` continuation or a captured
    /// `var`'s scope threads it) is read here and captured as a value, so that
    /// the closure may outlive the cell.
    pub(super) fn freeze_state(&mut self, cx: &mut FnCx, caps: &mut Vec<NodeId>, b: &mut Binds) {
        for st in cx.cell_keys.clone() {
            let Some(Bind::Cell { key, ty, .. }) = cx.env.get(&st).cloned() else { continue };
            if !self.resume_state.values().any(|s| *s == st) || !(caps.contains(&key) || caps.contains(&st)) {
                continue;
            }
            let v = self.read_binder(cx, st, b);
            let l = self.as_local(cx, v, ty.clone(), b);
            let at = self.synth_key();
            cx.env.insert(at, Bind::Local(l, ty));
            self.frozen_state.insert(at, st);
            caps.push(at);
        }
    }
}

/// How a scoped `var_scope` / `with_crossing` handler encodes its result and
/// any control-flow escapes.
struct CellEscapePlan {
    res_ty: IrType,
    adt: Option<TypeIdx>,
    ret_esc: Option<(u32, u32, IrType)>,
    brk_esc: Option<(u32, u32)>,
    cont_esc: Option<(u32, u32)>,
}

impl CellEscapePlan {
    fn escape(&self, key: NodeId, effect: EffectIdx) -> Option<Escape> {
        self.adt.map(|_| Escape {
            key,
            effect,
            ret_op: self.ret_esc.as_ref().map(|(op, _, ty)| (*op, ty.clone())),
            break_op: self.brk_esc.map(|(op, _)| op),
            continue_op: self.cont_esc.map(|(op, _)| op),
        })
    }
}

/// The callee of a `with` statement, evaluated before its arguments.
pub(super) enum WithCallee<T> {
    /// A capability operation `h.op`: its handle and its effect's arguments.
    Cap(T, crate::resolve::OpId, Vec<IrType>),
    /// A function value.
    Value(T),
    /// A name called directly.
    Named,
}

fn concrete_or_unit(t: &IrType) -> IrType {
    if matches!(t, IrType::Erased) { IrType::Unit } else { t.clone() }
}

fn enclosing_return_ty(cx: &FnCx) -> IrType {
    if let Some((_, t)) = &cx.ret_loop {
        return t.clone();
    }
    if let Some(Escape { ret_op: Some((_, t)), .. }) = &cx.escape {
        return t.clone();
    }
    IrType::Unit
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

/// Which of `break` / `continue` (of a loop enclosing the block) and
/// `return` statements `start..` of `blk` and its tail contain, outside
/// nested lambdas and local `fn`s (and, for `break` / `continue`, nested
/// loops).
fn rest_control(blk: &Block, start: usize) -> (bool, bool, bool) {
    fn expr(e: &Expr, in_loop: bool, out: &mut (bool, bool, bool)) {
        match &e.kind {
            ExprKind::Lambda(..) => {}
            ExprKind::Break if !in_loop => out.0 = true,
            ExprKind::Continue if !in_loop => out.1 = true,
            ExprKind::For { iter, body, .. } => {
                expr(iter, in_loop, out);
                block(body, 0, true, out);
            }
            ExprKind::While { cond, body } => {
                expr(cond, in_loop, out);
                block(body, 0, true, out);
            }
            _ => {
                if let ExprKind::Return(_) = &e.kind {
                    out.2 = true;
                }
                crate::totality::for_each_child(e, &mut |c| match c {
                    crate::totality::Child::Expr(x) => expr(x, in_loop, out),
                    crate::totality::Child::Block(b) => block(b, 0, in_loop, out),
                });
            }
        }
    }
    fn block(b: &Block, start: usize, in_loop: bool, out: &mut (bool, bool, bool)) {
        for s in &b.stmts[start.min(b.stmts.len())..] {
            match s {
                Stmt::Let { value, .. } | Stmt::Var { value, .. } => expr(value, in_loop, out),
                Stmt::Assign { target, value, .. } => {
                    for seg in &target.segs {
                        if let PlaceSeg::Index(i) = seg {
                            expr(i, in_loop, out);
                        }
                    }
                    expr(value, in_loop, out);
                }
                Stmt::With { expr: x, .. } | Stmt::Expr(x) => expr(x, in_loop, out),
                Stmt::Fn(_) => {}
            }
        }
        if let Some(t) = &b.tail {
            expr(t, in_loop, out);
        }
    }
    let mut out = (false, false, false);
    block(blk, start, false, &mut out);
    out
}

fn rhs_local_ids(rhs: &IrRhs, out: &mut Vec<LocalId>) {
    crate::core_ir::rhs_atoms(rhs, &mut |a| {
        if let Atom::Local(l) = a {
            if !out.contains(l) {
                out.push(*l);
            }
        }
    });
}

fn remap_rhs_locals(rhs: &mut IrRhs, map: &HashMap<LocalId, LocalId>) {
    rhs.atoms_mut(&mut |a| {
        if let Atom::Local(l) = a {
            if let Some(&nl) = map.get(l) {
                *l = nl;
            }
        }
    });
}
