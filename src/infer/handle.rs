//! `handle`, `with`, `resume`, `finally`, handler state and `Throw` / `?`
//! boundary inference.

use std::collections::HashSet;

use crate::ast::*;
use crate::diag::RepairEdit;
use crate::span::Span;
use crate::resolve::*;
use crate::types::*;

use super::tables::std_adt_name;
use super::{Collector, EffCtx, HandlerInfo, Infer, OneShotTail, OpenHandler, PendingIrrefutable, VarScope};

impl<'r> Infer<'r> {
    /// Postfix `e?`: unwrap a `Result[a, err]`, throwing `err` (`Throw[err]`)
    /// on `Err`.
    pub(super) fn try_expr(&mut self, e: &'r Expr, x: &'r Expr) -> Ty {
        let t = self.expr(x, None);
        let (Some(result), Some(label)) = (self.std_type("Result"), self.throw_label()) else { return Ty::Error };
        let (ok, err) = match self.s.shallow(&t) {
            Ty::Con(TyCon::Adt(tid), a) if tid == result => (a[0].clone(), a[1].clone()),
            Ty::Error => return Ty::Error,
            Ty::Var(_) => {
                let (ok, err) = (self.s.fresh_ty(), self.s.fresh_ty());
                let _ = self.s.unify(&t, &Ty::Con(TyCon::Adt(result), vec![ok.clone(), err.clone()]));
                (ok, err)
            }
            other => {
                let is_option = Some(&other).and_then(|o| std_adt_name(self.r, o)) == Some("Option");
                let msg = if is_option {
                    "`?` needs a `Result`: an `Option` carries no error to throw.".to_string()
                } else {
                    format!("`?` needs a `Result[a, e]`, but this is `{}`.", self.show(&other))
                };
                let d = self.error("E_TYPE_MISMATCH", x.span, msg);
                if is_option {
                    d.hint = Some("`match` on it, or turn it into a `Result` (`Some(v) => Ok(v), None => Err(...)`) first.".into());
                }
                return Ty::Error;
            }
        };
        let row = Ty::RowExt(label, vec![err], Box::new(Ty::RowEmpty));
        self.use_effects_at(&row, e.span, "?", Some(e.id), true);
        ok
    }


    pub(super) fn resume_expr(&mut self, e: &'r Expr, args: &'r [Expr]) -> Ty {
        let r = self.r;
        let Some(b) = r.resume_of.get(&e.id) else { return Ty::Error };
        let kt = self.out.binder_types.get(b).cloned().unwrap_or(Ty::Error);
        match self.s.shallow(&kt) {
            Ty::Fn(params, ret, row) => {
                if args.is_empty() && params.len() == 1 {
                    // `resume()` is `resume(())`.
                    if self.s.unify(&params[0], &Ty::unit()).is_err() {
                        let msg = format!("`resume()` resumes with `()`, but this operation returns `{}`: write `resume(value)`.", self.show(&params[0]));
                        self.error("E_TYPE_MISMATCH", e.span, msg);
                    }
                } else if params.len() != args.len() {
                    let msg = format!("`resume` takes {} argument(s) here, but I see {}.", params.len(), args.len());
                    self.error("E_ARITY", e.span, msg);
                    for a in args {
                        self.expr(a, None);
                    }
                } else {
                    for (a, p) in args.iter().zip(&params) {
                        self.expr(a, Some(p));
                    }
                }
                // `resume`'s latent row is excluded from its own
                // clause's `OneShot` region (PLAN_V1 §1.2), not from
                // the regions of handlers nested in that clause.
                let pos = self.cont_pos.get(b).copied();
                self.collect_from(&row, e.span, Some(pos.unwrap_or(usize::MAX)));
                self.use_effects_at(&row, e.span, "resume", None, false);
                *ret
            }
            _ => Ty::Error,
        }
    }


    pub(super) fn with_stmt(&mut self, expr: &'r Expr, pat: Option<&'r Pat>, b: &'r Block, rest: usize, expected: Option<&Ty>) -> Ty {
        let (callee, args): (&'r Expr, Vec<&'r Expr>) = match &expr.kind {
            ExprKind::Call(f, a) => (f, a.iter().collect()),
            _ => (expr, vec![]),
        };
        // `with dir <- fs::open_read_dir(path)`: the rest of the block is the
        // callback that receives the scoped capability.
        if let Some(Res::Value(ValueRef::Builtin(bi))) = self.r.res.get(&callee.id) {
            if matches!(self.r.builtins[bi.index()].name, "open_read_dir" | "open_write_dir") && args.len() == 1 {
                return self.with_open_dir(expr, callee, *bi, args[0], pat, b, rest, expected);
            }
            // v1.1: `with gpu <- device::open("metal")`.
            if self.r.builtins[bi.index()].module == Some("device") && self.r.builtins[bi.index()].name == "open" && args.len() == 1 {
                return self.with_device_open(expr, callee, *bi, args[0], pat, b, rest, expected);
            }
            let bf = &self.r.builtins[bi.index()];
            if bf.module == Some("tensor") && matches!(bf.name, "sized" | "refine_shape" | "window") {
                return self.with_tensor_set(expr, callee, *bi, args, pat, b, rest, expected);
            }
        }
        let ft = self.expr(callee, None);
        let n = args.len() + 1;
        let params: Vec<Ty> = (0..n).map(|_| self.s.fresh_ty()).collect();
        let ret = self.expected_or_fresh(expected);
        let row = self.s.fresh_erow();
        let want = Ty::Fn(params.clone(), Box::new(ret.clone()), Box::new(row.clone()));
        if self.s.unify(&ft, &want).is_err() {
            let msg = format!("`with` needs a function whose last parameter is a function, but this is `{}`.", self.show(&ft));
            self.error("E_TYPE_MISMATCH", expr.span, msg);
        }
        for (a, p) in args.iter().zip(&params) {
            self.expr(a, Some(p));
        }
        // A4: `with f(args); rest` is `f(args, fn() { rest })`, so the last
        // parameter must accept a thunk; `with p <- f(args); rest` is
        // `f(args, fn(p) { rest })`.
        let nk = pat.is_some() as usize;
        let k_params: Vec<Ty>;
        let (lam_ret, lam_row) = match self.s.shallow(&params[n - 1]) {
            Ty::Fn(p, r, rw) if p.len() == nk => {
                k_params = p;
                (*r, *rw)
            }
            other => {
                let r = self.s.fresh_ty();
                let rw = self.s.fresh_erow();
                k_params = (0..nk).map(|_| self.s.fresh_ty()).collect();
                let thunk = Ty::Fn(k_params.clone(), Box::new(r.clone()), Box::new(rw.clone()));
                if self.s.unify(&params[n - 1], &thunk).is_err() && other != Ty::Error {
                    let msg = format!(
                        "`with` passes the rest of the block as a function `() -> ...` in the last argument, but that parameter has type `{}`.",
                        self.show(&params[n - 1])
                    );
                    let d = self.error("E_TYPE_MISMATCH", expr.span, msg);
                    d.expected = Some("a function `() -> ...` as the last parameter".into());
                    d.hint = Some("Use `with` only with functions whose last parameter is a function, such as `fn(k: () -> a) -> a`.".into());
                }
                (r, rw)
            }
        };
        let saved = std::mem::replace(&mut self.ambient, lam_row.clone());
        self.ctx.push(EffCtx::Lambda);
        let mark = self.scope.len();
        if let (Some(p), Some(pt)) = (pat, k_params.first()) {
            self.pat(p, pt);
            if !p.is_irrefutable_syntax() {
                self.irrefutable.push(PendingIrrefutable { pat: p, ty: pt.clone(), ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "`with` binding" });
            }
        }
        self.block_from(b, rest, Some(&lam_ret));
        self.scope.truncate(mark);
        self.ctx.pop();
        self.ambient = saved;
        let name = match &callee.kind {
            ExprKind::Var(p) => p.to_text(),
            _ => "with".into(),
        };
        // The `with` call expression is the call site of the elaborated
        // `f(args, fn() { rest })`: its `Mask`/`Dup` evidence is kept there.
        self.use_effects_at(&row, expr.span, &name, Some(expr.id), true);
        self.out.with_info.insert(expr.id, (Ty::Fn(k_params, Box::new(lam_ret), Box::new(lam_row)), ret.clone()));
        self.out.expr_types.insert(expr.id, ret.clone());
        ret
    }


    // -----------------------------------------------------------------------
    // TT-2B: a captured `var` is a scoped `LocalState@x` handler

    /// `var name = v` (binder `id`, type `t`) whose binder is captured: the
    /// rest of the block runs inside a scoped `LocalState@x` handler for a
    /// fresh skolem `x` (as `handle ... as h` does), so every closure that
    /// uses the `var` carries `LocalState@x` in its row and can't outlive
    /// the block. The scope closes in [`Infer::close_var_scopes`].
    pub(super) fn open_var_scope(&mut self, id: NodeId, name: &str, span: Span, t: &Ty) {
        let r = self.r;
        let n0 = self.s.var_count();
        let trail = self.s.trail_start();
        let sk = self.s.fresh_rigid(name, Kind::Type);
        let Ty::Rigid(skolem) = sk else { return };
        let label = instanced_label(&r.effect(r.local_state_effect).label);
        let args = vec![t.clone(), sk];
        let outer = self.ambient.clone();
        self.ambient = Ty::RowExt(label.clone(), args.clone(), Box::new(outer.clone()));
        self.var_rows.insert(id, Ty::RowExt(label, args, Box::new(Ty::RowEmpty)));
        self.var_scopes.push(VarScope { name: name.to_string(), span, skolem, outer, n0, trail });
    }

    /// Close the captured-`var` scopes opened since `mark` (innermost
    /// first) at the end of their block, whose value has type `result`:
    /// `LocalState@x` is discharged there, and the skolem `x` may not
    /// escape in the result, the outer row, older type variables or an
    /// open handler's instances.
    pub(super) fn close_var_scopes(&mut self, mark: usize, result: &Ty) {
        while self.var_scopes.len() > mark {
            let vs = self.var_scopes.pop().expect("var scope");
            let v = vs.skolem;
            let mut escaped = mentions_rigid(&self.s.zonk(result), v) || mentions_rigid(&self.s.zonk(&vs.outer), v);
            if !escaped {
                let older: Vec<u32> = self.s.trail_since(vs.trail.1).iter().copied().filter(|u| *u < vs.n0).collect();
                escaped = older.iter().any(|u| mentions_rigid(&self.s.zonk(&Ty::Var(*u)), v));
            }
            if !escaped {
                escaped = self.open_handlers.iter().any(|oh| oh.seen.iter().any(|(args, _)| args.iter().any(|a| mentions_rigid(&self.s.zonk(a), v))));
            }
            if escaped {
                let msg = format!(
                    "A function value that uses the `var` `{}` outlives the block that declares it: a closure (or handler) capturing a `var` can't escape the block where the `var` was declared.",
                    vs.name
                );
                self.error("E_VAR_ESCAPE", vs.span, msg).hint = Some(format!(
                    "Use the closure only inside that block, and return plain data (such as the final value of `{}`) instead of the closure.",
                    vs.name
                ));
            }
            self.ambient = vs.outer;
            self.s.trail_end(vs.trail.0);
        }
    }

    /// A read or assignment of captured `var` `b` (named `name`): the
    /// enclosing function value uses `LocalState@x`. Inside `assert`, check
    /// against the enclosing ambient row (so assertions stay pure for user
    /// effects while a closure asserting on a captured `var` still carries
    /// `LocalState@x` and cannot escape its `var`'s scope!).
    pub(super) fn use_var_state(&mut self, b: NodeId, name: &str, span: Span) {
        if matches!(self.ctx.last(), Some(EffCtx::Contract(_))) {
            return;
        }
        let Some(row) = self.var_rows.get(&b).cloned() else { return };
        let amb = if matches!(self.ctx.last(), Some(EffCtx::Assert)) {
            match self.assert_outer_ambient.last() {
                Some(outer) => outer.clone(),
                None => return,
            }
        } else {
            self.ambient.clone()
        };
        if self.weaken(&row, &amb, span, None).is_empty() {
            return;
        }
        let msg = format!(
            "This function value uses the `var` `{}` declared outside it, so it needs that `var`'s scoped state (`LocalState@{}`), but a function value here may only use {}.",
            name,
            name,
            self.show_row(&amb)
        );
        self.error("E_UNHANDLED_EFFECT", span, msg).hint = Some(format!(
            "Pass the closure to a parameter that allows effects (`(...) -> b ! e`), or copy `{}` into a `let` before the closure and use that.",
            name
        ));
    }

    /// The captured-`var` rows of the outer `var`s that a local `fn` body
    /// uses: a local `fn` with a declared signature gets them implicitly
    /// (like `Diverge`), since `LocalState` can't be written.
    pub(super) fn var_rows_used_in(&self, f: &'r FnDecl) -> Vec<Ty> {
        let r = self.r;
        let mut used: Vec<NodeId> = Vec::new();
        let note = |id: NodeId, used: &mut Vec<NodeId>| {
            if let Some(Res::Local(LocalId(b))) = r.res.get(&id) {
                if self.var_rows.contains_key(b) && !used.contains(b) {
                    used.push(*b);
                }
            }
        };
        let mut visit = |e: &Expr| note(e.id, &mut used);
        crate::totality::visit_block(&f.body, &mut visit);
        let mut places: Vec<NodeId> = Vec::new();
        collect_place_ids(&f.body, &mut places);
        for p in places {
            note(p, &mut used);
        }
        used.iter().filter_map(|b| self.var_rows.get(b).cloned()).collect()
    }

    pub(super) fn handle(&mut self, e: &'r Expr, body: &'r Expr, h: &'r Handler, expected: Option<&Ty>) -> Ty {
        let r = self.r;
        let outer = self.ambient.clone();
        // Which effect?
        let ops: Vec<Option<OpId>> = h.clauses.iter().map(|c| r.clause_op.get(&c.resume_id).copied()).collect();
        let effect = ops.iter().flatten().next().map(|o| r.op(*o).effect);
        if let Some(eff) = effect {
            for (c, o) in h.clauses.iter().zip(&ops) {
                if let Some(o) = o {
                    if r.op(*o).effect != eff {
                        let msg = format!("One `handle` can only handle one effect, but `{}` belongs to `{}` while the others belong to `{}`.", c.op.to_text(), r.effect(r.op(*o).effect).name, r.effect(eff).name);
                        self.error("E_HANDLER_MIXED", c.op.span, msg);
                    }
                }
            }
        }
        let eff_args: Vec<Ty> = match effect {
            Some(eff) => r.effect(eff).params.iter().map(|_| self.s.fresh_ty()).collect(),
            None => vec![],
        };
        // State.
        let state_ty = h.state.as_ref().map(|(id, name, init)| {
            let t = self.expr(init, None);
            self.out.binder_types.insert(*id, t.clone());
            let _ = name;
            t
        });
        // A named handler `handle ... as h` mints a fresh skolem instance
        // `s`: the body sees the capability `h : E@s` and performs the
        // instanced label `E@s`, which nothing else can name.
        let n0 = self.s.var_count();
        let (was_trail, trail_mark) = self.s.trail_start();
        let mut skolem: Option<u32> = None;
        let (label, label_args) = match effect {
            Some(eff) => {
                let ei = r.effect(eff);
                match &h.as_name {
                    Some((_, name, _)) => {
                        let sk = self.s.fresh_rigid(&format!("{}@{}", ei.name, name), Kind::Type);
                        if let Ty::Rigid(v) = sk {
                            skolem = Some(v);
                        }
                        let mut la = eff_args.clone();
                        la.push(sk);
                        (instanced_label(&ei.label), la)
                    }
                    None => {
                        if ei.is_cap {
                            let msg = format!("`{}` is a capability effect, so its handler must be named: `handle ... as h {{ ... }}`.", ei.name);
                            self.error("E_CAP_UNNAMED", e.span, msg);
                        }
                        (ei.label.clone(), eff_args.clone())
                    }
                }
            }
            None => (String::new(), vec![]),
        };
        // Body runs with the handled effect added.
        let inner = match effect {
            Some(_) => Ty::RowExt(label.clone(), label_args.clone(), Box::new(outer.clone())),
            None => outer.clone(),
        };
        self.ambient = inner;
        let scope_mark = self.scope.len();
        if let (Some(eff), Some((id, name, _))) = (effect, &h.as_name) {
            self.bind(*id, name, Ty::Con(TyCon::Cap(eff), label_args.clone()));
        }
        // An unannotated handler of a parametric effect resolves its
        // instance from what the body performs (ambiguity check below).
        let opened = effect.is_some() && h.as_name.is_none() && !eff_args.is_empty();
        if opened {
            self.open_handlers.push(OpenHandler { label: label.clone(), args: eff_args.clone(), seen: Vec::new() });
        }
        let has_finally = h.finally.is_some();
        self.nest += 1;
        let pos = self.nest;
        if has_finally {
            self.collectors.push(Collector { depth: self.handled.len() + 1, nest: pos + 1, labels: vec![], tails: vec![] });
        }
        self.handled.push((label.clone(), label_args.clone()));
        let bt = self.expr(body, None);
        self.handled.pop();
        let body_region = if has_finally { self.collectors.pop() } else { None };
        self.scope.truncate(scope_mark);
        if opened {
            let oh = self.open_handlers.pop().expect("open handler");
            self.close_handler(e, oh);
        }
        self.ambient = outer.clone();
        let result = self.expected_or_fresh(expected);
        // Return clause.
        if has_finally {
            self.collectors.push(Collector { depth: self.handled.len(), nest: pos, labels: vec![], tails: vec![] });
        }
        match &h.ret {
            Some((p, rb)) => {
                let mark = self.scope.len();
                if let (Some((id, name, _)), Some(st)) = (&h.state, &state_ty) {
                    self.scope.push((*id, name.clone()));
                    let _ = st;
                }
                self.pat(p, &bt);
                if !p.is_irrefutable_syntax() {
                    self.irrefutable.push(PendingIrrefutable { pat: p, ty: bt.clone(), ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "return clause" });
                }
                self.expr(rb, Some(&result));
                self.scope.truncate(mark);
            }
            None => {
                if !self.s.unify(&result, &bt).is_ok() {
                    let msg = format!("Without a `return(...)` clause the handler returns the body's value (`{}`), but `{}` is expected.", self.show(&bt), self.show(&result));
                    self.error("E_TYPE_MISMATCH", body.span, msg);
                }
            }
        }
        let ret_region = if has_finally { self.collectors.pop() } else { None };
        // Operation clauses.
        let mut covered: Vec<OpId> = Vec::new();
        for (c, o) in h.clauses.iter().zip(&ops) {
            let Some(o) = o else { continue };
            if covered.contains(o) {
                let msg = format!("The operation `{}` is handled twice.", r.op(*o).name);
                self.error("E_DUPLICATE_CLAUSE", c.op.span, msg);
            }
            covered.push(*o);
            let modifier = r.op(*o).sig.op_mod();
            let sc = self.out.op_schemes[o.index()].clone();
            let np = eff_args.len();
            let mut args = eff_args.clone();
            for i in np..sc.kinds.len() {
                args.push(self.s.fresh_rigid(&sc.names[i], sc.kinds[i]));
            }
            let (ptys, ret_b) = match sc.ty.instantiate(&args) {
                Ty::Fn(p, rt, _) => (p, *rt),
                _ => (vec![], Ty::Error),
            };
            let mark = self.scope.len();
            if c.params.len() != ptys.len() {
                let msg = format!("The operation `{}` takes {} argument(s), but this clause has {}.", r.op(*o).name, ptys.len(), c.params.len());
                self.error("E_ARITY", c.op.span, msg);
            }
            for (p, t) in c.params.iter().zip(&ptys) {
                self.pat(p, t);
                if !p.is_irrefutable_syntax() {
                    self.irrefutable.push(PendingIrrefutable { pat: p, ty: t.clone(), ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "handler clause" });
                }
            }
            let kparams = vec![ret_b];
            if let (Some((_, name, _)), Some(st)) = (&h.state, &state_ty) {
                // C1: the state is a clause-scoped `var`; `resume` takes only
                // the operation's result.
                self.bind(c.state_id, name, st.clone());
            }
            let kty = Ty::Fn(kparams, Box::new(result.clone()), Box::new(outer.clone()));
            self.out.binder_types.insert(c.resume_id, kty);
            self.cont_pos.insert(c.resume_id, pos);
            // A clause of a non-`multi` operation must itself be `OneShot`:
            // its own effects (not `resume`'s latent row) may not include
            // `multi` operations (PLAN_V1 §1.2).
            if modifier != OpMod::Multi {
                self.collectors.push(Collector { depth: self.handled.len(), nest: pos, labels: vec![], tails: vec![] });
            }
            self.active_conts.push(c.resume_id);
            self.expr(&c.body, Some(&result));
            self.active_conts.pop();
            if modifier != OpMod::Multi {
                let region = self.collectors.pop().expect("clause collector");
                let mlabel = if modifier.as_str().is_empty() { "one-shot" } else { modifier.as_str() };
                let what = format!("The clause for `{}` (a `{}` operation)", r.op(*o).name, mlabel);
                self.check_oneshot_region(region, &what);
            }
            if modifier == OpMod::Plain && !self.tail_resumptive(&c.body, c.resume_id) {
                let msg = format!(
                    "`{}` is a call-like operation, so its clause must end every path in a tail `resume(...)` (or in an expression of type `Never`, such as `throw(...)`), and use `resume` nowhere else.",
                    r.op(*o).name
                );
                self.error("E_NOT_TAIL_RESUMPTIVE", c.body.span, msg).hint =
                    Some(format!("Declare the operation `ctl {}(...)` if the clause needs to skip `resume`, store it, or run code after it.", r.op(*o).name));
            }
            self.scope.truncate(mark);
        }
        // `finally`: runs once when the handler is left; the body, the
        // `return` clause and `finally` itself must be `OneShot`, or a
        // `multi` effect could run it twice.
        if let Some(fin) = &h.finally {
            let mark = self.scope.len();
            if let (Some((id, name, _)), Some(st)) = (&h.state, &state_ty) {
                self.bind(*id, name, st.clone());
            }
            self.collectors.push(Collector { depth: self.handled.len(), nest: pos, labels: vec![], tails: vec![] });
            self.expr(&fin.body, None);
            let fin_region = self.collectors.pop().expect("finally collector");
            self.scope.truncate(mark);
            if let Some(b) = body_region {
                self.check_oneshot_region(b, "The body of a handler with `finally`");
            }
            if let Some(rr) = ret_region {
                self.check_oneshot_region(rr, "The `return` clause of a handler with `finally`");
            }
            self.check_oneshot_region(fin_region, "A `finally` clause");
        }
        // Skolem escape: the instance `s` of a named handler may not leave
        // the `handle` in its result type, the outer environment (older
        // type variables), closures or effect-label arguments.
        if let Some(v) = skolem {
            let mut escaped = mentions_rigid(&self.s.zonk(&result), v) || mentions_rigid(&self.s.zonk(&outer), v);
            if !escaped {
                let older: Vec<u32> = self.s.trail_since(trail_mark).iter().copied().filter(|u| *u < n0).collect();
                escaped = older.iter().any(|u| mentions_rigid(&self.s.zonk(&Ty::Var(*u)), v));
            }
            // An enclosing unannotated handler records the instances it
            // will handle without unifying them yet (`Throw[() -> Int ! {Cap@s}]`).
            if !escaped {
                escaped = self.open_handlers.iter().any(|oh| oh.seen.iter().any(|(args, _)| args.iter().any(|a| mentions_rigid(&self.s.zonk(a), v))));
            }
            // A closure whose type doesn't mention the instance may still
            // capture the capability, directly or through `let` aliases
            // (audit H3).
            if !escaped {
                let mut refs = Vec::new();
                self.value_refs(body, &mut refs);
                if let Some((_, rb)) = &h.ret {
                    self.value_refs(rb, &mut refs);
                }
                let cap_id = h.as_name.as_ref().map(|(id, _, _)| *id);
                escaped = refs.iter().any(|b| Some(*b) == cap_id || self.out.binder_types.get(b).is_some_and(|t| mentions_rigid(&self.s.zonk(t), v)));
            }
            if escaped {
                let name = h.as_name.as_ref().map(|(_, n, _)| n.clone()).unwrap_or_default();
                let msg = format!("The capability `{}` escapes its `handle`: a value that can still use it (directly, in a closure, or in an effect's type) outlives the handler.", name);
                self.error("E_SKOLEM_ESCAPE", e.span, msg).hint = Some(format!("Use `{}` only inside the handled body, and return plain data from it.", name));
            }
        }
        self.s.trail_end(was_trail);
        if let Some(eff) = effect {
            let missing: Vec<OpId> = r.effect(eff).ops.iter().copied().filter(|o| !covered.contains(o)).collect();
            if !missing.is_empty() {
                let names: Vec<String> = missing.iter().map(|o| format!("`{}`", r.op(*o).name)).collect();
                let msg = format!("This handler for `{}` doesn't handle {}. A handler must cover every operation of its effect.", r.effect(eff).name, names.join(", "));
                let stubs: String = missing
                    .iter()
                    .map(|o| {
                        let op = r.op(*o);
                        let ps: Vec<&str> = op.sig.params.iter().map(|_| "_").collect();
                        format!("{}({}) => ?todo, ", op.name, ps.join(", "))
                    })
                    .collect();
                let at = h.span.end.saturating_sub(1);
                let d = self.error("E_MISSING_OP", e.span, msg);
                d.repairs.push(RepairEdit {
                    description: "add the missing clauses".into(),
                    start: at,
                    end: at,
                    replacement: stubs,
                    required_digest: String::new(),
                    applicability: "has-placeholders".into(),
                });
            }
            if self.out.self_ref_effects.contains(&eff) {
                let msg = format!("Handling `{}` may not terminate: its operations mention `{}` itself, so a handler can loop forever.", r.effect(eff).name, r.effect(eff).name);
                self.require_div(&msg, e.span, "allow `Div` in the enclosing function's effects");
            }
        }
        self.out.handlers.insert(
            e.id,
            HandlerInfo { effect, effect_args: eff_args, state_ty, body_ty: bt, result_ty: result.clone(), outer_row: outer },
        );
        self.nest -= 1;
        result
    }

    /// Resolve an unannotated handler's instance from the instances its
    /// body performed: two apart instances are ambiguous.
    fn close_handler(&mut self, e: &'r Expr, oh: OpenHandler) {
        let mut groups: Vec<Vec<Ty>> = Vec::new();
        for (args, _) in &oh.seen {
            let z: Vec<Ty> = args.iter().map(|a| self.s.zonk(a)).collect();
            if !groups.iter().any(|g| self.s.identical(g, &z)) {
                groups.push(z);
            }
        }
        let mut apart = None;
        for i in 0..groups.len() {
            for j in i + 1..groups.len() {
                if apart.is_none() && self.s.args_apart(&groups[i], &groups[j]) {
                    apart = Some((i, j));
                }
            }
        }
        if let Some((i, j)) = apart {
            let mut pr = TyPrinter::new(self.r, &self.s);
            let base = label_name(&oh.label).to_string();
            let show = |g: &Vec<Ty>, pr: &mut TyPrinter| format!("{}[{}]", base, g.iter().map(|t| pr.ty(t)).collect::<Vec<_>>().join(", "));
            let (a, b) = (show(&groups[i], &mut pr), show(&groups[j], &mut pr));
            let msg = format!("This handler for `{}` is ambiguous: its body performs both `{}` and `{}`, and an unannotated handler handles only one instance.", base, a, b);
            self.error("E_AMBIGUOUS_HANDLER", e.span, msg).hint = Some("Handle each instance with its own `handle`, or annotate the body so only one instance reaches this handler.".into());
            return;
        }
        for (args, span) in oh.seen {
            if let Err(err) = self.s.unify_args(&oh.args, &args) {
                let (a, b) = (Ty::Tuple(oh.args.clone()), Ty::Tuple(args.clone()));
                self.report_mismatch(&a, &b, span, err);
            }
        }
    }

    /// Report `multi` effects (and rigid tails without `OneShot`) collected
    /// in a region that must be one-shot.
    fn check_oneshot_region(&mut self, region: Collector, what: &str) {
        let mut reported: HashSet<String> = HashSet::new();
        for (l, span) in region.labels {
            if let Some((eff, op)) = self.multi_op(&l) {
                if reported.insert(eff.clone()) {
                    let msg = format!("{} must be one-shot, but it performs `{}`, whose `multi` operation `{}` may resume more than once.", what, eff, op);
                    self.error("E_NOT_ONESHOT", span, msg).hint = Some(format!("Perform `{}` outside this region, or handle it inside.", eff));
                }
            }
        }
        for (tail, span, handled) in region.tails {
            let ob = OneShotTail { tail, handled, span, source: self.source, what: what.to_string() };
            self.check_oneshot_tail(ob, true, &mut reported);
        }
    }

}

/// Does `t` mention the rigid variable `v` (in types, rows or label arguments)?
fn mentions_rigid(t: &Ty, v: u32) -> bool {
    let mut found = false;
    t.walk(&mut |x| {
        if *x == Ty::Rigid(v) {
            found = true;
        }
    });
    found
}

impl Infer<'_> {
    /// Fable Stage-2 rule for a call-like clause: every control-flow path
    /// ends in a tail `resume(...)` or in an expression of type `Never`
    /// (`throw(...)`, another `-> Never` operation), and `resume` is
    /// referenced nowhere else.
    /// `rid` is the clause's own continuation: `resume` of a handler nested
    /// in the clause is that handler's business.
    fn tail_resumptive(&mut self, e: &Expr, rid: NodeId) -> bool {
        let r = self.r;
        let mentions = move |y: &Expr| r.resume_of.get(&y.id) == Some(&rid) || matches!(r.res.get(&y.id), Some(Res::Local(LocalId(b))) if *b == rid);
        let no_resume = |x: &Expr| {
            let mut found = false;
            crate::totality::visit_expr(x, &mut |y| found |= mentions(y));
            !found
        };
        if self.diverges(e) {
            return no_resume(e);
        }
        match &e.kind {
            ExprKind::Resume(args) => mentions(e) && args.iter().all(|a| no_resume(a)),
            ExprKind::Block(b) => self.block_tail_resumptive(b, rid, &no_resume),
            ExprKind::If(c, t, Some(els)) => no_resume(c) && self.block_tail_resumptive(t, rid, &no_resume) && self.tail_resumptive(els, rid),
            ExprKind::Match(sc, arms) => no_resume(sc) && arms.iter().all(|a| a.guard.as_ref().is_none_or(|g| no_resume(g)) && self.tail_resumptive(&a.body, rid)),
            _ => false,
        }
    }

    fn block_tail_resumptive(&mut self, b: &Block, rid: NodeId, no_resume: &dyn Fn(&Expr) -> bool) -> bool {
        let n = b.stmts.len();
        for (i, st) in b.stmts.iter().enumerate() {
            match st {
                // `{ ...; throw(e) }` without a tail: the last statement
                // diverges.
                Stmt::Expr(value) if i + 1 == n && b.tail.is_none() && self.diverges(value) => return no_resume(value),
                Stmt::Let { value, .. } | Stmt::Var { value, .. } | Stmt::Expr(value) => {
                    if !no_resume(value) {
                        return false;
                    }
                }
                Stmt::Assign { target, value, .. } => {
                    if !no_resume(value) {
                        return false;
                    }
                    for seg in &target.segs {
                        if let PlaceSeg::Index(idx) = seg {
                            if !no_resume(idx) {
                                return false;
                            }
                        }
                    }
                }
                // A local function may not capture the continuation.
                Stmt::Fn(f) => {
                    let mut ok = true;
                    crate::totality::visit_block(&f.body, &mut |y| ok &= no_resume(y));
                    if !ok {
                        return false;
                    }
                }
                Stmt::With { .. } => return false,
            }
        }
        b.tail.as_ref().is_some_and(|t| self.tail_resumptive(t, rid))
    }

    /// Does `e` have type `Never` (a call that never returns, or an
    /// expression whose inferred type is `Never`)?
    fn diverges(&mut self, e: &Expr) -> bool {
        if self.diverging.contains(&e.id) {
            return true;
        }
        match self.out.expr_types.get(&e.id).cloned() {
            Some(t) => matches!(self.s.shallow(&t), Ty::Con(TyCon::Never, _)),
            None => false,
        }
    }
}

/// The ids of every assignment target (`x = v`, `xs[i] = v`) in `b`,
/// nested blocks, closures and local `fn`s included.
fn collect_place_ids(b: &Block, out: &mut Vec<NodeId>) {
    super::for_each_stmt(b, &mut |s| {
        if let Stmt::Assign { target, .. } = s {
            out.push(target.id);
        }
    });
}
