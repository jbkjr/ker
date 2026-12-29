//! The abstract evaluator: expressions, blocks, branches and loops,
//! assumptions from conditions, linear arithmetic, call summaries and the
//! `prove_*` queries the obligation checks rely on.

use super::*;

/// The written call `helper()` an omitted dot-call argument stands for
/// (`Typed::dot_args`), with the nodes inference typed it at.
fn default_call_expr(r: &Resolved, d: &crate::infer::DefaultArg) -> Expr {
    let helper = Expr { id: d.callee, kind: ExprKind::Var(Path::simple(r.def(d.helper).name.clone(), d.span)), span: d.span };
    Expr { id: d.call, kind: ExprKind::Call(Box::new(helper), Vec::new()), span: d.span }
}

pub(super) fn unwrap_trivial<'a>(mut e: &'a Expr) -> &'a Expr {
    loop {
        match &e.kind {
            ExprKind::Block(b) if b.stmts.is_empty() => {
                if let Some(t) = &b.tail {
                    e = t;
                } else {
                    return e;
                }
            }
            ExprKind::Ascribe(inner, _) => e = inner,
            _ => return e,
        }
    }
}

pub(super) fn same_pure_atom(r: &Resolved, a: &Expr, b: &Expr) -> bool {
    let a = unwrap_trivial(a);
    let b = unwrap_trivial(b);
    match (&a.kind, &b.kind) {
        (ExprKind::Int(x), ExprKind::Int(y)) => x == y,
        (ExprKind::Bool(x), ExprKind::Bool(y)) => x == y,
        (ExprKind::Str(x), ExprKind::Str(y)) => x == y,
        (ExprKind::Unit, ExprKind::Unit) => true,
        (ExprKind::Var(pa), ExprKind::Var(pb)) => match (r.res.get(&a.id), r.res.get(&b.id)) {
            (Some(ra), Some(rb)) => ra == rb,
            _ => pa.qual == pb.qual && pa.name == pb.name,
        },
        _ => false,
    }
}

/// The local bindings declared anywhere inside an item: local `fn`s and the
/// initializers of plain `let x = ...` bindings, by binder; every `var` and
/// handler `state` binder, and the names that assignments write.
#[derive(Default)]
pub(super) struct Bindings<'a> {
    pub(super) fns: HashMap<NodeId, &'a FnDecl>,
    pub(super) lets: HashMap<NodeId, &'a Expr>,
    pub(super) mutable: HashSet<NodeId>,
    /// `Place` ids of assignment targets.
    pub(super) targets: Vec<NodeId>,
}

impl<'a> Bindings<'a> {
    pub(super) fn collect(&mut self, item: &'a Item) {
        match &item.kind {
            ItemKind::Fn(f) => self.fn_decl(f),
            ItemKind::Impl(i) => i.methods.iter().for_each(|f| self.fn_decl(f)),
            ItemKind::Trait(t) => t.methods.iter().filter_map(|m| m.default_body.as_ref()).for_each(|b| self.block(b)),
            ItemKind::Let(l) => self.expr(&l.value),
            ItemKind::Test(t) => self.block(&t.body),
            ItemKind::Prop(pr) => self.block(&pr.body),
            _ => {}
        }
    }

    fn fn_decl(&mut self, f: &'a FnDecl) {
        for c in &f.contracts {
            self.expr(&c.expr);
        }
        self.block(&f.body);
    }

    fn block(&mut self, b: &'a Block) {
        for s in &b.stmts {
            match s {
                Stmt::Fn(f) => {
                    self.fns.insert(f.id, f);
                    self.fn_decl(f);
                }
                Stmt::Let { pat, value, .. } => {
                    if matches!(pat.kind, PatKind::Var(_)) {
                        self.lets.insert(pat.id, value);
                    }
                    self.expr(value);
                }
                Stmt::Var { id, value, .. } => {
                    self.mutable.insert(*id);
                    self.expr(value);
                }
                Stmt::Assign { target, value, .. } => {
                    self.targets.push(target.id);
                    for seg in &target.segs {
                        if let PlaceSeg::Index(i) = seg {
                            self.expr(i);
                        }
                    }
                    self.expr(value);
                }
                Stmt::With { expr: e, .. } | Stmt::Expr(e) => self.expr(e),
            }
        }
        if let Some(t) = &b.tail {
            self.expr(t);
        }
    }

    fn expr(&mut self, e: &'a Expr) {
        if let ExprKind::Handle(_, h) = &e.kind {
            self.mutable.extend(h.clauses.iter().map(|c| c.state_id));
        }
        crate::totality::for_each_child(e, &mut |c| match c {
            Child::Expr(x) => self.expr(x),
            Child::Block(b) => self.block(b),
        });
    }
}

/// Collect every local `var` binder that running `b` could write: each one
/// assigned in it and, if it makes a call or installs a handler, every
/// captured `var` of the program (TT-2B soundness).
///
/// This is for code the walk has not reached yet: which facts a loop must
/// forget before its body is walked, and which locals the paths of a branch
/// are compared on when they join. Callers keep only the locals `env` holds,
/// so the captured `var`s of other functions drop out. What code already
/// walked did write is in [`Env::mutations`]; ask
/// [`Prover::expr_stale_since`] about that instead.
pub(super) fn collect_assigned_vars_block(r: &Resolved, b: &Block, out: &mut HashSet<NodeId>) {
    for s in &b.stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::Var { value, .. } => collect_assigned_vars_expr(r, value, out),
            Stmt::Assign { target, value, .. } => {
                if let Some(Res::Local(LocalId(id))) = r.res.get(&target.id) {
                    out.insert(*id);
                }
                for seg in &target.segs {
                    if let PlaceSeg::Index(i) = seg {
                        collect_assigned_vars_expr(r, i, out);
                    }
                }
                collect_assigned_vars_expr(r, value, out);
            }
            Stmt::With { expr, .. } => {
                if let Some(wc) = r.with_crossings.get(&expr.id) {
                    out.extend(wc.vars.iter().copied());
                }
                out.extend(r.captured_vars.iter().copied());
                collect_assigned_vars_expr(r, expr, out);
            }
            Stmt::Fn(_) => {}
            Stmt::Expr(e) => collect_assigned_vars_expr(r, e, out),
        }
    }
    if let Some(t) = &b.tail {
        collect_assigned_vars_expr(r, t, out);
    }
}

/// Whether evaluating `e` itself may run code that writes an in-scope
/// captured `var`: a call (also through a pipe, `x |> f`), a handler, or a
/// `resume` (which runs the rest of the handled body).
pub(super) fn may_write_captured(e: &Expr) -> bool {
    matches!(e.kind, ExprKind::Call(..) | ExprKind::Binary(BinOp::Pipe, ..) | ExprKind::Handle(..) | ExprKind::Resume(..))
}

pub(super) fn collect_assigned_vars_expr(r: &Resolved, e: &Expr, out: &mut HashSet<NodeId>) {
    if matches!(e.kind, ExprKind::Lambda(..)) {
        return;
    }
    if may_write_captured(e) {
        out.extend(r.captured_vars.iter().copied());
    }
    crate::totality::for_each_child(e, &mut |c| match c {
        Child::Expr(x) => collect_assigned_vars_expr(r, x, out),
        Child::Block(b) => collect_assigned_vars_block(r, b, out),
    });
}

/// Recognize one `arr.set_at(i, v)` / `set_at(arr, i, v)` / `arr |> set_at(i, v)`
/// call on built-in `Array[_]` (whose `IndexSet::set_at` preserves length).
fn array_set_at_target_with<'a>(r: &Resolved, typed: &Typed, e: &'a Expr) -> Option<&'a Expr> {
    let e = unwrap_trivial(e);
    let (callee, args) = e.resolved_call_parts(r)?;
    let is_index_set_at = |tr: crate::resolve::TraitId, idx: u32| {
        let ti = r.trait_(tr);
        r.modules[ti.module].is_std()
            && ti.name == "IndexSet"
            && ti.methods.get(idx as usize).is_some_and(|m| m.name == "set_at")
    };
    let recv = if let Some(crate::infer::DotCall::Method(tr, idx)) = typed.dot_calls.get(&e.id) {
        if is_index_set_at(*tr, *idx) && args.len() == 2 {
            if let ExprKind::Field(base, _, _) = &callee.kind {
                Some(base.as_ref())
            } else {
                None
            }
        } else {
            None
        }
    } else if let Some(Res::Value(ValueRef::Method(tr, idx))) = r.res.get(&callee.id) {
        if is_index_set_at(*tr, *idx) && args.len() == 3 {
            Some(args[0])
        } else {
            None
        }
    } else {
        None
    }?;
    let rty = typed.expr_types.get(&recv.id).map(|t| typed.subst.zonk(t))?;
    matches!(rty, crate::types::Ty::Con(crate::types::TyCon::Array, _)).then_some(recv)
}

/// Peel one or more chained built-in `Array::set_at` calls to their root array
/// receiver expression (every step preserves length).
fn array_set_at_root_with<'a>(r: &Resolved, typed: &Typed, e: &'a Expr) -> Option<&'a Expr> {
    let mut cur = array_set_at_target_with(r, typed, e)?;
    while let Some(inner) = array_set_at_target_with(r, typed, cur) {
        cur = inner;
    }
    Some(cur)
}

/// Classify mutated outer `var`s inside `b` into `(mut_val, mut_len, mut_keys)`
/// so loop analysis preserves `len(xs)` for element-only array updates `xs[i] = v`
/// and `xs = xs.set_at(i, v)` while soundly invalidating lengths/keys on other writes.
pub(super) fn collect_mutated_kinds_block(r: &Resolved, typed: &Typed, b: &Block) -> (HashSet<NodeId>, HashSet<NodeId>, HashSet<NodeId>) {
    let mut mut_val = HashSet::new();
    let mut mut_len = HashSet::new();
    let mut mut_keys = HashSet::new();
    pub(super) fn visit_b(r: &Resolved, typed: &Typed, b: &Block, mv: &mut HashSet<NodeId>, ml: &mut HashSet<NodeId>, mk: &mut HashSet<NodeId>) {
        for s in &b.stmts {
            match s {
                Stmt::Let { value, .. } | Stmt::Var { value, .. } => visit_e(r, typed, value, mv, ml, mk),
                Stmt::Assign { target, op, value, .. } => {
                    if let Some(Res::Local(LocalId(id))) = r.res.get(&target.id) {
                        let root_ty = typed.binder_types.get(id).map(|t| typed.subst.zonk(t));
                        let is_arr = matches!(root_ty, Some(crate::types::Ty::Con(crate::types::TyCon::Array, _)));
                        let is_trusted_dict = match &root_ty {
                            Some(crate::types::Ty::Con(crate::types::TyCon::Adt(tid), args))
                                if r.modules[r.ty(*tid).module].is_std()
                                    && matches!(r.ty(*tid).name.as_str(), "Dict" | "SortedDict") =>
                            {
                                args.first().is_some_and(|k| is_trusted_ord_ty(r, typed, k))
                            }
                            _ => false,
                        };
                        let is_set_at_self = op.is_none()
                            && target.segs.is_empty()
                            && is_arr
                            && array_set_at_root_with(r, typed, value).is_some_and(|arr| {
                                let arr = unwrap_trivial(arr);
                                matches!(arr.kind, ExprKind::Var(_))
                                    && matches!(r.res.get(&arr.id), Some(Res::Local(LocalId(rid))) if rid == id)
                            });
                        if op.is_none() && target.segs.len() == 1 && matches!(target.segs[0], PlaceSeg::Index(_)) {
                            if is_arr {
                                mv.insert(*id);
                            } else if is_trusted_dict {
                                mv.insert(*id);
                                ml.insert(*id);
                            } else {
                                mv.insert(*id);
                                ml.insert(*id);
                                mk.insert(*id);
                            }
                        } else if is_set_at_self {
                            mv.insert(*id);
                            mk.insert(*id);
                        } else {
                            mv.insert(*id);
                            ml.insert(*id);
                            mk.insert(*id);
                        }
                    }
                    for seg in &target.segs {
                        if let PlaceSeg::Index(i) = seg {
                            visit_e(r, typed, i, mv, ml, mk);
                        }
                    }
                    visit_e(r, typed, value, mv, ml, mk);
                }
                Stmt::With { expr, .. } => {
                    if let Some(wc) = r.with_crossings.get(&expr.id) {
                        for &v in &wc.vars {
                            mv.insert(v);
                            ml.insert(v);
                            mk.insert(v);
                        }
                    }
                    for &v in &r.captured_vars {
                        mv.insert(v);
                        ml.insert(v);
                        mk.insert(v);
                    }
                    visit_e(r, typed, expr, mv, ml, mk);
                }
                Stmt::Fn(_) => {}
                Stmt::Expr(e) => visit_e(r, typed, e, mv, ml, mk),
            }
        }
        if let Some(t) = &b.tail {
            visit_e(r, typed, t, mv, ml, mk);
        }
    }
    pub(super) fn visit_e(r: &Resolved, typed: &Typed, e: &Expr, mv: &mut HashSet<NodeId>, ml: &mut HashSet<NodeId>, mk: &mut HashSet<NodeId>) {
        if matches!(e.kind, ExprKind::Lambda(..)) {
            return;
        }
        if may_write_captured(e) {
            for &v in &r.captured_vars {
                mv.insert(v);
                ml.insert(v);
                mk.insert(v);
            }
        }
        crate::totality::for_each_child(e, &mut |c| match c {
            Child::Expr(x) => visit_e(r, typed, x, mv, ml, mk),
            Child::Block(b) => visit_b(r, typed, b, mv, ml, mk),
        });
    }
    visit_b(r, typed, b, &mut mut_val, &mut mut_len, &mut mut_keys);
    (mut_val, mut_len, mut_keys)
}

/// What a function body returns, for checking its `ensures` clauses.
pub(super) struct FnExit {
    pub(super) av: AV,
    /// At a single fallthrough exit (no early `return`, no `with`): the
    /// environment there, with the binder named here bound to the tail.
    exit: Option<(NodeId, Env)>,
}

impl FnExit {
    /// The environment an `ensures` clause whose `result` is `result_id` is
    /// checked in: the body's exit environment when there is one, else the
    /// entry environment `entry` with `result` bound to the joined value.
    pub(super) fn ensures_env(&self, entry: &Env, result_id: NodeId) -> Env {
        match &self.exit {
            Some((rid, env)) => {
                let mut env = env.clone();
                env.rename_root(*rid, result_id);
                env
            }
            None => {
                let mut env = entry.clone();
                env.insert(result_id, self.av.clone());
                env
            }
        }
    }
}

impl<'r> Prover<'r> {
    /// Run `f` in context `ctx`, then restore the context that was active.
    /// Returns `f`'s result and the context as `f` left it.
    pub(super) fn scoped<T>(&mut self, ctx: Ctx<'r>, f: impl FnOnce(&mut Self) -> T) -> (T, Ctx<'r>) {
        let outer = std::mem::replace(&mut self.ctx, ctx);
        let v = f(self);
        (v, std::mem::replace(&mut self.ctx, outer))
    }

    /// Record a domain/unknown trap (prevents both contract erasure and
    /// `CalleeRequires` discharge in `total fn`).
    pub(super) fn note_trap(&mut self) {
        self.ctx.trap = true;
        self.ctx.domain_trap = true;
    }

    /// Record a checked-`Int` overflow or pure-`Eq`/`Ord` trap: prevents
    /// contract erasure, but sits outside `total fn` domain obligations.
    pub(super) fn note_overflow_trap(&mut self) {
        self.ctx.trap = true;
    }

    /// TT-2B soundness: any call, closure, local `fn`, handler, or `with`
    /// continuation can mutate any in-scope captured `var` (`LocalState@sk`),
    /// so its abstract value, length, and key facts must be invalidated.
    pub(super) fn invalidate_captured_vars(&self, env: &mut Env) {
        if self.r.captured_vars.is_empty() {
            return;
        }
        let live: Vec<NodeId> = self
            .r
            .captured_vars
            .iter()
            .copied()
            .filter(|id| env.get(id).is_some())
            .collect();
        for id in live {
            env.mutations.push(id);
            env.invalidate_var_full(id);
        }
    }

    /// Walk (with `body`) the code of a lambda or local `fn` made here,
    /// keeping only facts that still hold whenever it runs. Both read a
    /// captured `var` when they run.
    ///
    /// A `lambda` is given its own copy of the handler state it mentions when
    /// it is made (`Lowerer::freeze_state`), so what is known about the state
    /// holds in it and in whatever is made in it. Whether a local `fn` sees
    /// later assignments to the state depends on how the state is stored, so
    /// it keeps no fact about state that can change, at any depth. A binder
    /// that nothing assigns keeps its value in both.
    fn in_callable(&mut self, lambda: bool, env: &mut Env, body: impl FnOnce(&mut Self, &mut Env)) {
        let r = self.r;
        let (vars, state): (Vec<NodeId>, Vec<NodeId>) = r.var_binders.iter().copied().filter(|id| env.get(id).is_some()).partition(|id| r.captured_vars.contains(id));
        let outer = env.fixed_state.clone();
        if lambda {
            env.fixed_state.extend(&state);
        }
        for id in vars.into_iter().chain(state) {
            if !env.fixed_state.contains(&id) && !self.never_assigned.contains(&id) {
                env.invalidate_var_full(id);
            }
        }
        body(self, env);
        env.fixed_state = outer;
    }

    pub(super) fn local(&self, e: &Expr) -> Option<NodeId> {
        match self.r.res.get(&e.id) {
            Some(Res::Local(LocalId(b))) => Some(*b),
            _ => None,
        }
    }

    pub(super) fn intern_proj(&self, fields: &[String]) -> Option<u32> {
        self.projs.borrow_mut().intern(fields)
    }

    pub(super) fn extend_proj(&self, base: u32, field: &str) -> Option<u32> {
        self.projs.borrow_mut().extend_one(base, field)
    }

    pub(super) fn concat_proj(&self, base: u32, tail: u32) -> Option<u32> {
        self.projs.borrow_mut().concat(base, tail)
    }

    pub(super) fn strip_proj_prefix(&self, full: u32, prefix: u32) -> Option<u32> {
        self.projs.borrow_mut().strip_prefix(full, prefix)
    }

    /// Pure field / tuple-index projection chain rooted at a resolved local
    /// binder (`x`, `s.items`, `r.0.den`), capped at [`MAX_PROJ_DEPTH`].
    /// Rejects dot-call callees (`typed.dot_calls`), indices, calls, and blocks.
    /// A root that is an alias (see [`Prover::alias`]) is replaced by the
    /// place it copies.
    pub(super) fn path(&self, e: &Expr) -> Option<PlaceKey> {
        let mut cur = unwrap_trivial(e);
        let mut rev_fields: Vec<String> = Vec::new();
        while let ExprKind::Field(base, field, _) = &cur.kind {
            if self.typed.dot_calls.contains_key(&cur.id) {
                return None;
            }
            if rev_fields.len() >= MAX_PROJ_DEPTH {
                return None;
            }
            rev_fields.push(field.clone());
            cur = unwrap_trivial(base);
        }
        let root = self.local(cur)?;
        rev_fields.reverse();
        let proj = self.intern_proj(&rev_fields)?;
        Some(match self.alias(root) {
            Some(base) => match self.concat_proj(base.proj, proj) {
                Some(full) => PlaceKey { root: base.root, proj: full },
                None => PlaceKey { root, proj },
            },
            None => PlaceKey { root, proj },
        })
    }

    /// The place an immutable `let` binder copies: after `let q = p.items`,
    /// where no assignment can change `p`, `q` and `p.items` are one value,
    /// so facts about `q` are kept as facts about `p.items` and both names
    /// see them.
    pub(super) fn alias(&self, id: NodeId) -> Option<PlaceKey> {
        if let Some(&a) = self.aliases.borrow().get(&id) {
            return a;
        }
        let a = self.let_inits.get(&id).and_then(|init| {
            let init = unwrap_trivial(init);
            if !matches!(init.kind, ExprKind::Var(_) | ExprKind::Field(..)) {
                return None;
            }
            self.path(init).filter(|p| !self.r.var_binders.contains(&p.root))
        });
        self.aliases.borrow_mut().insert(id, a);
        a
    }

    /// Whether `e` has type `Int`. Intervals ([`Iv`]) and difference
    /// constraints ([`Linear`]) model exact 64-bit integers, so only `Int`
    /// expressions get them: an integer literal at another type (`1` at
    /// `Float`, or at a user type through `FromInt`) is not such a number,
    /// and `x > 1` on a `Float` does not give `x >= 2`.
    pub(super) fn is_int(&self, e: &Expr) -> bool {
        self.typed.expr_types.get(&e.id).is_some_and(|t| self.typed.subst.zonk(t) == crate::types::Ty::int())
    }

    pub(super) fn is_float(&self, e: &Expr) -> bool {
        self.typed.expr_types.get(&e.id).is_some_and(|t| self.typed.subst.zonk(t) == crate::types::Ty::float())
    }

    /// Whether `e` has type `std::Range` (whose `len` computes `end - cur` and
    /// can overflow `Int`).
    fn is_range_ty(&self, e: &Expr) -> bool {
        self.typed.expr_types.get(&e.id).is_some_and(|t| {
            matches!(
                self.typed.subst.zonk(t),
                crate::types::Ty::Con(crate::types::TyCon::Adt(tid), _)
                    if self.r.modules[self.r.ty(tid).module].is_std() && self.r.ty(tid).name == "Range"
            )
        })
    }

    /// Whether a structural use of `traits` (`==`/`<`/`cmp` for `Eq`/`Ord`,
    /// `show` for `Show`) on values of type `ty` may run a hand-written
    /// impl: one outside `std` anywhere in the type, or a type variable
    /// some instantiation fills with such a type. That code may trap (Int
    /// overflow), so a condition using it is never `Proved` (erasing it
    /// would erase the trap).
    pub(super) fn user_impl_may_run(&self, ty: Option<&crate::types::Ty>, traits: &[&str]) -> bool {
        let Some(ty) = ty else { return true };
        let ty = self.typed.subst.zonk(ty);
        if has_type_var(&ty) {
            return true;
        }
        let mut impls = Vec::new();
        collect_trait_impl_defs(self.r, self.typed, &ty, traits, &mut impls);
        impls.iter().any(|d| !self.r.def(*d).is_std)
    }

    /// [`Prover::user_impl_may_run`] for `Eq`/`Ord` (comparison operators, `cmp`).
    pub(super) fn compare_may_trap(&self, ty: Option<&crate::types::Ty>) -> bool {
        self.user_impl_may_run(ty, &["Eq", "Ord"])
    }

    pub(super) fn trusted_ord_key_ty(&self, ty: Option<&crate::types::Ty>) -> bool {
        ty.is_some_and(|t| is_trusted_ord_ty(self.r, self.typed, t))
    }

    /// Whether the use at `id` may dispatch into an impl method outside `std`
    /// (a concrete user impl in `u.all`, or any polymorphic trait dispatch in
    /// `u.poly` that may be instantiated at a user type), which may trap.
    fn dispatches_user_impl(&self, id: NodeId) -> bool {
        let may_run_user = |u: &crate::resolve::DispatchUse| {
            u.all.iter().any(|d| !self.r.def(*d).is_std) || !u.poly.is_empty()
        };
        [UseAt::Expr, UseAt::Interp, UseAt::Place].into_iter().any(|at| self.r.dispatch_at(id, at).is_some_and(may_run_user))
    }

    /// Evaluate `e`, also returning every outer local the evaluation may
    /// have mutated (assignments in a block, calls that may write a
    /// captured `var`, ...).
    pub(super) fn eval_tracked(&mut self, e: &'r Expr, env: &mut Env) -> (AV, HashSet<NodeId>) {
        let start = env.mutations.len();
        let v = self.eval(e, env);
        let mutated = env.mutations[start..].iter().copied().collect();
        (v, mutated)
    }

    /// [`Prover::assume`] for a condition whose evaluation mutated
    /// `mutated` (from [`Prover::eval_tracked`]): facts that mention a
    /// mutated local are not derived, since they would be stale.
    pub(super) fn assume_guarded(&mut self, cond: &'r Expr, truth: bool, env: &mut Env, mutated: &HashSet<NodeId>) {
        if mutated.is_empty() {
            return self.assume(cond, truth, env);
        }
        let mut stale = self.ctx.stale.clone();
        stale.extend(mutated.iter().copied());
        let outer = std::mem::replace(&mut self.ctx.stale, stale);
        self.assume(cond, truth, env);
        self.ctx.stale = outer;
    }

    /// Assume (with `assume`) what holds on a path the walk is about to take,
    /// and answer whether that path can run. It cannot when what is assumed
    /// contradicts what was known, and then its code needs no proof. Facts
    /// that contradicted each other before rule out no path.
    ///
    /// Every path the walk takes on a condition is entered here: each branch
    /// of an `if`, both outcomes of the left side of `and`/`or`, a literal arm
    /// and the arms after it, both outcomes of a guard, a loop body.
    fn enter(&mut self, env: &mut Env, assume: impl FnOnce(&mut Self, &mut Env)) -> bool {
        let possible = env.consistent();
        assume(self, env);
        !possible || env.consistent()
    }

    /// [`Prover::enter`] the path on which `cond` is `truth`. Evaluating
    /// `cond` gave `value` and wrote `mutated` ([`Prover::eval_tracked`]); a
    /// `value` that is known not to be `truth` rules the path out too.
    fn enter_when(&mut self, cond: &'r Expr, value: &AV, truth: bool, env: &mut Env, mutated: &HashSet<NodeId>) -> bool {
        *value != AV::Bool(Some(!truth)) && self.enter(env, |p, env| p.assume_guarded(cond, truth, env, mutated))
    }

    /// Whether `e` reads a local in `self.ctx.stale` (conservatively true for
    /// anything containing a block or lambda body).
    pub(super) fn mentions_stale(&self, e: &Expr) -> bool {
        if self.ctx.stale.is_empty() {
            return false;
        }
        if self.local(e).is_some_and(|id| self.ctx.stale.contains(&id)) {
            return true;
        }
        let mut hit = false;
        crate::totality::for_each_child(e, &mut |c| match c {
            Child::Expr(x) => hit = hit || self.mentions_stale(x),
            Child::Block(_) => hit = true,
        });
        hit
    }

    /// Whether `e` may read a local in `mutated` (conservatively true for any
    /// block or lambda body when `mutated` is non-empty).
    pub(super) fn expr_mentions_any(&self, e: &Expr, mutated: &[NodeId]) -> bool {
        if mutated.is_empty() {
            return false;
        }
        if self.local(e).is_some_and(|id| mutated.contains(&id)) {
            return true;
        }
        let mut hit = false;
        crate::totality::for_each_child(e, &mut |c| match c {
            Child::Expr(x) => hit = hit || self.expr_mentions_any(x, mutated),
            Child::Block(_) => hit = true,
        });
        hit
    }

    /// Whether `e` may read a local mutated since mutation-log index `since`.
    pub(super) fn expr_stale_since(&self, e: &Expr, env: &Env, since: usize) -> bool {
        self.expr_mentions_any(e, &env.mutations[since..])
    }

    /// Evaluate a contract condition: its abstract value, whether evaluating
    /// it may trap at all, and whether it may trap on a non-overflow domain
    /// obligation.
    pub(super) fn eval_cond(&mut self, e: &'r Expr, env: &mut Env) -> (AV, bool, bool) {
        let outer_trap = std::mem::replace(&mut self.ctx.trap, false);
        let outer_domain_trap = std::mem::replace(&mut self.ctx.domain_trap, false);
        let outer_ret = self.returned.take();
        let outer_div = std::mem::replace(&mut self.diverged, false);
        let v = self.eval(e, env);
        let may_trap = std::mem::replace(&mut self.ctx.trap, outer_trap);
        let domain_trap = std::mem::replace(&mut self.ctx.domain_trap, outer_domain_trap);
        self.returned = outer_ret;
        self.diverged = outer_div;
        (v, may_trap, domain_trap)
    }

    /// Run `f` without letting traps, returns or divergence inside it count
    /// (code that is only defined here, such as a lambda or local function body).
    pub(super) fn not_run<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let outer_trap = self.ctx.trap;
        let outer_domain_trap = self.ctx.domain_trap;
        let outer_ret = self.returned.take();
        let outer_div = std::mem::replace(&mut self.diverged, false);
        let v = f(self);
        self.ctx.trap = outer_trap;
        self.ctx.domain_trap = outer_domain_trap;
        self.returned = outer_ret;
        self.diverged = outer_div;
        v
    }

    /// Evaluate a function body, joining any early `return` values with the
    /// fallthrough result (or returning the joined `return` values alone when
    /// the body cannot fall through). When `contracts` has an `ensures` and
    /// the body has a single fallthrough exit without `with`, also keep the
    /// environment at that exit, with `result` bound to the tail as a `let`
    /// would bind it: an `ensures` names only parameters, which cannot be
    /// assigned, and `result`, so it is checked there.
    pub(super) fn eval_fn_body(&mut self, b: &'r Block, contracts: &[Contract], env: &mut Env) -> FnExit {
        let outer_ret = self.returned.take();
        let outer_div = std::mem::replace(&mut self.diverged, false);
        let mark = env.mark();
        let (fallthrough, had_with, tail_since) = self.eval_block_in_flagged(b, env);
        let body_div = std::mem::replace(&mut self.diverged, outer_div);
        let ret = std::mem::replace(&mut self.returned, outer_ret);
        let single_exit = !body_div && ret.is_none() && !had_with;
        let av = match (body_div, ret) {
            (true, Some(r)) => r,
            (true, None) => AV::Top,
            (false, Some(r)) => fallthrough.join(r),
            (false, None) => fallthrough,
        };
        let result_id = contracts.iter().find(|c| c.kind.is_ensures()).map(|c| c.result_id);
        let exit = result_id.filter(|_| single_exit).map(|rid| {
            env.insert(rid, av.clone());
            if let Some(tail) = &b.tail {
                self.bind_expr_facts(rid, tail, tail_since, env);
            }
            (rid, env.clone())
        });
        env.undo(mark);
        FnExit { av, exit }
    }

    /// Check entry contract expressions (`requires`, `decreases`) in
    /// declaration order and assume `requires` clauses into `env`. A `spec`
    /// clause is an arbitrary run-time check, erased in `--release`, so it
    /// carries no domain obligations; callers already count it as a
    /// possible trap (see [`Prover::check_call_site_inner`]).
    pub(super) fn check_entry_contracts(&mut self, f: &'r FnDecl, env: &mut Env) {
        for c in &f.contracts {
            match c.kind {
                ContractKind::Requires => {
                    self.eval_cond(&c.expr, &mut env.clone());
                    self.assume(&c.expr, true, env);
                }
                ContractKind::Decreases => {
                    self.eval_cond(&c.expr, &mut env.clone());
                }
                ContractKind::SpecRequires | ContractKind::Ensures | ContractKind::SpecEnsures => {}
            }
        }
    }

    /// Check `ensures` expressions in declaration order against the
    /// post-requires `env` and body `result` (`spec ensures`: see
    /// [`Prover::check_entry_contracts`]).
    pub(super) fn check_exit_contracts(&mut self, f: &'r FnDecl, env: &Env, result: &FnExit) {
        let mut ens_env: Option<Env> = None;
        let mut prev_res: Option<NodeId> = None;
        for c in &f.contracts {
            if c.kind != ContractKind::Ensures {
                continue;
            }
            let ens_env = match (&mut ens_env, prev_res) {
                // Rename the previous clause's `result` binder in place so
                // facts accumulated from earlier `ensures` carry forward in
                // O(F) without chaining `res_0 <-> ... <-> res_k` edges.
                (Some(e), Some(prev)) => {
                    e.rename_root(prev, c.result_id);
                    e
                }
                _ => ens_env.insert(result.ensures_env(env, c.result_id)),
            };
            self.eval_cond(&c.expr, &mut ens_env.clone());
            self.assume(&c.expr, true, ens_env);
            prev_res = Some(c.result_id);
        }
    }

    /// The (zonked) type a built-in operator is used at, when known.
    pub(super) fn operand_ty(&self, e: &Expr) -> Option<crate::types::Ty> {
        use crate::infer::Target;
        use crate::types::Ty;
        let inst = self.typed.insts.get(&e.id)?;
        match (&inst.target, self.typed.subst.zonk(&inst.ty)) {
            (Target::Value(_), Ty::Fn(ps, _, _)) => ps.first().cloned(),
            _ => None,
        }
    }

    /// Refine `env` assuming `cond` evaluates to `truth`.
    pub(super) fn assume(&mut self, cond: &'r Expr, truth: bool, env: &mut Env) {
        let cond = unwrap_trivial(cond);
        match &cond.kind {
            ExprKind::Unary(UnOp::Not, x) => self.assume(x, !truth, env),
            ExprKind::Binary(BinOp::And, a, b) if truth => {
                self.assume(a, true, env);
                self.assume(b, true, env);
            }
            ExprKind::Binary(BinOp::Or, a, b) if !truth => {
                self.assume(a, false, env);
                self.assume(b, false, env);
            }
            ExprKind::Binary(op @ (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne), a, b) => {
                let op = if truth { *op } else { negate(*op) };
                // Handle `cond == true` / `cond == false` / `cond != true` / `cond != false`.
                if matches!(op, BinOp::Eq | BinOp::Ne) {
                    if let ExprKind::Bool(bv) = unwrap_trivial(b).kind {
                        let want = if op == BinOp::Eq { bv } else { !bv };
                        self.assume(a, want, env);
                        return;
                    }
                    if let ExprKind::Bool(av) = unwrap_trivial(a).kind {
                        let want = if op == BinOp::Eq { av } else { !av };
                        self.assume(b, want, env);
                        return;
                    }
                }
                if self.mentions_stale(a) || self.mentions_stale(b) {
                    return;
                }
                // Evaluating the operands only reads their values: it
                // reports nothing.
                let outer_report = std::mem::replace(&mut self.ctx.report_calls, false);
                let m = env.mark();
                let a_val = self.eval(a, env);
                env.undo(m);
                let b_val = self.eval(b, env);
                env.undo(m);
                self.ctx.report_calls = outer_report;
                if self.is_float(a) {
                    let as_float = |v: AV| if let AV::Float(f) = v { f } else { FIv::TOP };
                    let (a2, b2) = FIv::assume(op, as_float(a_val), as_float(b_val));
                    for (side, refined) in [(a, a2), (b, b2)] {
                        if let Some(x) = self.path(side) {
                            env.insert_place(x, AV::Float(refined));
                        }
                    }
                    return;
                }
                if !self.is_int(a) {
                    // Only `Int` and `Float` values get intervals (see [`Prover::is_int`]).
                    return;
                }
                let (av, bv) = (a_val.iv(), b_val.iv());
                if let Some(x) = self.path(a) {
                    let cur = env.get_place(x).cloned().unwrap_or(AV::Top);
                    if let Some(r) = refine_with_cur(op, cur.iv(), bv) {
                        env.insert_place(x, AV::Int(cur.iv().meet(r)));
                    }
                }
                if let Some(y) = self.path(b) {
                    let cur = env.get_place(y).cloned().unwrap_or(AV::Top);
                    if let Some(r) = refine_with_cur(flip(op), cur.iv(), av) {
                        env.insert_place(y, AV::Int(cur.iv().meet(r)));
                    }
                }
                // Symbolic difference-logic refinement.
                self.assume_relational(op, a, b, env);
            }
            _ => {
                if truth && !self.mentions_stale(cond) {
                    if let Some((coll, key, is_array_has)) = self.membership_call(cond) {
                        if let Some(cp) = self.path(coll) {
                            if let Some(ka) = self.key_atom(key) {
                                env.add_has_key(cp, ka);
                            }
                            env.add_edge(Atom::Zero, Atom::Len(cp), -1);
                            if is_array_has {
                                if let Some((u, c)) = self.eval_linear(key, env).and_then(Linear::as_atom_offset) {
                                    env.add_edge(Atom::Zero, u, c);
                                    env.add_edge(u, Atom::Len(cp), -1 - c);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pub(super) fn assume_relational(&self, op: BinOp, a: &Expr, b: &Expr, env: &mut Env) {
        let (Some(la), Some(lb)) = (self.eval_linear(a, env), self.eval_linear(b, env)) else {
            return;
        };
        let Some(diff) = la.sub(lb) else { return };
        // `a op b`  <==>  `diff op 0`.
        let (u, v, c) = match diff {
            Linear::Const(_) => return,
            Linear::Single(u, c) => (u, Atom::Zero, c),
            Linear::Diff(u, v, c) => (u, v, c),
        };
        // `(u - v) + c op 0`  <==>  `u - v op -c`  <==>  `v - u flip(op) c`.
        // Constants are exact: a bound that leaves `i128` is not recorded.
        let Some(rhs) = c.checked_neg() else { return };
        let edge = |env: &mut Env, x: Atom, y: Atom, w: Option<i128>| {
            if let Some(w) = w {
                env.add_edge(x, y, w);
            }
        };
        match op {
            BinOp::Lt => edge(env, u, v, rhs.checked_sub(1)),
            BinOp::Le => edge(env, u, v, Some(rhs)),
            BinOp::Gt => edge(env, v, u, c.checked_sub(1)),
            BinOp::Ge => edge(env, v, u, Some(c)),
            BinOp::Eq => env.add_eq(u, v, rhs),
            BinOp::Ne => {
                if v == Atom::Zero && rhs == 0 {
                    env.add_neq_zero(u);
                } else if u == Atom::Zero && rhs == 0 {
                    env.add_neq_zero(v);
                } else {
                    if env.diff_ub(u, v) == Some(rhs) {
                        edge(env, u, v, rhs.checked_sub(1));
                    }
                    if env.diff_ub(v, u) == Some(c) {
                        edge(env, v, u, c.checked_sub(1));
                    }
                }
            }
            _ => {}
        }
    }

    pub(super) fn key_atom(&self, e: &Expr) -> Option<KeyAtom> {
        let e = unwrap_trivial(e);
        match &e.kind {
            ExprKind::Var(_) | ExprKind::Field(..) => self.path(e).map(KeyAtom::Local),
            ExprKind::Int(n) => Some(KeyAtom::Int(*n)),
            ExprKind::Str(s) => Some(KeyAtom::Str(s.clone())),
            ExprKind::Bool(b) => Some(KeyAtom::Bool(*b)),
            _ => None,
        }
    }

    /// Extract the receiver collection of a built-in `len(x)` / `x.len()` /
    /// `array::len(x)` / `dict::len(x)` / ... call.
    pub(super) fn len_target<'a>(&self, e: &'a Expr) -> Option<&'a Expr> {
        let e = unwrap_trivial(e);
        let (callee, args) = e.resolved_call_parts(self.r)?;
        if let Some(dc) = self.typed.dot_calls.get(&e.id) {
            let base = match &callee.kind {
                ExprKind::Field(base, _, _) => base.as_ref(),
                _ => return None,
            };
            if !args.is_empty() {
                return None;
            }
            return match dc {
                crate::infer::DotCall::Method(tr, _) if is_builtin_len_call(self.r, self.typed, *tr, Some(base)) => Some(base),
                crate::infer::DotCall::Fn(ValueRef::Builtin(b)) if self.r.builtins[b.index()].name == "len" => Some(base),
                crate::infer::DotCall::Fn(ValueRef::Def(d))
                    if self.r.def(*d).is_std
                        && matches!(
                            self.r.def(*d).name.as_str(),
                            "dict::len"
                                | "sorted_dict::len"
                                | "set::len"
                                | "list::len"
                                | "range::len"
                                | "dict__len"
                                | "sorted_dict__len"
                                | "set__len"
                                | "list__len"
                                | "range__len"
                        ) =>
                {
                    Some(base)
                }
                _ => None,
            };
        }
        if args.len() != 1 {
            return None;
        }
        match self.r.res.get(&callee.id) {
            Some(Res::Value(ValueRef::Method(tr, _))) if is_builtin_len_call(self.r, self.typed, *tr, Some(args[0])) => Some(args[0]),
            Some(Res::Value(ValueRef::Builtin(b))) => {
                let bi = &self.r.builtins[b.index()];
                if bi.name == "str_len" || (bi.module.is_some() && bi.name == "len") {
                    Some(args[0])
                } else {
                    None
                }
            }
            Some(Res::Value(ValueRef::Def(d)))
                if self.r.def(*d).is_std
                    && matches!(
                        self.r.def(*d).name.as_str(),
                        "dict::len"
                            | "sorted_dict::len"
                            | "set::len"
                            | "list::len"
                            | "range::len"
                            | "dict__len"
                            | "sorted_dict__len"
                            | "set__len"
                            | "list__len"
                            | "range__len"
                    ) =>
            {
                Some(args[0])
            }
            _ => None,
        }
    }

    /// Recognize collection membership predicates: `d.contains(k)`,
    /// `dict::contains(d, k)`, `sorted_dict::contains(d, k)`, `set::contains(s, k)`,
    /// `c.has(k)`, `array::has(xs, i)`, `dict::has(d, k)`, `sorted_dict::has(d, k)`,
    /// `Index::has(c, k)`. Returns `(coll_expr, key_expr, is_array_has)`.
    pub(super) fn membership_call<'a>(&self, e: &'a Expr) -> Option<(&'a Expr, &'a Expr, bool)> {
        let e = unwrap_trivial(e);
        let (callee, args) = e.resolved_call_parts(self.r)?;
        let is_array = |expr: &Expr| {
            self.typed
                .expr_types
                .get(&expr.id)
                .is_some_and(|t| matches!(self.typed.subst.zonk(t), crate::types::Ty::Con(crate::types::TyCon::Array, _)))
        };
        let is_index_has = |tr: crate::resolve::TraitId, idx: u32| {
            let ti = self.r.trait_(tr);
            ti.name == "Index"
                && self.r.modules[ti.module].is_std()
                && ti.methods.get(idx as usize).is_some_and(|m| m.name == "has")
        };
        if let Some(dc) = self.typed.dot_calls.get(&e.id) {
            let base = match &callee.kind {
                ExprKind::Field(base, _, _) => base.as_ref(),
                _ => return None,
            };
            if args.len() != 1 {
                return None;
            }
            return match dc {
                crate::infer::DotCall::Fn(ValueRef::Def(d)) if is_std_domain_pred(self.r, *d) => {
                    let arr = matches!(self.r.def(*d).name.as_str(), "array::has" | "array__has") || is_array(base);
                    Some((base, args[0], arr))
                }
                crate::infer::DotCall::Method(tr, idx) if is_index_has(*tr, *idx) => {
                    Some((base, args[0], is_array(base)))
                }
                _ => None,
            };
        }
        if args.len() != 2 {
            return None;
        }
        match self.r.res.get(&callee.id) {
            Some(Res::Value(ValueRef::Def(d))) if is_std_domain_pred(self.r, *d) => {
                let arr = matches!(self.r.def(*d).name.as_str(), "array::has" | "array__has") || is_array(args[0]);
                Some((args[0], args[1], arr))
            }
            Some(Res::Value(ValueRef::Method(tr, idx))) if is_index_has(*tr, *idx) => {
                Some((args[0], args[1], is_array(args[0])))
            }
            _ => None,
        }
    }

    /// Recognize `push(arr, v)` / `arr.push(v)`. Returns `arr`.
    pub(super) fn array_push_target<'a>(&self, e: &'a Expr) -> Option<&'a Expr> {
        let e = unwrap_trivial(e);
        let (callee, args) = e.resolved_call_parts(self.r)?;
        if let Some(crate::infer::DotCall::Fn(ValueRef::Builtin(b))) = self.typed.dot_calls.get(&e.id) {
            let bi = &self.r.builtins[b.index()];
            if bi.name == "push" && args.len() == 1 {
                if let ExprKind::Field(base, _, _) = &callee.kind {
                    return Some(base);
                }
            }
        }
        if let Some(Res::Value(ValueRef::Builtin(b))) = self.r.res.get(&callee.id) {
            let bi = &self.r.builtins[b.index()];
            if bi.name == "push" && args.len() == 2 {
                return Some(args[0]);
            }
        }
        None
    }

    /// Recognize `arr.set_at(i, v)` / `set_at(arr, i, v)` / `arr |> set_at(i, v)`
    /// (including chained calls) when `arr` has built-in `Array[_]` type.
    pub(super) fn array_set_at_target<'a>(&self, e: &'a Expr) -> Option<&'a Expr> {
        array_set_at_root_with(self.r, self.typed, e)
    }

    /// Recognize `dict::insert(d, k, v)` / `d.insert(k, v)` / `sorted_dict::insert(d, k, v)`.
    /// Returns `(d_expr, k_expr)`.
    pub(super) fn dict_insert_target<'a>(&self, e: &'a Expr) -> Option<(&'a Expr, &'a Expr)> {
        let e = unwrap_trivial(e);
        let (callee, args) = e.resolved_call_parts(self.r)?;
        let is_ins = |d: DefId| {
            self.r.def(d).is_std
                && matches!(
                    self.r.def(d).name.as_str(),
                    "dict::insert" | "sorted_dict::insert" | "dict__insert" | "sorted_dict__insert"
                )
        };
        if let Some(crate::infer::DotCall::Fn(ValueRef::Def(d))) = self.typed.dot_calls.get(&e.id) {
            // Written arguments in parameter order only: no names (`dot_args`).
            if is_ins(*d) && args.len() == 2 && !self.typed.dot_args.contains_key(&e.id) {
                if let ExprKind::Field(base, _, _) = &callee.kind {
                    return Some((base, args[0]));
                }
            }
        }
        if let Some(Res::Value(ValueRef::Def(d))) = self.r.res.get(&callee.id) {
            if is_ins(*d) && args.len() == 3 {
                return Some((args[0], args[1]));
            }
        }
        None
    }

    /// Recognize integer division `floor_div(a, b)` or `int::quot(a, b)` -> `(a, b)`.
    pub(super) fn int_div_args<'a>(&self, e: &'a Expr) -> Option<(&'a Expr, &'a Expr)> {
        let e = unwrap_trivial(e);
        let (callee, args) = e.resolved_call_parts(self.r)?;
        if args.len() != 2 {
            return None;
        }
        match self.r.res.get(&callee.id) {
            Some(Res::Value(ValueRef::Def(d))) if self.r.def(*d).is_std && self.r.def(*d).name == "floor_div" => {
                Some((args[0], args[1]))
            }
            Some(Res::Value(ValueRef::Builtin(b))) => {
                let bi = &self.r.builtins[b.index()];
                if (bi.module == Some("int") && bi.name == "quot") || (bi.module.is_none() && bi.name == "floor_div") {
                    Some((args[0], args[1]))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// `str::char_len(x)` / `x.char_len()`: `x`.
    fn char_len_target<'a>(&self, e: &'a Expr) -> Option<&'a Expr> {
        let (callee, args) = e.resolved_call_parts(self.r)?;
        let is_char_len = |b: &crate::resolve::BuiltinId| {
            let bi = &self.r.builtins[b.index()];
            bi.module == Some("str") && bi.name == "char_len"
        };
        if let Some(crate::infer::DotCall::Fn(ValueRef::Builtin(b))) = self.typed.dot_calls.get(&e.id) {
            if let (true, ExprKind::Field(base, _, _), true) = (is_char_len(b), &callee.kind, args.is_empty()) {
                return Some(base);
            }
            return None;
        }
        match self.r.res.get(&callee.id) {
            Some(Res::Value(ValueRef::Builtin(b))) if is_char_len(b) && args.len() == 1 => Some(args[0]),
            _ => None,
        }
    }

    /// Extract a linear integer expression over [`Atom`]s, if representable.
    pub(super) fn eval_linear(&self, e: &Expr, env: &Env) -> Option<Linear> {
        let e = unwrap_trivial(e);
        if !self.is_int(e) {
            return None;
        }
        if env.edges.keys().any(|(u, v)| *u == Atom::Expr(e.id) || *v == Atom::Expr(e.id)) {
            return Some(Linear::Single(Atom::Expr(e.id), 0));
        }
        if let Some(target) = self.char_len_target(e) {
            let target = unwrap_trivial(target);
            if let Some(p) = self.path(target) {
                return Some(Linear::Single(Atom::CharLen(p), 0));
            }
            if let ExprKind::Str(s) = &target.kind {
                return Some(Linear::Const(s.chars().count() as i128));
            }
            return None;
        }
        if let Some(target) = self.len_target(e) {
            let target = unwrap_trivial(target);
            if let Some(p) = self.path(target) {
                return Some(Linear::Single(Atom::Len(p), 0));
            }
            if let ExprKind::Array(xs) = &target.kind {
                return Some(Linear::Const(xs.len() as i128));
            }
            if let ExprKind::Str(s) = &target.kind {
                return Some(Linear::Const(s.len() as i128));
            }
            return None;
        }
        match &e.kind {
            ExprKind::Int(n) => Some(Linear::Const(*n as i128)),
            ExprKind::Var(_) | ExprKind::Field(..) => self.path(e).map(|p| Linear::Single(Atom::Local(p), 0)),
            ExprKind::Unary(UnOp::Neg, x) => self.eval_linear(x, env).and_then(Linear::neg),
            ExprKind::Binary(BinOp::Add, a, b) => {
                let la = self.eval_linear(a, env)?;
                let lb = self.eval_linear(b, env)?;
                la.add(lb)
            }
            ExprKind::Binary(BinOp::Sub, a, b) => {
                let la = self.eval_linear(a, env)?;
                let lb = self.eval_linear(b, env)?;
                la.sub(lb)
            }
            _ => None,
        }
    }

    /// Rebase a formal-side `PlaceKey` `p` by substituting `p.root == params[idx].id`
    /// with `args[idx]` (when `args[idx]` is a non-stale `PlaceKey`). Returns `None`
    /// if `p.root` is a formal parameter that cannot be rebased to a `PlaceKey`.
    fn subst_place(&self, p: PlaceKey, params: &[Param], args: &[&Expr], arg_stale: &[bool]) -> Option<PlaceKey> {
        let Some(idx) = params.iter().position(|pr| pr.id == p.root) else {
            return Some(p);
        };
        if idx >= args.len() || arg_stale.get(idx).copied().unwrap_or(false) {
            return None;
        }
        let arg_p = self.path(args[idx])?;
        let proj = self.concat_proj(arg_p.proj, p.proj)?;
        Some(PlaceKey { root: arg_p.root, proj })
    }

    /// Extract `m` as a [`Linear`] expression after substituting formal `params`
    /// with actual call `args` (skipping any argument marked stale in `arg_stale`).
    pub(super) fn eval_linear_subst(&self, e: &Expr, params: &[Param], args: &[&Expr], arg_stale: &[bool], env: &Env) -> Option<Linear> {
        let e = unwrap_trivial(e);
        if !self.is_int(e) {
            return None;
        }
        if let Some(target) = self.char_len_target(e) {
            let target = unwrap_trivial(target);
            if let Some(p) = self.path(target) {
                if let Some(idx) = params.iter().position(|pr| pr.id == p.root) {
                    if idx >= args.len() || arg_stale.get(idx).copied().unwrap_or(false) {
                        return None;
                    }
                    let arg = unwrap_trivial(args[idx]);
                    if p.is_bare() {
                        if let Some(ap) = self.path(arg) {
                            return Some(Linear::Single(Atom::CharLen(ap), 0));
                        }
                        if let ExprKind::Str(s) = &arg.kind {
                            return Some(Linear::Const(s.chars().count() as i128));
                        }
                        return None;
                    }
                    let rp = self.subst_place(p, params, args, arg_stale)?;
                    return Some(Linear::Single(Atom::CharLen(rp), 0));
                }
                return Some(Linear::Single(Atom::CharLen(p), 0));
            }
            if let ExprKind::Str(s) = &target.kind {
                return Some(Linear::Const(s.chars().count() as i128));
            }
            return None;
        }
        if let Some(target) = self.len_target(e) {
            let target = unwrap_trivial(target);
            if let Some(p) = self.path(target) {
                if let Some(idx) = params.iter().position(|pr| pr.id == p.root) {
                    if idx >= args.len() || arg_stale.get(idx).copied().unwrap_or(false) {
                        return None;
                    }
                    let arg = unwrap_trivial(args[idx]);
                    if p.is_bare() {
                        if let Some(ap) = self.path(arg) {
                            return Some(Linear::Single(Atom::Len(ap), 0));
                        }
                        if let ExprKind::Array(xs) = &arg.kind {
                            return Some(Linear::Const(xs.len() as i128));
                        }
                        if let ExprKind::Str(s) = &arg.kind {
                            return Some(Linear::Const(s.len() as i128));
                        }
                        return None;
                    }
                    let rp = self.subst_place(p, params, args, arg_stale)?;
                    return Some(Linear::Single(Atom::Len(rp), 0));
                }
                return Some(Linear::Single(Atom::Len(p), 0));
            }
            if let ExprKind::Array(xs) = &target.kind {
                return Some(Linear::Const(xs.len() as i128));
            }
            if let ExprKind::Str(s) = &target.kind {
                return Some(Linear::Const(s.len() as i128));
            }
            return None;
        }
        match &e.kind {
            ExprKind::Int(n) => Some(Linear::Const(*n as i128)),
            ExprKind::Var(_) | ExprKind::Field(..) => {
                if let Some(p) = self.path(e) {
                    if let Some(idx) = params.iter().position(|pr| pr.id == p.root) {
                        if idx >= args.len() || arg_stale.get(idx).copied().unwrap_or(false) {
                            return None;
                        }
                        if p.is_bare() {
                            return self.eval_linear(args[idx], env);
                        }
                        let rp = self.subst_place(p, params, args, arg_stale)?;
                        return Some(Linear::Single(Atom::Local(rp), 0));
                    }
                    return Some(Linear::Single(Atom::Local(p), 0));
                }
                None
            }
            ExprKind::Unary(UnOp::Neg, x) => self.eval_linear_subst(x, params, args, arg_stale, env).and_then(Linear::neg),
            ExprKind::Binary(BinOp::Add, a, b) => {
                let la = self.eval_linear_subst(a, params, args, arg_stale, env)?;
                let lb = self.eval_linear_subst(b, params, args, arg_stale, env)?;
                la.add(lb)
            }
            ExprKind::Binary(BinOp::Sub, a, b) => {
                let la = self.eval_linear_subst(a, params, args, arg_stale, env)?;
                let lb = self.eval_linear_subst(b, params, args, arg_stale, env)?;
                la.sub(lb)
            }
            _ => None,
        }
    }

    /// v0.8-final (Fable H2): `with x <- tensor::sized(xs)` opens a rank-1
    /// tensor of `len(xs)` elements, so `tensor::len(x) == len(xs)`: a
    /// `requires` or guard on either length bounds `tensor::window(x, ..)`.
    fn bind_sized_len(&self, id: NodeId, expr: &Expr, expr_mut: &HashSet<NodeId>, env: &mut Env) {
        let Some((callee, args)) = unwrap_trivial(expr).resolved_call_parts(self.r) else { return };
        let Some(Res::Value(ValueRef::Builtin(b))) = self.r.res.get(&callee.id) else { return };
        let bi = &self.r.builtins[b.index()];
        if bi.module != Some("tensor") || bi.name != "sized" || args.len() != 1 {
            return;
        }
        let xs = unwrap_trivial(args[0]);
        let dst = PlaceKey::local(id);
        if let Some(src) = self.path(xs) {
            if !expr_mut.contains(&src.root) {
                env.add_eq(Atom::Len(dst), Atom::Len(src), 0);
            }
        } else if let ExprKind::Array(items) = &xs.kind {
            env.add_eq(Atom::Len(dst), Atom::Zero, items.len() as i128);
        }
    }

    /// Record relational facts for `id = rhs` (from `let`, `var`, or whole `=`).
    /// `rhs_since` is `env.mutations.len()` before evaluating `rhs`, so facts
    /// mentioning any local mutated while evaluating `rhs` are skipped.
    pub(super) fn bind_expr_facts(&self, id: NodeId, rhs: &Expr, rhs_since: usize, env: &mut Env) {
        self.bind_place_facts(PlaceKey::local(id), rhs, rhs_since, env, 0);
    }

    fn bind_place_facts(&self, dst: PlaceKey, rhs: &Expr, rhs_since: usize, env: &mut Env, depth: usize) {
        let rhs = unwrap_trivial(rhs);
        let rhs_stale = self.expr_stale_since(rhs, env, rhs_since);
        if !dst.is_bare() {
            let av = match &rhs.kind {
                ExprKind::Int(n) if self.is_int(rhs) => Some(AV::Int(Iv::konst(*n))),
                ExprKind::Float(f) if self.is_float(rhs) => Some(AV::Float(FIv::point(*f))),
                ExprKind::Bool(b) => Some(AV::Bool(Some(*b))),
                _ if (self.is_int(rhs) || self.is_float(rhs)) && !rhs_stale => self.path(rhs).and_then(|src| env.get_place(src).cloned()),
                _ => None,
            };
            if let Some(av) = av {
                env.insert_place(dst, av);
            }
        }
        // Transfer any synthetic Expr-atom bounds computed during evaluation of `rhs`.
        let expr_atom = Atom::Expr(rhs.id);
        let to_copy: Vec<(Atom, Atom, i128)> = env
            .edges
            .iter()
            .filter_map(|(&(u, v), &w)| {
                if u == expr_atom {
                    Some((Atom::Local(dst), v, w))
                } else if v == expr_atom {
                    Some((u, Atom::Local(dst), w))
                } else {
                    None
                }
            })
            .collect();
        let copied_expr_bounds = !to_copy.is_empty();
        for (u, v, w) in to_copy {
            env.add_edge(u, v, w);
        }
        if !copied_expr_bounds && !rhs_stale {
            if let Some(Linear::Single(a, c)) = self.eval_linear(rhs, env) {
                if a != Atom::Local(dst) {
                    env.add_eq(Atom::Local(dst), a, c);
                    if c == 0 && env.is_neq_zero(a) {
                        env.add_neq_zero(Atom::Local(dst));
                    }
                }
            }
            // `let ys = s.items` / `let t = s` aliases a value of any type: its
            // length, char_len, known keys, and descendant field facts carry over.
            if let Some(src) = self.path(rhs).filter(|&s| s != dst) {
                let mut descendants: Vec<(PlaceKey, PlaceKey)> = env
                    .places_with_root(src.root)
                    .into_iter()
                    .filter(|&dp| dp != src)
                    .filter_map(|dp| {
                        let rel = self.strip_proj_prefix(dp.proj, src.proj)?;
                        if rel == 0 {
                            return None;
                        }
                        let new_proj = self.concat_proj(dst.proj, rel)?;
                        Some((dp, PlaceKey { root: dst.root, proj: new_proj }))
                    })
                    .collect();
                // Nested tuples or long alias chains multiply copied fields,
                // and each fact slows later queries: past either cap, carry over none.
                if descendants.len() + env.places_with_root(dst.root).len() > MAX_FIELD_PLACES
                    || env.field_vals.len() + descendants.len() > MAX_ENV_FIELD_PLACES
                {
                    descendants.clear();
                }
                // `dst` equals `src`, so every bound on `src` holds for `dst`
                // until `src` is reassigned: only a `var` needs its own copies.
                let src_is_var = self.r.var_binders.contains(&src.root);
                let active = env.active_atoms();
                let zero = src_is_var.then(|| env.zero_bounds());
                let mut copy_place = |src_p: PlaceKey, dst_p: PlaceKey| {
                    if !dst_p.is_bare() {
                        if let Some(av) = env.get_place(src_p).cloned() {
                            env.insert_place(dst_p, av);
                        }
                    }
                    let pairs = [
                        (Atom::Local(dst_p), Atom::Local(src_p)),
                        (Atom::Len(dst_p), Atom::Len(src_p)),
                        (Atom::CharLen(dst_p), Atom::CharLen(src_p)),
                    ];
                    let from = if src_p == src { 1 } else { 0 };
                    let to = if src_p == src && self.is_int(rhs) { 1 } else { 3 };
                    for &(d, s) in &pairs[from..to] {
                        // Skip phantom `Len`/`CharLen` edges on descendant fields
                        // that have no `Len`/`CharLen` facts in `env`.
                        if src_p != src && !matches!(s, Atom::Local(_)) && !active.contains(&s) {
                            continue;
                        }
                        env.add_eq(d, s, 0);
                        let nz = match &zero {
                            Some(zero) => zero.is_neq_zero(env, s),
                            None => env.neq_zero.contains(&s),
                        };
                        if nz {
                            env.add_neq_zero_raw(d);
                        }
                        if let Some(zero) = &zero {
                            if let Some(w) = zero.lo(env, s) {
                                if matches!(s, Atom::Local(_)) || w < 0 {
                                    env.add_edge(Atom::Zero, d, w);
                                }
                            }
                            if let Some(w) = zero.hi(env, s) {
                                env.add_edge(d, Atom::Zero, w);
                            }
                        }
                    }
                    if !env.has_key.is_empty() {
                        let keys: Vec<KeyAtom> = env
                            .has_key
                            .iter()
                            .filter_map(|(cp, ka)| if *cp == src_p { Some(ka.clone()) } else { None })
                            .collect();
                        for ka in keys {
                            env.add_has_key(dst_p, ka);
                        }
                    }
                };
                copy_place(src, dst);
                for (dp, np) in descendants {
                    copy_place(dp, np);
                }
            }
        }
        if let ExprKind::Array(elems) = &rhs.kind {
            env.add_eq(Atom::Len(dst), Atom::Zero, elems.len() as i128);
        } else if let ExprKind::Str(s) = &rhs.kind {
            env.add_eq(Atom::Len(dst), Atom::Zero, s.len() as i128);
            env.add_eq(Atom::CharLen(dst), Atom::Zero, s.chars().count() as i128);
        } else if let ExprKind::Dict(entries) = &rhs.kind {
            for (k, _) in entries {
                if !self.expr_stale_since(k, env, rhs_since) && self.trusted_ord_key_ty(self.typed.expr_types.get(&k.id)) {
                    if let Some(ka) = self.key_atom(k) {
                        env.add_has_key(dst, ka);
                    }
                }
            }
        } else if let Some(arr) = self.array_push_target(rhs) {
            env.add_edge(Atom::Zero, Atom::Len(dst), -1);
            if !self.expr_stale_since(arr, env, rhs_since) {
                if let Some(ap) = self.path(arr) {
                    if ap != dst {
                        env.add_eq(Atom::Len(dst), Atom::Len(ap), 1);
                    }
                }
            }
        } else if let Some(arr) = self.array_set_at_target(rhs) {
            if !self.expr_stale_since(arr, env, rhs_since) {
                if let Some(ap) = self.path(arr) {
                    if ap != dst {
                        env.add_eq(Atom::Len(dst), Atom::Len(ap), 0);
                    }
                } else if let ExprKind::Array(elems) = &unwrap_trivial(arr).kind {
                    env.add_eq(Atom::Len(dst), Atom::Zero, elems.len() as i128);
                }
            }
        } else if let Some((d_expr, k_expr)) = self.dict_insert_target(rhs) {
            env.add_edge(Atom::Zero, Atom::Len(dst), -1);
            let trusted_key = self.trusted_ord_key_ty(self.typed.expr_types.get(&k_expr.id));
            if trusted_key && !self.expr_stale_since(d_expr, env, rhs_since) {
                if let Some(dp) = self.path(d_expr) {
                    if dp != dst {
                        let keys: Vec<KeyAtom> = env
                            .has_key
                            .iter()
                            .filter_map(|(cp, ka)| if *cp == dp { Some(ka.clone()) } else { None })
                            .collect();
                        for ka in keys {
                            env.add_has_key(dst, ka);
                        }
                    }
                }
            }
            if trusted_key && !self.expr_stale_since(k_expr, env, rhs_since) {
                if let Some(ka) = self.key_atom(k_expr) {
                    env.add_has_key(dst, ka);
                }
            }
        } else if depth < 2 {
            // Each field gets the facts of its own expression, unless that
            // reads a local written since `rhs` started.
            let fields: Vec<(String, &Expr)> = match &rhs.kind {
                ExprKind::Tuple(items) => items.iter().enumerate().map(|(i, item)| (i.to_string(), item)).collect(),
                ExprKind::Record(fields) | ExprKind::StructLit { base: None, fields, .. } => fields.iter().map(|f| (f.name.clone(), &f.value)).collect(),
                _ => Vec::new(),
            };
            for (name, value) in fields {
                if let Some(proj) = self.extend_proj(dst.proj, &name) {
                    self.bind_place_facts(PlaceKey { root: dst.root, proj }, value, rhs_since, env, depth + 1);
                }
            }
        }
    }

    /// Record relational bounds on `Atom::Expr(e.id)` when `e` is a halving expression:
    /// - `floor_div(lo + hi, 2)` or `int::quot(lo + hi, 2)` (with `lo < hi`, and `0 <= lo` for `quot`)
    /// - `floor_div(n, k)` / `int::quot(n, k)` with constant `k >= 2` and `n > 0`
    pub(super) fn record_div_expr_bounds(&self, e: &Expr, num: &Expr, den: &Expr, is_floor: bool, env: &mut Env) {
        let den_c = match unwrap_trivial(den).kind {
            ExprKind::Int(k) => Some(k),
            _ => None,
        };
        let Some(k) = den_c else { return };
        if k < 2 {
            return;
        }
        let num_u = unwrap_trivial(num);
        if k == 2 {
            if let ExprKind::Binary(BinOp::Add, lo_e, hi_e) = &num_u.kind {
                if let (Some((u, cu)), Some((v, cv))) = (
                    self.eval_linear(lo_e, env).and_then(Linear::as_atom_offset),
                    self.eval_linear(hi_e, env).and_then(Linear::as_atom_offset),
                ) {
                    // `lo < hi`: `u - v <= cv - cu - 1`, i.e. `u - v < cv - cu`.
                    let lo_lt_hi = cv.checked_sub(cu).is_some_and(|d| env.diff_ub(u, v).is_some_and(|w| w < d));
                    let lo_nonneg = is_floor || env.diff_ub(Atom::Zero, u).is_some_and(|w| w <= cu);
                    if let (true, true, Some(neg_cu), Some(cv1)) = (lo_lt_hi, lo_nonneg, cu.checked_neg(), cv.checked_sub(1)) {
                        // `lo <= mid` and `mid < hi`.
                        env.add_edge(u, Atom::Expr(e.id), neg_cu);
                        env.add_edge(Atom::Expr(e.id), v, cv1);
                        return;
                    }
                }
            }
        }
        // General `floor_div(n, k)` / `int::quot(n, k)` with `k >= 2` and `n > 0` -> `0 <= q < n`.
        if let Some((u, cu)) = self.eval_linear(num_u, env).and_then(Linear::as_atom_offset) {
            // `n > 0`: `0 - u <= cu - 1`, i.e. `0 - u < cu`.
            if let (true, Some(cu1)) = (env.diff_ub(Atom::Zero, u).is_some_and(|w| w < cu), cu.checked_sub(1)) {
                env.add_edge(Atom::Zero, Atom::Expr(e.id), 0);
                env.add_edge(Atom::Expr(e.id), u, cu1);
            }
        }
    }

    /// Record bounds for `lo + int::quot(hi - lo, 2)` / `lo + floor_div(hi - lo, 2)` when `lo < hi`.
    pub(super) fn record_midpoint_add_bounds(&self, e: &Expr, a: &Expr, b: &Expr, env: &mut Env) {
        let Some((num, den)) = self.int_div_args(b) else { return };
        if !matches!(unwrap_trivial(den).kind, ExprKind::Int(2)) {
            return;
        }
        let ExprKind::Binary(BinOp::Sub, hi_e, lo2_e) = &unwrap_trivial(num).kind else {
            return;
        };
        let (Some((u1, cu1)), Some((u2, cu2)), Some((v, cv))) = (
            self.eval_linear(a, env).and_then(Linear::as_atom_offset),
            self.eval_linear(lo2_e, env).and_then(Linear::as_atom_offset),
            self.eval_linear(hi_e, env).and_then(Linear::as_atom_offset),
        ) else {
            return;
        };
        // `lo < hi`: `u1 - v <= cv - cu1 - 1`, i.e. `u1 - v < cv - cu1`.
        let lo_lt_hi = cv.checked_sub(cu1).is_some_and(|d| env.diff_ub(u1, v).is_some_and(|w| w < d));
        if let (true, true, Some(neg_cu1), Some(cv1)) = (u1 == u2 && cu1 == cu2, lo_lt_hi, cu1.checked_neg(), cv.checked_sub(1)) {
            // `lo <= mid < hi`!
            env.add_edge(u1, Atom::Expr(e.id), neg_cu1);
            env.add_edge(Atom::Expr(e.id), v, cv1);
        }
    }

    // The `prove_*` queries compare a shortest-path bound `w` with a
    // constant using only forms that cannot leave `i128` (`w <= c - 1` is
    // written `w < c`, and `-1 - c` never overflows), so no saturated or
    // wrapped constant can turn into a proof.

    pub(super) fn prove_linear_nonneg(&self, lin: Linear, env: &Env) -> bool {
        match lin {
            Linear::Const(c) => c >= 0,
            Linear::Single(a, c) => env.diff_ub(Atom::Zero, a).is_some_and(|w| w <= c),
            Linear::Diff(a, b, c) => env.diff_ub(b, a).is_some_and(|w| w <= c),
        }
    }

    pub(super) fn prove_linear_pos(&self, lin: Linear, env: &Env) -> bool {
        match lin {
            Linear::Const(c) => c > 0,
            Linear::Single(a, c) => env.diff_ub(Atom::Zero, a).is_some_and(|w| w < c),
            Linear::Diff(a, b, c) => env.diff_ub(b, a).is_some_and(|w| w < c),
        }
    }

    pub(super) fn prove_linear_lt(&self, lhs: Linear, rhs: Linear, env: &Env) -> bool {
        if let Some(diff) = lhs.sub(rhs) {
            return match diff {
                Linear::Const(c) => c <= -1,
                Linear::Single(a, c) => env.diff_ub(a, Atom::Zero).is_some_and(|w| w <= -1 - c),
                Linear::Diff(a, b, c) => env.diff_ub(a, b).is_some_and(|w| w <= -1 - c),
            };
        }
        // Two 4-atom diffs: `(a1 - b1 + c1) < (a2 - b2 + c2)`  <==>  `(a1 - a2) + (b2 - b1) + (c1 - c2) <= -1`.
        if let (Linear::Diff(a1, b1, c1), Linear::Diff(a2, b2, c2)) = (lhs, rhs) {
            if let (Some(d1), Some(d2)) = (env.diff_ub(a1, a2), env.diff_ub(b2, b1)) {
                let total = c1.checked_sub(c2).and_then(|c| d1.checked_add(d2)?.checked_add(c));
                return total.is_some_and(|t| t <= -1);
            }
        }
        false
    }

    pub(super) fn prove_nonneg(&self, e: &Expr, av: &AV, env: &Env) -> bool {
        if av.iv().lo.is_some_and(|l| l >= 0) {
            return true;
        }
        self.eval_linear(e, env).is_some_and(|lin| self.prove_linear_nonneg(lin, env))
    }

    pub(super) fn prove_pos(&self, e: &Expr, av: &AV, env: &Env) -> bool {
        if av.iv().lo.is_some_and(|l| l > 0) {
            return true;
        }
        self.eval_linear(e, env).is_some_and(|lin| self.prove_linear_pos(lin, env))
    }

    pub(super) fn prove_neq_zero(&self, e: &Expr, av: &AV, env: &Env) -> bool {
        let iv = av.iv();
        if iv.lo.is_some_and(|l| l > 0) || iv.hi.is_some_and(|h| h < 0) {
            return true;
        }
        let Some(lin) = self.eval_linear(e, env) else { return false };
        match lin {
            Linear::Const(c) => c != 0,
            Linear::Single(a, 0) => env.is_neq_zero(a),
            // `a + c >= 1` (`0 - a <= c - 1`) or `a + c <= -1` (`a <= -1 - c`).
            Linear::Single(a, c) => {
                env.diff_ub(Atom::Zero, a).is_some_and(|w| w < c) || env.diff_ub(a, Atom::Zero).is_some_and(|w| w <= -1 - c)
            }
            Linear::Diff(a, b, c) => env.diff_ub(b, a).is_some_and(|w| w < c) || env.diff_ub(a, b).is_some_and(|w| w <= -1 - c),
        }
    }

    pub(super) fn prove_lt_len_iv(&self, idx_av: &AV, base: &Expr, env: &Env) -> bool {
        let Some(hi) = idx_av.iv().hi else { return false };
        let base = unwrap_trivial(base);
        let base = self.array_set_at_target(base).map(unwrap_trivial).unwrap_or(base);
        if let ExprKind::Array(elems) = &base.kind {
            return (hi as i128) < elems.len() as i128;
        }
        let Some(bp) = self.path(base) else { return false };
        env.diff_ub(Atom::Zero, Atom::Len(bp)).is_some_and(|w| w <= -(hi as i128) - 1)
    }

    pub(super) fn prove_lt_len(&self, idx: &Expr, idx_av: &AV, base: &Expr, env: &Env) -> bool {
        let base = unwrap_trivial(base);
        let base = self.array_set_at_target(base).map(unwrap_trivial).unwrap_or(base);
        if let ExprKind::Array(elems) = &base.kind {
            let n = elems.len() as i128;
            if idx_av.iv().hi.is_some_and(|h| (h as i128) < n) {
                return true;
            }
            return self
                .eval_linear(idx, env)
                .is_some_and(|lin| self.prove_linear_lt(lin, Linear::Const(n), env));
        }
        let Some(bp) = self.path(base) else { return false };
        let len_lin = Linear::Single(Atom::Len(bp), 0);
        if let Some(idx_lin) = self.eval_linear(idx, env) {
            if self.prove_linear_lt(idx_lin, len_lin, env) {
                return true;
            }
        }
        if let Some(hi) = idx_av.iv().hi {
            if env.diff_ub(Atom::Zero, Atom::Len(bp)).is_some_and(|w| w <= -(hi as i128) - 1) {
                return true;
            }
        }
        false
    }

    pub(super) fn prove_has_key(&self, base: &Expr, key: &Expr, env: &Env) -> bool {
        let base = unwrap_trivial(base);
        if let ExprKind::Dict(entries) = &base.kind {
            if self.trusted_ord_key_ty(self.typed.expr_types.get(&key.id)) {
                if let Some(ka) = self.key_atom(key) {
                    return entries.iter().any(|(ek, _)| self.key_atom(ek).as_ref() == Some(&ka));
                }
            }
        }
        let Some(bp) = self.path(base) else { return false };
        let Some(ka) = self.key_atom(key) else { return false };
        env.has_membership(bp, &ka)
    }

    pub(super) fn compare_symbolic(&self, op: BinOp, a: &Expr, b: &Expr, env: &Env) -> Option<bool> {
        let (Some(la), Some(lb)) = (self.eval_linear(a, env), self.eval_linear(b, env)) else {
            return None;
        };
        let diff = la.sub(lb)?;
        let (u, v, c) = match diff {
            Linear::Const(k) => {
                return Some(match op {
                    BinOp::Lt => k < 0,
                    BinOp::Le => k <= 0,
                    BinOp::Gt => k > 0,
                    BinOp::Ge => k >= 0,
                    BinOp::Eq => k == 0,
                    BinOp::Ne => k != 0,
                    _ => return None,
                });
            }
            Linear::Single(u, c) => (u, Atom::Zero, c),
            Linear::Diff(u, v, c) => (u, v, c),
        };
        // `a op b`  <==>  `u - v op rhs` with `rhs = -c`. The facts give
        // `u - v <= ub_uv` and `v - u <= ub_vu` (so `u - v >= -ub_vu`); the
        // lower bound is compared as `-ub_vu >= rhs  <==>  ub_vu <= c`, and
        // `w <= rhs - 1` as `w < rhs`, so nothing here leaves `i128`.
        let rhs = c.checked_neg()?;
        let ub_uv = env.diff_ub(u, v);
        let ub_vu = env.diff_ub(v, u);
        let le_rhs = ub_uv.is_some_and(|w| w <= rhs); // u - v <= rhs
        let lt_rhs = ub_uv.is_some_and(|w| w < rhs); // u - v < rhs
        let ge_rhs = ub_vu.is_some_and(|w| w <= c); // u - v >= rhs
        let gt_rhs = ub_vu.is_some_and(|w| w < c); // u - v > rhs
        match op {
            BinOp::Lt => {
                if lt_rhs {
                    Some(true)
                } else if ge_rhs {
                    Some(false)
                } else {
                    None
                }
            }
            BinOp::Le => {
                if le_rhs {
                    Some(true)
                } else if gt_rhs {
                    Some(false)
                } else {
                    None
                }
            }
            BinOp::Gt => {
                if gt_rhs {
                    Some(true)
                } else if le_rhs {
                    Some(false)
                } else {
                    None
                }
            }
            BinOp::Ge => {
                if ge_rhs {
                    Some(true)
                } else if lt_rhs {
                    Some(false)
                } else {
                    None
                }
            }
            BinOp::Eq => {
                if le_rhs && ge_rhs {
                    Some(true)
                } else if lt_rhs
                    || gt_rhs
                    || (v == Atom::Zero && rhs == 0 && env.is_neq_zero(u))
                    || (u == Atom::Zero && rhs == 0 && env.is_neq_zero(v))
                {
                    Some(false)
                } else {
                    None
                }
            }
            BinOp::Ne => self.compare_symbolic(BinOp::Eq, a, b, env).map(|b| !b),
            _ => None,
        }
    }

    /// Check `for` loop iterator pattern (`range(lo, hi)`, `xs.indices()`, `xs.enumerate()`)
    /// and inject sound loop-variable bounds into `env`. Any local mutated while
    /// evaluating `iter` itself (`iter_mut`) is excluded from symbolic bounds.
    pub(super) fn inject_for_bounds(
        &self,
        pat: &Pat,
        iter: &Expr,
        mut_val: &HashSet<NodeId>,
        mut_len: &HashSet<NodeId>,
        iter_mut: &HashSet<NodeId>,
        env: &mut Env,
    ) {
        let iter = unwrap_trivial(iter);
        let Some((callee, args)) = iter.resolved_call_parts(self.r) else { return };
        let atom_invariant = |a: Atom| match a {
            Atom::Zero => true,
            Atom::Local(p) => !mut_val.contains(&p.root) && !iter_mut.contains(&p.root),
            Atom::Len(p) => !mut_len.contains(&p.root) && !iter_mut.contains(&p.root),
            // Any assignment to a `String` local changes its `char_len`.
            Atom::CharLen(p) => !mut_val.contains(&p.root) && !mut_len.contains(&p.root) && !iter_mut.contains(&p.root),
            Atom::Expr(_) => false,
        };
        let first_var_in_pat = |p: &Pat| -> Option<NodeId> {
            match &p.kind {
                PatKind::Var(_) => Some(p.id),
                PatKind::As(_, _) => Some(p.id),
                _ => None,
            }
        };
        let tuple_first_var = |p: &Pat| -> Option<NodeId> {
            match &p.kind {
                PatKind::Tuple(ps) => ps.first().and_then(first_var_in_pat),
                PatKind::As(_, inner) => match &inner.kind {
                    PatKind::Tuple(ps) => ps.first().and_then(first_var_in_pat),
                    _ => None,
                },
                _ => None,
            }
        };
        // 1. `xs.indices()` / `array::indices(xs)` -> `0 <= i < len(xs)`
        // 2. `xs.enumerate()` / `array::enumerate(xs)` -> `0 <= i < len(xs)` for `(i, _)`
        let mut indices_arr: Option<&Expr> = None;
        let mut enum_arr: Option<&Expr> = None;
        if let Some(crate::infer::DotCall::Fn(ValueRef::Def(d))) = self.typed.dot_calls.get(&iter.id) {
            if self.r.def(*d).is_std && args.is_empty() {
                if let ExprKind::Field(base, _, _) = &callee.kind {
                    match self.r.def(*d).name.as_str() {
                        "array::indices" | "array__indices" => indices_arr = Some(base),
                        "array::enumerate" | "array__enumerate" => enum_arr = Some(base),
                        _ => {}
                    }
                }
            }
        } else if let Some(Res::Value(ValueRef::Def(d))) = self.r.res.get(&callee.id) {
            if self.r.def(*d).is_std && args.len() == 1 {
                match self.r.def(*d).name.as_str() {
                    "array::indices" | "array__indices" => indices_arr = Some(args[0]),
                    "array::enumerate" | "array__enumerate" => enum_arr = Some(args[0]),
                    _ => {}
                }
            }
        }
        if let Some(arr) = indices_arr {
            if let Some(idx_id) = first_var_in_pat(pat) {
                let idx_p = PlaceKey::local(idx_id);
                env.insert(idx_id, AV::Int(Iv { lo: Some(0), hi: None }));
                env.add_edge(Atom::Zero, Atom::Local(idx_p), 0);
                if let Some(ap) = self.path(arr) {
                    if !mut_len.contains(&ap.root) && !iter_mut.contains(&ap.root) {
                        env.add_edge(Atom::Local(idx_p), Atom::Len(ap), -1);
                    }
                } else if let ExprKind::Array(xs) = &unwrap_trivial(arr).kind {
                    env.add_edge(Atom::Local(idx_p), Atom::Zero, (xs.len() as i128) - 1);
                }
            }
            return;
        }
        if let Some(arr) = enum_arr {
            if let Some(idx_id) = tuple_first_var(pat) {
                let idx_p = PlaceKey::local(idx_id);
                env.insert(idx_id, AV::Int(Iv { lo: Some(0), hi: None }));
                env.add_edge(Atom::Zero, Atom::Local(idx_p), 0);
                if let Some(ap) = self.path(arr) {
                    if !mut_len.contains(&ap.root) && !iter_mut.contains(&ap.root) {
                        env.add_edge(Atom::Local(idx_p), Atom::Len(ap), -1);
                    }
                } else if let ExprKind::Array(xs) = &unwrap_trivial(arr).kind {
                    env.add_edge(Atom::Local(idx_p), Atom::Zero, (xs.len() as i128) - 1);
                }
            }
            return;
        }
        // 3. `range(lo, hi)` / `array::range(lo, hi)` -> `lo <= i` and `i < hi`
        let is_range = args.len() == 2
            && match self.r.res.get(&callee.id) {
                Some(Res::Value(ValueRef::Def(d))) => self.r.def(*d).is_std && self.r.def(*d).name == "range",
                Some(Res::Value(ValueRef::Builtin(b))) => {
                    let bi = &self.r.builtins[b.index()];
                    bi.module == Some("array") && bi.name == "range"
                }
                _ => false,
            };
        if is_range {
            if let Some(idx_id) = first_var_in_pat(pat) {
                let idx_p = PlaceKey::local(idx_id);
                let mut iv_lo: Option<i64> = None;
                let mut iv_hi: Option<i64> = None;
                if let Some((u, cu)) = self.eval_linear(args[0], env).and_then(Linear::as_atom_offset) {
                    if let (true, Some(neg_cu)) = (atom_invariant(u), cu.checked_neg()) {
                        // `u + cu <= i`  <==>  `u - i <= -cu`.
                        env.add_edge(u, Atom::Local(idx_p), neg_cu);
                        if u == Atom::Zero {
                            iv_lo = i64::try_from(cu).ok();
                        } else if let Some(w) = env.diff_ub(Atom::Zero, u) {
                            // `0 - u <= w` => `u >= -w` => `u + cu >= cu - w`.
                            iv_lo = cu.checked_sub(w).and_then(|l| i64::try_from(l).ok());
                        }
                    }
                }
                if let Some((v, cv)) = self.eval_linear(args[1], env).and_then(Linear::as_atom_offset) {
                    if let (true, Some(cv1)) = (atom_invariant(v), cv.checked_sub(1)) {
                        // `i < v + cv`  <==>  `i - v <= cv - 1`.
                        env.add_edge(Atom::Local(idx_p), v, cv1);
                        if v == Atom::Zero {
                            iv_hi = i64::try_from(cv1).ok();
                        } else if let Some(w) = env.diff_ub(v, Atom::Zero) {
                            // `v <= w` => `i <= w + cv - 1`.
                            iv_hi = w.checked_add(cv1).and_then(|h| i64::try_from(h).ok());
                        }
                    }
                }
                if iv_lo.is_some() || iv_hi.is_some() {
                    env.insert(idx_id, AV::Int(Iv { lo: iv_lo, hi: iv_hi }));
                }
            }
        }
    }

    pub(super) fn eval_block(&mut self, b: &'r Block, env: &mut Env) -> AV {
        let mut assigned = HashSet::new();
        collect_assigned_vars_block(self.r, b, &mut assigned);
        let outer_mut: Vec<NodeId> = assigned.into_iter().filter(|id| env.get(id).is_some()).collect();
        let outer_set: HashSet<NodeId> = env.map.keys().copied().collect();
        let mark = env.mark();
        let v = self.eval_block_in(b, env);
        let after: Vec<(NodeId, AV)> = outer_mut.iter().map(|id| (*id, env.get(id).cloned().unwrap_or(AV::Top))).collect();
        let mut saved_edges: Vec<(Atom, Atom, i128)> = Vec::new();
        let mut saved_nz: Vec<Atom> = Vec::new();
        let mut saved_keys: Vec<(PlaceKey, KeyAtom)> = Vec::new();
        let mut saved_field_vals: Vec<(PlaceKey, AV)> = Vec::new();
        if !outer_mut.is_empty() {
            let mut_set: HashSet<NodeId> = outer_mut.iter().copied().collect();
            let is_outer_atom = |a: Atom| match a {
                Atom::Zero => true,
                Atom::Local(p) | Atom::Len(p) | Atom::CharLen(p) => outer_set.contains(&p.root),
                Atom::Expr(_) => false,
            };
            let touches_mut = |a: Atom| match a {
                Atom::Local(p) | Atom::Len(p) | Atom::CharLen(p) => mut_set.contains(&p.root),
                _ => false,
            };
            for (&p, val) in &env.field_vals {
                if mut_set.contains(&p.root) {
                    saved_field_vals.push((p, val.clone()));
                }
            }
            for (&(u, w), &wt) in &env.edges {
                if is_outer_atom(u) && is_outer_atom(w) && (touches_mut(u) || touches_mut(w)) {
                    saved_edges.push((u, w, wt));
                }
            }
            for &a in &env.neq_zero {
                if touches_mut(a) {
                    saved_nz.push(a);
                }
            }
            for (cp, ka) in &env.has_key {
                let key_outer = match ka {
                    KeyAtom::Local(kp) => outer_set.contains(&kp.root),
                    _ => true,
                };
                if key_outer && (mut_set.contains(&cp.root) || matches!(ka, KeyAtom::Local(kp) if mut_set.contains(&kp.root))) {
                    saved_keys.push((*cp, ka.clone()));
                }
            }
        }
        env.undo(mark);
        for (id, val) in after {
            env.invalidate_var_full(id);
            env.insert(id, val);
        }
        for (p, val) in saved_field_vals {
            env.insert_place(p, val);
        }
        for (u, w, wt) in saved_edges {
            env.add_edge(u, w, wt);
        }
        for a in saved_nz {
            env.add_neq_zero(a);
        }
        for (cp, ka) in saved_keys {
            env.add_has_key(cp, ka);
        }
        v
    }

    /// [`Prover::eval_block`] leaving the block's bindings in `env`.
    pub(super) fn eval_block_in(&mut self, b: &'r Block, env2: &mut Env) -> AV {
        self.eval_block_in_flagged(b, env2).0
    }

    fn eval_block_in_flagged(&mut self, b: &'r Block, env2: &mut Env) -> (AV, bool, usize) {
        // After `with f(args);` the rest of the block is a lambda passed to
        // `f`: its tail is not the block's value (`f` decides what to
        // return), and `f` may run the rest zero or many times, so nothing
        // assumed or refined after `with` may leak out of the block.
        let mut with_mark: Option<usize> = None;
        for s in &b.stmts {
            if self.diverged {
                break;
            }
            match s {
                Stmt::Let { pat, value, .. } => {
                    let m_val = env2.mutations.len();
                    let v = if self.is_top_let_place(value) && !self.pat_may_bind_fn(pat) {
                        self.top_let_float(value)
                    } else {
                        self.eval(value, env2)
                    };
                    match &pat.kind {
                        // An alias's facts are those of the place it copies.
                        PatKind::Var(_) if self.alias(pat.id).is_some() => {}
                        PatKind::Var(_) => {
                            env2.insert(pat.id, v);
                            self.bind_expr_facts(pat.id, value, m_val, env2);
                        }
                        _ => bind_top(pat, env2),
                    }
                }
                Stmt::With { pat, expr, .. } => {
                    let (_, expr_mut) = self.eval_tracked(expr, env2);
                    // The rest of the block is the callee's continuation: it
                    // may run any number of times, and the block's value is
                    // whatever the callee returns. What follows is read as if
                    // it ran once to the end, so it proves no contract.
                    self.note_trap();
                    if self.diverged {
                        break;
                    }
                    if let Some(wc) = self.r.with_crossings.get(&expr.id) {
                        for &v in &wc.vars {
                            if env2.get(&v).is_some() {
                                env2.mutations.push(v);
                                env2.invalidate_var_full(v);
                            }
                        }
                    }
                    self.invalidate_captured_vars(env2);
                    if with_mark.is_none() {
                        with_mark = Some(env2.mark());
                    }
                    if let Some(p) = pat {
                        bind_top(p, env2);
                        if matches!(p.kind, PatKind::Var(_)) {
                            self.bind_sized_len(p.id, expr, &expr_mut, env2);
                        }
                    }
                }
                Stmt::Var { id, value, .. } => {
                    let m_val = env2.mutations.len();
                    let v = self.eval(value, env2);
                    env2.insert(*id, v);
                    self.bind_expr_facts(*id, value, m_val, env2);
                }
                Stmt::Assign { target, op, value, span } => {
                    let mut seg_idx_vals: Vec<(usize, &Expr, AV, usize)> = Vec::new();
                    for (si, seg) in target.segs.iter().enumerate() {
                        if let PlaceSeg::Index(i) = seg {
                            let m_i = env2.mutations.len();
                            let iv = self.eval(i, env2);
                            seg_idx_vals.push((si, i, iv, m_i));
                        }
                    }
                    let m_val = env2.mutations.len();
                    let v = self.eval(value, env2);
                    let root_base = match self.r.res.get(&target.id) {
                        Some(Res::Local(LocalId(base))) => Some(*base),
                        _ => None,
                    };
                    let root_ty = root_base
                        .and_then(|base| self.typed.binder_types.get(&base))
                        .map(|t| self.typed.subst.zonk(t));
                    let is_root_array = matches!(&root_ty, Some(crate::types::Ty::Con(crate::types::TyCon::Array, _)));
                    let is_root_dict = matches!(&root_ty, Some(crate::types::Ty::Con(crate::types::TyCon::Adt(tid), _)) if self.r.modules[self.r.ty(*tid).module].is_std() && matches!(self.r.ty(*tid).name.as_str(), "Dict" | "SortedDict"));
                    // Check indexing obligations for place assignments inside
                    // `total fn` (and record every index site for `ker audit`).
                    // Runtime evaluates index operands first, then `value`, then reads `root`.
                    if self.ctx.report_calls && !seg_idx_vals.is_empty() {
                        for (si, ix, iv, m_i) in &seg_idx_vals {
                            if *si == 0 {
                                if root_base.is_some() {
                                    // `d[k] = v` on Dict/SortedDict is a total upsert!
                                    let dict_upsert = is_root_dict && op.is_none() && target.segs.len() == 1;
                                    if !dict_upsert {
                                        let synthetic_base = Expr {
                                            id: target.id,
                                            kind: ExprKind::Var(Path::simple(target.name.clone(), target.name_span)),
                                            span: target.name_span,
                                        };
                                        let idx_stale = self.expr_stale_since(ix, env2, *m_i);
                                        self.check_index_obligation(target.id, 1 + *si as u32, *span, &synthetic_base, root_ty.clone(), ix, iv, false, idx_stale, env2);
                                    }
                                }
                            } else {
                                let kind = if is_root_array { DomainKind::ArrayIndex } else { DomainKind::KeyIndex };
                                self.note_site(target.id, kind, 1 + *si as u32, false);
                                if self.ctx.in_total {
                                    self.diags.push(
                                        Diagnostic::error(
                                            "E_TOTAL_OBLIGATION",
                                            self.ctx.source,
                                            *span,
                                            format!("Cannot prove nested index assignment is in bounds inside `total fn {}`.", self.ctx.cur_fn_name),
                                        )
                                        .total_hint(&self.ctx, &[Hint::Do("guard the index check first"), Hint::Do("bind the inner collection separately"), DROP_TOTAL]),
                                    );
                                }
                            }
                        }
                    }
                    // Each value around the place is made anew, the inner
                    // ones first. Of their fields only the one assigned is
                    // known, in the innermost.
                    let rebuilt = self.typed.rebuilt.get(&target.id).map_or(&[][..], |ts| ts);
                    let mut assigned = match target.segs.last() {
                        // (Every field on the way is one of a type in `rebuilt`, none of a record.)
                        Some(PlaceSeg::Field(n, _)) if op.is_none() && target.segs.iter().filter(|s| matches!(s, PlaceSeg::Field(..))).count() == rebuilt.len() => Some(n),
                        _ => None,
                    };
                    for t in rebuilt.iter().rev() {
                        let name = assigned.take();
                        for &c in &self.r.ty(*t).ctors {
                            let names = self.r.ctor(c).field_names.as_deref().unwrap_or_default();
                            let index = name.and_then(|n| names.iter().position(|x| x == n));
                            let known = index.map(|index| KnownField { index, expr: value, val: v.clone(), stale: self.expr_stale_since(value, env2, m_val) });
                            self.check_construct(*span, c, known.as_slice(), env2);
                        }
                    }
                    self.check_dispatch_obligations(*span, None, target.id, UseAt::Expr, &[], &[], &[], env2);
                    for &(_, ix, _, _) in &seg_idx_vals {
                        self.check_dispatch_obligations(*span, None, ix.id, UseAt::Place, &[], &[], &[], env2);
                    }
                    if let Some(base) = root_base {
                        // A self-insert uses the receiver value captured by the call.
                        // Only writes during the RHS can make its key facts stale.
                        let receiver_mutated = env2.mutations[m_val..].contains(&base);
                        env2.mutations.push(base);
                        if op.is_none() && target.segs.is_empty() {
                            // Whole reassignment: handle `xs = xs.push(v)` / `xs = xs.set_at(i, v)` / `d = d.insert(k, v)` cleanly.
                            let base_p = PlaceKey::local(base);
                            let push_self = self.array_push_target(value).and_then(|a| self.path(a)) == Some(base_p);
                            let set_at_self = self.array_set_at_target(value).and_then(|a| self.path(a)) == Some(base_p);
                            let ins_self = self.dict_insert_target(value).and_then(|(d, k)| {
                                if self.path(d) == Some(base_p) {
                                    Some(k)
                                } else {
                                    None
                                }
                            });
                            if push_self {
                                env2.insert(base, AV::Top);
                                env2.invalidate_local(base);
                                env2.invalidate_len(base);
                                env2.invalidate_keys(base);
                                env2.add_edge(Atom::Zero, Atom::Len(base_p), -1);
                            } else if set_at_self {
                                env2.insert(base, AV::Top);
                                env2.invalidate_local(base);
                                if receiver_mutated {
                                    env2.invalidate_len(base);
                                }
                                env2.invalidate_keys(base);
                            } else if let Some(k_expr) = ins_self {
                                let k_stale = self.expr_stale_since(k_expr, env2, m_val);
                                let trusted_key = self.trusted_ord_key_ty(self.typed.expr_types.get(&k_expr.id));
                                let ka = if k_stale || !trusted_key { None } else { self.key_atom(k_expr) };
                                env2.insert(base, AV::Top);
                                env2.invalidate_local(base);
                                env2.invalidate_len(base);
                                if receiver_mutated || !trusted_key {
                                    env2.invalidate_keys(base);
                                }
                                env2.add_edge(Atom::Zero, Atom::Len(base_p), -1);
                                if let Some(ka) = ka {
                                    env2.add_has_key(base_p, ka);
                                }
                            } else {
                                env2.invalidate_var_full(base);
                                env2.insert(base, v);
                                self.bind_expr_facts(base, value, m_val, env2);
                            }
                        } else if op.is_none() && target.segs.len() == 1 && matches!(target.segs[0], PlaceSeg::Index(_)) {
                            let base_p = PlaceKey::local(base);
                            if is_root_array {
                                // `xs[i] = v` preserves `len(xs)`!
                                env2.insert(base, AV::Top);
                                env2.invalidate_local(base);
                            } else if is_root_dict {
                                // `d[k] = v` preserves existing keys and establishes `d.contains(k)` & `len(d) >= 1`
                                // unless `value` mutated a local referenced by `k` (or `k` itself mutated it)
                                // or the key type has a hand-written / generic `Ord` impl.
                                let (trusted_key, ka) = match (&target.segs[0], seg_idx_vals.first()) {
                                    (PlaceSeg::Index(k_expr), Some((_, _, _, m_k))) => {
                                        let trusted = self.trusted_ord_key_ty(self.typed.expr_types.get(&k_expr.id));
                                        let ka = if trusted && !self.expr_stale_since(k_expr, env2, *m_k) {
                                            self.key_atom(k_expr)
                                        } else {
                                            None
                                        };
                                        (trusted, ka)
                                    }
                                    _ => (false, None),
                                };
                                env2.insert(base, AV::Top);
                                env2.invalidate_local(base);
                                env2.invalidate_len(base);
                                if !trusted_key {
                                    env2.invalidate_keys(base);
                                }
                                env2.add_edge(Atom::Zero, Atom::Len(base_p), -1);
                                if let Some(ka) = ka {
                                    env2.add_has_key(base_p, ka);
                                }
                            } else {
                                env2.invalidate_var_full(base);
                            }
                        } else {
                            env2.invalidate_var_full(base);
                        }
                    }
                    self.note_trap();
                }
                Stmt::Fn(f) => {
                    let m = env2.mark();
                    // Its body is checked as its own function, under the
                    // walk's reporting mode, source and givens.
                    let is_total = self.r.must_finish(f).is_some();
                    let decreases = f.contracts.iter().find(|c| is_total && c.kind == ContractKind::Decreases).map(|dc| TotalDecreases {
                        def: None,
                        local_id: Some(f.id),
                        fn_name: f.name.clone(),
                        params: &f.params,
                        measure: &dc.expr,
                    });
                    let ctx = Ctx {
                        in_total: is_total,
                        cur_fn_name: f.name.clone(),
                        cur_decreases: decreases,
                        may_lift_requires: true,
                        trait_total: None,
                        decreases_all_proved: true,
                        ..self.ctx.clone()
                    };
                    self.scoped(ctx, |p| {
                        p.in_callable(false, env2, |p, env| {
                            for prm in &f.params {
                                env.insert(prm.id, AV::Top);
                            }
                            p.not_run(|p| {
                                p.check_entry_contracts(f, env);
                                let result = p.eval_fn_body(&f.body, &f.contracts, &mut env.clone());
                                p.check_exit_contracts(f, env, &result);
                            })
                        })
                    });
                    env2.undo(m);
                }
                Stmt::Expr(x) => {
                    if let ExprKind::Assert(c) = &x.kind {
                        let (cv, c_mut) = self.eval_tracked(c, env2);
                        self.check_total_assert(x.id, x.span, c, &cv);
                        if cv != AV::Bool(Some(true)) {
                            self.note_trap();
                        }
                        if !self.diverged {
                            self.assume_guarded(c, true, env2, &c_mut);
                        }
                    } else {
                        self.eval(x, env2);
                    }
                }
            }
        }
        let tail_since = env2.mutations.len();
        let v = if self.diverged {
            AV::Top
        } else {
            match &b.tail {
                Some(t) => self.eval(t, env2),
                None => AV::Top,
            }
        };
        if let Some(m) = with_mark {
            env2.undo(m);
            self.diverged = false;
            (AV::Top, true, tail_since)
        } else {
            (v, false, tail_since)
        }
    }

    /// Whether `e` is a pure chain of `ExprKind::Field`s (possibly empty) rooted
    /// at a top-level `DefKind::Let` binding. Reading only function-free data
    /// out of such a place carries no code into the reader, so the binding's
    /// initializer need not be checked there.
    fn is_top_let_place(&self, e: &Expr) -> bool {
        let mut cur = unwrap_trivial(e);
        while let ExprKind::Field(base, _, _) = &cur.kind {
            if self.typed.dot_calls.contains_key(&cur.id) {
                return false;
            }
            cur = unwrap_trivial(base);
        }
        matches!(cur.kind, ExprKind::Var(_))
            && matches!(
                self.r.res.get(&cur.id),
                Some(Res::Value(ValueRef::Def(d))) if self.r.def(*d).kind == DefKind::Let
            )
    }

    /// The value of `e` when it names a top-level `let` of type `Float`: its
    /// initializer's, which runs once before anything reads it.
    fn top_let_float(&mut self, e: &Expr) -> AV {
        let e = unwrap_trivial(e);
        let Some(&Res::Value(ValueRef::Def(d))) = self.r.res.get(&e.id) else { return AV::Top };
        let ItemKind::Let(l) = &self.r.item(d).kind else { return AV::Top };
        if !self.is_float(e) || self.in_progress.contains(&d) {
            return AV::Top;
        }
        if let Some(v) = self.let_values.get(&d) {
            return v.clone();
        }
        self.in_progress.push(d);
        let ctx = Ctx { report_calls: false, in_total: false, cur_decreases: None, ..self.ctx.clone() };
        let n_diags = self.diags.len();
        let (v, _) = self.scoped(ctx, |p| p.not_run(|p| p.eval(&l.value, &mut Env::new())));
        self.diags.truncate(n_diags);
        self.in_progress.pop();
        self.let_values.insert(d, v.clone());
        v
    }

    /// Whether `e` is a pure non-empty chain of `ExprKind::Field`s rooted at a
    /// top-level `DefKind::Let` binding.
    fn is_top_let_field_chain(&self, e: &Expr) -> bool {
        matches!(unwrap_trivial(e).kind, ExprKind::Field(..)) && self.is_top_let_place(e)
    }

    /// Whether any variable bound by `pat` has a type that may contain a callable.
    fn pat_may_bind_fn(&self, pat: &Pat) -> bool {
        pat.binders().into_iter().any(|(id, _)| {
            self.typed.binder_types.get(&id).is_none_or(|t| {
                let z = self.typed.subst.zonk(t);
                crate::infer::payload::may_hold_fn(self.r, self.typed, &z, false, &[])
            })
        })
    }

    pub(super) fn eval(&mut self, e: &'r Expr, env: &mut Env) -> AV {
        let (av, dispatch_checked) = self.eval_inner(e, env);
        if !dispatch_checked {
            // Default-on check for any expression-level trait dispatch site
            // (`ToError` on `Call`/`Pipe`/`Try`/`Resume`, `Ord` on `Dict`, etc.)
            // that did not already run a direct-argument check in `eval_inner`.
            self.check_dispatch_obligations(e.span, None, e.id, UseAt::Expr, &[], &[], &[], env);
        }
        av
    }

    fn eval_inner(&mut self, e: &'r Expr, env: &mut Env) -> (AV, bool) {
        match &e.kind {
            // An integer literal at another type (`1` at `Float`, a user
            // `FromInt` type) is not an `Int` (see [`Prover::is_int`]).
            ExprKind::Int(n) if self.is_int(e) => (AV::Int(Iv::konst(*n)), true),
            ExprKind::Int(n) if self.is_float(e) => (AV::Float(FIv::from_int(Iv::konst(*n))), true),
            ExprKind::Float(f) if self.is_float(e) => (AV::Float(FIv::point(*f)), true),
            ExprKind::Int(n) => {
                if self.r.dispatch(e.id).is_some() {
                    let arg_vals = [AV::Int(Iv::konst(*n))];
                    self.check_dispatch_obligations(e.span, Some(e), e.id, UseAt::Expr, &[e], &arg_vals, &[false], env);
                    if self.dispatches_user_impl(e.id) {
                        self.note_trap();
                    }
                }
                (AV::Top, true)
            }
            ExprKind::Float(_) => {
                if self.r.dispatch(e.id).is_some() {
                    let arg_vals = [AV::Top];
                    self.check_dispatch_obligations(e.span, Some(e), e.id, UseAt::Expr, &[e], &arg_vals, &[false], env);
                    if self.dispatches_user_impl(e.id) {
                        self.note_trap();
                    }
                }
                (AV::Top, true)
            }
            ExprKind::Bool(b) => (AV::Bool(Some(*b)), true),
            ExprKind::BigInt(_) | ExprKind::Str(_) | ExprKind::Unit | ExprKind::Comprehension { .. } => (AV::Top, false),
            ExprKind::Hole(_) => {
                // Running into a hole traps.
                self.note_trap();
                (AV::Top, true)
            }
            ExprKind::Var(_) => {
                self.check_total_fn_value(e);
                let av = match self.path(e) {
                    Some(p) => env.get_place(p).cloned().unwrap_or(AV::Top),
                    None => self.top_let_float(e),
                };
                (av, true)
            }
            ExprKind::Ctor(_) => {
                match self.r.res.get(&e.id) {
                    Some(Res::Value(ValueRef::Ctor(c))) if self.r.ctor(*c).fields.is_empty() => self.check_construct(e.span, *c, &[], env),
                    _ => self.check_total_fn_value(e),
                }
                (AV::Top, true)
            }
            ExprKind::Unary(UnOp::Neg, x) => {
                let v = self.eval(x, env);
                let arg_vals = [v.clone()];
                self.check_dispatch_obligations(e.span, Some(e), e.id, UseAt::Expr, &[x], &arg_vals, &[false], env);
                match self.operand_ty(e) {
                    Some(t) if t == crate::types::Ty::int() => {
                        // `-x` overflows only for the minimum Int (outside `total fn` domain obligations).
                        if v.iv().lo.is_none_or(|l| l == i64::MIN) {
                            self.note_overflow_trap();
                        }
                    }
                    Some(t) if t == crate::types::Ty::float() => {}
                    _ => self.note_trap(),
                }
                let av = match v {
                    AV::Int(i) => AV::Int(i.neg()),
                    AV::Float(f) => AV::Float(f.neg()),
                    _ => AV::Top,
                };
                (av, true)
            }
            ExprKind::Unary(UnOp::Not, x) => {
                let av = match self.eval(x, env) {
                    AV::Bool(b) => AV::Bool(b.map(|v| !v)),
                    _ => AV::Top,
                };
                (av, true)
            }
            ExprKind::Binary(BinOp::Pipe, ..) | ExprKind::Call(..) => {
                let mut checked = false;
                let av = self.call(e, env, &mut checked);
                (av, checked)
            }
            ExprKind::Binary(op, a, b) => {
                match op {
                    BinOp::And | BinOp::Or => return (self.eval_short_circuit(op, a, b, env), true),
                    _ => {}
                }
                let m_a = env.mutations.len();
                let x = self.eval(a, env);
                let m_b = env.mutations.len();
                let y = self.eval(b, env);
                let a_stale = self.expr_stale_since(a, env, m_a);
                let b_stale = self.expr_stale_since(b, env, m_b);
                if *op == BinOp::Mod {
                    self.check_nonzero_divisor(e.id, e.span, "%", b, &y, b_stale, env);
                    // Floored `%` by a positive `Int` is in `0..b` and cannot
                    // trap (only `b == 0` and `MIN % -1` could).
                    let b_pos = if b_stale { y.iv().lo.is_some_and(|l| l > 0) } else { self.prove_pos(b, &y, env) };
                    if self.is_int(e) && b_pos {
                        env.add_edge(Atom::Zero, Atom::Expr(e.id), 0);
                        if !b_stale {
                            let below_b = self.eval_linear(b, env).and_then(Linear::as_atom_offset).and_then(|(ba, bc)| Some((ba, bc.checked_sub(1)?)));
                            if let Some((ba, bc1)) = below_b {
                                env.add_edge(Atom::Expr(e.id), ba, bc1);
                            }
                        }
                        return (AV::Int(Iv { lo: Some(0), hi: y.iv().hi.and_then(|h| h.checked_sub(1)) }), true);
                    }
                    // Modulo by zero traps.
                    self.note_trap();
                    return (AV::Top, true);
                }
                if *op == BinOp::Add && env.mutations.len() == m_a {
                    self.record_midpoint_add_bounds(e, a, b, env);
                }
                if matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne | BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Concat) {
                    let arg_vals = [x.clone(), y.clone()];
                    self.check_dispatch_obligations(e.span, Some(e), e.id, UseAt::Expr, &[a, b], &arg_vals, &[a_stale, b_stale], env);
                }
                if matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne)
                    && self.compare_may_trap(self.typed.expr_types.get(&a.id))
                {
                    self.note_trap();
                }
                // `@` is `tensor::matmul`, which traps on a shape mismatch.
                if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Concat | BinOp::MatMul) {
                    use crate::types::{Ty, TyCon};
                    match self.operand_ty(e) {
                        // Checked Int arithmetic traps on overflow (outside `total fn` domain obligations).
                        Some(t) if t == Ty::int() => {
                            if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul) {
                                if int_may_overflow(*op, x.iv(), y.iv()) {
                                    self.note_overflow_trap();
                                }
                            } else {
                                self.note_trap();
                            }
                        }
                        // IEEE Float arithmetic and String/Array `++` never trap.
                        Some(Ty::Con(TyCon::Float | TyCon::String | TyCon::Array, _)) => {}
                        // A user `impl` (or an unknown instance) may do anything.
                        _ => self.note_trap(),
                    }
                }
                let sym = !a_stale && !b_stale;
                let av = match (op, x, y) {
                    (BinOp::Add, AV::Int(p), AV::Int(q)) => AV::Int(p.add(q)),
                    (BinOp::Sub, AV::Int(p), AV::Int(q)) => AV::Int(p.sub(q)),
                    (BinOp::Mul, AV::Int(p), AV::Int(q)) => AV::Int(p.mul(q)),
                    (BinOp::Add, AV::Float(p), AV::Float(q)) => AV::Float(p.add(q)),
                    (BinOp::Sub, AV::Float(p), AV::Float(q)) => AV::Float(p.sub(q)),
                    (BinOp::Mul, AV::Float(p), AV::Float(q)) => AV::Float(p.mul(q)),
                    (BinOp::Div, AV::Float(p), AV::Float(q)) => AV::Float(p.div(q)),
                    (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne, AV::Float(p), AV::Float(q)) => AV::Bool(FIv::compare(*op, p, q)),
                    (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne, AV::Int(p), AV::Int(q)) => {
                        AV::Bool(compare(*op, p, q).or_else(|| if sym { self.compare_symbolic(*op, a, b, env) } else { None }))
                    }
                    (BinOp::Eq, AV::Bool(Some(p)), AV::Bool(Some(q))) => AV::Bool(Some(p == q)),
                    (BinOp::Ne, AV::Bool(Some(p)), AV::Bool(Some(q))) => AV::Bool(Some(p != q)),
                    (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne, _, _) => {
                        AV::Bool(if sym { self.compare_symbolic(*op, a, b, env) } else { None })
                    }
                    _ => AV::Top,
                };
                (av, true)
            }
            ExprKind::If(c, then, els) => (self.eval_if(c, then, els.as_deref(), env), false),
            ExprKind::Match(s, arms) => (self.eval_match(s, arms, env), false),
            ExprKind::Block(b) => (self.eval_block(b, env), false),
            ExprKind::Lambda(params, body) => {
                let m = env.mark();
                let mut_mark = env.mutations.len();
                self.in_callable(true, env, |p, env| {
                    for prm in params {
                        env.insert(prm.id, AV::Top);
                    }
                    p.not_run(|p| p.eval_block(body, env));
                });
                env.mutations.truncate(mut_mark);
                env.undo(m);
                (AV::Top, true)
            }
            ExprKind::Handle(body, h) => {
                // `state s = init` runs once before the handled body and clauses.
                if let Some((_, _, init)) = &h.state {
                    self.eval(init, env);
                    if self.diverged {
                        return (AV::Top, true);
                    }
                }
                // Handlers run arbitrary clauses; assume the worst and
                // invalidate any outer `var` mutated inside the handler.
                self.note_trap();
                self.invalidate_captured_vars(env);
                let mut mutated = HashSet::new();
                collect_assigned_vars_expr(self.r, body, &mut mutated);
                if let Some((_, rb)) = &h.ret {
                    collect_assigned_vars_expr(self.r, rb, &mut mutated);
                }
                for c in &h.clauses {
                    collect_assigned_vars_expr(self.r, &c.body, &mut mutated);
                }
                if let Some(fin) = &h.finally {
                    collect_assigned_vars_expr(self.r, &fin.body, &mut mutated);
                }
                let outer_mut: Vec<NodeId> = mutated.into_iter().filter(|id| env.get(id).is_some()).collect();
                for &id in &outer_mut {
                    env.mutations.push(id);
                    env.invalidate_var_full(id);
                }
                let m_state = env.mark();
                if let Some((id, _, _)) = &h.state {
                    env.insert(*id, AV::Top);
                }
                {
                    let m = env.mark();
                    self.diverged = false;
                    self.eval(body, env);
                    env.undo(m);
                }
                if let Some((p, rb)) = &h.ret {
                    let m = env.mark();
                    self.diverged = false;
                    bind_top(p, env);
                    self.eval(rb, env);
                    env.undo(m);
                }
                for c in &h.clauses {
                    let m = env.mark();
                    self.diverged = false;
                    for p in &c.params {
                        bind_top(p, env);
                    }
                    if h.state.is_some() {
                        // A mutable local of the clause. Branches and loops
                        // only forget facts about locals `env` knows.
                        env.insert(c.state_id, AV::Top);
                    }
                    self.eval(&c.body, env);
                    env.undo(m);
                }
                if let Some(fin) = &h.finally {
                    let m = env.mark();
                    self.diverged = false;
                    self.eval(&fin.body, env);
                    env.undo(m);
                }
                env.undo(m_state);
                for &id in &outer_mut {
                    env.invalidate_var_full(id);
                }
                self.diverged = false;
                (AV::Top, false)
            }
            ExprKind::Field(b, _, _) => {
                if self.is_top_let_field_chain(e) && self.typed.expr_types.get(&e.id).is_some_and(|t| !crate::infer::payload::may_hold_fn(self.r, self.typed, t, false, &[])) {
                    return (AV::Top, true);
                }
                self.eval(b, env);
                if let Some(p) = self.path(e) {
                    return (env.get_place(p).cloned().unwrap_or(AV::Top), true);
                }
                (AV::Top, true)
            }
            ExprKind::Index(a, i) => {
                let m_a = env.mutations.len();
                let av = self.eval(a, env);
                let m_i = env.mutations.len();
                let iv = self.eval(i, env);
                let a_stale = self.expr_stale_since(a, env, m_a);
                let i_stale = self.expr_stale_since(i, env, m_i);
                let base_ty = self.typed.expr_types.get(&a.id).map(|t| self.typed.subst.zonk(t));
                self.check_index_obligation(e.id, 0, e.span, a, base_ty, i, &iv, a_stale, i_stale, env);
                let arg_vals = [av, iv];
                self.check_dispatch_obligations(e.span, Some(e), e.id, UseAt::Expr, &[a, i], &arg_vals, &[a_stale, i_stale], env);
                // Out-of-bounds indexing traps.
                self.note_trap();
                (AV::Top, true)
            }
            ExprKind::Record(fs) => {
                for f in fs {
                    self.eval(&f.value, env);
                }
                (AV::Top, false)
            }
            ExprKind::RecordUpdate(b, fs) => {
                self.eval(b, env);
                for f in fs {
                    self.eval(&f.value, env);
                }
                (AV::Top, false)
            }
            ExprKind::Array(xs) | ExprKind::Tuple(xs) | ExprKind::Resume(xs) => {
                for x in xs {
                    self.eval(x, env);
                }
                if matches!(e.kind, ExprKind::Resume(_)) {
                    // `resume` runs the rest of the handled body, which may
                    // assign any `var` captured across the handler.
                    self.invalidate_captured_vars(env);
                    self.note_trap();
                }
                (AV::Top, false)
            }
            ExprKind::Ascribe(x, _) => (self.eval(x, env), false),
            ExprKind::Assert(c) => {
                let cv = self.eval(c, env);
                self.check_total_assert(e.id, e.span, c, &cv);
                if cv != AV::Bool(Some(true)) {
                    self.note_trap();
                }
                (AV::Top, false)
            }
            ExprKind::Return(opt_e) => {
                let rv = match opt_e {
                    Some(x) => self.eval(x, env),
                    None => AV::Top,
                };
                self.returned = Some(match self.returned.take() {
                    Some(prev) => prev.join(rv),
                    None => rv,
                });
                self.diverged = true;
                (AV::Top, true)
            }
            ExprKind::While { cond, body } => (self.eval_while(cond, body, env), false),
            ExprKind::For { pat, iter, body } => {
                let (_, iter_mut) = self.eval_tracked(iter, env);
                if self.diverged {
                    return (AV::Top, true);
                }
                self.check_dispatch_obligations(e.span, None, e.id, UseAt::Expr, &[], &[], &[], env);
                let (mut_val, mut_len, mut_keys) = collect_mutated_kinds_block(self.r, self.typed, body);
                let invalidate_loop_vars = |env: &mut Env| {
                    for &id in &mut_val {
                        if env.get(&id).is_some() {
                            env.insert(id, AV::Top);
                            env.invalidate_local(id);
                        }
                    }
                    for &id in &mut_len {
                        env.invalidate_len(id);
                    }
                    for &id in &mut_keys {
                        env.invalidate_keys(id);
                    }
                };
                invalidate_loop_vars(env);
                let m = env.mark();
                bind_top(pat, env);
                self.diverged = false;
                if self.enter(env, |p, env| p.inject_for_bounds(pat, iter, &mut_val, &mut_len, &iter_mut, env)) {
                    self.eval_block(body, env);
                }
                env.undo(m);
                invalidate_loop_vars(env);
                self.diverged = false;
                self.note_trap();
                (AV::Top, true)
            }
            ExprKind::Interp(parts) => {
                for part in parts {
                    if let InterpPart::Expr { expr, spec } = part {
                        let ev = self.eval(expr, env);
                        let ety = self.typed.expr_types.get(&expr.id);
                        // Inference checks a spec on a known type; one on a type
                        // parameter traps if instantiated at a type it doesn't fit.
                        let zty = ety.map(|t| self.typed.subst.zonk(t)).filter(|t| crate::fmt_spec::FmtTypeKind::of(t) == crate::fmt_spec::FmtTypeKind::Unknown);
                        if let (Some(sp), Some(zty)) = (spec, zty) {
                            if let Err(reason) = crate::fmt_spec::validate_spec_str(sp, crate::fmt_spec::FmtTypeKind::Unknown) {
                                self.note_trap();
                                if self.ctx.report_calls && self.ctx.in_total {
                                    let what = crate::fmt_spec::operand_label(expr);
                                    let shown = crate::types::TyPrinter::new(self.r, &self.typed.subst).ty(&zty);
                                    self.diags.push(
                                        Diagnostic::error(
                                            "E_TOTAL_OBLIGATION",
                                            self.ctx.source,
                                            expr.span,
                                            format!(
                                                "In `total fn {}`, {what} has type `{shown}`, which may be a type that the format specifier `{sp}` doesn't fit ({reason}).",
                                                self.ctx.cur_fn_name
                                            ),
                                        )
                                        .total_hint(
                                            &self.ctx,
                                            &[
                                                Hint::Do(&format!("only width, fill and alignment fit every type ({}): use one of those", crate::fmt_spec::FmtTypeKind::Unknown.examples())),
                                                Hint::Do(&format!("give {what} a concrete type")),
                                                DROP_TOTAL,
                                            ],
                                        ),
                                    );
                                }
                            }
                        }
                        let arg_vals = [ev];
                        self.check_dispatch_obligations(expr.span, Some(expr), expr.id, UseAt::Interp, &[expr], &arg_vals, &[false], env);
                    }
                }
                self.note_trap();
                (AV::Top, true)
            }
            ExprKind::Try(x) => {
                self.eval(x, env);
                self.note_trap();
                (AV::Top, false)
            }
            ExprKind::NamedArg { value, .. } => (self.eval(value, env), false),
            ExprKind::StructLit { base, fields, .. } => {
                if let Some(b) = base {
                    self.eval(b, env);
                }
                let vals: Vec<(usize, AV)> = fields.iter().map(|f| (env.mutations.len(), self.eval(&f.value, env))).collect();
                self.note_trap();
                if let Some(&c) = self.r.struct_ctor.get(&e.id) {
                    let names = self.r.ctor(c).field_names.as_deref().unwrap_or_default();
                    let known: Vec<_> = fields
                        .iter()
                        .zip(vals)
                        .filter_map(|(f, (m, val))| {
                            let index = names.iter().position(|n| *n == f.name)?;
                            Some(KnownField { index, expr: &f.value, val, stale: self.expr_stale_since(&f.value, env, m) })
                        })
                        .collect();
                    self.check_construct(e.span, c, &known, env);
                }
                (AV::Top, false)
            }
            ExprKind::Dict(entries) => {
                for (k, v) in entries {
                    self.eval(k, env);
                    self.eval(v, env);
                }
                self.note_trap();
                (AV::Top, false)
            }
            ExprKind::Break | ExprKind::Continue | ExprKind::Placeholder => (AV::Top, true),
        }
    }

    /// `a and b` / `a or b`: `b` runs only when `a` does not decide the result.
    pub(super) fn eval_short_circuit(&mut self, op: &BinOp, a: &'r Expr, b: &'r Expr, env: &mut Env) -> AV {
        let (x, a_mut) = self.eval_tracked(a, env);
        if self.diverged {
            return AV::Top;
        }
        let mut b_mut = HashSet::new();
        collect_assigned_vars_expr(self.r, b, &mut b_mut);
        let outer_mut: Vec<NodeId> = b_mut.into_iter().filter(|id| env.get(id).is_some()).collect();
        // The path on which `a` decides the result and `b` does not run.
        let decided = AV::Bool(Some(*op == BinOp::Or));
        let m = env.mark();
        let decided_end = self.enter_when(a, &x, *op == BinOp::Or, env, &a_mut).then(|| env.written(&outer_mut, m));
        env.undo(m);
        if !self.enter_when(a, &x, *op == BinOp::And, env, &a_mut) {
            env.undo(m);
            return decided;
        }
        let y = self.eval(b, env);
        let b_end = (!self.diverged).then(|| env.written(&outer_mut, m));
        env.undo(m);
        let b_always_runs = decided_end.is_none();
        self.diverged = b_always_runs && b_end.is_none();
        if let Some(end) = decided_end.into_iter().chain(b_end).reduce(Written::join) {
            env.install(&outer_mut, end);
        }
        if y == decided || (b_always_runs && matches!(y, AV::Bool(_))) { y } else { AV::Bool(None) }
    }

    /// `if c { then } else { els }`. Each path that runs to the end leaves
    /// facts about the outer locals the branches may write (a missing `else`
    /// is the path on which `c` is false and nothing is written); after the
    /// `if` those locals hold the join of them. A branch that cannot run
    /// ([`Prover::enter`]) is not walked.
    pub(super) fn eval_if(&mut self, c: &'r Expr, then: &'r Block, els: Option<&'r Expr>, env: &mut Env) -> AV {
        let (cv, c_mut) = self.eval_tracked(c, env);
        if self.diverged {
            return AV::Top;
        }
        let mut mutated = HashSet::new();
        collect_assigned_vars_block(self.r, then, &mut mutated);
        if let Some(x) = els {
            collect_assigned_vars_expr(self.r, x, &mut mutated);
        }
        let outer_mut: Vec<NodeId> = mutated.into_iter().filter(|id| env.get(id).is_some()).collect();
        // The value and the end facts of the path on which `c` is `truth`,
        // or `None` when it cannot reach the end of the `if`.
        let path = |p: &mut Self, env: &mut Env, truth: bool| -> Option<(AV, Written)> {
            let m = env.mark();
            p.diverged = !p.enter_when(c, &cv, truth, env, &c_mut);
            let v = match (truth, els) {
                _ if p.diverged => AV::Top,
                (true, _) => p.eval_block(then, env),
                (false, Some(x)) => p.eval(x, env),
                (false, None) => AV::Top,
            };
            let end = (!p.diverged).then(|| (v, env.written(&outer_mut, m)));
            env.undo(m);
            end
        };
        let ends = [true, false].map(|truth| (truth, path(self, env, truth)));
        let reached: Vec<(bool, AV, Written)> = ends.into_iter().filter_map(|(t, end)| end.map(|(v, w)| (t, v, w))).collect();
        self.diverged = reached.is_empty();
        let mut reached = reached.into_iter();
        let Some((truth, mut v, mut w)) = reached.next() else { return AV::Top };
        match reached.next() {
            Some((_, v2, w2)) => {
                v = if els.is_some() { v.join(v2) } else { AV::Top };
                w = w.join(w2);
            }
            // Only this path reaches the end, so `c` was `truth` (`if c { return }` falls through with `c` false).
            None => self.assume_guarded(c, truth, env, &c_mut),
        }
        env.install(&outer_mut, w);
        v
    }

    pub(super) fn eval_match(&mut self, s: &'r Expr, arms: &'r [Arm], env: &mut Env) -> AV {
        if !(self.is_top_let_place(s) && arms.iter().all(|a| !self.pat_may_bind_fn(&a.pat))) {
            self.eval(s, env);
        }
        if self.diverged {
            return AV::Top;
        }
        let mut mutated = HashSet::new();
        for a in arms {
            if let Some(g) = &a.guard {
                collect_assigned_vars_expr(self.r, g, &mut mutated);
            }
        }
        // An integer-literal arm pins the scrutinee path to its literal
        // (and a failed one excludes it), unless a guard may reassign its
        // root local before a later arm matches the value it held.
        let scrut_path = self.path(s).filter(|p| self.is_int(s) && !mutated.contains(&p.root));
        for a in arms {
            collect_assigned_vars_expr(self.r, &a.body, &mut mutated);
        }
        let outer_mut: Vec<NodeId> = mutated.into_iter().filter(|id| env.get(id).is_some()).collect();
        let match_mark = env.mark();
        let mut acc: Option<AV> = None;
        let mut mut_acc: Option<Written> = None;
        let mut all_div = !arms.is_empty();
        for a in arms {
            let m = env.mark();
            self.diverged = false;
            bind_top(&a.pat, env);
            if let (Some(sp), PatKind::Int(k)) = (scrut_path, &a.pat.kind) {
                let runs = self.enter(env, |_, env| {
                    let held = env.get_place(sp).cloned().unwrap_or(AV::Top).iv();
                    env.insert_place(sp, AV::Int(held.meet(Iv::konst(*k))));
                    env.add_eq(Atom::Local(sp), Atom::Zero, *k as i128);
                });
                if !runs {
                    env.undo(m);
                    continue;
                }
            }
            // The end facts of the path on which the guard is false.
            let mut guard_false: Option<(Written, HashSet<NodeId>)> = None;
            let mut guard_div = false;
            if let Some(g) = &a.guard {
                let (gv, g_mut) = self.eval_tracked(g, env);
                guard_div = self.diverged;
                if !guard_div {
                    // Later arms are tried on the path where the guard is false.
                    let g_mark = env.mark();
                    let g_end = self.enter_when(g, &gv, false, env, &g_mut).then(|| env.written(&outer_mut, m));
                    env.undo(g_mark);
                    self.diverged = !self.enter_when(g, &gv, true, env, &g_mut);
                    guard_false = g_end.map(|end| (end, g_mut));
                }
            }
            let v = if self.diverged { AV::Top } else { self.eval(&a.body, env) };
            let arm_div = self.diverged;
            let arm_after = (!arm_div).then(|| env.written(&outer_mut, m));
            env.undo(m);
            // Later arms are tried when the pattern does not match, or when it
            // does and the guard (which may write) is false; `_` always matches.
            let more = match &a.guard {
                _ if guard_div => true,
                Some(g) => match guard_false {
                    Some((g_end, g_mut)) if matches!(a.pat.kind, PatKind::Wild) => {
                        env.install(&outer_mut, g_end);
                        self.assume_guarded(g, false, env, &g_mut);
                        true
                    }
                    Some((g_end, _)) => {
                        let unmatched = env.written(&outer_mut, env.mark());
                        env.install(&outer_mut, unmatched.join(g_end));
                        true
                    }
                    None => !matches!(a.pat.kind, PatKind::Wild),
                },
                None => match (scrut_path, &a.pat.kind) {
                    // The literal did not match: refine `sp != k` for later arms.
                    (Some(sp), PatKind::Int(k)) => self.enter(env, |_, env| {
                        if *k == 0 {
                            env.add_neq_zero(Atom::Local(sp));
                        }
                        let cur = env.get_place(sp).cloned().unwrap_or(AV::Top).iv();
                        if let Some(r) = refine_with_cur(BinOp::Ne, cur, Iv::konst(*k)) {
                            env.insert_place(sp, AV::Int(cur.meet(r)));
                        }
                    }),
                    _ => true,
                },
            };
            if let Some(end) = arm_after {
                all_div = false;
                acc = Some(match acc {
                    None => v,
                    Some(p) => p.join(v),
                });
                mut_acc = Some(match mut_acc {
                    None => end,
                    Some(prev) => prev.join(end),
                });
            }
            // This arm and the ones before it take every value.
            if !more {
                break;
            }
        }
        env.undo(match_mark);
        if all_div {
            self.diverged = true;
            AV::Top
        } else {
            self.diverged = false;
            if let Some(joined) = mut_acc {
                env.install(&outer_mut, joined);
            }
            acc.unwrap_or(AV::Top)
        }
    }

    pub(super) fn eval_while(&mut self, cond: &'r Expr, body: &'r Block, env: &mut Env) -> AV {
        let mut mutated = HashSet::new();
        collect_assigned_vars_expr(self.r, cond, &mut mutated);
        collect_assigned_vars_block(self.r, body, &mut mutated);
        let outer_mut: Vec<NodeId> = mutated.into_iter().filter(|id| env.get(id).is_some()).collect();
        for &id in &outer_mut {
            env.invalidate_var_full(id);
        }
        let (cv, cond_mut) = self.eval_tracked(cond, env);
        if !self.diverged {
            let m = env.mark();
            if self.enter_when(cond, &cv, true, env, &cond_mut) {
                self.eval_block(body, env);
            }
            env.undo(m);
            for &id in &outer_mut {
                env.invalidate_var_full(id);
            }
            self.diverged = false;
        }
        self.note_trap();
        AV::Top
    }

    /// Evaluate argument `a`; when it is `kernel_arg`, as kernel code. When it
    /// is `counted`, only its length is read (see [`Prover::is_top_let_place`]).
    fn eval_arg(&mut self, a: &'r Expr, kernel_arg: Option<NodeId>, counted: Option<NodeId>, env: &mut Env) -> AV {
        if counted == Some(a.id) {
            return AV::Top;
        }
        if kernel_arg != Some(a.id) {
            return self.eval(a, env);
        }
        let outer = std::mem::replace(&mut self.allow_kernel_gather, true);
        let v = self.eval(a, env);
        self.allow_kernel_gather = outer;
        v
    }

    /// The value of an omitted dot-call argument: a call of its default's
    /// hidden function, checked like the `Def` case of [`Self::call`].
    fn default_value(&mut self, d: &crate::infer::DefaultArg) -> AV {
        let Some(f) = self.r.fn_decl(d.helper) else {
            self.note_trap();
            return AV::Top;
        };
        self.check_total_callee(d.span, f, self.r.def(d.helper).source);
        let (v, traps, domain_traps) = self.summary(d.helper);
        self.ctx.trap |= traps;
        self.ctx.domain_trap |= domain_traps;
        v
    }

    pub(super) fn call(&mut self, e: &'r Expr, env: &mut Env, dispatch_checked: &mut bool) -> AV {
        // Evaluate callee and arguments in the exact runtime order of
        // `src/lower/{expr,desugar}.rs`, tracking per-argument mutation marks so
        // an earlier argument is never queried symbolically after a later
        // subexpression mutates a local it mentions.
        let (callee, mut all_args) = e.resolved_call_parts(self.r).unwrap();
        // The kernel inference recorded for a `device::compile` (its second
        // argument) runs on the device, whose export reports its gathers'
        // and scatters' indices.
        let kernel_arg = all_args.get(1).filter(|_| self.typed.device_kernels.contains_key(&callee.id)).map(|a| a.id);
        // `len(ops)` of a top-level `let` runs none of the functions `ops` holds.
        let counted = self.len_target(e).filter(|x| self.is_top_let_place(x)).map(|x| x.id);
        // The input's mark must precede any mutations in the callee or
        // receiver, regardless of which parameter the input supplies.
        let piped = match &e.kind {
            ExprKind::Binary(BinOp::Pipe, lhs, _) => {
                let mark = env.mutations.len();
                let val = self.eval_arg(lhs, kernel_arg, counted, env);
                Some((lhs.id, mark, val))
            }
            _ => None,
        };
        let mut local_fn_id = None;
        let target = if let Some(dc) = self.typed.dot_calls.get(&e.id).copied() {
            if let ExprKind::Field(base, _, _) = &callee.kind {
                all_args.insert(0, base);
            }
            match dc {
                crate::infer::DotCall::Fn(v) => Some(v),
                crate::infer::DotCall::Method(tr, idx) => Some(ValueRef::Method(tr, idx)),
            }
        } else if !matches!(callee.kind, ExprKind::Var(_) | ExprKind::Ctor(_)) {
            self.eval(callee, env);
            self.note_trap();
            None
        } else {
            match self.r.res.get(&callee.id) {
                Some(Res::Value(v)) => Some(*v),
                Some(Res::Local(LocalId(b))) if self.local_fns.contains_key(b) => {
                    local_fn_id = Some(*b);
                    None
                }
                _ => {
                    self.note_trap();
                    None
                }
            }
        };
        let mut vals = Vec::with_capacity(all_args.len());
        let mut arg_marks = Vec::with_capacity(all_args.len());
        for &a in &all_args {
            if let Some((_, m, v)) = piped.as_ref().filter(|(id, _, _)| *id == a.id) {
                arg_marks.push(*m);
                vals.push(v.clone());
            } else {
                arg_marks.push(env.mutations.len());
                vals.push(self.eval_arg(a, kernel_arg, counted, env));
            }
        }
        // A dot-call that names or omits arguments: from here on, its
        // arguments in parameter order, each omitted one a call of its
        // default's hidden function, run after every written argument.
        let default_calls: Vec<Expr>;
        let mut all_args: Vec<&Expr> = all_args;
        if let Some(plan) = self.typed.dot_args.get(&e.id) {
            default_calls = self.typed.defaults_of(e.id).map(|d| default_call_expr(self.r, d)).collect();
            let (written, written_vals, written_marks) = (all_args, std::mem::take(&mut vals), std::mem::take(&mut arg_marks));
            all_args = Vec::with_capacity(plan.len());
            let mut defaults = default_calls.iter();
            for src in plan {
                match *src {
                    crate::infer::ArgSource::Arg(i) => {
                        // In parameter order a label has done its work: the argument is the value it names.
                        all_args.push(match &written[i].kind {
                            ExprKind::NamedArg { value, .. } => value,
                            _ => written[i],
                        });
                        vals.push(written_vals[i].clone());
                        arg_marks.push(written_marks[i]);
                    }
                    crate::infer::ArgSource::Default(d) => {
                        all_args.push(defaults.next().expect("one call per default"));
                        arg_marks.push(env.mutations.len());
                        vals.push(self.default_value(&d));
                    }
                }
            }
        }

        // A generic `std` function at a user type runs that type's impls
        // (`dict::insert` at a user key type runs its `Eq`/`Ord`), which may trap.
        if self.dispatches_user_impl(e.id) || self.dispatches_user_impl(callee.id) {
            self.note_trap();
        }

        let arg_stale: Vec<bool> = all_args
            .iter()
            .zip(&arg_marks)
            .map(|(a, &m)| self.expr_stale_since(a, env, m))
            .collect();
        if let Some(b) = local_fn_id {
            if let Some(dec) = self.ctx.cur_decreases.clone() {
                if self.measured(e, &dec) {
                    self.check_total_decreases_call(e, &dec, &all_args, &arg_stale, env);
                }
            }
            // Review S14: call-site checks for local functions too.
            let (f, f_src) = self.local_fns[&b];
            self.check_call_site(e, f, f_src, &all_args, &vals, &arg_stale, env);
            self.check_total_callee(e.span, f, f_src);
            self.invalidate_captured_vars(env);
            // Its body is not summarized (it may capture); assume a trap.
            self.note_trap();
            return AV::Top;
        }

        // Check trait-dispatch obligations on `callee.id` once for every call
        // target (including membership predicates like `dict::contains`, `d.has`,
        // and custom `Index::has` that return early below). Non-std user `Def`s
        // are checked through their own bodies (`total fn` / `check_total_callee`).
        match target {
            Some(ValueRef::Builtin(..)) | Some(ValueRef::Method(..)) => {
                self.check_dispatch_obligations(e.span, Some(e), callee.id, UseAt::Expr, &all_args, &vals, &arg_stale, env);
            }
            Some(ValueRef::Def(d)) if self.r.def(d).is_std => {
                self.check_dispatch_obligations(e.span, None, callee.id, UseAt::Expr, &[], &[], &[], env);
            }
            _ => self.check_listed(e.span, callee.id, UseAt::Expr, env),
        }

        // Check collection membership predicates (`d.contains(k)`, `c.has(k)`, `xs.has(i)`).
        if let Some((coll, key, is_array_has)) = self.membership_call(e) {
            let is_std_pred = matches!(target, Some(ValueRef::Def(d)) if is_std_domain_pred(self.r, d));
            if !is_std_pred {
                // Custom `Index::has` impl may trap or mutate captured vars.
                self.invalidate_captured_vars(env);
                self.note_trap();
            } else if !is_array_has
                && self.user_impl_may_run(self.typed.expr_types.get(&key.id), &["Eq", "Ord"])
            {
                self.note_trap();
            }
            let coll_stale = arg_stale.first().copied().unwrap_or(false);
            let key_stale = arg_stale.get(1).copied().unwrap_or(false);
            if !coll_stale {
                if is_array_has {
                    let key_av = vals.get(1).cloned().unwrap_or(AV::Top);
                    let has_key = !key_stale && self.prove_has_key(coll, key, env);
                    let nonneg = if key_stale {
                        key_av.iv().lo.is_some_and(|l| l >= 0)
                    } else {
                        self.prove_nonneg(key, &key_av, env)
                    };
                    let lt_len = if key_stale {
                        self.prove_lt_len_iv(&key_av, coll, env)
                    } else {
                        self.prove_lt_len(key, &key_av, coll, env)
                    };
                    if has_key || (nonneg && lt_len) {
                        return AV::Bool(Some(true));
                    }
                } else if !key_stale && self.prove_has_key(coll, key, env) {
                    return AV::Bool(Some(true));
                }
            }
            return AV::Bool(None);
        }

        match target {
            Some(ValueRef::Builtin(b)) => {
                let (name, module) = (self.r.builtins[b.index()].name, self.r.builtins[b.index()].module);
                self.check_builtin_domain(e.id, e.span, module, name, &all_args, &vals, &arg_stale, env);
                // Higher-order builtins (tensor comprehensions/reductions,
                // `tensor::sized`/`refine_shape`/`window`, `fs::open_*_dir`,
                // `device::open`, `prim::isolate_run`, `ad::*`) run a callback
                // body that may mutate any captured `var`.
                let takes_fn = matches!(
                    self.typed.builtin_schemes.get(b.index()).map(|s| &s.ty),
                    Some(crate::types::Ty::Fn(ps, _, _)) if ps.iter().any(ty_mentions_fn)
                );
                if takes_fn {
                    self.invalidate_captured_vars(env);
                }
                if module == Some("int") && matches!(name, "quot" | "rem") && all_args.len() == 2 {
                    let op_lbl = if name == "quot" { "int::quot" } else { "int::rem" };
                    self.check_nonzero_divisor(e.id, e.span, op_lbl, all_args[1], &vals[1], arg_stale[1], env);
                    if name == "quot" && !arg_stale[0] && !arg_stale[1] {
                        self.record_div_expr_bounds(e, all_args[0], all_args[1], false, env);
                    }
                }
                if module == Some("array") && name == "dot" && all_args.len() == 2 && self.ctx.report_calls && !self.ctx.in_total {
                    self.note_site(e.id, DomainKind::DotLength, 0, false);
                }
                if module == Some("array") && name == "dot" && all_args.len() == 2 && self.ctx.report_calls && self.ctx.in_total {
                    let proved = if arg_stale[0] || arg_stale[1] {
                        false
                    } else {
                        match (self.path(all_args[0]), self.path(all_args[1])) {
                            (Some(a), Some(b)) => {
                                env.diff_ub(Atom::Len(a), Atom::Len(b)).is_some_and(|w| w <= 0)
                                    && env.diff_ub(Atom::Len(b), Atom::Len(a)).is_some_and(|w| w <= 0)
                            }
                            _ => match (&unwrap_trivial(all_args[0]).kind, &unwrap_trivial(all_args[1]).kind) {
                                (ExprKind::Array(xs), ExprKind::Array(ys)) => xs.len() == ys.len(),
                                _ => false,
                            },
                        }
                    };
                    self.note_site(e.id, DomainKind::DotLength, 0, proved);
                    if !proved {
                        let a_s = crate::fmt::expr_to_string(all_args[0]);
                        let b_s = crate::fmt::expr_to_string(all_args[1]);
                        self.diags.push(
                            Diagnostic::error(
                                "E_TOTAL_OBLIGATION",
                                self.ctx.source,
                                e.span,
                                format!(
                                    "Cannot prove `len({a_s}) == len({b_s})` for `array::dot({a_s}, {b_s})` inside `total fn {}`.",
                                    self.ctx.cur_fn_name
                                ),
                            )
                            .total_hint(
                                &self.ctx,
                                &[
                                    Hint::Do(&format!("add a guard (`if len({a_s}) == len({b_s}) {{ ... }}`)")),
                                    Hint::Lift(&format!("lift `requires len({a_s}) == len({b_s})` into the signature")),
                                    DROP_TOTAL,
                                ],
                            ),
                        );
                    }
                }
                if builtin_may_trap(name, module, &vals) {
                    self.note_trap();
                }
                // `cmp` and `show` run the argument type's `Ord` / `Show` impl.
                let bound = match (module, name) {
                    (None, "cmp") => Some(&["Eq", "Ord"][..]),
                    (None, "show") => Some(&["Show"][..]),
                    _ => None,
                };
                if let Some(traits) = bound {
                    if all_args.iter().any(|a| self.user_impl_may_run(self.typed.expr_types.get(&a.id), traits)) {
                        self.note_trap();
                    }
                }
                if (name == "str_len" || (module.is_some() && name == "len")) && all_args.len() == 1 {
                    match &unwrap_trivial(all_args[0]).kind {
                        ExprKind::Array(xs) => return AV::Int(Iv::konst(xs.len() as i64)),
                        ExprKind::Str(s) => return AV::Int(Iv::konst(s.len() as i64)),
                        _ => {}
                    }
                }
                builtin(name, module, &vals)
            }
            // Labels are refused here, and say nothing of the constructor's fields.
            Some(ValueRef::Ctor(_)) if all_args.iter().any(|a| matches!(a.kind, ExprKind::NamedArg { .. })) => AV::Top,
            Some(ValueRef::Ctor(c)) => {
                let args = all_args.iter().zip(&vals).zip(&arg_stale).enumerate();
                let known: Vec<_> = args.map(|(index, ((&expr, val), &stale))| KnownField { index, expr, val: val.clone(), stale }).collect();
                self.check_construct(e.span, c, &known, env);
                AV::Top
            }
            Some(ValueRef::Method(tr, idx)) => {
                if is_builtin_len_call(self.r, self.typed, tr, all_args.first().copied()) {
                    if let Some(arg0) = all_args.first() {
                        if self.is_range_ty(arg0) {
                            // `range::len` only traps on `Int` subtraction overflow.
                            self.note_overflow_trap();
                        }
                        match &unwrap_trivial(arg0).kind {
                            ExprKind::Array(xs) => return AV::Int(Iv::konst(xs.len() as i64)),
                            ExprKind::Str(s) => return AV::Int(Iv::konst(s.len() as i64)),
                            _ => {}
                        }
                    }
                    return AV::Int(Iv { lo: Some(0), hi: None });
                }
                let ti = self.r.trait_(tr);
                let is_index = self.r.modules[ti.module].is_std()
                    && ti.name == "Index"
                    && ti.methods.get(idx as usize).is_some_and(|m| m.name == "index")
                    && all_args.len() == 2;
                let is_set_at = self.r.modules[ti.module].is_std()
                    && ti.name == "IndexSet"
                    && ti.methods.get(idx as usize).is_some_and(|m| m.name == "set_at")
                    && all_args.len() == 3;
                let is_float_sqrt = self.r.modules[ti.module].is_std()
                    && ti.name == "Real"
                    && ti.methods.get(idx as usize).is_some_and(|m| m.name == "sqrt")
                    && all_args.first().is_some_and(|x| self.is_float(x));
                if is_index || is_set_at {
                    let base_ty = self.typed.expr_types.get(&all_args[0].id).map(|t| self.typed.subst.zonk(t));
                    let is_dict_upsert = is_set_at
                        && matches!(
                            &base_ty,
                            Some(crate::types::Ty::Con(crate::types::TyCon::Adt(tid), _))
                                if self.r.modules[self.r.ty(*tid).module].is_std()
                                    && matches!(self.r.ty(*tid).name.as_str(), "Dict" | "SortedDict")
                        );
                    if !is_dict_upsert {
                        self.check_index_obligation(e.id, 0, e.span, all_args[0], base_ty, all_args[1], &vals[1], arg_stale[0], arg_stale[1], env);
                    }
                }
                if is_float_sqrt {
                    // `std`'s square root of a `Float` runs no user code
                    // and never traps (a negative gives NaN).
                    return match &vals[..] {
                        [AV::Float(x)] => x.sqrt().map_or(AV::Top, AV::Float),
                        _ => AV::Top,
                    };
                }
                self.invalidate_captured_vars(env);
                self.note_trap();
                AV::Top
            }
            Some(ValueRef::Def(d)) if matches!(self.r.def(d).kind, DefKind::Fn) => {
                if let Some(dec) = self.ctx.cur_decreases.clone() {
                    if self.measured(e, &dec) {
                        self.check_total_decreases_call(e, &dec, &all_args, &arg_stale, env);
                    }
                }
                let Some(f) = self.r.fn_decl(d) else {
                    self.invalidate_captured_vars(env);
                    self.note_trap();
                    return AV::Top;
                };
                let is_with = self.typed.with_info.contains_key(&e.id);
                if vals.len() + (is_with as usize) != f.params.len() {
                    self.invalidate_captured_vars(env);
                    self.note_trap();
                    return AV::Top;
                }
                self.check_call_site(e, f, self.r.def(d).source, &all_args, &vals, &arg_stale, env);
                self.check_total_callee(e.span, f, self.r.def(d).source);
                if self.r.def(d).is_std {
                    match (self.r.def(d).name.as_str(), all_args.as_slice()) {
                        ("shared__new" | "shared::new", [v]) => {
                            let vty = self.typed.expr_types.get(&v.id).map(|t| self.typed.subst.zonk(t));
                            self.check_shared_domain(e.span, false, vty.as_ref());
                        }
                        ("shared__swap" | "shared::swap", [_, v]) => {
                            let vty = self.typed.expr_types.get(&v.id).map(|t| self.typed.subst.zonk(t));
                            self.check_shared_domain(e.span, true, vty.as_ref());
                        }
                        _ => {}
                    }
                }
                if self.r.def(d).is_std && self.r.def(d).name == "floor_div" && all_args.len() == 2 && !arg_stale[0] && !arg_stale[1] {
                    self.record_div_expr_bounds(e, all_args[0], all_args[1], true, env);
                }
                if self.r.def(d).is_std
                    && matches!(
                        self.r.def(d).name.as_str(),
                        "dict::len"
                            | "sorted_dict::len"
                            | "set::len"
                            | "list::len"
                            | "range::len"
                            | "dict__len"
                            | "sorted_dict__len"
                            | "set__len"
                            | "list__len"
                            | "range__len"
                    )
                {
                    if matches!(self.r.def(d).name.as_str(), "range::len" | "range__len") {
                        self.note_overflow_trap();
                    }
                    return AV::Int(Iv { lo: Some(0), hi: None });
                }
                let is_pure_first_order_std = self.r.def(d).is_std
                    && (self.r.def(d).name == "floor_div" || is_std_domain_pred(self.r, d));
                if !is_pure_first_order_std {
                    self.invalidate_captured_vars(env);
                }
                let (v, body_traps, body_domain_traps) = self.summary(d);
                if body_traps {
                    self.ctx.trap = true;
                }
                if body_domain_traps {
                    self.ctx.domain_trap = true;
                }
                // `std`'s `min` and `max` at `Int` or `Float` compare by
                // Ker's order.
                let name = self.r.def(d).name.as_str();
                match (self.r.def(d).is_std && matches!(name, "min" | "max"), &vals[..]) {
                    (true, [a, b]) if self.is_int(e) => AV::Int(if name == "min" { a.iv().min(b.iv()) } else { a.iv().max(b.iv()) }),
                    (true, [a, b]) if self.is_float(e) => {
                        let fiv = |v: &AV| if let AV::Float(f) = v { *f } else { FIv::TOP };
                        AV::Float(if name == "min" { fiv(a).min(fiv(b)) } else { fiv(a).max(fiv(b)) })
                    }
                    _ => v,
                }
            }
            Some(ValueRef::Def(d)) if self.r.def(d).kind == DefKind::Let => {
                self.check_total_let_value(e.span, d);
                self.invalidate_captured_vars(env);
                self.note_trap();
                AV::Top
            }
            Some(ValueRef::Op(op)) if is_rand_int_op(self.r, op) => {
                if all_args.len() == 2 {
                    self.check_rand_int_domain(e.span, all_args[0], &vals[0], arg_stale[0], all_args[1], &vals[1], arg_stale[1], env);
                }
                self.invalidate_captured_vars(env);
                self.note_trap();
                AV::Top
            }
            Some(ValueRef::Op(op))
                if all_args.len() == 1
                    && self.r.op(op).name == "throw"
                    && {
                        let ei = self.r.effect(self.r.op(op).effect);
                        self.r.modules[ei.module].is_std() && ei.name == "Throw"
                    }
                    && self.typed.throw_conversions.get(&e.id).is_some_and(|ws| ws.len() == 1) =>
            {
                self.check_dispatch_obligations(e.span, Some(e), e.id, UseAt::Expr, &all_args, &vals, &arg_stale, env);
                *dispatch_checked = true;
                self.invalidate_captured_vars(env);
                self.note_trap();
                AV::Top
            }
            _ => {
                // Trait methods, operations, impl methods and constants used
                // as functions: unknown code.
                self.invalidate_captured_vars(env);
                self.note_trap();
                AV::Top
            }
        }
    }

    /// Result interval of a non-recursive function with unknown arguments,
    /// whether its body may trap at all, and whether it may trap on a
    /// non-overflow domain obligation (recursive or too deep: unknown, so
    /// assume both).
    pub(super) fn summary(&mut self, d: DefId) -> (AV, bool, bool) {
        if let Some(v) = self.summaries.get(&d) {
            return v.clone();
        }
        if self.in_progress.contains(&d) || self.in_progress.len() > 16 || self.r.graph_with_dispatch().is_recursive(d) {
            return (AV::Top, true, true);
        }
        let Some(f) = self.r.fn_decl(d) else { return (AV::Top, true, true) };
        self.in_progress.push(d);
        let ctx = Ctx { report_calls: false, trap: false, domain_trap: false, ..self.ctx.clone() };
        let (v, inner) = self.scoped(ctx, |p| {
            let mut env = Env::new();
            for prm in &f.params {
                env.insert(prm.id, AV::Top);
            }
            for c in &f.contracts {
                match c.kind {
                    ContractKind::Requires => {
                        p.assume(&c.expr, true, &mut env);
                    }
                    ContractKind::Decreases => {
                        let (_, may_trap, domain_trap) = p.eval_cond(&c.expr, &mut env.clone());
                        p.ctx.trap |= may_trap;
                        p.ctx.domain_trap |= domain_trap;
                    }
                    _ => {}
                }
            }
            p.eval_fn_body(&f.body, &[], &mut env).av
        });
        let has_spec = f.contracts.iter().any(|c| c.kind.is_spec());
        let traps = inner.trap || has_spec;
        let domain_traps = inner.domain_trap || has_spec;
        self.in_progress.pop();
        // Summaries computed under requires-assumptions are only valid when
        // there are none.
        let v = if f.contracts.iter().any(|c| c.kind == ContractKind::Requires) { AV::Top } else { v };
        self.summaries.insert(d, (v.clone(), traps, domain_traps));
        (v, traps, domain_traps)
    }
}

pub(super) fn bind_top(p: &Pat, env: &mut Env) {
    for (id, _) in p.binders() {
        env.insert(id, AV::Top);
    }
}

/// Whether a builtin parameter type explicitly mentions a function type.
fn ty_mentions_fn(ty: &crate::types::Ty) -> bool {
    use crate::types::Ty;
    match ty {
        Ty::Fn(..) => true,
        Ty::Con(_, args) | Ty::Tuple(args) => args.iter().any(ty_mentions_fn),
        Ty::Record(row) => ty_mentions_fn(row),
        Ty::RowExt(_, args, rest) => args.iter().any(ty_mentions_fn) || ty_mentions_fn(rest),
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => false,
    }
}

pub(super) fn builtin(name: &str, module: Option<&str>, vals: &[AV]) -> AV {
    let iv = |i: usize| vals.get(i).map(|v| v.iv()).unwrap_or(Iv::TOP);
    let nonneg = AV::Int(Iv { lo: Some(0), hi: None });
    match (module, name) {
        (None, "str_len") | (Some(_), "len") => nonneg,
        (None, "to_float") => AV::Float(FIv::from_int(iv(0))),
        (None, "abs_int") => {
            let a = iv(0);
            match a.lo {
                // Non-empty with `lo > MIN` gives `hi >= lo > MIN`, so
                // `hi.abs()` and `-hi` cannot overflow (an empty interval
                // such as `[0, MIN]` from a dead branch used to panic here).
                Some(l) if l > i64::MIN && !a.is_empty() => {
                    let hi = match (a.lo, a.hi) {
                        (Some(l), Some(h)) => Some(l.abs().max(h.abs())),
                        _ => None,
                    };
                    let lo = if l >= 0 { Some(l) } else if a.hi.map(|h| h <= 0).unwrap_or(false) { a.hi.map(|h| -h) } else { Some(0) };
                    AV::Int(Iv { lo, hi })
                }
                _ => AV::Top,
            }
        }
        (None, "min_int") => AV::Int(iv(0).min(iv(1))),
        (None, "max_int") => AV::Int(iv(0).max(iv(1))),
        // Review S4: a constant division that traps (`/ 0`, `MIN / -1`) has
        // no value; never fold it to a number.
        (Some("int"), "quot") => match (iv(0), iv(1)) {
            (a, b) if a.lo.is_some() && a.lo == a.hi && b.lo.is_some() && b.lo == b.hi => match a.lo.unwrap().checked_div(b.lo.unwrap()) {
                Some(q) => AV::Int(Iv::konst(q)),
                None => AV::Top,
            },
            _ => AV::Top,
        },
        (Some("int"), "rem") => match iv(1) {
            b if b.lo.is_some() && b.lo == b.hi && b.lo != Some(0) => {
                // Review S2: |rem(a, b)| <= |b| - 1, computed without
                // overflow (|i64::MIN| - 1 is i64::MAX).
                let m = (b.lo.unwrap().unsigned_abs() - 1) as i64;
                let a = iv(0);
                let lo = if a.lo.map(|l| l >= 0).unwrap_or(false) { 0 } else { -m };
                let hi = if a.hi.map(|h| h <= 0).unwrap_or(false) { 0 } else { m };
                AV::Int(Iv { lo: Some(lo), hi: Some(hi) })
            }
            _ => AV::Top,
        },
        _ => AV::Top,
    }
}

/// Can this built-in trap for some arguments in `vals`? (Review S4.)
pub(super) fn builtin_may_trap(name: &str, module: Option<&str>, vals: &[AV]) -> bool {
    let iv = |i: usize| vals.get(i).map(|v| v.iv()).unwrap_or(Iv::TOP);
    let may_be = |i: Iv, x: i64| {
        let (lo, hi) = bounds(i);
        lo <= x as i128 && x as i128 <= hi
    };
    if module == Some("int") && matches!(name, "quot" | "rem") {
        return may_be(iv(1), 0) || (may_be(iv(0), i64::MIN) && may_be(iv(1), -1));
    }
    if module.is_none() && matches!(name, "bit_shl" | "bit_shr") {
        let (lo, hi) = bounds(iv(1));
        return lo < 0 || hi > 63;
    }
    if super::obligations::builtin_domain(module, name).is_some() {
        return true;
    }
    if let Some(m) = module {
        return !matches!(
            (m, name),
            (
                "dict" | "sorted_dict" | "set",
                "empty" | "len" | "get" | "get_or" | "insert" | "remove" | "contains" | "keys" | "values" | "entries" | "min_entry" | "max_entry" | "range"
            ) | (
                "str",
                "len" | "char_len" | "chars" | "parse_int" | "parse_float" | "starts_with" | "ends_with" | "trim" | "contains" | "join"
            ) | ("array", "len" | "scale" | "sum" | "sort")
                | ("prim", "codepoint_str")
        );
    }
    match name {
        "floor_div" => may_be(iv(1), 0) || (may_be(iv(0), i64::MIN) && may_be(iv(1), -1)),
        "show" | "cmp" | "approx" | "to_float" | "sqrt" | "exp" | "log" | "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "bit_xor" | "bit_and" | "len" | "push" => false,
        // `abs` (i64::MIN overflows), `range`, `set`, and anything unknown.
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abs_int_of_an_empty_interval_is_top_not_a_panic() {
        // `[0, MIN]` (a dead branch) used to reach `i64::MIN.abs()`.
        assert_eq!(builtin("abs_int", None, &[AV::Int(Iv { lo: Some(0), hi: Some(i64::MIN) })]), AV::Top);
        assert_eq!(builtin("abs_int", None, &[AV::Int(Iv { lo: Some(i64::MIN), hi: Some(0) })]), AV::Top);
        assert_eq!(builtin("abs_int", None, &[AV::Int(Iv { lo: Some(-5), hi: Some(3) })]), AV::Int(Iv { lo: Some(0), hi: Some(5) }));
        assert_eq!(builtin("abs_int", None, &[AV::Int(Iv { lo: Some(i64::MIN + 1), hi: Some(-2) })]), AV::Int(Iv { lo: Some(2), hi: Some(i64::MAX) }));
    }
}
