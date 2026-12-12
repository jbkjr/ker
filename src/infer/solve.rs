//! Trait constraint solving, coherence checking, supertraits, associated
//! types, default methods, invariants and trait dispatch-edge recording.

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::diag::{Diagnostic, RepairEdit};
use crate::resolve::*;
use crate::span::Span;
use crate::types::*;

use super::tables::{builtin_assoc, builtin_instance};
use super::{match_gen, DispatchEdges, EffCtx, Infer, Instance, InvariantInfo, Origin, Target, Typed, Wanted, MAX_GOAL_DEPTH, MAX_GOAL_STEPS};

impl<'r> Infer<'r> {
    pub(super) fn check_coherence(&mut self) {
        let r = self.r;
        let impls: Vec<&ImplInfo> = r.impls.iter().filter(|i| i.trait_id.is_some()).collect();
        for (i, a) in impls.iter().enumerate() {
            let Some(ha) = self.out.impl_heads.get(&a.id).cloned() else { continue };
            let tr = a.trait_id.unwrap();
            let src = r.def(a.def).source;
            let span = r.def(a.def).span;
            // Against builtin instances.
            let inst_a = self.instantiate_scheme_plain(&ha);
            let probes = [Ty::int(), Ty::float(), Ty::string(), Ty::array(self.s.fresh_ty())];
            for p in probes {
                let saved = self.s.clone();
                if self.s.unify(&inst_a, &p).is_ok() && builtin_instance(r, tr, &self.s.zonk(&p)).is_some() {
                    self.source = src;
                    let msg = format!("This impl of `{}` overlaps with the built-in one for `{}`.", r.trait_(tr).name, self.show(&p));
                    self.error("E_COHERENCE", span, msg);
                }
                self.s = saved;
            }
            for b in impls.iter().skip(i + 1) {
                if b.trait_id != Some(tr) {
                    continue;
                }
                let Some(hb) = self.out.impl_heads.get(&b.id).cloned() else { continue };
                let x = self.instantiate_scheme_plain(&ha);
                let y = self.instantiate_scheme_plain(&hb);
                let saved = self.s.clone();
                let overlap = self.s.unify(&x, &y).is_ok();
                self.s = saved;
                if overlap {
                    self.source = r.def(b.def).source;
                    let msg = format!("Two impls of `{}` overlap: `{}` and `{}`. Each type may have only one.", r.trait_(tr).name, r.def(a.def).name, r.def(b.def).name);
                    let bspan = r.def(b.def).span;
                    self.error("E_COHERENCE", bspan, msg);
                }
            }
        }
    }


    // -----------------------------------------------------------------------
    // Associated types and supertraits

    /// The trait whose associated type `name` a projection on `subj` means:
    /// one the definition's bounds mention, else any trait declaring it.
    fn assoc_owner(&self, subj: &Ty, name: &str) -> Option<TraitId> {
        let r = self.r;
        let declares = |t: TraitId| self.trait_assoc.get(&t).and_then(|v| v.iter().find(|(n, _)| n == name).map(|(_, o)| *o));
        for (t, g) in &self.givens {
            if self.s.zonk(g) == self.s.zonk(subj) {
                if let Some(o) = declares(*t) {
                    return Some(o);
                }
            }
        }
        r.traits.iter().find(|t| t.assoc_types.iter().any(|n| n == name)).map(|t| t.id)
    }

    /// `c::Item` in a signature.
    pub(super) fn projection(&mut self, subj: &Ty, name: &str, span: Span) -> Ty {
        let Some(tr) = self.assoc_owner(subj, name) else {
            let msg = format!("No trait declares an associated type named `{}`.", name);
            self.error("E_UNKNOWN_ASSOC_TYPE", span, msg);
            return Ty::Error;
        };
        match self.s.zonk(subj) {
            Ty::Rigid(v) => {
                let t = self.assoc_skolem(tr, v, name);
                self.proj_log.push(Pred::AssocEq(tr, subj.clone(), name.to_string(), t.clone()));
                t
            }
            Ty::Var(_) => {
                let out = self.s.fresh_ty();
                self.proj_log.push(Pred::AssocEq(tr, subj.clone(), name.to_string(), out.clone()));
                out
            }
            _ => {
                self.error("E_UNSUPPORTED", span, "An associated-type projection like `c::Item` can only appear in a function signature, on one of its type variables.");
                Ty::Error
            }
        }
    }

    /// The abstract associated type `name` of the rigid variable `v`.
    fn assoc_skolem(&mut self, tr: TraitId, v: u32, name: &str) -> Ty {
        let key = (tr, v, name.to_string());
        if let Some(t) = self.assoc_skolems.get(&key) {
            return t.clone();
        }
        let shown = format!("{}::{}", self.show(&Ty::Rigid(v)), name);
        let t = self.s.fresh_rigid(&shown, Kind::Type);
        self.assoc_skolems.insert(key, t.clone());
        t
    }

    /// The associated type `name` of the instance of `tr` for the concrete
    /// type `ty`.
    pub(super) fn assoc_type(&mut self, tr: TraitId, ty: &Ty, name: &str) -> Option<Ty> {
        let r = self.r;
        if let Some(t) = builtin_assoc(r, tr, name, ty) {
            return Some(t);
        }
        for imp in &r.impls {
            if imp.trait_id != Some(tr) {
                continue;
            }
            let Some(head) = self.out.impl_heads.get(&imp.id).cloned() else { continue };
            let args: Vec<Ty> = head.kinds.iter().map(|k| self.s.fresh(*k)).collect();
            let h = head.ty.instantiate(&args);
            let saved = self.s.clone();
            if self.s.unify(&h, ty).is_ok() {
                return self.impl_assoc.get(&(imp.id, name.to_string())).map(|a| a.instantiate(&args));
            }
            self.s = saved;
        }
        None
    }

    /// Solve `AssocEq(tr, subj, name, out)`; `false` while `subj` is still a
    /// unification variable.
    pub(super) fn solve_assoc(&mut self, tr: TraitId, subj: &Ty, name: &str, out: &Ty, span: Span) -> bool {
        let z = self.s.zonk(subj);
        match &z {
            Ty::Var(_) => false,
            Ty::Error => true,
            Ty::Rigid(v) => {
                let given = self.assoc_givens.iter().find(|(t, s, n, _)| *t == tr && self.s.zonk(s) == z && n == name).map(|g| g.3.clone());
                let t = match given {
                    Some(t) => t,
                    None => self.assoc_skolem(tr, *v, name),
                };
                self.unify_at(&t, out, span);
                true
            }
            _ => {
                if let Some(t) = self.assoc_type(tr, &z, name) {
                    self.unify_at(&t, out, span);
                }
                true
            }
        }
    }

    /// Retry associated-type goals that were stuck on unification variables.
    pub(super) fn retry_assoc(&mut self) {
        let goals = std::mem::take(&mut self.assoc_deferred);
        for (p, span, src) in goals {
            if let Pred::AssocEq(tr, subj, n, out) = &p {
                let saved = self.source;
                self.source = src;
                if !self.solve_assoc(*tr, subj, n, out, span) {
                    self.assoc_deferred.push((p.clone(), span, src));
                }
                self.source = saved;
            }
        }
    }

    /// Default method bodies, checked once and generically (against a
    /// rigid trait parameter whose only instance is the trait itself), and
    /// type invariants (pure `Bool` expressions with the fields in scope).
    pub(super) fn check_defaults_and_invariants(&mut self) {
        let r = self.r;
        for t in &r.traits {
            let Some(td) = t.def else { continue };
            let ItemKind::Trait(decl) = &r.item(td).kind else { continue };
            for (mi, op) in decl.methods.iter().enumerate() {
                let Some(body) = &op.default_body else { continue };
                let Some(ms) = self.out.method_schemes.get(&(t.id, mi as u32)).cloned() else { continue };
                self.enter_def(td);
                let head = self.s.fresh_rigid(&t.param, Kind::Type);
                let Ty::Rigid(hv) = head else { continue };
                let assoc = self.trait_assoc.get(&t.id).cloned().unwrap_or_default();
                let mut args = vec![head.clone()];
                for (n, owner) in &assoc {
                    args.push(self.assoc_skolem(*owner, hv, n));
                }
                for i in args.len()..ms.kinds.len() {
                    args.push(self.s.fresh_rigid(&ms.names[i], ms.kinds[i]));
                }
                let Ty::Fn(params, ret, row) = ms.ty.instantiate(&args) else { continue };
                self.givens = self.with_supers(vec![(t.id, head.clone())]);
                self.total = op.is_total;
                self.div_infer = false;
                self.ambient = *row;
                self.ctx.push(EffCtx::Fn { name: op.name.clone(), ret_end: None, row: op.row.clone(), local: false });
                let ids = r.default_params.get(&(t.id, mi as u32)).cloned().unwrap_or_default();
                for ((id, (n, _)), pt) in ids.iter().zip(&op.params).zip(&params) {
                    self.bind(*id, n, pt.clone());
                }
                self.ret_stack.push((*ret).clone());
                self.block(body, Some(&ret));
                self.ret_stack.pop();
                self.resolve_tail_goals();
                self.check_pending_preds();
                self.finish_scc(&[]);
                self.total = false;
            }
        }
        for ti in &r.types {
            let Some(d) = ti.def else { continue };
            let invs = match &r.item(d).kind {
                ItemKind::Type(t) => &t.invariants,
                ItemKind::Struct(st) => &st.invariants,
                _ => continue,
            };
            if invs.is_empty() {
                continue;
            }
            self.enter_def(d);
            let rig: Vec<Ty> = ti.params.iter().zip(&ti.param_kinds).map(|(p, k)| self.s.fresh_rigid(p, *k)).collect();
            if let [c] = ti.ctors.as_slice() {
                let ftys = self.fields_of(*c, &rig);
                let names = r.ctor(*c).field_names.clone().unwrap_or_default();
                for (i, n) in names.iter().enumerate() {
                    if let (Some(id), Some(ft)) = (r.field_binders.get(&(*c, i)), ftys.get(i)) {
                        self.bind(*id, n, ft.clone());
                    }
                }
            }
            // Pure and total, like contracts and assertions.
            self.ambient = Ty::RowEmpty;
            self.ctx.push(EffCtx::Assert);
            for inv in invs {
                self.expr(&inv.expr, Some(&Ty::bool()));
                let cheap = self.invariant_cheap(&inv.expr);
                if !inv.is_spec && !cheap {
                    let msg = "An `invariant` is checked whenever a value is built (in release builds too), so it must be O(1) and non-recursive: no loops, lambdas, handlers or calls to recursive functions.";
                    self.error("E_INVARIANT_NOT_O1", inv.expr.span, msg).hint = Some("Use `spec invariant` for a property checked only in test/debug builds (and never assumed).".into());
                }
                self.out.invariants.push(InvariantInfo { type_id: ti.id, expr: inv.expr.id, spec: inv.is_spec, cheap });
            }
            self.ctx.pop();
            self.resolve_tail_goals();
            self.check_pending_preds();
            self.finish_scc(&[]);
        }
    }

    /// O(1) and non-recursive: no loops, lambdas, handlers, local functions
    /// or calls to recursive definitions.
    fn invariant_cheap(&self, e: &Expr) -> bool {
        let r = self.r;
        let mut cheap = true;
        crate::totality::visit_expr(e, &mut |x| match &x.kind {
            ExprKind::For { .. } | ExprKind::While { .. } | ExprKind::Lambda(..) | ExprKind::Handle(..) => cheap = false,
            ExprKind::Block(b) if b.stmts.iter().any(|s| matches!(s, Stmt::Fn(_))) => cheap = false,
            ExprKind::Var(_) => {
                if let Some(Res::Value(ValueRef::Def(d))) = r.res.get(&x.id) {
                    let scc = &r.graph.sccs[r.graph.scc_of[d.index()]];
                    if scc.len() > 1 || r.graph.edges[d.index()].contains(d) {
                        cheap = false;
                    }
                }
            }
            _ => {}
        });
        cheap
    }

    /// Givens closed under supertraits (`IndexSet[c]` gives `Index[c]`).
    pub(super) fn with_supers(&self, givens: Vec<(TraitId, Ty)>) -> Vec<(TraitId, Ty)> {
        let mut out = givens.clone();
        for (t, ty) in givens {
            for st in self.r.all_supertraits(t) {
                if !out.iter().any(|(x, y)| *x == st && *y == ty) {
                    out.push((st, ty.clone()));
                }
            }
        }
        out
    }

    /// Is there any instance of `tr` that could answer for `ty`?
    pub(super) fn has_instance(&mut self, tr: TraitId, ty: &Ty) -> bool {
        let r = self.r;
        if r.trait_(tr).structural || builtin_instance(r, tr, &self.s.zonk(ty)).is_some() {
            return true;
        }
        for imp in &r.impls {
            if imp.trait_id != Some(tr) {
                continue;
            }
            let Some(head) = self.out.impl_heads.get(&imp.id).cloned() else { continue };
            let h = self.instantiate_scheme_plain(&head);
            let saved = self.s.clone();
            let ok = self.s.unify(&h, ty).is_ok();
            self.s = saved;
            if ok {
                return true;
            }
        }
        false
    }

    /// `impl IndexSet[T]` needs `Index[T]` (every supertrait) too.
    pub(super) fn check_supertrait_impls(&mut self) {
        let r = self.r;
        for imp in &r.impls {
            let Some(tr) = imp.trait_id else { continue };
            let supers = r.all_supertraits(tr);
            if supers.is_empty() {
                continue;
            }
            let Some(head) = self.out.impl_heads.get(&imp.id).cloned() else { continue };
            let h = self.instantiate_scheme_plain(&head);
            for st in supers {
                if !self.has_instance(st, &h) {
                    self.source = r.def(imp.def).source;
                    let msg = format!(
                        "`{}` requires `{}` (its supertrait), but there is no `impl {}[{}]`.",
                        r.trait_(tr).name,
                        r.trait_(st).name,
                        r.trait_(st).name,
                        self.show(&h)
                    );
                    let span = r.def(imp.def).span;
                    self.error("E_MISSING_SUPERTRAIT_IMPL", span, msg).hint = Some(format!("Add `impl {}[...]` for this type first.", r.trait_(st).name));
                }
            }
        }
    }


    // -----------------------------------------------------------------------
    // Constraint solving

    /// Can a value of data type `tid` hold a function (apart from its type
    /// arguments, which are separate sub-goals)? Review S8: this looks at the
    /// checked constructor field types, so aliases are expanded, and follows
    /// nested data types through a visited set (recursive types terminate).
    fn adt_has_fn(&mut self, tid: TypeId) -> bool {
        if let Some(b) = self.fn_has_fn.get(&tid) {
            return *b;
        }
        let r = self.r;
        let mut seen: HashSet<TypeId> = HashSet::new();
        let mut work = vec![tid];
        let mut has = false;
        while let Some(t) = work.pop() {
            if has {
                break;
            }
            if !seen.insert(t) {
                continue;
            }
            match self.fn_has_fn.get(&t) {
                Some(true) => has = true,
                Some(false) => {}
                None => {
                    for c in &r.ty(t).ctors {
                        if let Ty::Fn(fields, _, _) = &self.out.ctor_schemes[c.index()].ty {
                            for f in fields {
                                f.walk(&mut |x| match x {
                                    Ty::Fn(..) => has = true,
                                    Ty::Con(TyCon::Adt(u), _) => work.push(*u),
                                    _ => {}
                                });
                            }
                        }
                    }
                }
            }
        }
        self.fn_has_fn.insert(tid, has);
        has
    }

    /// Sub-goals of an instance, or `Err` when there is none.
    pub(super) fn instance_goals(&mut self, tr: TraitId, t: &Ty) -> Result<Vec<(TraitId, Ty)>, ()> {
        let r = self.r;
        let ti = r.trait_(tr);
        if ti.structural {
            if let Ty::Con(TyCon::Adt(_), _) = t {
                if let Some(goals) = self.explicit_goals(tr, t) {
                    return Ok(goals);
                }
            }
            return match t {
                Ty::Con(TyCon::Adt(tid), args) => {
                    // Honest `opaque`: outside its module an opaque type
                    // derives only what its owner opted into.
                    let tinfo = r.ty(*tid);
                    if tinfo.foreign.is_some() {
                        // v1.2: a foreign handle has no structural traits
                        // (no `==`, ordering or `show` of a C resource).
                        Err(())
                    } else if tinfo.opaque && tinfo.module != self.module && !tinfo.derives.iter().any(|d| *d == ti.name) {
                        Err(())
                    } else if self.adt_has_fn(*tid) {
                        Err(())
                    } else {
                        Ok(args.iter().map(|a| (tr, a.clone())).collect())
                    }
                }
                // v0.8: a tensor's shape is a phantom index-set type (runtime
                // sets included); Law Zero `==`/`<`/`show` need the element only.
                Ty::Con(TyCon::Tensor, args) => Ok(args.first().map(|a| vec![(tr, a.clone())]).unwrap_or_default()),
                Ty::Con(_, args) | Ty::Tuple(args) => Ok(args.iter().map(|a| (tr, a.clone())).collect()),
                Ty::Record(row) => Ok(self.s.zonk(row).row_parts().0.into_iter().flat_map(|(_, a)| a).map(|a| (tr, a)).collect()),
                Ty::Fn(..) => Err(()),
                _ => Err(()),
            };
        }
        if let Some(subs) = builtin_instance(r, tr, t) {
            return Ok(subs.into_iter().map(|x| (tr, x)).collect());
        }
        self.explicit_goals(tr, t).ok_or(())
    }

    /// The bounds of the user impl of `tr` matching `t` (unifying with its
    /// head), or `None` when no impl matches.
    fn explicit_goals(&mut self, tr: TraitId, t: &Ty) -> Option<Vec<(TraitId, Ty)>> {
        let r = self.r;
        for imp in &r.impls {
            if imp.trait_id != Some(tr) {
                continue;
            }
            let Some(head) = self.out.impl_heads.get(&imp.id).cloned() else { continue };
            let args: Vec<Ty> = head.kinds.iter().map(|k| self.s.fresh(*k)).collect();
            let h = head.ty.instantiate(&args);
            let saved = self.s.clone();
            if self.s.unify(&h, t).is_ok() {
                return Some(head.bounds.iter().map(|(bt, b)| (*bt, b.instantiate(&args))).collect());
            }
            self.s = saved;
        }
        None
    }

    /// Simplify wanted constraints; keep those stuck on unification variables.
    pub(super) fn solve(&mut self) {
        let mut roots = std::mem::take(&mut self.wanted);
        let mut residual = Vec::new();
        let mut proved: HashSet<(TraitId, Ty)> = HashSet::new();
        while let Some(w) = roots.pop() {
            self.solve_one(w, &mut residual, &mut proved);
        }
        self.wanted = residual;
    }

    /// Prove one wanted constraint depth-first through impl bounds. Review
    /// D2: the goals on the current derivation path are tracked, so an impl
    /// whose bounds need the goal again (`impl Mark[W[a]] where Mark[W[a]]`)
    /// is a cycle, and the path depth, the steps and the goal sizes are
    /// bounded, so bounds that keep growing the type (`where
    /// Mark[W[W[a]]]`) stop quickly. Either is reported as
    /// `E_TRAIT_TOO_COMPLEX`; nothing is silently dropped. Goals without
    /// unification variables that were fully proved are not proved again.
    pub(super) fn solve_one(&mut self, root: Wanted, residual: &mut Vec<Wanted>, proved: &mut HashSet<(TraitId, Ty)>) {
        /// A goal being proved and its sub-goals still to prove.
        struct Frame {
            key: (TraitId, Ty),
            ground: bool,
            ok: bool,
            subs: Vec<Wanted>,
        }
        let mut path: Vec<Frame> = Vec::new();
        let mut on_path: HashSet<(TraitId, Ty)> = HashSet::new();
        let mut steps = 0usize;
        let mut next = Some(root);
        loop {
            let w = match next.take() {
                Some(w) => w,
                // The innermost goal's next sub-goal, finishing goals whose
                // sub-goals are all done.
                None => loop {
                    let Some(top) = path.last_mut() else { return };
                    if let Some(w) = top.subs.pop() {
                        break w;
                    }
                    let done = path.pop().expect("non-empty path");
                    on_path.remove(&done.key);
                    if !done.ok {
                        if let Some(parent) = path.last_mut() {
                            parent.ok = false;
                        }
                    } else if done.ground {
                        proved.insert(done.key);
                    }
                },
            };
            steps += 1;
            let t = self.s.shallow(&w.ty);
            match &t {
                Ty::Var(_) => {
                    if let Some(top) = path.last_mut() {
                        top.ok = false;
                    }
                    residual.push(w);
                }
                Ty::Error => {}
                Ty::Rigid(_) => {
                    let ok = self.givens.iter().any(|(gt, gty)| *gt == w.tr && self.s.zonk(gty) == t);
                    if !ok {
                        if let Some(top) = path.last_mut() {
                            top.ok = false;
                        }
                        self.report_missing_bound(&w, &t);
                    }
                }
                _ => {
                    let key = (w.tr, self.s.zonk(&t));
                    if proved.contains(&key) {
                        continue;
                    }
                    let cycle = on_path.contains(&key);
                    if cycle || path.len() >= MAX_GOAL_DEPTH || steps > MAX_GOAL_STEPS || key.1.exceeds(MAX_TYPE_NODES, MAX_TYPE_DEPTH) {
                        self.report_too_complex(&w, &key.1, cycle);
                        return;
                    }
                    match self.instance_goals(w.tr, &t) {
                        Ok(subs) => {
                            let mut ground = true;
                            key.1.walk(&mut |x| ground &= !matches!(x, Ty::Var(_)));
                            let subs = subs.into_iter().map(|(tr, ty)| Wanted { tr, ty, span: w.span, source: w.source, origin: w.origin.clone() }).collect();
                            on_path.insert(key.clone());
                            path.push(Frame { key, ground, ok: true, subs });
                        }
                        Err(()) => {
                            if let Some(top) = path.last_mut() {
                                top.ok = false;
                            }
                            self.report_no_instance(&w, &t);
                        }
                    }
                }
            }
        }
    }

    /// Review D2: proving a constraint ran into a cycle or past the solver's
    /// budget.
    fn report_too_complex(&mut self, w: &Wanted, t: &Ty, cycle: bool) {
        let goal = format!("{}[{}]", self.r.trait_(w.tr).name, self.show(t));
        self.source = w.source;
        let msg = if cycle {
            format!("Proving `{}` needs `{}` itself again (the impls' `where` bounds form a cycle), so it can never be proved.", goal, goal)
        } else {
            format!("Proving the trait constraints here gets too deep or too large (reached `{}`): the impls' `where` bounds keep asking for more.", goal)
        };
        self.error("E_TRAIT_TOO_COMPLEX", w.span, msg).hint = Some("Change the impl's `where` bounds so each one needs a smaller type than the impl head.".into());
    }

    fn report_missing_bound(&mut self, w: &Wanted, t: &Ty) {
        let r = self.r;
        let tn = self.show(t);
        let trn = r.trait_(w.tr).name.clone();
        self.source = w.source;
        let msg = format!("This needs `{}[{}]`, but `{}` is a type parameter with no such bound.", trn, tn, tn);
        let mut repair = None;
        if let Some(d) = self.def {
            if let Some(f) = r.fn_decl(d) {
                let (at, text) = match f.bounds.last() {
                    Some(b) => (b.span.end, format!(", {}[{}]", trn, tn)),
                    None => (f.signature_end(), format!(" where {}[{}]", trn, tn)),
                };
                let app = if f.vis.is_pub() { "widens-api" } else { "maybe-incorrect" };
                repair = Some(RepairEdit { description: format!("add the bound `{}[{}]`", trn, tn), start: at, end: at, replacement: text, required_digest: String::new(), applicability: app.into() });
            }
        }
        let d = self.error("E_MISSING_BOUND", w.span, msg);
        d.hint = Some(format!("Add `where {}[{}]` to the function signature.", trn, tn));
        if let Some(rp) = repair {
            d.repairs.push(rp);
        }
    }

    fn report_no_instance(&mut self, w: &Wanted, t: &Ty) {
        let r = self.r;
        let tn = self.show(t);
        let trn = r.trait_(w.tr).name.clone();
        self.source = w.source;
        if let (Origin::Compound { op: BinOp::Div, span }, Ty::Con(TyCon::Int, _)) = (&w.origin, t) {
            let d = self.error("E_INT_DIV", *span, "`/=` is real division, which isn't defined for Int (what should 7 / 2 be?).");
            d.hint = Some("Write `x = floor_div(x, b)` for whole-number division (rounding down), or keep a Float.".into());
            d.expected = Some("Float (or another Real type)".into());
            d.actual = Some("Int".into());
            return;
        }
        if let Origin::BinOp { op: BinOp::Div, expr, lhs, rhs } = &w.origin {
            if matches!(t, Ty::Con(TyCon::Int, _)) {
                let l = strip_parens(&self.slice(*lhs));
                let rr = strip_parens(&self.slice(*rhs));
                let msg = "`/` is real division, which isn't defined for Int (what should 7 / 2 be?).".to_string();
                let d = self.error("E_INT_DIV", *expr, msg);
                d.hint = Some("Use `floor_div(a, b)` for whole-number division (rounding down; `a % b` for the remainder; `int::quot`/`int::rem` truncate toward zero), or `to_float(a) / to_float(b)` for a Float result.".into());
                d.expected = Some("Float (or another Real type)".into());
                d.actual = Some("Int".into());
                if !l.is_empty() && !rr.is_empty() {
                    d.repairs.push(RepairEdit { description: "whole-number division with floor_div".into(), start: expr.start, end: expr.end, replacement: format!("floor_div({}, {})", l, rr), required_digest: String::new(), applicability: "maybe-incorrect".into() });
                    d.repairs.push(RepairEdit { description: "whole-number division with int::quot (truncating toward zero)".into(), start: expr.start, end: expr.end, replacement: format!("int::quot({}, {})", l, rr), required_digest: String::new(), applicability: "maybe-incorrect".into() });
                    d.repairs.push(RepairEdit { description: "Float division".into(), start: expr.start, end: expr.end, replacement: format!("{} / {}", float_of(&l), float_of(&rr)), required_digest: String::new(), applicability: "maybe-incorrect".into() });
                }
                return;
            }
        }
        if let Ty::Con(TyCon::Adt(tid), _) = t {
            let ti = r.ty(*tid);
            if r.trait_(w.tr).structural && ti.opaque && ti.module != self.module && !ti.derives.contains(&trn) {
                let code = if matches!(w.origin, Origin::BinOp { .. }) { "E_NOT_COMPARABLE" } else { "E_NO_IMPL" };
                let msg = format!("`{}` is an opaque type, so outside its module it has only the traits its owner opted into, and `{}` isn't one of them.", ti.name, trn);
                self.error(code, w.span, msg).hint = Some(format!("The module defining `{}` can add `derive({})` (or an `impl`).", ti.name, trn));
                return;
            }
        }
        // rc2 (Neon L4): a comprehension (`[i => e]`, `sum(for i => e)`)
        // whose index set nothing determines was defaulted to `Unit`; the
        // fix is an annotation, never an `impl Ix`.
        if let (Origin::Use(name), "Ix") = (&w.origin, trn.as_str()) {
            let helper = name.rsplit("::").next().unwrap_or("");
            if helper.starts_with("__comp") || helper.starts_with("__sum_for") || helper.starts_with("__reduce_sum_for") {
                let msg = if matches!(t, Ty::Con(TyCon::Unit, _)) {
                    "I can't tell which index set this comprehension ranges over: nothing fixes the type of its index.".to_string()
                } else {
                    format!("A comprehension's index ranges over an index set (`Fin[n]`, a runtime set or a `derive(Ix)` enum), but here it would range over `{}`.", tn)
                };
                self.error("E_COMPREHENSION_SHAPE", w.span, msg).hint =
                    Some("Annotate the result (`let t: Tensor[Float, Fin[3]] = [i => ...]`) or index a tensor with the binder (`[i => x[i]]`).".to_string());
                return;
            }
        }
        let (code, msg, hint) = match (&w.origin, trn.as_str()) {
            (Origin::BinOp { op, .. }, "Eq" | "Ord") => (
                "E_NOT_COMPARABLE",
                format!("Values of type `{}` can't be compared with `{}`.", tn, op.as_str()),
                if t.contains_fn() { "Functions can't be compared or shown." } else { "Only function-free values can be compared." },
            ),
            (Origin::BinOp { op, .. } | Origin::Compound { op, .. }, _) => (
                "E_NO_IMPL",
                format!("`{}` doesn't work on `{}`: there is no `{}[{}]`.", op.as_str(), tn, trn, tn),
                match trn.as_str() {
                    "Concat" => "`++` joins Strings, Arrays and Lists. Use `show(x)` to turn other values into text.",
                    "Add" | "Sub" | "Mul" | "Neg" => "Arithmetic works on Int, Float, the fixed-width scalars and types with an `impl Add`/`Sub`/`Mul`/`Neg` (elementwise array math is `array::scale`, `array::dot`, `array::sum`).",
                    "Div" => "`/` is real division: it works on Float, F32 and types with an `impl Div`.",
                    _ => "Implement the trait for this type, or convert the value.",
                },
            ),
            (_, "Show") => ("E_NO_IMPL", format!("`{}` can't be shown as text.", tn), "Only function-free values can be shown."),
            (Origin::Use(name), _) => ("E_NO_IMPL", format!("`{}` needs `{}[{}]`, but there is no such impl.", name, trn, tn), "Add an `impl` for this type, or use a different type."),
            _ => ("E_NO_IMPL", format!("There is no `{}[{}]`.", trn, tn), "Add an `impl` for this type, or use a different type."),
        };
        self.error(code, w.span, msg).hint = Some(hint.to_string());
    }

    pub(super) fn default_residual(&mut self, keep: &dyn Fn(&Ty) -> bool) {
        let residual = std::mem::take(&mut self.wanted);
        let mut kept = Vec::new();
        for w in residual {
            let t = self.s.shallow(&w.ty);
            if let Ty::Var(_) = t {
                if keep(&t) {
                    kept.push(w);
                    continue;
                }
                let default = match self.r.trait_(w.tr).name.as_str() {
                    "Add" | "Sub" | "Mul" | "Neg" | "FromInt" => Ty::int(),
                    "Div" | "Real" | "FromFloat" => Ty::float(),
                    "Concat" => Ty::string(),
                    _ => Ty::unit(),
                };
                let _ = self.s.unify(&t, &default);
            }
            self.wanted.push(w);
        }
        self.solve();
        self.wanted.extend(kept);
    }

}

/// `(e)` → `e` when the outer parentheses enclose the whole text.
fn strip_parens(text: &str) -> String {
    let t = text.trim();
    if t.starts_with('(') && t.ends_with(')') {
        let inner = &t[1..t.len() - 1];
        let mut depth = 0i32;
        for c in inner.chars() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth < 0 {
                        return t.to_string();
                    }
                }
                _ => {}
            }
        }
        if depth == 0 && !inner.contains(',') {
            return inner.to_string();
        }
    }
    t.to_string()
}

/// Source text converted to Float: `2` → `2.0`, `e` → `to_float(e)`.
fn float_of(text: &str) -> String {
    if !text.is_empty() && text.chars().all(|c| c.is_ascii_digit()) {
        format!("{}.0", text)
    } else {
        format!("to_float({})", text)
    }
}


// ---------------------------------------------------------------------------
// Trait dispatch edges (review S3/S9/S15)

/// The impl methods each definition reaches through trait dispatch, as
/// selected by the checked types: a method (or operator) used at a type that
/// determines its impl, plus the impls a generic callee's bounds select at
/// the use's type arguments (dictionary dispatch inside the callee), and,
/// transitively, the impls an impl's own bounds select. A use at a type that
/// is still generic is resolved by the caller's instantiation (and covered
/// at that call through the callee's bounds); in a top-level constant,
/// which has no caller, it conservatively reaches every impl of the trait.
///
/// Returns the edges per definition, the targets of each use, and an
/// `E_TRAIT_TOO_COMPLEX` error for each use whose impl selection exceeded
/// the budget (review D1; such a use conservatively reaches every impl
/// method instead of silently dropping edges).
pub fn dispatch_edges(r: &Resolved, t: &Typed) -> DispatchEdges {
    let mut edges: HashMap<DefId, std::collections::BTreeSet<DefId>> = HashMap::new();
    let mut uses: HashMap<NodeId, crate::resolve::DispatchUse> = HashMap::new();
    let mut diagnostics = Vec::new();
    for d in &r.defs {
        let mut ids: Vec<(NodeId, Span)> = Vec::new();
        collect_expr_ids(r, d.id, &mut ids);
        let is_const = d.kind == DefKind::Let;
        let mut out: std::collections::BTreeSet<DefId> = std::collections::BTreeSet::new();
        for (id, span) in ids {
            let Some(inst) = t.insts.get(&id) else { continue };
            let Target::Value(v) = inst.target else { continue };
            let ity = t.subst.zonk(&inst.ty);
            let mut all: Vec<DefId> = Vec::new();
            let mut direct = None;
            let mut too_complex = false;
            match v {
                ValueRef::Method(tr, i) => {
                    let self_ty = t.method_schemes.get(&(tr, i)).and_then(|sc| {
                        let mut m = Vec::new();
                        match_gen(&sc.ty, &ity, &mut m);
                        m.first().cloned().flatten()
                    });
                    let mname = r.trait_(tr).methods.get(i as usize).map(|m| m.name.clone()).unwrap_or_default();
                    match select_impls(r, t, tr, self_ty.as_ref(), Some(&mname), is_const, &mut all) {
                        Ok(m) => direct = m,
                        Err(TooComplex) => too_complex = true,
                    }
                }
                ValueRef::Def(g) => {
                    let Some(sc) = t.schemes.get(&g) else { continue };
                    if sc.bounds.is_empty() {
                        continue;
                    }
                    let mut m = Vec::new();
                    match_gen(&sc.ty, &ity, &mut m);
                    let args: Vec<Ty> = m.iter().map(|x| x.clone().unwrap_or(Ty::Error)).collect();
                    for (tr, b) in &sc.bounds {
                        let bty = match b {
                            Ty::Gen(k) => m.get(*k as usize).cloned().flatten(),
                            other => Some(other.instantiate(&args)),
                        };
                        if select_impls(r, t, *tr, bty.as_ref(), None, is_const, &mut all).is_err() {
                            too_complex = true;
                        }
                    }
                }
                _ => continue,
            }
            if too_complex {
                // Fail closed: the use may reach any impl method.
                all.extend(r.impls.iter().flat_map(|imp| imp.methods.iter().map(|(_, md)| *md)));
                let msg = "Working out which trait impls this use runs needs too many steps (the impls' `where` bounds keep selecting more impls), so I can't check what it may call.";
                diagnostics.push(Diagnostic::error("E_TRAIT_TOO_COMPLEX", r.source_of(d.id), span, msg).with_hint("Use the method at a smaller type, or simplify the impls' `where` bounds."));
            }
            if !all.is_empty() {
                all.sort();
                all.dedup();
                out.extend(all.iter().copied());
                uses.insert(id, crate::resolve::DispatchUse { direct, all });
            }
        }
        if !out.is_empty() {
            edges.insert(d.id, out);
        }
    }
    DispatchEdges { edges, uses, diagnostics }
}


/// Distinct `(trait, type, method)` impl selections one use may expand
/// (review D1). Real programs need a handful; a chain of nested types needs
/// one per level.
const MAX_DISPATCH_STEPS: usize = 4096;

/// Impl selection for one use exceeded [`MAX_DISPATCH_STEPS`],
/// [`MAX_GOAL_DEPTH`] or the type size limits.
struct TooComplex;

/// Impl methods of `tr` that a use at `ty` may run: the method `only` (or
/// every method) of the selected impl, plus, transitively, everything its
/// bounds select. Returns the method `only` of the selected impl, if one is
/// selected. A visited worklist handles chains of any finite length (review
/// D1: a fixed depth cutoff silently dropped the last impl of a long chain);
/// past the budget it fails instead of returning a partial set.
fn select_impls(r: &Resolved, t: &Typed, tr: TraitId, ty: Option<&Ty>, only: Option<&str>, is_const: bool, out: &mut Vec<DefId>) -> Result<Option<DefId>, TooComplex> {
    let all_of = |imp: &ImplInfo, only: Option<&str>, out: &mut Vec<DefId>| {
        for (n, md) in &imp.methods {
            if only.is_none_or(|o| o == n) {
                out.push(*md);
            }
        }
    };
    let mut seen: HashSet<(TraitId, Ty, Option<&str>)> = HashSet::new();
    let mut work: Vec<(TraitId, Option<Ty>, Option<&str>, usize)> = vec![(tr, ty.cloned(), only, 0)];
    let mut direct = None;
    while let Some((tr, ty, only, depth)) = work.pop() {
        let is_root = depth == 0;
        let Some(ty) = ty.filter(|x| !matches!(x, Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error)) else {
            if is_const {
                // No caller decides this instance: any impl may run.
                for imp in r.impls.iter().filter(|i| i.trait_id == Some(tr)) {
                    all_of(imp, only, out);
                }
            }
            continue;
        };
        if !seen.insert((tr, ty.clone(), only)) {
            continue;
        }
        if depth > MAX_GOAL_DEPTH || seen.len() > MAX_DISPATCH_STEPS || ty.exceeds(MAX_TYPE_NODES, MAX_TYPE_DEPTH) {
            return Err(TooComplex);
        }
        let Some(Instance::Impl(imp, args)) = t.instance_for(r, tr, &ty) else { continue };
        let info = &r.impls[imp.index()];
        all_of(info, only, out);
        if is_root {
            direct = only.and_then(|o| info.methods.iter().find(|(n, _)| n == o).map(|(_, md)| *md));
        }
        if let Some(head) = t.impl_heads.get(&imp) {
            for (btr, bty) in &head.bounds {
                // The impl's methods may use any method of the bound.
                work.push((*btr, Some(bty.instantiate(&args)), None, depth + 1));
            }
        }
    }
    Ok(direct)
}

/// Ids of every expression inside definition `d` (its body, contracts and
/// local functions; for an impl method, only that method).
fn collect_expr_ids(r: &Resolved, d: DefId, out: &mut Vec<(NodeId, Span)>) {
    fn expr(e: &Expr, out: &mut Vec<(NodeId, Span)>) {
        out.push((e.id, e.span));
        crate::totality::for_each_child(e, &mut |c| match c {
            crate::totality::Child::Expr(x) => expr(x, out),
            crate::totality::Child::Block(b) => block(b, out),
        });
    }
    fn block(b: &Block, out: &mut Vec<(NodeId, Span)>) {
        for s in &b.stmts {
            match s {
                Stmt::Let { value, .. } | Stmt::Var { value, .. } => expr(value, out),
                Stmt::Assign { target, value, .. } => {
                    for seg in &target.segs {
                        if let PlaceSeg::Index(i) = seg {
                            expr(i, out);
                        }
                    }
                    expr(value, out);
                }
                Stmt::With { expr: e, .. } | Stmt::Expr(e) => expr(e, out),
                Stmt::Fn(f) => fn_decl(f, out),
            }
        }
        if let Some(t) = &b.tail {
            expr(t, out);
        }
    }
    fn fn_decl(f: &FnDecl, out: &mut Vec<(NodeId, Span)>) {
        for c in &f.contracts {
            expr(&c.expr, out);
        }
        block(&f.body, out);
    }
    match (r.def(d).kind, &r.item(d).kind) {
        (DefKind::Fn | DefKind::ImplMethod, _) => {
            if let Some(f) = r.fn_decl(d) {
                fn_decl(f, out);
            }
        }
        (DefKind::Let, ItemKind::Let(l)) => expr(&l.value, out),
        (DefKind::Test, ItemKind::Test(tt)) => block(&tt.body, out),
        (DefKind::Prop, ItemKind::Prop(p)) => block(&p.body, out),
        (DefKind::Trait, ItemKind::Trait(t)) => {
            for body in t.methods.iter().filter_map(|m| m.default_body.as_ref()) {
                block(body, out);
            }
        }
        _ => {}
    }
}

