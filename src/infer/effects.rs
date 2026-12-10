//! Effect row checking and elaboration (`Mask`/`Dup`), built-in predicates
//! (`OneShot`/`ThreadSafe`/`Send`/`Data`), totality/divergence checking and
//! scoped capabilities.

use std::collections::HashSet;

use crate::ast::*;
use crate::diag::RepairEdit;
use crate::resolve::*;
use crate::span::{SourceId, Span};
use crate::totality::DivKey;
use crate::types::*;

use super::{DivCtx, EffCtx, Infer, Inst, OneShotTail, Origin, PendingIrrefutable, TailGoal, Target, Wanted};

impl<'r> Infer<'r> {
    // -----------------------------------------------------------------------
    // Totality and divergence

    /// A9: a contract may not call its own function or anything in the same
    /// recursive group: checking the contract would call the function, which
    /// checks the contract again, without end.
    pub(super) fn contract_recursion(&mut self, f: &FnDecl, c: &Contract, key: DivKey) {
        let r = self.r;
        let mut hits: Vec<(Span, String)> = Vec::new();
        // The dispatch-augmented graph: a trait method (or operator) whose
        // selected impl is in the group is a call into the group (review S3).
        let g = r.graph_with_dispatch();
        crate::totality::visit_expr(&c.expr, &mut |x| {
            if let (Some(u), DivKey::Def(d)) = (r.dispatch_uses.get(&x.id), key) {
                if let Some(y) = u.all.iter().find(|y| g.scc(d).contains(y)) {
                    let name = if *y == d { f.name.clone() } else { r.def(*y).name.clone() };
                    if !hits.iter().any(|(_, n)| *n == name) {
                        hits.push((x.span, name));
                    }
                    return;
                }
            }
            if !matches!(x.kind, ExprKind::Var(_)) {
                return;
            }
            let hit = match (r.res.get(&x.id), key) {
                (Some(Res::Value(ValueRef::Def(y))), DivKey::Def(d)) if g.scc(d).contains(y) => Some(r.def(*y).name.clone()),
                (Some(Res::Local(LocalId(b))), DivKey::Local(own)) if *b == own => Some(f.name.clone()),
                _ => None,
            };
            if let Some(name) = hit {
                if !hits.iter().any(|(_, n)| *n == name) {
                    hits.push((x.span, name));
                }
            }
        });
        for (span, name) in hits {
            let msg = if name == f.name {
                format!("This `{}` calls `{}` itself. Contracts must be pure and total, but checking it would call `{}`, which checks the contract again, forever.", c.kind.as_str(), name, name)
            } else {
                format!("This `{}` calls `{}`, which is recursive with `{}`. Contracts must be pure and total, but checking it could call `{}` again, forever.", c.kind.as_str(), name, f.name, f.name)
            };
            self.error("E_IMPURE_CONTRACT", span, msg).hint = Some("State the contract with non-recursive helper functions (or none).".into());
        }
    }

    /// May a missing `Diverge` be inferred into the current definition's
    /// row (an unmarked private `fn`, at its own top level)?
    fn div_inferable(&self) -> bool {
        self.div_infer && matches!(self.ctx.last(), Some(EffCtx::Fn { local: false, .. }))
    }

    /// Wave 6A F2: may a missing hidden `Foreign~unsync` be absorbed here?
    /// A named function (at its own top level, through contracts and
    /// asserts) gains it in its scheme (`finish_scc`); a test, a property
    /// and a constant run on the calling thread and absorb it. A lambda, a
    /// local `fn` or a trait method whose row is fixed cannot: its type is
    /// what a thread boundary sees.
    fn absorb_unsync(&mut self) -> bool {
        match self.ctx.iter().rev().find(|c| !matches!(c, EffCtx::Contract(_) | EffCtx::Assert)) {
            Some(EffCtx::Fn { local: false, .. }) => match self.def {
                Some(d) if self.r.def(d).kind == DefKind::Fn => {
                    self.needs_unsync.insert(d);
                    true
                }
                _ => false,
            },
            Some(EffCtx::Test(_) | EffCtx::Prop(_) | EffCtx::Let(_)) => true,
            _ => false,
        }
    }

    pub(super) fn require_div(&mut self, message: &str, span: Span, fix: &str) {
        let z = self.s.zonk(&self.ambient);
        let (labels, tail) = z.row_parts();
        if labels.iter().any(|(l, _)| l == DIVERGE) {
            return;
        }
        if let Ty::Var(v) = tail {
            let fresh = self.s.fresh_erow();
            self.s.bind_var(v, Ty::RowExt(DIVERGE.into(), vec![], Box::new(fresh)));
            return;
        }
        if self.div_inferable() {
            if let Some(d) = self.def {
                self.needs_div.insert(d);
            }
            return;
        }
        let (code, msg, repair) = match self.ctx.last().cloned() {
            Some(EffCtx::Fn { local: false, .. }) if self.total => {
                // Drop the `total` keyword (and the space after it).
                let repair = self.total_kw.map(|kw| RepairEdit {
                    description: "drop `total`".into(),
                    start: kw.start,
                    end: kw.end + 1,
                    replacement: String::new(),
                    required_digest: String::new(),
                    applicability: "authority-change".into(),
                });
                ("E_NOT_TOTAL", format!("{} This function is declared `total fn`, so it must always finish.", message), repair)
            }
            Some(EffCtx::Fn { ret_end, row: declared, .. }) => {
                let repair = self.row_repair(ret_end, declared.as_ref(), &[DIVERGE.to_string()]);
                ("E_DIVERGENCE", format!("{} This function is declared total (no `Diverge` in its effects).", message), repair)
            }
            Some(EffCtx::Contract(k)) => ("E_IMPURE_CONTRACT", format!("{} Contracts (`{}`) must be pure and total.", message, k.as_str()), None),
            Some(EffCtx::Assert) => ("E_IMPURE_CONTRACT", format!("{} Assertions must be pure and total.", message), None),
            Some(EffCtx::Let(n)) => ("E_DIVERGENCE", format!("{} The constant `{}` must be total.", message, n), None),
            _ => ("E_DIVERGENCE", message.to_string(), None),
        };
        let d = self.error(code, span, msg);
        d.hint = Some(format!("To fix this, {}.", fix));
        if let Some(rp) = repair {
            d.repairs.push(rp);
        }
    }


    /// A constructor pattern (at any depth) that destructures a negatively
    /// recursive type.
    pub(super) fn negative_ctor_in(&self, p: &Pat) -> Option<TypeId> {
        match &p.kind {
            PatKind::Ctor(_, args) => {
                if let Some(Ty::Con(TyCon::Adt(tid), _)) = self.out.pat_types.get(&p.id).map(|t| self.s.zonk(t)) {
                    if self.out.negative_types.contains(&tid) {
                        return Some(tid);
                    }
                }
                args.iter().find_map(|a| self.negative_ctor_in(a))
            }
            PatKind::As(_, inner) => self.negative_ctor_in(inner),
            PatKind::Tuple(ps) => ps.iter().find_map(|x| self.negative_ctor_in(x)),
            PatKind::Record(fs, _) => fs.iter().filter_map(|(_, x, _)| x.as_ref()).find_map(|x| self.negative_ctor_in(x)),
            PatKind::Struct(_, fs, _) => {
                if let Some(Ty::Con(TyCon::Adt(tid), _)) = self.out.pat_types.get(&p.id).map(|t| self.s.zonk(t)) {
                    if self.out.negative_types.contains(&tid) {
                        return Some(tid);
                    }
                }
                fs.iter().filter_map(|(_, x, _)| x.as_ref()).find_map(|x| self.negative_ctor_in(x))
            }
            _ => None,
        }
    }

    /// Require `Div` for destructuring the negatively recursive type `tid`,
    /// in the effect context where the pattern was checked.
    pub(super) fn d2_div(&mut self, tid: TypeId, span: Span, ambient: &Ty, ctx: &Option<EffCtx>, div: DivCtx) {
        let saved_amb = std::mem::replace(&mut self.ambient, ambient.clone());
        let saved_ctx = std::mem::take(&mut self.ctx);
        let saved_div = self.div_ctx();
        self.set_div_ctx(div);
        self.ctx.extend(ctx.iter().cloned());
        let name = self.r.ty(tid).name.clone();
        let msg = format!("Matching on `{}` may not terminate: `{}` contains a function that can take a `{}` (a negatively recursive type).", name, name, name);
        self.require_div(&msg, span, "drop `total` from `total fn` (or allow `Diverge` in the enclosing function's effects)");
        self.set_div_ctx(saved_div);
        self.ctx = saved_ctx;
        self.ambient = saved_amb;
    }

    pub(super) fn div_ctx(&self) -> DivCtx {
        DivCtx { def: self.def, infer: self.div_infer, total: self.total, total_kw: self.total_kw }
    }

    fn set_div_ctx(&mut self, d: DivCtx) {
        self.def = d.def;
        self.div_infer = d.infer;
        self.total = d.total;
        self.total_kw = d.total_kw;
    }


    // -----------------------------------------------------------------------
    // Effects

    pub(super) fn labels_of(&self, row: &Ty) -> (Vec<String>, bool) {
        let (labels, tail) = self.s.zonk(row).row_parts();
        (labels.into_iter().map(|(l, _)| l).collect(), !matches!(tail, Ty::RowEmpty))
    }

    /// Record the effects of `row` in every active `OneShot` region
    /// (labels handled by handlers inside the region are not collected).
    pub(super) fn collect(&mut self, row: &Ty, span: Span) {
        self.collect_from(row, span, None);
    }

    /// `collect` for the latent row of a continuation captured at handler
    /// position `cont` (audit H2): it is excluded from its own clause's
    /// region (and regions nested in that clause at the same position),
    /// but collected by every region of a handler nested inside it.
    pub(super) fn collect_from(&mut self, row: &Ty, span: Span, cont: Option<usize>) {
        if self.collectors.is_empty() {
            return;
        }
        let (labels, mut tail) = self.s.zonk(row).row_parts();
        // `OneShot` tail closure: a function value's still-flexible latent
        // row called inside a one-shot region performs only the labels it
        // has now; it may not absorb the ambient row (which can hold `multi`
        // effects handled further out). A value's row that already is the
        // ambient row (rc2 Neon HIGH-3: `let _ = g()` before the region) is
        // kept as an obligation on the definition's own row instead.
        let mut ambient_tail = false;
        if let Ty::Var(v) = &tail {
            let (_, amb_tail) = self.s.zonk(&self.ambient).row_parts();
            if amb_tail == tail {
                ambient_tail = true;
            } else if self.flex_local {
                self.s.bind_var(*v, Ty::RowEmpty);
                tail = Ty::RowEmpty;
            }
        }
        for c in self.collectors.iter_mut() {
            if cont.is_some_and(|p| p >= c.nest) {
                continue;
            }
            // Each handler inside the region handles one occurrence of its
            // own label (audit H2: `{Amb, Amb}` under one `Amb` handler
            // still performs an `Amb` in the region).
            let mut inner: Vec<Option<&(String, Vec<Ty>)>> = self.handled[c.depth.min(self.handled.len())..].iter().rev().map(Some).collect();
            for (l, args) in &labels {
                let s = &self.s;
                let hit = inner.iter_mut().find(|h| h.is_some_and(|(hl, ha)| hl == l && !s.args_apart(args, ha)));
                match hit {
                    Some(h) => *h = None,
                    None => c.labels.push((l.clone(), span)),
                }
            }
            // rc2 (Neon HIGH-3): the ambient tail is kept too; it may still
            // resolve to `multi` effects.
            if matches!(tail, Ty::Rigid(_)) || ambient_tail {
                let rest = inner.iter().flatten().map(|h| (*h).clone()).collect();
                c.tails.push((tail.clone(), span, rest));
            }
        }
    }

    /// Whether checking is directly in a named function's body: the nearest
    /// function context is the definition itself, not a lambda or a local
    /// `fn`.
    fn at_fn_boundary(&self) -> bool {
        self.boundary_row.is_some()
            && self
                .ctx
                .iter()
                .rev()
                .find(|c| matches!(c, EffCtx::Fn { .. } | EffCtx::Lambda))
                .is_some_and(|c| matches!(c, EffCtx::Fn { local: false, .. }))
    }

    /// Row weakening `row <= ambient` with effect elaboration (PLAN_V1
    /// §1.2): labels match by three-valued matching (identical, apart or
    /// undetermined); a repeated label contracts onto one ambient label
    /// (`Dup[L]`); a rigid callee tail is lifted past the ambient labels in
    /// front of it (`Mask[L]`), and the obligation is queued while the
    /// ambient tail is still flexible. Returns the labels that don't fit.
    pub(super) fn weaken(&mut self, callee: &Ty, amb: &Ty, span: Span, call: Option<NodeId>) -> Vec<String> {
        let (cl, ct) = self.s.zonk(callee).row_parts();
        let (mut al, mut at) = self.s.zonk(amb).row_parts();
        let mut consumed = vec![false; al.len()];
        let mut missing = Vec::new();
        let mut dups = Vec::new();
        let throw_label = self.throw_label();
        let error_ty = self.std_type("Error").map(|t| Ty::Con(TyCon::Adt(t), vec![]));
        for (l, args) in &cl {
            let args: Vec<Ty> = args.iter().map(|a| self.s.zonk(a)).collect();
            if l == DIVERGE || l == FOREIGN_UNSYNC {
                // `Diverge` (and the hidden `Foreign~unsync`) is idempotent.
                if al.iter().any(|(x, _)| x == l) {
                    continue;
                }
            } else {
                let cands: Vec<usize> = (0..al.len()).filter(|j| al[*j].0 == *l).collect();
                // An unannotated handler of this effect (its instance still
                // open) catches every instance performed inside it, unless a
                // nearer handler takes exactly this instance; it then checks
                // that it saw only one (`close_handler`). It takes a second
                // instance in the same row too (so two distinct ones are
                // reported ambiguous rather than one slipping past it to an
                // outer handler), and that second use of its slot is a
                // duplicate whose evidence the call must repeat (`dups`).
                let open_j = cands.iter().copied().find(|j| self.open_handlers.iter().any(|h| h.label == *l && h.args.iter().map(|a| self.s.zonk(a)).collect::<Vec<_>>() == al[*j].1));
                let pick = cands
                    .iter()
                    .copied()
                    .find(|j| !consumed[*j] && open_j.is_none_or(|o| *j < o) && self.s.identical(&args, &al[*j].1))
                    .or(open_j)
                    .or_else(|| cands.iter().copied().find(|j| !consumed[*j] && !self.s.args_apart(&args, &al[*j].1)));
                let dup = if pick.is_none() { cands.iter().copied().find(|j| !self.s.args_apart(&args, &al[*j].1)) } else { None };
                if let Some(j) = pick.or(dup) {
                    if pick.is_some() && !consumed[j] {
                        consumed[j] = true;
                    } else {
                        dups.push((l.clone(), al[j].1.clone()));
                    }
                    let target = al[j].1.clone();
                    if !self.s.identical(&args, &target) {
                        // Undetermined: an open handler collects the
                        // instance; otherwise the arguments unify.
                        let s = &self.s;
                        match self.open_handlers.iter_mut().rev().find(|h| h.label == *l && h.args.iter().map(|a| s.zonk(a)).collect::<Vec<_>>() == target) {
                            Some(h) => h.seen.push((args.clone(), span)),
                            None => {
                                if self.s.unify_args(&args, &target).is_err() {
                                    missing.push(label_name(l).to_string());
                                }
                            }
                        }
                    }
                    continue;
                }
                // Fable Twist C: `Throw[t]` converts through `ToError[t]`
                // only at a named function's boundary: directly in its body
                // (not in a lambda or local `fn`, whose throws may escape
                // it), into the `Throw[Error]` its declared row carries (not
                // one an inner `handle` adds).
                let at_boundary = self.at_fn_boundary();
                let own_from = self.boundary_row.as_ref().map(|b| al.len().saturating_sub(self.s.zonk(b).row_parts().0.len()));
                let converts = at_boundary
                    && Some(l) == throw_label.as_ref()
                    && args.len() == 1
                    && error_ty.is_some()
                    && own_from.is_some_and(|from| cands.iter().any(|j| *j >= from && al[*j].1.len() == 1 && self.s.zonk(&al[*j].1[0]) == *error_ty.as_ref().unwrap()));
                if converts {
                    if let Some(te) = self.r.trait_named("ToError") {
                        self.wanted.push(Wanted { tr: te, ty: args[0].clone(), span, source: self.source, origin: Origin::Use("converting to the declared `Throw[Error]`".into()) });
                    }
                    if let Some(id) = call {
                        self.out.throw_conversions.entry(id).or_default().push(args[0].clone());
                    }
                    if let Some(d) = self.def {
                        let ws = self.out.throw_witnesses.entry(d).or_default();
                        if !ws.contains(&args[0]) {
                            ws.push(args[0].clone());
                        }
                    }
                    continue;
                }
            }
            // No ambient label: extend a flexible ambient tail.
            if let Ty::Var(v) = at {
                let fresh = self.s.fresh_erow();
                self.s.bind_var(v, Ty::RowExt(l.clone(), args.clone(), Box::new(fresh.clone())));
                al.push((l.clone(), args));
                consumed.push(true);
                at = fresh;
                continue;
            }
            if l == DIVERGE && self.div_inferable() {
                if let Some(d) = self.def {
                    self.needs_div.insert(d);
                }
                continue;
            }
            if l == FOREIGN_UNSYNC && self.absorb_unsync() {
                continue;
            }
            missing.push(label_name(l).to_string());
        }
        let front: Vec<(String, Vec<Ty>)> = al.iter().zip(&consumed).filter(|((l, _), c)| !**c && l != DIVERGE && l != FOREIGN_UNSYNC).map(|(x, _)| x.clone()).collect();
        // Fable B1 / rc3: an unconsumed ambient label the callee also carries
        // sits *behind* the callee's own `k` occurrences (`{L | e}` weakened
        // into `{L, L | e}`, e.g. a forwarding `handle body() { op() => op() }`
        // over a `body: () -> a ! {L | e}`). A plain `Mask[L]` would also lift
        // the callee's own `L` past that handler and silently skip it, and
        // no mask at all would let the handler capture an `L` hidden in the
        // callee's tail. Only the tail is lifted there: `MaskBehind[L, k]`.
        let own: Vec<(String, Vec<Ty>)> = cl.iter().map(|(l, a)| (l.clone(), a.iter().map(|t| self.s.zonk(t)).collect())).collect();
        let mut masks = Vec::new();
        match &ct {
            Ty::RowEmpty | Ty::Error => {}
            Ty::Var(v) if at == ct => {
                let _ = v;
                masks = front;
            }
            Ty::Var(_) => {
                // A flexible callee tail takes the rest of the ambient row
                // (unification: no masking).
                // A failed unification (the tail was already bound by a
                // sibling call, audit M1) is reported, never ignored.
                let rest: Vec<(String, Vec<Ty>)> = al.iter().zip(&consumed).filter(|(_, c)| !**c).map(|(x, _)| x.clone()).collect();
                let rest = Ty::row(rest, at.clone());
                if self.s.unify(&ct, &rest).is_err() {
                    missing.push(self.show_row(&ct));
                } else if let Ty::Var(cv) = ct {
                    if self.s.is_bound(cv) {
                        self.callsite_rows.insert(cv);
                    }
                }
            }
            _ => {
                if at == ct {
                    masks = front;
                } else if let Ty::Var(av) = at {
                    self.tail_goals.push(TailGoal { amb_var: av, tail: ct.clone(), front, own: own.clone(), call, span, source: self.source });
                } else {
                    missing.push(self.show_row(&ct));
                }
            }
        }
        if let Some(id) = call {
            let masks = self.mask_evidence(masks, &own);
            let dups: Vec<EffectLabel> = dups.iter().filter_map(|(l, a)| self.evidence(l, a)).collect();
            if !masks.is_empty() {
                self.out.masks.entry(id).or_default().extend(masks);
            }
            if !dups.is_empty() {
                self.out.dups.entry(id).or_default().extend(dups);
            }
        }
        missing
    }

    /// The full identity of the row label `l` with arguments `args` (for
    /// `E@s`, the last argument is the instance). Labels resolve to their
    /// effect by the unique row label, never by name.
    fn evidence(&self, l: &str, args: &[Ty]) -> Option<EffectLabel> {
        let (base, inst) = label_base(l);
        let effect = self.r.effect_by_label(base)?;
        let mut args: Vec<Ty> = args.iter().map(|a| self.s.zonk(a)).collect();
        let instance = if inst { args.pop() } else { None };
        Some(EffectLabel { effect, args, instance })
    }

    /// The mask evidence for the ambient labels `masked` lifted over a
    /// callee whose own labels are `own` (see `weaken`, Fable rc3 B1): each
    /// label `L` identical to `k` of the callee's own labels sits behind
    /// those `k` occurrences and becomes `MaskBehind[L, k]` (a dynamic skip
    /// `>= k`, i.e. an `L` from the callee's tail, is lifted past it; the
    /// callee's own `L`s reach it). `k = 0` is a plain `Mask[L]`.
    fn mask_evidence(&self, masked: Vec<(String, Vec<Ty>)>, own: &[(String, Vec<Ty>)]) -> Vec<(EffectLabel, u32)> {
        masked
            .into_iter()
            .filter_map(|(l, a)| {
                let a: Vec<Ty> = a.iter().map(|t| self.s.zonk(t)).collect();
                let behind = own
                    .iter()
                    .filter(|(ol, oa)| {
                        let oa: Vec<Ty> = oa.iter().map(|t| self.s.zonk(t)).collect();
                        *ol == l && self.s.identical(&a, &oa)
                    })
                    .count();
                Some((self.evidence(&l, &a)?, u32::try_from(behind).unwrap_or(u32::MAX)))
            })
            .collect()
    }

    /// Discharge queued tail obligations: the ambient tail becomes the
    /// callee's rigid tail and every label in front of it is masked.
    pub(super) fn resolve_tail_goals(&mut self) {
        let goals = std::mem::take(&mut self.tail_goals);
        for g in goals {
            let (labels, tail) = self.s.zonk(&Ty::Var(g.amb_var)).row_parts();
            let ok = if tail == g.tail {
                true
            } else if let Ty::Var(v) = tail {
                self.s.unify(&Ty::Var(v), &g.tail).is_ok()
            } else {
                false
            };
            if !ok {
                self.source = g.source;
                let msg = format!("This call may perform any effect in `{}`, but the effects available here are fixed and don't include them.", self.show_row(&g.tail));
                self.error("E_UNHANDLED_EFFECT", g.span, msg).hint = Some(format!("Allow `{}` in the enclosing row (`! {{... | {}}}`).", self.show_row(&g.tail), self.show_row(&g.tail)));
                continue;
            }
            let mut masks = g.front;
            masks.extend(labels.into_iter().filter(|(l, _)| l != DIVERGE));
            let masks = self.mask_evidence(masks, &g.own);
            if let (Some(id), false) = (g.call, masks.is_empty()) {
                self.out.masks.entry(id).or_default().extend(masks);
            }
        }
    }

    /// `use_effects` for a call: `collect` records the effects in active
    /// `OneShot` regions (not for `resume`, whose latent row is excluded).
    pub(super) fn use_effects_at(&mut self, row: &Ty, span: Span, what: &str, call: Option<NodeId>, collect: bool) {
        if collect {
            self.collect(row, span);
        }
        // Hidden default-value functions are named for the user, never as
        // `$default:owner.param` (Fable rc2 low).
        let callee = match what.strip_prefix(crate::resolve::DEFAULT_PREFIX) {
            Some(owner) => match owner.rsplit_once('.') {
                Some((f, p)) => format!("the default value of `{p}` in `{f}`"),
                None => format!("the default value of `{owner}`"),
            },
            None => format!("`{what}`"),
        };
        let blame = self.effect_blame.take();
        if !self.device_sites.is_empty() {
            let labels = self.s.zonk(row).row_parts().0;
            let top = self.device_sites.last_mut().expect("non-empty");
            for (l, _) in labels {
                top.entry(l).or_insert_with(|| (span, callee.clone()));
            }
        }
        let amb = self.ambient.clone();
        let mut missing = self.weaken(row, &amb, span, call);
        if missing.is_empty() {
            return;
        }
        missing.dedup();
        // A `device::open` body's effect: blame the call in the body that
        // performs it rather than `device::open` (when one call did it all).
        let blamed = blame.and_then(|b| {
            let mut sites = missing.iter().map(|m| b.get(m));
            let first = sites.next()??.clone();
            sites.all(|s| s.is_some_and(|x| x.0 == first.0)).then_some(first)
        });
        let (span, callee) = blamed.unwrap_or((span, callee));
        // Wave 6A F2: a wrapper not certified `thread_safe` inside a lambda,
        // a local `fn` or a trait method whose row is fixed.
        if let Some(i) = missing.iter().position(|m| m == FOREIGN_UNSYNC) {
            missing.remove(i);
            let msg = format!("{} calls foreign code through a `trusted pure` wrapper that trust.ker does not certify `thread_safe = true` (pure is not thread-safe), so it can't run in this function, whose type is fixed and may cross a thread (`par_map`, `isolate::run`, `task::spawn`).", callee);
            self.error("E_FOREIGN_NOT_THREAD_SAFE", span, msg).hint =
                Some("Review the C code and certify the wrapper with `thread_safe = true` in trust.ker, or call it from a named function on this thread instead.".into());
            if missing.is_empty() {
                return;
            }
        }
        let missing: Vec<String> = missing.into_iter().map(|m| if m == DIVERGE { "Diverge".to_string() } else { m }).collect();
        let list = missing.iter().map(|m| format!("`{}`", m)).collect::<Vec<_>>().join(" and ");
        let ctx = self.ctx.last().cloned();
        let explain = |l: &str| -> &'static str {
            match l {
                "Stdout" => "prints text",
                "Stderr" => "prints to standard error",
                "Stdin" => "reads input",
                "ReadFS" => "reads files",
                "WriteFS" => "writes files",
                "RuntimeStats" => "reads the runtime's allocation counters",
                "Clock" => "reads the clock",
                "Rand" => "uses randomness",
                "Sync" => "uses a shared cell (`std::shared`), whose value depends on the schedule",
                "Args" => "reads the command-line arguments",
                "Env" => "reads environment variables",
                "Foreign" => "calls foreign C code",
                "Net" => "uses the network",
                "Diverge" => "might not terminate",
                _ => "performs this effect",
            }
        };
        let why = explain(&missing[0]);
        if missing.len() == 1 && missing[0] == "Diverge" && !matches!(ctx, Some(EffCtx::Contract(_) | EffCtx::Assert)) {
            // Hidden `Diverge`: the caller must terminate.
            let who = match &ctx {
                Some(EffCtx::Fn { name, .. }) if name.starts_with(crate::resolve::DEFAULT_PREFIX) => {
                    format!("the default of `{}` must terminate", &name[crate::resolve::DEFAULT_PREFIX.len()..])
                }
                Some(EffCtx::Fn { name, .. }) if self.total => format!("`{}` is declared `total fn`", name),
                Some(EffCtx::Fn { name, .. }) => format!("`{}` must terminate", name),
                Some(EffCtx::Let(n)) => format!("the constant `{}` must be total", n),
                _ => "this code must terminate".to_string(),
            };
            let msg = format!("{}, but it calls {}, which might not terminate.", who, callee);
            self.error("E_DIVERGENCE", span, msg).hint = Some(match what.strip_prefix(crate::resolve::DEFAULT_PREFIX) {
                // A hidden default-value function has no declaration to mark.
                Some(_) => "Make that default value terminate (call only `total fn`s from it), or let the caller diverge.".to_string(),
                None => format!("Declare `{}` as `total fn` (D1 must then prove it terminates), or let the caller diverge.", what),
            });
            return;
        }
        match ctx {
            // A hidden default-value function (Fable F-L3): name the
            // default, not `$default:…`, and offer no signature edit (it has
            // no signature in the source).
            Some(EffCtx::Fn { name, .. }) if name.starts_with(crate::resolve::DEFAULT_PREFIX) => {
                let owner = &name[crate::resolve::DEFAULT_PREFIX.len()..];
                let msg = format!("A default value must be pure, but the default of `{}` calls {}, which needs {} (it {}).", owner, callee, list, why);
                self.error("E_UNHANDLED_EFFECT", span, msg).hint = Some("Compute the value in the function body instead, or have callers pass it explicitly.".into());
            }
            Some(EffCtx::Fn { name, ret_end, row: declared, local }) => {
                let kind = if declared.is_some() { "only allows the effects it declares" } else { "is declared pure (`-> T` with no `!` means no effects)" };
                let msg = format!("`{}` {}, but it calls {}, which needs {} (it {}).", name, kind, callee, list, why);
                let repair = if local { None } else { self.row_repair(ret_end, declared.as_ref(), &missing) };
                let hint = format!("Handle {} inside `{}`, or add {} to its signature (`! {{{}}}`).", list, name, list, missing.join(", "));
                let d = self.error("E_UNHANDLED_EFFECT", span, msg);
                d.hint = Some(hint);
                if let Some(rp) = repair {
                    d.repairs.push(rp);
                }
            }
            Some(EffCtx::Contract(k)) => {
                let msg = format!("Contracts must be pure, but this `{}` calls {}, which needs {} (it {}).", k.as_str(), callee, list, why);
                self.error("E_IMPURE_CONTRACT", span, msg).hint = Some("Contracts are checked (or erased) without running effects. Compute the value with a pure function instead.".into());
            }
            Some(EffCtx::Assert) => {
                let msg = format!("Assertions must be pure, but this `assert` calls {}, which needs {} (it {}).", callee, list, why);
                self.error("E_IMPURE_CONTRACT", span, msg).hint = Some("Compute the value first (`let ok = ...;`) and then `assert ok`.".into());
            }
            Some(EffCtx::Test(n)) => {
                let msg = format!("Tests must be hermetic, but test \"{}\" calls {}, which needs {} (it {}).", n, callee, list, why);
                let hint = if missing.iter().any(|m| m == "Rand") {
                    "Wrap the random part in `seeded(42, fn() { ... })` (or `with seeded(42);`) to make it deterministic.".to_string()
                } else if missing.iter().any(|m| m == "Sync") {
                    "Use `itest` for tests that use runtime-provided `Sync` cells (which cannot be handled locally).".to_string()
                } else if missing.iter().any(|m| m == "Args" || m == "Env") {
                    "Fake the command line with `cli::with_args([...], fn() { ... })` and the environment with `env::with_vars([\"NAME\": \"value\"], fn() { ... })`, or use `itest` for a live run.".to_string()
                } else {
                    format!("Handle {} inside the test with a `handle` block that fakes it.", list)
                };
                self.error("E_NONHERMETIC_TEST", span, msg).hint = Some(hint);
            }
            Some(EffCtx::Prop(n)) => {
                let msg = format!("Properties must be hermetic, but test \"{}\" calls {}, which needs {}.", n, callee, list);
                self.error("E_NONHERMETIC_TEST", span, msg).hint = Some("Handle the effect inside the property.".into());
            }
            Some(EffCtx::Let(n)) => {
                let msg = format!("Top-level constants must be pure, but `{}` calls {}, which needs {}.", n, callee, list);
                self.error("E_IMPURE_CONSTANT", span, msg).hint = Some("Make it a function instead: `fn name() { ... }`.".into());
            }
            Some(EffCtx::Lambda) | None => {
                let msg = format!("This code calls {}, which needs {}, but the surrounding function value may only use {}.", callee, list, self.show_row(&amb));
                self.error("E_UNHANDLED_EFFECT", span, msg).hint = Some("Pass this function somewhere that allows the effect, or handle it inside.".into());
            }
        }
    }


    // -----------------------------------------------------------------------
    // Scoped capabilities

    /// `fs::open_read_dir(path, fn(dir) { ... })` (and `open_write_dir`):
    /// the callback receives a capability `ReadDir@s` for a fresh skolem `s`,
    /// whose effect is handled by the call and may not escape it.
    pub(super) fn open_dir(&mut self, e: &'r Expr, callee: &'r Expr, b: BuiltinId, args: &[&'r Expr], expected: Option<&Ty>) -> Ty {
        let r = self.r;
        let bn = r.builtins[b.index()].name;
        let eff_name = if bn == "open_read_dir" { "ReadDir" } else { "WriteDir" };
        let Some(eff) = r.effects.iter().find(|x| x.name == eff_name && r.modules[x.module].is_std()).map(|x| x.id) else { return Ty::Error };
        self.expr(args[0], Some(&Ty::string()));
        let sk = self.s.fresh_rigid("dir", Kind::Type);
        let cap = Ty::Con(TyCon::Cap(eff), vec![sk.clone()]);
        let ret = self.expected_or_fresh(expected);
        let row = self.s.fresh_erow();
        let label = instanced_label(&r.effect(eff).label);
        let cb = Ty::Fn(vec![cap], Box::new(ret.clone()), Box::new(Ty::RowExt(label, vec![sk.clone()], Box::new(row.clone()))));
        self.expr(args[1], Some(&cb));
        let mut escapes = false;
        self.s.zonk(&ret).walk(&mut |x| escapes |= *x == sk);
        if escapes {
            let msg = format!("The `{}` capability can't escape the `{}` call that opened it.", eff_name, bn);
            self.error("E_SKOLEM_ESCAPE", e.span, msg).hint = Some("Return plain data from the callback.".into());
        }
        // Opening a read directory reads the file system; opening a write
        // directory writes it (reading never requires `WriteFS`).
        // A directory that cannot be opened throws its `IoError`.
        let fs_row = self.open_dir_row(bn, row);
        let fty = Ty::Fn(vec![Ty::string(), cb], Box::new(ret.clone()), Box::new(fs_row.clone()));
        self.out.insts.insert(callee.id, Inst { target: Target::Value(ValueRef::Builtin(b)), ty: fty.clone() });
        self.out.expr_types.insert(callee.id, fty);
        self.use_effects_at(&fs_row, e.span, bn, Some(e.id), true);
        ret
    }

    /// The row of opening a directory capability: `ReadFS` (`WriteFS` for a
    /// writable one), and `Throw[IoError]` for a directory that can't be
    /// opened, over `row`.
    fn open_dir_row(&mut self, bn: &str, row: Ty) -> Ty {
        let fs_label = if bn == "open_write_dir" { "WriteFS" } else { "ReadFS" };
        let mut fs_row = Ty::RowExt(fs_label.into(), vec![], Box::new(row));
        if let (Some(label), Some(io)) = (self.throw_label(), self.std_type("IoError")) {
            fs_row = Ty::RowExt(label, vec![Ty::Con(TyCon::Adt(io), vec![])], Box::new(fs_row));
        }
        fs_row
    }

    /// `with dir <- fs::open_read_dir(path); rest`: `open_dir` with the rest
    /// of the block as the callback (its pattern binds the capability).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_open_dir(&mut self, expr: &'r Expr, callee: &'r Expr, bi: BuiltinId, path: &'r Expr, pat: Option<&'r Pat>, b: &'r Block, rest: usize, expected: Option<&Ty>) -> Ty {
        let r = self.r;
        let bn = r.builtins[bi.index()].name;
        let eff_name = if bn == "open_read_dir" { "ReadDir" } else { "WriteDir" };
        let Some(eff) = r.effects.iter().find(|x| x.name == eff_name && r.modules[x.module].is_std()).map(|x| x.id) else { return Ty::Error };
        self.expr(path, Some(&Ty::string()));
        let sk = self.s.fresh_rigid("dir", Kind::Type);
        let cap = Ty::Con(TyCon::Cap(eff), vec![sk.clone()]);
        let ret = self.expected_or_fresh(expected);
        let row = self.s.fresh_erow();
        let label = instanced_label(&r.effect(eff).label);
        let lam_row = Ty::RowExt(label, vec![sk.clone()], Box::new(row.clone()));
        let saved = std::mem::replace(&mut self.ambient, lam_row.clone());
        self.ctx.push(EffCtx::Lambda);
        let mark = self.scope.len();
        if let Some(p) = pat {
            self.pat(p, &cap);
            if !p.is_irrefutable_syntax() {
                self.irrefutable.push(PendingIrrefutable { pat: p, ty: cap.clone(), ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "`with` binding" });
            }
        }
        self.block_from(b, rest, Some(&ret));
        self.scope.truncate(mark);
        self.ctx.pop();
        self.ambient = saved;
        let mut escapes = false;
        self.s.zonk(&ret).walk(&mut |x| escapes |= *x == sk);
        if escapes {
            let msg = format!("The `{}` capability can't escape the `{}` call that opened it.", eff_name, bn);
            self.error("E_SKOLEM_ESCAPE", expr.span, msg).hint = Some("Return plain data from the rest of the block.".into());
        }
        let cb = Ty::Fn(vec![cap], Box::new(ret.clone()), Box::new(lam_row));
        let fs_row = self.open_dir_row(bn, row);
        let fty = Ty::Fn(vec![Ty::string(), cb.clone()], Box::new(ret.clone()), Box::new(fs_row.clone()));
        self.out.insts.insert(callee.id, Inst { target: Target::Value(ValueRef::Builtin(bi)), ty: fty.clone() });
        self.out.expr_types.insert(callee.id, fty);
        self.use_effects_at(&fs_row, expr.span, bn, Some(expr.id), true);
        self.out.with_info.insert(expr.id, (cb, ret.clone()));
        self.out.expr_types.insert(expr.id, ret.clone());
        ret
    }


    fn tensor_set_sig(&mut self, bn: &str) -> (Vec<Ty>, Ty, Vec<Ty>) {
        let elem = self.s.fresh_ty();
        let dynset = |s: &mut Self, name: &str| Ty::Con(TyCon::DynFin, vec![s.s.fresh_rigid(name, Kind::Type)]);
        let tensor = |e: &Ty, s: Ty| Ty::Con(TyCon::Tensor, vec![e.clone(), s]);
        let (want, bound): (Vec<Ty>, Ty) = match bn {
            "sized" => {
                let n = dynset(self, "n");
                (vec![Ty::Con(TyCon::Array, vec![elem.clone()])], tensor(&elem, n))
            }
            "refine_shape" => {
                let (rr, cc) = (dynset(self, "r"), dynset(self, "c"));
                (vec![Ty::Con(TyCon::Array, vec![elem.clone()]), Ty::Tuple(vec![Ty::int(), Ty::int()])], tensor(&elem, Ty::Tuple(vec![rr, cc])))
            }
            _ => {
                let src = self.s.fresh_ty();
                let w = dynset(self, "w");
                (vec![tensor(&elem, src), Ty::int(), Ty::int()], tensor(&elem, w))
            }
        };
        let mut sks = Vec::new();
        bound.walk(&mut |x| {
            if let Ty::Rigid(_) = x {
                sks.push(x.clone());
            }
        });
        (want, bound, sks)
    }

    /// Whether any of the scope's skolems `sks` leaks: into its result, the
    /// ambient row, a type variable older than the scope (`n0`) bound while
    /// it was checked (an outer `var`, an outer closure's parameter), an
    /// argument an enclosing handler saw, or an outer binder.
    pub(super) fn tensor_skolems_escape(&mut self, sks: &[Ty], ret: &Ty, n0: u32, trail_mark: usize) -> bool {
        self.skolems_escape(sks, ret, n0, trail_mark, false)
    }

    /// [`Infer::tensor_skolems_escape`]; with `callsite`, the ambient labels
    /// a call copied into an older function value's open row
    /// (`callsite_rows`) don't count, everywhere but the ambient row
    /// itself (the device scope check, FB-1).
    pub(super) fn skolems_escape(&mut self, sks: &[Ty], ret: &Ty, n0: u32, trail_mark: usize, callsite: bool) -> bool {
        let mut escapes = self.mentions_skolems(ret, sks, callsite);
        if !escapes {
            self.s.zonk(&self.ambient).walk(&mut |x| escapes |= sks.contains(x));
        }
        if !escapes {
            let older: Vec<u32> = self.s.trail_since(trail_mark).iter().copied().filter(|u| *u < n0).collect();
            escapes = older.into_iter().any(|u| self.mentions_skolems(&Ty::Var(u), sks, callsite));
        }
        if !escapes {
            escapes = self.open_handlers.iter().any(|oh| oh.seen.iter().any(|(args, _)| args.iter().any(|a| self.mentions_skolems(a, sks, callsite))));
        }
        if !escapes {
            let outer: Vec<NodeId> = self.scope.iter().map(|(id, _)| *id).collect();
            escapes = outer.into_iter().any(|id| [self.out.binder_types.get(&id), self.out.pat_types.get(&id)].into_iter().flatten().any(|t| self.mentions_skolems(t, sks, callsite)));
        }
        escapes
    }

    /// Whether `t` mentions one of the skolems `sks` (after substitution).
    /// With `callsite`, a variable in `callsite_rows` contributes only its
    /// row's tail: its labels are an ambient row a call subsumed it into.
    pub(super) fn mentions_skolems(&self, t: &Ty, sks: &[Ty], callsite: bool) -> bool {
        if !callsite {
            let mut found = false;
            self.s.zonk(t).walk(&mut |x| found |= sks.contains(x));
            return found;
        }
        self.mentions_skolems_past_calls(t, sks, &mut HashSet::new())
    }

    fn mentions_skolems_past_calls(&self, t: &Ty, sks: &[Ty], seen: &mut HashSet<u32>) -> bool {
        match t {
            Ty::Var(v) => {
                // A variable already walked mentioned none (or the walk
                // would have stopped).
                if !seen.insert(*v) {
                    return false;
                }
                let Some(mut b) = self.s.binding(*v) else { return false };
                if self.callsite_rows.contains(v) {
                    while let Ty::RowExt(_, _, rest) = b {
                        b = rest;
                    }
                }
                self.mentions_skolems_past_calls(b, sks, seen)
            }
            Ty::Rigid(_) => sks.contains(t),
            Ty::Con(_, a) | Ty::Tuple(a) => a.iter().any(|x| self.mentions_skolems_past_calls(x, sks, seen)),
            Ty::Fn(p, r, e) => p.iter().any(|x| self.mentions_skolems_past_calls(x, sks, seen)) || self.mentions_skolems_past_calls(r, sks, seen) || self.mentions_skolems_past_calls(e, sks, seen),
            Ty::Record(r) => self.mentions_skolems_past_calls(r, sks, seen),
            Ty::RowExt(_, a, r) => a.iter().any(|x| self.mentions_skolems_past_calls(x, sks, seen)) || self.mentions_skolems_past_calls(r, sks, seen),
            Ty::Gen(_) | Ty::RowEmpty | Ty::Error => false,
        }
    }

    /// v0.8 `tensor::sized(xs, fn(x) { ... })` / `tensor::refine_shape(...)`
    /// / `tensor::window(...)`: direct callback form with the same skolem
    /// scope and escape checks as `with x <- tensor::...`.
    pub(super) fn call_tensor_set(&mut self, e: &'r Expr, callee: &'r Expr, bi: BuiltinId, args: &[&'r Expr], expected: Option<&Ty>) -> Ty {
        let bn = self.r.builtins[bi.index()].name;
        let (want, bound, sks) = self.tensor_set_sig(bn);
        for (a, t) in args[..want.len()].iter().zip(&want) {
            self.expr(a, Some(t));
        }
        let ret = self.expected_or_fresh(expected);
        let row = self.s.fresh_erow();
        let n0 = self.s.var_count();
        let (was_trail, trail_mark) = self.s.trail_start();
        let cb = Ty::Fn(vec![bound], Box::new(ret.clone()), Box::new(row.clone()));
        self.expr(args[want.len()], Some(&cb));
        let escapes = self.tensor_skolems_escape(&sks, &ret, n0, trail_mark);
        self.s.trail_end(was_trail);
        if escapes {
            let msg = format!("The index set opened by `tensor::{}` can't escape its callback (through the result or an outer variable).", bn);
            self.error("E_SKOLEM_ESCAPE", e.span, msg).hint = Some("Return plain data, such as a `Float` or `tensor::to_array(x)`, from the callback.".into());
        }
        let mut ps = want;
        ps.push(cb);
        let fty = Ty::Fn(ps, Box::new(ret.clone()), Box::new(row.clone()));
        self.out.insts.insert(callee.id, Inst { target: Target::Value(ValueRef::Builtin(bi)), ty: fty.clone() });
        self.out.expr_types.insert(callee.id, fty);
        self.use_effects_at(&row, e.span, bn, Some(e.id), true);
        ret
    }

    /// v0.8 `with x <- tensor::sized(xs)` / `tensor::refine_shape(xs, (r, c))`
    /// / `tensor::window(t, start, len)`: the rest of the block receives a
    /// tensor over fresh runtime index sets (skolems) that cannot escape it
    /// (through its result or an outer binding such as a captured `var`).
    pub(super) fn with_tensor_set(&mut self, expr: &'r Expr, callee: &'r Expr, bi: BuiltinId, args: Vec<&'r Expr>, pat: Option<&'r Pat>, b: &'r Block, rest: usize, expected: Option<&Ty>) -> Ty {
        let bn = self.r.builtins[bi.index()].name;
        let (want, bound, sks) = self.tensor_set_sig(bn);
        if args.len() != want.len() {
            let msg = format!("`with x <- tensor::{}(...)` takes {} argument{}.", bn, want.len(), if want.len() == 1 { "" } else { "s" });
            self.error("E_ARITY", expr.span, msg);
            return Ty::Error;
        }
        for (a, t) in args.iter().zip(&want) {
            self.expr(a, Some(t));
        }
        let ret = self.expected_or_fresh(expected);
        let row = self.s.fresh_erow();
        let n0 = self.s.var_count();
        let (was_trail, trail_mark) = self.s.trail_start();
        let saved = std::mem::replace(&mut self.ambient, row.clone());
        self.ctx.push(EffCtx::Lambda);
        let mark = self.scope.len();
        if let Some(p) = pat {
            self.pat(p, &bound);
        }
        self.block_from(b, rest, Some(&ret));
        self.scope.truncate(mark);
        self.ctx.pop();
        self.ambient = saved;
        let escapes = self.tensor_skolems_escape(&sks, &ret, n0, trail_mark);
        self.s.trail_end(was_trail);
        if escapes {
            let msg = format!("The index set opened by `tensor::{}` can't escape the rest of its block (through the result or an outer variable).", bn);
            self.error("E_SKOLEM_ESCAPE", expr.span, msg).hint = Some("Return plain data, such as a `Float` or `tensor::to_array(x)`, from the rest of the block.".into());
        }
        let cb = Ty::Fn(vec![bound], Box::new(ret.clone()), Box::new(row.clone()));
        let mut ps = want;
        ps.push(cb.clone());
        let fty = Ty::Fn(ps, Box::new(ret.clone()), Box::new(row.clone()));
        self.out.insts.insert(callee.id, Inst { target: Target::Value(ValueRef::Builtin(bi)), ty: fty.clone() });
        self.out.expr_types.insert(callee.id, fty);
        self.use_effects_at(&row, expr.span, bn, Some(expr.id), true);
        self.out.with_info.insert(expr.id, (cb, ret.clone()));
        self.out.expr_types.insert(expr.id, ret.clone());
        ret
    }

    /// `h.op` on a named handler `h : E@s`: the operation, performing the
    /// instanced label `E@s`.
    pub(super) fn cap_op(&mut self, eff: EffectId, cargs: &[Ty], name: &str, span: Span, e: &'r Expr) -> Ty {
        let r = self.r;
        let Some(o) = r.effect(eff).ops.iter().copied().find(|o| r.op(*o).name == name) else {
            let msg = format!("The capability `{}` has no operation `{}`.", r.effect(eff).name, name);
            self.error("E_RECORD_FIELD", span, msg);
            return Ty::Error;
        };
        let sc = self.out.op_schemes[o.index()].clone();
        let np = r.effect(eff).params.len();
        let mut args: Vec<Ty> = cargs.iter().take(np).cloned().collect();
        for k in sc.kinds.iter().skip(np) {
            args.push(self.s.fresh(*k));
        }
        let ty = sc.ty.instantiate(&args);
        let ty = match ty {
            Ty::Fn(p, rt, _) => {
                let fresh = self.s.fresh_erow();
                Ty::Fn(p, rt, Box::new(Ty::RowExt(instanced_label(&r.effect(eff).label), cargs.to_vec(), Box::new(fresh))))
            }
            other => other,
        };
        self.out.insts.insert(e.id, Inst { target: Target::Value(ValueRef::Op(o)), ty: ty.clone() });
        ty
    }

    /// Is the built-in predicate `p` assumed by the current definition?
    pub(super) fn pred_given(&self, p: &Pred) -> bool {
        let z = self.s.zonk(p.subject());
        self.pred_givens.iter().any(|g| std::mem::discriminant(g) == std::mem::discriminant(p) && self.s.zonk(g.subject()) == z)
    }

    /// The `multi` operation of the effect behind `label`, if any.
    pub(super) fn multi_op(&self, label: &str) -> Option<(String, String)> {
        let e = self.r.effect_by_label(label_base(label).0)?;
        let ei = self.r.effect(e);
        ei.ops.iter().find(|o| self.r.op(**o).sig.op_mod() == OpMod::Multi).map(|o| (ei.name.clone(), self.r.op(*o).name.clone()))
    }

    fn thread_safe_label(&self, label: &str) -> bool {
        label == DIVERGE || self.r.effect_by_label(label_base(label).0).is_some_and(|e| self.r.effect(e).thread_safe)
    }

    /// Check a built-in predicate at a use. `OneShot[e]` closes a still
    /// flexible tail to the labels actually used (tail closure: it never
    /// absorbs an ambient `multi` effect).
    pub(super) fn check_pred(&mut self, p: &Pred, span: Span, source: SourceId) {
        let saved = self.source;
        self.source = source;
        match p {
            Pred::OneShot(t) => {
                let (labels, tail) = self.s.zonk(t).row_parts();
                for (l, _) in &labels {
                    if let Some((eff, op)) = self.multi_op(l) {
                        let msg = format!("This needs `OneShot` effects (each continuation resumed at most once), but `{}` has the `multi` operation `{}`, which may resume more than once.", eff, op);
                        self.error("E_NOT_ONESHOT", span, msg).hint = Some(format!("Handle `{}` inside, or move this call out of the `multi` region.", eff));
                    }
                }
                match tail {
                    Ty::Var(_) => self.flexible_row_obligation(p, &tail, span, source),
                    Ty::Rigid(_) if !self.pred_given(&Pred::OneShot(tail.clone())) => {
                        let shown = self.show_row(&tail);
                        let msg = format!("This needs `OneShot` effects, but `{}` may contain `multi` operations.", shown);
                        self.error("E_NOT_ONESHOT", span, msg).hint = Some(format!("Add `where OneShot[{}]` to the signature.", shown));
                    }
                    _ => {}
                }
            }
            Pred::ThreadSafe(t) => {
                let (labels, tail) = self.s.zonk(t).row_parts();
                for (l, _) in &labels {
                    if !self.thread_safe_label(l) {
                        let msg = format!("This needs thread-safe effects, but the capability `{}` is not marked thread-safe.", label_name(l));
                        self.error("E_NOT_THREADSAFE", span, msg).hint = Some("Handle the effect before crossing the thread boundary.".into());
                    }
                }
                if let Ty::Var(_) = tail {
                    self.flexible_row_obligation(p, &tail, span, source);
                } else if let Ty::Rigid(_) = tail {
                    if !self.pred_given(&Pred::ThreadSafe(tail.clone())) {
                        let shown = self.show_row(&tail);
                        self.error("E_NOT_THREADSAFE", span, format!("This needs thread-safe effects, but `{}` may contain capabilities that aren't.", shown)).hint =
                            Some(format!("Add `where ThreadSafe[{}]` to the signature.", shown));
                    }
                }
            }
            Pred::Send(t) => {
                let z = self.s.zonk(t);
                if let Some((why, hint)) = self.not_send(&z) {
                    let msg = format!("This value must be `Send` (safe to move to another thread), but {}.", why);
                    self.error("E_NOT_SEND", span, msg).hint = Some(hint);
                }
            }
            Pred::Data(t) => {
                let z = self.s.zonk(t);
                let mut bad = false;
                let mut device = false;
                let mut foreign = false;
                z.walk(&mut |x| {
                    bad |= matches!(x, Ty::Fn(..) | Ty::Con(TyCon::Cont | TyCon::Cap(_), _));
                    device |= self.is_device_tensor(x);
                    foreign |= self.is_foreign_handle(x);
                });
                if foreign && !bad {
                    // v1.2: a foreign handle is a key into its context's table.
                    let msg = format!("This needs plain data, but `{}` contains a foreign handle (a C resource owned by this context).", self.show(&z));
                    self.error("E_NOT_DATA", span, msg);
                } else if device && !bad {
                    // v1.1: a device tensor is a handle into its session.
                    let msg = format!("This needs plain data, but `{}` contains a device tensor (copy it back with `device::to_host` first).", self.show(&z));
                    self.error("E_NOT_DATA", span, msg);
                } else if bad {
                    let msg = format!("This needs plain data, but `{}` contains functions, continuations or capabilities.", self.show(&z));
                    self.error("E_NOT_DATA", span, msg);
                }
            }
            Pred::AssocEq(tr, subj, n, out) => {
                if !self.solve_assoc(*tr, subj, n, out, span) {
                    self.assoc_deferred.push((p.clone(), span, source));
                }
            }
            Pred::Trait(..) => {}
        }
        self.source = saved;
    }

    /// A `OneShot`/`ThreadSafe` obligation on a row whose tail is still a
    /// variable (audit H2/H3): the obligation is never dropped. The
    /// definition's own row (the ambient tail) may still grow, so it is
    /// checked again when the definition is done; any other flexible tail
    /// is closed now, so it can never absorb a `multi` or thread-affine
    /// effect later — unless a queued tail goal already fixes it to a rigid
    /// row, which is then checked instead.
    fn flexible_row_obligation(&mut self, p: &Pred, tail: &Ty, span: Span, source: SourceId) {
        let Ty::Var(v) = tail else { return };
        let (_, amb_tail) = self.s.zonk(&self.ambient).row_parts();
        if amb_tail == *tail && !self.closing_rows {
            self.deferred_rows.push((p.clone(), span, source));
            return;
        }
        // v0.3 (Fable rc3 S3): a queued tail goal already says what this
        // tail is: an argument closure called a function with a rigid tail
        // (`fwd_state(fn() { hide_w(f) })` with `fwd_state ... where
        // OneShot[e]`), so the goal binds the tail to that rigid row.
        // Closing it to `{}` first made the goal fail for sure. Discharge
        // the goal now and check the obligation on the rigid row it binds
        // (which then needs its own `OneShot`/`ThreadSafe` given). Only
        // programs rejected before are affected.
        if self.discharge_tail_goals_on(*v) {
            let rest = self.s.zonk(tail);
            if !matches!(rest.row_parts().1, Ty::Var(_)) {
                let q = match p {
                    Pred::OneShot(_) => Pred::OneShot(rest),
                    Pred::ThreadSafe(_) => Pred::ThreadSafe(rest),
                    _ => return,
                };
                self.check_pred(&q, span, source);
                return;
            }
        }
        if let (_, Ty::Var(v)) = self.s.zonk(tail).row_parts() {
            self.s.bind_var(v, Ty::RowEmpty);
        }
    }

    /// Resolve now the queued tail goals whose ambient row ends in the
    /// flexible tail `v` (see `flexible_row_obligation`). Returns whether
    /// there were any.
    fn discharge_tail_goals_on(&mut self, v: u32) -> bool {
        let goals = std::mem::take(&mut self.tail_goals);
        let (now, later): (Vec<TailGoal>, Vec<TailGoal>) = goals.into_iter().partition(|g| self.s.zonk(&Ty::Var(g.amb_var)).row_parts().1 == Ty::Var(v));
        if now.is_empty() {
            self.tail_goals = later;
            return false;
        }
        let saved = self.source;
        self.tail_goals = now;
        self.resolve_tail_goals();
        self.source = saved;
        self.tail_goals = later;
        true
    }

    /// Check the deferred row obligations, closing what is still flexible.
    pub(super) fn close_deferred_rows(&mut self, from: usize) {
        let ps: Vec<_> = self.deferred_rows.drain(from.min(self.deferred_rows.len())..).collect();
        let was = std::mem::replace(&mut self.closing_rows, true);
        for (p, span, src) in ps {
            self.check_pred(&p, span, src);
        }
        self.closing_rows = was;
    }

    /// The local binders a value may hold on to (audit H3): the binders it
    /// names, everything a closure in it mentions, and — through `let`
    /// aliases and local `fn`s — what those closures capture in turn.
    /// Continuation binders used as `resume(...)` inside a closure count too.
    pub(super) fn value_refs(&self, e: &'r Expr, out: &mut Vec<NodeId>) {
        let r = self.r;
        match &e.kind {
            ExprKind::Var(_) => {
                if let Some(Res::Local(LocalId(b))) = r.res.get(&e.id) {
                    self.follow_ref(*b, out);
                }
            }
            ExprKind::Lambda(_, body) => self.block_refs(body, out),
            ExprKind::Block(b) => {
                if let Some(t) = &b.tail {
                    self.value_refs(t, out);
                }
            }
            ExprKind::If(_, then, els) => {
                if let Some(t) = &then.tail {
                    self.value_refs(t, out);
                }
                if let Some(x) = els {
                    self.value_refs(x, out);
                }
            }
            ExprKind::Match(_, arms) => arms.iter().for_each(|a| self.value_refs(&a.body, out)),
            ExprKind::Tuple(xs) | ExprKind::Array(xs) => xs.iter().for_each(|x| self.value_refs(x, out)),
            ExprKind::Record(fs) | ExprKind::StructLit { fields: fs, .. } => fs.iter().for_each(|f| self.value_refs(&f.value, out)),
            ExprKind::RecordUpdate(b, fs) => {
                self.value_refs(b, out);
                fs.iter().for_each(|f| self.value_refs(&f.value, out));
            }
            ExprKind::Ascribe(x, _) | ExprKind::Field(x, _, _) => self.value_refs(x, out),
            ExprKind::Index(x, _) => self.value_refs(x, out),
            // A constructor application holds its arguments; another call's
            // result is described by its type.
            ExprKind::Call(c, args) if matches!(c.kind, ExprKind::Ctor(_)) => args.iter().for_each(|a| self.value_refs(a, out)),
            // v1.0-rc2 (Sol task 15): ... unless that type can hide a
            // closure (a function, a type variable, a nominal type): then
            // the result may hold on to the callee or what it was given
            // (`let g = wrap(fn() { k(()) })`).
            ExprKind::Call(c, args) => {
                let mut may_hide = true;
                if let Some(t) = self.out.expr_types.get(&e.id) {
                    may_hide = false;
                    self.s.zonk(t).walk(&mut |x| may_hide |= matches!(x, Ty::Fn(..) | Ty::Var(_) | Ty::Rigid(_) | Ty::Con(TyCon::Adt(_), _)));
                }
                if may_hide {
                    // v1.0-final (Fable H1): calling a first-class
                    // continuation (`let k = resume; let v = k(x)`) gives
                    // the handler's result, as `resume(x)` does; it never
                    // holds `k` itself.
                    let cont_callee = self.out.expr_types.get(&c.id).is_some_and(|t| matches!(self.s.zonk(t), Ty::Con(TyCon::Cont, _)));
                    if !cont_callee {
                        self.value_refs(c, out);
                    }
                    args.iter().for_each(|a| self.value_refs(a, out));
                }
            }
            _ => {}
        }
    }

    fn follow_ref(&self, b: NodeId, out: &mut Vec<NodeId>) {
        if out.contains(&b) {
            return;
        }
        out.push(b);
        if let Some(v) = self.let_values.get(&b).copied() {
            self.value_refs(v, out);
        }
        if let Some(body) = self.local_fn_bodies.get(&b).copied() {
            self.block_refs(body, out);
        }
    }

    fn block_refs(&self, body: &'r Block, out: &mut Vec<NodeId>) {
        let r = self.r;
        let mut found = Vec::new();
        crate::totality::visit_block(body, &mut |y| {
            if let Some(b) = r.resume_of.get(&y.id) {
                found.push(*b);
            }
            if let (ExprKind::Var(_), Some(Res::Local(LocalId(b)))) = (&y.kind, r.res.get(&y.id)) {
                found.push(*b);
            }
        });
        for b in found {
            self.follow_ref(b, out);
        }
    }

    /// Why a type is not `Send` (sealed auto-trait), if it isn't, and the
    /// repair to suggest (v1.0-final, Fable H1: a type parameter without
    /// the bound gets `where Send[a]`).
    fn not_send(&self, t: &Ty) -> Option<(String, String)> {
        // rc2 (Neon M9): a tensor's shape is a phantom index-set type (a
        // runtime set is a skolem); only its element decides `Send`.
        fn erase_shapes(t: &Ty) -> Ty {
            let all = |xs: &[Ty]| xs.iter().map(erase_shapes).collect::<Vec<_>>();
            match t {
                Ty::Con(TyCon::Tensor, a) => Ty::Con(TyCon::Tensor, a.first().map(erase_shapes).into_iter().collect()),
                Ty::Con(c, a) => Ty::Con(*c, all(a)),
                Ty::Fn(p, r, row) => Ty::Fn(all(p), Box::new(erase_shapes(r)), Box::new(erase_shapes(row))),
                Ty::Tuple(a) => Ty::Tuple(all(a)),
                Ty::Record(row) => Ty::Record(Box::new(erase_shapes(row))),
                Ty::RowExt(l, a, rest) => Ty::RowExt(l.clone(), all(a), Box::new(erase_shapes(rest))),
                other => other.clone(),
            }
        }
        let t = erase_shapes(&self.s.zonk(t));
        let mut why = None;
        t.walk(&mut |x| {
            if why.is_some() {
                return;
            }
            let handle_first = "Handle the effect before crossing the thread boundary.";
            match x {
                Ty::Con(TyCon::Cont, _) => why = Some(("it contains a continuation (`resume`)".to_string(), "Resume inside the handler clause instead of capturing the continuation.".to_string())),
                Ty::Con(TyCon::Cap(e), _) if !self.r.effect(*e).thread_safe => why = Some((format!("it contains the thread-affine capability `{}`", self.r.effect(*e).name), handle_first.to_string())),
                // v1.1: a device tensor belongs to its session's thread.
                _ if self.is_device_tensor(x) => why = Some(("it contains a `DeviceTensor`, which belongs to the device session (and thread) that made it".to_string(), "Copy it to the host with `device::to_host` and send the host tensor.".to_string())),
                // v1.2: a foreign handle lives in its context's handle table.
                _ if self.is_foreign_handle(x) => why = Some((format!("it contains the foreign handle `{}`, which belongs to the context (and thread) that opened it", self.show(x)), "Keep foreign handles on the thread that created them.".to_string())),
                Ty::Fn(_, _, row) => {
                    for (l, _) in self.s.zonk(row).row_parts().0 {
                        if !self.thread_safe_label(&l) {
                            why = Some((format!("it is a closure performing `{}`, which is not thread-safe", label_name(&l)), handle_first.to_string()));
                            break;
                        }
                    }
                }
                Ty::Rigid(v) if !self.pred_given(&Pred::Send(x.clone())) => {
                    let name = self.s.rigid_name(*v);
                    why = Some((format!("`{}` is a type parameter without a `Send` bound", name), format!("Add `where Send[{}]` to the enclosing function's signature.", name)));
                }
                _ => {}
            }
        });
        why
    }

    /// `Send` capture analysis: an argument passed where `Send[t]` is
    /// required must not capture a continuation.
    pub(super) fn send_captures(&mut self, t: &Ty, params: &[Ty], args: &[&'r Expr]) {
        let zt = self.s.zonk(t);
        for (a, p) in args.iter().zip(params) {
            let zp = self.s.zonk(p);
            let mut hit = zp == zt;
            zp.walk(&mut |x| hit |= *x == zt);
            if !hit {
                continue;
            }
            // Everything the argument may hold on to, through `let`-bound
            // closures and local `fn`s too (audit H3). Only binders from
            // outside the argument matter: a handler inside a spawned
            // closure owns its own `resume`.
            let mut refs = Vec::new();
            self.value_refs(a, &mut refs);
            for b in refs {
                let name = self.scope.iter().rev().find(|(id, _)| *id == b).map(|(_, n)| n.clone());
                let is_cont = self.active_conts.contains(&b);
                if !is_cont && name.is_none() {
                    continue;
                }
                let bt = self.out.binder_types.get(&b).map(|t| self.s.zonk(t)).unwrap_or(Ty::Error);
                let mut cont = is_cont;
                bt.walk(&mut |z| cont |= matches!(z, Ty::Con(TyCon::Cont, _)));
                if cont {
                    self.error("E_NOT_SEND", a.span, "This closure must be `Send` (safe to move to another thread), but it captures a continuation (`resume`), which can't leave its handler.").hint =
                        Some("Resume inside the handler clause instead of capturing the continuation.".into());
                    break;
                }
                if let Some((why, hint)) = self.not_send(&bt) {
                    let msg = format!("This value must be `Send` (safe to move to another thread), but it captures `{}`, and {}.", name.unwrap_or_default(), why);
                    self.error("E_NOT_SEND", a.span, msg).hint = Some(hint);
                    break;
                }
            }
        }
    }

    /// Check the predicates still pending at the end of a definition.
    pub(super) fn check_pending_preds(&mut self) {
        let ps = std::mem::take(&mut self.pending_preds);
        for (p, span, src) in ps {
            self.check_pred(&p, span, src);
        }
        self.close_oneshot_tails(0);
        self.close_deferred_rows(0);
    }

    /// Check a `OneShot` region's obligation on a collected row tail
    /// (`check_oneshot_region`, rc2 Neon HIGH-3). The labels it has
    /// resolved to, less those the handlers inside the region handle, may
    /// not be `multi`; a rigid rest needs a `OneShot` given; a rest still
    /// flexible is deferred to the end of the definition when `defer`, and
    /// is otherwise closed like any `OneShot[e]` obligation (the
    /// definition's own row is closed with it).
    pub(super) fn check_oneshot_tail(&mut self, ob: OneShotTail, defer: bool, reported: &mut HashSet<String>) {
        let saved = self.source;
        self.source = ob.source;
        let (labels, tail) = self.s.zonk(&ob.tail).row_parts();
        let mut inner: Vec<Option<&(String, Vec<Ty>)>> = ob.handled.iter().map(Some).collect();
        for (l, args) in &labels {
            let s = &self.s;
            if let Some(h) = inner.iter_mut().find(|h| h.is_some_and(|(hl, ha)| hl == l && !s.args_apart(args, ha))) {
                *h = None;
                continue;
            }
            if let Some((eff, op)) = self.multi_op(l) {
                if reported.insert(eff.clone()) {
                    let msg = format!("{} must be one-shot, but it calls a function that may perform `{}`, whose `multi` operation `{}` may resume more than once.", ob.what, eff, op);
                    self.error("E_NOT_ONESHOT", ob.span, msg).hint = Some(format!("Perform `{}` outside this region, or handle it inside.", eff));
                }
            }
        }
        match tail {
            Ty::Rigid(_) if !self.pred_given(&Pred::OneShot(tail.clone())) => {
                let shown = self.show_row(&tail);
                if reported.insert(shown.clone()) {
                    let msg = format!("{} must be one-shot, but it may perform any effect in `{}`, including `multi` operations.", ob.what, shown);
                    self.error("E_NOT_ONESHOT", ob.span, msg).hint = Some(format!("Add `where OneShot[{}]` to the signature.", shown));
                }
            }
            Ty::Var(_) if defer => {
                let handled = inner.iter().flatten().map(|h| (*h).clone()).collect();
                self.oneshot_tails.push(OneShotTail { tail, handled, ..ob });
            }
            Ty::Var(_) => self.check_pred(&Pred::OneShot(tail), ob.span, ob.source),
            _ => {}
        }
        self.source = saved;
    }

    /// Check the deferred `OneShot` tail obligations from `from` on.
    pub(super) fn close_oneshot_tails(&mut self, from: usize) {
        let obs: Vec<_> = self.oneshot_tails.drain(from.min(self.oneshot_tails.len())..).collect();
        let mut reported = HashSet::new();
        for ob in obs {
            self.check_oneshot_tail(ob, false, &mut reported);
        }
    }

}
