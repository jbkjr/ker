//! Effect row checking and elaboration (`Mask`/`Dup`), built-in predicates
//! (`OneShot`/`ThreadSafe`/`Send`/`Data`), totality/divergence checking and
//! scoped capabilities.

use std::collections::HashSet;

use crate::ast::*;
use crate::diag::RepairEdit;
use crate::resolve::*;
use crate::span::{SourceId, Span};
use crate::types::*;

use super::payload::{Node, Step};
use super::{DivCtx, EffCtx, Infer, Inst, OneShotTail, Origin, PendingIrrefutable, Role, TailGoal, Target, UnsyncOwner, Wanted};

impl<'r> Infer<'r> {
    // -----------------------------------------------------------------------
    // Totality and divergence

    /// May a missing `Diverge` be inferred into the current definition's
    /// row (an unmarked private `fn`, at its own top level)?
    fn div_inferable(&self) -> bool {
        self.div_infer && matches!(self.ctx.last(), Some(EffCtx::Fn { local: false, .. }))
    }

    /// `Diverge` performed in a body whose declared row ends in `tail`: it
    /// is noted on the function, and this returns true when that is enough.
    /// The closures the body called share the tail, so it doesn't go there:
    /// a loop in the body says nothing about them. Only the row of code with
    /// a `resume` around it must show it, as it is the type of `resume` too,
    /// unless that row was already fixed as one that always finishes, by a
    /// closure used as such.
    fn owns_div(&mut self, tail: u32) -> bool {
        if !self.s.is_declared_tail(tail) || !self.div_inferable() {
            return false;
        }
        self.needs_div.extend(self.def);
        if self.handled.is_empty() && self.active_conts.is_empty() {
            return true;
        }
        let row = |t: &Ty| self.s.zonk(t).row_parts();
        let fixed = self.deferred_preds.iter().any(|(p, ..)| matches!(p, Pred::Carries(p, r) if row(r) == (vec![], Ty::RowEmpty) && row(p) == (vec![], Ty::Var(tail))));
        if fixed {
            self.s.bind_var(tail, Ty::RowEmpty);
        }
        fixed
    }

    /// Wave 6A F2: may a missing hidden `Foreign~unsync` be absorbed here?
    /// A named function, top-level or local (at its own top level, through
    /// contracts and asserts), gains it in its type (`settle_group_effects`,
    /// `local_fn`); a test, a property and a constant run on the calling
    /// thread and absorb it. A lambda or a trait method whose row is fixed
    /// cannot: its type is what a thread boundary sees. `None` when it
    /// cannot be absorbed, else the function that gains it, if any.
    pub(super) fn can_absorb_unsync(&self) -> Option<Option<UnsyncOwner>> {
        match self.ctx.iter().rev().find(|c| !matches!(c, EffCtx::Contract(_) | EffCtx::Assert(_))) {
            // Only in a definition `infer_scc` infers (a later run of
            // inference can assume the label), not in a trait or impl method.
            Some(EffCtx::Fn { local: true, .. }) if self.def.is_some_and(|d| self.current_scc.contains(&d) && self.r.def(d).kind != DefKind::ImplMethod) => {
                Some(self.open_local_fns.last().map(|b| UnsyncOwner::Local(*b)))
            }
            Some(EffCtx::Fn { local: false, .. }) => self.def.filter(|d| self.r.def(*d).kind == DefKind::Fn).map(|d| Some(UnsyncOwner::Def(d))),
            Some(EffCtx::Test(_) | EffCtx::Prop(_) | EffCtx::Let(_)) => Some(None),
            _ => None,
        }
    }

    /// Absorb the hidden `Foreign~unsync` of a callee whose row is `callee`
    /// into the current definition, if it can.
    fn absorb_unsync(&mut self, callee: &Ty) -> bool {
        let Some(owner) = self.can_absorb_unsync() else { return false };
        let wrapper = self.unsync_wrapper(callee);
        match owner {
            // The group needs the label from here on, so its members carry
            // it now: a later use sees it, as in a run that assumed it, and
            // only an earlier one can have seen a type without it.
            Some(UnsyncOwner::Def(d)) if self.current_scc.contains(&d) && !self.needs_unsync.contains(&d) => {
                let mut scc: Vec<DefId> = self.current_scc.iter().copied().collect();
                scc.sort_by_key(|d| d.index());
                self.label_group_unsync(&scc, wrapper);
            }
            Some(UnsyncOwner::Def(d)) => {
                self.needs_unsync.insert(d);
            }
            Some(UnsyncOwner::Local(b)) => {
                self.local_unsync.insert(b);
            }
            None => return true,
        }
        if let (Some(o), Some(w)) = (owner, wrapper) {
            self.unsync_wrappers.entry(o).or_insert(w);
        }
        true
    }

    /// `row` with the hidden `Foreign~unsync` label in front, as local
    /// `fn` `b` carries it, behind a variable bound to `row` on which the
    /// wrapper `b` reaches is noted for messages.
    pub(super) fn with_local_unsync(&mut self, b: NodeId, row: Ty) -> Ty {
        let rest = self.s.fresh_erow();
        if let Ty::Var(v) = rest {
            self.s.bind_var(v, row);
            if let Some(&w) = self.unsync_wrappers.get(&UnsyncOwner::Local(b)) {
                self.unsync_tails.insert(v, w);
            }
        }
        Ty::RowExt(FOREIGN_UNSYNC.into(), vec![], Box::new(rest))
    }

    /// The uncertified wrapper behind the hidden `Foreign~unsync` label of
    /// a function type or row, for messages: the label carries it as a note
    /// on the row's variables, made where a use of a definition puts the
    /// label in a type ([`Infer::note_unsync`]) and passed on where a call
    /// adds the label to a flexible row (`weaken`).
    pub(super) fn unsync_wrapper(&self, t: &Ty) -> Option<DefId> {
        let (unsync, vars) = self.unsync_row_vars(t);
        vars.iter().find_map(|v| self.unsync_tails.get(v).copied()).filter(|_| unsync)
    }

    /// Note `wrapper` on the hidden `Foreign~unsync` label of the type `t`
    /// that a use of a definition gave (see [`Infer::unsync_wrapper`]).
    pub(super) fn note_unsync(&mut self, t: &Ty, wrapper: DefId) {
        let (unsync, vars) = self.unsync_row_vars(t);
        for v in vars.into_iter().filter(|_| unsync) {
            self.unsync_tails.entry(v).or_insert(wrapper);
        }
    }

    /// Whether the row of `t` (a function type or a row) has the hidden
    /// `Foreign~unsync` label, and the row variables on its chain, bound
    /// or not.
    fn unsync_row_vars(&self, t: &Ty) -> (bool, Vec<u32>) {
        let mut cur = match self.s.shallow(t) {
            Ty::Fn(_, _, row) => *row,
            row => row,
        };
        let (mut unsync, mut vars) = (false, Vec::new());
        loop {
            match cur {
                Ty::Var(v) => {
                    vars.push(v);
                    match self.s.binding(v) {
                        Some(b) => cur = b.clone(),
                        None => break,
                    }
                }
                Ty::RowExt(l, _, rest) => {
                    unsync |= l == FOREIGN_UNSYNC;
                    cur = *rest;
                }
                _ => break,
            }
        }
        (unsync, vars)
    }

    /// The certificate of `wrapper`, and the wrappers whose trust.ker entries
    /// for the same extern lack `thread_safe = true`: an extern is thread-safe
    /// only when every entry for it says so, so `wrapper` itself may be none
    /// of them.
    fn unsync_entries(&self, wrapper: DefId) -> Option<(&crate::ffi::TrustCert, Vec<DefId>)> {
        let trusted = &self.r.foreign.trusted;
        let cert = trusted.get(&wrapper)?;
        let mut lacking: Vec<DefId> = trusted.iter().filter(|(_, c)| c.extern_def == cert.extern_def && !c.thread_safe).map(|(w, _)| *w).collect();
        lacking.sort_by_key(|d| d.index());
        Some((cert, lacking))
    }

    /// The `E_FOREIGN_NOT_THREAD_SAFE` message: `who` runs an uncertified
    /// wrapper (`wrapper`, when known) where `fits` says a thread-crossing
    /// function type is fixed.
    pub(super) fn unsync_message(&self, who: &str, wrapper: Option<DefId>, fits: UnsyncFit) -> String {
        let reason = match wrapper.and_then(|w| Some((w, self.unsync_entries(w)?))) {
            Some((w, (cert, lacking))) => {
                let elsewhere = if cert.thread_safe {
                    let names: Vec<String> = lacking.iter().map(|d| format!("`{}`", self.r.def(*d).qualified)).collect();
                    format!(" (whose own entry says `thread_safe = true`, but not every entry for that extern does: see {})", names.join(", "))
                } else {
                    String::new()
                };
                format!(
                    "{} calls foreign code that trust.ker certifies `trusted pure` but not `thread_safe = true` (pure is not thread-safe): the extern `{}`, through the wrapper `{}`{}",
                    who,
                    self.r.def(cert.extern_def).qualified,
                    self.r.def(w).qualified,
                    elsewhere
                )
            }
            None => format!("{} calls foreign code through a `trusted pure` wrapper that trust.ker does not certify `thread_safe = true` (pure is not thread-safe)", who),
        };
        let fits = match fits {
            UnsyncFit::Body => "it can't run in this function, whose type is fixed and may cross a thread".to_string(),
            UnsyncFit::Value(Some(ty)) => format!("it can't be used as `{}`: a function of that type may run on another thread", ty),
            UnsyncFit::Value(None) => "it can't be used at a fixed function type that may cross a thread".to_string(),
        };
        format!("{}, so {} (`par_map`, `isolate::run`, `task::spawn`).", reason, fits)
    }

    /// The hint for `E_FOREIGN_NOT_THREAD_SAFE`: certify every wrapper of the
    /// extern, or keep the call on this thread.
    pub(super) fn unsync_hint(&self, wrapper: Option<DefId>) -> String {
        let on_this_thread = "or call it on this thread instead (`map` in place of `par_map`, or before `isolate::run` or `task::spawn`).";
        match wrapper.and_then(|w| self.unsync_entries(w)) {
            Some((cert, lacking)) => format!(
                "Review the C code of `{}` and add `thread_safe = true` to the {} {} in the trust.ker of package `{}`, {}",
                cert.symbol,
                if lacking.len() == 1 { "entry" } else { "entries" },
                lacking.iter().map(|d| format!("`trusted pure {}`", self.r.foreign.trusted[d].record.wrapper)).collect::<Vec<_>>().join(", "),
                cert.package,
                on_this_thread
            ),
            None => format!("Review the C code and certify the wrapper with `thread_safe = true` in trust.ker, {}", on_this_thread),
        }
    }

    /// Report `E_FOREIGN_NOT_THREAD_SAFE` at `span`.
    pub(super) fn report_unsync(&mut self, who: &str, wrapper: Option<DefId>, fits: UnsyncFit, span: Span) {
        let msg = self.unsync_message(who, wrapper, fits);
        let hint = self.unsync_hint(wrapper);
        self.error("E_FOREIGN_NOT_THREAD_SAFE", span, msg).hint = Some(hint);
    }

    /// Whether the innermost effect context forbids `Diverge` (even while its
    /// row tail is still a flexible inference variable, as in an unannotated
    /// `total fn`).
    fn forbids_div(&self) -> bool {
        matches!(self.ctx.last(), Some(EffCtx::Fn { must_finish: Some(_), .. }))
    }

    /// What else the code in `ctx` can do about a call or loop that may run
    /// forever, as the end of a hint: a function that must finish may give
    /// up its own `total`, but not its trait's, and neither may take
    /// `Diverge` among its effects ([`Self::check_total_effects`]).
    fn way_out(&self, ctx: &Option<EffCtx>) -> String {
        match ctx {
            Some(EffCtx::Fn { must_finish: Some(MustFinish::Written), .. }) => ", or drop `total` from `total fn`".into(),
            Some(EffCtx::Fn { name, must_finish: Some(MustFinish::ByTrait(t)), .. }) => self.held_by_trait(*t, name),
            _ => String::new(),
        }
    }

    /// The end of a hint for an impl of `name`, which `t` declares `total`.
    fn held_by_trait(&self, t: TraitId, name: &str) -> String {
        format!(". `{}` declares `{name}` total, so every impl of it must finish, and neither a `decreases` clause nor dropping `total` changes that", self.r.trait_(t).name)
    }

    /// A `total` function's own effects never hold `Diverge`: `total` says
    /// that it finishes, `Diverge` that it may not. `own` is what its
    /// declaration in module `m` says they are, and `at` is where.
    /// `Diverge@s` is `Diverge` here too.
    pub(super) fn check_total_effects(&mut self, m: usize, own: &Ty, at: Span) {
        if self.labels_off() {
            return;
        }
        if own.row_parts().0.iter().any(|(l, _)| label_base(l).0 == DIVERGE) {
            self.refuse_total_with_diverge(m, at);
        }
    }

    /// The same for a function type and for what a trait method declares,
    /// whatever any implementation of it does, from the row as written:
    /// `written` records a `Diverge` whether or not the row's type keeps the
    /// label, so this holds with labels off too.
    pub(super) fn check_total_written(&mut self, m: usize, written: &super::WrittenRow, at: Span) {
        if written.has_diverge {
            self.refuse_total_with_diverge(m, at);
        }
    }

    /// The row `own` that the impl's method `f` writes, at `at`, fits the row
    /// `declared` that the trait `t` gives the method there, as the row of a
    /// call fits its caller's. Returns the row that the body is checked
    /// against ([`Self::named_in`]). Callers go by `declared`, so the evidence
    /// between the two is recorded for the method's declaration, whose body
    /// runs under it. Whatever types the method is used at, that evidence only
    /// leaves out labels of `declared` and keeps the others in their order: a
    /// method that names each of its trait's labels, in any order and however
    /// often, has none.
    pub(super) fn fit_method_row(&mut self, t: TraitId, f: &FnDecl, own: &Ty, declared: &Ty, at: Span) -> Ty {
        // A row variable that the signature doesn't fix is the one the trait
        // has in its place. Where the trait has none, the row says that there
        // may be effects the trait knows nothing of.
        let (tail, trait_tail) = (self.s.zonk(own).row_parts().1, declared.row_parts().1);
        let open = matches!(tail, Ty::Var(_)) && (!matches!(trait_tail, Ty::Rigid(_)) || self.s.unify(&tail, &trait_tail).is_err());
        let extra = if open { vec![self.show_row(&tail)] } else { self.weaken(own, declared, at, None) };
        let body = self.named_in(own, declared);
        if extra.is_empty() {
            self.weaken(&body, declared, at, Some(f.id));
            return body;
        }
        let (labels, tail) = self.s.zonk(declared).row_parts();
        let allowed = match Ty::row(labels.into_iter().filter(|(l, _)| l != DIVERGE).collect(), tail) {
            Ty::RowEmpty => "none".to_string(),
            row => format!("only `{}`", self.show_row(&row)),
        };
        let name = &self.r.trait_(t).name;
        let msg = format!("`{}` declares the effects `{}`, but the trait `{name}` allows it {allowed}.", f.name, self.show_row(own));
        let hint = if extra.iter().all(|l| l == "Diverge") {
            format!("Drop `Diverge` here{}.", self.held_by_trait(t, &f.name))
        } else {
            format!("An impl's method may have fewer effects than its trait's, never more, because callers go by the trait's. Drop the others here, or declare them in `{name}`.")
        };
        self.error("E_EFFECT_MISMATCH", at, msg).hint = Some(hint);
        self.refused_rows.push((self.source, at));
        body
    }

    /// The labels of `declared` that `own` names, every copy of each in the
    /// order they have there, then the labels of `own` that `declared` lacks,
    /// and the rest of `own`. How often `own` names a label says nothing.
    fn named_in(&self, own: &Ty, declared: &Ty) -> Ty {
        let (named, tail) = self.s.zonk(own).row_parts();
        let allowed = self.s.zonk(declared).row_parts().0;
        let has = |row: &[(String, Vec<Ty>)], (l, args): &(String, Vec<Ty>)| row.iter().any(|(m, other)| m == l && !self.s.args_apart(args, other));
        let kept = allowed.iter().filter(|label| has(&named, label));
        let others = named.iter().filter(|label| !has(&allowed, label));
        Ty::row(kept.chain(others).cloned().collect(), tail)
    }

    fn refuse_total_with_diverge(&mut self, m: usize, at: Span) {
        let msg = "`total` says that this function always finishes, but `Diverge` among its effects says that it may run forever. The two can't stand together.";
        let d = self.error_in(m, "E_NOT_TOTAL", at, msg);
        d.hint = Some("Drop `Diverge` from the effects if the function always finishes, or drop `total` if it may run forever.".into());
        let row = (d.source, at);
        self.refused_rows.push(row);
    }

    /// The innermost callable or check and innermost `handle` part enclosing
    /// the current expression.
    pub(super) fn current_loop_owner(&self) -> (Option<super::LoopOwner>, Option<super::HandlerPlace>) {
        if let Some(ov) = self.loop_owner_override {
            return ov;
        }
        let owner = if let Some(&c) = self.callable_stack.last() {
            Some(c)
        } else if let Some((tr, mi)) = self.default_method {
            Some(super::LoopOwner::Default(tr, mi))
        } else {
            self.def.map(super::LoopOwner::Def)
        };
        let part = self
            .part_stack
            .last()
            .and_then(|&(depth, place)| (depth == self.callable_stack.len()).then_some(place));
        (owner, part)
    }

    pub(super) fn enter_part(&mut self, handle: NodeId, part: super::HandlerPart) {
        self.part_stack.push((self.callable_stack.len(), super::HandlerPlace { handle, part }));
    }

    pub(super) fn leave_part(&mut self, span: Option<Span>) {
        let Some((depth, place)) = self.part_stack.pop() else {
            return;
        };
        let Some(span) = span else {
            return;
        };
        if depth != self.callable_stack.len() {
            return;
        }
        let Some(idx) = self.recursion_site else {
            return;
        };
        let owner = self.current_loop_owner().0;
        let site = &mut self.out.loop_sites[idx];
        if site.part.is_none()
            && site.owner == owner
            && site.source == self.source
            && span.start <= site.span.start
            && site.span.end <= span.end
        {
            site.part = Some(place);
        }
    }

    /// Ask for `Diverge` here, for the reason `message`. `fix` says what to
    /// change in the code; [`Self::way_out`] adds what else can be done.
    pub(super) fn require_div(&mut self, kind: super::LoopKind, message: &str, span: Span, fix: &str) {
        let (owner, part) = self.current_loop_owner();
        self.out.loop_sites.push(super::LoopSite {
            source: self.source,
            span,
            kind,
            owner,
            part,
            reason: message.to_string(),
            fix: fix.to_string(),
        });
        if self.labels_off() {
            return;
        }
        self.div_reason.get_or_insert_with(|| message.to_string());
        let z = self.s.zonk(&self.ambient);
        let (labels, tail) = z.row_parts();
        if labels.iter().any(|(l, _)| l == DIVERGE) {
            return;
        }
        if let Ty::Var(v) = tail {
            if self.owns_div(v) {
                return;
            }
            if !self.forbids_div() {
                let fresh = self.s.fresh_erow();
                self.s.bind_var(v, Ty::RowExt(DIVERGE.into(), vec![], Box::new(fresh)));
                return;
            }
        }
        if self.div_inferable() {
            if let Some(d) = self.def {
                self.needs_div.insert(d);
            }
            return;
        }
        let (code, msg, repair) = match self.ctx.last().cloned() {
            // A hidden default-value function has no `total` keyword to drop.
            Some(EffCtx::Fn { name, .. }) if name.starts_with(crate::resolve::DEFAULT_PREFIX) => {
                let msg = format!("{} A default value must always finish.", message);
                self.error("E_DIVERGENCE", span, msg).hint = Some("Make the default value terminate, or have callers pass the argument.".into());
                return;
            }
            Some(EffCtx::Fn { local, must_finish: Some(MustFinish::Written), .. }) => {
                // Drop the `total` keyword (and the space after it).
                let repair = if !local { self.total_kw } else { None }.map(|kw| RepairEdit {
                    description: "drop `total`".into(),
                    start: kw.start,
                    end: kw.end + 1,
                    replacement: String::new(),
                    required_digest: String::new(),
                    applicability: "authority-change".into(),
                });
                ("E_NOT_TOTAL", format!("{} This function is declared `total fn`, so it must always finish.", message), repair)
            }
            // Total by its trait's word. (A function that need not finish
            // has `Diverge` among its effects, written or not.)
            Some(EffCtx::Fn { .. }) => ("E_DIVERGENCE", format!("{} This function is declared total (no `Diverge` in its effects).", message), None),
            Some(EffCtx::Contract(k)) => ("E_IMPURE_CONTRACT", format!("{} Contracts (`{}`) must be pure and total.", message, k.as_str()), None),
            Some(EffCtx::Assert(kw)) => ("E_IMPURE_CONTRACT", format!("{} {} must be pure and total.", message, assertions(kw).0), None),
            Some(EffCtx::Let(n)) => ("E_DIVERGENCE", format!("{} The constant `{}` must be total.", message, n), None),
            _ => ("E_DIVERGENCE", message.to_string(), None),
        };
        let hint = format!("To fix this, {fix}{}.", self.way_out(&self.ctx.last().cloned()));
        let d = self.error(code, span, msg);
        d.hint = Some(hint);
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
        let name = self.r.ty(tid).name.clone();
        // How many flips the path takes does not matter, only their parity:
        // an odd number brings a `T` in, an even number hands one out.
        let given = self.flow.as_ref().is_none_or(|(_, c)| c.given_itself(tid));
        let how = if given { format!("take in a `{}`, directly or through the functions and effects it uses", name) } else { format!("hand a `{}` to a function it receives", name) };
        let msg = format!("Matching on `{}` may not terminate: `{}` contains a function that can {} (a negatively recursive type).", name, name, how);
        self.require_div_in(super::LoopKind::NegativeType, &msg, span, &format!("do without taking a `{name}` apart here"), ambient, ctx, div);
    }

    /// Require `Div` in a saved effect context (used by deferred D2, D3 and `for` checks).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn require_div_in(&mut self, kind: super::LoopKind, msg: &str, span: Span, fix: &str, ambient: &Ty, ctx: &Option<EffCtx>, div: DivCtx) {
        let saved_amb = std::mem::replace(&mut self.ambient, ambient.clone());
        let saved_ctx = std::mem::take(&mut self.ctx);
        let saved_div = self.div_ctx();
        let saved_owner = self.loop_owner_override.replace((div.owner, div.part));
        self.set_div_ctx(div);
        self.ctx.extend(ctx.iter().cloned());
        self.require_div(kind, msg, span, fix);
        self.loop_owner_override = saved_owner;
        self.set_div_ctx(saved_div);
        self.ctx = saved_ctx;
        self.ambient = saved_amb;
    }

    pub(super) fn div_ctx(&self) -> DivCtx {
        let (owner, part) = self.current_loop_owner();
        DivCtx { def: self.def, infer: self.div_infer, total: self.total, total_kw: self.total_kw, owner, part }
    }

    pub(super) fn set_div_ctx(&mut self, d: DivCtx) {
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
        let (mut labels, mut tail) = self.s.zonk(row).row_parts();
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
                if self.discharge_tail_goals_on(*v) {
                    let (zlabels, ztail) = self.s.zonk(row).row_parts();
                    labels = zlabels;
                    tail = ztail;
                    if let Ty::Var(v2) = &tail {
                        let (_, amb_tail2) = self.s.zonk(&self.ambient).row_parts();
                        if amb_tail2 == tail {
                            ambient_tail = true;
                        } else {
                            self.close_row_in_region(*v2, span);
                            tail = Ty::RowEmpty;
                        }
                    }
                } else {
                    self.close_row_in_region(*v, span);
                    tail = Ty::RowEmpty;
                }
            }
        }
        let scc_tail = self.is_scc_row_tail(&tail);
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
            // The ambient tail — and any unannotated
            // same-SCC peer's still-inferred row tail — is kept too; it may
            // still resolve to `multi` effects.
            if matches!(tail, Ty::Rigid(_)) || ambient_tail || scc_tail {
                let rest = inner.iter().flatten().map(|h| (*h).clone()).collect();
                c.tails.push((tail.clone(), span, rest));
            }
        }
    }

    fn is_scc_row_tail(&self, tail: &Ty) -> bool {
        matches!(tail, Ty::Var(_))
            && self
                .mono
                .values()
                .any(|t| matches!(self.s.shallow(t), Ty::Fn(_, _, r) if self.s.zonk(&r).row_parts().1 == *tail))
    }

    /// The boundary row of the named function, impl method or trait default
    /// body being checked, when directly in its body (not inside a lambda,
    /// local `fn`, contract or assertion).
    fn boundary_row(&self) -> Option<&Ty> {
        match self.ctx.iter().rev().find(|c| matches!(c, EffCtx::Fn { .. } | EffCtx::Lambda(_) | EffCtx::Contract(_) | EffCtx::Assert(_))) {
            Some(EffCtx::Fn { local: false, boundary, .. }) => boundary.as_ref(),
            _ => None,
        }
    }

    /// Row weakening `row <= ambient` with effect elaboration (PLAN_V1 §1.2):
    /// labels match by three-valued matching (identical, apart or
    /// undetermined). Every call site records a symbolic [`RowCoercion`]
    /// mapping each callee prefix slot (including labels unified into a
    /// flexible callee tail) to its exact ambient slot, plus whether a callee
    /// tail sits behind all explicit ambient labels. After monomorphization,
    /// lowering turns each non-identity effect key into a single `Mask` or
    /// `Reindex` depth map (see [`RowCoercion`]). Returns the labels that
    /// don't fit.
    pub(super) fn weaken(&mut self, callee: &Ty, amb: &Ty, span: Span, call: Option<NodeId>) -> Vec<String> {
        let (cl, ct) = self.s.zonk(callee).row_parts();
        let (mut al, mut at) = self.s.zonk(amb).row_parts();
        let mut consumed = vec![false; al.len()];
        let mut callee_slots: Vec<((String, Vec<Ty>), CoercionTarget)> = Vec::new();
        let mut missing = Vec::new();
        let throw_label = self.throw_label();
        let error_ty = self.std_type("Error").map(|t| Ty::Con(TyCon::Adt(t), vec![]));
        for own in &cl {
            let (l, args) = own;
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
                // duplicate contracted onto the same ambient slot.
                let open_j = cands.iter().copied().find(|j| {
                    self.open_handlers.iter().any(|h| {
                        h.label == *l
                            && h.args.iter().map(|a| self.s.zonk(a)).collect::<Vec<_>>() == al[*j].1
                            && (!consumed[*j] || h.seen.iter().map(|(sa, _)| sa).chain(std::iter::once(&al[*j].1)).any(|sa| self.s.args_apart(&args, sa)))
                    })
                });
                // Fable Twist C: `Throw[t]` converts through `ToError[t]`
                // only at the boundary of a named function, impl method or
                // trait default body: directly in its body (not in a lambda,
                // local `fn`, contract or assertion), into the `Throw[Error]`
                // its boundary row carries (never one an inner `handle` adds).
                let boundary = self.boundary_row().cloned();
                let own_from = boundary.as_ref().map(|b| al.len().saturating_sub(self.s.zonk(b).row_parts().0.len()));
                let err_j = if Some(l) == throw_label.as_ref() && args.len() == 1 {
                    if let (Some(err_ty), Some(from)) = (&error_ty, own_from) {
                        cands.iter().copied().find(|j| *j >= from && al[*j].1.len() == 1 && self.s.zonk(&al[*j].1[0]) == *err_ty)
                    } else {
                        None
                    }
                } else {
                    None
                };
                // A still-unknown error type at the boundary converts through
                // `ToError[t]` instead of unifying `t := Error`: the identity
                // `ToError[Error]` makes that right whatever `t` settles to,
                // and the result doesn't depend on whether `t` settles before
                // or after this use. A declared row with several `Throw`s
                // keeps matching by unification.
                let unknown_err = err_j.is_some() && matches!(args[0], Ty::Var(_)) && own_from.is_some_and(|from| cands.iter().filter(|j| **j >= from).count() == 1);
                let pick = cands
                    .iter()
                    .copied()
                    .find(|j| !consumed[*j] && open_j.is_none_or(|o| *j < o) && self.s.identical(&args, &al[*j].1))
                    .or(open_j)
                    .or_else(|| cands.iter().copied().find(|j| !consumed[*j] && !self.s.args_apart(&args, &al[*j].1)));
                let dup = if pick.is_none() { cands.iter().copied().find(|j| !self.s.args_apart(&args, &al[*j].1)) } else { None };
                if let Some(j) = pick.or(dup).filter(|j| !unknown_err || err_j != Some(*j)) {
                    if pick.is_some() && !consumed[j] {
                        consumed[j] = true;
                    }
                    callee_slots.push(((l.clone(), args.clone()), CoercionTarget::Amb(j)));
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
                if let Some(ej) = err_j {
                    callee_slots.push(((l.clone(), args.clone()), CoercionTarget::Converted(ej)));
                    if let Some(te) = self.r.trait_named("ToError") {
                        let site = call.and_then(|id| self.site(id, UseAt::Expr, Role::Method(te, 0)));
                        self.wanted.push(Wanted { tr: te, ty: args[0].clone(), span, source: self.source, def: self.def, origin: Origin::Use("Throw[Error]".into()), site, spent: Default::default() });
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
            // No ambient label: extend a flexible ambient tail (unless this is
            // `Diverge` inside an unannotated `total fn`).
            if let Ty::Var(v) = at {
                if l == DIVERGE && self.owns_div(v) {
                    at = self.s.shallow(&at);
                    continue;
                }
                // The hidden `Foreign~unsync` belongs to the function that
                // can take it on, not to its open row: a parameter's row may
                // share that variable, and only the function reaches the
                // wrapper.
                let owned = l == FOREIGN_UNSYNC && self.can_absorb_unsync().is_some();
                if !(l == DIVERGE && self.forbids_div()) && (!self.s.is_pure(v) || l == DIVERGE) && !owned {
                    let fresh = self.s.fresh_erow();
                    if l == FOREIGN_UNSYNC {
                        if let (Some(w), Ty::Var(fv)) = (self.unsync_wrapper(callee), &fresh) {
                            self.unsync_tails.insert(*fv, w);
                        }
                    }
                    let ext = Ty::RowExt(l.clone(), args.clone(), Box::new(fresh.clone()));
                    if self.s.unify(&Ty::Var(v), &ext).is_err() {
                        self.error(
                            "E_INFINITE_TYPE",
                            span,
                            format!("This effect row would be infinite: `{}` refers to its own row.", label_name(l)),
                        );
                        continue;
                    }
                    let j = al.len();
                    al.push((l.clone(), args.clone()));
                    consumed.push(true);
                    if l != DIVERGE && l != FOREIGN_UNSYNC {
                        callee_slots.push(((l.clone(), args), CoercionTarget::Amb(j)));
                    }
                    at = self.s.shallow(&fresh);
                    continue;
                }
            }
            if l == DIVERGE && self.div_inferable() {
                if let Some(d) = self.def {
                    self.needs_div.insert(d);
                }
                continue;
            }
            if l == FOREIGN_UNSYNC && self.absorb_unsync(callee) {
                continue;
            }
            missing.push(label_name(l).to_string());
        }
        // A callee that shares the ambient tail has just seen it grow. An
        // idempotent label it gained is already in the ambient row.
        let (grown, rest) = self.s.zonk(&ct).row_parts();
        let ct = if grown.iter().all(|(l, _)| (l == DIVERGE || l == FOREIGN_UNSYNC) && al.iter().any(|(x, _)| x == l)) { rest } else { ct };
        match &ct {
            Ty::RowEmpty | Ty::Error => {
                if let Some(id) = call {
                    self.record_coercions(id, al, callee_slots, false);
                }
            }
            Ty::Var(_) if at == ct => {
                if let Some(id) = call {
                    self.record_coercions(id, al, callee_slots, true);
                }
            }
            // A pure tail (`isolate::run`'s `e`) holds only what the
            // arguments put there, and the tail of a declared row, which a
            // closure called in that function's body shares, only what the
            // body does: it takes nothing from the ambient row. With loop
            // labels on, its `Diverge` reaches the caller: paid if the
            // ambient row has it, closed to `{}` where the context can't
            // take it, and otherwise owed by the ambient row (`Carries`).
            // With loop labels off, no label can enter a pure tail, so it
            // stays open under its pending `Pure` obligation.
            Ty::Var(cv) if self.s.is_pure(*cv) => {
                if !self.labels_off() && !al.iter().any(|(l, _)| l == DIVERGE) {
                    match at {
                        Ty::Var(_) if !self.forbids_div() => self.deferred_preds.push((Pred::Carries(ct.clone(), at.clone()), span, self.source, self.def)),
                        _ => drop(self.s.unify(&ct, &Ty::RowEmpty)),
                    }
                }
                if let Some(id) = call {
                    self.record_coercions(id, al, callee_slots, false);
                }
            }
            Ty::Var(cv) => {
                // A flexible callee tail takes the unconsumed ambient labels
                // (excluding scoped-skolem labels whose scope opened after `cv`
                // was created) followed by `at`. Appending each unconsumed
                // label to `callee_slots` with its true ambient index `j`
                // preserves the exact permutation when an earlier callee label
                // landed behind an unconsumed ambient label.
                let rest_ixs: Vec<usize> = (0..al.len())
                    .filter(|&j| !consumed[j] && al[j].0 != FOREIGN_UNSYNC && !self.label_has_newer_skolem(&al[j].1, *cv))
                    .collect();
                let rest = Ty::row(rest_ixs.iter().map(|&j| al[j].clone()).collect(), at.clone());
                if self.s.unify(&ct, &rest).is_err() {
                    missing.push(self.show_needed(&ct, amb));
                }
                for j in rest_ixs {
                    if al[j].0 != DIVERGE && al[j].0 != FOREIGN_UNSYNC {
                        callee_slots.push((al[j].clone(), CoercionTarget::Amb(j)));
                    }
                }
                if let Some(id) = call {
                    let has_tail = !matches!(at, Ty::RowEmpty | Ty::Error);
                    self.record_coercions(id, al, callee_slots, has_tail);
                }
            }
            _ => {
                if at == ct {
                    if let Some(id) = call {
                        self.record_coercions(id, al, callee_slots, true);
                    }
                } else if let Ty::Var(av) = at {
                    if self.s.is_declared_tail(av) {
                        missing.push(self.show_needed(&ct, amb));
                    } else {
                        self.tail_goals.push(TailGoal { amb_var: av, tail: ct.clone(), amb: al, callee: callee_slots, call, span, source: self.source });
                    }
                } else {
                    missing.push(self.show_needed(&ct, amb));
                }
            }
        }
        missing
    }

    /// A row a call needs, as a missing-effect message shows it: without
    /// `Diverge` where the ambient row `amb` allows it.
    fn show_needed(&self, row: &Ty, amb: &Ty) -> String {
        let hide_diverge = self.s.zonk(amb).row_parts().0.iter().any(|(l, _)| l == DIVERGE);
        let (labels, tail) = self.s.zonk(row).row_parts();
        self.show_row(&Ty::row(labels.into_iter().filter(|(l, _)| !(hide_diverge && l == DIVERGE)).collect(), tail))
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

    /// Partition a call site's weakening into one [`RowCoercion`] per effect
    /// family (`EffectId`), dropping any family guaranteed to be the identity
    /// under every monomorphization.
    fn record_coercions(&mut self, id: NodeId, amb: Vec<(String, Vec<Ty>)>, callee: Vec<((String, Vec<Ty>), CoercionTarget)>, has_tail: bool) {
        let mut order: Vec<EffectId> = Vec::new();
        let mut per_eff: std::collections::HashMap<EffectId, (Vec<EffectLabel>, Vec<(EffectLabel, CoercionTarget)>)> = std::collections::HashMap::new();
        let mut remap: Vec<Option<(EffectId, usize)>> = Vec::with_capacity(amb.len());
        for (l, args) in &amb {
            if let Some(el) = self.evidence(l, args) {
                let eff = el.effect;
                let entry = per_eff.entry(eff).or_insert_with(|| {
                    order.push(eff);
                    (Vec::new(), Vec::new())
                });
                let local_j = entry.0.len();
                entry.0.push(el);
                remap.push(Some((eff, local_j)));
            } else {
                remap.push(None);
            }
        }
        for ((l, args), target) in &callee {
            let Some(el) = self.evidence(l, args) else { continue };
            let eff = el.effect;
            let mapped_target = match *target {
                CoercionTarget::Amb(j) => match remap.get(j).copied().flatten() {
                    Some((te, lj)) if te == eff => CoercionTarget::Amb(lj),
                    _ => continue,
                },
                CoercionTarget::Converted(ej) => match remap.get(ej).copied().flatten() {
                    Some((te, lj)) if te == eff => CoercionTarget::Converted(lj),
                    _ => continue,
                },
            };
            let entry = per_eff.entry(eff).or_insert_with(|| {
                order.push(eff);
                (Vec::new(), Vec::new())
            });
            entry.1.push((el, mapped_target));
        }
        let mut out = Vec::new();
        for eff in order {
            let Some((amb_e, callee_e)) = per_eff.remove(&eff) else { continue };
            let all_ident = callee_e.iter().enumerate().all(|(i, (_, t))| *t == CoercionTarget::Amb(i));
            let trivial = (!has_tail && all_ident) || (has_tail && callee_e.len() == amb_e.len() && all_ident);
            if !trivial {
                out.push(RowCoercion { effect: eff, amb: amb_e, callee: callee_e, has_tail });
            }
        }
        if !out.is_empty() {
            self.out.coercions.entry(id).or_default().extend(out);
        }
    }

    /// Discharge queued tail obligations: the ambient tail becomes the
    /// callee's rigid tail, and any labels resolved into `amb_var` are
    /// appended behind `g.amb` before recording the coercion.
    pub(super) fn resolve_tail_goals(&mut self) {
        let goals = std::mem::take(&mut self.tail_goals);
        for mut g in goals {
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
            g.amb.extend(labels);
            if let Some(id) = g.call {
                self.record_coercions(id, g.amb, g.callee, true);
            }
        }
    }

    /// `Carries[p, r]`: if the pure row `p` holds `Diverge`, `r` gets it,
    /// and `r` closed without it closes `p`. Returns whether that settled
    /// it; with both still open it waits (`retry_deferred_preds`, or a
    /// scheme). A declared row can't name `p`: its function may diverge if
    /// a parameter or the result can still fill `p`, and `p` is closed
    /// otherwise. The declared rows of one recursive group diverge
    /// together, so between two of them nothing is owed.
    fn carry(&mut self, p: &Ty, r: &Ty, span: Span) -> bool {
        if self.labels_off() || self.is_carried(p, r) {
            return true;
        }
        let rt = self.s.zonk(r).row_parts().1;
        let (pl, pt) = self.s.zonk(p).row_parts();
        match rt {
            Ty::Var(v) if self.s.is_declared_tail(v) => {
                let owner = self.declared_tails.iter().find(|(_, dt)| self.s.zonk(&Ty::Var(*dt)).row_parts().1 == rt).map(|(d, _)| *d);
                match pt {
                    Ty::Var(cv) if pl.is_empty() && self.s.is_declared_tail(cv) => {}
                    Ty::Var(cv) if pl.is_empty() && !owner.is_some_and(|d| self.in_signature(d, cv)) => drop(self.s.unify(&pt, &Ty::RowEmpty)),
                    _ => self.needs_div.extend(owner),
                }
            }
            Ty::Var(v) if !pl.is_empty() => {
                let fresh = self.s.fresh_erow();
                self.s.bind_var(v, Ty::RowExt(DIVERGE.into(), vec![], Box::new(fresh)));
            }
            Ty::Var(_) => return false,
            _ if pl.is_empty() && matches!(pt, Ty::Var(_)) => drop(self.s.unify(&pt, &Ty::RowEmpty)),
            _ => {
                let by_trait = self.def.and_then(|d| self.r.fn_decl(d)).and_then(|f| match self.r.must_finish(f)? {
                    MustFinish::ByTrait(t) => Some(self.held_by_trait(t, &f.name)),
                    MustFinish::Written => None,
                });
                let (msg, hint) = match pt {
                    Ty::Var(v) if self.s.is_declared_tail(v) => (
                        "This calls a function value that might not terminate, in a function value that must always finish.",
                        "Call one that always finishes, or allow `Diverge` in the type of the function value that calls it (only if it isn't written `total`).".into(),
                    ),
                    _ => (
                        "This finishes only if the function it gave to `isolate::run` or `par_map` does, and that function may not terminate.",
                        format!("Give it a function that always finishes{}.", by_trait.as_deref().unwrap_or(", or let the caller diverge")),
                    ),
                };
                self.error("E_DIVERGENCE", span, msg.to_string()).hint = Some(hint);
            }
        }
        true
    }

    /// Whether `r` already holds any `Diverge` that `p` may, now and however
    /// their variables are solved.
    fn is_carried(&self, p: &Ty, r: &Ty) -> bool {
        let (rl, rt) = self.s.zonk(r).row_parts();
        let (pl, pt) = self.s.zonk(p).row_parts();
        // A rigid `p` (a `where Pure[e]` row) may hold `Diverge`: only
        // `r` ending in the same `e` holds it for sure.
        rl.iter().any(|(l, _)| l == DIVERGE) || pl.is_empty() && (matches!(pt, Ty::RowEmpty | Ty::Error) || rt == pt)
    }

    /// Drop the pending `Carries` obligations that hold already. A body that
    /// calls many closures leaves one for each, and generalizing a local
    /// `fn` reads all that are pending.
    pub(super) fn drop_carried(&mut self) {
        let mut preds = std::mem::take(&mut self.deferred_preds);
        preds.retain(|(p, ..)| !matches!(p, Pred::Carries(p, r) if self.is_carried(p, r)));
        self.deferred_preds = preds;
    }

    /// Settle the pending `Carries` obligations: until a round settles none,
    /// since closing one row, or giving it `Diverge`, can settle another.
    pub(super) fn settle_carries(&mut self) {
        let saved = (self.source, self.def);
        loop {
            let (carries, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut self.deferred_preds).into_iter().partition(|(p, ..)| matches!(p, Pred::Carries(..)));
            self.deferred_preds = rest;
            let before = carries.len();
            let mut open = 0;
            for (p, span, src, def) in carries {
                (self.source, self.def) = (src, def);
                if matches!(&p, Pred::Carries(pr, r) if !self.carry(pr, r, span)) {
                    self.deferred_preds.push((p, span, src, def));
                    open += 1;
                }
            }
            if open == 0 || open == before {
                break;
            }
        }
        (self.source, self.def) = saved;
    }

    /// Whether the signature of definition `d` mentions the variable `v`.
    fn in_signature(&self, d: DefId, v: u32) -> bool {
        self.sigs.get(&d).is_some_and(|sig| {
            let mut vars = Vec::new();
            sig.params.iter().chain([&sig.ret]).for_each(|t| self.s.free_vars(t, &mut vars));
            vars.contains(&v)
        })
    }

    /// Whether a row's tail can add no `multi` or thread-affine effect: it
    /// is closed, or open only to `Diverge` (a declared row's).
    fn tail_is_closed(&self, tail: &Ty) -> bool {
        match tail {
            Ty::RowEmpty | Ty::Error => true,
            Ty::Var(v) => self.s.is_declared_tail(*v),
            _ => false,
        }
    }

    /// Check and elaborate a call's effects, closing a flexible local/shared
    /// tail inside active `OneShot` regions. When `cont` is `Some(pos)`, the
    /// callee is a continuation whose latent row is excluded from its own
    /// handler clause's `OneShot` region.
    pub(super) fn use_call_effects(&mut self, row: &Ty, span: Span, what: &str, call: Option<NodeId>, flex_local: bool, cont: Option<Option<usize>>) {
        let saved = self.flex_local;
        self.flex_local = flex_local;
        if let Some(pos) = cont {
            self.collect_from(row, span, pos);
        }
        self.use_effects_at(row, span, what, call, cont.is_none());
        self.flex_local = saved;
    }

    /// `use_effects` for a call: `collect` records the effects in active
    /// `OneShot` regions (not for `resume`, whose latent row is excluded).
    pub(super) fn use_effects_at(&mut self, row: &Ty, span: Span, what: &str, call: Option<NodeId>, collect: bool) {
        if collect {
            self.collect(row, span);
        }
        let callee = default_value_name(what).unwrap_or_else(|| format!("`{what}`"));
        let blame = self.effect_blame.take();
        let fillers = std::mem::take(&mut self.row_fillers);
        let method_fix = self.method_fix.take();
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
            let wrapper = self.unsync_wrapper(row);
            self.report_unsync(&callee, wrapper, UnsyncFit::Body, span);
            if missing.is_empty() {
                return;
            }
        }
        let mut missing: Vec<String> = missing.into_iter().map(|m| if m == DIVERGE { "Diverge".to_string() } else { m }).collect();
        let ctx = self.ctx.last().cloned();
        if missing == ["Diverge"] && !matches!(ctx, Some(EffCtx::Contract(_) | EffCtx::Assert(_))) {
            self.report_may_not_finish(&ctx, what, &callee, fillers.first(), method_fix.as_deref(), span);
            return;
        }
        // A function that must finish can't add `Diverge` to its signature,
        // so a call that also needs other effects is reported twice: for
        // those, then for not finishing. (A default value has no signature.)
        let apart = missing.iter().any(|m| m == "Diverge") && matches!(&ctx, Some(EffCtx::Fn { name, must_finish: Some(_), .. }) if !name.starts_with(crate::resolve::DEFAULT_PREFIX));
        if apart {
            missing.retain(|m| m != "Diverge");
        }
        let list = missing.iter().map(|m| format!("`{}`", m)).collect::<Vec<_>>().join(" and ");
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
        match ctx.clone() {
            // A hidden default-value function (Fable F-L3): name the
            // default, not `$default:…`, and offer no signature edit (it has
            // no signature in the source).
            Some(EffCtx::Fn { name, .. }) if name.starts_with(crate::resolve::DEFAULT_PREFIX) => {
                let owner = &name[crate::resolve::DEFAULT_PREFIX.len()..];
                let msg = format!("A default value must be pure, but the default of `{}` calls {}, which needs {} (it {}).", owner, callee, list, why);
                self.error("E_UNHANDLED_EFFECT", span, msg).hint = Some("Compute the value in the function body instead, or have callers pass it explicitly.".into());
            }
            Some(EffCtx::Fn { name, .. }) if crate::resolve::is_law_fn(&name) => {
                let law = crate::resolve::law_of(&name).unwrap_or_default();
                let msg = format!("A law must be hermetic, but the law `{}` calls {}, which needs {} (it {}).", law, callee, list, why);
                self.error("E_NONHERMETIC_TEST", span, msg).hint = Some(format!("Handle {} inside the law with a `handle` block that fakes it.", list));
            }
            Some(EffCtx::Fn { name, ret_span, ret_wrap_parens, row: declared, local, .. }) => {
                let kind = if declared.is_some() { "only allows the effects it declares" } else { "is declared pure (`-> T` with no `!` means no effects)" };
                let msg = format!("`{}` {}, but it calls {}, which needs {} (it {}).", name, kind, callee, list, why);
                let repair = if local { None } else { self.row_repair(ret_span, ret_wrap_parens, declared.as_ref(), &missing) };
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
            Some(EffCtx::Assert(kw)) => {
                let (these, hint) = assertions(kw);
                let msg = format!("{} must be pure, but this `{}` calls {}, which needs {} (it {}).", these, kw, callee, list, why);
                self.error("E_IMPURE_CONTRACT", span, msg).hint = Some(hint.into());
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
            Some(EffCtx::Lambda(_)) | None => {
                let passed = match ctx {
                    Some(EffCtx::Lambda(n)) => self.closed_lambdas.get(&n).cloned(),
                    _ => None,
                };
                let (msg, hint) = match self.closed_row(&amb).or(passed) {
                    Some(why) => self.closed_row_message(&callee, &missing, &list, why),
                    None => (
                        format!("This code calls {}, which needs {}, but the surrounding function value {}.", callee, list, self.allowed_effects(&amb)),
                        "Pass this function somewhere that allows the effect, or handle it inside.".to_string(),
                    ),
                };
                self.error("E_UNHANDLED_EFFECT", span, msg).hint = Some(hint);
            }
        }
        if apart {
            self.report_may_not_finish(&ctx, what, &callee, fillers.first(), method_fix.as_deref(), span);
        }
    }

    /// Report that `what` (shown as `callee`), called in `ctx`, might not
    /// terminate where the caller must. `filler` is an argument of the call
    /// that brings this about, with what would make it finish; `method_fix`
    /// is what would make `what` finish where it is a trait's method.
    fn report_may_not_finish(&mut self, ctx: &Option<EffCtx>, what: &str, callee: &str, filler: Option<&(String, String)>, method_fix: Option<&str>, span: Span) {
        let who = match ctx {
            Some(EffCtx::Fn { name, must_finish, .. }) => match default_value_name(name) {
                Some(n) => format!("{n} must terminate"),
                None if *must_finish == Some(MustFinish::Written) => format!("`{name}` is declared `total fn`"),
                None => format!("`{name}` must terminate"),
            },
            Some(EffCtx::Let(n)) => format!("the constant `{}` must be total", n),
            _ => "this code must terminate".to_string(),
        };
        let or = match ctx {
            Some(EffCtx::Fn { must_finish: Some(MustFinish::ByTrait(_)), .. }) => self.way_out(ctx),
            _ => ", or let the caller diverge".into(),
        };
        let msg = format!("{}, but it calls {}, which might not terminate.", who, callee);
        self.error("E_DIVERGENCE", span, msg).hint = Some(match (what.strip_prefix(crate::resolve::DEFAULT_PREFIX), filler) {
            // A hidden default-value function has no declaration to mark.
            (Some(_), _) => format!("Make that default value terminate (call only `total fn`s from it){or}."),
            // `Diverge` came in through a function the call hands it,
            // whose effects are the callee's own.
            (None, Some((arg, fix))) => format!("`{what}` finishes only if {arg} does, and {arg} might not terminate: {fix}{or}."),
            (None, None) => match method_fix {
                Some(fix) => format!("D{}, so that every impl of it is checked to finish{or}.", &fix[1..]),
                None => format!("Declare `{what}` as `total fn`, so that it is checked to finish{or}."),
            },
        });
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
        let sk = self.scope_var("dir");
        let cap = Ty::Con(TyCon::Cap(eff), vec![sk.clone()]);
        let ret = self.expected_or_fresh(expected);
        let row = self.s.fresh_erow();
        let label = instanced_label(&r.effect(eff).label);
        let cb = Ty::Fn(vec![cap], Box::new(ret.clone()), Box::new(Ty::RowExt(label, vec![sk.clone()], Box::new(row.clone()))));
        if self.scoped(std::slice::from_ref(&sk), &ret, |me| {
            me.expr(args[1], Some(&cb));
        }) {
            let msg = format!("The `{}` capability can't escape the `{}` call that opened it.", eff_name, bn);
            self.error("E_SKOLEM_ESCAPE", e.span, msg).hint = Some("Return plain data from the callback.".into());
        }
        // Opening a read directory reads the file system; opening a write
        // directory writes it (reading never requires `WriteFS`).
        // A directory that cannot be opened throws its `IoError`.
        let fs_row = self.open_dir_row(bn, row);
        let fty = Ty::Fn(vec![Ty::string(), cb], Box::new(ret.clone()), Box::new(fs_row.clone()));
        self.out.insts.insert(callee.id, Inst { target: Target::Value(ValueRef::Builtin(b)), ty: fty.clone(), args: vec![] });
        self.out.expr_types.insert(callee.id, fty);
        self.use_call_effects(&fs_row, e.span, bn, Some(e.id), true, None);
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
        let sk = self.scope_var("dir");
        let cap = Ty::Con(TyCon::Cap(eff), vec![sk.clone()]);
        let ret = self.expected_or_fresh(expected);
        let row = self.s.fresh_erow();
        let label = instanced_label(&r.effect(eff).label);
        let lam_row = Ty::RowExt(label, vec![sk.clone()], Box::new(row.clone()));
        if self.scoped(std::slice::from_ref(&sk), &ret, |me| me.with_rest(expr.id, pat, &cap, &lam_row, b, rest, &ret)) {
            let msg = format!("The `{}` capability can't escape the `{}` call that opened it.", eff_name, bn);
            self.error("E_SKOLEM_ESCAPE", expr.span, msg).hint = Some("Return plain data from the rest of the block.".into());
        }
        let cb = Ty::Fn(vec![cap], Box::new(ret.clone()), Box::new(lam_row));
        let fs_row = self.open_dir_row(bn, row);
        let fty = Ty::Fn(vec![Ty::string(), cb.clone()], Box::new(ret.clone()), Box::new(fs_row.clone()));
        self.out.insts.insert(callee.id, Inst { target: Target::Value(ValueRef::Builtin(bi)), ty: fty.clone(), args: vec![] });
        self.out.expr_types.insert(callee.id, fty);
        self.use_call_effects(&fs_row, expr.span, bn, Some(expr.id), true, None);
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

    fn label_has_newer_skolem(&self, args: &[Ty], cv: u32) -> bool {
        if self.active_skolems.is_empty() {
            return false;
        }
        let mut hit = false;
        for a in args {
            self.s.zonk(a).walk(&mut |t| {
                if let Ty::Rigid(rv) = t {
                    if self.active_skolems.iter().any(|(sk, sk_n0)| *sk == *rv && cv < *sk_n0) {
                        hit = true;
                    }
                }
            });
        }
        hit
    }

    /// Check `body` with the fresh skolems `sks` of a scoped capability or
    /// index set active, and return whether one escapes it through `ret` or
    /// anything older (`skolems_escape`).
    pub(super) fn scoped(&mut self, sks: &[Ty], ret: &Ty, body: impl FnOnce(&mut Self)) -> bool {
        let n0 = self.s.var_count();
        let (was_trail, trail_mark) = self.s.trail_start();
        let base = self.active_skolems.len();
        for sk in sks {
            if let Ty::Rigid(rv) = sk {
                self.active_skolems.push((*rv, n0));
            }
        }
        body(self);
        self.active_skolems.truncate(base);
        let escapes = self.skolems_escape(sks, ret, n0, trail_mark);
        self.s.trail_end(was_trail);
        escapes
    }

    /// The rest of block `b` from statement `rest`, checked as the callback
    /// of `with p <- opener(...)`: `p` binds `bound`, under the effects `row`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_rest(&mut self, with_id: NodeId, pat: Option<&'r Pat>, bound: &Ty, row: &Ty, b: &'r Block, rest: usize, ret: &Ty) {
        let saved = std::mem::replace(&mut self.ambient, row.clone());
        let outer_collectors = std::mem::take(&mut self.collectors);
        self.enter_fn_value();
        self.callable_stack.push(super::LoopOwner::With(with_id));
        let mark = self.scope.len();
        if let Some(p) = pat {
            self.pat(p, bound);
            if !p.is_irrefutable_syntax() {
                self.irrefutable.push(PendingIrrefutable { pat: p, ty: bound.clone(), ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "`with` binding" });
            }
        }
        self.block_from(b, rest, Some(ret));
        self.scope.truncate(mark);
        self.callable_stack.pop();
        self.ctx.pop();
        self.collectors = outer_collectors;
        self.ambient = saved;
    }

    /// Whether any of the scope's skolems `sks` leaks: into its result, the
    /// ambient row, a type variable older than the scope (`n0`) bound while
    /// it was checked (an outer `var`, an outer closure's parameter), an
    /// argument an enclosing handler saw, or an outer binder. Every use of a
    /// scoped capability performs its instanced label, so a value that
    /// leaves without the skolem in its type can't use the capability.
    pub(super) fn skolems_escape(&mut self, sks: &[Ty], ret: &Ty, n0: u32, trail_mark: usize) -> bool {
        let mut escapes = self.mentions_skolems(ret, sks);
        if !escapes {
            self.s.zonk(&self.ambient).walk(&mut |x| escapes |= sks.contains(x));
        }
        if !escapes {
            let older: Vec<u32> = self.s.trail_since(trail_mark).iter().copied().filter(|u| *u < n0).collect();
            escapes = older.into_iter().any(|u| self.mentions_skolems(&Ty::Var(u), sks));
        }
        if !escapes {
            escapes = self.open_handlers.iter().any(|oh| oh.seen.iter().any(|(args, _)| args.iter().any(|a| self.mentions_skolems(a, sks))));
        }
        if !escapes {
            let outer: Vec<NodeId> = self.scope.iter().map(|(id, _)| *id).collect();
            escapes = outer.into_iter().any(|id| [self.out.binder_types.get(&id), self.out.pat_types.get(&id)].into_iter().flatten().any(|t| self.mentions_skolems(t, sks)));
        }
        escapes
    }

    /// Whether `t` mentions one of the skolems `sks` (after substitution).
    pub(super) fn mentions_skolems(&self, t: &Ty, sks: &[Ty]) -> bool {
        let mut found = false;
        self.s.zonk(t).walk(&mut |x| found |= sks.contains(x));
        found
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
        let cb = Ty::Fn(vec![bound], Box::new(ret.clone()), Box::new(row.clone()));
        if self.scoped(&sks, &ret, |me| {
            me.expr(args[want.len()], Some(&cb));
        }) {
            let msg = format!("The index set opened by `tensor::{}` can't escape its callback (through the result or an outer variable).", bn);
            self.error("E_SKOLEM_ESCAPE", e.span, msg).hint = Some("Return plain data, such as a `Float` or `tensor::to_array(x)`, from the callback.".into());
        }
        let mut ps = want;
        ps.push(cb);
        let fty = Ty::Fn(ps, Box::new(ret.clone()), Box::new(row.clone()));
        self.out.insts.insert(callee.id, Inst { target: Target::Value(ValueRef::Builtin(bi)), ty: fty.clone(), args: vec![] });
        self.out.expr_types.insert(callee.id, fty);
        self.tensor_sites.push((callee.id, e.span, self.source));
        self.use_call_effects(&row, e.span, bn, Some(e.id), true, None);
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
        if self.scoped(&sks, &ret, |me| me.with_rest(expr.id, pat, &bound, &row, b, rest, &ret)) {
            let msg = format!("The index set opened by `tensor::{}` can't escape the rest of its block (through the result or an outer variable).", bn);
            self.error("E_SKOLEM_ESCAPE", expr.span, msg).hint = Some("Return plain data, such as a `Float` or `tensor::to_array(x)`, from the rest of the block.".into());
        }
        let cb = Ty::Fn(vec![bound], Box::new(ret.clone()), Box::new(row.clone()));
        let mut ps = want;
        ps.push(cb.clone());
        let fty = Ty::Fn(ps, Box::new(ret.clone()), Box::new(row.clone()));
        self.out.insts.insert(callee.id, Inst { target: Target::Value(ValueRef::Builtin(bi)), ty: fty.clone(), args: vec![] });
        self.out.expr_types.insert(callee.id, fty);
        self.tensor_sites.push((callee.id, expr.span, self.source));
        self.use_call_effects(&row, expr.span, bn, Some(expr.id), true, None);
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
        let preds: Vec<Pred> = sc.preds.iter().map(|p| p.map(&mut |t| t.instantiate(&args))).collect();
        self.pending_preds.extend(preds.into_iter().map(|p| (p, e.span, self.source)));
        let ty = sc.ty.instantiate(&args);
        let ty = match ty {
            Ty::Fn(p, rt, _) => {
                let fresh = self.s.fresh_erow();
                Ty::Fn(p, rt, Box::new(Ty::RowExt(instanced_label(&r.effect(eff).label), cargs.to_vec(), Box::new(fresh))))
            }
            other => other,
        };
        self.out.insts.insert(e.id, Inst { target: Target::Value(ValueRef::Op(o)), ty: ty.clone(), args });
        ty
    }

    /// Is the built-in predicate `p` assumed by the current definition?
    pub(super) fn pred_given(&self, p: &Pred) -> bool {
        let z = self.s.zonk(p.subject());
        self.pred_givens.iter().any(|g| std::mem::discriminant(g) == std::mem::discriminant(p) && super::ty_eq_norm(&self.s.zonk(g.subject()), &z))
    }

    /// Whether the current `where` clauses make the row `tail` thread-safe:
    /// `ThreadSafe[e]`, or `Pure[e]` (a pure row holds no effect but
    /// `Diverge`, which is thread-safe).
    fn thread_safe_given(&self, tail: &Ty) -> bool {
        self.pred_given(&Pred::ThreadSafe(tail.clone())) || self.pred_given(&Pred::Pure(tail.clone()))
    }

    /// The types the current `where` clauses give a predicate of `kind` for.
    fn given_subjects(&self, kind: &Pred) -> Vec<Ty> {
        self.pred_givens.iter().filter(|g| std::mem::discriminant(*g) == std::mem::discriminant(kind)).map(|g| self.s.zonk(g.subject())).collect()
    }

    /// The `multi` operation of the effect behind `label`, if any.
    pub(super) fn multi_op(&self, label: &str) -> Option<(String, String)> {
        let e = self.r.effect_of_label(label)?;
        let ei = self.r.effect(e);
        ei.ops.iter().find(|o| self.r.op(**o).kind == OpMod::Multi).map(|o| (ei.name.clone(), self.r.op(*o).name.clone()))
    }

    fn thread_safe_label(&self, label: &str) -> bool {
        label == DIVERGE || self.r.effect_of_label(label).is_some_and(|e| self.r.effect(e).thread_safe)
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
                    Ty::Var(_) if self.pred_given(&Pred::OneShot(tail.clone())) => {}
                    Ty::Var(_) => self.flexible_row_obligation(p, &tail, span, source, None),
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
                    if !self.thread_safe_given(&tail) {
                        self.flexible_row_obligation(p, &tail, span, source, None);
                    }
                } else if let Ty::Rigid(_) = tail {
                    if !self.thread_safe_given(&tail) {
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
                } else if has_var(&z) {
                    self.deferred_preds.push((Pred::Send(z), span, source, self.def));
                }
            }
            Pred::Data(t) => {
                let z = self.s.zonk(t);
                if let Some((msg, hint)) = self.not_data(&z) {
                    self.error("E_NOT_DATA", span, msg).hint = hint;
                } else if has_var(&z) {
                    self.deferred_preds.push((Pred::Data(z), span, source, self.def));
                }
            }
            Pred::Pure(t) => {
                let (labels, tail) = self.s.zonk(t).row_parts();
                if labels.iter().any(|(l, _)| l == FOREIGN_UNSYNC) {
                    // Settled late, in a recursive group.
                    let wrapper = self.unsync_wrapper(t);
                    self.report_unsync("This function", wrapper, UnsyncFit::Value(None), span);
                } else if let Some((l, _)) = labels.iter().find(|(l, _)| l != DIVERGE) {
                    let msg = format!("This needs a pure function (no effect, though it may not terminate), but it performs `{}`.", label_name(l));
                    self.error("E_NOT_PURE", span, msg).hint = Some(format!("Handle `{}` before this call, or do it outside the function.", label_name(l)));
                } else if let Ty::Rigid(_) = tail {
                    if !self.pred_given(&Pred::Pure(tail.clone())) {
                        let shown = self.show_row(&tail);
                        self.error("E_NOT_PURE", span, format!("This needs a pure function, but `{}` may contain effects.", shown)).hint =
                            Some(format!("Add `where Pure[{}]` to the signature.", shown));
                    }
                } else if let Ty::Var(_) = tail {
                    // Generalized with its definition, or closed at the end.
                    self.s.restrict_pure(&tail);
                    self.deferred_preds.push((Pred::Pure(tail), span, source, self.def));
                }
            }
            Pred::Carries(pr, r) => {
                if !self.carry(pr, r, span) {
                    self.deferred_preds.push((p.map(&mut |t| self.s.zonk(t)), span, source, self.def));
                }
            }
            Pred::AssocEq(tr, subj, n, out) => {
                if !self.solve_assoc(*tr, subj, n, out, span) {
                    self.assoc_deferred.push((p.clone(), span, source, self.def));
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
    /// `region` describes the one-shot region the obligation comes from.
    fn flexible_row_obligation(&mut self, p: &Pred, tail: &Ty, span: Span, source: SourceId, region: Option<&str>) {
        let Ty::Var(v) = tail else { return };
        if self.tail_is_closed(tail) {
            return;
        }
        let (_, amb_tail) = self.s.zonk(&self.ambient).row_parts();
        if (amb_tail == *tail || self.is_scc_row_tail(tail)) && !self.closing_rows {
            self.deferred_rows.push((p.clone(), span, source, self.pred_givens.clone()));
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
            self.close_row(v, super::ClosedRow { span, source, def: self.def, thread_safe: matches!(p, Pred::ThreadSafe(_)), region: region.map(str::to_string) });
        }
    }

    /// Close the flexible row `v` to no further labels, for `why`.
    fn close_row(&mut self, v: u32, why: super::ClosedRow) {
        self.s.bind_var(v, Ty::RowEmpty);
        self.closed_rows.insert(v, why);
    }

    /// Close the latent row `v` of a function value called at `span` inside
    /// the innermost one-shot region (`collect_from`).
    fn close_row_in_region(&mut self, v: u32, span: Span) {
        let region = self.collectors.last().map(|c| c.what.clone());
        self.close_row(v, super::ClosedRow { span, source: self.source, def: self.def, thread_safe: false, region });
    }

    /// The parameters of `t` (a definition's type, before it is
    /// generalized) whose latent row an obligation closed, by index.
    pub(super) fn closed_param_rows(&self, t: &Ty) -> Vec<(usize, super::ClosedRow)> {
        let Ty::Fn(params, _, _) = self.s.shallow(t) else { return Vec::new() };
        params
            .iter()
            .enumerate()
            .filter_map(|(i, p)| match self.s.shallow(p) {
                Ty::Fn(_, _, row) => Some((i, self.closed_row(&row)?)),
                _ => None,
            })
            .collect()
    }

    /// The message and hint for a function value's call that needs the
    /// effects `missing` (shown as `list`) where its row was closed by the
    /// obligation `why`: name the call that closed it and its region,
    /// and for a `multi` effect, that it may resume more than once there.
    fn closed_row_message(&self, callee: &str, missing: &[String], list: &str, why: super::ClosedRow) -> (String, String) {
        let text = if why.source == self.source { self.slice(why.span) } else { String::new() };
        let quoted = text.lines().next().map(str::trim).filter(|t| !t.is_empty() && t.chars().count() <= 40);
        // The definition that closed the row, when it is not this one: a
        // function value passed to it is refused here, at the call.
        let owner = why.def.filter(|d| Some(*d) != self.def).map(|d| format!("`{}`", self.r.def(d).name));
        let place = |subject: &str| match (&why.region, why.thread_safe) {
            (Some(r), _) => {
                let call = quoted.map(|t| format!(" (`{t}`)")).unwrap_or_default();
                let region = format!("{}{}", r[..1].to_lowercase(), &r[1..]);
                match &owner {
                    Some(o) => format!("{o} calls {subject}{call} in {region}, which must be one-shot"),
                    None => format!("{subject} is called{call} in {region}, which must be one-shot"),
                }
            }
            (None, thread_safe) => {
                let whom = quoted.map_or("code that".to_string(), |t| format!("`{t}`, which"));
                let need = if thread_safe { "may run it on another thread" } else { "needs its effects one-shot (`OneShot`)" };
                match &owner {
                    Some(o) => format!("{o} passes {subject} to {whom} {need}"),
                    None => format!("{subject} is passed to {whom} {need}"),
                }
            }
        };
        let param = match &owner {
            Some(o) => format!("the type of {o}'s parameter that receives this function value"),
            None => "the type of the parameter that receives this function value".to_string(),
        };
        if let Some((eff, op)) = (!why.thread_safe).then(|| missing.iter().find_map(|m| self.multi_op(m))).flatten() {
            let msg = format!(
                "This code calls {}, which performs `{}`, whose `multi` operation `{}` may resume more than once, but {}.",
                callee,
                eff,
                op,
                place("this function value")
            );
            let hint = format!("Handle `{}` inside this function value, or call the function value outside that region.", eff);
            return (msg, hint);
        }
        let msg = format!(
            "This code calls {}, which needs {}, but this function value can't perform them: {}, so its effects were fixed there to the ones it had then.",
            callee,
            list,
            place("it")
        );
        let effects = missing.join(", ");
        let hint = if why.thread_safe {
            format!("If these effects are thread-safe, write them in {param} (`! {{{effects}}}`); otherwise perform them outside it.")
        } else {
            format!("Write the effects in {param} (`! {{{effects}}}`), so they are known where it is called.")
        };
        (msg, hint)
    }

    /// Why the row `amb` is closed, if an obligation closed it: the first
    /// closed variable on its chain of bindings.
    pub(super) fn closed_row(&self, amb: &Ty) -> Option<super::ClosedRow> {
        let mut cur = amb.clone();
        loop {
            match cur {
                Ty::Var(v) => match self.closed_rows.get(&v) {
                    Some(why) => return Some(why.clone()),
                    None => cur = self.s.binding(v)?.clone(),
                },
                Ty::RowExt(_, _, rest) => cur = *rest,
                _ => return None,
            }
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
        let saved_givens = std::mem::take(&mut self.pred_givens);
        for (p, span, src, givens) in ps {
            self.pred_givens = givens;
            self.check_pred(&p, span, src);
        }
        self.pred_givens = saved_givens;
        self.closing_rows = was;
    }

    /// What a closure argument shows of its captures: a lambda or local
    /// `fn` written there, or bound to a local by a chain of plain `let`s,
    /// with every outer local its body names and every outer continuation
    /// it resumes (in scope here, so not bound inside it); or the local the
    /// chain ends at. Any other expression shows nothing.
    pub(super) fn closure_captures(&self, e: &'r Expr) -> Captures {
        match &e.kind {
            ExprKind::Lambda(_, body) => Captures::Closure(self.block_captures(body, 0, None)),
            ExprKind::Var(_) => match self.r.res.get(&e.id) {
                Some(Res::Local(LocalId(b))) => self.local_captures(*b),
                _ => Captures::Closure(Vec::new()),
            },
            _ => Captures::Closure(Vec::new()),
        }
    }

    /// [`Self::closure_captures`] of the local `b`.
    fn local_captures(&self, b: NodeId) -> Captures {
        if let Some(v) = self.let_values.get(&b) {
            return self.closure_captures(v);
        }
        match self.local_fn_bodies.get(&b) {
            Some(f) => {
                let mut out = self.block_captures(&f.body, 0, Some(b));
                for c in &f.contracts {
                    crate::totality::visit_expr(&c.expr, &mut |y| self.note_capture(y, Some(b), &mut out));
                }
                Captures::Closure(out)
            }
            None => Captures::Local(b),
        }
    }

    /// The outer locals and continuations that `b` (from statement `start`
    /// on) names, less `own` (a local `fn`'s own name).
    pub(super) fn block_captures(&self, b: &'r Block, start: usize, own: Option<NodeId>) -> Vec<NodeId> {
        let mut out = Vec::new();
        crate::totality::visit_block_from(b, start, &mut |y| self.note_capture(y, own, &mut out));
        out
    }

    /// Whether local `b` holds the continuation of a non-`multi` operation:
    /// a clause's `resume`, or a local bound to one. A continuation reached
    /// any other way counts as one-shot.
    pub(super) fn one_shot_cont(&self, b: NodeId) -> bool {
        if let Some(op) = self.r.clause_op.get(&b) {
            return self.r.op(*op).kind != OpMod::Multi;
        }
        if !self.out.binder_types.get(&b).is_some_and(|t| matches!(self.s.zonk(t), Ty::Con(TyCon::Cont, _))) {
            return false;
        }
        match self.let_values.get(&b).map(|v| self.closure_captures(v)) {
            Some(Captures::Local(b2)) if b2 != b => self.one_shot_cont(b2),
            _ => true,
        }
    }

    fn note_capture(&self, y: &Expr, own: Option<NodeId>, out: &mut Vec<NodeId>) {
        let b = match (&y.kind, self.r.res.get(&y.id)) {
            (ExprKind::Var(_), Some(Res::Local(LocalId(b)))) => *b,
            _ => match self.r.resume_of.get(&y.id) {
                Some(b) => *b,
                None => return,
            },
        };
        let outer = self.active_conts.contains(&b) || self.scope.iter().any(|(id, _)| *id == b);
        if outer && Some(b) != own && !out.contains(&b) {
            out.push(b);
        }
    }

    /// Visit the payload of `t` (see `payload`) until `visit` returns true,
    /// not looking inside device tensors, foreign handles or subterms in
    /// `given`, which a `where` clause vouches for.
    fn walk_payload(&self, t: &Ty, given: &[Ty], mut visit: impl FnMut(&Node<()>) -> bool) {
        super::payload::walk(self.out.decls(self.r), self.s.zonk(t), (), |n| {
            if given.iter().any(|g| super::ty_eq_norm(g, &n.ty)) {
                Step::Over
            } else if visit(n) {
                Step::Stop
            } else if self.is_device_tensor(&n.ty) || self.is_foreign_handle(&n.ty) {
                Step::Over
            } else {
                Step::Into
            }
        });
    }

    /// Why a type is not `Send` (sealed auto-trait), if it isn't, and the
    /// repair to suggest (v1.0-final, Fable H1: a type parameter without
    /// the bound gets `where Send[a]`).
    fn not_send(&self, t: &Ty) -> Option<(String, String)> {
        let mut why = None;
        let given = self.given_subjects(&Pred::Send(Ty::Error));
        // A type parameter needs `Send`. An effect-row parameter stands for
        // effects a function may perform, so it needs `ThreadSafe` (or
        // `Pure`, [`Self::thread_safe_given`]), wherever it is reached: as
        // the tail of a function's row, as an effect-row argument of a data
        // type walked by its declaration, or on its own.
        let unbounded = |v: u32| {
            let name = self.s.rigid_name(v);
            if self.s.rigid_kind(v) != Kind::EffectRow {
                Some((format!("`{}` is a type parameter without a `Send` bound", name), format!("Add `where Send[{}]` to the enclosing function's signature.", name)))
            } else if self.thread_safe_given(&Ty::Rigid(v)) {
                None
            } else {
                Some((
                    format!("`{}` is an effect row without a `ThreadSafe` bound, so a function in it may perform effects that are not thread-safe", name),
                    format!("Add `where ThreadSafe[{}]` to the enclosing function's signature.", name),
                ))
            }
        };
        // The value itself is a closure only at the root; a function found
        // further in may be in a parameter's type, not held.
        let mut root = true;
        self.walk_payload(t, &given, |n| {
            let x = &n.ty;
            let at_root = std::mem::replace(&mut root, false);
            let handle_first = "Handle the effect before crossing the thread boundary.";
            if let Some(row) = n.effects() {
                let (labels, tail) = self.s.zonk(row).row_parts();
                if let Ty::Rigid(v) = tail {
                    why = unbounded(v);
                    if why.is_some() {
                        return true;
                    }
                }
                for (l, _) in labels {
                    if l == FOREIGN_UNSYNC {
                        let what = if n.effect_row {
                            "it may hold a closure that calls"
                        } else if at_root {
                            "it is a closure that calls"
                        } else {
                            "its type includes a function that calls"
                        };
                        let reason = format!("{what} foreign code that trust.ker does not certify `thread_safe = true` (pure is not thread-safe)");
                        why = Some((reason, self.unsync_hint(self.unsync_wrapper(row))));
                        return true;
                    }
                    if !self.thread_safe_label(&l) {
                        let what = if n.effect_row {
                            "it may hold a closure performing"
                        } else if at_root {
                            "it is a closure performing"
                        } else {
                            "its type includes a function performing"
                        };
                        why = Some((format!("{what} `{}`, which is not thread-safe", label_name(&l)), handle_first.to_string()));
                        return true;
                    }
                }
                if n.effect_row {
                    return false;
                }
            }
            match x {
                Ty::Con(TyCon::Cont, _) => why = Some(("it contains a continuation (`resume`)".to_string(), "Resume inside the handler clause instead of capturing the continuation.".to_string())),
                Ty::Con(TyCon::Cap(e), _) if !self.r.effect(*e).thread_safe => why = Some((format!("it contains the thread-affine capability `{}`", self.r.effect(*e).name), handle_first.to_string())),
                // v1.1: a device tensor belongs to its session's thread.
                _ if self.is_device_tensor(x) => why = Some(("it contains a `DeviceTensor`, which belongs to the device session (and thread) that made it".to_string(), "Copy it to the host with `device::to_host` and send the host tensor.".to_string())),
                // v1.2: a foreign handle lives in its context's handle table.
                _ if self.is_foreign_handle(x) => why = Some((format!("it contains the foreign handle `{}`, which belongs to the context (and thread) that opened it", self.show(x)), "Keep foreign handles on the thread that created them.".to_string())),
                Ty::Rigid(v) => why = unbounded(*v),
                _ => {}
            }
            why.is_some()
        });
        why
    }

    /// Why a type is not `Data` (plain data: no functions, continuations,
    /// capabilities, device tensors, foreign handles, or unbounded type
    /// parameters).
    fn not_data(&self, t: &Ty) -> Option<(String, Option<String>)> {
        let raw = self.s.zonk(t);
        let mut bad = false;
        let mut device = false;
        let mut foreign = false;
        let mut rigid: Option<String> = None;
        let given = self.given_subjects(&Pred::Data(Ty::Error));
        self.walk_payload(&raw, &given, |n| {
            if n.effect_row {
                return false;
            }
            let x = &n.ty;
            bad |= matches!(x, Ty::Fn(..) | Ty::Con(TyCon::Cont | TyCon::Cap(_), _));
            device |= self.is_device_tensor(x);
            foreign |= self.is_foreign_handle(x);
            if rigid.is_none() {
                if let Ty::Rigid(v) = x {
                    rigid = Some(self.s.rigid_name(*v).to_string());
                }
            }
            false
        });
        if foreign && !bad {
            Some((format!("This needs plain data, but `{}` contains a foreign handle (a C resource owned by this context).", self.show(&raw)), None))
        } else if device && !bad {
            Some((format!("This needs plain data, but `{}` contains a device tensor (copy it back with `device::to_host` first).", self.show(&raw)), None))
        } else if bad {
            Some((format!("This needs plain data, but `{}` contains functions, continuations or capabilities.", self.show(&raw)), None))
        } else if let Some(name) = rigid {
            Some((
                format!("This needs plain data (`Data`), but `{}` is a type parameter without a `Data` bound.", name),
                Some(format!("Add `where Data[{}]` to the enclosing function's signature.", name)),
            ))
        } else {
            None
        }
    }

    /// Whether built-in predicate `p` holds under the current `pred_givens`
    /// (without emitting diagnostics or mutating state).
    pub(super) fn pred_holds(&mut self, p: &Pred) -> bool {
        match p {
            Pred::Send(t) => {
                let z = self.s.zonk(t);
                !has_var(&z) && self.not_send(&z).is_none()
            }
            Pred::Data(t) => {
                let z = self.s.zonk(t);
                !has_var(&z) && self.not_data(&z).is_none()
            }
            Pred::OneShot(t) => {
                let (labels, tail) = self.s.zonk(t).row_parts();
                labels.iter().all(|(l, _)| self.multi_op(l).is_none())
                    && match tail {
                        Ty::Rigid(_) => self.pred_given(&Pred::OneShot(tail)),
                        _ => self.tail_is_closed(&tail),
                    }
            }
            Pred::ThreadSafe(t) => {
                let (labels, tail) = self.s.zonk(t).row_parts();
                labels.iter().all(|(l, _)| self.thread_safe_label(l))
                    && match tail {
                        Ty::Rigid(_) => self.thread_safe_given(&tail),
                        _ => self.tail_is_closed(&tail),
                    }
            }
            Pred::Pure(t) => {
                let (labels, tail) = self.s.zonk(t).row_parts();
                labels.iter().all(|(l, _)| l == DIVERGE)
                    && match tail {
                        Ty::Var(v) => self.s.is_pure(v),
                        Ty::Rigid(_) => self.pred_given(&Pred::Pure(tail)),
                        _ => true,
                    }
            }
            // Holds once `r` has `Diverge`, or `p` is closed without it.
            Pred::Carries(pr, r) => self.s.zonk(r).row_parts().0.iter().any(|(l, _)| l == DIVERGE) || matches!(self.s.zonk(pr).row_parts(), (l, Ty::RowEmpty) if l.is_empty()),
            Pred::AssocEq(tr, subj, name, out) => self.assoc_eq_holds(*tr, subj, name, out),
            Pred::Trait(..) => true,
        }
    }

    /// Re-check deferred predicates after unification variables may have
    /// resolved; keep only those still mentioning a free variable.
    pub(super) fn retry_deferred_preds(&mut self) {
        let preds = std::mem::take(&mut self.deferred_preds);
        let saved_givens = std::mem::take(&mut self.pred_givens);
        let saved_source = self.source;
        for (p, span, src, def) in preds {
            self.source = src;
            // Facts about a type parameter come only from annotated (`pre_schemes`)
            // signatures that declare rigid type parameters, never from unannotated
            // (`mono`) signatures whose flexible vars may have unified with an
            // unbounded peer's rigid parameter.
            self.pred_givens = def
                .filter(|d| self.pre_schemes.contains_key(d))
                .and_then(|d| self.sigs.get(&d))
                .map(|s| s.preds.clone())
                .unwrap_or_default();
            match &p {
                Pred::Send(t) => {
                    let z = self.s.zonk(t);
                    if let Some((why, hint)) = self.not_send(&z) {
                        let msg = format!("This value must be `Send` (safe to move to another thread), but {}.", why);
                        self.error("E_NOT_SEND", span, msg).hint = Some(hint);
                    } else if has_var(&z) {
                        self.deferred_preds.push((Pred::Send(z), span, src, def));
                    }
                }
                Pred::Data(t) => {
                    let z = self.s.zonk(t);
                    if let Some((msg, hint)) = self.not_data(&z) {
                        self.error("E_NOT_DATA", span, msg).hint = hint;
                    } else if has_var(&z) {
                        self.deferred_preds.push((Pred::Data(z), span, src, def));
                    }
                }
                Pred::Pure(t) => match self.s.zonk(t).row_parts() {
                    (labels, Ty::Var(v)) if labels.iter().all(|(l, _)| l == DIVERGE) => self.deferred_preds.push((Pred::Pure(Ty::Var(v)), span, src, def)),
                    _ => self.check_pred(&p, span, src),
                },
                Pred::Carries(pr, r) => {
                    if !self.carry(pr, r, span) {
                        self.deferred_preds.push((p.map(&mut |t| self.s.zonk(t)), span, src, def));
                    }
                }
                Pred::OneShot(t) | Pred::ThreadSafe(t) => {
                    let (labels, tail) = self.s.zonk(t).row_parts();
                    let allowed = |l: &str| if matches!(p, Pred::OneShot(_)) { self.multi_op(l).is_none() } else { self.thread_safe_label(l) };
                    if !matches!(tail, Ty::Var(_)) || self.tail_is_closed(&tail) {
                        self.check_pred(&p, span, src);
                    } else if labels.iter().all(|(l, _)| allowed(l)) {
                        let zp = p.map(&mut |t| self.s.zonk(t));
                        self.deferred_preds.push((zp, span, src, def));
                    } else {
                        // Report the labels; the open tail can add nothing.
                        let closed = Ty::row(labels, Ty::RowEmpty);
                        self.check_pred(&p.map(&mut |_| closed.clone()), span, src);
                    }
                }
                _ => {}
            }
        }
        self.source = saved_source;
        self.pred_givens = saved_givens;
    }

    /// Which parameters of a call cross to another thread: those whose type
    /// a `Send` predicate of the callee's signature names (`spawn(x: a)
    /// where Send[a]`, `par_map`'s `Send[(a) -> b]` for `f`). Taken before
    /// the arguments are checked, which can unify unrelated parameters.
    pub(super) fn send_params(&self, callee_preds: &[(Pred, Span, SourceId)], params: &[Ty]) -> Vec<bool> {
        let subjects: Vec<Ty> = callee_preds
            .iter()
            .filter_map(|(p, _, _)| match p {
                Pred::Send(t) => Some(self.s.zonk(t)),
                _ => None,
            })
            .collect();
        params.iter().map(|p| subjects.iter().any(|t| super::ty_eq_norm(&self.s.zonk(p), t))).collect()
    }

    /// The early `Send` check on a closure that crosses to another thread:
    /// it may not capture a value that isn't `Send` (a continuation, a
    /// thread-affine capability, a device tensor, a foreign handle).
    /// `captured` is what [`Infer::closure_captures`] shows of it, and of
    /// each local closure it captures, at any depth: a captured function
    /// shows nothing of what it holds in its type. What that can't see (a
    /// closure held in a data structure, returned by a call, taken apart by
    /// a pattern, built inside a block, or reached through a parameter, a
    /// `var`, a cell or a callee's body) is refused at run time where it
    /// crosses a thread. A task crosses no thread, so a closure spawned as
    /// a task is not refused there; a continuation it resumes stays
    /// one-shot.
    pub(super) fn check_send_captures(&mut self, captured: Captures, span: Span) {
        let Captures::Closure(mut todo) = captured else { return };
        let mut seen: Vec<NodeId> = Vec::new();
        while let Some(b) = todo.pop() {
            if seen.contains(&b) {
                continue;
            }
            seen.push(b);
            if let Captures::Closure(more) = self.local_captures(b) {
                todo.extend(more);
            }
            let bt = self.out.binder_types.get(&b).map(|t| self.s.zonk(t)).unwrap_or(Ty::Error);
            if self.active_conts.contains(&b) || matches!(bt, Ty::Con(TyCon::Cont, _)) {
                self.error("E_NOT_SEND", span, "This closure must be `Send` (safe to move to another thread), but it captures a continuation (`resume`), which can't leave its handler.").hint =
                    Some("Resume inside the handler clause instead of capturing the continuation.".into());
                return;
            }
            if let Some((why, hint)) = self.not_send(&bt) {
                let name = self.scope.iter().rev().find(|(id, _)| *id == b).map(|(_, n)| n.clone()).unwrap_or_default();
                let msg = format!("This closure must be `Send` (safe to move to another thread), but it captures `{}`, and {}.", name, why);
                self.error("E_NOT_SEND", span, msg).hint = Some(hint);
                return;
            }
        }
    }

    /// Check the predicates still pending for the current definition without
    /// yet closing deferred SCC-wide row tails.
    pub(super) fn check_pending_preds_only(&mut self) {
        self.check_pending_preds_from(0);
    }

    /// Check the predicates pending from `from` on: one not decided yet
    /// waits where its definition's scheme can take it (`assoc_deferred`,
    /// `deferred_preds`).
    fn check_pending_preds_from(&mut self, from: usize) {
        let ps: Vec<_> = self.pending_preds.drain(from.min(self.pending_preds.len())..).collect();
        for (p, span, src) in ps {
            self.check_pred(&p, span, src);
        }
    }

    /// Check the predicates still pending at the end of a definition.
    pub(super) fn check_pending_preds(&mut self) {
        self.check_pending_since((0, 0, 0));
    }

    /// Where a definition's pending predicates, `OneShot` tails and
    /// deferred rows begin.
    pub(super) fn pending_marks(&self) -> (usize, usize, usize) {
        (self.pending_preds.len(), self.oneshot_tails.len(), self.deferred_rows.len())
    }

    /// Check what a definition left pending since `pending_marks`, before
    /// its scheme is built: its predicates, then its `OneShot` tails and
    /// deferred rows. A local `fn` checks its own body's, as a top-level
    /// one checks all.
    pub(super) fn check_pending_since(&mut self, (preds, tails, rows): (usize, usize, usize)) {
        self.check_pending_preds_from(preds);
        self.close_oneshot_tails(tails);
        self.close_deferred_rows(rows);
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
        let saved_givens = std::mem::replace(&mut self.pred_givens, ob.givens.clone());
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
            _ if self.tail_is_closed(&tail) => {}
            Ty::Var(_) if defer => {
                let handled = inner.iter().flatten().map(|h| (*h).clone()).collect();
                self.oneshot_tails.push(OneShotTail { tail, handled, ..ob });
            }
            Ty::Var(_) if !self.pred_given(&Pred::OneShot(tail.clone())) => {
                self.flexible_row_obligation(&Pred::OneShot(tail.clone()), &tail, ob.span, ob.source, Some(&ob.what));
            }
            _ => {}
        }
        self.pred_givens = saved_givens;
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

/// What messages call conditions written with the keyword `kw`
/// ([`EffCtx::Assert`]), and the way out when one has an effect.
fn assertions(kw: &str) -> (&'static str, &'static str) {
    match kw {
        "assert" => ("Assertions", "Compute the value first (`let ok = ...;`) and then `assert ok`."),
        _ => ("Invariants", "Invariants are checked (or erased) without running effects. Compute the value with a pure function instead."),
    }
}

/// Whether `t` has an unresolved type variable outside phantom tensor
/// shapes (which may be runtime index-set skolems).
fn has_var(t: &Ty) -> bool {
    match t {
        Ty::Var(_) => true,
        Ty::Con(TyCon::Tensor, a) => a.first().is_some_and(has_var),
        Ty::Con(_, a) | Ty::Tuple(a) => a.iter().any(has_var),
        Ty::Fn(p, r, row) => p.iter().any(has_var) || has_var(r) || has_var(row),
        Ty::Record(row) => has_var(row),
        Ty::RowExt(_, a, rest) => a.iter().any(has_var) || has_var(rest),
        _ => false,
    }
}

/// What a closure argument shows of its captures ([`Infer::closure_captures`]).
pub(super) enum Captures {
    /// A lambda or local `fn`: the outer locals and continuations it names
    /// (none for an expression that shows no closure).
    Closure(Vec<NodeId>),
    /// A local that is not bound to a closure here: a parameter, a
    /// continuation, a pattern binder.
    Local(NodeId),
}

/// Where an `E_FOREIGN_NOT_THREAD_SAFE` function type is fixed
/// ([`Infer::unsync_message`]).
pub(super) enum UnsyncFit<'a> {
    /// The body of a function value whose type is fixed.
    Body,
    /// A function value used at a fixed type (shown, when known).
    Value(Option<&'a str>),
}
