//! v0.8 declaration checks for tensor code: `@exact`, `@kernel` and the
//! sealed `Ix` trait.
//!
//! * `@exact`: no fast (reassociating) contraction may run inside the
//!   function or any function it runs: `@` / `tensor::matmul`, `bmm`,
//!   `dot`, `conv2d`, `reduce_sum` and `reduce_sum(for ...)` are
//!   `E_EXACT_FAST_OP` (use `sum(for ...)`, which adds left to right). Nor
//!   may foreign or device code. It may not call a function value that may
//!   have come from outside it, and its row may not leave a caller an effect
//!   that resumes into it.
//! * `@kernel`: a pure `total fn` (`E_KERNEL_NOT_PURE` otherwise) whose
//!   body, and every user function it calls, avoids the strict sum
//!   (`tensor::sum_strict`, `sum(for ...)`): it has no StableHLO reduction
//!   with a fixed order (`E_KERNEL_STRICT_SUM`; use `reduce_sum`).
//! * `Ix` is sealed: the compiler provides every instance (`Fin[n]`,
//!   runtime index sets, `derive(Ix)` enums, flat products), so a written
//!   `impl Ix[...]` is `E_SEALED_TRAIT`.
//!
//! An impl method keeps the `@exact` or `@kernel` its trait method declares
//! ([`Resolved::promise`]).

use std::collections::{HashMap, HashSet};

use crate::ast::{AttrKind, Expr, ExprKind, ItemKind, NodeId, OpMod};
use crate::core_ir::{BuiltinOp, FnId, Inlet, IrType, LocalId as IrLocal, Program};
use crate::diag::Diagnostic;
use crate::infer::{DotCall, Typed};
use crate::resolve::{named_calls, CallableId, Code, DefId, DefKind, LocalId, Promise, Res, Resolved, TypeId, ValueRef};
use crate::span::{SourceId, Span};
use crate::types::{label_base, label_name, Ty, TyCon, DIVERGE, FOREIGN_UNSYNC};

/// The fast contractions `@exact` rejects, by builtin name (`@` is
/// `tensor::matmul` after desugaring).
fn fast_op(name: &str) -> Option<&'static str> {
    Some(match name {
        "matmul" => "`@` (tensor::matmul)",
        "bmm" => "`tensor::bmm`",
        "dot" => "`tensor::dot`",
        "conv2d" => "`tensor::conv2d`",
        "reduce_sum" => "`tensor::reduce_sum`",
        n if n.starts_with("__reduce_sum_for") => "`reduce_sum(for ...)`",
        _ => return None,
    })
}

/// The strict (ordered) sums `@kernel` rejects.
fn strict_sum(name: &str) -> Option<&'static str> {
    Some(match name {
        "sum_strict" => "`tensor::sum_strict`",
        "mean_opt" => "`tensor::mean_opt`",
        n if n.starts_with("__sum_for") => "`sum(for ...)`",
        _ => return None,
    })
}

/// The tensor builtin `e` names or dot-calls.
fn tensor_builtin(r: &Resolved, t: &Typed, e: &Expr) -> Option<&'static str> {
    let b = match (t.dot_calls.get(&e.id), &e.kind, r.res.get(&e.id)) {
        (Some(DotCall::Fn(ValueRef::Builtin(b))), _, _) | (_, ExprKind::Var(_), Some(Res::Value(ValueRef::Builtin(b)))) => *b,
        _ => return None,
    };
    let bi = &r.builtins[b.index()];
    (bi.module == Some("tensor")).then_some(bi.name)
}

/// How a diagnostic names a callable.
fn describe(r: &Resolved, c: CallableId) -> String {
    match c {
        CallableId::Def(_) => format!("`{}`", r.callable_name(c)),
        CallableId::Default(..) | CallableId::Inherited(..) => format!("the default method `{}`", r.callable_name(c)),
        CallableId::Local(_) => format!("the local function `{}`", r.callable_name(c)),
    }
}

/// How a diagnostic about `c`'s promise of `kind` begins: "`f` is marked
/// `@exact`", "... by its trait `T`" for an impl method its trait binds.
pub(crate) fn marked(r: &Resolved, c: CallableId, kind: AttrKind, p: Promise) -> String {
    let attr = if kind == AttrKind::Exact { "@exact" } else { "@kernel" };
    let by = p.by_trait.map(|tr| format!(" by its trait `{}`", r.trait_(tr).name)).unwrap_or_default();
    format!("`{}` is marked `{attr}`{by}", r.callable_name(c))
}

/// The item whose code `c` is part of.
fn owner(r: &Resolved, c: CallableId) -> Option<DefId> {
    match c {
        CallableId::Def(d) => Some(d),
        CallableId::Local(b) => r.local_fns.get(&b).copied(),
        CallableId::Default(..) | CallableId::Inherited(..) => r.trait_(r.callable_trait_method(c)?.0).def,
    }
}

/// The binders of `c`'s parameters.
fn param_binders(r: &Resolved, c: CallableId) -> Vec<NodeId> {
    let decl = match c {
        CallableId::Def(d) => r.fn_decl(d),
        CallableId::Local(b) => r.local_fn(b),
        CallableId::Default(..) | CallableId::Inherited(..) => return r.callable_trait_method(c).and_then(|m| r.default_params.get(&m)).cloned().unwrap_or_default(),
    };
    decl.map(|f| f.params.iter().map(|p| p.id).collect()).unwrap_or_default()
}

/// The offending builtins in `c`'s own code, each at its span.
fn own_builtins(r: &Resolved, t: &Typed, c: CallableId, bad: fn(&str) -> Option<&'static str>) -> Vec<(&'static str, Span)> {
    let mut out = Vec::new();
    for code in r.callable_code(c) {
        code.visit_own(&mut |e| out.extend(tensor_builtin(r, t, e).and_then(bad).map(|what| (what, e.span))));
    }
    out
}

/// The errors of an `@exact` or `@kernel` root, each opening with its
/// [`marked`] subject, in the root's source.
struct Refusal {
    kind: AttrKind,
    root: CallableId,
    subject: String,
    source: SourceId,
    /// Where an error with no more precise place goes ([`Promise::span`]).
    at: Span,
    bad: fn(&str) -> Option<&'static str>,
}

impl Refusal {
    fn new(r: &Resolved, root: CallableId, kind: AttrKind, p: Promise) -> Refusal {
        let bad = if kind == AttrKind::Exact { fast_op } else { strict_sum };
        Refusal { kind, root, subject: marked(r, root, kind, p), source: r.callable_source(root), at: p.span, bad }
    }

    /// The offending builtin in the code of callable `x` the root runs, at
    /// `at`, the span of the root's call that leads to `x`; in a local `fn`
    /// of the root's own item, at the builtin itself.
    fn callee(&self, r: &Resolved, t: &Typed, x: CallableId, at: Span, out: &mut Vec<Diagnostic>) {
        if let Some((what, sp)) = own_builtins(r, t, x, self.bad).into_iter().next() {
            let own = matches!(x, CallableId::Local(b) if r.local_fns.get(&b).copied() == owner(r, self.root));
            out.push(self.builtin(r, what, if own { sp } else { at }, Some(x)));
        }
    }

    fn builtin(&self, r: &Resolved, what: &str, sp: Span, via: Option<CallableId>) -> Diagnostic {
        let (subject, through) = (&self.subject, via.map(|v| format!(" (through {})", describe(r, v))).unwrap_or_default());
        if self.kind == AttrKind::Exact {
            Diagnostic::error("E_EXACT_FAST_OP", self.source, sp, format!("{subject}, but it runs {what}{through}: a fast contraction may reassociate its additions, so its result is not bit-reproducible."))
                .with_hint("Write the reduction as `sum(for l => ...)` (strict left-to-right from -0.0), or remove `@exact`.")
        } else {
            Diagnostic::error("E_KERNEL_STRICT_SUM", self.source, sp, format!("{subject}, but it runs {what}{through}: StableHLO has no reduction with a fixed left-to-right order, so a strict sum cannot export."))
                .with_hint("Use `reduce_sum(...)` / `reduce_sum(for l => ...)` inside kernels, or remove `@kernel`.")
        }
    }

    /// A call that may run a function from outside the root: the one `way`
    /// holds.
    fn outside_call(&self, r: &Resolved, way: &str, via: Option<CallableId>, sp: Span) -> Diagnostic {
        let (name, through) = (r.callable_name(self.root), via.map(|v| format!(" (through {})", describe(r, v))).unwrap_or_default());
        Diagnostic::error("E_EXACT_INDIRECT_CALL", self.source, sp, format!("{}, but it may call the function {way} holds{through}, and `@exact` cannot check what a function from outside it runs.", self.subject))
            .with_hint(format!("A call through a function value of that type may run it unless the value can only be one `{name}` makes, which one read out of data, a `Shared` cell or a global cannot be shown to be: pass `{name}` only the data it needs, or call a named function."))
    }

    fn unknown_dispatch(&self, what: &str, sp: Span) -> Diagnostic {
        Diagnostic::error("E_EXACT_INDIRECT_CALL", self.source, sp, format!("{}, but it {what}: `@exact` checks every function it runs for fast contractions.", self.subject))
            .with_hint("Call a named function directly (or write the computation inline), or remove `@exact`.")
    }

    fn foreign(&self, sp: Span, what: &str) -> Diagnostic {
        Diagnostic::error("E_EXACT_FOREIGN", self.source, sp, format!("{}, but it {what}: foreign code's results are not bit-reproducible by construction.", self.subject))
            .with_hint("trust.ker can certify foreign code as pure, not as bit-reproducible: call it from a caller without `@exact`.")
    }

    fn kernel_signature(&self, why: &str) -> Diagnostic {
        Diagnostic::error("E_KERNEL_SIGNATURE", self.source, self.at, format!("{}, but {why}.", self.subject)).with_hint("A kernel is a top-level, non-generic `total fn` from tensors with static shapes to tensors.")
    }

    /// The front end's part, which every instance of the root would report
    /// too, for a root nothing instantiates: the offending builtins of its
    /// own code, its parameter defaults (which a caller that omits the
    /// argument runs) and every callable these name, and the externs they
    /// name. What trait dispatches and function values run is checked on
    /// each instance ([`check_instances`]).
    fn front(&self, r: &Resolved, t: &Typed, out: &mut Vec<Diagnostic>) {
        for (what, sp) in own_builtins(r, t, self.root, self.bad) {
            out.push(self.builtin(r, what, sp, None));
        }
        // Each callable with the span of the root's own code that leads to it.
        let mut work = named_calls(r, t, self.root);
        work.extend(r.owned_defaults(self.root).into_iter().map(|h| (CallableId::Def(h), r.def(h).span)));
        let mut seen = HashSet::from([self.root]);
        let mut k = 0;
        while k < work.len() {
            let (x, sp) = work[k];
            k += 1;
            // Building a value names its type's invariant and does not run it.
            let invariant = matches!(x, CallableId::Def(d) if r.def(d).kind == DefKind::Type);
            if !seen.insert(x) || invariant || r.callable_is_std(x) {
                continue;
            }
            self.callee(r, t, x, sp, out);
            if let (AttrKind::Exact, CallableId::Def(d)) = (self.kind, x) {
                if crate::ffi::is_extern(r, d) {
                    out.push(self.foreign(self.at, &format!("reaches the extern `{}`", r.def(d).qualified)));
                }
            }
            work.extend(named_calls(r, t, x).into_iter().map(|(y, _)| (y, sp)));
        }
    }
}

/// A lowered instance of an `@exact` or `@kernel` callable.
pub(crate) struct Root {
    pub f: FnId,
    pub kind: AttrKind,
    pub callable: CallableId,
    /// What it answers for: itself, and the instances of its own parameter
    /// defaults, which run where a caller omits the argument.
    pub fns: Vec<FnId>,
}

/// The [`Root`] of each lowered instance in `attributed` (`callables` says
/// which code each function is).
pub(crate) fn roots(r: &Resolved, callables: &HashMap<FnId, CallableId>, attributed: &[(FnId, AttrKind)]) -> Vec<Root> {
    attributed
        .iter()
        .filter_map(|&(f, kind)| {
            let callable = *callables.get(&f)?;
            let owned = r.owned_defaults(callable);
            let mut fns: Vec<FnId> = callables.iter().filter(|(_, c)| matches!(c, CallableId::Def(h) if owned.contains(h))).map(|(&g, _)| g).collect();
            fns.sort_by_key(|g| g.index());
            fns.insert(0, f);
            Some(Root { f, kind, callable, fns })
        })
        .collect()
}

/// The `@exact` and `@kernel` checks on what each instance of such a
/// function runs in the lowered program `prog`, which both back ends
/// execute ([`Program::runs`] from each [`Root`]'s functions): the code of
/// every callable it runs (`callables` says which), and for `@exact`
/// foreign code, device code, and calls that may run a function value from
/// outside it ([`crate::core_ir::Runs::outside_calls`]). A type's `invariant`
/// is not among them: no code checks it when a value is built.
///
/// A refusal is reported at the call in the root's own code its source
/// calls lead from (`spans` has the root's calls through function values
/// and into C), else at the promise.
pub(crate) fn check_instances(r: &Resolved, t: &Typed, prog: &Program, callables: &HashMap<FnId, CallableId>, roots: &[Root], spans: &HashMap<(String, u32), Span>) -> Vec<Diagnostic> {
    let mut out: Vec<Diagnostic> = Vec::new();
    let code = |c: CallableId| match c {
        CallableId::Inherited(..) => r.callable_trait_method(c).map_or(c, |(tr, i)| CallableId::Default(tr, i)),
        _ => c,
    };
    for root in roots {
        let Some(p) = r.promise(root.callable, root.kind) else { continue };
        let refusal = Refusal::new(r, root.callable, root.kind, p);
        let runs = prog.runs(&root.fns);
        // The callables whose code it runs, `std` included, and the user
        // ones but the root.
        let mut ran: HashSet<CallableId> = HashSet::new();
        let mut reached: Vec<CallableId> = Vec::new();
        for g in runs.functions() {
            if let Some(&c) = callables.get(g) {
                let c = code(c);
                if ran.insert(c) && c != root.callable && !r.callable_is_std(c) {
                    reached.push(c);
                }
            }
        }
        // The call in the root's own code that each callable it runs is
        // reached from by source calls (through callables it runs only):
        // its span and callee.
        let mut at: HashMap<CallableId, (Span, CallableId)> = HashMap::new();
        let mut work: Vec<CallableId> = Vec::new();
        for (x, sp) in r.callables.callees(root.callable) {
            let x = code(x);
            if ran.contains(&x) && !at.contains_key(&x) {
                at.insert(x, (sp, x));
                work.push(x);
            }
        }
        while let Some(c) = work.pop() {
            let first = at[&c];
            for (x, _) in r.callables.callees(c) {
                let x = code(x);
                if ran.contains(&x) && !at.contains_key(&x) {
                    at.insert(x, first);
                    work.push(x);
                }
            }
        }
        for &x in &reached {
            refusal.callee(r, t, x, at.get(&x).map_or(p.span, |a| a.0), &mut out);
        }
        // Where the right-hand side binding `var` in `g` is reported, and
        // the callable it is reached through: the user's own, else what the
        // root's call there calls.
        let site = |g: FnId, var: IrLocal| match callables.get(&g).map(|&c| code(c)) {
            Some(c) if c == root.callable => (spans.get(&(prog.function(g).name.clone(), var.0)).copied().unwrap_or(p.span), None),
            Some(c) => match at.get(&c) {
                Some(&(sp, first)) => (sp, Some(if r.callable_is_std(c) { first } else { c })),
                None => (p.span, Some(c)),
            },
            None => (p.span, None),
        };
        if root.kind == AttrKind::Kernel {
            continue;
        }
        let names: Vec<String> = param_binders(r, root.callable).iter().map(|b| r.binders.get(b).cloned().unwrap_or_default()).collect();
        for (g, var, inlet) in runs.outside_calls(&root.fns) {
            let way = match inlet {
                Inlet::Param(h, i) if h == root.f && names.len() == prog.function(h).params.len() && !names[i].is_empty() => format!("its parameter `{}`", names[i]),
                Inlet::Param(..) => "a parameter".into(),
                Inlet::Capture(..) => "a variable it captures".into(),
                Inlet::Shared => "a `Shared` cell".into(),
            };
            let (sp, via) = site(g, var);
            out.push(refusal.outside_call(r, &way, via, sp));
        }
        // An explicit `ffi::close` runs the handle's C drop function; a
        // handle dropped at the end of its scope is memory management.
        if let Some((g, var, ty)) = runs.find_builtin(|op, tys| (op == BuiltinOp::FfiClose).then(|| tys.first().cloned())) {
            let (sp, via) = site(g, var);
            let drop = match ty {
                Some(IrType::Adt(i, _)) => prog.ffi.foreign_types.get(&i.0).map(|ft| format!(" `{}` of `{}`", ft.drop, ft.name)),
                _ => None,
            };
            let through = via.map(|v| format!(" (through {})", describe(r, v))).unwrap_or_default();
            out.push(
                refusal
                    .foreign(sp, &format!("calls `ffi::close`{through}, which runs the C drop function{}", drop.unwrap_or_default()))
                    .with_hint("Close the handle in a caller, or let it drop at the end of its scope (memory management, which `@exact` allows)."),
            );
        }
        if let Some(x) = crate::ffi::runs_extern(prog, &runs) {
            out.push(refusal.foreign(p.span, &format!("reaches the extern `{}`", x.name)));
        }
        if runs.find_builtin(|op, _| op.is_device().then_some(())).is_some() {
            crate::device_checks::push_exact_device(&mut out, refusal.source, p.span, &refusal.subject);
        }
    }
    let mut seen = HashSet::new();
    out.retain(|d| seen.insert((d.code.clone(), d.source, d.span, d.message.clone())));
    out
}

fn row_is_empty(t: &Ty) -> bool {
    match t {
        Ty::RowEmpty => true,
        // `Diverge` is ruled out separately by `total`.
        Ty::RowExt(l, _, rest) => l == DIVERGE && row_is_empty(rest),
        _ => false,
    }
}

/// What an `@exact` function's effect row leaves to its callers: the
/// effects whose handler could resume into it (after running a fast
/// contraction), and a description of the row variable, if the row is open.
/// Divergence, local state and an effect none of whose operations can resume
/// (`Throw`, or one with no operations such as `Foreign`) are kept.
fn exact_resumable_effects(r: &Resolved, t: &Typed, row: &Ty, gen_names: &[String]) -> (Vec<String>, Option<String>) {
    let mut named = Vec::new();
    let z = t.subst.zonk(row);
    let (labels, tail) = z.row_parts();
    for (label, _) in labels {
        let (base, _) = label_base(&label);
        if label == DIVERGE || label == FOREIGN_UNSYNC || base == "LocalState#var" {
            continue;
        }
        let resumable = r.effect_by_label(base).is_none_or(|e| r.effect(e).ops.iter().any(|&o| r.op(o).kind != OpMod::Abort));
        let name = label_name(&label).to_string();
        if resumable && !named.contains(&name) {
            named.push(name);
        }
    }
    let open = match tail {
        Ty::Rigid(v) => Some(format!("an open effect row `! {}`", t.subst.rigid_name(v))),
        Ty::Gen(i) => Some(gen_names.get(i as usize).map_or("an open effect row".to_string(), |n| format!("an open effect row `! {n}`"))),
        _ => None,
    };
    (named, open)
}

/// The trait dispatches at a type parameter of `@exact` callable `c`, whose
/// impl its caller chooses: its own, and those of its parameter defaults and
/// local `fn`s that are open for it. A callee's is settled by the call, and
/// the impl it runs is among `c`'s calls.
fn open_dispatches(r: &Resolved, c: CallableId) -> Vec<(String, Span)> {
    let mut spans = HashSet::new();
    r.callables
        .open_dispatches(c)
        .iter()
        .filter_map(|o| {
            let ti = Some(r.trait_(o.tr)).filter(|ti| o.at_param && ti.builtin_pred.is_none() && !(ti.name == "Ix" && r.modules[ti.module].is_std()))?;
            spans.insert(o.span).then(|| (format!("dispatches `{}` at a type parameter, so the implementation it runs is not known statically", ti.name), o.span))
        })
        .collect()
}

/// The calls in `c`'s own code of its own function-typed parameters, which
/// every instance refuses as calls of a function from outside it: each
/// parameter's name and the call's span.
fn param_calls(r: &Resolved, t: &Typed, c: CallableId) -> Vec<(String, Span)> {
    let params: HashSet<NodeId> = param_binders(r, c).into_iter().collect();
    let mut out = Vec::new();
    for code in r.callable_code(c) {
        code.visit_own(&mut |e| {
            let Some((callee, _)) = e.resolved_call_parts(r) else { return };
            if let (ExprKind::Var(_), Some(Res::Local(LocalId(b)))) = (&callee.kind, r.res.get(&callee.id)) {
                if params.contains(b) && t.expr_types.get(&callee.id).is_some_and(|ty| matches!(t.subst.zonk(ty), Ty::Fn(..))) {
                    out.push((r.binders.get(b).cloned().unwrap_or_default(), e.span));
                }
            }
        });
    }
    out
}

/// Does `ty` contain a function type, either directly or inside any struct/enum
/// constructor it can reach?
fn ty_contains_fn(r: &Resolved, t: &Typed, ty: &Ty) -> bool {
    let mut seen: HashSet<TypeId> = HashSet::new();
    let mut work: Vec<Ty> = vec![t.subst.zonk(ty)];
    let mut found = false;
    while let Some(cur) = work.pop() {
        cur.walk(&mut |x| {
            if matches!(x, Ty::Fn(..) | Ty::Con(TyCon::Cont, _)) {
                found = true;
            } else if let Ty::Con(TyCon::Adt(u), _) = x {
                if seen.insert(*u) {
                    for &cid in &r.ty(*u).ctors {
                        if let Some(sc) = t.ctor_schemes.get(cid.index()) {
                            if let Ty::Fn(fields, _, _) = &sc.ty {
                                work.extend(fields.iter().map(|f| t.subst.zonk(f)));
                            }
                        }
                    }
                }
            }
        });
        if found {
            return true;
        }
    }
    false
}

/// A kernel exports one monomorphic StableHLO function of tensors, so its
/// signature must be fixed: a plain `fn` with no type (or shape)
/// parameters and no function in its parameters or result. What is wrong,
/// or `None`.
fn kernel_signature(r: &Resolved, t: &Typed, d: DefId) -> Option<String> {
    if r.def(d).kind == DefKind::ImplMethod {
        return Some("it is an impl method; a kernel is a top-level `total fn`".into());
    }
    let sc = t.schemes.get(&d)?;
    if sc.kinds.iter().any(|k| !k.is_row()) {
        return Some("it is generic (a type or shape parameter such as `Tensor[Float, s]`); a kernel exports one StableHLO function, so give every tensor a concrete shape".into());
    }
    if let Ty::Fn(ps, ret, _) = &sc.ty {
        if ps.iter().chain(std::iter::once(&**ret)).any(|p| ty_contains_fn(r, t, p)) {
            return Some("it takes or returns a function (directly or inside a struct/enum); a kernel's parameters and result are tensors (or `Float`s and tuples of them)".into());
        }
    }
    None
}

/// Every fast (reassociating) contraction user code calls directly: the
/// definition holding it (the trait, for a default method; a local `fn`'s
/// counts for its definition), the function's name (`Trait.method` for a
/// default method), the operation and the call's span (`ker audit`).
pub fn fast_contractions(r: &Resolved, t: &Typed) -> Vec<(DefId, String, &'static str, Span)> {
    let mut out = Vec::new();
    let mut scan = |def: DefId, name: String, code: Vec<Code>| {
        for piece in code {
            piece.visit(&mut |e| out.extend(tensor_builtin(r, t, e).and_then(fast_op).map(|what| (def, name.clone(), what, e.span))));
        }
    };
    let user = |c: &&CallableId| !r.callable_is_std(**c);
    for &c in r.callables.callables().iter().filter(user) {
        match c {
            CallableId::Def(d) if matches!(r.def(d).kind, DefKind::Fn | DefKind::ImplMethod | DefKind::Let) => scan(d, r.callable_name(c), r.callable_code(c)),
            // Trait default methods run too (in every impl that inherits them).
            CallableId::Default(tr, _) => {
                if let Some(d) = r.trait_(tr).def {
                    scan(d, r.callable_name(c), r.callable_code(c));
                }
            }
            _ => {}
        }
    }
    for &c in r.callables.callables().iter().filter(user) {
        if let CallableId::Def(d) = c {
            if r.def(d).kind == DefKind::Type {
                scan(d, format!("{} (invariant)", r.def(d).name), r.callable_code(c));
            }
        }
    }
    out
}

/// Display names of every user function, trait method, or local `fn` that
/// promises `kind` (`ker audit`).
pub fn attributed_names(r: &Resolved, kind: AttrKind) -> Vec<String> {
    r.promised(kind).map(|(c, _)| r.callable_qualified_name(c)).collect()
}

/// A callable's effect row and the display names of its scheme's variables.
fn row_of(r: &Resolved, t: &Typed, c: CallableId) -> (Option<Ty>, Vec<String>) {
    let names = match c {
        CallableId::Def(d) => t.schemes.get(&d).map(|sc| sc.names.clone()),
        CallableId::Default(..) | CallableId::Inherited(..) => r.callable_trait_method(c).and_then(|m| t.method_schemes.get(&m)).map(|sc| sc.names.clone()),
        CallableId::Local(_) => None,
    };
    (r.callable_row(t, c), names.unwrap_or_default())
}

/// `E_EXACT_*` for an `@exact` function from its source: what every
/// instance would report ([`Refusal::front`]), a trait dispatch at its own
/// type parameter, a call of its own function-typed parameter, and an
/// effect left in its row whose handler could resume into it.
fn check_exact(r: &Resolved, t: &Typed, root: CallableId, p: Promise, out: &mut Vec<Diagnostic>) {
    let refusal = Refusal::new(r, root, AttrKind::Exact, p);
    let (name, subject) = (r.callable_name(root), &refusal.subject);
    refusal.front(r, t, out);
    for (what, sp) in open_dispatches(r, root) {
        out.push(refusal.unknown_dispatch(&what, sp));
    }
    for (param, sp) in param_calls(r, t, root) {
        out.push(refusal.outside_call(r, &format!("its parameter `{param}`"), None, sp));
    }
    let (row, gen_names) = row_of(r, t, root);
    let (effects, open) = row.as_ref().map(|row| exact_resumable_effects(r, t, row, &gen_names)).unwrap_or_default();
    if !effects.is_empty() {
        let list = effects.iter().map(|e| format!("`{e}`")).collect::<Vec<_>>().join(", ");
        out.push(
            Diagnostic::error(
                "E_EXACT_INDIRECT_CALL",
                refusal.source,
                p.span,
                format!("{subject}, but it performs {list}: a caller's handler could run a fast contraction and then resume `{name}`, which `@exact` cannot check."),
            )
            .with_hint(format!("Handle the effect inside `{name}`, return the value and perform the effect in a caller, or put `@exact` on the caller that handles it (an `@exact` function checks every function it calls).")),
        );
    }
    if let Some(open) = open {
        out.push(
            Diagnostic::error(
                "E_EXACT_INDIRECT_CALL",
                refusal.source,
                p.span,
                format!("{subject}, but it has {open}: its callers choose those effects and their handlers, so `@exact` cannot check what runs when they resume it."),
            )
            .with_hint(format!("Give `{name}` a closed effect row (or make it pure), or remove `@exact`.")),
        );
    }
}

/// `E_KERNEL_*` for a `@kernel` function: its signature, its purity, and a
/// strict sum it may run.
fn check_kernel(r: &Resolved, t: &Typed, root: CallableId, p: Promise, out: &mut Vec<Diagnostic>) {
    let refusal = Refusal::new(r, root, AttrKind::Kernel, p);
    let signature = match root {
        CallableId::Def(d) => kernel_signature(r, t, d),
        CallableId::Default(..) | CallableId::Inherited(..) => Some("it is a trait method; a kernel is a top-level `total fn`".into()),
        CallableId::Local(_) => Some("it is a local function; a kernel is a top-level `total fn`".into()),
    };
    if let Some(why) = signature {
        out.push(refusal.kernel_signature(&why));
    }
    if let Some(f) = match root {
        CallableId::Def(d) => r.fn_decl(d),
        _ => None,
    } {
        let pure = row_of(r, t, root).0.as_ref().is_none_or(row_is_empty);
        if !f.is_total || !pure {
            let why = if !f.is_total { "it is not a `total fn`" } else { "it performs effects" };
            out.push(
                Diagnostic::error("E_KERNEL_NOT_PURE", refusal.source, p.span, format!("{}, but {why}: a kernel is a pure `total fn` over tensors so it can export to StableHLO.", refusal.subject))
                    .with_hint("Declare it `total fn` with no effects (move printing, state and other effects to the caller), or remove `@kernel`."),
            );
        }
    }
    refusal.front(r, t, out);
}

/// Every v0.8 `@exact` / `@kernel` / sealed-`Ix` diagnostic of a program.
pub fn check_program(r: &Resolved, t: &Typed) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    for d in &r.defs {
        if d.is_std || d.kind != DefKind::Impl {
            continue;
        }
        if let ItemKind::Impl(i) = &r.item(d.id).kind {
            let ix = r.impls.iter().find(|x| x.def == d.id).and_then(|x| x.trait_id).is_some_and(|tid| {
                let tr = &r.traits[tid.index()];
                tr.name == "Ix" && r.modules[tr.module].is_std()
            });
            // `OneShot`, `ThreadSafe`, `Pure`, `Send`, `Data`: the checker
            // decides them from the type itself, never from an impl.
            let pred = r.impls.iter().find(|x| x.def == d.id).and_then(|x| x.trait_id).map(|tid| &r.traits[tid.index()]).filter(|tr| tr.builtin_pred.is_some());
            if let Some(tr) = pred {
                let msg = format!("`{}` is sealed: the compiler decides it from the type itself, so it cannot be implemented by hand.", tr.name);
                out.push(Diagnostic::error("E_SEALED_TRAIT", d.source, i.trait_name.span, msg));
            }
            if ix {
                out.push(
                    Diagnostic::error(
                        "E_SEALED_TRAIT",
                        d.source,
                        i.trait_name.span,
                        "`Ix` is sealed: the compiler provides every index set (`Fin[n]`, the runtime sets `with x <- tensor::sized(...)` opens, fieldless enums that `derive(Ix)`, and flat tuples of them), so it cannot be implemented by hand.",
                    )
                    .with_hint("Declare a fieldless enum with `derive(Ix)` (its declaration order is the ordinal), or use `Fin[n]`."),
                );
            }
        }
    }
    for (c, p) in r.promised(AttrKind::Exact) {
        check_exact(r, t, c, p, &mut out);
    }
    for (c, p) in r.promised(AttrKind::Kernel) {
        check_kernel(r, t, c, p, &mut out);
    }
    out
}
