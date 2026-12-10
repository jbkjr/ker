//! v0.8 declaration checks for tensor code: `@exact`, `@kernel` and the
//! sealed `Ix` trait.
//!
//! * `@exact`: no fast (reassociating) contraction may run inside the
//!   function or any user function it calls: `@` / `tensor::matmul`,
//!   `bmm`, `dot`, `conv2d`, `reduce_sum` and `reduce_sum(for ...)` are
//!   `E_EXACT_FAST_OP` (use `sum(for ...)`, which adds left to right).
//! * `@kernel`: a pure `total fn` (`E_KERNEL_NOT_PURE` otherwise) whose
//!   body, and every user function it calls, avoids the strict sum
//!   (`tensor::sum_strict`, `sum(for ...)`): it has no StableHLO reduction
//!   with a fixed order (`E_KERNEL_STRICT_SUM`; use `reduce_sum`).
//! * `Ix` is sealed: the compiler provides every instance (`Fin[n]`,
//!   runtime index sets, `derive(Ix)` enums, flat products), so a written
//!   `impl Ix[...]` is `E_SEALED_TRAIT`.

use std::collections::HashSet;

use crate::ast::{AttrKind, Block, Expr, ExprKind, ItemKind, NodeId, PatKind, Stmt};
use crate::diag::Diagnostic;
use crate::infer::{Inst, Target, Typed};
use crate::resolve::{DefId, DefKind, LocalId, Res, Resolved, TraitId, ValueRef};
use crate::span::Span;
use crate::types::Ty;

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
        n if n.starts_with("__sum_for") => "`sum(for ...)`",
        _ => return None,
    })
}

/// A body of code a function may run: a function or impl method, or
/// (v0.8-final, Fable H4) a trait's default method, which an impl that
/// does not define the method inherits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Body {
    Def(DefId),
    Default(TraitId, u32),
}

impl Body {
    fn block(self, r: &Resolved) -> Option<&Block> {
        match self {
            Body::Def(d) => r.fn_decl(d).map(|f| &f.body),
            Body::Default(tr, i) => r.trait_(tr).methods.get(i as usize)?.default_body.as_ref(),
        }
    }

    fn is_std(self, r: &Resolved) -> bool {
        match self {
            Body::Def(d) => r.def(d).is_std,
            Body::Default(tr, _) => r.modules[r.trait_(tr).module].is_std(),
        }
    }

    /// The definition that holds the body (the trait, for a default).
    fn def(self, r: &Resolved) -> Option<DefId> {
        match self {
            Body::Def(d) => Some(d),
            Body::Default(tr, _) => r.trait_(tr).def,
        }
    }

    /// `name` for a function, `Trait.method` for a default method.
    fn name(self, r: &Resolved) -> String {
        match self {
            Body::Def(d) => r.def(d).name.clone(),
            Body::Default(tr, i) => {
                let t = r.trait_(tr);
                format!("{}.{}", t.name, t.methods.get(i as usize).map(|m| m.name.as_str()).unwrap_or("?"))
            }
        }
    }

    /// How a diagnostic names the body.
    fn describe(self, r: &Resolved) -> String {
        match self {
            Body::Def(d) => format!("`{}`", r.def(d).name),
            Body::Default(..) => format!("the default method `{}`", self.name(r)),
        }
    }
}

/// A tensor builtin a body calls: its name and the call's span; or a user
/// body it runs.
enum Callee {
    Builtin(&'static str, Span),
    User(Body, Span),
}

fn callees(r: &Resolved, t: &Typed, body: Body) -> Vec<Callee> {
    let Some(block) = body.block(r) else { return vec![] };
    let mut out = Vec::new();
    crate::totality::visit_block(block, &mut |e| {
        // v0.8-final (Fable H4): a trait method use that does not select an
        // impl's own method may run the trait's default body.
        if let Some(Inst { target: Target::Value(ValueRef::Method(tr, i)), .. }) = t.insts.get(&e.id) {
            let has_default = r.trait_(*tr).methods.get(*i as usize).is_some_and(|m| m.default_body.is_some());
            if has_default && r.dispatch_uses.get(&e.id).is_none_or(|u| u.direct.is_none()) {
                out.push(Callee::User(Body::Default(*tr, *i), e.span));
            }
        }
        // rc2 (Fable H1): every impl method an expression may run through
        // trait dispatch (operators and dot-calls included, and what a
        // generic callee's bounds select), not only named uses.
        if let Some(u) = r.dispatch_uses.get(&e.id) {
            let mut any = false;
            for x in u.direct.iter().chain(&u.all) {
                any = true;
                out.push(Callee::User(Body::Def(*x), e.span));
            }
            if any && matches!(e.kind, ExprKind::Var(_)) {
                return;
            }
        }
        if !matches!(e.kind, ExprKind::Var(_)) {
            return;
        }
        match r.res.get(&e.id) {
            Some(Res::Value(ValueRef::Builtin(b))) => {
                let bi = &r.builtins[b.index()];
                if bi.module == Some("tensor") {
                    out.push(Callee::Builtin(bi.name, e.span));
                }
            }
            Some(Res::Value(ValueRef::Def(x))) if matches!(r.def(*x).kind, DefKind::Fn | DefKind::ImplMethod) => out.push(Callee::User(Body::Def(*x), e.span)),
            _ => {}
        }
    });
    out
}

/// The first offending builtin reachable from `body` through user (non-std)
/// bodies: its description and the span in `body` where it is reached,
/// plus the user body it sits in when that is not `body`.
fn find(r: &Resolved, t: &Typed, body: Body, bad: fn(&str) -> Option<&'static str>, seen: &mut HashSet<Body>) -> Vec<(&'static str, Span, Option<Body>)> {
    let mut out = Vec::new();
    for c in callees(r, t, body) {
        match c {
            Callee::Builtin(n, sp) => {
                if let Some(what) = bad(n) {
                    out.push((what, sp, None));
                }
            }
            Callee::User(x, sp) => {
                if x.is_std(r) || !seen.insert(x) {
                    continue;
                }
                if let Some((what, _, via)) = find(r, t, x, bad, seen).into_iter().next() {
                    out.push((what, sp, Some(via.unwrap_or(x))));
                }
            }
        }
    }
    out
}

fn row_is_empty(t: &Ty) -> bool {
    match t {
        Ty::RowEmpty => true,
        // `Diverge` is ruled out separately by `total`.
        Ty::RowExt(l, _, rest) => l == "Diverge" && row_is_empty(rest),
        _ => false,
    }
}

/// rc2 (Fable H1): the calls in `d` whose callee `@exact` cannot see
/// statically: a function value (a parameter, a closure, a record field,
/// a call's result) and a trait method used at a type parameter that no
/// dispatch resolves. What each does and where.
fn indirect(r: &Resolved, t: &Typed, body: Body) -> Vec<(String, Span)> {
    let Some(block) = body.block(r) else { return vec![] };
    let known = known_fn_locals(r, block);
    let mut out = Vec::new();
    crate::totality::visit_block(block, &mut |e| match &e.kind {
        ExprKind::Call(callee, _) => {
            let direct = match &callee.kind {
                ExprKind::Var(_) | ExprKind::Lambda(..) => true,
                // `x.f(args)`: a dot-call (a function or method chosen by
                // the receiver's type), not `(x.f)(args)`.
                ExprKind::Field(_, _, nspan) => callee.span.end == nspan.end,
                // `ad::grad(f)(x)`: the transform's result runs `f` (and its
                // derivative), which `callees` follows through `f`.
                ExprKind::Call(inner, _) => matches!(
                    (&inner.kind, r.res.get(&inner.id)),
                    (ExprKind::Var(_), Some(Res::Value(ValueRef::Builtin(b)))) if r.builtins[b.index()].module == Some("ad")
                ),
                _ => false,
            };
            if !direct {
                out.push(("calls a function computed at run time (a record field or another call's result)".to_string(), callee.span));
            }
        }
        ExprKind::Var(p) => match r.res.get(&e.id) {
            Some(Res::Local(LocalId(b))) if !known.contains(b) => {
                if let Some(ty) = t.expr_types.get(&e.id) {
                    if matches!(t.subst.zonk(ty), Ty::Fn(..)) {
                        out.push((format!("calls or passes the function value `{}`, whose body is not known statically", p.to_text()), e.span));
                    }
                }
            }
            Some(Res::Value(ValueRef::Method(..))) => {
                let resolved = r.dispatch_uses.get(&e.id).is_some_and(|u| u.direct.is_some() || !u.all.is_empty());
                if !resolved {
                    if let Some(inst) = t.insts.get(&e.id) {
                        let mut generic = false;
                        t.subst.zonk(&inst.ty).walk(&mut |x| generic |= matches!(x, Ty::Rigid(_)));
                        if generic {
                            out.push((format!("calls the trait method `{}` at a type parameter, so the implementation it runs is not known statically", p.to_text()), e.span));
                        }
                    }
                }
            }
            _ => {}
        },
        _ => {}
    });
    out
}

/// Locals of `body` whose function is known statically: a local `fn`, or a
/// `let` bound to a lambda or to a named function. Their bodies are part of
/// `body` (or are followed by [`callees`]), so a call through one is direct.
fn known_fn_locals(r: &Resolved, body: &Block) -> HashSet<NodeId> {
    fn block(r: &Resolved, b: &Block, out: &mut HashSet<NodeId>) {
        for s in &b.stmts {
            match s {
                Stmt::Let { pat, value, .. } => {
                    let known = match &value.kind {
                        ExprKind::Lambda(..) => true,
                        ExprKind::Var(_) => matches!(r.res.get(&value.id), Some(Res::Value(ValueRef::Def(_) | ValueRef::Builtin(_)))),
                        _ => false,
                    };
                    if known && matches!(pat.kind, PatKind::Var(_)) {
                        out.insert(pat.id);
                    }
                    expr(r, value, out);
                }
                Stmt::Fn(f) => {
                    out.insert(f.id);
                    block(r, &f.body, out);
                }
                Stmt::Var { value, .. } | Stmt::Expr(value) | Stmt::Assign { value, .. } => expr(r, value, out),
                Stmt::With { expr: e, .. } => expr(r, e, out),
            }
        }
        if let Some(t) = &b.tail {
            expr(r, t, out);
        }
    }
    fn expr(r: &Resolved, e: &Expr, out: &mut HashSet<NodeId>) {
        crate::totality::for_each_child(e, &mut |c| match c {
            crate::totality::Child::Expr(x) => expr(r, x, out),
            crate::totality::Child::Block(b) => block(r, b, out),
        });
    }
    let mut out = HashSet::new();
    block(r, body, &mut out);
    out
}

/// The user bodies `d` reaches (itself first), through calls, function
/// values, trait dispatch and inherited default methods.
fn reach(r: &Resolved, t: &Typed, d: DefId) -> Vec<Body> {
    let mut seen = HashSet::from([Body::Def(d)]);
    let mut order = vec![Body::Def(d)];
    let mut k = 0;
    while k < order.len() {
        for c in callees(r, t, order[k]) {
            if let Callee::User(x, _) = c {
                if !x.is_std(r) && seen.insert(x) {
                    order.push(x);
                }
            }
        }
        k += 1;
    }
    order
}

/// rc2 (Astra H6 / Neon H4 / Fable H6): a kernel exports one monomorphic
/// StableHLO function of tensors, so its signature must be fixed: no type
/// (or shape) parameters, no function-typed parameters, and a plain `fn`
/// (not an impl method). What is wrong, or `None`.
fn kernel_signature(r: &Resolved, t: &Typed, d: DefId) -> Option<String> {
    if r.def(d).kind == DefKind::ImplMethod {
        return Some("it is an impl method; a kernel is a top-level `total fn`".into());
    }
    let sc = t.schemes.get(&d)?;
    if sc.kinds.iter().any(|k| !k.is_row()) {
        return Some("it is generic (a type or shape parameter such as `Tensor[Float, s]`); a kernel exports one StableHLO function, so give every tensor a concrete shape".into());
    }
    if let Ty::Fn(ps, ret, _) = &sc.ty {
        let mut has_fn = false;
        for p in ps.iter().chain(std::iter::once(&**ret)) {
            p.walk(&mut |x| has_fn |= matches!(x, Ty::Fn(..)));
        }
        if has_fn {
            return Some("it takes or returns a function; a kernel's parameters and result are tensors (or `Float`s and tuples of them)".into());
        }
    }
    None
}

/// Every fast (reassociating) contraction user code calls directly: the
/// definition holding it (the trait, for a default method), the function's
/// name (`Trait.method` for a default method), the operation and the
/// call's span (`ker audit`).
pub fn fast_contractions(r: &Resolved, t: &Typed) -> Vec<(DefId, String, &'static str, Span)> {
    let defs = r.defs.iter().filter(|d| !d.is_std && matches!(d.kind, DefKind::Fn | DefKind::ImplMethod)).map(|d| Body::Def(d.id));
    // v0.8-final (Fable H4): trait default methods run too (in every impl
    // that inherits them).
    let defaults = r
        .traits
        .iter()
        .filter(|tr| !r.modules[tr.module].is_std())
        .flat_map(|tr| tr.methods.iter().enumerate().filter(|(_, m)| m.default_body.is_some()).map(move |(i, _)| Body::Default(tr.id, i as u32)));
    let mut out = Vec::new();
    for body in defs.chain(defaults) {
        let Some(def) = body.def(r) else { continue };
        for c in callees(r, t, body) {
            if let Callee::Builtin(n, sp) = c {
                if let Some(what) = fast_op(n) {
                    out.push((def, body.name(r), what, sp));
                }
            }
        }
    }
    out
}

/// The user functions carrying attribute `kind` (`@exact`, `@kernel`).
pub fn attributed(r: &Resolved, kind: AttrKind) -> Vec<DefId> {
    r.defs
        .iter()
        .filter(|d| !d.is_std && matches!(d.kind, DefKind::Fn | DefKind::ImplMethod))
        .filter(|d| r.fn_decl(d.id).is_some_and(|f| f.attrs.iter().any(|a| a.kind == kind)))
        .map(|d| d.id)
        .collect()
}

/// Every v0.8 `@exact` / `@kernel` / sealed-`Ix` diagnostic of a program.
pub fn check_program(r: &Resolved, t: &Typed) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    for d in &r.defs {
        if d.is_std {
            continue;
        }
        if d.kind == DefKind::Impl {
            if let ItemKind::Impl(i) = &r.item(d.id).kind {
                let ix = r.impls.iter().find(|x| x.def == d.id).and_then(|x| x.trait_id).is_some_and(|tid| {
                    let tr = &r.traits[tid.index()];
                    tr.name == "Ix" && r.modules[tr.module].is_std()
                });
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
            continue;
        }
        if !matches!(d.kind, DefKind::Fn | DefKind::ImplMethod) {
            continue;
        }
        let Some(f) = r.fn_decl(d.id) else { continue };
        let exact = f.attrs.iter().find(|a| a.kind == AttrKind::Exact);
        let kernel = f.attrs.iter().find(|a| a.kind == AttrKind::Kernel);
        if let Some(_a) = exact {
            for (what, sp, via) in find(r, t, Body::Def(d.id), fast_op, &mut HashSet::from([Body::Def(d.id)])) {
                let through = via.map(|v| format!(" (through {})", v.describe(r))).unwrap_or_default();
                out.push(
                    Diagnostic::error(
                        "E_EXACT_FAST_OP",
                        d.source,
                        sp,
                        format!("`{}` is marked `@exact`, but it runs {what}{through}: a fast contraction may reassociate its additions, so its result is not bit-reproducible.", f.name),
                    )
                    .with_hint("Write the reduction as `sum(for l => ...)` (strict left-to-right from -0.0), or remove `@exact`."),
                );
            }
            // rc2 (Fable H1): the promise covers every function it runs, so
            // each callee must be known statically.
            for x in reach(r, t, d.id) {
                for (what, sp) in indirect(r, t, x) {
                    let within = if x == Body::Def(d.id) { String::new() } else { format!(" (in {}, which it calls)", x.describe(r)) };
                    let source = x.def(r).map_or(d.source, |xd| r.def(xd).source);
                    out.push(
                        Diagnostic::error("E_EXACT_INDIRECT_CALL", source, sp, format!("`{}` is marked `@exact`, but it {what}{within}: `@exact` checks every function it runs for fast contractions.", f.name))
                            .with_hint("Call a named function directly (or write the computation inline), or remove `@exact`."),
                    );
                }
            }
        }
        if let Some(a) = kernel {
            if let Some(why) = kernel_signature(r, t, d.id) {
                out.push(
                    Diagnostic::error("E_KERNEL_SIGNATURE", d.source, a.span, format!("`{}` is marked `@kernel`, but {why}.", f.name))
                        .with_hint("A kernel is a top-level, non-generic `total fn` from tensors with static shapes to tensors."),
                );
            }
            let row = t.fn_rows.get(&d.id);
            let pure = row.is_none_or(row_is_empty);
            if !f.is_total || !pure {
                let why = if !f.is_total { "it is not a `total fn`".to_string() } else { "it performs effects".to_string() };
                out.push(
                    Diagnostic::error("E_KERNEL_NOT_PURE", d.source, a.span, format!("`{}` is marked `@kernel`, but {why}: a kernel is a pure `total fn` over tensors so it can export to StableHLO.", f.name))
                        .with_hint("Declare it `total fn` with no effects (move printing, state and other effects to the caller), or remove `@kernel`."),
                );
            }
            for (what, sp, via) in find(r, t, Body::Def(d.id), strict_sum, &mut HashSet::from([Body::Def(d.id)])) {
                let through = via.map(|v| format!(" (through {})", v.describe(r))).unwrap_or_default();
                out.push(
                    Diagnostic::error(
                        "E_KERNEL_STRICT_SUM",
                        d.source,
                        sp,
                        format!("`{}` is marked `@kernel`, but it runs {what}{through}: StableHLO has no reduction with a fixed left-to-right order, so a strict sum cannot export.", f.name),
                    )
                    .with_hint("Use `reduce_sum(...)` / `reduce_sum(for l => ...)` inside kernels, or remove `@kernel`."),
                );
            }
        }
    }
    out
}
