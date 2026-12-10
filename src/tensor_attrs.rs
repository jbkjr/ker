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
use crate::infer::Typed;
use crate::resolve::{DefId, DefKind, LocalId, Res, Resolved, ValueRef};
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

/// A tensor builtin a body calls: its name and the call's span; or a user
/// function it calls.
enum Callee {
    Builtin(&'static str, Span),
    User(DefId, Span),
}

fn callees(r: &Resolved, d: DefId) -> Vec<Callee> {
    let Some(f) = r.fn_decl(d) else { return vec![] };
    let mut out = Vec::new();
    crate::totality::visit_block(&f.body, &mut |e| {
        // rc2 (Fable H1): every impl method an expression may run through
        // trait dispatch (operators and dot-calls included, and what a
        // generic callee's bounds select), not only named uses.
        if let Some(u) = r.dispatch_uses.get(&e.id) {
            let mut any = false;
            for x in u.direct.iter().chain(&u.all) {
                any = true;
                out.push(Callee::User(*x, e.span));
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
            Some(Res::Value(ValueRef::Def(x))) if matches!(r.def(*x).kind, DefKind::Fn | DefKind::ImplMethod) => out.push(Callee::User(*x, e.span)),
            _ => {}
        }
    });
    out
}

/// The first offending builtin reachable from `d` through user (non-std)
/// functions: its description and the span in `d` where it is reached,
/// plus the user function it sits in when that is not `d`.
fn find(r: &Resolved, d: DefId, bad: fn(&str) -> Option<&'static str>, seen: &mut HashSet<DefId>) -> Vec<(&'static str, Span, Option<DefId>)> {
    let mut out = Vec::new();
    for c in callees(r, d) {
        match c {
            Callee::Builtin(n, sp) => {
                if let Some(what) = bad(n) {
                    out.push((what, sp, None));
                }
            }
            Callee::User(x, sp) => {
                if r.def(x).is_std || !seen.insert(x) {
                    continue;
                }
                if let Some((what, _, via)) = find(r, x, bad, seen).into_iter().next() {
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
fn indirect(r: &Resolved, t: &Typed, d: DefId) -> Vec<(String, Span)> {
    let Some(f) = r.fn_decl(d) else { return vec![] };
    let known = known_fn_locals(r, &f.body);
    let mut out = Vec::new();
    crate::totality::visit_block(&f.body, &mut |e| match &e.kind {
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

/// The user functions `d` reaches (itself first), through calls, function
/// values and trait dispatch.
fn reach(r: &Resolved, d: DefId) -> Vec<DefId> {
    let mut seen = HashSet::from([d]);
    let mut order = vec![d];
    let mut k = 0;
    while k < order.len() {
        for c in callees(r, order[k]) {
            if let Callee::User(x, _) = c {
                if !r.def(x).is_std && seen.insert(x) {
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
/// function, the operation and the call's span (`ker audit`).
pub fn fast_contractions(r: &Resolved) -> Vec<(DefId, &'static str, Span)> {
    let mut out = Vec::new();
    for d in r.defs.iter().filter(|d| !d.is_std && matches!(d.kind, DefKind::Fn | DefKind::ImplMethod)) {
        for c in callees(r, d.id) {
            if let Callee::Builtin(n, sp) = c {
                if let Some(what) = fast_op(n) {
                    out.push((d.id, what, sp));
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
            for (what, sp, via) in find(r, d.id, fast_op, &mut HashSet::from([d.id])) {
                let through = via.map(|v| format!(" (through `{}`)", r.def(v).name)).unwrap_or_default();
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
            for x in reach(r, d.id) {
                for (what, sp) in indirect(r, t, x) {
                    let within = if x == d.id { String::new() } else { format!(" (in `{}`, which it calls)", r.def(x).name) };
                    out.push(
                        Diagnostic::error("E_EXACT_INDIRECT_CALL", r.def(x).source, sp, format!("`{}` is marked `@exact`, but it {what}{within}: `@exact` checks every function it runs for fast contractions.", f.name))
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
            for (what, sp, via) in find(r, d.id, strict_sum, &mut HashSet::from([d.id])) {
                let through = via.map(|v| format!(" (through `{}`)", r.def(v).name)).unwrap_or_default();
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
