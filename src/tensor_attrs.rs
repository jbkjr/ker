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

use crate::ast::{AttrKind, ExprKind, ItemKind};
use crate::diag::Diagnostic;
use crate::infer::Typed;
use crate::resolve::{DefId, DefKind, Res, Resolved, ValueRef};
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
        if !matches!(e.kind, ExprKind::Var(_)) {
            return;
        }
        if let Some(u) = r.dispatch_uses.get(&e.id).and_then(|u| u.direct) {
            out.push(Callee::User(u, e.span));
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
        }
        if let Some(a) = kernel {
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
