//! `ker check --perf`: actionable, span-accurate performance advisories
//! (PLAN_V1.md §1.5, §2.4). They are warnings: a program with advisories
//! still checks, builds and runs.
//!
//! - `reuse_lost` — a `match` arm could rebuild its scrutinee's cell in
//!   place (Perceus/FBIP reuse), but the scrutinee is still referenced in
//!   the arm; the diagnostic points at that aliasing reference.
//! - `copy_in_loop` — a collection is updated in place inside a loop
//!   (`xs[i] = v`, `xs = push(xs, v)`, `d = insert(d, k, v)`) while the
//!   same iteration keeps another reference to it, so the update copies the
//!   whole collection every iteration (copy-on-write).
//! - `tco_broken` — a recursive call that is neither a tail call nor the
//!   last argument of a constructor in tail position (TRMC), so it uses a
//!   stack frame per step.
//! - `non_tail_handler` — a handler clause that captures its continuation
//!   (`ctl` / `multi`: `Once` / `Many`) instead of resuming in tail
//!   position, which allocates a continuation per `perform` where a
//!   tail-resumptive clause runs as a direct call.

use std::collections::BTreeSet;

use crate::ast::{Block, Expr, ExprKind, FnDecl, Pat, PatKind, PlaceSeg, Stmt};
use crate::core_ir::{IrExpr, IrRhs, ResumeKind};
use crate::diag::Diagnostic;
use crate::driver::Checked;
use crate::json::Json;
use crate::resolve::DefKind;
use crate::span::{SourceId, Span};
use crate::totality::{visit_block, visit_expr};

/// One performance advisory.
#[derive(Clone, Debug)]
pub struct PerfDiag {
    /// `reuse_lost`, `copy_in_loop`, `tco_broken` or `non_tail_handler`.
    pub kind: &'static str,
    pub diagnostic: Diagnostic,
}

impl PerfDiag {
    fn new(kind: &'static str, code: &str, source: SourceId, span: Span, message: String, hint: &str) -> PerfDiag {
        PerfDiag { kind, diagnostic: Diagnostic::warning(code, source, span, message).with_hint(hint) }
    }

    pub fn to_json(&self, c: &Checked) -> Json {
        let file = c.sources.get(self.diagnostic.source);
        let lc = file.line_col(self.diagnostic.span.start);
        self.diagnostic.to_json(&c.sources).with("kind", self.kind).with("line", lc.line as i64).with("col", lc.col as i64)
    }
}

/// Every advisory for the user code of a checked program, sorted by
/// position.
pub fn perf_diagnostics(c: &Checked) -> Vec<PerfDiag> {
    let mut out = Vec::new();
    let r = &c.resolved;
    for d in &r.defs {
        if d.is_std || !matches!(d.kind, DefKind::Fn | DefKind::ImplMethod) {
            continue;
        }
        let Some(f) = r.fn_decl(d.id) else { continue };
        reuse_lost(d.source, f, &mut out);
        copy_in_loop(d.source, c.sources.get(d.source), &f.body, &mut out);
    }
    for (d, source, span, why) in crate::tco::non_tail_recursive_calls(r) {
        let name = &r.def(d).name;
        out.push(PerfDiag::new(
            "tco_broken",
            "W_PERF_TCO_BROKEN",
            source,
            span,
            format!("`{}` is recursive, but {}: every step uses a stack frame instead of running as a loop.", name, why),
            "Make the recursive call the last thing the function does (pass an accumulator), or return it wrapped in one constructor (`Cons(x, f(rest))`).",
        ));
    }
    backend_tco(c, &mut out);
    non_tail_handlers(c, &mut out);
    out.sort_by_key(|p| (p.diagnostic.source.0, p.diagnostic.span.start, p.kind));
    out.dedup_by(|a, b| a.kind == b.kind && a.diagnostic.source == b.diagnostic.source && a.diagnostic.span == b.diagnostic.span);
    for p in &mut out {
        p.diagnostic.stamp(&c.sources);
    }
    out
}

fn var_name(e: &Expr) -> Option<&str> {
    match &e.kind {
        ExprKind::Var(p) if p.qual.is_empty() => Some(p.name.as_str()),
        _ => None,
    }
}

fn pat_binds(p: &Pat, name: &str) -> bool {
    p.binders().iter().any(|(_, n)| n == name)
}

/// Does `e` build a constructor cell (`Ctor(...)`, `Struct { ... }`)?
fn builds_cell(e: &Expr) -> bool {
    let mut found = false;
    visit_expr(e, &mut |x| match &x.kind {
        ExprKind::Call(callee, args) if matches!(callee.kind, ExprKind::Ctor(_)) && !args.is_empty() => found = true,
        ExprKind::StructLit { .. } => found = true,
        _ => {}
    });
    found
}

fn first_use(e: &Expr, name: &str) -> Option<Span> {
    let mut hit: Option<Span> = None;
    visit_expr(e, &mut |x| {
        if hit.is_none() && var_name(x) == Some(name) {
            hit = Some(x.span);
        }
    });
    hit
}

fn reuse_lost(source: SourceId, f: &FnDecl, out: &mut Vec<PerfDiag>) {
    let mut sites: Vec<(String, Span, Span)> = Vec::new();
    visit_block(&f.body, &mut |e| {
        let ExprKind::Match(scrut, arms) = &e.kind else { return };
        let Some(v) = var_name(scrut) else { return };
        for arm in arms {
            let ctor_pat = matches!(arm.pat.kind, PatKind::Ctor(_, ref ps) if !ps.is_empty()) || matches!(arm.pat.kind, PatKind::Struct(..));
            if !ctor_pat || pat_binds(&arm.pat, v) || !builds_cell(&arm.body) {
                continue;
            }
            let alias = arm.guard.as_ref().and_then(|g| first_use(g, v)).or_else(|| first_use(&arm.body, v));
            if let Some(span) = alias {
                sites.push((v.to_string(), span, scrut.span));
            }
        }
    });
    for (v, span, _scrut) in sites {
        out.push(PerfDiag::new(
            "reuse_lost",
            "W_PERF_REUSE_LOST",
            source,
            span,
            format!("this reference to `{v}` keeps the matched cell alive, so the constructor built in this arm cannot reuse `{v}`'s cell in place (Perceus reuse lost): the arm allocates a fresh cell."),
            "Use the fields the pattern binds instead of the whole value, or rebuild it from them (`Cons(h, t) => ... Cons(h, t) ...`).",
        ));
    }
}

/// The collection a statement updates in place, with the update's span.
fn in_place_update(s: &Stmt) -> Option<(&str, Span)> {
    let Stmt::Assign { target, value, span, .. } = s else { return None };
    if target.segs.iter().any(|seg| matches!(seg, PlaceSeg::Index(_))) {
        return Some((target.name.as_str(), *span));
    }
    if !target.segs.is_empty() {
        return None;
    }
    let ExprKind::Call(callee, args) = &value.kind else { return None };
    let updating = |name: &str| matches!(name, "push" | "insert" | "set" | "append" | "remove" | "pop");
    let receiver = match &callee.kind {
        ExprKind::Var(p) if updating(&p.name) => args.first().and_then(var_name),
        ExprKind::Field(b, m, _) if updating(m) => var_name(b),
        _ => None,
    };
    (receiver == Some(target.name.as_str())).then_some((target.name.as_str(), *span))
}

/// Every statement of `b`, in source order, including those of nested
/// blocks (`if`, `match` arms, lambdas, local functions).
fn each_stmt<'a>(b: &'a Block, f: &mut dyn FnMut(&'a Stmt)) {
    fn in_expr<'a>(e: &'a Expr, f: &mut dyn FnMut(&'a Stmt)) {
        crate::totality::for_each_child(e, &mut |c| match c {
            crate::totality::Child::Expr(x) => in_expr(x, f),
            crate::totality::Child::Block(x) => each_stmt(x, f),
        });
    }
    for s in &b.stmts {
        f(s);
        match s {
            Stmt::Let { value, .. } | Stmt::Var { value, .. } | Stmt::Expr(value) | Stmt::With { expr: value, .. } => in_expr(value, f),
            Stmt::Assign { target, value, .. } => {
                for seg in &target.segs {
                    if let PlaceSeg::Index(i) = seg {
                        in_expr(i, f);
                    }
                }
                in_expr(value, f);
            }
            Stmt::Fn(d) => each_stmt(&d.body, f),
        }
    }
    if let Some(t) = &b.tail {
        in_expr(t, f);
    }
}

/// Does evaluating `value` keep a second handle on the collection `x`:
/// `x` itself, a tuple, array, record, struct or constructor holding it, a
/// closure that captures it, or an `if`/`match`/block whose result can be
/// one of those (Fable rc2: struct fields and `if`/`match` bindings were
/// missed).
fn holds(value: &Expr, x: &str) -> bool {
    let tail = |b: &Block| b.tail.as_ref().is_some_and(|t| holds(t, x));
    match &value.kind {
        _ if var_name(value) == Some(x) => true,
        ExprKind::Array(xs) | ExprKind::Tuple(xs) => xs.iter().any(|e| holds(e, x)),
        ExprKind::Call(callee, args) if matches!(callee.kind, ExprKind::Ctor(_)) => args.iter().any(|e| holds(e, x)),
        ExprKind::Record(fs) => fs.iter().any(|f| holds(&f.value, x)),
        ExprKind::StructLit { base, fields, .. } => base.as_ref().is_some_and(|b| holds(b, x)) || fields.iter().any(|f| holds(&f.value, x)),
        ExprKind::Lambda(..) => first_use(value, x).is_some(),
        ExprKind::If(_, then, els) => tail(then) || els.as_ref().is_some_and(|e| holds(e, x)),
        ExprKind::Match(_, arms) => arms.iter().any(|a| holds(&a.body, x)),
        ExprKind::Block(b) => tail(b),
        _ => false,
    }
}

/// `x` stored into another collection (`push(ys, x)`, `ys.push(x)`), which
/// outlives the iteration.
fn stored_elsewhere(value: &Expr, x: &str) -> Option<Span> {
    let mut hit = None;
    visit_expr(value, &mut |e| {
        let ExprKind::Call(callee, args) = &e.kind else { return };
        let stored: Vec<&Expr> = match &callee.kind {
            ExprKind::Var(p) if matches!(p.name.as_str(), "push" | "insert" | "set" | "append") => args.iter().skip(1).collect(),
            ExprKind::Field(recv, m, _) if matches!(m.as_str(), "push" | "insert" | "set" | "append") && var_name(recv) != Some(x) => args.iter().collect(),
            _ => Vec::new(),
        };
        if let Some(a) = stored.into_iter().find(|a| var_name(a) == Some(x)) {
            hit.get_or_insert(a.span);
        }
    });
    hit
}

/// The reference that forces the in-place update of `x` at `update` to
/// copy (Astra A20 / Fable F-H10), in statement order: an alias bound
/// before the update and still used after it in the same iteration, or a
/// handle that outlives the iteration (assigned to another variable or
/// stored in another collection) anywhere in the loop. An alias that is
/// dead before the update, or created after it, costs nothing.
fn copy_forcing_alias(stmts: &[&Stmt], uses: &[(String, usize)], x: &str, update: Span) -> Option<Span> {
    // A later `let`/`var` of the same name shadows the alias from there on.
    let rebound = |name: &str, after: usize| {
        stmts
            .iter()
            .filter_map(|s| match s {
                Stmt::Let { pat, span, .. } if span.start > after && pat_binds(pat, name) => Some(span.end),
                Stmt::Var { name: n, span, .. } if span.start > after && n == name => Some(span.end),
                _ => None,
            })
            .min()
            .unwrap_or(usize::MAX)
    };
    let used_after_from = |names: &[String], from: usize| {
        uses.iter().any(|(n, at)| *at >= update.end && names.contains(n) && *at < rebound(n, from))
    };
    // Variables declared inside the iteration die with it, so assigning
    // one an alias only matters while it is still read after the update
    // (Astra rc2 #12: `scratch = xs` after `xs[0] = i`).
    let locals: BTreeSet<&str> = stmts
        .iter()
        .filter_map(|s| match s {
            Stmt::Var { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    for s in stmts {
        match s {
            Stmt::Let { pat, value, span, .. } if span.start < update.start && holds(value, x) => {
                let names: Vec<String> = pat.binders().into_iter().map(|(_, n)| n).collect();
                if used_after_from(&names, span.start) {
                    return Some(value.span);
                }
            }
            Stmt::Var { name, value, span, .. } if span.start < update.start && holds(value, x) => {
                if used_after_from(std::slice::from_ref(name), span.start) {
                    return Some(value.span);
                }
            }
            Stmt::Assign { target, value, span, .. } if target.name != x && holds(value, x) => {
                if !locals.contains(target.name.as_str()) || (span.start < update.start && used_after_from(std::slice::from_ref(&target.name), span.start)) {
                    return Some(value.span);
                }
            }
            _ => {}
        }
        let value = match s {
            Stmt::Let { value, .. } | Stmt::Var { value, .. } | Stmt::Assign { value, .. } | Stmt::Expr(value) | Stmt::With { expr: value, .. } => value,
            Stmt::Fn(_) => continue,
        };
        if let Some(at) = stored_elsewhere(value, x) {
            return Some(at);
        }
    }
    None
}

fn copy_in_loop(source: SourceId, file: &crate::span::SourceFile, body: &Block, out: &mut Vec<PerfDiag>) {
    let mut loops: Vec<&Block> = Vec::new();
    fn collect<'a>(b: &'a Block, loops: &mut Vec<&'a Block>) {
        let mut push = |e: &'a Expr| {
            if let ExprKind::For { body, .. } | ExprKind::While { body, .. } = &e.kind {
                loops.push(body);
            }
        };
        // `visit_block` hands out short-lived references; walk by hand.
        fn walk<'a>(e: &'a Expr, push: &mut dyn FnMut(&'a Expr)) {
            push(e);
            crate::totality::for_each_child(e, &mut |c| match c {
                crate::totality::Child::Expr(x) => walk(x, push),
                crate::totality::Child::Block(x) => walk_block(x, push),
            });
        }
        fn walk_block<'a>(b: &'a Block, push: &mut dyn FnMut(&'a Expr)) {
            for s in &b.stmts {
                match s {
                    Stmt::Let { value, .. } | Stmt::Var { value, .. } | Stmt::Assign { value, .. } | Stmt::Expr(value) | Stmt::With { expr: value, .. } => walk(value, push),
                    Stmt::Fn(f) => walk_block(&f.body, push),
                }
            }
            if let Some(t) = &b.tail {
                walk(t, push);
            }
        }
        walk_block(b, &mut push);
    }
    collect(body, &mut loops);
    let mut seen: BTreeSet<(String, usize)> = BTreeSet::new();
    for lb in loops {
        let mut stmts: Vec<&Stmt> = Vec::new();
        each_stmt(lb, &mut |s| stmts.push(s));
        // Every read of a name in the iteration, by position.
        let mut uses: Vec<(String, usize)> = Vec::new();
        visit_block(lb, &mut |e| {
            if let Some(n) = var_name(e) {
                uses.push((n.to_string(), e.span.start));
            }
        });
        for s in &stmts {
            if let Stmt::Assign { target, .. } = s {
                uses.push((target.name.clone(), target.name_span.start));
            }
        }
        for s in &stmts {
            let Some((name, span)) = in_place_update(s) else { continue };
            let Some(alias) = copy_forcing_alias(&stmts, &uses, name, span) else { continue };
            if !seen.insert((name.to_string(), span.start)) {
                continue;
            }
            let at = file.line_col(alias.start);
            out.push(PerfDiag::new(
                "copy_in_loop",
                "W_PERF_COPY_IN_LOOP",
                source,
                span,
                format!(
                    "`{name}` is updated in place inside a loop while another reference to it (`{}` at line {}, column {}) is still alive, so every iteration copies the whole collection (copy-on-write).",
                    file.slice(alias), at.line, at.col
                ),
                "Read what you need from the collection before the update (or copy only the element you need), so the loop updates a unique collection in place.",
            ));
        }
    }
}

/// Recursive user functions the native back end cannot compile as loops
/// although the syntactic walk found nothing (Fable F-H10: mutual recursion
/// between `@fbip` functions with unique parameters, and the like): the
/// back end's own `@tco` check, run as if every user function asked for it.
fn backend_tco(c: &Checked, out: &mut Vec<PerfDiag>) {
    if !c.ok() {
        return;
    }
    let Ok(mut program) = crate::lower::lower_program(c) else { return };
    let user = |src: u32| c.sources.files().iter().any(|f| f.id.0 == src && f.name != crate::driver::PRELUDE_NAME);
    for f in &mut program.functions {
        if user(f.source) {
            f.tco = true;
        }
    }
    let known: Vec<(SourceId, Span)> = out.iter().filter(|p| p.kind == "tco_broken").map(|p| (p.diagnostic.source, p.diagnostic.span)).collect();
    for e in crate::native::tco_check(&program) {
        let (Some(src), Some(span)) = (e.source, e.span) else { continue };
        let source = SourceId(src);
        if known.iter().any(|(s, k)| *s == source && span.start <= k.start && k.end <= span.end) {
            continue;
        }
        let message = e.message.replacen("is marked `@tco`, but", "is recursive, but the native back end finds that", 1);
        out.push(PerfDiag::new(
            "tco_broken",
            "W_PERF_TCO_BROKEN",
            source,
            span,
            message,
            "Make each recursive call the last thing the function does, and avoid unique (`@fbip`) parameters across a mutually recursive cycle, so the cycle compiles to a loop.",
        ));
    }
}

fn non_tail_handlers(c: &Checked, out: &mut Vec<PerfDiag>) {
    let Ok(p) = crate::lower::lower_program(c) else { return };
    let mut seen: BTreeSet<(u32, usize)> = BTreeSet::new();
    for f in &p.functions {
        let mut work: Vec<&IrExpr> = vec![&f.body];
        while let Some(e) = work.pop() {
            match e {
                IrExpr::Let { rhs, body, .. } => {
                    let mut r = rhs;
                    loop {
                        match r {
                            IrRhs::Handle(h) => {
                                for cl in &h.clauses {
                                    if !matches!(cl.resume, ResumeKind::Once | ResumeKind::Many) {
                                        continue;
                                    }
                                    let cf = &p.functions[cl.handler.func.index()];
                                    if c.sources.files().get(cf.source as usize).is_none() || !seen.insert((cf.source, cf.span.start)) {
                                        continue;
                                    }
                                    let effect = &p.effects[h.effect.index()];
                                    let op = effect.ops.get(cl.op as usize).map(|o| o.name.as_str()).unwrap_or("?");
                                    let (shape, what) = if cl.resume == ResumeKind::Many { ("Many", "multi-shot") } else { ("Once", "one-shot") };
                                    out.push(PerfDiag::new(
                                        "non_tail_handler",
                                        "W_PERF_NON_TAIL_HANDLER",
                                        SourceId(cf.source),
                                        cf.span,
                                        format!("the `{}.{}` clause captures its continuation ({} `{}`), so every `{}` allocates a continuation; a clause that resumes as its last action runs as a direct call with no allocation (`Tail`).", effect.name, op, what, shape, op),
                                        "If the clause can resume once as its final action, declare the operation without `ctl`/`multi` and end the clause with `resume(...)`.",
                                    ));
                                }
                            }
                            IrRhs::Expr(inner) | IrRhs::Loop { body: inner, .. } => work.push(inner),
                            _ => {}
                        }
                        match r {
                            IrRhs::Mask { body, .. } | IrRhs::Dup { body, .. } => r = body,
                            _ => break,
                        }
                    }
                    work.push(body);
                }
                IrExpr::Switch { arms, default, .. } => {
                    work.extend(arms.iter().map(|a| &a.body));
                    if let Some(d) = default {
                        work.push(d);
                    }
                }
                _ => {}
            }
        }
    }
    let _ = c;
}

/// `ker check --perf --json`: the advisories as a protocol-v2 document.
pub fn perf_json(c: &Checked, diags: &[PerfDiag]) -> Json {
    let mut counts: Vec<(&str, i64)> = ["reuse_lost", "copy_in_loop", "tco_broken", "non_tail_handler"].iter().map(|k| (*k, 0)).collect();
    for d in diags {
        if let Some(e) = counts.iter_mut().find(|(k, _)| *k == d.kind) {
            e.1 += 1;
        }
    }
    let mut by_kind = Json::obj();
    for (k, n) in counts {
        by_kind = by_kind.with(k, n);
    }
    Json::obj()
        .with("schema_version", 1i64)
        .with("protocol", crate::json::PROTOCOL_VERSION)
        .with("tool", "ker check --perf")
        .with("file", c.sources.get(c.entry).name.as_str())
        .with("ok", c.ok())
        .with("advisory_count", diags.len() as i64)
        .with("by_kind", by_kind)
        .with("advisories", Json::Array(diags.iter().map(|d| d.to_json(c)).collect()))
}
