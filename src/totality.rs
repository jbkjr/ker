//! Conservative totality analysis (rule D1).
//!
//! A recursive function is total only if it is self-recursive and some fixed
//! parameter position receives a strict structural subterm (a variable bound
//! under a constructor pattern of that parameter) at every recursive call,
//! or if it carries a `decreases` measure (checked at run time on every
//! direct recursive call). Mutual recursion is always given `Div`, and so is
//! a function that refers to itself other than by calling it directly (a
//! first-class use such as `let f = a;` escapes both arguments: no argument
//! position and no run-time measure check sees the call). With a measure, a
//! recursive call from inside a local `fn` is not checked either, so it also
//! needs `Div`. Rules D2 (matching on negatively recursive types) and D3
//! (handling self-referential effects) live in the type checker because
//! they need types.

use std::collections::HashMap;

use crate::ast::*;
use crate::resolve::{DefId, DefKind, LocalId, Res, Resolved, TraitId, ValueRef};
use crate::span::{SourceId, Span};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DivKey {
    Def(DefId),
    Local(NodeId),
}

#[derive(Clone, Debug)]
pub struct DivReason {
    pub source: SourceId,
    pub span: Span,
    pub message: String,
    /// The reason is a `while` loop (no measure can be attached to it).
    pub while_loop: bool,
}

pub fn analyze(r: &Resolved) -> HashMap<DivKey, DivReason> {
    let mut out = HashMap::new();
    for d in &r.defs {
        if !matches!(d.kind, DefKind::Fn | DefKind::ImplMethod) {
            continue;
        }
        let Some(f) = r.fn_decl(d.id) else { continue };
        // Trait dispatch counts as a call of the selected impl method
        // (review S3): once type checking has found the dispatch edges, the
        // driver runs this analysis again over the augmented graph.
        let g = r.graph_with_dispatch();
        let scc: Vec<DefId> = g.scc(d.id).iter().copied().filter(|x| matches!(r.def(*x).kind, DefKind::Fn | DefKind::ImplMethod)).collect();
        if scc.len() > 1 {
            if let Some((span, why)) = mutual_non_structural(r, &scc, d.id) {
                let others: Vec<String> = scc.iter().filter(|x| **x != d.id).map(|x| format!("`{}`", r.def(*x).name)).collect();
                let message = match why {
                    NonTotal::NotStructural => format!("`{}` is mutually recursive with {}, and I can't find an argument that gets structurally smaller on every call around the cycle, so it might run forever.", f.name, others.join(", ")),
                    other => non_total_message(&f.name, other),
                };
                out.insert(DivKey::Def(d.id), DivReason { source: d.source, span, message, while_loop: false });
            }
        } else if g.deps(d.id).contains(&d.id) {
            let target = Target::Def(d.id);
            if let Some((span, why)) = non_structural(r, f, target) {
                out.insert(DivKey::Def(d.id), DivReason { source: d.source, span, message: non_total_message(&f.name, why), while_loop: false });
            }
        }
        // A `while` loop has no structural bound (a finite `for` over a
        // built-in collection does).
        if let std::collections::hash_map::Entry::Vacant(slot) = out.entry(DivKey::Def(d.id)) {
            let mut w = None;
            visit_block(&f.body, &mut |e| {
                if w.is_none() && matches!(e.kind, ExprKind::While { .. }) {
                    w = Some(e.span);
                }
            });
            if let Some(span) = w {
                slot.insert(DivReason { source: d.source, span, message: format!("`{}` contains a `while` loop, which might run forever.", f.name), while_loop: true });
            }
        }
        // Local functions inside this definition.
        collect_local(r, d.source, &f.body, &mut out);
        for c in &f.contracts {
            collect_local_expr(r, d.source, &c.expr, &mut out);
        }
    }
    for d in &r.defs {
        let item = r.item(d.id);
        match (&item.kind, d.kind) {
            (ItemKind::Let(l), DefKind::Let) => collect_local_expr(r, d.source, &l.value, &mut out),
            (ItemKind::Test(t), _) => collect_local(r, d.source, &t.body, &mut out),
            (ItemKind::Prop(p), _) => collect_local(r, d.source, &p.body, &mut out),
            (ItemKind::Trait(t), DefKind::Trait) => {
                for body in t.methods.iter().filter_map(|m| m.default_body.as_ref()) {
                    collect_local(r, d.source, body, &mut out);
                }
            }
            _ => {}
        }
    }
    out
}

#[derive(Clone, Copy)]
enum Target<'a> {
    Def(DefId),
    Local(NodeId),
    Default(&'a crate::infer::Typed, TraitId, u32),
}

impl Target<'_> {
    /// `e` names the target: directly, or as a trait method (or operator)
    /// whose selected impl method is the target.
    fn matches(self, r: &Resolved, e: &Expr) -> bool {
        if let Target::Def(d) = self {
            if r.dispatch_uses.get(&e.id).is_some_and(|u| u.direct == Some(d)) {
                return true;
            }
        }
        if let Target::Default(typed, tr, i) = self {
            return typed.insts.get(&e.id).is_some_and(|inst| inst.target == crate::infer::Target::Value(ValueRef::Method(tr, i)))
                && r.dispatch_uses.get(&e.id).is_none_or(|u| u.direct.is_none());
        }
        match (self, r.res.get(&e.id)) {
            (Target::Def(d), Some(Res::Value(ValueRef::Def(x)))) => d == *x,
            (Target::Local(b), Some(Res::Local(LocalId(x)))) => b == *x,
            _ => false,
        }
    }
}

/// Analyse every local `fn` declared anywhere in `b` (review F4: one linear
/// walk; each block is entered exactly once).
fn collect_local(r: &Resolved, source: SourceId, b: &Block, out: &mut HashMap<DivKey, DivReason>) {
    for s in &b.stmts {
        match s {
            Stmt::Fn(f) => {
                if refers_to(r, &f.body, Target::Local(f.id)) {
                    if let Some((span, why)) = non_structural(r, f, Target::Local(f.id)) {
                        out.insert(DivKey::Local(f.id), DivReason { source, span, message: non_total_message(&f.name, why), while_loop: false });
                    }
                }
                for c in &f.contracts {
                    collect_local_expr(r, source, &c.expr, out);
                }
                collect_local(r, source, &f.body, out);
            }
            Stmt::Let { value, .. } | Stmt::Var { value, .. } => collect_local_expr(r, source, value, out),
            Stmt::Assign { target, value, .. } => {
                for seg in &target.segs {
                    if let PlaceSeg::Index(i) = seg {
                        collect_local_expr(r, source, i, out);
                    }
                }
                collect_local_expr(r, source, value, out);
            }
            Stmt::With { expr, .. } => collect_local_expr(r, source, expr, out),
            Stmt::Expr(e) => collect_local_expr(r, source, e, out),
        }
    }
    if let Some(t) = &b.tail {
        collect_local_expr(r, source, t, out);
    }
}

fn collect_local_expr(r: &Resolved, source: SourceId, e: &Expr, out: &mut HashMap<DivKey, DivReason>) {
    for_each_child(e, &mut |c| match c {
        Child::Expr(x) => collect_local_expr(r, source, x, out),
        Child::Block(b) => collect_local(r, source, b, out),
    });
}

/// A direct sub-expression or sub-block of an expression.
pub enum Child<'a> {
    Expr(&'a Expr),
    Block(&'a Block),
}

/// Call `f` on each direct child of `e`, in evaluation order (blocks are not
/// entered: the caller decides how to treat their statements).
pub fn for_each_child<'a>(e: &'a Expr, f: &mut dyn FnMut(Child<'a>)) {
    match &e.kind {
        ExprKind::Call(c, args) => {
            f(Child::Expr(c));
            args.iter().for_each(|a| f(Child::Expr(a)));
        }
        ExprKind::Field(b, _, _) => f(Child::Expr(b)),
        ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) => {
            f(Child::Expr(a));
            f(Child::Expr(b));
        }
        ExprKind::Unary(_, x) | ExprKind::Assert(x) | ExprKind::Ascribe(x, _) => f(Child::Expr(x)),
        ExprKind::Lambda(_, b) | ExprKind::Block(b) => f(Child::Block(b)),
        ExprKind::If(c, t, e2) => {
            f(Child::Expr(c));
            f(Child::Block(t));
            if let Some(e2) = e2 {
                f(Child::Expr(e2));
            }
        }
        ExprKind::Match(s, arms) => {
            f(Child::Expr(s));
            for a in arms {
                if let Some(g) = &a.guard {
                    f(Child::Expr(g));
                }
                f(Child::Expr(&a.body));
            }
        }
        ExprKind::Handle(b, h) => {
            f(Child::Expr(b));
            if let Some((_, _, i)) = &h.state {
                f(Child::Expr(i));
            }
            if let Some((_, rb)) = &h.ret {
                f(Child::Expr(rb));
            }
            for c in &h.clauses {
                f(Child::Expr(&c.body));
            }
            if let Some(fin) = &h.finally {
                f(Child::Expr(&fin.body));
            }
        }
        ExprKind::Record(fs) => fs.iter().for_each(|x| f(Child::Expr(&x.value))),
        ExprKind::RecordUpdate(b, fs) => {
            f(Child::Expr(b));
            fs.iter().for_each(|x| f(Child::Expr(&x.value)));
        }
        ExprKind::Array(xs) | ExprKind::Tuple(xs) | ExprKind::Resume(xs) => xs.iter().for_each(|x| f(Child::Expr(x))),
        ExprKind::Interp(parts) => parts.iter().for_each(|p| {
            if let InterpPart::Expr { expr: x, .. } = p {
                f(Child::Expr(x))
            }
        }),
        ExprKind::For { iter, body, .. } => {
            f(Child::Expr(iter));
            f(Child::Block(body));
        }
        ExprKind::While { cond, body } => {
            f(Child::Expr(cond));
            f(Child::Block(body));
        }
        ExprKind::Return(Some(x)) | ExprKind::Try(x) => f(Child::Expr(x)),
        ExprKind::Dict(entries) => {
            for (k, v) in entries {
                f(Child::Expr(k));
                f(Child::Expr(v));
            }
        }
        ExprKind::StructLit { base, fields, .. } => {
            if let Some(b) = base {
                f(Child::Expr(b));
            }
            fields.iter().for_each(|x| f(Child::Expr(&x.value)));
        }
        _ => {}
    }
}

/// Pre-order visit of every expression (not descending into nested blocks'
/// statements' local fn bodies separately).
pub fn visit_expr(e: &Expr, f: &mut dyn FnMut(&Expr)) {
    f(e);
    match &e.kind {
        ExprKind::Call(c, args) => {
            visit_expr(c, f);
            args.iter().for_each(|a| visit_expr(a, f));
        }
        ExprKind::Field(b, _, _) => visit_expr(b, f),
        ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) => {
            visit_expr(a, f);
            visit_expr(b, f);
        }
        ExprKind::Unary(_, x) | ExprKind::Assert(x) | ExprKind::Ascribe(x, _) => visit_expr(x, f),
        ExprKind::Lambda(_, b) | ExprKind::Block(b) => visit_block(b, f),
        ExprKind::If(c, t, e2) => {
            visit_expr(c, f);
            visit_block(t, f);
            if let Some(e2) = e2 {
                visit_expr(e2, f);
            }
        }
        ExprKind::Match(s, arms) => {
            visit_expr(s, f);
            for a in arms {
                if let Some(g) = &a.guard {
                    visit_expr(g, f);
                }
                visit_expr(&a.body, f);
            }
        }
        ExprKind::Handle(b, h) => {
            visit_expr(b, f);
            if let Some((_, _, i)) = &h.state {
                visit_expr(i, f);
            }
            if let Some((_, rb)) = &h.ret {
                visit_expr(rb, f);
            }
            for c in &h.clauses {
                visit_expr(&c.body, f);
            }
            if let Some(fin) = &h.finally {
                visit_expr(&fin.body, f);
            }
        }
        ExprKind::Record(fs) => fs.iter().for_each(|x| visit_expr(&x.value, f)),
        ExprKind::RecordUpdate(b, fs) => {
            visit_expr(b, f);
            fs.iter().for_each(|x| visit_expr(&x.value, f));
        }
        ExprKind::Array(xs) | ExprKind::Tuple(xs) | ExprKind::Resume(xs) => xs.iter().for_each(|x| visit_expr(x, f)),
        ExprKind::Interp(parts) => parts.iter().for_each(|p| {
            if let InterpPart::Expr { expr: x, .. } = p {
                visit_expr(x, f)
            }
        }),
        ExprKind::For { iter, body, .. } => {
            visit_expr(iter, f);
            visit_block(body, f);
        }
        ExprKind::While { cond, body } => {
            visit_expr(cond, f);
            visit_block(body, f);
        }
        ExprKind::Return(Some(x)) | ExprKind::Try(x) => visit_expr(x, f),
        ExprKind::Dict(entries) => {
            for (k, v) in entries {
                visit_expr(k, f);
                visit_expr(v, f);
            }
        }
        ExprKind::StructLit { base, fields, .. } => {
            if let Some(b) = base {
                visit_expr(b, f);
            }
            fields.iter().for_each(|x| visit_expr(&x.value, f));
        }
        _ => {}
    }
}

pub fn visit_block(b: &Block, f: &mut dyn FnMut(&Expr)) {
    for s in &b.stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::Var { value, .. } => visit_expr(value, f),
            Stmt::Assign { target, value, .. } => {
                for seg in &target.segs {
                    if let PlaceSeg::Index(i) = seg {
                        visit_expr(i, f);
                    }
                }
                visit_expr(value, f);
            }
            Stmt::With { expr, .. } => visit_expr(expr, f),
            Stmt::Fn(fd) => {
                for c in &fd.contracts {
                    visit_expr(&c.expr, f);
                }
                visit_block(&fd.body, f);
            }
            Stmt::Expr(e) => visit_expr(e, f),
        }
    }
    if let Some(t) = &b.tail {
        visit_expr(t, f);
    }
}

fn refers_to(r: &Resolved, b: &Block, t: Target<'_>) -> bool {
    let mut found = false;
    visit_block(b, &mut |e| {
        if matches!(e.kind, ExprKind::Var(_)) && t.matches(r, e) {
            found = true;
        }
    });
    found
}

/// Binder → (parameter index, strict subterm?).
type SubEnv = HashMap<NodeId, (usize, bool)>;

struct Call {
    args: Vec<Option<(usize, bool)>>,
    span: Span,
    /// Made through trait dispatch rather than by name.
    dispatched: bool,
    /// Inside the body (or contracts) of a nested local `fn`.
    in_local_fn: bool,
}

/// Why a recursive function is not known to terminate.
#[derive(Clone, Copy)]
enum NonTotal {
    /// No argument position shrinks structurally at every call.
    NotStructural,
    /// The function is used as a first-class value.
    FirstClass,
    /// A measured function is called from a nested local `fn`.
    UncheckedCall,
    /// The function reaches itself through trait dispatch inside another
    /// function (a generic callee's bound, or another impl's bound).
    ViaDispatch,
    /// A measured function calls itself through trait dispatch, where its
    /// `decreases` measure is not checked.
    UncheckedDispatch,
}

fn non_total_message(name: &str, why: NonTotal) -> String {
    match why {
        NonTotal::NotStructural => format!("`{}` calls itself here, but I can't see an argument that gets structurally smaller, so it might run forever.", name),
        NonTotal::FirstClass => format!("`{}` uses itself as a value here (not a direct call), so neither a shrinking argument nor a `decreases` measure can account for the calls made through it; it might run forever.", name),
        NonTotal::UncheckedCall => format!("`{}` calls itself here from inside a local `fn`, where its `decreases` measure is not checked, so it might run forever.", name),
        NonTotal::ViaDispatch => format!("`{}` can reach itself here through trait dispatch inside another function, so I can't see an argument that gets structurally smaller; it might run forever.", name),
        NonTotal::UncheckedDispatch => format!("`{}` calls itself here through trait dispatch, where its `decreases` measure is not checked, so it might run forever.", name),
    }
}

/// Defaults share a trait DefId, so a trait-level SCC cannot tell a
/// sibling call from recursion. Follow the typed method references after
/// dispatch, keeping explicit overrides separate from inherited bodies.
pub(crate) fn default_divergence(
    r: &Resolved,
    typed: &crate::infer::Typed,
    tr: TraitId,
    i: u32,
    method: &OpSig,
) -> Option<(Span, String)> {
    let body = method.default_body.as_ref()?;
    let target = Target::Default(typed, tr, i);
    let mut recursive = false;
    let mut seen = std::collections::HashSet::new();
    let mut pending = vec![(body, None)];
    while let Some((block, via)) = pending.pop() {
        let mut failure = None;
        visit_block(block, &mut |e| {
            if via.is_none() && matches!(e.kind, ExprKind::While { .. }) {
                failure = Some((e.span, format!("`{}` contains a `while` loop, which might run forever.", method.name)));
                return;
            }
            if target.matches(r, e) {
                if let Some(span) = via {
                    failure = Some((span, non_total_message(&method.name, NonTotal::ViaDispatch)));
                } else {
                    recursive = true;
                }
                return;
            }
            let Some(crate::infer::Target::Value(v)) = typed.insts.get(&e.id).map(|inst| inst.target) else { return };
            let v = r.dispatch_uses.get(&e.id).and_then(|u| u.direct).map(ValueRef::Def).unwrap_or(v);
            if !seen.insert(v) {
                return;
            }
            let next = match v {
                ValueRef::Def(d) => r.fn_decl(d).map(|f| &f.body),
                ValueRef::Method(t, j) => r.trait_(t).methods.get(j as usize).and_then(|m| m.default_body.as_ref()),
                _ => None,
            };
            if let Some(b) = next {
                pending.push((b, via.or(Some(e.span))));
            }
        });
        if failure.is_some() {
            return failure;
        }
    }
    if !recursive {
        return None;
    }
    let params = r.default_params.get(&(tr, i)).map(Vec::as_slice).unwrap_or_default();
    let (span, why) = non_structural_body(r, target, body, params.iter().copied(), method.span, false)?;
    Some((span, non_total_message(&method.name, why)))
}

/// `None` when recursion is structural or justified by `decreases`;
/// otherwise the span of an offending recursive reference and why.
fn non_structural(r: &Resolved, f: &FnDecl, target: Target<'_>) -> Option<(Span, NonTotal)> {
    let measured = f.contracts.iter().any(|c| c.kind == ContractKind::Decreases);
    non_structural_body(r, target, &f.body, f.params.iter().map(|p| p.id), f.name_span, measured)
}

fn non_structural_body(r: &Resolved, target: Target<'_>, body: &Block, params: impl ExactSizeIterator<Item = NodeId>, name_span: Span, measured: bool) -> Option<(Span, NonTotal)> {
    let arity = params.len();
    let mut env = SubEnv::new();
    for (i, id) in params.enumerate() {
        env.insert(id, (i, false));
    }
    let mut calls = Vec::new();
    let mut bad = None;
    let mut indirect = None;
    let mut w = Walk { r, t: target, calls: &mut calls, bad: &mut bad, indirect: &mut indirect, in_local_fn: false };
    w.block(body, &env);
    if let Some(span) = bad {
        // A first-class reference: neither structure nor a measure can
        // account for the calls made through it.
        return Some((span, NonTotal::FirstClass));
    }
    if let Some(span) = indirect {
        return Some((span, NonTotal::ViaDispatch));
    }
    if measured {
        // The measure is checked at every direct recursive call except
        // those made from a nested local `fn` or through trait dispatch
        // (the measure check is compiled into direct calls only).
        if let Some(c) = calls.iter().find(|c| c.in_local_fn) {
            return Some((c.span, NonTotal::UncheckedCall));
        }
        return calls.iter().find(|c| c.dispatched).map(|c| (c.span, NonTotal::UncheckedDispatch));
    }
    if calls.is_empty() {
        // The function is recursive (the caller saw the edge), but no
        // recursive call was collected: fail closed rather than call it
        // structural.
        return Some((name_span, NonTotal::NotStructural));
    }
    for i in 0..arity {
        if calls.iter().all(|c| c.args.get(i).copied().flatten() == Some((i, true))) {
            return None;
        }
    }
    calls.first().map(|c| (c.span, NonTotal::NotStructural))
}

/// Mutual structural recursion (D1 over a recursive group): `None` when
/// some choice of one parameter per member shrinks structurally on every
/// call between members (`even(n)`/`odd(n)` on `Nat`), otherwise the span
/// of an offending call and why. Run-time measures are checked on direct
/// self-calls only, so they don't justify mutual recursion.
fn mutual_non_structural(r: &Resolved, scc: &[DefId], at: DefId) -> Option<(Span, NonTotal)> {
    let mut calls: Vec<(usize, usize, Call)> = Vec::new();
    let mut arity: Vec<usize> = Vec::new();
    for (fi, f) in scc.iter().enumerate() {
        let fd = r.fn_decl(*f)?;
        arity.push(fd.params.len());
        if fd.contracts.iter().any(|c| c.kind == ContractKind::Decreases) {
            return Some((fd.name_span, NonTotal::NotStructural));
        }
        let mut env = SubEnv::new();
        for (i, p) in fd.params.iter().enumerate() {
            env.insert(p.id, (i, false));
        }
        for (gi, g) in scc.iter().enumerate() {
            let mut cs = Vec::new();
            let mut bad = None;
            let mut indirect = None;
            let mut w = Walk { r, t: Target::Def(*g), calls: &mut cs, bad: &mut bad, indirect: &mut indirect, in_local_fn: false };
            w.block(&fd.body, &env);
            if *f == at {
                if let Some(span) = bad {
                    return Some((span, NonTotal::FirstClass));
                }
                if let Some(span) = indirect {
                    return Some((span, NonTotal::ViaDispatch));
                }
            } else if bad.is_some() || indirect.is_some() {
                return Some((r.fn_decl(at)?.name_span, NonTotal::NotStructural));
            }
            calls.extend(cs.into_iter().map(|c| (fi, gi, c)));
        }
    }
    // Every member of a recursive group calls into the group. If the walk
    // collected no call out of some member, an edge was not seen: fail
    // closed instead of accepting the (vacuous) assignment search.
    for (fi, f) in scc.iter().enumerate() {
        if !calls.iter().any(|(from, _, _)| *from == fi) {
            let span = r.fn_decl(*f).map(|fd| fd.name_span).unwrap_or(r.def(*f).span);
            let span = if *f == at { span } else { r.fn_decl(at)?.name_span };
            return Some((span, NonTotal::NotStructural));
        }
    }
    // Search the assignments (bounded).
    let total: usize = arity.iter().try_fold(1usize, |acc, n| acc.checked_mul(*n)).unwrap_or(usize::MAX);
    if total == 0 || total > 65_536 {
        return calls.first().map(|(_, _, c)| (c.span, NonTotal::NotStructural));
    }
    let mut choice = vec![0usize; scc.len()];
    for k in 0..total {
        let mut rest = k;
        for (i, n) in arity.iter().enumerate() {
            choice[i] = rest % n;
            rest /= n;
        }
        if calls.iter().all(|(fi, gi, c)| c.args.get(choice[*gi]).copied().flatten() == Some((choice[*fi], true))) {
            return None;
        }
    }
    let first = calls.iter().find(|(fi, _, _)| scc[*fi] == at).or(calls.first());
    first.map(|(_, _, c)| (c.span, NonTotal::NotStructural))
}

fn arg_info(r: &Resolved, e: &Expr, env: &SubEnv) -> Option<(usize, bool)> {
    if let (ExprKind::Var(_), Some(Res::Local(LocalId(b)))) = (&e.kind, r.res.get(&e.id)) {
        return env.get(b).copied();
    }
    None
}

struct Walk<'a, 'r> {
    r: &'r Resolved,
    t: Target<'r>,
    calls: &'a mut Vec<Call>,
    bad: &'a mut Option<Span>,
    /// A use that may reach the target through dispatch inside another
    /// function.
    indirect: &'a mut Option<Span>,
    in_local_fn: bool,
}

impl Walk<'_, '_> {
    fn block(&mut self, b: &Block, env: &SubEnv) {
        let r = self.r;
        let mut env = env.clone();
        for s in &b.stmts {
            match s {
                Stmt::Let { pat, value, .. } => {
                    self.expr(value, &env);
                    if let Some(info) = arg_info(r, value, &env) {
                        bind_pattern(pat, info, &mut env);
                    }
                }
                Stmt::With { expr, .. } => self.expr(expr, &env),
                Stmt::Var { value, .. } => self.expr(value, &env),
                Stmt::Assign { target, value, .. } => {
                    for seg in &target.segs {
                        if let PlaceSeg::Index(i) = seg {
                            self.expr(i, &env);
                        }
                    }
                    self.expr(value, &env);
                }
                Stmt::Fn(fd) => {
                    let outer = std::mem::replace(&mut self.in_local_fn, true);
                    for c in &fd.contracts {
                        self.expr(&c.expr, &env);
                    }
                    self.block(&fd.body, &env);
                    self.in_local_fn = outer;
                }
                Stmt::Expr(e) => self.expr(e, &env),
            }
        }
        if let Some(tail) = &b.tail {
            self.expr(tail, &env);
        }
    }

    fn expr(&mut self, e: &Expr, env: &SubEnv) {
        let r = self.r;
        let t = self.t;
        if let Some((callee, mut args)) = e.resolved_call_parts(r) {
            if t.matches(r, callee) {
                // A method dot-call passes the receiver as parameter zero.
                if let ExprKind::Field(base, _, _) = &callee.kind {
                    args.insert(0, base);
                }
                let dispatched = !matches!(r.res.get(&callee.id), Some(Res::Value(ValueRef::Def(_)) | Res::Local(_)));
                self.calls.push(Call { args: args.iter().map(|a| arg_info(r, a, env)).collect(), span: e.span, dispatched, in_local_fn: self.in_local_fn });
                for a in args {
                    self.expr(a, env);
                }
                return;
            }
        }
        if let Target::Def(d) = t {
            // An operator whose selected impl method is the target is a
            // direct call of it with the operands as arguments (review S3).
            let operands: Option<Vec<&Expr>> = match &e.kind {
                ExprKind::Binary(op, a, b) if *op != BinOp::Pipe => Some(vec![&**a, &**b]),
                ExprKind::Unary(_, x) => Some(vec![&**x]),
                _ => None,
            };
            if let Some(ops) = operands.filter(|_| t.matches(r, e)) {
                self.calls.push(Call { args: ops.iter().map(|a| arg_info(r, a, env)).collect(), span: e.span, dispatched: true, in_local_fn: self.in_local_fn });
                for a in ops {
                    self.expr(a, env);
                }
                return;
            }
            if r.dispatches_to(e.id, d) && !t.matches(r, e) && self.indirect.is_none() {
                *self.indirect = Some(e.span);
            }
        }
        match &e.kind {
            ExprKind::Var(_) if t.matches(r, e) => {
                if self.bad.is_none() {
                    *self.bad = Some(e.span);
                }
            }
            ExprKind::Match(s, arms) => {
                self.expr(s, env);
                for a in arms {
                    let mut env2 = env.clone();
                    match (&s.kind, &a.pat.kind) {
                        (ExprKind::Tuple(items), PatKind::Tuple(pats)) if items.len() == pats.len() => {
                            for (it, p) in items.iter().zip(pats) {
                                if let Some(info) = arg_info(r, it, env) {
                                    bind_pattern(p, info, &mut env2);
                                }
                            }
                        }
                        _ => {
                            if let Some(info) = arg_info(r, s, env) {
                                bind_pattern(&a.pat, info, &mut env2);
                            }
                        }
                    }
                    if let Some(g) = &a.guard {
                        self.expr(g, &env2);
                    }
                    self.expr(&a.body, &env2);
                }
            }
            ExprKind::Lambda(_, b) | ExprKind::Block(b) => self.block(b, env),
            ExprKind::If(c, then, els) => {
                self.expr(c, env);
                self.block(then, env);
                if let Some(x) = els {
                    self.expr(x, env);
                }
            }
            _ => {
                // Every other expression: its direct children, through the
                // shared visitor (which also walks `finally` clauses).
                for_each_child(e, &mut |c| match c {
                    Child::Expr(x) => self.expr(x, env),
                    Child::Block(b) => self.block(b, env),
                });
            }
        }
    }
}

fn bind_pattern(p: &Pat, (idx, strict): (usize, bool), env: &mut SubEnv) {
    match &p.kind {
        PatKind::Var(_) => {
            env.insert(p.id, (idx, strict));
        }
        PatKind::As(_, inner) => {
            env.insert(p.id, (idx, strict));
            bind_pattern(inner, (idx, strict), env);
        }
        PatKind::Ctor(_, args) => {
            for a in args {
                for (b, _) in a.binders() {
                    env.insert(b, (idx, true));
                }
            }
        }
        // `Node { tail }` / `Node { tail = t, .. }`: every field binder is a
        // strict subterm, like a positional constructor's.
        PatKind::Struct(..) => {
            for (b, _) in p.binders() {
                env.insert(b, (idx, true));
            }
        }
        _ => {}
    }
}
