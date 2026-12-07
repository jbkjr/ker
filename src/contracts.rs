//! Static contract analysis: a small interval/constant abstract interpreter.
//!
//! Every `requires`/`ensures` gets a [`ContractStatus`]:
//! * `Proved`: always true under the function's preconditions; erased.
//! * `RuntimeCheck`: unknown statically; checked at run time.
//! * `FailedStatic`: provably false; reported as an error.
//!
//! Call sites are checked too: a call whose constant arguments violate the
//! callee's `requires` is an error at the call (the caller is to blame).

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::infer::Typed;
use crate::resolve::{DefId, DefKind, LocalId, Res, Resolved, ValueRef};
use crate::span::{SourceId, SourceMap, Span};
use crate::totality::Child;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractStatus {
    Proved,
    RuntimeCheck,
    FailedStatic,
}

impl ContractStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            ContractStatus::Proved => "proved",
            ContractStatus::RuntimeCheck => "runtime-check",
            ContractStatus::FailedStatic => "failed-static",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ContractReport {
    pub def: DefId,
    pub fn_name: String,
    /// Index into the function's `contracts`.
    pub index: usize,
    pub kind: ContractKind,
    pub source: SourceId,
    pub span: Span,
    pub status: ContractStatus,
    pub detail: String,
}

/// Closed interval over i64; `None` is unbounded.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Iv {
    lo: Option<i64>,
    hi: Option<i64>,
}

impl Iv {
    const TOP: Iv = Iv { lo: None, hi: None };
    fn konst(n: i64) -> Iv {
        Iv { lo: Some(n), hi: Some(n) }
    }
    fn is_empty(&self) -> bool {
        matches!((self.lo, self.hi), (Some(l), Some(h)) if l > h)
    }
    fn join(self, o: Iv) -> Iv {
        Iv {
            lo: match (self.lo, o.lo) {
                (Some(a), Some(b)) => Some(a.min(b)),
                _ => None,
            },
            hi: match (self.hi, o.hi) {
                (Some(a), Some(b)) => Some(a.max(b)),
                _ => None,
            },
        }
    }
    fn meet(self, o: Iv) -> Iv {
        Iv {
            lo: match (self.lo, o.lo) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, None) => a,
                (None, b) => b,
            },
            hi: match (self.hi, o.hi) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, None) => a,
                (None, b) => b,
            },
        }
    }
    fn add(self, o: Iv) -> Iv {
        Iv { lo: opt2(self.lo, o.lo, i64::checked_add), hi: opt2(self.hi, o.hi, i64::checked_add) }
    }
    fn neg(self) -> Iv {
        Iv { lo: self.hi.and_then(i64::checked_neg), hi: self.lo.and_then(i64::checked_neg) }
    }
    fn sub(self, o: Iv) -> Iv {
        self.add(o.neg())
    }
    fn mul(self, o: Iv) -> Iv {
        match (self.lo, self.hi, o.lo, o.hi) {
            (Some(a), Some(b), Some(c), Some(d)) => {
                let ps = [a.checked_mul(c), a.checked_mul(d), b.checked_mul(c), b.checked_mul(d)];
                if ps.iter().any(|p| p.is_none()) {
                    return Iv::TOP;
                }
                let ps: Vec<i64> = ps.iter().map(|p| p.unwrap()).collect();
                Iv { lo: ps.iter().min().copied(), hi: ps.iter().max().copied() }
            }
            _ => {
                // Sign reasoning for half-bounded intervals.
                let nonneg = |i: Iv| i.lo.map(|l| l >= 0).unwrap_or(false);
                if nonneg(self) && nonneg(o) {
                    Iv { lo: Some(0), hi: None }
                } else {
                    Iv::TOP
                }
            }
        }
    }
}

fn opt2(a: Option<i64>, b: Option<i64>, f: fn(i64, i64) -> Option<i64>) -> Option<i64> {
    match (a, b) {
        (Some(x), Some(y)) => f(x, y),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq)]
enum AV {
    Int(Iv),
    Bool(Option<bool>),
    Top,
}

impl AV {
    fn join(self, o: AV) -> AV {
        match (self, o) {
            (AV::Int(a), AV::Int(b)) => AV::Int(a.join(b)),
            (AV::Bool(a), AV::Bool(b)) => AV::Bool(if a == b { a } else { None }),
            _ => AV::Top,
        }
    }
    fn iv(&self) -> Iv {
        match self {
            AV::Int(i) => *i,
            _ => Iv::TOP,
        }
    }
}

/// Abstract values of locals, with an undo journal: a nested block, a
/// branch or a lambda body marks the journal and undoes its bindings and
/// refinements afterwards, instead of working on a clone of the whole map
/// (which made long functions quadratic to analyse).
#[derive(Clone, Debug, Default)]
struct Env {
    map: HashMap<NodeId, AV>,
    journal: Vec<(NodeId, Option<AV>)>,
}

impl Env {
    fn new() -> Env {
        Env::default()
    }

    fn get(&self, k: &NodeId) -> Option<&AV> {
        self.map.get(k)
    }

    fn insert(&mut self, k: NodeId, v: AV) {
        let old = self.map.insert(k, v);
        self.journal.push((k, old));
    }

    fn mark(&self) -> usize {
        self.journal.len()
    }

    /// Drop every binding made since `mark`.
    fn undo(&mut self, mark: usize) {
        while self.journal.len() > mark {
            let Some((k, old)) = self.journal.pop() else { break };
            match old {
                Some(v) => self.map.insert(k, v),
                None => self.map.remove(&k),
            };
        }
    }
}

struct Prover<'r> {
    r: &'r Resolved,
    typed: &'r Typed,
    sources: &'r SourceMap,
    /// Definitions that are recursive, contain loops, call O(n) builtins, or
    /// transitively reach one. Ordinary (non-`spec`) contracts cannot call them.
    non_o1: HashSet<DefId>,
    /// Result value of a non-recursive function, and whether running its
    /// body (or checking its contracts) may trap.
    summaries: HashMap<DefId, (AV, bool)>,
    in_progress: Vec<DefId>,
    diags: Vec<Diagnostic>,
    source: SourceId,
    /// Collect call-site violations only during the main walk.
    report_calls: bool,
    /// Review S4: set when the expression being evaluated may trap
    /// (overflow, division by zero, a failing `assert` or callee contract,
    /// an unknown callee, ...). A condition that may trap is never `Proved`:
    /// erasing it would erase the trap.
    trap: bool,
    /// Local `fn` declarations by binder (review S14), with their defining source.
    local_fns: HashMap<NodeId, (&'r FnDecl, SourceId)>,
    /// Functions whose preconditions are being evaluated (a contract that
    /// reaches its own function is rejected elsewhere; here it is unknown).
    checking: Vec<NodeId>,
}

pub fn analyze(r: &Resolved, typed: &Typed, sources: &SourceMap) -> (Vec<ContractReport>, Vec<Diagnostic>) {
    let mut local_fns: HashMap<NodeId, (&FnDecl, SourceId)> = HashMap::new();
    for d in &r.defs {
        let mut found = HashMap::new();
        collect_local_fns(r.item(d.id), &mut found);
        for (id, f) in found {
            local_fns.insert(id, (f, d.source));
        }
    }
    let non_o1 = compute_non_o1_defs(r);
    let mut p = Prover {
        r,
        typed,
        sources,
        non_o1,
        summaries: HashMap::new(),
        in_progress: Vec::new(),
        diags: Vec::new(),
        source: SourceId(0),
        report_calls: false,
        trap: false,
        local_fns,
        checking: Vec::new(),
    };
    let mut reports = Vec::new();
    for d in &r.defs {
        // Vacuous invariant lint on user structs and sum types.
        if !d.is_std {
            match &r.item(d.id).kind {
                ItemKind::Struct(st) => {
                    for inv in &st.invariants {
                        let kind_label = if inv.is_spec { "spec invariant" } else { "invariant" };
                        p.check_vacuous(kind_label, &st.name, &inv.expr, inv.span, d.source);
                    }
                }
                ItemKind::Type(t) => {
                    for inv in &t.invariants {
                        let kind_label = if inv.is_spec { "spec invariant" } else { "invariant" };
                        p.check_vacuous(kind_label, &t.name, &inv.expr, inv.span, d.source);
                    }
                }
                _ => {}
            }
        }
        if !matches!(d.kind, DefKind::Fn | DefKind::ImplMethod) {
            continue;
        }
        let Some(f) = r.fn_decl(d.id) else { continue };
        p.source = d.source;
        let mut env = Env::new();
        for prm in &f.params {
            env.insert(prm.id, AV::Top);
        }
        // Preconditions: `requires` (O(1), may be proved and assumed) and
        // `spec requires` (arbitrary pure predicate, NEVER proved, NEVER assumed).
        for (i, c) in f.contracts.iter().enumerate() {
            match c.kind {
                ContractKind::Requires => {
                    if !d.is_std {
                        p.check_o1_contract(&f.name, Some(d.id), None, c, d.source);
                        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, d.source);
                    }
                    let (v, may_trap) = p.eval_cond(&c.expr, &mut env.clone());
                    let status = status_of(&v, may_trap);
                    if status == ContractStatus::FailedStatic && !d.is_std {
                        p.diags.push(
                            Diagnostic::error(
                                "E_CONTRACT_FAILS",
                                d.source,
                                c.span,
                                format!("This precondition of `{}` is always false, so `{}` can never be called.", f.name, f.name),
                            )
                            .with_hint("Fix the condition, or remove the function."),
                        );
                    }
                    reports.push(ContractReport {
                        def: d.id,
                        fn_name: f.name.clone(),
                        index: i,
                        kind: c.kind,
                        source: d.source,
                        span: c.span,
                        status,
                        detail: describe(status, "precondition"),
                    });
                    p.assume(&c.expr, true, &mut env);
                }
                ContractKind::SpecRequires => {
                    if !d.is_std {
                        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, d.source);
                    }
                    // Never mark `spec` contracts as Proved and NEVER assume them!
                    let (v, _) = p.eval_cond(&c.expr, &mut env.clone());
                    let status = if v == AV::Bool(Some(false)) { ContractStatus::FailedStatic } else { ContractStatus::RuntimeCheck };
                    if status == ContractStatus::FailedStatic && !d.is_std {
                        p.diags.push(
                            Diagnostic::error(
                                "E_CONTRACT_FAILS",
                                d.source,
                                c.span,
                                format!("This spec precondition of `{}` is always false, so `{}` can never be called.", f.name, f.name),
                            )
                            .with_hint("Fix the `spec requires` condition, or remove the function."),
                        );
                    }
                    reports.push(ContractReport {
                        def: d.id,
                        fn_name: f.name.clone(),
                        index: i,
                        kind: c.kind,
                        source: d.source,
                        span: c.span,
                        status,
                        detail: describe(status, "spec precondition"),
                    });
                }
                ContractKind::Ensures | ContractKind::SpecEnsures | ContractKind::Decreases => {}
            }
        }
        let ensures: Vec<(usize, &Contract)> = f.contracts.iter().enumerate().filter(|(_, c)| !c.kind.is_requires()).collect();
        if ensures.is_empty() {
            continue;
        }
        let result = p.eval_block(&f.body, &mut env.clone());
        for (i, c) in ensures {
            let (status, what) = match c.kind {
                ContractKind::Decreases => (ContractStatus::RuntimeCheck, "termination measure"),
                ContractKind::Ensures => {
                    if !d.is_std {
                        p.check_o1_contract(&f.name, Some(d.id), None, c, d.source);
                        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, d.source);
                    }
                    let mut e2 = env.clone();
                    e2.insert(c.result_id, result.clone());
                    let (v, may_trap) = p.eval_cond(&c.expr, &mut e2);
                    (status_of(&v, may_trap), "postcondition")
                }
                ContractKind::SpecEnsures => {
                    if !d.is_std {
                        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, d.source);
                    }
                    let mut e2 = env.clone();
                    e2.insert(c.result_id, result.clone());
                    let (v, _) = p.eval_cond(&c.expr, &mut e2);
                    // Never mark `spec` contracts as Proved.
                    let st = if v == AV::Bool(Some(false)) { ContractStatus::FailedStatic } else { ContractStatus::RuntimeCheck };
                    (st, "spec postcondition")
                }
                ContractKind::Requires | ContractKind::SpecRequires => unreachable!(),
            };
            if status == ContractStatus::FailedStatic && !d.is_std {
                let loc = format_loc(p.sources, d.source, c.span);
                p.diags.push(
                    Diagnostic::error(
                        "E_CONTRACT_FAILS",
                        d.source,
                        c.span,
                        format!("This {} of `{}` can never hold for the value the body returns.", what, f.name),
                    )
                    .with_hint(format!("Fix the body or the `{}` condition.", c.kind.as_str()))
                    .with_note(format!("The {} is declared on `{}` at {}; the callee `{}` is to blame.", what, f.name, loc, f.name)),
                );
            }
            reports.push(ContractReport {
                def: d.id,
                fn_name: f.name.clone(),
                index: i,
                kind: c.kind,
                source: d.source,
                span: c.span,
                status,
                detail: describe(status, what),
            });
        }
    }
    // Review S14: local functions get the same static contract diagnostics
    // (their checks always stay at run time: lowering never erases them).
    let mut locals: Vec<(&FnDecl, SourceId, bool)> = Vec::new();
    let mut seen_locals = std::collections::HashSet::new();
    for d in &r.defs {
        let mut found = HashMap::new();
        collect_local_fns(r.item(d.id), &mut found);
        let mut fs: Vec<&FnDecl> = found.into_values().filter(|f| seen_locals.insert(f.id)).collect();
        fs.sort_by_key(|f| f.span.start);
        locals.extend(fs.into_iter().map(|f| (f, d.source, d.is_std)));
    }
    for (f, source, is_std) in locals {
        if is_std {
            continue;
        }
        p.source = source;
        static_contracts(&mut p, f, source);
    }
    // Call-site checks over every body.
    p.report_calls = true;
    for d in &r.defs {
        if d.is_std {
            continue;
        }
        p.source = d.source;
        let mut env = Env::new();
        match (&d.kind, &r.item(d.id).kind) {
            (DefKind::Fn | DefKind::ImplMethod, _) => {
                if let Some(f) = r.fn_decl(d.id) {
                    for c in &f.contracts {
                        // NEVER assume `SpecRequires`!
                        if c.kind == ContractKind::Requires {
                            p.assume(&c.expr, true, &mut env);
                        }
                    }
                    p.eval_block(&f.body, &mut env);
                }
            }
            (DefKind::Let, ItemKind::Let(l)) => {
                p.eval(&l.value, &mut env);
            }
            (DefKind::Test, ItemKind::Test(t)) => {
                p.eval_block(&t.body, &mut env);
            }
            (DefKind::Prop, ItemKind::Prop(pr)) => {
                p.eval_block(&pr.body, &mut env);
            }
            _ => {}
        }
    }
    (reports, p.diags)
}

/// Status of a contract condition: `Proved` only when it is always true and
/// evaluating it can never trap (review S4).
fn status_of(v: &AV, may_trap: bool) -> ContractStatus {
    match v {
        AV::Bool(Some(true)) if !may_trap => ContractStatus::Proved,
        AV::Bool(Some(false)) => ContractStatus::FailedStatic,
        _ => ContractStatus::RuntimeCheck,
    }
}

/// `E_CONTRACT_FAILS`, `E_RECURSIVE_CONTRACT`, and `W_VACUOUS_CONTRACT` for a local function.
fn static_contracts(p: &mut Prover, f: &FnDecl, source: SourceId) {
    let mut env = Env::new();
    for prm in &f.params {
        env.insert(prm.id, AV::Top);
    }
    for c in &f.contracts {
        match c.kind {
            ContractKind::Requires => {
                p.check_o1_contract(&f.name, None, Some(f.id), c, source);
                p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, source);
                let (v, _) = p.eval_cond(&c.expr, &mut env.clone());
                if v == AV::Bool(Some(false)) {
                    p.diags.push(Diagnostic::error("E_CONTRACT_FAILS", source, c.span, format!("This precondition of `{}` is always false, so `{}` can never be called.", f.name, f.name)).with_hint("Fix the condition, or remove the function."));
                }
                p.assume(&c.expr, true, &mut env);
            }
            ContractKind::SpecRequires => {
                p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, source);
                let (v, _) = p.eval_cond(&c.expr, &mut env.clone());
                if v == AV::Bool(Some(false)) {
                    p.diags.push(Diagnostic::error("E_CONTRACT_FAILS", source, c.span, format!("This spec precondition of `{}` is always false, so `{}` can never be called.", f.name, f.name)).with_hint("Fix the `spec requires` condition, or remove the function."));
                }
            }
            _ => {}
        }
    }
    if !f.contracts.iter().any(|c| c.kind.is_ensures()) {
        return;
    }
    let result = p.eval_block(&f.body, &mut env.clone());
    for c in &f.contracts {
        if !c.kind.is_ensures() {
            continue;
        }
        if c.kind == ContractKind::Ensures {
            p.check_o1_contract(&f.name, None, Some(f.id), c, source);
        }
        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, source);
        let mut e2 = env.clone();
        e2.insert(c.result_id, result.clone());
        let (v, _) = p.eval_cond(&c.expr, &mut e2);
        if v == AV::Bool(Some(false)) {
            let loc = format_loc(p.sources, source, c.span);
            let what = if c.kind.is_spec() { "spec postcondition" } else { "postcondition" };
            p.diags.push(
                Diagnostic::error("E_CONTRACT_FAILS", source, c.span, format!("This {} of `{}` can never hold for the value the body returns.", what, f.name))
                    .with_hint(format!("Fix the body or the `{}` condition.", c.kind.as_str()))
                    .with_note(format!("The {} is declared on `{}` at {}; the callee `{}` is to blame.", what, f.name, loc, f.name)),
            );
        }
    }
}

fn format_loc(sources: &SourceMap, source: SourceId, span: Span) -> String {
    let file = sources.get(source);
    let lc = file.line_col(span.start);
    format!("{}:{}:{}", crate::diag::escape_controls(&file.name), lc.line, lc.col)
}

/// Builtins whose runtime cost is O(n) in a collection or string length.
fn is_on_builtin(name: &str, module: Option<&str>) -> bool {
    match (module, name) {
        (Some("array"), "sum" | "dot" | "scale" | "range") => true,
        (Some("map"), "from_array") => true,
        (_, "map" | "filter" | "fold" | "reduce" | "sum" | "dot" | "scale" | "sort" | "reverse" | "to_array" | "to_list" | "concat" | "join" | "chars" | "char_len" | "char_count" | "str_len") => true,
        _ => false,
    }
}

/// Standard-library definitions that traverse collections in O(n) time
/// (defense-in-depth alongside transitive recursion / loop detection).
fn is_on_std_name(name: &str) -> bool {
    matches!(
        name,
        "map"
            | "filter"
            | "fold"
            | "reduce"
            | "sum"
            | "dot"
            | "scale"
            | "sort"
            | "reverse"
            | "to_array"
            | "to_list"
            | "concat"
            | "join"
            | "chars"
            | "char_len"
            | "char_count"
            | "all"
            | "any"
            | "zip_with"
            | "tabulate"
    )
}

/// Precompute every definition that is recursive, contains a loop, calls an
/// O(n) collection-traversal builtin/std helper, or transitively calls one.
fn compute_non_o1_defs(r: &Resolved) -> HashSet<DefId> {
    let g = r.graph_with_dispatch();
    let mut non_o1: HashSet<DefId> = HashSet::new();
    for d in &r.defs {
        if g.is_recursive(d.id) {
            non_o1.insert(d.id);
            continue;
        }
        if d.is_std && is_on_std_name(&d.name) {
            non_o1.insert(d.id);
            continue;
        }
        if let Some(f) = r.fn_decl(d.id) {
            let mut hit = false;
            crate::totality::visit_block(&f.body, &mut |x| {
                if hit {
                    return;
                }
                match &x.kind {
                    ExprKind::For { .. } | ExprKind::While { .. } => hit = true,
                    ExprKind::Var(_) => {
                        if let Some(Res::Value(ValueRef::Builtin(b))) = r.res.get(&x.id) {
                            let bi = &r.builtins[b.index()];
                            if is_on_builtin(bi.name, bi.module) {
                                hit = true;
                            }
                        }
                    }
                    _ => {}
                }
            });
            if hit {
                non_o1.insert(d.id);
            }
        }
    }
    // Fixed-point reverse propagation over the call+dispatch graph.
    loop {
        let mut changed = false;
        for d in &r.defs {
            if non_o1.contains(&d.id) {
                continue;
            }
            if g.deps(d.id).iter().any(|dep| non_o1.contains(dep)) {
                non_o1.insert(d.id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    non_o1
}

fn local_fn_non_o1(r: &Resolved, f: &FnDecl, non_o1: &HashSet<DefId>) -> bool {
    let mut hit = false;
    crate::totality::visit_block(&f.body, &mut |x| {
        if hit {
            return;
        }
        if let Some(u) = r.dispatch_uses.get(&x.id) {
            if u.all.iter().any(|y| non_o1.contains(y)) {
                hit = true;
                return;
            }
        }
        match &x.kind {
            ExprKind::For { .. } | ExprKind::While { .. } => hit = true,
            ExprKind::Var(_) => match r.res.get(&x.id) {
                Some(Res::Local(LocalId(b))) if *b == f.id => hit = true,
                Some(Res::Value(ValueRef::Def(d))) if non_o1.contains(d) => hit = true,
                Some(Res::Value(ValueRef::Builtin(b))) => {
                    let bi = &r.builtins[b.index()];
                    if is_on_builtin(bi.name, bi.module) {
                        hit = true;
                    }
                }
                _ => {}
            },
            _ => {}
        }
    });
    hit
}

fn unwrap_trivial<'a>(mut e: &'a Expr) -> &'a Expr {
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

fn same_pure_atom(r: &Resolved, a: &Expr, b: &Expr) -> bool {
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

/// Every local `fn` declared anywhere inside an item, by binder.
fn collect_local_fns<'a>(item: &'a Item, out: &mut HashMap<NodeId, &'a FnDecl>) {
    fn block<'a>(b: &'a Block, out: &mut HashMap<NodeId, &'a FnDecl>) {
        for s in &b.stmts {
            match s {
                Stmt::Fn(f) => {
                    out.insert(f.id, f);
                    for c in &f.contracts {
                        expr(&c.expr, out);
                    }
                    block(&f.body, out);
                }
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
            }
        }
        if let Some(t) = &b.tail {
            expr(t, out);
        }
    }
    fn expr<'a>(e: &'a Expr, out: &mut HashMap<NodeId, &'a FnDecl>) {
        crate::totality::for_each_child(e, &mut |c| match c {
            Child::Expr(x) => expr(x, out),
            Child::Block(b) => block(b, out),
        });
    }
    match &item.kind {
        ItemKind::Fn(f) => {
            for c in &f.contracts {
                expr(&c.expr, out);
            }
            block(&f.body, out);
        }
        ItemKind::Impl(i) => {
            for f in &i.methods {
                for c in &f.contracts {
                    expr(&c.expr, out);
                }
                block(&f.body, out);
            }
        }
        ItemKind::Let(l) => expr(&l.value, out),
        ItemKind::Test(t) => block(&t.body, out),
        ItemKind::Prop(pr) => block(&pr.body, out),
        _ => {}
    }
}

fn describe(s: ContractStatus, what: &str) -> String {
    match s {
        ContractStatus::Proved => format!("{} proved statically; check erased", what),
        ContractStatus::RuntimeCheck => format!("{} checked at run time", what),
        ContractStatus::FailedStatic => format!("{} is statically false", what),
    }
}

impl<'r> Prover<'r> {
    /// Reject non-O(1) constructs in ordinary (non-`spec`) `requires`/`ensures`:
    /// loops, recursive functions (including transitive recursion), and O(n)
    /// collection-traversal builtins/helpers.
    fn check_o1_contract(&mut self, fn_name: &str, enclosing_def: Option<DefId>, enclosing_local: Option<NodeId>, c: &Contract, source: SourceId) {
        let r = self.r;
        let g = r.graph_with_dispatch();
        let mut violation: Option<(Span, String)> = None;
        crate::totality::visit_expr(&c.expr, &mut |x| {
            if violation.is_some() {
                return;
            }
            if let Some(u) = r.dispatch_uses.get(&x.id) {
                if let Some(y) = u.all.iter().find(|y| self.non_o1.contains(y) && !enclosing_def.is_some_and(|ed| g.scc(ed).contains(y))) {
                    violation = Some((x.span, format!("calls `{}` (recursive or O(n))", r.def(*y).name)));
                    return;
                }
            }
            match &x.kind {
                ExprKind::For { .. } => {
                    violation = Some((x.span, "contains a `for` loop".into()));
                }
                ExprKind::While { .. } => {
                    violation = Some((x.span, "contains a `while` loop".into()));
                }
                ExprKind::Binary(BinOp::Concat, ..) => {
                    violation = Some((x.span, "uses `++` (O(n) concatenation)".into()));
                }
                ExprKind::Block(b) => {
                    for s in &b.stmts {
                        if let Stmt::Fn(lf) = s {
                            if local_fn_non_o1(r, lf, &self.non_o1) {
                                violation = Some((lf.span, format!("defines recursive or O(n) local function `{}`", lf.name)));
                                return;
                            }
                        }
                    }
                }
                ExprKind::Var(_) => match r.res.get(&x.id) {
                    Some(Res::Value(ValueRef::Builtin(b))) => {
                        let bi = &r.builtins[b.index()];
                        if is_on_builtin(bi.name, bi.module) {
                            let full = match bi.module {
                                Some(m) => format!("{}::{}", m, bi.name),
                                None => bi.name.to_string(),
                            };
                            violation = Some((x.span, format!("calls `{}` (an O(n) collection traversal)", full)));
                        }
                    }
                    Some(Res::Value(ValueRef::Def(callee))) => {
                        if self.non_o1.contains(callee) && !enclosing_def.is_some_and(|ed| g.scc(ed).contains(callee)) {
                            violation = Some((x.span, format!("calls `{}` (recursive or O(n))", r.def(*callee).name)));
                        }
                    }
                    Some(Res::Local(LocalId(b))) => {
                        if Some(*b) != enclosing_local {
                            if let Some((lf, _)) = self.local_fns.get(b) {
                                if local_fn_non_o1(r, lf, &self.non_o1) {
                                    violation = Some((x.span, format!("calls local function `{}` (recursive or O(n))", lf.name)));
                                }
                            }
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        });
        if let Some((vspan, why)) = violation {
            let spec_kw = match c.kind {
                ContractKind::Requires => "spec requires",
                ContractKind::Ensures => "spec ensures",
                _ => "spec requires",
            };
            self.diags.push(
                Diagnostic::error(
                    "E_RECURSIVE_CONTRACT",
                    source,
                    vspan,
                    format!(
                        "This `{}` on `{}` {} — ordinary contracts must be non-recursive O(1) pure predicates.",
                        c.kind.as_str(),
                        fn_name,
                        why
                    ),
                )
                .with_hint(format!(
                    "Use `{}` for recursive or O(n) specifications (checked in `ker test`, `ker prop`, and debug builds; erased in `--release` and never assumed by the prover).",
                    spec_kw
                )),
            );
        }
    }

    /// Warn (`W_VACUOUS_CONTRACT`) on trivially vacuous contracts such as
    /// `requires true`, `ensures true`, `ensures result == result`, `invariant true`.
    fn check_vacuous(&mut self, kind_label: &str, owner: &str, expr: &Expr, span: Span, source: SourceId) {
        let e = unwrap_trivial(expr);
        let why = match &e.kind {
            ExprKind::Bool(true) => Some("it is literally `true`"),
            ExprKind::Unary(UnOp::Not, inner) if matches!(unwrap_trivial(inner).kind, ExprKind::Bool(false)) => Some("`not false` is always `true`"),
            ExprKind::Binary(BinOp::Eq | BinOp::Le | BinOp::Ge, a, b) if same_pure_atom(self.r, a, b) => {
                // On IEEE floats, `x == x` checks `!is_nan(x)` and is NOT vacuous.
                let is_float = self.typed.expr_types.get(&a.id).is_some_and(|t| {
                    matches!(self.typed.subst.zonk(t), crate::types::Ty::Con(crate::types::TyCon::Float | crate::types::TyCon::F32, _))
                });
                if is_float { None } else { Some("comparing a pure value to itself is always `true`") }
            }
            _ => None,
        };
        if let Some(why) = why {
            self.diags.push(
                Diagnostic::warning(
                    "W_VACUOUS_CONTRACT",
                    source,
                    span,
                    format!("This `{}` on `{}` is vacuous ({}).", kind_label, owner, why),
                )
                .with_hint("Write a meaningful property or remove this vacuous contract."),
            );
        }
    }

    fn local(&self, e: &Expr) -> Option<NodeId> {
        match self.r.res.get(&e.id) {
            Some(Res::Local(LocalId(b))) => Some(*b),
            _ => None,
        }
    }

    /// Evaluate a contract condition: its abstract value and whether
    /// evaluating it may trap.
    fn eval_cond(&mut self, e: &Expr, env: &mut Env) -> (AV, bool) {
        let outer = std::mem::replace(&mut self.trap, false);
        let v = self.eval(e, env);
        let may_trap = std::mem::replace(&mut self.trap, outer);
        (v, may_trap)
    }

    /// Run `f` without letting traps inside it count (code that is only
    /// defined here, such as a lambda or local function body).
    fn not_run<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let outer = self.trap;
        let v = f(self);
        self.trap = outer;
        v
    }

    /// The (zonked) type a built-in operator is used at, when known.
    fn operand_ty(&self, e: &Expr) -> Option<crate::types::Ty> {
        use crate::infer::Target;
        use crate::types::Ty;
        let inst = self.typed.insts.get(&e.id)?;
        match (&inst.target, self.typed.subst.zonk(&inst.ty)) {
            (Target::Value(_), Ty::Fn(ps, _, _)) => ps.first().cloned(),
            _ => None,
        }
    }

    /// Refine `env` assuming `cond` evaluates to `truth`.
    fn assume(&mut self, cond: &Expr, truth: bool, env: &mut Env) {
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
                let quiet = self.report_calls;
                self.report_calls = false;
                let m = env.mark();
                let av = self.eval(a, env).iv();
                env.undo(m);
                let bv = self.eval(b, env).iv();
                env.undo(m);
                self.report_calls = quiet;
                if let Some(x) = self.local(a) {
                    let cur = env.get(&x).cloned().unwrap_or(AV::Top);
                    if let Some(r) = refine(op, bv) {
                        env.insert(x, AV::Int(cur.iv().meet(r)));
                    }
                }
                if let Some(y) = self.local(b) {
                    let cur = env.get(&y).cloned().unwrap_or(AV::Top);
                    if let Some(r) = refine(flip(op), av) {
                        env.insert(y, AV::Int(cur.iv().meet(r)));
                    }
                }
            }
            _ => {}
        }
    }

    fn eval_block(&mut self, b: &Block, env: &mut Env) -> AV {
        let mark = env.mark();
        let v = self.eval_block_in(b, env);
        env.undo(mark);
        v
    }

    /// [`Prover::eval_block`] leaving the block's bindings in `env`.
    fn eval_block_in(&mut self, b: &Block, env2: &mut Env) -> AV {
        // After `with f(args);` the rest of the block is a lambda passed to
        // `f`: its tail is not the block's value (`f` decides what to
        // return), so the block's value is unknown.
        let mut after_with = false;
        for s in &b.stmts {
            match s {
                Stmt::Let { pat, value, .. } => {
                    let v = self.eval(value, env2);
                    match &pat.kind {
                        PatKind::Var(_) => {
                            env2.insert(pat.id, v);
                        }
                        _ => bind_top(pat, env2),
                    }
                }
                Stmt::With { expr, .. } => {
                    self.eval(expr, env2);
                    after_with = true;
                }
                // v0.2a `var` / assignment (rejected by resolve until their
                // wave lands): a `var` may change, so it is unknown.
                Stmt::Var { id, value, .. } => {
                    self.eval(value, env2);
                    env2.insert(*id, AV::Top);
                }
                Stmt::Assign { target, value, .. } => {
                    for seg in &target.segs {
                        if let PlaceSeg::Index(i) = seg {
                            self.eval(i, env2);
                        }
                    }
                    self.eval(value, env2);
                    self.trap = true;
                }
                Stmt::Fn(f) => {
                    let m = env2.mark();
                    for p in &f.params {
                        env2.insert(p.id, AV::Top);
                    }
                    self.not_run(|p| p.eval_block(&f.body, env2));
                    env2.undo(m);
                }
                Stmt::Expr(x) => {
                    if let ExprKind::Assert(c) = &x.kind {
                        if self.eval(c, env2) != AV::Bool(Some(true)) {
                            self.trap = true;
                        }
                        self.assume(c, true, env2);
                    } else {
                        self.eval(x, env2);
                    }
                }
            }
        }
        let v = match &b.tail {
            Some(t) => self.eval(t, env2),
            None => AV::Top,
        };
        if after_with {
            AV::Top
        } else {
            v
        }
    }

    fn eval(&mut self, e: &Expr, env: &mut Env) -> AV {
        match &e.kind {
            ExprKind::Int(n) => AV::Int(Iv::konst(*n)),
            ExprKind::Bool(b) => AV::Bool(Some(*b)),
            ExprKind::BigInt(_) | ExprKind::Float(_) | ExprKind::Str(_) | ExprKind::Unit => AV::Top,
            ExprKind::Hole(_) => {
                // Running into a hole traps.
                self.trap = true;
                AV::Top
            }
            ExprKind::Var(_) => match self.local(e) {
                Some(b) => env.get(&b).cloned().unwrap_or(AV::Top),
                None => AV::Top,
            },
            ExprKind::Ctor(_) => AV::Top,
            ExprKind::Unary(UnOp::Neg, x) => {
                let v = self.eval(x, env);
                match self.operand_ty(e) {
                    Some(t) if t == crate::types::Ty::int() => {
                        // `-x` overflows only for the minimum Int.
                        if v.iv().lo.is_none_or(|l| l == i64::MIN) {
                            self.trap = true;
                        }
                    }
                    Some(t) if t == crate::types::Ty::float() => {}
                    _ => self.trap = true,
                }
                match v {
                    AV::Int(i) => AV::Int(i.neg()),
                    _ => AV::Top,
                }
            }
            ExprKind::Unary(UnOp::Not, x) => match self.eval(x, env) {
                AV::Bool(b) => AV::Bool(b.map(|v| !v)),
                _ => AV::Top,
            },
            ExprKind::Binary(BinOp::Pipe, ..) | ExprKind::Call(..) => {
                let (callee, args) = e.call_parts().unwrap();
                self.call(e, callee, &args, env)
            }
            ExprKind::Binary(op, a, b) => {
                match op {
                    BinOp::And | BinOp::Or => {
                        let x = self.eval(a, env);
                        let m = env.mark();
                        self.assume(a, *op == BinOp::And, env);
                        // `b` runs only when `a` does not decide the result.
                        let skipped = x == AV::Bool(Some(*op == BinOp::Or));
                        let before = self.trap;
                        let y = self.eval(b, env);
                        env.undo(m);
                        if skipped {
                            self.trap = before;
                        }
                        return match (op, x, y) {
                            (BinOp::And, AV::Bool(Some(false)), _) | (BinOp::And, _, AV::Bool(Some(false))) => AV::Bool(Some(false)),
                            (BinOp::And, AV::Bool(Some(true)), AV::Bool(Some(true))) => AV::Bool(Some(true)),
                            (BinOp::Or, AV::Bool(Some(true)), _) | (BinOp::Or, _, AV::Bool(Some(true))) => AV::Bool(Some(true)),
                            (BinOp::Or, AV::Bool(Some(false)), AV::Bool(Some(false))) => AV::Bool(Some(false)),
                            _ => AV::Bool(None),
                        };
                    }
                    _ => {}
                }
                let x = self.eval(a, env);
                let y = self.eval(b, env);
                if *op == BinOp::Mod {
                    // Modulo by zero traps.
                    self.trap = true;
                }
                if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Concat) {
                    use crate::types::{Ty, TyCon};
                    match self.operand_ty(e) {
                        // Checked Int arithmetic traps on overflow.
                        Some(t) if t == Ty::int() => {
                            if int_may_overflow(*op, x.iv(), y.iv()) {
                                self.trap = true;
                            }
                        }
                        // IEEE Float arithmetic and String/Array `++` never trap.
                        Some(Ty::Con(TyCon::Float | TyCon::String | TyCon::Array, _)) => {}
                        // A user `impl` (or an unknown instance) may do anything.
                        _ => self.trap = true,
                    }
                }
                match (op, x, y) {
                    (BinOp::Add, AV::Int(p), AV::Int(q)) => AV::Int(p.add(q)),
                    (BinOp::Sub, AV::Int(p), AV::Int(q)) => AV::Int(p.sub(q)),
                    (BinOp::Mul, AV::Int(p), AV::Int(q)) => AV::Int(p.mul(q)),
                    (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne, AV::Int(p), AV::Int(q)) => AV::Bool(compare(*op, p, q)),
                    (BinOp::Eq, AV::Bool(Some(p)), AV::Bool(Some(q))) => AV::Bool(Some(p == q)),
                    (BinOp::Ne, AV::Bool(Some(p)), AV::Bool(Some(q))) => AV::Bool(Some(p != q)),
                    (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne, _, _) => AV::Bool(None),
                    _ => AV::Top,
                }
            }
            ExprKind::If(c, then, els) => {
                let cv = self.eval(c, env);
                // Each branch runs under its refinement, undone afterwards.
                let then_v = |p: &mut Self, env: &mut Env| {
                    let m = env.mark();
                    p.assume(c, true, env);
                    let v = p.eval_block(then, env);
                    env.undo(m);
                    v
                };
                let else_v = |p: &mut Self, env: &mut Env, x: &Expr| {
                    let m = env.mark();
                    p.assume(c, false, env);
                    let v = p.eval(x, env);
                    env.undo(m);
                    v
                };
                match cv {
                    AV::Bool(Some(true)) => then_v(self, env),
                    AV::Bool(Some(false)) => match els {
                        Some(x) => else_v(self, env, x),
                        None => AV::Top,
                    },
                    _ => {
                        let a = then_v(self, env);
                        match els {
                            Some(x) => {
                                let b = else_v(self, env, x);
                                a.join(b)
                            }
                            None => AV::Top,
                        }
                    }
                }
            }
            ExprKind::Match(s, arms) => {
                self.eval(s, env);
                let mut acc: Option<AV> = None;
                for a in arms {
                    let m = env.mark();
                    bind_top(&a.pat, env);
                    if let Some(g) = &a.guard {
                        self.eval(g, env);
                        self.assume(g, true, env);
                    }
                    let v = self.eval(&a.body, env);
                    env.undo(m);
                    acc = Some(match acc {
                        None => v,
                        Some(p) => p.join(v),
                    });
                }
                acc.unwrap_or(AV::Top)
            }
            ExprKind::Block(b) => self.eval_block(b, env),
            ExprKind::Lambda(params, body) => {
                let m = env.mark();
                for p in params {
                    env.insert(p.id, AV::Top);
                }
                self.not_run(|p| p.eval_block(body, env));
                env.undo(m);
                AV::Top
            }
            ExprKind::Handle(body, h) => {
                // Handlers run arbitrary clauses; assume the worst.
                self.trap = true;
                if let Some((id, _, init)) = &h.state {
                    self.eval(init, env);
                    env.insert(*id, AV::Top);
                }
                self.eval(body, env);
                if let Some((p, rb)) = &h.ret {
                    let m = env.mark();
                    bind_top(p, env);
                    self.eval(rb, env);
                    env.undo(m);
                }
                for c in &h.clauses {
                    let m = env.mark();
                    for p in &c.params {
                        bind_top(p, env);
                    }
                    self.eval(&c.body, env);
                    env.undo(m);
                }
                AV::Top
            }
            ExprKind::Field(b, _, _) => {
                self.eval(b, env);
                AV::Top
            }
            ExprKind::Index(a, i) => {
                self.eval(a, env);
                self.eval(i, env);
                // Out-of-bounds indexing traps.
                self.trap = true;
                AV::Top
            }
            ExprKind::Record(fs) => {
                for f in fs {
                    self.eval(&f.value, env);
                }
                AV::Top
            }
            ExprKind::RecordUpdate(b, fs) => {
                self.eval(b, env);
                for f in fs {
                    self.eval(&f.value, env);
                }
                AV::Top
            }
            ExprKind::Array(xs) | ExprKind::Tuple(xs) | ExprKind::Resume(xs) => {
                for x in xs {
                    self.eval(x, env);
                }
                if matches!(e.kind, ExprKind::Resume(_)) {
                    self.trap = true;
                }
                AV::Top
            }
            ExprKind::Ascribe(x, _) => self.eval(x, env),
            ExprKind::Assert(c) => {
                if self.eval(c, env) != AV::Bool(Some(true)) {
                    self.trap = true;
                }
                AV::Top
            }
            // v0.2a forms (rejected by resolve until their wave lands):
            // assume the worst.
            ExprKind::Interp(_)
            | ExprKind::For { .. }
            | ExprKind::While { .. }
            | ExprKind::Break
            | ExprKind::Continue
            | ExprKind::Return(_)
            | ExprKind::Try(_)
            | ExprKind::Placeholder
            | ExprKind::StructLit { .. }
            | ExprKind::Dict(_) => {
                self.trap = true;
                AV::Top
            }
        }
    }

    fn call(&mut self, e: &Expr, callee: &Expr, args: &[&Expr], env: &mut Env) -> AV {
        let vals: Vec<AV> = args.iter().map(|a| self.eval(a, env)).collect();
        let target = match (&callee.kind, self.r.res.get(&callee.id)) {
            (ExprKind::Var(_) | ExprKind::Ctor(_), Some(Res::Value(v))) => Some(*v),
            (ExprKind::Var(_), Some(Res::Local(LocalId(b)))) if self.local_fns.contains_key(b) => {
                // Review S14: call-site checks for local functions too.
                let (f, f_src) = self.local_fns[b];
                self.check_call_site(e, f, f_src, &vals);
                // Its body is not summarized (it may capture); assume a trap.
                self.trap = true;
                return AV::Top;
            }
            _ => {
                self.eval(callee, env);
                // An unknown (first-class) callee may do anything.
                self.trap = true;
                None
            }
        };
        match target {
            Some(ValueRef::Builtin(b)) => {
                let (name, module) = (self.r.builtins[b.index()].name, self.r.builtins[b.index()].module);
                if builtin_may_trap(name, module, &vals) {
                    self.trap = true;
                }
                builtin(name, module, &vals)
            }
            Some(ValueRef::Ctor(_)) => AV::Top,
            Some(ValueRef::Def(d)) if matches!(self.r.def(d).kind, DefKind::Fn) => {
                let Some(f) = self.r.fn_decl(d) else {
                    self.trap = true;
                    return AV::Top;
                };
                if f.params.len() != vals.len() {
                    self.trap = true;
                    return AV::Top;
                }
                self.check_call_site(e, f, self.r.def(d).source, &vals);
                let (v, body_traps) = self.summary(d);
                if body_traps {
                    self.trap = true;
                }
                v
            }
            _ => {
                // Trait methods, operations, impl methods and constants used
                // as functions: unknown code.
                self.trap = true;
                AV::Top
            }
        }
    }

    /// Check `f`'s preconditions at a call with argument values `vals`:
    /// report a certain violation (during the main walk) and record that the
    /// call may trap unless every precondition is known to hold. A callee
    /// with postconditions may trap on them too.
    fn check_call_site(&mut self, e: &Expr, f: &FnDecl, callee_source: SourceId, vals: &[AV]) {
        if self.checking.contains(&f.id) || self.checking.len() > 16 {
            self.trap = true;
            return;
        }
        self.checking.push(f.id);
        self.check_call_site_inner(e, f, callee_source, vals);
        self.checking.pop();
    }

    fn check_call_site_inner(&mut self, e: &Expr, f: &FnDecl, callee_source: SourceId, vals: &[AV]) {
        let mut callee_env = Env::new();
        for (p, v) in f.params.iter().zip(vals) {
            callee_env.insert(p.id, v.clone());
        }
        for c in &f.contracts {
            match c.kind {
                ContractKind::Ensures => {
                    self.trap = true;
                    continue;
                }
                ContractKind::Decreases => continue,
                // `spec` contracts are checked only in test/debug runs and
                // are never assumed: treat them as possible traps.
                ContractKind::SpecRequires | ContractKind::SpecEnsures => {
                    self.trap = true;
                    continue;
                }
                ContractKind::Requires => {}
            }
            let quiet = std::mem::replace(&mut self.report_calls, false);
            let (v, may_trap) = self.eval_cond(&c.expr, &mut callee_env.clone());
            self.report_calls = quiet;
            if may_trap || v != AV::Bool(Some(true)) {
                self.trap = true;
            }
            if self.report_calls {
                if v == AV::Bool(Some(false)) {
                    let cond = crate::fmt::expr_to_string(&c.expr);
                    let callee_loc = format_loc(self.sources, callee_source, c.span);
                    let d = Diagnostic::error(
                        "E_CONTRACT_VIOLATION",
                        self.source,
                        e.span,
                        format!("This call to `{}` always breaks its precondition `requires {}`.", f.name, cond),
                    )
                    .with_hint(format!("Pass arguments that satisfy `{}`.", cond))
                    .with_note(format!(
                        "Precondition `requires {}` is declared on `{}` at {} (bytes {}..{}); the caller is to blame.",
                        cond, f.name, callee_loc, c.span.start, c.span.end
                    ));
                    self.diags.push(d);
                }
            }
        }
    }

    /// Result interval of a non-recursive function with unknown arguments,
    /// and whether its body may trap (recursive or too deep: unknown, so
    /// assume it may).
    fn summary(&mut self, d: DefId) -> (AV, bool) {
        if let Some(v) = self.summaries.get(&d) {
            return v.clone();
        }
        if self.in_progress.contains(&d) || self.in_progress.len() > 16 || self.r.graph_with_dispatch().is_recursive(d) {
            return (AV::Top, true);
        }
        let Some(f) = self.r.fn_decl(d) else { return (AV::Top, true) };
        self.in_progress.push(d);
        let quiet = std::mem::replace(&mut self.report_calls, false);
        let outer_trap = std::mem::replace(&mut self.trap, false);
        let mut env = Env::new();
        for p in &f.params {
            env.insert(p.id, AV::Top);
        }
        for c in &f.contracts {
            if c.kind == ContractKind::Requires {
                self.assume(&c.expr, true, &mut env);
            }
        }
        let v = self.eval_block(&f.body, &mut env);
        let traps = std::mem::replace(&mut self.trap, outer_trap) || f.contracts.iter().any(|c| c.kind.is_spec());
        self.report_calls = quiet;
        self.in_progress.pop();
        // Summaries computed under requires-assumptions are only valid when
        // there are none.
        let v = if f.contracts.iter().any(|c| c.kind == ContractKind::Requires) { AV::Top } else { v };
        self.summaries.insert(d, (v.clone(), traps));
        (v, traps)
    }
}

fn bind_top(p: &Pat, env: &mut Env) {
    for (id, _) in p.binders() {
        env.insert(id, AV::Top);
    }
}

fn builtin(name: &str, module: Option<&str>, vals: &[AV]) -> AV {
    let iv = |i: usize| vals.get(i).map(|v| v.iv()).unwrap_or(Iv::TOP);
    let nonneg = AV::Int(Iv { lo: Some(0), hi: None });
    match (module, name) {
        (None, "len") | (None, "str_len") | (Some(_), "len") => nonneg,
        (None, "abs_int") => {
            let a = iv(0);
            match a.lo {
                Some(l) if l > i64::MIN => {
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
        (None, "min_int") => {
            let (a, b) = (iv(0), iv(1));
            AV::Int(Iv { lo: opt2(a.lo, b.lo, |x, y| Some(x.min(y))), hi: match (a.hi, b.hi) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                _ => None,
            } })
        }
        (None, "max_int") => {
            let (a, b) = (iv(0), iv(1));
            AV::Int(Iv { lo: match (a.lo, b.lo) {
                (Some(x), Some(y)) => Some(x.max(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                _ => None,
            }, hi: opt2(a.hi, b.hi, |x, y| Some(x.max(y))) })
        }
        // Review S4: a constant division that traps (`/ 0`, `MIN / -1`) has
        // no value; never fold it to a number.
        (None, "quot") => match (iv(0), iv(1)) {
            (a, b) if a.lo.is_some() && a.lo == a.hi && b.lo.is_some() && b.lo == b.hi => match a.lo.unwrap().checked_div(b.lo.unwrap()) {
                Some(q) => AV::Int(Iv::konst(q)),
                None => AV::Top,
            },
            _ => AV::Top,
        },
        (None, "rem") => match iv(1) {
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

/// Lowest and highest possible value of an interval (unbounded ends are the
/// extremes of `Int`), widened so that arithmetic on them cannot overflow.
fn bounds(i: Iv) -> (i128, i128) {
    (i.lo.unwrap_or(i64::MIN) as i128, i.hi.unwrap_or(i64::MAX) as i128)
}

fn fits(x: i128) -> bool {
    x >= i64::MIN as i128 && x <= i64::MAX as i128
}

/// Can checked Int `a op b` overflow for some values in the intervals?
fn int_may_overflow(op: BinOp, a: Iv, b: Iv) -> bool {
    let ((al, ah), (bl, bh)) = (bounds(a), bounds(b));
    match op {
        BinOp::Add => !fits(al + bl) || !fits(ah + bh),
        BinOp::Sub => !fits(al - bh) || !fits(ah - bl),
        BinOp::Mul => [al * bl, al * bh, ah * bl, ah * bh].iter().any(|p| !fits(*p)),
        // `/` is not defined on Int (rejected by the type checker).
        _ => true,
    }
}

/// Can this built-in trap for some arguments in `vals`? (Review S4.)
fn builtin_may_trap(name: &str, module: Option<&str>, vals: &[AV]) -> bool {
    let iv = |i: usize| vals.get(i).map(|v| v.iv()).unwrap_or(Iv::TOP);
    let may_be = |i: Iv, x: i64| {
        let (lo, hi) = bounds(i);
        lo <= x as i128 && x as i128 <= hi
    };
    if module.is_some() {
        // `map::*` are total.
        return false;
    }
    match name {
        "quot" | "rem" => may_be(iv(1), 0) || (may_be(iv(0), i64::MIN) && may_be(iv(1), -1)),
        "abs_int" => may_be(iv(0), i64::MIN),
        "bit_shl" | "bit_shr" => {
            let (lo, hi) = bounds(iv(1));
            lo < 0 || hi > 63
        }
        "show" | "approx" | "to_float" | "abs_float" | "min_int" | "max_int" | "sqrt" | "exp" | "log" | "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "bit_xor" | "bit_and" | "str_len" | "len" | "sum" | "scale" | "push" => false,
        // `to_int`, `str_slice`, `range`, `dot`, `set` and anything new.
        _ => true,
    }
}

fn negate(op: BinOp) -> BinOp {
    match op {
        BinOp::Lt => BinOp::Ge,
        BinOp::Le => BinOp::Gt,
        BinOp::Gt => BinOp::Le,
        BinOp::Ge => BinOp::Lt,
        BinOp::Eq => BinOp::Ne,
        BinOp::Ne => BinOp::Eq,
        o => o,
    }
}

/// `a op b` ⇔ `b flip(op) a`.
fn flip(op: BinOp) -> BinOp {
    match op {
        BinOp::Lt => BinOp::Gt,
        BinOp::Le => BinOp::Ge,
        BinOp::Gt => BinOp::Lt,
        BinOp::Ge => BinOp::Le,
        o => o,
    }
}

/// Interval of `x` such that `x op b` for some value of `b`.
fn refine(op: BinOp, b: Iv) -> Option<Iv> {
    let dec = |v: Option<i64>| v.and_then(|x| x.checked_sub(1));
    let inc = |v: Option<i64>| v.and_then(|x| x.checked_add(1));
    match op {
        BinOp::Lt => Some(Iv { lo: None, hi: dec(b.hi) }),
        BinOp::Le => Some(Iv { lo: None, hi: b.hi }),
        BinOp::Gt => Some(Iv { lo: inc(b.lo), hi: None }),
        BinOp::Ge => Some(Iv { lo: b.lo, hi: None }),
        BinOp::Eq => Some(b),
        _ => None,
    }
}

fn compare(op: BinOp, a: Iv, b: Iv) -> Option<bool> {
    if a.is_empty() || b.is_empty() {
        return None;
    }
    // a < b definitely when a.hi < b.lo, definitely not when a.lo >= b.hi.
    let lt = |a: Iv, b: Iv| -> Option<bool> {
        match (a.hi, b.lo) {
            (Some(ah), Some(bl)) if ah < bl => return Some(true),
            _ => {}
        }
        match (a.lo, b.hi) {
            (Some(al), Some(bh)) if al >= bh => Some(false),
            _ => None,
        }
    };
    let le = |a: Iv, b: Iv| -> Option<bool> {
        match (a.hi, b.lo) {
            (Some(ah), Some(bl)) if ah <= bl => return Some(true),
            _ => {}
        }
        match (a.lo, b.hi) {
            (Some(al), Some(bh)) if al > bh => Some(false),
            _ => None,
        }
    };
    match op {
        BinOp::Lt => lt(a, b),
        BinOp::Le => le(a, b),
        BinOp::Gt => lt(b, a),
        BinOp::Ge => le(b, a),
        BinOp::Eq => {
            if a.lo.is_some() && a.lo == a.hi && a == b {
                Some(true)
            } else if lt(a, b) == Some(true) || lt(b, a) == Some(true) {
                Some(false)
            } else {
                None
            }
        }
        BinOp::Ne => compare(BinOp::Eq, a, b).map(|v| !v),
        _ => None,
    }
}
