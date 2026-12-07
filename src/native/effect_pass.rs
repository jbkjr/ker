//! Decide which functions the native back end compiles and prove that every
//! handler clause it compiles fits the direct (evidence-passing) ABI.
//!
//! The front end's [`ResumeKind`] hint is only a hint: each clause body is
//! re-checked here, independently, against the shape the C emitter relies
//! on. A `Tail` clause may use its continuation `k` only as the `k` of a
//! `Resume` in tail position (or by handing it to a tail-called `Join`
//! helper that is checked the same way), on every path that completes
//! normally; a `Never` clause may not mention `k` at all. Anything else
//! (a stored, captured, forwarded or doubly used continuation) is rejected
//! with `E_NATIVE_UNSUPPORTED` and the clause's source span, never compiled.
use super::{perceus::operands, NativeError};
use crate::core_ir::*;
use std::collections::{BTreeMap, BTreeSet};

/// How a compiled handler clause is called.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ClauseInfo {
    pub stateful: bool,
    pub tail: bool,
}

#[derive(Debug, Default)]
pub(super) struct Analysis {
    /// Functions reachable from `main` and the global initializers.
    pub reachable: Vec<bool>,
    /// Clause functions of reachable handlers (called through `ClauseFn`).
    pub clauses: BTreeMap<FnId, ClauseInfo>,
    /// Functions referenced by `MakeClosure` (need an array-ABI thunk).
    pub closures: BTreeSet<FnId>,
    /// `Join` helpers that receive a clause's continuation in tail position
    /// (they read the clause's state slot through `kt_cur_state`).
    pub state_joins: BTreeSet<FnId>,
}

// The walkers below follow a `let` chain in a loop and recurse only into
// nested expressions and switch arms, so a long straight-line function
// uses no native stack per `let`.

fn refs(mut e: &IrExpr, out: &mut Vec<FnId>) {
    loop {
        match e {
            IrExpr::Let { rhs, body, .. } => {
                match rhs {
                    IrRhs::CallDirect { func, .. } | IrRhs::MakeClosure { func, .. } => out.push(*func),
                    IrRhs::Handle(h) => {
                        out.push(h.body.func);
                        out.extend(h.ret.iter().map(|r| r.func));
                        out.extend(h.clauses.iter().map(|c| c.handler.func));
                    }
                    IrRhs::Expr(e) => refs(e, out),
                    _ => {}
                }
                e = body;
            }
            IrExpr::Switch { arms, default, .. } => {
                for a in arms {
                    refs(&a.body, out);
                }
                if let Some(d) = default {
                    refs(d, out);
                }
                return;
            }
            _ => return,
        }
    }
}

/// Visit every right-hand side (including nested expressions).
fn each_rhs<'e>(mut e: &'e IrExpr, f: &mut dyn FnMut(&'e IrRhs)) {
    loop {
        match e {
            IrExpr::Let { rhs, body, .. } => {
                f(rhs);
                if let IrRhs::Expr(e) = rhs {
                    each_rhs(e, f);
                }
                e = body;
            }
            IrExpr::Switch { arms, default, .. } => {
                for a in arms {
                    each_rhs(&a.body, f);
                }
                if let Some(d) = default {
                    each_rhs(d, f);
                }
                return;
            }
            _ => return,
        }
    }
}

fn has_resume(e: &IrExpr) -> bool {
    let mut found = false;
    each_rhs(e, &mut |r| found |= matches!(r, IrRhs::Resume { .. }));
    found
}

/// Does `k` occur anywhere in `e` (operands, scrutinees, results)?
fn mentions(mut e: &IrExpr, k: LocalId) -> bool {
    let hit = |a: &Atom| *a == Atom::Local(k);
    loop {
        match e {
            IrExpr::Atom(a) => return hit(a),
            IrExpr::Let { rhs, body, .. } => {
                if match rhs {
                    IrRhs::Expr(e) => mentions(e, k),
                    r => operands(r).iter().any(hit),
                } {
                    return true;
                }
                e = body;
            }
            IrExpr::Switch {
                scrut,
                arms,
                default,
                ..
            } => {
                return hit(scrut)
                    || arms.iter().any(|a| mentions(&a.body, k))
                    || default.as_ref().is_some_and(|d| mentions(d, k));
            }
            IrExpr::Trap { .. } | IrExpr::Hole { .. } => return false,
        }
    }
}

struct TailCheck<'p> {
    p: &'p Program,
    /// Expected `Resume` arity: 1 (value) or 2 (value, state).
    resume_args: usize,
    joins: BTreeSet<FnId>,
}

impl TailCheck<'_> {
    /// Every normally completing path of `e` must end by resuming `k`
    /// exactly once in tail position; `k` may appear nowhere else.
    fn path(&mut self, mut e: &IrExpr, k: LocalId, depth: usize) -> Result<(), String> {
        loop {
            let (var, rhs, body) = match e {
                IrExpr::Atom(Atom::Local(l)) if *l == k => {
                    return Err("the continuation is returned as a value".into())
                }
                IrExpr::Atom(_) => {
                    return Err("a path finishes without resuming (not tail-resumptive)".into())
                }
                IrExpr::Trap { .. } | IrExpr::Hole { .. } => return Ok(()),
                IrExpr::Switch {
                    scrut,
                    arms,
                    default,
                    ..
                } => {
                    if *scrut == Atom::Local(k) {
                        return Err("the continuation is inspected".into());
                    }
                    for a in arms {
                        self.path(&a.body, k, depth)?;
                    }
                    if let Some(d) = default {
                        self.path(d, k, depth)?;
                    }
                    return Ok(());
                }
                IrExpr::Let { var, rhs, body, .. } => (var, rhs, body),
            };
            let returns_var = matches!(body.as_ref(), IrExpr::Atom(Atom::Local(l)) if l == var);
            match rhs {
                IrRhs::Resume { k: Atom::Local(kk), args } if *kk == k && returns_var => {
                    if args.iter().any(|a| *a == Atom::Local(k)) {
                        return Err("the continuation is passed to itself".into());
                    }
                    if args.len() != self.resume_args {
                        return Err(format!(
                            "resume passes {} argument(s) but this handler needs {}",
                            args.len(),
                            self.resume_args
                        ));
                    }
                    return Ok(());
                }
                IrRhs::CallDirect { func, args }
                    if returns_var
                        && args.contains(&Atom::Local(k))
                        && self.p.functions.get(func.index()).map(|g| g.kind) == Some(FnKind::Join) =>
                {
                    let uses: Vec<usize> = args
                        .iter()
                        .enumerate()
                        .filter(|(_, a)| **a == Atom::Local(k))
                        .map(|(i, _)| i)
                        .collect();
                    if uses.len() != 1 {
                        return Err("the continuation is passed twice to a join".into());
                    }
                    if depth > 64 {
                        return Err("join helpers nest too deeply".into());
                    }
                    let g = self.p.function(*func);
                    let Some((jk, _)) = g.captures.iter().chain(&g.params).nth(uses[0]) else {
                        return Err("join call arity mismatch".into());
                    };
                    self.joins.insert(*func);
                    return self.path(&g.body, *jk, depth + 1);
                }
                IrRhs::Resume { .. } => {
                    return Err("resume is not in tail position (or resumes another continuation)".into())
                }
                IrRhs::Expr(inner) => {
                    if mentions(inner, k) || has_resume(inner) {
                        return Err("the continuation is used in a non-tail position".into());
                    }
                }
                r => {
                    if operands(r).contains(&Atom::Local(k)) {
                        return Err(match r {
                            IrRhs::MakeClosure { .. } | IrRhs::Handle(_) => {
                                "the continuation is captured by a closure".into()
                            }
                            IrRhs::CallDirect { .. } | IrRhs::CallIndirect { .. } => {
                                "the continuation is passed to another function".into()
                            }
                            _ => "the continuation is stored in a value".into(),
                        });
                    }
                }
            }
            e = body;
        }
    }
}

fn unsupported(f: &Function, why: impl std::fmt::Display) -> NativeError {
    NativeError {
        code: "E_NATIVE_UNSUPPORTED".into(),
        message: format!("native handler clause {}: {why}", f.name),
        source: Some(f.source),
        span: Some(f.span),
    }
}

pub(super) fn analyze(p: &Program) -> Result<Analysis, NativeError> {
    let entry = p
        .entry
        .ok_or_else(|| NativeError::new("E_NATIVE_UNSUPPORTED", "native binary requires main"))?;
    let mut a = Analysis {
        reachable: vec![false; p.functions.len()],
        ..Default::default()
    };
    let mut work: Vec<FnId> = std::iter::once(entry)
        .chain(p.globals.iter().map(|g| g.init))
        .collect();
    while let Some(f) = work.pop() {
        match a.reachable.get_mut(f.index()) {
            Some(r) if !*r => *r = true,
            Some(_) => continue,
            None => return Err(NativeError::new("E_INTERNAL_IR", format!("bad function id {}", f.0))),
        }
        refs(&p.function(f).body, &mut work);
    }
    let mut direct = BTreeSet::new();
    let mut resume_ok = BTreeSet::new();
    for f in p.functions.iter().filter(|f| a.reachable[f.id.index()]) {
        let mut handlers = Vec::new();
        each_rhs(&f.body, &mut |r| match r {
            IrRhs::Handle(h) => handlers.push(h.as_ref()),
            IrRhs::CallDirect { func, .. } => {
                direct.insert(*func);
            }
            IrRhs::MakeClosure { func, .. } => {
                a.closures.insert(*func);
            }
            _ => {}
        });
        for h in handlers {
            direct.insert(h.body.func);
            direct.extend(h.ret.iter().map(|r| r.func));
            let ns = h.state.is_some() as usize;
            for c in &h.clauses {
                let g = p.function(c.handler.func);
                if matches!(c.resume, ResumeKind::Once | ResumeKind::Many) {
                    return Err(unsupported(
                        g,
                        format_args!(
                            "has a {} continuation; only never/tail are supported",
                            c.resume.as_str()
                        ),
                    ));
                }
                let arity = p
                    .effects
                    .get(h.effect.index())
                    .and_then(|e| e.ops.get(c.op as usize))
                    .map(|o| o.params.len())
                    .ok_or_else(|| unsupported(g, "names an unknown operation"))?;
                if g.params.len() != arity + 1 + ns || g.captures.len() != c.handler.captures.len() {
                    return Err(unsupported(g, "has an unexpected parameter layout"));
                }
                let info = ClauseInfo {
                    stateful: ns == 1,
                    tail: c.resume == ResumeKind::Tail,
                };
                if a.clauses.insert(g.id, info).is_some_and(|old| old != info) {
                    return Err(unsupported(g, "is shared by handlers of different shapes"));
                }
                let k = g.params[arity].0;
                if info.tail {
                    let mut check = TailCheck {
                        p,
                        resume_args: 1 + ns,
                        joins: BTreeSet::new(),
                    };
                    check
                        .path(&g.body, k, 0)
                        .map_err(|why| unsupported(g, format_args!("is not tail-resumptive: {why}")))?;
                    a.state_joins.extend(check.joins.iter().copied());
                    resume_ok.extend(check.joins);
                    resume_ok.insert(g.id);
                } else if mentions(&g.body, k) || has_resume(&g.body) {
                    return Err(unsupported(
                        g,
                        "is classified as never resuming but uses its continuation",
                    ));
                }
            }
        }
    }
    for f in p.functions.iter().filter(|f| a.reachable[f.id.index()]) {
        if has_resume(&f.body) && !resume_ok.contains(&f.id) {
            return Err(unsupported(
                f,
                "resumes a continuation outside a verified tail-resumptive clause",
            ));
        }
        if a.clauses.contains_key(&f.id)
            && (direct.contains(&f.id) || a.closures.contains(&f.id) || Some(f.id) == p.entry)
        {
            return Err(unsupported(f, "is also called as an ordinary function"));
        }
    }
    if p.globals.iter().any(|g| a.clauses.contains_key(&g.init)) {
        return Err(NativeError::new("E_INTERNAL_IR", "global initializer is a handler clause"));
    }
    Ok(a)
}
