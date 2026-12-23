//! How operation clauses use their continuation: the one analysis behind the
//! native back end's choice of calling convention, `ker check --perf` and the
//! printed Core IR.

use crate::core_ir::{Atom, EffectIdx, Handler, IrExpr, IrRhs, LocalId, OpClause, Program, ResumeKind};
use crate::core_ir::rhs_atoms;

impl Program {
    /// How clause `c` of `h` uses its continuation. A one-shot operation's
    /// clause that lets its continuation escape, or that could resume twice, is
    /// `Once`: a second resume traps at run time.
    pub fn resume_kind(&self, h: &Handler, c: &OpClause) -> ResumeKind {
        let f = self.function(c.handler.func);
        let op = &self.effects[h.effect.index()].ops[c.op as usize];
        let Some((k, _)) = f.params.get(op.params.len()) else { return ResumeKind::Never };
        let aborts = |e: EffectIdx, o: u32| self.effects[e.index()].ops.get(o as usize).is_some_and(|x| x.abort);
        match usage(self, &f.body, *k, &aborts) {
            (0, false, _) => ResumeKind::Never,
            (1, false, true) => ResumeKind::Tail,
            (n, escapes, _) if op.multi && (escapes || n > 1) => ResumeKind::Many,
            _ => ResumeKind::Once,
        }
    }
}

/// The arguments in `let f = closure L[caps]; let r = f(args); r`, where the
/// closure is called once, in tail position, and used nowhere else. The native
/// back end inlines `L` there, so a clause that resumes inside it
/// (`let f = fn() { resume() }; f()`) is a tail resume.
pub(crate) fn tail_closure_call<'e>(var: LocalId, body: &'e IrExpr) -> Option<&'e [Atom]> {
    let IrExpr::Let { var: r, rhs: IrRhs::CallIndirect { callee: Atom::Local(c), args }, body: rest, .. } = body else { return None };
    let is_var = |a: &Atom| matches!(a, Atom::Local(l) if *l == var);
    (*c == var && !args.iter().any(is_var) && matches!(&**rest, IrExpr::Atom(Atom::Local(x)) if x == r)).then_some(args.as_slice())
}

/// How a clause body uses its continuation `k`: (most resumes on one
/// path, whether `k` escapes, whether every path ends in a tail resume).
fn usage(p: &Program, e: &IrExpr, k: LocalId, aborts: &dyn Fn(EffectIdx, u32) -> bool) -> (u32, bool, bool) {
    let is_k = |a: &Atom| matches!(a, Atom::Local(l) if *l == k);
    let mut count = 0u32;
    let mut escapes = false;
    let mut cur = e;
    loop {
        match cur {
            IrExpr::Let { var, rhs, body, .. } => {
                match rhs {
                    // An abortive operation (`-> Never`, such as `throw`) ends
                    // the path: a clause whose other paths end in a tail
                    // `resume` is still tail-resumptive.
                    IrRhs::Perform { effect, op, args, .. } if aborts(*effect, *op) => {
                        return (count, escapes || args.iter().any(is_k), count == 0);
                    }
                    IrRhs::MakeClosure { func, captures } if tail_closure_call(*var, body).is_some_and(|a| !a.iter().any(is_k)) && captures.iter().filter(|a| is_k(a)).count() == 1 => {
                        let f = &p.functions[func.index()];
                        let i = captures.iter().position(is_k).unwrap_or(0);
                        let (m, esc, t) = match f.captures.get(i) {
                            Some((kl, _)) => usage(p, &f.body, *kl, aborts),
                            None => (0, true, false),
                        };
                        return (count + m, escapes || esc, t && count == 0);
                    }
                    IrRhs::Resume { k: kk, args } if is_k(kk) => {
                        if args.iter().any(is_k) {
                            escapes = true;
                        }
                        let tail = matches!(&**body, IrExpr::Atom(Atom::Local(l)) if l == var);
                        if tail {
                            return (count + 1, escapes, count == 0);
                        }
                        count += 1;
                    }
                    IrRhs::Expr(inner) => {
                        let (m, esc, _) = usage(p, inner, k, aborts);
                        count += m;
                        escapes |= esc;
                    }
                    IrRhs::Loop { body: inner, .. } => {
                        let (m, esc, _) = usage(p, inner, k, aborts);
                        if m > 0 {
                            count += 2;
                        }
                        escapes |= esc;
                    }
                    _ => {
                        let mut hit = false;
                        rhs_atoms(rhs, &mut |a| hit |= is_k(a));
                        escapes |= hit;
                    }
                }
                cur = body;
            }
            IrExpr::Atom(a) => return (count, escapes || is_k(a), false),
            IrExpr::Switch { scrut, arms, default, .. } => {
                escapes |= is_k(scrut);
                let mut best = 0;
                let mut tail = true;
                for b in arms.iter().map(|a| &a.body).chain(default.iter().map(|d| &**d)) {
                    let (m, esc, t) = usage(p, b, k, aborts);
                    best = best.max(m);
                    escapes |= esc;
                    tail &= t;
                }
                return (count + best, escapes, tail && count == 0);
            }
            IrExpr::Trap { .. } | IrExpr::Hole { .. } => return (count, escapes, count == 0),
        }
    }
}
