//! Typed structural keys for closure code (v0.4-rc4b, Fable B1 / Astra H3).
//!
//! Two closures are the same value when they run the same code over equal
//! captures. "The same code" is decided on the typed Core IR of the lifted
//! function: [`normalize`] returns a copy of the function with
//!
//! * every span and source index zeroed (`Trap`, `Hole`, `ContractCheck`,
//!   the function's own position),
//! * its identity (`id`, `name`, `origin`) erased,
//! * every local binder renumbered in order of first occurrence
//!   (alpha-renaming), and every loop id (with its `break`/`continue`
//!   targets) likewise,
//! * every function it names (`MakeClosure`, `CallDirect`, handler pieces)
//!   replaced by that function's code class,
//!
//! and nothing else changed: literal atoms (`Str`, `Int`, `Float`, `Bool`),
//! switch patterns, trap and contract messages, types and builtin operators
//! are kept verbatim. The key is computed from that normalized value; no
//! printed text is ever rewritten, so a string literal that happens to look
//! like a span or a source index (`"source: 1"`) is compared exactly.

use std::collections::HashMap;

use crate::core_ir::*;
use crate::span::Span;

/// The class key of `f`'s code: `class` maps each function `f` names to its
/// code class. Equal keys mean alpha-equivalent code.
pub(super) fn key(f: &Function, class: &mut dyn FnMut(FnId) -> u32) -> String {
    let n = normalize(f, class);
    // The normalized function has no spans, sources, names or binder
    // numbering left; its derived `Debug` (strings escaped, floats exact)
    // is an injective encoding of what remains.
    format!("{:?}|{:?}|{:?}|{:?}|{:?}", n.kind, n.captures, n.params, n.ret, n.body)
}

/// `f` with positions, identity and binder numbering erased and named
/// functions replaced by their classes (see the module docs).
pub(super) fn normalize(f: &Function, class: &mut dyn FnMut(FnId) -> u32) -> Function {
    let mut n = f.clone();
    n.id = FnId(0);
    n.name = String::new();
    n.origin = None;
    n.source = 0;
    n.span = Span::DUMMY;
    let mut v = Norm { locals: HashMap::new(), loops: HashMap::new(), class };
    for (l, _) in n.captures.iter_mut() {
        v.local(l);
    }
    for (l, _) in n.params.iter_mut() {
        v.local(l);
    }
    v.expr(&mut n.body);
    n
}

struct Norm<'a> {
    locals: HashMap<u32, u32>,
    loops: HashMap<u32, u32>,
    class: &'a mut dyn FnMut(FnId) -> u32,
}

impl Norm<'_> {
    fn local(&mut self, l: &mut LocalId) {
        let next = self.locals.len() as u32;
        l.0 = *self.locals.entry(l.0).or_insert(next);
    }

    /// Loop ids come from a program-wide counter: renumber them like binders.
    fn loop_id(&mut self, id: &mut u32) {
        let next = self.loops.len() as u32;
        *id = *self.loops.entry(*id).or_insert(next);
    }

    fn func(&mut self, f: &mut FnId) {
        *f = FnId((self.class)(*f));
    }

    fn atom(&mut self, a: &mut Atom) {
        if let Atom::Local(l) = a {
            self.local(l);
        }
    }

    fn atoms(&mut self, xs: &mut [Atom]) {
        for a in xs {
            self.atom(a);
        }
    }

    fn closure(&mut self, c: &mut Closure) {
        self.func(&mut c.func);
        self.atoms(&mut c.captures);
    }

    fn expr(&mut self, e: &mut IrExpr) {
        match e {
            IrExpr::Atom(a) => self.atom(a),
            IrExpr::Let { var, rhs, body, .. } => {
                self.local(var);
                self.rhs(rhs);
                self.expr(body);
            }
            IrExpr::Switch { scrut, arms, default, .. } => {
                self.atom(scrut);
                for arm in arms {
                    for (l, _) in arm.bindings.iter_mut() {
                        self.local(l);
                    }
                    self.expr(&mut arm.body);
                }
                if let Some(d) = default {
                    self.expr(d);
                }
            }
            IrExpr::Trap { source, span, .. } | IrExpr::Hole { source, span, .. } => {
                *source = 0;
                *span = Span::DUMMY;
            }
        }
    }

    fn rhs(&mut self, r: &mut IrRhs) {
        match r {
            IrRhs::Atom(a) => self.atom(a),
            IrRhs::Construct { args, .. } | IrRhs::Tuple(args) | IrRhs::ArrayLit(args) => self.atoms(args),
            IrRhs::Record(fields) => {
                for (_, a) in fields {
                    self.atom(a);
                }
            }
            IrRhs::RecordUpdate { base, fields } => {
                self.atom(base);
                for (_, a) in fields {
                    self.atom(a);
                }
            }
            IrRhs::FieldGet { base, .. } => self.atom(base),
            IrRhs::MakeClosure { func, captures } => {
                self.func(func);
                self.atoms(captures);
            }
            IrRhs::CallDirect { func, args } => {
                self.func(func);
                self.atoms(args);
            }
            IrRhs::CallIndirect { callee, args } => {
                self.atom(callee);
                self.atoms(args);
            }
            IrRhs::Builtin { args, .. } => self.atoms(args),
            IrRhs::Perform { args, target, .. } => {
                self.atoms(args);
                if let Some(t) = target {
                    self.atom(t);
                }
            }
            IrRhs::Handle(h) => {
                if let Some((_, a)) = &mut h.state {
                    self.atom(a);
                }
                self.closure(&mut h.body);
                if let Some(c) = &mut h.ret {
                    self.closure(c);
                }
                for c in h.clauses.iter_mut() {
                    self.closure(&mut c.handler);
                }
                if let Some(c) = &mut h.finally {
                    self.closure(c);
                }
            }
            IrRhs::Resume { k, args } => {
                self.atom(k);
                self.atoms(args);
            }
            IrRhs::ContractCheck { cond, source, blame, caller, .. } => {
                self.atom(cond);
                *source = 0;
                *blame = Span::DUMMY;
                if caller.is_some() {
                    *caller = Some(Span::DUMMY);
                }
            }
            IrRhs::Expr(e) => self.expr(e),
            IrRhs::Loop { id, body } => {
                self.loop_id(id);
                self.expr(body);
            }
            IrRhs::Assign { var, value } => {
                self.local(var);
                self.atom(value);
            }
            IrRhs::Break { id, value } => {
                self.loop_id(id);
                self.atom(value);
            }
            IrRhs::Continue { id } => self.loop_id(id),
            IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => self.rhs(body),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lam(body: IrExpr, source: u32, span: Span, name: &str) -> Function {
        Function {
            id: FnId(7),
            name: name.into(),
            origin: None,
            kind: FnKind::Lambda,
            captures: vec![],
            params: vec![],
            ret: IrType::String,
            body,
            num_locals: 0,
            source,
            span,
            fbip: None,
            tco: false,
        }
    }

    #[test]
    fn string_literals_that_look_like_positions_are_kept() {
        let a = lam(IrExpr::Atom(Atom::Str("source: 1".into())), 1, Span { start: 3, end: 9 }, "f#lambda1");
        let b = lam(IrExpr::Atom(Atom::Str("source: 2".into())), 2, Span { start: 30, end: 90 }, "f#lambda2");
        let c = lam(IrExpr::Atom(Atom::Str("source: 1".into())), 5, Span { start: 0, end: 1 }, "g#lambda9");
        let mut cl = |f: FnId| f.0;
        assert_ne!(key(&a, &mut cl), key(&b, &mut cl));
        assert_eq!(key(&a, &mut cl), key(&c, &mut cl));
        let s1 = lam(IrExpr::Atom(Atom::Str("Span { start: 1, end: 2 }".into())), 0, Span::DUMMY, "x");
        let s2 = lam(IrExpr::Atom(Atom::Str("Span { start: 5, end: 6 }".into())), 0, Span::DUMMY, "x");
        assert_ne!(key(&s1, &mut cl), key(&s2, &mut cl));
    }

    #[test]
    fn binders_are_alpha_renamed() {
        let mk = |v: u32, cap: u32| {
            let mut f = lam(
                IrExpr::Let { var: LocalId(v), ty: IrType::Int, rhs: IrRhs::Atom(Atom::Local(LocalId(cap))), body: Box::new(IrExpr::Atom(Atom::Local(LocalId(v)))) },
                0,
                Span::DUMMY,
                "l",
            );
            f.captures = vec![(LocalId(cap), IrType::Int)];
            f
        };
        let mut cl = |f: FnId| f.0;
        assert_eq!(key(&mk(4, 2), &mut cl), key(&mk(9, 0), &mut cl));
    }
}
