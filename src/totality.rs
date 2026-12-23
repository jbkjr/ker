//! Conservative totality analysis (rule D1).
//!
//! The walk ([`Walk`], [`frag_of`], [`bind_pattern`]) EXTRACTS a row for
//! each call inside a recursive group (one function that calls itself, or
//! several that call each other): for each parameter of the callee, the
//! parameter of the caller that its argument is or is a part of, or nothing.
//! A strict part is a variable bound under a constructor pattern of the
//! parameter, a field read from it (`t.kids`), or an element of a value that
//! is a part of it: a read through a built-in `Index` instance (these
//! reads are [`Resolved::takes_part`]), what a `for` over a standard
//! collection binds, as its own `Iterable` and `Iterator` impls show
//! ([`Walk::item`]), and a trait use that reaches the function only through built-in
//! structural instances (`xs == ys` on arrays of the type), which calls it
//! on elements of its operands, each in its operand's position
//! ([`DispatchUse::parts`]). A use that reaches it through dispatch any
//! other way (another impl's bound, a generic callee's bound that has no
//! summary, below) is not followed, so it is refused.
//!
//! [`size_change`] DECIDES, by the size-change principle (Lee, Jones and
//! Ben-Amram, "The size-change principle for program termination", POPL
//! 2001): close the rows under composition, and require every row from a
//! member to itself that is its own composition (idempotent) to make some
//! parameter a strict part of itself. Sound because the part order is
//! well-founded: a value is built from values that exist before it, and no
//! part is read through a `Shared` cell (which refuses to store a value that
//! refers back to it) or out of a function. An infinite run would make an
//! infinite sequence of calls inside the group; by Ramsey's theorem some
//! member and some idempotent row of the closure describe infinitely many
//! consecutive stretches of it, and the parameter that row makes a strict
//! part of itself would shrink forever.
//!
//! A value read out of the RESULT of a call is a part of what the call was
//! given when the callee only hands back values it is given
//! ([`Parametric`], [`parametric`]): what the walk knows of each value is a
//! [`Frag`], and a call result is a fresh value whose positions of each
//! such type variable hold what the arguments hold there ([`supplies`]); a
//! pattern, `for`, field or index read reaches those positions ([`read`],
//! [`bind_pattern`]), and anything read above them is fresh. Sound because
//! a terminating call of such a function can return a value of the variable
//! only if one of its arguments held it, so a value read there is one that
//! already existed inside an argument. The same holds of what such a callee
//! hands a function it is given, which is walked with its parameters bound
//! to it, and of a literal array or tuple, whose elements are what the
//! element expressions are. The value an `if`, a `match` or a block chooses
//! is what is true of any one of its arms ([`Frag::join`]): a block's is
//! its tail's, in the scope its `let`s make, and an arm that hands no value
//! on (`return`, `break`, `continue`) is no value at all. A variable a
//! pattern binds where the value it is matched against holds no value is no
//! value either ([`bind_pattern`]), so a choice that takes it is what its
//! other arms are: the `Err` field of a value only `Ok` made, or an element
//! of `[]` or `Nil`. A value holds no value at a position only when its
//! maker is known ([`Walk::maker`]: a constructor, or a function that only
//! hands back what it is given) and none of its parameters' types mentions
//! the variable there ([`Frag::Empty`]); of a value the check knows nothing
//! about, a pattern binds nothing known, never no value.
//!
//! THE ONE RULE ([`Walk::meet`]): the walk accounts for every occurrence
//! of what it is looking for where it meets it, and nowhere else. An
//! occurrence is a node that names the target (by name, or as a trait
//! method or operator whose dispatch may run it), names a function value
//! the walk follows ([`LocalFn`]), or is a lambda. Met as the head of a
//! call, it is called with what the call passes; met as an argument at a
//! slot of a callee outside the group that has a summary for that slot, it
//! is called as the summary says; met in any other way, it is a value that
//! may be called anywhere, on anything. Each node the walk passes, a
//! call's head and a pipe's right-hand call included, is met once, so no
//! use is counted twice or skipped, and every trait dispatch recorded at a
//! node ([`DispatchUse`]) is accounted for at that node
//! ([`Walk::dispatched`]): as calls of the target, or as a refusal.
//!
//! A function of the group handed to a callee outside it, as an argument,
//! is called as that callee's SUMMARY for the slot says ([`Cx::summary`]):
//! one row per way the callee can call what it is handed, each argument a
//! part of the callee's own parameters. Composed with what the hand-over
//! passes, a row is one more call edge of the group, never a direct call
//! (no `decreases` measure covers it). What each such call passes the
//! handed function ([`Walk::handed_calls`]) is, in each parameter, the part
//! of the caller's parameter the row names, or else, when the callee only
//! hands back what it is given, what that parameter is given: the target
//! handed by its name is called with it, and a lambda handed in its place
//! is walked once per row with its parameters bound to it. Sound because a
//! run of the group's calls through the callee is a run of those edges:
//! values are immutable, so a row read off the callee's code holds of a
//! call whenever it happens, even from a closure that outlives the callee.
//! What must not happen is the handed function going somewhere the rows do
//! not describe, so the callee's summary is read by the same walk, with the
//! slot as its target: it has one only if every occurrence of the slot in
//! its code (contracts included) is the head of a call, which is a row, or
//! an argument at a slot that itself has a summary, whose rows compose; any
//! other occurrence (returned, stored, handed to a built-in, an effect or
//! an unknown function, or to a name used in such a way) means none, and
//! the hand-over is refused. Its calls of itself must pass the slot on
//! unchanged in the same position, so every activation calls the same
//! function and the rows are closed under them by composition; and it must
//! not be recursive with other functions.
//!
//! A followed function value (a lambda or a function's name bound by a
//! `let`, a local `fn`, a lambda written in place) is walked where it is
//! used, not where it is written: called, with what the call passes;
//! handed to a callee with a summary, once per row; used in any other way,
//! once with its parameters unknown, which stands for every call made
//! through it anywhere, because what it captures cannot change. One never
//! used never runs and is never walked. A function value walked once with
//! its parameters bound to some values is not walked again with the same
//! values, handed to the same callee, in the same run, since that would
//! record the same calls; past [`MAX_FOLLOWED`] walks the walk gives up.
//!
//! An impl method of the group reaches a generic callee as a dictionary for
//! one of its bounds ([`Walk::bound_hand_over`]): at the bound's own type,
//! or inside the built-in structural instance of it built from the impl,
//! which calls the impl on parts of its operands. The callee's BOUND
//! SUMMARY ([`Cx::bound_summary`]) is a row for each of its calls of the
//! method through a bound of the impl's trait, at the bound's own type,
//! with the call's operands; composed with what the hand-over passes, each
//! is one more call edge, as for a function argument. Through a structural
//! instance, what the hand-over passes is asked what an operator's operand
//! is asked ([`Walk::structural`]), whether it is called or handed over.
//! The callee has one only if every use in its code of a dictionary that
//! may run that trait's impls (the solver's relation,
//! [`crate::infer::implied_traits`]) is such a call, or passes the bound
//! on, at its own type, to a function that has one ([`Walk::bound_use`]).
//! The hand-over's types are known (it passes no bound of its own), so the
//! impls its proof selects are the ones that run; a use in the callee at a
//! type built from the bound's runs whichever instance the caller's types
//! select for that type, which is not read, so it has no summary. A callee
//! that calls itself passes its own bound on to itself, so it has none
//! either. A generic function handed by name with such a dictionary calls
//! the impl as its bound summary says, at each call of it; a trait method
//! handed by name at a known type whose structural instances alone reach
//! the impl is called on parts of its arguments.
//!
//! A dictionary of a trait that shows parts with another (`Display`, with
//! `Show`) also runs that trait's instance at the bound's type wherever the
//! callee shows a value holding ones of that type (`"{[x]}"`), as at run
//! time ([`DispatchUse::dict_shown`]). For it the callee's summary is read
//! the other way round: a row for each such use, of what every part of
//! each operand is a part of (a dict literal's parts being its keys and
//! values); a call at the bound's own type counts only when it calls that
//! method itself.
//!
//! A self-recursive function may instead carry a `decreases` measure,
//! which covers its direct recursive calls in its own code, each compiled
//! with the measure check (at other type arguments, against the measure
//! the callee computes with its own impls): so not one made through a
//! local name, through a callee it was handed to or through dispatch, which
//! are not checked, nor one made from inside a local `fn` or lambda, which
//! is checked against the call that made that function (deeper calls may
//! call it again, so the check does not bound the recursion), and never
//! calls through other members of a group. A function used as a value escapes both: no
//! row and no measure check sees the calls made through it, so it is
//! refused. Rules D2 (matching
//! on negatively recursive types) and D3 (handling self-referential
//! effects) live in the type checker because they need types.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::ast::*;
use crate::resolve::{DefId, DefKind, DispatchUse, LocalId, Res, Resolved, TraitId, UseAt, ValueRef};
use crate::span::{SourceId, Span};

mod parametric;
pub use parametric::Parametric;

/// Which type variables of which functions only hand back values they were
/// given ([`parametric`]).
pub fn parametric(r: &Resolved, t: &crate::infer::Typed) -> Parametric {
    parametric::build(r, t)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DivKey {
    Def(DefId),
    Local(NodeId),
}

#[derive(Clone, Debug, PartialEq)]
pub struct DivReason {
    pub source: SourceId,
    pub span: Span,
    pub message: String,
    /// How to fix it, when the usual advice (a `decreases` clause, or
    /// dropping `total`) does not apply.
    pub fix: Option<String>,
}

/// Why a program is refused whose rounds come back to an answer they gave
/// before (see the driver): `circle` holds the answers, each [`analyze`]
/// of a round, from that answer to the last before it came back. Names
/// the functions that some answers round the circle hold and others do
/// not: whether a function is in the answer is what a type check reads of
/// it, and the reason each answer gives does not count. Where to report
/// it (`entry` when none is found) and what to say.
pub fn unsettled(r: &Resolved, entry: SourceId, circle: &[HashMap<DivKey, DivReason>]) -> (SourceId, Span, String) {
    let mut defs: Vec<DefId> = Vec::new();
    let mut locals = Vec::new();
    for k in circle.iter().flat_map(|a| a.keys()) {
        if circle.iter().any(|a| a.contains_key(k) != circle[0].contains_key(k)) {
            match k {
                DivKey::Def(d) => defs.push(*d),
                DivKey::Local(n) => locals.push((*n, circle.iter().find_map(|a| a.get(k)).map(|x| (x.source, x.span)))),
            }
        }
    }
    defs.sort();
    defs.dedup();
    locals.sort_by_key(|(n, _)| *n);
    locals.dedup_by_key(|(n, _)| *n);
    let mut names: Vec<String> = defs.iter().map(|d| shown(&r.def(*d).name)).collect();
    if !locals.is_empty() {
        names.push(if locals.len() == 1 { "a local function".into() } else { "some local functions".into() });
    }
    let (source, span) = match (defs.first(), locals.first()) {
        (Some(d), _) => (r.def(*d).source, r.fn_decl(*d).map_or(r.def(*d).span, |f| f.name_span)),
        (None, Some((_, Some(at)))) => *at,
        _ => (entry, Span::DUMMY),
    };
    let (subject, finish) = match names.split_last() {
        Some((last, [])) => (last.clone(), "it finishes"),
        Some((last, rest)) => (format!("{} and {last}", rest.join(", ")), "they finish"),
        None => ("these functions".into(), "they finish"),
    };
    let msg = format!(
        "I can't settle whether {subject} might run forever. Whether {finish} decides the types this check reads (whether a trait call finds an impl, which function a dot-call calls), and checking the program again under each answer comes back to an answer it gave before: no answer agrees with the types it leads to."
    );
    (source, span, msg)
}

/// The hint of [`unsettled`]. The usual way round: an impl for a function
/// type that names `total` or `! {}` is found only while the function
/// handed to it is known to finish, and the call it makes then is what
/// makes the function's recursion fail.
pub(crate) const UNSETTLED_HINT: &str = "If a trait call here has an impl only for functions that finish (its type names `total` or `! {}`), write that impl for any effects (`! e`): then the call finds it whether these functions finish or not, and the check settles.";

pub fn analyze(r: &Resolved) -> HashMap<DivKey, DivReason> {
    let mut out = HashMap::new();
    let cx = Cx::new(r);
    let mut walked: HashMap<DefId, Option<(Vec<Member>, GroupWalk)>> = HashMap::new();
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
        if scc.len() > 1 || g.calls(d.id).contains(&d.id) {
            let at = scc.iter().position(|x| *x == d.id).unwrap_or(0);
            // Walked once, at its first member, and judged for each.
            let walk = walked.entry(scc[0]).or_insert_with(|| {
                let members: Option<Vec<Member>> = scc.iter().map(|x| r.fn_decl(*x).map(|fd| Member::of(fd, Target::Def(*x)))).collect();
                members.map(|members| {
                    let walk = GroupWalk::of(&cx, &members);
                    (members, walk)
                })
            });
            let verdict = match walk {
                Some((members, walk)) => walk.judge(r, members, at),
                None => Some((f.name_span, NonTotal::NotStructural)),
            };
            if let Some((span, why)) = verdict {
                let names: Vec<&str> = scc.iter().map(|x| r.def(*x).name.as_str()).collect();
                let fix = fix_for(r, d.id, &scc, &why);
                out.insert(DivKey::Def(d.id), DivReason { source: d.source, span, message: group_message(&names, at, &why), fix });
            }
        }
    }
    // Local functions, wherever the program has code.
    each_code(r, &mut |source, code| match code {
        Code::Block(b) => collect_local(&cx, source, b, &mut Vec::new(), &mut out),
        Code::Expr(e) => collect_local_expr(&cx, source, e, &mut Vec::new(), &mut out),
    });
    out
}

/// A piece of the program's code at the top of [`each_code`].
#[derive(Clone, Copy)]
enum Code<'r> {
    Block(&'r Block),
    Expr(&'r Expr),
}

/// Call `f` on every piece of code the program has, with its source: the
/// body and contracts of each function and impl method, the value of each
/// top-level `let`, the body of each test and prop, each trait's default
/// bodies, and each type's and struct's invariants. Local `fn`s are looked
/// for here, both for whether they finish ([`analyze`]) and for whether
/// their contracts call them back ([`contracts_calling_back`]).
fn each_code<'r>(r: &'r Resolved, f: &mut dyn FnMut(SourceId, Code<'r>)) {
    for d in &r.defs {
        let source = d.source;
        match (&r.item(d.id).kind, d.kind) {
            (ItemKind::Let(l), DefKind::Let) => f(source, Code::Expr(&l.value)),
            (ItemKind::Test(t), _) => f(source, Code::Block(&t.body)),
            (ItemKind::Prop(p), _) => f(source, Code::Block(&p.body)),
            (ItemKind::Trait(t), DefKind::Trait) => {
                for body in t.methods.iter().filter_map(|m| m.default_body.as_ref()) {
                    f(source, Code::Block(body));
                }
            }
            _ if matches!(d.kind, DefKind::Fn | DefKind::ImplMethod) => {
                if let Some(fd) = r.fn_decl(d.id) {
                    f(source, Code::Block(&fd.body));
                    for c in &fd.contracts {
                        f(source, Code::Expr(&c.expr));
                    }
                }
            }
            _ => {}
        }
    }
    for ti in &r.types {
        let Some(d) = ti.def else { continue };
        let invariants = match &r.item(d).kind {
            ItemKind::Type(t) => &t.invariants,
            ItemKind::Struct(st) => &st.invariants,
            _ => continue,
        };
        for inv in invariants {
            f(r.def(d).source, Code::Expr(&inv.expr));
        }
    }
}

#[derive(Clone, Copy)]
enum Target<'a> {
    Def(DefId),
    Local(NodeId),
    Default(&'a crate::infer::Typed, TraitId, u32),
}

impl Target<'_> {
    /// `e` names the target: a function or local `fn` by name, or a trait
    /// default method its use does not select an impl method for. (A trait
    /// method whose dispatch selects the target names it through that
    /// dispatch: [`Walk::dispatched`].)
    fn names(self, r: &Resolved, e: &Expr) -> bool {
        if let Target::Default(typed, tr, i) = self {
            return typed.insts.get(&e.id).is_some_and(|inst| inst.target == crate::infer::Target::Value(ValueRef::Method(tr, i)))
                && r.dispatch(e.id).is_none_or(|u| u.direct.is_none());
        }
        match (self, r.res.get(&e.id)) {
            (Target::Def(d), Some(Res::Value(ValueRef::Def(x)))) => d == *x,
            (Target::Local(b), Some(Res::Local(LocalId(x)))) => b == *x,
            _ => false,
        }
    }
}

/// Every contract in the program that calls back into its own function or
/// a function recursive with it, with where and what to say: checking the
/// contract would call the function, which checks the contract again,
/// without end. The contracts of top-level functions, and of local `fn`s
/// wherever [`analyze`] looks for them. Which calls these are depends on
/// the types (the impl a dispatch selects, the function a dot-call calls),
/// so the driver asks once the program is settled and no type check reads
/// the answer.
pub fn contracts_calling_back(r: &Resolved) -> Vec<(SourceId, Span, String)> {
    let mut out = Vec::new();
    let mut guard = |source: SourceId, f: &FnDecl, key: DivKey| {
        for c in &f.contracts {
            out.extend(contract_calls_back(r, f, c, key).into_iter().map(|(span, msg)| (source, span, msg)));
        }
    };
    for d in &r.defs {
        if let Some(f) = r.fn_decl(d.id) {
            guard(d.source, f, DivKey::Def(d.id));
        }
    }
    each_local_fn(r, &mut |source, f| guard(source, f, DivKey::Local(f.id)));
    out
}

/// Call `f` on every local `fn` of the program with its source, wherever
/// the program has code ([`each_code`]).
fn each_local_fn<'r>(r: &'r Resolved, f: &mut dyn FnMut(SourceId, &'r FnDecl)) {
    fn in_expr<'r>(e: &'r Expr, f: &mut dyn FnMut(&'r Stmt)) {
        for_each_child(e, &mut |c| match c {
            Child::Expr(x) => in_expr(x, f),
            Child::Block(b) => crate::infer::for_each_stmt(b, f),
        });
    }
    each_code(r, &mut |source, code| {
        let mut each = |s: &'r Stmt| {
            if let Stmt::Fn(fd) = s {
                f(source, fd);
            }
        };
        match code {
            Code::Block(b) => crate::infer::for_each_stmt(b, &mut each),
            Code::Expr(e) => in_expr(e, &mut each),
        }
    });
}

/// The places where contract `c` of function `f` (`key`) calls back into
/// `f` or a function recursive with it, each with its message. A call is
/// one by a trait dispatch whose selected impl is in the group, a mention
/// of such a function by name, or a direct call of one
/// ([`Resolved::direct_callee`], a dot-call included).
fn contract_calls_back(r: &Resolved, f: &FnDecl, c: &Contract, key: DivKey) -> Vec<(Span, String)> {
    let mut hits: Vec<(Span, String)> = Vec::new();
    let hit = |span: Span, name: String, hits: &mut Vec<(Span, String)>| {
        if !hits.iter().any(|(_, n)| *n == name) {
            hits.push((span, name));
        }
    };
    // The dispatch-augmented graph: a trait method (or operator) whose
    // selected impl is in the group is a call into the group (review S3).
    let g = r.graph_with_dispatch();
    let in_group = |y: DefId| matches!(key, DivKey::Def(d) if g.scc(d).contains(&y));
    let name_of = |y: DefId| if matches!(key, DivKey::Def(d) if d == y) { f.name.clone() } else { r.def(y).name.clone() };
    if let DivKey::Def(_) = key {
        visit_expr_dispatches(r, &c.expr, &mut |span, u| {
            if let Some(y) = u.all.iter().copied().find(|y| in_group(*y)) {
                hit(span, name_of(y), &mut hits);
            }
        });
    }
    visit_expr(&c.expr, &mut |x| {
        let named = match (&x.kind, r.res.get(&x.id)) {
            (ExprKind::Var(_), Some(Res::Value(ValueRef::Def(y)))) if in_group(*y) => Some(name_of(*y)),
            (ExprKind::Var(_), Some(Res::Local(LocalId(b)))) if matches!(key, DivKey::Local(own) if *b == own) => Some(f.name.clone()),
            // A call by name is the name's mention, met as such.
            _ if x.resolved_call_parts(r).is_some_and(|(h, _)| matches!(h.kind, ExprKind::Var(_))) => None,
            _ => match r.direct_callee(x) {
                Some(crate::resolve::DirectCallee::Def(y)) if in_group(y) => Some(name_of(y)),
                Some(crate::resolve::DirectCallee::Local(b)) if matches!(key, DivKey::Local(own) if b == own) => Some(f.name.clone()),
                _ => None,
            },
        };
        if let Some(name) = named {
            hit(x.span, name, &mut hits);
        }
    });
    hits.into_iter()
        .map(|(span, name)| {
            let msg = if name == f.name {
                format!("This `{}` calls `{}` itself. Contracts must be pure and total, but checking it would call `{}`, which checks the contract again, forever.", c.kind.as_str(), name, name)
            } else {
                format!("This `{}` calls `{}`, which is recursive with `{}`. Contracts must be pure and total, but checking it could call `{}` again, forever.", c.kind.as_str(), name, f.name, f.name)
            };
            (span, msg)
        })
        .collect()
}

/// The hint of a contract that calls back into its function.
pub(crate) const CONTRACT_CALLS_BACK_HINT: &str = "State the contract with non-recursive helper functions (or none).";

/// Analyse every local `fn` declared anywhere in `b` (review F4: one linear
/// walk; each block is entered exactly once), `scope` holding the function
/// binders in scope where `b` starts, in the order they are declared.
fn collect_local<'r>(cx: &Cx<'r>, source: SourceId, b: &'r Block, scope: &mut Vec<Scoped<'r>>, out: &mut HashMap<DivKey, DivReason>) {
    let r = cx.r;
    let outer = scope.len();
    for s in &b.stmts {
        match s {
            Stmt::Fn(f) => {
                if refers_to(r, &f.body, Target::Local(f.id)) {
                    let member = Member { scope: scope.clone(), ..Member::of(f, Target::Local(f.id)) };
                    if let Some((span, why)) = non_total(cx, &[member], 0) {
                        out.insert(DivKey::Local(f.id), DivReason { source, span, message: non_total_message(&f.name, &why), fix: None });
                    }
                }
                // In scope in its own code and after it.
                scope.push(Scoped::Fn(f));
                for c in &f.contracts {
                    collect_local_expr(cx, source, &c.expr, scope, out);
                }
                collect_local(cx, source, &f.body, scope, out);
            }
            Stmt::Let { pat, value, .. } => {
                collect_local_expr(cx, source, value, scope, out);
                if let PatKind::Var(_) = pat.kind {
                    scope.push(Scoped::Let(pat.id, value));
                }
            }
            _ => s.exprs().for_each(|e| collect_local_expr(cx, source, e, scope, out)),
        }
    }
    if let Some(t) = &b.tail {
        collect_local_expr(cx, source, t, scope, out);
    }
    scope.truncate(outer);
}

fn collect_local_expr<'r>(cx: &Cx<'r>, source: SourceId, e: &'r Expr, scope: &mut Vec<Scoped<'r>>, out: &mut HashMap<DivKey, DivReason>) {
    for_each_child(e, &mut |c| match c {
        Child::Expr(x) => collect_local_expr(cx, source, x, scope, out),
        Child::Block(b) => collect_local(cx, source, b, scope, out),
    });
}

/// A binder in scope where a local `fn` is declared that may hold a
/// function: a local `fn`, or a `let` of a name (which holds one when
/// [`Walk::local_fn`] takes its value).
#[derive(Clone, Copy)]
enum Scoped<'r> {
    Fn(&'r FnDecl),
    Let(NodeId, &'r Expr),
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
        ExprKind::Unary(_, x)
        | ExprKind::Assert(x)
        | ExprKind::Ascribe(x, _)
        | ExprKind::NamedArg { value: x, .. }
        | ExprKind::Comprehension { body: x, .. } => f(Child::Expr(x)),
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
        ExprKind::Int(_)
        | ExprKind::BigInt(_)
        | ExprKind::Float(_)
        | ExprKind::Str(_)
        | ExprKind::Bool(_)
        | ExprKind::Unit
        | ExprKind::Var(_)
        | ExprKind::Ctor(_)
        | ExprKind::Hole(_)
        | ExprKind::Break
        | ExprKind::Continue
        | ExprKind::Return(None)
        | ExprKind::Placeholder => {}
    }
}

/// Pre-order visit of every expression, local `fn` bodies included.
pub fn visit_expr(e: &Expr, f: &mut dyn FnMut(&Expr)) {
    walk_expr(e, true, f)
}

pub fn visit_block(b: &Block, f: &mut dyn FnMut(&Expr)) {
    walk_block(b, 0, true, f)
}

/// [`visit_block`] from statement `start` on (the rest of a block after a
/// `with`).
pub fn visit_block_from(b: &Block, start: usize, f: &mut dyn FnMut(&Expr)) {
    walk_block(b, start, true, f)
}

/// [`visit_expr`] without the bodies of the local `fn`s declared inside:
/// each is code of its own (`CallableId::Local`).
pub fn visit_own_expr(e: &Expr, f: &mut dyn FnMut(&Expr)) {
    walk_expr(e, false, f)
}

/// [`visit_block`] without the bodies of the local `fn`s declared inside.
pub fn visit_own_block(b: &Block, f: &mut dyn FnMut(&Expr)) {
    walk_block(b, 0, false, f)
}

fn walk_expr(e: &Expr, local_fns: bool, f: &mut dyn FnMut(&Expr)) {
    f(e);
    for_each_child(e, &mut |c| match c {
        Child::Expr(x) => walk_expr(x, local_fns, f),
        Child::Block(b) => walk_block(b, 0, local_fns, f),
    });
}

fn walk_block(b: &Block, start: usize, local_fns: bool, f: &mut dyn FnMut(&Expr)) {
    for s in &b.stmts[start.min(b.stmts.len())..] {
        match s {
            Stmt::Fn(fd) if local_fns => {
                for c in &fd.contracts {
                    walk_expr(&c.expr, local_fns, f);
                }
                walk_block(&fd.body, 0, local_fns, f);
            }
            _ => s.exprs().for_each(|e| walk_expr(e, local_fns, f)),
        }
    }
    if let Some(t) = &b.tail {
        walk_expr(t, local_fns, f);
    }
}

/// A trait dispatch's callback: the span of the use and its dispatch.
pub type OnDispatch<'f, 'r> = dyn FnMut(Span, &'r crate::resolve::DispatchUse) + 'f;

/// Visit every trait dispatch in `e`: each expression's own, as an
/// interpolated part and as an index of an assignment, and each compound
/// assignment's (on its target).
pub fn visit_expr_dispatches<'r>(r: &'r Resolved, e: &Expr, f: &mut OnDispatch<'_, 'r>) {
    walk_expr_dispatches(r, e, true, f)
}

/// Block counterpart to [`visit_expr_dispatches`].
pub fn visit_block_dispatches<'r>(r: &'r Resolved, b: &Block, f: &mut OnDispatch<'_, 'r>) {
    walk_block_dispatches(r, b, true, f)
}

/// [`visit_expr_dispatches`] without the local `fn`s declared inside.
pub fn visit_own_expr_dispatches<'r>(r: &'r Resolved, e: &Expr, f: &mut OnDispatch<'_, 'r>) {
    walk_expr_dispatches(r, e, false, f)
}

/// [`visit_block_dispatches`] without the local `fn`s declared inside.
pub fn visit_own_block_dispatches<'r>(r: &'r Resolved, b: &Block, f: &mut OnDispatch<'_, 'r>) {
    walk_block_dispatches(r, b, false, f)
}

fn walk_expr_dispatches<'r>(r: &'r Resolved, e: &Expr, local_fns: bool, f: &mut OnDispatch<'_, 'r>) {
    for at in [crate::resolve::UseAt::Expr, crate::resolve::UseAt::Interp, crate::resolve::UseAt::Place] {
        if let Some(u) = r.dispatch_at(e.id, at) {
            f(e.span, u);
        }
    }
    for_each_child(e, &mut |c| match c {
        Child::Expr(x) => walk_expr_dispatches(r, x, local_fns, f),
        Child::Block(b) => walk_block_dispatches(r, b, local_fns, f),
    });
}

fn walk_block_dispatches<'r>(r: &'r Resolved, b: &Block, local_fns: bool, f: &mut OnDispatch<'_, 'r>) {
    for s in &b.stmts {
        match s {
            Stmt::Fn(fd) if local_fns => {
                for c in &fd.contracts {
                    walk_expr_dispatches(r, &c.expr, local_fns, f);
                }
                walk_block_dispatches(r, &fd.body, local_fns, f);
            }
            Stmt::Assign { target, op: Some(_), span, .. } => {
                if let Some(u) = r.dispatch(target.id) {
                    f(*span, u);
                }
                s.exprs().for_each(|e| walk_expr_dispatches(r, e, local_fns, f));
            }
            _ => s.exprs().for_each(|e| walk_expr_dispatches(r, e, local_fns, f)),
        }
    }
    if let Some(t) = &b.tail {
        walk_expr_dispatches(r, t, local_fns, f);
    }
}

/// The expression whose value block `b` is: its tail, when none of its
/// statements is a `with`. The rest of a block after `with f()` is a
/// function handed to `f`, and the block's value is what `f` hands back,
/// which the walk does not know; a name in the tail is then a use of that
/// function as a value. Asked wherever the walk asks which function an
/// expression is (the head of a call, an argument handed on) and what a
/// block's value is ([`block_value`]).
fn block_tail(b: &Block) -> Option<&Expr> {
    if b.stmts.iter().any(|s| matches!(s, Stmt::With { .. })) {
        return None;
    }
    b.tail.as_deref()
}

fn refers_to(r: &Resolved, b: &Block, t: Target<'_>) -> bool {
    let mut found = false;
    visit_block(b, &mut |e| {
        if matches!(e.kind, ExprKind::Var(_)) && t.names(r, e) {
            found = true;
        }
    });
    found
}

/// Binder → the value it holds ([`Frag`]).
type Vals = HashMap<NodeId, Frag>;

/// What one run of the walk knows of the binders in scope: the value each
/// holds, and the followed function value each is bound to ([`Closure`]).
/// It is lexical: a block, a match arm and a run of a function's code each
/// extend a copy of their own, so a binding made in one run is never seen
/// by another.
#[derive(Clone, Default)]
struct SubEnv<'r> {
    vals: Vals,
    fns: HashMap<NodeId, Rc<Closure<'r>>>,
}

/// What the walk knows a value is.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Frag {
    /// Parameter `.0` of the function walked, or a part of it (a strict
    /// one: `.1`).
    At(usize, bool),
    /// A value no part of any parameter, of type `ty` over some variables,
    /// each of which holds what `vars` says: what something that only hands
    /// back what it is given makes ([`Walk::maker`]: a call of such a
    /// function, a constructor applied, a literal array, tuple or record),
    /// what such a function hands a callback, or an expression of a type
    /// with no variable in it that the walk knows nothing else of. What is
    /// read out of it at a variable's position is what that variable holds;
    /// anything read above one is fresh. Its type is never a variable
    /// alone: a value made as one is what that variable holds
    /// ([`Frag::of`]).
    Fresh { ty: Rc<crate::types::Ty>, vars: Rc<Vec<Option<Frag>>> },
    /// No value at all: what a variable of a value [`Walk::maker`] makes
    /// holds when no parameter's type mentions it, as the element of
    /// `Nil` or of `[]`, what `return`, `break` and `continue` hand on, and
    /// what a pattern matched against it binds ([`bind_pattern`]). Every
    /// strict part of it is a part of anything. A value itself, `[]`
    /// or `Nil` included, is never this: it is made.
    Empty,
}

impl Frag {
    /// What a value of type `ty` holds, its variables holding `vars`: only
    /// at the variables `ty` mentions, since nothing can be read out of it
    /// at any other.
    fn of(ty: &crate::types::Ty, vars: &Rc<Vec<Option<Frag>>>) -> Option<Frag> {
        match ty {
            crate::types::Ty::Gen(k) => vars.get(*k as usize).cloned().flatten(),
            _ => {
                let held = |k: usize| parametric::mentions(ty, k as u32);
                let vars = if vars.iter().enumerate().all(|(k, v)| v.is_none() || held(k)) {
                    vars.clone()
                } else {
                    Rc::new(vars.iter().enumerate().map(|(k, v)| v.clone().filter(|_| held(k))).collect())
                };
                Some(Frag::Fresh { ty: Rc::new(ty.clone()), vars })
            }
        }
    }

    /// The parameter it is a part of.
    fn at(f: Option<Frag>) -> Option<(usize, bool)> {
        match f {
            Some(Frag::At(i, s)) => Some((i, s)),
            _ => None,
        }
    }

    /// What is true of a value that is any one of `fs` (the arms of a
    /// choice, or every value a callee may hand back): nothing known if any
    /// is unknown, and nothing known if there are none.
    fn join(fs: impl IntoIterator<Item = Option<Frag>>) -> Option<Frag> {
        let mut out: Option<Frag> = None;
        for f in fs {
            let f = f?;
            out = Some(match out {
                None => f,
                Some(a) => Frag::either(a, f)?,
            });
        }
        out
    }

    /// What is true of a value that is `a` or `b`, two values of one type.
    /// No value passes over to the other side. Parts of one parameter are
    /// a part of it, strict if both are; of two parameters, nothing known.
    /// A part of parameter `i` or a made value is made as the made value
    /// is, but each of its variables holds also a strict part of `i`: what
    /// is read out of a part of `i` is a strict part of `i`, wherever it is
    /// read. The value itself is no part of anything, as a made value is
    /// not. Two made values are read side by side ([`Frag::beside`]).
    fn either(a: Frag, b: Frag) -> Option<Frag> {
        Some(match (a, b) {
            (Frag::Empty, f) | (f, Frag::Empty) => f,
            (a, b) if a == b => a,
            (Frag::At(i, s), Frag::At(j, t)) => (i == j).then_some(Frag::At(i, s && t))?,
            (Frag::At(i, _), Frag::Fresh { ty, vars }) | (Frag::Fresh { ty, vars }, Frag::At(i, _)) => {
                let part = |k: usize, v: &Option<Frag>| match v {
                    Some(v) if parametric::mentions(&ty, k as u32) => Frag::either(v.clone(), Frag::At(i, true)),
                    v => v.clone(),
                };
                let vars = Rc::new(vars.iter().enumerate().map(|(k, v)| part(k, v)).collect());
                Frag::Fresh { ty, vars }
            }
            (Frag::Fresh { ty: t1, vars: v1 }, Frag::Fresh { ty: t2, vars: v2 }) => {
                if t1 == t2 {
                    let vars = v1.iter().zip(v2.iter()).map(|(x, y)| Frag::join([x.clone(), y.clone()])).collect();
                    return Some(Frag::Fresh { ty: t1, vars: Rc::new(vars) });
                }
                // Read as any made value is: a variable at the top, where
                // the two do not line up, is what it holds (nothing known).
                let mut vars = Vec::new();
                let ty = Frag::beside(&t1, &v1, &t2, &v2, &mut vars);
                return Frag::of(&ty, &Rc::new(vars));
            }
        })
    }

    /// The skeleton of a value made as `t1` (its variables holding `v1`) or
    /// as `t2` (holding `v2`), its variables pushed onto `vars`: where both
    /// are the same constructor, that constructor over what its arguments
    /// are side by side (two closed records with the same labels, field
    /// by field of one label); where either is a variable, a variable holding
    /// what the two sides hold there, joined; anywhere else (no two arms of
    /// one type differ so), a variable holding nothing known.
    fn beside(t1: &crate::types::Ty, v1: &Rc<Vec<Option<Frag>>>, t2: &crate::types::Ty, v2: &Rc<Vec<Option<Frag>>>, vars: &mut Vec<Option<Frag>>) -> crate::types::Ty {
        use crate::types::Ty;
        let var = |f: Option<Frag>, vars: &mut Vec<Option<Frag>>| {
            vars.push(f);
            Ty::Gen(vars.len() as u32 - 1)
        };
        let all = |a1: &[Ty], a2: &[Ty], vars: &mut Vec<Option<Frag>>| a1.iter().zip(a2).map(|(x, y)| Frag::beside(x, v1, y, v2, vars)).collect::<Vec<Ty>>();
        match (t1, t2) {
            (Ty::Gen(_), _) | (_, Ty::Gen(_)) => var(Frag::join([Frag::of(t1, v1), Frag::of(t2, v2)]), vars),
            _ if t1 == t2 && !t1.has_gen() => t1.clone(),
            (Ty::Con(c1, a1), Ty::Con(c2, a2)) if c1 == c2 && a1.len() == a2.len() => Ty::Con(c1.clone(), all(a1, a2, vars)),
            (Ty::Tuple(a1), Ty::Tuple(a2)) if a1.len() == a2.len() => Ty::Tuple(all(a1, a2, vars)),
            (Ty::Record(r1), Ty::Record(r2)) => {
                // A record is its fields by label, as [`read`] and
                // [`supplies`] find them, whatever order they were written in.
                let ((mut f1, tail1), (mut f2, tail2)) = (r1.row_parts(), r2.row_parts());
                f1.sort_by(|a, b| a.0.cmp(&b.0));
                f2.sort_by(|a, b| a.0.cmp(&b.0));
                if tail1 != Ty::RowEmpty || tail2 != Ty::RowEmpty || f1.len() != f2.len() || f1.iter().zip(&f2).any(|((l, x), (m, y))| l != m || x.len() != y.len()) {
                    return var(None, vars);
                }
                let fields = f1.iter().zip(&f2).map(|((l, x), (_, y))| (l.clone(), all(x, y, vars))).collect();
                Ty::Record(Box::new(Ty::row(fields, Ty::RowEmpty)))
            }
            _ => var(None, vars),
        }
    }
}

struct Call {
    args: Vec<Option<(usize, bool)>>,
    span: Span,
    /// Made through trait dispatch rather than by name.
    dispatched: bool,
    /// Inside the body (or contracts) of a nested local `fn`.
    in_local_fn: bool,
    /// Not a direct call, where no `decreases` measure is checked. A direct
    /// call's head is the function's bare name (or a local `fn`'s), or a
    /// dot-call inference resolved to it ([`Resolved::direct_callee`]);
    /// any other head is indirect: a local name bound to it (`let render =
    /// show`), a block whose tail is it (`{ f }(n)`), an ascribed value
    /// (`(f: T)(n)`). The prover (`src/contracts/prover.rs`), which proves
    /// the measure decreases at direct calls, and lowering
    /// (`src/lower/desugar.rs`, `decreases_check`), which compiles the
    /// measure check into them, ask the same function.
    indirect: Option<NotDirect>,
    /// Made by a callee the function was handed to, as its summary says
    /// (the span is the hand-over's): also never a direct call.
    edge: bool,
    /// Made by a callee the function was handed to, or inside a lambda
    /// handed to one: that callee.
    handed: Option<Handed>,
}

/// The callee a function or lambda was handed to, and why it has no
/// summary for that slot when it has none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Handed {
    to: DefId,
    why: Option<NoSummary>,
    /// Handed over not as an argument but as the dictionary `to` is passed
    /// for a bound of this trait.
    via: Option<TraitId>,
}

/// How a function is met other than as a direct call ([`Call::indirect`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NotDirect {
    /// Through a local name bound to it (`let again = f`).
    Alias,
    /// As the value a block ends in (`{ f }(n)`) or an ascribed value
    /// (`(f: T)(n)`) at the head of a call.
    Wrapped,
}

/// Why a recursive function is not known to terminate.
#[derive(Clone, Debug, PartialEq, Eq)]
enum NonTotal {
    /// No argument position shrinks structurally at every call (or the
    /// walk saw no call, or a member of a group carries a measure).
    NotStructural,
    /// The calls around this cycle of members (indices into the group, the
    /// function judged first) compose to a row in which nothing shrinks.
    Cycle(Vec<usize>),
    /// The closure of the group's calls is past its budget ([`too_large`]).
    TooLarge,
    /// Following the local functions and lambdas it uses takes more than
    /// [`MAX_FOLLOWED`] walks of their code.
    TooManyRuns,
    /// The function is used as a first-class value.
    FirstClass,
    /// A measured function calls itself by its name from inside a local
    /// `fn` or closure. The call's measure is checked when it runs, but
    /// against the call that made the local function, which may be called
    /// again from deeper calls, so the check does not bound the recursion.
    UncheckedLocal,
    /// A measured function calls itself other than by its name: as `.0`
    /// says ([`NotDirect`]), or (`None`) from a function it is handed to
    /// inside a local function. No measure is checked there.
    UncheckedCall(Option<NotDirect>),
    /// The function reaches itself through trait dispatch inside another
    /// function (a generic callee's bound, or another impl's bound).
    ViaDispatch,
    /// A measured function calls itself through trait dispatch, where its
    /// `decreases` measure is not checked.
    UncheckedDispatch,
    /// The function is handed to `to` (as messages name it), which has no
    /// summary for that slot (or for its bound of trait `via`).
    Kept { to: String, why: NoSummary, via: Option<String> },
    /// The calls made through a hand-over to `to` pass nothing structurally
    /// smaller: by `to` itself (`edge`), through its bound of trait `via`
    /// or as an argument, or inside a lambda handed to it.
    Handed { to: String, why: Option<NoSummary>, edge: bool, via: Option<String> },
    /// A measured function is handed to `to`, which calls it where its
    /// `decreases` measure is not checked.
    UncheckedHandOver { to: String, via: Option<String> },
}

/// A definition as messages name it: a hidden default-value function by
/// what it computes.
fn shown(name: &str) -> String {
    crate::resolve::default_value_name(name).unwrap_or_else(|| format!("`{name}`"))
}

fn non_total_message(name: &str, why: &NonTotal) -> String {
    let name = shown(name);
    match why {
        NonTotal::NotStructural | NonTotal::Cycle(_) => format!("{} calls itself here, but I can't see an argument that gets structurally smaller, so it might run forever.", name),
        NonTotal::TooLarge => format!("{} is recursive through more combinations of its calls than I can follow (over {} distinct ways its arguments can relate, which relate over {} parameters in all), so I can't show that it finishes; it might run forever.", name, grouped(MAX_ROWS), grouped(MAX_CELLS)),
        NonTotal::TooManyRuns => format!("{} uses more local functions and lambdas than I can follow (over {} walks of their code), so I can't show that it finishes; it might run forever.", name, MAX_FOLLOWED),
        NonTotal::FirstClass => format!("{} uses itself as a value here (not a direct call), so neither a shrinking argument nor a `decreases` measure can account for the calls made through it; it might run forever.", name),
        NonTotal::UncheckedLocal => format!("{} calls itself here from inside a local `fn` or closure. Its `decreases` measure is checked there when the call runs, but against the call that made the local function, which may be called again from deeper calls, so the check does not show that it finishes; it might run forever.", name),
        NonTotal::UncheckedCall(how) => {
            let how = match how {
                Some(NotDirect::Alias) => "through a local name bound to it rather than by its own name",
                Some(NotDirect::Wrapped) => "through a block or an ascription that ends in its name, not by its name alone",
                None => "from a function it is handed to",
            };
            format!("{} calls itself here {}, where its `decreases` measure is not checked, so it might run forever.", name, how)
        }
        NonTotal::ViaDispatch => format!("{} can reach itself here through trait dispatch inside another function, so I can't see an argument that gets structurally smaller; it might run forever.", name),
        NonTotal::UncheckedDispatch => format!("{} calls itself here through trait dispatch, where its `decreases` measure is not checked, so it might run forever.", name),
        NonTotal::Kept { to, why, via } => format!("{} is handed to {} here{}, {}, so I can't follow the calls made through it; it might run forever.", name, to, through(to, via), why.phrase()),
        NonTotal::Handed { to, edge: true, via, .. } => format!("{} is handed to {} here{}, and {} calls it on something I can't show is structurally smaller than what {} was given, so it might run forever.", name, to, through(to, via), to, name),
        NonTotal::Handed { to, why: None, .. } => format!("{} calls itself here, in a function handed to {}, but I can't see an argument that gets structurally smaller, so it might run forever.", name, to),
        NonTotal::Handed { to, why: Some(why), .. } => format!("{} calls itself here, in a function handed to {}, {}, so I can't see an argument that gets structurally smaller; it might run forever.", name, to, why.phrase()),
        NonTotal::UncheckedHandOver { to, via } => format!("{} is handed to {} here{}, which calls it where its `decreases` measure is not checked, so it might run forever.", name, to, through(to, via)),
    }
}

/// How a function was handed over: through the callee's bound of a trait,
/// or (nothing to say) as an argument.
fn through(to: &str, via: &Option<String>) -> String {
    via.as_ref().map(|tr| format!(" through the `{tr}` bound of {to}")).unwrap_or_default()
}

/// The message for member `at` of a recursive group of `names`.
fn group_message(names: &[&str], at: usize, why: &NonTotal) -> String {
    match why {
        NonTotal::Cycle(c) if c.len() > 1 => {
            let n: Vec<String> = c.iter().map(|i| shown(names[*i])).collect();
            let mut s = format!("{} calls {} here", n[0], n[1]);
            for k in 1..n.len() - 1 {
                s += &format!(", {} calls {}", n[k], n[k + 1]);
            }
            format!("{s}, and {} calls {} back, with no argument structurally smaller around that cycle, so it might run forever.", n[n.len() - 1], n[0])
        }
        NonTotal::NotStructural if names.len() > 1 => {
            let others: Vec<String> = names.iter().enumerate().filter(|(i, _)| *i != at).map(|(_, x)| shown(x)).collect();
            format!("{} is mutually recursive with {}, and I can't find an argument that gets structurally smaller on every call around the cycle, so it might run forever.", shown(names[at]), others.join(", "))
        }
        _ => non_total_message(names[at], why),
    }
}

/// How to fix a refusal where the usual advice (a `decreases` clause, or
/// dropping `total`) does not apply: in an impl of a method its trait
/// declares `total`, which can do neither; for a use through another
/// function's bound, which a measure does not cover; and in a group of
/// several functions, where a measure is not checked.
fn fix_for(r: &Resolved, d: DefId, group: &[DefId], why: &NonTotal) -> Option<String> {
    let total_method = (r.def(d).kind == DefKind::ImplMethod)
        .then(|| r.impls.iter().find_map(|i| Some((i.trait_id?, &i.methods.iter().find(|(_, m)| *m == d)?.0))))
        .flatten()
        .and_then(|(t, name)| {
            let tr = r.trait_(t);
            tr.methods.iter().find(|m| m.name == *name && m.is_total).map(|m| format!("`{}` declares `{}` total, so every impl of it must finish, and neither a `decreases` clause nor dropping `total` applies to it", tr.name, m.name))
        });
    let method = impl_method(r, d).map_or_else(|| "the method".to_string(), |(_, m)| format!("`{m}`"));
    let what: std::borrow::Cow<str> = match why {
        NonTotal::ViaDispatch => match impl_method(r, d) {
            Some(_) => format!("call {method} on the parts here yourself (or the operator or `show` that runs it) rather than passing them to another function that reaches it through its trait").into(),
            None => "call it directly on the parts here rather than through a trait method that calls it back".into(),
        },
        NonTotal::FirstClass => "call it on parts of its arguments rather than using it as a value".into(),
        NonTotal::Kept { to, via: Some(bound), .. } => {
            format!("call {method} on the parts here yourself rather than passing them to {to}, or make {to} call the method of its `{bound}` bound only directly on its own parameters, or pass the bound on only to functions that do").into()
        }
        NonTotal::Kept { .. } => "call it on parts of its arguments yourself, or hand it only to functions that just call it on what they are given (such as `map` or `fold`)".into(),
        // Orders matter only to functions of more than one parameter.
        NonTotal::TooLarge if group.iter().any(|m| r.fn_decl(*m).is_some_and(|f| f.params.len() > 1)) => "pass the arguments on in fewer different orders, or split the functions that call each other into smaller groups".into(),
        NonTotal::TooLarge => "split the functions that call each other into smaller groups".into(),
        NonTotal::TooManyRuns => "move some of the local functions it uses to the top level".into(),
        NonTotal::UncheckedLocal => "call it by its name in its own code, outside any local `fn` or closure, where its `decreases` measure is checked against the call it is made from".into(),
        NonTotal::UncheckedCall(_) => "call it by its name alone in its own code, where its `decreases` measure is checked".into(),
        NonTotal::UncheckedDispatch => "move the recursion into a function that calls itself by its name, where its `decreases` measure is checked".into(),
        NonTotal::UncheckedHandOver { .. } => "call it directly, where its `decreases` measure is checked, rather than handing it to another function to call".into(),
        NonTotal::Handed { .. } if total_method.is_some() => "call it, or let the function you hand it to call it, on parts of its arguments (what a pattern binds, a field, an element) rather than on values built from them".into(),
        // A measure is checked only where a function calls itself by name.
        NonTotal::Handed { to, via: None, .. } => format!("call it directly in its own code, with a `decreases` measure that shrinks on every call, instead of handing it, or a function that calls it, to {to}").into(),
        NonTotal::Handed { .. } => return None,
        NonTotal::NotStructural | NonTotal::Cycle(_) if total_method.is_some() => "call it on parts of its arguments (what a pattern binds, a field, an element) rather than on values built from them".into(),
        NonTotal::NotStructural | NonTotal::Cycle(_) if group.len() > 1 => "pass parts of the parameters (what a pattern binds, a field, an element) so that some argument is smaller each time around the cycle, or drop `total` from `total fn`; a `decreases` measure covers only a function that calls itself".into(),
        NonTotal::NotStructural | NonTotal::Cycle(_) => return None,
    };
    Some(match (total_method, why) {
        (Some(m), _) => format!("{what}: {m}"),
        (None, NonTotal::ViaDispatch | NonTotal::FirstClass | NonTotal::TooLarge | NonTotal::TooManyRuns | NonTotal::Kept { .. } | NonTotal::Handed { .. } | NonTotal::UncheckedLocal | NonTotal::UncheckedCall(_) | NonTotal::UncheckedDispatch) => format!("{what}, or drop `total` from `total fn`"),
        (None, _) => what.to_string(),
    })
}

/// Defaults share a trait DefId, so a trait-level SCC cannot tell a
/// sibling call from recursion. Follow the typed method references after
/// dispatch, keeping explicit overrides separate from inherited bodies.
pub(crate) fn default_divergence<'r>(
    r: &'r Resolved,
    typed: &'r crate::infer::Typed,
    tr: TraitId,
    i: u32,
    method: &'r OpSig,
) -> Option<(Span, String)> {
    let body = method.default_body.as_ref()?;
    let target = Target::Default(typed, tr, i);
    let mut recursive = false;
    let mut seen = std::collections::HashSet::new();
    let mut pending = vec![(body, None)];
    while let Some((block, via)) = pending.pop() {
        let mut failure = None;
        visit_block_dispatches(r, block, &mut |span, u| {
            for &d in &u.all {
                if seen.insert(ValueRef::Def(d)) {
                    if let Some(b) = r.fn_decl(d).map(|f| &f.body) {
                        pending.push((b, via.or(Some(span))));
                    }
                }
            }
        });
        visit_block(block, &mut |e| {
            if target.names(r, e) {
                if let Some(span) = via {
                    failure = Some((span, non_total_message(&method.name, &NonTotal::ViaDispatch)));
                } else {
                    recursive = true;
                }
                return;
            }
            let Some(crate::infer::Target::Value(v)) = typed.insts.get(&e.id).map(|inst| inst.target) else { return };
            let v = r.dispatch(e.id).and_then(|u| u.direct).map(ValueRef::Def).unwrap_or(v);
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
    let member = Member { target, contracts: &[], body, params: params.to_vec(), name_span: method.span, measured: false, scope: Vec::new() };
    let (span, why) = non_total(&Cx::new(r), &[member], 0)?;
    Some((span, non_total_message(&method.name, &why)))
}

/// A member of a recursive group: what names it, and what the walk reads.
struct Member<'a> {
    target: Target<'a>,
    contracts: &'a [Contract],
    body: &'a Block,
    params: Vec<NodeId>,
    name_span: Span,
    /// It carries a `decreases` measure.
    measured: bool,
    /// For a local `fn`, the function binders in scope where it is
    /// declared ([`collect_local`]).
    scope: Vec<Scoped<'a>>,
}

impl<'a> Member<'a> {
    fn of(f: &'a FnDecl, target: Target<'a>) -> Self {
        let measured = f.contracts.iter().any(|c| c.kind == ContractKind::Decreases);
        Member { target, contracts: &f.contracts, body: &f.body, params: f.params.iter().map(|p| p.id).collect(), name_span: f.name_span, measured, scope: Vec::new() }
    }
}

/// Whether the recursive group `members` (one member for a function that
/// calls itself) is known to terminate, judged for member `at`: `None` when
/// its calls pass the size-change criterion ([`size_change`]) or a lone
/// member's `decreases` measure is checked on every call, otherwise the
/// span of an offending call (or name) of `at` and why.
fn non_total<'r>(cx: &Cx<'r>, members: &[Member<'r>], at: usize) -> Option<(Span, NonTotal)> {
    GroupWalk::of(cx, members).judge(cx.r, members, at)
}

/// What the walks of a recursive group found, which does not depend on the
/// member judged ([`GroupWalk::judge`]): the group is walked once, every
/// member's code for every member's uses.
struct GroupWalk {
    /// A member of a group of several carries a measure, and nothing was
    /// walked.
    measured: bool,
    /// The first walk, in order of the code walked and then of the member
    /// looked for, that met a use it cannot follow: the member whose code
    /// it walked, its first-class use and its use through dispatch.
    escape: Option<(usize, Option<(Span, NonTotal)>, Option<Span>)>,
    /// The calls inside the group, `(caller, callee, call)`, when nothing
    /// escaped.
    calls: Vec<(usize, usize, Call)>,
    /// The size-change decision on `calls`, when no member is measured.
    decision: Option<Decision>,
}

impl GroupWalk {
    fn of<'r>(cx: &Cx<'r>, members: &[Member<'r>]) -> GroupWalk {
        let mut out = GroupWalk { measured: false, escape: None, calls: Vec::new(), decision: None };
        // A measure is checked on a function's direct calls of itself, so
        // it does not justify recursion through other members.
        if members.len() > 1 && members.iter().any(|m| m.measured) {
            out.measured = true;
            return out;
        }
        let group: Vec<DefId> = members.iter().filter_map(|m| if let Target::Def(d) = m.target { Some(d) } else { None }).collect();
        for (fi, f) in members.iter().enumerate() {
            for (gi, g) in members.iter().enumerate() {
                let mut w = Walk::new(cx, g.target, group.clone());
                let env = w.declared(&f.scope, &f.params);
                w.code(f.contracts, f.body, &env);
                if w.bad.is_some() || w.indirect.is_some() {
                    out.escape = Some((fi, w.bad, w.indirect));
                    out.calls.clear();
                    return out;
                }
                out.calls.extend(w.calls.into_iter().map(|c| (fi, gi, c)));
            }
        }
        if !members.iter().any(|m| m.measured) {
            let arity: Vec<usize> = members.iter().map(|m| m.params.len()).collect();
            let rows: Vec<(usize, usize, &[Option<(usize, bool)>])> = out.calls.iter().map(|(f, g, c)| (*f, *g, c.args.as_slice())).collect();
            out.decision = Some(size_change(&arity, &rows));
        }
        out
    }

    /// The verdict of [`non_total`] for member `at`. Every refusal is
    /// reported in the judged member's own code.
    fn judge(&self, r: &Resolved, members: &[Member<'_>], at: usize) -> Option<(Span, NonTotal)> {
        if self.measured {
            return Some((members[at].name_span, NonTotal::NotStructural));
        }
        if let Some((fi, bad, indirect)) = &self.escape {
            // A first-class reference: neither structure nor a measure can
            // account for the calls made through it. Met in another
            // member's code, it is reported at this member's name.
            return Some(match (fi == &at, bad, indirect) {
                (true, Some(bad), _) => bad.clone(),
                (true, None, Some(span)) => (*span, NonTotal::ViaDispatch),
                _ => (members[at].name_span, NonTotal::NotStructural),
            });
        }
        let calls = &self.calls;
        if members[at].measured {
            // The measure is checked at every direct recursive call. One
            // made from inside a local `fn` or closure is checked against
            // the call that made that function, which deeper calls may call
            // again, so it does not bound the recursion; a call through a
            // value, by a function it is handed to or through trait
            // dispatch is not checked at all.
            if let Some((_, _, c)) = calls.iter().find(|(_, _, c)| c.in_local_fn || c.indirect.is_some() || c.edge) {
                return Some(match c.handed {
                    Some(h) if c.edge && !c.in_local_fn => (c.span, NonTotal::UncheckedHandOver { to: shown(&r.def(h.to).name), via: h.via.map(|t| r.trait_(t).name.clone()) }),
                    _ if c.indirect.is_none() && !c.edge => (c.span, NonTotal::UncheckedLocal),
                    _ if c.edge => (c.span, NonTotal::UncheckedCall(None)),
                    _ => (c.span, NonTotal::UncheckedCall(c.indirect)),
                });
            }
            return calls.iter().find(|(_, _, c)| c.dispatched).map(|(_, _, c)| (c.span, NonTotal::UncheckedDispatch));
        }
        match self.decision.as_ref()? {
            Decision::Ends => None,
            Decision::TooLarge => Some((members[at].name_span, NonTotal::TooLarge)),
            Decision::Loops(path) => {
                // Report the first call `at` makes on the way around, and
                // the members around the cycle from there.
                let Some(k) = path.iter().position(|c| calls[*c].0 == at) else {
                    // The loop found does not pass through `at`. If `at`
                    // makes no call the walk records, it is in the group
                    // only by a call that never runs (one in a local `fn`
                    // it never calls, say): it calls no member, so it
                    // finishes, and the member that loops is refused in its
                    // own code.
                    let (_, _, c) = calls.iter().find(|(f, _, _)| *f == at)?;
                    return Some((c.span, NonTotal::NotStructural));
                };
                let mut cycle: Vec<usize> = Vec::new();
                for c in path[k..].iter().chain(&path[..k]) {
                    if !cycle.contains(&calls[*c].0) {
                        cycle.push(calls[*c].0);
                    }
                }
                let c = &calls[path[k]].2;
                let why = match c.handed {
                    _ if cycle.len() > 1 => NonTotal::Cycle(cycle),
                    Some(h) => NonTotal::Handed { to: shown(&r.def(h.to).name), why: h.why, edge: c.edge, via: h.via.map(|t| r.trait_(t).name.clone()) },
                    None => NonTotal::NotStructural,
                };
                Some((c.span, why))
            }
        }
    }
}

/// What a call passes, for each parameter of the callee: the parameter of
/// the caller it is or is a part of (`false`), or a strict part of (`true`).
type Row = Vec<Option<(usize, bool)>>;

/// The budget of the closure [`size_change`] builds for a recursive group,
/// asked of it only through [`too_large`]: the group is refused as too
/// large to analyse once the closure holds more than `MAX_ROWS` rows and
/// more than `MAX_CELLS` cells, a row's cells being its entries (one for
/// each parameter of the function called). Cells are what the table costs
/// to build and keep, so a function of many parameters passed on in many
/// orders stops early (sixty parameters: after about 16,700 rows), while a
/// group of `n` functions that each pass one argument on, `n * n` rows of
/// one cell, is followed up to a thousand functions. Every closure of at
/// most `MAX_ROWS` rows is followed, whatever their width.
const MAX_ROWS: usize = 10_000;

/// See [`MAX_ROWS`].
const MAX_CELLS: usize = 1_000_000;

/// Whether a closure of `rows` rows holding `cells` cells in all is past
/// the budget of [`MAX_ROWS`] and [`MAX_CELLS`].
fn too_large(rows: usize, cells: usize) -> bool {
    rows > MAX_ROWS && cells > MAX_CELLS
}

/// `n` as messages and the reference write it, in groups of three digits.
fn grouped(n: usize) -> String {
    let d = n.to_string();
    let mut out = String::new();
    for (i, c) in d.chars().enumerate() {
        if i > 0 && (d.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// The most distinct rows a summary of one callee may hold
/// ([`Cx::summary`], [`Cx::bound_summary`]).
const MAX_SUMMARY_ROWS: usize = 10_000;

/// How [`size_change`] judged a recursive group's calls.
#[derive(Debug, PartialEq, Eq)]
enum Decision {
    /// Every sequence of calls inside the group ends.
    Ends,
    /// The indices, into the calls given, of a sequence of calls from a
    /// member back to it that composes to an idempotent row in which no
    /// parameter is a strict part of itself.
    Loops(Vec<usize>),
    /// The closure grew past its budget ([`too_large`]).
    TooLarge,
}

/// The row of call `g` followed by call `h`: what `h`'s callee receives,
/// in terms of the parameters of `g`'s caller.
fn compose(g: &[Option<(usize, bool)>], h: &[Option<(usize, bool)>]) -> Row {
    h.iter().map(|a| a.and_then(|(j, r2)| g.get(j).copied().flatten().map(|(i, r1)| (i, r1 || r2)))).collect()
}

/// The size-change criterion (Lee, Jones and Ben-Amram, POPL 2001,
/// Theorem 4) over the calls `(caller, callee, row)` among the members of a
/// recursive group, whose members take `arity` parameters: the closure of
/// the rows under composition, found breadth first (so each row is reached
/// by a shortest sequence of calls, and the result does not depend on hash
/// order), and the first idempotent row from a member to itself in which no
/// parameter is a strict part of itself, if there is one.
fn size_change(arity: &[usize], calls: &[(usize, usize, &[Option<(usize, bool)>])]) -> Decision {
    // A call passes nothing to a parameter it has no argument for.
    let base: Vec<(usize, usize, Row)> = calls
        .iter()
        .map(|(f, g, a)| (*f, *g, (0..arity[*g]).map(|k| a.get(k).copied().flatten().filter(|(i, _)| *i < arity[*f])).collect()))
        .collect();
    // (caller, callee, row, the closure row it extends, the call added);
    // each row is stored once, shared with `seen`.
    type Shared = std::rc::Rc<[Option<(usize, bool)>]>;
    let mut rows: Vec<(usize, usize, Shared, Option<usize>, usize)> = Vec::new();
    let mut seen: std::collections::HashSet<(usize, usize, Shared)> = std::collections::HashSet::new();
    let mut cells = 0;
    for (c, (f, g, row)) in base.iter().enumerate() {
        let row: Shared = row.as_slice().into();
        if seen.insert((*f, *g, row.clone())) {
            cells += row.len();
            rows.push((*f, *g, row, None, c));
        }
    }
    // The calls each member makes.
    let mut from: Vec<Vec<usize>> = vec![Vec::new(); arity.len()];
    for (c, (f, _, _)) in base.iter().enumerate() {
        from[*f].push(c);
    }
    let mut next = 0;
    while next < rows.len() {
        if too_large(rows.len(), cells) {
            return Decision::TooLarge;
        }
        let (f, g) = (rows[next].0, rows[next].1);
        for &c in &from[g] {
            let (_, h, r2) = &base[c];
            let row: Shared = compose(&rows[next].2, r2).into();
            if seen.insert((f, *h, row.clone())) {
                cells += row.len();
                rows.push((f, *h, row, Some(next), c));
            }
        }
        next += 1;
    }
    for (k, (f, g, row, _, _)) in rows.iter().enumerate() {
        if f == g && compose(row, row)[..] == row[..] && !row.iter().enumerate().any(|(i, a)| *a == Some((i, true))) {
            let mut path = Vec::new();
            let mut at = Some(k);
            while let Some(i) = at {
                path.push(rows[i].4);
                at = rows[i].3;
            }
            path.reverse();
            return Decision::Loops(path);
        }
    }
    Decision::Ends
}

/// What a value read out of `f` is: a field of it (`field`: its name), or
/// (`None`) an element ([`element`]). A part of a parameter's part is a
/// strict one; out of a fresh value, a read at a variable's position is
/// what that variable holds.
fn read(r: &Resolved, f: Option<Frag>, field: Option<&str>) -> Option<Frag> {
    use crate::types::{Ty, TyCon};
    let (ty, vars) = match f? {
        Frag::At(i, _) => return Some(Frag::At(i, true)),
        Frag::Fresh { ty, vars } => (ty, vars),
        Frag::Empty => return Some(Frag::Empty),
    };
    let t = match (&*ty, field) {
        (_, None) => element(r, &ty)?.clone(),
        (Ty::Tuple(ts), Some(n)) => ts.get(n.parse::<usize>().ok()?)?.clone(),
        (Ty::Record(row), Some(n)) => {
            let n = crate::types::field_label(n);
            row.row_parts().0.into_iter().find(|(l, _)| *l == n)?.1.into_iter().next()?
        }
        (Ty::Con(TyCon::Adt(tid), args), Some(n)) => {
            let ti = r.ty(*tid);
            let c = *ti.ctors.first().filter(|_| ti.is_struct)?;
            let k = r.ctor(c).field_names.as_ref()?.iter().position(|x| x == n)?;
            ctor_field(r, c, args, k)?
        }
        _ => return None,
    };
    Frag::of(&t, &vars)
}

/// The type of what a built-in index (or, before types, a `for`) reads out
/// of a value of type `ty`, as the solver's built-in instances of `Index`
/// say: an array's element, a `std` dictionary's value. The reads the
/// solver confirmed as built-in ones are [`Resolved::part_reads`]; a
/// user-written `Index` impl is code the check does not read.
fn element<'t>(r: &Resolved, ty: &'t crate::types::Ty) -> Option<&'t crate::types::Ty> {
    use crate::types::{Ty, TyCon};
    match ty {
        Ty::Con(TyCon::Array, args) => args.first(),
        Ty::Con(TyCon::Adt(tid), args) if r.modules[r.ty(*tid).module].is_std() && matches!(r.ty(*tid).name.as_str(), "Dict" | "SortedDict") => args.get(1),
        _ => None,
    }
}

/// The declared type of field `k` of constructor `c`, at type arguments
/// `args`.
fn ctor_field(r: &Resolved, c: crate::ids::CtorId, args: &[crate::types::Ty], k: usize) -> Option<crate::types::Ty> {
    let f = r.parametric.ctors.get(c.index())?.params.get(k)?;
    Some(f.instantiate(args))
}

/// What `e` is known to be: a variable bound to something known, a field or
/// element read from one ([`Resolved::takes_part`]), a value made by
/// something that only hands back what it is given ([`Walk::made`]), or the
/// value an `if` with an `else`, a `match` or a block chooses (the join of
/// its arms, each in its own scope: [`Walk::arm_envs`], [`block_value`]). An
/// expression known as none of these is a fresh value of the type inference
/// recorded for it, when no variable occurs in that type (nor a function,
/// which would tell nothing; [`Parametric::closed`]): it has no variables
/// to hold anything. Before inference there are no types, and it is
/// nothing known.
///
/// What bounds the work: one evaluation asks the value of each
/// sub-expression at most once. A maker's arguments, a read's base, an
/// arm, a `let`'s value and a block's tail are each asked once, and a
/// match's scrutinee once for all its arms ([`Walk::arm_envs`]). The walk
/// asks it only of a node's direct operands, scrutinee, arguments or
/// `let` value, once each time it walks that node. So one walk of a body
/// costs at most the body's size times its nesting depth. A followed
/// function value's code is walked again in a scope of its own
/// ([`Closure`]), and that walk has the same bound.
fn frag_of<'r>(w: &Walk<'_, 'r>, e: &'r Expr, env: &SubEnv<'r>) -> Option<Frag> {
    let r = w.r;
    let known = if let Some((sig, args)) = w.maker(e) {
        let frags: Vec<Option<Frag>> = args.iter().map(|a| a.and_then(|a| frag_of(w, a, env))).collect();
        w.made(&sig, &frags)
    } else {
        match (&e.kind, r.res.get(&e.id)) {
            (ExprKind::Var(_), Some(Res::Local(LocalId(b)))) => env.vals.get(b).cloned(),
            (ExprKind::Index(base, _), _) if r.takes_part(e.id) => read(r, frag_of(w, base, env), None),
            (ExprKind::Field(base, n, _), _) if r.takes_part(e.id) => read(r, frag_of(w, base, env), Some(n)),
            (ExprKind::Ascribe(x, _), _) => frag_of(w, x, env),
            // A choice is any one of its arms.
            (ExprKind::If(_, then, Some(els)), _) => Frag::join([block_value(w, then, env), frag_of(w, els, env)]),
            (ExprKind::Match(s, arms), _) => Frag::join(arms.iter().zip(w.arm_envs(s, arms, env)).map(|(a, env)| frag_of(w, &a.body, &env))),
            (ExprKind::Block(b), _) => block_value(w, b, env),
            // Hands no value on.
            (ExprKind::Return(_) | ExprKind::Break | ExprKind::Continue, _) => Some(Frag::Empty),
            _ => None,
        }
    };
    known.or_else(|| r.parametric.closed.get(&e.id).map(|ty| Frag::Fresh { ty: ty.clone(), vars: Rc::new(Vec::new()) }))
}

/// What the value of block `b` is: what its tail ([`block_tail`]) is, in
/// the scope its `let`s make ([`Walk::let_binds`]). Nothing known when it
/// has none.
fn block_value<'r>(w: &Walk<'_, 'r>, b: &'r Block, env: &SubEnv<'r>) -> Option<Frag> {
    let tail = block_tail(b)?;
    let mut env = env.clone();
    for s in &b.stmts {
        if let Stmt::Let { pat, value, .. } = s {
            w.let_binds(pat, value, &mut env);
        }
    }
    frag_of(w, tail, &env)
}

/// Who asks [`inside`] what every strict part of a value is a part of.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ask {
    /// A callee's summary: the callee calls a function it was handed on a
    /// strict part of its argument, any one of them at any depth, so every
    /// one must be known, a scalar and a container of the value included.
    Summary,
    /// A built-in structural instance (`==`, a comparison, `show`, an
    /// interpolation) whose parts may run the target, an impl method for
    /// the data type given (when known). It runs the target only on parts
    /// of that type, reached through scalars, arrays, tuples, records and
    /// other data types, for none of which can that impl run: such a part
    /// is passed over and only what it holds counts.
    Structural(Option<crate::ids::TypeId>),
}

/// The types one question of [`inside`] is asking about (`path`, each
/// holding the next), and those it has asked about already (`done`), over
/// one value's variables; and the values that variables hold that it has
/// asked about already (`held`), over the whole question. `held` knows a
/// value by its address: every value asked about is held by the value the
/// question began with, which lives until the question ends, so no address
/// comes to stand for a second value.
#[derive(Default)]
struct Asking {
    path: Vec<crate::types::Ty>,
    done: HashSet<crate::types::Ty>,
    held: HashSet<(*const Vec<Option<Frag>>, crate::types::Ty)>,
}

impl Asking {
    fn of(ty: crate::types::Ty) -> Self {
        Asking { path: vec![ty], ..Asking::default() }
    }
}

/// What every strict part of `f` is a part of, as `ask` needs to know: of a
/// parameter's part, the parameter, strictly. Of a fresh value, what each
/// of its components and their parts is ([`component`]): parts of one
/// parameter, strictly when every one is strict.
fn inside(r: &Resolved, f: Option<Frag>, ask: Ask) -> Option<(usize, bool)> {
    let (ty, vars) = match f? {
        Frag::At(i, _) => return Some((i, true)),
        Frag::Fresh { ty, vars } => (ty, vars),
        Frag::Empty => return None,
    };
    // The value itself is no strict part of itself: its components are.
    let mut facts = Vec::new();
    components(r, &ty, &vars, ask, &mut Asking::of((*ty).clone()), &mut facts)?;
    Frag::at(Frag::join(facts.into_iter().map(Some)))
}

/// What each component of a value of type `ty` (over `vars`), and every
/// strict part of each, is a part of, pushed onto `out`: an array's
/// elements, a tuple's components, a closed record's fields, a data
/// type's fields in every constructor. `None` when that is not known: for
/// an open record, a function, a tensor, a foreign type.
fn components(r: &Resolved, ty: &crate::types::Ty, vars: &Rc<Vec<Option<Frag>>>, ask: Ask, walking: &mut Asking, out: &mut Vec<Frag>) -> Option<()> {
    use crate::types::{Ty, TyCon};
    match ty {
        Ty::Con(TyCon::Array, ts) | Ty::Tuple(ts) => ts.iter().try_for_each(|t| component(r, t, vars, ask, walking, out)),
        Ty::Record(row) => {
            let (fields, tail) = row.row_parts();
            if tail != Ty::RowEmpty {
                return None;
            }
            fields.iter().flat_map(|(_, ts)| ts).try_for_each(|t| component(r, t, vars, ask, walking, out))
        }
        Ty::Con(TyCon::Adt(tid), args) if r.ty(*tid).foreign.is_none() => {
            for c in &r.ty(*tid).ctors {
                for k in 0..r.parametric.ctors.get(c.index())?.params.len() {
                    component(r, &ctor_field(r, *c, args, k)?, vars, ask, walking, out)?;
                }
            }
            Some(())
        }
        _ => None,
    }
}

/// What a component of type `ty` (over `vars`) of a value, and every strict
/// part of it, is a part of, pushed onto `out`; `None` when that is not
/// known.
///
/// At a variable's position it is what the variable holds: a parameter's
/// part gives its fact; a value no part of any parameter is a part of
/// nothing, unless a structural instance passes over it, when what it
/// holds is asked in turn. Anywhere else the callee or the literal made
/// it: a part of nothing, unless a structural instance passes over it (a
/// scalar; an array, a tuple, a closed record or a data type other than
/// the impl's, whose components are asked in turn; a data type met again
/// while it is being asked about, passed over at the same arguments and
/// not known at others, so each is asked about once; one already asked
/// about in the same question, passed over, what it holds being in the
/// answer already).
fn component(r: &Resolved, ty: &crate::types::Ty, vars: &Rc<Vec<Option<Frag>>>, ask: Ask, walking: &mut Asking, out: &mut Vec<Frag>) -> Option<()> {
    use crate::types::{Ty, TyCon};
    if let Ty::Gen(k) = ty {
        return match vars.get(*k as usize).cloned().flatten()? {
            f @ Frag::At(..) => {
                out.push(f);
                Some(())
            }
            // Asked once, however many variables hold it: what it holds is
            // in the answer already.
            Frag::Fresh { ty, vars } if !walking.held.insert((Rc::as_ptr(&vars), (*ty).clone())) => Some(()),
            Frag::Fresh { ty, vars } => {
                let mut held = Asking { held: std::mem::take(&mut walking.held), ..Asking::default() };
                let known = component(r, &ty, &vars, ask, &mut held, out);
                walking.held = held.held;
                known
            }
            Frag::Empty => Some(()),
        };
    }
    let Ask::Structural(own) = ask else { return None };
    match ty {
        t if parametric::scalar(t) => Some(()),
        Ty::Con(TyCon::Adt(tid), _) if own.is_none_or(|o| o == *tid) => None,
        Ty::Con(TyCon::Adt(tid), _) if walking.path.iter().any(|w| matches!(w, Ty::Con(TyCon::Adt(u), _) if u == tid)) => walking.path.contains(ty).then_some(()),
        t if walking.done.contains(t) => Some(()),
        Ty::Con(TyCon::Array | TyCon::Adt(_), _) | Ty::Tuple(_) | Ty::Record(_) => {
            walking.path.push(ty.clone());
            let ok = components(r, ty, vars, ask, walking, out);
            walking.path.pop();
            walking.done.insert(ty.clone());
            ok
        }
        _ => None,
    }
}

/// What the arguments a parameter of type `ty` is given (`f`) supply of
/// variable `k`: each value of type `k` inside it, found by reading `ty`
/// and `f` side by side.
fn supplies(ty: &crate::types::Ty, f: Option<Frag>, k: u32, out: &mut Vec<Option<Frag>>) {
    use crate::types::Ty;
    if !parametric::mentions(ty, k) {
        return;
    }
    let here = *ty == Ty::Gen(k);
    match f {
        None => out.push(None),
        Some(Frag::Empty) => out.push(Some(Frag::Empty)),
        Some(Frag::At(i, s)) => out.push(Some(Frag::At(i, s || !here))),
        Some(f) if here => out.push(Some(f)),
        Some(Frag::Fresh { ty: fty, vars }) => match (ty, &*fty) {
            (Ty::Con(c1, a1), Ty::Con(c2, a2)) if c1 == c2 && a1.len() == a2.len() => a1.iter().zip(a2).for_each(|(x, y)| supplies(x, Frag::of(y, &vars), k, out)),
            (Ty::Tuple(a1), Ty::Tuple(a2)) if a1.len() == a2.len() => a1.iter().zip(a2).for_each(|(x, y)| supplies(x, Frag::of(y, &vars), k, out)),
            (Ty::Record(r1), Ty::Record(r2)) => {
                let theirs = r2.row_parts().0;
                for (l, ts) in r1.row_parts().0 {
                    match (ts.first(), theirs.iter().find(|(m, _)| *m == l).and_then(|(_, us)| us.first())) {
                        (Some(x), Some(y)) => supplies(x, Frag::of(y, &vars), k, out),
                        _ => out.push(None),
                    }
                }
            }
            _ => out.push(None),
        },
    }
}

/// The rows of the calls a callee makes as summary rows `s` say, of what it
/// is handed: a parameter it calls with is the argument `row` gives, and a
/// strict part of one is what every strict part of the argument is a part
/// of (`parts`).
fn compose_parts(row: &[Option<(usize, bool)>], parts: &[Option<(usize, bool)>], s: &[Option<(usize, bool)>]) -> Row {
    s.iter().map(|a| a.and_then(|(j, st)| if st { parts.get(j).copied().flatten() } else { row.get(j).copied().flatten() })).collect()
}

/// A function value the walk follows into the code it runs
/// ([`Walk::meet`]): a lambda or a function's name that a `let` binds, a
/// local `fn`, or a lambda written where it is used. Its code is walked at
/// each use instead of where it is written: called, with what the call
/// passes; handed to a callee that has a summary for it, once per row of
/// the summary; used in any other way, once with its parameters unknown,
/// which stands for every call made through it anywhere, because what it
/// captures cannot change. A binder that is never used is never walked:
/// its code never runs.
#[derive(Clone, Copy)]
enum LocalFn<'r> {
    Lambda(&'r [Param], &'r Block),
    Fn(&'r FnDecl),
    /// `let render = show`: a use of `render` is a use of what `show` is.
    Alias(&'r Expr),
}

/// A followed function value: a number of its own, given when it is bound
/// (or when a lambda is met where it is written), its code, and what the
/// run that bound it knew of the binders it can see. A local `fn` also
/// sees itself, which a run of its code binds.
struct Closure<'r> {
    id: usize,
    f: LocalFn<'r>,
    env: SubEnv<'r>,
}

/// How the walk meets a node that may name a function ([`Walk::meet`]).
#[derive(Clone)]
enum Use {
    /// Called: what each argument the call passes is.
    Call(Vec<Option<Frag>>),
    /// Handed to a callee: what each call the callee makes of it passes in
    /// each of its parameters ([`Walk::handed_calls`]).
    Handed(Vec<Vec<Option<Frag>>>),
    /// Handed to a callee that has no summary for it ([`Walk::handed`]).
    Kept,
    /// Used in any other way: it may be called anywhere, on anything.
    Value,
}

impl Use {
    /// The rows of the calls this use makes, `None` when they are unknown.
    fn rows(&self) -> Option<Vec<Row>> {
        match self {
            Use::Call(args) => Some(vec![row_of(args)]),
            Use::Handed(calls) => Some(calls.iter().map(|c| row_of(c)).collect()),
            Use::Kept | Use::Value => None,
        }
    }
}

/// The parameter each of `args` is a part of.
fn row_of(args: &[Option<Frag>]) -> Row {
    args.iter().map(|f| Frag::at(f.clone())).collect()
}

/// How many times one walk may walk the code of followed function values,
/// all together; past it the walk gives up and the function is refused.
const MAX_FOLLOWED: usize = 4096;

/// The most rows of a summary a handed lambda is walked once for each of;
/// past it, it is walked once with its parameters unknown.
const MAX_RUNS: usize = 64;

/// Why a callee has no summary for one of its parameters or bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NoSummary {
    /// There is no code of it here to read: a built-in, an `extern`, a
    /// function of another package, a trait method.
    NoCode,
    /// It is recursive together with other functions.
    Group,
    /// It calls itself passing something else in that parameter, or
    /// otherwise than by name.
    Changes,
    /// It uses the parameter otherwise than by calling it or handing it on
    /// to a parameter that has a summary.
    Kept,
    /// Its calls, closed under its own recursion, are more than
    /// [`MAX_SUMMARY_ROWS`], or reading them takes more than [`MAX_FOLLOWED`] walks
    /// of local functions.
    TooLarge,
    /// It uses the bound otherwise than by calling the method on values of
    /// the bound's own type, or than by passing the bound on to a function
    /// that has a summary for it.
    Bound,
    /// It calls itself, which passes its own bound on to itself.
    OwnBound,
    /// It uses itself as a value.
    Itself,
}

impl NoSummary {
    fn phrase(self) -> &'static str {
        match self {
            NoSummary::NoCode => "whose code I can't read here",
            NoSummary::Group => "which is recursive together with other functions",
            NoSummary::Changes => "which, when it calls itself, passes something else in its place or uses itself as a value",
            NoSummary::Kept => "which may keep it or pass it on rather than only call it",
            NoSummary::TooLarge => "which can call it in more ways than I can follow",
            NoSummary::Bound => "which uses that bound otherwise than by calling its method directly on values of the bound's own type (not on parts of them, and not through another of its methods), or passes it on where I can't follow it",
            NoSummary::OwnBound => "which passes that bound on to itself when it calls itself",
            NoSummary::Itself => "which uses itself as a value",
        }
    }
}

/// A callee's summary for one of its parameters: for each way it can call
/// what it is handed there, what it passes, as parts of its own parameters.
type Summary = Result<Rc<Vec<Row>>, NoSummary>;

/// What one analysis run has read of the callees functions are handed to.
struct Cx<'r> {
    r: &'r Resolved,
    summaries: RefCell<HashMap<(DefId, usize), Summary>>,
    /// Bound summaries, by callee, trait and method.
    bounds: RefCell<HashMap<(DefId, TraitId, String, bool), Summary>>,
    /// The traits whose impls a dictionary of each trait may run.
    implied: RefCell<HashMap<TraitId, Rc<Vec<TraitId>>>>,
}

impl<'r> Cx<'r> {
    fn new(r: &'r Resolved) -> Self {
        Cx { r, summaries: RefCell::new(HashMap::new()), bounds: RefCell::new(HashMap::new()), implied: RefCell::new(HashMap::new()) }
    }

    /// Whether a dictionary of trait `w` may run impls of trait `tr`, as
    /// the solver relates them ([`crate::infer::implied_traits`]).
    fn may_run(&self, w: TraitId, tr: TraitId) -> bool {
        let known = self.implied.borrow().get(&w).cloned();
        let traits = known.unwrap_or_else(|| {
            let t = Rc::new(crate::infer::implied_traits(self.r, w));
            self.implied.borrow_mut().insert(w, t.clone());
            t
        });
        traits.contains(&tr)
    }

    /// The summary of function `to` for its parameter `slot`.
    fn summary(&self, to: DefId, slot: usize) -> Summary {
        if let Some(s) = self.summaries.borrow().get(&(to, slot)) {
            return s.clone();
        }
        // A function whose summary needs its own is recursive with itself
        // through what it calls.
        self.summaries.borrow_mut().insert((to, slot), Err(NoSummary::Group));
        let s = self.read_summary(to, slot);
        self.summaries.borrow_mut().insert((to, slot), s.clone());
        s
    }

    /// Read a summary off the callee's code (its contracts included; the
    /// hidden functions computing its parameters' defaults take no
    /// parameters, so they cannot use one). The walk accounts for every
    /// occurrence of the parameter ([`Walk::meet`]): the head of a call is
    /// a row, an argument at a slot that has a summary gives that summary's
    /// rows composed with the call, and the callee's own call of itself
    /// passes it on; any other use means it has none. Every call the callee
    /// makes of itself must pass it on unchanged in the same position, so
    /// that every activation of the callee calls the same function: then
    /// the rows of an activation reached through calls of itself are its
    /// rows composed with those calls.
    fn read_summary(&self, to: DefId, slot: usize) -> Summary {
        let r = self.r;
        let f = match (r.def(to).kind, r.fn_decl(to)) {
            (DefKind::Fn | DefKind::ImplMethod, Some(f)) if f.ext.is_none() => f,
            _ => return Err(NoSummary::NoCode),
        };
        let p = f.params.get(slot).ok_or(NoSummary::NoCode)?;
        if p.pat.is_some() {
            return Err(NoSummary::Kept);
        }
        if r.graph_with_dispatch().scc(to).len() > 1 {
            return Err(NoSummary::Group);
        }
        let env = params_env(&f.params);
        // Its calls of itself.
        let mut own = Walk::new(self, Target::Def(to), vec![to]);
        own.uniform = Some(slot);
        own.code(&f.contracts, &f.body, &env);
        if let Some((_, NonTotal::TooManyRuns)) = own.bad {
            return Err(NoSummary::TooLarge);
        }
        if own.non_uniform || own.bad.is_some() || own.indirect.is_some() || own.calls.iter().any(|c| c.dispatched || c.indirect.is_some()) {
            return Err(NoSummary::Changes);
        }
        // Its uses of the parameter.
        let mut uses = Walk::new(self, Target::Local(p.id), vec![to]);
        uses.own = Some((to, slot));
        uses.code(&f.contracts, &f.body, &env);
        match uses.bad {
            Some((_, NonTotal::TooManyRuns)) => return Err(NoSummary::TooLarge),
            Some(_) => return Err(NoSummary::Kept),
            None => {}
        }
        let n = f.params.len();
        let selfs: Vec<Row> = own.calls.iter().map(|c| (0..n).map(|k| c.args.get(k).copied().flatten().filter(|(i, _)| *i < n)).collect()).collect();
        let mut seen: HashSet<Row> = HashSet::new();
        let mut rows: Vec<Row> = uses.calls.into_iter().map(|c| c.args).filter(|a| seen.insert(a.clone())).collect();
        let mut k = 0;
        while k < rows.len() {
            if rows.len() > MAX_SUMMARY_ROWS {
                return Err(NoSummary::TooLarge);
            }
            for s in &selfs {
                let row = compose(s, &rows[k]);
                if seen.insert(row.clone()) {
                    rows.push(row);
                }
            }
            k += 1;
        }
        Ok(Rc::new(rows))
    }

    /// The summary of generic function `to` for method `m` of its bounds of
    /// trait `tr`: for each way it calls `m` through such a bound, what it
    /// passes, as parts of its own parameters. With `shown`, for an impl of
    /// `tr` that a dictionary of another trait shows parts with
    /// ([`DispatchUse::dict_shown`]): each way it shows a value holding ones
    /// of the bound's type, what every part of that value is a part of.
    fn bound_summary(&self, to: DefId, tr: TraitId, m: &str, shown: bool) -> Summary {
        let key = (to, tr, m.to_string(), shown);
        if let Some(s) = self.bounds.borrow().get(&key) {
            return s.clone();
        }
        self.bounds.borrow_mut().insert(key.clone(), Err(NoSummary::Group));
        let s = self.read_bound_summary(to, tr, m, shown);
        self.bounds.borrow_mut().insert(key, s.clone());
        s
    }

    /// Read a bound summary off the callee's code (contracts and parameter
    /// defaults included). The walk accounts for every use of a dictionary
    /// that may run `tr`'s impls where it meets it ([`Walk::bound_use`]):
    /// a call of `m` through a bound, at the bound's own type, is a row with
    /// the call's operands; passing such a bound on, at its own type, to a
    /// function that has a summary for it gives that summary's rows
    /// composed with the call; any other use means it has none. A use at
    /// another type, such as on parts of the bound's type, runs whichever
    /// instance the caller's types select for that type, which is not read
    /// here; read `shown`, such a use is where the instance runs, on what
    /// is inside its operands. A callee that calls itself passes its own
    /// bound on to itself, so it has none either.
    fn read_bound_summary(&self, to: DefId, tr: TraitId, m: &str, shown: bool) -> Summary {
        let r = self.r;
        let f = match (r.def(to).kind, r.fn_decl(to)) {
            (DefKind::Fn, Some(f)) if f.ext.is_none() => f,
            _ => return Err(NoSummary::NoCode),
        };
        if r.graph_with_dispatch().scc(to).len() > 1 {
            return Err(NoSummary::Group);
        }
        let env = params_env(&f.params);
        let mut w = Walk::new(self, Target::Def(to), vec![to]);
        w.bound = Some(BoundRead { tr, m: m.to_string(), shown, rows: Vec::new(), why: None });
        w.code(&f.contracts, &f.body, &env);
        for d in f.params.iter().filter_map(|p| p.default.as_ref()) {
            w.expr(d, &SubEnv::default());
        }
        let b = w.bound.take().expect("reading a bound summary");
        match (b.why, &w.bad) {
            (Some(why), _) => return Err(why),
            (None, Some((_, NonTotal::TooManyRuns))) => return Err(NoSummary::TooLarge),
            (None, Some(_)) => return Err(NoSummary::Itself),
            (None, None) => {}
        }
        let mut seen: HashSet<Row> = HashSet::new();
        let rows: Vec<Row> = b.rows.into_iter().filter(|a| seen.insert(a.clone())).collect();
        if rows.len() > MAX_SUMMARY_ROWS {
            return Err(NoSummary::TooLarge);
        }
        Ok(Rc::new(rows))
    }
}

/// Each parameter bound to itself.
fn params_env<'r>(ps: &[Param]) -> SubEnv<'r> {
    SubEnv { vals: ps.iter().enumerate().map(|(i, q)| (q.id, Frag::At(i, false))).collect(), fns: HashMap::new() }
}

/// The trait and the name of impl method `d`.
fn impl_method(r: &Resolved, d: DefId) -> Option<(TraitId, &str)> {
    r.impls.iter().find_map(|i| Some((i.trait_id?, i.methods.iter().find(|(_, m)| *m == d)?.0.as_str())))
}

/// The impl methods the `for` loop `id` walks its value with, as its
/// dispatch selected them: the `iter` of the `Iterable` impl, which makes a
/// cursor of the value, and the `next` of the `Iterator` impl of that
/// cursor, which hands back each item and the rest. `None` when the
/// dispatch does not select exactly one of each (before types, or at a
/// type a `where` bound supplies the impl for).
pub(crate) fn for_impls(r: &Resolved, id: NodeId) -> Option<(DefId, DefId)> {
    let u = r.dispatch(id)?;
    let one = |tr: &str, m: &str| {
        let tr = r.trait_named(tr)?;
        let mut hits = u.all.iter().filter(|d| impl_method(r, **d) == Some((tr, m)));
        let d = *hits.next()?;
        hits.next().is_none().then_some(d)
    };
    Some((one("Iterable", "iter")?, one("Iterator", "next")?))
}

/// How a dictionary passed for a bound runs an impl method
/// ([`Walk::bound_hand_over`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Through {
    /// At the bound's own type ([`DispatchUse::dict_root`]).
    Root,
    /// Inside a built-in structural instance passed for the bound
    /// ([`DispatchUse::dict_parts`]).
    Parts,
    /// As the instance the dictionary shows parts with
    /// ([`DispatchUse::dict_shown`]).
    Shown,
}

/// Reading a bound summary: the bound's trait and method, the rows of its
/// calls read so far, and why it has none, once a use says so.
struct BoundRead {
    tr: TraitId,
    m: String,
    /// Read for [`DispatchUse::dict_shown`] ([`Cx::bound_summary`]).
    shown: bool,
    rows: Vec<Row>,
    why: Option<NoSummary>,
}

/// One walk of some code for the uses of one target.
struct Walk<'a, 'r> {
    cx: &'a Cx<'r>,
    r: &'r Resolved,
    t: Target<'r>,
    /// The functions whose calls of the target are recorded with this
    /// walk's (the recursive group, or the callee whose summary is being
    /// read): handing the target to one of them is not a hand-over.
    group: Vec<DefId>,
    calls: Vec<Call>,
    /// A use of the target the walk cannot follow, and why.
    bad: Option<(Span, NonTotal)>,
    /// A use that may reach the target through dispatch inside another
    /// function.
    indirect: Option<Span>,
    in_local_fn: bool,
    /// The callee that what is being walked was handed to.
    handed: Option<Handed>,
    /// Meeting a function other than as a direct call, and how
    /// ([`Call::indirect`]).
    not_direct: Option<NotDirect>,
    /// How many followed function values have been bound: the next one's
    /// number ([`Closure`]).
    closures: usize,
    /// Each followed function value already walked, by its number, what
    /// its parameters were bound to, and what it was handed to. Walking it
    /// again would record the same calls.
    done: HashSet<(usize, Vec<Option<Frag>>, Option<Handed>)>,
    /// How many more times the walk may walk followed code.
    budget: usize,
    /// Reading the summary of callee `.0` for its parameter `.1` (the
    /// target): its calls of itself pass that parameter on.
    own: Option<(DefId, usize)>,
    /// Reading a callee's calls of itself (the target), each of which must
    /// pass its parameter `.0` on unchanged ...
    uniform: Option<usize>,
    /// ... and one does not.
    non_uniform: bool,
    /// Reading the callee's (the target's) bound summary.
    bound: Option<BoundRead>,
}

impl<'a, 'r> Walk<'a, 'r> {
    fn new(cx: &'a Cx<'r>, t: Target<'r>, group: Vec<DefId>) -> Self {
        Walk {
            cx,
            r: cx.r,
            t,
            group,
            calls: Vec::new(),
            bad: None,
            indirect: None,
            in_local_fn: false,
            handed: None,
            not_direct: None,
            closures: 0,
            done: HashSet::new(),
            budget: MAX_FOLLOWED,
            own: None,
            uniform: None,
            non_uniform: false,
            bound: None,
        }
    }

    /// Walk a function's contracts and body.
    fn code(&mut self, contracts: &'r [Contract], body: &'r Block, env: &SubEnv<'r>) {
        for c in contracts {
            self.expr(&c.expr, env);
        }
        self.block(body, env);
    }

    fn fail(&mut self, span: Span, why: NonTotal) {
        if self.bad.is_none() {
            self.bad = Some((span, why));
        }
    }

    fn indirect(&mut self, span: Span) {
        if self.indirect.is_none() {
            self.indirect = Some(span);
        }
    }

    /// Record a call of the target (`edge`: made by a callee it was handed
    /// to, as that callee's summary says).
    fn push(&mut self, args: Row, span: Span, dispatched: bool, edge: bool) {
        self.calls.push(Call { args, span, dispatched, in_local_fn: self.in_local_fn, indirect: self.not_direct, edge, handed: self.handed });
    }

    /// The function handed to a callee that has no summary for it, by name,
    /// is refused.
    fn kept(&mut self, span: Span) {
        let Some(h) = self.handed else { return self.fail(span, NonTotal::FirstClass) };
        let why = h.why.unwrap_or(NoSummary::Kept);
        self.fail(span, NonTotal::Kept { to: shown(&self.r.def(h.to).name), why, via: h.via.map(|t| self.r.trait_(t).name.clone()) });
    }

    fn block(&mut self, b: &'r Block, env: &SubEnv<'r>) {
        let env = self.stmts(b, env);
        if let Some(tail) = &b.tail {
            self.expr(tail, &env);
        }
    }

    /// Walk a block's statements; what its tail can see.
    fn stmts(&mut self, b: &'r Block, env: &SubEnv<'r>) -> SubEnv<'r> {
        let mut env = env.clone();
        for s in &b.stmts {
            match s {
                Stmt::Let { pat, value, .. } => match self.let_binds(pat, value, &mut env) {
                    Some(f) => self.bind(pat.id, f, &mut env),
                    None => self.expr(value, &env),
                },
                Stmt::Fn(fd) => self.bind(fd.id, LocalFn::Fn(fd), &mut env),
                Stmt::With { expr, .. } | Stmt::Var { value: expr, .. } | Stmt::Expr(expr) => self.expr(expr, &env),
                Stmt::Assign { target, value, span, .. } => {
                    // A compound assignment's method takes the place's
                    // value and `value`; an index's, the container, the
                    // index and the value.
                    let args = vec![None, frag_of(self, value, &env)];
                    self.dispatched(target.id, UseAt::Expr, None, &Use::Call(args), *span);
                    for seg in &target.segs {
                        if let PlaceSeg::Index(i) = seg {
                            self.dispatched(i.id, UseAt::Place, None, &Use::Call(Vec::new()), *span);
                            self.expr(i, &env);
                        }
                    }
                    self.expr(value, &env);
                }
            }
        }
        env
    }

    /// What `let pat = value` binds, seen from `env`: a function value the
    /// walk follows, which it returns for the caller to bind
    /// ([`Walk::local_fn`]); or else what each binder of `pat` holds, which
    /// it adds to `env`. Walking a block's statements and working out a
    /// block's value ([`frag_of`]) both ask it.
    fn let_binds(&self, pat: &'r Pat, value: &'r Expr, env: &mut SubEnv<'r>) -> Option<LocalFn<'r>> {
        if let (PatKind::Var(_), Some(f)) = (&pat.kind, self.local_fn(value, env)) {
            return Some(f);
        }
        if let Some(f) = frag_of(self, value, env) {
            bind_pattern(self.r, pat, f, &mut env.vals);
        }
        None
    }

    /// The scope of each arm of `match s { arms }`, from `env`: its pattern
    /// bound to what the scrutinee is, worked out once for every arm. A
    /// tuple written as the scrutinee is a value made of its items, and a
    /// tuple pattern reads each item back out of it ([`bind_pattern`]).
    /// Walking the arms and working out the match's value ([`frag_of`])
    /// both take an arm's scope from here.
    fn arm_envs(&self, s: &'r Expr, arms: &'r [Arm], env: &SubEnv<'r>) -> Vec<SubEnv<'r>> {
        let whole = frag_of(self, s, env);
        arms.iter()
            .map(|a| {
                let mut env2 = env.clone();
                if let Some(f) = &whole {
                    bind_pattern(self.r, &a.pat, f.clone(), &mut env2.vals);
                }
                env2
            })
            .collect()
    }

    /// What a `let` binding `value` to a name binds as a function value the
    /// walk follows: a lambda, or the name of a function (the target, a
    /// followed function value, a named function, a trait method or a
    /// built-in), not of a data value.
    fn local_fn(&self, value: &'r Expr, env: &SubEnv<'r>) -> Option<LocalFn<'r>> {
        let function = match (&value.kind, self.r.res.get(&value.id)) {
            (ExprKind::Lambda(ps, b), _) => return Some(LocalFn::Lambda(ps, b)),
            (ExprKind::Var(_), Some(Res::Local(LocalId(b)))) => env.fns.contains_key(b) || self.t.names(self.r, value),
            (ExprKind::Var(_), Some(Res::Value(ValueRef::Def(d)))) => matches!(self.r.def(*d).kind, DefKind::Fn | DefKind::ImplMethod),
            (ExprKind::Var(_), Some(Res::Value(_))) => true,
            _ => false,
        };
        function.then_some(LocalFn::Alias(value))
    }

    /// A followed function value with a number of its own, seeing `env`.
    fn closure(&mut self, f: LocalFn<'r>, env: &SubEnv<'r>) -> Rc<Closure<'r>> {
        self.closures += 1;
        Rc::new(Closure { id: self.closures, f, env: env.clone() })
    }

    /// Bind `binder` in `env` to the function value `f`.
    fn bind(&mut self, binder: NodeId, f: LocalFn<'r>, env: &mut SubEnv<'r>) {
        let c = self.closure(f, env);
        env.fns.insert(binder, c);
    }

    /// What code declared where `scope` holds sees, its parameters `params`
    /// added: each function binder of `scope` holds its function, seeing
    /// those declared before it, and nothing is known of any value binder
    /// (an enclosing function's value is a part of none of `params`).
    fn declared(&mut self, scope: &[Scoped<'r>], params: &[NodeId]) -> SubEnv<'r> {
        let mut env = SubEnv::default();
        for s in scope {
            match *s {
                Scoped::Fn(fd) => self.bind(fd.id, LocalFn::Fn(fd), &mut env),
                Scoped::Let(binder, value) => {
                    if let Some(f) = self.local_fn(value, &env) {
                        self.bind(binder, f, &mut env);
                    }
                }
            }
        }
        env.vals.extend(params.iter().enumerate().map(|(i, p)| (*p, Frag::At(i, false))));
        env
    }

    /// The followed function value `e` names in `env`.
    fn local(&self, e: &Expr, env: &SubEnv<'r>) -> Option<Rc<Closure<'r>>> {
        match (&e.kind, self.r.res.get(&e.id)) {
            (ExprKind::Var(_), Some(Res::Local(LocalId(b)))) => env.fns.get(b).cloned(),
            _ => None,
        }
    }

    /// Whether `e` names a local `fn` that `env` does not hold, other than
    /// the target (whose uses are accounted for as such): a value the walk
    /// knows nothing of. A run of a local `fn` binds the function itself
    /// and sees those declared before it, which a block binds in order, and
    /// the walk of a local `fn`'s own recursion starts from those in scope
    /// where it is declared ([`Walk::declared`]), so this does not happen; a
    /// use of one is refused all the same rather than ignored.
    fn unknown_local(&self, e: &Expr, env: &SubEnv<'r>) -> bool {
        match (&e.kind, self.r.res.get(&e.id)) {
            (ExprKind::Var(_), Some(Res::Local(LocalId(b)))) => self.r.local_fns.contains_key(b) && !env.fns.contains_key(b) && !self.t.names(self.r, e),
            _ => false,
        }
    }

    /// The definition node `n` names: a function by name, or (the head of
    /// dot-call `call`) the function inference chose for it
    /// ([`Resolved::direct_head`]).
    fn named(&self, n: &Expr, call: Option<NodeId>) -> Option<DefId> {
        match self.r.direct_head(n, call) {
            Some(crate::resolve::DirectCallee::Def(d)) => Some(d),
            _ => None,
        }
    }

    /// The function outside the group, with code here, that the call
    /// `call` with head `callee` and arguments `args` runs, when argument
    /// `j` is its parameter `j` (`in_order`, [`Walk::arguments`]): named,
    /// chosen for a dot-call, or the impl method a trait method's dispatch
    /// selects.
    fn callee(&self, call: NodeId, callee: &Expr, args: &[&Expr], in_order: bool) -> Option<DefId> {
        let to = self.named(callee, Some(call)).or_else(|| self.r.dispatch(callee.id).and_then(|u| u.direct))?;
        let f = self.r.fn_decl(to)?;
        (in_order && f.params.len() == args.len() && !self.group.contains(&to)).then_some(to)
    }

    /// The arguments of call `e`, whose head is `callee` and whose written
    /// arguments are `args`, receiver first for a dot-call ([`Walk::dot_call`]),
    /// and whether that is the order of the callee's parameters: not when
    /// the call names an argument, nor when a dot-call names or omits one
    /// (inference orders those, [`Resolved::dot_calls`]).
    fn arguments<'e>(&self, e: &Expr, callee: &'e Expr, mut args: Vec<&'e Expr>) -> (Vec<&'e Expr>, bool) {
        let dot = self.r.dot_calls.get(&e.id);
        if let (ExprKind::Field(base, _, _), true) = (&callee.kind, self.dot_call(e, callee)) {
            args.insert(0, base);
        }
        let in_order = !matches!(dot, Some(Some((_, false)))) && !args.iter().any(|a| matches!(a.kind, ExprKind::NamedArg { .. }));
        (args, in_order)
    }

    /// Whether call `e`, whose head is `callee`, is a dot-call, its receiver
    /// its first argument: as inference found, or, before types, whenever
    /// it is written as one, `x.f(...)` and not `(x.f)(...)`
    /// ([`Expr::as_method`]; the best case, as for any call whose callee
    /// only types decide: [`Resolved::before_types`]). A later round, with
    /// types, finds `x.f(...)` calling a function held in a field for what
    /// it is.
    fn dot_call(&self, e: &Expr, callee: &Expr) -> bool {
        callee.as_method().is_some() && (self.r.dot_calls.contains_key(&e.id) || self.r.before_types())
    }

    /// Whether a use of `a` may run the target: so whether, handed to a
    /// callee, the walk reads the callee's summary for it.
    fn may_reach(&self, a: &Expr, env: &SubEnv<'r>) -> bool {
        match &a.kind {
            ExprKind::Lambda(..) => return true,
            ExprKind::Block(b) => return block_tail(b).is_some_and(|t| self.may_reach(t, env)),
            ExprKind::Ascribe(x, _) => return self.may_reach(x, env),
            ExprKind::Var(_) => {}
            _ => return false,
        }
        if self.t.names(self.r, a) || self.local(a, env).is_some() {
            return true;
        }
        let Some(u) = self.r.dispatch(a.id) else { return false };
        let target = matches!(self.t, Target::Def(d) if u.all.contains(&d) || u.direct == Some(d));
        let bound = self.bound.as_ref().is_some_and(|b| u.poly.iter().any(|p| self.cx.may_run(p.tr, b.tr)));
        target || bound
    }

    /// What makes the value `e` computes, when that only hands back what it
    /// is given, and the expression each of its parameters is given (`None`
    /// for one not written): a call of a function that does
    /// ([`Parametric::fns`]), given each of its arguments in order, the
    /// receiver first for a dot-call; a constructor applied to its fields,
    /// by position or by name, or one with no field written alone
    /// ([`Parametric::ctors`]); a use listed in [`crate::resolve::TRUSTED`]
    /// (`push`, array `++`: [`Parametric::trusted`],
    /// [`Parametric::array_concat`]); a literal array,
    /// tuple or record, which is a function of its components that holds
    /// each where it is written.
    fn maker<'e>(&self, e: &'e Expr) -> Option<(std::borrow::Cow<'r, parametric::Sig>, Vec<Option<&'e Expr>>)> {
        use crate::types::Ty;
        use std::borrow::Cow;
        let r = self.r;
        let literal = |n: usize, ret: Ty| Cow::Owned(parametric::Sig { params: (0..n as u32).map(Ty::Gen).collect(), ret, vars: vec![None; n] });
        let (sig, args): (Cow<'r, parametric::Sig>, Vec<Option<&'e Expr>>) = match &e.kind {
            ExprKind::Array(xs) => (Cow::Owned(parametric::Sig { params: vec![Ty::Gen(0); xs.len()], ret: Ty::array(Ty::Gen(0)), vars: vec![None] }), xs.iter().map(Some).collect()),
            ExprKind::Tuple(xs) => (literal(xs.len(), Ty::Tuple((0..xs.len() as u32).map(Ty::Gen).collect())), xs.iter().map(Some).collect()),
            ExprKind::Record(fs) => {
                let row = Ty::row(fs.iter().zip(0u32..).map(|(f, k)| (crate::types::field_label(&f.name), vec![Ty::Gen(k)])).collect(), Ty::RowEmpty);
                (literal(fs.len(), Ty::Record(Box::new(row))), fs.iter().map(|f| Some(&f.value)).collect())
            }
            // Read for a dictionary that shows parts ([`BoundRead::shown`]),
            // a dict literal holds its keys and values, as a sorted one
            // does: they are its parts that the instance shows.
            ExprKind::Dict(es) if self.bound.as_ref().is_some_and(|b| b.shown) => {
                let ret = Ty::Con(crate::types::TyCon::Adt(r.std_type("Dict")?), vec![Ty::Gen(0), Ty::Gen(1)]);
                (Cow::Owned(parametric::Sig { params: es.iter().flat_map(|_| [Ty::Gen(0), Ty::Gen(1)]).collect(), ret, vars: vec![None; 2] }), es.iter().flat_map(|(k, v)| [Some(k), Some(v)]).collect())
            }
            ExprKind::Var(_) | ExprKind::Ctor(_) if matches!(r.res.get(&e.id), Some(Res::Value(ValueRef::Ctor(_)))) => {
                let Some(Res::Value(ValueRef::Ctor(c))) = r.res.get(&e.id) else { return None };
                (Cow::Borrowed(r.parametric.ctors.get(c.index())?), Vec::new())
            }
            ExprKind::StructLit { base: None, fields, .. } => {
                let c = *r.struct_ctor.get(&e.id)?;
                let names = r.ctor(c).field_names.as_ref()?;
                (Cow::Borrowed(r.parametric.ctors.get(c.index())?), names.iter().map(|n| fields.iter().find(|f| f.name == *n).map(|f| &f.value)).collect())
            }
            ExprKind::Binary(BinOp::Concat, a, b) => {
                let (sig, uses) = r.parametric.array_concat.as_ref()?;
                uses.contains(&e.id).then_some(())?;
                (Cow::Borrowed(sig), vec![Some(&**a), Some(&**b)])
            }
            _ => {
                let (callee, args) = e.resolved_call_parts(r)?;
                let sig = match r.res.get(&callee.id) {
                    Some(Res::Value(ValueRef::Ctor(c))) if matches!(callee.kind, ExprKind::Var(_) | ExprKind::Ctor(_)) => r.parametric.ctors.get(c.index())?,
                    Some(Res::Value(ValueRef::Builtin(b))) if matches!(callee.kind, ExprKind::Var(_)) => r.parametric.trusted.get(b)?,
                    _ => self.relied(self.named(callee, Some(e.id))?)?,
                };
                let (args, true) = self.arguments(e, callee, args) else { return None };
                (Cow::Borrowed(sig), args.into_iter().map(Some).collect())
            }
        };
        (args.len() == sig.params.len()).then_some((sig, args))
    }

    /// Which type variables of function `d` only hold values it was given
    /// ([`parametric`]), when the walk relies on it: for a function of the
    /// standard library only, for now.
    fn relied(&self, d: DefId) -> Option<&'r parametric::Sig> {
        let r = self.r;
        r.def(d).is_std.then(|| r.parametric.fns.get(&d)).flatten()
    }

    /// What a value `sig` makes is, its parameters given `frags`.
    fn made(&self, sig: &parametric::Sig, frags: &[Option<Frag>]) -> Option<Frag> {
        Frag::of(&sig.ret, &self.vars(sig, frags))
    }

    /// What the `for` loop `e` binds each time round, its value being `f`:
    /// what the loop's `next` hands back as an item, given the cursor its
    /// `iter` made of the value ([`for_impls`]), when the walk relies on
    /// both ([`Walk::relied`]). So a loop over a standard collection binds
    /// what that collection's own impls show it holds: an array's or a
    /// list's elements, a dictionary's entries, a set's elements, each a
    /// strict part of a parameter the collection is a part of. Before
    /// types, the best case: a part of the value.
    fn item(&self, e: &Expr, f: Option<Frag>) -> Option<Frag> {
        use crate::types::Ty;
        if self.r.before_types() {
            return read(self.r, f, None);
        }
        let (iter, next) = for_impls(self.r, e.id)?;
        let (iter, next) = (self.relied(iter)?, self.relied(next)?);
        let cursor = self.made(iter, &[f]);
        // `next` returns `Option[(Item, it)]`, as `Iterator` declares.
        let Ty::Con(_, opt) = &next.ret else { return None };
        let Some(Ty::Tuple(step)) = opt.first() else { return None };
        Frag::of(step.first()?, &self.vars(next, &[cursor]))
    }

    /// What each variable of `sig` holds, its parameters given `frags`.
    fn vars(&self, sig: &parametric::Sig, frags: &[Option<Frag>]) -> Rc<Vec<Option<Frag>>> {
        let vars = (0..sig.vars.len() as u32).map(|k| {
            if !sig.qualifies(k) {
                return None;
            }
            let mut out = Vec::new();
            for (p, f) in sig.params.iter().zip(frags) {
                if !matches!(p, crate::types::Ty::Fn(..)) {
                    supplies(p, f.clone(), k, &mut out);
                }
            }
            if !out.is_empty() {
                Frag::join(out)
            } else {
                // Nothing it is made from holds a value of the variable.
                (!sig.params.iter().any(|p| parametric::mentions(p, k))).then_some(Frag::Empty)
            }
        });
        Rc::new(vars.collect())
    }

    /// What a function handed to callee `to` at slot `j` is given in each
    /// of its parameters, when `to` only hands back what it is given: the
    /// values of its variables come from the arguments (`frags`).
    fn handed_params(&self, to: DefId, j: usize, frags: &[Option<Frag>]) -> Option<Vec<Option<Frag>>> {
        let sig = self.relied(to)?;
        let crate::types::Ty::Fn(cps, _, _) = sig.params.get(j)? else { return None };
        if frags.len() != sig.params.len() {
            return None;
        }
        let vars = self.vars(sig, frags);
        Some(cps.iter().map(|t| Frag::of(t, &vars)).collect())
    }

    /// What each call callee `to` makes of the function handed to it at
    /// slot `j` passes in each parameter, one call for each of its summary
    /// rows (`rows`), the arguments of the hand-over being `frags`, each a
    /// part of the parameter `row` says and its strict parts of what
    /// `parts` says: a part of the parameter the row names
    /// ([`compose_parts`]), or else what that parameter is given
    /// ([`Walk::handed_params`]). This is what a handed function receives,
    /// however it is written: the target handed by its name is called
    /// with it, and the code of a lambda handed in its place is walked
    /// with its parameters bound to it.
    fn handed_calls(&self, to: DefId, j: usize, rows: &[Row], row: &Row, parts: &Row, frags: &[Option<Frag>]) -> Vec<Vec<Option<Frag>>> {
        let given = self.handed_params(to, j, frags).unwrap_or_default();
        rows.iter()
            .map(|s| {
                let at = compose_parts(row, parts, s);
                (0..at.len().max(given.len()))
                    .map(|k| at.get(k).copied().flatten().map(|(i, st)| Frag::At(i, st)).or_else(|| given.get(k).cloned().flatten()))
                    .collect()
            })
            .collect()
    }

    fn expr(&mut self, e: &'r Expr, env: &SubEnv<'r>) {
        let r = self.r;
        if let Some((callee, args)) = e.resolved_call_parts(r) {
            return self.call(e, callee, args, env);
        }
        match &e.kind {
            ExprKind::Var(_) | ExprKind::Lambda(..) => self.meet(e, None, &Use::Value, e.span, env),
            // An operator or an index read calls the method its dispatch
            // selects with its operands.
            ExprKind::Binary(_, a, b) | ExprKind::Index(a, b) => {
                self.meet(e, None, &Use::Call(vec![frag_of(self, a, env), frag_of(self, b, env)]), e.span, env);
                self.expr(a, env);
                self.expr(b, env);
            }
            ExprKind::Unary(_, x) => {
                self.meet(e, None, &Use::Call(vec![frag_of(self, x, env)]), e.span, env);
                self.expr(x, env);
            }
            ExprKind::Interp(parts) => {
                self.meet(e, None, &Use::Call(Vec::new()), e.span, env);
                for p in parts {
                    if let InterpPart::Expr { expr: x, .. } = p {
                        self.dispatched(x.id, UseAt::Interp, None, &Use::Call(vec![frag_of(self, x, env)]), x.span);
                        self.expr(x, env);
                    }
                }
            }
            ExprKind::Match(s, arms) => {
                self.meet(e, None, &Use::Call(Vec::new()), e.span, env);
                self.expr(s, env);
                for (a, env2) in arms.iter().zip(self.arm_envs(s, arms, env)) {
                    if let Some(g) = &a.guard {
                        self.expr(g, &env2);
                    }
                    self.expr(&a.body, &env2);
                }
            }
            ExprKind::For { pat, iter, body } => {
                self.meet(e, None, &Use::Call(Vec::new()), e.span, env);
                self.expr(iter, env);
                let mut env2 = env.clone();
                if let Some(f) = self.item(e, frag_of(self, iter, env)) {
                    bind_pattern(r, pat, f, &mut env2.vals);
                }
                self.block(body, &env2);
            }
            _ => {
                // Every other expression (a literal's `FromInt`, a dict
                // literal's `Ord`) calls what its dispatch selects with
                // nothing known; then its direct children, through the
                // shared visitor (which also walks `finally` clauses).
                self.meet(e, None, &Use::Call(Vec::new()), e.span, env);
                for_each_child(e, &mut |c| match c {
                    Child::Expr(x) => self.expr(x, env),
                    Child::Block(b) => self.block(b, env),
                });
            }
        }
    }

    /// A call `e` of `callee` with `args`, the receiver first for a
    /// dot-call. Its head is met as called with what the arguments are; an
    /// argument that may run the target, at a slot of a callee outside the
    /// group that has code here, is met as handed to it; every other
    /// argument is walked as a value.
    fn call(&mut self, e: &'r Expr, callee: &'r Expr, args: Vec<&'r Expr>, env: &SubEnv<'r>) {
        let r = self.r;
        // The call's own node, and a pipe's right-hand call: what a use
        // there runs (a thrown value's conversion, the defaults a dot-call
        // omits) is given nothing known.
        self.meet(e, Some(e.id), &Use::Call(Vec::new()), e.span, env);
        if let ExprKind::Binary(BinOp::Pipe, _, rhs) = &e.kind {
            if matches!(rhs.kind, ExprKind::Call(..)) {
                self.dispatched(rhs.id, UseAt::Expr, None, &Use::Call(Vec::new()), rhs.span);
            }
        }
        let dot = self.dot_call(e, callee);
        let (args, in_order) = self.arguments(e, callee, args);
        let frags: Vec<Option<Frag>> = if in_order { args.iter().map(|a| frag_of(self, a, env)).collect() } else { Vec::new() };
        let row = row_of(&frags);
        let parts: Row = frags.iter().map(|f| inside(r, f.clone(), Ask::Summary)).collect();
        if dot {
            self.meet(callee, Some(e.id), &Use::Call(frags.clone()), e.span, env);
        } else {
            self.head(callee, Some(e.id), &Use::Call(frags.clone()), e.span, env);
        }
        let to = self.callee(e.id, callee, &args, in_order);
        let own = self.own.filter(|(o, _)| self.named(callee, Some(e.id)) == Some(*o));
        // Before types, the function a dot-call or a trait method's call
        // runs is not known: what it is handed it does not call
        // ([`Resolved::before_types`]).
        let unknown = r.before_types() && (dot || matches!(r.res.get(&callee.id), Some(Res::Value(ValueRef::Method(..)))));
        for (j, a) in args.into_iter().enumerate() {
            // The callee whose summary is read, calling itself, passes the
            // parameter on in the same slot.
            if own.is_some_and(|(_, slot)| slot == j) && self.t.names(r, a) {
                continue;
            }
            if unknown && self.may_reach(a, env) {
                self.head(a, None, &Use::Handed(Vec::new()), a.span, env);
                continue;
            }
            let Some(to) = to.filter(|_| self.may_reach(a, env)) else {
                self.expr(a, env);
                continue;
            };
            let (how, why) = match self.cx.summary(to, j) {
                Ok(rows) => (Use::Handed(self.handed_calls(to, j, &rows, &row, &parts, &frags)), None),
                Err(why) => (Use::Kept, Some(why)),
            };
            let outer = std::mem::replace(&mut self.handed, Some(Handed { to, why, via: None }));
            self.head(a, None, &how, a.span, env);
            self.handed = outer;
        }
    }

    /// The function value `n` computes, called or handed as `how`: a name or
    /// a lambda is met; a block's tail ([`block_tail`]), or an
    /// ascription's value, is that value, met as not called directly
    /// ([`Call::indirect`]), as through a local name; anything else is
    /// walked, its value used as a value.
    fn head(&mut self, n: &'r Expr, call: Option<NodeId>, how: &Use, span: Span, env: &SubEnv<'r>) {
        match &n.kind {
            ExprKind::Var(_) | ExprKind::Lambda(..) => self.meet(n, call, how, span, env),
            ExprKind::Block(b) if block_tail(b).is_some() => {
                self.meet(n, None, &Use::Call(Vec::new()), span, env);
                let env = self.stmts(b, env);
                let outer = std::mem::replace(&mut self.not_direct, Some(NotDirect::Wrapped));
                self.head(block_tail(b).expect("a tail"), None, how, span, &env);
                self.not_direct = outer;
            }
            ExprKind::Ascribe(x, _) => {
                self.meet(n, None, &Use::Call(Vec::new()), span, env);
                let outer = std::mem::replace(&mut self.not_direct, Some(NotDirect::Wrapped));
                self.head(x, None, how, span, env);
                self.not_direct = outer;
            }
            _ => self.expr(n, env),
        }
    }

    /// Meet node `n` (`call`: the call it is the head of), whose function is
    /// used as `how`. This is the one place that decides what an
    /// occurrence of the target or of a followed function value does, and
    /// the place most dispatches that may run the target are accounted
    /// for ([`Walk::dispatched`]); three are accounted for where they are
    /// found instead, not being a node's own: a pipe's right-hand call, an
    /// interpolated value's `Display`, and an index in a place.
    fn meet(&mut self, n: &'r Expr, call: Option<NodeId>, how: &Use, span: Span, env: &SubEnv<'r>) {
        let def = self.named(n, call);
        if self.t.names(self.r, n) || matches!(self.t, Target::Def(d) if def == Some(d) && !matches!(n.kind, ExprKind::Var(_))) {
            self.target_use(how, span, false);
        }
        // A dot-call's own node runs the defaults it omits.
        if call == Some(n.id) {
            if let Target::Def(d) = self.t {
                if self.r.dot_defaults.get(&n.id).is_some_and(|hs| hs.contains(&d)) {
                    self.target_use(&Use::Call(Vec::new()), span, false);
                }
            }
        }
        if let Some(l) = self.local(n, env) {
            self.apply(l, how, span);
        } else if let ExprKind::Lambda(ps, b) = &n.kind {
            let l = self.closure(LocalFn::Lambda(ps, b), env);
            self.apply(l, how, span);
        } else if self.unknown_local(n, env) {
            self.fail(span, NonTotal::NotStructural);
        }
        self.dispatched(n.id, UseAt::Expr, def, how, span);
    }

    /// The target itself, used as `how` (`dispatched`: named by a trait
    /// method whose dispatch selects it).
    fn target_use(&mut self, how: &Use, span: Span, dispatched: bool) {
        match how {
            Use::Call(args) => {
                let row = row_of(args);
                if let Some(slot) = self.uniform {
                    self.non_uniform |= dispatched || self.not_direct.is_some() || row.get(slot).copied().flatten() != Some((slot, false));
                }
                self.push(row, span, dispatched, false);
            }
            Use::Handed(calls) => {
                self.non_uniform |= self.uniform.is_some();
                for c in calls {
                    self.push(row_of(c), span, dispatched, true);
                }
            }
            Use::Kept => self.kept(span),
            Use::Value => self.fail(span, NonTotal::FirstClass),
        }
    }

    /// Walk the code of the followed function value `l` bound at `binder`,
    /// used as `how`: once per row of its calls, or once with its
    /// parameters unknown when they are not known.
    fn apply(&mut self, l: Rc<Closure<'r>>, how: &Use, span: Span) {
        if let LocalFn::Alias(x) = l.f {
            let outer = std::mem::replace(&mut self.not_direct, Some(NotDirect::Alias));
            self.meet(x, None, how, span, &l.env);
            self.not_direct = outer;
            return;
        }
        // A call passes the parameters its arguments are parts of.
        let calls = match how {
            Use::Call(args) => vec![row_of(args).into_iter().map(|a| a.map(|(i, s)| Frag::At(i, s))).collect()],
            Use::Handed(calls) if calls.len() <= MAX_RUNS => calls.clone(),
            _ => vec![Vec::new()],
        };
        for args in calls {
            if !self.done.insert((l.id, args.clone(), self.handed)) {
                continue;
            }
            if self.budget == 0 {
                return self.fail(span, NonTotal::TooManyRuns);
            }
            self.budget -= 1;
            match l.f {
                LocalFn::Lambda(ps, b) => self.run(ps, &[], b, &args, l.env.clone()),
                LocalFn::Fn(fd) => {
                    // A local `fn` sees itself.
                    let mut env = l.env.clone();
                    env.fns.insert(fd.id, l.clone());
                    self.run(&fd.params, &fd.contracts, &fd.body, &args, env)
                }
                LocalFn::Alias(_) => {}
            }
        }
    }

    /// Walk a function's contracts and body, in a run of its own that sees
    /// `env`, its parameters bound to what `args` says they receive.
    fn run(&mut self, ps: &'r [Param], contracts: &'r [Contract], body: &'r Block, args: &[Option<Frag>], mut env: SubEnv<'r>) {
        for (k, p) in ps.iter().enumerate() {
            if let Some(f) = args.get(k).cloned().flatten() {
                env.vals.insert(p.id, f.clone());
                if let Some(pat) = &p.pat {
                    bind_pattern(self.r, pat, f, &mut env.vals);
                }
            }
        }
        let in_local_fn = std::mem::replace(&mut self.in_local_fn, true);
        let not_direct = std::mem::replace(&mut self.not_direct, None);
        self.code(contracts, body, &env);
        self.in_local_fn = in_local_fn;
        self.not_direct = not_direct;
    }

    /// Account for the trait dispatch recorded at `(id, at)`, whose node
    /// names `def` and is used as `how`. A use that may run the target
    /// becomes calls of it: the method it selects is the target, called as
    /// `how` says; built-in structural instances run the target on parts of
    /// the operands, each in its operand's position; a dictionary it passes
    /// for a bound of the generic function `def` runs the target as that
    /// function's bound summary says. Reaching it any other way is refused.
    fn dispatched(&mut self, id: NodeId, at: UseAt, def: Option<DefId>, how: &Use, span: Span) {
        let Some(u) = self.r.dispatch_at(id, at) else { return };
        if let Target::Def(d) = self.t {
            if u.direct == Some(d) {
                self.target_use(how, span, true);
            }
            if u.parts.contains(&d) {
                match how {
                    // Each operand's parts: what every part the instance
                    // may run the target on is a part of.
                    Use::Call(args) => {
                        let row = self.structural(d, args);
                        self.push(row, span, true, false);
                    }
                    Use::Handed(calls) => {
                        for c in calls {
                            let row = self.structural(d, c);
                            self.push(row, span, true, true);
                        }
                    }
                    Use::Kept => self.kept(span),
                    Use::Value => self.indirect(span),
                }
            }
            for (dict, through) in [(&u.dict_root, Through::Root), (&u.dict_parts, Through::Parts), (&u.dict_shown, Through::Shown)] {
                if dict.contains(&d) {
                    self.bound_hand_over(d, def, how, through, span);
                }
            }
            if u.all.contains(&d) && u.direct != Some(d) && !u.parts.contains(&d) && !u.dict_root.contains(&d) && !u.dict_parts.contains(&d) && !u.dict_shown.contains(&d) {
                self.indirect(span);
            }
        }
        if self.bound.is_some() {
            self.bound_use(u, def, how);
        }
    }

    /// What every part of each of `args` that a built-in structural instance
    /// may run impl method `d` on is a part of ([`inside`] with
    /// [`Ask::Structural`]): asked of an operator's operands, and of the
    /// arguments of a generic function handed a dictionary that reaches `d`
    /// through such an instance. The values of `d`'s type inside a part of
    /// an argument are among those inside the argument.
    fn structural(&self, d: DefId, args: &[Option<Frag>]) -> Row {
        let ask = Ask::Structural(self.r.parametric.impl_types.get(&d).copied());
        args.iter().map(|f| inside(self.r, f.clone(), ask)).collect()
    }

    /// A dictionary that runs impl method `d` (the target), at the bound's
    /// own type, through built-in structural instances on parts of it, or
    /// as the instance it shows parts with (`through`), passed for a bound
    /// to the generic function `def` outside the group, used as `how`. The
    /// types are known here, so that is what runs. Each row of `def`'s
    /// bound summary says which of its parameters the bound's method is
    /// called on a part of, and each row of `how` what that parameter is
    /// given: together, one call of the target.
    /// Without a summary, or without such a function, it is refused.
    fn bound_hand_over(&mut self, d: DefId, def: Option<DefId>, how: &Use, through: Through, span: Span) {
        let r = self.r;
        let parts = through == Through::Parts;
        let (Some((tr, m)), Some(to)) = (impl_method(r, d), def.filter(|x| !self.group.contains(x))) else { return self.indirect(span) };
        // At the bound's own type the method runs on what the summary
        // names: a part of the argument, strict if either step is. Through
        // a structural instance it runs on the values of its type inside
        // that, which are among those inside the whole argument: the
        // argument, called or handed over, is asked what an operator's
        // operand is asked, and which part of it the summary names adds
        // nothing.
        let inside_of = |src: &Row, s: &Row| -> Row { s.iter().map(|a| a.and_then(|(j, _)| src.get(j).copied().flatten())).collect() };
        let (srcs, inside_argument) = match how {
            Use::Call(args) if parts => (Some(vec![self.structural(d, args)]), true),
            Use::Handed(calls) if parts => (Some(calls.iter().map(|c| self.structural(d, c)).collect()), true),
            _ => (how.rows().filter(|_| !parts), false),
        };
        let Some(srcs) = srcs else {
            return if matches!(how, Use::Kept) { self.kept(span) } else { self.indirect(span) };
        };
        match self.cx.bound_summary(to, tr, m, through == Through::Shown) {
            Ok(rows) => {
                let via = self.bound_trait(to, tr, through);
                let outer = std::mem::replace(&mut self.handed, Some(Handed { to, why: None, via: Some(via) }));
                for src in &srcs {
                    for s in rows.iter() {
                        self.push(if inside_argument { inside_of(src, s) } else { compose(src, s) }, span, true, true);
                    }
                }
                self.handed = outer;
            }
            Err(why) => self.fail(span, NonTotal::Kept { to: shown(&r.def(to).name), why, via: Some(r.trait_(self.bound_trait(to, tr, through)).name.clone()) }),
        }
    }

    /// The trait of the `where` bound of `to` that a dictionary running
    /// impls of `tr` is passed for, as messages name it: the first whose
    /// dictionary may run them (`Display` for `Show`, a subtrait for its
    /// supertrait), or, run as the instance it shows parts with
    /// (`through`), the first that shows parts with `tr`, itself or through
    /// a supertrait; else `tr`.
    fn bound_trait(&self, to: DefId, tr: TraitId, through: Through) -> TraitId {
        let r = self.r;
        let module = r.def(to).module;
        let names = |bt: &TraitId| if through == Through::Shown { crate::infer::with_supers(r, *bt).into_iter().any(|s| s != tr && crate::infer::shows_with(r, s) == tr) } else { self.cx.may_run(*bt, tr) };
        r.fn_decl(to).and_then(|f| f.bounds.iter().filter_map(|b| r.lookup_trait(module, &b.trait_name)).find(names)).unwrap_or(tr)
    }

    /// Reading a bound summary: the dispatch `u` at a node that names `def`,
    /// used as `how`. Each dictionary it uses that may run the bound's
    /// trait must be a bound, at its own type, either calling a method
    /// that runs the bound's method, as the solver relates them
    /// ([`crate::infer::method_runs`]: the method itself, a supertrait's
    /// method through a subtrait's bound, `display` for `show`; a row for
    /// each row of `how`), or passed on whole to `def`, which has a summary
    /// for it (each of its rows composed with each row of `how`).
    fn bound_use(&mut self, u: &DispatchUse, def: Option<DefId>, how: &Use) {
        let Some(b) = &self.bound else { return };
        let (tr, m, shown) = (b.tr, b.m.clone(), b.shown);
        let mi = self.r.trait_(tr).methods.iter().position(|x| x.name == m).map(|i| i as u32);
        let mut rows = Vec::new();
        let mut why = None;
        for p in u.poly.iter().filter(|p| self.cx.may_run(p.tr, tr)) {
            // Shown: a built-in structural instance on values holding ones
            // of the bound's type runs `m` on those, which are inside the
            // operands.
            if shown && !p.root {
                let inside_each = |args: &[Option<Frag>]| -> Row { args.iter().map(|f| inside(self.r, f.clone(), Ask::Structural(None))).collect() };
                match how {
                    Use::Call(args) => rows.push(inside_each(args)),
                    Use::Handed(calls) => rows.extend(calls.iter().map(|c| inside_each(c))),
                    Use::Kept | Use::Value => {
                        why = Some(NoSummary::Bound);
                        break;
                    }
                }
                continue;
            }
            let Some(srcs) = how.rows().filter(|_| p.root) else {
                why = Some(NoSummary::Bound);
                break;
            };
            match (p.method, def) {
                // Shown, a call at the bound's own type runs `m` only when
                // it calls `m` itself: any other method runs the instance
                // the dictionary was passed for.
                (Some((mt, k)), _) if shown => {
                    if mt == tr && Some(k) == mi {
                        rows.extend(srcs);
                    }
                }
                (Some((mt, k)), _) if mi.is_some() && crate::infer::method_runs(self.r, tr, mt, k) == mi => rows.extend(srcs),
                (None, Some(to)) if matches!(self.t, Target::Def(x) if x == to) => {
                    why = Some(NoSummary::OwnBound);
                    break;
                }
                (None, Some(to)) => match self.cx.bound_summary(to, tr, &m, shown) {
                    Ok(s) => rows.extend(srcs.iter().flat_map(|src| s.iter().map(move |s| compose(src, s)))),
                    Err(_) => {
                        why = Some(NoSummary::Bound);
                        break;
                    }
                },
                _ => {
                    why = Some(NoSummary::Bound);
                    break;
                }
            }
        }
        if let Some(b) = &mut self.bound {
            b.rows.extend(rows);
            if b.why.is_none() {
                b.why = why;
            }
        }
    }
}

/// Bind the variables of pattern `p`, matched against a value that is `f`.
/// Matched against no value at all ([`Frag::Empty`]: what a field of a
/// value holds when no value it was made from fits there, as an `Err`'s
/// in a value only `Ok` made), the pattern is never matched, and each of
/// its variables is no value either.
fn bind_pattern(r: &Resolved, p: &Pat, f: Frag, env: &mut Vals) {
    use crate::types::{Ty, TyCon};
    let (ty, vars) = match f {
        Frag::At(idx, strict) => return bind_part(p, (idx, strict), env),
        Frag::Fresh { ref ty, ref vars } => (ty.clone(), vars.clone()),
        Frag::Empty => {
            for (b, _) in p.binders() {
                env.insert(b, Frag::Empty);
            }
            return;
        }
    };
    let sub = |p: &Pat, t: Option<Ty>, env: &mut Vals| {
        if let Some(g) = t.and_then(|t| Frag::of(&t, &vars)) {
            bind_pattern(r, p, g, env);
        }
    };
    match (&p.kind, &*ty) {
        (PatKind::Var(_), _) => {
            env.insert(p.id, f);
        }
        (PatKind::As(_, inner), _) => {
            env.insert(p.id, f.clone());
            bind_pattern(r, inner, f, env);
        }
        (PatKind::Tuple(ps), Ty::Tuple(ts)) if ps.len() == ts.len() => {
            for (q, t) in ps.iter().zip(ts) {
                sub(q, Some(t.clone()), env);
            }
        }
        (PatKind::Ctor(_, ps), Ty::Con(TyCon::Adt(tid), args)) => {
            let Some(c) = r.pat_ctor.get(&p.id).copied().filter(|c| r.ctor(*c).type_id == *tid) else { return };
            for (k, q) in ps.iter().enumerate() {
                sub(q, ctor_field(r, c, args, k), env);
            }
        }
        (PatKind::Struct(_, fs, _), Ty::Con(TyCon::Adt(tid), args)) => {
            let Some(c) = r.pat_ctor.get(&p.id).copied().filter(|c| r.ctor(*c).type_id == *tid) else { return };
            let Some(names) = r.ctor(c).field_names.clone() else { return };
            for (name, q, id) in fs {
                let t = names.iter().position(|n| n == name).and_then(|k| ctor_field(r, c, args, k));
                match q {
                    Some(q) => sub(q, t, env),
                    None => {
                        if let Some(g) = t.and_then(|t| Frag::of(&t, &vars)) {
                            env.insert(*id, g);
                        }
                    }
                }
            }
        }
        (PatKind::Record(fs, _), Ty::Record(row)) => {
            let fields = row.row_parts().0;
            for (name, q, id) in fs {
                let name = crate::types::field_label(name);
                let t = fields.iter().find(|(l, _)| *l == name).and_then(|(_, ts)| ts.first().cloned());
                match q {
                    Some(q) => sub(q, t, env),
                    None => {
                        if let Some(g) = t.and_then(|t| Frag::of(&t, &vars)) {
                            env.insert(*id, g);
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Bind the variables of pattern `p`, matched against parameter `idx` or a
/// part of it (a strict one: `strict`).
fn bind_part(p: &Pat, (idx, strict): (usize, bool), env: &mut Vals) {
    match &p.kind {
        PatKind::Var(_) => {
            env.insert(p.id, Frag::At(idx, strict));
        }
        PatKind::As(_, inner) => {
            env.insert(p.id, Frag::At(idx, strict));
            bind_part(inner, (idx, strict), env);
        }
        // A component of a tuple, like a field, is a strict part of it.
        PatKind::Ctor(_, args) | PatKind::Tuple(args) => {
            for a in args {
                for (b, _) in a.binders() {
                    env.insert(b, Frag::At(idx, true));
                }
            }
        }
        // `Node { tail }` / `Node { tail = t, .. }`: every field binder is a
        // strict subterm, like a positional constructor's.
        PatKind::Struct(..) | PatKind::Record(..) => {
            for (b, _) in p.binders() {
                env.insert(b, Frag::At(idx, true));
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row as the golden list spells it: `p0` a parameter, `p0<` a strict
    /// part of it, `_` nothing known.
    fn spell(row: &Row) -> String {
        let a: Vec<String> = row.iter().map(|a| match a {
            Some((i, false)) => format!("p{i}"),
            Some((i, true)) => format!("p{i}<"),
            None => "_".into(),
        }).collect();
        format!("({})", a.join(", "))
    }

    fn spell_summary(s: &Summary) -> String {
        match s {
            Ok(rows) => {
                let mut v: Vec<String> = rows.iter().map(spell).collect();
                v.sort();
                if v.is_empty() { "never called".into() } else { v.join(" ") }
            }
            Err(why) => format!("none: {why:?}"),
        }
    }

    /// The summaries of every `std` function: for each parameter of a
    /// function type, and for each method of `Eq`, `Ord` and `Show` when it
    /// has a bound of that trait.
    fn std_summaries(r: &Resolved) -> String {
        let cx = Cx::new(r);
        let traits: Vec<TraitId> = ["Eq", "Ord", "Show"].iter().filter_map(|t| r.trait_named(t)).collect();
        let mut out = Vec::new();
        for def in r.defs.iter().filter(|d| d.is_std && d.kind == DefKind::Fn) {
            let Some(f) = r.fn_decl(def.id) else { continue };
            for (j, p) in f.params.iter().enumerate() {
                if matches!(p.ty, Some(TypeExpr::Fn { .. })) {
                    out.push(format!("{} {}: {}", def.qualified, p.name, spell_summary(&cx.summary(def.id, j))));
                }
            }
            for &tr in &traits {
                let t = r.trait_(tr);
                if f.bounds.iter().any(|b| b.trait_name.name == t.name) {
                    for m in &t.methods {
                        out.push(format!("{} where {}: {}", def.qualified, m.name, spell_summary(&cx.bound_summary(def.id, tr, &m.name, false))));
                    }
                }
            }
        }
        out.sort();
        out.join("\n")
    }

    #[test]
    fn std_function_summaries() {
        let c = crate::driver::check_str("t.ker", "fn main() { }\n");
        assert!(c.ok(), "{}", c.render());
        let got = std_summaries(&c.resolved);
        assert_eq!(got, STD_SUMMARIES.trim(), "the summaries of std functions changed; if that is intended, replace STD_SUMMARIES with:\n{got}");
    }

    /// What `std_function_summaries` expects.
    const STD_SUMMARIES: &str = "
abs where cmp: (p0, _)
all p: (p0<)
all_from p: (p0<)
any p: (p0<)
any_from p: (p0<)
array::group_by key: (p0<)
array::group_by where cmp: none: Bound
array::sort where cmp: none: Bound
array::unique where cmp: none: Bound
attempt body: ()
dict::contains where cmp: none: Bound
dict::from_array where cmp: none: Bound
dict::get where cmp: none: Bound
dict::get_or where cmp: none: Bound
dict::has where cmp: none: Bound
dict::insert where cmp: none: Bound
dict::map_values f: (p0<)
dict::remove where cmp: (p0<, p1)
dict::same_bindings where cmp: none: Bound
dict::same_bindings where eq: (p1<, p0<)
dict_assert_eq where eq: none: Bound
dict_assert_order_ok where cmp: none: Bound
dict_assert_order_ok where eq: none: Bound
dict_index_from where cmp: none: OwnBound
env::with_vars body: ()
eq where eq: (p0, p1)
filter keep: (p0<)
filter_from keep: (p0<)
fold f: (_, p0<) (p1, p0<)
fold_from f: (_, p0<) (p1, p0<)
ge where cmp: (p0, p1)
group_by key: (p0<)
group_by where cmp: none: Bound
gt where cmp: (p0, p1)
isolate::run f: none: Kept
le where cmp: (p0, p1)
list::all p: (p0<)
list::any p: (p0<)
list::filter keep: (p0<)
list::fold f: (_, p0<) (p1, p0<)
list::map f: (p0<)
list::sort where cmp: none: Bound
lt where cmp: (p0, p1)
map f: (p0<)
map_from f: (p0<)
max where cmp: (p0, p1)
merge_sorted where cmp: none: OwnBound
min where cmp: (p0, p1)
option::filter keep: (p0<)
option::map f: (p0<)
par_map f: (p0<)
prim__device_session body: (_)
range::all p: (_) (p0<)
range::any p: (_) (p0<)
range::filter keep: (_) (p0<)
range::fold f: (_, _) (p1, p0<)
range::map f: (_) (p0<)
range_all_from p: (_) (p0)
range_any_from p: (_) (p0)
range_fold_from f: (_, _) (p2, p0)
result::map f: (p0<)
seeded action: ()
set::contains where cmp: none: Bound
set::from_array where cmp: none: Bound
set::insert where cmp: none: Bound
set::range where cmp: (p0<, p1) (p0<, p2)
set::remove where cmp: (p0<, p1)
sort where cmp: none: Bound
sort_range where cmp: none: Bound
sorted_dict::contains where cmp: none: Bound
sorted_dict::from_array where cmp: none: Bound
sorted_dict::get where cmp: none: Bound
sorted_dict::get_or where cmp: none: Bound
sorted_dict::has where cmp: none: Bound
sorted_dict::insert where cmp: none: Bound
sorted_dict::range where cmp: (p0<, p1) (p0<, p2)
sorted_dict::remove where cmp: none: Bound
sorted_search where cmp: none: OwnBound
tabulate f: (_)
tabulate_from f: (_) (p2)
task::group body: ()
task::spawn work: none: Kept
task::spawn_finally fin: none: Kept
task::spawn_finally work: none: Kept
tensor_build1 f: (p0<)
tensor_build2 f: (p0<, p1<)
tensor_build3 f: (p0<, p1<, p2<)
tensor_sum_for1 f: (p2<)
tensor_sum_for2 f: (p2<, p3<)
tensor_sum_for3 f: (p2<, p3<, p4<)
transactional body: none: Kept
transactional with_state: (p1)
with_temp_dir body: ()
with_timeout body: ()
zip_from f: (p0<, p1<)
zip_with f: (p0<, p1<)
";

    type Calls = Vec<(usize, usize, Row)>;

    fn decide(arity: &[usize], calls: &Calls) -> Decision {
        let rows: Vec<(usize, usize, &[Option<(usize, bool)>])> = calls.iter().map(|(f, g, r)| (*f, *g, r.as_slice())).collect();
        size_change(arity, &rows)
    }

    /// The rule the criterion replaced: some choice of one parameter per
    /// member receives, at every call, a strict part of the caller's chosen
    /// parameter.
    fn one_position_per_member(arity: &[usize], calls: &Calls) -> bool {
        let total: usize = arity.iter().product();
        let mut choice = vec![0usize; arity.len()];
        (0..total).any(|k| {
            let mut rest = k;
            for (i, n) in arity.iter().enumerate() {
                choice[i] = rest % n;
                rest /= n;
            }
            calls.iter().all(|(f, g, row)| row.get(choice[*g]).copied().flatten() == Some((choice[*f], true)))
        })
    }

    /// xorshift64*, so the cases are the same on every run.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    fn random_call(rng: &mut Rng, arity: &[usize]) -> (usize, usize, Row) {
        let (f, g) = (rng.below(arity.len()), rng.below(arity.len()));
        let row = (0..arity[g]).map(|_| if rng.below(3) == 0 { None } else { Some((rng.below(arity[f]), rng.below(2) == 0)) }).collect();
        (f, g, row)
    }

    fn verdict(d: &Decision) -> u8 {
        match d {
            Decision::Ends => 0,
            Decision::Loops(_) => 1,
            Decision::TooLarge => 2,
        }
    }

    #[test]
    fn size_change_keeps_every_old_acceptance_ignores_order_and_never_gains_from_a_call() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let (mut old_ok, mut new_ok) = (0, 0);
        for _ in 0..20_000 {
            let arity: Vec<usize> = (0..1 + rng.below(3)).map(|_| 1 + rng.below(3)).collect();
            let calls: Calls = (0..1 + rng.below(5)).map(|_| random_call(&mut rng, &arity)).collect();
            let d = decide(&arity, &calls);
            // (a) what the old rule accepted, the criterion accepts.
            if one_position_per_member(&arity, &calls) {
                old_ok += 1;
                assert_eq!(d, Decision::Ends, "{arity:?} {calls:?}");
            }
            if d == Decision::Ends {
                new_ok += 1;
            }
            // (b) the verdict does not depend on the order of the calls.
            let mut shuffled = calls.clone();
            for i in (1..shuffled.len()).rev() {
                shuffled.swap(i, rng.below(i + 1));
            }
            assert_eq!(verdict(&decide(&arity, &shuffled)), verdict(&d), "{arity:?} {calls:?}");
            // (c) one more call never turns a refusal into an acceptance.
            if d != Decision::Ends {
                let mut more = calls.clone();
                more.push(random_call(&mut rng, &arity));
                assert_ne!(decide(&arity, &more), Decision::Ends, "{arity:?} {more:?}");
            }
            // A witness runs from a member back to it through the calls given.
            if let Decision::Loops(path) = &d {
                assert_eq!(calls[path[0]].0, calls[*path.last().unwrap()].1);
                assert!(path.windows(2).all(|w| calls[w[0]].1 == calls[w[1]].0));
            }
        }
        // The criterion accepts strictly more than the old rule did here.
        assert!(new_ok > old_ok, "{new_ok} {old_ok}");
        // A ring of functions of one parameter, each handing a strict part
        // of it to the next: the closure holds one row from each member to
        // each, so a thousand are followed and one more is too many.
        let ring = |n: usize| -> Calls { (0..n).map(|i| (i, (i + 1) % n, vec![Some((0, true))])).collect() };
        assert_eq!(decide(&[1; 1000], &ring(1000)), Decision::Ends);
        assert_eq!(decide(&[1; 1001], &ring(1001)), Decision::TooLarge);
    }

    #[test]
    fn size_change_decides_the_classic_shapes() {
        let lt = |i| Some((i, true));
        let le = |i| Some((i, false));
        // merge(xs, b) and merge(a, ys); Ackermann; interleave(b, xs).
        assert_eq!(decide(&[2], &vec![(0, 0, vec![lt(0), le(1)]), (0, 0, vec![le(0), lt(1)])]), Decision::Ends);
        assert_eq!(decide(&[2], &vec![(0, 0, vec![lt(0), None]), (0, 0, vec![lt(0), None]), (0, 0, vec![le(0), lt(1)])]), Decision::Ends);
        assert_eq!(decide(&[2], &vec![(0, 0, vec![le(1), lt(0)])]), Decision::Ends);
        // f(a, b, c) -> f(b, c, a'), and the same with nothing smaller.
        assert_eq!(decide(&[3], &vec![(0, 0, vec![le(1), le(2), lt(0)])]), Decision::Ends);
        assert!(matches!(decide(&[3], &vec![(0, 0, vec![le(1), le(2), le(0)])]), Decision::Loops(_)));
        // f(a, b) -> f(b, a): the swap twice is the identity.
        assert_eq!(decide(&[2], &vec![(0, 0, vec![le(1), le(0)])]), Decision::Loops(vec![0, 0]));
        // even/odd; a mutual swap; a cycle where one member grows.
        assert_eq!(decide(&[1, 1], &vec![(0, 1, vec![lt(0)]), (1, 0, vec![lt(0)])]), Decision::Ends);
        assert_eq!(decide(&[2, 2], &vec![(0, 1, vec![le(1), lt(0)]), (1, 0, vec![le(1), le(0)])]), Decision::Ends);
        assert_eq!(decide(&[1, 1], &vec![(0, 1, vec![lt(0)]), (1, 0, vec![None])]), Decision::Loops(vec![0, 1]));
        // A swap and a rotation of eight parameters reach all 40,320 of
        // their orders, within the cap; the swap twice keeps every
        // argument where it was, so the group loops.
        let swap: Row = (0..8).map(|j| le([1, 0, 2, 3, 4, 5, 6, 7][j])).collect();
        let rotate: Row = (0..8).map(|j| le((j + 1) % 8)).collect();
        assert_eq!(decide(&[8], &vec![(0, 0, swap), (0, 0, rotate)]), Decision::Loops(vec![0, 0]));
        // Of nine parameters, the 362,880 orders hold over a million cells:
        // the closure stops part way. Of sixty, it stops after about 16,700
        // rows, as early as the cells allow.
        for n in [9, 60] {
            let swap: Row = (0..n).map(|j| le(if j < 2 { 1 - j } else { j })).collect();
            let rotate: Row = (0..n).map(|j| le((j + 1) % n)).collect();
            assert_eq!(decide(&[n], &vec![(0, 0, swap), (0, 0, rotate)]), Decision::TooLarge, "{n}");
        }
        assert!(!too_large(MAX_ROWS, usize::MAX) && !too_large(usize::MAX, MAX_CELLS) && too_large(MAX_ROWS + 1, MAX_CELLS + 1));
        assert_eq!((grouped(MAX_ROWS), grouped(MAX_CELLS), grouped(999), grouped(1_000)), ("10,000".into(), "1,000,000".into(), "999".into(), "1,000".into()));
    }
}
