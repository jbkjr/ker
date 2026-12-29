//! The program's call graph after type checking, by callable unit.
//!
//! Every unit of code that can be a root or a callee has one
//! [`CallableId`]: a definition, a trait method's default body (checked
//! generically, or as an impl that inherits it runs it) and a local `fn`.
//! Its edges are what its own code calls: names, the dot-call callees and
//! default arguments inference chose, the impl methods its trait dispatches
//! run, and the invariants of the types it makes values of (a type stands
//! for its invariants).
//!
//! The graph answers the cautious "may" questions about source code:
//! totality, recursion and `ker audit`'s, and which callees an `@exact`
//! function names. What running some code executes is asked of the lowered
//! program, which both back ends run ([`crate::core_ir::Program::runs`]).
//!
//! A dispatch through a given (on a still-polymorphic type) is open for the
//! callable whose scheme binds the given's type: any impl may run there.
//! A generalized local `fn`'s own variables are settled by its calls, an
//! outer definition's by its callers, so a local `fn`'s dispatch is open for
//! each enclosing callable out to that one (and for a function whose
//! parameter default it is in). A use at a known type records the impls it
//! selects, those the callee's bounds dispatch to included, among its own
//! calls. So a callable reaches what its own open dispatches may run and
//! what their open dispatches may run in turn, then what each of these
//! calls, but never the open dispatches of a callee reached through a call.

use std::collections::{HashMap, HashSet};

use crate::ast::{Attr, AttrKind, Block, Expr, ExprKind, FnDecl, ItemKind, NodeId, Pat, PatKind, Place, Stmt};
use crate::infer::{DotCall, Inst, Target, Typed};
use crate::span::{SourceId, Span};
use crate::totality::{for_each_child, visit_own_block, visit_own_block_dispatches, visit_own_expr, visit_own_expr_dispatches, Child};
use crate::types::Ty;

use super::{strongly_connected, DefId, DefKind, ImplId, LocalId, Res, Resolved, TraitId, ValueRef};

/// Where a callable's `@exact` or `@kernel` promise comes from
/// ([`Resolved::promise`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Promise {
    /// Where an error that has no more precise place is reported: the
    /// attribute, or for an impl method its trait binds, the method's name.
    pub span: Span,
    /// The trait whose method declares the promise an impl method keeps.
    pub by_trait: Option<TraitId>,
}

/// A unit of code that can be a root or a callee.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CallableId {
    /// A function, impl method, top-level `let`, test or property, or the
    /// invariants of a type (which code that builds a value of it names).
    Def(DefId),
    /// A trait method as the trait declares it: its default body, run by
    /// a use whose impl is not known, and its parameters' defaults.
    Default(TraitId, u32),
    /// A trait's default method as an impl that does not define it runs it.
    /// The methods it runs through `Self` at that impl are edges of the use
    /// that runs it (`DispatchUse::all` lists them); reached through an open
    /// dispatch, its own dispatches are open.
    Inherited(ImplId, u32),
    /// A local `fn`, by its binder.
    Local(NodeId),
}

/// A piece of the code a callable runs itself.
#[derive(Clone, Copy)]
pub enum Code<'a> {
    Expr(&'a Expr),
    Block(&'a Block),
}

impl<'a> Code<'a> {
    /// Every expression, local `fn` bodies included.
    pub fn visit(self, f: &mut dyn FnMut(&Expr)) {
        match self {
            Code::Expr(e) => crate::totality::visit_expr(e, f),
            Code::Block(b) => crate::totality::visit_block(b, f),
        }
    }

    /// Every expression, without the local `fn`s declared inside.
    pub fn visit_own(self, f: &mut dyn FnMut(&Expr)) {
        match self {
            Code::Expr(e) => visit_own_expr(e, f),
            Code::Block(b) => visit_own_block(b, f),
        }
    }

    /// Every assignment's target, without the local `fn`s declared inside.
    fn visit_own_targets(self, f: &mut dyn FnMut(&Place)) {
        fn go(n: Node<'_>, f: &mut dyn FnMut(&Place)) {
            if let Node::Stmt(Stmt::Assign { target, .. }) = n {
                f(target);
            }
            n.children(&mut |_, c| {
                if !matches!(c, Node::Fn(_)) {
                    go(c, f);
                }
            });
        }
        go(Node::of(self), f);
    }

    /// Every trait dispatch, without the local `fn`s declared inside.
    pub fn visit_own_dispatches<'r>(self, r: &'r Resolved, f: &mut crate::totality::OnDispatch<'_, 'r>) {
        match self {
            Code::Expr(e) => visit_own_expr_dispatches(r, e, f),
            Code::Block(b) => visit_own_block_dispatches(r, b, f),
        }
    }

    /// The local `fn`s declared in this code, not those inside another.
    fn local_decls(self, out: &mut Vec<&'a FnDecl>) {
        decls(Node::of(self), false, &mut Vec::new(), &mut |f, _| out.push(f));
    }
}

/// A node on the way from a piece of code to a local `fn` declared in it.
#[derive(Clone, Copy)]
enum Node<'a> {
    Expr(&'a Expr),
    Block(&'a Block),
    /// A statement other than a local `fn`: its children are the
    /// expressions it evaluates ([`Stmt::exprs`]).
    Stmt(&'a Stmt),
    Fn(&'a FnDecl),
}

impl<'a> Node<'a> {
    fn of(c: Code<'a>) -> Node<'a> {
        match c {
            Code::Expr(e) => Node::Expr(e),
            Code::Block(b) => Node::Block(b),
        }
    }

    fn stmt(s: &'a Stmt) -> Node<'a> {
        match s {
            Stmt::Fn(f) => Node::Fn(f),
            _ => Node::Stmt(s),
        }
    }

    fn child_of(c: Child<'a>) -> Node<'a> {
        match c {
            Child::Expr(e) => Node::Expr(e),
            Child::Block(b) => Node::Block(b),
        }
    }

    /// Each child with its index.
    fn children(self, f: &mut dyn FnMut(usize, Node<'a>)) {
        match self {
            Node::Block(b) => {
                b.stmts.iter().enumerate().for_each(|(i, s)| f(i, Node::stmt(s)));
                if let Some(t) = &b.tail {
                    f(b.stmts.len(), Node::Expr(t));
                }
            }
            Node::Stmt(s) => s.exprs().enumerate().for_each(|(i, e)| f(i, Node::Expr(e))),
            Node::Fn(d) => {
                d.contracts.iter().enumerate().for_each(|(i, c)| f(i, Node::Expr(&c.expr)));
                f(d.contracts.len(), Node::Block(&d.body));
            }
            Node::Expr(e) => {
                let mut i = 0;
                for_each_child(e, &mut |c| {
                    f(i, Node::child_of(c));
                    i += 1;
                });
            }
        }
    }

    /// The child at index `i` (a block's statement in constant time).
    fn child(self, i: usize) -> Option<Node<'a>> {
        match self {
            Node::Block(b) => match b.stmts.get(i) {
                Some(s) => Some(Node::stmt(s)),
                None => b.tail.as_deref().filter(|_| i == b.stmts.len()).map(Node::Expr),
            },
            Node::Fn(d) => match d.contracts.get(i) {
                Some(c) => Some(Node::Expr(&c.expr)),
                None => (i == d.contracts.len()).then_some(Node::Block(&d.body)),
            },
            Node::Stmt(s) => s.exprs().nth(i).map(Node::Expr),
            Node::Expr(_) => {
                let mut out = None;
                self.children(&mut |k, n| {
                    if k == i {
                        out = Some(n);
                    }
                });
                out
            }
        }
    }
}

/// The local `fn`s declared under `node` (inside one another too if
/// `nested`), each with its index path from `node`.
fn decls<'a>(node: Node<'a>, nested: bool, path: &mut Vec<u32>, f: &mut dyn FnMut(&'a FnDecl, &[u32])) {
    node.children(&mut |i, n| {
        path.push(i as u32);
        if let Node::Fn(d) = n {
            f(d, path);
        }
        if nested || !matches!(n, Node::Fn(_)) {
            decls(n, nested, path, f);
        }
        path.pop();
    });
}

/// A use's dispatch through a given: on a still-polymorphic type.
#[derive(Clone, Debug)]
pub struct OpenDispatch {
    pub span: Span,
    /// The trait it dispatches.
    pub tr: TraitId,
    /// Its type mentions a type parameter (a definition's or a generalized
    /// local `fn`'s); otherwise it is a goal the solver could not settle
    /// when asked whose type became known later.
    pub at_param: bool,
    /// What it may run: the method of every impl of the trait.
    runs: Vec<CallableId>,
}

/// The call graph (empty before type checking).
#[derive(Debug, Default)]
pub struct CallGraph {
    /// Every callable, sorted.
    ids: Vec<CallableId>,
    /// What each callable's own code calls, with the first use's span, in
    /// source order.
    calls: HashMap<CallableId, Vec<(CallableId, Span)>>,
    /// The hidden functions computing each callable's parameter defaults:
    /// a call that omits the argument runs one, so the callable answers for
    /// them, but they are not its calls (a default may call its function).
    owned: HashMap<CallableId, Vec<(CallableId, Span)>>,
    /// Each callable's dispatches on a still-polymorphic type, and those of
    /// its parameter defaults and of the local `fn`s declared in it (see the
    /// module comment). What they may run is followed from a root and from
    /// what these edges reach, not from a callee.
    open: HashMap<CallableId, Vec<OpenDispatch>>,
    /// The callables in a cycle of calls.
    recursive: HashSet<CallableId>,
    /// Where each local `fn` is declared: the index of the piece of its
    /// owner's code, then the index path to it from there.
    local_at: HashMap<NodeId, Vec<u32>>,
    /// The expressions of the named local functions their definition never
    /// reaches.
    unreached: HashSet<NodeId>,
}

impl CallGraph {
    /// Record where each local `fn` is declared, once resolution has its
    /// final code: from then on [`Resolved::callable_code`] reads a local
    /// `fn`'s, type checking included.
    pub fn locate_locals(r: &mut Resolved) {
        r.callables = CallGraph { local_at: locate(r), ..CallGraph::default() };
        r.callables.unreached = unreached(r);
    }

    /// Build `r`'s call graph into `r.callables`.
    pub fn build(r: &mut Resolved, t: &Typed) {
        let mut g = CallGraph::edges(r, t);
        g.local_at = std::mem::take(&mut r.callables.local_at);
        g.unreached = std::mem::take(&mut r.callables.unreached);
        r.callables = g;
    }

    /// Whether the expression `id` is in a named local function that its
    /// definition never reaches ([`unreached`]): a use there runs nothing.
    pub fn unreached(&self, id: NodeId) -> bool {
        self.unreached.contains(&id)
    }

    fn edges(r: &Resolved, t: &Typed) -> CallGraph {
        let mut ids: Vec<CallableId> = r.defs.iter().filter(|d| is_code_def(r, d.id)).map(|d| CallableId::Def(d.id)).collect();
        ids.extend(r.traits.iter().flat_map(|tr| (0..tr.methods.len() as u32).map(move |i| CallableId::Default(tr.id, i))));
        ids.extend(r.local_fns.keys().map(|b| CallableId::Local(*b)));
        let mut known: HashSet<CallableId> = ids.iter().copied().collect();
        let mut g = CallGraph::default();
        // The callables declaring each local `fn` (a trait default's, the
        // default and each impl that inherits it), and its open dispatches.
        let mut declarers: HashMap<NodeId, Vec<CallableId>> = HashMap::new();
        let mut local_opens: Vec<(NodeId, OpenDispatch, Vec<u32>)> = Vec::new();
        // The variables of the schemes of definitions and local `fn`s.
        let params: HashSet<u32> = t.generic_vars.values().flatten().filter_map(|v| if let Ty::Var(x) = v { Some(*x) } else { None }).chain(t.local_schemes.values().flatten().copied()).collect();
        let mut k = 0;
        while k < ids.len() {
            let c = ids[k];
            let (calls, opens) = calls_of(r, t, c, &params);
            for &x in calls.iter().map(|(x, _)| x).chain(opens.iter().flat_map(|(o, _)| &o.runs)) {
                if known.insert(x) {
                    ids.push(x);
                }
            }
            for piece in r.callable_code(c) {
                let mut decls = Vec::new();
                piece.local_decls(&mut decls);
                decls.iter().for_each(|f| declarers.entry(f.id).or_default().push(c));
            }
            g.calls.insert(c, calls);
            if let CallableId::Local(b) = c {
                local_opens.extend(opens.iter().map(|(o, vars)| (b, o.clone(), vars.clone())));
            }
            if !opens.is_empty() {
                g.open.insert(c, opens.into_iter().map(|(o, _)| o).collect());
            }
            let owned = r.owned_defaults(c);
            if !owned.is_empty() {
                g.owned.insert(c, owned.into_iter().map(|h| (CallableId::Def(h), r.def(h).span)).collect());
            }
            k += 1;
        }
        // A local `fn`'s dispatch through a given is open for the callable
        // whose scheme binds the given's type variables, the local `fn` and
        // each enclosing callable out to it: a generalized local `fn`'s own
        // variables are settled by its calls, an outer definition's by its
        // callers.
        for (b, o, vars) in local_opens {
            let mut work: Vec<NodeId> = vec![b];
            while let Some(cur) = work.pop() {
                if t.local_schemes.get(&cur).is_some_and(|own| own.iter().any(|v| vars.contains(v))) {
                    continue;
                }
                for &up in declarers.get(&cur).into_iter().flatten() {
                    g.open.entry(up).or_default().push(o.clone());
                    if let CallableId::Local(p) = up {
                        work.push(p);
                    }
                }
            }
        }
        // A parameter default's open dispatches are its function's: a call
        // that omits the argument runs it at the call's types.
        for (c, hs) in &g.owned {
            let extra: Vec<OpenDispatch> = hs.iter().flat_map(|(h, _)| g.open.get(h).into_iter().flatten().cloned()).collect();
            if !extra.is_empty() {
                g.open.entry(*c).or_default().extend(extra);
            }
        }
        ids.sort();
        let index: HashMap<CallableId, usize> = ids.iter().enumerate().map(|(i, c)| (*c, i)).collect();
        let edges: Vec<Vec<usize>> = ids.iter().map(|c| g.calls[c].iter().map(|(x, _)| index[x]).collect()).collect();
        for comp in strongly_connected(&edges) {
            if comp.len() > 1 || edges[comp[0]].contains(&comp[0]) {
                g.recursive.extend(comp.into_iter().map(|i| ids[i]));
            }
        }
        g.ids = ids;
        g
    }

    /// Every callable, sorted.
    pub fn callables(&self) -> &[CallableId] {
        &self.ids
    }

    /// What `c`'s own code calls, by the span of the first use.
    pub fn calls(&self, c: CallableId) -> &[(CallableId, Span)] {
        self.calls.get(&c).map_or(&[], |v| v)
    }

    /// What `c` may run, with where: its calls, then its parameter
    /// defaults (at the hidden function's span).
    pub fn callees(&self, c: CallableId) -> impl Iterator<Item = (CallableId, Span)> + '_ {
        self.calls(c).iter().chain(self.owned.get(&c).into_iter().flatten()).copied()
    }

    /// `c`'s open dispatches: its own, and those of its parameter defaults
    /// and of the local `fn`s it declares that are open for it.
    pub fn open_dispatches(&self, c: CallableId) -> &[OpenDispatch] {
        self.open.get(&c).map_or(&[], |v| v)
    }

    /// What `c`'s open dispatches may run.
    fn open_runs(&self, c: CallableId) -> impl Iterator<Item = CallableId> + '_ {
        self.open_dispatches(c).iter().flat_map(|o| o.runs.iter().copied())
    }

    /// Whether `c` is in a cycle of calls.
    pub fn is_recursive(&self, c: CallableId) -> bool {
        self.recursive.contains(&c)
    }

    /// `seeds` and every callable that may run one of them, through
    /// `extra` edges too: what a callable answers for, its parameter
    /// defaults included. A callable answers for what its
    /// callees reach and for what its own open dispatches may run, but not
    /// for the open dispatches of a callee it calls. A callable `skip`
    /// accepts is never added.
    pub fn reaching(&self, seeds: HashSet<CallableId>, extra: &HashMap<CallableId, Vec<CallableId>>, skip: impl Fn(CallableId) -> bool) -> HashSet<CallableId> {
        let mut callers: HashMap<CallableId, Vec<CallableId>> = HashMap::new();
        let mut openers: HashMap<CallableId, Vec<CallableId>> = HashMap::new();
        for &c in &self.ids {
            for x in self.callees(c).map(|(x, _)| x).chain(extra.get(&c).into_iter().flatten().copied()) {
                callers.entry(x).or_default().push(c);
            }
            for x in self.open_runs(c) {
                openers.entry(x).or_default().push(c);
            }
        }
        let mut set = seeds;
        // What runs a member through calls, then what opens onto a member.
        for edges in [&callers, &openers] {
            let mut work: Vec<CallableId> = set.iter().copied().collect();
            while let Some(x) = work.pop() {
                for &c in edges.get(&x).into_iter().flatten() {
                    if !skip(c) && set.insert(c) {
                        work.push(c);
                    }
                }
            }
        }
        set
    }

    /// `c` and the local `fn`s it runs through local `fn`s alone: the code
    /// a definition answers for as a whole.
    pub fn with_locals(&self, c: CallableId) -> Vec<CallableId> {
        let mut out = vec![c];
        let mut k = 0;
        while k < out.len() {
            for (x, _) in self.calls(out[k]) {
                if matches!(x, CallableId::Local(_)) && !out.contains(x) {
                    out.push(*x);
                }
            }
            k += 1;
        }
        out
    }
}

/// Where each local `fn` of the program is declared, by one walk of each
/// owner's code (see [`CallGraph::local_at`]).
fn locate(r: &Resolved) -> HashMap<NodeId, Vec<u32>> {
    let mut owners: Vec<DefId> = r.local_fns.values().copied().collect();
    owners.sort();
    owners.dedup();
    let mut at = HashMap::new();
    for owner in owners {
        for (i, piece) in r.owner_code(owner).into_iter().enumerate() {
            decls(Node::of(piece), true, &mut vec![i as u32], &mut |f, path| {
                at.insert(f.id, path.to_vec());
            });
        }
    }
    at
}

/// The expressions of named local functions that their definition never
/// reaches. A named local function is a local `fn`, or a lambda a `let`
/// binds, directly, to one name. Code written inside one runs when it is
/// called, so it is the definition's only if the definition's own code
/// reaches it: by calling it, by mentioning its name as a value (anyone may
/// then call it), or through another named local function that is reached.
fn unreached(r: &Resolved) -> HashSet<NodeId> {
    // Each expression in a named local function, by the innermost one.
    let mut inside: HashMap<NodeId, NodeId> = HashMap::new();
    let mut names: HashSet<NodeId> = r.local_fns.keys().copied().collect();
    for d in &r.defs {
        for piece in r.owner_code(d.id) {
            match piece {
                Code::Expr(e) => named_expr(e, None, &mut inside, &mut names),
                Code::Block(b) => named_block(b, None, &mut inside, &mut names),
            }
        }
    }
    // The named local functions each one mentions; `None` is code outside
    // them all.
    let mut mentions: HashMap<Option<NodeId>, Vec<NodeId>> = HashMap::new();
    for (id, res) in &r.res {
        if let Res::Local(LocalId(x)) = res {
            if names.contains(x) {
                mentions.entry(inside.get(id).copied()).or_default().push(*x);
            }
        }
    }
    let mut reached: HashSet<NodeId> = HashSet::new();
    let mut work: Vec<NodeId> = mentions.get(&None).cloned().unwrap_or_default();
    while let Some(b) = work.pop() {
        if reached.insert(b) {
            work.extend(mentions.get(&Some(b)).into_iter().flatten().copied());
        }
    }
    inside.into_iter().filter(|(_, b)| !reached.contains(b)).map(|(e, _)| e).collect()
}

/// [`unreached`]'s walk: the expressions of `e`, in `owner` (the innermost
/// named local function, if any) or in one declared inside.
fn named_expr(e: &Expr, owner: Option<NodeId>, inside: &mut HashMap<NodeId, NodeId>, names: &mut HashSet<NodeId>) {
    if let Some(o) = owner {
        inside.insert(e.id, o);
    }
    for_each_child(e, &mut |c| match c {
        Child::Expr(x) => named_expr(x, owner, inside, names),
        Child::Block(b) => named_block(b, owner, inside, names),
    });
}

fn named_block(b: &Block, owner: Option<NodeId>, inside: &mut HashMap<NodeId, NodeId>, names: &mut HashSet<NodeId>) {
    for s in &b.stmts {
        match s {
            Stmt::Fn(f) => {
                for c in &f.contracts {
                    named_expr(&c.expr, Some(f.id), inside, names);
                }
                named_block(&f.body, Some(f.id), inside, names);
            }
            Stmt::Let { pat: Pat { id, kind: PatKind::Var(_), .. }, value: lam @ Expr { kind: ExprKind::Lambda(_, body), .. }, .. } => {
                if let Some(o) = owner {
                    inside.insert(lam.id, o);
                }
                names.insert(*id);
                named_block(body, Some(*id), inside, names);
            }
            _ => s.exprs().for_each(|e| named_expr(e, owner, inside, names)),
        }
    }
    if let Some(t) = &b.tail {
        named_expr(t, owner, inside, names);
    }
}

/// A definition with code of its own.
fn is_code_def(r: &Resolved, d: DefId) -> bool {
    match r.def(d).kind {
        DefKind::Fn | DefKind::ImplMethod | DefKind::Let | DefKind::Test | DefKind::Prop => true,
        DefKind::Type => has_invariant(r, Some(d)),
        _ => false,
    }
}

/// The invariants of the type `d` defines, in order.
pub(crate) fn type_invariants(r: &Resolved, d: DefId) -> &[crate::ast::Invariant] {
    match &r.item(d).kind {
        ItemKind::Struct(st) => &st.invariants,
        ItemKind::Type(ty) => &ty.invariants,
        _ => &[],
    }
}

/// Whether the type that `d` defines has an invariant, `spec` or not (a
/// built-in type, which nothing defines, has none).
pub(crate) fn has_invariant(r: &Resolved, d: Option<DefId>) -> bool {
    d.is_some_and(|d| !type_invariants(r, d).is_empty())
}

/// What `c`'s own code calls, and its open dispatches, each with the
/// unification variables of the type its given was proved for.
fn calls_of(r: &Resolved, t: &Typed, c: CallableId, params: &HashSet<u32>) -> (Vec<(CallableId, Span)>, Vec<(OpenDispatch, Vec<u32>)>) {
    let mut out: Vec<(CallableId, Span)> = Vec::new();
    let mut opens: Vec<(OpenDispatch, Vec<u32>)> = Vec::new();
    let inherited = matches!(c, CallableId::Inherited(..));
    let def = |d: DefId| is_code_def(r, d).then_some(CallableId::Def(d));
    for piece in r.callable_code(c) {
        let mut decls = Vec::new();
        piece.local_decls(&mut decls);
        out.extend(decls.into_iter().map(|f| (CallableId::Local(f.id), f.name_span)));
        named_in(r, t, piece, &mut out);
        piece.visit_own(&mut |e| match t.insts.get(&e.id) {
            Some(Inst { target: Target::Value(ValueRef::Method(tr, i)), .. }) if !inherited => {
                let has_default = r.trait_(*tr).methods.get(*i as usize).is_some_and(|m| m.default_body.is_some());
                if has_default && r.dispatch(e.id).is_none_or(|u| u.direct.is_none() && u.defaults.is_empty()) {
                    out.push((CallableId::Default(*tr, *i), e.span));
                }
            }
            _ => {}
        });
        piece.visit_own_dispatches(r, &mut |span, u| {
            out.extend(u.all.iter().filter_map(|d| Some((def(*d)?, span))));
            out.extend(u.defaults.iter().map(|&(imp, _, i)| (CallableId::Inherited(imp, i), span)));
            out.extend(u.lists.iter().filter_map(|t| Some((def(r.ty(*t).def?)?, span))));
            for p in &u.poly {
                let mut runs = Vec::new();
                let methods = r.trait_(p.tr).methods.iter().enumerate().filter(|(_, m)| p.only.as_ref().is_none_or(|n| *n == m.name));
                for (i, m) in methods {
                    for im in r.impls.iter().filter(|im| im.trait_id == Some(p.tr)) {
                        match im.methods.iter().find(|(n, _)| *n == m.name) {
                            Some((_, d)) => runs.push(CallableId::Def(*d)),
                            None if m.default_body.is_some() => runs.push(CallableId::Inherited(im.id, i as u32)),
                            None => {}
                        }
                    }
                }
                let (mut vars, mut at_param) = (Vec::new(), false);
                t.subst.zonk(&p.ty).walk(&mut |x| match x {
                    Ty::Var(v) => {
                        vars.push(*v);
                        at_param |= params.contains(v);
                    }
                    Ty::Rigid(_) => at_param = true,
                    _ => {}
                });
                opens.push((OpenDispatch { span, tr: p.tr, at_param, runs }, vars));
            }
        });
    }
    (first_uses(out), opens)
}

/// The callables `c`'s own code names: the functions, constructors (their
/// type's invariants) and local `fn`s it refers to, the invariants of the
/// types whose fields it assigns, the dot-call callees inference chose and
/// the parameter defaults its calls omit, each at its first use. Not the
/// impls its trait dispatches run.
pub fn named_calls(r: &Resolved, t: &Typed, c: CallableId) -> Vec<(CallableId, Span)> {
    let mut out = Vec::new();
    for piece in r.callable_code(c) {
        named_in(r, t, piece, &mut out);
    }
    first_uses(out)
}

fn named_in(r: &Resolved, t: &Typed, piece: Code<'_>, out: &mut Vec<(CallableId, Span)>) {
    let def = |d: DefId| is_code_def(r, d).then_some(CallableId::Def(d));
    let ctor = |k: crate::resolve::CtorId| r.ty(r.ctor(k).type_id).def.and_then(def);
    piece.visit_own(&mut |e| {
        let mut add = |x: Option<CallableId>| out.extend(x.map(|x| (x, e.span)));
        match r.res.get(&e.id) {
            Some(Res::Value(ValueRef::Def(d))) => add(def(*d)),
            Some(Res::Value(ValueRef::Ctor(k))) => add(ctor(*k)),
            Some(Res::Local(LocalId(b))) if r.local_fns.contains_key(b) => add(Some(CallableId::Local(*b))),
            _ => {}
        }
        if let Some(k) = r.struct_ctor.get(&e.id) {
            add(ctor(*k));
        }
        if let Some(Inst { target: Target::Value(ValueRef::Def(d)), .. }) = t.insts.get(&e.id) {
            add(def(*d));
        }
        if let Some(DotCall::Fn(ValueRef::Def(d))) = t.dot_calls.get(&e.id) {
            add(def(*d));
        }
        out.extend(t.defaults_of(e.id).filter_map(|da| Some((def(da.helper)?, da.span))));
    });
    piece.visit_own_targets(&mut |p| {
        let rebuilt = t.rebuilt.get(&p.id).into_iter().flatten();
        out.extend(rebuilt.filter_map(|tid| Some((r.ty(*tid).def.and_then(def)?, p.span))));
    });
}

/// Each callee once, at its first use, in source order.
fn first_uses(mut v: Vec<(CallableId, Span)>) -> Vec<(CallableId, Span)> {
    v.sort_by_key(|(x, sp)| (sp.start, sp.end, *x));
    let mut seen = HashSet::new();
    v.retain(|(x, _)| seen.insert(*x));
    v
}

impl Resolved {
    /// The hidden functions computing the defaults of `c`'s parameters: a
    /// function's own, a trait method's, and an impl method's of the trait
    /// method it implements.
    pub fn owned_defaults(&self, c: CallableId) -> Vec<DefId> {
        let helpers = |v: ValueRef| self.param_sigs.get(&v).into_iter().flatten().filter_map(|(_, h)| *h);
        let mut out: Vec<DefId> = match c {
            CallableId::Def(d) => {
                let mut hs: Vec<DefId> = helpers(ValueRef::Def(d)).collect();
                let di = self.def(d);
                if let (DefKind::ImplMethod, Some(imp), Some(f)) = (di.kind, di.impl_id, self.fn_decl(d)) {
                    if let Some(tr) = self.impls[imp.index()].trait_id {
                        if let Some(i) = self.trait_(tr).methods.iter().position(|m| m.name == f.name) {
                            hs.extend(helpers(ValueRef::Method(tr, i as u32)));
                        }
                    }
                }
                hs
            }
            CallableId::Default(tr, i) => helpers(ValueRef::Method(tr, i)).collect(),
            CallableId::Inherited(imp, i) => self.impls[imp.index()].trait_id.map(|tr| helpers(ValueRef::Method(tr, i)).collect()).unwrap_or_default(),
            CallableId::Local(_) => Vec::new(),
        };
        out.sort();
        out.dedup();
        out
    }

    /// The code `c` runs itself (the local `fn`s it declares are callables
    /// of their own): a function's contracts and body, a `let`'s value, a
    /// test's or property's body, a type's invariants, a default method's
    /// body.
    pub fn callable_code(&self, c: CallableId) -> Vec<Code<'_>> {
        match c {
            CallableId::Def(d) => {
                if let Some(f) = self.fn_decl(d) {
                    return fn_code(f);
                }
                match (&self.item(d).kind, self.def(d).kind) {
                    (ItemKind::Let(l), DefKind::Let) => vec![Code::Expr(&l.value)],
                    (ItemKind::Test(t), DefKind::Test) => vec![Code::Block(&t.body)],
                    (ItemKind::Prop(p), DefKind::Prop) => vec![Code::Block(&p.body)],
                    (_, DefKind::Type) => type_invariants(self, d).iter().map(|i| Code::Expr(&i.expr)).collect(),
                    _ => Vec::new(),
                }
            }
            CallableId::Default(..) | CallableId::Inherited(..) => self.default_body(c).map(Code::Block).into_iter().collect(),
            CallableId::Local(b) => self.local_fn(b).map(fn_code).unwrap_or_default(),
        }
    }

    /// The default method body `c` runs.
    pub fn default_body(&self, c: CallableId) -> Option<&Block> {
        let (tr, i) = self.callable_trait_method(c)?;
        self.trait_(tr).methods.get(i as usize)?.default_body.as_ref()
    }

    /// The trait method a `Default` or `Inherited` callable is.
    pub fn callable_trait_method(&self, c: CallableId) -> Option<(TraitId, u32)> {
        match c {
            CallableId::Default(tr, i) => Some((tr, i)),
            CallableId::Inherited(imp, i) => Some((self.impls[imp.index()].trait_id?, i)),
            _ => None,
        }
    }

    /// The local `fn` declared with binder `b`.
    pub fn local_fn(&self, b: NodeId) -> Option<&FnDecl> {
        let (first, rest) = self.callables.local_at.get(&b)?.split_first()?;
        let mut n = Node::of(*self.owner_code(*self.local_fns.get(&b)?).get(*first as usize)?);
        for &i in rest {
            n = n.child(i as usize)?;
        }
        match n {
            Node::Fn(f) if f.id == b => Some(f),
            _ => None,
        }
    }

    /// The code of item `owner`, every local `fn` in it included.
    fn owner_code(&self, owner: DefId) -> Vec<Code<'_>> {
        match &self.item(owner).kind {
            ItemKind::Trait(tr) => tr.methods.iter().filter_map(|m| m.default_body.as_ref().map(Code::Block)).chain(law_code(&tr.laws)).collect(),
            ItemKind::Effect(ef) => ef.ops.iter().filter_map(|o| o.default_body.as_ref().map(Code::Block)).chain(law_code(&ef.laws)).collect(),
            _ => self.callable_code(CallableId::Def(owner)),
        }
    }

    pub fn callable_is_std(&self, c: CallableId) -> bool {
        self.modules[self.callable_module(c)].is_std()
    }

    pub fn callable_module(&self, c: CallableId) -> usize {
        match c {
            CallableId::Def(d) => self.def(d).module,
            CallableId::Default(tr, _) => self.trait_(tr).module,
            CallableId::Inherited(imp, _) => self.impls[imp.index()].trait_id.map_or(self.impls[imp.index()].module, |tr| self.trait_(tr).module),
            CallableId::Local(b) => self.local_fns.get(&b).map_or(self.std_module, |d| self.def(*d).module),
        }
    }

    pub fn callable_source(&self, c: CallableId) -> SourceId {
        self.modules[self.callable_module(c)].source
    }

    /// The attributes written on `c` (`@exact`, `@kernel`, ...).
    fn callable_attrs(&self, c: CallableId) -> &[Attr] {
        match c {
            CallableId::Def(d) => self.fn_decl(d).map_or(&[], |f| &f.attrs),
            CallableId::Default(..) | CallableId::Inherited(..) => {
                self.callable_trait_method(c).and_then(|(tr, i)| self.trait_(tr).methods.get(i as usize)).map_or(&[], |m| &m.attrs)
            }
            CallableId::Local(b) => self.local_fn(b).map_or(&[], |f| &f.attrs),
        }
    }

    /// User callable `c`'s promise of `kind` (`@exact`, `@kernel`): written
    /// on it, or for an impl method, on the trait method it implements,
    /// which binds every impl of it. `None` for `std` code.
    pub fn promise(&self, c: CallableId, kind: AttrKind) -> Option<Promise> {
        if self.callable_is_std(c) {
            return None;
        }
        if let Some(a) = self.callable_attrs(c).iter().find(|a| a.kind == kind) {
            return Some(Promise { span: a.span, by_trait: None });
        }
        let CallableId::Def(d) = c else { return None };
        let (f, tr) = (self.fn_decl(d)?, self.impls[self.def(d).impl_id?.index()].trait_id?);
        let m = self.trait_(tr).methods.iter().find(|m| m.name == f.name)?;
        m.attrs.iter().any(|a| a.kind == kind).then_some(Promise { span: f.name_span, by_trait: Some(tr) })
    }

    /// Every callable with code of its own that promises `kind`, with its
    /// promise. An impl that inherits a default runs the default's code,
    /// which answers for it.
    pub fn promised(&self, kind: AttrKind) -> impl Iterator<Item = (CallableId, Promise)> + '_ {
        self.callables.callables().iter().filter(|c| !matches!(c, CallableId::Inherited(..))).filter_map(move |&c| Some((c, self.promise(c, kind)?)))
    }

    /// `name` for a definition or local `fn`, `Trait.method` for a trait
    /// method.
    pub fn callable_name(&self, c: CallableId) -> String {
        match c {
            CallableId::Def(d) => self.def(d).name.clone(),
            CallableId::Default(..) | CallableId::Inherited(..) => match self.callable_trait_method(c) {
                Some((tr, i)) => {
                    let t = self.trait_(tr);
                    format!("{}.{}", t.name, t.methods.get(i as usize).map_or("?", |m| m.name.as_str()))
                }
                None => "?".into(),
            },
            CallableId::Local(b) => self.local_fn(b).map_or_else(|| "?".into(), |f| f.name.clone()),
        }
    }

    /// [`Resolved::callable_name`], a local `fn` qualified by the item that
    /// declares it (`main::helper`).
    pub fn callable_qualified_name(&self, c: CallableId) -> String {
        let CallableId::Local(b) = c else { return self.callable_name(c) };
        let owner = self.local_fns.get(&b).map(|d| match &self.item(*d).kind {
            ItemKind::Fn(f) => f.name.clone(),
            ItemKind::Impl(i) => i.trait_name.name.clone(),
            ItemKind::Let(l) => l.name.clone(),
            ItemKind::Test(t) => t.name.clone(),
            ItemKind::Prop(p) => p.name.clone(),
            ItemKind::Trait(t) => t.name.clone(),
            ItemKind::Effect(e) => e.name.clone(),
            ItemKind::Struct(s) => s.name.clone(),
            ItemKind::Type(t) => t.name.clone(),
            _ => self.def(*d).name.clone(),
        });
        format!("{}::{}", owner.unwrap_or_default(), self.callable_name(c))
    }

    /// `c`'s effect row as type checking left it: a function's, a trait
    /// method's declared one, a local `fn`'s.
    pub fn callable_row(&self, t: &Typed, c: CallableId) -> Option<Ty> {
        let fn_row = |ty: &Ty| match ty {
            Ty::Fn(_, _, row) => Some((**row).clone()),
            _ => None,
        };
        match c {
            CallableId::Def(d) => t.fn_rows.get(&d).cloned(),
            CallableId::Default(..) | CallableId::Inherited(..) => self.callable_trait_method(c).and_then(|m| t.method_schemes.get(&m)).and_then(|sc| fn_row(&sc.ty)),
            CallableId::Local(b) => t.binder_types.get(&b).and_then(|ty| fn_row(&t.subst.zonk(ty))),
        }
    }
}

fn law_code(laws: &[crate::ast::LawDecl]) -> impl Iterator<Item = Code<'_>> {
    laws.iter().flat_map(|l| l.requires.iter().map(Code::Expr).chain([Code::Block(&l.body)]).chain(l.rhs.iter().map(Code::Block)))
}

fn fn_code(f: &FnDecl) -> Vec<Code<'_>> {
    f.contracts.iter().map(|c| Code::Expr(&c.expr)).chain([Code::Block(&f.body)]).collect()
}
