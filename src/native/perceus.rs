//! Ownership lowering. Each node carries its path-specific drop and operand
//! actions; nested expressions have an explicit live-across set.
//!
//! Liveness is computed once, bottom-up ([`analyze`]), and every pass walks
//! a `let` chain in a loop: a straight-line function of `n` lets costs
//! O(n log n) time and no native stack per `let`. Only nesting (switch arms
//! and nested expressions) recurses.
use crate::core_ir::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub(super) type Live = BTreeSet<LocalId>;
#[derive(Clone, Debug)]
pub(super) enum Use {
    Move(LocalId),
    Dup(LocalId),
    Constant(Atom),
}
#[derive(Debug)]
pub(super) struct Expr {
    pub drops: Live,
    pub drop_reuse: Option<DropReuse>,
    pub node: Node,
}
impl Expr {
    /// Detach the rest of a `let` chain, leaving a leaf behind.
    fn take_body(&mut self) -> Option<Box<Expr>> {
        if !matches!(self.node, Node::Let { .. }) {
            return None;
        }
        match std::mem::replace(&mut self.node, Node::Return(Use::Constant(Atom::Unit))) {
            Node::Let { body, .. } => Some(body),
            _ => None,
        }
    }
}
/// A `let` chain is unlinked in a loop, so releasing the tree of a long
/// straight-line function does not recurse once per `let`.
impl Drop for Expr {
    fn drop(&mut self) {
        let mut next = self.take_body();
        while let Some(mut e) = next {
            next = e.take_body();
        }
    }
}
#[derive(Debug)]
pub(super) enum Node {
    Return(Use),
    Let {
        var: LocalId,
        /// The bound right-hand side. For a nested expression only the
        /// variant is kept (see [`shallow`]): the lowered tree is `nested`.
        rhs: IrRhs,
        operands: Vec<Use>,
        nested: Option<(Box<Expr>, Live)>,
        reuse: Option<AllocReuse>,
        body: Box<Expr>,
    },
    /// Self tail call: operands for `captures ++ params`, with the original
    /// call arguments kept for independent verification.
    Loop(Vec<Use>, Vec<Atom>),
    /// Tail resume: operands for `[k, value(, state)]` and the originals.
    Resume(Vec<Use>, Vec<Atom>),
    Switch {
        scrut: Atom,
        arms: Vec<Arm>,
        default: Option<Box<Expr>>,
    },
    Trap(IrExpr),
}
#[derive(Debug)]
pub(super) struct Arm {
    pub pat: SwitchPat,
    pub bindings: Vec<Option<LocalId>>,
    pub split: Split,
    pub body: Expr,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct DropReuse(pub LocalId, pub LocalId, pub usize);
#[derive(Debug, Clone, Copy)]
pub(super) struct AllocReuse(pub LocalId);
#[derive(Debug, Clone, Copy)]
pub(super) enum Split {
    Borrow,
    DecRef,
    DropReuse(LocalId),
}
impl Split {
    pub(super) fn consume(self) -> bool {
        !matches!(self, Self::Borrow)
    }
    pub(super) fn token(self) -> Option<LocalId> {
        if let Self::DropReuse(t) = self {
            Some(t)
        } else {
            None
        }
    }
}
// Shared exceptional epilogue: a null slot owns nothing. Each non-null
// reuse token owns an empty block, never a live constructor.
#[derive(Debug, Clone, Copy)]
pub(super) enum Cleanup {
    Drop(LocalId),
    FreeToken(LocalId),
}
#[derive(Debug)]
pub(super) struct Ownership {
    pub body: Expr,
    pub cleanup: Vec<Cleanup>,
}
pub(super) fn token_slots(mut e: &Expr, out: &mut Live) {
    loop {
        if let Some(DropReuse(_, t, _)) = e.drop_reuse {
            out.insert(t);
        }
        match &e.node {
            Node::Let { nested, body, .. } => {
                if let Some((n, _)) = nested {
                    token_slots(n, out);
                }
                e = body;
            }
            Node::Switch { arms, default, .. } => {
                for a in arms {
                    if let Some(t) = a.split.token() {
                        out.insert(t);
                    }
                    token_slots(&a.body, out);
                }
                if let Some(d) = default {
                    token_slots(d, out);
                }
                return;
            }
            _ => return,
        }
    }
}

pub(super) fn operands(rhs: &IrRhs) -> Vec<Atom> {
    match rhs {
        IrRhs::Atom(a) => vec![a.clone()],
        IrRhs::Construct { args, .. }
        | IrRhs::Tuple(args)
        | IrRhs::ArrayLit(args)
        | IrRhs::MakeClosure { captures: args, .. }
        | IrRhs::CallDirect { args, .. }
        | IrRhs::Builtin { args, .. }
        | IrRhs::Perform { args, .. } => args.clone(),
        IrRhs::Record(fs) => fs.iter().map(|(_, a)| a.clone()).collect(),
        IrRhs::RecordUpdate { base, fields } => std::iter::once(base.clone())
            .chain(fields.iter().map(|(_, a)| a.clone()))
            .collect(),
        IrRhs::FieldGet { base, .. } => vec![base.clone()],
        IrRhs::CallIndirect { callee, args } | IrRhs::Resume { k: callee, args } => {
            std::iter::once(callee.clone())
                .chain(args.iter().cloned())
                .collect()
        }
        IrRhs::ContractCheck { cond, .. } => vec![cond.clone()],
        IrRhs::Assign { value, .. } | IrRhs::Break { value, .. } => vec![value.clone()],
        IrRhs::Mask { body, .. } | IrRhs::Dup { body, .. } => operands(body),
        IrRhs::Loop { .. } | IrRhs::Continue { .. } => vec![],
        IrRhs::Handle(h) => h
            .state
            .iter()
            .map(|(_, a)| a.clone())
            .chain(h.body.captures.iter().cloned())
            .chain(h.ret.iter().flat_map(|r| r.captures.iter().cloned()))
            .chain(
                h.clauses
                    .iter()
                    .flat_map(|c| c.handler.captures.iter().cloned()),
            )
            .collect(),
        IrRhs::Expr(_) => vec![],
    }
}

/// Types of the locals of `f`, indexed by `LocalId`: the table
/// [`Function::local_types`] builds, without recursion, so that neither a
/// long `let` chain nor deep nesting uses native stack. Locals are bound
/// exactly once (an IR invariant), so the visiting order is immaterial.
pub(super) fn local_types(f: &Function) -> Vec<Option<IrType>> {
    let mut out = vec![None; f.num_locals as usize];
    let mut bind = |l: LocalId, t: &IrType| {
        if let Some(slot) = out.get_mut(l.index()) {
            *slot = Some(t.clone());
        }
    };
    for (l, t) in f.captures.iter().chain(&f.params) {
        bind(*l, t);
    }
    let mut pending = vec![&f.body];
    while let Some(mut e) = pending.pop() {
        loop {
            match e {
                IrExpr::Let { var, ty, rhs, body } => {
                    bind(*var, ty);
                    if let IrRhs::Expr(inner) = rhs {
                        pending.push(inner);
                    }
                    e = body;
                }
                IrExpr::Switch { arms, default, .. } => {
                    for a in arms {
                        for (l, t) in &a.bindings {
                            bind(*l, t);
                        }
                        pending.push(&a.body);
                    }
                    pending.extend(default.as_deref());
                    break;
                }
                _ => break,
            }
        }
    }
    out
}

/// One `let` chain and the expression that ends it, with its liveness.
struct Spine<'e> {
    lets: Vec<Step<'e>>,
    last: Last<'e>,
    /// Locals live on entry to the whole chain.
    live: Live,
}
struct Step<'e> {
    var: LocalId,
    rhs: &'e IrRhs,
    /// The analysed body of an `IrRhs::Expr`.
    nested: Option<Spine<'e>>,
    /// Locals this `let` reads that nothing after it does: exactly the
    /// locals live before the `let` and not after it.
    last_uses: Vec<LocalId>,
    /// Does the rest of the chain read `var`?
    var_live: bool,
}
enum Last<'e> {
    Atom(&'e Atom),
    Switch {
        scrut: &'e Atom,
        arms: Vec<(&'e SwitchArm, Spine<'e>)>,
        default: Option<Box<Spine<'e>>>,
    },
    Trap(&'e IrExpr),
}

/// Bottom-up liveness, computed once per expression. With `L(e)` the set
/// of locals live on entry to `e`, a chain `let v = r; e'` satisfies
/// `L = (L(e') \ {v}) ⊎ last_uses`, so the lowering can roll one set
/// forward along the chain instead of recomputing it at every `let`.
fn analyze(e: &IrExpr) -> Spine<'_> {
    let mut chain = Vec::new();
    let mut cur = e;
    while let IrExpr::Let { var, rhs, body, .. } = cur {
        chain.push((*var, rhs));
        cur = body;
    }
    let mut live = Live::new();
    let last = match cur {
        IrExpr::Atom(a) => {
            if let Atom::Local(l) = a {
                live.insert(*l);
            }
            Last::Atom(a)
        }
        IrExpr::Switch {
            scrut,
            arms,
            default,
            ..
        } => {
            if let Atom::Local(l) = scrut {
                live.insert(*l);
            }
            let arms = arms
                .iter()
                .map(|a| {
                    let s = analyze(&a.body);
                    live.extend(
                        s.live
                            .iter()
                            .filter(|l| a.bindings.iter().all(|(b, _)| b != *l)),
                    );
                    (a, s)
                })
                .collect();
            let default = default.as_ref().map(|d| {
                let s = analyze(d);
                live.extend(&s.live);
                Box::new(s)
            });
            Last::Switch {
                scrut,
                arms,
                default,
            }
        }
        other => Last::Trap(other),
    };
    let mut lets = Vec::with_capacity(chain.len());
    for (var, rhs) in chain.into_iter().rev() {
        let var_live = live.remove(&var);
        let mut last_uses = Vec::new();
        let nested = if let IrRhs::Expr(sub) = rhs {
            let s = analyze(sub);
            last_uses.extend(s.live.iter().filter(|l| live.insert(**l)));
            Some(s)
        } else {
            for a in operands(rhs) {
                if let Atom::Local(l) = a {
                    if live.insert(l) {
                        last_uses.push(l);
                    }
                }
            }
            None
        };
        lets.push(Step {
            var,
            rhs,
            nested,
            last_uses,
            var_live,
        });
    }
    lets.reverse();
    Spine { lets, last, live }
}

fn uses(atoms: Vec<Atom>, after: impl Fn(LocalId) -> bool, owned: &mut Live) -> Vec<Use> {
    let mut remaining = BTreeMap::new();
    for a in &atoms {
        if let Atom::Local(l) = a {
            *remaining.entry(*l).or_insert(0usize) += 1;
        }
    }
    atoms
        .into_iter()
        .map(|a| match a {
            Atom::Local(l) => {
                let n = remaining.get_mut(&l).unwrap();
                *n -= 1;
                if *n == 0 && !after(l) {
                    owned.remove(&l);
                    Use::Move(l)
                } else {
                    Use::Dup(l)
                }
            }
            a => Use::Constant(a),
        })
        .collect()
}

/// `Node::Let::rhs` for a `let`: a nested expression keeps only its
/// variant (its lowered tree is `Node::Let::nested`, and nothing reads the
/// original), so the subtree is neither cloned nor later released
/// recursively.
fn shallow(rhs: &IrRhs) -> IrRhs {
    match rhs {
        IrRhs::Expr(_) => IrRhs::Expr(Box::new(IrExpr::Atom(Atom::Unit))),
        r => r.clone(),
    }
}

/// The non-empty constructor allocations of one chain, by type, so a dying
/// constructor finds its reuse partner without rescanning the chain.
struct Ctors {
    /// For each data type, `(position, variable, arity)` in chain order.
    by_type: HashMap<TypeIdx, Vec<(usize, LocalId, usize)>>,
    /// Positions of nested-expression lets: pairing never looks past one.
    stops: Vec<usize>,
}
impl Ctors {
    fn new(lets: &[Step]) -> Self {
        let mut c = Ctors {
            by_type: HashMap::new(),
            stops: Vec::new(),
        };
        for (i, s) in lets.iter().enumerate() {
            match s.rhs {
                IrRhs::Construct { ty, args, .. } if !args.is_empty() => {
                    c.by_type.entry(*ty).or_default().push((i, s.var, args.len()))
                }
                IrRhs::Expr(_) => c.stops.push(i),
                _ => {}
            }
        }
        c
    }
    /// A constructor may become dead only after a nested decision-tree
    /// test (e.g. balance's rotations). Pair that drop with the first
    /// same-type constructor in the straight-line remainder (from position
    /// `from`, stopping at a nested expression): the first allocation that
    /// some dropped local matches, and the first such local in drop order.
    /// Runtime checks the size class before retaining the empty block.
    fn pair(&self, from: usize, end: usize, drops: &Live, types: &[Option<IrType>]) -> Option<DropReuse> {
        let limit = self.stops[self.stops.partition_point(|s| *s < from)..]
            .first()
            .map_or(end, |s| *s);
        let mut best: Option<(usize, DropReuse)> = None;
        for l in drops {
            let Some(Some(IrType::Adt(t, _))) = types.get(l.index()) else {
                continue;
            };
            let Some(sites) = self.by_type.get(t) else {
                continue;
            };
            let Some(&(at, var, arity)) = sites.get(sites.partition_point(|s| s.0 < from)) else {
                continue;
            };
            if at < limit && best.as_ref().is_none_or(|b| at < b.0) {
                best = Some((at, DropReuse(*l, var, arity)));
            }
        }
        best.map(|b| b.1)
    }
}

/// Only pair along a straight-line path guaranteed to reach the allocation
/// on normal completion. Abort edges free pending tokens centrally.
fn candidate(lets: &[Step], len: usize) -> Option<LocalId> {
    for s in lets {
        match s.rhs {
            IrRhs::Construct { args, .. } if args.len() == len => return Some(s.var),
            IrRhs::Expr(_) => return None,
            _ => {}
        }
    }
    None
}

/// A lowered `let` waiting for the rest of its chain.
struct Frame {
    drops: Live,
    drop_reuse: Option<DropReuse>,
    var: LocalId,
    rhs: IrRhs,
    operands: Vec<Use>,
    nested: Option<(Box<Expr>, Live)>,
    reuse: Option<AllocReuse>,
}

struct Lower<'a> {
    f: FnId,
    opt: bool,
    types: &'a [Option<IrType>],
}
impl Lower<'_> {
    /// Lower one chain. `owned` is what the context owns on entry, `keep`
    /// what must still be owned when the chain's value is produced.
    fn spine(
        &self,
        s: Spine<'_>,
        mut owned: Live,
        keep: &Live,
        mut token: Option<LocalId>,
        tail: bool,
    ) -> Expr {
        let Spine {
            mut lets,
            last,
            mut live,
        } = s;
        let n = lets.len();
        let mut ctors = None;
        let mut frames: Vec<Frame> = Vec::with_capacity(n);
        // Owned locals that are neither live nor kept are dropped on entry
        // to each expression. Whatever is owned at a `let` is live there
        // or kept (or is the previous variable), so after the first
        // expression only the previous `let`'s last uses and its variable
        // can have died: the set is maintained, not recomputed.
        let mut drops: Live = owned
            .iter()
            .filter(|l| !live.contains(*l) && !keep.contains(*l))
            .copied()
            .collect();
        for i in 0..n {
            let drop_reuse = if self.opt && token.is_none() && !drops.is_empty() {
                ctors
                    .get_or_insert_with(|| Ctors::new(&lets))
                    .pair(i, n, &drops, self.types)
            } else {
                None
            };
            for l in &drops {
                owned.remove(l);
            }
            if let Some(DropReuse(l, t, _)) = drop_reuse {
                drops.remove(&l);
                token = Some(t);
            }
            let step = &mut lets[i];
            let (var, rhs) = (step.var, step.rhs);
            // Roll liveness forward to the body of this `let`.
            for l in &step.last_uses {
                live.remove(l);
            }
            if step.var_live {
                live.insert(var);
            }
            let returns_var = i + 1 == n && matches!(last, Last::Atom(Atom::Local(l)) if *l == var);
            if tail && token.is_none() && returns_var {
                let node = match rhs {
                    IrRhs::CallDirect { func, .. } if *func == self.f => Some(Node::Loop(
                        uses(operands(rhs), |_| false, &mut owned),
                        operands(rhs),
                    )),
                    IrRhs::Resume { .. } => Some(Node::Resume(
                        uses(operands(rhs), |_| false, &mut owned),
                        operands(rhs),
                    )),
                    _ => None,
                };
                if let Some(node) = node {
                    return finish(
                        frames,
                        Expr {
                            drops,
                            drop_reuse,
                            node,
                        },
                    );
                }
            }
            let after = |l: LocalId| (l != var && live.contains(&l)) || keep.contains(&l);
            let (operands, nested) = match step.nested.take() {
                Some(sub) => {
                    let across: Live = owned.iter().filter(|l| after(**l)).copied().collect();
                    let n = self.spine(sub, std::mem::take(&mut owned), &across, None, false);
                    owned = across.clone();
                    (vec![], Some((Box::new(n), across)))
                }
                None => (uses(operands(rhs), after, &mut owned), None),
            };
            owned.insert(var);
            let next_drops = step
                .last_uses
                .iter()
                .chain([&var])
                .filter(|l| owned.contains(*l) && !live.contains(*l) && !keep.contains(*l))
                .copied()
                .collect();
            frames.push(Frame {
                drops: std::mem::replace(&mut drops, next_drops),
                drop_reuse,
                var,
                rhs: shallow(rhs),
                operands,
                nested,
                reuse: token.filter(|t| *t == var).map(AllocReuse),
            });
            token = token.filter(|t| *t != var);
        }
        for l in &drops {
            owned.remove(l);
        }
        let node = match last {
            Last::Atom(a) => {
                Node::Return(uses(vec![a.clone()], |l| keep.contains(&l), &mut owned).remove(0))
            }
            Last::Switch {
                scrut,
                arms,
                default,
            } => {
                let arms = arms
                    .into_iter()
                    .map(|(a, body)| {
                        let needed = &body.live;
                        let consume = matches!(scrut, Atom::Local(l) if !needed.contains(l) && !keep.contains(l));
                        let mut own = owned.clone();
                        if consume {
                            if let Atom::Local(l) = scrut {
                                own.remove(l);
                            }
                        }
                        let bindings = a
                            .bindings
                            .iter()
                            .map(|(l, _)| {
                                if needed.contains(l) {
                                    own.insert(*l);
                                    Some(*l)
                                } else {
                                    None
                                }
                            })
                            .collect();
                        let new_token = if self.opt && consume && !a.bindings.is_empty() && token.is_none() {
                            candidate(&body.lets, a.bindings.len())
                        } else {
                            None
                        };
                        Arm {
                            pat: a.pat.clone(),
                            bindings,
                            split: if let Some(t) = new_token {
                                Split::DropReuse(t)
                            } else if consume {
                                Split::DecRef
                            } else {
                                Split::Borrow
                            },
                            body: self.spine(body, own, keep, new_token.or(token), tail),
                        }
                    })
                    .collect();
                Node::Switch {
                    scrut: scrut.clone(),
                    arms,
                    default: default.map(|d| Box::new(self.spine(*d, owned, keep, token, tail))),
                }
            }
            Last::Trap(e) => Node::Trap(e.clone()),
        };
        finish(
            frames,
            Expr {
                drops,
                drop_reuse: None,
                node,
            },
        )
    }
}

/// Wrap the end of a chain in its lets, innermost first.
fn finish(mut frames: Vec<Frame>, mut e: Expr) -> Expr {
    while let Some(f) = frames.pop() {
        e = Expr {
            drops: f.drops,
            drop_reuse: f.drop_reuse,
            node: Node::Let {
                var: f.var,
                rhs: f.rhs,
                operands: f.operands,
                nested: f.nested,
                reuse: f.reuse,
                body: Box::new(e),
            },
        };
    }
    e
}

pub(super) fn function(f: &Function, reuse: bool) -> Ownership {
    let types = local_types(f);
    let body = Lower {
        f: f.id,
        opt: reuse,
        types: &types,
    }
    .spine(
        analyze(&f.body),
        f.captures
            .iter()
            .chain(&f.params)
            .map(|(l, _)| *l)
            .collect(),
        &Live::new(),
        None,
        true,
    );
    let mut tokens = Live::new();
    token_slots(&body, &mut tokens);
    let cleanup = (0..f.num_locals)
        .map(|l| Cleanup::Drop(LocalId(l)))
        .chain(tokens.into_iter().map(Cleanup::FreeToken))
        .collect();
    Ownership { body, cleanup }
}
#[cfg(test)]
pub(super) fn dump(f: &Function, reuse: bool) -> String {
    format!("{:#?}", function(f, reuse))
}
