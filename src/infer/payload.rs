//! What a value of a type can contain: the one walk behind `Send`, `Data`,
//! the structural traits and hand-written core-impl dispatch.
//!
//! The walk visits a type and, through the constructor fields of every data
//! type it reaches, every type a value of it can hold. Its rules:
//!
//! - **Phantom arguments.** A data type's arguments are reached only through
//!   its fields, unless its declaration does not show what it holds
//!   ([`hides_contents`]). A tensor's shape and a `DynFin` are never
//!   reached.
//! - **Each instantiation once.** A data type is expanded once per
//!   arguments (and walk context).
//! - **Declaration mode.** A nested data type (a recursive group in which
//!   some recursive occurrence wraps a parameter, as in `Nest[a] = Leaf(a) |
//!   Node(Nest[Array[a]])`) never repeats an instantiation, and a data type
//!   whose instantiations pass [`MAX_DECL_VISITS`] has too many to follow
//!   ([`classify`] finds both). From such a type down, the walk instantiates
//!   nothing: it walks each data type declaration it reaches once, with its
//!   fields as written and its own parameters left in place, and visits the
//!   arguments of every data type occurrence (including the one it entered
//!   by) as types the value can hold. A bare parameter is not visited:
//!   whatever it stands for was visited as an argument somewhere. A type
//!   that mentions no parameter (`Set[Int]` in a field) is known exactly
//!   and walked like a root. This is linear in the size of the
//!   declarations.
//!
//! The invariant every visitor relies on: for every type a value can hold,
//! the walk visits a node with that type's head. A node reached in
//! declaration mode is [`Node::approx`]: only what the declaration writes is
//! known (the data type, that it is a function, the labels written in a
//! row), and a type parameter in it may stand for anything the walk
//! reaches, so no visitor may conclude anything from its arguments.
//!
//! Which way a parameter or a value flows (the directions a handler can
//! supply) is not a question for this walk, which visits what a value can
//! hold: see [`super::polarity`].

use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::Hash;

use crate::resolve::*;
use crate::types::*;

use super::{Instance, Typed};

/// The declarations a walk needs.
#[derive(Clone, Copy)]
pub struct Decls<'a> {
    pub r: &'a Resolved,
    /// Constructor schemes, by `CtorId`.
    pub ctors: &'a [Scheme],
    /// The data types walked in declaration mode, with the reason.
    pub nested: &'a HashMap<TypeId, String>,
}

/// What the walk does after visiting a node.
pub enum Step<C> {
    /// Go on into its components, or a data type's payload.
    Into,
    /// [`Step::Into`], with a different context for a data type's fields.
    IntoAs(C),
    /// Don't look inside it (in declaration mode a data type occurrence's
    /// arguments are visited anyway).
    Over,
    /// End the walk.
    Stop,
}

/// A type the walk reached.
pub struct Node<C> {
    pub ty: Ty,
    pub ctx: C,
    /// Reached in declaration mode (see the module docs).
    pub approx: bool,
    /// An effect-row argument of a data type in declaration mode: not a
    /// value, but functions the value holds may perform it.
    pub effect_row: bool,
}

impl<C> Node<C> {
    /// The effects a function the node stands for may perform: a function
    /// type's row, or an effect-row argument.
    pub fn effects(&self) -> Option<&Ty> {
        match &self.ty {
            Ty::Fn(_, _, row) => Some(row),
            row if self.effect_row => Some(row),
            _ => None,
        }
    }
}

/// Whether a data type's declaration does not show what it holds: it is
/// opaque (`std`'s `Dict[k, v]`, or `Shared[a] = SharedCell(Bytes)`, whose
/// value sits behind a runtime handle), or it has no constructors. The walk
/// reaches all the arguments of such a type, and a parameter that none of
/// its fields mentions is held in the type's own direction
/// ([`super::polarity`]).
pub fn hides_contents(ti: &TypeInfo) -> bool {
    ti.opaque || ti.ctors.is_empty()
}

/// The state of one walk. Drive it with [`Payload::next`] and
/// [`Payload::step`], or all at once with [`walk`].
pub struct Payload<C> {
    work: Vec<Node<C>>,
    expanded: HashSet<(TypeId, Vec<Ty>, C)>,
    declared: HashSet<(TypeId, C)>,
    /// Whether some node was [`Node::approx`].
    pub approx: bool,
    /// Whether the visitor ended the walk early.
    pub stopped: bool,
}

impl<C: Clone + Eq + Hash> Payload<C> {
    pub fn new(root: Ty, ctx: C) -> Self {
        Payload { work: vec![Node { ty: root, ctx, approx: false, effect_row: false }], expanded: HashSet::new(), declared: HashSet::new(), approx: false, stopped: false }
    }

    pub fn next(&mut self) -> Option<Node<C>> {
        let n = self.work.pop()?;
        self.approx |= n.approx;
        Some(n)
    }

    /// Act on the visitor's decision about `n`. Returns `false` on
    /// [`Step::Stop`].
    pub fn step(&mut self, d: Decls<'_>, n: &Node<C>, step: Step<C>) -> bool {
        match step {
            Step::Into => self.into(d, n, n.ctx.clone()),
            Step::IntoAs(c) => self.into(d, n, c),
            Step::Over => {}
            Step::Stop => return false,
        }
        true
    }

    /// Push a component of a node. In declaration mode a bare parameter is
    /// skipped and a data type occurrence's arguments are pushed with it;
    /// a type that mentions no parameter is known as it is written and is
    /// walked like a root.
    fn push(&mut self, d: Decls<'_>, ty: Ty, ctx: &C, approx: bool) {
        let approx = approx && ty.has_gen();
        if approx {
            if let Ty::Gen(_) = ty {
                return;
            }
            if let Ty::Con(TyCon::Adt(tid), args) = &ty {
                self.push_args(d, *tid, args, ctx, true);
            }
        }
        self.work.push(Node { ty, ctx: ctx.clone(), approx, effect_row: false });
    }

    /// The arguments of data type `tid` as types its values hold: a
    /// record-row argument as a record, an effect-row one flagged.
    fn push_args(&mut self, d: Decls<'_>, tid: TypeId, args: &[Ty], ctx: &C, approx: bool) {
        for (a, k) in args.iter().zip(&d.r.ty(tid).param_kinds) {
            match k {
                Kind::Type => self.push(d, a.clone(), ctx, approx),
                Kind::RecordRow => self.push(d, Ty::Record(Box::new(a.clone())), ctx, approx),
                Kind::EffectRow if !(approx && matches!(a, Ty::Gen(_))) => self.work.push(Node { ty: a.clone(), ctx: ctx.clone(), approx, effect_row: true }),
                Kind::EffectRow => {}
            }
        }
    }

    fn into(&mut self, d: Decls<'_>, n: &Node<C>, fields_ctx: C) {
        // A row's label arguments are no values.
        if n.effect_row {
            return;
        }
        let (ctx, approx) = (&n.ctx, n.approx);
        match &n.ty {
            Ty::Con(TyCon::Adt(tid), args) => {
                let ti = d.r.ty(*tid);
                if approx || d.nested.contains_key(tid) {
                    // Declaration mode; an occurrence inside it pushed its
                    // arguments already.
                    if !approx {
                        self.push_args(d, *tid, args, ctx, false);
                    }
                    if !self.declared.insert((*tid, fields_ctx.clone())) {
                        return;
                    }
                    for c in &ti.ctors {
                        if let Ty::Fn(fields, _, _) = &d.ctors[c.index()].ty {
                            for f in fields {
                                self.push(d, f.clone(), &fields_ctx, true);
                            }
                        }
                    }
                    return;
                }
                if !self.expanded.insert((*tid, args.clone(), fields_ctx.clone())) {
                    return;
                }
                if hides_contents(ti) {
                    self.push_args(d, *tid, args, ctx, false);
                }
                for c in &ti.ctors {
                    if let Ty::Fn(fields, _, _) = d.ctors[c.index()].ty.instantiate(args) {
                        for f in fields {
                            self.push(d, f, &fields_ctx, false);
                        }
                    }
                }
            }
            Ty::Con(TyCon::Tensor, a) => {
                if let Some(elem) = a.first() {
                    self.push(d, elem.clone(), ctx, approx);
                }
            }
            Ty::Con(TyCon::DynFin, _) => {}
            Ty::Con(_, a) | Ty::Tuple(a) => {
                for x in a {
                    self.push(d, x.clone(), ctx, approx);
                }
            }
            Ty::Fn(ps, ret, row) => {
                for p in ps {
                    self.push(d, p.clone(), ctx, approx);
                }
                self.push(d, (**ret).clone(), ctx, approx);
                self.push(d, (**row).clone(), ctx, approx);
            }
            Ty::Record(row) => self.push(d, (**row).clone(), ctx, approx),
            Ty::RowExt(_, a, rest) => {
                for x in a {
                    self.push(d, x.clone(), ctx, approx);
                }
                self.push(d, (**rest).clone(), ctx, approx);
            }
            _ => {}
        }
    }
}

/// Walk `root` with `visit` deciding at each node, to the end or to a
/// [`Step::Stop`].
pub fn walk<C: Clone + Eq + Hash>(d: Decls<'_>, root: Ty, ctx: C, mut visit: impl FnMut(&Node<C>) -> Step<C>) -> Payload<C> {
    let mut w = Payload::new(root, ctx);
    while let Some(n) = w.next() {
        let step = visit(&n);
        if !w.step(d, &n, step) {
            w.stopped = true;
            break;
        }
    }
    w
}

/// Nodes a walk of one declaration at its own parameters may visit before
/// it is walked in declaration mode instead: under it, a walk of any
/// instantiation visits a bounded multiple of the root's size.
pub const MAX_DECL_VISITS: usize = 100_000;

/// The data types the walk takes in declaration mode, with the reason for
/// messages. Nested groups: some recursive occurrence of a member has an
/// argument that mentions a type parameter without being one
/// (`Nest[Array[a]]`); arguments that are bare parameters, in any order or
/// repeated, or closed types keep the set of instantiations finite, so such
/// groups are regular. Then every other recursive group whose walk at its
/// own parameters passes [`MAX_DECL_VISITS`] (each level that instantiates
/// the next at new arguments multiplies the count).
///
/// Also returns the data types in a recursive group (a member's fields
/// mention a member): their values have no bound on their size.
pub fn classify(r: &Resolved, ctors: &[Scheme]) -> (HashMap<TypeId, String>, HashSet<TypeId>) {
    let n = r.types.len();
    let fields = |t: usize| -> Vec<&Ty> {
        r.types[t].ctors.iter().filter_map(|c| if let Ty::Fn(fs, _, _) = &ctors[c.index()].ty { Some(fs.iter()) } else { None }).flatten().collect()
    };
    // Declaration `i` as `DefId(i)`, to reuse the definition graph's SCCs.
    let mut edges: Vec<BTreeSet<DefId>> = vec![BTreeSet::new(); n];
    for (t, out) in edges.iter_mut().enumerate() {
        for f in fields(t) {
            f.walk(&mut |x| {
                if let Ty::Con(TyCon::Adt(u), _) = x {
                    out.insert(DefId(u.0));
                }
            });
        }
    }
    let mut nested = HashMap::new();
    let mut recursive = HashSet::new();
    // Callees come first, so a declaration is walked with the ones it
    // contains already classified.
    let self_loops: Vec<bool> = edges.iter().enumerate().map(|(t, out)| out.contains(&DefId(t as u32))).collect();
    for scc in &DepGraph::new(edges).sccs {
        let scc: Vec<usize> = scc.iter().map(|d| d.index()).collect();
        let members: HashSet<usize> = scc.iter().copied().collect();
        if scc.len() > 1 || self_loops[scc[0]] {
            recursive.extend(scc.iter().map(|&t| r.types[t].id));
        }
        let mut witness = None;
        'members: for &t in &scc {
            for f in fields(t) {
                let mut found = None;
                f.walk(&mut |x| match x {
                    Ty::Con(TyCon::Adt(u), args) if found.is_none() && members.contains(&u.index()) && args.iter().any(|a| a.has_gen() && !matches!(a, Ty::Gen(_))) => {
                        found = Some(x.clone());
                    }
                    _ => {}
                });
                if let Some(occ) = found {
                    witness = Some((t, occ));
                    break 'members;
                }
            }
        }
        let why = match witness {
            Some((t, occ)) => {
                let ti = &r.types[t];
                let s = Subst::new();
                let mut p = TyPrinter::new(r, &s);
                p.gen_names = ti.params.clone();
                Some(format!("`{}` contains `{}` (a nested data type)", head(ti), p.ty(&occ)))
            }
            None => scc.iter().find(|&&t| {
                let ti = &r.types[t];
                let own = Ty::Con(TyCon::Adt(ti.id), (0..ti.params.len()).map(|i| Ty::Gen(i as u32)).collect());
                let mut visits = 0;
                walk(Decls { r, ctors, nested: &nested }, own, (), |_| {
                    visits += 1;
                    if visits > MAX_DECL_VISITS {
                        Step::Stop
                    } else {
                        Step::Into
                    }
                })
                .stopped
            })
            .map(|&t| format!("`{}` can hold too many differently instantiated data types", head(&r.types[t]))),
        };
        if let Some(why) = why {
            for &m in &scc {
                nested.insert(r.types[m].id, why.clone());
            }
        }
    }
    (nested, recursive)
}

/// `Name[a, b]`, a declaration at its own parameters.
fn head(ti: &TypeInfo) -> String {
    if ti.params.is_empty() {
        ti.name.clone()
    } else {
        format!("{}[{}]", ti.name, ti.params.join(", "))
    }
}

/// Whether a value of `ty` may hold a function or a continuation (with
/// `shared`, a `Shared` cell too), or a type not known here that may be
/// one. Without `shared`, a type in `data` (a `where Data[t]`) holds none.
pub fn may_hold_fn(r: &Resolved, typed: &Typed, ty: &Ty, shared: bool, data: &[Ty]) -> bool {
    walk(typed.decls(r), typed.subst.zonk(ty), (), |n| match &n.ty {
        _ if n.effect_row || (!shared && data.contains(&n.ty)) => Step::Over,
        Ty::Fn(..) | Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error | Ty::Con(TyCon::Cont, _) => Step::Stop,
        Ty::Con(TyCon::Adt(tid), _) if shared && r.modules[r.ty(*tid).module].is_std() && r.ty(*tid).name == "Shared" => Step::Stop,
        _ => Step::Into,
    })
    .stopped
}

/// Whether `==`, `<=` and `>=` are reflexive on every value of `ty`
/// (`Float` too: Law Zero orders `NaN`). A value may hold no function,
/// continuation, capability, type not known here, built-in type other
/// than the collections, `Error`, `IoError` and `Range`, or data type with
/// a hand-written impl of `tr`.
pub fn is_reflexive(r: &Resolved, typed: &Typed, tr: Option<TraitId>, ty: &Ty) -> bool {
    let z = typed.subst.zonk(ty);
    if tr.is_some_and(|tr| typed.mentions_core_override(r, tr, &z, false)) {
        return false;
    }
    !walk(typed.decls(r), z, (), |n| match &n.ty {
        _ if n.effect_row => Step::Over,
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Fn(..) | Ty::Error | Ty::Con(TyCon::Cont | TyCon::Cap(_), _) => Step::Stop,
        Ty::Con(TyCon::Tensor, _) => Step::Over,
        Ty::Con(TyCon::Adt(tid), _) if r.ty(*tid).module == r.std_module && r.ty(*tid).ctors.is_empty() => match r.ty(*tid).name.as_str() {
            "Dict" | "SortedDict" | "Set" => Step::Into,
            "Error" | "IoError" | "Range" => Step::Over,
            _ => Step::Stop,
        },
        _ => Step::Into,
    })
    .stopped
}

/// Whether `==` and `cmp` on `ty` take constant time: its values are
/// scalars, tuples, closed records and non-recursive data types of them,
/// none with a hand-written `Eq` or `Ord` impl calling one of `non_o1`.
pub fn is_o1_comparable(r: &Resolved, typed: &Typed, ty: &Ty, non_o1: Option<&HashSet<DefId>>) -> bool {
    let costly = |n: &Ty| {
        non_o1.is_some_and(|set| {
            ["Eq", "Ord"].iter().filter_map(|t| r.trait_named(t)).any(|tr| matches!(typed.instance_for(r, tr, n), Some(Instance::Impl(imp, _)) if r.impls[imp.index()].methods.iter().any(|(_, md)| set.contains(md))))
        })
    };
    !walk(typed.decls(r), typed.subst.zonk(ty), (), |n| match &n.ty {
        _ if n.effect_row => Step::Over,
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Fn(..) => Step::Stop,
        Ty::Con(TyCon::String | TyCon::Bytes | TyCon::Array | TyCon::Cont | TyCon::Cap(_) | TyCon::Tensor, _) => Step::Stop,
        Ty::Con(TyCon::Adt(tid), _) => {
            let ti = r.ty(*tid);
            let unsized_builtin = ti.module == r.std_module && ti.ctors.is_empty() && ti.name != "Range";
            if typed.recursive_types.contains(tid) || unsized_builtin || costly(&n.ty) {
                Step::Stop
            } else {
                Step::Into
            }
        }
        _ => Step::Into,
    })
    .stopped
}
