//! Which way values flow through a type. One walk over a type as written,
//! keeping the direction in which each part sits, gives three tables:
//!
//! - [`Polarities`]: the directions in which each parameter of each data
//!   type and each effect occurs in its declaration.
//! - [`param_flow`]: for each data type and each of its parameters, whether
//!   a value of the type gives the parameter out, takes it in, or both
//!   (recorded for the termination pass).
//! - [`Contains`]: the directions in which a value of each data type, or
//!   code performing each effect, meets each data type and each function
//!   performing an effect. A data type that meets itself through a flip is
//!   negatively recursive (D2); an effect refers to itself when code
//!   performing it takes in a function performing it (D3).
//!
//! They range over the declarations, data types and effects together: a
//! field can hold a function whose row names an effect, and an operation's
//! type can mention a data type.

use std::collections::HashMap;

use crate::resolve::*;
use crate::types::*;

use super::payload;

/// The directions in which something occurs, as a set of three signs: in a
/// positive place reached through no flip (`direct`), in a positive place
/// reached through flips (`back`: under a function parameter that is under
/// another), or in a negative place (`neg`). A flip is a function's
/// parameter, or a parameter whose occurrences in its declaration are
/// negative. Signs compose as signs do, except that a flip is never undone:
/// `back` stays `back` under positive places.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Polarity {
    direct: bool,
    back: bool,
    neg: bool,
}

impl Polarity {
    const POS: Polarity = Polarity { direct: true, back: false, neg: false };
    const NEG: Polarity = Polarity { direct: false, back: false, neg: true };
    const BOTH: Polarity = Polarity { direct: true, back: true, neg: true };

    fn is_none(self) -> bool {
        !self.direct && !self.back && !self.neg
    }

    /// Reached through a flip: in a negative place, or in a positive place
    /// under two.
    fn flipped(self) -> bool {
        self.back || self.neg
    }

    fn flip(self) -> Polarity {
        Polarity { direct: false, back: self.neg, neg: self.direct || self.back }
    }

    fn union(self, o: Polarity) -> Polarity {
        Polarity { direct: self.direct || o.direct, back: self.back || o.back, neg: self.neg || o.neg }
    }

    /// The directions of an argument in direction `self` to a parameter
    /// whose occurrences in its declaration go in directions `entry`.
    fn through(self, entry: Polarity) -> Polarity {
        let pos = entry.direct || entry.back;
        Polarity {
            direct: self.direct && entry.direct,
            back: (self.direct && entry.back) || (self.back && pos) || (self.neg && entry.neg),
            neg: ((self.direct || self.back) && entry.neg) || (self.neg && pos),
        }
    }

    /// An effect's entry as a function performing it sees it: only whether
    /// code performing the effect gives the value out or takes it in. What
    /// it gives out under two flips (an operation returning `(a) -> Int`)
    /// still only reaches the handler.
    fn by_parity(self) -> Polarity {
        Polarity { direct: self.direct || self.back, back: false, neg: self.neg }
    }
}

/// What a walk of a type reports, each with the direction it sits in.
trait Meet {
    /// The parameter `Gen(k)` of the declaration walked.
    fn param(&mut self, _k: u32, _d: Polarity) {}
    /// A value of data type `tid` at `args`.
    fn data(&mut self, _tid: TypeId, _args: &[Ty], _d: Polarity) {}
    /// A function, or a capability, that performs effect `e` at `args`
    /// (an instanced label's arguments without its instance).
    fn performs(&mut self, _e: EffectId, _args: &[Ty], _d: Polarity) {}
}

/// A declaration's types, each with the direction it is walked in: a data
/// type's fields, or an effect's operation parameters and results.
#[derive(Clone, Copy)]
enum Decl<'a> {
    Type(&'a TypeInfo),
    Effect(&'a EffectInfo),
}

fn declared<'a>(ctors: &'a [Scheme], ops: &'a [Scheme], decl: Decl<'a>) -> Vec<(&'a Ty, Polarity)> {
    declared_by_op(ctors, ops, decl).into_iter().map(|(t, d, _)| (t, d)).collect()
}

/// [`declared`], with the operation each of an effect's types belongs to.
fn declared_by_op<'a>(ctors: &'a [Scheme], ops: &'a [Scheme], decl: Decl<'a>) -> Vec<(&'a Ty, Polarity, Option<OpId>)> {
    match decl {
        Decl::Type(ti) => ti.ctors.iter().filter_map(|c| if let Ty::Fn(fs, _, _) = &ctors[c.index()].ty { Some(fs.iter()) } else { None }).flatten().map(|f| (f, Polarity::POS, None)).collect(),
        Decl::Effect(e) => e
            .ops
            .iter()
            .filter_map(|&o| if let Ty::Fn(ps, ret, _) = &ops[o.index()].ty { Some((o, ps, ret)) } else { None })
            .flat_map(|(o, ps, ret)| ps.iter().map(move |p| (p, Polarity::POS, Some(o))).chain(std::iter::once((&**ret, Polarity::NEG, Some(o)))))
            .collect(),
    }
}

/// Whether `t` mentions a type for which `p` holds.
fn mentions(t: &Ty, p: impl Fn(&Ty) -> bool) -> bool {
    let mut seen = false;
    t.walk(&mut |x| seen |= p(x));
    seen
}

/// Every declaration a table has an entry for, in a fixed order.
fn decls(r: &Resolved) -> Vec<Decl<'_>> {
    r.types.iter().filter(|ti| ti.builtin.is_none()).map(Decl::Type).chain(r.effects.iter().map(Decl::Effect)).collect()
}

/// Which way a type parameter flows through values of its type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParamFlow {
    pub gives: bool,
    pub takes: bool,
}

/// The directions in which the parameters of each data type and each
/// effect occur in its declaration.
///
/// A data type's parameter occurs as seen from a value of it: in its
/// fields, each in direction [`Polarity::POS`]. An effect's parameter
/// occurs as seen from code that performs the effect: such code gives out
/// the arguments of the effect's operations and takes in their results, so
/// an operation's parameter types count as results ([`Polarity::POS`]) and
/// its result type as an argument ([`Polarity::NEG`]). An operation's own
/// type variables come after the effect's parameters in its scheme and are
/// not counted. An effect's entry is read by parity ([`Polarity::by_parity`]).
///
/// A data type whose declaration does not show what it holds
/// ([`payload::hides_contents`]) holds a parameter that none of its fields
/// mentions in the type's own direction, as a field would, as the rules
/// before this table did: `std`'s `Shared[a] = SharedCell(Bytes)` keeps an
/// `a` behind a runtime handle. A cell can also bring a value back in,
/// through `shared::swap`; this table does not count that direction. What
/// other rules cover of it:
///
/// - a cell's contents must be `Send`, and the `Send` check looks inside
///   function types, parameters and results included, so the type of what
///   a cell holds mentions no effect of the program (only a few `std`
///   effects are thread-safe); a function whose type shows no such effect
///   may still have captured one that performs one;
/// - a write that would make a cell reach itself stops the program;
/// - a cell given to a function as its parameter, as an operation's
///   result or as an effect's argument taken in is reached through a flip,
///   which the table counts.
///
/// An effect with no operations has empty entries: its arguments go
/// nowhere. The compiler's `LocalState[a]`, which a closure using an outer
/// `var` performs at the `var`'s type, is one, though the `var` is read and
/// written through it, so a clause can store a function in a `var` that the
/// handled block later runs. That closes no loop, for two reasons: a
/// closure that reads the `var` has the `var`'s type in its own row, so
/// storing it there is an infinite type (`E_INFINITE_TYPE`); and a function
/// an operation hands out has the row the operation declares, which cannot
/// name the `var`, so it cannot read it (`E_UNHANDLED_EFFECT`). An entry
/// both ways would not touch such a program either: the `var` is in no
/// operation's type.
///
/// The built-in types (`Array`, `Tensor`, `Fin`) have no entry: a type
/// written with their name is their own type constructor, not a data type,
/// and its arguments keep the direction.
pub struct Polarities {
    /// By `TypeId`.
    types: Vec<Vec<Polarity>>,
    /// By `EffectId`.
    effects: Vec<Vec<Polarity>>,
}

/// Records [`Meet::param`] into the entry being computed.
struct Params<'a>(&'a mut [Polarity]);

impl Meet for Params<'_> {
    fn param(&mut self, k: u32, d: Polarity) {
        if let Some(o) = self.0.get_mut(k as usize) {
            *o = o.union(d);
        }
    }
}

impl Polarities {
    /// The table for the program's declarations: constructor schemes by
    /// `CtorId`, operation schemes by `OpId`.
    pub fn new(r: &Resolved, ctors: &[Scheme], ops: &[Scheme]) -> Self {
        let hidden = |ti: &TypeInfo, k: usize| {
            payload::hides_contents(ti)
                && !declared(ctors, ops, Decl::Type(ti)).iter().any(|(f, _)| mentions(f, |x| *x == Ty::Gen(k as u32)))
        };
        Polarities {
            types: r
                .types
                .iter()
                .map(|ti| if ti.builtin.is_some() { vec![] } else { (0..ti.params.len()).map(|k| if hidden(ti, k) { Polarity::POS } else { Polarity::default() }).collect() })
                .collect(),
            effects: r.effects.iter().map(|e| vec![Polarity::default(); e.params.len()]).collect(),
        }
        .solve(r, ctors, ops)
    }

    /// Repeat the walk over every declaration until the table stops changing.
    fn solve(mut self, r: &Resolved, ctors: &[Scheme], ops: &[Scheme]) -> Self {
        let decls = decls(r);
        loop {
            let mut changed = false;
            for &decl in &decls {
                let mut out = match decl {
                    Decl::Type(ti) => self.types[ti.id.index()].clone(),
                    Decl::Effect(e) => self.effects[e.id.index()].clone(),
                };
                for (t, d) in declared(ctors, ops, decl) {
                    self.walk(r, t, d, &mut Params(&mut out));
                }
                let entry = match decl {
                    Decl::Type(ti) => &mut self.types[ti.id.index()],
                    Decl::Effect(e) => &mut self.effects[e.id.index()],
                };
                if out != *entry {
                    *entry = out;
                    changed = true;
                }
            }
            if !changed {
                return self;
            }
        }
    }

    fn type_entry(&self, tid: TypeId, i: usize) -> Polarity {
        self.types[tid.index()].get(i).copied().unwrap_or(Polarity::BOTH)
    }

    /// Walk `t`, itself in direction `d`, reporting to `m`. A function's
    /// parameters go the other way and its result and row the same way; an
    /// argument of a data type, or of an effect in a row, goes through that
    /// declaration's entry; arrays, tuples and records keep the direction.
    /// It follows the type as written, so one call visits each node of `t`
    /// at most once.
    fn walk(&self, r: &Resolved, t: &Ty, d: Polarity, m: &mut impl Meet) {
        if d.is_none() {
            return;
        }
        match t {
            Ty::Gen(k) => m.param(*k, d),
            Ty::Fn(ps, ret, row) => {
                for p in ps {
                    self.walk(r, p, d.flip(), m);
                }
                self.walk(r, ret, d, m);
                self.effect_row(r, row, d, m);
            }
            Ty::Con(TyCon::Adt(tid), args) => {
                m.data(*tid, args, d);
                let kinds = &r.ty(*tid).param_kinds;
                for (i, a) in args.iter().enumerate() {
                    self.arg(r, kinds.get(i), a, d.through(self.type_entry(*tid, i)), m);
                }
            }
            // A capability `E@s` performs the effect at an instance whose
            // handler its type does not show: a hidden channel, so it and
            // its arguments go both ways.
            Ty::Con(TyCon::Cap(e), args) => {
                let both = d.through(Polarity::BOTH);
                let ei = r.effect(*e);
                m.performs(*e, &args[..ei.params.len().min(args.len())], both);
                for (i, a) in args.iter().enumerate() {
                    self.arg(r, ei.param_kinds.get(i), a, both, m);
                }
            }
            Ty::Con(_, args) | Ty::Tuple(args) => {
                for a in args {
                    self.walk(r, a, d, m);
                }
            }
            Ty::Record(row) => self.record_row(r, row, d, m),
            // No parameter of a declaration, and no value, is in these.
            Ty::Var(_) | Ty::Rigid(_) | Ty::Error | Ty::RowEmpty => {}
            // A row is reached as a function's row or a row-kinded argument,
            // by its kind. One reached otherwise is of a kind not known here:
            // everything in it goes both ways.
            Ty::RowExt(..) => self.effect_row(r, t, d.through(Polarity::BOTH), m),
        }
    }

    /// [`Polarities::walk`] of an argument of kind `kind`.
    fn arg(&self, r: &Resolved, kind: Option<&Kind>, a: &Ty, d: Polarity, m: &mut impl Meet) {
        match kind {
            Some(Kind::EffectRow) => self.effect_row(r, a, d, m),
            Some(Kind::RecordRow) => self.record_row(r, a, d, m),
            Some(Kind::Type) | None => self.walk(r, a, d, m),
        }
    }

    /// The effect row of a function in direction `d`. A label `E[t]` is an
    /// effect the function performs: `t` goes through `E`'s entry (read by
    /// parity), as a data type's argument does, and the instance of `E@s`
    /// both ways, as a capability's. A row variable at the end stands for
    /// the rest of the effects the function performs, so it keeps the
    /// direction: a data type over a row (`Run[e] = Run(() -> Int ! e)`) at
    /// a row naming `E[t]` gives `t` the directions that `() -> Int !
    /// {E[t]}` written out gives it. A declaration can pass only a row
    /// variable to an effect-row parameter, so what this decides is the
    /// entries of row parameters: an effect whose operation returns a
    /// function performing its row parameter `e` takes `e` in, and one whose
    /// operation takes such a function gives `e` out. A label of no declared
    /// effect goes both ways.
    ///
    /// An argument of `E[t]@s` that mentions the instance `s` (a variable)
    /// goes nowhere: only the handler that made `s` handles `E@s`, and its
    /// arguments were fixed before `s` existed, so they cannot mention it
    /// (`E_SKOLEM_ESCAPE`): no handler supplies `t`. Substitution keeps
    /// `s` inside `t`, so this holds at every instantiation. When `s` is an
    /// operation's own type variable in one of its parameters (a marker of
    /// [`at_args`]), the whole entry goes nowhere, for the reason given
    /// there.
    fn effect_row(&self, r: &Resolved, row: &Ty, d: Polarity, m: &mut impl Meet) {
        if d.is_none() {
            return;
        }
        let (labels, tail) = row.row_parts();
        for (label, args) in &labels {
            let effect = r.effect_of_label(label);
            let instance = match (effect, args.last()) {
                (Some(e), Some(s @ (Ty::Gen(_) | Ty::Rigid(_) | Ty::Var(_)))) if label_base(label).1 && args.len() == r.effect(e).params.len() + 1 => Some(s),
                _ => None,
            };
            if instance.is_some_and(is_chosen) {
                continue;
            }
            if let Some(e) = effect {
                let n = r.effect(e).params.len().min(args.len());
                m.performs(e, &args[..n], d);
            }
            for (i, a) in args.iter().enumerate() {
                if let Some(s) = instance.filter(|_| i + 1 < args.len()) {
                    if mentions(a, |x| x == s) {
                        continue;
                    }
                }
                match effect.and_then(|e| Some((r.effect(e), self.effects[e.index()].get(i)?))) {
                    Some((ei, entry)) => self.arg(r, ei.param_kinds.get(i), a, d.through(entry.by_parity()), m),
                    None => self.walk(r, a, d.through(Polarity::BOTH), m),
                }
            }
        }
        self.walk(r, &tail, d, m);
    }

    /// A record row: its fields, and a row parameter at its end, keep the
    /// direction.
    fn record_row(&self, r: &Resolved, row: &Ty, d: Polarity, m: &mut impl Meet) {
        let (fields, tail) = row.row_parts();
        for (_, fts) in &fields {
            for ft in fts {
                self.walk(r, ft, d, m);
            }
        }
        self.walk(r, &tail, d, m);
    }
}

/// Which way each data type's parameters flow through values of the type,
/// recorded for the termination pass.
///
/// The table is solved as [`Polarities`] is, from another start: every
/// effect's entries go both ways, so an argument of an effect label in a
/// function's row goes both ways. An entry the solve leaves empty belongs to
/// a parameter that no field mentions, or that stands only in the type's own
/// recursion. Such a parameter flows both ways, and a second solve carries
/// that into the types that pass a parameter through it. Built-in types keep
/// an empty list.
///
/// One kind of label argument is not counted: an argument of `E[t]@s` that
/// mentions the instance `s`. [`Polarities::effect_row`] skips it, because
/// no handler can be installed at such a label.
pub fn param_flow(r: &Resolved, ctors: &[Scheme], ops: &[Scheme]) -> Vec<Vec<ParamFlow>> {
    let mut table = Polarities {
        types: r.types.iter().map(|ti| if ti.builtin.is_some() { vec![] } else { vec![Polarity::default(); ti.params.len()] }).collect(),
        effects: r.effects.iter().map(|e| vec![Polarity::BOTH; e.params.len()]).collect(),
    }
    .solve(r, ctors, ops);
    let mut any_empty = false;
    for entries in &mut table.types {
        for p in entries {
            if p.is_none() {
                *p = Polarity::BOTH;
                any_empty = true;
            }
        }
    }
    if any_empty {
        table = table.solve(r, ctors, ops);
    }
    table
        .types
        .into_iter()
        .map(|entries| entries.into_iter().map(|p| ParamFlow { gives: p.direct || p.back, takes: p.neg }).collect())
        .collect()
}

/// A declaration as [`Contains`] numbers it: the data types by `TypeId`,
/// then the effects by `EffectId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Node {
    Type(TypeId),
    Effect(EffectId),
}

/// The largest argument [`Contains::refers_to_itself`] follows, and the
/// most declarations at arguments it visits. Past either it gives up
/// ([`SelfRef::TooLarge`]), which counts as yes. Without a limit, a nested
/// type that passes ever larger arguments to itself would be followed for
/// ever.
const MAX_ARG_NODES: usize = 256;
const MAX_VISITS: usize = 4096;

/// Records the declarations a walk meets directly, with their directions.
struct Edges<'a> {
    node: &'a dyn Fn(Node) -> usize,
    out: &'a mut HashMap<usize, Polarity>,
}

impl Meet for Edges<'_> {
    fn data(&mut self, tid: TypeId, _args: &[Ty], d: Polarity) {
        let p = self.out.entry((self.node)(Node::Type(tid))).or_default();
        *p = p.union(d);
    }

    fn performs(&mut self, e: EffectId, _args: &[Ty], d: Polarity) {
        let p = self.out.entry((self.node)(Node::Effect(e))).or_default();
        *p = p.union(d);
    }
}

/// The directions in which a value of each data type, or code performing
/// each effect, meets each data type and each effect (a function
/// performing it), whatever their arguments. A declaration meets what
/// [`Polarities::walk`] of its own types reaches, each in the direction it
/// sits, and through each of those what that declaration meets, composed
/// with that direction: `T[Box[T[a]]]` meets `T` twice, the second time
/// through `Box`'s entry. The effect rule reads only whether a path is
/// negative, which its signs alone decide; the data-type rule reads the
/// paths that go through no effect's declaration.
pub struct Contains {
    types: usize,
    /// By node, the directions in which it meets each node.
    meets: Vec<Vec<Polarity>>,
    /// By data type, the directions in which it meets itself on paths
    /// that go through no effect's declaration.
    own: Vec<Polarity>,
    /// By operation, how many type variables the operations declared
    /// before it bind ([`CHOSEN`]).
    op_base: Vec<Option<u32>>,
}

impl Contains {
    /// The table over the program's declarations.
    pub fn new(r: &Resolved, ctors: &[Scheme], ops: &[Scheme], pol: &Polarities) -> Self {
        let types = r.types.len();
        let n = types + r.effects.len();
        let node = |x: Node| match x {
            Node::Type(t) => t.index(),
            Node::Effect(e) => types + e.index(),
        };
        // What each declaration meets directly.
        let mut edges: Vec<Vec<(usize, Polarity)>> = vec![Vec::new(); n];
        for decl in decls(r) {
            let mut out = HashMap::new();
            for (t, d) in declared(ctors, ops, decl) {
                pol.walk(r, t, d, &mut Edges { node: &node, out: &mut out });
            }
            let at = match decl {
                Decl::Type(ti) => node(Node::Type(ti.id)),
                Decl::Effect(e) => node(Node::Effect(e.id)),
            };
            edges[at] = out.into_iter().collect();
        }
        // From each declaration, the paths through the others. A path's
        // direction is the product of its steps. Each node is reached in
        // two layers: by paths that have gone through no effect's
        // declaration (0), which the data-type rule reads, and by the rest
        // (1). A path from an effect starts in its declaration.
        let mut meets = vec![vec![Polarity::default(); n]; n];
        let mut own = vec![Polarity::default(); types];
        let mut at = vec![[Polarity::default(); 2]; n];
        let mut work = Vec::new();
        let reach = |at: &mut [[Polarity; 2]], work: &mut Vec<(usize, usize)>, y: usize, m: usize, d: Polarity| {
            let p = at[y][m].union(d);
            if p != at[y][m] {
                at[y][m] = p;
                work.push((y, m));
            }
        };
        for (source, row) in meets.iter_mut().enumerate() {
            at.iter_mut().for_each(|a| *a = [Polarity::default(); 2]);
            let first = (source >= types) as usize;
            for &(y, d) in &edges[source] {
                reach(&mut at, &mut work, y, first, d);
            }
            while let Some((x, m)) = work.pop() {
                let acc = at[x][m];
                let layer = (m == 1 || x >= types) as usize;
                for &(y, d) in &edges[x] {
                    reach(&mut at, &mut work, y, layer, acc.through(d));
                }
            }
            for (o, a) in row.iter_mut().zip(&at) {
                *o = a[0].union(a[1]);
            }
            if source < types {
                own[source] = at[source][0];
            }
        }
        let op_base = ops
            .iter()
            .scan(Some(0u32), |next, s| {
                let base = *next;
                *next = next.and_then(|b| b.checked_add(u32::try_from(s.kinds.len()).ok()?));
                Some(base)
            })
            .collect();
        Contains { types, meets, own, op_base }
    }

    fn node(&self, x: Node) -> usize {
        match x {
            Node::Type(t) => t.index(),
            Node::Effect(e) => self.types + e.index(),
        }
    }

    /// Whether a value of data type `t` meets a `t` through a flip: under a
    /// function's parameter, or through a parameter or an effect argument
    /// whose occurrences are negative, at any depth. Strict: a `t` that a
    /// function's parameter takes in a positive place (`Mk(((T) -> Int) ->
    /// Int)`) counts, as in a negatively recursive type. A path through an
    /// effect's own operations does not count: the effect rule asks at
    /// every handler of that effect, and refuses a path that brings a
    /// function performing it in (an odd number of flips), accepting one
    /// that only hands such a function out (an even number).
    pub fn negatively_recursive(&self, t: TypeId) -> bool {
        self.own[t.index()].flipped()
    }

    /// Where the markers of operation `op`'s own type variables start
    /// ([`CHOSEN`]); `None` for a data type's constructors.
    fn base(&self, op: Option<OpId>) -> Option<u32> {
        op.and_then(|o| self.op_base.get(o.index()).copied().flatten())
    }

    /// Whether a negatively recursive `t` meets a `t` in a negative place
    /// (it holds a function that can take one in), not only in a positive
    /// place under flips (a function that can hand one to a function it
    /// receives).
    pub fn given_itself(&self, t: TypeId) -> bool {
        self.own[t.index()].neg
    }

    /// Whether effect `e` at arguments `args` refers to itself: code
    /// performing it takes in (a handler can supply to it) a function
    /// performing `e` at arguments that `apart` does not tell apart from
    /// `args`, through the types of `e`'s operations at `args`. An argument
    /// missing from `args`, or `Ty::Error`, is not known: as declared, `e`
    /// is the same question at arguments none of which is known.
    ///
    /// With no argument known, `apart` tells no instance apart, so the
    /// table answers: `e` meets itself taken in. Otherwise it walks the
    /// operations' types at `args`, and the declarations they reach at the
    /// arguments they are given, entering one only when the table says that
    /// something it meets is a function performing `e` taken in. What a
    /// declaration's arguments reach is walked where the arguments are
    /// written, through the declaration's entry.
    pub fn refers_to_itself(&self, r: &Resolved, ctors: &[Scheme], ops: &[Scheme], pol: &Polarities, e: EffectId, args: &[Ty], apart: impl Fn(&[Ty], &[Ty]) -> bool) -> SelfRef {
        let n = r.effect(e).params.len();
        let args: Vec<Ty> = (0..n).map(|i| args.get(i).cloned().unwrap_or(Ty::Error)).collect();
        if args.iter().all(|a| *a == Ty::Error) {
            let i = self.node(Node::Effect(e));
            return if self.meets[i][i].neg { SelfRef::Yes } else { SelfRef::No };
        }
        let mut search = Search { table: self, target: self.node(Node::Effect(e)), e, args: &args, apart: &apart, seen: HashMap::new(), work: Vec::new(), found: None };
        for (t, d, op) in declared_by_op(ctors, ops, Decl::Effect(r.effect(e))) {
            pol.walk(r, &at_args(t, d, self.base(op), &args), d, &mut search);
        }
        while let Some((x, xargs, d)) = search.work.pop() {
            if search.found.is_some() {
                break;
            }
            let decl = match x {
                Node::Type(t) => Decl::Type(r.ty(t)),
                Node::Effect(f) => Decl::Effect(r.effect(f)),
            };
            for (t, start, op) in declared_by_op(ctors, ops, decl) {
                pol.walk(r, &at_args(t, start, self.base(op), &xargs), d.through(start), &mut search);
            }
        }
        search.found.unwrap_or(SelfRef::No)
    }
}

/// [`Contains::refers_to_itself`]'s answer. Asked with no argument known
/// (of a declaration), the table answers, so it is never `TooLarge`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfRef {
    No,
    Yes,
    /// The search gave up: the arguments to follow grew past
    /// [`MAX_ARG_NODES`], or the declarations at arguments past
    /// [`MAX_VISITS`].
    TooLarge,
}

/// Where the markers of operations' own type variables start: [`at_args`]
/// gives variable `k` of an operation as `Ty::Gen(CHOSEN + base + k)`,
/// where `base` ([`Contains::op_base`]) counts the type variables of every
/// operation declared before it, so two markers are equal only for the
/// same variable of the same operation, however many an operation has. A
/// scheme numbers its type variables from 0, one per variable it binds,
/// so no real variable reaches this range. A marker is never handed to
/// `apart`, which does not expect a `Gen`: [`Search::performs`] sets aside
/// the arguments that mention one before it asks.
const CHOSEN: u32 = 1 << 31;

fn is_chosen(t: &Ty) -> bool {
    matches!(t, Ty::Gen(k) if *k >= CHOSEN)
}

/// A type `t` of a declaration, walked in direction `start` ([`declared`]:
/// an operation's parameters `POS`, its result `NEG`), at the
/// declaration's arguments `args`. An operation's own type variables come
/// after the effect's parameters, and the code that performs the
/// operation chooses them; `base` places the operation's markers.
///
/// - In the result (`start` is `NEG`), a variable is not known
///   (`Ty::Error`): the code performing the operation gets it back, at
///   whatever it chose, so a function performing an effect at it may be
///   one a handler of that effect runs.
/// - In a parameter (`start` is `POS`), a variable is its own marker
///   ([`CHOSEN`]), and a function there that performs an effect at it, or
///   at it as the instance, is taken to reach no handler. That rests on
///   two facts outside this module. A handler always makes a fresh
///   instance, so none is installed at the instance. And a handler at an
///   effect label whose argument names an operation's own type variable is
///   refused by the label check (`Lowerer::label_args`), since the running
///   program does not know such a label. If such a handler ever becomes
///   installable (by passing operations' type variables at run time), this
///   rule must be derived again.
fn at_args(t: &Ty, start: Polarity, base: Option<u32>, args: &[Ty]) -> Ty {
    t.map_vars(&mut |x| match x {
        Ty::Gen(k) if (*k as usize) < args.len() => Some(args[*k as usize].clone()),
        Ty::Gen(k) => {
            let own = *k - args.len() as u32;
            let marker = base.filter(|_| start == Polarity::POS).and_then(|b| b.checked_add(own)?.checked_add(CHOSEN));
            Some(marker.map_or(Ty::Error, Ty::Gen))
        }
        _ => None,
    })
}

/// [`Contains::refers_to_itself`]'s walk.
struct Search<'a, F: Fn(&[Ty], &[Ty]) -> bool> {
    table: &'a Contains,
    /// The effect asked about, as a node.
    target: usize,
    e: EffectId,
    args: &'a [Ty],
    apart: &'a F,
    /// The declarations at arguments entered, in the directions entered.
    seen: HashMap<(Node, Vec<Ty>), Polarity>,
    work: Vec<(Node, Vec<Ty>, Polarity)>,
    found: Option<SelfRef>,
}

impl<F: Fn(&[Ty], &[Ty]) -> bool> Search<'_, F> {
    fn enter(&mut self, x: Node, args: &[Ty], d: Polarity) {
        if self.found.is_some() || !d.through(self.table.meets[self.table.node(x)][self.target]).neg {
            return;
        }
        let mut nodes = 0;
        args.iter().for_each(|a| a.walk(&mut |_| nodes += 1));
        if nodes > MAX_ARG_NODES || self.seen.len() >= MAX_VISITS {
            self.found = Some(SelfRef::TooLarge);
            return;
        }
        let seen = self.seen.entry((x, args.to_vec())).or_default();
        let p = seen.union(d);
        if p != *seen {
            *seen = p;
            self.work.push((x, args.to_vec(), p));
        }
    }
}

impl<F: Fn(&[Ty], &[Ty]) -> bool> Meet for Search<'_, F> {
    fn data(&mut self, tid: TypeId, args: &[Ty], d: Polarity) {
        self.enter(Node::Type(tid), args, d);
    }

    fn performs(&mut self, e: EffectId, args: &[Ty], d: Polarity) {
        let chosen = args.iter().any(|a| mentions(a, is_chosen));
        if e == self.e && d.neg && self.found.is_none() && !chosen && !(self.apart)(args, self.args) {
            self.found = Some(SelfRef::Yes);
        }
        self.enter(Node::Effect(e), args, d);
    }
}
