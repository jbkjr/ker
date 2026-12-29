//! Which type variables of which functions only hand back values they were
//! given, so that the recursion check can read a value out of a call's
//! result as a part of what the call was given.
//!
//! A terminating call of a function `g` generic in `a` can return a value
//! of type `a`, or hand one to a function it was given, only if it was
//! given one, when nothing `g` runs makes a value of type `a` out of no
//! value of that type. Then every value of type `a` in the result of a call
//! of `g` is a value of type `a` in one of its arguments, and the recursion
//! check treats a value read out of the result at a position of type `a` as
//! a part of those arguments. [`build`] decides, for each function and each
//! of its type variables, whether that holds:
//!
//! (S) `g` is a function or impl method written in Ker with a body (no
//!     built-in, `extern` or trait method), `a` is a type variable its own scheme
//!     quantifies, and the outside can hand `g` an `a` only as plain data
//!     ([`signature`]).
//! (B) Every use of code the check does not read, in `g`'s code and in the
//!     code of every Ker function it names, and so on, is closed
//!     ([`Walker`]); and every type at which that code names a generic
//!     function whose code is read (a named Ker function, a local generic
//!     function, the impl methods a `for` walks its value with) holds type
//!     variables only as plain data.
//!
//! The check reads named Ker functions with a body (called or only
//! mentioned), local functions and lambdas, constructors, literals,
//! patterns, structural reads ([`Resolved::part_reads`]) and the `iter` and
//! `next` impl methods a `for` runs, when its dispatch selects them and they
//! have a body (`totality::for_impls`). It does not read: a built-in, a
//! trait method or an effect operation, named or reached through an
//! operator, a literal at another type, an index that is not a structural
//! read, any other `for`, an interpolation, an assignment through an
//! index or an operator, a dictionary literal (each of which runs an impl
//! or a helper whatever its code is); a `handle`, whose clauses are handed
//! what the code that performs passes; and anything with no code here (a
//! `Hole`, an unresolved name, an `extern`, a function of another package
//! whose code is not here). Such a use is CLOSED when, at the type
//! inference recorded for it, no type variable occurs in its result, in its
//! effects, or in a parameter otherwise than as plain data ([`Plain`]); a
//! `handle` when its effect's arguments mention none; code that is not here
//! never. A use listed in [`crate::resolve::TRUSTED`] is tested the same
//! way except that a variable in its result is no cost, since what the
//! entry is trusted for is that its result is one of its arguments, not
//! what an impl it runs does with them. A row variable of the definition's
//! own (an effect row or a record row its scheme quantifies) that no
//! predicate of its scheme mentions is not a type variable here: code whose type holds such
//! a row only as that variable is parametric in it, so it performs no
//! operation the row stands for and reads no field it holds, and the
//! arguments of an effect it does name are types, tested as such. One that
//! a predicate mentions is a type variable like any other, because an impl
//! chosen by a type that mentions the row is chosen knowing what the row
//! stands for, and only the definition's own bounds can supply one. A call of a local binder (a parameter, a local
//! function, a `let`) needs no test: a function value is judged where it
//! comes into existence, as a mention or a lambda in code that is read, or
//! by (S) when it is a parameter.
//!
//! Sound because a value of type `a` that `g` returns or hands to a
//! function was either given to `g` or came out of code the check does not
//! read, and such code can pass a value into code the check reads only
//! through its result, through an operation it performs, or by calling a
//! function it was given: a closed use has no position of a type variable
//! in any of them, whichever impl runs and whatever it does inside.
//!
//! The recursion check relies on these verdicts only for functions of the
//! standard library, for now (`Walk::relied`): a generic function written
//! in a program gets no fact from them, so a value read out of its result
//! is not known and a function handed to it is given only what its own
//! code shows. (S) and (B) are a claim about every type a function can be
//! used at and every impl a program can supply; for a standard-library
//! function the verdicts are also pinned in a list people read (the
//! `ADMITTED` test), a second check a program's own function does not
//! have. Every function is still judged, so the verdicts can be tested.
//!
//! A use that is not closed in `g`'s own code costs `g` the variables that
//! occur where it is not closed (all of them when another variable does: a
//! local function's own, or one inference left unsolved). One in the code
//! of a function `g` reaches, or in `g`'s own code when `g` reaches itself,
//! costs all of them. A type a generic function is named at that holds a
//! variable otherwise than as plain data costs that variable in the same
//! way. Together they make every use closed at the type it runs at, not
//! only where it is written: a closed use has no variable in its result or
//! effects and holds variables only as plain data in its parameters, and
//! substituting types that hold variables only as plain data keeps both,
//! since plain data inside plain data is plain data; so by induction along
//! the chain of instantiations from `g`, every use in every function `g`
//! reaches is closed at the type it runs at. A constructor needs no test:
//! applying one runs nothing.

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::ids::*;
use crate::infer::{DotCall, Target, Typed};
use crate::resolve::{DefId, DefKind, Res, Resolved, Trusted, UseAt, ValueRef};
use crate::types::{Kind, Pred, Scheme, Ty, TyCon};

/// What the recursion check knows of which functions only hand back values
/// they were given, and at which type variables.
#[derive(Debug, Default)]
pub struct Parametric {
    /// Each function and impl method written in Ker with a body and at
    /// least one type variable, by definition.
    pub fns: HashMap<DefId, Sig>,
    /// Each constructor, as a function of its fields over its type's
    /// variables: it hands back what it is given, so a variable qualifies
    /// exactly when the declaration holds it as plain data.
    pub ctors: Vec<Sig>,
    /// The type inference recorded for each expression, when no variable,
    /// error or function type occurs in it: what such an expression is,
    /// when the recursion check knows nothing else of it. A function, or
    /// a value holding one, tells the check nothing.
    pub closed: HashMap<NodeId, std::sync::Arc<Ty>>,
    /// The data type each impl method's impl is for, when its head is one.
    pub impl_types: HashMap<DefId, TypeId>,
    /// Whether each parameter of each data type is held as plain data
    /// ([`Plain`]).
    pub plain: Plain,
    /// Each built-in listed in [`crate::resolve::TRUSTED`], as a function
    /// that hands back only what it is given.
    pub trusted: HashMap<BuiltinId, Sig>,
    /// Array `++`, when [`crate::resolve::TRUSTED`] lists it, as such a
    /// function of its two operands, and the operator uses that run it.
    pub array_concat: Option<(Sig, HashSet<NodeId>)>,
}

/// A function's signature, over its scheme's variables, and for each
/// variable why it does not qualify (`None`: it does).
#[derive(Clone, Debug)]
pub struct Sig {
    pub params: Vec<Ty>,
    pub ret: Ty,
    pub vars: Vec<Option<&'static str>>,
}

impl Sig {
    /// Whether variable `k` qualifies.
    pub fn qualifies(&self, k: u32) -> bool {
        self.vars.get(k as usize).is_some_and(|v| v.is_none())
    }
}

/// Why a variable fails (B) in the function's own code.
const OWN: &str = "its code uses code the check does not read at a type through which a value of it could come back";
/// Why every variable fails (B) through what the function reaches.
const REACHED: &str = "it reaches code that uses code the check does not read at a type through which a value could come back";

pub fn build(r: &Resolved, t: &Typed) -> Parametric {
    let ctor_fields: Vec<Vec<Ty>> = t
        .ctor_schemes
        .iter()
        .map(|s| match &s.ty {
            Ty::Fn(fs, _, _) => fs.clone(),
            _ => Vec::new(),
        })
        .collect();
    let plain = Plain::new(r, &ctor_fields);
    let ctors = r
        .ctors
        .iter()
        .map(|c| {
            let ti = r.ty(c.type_id);
            let n = ti.params.len() as u32;
            let vars = (0..n)
                .map(|k| match ti.param_kinds.get(k as usize) {
                    Some(Kind::Type) if plain.held(ti.id, k as usize) => None,
                    Some(Kind::Type) => Some("its declaration does not hold it as plain data"),
                    _ => Some("not a type"),
                })
                .collect();
            let params = ctor_fields.get(c.id.index()).cloned().unwrap_or_default();
            Sig { params, ret: Ty::Con(TyCon::Adt(ti.id), (0..n).map(Ty::Gen).collect()), vars }
        })
        .collect();
    let code: HashMap<DefId, Code> = r.defs.iter().filter_map(|d| Some((d.id, Walker::code(r, t, &plain, d.id)?))).collect();
    let closed = t.expr_types.iter().filter(|(_, ty)| !open(ty)).map(|(id, ty)| (*id, std::sync::Arc::new(ty.clone()))).collect();
    let tainted = tainted(&code);
    let mut fns = HashMap::new();
    for d in &r.defs {
        if !matches!(d.kind, DefKind::Fn | DefKind::ImplMethod) {
            continue;
        }
        let (Some(f), Some(sc)) = (r.fn_decl(d.id), t.schemes.get(&d.id)) else { continue };
        if f.ext.is_some() || !sc.kinds.contains(&Kind::Type) {
            continue;
        }
        let Ty::Fn(params, ret, _) = &sc.ty else { continue };
        let own = code.get(&d.id);
        let vars = (0..sc.kinds.len() as u32)
            .map(|k| {
                if sc.kinds[k as usize] != Kind::Type {
                    Some("not a type")
                } else if let Err(why) = signature(&plain, sc, k) {
                    Some(why)
                } else if tainted.contains(&d.id) {
                    Some(REACHED)
                } else if own.is_none_or(|c| c.all || c.vars.contains(&k)) {
                    Some(OWN)
                } else {
                    None
                }
            })
            .collect();
        fns.insert(d.id, Sig { params: params.clone(), ret: (**ret).clone(), vars });
    }
    let impl_types = r
        .impls
        .iter()
        .filter_map(|i| match t.impl_heads.get(&i.id).map(|s| &s.ty) {
            Some(Ty::Con(TyCon::Adt(tid), _)) => Some(i.methods.iter().map(move |(_, d)| (*d, *tid))),
            _ => None,
        })
        .flatten()
        .collect();
    // The uses listed in `TRUSTED`, as functions that hand back only what
    // they are given, each variable qualifying as its signature allows.
    let listed = |sc: &Scheme| {
        let Ty::Fn(params, ret, _) = &sc.ty else { return None };
        let vars = (0..sc.kinds.len() as u32).map(|k| if sc.kinds[k as usize] != Kind::Type { Some("not a type") } else { signature(&plain, sc, k).err() }).collect();
        Some(Sig { params: params.clone(), ret: (**ret).clone(), vars })
    };
    let mut trusted = HashMap::new();
    let mut array_concat = None;
    for e in crate::resolve::TRUSTED {
        match *e {
            Trusted::Builtin(n, m) => {
                for b in r.builtins.iter().filter(|b| b.name == n && b.module == m) {
                    if let Some(sig) = t.builtin_schemes.get(b.id.index()).and_then(listed) {
                        trusted.insert(b.id, sig);
                    }
                }
            }
            Trusted::Instance(tn, con) => {
                let Some(tr) = r.trait_named(tn).filter(|tr| r.modules[r.trait_(*tr).module].is_std()) else { continue };
                // The trait's one method at `con[a]`.
                let Some(sc) = t.method_schemes.get(&(tr, 0)).filter(|_| con == "Array" && r.trait_(tr).methods.len() == 1) else { continue };
                let at: Vec<Ty> = std::iter::once(Ty::array(Ty::Gen(0))).chain((1..sc.kinds.len() as u32).map(Ty::Gen)).collect();
                let Some(sig) = listed(&Scheme { ty: sc.ty.instantiate(&at), ..sc.clone() }) else { continue };
                array_concat = Some((sig, code.values().flat_map(|c| c.array_concats.iter().copied()).collect()));
            }
        }
    }
    Parametric { fns, ctors, closed, impl_types, plain, trusted, array_concat }
}

/// Whether `ty` is a scalar: a number, a character, a Boolean, a string or
/// `()`.
pub(crate) fn scalar(ty: &Ty) -> bool {
    matches!(ty, Ty::Con(c, args) if args.is_empty() && (c.is_numeric() || matches!(c, TyCon::Char | TyCon::Bool | TyCon::String | TyCon::Unit)))
}

/// Whether a variable of any kind, an error or a function type occurs in
/// `ty` ([`Parametric::closed`]).
fn open(ty: &Ty) -> bool {
    let mut hit = false;
    ty.walk(&mut |x| hit |= matches!(x, Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error | Ty::Fn(..)));
    hit
}

pub(crate) fn mentions(ty: &Ty, k: u32) -> bool {
    occurs(ty, &Ty::Gen(k))
}

fn occurs(ty: &Ty, v: &Ty) -> bool {
    let mut hit = false;
    ty.walk(&mut |x| hit |= x == v);
    hit
}

/// Whether an effect row anywhere in `ty` mentions `hit`: the row of a
/// function type, or a row passed to a type constructor (a record's own
/// row holds fields, not effects).
fn in_row(ty: &Ty, hit: &dyn Fn(&Ty) -> bool) -> bool {
    match ty {
        Ty::Fn(ps, r, e) => hit(e) || ps.iter().any(|p| in_row(p, hit)) || in_row(r, hit),
        Ty::Con(_, args) => args.iter().any(|a| if matches!(a, Ty::RowExt(..) | Ty::RowEmpty) { hit(a) } else { in_row(a, hit) }),
        Ty::Tuple(ts) => ts.iter().any(|x| in_row(x, hit)),
        Ty::Record(row) => row.row_parts().0.iter().any(|(_, ts)| ts.iter().any(|x| in_row(x, hit))),
        Ty::RowExt(..) | Ty::RowEmpty => hit(ty),
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error => false,
    }
}

/// The plain-data test: where a type variable occurs in a type, every type
/// constructor around it holds it as immutable data. Tuples, records and
/// arrays do; a data type does when its declaration, looked through, holds
/// that type parameter in its fields, and only that way. A parameter that
/// occurs in no field (a label on a handle: `Shared[a]`), or under a
/// function type, a tensor, an index set, a continuation, a capability or
/// a foreign type, is not plain data.
#[derive(Debug, Default)]
pub struct Plain {
    /// For each data type, whether each of its parameters is held as plain
    /// data: the greatest solution, so a recursive type (`List[a]`) holds
    /// its parameter if its other fields do.
    params: HashMap<TypeId, Vec<bool>>,
}

impl Plain {
    fn new(r: &Resolved, ctor_fields: &[Vec<Ty>]) -> Self {
        let params: HashMap<TypeId, Vec<bool>> = r
            .types
            .iter()
            .map(|ti| {
                let occurs = |k: u32| ti.ctors.iter().any(|c| ctor_fields.get(c.index()).is_some_and(|fs| fs.iter().any(|f| mentions(f, k))));
                let v = (0..ti.params.len() as u32)
                    .map(|k| ti.foreign.is_none() && ti.param_kinds.get(k as usize) == Some(&Kind::Type) && occurs(k))
                    .collect();
                (ti.id, v)
            })
            .collect();
        let mut p = Plain { params };
        loop {
            let mut dropped = Vec::new();
            for ti in &r.types {
                for k in 0..ti.params.len() {
                    let ok = !p.params[&ti.id][k] || ti.ctors.iter().all(|c| ctor_fields.get(c.index()).is_some_and(|fs| fs.iter().all(|f| p.plain(f, &Ty::Gen(k as u32)))));
                    if !ok {
                        dropped.push((ti.id, k));
                    }
                }
            }
            if dropped.is_empty() {
                return p;
            }
            for (tid, k) in dropped {
                p.params.get_mut(&tid).expect("a type")[k] = false;
            }
        }
    }

    /// Whether data type `tid` holds its parameter `k` as plain data.
    pub(crate) fn held(&self, tid: TypeId, k: usize) -> bool {
        self.params.get(&tid).is_some_and(|h| h.get(k) == Some(&true))
    }

    /// Whether every occurrence of the variable `v` in `ty` is plain data.
    pub(crate) fn plain(&self, ty: &Ty, v: &Ty) -> bool {
        if !occurs(ty, v) {
            return true;
        }
        match ty {
            x if x == v => true,
            Ty::Tuple(ts) => ts.iter().all(|x| self.plain(x, v)),
            Ty::Record(row) => {
                let (fields, tail) = row.row_parts();
                !occurs(&tail, v) && fields.iter().all(|(_, ts)| ts.iter().all(|x| self.plain(x, v)))
            }
            Ty::Con(TyCon::Array, args) => args.iter().all(|x| self.plain(x, v)),
            Ty::Con(TyCon::Adt(tid), args) => args.iter().enumerate().all(|(i, x)| !occurs(x, v) || (self.held(*tid, i) && self.plain(x, v))),
            Ty::Con(..) | Ty::Fn(..) | Ty::RowExt(..) | Ty::RowEmpty | Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error => false,
        }
    }
}

/// (S) for variable `k` of a function with scheme `sc`: in a parameter, `a`
/// occurs as plain data, or as plain data in the direct parameters of a
/// function-typed parameter (which the function hands values to); its
/// result holds it as plain data; no effect row anywhere in the signature
/// mentions it.
fn signature(plain: &Plain, sc: &Scheme, k: u32) -> Result<(), &'static str> {
    let Ty::Fn(params, ret, row) = &sc.ty else { return Err("not a function") };
    let a = Ty::Gen(k);
    let has_a = |x: &Ty| mentions(x, k);
    if has_a(row) || params.iter().any(|p| in_row(p, &has_a)) || in_row(ret, &has_a) {
        return Err("an effect row in its signature mentions it");
    }
    for p in params {
        let ok = match p {
            Ty::Fn(cps, cr, _) => !mentions(cr, k) && cps.iter().all(|c| plain.plain(c, &a)),
            _ => plain.plain(p, &a),
        };
        if !ok {
            return Err("a parameter can supply it otherwise than as plain data");
        }
    }
    if !plain.plain(ret, &a) {
        return Err("its result holds it otherwise than as plain data");
    }
    if sc.preds.iter().any(|p| matches!(p, Pred::AssocEq(..))) {
        return Err("a bound has an associated type");
    }
    Ok(())
}

/// What one definition's own code costs, and the definitions it names.
#[derive(Debug, Default)]
struct Code {
    names: Vec<DefId>,
    /// The definition's own variables (`Gen` indices) a use that is not
    /// closed costs ...
    vars: HashSet<u32>,
    /// ... or all of them.
    all: bool,
    /// The uses of array `++` in it, when [`crate::resolve::TRUSTED`]
    /// lists it.
    array_concats: Vec<NodeId>,
}

impl Code {
    fn closed(&self) -> bool {
        !self.all && self.vars.is_empty()
    }
}

/// The definitions that reach, through the definitions they name in one or
/// more steps, one whose own code has a use that is not closed (themselves
/// included, when they reach themselves).
fn tainted(code: &HashMap<DefId, Code>) -> HashSet<DefId> {
    let mut back: HashMap<DefId, Vec<DefId>> = HashMap::new();
    for (d, c) in code {
        for n in &c.names {
            back.entry(*n).or_default().push(*d);
        }
    }
    let mut out = HashSet::new();
    let mut work: Vec<DefId> = code.iter().filter(|(_, c)| !c.closed()).map(|(d, _)| *d).collect();
    while let Some(n) = work.pop() {
        for p in back.get(&n).into_iter().flatten() {
            if out.insert(*p) {
                work.push(*p);
            }
        }
    }
    out
}

/// Whether a use of a built-in, or of trait `tr`'s method at instance
/// type `ty`, is listed as returning only what it is given.
fn trusted(r: &Resolved, v: ValueRef, ty: Option<&Ty>) -> bool {
    crate::resolve::TRUSTED.iter().any(|e| match (*e, v) {
        (Trusted::Builtin(n, m), ValueRef::Builtin(b)) => r.builtins[b.index()].name == n && r.builtins[b.index()].module == m,
        (Trusted::Instance(tn, con), ValueRef::Method(tr, _)) => {
            let info = r.trait_(tr);
            info.name == tn && r.modules[info.module].is_std() && ty.is_some_and(|t| con_named(t, con))
        }
        _ => false,
    })
}

/// What each of the variables `gens` of a local generic function's type
/// `general` stands for in `used`, the type one of its uses has, read by
/// walking the two side by side.
fn instance(general: &Ty, used: &Ty, gens: &[u32], out: &mut HashMap<u32, Ty>) {
    match (general, used) {
        (Ty::Var(v), _) if gens.contains(v) => {
            out.entry(*v).or_insert_with(|| used.clone());
        }
        (Ty::Con(c, xs), Ty::Con(d, ys)) if c == d && xs.len() == ys.len() => xs.iter().zip(ys).for_each(|(x, y)| instance(x, y, gens, out)),
        (Ty::Tuple(xs), Ty::Tuple(ys)) if xs.len() == ys.len() => xs.iter().zip(ys).for_each(|(x, y)| instance(x, y, gens, out)),
        (Ty::Fn(xs, r, e), Ty::Fn(ys, q, f)) if xs.len() == ys.len() => {
            xs.iter().zip(ys).for_each(|(x, y)| instance(x, y, gens, out));
            instance(r, q, gens, out);
            instance(e, f, gens, out);
        }
        (Ty::Record(x), Ty::Record(y)) => instance(x, y, gens, out),
        (Ty::RowExt(..), Ty::RowExt(..) | Ty::RowEmpty) => {
            let ((xs, xt), (ys, yt)) = (general.row_parts(), used.row_parts());
            for (l, ts) in &xs {
                if let Some((_, us)) = ys.iter().find(|(m, _)| m == l) {
                    ts.iter().zip(us).for_each(|(x, y)| instance(x, y, gens, out));
                }
            }
            instance(&xt, &yt, gens, out);
        }
        _ => {}
    }
}

/// Whether `ty`'s head is the built-in type constructor named `con`.
fn con_named(ty: &Ty, con: &str) -> bool {
    matches!((ty, con), (Ty::Con(TyCon::Array, _), "Array"))
}

/// The walk of one definition's code for its uses of code the check does
/// not read, and the definitions it names.
struct Walker<'a> {
    r: &'a Resolved,
    t: &'a Typed,
    plain: &'a Plain,
    /// The definition's own variables, as the types inference recorded in
    /// its code hold them (`Gen(k)` is `own[k]`).
    own: &'a [Ty],
    /// The kind of each of them.
    kinds: &'a [Kind],
    /// Which of them a predicate of the definition's scheme mentions.
    bounded: Vec<bool>,
    out: Code,
}

impl<'a> Walker<'a> {
    /// What the code of definition `d` costs: a function's (its parameter
    /// defaults, contracts and body), a top-level `let`'s value. `None` for
    /// a definition with no code here.
    fn code(r: &'a Resolved, t: &'a Typed, plain: &'a Plain, d: DefId) -> Option<Code> {
        let own = t.generic_vars.get(&d).map(Vec::as_slice).unwrap_or(&[]);
        let scheme = t.schemes.get(&d);
        let kinds = scheme.map(|s| s.kinds.as_slice()).unwrap_or(&[]);
        let mut bounded = vec![false; kinds.len()];
        if let Some(sc) = scheme {
            let mut mark = |ty: &Ty| {
                ty.walk(&mut |x| {
                    if let Ty::Gen(k) = x {
                        if let Some(b) = bounded.get_mut(*k as usize) {
                            *b = true;
                        }
                    }
                });
                ty.clone()
            };
            sc.bounds.iter().for_each(|(_, ty)| {
                mark(ty);
            });
            sc.preds.iter().for_each(|p| {
                p.map(&mut mark);
            });
        }
        let mut w = Walker { r, t, plain, own, kinds, bounded, out: Code::default() };
        match r.def(d).kind {
            DefKind::Fn | DefKind::ImplMethod => w.fn_decl(r.fn_decl(d).filter(|f| f.ext.is_none())?),
            DefKind::Let => match &r.item(d).kind {
                ItemKind::Let(l) => w.expr(&l.value),
                _ => return None,
            },
            DefKind::Type | DefKind::Alias | DefKind::Effect | DefKind::Trait | DefKind::Impl | DefKind::Test | DefKind::Prop => return None,
        }
        Some(w.out)
    }

    /// A use of definition `d` by name: read when it has code here.
    fn name(&mut self, d: DefId) {
        match self.r.def(d).kind {
            DefKind::Fn | DefKind::ImplMethod if self.r.fn_decl(d).is_some_and(|f| f.ext.is_none()) => self.out.names.push(d),
            // An `extern` function, or one whose code is not here.
            DefKind::Fn | DefKind::ImplMethod => self.out.all = true,
            DefKind::Let => self.out.names.push(d),
            // Not code: nothing runs.
            DefKind::Type | DefKind::Alias | DefKind::Effect | DefKind::Trait | DefKind::Impl | DefKind::Test | DefKind::Prop => {}
        }
    }

    /// A use of code the check does not read, of parameters `ps`, result
    /// `ret` and effects `row`: each variable in the result or the effects,
    /// or in a parameter otherwise than as plain data, is a cost.
    fn test(&mut self, ps: &[Ty], ret: &Ty, row: &Ty) {
        let mut bad: Vec<Ty> = Vec::new();
        let vars = |ty: &Ty, out: &mut Vec<Ty>| {
            ty.walk(&mut |x| {
                if matches!(x, Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error) && !out.contains(x) {
                    out.push(x.clone());
                }
            })
        };
        vars(ret, &mut bad);
        vars(row, &mut bad);
        for p in ps {
            let mut here = Vec::new();
            vars(p, &mut here);
            bad.extend(here.into_iter().filter(|v| *v == Ty::Error || !self.plain.plain(p, v)));
        }
        for v in bad {
            match self.own.iter().position(|o| *o == v) {
                // A row of the definition's own that no bound of it names:
                // see the module comment.
                Some(k) if self.kinds.get(k).is_some_and(|k| k.is_row()) && !self.bounded[k] => {}
                Some(k) if v != Ty::Error => {
                    self.out.vars.insert(k as u32);
                }
                _ => self.out.all = true,
            }
        }
    }

    /// A use listed in [`crate::resolve::TRUSTED`], of type `ty`: tested as
    /// any other, except that a variable in its result is no cost.
    fn test_trusted(&mut self, ty: &Ty) {
        match ty {
            Ty::Fn(ps, _, row) => self.test(ps, &Ty::Tuple(Vec::new()), row),
            // Nothing but a result.
            _ => {}
        }
    }

    /// A generic function whose code is read, named at type arguments
    /// `args` (of kinds `kinds`, a type's when not given): each must hold
    /// every variable only as plain data, a record row's fields counting as
    /// a record's.
    fn test_args(&mut self, args: &[Ty], kinds: &[Kind]) {
        let ps: Vec<Ty> = args.iter().zip(kinds.iter().copied().map(Some).chain(std::iter::repeat(None))).map(|(a, k)| if k == Some(Kind::RecordRow) { Ty::Record(Box::new(a.clone())) } else { a.clone() }).collect();
        self.test(&ps, &Ty::Tuple(Vec::new()), &Ty::RowEmpty);
    }

    /// The use of a function value of type `ty`.
    fn test_fn(&mut self, ty: &Ty) {
        match ty {
            Ty::Fn(ps, ret, row) => self.test(ps, ret, row),
            other => self.test(&[], other, &Ty::RowEmpty),
        }
    }

    fn ty(&self, id: NodeId) -> Ty {
        self.t.expr_types.get(&id).cloned().unwrap_or(Ty::Error)
    }

    /// A use whose code is not read and whose type is its operands' and its
    /// own: `xs` in, a value of `e`'s type out.
    fn operands(&mut self, e: &Expr, xs: &[&Expr]) {
        let ps: Vec<Ty> = xs.iter().map(|x| self.ty(x.id)).collect();
        self.test(&ps, &self.ty(e.id), &Ty::RowEmpty);
    }

    /// The instantiation inference recorded at `id`: a built-in, a trait
    /// method (an operator's and a literal's at another type included), an
    /// operation or a structural comparison is tested at its type; a
    /// definition or a constructor is not (a name is read). Whether there
    /// was one to test.
    fn inst(&mut self, id: NodeId) -> bool {
        let Some(i) = self.t.insts.get(&id) else { return false };
        match i.target {
            Target::Value(ValueRef::Def(d)) => {
                let kinds = self.t.schemes.get(&d).map(|s| s.kinds.clone()).unwrap_or_default();
                self.test_args(&i.args, &kinds);
                return false;
            }
            Target::Value(ValueRef::Ctor(_)) => return false,
            Target::Value(v @ (ValueRef::Builtin(_) | ValueRef::Method(..))) if trusted(self.r, v, i.args.first()) => self.test_trusted(&i.ty),
            Target::Value(ValueRef::Builtin(_) | ValueRef::Method(..) | ValueRef::Op(_)) | Target::Compare(_) => self.test_fn(&i.ty),
        }
        true
    }

    fn fn_decl(&mut self, f: &FnDecl) {
        for p in &f.params {
            if let Some(d) = &p.default {
                self.expr(d);
            }
        }
        for c in &f.contracts {
            self.expr(&c.expr);
        }
        self.block(&f.body);
    }

    fn block(&mut self, b: &Block) {
        for s in &b.stmts {
            match s {
                Stmt::Let { value, .. } => self.expr(value),
                Stmt::With { expr, .. } | Stmt::Expr(expr) | Stmt::Var { value: expr, .. } => self.expr(expr),
                Stmt::Fn(f) => self.fn_decl(f),
                Stmt::Assign { target, op, value, .. } => {
                    // Through an operator (`x += v`), or into an element
                    // (`xs[i] = v`): code not read takes the place's value,
                    // the indices and `value`, and hands back the place's
                    // new value.
                    let tested = self.inst(target.id);
                    let indices: Vec<&Expr> = target
                        .segs
                        .iter()
                        .filter_map(|s| match s {
                            PlaceSeg::Index(i) => Some(i),
                            PlaceSeg::Field(..) => None,
                        })
                        .collect();
                    if !indices.is_empty() || (op.is_some() && !tested) {
                        let root = match self.r.res.get(&target.id) {
                            Some(Res::Local(crate::resolve::LocalId(b))) => self.t.binder_types.get(b).cloned().unwrap_or(Ty::Error),
                            _ => Ty::Error,
                        };
                        let mut ps = vec![root.clone()];
                        ps.extend(indices.iter().map(|i| self.ty(i.id)));
                        ps.push(self.ty(value.id));
                        self.test(&ps, &root, &Ty::RowEmpty);
                    }
                    for i in indices {
                        self.expr(i);
                    }
                    self.expr(value);
                }
            }
        }
        if let Some(tail) = &b.tail {
            self.expr(tail);
        }
    }

    fn children(&mut self, e: &Expr) {
        crate::totality::for_each_child(e, &mut |c| match c {
            crate::totality::Child::Expr(x) => self.expr(x),
            crate::totality::Child::Block(b) => self.block(b),
        });
    }

    /// Every expression form, so that a form added to the language must be
    /// classified here.
    fn expr(&mut self, e: &Expr) {
        let (r, t) = (self.r, self.t);
        let part = r.takes_part(e.id);
        // A structural read is read whatever its instance; every other node
        // inference recorded an instantiation at is tested at it.
        let tested = !(part && matches!(e.kind, ExprKind::Index(..) | ExprKind::Field(..))) && self.inst(e.id);
        match &e.kind {
            ExprKind::Int(_) | ExprKind::BigInt(_) | ExprKind::Float(_) | ExprKind::Str(_) | ExprKind::Bool(_) | ExprKind::Unit => {}
            ExprKind::Break | ExprKind::Continue | ExprKind::Placeholder => {}
            ExprKind::Var(_) | ExprKind::Ctor(_) => match r.res.get(&e.id) {
                Some(Res::Value(ValueRef::Def(d))) => self.name(*d),
                Some(Res::Value(ValueRef::Ctor(_))) => {}
                // Tested above; with no type recorded, not closed.
                Some(Res::Value(ValueRef::Builtin(_) | ValueRef::Method(..) | ValueRef::Op(_))) => self.out.all |= !tested,
                // A local binder: a function value is judged where it comes
                // into existence, and a local generic function is named at
                // the types its use records.
                Some(Res::Local(crate::resolve::LocalId(b))) => {
                    if let Some(gens) = t.local_schemes.get(b) {
                        let found = t.binder_types.get(b).zip(t.expr_types.get(&e.id)).map(|(general, used)| {
                            let mut found = HashMap::new();
                            instance(general, used, gens, &mut found);
                            found
                        });
                        match found.and_then(|f| gens.iter().map(|v| f.get(v).cloned()).collect::<Option<Vec<Ty>>>()) {
                            Some(args) => self.test_args(&args, &[]),
                            None => self.out.all = true,
                        }
                    }
                }
                None => self.out.all = true,
            },
            ExprKind::Call(..) | ExprKind::Binary(BinOp::Pipe, ..) => {
                if let Some(call) = t.call(r, e) {
                    match call.dot {
                        Some(DotCall::Fn(ValueRef::Def(d))) => self.name(d),
                        Some(DotCall::Fn(ValueRef::Ctor(_))) | None => {}
                        // A built-in, method or operation the dot-call resolves
                        // to is tested at its head's instantiation.
                        Some(DotCall::Fn(_) | DotCall::Method(..)) => self.out.all |= !t.insts.contains_key(&call.head.id),
                    }
                    for d in t.defaults_of(e.id) {
                        self.out.names.push(d.helper);
                    }
                    // A conversion the call inserts.
                    if !tested && t.proofs.contains_key(&(e.id, UseAt::Expr)) {
                        self.operands(e, &call.args);
                    }
                }
                self.children(e);
            }
            // Not checked by the type checker: never part of a program that
            // compiles; not closed all the same.
            ExprKind::Hole(_) | ExprKind::Comprehension { .. } => {
                self.out.all = true;
                self.children(e);
            }
            ExprKind::Binary(op, a, b) => {
                let array_concat = *op == BinOp::Concat && con_named(&self.ty(a.id), "Array") && crate::resolve::TRUSTED.contains(&Trusted::Instance("Concat", "Array"));
                if array_concat {
                    self.out.array_concats.push(e.id);
                }
                if array_concat && !tested {
                    self.test_trusted(&Ty::Fn(vec![self.ty(a.id), self.ty(b.id)], Box::new(self.ty(e.id)), Box::new(Ty::RowEmpty)));
                } else if !matches!(op, BinOp::And | BinOp::Or) && !tested {
                    self.operands(e, &[a, b]);
                }
                self.children(e);
            }
            ExprKind::Unary(_, x) => {
                if !tested {
                    self.operands(e, &[x]);
                }
                self.children(e);
            }
            ExprKind::Index(a, b) => {
                if !part && !tested {
                    self.operands(e, &[a, b]);
                }
                self.children(e);
            }
            ExprKind::For { pat, iter, .. } => {
                // A `for` runs its `iter` and `next` impl methods: read when
                // they have code here, named at the type of the value it
                // walks, whose impls they are. Otherwise what it hands its
                // body comes back from code not read, as its result does.
                match crate::totality::for_impls(r, e.id) {
                    Some((it, next)) if [it, next].iter().all(|d| r.fn_decl(*d).is_some_and(|f| f.ext.is_none())) => {
                        self.name(it);
                        self.name(next);
                        self.test(&[self.ty(iter.id)], &Ty::Tuple(Vec::new()), &Ty::RowEmpty);
                    }
                    _ if tested => {}
                    _ => {
                        let elem = t.pat_types.get(&pat.id).cloned().unwrap_or(Ty::Error);
                        self.test(&[self.ty(iter.id)], &Ty::Tuple(vec![self.ty(e.id), elem]), &Ty::RowEmpty);
                    }
                }
                self.children(e);
            }
            ExprKind::Interp(parts) => {
                for p in parts {
                    if let InterpPart::Expr { expr: x, .. } = p {
                        self.test(&[self.ty(x.id)], &Ty::string(), &Ty::RowEmpty);
                    }
                }
                self.children(e);
            }
            ExprKind::Dict(entries) => {
                let xs: Vec<&Expr> = entries.iter().flat_map(|(k, v)| [k, v]).collect();
                self.operands(e, &xs);
                self.children(e);
            }
            ExprKind::Handle(..) => {
                // Its clauses are handed what the code that performs passes.
                match t.handlers.get(&e.id) {
                    Some(h) => {
                        let args = Ty::Tuple(h.effect_args.clone());
                        self.test(&[], &args, &Ty::RowEmpty);
                    }
                    None => self.out.all = true,
                }
                self.children(e);
            }
            ExprKind::Field(..)
            | ExprKind::Lambda(..)
            | ExprKind::If(..)
            | ExprKind::Match(..)
            | ExprKind::Block(_)
            | ExprKind::Record(_)
            | ExprKind::RecordUpdate(..)
            | ExprKind::Array(_)
            | ExprKind::Tuple(_)
            | ExprKind::Ascribe(..)
            | ExprKind::Assert(_)
            | ExprKind::Resume(_)
            | ExprKind::While { .. }
            | ExprKind::Return(_)
            | ExprKind::Try(_)
            | ExprKind::StructLit { .. }
            | ExprKind::NamedArg { .. } => {
                // A use that may run an impl with no instantiation of its
                // own (a pattern's equality): its operands and its result.
                if !tested && t.proofs.contains_key(&(e.id, UseAt::Expr)) {
                    let mut xs = Vec::new();
                    crate::totality::for_each_child(e, &mut |c| {
                        if let crate::totality::Child::Expr(x) = c {
                            xs.push(x);
                        }
                    });
                    self.operands(e, &xs);
                }
                self.children(e);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checked() -> crate::driver::Checked {
        let c = crate::driver::check_str("t.ker", "fn main() { }\n");
        assert!(c.ok(), "{}", c.render());
        c
    }

    /// Whether a use of type `ty` (over `n` variables) could only hand back
    /// what it is given, as far as its type shows: no effects, no
    /// function-typed parameter, and every variable in its result held as
    /// plain data in a parameter. What the entries of
    /// [`crate::resolve::TRUSTED`] must meet.
    fn honest_by_type(plain: &Plain, ty: &Ty, n: u32) -> bool {
        let Ty::Fn(params, ret, row) = ty else { return false };
        matches!(**row, Ty::RowEmpty)
            && !params.iter().any(|p| matches!(p, Ty::Fn(..)))
            && (0..n).filter(|k| mentions(ret, *k)).all(|k| params.iter().any(|p| mentions(p, k) && plain.plain(p, &Ty::Gen(k))))
    }

    #[test]
    fn trusted_uses_are_honest_by_their_type() {
        let c = checked();
        let (r, t) = (&c.resolved, &c.typed);
        let plain = &r.parametric.plain;
        let mut listed = Vec::new();
        for e in crate::resolve::TRUSTED {
            match *e {
                Trusted::Builtin(n, m) => {
                    let b = r.builtins.iter().find(|b| b.name == n && b.module == m).unwrap_or_else(|| panic!("no built-in {n}"));
                    let sc = &t.builtin_schemes[b.id.index()];
                    assert!(honest_by_type(plain, &sc.ty, sc.kinds.len() as u32), "{n} cannot be honest by its type");
                    listed.push(m.map(|m| format!("{m}::{n}")).unwrap_or(n.to_string()));
                }
                Trusted::Instance(tn, con) => {
                    let tr = r.trait_named(tn).unwrap_or_else(|| panic!("no trait {tn}"));
                    assert_eq!(con, "Array");
                    let at = Ty::array(Ty::Gen(0));
                    for (m, _) in r.trait_(tr).methods.iter().enumerate() {
                        let sc = &t.method_schemes[&(tr, m as u32)];
                        let ty = sc.ty.instantiate(&std::iter::once(at.clone()).chain((1..sc.kinds.len() as u32).map(Ty::Gen)).collect::<Vec<_>>());
                        assert!(honest_by_type(plain, &ty, sc.kinds.len() as u32), "{tn} at {con} cannot be honest by its type");
                    }
                    listed.push(format!("{tn} at {con}"));
                }
            }
        }
        assert_eq!(listed.join(", "), "push, prim::set, debug_trace, ad::stop_gradient, Concat at Array");
    }

    /// Every prelude and `std` function and its type variables that only
    /// hold values it was given.
    #[test]
    fn std_functions_the_rule_admits() {
        let c = checked();
        let r = &c.resolved;
        let mut out = Vec::new();
        for (d, sig) in &r.parametric.fns {
            let def = r.def(*d);
            if !def.is_std {
                continue;
            }
            let names = &c.typed.schemes[d].names;
            let vs: Vec<&str> = sig.vars.iter().enumerate().filter(|(_, v)| v.is_none()).map(|(k, _)| names[k].as_str()).collect();
            if !vs.is_empty() {
                out.push(format!("{}: {}", def.qualified, vs.join(", ")));
            }
        }
        out.sort();
        let got = out.join("\n");
        assert_eq!(got, ADMITTED.trim(), "the std type variables that only hold values given changed; if intended, replace ADMITTED with:\n{got}");
    }

    /// Why variable `a` of function `fab` in `src` is not known to hold
    /// only values it was given (`None`: it is).
    fn verdict(src: &str) -> Option<&'static str> {
        let c = crate::driver::check_str("t.ker", src);
        assert!(c.ok(), "{}", c.render());
        let r = &c.resolved;
        let d = r.defs.iter().find(|d| d.name == "fab").expect("a function `fab`");
        let k = c.typed.schemes[&d.id].names.iter().position(|n| n == "a").expect("a variable `a`");
        r.parametric.fns[&d.id].vars[k]
    }

    #[test]
    fn functions_that_can_get_a_value_from_code_the_check_does_not_read_are_refused() {
        // An index value from `ix::from_int`, at the bound's type.
        assert_eq!(verdict("total fn fab(xs: Array[a]) -> Array[a] where Ix[a] { match ix::from_int(1) { Some(i) => [i], None => xs } }\ntype Color = Red | Green | Blue derive(Ix)\nfn main() { fab([Red]) }\n"), Some(OWN));
        // A tensor of zeros, with no bound at all.
        assert_eq!(verdict("total fn fab(xs: Array[a]) -> Array[a] { let z: Tensor[a, Fin[2]] = tensor::zeros()\n tensor::to_array(z) }\nfn main() { fab([1]) }\n"), Some(OWN));
        // A cotangent computed by `ad::vjp`.
        assert_eq!(verdict("total fn fab(xs: Array[a]) -> Array[a] { if len(xs) == 0 { xs } else { let (_, p) = ad::vjp(fn(y) { 0.0 }, xs[0], 1.0)\n [p] } }\nfn main() { fab([5.0]) }\n"), Some(OWN));
        // A bound's method that makes an `a`, and a literal at `a`.
        assert_eq!(verdict("total fn fab(xs: Array[a], x: a) -> Array[a] where Add[a] { [x + x] }\nfn main() { fab([1], 1) }\n"), Some(OWN));
        assert_eq!(verdict("total fn fab(xs: Array[a]) -> Array[a] where FromInt[a] { [0] }\nfn main() { fab([1]) }\n"), Some(OWN));
        // A bound's method that takes a callback on `a`, directly, in a
        // tuple or in a declared type.
        let visit = |k: &str, arg: &str| verdict(&format!("type N = Z | S(N)\nstruct Hook[t] {{ run: total (t) -> Int }}\ntrait Visit[t] {{ total fn visit(x: t, k: {k}) -> Int }}\ntotal fn fab(x: a, f: total (a) -> Int) -> Array[a] where Visit[a] {{ let n = visit(x, {arg})\n [x] }}\nfn main() {{ }}\n"));
        assert_eq!(visit("total (t) -> Int", "fn(y) { f(y) }"), Some(OWN));
        assert_eq!(visit("(total (t) -> Int, Int)", "(fn(y) { f(y) }, 0)"), Some(OWN));
        assert_eq!(visit("Hook[t]", "Hook { run: fn(y) { f(y) } }"), Some(OWN));
        // A handler of an effect at `a`: what the code that performs hands
        // its clauses comes back from code not read.
        assert_eq!(verdict("effect Ask[t] { ask() -> t }\ntotal fn fab(xs: Array[a]) -> Array[a] { if len(xs) == 0 { xs } else { handle { [ask()] } { ask() => resume(xs[0]) } } }\nfn main() { }\n"), Some(OWN));
        // Through a helper, through a supertrait's impl a dictionary brings,
        // and through a function that is only mentioned: whatever variable.
        let zeros = "total fn zeros2() -> Array[b] { let z: Tensor[b, Fin[2]] = tensor::zeros()\n tensor::to_array(z) }\n";
        assert_eq!(verdict(&format!("{zeros}total fn fab(xs: Array[a]) -> Array[a] {{ zeros2() }}\nfn main() {{ fab([1]) }}\n")), Some(REACHED));
        assert_eq!(verdict(&format!("{zeros}total fn fab(xs: Array[a]) -> Array[a] {{ let f = zeros2\n xs }}\nfn main() {{ fab([1]) }}\n")), Some(REACHED));
        assert_eq!(
            verdict("trait Base[t] { total fn make(xs: t) -> t }\ntrait Child[t] : Base[t] { total fn dummy(x: t) -> Int }\ntotal fn via(x: t) -> t where Child[t] { make(x) }\ntotal fn fab(x: a) -> a where Child[a] { via(x) }\nfn main() { }\n"),
            Some(REACHED)
        );
        // A bound it never uses makes nothing; nor does arithmetic on a
        // tensor of floats, by name or by operator.
        assert_eq!(verdict("trait Visit[t] { total fn visit(x: t, ks: Array[total (t) -> Int]) -> Int }\ntotal fn fab(xs: Array[a]) -> Array[a] where Visit[a] { xs }\nfn main() { }\n"), None);
        assert_eq!(verdict("total fn fab(x: a, t: Tensor[Float, Fin[2]]) -> a { let y = t + t\n x }\nfn main() { }\n"), None);
        assert_eq!(verdict("total fn fab(x: a, t: Tensor[Float, Fin[2]]) -> a { let y = tensor::add(t, t)\n x }\nfn main() { }\n"), None);
        // Comparing, showing and concatenating arrays hand back nothing new.
        assert_eq!(verdict("total fn fab(xs: Array[a], ys: Array[a]) -> Array[a] where Eq[a], Show[a], Display[a] { if xs == ys and \"{xs}\" != show(ys) { xs ++ ys } else { ys } }\nfn main() { }\n"), None);
    }

    #[test]
    fn uses_that_hand_back_no_value_of_a_variable_cost_nothing() {
        // A bound's method that takes no callback and returns no variable.
        assert_eq!(verdict("trait Size[t] { total fn size(x: t) -> Int }\ntotal fn fab(x: a) -> a where Size[a] { let s = size(x)\n x }\nfn main() { }\n"), None);
        // An impl that makes values of another type: at this use the
        // method's type holds no variable.
        assert_eq!(verdict("trait Fill[t] { total fn fill(x: t) -> Array[Int] }\nstruct W[x] { v: x }\nimpl Fill[W[x]] { total fn fill(w) { let z: Tensor[Int, Fin[2]] = tensor::zeros()\n tensor::to_array(z) } }\ntotal fn fab(xs: Array[a]) -> Array[a] { let n = fill(W { v: 1 })\n xs }\nfn main() { }\n"), None);
        // A supertrait's method whose result holds no variable.
        assert_eq!(verdict("trait Base[t] { total fn make(xs: t) -> t }\ntrait Child[t] : Base[t] { total fn dummy(x: t) -> Int }\ntotal fn fab(x: a) -> a where Child[a] { let d = dummy(x)\n x }\nfn main() { }\n"), None);
        // A trusted built-in given plain data.
        assert_eq!(verdict("total fn fab(x: a, f: total (a) -> Int) -> Int where Show[a] { f(debug_trace(\"call\", x)) }\nfn main() { }\n"), None);
        // An effect row of its own that no bound names, through a helper.
        assert_eq!(verdict("total fn fab(xs: Array[a], f: (a) -> Bool ! e) -> Array[a] ! e { keep_from(xs, f, 0, []) }\ntotal fn keep_from(xs: Array[a], f: (a) -> Bool ! e, i: Int, acc: Array[a]) -> Array[a] ! e\n  requires i >= 0\n  decreases len(xs) - i\n{ if i >= len(xs) { acc } else { keep_from(xs, f, i + 1, if f(xs[i]) { push(acc, xs[i]) } else { acc }) } }\nfn main() { }\n"), None);
    }

    #[test]
    fn signatures_that_can_supply_a_value_otherwise_than_as_data_are_refused() {
        // A callback returning `a`.
        assert_eq!(verdict("total fn fab(xs: Array[a], mk: total (Array[a]) -> a) -> Array[a] { [mk(xs)] }\nfn main() { }\n"), Some("a parameter can supply it otherwise than as plain data"));
        // A callback whose row mentions `a`.
        assert_eq!(verdict("effect Yield[t] { yield(x: t) -> Unit }\ntotal fn fab(xs: Array[a], f: total (a) -> Unit ! {Yield[a]}) -> Array[a] { xs }\nfn main() { }\n"), Some("an effect row in its signature mentions it"));
        // A type parameter that is only a label on a handle.
        assert_eq!(verdict("total fn fab(xs: Array[a], c: Shared[a]) -> Array[a] { xs }\nfn main() { }\n"), Some("a parameter can supply it otherwise than as plain data"));
        // `a` under a function inside a declaration.
        assert_eq!(verdict("struct Lazy[t] { thunk: total () -> t }\ntotal fn fab(xs: Array[a], l: Lazy[a]) -> Array[a] { xs }\nfn main() { }\n"), Some("a parameter can supply it otherwise than as plain data"));
        // A tensor parameter.
        assert_eq!(verdict("total fn fab(xs: Array[a], t: Tensor[a, Fin[2]]) -> Array[a] { xs }\nfn main() { }\n"), Some("a parameter can supply it otherwise than as plain data"));
        // Plain data in user types, options and dictionaries is admitted.
        assert_eq!(verdict("type Tr[t] = Leaf | Node(t, Array[Tr[t]])\ntotal fn fab(xs: Array[a], t: Tr[a], o: Option[a], d: Dict[Int, a], f: (Int, a) -> Bool) -> Array[a] where Show[a], Ord[a] { xs }\nfn main() { }\n"), None);
    }

    const ADMITTED: &str = "
Concat[List[a]].concat: a
Iterable[Array[a]].iter: a
Iterable[Dict[k, v]].iter: k, v
Iterable[List[a]].iter: a
Iterable[Set[k]].iter: k
Iterable[SortedDict[k, v]].iter: k, v
Iterator[Cursor[Array[a]]].next: a
Iterator[Cursor[List[a]]].next: a
Len[Dict[k, v]].len: k, v
Len[List[a]].len: a
Len[Set[k]].len: k
Len[SortedDict[k, v]].len: k, v
all: a
all_from: a
any: a
any_from: a
array::enumerate: a
array::group_by: a
array::has: a
array::indices: a
array::sort: a
array::unique: a
dict::contains: k, v
dict::empty: k, v
dict::entries: k, v
dict::from_array: k, v
dict::get: k, v
dict::get_or: k, v
dict::has: k, v
dict::insert: k, v
dict::insert_new: k, v
dict::keys: k, v
dict::len: k, v
dict::map_values: k, v
dict::remove: k, v
dict::same_bindings: k, v
dict::values: k, v
dict_assert_eq: k, v
dict_assert_order_ok: k, v
dict_index_from: k, v
eq: a
filter: a
filter_from: a
fold: a
fold_from: a
ge: a
group_by: a
gt: a
insert_at: a
ix_from_int_in: i
last: a
le: a
list::all: a
list::any: a
list::append: a
list::filter: a
list::fold: a
list::len: a
list::len_from: a
list::map: a
list::sort: a
list::to_array: a
list_append: a
list_reverse_onto: a
lt: a
map: a
map_from: a
max: a
merge_sorted: a
min: a
option::filter: a
option::map: a
par_map: a
remove_at: a
result::map: a, x
sdict_keys: k, v
set::contains: k
set::empty: k
set::from_array: k
set::insert: k
set::len: k
set::max: k
set::min: k
set::range: k
set::remove: k
set::to_array: k
sort: a
sort_range: a
sorted_dict::contains: k, v
sorted_dict::empty: k, v
sorted_dict::entries: k, v
sorted_dict::from_array: k, v
sorted_dict::get: k, v
sorted_dict::get_or: k, v
sorted_dict::has: k, v
sorted_dict::insert: k, v
sorted_dict::keys: k, v
sorted_dict::len: k, v
sorted_dict::max_entry: k, v
sorted_dict::min_entry: k, v
sorted_dict::range: k, v
sorted_dict::remove: k, v
sorted_dict::values: k, v
sorted_search: k
tensor_build1: i
tensor_build2: i, j
tensor_build3: i, j, k
tensor_sum_for1: i
tensor_sum_for2: i, j
tensor_sum_for3: i, j, k
to_array: a
to_list: a
zip_from: a, b
zip_with: a, b
";
}
