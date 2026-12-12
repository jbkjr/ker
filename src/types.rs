//! Types, rows and unification (Hindley–Milner with Leijen-style
//! scoped-label rows shared by records and effects).

use std::collections::{HashMap, HashSet};

use crate::diag::TypeDesc;
use crate::ids::{EffectId, TraitId, TypeId};
use crate::resolve::Resolved;

/// The three kinds of v0.2 (PLAN_V1 §1.4.3): ordinary types, record rows
/// (labels are field names) and effect rows (labels are effects).
/// Capability instances (`ReadDir@s`) are skolem `Type`s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Type,
    RecordRow,
    EffectRow,
}

impl Kind {
    pub fn is_row(self) -> bool {
        match self {
            Kind::Type => false,
            Kind::RecordRow | Kind::EffectRow => true,
        }
    }

    /// How the kind reads in a message.
    pub fn describe(self) -> &'static str {
        match self {
            Kind::Type => "a type",
            Kind::RecordRow => "a record row",
            Kind::EffectRow => "an effect row",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TyCon {
    /// `Int` (the same type as `I64`).
    Int,
    /// `Float` (the same type as `F64`).
    Float,
    /// Fixed-width scalars (ordinary `Kind::Type` types; `Int` is `I64`).
    I8,
    I16,
    I32,
    F32,
    U8,
    U16,
    U32,
    U64,
    Char,
    Bytes,
    /// The empty type: the result of abortive (`-> Never`) operations and `return`.
    Never,
    Bool,
    String,
    Unit,
    Array,
    Adt(TypeId),
    /// A first-class continuation (`resume` used as a value). The single
    /// argument is its function type `(T[, S]) -> R ! row`. Never `Send`.
    Cont,
    /// The handle `h` of a named handler `handle ... as h` for effect `E`:
    /// arguments are the effect's type arguments followed by the skolem
    /// instance `s`. Shown as `E@s`.
    Cap(EffectId),
    /// v0.8 `Tensor[t, s]`: a pure value tensor with element type `t` (one
    /// of the seven dtypes) and index-set shape `s` (an index set, a flat
    /// tuple of index sets, or `()` for a scalar tensor).
    Tensor,
    /// v0.8 `Fin[n]`: the static index set `{0, ..., n - 1}` (an `Int` at
    /// run time).
    Fin(u64),
    /// v0.8: a runtime index set opened by `with x <- tensor::sized(...)`
    /// (argument: its skolem). An `Int` at run time; it cannot escape the
    /// `with` block.
    DynFin,
    /// v0.8 storage dtypes (scalars are carried at `F32` precision).
    BF16,
    F16,
}

impl TyCon {
    /// The numeric scalars: `Int`/`I64`, `Float`/`F64` and the fixed-width
    /// `I8`, `I16`, `I32`, `U8`, `U16`, `U32`, `U64`, `F32`.
    pub fn is_numeric(&self) -> bool {
        self.is_integer() || self.is_float()
    }

    pub fn is_integer(&self) -> bool {
        matches!(self, TyCon::Int | TyCon::I8 | TyCon::I16 | TyCon::I32 | TyCon::U8 | TyCon::U16 | TyCon::U32 | TyCon::U64)
    }

    pub fn is_unsigned(&self) -> bool {
        matches!(self, TyCon::U8 | TyCon::U16 | TyCon::U32 | TyCon::U64)
    }

    pub fn is_float(&self) -> bool {
        matches!(self, TyCon::Float | TyCon::F32)
    }

    /// v0.8 index sets with a static size (`Fin[n]`) or a runtime one.
    pub fn is_index_set(&self) -> bool {
        matches!(self, TyCon::Fin(_) | TyCon::DynFin)
    }

    /// Fixed-width scalars other than `Int` and `Float` (they type-check in
    /// v0.2a; running them lands with the Wave 3 back ends).
    pub fn is_sized_scalar(&self) -> bool {
        self.is_numeric() && !matches!(self, TyCon::Int | TyCon::Float)
    }
}

impl crate::resolve::BuiltinType {
    /// The type constructor of a built-in type.
    pub fn tycon(self) -> TyCon {
        use crate::resolve::BuiltinType as B;
        match self {
            B::Int => TyCon::Int,
            B::Float => TyCon::Float,
            B::Bool => TyCon::Bool,
            B::String => TyCon::String,
            B::Unit => TyCon::Unit,
            B::Array => TyCon::Array,
            B::I8 => TyCon::I8,
            B::I16 => TyCon::I16,
            B::I32 => TyCon::I32,
            B::U16 => TyCon::U16,
            B::U32 => TyCon::U32,
            B::U64 => TyCon::U64,
            B::F32 => TyCon::F32,
            B::U8 => TyCon::U8,
            B::Char => TyCon::Char,
            B::Bytes => TyCon::Bytes,
            B::Never => TyCon::Never,
            B::Tensor => TyCon::Tensor,
            B::Fin => TyCon::Fin(0),
            B::BF16 => TyCon::BF16,
            B::F16 => TyCon::F16,
        }
    }
}

/// Internal name of the hidden may-diverge effect (`Div` is accepted as a
/// legacy spelling in source rows).
pub const DIVERGE: &str = "Diverge";

/// Wave 6A (F2): the hidden row label of code that calls a certified
/// `trusted pure` wrapper which trust.ker does not certify
/// `thread_safe = true`. Like `Diverge` it never has to be written: a named
/// function, a test or a constant absorbs it (a named function's scheme
/// gains it), so single-threaded callers are unaffected. It is not an
/// identifier, so source can't name it, and no effect carries it, so it has
/// no runtime presence (its mask evidence is dropped). Every function type
/// that crosses a thread (`par_map`'s `f`, `isolate::run`, `task::spawn`)
/// has a closed row without it, so a non-thread-safe wrapper reaching one
/// by any route (a variable, a field, a parameter) is a type error,
/// reported as `E_FOREIGN_NOT_THREAD_SAFE`.
pub const FOREIGN_UNSYNC: &str = "Foreign~unsync";

/// Row label of an instanced effect `E@s`: the effect's label followed by
/// `@`; its arguments are the effect's type arguments plus the instance.
pub fn instanced_label(label: &str) -> String {
    format!("{}@", label)
}

/// The effect label without an instance marker, and whether it had one.
pub fn label_base(label: &str) -> (&str, bool) {
    match label.strip_suffix('@') {
        Some(b) => (b, true),
        None => (label, false),
    }
}

/// The display name of an effect row label: the effect's name without the
/// instance marker (`@`) or the uniqueness suffix (`#n`) that a label gets
/// when its name collides with another effect's (an entry-module `Throw`
/// next to std's `Throw`).
pub fn label_name(label: &str) -> &str {
    let b = label_base(label).0;
    b.split('#').next().unwrap_or(b)
}

/// A row label as written in messages and descriptions: [`label_name`]
/// plus the instance marker, if any.
pub fn label_shown(label: &str) -> String {
    let (_, inst) = label_base(label);
    if inst {
        format!("{}@", label_name(label))
    } else {
        label_name(label).to_string()
    }
}

/// The full identity of an effect label, as effect-elaboration evidence
/// (`Mask[L]` / `Dup[L]`, PLAN_V1 §1.2): the effect itself (never its
/// name, which another module's effect may share), its type arguments
/// (`Throw[Int]` and `Throw[String]` are distinct labels) and, for a named
/// handler's capability `E@s`, the scoped instance `s`.
#[derive(Clone, Debug, PartialEq)]
pub struct EffectLabel {
    pub effect: EffectId,
    pub args: Vec<Ty>,
    pub instance: Option<Ty>,
}

/// A kind-general predicate (bound) on a type or row: trait constraints
/// plus the built-in `OneShot[e]`, `ThreadSafe[e]` (effect rows) and
/// `Send[a]`, `Data[a]` (types).
#[derive(Clone, Debug, PartialEq)]
pub enum Pred {
    Trait(TraitId, Ty),
    /// `Iterable[c, Item = Int]` (associated types land in v0.2b).
    AssocEq(TraitId, Ty, String, Ty),
    OneShot(Ty),
    ThreadSafe(Ty),
    Send(Ty),
    Data(Ty),
}

impl Pred {
    pub fn subject(&self) -> &Ty {
        match self {
            Pred::Trait(_, t) | Pred::AssocEq(_, t, _, _) | Pred::OneShot(t) | Pred::ThreadSafe(t) | Pred::Send(t) | Pred::Data(t) => t,
        }
    }

    pub fn map(&self, f: &mut impl FnMut(&Ty) -> Ty) -> Pred {
        match self {
            Pred::Trait(tr, t) => Pred::Trait(*tr, f(t)),
            Pred::AssocEq(tr, t, n, x) => Pred::AssocEq(*tr, f(t), n.clone(), f(x)),
            Pred::OneShot(t) => Pred::OneShot(f(t)),
            Pred::ThreadSafe(t) => Pred::ThreadSafe(f(t)),
            Pred::Send(t) => Pred::Send(f(t)),
            Pred::Data(t) => Pred::Data(f(t)),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Pred::Trait(..) => "trait",
            Pred::AssocEq(..) => "associated type",
            Pred::OneShot(_) => "OneShot",
            Pred::ThreadSafe(_) => "ThreadSafe",
            Pred::Send(_) => "Send",
            Pred::Data(_) => "Data",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Ty {
    /// Unification variable.
    Var(u32),
    /// Rigid (skolem) variable from an annotation, impl head or handler clause.
    Rigid(u32),
    /// Quantified variable inside a [`Scheme`].
    Gen(u32),
    Con(TyCon, Vec<Ty>),
    /// Parameters, result, effect row.
    Fn(Vec<Ty>, Box<Ty>, Box<Ty>),
    Tuple(Vec<Ty>),
    /// Record over a row whose labels are field names (one argument each).
    Record(Box<Ty>),
    RowEmpty,
    /// `{label[args] | rest}`. Effect labels carry the effect's type
    /// arguments; record labels carry exactly one field type.
    RowExt(String, Vec<Ty>, Box<Ty>),
    /// Already reported; unifies with anything.
    Error,
}

impl Ty {
    pub fn int() -> Ty {
        Ty::Con(TyCon::Int, vec![])
    }
    pub fn float() -> Ty {
        Ty::Con(TyCon::Float, vec![])
    }
    pub fn bool() -> Ty {
        Ty::Con(TyCon::Bool, vec![])
    }
    pub fn string() -> Ty {
        Ty::Con(TyCon::String, vec![])
    }
    pub fn unit() -> Ty {
        Ty::Con(TyCon::Unit, vec![])
    }
    pub fn array(t: Ty) -> Ty {
        Ty::Con(TyCon::Array, vec![t])
    }

    pub fn row(labels: Vec<(String, Vec<Ty>)>, tail: Ty) -> Ty {
        labels.into_iter().rev().fold(tail, |acc, (l, a)| Ty::RowExt(l, a, Box::new(acc)))
    }

    /// Replace `Gen(i)` with `args[i]`.
    pub fn instantiate(&self, args: &[Ty]) -> Ty {
        match self {
            Ty::Gen(i) => args.get(*i as usize).cloned().unwrap_or(Ty::Error),
            Ty::Var(_) | Ty::Rigid(_) | Ty::RowEmpty | Ty::Error => self.clone(),
            Ty::Con(c, a) => Ty::Con(*c, a.iter().map(|t| t.instantiate(args)).collect()),
            Ty::Fn(p, r, e) => Ty::Fn(p.iter().map(|t| t.instantiate(args)).collect(), Box::new(r.instantiate(args)), Box::new(e.instantiate(args))),
            Ty::Tuple(a) => Ty::Tuple(a.iter().map(|t| t.instantiate(args)).collect()),
            Ty::Record(r) => Ty::Record(Box::new(r.instantiate(args))),
            Ty::RowExt(l, a, r) => Ty::RowExt(l.clone(), a.iter().map(|t| t.instantiate(args)).collect(), Box::new(r.instantiate(args))),
        }
    }

    /// Generic substitution over variables.
    pub fn map_vars(&self, f: &mut impl FnMut(&Ty) -> Option<Ty>) -> Ty {
        if let Some(t) = f(self) {
            return t;
        }
        match self {
            Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => self.clone(),
            Ty::Con(c, a) => Ty::Con(*c, a.iter().map(|t| t.map_vars(f)).collect()),
            Ty::Fn(p, r, e) => Ty::Fn(p.iter().map(|t| t.map_vars(f)).collect(), Box::new(r.map_vars(f)), Box::new(e.map_vars(f))),
            Ty::Tuple(a) => Ty::Tuple(a.iter().map(|t| t.map_vars(f)).collect()),
            Ty::Record(r) => Ty::Record(Box::new(r.map_vars(f))),
            Ty::RowExt(l, a, r) => Ty::RowExt(l.clone(), a.iter().map(|t| t.map_vars(f)).collect(), Box::new(r.map_vars(f))),
        }
    }

    pub fn walk(&self, f: &mut impl FnMut(&Ty)) {
        f(self);
        match self {
            Ty::Con(_, a) | Ty::Tuple(a) => a.iter().for_each(|t| t.walk(f)),
            Ty::Fn(p, r, e) => {
                p.iter().for_each(|t| t.walk(f));
                r.walk(f);
                e.walk(f);
            }
            Ty::Record(r) => r.walk(f),
            Ty::RowExt(_, a, r) => {
                a.iter().for_each(|t| t.walk(f));
                r.walk(f);
            }
            _ => {}
        }
    }

    /// Does this type have more than `max_nodes` nodes or nest deeper than
    /// `max_depth`? Stops as soon as either limit is passed.
    pub fn exceeds(&self, max_nodes: usize, max_depth: usize) -> bool {
        fn go(t: &Ty, nodes: &mut usize, depth: usize, max_depth: usize) -> bool {
            if *nodes == 0 || depth > max_depth {
                return true;
            }
            *nodes -= 1;
            let kids = |ts: &[Ty], nodes: &mut usize| ts.iter().any(|x| go(x, nodes, depth + 1, max_depth));
            match t {
                Ty::Con(_, a) | Ty::Tuple(a) => kids(a, nodes),
                Ty::Fn(p, r, e) => kids(p, nodes) || go(r, nodes, depth + 1, max_depth) || go(e, nodes, depth + 1, max_depth),
                Ty::Record(r) => go(r, nodes, depth + 1, max_depth),
                Ty::RowExt(_, a, r) => kids(a, nodes) || go(r, nodes, depth + 1, max_depth),
                _ => false,
            }
        }
        let mut nodes = max_nodes;
        go(self, &mut nodes, 1, max_depth)
    }

    pub fn contains_fn(&self) -> bool {
        let mut found = false;
        self.walk(&mut |t| {
            if matches!(t, Ty::Fn(..)) {
                found = true
            }
        });
        found
    }

    /// Labels and tail of a (zonked) row.
    /// For a function type: does its effect row mention `label`?
    pub fn row_parts_fn_has(&self, label: &str) -> bool {
        match self {
            Ty::Fn(_, _, row) => row.row_parts().0.iter().any(|(l, _)| l == label),
            _ => false,
        }
    }

    pub fn row_parts(&self) -> (Vec<(String, Vec<Ty>)>, Ty) {
        let mut labels = Vec::new();
        let mut cur = self;
        loop {
            match cur {
                Ty::RowExt(l, a, r) => {
                    labels.push((l.clone(), a.clone()));
                    cur = r;
                }
                other => return (labels, other.clone()),
            }
        }
    }
}

/// Polymorphic type: `forall Gen(0..n). bounds => ty`.
#[derive(Clone, Debug, PartialEq)]
pub struct Scheme {
    pub kinds: Vec<Kind>,
    /// Display names of the quantified variables (`a`, `k`, `e`).
    pub names: Vec<String>,
    pub bounds: Vec<(TraitId, Ty)>,
    /// Built-in kind-general predicates (`OneShot[e]`, `Send[a]`, ...);
    /// trait constraints stay in `bounds`.
    pub preds: Vec<Pred>,
    pub ty: Ty,
}

impl Scheme {
    pub fn mono(ty: Ty) -> Scheme {
        Scheme { kinds: vec![], names: vec![], bounds: vec![], preds: vec![], ty }
    }
}

#[derive(Clone, Debug)]
pub enum UnifyError {
    Mismatch(Ty, Ty),
    Occurs(Ty, Ty),
    MissingLabel(String, Ty),
    RecursiveRow,
    Arity(usize, usize),
}

/// Largest type (in nodes) the checker will build, and its deepest nesting
/// (review F1: a few lines such as `fn f1(x) { f0(f0(x)) }` repeated can
/// describe a type with 2^(2^n) nodes; such types are reported as
/// `E_TYPE_TOO_LARGE` instead of being materialized).
pub const MAX_TYPE_NODES: usize = 32_768;
pub const MAX_TYPE_DEPTH: usize = 1_024;
/// Display limits for types in messages (see [`Subst::zonk_display`]).
pub const MAX_DISPLAY_NODES: usize = 256;
pub const MAX_DISPLAY_DEPTH: usize = 32;

/// The substitution / unifier state.
#[derive(Clone, Debug, Default)]
pub struct Subst {
    bindings: Vec<Option<Ty>>,
    kinds: Vec<Kind>,
    rigid_names: Vec<String>,
    rigid_kinds: Vec<Kind>,
    /// Number of type arguments carried by each effect label.
    label_arity: HashMap<String, usize>,
    /// Set when a type exceeded [`MAX_TYPE_NODES`] / [`MAX_TYPE_DEPTH`]
    /// (it was replaced by `Ty::Error`); the checker reports it.
    too_large: std::cell::Cell<bool>,
    /// While a local `fn` is being checked: every variable bound since,
    /// so generalization can tell which new variables escaped into older
    /// types (review S13). `None` when no local `fn` is in progress.
    trail: Option<Vec<u32>>,
}

impl Subst {
    /// Number of variables created so far (the next variable's id).
    pub fn var_count(&self) -> u32 {
        self.bindings.len() as u32
    }

    /// Start recording bindings; returns whether recording was already on
    /// and the position to read from (see [`Subst::trail_since`]).
    pub fn trail_start(&mut self) -> (bool, usize) {
        match &self.trail {
            Some(t) => (true, t.len()),
            None => {
                self.trail = Some(Vec::new());
                (false, 0)
            }
        }
    }

    /// Variables bound since `mark` (possibly repeated).
    pub fn trail_since(&self, mark: usize) -> &[u32] {
        self.trail.as_ref().map(|t| t.get(mark..).unwrap_or(&[])).unwrap_or(&[])
    }

    /// Stop recording, unless an enclosing recording is still active.
    pub fn trail_end(&mut self, was_active: bool) {
        if !was_active {
            self.trail = None;
        }
    }

    fn set_binding(&mut self, v: u32, t: Ty) {
        self.bindings[v as usize] = Some(t);
        if let Some(trail) = &mut self.trail {
            trail.push(v);
        }
    }

    pub fn new() -> Subst {
        Subst::default()
    }

    pub fn fresh(&mut self, kind: Kind) -> Ty {
        self.bindings.push(None);
        self.kinds.push(kind);
        Ty::Var((self.bindings.len() - 1) as u32)
    }

    pub fn fresh_ty(&mut self) -> Ty {
        self.fresh(Kind::Type)
    }

    /// A fresh effect-row variable.
    pub fn fresh_erow(&mut self) -> Ty {
        self.fresh(Kind::EffectRow)
    }

    /// A fresh record-row variable.
    pub fn fresh_rrow(&mut self) -> Ty {
        self.fresh(Kind::RecordRow)
    }

    /// Whether `a` and `b` can never be equal, whatever their variables
    /// become: their constructors differ at some position (rigid
    /// variables only equal themselves). The "apart" case of three-valued
    /// label matching.
    pub fn apart(&self, a: &Ty, b: &Ty) -> bool {
        let a = self.shallow(a);
        let b = self.shallow(b);
        match (&a, &b) {
            (Ty::Var(_), _) | (_, Ty::Var(_)) | (Ty::Error, _) | (_, Ty::Error) => false,
            (Ty::Rigid(x), Ty::Rigid(y)) => x != y,
            (Ty::Gen(x), Ty::Gen(y)) => x != y,
            (Ty::Con(c1, a1), Ty::Con(c2, a2)) => c1 != c2 || a1.len() != a2.len() || a1.iter().zip(a2).any(|(x, y)| self.apart(x, y)),
            (Ty::Tuple(a1), Ty::Tuple(a2)) => a1.len() != a2.len() || a1.iter().zip(a2).any(|(x, y)| self.apart(x, y)),
            (Ty::Fn(p1, r1, e1), Ty::Fn(p2, r2, e2)) => {
                p1.len() != p2.len() || p1.iter().zip(p2).any(|(x, y)| self.apart(x, y)) || self.apart(r1, r2) || self.rows_apart(e1, e2)
            }
            (Ty::Record(r1), Ty::Record(r2)) => self.rows_apart(r1, r2),
            (Ty::RowEmpty | Ty::RowExt(..), Ty::RowEmpty | Ty::RowExt(..)) => self.rows_apart(&a, &b),
            _ => true,
        }
    }

    /// Whether two rows (effect or record) can never be equal. In a scoped
    /// row each label's occurrences form a sequence fixed by the explicit
    /// prefix, so the first `min` occurrences of a label must agree
    /// pairwise whatever the tails become; a closed row cannot gain a
    /// label the other row is known to have; and once the explicit labels
    /// balance, distinct rigid/empty tails never meet (audit M1).
    pub fn rows_apart(&self, a: &Ty, b: &Ty) -> bool {
        let (la, ta) = self.zonk(a).row_parts();
        let (lb, tb) = self.zonk(b).row_parts();
        let names: Vec<&String> = la.iter().chain(lb.iter()).map(|(l, _)| l).collect();
        let mut balanced = true;
        for n in names {
            let oa: Vec<&Vec<Ty>> = la.iter().filter(|(l, _)| l == n).map(|(_, x)| x).collect();
            let ob: Vec<&Vec<Ty>> = lb.iter().filter(|(l, _)| l == n).map(|(_, x)| x).collect();
            if oa.iter().zip(&ob).any(|(x, y)| x.len() != y.len() || x.iter().zip(y.iter()).any(|(p, q)| self.apart(p, q))) {
                return true;
            }
            if (oa.len() < ob.len() && matches!(ta, Ty::RowEmpty | Ty::Rigid(_))) || (ob.len() < oa.len() && matches!(tb, Ty::RowEmpty | Ty::Rigid(_))) {
                return true;
            }
            if oa.len() != ob.len() {
                balanced = false;
            }
        }
        balanced
            && match (&ta, &tb) {
                (Ty::RowEmpty, Ty::Rigid(_)) | (Ty::Rigid(_), Ty::RowEmpty) => true,
                (Ty::Rigid(x), Ty::Rigid(y)) => x != y,
                _ => false,
            }
    }

    /// Whether the label arguments `a` and `b` are identical (equal after
    /// substitution): the "identical" case of three-valued matching.
    pub fn identical(&self, a: &[Ty], b: &[Ty]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| self.zonk(x) == self.zonk(y))
    }

    pub fn fresh_rigid(&mut self, name: &str, kind: Kind) -> Ty {
        self.rigid_names.push(name.to_string());
        self.rigid_kinds.push(kind);
        Ty::Rigid((self.rigid_names.len() - 1) as u32)
    }

    pub fn var_kind(&self, v: u32) -> Kind {
        self.kinds[v as usize]
    }

    pub fn rigid_kind(&self, v: u32) -> Kind {
        self.rigid_kinds[v as usize]
    }

    pub fn rigid_name(&self, v: u32) -> &str {
        &self.rigid_names[v as usize]
    }

    pub fn is_bound(&self, v: u32) -> bool {
        self.bindings[v as usize].is_some()
    }

    /// The type `v` is bound to, one step (no chain following).
    pub fn binding(&self, v: u32) -> Option<&Ty> {
        self.bindings[v as usize].as_ref()
    }

    pub fn bind_var(&mut self, v: u32, t: Ty) {
        self.set_binding(v, t);
    }

    /// Follow variable bindings at the top level only.
    pub fn shallow(&self, t: &Ty) -> Ty {
        let mut cur = t.clone();
        while let Ty::Var(v) = cur {
            match &self.bindings[v as usize] {
                Some(b) => cur = b.clone(),
                None => break,
            }
        }
        cur
    }

    /// Fully apply the substitution. A result larger than [`MAX_TYPE_NODES`]
    /// nodes or deeper than [`MAX_TYPE_DEPTH`] is `Ty::Error` (and recorded,
    /// see [`Subst::take_too_large`]).
    pub fn zonk(&self, t: &Ty) -> Ty {
        let mut budget = MAX_TYPE_NODES;
        match self.zonk_in(t, &mut budget, 0) {
            Some(z) => z,
            None => {
                self.too_large.set(true);
                Ty::Error
            }
        }
    }

    fn zonk_in(&self, t: &Ty, budget: &mut usize, depth: usize) -> Option<Ty> {
        if let Ty::Var(v) = t {
            return match &self.bindings[*v as usize] {
                Some(b) => self.zonk_in(b, budget, depth),
                None => Some(t.clone()),
            };
        }
        if *budget == 0 || depth > MAX_TYPE_DEPTH {
            return None;
        }
        *budget -= 1;
        let d = depth + 1;
        let all = |xs: &[Ty], budget: &mut usize| -> Option<Vec<Ty>> { xs.iter().map(|x| self.zonk_in(x, budget, d)).collect() };
        Some(match t {
            Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => t.clone(),
            Ty::Con(c, a) => Ty::Con(*c, all(a, budget)?),
            Ty::Fn(p, r, e) => {
                let p = all(p, budget)?;
                let r = self.zonk_in(r, budget, d)?;
                Ty::Fn(p, Box::new(r), Box::new(self.zonk_in(e, budget, d)?))
            }
            Ty::Tuple(a) => Ty::Tuple(all(a, budget)?),
            Ty::Record(r) => Ty::Record(Box::new(self.zonk_in(r, budget, d)?)),
            Ty::RowExt(l, a, r) => {
                let a = all(a, budget)?;
                // A row tail continues the same row: no extra depth.
                Ty::RowExt(l.clone(), a, Box::new(self.zonk_in(r, budget, depth)?))
            }
        })
    }

    /// [`Subst::zonk`] for showing a type in a message: parts past
    /// [`MAX_DISPLAY_NODES`] nodes or [`MAX_DISPLAY_DEPTH`] levels are cut
    /// off (shown as `?`), so reporting an error about a huge type stays
    /// cheap (review F1). Never marks the type as too large.
    pub fn zonk_display(&self, t: &Ty) -> Ty {
        let mut budget = MAX_DISPLAY_NODES;
        self.zonk_cut(t, &mut budget, 0)
    }

    fn zonk_cut(&self, t: &Ty, budget: &mut usize, depth: usize) -> Ty {
        if let Ty::Var(v) = t {
            return match &self.bindings[*v as usize] {
                Some(b) => self.zonk_cut(b, budget, depth),
                None => t.clone(),
            };
        }
        if *budget == 0 || depth > MAX_DISPLAY_DEPTH {
            return Ty::Error;
        }
        *budget -= 1;
        let d = depth + 1;
        let all = |xs: &[Ty], budget: &mut usize| -> Vec<Ty> { xs.iter().map(|x| self.zonk_cut(x, budget, d)).collect() };
        match t {
            Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => t.clone(),
            Ty::Con(c, a) => Ty::Con(*c, all(a, budget)),
            Ty::Fn(p, r, e) => {
                let p = all(p, budget);
                let r = self.zonk_cut(r, budget, d);
                Ty::Fn(p, Box::new(r), Box::new(self.zonk_cut(e, budget, d)))
            }
            Ty::Tuple(a) => Ty::Tuple(all(a, budget)),
            Ty::Record(r) => Ty::Record(Box::new(self.zonk_cut(r, budget, d))),
            Ty::RowExt(l, a, r) => {
                let a = all(a, budget);
                Ty::RowExt(l.clone(), a, Box::new(self.zonk_cut(r, budget, depth)))
            }
        }
    }

    /// [`Subst::zonk`] for many types at once while no variable is bound
    /// (review F1): the expanded size of every bound variable is computed
    /// once and kept in `memo`, so a type over the limits costs O(1)
    /// instead of exhausting a fresh budget each time.
    pub fn zonk_memo(&self, t: &Ty, memo: &mut HashMap<u32, (usize, usize)>) -> Ty {
        let (nodes, height) = self.extent(t, memo);
        if nodes > MAX_TYPE_NODES || height > MAX_TYPE_DEPTH + 1 {
            self.too_large.set(true);
            return Ty::Error;
        }
        self.zonk(t)
    }

    /// (nodes, height) of `t` fully expanded, as [`Subst::zonk`] counts
    /// them, saturating just past the limits. Iterative over variables.
    fn extent(&self, t: &Ty, memo: &mut HashMap<u32, (usize, usize)>) -> (usize, usize) {
        const SAT: (usize, usize) = (MAX_TYPE_NODES + 1, MAX_TYPE_DEPTH + 2);
        let mut stack: Vec<(u32, bool)> = Vec::new();
        Self::direct_vars(t, &mut |v| stack.push((v, false)));
        let mut active: HashSet<u32> = HashSet::new();
        while let Some((v, done)) = stack.pop() {
            if memo.contains_key(&v) {
                continue;
            }
            match &self.bindings[v as usize] {
                None => {
                    memo.insert(v, (0, 0));
                }
                Some(b) if done => {
                    active.remove(&v);
                    let e = self.shallow_extent(b, memo).unwrap_or(SAT);
                    memo.insert(v, e);
                }
                Some(b) => {
                    if !active.insert(v) {
                        // Cyclic (cannot happen after the occurs check).
                        memo.insert(v, SAT);
                        continue;
                    }
                    stack.push((v, true));
                    Self::direct_vars(b, &mut |c| {
                        if !memo.contains_key(&c) {
                            stack.push((c, false));
                        }
                    });
                }
            }
        }
        self.shallow_extent(t, memo).unwrap_or(SAT)
    }

    /// Variables in `t`'s own structure (not through bindings).
    fn direct_vars(t: &Ty, f: &mut dyn FnMut(u32)) {
        let mut work = vec![t];
        while let Some(t) = work.pop() {
            match t {
                Ty::Var(v) => f(*v),
                Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => {}
                Ty::Con(_, a) | Ty::Tuple(a) => work.extend(a.iter()),
                Ty::Fn(p, r, e) => {
                    work.extend(p.iter());
                    work.push(r);
                    work.push(e);
                }
                Ty::Record(r) => work.push(r),
                Ty::RowExt(_, a, r) => {
                    work.extend(a.iter());
                    work.push(r);
                }
            }
        }
    }

    /// Extent of `t` given the extents of its variables (`None` if one is
    /// missing).
    fn shallow_extent(&self, t: &Ty, memo: &HashMap<u32, (usize, usize)>) -> Option<(usize, usize)> {
        let cap = |(n, h): (usize, usize)| (n.min(MAX_TYPE_NODES + 1), h.min(MAX_TYPE_DEPTH + 2));
        let node = |xs: &[&Ty]| -> Option<(usize, usize)> {
            let mut n = 1usize;
            let mut h = 0usize;
            for x in xs {
                let (xn, xh) = self.shallow_extent(x, memo)?;
                n = n.saturating_add(xn);
                h = h.max(xh);
            }
            Some(cap((n, h + 1)))
        };
        match t {
            Ty::Var(v) => memo.get(v).copied(),
            Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => Some((1, 1)),
            Ty::Con(_, a) | Ty::Tuple(a) => node(&a.iter().collect::<Vec<_>>()),
            Ty::Fn(p, r, e) => {
                let mut xs: Vec<&Ty> = p.iter().collect();
                xs.push(r);
                xs.push(e);
                node(&xs)
            }
            Ty::Record(r) => node(&[&**r]),
            Ty::RowExt(_, a, r) => {
                // A row tail continues the same row: no extra depth.
                let (an, ah) = node(&a.iter().collect::<Vec<_>>())?;
                let (rn, rh) = self.shallow_extent(r, memo)?;
                Some(cap((an.saturating_add(rn), ah.max(rh))))
            }
        }
    }

    /// Whether some type exceeded the size limits since the last call.
    pub fn take_too_large(&self) -> bool {
        self.too_large.replace(false)
    }

    /// Whether a type has exceeded the size limits since the last
    /// [`Subst::take_too_large`].
    pub fn is_too_large(&self) -> bool {
        self.too_large.get()
    }

    /// Visit every node reachable from `t` through the substitution, each
    /// bound variable's binding once (linear in the shared representation,
    /// however large the zonked type would be).
    fn visit_shared(&self, t: &Ty, f: &mut impl FnMut(&Ty) -> bool) {
        let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut stack: Vec<&Ty> = vec![t];
        while let Some(t) = stack.pop() {
            if !f(t) {
                return;
            }
            match t {
                Ty::Var(v) => {
                    if seen.insert(*v) {
                        if let Some(b) = &self.bindings[*v as usize] {
                            stack.push(b);
                        }
                    }
                }
                Ty::Con(_, a) | Ty::Tuple(a) => stack.extend(a.iter()),
                Ty::Fn(p, r, e) => {
                    stack.extend(p.iter());
                    stack.push(r);
                    stack.push(e);
                }
                Ty::Record(r) => stack.push(r),
                Ty::RowExt(_, a, r) => {
                    stack.extend(a.iter());
                    stack.push(r);
                }
                Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => {}
            }
        }
    }

    /// Unbound variables of `t` (after substitution), in a stable order.
    pub fn free_vars(&self, t: &Ty, out: &mut Vec<u32>) {
        let mut found: Vec<u32> = Vec::new();
        self.visit_shared(t, &mut |x| {
            if let Ty::Var(v) = x {
                if self.bindings[*v as usize].is_none() && !found.contains(v) {
                    found.push(*v);
                }
            }
            true
        });
        // Order of first appearance in the zonked type, for stable names.
        let z = self.zonk(t);
        let mut ordered: Vec<u32> = Vec::new();
        z.walk(&mut |x| {
            if let Ty::Var(v) = x {
                if !ordered.contains(v) {
                    ordered.push(*v);
                }
            }
        });
        for v in ordered.into_iter().chain(found) {
            if !out.contains(&v) {
                out.push(v);
            }
        }
    }

    fn occurs(&self, v: u32, t: &Ty) -> bool {
        let mut found = false;
        self.visit_shared(t, &mut |x| {
            if *x == Ty::Var(v) {
                found = true;
            }
            !found
        });
        found
    }

    /// Follow variable bindings at the top level, also returning the last
    /// bound variable on the way (if any).
    fn shallow_last(&self, t: &Ty) -> (Option<u32>, Ty) {
        let mut last = None;
        let mut cur = t.clone();
        while let Ty::Var(v) = cur {
            match &self.bindings[v as usize] {
                Some(b) => {
                    last = Some(v);
                    cur = b.clone();
                }
                None => break,
            }
        }
        (last, cur)
    }

    pub fn unify(&mut self, a: &Ty, b: &Ty) -> Result<(), UnifyError> {
        let (la, a) = self.shallow_last(a);
        let (lb, b) = self.shallow_last(b);
        if let (Some(x), Some(y)) = (la, lb) {
            if x == y {
                return Ok(());
            }
        }
        let r = self.unify_shallow(a, b);
        // Two bound variables whose bindings unified are now equal: link
        // them, so unifying them again (shared subterms) is immediate
        // instead of re-walking both structures (review F1).
        if let (Ok(()), Some(x), Some(y)) = (&r, la, lb) {
            self.set_binding(x, Ty::Var(y));
        }
        r
    }

    fn unify_shallow(&mut self, a: Ty, b: Ty) -> Result<(), UnifyError> {
        match (&a, &b) {
            (Ty::Error, _) | (_, Ty::Error) => Ok(()),
            (Ty::Var(x), Ty::Var(y)) if x == y => Ok(()),
            (Ty::Var(x), other) | (other, Ty::Var(x)) => {
                if self.occurs(*x, other) {
                    return Err(UnifyError::Occurs(Ty::Var(*x), other.clone()));
                }
                self.set_binding(*x, other.clone());
                Ok(())
            }
            (Ty::Rigid(x), Ty::Rigid(y)) if x == y => Ok(()),
            (Ty::Gen(x), Ty::Gen(y)) if x == y => Ok(()),
            (Ty::Con(c1, a1), Ty::Con(c2, a2)) if c1 == c2 && a1.len() == a2.len() => {
                for (x, y) in a1.iter().zip(a2) {
                    self.unify(x, y)?;
                }
                Ok(())
            }
            (Ty::Fn(p1, r1, e1), Ty::Fn(p2, r2, e2)) => {
                if p1.len() != p2.len() {
                    return Err(UnifyError::Arity(p1.len(), p2.len()));
                }
                for (x, y) in p1.iter().zip(p2) {
                    self.unify(x, y)?;
                }
                self.unify(r1, r2)?;
                self.unify(e1, e2)
            }
            (Ty::Tuple(a1), Ty::Tuple(a2)) if a1.len() == a2.len() => {
                for (x, y) in a1.iter().zip(a2) {
                    self.unify(x, y)?;
                }
                Ok(())
            }
            (Ty::Record(r1), Ty::Record(r2)) => self.unify(r1, r2),
            (Ty::RowEmpty, Ty::RowEmpty) => Ok(()),
            (Ty::RowExt(l, args, tail), other) | (other, Ty::RowExt(l, args, tail)) if matches!(other, Ty::RowExt(..) | Ty::RowEmpty | Ty::Rigid(_)) => {
                // `Diverge` is idempotent: `{Diverge, Diverge | e} == {Diverge | e}`.
                if l == DIVERGE && self.row_has(tail, DIVERGE) {
                    return self.unify(tail, other);
                }
                if l == DIVERGE && self.row_has(other, DIVERGE) {
                    let (_, rest) = self.rewrite_row(other, l, &[])?;
                    if self.row_has(&rest, DIVERGE) {
                        return self.unify(&Ty::RowExt(l.clone(), vec![], tail.clone()), &rest);
                    }
                }
                let tail_var = self.row_tail_var(tail);
                let (args2, tail2) = self.rewrite_row(other, l, args)?;
                if let Some(tv) = tail_var {
                    if self.is_bound(tv) {
                        return Err(UnifyError::RecursiveRow);
                    }
                }
                if args.len() != args2.len() {
                    return Err(UnifyError::Mismatch(a.clone(), b.clone()));
                }
                for (x, y) in args.iter().zip(&args2) {
                    self.unify(x, y)?;
                }
                self.unify(tail, &tail2)
            }
            _ => Err(UnifyError::Mismatch(a.clone(), b.clone())),
        }
    }

    fn row_tail_var(&self, row: &Ty) -> Option<u32> {
        let mut cur = self.shallow(row);
        loop {
            match cur {
                Ty::RowExt(_, _, r) => cur = self.shallow(&r),
                Ty::Var(v) => return Some(v),
                _ => return None,
            }
        }
    }

    /// Find `label` in `row`, returning its arguments and the remaining row.
    /// Effect labels may occur more than once (`{Throw[IoError],
    /// Throw[JsonError]}`): the occurrence is chosen by three-valued
    /// matching against `want` — an identical one first, otherwise the
    /// first one that is not apart. When every occurrence is apart, an open
    /// row is extended with a new occurrence.
    fn rewrite_row(&mut self, row: &Ty, label: &str, want: &[Ty]) -> Result<(Vec<Ty>, Ty), UnifyError> {
        // Collect the spine.
        let mut spine: Vec<(String, Vec<Ty>)> = Vec::new();
        let mut cur = self.shallow(row);
        loop {
            match cur {
                Ty::RowExt(l, a, t) => {
                    spine.push((l, a));
                    cur = self.shallow(&t);
                }
                other => {
                    cur = other;
                    break;
                }
            }
        }
        let is_field = label.starts_with(FIELD_PREFIX);
        let candidates: Vec<usize> = spine.iter().enumerate().filter(|(_, (l, _))| l == label).map(|(i, _)| i).collect();
        let pick = if is_field || candidates.len() <= 1 {
            candidates.first().copied().filter(|i| is_field || !self.args_apart(&spine[*i].1, want) || !matches!(cur, Ty::Var(_)))
        } else {
            candidates
                .iter()
                .copied()
                .find(|i| self.identical(&spine[*i].1, want))
                .or_else(|| candidates.iter().copied().find(|i| !self.args_apart(&spine[*i].1, want)))
                .or_else(|| if matches!(cur, Ty::Var(_)) { None } else { candidates.first().copied() })
        };
        if let Some(i) = pick {
            let (_, args) = spine.remove(i);
            return Ok((args, Ty::row(spine, cur)));
        }
        match cur {
            Ty::Var(v) => {
                // Arity of the label's arguments is unknown here; the caller
                // unifies them, so create them lazily via an arity probe.
                let n = self.label_arity_hint(label);
                let args: Vec<Ty> = (0..n).map(|_| self.fresh_ty()).collect();
                let rest = self.fresh(self.kinds[v as usize]);
                self.set_binding(v, Ty::RowExt(label.to_string(), args.clone(), Box::new(rest.clone())));
                Ok((args, Ty::row(spine, rest)))
            }
            other => Err(UnifyError::MissingLabel(label.to_string(), Ty::row(spine, other))),
        }
    }

    /// Unify two label argument lists pairwise.
    pub fn unify_args(&mut self, a: &[Ty], b: &[Ty]) -> Result<(), UnifyError> {
        if a.len() != b.len() {
            return Err(UnifyError::Arity(a.len(), b.len()));
        }
        for (x, y) in a.iter().zip(b) {
            self.unify(x, y)?;
        }
        Ok(())
    }

    pub fn args_apart(&self, a: &[Ty], b: &[Ty]) -> bool {
        a.len() == b.len() && a.iter().zip(b).any(|(x, y)| self.apart(x, y))
    }

    /// Whether the row `row` (after substitution) mentions `label`.
    pub fn row_has(&self, row: &Ty, label: &str) -> bool {
        let mut cur = self.shallow(row);
        loop {
            match cur {
                Ty::RowExt(l, _, t) => {
                    if l == label {
                        return true;
                    }
                    cur = self.shallow(&t);
                }
                _ => return false,
            }
        }
    }

    fn label_arity_hint(&self, label: &str) -> usize {
        if label.starts_with(FIELD_PREFIX) {
            1
        } else {
            self.label_arity.get(label).copied().unwrap_or(0)
        }
    }

    /// Register how many type arguments an effect label carries.
    pub fn set_label_arity(&mut self, label: &str, n: usize) {
        self.label_arity.insert(label.to_string(), n);
    }
}

/// Prefix used for record-field labels so they never collide with effect
/// labels in the arity table.
pub const FIELD_PREFIX: &str = ".";

pub fn field_label(name: &str) -> String {
    format!("{}{}", FIELD_PREFIX, name)
}

pub fn label_display(label: &str) -> &str {
    label.strip_prefix(FIELD_PREFIX).unwrap_or(label)
}

// ---------------------------------------------------------------------------
// Printing

/// Pretty-printer with stable variable names (`a`, `b`, ... for types,
/// `e`, `e1`, ... for rows).
pub struct TyPrinter<'a> {
    pub r: &'a Resolved,
    pub s: &'a Subst,
    names: HashMap<(u8, u32), String>,
    next_ty: usize,
    next_row: usize,
    pub gen_names: Vec<String>,
    /// Nested descriptions still allowed in the current [`TyPrinter::desc`].
    desc_left: usize,
}

/// Limits for the structured description of a type in a diagnostic
/// (review F1): at most this many nested nodes get their own description,
/// and a nested node's `display` is cut to this many bytes, so the JSON for
/// one error about a huge type stays small.
pub const MAX_DESC_NODES: usize = 32;
pub const MAX_DESC_DISPLAY: usize = 160;

impl<'a> TyPrinter<'a> {
    pub fn new(r: &'a Resolved, s: &'a Subst) -> TyPrinter<'a> {
        TyPrinter { r, s, names: HashMap::new(), next_ty: 0, next_row: 0, gen_names: vec![], desc_left: 0 }
    }

    pub fn with_gen_names(mut self, names: Vec<String>) -> Self {
        self.gen_names = names;
        self
    }

    fn var_name(&mut self, key: (u8, u32), kind: Kind) -> String {
        if let Some(n) = self.names.get(&key) {
            return n.clone();
        }
        let n = match kind {
            Kind::Type => {
                let i = self.next_ty;
                self.next_ty += 1;
                let letter = (b'a' + (i % 26) as u8) as char;
                if i < 26 {
                    letter.to_string()
                } else {
                    format!("{}{}", letter, i / 26)
                }
            }
            Kind::RecordRow | Kind::EffectRow => {
                let i = self.next_row;
                self.next_row += 1;
                if i == 0 {
                    "e".to_string()
                } else {
                    format!("e{}", i)
                }
            }
        };
        self.names.insert(key, n.clone());
        n
    }

    pub fn ty(&mut self, t: &Ty) -> String {
        let t = self.s.zonk_display(t);
        self.ty_z(&t)
    }

    fn ty_z(&mut self, t: &Ty) -> String {
        match t {
            Ty::Var(v) => {
                let k = self.s.var_kind(*v);
                self.var_name((0, *v), k)
            }
            Ty::Rigid(v) => self.s.rigid_name(*v).to_string(),
            Ty::Gen(i) => self.gen_names.get(*i as usize).cloned().unwrap_or_else(|| format!("t{}", i)),
            Ty::Error => "?".into(),
            Ty::Con(c, args) => {
                let name = match c {
                    TyCon::Int => "Int".to_string(),
                    TyCon::Float => "Float".to_string(),
                    TyCon::I8 => "I8".to_string(),
                    TyCon::I16 => "I16".to_string(),
                    TyCon::I32 => "I32".to_string(),
                    TyCon::F32 => "F32".to_string(),
                    TyCon::U8 => "U8".to_string(),
                    TyCon::U16 => "U16".to_string(),
                    TyCon::U32 => "U32".to_string(),
                    TyCon::U64 => "U64".to_string(),
                    TyCon::Char => "Char".to_string(),
                    TyCon::Bytes => "Bytes".to_string(),
                    TyCon::Never => "Never".to_string(),
                    TyCon::Bool => "Bool".to_string(),
                    TyCon::String => "String".to_string(),
                    TyCon::Unit => "Unit".to_string(),
                    TyCon::Array => "Array".to_string(),
                    TyCon::Adt(id) => self.r.ty(*id).name.clone(),
                    TyCon::Cont => "Cont".to_string(),
                    TyCon::Tensor => "Tensor".to_string(),
                    TyCon::Fin(n) => return format!("Fin[{}]", n),
                    TyCon::DynFin => return args.first().map(|x| self.ty_z(x)).unwrap_or_else(|| "Fin[?]".into()),
                    TyCon::BF16 => "BF16".to_string(),
                    TyCon::F16 => "F16".to_string(),
                    TyCon::Cap(e) => {
                        let name = self.r.effect(*e).name.clone();
                        let n = args.len();
                        let inst = args.last().map(|x| self.ty_z(x)).unwrap_or_default();
                        if n <= 1 {
                            return format!("{}@{}", name, inst);
                        }
                        let a: Vec<String> = args[..n - 1].iter().map(|x| self.ty_z(x)).collect();
                        return format!("{}[{}]@{}", name, a.join(", "), inst);
                    }
                };
                if args.is_empty() {
                    name
                } else {
                    let a: Vec<String> = args.iter().map(|x| self.ty_z(x)).collect();
                    format!("{}[{}]", name, a.join(", "))
                }
            }
            Ty::Tuple(items) => {
                let a: Vec<String> = items.iter().map(|x| self.ty_z(x)).collect();
                format!("({}{}", a.join(", "), crate::fmt::tuple_end(a.len()))
            }
            Ty::Fn(p, r, e) => {
                let a: Vec<String> = p.iter().map(|x| self.ty_z(x)).collect();
                let ret = self.ty_z(r);
                let ret = if matches!(**r, Ty::Fn(..)) { format!("({})", ret) } else { ret };
                let row = self.row_z(e);
                if row == "{}" {
                    format!("({}) -> {}", a.join(", "), ret)
                } else {
                    format!("({}) -> {} ! {}", a.join(", "), ret, row)
                }
            }
            Ty::Record(r) => {
                let (mut labels, tail) = r.row_parts();
                labels.sort_by(|a, b| a.0.cmp(&b.0));
                let mut parts: Vec<String> = labels
                    .iter()
                    .map(|(l, a)| format!("{}: {}", label_display(l), a.first().map(|x| self.ty_z(x)).unwrap_or_default()))
                    .collect();
                let tail_s = match &tail {
                    Ty::RowEmpty => None,
                    other => Some(self.ty_z(other)),
                };
                match tail_s {
                    None => format!("{{{}}}", parts.join(", ")),
                    Some(t) => {
                        if parts.is_empty() {
                            format!("{{| {}}}", t)
                        } else {
                            let last = parts.pop().unwrap();
                            parts.push(format!("{} | {}", last, t));
                            format!("{{{}}}", parts.join(", "))
                        }
                    }
                }
            }
            Ty::RowEmpty | Ty::RowExt(..) => self.row_z(t),
        }
    }

    pub fn row(&mut self, t: &Ty) -> String {
        let t = self.s.zonk_display(t);
        self.row_z(&t)
    }

    fn row_z(&mut self, t: &Ty) -> String {
        let (mut labels, tail) = t.row_parts();
        // Show a `std` row alias (`Console`, `FS`) by name when the row
        // carries every effect it stands for.
        let mut folded: Vec<String> = Vec::new();
        for ra in self.r.row_aliases.iter().filter(|a| self.r.modules[a.module].is_std() && a.params.is_empty() && a.row.rest.is_none()) {
            let members: Option<Vec<String>> = ra
                .row
                .labels
                .iter()
                .map(|l| if l.args.is_empty() && l.instance.is_none() { self.r.lookup_effect(ra.module, &l.name).map(|e| self.r.effect(e).label.clone()) } else { None })
                .collect();
            let Some(members) = members else { continue };
            if !members.is_empty() && members.iter().all(|m| labels.iter().any(|(l, a)| l == m && a.is_empty())) {
                labels.retain(|(l, a)| !(a.is_empty() && members.contains(l)));
                folded.push(ra.name.clone());
            }
        }
        let mut parts: Vec<String> = folded;
        parts.extend(labels
            .iter()
            .map(|(l, a)| {
                let (_, inst) = label_base(l);
                let base = label_name(l);
                let (a, instance) = if inst && !a.is_empty() { (&a[..a.len() - 1], a.last()) } else { (&a[..], None) };
                let mut out = if a.is_empty() {
                    base.to_string()
                } else {
                    let args: Vec<String> = a.iter().map(|x| self.ty_z(x)).collect();
                    format!("{}[{}]", base, args.join(", "))
                };
                if let Some(i) = instance {
                    out.push('@');
                    out.push_str(&self.ty_z(i));
                }
                out
            }));
        parts.sort();
        match tail {
            Ty::RowEmpty | Ty::Error => format!("{{{}}}", parts.join(", ")),
            other => {
                let v = self.ty_z(&other);
                if parts.is_empty() {
                    v
                } else {
                    format!("{{{} | {}}}", parts.join(", "), v)
                }
            }
        }
    }

    /// Machine-readable description.
    pub fn desc(&mut self, t: &Ty) -> TypeDesc {
        let t = self.s.zonk_display(t);
        self.desc_z(&t)
    }

    fn desc_z(&mut self, t: &Ty) -> TypeDesc {
        self.desc_left = MAX_DESC_NODES;
        let display = self.ty_z(t);
        self.desc_with(t, display)
    }

    fn desc_node(&mut self, t: &Ty) -> TypeDesc {
        let mut display = self.ty_z(t);
        if display.len() > MAX_DESC_DISPLAY {
            let mut cut = MAX_DESC_DISPLAY;
            while !display.is_char_boundary(cut) {
                cut -= 1;
            }
            display.truncate(cut);
            display.push('…');
        }
        if self.desc_left == 0 {
            // Out of budget: name the node, but describe no further.
            return TypeDesc { display, kind: "truncated".into(), name: None, args: vec![], labels: vec![], row: None, open: false };
        }
        self.desc_left -= 1;
        self.desc_with(t, display)
    }

    fn desc_with(&mut self, t: &Ty, display: String) -> TypeDesc {
        let mut d = TypeDesc { display, kind: String::new(), name: None, args: vec![], labels: vec![], row: None, open: false };
        match t {
            Ty::Var(_) => {
                d.kind = "var".into();
                d.name = Some(d.display.clone());
            }
            Ty::Rigid(_) | Ty::Gen(_) => {
                d.kind = "rigid".into();
                d.name = Some(d.display.clone());
            }
            Ty::Error => d.kind = "error".into(),
            Ty::Con(_, args) => {
                d.kind = "con".into();
                d.name = Some(d.display.split('[').next().unwrap_or("").to_string());
                d.args = args.iter().map(|a| self.desc_node(a)).collect();
            }
            Ty::Tuple(items) => {
                d.kind = "tuple".into();
                d.args = items.iter().map(|a| self.desc_node(a)).collect();
            }
            Ty::Fn(p, r, e) => {
                d.kind = "fn".into();
                d.args = p.iter().map(|a| self.desc_node(a)).collect();
                d.args.push(self.desc_node(r));
                d.row = Some(Box::new(self.desc_node(e)));
            }
            Ty::Record(r) => {
                d.kind = "record".into();
                let (mut labels, tail) = r.row_parts();
                labels.sort_by(|a, b| a.0.cmp(&b.0));
                d.labels = labels.iter().map(|(l, a)| (label_display(l).to_string(), a.first().map(|x| self.desc_node(x)))).collect();
                d.open = !matches!(tail, Ty::RowEmpty);
            }
            Ty::RowEmpty | Ty::RowExt(..) => {
                d.kind = "row".into();
                let (mut labels, tail) = t.row_parts();
                labels.sort_by(|a, b| a.0.cmp(&b.0));
                d.labels = labels.iter().map(|(l, _)| (label_shown(l), None)).collect();
                d.open = !matches!(tail, Ty::RowEmpty);
            }
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_unification_is_order_independent() {
        let mut s = Subst::new();
        let tail = s.fresh_erow();
        let a = Ty::row(vec![("Console".into(), vec![]), ("FS".into(), vec![])], Ty::RowEmpty);
        let b = Ty::row(vec![("FS".into(), vec![])], tail.clone());
        s.unify(&a, &b).unwrap();
        assert_eq!(s.zonk(&tail), Ty::row(vec![("Console".into(), vec![])], Ty::RowEmpty));
    }

    #[test]
    fn missing_label_fails_on_closed_row() {
        let mut s = Subst::new();
        let a = Ty::row(vec![("Console".into(), vec![])], Ty::RowEmpty);
        assert!(s.unify(&a, &Ty::RowEmpty).is_err());
    }

    #[test]
    fn recursive_row_rejected() {
        let mut s = Subst::new();
        let r = s.fresh_erow();
        let a = Ty::RowExt("A".into(), vec![], Box::new(r.clone()));
        let b = Ty::RowExt("B".into(), vec![], Box::new(r));
        assert!(s.unify(&a, &b).is_err());
    }
}
