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
    /// The constructor a value of this type is carried as at run time: an
    /// index (`Fin[n]`, a runtime index set) is an `Int` and a
    /// half-precision scalar (`F16`, `BF16`) an `F32`; every other
    /// constructor is carried as itself. Lowering gives values these types,
    /// and the type checker compares effect labels by them
    /// ([`Subst::label_args_distinct`]).
    pub fn carried_as(self) -> TyCon {
        match self {
            TyCon::Fin(_) | TyCon::DynFin => TyCon::Int,
            TyCon::BF16 | TyCon::F16 => TyCon::F32,
            c => c,
        }
    }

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

    /// The scalar a numeric type is at run time (`Int` is `I64`, `Float` is `F64`).
    pub fn scalar_kind(&self) -> Option<crate::core_ir::ScalarKind> {
        use crate::core_ir::ScalarKind as K;
        Some(match self {
            TyCon::Int => K::I64,
            TyCon::I8 => K::I8,
            TyCon::I16 => K::I16,
            TyCon::I32 => K::I32,
            TyCon::U8 => K::U8,
            TyCon::U16 => K::U16,
            TyCon::U32 => K::U32,
            TyCon::U64 => K::U64,
            TyCon::Float => K::F64,
            TyCon::F32 => K::F32,
            _ => return None,
        })
    }

    /// The inclusive range of an integer type.
    pub fn int_range(&self) -> Option<(i128, i128)> {
        self.scalar_kind().filter(|k| !k.is_float()).map(|k| k.int_range())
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
/// (`Mask[L]` / `Reindex[L]`, PLAN_V1 §1.2): the effect itself (never its
/// name, which another module's effect may share), its type arguments
/// (`Throw[Int]` and `Throw[String]` are distinct labels) and, for a named
/// handler's capability `E@s`, the scoped instance `s`.
#[derive(Clone, Debug, PartialEq)]
pub struct EffectLabel {
    pub effect: EffectId,
    pub args: Vec<Ty>,
    pub instance: Option<Ty>,
}

/// How a single callee effect occurrence in a [`RowCoercion`] maps into the
/// ambient row of its enclosing call site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoercionTarget {
    /// Lands on `amb[j]` (a normal consumption, a duplicate contraction onto an
    /// already-consumed slot, or an extended ambient tail slot).
    Amb(usize),
    /// Converted at a function boundary (`Throw[t] -> Throw[Error]` via
    /// `ToError[t]`) into `amb[err_j]`. If monomorphization makes `t == Error`,
    /// no converter handler is installed and the perform lands on `amb[err_j]`;
    /// otherwise a converter handler sits right outside the coercion at depth 0.
    Converted(usize),
}

/// Symbolic row coercion for one effect family (`EffectId`) at a call site.
///
/// Routing rule (applied identically by the evaluator and the native backend):
///
/// After monomorphization, pick one concrete ambient key `K = (EffectIdx, args)`.
/// Let `amb_K` be the indices in `amb` whose monomorphic key is `K` (ordered
/// innermost-first), and let `callee_K` be the entries in `callee` whose
/// monomorphic key is `K` (ordered innermost-first), with `p = callee_K.len()`.
///
/// A perform of `K` leaves the callee at skip-depth `d` (0 = innermost
/// occurrence in the callee's row):
/// - If `d < p`, `callee_K[d]` lands on ambient depth `map[d]` (the count of
///   `K`-handlers in `amb` plus any boundary `Throw` converters that sit in
///   front of its target).
/// - If `d >= p` (an occurrence from the callee's tail), it skips all explicit
///   `K`-handlers in `amb` (and any boundary converters) and lands at ambient
///   depth `tail_base + (d - p)`.
///
/// Walking outward from a perform site, each `Reindex` / `Mask` frame maps the
/// running `skip` depth through this function, and each matching ambient handler
/// either handles the operation (`skip == 0`) or decrements `skip` by 1.
#[derive(Clone, Debug, PartialEq)]
pub struct RowCoercion {
    /// The effect whose labels this entry maps.
    pub effect: EffectId,
    /// Ambient labels of this effect family in innermost-first row order.
    pub amb: Vec<EffectLabel>,
    /// Callee prefix labels of this effect family in innermost-first row order,
    /// paired with their ambient target slot.
    pub callee: Vec<(EffectLabel, CoercionTarget)>,
    /// True when the callee row has a tail (rigid or flexible) that maps to the
    /// ambient tail behind all labels in `amb`.
    pub has_tail: bool,
}

/// A kind-general predicate (bound) on a type or row: trait constraints
/// plus the built-in `OneShot[e]`, `ThreadSafe[e]`, `Pure[e]` (effect rows)
/// and `Send[a]`, `Data[a]` (types).
#[derive(Clone, Debug, PartialEq)]
pub enum Pred {
    Trait(TraitId, Ty),
    /// `Iterable[c, Item = Int]` (associated types land in v0.2b).
    AssocEq(TraitId, Ty, String, Ty),
    OneShot(Ty),
    ThreadSafe(Ty),
    /// The row holds no effect but the hidden `Diverge`.
    Pure(Ty),
    /// Internal, never written: if the pure row (first) holds `Diverge`,
    /// so does the row (second) of the code that ran it with
    /// `isolate::run` or `par_map` (`Infer::carry`).
    Carries(Ty, Ty),
    Send(Ty),
    Data(Ty),
}

impl Pred {
    pub fn subject(&self) -> &Ty {
        match self {
            Pred::Trait(_, t) | Pred::AssocEq(_, t, _, _) | Pred::OneShot(t) | Pred::ThreadSafe(t) | Pred::Pure(t) | Pred::Carries(t, _) | Pred::Send(t) | Pred::Data(t) => t,
        }
    }

    pub fn map(&self, f: &mut impl FnMut(&Ty) -> Ty) -> Pred {
        match self {
            Pred::Trait(tr, t) => Pred::Trait(*tr, f(t)),
            Pred::AssocEq(tr, t, n, x) => Pred::AssocEq(*tr, f(t), n.clone(), f(x)),
            Pred::OneShot(t) => Pred::OneShot(f(t)),
            Pred::ThreadSafe(t) => Pred::ThreadSafe(f(t)),
            Pred::Pure(t) => Pred::Pure(f(t)),
            Pred::Carries(p, r) => Pred::Carries(f(p), f(r)),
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
            Pred::Pure(_) => "Pure",
            Pred::Carries(..) => "Carries",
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

    /// The type's identity for specialization: rows in label order (a
    /// stable sort, so a repeated effect label keeps its order), `()` as
    /// `Unit`, and each function's effect row dropped unless `keep_effects`.
    pub fn canonical(&self, keep_effects: bool) -> Ty {
        let all = |ts: &[Ty]| ts.iter().map(|t| t.canonical(keep_effects)).collect::<Vec<_>>();
        match self {
            Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => self.clone(),
            Ty::Tuple(ts) if ts.is_empty() => Ty::unit(),
            Ty::Tuple(ts) => Ty::Tuple(all(ts)),
            Ty::Con(c, a) => Ty::Con(*c, all(a)),
            Ty::Fn(p, r, e) => Ty::Fn(all(p), Box::new(r.canonical(keep_effects)), Box::new(if keep_effects { e.canonical(true) } else { Ty::RowEmpty })),
            Ty::Record(r) => Ty::Record(Box::new(r.canonical(keep_effects))),
            Ty::RowExt(..) => {
                let (mut labels, tail) = self.row_parts();
                labels.sort_by(|a, b| a.0.cmp(&b.0));
                Ty::row(labels.into_iter().map(|(l, a)| (l, all(&a))).collect(), tail.canonical(keep_effects))
            }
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

    /// Whether this mentions a type parameter (`Gen`).
    pub fn has_gen(&self) -> bool {
        let mut found = false;
        self.walk(&mut |t| found |= matches!(t, Ty::Gen(_)));
        found
    }

    pub fn has_error(&self) -> bool {
        let mut found = false;
        self.walk(&mut |t| found |= matches!(t, Ty::Error));
        found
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

    /// Labels and tail of a (zonked) row, borrowed without copying arguments or
    /// the tail.
    pub(crate) fn row_parts_ref(&self) -> (Vec<(&str, &[Ty])>, &Ty) {
        let mut labels = Vec::new();
        let mut cur = self;
        loop {
            match cur {
                Ty::RowExt(l, a, r) => {
                    labels.push((l.as_str(), a.as_slice()));
                    cur = r;
                }
                other => return (labels, other),
            }
        }
    }

    pub fn row_parts(&self) -> (Vec<(String, Vec<Ty>)>, Ty) {
        let (labels, tail) = self.row_parts_ref();
        (
            labels.into_iter().map(|(l, a)| (l.to_string(), a.to_vec())).collect(),
            tail.clone(),
        )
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

    /// Can the type taken by quantified variable `k` select code: does a
    /// trait bound or an associated-type equation mention it? (The built-in
    /// predicates such as `Send` only check.)
    pub fn selects_on(&self, k: u32) -> bool {
        let g = Ty::Gen(k);
        let mentions = |t: &Ty| {
            let mut hit = false;
            t.walk(&mut |x| hit |= *x == g);
            hit
        };
        self.bounds.iter().any(|(_, t)| mentions(t))
            || self.preds.iter().any(|p| match p {
                Pred::Trait(_, t) => mentions(t),
                Pred::AssocEq(_, a, _, b) => mentions(a) || mentions(b),
                Pred::OneShot(_) | Pred::ThreadSafe(_) | Pred::Pure(_) | Pred::Carries(..) | Pred::Send(_) | Pred::Data(_) => false,
            })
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

/// Thread-safe interior-mutable boolean flag for [`Subst::too_large`].
#[derive(Debug, Default)]
struct TooLarge(std::sync::atomic::AtomicBool);

impl TooLarge {
    fn get(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn set(&self, v: bool) {
        self.0.store(v, std::sync::atomic::Ordering::Relaxed);
    }

    fn replace(&self, v: bool) -> bool {
        self.0.swap(v, std::sync::atomic::Ordering::Relaxed)
    }
}

impl Clone for TooLarge {
    fn clone(&self) -> Self {
        Self(std::sync::atomic::AtomicBool::new(self.get()))
    }
}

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
    too_large: TooLarge,
    /// While a local `fn` is being checked: every variable bound since,
    /// so generalization can tell which new variables escaped into older
    /// types (review S13). `None` when no local `fn` is in progress.
    trail: Option<Vec<u32>>,
    /// Row unifications that matched an effect occurrence past an earlier
    /// one of the same effect (see [`Subst::take_reorders`]).
    reorders: Vec<RowReorder>,
    /// While [`Subst::probe`] runs: each binding it changes, with the old
    /// one.
    undo: Option<Vec<(u32, Option<Ty>)>>,
    /// Per variable: what an effect row bound to it may hold. Every binding
    /// keeps it: a row that goes against it does not unify, and the tail of
    /// one that fits takes the limit over.
    limits: Vec<RowLimit>,
    /// The variables, in order, that stand for a type an error leaves
    /// unknown (see [`Subst::spoil`]).
    spoilt: Vec<u32>,
}

/// What an effect-row variable may stand for, from the loosest to the
/// strictest ([`Subst::limit_row`]). Two variables that become one keep the
/// stricter limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
enum RowLimit {
    /// Any row.
    #[default]
    Any,
    /// The instance of a `Pure[e]` row at a call: no label but `Diverge`. It
    /// may be a generic row, which the predicate then checks.
    Pure,
    /// The rest of a row the program declares closed, open only so that the
    /// hidden `Diverge` can be inferred into it: no other label, and no
    /// generic row, which could stand for any effect.
    Declared,
}

/// What [`Subst::label_args_distinct`] may know of the program: its
/// declarations and their tensor parameters.
pub type LabelFacts<'a> = Option<(&'a Resolved, &'a crate::tensor::lang::TensorParams)>;

/// How the running program carries an argument of a data type or effect.
#[derive(Clone, Copy)]
enum Carried {
    /// As a value of its type.
    Value,
    /// Exactly: a tensor parameter's dtype and index sets.
    Exact,
    /// Not known here, or not at all: never told apart.
    Unknown,
}

impl Carried {
    /// How to compare two arguments the running program keeps as
    /// [`crate::tensor::lang::LabelArg`] says. A record over a row
    /// parameter is not compared: two are never told apart.
    fn of(kept: crate::tensor::lang::LabelArg) -> Carried {
        use crate::tensor::lang::LabelArg;
        match kept {
            LabelArg::Nothing | LabelArg::RecordRow => Carried::Unknown,
            LabelArg::Exact => Carried::Exact,
            LabelArg::Value => Carried::Value,
        }
    }
}

/// Whether `t` has a concrete outermost form (not a variable, row or error).
fn is_head(t: &Ty) -> bool {
    matches!(t, Ty::Con(..) | Ty::Tuple(_) | Ty::Fn(..) | Ty::Record(_))
}

/// A row unification matched `taken` past an earlier occurrence `passed` of
/// the same effect that the running program might not tell apart from it.
/// A perform reaches its handler by position, and a unification has no
/// evidence to reorder with, so the checker refuses it unless the final
/// types give the two labels different run-time arguments.
#[derive(Clone, Debug)]
pub struct RowReorder {
    pub label: String,
    pub passed: Vec<Ty>,
    pub taken: Vec<Ty>,
}

impl Subst {
    /// Number of variables created so far (the next variable's id).
    pub fn var_count(&self) -> u32 {
        self.bindings.len() as u32
    }

    /// Direct binding of unification variable `v`, if bound.
    pub fn var_binding(&self, v: u32) -> Option<&Ty> {
        self.bindings.get(v as usize).and_then(Option::as_ref)
    }

    /// Raw slice of variable bindings, indexed by unification variable id.
    pub fn bindings(&self) -> &[Option<Ty>] {
        &self.bindings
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
        let old = self.bindings[v as usize].replace(t);
        if let Some(undo) = &mut self.undo {
            undo.push((v, old));
        }
        if let Some(trail) = &mut self.trail {
            trail.push(v);
        }
    }

    /// Run `f`, then undo what it did to the substitution: the bindings it
    /// made or changed, the variables it created and the row reorders it
    /// recorded. The cost is that of `f`'s own work, whatever the size of
    /// the substitution.
    pub fn probe<R>(&mut self, f: impl FnOnce(&mut Subst) -> R) -> R {
        self.undo_unless(f, |_| false)
    }

    /// Run `f`, and undo what it did ([`Subst::probe`]) if it fails.
    pub fn attempt<T, E>(&mut self, f: impl FnOnce(&mut Subst) -> Result<T, E>) -> Result<T, E> {
        self.undo_unless(f, Result::is_ok)
    }

    fn undo_unless<R>(&mut self, f: impl FnOnce(&mut Subst) -> R, keep: impl FnOnce(&R) -> bool) -> R {
        let (vars, rigids, reorders, too_large) = (self.bindings.len(), self.rigid_names.len(), self.reorders.len(), self.too_large.get());
        let trail = self.trail.as_ref().map(Vec::len);
        let outer = self.undo.replace(Vec::new());
        let r = f(self);
        let done = std::mem::replace(&mut self.undo, outer).unwrap_or_default();
        if keep(&r) {
            // An enclosing probe still undoes it.
            if let Some(undo) = &mut self.undo {
                undo.extend(done);
            }
            return r;
        }
        for (v, old) in done.into_iter().rev() {
            self.bindings[v as usize] = old;
        }
        self.bindings.truncate(vars);
        self.kinds.truncate(vars);
        self.limits.truncate(vars);
        self.spoilt.truncate(self.spoilt.partition_point(|v| (*v as usize) < vars));
        self.rigid_names.truncate(rigids);
        self.rigid_kinds.truncate(rigids);
        self.reorders.truncate(reorders);
        self.too_large.set(too_large);
        if let (Some(t), Some(n)) = (&mut self.trail, trail) {
            t.truncate(n);
        }
        r
    }

    pub fn new() -> Subst {
        Subst::default()
    }

    pub fn fresh(&mut self, kind: Kind) -> Ty {
        self.bindings.push(None);
        self.kinds.push(kind);
        self.limits.push(RowLimit::Any);
        Ty::Var((self.bindings.len() - 1) as u32)
    }

    /// The type of `sc` at fresh variables, its bounds not asked.
    pub fn instantiate(&mut self, sc: &Scheme) -> Ty {
        let args: Vec<Ty> = sc.kinds.iter().map(|k| self.fresh(*k)).collect();
        sc.ty.instantiate(&args)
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
        debug_assert!(!self.occurs(v, &t), "cyclic bind_var on ?{v}");
        self.limit_row(&t, self.limit(v));
        self.set_binding(v, t);
    }

    /// The limit on the row variable `v` is (bound to), if it still is one.
    fn limit(&self, v: u32) -> RowLimit {
        match self.shallow(&Ty::Var(v)) {
            Ty::Var(p) => self.limits[p as usize],
            _ => RowLimit::Any,
        }
    }

    /// Whether `v` is (bound to) a row variable that can hold no label but
    /// `Diverge` (see [`Subst::restrict_pure`] and [`Subst::fresh_declared_tail`]).
    pub fn is_pure(&self, v: u32) -> bool {
        self.limit(v) >= RowLimit::Pure
    }

    /// Make the open tail of row `t` pure: from now on it can hold no
    /// effect but `Diverge`.
    pub fn restrict_pure(&mut self, t: &Ty) {
        self.limit_row(t, RowLimit::Pure);
    }

    /// A fresh open tail for a row the program declares closed: it can take
    /// the hidden `Diverge` and nothing else, whatever it is unified with.
    pub fn fresh_declared_tail(&mut self) -> Ty {
        self.fresh_limited(Kind::EffectRow, RowLimit::Declared)
    }

    /// Whether `v` is (bound to) the open tail of a declared row
    /// ([`Subst::fresh_declared_tail`]).
    pub fn is_declared_tail(&self, v: u32) -> bool {
        self.limit(v) == RowLimit::Declared
    }

    fn fresh_limited(&mut self, kind: Kind, limit: RowLimit) -> Ty {
        let v = self.fresh(kind);
        *self.limits.last_mut().expect("just made") = limit;
        v
    }

    /// Hold the open tail of row `t` to `limit`, if it isn't already.
    fn limit_row(&mut self, t: &Ty, limit: RowLimit) {
        if limit == RowLimit::Any {
            return;
        }
        if let (_, Ty::Var(v)) = self.zonk(t).row_parts() {
            if self.limit(v) < limit {
                let p = self.fresh_limited(Kind::EffectRow, limit);
                self.set_binding(v, p);
            }
        }
    }

    /// Note that an error was reported about `t`: the types still unknown in
    /// it may stay so only because of that error, so they take no default.
    /// What one of them is later found to be is ordinary, but for its own
    /// unknown parts.
    pub fn spoil(&mut self, t: &Ty) {
        let mut vars = Vec::new();
        self.visit_shared(t, &mut |x| {
            if let Ty::Var(v) = x {
                if self.bindings[*v as usize].is_none() && self.kinds[*v as usize] == Kind::Type && !self.is_spoilt(*v) {
                    vars.push(*v);
                }
            }
            true
        });
        vars.sort_unstable();
        vars.dedup();
        // A new variable carries the note, so undoing the binding undoes it.
        for v in vars {
            self.spoilt.push(self.var_count());
            let p = self.fresh(Kind::Type);
            self.set_binding(v, p);
        }
    }

    pub fn is_spoilt(&self, v: u32) -> bool {
        self.spoilt.binary_search(&v).is_ok()
    }

    /// Make every unknown that an error left behind ([`Subst::spoil`]) and
    /// `keep` doesn't hold an error type, about which nothing is reported.
    pub fn settle_spoilt(&mut self, keep: &dyn Fn(&Ty) -> bool) {
        for v in self.spoilt.clone() {
            if self.bindings[v as usize].is_none() && !keep(&Ty::Var(v)) {
                self.set_binding(v, Ty::Error);
            }
        }
    }

    /// Bind row variable `v`, which has a limit, to `t`, which must fit it.
    fn bind_limited(&mut self, v: u32, t: Ty) -> Result<(), UnifyError> {
        let limit = self.limit(v);
        let (labels, tail) = self.zonk(&t).row_parts();
        if let Some((l, _)) = labels.into_iter().find(|(l, _)| l != DIVERGE) {
            return Err(UnifyError::MissingLabel(l, Ty::RowEmpty));
        }
        if limit == RowLimit::Declared && matches!(tail, Ty::Rigid(_) | Ty::Gen(_)) {
            return Err(UnifyError::Mismatch(Ty::RowEmpty, tail));
        }
        self.limit_row(&t, limit);
        self.set_binding(v, t);
        Ok(())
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

    /// Whether `t` (following bound variables) contains `Ty::Error`.
    pub fn has_error(&self, t: &Ty, clean: &mut HashSet<u32>) -> bool {
        fn go(s: &Subst, t: &Ty, clean: &mut HashSet<u32>, active: &mut HashSet<u32>) -> bool {
            match t {
                Ty::Error => true,
                Ty::Var(v) => {
                    if clean.contains(v) || !active.insert(*v) {
                        return false;
                    }
                    let err = match &s.bindings[*v as usize] {
                        Some(b) => go(s, b, clean, active),
                        None => false,
                    };
                    active.remove(v);
                    if !err {
                        clean.insert(*v);
                    }
                    err
                }
                Ty::Con(_, a) | Ty::Tuple(a) => a.iter().any(|x| go(s, x, clean, active)),
                Ty::Fn(p, r, e) => p.iter().any(|x| go(s, x, clean, active)) || go(s, r, clean, active) || go(s, e, clean, active),
                Ty::Record(r) => go(s, r, clean, active),
                Ty::RowExt(_, a, r) => a.iter().any(|x| go(s, x, clean, active)) || go(s, r, clean, active),
                Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty => false,
            }
        }
        go(self, t, clean, &mut HashSet::new())
    }

    /// Fully apply the substitution. A result larger than [`MAX_TYPE_NODES`]
    /// nodes or deeper than [`MAX_TYPE_DEPTH`] is `Ty::Error` (and recorded,
    /// see [`Subst::take_too_large`]).
    pub fn zonk(&self, t: &Ty) -> Ty {
        let Ok(z) = self.zonk_with(t, &mut || Ok::<(), std::convert::Infallible>(()));
        z
    }

    /// Resolve `t` through the substitution with the same walk and limits as
    /// [`Subst::zonk`], invoking `on_entry` once before each binding followed
    /// and once before each node visited. Returns `Err(e)` when `on_entry`
    /// stops the walk; a type past [`MAX_TYPE_NODES`] or [`MAX_TYPE_DEPTH`]
    /// records the overflow and returns `Ok(Ty::Error)`.
    #[inline]
    pub(crate) fn zonk_with<E, F>(&self, t: &Ty, on_entry: &mut F) -> Result<Ty, E>
    where
        F: FnMut() -> Result<(), E>,
    {
        let mut budget = MAX_TYPE_NODES;
        match self.zonk_in(t, &mut budget, 0, on_entry)? {
            Some(z) => Ok(z),
            None => {
                self.too_large.set(true);
                Ok(Ty::Error)
            }
        }
    }

    fn zonk_in<E, F>(
        &self,
        t: &Ty,
        budget: &mut usize,
        depth: usize,
        on_entry: &mut F,
    ) -> Result<Option<Ty>, E>
    where
        F: FnMut() -> Result<(), E>,
    {
        on_entry()?;
        if let Ty::Var(v) = t {
            return match &self.bindings[*v as usize] {
                Some(b) => self.zonk_in(b, budget, depth, on_entry),
                None => Ok(Some(t.clone())),
            };
        }
        if *budget == 0 || depth > MAX_TYPE_DEPTH {
            return Ok(None);
        }
        *budget -= 1;
        let d = depth + 1;
        let all = |xs: &[Ty], budget: &mut usize, on_entry: &mut F| -> Result<Option<Vec<Ty>>, E> {
            let mut out = Vec::new();
            for x in xs {
                match self.zonk_in(x, budget, d, on_entry)? {
                    Some(zx) => out.push(zx),
                    None => return Ok(None),
                }
            }
            Ok(Some(out))
        };
        Ok(Some(match t {
            Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => t.clone(),
            Ty::Con(c, a) => match all(a, budget, on_entry)? {
                Some(args) => Ty::Con(*c, args),
                None => return Ok(None),
            },
            Ty::Fn(p, r, e) => {
                let Some(p) = all(p, budget, on_entry)? else { return Ok(None) };
                let Some(r) = self.zonk_in(r, budget, d, on_entry)? else { return Ok(None) };
                let Some(e) = self.zonk_in(e, budget, d, on_entry)? else { return Ok(None) };
                Ty::Fn(p, Box::new(r), Box::new(e))
            }
            Ty::Tuple(a) => match all(a, budget, on_entry)? {
                Some(args) => Ty::Tuple(args),
                None => return Ok(None),
            },
            Ty::Record(r) => match self.zonk_in(r, budget, d, on_entry)? {
                Some(r) => Ty::Record(Box::new(r)),
                None => return Ok(None),
            },
            Ty::RowExt(l, a, r) => {
                let Some(a) = all(a, budget, on_entry)? else { return Ok(None) };
                // A row tail continues the same row: no extra depth.
                let Some(r) = self.zonk_in(r, budget, depth, on_entry)? else { return Ok(None) };
                Ty::RowExt(l.clone(), a, Box::new(r))
            }
        }))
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

    /// The row reorders recorded since the last call.
    pub fn take_reorders(&mut self) -> Vec<RowReorder> {
        std::mem::take(&mut self.reorders)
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
        // A variable on its own, as in most predicates.
        let mut cur = t;
        while let Ty::Var(v) = cur {
            match &self.bindings[*v as usize] {
                Some(b) => cur = b,
                None => {
                    if !out.contains(v) {
                        out.push(*v);
                    }
                    return;
                }
            }
        }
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
        // instead of re-walking both structures (review F1). Equal rows
        // need not be the same row: `y` may be `x` with `Diverge` repeated
        // on top, and then `y` is the one to link, or `x` would contain
        // itself.
        if let (Ok(()), Some(x), Some(y)) = (&r, la, lb) {
            let (from, to) = if self.row_reaches(y, x) { (y, x) } else { (x, y) };
            self.set_binding(from, Ty::Var(to));
        }
        r
    }

    /// Whether the row `from` is bound to has the variable `to` in its tail,
    /// however many labels and bound variables come first.
    fn row_reaches(&self, from: u32, to: u32) -> bool {
        let Some(mut cur) = self.bindings[from as usize].as_ref() else { return false };
        loop {
            cur = match cur {
                Ty::RowExt(_, _, tail) => tail,
                Ty::Var(v) if *v == to => return true,
                Ty::Var(v) => match &self.bindings[*v as usize] {
                    Some(b) => b,
                    None => return false,
                },
                _ => return false,
            };
        }
    }

    fn unify_shallow(&mut self, a: Ty, b: Ty) -> Result<(), UnifyError> {
        match (&a, &b) {
            (Ty::Error, t) | (t, Ty::Error) => {
                self.spoil(t);
                Ok(())
            }
            (Ty::Var(x), Ty::Var(y)) if x == y => Ok(()),
            (Ty::Var(x), other) | (other, Ty::Var(x)) => {
                if self.occurs(*x, other) {
                    return Err(UnifyError::Occurs(Ty::Var(*x), other.clone()));
                }
                if self.is_pure(*x) {
                    return self.bind_limited(*x, other.clone());
                }
                self.set_binding(*x, other.clone());
                if self.is_spoilt(*x) {
                    self.spoil(other);
                }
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
    /// row is extended with a new occurrence. Passing an occurrence that
    /// may not be [`Subst::label_args_distinct`] from `want` is recorded as
    /// a [`RowReorder`].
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
        if !is_field && (pick.is_some() || matches!(cur, Ty::Var(_))) {
            let upto = pick.unwrap_or(spine.len());
            for &j in candidates.iter().take_while(|j| **j < upto) {
                if !self.label_args_distinct(None, label, &spine[j].1, want) {
                    self.reorders.push(RowReorder { label: label.to_string(), passed: spine[j].1.clone(), taken: want.to_vec() });
                }
            }
        }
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
                if self.is_pure(v) && label != DIVERGE {
                    return Err(UnifyError::MissingLabel(label.to_string(), Ty::row(spine, cur)));
                }
                let rest = self.fresh_limited(self.kinds[v as usize], self.limit(v));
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

    /// Whether two argument lists of effect `label` give labels the running
    /// program tells apart, whatever their variables become. The run time
    /// matches labels by the arguments lowering gives them, which keep less
    /// than the checked types: an index (`Fin[n]`) is an `Int` and a
    /// half-precision scalar an `F32` ([`TyCon::carried_as`]), a function
    /// type keeps no effects, a capability handle no type arguments, and a
    /// tensor only its dtype and the size of each axis. What it keeps of an
    /// argument of a data type or effect is
    /// [`crate::tensor::lang::LabelArg`], the rule lowering follows too: a
    /// tensor parameter's exact dtype and index sets, and nothing of an
    /// argument of kind effect row. With `facts` (the program and its tensor parameters) the answer
    /// is exact for concrete types; without them, an argument whose
    /// treatment depends on a declaration is never told apart, so `false`
    /// may only mean "maybe". Rigid variables are never told apart either: a
    /// generic function's `a` and `b` may both become `Int`.
    pub fn label_args_distinct(&self, facts: LabelFacts, label: &str, a: &[Ty], b: &[Ty]) -> bool {
        if a.len() != b.len() {
            return true;
        }
        let eff = facts.and_then(|(r, _)| r.effect_by_label(label));
        a.iter().zip(b).enumerate().any(|(i, (x, y))| {
            let how = match (facts, eff) {
                (Some((r, tp)), Some(e)) => Carried::of(tp.effect_arg(r, e, i)),
                _ => Carried::Value,
            };
            self.carried_distinct(facts, how, x, y)
        })
    }

    fn carried_distinct(&self, facts: LabelFacts, how: Carried, a: &Ty, b: &Ty) -> bool {
        match how {
            Carried::Unknown => false,
            Carried::Value => self.values_distinct(facts, a, b),
            Carried::Exact => self.tensor_args_distinct(facts, a, b),
        }
    }

    /// Whether values of types `a` and `b` have different run-time types.
    fn values_distinct(&self, facts: LabelFacts, a: &Ty, b: &Ty) -> bool {
        let unit = |t: Ty| if matches!(&t, Ty::Tuple(xs) if xs.is_empty()) { Ty::unit() } else { t };
        let (a, b) = (unit(self.shallow(a)), unit(self.shallow(b)));
        let all = |xs: &[Ty], ys: &[Ty]| xs.len() != ys.len() || xs.iter().zip(ys).any(|(x, y)| self.values_distinct(facts, x, y));
        match (&a, &b) {
            (Ty::Con(c1, a1), Ty::Con(c2, a2)) => {
                // A capability handle is the device session's number or an
                // opaque handle of its effect: which, only the program says.
                let carried = |c: TyCon| match (c, facts) {
                    (TyCon::Cap(e), Some((r, _))) if crate::tensor::lang::is_device_session(r, e) => Some(TyCon::Int),
                    (TyCon::Cap(_), None) => None,
                    (c, _) => Some(c.carried_as()),
                };
                let (Some(k1), Some(k2)) = (carried(*c1), carried(*c2)) else { return false };
                if k1 != k2 {
                    return true;
                }
                match k1 {
                    TyCon::Array | TyCon::Cont => all(a1, a2),
                    TyCon::Tensor => self.tensors_distinct(facts, a1, a2),
                    TyCon::Adt(tid) => {
                        a1.len() != a2.len()
                            || a1.iter().zip(a2).enumerate().any(|(i, (x, y))| {
                                let how = match facts {
                                    None => Carried::Unknown,
                                    Some((r, tp)) => Carried::of(tp.type_arg(r, tid, i)),
                                };
                                self.carried_distinct(facts, how, x, y)
                            })
                    }
                    // Scalars have no arguments; a handle keeps none.
                    _ => false,
                }
            }
            (Ty::Tuple(x), Ty::Tuple(y)) => all(x, y),
            (Ty::Fn(p1, r1, _), Ty::Fn(p2, r2, _)) => all(p1, p2) || self.values_distinct(facts, r1, r2),
            (Ty::Record(_), Ty::Record(_)) => false,
            (x, y) => is_head(x) && is_head(y),
        }
    }

    /// Whether `a` and `b`, as arguments of a tensor parameter, have
    /// different run-time forms: a dtype, an index set (its size and its
    /// index type), a tuple of these, or a value type.
    fn tensor_args_distinct(&self, facts: LabelFacts, a: &Ty, b: &Ty) -> bool {
        use crate::tensor::lang::dtype_of_ty;
        #[derive(PartialEq)]
        enum Form {
            Dtype(crate::tensor::DType),
            Tuple,
            IndexSet,
            Value,
        }
        let form = |t: &Ty| -> Option<Form> {
            if !is_head(t) {
                return None;
            }
            Some(match t {
                t if dtype_of_ty(t).is_some() => Form::Dtype(dtype_of_ty(t)?),
                Ty::Tuple(xs) if !xs.is_empty() => Form::Tuple,
                Ty::Con(TyCon::Fin(_) | TyCon::DynFin, _) => Form::IndexSet,
                Ty::Con(TyCon::Adt(tid), _) => match facts {
                    Some((r, _)) if crate::tensor::lang::is_ix_enum(r, *tid) => Form::IndexSet,
                    Some(_) => Form::Value,
                    None => return None,
                },
                _ => Form::Value,
            })
        };
        let (a, b) = (self.shallow(a), self.shallow(b));
        match (form(&a), form(&b)) {
            (Some(Form::Tuple), Some(Form::Tuple)) => {
                let (Ty::Tuple(x), Ty::Tuple(y)) = (&a, &b) else { return false };
                x.len() != y.len() || x.iter().zip(y).any(|(p, q)| self.tensor_args_distinct(facts, p, q))
            }
            (Some(Form::IndexSet), Some(Form::IndexSet)) => self.axis_sizes_distinct(facts, &a, &b) || self.values_distinct(facts, &a, &b),
            (Some(Form::Value), Some(Form::Value)) => self.values_distinct(facts, &a, &b),
            (Some(x), Some(y)) => x != y,
            _ => false,
        }
    }

    /// Whether tensors `Tensor[args]` of the two argument lists have
    /// different run-time types: the run time keeps a tensor's dtype and
    /// the size of each axis, not the index sets themselves.
    fn tensors_distinct(&self, facts: LabelFacts, a: &[Ty], b: &[Ty]) -> bool {
        let dtype = |t: Option<&Ty>| {
            let t = self.shallow(t?);
            is_head(&t).then(|| crate::tensor::lang::dtype_of_ty(&t).unwrap_or(crate::tensor::DType::F64))
        };
        if let (Some(x), Some(y)) = (dtype(a.first()), dtype(b.first())) {
            if x != y {
                return true;
            }
        }
        let axes = |t: Option<&Ty>| match self.shallow(t?) {
            Ty::Tuple(xs) => Some(xs),
            Ty::Con(TyCon::Unit, _) => Some(vec![]),
            t if is_head(&t) => Some(vec![t]),
            _ => None,
        };
        match (axes(a.get(1)), axes(b.get(1))) {
            (Some(x), Some(y)) => x.len() != y.len() || x.iter().zip(&y).any(|(p, q)| self.axis_sizes_distinct(facts, p, q)),
            _ => false,
        }
    }

    /// Whether two axes of a shape have different run-time sizes: a static
    /// index set's size is a count, a runtime set's and any other type's
    /// is negative.
    fn axis_sizes_distinct(&self, facts: LabelFacts, a: &Ty, b: &Ty) -> bool {
        let size = |t: &Ty| -> Option<Option<u64>> {
            let t = self.shallow(t);
            match &t {
                Ty::Con(TyCon::Fin(n), _) => Some(Some(*n)),
                Ty::Con(TyCon::Adt(tid), _) => match facts {
                    Some((r, _)) if crate::tensor::lang::is_ix_enum(r, *tid) => Some(Some(r.ty(*tid).ctors.len() as u64)),
                    Some(_) => Some(None),
                    None => None,
                },
                t if is_head(t) => Some(None),
                _ => None,
            }
        };
        match (size(a), size(b)) {
            (Some(Some(m)), Some(Some(n))) => m != n,
            (Some(Some(_)), Some(None)) | (Some(None), Some(Some(_))) => true,
            _ => false,
        }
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
    /// Print the hidden `Foreign~unsync` label (for API hashes, which must
    /// see every label); messages leave it out, as source can't write it.
    hidden_labels: bool,
    /// Name a type declared outside `std` by its module path (`geo::Point`),
    /// and an entry-module type that shadows a `std` one as `main::T`.
    qualify_user_types: bool,
}

/// Limits for the structured description of a type in a diagnostic
/// (review F1): at most this many nested nodes get their own description,
/// and a nested node's `display` is cut to this many bytes, so the JSON for
/// one error about a huge type stays small.
pub const MAX_DESC_NODES: usize = 32;
pub const MAX_DESC_DISPLAY: usize = 160;

impl<'a> TyPrinter<'a> {
    pub fn new(r: &'a Resolved, s: &'a Subst) -> TyPrinter<'a> {
        TyPrinter { r, s, names: HashMap::new(), next_ty: 0, next_row: 0, gen_names: vec![], desc_left: 0, hidden_labels: false, qualify_user_types: false }
    }

    pub fn with_hidden_labels(mut self) -> Self {
        self.hidden_labels = true;
        self
    }

    /// The labels of a row as messages show them: without the hidden ones.
    fn shown_labels(&self, t: &Ty) -> (Vec<(String, Vec<Ty>)>, Ty) {
        let (mut labels, tail) = t.row_parts();
        if !self.hidden_labels {
            labels.retain(|(l, _)| l != FOREIGN_UNSYNC);
        }
        // A pure row (`Pure[e]` at a call, a declared row's tail) can add
        // no effect to show.
        match tail {
            Ty::Var(v) if self.s.is_pure(v) => (labels, Ty::RowEmpty),
            tail => (labels, tail),
        }
    }

    /// Print user types by their qualified names.
    pub fn qualified(mut self) -> Self {
        self.qualify_user_types = true;
        self
    }

    fn adt_name(&self, id: TypeId) -> String {
        let ti = self.r.ty(id);
        let m = &self.r.modules[ti.module];
        if !self.qualify_user_types || m.is_std() {
            ti.name.clone()
        } else if !m.path.is_empty() {
            format!("{}::{}", m.path.join("::"), ti.name)
        } else if self.r.std_type(&ti.name).is_some() {
            format!("main::{}", ti.name)
        } else {
            ti.name.clone()
        }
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
                    TyCon::Adt(id) => self.adt_name(*id),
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
        let (mut labels, tail) = self.shown_labels(t);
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
        let local_state = self.r.effect(self.r.local_state_effect).label.as_str();
        let mut parts: Vec<String> = folded;
        parts.extend(labels
            .iter()
            .map(|(l, a)| {
                let (_, inst) = label_base(l);
                let base = label_name(l);
                let (a, instance) = if inst && !a.is_empty() { (&a[..a.len() - 1], a.last()) } else { (&a[..], None) };
                // A captured `var`'s scoped state is named by the `var`.
                if let Some(i) = instance.filter(|_| label_base(l).0 == local_state) {
                    return format!("var {}", self.ty_z(i));
                }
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
                let (mut labels, tail) = self.shown_labels(t);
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
    fn a_probe_leaves_the_substitution_as_it_was() {
        let mut s = Subst::new();
        let (a, b, c) = (s.fresh_ty(), s.fresh_ty(), s.fresh_ty());
        s.unify(&a, &Ty::array(b.clone())).unwrap();
        s.unify(&c, &Ty::array(Ty::int())).unwrap();
        let before = (s.var_count(), s.zonk(&a), s.zonk(&b), s.zonk(&c));
        let (was, mark) = s.trail_start();
        // Unifying `a` with `c` binds `b` and links the bound `a` to `c`.
        let ok = s.probe(|s| {
            let row = s.fresh_erow();
            s.unify(&a, &c).is_ok() && s.unify(&row, &Ty::RowEmpty).is_ok()
        });
        assert!(ok);
        assert_eq!((s.var_count(), s.zonk(&a), s.zonk(&b), s.zonk(&c)), before);
        assert!(s.trail_since(mark).is_empty());
        s.trail_end(was);
    }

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
    fn rows_equal_up_to_a_repeated_diverge_unify_in_either_order() {
        let diverge = |tail: &Ty| Ty::RowExt(DIVERGE.into(), vec![], Box::new(tail.clone()));
        for flip in [false, true] {
            let mut s = Subst::new();
            let (f, v, r) = (s.fresh_erow(), s.fresh_erow(), s.fresh_erow());
            s.unify(&f, &diverge(&r)).unwrap();
            s.unify(&v, &diverge(&f)).unwrap();
            if flip { s.unify(&v, &f) } else { s.unify(&f, &v) }.unwrap();
            assert_eq!((s.zonk(&f), s.zonk(&v)), (diverge(&r), diverge(&r)), "flip: {flip}");
        }
    }

    #[test]
    fn recursive_row_rejected() {
        let mut s = Subst::new();
        let r = s.fresh_erow();
        let a = Ty::RowExt("A".into(), vec![], Box::new(r.clone()));
        let b = Ty::RowExt("B".into(), vec![], Box::new(r));
        assert!(s.unify(&a, &b).is_err());
    }

    #[test]
    fn zonk_with_matches_zonk_and_counts_every_entry() {
        struct Rng(u64);
        impl Rng {
            fn next(&mut self) -> u64 {
                let mut x = self.0;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.0 = x;
                x
            }
            fn pick(&mut self, n: usize) -> usize {
                (self.next() as usize) % n
            }
        }

        fn gen_ty(rng: &mut Rng, vars: &[Ty], depth: usize) -> Ty {
            let max_kind = if depth >= 3 { 6 } else { 11 };
            match rng.pick(max_kind) {
                0 => Ty::int(),
                1 => Ty::bool(),
                2 => Ty::Rigid(rng.pick(4) as u32),
                3 => Ty::Gen(rng.pick(4) as u32),
                4 => Ty::Error,
                5 => vars[rng.pick(vars.len())].clone(),
                6 => {
                    let n = rng.pick(3);
                    let args = (0..n).map(|_| gen_ty(rng, vars, depth + 1)).collect();
                    Ty::Con(TyCon::Array, args)
                }
                7 => {
                    let n = rng.pick(4);
                    let items = (0..n).map(|_| gen_ty(rng, vars, depth + 1)).collect();
                    Ty::Tuple(items)
                }
                8 => {
                    let n = rng.pick(3);
                    let ps = (0..n).map(|_| gen_ty(rng, vars, depth + 1)).collect();
                    let ret = gen_ty(rng, vars, depth + 1);
                    let row = gen_row(rng, vars, depth + 1);
                    Ty::Fn(ps, Box::new(ret), Box::new(row))
                }
                9 => Ty::Record(Box::new(gen_row(rng, vars, depth + 1))),
                _ => gen_row(rng, vars, depth + 1),
            }
        }

        fn gen_row(rng: &mut Rng, vars: &[Ty], depth: usize) -> Ty {
            let labels = ["A", "B", ".a", ".b"];
            let len = rng.pick(4);
            let mut cur = match rng.pick(3) {
                0 => Ty::RowEmpty,
                1 => vars[rng.pick(vars.len())].clone(),
                _ => Ty::Gen(rng.pick(3) as u32),
            };
            for _ in 0..len {
                let name = labels[rng.pick(labels.len())].to_string();
                let arg = gen_ty(rng, vars, depth + 1);
                cur = Ty::RowExt(name, vec![arg], Box::new(cur));
            }
            cur
        }

        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut s = Subst::new();
        let mut vars = Vec::new();
        for _ in 0..16 {
            vars.push(s.fresh_ty());
        }
        // Leave vars[0..4] unbound, chain vars[4] -> vars[5] -> vars[6] -> Tuple([vars[0], Int]),
        // and bind vars[7..12] to generated non-cyclic types referencing lower-index variables.
        s.bind_var(6, Ty::Tuple(vec![vars[0].clone(), Ty::int()]));
        s.bind_var(5, vars[6].clone());
        s.bind_var(4, vars[5].clone());
        for i in 7..12 {
            let rhs = gen_ty(&mut rng, &vars[..i], 1);
            s.bind_var(i as u32, rhs);
        }

        // Build a DAG variable whose expansion exceeds MAX_TYPE_NODES.
        let mut big = s.fresh_ty();
        s.bind_var(
            match big {
                Ty::Var(v) => v,
                _ => unreachable!(),
            },
            Ty::Tuple(vec![Ty::int(), Ty::int()]),
        );
        for _ in 0..16 {
            let next = s.fresh_ty();
            let v = match next {
                Ty::Var(v) => v,
                _ => unreachable!(),
            };
            s.bind_var(v, Ty::Tuple(vec![big.clone(), big.clone()]));
            big = next;
        }

        // Build a deep chain exceeding MAX_TYPE_DEPTH.
        let mut deep = Ty::int();
        for _ in 0..(MAX_TYPE_DEPTH + 4) {
            deep = Ty::Tuple(vec![deep]);
        }

        let mut cases: Vec<Ty> = Vec::with_capacity(320);
        cases.push(vars[0].clone()); // unbound variable
        cases.push(vars[4].clone()); // binding chain ending in tuple with unbound var
        cases.push(big.clone()); // past MAX_TYPE_NODES
        cases.push(deep); // past MAX_TYPE_DEPTH
        for _ in 0..300 {
            cases.push(gen_ty(&mut rng, &vars, 0));
        }

        for ty in &cases {
            s.take_too_large();
            let z_plain = s.zonk(ty);
            let f_plain = s.take_too_large();
            let Ok(z_with) = s.zonk_with(ty, &mut || Ok::<(), std::convert::Infallible>(()));
            let f_with = s.take_too_large();
            assert_eq!(z_with, z_plain);
            assert_eq!(f_with, f_plain);
        }

        // Confirm `zonk` and `zonk_with` both set `too_large` on a type past MAX_TYPE_NODES.
        s.take_too_large();
        assert_eq!(s.zonk(&big), Ty::Error);
        assert!(s.take_too_large());
        let Ok(z_big) = s.zonk_with(&big, &mut || Ok::<(), std::convert::Infallible>(()));
        assert_eq!(z_big, Ty::Error);
        assert!(s.take_too_large());

        // Hand-counted type: 4 bindings followed + 8 nodes visited = 12 entries.
        let mut sc = Subst::new();
        let v_free = sc.fresh_ty();
        let v_leaf = sc.fresh_ty();
        let v_chain_1 = sc.fresh_ty();
        let v_chain_2 = sc.fresh_ty();
        let v_root = sc.fresh_ty();
        sc.bind_var(1, Ty::bool());
        sc.bind_var(3, Ty::int());
        sc.bind_var(2, v_chain_2);
        let rec = Ty::Record(Box::new(Ty::RowExt(
            ".a".into(),
            vec![Ty::int()],
            Box::new(Ty::RowEmpty),
        )));
        sc.bind_var(4, Ty::Tuple(vec![v_chain_1, v_leaf, v_free, rec]));

        let expected = sc.zonk(&v_root);
        let mut count = 0usize;
        let full = sc.zonk_with(&v_root, &mut || {
            count += 1;
            Ok::<(), ()>(())
        });
        assert_eq!(full, Ok(expected.clone()));
        assert_eq!(count, 12);

        for limit in 0..count {
            let mut left = limit;
            let stopped = sc.zonk_with(&v_root, &mut || {
                if left == 0 {
                    Err(())
                } else {
                    left -= 1;
                    Ok(())
                }
            });
            assert_eq!(stopped, Err(()), "expected stop at limit={limit}");
        }
        let mut left = count;
        let exact = sc.zonk_with(&v_root, &mut || {
            if left == 0 {
                Err(())
            } else {
                left -= 1;
                Ok(())
            }
        });
        assert_eq!(exact, Ok(expected));
        assert_eq!(left, 0);
    }

    #[test]
    fn zonk_resolves_row_tail_at_same_depth() {
        let len = MAX_TYPE_DEPTH + 8;
        let mut closed = Ty::RowEmpty;
        for i in (0..len).rev() {
            closed = Ty::RowExt(format!("L{i}"), vec![Ty::int()], Box::new(closed));
        }

        let mut s = Subst::new();
        let z_closed = s.zonk(&closed);
        assert_eq!(z_closed, closed);
        assert!(!s.take_too_large());

        let tail_var = s.fresh_erow();
        let tail_id = match tail_var {
            Ty::Var(v) => v,
            _ => unreachable!(),
        };
        let mut open = tail_var;
        for i in (0..len).rev() {
            open = Ty::RowExt(format!("L{i}"), vec![Ty::int()], Box::new(open));
        }
        s.bind_var(tail_id, Ty::RowEmpty);

        let z_open = s.zonk(&open);
        assert_eq!(z_open, closed);
        assert!(!s.take_too_large());
    }
}
