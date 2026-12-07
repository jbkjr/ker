//! Bidirectional Hindley–Milner inference with effect rows, traits,
//! handlers, totality, exhaustiveness and typed holes.

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::diag::{Diagnostic, HoleCandidate, HoleGoal, RepairEdit, Severity};
use crate::exhaust;
use crate::resolve::*;
use crate::span::{SourceId, Span};
use crate::totality::{DivKey, DivReason};
use crate::types::*;

/// What a name or operator was resolved to, plus the type it was used at.
#[derive(Clone, Debug)]
pub struct Inst {
    pub target: Target,
    /// Instantiated type of the target at this use (for operators, the
    /// operator's function type).
    pub ty: Ty,
}

/// How a receiver dot-call `x.f(args)` was resolved (PLAN_V1 §2.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DotCall {
    /// `f` names a function `Type::f(x, args)` (or a `std` head-type
    /// function) taking the receiver first.
    Fn(ValueRef),
    /// `f` is a trait method on the receiver's head type.
    Method(TraitId, u32),
}

/// A type's `invariant` / `spec invariant` clause, checked as a pure `Bool`
/// with the fields in scope.
#[derive(Clone, Debug)]
pub struct InvariantInfo {
    pub type_id: TypeId,
    pub expr: NodeId,
    /// `spec invariant`: checked in test/debug builds, erased in release,
    /// never assumed.
    pub spec: bool,
    /// O(1) and non-recursive (no loops, lambdas or calls to recursive
    /// definitions), so it can be checked at every construction.
    pub cheap: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Target {
    Value(ValueRef),
    /// Structural comparison `== != < <= > >=`.
    Compare(BinOp),
}

#[derive(Clone, Debug)]
pub struct HandlerInfo {
    pub effect: Option<EffectId>,
    pub effect_args: Vec<Ty>,
    pub state_ty: Option<Ty>,
    pub body_ty: Ty,
    pub result_ty: Ty,
    /// The row the handler runs in (outer effects).
    pub outer_row: Ty,
}

/// Everything later stages need from type checking.
#[derive(Debug, Default)]
pub struct Typed {
    pub schemes: HashMap<DefId, Scheme>,
    /// For each generic def, the variables (as they appear in recorded
    /// types) that correspond to `Gen(0..n)` of its scheme.
    pub generic_vars: HashMap<DefId, Vec<Ty>>,
    pub def_types: HashMap<DefId, Ty>,
    pub expr_types: HashMap<NodeId, Ty>,
    pub binder_types: HashMap<NodeId, Ty>,
    pub pat_types: HashMap<NodeId, Ty>,
    pub insts: HashMap<NodeId, Inst>,
    pub handlers: HashMap<NodeId, HandlerInfo>,
    /// `with` statement expr id → (type of the trailing lambda, call result).
    pub with_info: HashMap<NodeId, (Ty, Ty)>,
    /// Final effect row of each function definition.
    pub fn_rows: HashMap<DefId, Ty>,
    pub holes: Vec<HoleGoal>,
    pub div_reasons: HashMap<DefId, String>,
    pub ctor_schemes: Vec<Scheme>,
    pub op_schemes: Vec<Scheme>,
    pub builtin_schemes: Vec<Scheme>,
    pub method_schemes: HashMap<(TraitId, u32), Scheme>,
    pub impl_heads: HashMap<ImplId, Scheme>,
    pub negative_types: HashSet<TypeId>,
    pub self_ref_effects: HashSet<EffectId>,
    /// Generalized local `fn` binder → its quantified variables (review
    /// S13). Each use instantiates them afresh.
    pub local_schemes: HashMap<NodeId, Vec<u32>>,
    /// Use of a generalized local `fn` (expression id) → the types its
    /// quantified variables take there (in `local_schemes` order).
    pub local_insts: HashMap<NodeId, Vec<Ty>>,
    /// Effect elaboration (PLAN_V1 §1.2, skip-depth 1): call expression
    /// (for `with f(args); rest`, the `with` call expression) → the labels
    /// its callee's row is lifted past over a rigid tail (`Mask[L]`), each
    /// with its full identity `(EffectId, type args, instance)`, in ambient
    /// row order (one entry per label occurrence).
    pub masks: HashMap<NodeId, Vec<EffectLabel>>,
    /// Call (or `with`) expression → labels contracted at the call site
    /// (`Dup[L]`: the instantiated row repeats a label the ambient row has
    /// once), one entry per contracted occurrence.
    pub dups: HashMap<NodeId, Vec<EffectLabel>>,
    /// Fable Twist B: what crosses each `with` continuation (keyed by the
    /// `with` call expression id). Absent: nothing crosses (pure fast path).
    pub with_crossings: HashMap<NodeId, WithCrossing>,
    /// Handlers with a `state` (a clause-scoped `var`; `resume(v)` takes
    /// only the result), keyed by the `handle` expression id.
    pub state_var_handlers: HashSet<NodeId>,
    /// Fable Twist C: call expression → error types `t` of `Throw[t]`
    /// labels converted to the declared `Throw[Error]` through `ToError[t]`.
    pub throw_conversions: HashMap<NodeId, Vec<Ty>>,
    /// Fable Twist C witnesses: for each function whose declared row has
    /// `Throw[Error]`, the exact error types `t` (in first-use order, no
    /// repeats) its body converts through `ToError[t]`. Wave 3 lowers each
    /// to one conversion handler at that function's boundary.
    pub throw_witnesses: HashMap<DefId, Vec<Ty>>,
    /// Receiver dot-calls `x.f(args)` (call expression id) that are not
    /// field reads.
    pub dot_calls: HashMap<NodeId, DotCall>,
    pub invariants: Vec<InvariantInfo>,
    /// `for` loops (expression id) → the element type.
    pub for_items: HashMap<NodeId, Ty>,
    pub subst: Subst,
    pub diagnostics: Vec<Diagnostic>,
}

/// A resolved trait instance for a concrete type.
#[derive(Clone, Debug, PartialEq)]
pub enum Instance {
    /// Compiler-provided (`Num[Int]`, `Concat[String]`, structural traits...).
    Builtin,
    /// A user/prelude `impl`, with its type-variable instantiation.
    Impl(ImplId, Vec<Ty>),
}

/// One-way matching of a `Gen`-pattern against a type. Rows are matched
/// label by label and tails are ignored.
pub fn match_gen(pat: &Ty, ty: &Ty, out: &mut Vec<Option<Ty>>) -> bool {
    match (pat, ty) {
        (Ty::Gen(i), t) => {
            let i = *i as usize;
            if out.len() <= i {
                out.resize(i + 1, None);
            }
            match &out[i] {
                Some(prev) => prev == t || matches!(t, Ty::RowEmpty | Ty::RowExt(..)),
                None => {
                    out[i] = Some(t.clone());
                    true
                }
            }
        }
        (Ty::Con(c1, a1), Ty::Con(c2, a2)) => c1 == c2 && a1.len() == a2.len() && a1.iter().zip(a2).all(|(x, y)| match_gen(x, y, out)),
        (Ty::Tuple(a1), Ty::Tuple(a2)) => a1.len() == a2.len() && a1.iter().zip(a2).all(|(x, y)| match_gen(x, y, out)),
        (Ty::Fn(p1, r1, e1), Ty::Fn(p2, r2, e2)) => {
            p1.len() == p2.len() && p1.iter().zip(p2).all(|(x, y)| match_gen(x, y, out)) && match_gen(r1, r2, out) && {
                match_gen(e1, e2, out);
                true
            }
        }
        (Ty::Record(r1), Ty::Record(r2)) => {
            // Records are structural: every field of the pattern must be
            // present, and a closed pattern admits no extra fields (A11:
            // `impl T[{x: Int}]` must not answer for `{y: Int}`).
            let (l1, t1) = r1.row_parts();
            let (l2, t2) = r2.row_parts();
            for (l, a) in &l1 {
                match l2.iter().find(|(x, _)| x == l) {
                    Some((_, b)) => {
                        if a.len() != b.len() || !a.iter().zip(b).all(|(x, y)| match_gen(x, y, out)) {
                            return false;
                        }
                    }
                    None => return false,
                }
            }
            let extra: Vec<(String, Vec<Ty>)> = l2.into_iter().filter(|(l, _)| !l1.iter().any(|(x, _)| x == l)).collect();
            match t1 {
                Ty::Gen(_) => match_gen(&t1, &Ty::row(extra, t2), out),
                Ty::RowEmpty => extra.is_empty(),
                _ => true,
            }
        }
        (Ty::RowExt(..), _) | (Ty::RowEmpty, _) => {
            let (l1, t1) = pat.row_parts();
            let (l2, _) = ty.row_parts();
            for (l, a) in &l1 {
                if let Some((_, b)) = l2.iter().find(|(x, _)| x == l) {
                    for (x, y) in a.iter().zip(b) {
                        if !match_gen(x, y, out) {
                            return false;
                        }
                    }
                }
            }
            if let Ty::Gen(_) = t1 {
                // Row variable: bind to the remaining labels (best effort).
                let rest: Vec<(String, Vec<Ty>)> = l2.into_iter().filter(|(l, _)| !l1.iter().any(|(x, _)| x == l)).collect();
                match_gen(&t1, &Ty::row(rest, Ty::RowEmpty), out);
            }
            true
        }
        (Ty::Error, _) | (_, Ty::Error) => true,
        (a, b) => a == b,
    }
}

impl Typed {
    /// `Throw[Int]`, `Cap@s`: an elaboration label as written in messages.
    pub fn show_label(&self, r: &Resolved, l: &EffectLabel) -> String {
        let mut p = TyPrinter::new(r, &self.subst);
        let mut out = r.effect(l.effect).name.clone();
        if !l.args.is_empty() {
            let a: Vec<String> = l.args.iter().map(|t| p.ty(t)).collect();
            out = format!("{}[{}]", out, a.join(", "));
        }
        if let Some(i) = &l.instance {
            out = format!("{}@{}", out, p.ty(i));
        }
        out
    }

    /// Find the instance of `tr` for a concrete (variable-free) type.
    pub fn instance_for(&self, r: &Resolved, tr: TraitId, ty: &Ty) -> Option<Instance> {
        let trait_info = r.trait_(tr);
        if trait_info.structural {
            // An owner's hand-written impl replaces the derived instance.
            if let Some(i) = self.explicit_instance(r, tr, ty) {
                return Some(i);
            }
            return if ty.contains_fn() { None } else { Some(Instance::Builtin) };
        }
        if builtin_instance(r, tr, ty).is_some() {
            return Some(Instance::Builtin);
        }
        self.explicit_instance(r, tr, ty)
    }

    /// The user impl of `tr` whose head matches `ty`, if any.
    fn explicit_instance(&self, r: &Resolved, tr: TraitId, ty: &Ty) -> Option<Instance> {
        for imp in &r.impls {
            if imp.trait_id != Some(tr) {
                continue;
            }
            let head = self.impl_heads.get(&imp.id)?;
            let mut args = Vec::new();
            if match_gen(&head.ty, ty, &mut args) {
                let args = (0..head.kinds.len()).map(|i| args.get(i).cloned().flatten().unwrap_or(Ty::unit())).collect();
                return Some(Instance::Impl(imp.id, args));
            }
        }
        None
    }

    /// Whether `ty` mentions (at its head too unless `below_head`) a type
    /// whose owner replaced the derived core trait `tr` (`Eq`, `Ord`,
    /// `Show`, ...) with a hand-written impl. The derived structural
    /// runtime operations can't call such an impl yet.
    pub fn mentions_core_override(&self, r: &Resolved, tr: TraitId, ty: &Ty, below_head: bool) -> bool {
        let mut found = false;
        let mut first = true;
        ty.walk(&mut |t| {
            let head = std::mem::replace(&mut first, false);
            if found || (head && below_head) {
                return;
            }
            if let Ty::Con(TyCon::Adt(_), _) = t {
                found |= matches!(self.explicit_instance(r, tr, t), Some(Instance::Impl(..)));
            }
        });
        found
    }

    /// Scheme of a value reference (for instance matching during lowering).
    pub fn scheme_of(&self, v: ValueRef) -> Option<&Scheme> {
        match v {
            ValueRef::Def(d) => self.schemes.get(&d),
            ValueRef::Ctor(c) => self.ctor_schemes.get(c.index()),
            ValueRef::Op(o) => self.op_schemes.get(o.index()),
            ValueRef::Builtin(b) => self.builtin_schemes.get(b.index()),
            ValueRef::Method(t, i) => self.method_schemes.get(&(t, i)),
        }
    }
}

/// Builtin trait instances: sub-goals (types that must also satisfy the trait).
fn builtin_instance(r: &Resolved, tr: TraitId, ty: &Ty) -> Option<Vec<Ty>> {
    let name = r.trait_(tr).name.as_str();
    if !r.modules[r.trait_(tr).module].is_std() && !r.trait_(tr).structural {
        return None;
    }
    let std_adt = std_adt_name(r, ty);
    match (name, ty) {
        ("Iterable", Ty::Con(TyCon::Array, _)) => Some(vec![]),
        ("Iterable", _) if matches!(std_adt, Some("List" | "Dict" | "Set" | "SortedDict" | "SortedSet")) => Some(vec![]),
        ("Iterator", Ty::Con(TyCon::Adt(_), _)) if std_adt == Some("Cursor") => Some(vec![]),
        ("Index" | "IndexSet", Ty::Con(TyCon::Array, _)) => Some(vec![]),
        ("Index" | "IndexSet", _) if matches!(std_adt, Some("Dict" | "SortedDict")) => Some(vec![]),
        // Arithmetic (v0.2a): `+ - *` on every numeric scalar, unary `-` on
        // the signed ones, `/` and `Real` only on floats (never `Div[Int]`:
        // `7 / 2` stays `E_INT_DIV`), and literals at every numeric scalar.
        ("Add" | "Sub" | "Mul" | "FromInt", Ty::Con(c, _)) if c.is_numeric() => Some(vec![]),
        ("Neg", Ty::Con(c, _)) if c.is_numeric() && !c.is_unsigned() => Some(vec![]),
        ("Div" | "Real" | "FromFloat", Ty::Con(TyCon::Float | TyCon::F32, _)) => Some(vec![]),
        // Explicit overflow behavior on the fixed-width integers (`Int`'s
        // `Checked`/`Saturating` are ordinary prelude impls).
        ("Wrapping", Ty::Con(c, _)) if c.is_integer() => Some(vec![]),
        ("Checked" | "Saturating", Ty::Con(c, _)) if c.is_integer() && *c != TyCon::Int => Some(vec![]),
        ("Concat", Ty::Con(TyCon::String, _)) => Some(vec![]),
        ("Concat", Ty::Con(TyCon::Array, _)) => Some(vec![]),
        _ => None,
    }
}

/// A numeric literal, possibly negated (`3`, `2.5`, `-1`).
fn is_num_literal(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Int(_) | ExprKind::Float(_) => true,
        ExprKind::Unary(UnOp::Neg, x) => matches!(x.kind, ExprKind::Int(_) | ExprKind::Float(_)),
        _ => false,
    }
}

/// `std` functions that dispatch on the head type of their first argument
/// (`map(xs, f)` on a `List` is `list::map(xs, f)`).
const HEAD_REDIRECTS: [&str; 9] = ["map", "filter", "fold", "any", "all", "len", "to_array", "to_list", "sort"];

/// The name of a `std` data type at the head of `ty`.
fn std_adt_name<'a>(r: &'a Resolved, ty: &Ty) -> Option<&'a str> {
    match ty {
        Ty::Con(TyCon::Adt(tid), _) if r.modules[r.ty(*tid).module].is_std() => Some(r.ty(*tid).name.as_str()),
        _ => None,
    }
}

/// Associated types of the built-in instances: `Iterable` (`Item`, `Iter`),
/// `Iterator` (`Item`) and `Index` (`Key`, `Val`).
fn builtin_assoc(r: &Resolved, tr: TraitId, name: &str, ty: &Ty) -> Option<Ty> {
    let ti = r.trait_(tr);
    if !r.modules[ti.module].is_std() {
        return None;
    }
    let std_adt = std_adt_name(r, ty);
    let args: &[Ty] = match ty {
        Ty::Con(_, a) => a,
        _ => &[],
    };
    let pair = || Ty::Tuple(vec![args[0].clone(), args[1].clone()]);
    match (ti.name.as_str(), name) {
        ("Iterable", "Item") => match (ty, std_adt) {
            (Ty::Con(TyCon::Array, _), _) | (_, Some("List" | "Set" | "SortedSet")) => Some(args[0].clone()),
            (_, Some("Dict" | "SortedDict")) => Some(pair()),
            _ => None,
        },
        ("Iterable", "Iter") => {
            builtin_instance(r, tr, ty)?;
            let cursor = r.types.iter().find(|t| t.name == "Cursor" && r.modules[t.module].is_std())?;
            Some(Ty::Con(TyCon::Adt(cursor.id), vec![ty.clone()]))
        }
        ("Iterator", "Item") if std_adt == Some("Cursor") => {
            let it = r.trait_named("Iterable")?;
            builtin_assoc(r, it, "Item", &args[0])
        }
        ("Index" | "IndexSet", "Key") => match (ty, std_adt) {
            (Ty::Con(TyCon::Array, _), _) => Some(Ty::int()),
            (_, Some("Dict" | "SortedDict")) => Some(args[0].clone()),
            _ => None,
        },
        ("Index" | "IndexSet", "Val") => match (ty, std_adt) {
            (Ty::Con(TyCon::Array, _), _) => Some(args[0].clone()),
            (_, Some("Dict" | "SortedDict")) => Some(args[1].clone()),
            _ => None,
        },
        _ => None,
    }
}

#[derive(Clone, Debug)]
enum EffCtx {
    Fn { name: String, ret_end: Option<usize>, row: Option<RowExpr>, local: bool },
    Contract(ContractKind),
    /// The condition of an `assert` (pure and total, like contracts).
    Assert,
    Test(String),
    Prop(String),
    Let(String),
    Lambda,
}

#[derive(Clone, Debug)]
enum Origin {
    BinOp { op: BinOp, expr: Span, lhs: Span, rhs: Span },
    /// A compound assignment `x op= v`.
    Compound { op: BinOp, span: Span },
    Use(String),
    Bound,
}

/// Review D2: longest chain of impl bounds the solver follows for one
/// constraint (a structural constraint needs one level per level of type
/// nesting; source types nest at most about as deep as the parser's limit),
/// also the longest chain of impls one dispatch use selects (review D1) ...
const MAX_GOAL_DEPTH: usize = 256;
/// ... and the most goals it expands for one constraint.
const MAX_GOAL_STEPS: usize = 4096;

/// A polymorphic numeric literal (`3` is `from_int(3)`, `2.5` is
/// `from_float(2.5)`) awaiting its type: an `OpGoal` that is solved once the
/// definition is checked, so `3.0 * x * x - 2.0 * x + 1.0` works at `Float`
/// and at a user `Dual` alike. Unconstrained literals default to `Int`
/// (`Float` when any float literal shares the type); variables are never
/// coerced.
#[derive(Clone, Debug)]
struct LitGoal {
    id: NodeId,
    ty: Ty,
    float: bool,
    span: Span,
    source: SourceId,
}

#[derive(Clone, Debug)]
struct Wanted {
    tr: TraitId,
    ty: Ty,
    span: Span,
    source: SourceId,
    origin: Origin,
}

struct PendingMatch<'r> {
    arms: &'r [Arm],
    scrut: Ty,
    ambient: Ty,
    ctx: Option<EffCtx>,
    span: Span,
    source: SourceId,
    div: DivCtx,
}

struct PendingIrrefutable<'r> {
    pat: &'r Pat,
    ty: Ty,
    ambient: Ty,
    ctx: Option<EffCtx>,
    source: SourceId,
    what: &'static str,
    div: DivCtx,
}

/// The definition a deferred check belongs to, for hidden `Diverge`.
#[derive(Clone, Copy)]
struct DivCtx {
    def: Option<DefId>,
    infer: bool,
    total: bool,
    total_kw: Option<Span>,
}

#[derive(Clone)]
struct HoleRec {
    name: String,
    span: Span,
    source: SourceId,
    module: usize,
    ty: Ty,
    ambient: Ty,
    scope: Vec<(NodeId, String)>,
    def: Option<DefId>,
}

#[derive(Clone)]
struct SigInfo {
    params: Vec<Ty>,
    ret: Ty,
    row: Ty,
    row_inferred: bool,
    givens: Vec<(TraitId, Ty)>,
    wanted_bounds: Vec<(TraitId, Ty, Span)>,
    /// Built-in predicates from the signature's bounds (`OneShot[e]`, ...).
    preds: Vec<Pred>,
    scope: HashMap<String, Ty>,
    /// Hidden `Diverge` (PLAN_V1 §1.3): may the body's divergence be
    /// inferred into the row (an unmarked private `fn`)?
    div_infer: bool,
    /// `total fn`: D1 must prove termination.
    total: bool,
}

/// A row-weakening obligation queued while the ambient tail was still
/// flexible (PLAN_V1 §1.2): the callee's rigid tail `tail` must end up as
/// the ambient tail; the labels in front of it at that point are masked.
#[derive(Clone)]
struct TailGoal {
    amb_var: u32,
    tail: Ty,
    /// Unconsumed ambient labels (with their arguments) in front of
    /// `amb_var` at the call.
    front: Vec<(String, Vec<Ty>)>,
    call: Option<NodeId>,
    span: Span,
    source: SourceId,
}

/// An unannotated handler of a parametric effect whose type arguments are
/// still open: the instances performed in its body (three-valued label
/// matching resolves them at the end of the `handle`).
struct OpenHandler {
    label: String,
    args: Vec<Ty>,
    seen: Vec<(Vec<Ty>, Span)>,
}

/// Effects performed inside a region that must be `OneShot` (a handler
/// clause of a non-`multi` operation, or the body, `return` and `finally`
/// of a handler with `finally`), as written at each call: labels and any
/// rigid tail. `depth` is the number of enclosing handlers when the region
/// began; effects handled by inner handlers are not collected (each inner
/// handler subtracts one matching label occurrence). `nest` is the handler
/// nesting position the region belongs to: a continuation captured at
/// position `p` is excluded only from regions with `nest <= p` (its own
/// clause and the clauses nested in it never see a handler deeper than it).
struct Collector {
    depth: usize,
    nest: usize,
    labels: Vec<(String, Span)>,
    tails: Vec<(Ty, Span)>,
}

pub struct Infer<'r> {
    r: &'r Resolved,
    s: Subst,
    out: Typed,
    diags: Vec<Diagnostic>,
    div: &'r HashMap<DivKey, DivReason>,
    // Per-definition state.
    def: Option<DefId>,
    module: usize,
    source: SourceId,
    ambient: Ty,
    ctx: Vec<EffCtx>,
    tvs: HashMap<String, Ty>,
    givens: Vec<(TraitId, Ty)>,
    scope: Vec<(NodeId, String)>,
    // Per-SCC state.
    wanted: Vec<Wanted>,
    /// Numeric literals whose type is not yet known to be `Int`/`Float`,
    /// settled at the end of each definition (see [`Self::finish_literals`]).
    lit_goals: Vec<LitGoal>,
    /// The literal (or negated literal) about to be checked as an operand
    /// of `+ - * /` or unary `-`: only there does a literal whose type is
    /// still unknown become a deferred goal (an `OpGoal`); elsewhere it is
    /// `Int`/`Float` at once, as before.
    op_literal: Option<NodeId>,
    /// The declared effect row of the named function being checked (Twist
    /// C converts `Throw[t]` to `Throw[Error]` only into this row).
    boundary_row: Option<Ty>,
    matches: Vec<PendingMatch<'r>>,
    irrefutable: Vec<PendingIrrefutable<'r>>,
    /// Expression statements, checked once their types are known: a
    /// discarded value that is not `()` is `E_UNUSED_VALUE`.
    unused: Vec<(Ty, Span, SourceId)>,
    holes: Vec<HoleRec>,
    mono: HashMap<DefId, Ty>,
    sigs: HashMap<DefId, SigInfo>,
    pre_schemes: HashMap<DefId, (Scheme, Vec<Ty>)>,
    fn_has_fn: HashMap<TypeId, bool>,
    let_vars: Vec<Ty>,
    reported_too_large: bool,
    // v0.2a effects.
    tail_goals: Vec<TailGoal>,
    open_handlers: Vec<OpenHandler>,
    collectors: Vec<Collector>,
    /// Labels (with arguments) of the handlers enclosing the current
    /// expression.
    handled: Vec<(String, Vec<Ty>)>,
    /// Handler nesting position of the innermost `handle` being checked.
    nest: usize,
    /// The nesting position of each clause's continuation (its `resume`
    /// binder), and of `let k = resume` aliases of it.
    cont_pos: HashMap<NodeId, usize>,
    /// The value of each `let x = v` binder and the body of each local
    /// `fn`, for closure capture analysis (audit H3).
    let_values: HashMap<NodeId, &'r Expr>,
    local_fn_bodies: HashMap<NodeId, &'r Block>,
    /// The `resume` binders of the clauses enclosing the current expression.
    active_conts: Vec<NodeId>,
    /// `ThreadSafe`/`OneShot` obligations on the definition's own flexible
    /// row: checked (and the row closed) when the definition is done.
    deferred_rows: Vec<(Pred, Span, SourceId)>,
    /// Built-in predicates waiting to be checked, with their use site.
    pending_preds: Vec<(Pred, Span, SourceId)>,
    /// Built-in predicates the current definition may assume.
    pred_givens: Vec<Pred>,
    /// Set while deferred row obligations are being closed.
    closing_rows: bool,
    /// The current definition may infer `Diverge` into its row.
    div_infer: bool,
    /// The current definition is `total fn`.
    total: bool,
    /// Its `total` keyword, for the `E_NOT_TOTAL` repair.
    total_kw: Option<Span>,
    /// Unmarked private definitions whose body needs `Diverge`.
    needs_div: HashSet<DefId>,
    /// Restrict `Flex` type expressions to type variables already in scope
    /// (local annotations: `_` asks for inference).
    strict_tvs: bool,
    // v0.2a surface.
    /// Return types of the enclosing functions and lambdas (innermost last).
    ret_stack: Vec<Ty>,
    /// `where Tr[c, Item = T]`: associated-type equalities the current
    /// definition may assume.
    assoc_givens: Vec<(TraitId, Ty, String, Ty)>,
    /// Abstract associated types of rigid variables (`c::Item`).
    assoc_skolems: HashMap<(TraitId, u32, String), Ty>,
    /// Projection skolems minted while reading a signature (their
    /// `AssocEq` predicates join the definition's scheme).
    proj_log: Vec<Pred>,
    /// Associated-type goals stuck on a unification variable.
    assoc_deferred: Vec<(Pred, Span, SourceId)>,
    /// The call being collected calls a local function.
    flex_local: bool,
    /// Trait → its associated types (own, then supertraits') in the order of
    /// their `Gen` slots (after the trait parameter) in method schemes.
    trait_assoc: HashMap<TraitId, Vec<(String, TraitId)>>,
    /// `type Item = T` in an impl, over the impl head's `Gen` variables.
    impl_assoc: HashMap<(ImplId, String), Ty>,
}

pub fn infer_program(r: &Resolved, div: &HashMap<DivKey, DivReason>) -> Typed {
    let mut inf = Infer {
        r,
        s: Subst::new(),
        out: Typed::default(),
        diags: Vec::new(),
        div,
        def: None,
        module: r.std_module,
        source: SourceId(0),
        ambient: Ty::RowEmpty,
        ctx: Vec::new(),
        tvs: HashMap::new(),
        givens: Vec::new(),
        scope: Vec::new(),
        wanted: Vec::new(),
        lit_goals: Vec::new(),
        op_literal: None,
        boundary_row: None,
        matches: Vec::new(),
        irrefutable: Vec::new(),
        unused: Vec::new(),
        holes: Vec::new(),
        mono: HashMap::new(),
        sigs: HashMap::new(),
        pre_schemes: HashMap::new(),
        fn_has_fn: HashMap::new(),
        let_vars: Vec::new(),
        reported_too_large: false,
        tail_goals: Vec::new(),
        open_handlers: Vec::new(),
        collectors: Vec::new(),
        handled: Vec::new(),
        nest: 0,
        cont_pos: HashMap::new(),
        let_values: HashMap::new(),
        local_fn_bodies: HashMap::new(),
        active_conts: Vec::new(),
        deferred_rows: Vec::new(),
        pending_preds: Vec::new(),
        closing_rows: false,
        pred_givens: Vec::new(),
        div_infer: false,
        total: false,
        total_kw: None,
        needs_div: HashSet::new(),
        strict_tvs: false,
        ret_stack: Vec::new(),
        assoc_givens: Vec::new(),
        assoc_skolems: HashMap::new(),
        proj_log: Vec::new(),
        assoc_deferred: Vec::new(),
        flex_local: false,
        trait_assoc: HashMap::new(),
        impl_assoc: HashMap::new(),
    };
    inf.out.with_crossings = r.with_crossings.clone();
    inf.out.state_var_handlers = r.state_var_handlers.clone();
    inf.init_tables();
    inf.check_coherence();
    inf.check_supertrait_impls();
    for scc in &r.graph.sccs {
        let members: Vec<DefId> = scc.iter().copied().filter(|d| r.def(*d).kind.is_value()).collect();
        if !members.is_empty() {
            inf.infer_scc(&members);
        }
    }
    inf.check_defaults_and_invariants();
    inf.finish_program();
    inf.report_too_large(None);
    let mut out = inf.out;
    out.subst = inf.s;
    out.diagnostics = inf.diags;
    out
}

impl<'r> Infer<'r> {
    // -----------------------------------------------------------------------
    // Diagnostics helpers

    fn error(&mut self, code: &str, span: Span, msg: impl Into<String>) -> &mut Diagnostic {
        self.diags.push(Diagnostic::error(code, self.source, span, msg));
        self.diags.last_mut().unwrap()
    }

    fn show(&self, t: &Ty) -> String {
        TyPrinter::new(self.r, &self.s).ty(t)
    }

    fn show_row(&self, t: &Ty) -> String {
        TyPrinter::new(self.r, &self.s).row(t)
    }

    fn slice(&self, span: Span) -> String {
        self.r
            .modules
            .iter()
            .find(|m| m.source == self.source)
            .map(|_| ())
            .and(SOURCE_TEXT.with(|t| t.borrow().get(&self.source).map(|s| s.get(span.start..span.end).unwrap_or("").to_string())))
            .unwrap_or_default()
    }

    // -----------------------------------------------------------------------
    // Tables

    fn init_tables(&mut self) {
        let r = self.r;
        for e in &r.effects {
            if !e.params.is_empty() {
                self.s.set_label_arity(&e.label, e.params.len());
            }
            self.s.set_label_arity(&instanced_label(&e.label), e.params.len() + 1);
        }
        // Review S1: check every alias body once (malformed arity inside an
        // alias is an error even when the alias is never used).
        for (i, al) in r.aliases.iter().enumerate() {
            if r.cyclic_aliases.contains(&AliasId(i as u32)) {
                continue;
            }
            let mut scope: HashMap<String, Ty> = HashMap::new();
            for (p, k) in al.params.iter().zip(al.param_kinds.clone()) {
                let v = self.s.fresh(k);
                scope.insert(p.clone(), v);
            }
            self.texpr_in(&al.ty, al.module, &mut scope, Mode::Fixed);
        }
        // Constructors.
        for c in &r.ctors {
            let ti = r.ty(c.type_id);
            let m = ti.module;
            let mut scope: HashMap<String, Ty> = HashMap::new();
            let gens: Vec<Ty> = ti.params.iter().enumerate().map(|(i, p)| {
                scope.insert(p.clone(), Ty::Gen(i as u32));
                Ty::Gen(i as u32)
            }).collect();
            let fields: Vec<Ty> = c.fields.iter().map(|f| self.texpr_in(f, m, &mut scope, Mode::Fixed)).collect();
            let result = Ty::Con(TyCon::Adt(c.type_id), gens);
            let ty = if fields.is_empty() { result } else { Ty::Fn(fields, Box::new(result), Box::new(Ty::RowEmpty)) };
            // Declared parameter kinds: `type Work[e] = Work(() -> Unit ! e)`
            // quantifies `e` as an effect row.
            self.out.ctor_schemes.push(Scheme { kinds: ti.param_kinds.clone(), names: ti.params.clone(), bounds: vec![], preds: vec![], ty });
        }
        // Operations.
        for o in &r.ops {
            let e = r.effect(o.effect);
            let mut scope: HashMap<String, Ty> = HashMap::new();
            let mut names = e.params.clone();
            let mut kinds = vec![Kind::Type; e.params.len()];
            for (i, p) in e.params.iter().enumerate() {
                scope.insert(p.clone(), Ty::Gen(i as u32));
            }
            // Operation-level variables (`a` in `fail(msg: String) -> a`)
            // are quantified per operation, with the kind of their position.
            let mut uses = Vec::new();
            o.sig.params.iter().for_each(|(_, t)| type_var_uses(t, &mut uses));
            type_var_uses(&o.sig.ret, &mut uses);
            for (v, k, _) in uses {
                if !scope.contains_key(&v) {
                    scope.insert(v.clone(), Ty::Gen(names.len() as u32));
                    names.push(v);
                    kinds.push(k);
                }
            }
            let params: Vec<Ty> = o.sig.params.iter().map(|(_, t)| self.texpr_in(t, e.module, &mut scope, Mode::Fixed)).collect();
            let ret = self.texpr_in(&o.sig.ret, e.module, &mut scope, Mode::Fixed);
            let eff_args: Vec<Ty> = (0..e.params.len()).map(|i| Ty::Gen(i as u32)).collect();
            let row = Ty::RowExt(e.label.clone(), eff_args, Box::new(Ty::RowEmpty));
            self.out.op_schemes.push(Scheme { kinds, names, bounds: vec![], preds: vec![], ty: Ty::Fn(params, Box::new(ret), Box::new(row)) });
        }
        // Builtins.
        for b in &r.builtins {
            let mut next = 0u32;
            let te = crate::parser::parse_type_str(b.sig, &mut next).expect("builtin signature parses");
            let mut scope: HashMap<String, Ty> = HashMap::new();
            let mut names = Vec::new();
            for v in type_vars_of(&te) {
                scope.insert(v.clone(), Ty::Gen(names.len() as u32));
                names.push(v);
            }
            // Builtins are total: their own row carries no hidden `Diverge`
            // (closed callback parameters still do).
            let ty = match self.texpr_in(&te, r.std_module, &mut scope, Mode::Fixed) {
                Ty::Fn(p, ret, row) => {
                    let (ls, t) = row.row_parts();
                    Ty::Fn(p, ret, Box::new(Ty::row(ls.into_iter().filter(|(l, _)| l != DIVERGE).collect(), t)))
                }
                other => other,
            };
            let bounds = b
                .bounds
                .iter()
                .filter_map(|(tr, v)| Some((r.trait_named(tr)?, scope.get(*v)?.clone())))
                .collect();
            let kinds = self.var_kinds_of(&te, r.std_module, &names);
            self.out.builtin_schemes.push(Scheme { kinds, names, bounds, preds: vec![], ty });
        }
        // Associated types: the trait's own, then its supertraits'.
        for t in &r.traits {
            let mut v: Vec<(String, TraitId)> = t.assoc_types.iter().map(|n| (n.clone(), t.id)).collect();
            for st in r.all_supertraits(t.id) {
                for n in &r.trait_(st).assoc_types {
                    if !v.iter().any(|(x, _)| x == n) {
                        v.push((n.clone(), st));
                    }
                }
            }
            self.trait_assoc.insert(t.id, v);
        }
        // Trait methods.
        for t in &r.traits {
            let assoc = self.trait_assoc.get(&t.id).cloned().unwrap_or_default();
            for (i, m) in t.methods.iter().enumerate() {
                let mut scope: HashMap<String, Ty> = HashMap::new();
                let mut names = vec![t.param.clone()];
                let mut kinds = vec![Kind::Type];
                scope.insert(t.param.clone(), Ty::Gen(0));
                // Associated types (`Item`) are scheme variables tied to the
                // trait parameter by `AssocEq` (slots 1..=n).
                let mut preds = Vec::new();
                for (n, owner) in &assoc {
                    let g = Ty::Gen(names.len() as u32);
                    scope.insert(n.clone(), g.clone());
                    preds.push(Pred::AssocEq(*owner, Ty::Gen(0), n.clone(), g));
                    names.push(n.clone());
                    kinds.push(Kind::Type);
                }
                // Method-level variables may appear anywhere in the
                // signature (parameters, result or effect row); each is
                // quantified with the kind of its position.
                let mut uses = Vec::new();
                m.params.iter().for_each(|(_, pt)| type_var_uses(pt, &mut uses));
                type_var_uses(&m.ret, &mut uses);
                if let Some(rw) = &m.row {
                    row_var_uses(rw, &mut uses);
                }
                for (v, k, _) in uses {
                    if !scope.contains_key(&v) {
                        scope.insert(v.clone(), Ty::Gen(names.len() as u32));
                        names.push(v);
                        kinds.push(k);
                    }
                }
                let params: Vec<Ty> = m.params.iter().map(|(_, pt)| self.texpr_in(pt, t.module, &mut scope, Mode::Fixed)).collect();
                let ret = self.texpr_in(&m.ret, t.module, &mut scope, Mode::Fixed);
                let mut row = match &m.row {
                    Some(rw) => self.row_in(rw, t.module, &mut scope, Mode::Fixed),
                    None => Ty::RowEmpty,
                };
                // Hidden `Diverge` (PLAN_V1 §1.3): an unmarked trait method
                // may diverge; `total fn` promises termination.
                if !m.is_total {
                    row = Ty::RowExt(DIVERGE.into(), vec![], Box::new(row));
                }
                self.out.method_schemes.insert((t.id, i as u32), Scheme { kinds, names, bounds: vec![(t.id, Ty::Gen(0))], preds, ty: Ty::Fn(params, Box::new(ret), Box::new(row)) });
            }
        }
        // Impl heads.
        for imp in &r.impls {
            if let ItemKind::Impl(decl) = &r.item(imp.def).kind {
                let mut scope: HashMap<String, Ty> = HashMap::new();
                let mut names = Vec::new();
                for v in type_vars_of(&decl.ty) {
                    scope.insert(v.clone(), Ty::Gen(names.len() as u32));
                    names.push(v);
                }
                let head = self.texpr_in(&decl.ty, imp.module, &mut scope, Mode::Fixed);
                let bounds = decl
                    .bounds
                    .iter()
                    .filter_map(|b| {
                        let t = r.lookup_trait(imp.module, &b.trait_name)?;
                        Some((t, self.texpr_in(&b.ty, imp.module, &mut scope, Mode::Fixed)))
                    })
                    .collect();
                for (n, te, _) in &decl.assoc_types {
                    let t = self.texpr_in(te, imp.module, &mut scope, Mode::Fixed);
                    self.impl_assoc.insert((imp.id, n.clone()), t);
                }
                let kinds = self.var_kinds_of(&decl.ty, imp.module, &names);
                self.out.impl_heads.insert(imp.id, Scheme { kinds, names, bounds, preds: vec![], ty: head });
            }
        }
        // D2: negatively recursive types; D3: self-referential effects. Both
        // work on the checked types, so aliases are already expanded and
        // recursion through other data types is followed.
        let cs = &self.out.ctor_schemes;
        for t in &r.types {
            if t.builtin.is_some() {
                continue;
            }
            let own: Vec<Ty> = (0..t.params.len()).map(|i| Ty::Gen(i as u32)).collect();
            let mut fn_params: Vec<Ty> = Vec::new();
            let complete = reach(r, cs, &Ty::Con(TyCon::Adt(t.id), own), &mut |x| {
                if let Ty::Fn(ps, _, _) = x {
                    fn_params.extend(ps.iter().cloned());
                }
            });
            // Review S5: an incomplete search (non-regular nesting) counts as
            // negative unless no declaration it can reach holds a function at
            // all (then no value of it can be negatively recursive).
            let own_ty = Ty::Con(TyCon::Adt(t.id), (0..t.params.len()).map(|i| Ty::Gen(i as u32)).collect());
            if (!complete && may_hold_fn(r, cs, &own_ty)) || fn_params.iter().any(|p| mentions_adt(r, cs, p, t.id)) {
                self.out.negative_types.insert(t.id);
            }
        }
        // Effects whose operations' types (through data types) carry
        // functions performing an effect; self-referential when the
        // effect reaches itself.
        let mut eff_edges: HashMap<String, HashSet<String>> = HashMap::new();
        let mut incomplete: HashSet<String> = HashSet::new();
        for e in &r.effects {
            let mut labels = HashSet::new();
            for o in &e.ops {
                if let Ty::Fn(ps, ret, _) = &self.out.op_schemes[o.index()].ty {
                    for t in ps.iter().chain(std::iter::once(&**ret)) {
                        let complete = reach(r, cs, t, &mut |x| {
                            if let Ty::Fn(_, _, row) = x {
                                labels.extend(row.row_parts().0.into_iter().map(|(l, _)| l));
                            }
                        });
                        if !complete && may_hold_fn(r, cs, t) {
                            incomplete.insert(e.label.clone());
                        }
                    }
                }
            }
            eff_edges.insert(e.label.clone(), labels);
        }
        for e in &r.effects {
            if incomplete.contains(&e.label) {
                // Review S5: the operation types could not be fully explored;
                // assume the effect may refer to itself.
                self.out.self_ref_effects.insert(e.id);
                continue;
            }
            let mut seen: HashSet<&String> = HashSet::new();
            let mut work: Vec<&String> = eff_edges[&e.label].iter().collect();
            while let Some(l) = work.pop() {
                if *l == e.label {
                    self.out.self_ref_effects.insert(e.id);
                    break;
                }
                if seen.insert(l) {
                    if let Some(next) = eff_edges.get(l) {
                        work.extend(next.iter());
                    }
                }
            }
        }
    }

    fn check_coherence(&mut self) {
        let r = self.r;
        let impls: Vec<&ImplInfo> = r.impls.iter().filter(|i| i.trait_id.is_some()).collect();
        for (i, a) in impls.iter().enumerate() {
            let Some(ha) = self.out.impl_heads.get(&a.id).cloned() else { continue };
            let tr = a.trait_id.unwrap();
            let src = r.def(a.def).source;
            let span = r.def(a.def).span;
            // Against builtin instances.
            let inst_a = self.instantiate_scheme_plain(&ha);
            let probes = [Ty::int(), Ty::float(), Ty::string(), Ty::array(self.s.fresh_ty())];
            for p in probes {
                let saved = self.s.clone();
                if self.s.unify(&inst_a, &p).is_ok() && builtin_instance(r, tr, &self.s.zonk(&p)).is_some() {
                    self.source = src;
                    let msg = format!("This impl of `{}` overlaps with the built-in one for `{}`.", r.trait_(tr).name, self.show(&p));
                    self.error("E_COHERENCE", span, msg);
                }
                self.s = saved;
            }
            for b in impls.iter().skip(i + 1) {
                if b.trait_id != Some(tr) {
                    continue;
                }
                let Some(hb) = self.out.impl_heads.get(&b.id).cloned() else { continue };
                let x = self.instantiate_scheme_plain(&ha);
                let y = self.instantiate_scheme_plain(&hb);
                let saved = self.s.clone();
                let overlap = self.s.unify(&x, &y).is_ok();
                self.s = saved;
                if overlap {
                    self.source = r.def(b.def).source;
                    let msg = format!("Two impls of `{}` overlap: `{}` and `{}`. Each type may have only one.", r.trait_(tr).name, r.def(a.def).name, r.def(b.def).name);
                    let bspan = r.def(b.def).span;
                    self.error("E_COHERENCE", bspan, msg);
                }
            }
        }
    }

    fn instantiate_scheme_plain(&mut self, sc: &Scheme) -> Ty {
        let args: Vec<Ty> = sc.kinds.iter().map(|k| self.s.fresh(*k)).collect();
        sc.ty.instantiate(&args)
    }

    // -----------------------------------------------------------------------
    // Associated types and supertraits

    /// The trait whose associated type `name` a projection on `subj` means:
    /// one the definition's bounds mention, else any trait declaring it.
    fn assoc_owner(&self, subj: &Ty, name: &str) -> Option<TraitId> {
        let r = self.r;
        let declares = |t: TraitId| self.trait_assoc.get(&t).and_then(|v| v.iter().find(|(n, _)| n == name).map(|(_, o)| *o));
        for (t, g) in &self.givens {
            if self.s.zonk(g) == self.s.zonk(subj) {
                if let Some(o) = declares(*t) {
                    return Some(o);
                }
            }
        }
        r.traits.iter().find(|t| t.assoc_types.iter().any(|n| n == name)).map(|t| t.id)
    }

    /// `c::Item` in a signature.
    fn projection(&mut self, subj: &Ty, name: &str, span: Span) -> Ty {
        let Some(tr) = self.assoc_owner(subj, name) else {
            let msg = format!("No trait declares an associated type named `{}`.", name);
            self.error("E_UNKNOWN_ASSOC_TYPE", span, msg);
            return Ty::Error;
        };
        match self.s.zonk(subj) {
            Ty::Rigid(v) => {
                let t = self.assoc_skolem(tr, v, name);
                self.proj_log.push(Pred::AssocEq(tr, subj.clone(), name.to_string(), t.clone()));
                t
            }
            Ty::Var(_) => {
                let out = self.s.fresh_ty();
                self.proj_log.push(Pred::AssocEq(tr, subj.clone(), name.to_string(), out.clone()));
                out
            }
            _ => {
                self.error("E_UNSUPPORTED", span, "An associated-type projection like `c::Item` can only appear in a function signature, on one of its type variables.");
                Ty::Error
            }
        }
    }

    /// The abstract associated type `name` of the rigid variable `v`.
    fn assoc_skolem(&mut self, tr: TraitId, v: u32, name: &str) -> Ty {
        let key = (tr, v, name.to_string());
        if let Some(t) = self.assoc_skolems.get(&key) {
            return t.clone();
        }
        let shown = format!("{}::{}", self.show(&Ty::Rigid(v)), name);
        let t = self.s.fresh_rigid(&shown, Kind::Type);
        self.assoc_skolems.insert(key, t.clone());
        t
    }

    /// The associated type `name` of the instance of `tr` for the concrete
    /// type `ty`.
    fn assoc_type(&mut self, tr: TraitId, ty: &Ty, name: &str) -> Option<Ty> {
        let r = self.r;
        if let Some(t) = builtin_assoc(r, tr, name, ty) {
            return Some(t);
        }
        for imp in &r.impls {
            if imp.trait_id != Some(tr) {
                continue;
            }
            let Some(head) = self.out.impl_heads.get(&imp.id).cloned() else { continue };
            let args: Vec<Ty> = head.kinds.iter().map(|k| self.s.fresh(*k)).collect();
            let h = head.ty.instantiate(&args);
            let saved = self.s.clone();
            if self.s.unify(&h, ty).is_ok() {
                return self.impl_assoc.get(&(imp.id, name.to_string())).map(|a| a.instantiate(&args));
            }
            self.s = saved;
        }
        None
    }

    /// Solve `AssocEq(tr, subj, name, out)`; `false` while `subj` is still a
    /// unification variable.
    fn solve_assoc(&mut self, tr: TraitId, subj: &Ty, name: &str, out: &Ty, span: Span) -> bool {
        let z = self.s.zonk(subj);
        match &z {
            Ty::Var(_) => false,
            Ty::Error => true,
            Ty::Rigid(v) => {
                let given = self.assoc_givens.iter().find(|(t, s, n, _)| *t == tr && self.s.zonk(s) == z && n == name).map(|g| g.3.clone());
                let t = match given {
                    Some(t) => t,
                    None => self.assoc_skolem(tr, *v, name),
                };
                self.unify_at(&t, out, span);
                true
            }
            _ => {
                if let Some(t) = self.assoc_type(tr, &z, name) {
                    self.unify_at(&t, out, span);
                }
                true
            }
        }
    }

    /// Retry associated-type goals that were stuck on unification variables.
    fn retry_assoc(&mut self) {
        let goals = std::mem::take(&mut self.assoc_deferred);
        for (p, span, src) in goals {
            if let Pred::AssocEq(tr, subj, n, out) = &p {
                let saved = self.source;
                self.source = src;
                if !self.solve_assoc(*tr, subj, n, out, span) {
                    self.assoc_deferred.push((p.clone(), span, src));
                }
                self.source = saved;
            }
        }
    }

    /// Default method bodies, checked once and generically (against a
    /// rigid trait parameter whose only instance is the trait itself), and
    /// type invariants (pure `Bool` expressions with the fields in scope).
    fn check_defaults_and_invariants(&mut self) {
        let r = self.r;
        for t in &r.traits {
            let Some(td) = t.def else { continue };
            let ItemKind::Trait(decl) = &r.item(td).kind else { continue };
            for (mi, op) in decl.methods.iter().enumerate() {
                let Some(body) = &op.default_body else { continue };
                let Some(ms) = self.out.method_schemes.get(&(t.id, mi as u32)).cloned() else { continue };
                self.enter_def(td);
                let head = self.s.fresh_rigid(&t.param, Kind::Type);
                let Ty::Rigid(hv) = head else { continue };
                let assoc = self.trait_assoc.get(&t.id).cloned().unwrap_or_default();
                let mut args = vec![head.clone()];
                for (n, owner) in &assoc {
                    args.push(self.assoc_skolem(*owner, hv, n));
                }
                for i in args.len()..ms.kinds.len() {
                    args.push(self.s.fresh_rigid(&ms.names[i], ms.kinds[i]));
                }
                let Ty::Fn(params, ret, row) = ms.ty.instantiate(&args) else { continue };
                self.givens = self.with_supers(vec![(t.id, head.clone())]);
                self.total = op.is_total;
                self.div_infer = false;
                self.ambient = *row;
                self.ctx.push(EffCtx::Fn { name: op.name.clone(), ret_end: None, row: op.row.clone(), local: false });
                let ids = r.default_params.get(&(t.id, mi as u32)).cloned().unwrap_or_default();
                for ((id, (n, _)), pt) in ids.iter().zip(&op.params).zip(&params) {
                    self.bind(*id, n, pt.clone());
                }
                self.ret_stack.push((*ret).clone());
                self.block(body, Some(&ret));
                self.ret_stack.pop();
                self.resolve_tail_goals();
                self.check_pending_preds();
                self.finish_scc(&[]);
                self.total = false;
            }
        }
        for ti in &r.types {
            let Some(d) = ti.def else { continue };
            let invs = match &r.item(d).kind {
                ItemKind::Type(t) => &t.invariants,
                ItemKind::Struct(st) => &st.invariants,
                _ => continue,
            };
            if invs.is_empty() {
                continue;
            }
            self.enter_def(d);
            let rig: Vec<Ty> = ti.params.iter().zip(&ti.param_kinds).map(|(p, k)| self.s.fresh_rigid(p, *k)).collect();
            if let [c] = ti.ctors.as_slice() {
                let ftys = self.fields_of(*c, &rig);
                let names = r.ctor(*c).field_names.clone().unwrap_or_default();
                for (i, n) in names.iter().enumerate() {
                    if let (Some(id), Some(ft)) = (r.field_binders.get(&(*c, i)), ftys.get(i)) {
                        self.bind(*id, n, ft.clone());
                    }
                }
            }
            // Pure and total, like contracts and assertions.
            self.ambient = Ty::RowEmpty;
            self.ctx.push(EffCtx::Assert);
            for inv in invs {
                self.expr(&inv.expr, Some(&Ty::bool()));
                let cheap = self.invariant_cheap(&inv.expr);
                if !inv.is_spec && !cheap {
                    let msg = "An `invariant` is checked whenever a value is built (in release builds too), so it must be O(1) and non-recursive: no loops, lambdas, handlers or calls to recursive functions.";
                    self.error("E_INVARIANT_NOT_O1", inv.expr.span, msg).hint = Some("Use `spec invariant` for a property checked only in test/debug builds (and never assumed).".into());
                }
                self.out.invariants.push(InvariantInfo { type_id: ti.id, expr: inv.expr.id, spec: inv.is_spec, cheap });
            }
            self.ctx.pop();
            self.resolve_tail_goals();
            self.check_pending_preds();
            self.finish_scc(&[]);
        }
    }

    /// O(1) and non-recursive: no loops, lambdas, handlers, local functions
    /// or calls to recursive definitions.
    fn invariant_cheap(&self, e: &Expr) -> bool {
        let r = self.r;
        let mut cheap = true;
        crate::totality::visit_expr(e, &mut |x| match &x.kind {
            ExprKind::For { .. } | ExprKind::While { .. } | ExprKind::Lambda(..) | ExprKind::Handle(..) => cheap = false,
            ExprKind::Block(b) if b.stmts.iter().any(|s| matches!(s, Stmt::Fn(_))) => cheap = false,
            ExprKind::Var(_) => {
                if let Some(Res::Value(ValueRef::Def(d))) = r.res.get(&x.id) {
                    let scc = &r.graph.sccs[r.graph.scc_of[d.index()]];
                    if scc.len() > 1 || r.graph.edges[d.index()].contains(d) {
                        cheap = false;
                    }
                }
            }
            _ => {}
        });
        cheap
    }

    /// Givens closed under supertraits (`IndexSet[c]` gives `Index[c]`).
    fn with_supers(&self, givens: Vec<(TraitId, Ty)>) -> Vec<(TraitId, Ty)> {
        let mut out = givens.clone();
        for (t, ty) in givens {
            for st in self.r.all_supertraits(t) {
                if !out.iter().any(|(x, y)| *x == st && *y == ty) {
                    out.push((st, ty.clone()));
                }
            }
        }
        out
    }

    /// Is there any instance of `tr` that could answer for `ty`?
    fn has_instance(&mut self, tr: TraitId, ty: &Ty) -> bool {
        let r = self.r;
        if r.trait_(tr).structural || builtin_instance(r, tr, &self.s.zonk(ty)).is_some() {
            return true;
        }
        for imp in &r.impls {
            if imp.trait_id != Some(tr) {
                continue;
            }
            let Some(head) = self.out.impl_heads.get(&imp.id).cloned() else { continue };
            let h = self.instantiate_scheme_plain(&head);
            let saved = self.s.clone();
            let ok = self.s.unify(&h, ty).is_ok();
            self.s = saved;
            if ok {
                return true;
            }
        }
        false
    }

    /// `impl IndexSet[T]` needs `Index[T]` (every supertrait) too.
    fn check_supertrait_impls(&mut self) {
        let r = self.r;
        for imp in &r.impls {
            let Some(tr) = imp.trait_id else { continue };
            let supers = r.all_supertraits(tr);
            if supers.is_empty() {
                continue;
            }
            let Some(head) = self.out.impl_heads.get(&imp.id).cloned() else { continue };
            let h = self.instantiate_scheme_plain(&head);
            for st in supers {
                if !self.has_instance(st, &h) {
                    self.source = r.def(imp.def).source;
                    let msg = format!(
                        "`{}` requires `{}` (its supertrait), but there is no `impl {}[{}]`.",
                        r.trait_(tr).name,
                        r.trait_(st).name,
                        r.trait_(st).name,
                        self.show(&h)
                    );
                    let span = r.def(imp.def).span;
                    self.error("E_MISSING_SUPERTRAIT_IMPL", span, msg).hint = Some(format!("Add `impl {}[...]` for this type first.", r.trait_(st).name));
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Type expressions

    /// The kind of each of `names` as `te` uses it: row positions (`! e`,
    /// `{.. | r}`) and the row parameters of type constructors and aliases
    /// (`Work[e]`) give rows; everything else is a type.
    fn var_kinds_of(&self, te: &TypeExpr, m: usize, names: &[String]) -> Vec<Kind> {
        fn go(r: &Resolved, te: &TypeExpr, m: usize, out: &mut Vec<(String, Kind)>) {
            match te {
                TypeExpr::Var(v, _) => out.push((v.clone(), Kind::Type)),
                TypeExpr::Named { path, args, .. } => {
                    let kinds = r.type_param_kinds(m, path);
                    for (i, a) in args.iter().enumerate() {
                        match (kinds.get(i).copied().filter(|k| k.is_row()), a) {
                            (Some(k), TypeExpr::Var(v, _)) => out.push((v.clone(), k)),
                            _ => go(r, a, m, out),
                        }
                    }
                }
                TypeExpr::Tuple(items, _) => items.iter().for_each(|a| go(r, a, m, out)),
                TypeExpr::Fn { params, ret, row, .. } => {
                    params.iter().for_each(|a| go(r, a, m, out));
                    go(r, ret, m, out);
                    if let Some(rw) = row {
                        for l in &rw.labels {
                            l.args.iter().for_each(|a| go(r, a, m, out));
                            if let Some(i) = &l.instance {
                                go(r, i, m, out);
                            }
                        }
                        if let Some(v) = &rw.rest {
                            out.push((v.clone(), Kind::EffectRow));
                        }
                    }
                }
                TypeExpr::Record { fields, rest, .. } => {
                    fields.iter().for_each(|(_, a)| go(r, a, m, out));
                    if let Some(v) = rest {
                        out.push((v.clone(), Kind::RecordRow));
                    }
                }
                TypeExpr::Infer(_) => {}
            }
        }
        let mut uses = Vec::new();
        go(self.r, te, m, &mut uses);
        names.iter().map(|n| uses.iter().find(|(x, _)| x == n).map(|(_, k)| *k).unwrap_or(Kind::Type)).collect()
    }

    /// The subject of a bound `Tr[T]` in a signature, checked against the
    /// trait's declared parameter kind (`OneShot[e]` takes an effect row,
    /// `Send[a]` a type): `OneShot[Int]` or a row variable given to a
    /// type-kinded trait is `E_KIND_MISMATCH`.
    fn bound_subject(&mut self, tr: TraitId, te: &TypeExpr, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode) -> Ty {
        let ti = self.r.trait_(tr);
        let want = ti.param_kinds.first().copied().unwrap_or(Kind::Type);
        let tname = ti.name.clone();
        match te {
            TypeExpr::Var(v, span) => {
                let have = match scope.get(v) {
                    Some(Ty::Var(x)) => Some(self.s.var_kind(*x)),
                    Some(Ty::Rigid(x)) => Some(self.s.rigid_kind(*x)),
                    _ => None,
                };
                if let Some(k) = have.filter(|k| *k != want) {
                    let msg = format!("`{}` takes {}, but `{}` is {} in this signature.", tname, want.describe(), v, k.describe());
                    self.error_in(m, "E_KIND_MISMATCH", *span, msg).hint = Some(format!("Constrain a variable of the right kind with `{}`.", tname));
                    return Ty::Error;
                }
                self.tyvar(v, scope, mode, want, *span)
            }
            other if want.is_row() => {
                let msg = format!("`{}` takes {}, but `{}` is a type.", tname, want.describe(), crate::fmt::type_to_string(other));
                self.error_in(m, "E_KIND_MISMATCH", other.span(), msg).hint = Some(format!("Write `{}[e]` for a row variable `e` of the signature.", tname));
                Ty::Error
            }
            other => self.texpr_in(other, m, scope, mode),
        }
    }

    fn texpr(&mut self, te: &TypeExpr) -> Ty {
        let mut scope = std::mem::take(&mut self.tvs);
        let t = self.texpr_in(te, self.module, &mut scope, Mode::Flex);
        self.tvs = scope;
        t
    }

    fn texpr_in(&mut self, te: &TypeExpr, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode) -> Ty {
        self.texpr_depth(te, m, scope, mode, 0)
    }

    fn tyvar(&mut self, name: &str, scope: &mut HashMap<String, Ty>, mode: Mode, kind: Kind, span: Span) -> Ty {
        if let Some(t) = scope.get(name) {
            // A14: one name may not be both a type and a row variable.
            let have = match t {
                Ty::Var(v) => Some(self.s.var_kind(*v)),
                Ty::Rigid(v) => Some(self.s.rigid_kind(*v)),
                _ => None,
            };
            if mode != Mode::Fixed && have.is_some_and(|k| k != kind) {
                let (was, now) = (have.unwrap().describe(), kind.describe());
                self.error("E_KIND_MISMATCH", span, format!("`{}` is used as {} here, but it is {} elsewhere in this signature.", name, now, was)).hint =
                    Some("Use different names for type variables and row variables (for example `a` for a type and `e` for effects).".into());
                return Ty::Error;
            }
            return t.clone();
        }
        if mode == Mode::Flex && self.strict_tvs {
            // A local annotation may only mention the definition's own type
            // variables; `_` asks for an inferred type.
            let msg = format!("The type variable `{}` is not bound here: local annotations can only use the type variables of the enclosing signature.", name);
            self.error("E_UNBOUND_TYPE_VAR", span, msg).hint = Some(format!("Write `_` to let the checker infer this type, or add `{}` to the function's signature.", name));
            return Ty::Error;
        }
        let t = match mode {
            Mode::Flex => self.s.fresh(kind),
            Mode::Rigid => self.s.fresh_rigid(name, kind),
            Mode::Fixed => Ty::Error,
        };
        scope.insert(name.to_string(), t.clone());
        t
    }

    /// A local annotation (`let x: T`, lambda parameters, `e : T`).
    fn texpr_local(&mut self, te: &TypeExpr) -> Ty {
        let prev = std::mem::replace(&mut self.strict_tvs, true);
        let t = self.texpr(te);
        self.strict_tvs = prev;
        t
    }

    fn texpr_depth(&mut self, te: &TypeExpr, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode, depth: usize) -> Ty {
        if depth > 64 {
            // Alias cycles are rejected by the resolver, so only a genuinely
            // enormous type gets here; never let it become a silent wildcard.
            self.error("E_TYPE_TOO_DEEP", te.span(), "This type is nested more than 64 levels deep (counting alias expansions).");
            return Ty::Error;
        }
        match te {
            TypeExpr::Var(v, span) => self.tyvar(v, scope, mode, Kind::Type, *span),
            // `_`: a type left for inference.
            TypeExpr::Infer(span) => match mode {
                Mode::Flex | Mode::Rigid => self.s.fresh_ty(),
                Mode::Fixed => {
                    self.error_in(m, "E_INFER_IN_DECLARATION", *span, "`_` (an inferred type) can't appear in a type declaration.").hint = Some("Write the type out.".into());
                    Ty::Error
                }
            },
            TypeExpr::Tuple(items, _) => {
                if items.is_empty() {
                    Ty::unit()
                } else {
                    Ty::Tuple(items.iter().map(|i| self.texpr_depth(i, m, scope, mode, depth + 1)).collect())
                }
            }
            TypeExpr::Fn { params, ret, row, is_total, .. } => {
                let p = params.iter().map(|i| self.texpr_depth(i, m, scope, mode, depth + 1)).collect();
                let r = self.texpr_depth(ret, m, scope, mode, depth + 1);
                // Hidden `Diverge` (PLAN_V1 §1.3): an unmarked function type
                // with no row, `(a) -> b`, may diverge (`! {Diverge}`); a
                // written row (`! e`, `! {FS}`) is preserved exactly and
                // `total (a) -> b` is `! {}`.
                let row_written = row.is_some();
                let row = match row {
                    Some(rw) => self.row_in(rw, m, scope, mode),
                    None => Ty::RowEmpty,
                };
                let row = if *is_total || row_written { row } else { Ty::RowExt(DIVERGE.into(), vec![], Box::new(row)) };
                Ty::Fn(p, Box::new(r), Box::new(row))
            }
            TypeExpr::Record { fields, rest, span } => {
                let tail = match rest {
                    Some(v) => self.tyvar(v, scope, mode, Kind::RecordRow, *span),
                    None => Ty::RowEmpty,
                };
                let labels: Vec<(String, Vec<Ty>)> = fields.iter().map(|(n, t)| (field_label(n), vec![self.texpr_depth(t, m, scope, mode, depth + 1)])).collect();
                Ty::Record(Box::new(Ty::row(labels, tail)))
            }
            TypeExpr::Named { path, args: arg_exprs, span } => {
                // Review S11 / audit H5: a parameter declared (or inferred) as
                // an effect/record row (an alias's, or a type's such as `e` in
                // `type Work[e] = Work(() -> Unit ! e)`) takes a row
                // variable, not a type.
                let (row_params, decl_name, decl_params): (Vec<Kind>, String, Vec<String>) = match self.r.lookup_type(m, path) {
                    Some(TypeRef::Alias(a)) => {
                        let al = &self.r.aliases[a.index()];
                        (al.param_kinds.clone(), al.name.clone(), al.params.clone())
                    }
                    Some(TypeRef::Type(t)) => {
                        let ti = self.r.ty(t);
                        (ti.param_kinds.clone(), ti.name.clone(), ti.params.clone())
                    }
                    None => (vec![], String::new(), vec![]),
                };
                let mut args: Vec<Ty> = Vec::with_capacity(arg_exprs.len());
                for (i, a) in arg_exprs.iter().enumerate() {
                    if let Some(rk) = row_params.get(i).copied().filter(|k| k.is_row()) {
                        match a {
                            TypeExpr::Var(v, vspan) => args.push(self.tyvar(v, scope, mode, rk, *vspan)),
                            TypeExpr::Infer(_) if mode != Mode::Fixed => args.push(self.s.fresh(rk)),
                            other => {
                                let msg = format!(
                                    "The parameter `{}` of `{}` is {}, but `{}` is a type.",
                                    decl_params.get(i).map(|x| x.as_str()).unwrap_or("?"),
                                    decl_name,
                                    rk.describe(),
                                    crate::fmt::type_to_string(other)
                                );
                                self.error_in(m, "E_KIND_MISMATCH", other.span(), msg).hint = Some("Pass a row variable (such as `e`) for this parameter.".into());
                                args.push(Ty::Error);
                            }
                        }
                    } else {
                        args.push(self.texpr_depth(a, m, scope, mode, depth + 1));
                    }
                }
                match self.r.lookup_type(m, path) {
                    Some(TypeRef::Type(tid)) => {
                        let ti = self.r.ty(tid);
                        if ti.params.len() != args.len() {
                            // Review S1: always an error, at any depth and in
                            // declarations (aliases, fields, signatures) too;
                            // never a silent wildcard.
                            let msg = format!("`{}` takes {} type argument(s), but I see {}.", ti.name, ti.params.len(), args.len());
                            self.error_in(m, "E_TYPE_ARITY", *span, msg);
                            return Ty::Error;
                        }
                        let con = ti.builtin.map(|b| b.tycon()).unwrap_or(TyCon::Adt(tid));
                        Ty::Con(con, args)
                    }
                    Some(TypeRef::Alias(a)) => {
                        if self.r.cyclic_aliases.contains(&a) {
                            // Already reported as E_CYCLIC_ALIAS.
                            return Ty::Error;
                        }
                        let al = &self.r.aliases[a.index()];
                        if al.params.len() != args.len() {
                            let msg = format!("`{}` takes {} type argument(s), but I see {}.", al.name, al.params.len(), args.len());
                            self.error_in(m, "E_TYPE_ARITY", *span, msg);
                            return Ty::Error;
                        }
                        let mut inner: HashMap<String, Ty> = al.params.iter().cloned().zip(args).collect();
                        let body = al.ty.clone();
                        let am = al.module;
                        self.texpr_depth(&body, am, &mut inner, Mode::Fixed, depth + 1)
                    }
                    // An associated type inside its trait (`Item`).
                    None if path.qual.is_empty() && args.is_empty() && scope.contains_key(&path.name) => scope[&path.name].clone(),
                    // A projection `c::Item` on a type variable.
                    None if path.qual.len() == 1 && args.is_empty() && scope.contains_key(&path.qual[0]) => {
                        let subj = scope[&path.qual[0]].clone();
                        self.projection(&subj, &path.name, *span)
                    }
                    None => Ty::Error,
                }
            }
        }
    }

    fn row_in(&mut self, rw: &RowExpr, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode) -> Ty {
        self.row_in_depth(rw, m, scope, mode, 0)
    }

    fn row_in_depth(&mut self, rw: &RowExpr, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode, depth: usize) -> Ty {
        let mut tail = match &rw.rest {
            Some(v) => self.tyvar(v, scope, mode, Kind::EffectRow, rw.span),
            None => Ty::RowEmpty,
        };
        let mut labels = Vec::new();
        for l in &rw.labels {
            if let Some(e) = self.r.lookup_effect(m, &l.name) {
                let mut args: Vec<Ty> = l.args.iter().map(|a| self.texpr_in(a, m, scope, mode)).collect();
                let ei = self.r.effect(e);
                if args.len() != ei.params.len() {
                    // Review S12: `effect E[a]` must be written `E[T]` in rows.
                    let msg = format!("The effect `{}` takes {} type argument(s), but I see {}.", ei.name, ei.params.len(), args.len());
                    self.error_in(m, "E_TYPE_ARITY", l.span, msg);
                    continue;
                }
                let label = match &l.instance {
                    // `E@s`: the instance is the last argument.
                    Some(inst) => {
                        args.push(self.texpr_in(inst, m, scope, mode));
                        instanced_label(&ei.label)
                    }
                    None => ei.label.clone(),
                };
                labels.push((label, args));
            } else if let Some(a) = self.r.lookup_row_alias(m, &l.name) {
                // Row alias: splice its labels (and tail) in.
                if self.r.cyclic_row_aliases.contains(&a) || l.instance.is_some() || depth > 32 {
                    continue;
                }
                let info = self.r.row_alias(a).clone();
                if info.params.len() != l.args.len() {
                    let msg = format!("The row alias `{}` takes {} argument(s), but I see {}.", info.name, info.params.len(), l.args.len());
                    self.error_in(m, "E_TYPE_ARITY", l.span, msg);
                    continue;
                }
                let mut uses = Vec::new();
                row_var_uses(&info.row, &mut uses);
                for lab in &info.row.labels {
                    lab.args.iter().for_each(|t| type_var_uses(t, &mut uses));
                }
                let kinds = param_kinds_from(&info.params, &uses);
                let mut inner: HashMap<String, Ty> = HashMap::new();
                for ((p, k), a) in info.params.iter().zip(kinds).zip(&l.args) {
                    let t = match (k.is_row(), a) {
                        (true, TypeExpr::Var(v, vspan)) => self.tyvar(v, scope, mode, Kind::EffectRow, *vspan),
                        (true, other) => {
                            let msg = format!("The parameter `{}` of `{}` is an effect row, but `{}` is a type.", p, info.name, crate::fmt::type_to_string(other));
                            self.error_in(m, "E_KIND_MISMATCH", other.span(), msg);
                            Ty::Error
                        }
                        (false, a) => self.texpr_in(a, m, scope, mode),
                    };
                    inner.insert(p.clone(), t);
                }
                let expanded = self.row_in_depth(&info.row, info.module, &mut inner, Mode::Fixed, depth + 1);
                let (ls, t) = expanded.row_parts();
                labels.extend(ls);
                match (&tail, t) {
                    (_, Ty::RowEmpty) => {}
                    (Ty::RowEmpty, t) => tail = t,
                    (_, t) => {
                        if self.s.unify(&tail, &t).is_err() {
                            let msg = format!("The row alias `{}` brings its own row tail, which conflicts with this row's tail.", info.name);
                            self.error_in(m, "E_KIND_MISMATCH", l.span, msg);
                        }
                    }
                }
            }
        }
        Ty::row(labels, tail)
    }

    /// An error in module `m` (declarations may be checked while another
    /// definition is current, e.g. alias bodies expanded at a use).
    fn error_in(&mut self, m: usize, code: &str, span: Span, msg: impl Into<String>) -> &mut Diagnostic {
        let source = self.r.modules[m].source;
        self.diags.push(Diagnostic::error(code, source, span, msg));
        self.diags.last_mut().unwrap()
    }

    // -----------------------------------------------------------------------
    // Schemes

    fn instantiate(&mut self, sc: &Scheme, span: Span, origin: &str, open: bool) -> Ty {
        let args: Vec<Ty> = sc.kinds.iter().map(|k| self.s.fresh(*k)).collect();
        for (tr, t) in &sc.bounds {
            self.wanted.push(Wanted { tr: *tr, ty: t.instantiate(&args), span, source: self.source, origin: Origin::Use(origin.to_string()) });
        }
        for p in &sc.preds {
            self.pending_preds.push((p.map(&mut |t| t.instantiate(&args)), span, self.source));
        }
        let ty = sc.ty.instantiate(&args);
        if open {
            self.open_row(ty)
        } else {
            ty
        }
    }

    /// Open-at-use: a function checked at a closed row `{L}` can be called
    /// anywhere `{L | e}` is available.
    fn open_row(&mut self, ty: Ty) -> Ty {
        match ty {
            Ty::Fn(p, r, row) => {
                let (labels, tail) = row.row_parts();
                if tail == Ty::RowEmpty {
                    let fresh = self.s.fresh_erow();
                    Ty::Fn(p, r, Box::new(Ty::row(labels, fresh)))
                } else {
                    Ty::Fn(p, r, row)
                }
            }
            other => other,
        }
    }

    // -----------------------------------------------------------------------
    // SCC driver

    fn infer_scc(&mut self, scc: &[DefId]) {
        for d in scc {
            self.prepare(*d);
        }
        for d in scc {
            self.infer_def(*d);
        }
        self.finish_scc(scc);
        self.report_too_large(scc.first().copied());
    }

    /// Review F1: a type that outgrew the checker's size limits was replaced
    /// by `Ty::Error`; report it once, at the definition being checked.
    fn report_too_large(&mut self, d: Option<DefId>) {
        if !self.s.take_too_large() || self.reported_too_large {
            return;
        }
        self.reported_too_large = true;
        let r = self.r;
        let (source, span, name) = match d {
            Some(d) => {
                let di = r.def(d);
                let span = r.fn_decl(d).map(|f| f.name_span).unwrap_or(di.span);
                (di.source, span, format!("`{}`", di.name))
            }
            None => (r.modules[r.entry_module()].source, Span::new(0, 0), "this program".to_string()),
        };
        let msg = format!(
            "The type of {} grows beyond {} nodes (or {} levels of nesting), so I stopped computing it. This usually comes from repeatedly nesting a polymorphic function in itself, such as `f(f(x))` where `f(x) = (x, x)`.",
            name,
            MAX_TYPE_NODES,
            MAX_TYPE_DEPTH
        );
        self.diags.push(Diagnostic::error("E_TYPE_TOO_LARGE", source, span, msg).with_hint("Add type annotations, or restructure the code so types stay small."));
    }

    fn enter_def(&mut self, d: DefId) {
        self.def = Some(d);
        self.module = self.r.def(d).module;
        self.source = self.r.def(d).source;
        self.tvs.clear();
        self.givens.clear();
        self.scope.clear();
        self.ctx.clear();
        self.ret_stack.clear();
        self.assoc_givens.clear();
    }

    fn prepare(&mut self, d: DefId) {
        let r = self.r;
        self.enter_def(d);
        let di = r.def(d);
        match di.kind {
            DefKind::Fn => {
                let f = r.fn_decl(d).unwrap();
                let rigid = f.fully_annotated();
                let mode = if rigid { Mode::Rigid } else { Mode::Flex };
                let mut scope = HashMap::new();
                let m = self.module;
                let params: Vec<Ty> = f
                    .params
                    .iter()
                    .map(|p| match &p.ty {
                        Some(t) => self.texpr_in(t, m, &mut scope, mode),
                        None => self.s.fresh_ty(),
                    })
                    .collect();
                let (ret, mut row, row_inferred) = match &f.ret {
                    Some(t) => {
                        let ret = self.texpr_in(t, m, &mut scope, mode);
                        let row = match &f.row {
                            Some(rw) => self.row_in(rw, m, &mut scope, mode),
                            None => Ty::RowEmpty,
                        };
                        (ret, row, false)
                    }
                    None => (self.s.fresh_ty(), self.s.fresh_erow(), true),
                };
                // Hidden `Diverge` (PLAN_V1 §1.3): an unmarked `pub fn`
                // declares that it may diverge (never inferred across the
                // module boundary); an unmarked private `fn` has it inferred
                // from its body (D1 within the module); `total fn` adds
                // none and D1 must prove termination.
                let total = f.is_total;
                let div_infer = !total && !di.is_pub;
                if !total && di.is_pub {
                    row = Ty::RowExt(DIVERGE.into(), vec![], Box::new(row));
                }
                let mut givens = Vec::new();
                let mut wanted_bounds = Vec::new();
                let mut preds = Vec::new();
                for b in &f.bounds {
                    if let Some(tr) = r.lookup_trait(m, &b.trait_name) {
                        // The built-in predicates are kind-general: a bare
                        // variable keeps the kind the signature gave it
                        // (`OneShot[e]` over a row, `Send[a]` over a type).
                        let t = self.bound_subject(tr, &b.ty, m, &mut scope, mode);
                        // `Iterable[c, Item = Int]`: associated-type equalities.
                        for (n, te, _) in &b.assoc_eqs {
                            let owner = self.trait_assoc.get(&tr).and_then(|v| v.iter().find(|(x, _)| x == n).map(|(_, o)| *o));
                            let et = self.texpr_in(te, m, &mut scope, mode);
                            if let Some(o) = owner {
                                preds.push(Pred::AssocEq(o, t.clone(), n.clone(), et));
                            }
                        }
                        if let Some(bp) = r.trait_(tr).builtin_pred {
                            preds.push(builtin_pred(bp, t));
                        } else if rigid {
                            givens.push((tr, t));
                        } else {
                            wanted_bounds.push((tr, t, b.span));
                        }
                    }
                }
                // Projections (`c::Item`) read from the signature.
                for p in std::mem::take(&mut self.proj_log) {
                    if !preds.contains(&p) {
                        preds.push(p);
                    }
                }
                let fty = Ty::Fn(params.clone(), Box::new(ret.clone()), Box::new(row.clone()));
                let mut rigid_vars = Vec::new();
                if rigid {
                    fty.walk(&mut |t| {
                        if let Ty::Rigid(_) = t {
                            if !rigid_vars.contains(t) {
                                rigid_vars.push(t.clone());
                            }
                        }
                    });
                    let pred_tys: Vec<Ty> = preds.iter().flat_map(|p| match p {
                        Pred::AssocEq(_, a, _, b) => vec![a.clone(), b.clone()],
                        other => vec![other.subject().clone()],
                    }).collect();
                    for t in givens.iter().map(|(_, t)| t).chain(pred_tys.iter()) {
                        t.walk(&mut |x| {
                            if let Ty::Rigid(_) = x {
                                if !rigid_vars.contains(x) {
                                    rigid_vars.push(x.clone());
                                }
                            }
                        });
                    }
                    let mut sc = self.generalize_rigid(&fty, &givens, &rigid_vars);
                    sc.preds = preds.iter().map(|p| p.map(&mut |t| gen_rigid(t, &rigid_vars))).collect();
                    self.pre_schemes.insert(d, (sc.clone(), rigid_vars.clone()));
                    self.out.schemes.insert(d, sc);
                } else {
                    self.mono.insert(d, fty);
                }
                self.sigs.insert(d, SigInfo { params, ret, row, row_inferred, givens, wanted_bounds, preds, scope, div_infer, total });
            }
            DefKind::ImplMethod => {
                let f = r.fn_decl(d).unwrap();
                let imp = &r.impls[di.impl_id.unwrap().index()];
                let Some(head_sc) = self.out.impl_heads.get(&imp.id).cloned() else {
                    self.mono.insert(d, Ty::Error);
                    return;
                };
                let rigid_vars: Vec<Ty> = head_sc.names.iter().map(|n| self.s.fresh_rigid(n, Kind::Type)).collect();
                let head = head_sc.ty.instantiate(&rigid_vars);
                let givens: Vec<(TraitId, Ty)> = head_sc.bounds.iter().map(|(t, ty)| (*t, ty.instantiate(&rigid_vars))).collect();
                let mut scope: HashMap<String, Ty> = head_sc.names.iter().cloned().zip(rigid_vars.iter().cloned()).collect();
                let mut rigid_vars = rigid_vars;
                let (params, ret, row) = match imp.trait_id.and_then(|t| {
                    let idx = r.trait_(t).methods.iter().position(|m| m.name == f.name)?;
                    self.out.method_schemes.get(&(t, idx as u32)).cloned()
                }) {
                    Some(ms) => {
                        // A1: the method's own type variables (`b` in
                        // `pick(x: a, y: b) -> b`) are universally quantified,
                        // so the impl must work for every choice: check the
                        // body against skolems, and quantify them in the
                        // method's scheme after the impl head's variables.
                        let mut args = vec![head.clone()];
                        // Associated types: the impl's `type Item = ...` (or,
                        // for a supertrait's, that instance's).
                        let assoc = self.trait_assoc.get(&imp.trait_id.unwrap()).cloned().unwrap_or_default();
                        for (n, owner) in &assoc {
                            let own = self.impl_assoc.get(&(imp.id, n.clone())).map(|t| t.instantiate(&rigid_vars));
                            let t = match own {
                                Some(t) => t,
                                None => self.assoc_type(*owner, &head, n).unwrap_or(Ty::Error),
                            };
                            args.push(t);
                        }
                        for i in (1 + assoc.len())..ms.kinds.len() {
                            let v = self.s.fresh_rigid(&ms.names[i], ms.kinds[i]);
                            rigid_vars.push(v.clone());
                            args.push(v);
                        }
                        match ms.ty.instantiate(&args) {
                            Ty::Fn(p, r, e) => (p, *r, *e),
                            _ => (vec![], Ty::Error, Ty::RowEmpty),
                        }
                    }
                    None => (f.params.iter().map(|_| self.s.fresh_ty()).collect(), self.s.fresh_ty(), Ty::RowEmpty),
                };
                let m = self.module;
                if params.len() != f.params.len() {
                    let msg = format!("`{}` should take {} parameter(s) to match the trait.", f.name, params.len());
                    self.error("E_ARITY", f.name_span, msg);
                }
                for (p, t) in f.params.iter().zip(&params) {
                    if let Some(te) = &p.ty {
                        let ann = self.texpr_in(te, m, &mut scope, Mode::Flex);
                        self.unify_at(t, &ann, p.span);
                    }
                }
                if let Some(te) = &f.ret {
                    let ann = self.texpr_in(te, m, &mut scope, Mode::Flex);
                    self.unify_at(&ret, &ann, te.span());
                }
                let fty = Ty::Fn(params.clone(), Box::new(ret.clone()), Box::new(row.clone()));
                let sc = self.generalize_rigid(&fty, &givens, &rigid_vars);
                self.pre_schemes.insert(d, (sc.clone(), rigid_vars.clone()));
                self.out.schemes.insert(d, sc);
                // An impl method has its trait method's row: it may diverge
                // only when the trait method is unmarked.
                self.sigs.insert(d, SigInfo { params, ret, row, row_inferred: false, givens, wanted_bounds: vec![], preds: vec![], scope, div_infer: false, total: false });
            }
            DefKind::Let => {
                let ItemKind::Let(l) = &r.item(d).kind else { return };
                let t = match &l.ty {
                    Some(te) => {
                        let mut scope = HashMap::new();
                        self.texpr_in(te, self.module, &mut scope, Mode::Flex)
                    }
                    None => self.s.fresh_ty(),
                };
                self.mono.insert(d, t.clone());
                self.let_vars.push(t);
            }
            _ => {}
        }
    }

    fn generalize_rigid(&self, ty: &Ty, bounds: &[(TraitId, Ty)], rigid: &[Ty]) -> Scheme {
        let map = |t: &Ty| -> Option<Ty> {
            if let Ty::Rigid(_) = t {
                rigid.iter().position(|x| x == t).map(|i| Ty::Gen(i as u32))
            } else {
                None
            }
        };
        let kinds = rigid
            .iter()
            .map(|t| match t {
                Ty::Rigid(v) => self.s.rigid_kind(*v),
                _ => Kind::Type,
            })
            .collect();
        let names = rigid
            .iter()
            .map(|t| match t {
                Ty::Rigid(v) => self.s.rigid_name(*v).to_string(),
                _ => "t".into(),
            })
            .collect();
        Scheme { kinds, names, bounds: bounds.iter().map(|(t, b)| (*t, b.map_vars(&mut map.clone()))).collect(), preds: vec![], ty: ty.map_vars(&mut map.clone()) }
    }

    fn infer_def(&mut self, d: DefId) {
        let r = self.r;
        self.enter_def(d);
        let di = r.def(d).clone();
        self.boundary_row = None;
        match di.kind {
            DefKind::Fn | DefKind::ImplMethod => {
                let f = r.fn_decl(d).unwrap();
                let Some(sig) = self.sigs.get(&d).cloned() else { return };
                if f.row.is_some() {
                    self.boundary_row = Some(sig.row.clone());
                }
                self.tvs = sig.scope.clone();
                self.givens = self.with_supers(sig.givens.clone());
                self.pred_givens = sig.preds.clone();
                self.assoc_givens = sig
                    .preds
                    .iter()
                    .filter_map(|p| match p {
                        Pred::AssocEq(t, a, n, b) => Some((*t, a.clone(), n.clone(), b.clone())),
                        _ => None,
                    })
                    .collect();
                self.div_infer = sig.div_infer;
                self.total = sig.total;
                self.total_kw = f.total_kw;
                for (tr, t, span) in &sig.wanted_bounds {
                    self.wanted.push(Wanted { tr: *tr, ty: t.clone(), span: *span, source: self.source, origin: Origin::Bound });
                }
                self.ambient = sig.row.clone();
                self.ctx.push(EffCtx::Fn {
                    name: f.name.clone(),
                    ret_end: f.ret.as_ref().map(|t| t.span().end),
                    row: f.row.clone(),
                    local: false,
                });
                self.fn_body(f, &sig.params, &sig.ret, DivKey::Def(d));
                self.resolve_tail_goals();
                self.check_pending_preds();
                self.finish_literals();
                self.div_infer = false;
                self.total = false;
                self.total_kw = None;
                if let Some(reason) = self.div.get(&DivKey::Def(d)) {
                    self.out.div_reasons.insert(d, reason.message.clone());
                }
            }
            DefKind::Let => {
                let ItemKind::Let(l) = &r.item(d).kind else { return };
                let t = self.mono.get(&d).cloned().unwrap_or(Ty::Error);
                self.ambient = Ty::RowEmpty;
                self.ctx.push(EffCtx::Let(l.name.clone()));
                self.expr(&l.value, Some(&t));
                self.resolve_tail_goals();
                self.check_pending_preds();
                self.finish_literals();
                self.out.def_types.insert(d, t);
            }
            DefKind::Test => {
                let ItemKind::Test(t) = &r.item(d).kind else { return };
                self.ambient = Ty::row(vec![(DIVERGE.into(), vec![])], Ty::RowEmpty);
                self.ctx.push(EffCtx::Test(t.name.clone()));
                self.block(&t.body, None);
                self.resolve_tail_goals();
                self.check_pending_preds();
                self.finish_literals();
                self.out.def_types.insert(d, Ty::unit());
            }
            DefKind::Prop => {
                let ItemKind::Prop(p) = &r.item(d).kind else { return };
                self.ambient = Ty::row(vec![(DIVERGE.into(), vec![])], Ty::RowEmpty);
                self.ctx.push(EffCtx::Prop(p.name.clone()));
                let mut params = Vec::new();
                for prm in &p.params {
                    let t = match &prm.ty {
                        Some(te) => self.texpr(te),
                        None => self.s.fresh_ty(),
                    };
                    self.bind(prm.id, &prm.name, t.clone());
                    if let Some(pat) = &prm.pat {
                        self.pat(pat, &t);
                    }
                    params.push(t);
                }
                self.block(&p.body, Some(&Ty::bool()));
                self.resolve_tail_goals();
                self.check_pending_preds();
                self.finish_literals();
                self.out.def_types.insert(d, Ty::Fn(params, Box::new(Ty::bool()), Box::new(Ty::RowEmpty)));
            }
            _ => {}
        }
    }

    /// A destructuring parameter: it must be irrefutable (`E_REFUTABLE_PARAM`).
    fn param_pat(&mut self, pat: &'r Pat, t: &Ty) {
        self.pat(pat, t);
        if !pat.is_irrefutable_syntax() {
            self.irrefutable.push(PendingIrrefutable { pat, ty: t.clone(), ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "parameter" });
        }
    }

    fn bind(&mut self, id: NodeId, name: &str, t: Ty) {
        self.out.binder_types.insert(id, t);
        self.scope.push((id, name.to_string()));
    }

    /// Shared by top-level and local functions: params, totality, contracts, body.
    fn fn_body(&mut self, f: &'r FnDecl, params: &[Ty], ret: &Ty, key: DivKey) {
        let mark = self.scope.len();
        for (p, t) in f.params.iter().zip(params) {
            self.bind(p.id, &p.name, t.clone());
            if let Some(pat) = &p.pat {
                self.param_pat(pat, t);
            }
        }
        if let Some(reason) = self.div.get(&key) {
            let reason = reason.clone();
            self.require_div(&reason.message, reason.span, "add a `decreases` clause with a measure that shrinks on every call, or drop `total` from `total fn`");
        }
        for c in &f.contracts {
            self.contract_recursion(f, c, key);
            let saved = std::mem::replace(&mut self.ambient, Ty::RowEmpty);
            self.ctx.push(EffCtx::Contract(c.kind));
            match c.kind {
                ContractKind::Requires | ContractKind::SpecRequires => {
                    self.expr(&c.expr, Some(&Ty::bool()));
                }
                ContractKind::Ensures | ContractKind::SpecEnsures => {
                    self.out.binder_types.insert(c.result_id, ret.clone());
                    self.scope.push((c.result_id, "result".into()));
                    self.expr(&c.expr, Some(&Ty::bool()));
                    self.scope.pop();
                }
                ContractKind::Decreases => {
                    self.expr(&c.expr, Some(&Ty::int()));
                }
            }
            self.ctx.pop();
            self.ambient = saved;
        }
        self.ret_stack.push(ret.clone());
        self.block(&f.body, Some(ret));
        self.ret_stack.pop();
        self.scope.truncate(mark);
    }

    /// A9: a contract may not call its own function or anything in the same
    /// recursive group: checking the contract would call the function, which
    /// checks the contract again, without end.
    fn contract_recursion(&mut self, f: &FnDecl, c: &Contract, key: DivKey) {
        let r = self.r;
        let mut hits: Vec<(Span, String)> = Vec::new();
        // The dispatch-augmented graph: a trait method (or operator) whose
        // selected impl is in the group is a call into the group (review S3).
        let g = r.graph_with_dispatch();
        crate::totality::visit_expr(&c.expr, &mut |x| {
            if let (Some(u), DivKey::Def(d)) = (r.dispatch_uses.get(&x.id), key) {
                if let Some(y) = u.all.iter().find(|y| g.scc(d).contains(y)) {
                    let name = if *y == d { f.name.clone() } else { r.def(*y).name.clone() };
                    if !hits.iter().any(|(_, n)| *n == name) {
                        hits.push((x.span, name));
                    }
                    return;
                }
            }
            if !matches!(x.kind, ExprKind::Var(_)) {
                return;
            }
            let hit = match (r.res.get(&x.id), key) {
                (Some(Res::Value(ValueRef::Def(y))), DivKey::Def(d)) if g.scc(d).contains(y) => Some(r.def(*y).name.clone()),
                (Some(Res::Local(LocalId(b))), DivKey::Local(own)) if *b == own => Some(f.name.clone()),
                _ => None,
            };
            if let Some(name) = hit {
                if !hits.iter().any(|(_, n)| *n == name) {
                    hits.push((x.span, name));
                }
            }
        });
        for (span, name) in hits {
            let msg = if name == f.name {
                format!("This `{}` calls `{}` itself. Contracts must be pure and total, but checking it would call `{}`, which checks the contract again, forever.", c.kind.as_str(), name, name)
            } else {
                format!("This `{}` calls `{}`, which is recursive with `{}`. Contracts must be pure and total, but checking it could call `{}` again, forever.", c.kind.as_str(), name, f.name, f.name)
            };
            self.error("E_IMPURE_CONTRACT", span, msg).hint = Some("State the contract with non-recursive helper functions (or none).".into());
        }
    }

    /// May a missing `Diverge` be inferred into the current definition's
    /// row (an unmarked private `fn`, at its own top level)?
    fn div_inferable(&self) -> bool {
        self.div_infer && matches!(self.ctx.last(), Some(EffCtx::Fn { local: false, .. }))
    }

    fn require_div(&mut self, message: &str, span: Span, fix: &str) {
        let z = self.s.zonk(&self.ambient);
        let (labels, tail) = z.row_parts();
        if labels.iter().any(|(l, _)| l == DIVERGE) {
            return;
        }
        if let Ty::Var(v) = tail {
            let fresh = self.s.fresh_erow();
            self.s.bind_var(v, Ty::RowExt(DIVERGE.into(), vec![], Box::new(fresh)));
            return;
        }
        if self.div_inferable() {
            if let Some(d) = self.def {
                self.needs_div.insert(d);
            }
            return;
        }
        let (code, msg, repair) = match self.ctx.last().cloned() {
            Some(EffCtx::Fn { local: false, .. }) if self.total => {
                // Drop the `total` keyword (and the space after it).
                let repair = self.total_kw.map(|kw| RepairEdit {
                    description: "drop `total`".into(),
                    start: kw.start,
                    end: kw.end + 1,
                    replacement: String::new(),
                    required_digest: String::new(),
                    applicability: "authority-change".into(),
                });
                ("E_NOT_TOTAL", format!("{} This function is declared `total fn`, so it must always finish.", message), repair)
            }
            Some(EffCtx::Fn { ret_end, row: declared, .. }) => {
                let repair = self.row_repair(ret_end, declared.as_ref(), &[DIVERGE.to_string()]);
                ("E_DIVERGENCE", format!("{} This function is declared total (no `Diverge` in its effects).", message), repair)
            }
            Some(EffCtx::Contract(k)) => ("E_IMPURE_CONTRACT", format!("{} Contracts (`{}`) must be pure and total.", message, k.as_str()), None),
            Some(EffCtx::Assert) => ("E_IMPURE_CONTRACT", format!("{} Assertions must be pure and total.", message), None),
            Some(EffCtx::Let(n)) => ("E_DIVERGENCE", format!("{} The constant `{}` must be total.", message, n), None),
            _ => ("E_DIVERGENCE", message.to_string(), None),
        };
        let d = self.error(code, span, msg);
        d.hint = Some(format!("To fix this, {}.", fix));
        if let Some(rp) = repair {
            d.repairs.push(rp);
        }
    }

    /// Repair edit that adds `labels` to a function's declared row.
    fn row_repair(&self, ret_end: Option<usize>, declared: Option<&RowExpr>, labels: &[String]) -> Option<RepairEdit> {
        let ret_end = ret_end?;
        let (start, end, text) = match declared {
            None => (ret_end, ret_end, format!(" ! {{{}}}", labels.join(", "))),
            Some(rw) => {
                let mut names: Vec<String> = rw.labels.iter().map(|l| crate::fmt::row_to_string(&RowExpr { labels: vec![l.clone()], rest: None, span: l.span }).trim_matches(|c| c == '{' || c == '}').to_string()).collect();
                for l in labels {
                    if !names.contains(l) {
                        names.push(l.clone());
                    }
                }
                let rest = rw.rest.as_ref().map(|v| format!(" | {}", v)).unwrap_or_default();
                (rw.span.start, rw.span.end, format!("{{{}{}}}", names.join(", "), rest))
            }
        };
        Some(RepairEdit {
            description: format!("allow {} in the signature", labels.join(", ")),
            start,
            end,
            replacement: text,
            required_digest: String::new(),
            applicability: "authority-change".into(),
        })
    }

    // -----------------------------------------------------------------------
    // Effects

    fn labels_of(&self, row: &Ty) -> (Vec<String>, bool) {
        let (labels, tail) = self.s.zonk(row).row_parts();
        (labels.into_iter().map(|(l, _)| l).collect(), !matches!(tail, Ty::RowEmpty))
    }

    /// Record the effects of `row` in every active `OneShot` region
    /// (labels handled by handlers inside the region are not collected).
    fn collect(&mut self, row: &Ty, span: Span) {
        self.collect_from(row, span, None);
    }

    /// `collect` for the latent row of a continuation captured at handler
    /// position `cont` (audit H2): it is excluded from its own clause's
    /// region (and regions nested in that clause at the same position),
    /// but collected by every region of a handler nested inside it.
    fn collect_from(&mut self, row: &Ty, span: Span, cont: Option<usize>) {
        if self.collectors.is_empty() {
            return;
        }
        let (labels, mut tail) = self.s.zonk(row).row_parts();
        // `OneShot` tail closure: a local closure's still-flexible latent row
        // called inside a one-shot region performs only the labels it has
        // now; it may not absorb the ambient row (which can hold `multi`
        // effects handled further out).
        if let (Ty::Var(v), true) = (&tail, self.flex_local) {
            let (_, amb_tail) = self.s.zonk(&self.ambient).row_parts();
            if amb_tail != tail {
                self.s.bind_var(*v, Ty::RowEmpty);
                tail = Ty::RowEmpty;
            }
        }
        for c in self.collectors.iter_mut() {
            if cont.is_some_and(|p| p >= c.nest) {
                continue;
            }
            // Each handler inside the region handles one occurrence of its
            // own label (audit H2: `{Amb, Amb}` under one `Amb` handler
            // still performs an `Amb` in the region).
            let mut inner: Vec<Option<&(String, Vec<Ty>)>> = self.handled[c.depth.min(self.handled.len())..].iter().rev().map(Some).collect();
            for (l, args) in &labels {
                let s = &self.s;
                let hit = inner.iter_mut().find(|h| h.is_some_and(|(hl, ha)| hl == l && !s.args_apart(args, ha)));
                match hit {
                    Some(h) => *h = None,
                    None => c.labels.push((l.clone(), span)),
                }
            }
            if let Ty::Rigid(_) = tail {
                c.tails.push((tail.clone(), span));
            }
        }
    }

    /// Whether checking is directly in a named function's body: the nearest
    /// function context is the definition itself, not a lambda or a local
    /// `fn`.
    fn at_fn_boundary(&self) -> bool {
        self.boundary_row.is_some()
            && self
                .ctx
                .iter()
                .rev()
                .find(|c| matches!(c, EffCtx::Fn { .. } | EffCtx::Lambda))
                .is_some_and(|c| matches!(c, EffCtx::Fn { local: false, .. }))
    }

    /// Row weakening `row <= ambient` with effect elaboration (PLAN_V1
    /// §1.2): labels match by three-valued matching (identical, apart or
    /// undetermined); a repeated label contracts onto one ambient label
    /// (`Dup[L]`); a rigid callee tail is lifted past the ambient labels in
    /// front of it (`Mask[L]`), and the obligation is queued while the
    /// ambient tail is still flexible. Returns the labels that don't fit.
    fn weaken(&mut self, callee: &Ty, amb: &Ty, span: Span, call: Option<NodeId>) -> Vec<String> {
        let (cl, ct) = self.s.zonk(callee).row_parts();
        let (mut al, mut at) = self.s.zonk(amb).row_parts();
        let mut consumed = vec![false; al.len()];
        let mut missing = Vec::new();
        let mut dups = Vec::new();
        let throw_label = self.throw_label();
        let error_ty = self.std_type("Error").map(|t| Ty::Con(TyCon::Adt(t), vec![]));
        for (l, args) in &cl {
            let args: Vec<Ty> = args.iter().map(|a| self.s.zonk(a)).collect();
            if l == DIVERGE {
                // `Diverge` is idempotent.
                if al.iter().any(|(x, _)| x == DIVERGE) {
                    continue;
                }
            } else {
                let cands: Vec<usize> = (0..al.len()).filter(|j| al[*j].0 == *l).collect();
                // An unannotated handler of this effect (its instance still
                // open) catches every instance performed inside it, unless a
                // nearer handler takes exactly this instance; it then checks
                // that it saw only one (`close_handler`).
                let open_j = cands.iter().copied().find(|j| self.open_handlers.iter().any(|h| h.label == *l && h.args.iter().map(|a| self.s.zonk(a)).collect::<Vec<_>>() == al[*j].1));
                let pick = cands
                    .iter()
                    .copied()
                    .find(|j| !consumed[*j] && open_j.is_none_or(|o| *j < o) && self.s.identical(&args, &al[*j].1))
                    .or(open_j)
                    .or_else(|| cands.iter().copied().find(|j| !consumed[*j] && !self.s.args_apart(&args, &al[*j].1)));
                let dup = if pick.is_none() { cands.iter().copied().find(|j| !self.s.args_apart(&args, &al[*j].1)) } else { None };
                if let Some(j) = pick.or(dup) {
                    if pick.is_some() {
                        consumed[j] = true;
                    } else {
                        dups.push((l.clone(), al[j].1.clone()));
                    }
                    let target = al[j].1.clone();
                    if !self.s.identical(&args, &target) {
                        // Undetermined: an open handler collects the
                        // instance; otherwise the arguments unify.
                        let s = &self.s;
                        match self.open_handlers.iter_mut().rev().find(|h| h.label == *l && h.args.iter().map(|a| s.zonk(a)).collect::<Vec<_>>() == target) {
                            Some(h) => h.seen.push((args.clone(), span)),
                            None => {
                                if self.s.unify_args(&args, &target).is_err() {
                                    missing.push(label_name(l).to_string());
                                }
                            }
                        }
                    }
                    continue;
                }
                // Fable Twist C: `Throw[t]` converts through `ToError[t]`
                // only at a named function's boundary: directly in its body
                // (not in a lambda or local `fn`, whose throws may escape
                // it), into the `Throw[Error]` its declared row carries (not
                // one an inner `handle` adds).
                let at_boundary = self.at_fn_boundary();
                let own_from = self.boundary_row.as_ref().map(|b| al.len().saturating_sub(self.s.zonk(b).row_parts().0.len()));
                let converts = at_boundary
                    && Some(l) == throw_label.as_ref()
                    && args.len() == 1
                    && error_ty.is_some()
                    && own_from.is_some_and(|from| cands.iter().any(|j| *j >= from && al[*j].1.len() == 1 && self.s.zonk(&al[*j].1[0]) == *error_ty.as_ref().unwrap()));
                if converts {
                    if let Some(te) = self.r.trait_named("ToError") {
                        self.wanted.push(Wanted { tr: te, ty: args[0].clone(), span, source: self.source, origin: Origin::Use("converting to the declared `Throw[Error]`".into()) });
                    }
                    if let Some(id) = call {
                        self.out.throw_conversions.entry(id).or_default().push(args[0].clone());
                    }
                    if let Some(d) = self.def {
                        let ws = self.out.throw_witnesses.entry(d).or_default();
                        if !ws.contains(&args[0]) {
                            ws.push(args[0].clone());
                        }
                    }
                    continue;
                }
            }
            // No ambient label: extend a flexible ambient tail.
            if let Ty::Var(v) = at {
                let fresh = self.s.fresh_erow();
                self.s.bind_var(v, Ty::RowExt(l.clone(), args.clone(), Box::new(fresh.clone())));
                al.push((l.clone(), args));
                consumed.push(true);
                at = fresh;
                continue;
            }
            if l == DIVERGE && self.div_inferable() {
                if let Some(d) = self.def {
                    self.needs_div.insert(d);
                }
                continue;
            }
            missing.push(label_name(l).to_string());
        }
        let front: Vec<(String, Vec<Ty>)> = al.iter().zip(&consumed).filter(|((l, _), c)| !**c && l != DIVERGE).map(|(x, _)| x.clone()).collect();
        let mut masks = Vec::new();
        match &ct {
            Ty::RowEmpty | Ty::Error => {}
            Ty::Var(v) if at == ct => {
                let _ = v;
                masks = front;
            }
            Ty::Var(_) => {
                // A flexible callee tail takes the rest of the ambient row
                // (unification: no masking).
                // A failed unification (the tail was already bound by a
                // sibling call, audit M1) is reported, never ignored.
                let rest: Vec<(String, Vec<Ty>)> = al.iter().zip(&consumed).filter(|(_, c)| !**c).map(|(x, _)| x.clone()).collect();
                let rest = Ty::row(rest, at.clone());
                if self.s.unify(&ct, &rest).is_err() {
                    missing.push(self.show_row(&ct));
                }
            }
            _ => {
                if at == ct {
                    masks = front;
                } else if let Ty::Var(av) = at {
                    self.tail_goals.push(TailGoal { amb_var: av, tail: ct.clone(), front, call, span, source: self.source });
                } else {
                    missing.push(self.show_row(&ct));
                }
            }
        }
        if let Some(id) = call {
            let masks: Vec<EffectLabel> = masks.iter().filter_map(|(l, a)| self.evidence(l, a)).collect();
            let dups: Vec<EffectLabel> = dups.iter().filter_map(|(l, a)| self.evidence(l, a)).collect();
            if !masks.is_empty() {
                self.out.masks.entry(id).or_default().extend(masks);
            }
            if !dups.is_empty() {
                self.out.dups.entry(id).or_default().extend(dups);
            }
        }
        missing
    }

    /// The full identity of the row label `l` with arguments `args` (for
    /// `E@s`, the last argument is the instance). Labels resolve to their
    /// effect by the unique row label, never by name.
    fn evidence(&self, l: &str, args: &[Ty]) -> Option<EffectLabel> {
        let (base, inst) = label_base(l);
        let effect = self.r.effect_by_label(base)?;
        let mut args: Vec<Ty> = args.iter().map(|a| self.s.zonk(a)).collect();
        let instance = if inst { args.pop() } else { None };
        Some(EffectLabel { effect, args, instance })
    }

    /// Discharge queued tail obligations: the ambient tail becomes the
    /// callee's rigid tail and every label in front of it is masked.
    fn resolve_tail_goals(&mut self) {
        let goals = std::mem::take(&mut self.tail_goals);
        for g in goals {
            let (labels, tail) = self.s.zonk(&Ty::Var(g.amb_var)).row_parts();
            let ok = if tail == g.tail {
                true
            } else if let Ty::Var(v) = tail {
                self.s.unify(&Ty::Var(v), &g.tail).is_ok()
            } else {
                false
            };
            if !ok {
                self.source = g.source;
                let msg = format!("This call may perform any effect in `{}`, but the effects available here are fixed and don't include them.", self.show_row(&g.tail));
                self.error("E_UNHANDLED_EFFECT", g.span, msg).hint = Some(format!("Allow `{}` in the enclosing row (`! {{... | {}}}`).", self.show_row(&g.tail), self.show_row(&g.tail)));
                continue;
            }
            let mut masks = g.front;
            masks.extend(labels.into_iter().filter(|(l, _)| l != DIVERGE));
            let masks: Vec<EffectLabel> = masks.iter().filter_map(|(l, a)| self.evidence(l, a)).collect();
            if let (Some(id), false) = (g.call, masks.is_empty()) {
                self.out.masks.entry(id).or_default().extend(masks);
            }
        }
    }

    /// `use_effects` for a call: `collect` records the effects in active
    /// `OneShot` regions (not for `resume`, whose latent row is excluded).
    fn use_effects_at(&mut self, row: &Ty, span: Span, what: &str, call: Option<NodeId>, collect: bool) {
        if collect {
            self.collect(row, span);
        }
        let amb = self.ambient.clone();
        let mut missing = self.weaken(row, &amb, span, call);
        if missing.is_empty() {
            return;
        }
        missing.dedup();
        let missing: Vec<String> = missing.into_iter().map(|m| if m == DIVERGE { "Diverge".to_string() } else { m }).collect();
        let list = missing.iter().map(|m| format!("`{}`", m)).collect::<Vec<_>>().join(" and ");
        let ctx = self.ctx.last().cloned();
        let explain = |l: &str| -> &'static str {
            match l {
                "Stdout" => "prints text",
                "Stderr" => "prints to standard error",
                "Stdin" => "reads input",
                "ReadFS" => "reads files",
                "WriteFS" => "writes files",
                "RuntimeStats" => "reads the runtime's allocation counters",
                "Clock" => "reads the clock",
                "Rand" => "uses randomness",
                "Diverge" => "might not terminate",
                _ => "performs this effect",
            }
        };
        let why = explain(&missing[0]);
        if missing.len() == 1 && missing[0] == "Diverge" && !matches!(ctx, Some(EffCtx::Contract(_) | EffCtx::Assert)) {
            // Hidden `Diverge`: the caller must terminate.
            let who = match &ctx {
                Some(EffCtx::Fn { name, .. }) if self.total => format!("`{}` is declared `total fn`", name),
                Some(EffCtx::Fn { name, .. }) => format!("`{}` must terminate", name),
                Some(EffCtx::Let(n)) => format!("the constant `{}` must be total", n),
                _ => "this code must terminate".to_string(),
            };
            let msg = format!("{}, but it calls `{}`, which might not terminate.", who, what);
            self.error("E_DIVERGENCE", span, msg).hint = Some(format!("Declare `{}` as `total fn` (D1 must then prove it terminates), or let the caller diverge.", what));
            return;
        }
        match ctx {
            Some(EffCtx::Fn { name, ret_end, row: declared, local }) => {
                let kind = if declared.is_some() { "only allows the effects it declares" } else { "is declared pure (`-> T` with no `!` means no effects)" };
                let msg = format!("`{}` {}, but it calls `{}`, which needs {} (it {}).", name, kind, what, list, why);
                let repair = if local { None } else { self.row_repair(ret_end, declared.as_ref(), &missing) };
                let hint = format!("Handle {} inside `{}`, or add {} to its signature (`! {{{}}}`).", list, name, list, missing.join(", "));
                let d = self.error("E_UNHANDLED_EFFECT", span, msg);
                d.hint = Some(hint);
                if let Some(rp) = repair {
                    d.repairs.push(rp);
                }
            }
            Some(EffCtx::Contract(k)) => {
                let msg = format!("Contracts must be pure, but this `{}` calls `{}`, which needs {} (it {}).", k.as_str(), what, list, why);
                self.error("E_IMPURE_CONTRACT", span, msg).hint = Some("Contracts are checked (or erased) without running effects. Compute the value with a pure function instead.".into());
            }
            Some(EffCtx::Assert) => {
                let msg = format!("Assertions must be pure, but this `assert` calls `{}`, which needs {} (it {}).", what, list, why);
                self.error("E_IMPURE_CONTRACT", span, msg).hint = Some("Compute the value first (`let ok = ...;`) and then `assert ok`.".into());
            }
            Some(EffCtx::Test(n)) => {
                let msg = format!("Tests must be hermetic, but test \"{}\" calls `{}`, which needs {} (it {}).", n, what, list, why);
                let hint = if missing.iter().any(|m| m == "Rand") {
                    "Wrap the random part in `seeded(42, fn() { ... })` (or `with seeded(42);`) to make it deterministic.".to_string()
                } else {
                    format!("Handle {} inside the test with a `handle` block that fakes it.", list)
                };
                self.error("E_NONHERMETIC_TEST", span, msg).hint = Some(hint);
            }
            Some(EffCtx::Prop(n)) => {
                let msg = format!("Properties must be hermetic, but prop \"{}\" calls `{}`, which needs {}.", n, what, list);
                self.error("E_NONHERMETIC_TEST", span, msg).hint = Some("Handle the effect inside the property.".into());
            }
            Some(EffCtx::Let(n)) => {
                let msg = format!("Top-level constants must be pure, but `{}` calls `{}`, which needs {}.", n, what, list);
                self.error("E_IMPURE_CONSTANT", span, msg).hint = Some("Make it a function instead: `fn name() { ... }`.".into());
            }
            Some(EffCtx::Lambda) | None => {
                let msg = format!("This code calls `{}`, which needs {}, but the surrounding function value may only use {}.", what, list, self.show_row(&amb));
                self.error("E_UNHANDLED_EFFECT", span, msg).hint = Some("Pass this function somewhere that allows the effect, or handle it inside.".into());
            }
        }
    }

    // -----------------------------------------------------------------------
    // Unification with reporting

    fn unify_at(&mut self, expected: &Ty, actual: &Ty, span: Span) -> bool {
        match self.s.unify(expected, actual) {
            Ok(()) => true,
            Err(err) => {
                self.report_mismatch(expected, actual, span, err);
                false
            }
        }
    }

    fn report_mismatch(&mut self, expected: &Ty, actual: &Ty, span: Span, err: UnifyError) {
        let mut p = TyPrinter::new(self.r, &self.s);
        let e = p.ty(expected);
        let a = p.ty(actual);
        let ed = p.desc(expected);
        let ad = p.desc(actual);
        let ez = self.s.zonk_display(expected);
        let az = self.s.zonk_display(actual);
        let (code, msg) = match &err {
            UnifyError::Occurs(..) => ("E_INFINITE_TYPE", format!("This expression would need an infinite type: `{}` would have to contain itself.", a)),
            UnifyError::Arity(x, y) => ("E_ARITY", format!("I expected a function taking {} argument(s), but this one takes {}.", x, y)),
            UnifyError::MissingLabel(l, _) if l.starts_with(FIELD_PREFIX) => ("E_RECORD_FIELD", format!("The record field `{}` is missing: expected `{}`, but this is `{}`.", label_display(l), e, a)),
            UnifyError::MissingLabel(l, _) => ("E_EFFECT_MISMATCH", format!("The effect `{}` doesn't fit here: expected `{}`, but this is `{}`.", l, e, a)),
            _ => ("E_TYPE_MISMATCH", format!("I expected this to be `{}`, but it is `{}`.", e, a)),
        };
        let mut d = Diagnostic::error(code, self.source, span, msg);
        d.expected = Some(e.clone());
        d.actual = Some(a.clone());
        d.expected_type = Some(ed);
        d.actual_type = Some(ad);
        match (&ez, &az) {
            (Ty::Con(TyCon::Float, _), Ty::Con(TyCon::Int, _)) => {
                d.hint = Some("Ints and Floats don't mix automatically. Use `to_float(...)` to turn an Int into a Float (or write the literal with a `.0`).".into());
                let text = self.slice(span);
                if !text.is_empty() {
                    let rep = if text.chars().all(|c| c.is_ascii_digit()) { format!("{}.0", text) } else { format!("to_float({})", text) };
                    d.repairs.push(RepairEdit { description: "convert to Float".into(), start: span.start, end: span.end, replacement: rep, required_digest: String::new(), applicability: "machine-applicable".into() });
                }
            }
            (Ty::Con(TyCon::Int, _), Ty::Con(TyCon::Float, _)) => {
                d.hint = Some("Use `to_int(...)` to truncate a Float to an Int.".into());
            }
            (Ty::Con(TyCon::String, _), _) if !matches!(az, Ty::Var(_)) => {
                d.hint = Some("Use `show(...)` to turn a value into text.".into());
                let text = self.slice(span);
                if !text.is_empty() {
                    d.repairs.push(RepairEdit { description: "convert with show".into(), start: span.start, end: span.end, replacement: format!("show({})", text), required_digest: String::new(), applicability: "maybe-incorrect".into() });
                }
            }
            (Ty::Fn(..), Ty::Fn(..)) => {
                d.hint = Some("Function types must agree on parameters, result and effects (`! {...}`).".into());
            }
            _ => {}
        }
        self.diags.push(d);
    }

    // -----------------------------------------------------------------------
    // Expressions

    fn expr(&mut self, e: &'r Expr, expected: Option<&Ty>) -> Ty {
        let t = self.expr_inner(e, expected);
        if let Some(exp) = expected {
            if !matches!(e.kind, ExprKind::Hole(_)) {
                self.unify_at(exp, &t, e.span);
            }
        }
        self.out.expr_types.insert(e.id, t.clone());
        t
    }

    fn expected_or_fresh(&mut self, expected: Option<&Ty>) -> Ty {
        match expected {
            Some(t) => t.clone(),
            None => self.s.fresh_ty(),
        }
    }

    fn value_ref_type(&mut self, e: &'r Expr, v: ValueRef, name: &str) -> Ty {
        let r = self.r;
        let ty = match v {
            ValueRef::Def(d) => {
                if let Some(sc) = self.out.schemes.get(&d).cloned() {
                    let open = matches!(r.def(d).kind, DefKind::Fn | DefKind::ImplMethod);
                    self.instantiate(&sc, e.span, name, open)
                } else if let Some(t) = self.mono.get(&d).cloned() {
                    t
                } else if let Some(t) = self.out.def_types.get(&d).cloned() {
                    t
                } else {
                    self.s.fresh_ty()
                }
            }
            ValueRef::Ctor(c) => {
                let sc = self.out.ctor_schemes[c.index()].clone();
                self.instantiate(&sc, e.span, name, true)
            }
            ValueRef::Op(o) => {
                let eff = r.op(o).effect;
                if r.effect(eff).is_cap {
                    let msg = format!("`{}` is an operation of the capability effect `{}`, so it is performed through a named handler: `h.{}(...)`.", name, r.effect(eff).name, r.op(o).name);
                    self.error("E_CAP_OPERATION", e.span, msg).hint = Some(format!("Handle `{}` with `handle ... as h {{ ... }}` and call `h.{}(...)` inside.", r.effect(eff).name, r.op(o).name));
                }
                let sc = self.out.op_schemes[o.index()].clone();
                let args: Vec<Ty> = sc.kinds.iter().map(|k| self.s.fresh(*k)).collect();
                let ty = sc.ty.instantiate(&args);
                // `{E | fresh}`
                match ty {
                    Ty::Fn(p, rt, row) => {
                        let (labels, _) = row.row_parts();
                        let fresh = self.s.fresh_erow();
                        Ty::Fn(p, rt, Box::new(Ty::row(labels, fresh)))
                    }
                    other => other,
                }
            }
            ValueRef::Builtin(b) => {
                let sc = self.out.builtin_schemes[b.index()].clone();
                self.instantiate(&sc, e.span, name, true)
            }
            ValueRef::Method(t, i) => {
                let sc = self.out.method_schemes.get(&(t, i)).cloned().unwrap_or_else(|| Scheme::mono(Ty::Error));
                self.instantiate(&sc, e.span, name, true)
            }
        };
        self.out.insts.insert(e.id, Inst { target: Target::Value(v), ty: ty.clone() });
        ty
    }

    fn expr_inner(&mut self, e: &'r Expr, expected: Option<&Ty>) -> Ty {
        let r = self.r;
        match &e.kind {
            ExprKind::Int(_) => self.literal(e, false, expected),
            ExprKind::BigInt(digits) => {
                let d = self.error("E_INT_LITERAL_RANGE", e.span, crate::parser::big_int_message(digits));
                d.hint = Some("Arbitrary-precision integers (`BigInt`) land in a later release; the literal's exact digits are kept for them.".into());
                Ty::int()
            }
            ExprKind::Float(_) => self.literal(e, true, expected),
            ExprKind::Str(_) => Ty::string(),
            ExprKind::Bool(_) => Ty::bool(),
            ExprKind::Unit => Ty::unit(),
            ExprKind::Var(p) | ExprKind::Ctor(p) => match r.res.get(&e.id).copied() {
                // First-class `resume`: a continuation (never `Send`).
                Some(Res::Local(LocalId(b))) if r.clause_op.contains_key(&b) => {
                    let k = self.out.binder_types.get(&b).cloned().unwrap_or(Ty::Error);
                    Ty::Con(TyCon::Cont, vec![k])
                }
                Some(Res::Local(LocalId(b))) => self.local_use(e, b),
                Some(Res::Value(v)) => self.value_ref_type(e, v, &p.to_text()),
                None => Ty::Error,
            },
            ExprKind::Hole(name) => {
                let t = self.expected_or_fresh(expected);
                self.holes.push(HoleRec {
                    name: name.clone(),
                    span: e.span,
                    source: self.source,
                    module: self.module,
                    ty: t.clone(),
                    ambient: self.ambient.clone(),
                    scope: self.scope.clone(),
                    def: self.def,
                });
                t
            }
            ExprKind::Call(..) => {
                let (callee, args) = e.call_parts().unwrap();
                self.call(e, callee, &args, expected)
            }
            ExprKind::Binary(BinOp::Pipe, lhs, rhs) if r.pipe_placeholders.contains(&e.id) => {
                // `x |> f(a, _)` is `f(a, x)`.
                let ExprKind::Call(f, a) = &rhs.kind else { return Ty::Error };
                let args: Vec<&'r Expr> = a.iter().map(|x| if matches!(x.kind, ExprKind::Placeholder) { &**lhs } else { x }).collect();
                self.call(e, f, &args, expected)
            }
            ExprKind::Binary(BinOp::Pipe, ..) => {
                let (callee, args) = e.call_parts().unwrap();
                self.call(e, callee, &args, expected)
            }
            ExprKind::Field(base, name, nspan) => {
                let bt = self.expr(base, None);
                if let Ty::Con(TyCon::Cap(eff), cargs) = self.s.shallow(&bt) {
                    return self.cap_op(eff, &cargs, name, *nspan, e);
                }
                self.field_access(&bt, name, *nspan).unwrap_or(Ty::Error)
            }
            ExprKind::Index(base, idx) => self.index(e, base, idx, expected, false),
            ExprKind::Unary(UnOp::Not, x) => {
                self.expr(x, Some(&Ty::bool()));
                Ty::bool()
            }
            ExprKind::Unary(UnOp::Neg, x) => {
                let t = self.expected_or_fresh(expected);
                if self.op_literal == Some(e.id) && is_num_literal(x) {
                    self.op_literal = Some(x.id);
                }
                self.expr(x, Some(&t));
                self.trait_op(e, "Neg", 0, &t, Origin::BinOp { op: BinOp::Sub, expr: e.span, lhs: x.span, rhs: x.span });
                t
            }
            ExprKind::Binary(op, l, rhs) => self.binary(e, *op, l, rhs, expected),
            ExprKind::Lambda(params, body) => self.lambda(params, body, expected),
            ExprKind::If(c, then, els) => {
                self.expr(c, Some(&Ty::bool()));
                let t = match els {
                    Some(_) => self.expected_or_fresh(expected),
                    None => Ty::unit(),
                };
                if els.is_none() {
                    if let Some(exp) = expected {
                        self.unify_at(exp, &Ty::unit(), e.span);
                    }
                }
                self.block(then, Some(&t));
                if let Some(x) = els {
                    self.expr(x, Some(&t));
                }
                t
            }
            ExprKind::Match(scrut, arms) => {
                let st = self.expr(scrut, None);
                let t = self.expected_or_fresh(expected);
                for a in arms {
                    let mark = self.scope.len();
                    self.pat(&a.pat, &st);
                    if let Some(g) = &a.guard {
                        self.expr(g, Some(&Ty::bool()));
                    }
                    self.expr(&a.body, Some(&t));
                    self.scope.truncate(mark);
                }
                self.matches.push(PendingMatch { arms, scrut: st, ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), span: e.span, source: self.source, div: self.div_ctx() });
                t
            }
            ExprKind::Handle(body, h) => self.handle(e, body, h, expected),
            ExprKind::Block(b) => self.block(b, expected),
            ExprKind::Record(fields) => {
                let labels: Vec<(String, Vec<Ty>)> = fields.iter().map(|f| (field_label(&f.name), vec![self.expr(&f.value, None)])).collect();
                Ty::Record(Box::new(Ty::row(labels, Ty::RowEmpty)))
            }
            ExprKind::RecordUpdate(base, fields) => {
                let bt = self.expr(base, expected);
                let rest = self.s.fresh_rrow();
                let mut labels = Vec::new();
                let mut tys = Vec::new();
                for f in fields {
                    let t = self.s.fresh_ty();
                    labels.push((field_label(&f.name), vec![t.clone()]));
                    tys.push(t);
                }
                let want = Ty::Record(Box::new(Ty::row(labels, rest)));
                if self.s.unify(&want, &bt).is_err() {
                    let msg = format!("This record update needs a record with fields {}, but the base is `{}`.", fields.iter().map(|f| format!("`{}`", f.name)).collect::<Vec<_>>().join(", "), self.show(&bt));
                    self.error("E_RECORD_FIELD", base.span, msg);
                }
                for (f, t) in fields.iter().zip(&tys) {
                    self.expr(&f.value, Some(t));
                }
                bt
            }
            ExprKind::Array(items) => {
                let elem = match expected.map(|t| self.s.shallow(t)) {
                    Some(Ty::Con(TyCon::Array, a)) => a[0].clone(),
                    _ => self.s.fresh_ty(),
                };
                for it in items {
                    self.expr(it, Some(&elem));
                }
                Ty::array(elem)
            }
            ExprKind::Tuple(items) => {
                let exp: Option<Vec<Ty>> = match expected.map(|t| self.s.shallow(t)) {
                    Some(Ty::Tuple(ts)) if ts.len() == items.len() => Some(ts),
                    _ => None,
                };
                let tys = items.iter().enumerate().map(|(i, it)| self.expr(it, exp.as_ref().map(|v| &v[i]))).collect();
                Ty::Tuple(tys)
            }
            ExprKind::Ascribe(x, te) => {
                let t = self.texpr_local(te);
                self.expr(x, Some(&t));
                t
            }
            ExprKind::Assert(x) => {
                // Review S7: like `requires`/`ensures` (DESIGN.md §4.7), an
                // assertion is checked in the empty effect row, so it can
                // neither perform effects nor diverge.
                let saved = std::mem::replace(&mut self.ambient, Ty::RowEmpty);
                self.ctx.push(EffCtx::Assert);
                self.expr(x, Some(&Ty::bool()));
                self.ctx.pop();
                self.ambient = saved;
                Ty::unit()
            }
            ExprKind::Interp(_)
            | ExprKind::For { .. }
            | ExprKind::While { .. }
            | ExprKind::Break
            | ExprKind::Continue
            | ExprKind::Placeholder
            | ExprKind::Return(_)
            | ExprKind::Try(_)
            | ExprKind::StructLit { .. }
            | ExprKind::Dict(_) => self.expr_v02a(e, expected),
            ExprKind::Resume(args) => {
                let Some(b) = r.resume_of.get(&e.id) else { return Ty::Error };
                let kt = self.out.binder_types.get(b).cloned().unwrap_or(Ty::Error);
                match self.s.shallow(&kt) {
                    Ty::Fn(params, ret, row) => {
                        if args.is_empty() && params.len() == 1 {
                            // `resume()` is `resume(())`.
                            if self.s.unify(&params[0], &Ty::unit()).is_err() {
                                let msg = format!("`resume()` resumes with `()`, but this operation returns `{}`: write `resume(value)`.", self.show(&params[0]));
                                self.error("E_TYPE_MISMATCH", e.span, msg);
                            }
                        } else if params.len() != args.len() {
                            let msg = format!("`resume` takes {} argument(s) here, but I see {}.", params.len(), args.len());
                            self.error("E_ARITY", e.span, msg);
                            for a in args {
                                self.expr(a, None);
                            }
                        } else {
                            for (a, p) in args.iter().zip(&params) {
                                self.expr(a, Some(p));
                            }
                        }
                        // `resume`'s latent row is excluded from its own
                        // clause's `OneShot` region (PLAN_V1 §1.2), not from
                        // the regions of handlers nested in that clause.
                        let pos = self.cont_pos.get(b).copied();
                        self.collect_from(&row, e.span, Some(pos.unwrap_or(usize::MAX)));
                        self.use_effects_at(&row, e.span, "resume", None, false);
                        *ret
                    }
                    _ => Ty::Error,
                }
            }
        }
    }

    /// The v0.2a surface expressions (kept out of `expr_inner` so its
    /// stack frame stays small for deeply nested programs).
    fn expr_v02a(&mut self, e: &'r Expr, expected: Option<&Ty>) -> Ty {
        let r = self.r;
        match &e.kind {
            // `"x = {x}"`: every interpolated value must be `Display`.
            ExprKind::Interp(parts) => {
                let disp = r.trait_named("Display");
                for p in parts {
                    if let InterpPart::Expr { expr: x, .. } = p {
                        let t = self.expr(x, None);
                        if let Some(d) = disp {
                            self.wanted.push(Wanted { tr: d, ty: t, span: x.span, source: self.source, origin: Origin::Use("string interpolation".into()) });
                        }
                    }
                }
                Ty::string()
            }
            ExprKind::For { pat, iter, body } => {
                let it = self.expr(iter, None);
                let item = self.s.fresh_ty();
                if let Some(tr) = r.trait_named("Iterable") {
                    self.wanted.push(Wanted { tr, ty: it.clone(), span: iter.span, source: self.source, origin: Origin::Use("`for`".into()) });
                    if !self.solve_assoc(tr, &it, "Item", &item, iter.span) {
                        self.assoc_deferred.push((Pred::AssocEq(tr, it.clone(), "Item".into(), item.clone()), iter.span, self.source));
                    }
                }
                let mark = self.scope.len();
                self.pat(pat, &item);
                if !pat.is_irrefutable_syntax() {
                    self.irrefutable.push(PendingIrrefutable { pat, ty: item.clone(), ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "`for` loop" });
                }
                self.block(body, None);
                self.scope.truncate(mark);
                self.out.for_items.insert(e.id, item);
                Ty::unit()
            }
            ExprKind::While { cond, body } => {
                self.expr(cond, Some(&Ty::bool()));
                self.block(body, None);
                Ty::unit()
            }
            // Control transfers never produce a value here: they fit any type.
            ExprKind::Break | ExprKind::Continue => self.expected_or_fresh(expected),
            ExprKind::Placeholder => Ty::Error,
            ExprKind::Return(x) => {
                let rt = self.ret_stack.last().cloned();
                match (x, rt) {
                    (Some(x), Some(rt)) => {
                        self.expr(x, Some(&rt));
                    }
                    (Some(x), None) => {
                        self.expr(x, None);
                    }
                    (None, Some(rt)) => {
                        self.unify_at(&rt, &Ty::unit(), e.span);
                    }
                    (None, None) => {}
                }
                self.expected_or_fresh(expected)
            }
            ExprKind::Try(x) => self.try_expr(e, x),
            ExprKind::StructLit { base, fields, .. } => {
                let Some(c) = r.struct_ctor.get(&e.id).copied() else {
                    if let Some(b) = base {
                        self.expr(b, None);
                    }
                    for f in fields {
                        self.expr(&f.value, None);
                    }
                    return Ty::Error;
                };
                let tid = r.ctor(c).type_id;
                let nparams = self.out.ctor_schemes[c.index()].kinds.len();
                let args: Vec<Ty> = match expected.map(|t| self.s.shallow(t)) {
                    Some(Ty::Con(TyCon::Adt(t), a)) if t == tid && a.len() == nparams => a,
                    _ => (0..nparams).map(|_| self.s.fresh_ty()).collect(),
                };
                let result = Ty::Con(TyCon::Adt(tid), args.clone());
                let ftys = self.fields_of(c, &args);
                let names = r.ctor(c).field_names.clone().unwrap_or_default();
                if let Some(b) = base {
                    self.expr(b, Some(&result));
                }
                for f in fields {
                    match names.iter().position(|n| *n == f.name) {
                        Some(i) => self.expr(&f.value, ftys.get(i)),
                        None => self.expr(&f.value, None),
                    };
                }
                result
            }
            ExprKind::Dict(entries) => {
                let dict = self.std_type("Dict");
                let sorted = self.std_type("SortedDict");
                let Some(dict) = dict else { return Ty::Error };
                let (tid, k, v) = match expected.map(|t| self.s.shallow(t)) {
                    Some(Ty::Con(TyCon::Adt(t), a)) if (t == dict || Some(t) == sorted) && a.len() == 2 => (t, a[0].clone(), a[1].clone()),
                    _ => (dict, self.s.fresh_ty(), self.s.fresh_ty()),
                };
                for (kx, vx) in entries {
                    self.expr(kx, Some(&k));
                    self.expr(vx, Some(&v));
                }
                if let Some(o) = r.trait_named("Ord") {
                    self.wanted.push(Wanted { tr: o, ty: k.clone(), span: e.span, source: self.source, origin: Origin::Use("a dict literal".into()) });
                }
                Ty::Con(TyCon::Adt(tid), vec![k, v])
            }
            _ => Ty::Error,
        }
    }

    /// A `std` data type by name.
    fn std_type(&self, name: &str) -> Option<TypeId> {
        let r = self.r;
        r.types.iter().find(|t| t.name == name && r.modules[t.module].is_std()).map(|t| t.id)
    }

    /// The label of `std`'s `Throw[e]`.
    fn throw_label(&self) -> Option<String> {
        let r = self.r;
        r.effects.iter().find(|e| e.name == "Throw" && r.modules[e.module].is_std()).map(|e| e.label.clone())
    }

    /// `.name` on a value of type `bt`: a nominal struct's field (private
    /// outside the module of an `opaque` type) or a record field. `None`
    /// after reporting an error.
    fn field_access(&mut self, bt: &Ty, name: &str, nspan: Span) -> Option<Ty> {
        let r = self.r;
        // `t.0`, `t.1`, ...: a tuple element.
        if let Ok(i) = name.parse::<usize>() {
            let bz = self.s.zonk(bt);
            return match &bz {
                Ty::Tuple(ts) if i < ts.len() => Some(ts[i].clone()),
                Ty::Tuple(ts) => {
                    let msg = format!("This tuple has {} element{}, so `.{}` is out of range (tuple positions start at `.0`).", ts.len(), if ts.len() == 1 { "" } else { "s" }, i);
                    self.error("E_TUPLE_INDEX", nspan, msg);
                    None
                }
                Ty::Error => None,
                Ty::Var(_) => {
                    let msg = format!("`.{}` reads a tuple element, but the type here is not known yet.", i);
                    self.error("E_TUPLE_INDEX", nspan, msg).hint = Some("Annotate the tuple's type (for example `fn(p: (Int, Int)) { p.0 }`).".into());
                    None
                }
                _ => {
                    let msg = format!("`.{}` reads a tuple element, but this is `{}`.", i, self.show(bt));
                    self.error("E_TUPLE_INDEX", nspan, msg);
                    None
                }
            };
        }
        if let Ty::Con(TyCon::Adt(tid), args) = self.s.shallow(bt) {
            let ti = r.ty(tid);
            let fields: Vec<String> = match ti.ctors.as_slice() {
                [c] => r.ctor(*c).field_names.clone().unwrap_or_default(),
                _ => vec![],
            };
            if let Some(i) = fields.iter().position(|f| f == name) {
                if ti.opaque && ti.module != self.module {
                    let msg = format!("`{}` is opaque outside its module, so its field `{}` is private.", ti.name, name);
                    self.error("E_PRIVATE_FIELD", nspan, msg).hint = Some(format!("Use the functions the module of `{}` exports.", ti.name));
                    return None;
                }
                return self.fields_of(ti.ctors[0], &args).get(i).cloned();
            }
            let shown = self.show(bt);
            let msg = if fields.is_empty() && ti.ctors.len() > 1 {
                format!("`{}` has several variants, so `.{}` can't read a field from it; `match` on it instead.", shown, name)
            } else {
                format!("`{}` has no field `{}`.", shown, name)
            };
            let sugg = suggest(name, fields.iter());
            let d = self.error("E_RECORD_FIELD", nspan, msg);
            if let Some(s) = sugg {
                d.hint = Some(format!("Did you mean `{}`?", s));
                d.repairs.push(RepairEdit { description: format!("use `{}`", s), start: nspan.start, end: nspan.end, replacement: s, required_digest: String::new(), applicability: "maybe-incorrect".into() });
            }
            return None;
        }
        let ft = self.s.fresh_ty();
        let rest = self.s.fresh_rrow();
        let want = Ty::Record(Box::new(Ty::RowExt(field_label(name), vec![ft.clone()], Box::new(rest))));
        if self.s.unify(&want, bt).is_err() {
            let bz = self.s.zonk(bt);
            if bz == Ty::Error {
                return None;
            }
            let shown = self.show(bt);
            let msg = match &bz {
                Ty::Record(_) => format!("This record has no field `{}`. Its type is `{}`.", name, shown),
                _ => format!("`.{}` needs a record or struct, but this is `{}`.", name, shown),
            };
            let mut d = Diagnostic::error("E_RECORD_FIELD", self.source, nspan, msg);
            if let Ty::Record(row) = &bz {
                let fields: Vec<String> = row.row_parts().0.into_iter().map(|(l, _)| label_display(&l).to_string()).collect();
                if let Some(s) = suggest(name, fields.iter()) {
                    d.hint = Some(format!("Did you mean `{}`?", s));
                    d.repairs.push(RepairEdit { description: format!("use `{}`", s), start: nspan.start, end: nspan.end, replacement: s, required_digest: String::new(), applicability: "maybe-incorrect".into() });
                }
            }
            self.diags.push(d);
            return None;
        }
        Some(ft)
    }

    /// Does a value of type `bt` have a field `name` (without reporting)?
    fn has_field(&self, bt: &Ty, name: &str) -> bool {
        let r = self.r;
        match self.s.zonk(bt) {
            Ty::Con(TyCon::Adt(tid), _) => match r.ty(tid).ctors.as_slice() {
                [c] => r.ctor(*c).field_names.as_ref().is_some_and(|f| f.iter().any(|x| x == name)),
                _ => false,
            },
            Ty::Record(row) => row.row_parts().0.iter().any(|(l, _)| *l == field_label(name)),
            _ => false,
        }
    }

    /// `e[i]` (and, with `set`, the place `e[i] = v`), routed through
    /// `Index` (`IndexSet`): arrays by `Int`, maps and dicts by key.
    fn index(&mut self, e: &'r Expr, base: &'r Expr, idx: &'r Expr, expected: Option<&Ty>, set: bool) -> Ty {
        let bt = self.expr(base, None);
        self.index_at(e.span, &bt, base.span, idx, expected, set)
    }

    fn index_at(&mut self, span: Span, bt: &Ty, base_span: Span, idx: &'r Expr, expected: Option<&Ty>, set: bool) -> Ty {
        let r = self.r;
        let z = self.s.shallow(bt);
        if let Ty::Con(TyCon::Array, a) = &z {
            // `grid[i, j]` on an array of arrays.
            if let ExprKind::Tuple(items) = &idx.kind {
                if items.len() >= 2 && matches!(self.s.shallow(&a[0]), Ty::Con(TyCon::Array, _) | Ty::Var(_)) {
                    let parts: Vec<String> = items.iter().map(|i| self.slice(i.span)).collect();
                    let base_text = self.slice(base_span);
                    let d = self.error("E_INDEX_TUPLE", idx.span, "Arrays are indexed one dimension at a time: `[i, j]` would index with a tuple.");
                    d.hint = Some(format!("Write `{}[{}]`.", base_text, parts.join("][")));
                    if !base_text.is_empty() && parts.iter().all(|p| !p.is_empty()) {
                        d.repairs.push(RepairEdit {
                            description: "index one dimension at a time".into(),
                            start: base_span.start,
                            end: span.end,
                            replacement: format!("{}[{}]", base_text, parts.join("][")),
                            required_digest: String::new(),
                            applicability: "machine-applicable".into(),
                        });
                    }
                    for i in items {
                        self.expr(i, Some(&Ty::int()));
                    }
                    return self.expected_or_fresh(expected);
                }
            }
            // `xs[-1]`: no Python-style negative indexing.
            let negative = match &idx.kind {
                ExprKind::Unary(UnOp::Neg, x) => matches!(x.kind, ExprKind::Int(_)),
                ExprKind::Int(n) => *n < 0,
                _ => false,
            };
            if negative {
                let base_text = self.slice(base_span);
                let d = self.error("E_NEGATIVE_INDEX", idx.span, "Array indices start at 0, so a negative index is always out of bounds (Ker has no Python-style negative indexing).");
                d.hint = Some(format!("Use `last({})` for the last element, or `{}[len({}) - 1]`.", base_text, base_text, base_text));
            }
        }
        if let Ty::Var(_) = z {
            // An unknown container: arrays are the default.
            let elem = self.expected_or_fresh(expected);
            let _ = self.s.unify(&Ty::array(elem.clone()), bt);
            self.expr(idx, Some(&Ty::int()));
            return elem;
        }
        let (Some(tr), false) = (r.trait_named(if set { "IndexSet" } else { "Index" }), z == Ty::Error) else {
            self.expr(idx, None);
            return self.expected_or_fresh(expected);
        };
        if !self.has_instance(tr, &z) {
            let msg = format!("Only arrays, maps and dicts (types with an `impl Index`) can be indexed with `[...]`, but this is `{}`.", self.show(bt));
            self.error("E_TYPE_MISMATCH", base_span, msg);
            self.expr(idx, None);
            return self.expected_or_fresh(expected);
        }
        self.wanted.push(Wanted { tr, ty: bt.clone(), span, source: self.source, origin: Origin::Use("indexing with `[...]`".into()) });
        let index_tr = r.trait_named("Index").unwrap_or(tr);
        let key = self.s.fresh_ty();
        let val = self.expected_or_fresh(expected);
        for (n, out) in [("Key", &key), ("Val", &val)] {
            if !self.solve_assoc(index_tr, bt, n, out, span) {
                self.assoc_deferred.push((Pred::AssocEq(index_tr, bt.clone(), n.into(), out.clone()), span, self.source));
            }
        }
        self.expr(idx, Some(&key));
        val
    }

    /// Postfix `e?`: unwrap a `Result[a, err]`, throwing `err` (`Throw[err]`)
    /// on `Err`.
    fn try_expr(&mut self, e: &'r Expr, x: &'r Expr) -> Ty {
        let t = self.expr(x, None);
        let (Some(result), Some(label)) = (self.std_type("Result"), self.throw_label()) else { return Ty::Error };
        let (ok, err) = match self.s.shallow(&t) {
            Ty::Con(TyCon::Adt(tid), a) if tid == result => (a[0].clone(), a[1].clone()),
            Ty::Error => return Ty::Error,
            Ty::Var(_) => {
                let (ok, err) = (self.s.fresh_ty(), self.s.fresh_ty());
                let _ = self.s.unify(&t, &Ty::Con(TyCon::Adt(result), vec![ok.clone(), err.clone()]));
                (ok, err)
            }
            other => {
                let is_option = Some(&other).and_then(|o| std_adt_name(self.r, o)) == Some("Option");
                let msg = if is_option {
                    "`?` needs a `Result`: an `Option` carries no error to throw.".to_string()
                } else {
                    format!("`?` needs a `Result[a, e]`, but this is `{}`.", self.show(&other))
                };
                let d = self.error("E_TYPE_MISMATCH", x.span, msg);
                if is_option {
                    d.hint = Some("`match` on it, or turn it into a `Result` (`Some(v) => Ok(v), None => Err(...)`) first.".into());
                }
                return Ty::Error;
            }
        };
        let row = Ty::RowExt(label, vec![err], Box::new(Ty::RowEmpty));
        self.use_effects_at(&row, e.span, "?", Some(e.id), true);
        ok
    }

    /// An integer (`float: false`) or float literal. Its type is `Int` /
    /// `Float` when the expected type already says so (or rules numbers out,
    /// so the mismatch is reported here as before); otherwise it is open and
    /// recorded as a [`LitGoal`].
    fn literal(&mut self, e: &'r Expr, float: bool, expected: Option<&Ty>) -> Ty {
        let base = if float { Ty::float() } else { Ty::int() };
        let Some(exp) = expected else { return base };
        match self.s.shallow(exp) {
            Ty::Con(TyCon::Int, _) if !float => base,
            Ty::Con(TyCon::Float, _) if float => base,
            Ty::Error => base,
            // Another numeric scalar: a builtin conversion (`1` at `Float`).
            t @ Ty::Con(c, _) if c.is_numeric() && (!float || c.is_float()) => {
                self.lit_goals.push(LitGoal { id: e.id, ty: t.clone(), float, span: e.span, source: self.source });
                t
            }
            // A data type with a `FromInt`/`FromFloat` impl.
            t @ Ty::Con(TyCon::Adt(_), _) => {
                let tr = self.r.trait_named(if float { "FromFloat" } else { "FromInt" });
                if tr.is_some_and(|tr| self.has_instance(tr, &t)) {
                    self.lit_goals.push(LitGoal { id: e.id, ty: t.clone(), float, span: e.span, source: self.source });
                    t
                } else {
                    base
                }
            }
            // A type parameter: converted through its `FromInt`/`FromFloat`
            // bound (without one, `finish_literals` reports the mismatch
            // and suggests the bound).
            t @ Ty::Rigid(_) => {
                self.lit_goals.push(LitGoal { id: e.id, ty: t.clone(), float, span: e.span, source: self.source });
                t
            }
            Ty::Var(_) if self.op_literal == Some(e.id) => {
                let t = self.s.fresh_ty();
                self.lit_goals.push(LitGoal { id: e.id, ty: t.clone(), float, span: e.span, source: self.source });
                t
            }
            // Strings, arrays, functions...: not numbers at all (and a
            // literal outside an operator, at a type nothing knows yet, is
            // `Int`/`Float`).
            _ => base,
        }
    }

    /// Whether the current definition's bounds give `FromInt[t]` (or
    /// `FromFloat[t]`) for the type parameter `t`.
    fn literal_given(&self, float: bool, t: &Ty) -> bool {
        let Some(tr) = self.r.trait_named(if float { "FromFloat" } else { "FromInt" }) else { return false };
        self.givens.iter().any(|(gt, gty)| *gt == tr && self.s.zonk(gty) == *t)
    }

    /// Settle this definition's numeric literals: default each still-open
    /// literal type (`Float` if any float literal shares it, else `Int`),
    /// then require `FromInt[t]` / `FromFloat[t]` wherever a literal ended
    /// up at a type other than its own, recording the conversion (an
    /// `OpGoal` instance the lowering resolves like any method use).
    fn finish_literals(&mut self) {
        let goals = std::mem::take(&mut self.lit_goals);
        if goals.is_empty() {
            return;
        }
        let mut float_vars: HashSet<u32> = HashSet::new();
        for g in &goals {
            if let (Ty::Var(v), true) = (self.s.shallow(&g.ty), g.float) {
                float_vars.insert(v);
            }
        }
        for g in &goals {
            if let Ty::Var(v) = self.s.shallow(&g.ty) {
                let d = if float_vars.contains(&v) { Ty::float() } else { Ty::int() };
                let _ = self.s.unify(&Ty::Var(v), &d);
            }
        }
        let (Some(from_int), Some(from_float)) = (self.r.trait_named("FromInt"), self.r.trait_named("FromFloat")) else { return };
        let saved_source = self.source;
        let mut residual = Vec::new();
        let mut proved = HashSet::new();
        for g in goals {
            let t = self.s.zonk(&g.ty);
            let base_matches = matches!((&t, g.float), (Ty::Con(TyCon::Int, _), false) | (Ty::Con(TyCon::Float, _), true));
            if base_matches || t == Ty::Error {
                continue;
            }
            self.source = g.source;
            let numeric_ok = match &t {
                Ty::Con(c, _) if c.is_numeric() => !g.float || c.is_float(),
                Ty::Con(TyCon::Adt(_), _) => true,
                Ty::Rigid(_) => self.literal_given(g.float, &t),
                _ => false,
            };
            if !numeric_ok {
                let what = if g.float { "a float literal" } else { "an integer literal" };
                let shown = self.show(&t);
                let msg = format!("This is {}, but it is used as a `{}`.", what, shown);
                let rigid = matches!(t, Ty::Rigid(_));
                let d = self.error("E_TYPE_MISMATCH", g.span, msg);
                d.expected = Some(shown.clone());
                d.actual = Some(if g.float { "Float".into() } else { "Int".into() });
                if rigid {
                    d.hint = Some(format!("A literal works at a type parameter with the bound `where {}[{}]`.", if g.float { "FromFloat" } else { "FromInt" }, shown));
                }
                continue;
            }
            let (tr, lit_ty) = if g.float { (from_float, Ty::float()) } else { (from_int, Ty::int()) };
            self.out.insts.insert(g.id, Inst { target: Target::Value(ValueRef::Method(tr, 0)), ty: Ty::Fn(vec![lit_ty], Box::new(t.clone()), Box::new(Ty::RowEmpty)) });
            let what = if g.float { "this float literal" } else { "this integer literal" };
            self.solve_one(Wanted { tr, ty: t, span: g.span, source: g.source, origin: Origin::Use(what.into()) }, &mut residual, &mut proved);
        }
        self.wanted.extend(residual);
        self.source = saved_source;
    }

    fn trait_op(&mut self, e: &'r Expr, trait_name: &str, method: u32, t: &Ty, origin: Origin) {
        let Some(tr) = self.r.trait_named(trait_name) else { return };
        let fty = match trait_name {
            "Neg" => Ty::Fn(vec![t.clone()], Box::new(t.clone()), Box::new(Ty::RowEmpty)),
            _ => Ty::Fn(vec![t.clone(), t.clone()], Box::new(t.clone()), Box::new(Ty::RowEmpty)),
        };
        self.out.insts.insert(e.id, Inst { target: Target::Value(ValueRef::Method(tr, method)), ty: fty });
        self.wanted.push(Wanted { tr, ty: t.clone(), span: e.span, source: self.source, origin });
    }

    fn binary(&mut self, e: &'r Expr, op: BinOp, l: &'r Expr, rhs: &'r Expr, expected: Option<&Ty>) -> Ty {
        let origin = Origin::BinOp { op, expr: e.span, lhs: l.span, rhs: rhs.span };
        match op {
            BinOp::Pipe => unreachable!(),
            BinOp::And | BinOp::Or => {
                self.expr(l, Some(&Ty::bool()));
                self.expr(rhs, Some(&Ty::bool()));
                Ty::bool()
            }
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let lt = self.expr(l, None);
                self.expr(rhs, Some(&lt));
                let tr = if matches!(op, BinOp::Eq | BinOp::Ne) { "Eq" } else { "Ord" };
                if let Some(t) = self.r.trait_named(tr) {
                    self.wanted.push(Wanted { tr: t, ty: lt.clone(), span: e.span, source: self.source, origin });
                }
                self.out.insts.insert(e.id, Inst { target: Target::Compare(op), ty: Ty::Fn(vec![lt.clone(), lt], Box::new(Ty::bool()), Box::new(Ty::RowEmpty)) });
                Ty::bool()
            }
            // `%`: floored modulo on Int (Python's `%`, `floor_mod`).
            BinOp::Mod => {
                self.expr(l, Some(&Ty::int()));
                self.expr(rhs, Some(&Ty::int()));
                Ty::int()
            }
            BinOp::Concat | BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                let t = self.expected_or_fresh(expected);
                let arith = op != BinOp::Concat;
                let goals_before = self.lit_goals.len();
                for x in [l, rhs] {
                    if arith && is_num_literal(x) {
                        self.op_literal = Some(x.id);
                    }
                    self.expr(x, Some(&t));
                    self.op_literal = None;
                }
                // `1 + "a"`: the literal left operand stayed open and the
                // right one made it a non-number. Blame the right operand,
                // as when the literal was `Int` outright.
                if arith && is_num_literal(l) && !is_num_literal(rhs) && self.lit_goals.len() == goals_before + 1 {
                    let (float, gty) = (self.lit_goals[goals_before].float, self.lit_goals[goals_before].ty.clone());
                    let base = if float { Ty::float() } else { Ty::int() };
                    let not_a_number = match self.s.shallow(&gty) {
                        Ty::Var(_) | Ty::Rigid(_) | Ty::Error => false,
                        Ty::Con(c, _) if c.is_numeric() => false,
                        t @ Ty::Con(TyCon::Adt(_), _) => {
                            let tr = self.r.trait_named(if float { "FromFloat" } else { "FromInt" });
                            !tr.is_some_and(|tr| self.has_instance(tr, &t))
                        }
                        _ => true,
                    };
                    if not_a_number {
                        let actual = self.s.zonk(&gty);
                        self.lit_goals.pop();
                        self.unify_at(&base, &actual, rhs.span);
                    }
                }
                let (tr, m) = match op {
                    BinOp::Concat => ("Concat", 0),
                    BinOp::Add => ("Add", 0),
                    BinOp::Sub => ("Sub", 0),
                    BinOp::Mul => ("Mul", 0),
                    _ => ("Div", 0),
                };
                self.trait_op(e, tr, m, &t, origin);
                t
            }
        }
    }

    fn call(&mut self, e: &'r Expr, callee: &'r Expr, args: &[&'r Expr], expected: Option<&Ty>) -> Ty {
        let r = self.r;
        let callee_v = match r.res.get(&callee.id) {
            Some(Res::Value(v)) => Some(*v),
            _ => None,
        };
        // `fs::open_read_dir(path, fn(dir) { ... })`: a scoped capability.
        if let (Some(ValueRef::Builtin(b)), 2) = (callee_v, args.len()) {
            let bn = r.builtins[b.index()].name;
            if bn == "open_read_dir" || bn == "open_write_dir" {
                return self.open_dir(e, callee, b, args, expected);
            }
        }
        // Receiver dot-call `x.f(args)` (not `(x.f)(args)`).
        if let ExprKind::Field(base, fname, nspan) = &callee.kind {
            if callee.span.end == nspan.end {
                return self.dot_call(e, callee, base, fname, *nspan, args, expected);
            }
        }
        // Head-type `std` functions: `map(xs, f)` on a `List` runs `list::map`.
        if let (ExprKind::Var(p), Some(first), Some(v)) = (&callee.kind, args.first(), callee_v) {
            let is_std = match v {
                ValueRef::Def(d) => r.def(d).is_std,
                ValueRef::Builtin(b) => r.builtins[b.index()].module.is_none(),
                _ => false,
            };
            if p.qual.is_empty() && is_std && HEAD_REDIRECTS.contains(&p.name.as_str()) {
                let t0 = self.expr(first, None);
                let shallow0 = self.s.shallow(&t0);
                let sub = match (&shallow0, std_adt_name(r, &shallow0)) {
                    (Ty::Con(TyCon::String, _), _) if p.name == "len" => Some("str"),
                    (_, Some("Dict")) if p.name == "len" => Some("dict"),
                    (_, Some("SortedDict")) if p.name == "len" => Some("sorted_dict"),
                    (_, Some("Set")) if p.name == "len" => Some("set"),
                    (_, Some("SortedSet")) if p.name == "len" => Some("sorted_set"),
                    (_, Some("List")) => Some("list"),
                    (_, Some("Option")) => Some("option"),
                    (_, Some("Result")) => Some("result"),
                    (_, Some("Range")) => Some("range"),
                    _ => None,
                };
                let target = sub.and_then(|s| r.std_sub(s)?.values.get(&p.name).copied()).unwrap_or(v);
                let pmark = self.pending_preds.len();
                let ft = self.value_ref_type(callee, target, &p.name);
                self.out.expr_types.insert(callee.id, ft.clone());
                let preds: Vec<(Pred, Span, SourceId)> = self.pending_preds.drain(pmark.min(self.pending_preds.len())..).collect();
                return self.apply(e, callee, ft, preds, p.to_text(), Some((t0, first.span)), &args[1..], expected);
            }
        }
        let pmark = self.pending_preds.len();
        let ft = self.expr(callee, None);
        let callee_preds: Vec<(Pred, Span, SourceId)> = self.pending_preds.drain(pmark.min(self.pending_preds.len())..).collect();
        let name = match &callee.kind {
            ExprKind::Var(p) | ExprKind::Ctor(p) => p.to_text(),
            _ => "this function".to_string(),
        };
        self.apply(e, callee, ft, callee_preds, name, None, args, expected)
    }

    /// `x.f(args)`: a field `f` must be called as `(x.f)(args)`; otherwise
    /// `Type::f(x, args)` in the receiver type's defining module (for `std`
    /// types, its sub-module or the prelude), else a trait method `f`.
    #[allow(clippy::too_many_arguments)]
    fn dot_call(&mut self, e: &'r Expr, callee: &'r Expr, base: &'r Expr, fname: &str, nspan: Span, args: &[&'r Expr], expected: Option<&Ty>) -> Ty {
        let r = self.r;
        let bt = self.expr(base, None);
        let z = self.s.shallow(&bt);
        if let Ty::Con(TyCon::Cap(eff), cargs) = &z {
            let ft = self.cap_op(*eff, cargs, fname, nspan, callee);
            self.out.expr_types.insert(callee.id, ft.clone());
            return self.apply(e, callee, ft, vec![], format!("{}.{}", self.slice(base.span), fname), None, args, expected);
        }
        let type_args_err = |this: &mut Self| {
            for a in args {
                this.expr(a, None);
            }
            Ty::Error
        };
        if z == Ty::Error {
            return type_args_err(self);
        }
        if self.has_field(&z, fname) {
            let base_text = self.slice(base.span);
            let msg = format!("`{}` is a field of `{}`, not a method, so `{}.{}(...)` doesn't call it.", fname, self.show(&bt), base_text, fname);
            let d = self.error("E_FIELD_CALL", nspan, msg);
            d.hint = Some(format!("To call the function stored in the field, write `({}.{})(...)`.", base_text, fname));
            d.repairs.push(RepairEdit {
                description: "parenthesize the field".into(),
                start: callee.span.start,
                end: callee.span.end,
                replacement: format!("({}.{})", base_text, fname),
                required_digest: String::new(),
                applicability: "machine-applicable".into(),
            });
            return type_args_err(self);
        }
        // `Type::f` in the receiver type's defining module.
        let mut cands: Vec<&ModScope> = Vec::new();
        match &z {
            Ty::Con(TyCon::Adt(tid), _) => {
                let ti = r.ty(*tid);
                if r.modules[ti.module].is_std() {
                    let sub = match ti.name.as_str() {
                        "List" => Some("list"),
                        "Option" => Some("option"),
                        "Result" => Some("result"),
                        "Dict" => Some("dict"),
                        "Set" => Some("set"),
                        "SortedDict" => Some("sorted_dict"),
                        "SortedSet" => Some("sorted_set"),
                        "Error" => Some("error"),
                        "IoError" => Some("io_error"),
                        _ => None,
                    };
                    if let Some(sc) = sub.and_then(|s| r.std_sub(s)) {
                        cands.push(sc);
                    }
                }
                cands.push(&r.scopes[ti.module]);
            }
            Ty::Con(TyCon::Array, _) => {
                if let Some(sc) = r.std_sub("array") {
                    cands.push(sc);
                }
                cands.push(&r.scopes[r.std_module]);
            }
            Ty::Con(TyCon::String, _) => {
                if let Some(sc) = r.std_sub("str") {
                    cands.push(sc);
                }
                cands.push(&r.scopes[r.std_module]);
            }
            Ty::Con(..) | Ty::Tuple(_) => cands.push(&r.scopes[r.std_module]),
            _ => {}
        }
        let found = cands.iter().find_map(|sc| match sc.values.get(fname) {
            Some(v @ (ValueRef::Def(_) | ValueRef::Builtin(_))) => Some(*v),
            _ => None,
        });
        let found = found.filter(|v| match v {
            ValueRef::Def(d) => matches!(r.def(*d).kind, DefKind::Fn),
            _ => true,
        });
        let (v, dc) = match found {
            Some(v) => (v, DotCall::Fn(v)),
            None => match r.lookup_value(self.module, &Path::simple(fname.to_string(), nspan)) {
                Some(v @ ValueRef::Method(t, i)) => (v, DotCall::Method(t, i)),
                _ => {
                    let msg = format!("`{}` has no field or method named `{}`.", self.show(&bt), fname);
                    self.error("E_NO_METHOD", nspan, msg).hint = Some(format!(
                        "A dot-call `x.{}(...)` calls `{}(x, ...)` from the module that defines the type of `x`, or a trait method `{}`.",
                        fname, fname, fname
                    ));
                    return type_args_err(self);
                }
            },
        };
        self.out.dot_calls.insert(e.id, dc);
        let pmark = self.pending_preds.len();
        let ft = self.value_ref_type(callee, v, fname);
        self.out.expr_types.insert(callee.id, ft.clone());
        let preds: Vec<(Pred, Span, SourceId)> = self.pending_preds.drain(pmark.min(self.pending_preds.len())..).collect();
        self.apply(e, callee, ft, preds, fname.to_string(), Some((bt, base.span)), args, expected)
    }

    /// `fs::open_read_dir(path, fn(dir) { ... })` (and `open_write_dir`):
    /// the callback receives a capability `ReadDir@s` for a fresh skolem `s`,
    /// whose effect is handled by the call and may not escape it.
    fn open_dir(&mut self, e: &'r Expr, callee: &'r Expr, b: BuiltinId, args: &[&'r Expr], expected: Option<&Ty>) -> Ty {
        let r = self.r;
        let bn = r.builtins[b.index()].name;
        let eff_name = if bn == "open_read_dir" { "ReadDir" } else { "WriteDir" };
        let Some(eff) = r.effects.iter().find(|x| x.name == eff_name && r.modules[x.module].is_std()).map(|x| x.id) else { return Ty::Error };
        self.expr(args[0], Some(&Ty::string()));
        let sk = self.s.fresh_rigid("dir", Kind::Type);
        let cap = Ty::Con(TyCon::Cap(eff), vec![sk.clone()]);
        let ret = self.expected_or_fresh(expected);
        let row = self.s.fresh_erow();
        let label = instanced_label(&r.effect(eff).label);
        let cb = Ty::Fn(vec![cap], Box::new(ret.clone()), Box::new(Ty::RowExt(label, vec![sk.clone()], Box::new(row.clone()))));
        self.expr(args[1], Some(&cb));
        let mut escapes = false;
        self.s.zonk(&ret).walk(&mut |x| escapes |= *x == sk);
        if escapes {
            let msg = format!("The `{}` capability can't escape the `{}` call that opened it.", eff_name, bn);
            self.error("E_SKOLEM_ESCAPE", e.span, msg).hint = Some("Return plain data from the callback.".into());
        }
        // Opening a read directory reads the file system; opening a write
        // directory writes it (reading never requires `WriteFS`).
        // A directory that cannot be opened throws its `IoError`.
        let fs_row = self.open_dir_row(bn, row);
        let fty = Ty::Fn(vec![Ty::string(), cb], Box::new(ret.clone()), Box::new(fs_row.clone()));
        self.out.insts.insert(callee.id, Inst { target: Target::Value(ValueRef::Builtin(b)), ty: fty.clone() });
        self.out.expr_types.insert(callee.id, fty);
        self.use_effects_at(&fs_row, e.span, bn, Some(e.id), true);
        ret
    }

    /// The row of opening a directory capability: `ReadFS` (`WriteFS` for a
    /// writable one), and `Throw[IoError]` for a directory that can't be
    /// opened, over `row`.
    fn open_dir_row(&mut self, bn: &str, row: Ty) -> Ty {
        let fs_label = if bn == "open_write_dir" { "WriteFS" } else { "ReadFS" };
        let mut fs_row = Ty::RowExt(fs_label.into(), vec![], Box::new(row));
        if let (Some(label), Some(io)) = (self.throw_label(), self.std_type("IoError")) {
            fs_row = Ty::RowExt(label, vec![Ty::Con(TyCon::Adt(io), vec![])], Box::new(fs_row));
        }
        fs_row
    }

    /// `with dir <- fs::open_read_dir(path); rest`: `open_dir` with the rest
    /// of the block as the callback (its pattern binds the capability).
    #[allow(clippy::too_many_arguments)]
    fn with_open_dir(&mut self, expr: &'r Expr, callee: &'r Expr, bi: BuiltinId, path: &'r Expr, pat: Option<&'r Pat>, b: &'r Block, rest: usize, expected: Option<&Ty>) -> Ty {
        let r = self.r;
        let bn = r.builtins[bi.index()].name;
        let eff_name = if bn == "open_read_dir" { "ReadDir" } else { "WriteDir" };
        let Some(eff) = r.effects.iter().find(|x| x.name == eff_name && r.modules[x.module].is_std()).map(|x| x.id) else { return Ty::Error };
        self.expr(path, Some(&Ty::string()));
        let sk = self.s.fresh_rigid("dir", Kind::Type);
        let cap = Ty::Con(TyCon::Cap(eff), vec![sk.clone()]);
        let ret = self.expected_or_fresh(expected);
        let row = self.s.fresh_erow();
        let label = instanced_label(&r.effect(eff).label);
        let lam_row = Ty::RowExt(label, vec![sk.clone()], Box::new(row.clone()));
        let saved = std::mem::replace(&mut self.ambient, lam_row.clone());
        self.ctx.push(EffCtx::Lambda);
        let mark = self.scope.len();
        if let Some(p) = pat {
            self.pat(p, &cap);
            if !p.is_irrefutable_syntax() {
                self.irrefutable.push(PendingIrrefutable { pat: p, ty: cap.clone(), ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "`with` binding" });
            }
        }
        self.block_from(b, rest, Some(&ret));
        self.scope.truncate(mark);
        self.ctx.pop();
        self.ambient = saved;
        let mut escapes = false;
        self.s.zonk(&ret).walk(&mut |x| escapes |= *x == sk);
        if escapes {
            let msg = format!("The `{}` capability can't escape the `{}` call that opened it.", eff_name, bn);
            self.error("E_SKOLEM_ESCAPE", expr.span, msg).hint = Some("Return plain data from the rest of the block.".into());
        }
        let cb = Ty::Fn(vec![cap], Box::new(ret.clone()), Box::new(lam_row));
        let fs_row = self.open_dir_row(bn, row);
        let fty = Ty::Fn(vec![Ty::string(), cb.clone()], Box::new(ret.clone()), Box::new(fs_row.clone()));
        self.out.insts.insert(callee.id, Inst { target: Target::Value(ValueRef::Builtin(bi)), ty: fty.clone() });
        self.out.expr_types.insert(callee.id, fty);
        self.use_effects_at(&fs_row, expr.span, bn, Some(expr.id), true);
        self.out.with_info.insert(expr.id, (cb, ret.clone()));
        self.out.expr_types.insert(expr.id, ret.clone());
        ret
    }

    /// Apply a function of type `ft` (to `receiver` first, when given).
    #[allow(clippy::too_many_arguments)]
    fn apply(&mut self, e: &'r Expr, callee: &'r Expr, ft: Ty, callee_preds: Vec<(Pred, Span, SourceId)>, name: String, receiver: Option<(Ty, Span)>, args: &[&'r Expr], expected: Option<&Ty>) -> Ty {
        let nrecv = receiver.is_some() as usize;
        // Calling a first-class continuation runs `resume`.
        let (fz, is_cont) = match self.s.shallow(&ft) {
            Ty::Con(TyCon::Cont, a) if a.len() == 1 => (self.s.shallow(&a[0]), true),
            other => (other, false),
        };
        let (params, ret, row) = match fz {
            Ty::Fn(p, r, row) => (p, *r, *row),
            Ty::Error => {
                for a in args {
                    self.expr(a, None);
                }
                return Ty::Error;
            }
            Ty::Var(_) => {
                let p: Vec<Ty> = (0..args.len() + nrecv).map(|_| self.s.fresh_ty()).collect();
                let r = self.expected_or_fresh(expected);
                let row = self.s.fresh_erow();
                let _ = self.s.unify(&ft, &Ty::Fn(p.clone(), Box::new(r.clone()), Box::new(row.clone())));
                (p, r, row)
            }
            other => {
                let msg = if matches!(callee.kind, ExprKind::Ctor(_)) {
                    format!("`{}` takes no arguments.", name)
                } else {
                    format!("`{}` is a `{}`, not a function, so it can't be called.", name, self.show(&other))
                };
                self.error("E_NOT_A_FUNCTION", callee.span, msg);
                for a in args {
                    self.expr(a, None);
                }
                return Ty::Error;
            }
        };
        if params.len() != args.len() + nrecv {
            let msg = format!("`{}` takes {} argument(s), but it was given {}.", name, params.len(), args.len() + nrecv);
            let d = self.error("E_ARITY", e.span, msg);
            d.expected = Some(format!("{} argument(s)", params.len()));
            d.actual = Some(format!("{} argument(s)", args.len() + nrecv));
            for a in args {
                self.expr(a, None);
            }
        } else {
            if let Some((rt, rspan)) = &receiver {
                self.unify_at(&params[0], rt, *rspan);
            }
            for (a, p) in args.iter().zip(&params[nrecv..]) {
                self.expr(a, Some(p));
            }
        }
        if params.len() == args.len() + nrecv {
            for (p, _, _) in &callee_preds {
                if let Pred::Send(t) = p {
                    self.send_captures(t, &params[nrecv..], args);
                }
            }
        }
        for (p, sp, src) in callee_preds {
            self.check_pred(&p, sp, src);
        }
        // Only a local function's latent row (a parameter or `let`-bound
        // closure) is a genuinely unknown row; instantiated rows are open
        // at use and merely absorb the ambient row.
        self.flex_local = matches!(self.r.res.get(&callee.id), Some(Res::Local(_)));
        if is_cont {
            // A first-class continuation: excluded only from the regions of
            // the clause it came from; of unknown origin, collected by all.
            let pos = match self.r.res.get(&callee.id) {
                Some(Res::Local(LocalId(b))) => self.cont_pos.get(b).copied(),
                _ => None,
            };
            self.collect_from(&row, e.span, pos);
        }
        self.use_effects_at(&row, e.span, &name, Some(e.id), !is_cont);
        self.flex_local = false;
        if matches!(self.s.shallow(&ret), Ty::Con(TyCon::Never, _)) {
            // A call that never returns (an `abort` operation) fits any type.
            return self.expected_or_fresh(expected);
        }
        ret
    }

    /// `h.op` on a named handler `h : E@s`: the operation, performing the
    /// instanced label `E@s`.
    fn cap_op(&mut self, eff: EffectId, cargs: &[Ty], name: &str, span: Span, e: &'r Expr) -> Ty {
        let r = self.r;
        let Some(o) = r.effect(eff).ops.iter().copied().find(|o| r.op(*o).name == name) else {
            let msg = format!("The capability `{}` has no operation `{}`.", r.effect(eff).name, name);
            self.error("E_RECORD_FIELD", span, msg);
            return Ty::Error;
        };
        let sc = self.out.op_schemes[o.index()].clone();
        let np = r.effect(eff).params.len();
        let mut args: Vec<Ty> = cargs.iter().take(np).cloned().collect();
        for k in sc.kinds.iter().skip(np) {
            args.push(self.s.fresh(*k));
        }
        let ty = sc.ty.instantiate(&args);
        let ty = match ty {
            Ty::Fn(p, rt, _) => {
                let fresh = self.s.fresh_erow();
                Ty::Fn(p, rt, Box::new(Ty::RowExt(instanced_label(&r.effect(eff).label), cargs.to_vec(), Box::new(fresh))))
            }
            other => other,
        };
        self.out.insts.insert(e.id, Inst { target: Target::Value(ValueRef::Op(o)), ty: ty.clone() });
        ty
    }

    /// Is the built-in predicate `p` assumed by the current definition?
    fn pred_given(&self, p: &Pred) -> bool {
        let z = self.s.zonk(p.subject());
        self.pred_givens.iter().any(|g| std::mem::discriminant(g) == std::mem::discriminant(p) && self.s.zonk(g.subject()) == z)
    }

    /// The `multi` operation of the effect behind `label`, if any.
    fn multi_op(&self, label: &str) -> Option<(String, String)> {
        let e = self.r.effect_by_label(label_base(label).0)?;
        let ei = self.r.effect(e);
        ei.ops.iter().find(|o| self.r.op(**o).sig.op_mod() == OpMod::Multi).map(|o| (ei.name.clone(), self.r.op(*o).name.clone()))
    }

    fn thread_safe_label(&self, label: &str) -> bool {
        label == DIVERGE || self.r.effect_by_label(label_base(label).0).is_some_and(|e| self.r.effect(e).thread_safe)
    }

    /// Check a built-in predicate at a use. `OneShot[e]` closes a still
    /// flexible tail to the labels actually used (tail closure: it never
    /// absorbs an ambient `multi` effect).
    fn check_pred(&mut self, p: &Pred, span: Span, source: SourceId) {
        let saved = self.source;
        self.source = source;
        match p {
            Pred::OneShot(t) => {
                let (labels, tail) = self.s.zonk(t).row_parts();
                for (l, _) in &labels {
                    if let Some((eff, op)) = self.multi_op(l) {
                        let msg = format!("This needs `OneShot` effects (each continuation resumed at most once), but `{}` has the `multi` operation `{}`, which may resume more than once.", eff, op);
                        self.error("E_NOT_ONESHOT", span, msg).hint = Some(format!("Handle `{}` inside, or move this call out of the `multi` region.", eff));
                    }
                }
                match tail {
                    Ty::Var(_) => self.flexible_row_obligation(p, &tail, span, source),
                    Ty::Rigid(_) if !self.pred_given(&Pred::OneShot(tail.clone())) => {
                        let shown = self.show_row(&tail);
                        let msg = format!("This needs `OneShot` effects, but `{}` may contain `multi` operations.", shown);
                        self.error("E_NOT_ONESHOT", span, msg).hint = Some(format!("Add `where OneShot[{}]` to the signature.", shown));
                    }
                    _ => {}
                }
            }
            Pred::ThreadSafe(t) => {
                let (labels, tail) = self.s.zonk(t).row_parts();
                for (l, _) in &labels {
                    if !self.thread_safe_label(l) {
                        let msg = format!("This needs thread-safe effects, but the capability `{}` is not marked thread-safe.", label_name(l));
                        self.error("E_NOT_THREADSAFE", span, msg).hint = Some("Handle the effect before crossing the thread boundary.".into());
                    }
                }
                if let Ty::Var(_) = tail {
                    self.flexible_row_obligation(p, &tail, span, source);
                } else if let Ty::Rigid(_) = tail {
                    if !self.pred_given(&Pred::ThreadSafe(tail.clone())) {
                        let shown = self.show_row(&tail);
                        self.error("E_NOT_THREADSAFE", span, format!("This needs thread-safe effects, but `{}` may contain capabilities that aren't.", shown)).hint =
                            Some(format!("Add `where ThreadSafe[{}]` to the signature.", shown));
                    }
                }
            }
            Pred::Send(t) => {
                let z = self.s.zonk(t);
                if let Some(why) = self.not_send(&z) {
                    let msg = format!("This value must be `Send` (safe to move to another thread), but {}.", why);
                    self.error("E_NOT_SEND", span, msg);
                }
            }
            Pred::Data(t) => {
                let z = self.s.zonk(t);
                let mut bad = false;
                z.walk(&mut |x| bad |= matches!(x, Ty::Fn(..) | Ty::Con(TyCon::Cont | TyCon::Cap(_), _)));
                if bad {
                    let msg = format!("This needs plain data, but `{}` contains functions, continuations or capabilities.", self.show(&z));
                    self.error("E_NOT_DATA", span, msg);
                }
            }
            Pred::AssocEq(tr, subj, n, out) => {
                if !self.solve_assoc(*tr, subj, n, out, span) {
                    self.assoc_deferred.push((p.clone(), span, source));
                }
            }
            Pred::Trait(..) => {}
        }
        self.source = saved;
    }

    /// A `OneShot`/`ThreadSafe` obligation on a row whose tail is still a
    /// variable (audit H2/H3): the obligation is never dropped. The
    /// definition's own row (the ambient tail) may still grow, so it is
    /// checked again when the definition is done; any other flexible tail
    /// is closed now, so it can never absorb a `multi` or thread-affine
    /// effect later.
    fn flexible_row_obligation(&mut self, p: &Pred, tail: &Ty, span: Span, source: SourceId) {
        let Ty::Var(v) = tail else { return };
        let (_, amb_tail) = self.s.zonk(&self.ambient).row_parts();
        if amb_tail == *tail && !self.closing_rows {
            self.deferred_rows.push((p.clone(), span, source));
        } else {
            self.s.bind_var(*v, Ty::RowEmpty);
        }
    }

    /// Check the deferred row obligations, closing what is still flexible.
    fn close_deferred_rows(&mut self, from: usize) {
        let ps: Vec<_> = self.deferred_rows.drain(from.min(self.deferred_rows.len())..).collect();
        let was = std::mem::replace(&mut self.closing_rows, true);
        for (p, span, src) in ps {
            self.check_pred(&p, span, src);
        }
        self.closing_rows = was;
    }

    /// The local binders a value may hold on to (audit H3): the binders it
    /// names, everything a closure in it mentions, and — through `let`
    /// aliases and local `fn`s — what those closures capture in turn.
    /// Continuation binders used as `resume(...)` inside a closure count too.
    fn value_refs(&self, e: &'r Expr, out: &mut Vec<NodeId>) {
        let r = self.r;
        match &e.kind {
            ExprKind::Var(_) => {
                if let Some(Res::Local(LocalId(b))) = r.res.get(&e.id) {
                    self.follow_ref(*b, out);
                }
            }
            ExprKind::Lambda(_, body) => self.block_refs(body, out),
            ExprKind::Block(b) => {
                if let Some(t) = &b.tail {
                    self.value_refs(t, out);
                }
            }
            ExprKind::If(_, then, els) => {
                if let Some(t) = &then.tail {
                    self.value_refs(t, out);
                }
                if let Some(x) = els {
                    self.value_refs(x, out);
                }
            }
            ExprKind::Match(_, arms) => arms.iter().for_each(|a| self.value_refs(&a.body, out)),
            ExprKind::Tuple(xs) | ExprKind::Array(xs) => xs.iter().for_each(|x| self.value_refs(x, out)),
            ExprKind::Record(fs) | ExprKind::StructLit { fields: fs, .. } => fs.iter().for_each(|f| self.value_refs(&f.value, out)),
            ExprKind::RecordUpdate(b, fs) => {
                self.value_refs(b, out);
                fs.iter().for_each(|f| self.value_refs(&f.value, out));
            }
            ExprKind::Ascribe(x, _) | ExprKind::Field(x, _, _) => self.value_refs(x, out),
            ExprKind::Index(x, _) => self.value_refs(x, out),
            // A constructor application holds its arguments; another call's
            // result is described by its type.
            ExprKind::Call(c, args) if matches!(c.kind, ExprKind::Ctor(_)) => args.iter().for_each(|a| self.value_refs(a, out)),
            _ => {}
        }
    }

    fn follow_ref(&self, b: NodeId, out: &mut Vec<NodeId>) {
        if out.contains(&b) {
            return;
        }
        out.push(b);
        if let Some(v) = self.let_values.get(&b).copied() {
            self.value_refs(v, out);
        }
        if let Some(body) = self.local_fn_bodies.get(&b).copied() {
            self.block_refs(body, out);
        }
    }

    fn block_refs(&self, body: &'r Block, out: &mut Vec<NodeId>) {
        let r = self.r;
        let mut found = Vec::new();
        crate::totality::visit_block(body, &mut |y| {
            if let Some(b) = r.resume_of.get(&y.id) {
                found.push(*b);
            }
            if let (ExprKind::Var(_), Some(Res::Local(LocalId(b)))) = (&y.kind, r.res.get(&y.id)) {
                found.push(*b);
            }
        });
        for b in found {
            self.follow_ref(b, out);
        }
    }

    /// Why a type is not `Send` (sealed auto-trait), if it isn't.
    fn not_send(&self, t: &Ty) -> Option<String> {
        let mut why = None;
        t.walk(&mut |x| {
            if why.is_some() {
                return;
            }
            match x {
                Ty::Con(TyCon::Cont, _) => why = Some("it contains a continuation (`resume`)".to_string()),
                Ty::Con(TyCon::Cap(e), _) if !self.r.effect(*e).thread_safe => why = Some(format!("it contains the thread-affine capability `{}`", self.r.effect(*e).name)),
                Ty::Fn(_, _, row) => {
                    for (l, _) in self.s.zonk(row).row_parts().0 {
                        if !self.thread_safe_label(&l) {
                            why = Some(format!("it is a closure performing `{}`, which is not thread-safe", label_name(&l)));
                            break;
                        }
                    }
                }
                Ty::Rigid(_) if !self.pred_given(&Pred::Send(x.clone())) => why = Some(format!("`{}` is a type parameter without a `Send` bound", self.s.rigid_name(match x { Ty::Rigid(v) => *v, _ => 0 }))),
                _ => {}
            }
        });
        why
    }

    /// `Send` capture analysis: an argument passed where `Send[t]` is
    /// required must not capture a continuation.
    fn send_captures(&mut self, t: &Ty, params: &[Ty], args: &[&'r Expr]) {
        let zt = self.s.zonk(t);
        for (a, p) in args.iter().zip(params) {
            let zp = self.s.zonk(p);
            let mut hit = zp == zt;
            zp.walk(&mut |x| hit |= *x == zt);
            if !hit {
                continue;
            }
            // Everything the argument may hold on to, through `let`-bound
            // closures and local `fn`s too (audit H3). Only binders from
            // outside the argument matter: a handler inside a spawned
            // closure owns its own `resume`.
            let mut refs = Vec::new();
            self.value_refs(a, &mut refs);
            for b in refs {
                let name = self.scope.iter().rev().find(|(id, _)| *id == b).map(|(_, n)| n.clone());
                let is_cont = self.active_conts.contains(&b);
                if !is_cont && name.is_none() {
                    continue;
                }
                let bt = self.out.binder_types.get(&b).map(|t| self.s.zonk(t)).unwrap_or(Ty::Error);
                let mut cont = is_cont;
                bt.walk(&mut |z| cont |= matches!(z, Ty::Con(TyCon::Cont, _)));
                if cont {
                    self.error("E_NOT_SEND", a.span, "This closure must be `Send` (safe to move to another thread), but it captures a continuation (`resume`), which can't leave its handler.").hint =
                        Some("Resume inside the handler clause instead of capturing the continuation.".into());
                    break;
                }
                if let Some(why) = self.not_send(&bt) {
                    let msg = format!("This value must be `Send` (safe to move to another thread), but it captures `{}`, and {}.", name.unwrap_or_default(), why);
                    self.error("E_NOT_SEND", a.span, msg);
                    break;
                }
            }
        }
    }

    /// Check the predicates still pending at the end of a definition.
    fn check_pending_preds(&mut self) {
        let ps = std::mem::take(&mut self.pending_preds);
        for (p, span, src) in ps {
            self.check_pred(&p, span, src);
        }
        self.close_deferred_rows(0);
    }

    fn lambda(&mut self, params: &'r [Param], body: &'r Block, expected: Option<&Ty>) -> Ty {
        let exp = match expected.map(|t| self.s.shallow(t)) {
            Some(Ty::Fn(p, r, row)) if p.len() == params.len() => Some((p, *r, *row)),
            _ => None,
        };
        let mut ptys = Vec::new();
        for (i, p) in params.iter().enumerate() {
            let t = match (&p.ty, &exp) {
                (Some(te), Some((ep, _, _))) => {
                    let ann = self.texpr_local(te);
                    self.unify_at(&ep[i], &ann, p.span);
                    ann
                }
                (Some(te), None) => self.texpr_local(te),
                (None, Some((ep, _, _))) => ep[i].clone(),
                (None, None) => self.s.fresh_ty(),
            };
            ptys.push(t);
        }
        let (ret, row) = match &exp {
            Some((_, r, row)) => (r.clone(), row.clone()),
            None => (self.s.fresh_ty(), self.s.fresh_erow()),
        };
        let saved = std::mem::replace(&mut self.ambient, row.clone());
        // A delayed body is its own `OneShot` world (audit H2): creating a
        // thunk performs nothing; calling it collects its latent row.
        let outer_collectors = std::mem::take(&mut self.collectors);
        self.ctx.push(EffCtx::Lambda);
        let mark = self.scope.len();
        for (p, t) in params.iter().zip(&ptys) {
            self.bind(p.id, &p.name, t.clone());
            if let Some(pat) = &p.pat {
                self.param_pat(pat, t);
            }
        }
        self.ret_stack.push(ret.clone());
        self.block(body, Some(&ret));
        self.ret_stack.pop();
        self.scope.truncate(mark);
        self.ctx.pop();
        self.collectors = outer_collectors;
        self.ambient = saved;
        Ty::Fn(ptys, Box::new(ret), Box::new(row))
    }

    fn block(&mut self, b: &'r Block, expected: Option<&Ty>) -> Ty {
        self.block_from(b, 0, expected)
    }

    fn block_from(&mut self, b: &'r Block, start: usize, expected: Option<&Ty>) -> Ty {
        let mark = self.scope.len();
        for i in start..b.stmts.len() {
            match &b.stmts[i] {
                Stmt::Let { pat, ty, value, .. } => {
                    let t = match ty {
                        Some(te) => {
                            let ann = self.texpr_local(te);
                            self.expr(value, Some(&ann));
                            ann
                        }
                        None => self.expr(value, None),
                    };
                    self.pat(pat, &t);
                    if let PatKind::Var(_) = &pat.kind {
                        self.let_values.insert(pat.id, value);
                    }
                    if let (PatKind::Var(_), ExprKind::Var(_)) = (&pat.kind, &value.kind) {
                        if let Some(Res::Local(LocalId(b))) = self.r.res.get(&value.id) {
                            if let Some(p) = self.cont_pos.get(b).copied() {
                                self.cont_pos.insert(pat.id, p);
                            }
                        }
                    }
                    if !pat.is_irrefutable_syntax() {
                        self.irrefutable.push(PendingIrrefutable { pat, ty: t, ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "let" });
                    }
                }
                Stmt::With { pat, expr, .. } => {
                    let t = self.with_stmt(expr, pat.as_ref(), b, i + 1, expected);
                    self.scope.truncate(mark);
                    return t;
                }
                Stmt::Var { id, name, ty, value, .. } => {
                    let t = match ty {
                        Some(te) => {
                            let ann = self.texpr_local(te);
                            self.expr(value, Some(&ann));
                            ann
                        }
                        None => self.expr(value, None),
                    };
                    self.bind(*id, name, t);
                }
                Stmt::Assign { target, op, value, span } => self.assign(target, *op, value, *span),
                Stmt::Fn(f) => self.local_fn(f),
                Stmt::Expr(x) => {
                    let t = self.expr(x, None);
                    self.unused.push((t, x.span, self.source));
                }
            }
        }
        let t = match &b.tail {
            Some(t) => self.expr(t, expected),
            None => {
                if let Some(exp) = expected {
                    let span = b.stmts.last().map(|s| s.span()).unwrap_or(b.span);
                    let saved = self.s.clone();
                    if self.s.unify(exp, &Ty::unit()).is_err() {
                        self.s = saved;
                        let msg = format!("This block ends with `;`, so it produces `()`, but `{}` is expected.", self.show(exp));
                        let d = self.error("E_TYPE_MISMATCH", span, msg);
                        d.hint = Some("Remove the final `;` to return the last expression.".into());
                    }
                }
                Ty::unit()
            }
        };
        self.scope.truncate(mark);
        t
    }

    /// `x = v`, `x op= v` and place assignments `xs[i].f = v`: the place's
    /// type is read through its segments (fields, then `IndexSet` indexing).
    fn assign(&mut self, target: &'r Place, op: Option<AssignOp>, value: &'r Expr, span: Span) {
        let r = self.r;
        let mut cur = match r.res.get(&target.id) {
            Some(Res::Local(LocalId(b))) => self.out.binder_types.get(b).cloned().unwrap_or(Ty::Error),
            _ => Ty::Error,
        };
        let mut place_span = target.name_span;
        for seg in &target.segs {
            cur = match seg {
                PlaceSeg::Field(n, sp) => {
                    place_span = Span { start: place_span.start, end: sp.end, ..place_span };
                    if self.s.shallow(&cur) == Ty::Error {
                        Ty::Error
                    } else {
                        self.field_access(&cur, n, *sp).unwrap_or(Ty::Error)
                    }
                }
                PlaceSeg::Index(ix) => {
                    let t = self.index_at(Span { start: place_span.start, end: ix.span.end, ..place_span }, &cur, place_span, ix, None, true);
                    place_span = Span { start: place_span.start, end: ix.span.end + 1, ..place_span };
                    t
                }
            };
        }
        self.expr(value, Some(&cur));
        if let Some(op) = op {
            let (trn, bop) = match op {
                AssignOp::Add => ("Add", BinOp::Add),
                AssignOp::Sub => ("Sub", BinOp::Sub),
                AssignOp::Mul => ("Mul", BinOp::Mul),
                AssignOp::Div => ("Div", BinOp::Div),
            };
            if let Some(tr) = r.trait_named(trn) {
                self.wanted.push(Wanted { tr, ty: cur, span, source: self.source, origin: Origin::Compound { op: bop, span } });
            }
        }
    }

    fn with_stmt(&mut self, expr: &'r Expr, pat: Option<&'r Pat>, b: &'r Block, rest: usize, expected: Option<&Ty>) -> Ty {
        let (callee, args): (&'r Expr, Vec<&'r Expr>) = match &expr.kind {
            ExprKind::Call(f, a) => (f, a.iter().collect()),
            _ => (expr, vec![]),
        };
        // `with dir <- fs::open_read_dir(path)`: the rest of the block is the
        // callback that receives the scoped capability.
        if let Some(Res::Value(ValueRef::Builtin(bi))) = self.r.res.get(&callee.id) {
            if matches!(self.r.builtins[bi.index()].name, "open_read_dir" | "open_write_dir") && args.len() == 1 {
                return self.with_open_dir(expr, callee, *bi, args[0], pat, b, rest, expected);
            }
        }
        let ft = self.expr(callee, None);
        let n = args.len() + 1;
        let params: Vec<Ty> = (0..n).map(|_| self.s.fresh_ty()).collect();
        let ret = self.expected_or_fresh(expected);
        let row = self.s.fresh_erow();
        let want = Ty::Fn(params.clone(), Box::new(ret.clone()), Box::new(row.clone()));
        if self.s.unify(&ft, &want).is_err() {
            let msg = format!("`with` needs a function whose last parameter is a function, but this is `{}`.", self.show(&ft));
            self.error("E_TYPE_MISMATCH", expr.span, msg);
        }
        for (a, p) in args.iter().zip(&params) {
            self.expr(a, Some(p));
        }
        // A4: `with f(args); rest` is `f(args, fn() { rest })`, so the last
        // parameter must accept a thunk; `with p <- f(args); rest` is
        // `f(args, fn(p) { rest })`.
        let nk = pat.is_some() as usize;
        let k_params: Vec<Ty>;
        let (lam_ret, lam_row) = match self.s.shallow(&params[n - 1]) {
            Ty::Fn(p, r, rw) if p.len() == nk => {
                k_params = p;
                (*r, *rw)
            }
            other => {
                let r = self.s.fresh_ty();
                let rw = self.s.fresh_erow();
                k_params = (0..nk).map(|_| self.s.fresh_ty()).collect();
                let thunk = Ty::Fn(k_params.clone(), Box::new(r.clone()), Box::new(rw.clone()));
                if self.s.unify(&params[n - 1], &thunk).is_err() && other != Ty::Error {
                    let msg = format!(
                        "`with` passes the rest of the block as a function `() -> ...` in the last argument, but that parameter has type `{}`.",
                        self.show(&params[n - 1])
                    );
                    let d = self.error("E_TYPE_MISMATCH", expr.span, msg);
                    d.expected = Some("a function `() -> ...` as the last parameter".into());
                    d.hint = Some("Use `with` only with functions whose last parameter is a function, such as `fn(k: () -> a) -> a`.".into());
                }
                (r, rw)
            }
        };
        let saved = std::mem::replace(&mut self.ambient, lam_row.clone());
        self.ctx.push(EffCtx::Lambda);
        let mark = self.scope.len();
        if let (Some(p), Some(pt)) = (pat, k_params.first()) {
            self.pat(p, pt);
            if !p.is_irrefutable_syntax() {
                self.irrefutable.push(PendingIrrefutable { pat: p, ty: pt.clone(), ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "`with` binding" });
            }
        }
        self.block_from(b, rest, Some(&lam_ret));
        self.scope.truncate(mark);
        self.ctx.pop();
        self.ambient = saved;
        let name = match &callee.kind {
            ExprKind::Var(p) => p.to_text(),
            _ => "with".into(),
        };
        // The `with` call expression is the call site of the elaborated
        // `f(args, fn() { rest })`: its `Mask`/`Dup` evidence is kept there.
        self.use_effects_at(&row, expr.span, &name, Some(expr.id), true);
        self.out.with_info.insert(expr.id, (Ty::Fn(k_params, Box::new(lam_ret), Box::new(lam_row)), ret.clone()));
        self.out.expr_types.insert(expr.id, ret.clone());
        ret
    }

    fn local_fn(&mut self, f: &'r FnDecl) {
        let n0 = self.s.var_count();
        let (was_active, mark) = self.s.trail_start();
        // The local `fn`'s own annotation variables (`fn id(x: a) -> a`) are
        // in scope in its signature and body only, not in the rest of the
        // enclosing block.
        let outer_tvs = self.tvs.clone();
        let params: Vec<Ty> = f
            .params
            .iter()
            .map(|p| match &p.ty {
                Some(t) => self.texpr(t),
                None => self.s.fresh_ty(),
            })
            .collect();
        let (ret, row) = match &f.ret {
            Some(t) => {
                let ret = self.texpr(t);
                let row = match &f.row {
                    Some(rw) => {
                        let mut scope = std::mem::take(&mut self.tvs);
                        let r = self.row_in(rw, self.module, &mut scope, Mode::Flex);
                        self.tvs = scope;
                        r
                    }
                    None => Ty::RowEmpty,
                };
                (ret, row)
            }
            None => (self.s.fresh_ty(), self.s.fresh_erow()),
        };
        // Hidden `Diverge`: an unmarked local `fn` may diverge.
        let row = if f.is_total { row } else { Ty::RowExt(DIVERGE.into(), vec![], Box::new(row)) };
        let fty = Ty::Fn(params.clone(), Box::new(ret.clone()), Box::new(row.clone()));
        self.bind(f.id, &f.name, fty.clone());
        self.local_fn_bodies.insert(f.id, &f.body);
        let saved = std::mem::replace(&mut self.ambient, row);
        let outer_collectors = std::mem::take(&mut self.collectors);
        let rows_mark = self.deferred_rows.len();
        self.ctx.push(EffCtx::Fn { name: f.name.clone(), ret_end: f.ret.as_ref().map(|t| t.span().end), row: f.row.clone(), local: true });
        self.fn_body(f, &params, &ret, DivKey::Local(f.id));
        // The local `fn`'s own row is generalized below: close its deferred
        // row obligations first.
        self.close_deferred_rows(rows_mark);
        self.ctx.pop();
        self.collectors = outer_collectors;
        self.ambient = saved;
        self.tvs = outer_tvs;
        self.resolve_tail_goals();
        self.generalize_local(f, &fty, n0, mark);
        self.s.trail_end(was_active);
    }

    /// Let-generalization of a local `fn` (review S13): quantify the
    /// variables its type introduced that nothing outside it can still
    /// constrain. A variable is kept monomorphic if it escaped into an older
    /// type (an older variable was bound to a type mentioning it: a capture,
    /// the enclosing effect row, a handler's types), if a pending trait
    /// constraint mentions it (generalizing that would need a dictionary),
    /// or if a named type variable of the enclosing definition refers to it.
    fn generalize_local(&mut self, f: &'r FnDecl, fty: &Ty, n0: u32, mark: usize) {
        self.solve();
        if self.s.is_too_large() {
            // A type already blew up in this group (review F1): keep the
            // rest monomorphic so it cannot keep growing.
            return;
        }
        let ty = self.s.zonk(fty);
        let mut fv = Vec::new();
        self.s.free_vars(&ty, &mut fv);
        fv.retain(|v| *v >= n0);
        if fv.is_empty() {
            return;
        }
        let mut esc: Vec<u32> = Vec::new();
        let older: Vec<u32> = self.s.trail_since(mark).iter().copied().filter(|u| *u < n0).collect::<HashSet<u32>>().into_iter().collect();
        for u in older {
            self.s.free_vars(&Ty::Var(u), &mut esc);
        }
        for w in &self.wanted {
            self.s.free_vars(&w.ty, &mut esc);
        }
        // A literal's type is settled (defaulted) with its definition, never
        // generalized.
        for g in &self.lit_goals {
            self.s.free_vars(&g.ty, &mut esc);
        }
        for t in self.tvs.values() {
            self.s.free_vars(t, &mut esc);
        }
        let esc: HashSet<u32> = esc.into_iter().collect();
        fv.retain(|v| !esc.contains(v));
        if !fv.is_empty() {
            self.out.local_schemes.insert(f.id, fv);
        }
    }

    /// The type of a use of local binder `b`: a generalized local `fn` is
    /// instantiated with fresh variables (recorded for lowering).
    fn local_use(&mut self, e: &'r Expr, b: NodeId) -> Ty {
        let Some(t) = self.out.binder_types.get(&b).cloned() else { return Ty::Error };
        let Some(gens) = self.out.local_schemes.get(&b).cloned() else { return t };
        if self.s.is_too_large() {
            return Ty::Error;
        }
        let fresh: Vec<Ty> = gens.iter().map(|v| self.s.fresh(self.s.var_kind(*v))).collect();
        let z = self.s.zonk(&t);
        let inst = z.map_vars(&mut |x| match x {
            Ty::Var(v) => gens.iter().position(|g| g == v).map(|i| fresh[i].clone()),
            _ => None,
        });
        self.out.local_insts.insert(e.id, fresh);
        inst
    }

    fn handle(&mut self, e: &'r Expr, body: &'r Expr, h: &'r Handler, expected: Option<&Ty>) -> Ty {
        let r = self.r;
        let outer = self.ambient.clone();
        // Which effect?
        let ops: Vec<Option<OpId>> = h.clauses.iter().map(|c| r.clause_op.get(&c.resume_id).copied()).collect();
        let effect = ops.iter().flatten().next().map(|o| r.op(*o).effect);
        if let Some(eff) = effect {
            for (c, o) in h.clauses.iter().zip(&ops) {
                if let Some(o) = o {
                    if r.op(*o).effect != eff {
                        let msg = format!("One `handle` can only handle one effect, but `{}` belongs to `{}` while the others belong to `{}`.", c.op.to_text(), r.effect(r.op(*o).effect).name, r.effect(eff).name);
                        self.error("E_HANDLER_MIXED", c.op.span, msg);
                    }
                }
            }
        }
        let eff_args: Vec<Ty> = match effect {
            Some(eff) => r.effect(eff).params.iter().map(|_| self.s.fresh_ty()).collect(),
            None => vec![],
        };
        // State.
        let state_ty = h.state.as_ref().map(|(id, name, init)| {
            let t = self.expr(init, None);
            self.out.binder_types.insert(*id, t.clone());
            let _ = name;
            t
        });
        // A named handler `handle ... as h` mints a fresh skolem instance
        // `s`: the body sees the capability `h : E@s` and performs the
        // instanced label `E@s`, which nothing else can name.
        let n0 = self.s.var_count();
        let (was_trail, trail_mark) = self.s.trail_start();
        let mut skolem: Option<u32> = None;
        let (label, label_args) = match effect {
            Some(eff) => {
                let ei = r.effect(eff);
                match &h.as_name {
                    Some((_, name, _)) => {
                        let sk = self.s.fresh_rigid(&format!("{}@{}", ei.name, name), Kind::Type);
                        if let Ty::Rigid(v) = sk {
                            skolem = Some(v);
                        }
                        let mut la = eff_args.clone();
                        la.push(sk);
                        (instanced_label(&ei.label), la)
                    }
                    None => {
                        if ei.is_cap {
                            let msg = format!("`{}` is a capability effect, so its handler must be named: `handle ... as h {{ ... }}`.", ei.name);
                            self.error("E_CAP_UNNAMED", e.span, msg);
                        }
                        (ei.label.clone(), eff_args.clone())
                    }
                }
            }
            None => (String::new(), vec![]),
        };
        // Body runs with the handled effect added.
        let inner = match effect {
            Some(_) => Ty::RowExt(label.clone(), label_args.clone(), Box::new(outer.clone())),
            None => outer.clone(),
        };
        self.ambient = inner;
        let scope_mark = self.scope.len();
        if let (Some(eff), Some((id, name, _))) = (effect, &h.as_name) {
            self.bind(*id, name, Ty::Con(TyCon::Cap(eff), label_args.clone()));
        }
        // An unannotated handler of a parametric effect resolves its
        // instance from what the body performs (ambiguity check below).
        let opened = effect.is_some() && h.as_name.is_none() && !eff_args.is_empty();
        if opened {
            self.open_handlers.push(OpenHandler { label: label.clone(), args: eff_args.clone(), seen: Vec::new() });
        }
        let has_finally = h.finally.is_some();
        self.nest += 1;
        let pos = self.nest;
        if has_finally {
            self.collectors.push(Collector { depth: self.handled.len() + 1, nest: pos + 1, labels: vec![], tails: vec![] });
        }
        self.handled.push((label.clone(), label_args.clone()));
        let bt = self.expr(body, None);
        self.handled.pop();
        let body_region = if has_finally { self.collectors.pop() } else { None };
        self.scope.truncate(scope_mark);
        if opened {
            let oh = self.open_handlers.pop().expect("open handler");
            self.close_handler(e, oh);
        }
        self.ambient = outer.clone();
        let result = self.expected_or_fresh(expected);
        // Return clause.
        if has_finally {
            self.collectors.push(Collector { depth: self.handled.len(), nest: pos, labels: vec![], tails: vec![] });
        }
        match &h.ret {
            Some((p, rb)) => {
                let mark = self.scope.len();
                if let (Some((id, name, _)), Some(st)) = (&h.state, &state_ty) {
                    self.scope.push((*id, name.clone()));
                    let _ = st;
                }
                self.pat(p, &bt);
                if !p.is_irrefutable_syntax() {
                    self.irrefutable.push(PendingIrrefutable { pat: p, ty: bt.clone(), ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "return clause" });
                }
                self.expr(rb, Some(&result));
                self.scope.truncate(mark);
            }
            None => {
                if !self.s.unify(&result, &bt).is_ok() {
                    let msg = format!("Without a `return(...)` clause the handler returns the body's value (`{}`), but `{}` is expected.", self.show(&bt), self.show(&result));
                    self.error("E_TYPE_MISMATCH", body.span, msg);
                }
            }
        }
        let ret_region = if has_finally { self.collectors.pop() } else { None };
        // Operation clauses.
        let mut covered: Vec<OpId> = Vec::new();
        for (c, o) in h.clauses.iter().zip(&ops) {
            let Some(o) = o else { continue };
            if covered.contains(o) {
                let msg = format!("The operation `{}` is handled twice.", r.op(*o).name);
                self.error("E_DUPLICATE_CLAUSE", c.op.span, msg);
            }
            covered.push(*o);
            let modifier = r.op(*o).sig.op_mod();
            let sc = self.out.op_schemes[o.index()].clone();
            let np = eff_args.len();
            let mut args = eff_args.clone();
            for i in np..sc.kinds.len() {
                args.push(self.s.fresh_rigid(&sc.names[i], sc.kinds[i]));
            }
            let (ptys, ret_b) = match sc.ty.instantiate(&args) {
                Ty::Fn(p, rt, _) => (p, *rt),
                _ => (vec![], Ty::Error),
            };
            let mark = self.scope.len();
            if c.params.len() != ptys.len() {
                let msg = format!("The operation `{}` takes {} argument(s), but this clause has {}.", r.op(*o).name, ptys.len(), c.params.len());
                self.error("E_ARITY", c.op.span, msg);
            }
            for (p, t) in c.params.iter().zip(&ptys) {
                self.pat(p, t);
                if !p.is_irrefutable_syntax() {
                    self.irrefutable.push(PendingIrrefutable { pat: p, ty: t.clone(), ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "handler clause" });
                }
            }
            let kparams = vec![ret_b];
            if let (Some((_, name, _)), Some(st)) = (&h.state, &state_ty) {
                // C1: the state is a clause-scoped `var`; `resume` takes only
                // the operation's result.
                self.bind(c.state_id, name, st.clone());
            }
            let kty = Ty::Fn(kparams, Box::new(result.clone()), Box::new(outer.clone()));
            self.out.binder_types.insert(c.resume_id, kty);
            self.cont_pos.insert(c.resume_id, pos);
            // A clause of a non-`multi` operation must itself be `OneShot`:
            // its own effects (not `resume`'s latent row) may not include
            // `multi` operations (PLAN_V1 §1.2).
            if modifier != OpMod::Multi {
                self.collectors.push(Collector { depth: self.handled.len(), nest: pos, labels: vec![], tails: vec![] });
            }
            self.active_conts.push(c.resume_id);
            self.expr(&c.body, Some(&result));
            self.active_conts.pop();
            if modifier != OpMod::Multi {
                let region = self.collectors.pop().expect("clause collector");
                let mlabel = if modifier.as_str().is_empty() { "one-shot" } else { modifier.as_str() };
                let what = format!("The clause for `{}` (a `{}` operation)", r.op(*o).name, mlabel);
                self.check_oneshot_region(region, &what);
            }
            if modifier == OpMod::Tail && !tail_resumptive(r, &c.body) {
                let msg = format!("`{}` is a `tail` operation, so its clause must be tail-resumptive: it must end by calling `resume(...)` exactly once, in tail position.", r.op(*o).name);
                self.error("E_NOT_TAIL_RESUMPTIVE", c.body.span, msg).hint = Some("Omit `tail` on the operation if the clause needs to do more than resume.".into());
            }
            self.scope.truncate(mark);
        }
        // `finally`: runs once when the handler is left; the body, the
        // `return` clause and `finally` itself must be `OneShot`, or a
        // `multi` effect could run it twice.
        if let Some(fin) = &h.finally {
            let mark = self.scope.len();
            if let (Some((id, name, _)), Some(st)) = (&h.state, &state_ty) {
                self.bind(*id, name, st.clone());
            }
            self.collectors.push(Collector { depth: self.handled.len(), nest: pos, labels: vec![], tails: vec![] });
            self.expr(&fin.body, None);
            let fin_region = self.collectors.pop().expect("finally collector");
            self.scope.truncate(mark);
            if let Some(b) = body_region {
                self.check_oneshot_region(b, "The body of a handler with `finally`");
            }
            if let Some(rr) = ret_region {
                self.check_oneshot_region(rr, "The `return` clause of a handler with `finally`");
            }
            self.check_oneshot_region(fin_region, "A `finally` clause");
        }
        // Skolem escape: the instance `s` of a named handler may not leave
        // the `handle` in its result type, the outer environment (older
        // type variables), closures or effect-label arguments.
        if let Some(v) = skolem {
            let mut escaped = mentions_rigid(&self.s.zonk(&result), v) || mentions_rigid(&self.s.zonk(&outer), v);
            if !escaped {
                let older: Vec<u32> = self.s.trail_since(trail_mark).iter().copied().filter(|u| *u < n0).collect();
                escaped = older.iter().any(|u| mentions_rigid(&self.s.zonk(&Ty::Var(*u)), v));
            }
            // An enclosing unannotated handler records the instances it
            // will handle without unifying them yet (`Throw[() -> Int ! {Cap@s}]`).
            if !escaped {
                escaped = self.open_handlers.iter().any(|oh| oh.seen.iter().any(|(args, _)| args.iter().any(|a| mentions_rigid(&self.s.zonk(a), v))));
            }
            // A closure whose type doesn't mention the instance may still
            // capture the capability, directly or through `let` aliases
            // (audit H3).
            if !escaped {
                let mut refs = Vec::new();
                self.value_refs(body, &mut refs);
                if let Some((_, rb)) = &h.ret {
                    self.value_refs(rb, &mut refs);
                }
                let cap_id = h.as_name.as_ref().map(|(id, _, _)| *id);
                escaped = refs.iter().any(|b| Some(*b) == cap_id || self.out.binder_types.get(b).is_some_and(|t| mentions_rigid(&self.s.zonk(t), v)));
            }
            if escaped {
                let name = h.as_name.as_ref().map(|(_, n, _)| n.clone()).unwrap_or_default();
                let msg = format!("The capability `{}` escapes its `handle`: a value that can still use it (directly, in a closure, or in an effect's type) outlives the handler.", name);
                self.error("E_SKOLEM_ESCAPE", e.span, msg).hint = Some(format!("Use `{}` only inside the handled body, and return plain data from it.", name));
            }
        }
        self.s.trail_end(was_trail);
        if let Some(eff) = effect {
            let missing: Vec<OpId> = r.effect(eff).ops.iter().copied().filter(|o| !covered.contains(o)).collect();
            if !missing.is_empty() {
                let names: Vec<String> = missing.iter().map(|o| format!("`{}`", r.op(*o).name)).collect();
                let msg = format!("This handler for `{}` doesn't handle {}. A handler must cover every operation of its effect.", r.effect(eff).name, names.join(", "));
                let stubs: String = missing
                    .iter()
                    .map(|o| {
                        let op = r.op(*o);
                        let ps: Vec<&str> = op.sig.params.iter().map(|_| "_").collect();
                        format!("{}({}) => ?todo, ", op.name, ps.join(", "))
                    })
                    .collect();
                let at = h.span.end.saturating_sub(1);
                let d = self.error("E_MISSING_OP", e.span, msg);
                d.repairs.push(RepairEdit {
                    description: "add the missing clauses".into(),
                    start: at,
                    end: at,
                    replacement: stubs,
                    required_digest: String::new(),
                    applicability: "has-placeholders".into(),
                });
            }
            if self.out.self_ref_effects.contains(&eff) {
                let msg = format!("Handling `{}` may not terminate: its operations mention `{}` itself, so a handler can loop forever.", r.effect(eff).name, r.effect(eff).name);
                self.require_div(&msg, e.span, "allow `Div` in the enclosing function's effects");
            }
        }
        self.out.handlers.insert(
            e.id,
            HandlerInfo { effect, effect_args: eff_args, state_ty, body_ty: bt, result_ty: result.clone(), outer_row: outer },
        );
        self.nest -= 1;
        result
    }

    /// Resolve an unannotated handler's instance from the instances its
    /// body performed: two apart instances are ambiguous.
    fn close_handler(&mut self, e: &'r Expr, oh: OpenHandler) {
        let mut groups: Vec<Vec<Ty>> = Vec::new();
        for (args, _) in &oh.seen {
            let z: Vec<Ty> = args.iter().map(|a| self.s.zonk(a)).collect();
            if !groups.iter().any(|g| self.s.identical(g, &z)) {
                groups.push(z);
            }
        }
        let mut apart = None;
        for i in 0..groups.len() {
            for j in i + 1..groups.len() {
                if apart.is_none() && self.s.args_apart(&groups[i], &groups[j]) {
                    apart = Some((i, j));
                }
            }
        }
        if let Some((i, j)) = apart {
            let mut pr = TyPrinter::new(self.r, &self.s);
            let base = label_name(&oh.label).to_string();
            let show = |g: &Vec<Ty>, pr: &mut TyPrinter| format!("{}[{}]", base, g.iter().map(|t| pr.ty(t)).collect::<Vec<_>>().join(", "));
            let (a, b) = (show(&groups[i], &mut pr), show(&groups[j], &mut pr));
            let msg = format!("This handler for `{}` is ambiguous: its body performs both `{}` and `{}`, and an unannotated handler handles only one instance.", base, a, b);
            self.error("E_AMBIGUOUS_HANDLER", e.span, msg).hint = Some("Handle each instance with its own `handle`, or annotate the body so only one instance reaches this handler.".into());
            return;
        }
        for (args, span) in oh.seen {
            if let Err(err) = self.s.unify_args(&oh.args, &args) {
                let (a, b) = (Ty::Tuple(oh.args.clone()), Ty::Tuple(args.clone()));
                self.report_mismatch(&a, &b, span, err);
            }
        }
    }

    /// Report `multi` effects (and rigid tails without `OneShot`) collected
    /// in a region that must be one-shot.
    fn check_oneshot_region(&mut self, region: Collector, what: &str) {
        let mut reported: HashSet<String> = HashSet::new();
        for (l, span) in region.labels {
            if let Some((eff, op)) = self.multi_op(&l) {
                if reported.insert(eff.clone()) {
                    let msg = format!("{} must be one-shot, but it performs `{}`, whose `multi` operation `{}` may resume more than once.", what, eff, op);
                    self.error("E_NOT_ONESHOT", span, msg).hint = Some(format!("Perform `{}` outside this region, or handle it inside.", eff));
                }
            }
        }
        for (t, span) in region.tails {
            if !self.pred_given(&Pred::OneShot(t.clone())) {
                let shown = self.show_row(&t);
                if reported.insert(shown.clone()) {
                    let msg = format!("{} must be one-shot, but it may perform any effect in `{}`, including `multi` operations.", what, shown);
                    self.error("E_NOT_ONESHOT", span, msg).hint = Some(format!("Add `where OneShot[{}]` to the signature.", shown));
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Patterns

    fn pat(&mut self, p: &'r Pat, expected: &Ty) {
        let r = self.r;
        self.out.pat_types.insert(p.id, expected.clone());
        match &p.kind {
            PatKind::Wild => {}
            PatKind::Var(n) => self.bind(p.id, n, expected.clone()),
            PatKind::As(n, inner) => {
                self.bind(p.id, n, expected.clone());
                self.pat(inner, expected);
            }
            PatKind::Int(_) => {
                self.unify_at(expected, &Ty::int(), p.span);
            }
            PatKind::Float(_) => {
                self.unify_at(expected, &Ty::float(), p.span);
            }
            PatKind::Str(_) => {
                self.unify_at(expected, &Ty::string(), p.span);
            }
            PatKind::Bool(_) => {
                self.unify_at(expected, &Ty::bool(), p.span);
            }
            PatKind::Unit => {
                self.unify_at(expected, &Ty::unit(), p.span);
            }
            PatKind::Ctor(path, args) => {
                let Some(c) = r.pat_ctor.get(&p.id).copied() else {
                    for a in args {
                        self.pat(a, &Ty::Error);
                    }
                    return;
                };
                let sc = self.out.ctor_schemes[c.index()].clone();
                let targs: Vec<Ty> = sc.kinds.iter().map(|k| self.s.fresh(*k)).collect();
                let (fields, result) = match sc.ty.instantiate(&targs) {
                    Ty::Fn(f, res, _) => (f, *res),
                    other => (vec![], other),
                };
                self.unify_at(expected, &result, p.span);
                if fields.len() != args.len() {
                    let msg = format!("The constructor `{}` has {} field(s), but this pattern has {}.", path.to_text(), fields.len(), args.len());
                    self.error("E_ARITY", p.span, msg);
                    for a in args {
                        self.pat(a, &Ty::Error);
                    }
                    return;
                }
                for (a, f) in args.iter().zip(&fields) {
                    self.pat(a, f);
                }
            }
            PatKind::Struct(_, fields, _) => {
                let Some(c) = r.pat_ctor.get(&p.id).copied() else {
                    for (name, sub, id) in fields {
                        match sub {
                            Some(sp) => self.pat(sp, &Ty::Error),
                            None => self.bind(*id, name, Ty::Error),
                        }
                    }
                    return;
                };
                let sc = self.out.ctor_schemes[c.index()].clone();
                let targs: Vec<Ty> = sc.kinds.iter().map(|k| self.s.fresh(*k)).collect();
                let (ftys, result) = match sc.ty.instantiate(&targs) {
                    Ty::Fn(f, res, _) => (f, *res),
                    other => (vec![], other),
                };
                self.unify_at(expected, &result, p.span);
                let names = r.ctor(c).field_names.clone().unwrap_or_default();
                for (name, sub, id) in fields {
                    let t = names.iter().position(|n| n == name).and_then(|i| ftys.get(i).cloned()).unwrap_or(Ty::Error);
                    match sub {
                        Some(sp) => self.pat(sp, &t),
                        None => self.bind(*id, name, t),
                    }
                }
            }
            PatKind::Tuple(items) => {
                let tys: Vec<Ty> = items.iter().map(|_| self.s.fresh_ty()).collect();
                self.unify_at(expected, &Ty::Tuple(tys.clone()), p.span);
                for (i, t) in items.iter().zip(&tys) {
                    self.pat(i, t);
                }
            }
            PatKind::Record(fields, rest) => {
                let tail = if *rest { self.s.fresh_rrow() } else { Ty::RowEmpty };
                let tys: Vec<Ty> = fields.iter().map(|_| self.s.fresh_ty()).collect();
                let labels = fields.iter().zip(&tys).map(|((n, _, _), t)| (field_label(n), vec![t.clone()])).collect();
                self.unify_at(expected, &Ty::Record(Box::new(Ty::row(labels, tail))), p.span);
                for ((name, sub, id), t) in fields.iter().zip(&tys) {
                    match sub {
                        Some(sp) => self.pat(sp, t),
                        None => self.bind(*id, name, t.clone()),
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Constraint solving

    /// Can a value of data type `tid` hold a function (apart from its type
    /// arguments, which are separate sub-goals)? Review S8: this looks at the
    /// checked constructor field types, so aliases are expanded, and follows
    /// nested data types through a visited set (recursive types terminate).
    fn adt_has_fn(&mut self, tid: TypeId) -> bool {
        if let Some(b) = self.fn_has_fn.get(&tid) {
            return *b;
        }
        let r = self.r;
        let mut seen: HashSet<TypeId> = HashSet::new();
        let mut work = vec![tid];
        let mut has = false;
        while let Some(t) = work.pop() {
            if has {
                break;
            }
            if !seen.insert(t) {
                continue;
            }
            match self.fn_has_fn.get(&t) {
                Some(true) => has = true,
                Some(false) => {}
                None => {
                    for c in &r.ty(t).ctors {
                        if let Ty::Fn(fields, _, _) = &self.out.ctor_schemes[c.index()].ty {
                            for f in fields {
                                f.walk(&mut |x| match x {
                                    Ty::Fn(..) => has = true,
                                    Ty::Con(TyCon::Adt(u), _) => work.push(*u),
                                    _ => {}
                                });
                            }
                        }
                    }
                }
            }
        }
        self.fn_has_fn.insert(tid, has);
        has
    }

    /// Sub-goals of an instance, or `Err` when there is none.
    fn instance_goals(&mut self, tr: TraitId, t: &Ty) -> Result<Vec<(TraitId, Ty)>, ()> {
        let r = self.r;
        let ti = r.trait_(tr);
        if ti.structural {
            if let Ty::Con(TyCon::Adt(_), _) = t {
                if let Some(goals) = self.explicit_goals(tr, t) {
                    return Ok(goals);
                }
            }
            return match t {
                Ty::Con(TyCon::Adt(tid), args) => {
                    // Honest `opaque`: outside its module an opaque type
                    // derives only what its owner opted into.
                    let tinfo = r.ty(*tid);
                    if tinfo.opaque && tinfo.module != self.module && !tinfo.derives.iter().any(|d| *d == ti.name) {
                        Err(())
                    } else if self.adt_has_fn(*tid) {
                        Err(())
                    } else {
                        Ok(args.iter().map(|a| (tr, a.clone())).collect())
                    }
                }
                Ty::Con(_, args) | Ty::Tuple(args) => Ok(args.iter().map(|a| (tr, a.clone())).collect()),
                Ty::Record(row) => Ok(self.s.zonk(row).row_parts().0.into_iter().flat_map(|(_, a)| a).map(|a| (tr, a)).collect()),
                Ty::Fn(..) => Err(()),
                _ => Err(()),
            };
        }
        if let Some(subs) = builtin_instance(r, tr, t) {
            return Ok(subs.into_iter().map(|x| (tr, x)).collect());
        }
        self.explicit_goals(tr, t).ok_or(())
    }

    /// The bounds of the user impl of `tr` matching `t` (unifying with its
    /// head), or `None` when no impl matches.
    fn explicit_goals(&mut self, tr: TraitId, t: &Ty) -> Option<Vec<(TraitId, Ty)>> {
        let r = self.r;
        for imp in &r.impls {
            if imp.trait_id != Some(tr) {
                continue;
            }
            let Some(head) = self.out.impl_heads.get(&imp.id).cloned() else { continue };
            let args: Vec<Ty> = head.kinds.iter().map(|k| self.s.fresh(*k)).collect();
            let h = head.ty.instantiate(&args);
            let saved = self.s.clone();
            if self.s.unify(&h, t).is_ok() {
                return Some(head.bounds.iter().map(|(bt, b)| (*bt, b.instantiate(&args))).collect());
            }
            self.s = saved;
        }
        None
    }

    /// Simplify wanted constraints; keep those stuck on unification variables.
    fn solve(&mut self) {
        let mut roots = std::mem::take(&mut self.wanted);
        let mut residual = Vec::new();
        let mut proved: HashSet<(TraitId, Ty)> = HashSet::new();
        while let Some(w) = roots.pop() {
            self.solve_one(w, &mut residual, &mut proved);
        }
        self.wanted = residual;
    }

    /// Prove one wanted constraint depth-first through impl bounds. Review
    /// D2: the goals on the current derivation path are tracked, so an impl
    /// whose bounds need the goal again (`impl Mark[W[a]] where Mark[W[a]]`)
    /// is a cycle, and the path depth, the steps and the goal sizes are
    /// bounded, so bounds that keep growing the type (`where
    /// Mark[W[W[a]]]`) stop quickly. Either is reported as
    /// `E_TRAIT_TOO_COMPLEX`; nothing is silently dropped. Goals without
    /// unification variables that were fully proved are not proved again.
    fn solve_one(&mut self, root: Wanted, residual: &mut Vec<Wanted>, proved: &mut HashSet<(TraitId, Ty)>) {
        /// A goal being proved and its sub-goals still to prove.
        struct Frame {
            key: (TraitId, Ty),
            ground: bool,
            ok: bool,
            subs: Vec<Wanted>,
        }
        let mut path: Vec<Frame> = Vec::new();
        let mut on_path: HashSet<(TraitId, Ty)> = HashSet::new();
        let mut steps = 0usize;
        let mut next = Some(root);
        loop {
            let w = match next.take() {
                Some(w) => w,
                // The innermost goal's next sub-goal, finishing goals whose
                // sub-goals are all done.
                None => loop {
                    let Some(top) = path.last_mut() else { return };
                    if let Some(w) = top.subs.pop() {
                        break w;
                    }
                    let done = path.pop().expect("non-empty path");
                    on_path.remove(&done.key);
                    if !done.ok {
                        if let Some(parent) = path.last_mut() {
                            parent.ok = false;
                        }
                    } else if done.ground {
                        proved.insert(done.key);
                    }
                },
            };
            steps += 1;
            let t = self.s.shallow(&w.ty);
            match &t {
                Ty::Var(_) => {
                    if let Some(top) = path.last_mut() {
                        top.ok = false;
                    }
                    residual.push(w);
                }
                Ty::Error => {}
                Ty::Rigid(_) => {
                    let ok = self.givens.iter().any(|(gt, gty)| *gt == w.tr && self.s.zonk(gty) == t);
                    if !ok {
                        if let Some(top) = path.last_mut() {
                            top.ok = false;
                        }
                        self.report_missing_bound(&w, &t);
                    }
                }
                _ => {
                    let key = (w.tr, self.s.zonk(&t));
                    if proved.contains(&key) {
                        continue;
                    }
                    let cycle = on_path.contains(&key);
                    if cycle || path.len() >= MAX_GOAL_DEPTH || steps > MAX_GOAL_STEPS || key.1.exceeds(MAX_TYPE_NODES, MAX_TYPE_DEPTH) {
                        self.report_too_complex(&w, &key.1, cycle);
                        return;
                    }
                    match self.instance_goals(w.tr, &t) {
                        Ok(subs) => {
                            let mut ground = true;
                            key.1.walk(&mut |x| ground &= !matches!(x, Ty::Var(_)));
                            let subs = subs.into_iter().map(|(tr, ty)| Wanted { tr, ty, span: w.span, source: w.source, origin: w.origin.clone() }).collect();
                            on_path.insert(key.clone());
                            path.push(Frame { key, ground, ok: true, subs });
                        }
                        Err(()) => {
                            if let Some(top) = path.last_mut() {
                                top.ok = false;
                            }
                            self.report_no_instance(&w, &t);
                        }
                    }
                }
            }
        }
    }

    /// Review D2: proving a constraint ran into a cycle or past the solver's
    /// budget.
    fn report_too_complex(&mut self, w: &Wanted, t: &Ty, cycle: bool) {
        let goal = format!("{}[{}]", self.r.trait_(w.tr).name, self.show(t));
        self.source = w.source;
        let msg = if cycle {
            format!("Proving `{}` needs `{}` itself again (the impls' `where` bounds form a cycle), so it can never be proved.", goal, goal)
        } else {
            format!("Proving the trait constraints here gets too deep or too large (reached `{}`): the impls' `where` bounds keep asking for more.", goal)
        };
        self.error("E_TRAIT_TOO_COMPLEX", w.span, msg).hint = Some("Change the impl's `where` bounds so each one needs a smaller type than the impl head.".into());
    }

    fn report_missing_bound(&mut self, w: &Wanted, t: &Ty) {
        let r = self.r;
        let tn = self.show(t);
        let trn = r.trait_(w.tr).name.clone();
        self.source = w.source;
        let msg = format!("This needs `{}[{}]`, but `{}` is a type parameter with no such bound.", trn, tn, tn);
        let mut repair = None;
        if let Some(d) = self.def {
            if let Some(f) = r.fn_decl(d) {
                let (at, text) = match f.bounds.last() {
                    Some(b) => (b.span.end, format!(", {}[{}]", trn, tn)),
                    None => (f.signature_end(), format!(" where {}[{}]", trn, tn)),
                };
                let app = if f.vis.is_pub() { "widens-api" } else { "maybe-incorrect" };
                repair = Some(RepairEdit { description: format!("add the bound `{}[{}]`", trn, tn), start: at, end: at, replacement: text, required_digest: String::new(), applicability: app.into() });
            }
        }
        let d = self.error("E_MISSING_BOUND", w.span, msg);
        d.hint = Some(format!("Add `where {}[{}]` to the function signature.", trn, tn));
        if let Some(rp) = repair {
            d.repairs.push(rp);
        }
    }

    fn report_no_instance(&mut self, w: &Wanted, t: &Ty) {
        let r = self.r;
        let tn = self.show(t);
        let trn = r.trait_(w.tr).name.clone();
        self.source = w.source;
        if let (Origin::Compound { op: BinOp::Div, span }, Ty::Con(TyCon::Int, _)) = (&w.origin, t) {
            let d = self.error("E_INT_DIV", *span, "`/=` is real division, which isn't defined for Int (what should 7 / 2 be?).");
            d.hint = Some("Write `x = floor_div(x, b)` for whole-number division (rounding down), or keep a Float.".into());
            d.expected = Some("Float (or another Real type)".into());
            d.actual = Some("Int".into());
            return;
        }
        if let Origin::BinOp { op: BinOp::Div, expr, lhs, rhs } = &w.origin {
            if matches!(t, Ty::Con(TyCon::Int, _)) {
                let l = strip_parens(&self.slice(*lhs));
                let rr = strip_parens(&self.slice(*rhs));
                let msg = "`/` is real division, which isn't defined for Int (what should 7 / 2 be?).".to_string();
                let d = self.error("E_INT_DIV", *expr, msg);
                d.hint = Some("Use `floor_div(a, b)` for whole-number division (rounding down; `floor_mod(a, b)` or `a % b` for the remainder; `quot`/`rem` truncate toward zero), or `to_float(a) / to_float(b)` for a Float result.".into());
                d.expected = Some("Float (or another Real type)".into());
                d.actual = Some("Int".into());
                if !l.is_empty() && !rr.is_empty() {
                    d.repairs.push(RepairEdit { description: "whole-number division with floor_div".into(), start: expr.start, end: expr.end, replacement: format!("floor_div({}, {})", l, rr), required_digest: String::new(), applicability: "maybe-incorrect".into() });
                    d.repairs.push(RepairEdit { description: "whole-number division with quot (truncating toward zero)".into(), start: expr.start, end: expr.end, replacement: format!("quot({}, {})", l, rr), required_digest: String::new(), applicability: "maybe-incorrect".into() });
                    d.repairs.push(RepairEdit { description: "Float division".into(), start: expr.start, end: expr.end, replacement: format!("{} / {}", float_of(&l), float_of(&rr)), required_digest: String::new(), applicability: "maybe-incorrect".into() });
                }
                return;
            }
        }
        if let Ty::Con(TyCon::Adt(tid), _) = t {
            let ti = r.ty(*tid);
            if r.trait_(w.tr).structural && ti.opaque && ti.module != self.module && !ti.derives.contains(&trn) {
                let code = if matches!(w.origin, Origin::BinOp { .. }) { "E_NOT_COMPARABLE" } else { "E_NO_IMPL" };
                let msg = format!("`{}` is an opaque type, so outside its module it has only the traits its owner opted into, and `{}` isn't one of them.", ti.name, trn);
                self.error(code, w.span, msg).hint = Some(format!("The module defining `{}` can add `derive({})` (or an `impl`).", ti.name, trn));
                return;
            }
        }
        let (code, msg, hint) = match (&w.origin, trn.as_str()) {
            (Origin::BinOp { op, .. }, "Eq" | "Ord") => (
                "E_NOT_COMPARABLE",
                format!("Values of type `{}` can't be compared with `{}`.", tn, op.as_str()),
                if t.contains_fn() { "Functions can't be compared or shown." } else { "Only function-free values can be compared." },
            ),
            (Origin::BinOp { op, .. } | Origin::Compound { op, .. }, _) => (
                "E_NO_IMPL",
                format!("`{}` doesn't work on `{}`: there is no `{}[{}]`.", op.as_str(), tn, trn, tn),
                match trn.as_str() {
                    "Concat" => "`++` joins Strings, Arrays and Lists. Use `show(x)` to turn other values into text.",
                    "Add" | "Sub" | "Mul" | "Neg" => "Arithmetic works on Int, Float, the fixed-width scalars and types with an `impl Add`/`Sub`/`Mul`/`Neg` (elementwise array math is `array::scale`, `array::dot`, `array::sum`).",
                    "Div" => "`/` is real division: it works on Float, F32 and types with an `impl Div`.",
                    _ => "Implement the trait for this type, or convert the value.",
                },
            ),
            (_, "Show") => ("E_NO_IMPL", format!("`{}` can't be shown as text.", tn), "Only function-free values can be shown."),
            (Origin::Use(name), _) => ("E_NO_IMPL", format!("`{}` needs `{}[{}]`, but there is no such impl.", name, trn, tn), "Add an `impl` for this type, or use a different type."),
            _ => ("E_NO_IMPL", format!("There is no `{}[{}]`.", trn, tn), "Add an `impl` for this type, or use a different type."),
        };
        self.error(code, w.span, msg).hint = Some(hint.to_string());
    }

    fn default_residual(&mut self, keep: &dyn Fn(&Ty) -> bool) {
        let residual = std::mem::take(&mut self.wanted);
        let mut kept = Vec::new();
        for w in residual {
            let t = self.s.shallow(&w.ty);
            if let Ty::Var(_) = t {
                if keep(&t) {
                    kept.push(w);
                    continue;
                }
                let default = match self.r.trait_(w.tr).name.as_str() {
                    "Add" | "Sub" | "Mul" | "Neg" | "FromInt" => Ty::int(),
                    "Div" | "Real" | "FromFloat" => Ty::float(),
                    "Concat" => Ty::string(),
                    _ => Ty::unit(),
                };
                let _ = self.s.unify(&t, &default);
            }
            self.wanted.push(w);
        }
        self.solve();
        self.wanted.extend(kept);
    }

    // -----------------------------------------------------------------------
    // SCC completion

    fn finish_scc(&mut self, scc: &[DefId]) {
        self.finish_literals();
        self.retry_assoc();
        self.solve();
        self.retry_assoc();
        self.check_pending();
        self.solve();
        self.assoc_deferred.clear();
        // Hidden `Diverge` inferred for unmarked private functions: one
        // diverging member makes the whole recursive group diverge.
        if scc.iter().any(|d| self.needs_div.contains(d)) {
            for d in scc {
                let Some(sig) = self.sigs.get(d).cloned() else { continue };
                if sig.div_infer {
                    self.needs_div.insert(*d);
                    let add = |t: &Ty| match t {
                        Ty::Fn(p, r, row) => Ty::Fn(p.clone(), r.clone(), Box::new(Ty::RowExt(DIVERGE.into(), vec![], row.clone()))),
                        other => other.clone(),
                    };
                    if let Some((sc, rigid)) = self.pre_schemes.get(d).cloned() {
                        let sc2 = Scheme { ty: add(&sc.ty), ..sc };
                        self.out.schemes.insert(*d, sc2.clone());
                        self.pre_schemes.insert(*d, (sc2, rigid));
                    } else if let Some(m) = self.mono.get(d).cloned() {
                        let z = self.s.zonk(&m);
                        if !z.row_parts_fn_has(DIVERGE) {
                            self.mono.insert(*d, add(&z));
                        }
                    }
                } else if sig.total && !self.needs_div.contains(d) && scc.len() > 1 {
                    let r = self.r;
                    let f = r.fn_decl(*d);
                    self.source = r.def(*d).source;
                    let span = f.map(|f| f.name_span).unwrap_or(r.def(*d).span);
                    let others: Vec<String> = scc.iter().filter(|x| self.needs_div.contains(x)).map(|x| format!("`{}`", r.def(*x).name)).collect();
                    let msg = format!("`{}` is declared `total fn`, but it is mutually recursive with {}, which might not terminate.", r.def(*d).name, others.join(", "));
                    self.error("E_DIVERGENCE", span, msg);
                }
            }
        }
        // Environment variables (from monomorphic top-level lets).
        let mut env_vars = Vec::new();
        for t in &self.let_vars.clone() {
            self.s.free_vars(t, &mut env_vars);
        }
        let mut generalized: Vec<u32> = Vec::new();
        for d in scc {
            let d = *d;
            let kind = self.r.def(d).kind;
            if !matches!(kind, DefKind::Fn | DefKind::ImplMethod) {
                continue;
            }
            if let Some((sc, rigid)) = self.pre_schemes.get(&d).cloned() {
                if let Ty::Fn(_, _, row) = &sc.ty {
                    self.out.fn_rows.insert(d, (**row).clone());
                }
                self.out.generic_vars.insert(d, rigid);
                continue;
            }
            let Some(mono) = self.mono.get(&d).cloned() else { continue };
            let sig = self.sigs.get(&d).cloned();
            let mut ty = self.s.zonk(&mono);
            // Close an inferred row whose tail is not shared with the type.
            if sig.as_ref().map(|s| s.row_inferred).unwrap_or(false) {
                if let Ty::Fn(p, r, row) = &ty {
                    let (_, tail) = row.row_parts();
                    if let Ty::Var(v) = tail {
                        let mut others = Vec::new();
                        for x in p.iter().chain(std::iter::once(&**r)) {
                            self.s.free_vars(x, &mut others);
                        }
                        if !others.contains(&v) && !env_vars.contains(&v) {
                            self.s.bind_var(v, Ty::RowEmpty);
                            ty = self.s.zonk(&mono);
                        }
                    }
                }
            }
            let mut fv = Vec::new();
            self.s.free_vars(&ty, &mut fv);
            fv.retain(|v| !env_vars.contains(v));
            // Bounds from residual constraints on these variables.
            let mut bounds = Vec::new();
            for w in &self.wanted {
                let wt = self.s.zonk(&w.ty);
                if let Ty::Var(v) = wt {
                    if fv.contains(&v) && !bounds.iter().any(|(t, b): &(TraitId, Ty)| *t == w.tr && *b == Ty::Var(v)) {
                        bounds.push((w.tr, Ty::Var(v)));
                    }
                }
            }
            let map = |t: &Ty| -> Option<Ty> {
                if let Ty::Var(v) = t {
                    fv.iter().position(|x| x == v).map(|i| Ty::Gen(i as u32))
                } else {
                    None
                }
            };
            let kinds: Vec<Kind> = fv.iter().map(|v| self.s.var_kind(*v)).collect();
            let mut pr = TyPrinter::new(self.r, &self.s);
            let names: Vec<String> = fv.iter().map(|v| pr.ty(&Ty::Var(*v))).collect();
            let sc = Scheme {
                kinds,
                names,
                bounds: bounds.iter().map(|(t, b)| (*t, b.map_vars(&mut map.clone()))).collect(),
                preds: vec![],
                ty: ty.map_vars(&mut map.clone()),
            };
            if let Ty::Fn(_, _, row) = &sc.ty {
                self.out.fn_rows.insert(d, (**row).clone());
            }
            self.out.schemes.insert(d, sc);
            self.out.generic_vars.insert(d, fv.iter().map(|v| Ty::Var(*v)).collect());
            generalized.extend(fv);
        }
        // Remaining constraints: keep those on generalized or environment vars.
        let keep_vars: Vec<u32> = generalized.iter().chain(env_vars.iter()).copied().collect();
        let generalized_only = generalized.clone();
        self.default_residual(&|t| matches!(t, Ty::Var(v) if keep_vars.contains(v)));
        let s = &self.s;
        self.wanted.retain(|w| !matches!(s.shallow(&w.ty), Ty::Var(v) if generalized_only.contains(&v)));
        // Constraints on generalized variables are now scheme bounds.
        let holes = std::mem::take(&mut self.holes);
        for h in holes {
            self.hole_goal(h);
        }
        for d in scc {
            self.mono.remove(d);
        }
    }

    fn fields_of(&self, c: CtorId, args: &[Ty]) -> Vec<Ty> {
        match self.out.ctor_schemes[c.index()].ty.instantiate(args) {
            Ty::Fn(f, _, _) => f,
            _ => vec![],
        }
    }

    fn check_pending(&mut self) {
        // A1: a statement's value must be `()` (or never produced). Values
        // are immutable, so a dropped result is usually a lost update.
        for (t, span, source) in std::mem::take(&mut self.unused) {
            let t = self.s.zonk(&t);
            if matches!(t, Ty::Error | Ty::Var(_) | Ty::Con(TyCon::Never, _)) || t == Ty::unit() {
                continue;
            }
            self.source = source;
            let msg = format!("This statement produces a value of type `{}` that is never used.", self.show(&t));
            self.error("E_UNUSED_VALUE", span, msg).hint = Some("Use `let _ = ...` to explicitly discard this value, or assign it back (Ker values are immutable).".into());
        }
        let matches = std::mem::take(&mut self.matches);
        let irref = std::mem::take(&mut self.irrefutable);
        let out_ctor: Vec<Scheme> = self.out.ctor_schemes.clone();
        let fields_fn = move |c: CtorId, args: &[Ty]| -> Vec<Ty> {
            match out_ctor[c.index()].ty.instantiate(args) {
                Ty::Fn(f, _, _) => f,
                _ => vec![],
            }
        };
        let _ = Self::fields_of;
        for m in &matches {
            self.source = m.source;
            let arms: Vec<(&Pat, bool)> = m.arms.iter().map(|a| (&a.pat, a.guard.is_some())).collect();
            let report = {
                let ck = exhaust::Checker { r: self.r, s: &self.s, fields_of: &fields_fn };
                ck.check(&m.scrut, &arms)
            };
            if let Some(w) = &report.missing {
                let msg = format!("This `match` doesn't cover every possible value. For example, `{}` isn't handled.", w);
                let mut d = Diagnostic::error("E_NONEXHAUSTIVE", m.source, m.span, msg);
                d.witness = Some(w.clone());
                d.hint = Some(format!("Add an arm for `{}` (or a catch-all `_ => ...`).", w));
                if let Some(last) = m.arms.last() {
                    if let Some(rp) = self.arm_insert_repair(m.source, last.span.end, &format!("{} => ?todo", w)) {
                        d.repairs.push(rp);
                    }
                }
                self.diags.push(d);
            }
            for i in report.redundant {
                let a = &m.arms[i];
                let mut d = Diagnostic::warning("W_REDUNDANT_ARM", m.source, a.pat.span, "This arm can never match: the arms above already cover every value it could match.");
                d.hint = Some("Remove it, or move it above the arm that covers it.".into());
                d.repairs.push(RepairEdit { description: "remove the redundant arm".into(), start: a.span.start, end: self.after_comma(m.source, a.span.end), replacement: String::new(), required_digest: String::new(), applicability: "maybe-incorrect".into() });
                self.diags.push(d);
            }
            // D2: matching on a negatively recursive type may diverge, at
            // the top of the scrutinee or in any nested constructor pattern.
            let neg = match self.s.zonk(&m.scrut) {
                Ty::Con(TyCon::Adt(tid), _) if self.out.negative_types.contains(&tid) => Some(tid),
                _ => m.arms.iter().find_map(|a| self.negative_ctor_in(&a.pat)),
            };
            if let Some(tid) = neg {
                self.d2_div(tid, m.span, &m.ambient, &m.ctx, m.div);
            }
        }
        for p in &irref {
            self.source = p.source;
            // D2 also covers destructuring in `let`, handler-clause and
            // return-clause patterns.
            if let Some(tid) = self.negative_ctor_in(p.pat) {
                self.d2_div(tid, p.pat.span, &p.ambient, &p.ctx, p.div);
            }
            let report = {
                let ck = exhaust::Checker { r: self.r, s: &self.s, fields_of: &fields_fn };
                ck.check(&p.ty, &[(p.pat, false)])
            };
            if let Some(w) = report.missing {
                let msg = format!("This pattern in a {} can fail to match: `{}` isn't covered. Use `match` for patterns that can fail.", p.what, w);
                let code = if p.what == "parameter" { "E_REFUTABLE_PARAM" } else { "E_REFUTABLE_PATTERN" };
                let d = self.error(code, p.pat.span, msg);
                d.witness = Some(w);
            }
        }
    }

    /// A constructor pattern (at any depth) that destructures a negatively
    /// recursive type.
    fn negative_ctor_in(&self, p: &Pat) -> Option<TypeId> {
        match &p.kind {
            PatKind::Ctor(_, args) => {
                if let Some(Ty::Con(TyCon::Adt(tid), _)) = self.out.pat_types.get(&p.id).map(|t| self.s.zonk(t)) {
                    if self.out.negative_types.contains(&tid) {
                        return Some(tid);
                    }
                }
                args.iter().find_map(|a| self.negative_ctor_in(a))
            }
            PatKind::As(_, inner) => self.negative_ctor_in(inner),
            PatKind::Tuple(ps) => ps.iter().find_map(|x| self.negative_ctor_in(x)),
            PatKind::Record(fs, _) => fs.iter().filter_map(|(_, x, _)| x.as_ref()).find_map(|x| self.negative_ctor_in(x)),
            PatKind::Struct(_, fs, _) => {
                if let Some(Ty::Con(TyCon::Adt(tid), _)) = self.out.pat_types.get(&p.id).map(|t| self.s.zonk(t)) {
                    if self.out.negative_types.contains(&tid) {
                        return Some(tid);
                    }
                }
                fs.iter().filter_map(|(_, x, _)| x.as_ref()).find_map(|x| self.negative_ctor_in(x))
            }
            _ => None,
        }
    }

    /// Require `Div` for destructuring the negatively recursive type `tid`,
    /// in the effect context where the pattern was checked.
    fn d2_div(&mut self, tid: TypeId, span: Span, ambient: &Ty, ctx: &Option<EffCtx>, div: DivCtx) {
        let saved_amb = std::mem::replace(&mut self.ambient, ambient.clone());
        let saved_ctx = std::mem::take(&mut self.ctx);
        let saved_div = self.div_ctx();
        self.set_div_ctx(div);
        self.ctx.extend(ctx.iter().cloned());
        let name = self.r.ty(tid).name.clone();
        let msg = format!("Matching on `{}` may not terminate: `{}` contains a function that can take a `{}` (a negatively recursive type).", name, name, name);
        self.require_div(&msg, span, "drop `total` from `total fn` (or allow `Diverge` in the enclosing function's effects)");
        self.set_div_ctx(saved_div);
        self.ctx = saved_ctx;
        self.ambient = saved_amb;
    }

    fn div_ctx(&self) -> DivCtx {
        DivCtx { def: self.def, infer: self.div_infer, total: self.total, total_kw: self.total_kw }
    }

    fn set_div_ctx(&mut self, d: DivCtx) {
        self.def = d.def;
        self.div_infer = d.infer;
        self.total = d.total;
        self.total_kw = d.total_kw;
    }

    fn after_comma(&self, source: SourceId, end: usize) -> usize {
        SOURCE_TEXT.with(|t| {
            let t = t.borrow();
            let Some(text) = t.get(&source) else { return end };
            let rest = &text[end.min(text.len())..];
            let trimmed = rest.trim_start_matches([' ', '\t']);
            if trimmed.starts_with(',') {
                end + (rest.len() - trimmed.len()) + 1
            } else {
                end
            }
        })
    }

    fn arm_insert_repair(&self, source: SourceId, last_end: usize, text: &str) -> Option<RepairEdit> {
        SOURCE_TEXT.with(|t| {
            let t = t.borrow();
            let src = t.get(&source)?;
            let line_start = src[..last_end.min(src.len())].rfind('\n').map(|i| i + 1).unwrap_or(0);
            let indent: String = src[line_start..].chars().take_while(|c| *c == ' ' || *c == '\t').collect();
            let rest = &src[last_end.min(src.len())..];
            let trimmed = rest.trim_start_matches([' ', '\t']);
            let (at, replacement) = if trimmed.starts_with(',') {
                let comma = last_end + (rest.len() - trimmed.len()) + 1;
                (comma, format!("\n{}{},", indent, text))
            } else {
                (last_end, format!(",\n{}{},", indent, text))
            };
            Some(RepairEdit { description: format!("add an arm for `{}`", text.trim_end_matches(" => ?todo")), start: at, end: at, replacement, required_digest: String::new(), applicability: "has-placeholders".into() })
        })
    }

    // -----------------------------------------------------------------------
    // Typed holes

    fn hole_goal(&mut self, h: HoleRec) {
        let r = self.r;
        let mut pr = TyPrinter::new(r, &self.s);
        let expected_s = pr.ty(&h.ty);
        let allowed = pr.row(&h.ambient);
        let mut scope_desc = Vec::new();
        let mut seen = HashSet::new();
        for (b, n) in h.scope.iter().rev() {
            if seen.insert(n.clone()) {
                let t = self.out.binder_types.get(b).cloned().unwrap_or(Ty::Error);
                scope_desc.push((n.clone(), *b, t));
            }
        }
        scope_desc.reverse();
        let scope_out: Vec<(String, String)> = scope_desc.iter().map(|(n, _, t)| (n.clone(), pr.ty(t))).collect();
        drop(pr);
        // Candidates: (tier, name-bonus, holes, expr, type, effects, remaining)
        let mut cands: Vec<(u32, u32, usize, String, String, Vec<String>, Vec<String>)> = Vec::new();
        let hole_lc = h.name.to_lowercase();
        for (n, _, t) in &scope_desc {
            if n == "_" || n == "resume" {
                continue;
            }
            let saved = self.s.clone();
            let t2 = self.open_row(t.clone());
            if self.s.unify(&h.ty, &t2).is_ok() {
                let shown = self.show(&h.ty);
                let bonus = if hole_lc.contains(&n.to_lowercase()) { 0 } else { 1 };
                cands.push((0, bonus, 0, n.clone(), shown, vec![], vec![]));
            }
            self.s = saved;
        }
        // Constructors and functions in scope.
        let scope = &r.scopes[h.module];
        let mut names: Vec<(&String, &ValueRef)> = scope.values.iter().collect();
        names.sort_by(|a, b| a.0.cmp(b.0));
        for (name, v) in names {
            match v {
                ValueRef::Def(d) if r.def(*d).is_std && !r.def(*d).is_pub => continue,
                ValueRef::Def(d) if Some(*d) == h.def && false => continue,
                ValueRef::Op(_) => continue,
                _ => {}
            }
            let sc = match v {
                ValueRef::Def(d) => match self.out.schemes.get(d) {
                    Some(s) => s.clone(),
                    None => match self.out.def_types.get(d) {
                        Some(t) => Scheme::mono(t.clone()),
                        None => continue,
                    },
                },
                other => match self.out.scheme_of(*other) {
                    Some(s) => s.clone(),
                    None => continue,
                },
            };
            let tier_value = 1;
            // As a value.
            let saved = self.s.clone();
            let saved_wanted = self.wanted.len();
            let ty = self.instantiate(&sc, h.span, name, true);
            let ok_value = !matches!(ty, Ty::Fn(..)) || matches!(self.s.shallow(&h.ty), Ty::Fn(..));
            if ok_value && self.s.unify(&h.ty, &ty).is_ok() && self.bounds_ok(saved_wanted) {
                let shown = self.show(&h.ty);
                cands.push((tier_value, 1, 0, name.clone(), shown, vec![], vec![]));
            }
            self.wanted.truncate(saved_wanted);
            self.s = saved;
            // As a one-step application with argument holes.
            let saved = self.s.clone();
            let ty = self.instantiate(&sc, h.span, name, true);
            if let Ty::Fn(params, ret, row) = self.s.shallow(&ty) {
                if self.s.unify(&h.ty, &ret).is_ok() && self.s.unify(&row, &h.ambient).is_ok() && self.bounds_ok(saved_wanted) {
                    let mut pr = TyPrinter::new(r, &self.s);
                    let arg_names: Vec<String> = params.iter().enumerate().map(|(i, _)| format!("?{}", arg_hole_name(r, *v, i))).collect();
                    let remaining: Vec<String> = arg_names.iter().zip(&params).map(|(n, t)| format!("{} : {}", n, pr.ty(t))).collect();
                    let effects: Vec<String> = row.row_parts().0.into_iter().map(|(l, _)| l).collect();
                    let effects: Vec<String> = self.labels_of(&row).0.into_iter().filter(|l| effects.contains(l) || true).collect();
                    let shown = pr.ty(&h.ty);
                    let qualified = match v {
                        ValueRef::Builtin(b) => match r.builtins[b.index()].module {
                            Some(m) => format!("{}::{}", m, name),
                            None => name.clone(),
                        },
                        _ => name.clone(),
                    };
                    cands.push((2, 1, params.len(), format!("{}({})", qualified, arg_names.join(", ")), shown, effects, remaining));
                }
            }
            self.wanted.truncate(saved_wanted);
            self.s = saved;
        }
        cands.sort_by(|a, b| (a.0, a.1, a.2, &a.3).cmp(&(b.0, b.1, b.2, &b.3)));
        cands.dedup_by(|a, b| a.3 == b.3);
        cands.truncate(12);
        let candidates: Vec<HoleCandidate> = cands
            .into_iter()
            .enumerate()
            .map(|(i, c)| HoleCandidate { expr: c.3, ty: c.4, required_effects: c.5, remaining_holes: c.6, rank: (i + 1) as u32 })
            .collect();
        let mut d = Diagnostic::new("H_HOLE", Severity::Warning, h.source, h.span, format!("Found the hole `?{}`: it needs a value of type `{}`.", h.name, expected_s));
        let complete: Vec<&HoleCandidate> = candidates.iter().filter(|c| c.remaining_holes.is_empty()).collect();
        if complete.len() == 1 {
            let c = complete[0];
            d.hint = Some(format!("Try `{}`.", c.expr));
            d.repairs.push(RepairEdit {
                description: format!("fill with `{}`", c.expr),
                start: h.span.start,
                end: h.span.end,
                replacement: c.expr.clone(),
                required_digest: String::new(),
                applicability: "maybe-incorrect".into(),
            });
        } else if !candidates.is_empty() {
            d.hint = Some(format!(
                "{} candidates match (top: `{}`); inspect `holes` in `ker check --json` before choosing.",
                candidates.len(),
                candidates[0].expr
            ));
        }
        self.diags.push(d);
        self.out.holes.push(HoleGoal { name: h.name, source: h.source, span: h.span, expected_type: expected_s, allowed_row: allowed, scope: scope_out, candidates });
    }

    /// Check (in the current snapshot) that constraints added since `from` are satisfiable.
    fn bounds_ok(&mut self, from: usize) -> bool {
        let new: Vec<Wanted> = self.wanted[from..].to_vec();
        for w in new {
            let t = self.s.zonk(&w.ty);
            match &t {
                Ty::Var(_) | Ty::Error => {}
                Ty::Rigid(_) => {
                    if !self.givens.iter().any(|(gt, gty)| *gt == w.tr && self.s.zonk(gty) == t) {
                        return false;
                    }
                }
                _ => {
                    if self.instance_goals(w.tr, &t).is_err() {
                        return false;
                    }
                }
            }
        }
        true
    }

    // -----------------------------------------------------------------------
    // Program completion

    fn finish_program(&mut self) {
        self.default_residual(&|_| false);
        // Zonk every recorded type (sizes memoized: no binding changes now).
        let s = &self.s;
        let mut memo = HashMap::new();
        let mut z = |t: &Ty| s.zonk_memo(t, &mut memo);
        for t in self.out.expr_types.values_mut() {
            *t = z(t);
        }
        for t in self.out.binder_types.values_mut() {
            *t = z(t);
        }
        for t in self.out.pat_types.values_mut() {
            *t = z(t);
        }
        for i in self.out.insts.values_mut() {
            i.ty = z(&i.ty);
        }
        for t in self.out.def_types.values_mut() {
            *t = z(t);
        }
        for (a, b) in self.out.with_info.values_mut() {
            *a = z(a);
            *b = z(b);
        }
        for ls in self.out.masks.values_mut().chain(self.out.dups.values_mut()) {
            for l in ls.iter_mut() {
                l.args = l.args.iter().map(&mut z).collect();
                l.instance = l.instance.as_ref().map(&mut z);
            }
        }
        for h in self.out.handlers.values_mut() {
            h.effect_args = h.effect_args.iter().map(&mut z).collect();
            h.state_ty = h.state_ty.as_ref().map(&mut z);
            h.body_ty = z(&h.body_ty);
            h.result_ty = z(&h.result_ty);
            h.outer_row = z(&h.outer_row);
        }
        // `main` must only use host effects.
        let r = self.r;
        let entry = r.entry_module();
        if let Some(ValueRef::Def(d)) = r.scopes[entry].values.get("main").copied() {
            if r.def(d).module == entry && r.def(d).kind == DefKind::Fn {
                if let Some(Ty::Fn(params, _, row)) = self.out.schemes.get(&d).map(|s| s.ty.clone()) {
                    self.source = r.def(d).source;
                    let span = r.fn_decl(d).map(|f| f.name_span).unwrap_or_default();
                    if !params.is_empty() {
                        self.error("E_MAIN_SIGNATURE", span, "`main` must take no parameters.");
                    }
                    let (labels, _) = row.row_parts();
                    let bad: Vec<String> = labels
                        .into_iter()
                        .map(|(l, _)| l)
                        .filter(|l| {
                            l != DIVERGE
                                && label_name(l) != "Throw"
                                && !r.effect_by_label(l).map(|e| r.effect(e).host).unwrap_or(false)
                        })
                        .collect();
                    if !bad.is_empty() {
                        let msg = format!("`main` performs {} but nothing handles it. Only Console (Stdout, Stderr, Stdin), FS (ReadFS, WriteFS), Clock, Rand, RuntimeStats, Throw and Div are provided by the runtime.", bad.iter().map(|b| format!("`{}`", label_name(b))).collect::<Vec<_>>().join(", "));
                        self.error("E_UNHANDLED_EFFECT", span, msg).hint = Some("Install a handler for these effects inside `main`.".into());
                    }
                }
            }
        }
    }
}

thread_local! {
    /// Source texts by id, for repair edits that need the original text.
    pub(crate) static SOURCE_TEXT: std::cell::RefCell<HashMap<SourceId, String>> = std::cell::RefCell::new(HashMap::new());
}

/// Make source text available to the checker (called by the driver).
pub fn register_sources(sources: &crate::span::SourceMap) {
    SOURCE_TEXT.with(|t| {
        let mut t = t.borrow_mut();
        t.clear();
        for f in sources.files() {
            t.insert(f.id, f.text.clone());
        }
    });
}

/// `(e)` → `e` when the outer parentheses enclose the whole text.
fn strip_parens(text: &str) -> String {
    let t = text.trim();
    if t.starts_with('(') && t.ends_with(')') {
        let inner = &t[1..t.len() - 1];
        let mut depth = 0i32;
        for c in inner.chars() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth < 0 {
                        return t.to_string();
                    }
                }
                _ => {}
            }
        }
        if depth == 0 && !inner.contains(',') {
            return inner.to_string();
        }
    }
    t.to_string()
}

/// Source text converted to Float: `2` → `2.0`, `e` → `to_float(e)`.
fn float_of(text: &str) -> String {
    if !text.is_empty() && text.chars().all(|c| c.is_ascii_digit()) {
        format!("{}.0", text)
    } else {
        format!("to_float({})", text)
    }
}

fn arg_hole_name(r: &Resolved, v: ValueRef, i: usize) -> String {
    let from_sig = |sig: &OpSig| sig.params.get(i).map(|(n, _)| n.clone());
    let name = match v {
        ValueRef::Def(d) => r.fn_decl(d).and_then(|f| f.params.get(i).map(|p| p.name.clone())),
        ValueRef::Op(o) => from_sig(&r.op(o).sig),
        ValueRef::Method(t, m) => r.trait_(t).methods.get(m as usize).and_then(from_sig),
        _ => None,
    };
    name.unwrap_or_else(|| format!("arg{}", i + 1))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Unknown variables become fresh unification variables.
    Flex,
    /// Unknown variables become rigid skolems.
    Rigid,
    /// All variables must already be in scope (schemes).
    Fixed,
}

/// Type-variable names in order of first appearance.
pub fn type_vars_of(t: &TypeExpr) -> Vec<String> {
    fn go(t: &TypeExpr, out: &mut Vec<String>) {
        match t {
            TypeExpr::Var(v, _) => {
                if !out.contains(v) {
                    out.push(v.clone());
                }
            }
            TypeExpr::Named { args, .. } => args.iter().for_each(|a| go(a, out)),
            TypeExpr::Tuple(items, _) => items.iter().for_each(|a| go(a, out)),
            TypeExpr::Infer(_) => {}
            TypeExpr::Fn { params, ret, row, .. } => {
                params.iter().for_each(|a| go(a, out));
                go(ret, out);
                if let Some(r) = row {
                    for l in &r.labels {
                        l.args.iter().for_each(|a| go(a, out));
                    }
                    if let Some(v) = &r.rest {
                        if !out.contains(v) {
                            out.push(v.clone());
                        }
                    }
                }
            }
            TypeExpr::Record { fields, rest, .. } => {
                fields.iter().for_each(|(_, a)| go(a, out));
                if let Some(v) = rest {
                    if !out.contains(v) {
                        out.push(v.clone());
                    }
                }
            }
        }
    }
    let mut out = Vec::new();
    go(t, &mut out);
    out
}

/// Bounds for [`reach`] on non-regular nesting (`T[a] = Mk(T[List[a]])`),
/// whose instantiations grow forever.
const MAX_REACH_ARG_NODES: usize = 256;
const MAX_REACH_INSTANCES: usize = 4096;

/// Visit `t` and, looking inside data types, every type its values can
/// contain: constructor fields are instantiated at the type arguments and
/// each (type, arguments) pair is expanded once (a visited set over the
/// declared types, so arbitrarily long chains are followed to the end).
/// Returns `false` when the traversal had to stop early because a nested
/// type's arguments grew without bound; callers must then assume the worst
/// (review S5: never a silent "no").
fn reach(r: &Resolved, cs: &[Scheme], t: &Ty, visit: &mut dyn FnMut(&Ty)) -> bool {
    let mut seen: HashSet<String> = HashSet::new();
    let mut work: Vec<Ty> = vec![t.clone()];
    let mut complete = true;
    while let Some(t) = work.pop() {
        visit(&t);
        match &t {
            Ty::Con(TyCon::Adt(tid), args) => {
                work.extend(args.iter().cloned());
                let size: usize = args.iter().map(ty_nodes).sum();
                if size > MAX_REACH_ARG_NODES || seen.len() >= MAX_REACH_INSTANCES {
                    complete = false;
                    continue;
                }
                if seen.insert(format!("{:?}{:?}", tid, args)) {
                    for c in &r.ty(*tid).ctors {
                        if let Ty::Fn(fields, _, _) = cs[c.index()].ty.instantiate(args) {
                            work.extend(fields);
                        }
                    }
                }
            }
            Ty::Con(_, a) | Ty::Tuple(a) => work.extend(a.iter().cloned()),
            Ty::Fn(p, ret, row) => {
                work.extend(p.iter().cloned());
                work.push((**ret).clone());
                work.push((**row).clone());
            }
            Ty::Record(row) => work.push((**row).clone()),
            Ty::RowExt(_, a, rest) => {
                work.extend(a.iter().cloned());
                work.push((**rest).clone());
            }
            _ => {}
        }
    }
    complete
}

/// Could a value of type `t` hold a function, judging by the declarations
/// alone (every data type it can reach, ignoring how arguments instantiate)?
fn may_hold_fn(r: &Resolved, cs: &[Scheme], t: &Ty) -> bool {
    let mut seen: HashSet<TypeId> = HashSet::new();
    let mut work: Vec<Ty> = vec![t.clone()];
    let mut found = false;
    while let Some(t) = work.pop() {
        t.walk(&mut |x| match x {
            Ty::Fn(..) => found = true,
            Ty::Con(TyCon::Adt(u), _) => {
                if seen.insert(*u) {
                    for c in &r.ty(*u).ctors {
                        if let Ty::Fn(fields, _, _) = &cs[c.index()].ty {
                            work.extend(fields.iter().cloned());
                        }
                    }
                }
            }
            _ => {}
        });
        if found {
            return true;
        }
    }
    false
}

/// Number of nodes in a type.
fn ty_nodes(t: &Ty) -> usize {
    let mut n = 0;
    t.walk(&mut |_| n += 1);
    n
}

/// Can a value of type `t` contain a value of the data type `tid`?
/// (Conservatively yes when the search could not be completed.)
fn mentions_adt(r: &Resolved, cs: &[Scheme], t: &Ty, tid: TypeId) -> bool {
    let mut found = false;
    let complete = reach(r, cs, t, &mut |x| {
        if matches!(x, Ty::Con(TyCon::Adt(u), _) if *u == tid) {
            found = true;
        }
    });
    found || !complete
}

// ---------------------------------------------------------------------------
// Trait dispatch edges (review S3/S9/S15)

/// The impl methods each definition reaches through trait dispatch, as
/// selected by the checked types: a method (or operator) used at a type that
/// determines its impl, plus the impls a generic callee's bounds select at
/// the use's type arguments (dictionary dispatch inside the callee), and,
/// transitively, the impls an impl's own bounds select. A use at a type that
/// is still generic is resolved by the caller's instantiation (and covered
/// at that call through the callee's bounds); in a top-level constant,
/// which has no caller, it conservatively reaches every impl of the trait.
///
/// Returns the edges per definition, the targets of each use, and an
/// `E_TRAIT_TOO_COMPLEX` error for each use whose impl selection exceeded
/// the budget (review D1; such a use conservatively reaches every impl
/// method instead of silently dropping edges).
pub fn dispatch_edges(r: &Resolved, t: &Typed) -> DispatchEdges {
    let mut edges: HashMap<DefId, std::collections::BTreeSet<DefId>> = HashMap::new();
    let mut uses: HashMap<NodeId, crate::resolve::DispatchUse> = HashMap::new();
    let mut diagnostics = Vec::new();
    for d in &r.defs {
        let mut ids: Vec<(NodeId, Span)> = Vec::new();
        collect_expr_ids(r, d.id, &mut ids);
        let is_const = d.kind == DefKind::Let;
        let mut out: std::collections::BTreeSet<DefId> = std::collections::BTreeSet::new();
        for (id, span) in ids {
            let Some(inst) = t.insts.get(&id) else { continue };
            let Target::Value(v) = inst.target else { continue };
            let ity = t.subst.zonk(&inst.ty);
            let mut all: Vec<DefId> = Vec::new();
            let mut direct = None;
            let mut too_complex = false;
            match v {
                ValueRef::Method(tr, i) => {
                    let self_ty = t.method_schemes.get(&(tr, i)).and_then(|sc| {
                        let mut m = Vec::new();
                        match_gen(&sc.ty, &ity, &mut m);
                        m.first().cloned().flatten()
                    });
                    let mname = r.trait_(tr).methods.get(i as usize).map(|m| m.name.clone()).unwrap_or_default();
                    match select_impls(r, t, tr, self_ty.as_ref(), Some(&mname), is_const, &mut all) {
                        Ok(m) => direct = m,
                        Err(TooComplex) => too_complex = true,
                    }
                }
                ValueRef::Def(g) => {
                    let Some(sc) = t.schemes.get(&g) else { continue };
                    if sc.bounds.is_empty() {
                        continue;
                    }
                    let mut m = Vec::new();
                    match_gen(&sc.ty, &ity, &mut m);
                    let args: Vec<Ty> = m.iter().map(|x| x.clone().unwrap_or(Ty::Error)).collect();
                    for (tr, b) in &sc.bounds {
                        let bty = match b {
                            Ty::Gen(k) => m.get(*k as usize).cloned().flatten(),
                            other => Some(other.instantiate(&args)),
                        };
                        if select_impls(r, t, *tr, bty.as_ref(), None, is_const, &mut all).is_err() {
                            too_complex = true;
                        }
                    }
                }
                _ => continue,
            }
            if too_complex {
                // Fail closed: the use may reach any impl method.
                all.extend(r.impls.iter().flat_map(|imp| imp.methods.iter().map(|(_, md)| *md)));
                let msg = "Working out which trait impls this use runs needs too many steps (the impls' `where` bounds keep selecting more impls), so I can't check what it may call.";
                diagnostics.push(Diagnostic::error("E_TRAIT_TOO_COMPLEX", r.source_of(d.id), span, msg).with_hint("Use the method at a smaller type, or simplify the impls' `where` bounds."));
            }
            if !all.is_empty() {
                all.sort();
                all.dedup();
                out.extend(all.iter().copied());
                uses.insert(id, crate::resolve::DispatchUse { direct, all });
            }
        }
        if !out.is_empty() {
            edges.insert(d.id, out);
        }
    }
    DispatchEdges { edges, uses, diagnostics }
}

/// The result of [`dispatch_edges`].
pub struct DispatchEdges {
    pub edges: HashMap<DefId, std::collections::BTreeSet<DefId>>,
    pub uses: HashMap<NodeId, crate::resolve::DispatchUse>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Distinct `(trait, type, method)` impl selections one use may expand
/// (review D1). Real programs need a handful; a chain of nested types needs
/// one per level.
const MAX_DISPATCH_STEPS: usize = 4096;

/// Impl selection for one use exceeded [`MAX_DISPATCH_STEPS`],
/// [`MAX_GOAL_DEPTH`] or the type size limits.
struct TooComplex;

/// Impl methods of `tr` that a use at `ty` may run: the method `only` (or
/// every method) of the selected impl, plus, transitively, everything its
/// bounds select. Returns the method `only` of the selected impl, if one is
/// selected. A visited worklist handles chains of any finite length (review
/// D1: a fixed depth cutoff silently dropped the last impl of a long chain);
/// past the budget it fails instead of returning a partial set.
fn select_impls(r: &Resolved, t: &Typed, tr: TraitId, ty: Option<&Ty>, only: Option<&str>, is_const: bool, out: &mut Vec<DefId>) -> Result<Option<DefId>, TooComplex> {
    let all_of = |imp: &ImplInfo, only: Option<&str>, out: &mut Vec<DefId>| {
        for (n, md) in &imp.methods {
            if only.is_none_or(|o| o == n) {
                out.push(*md);
            }
        }
    };
    let mut seen: HashSet<(TraitId, Ty, Option<&str>)> = HashSet::new();
    let mut work: Vec<(TraitId, Option<Ty>, Option<&str>, usize)> = vec![(tr, ty.cloned(), only, 0)];
    let mut direct = None;
    while let Some((tr, ty, only, depth)) = work.pop() {
        let is_root = depth == 0;
        let Some(ty) = ty.filter(|x| !matches!(x, Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error)) else {
            if is_const {
                // No caller decides this instance: any impl may run.
                for imp in r.impls.iter().filter(|i| i.trait_id == Some(tr)) {
                    all_of(imp, only, out);
                }
            }
            continue;
        };
        if !seen.insert((tr, ty.clone(), only)) {
            continue;
        }
        if depth > MAX_GOAL_DEPTH || seen.len() > MAX_DISPATCH_STEPS || ty.exceeds(MAX_TYPE_NODES, MAX_TYPE_DEPTH) {
            return Err(TooComplex);
        }
        let Some(Instance::Impl(imp, args)) = t.instance_for(r, tr, &ty) else { continue };
        let info = &r.impls[imp.index()];
        all_of(info, only, out);
        if is_root {
            direct = only.and_then(|o| info.methods.iter().find(|(n, _)| n == o).map(|(_, md)| *md));
        }
        if let Some(head) = t.impl_heads.get(&imp) {
            for (btr, bty) in &head.bounds {
                // The impl's methods may use any method of the bound.
                work.push((*btr, Some(bty.instantiate(&args)), None, depth + 1));
            }
        }
    }
    Ok(direct)
}

/// Ids of every expression inside definition `d` (its body, contracts and
/// local functions; for an impl method, only that method).
fn collect_expr_ids(r: &Resolved, d: DefId, out: &mut Vec<(NodeId, Span)>) {
    fn expr(e: &Expr, out: &mut Vec<(NodeId, Span)>) {
        out.push((e.id, e.span));
        crate::totality::for_each_child(e, &mut |c| match c {
            crate::totality::Child::Expr(x) => expr(x, out),
            crate::totality::Child::Block(b) => block(b, out),
        });
    }
    fn block(b: &Block, out: &mut Vec<(NodeId, Span)>) {
        for s in &b.stmts {
            match s {
                Stmt::Let { value, .. } | Stmt::Var { value, .. } => expr(value, out),
                Stmt::Assign { target, value, .. } => {
                    for seg in &target.segs {
                        if let PlaceSeg::Index(i) = seg {
                            expr(i, out);
                        }
                    }
                    expr(value, out);
                }
                Stmt::With { expr: e, .. } | Stmt::Expr(e) => expr(e, out),
                Stmt::Fn(f) => fn_decl(f, out),
            }
        }
        if let Some(t) = &b.tail {
            expr(t, out);
        }
    }
    fn fn_decl(f: &FnDecl, out: &mut Vec<(NodeId, Span)>) {
        for c in &f.contracts {
            expr(&c.expr, out);
        }
        block(&f.body, out);
    }
    match (r.def(d).kind, &r.item(d).kind) {
        (DefKind::Fn | DefKind::ImplMethod, _) => {
            if let Some(f) = r.fn_decl(d) {
                fn_decl(f, out);
            }
        }
        (DefKind::Let, ItemKind::Let(l)) => expr(&l.value, out),
        (DefKind::Test, ItemKind::Test(tt)) => block(&tt.body, out),
        (DefKind::Prop, ItemKind::Prop(p)) => block(&p.body, out),
        _ => {}
    }
}

/// The predicate of a built-in predicate trait applied to `t`.
fn builtin_pred(bp: BuiltinPred, t: Ty) -> Pred {
    match bp {
        BuiltinPred::OneShot => Pred::OneShot(t),
        BuiltinPred::ThreadSafe => Pred::ThreadSafe(t),
        BuiltinPred::Send => Pred::Send(t),
        BuiltinPred::Data => Pred::Data(t),
    }
}

/// `t` with the rigid variables `rigid` replaced by `Gen(i)`.
fn gen_rigid(t: &Ty, rigid: &[Ty]) -> Ty {
    t.map_vars(&mut |x| match x {
        Ty::Rigid(_) => rigid.iter().position(|r| r == x).map(|i| Ty::Gen(i as u32)),
        _ => None,
    })
}

/// Does `t` mention the rigid variable `v` (in types, rows or label arguments)?
fn mentions_rigid(t: &Ty, v: u32) -> bool {
    let mut found = false;
    t.walk(&mut |x| {
        if *x == Ty::Rigid(v) {
            found = true;
        }
    });
    found
}

/// Is a `fun` clause body tail-resumptive: it ends in `resume(...)` (in
/// every branch) and calls `resume` nowhere else?
fn tail_resumptive(r: &Resolved, e: &Expr) -> bool {
    let no_resume = |x: &Expr| {
        let mut found = false;
        crate::totality::visit_expr(x, &mut |y| {
            if r.resume_of.contains_key(&y.id) || matches!(r.res.get(&y.id), Some(Res::Local(LocalId(b))) if r.clause_op.contains_key(b)) {
                found = true;
            }
        });
        !found
    };
    match &e.kind {
        ExprKind::Resume(args) => args.iter().all(|a| no_resume(a)),
        ExprKind::Block(b) => {
            let mut stmts_ok = true;
            for st in &b.stmts {
                match st {
                    Stmt::Let { value, .. } | Stmt::Var { value, .. } | Stmt::Expr(value) => stmts_ok &= no_resume(value),
                    Stmt::Assign { target, value, .. } => {
                        stmts_ok &= no_resume(value);
                        for seg in &target.segs {
                            if let PlaceSeg::Index(idx) = seg {
                                stmts_ok &= no_resume(idx);
                            }
                        }
                    }
                    _ => stmts_ok = false,
                }
            }
            stmts_ok && b.tail.as_ref().is_some_and(|t| tail_resumptive(r, t))
        }
        ExprKind::If(c, t, Some(els)) => no_resume(c) && t.tail.as_ref().is_some_and(|x| tail_resumptive(r, x)) && t.stmts.is_empty() && tail_resumptive(r, els),
        ExprKind::Match(sc, arms) => no_resume(sc) && arms.iter().all(|a| a.guard.as_ref().is_none_or(|g| no_resume(g)) && tail_resumptive(r, &a.body)),
        _ => false,
    }
}
