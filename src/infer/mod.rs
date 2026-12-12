//! Bidirectional Hindley–Milner inference with effect rows, traits,
//! handlers, totality, exhaustiveness and typed holes.

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::diag::{Diagnostic, HoleGoal, RepairEdit};
use crate::exhaust;
use crate::resolve::*;
use crate::span::{SourceId, Span};
use crate::totality::{DivKey, DivReason};
use crate::types::*;

mod device;
mod effects;
mod expr;
mod ffi;
mod handle;
mod holes;
mod solve;
mod tables;
mod tyexpr;

pub use device::{DeviceKernelMode, DeviceKernelRef};
pub use solve::dispatch_edges;

use tables::builtin_pred;
use tyexpr::gen_rigid;

/// What a name or operator was resolved to, plus the type it was used at.
#[derive(Clone, Debug)]
pub struct Inst {
    pub target: Target,
    /// Instantiated type of the target at this use (for operators, the
    /// operator's function type).
    pub ty: Ty,
}

/// The constrained type argument, including when the builtin is a value.
fn float_element<'a>(b: &BuiltinFn, ty: &'a Ty) -> Option<&'a Ty> {
    if b.module != Some("tensor") || !matches!(b.name, "exp" | "log" | "sqrt" | "tanh" | "row_max_detached" | "softmax" | "layernorm" | "mean_opt") {
        return None;
    }
    let Ty::Fn(params, _, _) = ty else { return None };
    let Ty::Con(TyCon::Tensor, args) = params.first()? else { return None };
    args.first()
}

fn float_error(b: &BuiltinFn, elem: &Ty, r: &Resolved, s: &Subst) -> Option<String> {
    if matches!(elem, Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error) || crate::tensor::lang::dtype_of_ty(elem).is_some_and(|d| d.is_float()) {
        return None;
    }
    Some(format!("`tensor::{}` needs a floating-point tensor (Float, F32, BF16 or F16), but its element type is `{}`.", b.name, TyPrinter::new(r, s).ty(elem)))
}

/// Lowering also checks the final specialization, e.g. after trait dispatch.
pub(crate) fn tensor_dtype_error(b: &BuiltinFn, ty: &Ty, r: &Resolved, s: &Subst) -> Option<String> {
    float_error(b, float_element(b, ty)?, r, s)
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
    /// v1.2: the C ABI of each `extern "C"` function (only those whose
    /// signature crosses the ABI; the others have an `E_EXTERN_TYPE`).
    pub externs: HashMap<DefId, crate::ffi::ExternSig>,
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
    /// row order (one entry per label occurrence). The `u32` is the mask's
    /// `behind` count (`MaskBehind[L, k]`, Fable rc3 B1): the callee's own
    /// row has `k` occurrences of `L` in front of its tail, and only the
    /// occurrences from the tail (dynamic skip `>= k`) are lifted; `0` is a
    /// plain `Mask[L]`.
    pub masks: HashMap<NodeId, Vec<(EffectLabel, u32)>>,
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
    /// v1.1: each `device::compile` call (its callee's id) → its kernel.
    pub device_kernels: HashMap<NodeId, DeviceKernelRef>,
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


/// The result of [`dispatch_edges`].
pub struct DispatchEdges {
    pub edges: HashMap<DefId, std::collections::BTreeSet<DefId>>,
    pub uses: HashMap<NodeId, crate::resolve::DispatchUse>,
    pub diagnostics: Vec<Diagnostic>,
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


#[derive(Clone, Debug)]
pub(super) enum EffCtx {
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
pub(super) enum Origin {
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
pub(super) const MAX_GOAL_DEPTH: usize = 256;
/// ... and the most goals it expands for one constraint.
pub(super) const MAX_GOAL_STEPS: usize = 4096;

/// A polymorphic numeric literal (`3` is `from_int(3)`, `2.5` is
/// `from_float(2.5)`) awaiting its type: an `OpGoal` that is solved once the
/// definition is checked, so `3.0 * x * x - 2.0 * x + 1.0` works at `Float`
/// and at a user `Dual` alike. Unconstrained literals default to `Int`
/// (`Float` when any float literal shares the type); variables are never
/// coerced.
#[derive(Clone, Debug)]
pub(super) struct LitGoal {
    pub(super) id: NodeId,
    pub(super) ty: Ty,
    pub(super) float: bool,
    pub(super) span: Span,
    pub(super) source: SourceId,
}

#[derive(Clone, Debug)]
pub(super) struct Wanted {
    pub(super) tr: TraitId,
    pub(super) ty: Ty,
    pub(super) span: Span,
    pub(super) source: SourceId,
    pub(super) origin: Origin,
}

pub(super) struct PendingMatch<'r> {
    pub(super) arms: &'r [Arm],
    pub(super) scrut: Ty,
    pub(super) ambient: Ty,
    pub(super) ctx: Option<EffCtx>,
    pub(super) span: Span,
    pub(super) source: SourceId,
    pub(super) div: DivCtx,
}

pub(super) struct PendingIrrefutable<'r> {
    pub(super) pat: &'r Pat,
    pub(super) ty: Ty,
    pub(super) ambient: Ty,
    pub(super) ctx: Option<EffCtx>,
    pub(super) source: SourceId,
    pub(super) what: &'static str,
    pub(super) div: DivCtx,
}

/// The definition a deferred check belongs to, for hidden `Diverge`.
#[derive(Clone, Copy)]
pub(super) struct DivCtx {
    pub(super) def: Option<DefId>,
    pub(super) infer: bool,
    pub(super) total: bool,
    pub(super) total_kw: Option<Span>,
}

#[derive(Clone)]
pub(super) struct HoleRec {
    pub(super) name: String,
    pub(super) span: Span,
    pub(super) source: SourceId,
    pub(super) module: usize,
    pub(super) ty: Ty,
    pub(super) ambient: Ty,
    pub(super) scope: Vec<(NodeId, String)>,
    pub(super) def: Option<DefId>,
}

#[derive(Clone)]
pub(super) struct SigInfo {
    pub(super) params: Vec<Ty>,
    pub(super) ret: Ty,
    pub(super) row: Ty,
    pub(super) row_inferred: bool,
    pub(super) givens: Vec<(TraitId, Ty)>,
    pub(super) wanted_bounds: Vec<(TraitId, Ty, Span)>,
    /// Built-in predicates from the signature's bounds (`OneShot[e]`, ...).
    pub(super) preds: Vec<Pred>,
    pub(super) scope: HashMap<String, Ty>,
    /// Hidden `Diverge` (PLAN_V1 §1.3): may the body's divergence be
    /// inferred into the row (an unmarked private `fn`)?
    pub(super) div_infer: bool,
    /// `total fn`: D1 must prove termination.
    pub(super) total: bool,
}

/// A row-weakening obligation queued while the ambient tail was still
/// flexible (PLAN_V1 §1.2): the callee's rigid tail `tail` must end up as
/// the ambient tail; the labels in front of it at that point are masked.
#[derive(Clone)]
pub(super) struct TailGoal {
    pub(super) amb_var: u32,
    pub(super) tail: Ty,
    /// Unconsumed ambient labels (with their arguments) in front of
    /// `amb_var` at the call.
    pub(super) front: Vec<(String, Vec<Ty>)>,
    /// The callee's own labels: an ambient label identical to `k` of them
    /// sits behind those occurrences and is masked only for the callee's
    /// tail (`MaskBehind[L, k]`, Fable rc3 B1).
    pub(super) own: Vec<(String, Vec<Ty>)>,
    pub(super) call: Option<NodeId>,
    pub(super) span: Span,
    pub(super) source: SourceId,
}

/// TT-2B: an open scope of a captured `var` (the rest of its block), the
/// scoped `LocalState@x` handler it stands for: the skolem `x`, the ambient
/// row outside it, and the solver marks for the skolem escape check.
pub(super) struct VarScope {
    pub(super) name: String,
    pub(super) span: Span,
    pub(super) skolem: u32,
    pub(super) outer: Ty,
    pub(super) n0: u32,
    pub(super) trail: (bool, usize),
}

/// An unannotated handler of a parametric effect whose type arguments are
/// still open: the instances performed in its body (three-valued label
/// matching resolves them at the end of the `handle`).
pub(super) struct OpenHandler {
    pub(super) label: String,
    pub(super) args: Vec<Ty>,
    pub(super) seen: Vec<(Vec<Ty>, Span)>,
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
pub(super) struct Collector {
    pub(super) depth: usize,
    pub(super) nest: usize,
    pub(super) labels: Vec<(String, Span)>,
    /// Row tails (rigid, or still flexible) of the effects collected, each
    /// with the labels of the handlers inside the region it is under that
    /// the labels in front of it did not use up (rc2 Neon HIGH-3: a
    /// flexible tail may later resolve to labels those handlers handle).
    pub(super) tails: Vec<(Ty, Span, Vec<(String, Vec<Ty>)>)>,
}

/// A `OneShot` region's obligation on a row tail still flexible when the
/// region ended (rc2 Neon HIGH-3): checked when the definition is done, once
/// the tail has had every chance to resolve. `handled` are the labels of the
/// handlers inside the region the tail was under.
pub(super) struct OneShotTail {
    pub(super) tail: Ty,
    pub(super) handled: Vec<(String, Vec<Ty>)>,
    pub(super) span: Span,
    pub(super) source: SourceId,
    pub(super) what: String,
}


#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    /// Unknown variables become fresh unification variables.
    Flex,
    /// Unknown variables become rigid skolems.
    Rigid,
    /// All variables must already be in scope (schemes).
    Fixed,
}


/// Call `f` on every statement of `b` and of every block nested in it
/// (closures, handler clauses and local `fn` bodies included).
pub(crate) fn for_each_stmt<'a>(b: &'a Block, f: &mut dyn FnMut(&'a Stmt)) {
    for_each_stmt_from(b, 0, f)
}

/// [`for_each_stmt`] over statements `start..` of `b` and its tail.
pub(crate) fn for_each_stmt_from<'a>(b: &'a Block, start: usize, f: &mut dyn FnMut(&'a Stmt)) {
    fn expr<'a>(e: &'a Expr, f: &mut dyn FnMut(&'a Stmt)) {
        crate::totality::for_each_child(e, &mut |c| match c {
            crate::totality::Child::Expr(x) => expr(x, f),
            crate::totality::Child::Block(b) => for_each_stmt(b, f),
        });
    }
    for s in &b.stmts[start.min(b.stmts.len())..] {
        f(s);
        match s {
            Stmt::Let { value, .. } | Stmt::Var { value, .. } => expr(value, f),
            Stmt::Assign { target, value, .. } => {
                for seg in &target.segs {
                    if let PlaceSeg::Index(i) = seg {
                        expr(i, f);
                    }
                }
                expr(value, f);
            }
            Stmt::With { expr: x, .. } | Stmt::Expr(x) => expr(x, f),
            Stmt::Fn(fd) => {
                for c in &fd.contracts {
                    expr(&c.expr, f);
                }
                for_each_stmt(&fd.body, f);
            }
        }
    }
    if let Some(t) = &b.tail {
        expr(t, f);
    }
}

/// A one-word trailing comment is usually prose. Index candidates by
/// the preceding expression's end, resolve the word while its scope is
/// live, then check both types after numeric defaulting.
struct FloorDivComment<'r> {
    name: &'r str,
    span: Span,
    operands: Option<(NodeId, NodeId)>,
}

fn floor_div_comments(r: &Resolved) -> HashMap<(SourceId, usize), FloorDivComment<'_>> {
    let mut out = HashMap::new();
    SOURCE_TEXT.with(|texts| {
        let texts = texts.borrow();
        for m in &r.modules {
            let Some(src) = texts.get(&m.source) else { continue };
            for c in &m.comments {
                let Some(name) = c.text.strip_prefix("//").map(str::trim) else { continue };
                if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') || name.as_bytes()[0].is_ascii_digit() {
                    continue;
                }
                let Some(before) = src.get(..c.span.start) else { continue };
                let before = before.trim_end_matches([' ', '\t']);
                if !before.is_empty() && !before.ends_with(['\n', '}', ';']) {
                    out.insert((m.source, before.len()), FloorDivComment { name, span: c.span, operands: None });
                }
            }
        }
    });
    out
}

pub struct Infer<'r> {
    pub(super) r: &'r Resolved,
    pub(super) s: Subst,
    pub(super) out: Typed,
    pub(super) diags: Vec<Diagnostic>,
    pub(super) div: &'r HashMap<DivKey, DivReason>,
    // Per-definition state.
    pub(super) def: Option<DefId>,
    pub(super) module: usize,
    pub(super) source: SourceId,
    pub(super) ambient: Ty,
    pub(super) ctx: Vec<EffCtx>,
    pub(super) tvs: HashMap<String, Ty>,
    pub(super) givens: Vec<(TraitId, Ty)>,
    pub(super) scope: Vec<(NodeId, String)>,
    // Per-SCC state.
    pub(super) wanted: Vec<Wanted>,
    /// Numeric literals whose type is not yet known to be `Int`/`Float`,
    /// settled at the end of each definition (see [`Self::finish_literals`]).
    pub(super) lit_goals: Vec<LitGoal>,
    /// The literal (or negated literal) about to be checked as an operand
    /// of `+ - * /` or unary `-`: only there does a literal whose type is
    /// still unknown become a deferred goal (an `OpGoal`); elsewhere it is
    /// `Int`/`Float` at once, as before.
    pub(super) op_literal: Option<NodeId>,
    /// The declared effect row of the named function being checked (Twist
    /// C converts `Throw[t]` to `Throw[Error]` only into this row).
    pub(super) boundary_row: Option<Ty>,
    pub(super) matches: Vec<PendingMatch<'r>>,
    pub(super) irrefutable: Vec<PendingIrrefutable<'r>>,
    /// Expression statements, checked once their types are known: a
    /// discarded value that is not `()` is `E_UNUSED_VALUE`.
    pub(super) unused: Vec<(Ty, Span, SourceId)>,
    floor_div_comments: HashMap<(SourceId, usize), FloorDivComment<'r>>,
    pub(super) holes: Vec<HoleRec>,
    pub(super) mono: HashMap<DefId, Ty>,
    pub(super) sigs: HashMap<DefId, SigInfo>,
    pub(super) pre_schemes: HashMap<DefId, (Scheme, Vec<Ty>)>,
    pub(super) fn_has_fn: HashMap<TypeId, bool>,
    pub(super) let_vars: Vec<Ty>,
    pub(super) reported_too_large: bool,
    // v0.2a effects.
    pub(super) tail_goals: Vec<TailGoal>,
    pub(super) open_handlers: Vec<OpenHandler>,
    /// v1.1: per open `device::open` scope, the first call site (span and
    /// callee) of each effect label its body performs, so a missing effect
    /// is blamed on that call rather than on `device::open`.
    pub(super) device_sites: Vec<HashMap<String, (Span, String)>>,
    /// v1.1-final (FB-1): effect-row variables bound by call-site row
    /// subsumption, the open tail of a called function value absorbing
    /// the rest of the ambient row (`weaken`). Their labels are the
    /// caller's, not effects the value performs, so the device escape
    /// check doesn't count them (calling an outer closure inside a
    /// `device::open` scope doesn't make it a device closure).
    pub(super) callsite_rows: HashSet<u32>,
    /// Set for exactly one `use_effects_at`: the sites to blame instead.
    pub(super) effect_blame: Option<HashMap<String, (Span, String)>>,
    pub(super) collectors: Vec<Collector>,
    /// Labels (with arguments) of the handlers enclosing the current
    /// expression.
    pub(super) handled: Vec<(String, Vec<Ty>)>,
    /// Handler nesting position of the innermost `handle` being checked.
    pub(super) nest: usize,
    /// The nesting position of each clause's continuation (its `resume`
    /// binder), and of `let k = resume` aliases of it.
    pub(super) cont_pos: HashMap<NodeId, usize>,
    /// The value of each `let x = v` binder and the body of each local
    /// `fn`, for closure capture analysis (audit H3).
    pub(super) let_values: HashMap<NodeId, &'r Expr>,
    pub(super) local_fn_bodies: HashMap<NodeId, &'r Block>,
    /// TT-2B: captured `var` binder → its row `{LocalState@[a, x]}`, which
    /// every use of it adds to the enclosing function value's row.
    pub(super) var_rows: HashMap<NodeId, Ty>,
    /// The captured-`var` scopes open around the current expression.
    pub(super) var_scopes: Vec<VarScope>,
    /// Outer ambient row saved when entering `assert`, so reading a captured
    /// `var` inside `assert` still records `LocalState@x` on an enclosing closure
    /// (preventing escape!) while keeping assertions pure for all other effects.
    pub(super) assert_outer_ambient: Vec<Ty>,
    /// The `resume` binders of the clauses enclosing the current expression.
    pub(super) active_conts: Vec<NodeId>,
    /// Calls whose result type is `Never` (they fit any type, so their
    /// recorded type is not `Never`): a call-like clause may end in one.
    pub(super) diverging: HashSet<NodeId>,
    /// `x == x` / `x != x` on one pure expression (its type, the comparison's
    /// span and source, whether it was `==`): a `Float` one is linted once
    /// types are known (`W_FLOAT_SELF_CMP`).
    pub(super) self_cmps: Vec<(Ty, Span, SourceId, bool)>,
    /// Context can fix a tensor builtin's element type after its use.
    tensor_sites: Vec<(NodeId, Span, SourceId)>,
    /// Slice output shapes can be fixed by a later use.
    slice_sites: Vec<(&'r Expr, [&'r Expr; 3], SourceId)>,
    /// Quantified variable -> fresh type at a reference to a generic fn.
    /// Keep the use span for constraints that become concrete there.
    generic_uses: Vec<(Ty, Ty, Span, SourceId)>,
    /// `ThreadSafe`/`OneShot` obligations on the definition's own flexible
    /// row: checked (and the row closed) when the definition is done.
    pub(super) deferred_rows: Vec<(Pred, Span, SourceId)>,
    /// `OneShot` region obligations on still-flexible tails (rc2).
    pub(super) oneshot_tails: Vec<OneShotTail>,
    /// Built-in predicates waiting to be checked, with their use site.
    pub(super) pending_preds: Vec<(Pred, Span, SourceId)>,
    /// Built-in predicates the current definition may assume.
    pub(super) pred_givens: Vec<Pred>,
    /// Set while deferred row obligations are being closed.
    pub(super) closing_rows: bool,
    /// The current definition may infer `Diverge` into its row.
    pub(super) div_infer: bool,
    /// The current definition is `total fn`.
    pub(super) total: bool,
    /// Its `total` keyword, for the `E_NOT_TOTAL` repair.
    pub(super) total_kw: Option<Span>,
    /// Unmarked private definitions whose body needs `Diverge`.
    pub(super) needs_div: HashSet<DefId>,
    /// Wave 6A (F2): named functions whose body reaches a `trusted pure`
    /// wrapper not certified `thread_safe` (hidden `Foreign~unsync`).
    pub(super) needs_unsync: HashSet<DefId>,
    /// Restrict `Flex` type expressions to type variables already in scope
    /// (local annotations: `_` asks for inference).
    pub(super) strict_tvs: bool,
    // v0.2a surface.
    /// Return types of the enclosing functions and lambdas (innermost last).
    pub(super) ret_stack: Vec<Ty>,
    /// `where Tr[c, Item = T]`: associated-type equalities the current
    /// definition may assume.
    pub(super) assoc_givens: Vec<(TraitId, Ty, String, Ty)>,
    /// Abstract associated types of rigid variables (`c::Item`).
    pub(super) assoc_skolems: HashMap<(TraitId, u32, String), Ty>,
    /// Projection skolems minted while reading a signature (their
    /// `AssocEq` predicates join the definition's scheme).
    pub(super) proj_log: Vec<Pred>,
    /// Associated-type goals stuck on a unification variable.
    pub(super) assoc_deferred: Vec<(Pred, Span, SourceId)>,
    /// The call being collected calls a local function.
    pub(super) flex_local: bool,
    /// Trait → its associated types (own, then supertraits') in the order of
    /// their `Gen` slots (after the trait parameter) in method schemes.
    pub(super) trait_assoc: HashMap<TraitId, Vec<(String, TraitId)>>,
    /// `type Item = T` in an impl, over the impl head's `Gen` variables.
    pub(super) impl_assoc: HashMap<(ImplId, String), Ty>,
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
        floor_div_comments: floor_div_comments(r),
        holes: Vec::new(),
        mono: HashMap::new(),
        sigs: HashMap::new(),
        pre_schemes: HashMap::new(),
        fn_has_fn: HashMap::new(),
        let_vars: Vec::new(),
        reported_too_large: false,
        tail_goals: Vec::new(),
        open_handlers: Vec::new(),
        device_sites: Vec::new(),
        callsite_rows: HashSet::new(),
        effect_blame: None,
        collectors: Vec::new(),
        handled: Vec::new(),
        nest: 0,
        cont_pos: HashMap::new(),
        let_values: HashMap::new(),
        local_fn_bodies: HashMap::new(),
        var_rows: HashMap::new(),
        var_scopes: Vec::new(),
        assert_outer_ambient: Vec::new(),
        active_conts: Vec::new(),
        diverging: HashSet::new(),
        self_cmps: Vec::new(),
        tensor_sites: Vec::new(),
        slice_sites: Vec::new(),
        generic_uses: Vec::new(),
        deferred_rows: Vec::new(),
        oneshot_tails: Vec::new(),
        pending_preds: Vec::new(),
        closing_rows: false,
        pred_givens: Vec::new(),
        div_infer: false,
        total: false,
        total_kw: None,
        needs_div: HashSet::new(),
        needs_unsync: HashSet::new(),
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

    pub(super) fn error(&mut self, code: &str, span: Span, msg: impl Into<String>) -> &mut Diagnostic {
        self.diags.push(Diagnostic::error(code, self.source, span, msg));
        self.diags.last_mut().unwrap()
    }

    pub(super) fn show(&self, t: &Ty) -> String {
        TyPrinter::new(self.r, &self.s).ty(t)
    }

    pub(super) fn show_row(&self, t: &Ty) -> String {
        TyPrinter::new(self.r, &self.s).row(t)
    }

    pub(super) fn slice(&self, span: Span) -> String {
        self.r
            .modules
            .iter()
            .find(|m| m.source == self.source)
            .map(|_| ())
            .and(SOURCE_TEXT.with(|t| t.borrow().get(&self.source).map(|s| s.get(span.start..span.end).unwrap_or("").to_string())))
            .unwrap_or_default()
    }


    /// An error in module `m` (declarations may be checked while another
    /// definition is current, e.g. alias bodies expanded at a use).
    pub(super) fn error_in(&mut self, m: usize, code: &str, span: Span, msg: impl Into<String>) -> &mut Diagnostic {
        let source = self.r.modules[m].source;
        self.diags.push(Diagnostic::error(code, source, span, msg));
        self.diags.last_mut().unwrap()
    }


    // -----------------------------------------------------------------------
    // Unification with reporting

    pub(super) fn unify_at(&mut self, expected: &Ty, actual: &Ty, span: Span) -> bool {
        match self.s.unify(expected, actual) {
            Ok(()) => true,
            Err(err) => {
                self.report_mismatch(expected, actual, span, err);
                false
            }
        }
    }

    /// rc2 (Neon L3): two different skolems with one name (`n` from two
    /// `with x <- tensor::sized(...)`) print alike; label them `n#1`,
    /// `n#2` in order of appearance. `None` when no name is shared.
    fn distinct_rigid_labels(&self, expected: &Ty, actual: &Ty) -> Option<(String, String)> {
        let (ez, az) = (self.s.zonk(expected), self.s.zonk(actual));
        let mut order: Vec<u32> = Vec::new();
        for t in [&ez, &az] {
            t.walk(&mut |x| {
                if let Ty::Rigid(v) = x {
                    if !order.contains(v) {
                        order.push(*v);
                    }
                }
            });
        }
        let mut s2 = self.s.clone();
        let mut fresh: HashMap<u32, Ty> = HashMap::new();
        let mut count: HashMap<String, usize> = HashMap::new();
        for v in &order {
            let name = self.s.rigid_name(*v).to_string();
            if order.iter().filter(|w| self.s.rigid_name(**w) == name).count() < 2 {
                continue;
            }
            let k = count.entry(name.clone()).or_insert(0);
            *k += 1;
            fresh.insert(*v, s2.fresh_rigid(&format!("{}#{}", name, k), Kind::Type));
        }
        if fresh.is_empty() {
            return None;
        }
        let relabel = |t: &Ty| t.map_vars(&mut |x| if let Ty::Rigid(v) = x { fresh.get(v).cloned() } else { None });
        let mut p = TyPrinter::new(self.r, &s2);
        Some((p.ty(&relabel(&ez)), p.ty(&relabel(&az))))
    }

    pub(super) fn report_mismatch(&mut self, expected: &Ty, actual: &Ty, span: Span, err: UnifyError) {
        let mut p = TyPrinter::new(self.r, &self.s);
        let mut e = p.ty(expected);
        let mut a = p.ty(actual);
        let ed = p.desc(expected);
        let ad = p.desc(actual);
        if e == a {
            if let Some((e2, a2)) = self.distinct_rigid_labels(expected, actual) {
                (e, a) = (e2, a2);
            }
        }
        let ez = self.s.zonk_display(expected);
        let az = self.s.zonk_display(actual);
        let (code, msg) = match &err {
            UnifyError::Occurs(..) => ("E_INFINITE_TYPE", format!("This expression would need an infinite type: `{}` would have to contain itself.", a)),
            UnifyError::Arity(x, y) => ("E_ARITY", format!("I expected a function taking {} argument(s), but this one takes {}.", x, y)),
            UnifyError::MissingLabel(l, _) if l.starts_with(FIELD_PREFIX) => ("E_RECORD_FIELD", format!("The record field `{}` is missing: expected `{}`, but this is `{}`.", label_display(l), e, a)),
            // Wave 6A F2: a function value reaching a wrapper that trust.ker
            // doesn't certify `thread_safe` (hidden `Foreign~unsync`) where
            // a closed function type is expected (a thread boundary).
            UnifyError::MissingLabel(l, _) if l == FOREIGN_UNSYNC => (
                "E_FOREIGN_NOT_THREAD_SAFE",
                format!("This function calls foreign code through a `trusted pure` wrapper that trust.ker does not certify `thread_safe = true` (pure is not thread-safe), so it can't be used as `{}`: a function of that type may run on another thread (`par_map`, `isolate::run`, `task::spawn`). It is `{}`.", e, a),
            ),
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
        if code == "E_FOREIGN_NOT_THREAD_SAFE" {
            d.hint = Some("Review the C code and certify the wrapper with `thread_safe = true` in trust.ker, or call it from a named function on this thread instead.".into());
        }
        self.diags.push(d);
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

    pub(super) fn enter_def(&mut self, d: DefId) {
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
                if f.ext.is_some() {
                    self.prepare_extern(d, f);
                    return;
                }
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
                // Wave 6A F2: a certified `trusted pure` wrapper that
                // trust.ker doesn't certify `thread_safe = true` carries the
                // hidden `Foreign~unsync` label, so it never reaches another
                // thread by any route the type of a function value takes.
                if r.foreign.trusted.get(&d).is_some_and(|c| !c.thread_safe) {
                    row = Ty::RowExt(FOREIGN_UNSYNC.into(), vec![], Box::new(row));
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


    fn infer_def(&mut self, d: DefId) {
        let r = self.r;
        self.enter_def(d);
        let di = r.def(d).clone();
        self.boundary_row = None;
        match di.kind {
            DefKind::Fn | DefKind::ImplMethod => {
                let f = r.fn_decl(d).unwrap();
                if f.ext.is_some() {
                    return;
                }
                let Some(sig) = self.sigs.get(&d).cloned() else { return };
                // v1.2 Wave 6A (F3): a verified `trusted pure` wrapper's body
                // checks against its declared row. Its calls of the one
                // certified extern perform no `Foreign` (or `Diverge`) there
                // (`certified_call`); `Foreign` from anything else it runs,
                // a callback above all, is never absorbed.
                let body_row = sig.row.clone();
                if f.row.is_some() {
                    self.boundary_row = Some(body_row.clone());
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
                self.ambient = body_row;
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
                // v1.1: a test may open a device. On the deterministic
                // oracle it stays hermetic (its cache key carries the
                // accelerator ABI and pin digests); on a live device it is
                // run as an itest (`device_checks::test_device_key`).
                let mut labels: Vec<(String, Vec<Ty>)> = vec![(DIVERGE.into(), vec![]), ("DeviceOpen".into(), vec![])];
                if t.itest {
                    // v0.4-rc2 A14: an `itest` is a live integration test. It
                    // runs on the real host (under the root's `ker.caps`), is
                    // never cached, and may use the host effects.
                    // v1.2: and read the command line and the environment
                    // (`Args`, `Env`); a plain `test` or `prop` stays
                    // hermetic (`cli::with_args`, `env::with_vars`).
                    // v1.2 Wave 3: and call `extern "C"` code (`Foreign`):
                    // `ker test` then builds and runs it natively. A plain
                    // `test` reaches C only through `trusted pure` wrappers.
                    labels.extend(["Stdout", "Stderr", "Stdin", "ReadFS", "WriteFS", "Clock", "Rand", "RuntimeStats", "Sync", "Args", "Env", "Foreign"].iter().map(|l| (l.to_string(), vec![])));
                }
                self.ambient = Ty::row(labels, Ty::RowEmpty);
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
                // An effect law (v0.4 L1) returns its observations
                // `(lhs, rhs, lhs_trace, rhs_trace)`; `ker test` compares them.
                let ret = if p.law.as_ref().is_some_and(|l| l.is_effect) {
                    self.block(&p.body, None)
                } else {
                    self.block(&p.body, Some(&Ty::bool()));
                    Ty::bool()
                };
                self.resolve_tail_goals();
                self.check_pending_preds();
                self.finish_literals();
                self.out.def_types.insert(d, Ty::Fn(params, Box::new(ret), Box::new(Ty::RowEmpty)));
            }
            _ => {}
        }
    }

    /// A destructuring parameter: it must be irrefutable (`E_REFUTABLE_PARAM`).
    pub(super) fn param_pat(&mut self, pat: &'r Pat, t: &Ty) {
        self.pat(pat, t);
        if !pat.is_irrefutable_syntax() {
            self.irrefutable.push(PendingIrrefutable { pat, ty: t.clone(), ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "parameter" });
        }
    }

    pub(super) fn bind(&mut self, id: NodeId, name: &str, t: Ty) {
        self.out.binder_types.insert(id, t);
        self.scope.push((id, name.to_string()));
    }

    /// Shared by top-level and local functions: params, totality, contracts, body.
    pub(super) fn fn_body(&mut self, f: &'r FnDecl, params: &[Ty], ret: &Ty, key: DivKey) {
        let mark = self.scope.len();
        for (p, t) in f.params.iter().zip(params) {
            self.bind(p.id, &p.name, t.clone());
            if let Some(pat) = &p.pat {
                self.param_pat(pat, t);
            }
        }
        if let Some(reason) = self.div.get(&key) {
            let reason = reason.clone();
            let fix = if reason.while_loop {
                "replace the `while` loop with a `for` over a finite collection or `range(...)`, or with a recursive `total fn` that has a `decreases` measure (or drop `total` from `total fn`)"
            } else {
                "add a `decreases` clause with a measure that shrinks on every call, or drop `total` from `total fn`"
            };
            self.require_div(&reason.message, reason.span, fix);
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


    // -----------------------------------------------------------------------
    // SCC completion

    pub(super) fn finish_scc(&mut self, scc: &[DefId]) {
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
        // Wave 6A F2: hidden `Foreign~unsync` inferred for named functions
        // (public or private, `total` or not) that reach a wrapper not
        // certified `thread_safe`; one such member taints the whole
        // recursive group, like `Diverge`.
        if scc.iter().any(|d| self.needs_unsync.contains(d)) {
            let add = |t: &Ty| match t {
                Ty::Fn(p, r, row) if !t.row_parts_fn_has(FOREIGN_UNSYNC) => Ty::Fn(p.clone(), r.clone(), Box::new(Ty::RowExt(FOREIGN_UNSYNC.into(), vec![], row.clone()))),
                other => other.clone(),
            };
            for d in scc {
                if self.r.def(*d).kind != DefKind::Fn {
                    continue;
                }
                self.needs_unsync.insert(*d);
                if let Some((sc, rigid)) = self.pre_schemes.get(d).cloned() {
                    let sc2 = Scheme { ty: add(&sc.ty), ..sc };
                    self.out.schemes.insert(*d, sc2.clone());
                    self.pre_schemes.insert(*d, (sc2, rigid));
                } else if let Some(m) = self.mono.get(d).cloned() {
                    let z = self.s.zonk(&m);
                    self.mono.insert(*d, add(&z));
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
        // Law Zero: `==` is reflexive on `Float`, so `x != x` is no NaN test.
        for (t, span, source, eq) in std::mem::take(&mut self.self_cmps) {
            if !matches!(self.s.zonk(&t), Ty::Con(TyCon::Float | TyCon::F32, _)) {
                continue;
            }
            let msg = format!(
                "This compares a `Float` with itself, so it is always {}: in Ker, `==` is reflexive on `Float` (`NaN == NaN`).",
                if eq { "`true`" } else { "`false`" }
            );
            let mut d = Diagnostic::warning("W_FLOAT_SELF_CMP", source, span, msg);
            d.hint = Some("Use `float::is_nan(x)` to check for NaN (or `float::ieee_eq(x, x)` for IEEE-754 equality).".into());
            self.diags.push(d);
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


    // -----------------------------------------------------------------------
    // Program completion

    /// Follow only the quantified variable used as the element type.
    /// A wrapper can pass it to another generic wrapper, in either
    /// declaration order. Shared variables also cover aliases and
    /// higher-order uses. Stop at concrete types or an unconstrained leaf.
    fn tensor_dtype_diagnostics(&self) -> Vec<Diagnostic> {
        let mut work = Vec::new();
        for &(id, span, source) in &self.tensor_sites {
            let Some(Inst { target: Target::Value(ValueRef::Builtin(b)), ty }) = self.out.insts.get(&id) else { continue };
            if let Some(elem) = float_element(&self.r.builtins[b.index()], ty) {
                work.push((elem.clone(), *b, span, source));
            }
        }
        let mut uses = HashMap::<&Ty, Vec<_>>::new();
        if work.iter().any(|(t, ..)| matches!(t, Ty::Var(_) | Ty::Rigid(_))) {
            for (var, arg, span, source) in &self.generic_uses {
                uses.entry(var).or_default().push((arg, *span, *source));
            }
        }
        let mut seen = HashSet::new();
        let mut errors = Vec::new();
        while let Some((elem, b, span, source)) = work.pop() {
            if matches!(elem, Ty::Var(_) | Ty::Rigid(_)) {
                if seen.insert((elem.clone(), b)) {
                    if let Some(sites) = uses.get(&elem) {
                        for &(arg, span, source) in sites {
                            work.push((self.s.zonk(arg), b, span, source));
                        }
                    }
                }
            } else if let Some(msg) = float_error(&self.r.builtins[b.index()], &elem, self.r, &self.s) {
                errors.push(Diagnostic::error("E_TENSOR_DTYPE", source, span, msg));
            }
        }
        errors
    }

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
        for (&(source, _), c) in &self.floor_div_comments {
            let Some((expr, binder)) = c.operands else { continue };
            let numeric = |ty: Option<&Ty>| matches!(ty, Some(Ty::Con(con, _)) if con.is_numeric());
            if numeric(self.out.expr_types.get(&expr)) && numeric(self.out.binder_types.get(&binder)) {
                self.diags.push(crate::lexer::floor_div_warning(source, c.span, c.name));
            }
        }
        for t in self.out.pat_types.values_mut() {
            *t = z(t);
        }
        for i in self.out.insts.values_mut() {
            i.ty = z(&i.ty);
        }
        self.diags.extend(self.tensor_dtype_diagnostics());
        for &(site, args, source) in &self.slice_sites {
            if let Some(msg) = self.slice_error(site, args) {
                self.diags.push(Diagnostic::error("E_TYPE_MISMATCH", source, site.span, msg));
            }
        }
        for t in self.out.def_types.values_mut() {
            *t = z(t);
        }
        for (a, b) in self.out.with_info.values_mut() {
            *a = z(a);
            *b = z(b);
        }
        let masked = self.out.masks.values_mut().flat_map(|ls| ls.iter_mut().map(|(l, _)| l));
        for l in masked.chain(self.out.dups.values_mut().flat_map(|ls| ls.iter_mut())) {
            l.args = l.args.iter().map(&mut z).collect();
            l.instance = l.instance.as_ref().map(&mut z);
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
                                && l != FOREIGN_UNSYNC
                                && label_name(l) != "Throw"
                                && !r.effect_by_label(l).map(|e| r.effect(e).host).unwrap_or(false)
                        })
                        .collect();
                    if !bad.is_empty() {
                        let msg = format!("`main` performs {} but nothing handles it. Only Console (Stdout, Stderr, Stdin), FS (ReadFS, WriteFS), Clock, Rand, RuntimeStats, Sync, Throw and Div are provided by the runtime.", bad.iter().map(|b| format!("`{}`", label_name(b))).collect::<Vec<_>>().join(", "));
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
            TypeExpr::Infer(_) | TypeExpr::Nat(..) => {}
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

