//! Bidirectional Hindley–Milner inference with effect rows, traits,
//! handlers, totality, exhaustiveness and typed holes.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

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
pub(crate) mod payload;
mod polarity;
mod solve;
mod tensor;
mod tables;
mod tyexpr;

pub use device::{DeviceKernelMode, DeviceKernelRef};
pub use polarity::ParamFlow;
pub use solve::dispatch_edges;
pub(crate) use solve::{answer, assoc_gives, implied_traits, is_derived_answer, method_runs, on_parts, shows_with, with_supers, Answer};
pub(crate) use solve::trait_assoc_of;
pub(crate) use tables::{builtin_assoc, builtin_instance, effect_law_eq_impls, ImplIndex};
pub(crate) use tensor::tensor_dtype_error;

use payload::Step;
use tables::builtin_pred;
use tyexpr::gen_rigid;

/// What a name or operator was resolved to, plus the type it was used at.
#[derive(Clone, Debug)]
pub struct Inst {
    pub target: Target,
    /// Instantiated type of the target at this use (for operators, the
    /// operator's function type).
    pub ty: Ty,
    /// The arguments the target's scheme was instantiated with here, in
    /// scheme order: recorded for definitions, trait methods (operators and
    /// literals included) and operations, empty for anything else. Lowering
    /// specializes from these, never by matching the scheme against `ty`.
    pub args: Vec<Ty>,
}

/// Where a dot-call's parameter gets its value ([`Typed::dot_args`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ArgSource {
    /// The call's `i`th argument, counting the receiver of a function or
    /// method first (a capability operation's handle is not an argument),
    /// then the arguments of `Expr::resolved_call_parts` in order.
    Arg(usize),
    /// The callee's default, computed when the call runs, after every
    /// argument.
    Default(DefaultArg),
}

/// A call of the hidden function computing an omitted argument's default,
/// typed like a written `helper()`: `callee` keys the reference to `helper`
/// (in `insts`, with its type arguments, and kin) and `call` the call itself (its
/// effect coercions).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DefaultArg {
    pub helper: DefId,
    pub callee: NodeId,
    pub call: NodeId,
    pub span: Span,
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

/// The call an expression makes, as inference checked it, regardless of
/// spelling (`f(a)`, `r.f(a)`, `x |> f`, `x |> f(a)`, `x |> f(a, _)`,
/// `x |> r.f`, `x |> r.f()`, `x |> r.f(a)`, `x |> r.f(a, _)`).
pub struct CallInfo<'e> {
    /// The callee expression (`Field` for a dot-call; its id keys
    /// [`Typed::insts`]).
    pub head: &'e Expr,
    /// The explicit arguments in call order: the receiver first for a
    /// resolved dot-call, then [`Expr::resolved_call_parts`].
    pub args: Vec<&'e Expr>,
    /// The resolved dot-call recorded at the call's expression id, if any.
    pub dot: Option<DotCall>,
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
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Target {
    Value(ValueRef),
    /// Structural comparison `== != < <= > >=`.
    Compare(BinOp),
}

/// Identifies the AST occurrence that a recorded [`WrittenTy`] or
/// [`WrittenRow`] annotates. Keying by the annotated node or definition
/// rather than `(source, span)` keeps cloned synthetic declarations distinct
/// from the source declaration they were copied from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WrittenKey {
    /// Parameter type annotation (`Param.id`).
    Param(NodeId),
    /// Function return type annotation (`FnDecl.id`).
    FnRet(NodeId),
    /// Function effect row annotation (`FnDecl.id`).
    FnRow(NodeId),
    /// Top-level `let` type annotation (`DefId`).
    TopLet(DefId),
    /// Local `let` statement type annotation (`pat.id`).
    LocalLet(NodeId),
    /// Local `var` statement type annotation (`Stmt::Var.id`).
    LocalVar(NodeId),
    /// Ascription expression `e : T` (`Expr.id`).
    Ascribe(NodeId),
}

/// Whose `where` clause it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WhereKey {
    /// A top-level or local `fn` (`FnDecl.id`).
    Fn(NodeId),
    /// An impl's head.
    Impl(ImplId),
}

/// One bound of a `where` clause as it is written: its types with their marks.
#[derive(Clone, Debug)]
pub struct WrittenBound {
    pub tr: TraitId,
    pub ty: Ty,
    pub written: WrittenTy,
    /// Where the subject is written.
    pub span: Span,
    pub equations: Vec<WrittenEquation>,
}

/// `Name = T` in a bound, with the trait that declares `Name` (the bound's own or a supertrait).
#[derive(Clone, Debug)]
pub struct WrittenEquation {
    pub owner: TraitId,
    pub name: String,
    pub ty: Ty,
    pub written: WrittenTy,
    /// Where `T` is written.
    pub span: Span,
}

impl WrittenBound {
    pub(super) fn zonk(&mut self, z: &mut impl FnMut(&Ty) -> Ty) {
        self.ty = z(&self.ty);
        self.written.zonk(z);
        for eq in &mut self.equations {
            eq.ty = z(&eq.ty);
            eq.written.zonk(z);
        }
    }
}

/// A written type expression after alias expansion, keeping the surface marks
/// (`total`, whether an effect row was written, whether `Diverge` was written,
/// and whether an effect row has an open tail) that [`Ty`] erases.
#[derive(Clone, Debug)]
pub enum WrittenTy {
    /// A written type variable, rigid variable, or scheme `Gen(i)`.
    Var(Ty),
    /// `_`: an inferred placeholder with no written marks.
    Infer,
    /// `()` or `(T1, T2, ...)`.
    Tuple(Vec<WrittenTy>),
    /// `[total] (P1, ...) -> R [! row]`.
    Fn {
        params: Vec<WrittenTy>,
        ret: Box<WrittenTy>,
        /// Whether `total` was written on this function type.
        is_total: bool,
        /// The written effect row, if `! ...` was written.
        row: Option<WrittenRow>,
    },
    /// `{ f1: T1, ... [| r] }`.
    Record {
        fields: Vec<(String, WrittenTy)>,
        /// Tail row variable, if `| r` was written.
        rest: Option<Ty>,
    },
    /// Named type constructor (`Int`, `Array[T]`, `Job[e]`, ...).
    Con(TyCon, Vec<WrittenArg>),
    /// A type whose inner structure is opaque to surface marks (e.g. a
    /// projection `c::Item` or an error type).
    Opaque(Ty),
}

impl WrittenTy {
    pub(super) fn zonk(&mut self, z: &mut impl FnMut(&Ty) -> Ty) {
        match self {
            WrittenTy::Var(t) | WrittenTy::Opaque(t) => *t = z(t),
            WrittenTy::Infer => {}
            WrittenTy::Tuple(items) => items.iter_mut().for_each(|i| i.zonk(z)),
            WrittenTy::Fn { params, ret, row, .. } => {
                params.iter_mut().for_each(|p| p.zonk(z));
                ret.zonk(z);
                if let Some(rw) = row {
                    rw.zonk(z);
                }
            }
            WrittenTy::Record { fields, rest } => {
                fields.iter_mut().for_each(|(_, f)| f.zonk(z));
                if let Some(r) = rest {
                    *r = z(r);
                }
            }
            WrittenTy::Con(_, args) => args.iter_mut().for_each(|a| a.zonk(z)),
        }
    }
}

/// An argument to a named type constructor or effect label in a [`WrittenTy`].
#[derive(Clone, Debug)]
pub enum WrittenArg {
    Ty(WrittenTy),
    /// A row-kinded argument: the row variable written (`e` in `Job[e]`), or
    /// the variable that stands for a written `_`. Either way the row it is
    /// used in is open.
    Row(Ty),
}

impl WrittenArg {
    pub(super) fn zonk(&mut self, z: &mut impl FnMut(&Ty) -> Ty) {
        match self {
            WrittenArg::Ty(wt) => wt.zonk(z),
            WrittenArg::Row(t) => *t = z(t),
        }
    }
}

/// A written effect row after row-alias expansion.
#[derive(Clone, Debug, Default)]
pub struct WrittenRow {
    /// Written labels (excluding `Diverge`), with their written arguments.
    pub labels: Vec<(String, Vec<WrittenArg>)>,
    /// Whether `Diverge` (or `Diverge@s`) appeared in the written row, directly
    /// or through a row alias.
    pub has_diverge: bool,
    /// The written row tail variable, if the row was written open (`| e` or
    /// through an open row alias); `None` when closed (`! {}`, `! {FS}`).
    pub tail: Option<Ty>,
}

impl WrittenRow {
    pub(super) fn zonk(&mut self, z: &mut impl FnMut(&Ty) -> Ty) {
        for (_, args) in &mut self.labels {
            args.iter_mut().for_each(|a| a.zonk(z));
        }
        if let Some(t) = &mut self.tail {
            *t = z(t);
        }
    }
}

/// The written form of a trait method signature.
#[derive(Clone, Debug)]
pub struct WrittenMethod {
    pub params: Vec<WrittenTy>,
    pub ret: WrittenTy,
    pub row: Option<WrittenRow>,
    pub is_total: bool,
}

/// The kind of loop or non-termination site recorded during inference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoopKind {
    While,
    Recursion,
    NegativeType,
    SelfRefEffect,
    OneShotClosure,
    SccCall,
}

/// The innermost callable or check enclosing a [`LoopSite`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoopOwner {
    Def(DefId),
    Default(TraitId, u32),
    LocalFn(NodeId),
    Lambda(NodeId),
    With(NodeId),
    /// A contract clause, an `assert` or an invariant, by its expression.
    Check(NodeId),
}

/// A part of a `handle` expression, or the `handle` as a whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HandlerPart {
    /// The `handle` itself: handling an effect that can carry itself.
    Whole,
    Body,
    Clause(OpId),
    Return,
    Finally,
}

/// The innermost part of a `handle` around a place, within the same callable or check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HandlerPlace {
    /// The id of the `handle` expression.
    pub handle: NodeId,
    pub part: HandlerPart,
}

/// A loop site recorded at `require_div` / `require_div_in` before any early
/// return, with its location, kind, enclosing callable or check, enclosing
/// `handle` part, reason, and fix hint.
#[derive(Clone, Debug)]
pub struct LoopSite {
    pub source: SourceId,
    pub span: Span,
    pub kind: LoopKind,
    pub owner: Option<LoopOwner>,
    pub part: Option<HandlerPlace>,
    pub reason: String,
    pub fix: String,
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
    /// The innermost part of an enclosing `handle` within the same callable or check.
    pub within: Option<HandlerPlace>,
}

/// Everything later stages need from type checking.
#[derive(Debug, Default)]
pub struct Typed {
    pub schemes: HashMap<DefId, Scheme>,
    /// For each generic def, the variables (as they appear in recorded
    /// types) that correspond to `Gen(0..n)` of its scheme.
    pub generic_vars: HashMap<DefId, Vec<Ty>>,
    /// For each definition of an unannotated recursive group, its own
    /// variable for each group variable its scheme does not quantify but
    /// its body mentions: an unknown of the definition, settled like any
    /// other. Lowering substitutes its solution for the group variable.
    pub group_unknowns: HashMap<DefId, Vec<(u32, Ty)>>,
    /// For each trait default method `(tr, i)`, the rigid variables (as they
    /// appear in its checked body) corresponding to `Gen(0..n)` of its method
    /// scheme: the trait parameter, the associated types in `trait_assoc_of`
    /// order, then the method's own variables.
    pub default_generic_vars: HashMap<(TraitId, u32), Vec<Ty>>,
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
    /// Every name of a declared type the checker resolved, by where it is
    /// written: in a type, or as a struct literal's or pattern's name (for
    /// go-to-definition and references).
    pub type_refs: BTreeMap<(SourceId, Span), TypeRef>,
    /// v1.2: the C ABI of each `extern "C"` function (only those whose
    /// signature crosses the ABI; the others have an `E_EXTERN_TYPE`).
    pub externs: HashMap<DefId, crate::ffi::ExternSig>,
    /// Direct calls of an `extern "C"` function inside its verified
    /// `trusted pure` wrapper (`Infer::certified_call`), keyed by the callee
    /// expression id.
    pub certified_calls: HashSet<NodeId>,
    pub holes: Vec<HoleGoal>,
    pub div_reasons: HashMap<DefId, String>,
    pub ctor_schemes: Vec<Scheme>,
    pub op_schemes: Vec<Scheme>,
    pub builtin_schemes: Vec<Scheme>,
    pub method_schemes: HashMap<(TraitId, u32), Scheme>,
    pub impl_heads: HashMap<ImplId, Scheme>,
    /// Impls indexed once by trait and head type constructor, preserving `r.impls` order.
    pub(crate) impl_index: ImplIndex,
    /// `type Item = T` in an impl, over the impl head's `Gen` variables.
    pub impl_assoc: HashMap<(ImplId, String), Ty>,
    /// Specialized structural impls whose `where` bounds and predicates were
    /// verified against an exact derived walk in [`Infer::check_specialized_overrides`].
    pub checked_specialized_overrides: HashSet<ImplId>,
    pub negative_types: HashSet<TypeId>,
    /// By `TypeId`, then parameter: does a value of the type give the parameter
    /// out, take it in, or both. For a parameter of kind effect row the entry
    /// is the direction of the row itself, not of the arguments of the labels
    /// in it.
    pub param_flow: Vec<Vec<ParamFlow>>,
    /// The data types the payload walk takes at their declarations (nested
    /// ones, and those with too many instantiations), with the reason.
    pub nested_types: HashMap<TypeId, String>,
    /// The data types in a recursive group: their values have no size bound.
    pub recursive_types: HashSet<TypeId>,
    pub self_ref_effects: HashSet<EffectId>,
    /// Generalized local `fn` binder → its quantified variables (review
    /// S13). Each use instantiates them afresh.
    pub local_schemes: HashMap<NodeId, Vec<u32>>,
    /// Generalized local `fn` binder → its scheme, over the variables that
    /// `local_schemes` lists, in that order: the bounds and predicates every
    /// use must meet, written or inferred. It may name variables of the
    /// function around it, which `subst` settles.
    pub local_fn_schemes: HashMap<NodeId, Scheme>,
    /// Use of a generalized local `fn` (expression id) → the types its
    /// quantified variables take there (in `local_schemes` order).
    pub local_insts: HashMap<NodeId, Vec<Ty>>,
    /// The type variables an operation has of its own (`b` in
    /// `op(x: b) -> Int`), as each handler clause of it sees them: rigid
    /// variable → the operation. Only the code performing the operation
    /// knows what such a variable stands for.
    pub op_vars: HashMap<u32, OpId>,
    /// The rigid variables that an operation's own type variables stand for in one of its clauses, in the order of
    /// the operation's scheme (after the effect's parameters), keyed by the clause's `resume_id`. Every clause has
    /// an entry; it is empty where the operation has no variable of its own.
    pub clause_op_vars: HashMap<NodeId, Vec<Ty>>,
    /// The rigid variables that mark a scope, made by
    /// [`Infer::scope_var`]: a device session (`d` in `Device[d]` and
    /// `DeviceTensor[t, s, d]`), a named handler (`s` in `E@s`), a directory
    /// opened by `fs::open_read_dir` or `fs::open_write_dir`, and a captured
    /// `var`. Each stands for no value, so no run-time label keeps it.
    pub scope_vars: HashSet<u32>,
    /// Effect elaboration (PLAN_V1 §1.2): call expression (for `with f(args);
    /// rest`, the `with` call expression) → per-effect-family symbolic row
    /// coercions mapping each callee prefix occurrence and tail to its exact
    /// ambient row position (handling masks, contractions, and reorderings
    /// uniformly after monomorphization).
    pub coercions: HashMap<NodeId, Vec<RowCoercion>>,
    /// Fable Twist B: what crosses each `with` continuation (keyed by the
    /// `with` call expression id). Absent: nothing crosses (pure fast path).
    pub with_crossings: HashMap<NodeId, WithCrossing>,
    /// Handlers with a `state` (a clause-scoped `var`; `resume(v)` takes
    /// only the result), keyed by the `handle` expression id.
    pub state_var_handlers: HashSet<NodeId>,
    /// Fable Twist C: call expression → error types `t` of `Throw[t]`
    /// labels converted to the boundary `Throw[Error]` through `ToError[t]`.
    pub throw_conversions: HashMap<NodeId, Vec<Ty>>,
    /// Fable Twist C witnesses: for each definition whose boundary row has
    /// `Throw[Error]`, the exact error types `t` (in first-use order, no
    /// repeats) its body converts through `ToError[t]`. Recorded for
    /// inspection; lowering reads [`Self::throw_conversions`].
    pub throw_witnesses: HashMap<DefId, Vec<Ty>>,
    /// Receiver dot-calls `x.f(args)` (call expression id) that are not
    /// field reads.
    pub dot_calls: HashMap<NodeId, DotCall>,
    /// A dot-call that names arguments or omits defaulted ones (call
    /// expression id; for `with`, the `with` call) → where each parameter
    /// gets its value, in parameter order. A `with` continuation, always
    /// the last parameter, is not listed.
    pub dot_args: HashMap<NodeId, Vec<ArgSource>>,
    /// Each definition's dot-call default arguments.
    pub default_args: HashMap<DefId, Vec<DefaultArg>>,
    pub invariants: Vec<InvariantInfo>,
    /// The type arguments each type's invariants were checked at, one for
    /// each of its parameters.
    pub invariant_vars: HashMap<TypeId, Vec<Ty>>,
    /// An assignment to a field makes a new value of the type that has the
    /// field, and of every type around it on the way to the variable. The
    /// assignment's target ([`crate::ast::Place::id`]) → those types,
    /// outermost first.
    pub rebuilt: HashMap<NodeId, Vec<TypeId>>,
    /// `for` loops (expression id) → the element type.
    pub for_items: HashMap<NodeId, Ty>,
    /// The reads of a part of a value: a field of a struct, record or tuple,
    /// and an index read through a built-in `Index` instance. What a `for`
    /// loop binds is what its `Iterable` and `Iterator` impls hand back
    /// (`totality::for_impls`).
    pub part_reads: HashSet<NodeId>,
    /// Each use's trait proofs that can run user code.
    pub proofs: HashMap<(NodeId, UseAt), SiteProof>,
    /// What an impl's inherited trait default method needs at that impl:
    /// the goals of its body that the trait's own head proved there,
    /// proved again for the impl, under its bounds.
    pub inherited: HashMap<(ImplId, u32), Vec<ProofStep>>,
    /// Each definition's dot-call callees, as inference chose them.
    pub dot_callees: HashMap<DefId, std::collections::BTreeSet<DefId>>,
    /// v1.1: each `device::compile` call (its callee's id) → its kernel.
    pub device_kernels: HashMap<NodeId, DeviceKernelRef>,
    /// Sites where `Ty::Error` was produced outside the tables scanned by
    /// `first_error_type` (e.g. unused aliases or impl associated types).
    pub error_type_sites: Vec<(SourceId, Span, String)>,
    /// Per property: the `std` collection types (`Set`, `Dict`,
    /// `SortedDict`) inside its inputs, which `ker test` builds with their
    /// `from_array`. The checker required `Ord` of each key type.
    pub prop_collections: HashMap<DefId, Vec<Ty>>,
    /// Property definition → the types with an invariant inside its inputs:
    /// `ker test` generates only values that keep it.
    pub prop_invariants: HashMap<DefId, Vec<Ty>>,
    /// The types that goals were unknown in when an instance proved them
    /// (`a` in `T[Array[a]]`, by `impl T[Array[b]]`), except the variables
    /// that schemes quantify. One still unknown when checking is over selects
    /// no code ([`Typed::selects_nothing`]).
    pub unasked: Vec<Ty>,
    /// Root written type expressions lowered during inference, after alias
    /// expansion, keyed by the annotated AST node or definition. Nested type
    /// expressions appear inside their enclosing [`WrittenTy`] tree rather
    /// than as separate map entries.
    pub written_types: HashMap<WrittenKey, WrittenTy>,
    /// Root written effect rows lowered during inference on function
    /// declarations, after row-alias expansion, keyed by [`WrittenKey::FnRow`].
    /// Effect rows on nested function types appear inside their enclosing
    /// [`WrittenTy`] tree.
    pub written_rows: HashMap<WrittenKey, WrittenRow>,
    /// Written field types for each constructor (`CtorId` order, over `Gen`).
    pub written_ctors: Vec<Vec<WrittenTy>>,
    /// Written parameter and return types for each operation (`OpId` order, over `Gen`).
    pub written_ops: Vec<(Vec<WrittenTy>, WrittenTy)>,
    /// Written signature for each built-in (`BuiltinId` order, over `Gen`).
    pub written_builtins: Vec<WrittenTy>,
    /// Written signature for each trait method (`(TraitId, index)`, over `Gen`).
    pub written_methods: HashMap<(TraitId, u32), WrittenMethod>,
    /// Written type for each impl head (`ImplId`, over `Gen`).
    pub written_impl_heads: HashMap<ImplId, WrittenTy>,
    /// Written associated type for each impl (`(ImplId, name)`, over `Gen`).
    pub written_impl_assoc: HashMap<(ImplId, String), WrittenTy>,
    /// Written `where` clauses lowered during inference, in source order. The
    /// types of a `fn` are over the definition's body variables, those of an
    /// impl over `Gen`; bounds of built-in predicate traits (`Send`, `Pure`,
    /// `Data`, `OneShot`, `ThreadSafe`) are left out. The entries are those
    /// of top-level functions, local functions and impl heads.
    pub written_where: HashMap<WhereKey, Vec<WrittenBound>>,
    /// Loop sites recorded by `require_div` and `require_div_in` during inference.
    pub loop_sites: Vec<LoopSite>,
    /// Instantiation arguments (in scheme order) for uses whose `Inst.args`
    /// stays empty: constructors, ordinary built-ins, and `ffi::close`, keyed
    /// by the use's expression node id.
    ///
    /// Specially checked built-in calls that construct scoped signatures by
    /// hand (`tensor::sized`, `tensor::refine_shape`, `tensor::window`,
    /// `fs::open_read_dir`, `fs::open_write_dir`, `device::*`, and their
    /// `with` forms) are not recorded here; the termination pass rejects them
    /// as unsupported.
    pub extra_inst_args: HashMap<NodeId, Vec<Ty>>,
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
    pub uses: HashMap<(NodeId, UseAt), crate::resolve::DispatchUse>,
}


/// Structural type equality modulo record-row and effect-row label order.
pub(crate) fn ty_eq_norm(a: &Ty, b: &Ty) -> bool {
    ty_eq_norm_counted(a, b).0
}

/// Structural type equality modulo record-row and effect-row label order,
/// returning `(equal, work)`.
///
/// `work` counts entered type-node pairs plus row work. For a pair of rows it
/// adds the longer length `L` first while reading both rows, then returns at
/// once without the sort formula when the two lengths differ or the tails are
/// unequal. Once both tests pass on non-empty rows, it adds
/// `2 * L * ceil(log2(max(L, 2)))` for sorting both label lists, one per label
/// of the sorted walk, and one per probe inside an equal-name run.
///
/// Each label comparison compares strings and counts as one unit regardless of
/// length because every row label inside a type is bounded where it enters the
/// compiler: a record field's label is `.` and the field's name
/// (`crate::types::field_label`), with a name at most `lexer::MAX_IDENT_BYTES`;
/// an effect's label (`src/resolve/build.rs`) is an optional module path (at
/// most `driver::MAX_MODULE_PATH_BYTES`) with `::`, its name (at most
/// `lexer::MAX_IDENT_BYTES`), and at most twelve compiler-added bytes (`#` and
/// a 32-bit decimal number when two effects share a name, and `@` from
/// `crate::types::instanced_label` for a named instance); every other label is
/// a constant word of the compiler (`Diverge`, `Foreign`, `Foreign~unsync`,
/// `LocalState#var`, with `@` when instanced).
pub(crate) fn ty_eq_norm_counted(a: &Ty, b: &Ty) -> (bool, u64) {
    let mut work = 0u64;
    let eq = ty_eq_norm_in(a, b, &mut work);
    (eq, work)
}

fn ty_eq_norm_in(a: &Ty, b: &Ty, work: &mut u64) -> bool {
    *work = work.saturating_add(1);
    match (a, b) {
        (Ty::RowEmpty, Ty::RowEmpty) => true,
        (Ty::Con(c1, a1), Ty::Con(c2, a2)) => {
            c1 == c2 && a1.len() == a2.len() && a1.iter().zip(a2).all(|(x, y)| ty_eq_norm_in(x, y, work))
        }
        (Ty::Tuple(a1), Ty::Tuple(a2)) => {
            a1.len() == a2.len() && a1.iter().zip(a2).all(|(x, y)| ty_eq_norm_in(x, y, work))
        }
        (Ty::Fn(p1, r1, e1), Ty::Fn(p2, r2, e2)) => {
            p1.len() == p2.len()
                && p1.iter().zip(p2).all(|(x, y)| ty_eq_norm_in(x, y, work))
                && ty_eq_norm_in(r1, r2, work)
                && row_eq_norm_in(e1, e2, work)
        }
        (Ty::Record(r1), Ty::Record(r2)) => row_eq_norm_in(r1, r2, work),
        (Ty::RowExt(..), Ty::RowEmpty | Ty::RowExt(..)) | (Ty::RowEmpty, Ty::RowExt(..)) => row_eq_norm_in(a, b, work),
        (Ty::Error, _) | (_, Ty::Error) => true,
        _ => a == b,
    }
}

/// Multiset equality on rows (label order ignored across distinct names;
/// duplicate labels counted with multiplicity and arguments compared modulo
/// row order).
///
/// The result matches an unsorted greedy scan on every input because matching
/// never pairs labels of different names. Sorting both label lists stably by
/// name keeps the written order inside each equal-name run, so duplicate
/// labels, `Ty::Error` arguments, and variables behave identically.
///
/// `work` adds the longer row length `L` first when reading both rows; if the
/// lengths differ or the tails are unequal, it returns immediately without
/// adding the sort formula. On equal non-empty lengths with equal tails, it
/// adds `2 * L * ceil(log2(max(L, 2)))`, then one per label in the sorted walk
/// and one per probe inside an equal-name run. Each string comparison on labels
/// is bounded work: record-field labels are `.` plus a name within
/// `lexer::MAX_IDENT_BYTES`, effect labels are an optional module path (within
/// `driver::MAX_MODULE_PATH_BYTES`) with `::`, name (within
/// `lexer::MAX_IDENT_BYTES`), and at most twelve bytes for `#<u32>` and `@`,
/// and internal labels are constant compiler words.
fn row_eq_norm_in(r1: &Ty, r2: &Ty, work: &mut u64) -> bool {
    let (mut l1, t1) = r1.row_parts_ref();
    let (mut l2, t2) = r2.row_parts_ref();
    let max_len = l1.len().max(l2.len()) as u64;
    *work = work.saturating_add(max_len);
    if l1.len() != l2.len() || !ty_eq_norm_in(t1, t2, work) {
        return false;
    }
    if l1.is_empty() {
        return true;
    }
    let len = l1.len() as u64;
    let ceil_log2 = u64::from(u64::BITS - (len.max(2) - 1).leading_zeros());
    *work = work.saturating_add(2u64.saturating_mul(len).saturating_mul(ceil_log2));
    if l1.windows(2).any(|w| w[0].0 > w[1].0) {
        l1.sort_by(|a, b| a.0.cmp(b.0));
    }
    if l2.windows(2).any(|w| w[0].0 > w[1].0) {
        l2.sort_by(|a, b| a.0.cmp(b.0));
    }
    let mut i = 0;
    while i < l1.len() {
        let name = l1[i].0;
        let mut end = i + 1;
        while end < l1.len() && l1[end].0 == name {
            end += 1;
        }
        let run_len = end - i;
        *work = work.saturating_add(run_len as u64);
        if l2[i..end].iter().any(|(n2, _)| *n2 != name)
            || (end < l2.len() && l2[end].0 == name)
        {
            return false;
        }
        if run_len == 1 {
            *work = work.saturating_add(1);
            let a1 = l1[i].1;
            let a2 = l2[i].1;
            if a1.len() != a2.len() || !a1.iter().zip(a2).all(|(x, y)| ty_eq_norm_in(x, y, work)) {
                return false;
            }
        } else {
            let mut used = vec![false; run_len];
            for (_, a1) in &l1[i..end] {
                let Some(pos) = l2[i..end].iter().enumerate().position(|(j, (_, a2))| {
                    *work = work.saturating_add(1);
                    !used[j]
                        && a1.len() == a2.len()
                        && a1.iter().zip(*a2).all(|(x, y)| ty_eq_norm_in(x, y, work))
                }) else {
                    return false;
                };
                used[pos] = true;
            }
        }
        i = end;
    }
    true
}

#[cfg(test)]
mod ty_eq_norm_tests {
    use super::{ty_eq_norm, ty_eq_norm_counted};
    use crate::types::{Ty, TyCon};
    use std::collections::{BTreeMap, VecDeque};

    fn row_eq_norm_plain(r1: &Ty, r2: &Ty) -> bool {
        let (l1, t1) = r1.row_parts();
        let (l2, t2) = r2.row_parts();
        if l1.len() != l2.len() || !ty_eq_norm_plain(&t1, &t2) {
            return false;
        }
        let mut used = vec![false; l2.len()];
        for (n1, a1) in &l1 {
            let Some(pos) = l2.iter().enumerate().position(|(j, (n2, a2))| {
                !used[j]
                    && n1 == n2
                    && a1.len() == a2.len()
                    && a1.iter().zip(a2).all(|(x, y)| ty_eq_norm_plain(x, y))
            }) else {
                return false;
            };
            used[pos] = true;
        }
        true
    }

    fn ty_eq_norm_plain(a: &Ty, b: &Ty) -> bool {
        match (a, b) {
            (Ty::RowEmpty, Ty::RowEmpty) => true,
            (Ty::Con(c1, a1), Ty::Con(c2, a2)) => {
                c1 == c2 && a1.len() == a2.len() && a1.iter().zip(a2).all(|(x, y)| ty_eq_norm_plain(x, y))
            }
            (Ty::Tuple(a1), Ty::Tuple(a2)) => {
                a1.len() == a2.len() && a1.iter().zip(a2).all(|(x, y)| ty_eq_norm_plain(x, y))
            }
            (Ty::Fn(p1, r1, e1), Ty::Fn(p2, r2, e2)) => {
                p1.len() == p2.len()
                    && p1.iter().zip(p2).all(|(x, y)| ty_eq_norm_plain(x, y))
                    && ty_eq_norm_plain(r1, r2)
                    && row_eq_norm_plain(e1, e2)
            }
            (Ty::Record(r1), Ty::Record(r2)) => row_eq_norm_plain(r1, r2),
            (Ty::RowExt(..), Ty::RowEmpty | Ty::RowExt(..)) | (Ty::RowEmpty, Ty::RowExt(..)) => {
                row_eq_norm_plain(a, b)
            }
            (Ty::Error, _) | (_, Ty::Error) => true,
            _ => a == b,
        }
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0
        }

        fn usize(&mut self, bound: usize) -> usize {
            (self.next() >> 33) as usize % bound
        }
    }

    fn gen_arg(rng: &mut Rng, depth: usize) -> Ty {
        let choice = if depth == 0 { rng.usize(4) } else { rng.usize(6) };
        match choice {
            0 => Ty::Con(TyCon::Int, vec![]),
            1 => Ty::Con(TyCon::Bool, vec![]),
            2 => Ty::Var(rng.usize(2) as u32),
            3 => Ty::Error,
            4 => {
                let n = 1 + rng.usize(2);
                let elems = (0..n).map(|_| gen_arg(rng, depth - 1)).collect();
                Ty::Tuple(elems)
            }
            _ => {
                let p = gen_arg(rng, depth - 1);
                let r = gen_arg(rng, depth - 1);
                let e = gen_row(rng, depth - 1, 3);
                Ty::Fn(vec![p], Box::new(r), Box::new(e))
            }
        }
    }

    fn gen_row(rng: &mut Rng, depth: usize, max_labels: usize) -> Ty {
        const NAMES: [&str; 3] = ["A", "B", "C"];
        let len = rng.usize(max_labels + 1);
        let mut labels = Vec::with_capacity(len);
        for _ in 0..len {
            let name = NAMES[rng.usize(NAMES.len())].to_string();
            let arity = rng.usize(3);
            let args = (0..arity).map(|_| gen_arg(rng, depth)).collect();
            labels.push((name, args));
        }
        let tail = match rng.usize(4) {
            0 => Ty::RowEmpty,
            1 => Ty::Var(0),
            2 => Ty::Var(1),
            _ => Ty::Error,
        };
        Ty::row(labels, tail)
    }

    fn shuffle_distinct_names(ty: &Ty, rng: &mut Rng) -> Ty {
        match ty {
            Ty::Con(c, args) => Ty::Con(*c, args.iter().map(|a| shuffle_distinct_names(a, rng)).collect()),
            Ty::Tuple(args) => Ty::Tuple(args.iter().map(|a| shuffle_distinct_names(a, rng)).collect()),
            Ty::Fn(ps, r, e) => Ty::Fn(
                ps.iter().map(|p| shuffle_distinct_names(p, rng)).collect(),
                Box::new(shuffle_distinct_names(r, rng)),
                Box::new(shuffle_distinct_names(e, rng)),
            ),
            Ty::Record(r) => Ty::Record(Box::new(shuffle_distinct_names(r, rng))),
            Ty::RowExt(..) => {
                let (labels, tail) = ty.row_parts();
                let mut by_name: BTreeMap<String, VecDeque<Vec<Ty>>> = BTreeMap::new();
                let mut name_slots: Vec<String> = Vec::with_capacity(labels.len());
                for (name, args) in labels {
                    let sargs = args.iter().map(|a| shuffle_distinct_names(a, rng)).collect();
                    by_name.entry(name.clone()).or_default().push_back(sargs);
                    name_slots.push(name);
                }
                for i in (1..name_slots.len()).rev() {
                    let j = rng.usize(i + 1);
                    name_slots.swap(i, j);
                }
                let shuffled = name_slots
                    .into_iter()
                    .map(|name| {
                        let args = by_name.get_mut(&name).unwrap().pop_front().unwrap();
                        (name, args)
                    })
                    .collect();
                Ty::row(shuffled, shuffle_distinct_names(&tail, rng))
            }
            other => other.clone(),
        }
    }

    fn expected_sort_work(len: u64) -> u64 {
        if len == 0 {
            0
        } else {
            let log = u64::from(u64::BITS - (len.max(2) - 1).leading_zeros());
            2 * len * log
        }
    }

    #[test]
    fn ty_eq_norm_counted_matches_ty_eq_norm_on_small_type_pairs() {
        let row = |labels: &[(&str, Vec<Ty>)], tail: Ty| -> Ty {
            Ty::row(
                labels.iter().map(|(l, a)| ((*l).to_string(), a.clone())).collect(),
                tail,
            )
        };
        let int = Ty::Con(TyCon::Int, vec![]);
        let bool_ty = Ty::Con(TyCon::Bool, vec![]);
        let r0 = Ty::Var(0);
        let r1 = Ty::Var(1);

        let cases: Vec<(&str, Ty, Ty, bool)> = vec![
            ("equal_con", int.clone(), int.clone(), true),
            ("unequal_con", int.clone(), bool_ty.clone(), false),
            (
                "equal_tuple",
                Ty::Tuple(vec![int.clone(), bool_ty.clone()]),
                Ty::Tuple(vec![int.clone(), bool_ty.clone()]),
                true,
            ),
            (
                "unequal_tuple_order",
                Ty::Tuple(vec![int.clone(), bool_ty.clone()]),
                Ty::Tuple(vec![bool_ty.clone(), int.clone()]),
                false,
            ),
            (
                "rows_two_orders",
                row(&[("A", vec![]), ("B", vec![]), ("C", vec![])], Ty::RowEmpty),
                row(&[("C", vec![]), ("A", vec![]), ("B", vec![])], Ty::RowEmpty),
                true,
            ),
            (
                "fn_rows_two_orders",
                Ty::Fn(
                    vec![int.clone()],
                    Box::new(bool_ty.clone()),
                    Box::new(row(&[("A", vec![]), ("B", vec![])], Ty::RowEmpty)),
                ),
                Ty::Fn(
                    vec![int.clone()],
                    Box::new(bool_ty.clone()),
                    Box::new(row(&[("B", vec![]), ("A", vec![])], Ty::RowEmpty)),
                ),
                true,
            ),
            (
                "unequal_row_labels",
                row(&[("A", vec![]), ("B", vec![])], Ty::RowEmpty),
                row(&[("A", vec![]), ("C", vec![])], Ty::RowEmpty),
                false,
            ),
            (
                "unequal_row_lengths",
                row(&[("A", vec![]), ("B", vec![])], Ty::RowEmpty),
                row(&[("A", vec![])], Ty::RowEmpty),
                false,
            ),
            (
                "duplicate_labels_equal",
                row(&[("E", vec![int.clone()]), ("E", vec![bool_ty.clone()])], Ty::RowEmpty),
                row(&[("E", vec![bool_ty.clone()]), ("E", vec![int.clone()])], Ty::RowEmpty),
                true,
            ),
            (
                "duplicate_labels_same_arg",
                row(&[("E", vec![int.clone()]), ("E", vec![int.clone()])], Ty::RowEmpty),
                row(&[("E", vec![int.clone()]), ("E", vec![int.clone()])], Ty::RowEmpty),
                true,
            ),
            (
                "duplicate_labels_multiplicity_mismatch",
                row(&[("E", vec![int.clone()]), ("E", vec![int.clone()])], Ty::RowEmpty),
                row(&[("E", vec![int.clone()]), ("E", vec![bool_ty.clone()])], Ty::RowEmpty),
                false,
            ),
            (
                "duplicate_labels_error_order_preserved",
                row(&[("E", vec![Ty::Error]), ("E", vec![int.clone()])], Ty::RowEmpty),
                row(&[("E", vec![int.clone()]), ("E", vec![bool_ty.clone()])], Ty::RowEmpty),
                false,
            ),
            (
                "record_two_orders",
                Ty::Record(Box::new(row(
                    &[("f_a", vec![int.clone()]), ("f_b", vec![bool_ty.clone()])],
                    Ty::RowEmpty,
                ))),
                Ty::Record(Box::new(row(
                    &[("f_b", vec![bool_ty.clone()]), ("f_a", vec![int.clone()])],
                    Ty::RowEmpty,
                ))),
                true,
            ),
            (
                "record_field_mismatch",
                Ty::Record(Box::new(row(
                    &[("f_a", vec![int.clone()]), ("f_b", vec![bool_ty.clone()])],
                    Ty::RowEmpty,
                ))),
                Ty::Record(Box::new(row(
                    &[("f_b", vec![int.clone()]), ("f_a", vec![int.clone()])],
                    Ty::RowEmpty,
                ))),
                false,
            ),
            (
                "row_var_equal",
                row(&[("A", vec![]), ("B", vec![])], r0.clone()),
                row(&[("B", vec![]), ("A", vec![])], r0.clone()),
                true,
            ),
            (
                "row_var_unequal",
                row(&[("A", vec![])], r0.clone()),
                row(&[("A", vec![])], r1.clone()),
                false,
            ),
            ("error_left", Ty::Error, int.clone(), true),
            ("error_right", int.clone(), Ty::Error, true),
            ("error_both", Ty::Error, Ty::Error, true),
            (
                "error_row_tail",
                row(&[("A", vec![])], Ty::Error),
                row(&[("A", vec![])], Ty::RowEmpty),
                true,
            ),
        ];

        for (name, a, b, expected) in &cases {
            let plain = ty_eq_norm(a, b);
            let (counted, work) = ty_eq_norm_counted(a, b);
            assert_eq!(plain, *expected, "{name}: ty_eq_norm mismatch");
            assert_eq!(counted, plain, "{name}: ty_eq_norm_counted disagreed with ty_eq_norm");
            assert!(work >= 1, "{name}: expected positive work, got {work}");
        }

        // Exact work on distinct-name rows: 1 (outer row) + 1 (tail) + L (read)
        // + 2*L*ceil(log2(max(L, 2))) (sorts) + L (walk) + L (probes).
        let make_row = |len: usize, rev: bool| -> Ty {
            let mut labels: Vec<(String, Vec<Ty>)> =
                (0..len).map(|i| (format!("E{i:02}"), vec![])).collect();
            if rev {
                labels.reverse();
            }
            Ty::row(labels, Ty::RowEmpty)
        };
        let (eq_fwd, work_fwd) = ty_eq_norm_counted(&make_row(12, false), &make_row(12, false));
        let (eq_rev, work_rev) = ty_eq_norm_counted(&make_row(12, false), &make_row(12, true));
        assert!(eq_fwd && eq_rev);
        let expected_12 = 1 + 1 + 12 + expected_sort_work(12) + 12 + 12;
        assert_eq!(work_fwd, expected_12, "distinct 12-label row work mismatch");
        assert_eq!(work_rev, expected_12, "reversed 12-label row work mismatch");

        // Probes inside an equal-name run are counted: a 4-label same-name run
        // matched in reverse order probes 4 + 3 + 2 + 1 = 10 pairs.
        let mk_dup = |args: &[Ty]| -> Ty {
            Ty::row(
                args.iter().map(|t| ("E".to_string(), vec![t.clone()])).collect(),
                Ty::RowEmpty,
            )
        };
        let a_dup = mk_dup(&[Ty::Var(0), Ty::Var(1), Ty::Var(2), Ty::Var(3)]);
        let b_dup = mk_dup(&[Ty::Var(3), Ty::Var(2), Ty::Var(1), Ty::Var(0)]);
        let (eq_dup, work_dup) = ty_eq_norm_counted(&a_dup, &b_dup);
        assert!(eq_dup);
        // 1 (outer) + 1 (tail) + 4 (read) + 2*4*2 (sorts) + 4 (walk)
        // + 10 (probes) + 10 (arg comparisons: 4+3+2+1).
        let expected_dup = 1 + 1 + 4 + expected_sort_work(4) + 4 + 10 + 10;
        assert_eq!(work_dup, expected_dup, "same-name run probe work mismatch");
    }

    #[test]
    fn ty_eq_norm_matches_unsorted_scan_on_generated_pairs() {
        let mut rng = Rng(0x5EED_CAFE_1234_5678);
        for idx in 0..12_000 {
            let a = gen_row(&mut rng, 1, 6);
            let b = gen_row(&mut rng, 1, 6);
            for (lhs, rhs) in [(&a, &b), (&b, &a)] {
                let (got, work) = ty_eq_norm_counted(lhs, rhs);
                let expected = ty_eq_norm_plain(lhs, rhs);
                assert_eq!(got, expected, "pair {idx}: mismatch on {lhs:?} vs {rhs:?}");
                assert_eq!(ty_eq_norm(lhs, rhs), got, "pair {idx}: ty_eq_norm disagreed");
                assert!(work >= 1, "pair {idx}: expected positive work");
            }
        }
    }

    #[test]
    fn ty_eq_norm_work_is_independent_of_distinct_label_order() {
        let mut rng = Rng(0xA1B2_C3D4_E5F6_0718);
        for idx in 0..2_500 {
            let a = gen_row(&mut rng, 1, 6);
            let b = gen_row(&mut rng, 1, 6);
            let sa = shuffle_distinct_names(&a, &mut rng);
            let sb = shuffle_distinct_names(&b, &mut rng);
            let (eq_orig, work_orig) = ty_eq_norm_counted(&a, &b);
            let (eq_shuf, work_shuf) = ty_eq_norm_counted(&sa, &sb);
            assert_eq!(eq_orig, eq_shuf, "pair {idx}: result changed after distinct-name shuffle");
            assert_eq!(
                work_orig, work_shuf,
                "pair {idx}: work changed after distinct-name shuffle: orig={work_orig}, shuf={work_shuf}"
            );
        }
    }
}

/// A head that matched a type ([`match_head`]).
pub struct HeadMatch {
    /// What each of the head's parameters stands for; `None` for one that
    /// only effects mention.
    pub args: Vec<Option<Ty>>,
    /// The effect rows of the head, each with the type's row in its place.
    effects: Vec<(Ty, Ty)>,
}

/// The head matcher shared by type checking, associated-type lookup and
/// lowering: one-way matching of `head` (an impl's, or any scheme) against
/// a type. A parameter written twice must meet equal types, rows compared
/// without regard to label order. An unknown or abstract part of the type
/// matches only a parameter of the head. Effects never select an impl, so
/// effect rows are set aside: the checker solves them by unifying the whole
/// head with the type, which also says whether the impl fits
/// (`Infer::matching_impl`), and after it [`HeadMatch::with_effects`] reads
/// the solution off a finished type.
pub fn match_head(head: &Scheme, ty: &Ty) -> Option<HeadMatch> {
    let mut m = Matcher { kinds: &head.kinds, args: Vec::new(), effects: Vec::new() };
    if !m.shape(&head.ty, ty) {
        return None;
    }
    m.args.resize(head.kinds.len(), None);
    Some(HeadMatch { args: m.args, effects: m.effects })
}

impl HeadMatch {
    /// The head's arguments, those its effect rows fix included. The head
    /// is known to fit the type.
    pub fn with_effects(self, head: &Scheme) -> Vec<Option<Ty>> {
        let mut m = Matcher { kinds: &head.kinds, args: self.args, effects: self.effects };
        let mut k = 0;
        while let Some((pat, ty)) = m.effects.get(k).cloned() {
            k += 1;
            m.effect_row(&pat, &ty);
        }
        m.args
    }
}

struct Matcher<'k> {
    kinds: &'k [Kind],
    args: Vec<Option<Ty>>,
    effects: Vec<(Ty, Ty)>,
}

impl Matcher<'_> {
    fn all(&mut self, pats: &[Ty], tys: &[Ty]) -> bool {
        pats.len() == tys.len() && pats.iter().zip(tys).all(|(x, y)| self.shape(x, y))
    }

    fn shape(&mut self, pat: &Ty, ty: &Ty) -> bool {
        match (pat, ty) {
            (Ty::Gen(i), _) if self.kinds.get(*i as usize) == Some(&Kind::EffectRow) => self.set_aside(pat, ty),
            (Ty::RowExt(..) | Ty::RowEmpty, _) => self.set_aside(pat, ty),
            (Ty::Gen(i), t) => self.bind(*i, t),
            (Ty::Con(c1, a1), Ty::Con(c2, a2)) => c1 == c2 && self.all(a1, a2),
            (Ty::Tuple(a1), Ty::Tuple(a2)) => self.all(a1, a2),
            (Ty::Fn(p1, r1, e1), Ty::Fn(p2, r2, e2)) => self.all(p1, p2) && self.shape(r1, r2) && self.set_aside(e1, e2),
            (Ty::Record(r1), Ty::Record(r2)) => {
                // Records are structural: every field of the pattern must be
                // present, and a closed pattern admits no extra fields (A11:
                // `impl T[{x: Int}]` must not answer for `{y: Int}`), nor a
                // rest that may hold some (`{x: Int | r}`).
                let (l1, t1) = r1.row_parts();
                let (mut rest, t2) = r2.row_parts();
                for (l, a) in &l1 {
                    let Some(j) = rest.iter().position(|(x, _)| x == l) else { return false };
                    if !self.all(a, &rest.remove(j).1) {
                        return false;
                    }
                }
                match t1 {
                    Ty::Gen(i) => self.bind(i, &Ty::row(rest, t2)),
                    Ty::RowEmpty => rest.is_empty() && matches!(t2, Ty::RowEmpty | Ty::Error),
                    _ => true,
                }
            }
            (Ty::Error, _) | (_, Ty::Error) => true,
            (a, b) => a == b,
        }
    }

    /// Bind `Gen(i)` to `t`, or check `t` against its earlier binding.
    fn bind(&mut self, i: u32, t: &Ty) -> bool {
        let i = i as usize;
        if self.args.len() <= i {
            self.args.resize(i + 1, None);
        }
        match &self.args[i] {
            Some(prev) => ty_eq_norm(prev, t),
            None => {
                self.args[i] = Some(t.clone());
                true
            }
        }
    }

    fn set_aside(&mut self, pat: &Ty, ty: &Ty) -> bool {
        self.effects.push((pat.clone(), ty.clone()));
        true
    }

    /// Read what row `pat` binds off `ty`, which it fits: each effect takes
    /// the first occurrence it matches, as unification does, and a
    /// parameter at the end takes the others.
    fn effect_row(&mut self, pat: &Ty, ty: &Ty) {
        let (labels, tail) = pat.row_parts();
        let (mut rest, end) = ty.row_parts();
        for (l, a) in &labels {
            let found = (0..rest.len()).find(|&j| {
                let before = (self.args.clone(), self.effects.len());
                let fits = rest[j].0 == *l && self.all(a, &rest[j].1);
                if !fits {
                    self.args = before.0;
                    self.effects.truncate(before.1);
                }
                fits
            });
            if let Some(j) = found {
                rest.remove(j);
            }
        }
        if let Ty::Gen(i) = tail {
            if self.args.get(i as usize).is_none_or(|a| a.is_none()) {
                self.bind(i, &Ty::row(rest, end));
            }
        }
    }
}


#[derive(Clone, Debug)]
pub(super) enum EffCtx {
    Fn {
        name: String,
        ret_span: Option<Span>,
        ret_wrap_parens: bool,
        row: Option<RowExpr>,
        /// The boundary row into which `Throw[t]` converts to `Throw[Error]`:
        /// for a `fn` or trait default body, its written row; for an impl
        /// method, the row it writes or takes from its trait; `None` for a
        /// local `fn` or a `fn`/default body without a written row.
        boundary: Option<Ty>,
        local: bool,
        must_finish: Option<MustFinish>,
    },
    Contract(ContractKind),
    /// The condition of an `assert`, or a clause of a type: its keyword
    /// (`assert`, `invariant` or `spec invariant`). Pure and total, like
    /// contracts.
    Assert(&'static str),
    Test(String),
    Prop(String),
    Let(String),
    /// A function value: a lambda, or the rest of a block after `with`.
    /// Each has its own number, so that a mistake repeated in its body can
    /// be reported once.
    Lambda(u32),
}

#[derive(Clone, Debug)]
pub(super) enum Origin {
    BinOp { op: BinOp, expr: Span, lhs: Span, rhs: Span },
    /// A compound assignment `x op= v`.
    Compound { op: BinOp, span: Span },
    /// A use of the named item (`sort`, `Throw[Error]`), shown quoted.
    Use(String),
    /// What needs the instance, as a phrase (`string interpolation`),
    /// shown as written.
    Phrase(&'static str),
    Bound,
    /// What `ker test` needs to generate a property's input: the string
    /// names the input.
    PropInput(String),
}


/// Review D2: longest chain of impl bounds the solver follows for one
/// constraint (a structural constraint needs one level per level of type
/// nesting; source types nest at most about as deep as the parser's limit),
/// also the longest chain of impls one dispatch use selects (review D1) ...
pub(super) const MAX_GOAL_DEPTH: usize = 256;
/// ... and the most instances it selects for one constraint ([`Wanted::spent`]).
pub(crate) const MAX_GOAL_STEPS: usize = 4096;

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
    /// An integer literal's value, negated under a unary `-` (`None` when
    /// that overflows).
    pub(super) int_val: Option<i64>,
    pub(super) span: Span,
    pub(super) source: SourceId,
}

#[derive(Clone, Debug)]
pub(super) struct Wanted {
    pub(super) tr: TraitId,
    pub(super) ty: Ty,
    pub(super) span: Span,
    pub(super) source: SourceId,
    pub(super) def: Option<DefId>,
    pub(super) origin: Origin,
    /// The use this goal is proved for, when proving it can run user code
    /// there; its proof's impls become that use's dispatch.
    pub(super) site: Option<Site>,
    /// How many instances were selected for the constraint this goal comes
    /// from: the constraint's goals share the count, also those that wait
    /// for a type and are proved later.
    pub(super) spent: Rc<Cell<usize>>,
}

/// Why a use asks a trait goal: to call one of the trait's methods there,
/// or for a bound that the code it runs needs, which may call any method.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    Method(TraitId, u32),
    Dict,
}

/// The use a trait goal is proved for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Site {
    pub(super) id: NodeId,
    pub(super) at: UseAt,
    pub(super) role: Role,
    /// How the use reaches the goal.
    pub(super) reach: Reach,
    /// The trait default method whose body holds the use.
    pub(super) default: Option<(TraitId, u32)>,
}

/// A step of a trait proof that can run user code: a hand-written impl,
/// a given (a bound of the enclosing signature, or a trait default's
/// own trait), whose impl the caller chooses, or an index set whose values
/// have invariants. Each with the type of the goal as the solver saw it,
/// whose unknown parts settle later.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum By {
    /// A hand-written impl.
    Impl(ImplId, Ty),
    /// A given of the trait.
    Given(TraitId, Ty),
    /// The built-in `Ix` of an index set with enums whose type has an
    /// invariant ([`checked_index_enums`]).
    Index(Ty),
}

/// The enums in the index set `ty` whose type has an invariant, when `tr` is
/// `Ix`: code given `Ix[ty]` may list the index set, which makes their
/// values.
fn checked_index_enums(r: &Resolved, tr: TraitId, ty: &Ty) -> Vec<TypeId> {
    let ti = r.trait_(tr);
    if ti.name != "Ix" || !r.modules[ti.module].is_std() {
        return Vec::new();
    }
    let axes = if let Ty::Tuple(axes) = ty { &axes[..] } else { std::slice::from_ref(ty) };
    let checked = |t: &TypeId| crate::tensor::lang::is_ix_enum(r, *t) && crate::resolve::has_invariant(r, r.ty(*t).def);
    axes.iter().filter_map(|t| if let Ty::Con(TyCon::Adt(t), _) = t { Some(*t).filter(checked) } else { None }).collect()
}

/// How a use reaches a goal of its trait proofs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reach {
    /// The use's own goal: the impl it selects is called directly, with the
    /// use's operands.
    Root,
    /// A goal that built-in structural instances ask of the parts of the
    /// use's own goal's type, and of their parts: the impl it selects is
    /// called with parts of the use's operands, each in its operand's
    /// position (see `on_parts`).
    Parts,
    /// Any other goal the proof needs: an impl's bounds, and what they ask.
    Bound,
}

/// One step of a use's trait proofs, with the trait and role of the goal
/// it proves.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProofStep {
    /// The trait of the goal the step proves, which an impl of another
    /// trait may answer (`impl Show[T]` answers `Display[T]`): the bound a
    /// dictionary is passed for is the goal's.
    pub tr: TraitId,
    pub by: By,
    pub role: Role,
    pub reach: Reach,
}

/// The trait proofs of one use: the steps that can run user code, in the
/// definition (and trait default body) that holds it.
#[derive(Clone, Debug, Default)]
pub struct SiteProof {
    pub def: Option<DefId>,
    pub default: Option<(TraitId, u32)>,
    pub steps: Vec<ProofStep>,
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

/// Deferred D3 check for a handler of a parametric effect once its type
/// arguments are solved.
pub(super) struct PendingHandle {
    pub(super) eff: EffectId,
    pub(super) eff_args: Vec<Ty>,
    pub(super) span: Span,
    pub(super) ambient: Ty,
    pub(super) ctx: Option<EffCtx>,
    pub(super) source: SourceId,
    pub(super) div: DivCtx,
}

/// The definition a deferred check belongs to, for hidden `Diverge`.
#[derive(Clone, Copy)]
pub(super) struct DivCtx {
    pub(super) def: Option<DefId>,
    pub(super) infer: bool,
    pub(super) total: bool,
    pub(super) total_kw: Option<Span>,
    pub(super) owner: Option<LoopOwner>,
    pub(super) part: Option<HandlerPlace>,
}

/// An in-SCC reference to a private unmarked `fn` that did not yet have
/// `Diverge` when checked (e.g. a structurally recursive SCC where a peer later
/// hits a `while`, D2/D3, or diverging callee). Re-checked in `settle_group_effects`.
pub(super) struct PendingSccDivUse {
    pub(super) target: DefId,
    pub(super) expr_id: NodeId,
    pub(super) span: Span,
    pub(super) source: SourceId,
    pub(super) ambient: Ty,
    pub(super) ctx: Option<EffCtx>,
    pub(super) div: DivCtx,
    pub(super) is_call: bool,
}

/// A named function whose type can carry the hidden `Foreign~unsync`
/// label: a top-level `fn`, or a local `fn` by its node.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum UnsyncOwner {
    Def(DefId),
    Local(NodeId),
}

/// A use of a definition inside its own inference group, at the group's
/// type: its type arguments are known once the group is generalized
/// (`ask_group_uses`).
pub(super) struct GroupUse {
    pub(super) id: NodeId,
    pub(super) target: DefId,
    pub(super) caller: Option<DefId>,
    pub(super) span: Span,
    pub(super) source: SourceId,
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
    /// It must finish by its own word ([`MustFinish::Written`]).
    pub(super) total: bool,
}

/// A row-weakening obligation queued while the ambient tail was still
/// flexible (PLAN_V1 §1.2): the callee's rigid tail `tail` must end up as
/// the ambient tail; any labels later appended to `amb_var` sit behind `amb`
/// in the ambient row and are appended before recording the `RowCoercion`.
#[derive(Clone)]
pub(super) struct TailGoal {
    pub(super) amb_var: u32,
    pub(super) tail: Ty,
    /// Ambient prefix labels in front of `amb_var` at the call.
    pub(super) amb: Vec<(String, Vec<Ty>)>,
    /// Callee prefix labels and their ambient target slots in `amb`.
    pub(super) callee: Vec<((String, Vec<Ty>), CoercionTarget)>,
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
    /// The region, as a message names it (`The body of a handler with
    /// \`finally\``).
    pub(super) what: String,
    pub(super) depth: usize,
    pub(super) nest: usize,
    pub(super) labels: Vec<(String, Span)>,
    /// Row tails (rigid, or still flexible) of the effects collected, each
    /// with the labels of the handlers inside the region it is under that
    /// the labels in front of it did not use up (rc2 Neon HIGH-3: a
    /// flexible tail may later resolve to labels those handlers handle).
    pub(super) tails: Vec<(Ty, Span, Vec<(String, Vec<Ty>)>)>,
}

/// Why a flexible effect row was closed (`flexible_row_obligation`): the
/// call that needed it `OneShot` or `ThreadSafe`, the definition it is in,
/// and for a one-shot region its description (`The body of a handler with
/// \`finally\``).
#[derive(Clone)]
pub(super) struct ClosedRow {
    pub(super) span: Span,
    pub(super) source: SourceId,
    pub(super) def: Option<DefId>,
    pub(super) thread_safe: bool,
    pub(super) region: Option<String>,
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
    pub(super) givens: Vec<Pred>,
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
    /// The next id for a node inference adds (a dot-call's default argument).
    pub(super) next_node: u32,
    pub(super) out: Typed,
    pub(super) diags: Vec<Diagnostic>,
    pub(super) div: &'r HashMap<DivKey, DivReason>,
    // Per-definition state.
    pub(super) def: Option<DefId>,
    /// The trait default method whose body is being checked.
    pub(super) default_method: Option<(TraitId, u32)>,
    pub(super) module: usize,
    pub(super) source: SourceId,
    pub(super) ambient: Ty,
    pub(super) ctx: Vec<EffCtx>,
    pub(super) tvs: HashMap<String, Ty>,
    pub(super) givens: Vec<(TraitId, Ty)>,
    /// The bounds written on an enclosing definition without a complete
    /// signature or on an enclosing local `fn`. Each use proves them, so
    /// the body asks for them again and they are no givens; they say which
    /// trait's `Item` a `c::Item` in the body is.
    pub(super) written_bounds: Vec<(TraitId, Ty)>,
    pub(super) scope: Vec<(NodeId, String)>,
    // Per-SCC state.
    pub(super) wanted: Vec<Wanted>,
    /// Numeric literals whose type is not yet known to be `Int`/`Float`,
    /// settled at the end of each definition (see [`Self::finish_literals`]).
    pub(super) lit_goals: Vec<LitGoal>,
    /// The literal (or negated literal) about to be checked as an operand
    /// of an arithmetic operator, a comparison or unary `-`: only there
    /// does a literal whose type is still unknown become a deferred goal
    /// (an `OpGoal`); elsewhere it is `Int`/`Float` at once.
    pub(super) op_literal: Option<NodeId>,
    pub(super) matches: Vec<PendingMatch<'r>>,
    pub(super) irrefutable: Vec<PendingIrrefutable<'r>>,
    pub(super) pending_handles: Vec<PendingHandle>,
    /// The directions values flow in through the declarations, for D3 at
    /// the arguments a handler is installed at (set by `init_tables`).
    pub(super) flow: Option<(polarity::Polarities, polarity::Contains)>,
    pub(super) scc_div_uses: Vec<PendingSccDivUse>,
    pub(super) group_uses: Vec<GroupUse>,
    /// Per package, the packages whose impls its code sees (`package_sees`).
    pub(super) package_sees: HashMap<Option<String>, HashSet<Option<String>>>,
    pub(super) current_scc: HashSet<DefId>,
    /// Expression statements, checked once their types are known: a
    /// discarded value that is not `()` is `E_UNUSED_VALUE`.
    pub(super) unused: Vec<(Ty, Span, SourceId)>,
    floor_div_comments: HashMap<(SourceId, usize), FloorDivComment<'r>>,
    /// Index reads, with the type of the value they index:
    /// [`Typed::part_reads`] once it is known.
    pub(super) element_reads: Vec<(NodeId, Ty)>,
    pub(super) holes: Vec<HoleRec>,
    pub(super) mono: HashMap<DefId, Ty>,
    pub(super) sigs: HashMap<DefId, SigInfo>,
    pub(super) pre_schemes: HashMap<DefId, (Scheme, Vec<Ty>)>,
    pub(super) let_vars: Vec<Ty>,
    pub(super) reported_too_large: bool,
    /// Row unifications that reordered occurrences of one effect, with the
    /// site and a wrapper to suggest; refused at the end unless the final
    /// types tell the occurrences apart.
    pub(super) row_reorders: Vec<(RowReorder, Span, SourceId, String)>,
    pub(super) too_large_aliases: HashSet<AliasId>,
    pub(super) too_large_row_aliases: HashSet<RowAliasId>,
    // v0.2a effects.
    pub(super) tail_goals: Vec<TailGoal>,
    pub(super) open_handlers: Vec<OpenHandler>,
    /// v1.1: per open `device::open` scope, the first call site (span and
    /// callee) of each effect label its body performs, so a missing effect
    /// is blamed on that call rather than on `device::open`.
    pub(super) device_sites: Vec<HashMap<String, (Span, String)>>,
    /// Active scoped-effect skolems `(rigid_id, scope_n0)`: during `weaken`,
    /// an outer flexible row variable (`cv < scope_n0`) never absorbs a
    /// scoped label whose skolem was minted after `cv`.
    pub(super) active_skolems: Vec<(u32, u32)>,
    /// Set for exactly one `use_effects_at`: the sites to blame instead.
    pub(super) effect_blame: Option<HashMap<String, (Span, String)>>,
    /// Set for exactly one `use_effects_at`: the arguments of the call
    /// that fill in the callee's own effects (`map`'s function), each as
    /// a hint names it and what would make it finish.
    pub(super) row_fillers: Vec<(String, String)>,
    /// Set for exactly one `use_effects_at`, where the call is of a
    /// trait's method: what would make that method finish.
    pub(super) method_fix: Option<String>,
    pub(super) collectors: Vec<Collector>,
    /// Labels (with arguments) of the handlers enclosing the current
    /// expression.
    pub(super) handled: Vec<(String, Vec<Ty>)>,
    /// Handler nesting position of the innermost `handle` being checked.
    pub(super) nest: usize,
    /// The nesting position of each clause's continuation (its `resume`
    /// binder), and of `let k = resume` aliases of it.
    pub(super) cont_pos: HashMap<NodeId, usize>,
    /// The value of each plain `let x = v` binder and each local `fn`, so a
    /// closure argument's captures can be seen (`closure_captures`).
    pub(super) let_values: HashMap<NodeId, &'r Expr>,
    pub(super) local_fn_bodies: HashMap<NodeId, &'r FnDecl>,
    /// The recursive group's `div_infer` definitions whose body is checked
    /// against its declared row with an open tail, and that tail
    /// ([`Subst::fresh_declared_tail`]): the body's `Diverge` is inferred
    /// into it, and `settle_group_effects` reads and closes it.
    pub(super) declared_tails: Vec<(DefId, u32)>,
    /// TT-2B: captured `var` binder → its row `{LocalState@[a, x]}`, which
    /// every use of it adds to the enclosing function value's row.
    pub(super) var_rows: HashMap<NodeId, Ty>,
    /// Function values entered so far, which numbers the next one.
    pub(super) fn_values: u32,
    /// Captured `var`s already reported in a function value that may not
    /// use them, by binder and function value.
    pub(super) var_uses_reported: HashSet<(NodeId, Option<u32>)>,
    /// The captured-`var` scopes open around the current expression.
    pub(super) var_scopes: Vec<VarScope>,
    /// Outer ambient row saved when entering `assert`, so reading a captured
    /// `var` inside `assert` still records `LocalState@x` on an enclosing closure
    /// (preventing escape!) while keeping assertions pure for all other effects.
    pub(super) assert_outer_ambient: Vec<Ty>,
    /// `(scope_mark, active_conts_mark)` saved when entering `Contract`/`Assert`
    /// so mutating outer `var`s or calling outer `resume` is rejected.
    pub(super) contract_marks: Vec<(usize, usize)>,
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
    /// Each `tensor::from_array` of an array literal, with its length.
    literal_tensors: Vec<(NodeId, u64)>,
    pub(super) ffi_close_sites: Vec<(Ty, Span, SourceId)>,
    /// Interpolations with a format spec, checked once their operand's type is known.
    fmt_spec_sites: Vec<(&'r Expr, &'r str, SourceId)>,
    /// Quantified variable -> fresh type at a reference to a generic fn.
    /// Keep the use span for constraints that become concrete there.
    generic_uses: Vec<tensor::GenericUse>,
    /// `ThreadSafe`/`OneShot` obligations on the definition's own flexible
    /// row (or an unannotated same-SCC peer's row): checked (and the row
    /// closed) when the SCC is done.
    pub(super) deferred_rows: Vec<(Pred, Span, SourceId, Vec<Pred>)>,
    /// `OneShot` region obligations on still-flexible tails (rc2).
    pub(super) oneshot_tails: Vec<OneShotTail>,
    /// For messages only: row variables a `OneShot` or `ThreadSafe`
    /// obligation closed to the labels known then, with why
    /// ([`Infer::closed_row`]).
    pub(super) closed_rows: HashMap<u32, ClosedRow>,
    /// For messages only: each definition's parameters whose latent row
    /// an obligation in its body closed, by index, with why.
    pub(super) closed_params: HashMap<DefId, Vec<(usize, ClosedRow)>>,
    /// For messages only: why the row of a lambda passed at such a
    /// parameter is closed, first by the lambda's node and then, in its
    /// body, by its function value's number (`EffCtx::Lambda`).
    pub(super) closed_args: HashMap<NodeId, ClosedRow>,
    pub(super) closed_lambdas: HashMap<u32, ClosedRow>,
    /// Effects written beside `total` with `Diverge` among them
    /// (`check_total_effects`). An edit that adds to them keeps the two
    /// together, so none is offered.
    pub(super) refused_rows: Vec<(SourceId, Span)>,
    /// The entry of `closed_args` for the lambda being entered.
    pub(super) closed_arg: Option<ClosedRow>,
    /// Built-in predicates still waiting on a free unification variable
    /// (`Send`, `Data`, or explicit `OneShot`/`ThreadSafe` from a partial
    /// signature), kept across the SCC so generalization records them.
    pub(super) deferred_preds: Vec<(Pred, Span, SourceId, Option<DefId>)>,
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
    /// The first reason the current definition's body gave for possibly
    /// not terminating, anywhere in it (a closure included).
    pub(super) div_reason: Option<String>,
    /// Wave 6A (F2): named functions whose body reaches a `trusted pure`
    /// wrapper not certified `thread_safe` (hidden `Foreign~unsync`).
    pub(super) needs_unsync: HashSet<DefId>,
    /// For messages only: the wrapper a definition in `needs_unsync` or a
    /// local `fn` in `local_unsync` reaches, where known (a wrapper maps to
    /// itself). Nothing that decides reads it.
    pub(super) unsync_wrappers: HashMap<UnsyncOwner, DefId>,
    /// For messages only: the wrapper behind a hidden `Foreign~unsync`
    /// label in a type, by the row variable right behind the label
    /// ([`Infer::unsync_wrapper`]).
    pub(super) unsync_tails: HashMap<u32, DefId>,
    /// The named functions whose type carries `Foreign~unsync` from the
    /// start in this run of inference ([`infer_program`]).
    pub(super) unsync_assumed: HashSet<UnsyncOwner>,
    /// The uses, by node, of a named function whose type lacked
    /// `Foreign~unsync` then: inside its own recursive group, or a local
    /// `fn` in its own body (see `mark_call`).
    pub(super) unsync_early: HashMap<NodeId, UnsyncOwner>,
    /// The named functions that needed `Foreign~unsync` after an early use
    /// in this run: the next run assumes them.
    pub(super) unsync_restart: HashSet<UnsyncOwner>,
    /// Local `fn`s whose body reaches a wrapper not certified
    /// `thread_safe` (they carry `Foreign~unsync`, like `needs_unsync`).
    pub(super) local_unsync: HashSet<NodeId>,
    /// The local `fn`s whose bodies are being checked, innermost last.
    pub(super) open_local_fns: Vec<NodeId>,
    /// Active nested callables and checks (local `fn`s, lambdas, `with`
    /// continuations, contract clauses, `assert`s, invariants), innermost
    /// last, for recording [`LoopSite::owner`].
    pub(super) callable_stack: Vec<LoopOwner>,
    /// The parts of `handle`s open around the current expression, innermost last, each with the length
    /// `callable_stack` had when it was entered.
    pub(super) part_stack: Vec<(usize, HandlerPlace)>,
    /// Temporary owner and handler-part override during [`Infer::require_div_in`].
    pub(super) loop_owner_override: Option<(Option<LoopOwner>, Option<HandlerPlace>)>,
    /// Index in `out.loop_sites` of the recursion site pushed by the current [`Infer::fn_body`].
    pub(super) recursion_site: Option<usize>,
    /// Restrict `Flex` type expressions to type variables already in scope
    /// (local annotations: `_` asks for inference).
    pub(super) strict_tvs: bool,
    // v0.2a surface.
    /// Return types of the enclosing functions and lambdas (innermost last).
    pub(super) ret_stack: Vec<Ty>,
    /// Abstract associated types (`c::Item`) by trait, subject and name.
    pub(super) assoc_skolems: HashMap<(TraitId, Ty, String), Ty>,
    /// Of the type parameters of impls, as their methods' bodies see them,
    /// those that the impl's head doesn't mention (`Infer::loose_steps`).
    pub(super) loose_params: HashSet<u32>,
    /// Projection skolems minted while reading a signature (their
    /// `AssocEq` predicates join the definition's scheme).
    pub(super) proj_log: Vec<Pred>,
    /// Associated-type goals stuck on a unification variable.
    pub(super) assoc_deferred: Vec<(Pred, Span, SourceId, Option<DefId>)>,
    /// The call being collected calls a local function.
    pub(super) flex_local: bool,
    /// Trait → its associated types (own, then supertraits') in the order of
    /// their `Gen` slots (after the trait parameter) in method schemes.
    pub(super) trait_assoc: HashMap<TraitId, Vec<(String, TraitId)>>,
    /// Keep `Diverge` out of effect rows and skip `Diverge` errors (used only
    /// by the termination pass development switch).
    labels_off: bool,
}


/// Infer the whole program. Which named functions carry the hidden
/// `Foreign~unsync` label is a least fixed point: a run that assumes some
/// carry it from the start tells which need it. The first run assumes none.
/// If one turned out to need it after a use saw its type without it, the
/// run is dropped and inference starts again with those assumed, so every
/// use is decided by the ordinary rule (`weaken`, unification). The assumed
/// set only grows, so this ends.
pub fn infer_program(r: &Resolved, div: &HashMap<DivKey, DivReason>) -> Typed {
    infer_program_with(r, div, false)
}

/// Infer the whole program, optionally omitting `Diverge` from effect rows.
pub(crate) fn infer_program_with(r: &Resolved, div: &HashMap<DivKey, DivReason>, labels_off: bool) -> Typed {
    let mut assumed: HashSet<UnsyncOwner> = HashSet::new();
    let mut wrappers: Vec<(UnsyncOwner, DefId)> = Vec::new();
    let mut inf = loop {
        let mut inf = Infer::new(r, div);
        inf.labels_off = labels_off;
        inf.unsync_assumed = assumed.clone();
        // For messages only: the wrapper the last run found for each.
        inf.unsync_wrappers.extend(wrappers.iter().copied());
        inf.out.with_crossings = r.with_crossings.clone();
        inf.out.state_var_handlers = r.state_var_handlers.clone();
        inf.init_tables();
        inf.check_coherence();
        inf.check_supertrait_impls();
        inf.check_specialized_overrides();
        for scc in &r.graph.sccs {
            let members: Vec<DefId> = scc.iter().copied().filter(|d| r.def(*d).kind.is_value()).collect();
            if !members.is_empty() {
                inf.infer_scc(&members);
            }
        }
        if inf.unsync_restart.is_empty() {
            break inf;
        }
        wrappers = inf.unsync_restart.iter().filter_map(|o| Some((*o, *inf.unsync_wrappers.get(o)?))).collect();
        assumed.extend(inf.unsync_restart.drain());
    };
    inf.check_defaults_and_invariants();
    inf.finish_program();
    inf.select_inherited_defaults();
    inf.report_too_large(None);
    let mut out = inf.out;
    out.subst = inf.s;
    out.diagnostics = inf.diags;
    for d in &mut out.diagnostics {
        d.repairs.retain(|r| !inf.refused_rows.iter().any(|(s, at)| *s == d.source && (at.start, at.end) == (r.start, r.end)));
    }
    out
}


/// A `ker query` pattern as a type in `module`'s scope, lowered as the
/// checker lowers a signature: an unknown lowercase name is a fresh
/// variable of the kind its position needs. Fresh variables are drawn from
/// `s`, which the caller then unifies against.
pub fn lower_pattern(r: &Resolved, div: &HashMap<DivKey, DivReason>, s: Subst, module: usize, te: &TypeExpr) -> (Ty, Subst, Vec<Diagnostic>) {
    let mut inf = Infer::new(r, div);
    inf.s = s;
    inf.module = module;
    inf.source = r.modules[module].source;
    // Standalone `ker query` pattern: no AST declaration or expression node to key.
    let t = inf.texpr_in(te, module, &mut HashMap::new(), Mode::Flex, None);
    (t, inf.s, inf.diags)
}

impl<'r> Infer<'r> {
    /// Record that `span` in module `m` names `t`, a type with a
    /// declaration. Only names written outside the standard library are
    /// kept: no editor asks for a reference inside it.
    pub(super) fn record_type_ref(&mut self, m: usize, span: Span, t: TypeRef) {
        if self.r.modules[m].is_std() || matches!(t, TypeRef::Type(tid) if self.r.ty(tid).def.is_none()) {
            return;
        }
        self.out.type_refs.insert((self.r.modules[m].source, span), t);
    }

    fn new(r: &'r Resolved, div: &'r HashMap<DivKey, DivReason>) -> Infer<'r> {
        Infer {
            r,
            s: Subst::new(),
            next_node: r.next_node_id,
            out: Typed::default(),
            diags: Vec::new(),
            div,
            def: None,
            default_method: None,
            module: r.std_module,
            source: SourceId(0),
            ambient: Ty::RowEmpty,
            ctx: Vec::new(),
            tvs: HashMap::new(),
            givens: Vec::new(),
            written_bounds: Vec::new(),
            scope: Vec::new(),
            wanted: Vec::new(),
            lit_goals: Vec::new(),
            op_literal: None,
            matches: Vec::new(),
            irrefutable: Vec::new(),
            pending_handles: Vec::new(),
            flow: None,
            scc_div_uses: Vec::new(),
            group_uses: Vec::new(),
            package_sees: HashMap::new(),
            current_scc: HashSet::new(),
            unused: Vec::new(),
            floor_div_comments: floor_div_comments(r),
            element_reads: Vec::new(),
            holes: Vec::new(),
            mono: HashMap::new(),
            sigs: HashMap::new(),
            pre_schemes: HashMap::new(),
            let_vars: Vec::new(),
            reported_too_large: false,
            row_reorders: Vec::new(),
            too_large_aliases: HashSet::new(),
            too_large_row_aliases: HashSet::new(),
            tail_goals: Vec::new(),
            open_handlers: Vec::new(),
            device_sites: Vec::new(),
            active_skolems: Vec::new(),
            effect_blame: None,
            row_fillers: Vec::new(),
            method_fix: None,
            collectors: Vec::new(),
            handled: Vec::new(),
            nest: 0,
            cont_pos: HashMap::new(),
            let_values: HashMap::new(),
            local_fn_bodies: HashMap::new(),
            declared_tails: Vec::new(),
            var_rows: HashMap::new(),
            fn_values: 0,
            var_uses_reported: HashSet::new(),
            var_scopes: Vec::new(),
            assert_outer_ambient: Vec::new(),
            contract_marks: Vec::new(),
            active_conts: Vec::new(),
            diverging: HashSet::new(),
            self_cmps: Vec::new(),
            tensor_sites: Vec::new(),
            slice_sites: Vec::new(),
            literal_tensors: Vec::new(),
            ffi_close_sites: Vec::new(),
            fmt_spec_sites: Vec::new(),
            generic_uses: Vec::new(),
            deferred_rows: Vec::new(),
            oneshot_tails: Vec::new(),
            closed_rows: HashMap::new(),
            closed_params: HashMap::new(),
            closed_args: HashMap::new(),
            closed_lambdas: HashMap::new(),
            refused_rows: Vec::new(),
            closed_arg: None,
            deferred_preds: Vec::new(),
            pending_preds: Vec::new(),
            closing_rows: false,
            pred_givens: Vec::new(),
            div_infer: false,
            total: false,
            total_kw: None,
            needs_div: HashSet::new(),
            div_reason: None,
            needs_unsync: HashSet::new(),
            unsync_wrappers: HashMap::new(),
            unsync_tails: HashMap::new(),
            unsync_assumed: HashSet::new(),
            unsync_early: HashMap::new(),
            unsync_restart: HashSet::new(),
            local_unsync: HashSet::new(),
            open_local_fns: Vec::new(),
            callable_stack: Vec::new(),
            part_stack: Vec::new(),
            loop_owner_override: None,
            recursion_site: None,
            strict_tvs: false,
            ret_stack: Vec::new(),
            assoc_skolems: HashMap::new(),
            loose_params: HashSet::new(),
            proj_log: Vec::new(),
            assoc_deferred: Vec::new(),
            flex_local: false,
            trait_assoc: HashMap::new(),
            labels_off: false,
        }
    }

    /// Whether inference omits `Diverge` from effect rows and skips `Diverge`
    /// errors. Every site controlled by this switch asks this predicate.
    #[inline]
    pub(super) fn labels_off(&self) -> bool {
        self.labels_off
    }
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

    /// What a function value whose row is `amb` may do, for a message:
    /// `may only use {Stdout}`, or `may use no effects`. The `Diverge`
    /// every unannotated function type carries is left out.
    pub(super) fn allowed_effects(&self, amb: &Ty) -> String {
        let (labels, tail) = self.s.zonk(amb).row_parts();
        let tail = if matches!(tail, Ty::Var(v) if self.s.is_pure(v)) { Ty::RowEmpty } else { tail };
        let row = Ty::row(labels.into_iter().filter(|(l, _)| l != DIVERGE).collect(), tail);
        match row {
            Ty::RowEmpty => "may use no effects".into(),
            row => format!("may only use {}", self.show_row(&row)),
        }
    }

    /// Enter a function value's body (see [`EffCtx::Lambda`]).
    pub(super) fn enter_fn_value(&mut self) {
        self.fn_values += 1;
        if let Some(why) = self.closed_arg.take() {
            self.closed_lambdas.insert(self.fn_values, why);
        }
        self.ctx.push(EffCtx::Lambda(self.fn_values));
    }

    /// The law whose property is being checked. Its expressions are made
    /// up and carry the span of the `impl` or `test laws` binding they
    /// check, so no source text there is theirs.
    fn law_property(&self) -> Option<&'r LawMeta> {
        let r = self.r;
        let d = self.def.filter(|d| r.def(*d).kind == DefKind::Prop)?;
        match &r.item(d).kind {
            ItemKind::Prop(p) => p.law.as_ref(),
            _ => None,
        }
    }

    /// The source text at `span`, which a repair rewrites (empty in a
    /// law's property).
    pub(super) fn slice(&self, span: Span) -> String {
        if self.law_property().is_some() {
            return String::new();
        }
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
            Ok(()) => {
                self.note_reorders(self.source, span, Some(expected));
                true
            }
            Err(err) => {
                self.s.take_reorders();
                self.report_mismatch(expected, actual, span, err);
                self.s.spoil(expected);
                self.s.spoil(actual);
                false
            }
        }
    }

    /// Keep the reorders the unifier recorded since the last call, at `span`.
    fn note_reorders(&mut self, source: SourceId, span: Span, expected: Option<&Ty>) {
        let rs = self.s.take_reorders();
        if rs.is_empty() {
            return;
        }
        let text = self.slice(span);
        let callee = if !text.is_empty() && text.chars().all(|c| c.is_alphanumeric() || c == '_' || c == ':') { text } else { "f".into() };
        let n = match expected.map(|t| self.s.zonk(t)) {
            Some(Ty::Fn(ps, _, _)) => ps.len(),
            _ => 0,
        };
        let xs = (1..=n).map(|i| format!("x{i}")).collect::<Vec<_>>().join(", ");
        let wrapper = format!("fn({xs}) {{ {callee}({xs}) }}");
        self.row_reorders.extend(rs.into_iter().map(|r| (r, span, source, wrapper.clone())));
    }

    /// Refuse each recorded reorder whose two occurrences the final types
    /// do not give different run-time labels.
    fn check_row_reorders(&mut self) {
        if self.row_reorders.is_empty() {
            return;
        }
        let tp = crate::tensor::lang::TensorParams::find(self.r, &self.out.ctor_schemes, &self.out.op_schemes);
        let mut seen = HashSet::new();
        for (r, span, source, wrapper) in std::mem::take(&mut self.row_reorders) {
            let (passed, taken): (Vec<Ty>, Vec<Ty>) = (r.passed.iter().map(|t| self.s.zonk(t)).collect(), r.taken.iter().map(|t| self.s.zonk(t)).collect());
            if passed.iter().chain(&taken).any(|t| t.has_error()) || self.s.label_args_distinct(Some((self.r, &tp)), &r.label, &passed, &taken) || !seen.insert((source, span)) {
                continue;
            }
            let mut p = TyPrinter::new(self.r, &self.s);
            let name = label_display(&r.label);
            let mut show = |a: &[Ty]| format!("`{}[{}]`", name, a.iter().map(|t| p.ty(t)).collect::<Vec<_>>().join(", "));
            let (x, y) = (show(&passed), show(&taken));
            let mut hint = format!("Wrap it in a function that calls it; the call reorders the effects: `{wrapper}`.");
            let msg = if x == y {
                format!("This function value is used at a type that lists its two {x} effects in the other order. An operation reaches its handler by position, so a function value can't swap them.")
            } else if let Some((u, v, alike)) = run_time_alike(self.r, &passed, &taken) {
                let mut p = TyPrinter::new(self.r, &self.s);
                let handle = |t: &Ty| matches!(t, Ty::Con(TyCon::Cap(_), _));
                let (hu, hv) = (handle(&u), handle(&v));
                let (u, v) = (p.ty(&u), p.ty(&v));
                if !hu && !hv {
                    hint.push_str(&format!(" Or give the effect a data type of your own for each, such as `type First = First({u})`: the running program tells data types apart."));
                }
                let why = match alike {
                    Alike::Int => format!("At run time, values of types `{u}` and `{v}` are both plain integers"),
                    Alike::F32 => format!("At run time, values of types `{u}` and `{v}` are both 32-bit floats"),
                    Alike::Tensor => format!("At run time, tensors of types `{u}` and `{v}` are alike, as only a tensor's element type and the size of each axis are kept"),
                    Alike::Fn => format!("At run time, functions of types `{u}` and `{v}` are alike, as a function's effects are not kept"),
                    Alike::Handle => format!("At run time, handles of types `{u}` and `{v}` are alike, as a handle's type arguments are not kept"),
                };
                format!("This function value is used at a type that lists {x} and {y} in the other order. {why}, so the running program can't tell these two effects apart, and an operation reaches its handler by position: a function value can't swap them.")
            } else {
                format!("This function value is used at a type that lists {x} and {y}, which can stand for the same effect, in the other order. An operation reaches its handler by position, so a function value can't swap them.")
            };
            self.diags.push(Diagnostic::error("E_EFFECT_MISMATCH", source, span, msg).with_hint(hint));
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
            UnifyError::MissingLabel(l, _) if l == FOREIGN_UNSYNC => {
                let wrapper = self.unsync_wrapper(actual);
                ("E_FOREIGN_NOT_THREAD_SAFE", self.unsync_message("This function", wrapper, effects::UnsyncFit::Value(Some(&e))))
            }
            UnifyError::MissingLabel(l, _) => ("E_EFFECT_MISMATCH", format!("The effect `{}` doesn't fit here: expected `{}`, but this is `{}`.", label_name(l), e, a)),
            _ => ("E_TYPE_MISMATCH", format!("I expected this to be `{}`, but it is `{}`.", e, a)),
        };
        let mut d = Diagnostic::error(code, self.source, span, msg);
        d.expected = Some(e.clone());
        d.actual = Some(a.clone());
        d.expected_type = Some(ed);
        d.actual_type = Some(ad);
        if let Some(law) = self.law_property() {
            d.hint = Some(format!("This is where the law `{}::{}` is checked for `{}`: the law's body and this instance disagree about this type.", law.owner, law.law, law.instance));
            self.diags.push(d);
            return;
        }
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
            // Field access on a value whose type isn't written infers a
            // record type; a named type with those fields is not a record.
            (Ty::Con(TyCon::Adt(_), _), Ty::Record(_)) | (Ty::Record(_), Ty::Con(TyCon::Adt(_), _)) => {
                let (named, record) = if matches!(ez, Ty::Record(_)) { (&a, &e) } else { (&e, &a) };
                d.hint = Some(format!(
                    "`{record}` is a record type, which field access (`x.field`) infers where a value's type isn't written, and `{named}` is not a record. Write `{named}` where that value's type is declared (a parameter `: {named}`, or `: Array[{named}]` for a collection), or pass a record (`{{ field: ... }}`)."
                ));
            }
            _ => {}
        }
        if code == "E_FOREIGN_NOT_THREAD_SAFE" {
            d.hint = Some(self.unsync_hint(self.unsync_wrapper(actual)));
        }
        // An abstract associated type (`c::Item` under a plain `It[c]`) is
        // whatever the impl chooses: only an equation bound fixes it.
        if d.hint.is_none() {
            d.hint = [(&ez, &az), (&az, &ez)].into_iter().find_map(|(proj, other)| {
                let ((tr, subj, name), _) = self.assoc_skolems.iter().find(|(_, sk)| *sk == proj)?;
                let mut unknown = false;
                other.walk(&mut |t| unknown |= matches!(t, Ty::Var(_) | Ty::Error));
                if unknown || other == proj {
                    return None;
                }
                let (tn, sn, on, pn) = (&self.r.trait_(*tr).name, self.show(subj), self.show(other), self.show(proj));
                Some(format!("`{pn}` is whatever type the `{tn}` impl for `{sn}` chooses, so it is not known to be `{on}`. If it must be, say so in the bound: `{tn}[{sn}, {name} = {on}]`."))
            });
        }
        self.diags.push(d);
    }


    // -----------------------------------------------------------------------
    // SCC driver

    /// Infer recursive group `scc`.
    fn infer_scc(&mut self, scc: &[DefId]) {
        self.scc_div_uses.clear();
        self.declared_tails.clear();
        self.current_scc = scc.iter().copied().collect();
        let scc_div = scc.iter().any(|d| self.div.contains_key(&DivKey::Def(*d)));
        for d in scc {
            self.prepare(*d, scc_div);
        }
        let groups = self.inference_groups(scc);
        for (i, group) in groups.iter().enumerate() {
            for d in group {
                self.infer_def(*d);
            }
            self.finish_group(group, scc, i + 1 == groups.len());
        }
        if let Some(&d) = scc.first() {
            let di = self.r.def(d);
            let span = self.r.fn_decl(d).map(|f| f.name_span).unwrap_or(di.span);
            self.note_reorders(di.source, span, None);
        }
        // A named function that needs `Foreign~unsync` after a use saw its
        // type without it: the next run of inference assumes it (and the
        // rest of its group) from the start. One member that needs it
        // taints the whole group, like `Diverge`.
        let mut need: Vec<UnsyncOwner> = self.local_unsync.iter().map(|b| UnsyncOwner::Local(*b)).collect();
        if scc.iter().any(|d| self.needs_unsync.contains(d)) {
            need.extend(scc.iter().filter(|d| self.r.def(**d).kind == DefKind::Fn).map(|d| UnsyncOwner::Def(*d)));
        }
        if self.unsync_early.values().any(|o| need.contains(o) && !self.unsync_assumed.contains(o)) {
            self.unsync_restart.extend(need.into_iter().filter(|o| !self.unsync_assumed.contains(o)));
        }
        self.unsync_early.clear();
        self.local_unsync.clear();
        self.current_scc.clear();
        self.report_too_large(scc.first().copied());
    }

    /// A top-level `let` has one type, which its initializer or its
    /// annotation must settle: no use elsewhere decides it. Report each one
    /// of `group` whose type still has an unknown part. An effect row is no
    /// such part, since effects never select an impl.
    fn check_let_types(&mut self, group: &[DefId]) {
        for &d in group {
            let ItemKind::Let(l) = &self.r.item(d).kind else { continue };
            let Some(t) = self.mono.get(&d).map(|t| self.s.zonk(t)) else { continue };
            let mut unknown = Vec::new();
            self.s.free_vars(&t, &mut unknown);
            unknown.retain(|v| self.s.var_kind(*v) != Kind::EffectRow && !self.s.is_spoilt(*v));
            if t.has_error() || unknown.is_empty() {
                continue;
            }
            let mut p = TyPrinter::new(self.r, &self.s);
            let shown = p.ty(&t);
            let parts: Vec<String> = unknown
                .iter()
                .map(|v| (p.ty(&Ty::Var(*v)), self.s.var_kind(*v).is_row()))
                .map(|(name, rest)| if rest { format!("the rest of the record (`{name}`)") } else { format!("`{name}`") })
                .collect();
            self.source = self.r.def(d).source;
            let msg = format!(
                "The type of `{}` is `{shown}`, and its value doesn't settle {}. A top-level `let` has one type, which other code doesn't decide.",
                l.name,
                parts.join(" and ")
            );
            let hint = self.let_type_hint(l, &t);
            self.error("E_UNSETTLED_LET", l.name_span, msg).hint = Some(hint);
            self.s.spoil(&t);
        }
    }

    /// What to write instead of the `let` `l`, whose type `t` has unknown
    /// parts: a function for a lambda, else the full type with an example.
    fn let_type_hint(&self, l: &LetDecl, t: &Ty) -> String {
        let short = |text: &str| !text.is_empty() && text.len() <= 40 && !text.contains('\n');
        let value = self.slice(l.value.span);
        if let ExprKind::Lambda(_, body) = &l.value.kind {
            let head = self.slice(Span { end: body.span.start, ..l.value.span });
            let function = match (value.strip_prefix("fn"), head.strip_prefix("fn")) {
                (Some(rest), _) if short(rest) => format!(", `fn {}{}`", l.name, rest.trim_start()),
                (_, Some(rest)) if short(rest) => format!(", `fn {}{} {{ ... }}`", l.name, rest.trim()),
                _ => String::new(),
            };
            return format!("Write it as a function{function}, which works at many types, or write the full type of the `let`.");
        }
        // An unknown element type and shape of a tensor need a dtype and an
        // index set.
        let mut in_tensors = Vec::new();
        t.walk(&mut |x| {
            if let Ty::Con(TyCon::Tensor, args) = x {
                for (arg, example) in args.iter().zip([Ty::Con(TyCon::Float, vec![]), Ty::Con(TyCon::Fin(3), vec![])]) {
                    arg.walk(&mut |v| {
                        if let Ty::Var(v) = v {
                            in_tensors.push((*v, example.clone()));
                        }
                    });
                }
            }
        });
        let example = t.map_vars(&mut |x| match x {
            Ty::Var(v) if self.s.var_kind(*v).is_row() => Some(Ty::RowEmpty),
            Ty::Var(v) => Some(in_tensors.iter().find(|(w, _)| w == v).map_or_else(Ty::int, |(_, t)| t.clone())),
            _ => None,
        });
        let value = if short(&value) { &value } else { "..." };
        format!("Write its full type, for example `let {}: {} = {value}`.", l.name, self.show(&example))
    }

    /// The order in which a recursive group is inferred. A use of a
    /// definition with a complete signature needs only that signature
    /// (Haskell Report §4.5.2), so the definitions without one form their
    /// own recursive groups, inferred and generalized first, in dependency
    /// order; the annotated definitions are checked last, against them.
    fn inference_groups(&self, scc: &[DefId]) -> Vec<Vec<DefId>> {
        let (annotated, inferred): (Vec<DefId>, Vec<DefId>) = scc.iter().partition(|d| self.pre_schemes.contains_key(d));
        if annotated.is_empty() || inferred.is_empty() {
            return vec![scc.to_vec()];
        }
        let local: HashMap<DefId, u32> = inferred.iter().enumerate().map(|(i, d)| (*d, i as u32)).collect();
        let edges = inferred.iter().map(|d| self.r.graph.edges[d.index()].iter().filter_map(|x| local.get(x).map(|i| DefId(*i))).collect()).collect();
        let mut groups: Vec<Vec<DefId>> = DepGraph::new(edges).sccs.into_iter().map(|g| g.into_iter().map(|i| inferred[i.index()]).collect()).collect();
        groups.push(annotated);
        groups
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
        self.written_bounds.clear();
        self.scope.clear();
        self.ctx.clear();
        self.ret_stack.clear();
        self.pred_givens.clear();
        self.proj_log.clear();
        self.div_reason = None;
    }

    fn prepare(&mut self, d: DefId, scc_div: bool) {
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
                self.prebind_sig_vars(f, m, &mut scope, mode);
                // The `where` clause first, so the signature's projections
                // (`c::Item`) are read under its bounds and equations: those
                // on bare variables, which other bounds' subjects may project
                // (`Holder[h], Eq[h::Elem]`), then all of them.
                let on_vars = f.bounds.iter().filter_map(|b| match (r.lookup_trait(m, &b.trait_name), &b.ty) {
                    (Some(tr), TypeExpr::Var(v, _)) => Some((tr, scope.get(v)?.clone())),
                    _ => None,
                });
                self.givens = self.with_supers(on_vars.collect());
                let mut subjects = Vec::new();
                for b in &f.bounds {
                    if let Some(tr) = r.lookup_trait(m, &b.trait_name) {
                        // The built-in predicates are kind-general: a bare
                        // variable keeps the kind the signature gave it
                        // (`OneShot[e]` over a row, `Send[a]` over a type).
                        let subj = self.bound_subject(tr, &b.ty, m, &mut scope, mode);
                        subjects.push((tr, subj, b));
                    }
                }
                self.givens = self.with_supers(subjects.iter().map(|(tr, (t, _), _)| (*tr, t.clone())).collect());
                let mut givens = Vec::new();
                let mut wanted_bounds = Vec::new();
                let mut preds = Vec::new();
                let mut written = Vec::new();
                for (tr, subj, b) in subjects {
                    let tyexpr::SplitBound { bound, preds: ps, written: wb } = self.split_bound(tr, subj, b, m, &mut scope, mode);
                    if let Some(wb) = wb {
                        written.push(wb);
                    }
                    preds.extend(ps.into_iter().map(|(p, _)| p));
                    match bound {
                        Some(g) if rigid => givens.push(g),
                        Some((tr, t)) => wanted_bounds.push((tr, t, b.span)),
                        None => {}
                    }
                }
                if !written.is_empty() {
                    self.out.written_where.insert(WhereKey::Fn(f.id), written);
                }
                self.pred_givens = preds.clone();
                let params: Vec<Ty> = f
                    .params
                    .iter()
                    .map(|p| match &p.ty {
                        Some(t) => self.texpr_in(t, m, &mut scope, mode, Some(WrittenKey::Param(p.id))),
                        None => self.s.fresh_ty(),
                    })
                    .collect();
                let (ret, mut row, row_inferred) = match &f.ret {
                    Some(t) => {
                        let ret = self.texpr_in(t, m, &mut scope, mode, Some(WrittenKey::FnRet(f.id)));
                        let row = match &f.row {
                            Some(rw) => self.row_in(rw, m, &mut scope, mode, Some(WrittenKey::FnRow(f.id))),
                            None => Ty::RowEmpty,
                        };
                        (ret, row, false)
                    }
                    // A written row with an inferred result (a law's hidden
                    // function) still bounds the body's effects.
                    None => match &f.row {
                        Some(rw) => (self.s.fresh_ty(), self.row_in(rw, m, &mut scope, mode, Some(WrittenKey::FnRow(f.id))), false),
                        None => (self.s.fresh_ty(), self.s.fresh_erow(), true),
                    },
                };
                // Hidden `Diverge` (PLAN_V1 §1.3): an unmarked `pub fn`
                // declares that it may diverge (never inferred across the
                // module boundary); an unmarked private `fn` has it inferred
                // from its body (D1 within the module); `total fn` adds
                // none and D1 must prove termination.
                let total = r.must_finish(f).is_some();
                let declares_loop = r.declares_that_it_may_loop(d);
                let div_infer = !self.labels_off() && !total && !declares_loop;
                if !self.labels_off() && !total && (declares_loop || scc_div) {
                    if !row.row_parts().0.iter().any(|(l, _)| l == DIVERGE) {
                        row = Ty::RowExt(DIVERGE.into(), vec![], Box::new(row));
                    }
                    if div_infer {
                        self.needs_div.insert(d);
                    }
                }
                // Wave 6A F2: a certified `trusted pure` wrapper that
                // trust.ker doesn't certify `thread_safe = true` carries the
                // hidden `Foreign~unsync` label, so it never reaches another
                // thread by any route the type of a function value takes.
                if r.foreign.trusted.get(&d).is_some_and(|c| !c.thread_safe || r.foreign.certified.get(&c.extern_def).copied() != Some(true)) {
                    row = Ty::RowExt(FOREIGN_UNSYNC.into(), vec![], Box::new(row));
                    self.needs_unsync.insert(d);
                    self.unsync_wrappers.insert(UnsyncOwner::Def(d), d);
                } else if self.unsync_assumed.contains(&UnsyncOwner::Def(d)) {
                    row = Ty::RowExt(FOREIGN_UNSYNC.into(), vec![], Box::new(row));
                    self.needs_unsync.insert(d);
                }
                // Projections (`c::Item`) read from the signature.
                self.givens.clear();
                self.pred_givens.clear();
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
                let rigid_vars: Vec<Ty> = head_sc.names.iter().zip(&head_sc.kinds).map(|(n, k)| self.s.fresh_rigid(n, *k)).collect();
                let fixed = solve::mentioned(&head_sc.ty);
                let known = !head_sc.ty.has_error();
                let loose = rigid_vars.iter().enumerate().filter(|(i, _)| known && !fixed.contains(&(*i as u32)) && head_sc.kinds[*i] == Kind::Type);
                self.loose_params.extend(loose.filter_map(|(_, t)| if let Ty::Rigid(v) = t { Some(*v) } else { None }));
                let head = head_sc.ty.instantiate(&rigid_vars);
                let givens: Vec<(TraitId, Ty)> = head_sc.bounds.iter().map(|(t, ty)| (*t, ty.instantiate(&rigid_vars))).collect();
                let preds: Vec<Pred> = head_sc.preds.iter().map(|p| p.map(&mut |t| t.instantiate(&rigid_vars))).collect();
                let mut scope: HashMap<String, Ty> = head_sc.names.iter().cloned().zip(rigid_vars.iter().cloned()).collect();
                let mut rigid_vars = rigid_vars;
                let in_trait = imp.trait_id.and_then(|t| {
                    let idx = r.trait_(t).methods.iter().position(|m| m.name == f.name)?;
                    self.out.method_schemes.get(&(t, idx as u32)).cloned()
                });
                let of_trait = in_trait.is_some();
                let (params, ret, row) = match in_trait {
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
                        self.givens = self.with_supers(givens.clone());
                        self.pred_givens = preds.clone();
                        for (n, owner) in &assoc {
                            let own = self.out.impl_assoc.get(&(imp.id, n.clone())).map(|t| t.instantiate(&rigid_vars));
                            let t = match own {
                                Some(t) => t,
                                None => self.assoc_of(*owner, &head, n).unwrap_or(Ty::Error),
                            };
                            args.push(t);
                        }
                        self.givens.clear();
                        self.pred_givens.clear();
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
                        let ann = self.texpr_in(te, m, &mut scope, Mode::Flex, Some(WrittenKey::Param(p.id)));
                        self.unify_at(t, &ann, p.span);
                    }
                }
                if let Some(te) = &f.ret {
                    let ann = self.texpr_in(te, m, &mut scope, Mode::Flex, Some(WrittenKey::FnRet(f.id)));
                    self.unify_at(&ret, &ann, te.span());
                }
                let fty = Ty::Fn(params.clone(), Box::new(ret.clone()), Box::new(row.clone()));
                let mut sc = self.generalize_rigid(&fty, &givens, &rigid_vars);
                sc.preds = preds.iter().map(|p| p.map(&mut |t| gen_rigid(t, &rigid_vars))).collect();
                self.pre_schemes.insert(d, (sc.clone(), rigid_vars.clone()));
                self.out.schemes.insert(d, sc);
                // Callers go by the trait method's row (the scheme above), and
                // so does a body whose impl writes none: it may diverge only
                // when the trait method is unmarked. Written `total` there,
                // it may not, though callers still go by the trait's row.
                let total = r.must_finish(f) == Some(MustFinish::Written);
                let (labels, tail) = row.row_parts();
                let may_diverge = !total && labels.iter().any(|(l, _)| l == DIVERGE);
                let own = match &f.row {
                    // A row the impl writes is checked as a function's is:
                    // the body stays within it.
                    Some(rw) => {
                        let errors = self.diags.len();
                        // `b::Item` in it is what the impl's bounds say.
                        self.givens = self.with_supers(givens.clone());
                        self.pred_givens = preds.clone();
                        let own = self.row_in(rw, m, &mut scope, Mode::Flex, Some(WrittenKey::FnRow(f.id)));
                        self.givens.clear();
                        self.pred_givens.clear();
                        if f.is_total {
                            self.check_total_effects(m, &own, rw.span);
                        }
                        let (labels, tail) = own.row_parts();
                        let own = Ty::row(labels.into_iter().filter(|(l, _)| !(f.is_total && l == DIVERGE)).collect(), tail);
                        // One that can't be read is that mistake alone.
                        let read = self.diags.len() == errors && !own.has_error();
                        match imp.trait_id.filter(|_| of_trait && read) {
                            Some(tr) => self.fit_method_row(tr, f, &own, &row, rw.span),
                            None => own,
                        }
                    }
                    None => Ty::row(labels.into_iter().filter(|(l, _)| l != DIVERGE).collect(), tail),
                };
                let row = if may_diverge && !own.row_parts().0.iter().any(|(l, _)| l == DIVERGE) {
                    Ty::RowExt(DIVERGE.into(), vec![], Box::new(own))
                } else {
                    own
                };
                self.sigs.insert(d, SigInfo { params, ret, row, row_inferred: false, givens, wanted_bounds: vec![], preds, scope, div_infer: false, total });
            }
            DefKind::Let => {
                let ItemKind::Let(l) = &r.item(d).kind else { return };
                let t = match &l.ty {
                    Some(te) => {
                        let mut scope = HashMap::new();
                        self.texpr_in(te, self.module, &mut scope, Mode::Flex, Some(WrittenKey::TopLet(d)))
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
                let mut body_row = sig.row.clone();
                if sig.div_infer {
                    let (labels, tail) = self.s.zonk(&body_row).row_parts();
                    if matches!(tail, Ty::RowEmpty) && !labels.iter().any(|(l, _)| l == DIVERGE) {
                        let dt = self.s.fresh_declared_tail();
                        if let Ty::Var(v) = dt {
                            self.declared_tails.push((d, v));
                        }
                        body_row = Ty::row(labels, dt);
                    }
                }
                let boundary = (f.row.is_some() || di.kind == DefKind::ImplMethod).then(|| body_row.clone());
                self.tvs = sig.scope.clone();
                self.givens = self.with_supers(sig.givens.clone());
                self.pred_givens = sig.preds.clone();
                self.div_infer = sig.div_infer;
                self.total = sig.total;
                self.total_kw = f.total_kw;
                self.written_bounds = sig.wanted_bounds.iter().map(|(tr, t, _)| (*tr, t.clone())).collect();
                for (tr, t, span) in &sig.wanted_bounds {
                    self.wanted.push(Wanted { tr: *tr, ty: t.clone(), span: *span, source: self.source, def: self.def, origin: Origin::Bound, site: None, spent: Default::default() });
                }
                self.ambient = body_row.clone();
                self.ctx.push(EffCtx::Fn {
                    name: f.name.clone(),
                    ret_span: f.ret.as_ref().map(|t| t.span()),
                    ret_wrap_parens: f.ret.as_ref().is_some_and(|t| t.needs_row_parens()),
                    row: f.row.clone(),
                    boundary,
                    local: false,
                    must_finish: r.must_finish(f),
                });
                self.fn_body(f, &sig.params, &sig.ret, DivKey::Def(d));
                self.resolve_tail_goals();
                self.check_pending_preds_only();
                self.finish_literals();
                self.div_infer = false;
                self.total = false;
                self.total_kw = None;
                // A definition has a reason exactly when its body brought
                // `Diverge` into its own row (not, say, into a closure it
                // only returns).
                let own_div = self.needs_div.contains(&d) || self.s.zonk(&body_row).row_parts().0.iter().any(|(l, _)| l == DIVERGE);
                if let Some(reason) = self.div_reason.take().filter(|_| own_div) {
                    self.out.div_reasons.insert(d, reason);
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
                let mut labels: Vec<(String, Vec<Ty>)> = if self.labels_off() {
                    vec![("DeviceOpen".into(), vec![])]
                } else {
                    vec![(DIVERGE.into(), vec![]), ("DeviceOpen".into(), vec![])]
                };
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
                self.ret_stack.push(Ty::unit());
                let body_ty = self.block(&t.body, None);
                self.ret_stack.pop();
                self.resolve_tail_goals();
                self.check_pending_preds();
                self.finish_literals();
                let z = self.s.zonk(&body_ty);
                if !matches!(z, Ty::Error | Ty::Var(_) | Ty::Con(TyCon::Never, _)) && z != Ty::unit() {
                    let span = t
                        .body
                        .tail
                        .as_ref()
                        .map(|e| e.span)
                        .or_else(|| t.body.stmts.last().map(|s| s.span()))
                        .unwrap_or(t.body.span);
                    let got = self.show(&z);
                    let msg = format!("A `test` body must produce `()`, but this produces `{got}` (which would be discarded).");
                    let hint = if z == Ty::bool() {
                        "Wrap the expression in `assert ...` to test a boolean condition, or bind it with `let _ = ...` to discard it."
                    } else {
                        "Use `assert ...` to check the value, or `let _ = ...` to discard it."
                    };
                    let diag = self.error("E_TYPE_MISMATCH", span, msg);
                    diag.expected = Some("Unit".into());
                    diag.actual = Some(got);
                    diag.hint = Some(hint.into());
                }
                self.out.def_types.insert(d, Ty::unit());
            }
            DefKind::Prop => {
                let ItemKind::Prop(p) = &r.item(d).kind else { return };
                self.ambient = if self.labels_off() { Ty::RowEmpty } else { Ty::row(vec![(DIVERGE.into(), vec![])], Ty::RowEmpty) };
                self.ctx.push(EffCtx::Prop(p.name.clone()));
                let mut params = Vec::new();
                for prm in &p.params {
                    let t = match &prm.ty {
                        Some(te) => self.texpr(te, Some(WrittenKey::Param(prm.id))),
                        None => self.s.fresh_ty(),
                    };
                    self.bind(prm.id, &prm.name, t.clone());
                    if let Some(pat) = &prm.pat {
                        self.param_pat(pat, &t);
                    }
                    params.push(t);
                }
                // An effect law (v0.4 L1) returns its observations
                // `(lhs, rhs, lhs_trace, rhs_trace)`; `ker test` compares them.
                let ret = if p.law.as_ref().is_some_and(|l| l.is_effect) {
                    self.block(&p.body, None)
                } else {
                    self.ret_stack.push(Ty::bool());
                    self.block(&p.body, Some(&Ty::bool()));
                    self.ret_stack.pop();
                    Ty::bool()
                };
                self.resolve_tail_goals();
                self.check_pending_preds();
                self.finish_literals();
                // Inputs are generated from each parameter's type, so it must
                // be concrete: at a type variable every sample would be `()`.
                for (prm, t) in p.params.iter().zip(&params) {
                    let mut vars = Vec::new();
                    self.s.free_vars(t, &mut vars);
                    if vars.iter().any(|v| self.s.var_kind(*v) == Kind::Type) {
                        let shown = self.show(t);
                        let (name, hint) = match prm.pat {
                            Some(_) => ("this parameter".to_string(), "Name a concrete type for it, such as `Int` or `Array[Int]`.".to_string()),
                            None => (format!("`{}`", prm.name), format!("Name a concrete type, for example `{0}: Int` or `{0}: Array[Int]`.", prm.name)),
                        };
                        let msg = format!("`ker test` generates inputs from each parameter's type, but the type of {} is `{}`, which still has a type variable, so every sample would be `()`.", name, shown);
                        self.error("E_PROP_POLY", prm.span, msg).hint = Some(hint);
                    }
                }
                self.require_generators(d, p, &params);
                self.out.def_types.insert(d, Ty::Fn(params, Box::new(ret), Box::new(Ty::RowEmpty)));
            }
            _ => {}
        }
    }

    /// What `ker test` needs to generate a property's concrete inputs, as
    /// obligations of the declaration: `Arbitrary` of each parameter type,
    /// and `Ord` of the key type of each `std` collection inside one, which
    /// is built with its own `from_array`; and the types in one that have an
    /// invariant. The run time carries `Fin[n]` as
    /// an `Int` and `F16` / `BF16` as an `F32`, so inputs holding them are
    /// refused.
    fn require_generators(&mut self, d: DefId, p: &'r PropDecl, params: &[Ty]) {
        let r = self.r;
        let (Some(arb), Some(ord)) = (r.trait_named("Arbitrary"), r.trait_named("Ord")) else { return };
        let (mut collections, mut checked): (Vec<Ty>, Vec<Ty>) = (Vec::new(), Vec::new());
        for (prm, t) in p.params.iter().zip(params) {
            let t = self.s.zonk(t);
            let mut vars = Vec::new();
            self.s.free_vars(&t, &mut vars);
            if matches!(t, Ty::Error) || vars.iter().any(|v| self.s.var_kind(*v) == Kind::Type) {
                continue;
            }
            let what = match prm.pat {
                Some(_) => "this input".to_string(),
                None => format!("the input `{}`", prm.name),
            };
            // The types the generated values hold (the payload walk), but
            // not a tensor's elements, nor what a function takes or returns.
            // A collection inside a nested data type (declaration mode) has
            // key types the walk doesn't know, which no list of
            // `from_array`s covers, and a generic type with an invariant has
            // arguments no list of its instances covers.
            let (mut erased, mut keys, mut unbounded, mut unchecked) = (None, Vec::new(), None, None);
            payload::walk(self.out.decls(r), t.clone(), (), |n| match &n.ty {
                Ty::Con(TyCon::Fin(_) | TyCon::DynFin | TyCon::F16 | TyCon::BF16, _) => {
                    erased.get_or_insert_with(|| n.ty.clone());
                    Step::Over
                }
                Ty::Con(TyCon::Tensor, _) | Ty::Fn(..) => Step::Over,
                Ty::Con(TyCon::Adt(tid), args) if r.modules[r.ty(*tid).module].is_std() && matches!(r.ty(*tid).name.as_str(), "Set" | "Dict" | "SortedDict") => {
                    if n.approx {
                        unbounded.get_or_insert_with(|| r.ty(*tid).name.clone());
                    } else if !collections.contains(&n.ty) {
                        collections.push(n.ty.clone());
                        keys.extend(args.first().cloned());
                    }
                    Step::Into
                }
                Ty::Con(TyCon::Adt(tid), args) if crate::resolve::has_invariant(r, r.ty(*tid).def) => {
                    if n.approx && !args.is_empty() {
                        unchecked.get_or_insert_with(|| r.ty(*tid).name.clone());
                    } else if !checked.contains(&n.ty) {
                        checked.push(n.ty.clone());
                    }
                    Step::Into
                }
                _ => Step::Into,
            });
            if let Some(x) = erased {
                let (shown, inner) = (self.show(&t), self.show(&x));
                let (msg, hint) = if matches!(x, Ty::Con(TyCon::F16 | TyCon::BF16, _)) {
                    (
                        format!("`ker test` can't generate {what} of type `{shown}`: it holds `{inner}`, which the run time carries as an `F32`."),
                        "Take an `F32` input instead.".to_string(),
                    )
                } else {
                    (
                        format!("`ker test` can't generate {what} of type `{shown}`: it holds `{inner}`, which the run time carries as an `Int`, so generated values could fall outside its range."),
                        "Take an `Int` input `n` and make the index inside the property with `ix::from_int(n)`, which is `None` out of range.".to_string(),
                    )
                };
                self.error("E_PROP_GEN", prm.span, msg).hint = Some(hint);
                continue;
            }
            if let Some(coll) = unbounded {
                let shown = self.show(&t);
                let msg = format!("`ker test` can't generate {what} of type `{shown}`: it holds a `{coll}` inside a nested data type, and a generated collection's key type must be known before the run, not grow with the nesting.");
                self.error("E_PROP_GEN", prm.span, msg).hint = Some("Take a simpler input and build the value inside the property.".into());
                continue;
            }
            if let Some(ty) = unchecked {
                let shown = self.show(&t);
                let msg = format!("`ker test` can't generate {what} of type `{shown}`: it holds a `{ty}`, which has an `invariant`, inside a nested data type, and the type arguments of a generated value that is checked must be known before the run, not grow with the nesting.");
                self.error("E_PROP_GEN", prm.span, msg).hint = Some("Take a simpler input and build the value inside the property.".into());
                continue;
            }
            let site = self.site(prm.id, UseAt::Expr, Role::Dict);
            let w = |tr, ty| Wanted { tr, ty, span: prm.span, source: self.source, def: Some(d), origin: Origin::PropInput(what.clone()), site, spent: Default::default() };
            let mut ws = vec![w(arb, t.clone())];
            ws.extend(keys.into_iter().map(|k| w(ord, k)));
            self.wanted.extend(ws);
        }
        if !collections.is_empty() {
            self.out.prop_collections.insert(d, collections);
        }
        if !checked.is_empty() {
            self.out.prop_invariants.insert(d, checked);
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
        let saved_recursion_site = self.recursion_site;
        self.recursion_site = if let Some(reason) = self.div.get(&key) {
            let reason = reason.clone();
            let fix = reason.fix.as_deref().unwrap_or("add a `decreases` clause with a measure that shrinks on every call");
            self.require_div(LoopKind::Recursion, &reason.message, reason.span, fix);
            Some(self.out.loop_sites.len() - 1)
        } else {
            None
        };
        for c in &f.contracts {
            let saved = std::mem::replace(&mut self.ambient, Ty::RowEmpty);
            self.contract_marks.push((self.scope.len(), self.active_conts.len()));
            self.ctx.push(EffCtx::Contract(c.kind));
            self.callable_stack.push(LoopOwner::Check(c.expr.id));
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
            self.callable_stack.pop();
            self.ctx.pop();
            self.contract_marks.pop();
            self.ambient = saved;
        }
        self.ret_stack.push(ret.clone());
        self.block(&f.body, Some(ret));
        self.ret_stack.pop();
        self.scope.truncate(mark);
        self.recursion_site = saved_recursion_site;
    }


    // -----------------------------------------------------------------------
    // SCC completion

    /// Finish inference group `group` of recursive group `scc`: solve its
    /// constraints and generalize its definitions. Whether the recursive
    /// group may diverge or run foreign code that is not thread-safe is
    /// settled after its `last` group, which then adds that effect to the
    /// schemes of the earlier ones.
    pub(super) fn finish_group(&mut self, group: &[DefId], scc: &[DefId], last: bool) {
        self.finish_literals();
        // Queue explicit signature predicates of non-rigid definitions so
        // concrete ones are checked and polymorphic ones are generalized.
        for &d in group {
            if self.pre_schemes.contains_key(&d) {
                continue;
            }
            let Some(sig) = self.sigs.get(&d).cloned() else { continue };
            let di = self.r.def(d);
            let (span, src) = (di.span, di.source);
            for p in sig.preds {
                match p {
                    Pred::AssocEq(..) => self.assoc_deferred.push((p, span, src, Some(d))),
                    Pred::Send(_) | Pred::Data(_) | Pred::OneShot(_) | Pred::ThreadSafe(_) | Pred::Pure(_) | Pred::Carries(..) => {
                        self.deferred_preds.push((p, span, src, Some(d)));
                    }
                    Pred::Trait(..) => {}
                }
            }
        }
        self.retry_assoc();
        self.solve();
        self.retry_assoc();
        self.check_pending();
        self.solve();
        self.retry_assoc();
        self.close_oneshot_tails(0);
        self.close_deferred_rows(0);
        self.retry_deferred_preds();
        self.settle_trait_laws(group);
        if last {
            self.settle_group_effects(scc);
        }
        self.check_let_types(group);
        // Environment variables (from monomorphic top-level lets), and the
        // declared rows' tails, which the last group settles: until then no
        // scheme takes one, and a predicate on one waits.
        let mut env_vars = Vec::new();
        for (_, dt) in &self.declared_tails {
            self.s.free_vars(&Ty::Var(*dt), &mut env_vars);
        }
        for t in &self.let_vars.clone() {
            self.s.free_vars(t, &mut env_vars);
        }
        // Each definition's type and the variables its scheme may quantify.
        let mut members: Vec<(DefId, Option<(Ty, Vec<u32>)>)> = Vec::new();
        for d in group {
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
                members.push((d, None));
                continue;
            }
            let Some(mono) = self.mono.get(&d).cloned() else { continue };
            let sig = self.sigs.get(&d).cloned();
            let closed = self.closed_param_rows(&mono);
            if !closed.is_empty() {
                self.closed_params.insert(d, closed);
            }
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
                        // A row that carries a pure row of the type is shared.
                        let carries = self.deferred_preds.iter().any(|(q, ..)| matches!(q, Pred::Carries(pr, rr) if self.s.zonk(rr).row_parts().1 == Ty::Var(v) && matches!(self.s.zonk(pr).row_parts().1, Ty::Var(c) if others.contains(&c))));
                        if !carries && !others.contains(&v) && !env_vars.contains(&v) {
                            self.s.bind_var(v, Ty::RowEmpty);
                            ty = self.s.zonk(&mono);
                        }
                    }
                }
            }
            let mut fv = Vec::new();
            self.s.free_vars(&ty, &mut fv);
            fv.retain(|v| !env_vars.contains(v));
            let own: Vec<Pred> = sig.map(|s| s.preds).unwrap_or_default();
            self.grow_vars(&mut fv, &|v| env_vars.contains(&v), Some((d, &own)));
            members.push((d, Some((ty, fv))));
        }
        let unknowns = if members.len() > 1 { self.separate_unknowns(&members) } else { Vec::new() };
        let fixed = |v: u32| env_vars.contains(&v) || unknowns.contains(&v);
        // A scheme is built once nothing about its definition is unknown:
        // settle the unknowns, with defaults, then build the schemes from
        // what is left. A use inside the group asks for its target's bounds
        // and predicates, which may be on the caller's unknowns: first those
        // the target has before any default, then, until a round asks
        // nothing new, those settling adds.
        let (uses, rest): (Vec<GroupUse>, Vec<GroupUse>) = std::mem::take(&mut self.group_uses).into_iter().partition(|u| group.contains(&u.target));
        self.group_uses = rest;
        let mut asked = Vec::new();
        let mut owned: Vec<u32> = members.iter().filter_map(|(_, m)| m.as_ref()).flat_map(|(_, fv)| fv.iter().copied()).collect();
        if !uses.is_empty() {
            owned = self.build_schemes(&members, &fixed);
            self.ask_group_uses(&uses, &mut asked);
        }
        loop {
            self.default_residual(&|t| matches!(t, Ty::Var(v) if owned.contains(v) || env_vars.contains(v)));
            self.retry_assoc();
            self.retry_deferred_preds();
            owned = self.build_schemes(&members, &fixed);
            if !self.ask_group_uses(&uses, &mut asked) {
                break;
            }
        }
        for u in &uses {
            let args = self.group_use_args(u);
            if let Some(i) = self.out.insts.get_mut(&u.id) {
                i.args = args;
            }
        }
        self.drop_quantified_constraints(&owned, &|this, d| this.def_scheme(d).map(|(sc, vars)| (sc.clone(), vars.to_vec())));
        // What is left must wait for the environment's variables.
        let s = &self.s;
        let on_env = |p: &Pred| pred_vars(s, p).iter().any(|v| env_vars.contains(v));
        self.assoc_deferred.retain(|(p, _, _, _)| on_env(p));
        self.deferred_preds.retain(|(p, _, _, _)| on_env(p));
        let holes = std::mem::take(&mut self.holes);
        for h in holes {
            self.hole_goal(h);
        }
        if last {
            self.finish_earlier_groups(group, scc);
        }
        for d in group {
            self.mono.remove(d);
        }
    }

    /// Generalize each of `members` over the variables of its type that
    /// `fixed` doesn't hold; returns the variables the schemes quantify.
    fn build_schemes(&mut self, members: &[(DefId, Option<(Ty, Vec<u32>)>)], fixed: &dyn Fn(u32) -> bool) -> Vec<u32> {
        let mut owned = Vec::new();
        for (d, inferred) in members {
            let Some((ty, _)) = inferred else { continue };
            let ty = self.s.zonk(ty);
            let mut fv = Vec::new();
            self.s.free_vars(&ty, &mut fv);
            fv.retain(|v| !fixed(*v));
            let own: Vec<Pred> = self.sigs.get(d).map(|s| s.preds.clone()).unwrap_or_default();
            let (sc, quantified) = self.quantify(&ty, fv, fixed, Some((*d, &own)));
            owned.extend(quantified.iter().filter_map(|t| if let Ty::Var(v) = t { Some(*v) } else { None }));
            if let Ty::Fn(_, _, row) = &sc.ty {
                self.out.fn_rows.insert(*d, (**row).clone());
            }
            self.out.schemes.insert(*d, sc);
            self.out.generic_vars.insert(*d, quantified);
        }
        owned
    }

    /// In a recursive group every use is at the group's own type, so a
    /// definition can mention a variable that only another member's scheme
    /// quantifies, because nothing in the definition fixes it (`g(n - 1,
    /// [])`). That variable is an unknown of the definition, settled as an
    /// unknown outside a group is: by its defaults, as ambiguous, or as
    /// `()`. It can't be bound, since another member is generic in it, so
    /// the definition's goals and predicates get a variable of their own
    /// for it (`unknown_of`). `members` are the definitions with the
    /// variables each may quantify; returns the new variables, which no
    /// scheme may take.
    fn separate_unknowns(&mut self, members: &[(DefId, Option<(Ty, Vec<u32>)>)]) -> Vec<u32> {
        let group: HashSet<u32> = members.iter().filter_map(|(_, m)| m.as_ref()).flat_map(|(_, fv)| fv.iter().copied()).collect();
        let own: HashMap<DefId, Vec<u32>> = members.iter().map(|(d, m)| (*d, m.as_ref().map(|(_, fv)| fv.clone()).unwrap_or_default())).collect();
        let own_of = |d: Option<DefId>| d.and_then(|d| Some((d, own.get(&d)?)));
        let mut wanted = std::mem::take(&mut self.wanted);
        for w in &mut wanted {
            if let Some((d, own)) = own_of(w.def) {
                w.ty = self.rename_unknowns(d, own, &group, &w.ty);
            }
        }
        self.wanted = wanted;
        let (mut preds, mut assoc) = (std::mem::take(&mut self.deferred_preds), std::mem::take(&mut self.assoc_deferred));
        for (p, _, _, d) in preds.iter_mut().chain(assoc.iter_mut()) {
            if let Some((d, own)) = own_of(*d) {
                *p = p.map(&mut |t| self.rename_unknowns(d, own, &group, t));
            }
        }
        (self.deferred_preds, self.assoc_deferred) = (preds, assoc);
        let unknowns = members.iter().filter_map(|(d, _)| self.out.group_unknowns.get(d)).flatten();
        unknowns.filter_map(|(_, u)| if let Ty::Var(x) = u { Some(*x) } else { None }).collect()
    }

    /// `t` with each variable of `group` that `own` lacks replaced by
    /// definition `d`'s unknown for it.
    fn rename_unknowns(&mut self, d: DefId, own: &[u32], group: &HashSet<u32>, t: &Ty) -> Ty {
        self.s.zonk(t).map_vars(&mut |x| match x {
            Ty::Var(v) if group.contains(v) && !own.contains(v) => Some(self.unknown_of(d, *v)),
            _ => None,
        })
    }

    /// Definition `d`'s own variable for group variable `v`, which its
    /// scheme does not quantify (`separate_unknowns`). Lowering puts its
    /// solution for `v` in `d`'s body.
    fn unknown_of(&mut self, d: DefId, v: u32) -> Ty {
        let list = self.out.group_unknowns.entry(d).or_default();
        if let Some((_, u)) = list.iter().find(|(x, _)| *x == v) {
            return u.clone();
        }
        let u = self.s.fresh(self.s.var_kind(v));
        list.push((v, u.clone()));
        u
    }

    /// The type arguments of a use inside its target's group, now that the
    /// group is generalized. Recursion in a group is at the group's own
    /// type, so a use passes its target's quantified variables: the
    /// caller's own ones, or the caller's unknowns for those it does not
    /// quantify.
    fn group_use_args(&mut self, u: &GroupUse) -> Vec<Ty> {
        let vars = self.out.generic_vars.get(&u.target).cloned().unwrap_or_default();
        let own = u.caller.and_then(|c| self.out.generic_vars.get(&c)).cloned().unwrap_or_default();
        vars.iter()
            .map(|v| match (v, u.caller) {
                _ if own.contains(v) => v.clone(),
                (Ty::Var(x), Some(c)) => self.unknown_of(c, *x),
                (Ty::Var(x), None) => self.s.fresh(self.s.var_kind(*x)),
                _ => v.clone(),
            })
            .collect()
    }

    /// Each use inside its target's group asks for the target's bounds and
    /// predicates at its type arguments, as any use does; `asked` holds
    /// what earlier rounds asked. Says whether the caller may owe more:
    /// a new goal its scheme doesn't hold (on its unknowns, or one it
    /// lacks), or a predicate checked.
    fn ask_group_uses(&mut self, uses: &[GroupUse], asked: &mut Vec<(NodeId, Pred)>) -> bool {
        let mut more = false;
        for u in uses {
            let Some(sc) = self.out.schemes.get(&u.target).cloned() else { continue };
            let vars = self.out.generic_vars.get(&u.target).cloned().unwrap_or_default();
            let args = self.group_use_args(u);
            let name = self.r.def(u.target).name.clone();
            let site = self.site(u.id, UseAt::Expr, Role::Dict);
            for (tr, t) in &sc.bounds {
                let ty = t.instantiate(&args);
                let goal = Pred::Trait(*tr, ty.clone());
                if asked.contains(&(u.id, goal.clone())) {
                    continue;
                }
                more |= !self.def_scheme(u.caller).is_some_and(|(sc, vars)| self.holds(sc, vars, &goal));
                asked.push((u.id, goal));
                self.wanted.push(Wanted { tr: *tr, ty, span: u.span, source: u.source, def: u.caller, origin: Origin::Use(name.clone()), site, spent: Default::default() });
            }
            for p in &sc.preds {
                let at = p.map(&mut |t| t.instantiate(&args));
                if at == p.map(&mut |t| t.instantiate(&vars)) || asked.contains(&(u.id, at.clone())) {
                    continue;
                }
                asked.push((u.id, at.clone()));
                let saved = std::mem::replace(&mut self.def, u.caller);
                self.check_pred(&at, u.span, u.source);
                self.def = saved;
                more = true;
            }
        }
        more
    }

    /// `quantify`'s first step: grows `fv` and returns the predicates that
    /// become the scheme's.
    fn grow_vars(&self, fv: &mut Vec<u32>, fixed: &dyn Fn(u32) -> bool, own: Option<(DefId, &[Pred])>) -> Vec<Pred> {
        let mut pred_list: Vec<Pred> = Vec::new();
        let mut changed = true;
        while changed {
            changed = false;
            for (p, _, _, pdef) in self.assoc_deferred.iter().chain(self.deferred_preds.iter()) {
                let zp = p.map(&mut |t| self.s.zonk(t));
                let pvs = pred_vars(&self.s, &zp);
                let touches = pvs.iter().any(|v| fv.contains(v));
                let own_sig = own.is_some_and(|(d, sp)| {
                    *pdef == Some(d) && sp.iter().any(|sp| std::mem::discriminant(sp) == std::mem::discriminant(p) && self.s.zonk(sp.subject()) == self.s.zonk(p.subject()))
                });
                if touches || (own_sig && !pvs.is_empty()) {
                    for v in pvs {
                        if !fixed(v) && !fv.contains(&v) {
                            fv.push(v);
                            changed = true;
                        }
                    }
                    if !pred_list.contains(&zp) {
                        pred_list.push(zp);
                    }
                }
            }
        }
        pred_list
    }

    /// The scheme of `ty` over its variables `fv`: `fv` grows through the
    /// deferred predicates that touch it, to a fixed point, never taking a
    /// variable `fixed` holds; those predicates and the constraints left on
    /// a variable of `fv` become the scheme's. `own` is a definition and its
    /// signature predicates, which are kept even when they touch no
    /// variable of `fv`. Also returns the quantified variables, in `Gen`
    /// order. Top-level and local definitions both generalize through here.
    pub(super) fn quantify(&self, ty: &Ty, mut fv: Vec<u32>, fixed: &dyn Fn(u32) -> bool, own: Option<(DefId, &[Pred])>) -> (Scheme, Vec<Ty>) {
        let pred_list = self.grow_vars(&mut fv, fixed, own);
        // A goal left on the scheme's variables alone becomes a bound: one
        // on a variable (`Show[a]`), or one that waits to know which impl
        // applies (`T[Box[a]]`). Bounds are listed in the order the code
        // that asks for them runs (an operand before its operator), not the
        // order solving left the goals in.
        let mut asked: Vec<((SourceId, usize, std::cmp::Reverse<usize>), TraitId, Ty)> = Vec::new();
        for w in &self.wanted {
            let z = self.s.zonk(&w.ty);
            if self.only_on(&z, &fv) {
                let at = (w.source, w.span.end, std::cmp::Reverse(w.span.start));
                match asked.iter_mut().find(|(_, tr, t)| *tr == w.tr && *t == z) {
                    Some(b) => b.0 = b.0.min(at),
                    None => asked.push((at, w.tr, z)),
                }
            }
        }
        asked.sort_by_key(|b| b.0);
        let bounds: Vec<(TraitId, Ty)> = asked.into_iter().map(|(_, tr, t)| (tr, t)).collect();
        let quantified: Vec<Ty> = fv.iter().map(|v| Ty::Var(*v)).collect();
        let kinds: Vec<Kind> = fv.iter().map(|v| self.s.var_kind(*v)).collect();
        let map = |t: &Ty| -> Option<Ty> { quantified.iter().position(|x| x == t).map(|i| Ty::Gen(i as u32)) };
        let mut pr = TyPrinter::new(self.r, &self.s);
        let names: Vec<String> = quantified.iter().map(|t| pr.ty(t)).collect();
        let sc = Scheme {
            kinds,
            names,
            bounds: bounds.iter().map(|(t, b)| (*t, b.map_vars(&mut map.clone()))).collect(),
            preds: pred_list.iter().map(|p| p.map(&mut |t| t.map_vars(&mut map.clone()))).collect(),
            ty: ty.map_vars(&mut map.clone()),
        };
        (sc, quantified)
    }

    /// Does `t` have unknown parts, all of them among `vars`?
    fn only_on(&self, t: &Ty, vars: &[u32]) -> bool {
        let mut vs = Vec::new();
        self.s.free_vars(t, &mut vs);
        !vs.is_empty() && vs.iter().all(|v| vars.contains(v))
    }

    /// Drop the constraints on `vars`, now a scheme's: its bounds and
    /// predicates. A goal that became a bound is proved by it, as by a
    /// written one (`By::Given`): its use dispatches on the bound. A
    /// constraint is dropped only if the scheme of its definition holds it
    /// (`scheme_of`, with its quantified variables), so it must be built
    /// after everything that can add one.
    pub(super) fn drop_quantified_constraints(&mut self, vars: &[u32], scheme_of: &dyn Fn(&Self, Option<DefId>) -> Option<(Scheme, Vec<Ty>)>) {
        let (bounds, rest): (Vec<Wanted>, Vec<Wanted>) = std::mem::take(&mut self.wanted).into_iter().partition(|w| self.only_on(&self.s.zonk(&w.ty), vars));
        self.wanted = rest;
        for w in bounds {
            debug_assert!(scheme_of(self, w.def).is_some_and(|(sc, vs)| self.holds(&sc, &vs, &Pred::Trait(w.tr, w.ty.clone()))), "a dropped goal is not in its scheme");
            if let Some(s) = w.site {
                self.record_steps(s, w.def, vec![ProofStep { tr: w.tr, by: By::Given(w.tr, self.s.zonk(&w.ty)), role: s.role, reach: s.reach }]);
            }
        }
        let s = &self.s;
        let touches = |p: &Pred| pred_vars(s, p).iter().any(|v| vars.contains(v));
        for (p, _, _, d) in self.assoc_deferred.iter().chain(&self.deferred_preds).filter(|(p, ..)| touches(p)) {
            debug_assert!(scheme_of(self, *d).is_some_and(|(sc, vs)| self.holds(&sc, &vs, p)), "a dropped predicate is not in its scheme");
        }
        self.assoc_deferred.retain(|(p, _, _, _)| !touches(p));
        self.deferred_preds.retain(|(p, _, _, _)| !touches(p));
        let mut open = Vec::new();
        for t in &self.out.unasked {
            self.s.free_vars(t, &mut open);
        }
        self.out.unasked = open.into_iter().filter(|v| !vars.contains(v)).map(Ty::Var).collect();
    }

    /// Does scheme `sc`, at its quantified variables `vars`, have `p` as a
    /// bound or a predicate?
    fn holds(&self, sc: &Scheme, vars: &[Ty], p: &Pred) -> bool {
        let at = |t: &Ty| self.s.zonk(&t.instantiate(vars));
        match p.map(&mut |t| self.s.zonk(t)) {
            Pred::Trait(tr, t) => sc.bounds.iter().any(|(b, bt)| *b == tr && at(bt) == t),
            z => sc.preds.iter().any(|q| q.map(&mut |t| at(t)) == z),
        }
    }

    /// The scheme of top-level definition `d`, with its quantified variables.
    fn def_scheme(&self, d: Option<DefId>) -> Option<(&Scheme, &[Ty])> {
        let d = d?;
        Some((self.out.schemes.get(&d)?, self.out.generic_vars.get(&d)?))
    }

    /// The schemes and rows of `scc`'s earlier inference groups, once
    /// settling its effects has closed the declared rows they may end in and
    /// may have added a hidden label.
    fn finish_earlier_groups(&mut self, group: &[DefId], scc: &[DefId]) {
        for d in scc.iter().filter(|d| !group.contains(d) && !self.pre_schemes.contains_key(d)) {
            let Some(sc) = self.out.schemes.get_mut(d) else { continue };
            sc.ty = self.s.zonk(&sc.ty);
            for p in &mut sc.preds {
                *p = p.map(&mut |t| self.s.zonk(t));
            }
            if let Ty::Fn(_, _, row) = &sc.ty {
                self.out.fn_rows.insert(*d, (**row).clone());
            }
        }
    }

    /// Settle the divergence and foreign thread safety of recursive group
    /// `scc` once all of it is inferred.
    fn settle_group_effects(&mut self, scc: &[DefId]) {
        // Hidden `Diverge` inferred for unmarked private functions: one
        // diverging member makes the whole recursive group diverge.
        let scc_div_uses = std::mem::take(&mut self.scc_div_uses);
        self.settle_carries();
        for (d, dt) in &self.declared_tails {
            if self.s.zonk(&Ty::Var(*dt)).row_parts().0.iter().any(|(l, _)| l == DIVERGE) {
                self.needs_div.insert(*d);
            }
        }
        let any_div = !self.labels_off() && scc.iter().any(|d| self.needs_div.contains(d));
        if any_div {
            for d in scc {
                let Some(sig) = self.sigs.get(d).cloned() else { continue };
                if sig.div_infer {
                    self.needs_div.insert(*d);
                    let add = |t: &Ty| match t {
                        Ty::Fn(p, r, row) if !t.row_parts_fn_has(DIVERGE) => Ty::Fn(p.clone(), r.clone(), Box::new(Ty::RowExt(DIVERGE.into(), vec![], row.clone()))),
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
                    } else if let Some(sc) = self.out.schemes.get(d).cloned() {
                        // Generalized in an earlier inference group.
                        let ty = add(&self.s.zonk(&sc.ty));
                        self.out.schemes.insert(*d, Scheme { ty, ..sc });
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
        // A use of a private function the group turned out to make diverge.
        if any_div {
            for u in scc_div_uses {
                if !self.needs_div.contains(&u.target) {
                    continue;
                }
                self.source = u.source;
                let name = self.r.def(u.target).name.clone();
                // A closure's type may allow `Diverge`, unless it says
                // `total`; the effects of a function that must finish may
                // not.
                let or = if matches!(u.ctx, Some(EffCtx::Lambda(_))) { ", or allow `Diverge` in the expected function type (only if it isn't written `total`)" } else { "" };
                if u.is_call {
                    let msg = format!("`{name}` might not terminate.");
                    self.require_div_in(LoopKind::SccCall, &msg, u.span, &format!("declare `{name}` as `total fn`{or}"), &u.ambient, &u.ctx, u.div);
                } else if let Some(Ty::Fn(_, _, row)) = self.out.expr_types.get(&u.expr_id).map(|t| self.s.zonk(t)) {
                    if !self.settle_hidden_label(&row, DIVERGE) {
                        let msg = format!("`{name}` might not terminate, so it can't be used at a total function type.");
                        self.error("E_DIVERGENCE", u.span, msg).hint = Some(format!("Declare `{name}` as `total fn`{or}."));
                    }
                }
            }
        }
        // The effects a top-level `total fn` writes. (Those of a local
        // function are checked once its body is inferred; those of a method
        // and of a function type, which are always written, where they are
        // read.)
        for d in scc {
            let (Some(sig), Some(rw)) = (self.sigs.get(d), self.r.fn_decl(*d).and_then(|f| f.row.as_ref())) else { continue };
            if sig.total {
                let own = sig.row.clone();
                self.check_total_effects(self.r.def(*d).module, &own, rw.span);
            }
        }
        // Only now: a use above may still add `Diverge` to a tail.
        for (d, dt) in std::mem::take(&mut self.declared_tails) {
            let (labels, tail) = self.s.zonk(&Ty::Var(dt)).row_parts();
            self.check_declared_row(d, &labels, &tail);
            if let Ty::Var(v) = tail {
                let want = if !self.labels_off() && self.needs_div.contains(&d) && !labels.iter().any(|(l, _)| l == DIVERGE) {
                    Ty::RowExt(DIVERGE.into(), vec![], Box::new(Ty::RowEmpty))
                } else {
                    Ty::RowEmpty
                };
                self.s.bind_var(v, want);
            }
        }
        // Wave 6A F2: hidden `Foreign~unsync` inferred for named functions
        // (public or private, `total` or not) that reach a wrapper not
        // certified `thread_safe`; one such member taints the whole
        // recursive group, like `Diverge`. A use inside the group that saw
        // a member without it has inference run again (`infer_program`).
        if scc.iter().any(|d| self.needs_unsync.contains(d)) {
            let wrapper = scc.iter().find_map(|d| self.unsync_wrappers.get(&UnsyncOwner::Def(*d)).copied());
            self.label_group_unsync(scc, wrapper);
        }
    }

    /// The last word on the declared row of `d`: its body, now inferred,
    /// added `labels` and `tail` to it, which may be no more than the hidden
    /// `Diverge`. The row's tail refuses anything else where it happens
    /// ([`Subst::fresh_declared_tail`]), with a better message, so this
    /// reports only what got past that.
    fn check_declared_row(&mut self, d: DefId, labels: &[(String, Vec<Ty>)], tail: &Ty) {
        let mut extra: Vec<String> = labels.iter().filter(|(l, _)| l != DIVERGE).map(|(l, _)| label_name(l).to_string()).collect();
        if let Ty::Rigid(_) = tail {
            extra.push(self.show_row(tail));
        }
        if extra.is_empty() {
            return;
        }
        let r = self.r;
        let di = r.def(d);
        self.source = di.source;
        let span = r.fn_decl(d).map_or(di.span, |f| f.name_span);
        let list = extra.iter().map(|l| format!("`{l}`")).collect::<Vec<_>>().join(", ");
        let msg = format!("The body of `{}` needs {}, which its signature does not declare.", di.name, list);
        self.error("E_UNHANDLED_EFFECT", span, msg).hint = Some(format!("Handle {list} inside `{}`, or add {list} to its signature.", di.name));
    }

    /// Give every named function of recursive group `scc` the hidden
    /// `Foreign~unsync` label in its type (`wrapper` is for messages only).
    pub(super) fn label_group_unsync(&mut self, scc: &[DefId], wrapper: Option<DefId>) {
        let add = |t: &Ty| match t {
            Ty::Fn(p, r, row) if !t.row_parts_fn_has(FOREIGN_UNSYNC) => Ty::Fn(p.clone(), r.clone(), Box::new(Ty::RowExt(FOREIGN_UNSYNC.into(), vec![], row.clone()))),
            other => other.clone(),
        };
        for d in scc {
            if self.r.def(*d).kind != DefKind::Fn {
                continue;
            }
            self.needs_unsync.insert(*d);
            if let Some(w) = wrapper {
                self.unsync_wrappers.entry(UnsyncOwner::Def(*d)).or_insert(w);
            }
            if let Some((sc, rigid)) = self.pre_schemes.get(d).cloned() {
                let sc2 = Scheme { ty: add(&sc.ty), ..sc };
                self.out.schemes.insert(*d, sc2.clone());
                self.pre_schemes.insert(*d, (sc2, rigid));
            } else if let Some(m) = self.mono.get(d).cloned() {
                // Only the row is looked through: the parameters keep their
                // variables, so the group's later uses still meet them by
                // identity and not as a copy to unify part by part.
                if let Ty::Fn(p, r, row) = self.s.shallow(&m) {
                    if !self.s.zonk(&row).row_parts().0.iter().any(|(l, _)| l == FOREIGN_UNSYNC) {
                        self.mono.insert(*d, Ty::Fn(p, r, Box::new(Ty::RowExt(FOREIGN_UNSYNC.into(), vec![], row))));
                    }
                }
            } else if let Some(sc) = self.out.schemes.get(d).cloned() {
                let ty = add(&self.s.zonk(&sc.ty));
                self.out.schemes.insert(*d, Scheme { ty, ..sc });
            }
        }
    }

    /// Puts the hidden label `l` (`Diverge`, `Foreign~unsync`) in `row`,
    /// binding its open tail if need be. False when `row` is closed
    /// without it.
    fn settle_hidden_label(&mut self, row: &Ty, l: &str) -> bool {
        let (labels, tail) = self.s.zonk(row).row_parts();
        if labels.iter().any(|(x, _)| x == l) {
            return true;
        }
        let Ty::Var(v) = tail else { return false };
        let fresh = self.s.fresh_erow();
        self.s.bind_var(v, Ty::RowExt(l.into(), vec![], Box::new(fresh)));
        true
    }

    /// A trait law's function `d`: the law's trait, its parameter's name
    /// and the type that parameter stands for.
    pub(super) fn law_subject(&self, d: DefId) -> Option<(TraitId, String, Ty)> {
        let r = self.r;
        if !crate::resolve::is_law_fn(&r.def(d).name) {
            return None;
        }
        let b = r.fn_decl(d)?.bounds.first()?;
        let TypeExpr::Var(pn, _) = &b.ty else { return None };
        let tr = r.lookup_trait(r.def(d).module, &b.trait_name)?;
        let a = self.sigs.get(&d)?.scope.get(pn)?.clone();
        Some((tr, pn.clone(), a))
    }

    /// A trait law's function (`$law:T.name`, bound `T[a]`) states a law
    /// of every instance `a`. A call of `T`'s (or a supertrait's) methods
    /// that nothing else determines, such as `empty()` in
    /// `empty() == empty()`, is at the law's own instance; and a body that
    /// fixes `a` to one type is refused at the law.
    fn settle_trait_laws(&mut self, scc: &[DefId]) {
        let r = self.r;
        let mut pinned_any = false;
        for &d in scc {
            let (Some((tr, pn, a)), Some(f), Some(fty)) = (self.law_subject(d), r.fn_decl(d), self.mono.get(&d)) else { continue };
            let fty = fty.clone();
            let own = self.with_supers(vec![(tr, a.clone())]);
            let mut changed = true;
            while changed {
                changed = false;
                let mut sig_vars = Vec::new();
                self.s.free_vars(&self.s.zonk(&fty), &mut sig_vars);
                let pinned = self.wanted.iter().filter(|w| w.def == Some(d)).find_map(|w| match self.s.shallow(&w.ty) {
                    Ty::Var(v) if !sig_vars.contains(&v) => own.iter().find(|(t, _)| *t == w.tr).map(|(_, at)| (Ty::Var(v), at.clone(), w.span)),
                    _ => None,
                });
                if let Some((v, at, span)) = pinned {
                    self.unify_at(&v, &at, span);
                    changed = true;
                    pinned_any = true;
                }
            }
            let z = self.s.zonk(&a);
            if !matches!(z, Ty::Var(_) | Ty::Error) {
                let law = crate::resolve::law_of(&r.def(d).name).unwrap_or_default();
                let trait_name = r.trait_(tr).name.clone();
                let msg = format!("The law `{}` only type-checks when `{}` is `{}`, but a law of `{}` must hold for every instance.", law, pn, self.show(&z), trait_name);
                let span = f.span;
                self.error_in(r.def(d).module, "E_LAW_NOT_GENERIC", span, msg).hint = Some(format!("Use only what every instance of `{}` has: its methods (and its supertraits'), and traits the law's body can require of `{}`.", trait_name, pn));
                // Its wanted instances at that type, and every impl's
                // property, would only repeat the error.
                self.wanted.retain(|w| w.def != Some(d));
                self.mono.insert(d, Ty::Error);
            }
        }
        if pinned_any {
            self.solve();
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
        let pending_handles = std::mem::take(&mut self.pending_handles);
        for h in &pending_handles {
            self.source = h.source;
            let name = self.r.effect(h.eff).name.clone();
            let msg = match self.instantiated_effect_is_self_ref(h.eff, &h.eff_args) {
                polarity::SelfRef::No => continue,
                polarity::SelfRef::Yes => format!(
                    "Handling `{}` may not terminate: at this instantiation its operations can hand a function performing `{}` to the code that performs it, so a handler can loop forever.",
                    name, name
                ),
                polarity::SelfRef::TooLarge => format!(
                    "Handling `{}` may not terminate: the check of whether, at this instantiation, its operations can hand a function performing `{}` to the code that performs it gave up at its limits on how large the types it follows grow and how many it visits, so it cannot rule out a handler that loops forever.",
                    name, name
                ),
            };
            self.require_div_in(LoopKind::SelfRefEffect, &msg, h.span, &format!("do without handling `{name}` here"), &h.ambient, &h.ctx, h.div);
        }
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
            if report.budget_exceeded {
                let msg = format!(
                    "This `match` is too complex to check for exhaustiveness within the {} cell work budget, so I stopped checking it.",
                    exhaust::MAX_EXHAUST_WORK
                );
                let mut d = Diagnostic::error("E_MATCH_TOO_COMPLEX", m.source, m.span, msg);
                d.hint = Some("Split the match into smaller nested matches, or add a catch-all `_ => ...` arm.".into());
                self.diags.push(d);
            } else if let Some(w) = &report.missing {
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
            if report.budget_exceeded {
                let msg = format!("This pattern in a {} is too complex to check within the {} cell work budget.", p.what, exhaust::MAX_EXHAUST_WORK);
                self.error("E_MATCH_TOO_COMPLEX", p.pat.span, msg);
            } else if let Some(w) = report.missing {
                let msg = format!("This pattern in a {} can fail to match: `{}` isn't covered. Use `match` for patterns that can fail.", p.what, w);
                let code = if p.what == "parameter" { "E_REFUTABLE_PARAM" } else { "E_REFUTABLE_PATTERN" };
                let d = self.error(code, p.pat.span, msg);
                d.witness = Some(w);
            }
        }
    }


    // -----------------------------------------------------------------------
    // Program completion

    fn finish_program(&mut self) {
        self.settle_literal_shapes();
        self.default_residual(&|_| false);
        self.retry_assoc();
        self.retry_deferred_preds();
        self.check_row_reorders();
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
        for wt in self.out.written_types.values_mut() {
            wt.zonk(&mut z);
        }
        for wr in self.out.written_rows.values_mut() {
            wr.zonk(&mut z);
        }
        for wbs in self.out.written_where.values_mut() {
            for wb in wbs {
                wb.zonk(&mut z);
            }
        }
        let index = self.r.trait_named("Index");
        for (id, t) in std::mem::take(&mut self.element_reads) {
            if index.is_some_and(|tr| tables::builtin_instance(self.r, tr, &z(&t)).is_some()) {
                self.out.part_reads.insert(id);
            }
        }
        for i in self.out.insts.values_mut() {
            i.ty = z(&i.ty);
            for a in &mut i.args {
                *a = z(a);
            }
        }
        // Every use of a generic definition or trait method records one
        // type argument for each variable of its scheme.
        debug_assert!(
            self.diags.iter().any(|d| d.is_error())
                || self.out.insts.iter().all(|(_, i)| {
                    let sc = match i.target {
                        Target::Value(ValueRef::Def(d)) => self.out.schemes.get(&d),
                        Target::Value(ValueRef::Method(tr, m)) => self.out.method_schemes.get(&(tr, m)),
                        _ => None,
                    };
                    sc.is_none_or(|sc| sc.kinds.len() == i.args.len())
                }),
            "a use records too few or too many type arguments"
        );
        // A boundary conversion whose error type settled to `Error` is the
        // identity: it is no conversion at all.
        if let Some(e) = self.std_type("Error") {
            let err = Ty::Con(TyCon::Adt(e), vec![]);
            for ws in self.out.throw_conversions.values_mut().chain(self.out.throw_witnesses.values_mut()) {
                ws.retain(|t| z(t) != err);
            }
            self.out.throw_conversions.retain(|_, ws| !ws.is_empty());
            self.out.throw_witnesses.retain(|_, ws| !ws.is_empty());
        }
        for (ty, span, source) in std::mem::take(&mut self.ffi_close_sites) {
            let z = self.s.zonk(&ty);
            if !self.is_foreign_handle(&z) && !matches!(z, Ty::Error) {
                self.diags.push(Diagnostic::error(
                    "E_EXTERN_TYPE",
                    source,
                    span,
                    "`ffi::close` takes a foreign handle (a `type T drop f` declared in `extern \"C\"`).",
                ));
            }
        }
        for (x, spec, source) in std::mem::take(&mut self.fmt_spec_sites) {
            let Some(ty) = self.out.expr_types.get(&x.id) else { continue };
            let kind = crate::fmt_spec::FmtTypeKind::of(ty);
            // A spec on a type parameter is an obligation of `total fn` (contracts).
            if kind == crate::fmt_spec::FmtTypeKind::Unknown {
                continue;
            }
            if let Err(reason) = crate::fmt_spec::validate_spec_str(spec, kind) {
                let shown = self.show(ty);
                self.diags.push(
                    Diagnostic::error(
                        "E_FORMAT_SPEC",
                        source,
                        x.span,
                        format!("The format specifier `{spec}` doesn't fit {}, which has type `{shown}`: {reason}.", crate::fmt_spec::operand_label(x)),
                    )
                    .with_hint(format!("Specifiers that fit `{shown}` include {}.", kind.examples())),
                );
            }
        }
        for &(site, args, source) in &self.slice_sites {
            if let Some(msg) = self.slice_error(site, args) {
                self.diags.push(Diagnostic::error("E_TYPE_MISMATCH", source, site.span, msg));
            }
        }
        for t in self.out.def_types.values_mut() {
            *t = z(t);
        }
        self.diags.extend(self.tensor_diagnostics());
        for t in self.out.impl_assoc.values_mut() {
            *t = z(t);
        }
        for (a, b) in self.out.with_info.values_mut() {
            *a = z(a);
            *b = z(b);
        }
        for c in self.out.coercions.values_mut().flatten() {
            for l in c.amb.iter_mut().chain(c.callee.iter_mut().map(|(l, _)| l)) {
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
        if let Some(d) = r.entry_main() {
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
                            && !r.effect_by_label(l).is_some_and(|e| {
                                let ei = r.effect(e);
                                ei.host || (ei.name == "Throw" && r.modules[ei.module].is_std())
                            })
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
                        if let Some(i) = &l.instance {
                            go(i, out);
                        }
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

/// The free variables of a predicate's types.
pub(super) fn pred_vars(s: &Subst, p: &Pred) -> Vec<u32> {
    let mut vs = Vec::new();
    match p {
        Pred::AssocEq(_, a, _, b) | Pred::Carries(a, b) => {
            s.free_vars(a, &mut vs);
            s.free_vars(b, &mut vs);
        }
        other => s.free_vars(other.subject(), &mut vs),
    }
    vs
}

/// What two different types share at run time ([`run_time_alike`]).
enum Alike {
    Int,
    F32,
    Tensor,
    Fn,
    Handle,
}

/// The first parts at which two label argument lists differ, with what
/// both are at run time, when that is one of the [`Alike`] cases and the
/// lists have no variables but in a capability handle's type arguments,
/// which the running program does not keep. Lists without variables that
/// the run time cannot tell apart differ only in such parts.
fn run_time_alike(r: &Resolved, a: &[Ty], b: &[Ty]) -> Option<(Ty, Ty, Alike)> {
    fn has_vars(t: &Ty) -> bool {
        match t {
            Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) => true,
            Ty::Con(TyCon::Cap(_), _) => false,
            Ty::Con(_, xs) | Ty::Tuple(xs) => xs.iter().any(has_vars),
            Ty::Fn(ps, ret, e) => ps.iter().any(has_vars) || has_vars(ret) || has_vars(e),
            Ty::Record(row) => has_vars(row),
            Ty::RowExt(_, xs, rest) => xs.iter().any(has_vars) || has_vars(rest),
            Ty::RowEmpty | Ty::Error => false,
        }
    }
    fn first<'t>(a: &'t Ty, b: &'t Ty) -> Option<(&'t Ty, &'t Ty)> {
        let all = |xs: &'t [Ty], ys: &'t [Ty]| xs.iter().zip(ys).find_map(|(x, y)| first(x, y));
        match (a, b) {
            _ if a == b => None,
            (Ty::Con(c1, x), Ty::Con(c2, y)) if c1 == c2 && !matches!(c1, TyCon::Tensor | TyCon::Cap(_)) && x.len() == y.len() => all(x, y),
            (Ty::Tuple(x), Ty::Tuple(y)) if x.len() == y.len() => all(x, y),
            (Ty::Fn(p1, r1, _), Ty::Fn(p2, r2, _)) if p1.len() == p2.len() => all(p1, p2).or_else(|| first(r1, r2)).or(Some((a, b))),
            _ => Some((a, b)),
        }
    }
    if a.len() != b.len() || a.iter().chain(b).any(has_vars) {
        return None;
    }
    let (u, v) = a.iter().zip(b).find_map(|(x, y)| first(x, y))?;
    let carried = |c: &TyCon| match c {
        TyCon::Cap(e) if crate::tensor::lang::is_device_session(r, *e) => TyCon::Int,
        c => c.carried_as(),
    };
    let alike = match (u, v) {
        (Ty::Con(c1, _), Ty::Con(c2, _)) if carried(c1) == TyCon::Int && carried(c2) == TyCon::Int => Alike::Int,
        (Ty::Con(c1, _), Ty::Con(c2, _)) if carried(c1) == TyCon::F32 && carried(c2) == TyCon::F32 => Alike::F32,
        (Ty::Con(TyCon::Tensor, _), Ty::Con(TyCon::Tensor, _)) => Alike::Tensor,
        (Ty::Fn(p1, r1, _), Ty::Fn(p2, r2, _)) if p1 == p2 && r1 == r2 => Alike::Fn,
        (Ty::Con(TyCon::Cap(e1), _), Ty::Con(TyCon::Cap(e2), _)) if e1 == e2 => Alike::Handle,
        _ => return None,
    };
    Some((u.clone(), v.clone(), alike))
}
