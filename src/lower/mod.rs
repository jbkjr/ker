//! Lowering a checked program to the frozen [`core_ir`](crate::core_ir):
//! monomorphization, A-normalization, closure conversion (lambdas, local
//! functions, handler bodies and clauses), decision-tree compilation of
//! pattern matches, trait-method resolution and contract checks.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::ast::{self, *};
use crate::contracts::{ContractStatus, DomainKind};
use crate::core_ir::*;
use crate::core_ir::{ContractKind, Handler as IrHandler, OpClause};
use crate::ast::Handler;
use crate::diag::Diagnostic;
use crate::driver::Checked;
use crate::infer::{match_head, Instance, Target, Typed};
use crate::resolve::{CallableId, CtorId, DefId, DefKind, EffectId, LocalId as RLocal, Res, Resolved, TraitId, TypeId, ValueRef};
use crate::span::Span;
use crate::types::{label_display, Kind, Ty, TyCon};
use crate::infer::Inst;

mod invariant;
mod mono;
mod expr;
mod matching;
mod handlers;
mod desugar;
mod tensor;
mod ad_pass;
mod device;
mod kernels;
pub use kernels::{emit_kernels, emit_kernels_in, kernel_defs, kernel_defs_in, KernelMlir};

/// Maximum number of instances of one definition (guards polymorphic
/// recursion; review F9: counted per definition, not program-wide).
const MAX_INSTANCES: usize = 20_000;
/// Maximum nesting depth and size of one instance's type arguments
/// (review F2: `f((x, x), n - 1)` doubles its argument type at every level).
const MAX_MONO_TYPE_DEPTH: usize = 64;
const MAX_MONO_TYPE_NODES: usize = 4_096;

/// Lower a checked program. Fails when the program has errors.
pub fn lower_program(c: &Checked) -> Result<Program, Vec<Diagnostic>> {
    lower_program_with(c, false, false)
}

/// Lower a checked program for a build profile: `release` erases `spec`
/// contracts; `verify_proved` keeps the checks the prover discharged (as
/// `proved` checks, whose failure is a prover soundness bug).
pub fn lower_program_with(c: &Checked, release: bool, verify_proved: bool) -> Result<Program, Vec<Diagnostic>> {
    lower_program_rooted(c, release, verify_proved, &[])
}

/// v0.4 separate compilation: lower with `roots` (non-generic functions)
/// rooted as exports, so a package object compiles every function it owns
/// whether or not its own tests or `main` reach it.
pub fn lower_program_rooted(c: &Checked, release: bool, verify_proved: bool, roots: &[DefId]) -> Result<Program, Vec<Diagnostic>> {
    lower_program_halves(c, release, verify_proved, roots).map(|(p, _)| p)
}

/// The functions of `c` that compile on their own, called or not: every
/// `fn` outside the standard library whose type has no variables (a
/// generic or effect-polymorphic one is compiled where it is used, at the
/// types it is used at). A package object compiles those its package owns;
/// every command judges the effect labels of all of them
/// ([`lower_program_halves`]).
pub fn compiled_fns(c: &Checked) -> Vec<DefId> {
    c.resolved.defs.iter().filter(|d| !d.is_std && d.kind == DefKind::Fn && !c.typed.schemes.get(&d.id).is_some_and(|s| !s.kinds.is_empty())).map(|d| d.id).collect()
}

/// The refusals of effect labels in every function of [`compiled_fns`],
/// whether or not anything calls it, so that `check`, `run`, `test` and a
/// build of each package refuse the same functions. Only a handler clause
/// for an operation with type variables of its own can bring a label the
/// running program can't match, so a program without one is not lowered
/// again.
fn judge_labels(c: &Checked, release: bool, verify_proved: bool) -> Vec<Diagnostic> {
    if c.typed.op_vars.is_empty() {
        return Vec::new();
    }
    let mut l = Lowerer::new(c);
    l.release = release;
    l.verify_proved = verify_proved;
    l.declare();
    l.extra_roots = compiled_fns(c);
    l.roots();
    l.drain();
    l.diags.into_iter().filter(|d| d.code == "E_UNSUPPORTED_RUNTIME").collect()
}

/// [`lower_program_rooted`], also returning where each function's
/// signature carries an `F16` / `BF16` scalar (v1.1: kernel export traces
/// those at their own dtype).
pub(crate) fn lower_program_halves(c: &Checked, release: bool, verify_proved: bool, roots: &[DefId]) -> Result<(Program, ad_pass::HalfTable), Vec<Diagnostic>> {
    if !c.ok() {
        return Err(c.errors().cloned().collect());
    }
    let judged = judge_labels(c, release, verify_proved);
    let mut l = Lowerer::new(c);
    l.release = release;
    l.verify_proved = verify_proved;
    if verify_proved {
        l.proved_domain = c.obligations.proved_domain_checks();
    }
    l.declare();
    l.shared_exports = c.opts.shared_exports;
    l.extra_roots = roots.to_vec();
    l.roots();
    l.drain();
    l.check_core_insts();
    if l.diags.is_empty() {
        let unbounded = std::mem::take(&mut l.unbounded_multi);
        let spans = std::mem::take(&mut l.call_spans);
        // What each `@exact` and `@kernel` instance answers for, before
        // differentiation adds functions: a derivative an `@exact` one runs
        // must not bring in a fast contraction either.
        let roots = crate::tensor_attrs::roots(l.r, &l.callables, &l.attributed);
        let exact: Vec<FnId> = roots.iter().filter(|x| x.kind == AttrKind::Exact).flat_map(|x| x.fns.iter().copied()).collect();
        let mut halves = std::mem::take(&mut l.halves);
        let d = ad_pass::resolve_ad(&mut l.prog, &unbounded, &spans, &exact, &mut halves);
        l.halves = halves;
        l.diags.extend(d);
        if l.diags.is_empty() {
            let d = crate::tensor_attrs::check_instances(l.r, l.t, &l.prog, &l.callables, &roots, &spans);
            l.diags.extend(d);
        }
        // v1.1: a program that opens devices carries its pins and the
        // StableHLO of each kernel it compiles.
        // v1.2: a `--shared` library also bakes its entry module's non-generic
        // `@kernel` functions so C/Python embedders can run them via
        // `KerDeviceSession` without Ker-side `device::open`.
        let uses_dev = device::uses_device(&l.prog);
        let shared_kernels: Vec<(String, FnId)> = if l.diags.is_empty() && l.shared_exports {
            let entry = l.r.entry_module();
            l.r.defs
                .iter()
                .filter(|d| !d.is_std && d.kind == DefKind::Fn && d.module == entry && d.name != "main")
                .filter(|d| l.r.fn_decl(d.id).is_some_and(|f| f.attrs.iter().any(|a| a.kind == ast::AttrKind::Kernel)))
                .filter(|d| !l.t.schemes.get(&d.id).is_some_and(|sc| sc.kinds.iter().any(|k| *k != Kind::EffectRow)))
                .filter_map(|d| {
                    let fid = l.instances.get(&(d.id, vec![])).copied()?;
                    Some((d.qualified.clone(), fid))
                })
                .collect()
        } else {
            Vec::new()
        };
        if l.diags.is_empty() && (uses_dev || !shared_kernels.is_empty()) {
            l.prog.device.used = uses_dev;
            l.prog.device.names = c.device_names.clone();
            l.prog.device.pins = c.device_pins.clone();
            let (specs, d) = device::bake_kernels_with(&l.prog, &l.halves, &shared_kernels);
            l.prog.device.kernels = specs;
            l.diags.extend(d);
        }
    }
    if !l.diags.is_empty() || !judged.is_empty() {
        let mut diags = judged;
        for d in l.diags {
            if !diags.iter().any(|x| x.code == d.code && x.source == d.source && x.span == d.span && x.message == d.message) {
                diags.push(d);
            }
        }
        crate::diag::sort_diagnostics(&mut diags);
        return Err(diags);
    }
    let prog = l.prog;
    if let Err(errs) = verify(&prog) {
        let entry = c.entry;
        return Err(errs.into_iter().map(|e| Diagnostic::error("E_INTERNAL_IR", entry, Span::DUMMY, format!("internal error: invalid Core IR: {}", e))).collect());
    }
    Ok((prog, l.halves))
}

type Binds = Vec<(LocalId, IrType, IrRhs)>;

/// Whether a check after lowering may report `rhs` at its source call:
/// differentiation, and `@exact`'s calls through function values and into C.
fn reported_later(rhs: &IrRhs) -> bool {
    matches!(
        rhs,
        IrRhs::CallIndirect { .. } | IrRhs::Resume { .. } | IrRhs::Builtin { op: BuiltinOp::AdGrad | BuiltinOp::AdValueAndGrad | BuiltinOp::AdJvp | BuiltinOp::AdVjp | BuiltinOp::FfiClose, .. }
    )
}

fn wrap(binds: Binds, tail: IrExpr) -> IrExpr {
    binds.into_iter().rev().fold(tail, |body, (var, ty, rhs)| IrExpr::Let { var, ty, rhs, body: Box::new(body) })
}

#[derive(Clone, Debug)]
enum Bind {
    Local(LocalId, IrType),
    LocalFn { func: FnId, captures: Vec<NodeId> },
    /// A generalized local `fn` (review S13): lifted once per distinct
    /// instantiation, when first used. `token` identifies this binding
    /// (the same declaration lowered in another instance of the enclosing
    /// function gets a new one).
    PolyLocalFn { captures: Vec<NodeId>, cells: Vec<(NodeId, Bind)>, token: u32 },
    /// A `var` crossing a `with` continuation (Fable Twist B): read and
    /// written through the scoped state handler whose handle is bound at
    /// `key`.
    Cell { key: NodeId, effect: EffectIdx, get: u32, set: u32, ty: IrType },
}

/// How control leaves a `with` / `var_scope` continuation (`return`, `break`,
/// `continue`): each kind has its own typed abortive operation on the site's
/// scoped handler so payloads never pass through an erased slot.
#[derive(Clone, Debug)]
struct Escape {
    key: NodeId,
    effect: EffectIdx,
    ret_op: Option<(u32, IrType)>,
    break_op: Option<u32>,
    continue_op: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum RecTarget {
    Def(DefId),
    Local(NodeId),
}

impl RecTarget {
    /// Whether a call that calls `c` directly is a call of this function.
    fn is(self, c: crate::resolve::DirectCallee) -> bool {
        use crate::resolve::DirectCallee;
        matches!((self, c), (RecTarget::Def(a), DirectCallee::Def(b)) if a == b) || matches!((self, c), (RecTarget::Local(a), DirectCallee::Local(b)) if a == b)
    }
}

#[derive(Clone, Debug)]
struct Measure {
    func: FnId,
    /// Env key holding the current measure value.
    key: NodeId,
    target: RecTarget,
    /// The instance of the definition being lowered, whose measure `func`
    /// is (none for a local `fn`).
    instance: Option<FnId>,
    captures: Vec<NodeId>,
    message: String,
    blame: Span,
    /// `verify_proved` and the prover proved the measure decreases at
    /// every recursive call: its checks are `proved` checks.
    proved: bool,
}

struct FnCx {
    name: String,
    def: DefId,
    /// The callable whose code this function is (a lambda, handler piece
    /// or join point is its enclosing callable's), if any.
    callable: Option<CallableId>,
    source: u32,
    next: u32,
    env: HashMap<NodeId, Bind>,
    /// Generic variable (rigid?, id) → concrete type for this instance.
    mono: HashMap<(bool, u32), Ty>,
    /// The `decreases` measures in force, innermost last: a local `fn`
    /// checks its own and its enclosing functions' at direct calls of them.
    measures: Vec<Measure>,
    /// Keys of the local-`fn` bindings in `env` (possibly repeated), so a
    /// lifted child copies them without scanning every local (each lift
    /// would otherwise cost O(locals): quadratic in long functions).
    fn_keys: Vec<NodeId>,
    /// `var` binders (and handler clause state): every read copies.
    vars: HashSet<NodeId>,
    /// Enclosing structured loops, innermost last.
    loops: Vec<u32>,
    /// The loop a `return` breaks out of, and its expected value type.
    ret_loop: Option<(u32, IrType)>,
    /// Inside a `with` continuation that control may leave.
    escape: Option<Escape>,
    /// Keys of the `Bind::Cell` bindings in `env` (copied into lifted
    /// children like `fn_keys`).
    cell_keys: Vec<NodeId>,
    /// Types of emitted `LocalId`s in this function (for lifting call-site
    /// `Throw` conversion boundaries).
    local_tys: HashMap<LocalId, IrType>,
    /// Calls whose effect evidence and `Throw` conversions this function
    /// has applied (see `apply_evidence_and_throws`).
    ev_applied: HashSet<NodeId>,
}

impl FnCx {
    fn note_local(&mut self, l: LocalId, ty: IrType) {
        self.local_tys.insert(l, ty);
    }

    fn fresh_typed(&mut self, ty: IrType) -> LocalId {
        let l = LocalId(self.next);
        self.next += 1;
        self.local_tys.insert(l, ty);
        l
    }

    fn child(parent: &FnCx, name: String) -> Self {
        FnCx {
            name,
            def: parent.def,
            callable: parent.callable,
            source: parent.source,
            next: 0,
            env: HashMap::new(),
            mono: parent.mono.clone(),
            measures: Vec::new(),
            fn_keys: Vec::new(),
            vars: HashSet::new(),
            loops: Vec::new(),
            ret_loop: None,
            escape: None,
            cell_keys: Vec::new(),
            local_tys: HashMap::new(),
            ev_applied: HashSet::new(),
        }
    }
}

struct Pending {
    fid: FnId,
    def: DefId,
    args: Vec<Ty>,
    /// The function is the definition's `decreases` measure at these type
    /// arguments ([`Lowerer::measure_instance`]), not the definition.
    measure: bool,
}

pub struct Lowerer<'r> {
    r: &'r Resolved,
    t: &'r Typed,
    /// The data types with a hand-written `Eq`, `Ord` or `Show` impl, or
    /// `None` when the program has no such impl at all.
    structural_impl_adts: Option<HashSet<TypeId>>,
    prog: Program,
    type_map: HashMap<TypeId, TypeIdx>,
    /// Which parameters of each data type and effect are tensor parameters
    /// (see `IrType::IndexSet`).
    tp: crate::tensor::lang::TensorParams,
    /// Each run-time key of a core impl (data type, trait, Core IR
    /// arguments) that a structural site reaches (see `core_site`).
    core_keys: Vec<CoreKey>,
    effect_map: HashMap<EffectId, EffectIdx>,
    /// The std `Throw` effect (its Core IR index is `prog.throw_effect`).
    std_throw: Option<EffectId>,
    /// Specializations, by definition and `canon`ical type arguments.
    instances: HashMap<(DefId, Vec<Ty>), FnId>,
    /// The `decreases` measure of each instance asked for by a call at
    /// other type arguments ([`Lowerer::measure_instance`]).
    measure_instances: HashMap<FnId, FnId>,
    /// The function of each invariant clause (its expression's id) at
    /// `canon`ical type arguments, with the fields it takes.
    invariant_fns: HashMap<(NodeId, Vec<Ty>), (FnId, Vec<usize>)>,
    /// Closure wrappers, by value and `canon`ical use.
    wrappers: HashMap<(ValueRef, Ty, Vec<Ty>), FnId>,
    globals: HashMap<DefId, GlobalId>,
    queue: VecDeque<Pending>,
    names: HashMap<String, u32>,
    status: HashMap<(DefId, usize), ContractStatus>,
    /// The status of each invariant clause, by its expression's id.
    invariant_status: &'r HashMap<NodeId, ContractStatus>,
    diags: Vec<Diagnostic>,
    /// Instances created per definition (review F9).
    instance_counts: HashMap<DefId, usize>,
    /// Stand-in returned once instantiation has failed (lowering then stops).
    mono_failed: Option<FnId>,
    /// Generalized local `fn` binder → its declaration (review S13).
    poly_decls: HashMap<NodeId, &'r FnDecl>,
    /// (binding token, instantiation) → lifted instance.
    poly_insts: HashMap<(u32, Vec<Ty>), FnId>,
    poly_tokens: u32,
    /// Handler state: each operation clause's `resume` binder → that
    /// clause's state binder (a clause-scoped `var`: SSA-rebound when only
    /// the clause's top-level statements assign it, a mutable slot
    /// otherwise; `resume(v)` passes its current value on).
    resume_state: HashMap<NodeId, NodeId>,
    /// Captured copies of handler states (see [`Lowerer::freeze_state`]) →
    /// the state binder each one stands for inside the closure.
    frozen_state: HashMap<NodeId, NodeId>,
    /// Release build: `spec` contracts are erased.
    release: bool,
    /// Root the entry module's non-generic functions as exports.
    shared_exports: bool,
    /// v0.4: further definitions rooted as exports (a package object's
    /// non-generic functions).
    extra_roots: Vec<DefId>,
    /// Keep statically proved checks (marked `proved`).
    verify_proved: bool,
    /// `verify_proved` only: domain obligations (index, key, divisor,
    /// `array::dot` length, `assert`) the prover discharged, by expression
    /// and `DomainSite::sub`. Each gets a `proved` check right before the
    /// operation.
    proved_domain: HashMap<(NodeId, u32), DomainKind>,
    /// Next structured-loop id.
    next_loop: u32,
    /// Synthetic binder keys (counting down from `u32::MAX`).
    next_synth: u32,
    /// Lowered trait default methods, by trait, method, `canon`ical use type
    /// and scheme arguments.
    defaults: HashMap<(TraitId, u32, Ty, Vec<Ty>), FnId>,
    /// v0.8: `multi` operations (effect, op) whose result ranges over an
    /// unbounded type (exact AD cannot enumerate them).
    unbounded_multi: std::collections::HashSet<(u32, u32)>,
    /// The span of the source expression being lowered.
    at: Span,
    /// The source span of each call a check after lowering may report, by
    /// (function, local): `ad::*` calls, calls through a function value or
    /// continuation, and `ffi::close` ([`reported_later`]).
    call_spans: HashMap<(String, u32), Span>,
    /// v1.1: the `F16` / `BF16` scalars of each lowered function's
    /// signature (Core IR carries them at `F32`).
    halves: ad_pass::HalfTable,
    /// Lowered `@exact` and `@kernel` function instances (defs, impls,
    /// trait defaults, locals), each with its attribute.
    attributed: Vec<(FnId, AttrKind)>,
    /// The callable each function's code comes from ([`FnCx::callable`]).
    callables: HashMap<FnId, CallableId>,
}

fn structural_impl_adts(r: &Resolved, t: &Typed) -> Option<HashSet<TypeId>> {
    let impls: Vec<_> = r.impls.iter().filter(|i| i.trait_id.is_some_and(|tid| r.trait_(tid).structural)).collect();
    if impls.is_empty() {
        return None;
    }
    Some(
        impls
            .iter()
            .filter_map(|i| match &t.impl_heads.get(&i.id)?.ty {
                Ty::Con(TyCon::Adt(tid), _) => Some(*tid),
                _ => None,
            })
            .collect(),
    )
}

/// A data type, core trait and Core IR arguments that structural sites
/// reach: the surface instantiations reaching it (each `canon`ical), and
/// the impl registered for it, if any.
#[derive(Clone)]
struct CoreKey {
    ty: TypeIdx,
    trait_: CoreTrait,
    args: Vec<IrType>,
    surfaces: Vec<Ty>,
    imp: Option<DefId>,
}

impl<'r> Lowerer<'r> {
    fn new(c: &'r Checked) -> Lowerer<'r> {
        let status = c.contracts.iter().map(|x| ((x.def, x.index), x.status)).collect();
        Lowerer {
            r: &c.resolved,
            t: &c.typed,
            structural_impl_adts: structural_impl_adts(&c.resolved, &c.typed),
            prog: Program {
                types: vec![],
                effects: vec![],
                functions: vec![],
                globals: vec![],
                tests: vec![],
                props: vec![],
                entry: None,
                source_digest: c.sources.get(c.entry).sha256_digest().to_string(),
                sources: c.sources.files().iter().map(|f| f.name.clone()).collect(),
                core_impls: vec![],
                exports: vec![],
                export_surfaces: std::collections::BTreeMap::new(),
                device: Default::default(),
                entry_reads_args: crate::tools::main_effects(c).iter().any(|l| l == "Args"),
                ffi: Default::default(),
                throw_effect: None,
                checks: HashMap::new(),
            },
            type_map: HashMap::new(),
            tp: Default::default(),
            core_keys: Vec::new(),
            effect_map: HashMap::new(),
            std_throw: None,
            unbounded_multi: Default::default(),
            at: Span::DUMMY,
            call_spans: HashMap::new(),
            instances: HashMap::new(),
            measure_instances: HashMap::new(),
            invariant_fns: HashMap::new(),
            wrappers: HashMap::new(),
            globals: HashMap::new(),
            queue: VecDeque::new(),
            names: HashMap::new(),
            status,
            invariant_status: &c.invariants,
            diags: Vec::new(),
            instance_counts: HashMap::new(),
            mono_failed: None,
            shared_exports: false,
            extra_roots: Vec::new(),
            poly_decls: HashMap::new(),
            poly_insts: HashMap::new(),
            poly_tokens: 0,
            resume_state: HashMap::new(),
            frozen_state: HashMap::new(),
            release: false,
            verify_proved: false,
            proved_domain: HashMap::new(),
            next_loop: 0,
            next_synth: 0,
            defaults: HashMap::new(),
            halves: HashMap::new(),
            attributed: Vec::new(),
            callables: HashMap::new(),
        }
    }
}
