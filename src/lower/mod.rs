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
use crate::infer::{match_gen, Instance, Target, Typed};
use crate::resolve::{CtorId, DefId, DefKind, EffectId, LocalId as RLocal, Res, Resolved, TraitId, TypeId, ValueRef};
use crate::span::Span;
use crate::types::{label_display, Kind, Ty, TyCon};
use crate::infer::Inst;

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

/// [`lower_program_rooted`], also returning where each function's
/// signature carries an `F16` / `BF16` scalar (v1.1: kernel export traces
/// those at their own dtype).
pub(crate) fn lower_program_halves(c: &Checked, release: bool, verify_proved: bool, roots: &[DefId]) -> Result<(Program, ad_pass::HalfTable), Vec<Diagnostic>> {
    if !c.ok() {
        return Err(c.errors().cloned().collect());
    }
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
        let spans = std::mem::take(&mut l.ad_spans);
        // rc2 (Fable H1): the instances of `@exact` functions; a derivative
        // they run must not bring in a fast contraction either.
        let exact: HashSet<DefId> = crate::tensor_attrs::attributed(l.r, ast::AttrKind::Exact).into_iter().collect();
        let exact_roots: Vec<FnId> = l
            .instances
            .iter()
            .filter(|(k, _)| k.split('|').next().and_then(|n| n.parse::<u32>().ok()).is_some_and(|n| exact.contains(&DefId(n))))
            .map(|(_, f)| *f)
            .collect();
        let mut halves = std::mem::take(&mut l.halves);
        let d = ad_pass::resolve_ad(&mut l.prog, &unbounded, &spans, &exact_roots, &mut halves);
        l.halves = halves;
        l.diags.extend(d);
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
                .filter(|d| !l.t.schemes.get(&d.id).is_some_and(|sc| sc.kinds.iter().any(|k| !k.is_row())))
                .filter_map(|d| {
                    let fid = l.instances.get(&format!("{}|", d.id.0)).copied()?;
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
    if !l.diags.is_empty() {
        return Err(l.diags);
    }
    let prog = l.prog;
    if let Err(errs) = verify(&prog) {
        let entry = c.entry;
        return Err(errs.into_iter().map(|e| Diagnostic::error("E_INTERNAL_IR", entry, Span::DUMMY, format!("internal error: invalid Core IR: {}", e))).collect());
    }
    Ok((prog, l.halves))
}

type Binds = Vec<(LocalId, IrType, IrRhs)>;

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
    PolyLocalFn { captures: Vec<NodeId>, token: u32 },
    /// A `var` crossing a `with` continuation (Fable Twist B): read and
    /// written through the scoped state handler whose handle is bound at
    /// `key`.
    Cell { key: NodeId, effect: EffectIdx, get: u32, set: u32, ty: IrType },
}

/// How control leaves a `with` continuation (`break`, `continue`,
/// `return`): the abortive operation `op` of the site's scoped handler.
#[derive(Clone, Debug)]
struct Escape {
    key: NodeId,
    effect: EffectIdx,
    op: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum RecTarget {
    Def(DefId),
    Local(NodeId),
}

#[derive(Clone, Debug)]
struct Measure {
    func: FnId,
    /// Env key holding the current measure value.
    key: NodeId,
    target: RecTarget,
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
    source: u32,
    next: u32,
    env: HashMap<NodeId, Bind>,
    /// Generic variable (rigid?, id) → concrete type for this instance.
    mono: HashMap<(bool, u32), Ty>,
    measure: Option<Measure>,
    /// Keys of the local-`fn` bindings in `env` (possibly repeated), so a
    /// lifted child copies them without scanning every local (each lift
    /// would otherwise cost O(locals): quadratic in long functions).
    fn_keys: Vec<NodeId>,
    /// `var` binders (and handler clause state): every read copies.
    vars: HashSet<NodeId>,
    /// Enclosing structured loops, innermost last.
    loops: Vec<u32>,
    /// The loop a `return` breaks out of.
    ret_loop: Option<u32>,
    /// Inside a `with` continuation that control may leave.
    escape: Option<Escape>,
    /// Keys of the `Bind::Cell` bindings in `env` (copied into lifted
    /// children like `fn_keys`).
    cell_keys: Vec<NodeId>,
}

impl FnCx {
    fn fresh(&mut self) -> LocalId {
        let l = LocalId(self.next);
        self.next += 1;
        l
    }
}

struct Pending {
    fid: FnId,
    def: DefId,
    args: Vec<Ty>,
}

pub struct Lowerer<'r> {
    r: &'r Resolved,
    t: &'r Typed,
    prog: Program,
    type_map: HashMap<TypeId, TypeIdx>,
    /// Every concrete argument list each generic data type is lowered at,
    /// and those a structural compare/show site can reach (see
    /// `check_core_insts`).
    adt_insts: std::cell::RefCell<HashMap<TypeIdx, Vec<Vec<IrType>>>>,
    cmp_insts: HashMap<TypeIdx, Vec<Vec<IrType>>>,
    /// Core impls registered for one instantiation of a generic type
    /// (`impl Eq[Box[Int]]`): type, its arguments, the impl's def, and
    /// whether only the law harness asked for it.
    inst_impls: Vec<(TypeIdx, Vec<IrType>, DefId, bool)>,
    effect_map: HashMap<EffectId, EffectIdx>,
    instances: HashMap<String, FnId>,
    wrappers: HashMap<String, FnId>,
    globals: HashMap<DefId, GlobalId>,
    queue: VecDeque<Pending>,
    names: HashMap<String, u32>,
    status: HashMap<(DefId, usize), ContractStatus>,
    diags: Vec<Diagnostic>,
    /// Instances created per definition (review F9).
    instance_counts: HashMap<DefId, usize>,
    /// Stand-in returned once instantiation has failed (lowering then stops).
    mono_failed: Option<FnId>,
    /// Generalized local `fn` binder → its declaration (review S13).
    poly_decls: HashMap<NodeId, &'r FnDecl>,
    /// (binding token, instantiation) → lifted instance.
    poly_insts: HashMap<(u32, String), FnId>,
    poly_tokens: u32,
    /// Handler state: each operation clause's `resume` binder → that
    /// clause's state binder (a clause-scoped `var`: SSA-rebound when only
    /// the clause's top-level statements assign it, a mutable slot
    /// otherwise; `resume(v)` passes its current value on).
    resume_state: HashMap<NodeId, NodeId>,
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
    /// Lowered trait default methods, by trait, method and instance.
    defaults: HashMap<String, FnId>,
    /// v0.8: `multi` operations (effect, op) whose result ranges over an
    /// unbounded type (exact AD cannot enumerate them).
    unbounded_multi: std::collections::HashSet<(u32, u32)>,
    /// v0.8: the source span of each `ad::*` call, by (function, local).
    ad_spans: HashMap<(String, u32), Span>,
    /// v1.1: the `F16` / `BF16` scalars of each lowered function's
    /// signature (Core IR carries them at `F32`).
    halves: ad_pass::HalfTable,
}

impl<'r> Lowerer<'r> {
    fn new(c: &'r Checked) -> Lowerer<'r> {
        let status = c.contracts.iter().map(|x| ((x.def, x.index), x.status)).collect();
        Lowerer {
            r: &c.resolved,
            t: &c.typed,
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
                device: Default::default(),
                entry_reads_args: crate::tools::main_effects(c).iter().any(|l| l == "Args"),
                ffi: Default::default(),
            },
            type_map: HashMap::new(),
            adt_insts: Default::default(),
            cmp_insts: HashMap::new(),
            inst_impls: Vec::new(),
            effect_map: HashMap::new(),
            unbounded_multi: Default::default(),
            ad_spans: HashMap::new(),
            instances: HashMap::new(),
            wrappers: HashMap::new(),
            globals: HashMap::new(),
            queue: VecDeque::new(),
            names: HashMap::new(),
            status,
            diags: Vec::new(),
            instance_counts: HashMap::new(),
            mono_failed: None,
            shared_exports: false,
            extra_roots: Vec::new(),
            poly_decls: HashMap::new(),
            poly_insts: HashMap::new(),
            poly_tokens: 0,
            resume_state: HashMap::new(),
            release: false,
            verify_proved: false,
            proved_domain: HashMap::new(),
            next_loop: 0,
            next_synth: 0,
            defaults: HashMap::new(),
            halves: HashMap::new(),
        }
    }
}
