//! Static contract analysis: a small interval/constant abstract interpreter.
//!
//! Every `requires`/`ensures` and every `invariant` of a type gets a
//! [`ContractStatus`]:
//! * `Proved`: always true under the function's preconditions (an
//!   invariant: whatever the fields are); erased.
//! * `RuntimeCheck`: unknown statically; checked at run time.
//! * `FailedStatic`: provably false; reported as an error.
//!
//! Call sites are checked too: a call whose constant arguments violate the
//! callee's `requires` is an error at the call (the caller is to blame).

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::infer::Typed;
use crate::resolve::{type_invariants, CallableId, CtorId, DefId, DefKind, LocalId, MustFinish, Res, Resolved, UseAt, ValueRef};
use crate::span::{SourceId, SourceMap, Span};
use crate::totality::Child;

mod env;
mod obligations;
mod prover;

use env::*;
use obligations::*;
use prover::*;

pub(crate) use obligations::is_builtin_len_call;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractStatus {
    Proved,
    RuntimeCheck,
    FailedStatic,
}

impl ContractStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            ContractStatus::Proved => "proved",
            ContractStatus::RuntimeCheck => "runtime-check",
            ContractStatus::FailedStatic => "failed-static",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ContractReport {
    pub def: DefId,
    pub fn_name: String,
    /// Index into the function's `contracts`.
    pub index: usize,
    pub kind: ContractKind,
    pub source: SourceId,
    pub span: Span,
    pub status: ContractStatus,
    pub detail: String,
}

/// The kind of a domain obligation: a condition an operation needs to not
/// trap (an index in bounds, a key present, a non-zero divisor, ...).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DomainKind {
    /// `xs[i]` on an `Array` (`0 <= i and i < len(xs)`).
    ArrayIndex,
    /// `d[k]` on a `Dict` / `SortedDict`, or a generic `Index` read (`d.has(k)`).
    KeyIndex,
    /// `a % b`, `int::quot(a, b)`, `int::rem(a, b)` (`b != 0`).
    Divisor,
    /// `array::dot(a, b)` (`len(a) == len(b)`).
    DotLength,
    /// A callee's `requires` at a call site.
    CalleeRequires,
    /// An `assert`.
    Assert,
    /// `str::slice(s, a, b)` (`0 <= a <= b <= str::char_len(s)`).
    StrSlice,
    /// `str::split(s, sep)` (`sep` non-empty).
    Separator,
    /// `bit_shl(x, n)` / `bit_shr(x, n)` (`0 <= n < 64`).
    ShiftAmount,
}

impl DomainKind {
    pub fn as_str(self) -> &'static str {
        match self {
            DomainKind::ArrayIndex => "array-index",
            DomainKind::KeyIndex => "key-index",
            DomainKind::Divisor => "divisor",
            DomainKind::DotLength => "dot-length",
            DomainKind::CalleeRequires => "callee-requires",
            DomainKind::Assert => "assert",
            DomainKind::StrSlice => "str-slice",
            DomainKind::Separator => "separator",
            DomainKind::ShiftAmount => "shift-amount",
        }
    }
}

/// One domain obligation site met while checking a definition's body.
///
/// `proved` means the prover discharged the obligation statically: only
/// obligations inside a `total fn` (or a `total` local `fn`, or a lambda in
/// one) are attempted. Every site in a plain `fn` is unproved and stays a
/// run-time check. A site visited more than once is proved only when every
/// visit proved it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainSite {
    /// The definition whose body (including nested lambdas and local `fn`s) holds the site.
    pub def: DefId,
    /// The expression performing the operation (`xs[i]`, `a % b`, the call).
    pub node: NodeId,
    pub kind: DomainKind,
    /// Distinguishes several obligations at one node: the `requires` index
    /// for [`DomainKind::CalleeRequires`], `1 + segment` for an index in an
    /// assignment target (`xs[i] = v`), otherwise 0.
    pub sub: u32,
    pub proved: bool,
}

/// Every domain obligation site of a program, in the order the prover met them.
#[derive(Clone, Debug, Default)]
pub struct ObligationReport {
    pub sites: Vec<DomainSite>,
}

impl ObligationReport {
    /// Statically proved obligations that `--contracts=verify-proved`
    /// re-checks at run time, by `(expression, sub)`: index and key reads
    /// (`sub == 0`) and assignment-target indices (`sub == 1 + segment`,
    /// `xs[i] = v`, `d[k] += v`, ...), divisors, `array::dot` lengths and
    /// `assert`s. (A proved callee `requires` is re-checked in the callee,
    /// whose contract is then `Proved`; a proved `decreases` measure is
    /// marked from its contract report.)
    pub fn proved_domain_checks(&self) -> HashMap<(NodeId, u32), DomainKind> {
        self.sites
            .iter()
            .filter(|s| s.proved && matches!(s.kind, DomainKind::ArrayIndex | DomainKind::KeyIndex | DomainKind::Divisor | DomainKind::DotLength | DomainKind::Assert))
            .map(|s| ((s.node, s.sub), s.kind))
            .collect()
    }

    /// The sites in `def`'s body.
    pub fn for_def(&self, def: DefId) -> impl Iterator<Item = &DomainSite> {
        self.sites.iter().filter(move |s| s.def == def)
    }
}

/// Everything [`analyze`] finds.
#[derive(Clone, Debug, Default)]
pub struct ContractsResult {
    pub reports: Vec<ContractReport>,
    /// The status of each `invariant` clause, whatever the fields are, by
    /// the clause's expression.
    pub invariants: HashMap<NodeId, ContractStatus>,
    pub obligations: ObligationReport,
    pub diagnostics: Vec<Diagnostic>,
}

type SiteKey = (NodeId, DomainKind, u32);

#[derive(Clone)]
struct TotalDecreases<'r> {
    def: Option<DefId>,
    local_id: Option<NodeId>,
    fn_name: String,
    params: &'r [Param],
    measure: &'r Expr,
}

/// The state that belongs to the body being walked. Checking another body
/// (probing a callee or a `let` initializer, a local `fn`, a summary) swaps
/// the whole of it in and out with [`Prover::scoped`], so nothing set for
/// one body can leak into the next.
#[derive(Clone)]
struct Ctx<'r> {
    /// Source of the body being walked.
    source: SourceId,
    /// Collect call-site violations and `total fn` obligations only during the main walk.
    report_calls: bool,
    /// Currently checking the body of a `total fn` (enforces `E_TOTAL_OBLIGATION`).
    in_total: bool,
    /// Enclosing function name (used in `E_TOTAL_OBLIGATION` diagnostics).
    cur_fn_name: String,
    /// Active `total fn` termination measure being statically proved.
    cur_decreases: Option<TotalDecreases<'r>>,
    /// Whether the function being checked may take a `requires`: an impl of
    /// a trait method may not (`E_IMPL_REQUIRES`).
    may_lift_requires: bool,
    /// When the function being checked is total because the trait it
    /// implements declares the method `total`: that method's name. Dropping
    /// `total` from the impl would not lift its obligations.
    trait_total: Option<String>,
    /// Whether every recursive call of the active `total fn` statically proved `decreases`.
    decreases_all_proved: bool,
    /// Set when the expression being evaluated may trap
    /// (overflow, division by zero, a failing `assert` or callee contract,
    /// an unknown callee, ...). A condition that may trap is never `Proved`:
    /// erasing it would erase the trap.
    trap: bool,
    /// Subset of `trap` for non-overflow domain traps (used by `CalleeRequires`
    /// inside `total fn`, since 64-bit `Int` overflow sits outside `total fn`
    /// domain obligations).
    domain_trap: bool,
    /// Instantiated `Data[t]` predicates in scope for the function being
    /// checked (discharges `shared::new`, never `shared::swap`).
    cur_data_givens: Vec<crate::types::Ty>,
    /// Functions whose preconditions are being evaluated (a contract that
    /// reaches its own function is rejected elsewhere; here it is unknown).
    checking: Vec<NodeId>,
    /// Locals a condition being assumed may have changed while it was
    /// evaluated: `assume` derives no fact from a comparison or
    /// membership test that mentions one, since re-reading it in the
    /// post-condition environment would describe the new value, not the
    /// one the test saw.
    stale: HashSet<NodeId>,
}

/// One part of the hint for an obligation of code checked as `total`.
#[derive(Clone, Copy)]
pub(super) enum Hint<'a> {
    /// Something the code itself can do.
    Do(&'a str),
    /// Adding or strengthening the function's `requires`.
    Lift(&'a str),
    /// Dropping `total`, as an option of the list.
    Drop(&'a str),
    /// Dropping `total`, as a sentence of its own after the list.
    DropSentence(&'a str),
}

/// What is known of one field where a value is made
/// ([`Prover::check_construct`]).
pub(super) struct KnownField<'a> {
    /// Its index in the constructor.
    index: usize,
    expr: &'a Expr,
    val: AV,
    /// Whether a local that `expr` reads was written since it was computed.
    stale: bool,
}

/// The usual last option of an obligation's hint.
const DROP_TOTAL: Hint<'static> = Hint::Drop("drop `total`");

impl Diagnostic {
    /// Finish an obligation's diagnostic with the hint `parts` make for the
    /// function `ctx` is checking: the options joined as a list
    /// (`a, b, or c.`), leaving out a `requires` it may not take and a
    /// `total` that isn't its to drop, plus a note saying where the `total`
    /// comes from when that is the trait.
    fn total_hint(self, ctx: &Ctx<'_>, parts: &[Hint<'_>]) -> Diagnostic {
        let may_drop = ctx.trait_total.is_none();
        let list: Vec<&str> = parts
            .iter()
            .filter_map(|p| match *p {
                Hint::Do(s) => Some(s),
                Hint::Lift(s) => ctx.may_lift_requires.then_some(s),
                Hint::Drop(s) => may_drop.then_some(s),
                Hint::DropSentence(_) => None,
            })
            .collect();
        let mut h = match list.split_last() {
            Some((last, [])) => last.to_string(),
            Some((last, init)) => format!("{}, or {last}", init.join(", ")),
            None => String::new(),
        };
        if let Some(first) = h.get(..1) {
            let up = first.to_uppercase();
            h.replace_range(..1, &up);
        }
        h.push('.');
        for p in parts {
            if let (Hint::DropSentence(s), true) = (p, may_drop) {
                h.push(' ');
                h.push_str(s);
                h.push('.');
            }
        }
        let d = self.with_hint(h);
        match &ctx.trait_total {
            Some(m) => d.with_note(format!("The trait declares `{m}` `total`, so every impl of it is checked as total code.")),
            None => d,
        }
    }
}

impl<'r> Ctx<'r> {
    /// A fresh context for walking a body as `total` code and reporting its
    /// obligations.
    fn total(cur_fn_name: String, source: SourceId, cur_data_givens: Vec<crate::types::Ty>, cur_decreases: Option<TotalDecreases<'r>>) -> Self {
        Ctx {
            source,
            report_calls: true,
            in_total: true,
            cur_fn_name,
            cur_decreases,
            may_lift_requires: true,
            trait_total: None,
            decreases_all_proved: true,
            trap: false,
            domain_trap: false,
            cur_data_givens,
            checking: Vec::new(),
            stale: HashSet::new(),
        }
    }
}

struct Prover<'r> {
    r: &'r Resolved,
    typed: &'r Typed,
    sources: &'r SourceMap,
    /// Definitions that are recursive, contain loops, call O(n) builtins, or
    /// transitively reach one. Ordinary (non-`spec`) contracts cannot call them.
    non_o1: HashSet<DefId>,
    /// Local `fn` declarations that are recursive (directly or mutually),
    /// contain loops, call O(n) builtins/helpers, or make higher-order calls.
    non_o1_locals: HashSet<NodeId>,
    /// Result value of a non-recursive function, and whether running its
    /// body (or checking its contracts) may trap (any trap, or a non-overflow
    /// domain trap).
    summaries: HashMap<DefId, (AV, bool, bool)>,
    in_progress: Vec<DefId>,
    /// Value of each top-level `Float` `let` read so far.
    let_values: HashMap<DefId, AV>,
    diags: Vec<Diagnostic>,
    /// What the walk is checking; see [`Ctx`].
    ctx: Ctx<'r>,
    /// Joined abstract value of every `return` executed in the current
    /// function body (reset per function and saved/restored across nested
    /// lambdas, local `fn`s, summaries and condition checks).
    returned: Option<AV>,
    /// Whether the current control-flow path has definitely exited via `return`.
    diverged: bool,
    /// Local `fn` declarations by binder (review S14), with their defining source.
    local_fns: HashMap<NodeId, (&'r FnDecl, SourceId)>,
    /// The initializer of every plain `let x = ...` binding, by binder.
    let_inits: HashMap<NodeId, &'r Expr>,
    /// Every `var` and handler `state` binder that no assignment writes.
    never_assigned: HashSet<NodeId>,
    /// The definition of every top-level and impl function, by `FnDecl` id.
    fn_defs: HashMap<NodeId, DefId>,
    /// What each immutable `let` binder resolves to as a place (see
    /// [`Prover::path`]), memoized.
    aliases: std::cell::RefCell<HashMap<NodeId, Option<PlaceKey>>>,
    /// Whether a non-`total` (or `@kernel` called from a non-kernel
    /// `total fn`) function's body may trap on an unproved domain obligation
    /// (see [`Prover::domain_traps`]), and where it first may, keyed by
    /// `(FnDecl id, allow_kernel_gather)`.
    domain_cache: HashMap<(NodeId, bool), Option<Span>>,
    /// Whether computing an invariant may trap for fields of which something
    /// is known, keyed as `domain_cache` is, with what is known.
    invariant_cache: HashMap<(NodeId, bool), Vec<(Env, bool)>>,
    /// Functions whose bodies are being probed for domain traps.
    domain_probing: Vec<NodeId>,
    /// A probe reached a function already being probed: its result is
    /// provisional and is not cached.
    domain_cycle: bool,
    /// v0.8-final (Fable H3): the declarations (`FnDecl` ids) of the
    /// `@kernel` functions and of the functions used only inside them (see
    /// [`kernel_only_fns`]), whose gathers and scatters report index
    /// validity through the kernel's exported guard.
    kernel_only: HashSet<NodeId>,
    /// Whether the current host/kernel checking context allows unproved
    /// `tensor::gather` / `tensor::scatter_add` (true only inside a `@kernel`
    /// export or kernel-only helper, false in a non-kernel `total fn`).
    allow_kernel_gather: bool,
    /// The definition the main walk is checking (sites are attributed to it).
    cur_def: Option<DefId>,
    /// Domain obligation sites the main walk met: whether each was proved
    /// (on every visit) and its definition, plus first-visit order.
    sites: HashMap<SiteKey, (DefId, bool)>,
    site_order: Vec<SiteKey>,
    /// Interner for pure field/tuple projection suffixes (`s.items`, `result.0`).
    projs: std::cell::RefCell<ProjInterner>,
}

/// v0.8-final (Fable H3): the `@kernel` functions plus every user function
/// used only inside them, directly or through other such functions (a
/// helper the kernel calls, the target of its `ad::grad`). Their bodies are
/// traced into the kernel's export, which reports gather / scatter index
/// validity as its guard result. A function also used anywhere else (by
/// `main`, a test, any non-kernel function) is not one: called from there,
/// an index out of range traps, so its `total fn` obligation stands.
/// Computed as a greatest fixpoint, so helpers that call each other
/// recursively stay in the set.
fn kernel_only_fns(r: &Resolved) -> HashSet<NodeId> {
    let is_kernel = |d: DefId| r.fn_decl(d).is_some_and(|f| f.attrs.iter().any(|a| a.kind == AttrKind::Kernel));
    // Candidates: user functions reachable from a kernel.
    let mut work: Vec<DefId> = r.defs.iter().filter(|d| !d.is_std && d.kind == DefKind::Fn && is_kernel(d.id)).map(|d| d.id).collect();
    if work.is_empty() {
        return HashSet::new();
    }
    let g = r.graph_with_dispatch();
    let n = g.edges.len();
    let mut users: Vec<Vec<DefId>> = vec![Vec::new(); n];
    for (i, deps) in g.edges.iter().enumerate() {
        for x in deps {
            if let Some(u) = users.get_mut(x.index()) {
                u.push(DefId(i as u32));
            }
        }
    }
    let mut set: HashSet<DefId> = HashSet::new();
    while let Some(d) = work.pop() {
        if set.insert(d) {
            work.extend(g.edges[d.index()].iter().copied().filter(|x| {
                let info = r.def(*x);
                !info.is_std && info.kind == DefKind::Fn
            }));
        }
    }
    // Drop every non-kernel candidate used outside the set, until stable.
    loop {
        let outside: Vec<DefId> = set.iter().copied().filter(|d| !is_kernel(*d) && users[d.index()].iter().any(|u| !set.contains(u))).collect();
        if outside.is_empty() {
            break;
        }
        for d in outside {
            set.remove(&d);
        }
    }
    set.into_iter().filter_map(|d| r.fn_decl(d).map(|f| f.id)).collect()
}

pub fn analyze(r: &Resolved, typed: &Typed, sources: &SourceMap) -> ContractsResult {
    let mut local_fns: HashMap<NodeId, (&FnDecl, SourceId)> = HashMap::new();
    let mut let_inits: HashMap<NodeId, &Expr> = HashMap::new();
    let mut fn_defs: HashMap<NodeId, DefId> = HashMap::new();
    let mut never_assigned: HashSet<NodeId> = HashSet::new();
    let mut targets: Vec<NodeId> = Vec::new();
    for d in &r.defs {
        let mut found = Bindings::default();
        found.collect(r.item(d.id));
        local_fns.extend(found.fns.into_iter().map(|(id, f)| (id, (f, d.source))));
        let_inits.extend(found.lets);
        never_assigned.extend(found.mutable);
        targets.extend(found.targets);
        if let Some(f) = r.fn_decl(d.id) {
            fn_defs.insert(f.id, d.id);
        }
    }
    for t in targets {
        if let Some(Res::Local(LocalId(id))) = r.res.get(&t) {
            never_assigned.remove(id);
        }
    }
    let (non_o1, non_o1_locals) = compute_non_o1(r, typed, &local_fns);
    let trait_impl_methods: HashSet<DefId> = r.impls.iter().filter(|i| i.trait_id.is_some()).flat_map(|i| i.methods.iter().map(|(_, md)| *md)).collect();
    let mut p = Prover {
        r,
        typed,
        sources,
        non_o1,
        non_o1_locals,
        summaries: HashMap::new(),
        in_progress: Vec::new(),
        let_values: HashMap::new(),
        diags: Vec::new(),
        ctx: Ctx {
            source: SourceId(0),
            report_calls: false,
            in_total: false,
            cur_fn_name: String::new(),
            cur_decreases: None,
            may_lift_requires: true,
            trait_total: None,
            decreases_all_proved: true,
            trap: false,
            domain_trap: false,
            cur_data_givens: Vec::new(),
            checking: Vec::new(),
            stale: HashSet::new(),
        },
        returned: None,
        diverged: false,
        local_fns,
        let_inits,
        never_assigned,
        fn_defs,
        aliases: std::cell::RefCell::new(HashMap::new()),
        domain_cache: HashMap::new(),
        invariant_cache: HashMap::new(),
        domain_probing: Vec::new(),
        domain_cycle: false,
        kernel_only: kernel_only_fns(r),
        allow_kernel_gather: false,
        cur_def: None,
        sites: HashMap::new(),
        site_order: Vec::new(),
        projs: std::cell::RefCell::new(ProjInterner::new()),
    };
    // A trait method's callers see only the trait's signature, so an impl
    // can't add a precondition to it: a generic caller could never prove it.
    for imp in &r.impls {
        let Some(tr) = imp.trait_id else { continue };
        for (name, md) in &imp.methods {
            let d = r.def(*md);
            let Some(f) = r.fn_decl(*md) else { continue };
            let Some(c) = f.contracts.iter().find(|c| c.kind == ContractKind::Requires) else { continue };
            let tname = &r.trait_(tr).name;
            p.diags.push(
                Diagnostic::error(
                    "E_IMPL_REQUIRES",
                    d.source,
                    c.span,
                    format!(
                        "This impl of `{tname}.{name}` adds a precondition the trait doesn't declare, and callers through `{tname}` can't see it."
                    ),
                )
                .with_hint(if Some(tr) == r.trait_named("Arbitrary") {
                    "The built-in `Arbitrary` already promises `size >= 0`, so `arbitrary` may assume it: remove the `requires`, and check anything stronger in the body.".to_string()
                } else {
                    format!(
                        "Make `{name}` handle every argument (return an `Option` or `Result` for the bad ones), or move the checked operation out of the impl into a plain function with this `requires`."
                    )
                }),
            );
        }
    }
    // The built-in `Arbitrary` promises every impl a `size` of at least 0.
    let sized_arbitrary: HashSet<DefId> = r
        .trait_named("Arbitrary")
        .map(|tr| r.impls.iter().filter(|i| i.trait_id == Some(tr)).flat_map(|i| i.methods.iter().map(|(_, md)| *md)).collect())
        .unwrap_or_default();
    let mut reports = Vec::new();
    let mut invariants = HashMap::new();
    for d in &r.defs {
        if d.kind == DefKind::Type {
            for inv in type_invariants(r, d.id) {
                if !d.is_std {
                    p.check_vacuous(if inv.is_spec { "spec invariant" } else { "invariant" }, &d.name, &inv.expr, inv.span, d.source);
                    p.check_o1_invariant(d.id, inv);
                }
                invariants.insert(inv.expr.id, p.invariant_status(d.id, inv));
            }
        }
        if !matches!(d.kind, DefKind::Fn | DefKind::ImplMethod) {
            continue;
        }
        let Some(f) = r.fn_decl(d.id) else { continue };
        p.ctx.source = d.source;
        let mut env = Env::new();
        for prm in &f.params {
            env.insert(prm.id, AV::Top);
        }
        if !d.is_std {
            check_duplicate_decreases(&mut p, f, d.source);
        }
        // Preconditions: `requires` (O(1), may be proved and assumed) and
        // `spec requires` (arbitrary pure predicate, NEVER proved, NEVER assumed).
        for (i, c) in f.contracts.iter().enumerate() {
            match c.kind {
                ContractKind::Requires => {
                    if !d.is_std {
                        p.check_o1_contract(&f.name, Some(d.id), None, c, d.source);
                        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, d.source);
                    }
                    let (v, may_trap, _) = p.eval_cond(&c.expr, &mut env.clone());
                    let status = status_of(&v, may_trap);
                    if status == ContractStatus::FailedStatic && !d.is_std {
                        p.diags.push(
                            Diagnostic::error(
                                "E_CONTRACT_FAILS",
                                d.source,
                                c.span,
                                format!("This precondition of `{}` is always false, so `{}` can never be called.", f.name, f.name),
                            )
                            .with_hint("Fix the condition, or remove the function."),
                        );
                    }
                    reports.push(ContractReport {
                        def: d.id,
                        fn_name: f.name.clone(),
                        index: i,
                        kind: c.kind,
                        source: d.source,
                        span: c.span,
                        status,
                        detail: describe(status, "precondition"),
                    });
                    p.assume(&c.expr, true, &mut env);
                }
                ContractKind::SpecRequires => {
                    if !d.is_std {
                        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, d.source);
                    }
                    // Never mark `spec` contracts as Proved and NEVER assume them!
                    let (v, _, _) = p.eval_cond(&c.expr, &mut env.clone());
                    let status = if v == AV::Bool(Some(false)) { ContractStatus::FailedStatic } else { ContractStatus::RuntimeCheck };
                    if status == ContractStatus::FailedStatic && !d.is_std {
                        p.diags.push(
                            Diagnostic::error(
                                "E_CONTRACT_FAILS",
                                d.source,
                                c.span,
                                format!("This spec precondition of `{}` is always false, so `{}` can never be called.", f.name, f.name),
                            )
                            .with_hint("Fix the `spec requires` condition, or remove the function."),
                        );
                    }
                    reports.push(ContractReport {
                        def: d.id,
                        fn_name: f.name.clone(),
                        index: i,
                        kind: c.kind,
                        source: d.source,
                        span: c.span,
                        status,
                        detail: describe(status, "spec precondition"),
                    });
                }
                ContractKind::Ensures | ContractKind::SpecEnsures | ContractKind::Decreases => {}
            }
        }
        let ensures: Vec<(usize, &Contract)> = f.contracts.iter().enumerate().filter(|(_, c)| !c.kind.is_requires()).collect();
        if ensures.is_empty() {
            continue;
        }
        let result = p.eval_fn_body(&f.body, &f.contracts, &mut env.clone());
        for (i, c) in ensures {
            let (status, what) = match c.kind {
                ContractKind::Decreases => (ContractStatus::RuntimeCheck, "termination measure"),
                ContractKind::Ensures => {
                    if !d.is_std {
                        p.check_o1_contract(&f.name, Some(d.id), None, c, d.source);
                        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, d.source);
                    }
                    let mut e2 = result.ensures_env(&env, c.result_id);
                    let (v, may_trap, _) = p.eval_cond(&c.expr, &mut e2);
                    (status_of(&v, may_trap), "postcondition")
                }
                ContractKind::SpecEnsures => {
                    if !d.is_std {
                        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, d.source);
                    }
                    let mut e2 = result.ensures_env(&env, c.result_id);
                    let (v, _, _) = p.eval_cond(&c.expr, &mut e2);
                    // Never mark `spec` contracts as Proved.
                    let st = if v == AV::Bool(Some(false)) { ContractStatus::FailedStatic } else { ContractStatus::RuntimeCheck };
                    (st, "spec postcondition")
                }
                ContractKind::Requires | ContractKind::SpecRequires => unreachable!(),
            };
            if status == ContractStatus::FailedStatic && !d.is_std {
                let loc = format_loc(p.sources, d.source, c.span);
                p.diags.push(
                    Diagnostic::error(
                        "E_CONTRACT_FAILS",
                        d.source,
                        c.span,
                        format!("This {} of `{}` can never hold for the value the body returns.", what, f.name),
                    )
                    .with_hint(format!("Fix the body or the `{}` condition.", c.kind.as_str()))
                    .with_note(format!("The {} is declared on `{}` at {}; the callee `{}` is to blame.", what, f.name, loc, f.name)),
                );
            }
            reports.push(ContractReport {
                def: d.id,
                fn_name: f.name.clone(),
                index: i,
                kind: c.kind,
                source: d.source,
                span: c.span,
                status,
                detail: describe(status, what),
            });
        }
    }
    // Review S14: local functions get the same static contract diagnostics
    // (their checks always stay at run time: lowering never erases them).
    let mut locals: Vec<(&FnDecl, SourceId, bool)> = Vec::new();
    let mut seen_locals = std::collections::HashSet::new();
    for d in &r.defs {
        let mut found = Bindings::default();
        found.collect(r.item(d.id));
        let mut fs: Vec<&FnDecl> = found.fns.into_values().filter(|f| seen_locals.insert(f.id)).collect();
        fs.sort_by_key(|f| f.span.start);
        locals.extend(fs.into_iter().map(|f| (f, d.source, d.is_std)));
    }
    for (f, source, is_std) in locals {
        if is_std {
            continue;
        }
        p.ctx.source = source;
        static_contracts(&mut p, f, source);
    }
    // Call-site checks and `total fn` obligations over every body.
    p.ctx.report_calls = true;
    for d in &r.defs {
        if d.is_std {
            continue;
        }
        p.ctx.source = d.source;
        p.cur_def = Some(d.id);
        let mut env = Env::new();
        match (&d.kind, &r.item(d.id).kind) {
            (DefKind::Fn | DefKind::ImplMethod, _) => {
                if let Some(f) = r.fn_decl(d.id) {
                    for prm in &f.params {
                        env.insert(prm.id, AV::Top);
                    }
                    if let Some(size) = f.params.first().filter(|_| sized_arbitrary.contains(&d.id)) {
                        env.insert(size.id, AV::Int(Iv { lo: Some(0), hi: None }));
                    }
                    // Fable B2: an impl of a `total` trait method carries the
                    // obligations whether or not it repeats `total` (callers
                    // rely on the trait's promise).
                    let must_finish = r.must_finish(f);
                    let is_total = must_finish.is_some();
                    p.ctx.in_total = is_total;
                    p.ctx.may_lift_requires = !trait_impl_methods.contains(&d.id);
                    p.ctx.trait_total = matches!(must_finish, Some(MustFinish::ByTrait(_))).then(|| f.name.clone());
                    p.allow_kernel_gather = p.kernel_only.contains(&f.id);
                    p.ctx.cur_fn_name = f.name.clone();
                    p.ctx.cur_data_givens = p.data_givens_for_def(d.id);
                    p.check_entry_contracts(f, &mut env);
                    let dec_entry = if is_total {
                        f.contracts.iter().enumerate().find(|(_, c)| c.kind == ContractKind::Decreases)
                    } else {
                        None
                    };
                    p.ctx.decreases_all_proved = true;
                    p.ctx.cur_decreases = dec_entry.map(|(_, dc)| TotalDecreases {
                        def: Some(d.id),
                        local_id: None,
                        fn_name: f.name.clone(),
                        params: &f.params,
                        measure: &dc.expr,
                    });
                    let result = p.eval_fn_body(&f.body, &f.contracts, &mut env.clone());
                    if let Some((dc_idx, _)) = dec_entry {
                        if p.ctx.decreases_all_proved {
                            if let Some(rep) = reports.iter_mut().find(|rep| rep.def == d.id && rep.index == dc_idx) {
                                rep.status = ContractStatus::Proved;
                                rep.detail = "termination measure proved statically".to_string();
                            }
                        }
                    }
                    p.ctx.cur_decreases = None;
                    p.check_exit_contracts(f, &env, &result);
                    p.ctx.in_total = false;
                    p.ctx.may_lift_requires = true;
                    p.ctx.trait_total = None;
                    p.allow_kernel_gather = false;
                    p.ctx.cur_fn_name.clear();
                    p.ctx.cur_data_givens.clear();
                }
            }
            (DefKind::Trait, ItemKind::Trait(t)) => {
                // Defaults have no impl DefId. Check each body once with
                // the same generic parameter binders as type inference.
                let Some(tr) = d.trait_id else { continue };
                for (i, method) in t.methods.iter().enumerate() {
                    let Some(body) = &method.default_body else { continue };
                    if method.is_total {
                        if let Some((span, message)) = crate::totality::default_divergence(r, typed, tr, i as u32, method) {
                            p.diags.push(Diagnostic::error("E_NOT_TOTAL", d.source, span, message));
                        }
                    }
                    let mut env = Env::new();
                    if let Some(params) = r.default_params.get(&(tr, i as u32)) {
                        for &id in params {
                            env.insert(id, AV::Top);
                        }
                    }
                    p.ctx.in_total = method.is_total;
                    p.ctx.cur_fn_name = method.name.clone();
                    p.ctx.cur_data_givens = p.data_givens_for_default(tr, i as u32);
                    p.eval_fn_body(body, &[], &mut env);
                    p.ctx.in_total = false;
                    p.allow_kernel_gather = false;
                    p.ctx.cur_fn_name.clear();
                    p.ctx.cur_data_givens.clear();
                }
            }
            (DefKind::Let, ItemKind::Let(l)) => {
                p.eval(&l.value, &mut env);
            }
            (DefKind::Test, ItemKind::Test(t)) => {
                p.eval_block(&t.body, &mut env);
            }
            (DefKind::Prop, ItemKind::Prop(pr)) => {
                p.eval_block(&pr.body, &mut env);
            }
            _ => {}
        }
    }
    p.cur_def = None;
    let sites = p
        .site_order
        .iter()
        .map(|k| {
            let (def, proved) = p.sites[k];
            DomainSite { def, node: k.0, kind: k.1, sub: k.2, proved }
        })
        .collect();
    ContractsResult { reports, invariants, obligations: ObligationReport { sites }, diagnostics: p.diags }
}

/// Status of a contract condition: `Proved` only when it is always true and
/// evaluating it can never trap (review S4).
fn status_of(v: &AV, may_trap: bool) -> ContractStatus {
    match v {
        AV::Bool(Some(true)) if !may_trap => ContractStatus::Proved,
        AV::Bool(Some(false)) => ContractStatus::FailedStatic,
        _ => ContractStatus::RuntimeCheck,
    }
}

fn check_duplicate_decreases(p: &mut Prover<'_>, f: &FnDecl, source: SourceId) {
    let mut seen = false;
    for c in &f.contracts {
        if c.kind == ContractKind::Decreases {
            if seen {
                p.diags.push(
                    Diagnostic::error(
                        "E_DUPLICATE_DECREASES",
                        source,
                        c.span,
                        format!("`{}` declares more than one `decreases` clause; only one termination measure is allowed.", f.name),
                    )
                    .with_hint("Combine the termination argument into a single `decreases` expression."),
                );
            } else {
                seen = true;
            }
        }
    }
}

/// `E_CONTRACT_FAILS`, `E_RECURSIVE_CONTRACT`, and `W_VACUOUS_CONTRACT` for a local function.
fn static_contracts<'r>(p: &mut Prover<'r>, f: &'r FnDecl, source: SourceId) {
    check_duplicate_decreases(p, f, source);
    let mut env = Env::new();
    for prm in &f.params {
        env.insert(prm.id, AV::Top);
    }
    p.seed_captured_vars_for_fn(f, &mut env);
    for c in &f.contracts {
        match c.kind {
            ContractKind::Requires => {
                p.check_o1_contract(&f.name, None, Some(f.id), c, source);
                p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, source);
                let (v, _, _) = p.eval_cond(&c.expr, &mut env.clone());
                if v == AV::Bool(Some(false)) {
                    p.diags.push(Diagnostic::error("E_CONTRACT_FAILS", source, c.span, format!("This precondition of `{}` is always false, so `{}` can never be called.", f.name, f.name)).with_hint("Fix the condition, or remove the function."));
                }
                p.assume(&c.expr, true, &mut env);
            }
            ContractKind::SpecRequires => {
                p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, source);
                let (v, _, _) = p.eval_cond(&c.expr, &mut env.clone());
                if v == AV::Bool(Some(false)) {
                    p.diags.push(Diagnostic::error("E_CONTRACT_FAILS", source, c.span, format!("This spec precondition of `{}` is always false, so `{}` can never be called.", f.name, f.name)).with_hint("Fix the `spec requires` condition, or remove the function."));
                }
            }
            _ => {}
        }
    }
    if !f.contracts.iter().any(|c| c.kind.is_ensures()) {
        return;
    }
    let result = p.eval_fn_body(&f.body, &f.contracts, &mut env.clone());
    for c in &f.contracts {
        if !c.kind.is_ensures() {
            continue;
        }
        if c.kind == ContractKind::Ensures {
            p.check_o1_contract(&f.name, None, Some(f.id), c, source);
        }
        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, source);
        let mut e2 = result.ensures_env(&env, c.result_id);
        let (v, _, _) = p.eval_cond(&c.expr, &mut e2);
        if v == AV::Bool(Some(false)) {
            let loc = format_loc(p.sources, source, c.span);
            let what = if c.kind.is_spec() { "spec postcondition" } else { "postcondition" };
            p.diags.push(
                Diagnostic::error("E_CONTRACT_FAILS", source, c.span, format!("This {} of `{}` can never hold for the value the body returns.", what, f.name))
                    .with_hint(format!("Fix the body or the `{}` condition.", c.kind.as_str()))
                    .with_note(format!("The {} is declared on `{}` at {}; the callee `{}` is to blame.", what, f.name, loc, f.name)),
            );
        }
    }
}

fn format_loc(sources: &SourceMap, source: SourceId, span: Span) -> String {
    let file = sources.get(source);
    let lc = file.line_col(span.start);
    format!("{}:{}:{}", crate::diag::escape_controls(&file.name), lc.line, lc.col)
}

fn describe(s: ContractStatus, what: &str) -> String {
    match s {
        ContractStatus::Proved => format!("{} proved statically; check erased", what),
        ContractStatus::RuntimeCheck => format!("{} checked at run time", what),
        ContractStatus::FailedStatic => format!("{} is statically false", what),
    }
}
