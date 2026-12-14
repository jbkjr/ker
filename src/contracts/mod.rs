//! Static contract analysis: a small interval/constant abstract interpreter.
//!
//! Every `requires`/`ensures` gets a [`ContractStatus`]:
//! * `Proved`: always true under the function's preconditions; erased.
//! * `RuntimeCheck`: unknown statically; checked at run time.
//! * `FailedStatic`: provably false; reported as an error.
//!
//! Call sites are checked too: a call whose constant arguments violate the
//! callee's `requires` is an error at the call (the caller is to blame).

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::infer::Typed;
use crate::resolve::{DefId, DefKind, LocalId, Res, Resolved, ValueRef};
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
    /// body (or checking its contracts) may trap.
    summaries: HashMap<DefId, (AV, bool)>,
    in_progress: Vec<DefId>,
    diags: Vec<Diagnostic>,
    source: SourceId,
    /// Collect call-site violations and `total fn` obligations only during the main walk.
    report_calls: bool,
    /// Currently checking the body of a `total fn` (enforces `E_TOTAL_OBLIGATION`).
    in_total: bool,
    /// Enclosing function name (used in `E_TOTAL_OBLIGATION` diagnostics).
    cur_fn_name: String,
    /// Active `total fn` termination measure being statically proved.
    cur_decreases: Option<TotalDecreases<'r>>,
    /// Whether every recursive call of the active `total fn` statically proved `decreases`.
    decreases_all_proved: bool,
    /// Review S4: set when the expression being evaluated may trap
    /// (overflow, division by zero, a failing `assert` or callee contract,
    /// an unknown callee, ...). A condition that may trap is never `Proved`:
    /// erasing it would erase the trap.
    trap: bool,
    /// Joined abstract value of every `return` executed in the current
    /// function body (reset per function and saved/restored across nested
    /// lambdas, local `fn`s, summaries and condition checks).
    returned: Option<AV>,
    /// Whether the current control-flow path has definitely exited via `return`.
    diverged: bool,
    /// Local `fn` declarations by binder (review S14), with their defining source.
    local_fns: HashMap<NodeId, (&'r FnDecl, SourceId)>,
    /// Functions whose preconditions are being evaluated (a contract that
    /// reaches its own function is rejected elsewhere; here it is unknown).
    checking: Vec<NodeId>,
    /// Locals a condition being assumed may have changed while it was
    /// evaluated (Fable H1): `assume` derives no fact from a comparison or
    /// membership test that mentions one, since re-reading it in the
    /// post-condition environment would describe the new value, not the
    /// one the test saw.
    stale: HashSet<NodeId>,
    /// Fable H2: whether a non-`total` function's body may trap on an
    /// unproved domain obligation (see [`Prover::domain_traps`]), by its
    /// declaration.
    domain_cache: HashMap<NodeId, bool>,
    /// Functions whose bodies are being probed for domain traps.
    domain_probing: Vec<NodeId>,
    /// A probe reached a function already being probed: its result is
    /// provisional and is not cached.
    domain_cycle: bool,
    /// Fable B2: impl methods of a trait method declared `total fn`. Their
    /// bodies carry the `total fn` obligations whether or not the impl
    /// repeats `total` (callers rely on the trait's promise).
    total_impl_methods: HashSet<DefId>,
    /// v0.8-final (Fable H3): the declarations (`FnDecl` ids) of the
    /// `@kernel` functions and of the functions used only inside them (see
    /// [`kernel_only_fns`]), whose gathers and scatters report index
    /// validity through the kernel's exported guard.
    kernel_only: HashSet<NodeId>,
    /// The definition the main walk is checking (sites are attributed to it).
    cur_def: Option<DefId>,
    /// Domain obligation sites the main walk met: whether each was proved
    /// (on every visit) and its definition, plus first-visit order.
    sites: HashMap<SiteKey, (DefId, bool)>,
    site_order: Vec<SiteKey>,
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
    let n = r.graph.edges.len();
    let mut users: Vec<Vec<DefId>> = vec![Vec::new(); n];
    for (i, deps) in r.graph.edges.iter().enumerate() {
        for x in deps {
            if let Some(u) = users.get_mut(x.index()) {
                u.push(DefId(i as u32));
            }
        }
    }
    let mut set: HashSet<DefId> = HashSet::new();
    while let Some(d) = work.pop() {
        if set.insert(d) {
            work.extend(r.graph.edges[d.index()].iter().copied().filter(|x| {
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
    for d in &r.defs {
        let mut found = HashMap::new();
        collect_local_fns(r.item(d.id), &mut found);
        for (id, f) in found {
            local_fns.insert(id, (f, d.source));
        }
    }
    let (non_o1, non_o1_locals) = compute_non_o1(r, typed, &local_fns);
    let mut total_impl_methods = HashSet::new();
    for imp in &r.impls {
        let Some(tr) = imp.trait_id else { continue };
        let methods = &r.trait_(tr).methods;
        for (name, md) in &imp.methods {
            if methods.iter().any(|m| m.name == *name && m.is_total) {
                total_impl_methods.insert(*md);
            }
        }
    }
    let mut p = Prover {
        r,
        typed,
        sources,
        non_o1,
        non_o1_locals,
        summaries: HashMap::new(),
        in_progress: Vec::new(),
        diags: Vec::new(),
        source: SourceId(0),
        report_calls: false,
        in_total: false,
        cur_fn_name: String::new(),
        cur_decreases: None,
        decreases_all_proved: true,
        trap: false,
        returned: None,
        diverged: false,
        local_fns,
        checking: Vec::new(),
        stale: HashSet::new(),
        domain_cache: HashMap::new(),
        domain_probing: Vec::new(),
        domain_cycle: false,
        total_impl_methods,
        kernel_only: kernel_only_fns(r),
        cur_def: None,
        sites: HashMap::new(),
        site_order: Vec::new(),
    };
    let mut reports = Vec::new();
    for d in &r.defs {
        // Vacuous invariant lint on user structs and sum types.
        if !d.is_std {
            match &r.item(d.id).kind {
                ItemKind::Struct(st) => {
                    for inv in &st.invariants {
                        let kind_label = if inv.is_spec { "spec invariant" } else { "invariant" };
                        p.check_vacuous(kind_label, &st.name, &inv.expr, inv.span, d.source);
                    }
                }
                ItemKind::Type(t) => {
                    for inv in &t.invariants {
                        let kind_label = if inv.is_spec { "spec invariant" } else { "invariant" };
                        p.check_vacuous(kind_label, &t.name, &inv.expr, inv.span, d.source);
                    }
                }
                _ => {}
            }
        }
        if !matches!(d.kind, DefKind::Fn | DefKind::ImplMethod) {
            continue;
        }
        let Some(f) = r.fn_decl(d.id) else { continue };
        p.source = d.source;
        let mut env = Env::new();
        for prm in &f.params {
            env.insert(prm.id, AV::Top);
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
                    let (v, may_trap) = p.eval_cond(&c.expr, &mut env.clone());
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
                    let (v, _) = p.eval_cond(&c.expr, &mut env.clone());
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
        let result = p.eval_fn_body(&f.body, &mut env.clone());
        for (i, c) in ensures {
            let (status, what) = match c.kind {
                ContractKind::Decreases => (ContractStatus::RuntimeCheck, "termination measure"),
                ContractKind::Ensures => {
                    if !d.is_std {
                        p.check_o1_contract(&f.name, Some(d.id), None, c, d.source);
                        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, d.source);
                    }
                    let mut e2 = env.clone();
                    e2.insert(c.result_id, result.clone());
                    let (v, may_trap) = p.eval_cond(&c.expr, &mut e2);
                    (status_of(&v, may_trap), "postcondition")
                }
                ContractKind::SpecEnsures => {
                    if !d.is_std {
                        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, d.source);
                    }
                    let mut e2 = env.clone();
                    e2.insert(c.result_id, result.clone());
                    let (v, _) = p.eval_cond(&c.expr, &mut e2);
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
        let mut found = HashMap::new();
        collect_local_fns(r.item(d.id), &mut found);
        let mut fs: Vec<&FnDecl> = found.into_values().filter(|f| seen_locals.insert(f.id)).collect();
        fs.sort_by_key(|f| f.span.start);
        locals.extend(fs.into_iter().map(|f| (f, d.source, d.is_std)));
    }
    for (f, source, is_std) in locals {
        if is_std {
            continue;
        }
        p.source = source;
        static_contracts(&mut p, f, source);
    }
    // Call-site checks and `total fn` obligations over every body.
    p.report_calls = true;
    for d in &r.defs {
        if d.is_std {
            continue;
        }
        p.source = d.source;
        p.cur_def = Some(d.id);
        let mut env = Env::new();
        match (&d.kind, &r.item(d.id).kind) {
            (DefKind::Fn | DefKind::ImplMethod, _) => {
                if let Some(f) = r.fn_decl(d.id) {
                    for prm in &f.params {
                        env.insert(prm.id, AV::Top);
                    }
                    for c in &f.contracts {
                        // NEVER assume `SpecRequires`!
                        if c.kind == ContractKind::Requires {
                            p.assume(&c.expr, true, &mut env);
                        }
                    }
                    let is_total = f.is_total || p.total_impl_methods.contains(&d.id);
                    p.in_total = is_total;
                    p.cur_fn_name = f.name.clone();
                    let dec_entry = if is_total {
                        f.contracts.iter().enumerate().find(|(_, c)| c.kind == ContractKind::Decreases)
                    } else {
                        None
                    };
                    p.decreases_all_proved = true;
                    p.cur_decreases = dec_entry.map(|(_, dc)| TotalDecreases {
                        def: Some(d.id),
                        local_id: None,
                        fn_name: f.name.clone(),
                        params: &f.params,
                        measure: &dc.expr,
                    });
                    p.eval_fn_body(&f.body, &mut env);
                    if let Some((dc_idx, _)) = dec_entry {
                        if p.decreases_all_proved {
                            if let Some(rep) = reports.iter_mut().find(|rep| rep.def == d.id && rep.index == dc_idx) {
                                rep.status = ContractStatus::Proved;
                                rep.detail = "termination measure proved statically".to_string();
                            }
                        }
                    }
                    p.in_total = false;
                    p.cur_fn_name.clear();
                    p.cur_decreases = None;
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
                    p.in_total = method.is_total;
                    p.cur_fn_name = method.name.clone();
                    p.eval_fn_body(body, &mut env);
                    p.in_total = false;
                    p.cur_fn_name.clear();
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
    ContractsResult { reports, obligations: ObligationReport { sites }, diagnostics: p.diags }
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

/// `E_CONTRACT_FAILS`, `E_RECURSIVE_CONTRACT`, and `W_VACUOUS_CONTRACT` for a local function.
fn static_contracts<'r>(p: &mut Prover<'r>, f: &'r FnDecl, source: SourceId) {
    let mut env = Env::new();
    for prm in &f.params {
        env.insert(prm.id, AV::Top);
    }
    for c in &f.contracts {
        match c.kind {
            ContractKind::Requires => {
                p.check_o1_contract(&f.name, None, Some(f.id), c, source);
                p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, source);
                let (v, _) = p.eval_cond(&c.expr, &mut env.clone());
                if v == AV::Bool(Some(false)) {
                    p.diags.push(Diagnostic::error("E_CONTRACT_FAILS", source, c.span, format!("This precondition of `{}` is always false, so `{}` can never be called.", f.name, f.name)).with_hint("Fix the condition, or remove the function."));
                }
                p.assume(&c.expr, true, &mut env);
            }
            ContractKind::SpecRequires => {
                p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, source);
                let (v, _) = p.eval_cond(&c.expr, &mut env.clone());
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
    let result = p.eval_fn_body(&f.body, &mut env.clone());
    for c in &f.contracts {
        if !c.kind.is_ensures() {
            continue;
        }
        if c.kind == ContractKind::Ensures {
            p.check_o1_contract(&f.name, None, Some(f.id), c, source);
        }
        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, source);
        let mut e2 = env.clone();
        e2.insert(c.result_id, result.clone());
        let (v, _) = p.eval_cond(&c.expr, &mut e2);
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
