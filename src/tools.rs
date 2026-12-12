//! AI-agent engines over a checked program: capability `audit`, type and
//! effect `query`, and signature-only `iface`.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use crate::ast::*;
use crate::contracts::ContractStatus;
use crate::driver::Checked;
use crate::hash::{self, Digests};
use crate::infer::type_vars_of;
use crate::json::Json;
use crate::resolve::{DefId, DefKind, Res, Resolved, ValueRef};
use crate::types::{label_name, Kind, Scheme, Subst, Ty, TyCon, TyPrinter};

// ---------------------------------------------------------------------------
// Signatures

/// `fn name(p: T, ...) -> R ! {row} where Tr[a]` from a definition's scheme.
pub fn signature(c: &Checked, d: DefId) -> String {
    signature_params(c, d).0
}

/// [`signature`] and, for a function, the byte range of each parameter
/// within it, recorded as the label is built (a default such as
/// `label: String = "a,🚀"` may itself hold commas and brackets).
pub fn signature_params(c: &Checked, d: DefId) -> (String, Vec<(usize, usize)>) {
    let r = &c.resolved;
    let di = r.def(d);
    if di.kind == DefKind::Impl {
        return (di.name.clone(), Vec::new());
    }
    let Some(sc) = c.typed.schemes.get(&d) else {
        let s = match c.typed.def_types.get(&d) {
            Some(t) => format!("{} {}: {}", di.kind.as_str(), di.name, TyPrinter::new(r, &c.typed.subst).ty(t)),
            None => format!("{} {}", di.kind.as_str(), di.name),
        };
        return (s, Vec::new());
    };
    let mut pr = TyPrinter::new(r, &c.typed.subst).with_gen_names(sc.names.clone());
    let Ty::Fn(params, ret, row) = &sc.ty else {
        return (format!("{} {}: {}", di.kind.as_str(), di.name, pr.ty(&sc.ty)), Vec::new());
    };
    let (names, defaults): (Vec<String>, Vec<Option<String>>) = match r.fn_decl(d) {
        Some(f) => f.params.iter().map(|p| (p.name.clone(), p.default.as_ref().map(crate::fmt::expr_to_string))).unzip(),
        None => (0..params.len()).map(|i| (format!("x{}", i + 1), None)).unzip(),
    };
    let ps: Vec<String> = names
        .iter()
        .zip(params)
        .zip(&defaults)
        .map(|((n, t), dv)| match dv {
            Some(v) => format!("{}: {} = {}", n, pr.ty(t), v),
            None => format!("{}: {}", n, pr.ty(t)),
        })
        .collect();
    let row_s = pr.row(row);
    let mut s = format!("fn {}(", di.name);
    let mut spans = Vec::with_capacity(ps.len());
    for (i, p) in ps.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        spans.push((s.len(), s.len() + p.len()));
        s.push_str(p);
    }
    s.push_str(") -> ");
    s.push_str(&pr.ty(ret));
    if row_s != "{}" {
        s.push_str(" ! ");
        s.push_str(&row_s);
    }
    if !sc.bounds.is_empty() {
        let bs: Vec<String> = sc.bounds.iter().map(|(t, b)| format!("{}[{}]", r.trait_(*t).name, pr.ty(b))).collect();
        s.push_str(" where ");
        s.push_str(&bs.join(", "));
    }
    (s, spans)
}

fn location(c: &Checked, d: DefId) -> (String, usize, usize) {
    let di = c.resolved.def(d);
    let f = c.sources.get(di.source);
    let lc = f.line_col(di.span.start);
    (f.name.clone(), lc.line, lc.col)
}

/// Definitions the user wrote: not the prelude, and not the functions the
/// resolver derives from v0.4 sugar (`$default:f.x`, `State::record`).
fn user_defs(c: &Checked) -> Vec<DefId> {
    c.resolved.defs.iter().filter(|d| !d.is_std && !is_derived(d)).map(|d| d.id).collect()
}

fn is_derived(d: &crate::resolve::DefInfo) -> bool {
    matches!(d.kind, DefKind::Fn | DefKind::Type) && crate::resolve::is_synthetic_name(&d.name)
}

fn is_fn(r: &Resolved, d: DefId) -> bool {
    matches!(r.def(d).kind, DefKind::Fn | DefKind::ImplMethod)
}

// ---------------------------------------------------------------------------
// Audit

#[derive(Clone, Debug)]
pub struct AuditEntry {
    pub def: DefId,
    pub name: String,
    pub signature: String,
    /// Concrete effect labels the definition may perform.
    pub effects: Vec<String>,
    /// Row variable present: the definition also performs whatever its
    /// function arguments perform.
    pub polymorphic: bool,
    /// No effects performed or returned: `effects` and `latent_effects`
    /// are empty and both execution and returned closure rows are closed.
    pub pure_total: bool,
    /// Per effect: a call chain ending at the operation (or reason) that
    /// introduces it.
    pub provenance: Vec<(String, Vec<String>)>,
    /// Effects of functions the definition returns (directly or inside
    /// tuples, records, arrays and data types): calling it performs none of
    /// them, but its caller gets a closure that does (review D3).
    pub latent_effects: Vec<String>,
    /// True if any function inside the definition's result type carries an
    /// open/polymorphic effect row variable (review D3 follow-up).
    pub latent_polymorphic: bool,
    /// Per latent effect: the chain to the operation inside the returned
    /// closure.
    pub latent_provenance: Vec<(String, Vec<String>)>,
    /// Termination status: `"proved"`, `"guarded"` (runtime `decreases`), or `"may-diverge"`.
    pub termination: String,
    /// True if the definition may trap (overflow, indexing, contracts, `assert`,
    /// unknown callees, etc.); false only for trivially trap-free pure code.
    pub may_trap: bool,
    /// True if the definition (or any transitive callee) performs checked
    /// integer arithmetic that can overflow (`+`, `-`, `*`, unary `-`,
    /// signed `int::quot`/`floor_div`, `to_int`).
    pub may_overflow: bool,
    /// Domain obligations in this definition's body (indices, keys,
    /// divisors, `array::dot` lengths, callee `requires`, `assert`s) the
    /// contract prover discharged statically. Only a `total` context (a
    /// `total fn`, a `total` local `fn`, a lambda inside one) attempts them.
    pub proved_obligations: usize,
    /// Domain obligation sites in this definition's body that were not
    /// statically proved: they stay run-time checks that may trap (every
    /// site in a plain `fn` counts here).
    pub unproved_domain_obligations: usize,
    /// `ensures` postconditions (including `spec ensures`, which are never
    /// proved) on this definition that the prover marked `Proved`.
    pub proved_ensures: usize,
    /// All `ensures` / `spec ensures` postconditions on this definition; the
    /// unproved ones are checked at run time, even in a `total fn`.
    pub total_ensures: usize,
    /// True if this definition or any transitive callee calls `debug_trace`.
    pub debug_trace: bool,
    /// All leaf operations reachable from this definition (both direct and via
    /// returned closures), deduplicated and sorted (e.g. `["ReadFS.read_file", "Stdout.println"]`).
    pub leaf_sinks: Vec<String>,
    /// Built-in host effects (`Stdout`, `Stderr`, `Stdin`, `ReadFS`, `WriteFS`,
    /// `Clock`, `Rand`, `RuntimeStats`, `Net`, `Sync`) that this definition installs a
    /// `handle` over (`Sync` has no operations, so it never appears here).
    pub intercepts_host: Vec<String>,
    pub digest: String,
    pub dep_digest: String,
}

#[derive(Clone, Debug)]
pub struct Audit {
    pub file: String,
    pub source_digest: String,
    pub tool_version: String,
    pub entries: Vec<AuditEntry>,
    /// Effects reachable from `main` (the program's capability set).
    pub program: Vec<String>,
    /// Every trait law per `impl` and every effect law per `test laws`
    /// binding, with how it is verified (v0.4 L1).
    pub laws: Vec<LawEntry>,
    /// v0.8 tensor numerics: the backend, the fast contractions, and the
    /// `@exact` / `@kernel` functions.
    pub numerical: NumericalAudit,
    /// v1.1 `std::device`: the accelerator trusted computing base.
    pub device: DeviceAudit,
    /// v1.2: definitions that perform (or return closures that perform)
    /// the operation-less `Foreign` effect. Foreign code is a trusted
    /// computing base no handler and no trust.ker record can erase, so the
    /// audit always lists it. v1.2 Wave 3: also every definition that
    /// reaches an `extern "C"` function, even through a `trusted pure`
    /// wrapper whose row no longer shows `Foreign`.
    pub foreign: Vec<String>,
    /// v1.2 Wave 3: every `extern "C"` function the program can see, with
    /// its C contract, the `[native]` digest of the package shipping it
    /// (the `NativeFFI` grant) and its trust.ker certificate, if any.
    pub externs: Vec<ExternAudit>,
}

/// v1.2 Wave 3: one `extern "C"` function in `ker audit`.
#[derive(Clone, Debug)]
pub struct ExternAudit {
    /// Qualified Ker name.
    pub name: String,
    pub symbol: String,
    /// The C11 prototype Ker calls (empty when its signature is invalid).
    pub prototype: String,
    pub package: String,
    pub native_digest: String,
    /// The certifying `trusted pure` wrapper, its reviewer and whether it
    /// is certified thread-safe.
    pub trusted: Option<(String, String, bool)>,
}

impl ExternAudit {
    fn of(c: &Checked) -> Vec<ExternAudit> {
        let r = &c.resolved;
        let policy = &r.foreign.policy;
        let mut out: Vec<ExternAudit> = r
            .defs
            .iter()
            .filter(|d| crate::ffi::is_extern(r, d.id))
            .map(|d| {
                let package = crate::ffi::module_package(r, policy, d.module).unwrap_or_default();
                let mut wrappers: Vec<&crate::ffi::TrustCert> = r.foreign.trusted.values().filter(|t| t.extern_def == d.id).collect();
                wrappers.sort_by(|a, b| a.record.wrapper.cmp(&b.record.wrapper));
                ExternAudit {
                    name: d.qualified.clone(),
                    symbol: r.fn_decl(d.id).and_then(|f| f.c_symbol()).unwrap_or("").to_string(),
                    prototype: c.typed.externs.get(&d.id).map(|x| x.c_prototype()).unwrap_or_default(),
                    native_digest: policy.native.get(&package).cloned().unwrap_or_else(|| "none".into()),
                    package,
                    trusted: wrappers.first().map(|t| (t.record.wrapper.clone(), t.record.reviewer.clone(), t.thread_safe)),
                }
            })
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    fn trust_text(&self) -> String {
        match &self.trusted {
            Some((w, who, ts)) => format!("trusted pure via `{}` (reviewed by {}{}): Foreign erased from the wrapper's row, still reported here", w, who, if *ts { ", thread_safe" } else { "" }),
            None => "uncertified".to_string(),
        }
    }

    fn to_json(&self) -> Json {
        let j = Json::obj()
            .with("name", self.name.as_str())
            .with("symbol", self.symbol.as_str())
            .with("prototype", self.prototype.as_str())
            .with("package", self.package.as_str())
            .with("native_digest", self.native_digest.as_str())
            .with("capabilities", vec!["Foreign".to_string(), "NativeFFI".to_string()])
            .with("certified", self.trusted.is_some());
        match &self.trusted {
            Some((w, who, ts)) => j.with("trust", Json::obj().with("wrapper", w.as_str()).with("reviewer", who.as_str()).with("thread_safe", *ts)),
            None => j.with("trust", Json::Null),
        }
    }
}

/// v1.1 `ker audit` device section. `Device` is a non-erasable `Foreign`
/// trusted computing base: the plugins (and the OS frameworks they load)
/// run with the process's authority, and trust.ker cannot vouch for them.
#[derive(Clone, Debug, Default)]
pub struct DeviceAudit {
    /// The program opens a device (or its functions perform `Device`).
    pub used: bool,
    /// Every device name opened.
    pub names: Vec<String>,
    /// The verified pins of the non-reference ones.
    pub pins: Vec<crate::device::DevicePin>,
    /// Compiled kernels: name, StableHLO SHA-256 (empty when the program
    /// does not lower), and whether its index accesses are guarded.
    pub kernels: Vec<(String, String, bool)>,
}

/// What `ker audit` says the device TCB leaves unpinned.
pub const DEVICE_UNPINNED_NOTE: &str = "system frameworks / transitive dynamic deps: unpinned";

impl DeviceAudit {
    fn of(c: &Checked, effects_use_device: bool) -> DeviceAudit {
        let used = !c.device_names.is_empty() || effects_use_device;
        if !used {
            return DeviceAudit::default();
        }
        let mut kernels: Vec<(String, String, bool)> = Vec::new();
        if c.ok() {
            if let Ok(p) = crate::lower::lower_program(c) {
                kernels = p.device.kernels.iter().map(|k| (k.key.clone(), k.sha256.clone(), k.has_guard)).collect();
            }
        }
        if kernels.is_empty() {
            let mut keys: Vec<String> = c.typed.device_kernels.values().map(|k| k.key(&c.resolved)).collect();
            keys.sort();
            keys.dedup();
            kernels = keys.into_iter().map(|k| (k, String::new(), false)).collect();
        }
        DeviceAudit { used, names: c.device_names.clone(), pins: c.device_pins.clone(), kernels }
    }

    pub fn render(&self) -> String {
        let mut out = String::from("\ndevice: Device (Foreign TCB, non-erasable)\n");
        for n in &self.names {
            match self.pins.iter().find(|p| &p.name == n) {
                Some(p) => {
                    let numerics = p.manifest.numerics.as_deref().unwrap_or("strict");
                    out.push_str(&format!("  {n}: target {}, numerics {numerics}, dtypes [{}]\n", p.target, p.manifest.dtypes.join(", ")));
                    out.push_str(&format!("    plugin   {} sha256:{}\n", p.plugin_path, p.plugin_sha256));
                    out.push_str(&format!("    manifest {} sha256:{}\n", p.manifest_path, p.manifest_sha256));
                    if let (Some(pp), Some(pd)) = (&p.provider_path, &p.provider_sha256) {
                        out.push_str(&format!("    provider {pp} sha256:{pd}\n"));
                    }
                }
                None if n == crate::device::REFERENCE_DEVICE => out.push_str(&format!("  {n}: built-in deterministic CPU oracle (accel ABI {})\n", crate::device::ACCEL_ABI_VERSION)),
                None => out.push_str(&format!("  {n}: UNPINNED\n")),
            }
        }
        for (k, sha, guarded) in &self.kernels {
            let sha = if sha.is_empty() { String::new() } else { format!(" sha256:{sha}") };
            out.push_str(&format!("  kernel {k}{sha}{}\n", if *guarded { " (guarded: index-checked)" } else { "" }));
        }
        out.push_str(&format!("  note: {DEVICE_UNPINNED_NOTE}\n"));
        out
    }

    pub fn to_json(&self) -> Json {
        if !self.used {
            return Json::Null;
        }
        let devices: Vec<Json> = self
            .names
            .iter()
            .map(|n| {
                let o = Json::obj().with("name", n.as_str());
                match self.pins.iter().find(|p| &p.name == n) {
                    Some(p) => o
                        .with("builtin", false)
                        .with("target", p.target.as_str())
                        .with("numerics", p.manifest.numerics.as_deref().map(Json::from).unwrap_or(Json::Null))
                        .with("dtypes", p.manifest.dtypes.clone())
                        .with("plugin", p.plugin_path.as_str())
                        .with("plugin_sha256", p.plugin_sha256.as_str())
                        .with("manifest", p.manifest_path.as_str())
                        .with("manifest_sha256", p.manifest_sha256.as_str())
                        .with("provider", p.provider_path.as_deref().map(Json::from).unwrap_or(Json::Null))
                        .with("provider_sha256", p.provider_sha256.as_deref().map(Json::from).unwrap_or(Json::Null))
                        .with("abi", p.abi_major as i64),
                    None => o.with("builtin", n == crate::device::REFERENCE_DEVICE).with("target", if n == crate::device::REFERENCE_DEVICE { "reference:0" } else { "" }),
                }
            })
            .collect();
        let kernels: Vec<Json> = self.kernels.iter().map(|(k, sha, g)| Json::obj().with("name", k.as_str()).with("sha256", sha.as_str()).with("guarded", *g)).collect();
        Json::obj()
            .with("capability", "Device")
            .with("tcb", "Foreign")
            .with("erasable", false)
            .with("accel_abi_version", crate::device::ACCEL_ABI_VERSION as i64)
            .with("devices", Json::Array(devices))
            .with("kernels", Json::Array(kernels))
            .with("note", DEVICE_UNPINNED_NOTE)
    }
}

/// v0.8 `ker audit` numerics section.
#[derive(Clone, Debug, Default)]
pub struct NumericalAudit {
    /// The package's `[numerical] backend` (`reference` for a single file).
    pub backend: String,
    /// Every fast (reassociating) contraction user code calls, in the
    /// package and its dependencies: these run on `backend`.
    pub fast_contractions: Vec<FastContraction>,
    /// `@exact` functions (no fast contraction anywhere inside).
    pub exact: Vec<String>,
    /// `@kernel` functions (exported by `ker build --emit-stablehlo`).
    pub kernels: Vec<String>,
}

impl NumericalAudit {
    fn of(c: &Checked) -> NumericalAudit {
        let r = &c.resolved;
        let line = |d: DefId, sp: crate::span::Span| c.sources.files().get(r.def(d).source.0 as usize).map(|f| f.line_col(sp.start).line).unwrap_or(0);
        let fast = crate::tensor_attrs::fast_contractions(r, &c.typed)
            .into_iter()
            .map(|(d, function, op, sp)| {
                let info = r.def(d);
                let path = &r.modules[info.module].path;
                FastContraction {
                    function,
                    op: op.replace('`', ""),
                    line: line(d, sp),
                    module: if path.is_empty() { "main".to_string() } else { path.join("::") },
                    file: c.sources.files().get(info.source.0 as usize).map(|f| f.name.clone()).unwrap_or_default(),
                }
            })
            .collect();
        let names = |k: AttrKind| crate::tensor_attrs::attributed(r, k).into_iter().map(|d| r.def(d).name.clone()).collect();
        NumericalAudit { backend: crate::pkg::manifest::NumericalBackend::Reference.as_str().to_string(), fast_contractions: fast, exact: names(AttrKind::Exact), kernels: names(AttrKind::Kernel) }
    }

    /// Anything to report beyond the default backend.
    pub fn is_interesting(&self) -> bool {
        self.backend != "reference" || !self.fast_contractions.is_empty() || !self.exact.is_empty() || !self.kernels.is_empty()
    }

    pub fn render(&self) -> String {
        let mut out = format!("\nnumerical backend: {} (fast contractions run here; strict sums and @exact code never do)\n", self.backend);
        if self.fast_contractions.is_empty() {
            out.push_str("  fast contractions: none\n");
        } else {
            out.push_str(&format!("  fast contractions ({}):\n", self.fast_contractions.len()));
            for f in &self.fast_contractions {
                out.push_str(&format!("    {}  {} ({}, {}:{})\n", f.function, f.op, f.module, f.file, f.line));
            }
        }
        out.push_str(&format!("  @exact: {}\n", if self.exact.is_empty() { "none".to_string() } else { self.exact.join(", ") }));
        out.push_str(&format!("  @kernel: {}\n", if self.kernels.is_empty() { "none".to_string() } else { self.kernels.join(", ") }));
        out
    }

    pub fn to_json(&self) -> Json {
        Json::obj()
            .with("backend", self.backend.as_str())
            .with(
                "fast_contractions",
                Json::Array(
                    self.fast_contractions
                        .iter()
                        .map(|f| Json::obj().with("function", f.function.as_str()).with("op", f.op.as_str()).with("line", f.line).with("module", f.module.as_str()).with("file", f.file.as_str()))
                        .collect(),
                ),
            )
            .with("exact", self.exact.clone())
            .with("kernels", self.kernels.clone())
    }
}

/// One fast contraction in `ker audit` (rc2: with its module and file, so
/// a dependency's contractions are told apart from the package's own).
#[derive(Clone, Debug, Default)]
pub struct FastContraction {
    pub function: String,
    pub op: String,
    pub line: usize,
    /// The module path (`pkg::sub`; `main` for an entry file).
    pub module: String,
    pub file: String,
}

/// One law instance in `ker audit`.
#[derive(Clone, Debug)]
pub struct LawEntry {
    /// `"trait"` or `"effect"`.
    pub kind: String,
    pub owner: String,
    /// `Int` (for `impl Monoid[Int]`), `State[Int] for run_state`, or empty
    /// for an effect law no `test laws` binding checks.
    pub instance: String,
    pub law: String,
    /// `unchecked`, `tested`, `proved` or `unlawful`.
    pub status: String,
    /// The `@unlawful` reason.
    pub reason: Option<String>,
    /// Only `proved` licenses optimizer rewrites.
    pub licenses_rewrites: bool,
    /// The generated `ker test` property, when one runs.
    pub test: Option<String>,
    /// `without state` or `by obs` when an effect law skips comparing the
    /// raw handler state; empty otherwise.
    pub observe: String,
    pub file: String,
    pub line: usize,
}

fn law_entries(c: &Checked) -> Vec<LawEntry> {
    let mut out: Vec<LawEntry> = c
        .resolved
        .laws
        .iter()
        .filter(|l| !c.resolved.modules[l.module].is_std())
        .map(|l| {
            let f = c.sources.get(l.source);
            LawEntry {
                kind: l.kind.to_string(),
                owner: l.owner.clone(),
                instance: l.instance.clone(),
                law: l.law.clone(),
                status: l.status.as_str().to_string(),
                reason: match &l.status {
                    LawStatus::Unlawful(r) => Some(r.clone()),
                    _ => None,
                },
                licenses_rewrites: l.status.licenses_rewrites(),
                test: l.test_name.clone(),
                observe: l.observe.clone(),
                file: f.name.clone(),
                line: f.line_col(l.span.start).line,
            }
        })
        .collect();
    out.sort_by(|a, b| (&a.kind, &a.owner, &a.instance, &a.law).cmp(&(&b.kind, &b.owner, &b.instance, &b.law)));
    out
}

impl LawEntry {
    /// `Monoid[Int]::assoc` or `State::get_put for run_state`.
    fn label(&self) -> String {
        match (self.kind.as_str(), self.instance.is_empty()) {
            ("trait", _) => format!("{}[{}]::{}", self.owner, self.instance, self.law),
            (_, true) => format!("{}::{}", self.owner, self.law),
            _ => match self.instance.split_once(" for ") {
                Some((ty, h)) => format!("{}::{} for {}", ty, self.law, h),
                None => format!("{}::{}", self.instance, self.law),
            },
        }
    }
}

/// v1.2: the effects `main` of the entry module performs (empty when
/// there is none).
pub(crate) fn main_effects(c: &Checked) -> Vec<String> {
    let r = &c.resolved;
    match r.scopes[r.entry_module()].values.get("main") {
        Some(ValueRef::Def(m)) => row_of(c, *m).map(|(l, _)| l).unwrap_or_default(),
        _ => vec![],
    }
}

/// v1.2: whether `d` performs `Foreign`, or returns a closure that does.
/// `Foreign` is operation-less and non-erasable: no handler discharges it
/// and trust.ker cannot vouch for it.
pub(crate) fn foreign_use_or_latent(c: &Checked, d: DefId) -> bool {
    if row_of(c, d).is_some_and(|(ls, _)| ls.iter().any(|l| l == "Foreign")) {
        return true;
    }
    let used = adt_used_params(c);
    latent_effects(c, d, &used).0.iter().any(|l| l == "Foreign")
}

/// v1.2 Wave 3: `d` returns a function (or data holding one) that performs
/// `Foreign` (its own row aside).
pub(crate) fn latent_foreign(c: &Checked, d: DefId) -> bool {
    let used = adt_used_params(c);
    latent_effects(c, d, &used).0.iter().any(|l| l == "Foreign")
}

fn row_of(c: &Checked, d: DefId) -> Option<(Vec<String>, bool)> {
    let row = c.typed.fn_rows.get(&d)?;
    let (labels, tail) = row.row_parts();
    // The hidden `Foreign~unsync` (Wave 6A F2) is a typing marker; the audit
    // reports the certified wrapper behind it as `Foreign` TCB.
    let mut ls: Vec<String> = labels.into_iter().map(|(l, _)| l).filter(|l| l != crate::types::FOREIGN_UNSYNC).collect();
    ls.sort();
    ls.dedup();
    Some((ls, !matches!(tail, Ty::RowEmpty)))
}

/// For every ADT in `c`, compute which of its type parameters actually appear
/// in a value/result position of some reachable constructor field (least fixed
/// point, ignoring unused/phantom parameters and function-parameter positions).
/// Because this operates on `TypeId`s without expanding instantiations, even
/// polymorphic-recursive ADTs (`type Bomb[a] = More(Bomb[(a, a, a, a)]) | Stop`)
/// finish in linear time with zero type-size blowup.
pub(crate) fn adt_used_params(c: &Checked) -> Vec<Vec<bool>> {
    let mut used: Vec<Vec<bool>> = c.resolved.types.iter().map(|ti| vec![false; ti.params.len()]).collect();
    fn mark_positive(t: &Ty, used: &[Vec<bool>], out: &mut [bool]) -> bool {
        let mut changed = false;
        let mut work = vec![t];
        while let Some(cur) = work.pop() {
            match cur {
                Ty::Gen(i) => {
                    if let Some(slot) = out.get_mut(*i as usize) {
                        if !*slot {
                            *slot = true;
                            changed = true;
                        }
                    }
                }
                Ty::Fn(_, ret, _) => work.push(ret),
                Ty::Con(TyCon::Adt(tid), args) => {
                    for (i, arg) in args.iter().enumerate() {
                        if used[tid.index()].get(i).copied().unwrap_or(false) {
                            work.push(arg);
                        }
                    }
                }
                Ty::Con(_, args) | Ty::Tuple(args) => work.extend(args.iter()),
                Ty::Record(row) => work.push(row),
                Ty::RowExt(_, args, rest) => {
                    work.extend(args.iter());
                    work.push(rest);
                }
                _ => {}
            }
        }
        changed
    }
    loop {
        let mut changed = false;
        for ti in &c.resolved.types {
            let mut next = used[ti.id.index()].clone();
            for ctor in &ti.ctors {
                if let Some(Ty::Fn(fields, _, _)) = c.typed.ctor_schemes.get(ctor.index()).map(|sc| &sc.ty) {
                    for f in fields {
                        if mark_positive(f, &used, &mut next) {
                            changed = true;
                        }
                    }
                }
            }
            used[ti.id.index()] = next;
        }
        if !changed {
            break;
        }
    }
    used
}

/// Effect labels and row-polymorphism of the functions inside definition `d`'s
/// result type, and of what those functions return in turn (review D3).
/// Parameters of a returned function are skipped: effects of a callback it
/// calls show up in its own row.
pub(crate) fn latent_effects(c: &Checked, d: DefId, used_params: &[Vec<bool>]) -> (Vec<String>, bool) {
    let root = match c.resolved.def(d).kind {
        DefKind::Let => match c
            .typed
            .schemes
            .get(&d)
            .map(|sc| c.typed.subst.zonk(&sc.ty))
            .or_else(|| c.typed.def_types.get(&d).map(|t| c.typed.subst.zonk(t)))
        {
            Some(t) => t,
            None => return (vec![], false),
        },
        _ => match c.typed.schemes.get(&d).map(|sc| c.typed.subst.zonk(&sc.ty)) {
            Some(Ty::Fn(_, ret, _)) => *ret,
            _ => return (vec![], false),
        },
    };
    let mut labels: BTreeSet<String> = BTreeSet::new();
    let mut latent_poly = false;
    let mut seen_adts: HashSet<crate::resolve::TypeId> = HashSet::new();
    let mut work = vec![root];
    while let Some(t) = work.pop() {
        match t {
            Ty::Fn(_, r, row) => {
                let (ls, tail) = row.row_parts();
                labels.extend(ls.into_iter().map(|(l, _)| l).filter(|l| l != crate::types::FOREIGN_UNSYNC));
                if !matches!(tail, Ty::RowEmpty) {
                    latent_poly = true;
                }
                work.push(*r);
            }
            Ty::Con(TyCon::Adt(tid), args) => {
                // Only traverse type arguments that actually appear in a
                // reachable constructor field (avoids phantom false positives),
                // and expand each ADT's constructor fields at most once without
                // instantiating (avoids polymorphic-recursive ADT blowup).
                for (i, arg) in args.into_iter().enumerate() {
                    if used_params[tid.index()].get(i).copied().unwrap_or(false) {
                        work.push(arg);
                    }
                }
                if seen_adts.insert(tid) {
                    for ctor in &c.resolved.ty(tid).ctors {
                        if let Some(Ty::Fn(fields, _, _)) = c.typed.ctor_schemes.get(ctor.index()).map(|sc| &sc.ty) {
                            work.extend(fields.iter().cloned());
                        }
                    }
                }
            }
            Ty::Con(_, args) | Ty::Tuple(args) => work.extend(args),
            Ty::Record(row) => work.push(*row),
            Ty::RowExt(_, args, rest) => {
                work.extend(args);
                work.push(*rest);
            }
            _ => {}
        }
    }
    (labels.into_iter().collect(), latent_poly)
}

/// Effects a definition performs directly (operations it names, including
/// scoped `cap effect` operations recorded in `typed.insts`).
fn direct_ops(c: &Checked, d: DefId) -> Vec<(String, String)> {
    let r = &c.resolved;
    let mut out = Vec::new();
    let mut visit = |e: &Expr| {
        let op_id = match r.res.get(&e.id) {
            Some(Res::Value(ValueRef::Op(o))) => Some(*o),
            _ => match c.typed.insts.get(&e.id).map(|i| &i.target) {
                Some(crate::infer::Target::Value(ValueRef::Op(o))) => Some(*o),
                _ => None,
            },
        };
        if let Some(o) = op_id {
            let op = r.op(o);
            let eff = r.effect(op.effect);
            out.push((eff.label.clone(), format!("{}.{}", eff.name, op.name)));
        }
    };
    let item = r.item(d);
    match &item.kind {
        ItemKind::Fn(f) => crate::totality::visit_block(&f.body, &mut visit),
        ItemKind::Let(l) => crate::totality::visit_expr(&l.value, &mut visit),
        ItemKind::Impl(imp) => {
            if let Some(f) = r.def(d).method.and_then(|m| imp.methods.get(m)) {
                crate::totality::visit_block(&f.body, &mut visit)
            }
        }
        _ => {}
    }
    out
}

fn label_matches(a: &str, b: &str) -> bool {
    a == b || label_name(a) == label_name(b)
}

/// All leaf operations reachable from `start` whose effect label escapes in
/// `effects` or `latent` (direct calls and returned closures), sorted & deduped.
fn leaf_sinks(c: &Checked, start: DefId, effects: &[String], latent: &[String], used_params: &[Vec<bool>]) -> Vec<String> {
    if effects.is_empty() && latent.is_empty() {
        return Vec::new();
    }
    let r = &c.resolved;
    let want: Vec<&str> = effects.iter().chain(latent.iter()).map(|s| s.as_str()).collect();
    let wants = |l: &str| want.iter().any(|w| label_matches(l, w));
    let mut sinks: BTreeSet<String> = BTreeSet::new();
    let mut seen: HashSet<DefId> = HashSet::from([start]);
    let mut q = VecDeque::from([start]);
    while let Some(d) = q.pop_front() {
        for (l, op) in direct_ops(c, d) {
            if wants(&l) {
                sinks.insert(op);
            }
        }
        for dep in r.graph_with_dispatch().deps(d) {
            if (!is_fn(r, *dep) && r.def(*dep).kind != DefKind::Let) || seen.contains(dep) {
                continue;
            }
            let performs = row_of(c, *dep).map(|(ls, _)| ls.iter().any(|l| wants(l))).unwrap_or(false);
            let lat = latent_effects(c, *dep, used_params).0.iter().any(|l| wants(l));
            if performs || lat {
                seen.insert(*dep);
                q.push_back(*dep);
            }
        }
    }
    sinks.into_iter().collect()
}

/// Built-in host effects that definition `d` installs a `handle` over.
fn intercepts_host(c: &Checked, d: DefId) -> Vec<String> {
    let r = &c.resolved;
    let mut hosts: BTreeSet<String> = BTreeSet::new();
    let mut visit = |e: &Expr| {
        if matches!(e.kind, ExprKind::Handle(..)) {
            if let Some(hi) = c.typed.handlers.get(&e.id) {
                if let Some(eff) = hi.effect {
                    let info = r.effect(eff);
                    if info.host {
                        hosts.insert(info.name.clone());
                    }
                }
            }
        }
    };
    let item = r.item(d);
    match &item.kind {
        ItemKind::Fn(f) => crate::totality::visit_block(&f.body, &mut visit),
        ItemKind::Let(l) => crate::totality::visit_expr(&l.value, &mut visit),
        ItemKind::Impl(imp) => {
            if let Some(f) = r.def(d).method.and_then(|m| imp.methods.get(m)) {
                crate::totality::visit_block(&f.body, &mut visit);
            }
        }
        _ => {}
    }
    hosts.into_iter().collect()
}

fn propagate_reverse(r: &Resolved, set: &mut HashSet<DefId>) {
    let g = r.graph_with_dispatch();
    loop {
        let mut changed = false;
        for d in &r.defs {
            if set.contains(&d.id) {
                continue;
            }
            if g.deps(d.id).iter().any(|dep| set.contains(dep)) {
                set.insert(d.id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Definitions that rely (directly or transitively) on a runtime-checked
/// `decreases` measure for termination. `total fn` proves `decreases`
/// statically and is never reported as `guarded`.
fn compute_guarded_defs(r: &Resolved) -> HashSet<DefId> {
    let mut set = HashSet::new();
    for d in &r.defs {
        if d.is_std {
            continue;
        }
        if let Some(f) = r.fn_decl(d.id) {
            if !f.is_total && f.contracts.iter().any(|c| c.kind == ContractKind::Decreases) {
                set.insert(d.id);
                continue;
            }
            let mut local_dec = false;
            crate::totality::visit_block(&f.body, &mut |e| {
                if let ExprKind::Block(b) = &e.kind {
                    for s in &b.stmts {
                        if let Stmt::Fn(lf) = s {
                            if !lf.is_total && lf.contracts.iter().any(|c| c.kind == ContractKind::Decreases) {
                                local_dec = true;
                            }
                        }
                    }
                }
            });
            if local_dec {
                set.insert(d.id);
            }
        }
    }
    propagate_reverse(r, &mut set);
    set.retain(|d| !r.fn_decl(*d).is_some_and(|f| f.is_total));
    set
}

/// Definitions that directly or transitively call `debug_trace`.
fn compute_debug_trace_defs(r: &Resolved) -> HashSet<DefId> {
    let mut set = HashSet::new();
    let is_dt = |e: &Expr| matches!(r.res.get(&e.id), Some(Res::Value(ValueRef::Builtin(b))) if r.builtins[b.index()].name == "debug_trace");
    for d in &r.defs {
        let mut hit = false;
        let mut visit = |e: &Expr| {
            if is_dt(e) {
                hit = true;
            }
        };
        match &r.item(d.id).kind {
            ItemKind::Fn(f) => {
                for c in &f.contracts {
                    crate::totality::visit_expr(&c.expr, &mut visit);
                }
                crate::totality::visit_block(&f.body, &mut visit);
            }
            ItemKind::Let(l) => crate::totality::visit_expr(&l.value, &mut visit),
            ItemKind::Impl(imp) => {
                if let Some(f) = d.method.and_then(|m| imp.methods.get(m)) {
                    for c in &f.contracts {
                        crate::totality::visit_expr(&c.expr, &mut visit);
                    }
                    crate::totality::visit_block(&f.body, &mut visit);
                }
            }
            _ => {}
        }
        if hit {
            set.insert(d.id);
        }
    }
    propagate_reverse(r, &mut set);
    set
}

fn is_trap_free_builtin(name: &str, module: Option<&str>) -> bool {
    matches!(
        (module, name),
        (
            None,
            "approx"
                | "cmp"
                | "to_float"
                | "wrapping_add"
                | "wrapping_sub"
                | "wrapping_mul"
                | "bit_xor"
                | "bit_and"
                | "show"
                | "push"
        ) | (Some("dict" | "sorted_dict" | "set" | "array"), "empty" | "len")
          | (Some("str"), "len" | "char_len" | "parse_int" | "parse_float" | "starts_with" | "ends_with" | "trim" | "contains")
    )
}

/// Collect custom core-trait impl methods (`Eq`, `Ord`, `Show`, `Display`)
/// reachable through `ty` (including nested containers and ADT fields), and
/// report whether `ty` contains an unresolved/polymorphic type variable whose
/// concrete impl is unknown.
fn collect_core_trait_deps(
    c: &Checked,
    tr_names: &[&str],
    ty: &Ty,
    out_deps: &mut Vec<DefId>,
    poly_hit: &mut bool,
    visiting: &mut HashSet<crate::resolve::TypeId>,
) {
    let r = &c.resolved;
    let z = c.typed.subst.zonk(ty);
    match &z {
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) => {
            *poly_hit = true;
        }
        Ty::Con(TyCon::Adt(tid), args) => {
            for tr_name in tr_names {
                if let Some(tr) = r.trait_named(tr_name) {
                    if let Some(crate::infer::Instance::Impl(imp, _)) = c.typed.instance_for(r, tr, &z) {
                        out_deps.extend(r.impls[imp.index()].methods.iter().map(|(_, md)| *md));
                    }
                }
            }
            for a in args {
                collect_core_trait_deps(c, tr_names, a, out_deps, poly_hit, visiting);
            }
            if visiting.insert(*tid) {
                for cid in &r.ty(*tid).ctors {
                    if let Some(sc) = c.typed.ctor_schemes.get(cid.index()) {
                        if let Ty::Fn(fields, _, _) = &sc.ty {
                            for ft in fields {
                                let inst = ft.instantiate(args);
                                collect_core_trait_deps(c, tr_names, &inst, out_deps, poly_hit, visiting);
                            }
                        }
                    }
                }
                visiting.remove(tid);
            }
        }
        Ty::Con(_, args) | Ty::Tuple(args) => {
            for a in args {
                collect_core_trait_deps(c, tr_names, a, out_deps, poly_hit, visiting);
            }
        }
        Ty::Record(row) => {
            let (fields, tail) = row.row_parts();
            if tail != Ty::RowEmpty {
                *poly_hit = true;
            }
            for (_, fts) in fields {
                for ft in fts {
                    collect_core_trait_deps(c, tr_names, &ft, out_deps, poly_hit, visiting);
                }
            }
        }
        _ => {}
    }
}

/// Definitions that may trap at runtime (conservatively `true` when unknown).
fn compute_may_trap_defs(c: &Checked) -> HashSet<DefId> {
    let r = &c.resolved;
    let mut set = HashSet::new();
    let mut extra_deps: HashMap<DefId, Vec<DefId>> = HashMap::new();
    let types_with_invariants: HashSet<crate::resolve::TypeId> = c.typed.invariants.iter().map(|i| i.type_id).collect();
    let is_float = |e: &Expr| {
        c.typed
            .expr_types
            .get(&e.id)
            .is_some_and(|t| matches!(c.typed.subst.zonk(t), Ty::Con(TyCon::Float | TyCon::F32, _)))
    };
    let is_std_compare_wrapper = |d: DefId| {
        let di = r.def(d);
        di.is_std && matches!(di.name.as_str(), "eq" | "cmp" | "lt" | "le" | "gt" | "ge")
    };
    let check_block = |b: &Block, is_std_wrapper: bool, deps: &mut Vec<DefId>| -> bool {
        let mut traps = false;
        let scan_stmts = |blk: &Block, traps: &mut bool| {
            for s in &blk.stmts {
                if let Stmt::Assign { target, op, .. } = s {
                    if op.is_some() || target.segs.iter().any(|seg| matches!(seg, PlaceSeg::Index(_))) {
                        *traps = true;
                    }
                }
            }
        };
        scan_stmts(b, &mut traps);
        crate::totality::visit_block(b, &mut |e| {
            match &e.kind {
                ExprKind::Block(inner) => scan_stmts(inner, &mut traps),
                ExprKind::Index(..)
                | ExprKind::Assert(_)
                | ExprKind::Hole(_)
                | ExprKind::Handle(..)
                | ExprKind::Resume(_)
                | ExprKind::For { .. }
                | ExprKind::While { .. }
                | ExprKind::Try(_) => {
                    traps = true;
                }
                ExprKind::Interp(parts) => {
                    for part in parts {
                        if let InterpPart::Expr { expr, spec } = part {
                            if spec.as_ref().is_some_and(|s| !s.is_empty()) {
                                traps = true;
                            } else if let Some(ty) = c.typed.expr_types.get(&expr.id) {
                                let mut poly = false;
                                collect_core_trait_deps(c, &["Display", "Show"], ty, deps, &mut poly, &mut HashSet::new());
                                if poly {
                                    traps = true;
                                }
                            }
                        }
                    }
                }
                ExprKind::Binary(BinOp::Mod, ..) => traps = true,
                ExprKind::Binary(BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div, ..) => {
                    if !is_float(e) {
                        traps = true;
                    }
                }
                ExprKind::Binary(op @ (BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge), a, _) => {
                    if !is_std_wrapper {
                        if let Some(ty) = c.typed.expr_types.get(&a.id) {
                            let trs: &[&str] = match op {
                                BinOp::Eq | BinOp::Ne => &["Eq"],
                                _ => &["Ord"],
                            };
                            let mut poly = false;
                            collect_core_trait_deps(c, trs, ty, deps, &mut poly, &mut HashSet::new());
                            if poly {
                                traps = true;
                            }
                        }
                    }
                }
                ExprKind::Unary(UnOp::Neg, _) => {
                    if !is_float(e) {
                        traps = true;
                    }
                }
                ExprKind::StructLit { .. } => {
                    if let Some(t) = c.typed.expr_types.get(&e.id) {
                        if let Ty::Con(TyCon::Adt(tid), _) = c.typed.subst.zonk(t) {
                            if types_with_invariants.contains(&tid) {
                                traps = true;
                            }
                        }
                    }
                }
                ExprKind::Call(..) | ExprKind::Binary(BinOp::Pipe, ..) => {
                    let Some((callee, args)) = e.call_parts() else { return };
                    // Receiver dot-call (e.g. `x.show()`, `xs.eq(ys)`, `xs.cmp(ys)`).
                    if let Some(dc) = c.typed.dot_calls.get(&e.id) {
                        let recv_ty = match &callee.kind {
                            ExprKind::Field(base, _, _) => c.typed.expr_types.get(&base.id),
                            _ => None,
                        };
                        match dc {
                            crate::infer::DotCall::Fn(ValueRef::Builtin(b)) => {
                                let bi = &r.builtins[b.index()];
                                if !is_trap_free_builtin(bi.name, bi.module) {
                                    traps = true;
                                } else if bi.module.is_none() && matches!(bi.name, "show" | "cmp") {
                                    let trs: &[&str] = if bi.name == "show" { &["Show"] } else { &["Ord"] };
                                    if let Some(ty) = recv_ty {
                                        let mut poly = false;
                                        collect_core_trait_deps(c, trs, ty, deps, &mut poly, &mut HashSet::new());
                                        if poly {
                                            traps = true;
                                        }
                                    }
                                }
                            }
                            crate::infer::DotCall::Fn(ValueRef::Def(cd)) => {
                                let di = r.def(*cd);
                                let trs: Option<&[&str]> = if di.is_std {
                                    match di.name.as_str() {
                                        "eq" => Some(&["Eq"]),
                                        "cmp" | "lt" | "le" | "gt" | "ge" => Some(&["Ord"]),
                                        "to_string" | "display" => Some(&["Display", "Show"]),
                                        _ => None,
                                    }
                                } else {
                                    None
                                };
                                if let Some(trs) = trs {
                                    if let Some(ty) = recv_ty {
                                        let mut poly = false;
                                        collect_core_trait_deps(c, trs, ty, deps, &mut poly, &mut HashSet::new());
                                        if poly {
                                            traps = true;
                                        }
                                    }
                                } else {
                                    deps.push(*cd);
                                }
                            }
                            _ => {
                                if r.dispatch_uses.get(&callee.id).is_none_or(|u| u.direct.is_none()) {
                                    traps = true;
                                }
                            }
                        }
                        return;
                    }
                    match r.res.get(&callee.id) {
                        Some(Res::Value(ValueRef::Builtin(b))) => {
                            let bi = &r.builtins[b.index()];
                            if !is_trap_free_builtin(bi.name, bi.module) {
                                traps = true;
                            } else if bi.module.is_none() && matches!(bi.name, "show" | "cmp") {
                                let trs: &[&str] = if bi.name == "show" { &["Show"] } else { &["Ord"] };
                                if let Some(arg0) = args.first().and_then(|a| c.typed.expr_types.get(&a.id)) {
                                    let mut poly = false;
                                    collect_core_trait_deps(c, trs, arg0, deps, &mut poly, &mut HashSet::new());
                                    if poly {
                                        traps = true;
                                    }
                                }
                            }
                        }
                        Some(Res::Value(ValueRef::Def(cd))) => {
                            let di = r.def(*cd);
                            let trs: Option<&[&str]> = if di.is_std {
                                match di.name.as_str() {
                                    "eq" => Some(&["Eq"]),
                                    "cmp" | "lt" | "le" | "gt" | "ge" => Some(&["Ord"]),
                                    "to_string" | "display" => Some(&["Display", "Show"]),
                                    _ => None,
                                }
                            } else {
                                None
                            };
                            if let Some(trs) = trs {
                                if let Some(arg0) = args.first().and_then(|a| c.typed.expr_types.get(&a.id)) {
                                    let mut poly = false;
                                    collect_core_trait_deps(c, trs, arg0, deps, &mut poly, &mut HashSet::new());
                                    if poly {
                                        traps = true;
                                    }
                                }
                            }
                        }
                        Some(Res::Value(ValueRef::Ctor(cid))) => {
                            if types_with_invariants.contains(&r.ctor(*cid).type_id) {
                                traps = true;
                            }
                        }
                        Some(Res::Value(ValueRef::Method(tr, _)))
                            if crate::contracts::is_builtin_len_call(r, &c.typed, *tr, args.first().copied())
                                || (r.trait_(*tr).name == "Wrapping"
                                    && r.modules[r.trait_(*tr).module].is_std()
                                    && args.first().and_then(|a| c.typed.expr_types.get(&a.id)).is_some_and(|t| {
                                        matches!(c.typed.subst.zonk(t), Ty::Con(con, _) if con.is_integer())
                                    })) => {}
                        _ => {
                            if r.dispatch_uses.get(&callee.id).is_none_or(|u| u.direct.is_none()) {
                                traps = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        });
        traps
    };
    for d in &r.defs {
        if let Some(f) = r.fn_decl(d.id) {
            let poly = row_of(c, d.id).map(|(_, p)| p).unwrap_or(false);
            let mut deps = Vec::new();
            let direct_trap = check_block(&f.body, is_std_compare_wrapper(d.id), &mut deps);
            if !f.contracts.is_empty() || poly || direct_trap {
                set.insert(d.id);
            }
            if !deps.is_empty() {
                extra_deps.insert(d.id, deps);
            }
        }
    }
    let g = r.graph_with_dispatch();
    loop {
        let mut changed = false;
        for d in &r.defs {
            if set.contains(&d.id) || is_std_compare_wrapper(d.id) {
                continue;
            }
            let via_graph = g.deps(d.id).iter().any(|dep| set.contains(dep));
            let via_extra = extra_deps.get(&d.id).is_some_and(|ds| ds.iter().any(|dep| set.contains(dep)));
            if via_graph || via_extra {
                set.insert(d.id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    set
}

/// Definitions that directly or transitively perform checked integer arithmetic
/// that can overflow (`+`, `-`, `*`, unary `-`, signed `int::quot`/`floor_div`,
/// `to_int`).
fn compute_may_overflow_defs(c: &Checked) -> HashSet<DefId> {
    let r = &c.resolved;
    let mut set = HashSet::new();
    let mut extra_deps: HashMap<DefId, Vec<DefId>> = HashMap::new();
    let is_int_or_poly = |ty: &Ty| match c.typed.subst.zonk(ty) {
        Ty::Con(con, _) => con.is_integer(),
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) => true,
        _ => false,
    };
    let is_signed_int_or_poly = |ty: &Ty| match c.typed.subst.zonk(ty) {
        Ty::Con(con, _) => con.is_integer() && !con.is_unsigned(),
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) => true,
        _ => false,
    };
    let check_block = |b: &Block, deps: &mut Vec<DefId>| -> bool {
        let mut ov = false;
        fn scan_stmts(
            blk: &Block,
            c: &Checked,
            is_int_or_poly: &impl Fn(&Ty) -> bool,
            ov: &mut bool,
        ) {
            for s in &blk.stmts {
                match s {
                    Stmt::Assign { op: Some(aop), value, .. } => {
                        if matches!(aop, AssignOp::Add | AssignOp::Sub | AssignOp::Mul)
                            && c.typed.expr_types.get(&value.id).is_some_and(is_int_or_poly)
                        {
                            *ov = true;
                        }
                    }
                    Stmt::Fn(fd) => scan_stmts(&fd.body, c, is_int_or_poly, ov),
                    _ => {}
                }
            }
        }
        scan_stmts(b, c, &is_int_or_poly, &mut ov);
        crate::totality::visit_block(b, &mut |e| match &e.kind {
            ExprKind::Block(inner)
            | ExprKind::Lambda(_, inner)
            | ExprKind::If(_, inner, _)
            | ExprKind::For { body: inner, .. }
            | ExprKind::While { body: inner, .. } => {
                scan_stmts(inner, c, &is_int_or_poly, &mut ov);
            }
            ExprKind::Binary(BinOp::Add | BinOp::Sub | BinOp::Mul, ..) => {
                if c.typed.expr_types.get(&e.id).is_some_and(&is_int_or_poly) {
                    ov = true;
                }
            }
            ExprKind::Unary(UnOp::Neg, _) => {
                if c.typed.expr_types.get(&e.id).is_some_and(&is_signed_int_or_poly) {
                    ov = true;
                }
            }
            ExprKind::Call(..) | ExprKind::Binary(BinOp::Pipe, ..) => {
                let Some((callee, _)) = e.call_parts() else { return };
                if let Some(dc) = c.typed.dot_calls.get(&e.id) {
                    match dc {
                        crate::infer::DotCall::Fn(ValueRef::Builtin(b)) => {
                            let bi = &r.builtins[b.index()];
                            if (bi.module == Some("int") && bi.name == "quot")
                                || (bi.module.is_none() && matches!(bi.name, "to_int" | "floor_div"))
                            {
                                ov = true;
                            }
                        }
                        crate::infer::DotCall::Fn(ValueRef::Def(cd)) => {
                            deps.push(*cd);
                        }
                        crate::infer::DotCall::Method(tr, _) => {
                            let tn = r.trait_(*tr).name.as_str();
                            if matches!(tn, "Add" | "Sub" | "Mul") && c.typed.expr_types.get(&e.id).is_some_and(&is_int_or_poly) {
                                ov = true;
                            } else if tn == "Neg" && c.typed.expr_types.get(&e.id).is_some_and(&is_signed_int_or_poly) {
                                ov = true;
                            }
                        }
                        _ => {}
                    }
                    return;
                }
                match r.res.get(&callee.id) {
                    Some(Res::Value(ValueRef::Builtin(b))) => {
                        let bi = &r.builtins[b.index()];
                        if (bi.module == Some("int") && bi.name == "quot")
                            || (bi.module.is_none() && matches!(bi.name, "to_int" | "floor_div"))
                        {
                            ov = true;
                        }
                    }
                    Some(Res::Value(ValueRef::Method(tr, _))) => {
                        let tn = r.trait_(*tr).name.as_str();
                        if matches!(tn, "Add" | "Sub" | "Mul") && c.typed.expr_types.get(&e.id).is_some_and(&is_int_or_poly) {
                            ov = true;
                        } else if tn == "Neg" && c.typed.expr_types.get(&e.id).is_some_and(&is_signed_int_or_poly) {
                            ov = true;
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        });
        ov
    };
    for d in &r.defs {
        if d.is_std {
            if matches!(d.name.as_str(), "floor_div" | "abs" | "sum" | "range::len" | "range__len") {
                set.insert(d.id);
            }
            continue;
        }
        if let Some(f) = r.fn_decl(d.id) {
            let mut deps = Vec::new();
            if check_block(&f.body, &mut deps) {
                set.insert(d.id);
            }
            if !deps.is_empty() {
                extra_deps.insert(d.id, deps);
            }
        }
    }
    let g = r.graph_with_dispatch();
    loop {
        let mut changed = false;
        for d in &r.defs {
            if d.is_std || set.contains(&d.id) {
                continue;
            }
            let via_graph = g.deps(d.id).iter().any(|dep| set.contains(dep));
            let via_extra = extra_deps.get(&d.id).is_some_and(|ds| ds.iter().any(|dep| set.contains(dep)));
            if via_graph || via_extra {
                set.insert(d.id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    set
}

fn provenance(c: &Checked, start: DefId, label: &str, used_params: &[Vec<bool>]) -> Vec<String> {
    let r = &c.resolved;
    let mut prev: HashMap<DefId, DefId> = HashMap::new();
    let mut seen: HashSet<DefId> = HashSet::from([start]);
    let mut q = VecDeque::from([start]);
    while let Some(d) = q.pop_front() {
        let leaf = if label == crate::types::DIVERGE {
            c.typed.div_reasons.get(&d).map(|_| "possible non-termination".to_string())
        } else {
            direct_ops(c, d).into_iter().find(|(l, _)| label_matches(l, label)).map(|(_, op)| op)
        };
        if let Some(leaf) = leaf {
            let mut chain = vec![leaf];
            let mut cur = d;
            chain.push(r.def(cur).name.clone());
            while let Some(p) = prev.get(&cur) {
                cur = *p;
                chain.push(r.def(cur).name.clone());
            }
            chain.reverse();
            return chain;
        }
        for dep in r.graph_with_dispatch().deps(d) {
            if (!is_fn(r, *dep) && r.def(*dep).kind != DefKind::Let) || seen.contains(dep) {
                continue;
            }
            // Follow callees that perform the effect, and callees that
            // return a closure performing it (review D3).
            let performs = row_of(c, *dep).map(|(ls, _)| ls.iter().any(|l| l == label)).unwrap_or(false);
            if performs || latent_effects(c, *dep, used_params).0.iter().any(|l| l == label) {
                seen.insert(*dep);
                prev.insert(*dep, d);
                q.push_back(*dep);
            }
        }
    }
    // A label the signature grants (`! {Console}` grants `Stdout`, `Stderr`
    // and `Stdin`; so does a returned `() -> String ! {FS}` for its closure)
    // that no callee and no function argument performs.
    let mentions = |t: &Ty| {
        let mut hit = false;
        t.walk(&mut |t| hit |= matches!(t, Ty::RowExt(l, _, _) if l == label));
        hit
    };
    let (from_args, in_result) = match c.typed.schemes.get(&start).map(|sc| &sc.ty) {
        Some(Ty::Fn(params, ret, _)) => (params.iter().any(|p| mentions(p)), mentions(ret)),
        _ => (false, false),
    };
    if !from_args && (in_result || r.fn_decl(start).is_some_and(|f| f.row.is_some())) {
        return vec![r.def(start).name.clone(), "(declared in the signature)".to_string()];
    }
    vec![r.def(start).name.clone(), "(effect from a function argument or handler)".to_string()]
}

pub fn audit(c: &Checked) -> Audit {
    let r = &c.resolved;
    let digests = hash::digest_program(r);
    let used_params = adt_used_params(c);
    let guarded_defs = compute_guarded_defs(r);
    let debug_trace_defs = compute_debug_trace_defs(r);
    let may_trap_defs = compute_may_trap_defs(c);
    let may_overflow_defs = compute_may_overflow_defs(c);
    let mut entries = Vec::new();
    for d in user_defs(c) {
        if !is_fn(r, d) {
            continue;
        }
        let Some((effects, polymorphic)) = row_of(c, d) else { continue };
        let chains = |ls: &[String]| ls.iter().map(|l| (l.clone(), provenance(c, d, l, &used_params))).collect();
        let (latent, latent_polymorphic) = latent_effects(c, d, &used_params);
        let (provenance, latent_provenance) = (chains(&effects), chains(&latent));
        let may_div = effects.iter().any(|l| l == crate::types::DIVERGE)
            || c.typed.div_reasons.contains_key(&d)
            || c.div.contains_key(&crate::totality::DivKey::Def(d));
        let termination = if may_div {
            "may-diverge".to_string()
        } else if guarded_defs.contains(&d) {
            "guarded".to_string()
        } else {
            "proved".to_string()
        };
        let sinks = leaf_sinks(c, d, &effects, &latent, &used_params);
        let host_intercepts = intercepts_host(c, d);
        let (proved_obligations, unproved_domain_obligations) =
            c.obligations.for_def(d).fold((0, 0), |(p, u), s| if s.proved { (p + 1, u) } else { (p, u + 1) });
        let ensures = c.contracts.iter().filter(|x| x.def == d && x.kind.is_ensures());
        let (proved_ensures, total_ensures) = ensures.fold((0, 0), |(p, t), x| (p + usize::from(x.status == ContractStatus::Proved), t + 1));
        entries.push(AuditEntry {
            def: d,
            name: r.def(d).name.clone(),
            signature: signature(c, d),
            pure_total: effects.is_empty() && !polymorphic && latent.is_empty() && !latent_polymorphic,
            effects,
            polymorphic,
            provenance,
            latent_effects: latent,
            latent_polymorphic,
            latent_provenance,
            termination,
            may_trap: may_trap_defs.contains(&d),
            may_overflow: may_overflow_defs.contains(&d),
            proved_obligations,
            unproved_domain_obligations,
            proved_ensures,
            total_ensures,
            debug_trace: debug_trace_defs.contains(&d),
            leaf_sinks: sinks,
            intercepts_host: host_intercepts,
            digest: digests.def_digest(d).to_string(),
            dep_digest: digests.dep_digest(d).to_string(),
        });
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    let entry_mod = r.entry_module();
    let program = match r.scopes[entry_mod].values.get("main") {
        Some(ValueRef::Def(m)) => row_of(c, *m).map(|(l, _)| l).unwrap_or_default(),
        _ => vec![],
    };
    let entry_file = c.sources.get(c.entry);
    let effects_use_device = entries.iter().any(|e| e.effects.iter().chain(&e.latent_effects).any(|l| l == "DeviceOpen" || l.starts_with("Device")));
    // v1.2 Wave 3: `Foreign` stays in the audit even where a `trusted
    // pure` certificate erased it from a wrapper's row.
    let foreign: Vec<String> = entries
        .iter()
        .filter(|e| e.effects.iter().chain(&e.latent_effects).any(|l| l == "Foreign") || !crate::ffi::reachable_externs(r, &[e.def]).is_empty())
        .map(|e| e.name.clone())
        .collect();
    let externs = ExternAudit::of(c);
    Audit {
        file: entry_file.name.clone(),
        source_digest: entry_file.sha256_digest().to_string(),
        tool_version: env!("CARGO_PKG_VERSION").to_string(),
        entries,
        program,
        laws: law_entries(c),
        numerical: NumericalAudit::of(c),
        device: DeviceAudit::of(c, effects_use_device),
        foreign,
        externs,
    }
}

fn provenance_json(p: &[(String, Vec<String>)]) -> Json {
    Json::Array(p.iter().map(|(l, ch)| Json::obj().with("effect", l.as_str()).with("chain", ch.clone())).collect())
}

impl Audit {
    pub fn render(&self) -> String {
        let mut out = format!("capability audit: {}\n", self.file);
        out.push_str(&format!("source digest: {} (ker {})\n", self.source_digest, self.tool_version));
        if self.program.is_empty() {
            out.push_str("program (main) needs: nothing\n\n");
        } else {
            out.push_str(&format!("program (main) needs: {}\n\n", self.program.join(", ")));
        }
        let width = self.entries.iter().map(|e| e.name.len()).max().unwrap_or(0);
        for e in &self.entries {
            let caps = if e.pure_total {
                "PURE/TOTAL".to_string()
            } else {
                let mut s = e.effects.join(", ");
                if e.polymorphic {
                    if !s.is_empty() {
                        s.push_str(" + ");
                    }
                    s.push_str("effects of its function arguments");
                }
                if s.is_empty() {
                    s.push_str("EXECUTION-PURE");
                }
                if !e.latent_effects.is_empty() || e.latent_polymorphic {
                    let mut ls = e.latent_effects.join(", ");
                    if e.latent_polymorphic {
                        if !ls.is_empty() {
                            ls.push_str(" + ");
                        }
                        ls.push_str("polymorphic effects");
                    }
                    s.push_str(&format!("; RETURNS CLOSURE WITH {}", ls));
                }
                s
            };
            out.push_str(&format!("  {:width$}  {}\n", e.name, caps, width = width));
            let dt = if e.debug_trace { ", debug_trace: true" } else { "" };
            out.push_str(&format!(
                "  {:width$}    termination: {}, may_trap: {}, may_overflow: {}{}\n",
                "", e.termination, e.may_trap, e.may_overflow, dt,
                width = width
            ));
            if e.proved_obligations + e.unproved_domain_obligations + e.total_ensures > 0 {
                out.push_str(&format!(
                    "  {:width$}    obligations: {} proved, {} unproved; ensures: {}/{} proved\n",
                    "", e.proved_obligations, e.unproved_domain_obligations, e.proved_ensures, e.total_ensures,
                    width = width
                ));
            }
            if !e.leaf_sinks.is_empty() {
                out.push_str(&format!("  {:width$}    leaf sinks: {}\n", "", e.leaf_sinks.join(", "), width = width));
            }
            if !e.intercepts_host.is_empty() {
                out.push_str(&format!("  {:width$}    intercepts host: {}\n", "", e.intercepts_host.join(", "), width = width));
            }
            for (l, chain) in &e.provenance {
                out.push_str(&format!("  {:width$}    {}: {}\n", "", l, chain.join(" -> "), width = width));
            }
            for (l, chain) in &e.latent_provenance {
                out.push_str(&format!("  {:width$}    {} (returned closure): {}\n", "", l, chain.join(" -> "), width = width));
            }
        }
        if !self.laws.is_empty() {
            let unlawful = self.laws.iter().filter(|l| l.status == "unlawful").count();
            out.push_str(&format!("\nlaws ({} total, {} @unlawful; only proved laws license rewrites):\n", self.laws.len(), unlawful));
            let labels: Vec<String> = self.laws.iter().map(LawEntry::label).collect();
            let width = labels.iter().map(|l| l.len()).max().unwrap_or(0);
            for (l, label) in self.laws.iter().zip(&labels) {
                let detail = match (&l.reason, &l.test) {
                    (Some(r), _) => format!("UNLAWFUL: {:?}", r),
                    (None, Some(_)) if l.observe.is_empty() => "tested by `ker test` (sampled, not proved)".to_string(),
                    (None, Some(_)) => match l.observe.strip_prefix("by ") {
                        Some(f) => format!("tested by `ker test` by {f}: compares {f}() instead of the handler state (sampled, not proved)"),
                        None => format!("tested by `ker test` {}: handler state not compared (sampled, not proved)", l.observe),
                    },
                    (None, None) if l.kind == "effect" && l.instance.is_empty() => "unchecked (no `test laws` binding)".to_string(),
                    (None, None) if l.status == "unchecked" => "unchecked (generic impl: no generated inputs)".to_string(),
                    (None, None) => l.status.to_uppercase(),
                };
                out.push_str(&format!("  {:width$}  {}  ({}:{})\n", label, detail, l.file, l.line, width = width));
            }
        }
        if self.numerical.is_interesting() {
            out.push_str(&self.numerical.render());
        }
        if self.device.used {
            out.push_str(&self.device.render());
        }
        if !self.foreign.is_empty() {
            out.push_str(&format!("\nforeign: Foreign (TCB, non-erasable): {}\n", self.foreign.join(", ")));
        }
        if !self.externs.is_empty() {
            out.push_str("extern \"C\" (Foreign + NativeFFI, non-erasable):\n");
            for x in &self.externs {
                out.push_str(&format!("  {}  C symbol `{}`: {}\n", x.name, x.symbol, x.prototype));
                out.push_str(&format!("    package {} native_digest {}; {}\n", x.package, x.native_digest, x.trust_text()));
            }
        }
        out
    }

    pub fn to_json(&self) -> Json {
        Json::obj()
            .with("schema_version", crate::diag::SCHEMA_VERSION).with("protocol", crate::json::PROTOCOL_VERSION)
            .with("tool", "ker audit")
            .with("tool_version", self.tool_version.as_str())
            .with("file", self.file.as_str())
            .with("source_digest", self.source_digest.as_str())
            .with("program", self.program.clone())
            .with("numerical", self.numerical.to_json())
            .with("device", self.device.to_json())
            .with(
                "foreign",
                if self.foreign.is_empty() {
                    Json::Null
                } else {
                    Json::obj()
                        .with("capability", "Foreign")
                        .with("tcb", "Foreign")
                        .with("erasable", false)
                        .with("definitions", self.foreign.clone())
                        .with("native_ffi", !self.externs.is_empty())
                        .with("externs", Json::Array(self.externs.iter().map(ExternAudit::to_json).collect()))
                },
            )
            .with(
                "definitions",
                Json::Array(
                    self.entries
                        .iter()
                        .map(|e| {
                            Json::obj()
                                .with("name", e.name.as_str())
                                .with("signature", e.signature.as_str())
                                .with("pure_total", e.pure_total)
                                .with("effects", e.effects.clone())
                                .with("polymorphic", e.polymorphic)
                                .with("provenance", provenance_json(&e.provenance))
                                .with("latent_effects", e.latent_effects.clone())
                                .with("latent_polymorphic", e.latent_polymorphic)
                                .with("latent_provenance", provenance_json(&e.latent_provenance))
                                .with("termination", e.termination.as_str())
                                .with("may_trap", e.may_trap)
                                .with("may_overflow", e.may_overflow)
                                .with("proved_obligations", e.proved_obligations)
                                .with("unproved_domain_obligations", e.unproved_domain_obligations)
                                .with("proved_ensures", e.proved_ensures)
                                .with("total_ensures", e.total_ensures)
                                .with("debug_trace", e.debug_trace)
                                .with("leaf_sinks", e.leaf_sinks.clone())
                                .with("intercepts_host", e.intercepts_host.clone())
                                .with("digest", e.digest.as_str())
                                .with("dep_digest", e.dep_digest.as_str())
                        })
                        .collect(),
                ),
            )
            .with(
                "laws",
                Json::Array(
                    self.laws
                        .iter()
                        .map(|l| {
                            let opt = |v: &Option<String>| v.as_ref().map(|s| Json::from(s.as_str())).unwrap_or(Json::Null);
                            Json::obj()
                                .with("kind", l.kind.as_str())
                                .with("owner", l.owner.as_str())
                                .with("instance", l.instance.as_str())
                                .with("law", l.law.as_str())
                                .with("status", l.status.as_str())
                                .with("unlawful", l.status == "unlawful")
                                .with("reason", opt(&l.reason))
                                .with("licenses_rewrites", l.licenses_rewrites)
                                .with("test", opt(&l.test))
                                .with("observe", if l.observe.is_empty() { Json::Null } else { Json::from(l.observe.as_str()) })
                                .with("file", l.file.as_str())
                                .with("line", l.line)
                        })
                        .collect(),
                ),
            )
    }
}

// ---------------------------------------------------------------------------
// Query

#[derive(Clone, Debug, PartialEq)]
enum RowQuery {
    /// Performs at least these effects.
    Includes(Vec<Vec<String>>),
    /// Performs exactly these effects (and nothing polymorphic).
    Exact(Vec<Vec<String>>),
    /// Performs only effects from this set.
    Subset(Vec<Vec<String>>),
}

/// Each query label as the set of effect names it stands for: an effect is
/// itself, a row alias (`Console`, `FS`) its expansion. A function
/// "includes" an alias when it performs any effect of it.
fn expand_query_labels(c: &Checked, names: Vec<String>) -> Vec<Vec<String>> {
    let r = &c.resolved;
    let m = r.entry_module();
    names
        .into_iter()
        .map(|n| {
            let Some(a) = r.lookup_row_alias(m, &Path::simple(n.clone(), crate::span::Span::new(0, 0))) else { return vec![n] };
            let mut out = Vec::new();
            let mut stack = vec![a];
            let mut seen = HashSet::new();
            while let Some(a) = stack.pop() {
                if !seen.insert(a) {
                    continue;
                }
                let info = r.row_alias(a);
                for l in &info.row.labels {
                    match r.lookup_row_alias(info.module, &l.name) {
                        Some(b) => stack.push(b),
                        None => out.push(l.name.name.clone()),
                    }
                }
            }
            out.sort();
            out.dedup();
            out
        })
        .collect()
}

#[derive(Clone, Debug)]
pub struct QueryHit {
    pub def: DefId,
    pub name: String,
    pub kind: String,
    pub signature: String,
    pub file: String,
    pub line: usize,
    pub col: usize,
    pub span: crate::span::Span,
    pub digest: String,
}

#[derive(Clone, Debug)]
pub struct QueryResult {
    pub query: String,
    pub hits: Vec<QueryHit>,
}

fn parse_row_labels(text: &str) -> Result<Vec<String>, String> {
    let t = text.trim();
    let t = t.strip_prefix('!').unwrap_or(t).trim();
    let inner = t.strip_prefix('{').and_then(|x| x.strip_suffix('}')).ok_or_else(|| format!("expected an effect row like `! {{Console}}`, found `{}`", text))?;
    let mut out: Vec<String> = inner.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    out.sort();
    out.dedup();
    Ok(out)
}

/// Run a query: a type pattern (`(Int) -> Int`, `(List[a]) -> List[a]`),
/// an effect query (`! {Console}`), `exact ! {}` or `subset ! {Console, Rand}`.
pub fn query(c: &Checked, q: &str) -> Result<QueryResult, String> {
    let r = &c.resolved;
    let digests = hash::digest_program(r);
    let trimmed = q.trim();
    let row_q = if let Some(rest) = trimmed.strip_prefix("exact") {
        Some(RowQuery::Exact(expand_query_labels(c, parse_row_labels(rest)?)))
    } else if let Some(rest) = trimmed.strip_prefix("subset") {
        Some(RowQuery::Subset(expand_query_labels(c, parse_row_labels(rest)?)))
    } else if trimmed.starts_with('!') {
        Some(RowQuery::Includes(expand_query_labels(c, parse_row_labels(trimmed)?)))
    } else {
        None
    };
    let mut hits = Vec::new();
    match row_q {
        Some(rq) => {
            for d in user_defs(c) {
                if !is_fn(r, d) {
                    continue;
                }
                let Some((labels, poly)) = row_of(c, d) else { continue };
                // Match by effect name: a shadowed user effect's label
                // carries a `#id` suffix (and an instanced one an `@`) that
                // queries never spell.
                let labels: Vec<String> = labels.iter().map(|l| label_name(l).to_string()).collect();
                let hits_all = |groups: &[Vec<String>]| groups.iter().all(|g| g.iter().any(|w| labels.contains(w)));
                let within = |groups: &[Vec<String>]| labels.iter().all(|l| groups.iter().any(|g| g.contains(l)));
                let ok = match &rq {
                    RowQuery::Includes(want) => hits_all(want),
                    RowQuery::Exact(want) => !poly && hits_all(want) && within(want),
                    // Review N4: an effect-polymorphic function can perform
                    // whatever its caller allows, so it is not confined to a
                    // closed capability set.
                    RowQuery::Subset(allowed) => !poly && within(allowed),
                };
                if ok {
                    hits.push(hit(c, &digests, d));
                }
            }
        }
        None => {
            let mut next = 0u32;
            let te = crate::parser::parse_type_str(trimmed, &mut next).map_err(|d| format!("cannot parse the type pattern: {}", d.message))?;
            let has_row = matches!(&te, TypeExpr::Fn { row: Some(_), .. });
            for d in user_defs(c) {
                if !is_fn(r, d) {
                    continue;
                }
                let Some(sc) = c.typed.schemes.get(&d) else { continue };
                if matches_pattern(c, sc, &te, has_row) {
                    hits.push(hit(c, &digests, d));
                }
            }
        }
    }
    hits.sort_by(|a, b| (a.name.as_str(), a.file.as_str(), a.line).cmp(&(b.name.as_str(), b.file.as_str(), b.line)));
    Ok(QueryResult { query: q.to_string(), hits })
}

fn hit(c: &Checked, digests: &Digests, d: DefId) -> QueryHit {
    let (file, line, col) = location(c, d);
    let di = c.resolved.def(d);
    QueryHit { def: d, name: di.name.clone(), kind: di.kind.as_str().to_string(), signature: signature(c, d), file, line, col, span: di.span, digest: digests.def_digest(d).to_string() }
}

/// Does the scheme unify with the pattern? Pattern type variables are
/// flexible; a pattern without `!` matches any effects.
fn matches_pattern(c: &Checked, sc: &Scheme, te: &TypeExpr, has_row: bool) -> bool {
    let r = &c.resolved;
    let mut s: Subst = c.typed.subst.clone();
    let args: Vec<Ty> = sc.kinds.iter().map(|k| s.fresh(*k)).collect();
    let ty = sc.ty.instantiate(&args);
    let mut vars: HashMap<String, Ty> = HashMap::new();
    for v in type_vars_of(te) {
        let fresh = s.fresh(Kind::Type);
        vars.insert(v, fresh);
    }
    let Some(pat) = pattern_ty(r, te, &mut vars, &mut s) else { return false };
    let (pat, ty) = match (pat, ty) {
        (Ty::Fn(pp, pr, prow), Ty::Fn(tp, tr, trow)) => {
            if has_row {
                let want: BTreeSet<String> = prow.row_parts().0.into_iter().map(|(l, _)| l).collect();
                let have: BTreeSet<String> = s.zonk(&trow).row_parts().0.into_iter().map(|(l, _)| l).collect();
                if want != have {
                    return false;
                }
            }
            let rv = s.fresh_erow();
            let rv2 = s.fresh_erow();
            (Ty::Fn(pp, pr, Box::new(rv)), Ty::Fn(tp, tr, Box::new(rv2)))
        }
        other => other,
    };
    s.unify(&pat, &ty).is_ok()
}

fn pattern_ty(r: &Resolved, te: &TypeExpr, vars: &mut HashMap<String, Ty>, s: &mut Subst) -> Option<Ty> {
    use crate::resolve::TypeRef;
    use crate::types::TyCon;
    Some(match te {
        TypeExpr::Var(v, _) => vars.get(v).cloned()?,
        TypeExpr::Infer(_) => s.fresh_ty(),
        TypeExpr::Nat(n, _) => Ty::Con(crate::types::TyCon::Fin(*n), vec![]),
        TypeExpr::Tuple(items, _) if items.is_empty() => Ty::unit(),
        TypeExpr::Tuple(items, _) => Ty::Tuple(items.iter().map(|i| pattern_ty(r, i, vars, s)).collect::<Option<_>>()?),
        TypeExpr::Fn { params, ret, row, .. } => {
            let p = params.iter().map(|i| pattern_ty(r, i, vars, s)).collect::<Option<_>>()?;
            let rt = pattern_ty(r, ret, vars, s)?;
            let row = match row {
                Some(rw) => {
                    // Review N6: an unknown effect label matches nothing
                    // (instead of being dropped from the pattern).
                    let labels: Vec<(String, Vec<Ty>)> = rw.labels.iter().map(|l| r.lookup_effect(r.entry_module(), &l.name).map(|e| (r.effect(e).label.clone(), vec![]))).collect::<Option<_>>()?;
                    Ty::row(labels, Ty::RowEmpty)
                }
                None => s.fresh_erow(),
            };
            Ty::Fn(p, Box::new(rt), Box::new(row))
        }
        TypeExpr::Record { fields, rest, .. } => {
            let tail = if rest.is_some() { s.fresh_rrow() } else { Ty::RowEmpty };
            let labels = fields.iter().map(|(n, t)| Some((crate::types::field_label(n), vec![pattern_ty(r, t, vars, s)?]))).collect::<Option<Vec<_>>>()?;
            Ty::Record(Box::new(Ty::row(labels, tail)))
        }
        TypeExpr::Named { path, args, .. } => {
            let args: Vec<Ty> = args.iter().map(|a| pattern_ty(r, a, vars, s)).collect::<Option<_>>()?;
            match r.lookup_type(r.entry_module(), path)? {
                TypeRef::Type(tid) => {
                    let ti = r.ty(tid);
                    let con = ti.builtin.map(|b| b.tycon()).unwrap_or(TyCon::Adt(tid));
                    Ty::Con(con, args)
                }
                TypeRef::Alias(_) => return None,
            }
        }
    })
}

impl QueryResult {
    pub fn render(&self) -> String {
        let mut out = format!("query: {}\n", self.query);
        if self.hits.is_empty() {
            out.push_str("  (no matches)\n");
        }
        for h in &self.hits {
            out.push_str(&format!("  {}:{}:{}  {}\n      digest {}\n", h.file, h.line, h.col, h.signature, &h.digest[..16.min(h.digest.len())]));
        }
        out
    }

    pub fn to_json(&self) -> Json {
        Json::obj().with("schema_version", crate::diag::SCHEMA_VERSION).with("protocol", crate::json::PROTOCOL_VERSION).with("tool", "ker query").with("query", self.query.as_str()).with(
            "results",
            Json::Array(
                self.hits
                    .iter()
                    .map(|h| {
                        Json::obj()
                            .with("name", h.name.as_str())
                            .with("kind", h.kind.as_str())
                            .with("signature", h.signature.as_str())
                            .with("file", h.file.as_str())
                            .with("line", h.line)
                            .with("col", h.col)
                            .with("span", Json::obj().with("start", h.span.start).with("end", h.span.end))
                            .with("digest", h.digest.as_str())
                    })
                    .collect(),
            ),
        )
    }
}

// ---------------------------------------------------------------------------
// Interface

/// Signature-only view of the entry module (and its non-std modules):
/// declarations, inferred function signatures with effects and bounds, and
/// contracts with their static status. Bodies are omitted.
pub fn iface(c: &Checked) -> String {
    let r = &c.resolved;
    let mut out = String::new();
    for (mi, m) in r.modules.iter().enumerate() {
        if m.is_std() {
            continue;
        }
        let title = if m.path.is_empty() { c.sources.get(m.source).name.clone() } else { m.path.join("::") };
        out.push_str(&format!("// interface of {}\n", title));
        let mut defs: Vec<&crate::resolve::DefInfo> = r.defs.iter().filter(|d| d.module == mi).collect();
        defs.sort_by_key(|d| (d.item, d.method));
        let mut last_item = usize::MAX;
        for d in defs {
            if is_derived(d) {
                continue;
            }
            let item = &m.ast.items[d.item];
            match (&item.kind, d.kind) {
                (ItemKind::Type(_) | ItemKind::Alias(_) | ItemKind::Effect(_) | ItemKind::Trait(_), _) => {
                    let text = c.sources.get(m.source).slice(item.span).to_string();
                    out.push('\n');
                    out.push_str(&strip_bodies_decl(&text));
                    out.push('\n');
                }
                (ItemKind::Fn(f), DefKind::Fn) => {
                    out.push('\n');
                    let vis = if f.vis.is_pub() { "pub " } else { "" };
                    out.push_str(vis);
                    out.push_str(&signature(c, d.id));
                    out.push('\n');
                    for (i, k) in f.contracts.iter().enumerate() {
                        let status = c.contracts.iter().find(|x| x.def == d.id && x.index == i).map(|x| x.status);
                        let tag = match status {
                            Some(ContractStatus::Proved) => "  // proved",
                            Some(ContractStatus::FailedStatic) => "  // FAILS",
                            Some(ContractStatus::RuntimeCheck) => "  // checked at run time",
                            None => "",
                        };
                        out.push_str(&format!("  {} {}{}\n", k.kind.as_str(), crate::fmt::expr_to_string(&k.expr), tag));
                    }
                    if let Some(reason) = c.typed.div_reasons.get(&d.id) {
                        out.push_str(&format!("  // may diverge: {}\n", reason));
                    }
                }
                (ItemKind::Impl(imp), DefKind::Impl) => {
                    if last_item != d.item {
                        out.push_str(&format!("\nimpl {}[{}]\n", imp.trait_name.to_text(), crate::fmt::type_to_string(&imp.ty)));
                    }
                }
                (ItemKind::Impl(_), DefKind::ImplMethod) => {
                    out.push_str(&format!("  {}\n", signature(c, d.id)));
                }
                (ItemKind::Let(_), _) => {
                    let ty = c.typed.def_types.get(&d.id).map(|t| TyPrinter::new(r, &c.typed.subst).ty(t)).unwrap_or_else(|| "?".into());
                    out.push_str(&format!("\nlet {}: {}\n", d.name, ty));
                }
                (ItemKind::Test(_), _) => out.push_str(&format!("\ntest {:?}\n", d.name)),
                (ItemKind::Prop(_), _) => out.push_str(&format!("\ntest {:?} (property)\n", d.name)),
                _ => {}
            }
            last_item = d.item;
        }
    }
    out
}

/// Declarations have no bodies; keep their text but drop doc comments' blank noise.
fn strip_bodies_decl(text: &str) -> String {
    text.trim_end().to_string()
}
