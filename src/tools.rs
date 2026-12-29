//! AI-agent engines over a checked program: capability `audit`, type and
//! effect `query`, and signature-only `iface`.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use crate::ast::*;
use crate::contracts::ContractStatus;
use crate::driver::Checked;
use crate::hash::{self, Digests};
use crate::json::Json;
use crate::resolve::{CallableId, Code, DefId, DefKind, EffectId, Res, Resolved, ValueRef};
use crate::types::{label_name, Pred, Scheme, Subst, Ty, TyCon, TyPrinter};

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
    // Every bound a caller must meet: traits, then the built-in predicates
    // (`Send[a]`, `Pure[e]`, ...). `Carries` has no surface form; `iface`
    // words it (see `carried_divergence`).
    let mut bs: Vec<String> = sc.bounds.iter().map(|(t, b)| format!("{}[{}]", r.trait_(*t).name, pr.ty(b))).collect();
    bs.extend(sc.preds.iter().filter(|p| !matches!(p, Pred::Carries(..))).map(|p| format!("{}[{}]", p.name(), pr.ty(p.subject()))));
    if !bs.is_empty() {
        s.push_str(" where ");
        s.push_str(&bs.join(", "));
    }
    (s, spans)
}

/// The parameters of `d` whose function may make `d` diverge: `d` hands
/// them to `isolate::run` or `par_map`, which finish only if that function
/// does, and `d`'s own row takes its `Diverge` from theirs (`Carries`).
fn carried_divergence(c: &Checked, d: DefId) -> Vec<String> {
    let (Some(sc), Some(f)) = (c.typed.schemes.get(&d), c.resolved.fn_decl(d)) else { return Vec::new() };
    let Ty::Fn(params, ..) = &sc.ty else { return Vec::new() };
    let carried: Vec<Ty> = sc.preds.iter().filter_map(|p| if let Pred::Carries(from, _) = p { Some(from.row_parts().1) } else { None }).collect();
    let mentions = |t: &Ty| {
        let mut hit = false;
        t.walk(&mut |x| hit |= carried.contains(x));
        hit
    };
    f.params.iter().zip(params).filter(|(_, t)| mentions(t)).map(|(p, _)| format!("`{}`", p.name)).collect()
}

fn location(c: &Checked, d: DefId) -> (String, usize, usize) {
    let di = c.resolved.def(d);
    let f = c.sources.get(di.source);
    let lc = f.line_col(di.span.start);
    (f.name.clone(), lc.line, lc.col)
}

/// Definitions the user wrote: not the prelude, and not those the compiler
/// or the REPL made (`$default:f.x`, `State::record`, a variable's snapshot).
fn user_defs(c: &Checked) -> Vec<DefId> {
    c.resolved.defs.iter().filter(|d| !d.is_std && !is_derived(d)).map(|d| d.id).collect()
}

/// Did the compiler make this definition? A name no program can write says
/// so. (An impl and its methods are named after their type, `a::T` say.)
fn is_derived(d: &crate::resolve::DefInfo) -> bool {
    matches!(d.kind, DefKind::Fn | DefKind::Let | DefKind::Type) && crate::resolve::is_synthetic_name(&d.name)
}

fn is_fn(r: &Resolved, d: DefId) -> bool {
    matches!(r.def(d).kind, DefKind::Fn | DefKind::ImplMethod)
}

// ---------------------------------------------------------------------------
// Audit

#[derive(Clone, Debug)]
pub struct AuditEntry {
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
        let names = |k: AttrKind| crate::tensor_attrs::attributed_names(r, k);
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

fn row_labels_and_poly(row: &Ty) -> (Vec<String>, bool) {
    let (labels, tail) = row.row_parts();
    // The hidden `Foreign~unsync` (Wave 6A F2) is a typing marker; the audit
    // reports the certified wrapper behind it as `Foreign` TCB.
    let mut ls: Vec<String> = labels.into_iter().map(|(l, _)| l).filter(|l| l != crate::types::FOREIGN_UNSYNC).collect();
    ls.sort();
    ls.dedup();
    (ls, !matches!(tail, Ty::RowEmpty))
}

fn row_of(c: &Checked, d: DefId) -> Option<(Vec<String>, bool)> {
    let row = c.typed.fn_rows.get(&d)?;
    Some(row_labels_and_poly(row))
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct AdtParamUse {
    pub pos_val: bool,
    pub neg_val: bool,
    pub pos_eff_row: bool,
    pub neg_eff_row: bool,
}

fn instantiate_op_ty(osc: &crate::types::Scheme, eff_params: usize, args: &[Ty]) -> Ty {
    osc.ty.map_vars(&mut |x| match *x {
        Ty::Gen(j) => {
            let idx = j as usize;
            if idx < eff_params && idx < args.len() {
                Some(args[idx].clone())
            } else if osc.kinds.get(idx).is_some_and(|k| k.is_row()) {
                Some(Ty::RowEmpty)
            } else {
                Some(Ty::Error)
            }
        }
        _ => None,
    })
}

/// Most distinct effect instantiations one type walk expands. The
/// arguments of a recursive effect can keep growing; past this many the walk
/// assumes the worst.
const MAX_EFFECT_EXPANSIONS: usize = 256;

type EffectSeen = HashSet<(crate::resolve::EffectId, bool, Vec<Ty>)>;

/// Push the operation signatures of the effect named by row label `label`,
/// instantiated at `args`: parameters at polarity `pos`, results flipped.
/// Returns false, pushing nothing more, once the walk would expand more
/// than [`MAX_EFFECT_EXPANSIONS`] instantiations.
fn expand_effect_ops(c: &Checked, label: &str, args: &[Ty], pos: bool, seen: &mut EffectSeen, push: &mut dyn FnMut(Ty, bool)) -> bool {
    let base = label.split('@').next().unwrap_or(label);
    for eff in c.resolved.effects.iter().filter(|e| e.label == base) {
        let key = (eff.id, pos, args.to_vec());
        if seen.contains(&key) {
            continue;
        }
        if seen.len() >= MAX_EFFECT_EXPANSIONS {
            return false;
        }
        seen.insert(key);
        for op_id in &eff.ops {
            if let Some(osc) = c.typed.op_schemes.get(op_id.index()) {
                if let Ty::Fn(ps, ret, _) = c.typed.subst.zonk(&instantiate_op_ty(osc, eff.params.len(), args)) {
                    for p in ps {
                        push(p, pos);
                    }
                    push(*ret, !pos);
                }
            }
        }
    }
    true
}

/// Push each argument of an ADT whose parameter uses are `uses`, once per
/// way its parameter is used: `(arg, polarity, in_effect_row)`.
fn push_adt_args(uses: &[AdtParamUse], args: Vec<Ty>, pos: bool, push: &mut dyn FnMut(Ty, bool, bool)) {
    for (i, arg) in args.into_iter().enumerate() {
        let u = uses.get(i).copied().unwrap_or_default();
        for (on, p, row) in [(u.pos_val, pos, false), (u.neg_val, !pos, false), (u.pos_eff_row, pos, true), (u.neg_eff_row, !pos, true)] {
            if on {
                push(arg.clone(), p, row);
            }
        }
    }
}

/// For every ADT in `c`, compute which of its type parameters actually appear
/// in positive or negative value/result positions or `Ty::Fn` effect-row
/// positions of some reachable constructor field (least fixed point, ignoring
/// unused/phantom parameters). Because this operates on `TypeId`s without
/// expanding instantiations, even polymorphic-recursive ADTs
/// (`type Bomb[a] = More(Bomb[(a, a, a, a)]) | Stop`) finish in linear time
/// with zero type-size blowup.
pub(crate) fn adt_used_params(c: &Checked) -> Vec<Vec<AdtParamUse>> {
    let mut used: Vec<Vec<AdtParamUse>> = c.resolved.types.iter().map(|ti| vec![AdtParamUse::default(); ti.params.len()]).collect();
    for ti in &c.resolved.types {
        if ti.name == "Shared" && c.resolved.modules[ti.module].is_std() && !used[ti.id.index()].is_empty() {
            used[ti.id.index()][0].pos_val = true;
            used[ti.id.index()][0].neg_val = true;
        }
    }
    fn mark_params(t: &Ty, c: &Checked, used: &[Vec<AdtParamUse>], out: &mut [AdtParamUse]) -> bool {
        let mut changed = false;
        let mut seen_effs = EffectSeen::new();
        let mut work: Vec<(Ty, bool, bool)> = vec![(t.clone(), true, false)];
        while let Some((cur, pos, in_eff_row)) = work.pop() {
            match cur {
                Ty::Gen(i) => {
                    if let Some(slot) = out.get_mut(i as usize) {
                        let flag = match (pos, in_eff_row) {
                            (true, false) => &mut slot.pos_val,
                            (false, false) => &mut slot.neg_val,
                            (true, true) => &mut slot.pos_eff_row,
                            (false, true) => &mut slot.neg_eff_row,
                        };
                        if !*flag {
                            *flag = true;
                            changed = true;
                        }
                    }
                }
                Ty::Fn(ps, ret, row) => {
                    for p in ps {
                        work.push((p, !pos, false));
                    }
                    work.push((*ret, pos, false));
                    work.push((*row, pos, true));
                }
                Ty::Con(TyCon::Adt(tid), args) => push_adt_args(&used[tid.index()], args, pos, &mut |a, p, row| work.push((a, p, row))),
                Ty::Con(_, args) | Ty::Tuple(args) => {
                    for a in args {
                        work.push((a, pos, false));
                    }
                }
                Ty::Record(row) => work.push((*row, pos, false)),
                Ty::RowExt(label, args, rest) => {
                    for a in &args {
                        work.push((a.clone(), pos, false));
                    }
                    work.push((*rest, pos, in_eff_row));
                    if in_eff_row && !expand_effect_ops(c, &label, &args, pos, &mut seen_effs, &mut |t, p| work.push((t, p, false))) {
                        // Past the limit: assume every use.
                        let all = AdtParamUse { pos_val: true, neg_val: true, pos_eff_row: true, neg_eff_row: true };
                        for slot in out.iter_mut() {
                            changed |= *slot != all;
                            *slot = all;
                        }
                        return changed;
                    }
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
                        if mark_params(f, c, &used, &mut next) {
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

/// Effect labels and row-polymorphism of the functions a definition can hand
/// out — through its return value, nested closures (tracking variance so
/// even-negation CPS closures are collected while contravariant callbacks are
/// skipped), effect-row type arguments, and declared effect operation
/// signatures.
pub(crate) fn latent_effects(c: &Checked, d: DefId, used_params: &[Vec<AdtParamUse>]) -> (Vec<String>, bool) {
    match c.resolved.def(d).kind {
        DefKind::Let => match c
            .typed
            .schemes
            .get(&d)
            .map(|sc| c.typed.subst.zonk(&sc.ty))
            .or_else(|| c.typed.def_types.get(&d).map(|t| c.typed.subst.zonk(t)))
        {
            Some(t) => latent_effects_of_ty(c, t, false, used_params),
            None => (vec![], false),
        },
        _ => match c.typed.schemes.get(&d).map(|sc| c.typed.subst.zonk(&sc.ty)) {
            Some(t) => latent_effects_of_ty(c, t, true, used_params),
            None => (vec![], false),
        },
    }
}

pub(crate) fn latent_effects_of_ty(c: &Checked, root_ty: Ty, is_fn_sig: bool, used_params: &[Vec<AdtParamUse>]) -> (Vec<String>, bool) {
    let mut labels: BTreeSet<String> = BTreeSet::new();
    let mut latent_poly = false;
    let mut seen_adts: HashSet<(crate::resolve::TypeId, bool)> = HashSet::new();
    let mut seen_effs = EffectSeen::new();
    // Each entry: `(ty, pos, in_eff_row, from_adt_ctor)`.
    let mut work: Vec<(Ty, bool, bool, bool)> = Vec::new();
    let collect_row = |row: &Ty,
                       pos: bool,
                       from_adt_ctor: bool,
                       record_labels: bool,
                       labels: &mut BTreeSet<String>,
                       latent_poly: &mut bool,
                       seen_effs: &mut EffectSeen,
                       work: &mut Vec<(Ty, bool, bool, bool)>| {
        let (ls, tail) = row.row_parts();
        for (l, args) in ls {
            if record_labels && pos && l != crate::types::FOREIGN_UNSYNC {
                labels.insert(l.clone());
            }
            for a in &args {
                work.push((a.clone(), pos, false, from_adt_ctor));
            }
            if !expand_effect_ops(c, &l, &args, pos, seen_effs, &mut |t, p| work.push((t, p, false, from_adt_ctor))) {
                // Past the limit: the closures may perform anything.
                *latent_poly = true;
            }
        }
        if record_labels && pos && !matches!(tail, Ty::RowEmpty) && !(from_adt_ctor && matches!(tail, Ty::Gen(_))) {
            *latent_poly = true;
        }
    };
    if is_fn_sig {
        match root_ty {
            Ty::Fn(params, ret, row) => {
                work.push((*ret, true, false, false));
                for p in params {
                    work.push((p, false, false, false));
                }
                collect_row(&row, true, false, false, &mut labels, &mut latent_poly, &mut seen_effs, &mut work);
            }
            _ => return (vec![], false),
        }
    } else {
        work.push((root_ty, true, false, false));
    }
    while let Some((t, pos, in_eff_row, from_adt_ctor)) = work.pop() {
        if in_eff_row {
            collect_row(&t, pos, from_adt_ctor, true, &mut labels, &mut latent_poly, &mut seen_effs, &mut work);
            continue;
        }
        match t {
            Ty::Fn(ps, r, row) => {
                collect_row(&row, pos, from_adt_ctor, true, &mut labels, &mut latent_poly, &mut seen_effs, &mut work);
                work.push((*r, pos, false, from_adt_ctor));
                for p in ps {
                    work.push((p, !pos, false, from_adt_ctor));
                }
            }
            Ty::Con(TyCon::Adt(tid), args) => {
                // Only traverse type arguments that actually appear in a
                // reachable constructor field (avoids phantom false positives),
                // and expand each ADT's constructor fields at most once per
                // polarity without instantiating (avoids polymorphic-recursive
                // ADT blowup).
                push_adt_args(&used_params[tid.index()], args, pos, &mut |a, p, row| work.push((a, p, row, from_adt_ctor)));
                if seen_adts.insert((tid, pos)) {
                    for ctor in &c.resolved.ty(tid).ctors {
                        if let Some(Ty::Fn(fields, _, _)) = c.typed.ctor_schemes.get(ctor.index()).map(|sc| &sc.ty) {
                            for f in fields {
                                work.push((f.clone(), pos, false, true));
                            }
                        }
                    }
                }
            }
            Ty::Con(_, args) | Ty::Tuple(args) => {
                for a in args {
                    work.push((a, pos, false, from_adt_ctor));
                }
            }
            Ty::Record(row) => work.push((*row, pos, false, from_adt_ctor)),
            Ty::RowExt(_, args, rest) => {
                for a in args {
                    work.push((a, pos, false, from_adt_ctor));
                }
                work.push((*rest, pos, false, from_adt_ctor));
            }
            _ => {}
        }
    }
    (labels.into_iter().collect(), latent_poly)
}

/// The code definition `d` runs as a whole (its local `fn`s' included): a
/// function's contracts and body, or a top-level `let`'s initializer.
fn def_code(r: &Resolved, d: DefId) -> Vec<Code<'_>> {
    if is_fn(r, d) || r.def(d).kind == DefKind::Let {
        r.callable_code(CallableId::Def(d))
    } else {
        Vec::new()
    }
}

fn visit_code(code: &[Code], f: &mut dyn FnMut(&Expr)) {
    for piece in code {
        piece.visit(f);
    }
}

/// Call `f` on every block in `code`, nested ones and local `fn` bodies included.
fn for_each_block(code: &[Code], f: &mut dyn FnMut(&Block)) {
    fn block(b: &Block, f: &mut dyn FnMut(&Block)) {
        f(b);
        for s in &b.stmts {
            match s {
                Stmt::Fn(fd) => {
                    for c in &fd.contracts {
                        expr(&c.expr, f);
                    }
                    block(&fd.body, f);
                }
                Stmt::Assign { target, value, .. } => {
                    for seg in &target.segs {
                        if let PlaceSeg::Index(i) = seg {
                            expr(i, f);
                        }
                    }
                    expr(value, f);
                }
                Stmt::Let { value, .. } | Stmt::Var { value, .. } | Stmt::Expr(value) | Stmt::With { expr: value, .. } => expr(value, f),
            }
        }
        if let Some(t) = &b.tail {
            expr(t, f);
        }
    }
    fn expr(e: &Expr, f: &mut dyn FnMut(&Block)) {
        crate::totality::for_each_child(e, &mut |c| match c {
            crate::totality::Child::Expr(x) => expr(x, f),
            crate::totality::Child::Block(b) => block(b, f),
        });
    }
    for piece in code {
        match piece {
            Code::Block(b) => block(b, f),
            Code::Expr(e) => expr(e, f),
        }
    }
}

/// Effect operations `code` performs directly (operations it names,
/// including scoped `cap effect` operations recorded in `typed.insts`).
fn direct_ops(c: &Checked, code: &[Code]) -> Vec<(String, String)> {
    let r = &c.resolved;
    let mut out = Vec::new();
    visit_code(code, &mut |e| {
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
    });
    out
}

fn label_matches(a: &str, b: &str) -> bool {
    a == b || label_name(a) == label_name(b)
}

/// Built-in host effects that `code` installs a `handle` over.
fn intercepts_host(c: &Checked, code: &[Code]) -> Vec<String> {
    let r = &c.resolved;
    let mut hosts: BTreeSet<String> = BTreeSet::new();
    visit_code(code, &mut |e| {
        if matches!(e.kind, ExprKind::Handle(..)) {
            if let Some(eff) = c.typed.handlers.get(&e.id).and_then(|hi| hi.effect) {
                let info = r.effect(eff);
                if info.host {
                    hosts.insert(info.name.clone());
                }
            }
        }
    });
    hosts.into_iter().collect()
}

/// `code` declares a local function that relies on a run-time `decreases`.
fn has_runtime_decreases(code: &[Code]) -> bool {
    let mut hit = false;
    for_each_block(code, &mut |b| {
        hit |= b.stmts.iter().any(|s| matches!(s, Stmt::Fn(lf) if !lf.is_total && lf.contracts.iter().any(|c| c.kind == ContractKind::Decreases)));
    });
    hit
}

/// Whether callable `c` is written `total` (it proves its `decreases`
/// statically).
fn callable_is_total(r: &Resolved, c: CallableId) -> bool {
    match c {
        CallableId::Def(d) => r.fn_decl(d).is_some_and(|f| f.is_total),
        CallableId::Default(..) | CallableId::Inherited(..) => r.callable_trait_method(c).and_then(|(tr, i)| r.trait_(tr).methods.get(i as usize)).is_some_and(|m| m.is_total),
        CallableId::Local(b) => r.local_fn(b).is_some_and(|f| f.is_total),
    }
}

/// Callables that rely (directly or transitively) on a runtime-checked
/// `decreases` measure for termination. `total fn` proves `decreases`
/// statically and is never reported as `guarded`.
fn compute_guarded(r: &Resolved) -> HashSet<CallableId> {
    let seeds = r
        .callables
        .callables()
        .iter()
        .copied()
        .filter(|&c| !r.callable_is_std(c))
        .filter(|&c| {
            let decl = match c {
                CallableId::Def(d) => r.fn_decl(d),
                CallableId::Local(b) => r.local_fn(b),
                _ => None,
            };
            decl.is_some_and(|f| !f.is_total && f.contracts.iter().any(|k| k.kind == ContractKind::Decreases)) || has_runtime_decreases(&r.callable_code(c))
        })
        .collect();
    let mut set = r.callables.reaching(seeds, &HashMap::new(), |_| false);
    set.retain(|&c| !callable_is_total(r, c));
    set
}

fn calls_debug_trace(r: &Resolved, code: &[Code]) -> bool {
    let mut hit = false;
    visit_code(code, &mut |e| {
        hit |= matches!(r.res.get(&e.id), Some(Res::Value(ValueRef::Builtin(b))) if r.builtins[b.index()].name == "debug_trace");
    });
    hit
}

/// Callables that may run an `extern "C"` function, through a certified
/// wrapper or not.
fn compute_foreign(r: &Resolved) -> HashSet<CallableId> {
    let seeds = r.callables.callables().iter().copied().filter(|&c| matches!(c, CallableId::Def(d) if crate::ffi::is_extern(r, d))).collect();
    r.callables.reaching(seeds, &HashMap::new(), |_| false)
}

/// Callables that directly or transitively call `debug_trace`.
fn compute_debug_trace(r: &Resolved) -> HashSet<CallableId> {
    let seeds = r.callables.callables().iter().copied().filter(|&c| calls_debug_trace(r, &r.callable_code(c))).collect();
    r.callables.reaching(seeds, &HashMap::new(), |_| false)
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

/// Whether a literal at a type parameter may not fit the type it is
/// instantiated at (one at a fixed-width type is checked where it is written).
fn generic_lit_may_overflow(n: i64, ty: &Ty) -> bool {
    matches!(ty, Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_)) && !(0..=127).contains(&n)
}

/// Whether some type in `ty` needs a core-trait impl (`trs`) the checker
/// cannot name; the impls it can name go to `deps`.
fn core_trait_poly(c: &Checked, trs: &[&str], ty: Option<&Ty>, deps: &mut Vec<DefId>) -> bool {
    let Some(ty) = ty else { return false };
    let mut poly = false;
    collect_core_trait_deps(c, trs, ty, deps, &mut poly, &mut HashSet::new());
    poly
}

/// What a call or pipe `e` calls, and the value it is called on: a
/// dot-call's receiver, otherwise the first argument.
fn call_target<'e>(c: &Checked, e: &'e Expr) -> Option<(Option<ValueRef>, Option<&'e Expr>)> {
    let (callee, args) = e.call_parts()?;
    Some(match c.typed.dot_calls.get(&e.id) {
        Some(dc) => {
            let recv = match &callee.kind {
                ExprKind::Field(base, _, _) => Some(&**base),
                _ => None,
            };
            let target = match dc {
                crate::infer::DotCall::Fn(v) => *v,
                crate::infer::DotCall::Method(tr, i) => ValueRef::Method(*tr, *i),
            };
            (Some(target), recv)
        }
        None => {
            let target = match c.resolved.res.get(&callee.id) {
                Some(Res::Value(v)) => Some(*v),
                _ => None,
            };
            (target, args.first().copied())
        }
    })
}

/// Whether `code` itself may trap (overflow aside). Callees whose trapping
/// decides it, beyond the call graph, go to `deps`: the impls behind `==`,
/// an interpolation or `show`, and functions named by a dot-call.
fn code_may_trap(c: &Checked, invariant_types: &HashSet<crate::resolve::TypeId>, code: &[Code], is_std_wrapper: bool, deps: &mut Vec<DefId>) -> bool {
    let r = &c.resolved;
    let ty_of = |e: &Expr| c.typed.expr_types.get(&e.id);
    let is_float = |e: &Expr| ty_of(e).is_some_and(|t| matches!(c.typed.subst.zonk(t), Ty::Con(TyCon::Float | TyCon::F32, _)));
    let has_invariant = |t: Option<&Ty>| t.is_some_and(|t| matches!(c.typed.subst.zonk(t), Ty::Con(TyCon::Adt(tid), _) if invariant_types.contains(&tid)));
    let mut traps = false;
    for_each_block(code, &mut |b| {
        traps |= b.stmts.iter().any(|s| {
            matches!(s, Stmt::Assign { target, op, .. } if op.is_some()
                || target.segs.iter().any(|seg| matches!(seg, PlaceSeg::Index(_)))
                || c.typed.rebuilt.get(&target.id).into_iter().flatten().any(|t| invariant_types.contains(t)))
        });
    });
    visit_code(code, &mut |e| match &e.kind {
        ExprKind::For { .. } | ExprKind::While { .. } => traps = true,
        ExprKind::Int(n) => traps |= ty_of(e).is_some_and(|ty| generic_lit_may_overflow(*n, &c.typed.subst.zonk(ty))),
        ExprKind::Index(..) | ExprKind::Assert(_) | ExprKind::Hole(_) | ExprKind::Handle(..) | ExprKind::Resume(_) | ExprKind::Try(_) => {
            traps = true;
        }
        ExprKind::Interp(parts) => {
            for part in parts {
                if let InterpPart::Expr { expr, spec } = part {
                    traps |= spec.as_ref().is_some_and(|s| !s.is_empty()) || core_trait_poly(c, &["Display", "Show"], ty_of(expr), deps);
                }
            }
        }
        ExprKind::Binary(BinOp::Mod, ..) => traps = true,
        ExprKind::Binary(BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::MatMul, ..) | ExprKind::Unary(UnOp::Neg, _) => {
            traps |= !is_float(e);
        }
        ExprKind::Binary(op @ (BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge), a, _) if !is_std_wrapper => {
            let trs: &[&str] = if matches!(op, BinOp::Eq | BinOp::Ne) { &["Eq"] } else { &["Ord"] };
            traps |= core_trait_poly(c, trs, ty_of(a), deps);
        }
        ExprKind::StructLit { .. } => traps |= has_invariant(ty_of(e)),
        ExprKind::Call(..) | ExprKind::Binary(BinOp::Pipe, ..) => {
            let Some((target, subject)) = call_target(c, e) else { return };
            let subject_ty = subject.and_then(ty_of);
            match target {
                Some(ValueRef::Builtin(b)) => {
                    let bi = &r.builtins[b.index()];
                    traps |= if !is_trap_free_builtin(bi.name, bi.module) {
                        true
                    } else if bi.module.is_none() && matches!(bi.name, "show" | "cmp") {
                        core_trait_poly(c, if bi.name == "show" { &["Show"] } else { &["Ord"] }, subject_ty, deps)
                    } else {
                        false
                    };
                }
                Some(ValueRef::Def(cd)) => {
                    let di = r.def(cd);
                    let trs: Option<&[&str]> = match di.name.as_str() {
                        "eq" if di.is_std => Some(&["Eq"]),
                        "cmp" | "lt" | "le" | "gt" | "ge" if di.is_std => Some(&["Ord"]),
                        "to_string" | "display" if di.is_std => Some(&["Display", "Show"]),
                        _ => None,
                    };
                    match trs {
                        Some(trs) => traps |= core_trait_poly(c, trs, subject_ty, deps),
                        None => deps.push(cd),
                    }
                }
                Some(ValueRef::Ctor(cid)) => traps |= invariant_types.contains(&r.ctor(cid).type_id),
                Some(ValueRef::Method(tr, _))
                    if crate::contracts::is_builtin_len_call(r, &c.typed, tr, subject)
                        || (r.trait_(tr).name == "Wrapping"
                            && r.modules[r.trait_(tr).module].is_std()
                            && subject_ty.is_some_and(|t| matches!(c.typed.subst.zonk(t), Ty::Con(con, _) if con.is_integer()))) => {}
                _ => {
                    let callee = e.call_parts().map(|(f, _)| f.id);
                    traps |= callee.is_none_or(|id| r.dispatch(id).is_none_or(|u| u.direct.is_none()));
                }
            }
        }
        _ => {}
    });
    traps
}

/// Whether `code` itself performs checked integer arithmetic that can
/// overflow (`+`, `-`, `*`, unary `-`, signed `/`, narrowing `from_int`,
/// out-of-range literals, integer tensor arithmetic). Functions named by a
/// dot-call go to `deps`.
fn code_may_overflow(c: &Checked, code: &[Code], deps: &mut Vec<DefId>) -> bool {
    let r = &c.resolved;
    let ty_of = |e: &Expr| c.typed.expr_types.get(&e.id);
    let elem_ty = |ty: &Ty| match c.typed.subst.zonk(ty) {
        Ty::Con(TyCon::Tensor, args) if !args.is_empty() => c.typed.subst.zonk(&args[0]),
        other => other,
    };
    let is_int_or_poly = |ty: &Ty| match elem_ty(ty) {
        Ty::Con(con, _) => con.is_integer(),
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) => true,
        _ => false,
    };
    let is_signed_int_or_poly = |ty: &Ty| match elem_ty(ty) {
        Ty::Con(con, _) => con.is_integer() && !con.is_unsigned(),
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) => true,
        _ => false,
    };
    let is_narrowing_int_or_poly = |ty: &Ty| match c.typed.subst.zonk(ty) {
        Ty::Con(con, _) => con.is_integer() && con != TyCon::Int,
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) => true,
        _ => false,
    };
    let mut ov = false;
    for_each_block(code, &mut |b| {
        for s in &b.stmts {
            if let Stmt::Assign { op: Some(aop), value, .. } = s {
                ov |= match aop {
                    AssignOp::Add | AssignOp::Sub | AssignOp::Mul => ty_of(value).is_some_and(is_int_or_poly),
                    AssignOp::Div => ty_of(value).is_some_and(is_signed_int_or_poly),
                };
            }
        }
    });
    visit_code(code, &mut |e| match &e.kind {
        ExprKind::Int(n) => ov |= ty_of(e).is_some_and(|ty| generic_lit_may_overflow(*n, &c.typed.subst.zonk(ty))),
        ExprKind::Binary(BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::MatMul, ..) => ov |= ty_of(e).is_some_and(is_int_or_poly),
        ExprKind::Binary(BinOp::Div, ..) | ExprKind::Unary(UnOp::Neg, _) => ov |= ty_of(e).is_some_and(is_signed_int_or_poly),
        ExprKind::Call(..) | ExprKind::Binary(BinOp::Pipe, ..) => {
            let res_ty = ty_of(e);
            match call_target(c, e) {
                Some((Some(ValueRef::Builtin(b)), _)) => {
                    let bi = &r.builtins[b.index()];
                    ov |= match (bi.module, bi.name) {
                        (Some("int"), "quot") | (None, "to_int" | "floor_div") | (Some("tensor"), "cast_i64") => true,
                        (
                            Some("tensor"),
                            "add" | "sub" | "mul" | "scale" | "matmul" | "bmm" | "dot" | "conv2d" | "scatter_add" | "sum_strict" | "reduce_sum"
                            | "__sum_for1" | "__sum_for2" | "__sum_for3" | "__reduce_sum_for1" | "__reduce_sum_for2" | "__reduce_sum_for3",
                        ) => res_ty.is_some_and(is_int_or_poly),
                        (Some("tensor"), "neg" | "abs" | "div") => res_ty.is_some_and(is_signed_int_or_poly),
                        _ => false,
                    };
                }
                Some((Some(ValueRef::Def(cd)), _)) => deps.push(cd),
                Some((Some(ValueRef::Method(tr, _)), _)) => {
                    ov |= match r.trait_(tr).name.as_str() {
                        "Add" | "Sub" | "Mul" => res_ty.is_some_and(is_int_or_poly),
                        "Neg" | "Div" => res_ty.is_some_and(is_signed_int_or_poly),
                        "FromInt" => res_ty.is_some_and(is_narrowing_int_or_poly),
                        _ => false,
                    };
                }
                _ => {}
            }
        }
        _ => {}
    });
    ov
}

/// Callables that directly or transitively may overflow. `std` code is
/// trusted except for the functions listed here.
fn compute_may_overflow(c: &Checked) -> HashSet<CallableId> {
    let r = &c.resolved;
    let mut seeds = HashSet::new();
    let mut extra: HashMap<CallableId, Vec<CallableId>> = HashMap::new();
    for &k in r.callables.callables() {
        if r.callable_is_std(k) {
            if matches!(k, CallableId::Def(d) if matches!(r.def(d).name.as_str(), "floor_div" | "abs" | "sum" | "range::len" | "range__len")) {
                seeds.insert(k);
            }
            continue;
        }
        let mut deps = Vec::new();
        if code_may_overflow(c, &r.callable_code(k), &mut deps) {
            seeds.insert(k);
        }
        extra.insert(k, deps.into_iter().map(CallableId::Def).collect());
    }
    r.callables.reaching(seeds, &extra, |k| r.callable_is_std(k))
}

fn is_std_compare_wrapper(r: &Resolved, d: DefId) -> bool {
    let di = r.def(d);
    di.is_std && matches!(di.name.as_str(), "eq" | "cmp" | "lt" | "le" | "gt" | "ge")
}

/// The proved and unproved domain obligations in callable `k`'s code.
fn obligation_counts(c: &Checked, k: CallableId) -> (usize, usize) {
    let count = |(p, n): (usize, usize), proved: bool| if proved { (p + 1, n) } else { (p, n + 1) };
    if let CallableId::Def(d) = k {
        return c.obligations.for_def(d).fold((0, 0), |acc, s| count(acc, s.proved));
    }
    let code = c.resolved.callable_code(k);
    let mut nodes: HashSet<NodeId> = HashSet::new();
    visit_code(&code, &mut |e| {
        nodes.insert(e.id);
    });
    for_each_block(&code, &mut |b| {
        nodes.extend(b.stmts.iter().filter_map(|s| match s {
            Stmt::Assign { target, .. } => Some(target.id),
            _ => None,
        }))
    });
    c.obligations.sites.iter().filter(|s| nodes.contains(&s.node)).fold((0, 0), |acc, s| count(acc, s.proved))
}

/// Callables that may trap at run time (conservatively `true` when
/// unknown): everything that may overflow, and anything with a contract, an
/// effect-polymorphic row, an unproved domain obligation, or code that may
/// trap, plus their callers.
fn compute_may_trap(c: &Checked, may_overflow: &HashSet<CallableId>, invariant_types: &HashSet<crate::resolve::TypeId>) -> HashSet<CallableId> {
    let r = &c.resolved;
    let wrapper = |k: CallableId| matches!(k, CallableId::Def(d) if is_std_compare_wrapper(r, d));
    let mut seeds = may_overflow.clone();
    let mut extra: HashMap<CallableId, Vec<CallableId>> = HashMap::new();
    for &k in r.callables.callables() {
        let code = r.callable_code(k);
        if code.is_empty() {
            continue;
        }
        let mut deps = Vec::new();
        let contracts = match k {
            CallableId::Def(d) => r.fn_decl(d),
            CallableId::Local(b) => r.local_fn(b),
            _ => None,
        };
        let direct = contracts.is_some_and(|f| !f.contracts.is_empty())
            || r.callable_row(&c.typed, k).is_some_and(|row| row_labels_and_poly(&c.typed.subst.zonk(&row)).1)
            || obligation_counts(c, k).1 > 0
            || code_may_trap(c, invariant_types, &code, wrapper(k), &mut deps);
        if direct {
            seeds.insert(k);
        }
        extra.insert(k, deps.into_iter().map(CallableId::Def).collect());
    }
    r.callables.reaching(seeds, &extra, wrapper)
}

/// One audit row: a function, a top-level `let`, or a trait method's
/// default body (with its parameter defaults).
struct Unit<'a> {
    name: String,
    /// The callable the row is for: its flags are that callable's.
    callable: CallableId,
    /// The definition the row is for (a trait default has none of its own).
    def: Option<DefId>,
    /// The definition whose digests the row carries.
    digest_def: Option<DefId>,
    signature: String,
    /// The callable's type, for a function or method.
    fn_ty: Option<Ty>,
    declared_row: bool,
    effects: (Vec<String>, bool),
    latent: (Vec<String>, bool),
    may_div: bool,
    code: Vec<Code<'a>>,
}

/// Facts computed once per program that every row reads.
struct RowFacts<'a> {
    c: &'a Checked,
    digests: Digests,
    used_params: Vec<Vec<AdtParamUse>>,
    guarded: HashSet<CallableId>,
    debug_trace: HashSet<CallableId>,
    may_overflow: HashSet<CallableId>,
    may_trap: HashSet<CallableId>,
    foreign: HashSet<CallableId>,
}

impl RowFacts<'_> {
    /// The labels callable `k` performs or returns closures performing:
    /// its row's and its latent effects.
    fn callable_labels(&self, k: CallableId) -> Vec<String> {
        let (c, r) = (self.c, &self.c.resolved);
        let ty = match k {
            CallableId::Def(d) => return row_of(c, d).map(|(ls, _)| ls).unwrap_or_default().into_iter().chain(latent_effects(c, d, &self.used_params).0).collect(),
            CallableId::Default(..) | CallableId::Inherited(..) => r.callable_trait_method(k).and_then(|m| c.typed.method_schemes.get(&m)).map(|sc| sc.ty.clone()),
            CallableId::Local(b) => c.typed.binder_types.get(&b).cloned(),
        };
        match ty.map(|t| c.typed.subst.zonk(&t)) {
            Some(t @ Ty::Fn(_, _, _)) => {
                let Ty::Fn(_, _, row) = &t else { unreachable!() };
                let mut ls = row_labels_and_poly(row).0;
                ls.extend(latent_effects_of_ty(c, t.clone(), true, &self.used_params).0);
                ls
            }
            _ => Vec::new(),
        }
    }

    /// Breadth-first over the callables `u` reaches through callees whose
    /// own row or returned closures carry a label `want` accepts, until
    /// `stop` accepts one. Returns the path from `u` to that callable.
    fn search_callees(&self, u: &Unit, want: &dyn Fn(&str) -> bool, stop: &mut dyn FnMut(CallableId) -> bool) -> Option<Vec<CallableId>> {
        let r = &self.c.resolved;
        let mut prev: HashMap<CallableId, CallableId> = HashMap::new();
        let mut seen: HashSet<CallableId> = HashSet::from([u.callable]);
        let mut q: VecDeque<CallableId> = VecDeque::new();
        let mut enqueue = |from: CallableId, q: &mut VecDeque<CallableId>, prev: &mut HashMap<CallableId, CallableId>| {
            for (dep, _) in r.callables.callees(from) {
                let code_def = |d: DefId| is_fn(r, d) || r.def(d).kind == DefKind::Let;
                if matches!(dep, CallableId::Def(d) if !code_def(d)) || seen.contains(&dep) {
                    continue;
                }
                if self.callable_labels(dep).iter().any(|l| want(l)) {
                    seen.insert(dep);
                    if from != u.callable {
                        prev.insert(dep, from);
                    }
                    q.push_back(dep);
                }
            }
        };
        enqueue(u.callable, &mut q, &mut prev);
        while let Some(k) = q.pop_front() {
            if stop(k) {
                let mut path = vec![k];
                while let Some(p) = prev.get(path.last().unwrap()) {
                    path.push(*p);
                }
                path.reverse();
                return Some(path);
            }
            enqueue(k, &mut q, &mut prev);
        }
        None
    }

    /// A call chain from `u` to the operation (or reason) that introduces `label`.
    fn provenance(&self, u: &Unit, label: &str) -> Vec<String> {
        let (c, r) = (self.c, &self.c.resolved);
        let leaf = |k: CallableId, code: &[Code]| {
            if label == crate::types::DIVERGE {
                matches!(k, CallableId::Def(d) if c.typed.div_reasons.contains_key(&d)).then(|| "possible non-termination".to_string())
            } else {
                direct_ops(c, code).into_iter().find(|(l, _)| label_matches(l, label)).map(|(_, op)| op)
            }
        };
        if let Some(op) = leaf(u.callable, &u.code) {
            return vec![u.name.clone(), op];
        }
        let mut found = None;
        let path = self.search_callees(u, &|l| l == label, &mut |k| {
            found = leaf(k, &r.callable_code(k));
            found.is_some()
        });
        if let (Some(path), Some(op)) = (path, found) {
            let mut chain = vec![u.name.clone()];
            chain.extend(path.iter().map(|k| r.callable_qualified_name(*k)));
            chain.push(op);
            return chain;
        }
        // A label the signature grants (`! {Console}` grants `Stdout`,
        // `Stderr` and `Stdin`; so does a returned `() -> String ! {FS}` for
        // its closure) that no callee and no function argument performs.
        let mentions = |t: &Ty| {
            let mut hit = false;
            t.walk(&mut |t| hit |= matches!(t, Ty::RowExt(l, _, _) if l == label));
            hit
        };
        let (from_args, in_result) = match &u.fn_ty {
            Some(Ty::Fn(params, ret, _)) => (params.iter().any(|p| mentions(p)), mentions(ret)),
            _ => (false, false),
        };
        if !from_args && (in_result || u.declared_row) {
            return vec![u.name.clone(), "(declared in the signature)".to_string()];
        }
        vec![u.name.clone(), "(effect from a function argument or handler)".to_string()]
    }

    /// Every leaf operation `u` reaches whose label escapes in its effects
    /// or latent effects, sorted and deduplicated.
    fn leaf_sinks(&self, u: &Unit) -> Vec<String> {
        let (c, r) = (self.c, &self.c.resolved);
        let want: Vec<&str> = u.effects.0.iter().chain(&u.latent.0).map(String::as_str).collect();
        if want.is_empty() {
            return Vec::new();
        }
        let wants = |l: &str| want.iter().any(|w| label_matches(l, w));
        let mut sinks: BTreeSet<String> = BTreeSet::new();
        let mut collect = |code: &[Code]| sinks.extend(direct_ops(c, code).into_iter().filter(|(l, _)| wants(l)).map(|(_, op)| op));
        collect(&u.code);
        self.search_callees(u, &wants, &mut |k| {
            collect(&r.callable_code(k));
            false
        });
        sinks.into_iter().collect()
    }

    /// The row for `u`, and whether it uses `Foreign` code.
    fn entry(&self, u: Unit) -> (AuditEntry, bool) {
        let c = self.c;
        let ((effects, polymorphic), (latent, latent_polymorphic)) = (u.effects.clone(), u.latent.clone());
        let (proved_obligations, unproved_domain_obligations) = obligation_counts(c, u.callable);
        let has = |set: &HashSet<CallableId>| set.contains(&u.callable);
        let (may_trap, may_overflow, debug_trace, guarded) = (has(&self.may_trap), has(&self.may_overflow), has(&self.debug_trace), has(&self.guarded));
        let (proved_ensures, total_ensures) = c
            .contracts
            .iter()
            .filter(|x| Some(x.def) == u.def && x.kind.is_ensures())
            .fold((0, 0), |(p, t), x| (p + usize::from(x.status == ContractStatus::Proved), t + 1));
        let foreign = effects.iter().chain(&latent).any(|l| l == "Foreign") || has(&self.foreign);
        let chains = |ls: &[String]| ls.iter().map(|l| (l.clone(), self.provenance(&u, l))).collect();
        let entry = AuditEntry {
            name: u.name.clone(),
            signature: u.signature.clone(),
            pure_total: effects.is_empty() && !polymorphic && latent.is_empty() && !latent_polymorphic,
            provenance: chains(&effects),
            latent_provenance: chains(&latent),
            termination: if u.may_div {
                "may-diverge"
            } else if guarded {
                "guarded"
            } else {
                "proved"
            }
            .to_string(),
            may_trap,
            may_overflow,
            proved_obligations,
            unproved_domain_obligations,
            proved_ensures,
            total_ensures,
            debug_trace,
            leaf_sinks: self.leaf_sinks(&u),
            intercepts_host: intercepts_host(c, &u.code),
            digest: u.digest_def.map(|d| self.digests.def_digest(d).to_string()).unwrap_or_default(),
            dep_digest: u.digest_def.map(|d| self.digests.dep_digest(d).to_string()).unwrap_or_default(),
            effects,
            polymorphic,
            latent_effects: latent,
            latent_polymorphic,
        };
        (entry, foreign)
    }
}

pub fn audit(c: &Checked) -> Audit {
    let r = &c.resolved;
    let may_overflow = compute_may_overflow(c);
    let invariant_types: HashSet<crate::resolve::TypeId> = c.typed.invariants.iter().map(|i| i.type_id).collect();
    let facts = RowFacts {
        c,
        digests: hash::digest_program(r),
        used_params: adt_used_params(c),
        guarded: compute_guarded(r),
        debug_trace: compute_debug_trace(r),
        may_trap: compute_may_trap(c, &may_overflow, &invariant_types),
        may_overflow,
        foreign: compute_foreign(r),
    };
    let mut units: Vec<Unit> = Vec::new();
    for d in user_defs(c) {
        let is_let = r.def(d).kind == DefKind::Let;
        if !is_let && r.fn_decl(d).is_none() {
            continue;
        }
        let effects = match row_of(c, d) {
            Some(row) => row,
            None if is_let => (Vec::new(), false),
            None => continue,
        };
        let may_div = effects.0.iter().any(|l| l == crate::types::DIVERGE)
            || c.typed.div_reasons.contains_key(&d)
            || c.div.contains_key(&crate::totality::DivKey::Def(d));
        units.push(Unit {
            name: r.def(d).name.clone(),
            callable: CallableId::Def(d),
            def: Some(d),
            digest_def: Some(d),
            signature: signature(c, d),
            fn_ty: c.typed.schemes.get(&d).map(|sc| sc.ty.clone()),
            declared_row: r.fn_decl(d).is_some_and(|f| f.row.is_some()),
            latent: latent_effects(c, d, &facts.used_params),
            effects,
            may_div,
            code: def_code(r, d),
        });
    }
    for &m in r.callables.callables() {
        let CallableId::Default(tid, mi) = m else { continue };
        let (tr, op) = (r.trait_(tid), &r.trait_(tid).methods[mi as usize]);
        let helpers = r.owned_defaults(m);
        if r.callable_is_std(m) || op.default_body.is_none() && helpers.is_empty() {
            continue;
        }
        let Some(sc) = c.typed.method_schemes.get(&(tid, mi)) else { continue };
        let ty = c.typed.subst.zonk(&sc.ty);
        let effects = match &ty {
            Ty::Fn(_, _, row) => row_labels_and_poly(row),
            _ => continue,
        };
        let name = r.callable_name(m);
        units.push(Unit {
            signature: format!("fn {}: {}", name, TyPrinter::new(r, &c.typed.subst).ty(&ty)),
            name,
            callable: m,
            def: None,
            digest_def: tr.def,
            declared_row: op.row.is_some(),
            latent: latent_effects_of_ty(c, ty.clone(), true, &facts.used_params),
            may_div: effects.0.iter().any(|l| l == crate::types::DIVERGE) || !op.is_total,
            effects,
            fn_ty: Some(ty),
            code: r.callable_code(m).into_iter().chain(helpers.iter().filter_map(|h| r.fn_decl(*h)).map(|f| Code::Block(&f.body))).collect(),
        });
    }
    let mut entries = Vec::new();
    let mut foreign: Vec<String> = Vec::new();
    for u in units {
        let (entry, uses_foreign) = facts.entry(u);
        if uses_foreign {
            foreign.push(entry.name.clone());
        }
        entries.push(entry);
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    // `Foreign` stays in the audit even where a `trusted pure` certificate
    // erased it from a wrapper's row.
    foreign.sort();
    foreign.dedup();
    let entry_mod = r.entry_module();
    let program = match r.scopes[entry_mod].values.get("main") {
        Some(ValueRef::Def(m)) => row_of(c, *m).map(|(l, _)| l).unwrap_or_default(),
        _ => vec![],
    };
    let entry_file = c.sources.get(c.entry);
    let effects_use_device = entries.iter().any(|e| e.effects.iter().chain(&e.latent_effects).any(|l| l == "DeviceOpen" || l.starts_with("Device")));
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
        externs: ExternAudit::of(c),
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
    Includes(Vec<Vec<EffectId>>),
    /// Performs exactly these effects (and nothing polymorphic).
    Exact(Vec<Vec<EffectId>>),
    /// Performs only effects from this set.
    Subset(Vec<Vec<EffectId>>),
}

/// Each query label as the set of effects it stands for: an effect is
/// itself, a row alias (`Console`, `FS`) its expansion, each leaf read in
/// the module that declares the alias. A function "includes" an alias when
/// it performs any effect of it. A name that is neither in scope is an
/// error.
fn expand_query_labels(r: &Resolved, scope: &QueryScope, names: Vec<String>) -> Result<Vec<Vec<EffectId>>, String> {
    let m = scope.module;
    names
        .into_iter()
        .map(|n| {
            let mut segs: Vec<String> = n.split("::").map(|s| s.trim().to_string()).collect();
            let mut path = Path::simple(segs.pop().unwrap_or_default(), crate::span::Span::new(0, 0));
            path.qual = segs;
            scope.read(r, &mut path, |p| r.lookup_effect(m, p).is_some() || r.lookup_row_alias(m, p).is_some());
            let Some(a) = r.lookup_row_alias(m, &path) else {
                return r.lookup_effect(m, &path).map(|e| vec![e]).ok_or_else(|| format!("I can't find an effect named `{n}`."));
            };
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
                        None => out.extend(r.lookup_effect(info.module, &l.name)),
                    }
                }
            }
            out.sort();
            out.dedup();
            Ok(out)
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

/// Where a query reads names: the module, and in a package the package's
/// name, which names the package's modules by their paths.
struct QueryScope<'a> {
    module: usize,
    package: Option<&'a str>,
}

impl QueryScope<'_> {
    /// `path` as the query reads it: a path through the package's name
    /// (`units_core::Qty`, `units_core::dim::Meter`) names that module's
    /// view, as a client's `use` line does, when the module does not bind
    /// the name itself and `found` accepts the result.
    fn read(&self, r: &Resolved, path: &mut Path, found: impl Fn(&Path) -> bool) {
        let module_binds = |n: &str| r.scopes[self.module].modules.contains_key(n) || r.scopes[self.module].effects.contains_key(n);
        if path.qual.first().is_some_and(|q| Some(q.as_str()) == self.package && !module_binds(q)) {
            if let Some(p) = r.in_module_named(path).filter(|p| found(p)) {
                *path = p;
            }
        }
    }
}

/// Run a query: a type pattern (`(Int) -> Int`, `(List[a]) -> List[a]`),
/// an effect query (`! {Console}`), `exact ! {}` or `subset ! {Console, Rand}`.
/// Names are read in a single file's entry module, or in a package's root
/// module (`main.ker`, or `lib.ker` of a library) where the package's name
/// also names its modules.
pub fn query(c: &Checked, q: &str, package: Option<&str>) -> Result<QueryResult, String> {
    let r = &c.resolved;
    let entry = r.entry_module();
    // A library's entry is the empty module that loads its sources.
    let lib_root = || r.modules.iter().position(|m| package.is_some_and(|p| m.path == [p]));
    let module = if r.modules[entry].ast.items.is_empty() { lib_root().unwrap_or(entry) } else { entry };
    let scope = QueryScope { module, package };
    let digests = hash::digest_program(r);
    let trimmed = q.trim();
    let labels = |text: &str| expand_query_labels(r, &scope, parse_row_labels(text)?);
    let row_q = if let Some(rest) = trimmed.strip_prefix("exact") {
        Some(RowQuery::Exact(labels(rest)?))
    } else if let Some(rest) = trimmed.strip_prefix("subset") {
        Some(RowQuery::Subset(labels(rest)?))
    } else if trimmed.starts_with('!') {
        Some(RowQuery::Includes(labels(trimmed)?))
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
                // Match by effect: a label that names none (a hidden one)
                // is within no query's set.
                let effects: Vec<Option<EffectId>> = labels.iter().map(|l| r.effect_of_label(l)).collect();
                let hits_all = |groups: &[Vec<EffectId>]| groups.iter().all(|g| g.iter().any(|w| effects.contains(&Some(*w))));
                let within = |groups: &[Vec<EffectId>]| effects.iter().all(|e| e.is_some_and(|e| groups.iter().any(|g| g.contains(&e))));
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
            let (pat, s) = lower_pattern(c, &scope, trimmed)?;
            for d in user_defs(c) {
                if !is_fn(r, d) {
                    continue;
                }
                let Some(sc) = c.typed.schemes.get(&d) else { continue };
                if matches_pattern(&pat, s.clone(), sc) {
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

/// A type pattern read in the query's scope, lowered by the checker: a
/// lowercase name it does not know is a flexible variable, and a function
/// arrow written without `!` matches any effects. Returns the pattern and
/// the substitution its variables live in.
fn lower_pattern(c: &Checked, scope: &QueryScope, text: &str) -> Result<(Ty, Subst), String> {
    let r = &c.resolved;
    let mut next = 0u32;
    let mut te = crate::parser::parse_type_str(text, &mut next).map_err(|d| format!("cannot parse the type pattern: {}", d.message))?;
    open_unwritten_rows(&mut te, &mut 0);
    let module = scope.module;
    for_each_path(&mut te, &mut |path, is_type| {
        scope.read(r, path, |p| if is_type { r.lookup_type(module, p).is_some() } else { r.lookup_effect(module, p).is_some() || r.lookup_row_alias(module, p).is_some() })
    });
    let mut diags = crate::resolve::check_type_names(r, module, r.modules[module].source, &te);
    let (pat, s, more) = crate::infer::lower_pattern(r, &c.div, c.typed.subst.clone(), module, &te);
    diags.extend(more);
    if let Some(d) = diags.iter().find(|d| d.is_error()) {
        return Err(match &d.hint {
            Some(h) => format!("{} {}", d.message, h),
            None => d.message.clone(),
        });
    }
    Ok((pat, s))
}

/// Give every function arrow written without `!` (and not `total`) a row
/// variable of its own, which no pattern can name.
fn open_unwritten_rows(te: &mut TypeExpr, n: &mut usize) {
    match te {
        TypeExpr::Fn { params, ret, row, is_total, span } => {
            params.iter_mut().for_each(|p| open_unwritten_rows(p, n));
            open_unwritten_rows(ret, n);
            match row {
                Some(rw) => rw.labels.iter_mut().flat_map(|l| l.args.iter_mut().chain(l.instance.as_mut())).for_each(|a| open_unwritten_rows(a, n)),
                None if !*is_total => {
                    *n += 1;
                    *row = Some(RowExpr { labels: Vec::new(), rest: Some(format!("${n}")), span: *span });
                }
                None => {}
            }
        }
        TypeExpr::Named { args: items, .. } | TypeExpr::Tuple(items, _) => items.iter_mut().for_each(|a| open_unwritten_rows(a, n)),
        TypeExpr::Record { fields, .. } => fields.iter_mut().for_each(|(_, t)| open_unwritten_rows(t, n)),
        TypeExpr::Var(..) | TypeExpr::Infer(_) | TypeExpr::Nat(..) => {}
    }
}

/// Every name a type expression writes, with whether it names a type (or
/// else an effect label of a row).
fn for_each_path(te: &mut TypeExpr, f: &mut dyn FnMut(&mut Path, bool)) {
    match te {
        TypeExpr::Named { path, args, .. } => {
            f(path, true);
            args.iter_mut().for_each(|a| for_each_path(a, f));
        }
        TypeExpr::Fn { params, ret, row, .. } => {
            params.iter_mut().for_each(|p| for_each_path(p, f));
            for_each_path(ret, f);
            for l in row.iter_mut().flat_map(|rw| rw.labels.iter_mut()) {
                f(&mut l.name, false);
                l.args.iter_mut().chain(l.instance.as_mut()).for_each(|a| for_each_path(a, f));
            }
        }
        TypeExpr::Tuple(items, _) => items.iter_mut().for_each(|a| for_each_path(a, f)),
        TypeExpr::Record { fields, .. } => fields.iter_mut().for_each(|(_, t)| for_each_path(t, f)),
        TypeExpr::Var(..) | TypeExpr::Infer(_) | TypeExpr::Nat(..) => {}
    }
}

/// Does the scheme unify with the pattern? A pattern whose outermost row
/// is closed once lowered (`! {}`, `! {Console}`, or an alias of such a
/// type) does not match an open (effect-polymorphic) function row.
fn matches_pattern(pat: &Ty, mut s: Subst, sc: &Scheme) -> bool {
    let args: Vec<Ty> = sc.kinds.iter().map(|k| s.fresh(*k)).collect();
    let ty = sc.ty.instantiate(&args);
    if let (Ty::Fn(_, _, prow), Ty::Fn(_, _, trow)) = (pat, &ty) {
        let (_, ptail) = s.zonk(prow).row_parts();
        let (_, ttail) = s.zonk(trow).row_parts();
        if matches!(ptail, Ty::RowEmpty) && !matches!(ttail, Ty::RowEmpty) {
            return false;
        }
    }
    s.unify(pat, &ty).is_ok()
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
                (ItemKind::Type(_) | ItemKind::Struct(_) | ItemKind::Alias(_) | ItemKind::Row(_) | ItemKind::Effect(_) | ItemKind::Trait(_), _) => {
                    let text = c.sources.get(m.source).slice(item.span).to_string();
                    out.push('\n');
                    out.push_str(&strip_bodies_decl(&text));
                    out.push('\n');
                }
                (ItemKind::Fn(f), DefKind::Fn) => {
                    out.push('\n');
                    let vis = f.vis.prefix();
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
                    let carried = carried_divergence(c, d.id);
                    if !carried.is_empty() {
                        out.push_str(&format!("  // may diverge if the function given as {} may\n", carried.join(" or ")));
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
