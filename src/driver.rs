//! Ties the front-end stages together: loading (with multi-file `use`),
//! parsing, resolution, totality, type/effect checking and contracts.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

use crate::ast::{ItemKind, NodeId};
use crate::contracts::{self, ContractReport, ContractStatus, ObligationReport};
use crate::diag::{self, Diagnostic, HoleGoal};
use crate::infer::{self, Typed};
use crate::json::Json;
use crate::parser;
use crate::resolve::{self, LoadedModule, Resolved, STD_MODULE};
pub use crate::resolve::Origin;
use crate::span::{SourceId, SourceMap, Span};
use crate::termination;
use crate::totality::{self, DivKey, DivReason};

/// The standard prelude, written in Ker.
pub const PRELUDE_SRC: &str = include_str!("prelude.ker");
pub const PRELUDE_NAME: &str = "<std>/prelude.ker";

/// Maximum UTF-8 byte length of a module's path (`a::b::c` is 7 bytes).
pub const MAX_MODULE_PATH_BYTES: usize = 255;

/// UTF-8 byte length of a module path as written with `::` separators.
pub fn module_path_bytes(path: &[String]) -> usize {
    if path.is_empty() {
        return 0;
    }
    let parts = path.iter().fold(0usize, |acc, s| acc.saturating_add(s.len()));
    parts.saturating_add(path.len().saturating_sub(1).saturating_mul(2))
}

/// Whether `path` is within [`MAX_MODULE_PATH_BYTES`] when written with `::`.
pub fn module_path_within_limit(path: &[String]) -> bool {
    module_path_bytes(path) <= MAX_MODULE_PATH_BYTES
}

/// A module's text as a loader finds it, and where it comes from.
#[derive(Clone, Debug, Default)]
pub struct ModuleSource {
    /// The name diagnostics show: a file path, a URI or a `kiface:` name.
    pub name: String,
    pub text: String,
    pub origin: Origin,
    /// Modules loaded with this one although no `use` names them, such as a
    /// dependency's modules holding impls its users may need. Loading a
    /// module adds no name to any scope.
    pub companions: Vec<Vec<String>>,
}

impl ModuleSource {
    /// A file outside any package.
    pub fn file(name: impl Into<String>, text: impl Into<String>) -> ModuleSource {
        ModuleSource { name: name.into(), text: text.into(), ..Default::default() }
    }
}

/// Finds a non-std module by path (`use a::b` → `a/b.ker`).
pub type ModuleLoader<'a> = dyn Fn(&[String]) -> Option<ModuleSource> + 'a;

/// Loaded and parsed sources, before semantic analysis.
pub struct Frontend {
    pub sources: SourceMap,
    pub modules: Vec<LoadedModule>,
    pub diagnostics: Vec<Diagnostic>,
    pub entry: SourceId,
}

/// Load a file outside any package plus every module it (transitively) `use`s.
pub fn load(name: &str, text: &str, loader: &ModuleLoader) -> Frontend {
    load_entry(ModuleSource::file(name, text), loader)
}

/// Load the entry plus every module it (transitively) `use`s, every
/// companion of a loaded module, and every submodule a qualified path names
/// (`std::json::parse`, or `dep::inner::f` after `use dep`).
pub fn load_entry(mut entry: ModuleSource, loader: &ModuleLoader) -> Frontend {
    let mut l = Loading { loader, sources: SourceMap::new(), modules: Vec::new(), qualified: Vec::new(), diagnostics: Vec::new(), next_id: 0, queue: VecDeque::new(), pending: VecDeque::new(), tried: HashSet::new() };
    l.add(vec![STD_MODULE.to_string()], ModuleSource { name: PRELUDE_NAME.into(), text: PRELUDE_SRC.into(), origin: std_origin(), companions: vec![] });
    l.pending = std::mem::take(&mut entry.companions).into();
    let entry = l.add(vec![], entry);
    loop {
        while let Some(mi) = l.queue.pop_front() {
            let uses: Vec<(Vec<String>, bool)> = l.modules[mi].ast.items.iter().filter_map(|it| if let ItemKind::Use(u) = &it.kind { Some((u.path.clone(), u.items.is_empty())) } else { None }).collect();
            // `use a::b::c` may name module `a::b::c`, item `c` of `a::b`, or a
            // re-exported module or item through an ancestor module such as `a`.
            for (path, _) in &uses {
                l.load_longest(mi, &[], path);
            }
            // A qualified path may name a submodule of a module in scope:
            // `std`, or one a `use` binds (`dep::inner::f` after `use dep`).
            for qual in std::mem::take(&mut l.qualified[mi]) {
                let root = if qual[0] == STD_MODULE { Some(vec![STD_MODULE.to_string()]) } else { uses.iter().find(|(u, binds)| *binds && u.last() == Some(&qual[0])).map(|(u, _)| u.clone()) };
                if let Some(root) = root {
                    l.load_longest(mi, &root, &qual[1..]);
                }
            }
        }
        let Some(path) = l.pending.pop_front() else { break };
        l.load(&path);
    }
    let entry = l.modules[entry].source;
    Frontend { sources: l.sources, modules: l.modules, diagnostics: l.diagnostics, entry }
}

fn std_origin() -> Origin {
    Origin { package: Some(STD_MODULE.to_string()), is_dep: false }
}

/// The state of [`load_entry`].
struct Loading<'l, 'a> {
    loader: &'l ModuleLoader<'a>,
    sources: SourceMap,
    modules: Vec<LoadedModule>,
    /// The qualifiers each module's paths spell, until they are loaded.
    qualified: Vec<Vec<Vec<String>>>,
    diagnostics: Vec<Diagnostic>,
    next_id: u32,
    /// Modules whose `use`s and qualified paths are still to load.
    queue: VecDeque<usize>,
    /// Companions still to load, in the order they were listed.
    pending: VecDeque<Vec<String>>,
    /// Paths the loader was asked for.
    tried: HashSet<Vec<String>>,
}

impl Loading<'_, '_> {
    fn add(&mut self, path: Vec<String>, src: ModuleSource) -> usize {
        let id = self.sources.add(&src.name, path.clone(), &src.text);
        let mut parsed = parser::parse_module(&src.text, id, &mut self.next_id);
        self.diagnostics.extend(parsed.diagnostics);
        if src.origin.is_dep {
            // A dependency's own tests, properties and `itest`s run only under
            // its own `ker test` (keep `test laws` bindings for `ker audit`).
            parsed.module.items.retain(|it| !matches!(&it.kind, ItemKind::Test(t) if t.laws.is_none()) && !matches!(&it.kind, ItemKind::Prop(_)));
        }
        self.pending.extend(src.companions);
        self.modules.push(LoadedModule { path, origin: src.origin, source: id, ast: parsed.module, comments: parsed.comments, named: HashSet::new() });
        self.qualified.push(parsed.qualified);
        self.queue.push_back(self.modules.len() - 1);
        self.modules.len() - 1
    }

    /// The module at exactly `path`, loaded once.
    fn load(&mut self, path: &[String]) -> Option<usize> {
        if !module_path_within_limit(path) {
            return None;
        }
        if let Some(i) = self.modules.iter().position(|m| m.path == path) {
            return Some(i);
        }
        if !self.tried.insert(path.to_vec()) {
            return None;
        }
        // `std::json` is embedded; every other `std::` path names the prelude.
        let src = if path.first().map(String::as_str) == Some(STD_MODULE) {
            let m = stdlib_module_of(path).filter(|_| path.len() == 2)?;
            ModuleSource { name: stdlib_source_name(m), text: m.source.into(), origin: std_origin(), companions: vec![] }
        } else {
            (self.loader)(path)?
        };
        Some(self.add(path.to_vec(), src))
    }

    /// Load the longest module path `root ++ segs[..n]` (`n ≥ 1`) that exists
    /// other than module `mi` itself, as a module `mi` names.
    fn load_longest(&mut self, mi: usize, root: &[String], segs: &[String]) {
        for n in (1..=segs.len()).rev() {
            let path: Vec<String> = root.iter().chain(&segs[..n]).cloned().collect();
            if let Some(t) = self.load(&path).filter(|t| *t != mi) {
                self.modules[mi].named.insert(t);
                return;
            }
        }
    }
}

/// The embedded standard-library module a `use std::...` path names:
/// `std::json`, or an item of it (`std::json::parse`). `None` for the
/// prelude's own sub-modules and items (`std::dict`, `std::show`).
pub fn stdlib_module_of(path: &[String]) -> Option<&'static crate::stdlib::StdModule> {
    if path.len() < 2 || path[0] != STD_MODULE {
        return None;
    }
    crate::stdlib::MODULES.iter().find(|m| m.path.strip_prefix("std::") == Some(path[1].as_str()))
}

/// The source name diagnostics show for an embedded module
/// (`<std>/json.ker`).
pub fn stdlib_source_name(m: &crate::stdlib::StdModule) -> String {
    format!("<std>/{}", m.file.strip_prefix("std/").unwrap_or(m.file))
}

/// Loader resolving module paths relative to a directory.
pub fn dir_loader(base: PathBuf) -> impl Fn(&[String]) -> Option<ModuleSource> {
    move |path: &[String]| {
        let mut p = base.clone();
        for (i, seg) in path.iter().enumerate() {
            if i + 1 == path.len() {
                p.push(format!("{}.ker", seg));
            } else {
                p.push(seg);
            }
        }
        let text = std::fs::read_to_string(&p).ok()?;
        Some(ModuleSource::file(p.display().to_string(), text))
    }
}

/// Loader over an in-memory set of files (`"a/b.ker"` → text).
pub fn memory_loader(files: Vec<(String, String)>) -> impl Fn(&[String]) -> Option<ModuleSource> {
    move |path: &[String]| {
        let want = format!("{}.ker", path.join("/"));
        files.iter().find(|(n, _)| *n == want || n.ends_with(&format!("/{}", want))).map(|(n, t)| ModuleSource::file(n, t))
    }
}

pub fn no_loader(_: &[String]) -> Option<ModuleSource> {
    None
}

/// Load a file from disk, resolving `use` relative to its directory.
pub fn load_path(path: &Path) -> Result<Frontend, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {}", path.display(), e))?;
    let base = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    let loader = dir_loader(base);
    Ok(load(&path.display().to_string(), &text, &loader))
}

/// A fully analysed program.
pub struct Checked {
    pub sources: SourceMap,
    pub entry: SourceId,
    pub resolved: Resolved,
    pub div: HashMap<DivKey, DivReason>,
    pub typed: Typed,
    pub contracts: Vec<ContractReport>,
    /// The status of each type's `invariant` clauses, by the clause's
    /// expression.
    pub invariants: HashMap<NodeId, ContractStatus>,
    /// Domain obligation sites (indices, keys, divisors, ...) and whether
    /// the prover discharged each one.
    pub obligations: ObligationReport,
    /// Build/check options used for this check.
    pub opts: CheckOptions,
    /// All diagnostics, stamped with source digests and sorted.
    pub diagnostics: Vec<Diagnostic>,
    /// The device names the program opens (`device::open("...")`), sorted.
    pub device_names: Vec<String>,
    /// The verified `ker.caps` pins of its non-reference devices.
    pub device_pins: Vec<crate::device::DevicePin>,
    /// Verdict of the termination pass on this program. `None` when the pass
    /// was not run because an error was reported before it (parsing,
    /// resolution, foreign policy, inference, `E_DIVERGENCE` from an unsettled
    /// totality cycle, or cyclic constants). No command reads this field.
    pub termination: Option<termination::CheckResult>,
}

impl Checked {
    pub fn ok(&self) -> bool {
        !self.diagnostics.iter().any(|d| d.is_error())
    }

    pub fn errors(&self) -> impl Iterator<Item = &Diagnostic> {
        self.diagnostics.iter().filter(|d| d.is_error())
    }

    pub fn holes(&self) -> &[HoleGoal] {
        &self.typed.holes
    }

    /// Diagnostics in the entry file and its non-std modules.
    pub fn user_diagnostics(&self) -> impl Iterator<Item = &Diagnostic> {
        // The prelude and the embedded `std::*` modules are library code.
        self.diagnostics.iter().filter(move |d| self.sources.get(d.source).module.first().map(String::as_str) != Some(STD_MODULE))
    }

    pub fn report_json(&self) -> Json {
        diag::report_json(&self.sources, self.entry, &self.diagnostics, &self.typed.holes)
    }

    pub fn render(&self) -> String {
        let mut out = String::new();
        for d in &self.diagnostics {
            out.push_str(&d.render(&self.sources));
            out.push('\n');
        }
        out
    }
}

/// Build profile options for checking.
#[derive(Clone, Copy, Debug, Default)]
pub struct CheckOptions {
    /// A `--release` build: `debug_trace` is a compile error.
    pub release: bool,
    /// `--strict`: any user `?hole` is a compile error (`E_HOLE_IN_STRICT`).
    pub strict: bool,
    /// `--contracts=verify-proved`: retain statically proved checks at runtime.
    pub contracts_verify_proved: bool,
    /// `ker build --shared`: lowering also roots every non-generic
    /// function of the entry module (`Program::exports`).
    pub shared_exports: bool,
}

/// Run every analysis.
pub fn check(front: Frontend) -> Checked {
    check_with(front, CheckOptions::default())
}

/// Run every analysis for a build profile.
pub fn check_with(front: Frontend, opts: CheckOptions) -> Checked {
    check_with_foreign(front, opts, &crate::ffi::ForeignPolicy::default())
}

/// What the recursion check reads of an inference pass: the part reads,
/// the function each dot-call calls (and whether in order), and the default
/// helpers each dot-call that omits arguments runs.
#[allow(clippy::type_complexity)]
fn pass_tables(typed: &infer::Typed) -> (Option<HashSet<crate::ast::NodeId>>, HashMap<crate::ast::NodeId, Option<(resolve::DefId, bool)>>, HashMap<crate::ast::NodeId, Vec<resolve::DefId>>) {
    let calls = typed
        .dot_calls
        .iter()
        .map(|(id, dc)| {
            let f = match dc {
                infer::DotCall::Fn(resolve::ValueRef::Def(d)) => Some((*d, !typed.dot_args.contains_key(id))),
                _ => None,
            };
            (*id, f)
        })
        .collect();
    let defaults = typed.dot_args.keys().map(|id| (*id, typed.defaults_of(*id).map(|d| d.helper).collect())).collect();
    (Some(typed.part_reads.clone()), calls, defaults)
}

/// [`check_with`] under a v1.2 `extern "C"` policy: which packages may
/// declare externs (those with a `[native]` table), their native digests,
/// and the `trust.ker` records to bind. With the default policy (a single
/// file, or a package without `[native]`) every extern is
/// `E_EXTERN_NO_NATIVE`.
pub fn check_with_foreign(front: Frontend, opts: CheckOptions, policy: &crate::ffi::ForeignPolicy) -> Checked {
    check_with_foreign_mode(front, opts, policy, false)
}

/// Check a program under a foreign policy with `Diverge` labels omitted from
/// inference effect rows. Used by development targets and tests for the
/// separate termination pass; nothing in the `ker` binary calls this.
pub fn check_with_foreign_labels_off(front: Frontend, opts: CheckOptions, policy: &crate::ffi::ForeignPolicy) -> Checked {
    check_with_foreign_mode(front, opts, policy, true)
}

/// Check a program with `Diverge` labels omitted from inference effect rows.
/// Used by development targets and tests for the separate termination pass;
/// nothing in the `ker` binary calls this.
pub fn check_labels_off(front: Frontend) -> Checked {
    check_with_foreign_labels_off(front, CheckOptions::default(), &crate::ffi::ForeignPolicy::default())
}

/// The termination pass's stack. It takes more stack for each nested expression
/// or statement than inference does, so it gets a stack of its own, larger than
/// the one `ker` runs inference on, and does not overflow it on a program that
/// `ker`'s inference took.
const TERMINATION_STACK_BYTES: usize = 256 << 20;

type PanicHook = Box<dyn Fn(&std::panic::PanicHookInfo<'_>) + Sync + Send + 'static>;

thread_local! {
    /// Per-thread flag that keeps the process's panic-hook wrapper silent while
    /// the termination pass runs inside [`run_silently_caught`].
    static SILENCE_PANIC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

static SILENT_PANIC_HOOK: std::sync::OnceLock<()> = std::sync::OnceLock::new();

/// Build a process panic-hook wrapper that stays silent while the current
/// thread's [`SILENCE_PANIC`] flag is set and hands every other panic to `prev`
/// unchanged.
fn quiet_inside_pass(prev: PanicHook) -> PanicHook {
    Box::new(move |info| {
        if !SILENCE_PANIC.try_with(|s| s.get()).unwrap_or(false) {
            prev(info);
        }
    })
}

/// Wrap the process's panic hook once so a panic inside the termination pass is
/// not handed to the prior hook, while every other panic reaches it unchanged.
/// Between `take_hook` and `set_hook`, a panic on another thread reaches the
/// default hook.
fn ensure_silent_panic_hook() {
    SILENT_PANIC_HOOK.get_or_init(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(quiet_inside_pass(prev));
    });
}

struct SilenceGuard(bool);

impl SilenceGuard {
    fn enter() -> Self {
        Self(SILENCE_PANIC.with(|s| s.replace(true)))
    }
}

impl Drop for SilenceGuard {
    fn drop(&mut self) {
        SILENCE_PANIC.with(|s| s.set(self.0));
    }
}

/// Run `pass`, turning any unwinding panic into a single `pass_stopped` report
/// without handing it to the prior panic hook (aborting panics and double
/// panics while unwinding still end the process as before). Used by both the
/// dedicated-thread and caller-stack arms of [`run_termination_with`].
fn run_silently_caught(pass: impl FnOnce() -> termination::CheckResult) -> termination::CheckResult {
    ensure_silent_panic_hook();
    let _silence = SilenceGuard::enter();
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(pass)) {
        Ok(res) => res,
        Err(payload) => {
            // Do not drop an unknown panic payload whose destructor could panic after the catch returns.
            std::mem::forget(payload);
            termination::CheckResult {
                objections: Vec::new(),
                unsupported: vec![termination::Unsupported::new("pass_stopped", 1)],
                ways: Vec::new(),
            }
        }
    }
}

/// Run `pass` on a thread with a stack of [`TERMINATION_STACK_BYTES`] (falling
/// back to the caller's stack if the system gives no thread). Only a panic that
/// unwinds while `pass` is being called on either stack becomes `pass_stopped`.
fn run_termination_with(pass: impl Fn() -> termination::CheckResult + Sync) -> termination::CheckResult {
    let pass = || run_silently_caught(&pass);
    std::thread::scope(|s| {
        let own = std::thread::Builder::new().name("ker-termination".into()).stack_size(TERMINATION_STACK_BYTES);
        match own.spawn_scoped(s, pass) {
            Ok(h) => h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)),
            // The system gives no thread: the caller's stack does for all but extreme programs.
            Err(_) => pass(),
        }
    })
}

/// Run the termination pass, on a thread with a stack of [`TERMINATION_STACK_BYTES`].
fn run_termination(resolved: &Resolved, typed: &Typed, sources: &SourceMap, labels_off: bool) -> termination::CheckResult {
    run_termination_with(|| termination::check(resolved, typed, sources, labels_off))
}

fn check_with_foreign_mode(front: Frontend, opts: CheckOptions, policy: &crate::ffi::ForeignPolicy, labels_off: bool) -> Checked {
    let Frontend { sources, modules, diagnostics: mut diags, entry } = front;
    infer::register_sources(&sources);
    let mut resolved = resolve::resolve_with(modules, opts.release);
    diags.append(&mut resolved.diagnostics);
    diags.extend(crate::ffi::prepare(&mut resolved, policy, &sources));
    // Which functions can run forever decides types (such a function has
    // the `Diverge` effect), and types decide what the recursion check
    // reads: which impl each trait dispatch selects, which function each
    // dot-call calls, which field and index reads take a part of a value.
    // So the program is checked in rounds. Each round type-checks under
    // the answer of the round before (the analysis, `totality::analyze`,
    // which is all a type check reads that a round decides), records the
    // facts of that type check, and analyses them into its own answer. A
    // round whose answer is the one it ran under has settled the program.
    // A round whose answer is an older round's has come back to where the
    // program was, and will go round the same way for ever: the program is
    // refused. This happens: a function handed to a trait call can find
    // the call's impl only while it is known to finish, and the impl's
    // call back into the function is then what stops it being known to
    // finish. Any other round makes a new answer, and the loop goes on. It
    // ends, because there are finitely many answers. The first answer,
    // before any type check, is a guess at the best case for whatever only
    // types decide (`Resolved::before_types`), and the loop does not stop
    // on it.
    let mut answers = vec![totality::analyze(&resolved)];
    // What each type check reported, by the answer it ran under.
    let mut reported: Vec<HashSet<(String, SourceId, Span, String)>> = Vec::new();
    let key = |d: &Diagnostic| (d.code.clone(), d.source, d.span, d.message.clone());
    let mut circle = false;
    let mut typed = loop {
        let mut typed = infer::infer_program_with(&resolved, &answers[answers.len() - 1], labels_off);
        reported.push(typed.diagnostics.iter().map(key).collect());
        // Inference chooses each dot-call's callee and the impl methods
        // each trait dispatch runs: those are the program's calls.
        let infer::DispatchEdges { edges, uses } = infer::dispatch_edges(&resolved, &typed);
        resolved.set_dispatch(edges, uses);
        // It also finds which field reads and index reads take parts
        // of a value, which can make recursion structural that did not look
        // it, the callee of each dot-call, whose receiver is its first
        // argument, and the defaults a dot-call omits.
        (resolved.part_reads, resolved.dot_calls, resolved.dot_defaults) = pass_tables(&typed);
        // And which functions only hand back values of a type they were given.
        resolved.parametric = totality::parametric(&resolved, &typed);
        let answer = totality::analyze(&resolved);
        if answer == answers[answers.len() - 1] {
            break typed;
        }
        if let Some(k) = answers.iter().position(|a| *a == answer) {
            let (source, span, msg) = totality::unsettled(&resolved, entry, &answers[k..]);
            diags.push(Diagnostic::error("E_DIVERGENCE", source, span, msg).with_hint(totality::UNSETTLED_HINT));
            // Of what the type checks found, only what every check round
            // the circle found is so whatever the answer.
            typed.diagnostics.retain(|d| reported[k..].iter().all(|r| r.contains(&key(d))));
            circle = true;
            break typed;
        }
        answers.push(answer);
    };
    // The answer the last type check ran under.
    let div = answers.pop().unwrap_or_default();
    resolve::CallGraph::build(&mut resolved, &typed);
    // What the checks below find rests on the calls the last type check
    // found. In a circle that is one answer of several, and the program
    // is refused for the circle: they report nothing then.
    let mut late = Vec::new();
    // A contract may not call back into its own function or its recursive
    // group, and an invariant may not make a value of its own type. Which
    // calls those are (the group, the impls its dispatch selects, the
    // function each dot-call calls) is known only now.
    for (source, span, msg) in totality::contracts_calling_back(&resolved) {
        late.push(Diagnostic::error("E_IMPURE_CONTRACT", source, span, msg).with_hint(totality::CONTRACT_CALLS_BACK_HINT));
    }
    late.extend(resolve::check_invariants_of_own_type(&resolved));
    resolve::check_cyclic_constants(&resolved, &mut diags);
    // The termination pass reads settled types and calls, so it runs only on a program that resolution and inference
    // accept. What the checks above collect in `late` doesn't stop it: those programs are well typed.
    let settled = !diags.iter().chain(&typed.diagnostics).any(|d| d.is_error());
    let termination = settled.then(|| run_termination(&resolved, &typed, &sources, labels_off));
    late.extend(crate::tco::check_program(&resolved, &typed));
    late.extend(crate::tensor_attrs::check_program(&resolved, &typed));
    diags.append(&mut typed.diagnostics);
    let contracts::ContractsResult { reports: contract_reports, invariants, obligations, diagnostics: mut cdiags } = contracts::analyze(&resolved, &typed, &sources);
    late.append(&mut cdiags);
    let entry_file = resolved.modules.iter().find(|m| m.source == entry).is_some_and(|m| m.origin.package.is_none()).then(|| Path::new(&sources.get(entry).name));
    let dev = crate::device_checks::check_with(&resolved, &typed, entry_file, opts.shared_exports);
    late.extend(dev.diagnostics);
    if !circle {
        diags.append(&mut late);
    }
    if opts.strict && !typed.holes.is_empty() {
        for h in &typed.holes {
            diags.push(
                Diagnostic::error(
                    "E_HOLE_IN_STRICT",
                    h.source,
                    h.span,
                    format!("Typed hole `?{}` is not allowed under `--strict` (needs `{}`).", h.name, h.expected_type),
                )
                .with_hint("Fill the hole before running `--strict`, or run `ker check --json` without `--strict` to inspect candidates."),
            );
        }
    }
    if !diags.iter().any(|d| d.is_error()) {
        if let Some((source, span, where_)) = typed.first_error_type(&resolved) {
            diags.push(Diagnostic::error(
                "E_INTERNAL",
                source,
                span,
                format!("internal compiler error: unresolved error type survived type checking without a diagnostic (in {}).", where_),
            ));
        }
    }
    for d in diags.iter_mut() {
        d.stamp(&sources);
    }
    for h in typed.holes.iter_mut() {
        h.candidates.sort_by_key(|c| c.rank);
    }
    diag::sort_diagnostics(&mut diags);
    diags.dedup_by(|a, b| a.code == b.code && a.source == b.source && a.span == b.span && a.message == b.message);
    Checked { sources, entry, resolved, div, typed, contracts: contract_reports, invariants, obligations, opts, diagnostics: diags, device_names: dev.names, device_pins: dev.pins, termination }
}

/// The back-end half of `ker check`, which every tool that shows check
/// results runs after the front end. A program that checks cleanly (but for
/// `@exact` and `@kernel` errors, which leave it well typed) and has an
/// `@tco` function, an `ad::` call, a user `@exact` or `@kernel` function or
/// a handler clause for an operation with type variables of its own is
/// lowered once, as a build would: each `@tco` function the back end does
/// not compile as a loop gets `E_TCO`, and every error lowering reports is an
/// error of the check, whatever its code, because `ker run` and `ker build`
/// stop on it. Derivatives are built there, what each instance of an
/// `@exact` or `@kernel` function runs is checked there, and so is the effect
/// label of every handler, perform and evidence in every function that
/// compiles on its own, called or not (`lower::compiled_fns`), as `run`,
/// `test` and a build of each package judge them: one at an operation's own
/// type variable, which only the code performing the operation knows, is
/// refused (`E_UNSUPPORTED_RUNTIME`). Only such a clause can bring a type
/// into a label that the running program can't know, so a program without one
/// is not lowered for it.
pub fn check_backend(c: &mut Checked) {
    if c.errors().any(|d| !d.code.starts_with("E_EXACT_") && !d.code.starts_with("E_KERNEL_")) {
        return;
    }
    let r = &c.resolved;
    let ad = r.res.values().any(|x| matches!(x, resolve::Res::Value(resolve::ValueRef::Builtin(b)) if r.builtins[b.index()].module == Some("ad")));
    let attributed = [crate::ast::AttrKind::Exact, crate::ast::AttrKind::Kernel].into_iter().any(|k| r.promised(k).next().is_some());
    if !ad && !attributed && c.typed.op_vars.is_empty() && !crate::tco::has_tco(r) {
        return;
    }
    let mut found = Vec::new();
    // Lowering refuses a program with errors: set the attribute errors
    // aside while it runs.
    let (held, kept): (Vec<Diagnostic>, Vec<Diagnostic>) = std::mem::take(&mut c.diagnostics).into_iter().partition(|d| d.is_error());
    c.diagnostics = kept;
    let lowered = crate::lower::lower_program_with(c, c.opts.release, c.opts.contracts_verify_proved);
    c.diagnostics.extend(held);
    match lowered {
        Ok(program) => {
            for e in crate::native::tco_check(&program) {
                let (Some(src), Some(span)) = (e.source, e.span) else { continue };
                found.push(
                    Diagnostic::error(&e.code, SourceId(src), span, e.message.clone())
                        .with_hint("Make the recursive call the last thing the function does (pass an accumulator), or return it wrapped in one constructor (`Cons(x, f(rest))`); otherwise remove `@tco`."),
                );
            }
        }
        Err(diags) => found.extend(diags),
    }
    // What the front end already reported, perhaps at another use of it.
    found.retain(|d| !c.diagnostics.iter().any(|x| x.code == d.code && x.source == d.source && x.message == d.message));
    for d in &mut found {
        d.stamp(&c.sources);
    }
    c.diagnostics.extend(found);
    diag::sort_diagnostics(&mut c.diagnostics);
}

/// Convenience: check a single in-memory source with no extra modules.
pub fn check_str(name: &str, text: &str) -> Checked {
    check(load(name, text, &no_loader))
}

/// Convenience: check a file on disk.
pub fn check_path(path: &Path) -> Result<Checked, String> {
    Ok(check(load_path(path)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    fn assert_pass_stopped(res: &termination::CheckResult) {
        assert!(res.objections.is_empty(), "expected no objections, got {:?}", res.objections);
        assert_eq!(res.unsupported, vec![termination::Unsupported::new("pass_stopped", 1)]);
    }

    #[test]
    fn run_silently_caught_returns_pass_stopped_on_panic() {
        let res = run_silently_caught(|| panic!("simulated pass panic on caller thread"));
        assert_pass_stopped(&res);
    }

    #[test]
    fn run_termination_with_returns_pass_stopped_on_panic() {
        let res = run_termination_with(|| panic!("simulated pass panic in runner"));
        assert_pass_stopped(&res);
    }

    #[test]
    fn panicking_payload_drop_still_returns_pass_stopped() {
        struct PanicOnDrop;
        impl Drop for PanicOnDrop {
            fn drop(&mut self) {
                panic!("payload destructor panicked");
            }
        }

        let run = |f: fn() -> termination::CheckResult| match std::panic::catch_unwind(f) {
            Ok(res) => res,
            Err(payload) => {
                // Keep an uncaught PanicOnDrop from panicking inside the test harness's drop.
                if payload.is::<PanicOnDrop>() {
                    std::mem::forget(payload);
                    panic!("pass panic escaped uncaught");
                }
                std::panic::resume_unwind(payload);
            }
        };

        let direct = run(|| run_silently_caught(|| std::panic::panic_any(PanicOnDrop)));
        assert_pass_stopped(&direct);

        let wrapped = run(|| run_termination_with(|| std::panic::panic_any(PanicOnDrop)));
        assert_pass_stopped(&wrapped);
    }

    #[test]
    fn quiet_hook_silences_pass_panics_and_forwards_outside_panics() {
        const INSIDE_DIRECT: &str = "driver::tests::quiet_hook_inside_direct";
        const INSIDE_RUNNER: &str = "driver::tests::quiet_hook_inside_runner";
        const OUTSIDE: &str = "driver::tests::quiet_hook_outside";

        // Finish one-time hook installation before taking the hook so no
        // concurrent `ensure_silent_panic_hook` call can overwrite this hook.
        let _ = run_silently_caught(termination::CheckResult::default);

        let before = std::panic::take_hook();
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_hook = Arc::clone(&calls);
        let counting: PanicHook = Box::new(move |info| {
            let msg = info
                .payload()
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| info.payload().downcast_ref::<String>().map(String::as_str));
            if matches!(msg, Some(INSIDE_DIRECT | INSIDE_RUNNER | OUTSIDE)) {
                calls_hook.fetch_add(1, Ordering::SeqCst);
            } else {
                before(info);
            }
        });
        std::panic::set_hook(quiet_inside_pass(counting));

        let direct = run_silently_caught(|| panic!("{INSIDE_DIRECT}"));
        assert_pass_stopped(&direct);
        assert_eq!(calls.load(Ordering::SeqCst), 0, "prior hook called for panic in run_silently_caught");

        let runner = run_termination_with(|| panic!("{INSIDE_RUNNER}"));
        assert_pass_stopped(&runner);
        assert_eq!(calls.load(Ordering::SeqCst), 0, "prior hook called for panic in run_termination_with");

        let outside = std::panic::catch_unwind(|| panic!("{OUTSIDE}"));
        assert!(outside.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 1, "prior hook not called for panic outside pass");
    }

    #[test]
    fn normal_run_silently_caught_sets_hook_cell() {
        let res = run_silently_caught(termination::CheckResult::default);
        assert!(res.is_accepted());
        assert!(SILENT_PANIC_HOOK.get().is_some(), "expected silent panic hook cell to be initialized");
    }
}
