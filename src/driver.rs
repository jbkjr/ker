//! Ties the front-end stages together: loading (with multi-file `use`),
//! parsing, resolution, totality, type/effect checking and contracts.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

use crate::ast::ItemKind;
use crate::contracts::{self, ContractReport, ObligationReport};
use crate::diag::{self, Diagnostic, HoleGoal};
use crate::infer::{self, Typed};
use crate::json::Json;
use crate::parser;
use crate::resolve::{self, LoadedModule, Resolved, STD_MODULE};
use crate::span::{SourceId, SourceMap};
use crate::totality::{self, DivKey, DivReason};

/// The standard prelude, written in Ker.
pub const PRELUDE_SRC: &str = include_str!("prelude.ker");
pub const PRELUDE_NAME: &str = "<std>/prelude.ker";

/// Finds the text of a non-std module by path (`use a::b` → `a/b.ker`).
pub type ModuleLoader<'a> = dyn Fn(&[String]) -> Option<(String, String)> + 'a;

/// Loaded and parsed sources, before semantic analysis.
pub struct Frontend {
    pub sources: SourceMap,
    pub modules: Vec<LoadedModule>,
    pub diagnostics: Vec<Diagnostic>,
    pub entry: SourceId,
}

/// Load the entry text plus every module it (transitively) `use`s.
pub fn load(name: &str, text: &str, loader: &ModuleLoader) -> Frontend {
    let mut sources = SourceMap::new();
    let mut modules = Vec::new();
    let mut diagnostics = Vec::new();
    let mut next_id = 0u32;
    let mut add = |sources: &mut SourceMap, modules: &mut Vec<LoadedModule>, diagnostics: &mut Vec<Diagnostic>, name: &str, path: Vec<String>, text: &str| -> SourceId {
        let id = sources.add(name, path.clone(), text);
        let parsed = parser::parse_module(text, id, &mut next_id);
        diagnostics.extend(parsed.diagnostics);
        modules.push(LoadedModule { path, source: id, ast: parsed.module, comments: parsed.comments });
        id
    };
    add(&mut sources, &mut modules, &mut diagnostics, PRELUDE_NAME, vec![STD_MODULE.to_string()], PRELUDE_SRC);
    let entry = add(&mut sources, &mut modules, &mut diagnostics, name, vec![], text);
    let mut seen: HashSet<Vec<String>> = HashSet::new();
    let mut queue: VecDeque<usize> = VecDeque::from([1]);
    while let Some(mi) = queue.pop_front() {
        let uses: Vec<Vec<String>> = modules[mi].ast.items.iter().filter_map(|it| if let ItemKind::Use(u) = &it.kind { Some(u.path.clone()) } else { None }).collect();
        for path in uses {
            // v0.6: `use std::json` (or `use std::json::{parse}`) loads the
            // embedded pure-Ker module `std::json` once, as module path
            // `std::json`; every other `std::` path names the prelude.
            if path.first().map(|s| s.as_str()) == Some(STD_MODULE) {
                if let Some(m) = stdlib_module_of(&path) {
                    let mpath: Vec<String> = m.path.split("::").map(str::to_string).collect();
                    if modules[mi].path != mpath && seen.insert(mpath.clone()) {
                        add(&mut sources, &mut modules, &mut diagnostics, &stdlib_source_name(m), mpath, m.source);
                        queue.push_back(modules.len() - 1);
                    }
                }
                continue;
            }
            // `use a::b` may name module `a::b` or item `b` of module `a`.
            let candidates: Vec<Vec<String>> = if path.len() >= 2 { vec![path.clone(), path[..path.len() - 1].to_vec()] } else { vec![path.clone()] };
            for cand in candidates {
                if seen.contains(&cand) {
                    break;
                }
                if let Some((fname, ftext)) = loader(&cand) {
                    seen.insert(cand.clone());
                    add(&mut sources, &mut modules, &mut diagnostics, &fname, cand, &ftext);
                    queue.push_back(modules.len() - 1);
                    break;
                }
            }
        }
    }
    Frontend { sources, modules, diagnostics, entry }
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
pub fn dir_loader(base: PathBuf) -> impl Fn(&[String]) -> Option<(String, String)> {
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
        Some((p.display().to_string(), text))
    }
}

/// Loader over an in-memory set of files (`"a/b.ker"` → text).
pub fn memory_loader(files: Vec<(String, String)>) -> impl Fn(&[String]) -> Option<(String, String)> {
    move |path: &[String]| {
        let want = format!("{}.ker", path.join("/"));
        files.iter().find(|(n, _)| *n == want || n.ends_with(&format!("/{}", want))).cloned()
    }
}

pub fn no_loader(_: &[String]) -> Option<(String, String)> {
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

/// [`check_with`] under a v1.2 `extern "C"` policy: which packages may
/// declare externs (those with a `[native]` table), their native digests,
/// and the `trust.ker` records to bind. With the default policy (a single
/// file, or a package without `[native]`) every extern is
/// `E_EXTERN_NO_NATIVE`.
pub fn check_with_foreign(front: Frontend, opts: CheckOptions, policy: &crate::ffi::ForeignPolicy) -> Checked {
    let Frontend { sources, modules, diagnostics: mut diags, entry } = front;
    infer::register_sources(&sources);
    let mut resolved = resolve::resolve_with(modules, opts.release);
    diags.append(&mut resolved.diagnostics);
    diags.extend(crate::ffi::prepare(&mut resolved, policy, &sources));
    let mut div = totality::analyze(&resolved);
    let mut typed = infer::infer_program(&resolved, &div);
    // Trait dispatch is a call of the impl method the types select (review
    // S3/S9/S15). Record those edges; if they close new recursive groups,
    // redo totality (D1) and the contract checks (A9) over them.
    let infer::DispatchEdges { edges, uses, diagnostics: mut ddiags } = infer::dispatch_edges(&resolved, &typed);
    diags.append(&mut ddiags);
    resolved.set_dispatch(edges, uses);
    if resolved.dispatch_changes_recursion() {
        div = totality::analyze(&resolved);
        typed = infer::infer_program(&resolved, &div);
    }
    resolve::check_cyclic_constants(&resolved, &mut diags);
    diags.extend(crate::tco::check_program(&resolved));
    diags.extend(crate::tensor_attrs::check_program(&resolved, &typed));
    diags.append(&mut typed.diagnostics);
    diags.extend(crate::ffi::check_program(&resolved, &typed));
    let contracts::ContractsResult { reports: contract_reports, obligations, diagnostics: mut cdiags } = contracts::analyze(&resolved, &typed, &sources);
    diags.append(&mut cdiags);
    let dev = crate::device_checks::check_with(&resolved, &typed, Path::new(&sources.get(entry).name), opts.shared_exports);
    diags.extend(dev.diagnostics);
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
    for d in diags.iter_mut() {
        d.stamp(&sources);
    }
    for h in typed.holes.iter_mut() {
        h.candidates.sort_by_key(|c| c.rank);
    }
    diag::sort_diagnostics(&mut diags);
    diags.dedup_by(|a, b| a.code == b.code && a.source == b.source && a.span == b.span && a.message == b.message);
    Checked { sources, entry, resolved, div, typed, contracts: contract_reports, obligations, opts, diagnostics: diags, device_names: dev.names, device_pins: dev.pins }
}

/// `ker check`'s back-end `@tco` check (rc2 Fable H5): a program that
/// checks cleanly and has `@tco` functions is lowered as a build would, and
/// each `@tco` function the back end does not compile as a loop gets
/// `E_TCO`, so `ker check` and `ker build` agree.
pub fn check_tco_backend(c: &mut Checked) {
    let tco = c.resolved.defs.iter().any(|d| c.resolved.fn_decl(d.id).is_some_and(|f| f.attrs.iter().any(|a| matches!(a.kind, crate::ast::AttrKind::Tco))));
    if !c.ok() || !tco {
        return;
    }
    let Ok(program) = crate::lower::lower_program_with(c, c.opts.release, c.opts.contracts_verify_proved) else { return };
    let mut added = false;
    for e in crate::native::tco_check(&program) {
        let (Some(src), Some(span)) = (e.source, e.span) else { continue };
        let mut d = Diagnostic::error(&e.code, SourceId(src), span, e.message.clone())
            .with_hint("Make the recursive call the last thing the function does (pass an accumulator), or return it wrapped in one constructor (`Cons(x, f(rest))`); otherwise remove `@tco`.");
        d.stamp(&c.sources);
        c.diagnostics.push(d);
        added = true;
    }
    if added {
        diag::sort_diagnostics(&mut c.diagnostics);
    }
}

/// `ker check`'s back-end AD check (v0.8): differentiation is resolved when
/// a program is lowered, so a program that checks cleanly and calls
/// `ad::*` is lowered as a build would, and its `E_AD_*` errors are
/// reported by `ker check` too.
pub fn check_ad_backend(c: &mut Checked) {
    if !c.ok() || !c.sources.files().iter().any(|s| s.text.contains("ad::")) {
        return;
    }
    let Err(diags) = crate::lower::lower_program_with(c, c.opts.release, c.opts.contracts_verify_proved) else { return };
    let mut added = false;
    for mut d in diags.into_iter().filter(|d| d.code.starts_with("E_AD_")) {
        d.stamp(&c.sources);
        c.diagnostics.push(d);
        added = true;
    }
    if added {
        diag::sort_diagnostics(&mut c.diagnostics);
    }
}

/// Convenience: check a single in-memory source with no extra modules.
pub fn check_str(name: &str, text: &str) -> Checked {
    check(load(name, text, &no_loader))
}

/// Convenience: check a file on disk.
pub fn check_path(path: &Path) -> Result<Checked, String> {
    Ok(check(load_path(path)?))
}
