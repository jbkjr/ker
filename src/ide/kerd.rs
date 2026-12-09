//! Revisioned cache of real compiler checks, keyed by open document URI.
//!
//! The existing frontend checks an entry and its transitive imports together.
//! We cache those entry queries and cut off reverse dependency invalidation
//! when the edited module's inferred public interface is unchanged.
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::{Duration, Instant};

use super::docgen;
use super::holes::{self, HoleCandidates};
use crate::ast::*;
use crate::diag::Diagnostic;
use crate::driver::{self, Checked};
use crate::resolve::{ModRef, Res, ValueRef};
use crate::span::Span;
use crate::types::{Scheme, TyPrinter};

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub revision: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub last_query_duration: Duration,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Symbol {
    pub name: String,
    pub kind: String,
    pub signature: String,
    pub span: Span,
    pub selection_span: Span,
    pub doc: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Location {
    pub uri: String,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hover {
    pub span: Span,
    pub signature: String,
    pub doc: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Completion {
    pub label: String,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fingerprints {
    pub syntax: String,
    pub interface: String,
}

struct Entry {
    checked: Checked,
    checked_revision: u64,
    nodes: Nodes,
    symbols: Vec<Symbol>,
    fingerprints: Fingerprints,
    /// Includes missing module paths, so newly opened modules can invalidate
    /// a formerly unresolved import.
    imports: BTreeMap<Vec<String>, Option<String>>,
    dependencies: BTreeSet<String>,
    // Ker's contract prover inspects callees' bodies, not just signatures.
    body_sensitive: bool,
    /// Hole synthesis for this revision, computed on first request.
    /// Validated synthesis per hole span, computed on first request.
    holes: std::cell::RefCell<BTreeMap<(usize, usize), HoleCandidates>>,
    /// Disk inputs this check read, with the stamp each had: an unopened
    /// module file (`f:<path>`) or a dependency package tree (`t:<dir>`).
    /// A changed stamp invalidates the entry (Fable N6).
    disk: BTreeMap<String, String>,
    /// The package (`ker.toml`) the document belongs to, if any.
    package: Option<PkgRoot>,
}

/// The package root of a document under its `src/` or `tests/`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PkgRoot {
    dir: std::path::PathBuf,
    /// The document URI's prefix naming `dir`, so module URIs keep the
    /// client's spelling of the directory.
    uri_prefix: String,
    name: String,
    /// The document lies under `tests/`: checked as `ker test` checks it,
    /// with the `[dev-dependencies]` and `tests/**` loaded (Fable High
    /// `tests`).
    tests: bool,
}

impl PkgRoot {
    /// The URI of the package's own module `path` (`use name::a::b`).
    fn module_uri(&self, path: &[String]) -> Option<String> {
        if path.first()? != &self.name {
            return None;
        }
        let rel = if path.len() == 1 {
            "src/lib.ker".to_string()
        } else if self.tests && path.len() > 2 && path[1] == "tests" {
            format!("tests/{}.ker", path[2..].join("/"))
        } else {
            format!("src/{}.ker", path[1..].join("/"))
        };
        Some(format!("{}/{}", self.uri_prefix, rel))
    }
}

/// The content stamp of a disk input key (see [`Entry::disk`]): `f:<path>`
/// a file (`-` when missing), `t:<dir>` a package tree, `w:<dir>` the
/// package-phase inputs of the workspace rooted at `dir` (see
/// [`workspace_stamp`]).
fn disk_stamp(key: &str) -> String {
    if let Some(p) = key.strip_prefix("f:") {
        return std::fs::read(p).map(|b| crate::sha256::sha256_hex(&b)).unwrap_or_else(|_| "-".into());
    }
    if let Some(d) = key.strip_prefix("t:") {
        return crate::pkg::lock::compute_tree_digest(std::path::Path::new(d)).unwrap_or_else(|_| "-".into());
    }
    if let Some(d) = key.strip_prefix("w:") {
        return workspace_stamp(std::path::Path::new(d));
    }
    String::new()
}

/// A stamp over everything the package phase of `ker check` reads besides
/// package trees (v0.4-rc4b, Fable Highs `toml` / `t32_mixfuzz`, Astra M8):
/// the root's `ker.caps`, `ker.lock` and `trust.ker`, and the `ker.toml` of
/// every package reachable through path dependencies (dev-dependencies
/// included), each recorded as missing when it is. A manifest that is
/// fixed, a dependency directory that appears, or a grant that changes all
/// change it, so a failed resolution is retried as soon as it could pass.
fn workspace_stamp(root: &std::path::Path) -> String {
    use crate::pkg::manifest::{parse_manifest, DepSource, MANIFEST_FILE};
    let mut parts: Vec<String> = Vec::new();
    for f in [crate::pkg::caps::CAPS_FILE, crate::pkg::caps::TRUST_FILE, crate::pkg::lock::LOCK_FILE] {
        let s = disk_stamp(&format!("f:{}", root.join(f).display()));
        parts.push(format!("{f}={s}"));
    }
    let mut seen = BTreeSet::new();
    let mut todo = vec![root.to_path_buf()];
    while let Some(dir) = todo.pop() {
        if !seen.insert(dir.clone()) || seen.len() > 512 {
            continue;
        }
        let text = std::fs::read_to_string(dir.join(MANIFEST_FILE));
        parts.push(format!("{}={}", dir.display(), text.as_deref().map(|t| crate::sha256::sha256_hex(t.as_bytes())).unwrap_or_else(|_| "-".into())));
        let Ok(m) = text.as_deref().map_err(|_| ()).and_then(|t| parse_manifest(t).map_err(|_| ())) else { continue };
        for d in m.dependencies.values().chain(m.dev_dependencies.values()) {
            if let DepSource::Path(p) = &d.source {
                todo.push(dir.join(p));
            } else {
                parts.push(format!("{}:{:?}", d.name, d.source));
            }
        }
    }
    crate::sha256::sha256_hex(parts.join("\n").as_bytes())
}

/// The package a `file:` document belongs to: the nearest enclosing
/// directory with a `ker.toml`, when the document lies under its `src/`
/// or `tests/`.
fn package_root(uri: &str) -> Option<PkgRoot> {
    let local = file_path(uri)?;
    let path = std::path::Path::new(&local);
    let mut depth = 1;
    let mut top = std::ffi::OsString::new();
    let mut dir = path.parent()?;
    while !dir.join(crate::pkg::manifest::MANIFEST_FILE).is_file() {
        top = dir.file_name()?.to_os_string();
        depth += 1;
        dir = dir.parent()?;
    }
    if depth < 2 || !(top == "src" || top == "tests") {
        return None;
    }
    let mut prefix = uri;
    for _ in 0..depth {
        prefix = prefix.rsplit_once('/')?.0;
    }
    let text = std::fs::read_to_string(dir.join(crate::pkg::manifest::MANIFEST_FILE)).ok()?;
    let name = crate::pkg::manifest::parse_manifest(&text).ok()?.name;
    Some(PkgRoot { dir: dir.to_path_buf(), uri_prefix: prefix.to_string(), name, tests: top == "tests" })
}

/// The package phase of a package-mode document, computed exactly as
/// `ker check` (or, under `tests/`, `ker test`) computes it.
struct PkgSetup {
    /// Every dependency's compiled interface (its `.kiface`), by name.
    deps: BTreeMap<String, crate::pkg::kiface::Kiface>,
    /// The URI prefix of each dependency's directory, spelled from the
    /// root's URI (so open buffers and definitions use the client's
    /// spelling).
    dep_uris: BTreeMap<String, String>,
    /// The first package-phase error, the one batch reports.
    error: Option<crate::pkg::PkgError>,
    /// The disk inputs, stamped before the package phase ran (Fable B2).
    stamps: BTreeMap<String, String>,
}

/// The URI of `dir` spelled from `base_uri`, the URI of `base` (both
/// directories): `../lib` from `file:///w/app` is `file:///w/lib`, keeping
/// the client's spelling of the common ancestor.
fn dir_uri(base_uri: &str, base: &std::path::Path, dir: &std::path::Path) -> String {
    let fallback = || format!("file://{}", dir.display());
    let (Ok(b), Ok(d)) = (base.canonicalize(), dir.canonicalize()) else { return fallback() };
    let bc: Vec<_> = b.components().collect();
    let dc: Vec<_> = d.components().collect();
    let common = bc.iter().zip(&dc).take_while(|(x, y)| x == y).count();
    let mut uri = base_uri.to_string();
    for _ in common..bc.len() {
        match uri.rsplit_once('/') {
            Some((head, _)) if head.len() > "file://".len() => uri = head.to_string(),
            _ => return fallback(),
        }
    }
    for c in &dc[common..] {
        uri.push('/');
        uri.push_str(&c.as_os_str().to_string_lossy());
    }
    uri
}

/// v0.4-rc4b (Fable B3): the package phase through the very function batch
/// `ker check` runs, [`BuildCoordinator::check_root`] (workspace
/// resolution, `ker.lock`, every dependency compiled to its `.kiface`,
/// `ker.caps` grants and their lock pins, `trust.ker`), so the LSP reports
/// exactly the error batch reports, and nothing batch does not. Its inputs
/// are stamped first (Fable B2). When the phase fails, the dependencies
/// that do compile are still loaded, so the document's own diagnostics stay
/// useful.
fn package_setup(root: &PkgRoot) -> PkgSetup {
    use crate::pkg::kiface::{BuildCoordinator, CheckMode};
    use crate::pkg::lock;
    let opts = lock::ResolveOptions { include_dev: root.tests, ..Default::default() };
    let mut stamps = BTreeMap::new();
    for key in [format!("w:{}", root.dir.display()), format!("t:{}", root.dir.display())] {
        let s = disk_stamp(&key);
        stamps.insert(key, s);
    }
    let graph = lock::resolve_workspace(&root.dir, &opts).ok();
    if let Some(g) = &graph {
        for (name, p) in &g.packages {
            if *name != g.root {
                let key = format!("t:{}", p.dir.display());
                let s = disk_stamp(&key);
                stamps.insert(key, s);
            }
        }
    }
    let target = std::env::var("KER_TARGET_DIR")
        .ok()
        .filter(|t| !t.is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| root.dir.join("target"));
    let mut coord = BuildCoordinator::new(&target);
    coord.resolve = opts.clone();
    coord.root_mode = CheckMode { include_tests: root.tests, ..Default::default() };
    let mut out = PkgSetup { deps: BTreeMap::new(), dep_uris: BTreeMap::new(), error: None, stamps };
    let graph = match coord.check_root(&root.dir) {
        Ok((wb, _, _)) => {
            let built: BTreeMap<String, crate::pkg::kiface::Kiface> = wb.builds.iter().map(|b| (b.name.clone(), b.kiface.clone())).collect();
            out.deps = BuildCoordinator::deps_ifaces(&wb.graph, &wb.graph.root, &built);
            Some(wb.graph)
        }
        Err(e) => {
            out.error = Some(e);
            // Best effort: load what compiles.
            graph.map(|g| {
                let mut built = BTreeMap::new();
                for name in g.order.iter().filter(|n| **n != g.root) {
                    let deps = BuildCoordinator::deps_ifaces(&g, name, &built);
                    if let Ok(b) = coord.compile_package_if_stale(&g, name, &deps) {
                        built.insert(name.clone(), b.kiface);
                    }
                }
                out.deps = BuildCoordinator::deps_ifaces(&g, &g.root, &built);
                g
            })
        }
    };
    if let Some(g) = graph {
        for (name, p) in &g.packages {
            if *name != g.root {
                out.dep_uris.insert(name.clone(), dir_uri(&root.uri_prefix, &root.dir, &p.dir));
            }
        }
    }
    out
}

/// One check of a document: the result, the imports it resolved (`None`
/// for a missing module), the disk inputs it read with their stamps, its
/// package, and the further modules its whole-package check read.
type CheckOnce = (Checked, BTreeMap<Vec<String>, Option<String>>, BTreeMap<String, String>, Option<PkgRoot>, BTreeSet<String>);

/// A dependency package's module `path` as a package-mode check loads it,
/// under the URI the client spells its file with: an open buffer with
/// unsaved edits is what the root sees (Fable B4); otherwise the compiled
/// `.kiface` template, named by its real file so a definition resolves
/// there (Astra M7).
fn dep_module(
    files: &BTreeMap<String, String>,
    open_by_path: &HashMap<std::path::PathBuf, String>,
    setup: &PkgSetup,
    path: &[String],
) -> Option<(String, String)> {
    let dep = path.first()?;
    let k = setup.deps.get(dep)?;
    let module = path.join("::");
    let file_uri = setup.dep_uris.get(dep).map(|prefix| {
        let rel = if path.len() == 1 { "src/lib.ker".to_string() } else { format!("src/{}.ker", path[1..].join("/")) };
        format!("{prefix}/{rel}")
    });
    if let Some(fu) = &file_uri {
        let open = files.get_key_value(fu).or_else(|| {
            let canon = std::path::Path::new(&file_path(fu)?).canonicalize().ok()?;
            files.get_key_value(open_by_path.get(&canon)?)
        });
        if let Some((u, t)) = open {
            return Some((u.clone(), t.clone()));
        }
    }
    let t = k.template(&module)?;
    let name = match &file_uri {
        Some(fu) if file_path(fu).is_some_and(|p| std::path::Path::new(&p).is_file()) => fu.clone(),
        _ => format!("kiface:{}/{}", k.pkg_id, module),
    };
    Some((name, t.source.clone()))
}

/// The whole-package check batch `ker check` (or `ker test` under
/// `tests/`) runs on the root package, with open buffers in place of their
/// files (Fable B3: checks that span unrelated modules, such as two
/// `impl`s of one trait for one type, are reported only there). Returns
/// the diagnostics of `entry_uri` and the module URIs the check read, or
/// `None` when the document is not one of the package's modules.
/// Modules are enumerated as `package_modules` does for batch.
fn package_wide(
    files: &BTreeMap<String, String>,
    open_by_path: &HashMap<std::path::PathBuf, String>,
    entry_uri: &str,
    pkg: &PkgRoot,
    setup: &PkgSetup,
) -> Option<(Vec<Diagnostic>, BTreeSet<String>)> {
    use crate::pkg::kiface::ALL_MODULES;
    use crate::pkg::manifest::valid_module_segment;
    let mut rels: BTreeSet<String> = crate::pkg::lock::tree_files(&pkg.dir).ok()?.into_iter().collect();
    // A module open in the editor but not yet saved is part of the package
    // the user sees (batch on a mirror of the buffers loads it too).
    let prefix = format!("{}/", pkg.uri_prefix);
    rels.extend(files.keys().filter_map(|u| u.strip_prefix(&prefix)).filter(|r| r.ends_with(".ker")).map(str::to_string));
    let mut modules: Vec<(Vec<String>, String)> = Vec::new();
    for rel in rels {
        let (inner, under_tests) = match (rel.strip_prefix("src/"), rel.strip_prefix("tests/")) {
            (Some(i), _) => (i, false),
            (None, Some(i)) if pkg.tests => (i, true),
            _ => continue,
        };
        let Some(stem) = inner.strip_suffix(".ker") else { continue };
        let path: Vec<String> = match (under_tests, stem) {
            (false, "main") => Vec::new(),
            (false, "lib") => vec![pkg.name.clone()],
            (false, s) => std::iter::once(pkg.name.clone()).chain(s.split('/').map(str::to_string)).collect(),
            (true, s) => [pkg.name.clone(), "tests".to_string()].into_iter().chain(s.split('/').map(str::to_string)).collect(),
        };
        if !path.iter().all(|s| valid_module_segment(s)) || modules.iter().any(|(p, _)| *p == path) {
            continue;
        }
        modules.push((path, format!("{prefix}{rel}")));
    }
    if !modules.iter().any(|(_, u)| u == entry_uri) {
        return None;
    }
    let read = |u: &str| -> Option<String> {
        if let Some(t) = files.get(u) {
            return Some(t.clone());
        }
        let p = file_path(u)?;
        if let Some(open) = std::path::Path::new(&p).canonicalize().ok().and_then(|c| open_by_path.get(&c)) {
            return files.get(open).cloned();
        }
        std::fs::read_to_string(p).ok()
    };
    let others: Vec<&Vec<String>> = modules.iter().filter(|(p, _)| !p.is_empty()).map(|(p, _)| p).collect();
    let all_text: String = others.iter().map(|p| format!("use {}\n", p.join("::"))).collect();
    let (entry_name, entry_text) = match modules.iter().find(|(p, _)| p.is_empty()) {
        Some((_, u)) => {
            let mut text = read(u)?;
            if !others.is_empty() {
                if !text.ends_with('\n') {
                    text.push('\n');
                }
                text.push_str(&format!("use {}::{}\n", pkg.name, ALL_MODULES));
            }
            (u.clone(), text)
        }
        None => (format!("pkg:{}/<package>", pkg.name), all_text.clone()),
    };
    let loader = |path: &[String]| -> Option<(String, String)> {
        if path.first() == Some(&pkg.name) {
            if path.len() == 2 && path[1] == ALL_MODULES {
                return Some((format!("pkg:{}/<all modules>", pkg.name), all_text.clone()));
            }
            let (_, u) = modules.iter().find(|(p, _)| p.as_slice() == path)?;
            return Some((u.clone(), read(u)?));
        }
        dep_module(files, open_by_path, setup, path)
    };
    let mut c = holes::quietly(|| driver::check(driver::load(&entry_name, &entry_text, &loader)));
    driver::check_tco_backend(&mut c);
    let mut seen = std::collections::HashSet::new();
    let diags = c
        .diagnostics
        .iter()
        .filter(|d| c.sources.get(d.source).name == entry_uri)
        .filter(|d| seen.insert((d.code.clone(), d.span, d.message.clone())))
        .cloned()
        .collect();
    let deps = c.sources.files().iter().map(|f| f.name.clone()).filter(|n| n != entry_uri && n != driver::PRELUDE_NAME && !n.starts_with("pkg:")).collect();
    Some((diags, deps))
}

/// The module an import names, as [`KerdDb::recheck`] resolves it.
fn resolve_import(files: &BTreeMap<String, String>, root: &str, pkg: Option<&PkgRoot>, path: &[String]) -> Option<String> {
    let Some(pkg) = pkg else {
        return resolve_uri(files, root, path);
    };
    let uri = pkg.module_uri(path)?;
    (files.contains_key(&uri) || file_path(&uri).is_some_and(|p| std::path::Path::new(&p).is_file())).then_some(uri)
}
/// A loader over a check's own sources by module path, for rechecking an
/// edited entry against exactly the modules it loaded.
pub(crate) fn sources_loader(c: &Checked) -> impl Fn(&[String]) -> Option<(String, String)> {
    let files: Vec<(Vec<String>, String, String)> = c
        .sources
        .files()
        .iter()
        .filter(|f| f.id != c.entry && f.name != driver::PRELUDE_NAME)
        .map(|f| (f.module.clone(), f.name.clone(), f.text.clone()))
        .collect();
    move |path: &[String]| files.iter().find(|(m, _, _)| m == path).map(|(_, n, t)| (n.clone(), t.clone()))
}

#[derive(Default)]
pub struct KerdDb {
    files: BTreeMap<String, String>,
    entries: BTreeMap<String, Entry>,
    dirty: BTreeSet<String>,
    stats: Stats,
    /// The package phase per package root (and `tests/` mode), reused
    /// while its stamped inputs are unchanged.
    setups: HashMap<(std::path::PathBuf, bool), std::rc::Rc<PkgSetup>>,
}

/// The module file `use a::b` names from the document `root`, resolved as
/// the batch driver does (Fable F-M8): `a/b.ker` next to the importing
/// file, from an open buffer or else from disk for a `file:` document. An
/// opaque document URI with no directory (`untitled:`) resolves no imports.
fn resolve_uri(files: &BTreeMap<String, String>, root: &str, path: &[String]) -> Option<String> {
    let want = format!("{}.ker", path.join("/"));
    let relative = match root.rsplit_once('/') {
        Some((dir, _)) => format!("{dir}/{want}"),
        // A bare relative name (`main.ker`) sits in the current directory;
        // an opaque URI (`untitled:Untitled-1`) has no directory.
        None if !root.contains(':') => want,
        None => return None,
    };
    if files.contains_key(&relative) {
        return Some(relative);
    }
    file_path(&relative).filter(|p| std::path::Path::new(p).is_file()).map(|_| relative)
}

/// The local path of a `file://` URI (percent-decoded).
fn file_path(uri: &str) -> Option<String> {
    let rest = uri.strip_prefix("file://")?;
    let rest = rest.strip_prefix("localhost").unwrap_or(rest);
    let bytes = rest.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = |c: u8| (c as char).to_digit(16);
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).ok()
}

impl KerdDb {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_file(&mut self, uri: impl Into<String>, text: impl Into<String>) {
        let uri = uri.into();
        let text = text.into();
        if self.files.get(&uri) == Some(&text) {
            return;
        }
        self.files.insert(uri.clone(), text);
        self.dirty.insert(uri);
        self.stats.revision += 1;
    }

    pub fn close_file(&mut self, uri: &str) {
        if self.files.remove(uri).is_some() {
            self.dirty.insert(uri.into());
            self.stats.revision += 1;
        }
    }

    pub fn text(&self, uri: &str) -> Option<&str> {
        self.files.get(uri).map(String::as_str)
    }
    /// The on-disk text of an unopened `file:` module, as a check reads it.
    pub fn disk_text(&self, uri: &str) -> Option<String> {
        std::fs::read_to_string(file_path(uri)?).ok()
    }
    pub fn uris(&self) -> impl Iterator<Item = &str> {
        self.files.keys().map(String::as_str)
    }
    pub fn stats(&self) -> Stats {
        self.stats.clone()
    }

    /// The package phase for `root`, reused while every input it stamped is
    /// unchanged on disk (edits in open buffers of the root package do not
    /// touch it).
    fn setup_for(&mut self, root: &PkgRoot) -> std::rc::Rc<PkgSetup> {
        let key = (root.dir.clone(), root.tests);
        if let Some(s) = self.setups.get(&key) {
            if s.stamps.iter().all(|(k, v)| disk_stamp(k) == *v) {
                return s.clone();
            }
        }
        let s = std::rc::Rc::new(package_setup(root));
        self.setups.insert(key, s.clone());
        s
    }

    /// Check `uri` once: the checked program, its imports (missing ones
    /// as `None`), its disk inputs with the stamp each had when read, and
    /// its package.
    fn check_once(&mut self, uri: &str, text: &str) -> CheckOnce {
        let mut imports = BTreeMap::new();
        let mut disk = BTreeMap::new();
        let package = package_root(uri);
        let setup = package.as_ref().map(|p| self.setup_for(p));
        if let Some(s) = &setup {
            disk.extend(s.stamps.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        // Open `file:` buffers by canonical path, so a dependency's module is
        // found open whatever the spelling of its URI (Fable B4).
        let open_by_path: HashMap<std::path::PathBuf, String> = self
            .files
            .keys()
            .filter_map(|u| Some((std::path::Path::new(&file_path(u)?).canonicalize().ok()?, u.clone())))
            .collect();
        // The driver owns all AST node IDs for this compilation.
        let front = {
            let imports = std::cell::RefCell::new(&mut imports);
            let disk = std::cell::RefCell::new(&mut disk);
            let files = &self.files;
            // An open buffer, else the file on disk, whose stamp is kept
            // (a missing file is stamped missing).
            let read = |n: String| -> Option<(String, String)> {
                let text = match files.get(&n) {
                    Some(t) => t.clone(),
                    None => {
                        let p = file_path(&n)?;
                        match std::fs::read_to_string(&p) {
                            Ok(t) => {
                                disk.borrow_mut().insert(format!("f:{p}"), crate::sha256::sha256_hex(t.as_bytes()));
                                t
                            }
                            Err(_) => {
                                disk.borrow_mut().insert(format!("f:{p}"), "-".into());
                                return None;
                            }
                        }
                    }
                };
                Some((n, text))
            };
            match (&package, &setup) {
                // Package mode (Fable rc2 "LSP in package mode"): the
                // package's own modules by URI, dependencies from their
                // compiled `.kiface` templates, as `ker check` loads them.
                (Some(pkg), Some(setup)) => driver::load(uri, text, &|path| {
                    if path.first() == Some(&pkg.name) {
                        let target = resolve_import(files, uri, Some(pkg), path);
                        imports.borrow_mut().insert(path.to_vec(), target.clone());
                        return target.and_then(&read);
                    }
                    dep_module(files, &open_by_path, setup, path)
                }),
                _ => driver::load(uri, text, &|path| {
                    let target = resolve_uri(files, uri, path);
                    imports.borrow_mut().insert(path.to_vec(), target.clone());
                    target.and_then(&read)
                }),
            }
        };
        // The IDE never shows the frontend's own hole candidates (it runs
        // its own validated search), so skip computing them.
        let mut checked = holes::quietly(|| driver::check(front));
        // The batch `check` also reports `@tco` calls the backend cannot
        // turn into jumps (Fable F-H2).
        driver::check_tco_backend(&mut checked);
        let mut wide_deps = BTreeSet::new();
        if let (Some(pkg), Some(setup)) = (&package, &setup) {
            let entry = checked.entry;
            if let Some(e) = &setup.error {
                // Batch `ker check` stops at the package phase and reports
                // its one error, not what a missing dependency cascades
                // into (Fable B3); the module is still compiled above for
                // hover and definitions.
                let mut message = e.message.clone();
                if let Some(file) = &e.file {
                    message = format!("{message} ({file})");
                }
                checked.diagnostics.retain(|d| d.source != entry);
                checked.diagnostics.push(Diagnostic::error(e.code, entry, Span::new(0, 0), message));
            } else if let Some((diags, deps)) = package_wide(&self.files, &open_by_path, uri, pkg, setup) {
                // Whole-package checks (coherence across unrelated modules,
                // one `main`) are what batch reports for this file.
                checked.diagnostics.retain(|d| d.source != entry);
                checked.diagnostics.extend(diags.into_iter().map(|mut d| {
                    d.source = entry;
                    d
                }));
                wide_deps = deps;
            }
        }
        (checked, imports, disk, package, wide_deps)
    }

    fn recheck(&mut self, uri: &str) -> bool {
        let Some(text) = self.files.get(uri).cloned() else {
            return self.entries.remove(uri).is_some();
        };
        // v0.4-rc4b (Fable B2): every disk input is stamped as it was read,
        // before the check used it; if any changed while the check ran, its
        // result may mix old and new inputs, so check again (a few times;
        // past that the old stamps leave the entry stale for the next
        // refresh, never silently clean).
        let mut attempt = 0;
        let (checked, imports, disk, package, wide_deps) = loop {
            let r = self.check_once(uri, &text);
            attempt += 1;
            if attempt >= 4 || r.2.iter().all(|(k, v)| disk_stamp(k) == *v) {
                break r;
            }
        };
        let module = checked.resolved.entry_module();
        let m = &checked.resolved.modules[module];
        let source = checked.sources.get(checked.entry);
        let mut nodes = Nodes::default();
        nodes.source = source.text.clone();
        for item in &m.ast.items {
            nodes.item(item);
        }
        let mut symbols = Vec::new();
        let mut interface = Vec::new();
        for item in &m.ast.items {
            if let Some((kind, vis, selection_span)) = docgen::item_info(item) {
                let signature = docgen::item_signature(&checked, item, source, module);
                let doc = docgen::doc_text(&docgen::attached(source, &m.comments, item.span.start));
                if vis.is_pub() {
                    interface.push(signature.clone());
                    if let ItemKind::Fn(f) = &item.kind {
                        interface.push(crate::fmt::fn_signature(f));
                    }
                    // Public constants can be used in compile-time contracts.
                    if matches!(item.kind, ItemKind::Let(_)) {
                        interface.push(source.slice(item.span).into());
                    }
                }
                symbols.push(Symbol {
                    name: item.kind.name(),
                    kind: kind.into(),
                    signature,
                    span: item.span,
                    selection_span,
                    doc,
                });
            } else if matches!(&item.kind, ItemKind::Impl(_) | ItemKind::Use(_)) {
                // Impl selection, reexports and imports are part of the
                // interface: a private `use x::{T}` decides which `T` a pub
                // signature means, though both print as `T` (Fable F-B5).
                interface.push(source.slice(item.span).into());
            }
            // Type definitions of any visibility: a pub function can return
            // a private struct, and downstream code then uses its fields.
            if matches!(
                &item.kind,
                ItemKind::Type(_) | ItemKind::Struct(_) | ItemKind::Alias(_) | ItemKind::Effect(_) | ItemKind::Trait(_) | ItemKind::Row(_)
            ) {
                interface.push(format!("type:{}", source.slice(item.span)));
            }
        }
        // Do not reuse downstream diagnostics when a dependency becomes invalid.
        for d in checked.diagnostics.iter().filter(|d| d.is_error()) {
            interface.push(format!("error:{}:{}", d.code, d.message));
        }
        interface.sort();
        let mut encoded = Vec::new();
        for part in interface {
            encoded.extend_from_slice(&(part.len() as u64).to_le_bytes());
            encoded.extend_from_slice(part.as_bytes());
        }
        let fingerprints = Fingerprints {
            syntax: source.sha256_digest().into(),
            interface: crate::sha256::sha256_hex(&encoded),
        };
        let dependencies: BTreeSet<String> = checked
            .sources
            .files()
            .iter()
            .filter(|s| s.id != checked.entry && s.name != driver::PRELUDE_NAME)
            .map(|s| s.name.clone())
            .chain(wide_deps)
            .collect();
        // A module whose imports changed changes its dependents' dependency
        // sets too, so they must be rechecked to learn them (Astra A10).
        let changed = self.entries.get(uri).is_none_or(|old| {
            old.fingerprints.interface != fingerprints.interface || old.dependencies != dependencies
        });
        // A signature-only cutoff is sound for type/effect queries but not
        // for root diagnostics whose contract prover consumes imported
        // result intervals, O(1) checks, or termination facts. Conservatively
        // revisit those roots on dependency body edits too.
        let body_sensitive = checked
            .contracts
            .iter()
            .any(|report| report.source == checked.entry)
            || checked
                .obligations
                .sites
                .iter()
                .any(|site| checked.resolved.def(site.def).source == checked.entry)
            || m.ast.items.iter().any(|item| match &item.kind {
                ItemKind::Fn(f) => f.is_total,
                ItemKind::Impl(i) => i
                    .methods
                    .iter()
                    .any(|f| f.is_total || !f.contracts.is_empty()),
                ItemKind::Struct(s) => !s.invariants.is_empty(),
                ItemKind::Type(t) => !t.invariants.is_empty(),
                _ => false,
            });
        self.stats.cache_misses += 1;
        self.entries.insert(
            uri.into(),
            Entry {
                checked,
                checked_revision: self.stats.revision,
                nodes,
                symbols,
                fingerprints,
                imports,
                dependencies,
                body_sensitive,
                holes: Default::default(),
                disk,
                package,
            },
        );
        changed
    }

    /// Mark entries whose disk inputs changed since their check.
    /// v0.4-rc4b (Fable Highs `newfile` / `newmod` / `t32_mixfuzz`, Astra M8):
    /// also every import the check resolved, including the ones it could
    /// not find: a module created, deleted or re-created since (on disk or
    /// as a buffer) makes the entry stale even when nothing it read changed.
    fn rescan_disk(&mut self) {
        let mut stamps: HashMap<&str, String> = HashMap::new();
        let mut stale = Vec::new();
        for (uri, e) in &self.entries {
            let moved = e.imports.iter().any(|(path, old)| resolve_import(&self.files, uri, e.package.as_ref(), path) != *old);
            if moved || e.disk.iter().any(|(k, old)| stamps.entry(k).or_insert_with(|| disk_stamp(k)) != old) {
                stale.push(uri.clone());
            }
        }
        if !stale.is_empty() {
            self.stats.revision += 1;
            self.dirty.extend(stale);
        }
    }

    fn refresh(&mut self) {
        self.rescan_disk();
        let dirty = std::mem::take(&mut self.dirty);
        if dirty.is_empty() {
            return;
        }
        let mut changed = BTreeSet::new();
        for uri in &dirty {
            if self.recheck(uri) {
                changed.insert(uri.clone());
            }
        }
        // All cached roots that consumed a changed interface use the current
        // sources on recheck; transitive imports are recorded by the driver.
        // Propagate to a fixpoint: a recheck that changes a root's interface
        // or dependency set can invalidate the roots that import it (Astra
        // A10). Each root is rechecked at most once per refresh.
        let mut done = dirty.clone();
        loop {
            let downstream: Vec<_> = self
                .entries
                .iter()
                .filter(|(uri, entry)| {
                    !done.contains(*uri)
                        && (entry.dependencies.iter().any(|dep| {
                            changed.contains(dep) || (entry.body_sensitive && dirty.contains(dep))
                        }) || entry
                            .imports
                            .iter()
                            .any(|(path, old)| resolve_import(&self.files, uri, entry.package.as_ref(), path) != *old))
                })
                .map(|(uri, _)| uri.clone())
                .collect();
            if downstream.is_empty() {
                break;
            }
            for uri in downstream {
                done.insert(uri.clone());
                if self.recheck(&uri) {
                    changed.insert(uri);
                }
            }
        }
    }

    fn query(&mut self, uri: &str) -> Option<&Entry> {
        let start = Instant::now();
        let previous = self.entries.get(uri).map(|e| e.checked_revision);
        self.refresh();
        if previous.is_some() && previous == self.entries.get(uri).map(|e| e.checked_revision) {
            self.stats.cache_hits += 1;
        }
        self.stats.last_query_duration = start.elapsed();
        self.entries.get(uri)
    }

    pub fn diagnostics(&mut self, uri: &str) -> Vec<Diagnostic> {
        let Some(e) = self.query(uri) else {
            return vec![];
        };
        // The older frontend's hole hint may incorrectly suggest a single
        // edit before backtracking finds ambiguity. The IDE never publishes it.
        // A module that an import cycle loads a second time under its own
        // name reports there (`E_MODULE_CYCLE`, Fable F-H6): match by name.
        let entry_name = &e.checked.sources.get(e.checked.entry).name;
        let mut seen = std::collections::HashSet::new();
        e.checked
            .diagnostics
            .iter()
            .filter(|d| d.source == e.checked.entry || e.checked.sources.get(d.source).name == *entry_name)
            .filter(|d| seen.insert((d.code.clone(), d.span, d.message.clone())))
            .cloned()
            .map(|mut d| {
                if d.code == "H_HOLE" {
                    d.repairs.clear();
                    d.hint = None;
                }
                d
            })
            .collect()
    }

    pub fn fingerprints(&mut self, uri: &str) -> Option<Fingerprints> {
        Some(self.query(uri)?.fingerprints.clone())
    }
    pub fn checked(&mut self, uri: &str) -> Option<&Checked> {
        Some(&self.query(uri)?.checked)
    }
    pub fn symbols(&mut self, uri: &str) -> Vec<Symbol> {
        self.query(uri)
            .map(|e| e.symbols.clone())
            .unwrap_or_default()
    }

    pub fn format(&mut self, uri: &str) -> Result<String, Vec<Diagnostic>> {
        let Some(e) = self.query(uri) else {
            return Ok(String::new());
        };
        let m = &e.checked.resolved.modules[e.checked.resolved.entry_module()];
        // Formatter only permits a syntactically valid AST, not necessarily typed.
        crate::fmt::format_source(&e.checked.sources.get(m.source).text)
    }

    pub fn holes(&mut self, uri: &str) -> Vec<HoleCandidates> {
        let Some(e) = self.query(uri) else {
            return vec![];
        };
        let c = &e.checked;
        let spans: Vec<Span> = c.holes().iter().filter(|h| h.source == c.entry).map(|h| h.span).collect();
        if spans.iter().any(|s| !e.holes.borrow().contains_key(&(s.start, s.end))) {
            let mut cache = e.holes.borrow_mut();
            for h in holes::synthesize_all(c, &e.nodes) {
                cache.insert((h.span.start, h.span.end), h);
            }
        }
        let cache = e.holes.borrow();
        let out = spans.iter().filter_map(|s| cache.get(&(s.start, s.end)).cloned()).collect();
        drop(cache);
        self.guard_dependents(uri, out)
    }

    /// Drop fills that break an open file importing `uri` (Fable
    /// xcontract). A fill keeps `uri`'s signatures and effect rows, so only
    /// an importer whose checks read imported bodies (contracts,
    /// obligations, `total`, invariants; see `body_sensitive`) can change:
    /// each such open importer is re-checked with the filled text in place
    /// of `uri`'s buffer, and a fill adding any error there is not offered.
    fn guard_dependents(&mut self, uri: &str, mut reports: Vec<HoleCandidates>) -> Vec<HoleCandidates> {
        let Some(base) = self.files.get(uri).cloned() else {
            return reports;
        };
        let canon = |u: &str| file_path(u).and_then(|p| std::path::Path::new(&p).canonicalize().ok());
        let me = canon(uri);
        let errors = |c: &Checked| -> BTreeSet<(String, usize, usize)> {
            c.diagnostics
                .iter()
                .filter(|d| d.is_error() && d.source == c.entry)
                .map(|d| (d.code.clone(), d.span.start, d.span.end))
                .collect()
        };
        let dependents: Vec<(String, String, BTreeSet<(String, usize, usize)>)> = self
            .entries
            .iter()
            .filter(|(u, e)| {
                u.as_str() != uri
                    && e.body_sensitive
                    && e.dependencies.iter().any(|d| d == uri || (me.is_some() && canon(d) == me))
            })
            .filter_map(|(u, e)| Some((u.clone(), self.files.get(u)?.clone(), errors(&e.checked))))
            .collect();
        if dependents.is_empty() || reports.iter().all(|r| r.candidates.is_empty()) {
            return reports;
        }
        let digest = crate::sha256::sha256_hex(base.as_bytes());
        for r in &mut reports {
            let (Some(before), Some(after)) = (base.get(..r.span.start), base.get(r.span.end..)) else {
                continue;
            };
            let mut verdicts = BTreeMap::new();
            for cand in &r.candidates {
                self.files.insert(uri.into(), format!("{before}{}{after}", cand.expr));
                let ok = dependents.iter().all(|(du, dt, old)| {
                    let (c, ..) = holes::quietly(|| self.check_once(du, dt));
                    errors(&c).is_subset(old)
                });
                verdicts.insert(cand.expr.clone(), ok);
            }
            self.files.insert(uri.into(), base.clone());
            holes::retain(r, &digest, |e| verdicts.get(e).copied().unwrap_or(false));
        }
        reports
    }

    /// The holes intersecting the byte range `lo..=hi`, synthesizing and
    /// validating only those not yet cached (Astra M11).
    pub fn holes_in(&mut self, uri: &str, lo: usize, hi: usize) -> Vec<HoleCandidates> {
        let Some(e) = self.query(uri) else {
            return vec![];
        };
        let c = &e.checked;
        let spans: Vec<Span> = c
            .holes()
            .iter()
            .filter(|h| h.source == c.entry && h.span.end >= lo && h.span.start <= hi)
            .map(|h| h.span)
            .collect();
        let missing: Vec<&crate::diag::HoleGoal> = c
            .holes()
            .iter()
            .filter(|h| spans.contains(&h.span) && !e.holes.borrow().contains_key(&(h.span.start, h.span.end)))
            .collect();
        if !missing.is_empty() {
            let mut cache = e.holes.borrow_mut();
            for h in holes::synthesize_these(c, &e.nodes, &missing) {
                cache.insert((h.span.start, h.span.end), h);
            }
        }
        let cache = e.holes.borrow();
        let out = spans.iter().filter_map(|s| cache.get(&(s.start, s.end)).cloned()).collect();
        drop(cache);
        self.guard_dependents(uri, out)
    }

    pub fn hover(&mut self, uri: &str, line: usize, col: usize) -> Option<Hover> {
        let e = self.query(uri)?;
        let file = e.checked.sources.get(e.checked.entry);
        let offset = byte_offset(&file.text, line, col)?;
        if let Some(s) = e
            .symbols
            .iter()
            .find(|s| contains(s.selection_span, offset))
        {
            return Some(Hover {
                span: s.selection_span,
                signature: s.signature.clone(),
                doc: s.doc.clone(),
            });
        }
        let n = e.nodes.at(offset)?;
        let c = &e.checked;
        let signature = c
            .typed
            .expr_types
            .get(&n.id)
            .or_else(|| c.typed.binder_types.get(&n.id))
            .or_else(|| c.typed.pat_types.get(&n.id))
            .map(|ty| TyPrinter::new(&c.resolved, &c.typed.subst).ty(ty))?;
        let target = target_for(e, n.id);
        let span = n.span;
        let mut doc = String::new();
        let mut signature = signature;
        if let Some(Target::Named {
            uri,
            name,
            fallback,
            ..
        }) = target
        {
            if let Some(s) = self
                .entries
                .get(&uri)
                .and_then(|e| e.symbols.iter().find(|s| s.name == name))
            {
                doc = s.doc.clone();
                if s.kind == "fn" {
                    signature = format!("{}\n// inferred here: {}", s.signature, signature);
                }
            } else if let Some(dep) = self.entries.get(&uri) {
                let source = dep.checked.sources.get(dep.checked.entry);
                let m = &dep.checked.resolved.modules[dep.checked.resolved.entry_module()];
                doc = docgen::doc_text(&docgen::attached(source, &m.comments, fallback.start));
            }
        }
        Some(Hover {
            span,
            signature,
            doc,
        })
    }

    pub fn goto_definition(&mut self, uri: &str, line: usize, col: usize) -> Option<Location> {
        let e = self.query(uri)?;
        let file = e.checked.sources.get(e.checked.entry);
        let offset = byte_offset(&file.text, line, col)?;
        if let Some(s) = e
            .symbols
            .iter()
            .find(|s| contains(s.selection_span, offset))
        {
            return Some(Location {
                uri: uri.into(),
                span: s.selection_span,
            });
        }
        let target = target_for(e, e.nodes.at(offset)?.id)?;
        match target {
            Target::Local(span) => Some(Location {
                uri: uri.into(),
                span,
            }),
            Target::Named {
                uri,
                name,
                member,
                fallback,
            } => {
                // A dependency body edit can move declarations without
                // invalidating its callers. Resolve the location against the
                // dependency's current AST, not the cached old source.
                let span = self
                    .entries
                    .get(&uri)
                    .and_then(|e| {
                        if let Some(member) = &member {
                            member_span(&e.checked, &name, member)
                        } else {
                            e.symbols
                                .iter()
                                .find(|s| s.name == name)
                                .map(|s| s.selection_span)
                        }
                    })
                    .unwrap_or(fallback);
                Some(Location { uri, span })
            }
        }
    }

    pub fn completions(
        &mut self,
        uri: &str,
        line: usize,
        col: usize,
        prefix: &str,
    ) -> Vec<Completion> {
        let Some(e) = self.query(uri) else {
            return vec![];
        };
        let c = &e.checked;
        let file = c.sources.get(c.entry);
        let Some(offset) = byte_offset(&file.text, line, col) else {
            return vec![];
        };
        if let Some(hole) = c
            .holes()
            .iter()
            .find(|h| h.source == c.entry && h.span.start <= offset && offset <= h.span.end)
        {
            let report = holes::synthesize(c, &e.nodes, hole);
            return self
                .guard_dependents(uri, vec![report])
                .into_iter()
                .flat_map(|r| r.candidates)
                .map(|h| Completion {
                    label: h.expr,
                    detail: h.ty,
                })
                .collect();
        }
        let mut values = BTreeMap::new();
        for (label, v) in visible_values(c) {
            if let Some(scheme) = c.typed.scheme_of(v) {
                values.insert(
                    label,
                    TyPrinter::new(&c.resolved, &c.typed.subst)
                        .with_gen_names(scheme.names.clone())
                        .ty(&scheme.ty),
                );
            }
        }
        let scope = &c.resolved.scopes[c.resolved.entry_module()];
        for label in scope
            .types
            .keys()
            .chain(scope.effects.keys())
            .chain(scope.traits.keys())
            .chain(scope.modules.keys())
        {
            values
                .entry(label.clone())
                .or_insert_with(|| "type or module".into());
        }
        for b in e.nodes.locals(offset) {
            if let Some(ty) = c.typed.binder_types.get(&b.id) {
                values.insert(
                    b.name.clone(),
                    TyPrinter::new(&c.resolved, &c.typed.subst).ty(ty),
                );
            }
        }
        values
            .into_iter()
            .filter(|(label, _)| label.starts_with(prefix))
            .map(|(label, detail)| Completion { label, detail })
            .collect()
    }
}

/// LSP positions count UTF-16 code units, not UTF-8 bytes or Unicode scalars.
/// Reject positions in the middle of a surrogate pair.
pub fn byte_offset(text: &str, line: usize, col: usize) -> Option<usize> {
    let mut start = 0;
    for _ in 0..line {
        start += text.get(start..)?.find('\n')? + 1;
    }
    let rest = &text[start..];
    let row = rest
        .split('\n')
        .next()?
        .strip_suffix('\r')
        .unwrap_or_else(|| rest.split('\n').next().unwrap());
    let mut units = 0;
    for (i, ch) in row.char_indices() {
        if units == col {
            return Some(start + i);
        }
        units += ch.len_utf16();
        if units > col {
            return None;
        }
    }
    (units == col).then_some(start + row.len())
}

pub fn position(text: &str, offset: usize) -> (usize, usize) {
    let mut offset = offset.min(text.len());
    while !text.is_char_boundary(offset) {
        offset -= 1;
    }
    let before = &text[..offset];
    let line = before.bytes().filter(|b| *b == b'\n').count();
    let col = before
        .rsplit('\n')
        .next()
        .unwrap_or("")
        .encode_utf16()
        .count();
    (line, col)
}

fn contains(span: Span, offset: usize) -> bool {
    span.start <= offset && offset < span.end
}

pub(crate) fn visible_values(c: &Checked) -> BTreeMap<String, ValueRef> {
    let r = &c.resolved;
    let scope = &r.scopes[r.entry_module()];
    let mut values: BTreeMap<_, _> = scope.values.iter().map(|(n, v)| (n.clone(), *v)).collect();
    for (qual, modu) in &scope.modules {
        let s = match modu {
            ModRef::Module(i) => &r.exports[*i],
            ModRef::StdSub(i) => &r.std_subs[*i as usize].1,
        };
        for (name, v) in &s.values {
            values.insert(format!("{qual}::{name}"), *v);
        }
        for (effect, e) in &s.effects {
            for o in &r.effect(*e).ops {
                values.insert(
                    format!("{qual}::{effect}::{}", r.op(*o).name),
                    ValueRef::Op(*o),
                );
            }
        }
    }
    for (name, e) in &scope.effects {
        for o in &r.effect(*e).ops {
            values.insert(format!("{name}::{}", r.op(*o).name), ValueRef::Op(*o));
        }
    }
    values
}

pub(crate) fn scheme(c: &Checked, v: ValueRef) -> Option<Scheme> {
    c.typed.scheme_of(v).cloned().or_else(|| match v {
        ValueRef::Def(d) => c.typed.def_types.get(&d).cloned().map(Scheme::mono),
        _ => None,
    })
}

enum Target {
    Local(Span),
    Named {
        uri: String,
        name: String,
        member: Option<String>,
        fallback: Span,
    },
}

fn target_for(e: &Entry, id: NodeId) -> Option<Target> {
    let c = &e.checked;
    let r = &c.resolved;
    let def = |d: crate::resolve::DefId, member: Option<String>, fallback: Option<Span>| {
        let d = r.def(d);
        let f = c.sources.get(d.source);
        let item = r.item(d.id);
        Some(Target::Named {
            uri: f.name.clone(),
            name: item.kind.name(),
            member,
            fallback: fallback
                .or_else(|| docgen::item_info(item).map(|(_, _, s)| s))
                .unwrap_or(d.span),
        })
    };
    if let Some(binder) = e.nodes.binders.get(&id) {
        return Some(Target::Local(binder.span));
    }
    match r.res.get(&id)? {
        Res::Local(id) => e.nodes.binders.get(&id.0).map(|b| Target::Local(b.span)),
        Res::Value(ValueRef::Def(d)) => def(*d, None, None),
        Res::Value(ValueRef::Ctor(c)) => {
            let ct = r.ctor(*c);
            def(r.ty(ct.type_id).def?, Some(ct.name.clone()), Some(ct.span))
        }
        Res::Value(ValueRef::Op(o)) => {
            let op = r.op(*o);
            def(
                r.effect(op.effect).def?,
                Some(op.name.clone()),
                Some(op.sig.span),
            )
        }
        Res::Value(ValueRef::Method(t, i)) => {
            let tr = r.trait_(*t);
            let sig = &tr.methods[*i as usize];
            def(tr.def?, Some(sig.name.clone()), Some(sig.span))
        }
        Res::Value(ValueRef::Builtin(_)) => None,
    }
}

fn member_span(c: &Checked, name: &str, member: &str) -> Option<Span> {
    let m = c.resolved.entry_module();
    for it in &c.resolved.modules[m].ast.items {
        if it.kind.name() != name {
            continue;
        }
        return match &it.kind {
            ItemKind::Type(t) => t.variants.iter().find(|v| v.name == member).map(|v| v.span),
            ItemKind::Struct(s) => Some(s.name_span),
            ItemKind::Effect(e) => e.ops.iter().find(|o| o.name == member).map(|o| o.span),
            ItemKind::Trait(t) => t.methods.iter().find(|o| o.name == member).map(|o| o.span),
            _ => None,
        };
    }
    None
}

#[derive(Clone, Debug)]
pub(crate) struct Node {
    pub id: NodeId,
    pub span: Span,
}
#[derive(Clone, Debug)]
pub(crate) struct Binder {
    pub id: NodeId,
    pub name: String,
    pub span: Span,
    scope: Span,
}
#[derive(Default)]
pub(crate) struct Nodes {
    pub nodes: Vec<Node>,
    pub binders: HashMap<NodeId, Binder>,
    source: String,
}

impl Nodes {
    fn at(&self, offset: usize) -> Option<&Node> {
        self.nodes
            .iter()
            .filter(|n| contains(n.span, offset))
            .min_by_key(|n| n.span.len())
    }
    pub(crate) fn locals(&self, offset: usize) -> Vec<&Binder> {
        let mut out: Vec<_> = self
            .binders
            .values()
            .filter(|b| contains(b.scope, offset))
            .collect();
        // Outer scopes first; later bindings shadow earlier ones.
        out.sort_by_key(|b| (std::cmp::Reverse(b.scope.len()), b.span.start, b.id));
        out
    }
    fn node(&mut self, id: NodeId, span: Span) {
        self.nodes.push(Node { id, span });
    }
    fn binder(&mut self, id: NodeId, name: &str, span: Span, scope: Span) {
        self.node(id, span);
        self.binders.insert(
            id,
            Binder {
                id,
                name: name.into(),
                span,
                scope,
            },
        );
    }
    fn name_span(&self, span: Span, name: &str) -> Span {
        let Some(src) = self.source.get(span.start..span.end) else {
            return span;
        };
        crate::lexer::lex(src, crate::span::SourceId(0))
            .tokens
            .into_iter()
            .find_map(|t| {
                if matches!(t.tok, crate::lexer::Tok::Lower(ref n) if n == name) {
                    Some(Span::new(
                        span.start + t.span.start,
                        span.start + t.span.end,
                    ))
                } else {
                    None
                }
            })
            .unwrap_or(span)
    }
    fn pat(&mut self, p: &Pat, scope: Span) {
        match &p.kind {
            PatKind::Var(n) => self.binder(p.id, n, p.span, scope),
            PatKind::As(n, sub) => {
                self.binder(p.id, n, self.name_span(p.span, n), scope);
                self.pat(sub, scope);
            }
            PatKind::Ctor(_, ps) | PatKind::Tuple(ps) => {
                self.node(p.id, p.span);
                for p in ps {
                    self.pat(p, scope);
                }
            }
            PatKind::Record(fs, _) | PatKind::Struct(_, fs, _) => {
                self.node(p.id, p.span);
                for (n, sub, id) in fs {
                    if let Some(sub) = sub {
                        self.pat(sub, scope);
                    } else {
                        self.binder(*id, n, self.name_span(p.span, n), scope);
                    }
                }
            }
            _ => self.node(p.id, p.span),
        }
    }
    fn params(&mut self, params: &[Param], scope: Span) {
        for p in params {
            if let Some(pat) = &p.pat {
                self.pat(pat, scope);
            } else {
                self.binder(
                    p.id,
                    &p.name,
                    Span::new(p.span.start, p.span.start + p.name.len()),
                    scope,
                );
            }
        }
    }
    fn function(&mut self, f: &FnDecl) {
        self.params(&f.params, f.span);
        for k in &f.contracts {
            self.expr(&k.expr);
        }
        self.block(&f.body);
    }
    pub(crate) fn item(&mut self, item: &Item) {
        match &item.kind {
            ItemKind::Fn(f) => self.function(f),
            ItemKind::Let(l) => self.expr(&l.value),
            ItemKind::Test(t) => self.block(&t.body),
            ItemKind::Prop(p) => {
                self.params(&p.params, p.body.span);
                self.block(&p.body);
            }
            ItemKind::Impl(i) => {
                for f in &i.methods {
                    self.function(f);
                }
            }
            ItemKind::Type(t) => {
                for i in &t.invariants {
                    self.expr(&i.expr);
                }
            }
            ItemKind::Struct(s) => {
                for i in &s.invariants {
                    self.expr(&i.expr);
                }
            }
            ItemKind::Trait(t) => {
                for m in &t.methods {
                    if let Some(b) = &m.default_body {
                        self.block(b);
                    }
                }
            }
            _ => {}
        }
    }
    fn block(&mut self, b: &Block) {
        for stmt in &b.stmts {
            let scope = Span::new(stmt.span().end, b.span.end);
            match stmt {
                Stmt::Let { pat, value, .. } => {
                    self.expr(value);
                    self.pat(pat, scope);
                }
                Stmt::Var {
                    id,
                    name,
                    name_span,
                    value,
                    ..
                } => {
                    self.expr(value);
                    self.binder(*id, name, *name_span, scope);
                }
                Stmt::With { pat, expr, .. } => {
                    self.expr(expr);
                    if let Some(p) = pat {
                        self.pat(p, scope);
                    }
                }
                Stmt::Fn(f) => {
                    self.binder(
                        f.id,
                        &f.name,
                        f.name_span,
                        Span::new(f.span.start, b.span.end),
                    );
                    self.function(f);
                }
                Stmt::Expr(e) => self.expr(e),
                Stmt::Assign { target, value, .. } => {
                    self.node(target.id, target.name_span);
                    for s in &target.segs {
                        if let PlaceSeg::Index(e) = s {
                            self.expr(e);
                        }
                    }
                    self.expr(value);
                }
            }
        }
        if let Some(e) = &b.tail {
            self.expr(e);
        }
    }
    fn expr(&mut self, e: &Expr) {
        self.node(e.id, e.span);
        use ExprKind::*;
        match &e.kind {
            Call(f, args) => {
                self.expr(f);
                for a in args {
                    self.expr(a);
                }
            }
            Field(a, ..) | Unary(_, a) | Ascribe(a, _) | Assert(a) | Try(a) => self.expr(a),
            Index(a, b) | Binary(_, a, b) => {
                self.expr(a);
                self.expr(b);
            }
            Lambda(ps, b) => {
                self.params(ps, b.span);
                self.block(b);
            }
            If(a, b, c) => {
                self.expr(a);
                self.block(b);
                if let Some(c) = c {
                    self.expr(c);
                }
            }
            Match(a, arms) => {
                self.expr(a);
                for arm in arms {
                    self.pat(&arm.pat, arm.span);
                    if let Some(g) = &arm.guard {
                        self.expr(g);
                    }
                    self.expr(&arm.body);
                }
            }
            Handle(a, h) => {
                self.expr(a);
                if let Some((id, name, span)) = &h.as_name {
                    self.binder(*id, name, *span, a.span);
                }
                if let Some((_, _, init)) = &h.state {
                    self.expr(init);
                }
                if let Some((p, b)) = &h.ret {
                    self.pat(p, b.span);
                    self.expr(b);
                }
                for clause in &h.clauses {
                    for p in &clause.params {
                        self.pat(p, clause.span);
                    }
                    if let Some((_, name, init)) = &h.state {
                        let state_span =
                            self.name_span(Span::new(a.span.end, init.span.start), name);
                        self.binder(clause.state_id, name, state_span, clause.body.span);
                    }
                    self.expr(&clause.body);
                }
                if let Some(f) = &h.finally {
                    self.expr(&f.body);
                }
            }
            Block(b) => self.block(b),
            Record(fs) => {
                for f in fs {
                    self.expr(&f.value);
                }
            }
            RecordUpdate(base, fs) => {
                self.expr(base);
                for f in fs {
                    self.expr(&f.value);
                }
            }
            StructLit { base, fields, .. } => {
                if let Some(b) = base {
                    self.expr(b);
                }
                for f in fields {
                    self.expr(&f.value);
                }
            }
            Array(es) | Tuple(es) | Resume(es) => {
                for e in es {
                    self.expr(e);
                }
            }
            Interp(ps) => {
                for p in ps {
                    if let InterpPart::Expr { expr, .. } = p {
                        self.expr(expr);
                    }
                }
            }
            For { pat, iter, body } => {
                self.expr(iter);
                self.pat(pat, body.span);
                self.block(body);
            }
            While { cond, body } => {
                self.expr(cond);
                self.block(body);
            }
            Return(Some(a)) => self.expr(a),
            Dict(es) => {
                for (a, b) in es {
                    self.expr(a);
                    self.expr(b);
                }
            }
            _ => {}
        }
    }
}
