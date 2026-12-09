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
}

impl PkgRoot {
    /// The URI of the package's own module `path` (`use name::a::b`).
    fn module_uri(&self, path: &[String]) -> Option<String> {
        if path.first()? != &self.name {
            return None;
        }
        let rel = if path.len() == 1 { "src/lib.ker".to_string() } else { format!("src/{}.ker", path[1..].join("/")) };
        Some(format!("{}/{}", self.uri_prefix, rel))
    }
}

/// The content stamp of a disk input key (see [`Entry::disk`]).
fn disk_stamp(key: &str) -> String {
    if let Some(p) = key.strip_prefix("f:") {
        return std::fs::read(p).map(|b| crate::sha256::sha256_hex(&b)).unwrap_or_else(|_| "-".into());
    }
    if let Some(d) = key.strip_prefix("t:") {
        return crate::pkg::lock::compute_tree_digest(std::path::Path::new(d)).unwrap_or_else(|_| "-".into());
    }
    String::new()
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
    Some(PkgRoot { dir: dir.to_path_buf(), uri_prefix: prefix.to_string(), name })
}

/// Dependencies of a package-mode document: each dependency compiled to
/// its `.kiface` as `ker check` does, the root's `ker.caps` enforced, and
/// failures kept as diagnostics rather than aborting the check.
struct PkgSetup {
    deps: BTreeMap<String, crate::pkg::kiface::Kiface>,
    errors: Vec<crate::pkg::PkgError>,
    inputs: Vec<String>,
}

fn package_setup(root: &PkgRoot) -> PkgSetup {
    use crate::pkg::kiface::BuildCoordinator;
    use crate::pkg::{caps, lock};
    let mut out = PkgSetup { deps: BTreeMap::new(), errors: vec![], inputs: vec![] };
    for f in [crate::pkg::manifest::MANIFEST_FILE, caps::CAPS_FILE, lock::LOCK_FILE] {
        out.inputs.push(format!("f:{}", root.dir.join(f).display()));
    }
    let graph = match lock::resolve_workspace(&root.dir, &lock::ResolveOptions::default()) {
        Ok(g) => g,
        Err(e) => {
            out.errors.push(e);
            return out;
        }
    };
    let rootp = &graph.packages[&graph.root];
    if rootp.dir.join(lock::LOCK_FILE).is_file() {
        if let Err(e) = lock::Lockfile::load(&rootp.dir).and_then(|l| graph.verify_against_lock(&l)) {
            out.errors.push(e);
        }
    }
    let target = std::env::var("KER_TARGET_DIR")
        .ok()
        .filter(|t| !t.is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| root.dir.join("target"));
    let mut coord = BuildCoordinator::new(&target);
    let mut built = BTreeMap::new();
    for name in graph.order.iter().filter(|n| **n != graph.root) {
        out.inputs.push(format!("t:{}", graph.packages[name].dir.display()));
        let deps = BuildCoordinator::deps_ifaces(&graph, name, &built);
        match coord.compile_package_if_stale(&graph, name, &deps) {
            Ok(b) => {
                built.insert(name.clone(), b.kiface);
            }
            Err(e) => out.errors.push(e),
        }
    }
    let grants = if rootp.dir.join(caps::CAPS_FILE).is_file() { caps::CapsFile::load(&rootp.dir) } else { Ok(caps::CapsFile::default()) };
    match grants {
        Ok(grants) => {
            for name in graph.transitive_deps(&graph.root) {
                let (Some(k), Some(p)) = (built.get(&name), graph.packages.get(&name)) else { continue };
                let required = k.required_capabilities();
                if !required.is_empty() {
                    if let Err(e) = grants.check_required(&name, &p.digest, &required) {
                        out.errors.push(e);
                    }
                }
            }
        }
        Err(e) => out.errors.push(e),
    }
    out.deps = BuildCoordinator::deps_ifaces(&graph, &graph.root, &built);
    out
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

    fn recheck(&mut self, uri: &str) -> bool {
        let Some(text) = self.files.get(uri) else {
            return self.entries.remove(uri).is_some();
        };
        let mut imports = BTreeMap::new();
        let mut disk = BTreeMap::new();
        let package = package_root(uri);
        let setup = package.as_ref().map(package_setup);
        // The driver owns all AST node IDs for this compilation.
        let front = {
            let imports = std::cell::RefCell::new(&mut imports);
            let disk = std::cell::RefCell::new(&mut disk);
            let files = &self.files;
            // An open buffer, else the file on disk, whose stamp is kept.
            let read = |n: String| -> Option<(String, String)> {
                let text = match files.get(&n) {
                    Some(t) => t.clone(),
                    None => {
                        let p = file_path(&n)?;
                        let t = std::fs::read_to_string(&p).ok()?;
                        disk.borrow_mut().insert(format!("f:{p}"), crate::sha256::sha256_hex(t.as_bytes()));
                        t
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
                    let k = setup.deps.get(path.first()?)?;
                    let module = path.join("::");
                    let t = k.template(&module)?;
                    Some((format!("kiface:{}/{}", k.pkg_id, module), t.source.clone()))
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
        if let Some(setup) = setup {
            for e in &setup.errors {
                let mut message = e.message.clone();
                if let Some(file) = &e.file {
                    message = format!("{message} ({file})");
                }
                checked.diagnostics.push(Diagnostic::error(e.code, checked.entry, Span::new(0, 0), message));
            }
            for key in setup.inputs {
                let stamp = disk_stamp(&key);
                disk.insert(key, stamp);
            }
        }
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
    fn rescan_disk(&mut self) {
        let mut stamps: HashMap<&str, String> = HashMap::new();
        let mut stale = Vec::new();
        for (uri, e) in &self.entries {
            if e.disk.iter().any(|(k, old)| stamps.entry(k).or_insert_with(|| disk_stamp(k)) != old) {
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
        spans.iter().filter_map(|s| cache.get(&(s.start, s.end)).cloned()).collect()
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
        spans.iter().filter_map(|s| cache.get(&(s.start, s.end)).cloned()).collect()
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
            return holes::synthesize(c, &e.nodes, hole)
                .candidates
                .into_iter()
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
