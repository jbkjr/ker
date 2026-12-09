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
    /// Inputs this check read, with the stamp each had (see
    /// [`input_stamp`]). A changed stamp invalidates the entry (Fable N6).
    disk: BTreeMap<String, String>,
    /// The package (`ker.toml`) the document belongs to, if any.
    package: Option<PkgRoot>,
    /// Its workspace's package directories: an edit to any buffer under
    /// them can change its package phase.
    pkg_dirs: Vec<std::path::PathBuf>,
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

/// The content stamp of an input key (see [`Entry::disk`]) over the open
/// buffers `overlay` (by canonical path): `f:<path>` the SHA-256 of the
/// buffer or file a read sees now (`-` when missing; Fable rc5 B3: a
/// buffer read is stamped too, so saving, reverting or closing it is seen),
/// `l:<dir>` the list of files on disk in the package tree at `dir` (each
/// file's content is an `f:` key of its own).
fn input_stamp(key: &str, overlay: &HashMap<std::path::PathBuf, String>) -> String {
    if let Some(p) = key.strip_prefix("f:") {
        return crate::pkg::input_stamp(std::path::Path::new(p), overlay);
    }
    if let Some(d) = key.strip_prefix("l:") {
        // The disk alone: no editor overlay applies here.
        let (files, _) = crate::pkg::with_inputs(HashMap::new(), || crate::pkg::lock::tree_files(std::path::Path::new(d)));
        return files.map(|f| crate::sha256::sha256_hex(f.join("\n").as_bytes())).unwrap_or_else(|_| "-".into());
    }
    String::new()
}

/// The configuration files of a package (`ker.toml`, `ker.caps`, `ker.lock`,
/// `trust.ker`): open as buffers they feed the package phase, but they are
/// not Ker modules and get no diagnostics of their own (Fable rc4 `u19`).
fn is_config_uri(uri: &str) -> bool {
    use crate::pkg::{caps, lock, manifest};
    let name = uri.rsplit('/').next().unwrap_or(uri);
    [manifest::MANIFEST_FILE, caps::CAPS_FILE, caps::TRUST_FILE, lock::LOCK_FILE].contains(&name)
}

/// The package a `file:` document belongs to: the nearest enclosing
/// directory with a `ker.toml`, when the document lies under its `src/`
/// or `tests/`. A manifest that does not parse still makes the directory a
/// package (its name is then empty), so the package phase reports the
/// syntax error as batch does (Astra rc4 M9). Manifests are read through
/// the package reader, so under [`crate::pkg::with_inputs`] an open
/// `ker.toml` buffer decides, as it does for the package phase (Fable rc5
/// B3).
fn package_root(uri: &str) -> Option<PkgRoot> {
    let local = file_path(uri)?;
    let path = std::path::Path::new(&local);
    let mut depth = 1;
    let mut top = std::ffi::OsString::new();
    let mut dir = path.parent()?;
    while !crate::pkg::input_is_file(&dir.join(crate::pkg::manifest::MANIFEST_FILE)) {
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
    let text = crate::pkg::read_text(&dir.join(crate::pkg::manifest::MANIFEST_FILE), "E_IO").ok()?;
    let name = crate::pkg::manifest::parse_manifest(&text).map(|m| m.name).unwrap_or_default();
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
    /// The root package as batch checks it (when the phase passed).
    checked: Option<Checked>,
    /// The workspace's package directories (canonical): an edit to any
    /// buffer under one can change the phase.
    dirs: Vec<std::path::PathBuf>,
    /// The disk inputs: every file the phase read, stamped with the content
    /// it read (Fable B3), and each package's list of files.
    stamps: BTreeMap<String, String>,
    /// The digest of the open buffers it ran with.
    overlay: String,
}

/// The `file:` URI spelling of a path segment: every byte but the
/// unreserved ones percent-encoded (the inverse of [`file_path`]).
fn uri_segment(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-._~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// The URI of `dir` spelled from `base_uri`, the URI of `base` (both
/// directories): `../lib` from `file:///w/app` is `file:///w/lib`, keeping
/// the client's spelling of the common ancestor and encoding the rest
/// (`my lib` is `my%20lib`; Fable B6 / Astra E).
fn dir_uri(base_uri: &str, base: &std::path::Path, dir: &std::path::Path) -> String {
    let segments = |cs: &[std::path::Component]| cs.iter().filter(|c| matches!(c, std::path::Component::Normal(_))).map(|c| format!("/{}", uri_segment(&c.as_os_str().to_string_lossy()))).collect::<String>();
    let fallback = || format!("file://{}", segments(&dir.components().collect::<Vec<_>>()));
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
    uri + &segments(&dc[common..])
}

/// The digest of the open buffers a package phase runs with.
fn overlay_digest(overlay: &HashMap<std::path::PathBuf, String>) -> String {
    let mut parts: Vec<String> = overlay.iter().map(|(p, t)| format!("{}={}", p.display(), crate::sha256::sha256_hex(t.as_bytes()))).collect();
    parts.sort();
    crate::sha256::sha256_hex(parts.join("\n").as_bytes())
}

/// The package phase over the open buffers `overlay` (by canonical path),
/// as batch would run it on a mirror with every buffer saved (Fable B4/B5:
/// root and dependency buffers, new unsaved modules, config files). Every
/// file it reads goes through the one package reader, which stamps the
/// content read; if a stamp no longer matches the disk afterwards the
/// phase raced an edit (A→B→A included) and runs once more, and a result
/// still mixed keeps the stamps that make it stale (Fable B3).
fn package_setup(root: &PkgRoot, overlay: &HashMap<std::path::PathBuf, String>, digest: String) -> PkgSetup {
    let listing = format!("l:{}", root.dir.display());
    let listed = input_stamp(&listing, overlay);
    let mut retried = false;
    loop {
        let (mut s, read) = crate::pkg::with_inputs(overlay.clone(), || package_phase(root));
        let read: Vec<(String, String)> = read.into_iter().map(|(p, h)| (format!("f:{}", p.display()), h)).collect();
        if retried || read.iter().all(|(k, h)| input_stamp(k, overlay) == *h) {
            s.stamps.extend(read);
            s.stamps.insert(listing, listed);
            s.overlay = digest;
            return s;
        }
        retried = true;
    }
}

/// v0.4-rc4b (Fable B3): the package phase through the very function batch
/// `ker check` runs, [`BuildCoordinator::check_root`] (workspace
/// resolution, `ker.lock`, every dependency compiled to its `.kiface`,
/// `ker.caps` grants and their lock pins, `trust.ker`, the whole root
/// package), so the LSP reports exactly what batch reports. When the phase
/// fails, the dependencies that do compile are still loaded, so the
/// document's own check stays useful for hover and definitions.
fn package_phase(root: &PkgRoot) -> PkgSetup {
    use crate::pkg::kiface::{BuildCoordinator, CheckMode};
    use crate::pkg::lock;
    let opts = lock::ResolveOptions { include_dev: root.tests, ..Default::default() };
    let target = std::env::var("KER_TARGET_DIR")
        .ok()
        .filter(|t| !t.is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| root.dir.join("target"));
    let mut coord = BuildCoordinator::new(&target);
    coord.resolve = opts.clone();
    coord.root_mode = CheckMode { include_tests: root.tests, ..Default::default() };
    let mut out = PkgSetup { deps: BTreeMap::new(), dep_uris: BTreeMap::new(), error: None, checked: None, dirs: Vec::new(), stamps: BTreeMap::new(), overlay: String::new() };
    let graph = match coord.check_root(&root.dir) {
        Ok((wb, mut c, _)) => {
            driver::check_tco_backend(&mut c);
            out.checked = Some(c);
            let built: BTreeMap<String, crate::pkg::kiface::Kiface> = wb.builds.iter().map(|b| (b.name.clone(), b.kiface.clone())).collect();
            out.deps = BuildCoordinator::deps_ifaces(&wb.graph, &wb.graph.root, &built);
            Some(wb.graph)
        }
        Err(e) => {
            out.error = Some(e);
            // Best effort: load what compiles.
            lock::resolve_workspace(&root.dir, &opts).ok().map(|g| {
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
    out.dirs.extend(root.dir.canonicalize().ok());
    if let Some(g) = graph {
        for (name, p) in &g.packages {
            if *name != g.root {
                out.dep_uris.insert(name.clone(), dir_uri(&root.uri_prefix, &root.dir, &p.dir));
                let listing = format!("l:{}", p.dir.display());
                out.stamps.insert(listing.clone(), input_stamp(&listing, &HashMap::new()));
                out.dirs.extend(p.dir.canonicalize().ok());
            }
        }
    }
    out
}

/// What batch reports for the package module at `uri`: the package phase's
/// one error, else the root check's diagnostics of that file. `None` when
/// `uri` is not one of the package's modules.
fn package_diagnostics(uri: &str, pkg: &PkgRoot, setup: &PkgSetup) -> Option<Vec<Diagnostic>> {
    if let Some(e) = &setup.error {
        let message = match &e.file {
            Some(file) => format!("{} ({file})", e.message),
            None => e.message.clone(),
        };
        return Some(vec![Diagnostic::error(e.code, crate::span::SourceId(0), Span::new(0, 0), message)]);
    }
    let c = setup.checked.as_ref()?;
    let rel = std::path::Path::new(&file_path(uri)?).strip_prefix(&pkg.dir).ok()?.components().map(|c| c.as_os_str().to_string_lossy().to_string()).collect::<Vec<_>>().join("/");
    let name = format!("pkg:{}/{}", pkg.name, rel);
    let source = c.sources.files().iter().find(|f| f.name == name)?.id;
    let mut seen = std::collections::HashSet::new();
    Some(c.diagnostics.iter().filter(|d| d.source == source && seen.insert((d.code.clone(), d.span, d.message.clone()))).cloned().collect())
}

/// One check of a document: the result, the imports it resolved (`None`
/// for a missing module), the disk inputs it read with their stamps, its
/// package, and its workspace's package directories.
type CheckOnce = (Checked, BTreeMap<Vec<String>, Option<String>>, BTreeMap<String, String>, Option<PkgRoot>, Vec<std::path::PathBuf>);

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
    let module = path.join("::");
    let file_uri = setup.dep_uris.get(dep).map(|prefix| {
        let rel = if path.len() == 1 { "src/lib.ker".to_string() } else { format!("src/{}.ker", path[1..].join("/")) };
        format!("{prefix}/{rel}")
    });
    if let Some(fu) = &file_uri {
        let open = files.get_key_value(fu).or_else(|| files.get_key_value(open_by_path.get(&crate::pkg::canonical_path(std::path::Path::new(&file_path(fu)?))?)?));
        if let Some((u, t)) = open {
            return Some((u.clone(), t.clone()));
        }
    }
    let k = setup.deps.get(dep)?;
    let t = k.template(&module)?;
    let name = match &file_uri {
        Some(fu) if file_path(fu).is_some_and(|p| std::path::Path::new(&p).is_file()) => fu.clone(),
        _ => format!("kiface:{}/{}", k.pkg_id, module),
    };
    Some((name, t.source.clone()))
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

    /// The open `file:` buffers by canonical path.
    fn overlay(&self) -> HashMap<std::path::PathBuf, String> {
        self.files.iter().filter_map(|(u, t)| Some((crate::pkg::canonical_path(std::path::Path::new(&file_path(u)?))?, t.clone()))).collect()
    }

    /// The package phase for `root` over the open buffers, reused while
    /// they and every disk input it stamped are unchanged.
    fn setup_for(&mut self, root: &PkgRoot, overlay: &HashMap<std::path::PathBuf, String>) -> std::rc::Rc<PkgSetup> {
        let key = (root.dir.clone(), root.tests);
        let digest = overlay_digest(overlay);
        if let Some(s) = self.setups.get(&key) {
            if s.overlay == digest && s.stamps.iter().all(|(k, v)| input_stamp(k, overlay) == *v) {
                return s.clone();
            }
        }
        let s = std::rc::Rc::new(package_setup(root, overlay, digest));
        self.setups.insert(key, s.clone());
        s
    }

    /// Check `uri` once: the checked program, its imports (missing ones
    /// as `None`), its disk inputs with the stamp each had when read, its
    /// package and workspace directories. A package-mode document reports
    /// what the package phase reports for it; `quick` skips that phase (and
    /// reuses the last one's dependencies) for a check that only compares
    /// the document's own errors.
    fn check_once(&mut self, uri: &str, text: &str, quick: bool) -> CheckOnce {
        let mut imports = BTreeMap::new();
        let overlay = self.overlay();
        // The package over the same buffers its phase reads (Fable rc5 B3).
        let (package, root_read) = crate::pkg::with_inputs(overlay.clone(), || package_root(uri));
        let setup = match &package {
            Some(p) if quick => self.setups.get(&(p.dir.clone(), p.tests)).cloned(),
            Some(p) => Some(self.setup_for(p, &overlay)),
            None => None,
        };
        let mut disk: BTreeMap<String, String> = setup.iter().flat_map(|s| s.stamps.clone()).collect();
        // Open `file:` buffers by canonical path, so a dependency's module is
        // found open whatever the spelling of its URI (Fable B4).
        let open_by_path: HashMap<std::path::PathBuf, String> = self
            .files
            .keys()
            .filter_map(|u| Some((crate::pkg::canonical_path(std::path::Path::new(&file_path(u)?))?, u.clone())))
            .collect();
        // The driver owns all AST node IDs for this compilation. Unopened
        // files are read through the package reader, which stamps them.
        let files = &self.files;
        let (front, read) = crate::pkg::with_inputs(overlay, || {
            let imports = std::cell::RefCell::new(&mut imports);
            let read = |n: String| -> Option<(String, String)> {
                let text = match files.get(&n) {
                    Some(t) => t.clone(),
                    None => String::from_utf8(crate::pkg::read_input(std::path::Path::new(&file_path(&n)?)).ok()?).ok()?,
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
        });
        for (p, h) in read.into_iter().chain(root_read) {
            // The package phase and this check read the file at different
            // contents (Fable B3 `u08`): stale until both agree.
            let s = disk.entry(format!("f:{}", p.display())).or_insert_with(|| h.clone());
            if *s != h {
                *s = crate::pkg::STAMP_CONFLICT.into();
            }
        }
        // The IDE never shows the frontend's own hole candidates (it runs
        // its own validated search), so skip computing them.
        let mut checked = holes::quietly(|| driver::check(front));
        // The batch `check` also reports `@tco` calls the backend cannot
        // turn into jumps (Fable F-H2).
        driver::check_tco_backend(&mut checked);
        let mut pkg_dirs = Vec::new();
        if let (false, Some(pkg), Some(setup)) = (quick, &package, &setup) {
            // Exactly what batch reports for this file, and nothing from
            // the document's own check beside it (Fable rc4 `u06`).
            if let Some(diags) = package_diagnostics(uri, pkg, setup) {
                let entry = checked.entry;
                checked.diagnostics = diags.into_iter().map(|d| Diagnostic { source: entry, ..d }).collect();
            }
            pkg_dirs = setup.dirs.clone();
        }
        (checked, imports, disk, package, pkg_dirs)
    }

    fn recheck(&mut self, uri: &str) -> bool {
        let Some(text) = self.files.get(uri).cloned().filter(|_| !is_config_uri(uri)) else {
            return self.entries.remove(uri).is_some();
        };
        // v0.4-rc4b (Fable B2): every disk input is stamped as it was read,
        // before the check used it; if any changed while the check ran, its
        // result may mix old and new inputs, so check again (a few times;
        // past that the old stamps leave the entry stale for the next
        // refresh, never silently clean).
        let mut attempt = 0;
        let overlay = self.overlay();
        let (checked, imports, disk, package, pkg_dirs) = loop {
            let r = self.check_once(uri, &text, false);
            attempt += 1;
            if attempt >= 4 || r.2.iter().all(|(k, v)| input_stamp(k, &overlay) == *v) {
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
                pkg_dirs,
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
        let overlay = self.overlay();
        let mut stamps: HashMap<&str, String> = HashMap::new();
        let mut stale = Vec::new();
        for (uri, e) in &self.entries {
            let moved = e.imports.iter().any(|(path, old)| resolve_import(&self.files, uri, e.package.as_ref(), path) != *old);
            if moved || e.disk.iter().any(|(k, old)| stamps.entry(k).or_insert_with(|| input_stamp(k, &overlay)) != old) {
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
        // A buffer edited under a workspace's package directories can
        // change its package phase, so every document of it is rechecked.
        let dirty_paths: Vec<std::path::PathBuf> = dirty.iter().filter_map(|u| crate::pkg::canonical_path(std::path::Path::new(&file_path(u)?))).collect();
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
                            .any(|(path, old)| resolve_import(&self.files, uri, entry.package.as_ref(), path) != *old)
                            || entry.pkg_dirs.iter().any(|d| dirty_paths.iter().any(|p| p.starts_with(d))))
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
        let dependents: Vec<(String, String)> = self
            .entries
            .iter()
            .filter(|(u, e)| {
                u.as_str() != uri
                    && e.body_sensitive
                    && e.dependencies.iter().any(|d| d == uri || (me.is_some() && canon(d) == me))
            })
            .filter_map(|(u, _)| Some((u.clone(), self.files.get(u)?.clone())))
            .collect();
        if dependents.is_empty() || reports.iter().all(|r| r.candidates.is_empty()) {
            return reports;
        }
        // Each importer's own errors (the package phase is skipped to keep
        // code actions fast), before and with each fill.
        let dependents: Vec<(String, String, BTreeSet<(String, usize, usize)>)> = dependents
            .into_iter()
            .map(|(du, dt)| {
                let (c, ..) = holes::quietly(|| self.check_once(&du, &dt, true));
                let old = errors(&c);
                (du, dt, old)
            })
            .collect();
        let digest = crate::sha256::sha256_hex(base.as_bytes());
        for r in &mut reports {
            let (Some(before), Some(after)) = (base.get(..r.span.start), base.get(r.span.end..)) else {
                continue;
            };
            let mut verdicts = BTreeMap::new();
            for cand in &r.candidates {
                self.files.insert(uri.into(), format!("{before}{}{after}", cand.expr));
                let ok = dependents.iter().all(|(du, dt, old)| {
                    let (c, ..) = holes::quietly(|| self.check_once(du, dt, true));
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
                // dependency's current AST, not the cached old source: an
                // open document's, else the file as it reads now (a
                // dependency's compiled template can lag a comment-only
                // edit; Astra rc4 D).
                let span = match self.entries.get(&uri) {
                    Some(e) => item_span(&e.checked.resolved.modules[e.checked.resolved.entry_module()].ast.items, &name, member.as_deref()),
                    None => file_path(&uri).and_then(|p| std::fs::read_to_string(p).ok()).and_then(|text| {
                        let parsed = crate::parser::parse_module(&text, crate::span::SourceId(0), &mut 0);
                        item_span(&parsed.module.items, &name, member.as_deref())
                    }),
                }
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

/// The span a definition of item `name` (or its `member`: a variant,
/// operation or trait method) selects among `items`.
fn item_span(items: &[Item], name: &str, member: Option<&str>) -> Option<Span> {
    let it = items.iter().find(|it| it.kind.name() == name)?;
    let Some(member) = member else {
        return docgen::item_info(it).map(|(_, _, s)| s);
    };
    match &it.kind {
        ItemKind::Type(t) => t.variants.iter().find(|v| v.name == member).map(|v| v.span),
        ItemKind::Struct(s) => Some(s.name_span),
        ItemKind::Effect(e) => e.ops.iter().find(|o| o.name == member).map(|o| o.span),
        ItemKind::Trait(t) => t.methods.iter().find(|o| o.name == member).map(|o| o.span),
        _ => None,
    }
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
