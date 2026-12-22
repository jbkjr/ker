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
use crate::span::{LineIndex, Span};
use crate::types::{Scheme, Ty, TyCon, TyPrinter};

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
    /// v1.2: Markdown facts shown under the signature on hover: the effect
    /// row, totality, and for `extern "C"` items the `Foreign` authority
    /// and `trust.ker` status.
    pub info: String,
    /// v1.2: declared inside `extern "C" { ... }`.
    pub foreign: bool,
}

/// v1.2: one semantic token, in LSP (UTF-16) coordinates, never spanning
/// lines. `ty` indexes [`SEMANTIC_TOKEN_TYPES`], `mods` is a bit set over
/// [`SEMANTIC_TOKEN_MODIFIERS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SemToken {
    pub line: usize,
    pub start: usize,
    pub len: usize,
    pub ty: u32,
    pub mods: u32,
}

/// The `semanticTokensProvider` legend's token types, in index order.
pub const SEMANTIC_TOKEN_TYPES: &[&str] =
    &["namespace", "type", "enumMember", "interface", "function", "parameter", "variable", "property", "keyword", "decorator", "comment", "string", "number", "operator"];
/// The legend's token modifiers, in bit order.
pub const SEMANTIC_TOKEN_MODIFIERS: &[&str] = &["declaration", "readonly", "defaultLibrary", "documentation"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sem {
    Namespace = 0,
    Type = 1,
    EnumMember = 2,
    Interface = 3,
    Function = 4,
    Parameter = 5,
    Variable = 6,
    Property = 7,
    Keyword = 8,
    Decorator = 9,
    Comment = 10,
    Str = 11,
    Number = 12,
    Operator = 13,
}
const MOD_DECLARATION: u32 = 1;
const MOD_READONLY: u32 = 2;
const MOD_DEFAULT_LIBRARY: u32 = 4;
const MOD_DOCUMENTATION: u32 = 8;

/// v1.2: an inferred annotation shown inline (`: Int` after a `let`
/// binder, `! {Console}` after an unannotated signature).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlayHint {
    /// Byte offset the hint sits at.
    pub offset: usize,
    pub label: String,
    /// LSP `InlayHintKind`: 1 type, 2 parameter.
    pub kind: i64,
}

/// v1.2: `textDocument/signatureHelp` for the call around a position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignatureHelp {
    pub label: String,
    /// Each parameter's byte range within `label`.
    pub params: Vec<(usize, usize)>,
    pub doc: String,
    pub active_parameter: usize,
}

/// v1.2: a diagnostic on a package configuration file (`ker.toml`,
/// `ker.caps`, `trust.ker`), at a 0-based line and byte column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigDiagnostic {
    pub code: String,
    pub message: String,
    pub line: usize,
    pub col: usize,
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
    /// v1.2: Markdown facts (effect row, totality, `Foreign`/trust).
    pub info: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Completion {
    pub label: String,
    pub detail: String,
    /// v1.2: the LSP `CompletionItemKind` (3 function, 6 variable, ...).
    pub kind: i64,
    /// v1.2: Markdown documentation (the item's `///` doc comment).
    pub documentation: String,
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
/// file's content is an `f:` key of its own), and `r:<dir>` the available
/// versions of an unlocked registry package.
fn input_stamp(key: &str, overlay: &HashMap<std::path::PathBuf, String>, confine: &Confine) -> String {
    if let Some((_, path)) = key.split_once(':') {
        if confine.root_of(std::path::Path::new(path)).is_none() {
            return "-".into();
        }
    }
    if let Some(p) = key.strip_prefix("f:") {
        return crate::pkg::input_stamp(std::path::Path::new(p), overlay);
    }
    if let Some(d) = key.strip_prefix("r:") {
        return crate::pkg::lock::registry_listing_stamp(std::path::Path::new(d));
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
fn package_root(uri: &str, confine: &Confine) -> Option<PkgRoot> {
    let local = confine.path(uri)?;
    let path = std::path::Path::new(&local);
    // v1.2: the ancestor walk never leaves the workspace root the document
    // lies under (`ker lsp`); a document outside every root has none.
    let bound = confine.root_of(path)?;
    let mut depth = 1;
    let mut top = std::ffi::OsString::new();
    let mut dir = path.parent()?;
    while !crate::pkg::input_is_file(&dir.join(crate::pkg::manifest::MANIFEST_FILE)) {
        top = dir.file_name()?.to_os_string();
        depth += 1;
        dir = dir.parent()?;
        if !dir.starts_with(&bound) {
            return None;
        }
    }
    if depth < 2 || !(top == "src" || top == "tests") {
        return None;
    }
    let prefix = dir_uri(uri, path, dir);
    let text = crate::pkg::read_text(&dir.join(crate::pkg::manifest::MANIFEST_FILE), "E_IO").ok()?;
    let name = crate::pkg::manifest::parse_manifest(&text).map(|m| m.name).unwrap_or_default();
    Some(PkgRoot { dir: dir.to_path_buf(), uri_prefix: prefix, name, tests: top == "tests" })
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

/// The URI of directory `dir` spelled from `base_uri`, the URI of `base`
/// (a file or a directory): `../lib` from `file:///w/app` is
/// `file:///w/lib`, keeping the client's spelling of the common ancestor
/// and encoding the rest (`my lib` is `my%20lib`). When either path is not
/// on disk, it is `dir` itself under `base_uri`'s authority (`file://` or
/// `file://localhost`).
fn dir_uri(base_uri: &str, base: &std::path::Path, dir: &std::path::Path) -> String {
    let segments = |cs: &[std::path::Component]| cs.iter().filter(|c| matches!(c, std::path::Component::Normal(_))).map(|c| format!("/{}", uri_segment(&c.as_os_str().to_string_lossy()))).collect::<String>();
    let fallback = || {
        let auth = base_uri.strip_prefix("file://").map_or("file://", |rest| &base_uri[.."file://".len() + rest.find('/').unwrap_or(rest.len())]);
        match segments(&dir.components().collect::<Vec<_>>()) {
            s if s.is_empty() => format!("{auth}/"),
            s => format!("{auth}{s}"),
        }
    };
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
fn package_setup(root: &PkgRoot, git_cache: Option<&std::path::Path>, overlay: &HashMap<std::path::PathBuf, String>, digest: String, confine: &Confine) -> PkgSetup {
    let listing = format!("l:{}", root.dir.display());
    let listed = input_stamp(&listing, overlay, confine);
    let mut retried = false;
    loop {
        // v1.2: the phase never invokes a compiler, `pkg-config` or a test
        // (it only checks), and reads only inside the authorized roots.
        let (mut s, read) = crate::pkg::with_inputs_confined(overlay.clone(), confine.canonical_roots(), || crate::native::forbid_exec(|| package_phase(root, git_cache, confine)));
        // On a digest mismatch the graph is unavailable. Still track
        // listings so restoring a missing file can clear the error.
        if s.error.as_ref().is_some_and(|e| e.code == "E_LOCK_DIGEST_MISMATCH") {
            for p in read.keys().filter(|p| p.ends_with(crate::pkg::manifest::MANIFEST_FILE)) {
                if let Some(dir) = p.parent() {
                    let key = format!("l:{}", dir.display());
                    s.stamps.insert(key.clone(), input_stamp(&key, overlay, confine));
                    if confine.root_of(dir).is_some() {
                        s.dirs.extend(dir.canonicalize().ok());
                    }
                }
            }
        }
        let read: Vec<(String, String)> = read.into_iter().map(|(p, h)| {
            let kind = if h.starts_with("registry:") { "r" } else { "f" };
            (format!("{kind}:{}", p.display()), h)
        }).collect();
        if retried || read.iter().all(|(k, h)| input_stamp(k, overlay, confine) == *h) {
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
fn package_phase(root: &PkgRoot, git_cache: Option<&std::path::Path>, confine: &Confine) -> PkgSetup {
    use crate::pkg::kiface::{BuildCoordinator, CheckMode};
    use crate::pkg::lock;
    let opts = lock::ResolveOptions { include_dev: root.tests, git_cache: git_cache.map(std::path::PathBuf::from) };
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
            driver::check_backend(&mut c);
            out.checked = Some(c);
            let built: BTreeMap<String, crate::pkg::kiface::Kiface> = wb.builds.iter().map(|b| (b.name.clone(), b.kiface.clone())).collect();
            out.deps = BuildCoordinator::deps_ifaces(&wb.graph, &wb.graph.root, &built);
            Some(wb.graph)
        }
        Err(e) => {
            out.error = Some(e);
            // Best effort: load what compiles.
            lock::resolve_locked_workspace(&root.dir, &opts).ok().map(|g| {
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
            // v1.2: a dependency outside the authorized roots is never
            // listed (resolving it already failed under confinement).
            if *name != g.root && crate::pkg::input_allowed(&p.dir) {
                out.dep_uris.insert(name.clone(), dir_uri(&root.uri_prefix, &root.dir, &p.dir));
                let listing = format!("l:{}", p.dir.display());
                out.stamps.insert(listing.clone(), input_stamp(&listing, &HashMap::new(), confine));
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
    let local = lexical_normalize(std::path::Path::new(&file_path(uri)?))?;
    let rel = local.strip_prefix(&pkg.dir).ok()?.components().map(|c| c.as_os_str().to_string_lossy().to_string()).collect::<Vec<_>>().join("/");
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
    confine: &Confine,
) -> Option<driver::ModuleSource> {
    let dep = path.first()?;
    let mut src = setup.deps.get(dep)?.module_source(path)?;
    let file_uri = setup.dep_uris.get(dep).map(|prefix| {
        let rel = if path.len() == 1 { "src/lib.ker".to_string() } else { format!("src/{}.ker", path[1..].join("/")) };
        format!("{prefix}/{rel}")
    });
    if let Some(fu) = &file_uri {
        let open = files.get_key_value(fu).or_else(|| files.get_key_value(open_by_path.get(&confine.canonical(fu)?)?));
        if let Some((u, t)) = open {
            src.name = u.clone();
            src.text = t.clone();
            return Some(src);
        }
        if confine.path(fu).is_some_and(|p| std::path::Path::new(&p).is_file()) {
            src.name = fu.clone();
        }
    }
    Some(src)
}

/// The module an import names, as [`KerdDb::recheck`] resolves it.
fn resolve_import(files: &BTreeMap<String, String>, root: &str, pkg: Option<&PkgRoot>, path: &[String], confine: &Confine) -> Option<String> {
    let Some(pkg) = pkg else {
        return resolve_uri(files, root, path, confine);
    };
    let uri = pkg.module_uri(path)?;
    (files.contains_key(&uri) || confine.path(&uri).is_some_and(|p| std::path::Path::new(&p).is_file())).then_some(uri)
}
/// A loader over a check's own modules by path, for rechecking an edited
/// file against exactly the modules the check loaded.
pub(crate) fn sources_loader(c: &Checked) -> impl Fn(&[String]) -> Option<driver::ModuleSource> {
    let modules: Vec<(Vec<String>, driver::ModuleSource)> = c
        .resolved
        .modules
        .iter()
        .filter(|m| m.source != c.entry && !m.is_std())
        .map(|m| {
            let f = c.sources.get(m.source);
            (m.path.clone(), driver::ModuleSource { name: f.name.clone(), text: f.text.clone(), origin: m.origin.clone(), companions: vec![] })
        })
        .collect();
    move |path: &[String]| modules.iter().find(|(p, _)| p == path).map(|(_, s)| s.clone())
}

/// The file `source` of a check with new `text`, as the entry of a recheck
/// that loads every module the check loaded.
pub(crate) fn edited_entry(c: &Checked, source: crate::span::SourceId, text: String) -> driver::ModuleSource {
    let origin = c.resolved.modules.iter().find(|m| m.source == source).map(|m| m.origin.clone()).unwrap_or_default();
    let companions = c.resolved.modules.iter().filter(|m| m.source != c.entry && m.source != source && !m.is_std()).map(|m| m.path.clone()).collect();
    driver::ModuleSource { name: c.sources.get(source).name.clone(), text, origin, companions }
}

#[derive(Default)]
pub struct KerdDb {
    git_cache: Option<std::path::PathBuf>,
    files: BTreeMap<String, String>,
    entries: BTreeMap<String, Entry>,
    dirty: BTreeSet<String>,
    stats: Stats,
    /// The package phase per package root (and `tests/` mode), reused
    /// while its stamped inputs are unchanged.
    setups: HashMap<(std::path::PathBuf, bool), std::rc::Rc<PkgSetup>>,
    /// v1.2: where checks may read the disk (unconfined by default;
    /// `ker lsp` sets the client's authorized workspace roots).
    confine: Confine,
}

/// The module file `use a::b` names from the document `root`, resolved as
/// the batch driver does (Fable F-M8): `a/b.ker` next to the importing
/// file, from an open buffer or else from disk for a `file:` document. An
/// opaque document URI with no directory (`untitled:`) resolves no imports.
fn resolve_uri(files: &BTreeMap<String, String>, root: &str, path: &[String], confine: &Confine) -> Option<String> {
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
    // v1.2: from disk only inside an authorized root (and only when the
    // importing document lies in one too).
    if !confine.allows(root) {
        return None;
    }
    confine.path(&relative).filter(|p| std::path::Path::new(p).is_file()).map(|_| relative)
}

/// The local path of a `file://` URI (percent-decoded).
fn file_path(uri: &str) -> Option<String> {
    file_uri_path(uri)
}

/// v1.2: the local absolute path a `file:` URI names, parsed strictly: the
/// authority must be empty (`file:///p`) or exactly `localhost`
/// (`file://localhost/p`); any other host (`file://evil.example/p`, a UNC
/// share) is not local and names no path. A query or fragment, a decoded
/// NUL, or a path that is not absolute is refused too.
pub fn file_uri_path(uri: &str) -> Option<String> {
    let rest = uri.strip_prefix("file://")?;
    let slash = rest.find('/')?;
    let (authority, path) = rest.split_at(slash);
    if !(authority.is_empty() || authority == "localhost") {
        return None;
    }
    if path.contains(['?', '#']) {
        return None;
    }
    let bytes = path.as_bytes();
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
    let s = String::from_utf8(out).ok()?;
    (s.starts_with('/') && !s.contains('\0')).then_some(s)
}

/// `path` with `.` and `..` resolved lexically (no file system access);
/// `None` for a relative path or one climbing above `/`.
pub(crate) fn lexical_normalize(path: &std::path::Path) -> Option<std::path::PathBuf> {
    use std::path::Component;
    let mut out = std::path::PathBuf::new();
    for c in path.components() {
        match c {
            Component::RootDir => out.push("/"),
            Component::Normal(s) => out.push(s),
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() || out.as_os_str().is_empty() {
                    return None;
                }
            }
            Component::Prefix(_) => return None,
        }
    }
    out.has_root().then_some(out)
}

/// One authorized workspace root: as the client spelled it (lexically
/// normalized) and canonical (symlinks resolved).
#[derive(Clone, Debug, PartialEq, Eq)]
struct WorkspaceRoot {
    lexical: std::path::PathBuf,
    canonical: std::path::PathBuf,
}

/// v1.2: where a check may read the disk. Batch tools and library use are
/// unconfined; `ker lsp` confines every disk read and every ancestor
/// `ker.toml` walk to the workspace roots the client authorized in
/// `initialize`, and keeps a document outside all of them (or every
/// document, when no root was authorized) overlay-only: its imports resolve
/// among open buffers alone and nothing is read from disk for it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Confine {
    roots: Option<Vec<WorkspaceRoot>>,
}

impl Confine {
    /// Read anywhere (the default).
    pub fn unconfined() -> Confine {
        Confine { roots: None }
    }

    /// Read only under these directories (absolute paths; ones that do not
    /// exist as directories are dropped). An empty list reads nothing.
    pub fn roots(dirs: &[std::path::PathBuf]) -> Confine {
        let roots = dirs
            .iter()
            .filter_map(|d| {
                let lexical = lexical_normalize(d)?;
                let canonical = lexical.canonicalize().ok().filter(|c| c.is_dir())?;
                Some(WorkspaceRoot { lexical, canonical })
            })
            .collect();
        Confine { roots: Some(roots) }
    }

    /// Is every disk read refused?
    pub fn is_overlay_only(&self) -> bool {
        self.roots.as_ref().is_some_and(Vec::is_empty)
    }

    /// The canonical roots, for [`crate::pkg::with_inputs_confined`].
    fn canonical_roots(&self) -> Option<Vec<std::path::PathBuf>> {
        self.roots.as_ref().map(|rs| rs.iter().map(|r| r.canonical.clone()).collect())
    }

    /// The root (as spelled in `path`) that `path` lies under, or `None`
    /// when it may not be read. A path outside every root is refused
    /// lexically, without touching the disk; one inside must also stay
    /// inside once its symlinks are resolved.
    fn root_of(&self, path: &std::path::Path) -> Option<std::path::PathBuf> {
        let Some(roots) = &self.roots else {
            return Some(std::path::PathBuf::from("/"));
        };
        let lex = lexical_normalize(path)?;
        let bound = roots.iter().find_map(|r| [&r.lexical, &r.canonical].into_iter().find(|p| lex.starts_with(p)).cloned())?;
        let canon = crate::pkg::canonical_path(&lex)?;
        roots.iter().any(|r| canon.starts_with(&r.canonical)).then_some(bound)
    }

    /// The normalized local path of `uri` when the disk may be read there.
    pub fn path(&self, uri: &str) -> Option<String> {
        let p = file_uri_path(uri)?;
        let norm = lexical_normalize(std::path::Path::new(&p))?;
        self.root_of(&norm)?;
        norm.to_str().map(str::to_owned)
    }

    /// The canonical path of `uri` when the disk may be read there.
    fn canonical(&self, uri: &str) -> Option<std::path::PathBuf> {
        crate::pkg::canonical_path(std::path::Path::new(&self.path(uri)?))
    }

    /// Is `uri` inside an authorized root (always, when unconfined)?
    pub fn allows(&self, uri: &str) -> bool {
        self.path(uri).is_some()
    }

    /// Read `uri`'s text. Unconfined, a plain read. Confined, the canonical
    /// path checked by [`Confine::root_of`] is re-resolved component by
    /// component from a descriptor on its authorized root, refusing every
    /// symlink ([`crate::os_fs::ReadDir`]), and the text is read from the
    /// descriptor that walk opened: a file swapped for a symlink (or a
    /// directory for a link out of the workspace) between the check and the
    /// read fails instead of being followed.
    fn read(&self, uri: &str) -> Option<String> {
        let path = self.path(uri)?;
        let Some(roots) = &self.roots else {
            return std::fs::read_to_string(path).ok();
        };
        let canon = crate::pkg::canonical_path(&lexical_normalize(std::path::Path::new(&path))?)?;
        let root = roots.iter().filter(|r| canon.starts_with(&r.canonical)).max_by_key(|r| r.canonical.as_os_str().len())?;
        let rel = canon.strip_prefix(&root.canonical).ok()?.to_str()?;
        crate::os_fs::ReadDir::open(&root.canonical).ok()?.read_text(rel).ok()
    }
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
    /// v1.2: confine disk reads (see [`Confine`]); every cached check is
    /// redone under the new policy.
    pub fn set_confine(&mut self, confine: Confine) {
        if self.confine == confine {
            return;
        }
        self.confine = confine;
        self.invalidate_packages();
    }

    /// Select a local vendor directory without expanding workspace access.
    pub fn set_git_cache(&mut self, cache: Option<std::path::PathBuf>) {
        let cache = cache.map(|p| std::path::absolute(&p).unwrap_or(p));
        if self.git_cache != cache {
            self.git_cache = cache;
            self.invalidate_packages();
        }
    }

    fn invalidate_packages(&mut self) {
        self.entries.clear();
        self.setups.clear();
        self.dirty.extend(self.files.keys().cloned());
        self.stats.revision += 1;
    }
    pub fn confine(&self) -> &Confine {
        &self.confine
    }
    /// The on-disk text of an unopened `file:` module, as a check reads it
    /// (never outside the authorized roots, even if the file is swapped
    /// for a symlink while it is read).
    pub fn disk_text(&self, uri: &str) -> Option<String> {
        self.confine.read(uri)
    }
    pub fn uris(&self) -> impl Iterator<Item = &str> {
        self.files.keys().map(String::as_str)
    }
    pub fn stats(&self) -> Stats {
        self.stats.clone()
    }

    /// The open `file:` buffers by canonical path.
    fn overlay(&self) -> HashMap<std::path::PathBuf, String> {
        self.files.iter().filter_map(|(u, t)| Some((self.confine.canonical(u)?, t.clone()))).collect()
    }

    /// The package phase for `root` over the open buffers, reused while
    /// they and every disk input it stamped are unchanged.
    fn setup_for(&mut self, root: &PkgRoot, overlay: &HashMap<std::path::PathBuf, String>) -> std::rc::Rc<PkgSetup> {
        let key = (root.dir.clone(), root.tests);
        let digest = overlay_digest(overlay);
        if let Some(s) = self.setups.get(&key) {
            if s.overlay == digest && s.stamps.iter().all(|(k, v)| input_stamp(k, overlay, &self.confine) == *v) {
                return s.clone();
            }
        }
        let s = std::rc::Rc::new(package_setup(root, self.git_cache.as_deref(), overlay, digest, &self.confine));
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
        let confine = self.confine.clone();
        // The package over the same buffers its phase reads (Fable rc5 B3).
        let (package, root_read) = crate::pkg::with_inputs_confined(overlay.clone(), confine.canonical_roots(), || package_root(uri, &confine));
        let setup = match &package {
            Some(p) if quick => self.setups.get(&(p.dir.clone(), p.tests)).cloned(),
            Some(p) => Some(self.setup_for(p, &overlay)),
            None => None,
        };
        let mut disk: BTreeMap<String, String> = setup.iter().flat_map(|s| s.stamps.clone()).collect();
        // Open `file:` buffers by canonical path, so a dependency's module is
        // found open whatever the spelling of its URI (Fable B4).
        let open_by_path: HashMap<std::path::PathBuf, String> = self.files.keys().filter_map(|u| Some((confine.canonical(u)?, u.clone()))).collect();
        // The driver owns all AST node IDs for this compilation. Unopened
        // files are read through the package reader, which stamps them.
        let files = &self.files;
        let (front, read) = crate::pkg::with_inputs_confined(overlay, confine.canonical_roots(), || {
            let imports = std::cell::RefCell::new(&mut imports);
            let read = |n: String| -> Option<(String, String)> {
                let text = match files.get(&n) {
                    Some(t) => t.clone(),
                    None => String::from_utf8(crate::pkg::read_input(std::path::Path::new(&confine.path(&n)?)).ok()?).ok()?,
                };
                Some((n, text))
            };
            match (&package, &setup) {
                // Package mode (Fable rc2 "LSP in package mode"): the
                // package's own modules by URI, dependencies from their
                // compiled `.kiface` templates, as `ker check` loads them.
                (Some(pkg), Some(setup)) => {
                    let origin = driver::Origin { package: Some(pkg.name.clone()), is_dep: false };
                    let entry = driver::ModuleSource { name: uri.to_string(), text: text.to_string(), origin: origin.clone(), companions: vec![] };
                    driver::load_entry(entry, &|path| {
                        if path.first() == Some(&pkg.name) {
                            let target = resolve_import(files, uri, Some(pkg), path, &confine);
                            imports.borrow_mut().insert(path.to_vec(), target.clone());
                            let (name, text) = target.and_then(&read)?;
                            return Some(driver::ModuleSource { name, text, origin: origin.clone(), companions: vec![] });
                        }
                        dep_module(files, &open_by_path, setup, path, &confine)
                    })
                }
                _ => driver::load(uri, text, &|path| {
                    let target = resolve_uri(files, uri, path, &confine);
                    imports.borrow_mut().insert(path.to_vec(), target.clone());
                    target.and_then(&read).map(|(name, text)| driver::ModuleSource::file(name, text))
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
        let mut checked = holes::quietly(|| crate::native::forbid_exec(|| driver::check(front)));
        driver::check_backend(&mut checked);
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
            if attempt >= 4 || r.2.iter().all(|(k, v)| input_stamp(k, &overlay, &self.confine) == *v) {
                break r;
            }
        };
        let module = checked.resolved.entry_module();
        let m = &checked.resolved.modules[module];
        let source = checked.sources.get(checked.entry);
        let nodes = entry_nodes(&checked);
        let mut symbols = Vec::new();
        let mut interface = Vec::new();
        for item in &m.ast.items {
            if let Some((kind, vis, selection_span)) = docgen::item_info(item) {
                let signature = docgen::item_signature(&checked, item, source, module);
                let doc = docgen::doc_text(&docgen::attached(source, &m.comments, item.span.start));
                if vis.is_pkg_visible() {
                    interface.push(signature.clone());
                    if let ItemKind::Fn(f) = &item.kind {
                        interface.push(crate::fmt::fn_signature(f));
                    }
                    // Public constants can be used in compile-time contracts.
                    if matches!(item.kind, ItemKind::Let(_)) {
                        interface.push(source.slice(item.span).into());
                    }
                }
                let (info, foreign) = item_facts(&checked, item, module);
                let signature = if foreign && !signature.starts_with("extern") { format!("extern \"C\" {signature}") } else { signature };
                let sym_name = item.kind.name();
                if !crate::resolve::is_synthetic_name(&sym_name) {
                    symbols.push(Symbol {
                        name: sym_name,
                        kind: kind.into(),
                        signature,
                        span: item.span,
                        selection_span,
                        doc,
                        info,
                        foreign,
                    });
                }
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
            let moved = e.imports.iter().any(|(path, old)| resolve_import(&self.files, uri, e.package.as_ref(), path, &self.confine) != *old);
            if moved || e.disk.iter().any(|(k, old)| stamps.entry(k).or_insert_with(|| input_stamp(k, &overlay, &self.confine)) != old) {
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
        let dirty_paths: Vec<std::path::PathBuf> = dirty.iter().filter_map(|u| self.confine.canonical(u)).collect();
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
                            .any(|(path, old)| resolve_import(&self.files, uri, entry.package.as_ref(), path, &self.confine) != *old)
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
        let confine = self.confine.clone();
        let canon = |u: &str| confine.path(u).and_then(|p| std::path::Path::new(&p).canonicalize().ok());
        let me = canon(uri);
        let errors = |c: &Checked| -> BTreeSet<(String, usize, usize)> {
            c.diagnostics
                .iter()
                .filter(|d| d.is_error() && d.source == c.entry)
                .map(|d| (d.code.clone(), d.span.start, d.span.end))
                .collect()
        };
        let sig_can_change = self.entries.get(uri).is_some_and(|e| {
            let m = &e.checked.resolved.modules[e.checked.resolved.entry_module()];
            m.ast.items.iter().any(|it| match &it.kind {
                ItemKind::Fn(f) => f.vis.is_pub() && holes::has_inferred_sig(f),
                ItemKind::Let(l) => l.vis.is_pub() && l.ty.as_ref().is_none_or(holes::type_has_infer),
                _ => false,
            })
        });
        let dependents: Vec<(String, String)> = self
            .entries
            .iter()
            .filter(|(u, e)| {
                u.as_str() != uri
                    && (e.body_sensitive || sig_can_change)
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
        let local: Vec<_> = c
            .holes()
            .iter()
            .filter(|h| h.source == c.entry && h.span.end >= lo && h.span.start <= hi)
            .collect();
        // Spans are file-relative. Keep the filtered goals so that an
        // imported hole at the same offsets cannot populate this cache.
        let missing: Vec<_> = local
            .iter()
            .copied()
            .filter(|h| !e.holes.borrow().contains_key(&(h.span.start, h.span.end)))
            .collect();
        if !missing.is_empty() {
            let mut cache = e.holes.borrow_mut();
            for h in holes::synthesize_these(c, &e.nodes, &missing) {
                cache.insert((h.span.start, h.span.end), h);
            }
        }
        let cache = e.holes.borrow();
        let out = local.iter().filter_map(|h| cache.get(&(h.span.start, h.span.end)).cloned()).collect();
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
                info: s.info.clone(),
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
        // v1.2: effect row, totality and `Foreign`/trust facts of the
        // definition used here, wherever it lives.
        let mut info = match c.resolved.res.get(&n.id) {
            Some(Res::Value(ValueRef::Def(d))) => def_facts(c, *d).0,
            _ => String::new(),
        };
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
                if !s.info.is_empty() {
                    info = s.info.clone();
                }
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
            info,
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
        let target = type_ref_at(e, offset).or_else(|| target_for(e, e.nodes.at(offset)?.id))?;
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
                    None => self.confine.path(&uri).and_then(|p| std::fs::read_to_string(p).ok()).and_then(|text| {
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
                    documentation: format!("Fills the typed hole with `{}` (rank {}).", h.expr, h.rank),
                    label: h.expr,
                    detail: h.ty,
                    kind: 15,
                })
                .collect();
        }
        let r = &c.resolved;
        // Dot-receiver completion (`p.` or `p.x_`): offer the receiver's
        // fields and what a dot call on it can reach, not every global.
        let before_prefix = &file.text[..offset.saturating_sub(prefix.len())];
        let trimmed_before = before_prefix.trim_end_matches([' ', '\t']);
        if trimmed_before.ends_with('.') && !trimmed_before.ends_with("..") {
            let dot_pos = trimmed_before.len() - 1;
            let view = self.receiver_check(uri, dot_pos);
            let (c, nodes) = match &view {
                Some((c, nodes)) => (c, nodes),
                None => (&self.entries[uri].checked, &self.entries[uri].nodes),
            };
            let items = receiver_type(c, nodes, dot_pos).map(|recv| dot_completions(c, &recv)).unwrap_or_default();
            return items
                .into_iter()
                .filter(|(label, _)| label.starts_with(prefix))
                .map(|(label, (detail, kind, documentation))| Completion { label, detail, kind, documentation })
                .collect();
        }
        // label -> (detail, LSP kind, documentation)
        let mut values: BTreeMap<String, (String, i64, String)> = BTreeMap::new();
        for (label, v) in visible_values(c) {
            if let Some(scheme) = c.typed.scheme_of(v) {
                let detail = TyPrinter::new(r, &c.typed.subst).with_gen_names(scheme.names.clone()).ty(&scheme.ty);
                let (kind, doc) = match v {
                    ValueRef::Def(d) => {
                        let di = r.def(d);
                        let kind = match di.kind {
                            crate::resolve::DefKind::Let => 21,
                            crate::resolve::DefKind::ImplMethod => 2,
                            _ => 3,
                        };
                        let file = c.sources.get(di.source);
                        let doc = docgen::doc_text(&docgen::attached(file, &r.modules[di.module].comments, r.item(d).span.start));
                        let doc = match r.fn_decl(d).and_then(FnDecl::c_symbol) {
                            Some(sym) => format!("{doc}\n\n`extern \"C\"` symbol `{sym}` (`Foreign`)").trim().to_string(),
                            None => doc,
                        };
                        (kind, doc)
                    }
                    ValueRef::Ctor(_) => (20, String::new()),
                    ValueRef::Op(_) => (23, String::new()),
                    ValueRef::Method(..) => (2, String::new()),
                    ValueRef::Builtin(_) => (3, "Built-in function.".to_string()),
                };
                values.insert(label, (detail, kind, doc));
            }
        }
        let scope = &r.scopes[r.entry_module()];
        for (label, kind) in scope
            .types
            .keys()
            .map(|k| (k, 22))
            .chain(scope.effects.keys().map(|k| (k, 8)))
            .chain(scope.traits.keys().map(|k| (k, 8)))
            .chain(scope.modules.keys().map(|k| (k, 9)))
        {
            let what = match kind {
                22 => "type",
                9 => "module",
                _ => "effect or trait",
            };
            values.entry(label.clone()).or_insert_with(|| (what.into(), kind, String::new()));
        }
        // Locals in scope, typed where the checker reached them (a body with
        // an error in it still offers its binders).
        for b in e.nodes.locals(offset) {
            let detail = c.typed.binder_types.get(&b.id).map(|ty| TyPrinter::new(r, &c.typed.subst).ty(ty)).unwrap_or_default();
            values.insert(b.name.clone(), (detail, 6, String::new()));
        }
        values
            .into_iter()
            .filter(|(label, _)| label.starts_with(prefix))
            .map(|(label, (detail, kind, documentation))| Completion { label, detail, kind, documentation })
            .collect()
    }
}

// ===========================================================================
// v1.2 editor queries: semantic tokens, inlay hints, signature help,
// references, configuration-file diagnostics.
// ===========================================================================

impl KerdDb {
    /// Semantic tokens for the open document `uri`: every lexer token and
    /// comment, classified by the checked program where it resolves (a
    /// parameter, a constructor, an effect...), split per line, sorted.
    pub fn semantic_tokens(&mut self, uri: &str) -> Vec<SemToken> {
        let Some(text) = self.files.get(uri).cloned() else {
            return vec![];
        };
        let classes = match self.query(uri) {
            Some(e) if e.checked.sources.get(e.checked.entry).text == text => Classes::of(e),
            _ => Classes::default(),
        };
        let lexed = crate::lexer::lex(&text, crate::span::SourceId(0));
        let mut raw: Vec<(usize, usize, u32, u32)> = Vec::new();
        for t in &lexed.trivia {
            use crate::lexer::TriviaKind;
            match t.kind {
                TriviaKind::LineComment | TriviaKind::Shebang => raw.push((t.span.start, t.span.end, Sem::Comment as u32, 0)),
                TriviaKind::DocComment => raw.push((t.span.start, t.span.end, Sem::Comment as u32, MOD_DOCUMENTATION)),
                TriviaKind::Whitespace => {}
            }
        }
        classify_tokens(&text, &lexed.tokens, &classes, &mut raw, 0);
        raw.sort();
        let mut cursor = LineCursor::new(&text);
        let mut out = Vec::new();
        let mut last_end = 0;
        for (start, end, ty, mods) in raw {
            let end = end.min(text.len());
            // Tokens never overlap; skip anything that would.
            if start < last_end || end <= start || !text.is_char_boundary(start) || !text.is_char_boundary(end) {
                continue;
            }
            last_end = end;
            let mut a = start;
            while a < end {
                let line_end = text[a..end].find('\n').map(|i| a + i).unwrap_or(end);
                let piece = text[a..line_end].trim_end_matches('\r');
                if !piece.is_empty() {
                    let (line, col) = cursor.advance(a);
                    out.push(SemToken { line, start: col, len: piece.encode_utf16().count(), ty, mods });
                }
                a = line_end + 1;
            }
        }
        out
    }

    /// Inferred-type hints in the byte range `lo..=hi`: `: T` after each
    /// unannotated `let`/`var` binder and ` ! {E}` after a function
    /// signature with no written effect row whose inferred row is not empty.
    pub fn inlay_hints(&mut self, uri: &str, lo: usize, hi: usize) -> Vec<InlayHint> {
        let Some(e) = self.query(uri) else {
            return vec![];
        };
        let c = &e.checked;
        let r = &c.resolved;
        let mut out = Vec::new();
        let inside = |at: usize| lo <= at && at <= hi;
        for (id, at) in &e.nodes.let_hints {
            if !inside(*at) {
                continue;
            }
            if let Some(ty) = c.typed.binder_types.get(id).or_else(|| c.typed.pat_types.get(id)) {
                out.push(InlayHint { offset: *at, label: format!(": {}", TyPrinter::new(r, &c.typed.subst).ty(ty)), kind: 1 });
            }
        }
        let row_hint = |ty: &Ty, names: Option<Vec<String>>| -> Option<String> {
            let Ty::Fn(_, _, row) = ty else { return None };
            let mut pr = TyPrinter::new(r, &c.typed.subst);
            if let Some(n) = names {
                pr = pr.with_gen_names(n);
            }
            let s = pr.row(row);
            (s != "{}").then(|| format!(" ! {s}"))
        };
        let module = r.entry_module();
        let source = &e.nodes.source;
        for item in &r.modules[module].ast.items {
            let ItemKind::Fn(f) = &item.kind else { continue };
            let Some(at) = row_hint_offset(source, f) else { continue };
            if f.ext.is_some() || !inside(at) {
                continue;
            }
            let def = r.defs.iter().find(|d| d.module == module && d.name == f.name && d.kind == crate::resolve::DefKind::Fn);
            if let Some(label) = def.and_then(|d| c.typed.schemes.get(&d.id)).and_then(|sc| row_hint(&sc.ty, Some(sc.names.clone()))) {
                out.push(InlayHint { offset: at, label, kind: 1 });
            }
        }
        for (id, at) in &e.nodes.local_fns {
            if let Some(label) = c.typed.binder_types.get(id).filter(|_| inside(*at)).and_then(|t| row_hint(t, None)) {
                out.push(InlayHint { offset: *at, label, kind: 1 });
            }
        }
        out.sort_by_key(|h| h.offset);
        out
    }

    /// A check to read the receiver of the `.` at `dot_pos` from, when the
    /// document's own check typed no expression ending there (`p.` alone,
    /// or a call `xs.push(` still being typed, does not parse): the text
    /// with the rest of that line replaced by a placeholder member. `None`
    /// when the document's own check has the receiver.
    fn receiver_check(&mut self, uri: &str, dot_pos: usize) -> Option<(Checked, Nodes)> {
        let e = self.query(uri)?;
        let text = &e.checked.sources.get(e.checked.entry).text;
        let recv_end = text.get(..dot_pos)?.trim_end_matches([' ', '\t']).len();
        if typed_expr_ending_at(&e.checked, &e.nodes, recv_end).is_some() {
            return None;
        }
        let line_end = text[dot_pos..].find('\n').map_or(text.len(), |i| dot_pos + i);
        let patched = format!("{}.{RECEIVER_PLACEHOLDER}{}", &text[..dot_pos], &text[line_end..]);
        let checked = self.check_once(uri, &patched, true).0;
        let nodes = entry_nodes(&checked);
        Some((checked, nodes))
    }

    /// The signature of the call whose argument list contains the position:
    /// a local or imported function, a builtin, an effect operation or an
    /// `extern "C"` declaration, with the argument the cursor is in.
    pub fn signature_help(&mut self, uri: &str, line: usize, col: usize) -> Option<SignatureHelp> {
        use crate::lexer::Tok;
        let text = self.files.get(uri)?.clone();
        let offset = byte_offset(&text, line, col)?;
        let lexed = crate::lexer::lex(&text, crate::span::SourceId(0));
        let toks = &tokens_into_interpolation(&text, &lexed.tokens, offset, 0);
        // Open brackets before the cursor: (token index, is a paren, commas).
        let mut stack: Vec<(usize, bool, usize)> = Vec::new();
        for (i, t) in toks.iter().enumerate() {
            if t.span.start >= offset || t.tok == Tok::Eof {
                break;
            }
            match t.tok {
                Tok::LParen => stack.push((i, true, 0)),
                Tok::LBracket | Tok::LBrace => stack.push((i, false, 0)),
                Tok::RParen | Tok::RBracket | Tok::RBrace => {
                    stack.pop();
                }
                Tok::Comma => {
                    if let Some(top) = stack.last_mut() {
                        top.2 += 1;
                    }
                }
                _ => {}
            }
        }
        let &(open, true, commas) = stack.last()? else { return None };
        // The callee path right before `(`: `f`, `util::f`, `Console::op`.
        let mut segs = Vec::new();
        let mut j = open;
        while j > 0 {
            let (Tok::Lower(n) | Tok::Upper(n)) = &toks[j - 1].tok else { break };
            segs.push(n.clone());
            j -= 1;
            if j > 0 && toks[j - 1].tok == Tok::ColonColon {
                j -= 1;
                continue;
            }
            break;
        }
        segs.reverse();
        let last = segs.last()?.clone();
        let name = segs.join("::");
        let is_dot = segs.len() == 1 && j > 0 && toks[j - 1].tok == Tok::Dot;
        let dot_pos = if is_dot { Some(toks[j - 1].span.start) } else { None };
        let view = dot_pos.and_then(|dp| self.receiver_check(uri, dp));
        let (c, nodes) = match &view {
            Some((c, nodes)) => (c, nodes),
            None => {
                let e = self.query(uri)?;
                (&e.checked, &e.nodes)
            }
        };
        let r = &c.resolved;
        let mut doc = String::new();
        let mut label = None;
        // A definition's parameter byte ranges, recorded as its label is
        // built; other labels are printed types, split at top-level commas.
        let mut spans = Vec::new();
        let mut resolved_val: Option<ValueRef> = None;
        // Whether a dot call passes its receiver as the callee's first
        // parameter (a capability's operation `h.op(...)` doesn't).
        let mut receiver_param = false;
        if let Some(dp) = dot_pos {
            // `xs.push(|1)` shows the receiver's dot-call target, never an
            // unrelated free function of the same name.
            let call_at = toks[open].span.start;
            let dot_target = nodes
                .nodes
                .iter()
                .filter(|n| contains(n.span, call_at))
                .min_by_key(|n| n.span.len())
                .and_then(|n| {
                    c.typed.dot_calls.get(&n.id).map(|dc| match *dc {
                        crate::infer::DotCall::Fn(v) => v,
                        crate::infer::DotCall::Method(t, i) => ValueRef::Method(t, i),
                    })
                });
            // `h.op(|)`: the operation the callee `h.op` resolved to.
            let cap_op = || {
                nodes.nodes.iter().filter(|n| n.span.end == call_at).find_map(|n| match c.typed.insts.get(&n.id) {
                    Some(crate::infer::Inst { target: crate::infer::Target::Value(v @ ValueRef::Op(_)), .. }) => Some(*v),
                    _ => None,
                })
            };
            let (v, receiver) = if let Some(v) = dot_target {
                (v, true)
            } else if let Some(v) = cap_op() {
                (v, false)
            } else {
                let recv = receiver_type(c, nodes, dp)?;
                let z = c.typed.subst.zonk(&recv);
                (dot_call_candidates(c, &z).get(&last).copied()?, true)
            };
            (resolved_val, receiver_param) = (Some(v), receiver);
        } else if segs.len() == 1 {
            if let Some(b) = nodes.locals(offset).into_iter().rev().find(|b| b.name == name) {
                if let Some(ty) = c.typed.binder_types.get(&b.id) {
                    label = Some(format!("{name}{}", TyPrinter::new(r, &c.typed.subst).ty(ty)));
                }
            }
        }
        if label.is_none() {
            let v = match resolved_val {
                Some(v) => v,
                None => *visible_values(c).get(&name)?,
            };
            match v {
                ValueRef::Def(d) if r.fn_decl(d).is_some() => {
                    let f = r.fn_decl(d)?;
                    let (sig, ps) = crate::tools::signature_params(c, d);
                    let prefix = if f.ext.is_some() { "extern \"C\" " } else { "" };
                    spans = ps.into_iter().map(|(a, z)| (a + prefix.len(), z + prefix.len())).collect();
                    label = Some(format!("{prefix}{sig}"));
                    let di = r.def(d);
                    let attached = docgen::doc_text(&docgen::attached(c.sources.get(di.source), &r.modules[di.module].comments, r.item(d).span.start));
                    doc = [def_facts(c, d).0, attached].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n\n");
                }
                _ => {
                    let sc = scheme(c, v)?;
                    label = Some(format!("{last}{}", TyPrinter::new(r, &c.typed.subst).with_gen_names(sc.names.clone()).ty(&sc.ty)));
                }
            }
        }
        let label = label?;
        let params = if spans.is_empty() {
            let open_at = label.find(&format!("{last}("))? + last.len();
            split_params(&label, open_at)?
        } else {
            spans
        };
        let active_parameter = (commas + usize::from(receiver_param)).min(params.len().saturating_sub(1));
        Some(SignatureHelp { label, params, doc, active_parameter })
    }

    /// Every use of the definition or local at the position, in all open
    /// Ker documents (a local's only in its own), plus its declaration when
    /// `include_declaration`.
    pub fn references(&mut self, uri: &str, line: usize, col: usize, include_declaration: bool) -> Vec<Location> {
        let target = {
            let Some(e) = self.query(uri) else { return vec![] };
            let file = e.checked.sources.get(e.checked.entry);
            let Some(offset) = byte_offset(&file.text, line, col) else { return vec![] };
            if let Some(s) = e.symbols.iter().find(|s| contains(s.selection_span, offset)) {
                Target::Named { uri: uri.into(), name: s.name.clone(), member: None, fallback: s.selection_span }
            } else if let Some(t) = type_ref_at(e, offset) {
                t
            } else {
                match e.nodes.at(offset).and_then(|n| target_for(e, n.id)) {
                    Some(t) => t,
                    None => return vec![],
                }
            }
        };
        let uris: Vec<String> = match &target {
            Target::Local(_) => vec![uri.to_string()],
            Target::Named { .. } => self.files.keys().filter(|u| !is_config_uri(u)).cloned().collect(),
        };
        let mut decl = match &target {
            Target::Local(span) => Some(Location { uri: uri.into(), span: *span }),
            Target::Named { .. } => None,
        };
        let mut out = Vec::new();
        for u in uris {
            let Some(e) = self.query(&u) else { continue };
            for n in &e.nodes.nodes {
                if target_for(e, n.id).is_some_and(|t| t.same(&target)) && !e.nodes.binders.contains_key(&n.id) {
                    out.push(Location { uri: u.clone(), span: name_tail(&e.nodes.source, n.span) });
                }
            }
            for ((src, sp), t) in &e.checked.typed.type_refs {
                if *src == e.checked.entry && type_target(e, *t).is_some_and(|t| t.same(&target)) {
                    out.push(Location { uri: u.clone(), span: name_tail(&e.nodes.source, *sp) });
                }
            }
            if let Target::Named { uri: tu, name, member: None, .. } = &target {
                if *tu == u {
                    if let Some(s) = e.symbols.iter().find(|s| &s.name == name) {
                        decl = Some(Location { uri: u.clone(), span: s.selection_span });
                    }
                }
            }
        }
        if let Some(d) = decl {
            out.retain(|l| *l != d);
            if include_declaration {
                out.insert(0, d);
            }
        }
        let mut seen = BTreeSet::new();
        out.retain(|l| seen.insert((l.uri.clone(), l.span.start, l.span.end)));
        out
    }

    /// Diagnostics of an open package configuration file (`ker.toml`,
    /// `ker.caps`, `trust.ker`): its own syntax and structure, then (inside
    /// an authorized root only) the package phase's error when it concerns
    /// this file. `None` when `uri` is not such a file.
    pub fn config_diagnostics(&mut self, uri: &str) -> Option<Vec<ConfigDiagnostic>> {
        use crate::pkg::{caps, manifest};
        let file = uri.rsplit('/').next()?;
        let text = self.files.get(uri)?.clone();
        let parsed = match file {
            manifest::MANIFEST_FILE => manifest::parse_manifest_named(file, &text).map(|_| ()),
            caps::CAPS_FILE => caps::parse_caps(&text).map(|_| ()),
            caps::TRUST_FILE => caps::parse_trust(&text).map(|_| ()),
            _ => return None,
        };
        if let Err(e) = parsed {
            return Some(vec![config_diagnostic(&text, &e)]);
        }
        // The package phase reads the disk: only inside an authorized root.
        let Some(local) = self.confine.path(uri) else { return Some(vec![]) };
        let dir = std::path::Path::new(&local).parent()?.to_path_buf();
        let overlay = self.overlay();
        let mani = dir.join(manifest::MANIFEST_FILE);
        let (mtext, _) = crate::pkg::with_inputs_confined(overlay.clone(), self.confine.canonical_roots(), || crate::pkg::read_text(&mani, "E_IO").ok());
        let Some(mtext) = mtext else { return Some(vec![]) };
        let name = manifest::parse_manifest(&mtext).map(|m| m.name).unwrap_or_default();
        let root = PkgRoot { uri_prefix: dir_uri(uri, std::path::Path::new(&local), &dir), dir, name, tests: false };
        let setup = self.setup_for(&root, &overlay);
        Some(match &setup.error {
            Some(e) if concerns(e, file) => vec![config_diagnostic(&text, e)],
            _ => vec![],
        })
    }
}

/// Where an inferred effect-row hint goes for a function with no written
/// row: after its return type, or after the `)` of its parameters.
fn row_hint_offset(source: &str, f: &FnDecl) -> Option<usize> {
    if f.row.is_some() {
        return None;
    }
    if f.ret.is_some() || f.params_end > 0 {
        return Some(f.signature_end());
    }
    let from = f.signature_end();
    let close = source.get(from..f.span.end)?.find(')')?;
    Some(from + close + 1)
}

/// Does the package-phase error `e` concern the configuration file `file`?
fn concerns(e: &crate::pkg::PkgError, file: &str) -> bool {
    use crate::pkg::{caps, manifest};
    if let Some(f) = &e.file {
        return std::path::Path::new(f).file_name().is_some_and(|n| n == file);
    }
    let owner = if e.code.starts_with("E_CAPS") || e.code.starts_with("E_NATIVEFFI") || e.code.starts_with("E_GRANT") {
        caps::CAPS_FILE
    } else if e.code.starts_with("E_TRUST") {
        caps::TRUST_FILE
    } else if ["E_MANIFEST", "E_NATIVE", "E_TOML", "E_DEP", "E_WORKSPACE", "E_PACKAGE"].iter().any(|p| e.code.starts_with(p)) {
        manifest::MANIFEST_FILE
    } else {
        return false;
    };
    owner == file
}

/// A configuration-file diagnostic at `e`'s position (1-based in
/// [`crate::pkg::PkgError`]), else at the `[grant.<dep>]` table a message
/// names, else at the top of the file.
fn config_diagnostic(text: &str, e: &crate::pkg::PkgError) -> ConfigDiagnostic {
    let (mut line, mut col) = (e.line.saturating_sub(1), e.col.saturating_sub(1));
    if e.line == 0 {
        let named = e.message.split('`').skip(1).step_by(2);
        for n in named {
            if let Some(i) = text.lines().position(|l| l.trim_start().starts_with(&format!("[grant.{n}]"))) {
                line = i;
                col = 0;
                break;
            }
        }
    }
    ConfigDiagnostic { code: e.code.to_string(), message: e.message.clone(), line, col }
}

/// The last `::` segment of a path expression's span (a reference to
/// `util::inc` highlights `inc`).
fn name_tail(text: &str, span: Span) -> Span {
    let Some(s) = text.get(span.start..span.end) else { return span };
    // A constructor pattern's name ends at its fields: `Some(x)`, `P { x }`.
    let end = s.find(|c: char| c == '(' || c == '{' || c.is_whitespace()).unwrap_or(s.len());
    match s[..end].rfind("::") {
        Some(i) => Span::new(span.start + i + 2, span.start + end),
        None => Span::new(span.start, span.start + end),
    }
}

/// `toks` with the interpolated string holding `offset` (if any) replaced by
/// the tokens of the `{expr}` around the cursor, behind an opening brace so
/// the call outside the string is not taken for the one inside it.
fn tokens_into_interpolation(text: &str, toks: &[crate::lexer::Token], offset: usize, depth: usize) -> Vec<crate::lexer::Token> {
    use crate::lexer::{InterpTok, Tok, Token};
    let mut out = Vec::with_capacity(toks.len());
    for t in toks {
        if let Tok::Interp(parts) = &t.tok {
            if t.span.start < offset && offset < t.span.end && depth < crate::lexer::MAX_INTERP_NESTING {
                if let Some(span) = parts.iter().find_map(|p| match p {
                    InterpTok::Expr(s) if s.start <= offset && offset <= s.end => Some(*s),
                    _ => None,
                }) {
                    out.push(Token { tok: Tok::LBrace, span: crate::span::Span::new(span.start.saturating_sub(1), span.start) });
                    let inner = crate::lexer::lex_range(text, span.start, span.end, crate::span::SourceId(0));
                    out.extend(tokens_into_interpolation(text, &inner.tokens, offset, depth + 1));
                    return out;
                }
            }
        }
        out.push(t.clone());
    }
    out
}

/// The parameters of a signature label: each byte range between the
/// top-level commas of the parenthesised list opening at `open`.
fn split_params(label: &str, open: usize) -> Option<Vec<(usize, usize)>> {
    let bytes = label.as_bytes();
    if bytes.get(open) != Some(&b'(') {
        return None;
    }
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = open + 1;
    let trim = |a: usize, b: usize| -> (usize, usize) {
        let s = &label[a..b];
        let lead = s.len() - s.trim_start().len();
        let tail = s.len() - s.trim_end().len();
        (a + lead, b - tail)
    };
    for (i, &b) in bytes.iter().enumerate().skip(open + 1) {
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' if depth > 0 => depth -= 1,
            b')' => {
                let (a, z) = trim(start, i);
                if z > a {
                    out.push((a, z));
                }
                return Some(out);
            }
            b',' if depth == 0 => {
                out.push(trim(start, i));
                start = i + 1;
            }
            _ => {}
        }
    }
    None
}

/// Hover facts of a definition: its effect row and totality and, for an
/// `extern "C"` function, its `Foreign` authority and `trust.ker` status.
/// Also whether it is foreign.
fn def_facts(c: &Checked, d: crate::resolve::DefId) -> (String, bool) {
    let r = &c.resolved;
    let Some(f) = r.fn_decl(d) else { return (String::new(), false) };
    let mut lines = Vec::new();
    if let Some(sc) = c.typed.schemes.get(&d) {
        if let Ty::Fn(_, _, row) = &sc.ty {
            let row = TyPrinter::new(r, &c.typed.subst).with_gen_names(sc.names.clone()).row(row);
            lines.push(if row == "{}" { "**Effects:** none (pure)".to_string() } else { format!("**Effects:** `{row}`") });
        }
    }
    lines.push(if f.is_total { "**Totality:** `total` (checked to terminate)".to_string() } else { "**Totality:** partial (not declared `total`)".to_string() });
    if let Some(sym) = f.c_symbol() {
        lines.push(format!("**Foreign:** `extern \"C\"` symbol `{sym}`; runs C code with the whole process's authority (`Foreign` effect; the package needs `NativeFFI`)"));
        let certs: Vec<_> = r.foreign.trusted.values().filter(|t| t.extern_def == d).collect();
        if certs.is_empty() {
            lines.push("**Trust:** uncertified (no `trust.ker` record)".to_string());
        }
        for t in certs {
            lines.push(format!("**Trust:** wrapped by a `trusted pure` record in `trust.ker` (package `{}`{})", t.package, if t.thread_safe { ", thread-safe" } else { "" }));
        }
    }
    if let Some(t) = r.foreign.trusted.get(&d) {
        lines.push(format!("**Trust:** `trusted pure` wrapper of `extern \"C\"` `{}`, certified in `trust.ker`{}", t.symbol, if t.thread_safe { " (thread-safe)" } else { "" }));
    }
    (lines.join("  \n"), f.ext.is_some())
}

/// [`def_facts`] for a top-level item of `module`; foreign handle types too.
fn item_facts(c: &Checked, item: &Item, module: usize) -> (String, bool) {
    match &item.kind {
        ItemKind::Fn(f) => match c.resolved.defs.iter().find(|d| d.module == module && d.name == f.name && d.kind == crate::resolve::DefKind::Fn) {
            Some(d) => def_facts(c, d.id),
            None => (String::new(), f.ext.is_some()),
        },
        ItemKind::Type(t) => match &t.ext {
            Some(x) => (format!("**Foreign handle:** an opaque `extern \"C\"` handle (`!Send`, `!Data`, `!Eq`) released by `{}` exactly once", x.drop), true),
            None => (String::new(), false),
        },
        _ => (String::new(), false),
    }
}

/// Monotonic byte offset to LSP `(line, utf16_col)` cursor, scanning each byte
/// of the document at most once across sorted semantic tokens.
struct LineCursor<'a> {
    text: &'a str,
    byte: usize,
    line: usize,
    col: usize,
}

impl<'a> LineCursor<'a> {
    fn new(text: &'a str) -> Self {
        Self { text, byte: 0, line: 0, col: 0 }
    }

    fn advance(&mut self, offset: usize) -> (usize, usize) {
        debug_assert!(offset >= self.byte);
        while self.byte < offset {
            if let Some(nl) = self.text[self.byte..offset].find('\n') {
                self.line += 1;
                self.col = 0;
                self.byte += nl + 1;
            } else {
                let mut seg = &self.text[self.byte..offset];
                if matches!(self.text.as_bytes().get(offset), None | Some(b'\n')) {
                    seg = seg.strip_suffix('\r').unwrap_or(seg);
                }
                self.col += seg.encode_utf16().count();
                self.byte = offset;
            }
        }
        (self.line, self.col)
    }
}

/// How the checked program classifies source positions for semantic
/// tokens.
#[derive(Default)]
struct Classes {
    /// Declarations by exact span.
    decls: HashMap<(usize, usize), (u32, u32)>,
    /// Resolved uses by the end offset of their node (smallest node wins).
    uses: HashMap<usize, (usize, u32, u32)>,
    interfaces: std::collections::HashSet<String>,
}

impl Classes {
    fn of(e: &Entry) -> Classes {
        let c = &e.checked;
        let r = &c.resolved;
        let mut out = Classes::default();
        for s in &e.symbols {
            let ty = match s.kind.as_str() {
                "fn" => (Sem::Function, MOD_DECLARATION),
                "effect" | "trait" => (Sem::Interface, MOD_DECLARATION),
                "let" => (Sem::Variable, MOD_DECLARATION | MOD_READONLY),
                _ => (Sem::Type, MOD_DECLARATION),
            };
            out.decls.insert((s.selection_span.start, s.selection_span.end), (ty.0 as u32, ty.1));
        }
        for b in e.nodes.binders.values() {
            let ty = if e.nodes.params.contains(&b.id) { Sem::Parameter } else { Sem::Variable };
            out.decls.entry((b.span.start, b.span.end)).or_insert((ty as u32, MOD_DECLARATION));
        }
        for n in &e.nodes.nodes {
            let Some(res) = r.res.get(&n.id) else { continue };
            let (ty, mods) = match res {
                Res::Local(id) if e.nodes.params.contains(&id.0) => (Sem::Parameter, 0),
                Res::Local(_) => (Sem::Variable, 0),
                Res::Value(ValueRef::Def(d)) => {
                    let di = r.def(*d);
                    let lib = if di.is_std { MOD_DEFAULT_LIBRARY } else { 0 };
                    match di.kind {
                        crate::resolve::DefKind::Let => (Sem::Variable, MOD_READONLY | lib),
                        _ => (Sem::Function, lib),
                    }
                }
                Res::Value(ValueRef::Ctor(_)) => (Sem::EnumMember, 0),
                Res::Value(ValueRef::Op(_)) | Res::Value(ValueRef::Method(..)) => (Sem::Function, 0),
                Res::Value(ValueRef::Builtin(_)) => (Sem::Function, MOD_DEFAULT_LIBRARY),
            };
            let len = n.span.len();
            let slot = out.uses.entry(n.span.end).or_insert((usize::MAX, 0, 0));
            if len < slot.0 {
                *slot = (len, ty as u32, mods);
            }
        }
        // Effects (host effects and the `Console` row alias included) and
        // traits, by name and by any visible alias.
        let scope = &r.scopes[r.entry_module()];
        out.interfaces.extend(scope.effects.keys().cloned());
        out.interfaces.extend(scope.traits.keys().cloned());
        out.interfaces.extend(r.effects.iter().map(|x| x.name.clone()));
        out.interfaces.extend(r.row_aliases.iter().map(|x| x.name.clone()));
        out.interfaces.extend(r.traits.iter().map(|x| x.name.clone()));
        out
    }
}

/// Classify lexer tokens into `out` as `(start, end, type, modifiers)`;
/// an interpolated string is split into its literal pieces and the
/// expressions inside, lexed in place.
fn classify_tokens(text: &str, toks: &[crate::lexer::Token], classes: &Classes, out: &mut Vec<(usize, usize, u32, u32)>, depth: usize) {
    use crate::lexer::{InterpTok, Tok};
    let mut attribute_name = None;
    let mut after_attribute = 0;
    for (i, t) in toks.iter().enumerate() {
        let prev = i.checked_sub(1).map(|p| &toks[p].tok);
        let next = toks.get(i + 1).map(|n| &n.tok);
        let (s, e) = (t.span.start, t.span.end);
        let class: Option<(Sem, u32)> = match &t.tok {
            Tok::Kw(_) | Tok::Bool(_) => Some((Sem::Keyword, 0)),
            Tok::Int(_) | Tok::BigInt(_) | Tok::Float(_) => Some((Sem::Number, 0)),
            Tok::Str(_) => Some((Sem::Str, 0)),
            Tok::Hole(_) => Some((Sem::Variable, 0)),
            // Keep compact multiplication (`a@b`) from coloring both
            // the operator and the right operand as an annotation.
            Tok::At if matches!(next, Some(Tok::Lower(_)))
                && !matches!(toks.get(i + 2).map(|t| &t.tok), Some(Tok::ColonColon))
                && !classes.uses.contains_key(&toks[i + 1].span.end)
                && (i == after_attribute || !prev.is_some_and(Tok::ends_value) || text[toks[i - 1].span.end..s].contains('\n')) =>
            {
                attribute_name = Some(i + 1);
                after_attribute = i + 2;
                // Attribute arguments are literals, with no nested calls.
                if matches!(toks.get(i + 2).map(|t| &t.tok), Some(Tok::LParen)) {
                    if let Some(end) = toks[i + 3..].iter().take_while(|t| t.tok != Tok::At).position(|t| t.tok == Tok::RParen) {
                        after_attribute = i + 4 + end;
                    }
                }
                Some((Sem::Decorator, 0))
            }
            Tok::At => Some((Sem::Operator, 0)),
            Tok::Interp(parts) => {
                let mut cursor = s;
                for p in parts {
                    if let InterpTok::Expr(span) = p {
                        if span.start > cursor {
                            out.push((cursor, span.start, Sem::Str as u32, 0));
                        }
                        if depth < crate::lexer::MAX_INTERP_NESTING {
                            let inner = crate::lexer::lex_range(text, span.start, span.end, crate::span::SourceId(0));
                            classify_tokens(text, &inner.tokens, classes, out, depth + 1);
                        }
                        cursor = span.end;
                    }
                }
                if e > cursor {
                    out.push((cursor, e, Sem::Str as u32, 0));
                }
                None
            }
            Tok::Lower(w) | Tok::Upper(w) => {
                let upper = matches!(t.tok, Tok::Upper(_));
                Some(if attribute_name == Some(i) {
                    (Sem::Decorator, 0)
                } else if let Some((ty, m)) = classes.decls.get(&(s, e)) {
                    (sem_from(*ty), *m)
                } else if let Some((_, ty, m)) = classes.uses.get(&e) {
                    (sem_from(*ty), *m)
                } else if upper && classes.interfaces.contains(w) {
                    (Sem::Interface, 0)
                } else if upper {
                    (Sem::Type, 0)
                } else if next == Some(&Tok::ColonColon) {
                    (Sem::Namespace, 0)
                } else if prev == Some(&Tok::Dot) {
                    (Sem::Property, 0)
                } else if crate::lexer::CONTEXTUAL_KEYWORDS.contains(&w.as_str()) || w == "itest" {
                    (Sem::Keyword, 0)
                } else if next == Some(&Tok::LParen) {
                    (Sem::Function, 0)
                } else {
                    (Sem::Variable, 0)
                })
            }
            Tok::Arrow
            | Tok::FatArrow
            | Tok::Eq
            | Tok::EqEq
            | Tok::Ne
            | Tok::Lt
            | Tok::Le
            | Tok::Gt
            | Tok::Ge
            | Tok::Plus
            | Tok::Minus
            | Tok::Star
            | Tok::Slash
            | Tok::PlusPlus
            | Tok::PipeGt
            | Tok::Bar
            | Tok::Bang
            | Tok::Percent
            | Tok::PlusEq
            | Tok::MinusEq
            | Tok::StarEq
            | Tok::SlashEq
            | Tok::LArrow
            | Tok::Question
            | Tok::DotDot => Some((Sem::Operator, 0)),
            _ => None,
        };
        if let Some((ty, mods)) = class {
            if e > s {
                out.push((s, e, ty as u32, mods));
            }
        }
    }
}

fn sem_from(i: u32) -> Sem {
    [
        Sem::Namespace,
        Sem::Type,
        Sem::EnumMember,
        Sem::Interface,
        Sem::Function,
        Sem::Parameter,
        Sem::Variable,
        Sem::Property,
        Sem::Keyword,
        Sem::Decorator,
        Sem::Comment,
        Sem::Str,
        Sem::Number,
        Sem::Operator,
    ]
    .get(i as usize)
    .copied()
    .unwrap_or(Sem::Variable)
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

/// The LSP position of byte `offset` (see [`LineIndex::utf16_position`]);
/// for several positions in one text, index it once.
pub fn position(text: &str, offset: usize) -> (usize, usize) {
    LineIndex::new(text).utf16_position(text, offset)
}

fn contains(span: Span, offset: usize) -> bool {
    span.start <= offset && offset < span.end
}

/// The member [`KerdDb::receiver_check`] puts after a dot.
const RECEIVER_PLACEHOLDER: &str = "ker_receiver_placeholder";

/// The nodes of a check's entry module.
fn entry_nodes(checked: &Checked) -> Nodes {
    let mut nodes = Nodes { source: checked.sources.get(checked.entry).text.clone(), ..Nodes::default() };
    for item in &checked.resolved.modules[checked.resolved.entry_module()].ast.items {
        nodes.item(item);
    }
    nodes
}

/// The type of the receiver before the `.` at `dot_pos`: the checked
/// expression ending there, else the local or global it names.
fn receiver_type(c: &Checked, nodes: &Nodes, dot_pos: usize) -> Option<Ty> {
    let text = &c.sources.get(c.entry).text;
    let recv_end = text.get(..dot_pos)?.trim_end_matches([' ', '\t']).len();
    if let Some(ty) = typed_expr_ending_at(c, nodes, recv_end) {
        return Some(ty.clone());
    }
    let toks = crate::lexer::lex(&text[..recv_end], crate::span::SourceId(0)).tokens;
    let crate::lexer::Tok::Lower(name) = &toks.iter().rev().find(|t| t.tok != crate::lexer::Tok::Eof)?.tok else { return None };
    if let Some(b) = nodes.locals(dot_pos).into_iter().rev().find(|b| b.name == *name) {
        return c.typed.binder_types.get(&b.id).cloned();
    }
    visible_values(c).get(name).and_then(|v| c.typed.scheme_of(*v)).map(|sc| sc.ty.clone())
}

/// The type of the largest checked expression ending at byte `end`.
fn typed_expr_ending_at<'c>(c: &'c Checked, nodes: &Nodes, end: usize) -> Option<&'c Ty> {
    nodes.nodes.iter().filter(|n| n.span.end == end).max_by_key(|n| n.span.len()).and_then(|n| c.typed.expr_types.get(&n.id))
}

/// The fields of a receiver of type `recv` and what a dot call on it can
/// reach: label, then detail, LSP kind and documentation.
fn dot_completions(c: &Checked, recv: &Ty) -> BTreeMap<String, (String, i64, String)> {
    let r = &c.resolved;
    let mut items = BTreeMap::new();
    let z = c.typed.subst.zonk(recv);
    let mut pr = TyPrinter::new(r, &c.typed.subst);
    match &z {
        Ty::Con(TyCon::Adt(tid), args) => {
            let ti = r.ty(*tid);
            if !ti.opaque || ti.module == r.entry_module() {
                if let [cid] = ti.ctors.as_slice() {
                    if let Some(names) = &r.ctor(*cid).field_names {
                        let ftys = match c.typed.ctor_schemes[cid.index()].ty.instantiate(args) {
                            Ty::Fn(ps, _, _) => ps,
                            _ => vec![],
                        };
                        for (idx, fname) in names.iter().enumerate() {
                            let detail = ftys.get(idx).map(|t| pr.ty(t)).unwrap_or_default();
                            items.insert(fname.clone(), (detail, 5, String::new()));
                        }
                    }
                }
            }
        }
        Ty::Record(row) => {
            let (fields, _) = row.row_parts();
            for (fname, fargs) in fields {
                let detail = fargs.first().map(|t| pr.ty(t)).unwrap_or_default();
                items.insert(fname, (detail, 5, String::new()));
            }
        }
        _ => {}
    }
    for (name, v) in dot_call_candidates(c, &z) {
        if let Some(sc) = c.typed.scheme_of(v) {
            let detail = TyPrinter::new(r, &c.typed.subst).with_gen_names(sc.names.clone()).ty(&sc.ty);
            let kind = match v {
                ValueRef::Method(..) => 2,
                _ => 3,
            };
            items.entry(name).or_insert((detail, kind, String::new()));
        }
    }
    items
}

/// Functions and trait methods callable as `x.f(...)` on a receiver of type
/// `z`: those of the scopes the checker looks a dot call up in
/// ([`crate::resolve::Resolved::dot_call_scopes`]) whose first parameter
/// can take `z`, and the trait methods in scope.
fn dot_call_candidates(c: &Checked, z: &Ty) -> BTreeMap<String, ValueRef> {
    let r = &c.resolved;
    let entry = r.entry_module();
    let (scopes, std_builtins) = r.dot_call_scopes(z, entry);
    let head_matches = |p: &Ty| match (z, p) {
        (_, Ty::Gen(_) | Ty::Var(_)) => true,
        (Ty::Con(a, _), Ty::Con(b, _)) => a == b,
        (Ty::Tuple(a), Ty::Tuple(b)) => a.len() == b.len(),
        _ => false,
    };
    let takes_z = |v: ValueRef| matches!(c.typed.scheme_of(v).map(|s| &s.ty), Some(Ty::Fn(ps, _, _)) if ps.first().is_some_and(head_matches));
    let builtins = r.scopes[r.std_module].values.iter().filter(|_| std_builtins).filter(|(_, v)| matches!(v, ValueRef::Builtin(_)));
    let mut out = BTreeMap::new();
    for (name, &v) in scopes.iter().flat_map(|sc| sc.values.iter()).chain(builtins) {
        let callable = match v {
            ValueRef::Def(d) => matches!(r.def(d).kind, crate::resolve::DefKind::Fn),
            ValueRef::Builtin(_) => true,
            _ => false,
        };
        if callable && takes_z(v) {
            out.entry(name.clone()).or_insert(v);
        }
    }
    for (name, &v) in &r.scopes[entry].values {
        if matches!(v, ValueRef::Method(..)) {
            out.entry(name.clone()).or_insert(v);
        }
    }
    out
}

pub(crate) fn visible_values(c: &Checked) -> BTreeMap<String, ValueRef> {
    let r = &c.resolved;
    let scope = &r.scopes[r.entry_module()];
    let mut values: BTreeMap<_, _> = scope.values.iter().map(|(n, v)| (n.clone(), *v)).collect();
    for (qual, modu) in &scope.modules {
        let s = match modu {
            ModRef::Module(i) => r.visible_exports(r.entry_module(), *i),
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

impl Target {
    /// The same binder or definition (member included)?
    fn same(&self, other: &Target) -> bool {
        match (self, other) {
            (Target::Local(a), Target::Local(b)) => a == b,
            (Target::Named { uri: u1, name: n1, member: m1, .. }, Target::Named { uri: u2, name: n2, member: m2, .. }) => u1 == u2 && n1 == n2 && m1 == m2,
            _ => false,
        }
    }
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
    let ctor = |c: crate::ids::CtorId| {
        let ct = r.ctor(c);
        let ti = r.ty(ct.type_id);
        let is_struct = ti.def.is_some_and(|d| matches!(r.item(d).kind, ItemKind::Struct(_)));
        def(ti.def?, (!is_struct).then(|| ct.name.clone()), Some(ct.span))
    };
    if let Some(binder) = e.nodes.binders.get(&id) {
        return Some(Target::Local(binder.span));
    }
    if let Some(&c) = r.pat_ctor.get(&id) {
        return ctor(c);
    }
    match r.res.get(&id)? {
        Res::Local(id) => e.nodes.binders.get(&id.0).map(|b| Target::Local(b.span)),
        Res::Value(ValueRef::Def(d)) => def(*d, None, None),
        Res::Value(ValueRef::Ctor(c)) => ctor(*c),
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

/// The declaration of the type named at `offset` in the entry file, as the
/// checker resolved it.
fn type_ref_at(e: &Entry, offset: usize) -> Option<Target> {
    let entry = e.checked.entry;
    let (_, t) = e.checked.typed.type_refs.iter().find(|((src, sp), _)| *src == entry && contains(*sp, offset))?;
    type_target(e, *t)
}

fn type_target(e: &Entry, t: crate::resolve::TypeRef) -> Option<Target> {
    let c = &e.checked;
    let r = &c.resolved;
    let def_id = match t {
        crate::resolve::TypeRef::Type(tid) => r.ty(tid).def?,
        crate::resolve::TypeRef::Alias(aid) => r.aliases[aid.index()].def,
    };
    let d = r.def(def_id);
    let f = c.sources.get(d.source);
    let item = r.item(d.id);
    Some(Target::Named {
        uri: f.name.clone(),
        name: item.kind.name(),
        member: None,
        fallback: docgen::item_info(item).map(|(_, _, s)| s).unwrap_or(d.span),
    })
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
    /// v1.2: binders that are function or lambda parameters.
    params: std::collections::HashSet<NodeId>,
    /// v1.2: unannotated `let x = ...` / `var x = ...` binders, with the
    /// offset an inferred `: T` hint goes at.
    let_hints: Vec<(NodeId, usize)>,
    /// v1.2: local `fn`s without a written effect row (binder, the offset
    /// right after the signature).
    local_fns: Vec<(NodeId, usize)>,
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
                self.binder(p.id, n, self.name_span(Span::new(sub.span.end, p.span.end), n), scope);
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
            self.params.insert(p.id);
            if let Some(pat) = &p.pat {
                self.params.insert(pat.id);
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
                Stmt::Let { pat, value, ty, .. } => {
                    self.expr(value);
                    self.pat(pat, scope);
                    if ty.is_none() && matches!(pat.kind, PatKind::Var(_)) {
                        self.let_hints.push((pat.id, pat.span.end));
                    }
                }
                Stmt::Var {
                    id,
                    name,
                    name_span,
                    value,
                    ty,
                    ..
                } => {
                    self.expr(value);
                    self.binder(*id, name, *name_span, scope);
                    if ty.is_none() {
                        self.let_hints.push((*id, name_span.end));
                    }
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
                    if let Some(at) = row_hint_offset(&self.source, f) {
                        self.local_fns.push((f.id, at));
                    }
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
            Field(a, ..) | Unary(_, a) | Ascribe(a, _) | Assert(a) | Try(a) | NamedArg { value: a, .. } => self.expr(a),
            Comprehension { binders, body, .. } => {
                for p in binders {
                    self.pat(p, body.span);
                }
                self.expr(body);
            }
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
