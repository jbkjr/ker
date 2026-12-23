//! Content-tree digests, `ker.lock`, and the dependency graph resolver.
//!
//! * [`compute_tree_digest`] hashes a package's source tree (every
//!   regular file, sorted by relative path, skipping build output and
//!   hidden directories) with SHA-256. Symlinks are rejected: a package's
//!   content must be exactly what is on disk under its root.
//! * [`Lockfile`] pins each package's name, version, source and tree
//!   digest. Serialization is deterministic (sorted) and round-trips.
//! * [`resolve_workspace`] walks `path`, local-registry-mirror and vendored
//!   `git` dependencies from a root package, rejects cycles
//!   (`E_DEP_CYCLE`) and conflicting sources (`E_DEP_CONFLICT`), and
//!   returns a deterministic topological build order (dependencies first).
//!   Nothing is fetched and nothing is executed.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

use super::manifest::{load_manifest, parse_toml, toml_quote, toml_str_array, want_str, want_str_array, DepSource, Dependency, GitRef, Manifest, Semver, TomlDoc};
use super::{is_sha256_digest, HashBuf, PkgError, PkgResult};
use crate::json::Json;
use crate::sha256::{sha256, to_hex};

pub const LOCK_FILE: &str = "ker.lock";
pub const LOCK_VERSION: i64 = 1;

/// Directories never part of a package's content.
const SKIP_DIRS: &[&str] = &["target", "ker-target"];

/// Files never part of a package's content (derived state).
const SKIP_FILES: &[&str] = &[LOCK_FILE];

/// Is `name`, as a top-level directory of a package, build output rather
/// than package content (so no `[native]` path may point into it)?
pub fn is_skipped_root_dir(name: &str) -> bool {
    SKIP_DIRS.contains(&name)
}

// ===========================================================================
// Tree digest
// ===========================================================================

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> PkgResult<()> {
    if !super::input_allowed(dir) {
        return Err(PkgError::new("E_TREE_IO", format!("{}: outside the authorized workspace", dir.display())));
    }
    let rd = std::fs::read_dir(dir).map_err(|e| PkgError::new("E_TREE_IO", format!("{}: {}", dir.display(), e)))?;
    for entry in rd {
        let entry = entry.map_err(|e| PkgError::new("E_TREE_IO", format!("{}: {}", dir.display(), e)))?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        let meta = std::fs::symlink_metadata(&path).map_err(|e| PkgError::new("E_TREE_IO", format!("{}: {}", path.display(), e)))?;
        if meta.file_type().is_symlink() {
            return Err(PkgError::new("E_TREE_SYMLINK", format!("{} is a symlink; package trees must contain only regular files", path.display())));
        }
        if meta.is_dir() {
            // Build output is skipped only at the package root: a
            // `src/target/` directory holds modules the loader reads, so it
            // is part of the package's content (audit A5 / F-B1).
            if name.starts_with('.') || (dir == root && SKIP_DIRS.contains(&name.as_str())) {
                continue;
            }
            collect_files(root, &path, out)?;
        } else if meta.is_file() {
            if name.starts_with('.') || (dir == root && SKIP_FILES.contains(&name.as_str())) {
                continue;
            }
            let rel = path.strip_prefix(root).expect("walked under root");
            let rel: Vec<String> = rel.components().map(|c| c.as_os_str().to_string_lossy().to_string()).collect();
            out.push((rel.join("/"), path));
        }
    }
    Ok(())
}

/// A package's files, sorted by `/`-separated relative path, with the
/// editor's new unsaved modules (see [`super::with_inputs`]).
fn package_files(dir: &Path) -> PkgResult<Vec<(String, PathBuf)>> {
    let mut files = Vec::new();
    collect_files(dir, dir, &mut files)?;
    for (rel, path) in super::overlay_new_files(dir) {
        let parts: Vec<&str> = rel.split('/').collect();
        let skipped = parts.iter().any(|s| s.starts_with('.')) || (parts.len() > 1 && SKIP_DIRS.contains(&parts[0])) || (parts.len() == 1 && SKIP_FILES.contains(&parts[0]));
        if !skipped && !files.iter().any(|(r, _)| *r == rel) {
            files.push((rel, path));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(files)
}

/// The files that make up a package, as sorted `/`-separated relative paths.
pub fn tree_files(dir: &Path) -> PkgResult<Vec<String>> {
    Ok(package_files(dir)?.into_iter().map(|(r, _)| r).collect())
}

/// A package's files, each read once: relative path, path and bytes.
pub fn read_tree(dir: &Path) -> PkgResult<Vec<(String, PathBuf, Vec<u8>)>> {
    if !dir.is_dir() {
        return Err(PkgError::new("E_TREE_IO", format!("{} is not a directory", dir.display())));
    }
    package_files(dir)?
        .into_iter()
        .map(|(rel, path)| {
            let bytes = super::read_input(&path).map_err(|e| PkgError::new("E_TREE_IO", format!("{}: {}", path.display(), e)))?;
            Ok((rel, path, bytes))
        })
        .collect()
}

/// SHA-256 over a package's content tree: for every file in sorted order,
/// its relative path and the SHA-256 of its bytes (length-delimited).
pub fn tree_digest(files: &[(String, PathBuf, Vec<u8>)]) -> String {
    let mut h = HashBuf::new("ker.tree/v1");
    h.u64(files.len() as u64);
    for (rel, _, bytes) in files {
        h.str(rel).str(&to_hex(&sha256(bytes)));
    }
    h.digest()
}

/// [`tree_digest`] of the package at `dir` as it is now.
pub fn compute_tree_digest(dir: &Path) -> PkgResult<String> {
    Ok(tree_digest(&read_tree(dir)?))
}

// ===========================================================================
// ker.lock
// ===========================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LockSource {
    /// The workspace root package.
    Root,
    /// Relative to the root package directory.
    Path(String),
    Git { url: String, reference: GitRef },
    /// The registry directory (relative to the root package when possible).
    Registry(String),
}

impl LockSource {
    pub fn to_text(&self) -> String {
        match self {
            LockSource::Root => "root".into(),
            LockSource::Path(p) => format!("path+{}", p),
            LockSource::Git { url, reference: GitRef::Rev(r) } => format!("git+{}#rev={}", url, r),
            LockSource::Git { url, reference: GitRef::Tag(t) } => format!("git+{}#tag={}", url, t),
            LockSource::Registry(r) => format!("registry+{}", r),
        }
    }

    pub fn parse(s: &str) -> Option<LockSource> {
        if s == "root" {
            return Some(LockSource::Root);
        }
        if let Some(p) = s.strip_prefix("path+") {
            return Some(LockSource::Path(p.to_string()));
        }
        if let Some(r) = s.strip_prefix("registry+") {
            return Some(LockSource::Registry(r.to_string()));
        }
        let g = s.strip_prefix("git+")?;
        let (url, frag) = g.split_once('#')?;
        let reference = if let Some(r) = frag.strip_prefix("rev=") {
            GitRef::Rev(r.to_string())
        } else {
            GitRef::Tag(frag.strip_prefix("tag=")?.to_string())
        };
        Some(LockSource::Git { url: url.to_string(), reference })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockedPackage {
    pub name: String,
    pub version: Semver,
    pub source: LockSource,
    /// `sha256:` content-tree digest ([`compute_tree_digest`]).
    pub digest: String,
    /// Direct dependency names, sorted.
    pub dependencies: Vec<String>,
    /// For a package with a `[native]` table: the digest of its C inputs
    /// ([`super::hash::native_digest`]: every C source, header and include
    /// directory file, the libraries and the pkg-config names). Written as
    /// `native_digest = "sha256:..."` only for such packages.
    pub native_digest: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lockfile {
    pub root: String,
    pub packages: BTreeMap<String, LockedPackage>,
}

impl Lockfile {
    /// Deterministic text: sorted packages, sorted dependency lists.
    pub fn to_toml(&self) -> String {
        let mut s = String::from("# ker.lock: generated by `ker`; do not edit by hand.\n");
        s.push_str(&format!("version = {}\nroot = {}\n", LOCK_VERSION, toml_quote(&self.root)));
        for p in self.packages.values() {
            s.push_str(&format!("\n[package.{}]\n", p.name));
            s.push_str(&format!("version = {}\n", toml_quote(&p.version.to_string())));
            s.push_str(&format!("source = {}\n", toml_quote(&p.source.to_text())));
            s.push_str(&format!("digest = {}\n", toml_quote(&p.digest)));
            let mut deps = p.dependencies.clone();
            deps.sort();
            s.push_str(&format!("dependencies = {}\n", toml_str_array(&deps)));
            if let Some(n) = &p.native_digest {
                s.push_str(&format!("native_digest = {}\n", toml_quote(n)));
            }
        }
        s
    }

    pub fn parse(text: &str) -> PkgResult<Lockfile> {
        let doc: TomlDoc = parse_toml(LOCK_FILE, text)?;
        let root_sec = doc.section("").expect("root section");
        for (k, e) in &root_sec.entries {
            if !matches!(k.as_str(), "version" | "root") {
                return Err(PkgError::at("E_LOCK_SYNTAX", LOCK_FILE, e.key_line, e.key_col, format!("unknown key `{}`", k)));
            }
        }
        match root_sec.entries.get("version").map(|e| &e.val) {
            Some(super::manifest::TomlVal::Int(LOCK_VERSION)) => {}
            Some(_) => return Err(PkgError::at("E_LOCK_VERSION", LOCK_FILE, 1, 1, format!("unsupported ker.lock version (expected {})", LOCK_VERSION))),
            None => return Err(PkgError::at("E_LOCK_SYNTAX", LOCK_FILE, 1, 1, "ker.lock needs `version`")),
        }
        let root = match root_sec.entries.get("root") {
            Some(e) => want_str(&doc, e, "root")?.to_string(),
            None => return Err(PkgError::at("E_LOCK_SYNTAX", LOCK_FILE, 1, 1, "ker.lock needs `root`")),
        };
        let mut packages = BTreeMap::new();
        for (sec_name, sec) in &doc.sections {
            if sec_name.is_empty() {
                continue;
            }
            let Some(name) = sec_name.strip_prefix("package.") else {
                return Err(PkgError::at("E_LOCK_SYNTAX", LOCK_FILE, sec.line, sec.col, format!("unknown section [{}]", sec_name)));
            };
            for (k, e) in &sec.entries {
                if !matches!(k.as_str(), "version" | "source" | "digest" | "dependencies" | "native_digest") {
                    return Err(PkgError::at("E_LOCK_SYNTAX", LOCK_FILE, e.key_line, e.key_col, format!("unknown key `{}` in [{}]", k, sec_name)));
                }
            }
            let get = |k: &str| -> PkgResult<&super::manifest::TomlEntry> {
                sec.entries.get(k).ok_or_else(|| PkgError::at("E_LOCK_SYNTAX", LOCK_FILE, sec.line, sec.col, format!("[{}] needs `{}`", sec_name, k)))
            };
            let ve = get("version")?;
            let version = Semver::parse(want_str(&doc, ve, "version")?).map_err(|m| PkgError::at("E_LOCK_SYNTAX", LOCK_FILE, ve.line, ve.col, m))?;
            let se = get("source")?;
            let source = LockSource::parse(want_str(&doc, se, "source")?).ok_or_else(|| PkgError::at("E_LOCK_SYNTAX", LOCK_FILE, se.line, se.col, "invalid source"))?;
            let de = get("digest")?;
            let digest = want_str(&doc, de, "digest")?.to_string();
            if !is_sha256_digest(&digest) {
                return Err(PkgError::at("E_LOCK_SYNTAX", LOCK_FILE, de.line, de.col, format!("`{}` is not a sha256: digest", digest)));
            }
            let dependencies = match sec.entries.get("dependencies") {
                Some(e) => want_str_array(&doc, e, "dependencies")?,
                None => Vec::new(),
            };
            let native_digest = match sec.entries.get("native_digest") {
                Some(e) => {
                    let d = want_str(&doc, e, "native_digest")?.to_string();
                    if !is_sha256_digest(&d) {
                        return Err(PkgError::at("E_LOCK_SYNTAX", LOCK_FILE, e.line, e.col, format!("`{}` is not a sha256: digest", d)));
                    }
                    Some(d)
                }
                None => None,
            };
            packages.insert(name.to_string(), LockedPackage { name: name.to_string(), version, source, digest, dependencies, native_digest });
        }
        if !packages.contains_key(&root) {
            return Err(PkgError::at("E_LOCK_SYNTAX", LOCK_FILE, 1, 1, format!("root package `{}` has no entry", root)));
        }
        for p in packages.values() {
            for d in &p.dependencies {
                if !packages.contains_key(d) {
                    return Err(PkgError::at("E_LOCK_SYNTAX", LOCK_FILE, 1, 1, format!("`{}` depends on `{}`, which has no entry", p.name, d)));
                }
            }
        }
        Ok(Lockfile { root, packages })
    }

    pub fn load(dir: &Path) -> PkgResult<Lockfile> {
        Lockfile::parse(&super::read_text(&dir.join(LOCK_FILE), "E_LOCK_MISSING")?)
    }

    fn load_if_present(dir: &Path) -> PkgResult<Option<Self>> {
        super::input_is_file(&dir.join(LOCK_FILE)).then(|| Self::load(dir)).transpose()
    }

    pub fn write(&self, dir: &Path) -> PkgResult<()> {
        super::write_atomic(&dir.join(LOCK_FILE), self.to_toml().as_bytes())
    }

    pub fn get(&self, name: &str) -> Option<&LockedPackage> {
        self.packages.get(name)
    }

    /// Recompute `dir`'s tree digest and compare it with the pinned one.
    pub fn verify_tree(&self, name: &str, dir: &Path) -> PkgResult<()> {
        let locked = self.get(name).ok_or_else(|| PkgError::new("E_LOCK_MISSING_ENTRY", format!("`{}` is not in ker.lock", name)))?;
        let actual = compute_tree_digest(dir)?;
        if actual != locked.digest {
            return Err(PkgError::new(
                "E_LOCK_DIGEST_MISMATCH",
                format!("package `{}` at {} does not match ker.lock (locked {}, found {}); its contents changed or were tampered with", name, dir.display(), locked.digest, actual),
            ));
        }
        Ok(())
    }
}

// ===========================================================================
// Dependency graph
// ===========================================================================

#[derive(Clone, Debug)]
pub struct ResolvedPackage {
    pub name: String,
    pub version: Semver,
    pub source: LockSource,
    /// Canonical directory.
    pub dir: PathBuf,
    pub manifest: Manifest,
    pub digest: String,
    /// Direct dependency names (including dev-dependencies of the root when
    /// requested), sorted.
    pub deps: Vec<String>,
    /// The digest of the package's C inputs when its `[native]` table
    /// declares anything ([`super::hash::native_digest`]).
    pub native_digest: Option<String>,
}

impl ResolvedPackage {
    /// The package's declared `[native]` table, when it declares anything.
    pub fn native_spec(&self) -> Option<&super::manifest::NativeSpec> {
        self.manifest.native.as_ref().filter(|n| n.requires_native_ffi())
    }
}

#[derive(Clone, Debug)]
pub struct DepGraph {
    pub root: String,
    pub packages: BTreeMap<String, ResolvedPackage>,
    /// Topological build order, dependencies first; ties broken by name.
    pub order: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct ResolveOptions {
    /// Include the root package's `[dev-dependencies]`.
    pub include_dev: bool,
    /// Vendored git checkouts: `<git_cache>/<sanitized url>/<rev or tag>/`.
    pub git_cache: Option<PathBuf>,
}

/// A missing dependency directory records its manifest as absent, so the
/// directory reappearing changes the package inputs (kerd's stamps).
fn canonical(p: &Path) -> PkgResult<PathBuf> {
    p.canonicalize().map_err(|e| {
        super::input_is_file(&p.join(super::manifest::MANIFEST_FILE));
        PkgError::new("E_DEP_NOT_FOUND", format!("{}: {}", p.display(), e))
    })
}

/// Relative path from `base` to `target` (both absolute, canonical).
fn relative_path(base: &Path, target: &Path) -> String {
    let b: Vec<Component> = base.components().collect();
    let t: Vec<Component> = target.components().collect();
    let common = b.iter().zip(&t).take_while(|(x, y)| x == y).count();
    let mut parts: Vec<String> = Vec::new();
    for _ in common..b.len() {
        parts.push("..".into());
    }
    for c in &t[common..] {
        parts.push(c.as_os_str().to_string_lossy().to_string());
    }
    if parts.is_empty() {
        ".".into()
    } else {
        parts.join("/")
    }
}

/// Directory name for a vendored git URL.
pub fn sanitize_git_url(url: &str) -> String {
    url.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' }).collect()
}

/// Normal commands require the complete lock. Plain `ker lock` can add
/// new names and drop unused ones, but never discards a retained pin.
#[derive(Clone, Copy)]
enum Pins<'a> {
    Unlocked,
    Strict(&'a Lockfile),
    Reconcile(&'a Lockfile),
}

impl<'a> Pins<'a> {
    fn get(self, name: &str) -> PkgResult<Option<&'a LockedPackage>> {
        match self {
            Self::Unlocked => Ok(None),
            Self::Reconcile(lock) => Ok(lock.get(name)),
            Self::Strict(lock) => lock.get(name).map(Some).ok_or_else(|| {
                PkgError::new("E_LOCK_MISSING_ENTRY", format!("`{name}` is not in ker.lock; run `ker lock` to add it"))
            }),
        }
    }
}

struct Resolver<'o> {
    opts: &'o ResolveOptions,
    pins: Pins<'o>,
    root_dir: PathBuf,
    packages: BTreeMap<String, ResolvedPackage>,
    stack: Vec<String>,
}

impl<'o> Resolver<'o> {
    fn locate(&self, declaring_dir: &Path, dep: &Dependency) -> PkgResult<(PathBuf, LockSource)> {
        match &dep.source {
            DepSource::Path(p) => {
                let dir = canonical(&declaring_dir.join(p)).map_err(|e| PkgError::new("E_DEP_NOT_FOUND", format!("path dependency `{}`: {}", dep.name, e.message)))?;
                if !super::input_allowed(&dir) {
                    return Err(PkgError::new("E_WORKSPACE_CONFINED", format!("path dependency `{}` ({}) is outside the editor's authorized workspace roots", dep.name, dir.display())));
                }
                let rel = relative_path(&self.root_dir, &dir);
                Ok((dir, LockSource::Path(rel)))
            }
            DepSource::Registry { registry, req } => {
                let mirror = declaring_dir.join(registry);
                let reg_dir = canonical(&mirror).map_err(|e| {
                    if super::input_allowed(&mirror) {
                        super::record_read(&mirror.join(&dep.name), "registry:-".into());
                    }
                    PkgError::new("E_DEP_NOT_FOUND", format!("registry for `{}`: {}", dep.name, e.message))
                })?;
                if !super::input_allowed(&reg_dir) {
                    return Err(PkgError::new("E_WORKSPACE_CONFINED", format!("the registry for `{}` ({}) is outside the editor's authorized workspace roots", dep.name, reg_dir.display())));
                }
                let pkg_dir = reg_dir.join(&dep.name);
                if !super::input_allowed(&pkg_dir) {
                    return Err(PkgError::new("E_WORKSPACE_CONFINED", format!("registry package {} is outside the editor's authorized workspace roots", pkg_dir.display())));
                }
                let source = LockSource::Registry(relative_path(&self.root_dir, &reg_dir));
                // Never search for a replacement for a pinned name. Check
                // every edge, including a second constraint on the same node.
                let dir_version = if let Some(pin) = self.pins.get(&dep.name)? {
                    // A path edge visited first can already name this exact
                    // mirror directory. visit() still checks canonical identity.
                    let path_alias = matches!(pin.source, LockSource::Path(_))
                        && self.packages.get(&dep.name).is_some_and(|p| p.source == pin.source);
                    if (pin.source != source && !path_alias) || !req.matches(&pin.version) {
                        return Err(PkgError::new("E_LOCK_STALE", format!("{} pinned at {} ({}) does not satisfy {} ({})", dep.name, pin.version, pin.source.to_text(), req, source.to_text())));
                    }
                    pin.version.clone()
                } else if let Some(path) = self.packages.get(&dep.name).filter(|p| {
                    matches!(p.source, LockSource::Path(_)) && req.matches(&p.version)
                        && pkg_dir.join(p.version.to_string()).canonicalize().is_ok_and(|dir| dir == p.dir)
                }) {
                    // A normal path has already selected this exact checkout.
                    // A later registry alias must not move it during generation.
                    path.version.clone()
                } else {
                    let versions = registry_versions(&pkg_dir);
                    super::record_read(&pkg_dir, registry_stamp(&versions));
                    versions?.into_iter().rev().find(|v| {
                        req.matches(v) && super::input_is_file(&pkg_dir.join(v.to_string()).join(super::manifest::MANIFEST_FILE))
                    }).ok_or_else(|| PkgError::new("E_DEP_NOT_FOUND", format!("no version of `{}` matching {} in registry {}", dep.name, req, reg_dir.display())))?
                };
                let dir = pkg_dir.join(dir_version.to_string());
                if !super::input_allowed(&dir) {
                    return Err(PkgError::new("E_WORKSPACE_CONFINED", format!("registry entry {} is outside the editor's authorized workspace roots", dir.display())));
                }
                if !super::input_is_file(&dir.join(super::manifest::MANIFEST_FILE)) {
                    return Err(PkgError::new("E_DEP_NOT_FOUND", format!("locked package {} {} is unavailable at {}", dep.name, dir_version, dir.display())));
                }
                // The directory name selected the version; the manifest
                // inside must agree on both name and version (audit A11).
                let m = load_manifest(&dir)?;
                if m.name != dep.name {
                    return Err(PkgError::new("E_DEP_NAME_MISMATCH", format!("registry entry {} for `{}` declares package name `{}`", dir.display(), dep.name, m.name)));
                }
                if m.version != dir_version || !req.matches(&m.version) {
                    return Err(PkgError::new(
                        "E_DEP_VERSION_MISMATCH",
                        format!("registry entry {} for `{}` declares version {} (directory {}, requirement {})", dir.display(), dep.name, m.version, dir_version, req),
                    ));
                }
                Ok((canonical(&dir)?, source))
            }
            DepSource::Git { url, reference } => {
                let cache = self.opts.git_cache.as_ref().ok_or_else(|| {
                    PkgError::new("E_DEP_GIT_NOT_VENDORED", format!("git dependency `{}` ({}) has no vendored checkout; Ker never fetches during resolution", dep.name, url))
                })?;
                let r = match reference {
                    GitRef::Rev(r) | GitRef::Tag(r) => r,
                };
                let slug = sanitize_git_url(url);
                if matches!(slug.as_str(), "" | "." | "..") || r == "." {
                    return Err(PkgError::new("E_DEP_GIT_NOT_VENDORED", format!("invalid vendored directory for `{}`", dep.name)));
                }
                let dir = cache.join(slug).join(r);
                if !super::input_allowed(&dir) {
                    return Err(PkgError::new("E_WORKSPACE_CONFINED", format!("git checkout {} is outside the editor's authorized workspace roots", dir.display())));
                }
                if !super::input_is_file(&dir.join(super::manifest::MANIFEST_FILE)) {
                    return Err(PkgError::new("E_DEP_GIT_NOT_VENDORED", format!("git dependency `{}` is not vendored at {}", dep.name, dir.display())));
                }
                Ok((canonical(&dir)?, LockSource::Git { url: url.clone(), reference: reference.clone() }))
            }
        }
    }

    fn visit(&mut self, name: &str, dir: PathBuf, source: LockSource, is_root: bool) -> PkgResult<()> {
        if let Some(pos) = self.stack.iter().position(|n| n == name) {
            let mut cycle: Vec<String> = self.stack[pos..].to_vec();
            cycle.push(name.to_string());
            return Err(PkgError::new("E_DEP_CYCLE", format!("dependency cycle: {}", cycle.join(" -> "))));
        }
        if let Some(existing) = self.packages.get(name) {
            // A path dependency may point at an already selected checkout.
            // Keep the first source ID, as in version 1 locks.
            let path_alias = matches!(existing.source, LockSource::Path(_)) || matches!(source, LockSource::Path(_));
            if existing.dir != dir || (!path_alias && existing.source != source) {
                return Err(PkgError::new(
                    "E_DEP_CONFLICT",
                    format!("`{}` resolves to two different sources: {} and {}", name, existing.dir.display(), dir.display()),
                ));
            }
            return Ok(());
        }
        let manifest = load_manifest(&dir)?;
        if manifest.name != name {
            return Err(PkgError::new("E_DEP_NAME_MISMATCH", format!("dependency `{}` at {} declares package name `{}`", name, dir.display(), manifest.name)));
        }
        self.stack.push(name.to_string());
        // Source identity follows the first edge to a canonical checkout.
        // Visit the entire normal closure before the root's dev edges, so
        // a path alias in a dev subtree cannot change the production pin.
        let dev = (is_root && self.opts.include_dev).then_some(&manifest.dev_dependencies);
        let mut dep_names = Vec::new();
        for (dep_name, dep) in manifest.dependencies.iter().chain(dev.into_iter().flatten()) {
            dep_names.push(dep_name.clone());
            let (ddir, dsource) = self.locate(&dir, dep).map_err(|e| e.in_file(&dir.join(super::manifest::MANIFEST_FILE).display().to_string()))?;
            self.visit(dep_name, ddir, dsource, false)?;
        }
        self.stack.pop();
        let digest = compute_tree_digest(&dir)?;
        // Every `[native]` path must name a regular file (directory) inside
        // the package with no symlink on the way, checked here so a bad
        // dependency fails at resolution, before anything is built.
        let native_digest = match manifest.native.as_ref().filter(|n| n.requires_native_ffi()) {
            Some(spec) => Some(super::hash::native_digest(&dir, spec).map_err(|e| e.in_file(&dir.join(super::manifest::MANIFEST_FILE).display().to_string()))?.digest),
            None => None,
        };
        let version = manifest.version.clone();
        dep_names.sort();
        self.packages.insert(name.to_string(), ResolvedPackage { name: name.to_string(), version, source, dir, manifest, digest, deps: dep_names, native_digest });
        Ok(())
    }
}

/// Sorted local versions. Record the listing for unlocked editor sessions
/// so a newly installed version can change the selected manifest.
fn registry_versions(dir: &Path) -> PkgResult<BTreeSet<Semver>> {
    let io = |e| PkgError::new("E_DEP_NOT_FOUND", format!("registry {}: {}", dir.display(), e));
    let mut versions = BTreeSet::new();
    for entry in std::fs::read_dir(dir).map_err(io)? {
        if let Ok(v) = Semver::parse(&entry.map_err(io)?.file_name().to_string_lossy()) {
            versions.insert(v);
        }
    }
    Ok(versions)
}

fn registry_stamp(versions: &PkgResult<BTreeSet<Semver>>) -> String {
    let Ok(versions) = versions else { return "registry:-".into() };
    let mut h = HashBuf::new("ker.registry-list/v1");
    for version in versions {
        h.str(&version.to_string());
    }
    format!("registry:{}", h.digest())
}

pub(crate) fn registry_listing_stamp(dir: &Path) -> String {
    registry_stamp(&registry_versions(dir))
}

/// Resolve from manifests alone (initial generation or explicit update).
pub fn resolve_workspace(root_dir: &Path, opts: &ResolveOptions) -> PkgResult<DepGraph> {
    resolve(root_dir, opts, Pins::Unlocked)
}

/// Batch and editor resolution share both selection and verification.
/// The working root may be edited. Every used dependency must still match.
pub fn resolve_locked_workspace(root_dir: &Path, opts: &ResolveOptions) -> PkgResult<DepGraph> {
    let lock = Lockfile::load_if_present(root_dir)?;
    resolve(root_dir, opts, lock.as_ref().map_or(Pins::Unlocked, Pins::Strict))
}

/// Only the explicit lock writer may reconcile a changed graph. Validate
/// the old file (including references to missing entries) before resolving.
pub(crate) fn reconcile_workspace(root_dir: &Path, opts: &ResolveOptions) -> PkgResult<DepGraph> {
    let lock = Lockfile::load_if_present(root_dir)?;
    resolve(root_dir, opts, lock.as_ref().map_or(Pins::Unlocked, Pins::Reconcile))
}

fn resolve(root_dir: &Path, opts: &ResolveOptions, pins: Pins<'_>) -> PkgResult<DepGraph> {
    let root_dir = canonical(root_dir)?;
    let manifest = load_manifest(&root_dir)?;
    let mut r = Resolver { opts, pins, root_dir: root_dir.clone(), packages: BTreeMap::new(), stack: Vec::new() };
    r.visit(&manifest.name, root_dir, LockSource::Root, true)?;

    // Preserve sorted DFS postorder for builds and reports independently
    // of the normal-before-dev order used to select sources.
    fn postorder(name: &str, packages: &BTreeMap<String, ResolvedPackage>, seen: &mut BTreeSet<String>, order: &mut Vec<String>) {
        if seen.insert(name.to_string()) {
            for dep in &packages[name].deps {
                postorder(dep, packages, seen, order);
            }
            order.push(name.to_string());
        }
    }
    let mut order = Vec::with_capacity(r.packages.len());
    postorder(&manifest.name, &r.packages, &mut BTreeSet::new(), &mut order);
    let graph = DepGraph { root: manifest.name, packages: r.packages, order };
    graph.verify_pins(pins)?;
    Ok(graph)
}

impl DepGraph {
    pub fn to_lockfile(&self) -> Lockfile {
        let packages = self
            .packages
            .values()
            .map(|p| {
                (
                    p.name.clone(),
                    LockedPackage {
                        name: p.name.clone(),
                        version: p.version.clone(),
                        source: p.source.clone(),
                        digest: p.digest.clone(),
                        dependencies: p.deps.clone(),
                        native_digest: p.native_digest.clone(),
                    },
                )
            })
            .collect();
        Lockfile { root: self.root.clone(), packages }
    }

    /// All packages `name` depends on, transitively (excluding itself).
    pub fn transitive_deps(&self, name: &str) -> BTreeSet<String> {
        let mut seen = BTreeSet::new();
        let mut work: Vec<String> = self.packages.get(name).map(|p| p.deps.clone()).unwrap_or_default();
        while let Some(n) = work.pop() {
            if seen.insert(n.clone()) {
                if let Some(p) = self.packages.get(&n) {
                    work.extend(p.deps.iter().cloned());
                }
            }
        }
        seen
    }

    /// Check every resolved package against `lock`: same version and
    /// source, and the same content digest (`E_LOCK_DIGEST_MISMATCH`).
    pub fn verify_against_lock(&self, lock: &Lockfile) -> PkgResult<()> {
        self.verify_pins(Pins::Strict(lock))
    }

    fn verify_pins(&self, pins: Pins<'_>) -> PkgResult<()> {
        let (Pins::Strict(lock) | Pins::Reconcile(lock)) = pins else { return Ok(()) };
        if lock.root != self.root {
            return Err(PkgError::new("E_LOCK_STALE", format!("ker.lock is for root `{}`, not `{}`", lock.root, self.root)));
        }
        for p in self.packages.values() {
            let Some(l) = pins.get(&p.name)? else { continue };
            if l.version != p.version || l.source != p.source {
                return Err(PkgError::new(
                    "E_LOCK_STALE",
                    format!("`{}` is locked at {} ({}) but resolves to {} ({})", p.name, l.version, l.source.to_text(), p.version, p.source.to_text()),
                ));
            }
            // The root is the working tree being edited; its digest is
            // recorded for reference, while dependencies must match exactly.
            if p.source != LockSource::Root && l.digest != p.digest {
                return Err(PkgError::new(
                    "E_LOCK_DIGEST_MISMATCH",
                    format!("package `{}` does not match ker.lock (locked {}, found {}); its contents changed or were tampered with", p.name, l.digest, p.digest),
                ));
            }
            // A dependency's C inputs are pinned as well: a lock written
            // before the package declared `[native]` is stale, and a changed
            // C source or library list is a mismatch.
            if p.source != LockSource::Root && l.native_digest != p.native_digest {
                let (code, why) = match (&l.native_digest, &p.native_digest) {
                    (None, Some(_)) => ("E_LOCK_STALE", "now declares [native] C code that ker.lock does not pin; re-lock and review it".to_string()),
                    (Some(_), None) => ("E_LOCK_STALE", "no longer declares the [native] C code ker.lock pins; re-lock the workspace".to_string()),
                    (Some(a), Some(b)) => ("E_LOCK_DIGEST_MISMATCH", format!("has different [native] C inputs (locked {}, found {})", a, b)),
                    (None, None) => unreachable!("the digests differ"),
                };
                return Err(PkgError::new(code, format!("package `{}` {}", p.name, why)));
            }
        }
        if matches!(pins, Pins::Reconcile(_)) {
            // Serializing the new graph will prune the old, unreachable names.
            return Ok(());
        }
        // A lock written with the root's `[dev-dependencies]` also pins
        // them; a build that leaves them out does not make it stale.
        let dev: BTreeSet<&str> = self.packages.get(&self.root).map(|r| r.manifest.dev_dependencies.keys().map(String::as_str).collect()).unwrap_or_default();
        for p in self.packages.values() {
            let Some(l) = lock.packages.get(&p.name) else { continue };
            let locked: BTreeSet<&str> = l.dependencies.iter().map(String::as_str).collect();
            let resolved: BTreeSet<&str> = p.deps.iter().map(String::as_str).collect();
            let deps_match = l.dependencies.len() == locked.len()
                && if p.source == LockSource::Root {
                    resolved.is_subset(&locked) && locked.iter().all(|d| resolved.contains(d) || dev.contains(d))
                } else {
                    locked == resolved
                };
            if !deps_match {
                return Err(PkgError::new(
                    "E_LOCK_STALE",
                    format!("package `{}` dependencies in ker.lock ({:?}) do not match resolved dependencies ({:?})", p.name, l.dependencies, p.deps),
                ));
            }
        }
        let dev_closure: BTreeSet<String> = lock_closure(lock, dev.iter().copied());
        for name in lock.packages.keys() {
            if !self.packages.contains_key(name) && !dev_closure.contains(name) {
                return Err(PkgError::new("E_LOCK_STALE", format!("ker.lock pins `{}`, which the workspace no longer uses", name)));
            }
        }
        Ok(())
    }

    /// `ker deps --json` (schema version 2).
    pub fn to_json(&self) -> Json {
        let packages: Vec<Json> = self
            .order
            .iter()
            .map(|n| {
                let p = &self.packages[n];
                let j = Json::obj()
                    .with("name", p.name.as_str())
                    .with("version", p.version.to_string())
                    .with("source", p.source.to_text())
                    .with("digest", p.digest.as_str())
                    .with("edition", p.manifest.edition.as_str())
                    .with("dependencies", Json::Array(p.deps.iter().map(|d| Json::from(d.as_str())).collect()));
                match &p.native_digest {
                    Some(d) => j.with("native_digest", d.as_str()),
                    None => j,
                }
            })
            .collect();
        let edges: Vec<Json> = self
            .order
            .iter()
            .flat_map(|n| self.packages[n].deps.iter().map(move |d| Json::obj().with("from", n.as_str()).with("to", d.as_str())))
            .collect();
        Json::obj()
            .with("schema_version", 2i64).with("protocol", crate::json::PROTOCOL_VERSION)
            .with("tool", "ker deps")
            .with("root", self.root.as_str())
            .with("build_order", Json::Array(self.order.iter().map(|n| Json::from(n.as_str())).collect()))
            .with("packages", Json::Array(packages))
            .with("edges", Json::Array(edges))
    }
}

/// `start` and everything the lock says they depend on.
fn lock_closure<'a>(lock: &Lockfile, start: impl Iterator<Item = &'a str>) -> BTreeSet<String> {
    let mut seen = BTreeSet::new();
    let mut work: Vec<String> = start.map(str::to_string).collect();
    while let Some(n) = work.pop() {
        if seen.insert(n.clone()) {
            if let Some(p) = lock.get(&n) {
                work.extend(p.dependencies.iter().cloned());
            }
        }
    }
    seen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lock_sources_round_trip() {
        for s in [
            LockSource::Root,
            LockSource::Path("../a".into()),
            LockSource::Registry("mirror".into()),
            LockSource::Git { url: "https://example.invalid/x.git".into(), reference: GitRef::Rev("abcdef0".into()) },
            LockSource::Git { url: "https://example.invalid/x.git".into(), reference: GitRef::Tag("v1".into()) },
        ] {
            assert_eq!(LockSource::parse(&s.to_text()), Some(s));
        }
    }

    #[test]
    fn relative_paths() {
        assert_eq!(relative_path(Path::new("/w/app"), Path::new("/w/lib")), "../lib");
        assert_eq!(relative_path(Path::new("/w/app"), Path::new("/w/app/vendor/x")), "vendor/x");
        assert_eq!(relative_path(Path::new("/w"), Path::new("/w")), ".");
    }
}
