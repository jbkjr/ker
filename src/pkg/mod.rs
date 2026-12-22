//! Ker v0.4 package manager: `ker.toml` manifests, `ker.lock` lockfiles,
//! `ker.caps` capability grants, `trust.ker` audited foreign wrappers,
//! `ker new` / `ker init` scaffolding, sound 3-tier hashing, the hermetic
//! test cache and the `.kiface` typed interface format with its
//! multi-package build coordinator.
//!
//! Everything here is declarative: no manifest field can run code at
//! resolve, parse or build time, and nothing reaches the network. Digests
//! are real SHA-256 ([`crate::sha256`]) written as `sha256:<64 hex>`.
//!
//! Modules:
//! * [`manifest`]: the strict TOML subset parser, `ker.toml`, semver and
//!   scaffolding.
//! * [`lock`]: content-tree digests, `ker.lock` and the dependency graph
//!   resolver (cycles, topological build order, JSON v2 graph).
//! * [`caps`]: `ker.caps` grants pinned to dependency digests, attenuated
//!   path and host scopes, and `trust.ker`.
//! * [`hash`]: Tier 1 `ast_def_hash`, Tier 2 `abi_iface_hash` and Tier 3
//!   `semantic_dep_hash` over the real checked program.
//! * [`cache`]: the hermetic test cache key and its on-disk store.
//! * [`kiface`]: the `.kiface` binary format, extraction from the real
//!   frontend, and the build coordinator.

pub mod cache;
pub mod caps;
pub mod hash;
pub mod kiface;
pub mod lock;
pub mod manifest;
pub mod scope;

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::sha256::{sha256, to_hex};

/// The only Ker edition this toolchain accepts.
pub const EDITION: &str = "2026";

/// The version part of [`compiler_build_id`].
pub const COMPILER_BUILD_ID: &str = concat!("ker-", env!("CARGO_PKG_VERSION"), "+v04-pkg");

/// The `tool_version` of every JSON report (F-L5) and of `ker --version`:
/// the v1.1 toolchain, equal to the crate version in `Cargo.toml`.
pub const TOOL_VERSION: &str = "1.2.0";

/// Identifies this compiler build in cache keys, build stamps and
/// `.kiface` files: [`COMPILER_BUILD_ID`] plus the SHA-256 of the running
/// executable (audit A13), so rebuilding the compiler at the same crate
/// version never reuses artifacts or test passes of the old binary. The
/// digest is computed once per process. When the executable cannot be read
/// the id falls back to a per-process value, which never matches a stored
/// one (everything rebuilds rather than reusing something stale).
pub fn compiler_build_id() -> &'static str {
    static ID: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    ID.get_or_init(|| match executable_digest() {
        Some(hex) => format!("{}+exe.{}", COMPILER_BUILD_ID, &hex[..32]),
        None => {
            let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
            format!("{}+exe.unreadable.{}.{}", COMPILER_BUILD_ID, std::process::id(), nanos)
        }
    })
}

/// SHA-256 (hex) of the running executable. Hashing a debug build takes
/// over a second, so the digest is remembered in the cache directory
/// (`$KER_CACHE_DIR`, else `<tmp>/ker-cache`) under a key of the
/// executable's path, size, modification time and inode: a rebuilt
/// compiler changes them and is hashed afresh.
fn executable_digest() -> Option<String> {
    let exe = std::env::current_exe().ok()?;
    let exe = exe.canonicalize().unwrap_or(exe);
    let meta = std::fs::metadata(&exe).ok()?;
    let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0);
    #[cfg(unix)]
    let node = {
        use std::os::unix::fs::MetadataExt;
        format!("{}:{}:{}", meta.dev(), meta.ino(), meta.ctime_nsec())
    };
    #[cfg(not(unix))]
    let node = String::new();
    let key = format!("ker-exe-id/v1\n{}\n{}\n{}\n{}\n{}", exe.display(), meta.len(), mtime, node, COMPILER_BUILD_ID);
    let cache_dir = match std::env::var_os("KER_CACHE_DIR") {
        Some(d) if !d.is_empty() => PathBuf::from(d),
        _ => std::env::temp_dir().join("ker-cache"),
    };
    let memo = cache_dir.join(format!("exe-id-{}", &to_hex(&sha256(key.as_bytes()))[..32]));
    if let Ok(text) = std::fs::read_to_string(&memo) {
        let t = text.trim();
        if t.len() == 64 && t.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
            return Some(t.to_string());
        }
    }
    let hex = to_hex(&sha256(&std::fs::read(&exe).ok()?));
    let _ = write_atomic(&memo, hex.as_bytes());
    Some(hex)
}

/// A package-manager error with a stable code and, when it comes from a
/// file, a 1-based line and column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PkgError {
    pub code: &'static str,
    pub message: String,
    pub file: Option<String>,
    pub line: usize,
    pub col: usize,
}

impl PkgError {
    pub fn new(code: &'static str, message: impl Into<String>) -> PkgError {
        PkgError { code, message: message.into(), file: None, line: 0, col: 0 }
    }

    pub fn at(code: &'static str, file: &str, line: usize, col: usize, message: impl Into<String>) -> PkgError {
        PkgError { code, message: message.into(), file: Some(file.to_string()), line, col }
    }

    /// Attach a file name (keeps an existing one).
    pub fn in_file(mut self, file: &str) -> PkgError {
        if self.file.is_none() {
            self.file = Some(file.to_string());
        }
        self
    }

    fn io(code: &'static str, path: &Path, e: std::io::Error) -> PkgError {
        PkgError::new(code, format!("{}: {}", path.display(), e))
    }
}

impl fmt::Display for PkgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.file {
            Some(file) if self.line > 0 => write!(f, "{}:{}:{}: {}: {}", file, self.line, self.col, self.code, self.message),
            Some(file) => write!(f, "{}: {}: {}", file, self.code, self.message),
            None => write!(f, "{}: {}", self.code, self.message),
        }
    }
}

impl std::error::Error for PkgError {}

pub type PkgResult<T> = Result<T, PkgError>;

/// `sha256:<hex>` of some bytes.
pub fn digest_of(bytes: &[u8]) -> String {
    format!("sha256:{}", to_hex(&sha256(bytes)))
}

/// Is `s` a well-formed `sha256:<64 lowercase hex>` digest?
pub fn is_sha256_digest(s: &str) -> bool {
    match s.strip_prefix("sha256:") {
        Some(hex) => hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        None => false,
    }
}

/// Length-delimited, tagged hashing input (the same discipline as
/// [`crate::hash`]): every field is prefixed by its length, so no two
/// different field sequences encode to the same bytes.
#[derive(Default)]
pub(crate) struct HashBuf {
    buf: Vec<u8>,
}

impl HashBuf {
    pub(crate) fn new(tag: &str) -> HashBuf {
        let mut h = HashBuf::default();
        h.str(tag);
        h
    }

    pub(crate) fn str(&mut self, s: &str) -> &mut HashBuf {
        self.u64(s.len() as u64);
        self.buf.extend_from_slice(s.as_bytes());
        self
    }

    pub(crate) fn u64(&mut self, n: u64) -> &mut HashBuf {
        self.buf.extend_from_slice(&n.to_be_bytes());
        self
    }

    pub(crate) fn bool(&mut self, b: bool) -> &mut HashBuf {
        self.buf.push(b as u8);
        self
    }

    pub(crate) fn digest(&self) -> String {
        digest_of(&self.buf)
    }
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Write `bytes` to `path` atomically: write a sibling temporary file,
/// flush it, then rename it over `path`. Readers see either the old file or
/// the complete new one, never a partial write.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> PkgResult<()> {
    use std::io::Write;
    let parent = path.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&parent).map_err(|e| PkgError::io("E_IO", &parent, e))?;
    let file_name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "out".into());
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{}.tmp.{}.{}", file_name, std::process::id(), n));
    let result = (|| -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)
    })();
    if let Err(e) = result {
        let _ = std::fs::remove_file(&tmp);
        return Err(PkgError::io("E_IO", path, e));
    }
    Ok(())
}

pub(crate) fn read_text(path: &Path, code: &'static str) -> PkgResult<String> {
    let bytes = read_input(path).map_err(|e| PkgError::io(code, path, e))?;
    String::from_utf8(bytes).map_err(|_| PkgError::io(code, path, std::io::Error::new(std::io::ErrorKind::InvalidData, "stream did not contain valid UTF-8")))
}

// ===========================================================================
// Package inputs (v0.4-rc5, Fable B3–B5)
// ===========================================================================

/// An editor's unsaved buffers laid over the files a package phase reads
/// ([`with_inputs`]), and every input it read.
#[derive(Default)]
struct Inputs {
    /// Unsaved buffers by canonical path.
    overlay: std::collections::HashMap<PathBuf, String>,
    /// Each input read (from its buffer or the disk), stamped as
    /// [`input_stamp`] stamps it, or [`STAMP_CONFLICT`] when two reads of
    /// it saw different content.
    read: std::collections::BTreeMap<PathBuf, String>,
    /// v1.2 (`ker lsp`): the canonical directories disk reads are confined
    /// to; `None` reads anywhere (batch tools).
    confine: Option<Vec<PathBuf>>,
}

/// The stamp of an input read twice at different contents during one
/// [`with_inputs`] run: it never matches [`input_stamp`], so the caller
/// treats the run as raced and checks again.
pub const STAMP_CONFLICT: &str = "conflict";

thread_local! {
    static INPUTS: std::cell::RefCell<Option<Inputs>> = const { std::cell::RefCell::new(None) };
}

/// Run `f` with `overlay` (unsaved buffers by canonical path) in place of
/// those files, and return every input it read, buffer or file, stamped
/// with the content it saw: the one reader package checks go through, so
/// a caller can tell (with [`input_stamp`]) whether an input changed while
/// or since `f` ran.
pub fn with_inputs<R>(overlay: std::collections::HashMap<PathBuf, String>, f: impl FnOnce() -> R) -> (R, std::collections::BTreeMap<PathBuf, String>) {
    with_inputs_confined(overlay, None, f)
}

/// [`with_inputs`] whose disk reads are confined to the canonical
/// directories `confine` (v1.2 `ker lsp` workspace roots): a read of a file
/// outside them fails (`PermissionDenied`) without opening it and is not
/// recorded, and a package tree outside them is never listed. `None`
/// confines nothing.
pub fn with_inputs_confined<R>(overlay: std::collections::HashMap<PathBuf, String>, confine: Option<Vec<PathBuf>>, f: impl FnOnce() -> R) -> (R, std::collections::BTreeMap<PathBuf, String>) {
    let prev = INPUTS.with(|i| i.replace(Some(Inputs { overlay, read: Default::default(), confine })));
    let r = f();
    let inputs = INPUTS.with(|i| i.replace(prev)).unwrap_or_default();
    (r, inputs.read)
}

/// May the current [`with_inputs_confined`] run touch `path` on disk? Its
/// canonical form (symlinks resolved) must lie under a confining root.
pub(crate) fn input_allowed(path: &Path) -> bool {
    INPUTS.with(|i| {
        let i = i.borrow();
        let Some(roots) = i.as_ref().and_then(|i| i.confine.as_ref()) else { return true };
        canonical_path(path).is_some_and(|c| roots.iter().any(|r| c.starts_with(r)))
    })
}

fn outside_workspace(path: &Path) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::PermissionDenied, format!("{} is outside the authorized workspace", path.display()))
}

/// `path` as overlays key it: canonical, or (for a file not on disk yet,
/// possibly in directories not created yet) its nearest existing ancestor,
/// canonical, joined with the rest of the path (`.` and `..` resolved).
pub fn canonical_path(path: &Path) -> Option<PathBuf> {
    let mut rest = Vec::new();
    let mut cur = path;
    let mut base = loop {
        match cur.canonicalize() {
            Ok(c) => break c,
            Err(_) => {
                rest.push(cur.components().next_back()?);
                cur = cur.parent()?;
            }
        }
    };
    for c in rest.iter().rev() {
        match c {
            std::path::Component::Normal(s) => base.push(s),
            std::path::Component::ParentDir => {
                base.pop();
            }
            std::path::Component::CurDir => {}
            _ => return None,
        }
    }
    Some(base)
}

/// The unsaved buffer laid over `path`, if any.
fn overlay_text(path: &Path) -> Option<String> {
    INPUTS.with(|i| {
        let i = i.borrow();
        let overlay = &i.as_ref()?.overlay;
        if overlay.is_empty() {
            return None;
        }
        overlay.get(&canonical_path(path)?).cloned()
    })
}

/// Record a read of `path`; a second read at other content marks it
/// [`STAMP_CONFLICT`] (Fable rc5 B2: the last read never hides the first).
fn record_read(path: &Path, stamp: String) {
    INPUTS.with(|i| {
        if let Some(i) = i.borrow_mut().as_mut() {
            let s = i.read.entry(path.to_path_buf()).or_insert_with(|| stamp.clone());
            if *s != stamp {
                *s = STAMP_CONFLICT.into();
            }
        }
    });
}

fn stamp_of(r: &std::io::Result<Vec<u8>>) -> String {
    r.as_ref().map(|b| crate::sha256::sha256_hex(b)).unwrap_or_else(|_| "-".into())
}

/// The stamp a read of `path` over `overlay` (unsaved buffers by canonical
/// path) records now: the SHA-256 of the buffer, else of the file (`-`
/// when missing). Saving, reverting or closing a buffer changes it exactly
/// when the content a package phase would read changes (Fable rc5 B3).
pub fn input_stamp(path: &Path, overlay: &std::collections::HashMap<PathBuf, String>) -> String {
    match canonical_path(path).and_then(|c| overlay.get(&c)) {
        Some(t) => crate::sha256::sha256_hex(t.as_bytes()),
        None => stamp_of(&std::fs::read(path)),
    }
}

/// Read a package input: the overlay's buffer, else the file (recorded
/// either way).
pub fn read_input(path: &Path) -> std::io::Result<Vec<u8>> {
    let r = match overlay_text(path) {
        Some(t) => Ok(t.into_bytes()),
        None if !input_allowed(path) => return Err(outside_workspace(path)),
        None => std::fs::read(path),
    };
    record_read(path, stamp_of(&r));
    r
}

/// Does the package input `path` exist (as a buffer or a file)? A missing
/// file or a buffer is recorded, so creating the file, or editing or
/// closing the buffer, changes the inputs.
pub(crate) fn input_is_file(path: &Path) -> bool {
    if let Some(t) = overlay_text(path) {
        record_read(path, crate::sha256::sha256_hex(t.as_bytes()));
        return true;
    }
    if !input_allowed(path) {
        return false;
    }
    let found = path.is_file();
    if !found {
        record_read(path, "-".into());
    }
    found
}

/// Unsaved buffers under `dir` with no file on disk yet, as `(relative
/// path, path)`: new modules the package already has in the editor.
pub(crate) fn overlay_new_files(dir: &Path) -> Vec<(String, PathBuf)> {
    INPUTS.with(|i| {
        let i = i.borrow();
        let Some(i) = i.as_ref().filter(|i| !i.overlay.is_empty()) else { return Vec::new() };
        let Ok(base) = dir.canonicalize() else { return Vec::new() };
        i.overlay
            .keys()
            .filter(|p| !p.exists())
            .filter_map(|p| {
                let rel: Vec<String> = p.strip_prefix(&base).ok()?.components().map(|c| c.as_os_str().to_string_lossy().to_string()).collect();
                Some((rel.join("/"), dir.join(p.strip_prefix(&base).ok()?)))
            })
            .collect()
    })
}

/// Refuse (`E_TREE_SYMLINK`) when `base` (a build target directory) or any
/// existing directory between it and `path` is a symlink. Missing
/// components are fine: they are created later as real directories. A
/// `path` outside `base` is checked at `base` only. Call this before
/// creating or writing anything under `path`, so a package that ships a
/// `target` (or `target/<pkg>`) symlink cannot redirect build outputs
/// (Fable rc2 High).
pub fn guard_no_symlinks(base: &Path, path: &Path) -> PkgResult<()> {
    guard_no_symlinks_for(base, path, "build outputs are never written through a symlink in the target directory")
}

/// [`guard_no_symlinks`] with the reason the refusal gives (`ker init`,
/// `ker new` and `ker doc --out` use it for the files they write; Fable rc3
/// High). `path` itself is checked too, so a planted file symlink is
/// refused as well as a directory one.
pub fn guard_no_symlinks_for(base: &Path, path: &Path, reason: &str) -> PkgResult<()> {
    let check = |p: &Path| -> PkgResult<bool> {
        match std::fs::symlink_metadata(p) {
            Ok(m) if m.file_type().is_symlink() => Err(PkgError::new("E_TREE_SYMLINK", format!("{} is a symlink; {}", p.display(), reason))),
            Ok(_) => Ok(true),
            Err(e) if matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory) => Ok(false),
            Err(e) => Err(PkgError::io("E_IO", p, e)),
        }
    };
    // Rebuilt from its components, so a trailing slash (`lnk/`) cannot make
    // `lstat` follow a link (Fable rc4 High).
    let base: PathBuf = base.components().collect();
    let mut cur = base.clone();
    if !check(&cur)? {
        return Ok(());
    }
    let path: PathBuf = path.components().collect();
    let Ok(rest) = path.strip_prefix(&base) else { return Ok(()) };
    for comp in rest.components() {
        match comp {
            std::path::Component::Normal(s) => cur.push(s),
            std::path::Component::CurDir => continue,
            _ => return Err(PkgError::new("E_TREE_SYMLINK", format!("{} leaves {}", path.display(), base.display()))),
        }
        if !check(&cur)? {
            return Ok(());
        }
    }
    Ok(())
}

/// Refuse (`E_TREE_SYMLINK`) when the directory `path` a command writes
/// into is a symlink or any existing directory on the way to it is
/// (after normalizing trusted OS system-symlink prefixes on absolute paths).
/// A missing directory (created later as a real one) does not end the walk,
/// and `..` steps back over the component before it, which was checked not
/// to be a link, so `nope/../lnk/api` checks `lnk`.
pub fn guard_out_dir(path: &Path, reason: &str) -> PkgResult<()> {
    use std::path::Component;
    let path: PathBuf = path.components().collect();
    let path = crate::fs_atomic::normalize_trusted_prefix(&path);
    let mut cur = PathBuf::new();
    for c in path.components() {
        match c {
            Component::ParentDir if matches!(cur.components().next_back(), Some(Component::Normal(_))) => {
                cur.pop();
                continue;
            }
            Component::ParentDir if matches!(cur.components().next_back(), Some(Component::RootDir)) => {
                continue;
            }
            Component::CurDir => continue,
            c => cur.push(c),
        }
        match std::fs::symlink_metadata(&cur) {
            Ok(m) if m.file_type().is_symlink() => return Err(PkgError::new("E_TREE_SYMLINK", format!("{} is a symlink; {}", cur.display(), reason))),
            Ok(_) => {}
            Err(e) if matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory) => {}
            Err(e) => return Err(PkgError::io("E_IO", &cur, e)),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digests_are_real_sha256_and_validated() {
        // FIPS 180-4 test vector for "abc".
        assert_eq!(digest_of(b"abc"), "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert!(is_sha256_digest(&digest_of(b"x")));
        assert!(!is_sha256_digest("sha256:abc"));
        assert!(!is_sha256_digest("md5:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
        assert!(!is_sha256_digest("sha256:BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD"));
    }

    #[test]
    fn hash_buf_is_length_delimited() {
        let a = HashBuf::new("t").str("ab").str("c").digest();
        let b = HashBuf::new("t").str("a").str("bc").digest();
        assert_ne!(a, b);
    }

    #[test]
    fn errors_render_with_location() {
        let e = PkgError::at("E_X", "ker.toml", 3, 7, "bad");
        assert_eq!(e.to_string(), "ker.toml:3:7: E_X: bad");
        assert_eq!(PkgError::new("E_Y", "msg").to_string(), "E_Y: msg");
    }
}
