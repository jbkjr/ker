//! Host environment abstraction (`HostEnv`), real-process `StdHost`,
//! hermetic `CaptureHost`, `SplitMix64` RNG, and confined directory capability
//! handles wrapping [`crate::os_fs`].

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::{Arc, Mutex};

use crate::eval::DEFAULT_SEED;

/// A handle to a confined directory capability (`ReadDir` or `WriteDir`),
/// backed by the active [`HostEnv`] (on [`StdHost`], [`crate::os_fs`] enforces
/// no `..`, no symlinks, and no mount crossings).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DirValue {
    Read(u64),
    Write(u64),
}

impl fmt::Debug for DirValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DirValue::Read(_) => write!(f, "<ReadDir>"),
            DirValue::Write(_) => write!(f, "<WriteDir>"),
        }
    }
}

/// Evaluator counters, reported by `RuntimeStats.bench_report_stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvalStats {
    /// Machine steps (IR expressions evaluated).
    pub steps: u64,
    pub calls: u64,
    /// Heap values built (constructors with fields, tuples, records, arrays, closures).
    pub allocs: u64,
    pub performs: u64,
    pub resumes: u64,
    pub handlers: u64,
    /// Live gauges at the observation point, independent of stats reset.
    pub shared_cells: u64,
    pub snapshot_bytes: u64,
}

impl EvalStats {
    pub(crate) fn since(&self, mark: &EvalStats) -> EvalStats {
        EvalStats {
            steps: self.steps - mark.steps,
            calls: self.calls - mark.calls,
            allocs: self.allocs - mark.allocs,
            performs: self.performs - mark.performs,
            resumes: self.resumes - mark.resumes,
            handlers: self.handlers - mark.handlers,
            shared_cells: self.shared_cells,
            snapshot_bytes: self.snapshot_bytes,
        }
    }

    /// One line: `[stats label] mode=eval steps=… calls=… …`.
    pub fn report_line(&self, label: &str) -> String {
        format!(
            "[stats {}] mode=eval (reference evaluator; reuse counters need --native) steps={} calls={} allocs={} performs={} resumes={} handlers={} shared_cells={} snapshot_bytes={}",
            label, self.steps, self.calls, self.allocs, self.performs, self.resumes, self.handlers, self.shared_cells, self.snapshot_bytes
        )
    }
}

/// The `std::IoErrorKind` of a failed file operation (constructor tags in
/// declaration order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoKind {
    NotFound,
    PermissionDenied,
    PathEscape,
    AlreadyExists,
    InvalidInput,
    Other,
}

impl IoKind {
    pub fn name(self) -> &'static str {
        match self {
            IoKind::NotFound => "NotFound",
            IoKind::PermissionDenied => "PermissionDenied",
            IoKind::PathEscape => "PathEscape",
            IoKind::AlreadyExists => "AlreadyExists",
            IoKind::InvalidInput => "InvalidInput",
            IoKind::Other => "Other",
        }
    }

    pub(crate) fn tag(self) -> u32 {
        self as u32
    }
}

/// A failed host file operation, surfaced to the program as `Err(IoError)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostIoError {
    pub kind: IoKind,
    pub message: String,
}

impl HostIoError {
    pub fn from_io(e: &std::io::Error, message: String) -> HostIoError {
        use std::io::ErrorKind as K;
        let kind = match e.kind() {
            K::NotFound => IoKind::NotFound,
            K::PermissionDenied => IoKind::PermissionDenied,
            K::AlreadyExists => IoKind::AlreadyExists,
            K::InvalidInput | K::InvalidData => IoKind::InvalidInput,
            _ => IoKind::Other,
        };
        HostIoError { kind, message }
    }

    /// A confined-directory failure on `path`: a path that leaves the
    /// directory (`..`, an absolute path, a symlink or mount crossing) is
    /// `PathEscape`.
    pub fn from_os_fs(e: &crate::os_fs::OsFsError, path: &str) -> HostIoError {
        use crate::os_fs::OsFsErrorKind as K;
        // A directory a `ker.caps` scope denied (`fs::open_read_dir` on the
        // denial marker): `PermissionDenied`, as in the native runtime.
        if let Some(denied) = caps_denied(path) {
            return denied;
        }
        let kind = match e.kind {
            K::InvalidPath if path.starts_with('/') || path.split('/').any(|c| c == "..") => IoKind::PathEscape,
            K::SymlinkEscape | K::MountCrossing => IoKind::PathEscape,
            K::InvalidPath | K::InvalidRange | K::InvalidUtf8 => IoKind::InvalidInput,
            K::NotFound => IoKind::NotFound,
            K::PermissionDenied => IoKind::PermissionDenied,
            K::AlreadyExists => IoKind::AlreadyExists,
            K::IsDirectory | K::NotDirectory | K::Unsupported | K::Other(_) => IoKind::Other,
        };
        HostIoError { kind, message: e.message.clone() }
    }
}

/// Open OS-confined directory capability handles (`os_fs::ReadDir` /
/// `os_fs::WriteDir`) keyed by host handle ID.
pub struct DirTable {
    next: u64,
    reads: BTreeMap<u64, crate::os_fs::ReadDir>,
    writes: BTreeMap<u64, crate::os_fs::WriteDir>,
}

impl Default for DirTable {
    fn default() -> Self {
        DirTable { next: 1, reads: BTreeMap::new(), writes: BTreeMap::new() }
    }
}

impl fmt::Debug for DirTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DirTable").field("reads", &self.reads.len()).field("writes", &self.writes.len()).finish()
    }
}

impl DirTable {
    fn open_err(e: &crate::os_fs::OsFsError, path: &str) -> HostIoError {
        let mut he = HostIoError::from_os_fs(e, path);
        if he.kind == IoKind::PathEscape {
            // The root itself may be any path.
            he.kind = IoKind::InvalidInput;
        }
        he.message = format!("cannot open directory: {}", he.message);
        he
    }

    pub fn open_read_dir(&mut self, path: &str) -> Result<u64, HostIoError> {
        if let Some(mut denied) = caps_denied(path) {
            denied.message = format!("cannot open directory: {}", denied.message);
            return Err(denied);
        }
        let d = crate::os_fs::ReadDir::open(std::path::Path::new(path)).map_err(|e| Self::open_err(&e, path))?;
        let id = self.next;
        self.next += 1;
        self.reads.insert(id, d);
        Ok(id)
    }

    pub fn open_write_dir(&mut self, path: &str) -> Result<u64, HostIoError> {
        if let Some(mut denied) = caps_denied(path) {
            denied.message = format!("cannot open directory: {}", denied.message);
            return Err(denied);
        }
        let d = crate::os_fs::WriteDir::open(std::path::Path::new(path)).map_err(|e| Self::open_err(&e, path))?;
        let id = self.next;
        self.next += 1;
        self.writes.insert(id, d);
        Ok(id)
    }

    pub fn dir_read_text(&mut self, handle: u64, rel: &str) -> Result<String, HostIoError> {
        let d = self.reads.get(&handle).ok_or_else(|| HostIoError { kind: IoKind::InvalidInput, message: "unknown or closed read directory handle".into() })?;
        d.read_text(rel).map_err(|e| HostIoError::from_os_fs(&e, rel))
    }

    pub fn dir_read_bytes(&mut self, handle: u64, rel: &str) -> Result<Vec<u8>, HostIoError> {
        let d = self.reads.get(&handle).ok_or_else(|| HostIoError { kind: IoKind::InvalidInput, message: "unknown or closed read directory handle".into() })?;
        d.read_bytes(rel).map_err(|e| HostIoError::from_os_fs(&e, rel))
    }

    pub fn dir_read_range(&mut self, handle: u64, rel: &str, offset: i64, len: i64) -> Result<Vec<u8>, HostIoError> {
        let d = self.reads.get(&handle).ok_or_else(|| HostIoError { kind: IoKind::InvalidInput, message: "unknown or closed read directory handle".into() })?;
        d.read_range(rel, offset, len).map_err(|e| HostIoError::from_os_fs(&e, rel))
    }

    pub fn dir_list_dir(&mut self, handle: u64, rel: &str) -> Result<Vec<String>, HostIoError> {
        let d = self.reads.get(&handle).ok_or_else(|| HostIoError { kind: IoKind::InvalidInput, message: "unknown or closed read directory handle".into() })?;
        d.list_dir(rel).map_err(|e| HostIoError::from_os_fs(&e, rel))
    }

    pub fn dir_write_text(&mut self, handle: u64, rel: &str, content: &str) -> Result<(), HostIoError> {
        let d = self.writes.get(&handle).ok_or_else(|| HostIoError { kind: IoKind::InvalidInput, message: "unknown or closed write directory handle".into() })?;
        d.write_text(rel, content).map_err(|e| HostIoError::from_os_fs(&e, rel))
    }

    pub fn dir_close(&mut self, handle: u64) {
        self.reads.remove(&handle);
        self.writes.remove(&handle);
    }
}

// ---------------------------------------------------------------------------
// `ker.caps` directory scopes at run time (A4/F-B3)
//
// In package mode, [`crate::pkg::scope::instrument`] puts a *probe* in front
// of every file-system operation a dependency's code performs: a host
// `ReadFS.read_file` of `CAPS_PROBE_MAGIC pkg \1 mode \1 dirs \1 path` (dirs
// separated by `\2`) on an effect nothing handles. The host answers with the
// path to use: the original one when it lies under a granted directory, or
// a denial marker (`CAPS_DENIED_PREFIX message`) that every host file
// operation (here and in the native runtime) refuses with
// `PermissionDenied`. The same check runs in `runtime/runtime_v2.c`.

/// Prefix of a scope probe's argument.
pub const CAPS_PROBE_MAGIC: &str = "\u{1}kercaps\u{1}";
/// Prefix of the path a denied probe answers with (a NUL, so it can never
/// name a real file).
pub const CAPS_DENIED_PREFIX: &str = "\u{0}ker.caps: ";

/// Whether `host` matches a `net_hosts` pattern (`*.suffix` matches any
/// proper subdomain; anything else must be equal, ignoring ASCII case).
pub fn net_host_matches(pattern: &str, host: &str) -> bool {
    let (pattern, host) = (pattern.to_ascii_lowercase(), host.to_ascii_lowercase());
    match pattern.strip_prefix("*.") {
        Some(suffix) => host.len() > suffix.len() + 1 && host.ends_with(&format!(".{}", suffix)),
        None => host == pattern,
    }
}

/// Answer a scope probe: `Some(path to use)` when `arg` is one, `None` for
/// an ordinary path. An allowed path is answered with its fully resolved
/// form (every symlink followed, [`caps_resolve`]), so the operation that
/// follows opens exactly the file the check approved, never a dangling
/// symlink's target outside the scope (audit N2). A denial is also reported
/// on standard error.
pub fn caps_probe(arg: &str) -> Option<String> {
    let rest = arg.strip_prefix(CAPS_PROBE_MAGIC)?;
    let mut parts = rest.splitn(4, '\u{1}');
    let (pkg, mode, dirs, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let dirs: Vec<&str> = dirs.split('\u{2}').filter(|d| !d.is_empty()).collect();
    // v1.2: a call chain probes once per restricted package; a path an
    // earlier package already refused stays refused, with its message.
    if path.starts_with(CAPS_DENIED_PREFIX) {
        return Some(path.to_string());
    }
    if mode == "connect to" || mode == "listen on" {
        // v0.6 `net_hosts`: the "dirs" are host patterns (`api.example.com`,
        // `*.cdn.example.com`, `127.0.0.1`); deny by default.
        if !path.is_empty() && !path.contains(['\0', '\u{1}', '\u{2}']) && dirs.iter().any(|p| net_host_matches(p, path)) {
            return Some(path.to_string());
        }
        let shown = if dirs.is_empty() { "no host".to_string() } else { format!("only {}", dirs.iter().map(|d| format!("`{}`", d)).collect::<Vec<_>>().join(", ")) };
        let msg = format!("dependency `{}` may {} {} (not `{}`)", pkg, mode, shown, path.replace('\0', "\\0"));
        eprintln!("ker.caps: denied: {}", msg);
        return Some(format!("{}{}", CAPS_DENIED_PREFIX, msg));
    }
    if let Some(resolved) = caps_allowed_target(&dirs, path) {
        if let Some(s) = resolved.to_str() {
            return Some(s.to_string());
        }
    }
    let shown = if dirs.is_empty() { "no directory".to_string() } else { format!("only under {}", dirs.iter().map(|d| format!("`{}`", d)).collect::<Vec<_>>().join(", ")) };
    let msg = format!("dependency `{}` may {} {} (not `{}`)", pkg, mode, shown, path.replace('\0', "\\0"));
    eprintln!("ker.caps: denied: {}", msg);
    Some(format!("{}{}", CAPS_DENIED_PREFIX, msg))
}

/// The error a host file operation on a denial marker returns.
pub fn caps_denied(path: &str) -> Option<HostIoError> {
    path.strip_prefix(CAPS_DENIED_PREFIX).map(|m| HostIoError { kind: IoKind::PermissionDenied, message: format!("ker.caps: {}", m) })
}

/// Whether `path` (relative to the working directory) resolves to one of
/// the absolute, canonical `dirs` or beneath one (see [`caps_resolve`]).
pub fn caps_path_allowed(dirs: &[&str], path: &str) -> bool {
    caps_allowed_target(dirs, path).is_some()
}

/// The fully resolved target of `path` when it lies under one of `dirs`.
fn caps_allowed_target(dirs: &[&str], path: &str) -> Option<std::path::PathBuf> {
    if dirs.is_empty() || path.is_empty() || path.contains('\0') {
        return None;
    }
    let resolved = caps_resolve(path)?;
    dirs.iter().any(|d| resolved.starts_with(std::path::Path::new(d))).then_some(resolved)
}

/// Most symlinks [`caps_resolve`] follows (as the kernel's `MAXSYMLINKS`).
const CAPS_MAX_SYMLINKS: usize = 40;

/// Resolve `path` (relative to the working directory) the way the kernel
/// would open it, without requiring it to exist: walk it component by
/// component from the root, `lstat` every component including the last,
/// and follow every symlink found, even a dangling one (its target is
/// resolved relative to the link's directory, at most
/// [`CAPS_MAX_SYMLINKS`] links). Components that do not exist yet are kept
/// as written. `None`
/// when the path cannot be resolved (a symlink loop, an unreadable
/// directory). Audit N2: `.shared/dang -> ../secret/x` resolves to
/// `secret/x`, not to `.shared/dang`.
pub fn caps_resolve(path: &str) -> Option<std::path::PathBuf> {
    use std::collections::VecDeque;
    use std::ffi::OsString;
    use std::path::{Component, Path, PathBuf};
    let p = Path::new(path);
    let abs = if p.is_absolute() { p.to_path_buf() } else { std::env::current_dir().ok()?.join(p) };
    let mut todo: VecDeque<OsString> = VecDeque::new();
    let push_front = |todo: &mut VecDeque<OsString>, p: &Path| {
        let parts: Vec<OsString> = p.components().filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_os_string()),
            Component::ParentDir => Some(OsString::from("..")),
            _ => None,
        }).collect();
        for s in parts.into_iter().rev() {
            todo.push_front(s);
        }
    };
    push_front(&mut todo, &abs);
    let mut out = PathBuf::from("/");
    let mut links = 0usize;
    while let Some(comp) = todo.pop_front() {
        if comp == ".." {
            out.pop();
            continue;
        }
        // Every component is `lstat`ed, also after a missing one: `..` can
        // climb back to directories that exist.
        let candidate = out.join(&comp);
        match std::fs::symlink_metadata(&candidate) {
            Ok(m) if m.file_type().is_symlink() => {
                links += 1;
                if links > CAPS_MAX_SYMLINKS {
                    return None;
                }
                let target = std::fs::read_link(&candidate).ok()?;
                // Fable rc3 High: a symlink with an empty target
                // (`.d/e -> ""`) names nothing the kernel can open, and the
                // native runtime's `caps_canonical` denies it. The evaluator
                // denies it too, rather than resolving it to `.d` itself.
                if target.as_os_str().is_empty() {
                    return None;
                }
                if target.is_absolute() {
                    out = PathBuf::from("/");
                }
                push_front(&mut todo, &target);
            }
            Ok(_) => out = candidate,
            Err(e) if matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory) => out = candidate,
            Err(_) => return None,
        }
    }
    Some(out)
}

/// The world outside the program: what unhandled host operations do.
pub trait HostEnv: Send {
    fn println(&mut self, s: &str);
    fn print(&mut self, s: &str);
    /// Text for standard error (`Stderr.eprint`; `eprintln` adds the
    /// newline). Defaults to the process's standard error.
    fn eprint(&mut self, s: &str) {
        use std::io::Write;
        let err = std::io::stderr();
        let mut l = err.lock();
        let _ = write!(l, "{}", s);
        let _ = l.flush();
    }
    /// One line of input without its terminator (`\n`, and one `\r` before
    /// it or before end of input), or an error for unreadable or non-UTF-8
    /// input (the evaluator traps on it, like the native runtime).
    fn read_line(&mut self) -> Result<String, String>;
    fn bench_reset_stats(&mut self) {}
    /// `stats` counts from the last `bench_reset_stats` (or program start).
    fn bench_report_stats(&mut self, label: &str, stats: &EvalStats);
    /// A failure becomes the program's `Err(IoError)` (never a trap).
    fn read_file(&mut self, path: &str) -> Result<String, HostIoError>;
    fn write_file(&mut self, path: &str, content: &str) -> Result<(), HostIoError>;
    /// Open a confined read-only directory capability (`fs::open_read_dir`).
    fn open_read_dir(&mut self, path: &str) -> Result<u64, HostIoError> {
        let _ = path;
        Err(HostIoError { kind: IoKind::PermissionDenied, message: "this host does not provide directory capabilities".into() })
    }
    /// Open a confined writable directory capability (`fs::open_write_dir`).
    fn open_write_dir(&mut self, path: &str) -> Result<u64, HostIoError> {
        let _ = path;
        Err(HostIoError { kind: IoKind::PermissionDenied, message: "this host does not provide directory capabilities".into() })
    }
    /// Read a UTF-8 file relative to an open `ReadDir` capability handle.
    fn dir_read_text(&mut self, handle: u64, path: &str) -> Result<String, HostIoError> {
        let _ = (handle, path);
        Err(HostIoError { kind: IoKind::PermissionDenied, message: "this host does not provide directory capabilities".into() })
    }
    /// Read the entire file as bytes relative to an open `ReadDir` handle.
    fn dir_read_bytes(&mut self, handle: u64, path: &str) -> Result<Vec<u8>, HostIoError> {
        let _ = (handle, path);
        Err(HostIoError { kind: IoKind::PermissionDenied, message: "this host does not provide directory capabilities".into() })
    }
    /// Read exactly `len` bytes from `offset` relative to an open `ReadDir` handle.
    fn dir_read_range(&mut self, handle: u64, path: &str, offset: i64, len: i64) -> Result<Vec<u8>, HostIoError> {
        let _ = (handle, path, offset, len);
        Err(HostIoError { kind: IoKind::PermissionDenied, message: "this host does not provide directory capabilities".into() })
    }
    /// List entries of a subdirectory relative to an open `ReadDir` handle.
    fn dir_list_dir(&mut self, handle: u64, path: &str) -> Result<Vec<String>, HostIoError> {
        let _ = (handle, path);
        Err(HostIoError { kind: IoKind::PermissionDenied, message: "this host does not provide directory capabilities".into() })
    }
    /// Write a UTF-8 file relative to an open `WriteDir` capability handle.
    fn dir_write_text(&mut self, handle: u64, path: &str, content: &str) -> Result<(), HostIoError> {
        let _ = (handle, path, content);
        Err(HostIoError { kind: IoKind::PermissionDenied, message: "this host does not provide directory capabilities".into() })
    }
    /// Release an open directory capability handle.
    fn dir_close(&mut self, handle: u64) {
        let _ = handle;
    }
    fn now_ms(&mut self) -> i64;
    /// Uniform in `[0, 1)`.
    fn uniform(&mut self) -> f64;
    /// Uniform in `[lo, hi]` (`lo <= hi` is checked by the evaluator).
    fn rand_int(&mut self, lo: i64, hi: i64) -> i64;
    /// v0.6 `Net.<op>` (`net_listen`, `net_port`, `net_accept`,
    /// `net_connect`, `net_read`, `net_write`, `net_close`) with scalar
    /// arguments (strings and integers): the reply (an integer handle or
    /// byte count, text, or null), or an I/O error. A host without a network
    /// refuses every operation.
    fn net(&mut self, op: &str, args: &[crate::json::Json]) -> Result<crate::json::Json, HostIoError> {
        let _ = args;
        Err(HostIoError { kind: IoKind::PermissionDenied, message: format!("E_NET_UNAVAILABLE: this host provides no network (`{}`)", op) })
    }
    /// v0.6 `std::process` `Process.spawn`: `req` holds the validated spec
    /// (`program`, `args`, `env`, `clear_env`, `cwd`, `stdin`) and
    /// `timeout_ms`; the reply is `{status, stdout, stderr}`, or an error
    /// whose message starts with its `E_PROCESS_*` code. A host without
    /// process support refuses.
    fn process(&mut self, req: &crate::json::Json) -> Result<crate::json::Json, HostIoError> {
        let _ = req;
        Err(HostIoError { kind: IoKind::PermissionDenied, message: "E_PROCESS_UNAVAILABLE: this host cannot start programs".into() })
    }
    /// v1.2 `Args.args`: the program's command-line arguments (after the
    /// first `--` of `ker run`, without the program name). A host without
    /// arguments answers `[]`.
    fn args(&mut self) -> Vec<String> {
        Vec::new()
    }
    /// v1.2 `Env.env_var`: `Ok(None)` for an unset variable, `Ok(Some(v))`
    /// for a set one (possibly empty), `E_ENV_NAME` (`InvalidInput`) for an
    /// empty name or one with `=` or NUL, `E_ENV_NOT_UTF8` (`InvalidInput`,
    /// never `None`) for a value that is not UTF-8, and `E_ENV_DENIED`
    /// (`PermissionDenied`) for a name a `ker.caps` scope check replaced by
    /// its denial marker. A hermetic host has no variables.
    fn env_var(&mut self, name: &str) -> Result<Option<String>, HostIoError> {
        env_precheck(name)?;
        Ok(None)
    }
    /// v1.2 `ker.caps` `env_vars` check a restricted dependency's
    /// `env_var(name)` runs first (see [`crate::pkg::scope`]): the name to
    /// look up, or a denial marker. Pure policy over `spec`, run before any
    /// lookup and never recorded or replayed.
    fn check_env_scope(&mut self, spec: &str, name: &str) -> String {
        caps_scope_env(spec, name)
    }
    /// v1.2 `ker.caps` `net_hosts` check a restricted dependency's
    /// `net_dial(host, ..)` runs first, before any DNS query: the host, or a
    /// denial marker. A host with a network also keeps the chain's patterns
    /// for the dial that follows (a resolved non-public address must be
    /// granted too). Never recorded or replayed.
    fn check_dial_scope(&mut self, spec: &str, host: &str) -> String {
        caps_scope_dial(spec, host).0
    }
    /// v1.2: a restricted dependency is about to spawn a process; its child
    /// inherits only the environment variables every package on the call
    /// chain may read (see [`caps_scope_spawn`]). Never recorded.
    fn check_spawn_scope(&mut self, spec: &str) {
        let _ = spec;
    }
    /// Non-recoverable host failure (e.g. strict L5 replay divergence) that
    /// must abort evaluation immediately rather than letting the program keep
    /// running on placeholder values.
    fn fatal_error(&self) -> Option<(&'static str, String)> {
        None
    }
}

// ---------------------------------------------------------------------------
// v1.2 `Env`, `ker.caps` scope checks and `net_dial`

/// The checks every `env_var` lookup makes before reading anything: a
/// `ker.caps` denial marker is `E_ENV_DENIED` (whether or not the variable
/// exists), and an empty name or one with `=` or NUL is `E_ENV_NAME`.
pub fn env_precheck(name: &str) -> Result<(), HostIoError> {
    if let Some(m) = name.strip_prefix(CAPS_DENIED_PREFIX) {
        return Err(HostIoError { kind: IoKind::PermissionDenied, message: m.to_string() });
    }
    if name.is_empty() || name.contains(['=', '\0']) {
        return Err(HostIoError { kind: IoKind::InvalidInput, message: "E_ENV_NAME: an environment variable name must be non-empty and contain no `=` or NUL".into() });
    }
    Ok(())
}

/// A non-UTF-8 value is an error (`E_ENV_NOT_UTF8`), never `None`.
pub fn env_value(name: &str, v: Option<std::ffi::OsString>) -> Result<Option<String>, HostIoError> {
    match v {
        None => Ok(None),
        Some(v) => v.into_string().map(Some).map_err(|_| HostIoError { kind: IoKind::InvalidInput, message: format!("E_ENV_NOT_UTF8: the value of `{}` is not valid UTF-8", name) }),
    }
}

/// `env_var` against the process environment.
pub fn env_lookup(name: &str) -> Result<Option<String>, HostIoError> {
    env_precheck(name)?;
    env_value(name, std::env::var_os(name))
}

/// The call chain of a v1.2 scope check: every restricted package the
/// operation runs on behalf of, each with its granted items (`env_vars`
/// names or `net_hosts` patterns). Encoded as `pkg \1 item \2 item ...`,
/// packages separated by `\3`.
pub fn caps_scope_chain(spec: &str) -> Vec<(&str, Vec<&str>)> {
    spec.split('\u{3}')
        .filter(|e| !e.is_empty())
        .map(|e| {
            let (pkg, items) = e.split_once('\u{1}').unwrap_or((e, ""));
            (pkg, items.split('\u{2}').filter(|i| !i.is_empty()).collect())
        })
        .collect()
}

/// v1.2 Wave 6A (DB-1): the dynamic `ker.caps` scope `cur` (the restricted
/// packages whose code is active on the stack, `\u{1}`-separated, in the
/// order they joined) with the packages of `spec` (same encoding) added.
/// The native runtime's `kt_caps_dyn_enter` computes the same string.
pub fn caps_dyn_union(cur: &str, spec: &str) -> String {
    let mut out = cur.to_string();
    for p in spec.split('\u{1}').filter(|p| !p.is_empty()) {
        if !out.split('\u{1}').any(|q| q == p) {
            if !out.is_empty() {
                out.push('\u{1}');
            }
            out.push_str(p);
        }
    }
    out
}

/// The grant entry (`pkg \1 items`) of `pkg` in a scope table (entries
/// separated by `\3`, as a chain spec), if it restricts `pkg`.
pub fn caps_table_entry<'a>(table: &'a str, pkg: &str) -> Option<&'a str> {
    table.split('\u{3}').find(|e| e.split_once('\u{1}').map_or(*e, |(p, _)| p) == pkg && !e.is_empty())
}

/// The chain-spec entries (`\3pkg\1items` each) of the dynamic scope `cur`
/// that `table` restricts, appended to an instrumented site's static spec
/// (`scope_env`, `scope_dial`, `scope_spawn`).
pub fn caps_dyn_view(cur: &str, table: &str) -> String {
    let mut out = String::new();
    for p in cur.split('\u{1}').filter(|p| !p.is_empty()) {
        if let Some(e) = caps_table_entry(table, p) {
            out.push('\u{3}');
            out.push_str(e);
        }
    }
    out
}

/// The `env_vars` check: `name` when every package on the chain grants
/// exactly that name, else a denial marker (`E_ENV_DENIED`), the same
/// whether or not the variable exists.
pub fn caps_scope_env(spec: &str, name: &str) -> String {
    if name.starts_with(CAPS_DENIED_PREFIX) {
        return name.to_string();
    }
    for (pkg, names) in caps_scope_chain(spec) {
        if !names.iter().any(|n| *n == name) {
            eprintln!("ker.caps: denied: dependency `{}` may not read environment variable `{}`", pkg, name.replace('\0', "\\0"));
            return format!("{}E_ENV_DENIED: ker.caps: dependency `{}` may not read this environment variable", CAPS_DENIED_PREFIX, pkg);
        }
    }
    name.to_string()
}

/// The `net_hosts` of every package on a `net_dial`'s call chain, kept by
/// the host between the scope check and the dial it guards.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DialTicket {
    pub host: String,
    pub sets: Vec<(String, Vec<String>)>,
}

/// The `net_dial` scope check (before any DNS): `host` when every package
/// on the chain grants it ([`crate::pkg::caps::host_matches`]: IP literals
/// by address, `*.suffix` for proper subdomains only), else a denial marker
/// (`E_NET_DENIED`). The ticket carries the chain's patterns to the dial.
pub fn caps_scope_dial(spec: &str, host: &str) -> (String, Option<DialTicket>) {
    if host.starts_with(CAPS_DENIED_PREFIX) {
        return (host.to_string(), None);
    }
    let chain = caps_scope_chain(spec);
    if chain.is_empty() {
        return (host.to_string(), None);
    }
    for (pkg, pats) in &chain {
        if host.is_empty() || host.contains(['\0', '\u{1}', '\u{2}', '\u{3}']) || !pats.iter().any(|p| crate::pkg::caps::host_matches(p, host)) {
            let shown = if pats.is_empty() { "no host".to_string() } else { format!("only {}", pats.iter().map(|d| format!("`{}`", d)).collect::<Vec<_>>().join(", ")) };
            let msg = format!("dependency `{}` may dial {} (not `{}`)", pkg, shown, host.replace('\0', "\\0"));
            eprintln!("ker.caps: denied: {}", msg);
            return (format!("{}{}", CAPS_DENIED_PREFIX, msg), None);
        }
    }
    let sets = chain.iter().map(|(p, pats)| (p.to_string(), pats.iter().map(|s| s.to_string()).collect())).collect();
    (host.to_string(), Some(DialTicket { host: host.to_string(), sets }))
}

/// The environment variables a restricted dependency's child process
/// inherits: those every package on the chain may read (none when one of
/// them has no `Env` grant).
pub fn caps_scope_spawn(spec: &str) -> Vec<String> {
    let chain = caps_scope_chain(spec);
    let Some(((_, first), rest)) = chain.split_first() else { return Vec::new() };
    first.iter().filter(|n| rest.iter().all(|(_, ns)| ns.contains(n))).map(|s| s.to_string()).collect()
}

/// A `net_dial` host: an IP literal, or a DNS name to resolve once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DialHost {
    Ip(std::net::IpAddr),
    Name(String),
}

/// Strict `net_dial` host validation (shared with `runtime/rt_net.c`): an
/// IPv4 dotted quad, an IPv6 literal (bare or bracketed), or a lowercase
/// LDH name (at most 253 bytes; labels of 1..63 `[a-z0-9-]` bytes that
/// neither start nor end with `-`; a last label that is not all digits, so
/// `0x7f.1` and `2130706433` are not names a resolver may read as numbers).
pub fn dial_host(host: &str) -> Result<DialHost, HostIoError> {
    let invalid = || HostIoError { kind: IoKind::InvalidInput, message: format!("E_NET_INVALID: `{}` is not an IP literal or a lowercase DNS name", host.replace('\0', "\\0")) };
    if let Some(inner) = host.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        return inner.parse::<std::net::Ipv6Addr>().map(|a| DialHost::Ip(std::net::IpAddr::V6(a))).map_err(|_| invalid());
    }
    if host.contains(':') {
        return host.parse::<std::net::Ipv6Addr>().map(|a| DialHost::Ip(std::net::IpAddr::V6(a))).map_err(|_| invalid());
    }
    if let Ok(a) = host.parse::<std::net::Ipv4Addr>() {
        return Ok(DialHost::Ip(std::net::IpAddr::V4(a)));
    }
    if host.is_empty() || host.len() > 253 {
        return Err(invalid());
    }
    let labels: Vec<&str> = host.split('.').collect();
    for l in &labels {
        let b = l.as_bytes();
        if b.is_empty() || b.len() > 63 || b[0] == b'-' || b[b.len() - 1] == b'-' || !b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'-') {
            return Err(invalid());
        }
    }
    if labels.last().is_some_and(|l| l.bytes().all(|c| c.is_ascii_digit())) {
        return Err(invalid());
    }
    Ok(DialHost::Name(host.to_string()))
}

/// The IPv4 address an IPv6 address embeds: IPv4-mapped (`::ffff:0:0/96`)
/// or the NAT64 well-known prefix (`64:ff9b::/96`).
pub fn embedded_v4(a: &std::net::Ipv6Addr) -> Option<std::net::Ipv4Addr> {
    let s = a.segments();
    let tail = std::net::Ipv4Addr::new((s[6] >> 8) as u8, s[6] as u8, (s[7] >> 8) as u8, s[7] as u8);
    if s[..5] == [0, 0, 0, 0, 0] && s[5] == 0xffff {
        return Some(tail);
    }
    if s[..6] == [0x64, 0xff9b, 0, 0, 0, 0] {
        return Some(tail);
    }
    None
}

/// Whether `ip` is a public unicast address (shared with
/// `runtime/rt_net.c`). Non-public: IPv4 `0/8`, `10/8`, `100.64/10`,
/// `127/8`, `169.254/16`, `172.16/12`, `192.0.0/24`, `192.0.2/24`,
/// `192.168/16`, `198.18/15`, `198.51.100/24`, `203.0.113/24`, `224/4`,
/// `240/4`; IPv6 `::/96` (including `::/128`, `::1/128`, and IPv4-compatible
/// `::a.b.c.d`), `fc00::/7`, `fe80::/10`, `ff00::/8`, `2001:db8::/32`,
/// `2002::/16`, `2001:0000::/32`, `64:ff9b:1::/48`; and any IPv6 address
/// embedding a non-public IPv4 one ([`embedded_v4`]).
pub fn ip_is_public(ip: &std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(a) => {
            let o = a.octets();
            !(o[0] == 0
                || o[0] == 10
                || (o[0] == 100 && (o[1] & 0xc0) == 64)
                || o[0] == 127
                || (o[0] == 169 && o[1] == 254)
                || (o[0] == 172 && (o[1] & 0xf0) == 16)
                || (o[0] == 192 && o[1] == 0 && o[2] == 0)
                || (o[0] == 192 && o[1] == 0 && o[2] == 2)
                || (o[0] == 192 && o[1] == 168)
                || (o[0] == 198 && (o[1] & 0xfe) == 18)
                || (o[0] == 198 && o[1] == 51 && o[2] == 100)
                || (o[0] == 203 && o[1] == 0 && o[2] == 113)
                || o[0] >= 224)
        }
        std::net::IpAddr::V6(a) => {
            if let Some(v4) = embedded_v4(a) {
                return ip_is_public(&std::net::IpAddr::V4(v4));
            }
            let s = a.segments();
            !(s[..6] == [0, 0, 0, 0, 0, 0]
                || (s[0] & 0xfe00) == 0xfc00
                || (s[0] & 0xffc0) == 0xfe80
                || (s[0] & 0xff00) == 0xff00
                || (s[0] == 0x2001 && s[1] == 0x0db8)
                || s[0] == 0x2002
                || (s[0] == 0x2001 && s[1] == 0x0000)
                || (s[0] == 0x0064 && s[1] == 0xff9b && s[2] == 0x0001))
        }
    }
}

/// Whether a granted `net_hosts` pattern names `ip` literally (an
/// embedded IPv4 address matches its IPv4 pattern too).
fn pattern_names_ip(pattern: &str, ip: &std::net::IpAddr) -> bool {
    let lit = |s: &str| -> Option<std::net::IpAddr> {
        match s.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
            Some(inner) => inner.parse::<std::net::Ipv6Addr>().ok().map(std::net::IpAddr::V6),
            None => s.parse().ok(),
        }
    };
    let Some(p) = lit(pattern) else { return false };
    if p == *ip {
        return true;
    }
    match ip {
        std::net::IpAddr::V6(a) => embedded_v4(a).is_some_and(|v4| p == std::net::IpAddr::V4(v4)),
        _ => false,
    }
}

/// Resolve `name` once via the OS resolver (no ambient env or filesystem hooks).
pub fn resolve_once(name: &str, port: u16) -> Result<Vec<std::net::SocketAddr>, HostIoError> {
    let fail = || HostIoError { kind: IoKind::NotFound, message: format!("E_NET_RESOLVE: `{}` does not resolve", name) };
    use std::net::ToSocketAddrs;
    let out: Vec<std::net::SocketAddr> = (name, port).to_socket_addrs().map_err(|_| fail())?.collect();
    if out.is_empty() {
        Err(fail())
    } else {
        Ok(out)
    }
}

/// [`net_dial_addrs`] parameterized by an explicit resolver callback so tests can
/// inject deterministic resolution/query logging in-process with zero ambient env
/// or filesystem side effects.
pub fn net_dial_addrs_with_resolver<F>(
    host: &str,
    port: i64,
    public_only: bool,
    ticket: Option<&DialTicket>,
    mut resolve: F,
) -> Result<Vec<std::net::SocketAddr>, HostIoError>
where
    F: FnMut(&str, u16) -> Result<Vec<std::net::SocketAddr>, HostIoError>,
{
    if let Some(m) = host.strip_prefix(CAPS_DENIED_PREFIX) {
        return Err(HostIoError { kind: IoKind::PermissionDenied, message: format!("E_NET_DENIED: ker.caps: {}", m) });
    }
    let port = u16::try_from(port).ok().filter(|p| *p != 0).ok_or_else(|| HostIoError { kind: IoKind::InvalidInput, message: format!("E_NET_INVALID: port {} is out of range", port) })?;
    let kind = dial_host(host)?;
    let denied = |why: String| HostIoError { kind: IoKind::PermissionDenied, message: format!("E_NET_DENIED: {}", why) };
    if let Some(t) = ticket {
        for (pkg, pats) in &t.sets {
            if !pats.iter().any(|p| crate::pkg::caps::host_matches(p, host)) {
                return Err(denied(format!("ker.caps: dependency `{}` may not dial `{}`", pkg, host)));
            }
        }
    }
    let addrs = match kind {
        DialHost::Ip(ip) => vec![std::net::SocketAddr::new(ip, port)],
        DialHost::Name(n) => resolve(&n, port)?,
    };
    for a in &addrs {
        let ip = a.ip();
        if ip_is_public(&ip) {
            continue;
        }
        if public_only {
            return Err(denied(format!("`{}` resolves to the non-public address {}", host, ip)));
        }
        if let Some(t) = ticket {
            for (pkg, pats) in &t.sets {
                if !pats.iter().any(|p| pattern_names_ip(p, &ip)) {
                    return Err(denied(format!("ker.caps: dependency `{}` may not dial `{}`: it resolves to the non-public address {}, which its grant does not list", pkg, host, ip)));
                }
            }
        }
    }
    Ok(addrs)
}

/// The approved socket addresses of a `net_dial` (the invariants shared
/// with `runtime/rt_net.c`): a denial marker is refused; the host is
/// validated ([`dial_host`]); the chain's `net_hosts` are checked before
/// any DNS query; the name is resolved once; every resolved address is
/// classified ([`ip_is_public`]) and, when `public_only`, a non-public one
/// refuses the whole dial before any connection, while for a restricted
/// dependency a non-public one must also be granted literally. The caller
/// connects to these exact addresses without resolving again.
pub fn net_dial_addrs(host: &str, port: i64, public_only: bool, ticket: Option<&DialTicket>) -> Result<Vec<std::net::SocketAddr>, HostIoError> {
    net_dial_addrs_with_resolver(host, port, public_only, ticket, resolve_once)
}

/// Hex text of bytes (how `Bytes` travel through [`HostEnv::net`] and the
/// L5 trace).
pub fn bytes_hex(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() * 2);
    for x in b {
        s.push_str(&format!("{:02x}", x));
    }
    s
}

/// The bytes of [`bytes_hex`] text.
pub fn hex_bytes(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

/// Explicit in-process DNS resolver callback for tests (never populated from env).
pub type TestResolverFn = Box<dyn FnMut(&str, u16) -> Result<Vec<std::net::SocketAddr>, HostIoError> + Send>;

/// The real network behind `StdHost` (v0.6 `Net`): blocking TCP sockets
/// by unguessable 63-bit random handle. Hosts are IP literals or `localhost`
/// (no name resolution, like the native reactor); a `ker.caps` denial marker
/// ([`CAPS_DENIED_PREFIX`]) is refused before any socket is made.
#[derive(Default)]
pub struct NetTable {
    listeners: BTreeMap<i64, std::net::TcpListener>,
    conns: BTreeMap<i64, std::net::TcpStream>,
    test_resolver: Option<TestResolverFn>,
    test_resolve_log: Option<Arc<Mutex<Vec<String>>>>,
}

/// The socket address of `host:port`: `E_NET_DENIED` for a host a
/// `ker.caps` scope probe refused, `E_NET_INVALID` for one that is not an
/// IP literal (including bracketed IPv6 like `[::1]`) or `localhost` or a
/// port out of range.
pub fn net_addr(host: &str, port: i64) -> Result<std::net::SocketAddr, HostIoError> {
    if let Some(m) = host.strip_prefix(CAPS_DENIED_PREFIX) {
        return Err(HostIoError { kind: IoKind::PermissionDenied, message: format!("E_NET_DENIED: ker.caps: {}", m) });
    }
    let port = u16::try_from(port).map_err(|_| HostIoError { kind: IoKind::InvalidInput, message: format!("E_NET_INVALID: port {} is out of range", port) })?;
    let invalid = || HostIoError { kind: IoKind::InvalidInput, message: format!("E_NET_INVALID: `{}` is not an IP literal or `localhost`", host) };
    let ip: std::net::IpAddr = if host.eq_ignore_ascii_case("localhost") {
        std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST)
    } else if let Some(inner) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        std::net::IpAddr::V6(inner.parse::<std::net::Ipv6Addr>().map_err(|_| invalid())?)
    } else {
        host.parse().map_err(|_| invalid())?
    };
    Ok(std::net::SocketAddr::new(ip, port))
}

impl NetTable {
    fn io(e: std::io::Error) -> HostIoError {
        HostIoError { kind: IoKind::Other, message: format!("E_NET_IO: {}", e) }
    }

    /// Allocate a cryptographically random positive 63-bit socket handle.
    fn handle(&mut self) -> i64 {
        use std::io::Read;
        use std::sync::atomic::{AtomicU64, Ordering};
        static FALLBACK_NONCE: AtomicU64 = AtomicU64::new(0);
        let mut urandom = std::fs::File::open("/dev/urandom").ok();
        let mut fallback: Option<SplitMix64> = None;
        loop {
            let raw = match urandom.as_mut() {
                Some(f) => {
                    let mut bytes = [0u8; 8];
                    if f.read_exact(&mut bytes).is_ok() {
                        u64::from_ne_bytes(bytes)
                    } else {
                        urandom = None;
                        continue;
                    }
                }
                None => {
                    let rng = fallback.get_or_insert_with(|| {
                        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
                        let n = FALLBACK_NONCE.fetch_add(1, Ordering::Relaxed);
                        SplitMix64(nanos ^ ((std::process::id() as u64) << 32) ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    });
                    rng.next_u64()
                }
            };
            let h = (raw & 0x7fff_ffff_ffff_ffff) as i64;
            if h > 0 && !self.listeners.contains_key(&h) && !self.conns.contains_key(&h) {
                return h;
            }
        }
    }

    /// Inject an explicit in-process DNS resolver (for tests only; zero env/FS I/O).
    pub fn set_test_resolver<F>(&mut self, f: F)
    where
        F: FnMut(&str, u16) -> Result<Vec<std::net::SocketAddr>, HostIoError> + Send + 'static,
    {
        self.test_resolver = Some(Box::new(f));
    }

    /// Attach an in-process log collecting every hostname that reaches DNS resolution.
    pub fn set_test_resolve_log(&mut self, log: Arc<Mutex<Vec<String>>>) {
        self.test_resolve_log = Some(log);
    }

    /// v1.2 `net_dial(host, port, public_only)` (see [`net_dial_addrs`]):
    /// connects to the approved addresses in order, never resolving again.
    pub fn dial(&mut self, host: &str, port: i64, public_only: bool, ticket: Option<&DialTicket>) -> Result<i64, HostIoError> {
        let log = self.test_resolve_log.clone();
        let resolver = &mut self.test_resolver;
        let addrs = net_dial_addrs_with_resolver(host, port, public_only, ticket, |name, p| {
            if let Some(ref l) = log {
                l.lock().unwrap().push(name.to_string());
            }
            match resolver.as_mut() {
                Some(f) => f(name, p),
                None => resolve_once(name, p),
            }
        })?;
        let mut last = None;
        for a in &addrs {
            match std::net::TcpStream::connect(a) {
                Ok(c) => {
                    let h = self.handle();
                    self.conns.insert(h, c);
                    return Ok(h);
                }
                Err(e) => last = Some(e),
            }
        }
        Err(Self::io(last.unwrap_or_else(|| std::io::Error::other("no address"))))
    }

    /// Perform one `Net` operation (see [`HostEnv::net`]).
    pub fn op(&mut self, op: &str, args: &[crate::json::Json]) -> Result<crate::json::Json, HostIoError> {
        use crate::json::Json;
        use std::io::{Read, Write};
        let s = |i: usize| args.get(i).and_then(Json::as_str).unwrap_or("");
        let n = |i: usize| args.get(i).and_then(Json::as_i64).unwrap_or(-1);
        let closed = || HostIoError { kind: IoKind::NotFound, message: "E_NET_CLOSED: no such open socket".into() };
        match op {
            "net_listen" => {
                let l = std::net::TcpListener::bind(net_addr(s(0), n(1))?).map_err(Self::io)?;
                let h = self.handle();
                self.listeners.insert(h, l);
                Ok(Json::Int(h))
            }
            "net_port" => Ok(Json::Int(self.listeners.get(&n(0)).and_then(|l| l.local_addr().ok()).map(|a| a.port() as i64).unwrap_or(-1))),
            "net_accept" => {
                let l = self.listeners.get(&n(0)).ok_or_else(closed)?;
                let (c, _) = l.accept().map_err(Self::io)?;
                let h = self.handle();
                self.conns.insert(h, c);
                Ok(Json::Int(h))
            }
            "net_connect" => {
                let c = std::net::TcpStream::connect(net_addr(s(0), n(1))?).map_err(Self::io)?;
                let h = self.handle();
                self.conns.insert(h, c);
                Ok(Json::Int(h))
            }
            "net_read" => {
                let c = self.conns.get_mut(&n(0)).ok_or_else(closed)?;
                let mut buf = vec![0u8; n(1).clamp(0, 1 << 20) as usize];
                let got = c.read(&mut buf).map_err(Self::io)?;
                buf.truncate(got);
                String::from_utf8(buf).map(Json::Str).map_err(|_| HostIoError { kind: IoKind::InvalidInput, message: "E_NET_IO: the data read is not UTF-8".into() })
            }
            "net_write" => {
                let c = self.conns.get_mut(&n(0)).ok_or_else(closed)?;
                c.write_all(s(1).as_bytes()).map_err(Self::io)?;
                Ok(Json::Int(s(1).len() as i64))
            }
            "net_dial" => {
                let public_only = !matches!(args.get(2), Some(Json::Bool(false)));
                self.dial(s(0), n(1), public_only, None).map(Json::Int)
            }
            "net_read_bytes" => {
                let c = self.conns.get_mut(&n(0)).ok_or_else(closed)?;
                let mut buf = vec![0u8; n(1).clamp(0, 1 << 20) as usize];
                let got = if buf.is_empty() { 0 } else { c.read(&mut buf).map_err(Self::io)? };
                buf.truncate(got);
                Ok(Json::Str(bytes_hex(&buf)))
            }
            "net_write_bytes" => {
                let data = hex_bytes(s(1)).ok_or_else(|| HostIoError { kind: IoKind::InvalidInput, message: "E_NET_INVALID: malformed byte data".into() })?;
                let c = self.conns.get_mut(&n(0)).ok_or_else(closed)?;
                c.write_all(&data).map_err(Self::io)?;
                Ok(Json::Int(data.len() as i64))
            }
            "net_close" => {
                self.listeners.remove(&n(0));
                self.conns.remove(&n(0));
                Ok(Json::Null)
            }
            _ => Err(HostIoError { kind: IoKind::Other, message: format!("E_NET_INVALID: unknown operation `{}`", op) }),
        }
    }
}

/// Programs refused by `std::process` (and enforced at the host boundary as
/// well so raw `Process.spawn` cannot bypass `std::process::validate`).
const PROCESS_SHELLS: &[&str] = &["sh", "bash", "zsh", "dash", "ksh", "fish", "csh", "tcsh", "cmd", "cmd.exe", "powershell", "pwsh", "env"];

/// Whether `program`'s basename (case-insensitive) names a shell.
pub fn is_forbidden_shell(program: &str) -> bool {
    let base = program.rsplit(['/', '\\']).next().unwrap_or(program).to_ascii_lowercase();
    PROCESS_SHELLS.contains(&base.as_str())
}

#[cfg(unix)]
fn kill_process_group(pid: u32) {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    if let Ok(pgid) = i32::try_from(pid) {
        if pgid > 0 {
            // SAFETY: POSIX `kill(-pgid, SIGKILL)` terminates the child's
            // entire process group (direct child and any grandchildren).
            unsafe {
                let _ = kill(-pgid, 9);
                let _ = kill(pgid, 9);
            }
        }
    }
}

/// Run a `std::process` spec on the real host (argv only: no shell).
pub fn run_process(req: &crate::json::Json) -> Result<crate::json::Json, HostIoError> {
    run_process_scoped(req, None)
}

/// [`run_process`] for a restricted dependency (v1.2): unless the spec
/// clears the environment anyway, the child inherits only the variables in
/// `inherit` (`Some(&[])`: none), then gets the spec's explicit `env`.
pub fn run_process_scoped(req: &crate::json::Json, inherit: Option<&[String]>) -> Result<crate::json::Json, HostIoError> {
    use crate::json::Json;
    use std::io::Write;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    let fail = |code: &str, m: String| HostIoError { kind: IoKind::Other, message: format!("{}: {}", code, m) };
    if !crate::native::exec_allowed() {
        return Err(fail("E_LSP_NO_EXEC", "the language server never starts processes".into()));
    }
    let program = req.get("program").and_then(Json::as_str).unwrap_or("");
    if program.is_empty() {
        return Err(fail("E_PROCESS_SPEC", "empty program".into()));
    }
    if is_forbidden_shell(program) {
        return Err(fail("E_PROCESS_SHELL", format!("`{}` interprets its arguments as code; run the program directly with an argv", program)));
    }
    for kv in req.get("env").and_then(Json::as_array).unwrap_or(&[]) {
        if let Some([k, _]) = kv.as_array() {
            let ks = k.as_str().unwrap_or("");
            if ks.is_empty() || ks.contains('=') {
                return Err(fail("E_PROCESS_SPEC", "an environment variable name is empty or contains `=`".into()));
            }
        }
    }

    let mut cmd = std::process::Command::new(program);
    for a in req.get("args").and_then(Json::as_array).unwrap_or(&[]) {
        cmd.arg(a.as_str().unwrap_or(""));
    }
    if req.get("clear_env").and_then(Json::as_bool).unwrap_or(false) {
        cmd.env_clear();
    } else if let Some(names) = inherit {
        cmd.env_clear();
        for n in names {
            if let Some(v) = std::env::var_os(n) {
                cmd.env(n, v);
            }
        }
    }
    for kv in req.get("env").and_then(Json::as_array).unwrap_or(&[]) {
        if let Some([k, v]) = kv.as_array() {
            cmd.env(k.as_str().unwrap_or(""), v.as_str().unwrap_or(""));
        }
    }
    if let Some(d) = req.get("cwd").and_then(Json::as_str) {
        cmd.current_dir(d);
    }
    cmd.stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        extern "C" {
            fn setpgid(pid: i32, pgid: i32) -> i32;
        }
        // SAFETY: `setpgid` is async-signal-safe (POSIX.1-2008). Putting the
        // child in its own process group guarantees that a timeout kills
        // grandchildren holding stdout/stderr open too.
        unsafe {
            cmd.pre_exec(|| {
                if setpgid(0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    let mut child = cmd.spawn().map_err(|e| fail("E_PROCESS_SPAWN", format!("cannot start `{}`: {}", program, e)))?;
    let pid = child.id();

    enum IoDone {
        Stdin,
        Out(Vec<u8>),
        Err(Vec<u8>),
    }
    let (tx, rx) = mpsc::channel::<IoDone>();

    // Feed stdin and drain stdout/stderr concurrently while enforcing the
    // deadline over both child exit and pipe EOF (so a grandchild that keeps
    // stdout/stderr open after the direct child exits still hits timeout).
    let input = req.get("stdin").and_then(Json::as_str).unwrap_or("").as_bytes().to_vec();
    let stdin = child.stdin.take();
    let mut stdin_done = if input.is_empty() {
        drop(stdin);
        true
    } else {
        let tx_in = tx.clone();
        std::thread::spawn(move || {
            if let Some(mut si) = stdin {
                let _ = si.write_all(&input);
            }
            let _ = tx_in.send(IoDone::Stdin);
        });
        false
    };

    fn drain<R: std::io::Read + Send + 'static>(r: Option<R>, is_out: bool, tx: mpsc::Sender<IoDone>) {
        std::thread::spawn(move || {
            let mut b = Vec::new();
            if let Some(mut r) = r {
                let _ = r.read_to_end(&mut b);
            }
            let _ = tx.send(if is_out { IoDone::Out(b) } else { IoDone::Err(b) });
        });
    }
    drain(child.stdout.take(), true, tx.clone());
    drain(child.stderr.take(), false, tx);

    let mut stdout: Option<Vec<u8>> = None;
    let mut stderr: Option<Vec<u8>> = None;
    fn absorb(msg: IoDone, stdin_done: &mut bool, stdout: &mut Option<Vec<u8>>, stderr: &mut Option<Vec<u8>>) {
        match msg {
            IoDone::Stdin => *stdin_done = true,
            IoDone::Out(b) => *stdout = Some(b),
            IoDone::Err(b) => *stderr = Some(b),
        }
    }

    let timeout = req.get("timeout_ms").and_then(Json::as_i64).unwrap_or(0);
    let status = if timeout > 0 {
        let deadline = Instant::now() + Duration::from_millis(timeout as u64);
        let mut status: Option<std::process::ExitStatus> = None;
        loop {
            if status.is_none() {
                match child.try_wait() {
                    Ok(Some(st)) => status = Some(st),
                    Ok(None) => {}
                    Err(e) => return Err(fail("E_PROCESS_SPAWN", e.to_string())),
                }
            }
            while let Ok(msg) = rx.try_recv() {
                absorb(msg, &mut stdin_done, &mut stdout, &mut stderr);
            }
            if let Some(st) = status {
                if stdout.is_some() && stderr.is_some() && stdin_done {
                    break st;
                }
            }
            let now = Instant::now();
            if now >= deadline {
                #[cfg(unix)]
                kill_process_group(pid);
                #[cfg(not(unix))]
                {
                    let _ = pid;
                    let _ = child.kill();
                }
                if status.is_none() {
                    let _ = child.wait();
                }
                return Err(fail("E_PROCESS_TIMEOUT", format!("`{}` ran longer than {} ms", program, timeout)));
            }
            let step = if status.is_some() { Duration::from_millis(10) } else { Duration::from_millis(2) };
            let wait = deadline.saturating_duration_since(now).min(step);
            if let Ok(msg) = rx.recv_timeout(wait) {
                absorb(msg, &mut stdin_done, &mut stdout, &mut stderr);
            }
        }
    } else {
        let st = child.wait().map_err(|e| fail("E_PROCESS_SPAWN", e.to_string()))?;
        while stdout.is_none() || stderr.is_none() || !stdin_done {
            match rx.recv() {
                Ok(msg) => absorb(msg, &mut stdin_done, &mut stdout, &mut stderr),
                Err(_) => break,
            }
        }
        st
    };

    let stdout = stdout.unwrap_or_default();
    let stderr = stderr.unwrap_or_default();
    Ok(Json::obj()
        .with("status", Json::Int(status.code().map(i64::from).unwrap_or(-1)))
        .with("stdout", Json::Str(String::from_utf8_lossy(&stdout).into_owned()))
        .with("stderr", Json::Str(String::from_utf8_lossy(&stderr).into_owned())))
}

/// SplitMix64: the generator behind host randomness and property tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform in `[0, n)` (`0` when `n == 0`).
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            self.next_u64() % n
        }
    }

    /// Uniform in `[lo, hi]`.
    pub fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        if lo >= hi {
            return lo;
        }
        let span = (hi as i128 - lo as i128 + 1) as u128;
        if span > u64::MAX as u128 {
            return self.next_u64() as i64;
        }
        (lo as i128 + (self.next_u64() as u128 % span) as i128) as i64
    }
}

/// The real process: stdout, stdin, the file system, the wall clock and a
/// time-seeded generator. Stats lines go to stderr.
pub struct StdHost {
    rng: SplitMix64,
    stdout_to_stderr: bool,
    net: NetTable,
    dirs: DirTable,
    /// v1.2 `Args`: the program's arguments.
    args: Vec<String>,
    /// v1.2: the scope check guarding the next `net_dial`.
    dial_ticket: Option<DialTicket>,
    /// v1.2: the variables the next `Process.spawn` may inherit.
    spawn_inherit: Option<Vec<String>>,
}

impl StdHost {
    pub fn new() -> StdHost {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
        StdHost {
            rng: SplitMix64(nanos ^ ((std::process::id() as u64) << 32)),
            stdout_to_stderr: false,
            net: NetTable::default(),
            dirs: DirTable::default(),
            args: Vec::new(),
            dial_ticket: None,
            spawn_inherit: None,
        }
    }

    /// The real host with the program's command-line arguments (`Args`).
    pub fn with_args(args: Vec<String>) -> StdHost {
        StdHost { args, ..StdHost::new() }
    }

    /// The real host with the program's stdout sent to stderr: `itest`s run
    /// live, but the test runner owns stdout (its report, or the `--json`
    /// document).
    pub fn for_tests() -> StdHost {
        StdHost { stdout_to_stderr: true, ..StdHost::new() }
    }

    /// Inject an explicit in-process DNS resolver for testing (never reads env).
    pub fn with_test_resolver<F>(mut self, f: F) -> StdHost
    where
        F: FnMut(&str, u16) -> Result<Vec<std::net::SocketAddr>, HostIoError> + Send + 'static,
    {
        self.net.set_test_resolver(f);
        self
    }

    /// Record every hostname that reaches DNS resolution in an in-process log.
    pub fn with_test_resolve_log(mut self, log: Arc<Mutex<Vec<String>>>) -> StdHost {
        self.net.set_test_resolve_log(log);
        self
    }
}

impl Default for StdHost {
    fn default() -> Self {
        StdHost::new()
    }
}

impl HostEnv for StdHost {
    fn println(&mut self, s: &str) {
        use std::io::Write;
        if self.stdout_to_stderr {
            let err = std::io::stderr();
            let mut l = err.lock();
            let _ = writeln!(l, "{}", s);
            let _ = l.flush();
            return;
        }
        let out = std::io::stdout();
        let mut l = out.lock();
        let _ = writeln!(l, "{}", s);
        let _ = l.flush();
    }

    fn print(&mut self, s: &str) {
        use std::io::Write;
        if self.stdout_to_stderr {
            let err = std::io::stderr();
            let mut l = err.lock();
            let _ = write!(l, "{}", s);
            let _ = l.flush();
            return;
        }
        let out = std::io::stdout();
        let mut l = out.lock();
        let _ = write!(l, "{}", s);
        let _ = l.flush();
    }

    fn read_line(&mut self) -> Result<String, String> {
        use std::io::{BufRead, Write};
        let _ = std::io::stdout().flush();
        // Review F10: raw bytes up to `\n`, validated as UTF-8 (never lossily
        // dropped), with the same terminator rule as the native runtime.
        let mut buf = Vec::new();
        std::io::stdin().lock().read_until(b'\n', &mut buf).map_err(|e| format!("read_line: {}", e))?;
        line_from_bytes(buf)
    }

    fn bench_report_stats(&mut self, label: &str, stats: &EvalStats) {
        eprintln!("{}", stats.report_line(label));
    }

    fn read_file(&mut self, path: &str) -> Result<String, HostIoError> {
        if let Some(p) = caps_probe(path) {
            return Ok(p);
        }
        if let Some(e) = caps_denied(path) {
            return Err(e);
        }
        std::fs::read_to_string(path).map_err(|e| HostIoError::from_io(&e, format!("cannot read: {}", e)))
    }

    fn write_file(&mut self, path: &str, content: &str) -> Result<(), HostIoError> {
        if let Some(e) = caps_denied(path) {
            return Err(e);
        }
        std::fs::write(path, content).map_err(|e| HostIoError::from_io(&e, format!("cannot write: {}", e)))
    }

    fn open_read_dir(&mut self, path: &str) -> Result<u64, HostIoError> {
        self.dirs.open_read_dir(path)
    }

    fn open_write_dir(&mut self, path: &str) -> Result<u64, HostIoError> {
        self.dirs.open_write_dir(path)
    }

    fn dir_read_text(&mut self, handle: u64, path: &str) -> Result<String, HostIoError> {
        self.dirs.dir_read_text(handle, path)
    }

    fn dir_read_bytes(&mut self, handle: u64, path: &str) -> Result<Vec<u8>, HostIoError> {
        self.dirs.dir_read_bytes(handle, path)
    }

    fn dir_read_range(&mut self, handle: u64, path: &str, offset: i64, len: i64) -> Result<Vec<u8>, HostIoError> {
        self.dirs.dir_read_range(handle, path, offset, len)
    }

    fn dir_list_dir(&mut self, handle: u64, path: &str) -> Result<Vec<String>, HostIoError> {
        self.dirs.dir_list_dir(handle, path)
    }

    fn dir_write_text(&mut self, handle: u64, path: &str, content: &str) -> Result<(), HostIoError> {
        self.dirs.dir_write_text(handle, path, content)
    }

    fn dir_close(&mut self, handle: u64) {
        self.dirs.dir_close(handle);
    }

    fn now_ms(&mut self) -> i64 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0)
    }

    fn uniform(&mut self) -> f64 {
        self.rng.next_f64()
    }

    fn rand_int(&mut self, lo: i64, hi: i64) -> i64 {
        self.rng.range_i64(lo, hi)
    }

    fn net(&mut self, op: &str, args: &[crate::json::Json]) -> Result<crate::json::Json, HostIoError> {
        if op == "net_dial" {
            use crate::json::Json;
            let host = args.first().and_then(Json::as_str).unwrap_or("");
            let ticket = self.dial_ticket.take().filter(|t| t.host == host);
            let port = args.get(1).and_then(Json::as_i64).unwrap_or(-1);
            let public_only = !matches!(args.get(2), Some(Json::Bool(false)));
            return self.net.dial(host, port, public_only, ticket.as_ref()).map(Json::Int);
        }
        self.net.op(op, args)
    }

    fn process(&mut self, req: &crate::json::Json) -> Result<crate::json::Json, HostIoError> {
        let inherit = self.spawn_inherit.take();
        run_process_scoped(req, inherit.as_deref())
    }

    fn args(&mut self) -> Vec<String> {
        self.args.clone()
    }

    fn env_var(&mut self, name: &str) -> Result<Option<String>, HostIoError> {
        env_lookup(name)
    }

    fn check_dial_scope(&mut self, spec: &str, host: &str) -> String {
        let (h, ticket) = caps_scope_dial(spec, host);
        self.dial_ticket = ticket;
        h
    }

    fn check_spawn_scope(&mut self, spec: &str) {
        if caps_scope_chain(spec).is_empty() {
            self.spawn_inherit = None;
        } else {
            self.spawn_inherit = Some(caps_scope_spawn(spec));
        }
    }
}

/// A line read by `read_line`: drop the `\n` terminator and at most one
/// `\r` before it (or before end of input), then require UTF-8. Shared by
/// every host so the evaluator matches the native runtime byte for byte.
pub fn line_from_bytes(mut buf: Vec<u8>) -> Result<String, String> {
    if buf.last() == Some(&b'\n') {
        buf.pop();
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    String::from_utf8(buf).map_err(|_| "read_line: the input is not valid UTF-8".to_string())
}

/// An in-memory host: captured stdout, scripted stdin, a virtual file
/// system, a deterministic clock (advancing 1 ms per read) and a seeded
/// generator.
#[derive(Clone, Debug)]
pub struct CaptureHost {
    pub stdout: String,
    /// Text written through `Stderr`.
    pub stderr: String,
    /// Lines written by `bench_report_stats`.
    pub stats_log: Vec<String>,
    pub stdin: VecDeque<String>,
    pub files: BTreeMap<String, String>,
    pub clock_ms: i64,
    pub rng: SplitMix64,
    /// v1.2 `Args`.
    pub args: Vec<String>,
    /// v1.2 `Env`: the hermetic environment.
    pub env: BTreeMap<String, String>,
    dirs: Arc<Mutex<DirTable>>,
}

impl CaptureHost {
    pub fn new() -> CaptureHost {
        CaptureHost {
            stdout: String::new(),
            stderr: String::new(),
            stats_log: Vec::new(),
            stdin: VecDeque::new(),
            files: BTreeMap::new(),
            clock_ms: 0,
            rng: SplitMix64(DEFAULT_SEED),
            args: Vec::new(),
            env: BTreeMap::new(),
            dirs: Arc::new(Mutex::new(DirTable::default())),
        }
    }

    pub fn with_stdin(lines: &[&str]) -> CaptureHost {
        let mut h = CaptureHost::new();
        h.stdin = lines.iter().map(|s| s.to_string()).collect();
        h
    }
}

impl Default for CaptureHost {
    fn default() -> Self {
        CaptureHost::new()
    }
}

impl HostEnv for CaptureHost {
    fn println(&mut self, s: &str) {
        self.stdout.push_str(s);
        self.stdout.push('\n');
    }

    fn print(&mut self, s: &str) {
        self.stdout.push_str(s);
    }

    fn eprint(&mut self, s: &str) {
        self.stderr.push_str(s);
    }

    fn read_line(&mut self) -> Result<String, String> {
        line_from_bytes(self.stdin.pop_front().unwrap_or_default().into_bytes())
    }

    fn bench_report_stats(&mut self, label: &str, stats: &EvalStats) {
        self.stats_log.push(stats.report_line(label));
    }

    fn read_file(&mut self, path: &str) -> Result<String, HostIoError> {
        // Hermetic: a scope probe passes (there is no real file system to
        // protect).
        if let Some(rest) = path.strip_prefix(CAPS_PROBE_MAGIC) {
            return Ok(rest.splitn(4, '\u{1}').nth(3).unwrap_or("").to_string());
        }
        self.files.get(path).cloned().ok_or_else(|| HostIoError { kind: IoKind::NotFound, message: "no such file".into() })
    }

    fn write_file(&mut self, path: &str, content: &str) -> Result<(), HostIoError> {
        self.files.insert(path.to_string(), content.to_string());
        Ok(())
    }

    fn open_read_dir(&mut self, path: &str) -> Result<u64, HostIoError> {
        self.dirs.lock().unwrap().open_read_dir(path)
    }

    fn open_write_dir(&mut self, path: &str) -> Result<u64, HostIoError> {
        self.dirs.lock().unwrap().open_write_dir(path)
    }

    fn dir_read_text(&mut self, handle: u64, path: &str) -> Result<String, HostIoError> {
        self.dirs.lock().unwrap().dir_read_text(handle, path)
    }

    fn dir_read_bytes(&mut self, handle: u64, path: &str) -> Result<Vec<u8>, HostIoError> {
        self.dirs.lock().unwrap().dir_read_bytes(handle, path)
    }

    fn dir_read_range(&mut self, handle: u64, path: &str, offset: i64, len: i64) -> Result<Vec<u8>, HostIoError> {
        self.dirs.lock().unwrap().dir_read_range(handle, path, offset, len)
    }

    fn dir_list_dir(&mut self, handle: u64, path: &str) -> Result<Vec<String>, HostIoError> {
        self.dirs.lock().unwrap().dir_list_dir(handle, path)
    }

    fn dir_write_text(&mut self, handle: u64, path: &str, content: &str) -> Result<(), HostIoError> {
        self.dirs.lock().unwrap().dir_write_text(handle, path, content)
    }

    fn dir_close(&mut self, handle: u64) {
        self.dirs.lock().unwrap().dir_close(handle);
    }

    fn now_ms(&mut self) -> i64 {
        let t = self.clock_ms;
        self.clock_ms += 1;
        t
    }

    fn uniform(&mut self) -> f64 {
        self.rng.next_f64()
    }

    fn rand_int(&mut self, lo: i64, hi: i64) -> i64 {
        self.rng.range_i64(lo, hi)
    }

    fn args(&mut self) -> Vec<String> {
        self.args.clone()
    }

    fn env_var(&mut self, name: &str) -> Result<Option<String>, HostIoError> {
        env_precheck(name)?;
        Ok(self.env.get(name).cloned())
    }
}
