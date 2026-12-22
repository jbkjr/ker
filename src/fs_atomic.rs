//! `dirfd`-anchored atomic output publication (Daybreak Blue T4 hardening).
//!
//! Every build, binding, StableHLO, and documentation output pins its verified
//! parent directory as an owned file descriptor (`OwnedFd`) *before*
//! compilation or generation starts. Directory components are walked one by one
//! with `openat(..., O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` so no
//! symlinked ancestor is ever followed (while normalizing trusted OS root links
//! `/tmp`, `/var`, `/etc` -> `/private/...` on macOS and ambient
//! `std::env::temp_dir()`).
//!
//! All subsequent leaf checks, sibling temp-file creation (`O_CREAT | O_EXCL |
//! O_NOFOLLOW`), `fsync`, `renameat`, cleanup `unlinkat`, and directory `fsync`
//! operate strictly through the pinned `dirfd`, so a concurrent parent-swap
//! (`mv parent parent_parked && ln -s outside parent`) cannot redirect any
//! write into `outside`.

use std::ffi::{c_char, c_int, c_void, CStr, CString, OsStr, OsString};
use std::fmt;
use std::fs::{File, Permissions};
use std::io::{self, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Error from pinning or atomically publishing a `dirfd`-anchored output.
#[derive(Debug)]
pub enum FsAtomicError {
    /// A symbolic link was encountered along the parent path or at the leaf.
    Symlink { path: PathBuf, reason: String },
    /// Any other filesystem or invalid-path error.
    Io { path: PathBuf, source: io::Error },
}

impl FsAtomicError {
    pub fn io(path: impl Into<PathBuf>, source: io::Error) -> Self {
        FsAtomicError::Io {
            path: path.into(),
            source,
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            FsAtomicError::Symlink { .. } => "E_TREE_SYMLINK",
            FsAtomicError::Io { .. } => "E_IO",
        }
    }

    pub fn is_symlink(&self) -> bool {
        matches!(self, FsAtomicError::Symlink { .. })
    }

    pub fn is_not_found(&self) -> bool {
        matches!(self, FsAtomicError::Io { source, .. } if source.kind() == io::ErrorKind::NotFound)
    }

    pub fn message(&self) -> String {
        match self {
            FsAtomicError::Symlink { path, reason } => {
                format!("{} is a symbolic link; {}", path.display(), reason)
            }
            FsAtomicError::Io { path, source } => format!("{}: {}", path.display(), source),
        }
    }

    pub fn into_native_error(self) -> crate::native::NativeError {
        let code = self.code();
        let msg = self.message();
        crate::native::NativeError::new(code, msg)
    }

    pub fn into_pkg_error(self) -> crate::pkg::PkgError {
        let code = self.code();
        let msg = self.message();
        crate::pkg::PkgError::new(code, msg)
    }
}

impl fmt::Display for FsAtomicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FsAtomicError::Symlink { .. } => write!(f, "E_TREE_SYMLINK: {}", self.message()),
            FsAtomicError::Io { .. } => write!(f, "{}", self.message()),
        }
    }
}

impl std::error::Error for FsAtomicError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryKind {
    Missing,
    Regular,
    Directory,
    Symlink,
    Other,
}

#[cfg(target_os = "macos")]
mod platform {
    use super::*;

    pub const AT_FDCWD: c_int = -2;
    pub const O_RDONLY: c_int = 0x0;
    pub const O_WRONLY: c_int = 0x1;
    pub const O_CREAT: c_int = 0x200;
    pub const O_EXCL: c_int = 0x800;
    pub const O_NOFOLLOW: c_int = 0x100;
    pub const O_DIRECTORY: c_int = 0x100000;
    pub const O_CLOEXEC: c_int = 0x1000000;
    const AT_SYMLINK_NOFOLLOW: c_int = 0x20;
    pub const AT_REMOVEDIR: c_int = 0x80;
    pub const ELOOP: i32 = 62;
    pub const ENOTDIR: i32 = 20;
    pub const ENOENT: i32 = 2;
    pub const EEXIST: i32 = 17;
    pub const EINVAL: i32 = 22;
    pub const EBADF: i32 = 9;
    pub const EROFS: i32 = 30;
    pub const ENOTSUP: i32 = 45;
    pub const NAME_OFFSET: usize = 21;
    pub type Mode = u16;

    // Darwin 64-bit inode stat ABI (sys/stat.h), matching `crate::os_fs`.
    #[repr(C)]
    struct Stat {
        dev: i32,
        mode: u16,
        nlink: u16,
        ino: u64,
        uid: u32,
        gid: u32,
        rdev: i32,
        times: [[i64; 2]; 4],
        size: i64,
        blocks: i64,
        blksize: i32,
        flags: u32,
        gen: u32,
        lspare: i32,
        qspare: [i64; 2],
    }

    extern "C" {
        #[cfg_attr(target_arch = "x86_64", link_name = "fstatat$INODE64")]
        fn fstatat(dirfd: c_int, path: *const c_char, stat: *mut Stat, flags: c_int) -> c_int;
        fn __error() -> *mut c_int;
    }

    pub fn errno() -> *mut c_int {
        unsafe { __error() }
    }

    pub fn entry_kind(dirfd: RawFd, name: &CStr) -> io::Result<EntryKind> {
        let mut st = std::mem::MaybeUninit::<Stat>::uninit();
        let rc = unsafe { fstatat(dirfd, name.as_ptr(), st.as_mut_ptr(), AT_SYMLINK_NOFOLLOW) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(ENOENT) {
                return Ok(EntryKind::Missing);
            }
            return Err(err);
        }
        let st = unsafe { st.assume_init() };
        Ok(match u32::from(st.mode) & 0o170000 {
            0o120000 => EntryKind::Symlink,
            0o040000 => EntryKind::Directory,
            0o100000 => EntryKind::Regular,
            _ => EntryKind::Other,
        })
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use super::*;

    pub const AT_FDCWD: c_int = -100;
    pub const O_RDONLY: c_int = 0x0;
    pub const O_WRONLY: c_int = 0x1;
    pub const O_CREAT: c_int = 0x40;
    pub const O_EXCL: c_int = 0x80;
    // arm64/arm have arch-specific values in <asm/fcntl.h>; x86_64 uses asm-generic.
    pub const O_DIRECTORY: c_int = if cfg!(any(target_arch = "aarch64", target_arch = "arm")) {
        0x4000
    } else {
        0x10000
    };
    pub const O_NOFOLLOW: c_int = if cfg!(any(target_arch = "aarch64", target_arch = "arm")) {
        0x8000
    } else {
        0x20000
    };
    pub const O_CLOEXEC: c_int = 0x80000;
    const O_PATH: c_int = 0x200000;
    pub const AT_REMOVEDIR: c_int = 0x200;
    pub const ELOOP: i32 = 40;
    pub const ENOTDIR: i32 = 20;
    pub const ENOENT: i32 = 2;
    pub const EEXIST: i32 = 17;
    pub const EINVAL: i32 = 22;
    pub const EBADF: i32 = 9;
    pub const EROFS: i32 = 30;
    pub const ENOTSUP: i32 = 95;
    pub const NAME_OFFSET: usize = 19;
    pub type Mode = u32;

    extern "C" {
        fn __errno_location() -> *mut c_int;
    }

    pub fn errno() -> *mut c_int {
        unsafe { __errno_location() }
    }

    /// Inspect `name` under `dirfd` without following symlinks and without
    /// hardcoding arch/libc-specific `struct stat` layouts: `O_PATH |
    /// O_NOFOLLOW` opens even a dangling symlink itself, and std's
    /// `File::metadata()` invokes `fstat` with the exact target ABI.
    pub fn entry_kind(dirfd: RawFd, name: &CStr) -> io::Result<EntryKind> {
        let raw = super::openat_retry(dirfd, name, O_PATH | O_NOFOLLOW | O_CLOEXEC, 0);
        if raw < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(ENOENT) {
                return Ok(EntryKind::Missing);
            }
            return Err(err);
        }
        let file = unsafe { File::from_raw_fd(raw) };
        let meta = file.metadata()?;
        let ft = meta.file_type();
        if ft.is_symlink() {
            Ok(EntryKind::Symlink)
        } else if ft.is_dir() {
            Ok(EntryKind::Directory)
        } else if ft.is_file() {
            Ok(EntryKind::Regular)
        } else {
            Ok(EntryKind::Other)
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
compile_error!("dirfd-anchored atomic outputs require Linux or macOS");

use platform::*;

extern "C" {
    fn openat(dirfd: c_int, path: *const c_char, flags: c_int, ...) -> c_int;
    fn mkdirat(dirfd: c_int, path: *const c_char, mode: Mode) -> c_int;
    fn renameat(
        olddirfd: c_int,
        oldpath: *const c_char,
        newdirfd: c_int,
        newpath: *const c_char,
    ) -> c_int;
    fn unlinkat(dirfd: c_int, path: *const c_char, flags: c_int) -> c_int;
    fn fsync(fd: c_int) -> c_int;
    fn fdopendir(fd: c_int) -> *mut c_void;
    fn closedir(dir: *mut c_void) -> c_int;
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86_64"),
        link_name = "readdir$INODE64"
    )]
    fn readdir(dir: *mut c_void) -> *const c_void;
    fn close(fd: c_int) -> c_int;
}

fn openat_retry(dirfd: RawFd, name: &CStr, flags: c_int, mode: u16) -> c_int {
    loop {
        let rc = unsafe { openat(dirfd, name.as_ptr(), flags, c_int::from(mode)) };
        if rc < 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return rc;
    }
}

fn fsync_fd(fd: RawFd) -> io::Result<()> {
    loop {
        let rc = unsafe { fsync(fd) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

fn fsync_dir_fd(fd: RawFd) -> io::Result<()> {
    match fsync_fd(fd) {
        Ok(()) => Ok(()),
        Err(e) if matches!(e.raw_os_error(), Some(EINVAL | EBADF | EROFS | ENOTSUP)) => Ok(()),
        Err(e) => Err(e),
    }
}

fn os_to_cstring(s: &OsStr, display: &Path) -> Result<CString, FsAtomicError> {
    CString::new(s.as_bytes()).map_err(|_| {
        FsAtomicError::io(
            display,
            io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL byte"),
        )
    })
}

fn validate_leaf(leaf: &OsStr, display: &Path) -> Result<CString, FsAtomicError> {
    let bytes = leaf.as_bytes();
    if bytes.is_empty() || bytes == b"." || bytes == b".." || bytes.contains(&b'/') {
        return Err(FsAtomicError::io(
            display,
            io::Error::new(io::ErrorKind::InvalidInput, "invalid output file name"),
        ));
    }
    os_to_cstring(leaf, display)
}

fn open_dir_nofollow(
    parent_fd: RawFd,
    name: &CStr,
    display_path: &Path,
    reason: &str,
) -> Result<OwnedFd, FsAtomicError> {
    let raw = openat_retry(
        parent_fd,
        name,
        O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
        0,
    );
    if raw >= 0 {
        return Ok(unsafe { OwnedFd::from_raw_fd(raw) });
    }
    let err = io::Error::last_os_error();
    match err.raw_os_error() {
        Some(ELOOP) => Err(FsAtomicError::Symlink {
            path: display_path.to_path_buf(),
            reason: reason.to_string(),
        }),
        Some(ENOTDIR) => {
            // Linux returns ENOTDIR (not ELOOP) for O_DIRECTORY | O_NOFOLLOW on
            // a symlink; inspect the entry directly to report E_TREE_SYMLINK.
            if matches!(entry_kind(parent_fd, name), Ok(EntryKind::Symlink)) {
                Err(FsAtomicError::Symlink {
                    path: display_path.to_path_buf(),
                    reason: reason.to_string(),
                })
            } else {
                Err(FsAtomicError::io(display_path, err))
            }
        }
        _ => Err(FsAtomicError::io(display_path, err)),
    }
}

/// Normalize trusted OS system-symlink prefixes on absolute paths so walking
/// every component with `O_NOFOLLOW` accepts macOS `/tmp/...` (`/private/tmp`),
/// `/var/...` (`/private/var`), `/etc/...` (`/private/etc`), and ambient
/// `std::env::temp_dir()`, while still rejecting every user/attacker symlink
/// beneath those prefixes.
pub(crate) fn normalize_trusted_prefix(dir: &Path) -> PathBuf {
    if !dir.is_absolute() {
        return dir.to_path_buf();
    }
    #[cfg(target_os = "macos")]
    {
        for (link, target) in [
            ("/tmp", "/private/tmp"),
            ("/var", "/private/var"),
            ("/etc", "/private/etc"),
        ] {
            let link_p = Path::new(link);
            if let Ok(rest) = dir.strip_prefix(link_p) {
                if std::fs::symlink_metadata(link_p).is_ok_and(|m| m.file_type().is_symlink()) {
                    let base = Path::new(target);
                    return if rest.as_os_str().is_empty() {
                        base.to_path_buf()
                    } else {
                        base.join(rest)
                    };
                }
            }
        }
    }
    let tmp_raw = std::env::temp_dir();
    if tmp_raw.is_absolute() {
        if let Ok(rest) = dir.strip_prefix(&tmp_raw) {
            if let Ok(tmp_canon) = tmp_raw.canonicalize() {
                if tmp_canon != tmp_raw {
                    return if rest.as_os_str().is_empty() {
                        tmp_canon
                    } else {
                        tmp_canon.join(rest)
                    };
                }
            }
        }
    }
    dir.to_path_buf()
}

fn next_nonce() -> String {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{}-{}-{}", std::process::id(), n, nanos)
}

fn open_readonly_nofollow(path: &Path) -> io::Result<File> {
    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL byte"))?;
    let raw = openat_retry(AT_FDCWD, &c_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC, 0);
    if raw < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(unsafe { File::from_raw_fd(raw) })
    }
}

struct TempFileGuard<'a> {
    dirfd: RawFd,
    name: &'a CStr,
    active: bool,
}

impl Drop for TempFileGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            unsafe {
                let _ = unlinkat(self.dirfd, self.name.as_ptr(), 0);
            }
        }
    }
}

const MAX_DIR_DEPTH: usize = 64;

fn remove_dir_all_at(parent_fd: RawFd, name: &CStr, depth: usize) -> io::Result<()> {
    if depth > MAX_DIR_DEPTH {
        return Err(io::Error::new(
            io::ErrorKind::Other,
            "directory nesting too deep during cleanup",
        ));
    }
    let child_raw = openat_retry(
        parent_fd,
        name,
        O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
        0,
    );
    if child_raw < 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(ENOENT) {
            return Ok(());
        }
        return Err(err);
    }
    let raw_dir = unsafe { fdopendir(child_raw) };
    if raw_dir.is_null() {
        let err = io::Error::last_os_error();
        unsafe {
            close(child_raw);
        }
        return Err(err);
    }
    struct DirGuard(*mut c_void);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            unsafe {
                closedir(self.0);
            }
        }
    }
    let _guard = DirGuard(raw_dir);
    let mut entries = Vec::new();
    loop {
        unsafe {
            *errno() = 0;
        }
        let ent = unsafe { readdir(raw_dir) };
        if ent.is_null() {
            if unsafe { *errno() } != 0 {
                return Err(io::Error::last_os_error());
            }
            break;
        }
        let ename = unsafe { CStr::from_ptr(ent.cast::<c_char>().add(NAME_OFFSET)) };
        if ename != c"." && ename != c".." {
            entries.push(ename.to_owned());
        }
    }
    for ename in &entries {
        match entry_kind(child_raw, ename)? {
            EntryKind::Directory => remove_dir_all_at(child_raw, ename, depth + 1)?,
            EntryKind::Missing => {}
            _ => {
                if unsafe { unlinkat(child_raw, ename.as_ptr(), 0) } < 0 {
                    let err = io::Error::last_os_error();
                    if err.raw_os_error() != Some(ENOENT) {
                        return Err(err);
                    }
                }
            }
        }
    }
    drop(_guard);
    if unsafe { unlinkat(parent_fd, name.as_ptr(), AT_REMOVEDIR) } < 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(ENOENT) {
            return Err(err);
        }
    }
    Ok(())
}

fn copy_dir_into_at(src_dir: &Path, dst_dirfd: RawFd, depth: usize) -> io::Result<()> {
    if depth > MAX_DIR_DEPTH {
        return Err(io::Error::new(
            io::ErrorKind::Other,
            "directory nesting too deep during dSYM copy",
        ));
    }
    for ent in std::fs::read_dir(src_dir)? {
        let ent = ent?;
        let src_path = ent.path();
        let meta = std::fs::symlink_metadata(&src_path)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        let name = CString::new(ent.file_name().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in entry name"))?;
        if meta.is_dir() {
            let mode = ((meta.mode() & 0o777) as Mode) | 0o700;
            if unsafe { mkdirat(dst_dirfd, name.as_ptr(), mode) } < 0 {
                return Err(io::Error::last_os_error());
            }
            let raw = openat_retry(
                dst_dirfd,
                &name,
                O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
                0,
            );
            if raw < 0 {
                return Err(io::Error::last_os_error());
            }
            let child_fd = unsafe { OwnedFd::from_raw_fd(raw) };
            copy_dir_into_at(&src_path, child_fd.as_raw_fd(), depth + 1)?;
        } else if meta.is_file() {
            let mut src_file = open_readonly_nofollow(&src_path)?;
            let mode = (meta.mode() & 0o777) as u16;
            let create_mode = if mode == 0 { 0o644 } else { mode };
            let raw = openat_retry(
                dst_dirfd,
                &name,
                O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                create_mode,
            );
            if raw < 0 {
                return Err(io::Error::last_os_error());
            }
            let mut dst_file = unsafe { File::from_raw_fd(raw) };
            io::copy(&mut src_file, &mut dst_file)?;
            let _ = dst_file.set_permissions(Permissions::from_mode(u32::from(create_mode)));
            fsync_fd(dst_file.as_raw_fd())?;
        }
    }
    fsync_dir_fd(dst_dirfd)?;
    Ok(())
}

/// An owned, symlink-verified directory file descriptor used to publish one or
/// more output files atomically without ever re-resolving parent pathnames.
#[derive(Debug)]
pub struct PinnedOutputDir {
    fd: OwnedFd,
    display: PathBuf,
}

impl PinnedOutputDir {
    /// Walk `dir` component by component with `O_NOFOLLOW` without creating
    /// missing directories. Rejects any symlink component with
    /// `FsAtomicError::Symlink` (`E_TREE_SYMLINK`), including symlinks reached
    /// after a missing `..`-cancelled prefix such as `nope/../lnk/api`.
    pub fn open_existing(dir: &Path, reason: &str) -> Result<Self, FsAtomicError> {
        Self::open_internal(dir, false, reason)
    }

    /// Walk `dir` component by component with `O_NOFOLLOW`, rejecting any
    /// symlink component with `E_TREE_SYMLINK`, then create any missing
    /// subdirectories via `mkdirat` + `openat(..., O_NOFOLLOW)` and return the
    /// pinned directory descriptor.
    pub fn open_or_create(dir: &Path, reason: &str) -> Result<Self, FsAtomicError> {
        Self::open_internal(dir, true, reason)
    }

    /// Choose the deepest verified openable starting anchor for an absolute
    /// path (`cwd`, canonical `temp_dir`, `/private/tmp` on macOS, `/tmp` on
    /// Linux, else `/`) so sandboxed or `0o711` system ancestors like
    /// `/private` or `/private/var` never need `O_RDONLY` listing while every
    /// component below the anchor is walked strictly with `O_NOFOLLOW`.
    fn select_abs_anchor(walk_path: &Path, reason: &str) -> Result<(OwnedFd, PathBuf, PathBuf), FsAtomicError> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(cwd) = std::env::current_dir() {
            if cwd.is_absolute() {
                candidates.push(cwd);
            }
        }
        let tmp = std::env::temp_dir();
        if let Ok(tmp_c) = tmp.canonicalize() {
            candidates.push(tmp_c);
        }
        #[cfg(target_os = "macos")]
        candidates.push(PathBuf::from("/private/tmp"));
        #[cfg(target_os = "linux")]
        candidates.push(PathBuf::from("/tmp"));

        // Prefer the longest matching trusted prefix.
        candidates.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
        for cand in candidates {
            if let Ok(rest) = walk_path.strip_prefix(&cand) {
                if let Ok(c_cand) = os_to_cstring(cand.as_os_str(), &cand) {
                    if let Ok(fd) = open_dir_nofollow(AT_FDCWD, &c_cand, &cand, reason) {
                        return Ok((fd, cand, rest.to_path_buf()));
                    }
                }
            }
        }
        let root_raw = openat_retry(AT_FDCWD, c"/", O_RDONLY | O_DIRECTORY | O_CLOEXEC, 0);
        if root_raw < 0 {
            return Err(FsAtomicError::io(walk_path, io::Error::last_os_error()));
        }
        let rest = walk_path
            .strip_prefix("/")
            .unwrap_or(walk_path)
            .to_path_buf();
        Ok((unsafe { OwnedFd::from_raw_fd(root_raw) }, PathBuf::from("/"), rest))
    }

    fn open_internal(dir: &Path, create: bool, reason: &str) -> Result<Self, FsAtomicError> {
        enum WalkStep {
            Existing(OwnedFd, PathBuf),
            /// An existing, verified non-symlink directory ancestor that denied
            /// `O_RDONLY` (e.g. macOS Seatbelt `/private` or mode `0o711`
            /// parent). Never accepted as the final pinned directory: a real
            /// `OwnedFd` must be opened at or before the target directory.
            TraverseOnly(PathBuf),
            Missing(OsString, PathBuf),
        }

        let dir = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        };
        let walk_path = normalize_trusted_prefix(dir);
        let is_abs = walk_path.is_absolute();

        let (anchor_fd, anchor_disp, rel_walk) = if is_abs {
            Self::select_abs_anchor(&walk_path, reason)?
        } else {
            let raw = openat_retry(AT_FDCWD, c".", O_RDONLY | O_DIRECTORY | O_CLOEXEC, 0);
            if raw < 0 {
                return Err(FsAtomicError::io(dir, io::Error::last_os_error()));
            }
            (
                unsafe { OwnedFd::from_raw_fd(raw) },
                PathBuf::new(),
                walk_path.clone(),
            )
        };
        let mut stack = vec![WalkStep::Existing(anchor_fd, anchor_disp)];

        for comp in rel_walk.components() {
            match comp {
                Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
                Component::Normal(seg) => {
                    let next_disp = match stack.last().expect("non-empty stack") {
                        WalkStep::Existing(_, d)
                        | WalkStep::TraverseOnly(d)
                        | WalkStep::Missing(_, d) => d.join(seg),
                    };
                    match stack.last().expect("non-empty stack") {
                        WalkStep::Missing(_, _) => {
                            stack.push(WalkStep::Missing(seg.to_os_string(), next_disp));
                        }
                        WalkStep::Existing(parent_fd, _) => {
                            let c_seg = os_to_cstring(seg, &next_disp)?;
                            match open_dir_nofollow(parent_fd.as_raw_fd(), &c_seg, &next_disp, reason) {
                                Ok(child_fd) => {
                                    stack.push(WalkStep::Existing(child_fd, next_disp));
                                }
                                Err(FsAtomicError::Io { ref source, .. })
                                    if source.raw_os_error() == Some(ENOENT) =>
                                {
                                    stack.push(WalkStep::Missing(seg.to_os_string(), next_disp));
                                }
                                Err(FsAtomicError::Io { ref source, .. })
                                    if is_abs && source.kind() == io::ErrorKind::PermissionDenied =>
                                {
                                    match std::fs::symlink_metadata(&next_disp) {
                                        Ok(m) if m.file_type().is_symlink() => {
                                            return Err(FsAtomicError::Symlink {
                                                path: next_disp,
                                                reason: reason.to_string(),
                                            });
                                        }
                                        Ok(m) if m.is_dir() => {
                                            stack.push(WalkStep::TraverseOnly(next_disp));
                                        }
                                        _ => return Err(FsAtomicError::io(next_disp, io::Error::from(io::ErrorKind::PermissionDenied))),
                                    }
                                }
                                Err(e) => return Err(e),
                            }
                        }
                        WalkStep::TraverseOnly(_) => {
                            let c_full = os_to_cstring(next_disp.as_os_str(), &next_disp)?;
                            match open_dir_nofollow(AT_FDCWD, &c_full, &next_disp, reason) {
                                Ok(child_fd) => {
                                    stack.push(WalkStep::Existing(child_fd, next_disp));
                                }
                                Err(FsAtomicError::Io { ref source, .. })
                                    if source.raw_os_error() == Some(ENOENT) =>
                                {
                                    stack.push(WalkStep::Missing(seg.to_os_string(), next_disp));
                                }
                                Err(FsAtomicError::Io { ref source, .. })
                                    if source.kind() == io::ErrorKind::PermissionDenied =>
                                {
                                    match std::fs::symlink_metadata(&next_disp) {
                                        Ok(m) if m.file_type().is_symlink() => {
                                            return Err(FsAtomicError::Symlink {
                                                path: next_disp,
                                                reason: reason.to_string(),
                                            });
                                        }
                                        Ok(m) if m.is_dir() => {
                                            stack.push(WalkStep::TraverseOnly(next_disp));
                                        }
                                        _ => return Err(FsAtomicError::io(next_disp, io::Error::from(io::ErrorKind::PermissionDenied))),
                                    }
                                }
                                Err(e) => return Err(e),
                            }
                        }
                    }
                }
                Component::ParentDir => match stack.last().expect("non-empty stack") {
                    WalkStep::Missing(_, _) => {
                        stack.pop();
                    }
                    WalkStep::Existing(_, _) | WalkStep::TraverseOnly(_) => {
                        if stack.len() > 1 {
                            stack.pop();
                        } else if !is_abs {
                            let Some(WalkStep::Existing(cur_fd, cur_disp)) = stack.pop() else {
                                unreachable!()
                            };
                            let next_disp = cur_disp.join("..");
                            let parent_fd = open_dir_nofollow(
                                cur_fd.as_raw_fd(),
                                c"..",
                                &next_disp,
                                reason,
                            )?;
                            stack.push(WalkStep::Existing(parent_fd, next_disp));
                        } else {
                            // `..` climbed above a non-root anchor (e.g.
                            // `/tmp/a/../../b`): step up toward `/` without
                            // panicking if an intermediate ancestor is traverse-only.
                            match stack.pop() {
                                Some(WalkStep::Existing(cur_fd, cur_disp)) => {
                                    if cur_disp == Path::new("/") {
                                        stack.push(WalkStep::Existing(cur_fd, cur_disp));
                                    } else {
                                        let next_disp = cur_disp.parent().unwrap_or(Path::new("/")).to_path_buf();
                                        match open_dir_nofollow(cur_fd.as_raw_fd(), c"..", &next_disp, reason) {
                                            Ok(parent_fd) => stack.push(WalkStep::Existing(parent_fd, next_disp)),
                                            Err(FsAtomicError::Io { ref source, .. })
                                                if source.kind() == io::ErrorKind::PermissionDenied =>
                                            {
                                                stack.push(WalkStep::TraverseOnly(next_disp));
                                            }
                                            Err(e) => return Err(e),
                                        }
                                    }
                                }
                                Some(WalkStep::TraverseOnly(cur_disp)) => {
                                    if cur_disp == Path::new("/") {
                                        stack.push(WalkStep::TraverseOnly(cur_disp));
                                    } else {
                                        let next_disp = cur_disp.parent().unwrap_or(Path::new("/")).to_path_buf();
                                        let c_next = os_to_cstring(next_disp.as_os_str(), &next_disp)?;
                                        match open_dir_nofollow(AT_FDCWD, &c_next, &next_disp, reason) {
                                            Ok(parent_fd) => stack.push(WalkStep::Existing(parent_fd, next_disp)),
                                            Err(FsAtomicError::Io { ref source, .. })
                                                if source.kind() == io::ErrorKind::PermissionDenied =>
                                            {
                                                stack.push(WalkStep::TraverseOnly(next_disp));
                                            }
                                            Err(e) => return Err(e),
                                        }
                                    }
                                }
                                _ => unreachable!(),
                            }
                        }
                    }
                },
            }
        }

        let mut missing = Vec::new();
        while matches!(stack.last(), Some(WalkStep::Missing(_, _))) {
            if let Some(WalkStep::Missing(seg, disp)) = stack.pop() {
                missing.push((seg, disp));
            }
        }
        missing.reverse();

        let mut cur_fd = match stack.pop() {
            Some(WalkStep::Existing(fd, _)) => fd,
            Some(WalkStep::TraverseOnly(d)) => {
                return Err(FsAtomicError::io(
                    d,
                    io::Error::from(io::ErrorKind::PermissionDenied),
                ));
            }
            _ => unreachable!("anchor step is always Existing"),
        };
        drop(stack);

        if missing.is_empty() {
            return Ok(PinnedOutputDir {
                fd: cur_fd,
                display: dir.to_path_buf(),
            });
        }
        if !create {
            return Err(FsAtomicError::io(
                &missing[0].1,
                io::Error::from_raw_os_error(ENOENT),
            ));
        }

        for (seg, disp) in missing {
            let c_seg = os_to_cstring(&seg, &disp)?;
            let rc = unsafe { mkdirat(cur_fd.as_raw_fd(), c_seg.as_ptr(), 0o777) };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() != Some(EEXIST) {
                    return Err(FsAtomicError::io(&disp, err));
                }
            }
            cur_fd = open_dir_nofollow(cur_fd.as_raw_fd(), &c_seg, &disp, reason)?;
        }

        Ok(PinnedOutputDir {
            fd: cur_fd,
            display: dir.to_path_buf(),
        })
    }

    fn display_child(&self, leaf: &OsStr) -> PathBuf {
        if self.display == Path::new(".") || self.display.as_os_str().is_empty() {
            PathBuf::from(leaf)
        } else {
            self.display.join(leaf)
        }
    }

    fn reject_symlink_leaf_c(
        &self,
        c_leaf: &CStr,
        display_target: &Path,
        reason: &str,
    ) -> Result<(), FsAtomicError> {
        match entry_kind(self.fd.as_raw_fd(), c_leaf) {
            Ok(EntryKind::Symlink) => Err(FsAtomicError::Symlink {
                path: display_target.to_path_buf(),
                reason: reason.to_string(),
            }),
            Ok(_) => Ok(()),
            Err(e) => Err(FsAtomicError::io(display_target, e)),
        }
    }

    /// Reject an existing symlink at `leaf` inside this pinned directory.
    pub fn reject_symlink_leaf(&self, leaf: &OsStr, reason: &str) -> Result<(), FsAtomicError> {
        let display_target = self.display_child(leaf);
        let c_leaf = validate_leaf(leaf, &display_target)?;
        self.reject_symlink_leaf_c(&c_leaf, &display_target, reason)
    }

    fn create_temp_file(
        &self,
        mode: u16,
        display_target: &Path,
    ) -> Result<(CString, File), FsAtomicError> {
        loop {
            let name = format!(".ker-out-{}.tmp", next_nonce());
            let c_name = CString::new(name.as_str()).expect("ASCII temp name");
            let raw = openat_retry(
                self.fd.as_raw_fd(),
                &c_name,
                O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                mode,
            );
            if raw >= 0 {
                return Ok((c_name, unsafe { File::from_raw_fd(raw) }));
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EEXIST) {
                continue;
            }
            return Err(FsAtomicError::io(display_target, err));
        }
    }

    /// Atomically write `bytes` to `leaf` inside this pinned directory:
    /// `fstatat`/`O_PATH` reject symlink -> `openat(O_CREAT|O_EXCL|O_NOFOLLOW)`
    /// -> `write_all` -> `fsync(tmp_fd)` -> re-check leaf not symlink ->
    /// `renameat(dirfd, tmp, dirfd, leaf)` -> `fsync(dirfd)`.
    pub fn write_bytes_atomic(
        &self,
        leaf: &OsStr,
        bytes: &[u8],
        mode: u16,
        reason: &str,
    ) -> Result<(), FsAtomicError> {
        let display_target = self.display_child(leaf);
        let c_leaf = validate_leaf(leaf, &display_target)?;
        self.reject_symlink_leaf_c(&c_leaf, &display_target, reason)?;

        let (tmp_name, mut tmp_file) = self.create_temp_file(mode, &display_target)?;
        let mut guard = TempFileGuard {
            dirfd: self.fd.as_raw_fd(),
            name: &tmp_name,
            active: true,
        };

        tmp_file
            .write_all(bytes)
            .map_err(|e| FsAtomicError::io(&display_target, e))?;
        fsync_fd(tmp_file.as_raw_fd()).map_err(|e| FsAtomicError::io(&display_target, e))?;
        drop(tmp_file);

        self.reject_symlink_leaf_c(&c_leaf, &display_target, reason)?;

        if unsafe {
            renameat(
                self.fd.as_raw_fd(),
                tmp_name.as_ptr(),
                self.fd.as_raw_fd(),
                c_leaf.as_ptr(),
            )
        } < 0
        {
            return Err(FsAtomicError::io(&display_target, io::Error::last_os_error()));
        }
        guard.active = false;
        fsync_dir_fd(self.fd.as_raw_fd()).map_err(|e| FsAtomicError::io(&display_target, e))?;
        Ok(())
    }

    /// Publish a staged file (e.g. a linker output in a private temp dir) into
    /// `leaf` inside this pinned directory: stream-copy into a fresh exclusive
    /// sibling temp file, preserve permissions, `fsync(tmp_fd)`, re-check leaf
    /// not symlink, `renameat`, `fsync(dirfd)`. Immune to `EXDEV` and immune to
    /// parent swaps while the linker ran.
    pub fn publish_file_from(
        &self,
        leaf: &OsStr,
        staged_src: &Path,
        default_mode: u16,
        reason: &str,
    ) -> Result<(), FsAtomicError> {
        let display_target = self.display_child(leaf);
        let c_leaf = validate_leaf(leaf, &display_target)?;
        self.reject_symlink_leaf_c(&c_leaf, &display_target, reason)?;

        let mut src_file =
            open_readonly_nofollow(staged_src).map_err(|e| FsAtomicError::io(staged_src, e))?;
        let src_mode = src_file
            .metadata()
            .map(|m| (m.mode() & 0o777) as u16)
            .unwrap_or(default_mode);
        let mode = if src_mode == 0 { default_mode } else { src_mode };

        let (tmp_name, mut tmp_file) = self.create_temp_file(mode, &display_target)?;
        let mut guard = TempFileGuard {
            dirfd: self.fd.as_raw_fd(),
            name: &tmp_name,
            active: true,
        };

        io::copy(&mut src_file, &mut tmp_file)
            .map_err(|e| FsAtomicError::io(&display_target, e))?;
        tmp_file
            .set_permissions(Permissions::from_mode(u32::from(mode)))
            .map_err(|e| FsAtomicError::io(&display_target, e))?;
        fsync_fd(tmp_file.as_raw_fd()).map_err(|e| FsAtomicError::io(&display_target, e))?;
        drop(tmp_file);

        self.reject_symlink_leaf_c(&c_leaf, &display_target, reason)?;

        if unsafe {
            renameat(
                self.fd.as_raw_fd(),
                tmp_name.as_ptr(),
                self.fd.as_raw_fd(),
                c_leaf.as_ptr(),
            )
        } < 0
        {
            return Err(FsAtomicError::io(&display_target, io::Error::last_os_error()));
        }
        guard.active = false;
        fsync_dir_fd(self.fd.as_raw_fd()).map_err(|e| FsAtomicError::io(&display_target, e))?;
        Ok(())
    }

    /// Best-effort `dirfd`-anchored publication of a macOS `<leaf>.dSYM` bundle
    /// from a private staging directory. Refuses to follow or replace a symlink
    /// at `<leaf>.dSYM` (`E_TREE_SYMLINK`), and never resolves parent pathnames.
    pub fn publish_dsym_from(
        &self,
        leaf: &OsStr,
        staged_dsym: &Path,
        reason: &str,
    ) -> Result<(), FsAtomicError> {
        let mut dsym_leaf = leaf.to_os_string();
        dsym_leaf.push(".dSYM");
        let display_dsym = self.display_child(&dsym_leaf);
        let c_dsym = validate_leaf(&dsym_leaf, &display_dsym)?;
        self.reject_symlink_leaf_c(&c_dsym, &display_dsym, reason)?;

        let dirfd = self.fd.as_raw_fd();
        let (tmp_name, tmp_fd) = loop {
            let name = format!(".ker-dsym-{}.tmp", next_nonce());
            let c_name = CString::new(name.as_str()).expect("ASCII dsym temp name");
            let rc = unsafe { mkdirat(dirfd, c_name.as_ptr(), 0o755) };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(EEXIST) {
                    continue;
                }
                return Ok(());
            }
            match open_dir_nofollow(dirfd, &c_name, &display_dsym, reason) {
                Ok(fd) => break (c_name, fd),
                Err(_) => {
                    let _ = unsafe { unlinkat(dirfd, c_name.as_ptr(), AT_REMOVEDIR) };
                    return Ok(());
                }
            }
        };

        if copy_dir_into_at(staged_dsym, tmp_fd.as_raw_fd(), 0).is_err() {
            drop(tmp_fd);
            let _ = remove_dir_all_at(dirfd, &tmp_name, 0);
            return Ok(());
        }
        drop(tmp_fd);

        match entry_kind(dirfd, &c_dsym) {
            Ok(EntryKind::Symlink) => {
                let _ = remove_dir_all_at(dirfd, &tmp_name, 0);
                return Err(FsAtomicError::Symlink {
                    path: display_dsym,
                    reason: reason.to_string(),
                });
            }
            Ok(EntryKind::Directory) => {
                if remove_dir_all_at(dirfd, &c_dsym, 0).is_err() {
                    let _ = remove_dir_all_at(dirfd, &tmp_name, 0);
                    return Ok(());
                }
            }
            Ok(EntryKind::Regular | EntryKind::Other) => {
                let _ = unsafe { unlinkat(dirfd, c_dsym.as_ptr(), 0) };
            }
            Ok(EntryKind::Missing) => {}
            Err(_) => {
                let _ = remove_dir_all_at(dirfd, &tmp_name, 0);
                return Ok(());
            }
        }

        if unsafe { renameat(dirfd, tmp_name.as_ptr(), dirfd, c_dsym.as_ptr()) } < 0 {
            let _ = remove_dir_all_at(dirfd, &tmp_name, 0);
            return Ok(());
        }
        let _ = fsync_dir_fd(dirfd);
        Ok(())
    }
}

/// A single output file whose parent directory is pinned as an `OwnedFd` and
/// verified symlink-free before compilation begins.
#[derive(Debug)]
pub struct PinnedOutputTarget {
    dir: PinnedOutputDir,
    leaf: OsString,
    reason: String,
}

impl PinnedOutputTarget {
    fn split(target: &Path) -> Result<(&Path, &OsStr), FsAtomicError> {
        let leaf = target.file_name().ok_or_else(|| {
            FsAtomicError::io(
                target,
                io::Error::new(io::ErrorKind::InvalidInput, "output path has no file name"),
            )
        })?;
        let parent = match target.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        Ok((parent, leaf))
    }

    /// Pin an output target whose parent directory must already exist and have
    /// no symlink components, and whose leaf must not be a symlink.
    pub fn pin_existing(target: &Path, reason: &str) -> Result<Self, FsAtomicError> {
        let (parent, leaf) = Self::split(target)?;
        let dir = PinnedOutputDir::open_existing(parent, reason)?;
        dir.reject_symlink_leaf(leaf, reason)?;
        Ok(PinnedOutputTarget {
            dir,
            leaf: leaf.to_os_string(),
            reason: reason.to_string(),
        })
    }

    /// Pin an output target, creating missing parent directories safely via
    /// `mkdirat` + `openat(..., O_NOFOLLOW)`, and verifying no symlink exists
    /// along the parent path or at the leaf.
    pub fn pin_or_create(target: &Path, reason: &str) -> Result<Self, FsAtomicError> {
        let (parent, leaf) = Self::split(target)?;
        let dir = PinnedOutputDir::open_or_create(parent, reason)?;
        dir.reject_symlink_leaf(leaf, reason)?;
        Ok(PinnedOutputTarget {
            dir,
            leaf: leaf.to_os_string(),
            reason: reason.to_string(),
        })
    }

    pub fn write_bytes_atomic(&self, bytes: &[u8], mode: u16) -> Result<(), FsAtomicError> {
        self.dir
            .write_bytes_atomic(&self.leaf, bytes, mode, &self.reason)
    }

    pub fn publish_file_from(
        &self,
        staged_src: &Path,
        default_mode: u16,
    ) -> Result<(), FsAtomicError> {
        self.dir
            .publish_file_from(&self.leaf, staged_src, default_mode, &self.reason)
    }

    pub fn publish_dsym_from(&self, staged_dsym: &Path) -> Result<(), FsAtomicError> {
        self.dir
            .publish_dsym_from(&self.leaf, staged_dsym, &self.reason)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Self {
            let p = std::env::temp_dir().join(format!("ker-fs-atomic-{tag}-{}", next_nonce()));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Scratch(p.canonicalize().unwrap())
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn pinned_target_survives_parent_swap_attack() {
        let s = Scratch::new("parent-swap");
        let parent = s.0.join("parent");
        let parked = s.0.join("parent_parked");
        let outside = s.0.join("outside");
        fs::create_dir_all(&parent).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("victim.h"), "DO NOT OVERWRITE\n").unwrap();

        let pinned = PinnedOutputTarget::pin_existing(&parent.join("victim.h"), "test output")
            .expect("pin existing real parent");

        // Attacker swaps `parent` -> `outside` after preflight pin.
        fs::rename(&parent, &parked).unwrap();
        symlink(&outside, &parent).unwrap();

        pinned
            .write_bytes_atomic(b"/* safe */\n", 0o644)
            .expect("write through pinned dirfd");

        assert_eq!(
            fs::read_to_string(outside.join("victim.h")).unwrap(),
            "DO NOT OVERWRITE\n",
            "outside victim was overwritten!"
        );
        assert_eq!(
            fs::read_to_string(parked.join("victim.h")).unwrap(),
            "/* safe */\n",
            "output must land in original pinned dir inode"
        );
    }

    #[test]
    fn rejects_symlinked_parent_and_dotdot_escaped_symlink() {
        let s = Scratch::new("sym-parent");
        let outside = s.0.join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("victim.mlir"), "DO NOT OVERWRITE\n").unwrap();
        symlink(&outside, s.0.join("lnk")).unwrap();

        let err = PinnedOutputTarget::pin_existing(&s.0.join("lnk/victim.mlir"), "MLIR output")
            .unwrap_err();
        assert_eq!(err.code(), "E_TREE_SYMLINK");

        let err2 = PinnedOutputDir::open_or_create(&s.0.join("nope/../lnk/api"), "doc output")
            .unwrap_err();
        assert_eq!(err2.code(), "E_TREE_SYMLINK");
        assert!(!s.0.join("nope").exists());
        assert_eq!(
            fs::read_to_string(outside.join("victim.mlir")).unwrap(),
            "DO NOT OVERWRITE\n"
        );
    }

    #[test]
    fn rejects_final_symlink_swapped_after_pin() {
        let s = Scratch::new("leaf-swap");
        let parent = s.0.join("parent");
        let outside = s.0.join("outside");
        fs::create_dir_all(&parent).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("victim.txt"), "DO NOT OVERWRITE\n").unwrap();

        let pinned = PinnedOutputTarget::pin_existing(&parent.join("out.txt"), "test output")
            .expect("pin before leaf swap");
        symlink(outside.join("victim.txt"), parent.join("out.txt")).unwrap();

        let err = pinned.write_bytes_atomic(b"bad", 0o644).unwrap_err();
        assert_eq!(err.code(), "E_TREE_SYMLINK");
        assert_eq!(
            fs::read_to_string(outside.join("victim.txt")).unwrap(),
            "DO NOT OVERWRITE\n"
        );
        let leftovers: Vec<_> = fs::read_dir(&parent)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(".ker-out-"))
            .collect();
        assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
    }

    #[test]
    fn publish_file_from_survives_parent_swap_and_preserves_exec_mode() {
        let s = Scratch::new("publish-bin");
        let parent = s.0.join("parent");
        let parked = s.0.join("parent_parked");
        let outside = s.0.join("outside");
        let stage = s.0.join("stage");
        fs::create_dir_all(&parent).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(&stage).unwrap();
        fs::write(outside.join("victim"), "DO NOT OVERWRITE\n").unwrap();

        let pinned = PinnedOutputTarget::pin_existing(&parent.join("victim"), "build output")
            .expect("pin binary target");

        let staged = stage.join("linked.bin");
        fs::write(&staged, b"BINARY_PAYLOAD").unwrap();
        fs::set_permissions(&staged, Permissions::from_mode(0o755)).unwrap();

        fs::rename(&parent, &parked).unwrap();
        symlink(&outside, &parent).unwrap();

        pinned
            .publish_file_from(&staged, 0o755)
            .expect("publish binary into pinned dir");

        assert_eq!(
            fs::read_to_string(outside.join("victim")).unwrap(),
            "DO NOT OVERWRITE\n"
        );
        assert_eq!(fs::read(parked.join("victim")).unwrap(), b"BINARY_PAYLOAD");
        assert_eq!(
            fs::metadata(parked.join("victim")).unwrap().mode() & 0o777,
            0o755
        );
    }

    #[test]
    fn publish_dsym_from_survives_parent_swap_and_refuses_dsym_symlink() {
        let s = Scratch::new("publish-dsym");
        let parent = s.0.join("parent");
        let parked = s.0.join("parent_parked");
        let outside = s.0.join("outside");
        let stage_dsym = s.0.join("stage/linked.bin.dSYM/Contents/Resources");
        fs::create_dir_all(&parent).unwrap();
        fs::create_dir_all(outside.join("victim.dSYM")).unwrap();
        fs::write(outside.join("victim.dSYM/sentinel"), "DO NOT OVERWRITE\n").unwrap();
        fs::create_dir_all(&stage_dsym).unwrap();
        fs::write(stage_dsym.join("dwarf"), b"DWARF_BYTES").unwrap();

        let pinned = PinnedOutputTarget::pin_existing(&parent.join("victim"), "build output")
            .expect("pin target");
        fs::rename(&parent, &parked).unwrap();
        symlink(&outside, &parent).unwrap();

        pinned
            .publish_dsym_from(&s.0.join("stage/linked.bin.dSYM"))
            .expect("publish dSYM into pinned dir");

        assert_eq!(
            fs::read_to_string(outside.join("victim.dSYM/sentinel")).unwrap(),
            "DO NOT OVERWRITE\n"
        );
        assert_eq!(
            fs::read(parked.join("victim.dSYM/Contents/Resources/dwarf")).unwrap(),
            b"DWARF_BYTES"
        );

        // Pre-existing symlink at `<leaf>.dSYM` is refused with E_TREE_SYMLINK.
        let parent2 = s.0.join("parent2");
        fs::create_dir_all(&parent2).unwrap();
        symlink(&outside, parent2.join("app.dSYM")).unwrap();
        let pinned2 = PinnedOutputTarget::pin_existing(&parent2.join("app"), "build output")
            .expect("pin app");
        let err = pinned2
            .publish_dsym_from(&s.0.join("stage/linked.bin.dSYM"))
            .unwrap_err();
        assert_eq!(err.code(), "E_TREE_SYMLINK");
        assert_eq!(
            fs::read_to_string(outside.join("victim.dSYM/sentinel")).unwrap(),
            "DO NOT OVERWRITE\n"
        );
    }
}
