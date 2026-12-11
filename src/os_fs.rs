//! Directory capabilities backed by owned directory descriptors.
//!
//! Root selection is trusted ambient setup; subsequent paths are relative to
//! the opened directory object, never to its debug label. No symlink is
//! followed and descendant device changes are forbidden. As with other
//! descriptor-based APIs, existing hard links and directories moved by an
//! independently privileged process retain their inode identity. POSIX
//! renameat/unlinkat do not follow their final leaf, but do not atomically
//! combine a leaf metadata check with the mutation.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs::{File, Metadata, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, RawFd};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OsFsErrorKind {
    InvalidPath,
    InvalidRange,
    SymlinkEscape,
    MountCrossing,
    NotFound,
    PermissionDenied,
    AlreadyExists,
    IsDirectory,
    NotDirectory,
    Unsupported,
    InvalidUtf8,
    Other(i32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsFsError {
    pub kind: OsFsErrorKind,
    pub message: String,
}

impl std::fmt::Display for OsFsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for OsFsError {}

type Result<T> = std::result::Result<T, OsFsError>;
use OsFsErrorKind::*;

fn error(kind: OsFsErrorKind, message: impl Into<String>) -> OsFsError {
    OsFsError {
        kind,
        message: message.into(),
    }
}

fn io_error(e: io::Error) -> OsFsError {
    let code = e.raw_os_error().unwrap_or(0);
    let kind = match code {
        1 | 13 => PermissionDenied,
        2 => NotFound,
        17 => AlreadyExists,
        18 => MountCrossing,
        20 => NotDirectory,
        21 => IsDirectory,
        40 if cfg!(target_os = "linux") => SymlinkEscape,
        62 if cfg!(target_os = "macos") => SymlinkEscape,
        38 if cfg!(target_os = "linux") => Unsupported,
        78 if cfg!(target_os = "macos") => Unsupported,
        n => Other(n),
    };
    error(kind, e.to_string())
}

fn last_error() -> OsFsError {
    io_error(io::Error::last_os_error())
}

/// Shared device check, independently testable without mounting a filesystem.
pub fn check_same_device(root_dev: u64, child_dev: u64) -> Result<()> {
    if root_dev == child_dev {
        Ok(())
    } else {
        Err(error(
            MountCrossing,
            "directory capability cannot cross devices",
        ))
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use super::*;
    use std::ffi::c_long;

    pub const O_DIRECTORY: c_int = if cfg!(target_arch = "aarch64") {
        0x4000
    } else {
        0x10000
    };
    pub const O_CLOEXEC: c_int = 0x80000;
    pub const O_NONBLOCK: c_int = 0x800;
    pub const O_CREAT: c_int = 0x40;
    pub type Mode = u32;
    const O_PATH: c_int = 0x200000;
    // arm64 has its own <asm/fcntl.h> values; x86_64 uses asm-generic.
    const O_NOFOLLOW: c_int = if cfg!(target_arch = "aarch64") {
        0x8000
    } else {
        0x20000
    };
    pub const AT_REMOVEDIR: c_int = 0x200;
    pub const NAME_OFFSET: usize = 19;

    #[repr(C)]
    struct OpenHow {
        flags: u64,
        mode: u64,
        resolve: u64,
    }
    const SYS_OPENAT2: c_long = 437;
    const ENOSYS: c_int = 38;
    const RESOLVE_NO_XDEV: u64 = 0x01;
    const RESOLVE_NO_MAGICLINKS: u64 = 0x02;
    const RESOLVE_NO_SYMLINKS: u64 = 0x04;
    const RESOLVE_BENEATH: u64 = 0x08;
    /// Everything `openat2` is asked to enforce: stay beneath the
    /// directory descriptor, follow no symlink (magic `/proc` links
    /// included) and cross no mount.
    const RESOLVE: u64 = RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS | RESOLVE_NO_SYMLINKS | RESOLVE_NO_XDEV;

    // 0: not yet known; 1: openat2 works; 2: the kernel has no openat2
    // (ENOSYS, before Linux 5.6), so every open walks components instead.
    static OPENAT2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

    extern "C" {
        fn syscall(number: c_long, ...) -> c_long;
        fn openat(fd: c_int, path: *const c_char, flags: c_int, ...) -> c_int;
        fn __errno_location() -> *mut c_int;
    }

    pub fn errno() -> *mut c_int {
        unsafe { __errno_location() }
    }

    pub fn open_relative(fd: RawFd, path: &CStr, flags: c_int, mode: u16) -> Result<File> {
        use std::sync::atomic::Ordering;
        if OPENAT2.load(Ordering::Relaxed) != 2 {
            let how = OpenHow {
                flags: (flags | O_CLOEXEC) as u64,
                mode: mode.into(),
                resolve: RESOLVE,
            };
            let raw = unsafe {
                syscall(
                    SYS_OPENAT2,
                    fd,
                    path.as_ptr(),
                    &how as *const OpenHow,
                    std::mem::size_of::<OpenHow>(),
                )
            };
            if raw >= 0 {
                OPENAT2.store(1, Ordering::Relaxed);
                return Ok(unsafe { File::from_raw_fd(raw as RawFd) });
            }
            let err = io::Error::last_os_error();
            // Only a kernel without the syscall falls back; every other
            // error (EXDEV, ELOOP, EACCES, a seccomp EPERM, ...) stands.
            if err.raw_os_error() != Some(ENOSYS) {
                return Err(io_error(err));
            }
            OPENAT2.store(2, Ordering::Relaxed);
        }
        open_walk(fd, path, flags, mode)
    }

    /// The pre-5.6 fallback: resolve `path` one component at a time with
    /// `openat(..., O_NOFOLLOW)`, so a symlink anywhere (magic links
    /// included) fails with `ELOOP`/`ENOTDIR` instead of being followed;
    /// refuse `..` and absolute paths, so nothing resolves above `fd`; and
    /// require every directory on the way to sit on `fd`'s device (what
    /// `RESOLVE_NO_XDEV` enforces). Intermediate directories are opened
    /// `O_PATH`, which needs only search permission, as `openat2` does.
    pub(super) fn open_walk(fd: RawFd, path: &CStr, flags: c_int, mode: u16) -> Result<File> {
        let bytes = path.to_bytes();
        if bytes.first() == Some(&b'/') {
            return Err(error(InvalidPath, "absolute path below a directory capability"));
        }
        let segs: Vec<&[u8]> = bytes.split(|b| *b == b'/').collect();
        if segs.iter().any(|s| s.is_empty() || *s == b"..") {
            return Err(error(InvalidPath, "empty or parent component below a directory capability"));
        }
        let start = std::mem::ManuallyDrop::new(unsafe { File::from_raw_fd(fd) });
        let dev = start.metadata().map_err(io_error)?.dev();
        let open_one = |dir: RawFd, name: &[u8], flags: c_int, mode: u16| -> Result<File> {
            let name = CString::new(name).map_err(|_| error(InvalidPath, "NUL in path"))?;
            let raw = unsafe { openat(dir, name.as_ptr(), flags | O_NOFOLLOW | O_CLOEXEC, c_int::from(mode)) };
            if raw < 0 {
                Err(last_error())
            } else {
                Ok(unsafe { File::from_raw_fd(raw) })
            }
        };
        let (leaf, dirs) = segs.split_last().expect("split yields at least one segment");
        let mut cur: Option<File> = None;
        for seg in dirs {
            let at = cur.as_ref().map_or(fd, |f| f.as_raw_fd());
            let next = open_one(at, seg, O_PATH | O_DIRECTORY, 0)?;
            let m = next.metadata().map_err(io_error)?;
            if m.file_type().is_symlink() {
                return Err(error(SymlinkEscape, "symlink in capability path"));
            }
            if !m.is_dir() {
                return Err(error(NotDirectory, "non-directory path component"));
            }
            check_same_device(dev, m.dev())?;
            cur = Some(next);
        }
        let at = cur.as_ref().map_or(fd, |f| f.as_raw_fd());
        let f = open_one(at, leaf, flags, mode)?;
        // `O_PATH | O_NOFOLLOW` opens a final symlink itself rather than
        // failing; the leaf checks (`leaf_info`) see its mode and refuse it.
        if flags & O_PATH == 0 {
            check_same_device(dev, f.metadata().map_err(io_error)?.dev())?;
        }
        Ok(f)
    }

    pub fn leaf_info(fd: RawFd, leaf: &CStr, root_dev: u64) -> Result<LeafInfo> {
        let f = open_relative(fd, leaf, O_PATH, 0)?;
        let m = f.metadata().map_err(io_error)?;
        check_same_device(root_dev, m.dev())?;
        Ok(LeafInfo { mode: m.mode() })
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use super::*;
    pub const O_DIRECTORY: c_int = 0x100000;
    pub const O_CLOEXEC: c_int = 0x1000000;
    pub const O_NONBLOCK: c_int = 0x4;
    pub const O_CREAT: c_int = 0x200;
    pub type Mode = u16;
    const O_NOFOLLOW: c_int = 0x100;
    const AT_SYMLINK_NOFOLLOW: c_int = 0x20;
    pub const AT_REMOVEDIR: c_int = 0x80;
    pub const NAME_OFFSET: usize = 21;

    // Darwin's 64-bit inode stat ABI (sys/stat.h).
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
        fn openat(fd: c_int, path: *const c_char, flags: c_int, ...) -> c_int;
        #[cfg_attr(target_arch = "x86_64", link_name = "fstatat$INODE64")]
        fn fstatat(fd: c_int, path: *const c_char, stat: *mut Stat, flags: c_int) -> c_int;
        fn __error() -> *mut c_int;
    }

    pub fn errno() -> *mut c_int {
        unsafe { __error() }
    }

    pub fn leaf_info(fd: RawFd, leaf: &CStr, root_dev: u64) -> Result<LeafInfo> {
        let mut stat = std::mem::MaybeUninit::<Stat>::uninit();
        if unsafe { fstatat(fd, leaf.as_ptr(), stat.as_mut_ptr(), AT_SYMLINK_NOFOLLOW) } < 0 {
            return Err(last_error());
        }
        let stat = unsafe { stat.assume_init() };
        let info = LeafInfo {
            mode: u32::from(stat.mode),
        };
        if info.mode & 0o170000 == 0o120000 {
            return Err(error(SymlinkEscape, "symlink in capability path"));
        }
        check_same_device(root_dev, stat.dev as u64)?;
        Ok(info)
    }

    // The caller only passes a single name (never a slash-separated path).
    pub fn open_relative(fd: RawFd, path: &CStr, flags: c_int, mode: u16) -> Result<File> {
        let raw = unsafe {
            openat(
                fd,
                path.as_ptr(),
                flags | O_NOFOLLOW | O_CLOEXEC,
                c_int::from(mode),
            )
        };
        if raw < 0 {
            Err(last_error())
        } else {
            Ok(unsafe { File::from_raw_fd(raw) })
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
compile_error!("directory capabilities require a verified Linux or Darwin syscall ABI");

use platform::*;

extern "C" {
    fn mkdirat(fd: c_int, path: *const c_char, mode: Mode) -> c_int;
    fn renameat(src: c_int, from: *const c_char, dst: c_int, to: *const c_char) -> c_int;
    fn unlinkat(fd: c_int, path: *const c_char, flags: c_int) -> c_int;
    fn fdopendir(fd: c_int) -> *mut c_void;
    fn closedir(dir: *mut c_void) -> c_int;
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86_64"),
        link_name = "readdir$INODE64"
    )]
    fn readdir(dir: *mut c_void) -> *const c_void;
    fn close(fd: c_int) -> c_int;
}

#[derive(Debug)]
struct LeafInfo {
    mode: u32,
}

impl LeafInfo {
    fn require_regular(&self) -> Result<()> {
        match self.mode & 0o170000 {
            0o100000 => Ok(()),
            0o040000 => Err(error(IsDirectory, "expected regular file, found directory")),
            0o120000 => Err(error(SymlinkEscape, "symlink in capability path")),
            _ => Err(error(Unsupported, "only regular files support byte I/O")),
        }
    }
}

fn components(rel: &str, allow_dot: bool) -> Result<Vec<CString>> {
    if allow_dot && rel == "." {
        return Ok(Vec::new());
    }
    if rel.is_empty()
        || rel
            .split('/')
            .any(|s| s.is_empty() || s == ".." || s == "." || s.contains('\0'))
    {
        return Err(error(
            InvalidPath,
            "expected a nonempty relative path without dot or empty components",
        ));
    }
    rel.split('/')
        .map(|s| CString::new(s).map_err(|_| error(InvalidPath, "NUL in path")))
        .collect()
}

#[derive(Debug)]
struct Root {
    file: File,
    dev: u64,
    // Diagnostic label only; never used to resolve a descendant.
    _label: PathBuf,
}

impl Root {
    fn open(path: &Path) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECTORY | O_CLOEXEC)
            .open(path)
            .map_err(io_error)?;
        let dev = file.metadata().map_err(io_error)?.dev();
        let label = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let root = Self {
            file,
            dev,
            _label: label,
        };
        // Probe availability even if the caller never performs a descendant op.
        #[cfg(target_os = "linux")]
        root.directory(&[])?;
        Ok(root)
    }

    fn checked_metadata(&self, file: &File) -> Result<Metadata> {
        let m = file.metadata().map_err(io_error)?;
        check_same_device(self.dev, m.dev())?;
        Ok(m)
    }

    fn directory(&self, parts: &[CString]) -> Result<File> {
        #[cfg(target_os = "linux")]
        {
            // Resolve the entire directory prefix in a single kernel operation.
            let joined = CString::new(
                parts
                    .iter()
                    .map(|s| s.to_str().expect("validated UTF-8"))
                    .collect::<Vec<_>>()
                    .join("/"),
            )
            .expect("validated components");
            let path = if parts.is_empty() {
                c"."
            } else {
                joined.as_c_str()
            };
            let dir = open_relative(self.file.as_raw_fd(), path, O_DIRECTORY, 0)?;
            self.checked_metadata(&dir)?;
            Ok(dir)
        }
        #[cfg(target_os = "macos")]
        {
            // A new descriptor (not dup) also gives list_dir an independent offset.
            let mut dir = open_relative(self.file.as_raw_fd(), c".", O_DIRECTORY, 0)?;
            for seg in parts {
                let info = leaf_info(dir.as_raw_fd(), seg, self.dev)?;
                if info.mode & 0o170000 != 0o040000 {
                    return Err(error(NotDirectory, "non-directory path component"));
                }
                let next = open_relative(dir.as_raw_fd(), seg, O_DIRECTORY, 0)?;
                self.checked_metadata(&next)?;
                dir = next;
            }
            Ok(dir)
        }
    }

    fn parent(&self, rel: &str) -> Result<(File, CString)> {
        let mut parts = components(rel, false)?;
        let leaf = parts.pop().expect("validated nonempty path");
        Ok((self.directory(&parts)?, leaf))
    }

    fn open_regular(&self, rel: &str) -> Result<(File, Metadata)> {
        let (parent, leaf) = self.parent(rel)?;
        leaf_info(parent.as_raw_fd(), &leaf, self.dev)?.require_regular()?;
        let file = open_relative(parent.as_raw_fd(), &leaf, O_NONBLOCK, 0)?;
        let metadata = self.checked_metadata(&file)?;
        LeafInfo { mode: metadata.mode() }.require_regular()?;
        Ok((file, metadata))
    }

    fn read_bytes(&self, rel: &str) -> Result<Vec<u8>> {
        let (mut f, _) = self.open_regular(rel)?;
        let mut data = Vec::new();
        f.read_to_end(&mut data).map_err(io_error)?;
        Ok(data)
    }

    fn read_range(&self, rel: &str, offset: i64, len: i64) -> Result<Vec<u8>> {
        let bad_range = || error(InvalidRange, "byte range is outside the file");
        let end = offset.checked_add(len).filter(|_| offset >= 0 && len >= 0).ok_or_else(bad_range)?;
        let (file, metadata) = self.open_regular(rel)?;
        if end as u64 > metadata.len() {
            return Err(bad_range());
        }
        let len = usize::try_from(len).map_err(|_| bad_range())?;
        let mut data = Vec::new();
        data.try_reserve_exact(len).map_err(|_| error(Other(12), "cannot allocate byte range"))?;
        data.resize(len, 0);
        file.read_exact_at(&mut data, offset as u64).map_err(io_error)?;
        Ok(data)
    }

    fn read_text(&self, rel: &str) -> Result<String> {
        String::from_utf8(self.read_bytes(rel)?).map_err(|e| error(InvalidUtf8, e.to_string()))
    }

    fn list_dir(&self, rel: &str) -> Result<Vec<String>> {
        let file = self.directory(&components(rel, true)?)?;
        let fd = file.into_raw_fd();
        let raw = unsafe { fdopendir(fd) };
        if raw.is_null() {
            let err = last_error();
            unsafe {
                close(fd);
            }
            return Err(err);
        }
        struct Dir(*mut c_void);
        impl Drop for Dir {
            fn drop(&mut self) {
                unsafe {
                    closedir(self.0);
                }
            }
        }
        let dir = Dir(raw);
        let mut names = Vec::new();
        loop {
            // POSIX requires clearing errno to distinguish EOF from failure.
            unsafe {
                *errno() = 0;
            }
            let entry = unsafe { readdir(dir.0) };
            if entry.is_null() {
                if unsafe { *errno() } != 0 {
                    return Err(last_error());
                }
                break;
            }
            let name = unsafe { CStr::from_ptr(entry.cast::<c_char>().add(NAME_OFFSET)) };
            if name != c"." && name != c".." {
                names.push(
                    name.to_str()
                        .map_err(|e| error(Other(0), e.to_string()))?
                        .to_owned(),
                );
            }
        }
        names.sort();
        Ok(names)
    }

    fn exists(&self, rel: &str) -> Result<bool> {
        let r = self
            .parent(rel)
            .and_then(|(parent, leaf)| leaf_info(parent.as_raw_fd(), &leaf, self.dev));
        match r {
            Ok(_) => Ok(true),
            Err(e) if e.kind == NotFound => Ok(false),
            Err(e) => Err(e),
        }
    }
}

/// Read-only access to a directory object. File owns and closes the descriptor.
#[derive(Debug)]
pub struct ReadDir(Root);

/// Read/write access to a directory object. Hard-link creation is not exposed.
#[derive(Debug)]
pub struct WriteDir(Root);

macro_rules! read_operations {
    ($ty:ident) => {
        impl $ty {
            pub fn open(path: &Path) -> Result<Self> {
                Root::open(path).map(Self)
            }
            pub fn read_bytes(&self, rel: &str) -> Result<Vec<u8>> {
                self.0.read_bytes(rel)
            }
            pub fn read_text(&self, rel: &str) -> Result<String> {
                self.0.read_text(rel)
            }
            pub fn list_dir(&self, rel: &str) -> Result<Vec<String>> {
                self.0.list_dir(rel)
            }
            pub fn exists(&self, rel: &str) -> Result<bool> {
                self.0.exists(rel)
            }
        }
    };
}
read_operations!(ReadDir);
read_operations!(WriteDir);

impl ReadDir {
    pub fn read_range(&self, rel: &str, offset: i64, len: i64) -> Result<Vec<u8>> {
        self.0.read_range(rel, offset, len)
    }
}

fn syscall_result(status: c_int) -> Result<()> {
    if status < 0 {
        Err(last_error())
    } else {
        Ok(())
    }
}

impl WriteDir {
    pub fn write_text(&self, rel: &str, text: &str) -> Result<()> {
        self.write_bytes(rel, text.as_bytes())
    }

    pub fn write_bytes(&self, rel: &str, bytes: &[u8]) -> Result<()> {
        let (parent, leaf) = self.0.parent(rel)?;
        let fd = parent.as_raw_fd();
        match leaf_info(fd, &leaf, self.0.dev) {
            Ok(info) => info.require_regular()?,
            Err(e) if e.kind == NotFound => (),
            Err(e) => return Err(e),
        }
        // Delay truncation until the actual opened object passes the device
        // and regular-file checks. Nonblocking avoids waiting on special files.
        let mut file = open_relative(fd, &leaf, 1 | O_CREAT | O_NONBLOCK, 0o666)?;
        LeafInfo {
            mode: self.0.checked_metadata(&file)?.mode(),
        }
        .require_regular()?;
        file.set_len(0).map_err(io_error)?;
        file.write_all(bytes).map_err(io_error)
    }

    pub fn create_dir(&self, rel: &str) -> Result<()> {
        let (parent, leaf) = self.0.parent(rel)?;
        let fd = parent.as_raw_fd();
        match leaf_info(fd, &leaf, self.0.dev) {
            Ok(_) => return Err(error(AlreadyExists, "directory entry already exists")),
            Err(e) if e.kind == NotFound => (),
            Err(e) => return Err(e),
        }
        syscall_result(unsafe { mkdirat(fd, leaf.as_ptr(), 0o777) })
    }

    pub fn rename(&self, from: &str, to: &str) -> Result<()> {
        let (src, from) = self.0.parent(from)?;
        let (dst, to) = self.0.parent(to)?;
        leaf_info(src.as_raw_fd(), &from, self.0.dev)?;
        match leaf_info(dst.as_raw_fd(), &to, self.0.dev) {
            Ok(_) => (),
            Err(e) if e.kind == NotFound => (),
            Err(e) => return Err(e),
        }
        syscall_result(unsafe {
            renameat(src.as_raw_fd(), from.as_ptr(), dst.as_raw_fd(), to.as_ptr())
        })
    }

    fn remove(&self, rel: &str, dir: bool) -> Result<()> {
        let (parent, leaf) = self.0.parent(rel)?;
        let fd = parent.as_raw_fd();
        leaf_info(fd, &leaf, self.0.dev)?;
        syscall_result(unsafe { unlinkat(fd, leaf.as_ptr(), if dir { AT_REMOVEDIR } else { 0 }) })
    }

    pub fn remove_file(&self, rel: &str) -> Result<()> {
        self.remove(rel, false)
    }
    pub fn remove_dir(&self, rel: &str) -> Result<()> {
        self.remove(rel, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct Fixture(PathBuf);

    impl Fixture {
        fn new() -> Self {
            loop {
                let p = std::env::temp_dir().join(format!(
                    "ker-os-fs-{}-{}",
                    std::process::id(),
                    COUNTER.fetch_add(1, Ordering::Relaxed)
                ));
                match fs::create_dir(&p) {
                    Ok(()) => return Self(p),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("create fixture: {e}"),
                }
            }
        }

        fn root(&self) -> PathBuf {
            let p = self.0.join("root");
            fs::create_dir_all(&p).unwrap();
            p
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// The pre-5.6 fallback (taken only when `openat2` is `ENOSYS`) keeps
    /// `openat2`'s guarantees: no symlink followed, nothing above the
    /// directory descriptor.
    #[cfg(target_os = "linux")]
    #[test]
    fn pre_openat2_walk_refuses_symlinks_and_parents() {
        let f = Fixture::new();
        let root = f.root();
        fs::create_dir_all(root.join("a/b")).unwrap();
        fs::write(root.join("a/b/f.txt"), "x").unwrap();
        fs::write(f.0.join("secret"), "s").unwrap();
        symlink(&f.0, root.join("a/up")).unwrap();
        symlink("b/f.txt", root.join("a/link.txt")).unwrap();
        symlink("/proc/self/root", root.join("magic")).unwrap();
        let dir = File::open(&root).unwrap();
        let fd = dir.as_raw_fd();
        let mut s = String::new();
        platform::open_walk(fd, c"a/b/f.txt", 0, 0).unwrap().read_to_string(&mut s).unwrap();
        assert_eq!(s, "x");
        assert!(platform::open_walk(fd, c".", O_DIRECTORY, 0).is_ok());
        for (path, flags) in [(c"a/up/secret", 0), (c"a/up", O_DIRECTORY), (c"a/link.txt", 0), (c"magic/etc/passwd", 0)] {
            let kind = platform::open_walk(fd, path, flags, 0).unwrap_err().kind;
            assert!(matches!(kind, SymlinkEscape | NotDirectory), "{path:?}: {kind:?}");
        }
        for path in [c"../root/a/b/f.txt", c"a/../../secret", c"/etc/passwd", c"a//b/f.txt"] {
            assert_eq!(platform::open_walk(fd, path, 0, 0).unwrap_err().kind, InvalidPath, "{path:?}");
        }
    }

    #[test]
    fn nested_operations() {
        let f = Fixture::new();
        let root = f.root();
        let w = WriteDir::open(&root).unwrap();
        w.create_dir("one").unwrap();
        w.create_dir("one/two").unwrap();
        w.write_text("one/two/z.txt", "long text").unwrap();
        w.write_text("one/two/z.txt", "short").unwrap();
        w.write_bytes("one/two/a.bin", &[0, 255]).unwrap();
        let r = ReadDir::open(&root).unwrap();
        assert_eq!(r.read_text("one/two/z.txt").unwrap(), "short");
        assert_eq!(r.read_bytes("one/two/a.bin").unwrap(), [0, 255]);
        assert_eq!(r.list_dir(".").unwrap(), ["one"]);
        for _ in 0..3 {
            assert_eq!(r.list_dir("one/two").unwrap(), ["a.bin", "z.txt"]);
        }
        assert!(r.exists("one/two").unwrap());
        assert!(!r.exists("one/missing/leaf").unwrap());
        assert_eq!(
            r.read_bytes("one").unwrap_err().kind,
            OsFsErrorKind::IsDirectory
        );
        assert_eq!(
            w.write_text("one", "x").unwrap_err().kind,
            OsFsErrorKind::IsDirectory
        );
        w.rename("one/two/z.txt", "one/z.txt").unwrap();
        assert!(!r.exists("one/two/z.txt").unwrap());
        assert_eq!(r.read_text("one/z.txt").unwrap(), "short");
        w.remove_file("one/z.txt").unwrap();
        w.remove_file("one/two/a.bin").unwrap();
        w.remove_dir("one/two").unwrap();
        w.remove_dir("one").unwrap();
        assert!(w.list_dir(".").unwrap().is_empty());
    }

    #[test]
    fn invalid_relative_paths() {
        let f = Fixture::new();
        let root = f.root();
        let w = WriteDir::open(&root).unwrap();
        for path in [
            "",
            ".",
            "../",
            "/etc/passwd",
            "a/../../etc/passwd",
            "a\0b",
            "a//b",
            "a/",
            "a/./b",
        ] {
            assert_eq!(
                w.read_bytes(path).unwrap_err().kind,
                OsFsErrorKind::InvalidPath,
                "{path:?}"
            );
            assert_eq!(
                w.write_text(path, "x").unwrap_err().kind,
                OsFsErrorKind::InvalidPath
            );
            assert_eq!(w.exists(path).unwrap_err().kind, OsFsErrorKind::InvalidPath);
            assert_eq!(
                w.create_dir(path).unwrap_err().kind,
                OsFsErrorKind::InvalidPath
            );
            assert_eq!(
                w.remove_file(path).unwrap_err().kind,
                OsFsErrorKind::InvalidPath
            );
            assert_eq!(
                w.remove_dir(path).unwrap_err().kind,
                OsFsErrorKind::InvalidPath
            );
            if path != "." {
                assert_eq!(
                    w.list_dir(path).unwrap_err().kind,
                    OsFsErrorKind::InvalidPath
                );
            }
        }
        w.write_text("valid", "ok").unwrap();
        assert_eq!(
            w.rename("valid", "../bad").unwrap_err().kind,
            OsFsErrorKind::InvalidPath
        );
        assert_eq!(
            w.rename("../bad", "valid").unwrap_err().kind,
            OsFsErrorKind::InvalidPath
        );
        assert_eq!(w.read_text("valid").unwrap(), "ok");
    }

    #[test]
    fn fixed_symlinks_are_rejected() {
        let f = Fixture::new();
        let root = f.root();
        let w = WriteDir::open(&root).unwrap();
        w.create_dir("dir").unwrap();
        w.write_text("dir/normal", "inside").unwrap();
        let external = f.0.join("external-fixture");
        fs::create_dir(&external).unwrap();
        fs::write(external.join("sentinel"), "unchanged").unwrap();
        symlink(external.join("sentinel"), root.join("dir/leaf")).unwrap();
        symlink(&external, root.join("dir/linked-dir")).unwrap();
        symlink(external.join("missing"), root.join("dir/dangling")).unwrap();
        for path in ["dir/leaf", "dir/linked-dir/sentinel", "dir/dangling"] {
            assert_eq!(
                w.read_text(path).unwrap_err().kind,
                OsFsErrorKind::SymlinkEscape
            );
            assert_eq!(
                w.write_text(path, "replacement").unwrap_err().kind,
                OsFsErrorKind::SymlinkEscape
            );
            assert_eq!(
                w.exists(path).unwrap_err().kind,
                OsFsErrorKind::SymlinkEscape
            );
            assert_eq!(
                w.rename(path, "dir/other").unwrap_err().kind,
                OsFsErrorKind::SymlinkEscape
            );
            assert_eq!(
                w.rename("dir/normal", path).unwrap_err().kind,
                OsFsErrorKind::SymlinkEscape
            );
            assert_eq!(
                w.remove_file(path).unwrap_err().kind,
                OsFsErrorKind::SymlinkEscape
            );
        }
        assert_eq!(
            w.list_dir("dir/linked-dir").unwrap_err().kind,
            OsFsErrorKind::SymlinkEscape
        );
        assert_eq!(
            w.create_dir("dir/linked-dir/new").unwrap_err().kind,
            OsFsErrorKind::SymlinkEscape
        );
        assert_eq!(
            w.remove_dir("dir/linked-dir").unwrap_err().kind,
            OsFsErrorKind::SymlinkEscape
        );
        assert_eq!(
            fs::read_to_string(external.join("sentinel")).unwrap(),
            "unchanged"
        );
        assert_eq!(fs::read_dir(external).unwrap().count(), 1);
        assert_eq!(w.read_text("dir/normal").unwrap(), "inside");
    }

    #[test]
    fn device_validation() {
        assert!(check_same_device(7, 7).is_ok());
        assert_eq!(
            check_same_device(7, 8).unwrap_err().kind,
            OsFsErrorKind::MountCrossing
        );
    }

    #[test]
    fn shared_handle_concurrent_operations() {
        let f = Fixture::new();
        let root = f.root();
        let w = WriteDir::open(&root).unwrap();
        std::thread::scope(|scope| {
            for worker in 0..5 {
                let w = &w;
                scope.spawn(move || {
                    let sub = format!("worker-{worker}");
                    w.create_dir(&sub).unwrap();
                    for n in 0..100 {
                        let a = format!("{sub}/a");
                        let b = format!("{sub}/b");
                        w.write_text(&a, &n.to_string()).unwrap();
                        assert_eq!(w.read_text(&a).unwrap(), n.to_string());
                        w.rename(&a, &b).unwrap();
                        assert_eq!(w.list_dir(&sub).unwrap(), ["b"]);
                        w.remove_file(&b).unwrap();
                    }
                    w.remove_dir(&sub).unwrap();
                });
            }
        });
        assert!(w.list_dir(".").unwrap().is_empty());
    }

    #[test]
    fn concurrent_symlink_swap_race_never_escapes() {
        let f = Fixture::new();
        let root = f.root();
        let external = f.0.join("outside-race");
        fs::create_dir(&external).unwrap();
        let secret = external.join("secret.txt");
        fs::write(&secret, "TOP-SECRET-OUTSIDE").unwrap();

        let sub_path = root.join("sub");
        let tmp_link = f.0.join("tmp-link");
        let tmp_real = f.0.join("tmp-real");
        fs::create_dir(&sub_path).unwrap();
        fs::write(sub_path.join("inside.txt"), "safe-inside").unwrap();

        let w = WriteDir::open(&root).unwrap();
        let done = std::sync::atomic::AtomicBool::new(false);
        struct StopOnDrop<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for StopOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }

        std::thread::scope(|scope| {
            let _stop = StopOnDrop(&done);
            let done_ref = &done;
            let root_ref = &root;
            let ext_ref = &external;
            let tmp_link_ref = &tmp_link;
            let tmp_real_ref = &tmp_real;
            scope.spawn(move || {
                let sub = root_ref.join("sub");
                while !done_ref.load(Ordering::Relaxed) {
                    // Rapidly swap `root/sub` between a real subdir and a symlink to `external`.
                    let _ = fs::remove_file(tmp_link_ref);
                    if symlink(ext_ref, tmp_link_ref).is_ok() {
                        let _ = fs::rename(&sub, tmp_real_ref);
                        let _ = fs::rename(tmp_link_ref, &sub);
                    }
                    std::thread::yield_now();
                    let _ = fs::remove_file(&sub);
                    let _ = fs::rename(tmp_real_ref, &sub);
                    std::thread::yield_now();
                }
                let _ = fs::remove_file(&sub);
                let _ = fs::rename(tmp_real_ref, &sub);
                let _ = fs::remove_file(tmp_link_ref);
            });

            for i in 0..500 {
                if let Ok(text) = w.read_text("sub/secret.txt") {
                    assert_ne!(text, "TOP-SECRET-OUTSIDE", "escaped and read outside secret!");
                }
                let _ = w.write_text("sub/probe.txt", &format!("inside-{i}"));
                let _ = w.create_dir("sub/inner-dir");
                let _ = w.rename("sub/probe.txt", "sub/renamed.txt");
                let _ = w.remove_file("sub/secret.txt");
                let _ = w.remove_file("sub/renamed.txt");
                let _ = w.remove_dir("sub/inner-dir");
            }
        });

        assert_eq!(fs::read_to_string(&secret).unwrap(), "TOP-SECRET-OUTSIDE");
        let outside_entries: Vec<String> = fs::read_dir(&external)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(outside_entries, vec!["secret.txt".to_string()]);
    }
}
