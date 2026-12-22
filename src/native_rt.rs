//! `libkerrt.a`: the runtime ABI v2 (`runtime/runtime_v2.{h,c}`) built once
//! per compiler configuration and cached per user.
//!
//! The runtime sources are embedded in the `ker` binary with `include_str!`,
//! so an installed `ker` builds native code from any directory without the
//! source tree. [`ensure_libkerrt`] returns a static archive plus the
//! directory holding `runtime_v2.h`; generated C11 units compile with
//! `-I <include_dir>` and link `<archive_path>` (plus [`link_args`]).
//!
//! Cache entries live at `<cache root>/rt/<key>/`, where `<key>` is a
//! SHA-256 over the embedded header and source, the compiler argv and its
//! `--version` output, the optimization level and the sanitize/PIC switches.
//! An entry is built in a private staging directory and published with one
//! atomic directory `rename`, so concurrent builders (parallel `cargo test`
//! threads, two `ker build`s) never observe a partially written archive; a
//! losing racer discards its staging copy and uses the winner's entry.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::sha256::{to_hex, Sha256};

/// The runtime ABI v2 header, embedded at build time.
pub const RUNTIME_V2_H: &str = include_str!("../runtime/runtime_v2.h");
/// The runtime ABI v2 implementation, embedded at build time.
pub const RUNTIME_V2_C: &str = include_str!("../runtime/runtime_v2.c");

/// The rounding helpers the tensor units and the device plug-ins share.
const RT_ROUND_H: &str = include_str!("../runtime/rt_round.h");

/// The v0.6 runtime translation units archived next to `runtime_v2.c` in
/// `libkerrt.a` (header name, header, source name, source): production
/// collections (Wave 6-1B), the multi-core / structured-concurrency
/// runtime, the RCU `Shared` cell and the `Net` reactor (Wave 6-1A).
pub const RUNTIME_V6_UNITS: &[(&str, &str, &str, &str)] = &[
    ("rt_collections.h", include_str!("../runtime/rt_collections.h"), "rt_collections.c", include_str!("../runtime/rt_collections.c")),
    ("rt_net.h", include_str!("../runtime/rt_net.h"), "rt_net.c", include_str!("../runtime/rt_net.c")),
    ("rt_async.h", include_str!("../runtime/rt_async.h"), "rt_async.c", include_str!("../runtime/rt_async.c")),
    ("rt_rcu.h", include_str!("../runtime/rt_rcu.h"), "rt_rcu.c", include_str!("../runtime/rt_rcu.c")),
    ("rt_tensor.h", include_str!("../runtime/rt_tensor.h"), "rt_tensor.c", include_str!("../runtime/rt_tensor.c")),
    ("rt_tensor_glue.h", include_str!("../runtime/rt_tensor_glue.h"), "rt_tensor_glue.c", include_str!("../runtime/rt_tensor_glue.c")),
    // v1.2 Wave 3: the foreign-handle table behind `extern "C"`.
    ("rt_ffi.h", include_str!("../runtime/rt_ffi.h"), "rt_ffi.c", include_str!("../runtime/rt_ffi.c")),
];

/// Bumped whenever the cache layout or the build recipe below changes.
const CACHE_FORMAT: &str = "ker-libkerrt-cache-v2";

/// How to build `libkerrt.a`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtBuildOpts {
    /// C compiler argv prefix (program plus fixed leading arguments, e.g.
    /// `["ccache", "clang"]`). Never passed through a shell.
    pub cc: Vec<String>,
    /// C optimization level (0–3).
    pub opt_level: u8,
    /// Build with `-fsanitize=address,undefined`.
    pub sanitize: bool,
    /// Build position-independent code (required for `--shared`).
    pub pic: bool,
    /// v0.8 `[numerical] backend`: compiles the runtime's CBLAS dispatch in
    /// (`-DKT_USE_ACCELERATE` / `-DKT_USE_OPENBLAS`) and links its library.
    pub numerical: crate::pkg::manifest::NumericalBackend,
}

impl Default for RtBuildOpts {
    /// `$CC` (split on whitespace) or `cc`, `-O2`, no sanitizers, no PIC.
    fn default() -> Self {
        let cc = std::env::var("CC")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.split_ascii_whitespace().map(str::to_owned).collect())
            .unwrap_or_else(|| vec!["cc".to_owned()]);
        RtBuildOpts {
            cc,
            opt_level: 2,
            sanitize: false,
            pic: false,
            numerical: crate::pkg::manifest::NumericalBackend::Reference,
        }
    }
}

/// The C compiler argv the crate's own unit tests use: `$CC` (a path to an
/// existing file as is, else split on whitespace), otherwise the first of
/// `cc`, `clang`, `gcc` that runs, so `cargo test --lib` also passes on a
/// GCC-only Linux machine.
#[cfg(test)]
pub(crate) fn test_cc_argv() -> Vec<String> {
    if let Ok(spec) = std::env::var("CC") {
        let spec = spec.trim();
        if Path::new(spec).is_file() {
            return vec![spec.to_owned()];
        }
        let parts: Vec<String> = spec.split_ascii_whitespace().map(str::to_owned).collect();
        if !parts.is_empty() {
            return parts;
        }
    }
    for cand in ["cc", "clang", "gcc"] {
        if Command::new(cand).arg("--version").output().is_ok_and(|o| o.status.success()) {
            return vec![cand.to_owned()];
        }
    }
    vec!["cc".to_owned()]
}

/// [`test_cc_argv`] as a ready [`Command`].
#[cfg(test)]
pub(crate) fn test_cc_command() -> Command {
    let argv = test_cc_argv();
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..]);
    cmd
}

/// A ready-to-link runtime build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtArtifact {
    /// `…/libkerrt.a`.
    pub archive_path: PathBuf,
    /// Directory containing `runtime_v2.h` (pass as `-I`).
    pub include_dir: PathBuf,
    /// Hex content key of this build configuration.
    pub key: String,
    /// `true` when this call compiled the runtime, `false` on a cache hit.
    pub built: bool,
}

/// C compiler flags used for the runtime and for generated units linked
/// against it (they must agree on sanitizer instrumentation and PIC).
pub fn compile_flags(opts: &RtBuildOpts) -> Vec<String> {
    let mut flags: Vec<String> = vec![
        "-std=c11".into(),
        format!("-O{}", opts.opt_level),
        "-fstrict-aliasing".into(),
        "-Wall".into(),
        "-Wextra".into(),
        "-Werror".into(),
    ];
    if opts.pic {
        flags.push("-fPIC".into());
    }
    if opts.sanitize {
        flags.extend(sanitize_flags());
    }
    flags.extend(opts.numerical.cflags());
    flags
}

/// Extra arguments needed when linking a program or shared library that
/// contains `libkerrt.a` built with `opts`.
pub fn link_args(opts: &RtBuildOpts) -> Vec<String> {
    let mut args = Vec::new();
    if opts.sanitize {
        args.extend(sanitize_flags());
    }
    // v0.6: the archive holds the multi-core pool, isolates and the RCU
    // cell (pthreads) on every platform.
    args.push("-pthread".into());
    if !cfg!(target_os = "macos") {
        args.push("-lm".into());
    }
    args.extend(opts.numerical.link_args());
    args
}

fn sanitize_flags() -> Vec<String> {
    vec![
        "-fsanitize=address,undefined".into(),
        "-fno-omit-frame-pointer".into(),
        "-g".into(),
    ]
}

/// Build (or reuse) `libkerrt.a` in the per-user cache root (see
/// [`default_cache_root`]).
pub fn ensure_libkerrt(opts: &RtBuildOpts) -> Result<RtArtifact, String> {
    ensure_libkerrt_in(&default_cache_root(), opts)
}

/// The per-user cache root: `$KER_CACHE_DIR`, else `$XDG_CACHE_HOME/ker`,
/// else `~/Library/Caches/ker` (macOS) or `~/.cache/ker`, else
/// `<temp dir>/ker-cache`.
pub fn default_cache_root() -> PathBuf {
    let env_dir = |name: &str| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    if let Some(p) = env_dir("KER_CACHE_DIR") {
        return p;
    }
    if let Some(p) = env_dir("XDG_CACHE_HOME") {
        return p.join("ker");
    }
    if let Some(home) = env_dir("HOME") {
        return if cfg!(target_os = "macos") {
            home.join("Library").join("Caches").join("ker")
        } else {
            home.join(".cache").join("ker")
        };
    }
    std::env::temp_dir().join("ker-cache")
}

/// [`ensure_libkerrt`] against an explicit cache root.
pub fn ensure_libkerrt_in(cache_root: &Path, opts: &RtBuildOpts) -> Result<RtArtifact, String> {
    ensure_with_version(cache_root, opts).map(|(rt, _)| rt)
}

/// The driver needs the same compiler identification used to key the archive.
pub(crate) fn ensure_with_version(cache_root: &Path, opts: &RtBuildOpts) -> Result<(RtArtifact, String), String> {
    if opts.cc.is_empty() || opts.cc[0].trim().is_empty() {
        return Err("libkerrt: empty C compiler command".into());
    }
    if opts.opt_level > 3 {
        return Err(format!(
            "libkerrt: optimization level must be 0–3, got {}",
            opts.opt_level
        ));
    }
    let version = cc_version(&opts.cc)?;
    let rt = ensure_cached(cache_root, opts, cache_key(opts, &version))?;
    Ok((rt, version))
}

fn ensure_cached(cache_root: &Path, opts: &RtBuildOpts, key: String) -> Result<RtArtifact, String> {
    let rt_root = cache_root.join("rt");
    create_private_dir_all(&rt_root)?;
    let entry = rt_root.join(&key);

    if entry_is_valid(&entry) {
        return Ok(artifact(&entry, key, false));
    }

    // Build into a private staging directory, then publish atomically.
    let staging = unique_staging_dir(&rt_root, &key)?;
    let _cleanup = RemoveOnDrop(staging.clone());
    build_into(&staging, opts)?;
    fs::write(staging.join("KEY"), format!("{key}\n"))
        .map_err(|e| format!("libkerrt: writing cache stamp: {e}"))?;

    match fs::rename(&staging, &entry) {
        Ok(()) => Ok(artifact(&entry, key, true)),
        Err(_) if entry_is_valid(&entry) => {
            // Another builder published the same key first; theirs is equivalent.
            Ok(artifact(&entry, key, true))
        }
        Err(first) => {
            // A stale or corrupt entry is in the way: move it aside, then retry.
            if entry.exists() {
                let stale = unique_staging_dir(&rt_root, &format!("{key}-stale"))?;
                let _stale_cleanup = RemoveOnDrop(stale.clone());
                let target = stale.join("old");
                fs::rename(&entry, &target).map_err(|e| {
                    format!("libkerrt: cannot replace corrupt cache entry {}: {e}", entry.display())
                })?;
            }
            match fs::rename(&staging, &entry) {
                Ok(()) => Ok(artifact(&entry, key, true)),
                Err(_) if entry_is_valid(&entry) => Ok(artifact(&entry, key, true)),
                Err(e) => Err(format!(
                    "libkerrt: publishing cache entry {}: {e} (first attempt: {first})",
                    entry.display()
                )),
            }
        }
    }
}

fn artifact(entry: &Path, key: String, built: bool) -> RtArtifact {
    RtArtifact {
        archive_path: entry.join("libkerrt.a"),
        include_dir: entry.to_path_buf(),
        key,
        built,
    }
}

/// An entry is usable when its archive exists and its header and stamp match
/// the embedded runtime (guards against truncated or foreign directories).
fn entry_is_valid(entry: &Path) -> bool {
    let key = match entry.file_name().and_then(|n| n.to_str()) {
        Some(k) => k,
        None => return false,
    };
    let archive_ok = fs::metadata(entry.join("libkerrt.a"))
        .map(|m| m.is_file() && m.len() > 0)
        .unwrap_or(false);
    archive_ok
        && fs::read_to_string(entry.join("KEY")).ok().as_deref().map(str::trim) == Some(key)
        && fs::read_to_string(entry.join("runtime_v2.h")).ok().as_deref() == Some(RUNTIME_V2_H)
        && fs::read_to_string(entry.join("rt_round.h")).ok().as_deref() == Some(RT_ROUND_H)
        && RUNTIME_V6_UNITS
            .iter()
            .all(|(hn, h, _, _)| fs::read_to_string(entry.join(hn)).ok().as_deref() == Some(*h))
}

fn cache_key(opts: &RtBuildOpts, cc_version: &str) -> String {
    let mut h = Sha256::new();
    let mut part = |bytes: &[u8]| {
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    };
    part(CACHE_FORMAT.as_bytes());
    part(RUNTIME_V2_H.as_bytes());
    part(RUNTIME_V2_C.as_bytes());
    part(RT_ROUND_H.as_bytes());
    for (hn, h, cn, c) in RUNTIME_V6_UNITS {
        part(hn.as_bytes());
        part(h.as_bytes());
        part(cn.as_bytes());
        part(c.as_bytes());
    }
    part(opts.cc.join("\0").as_bytes());
    part(cc_version.as_bytes());
    part(&[opts.opt_level, opts.sanitize as u8, opts.pic as u8, opts.numerical as u8]);
    to_hex(&h.finalize())
}

fn cc_version(cc: &[String]) -> Result<String, String> {
    let out = Command::new(&cc[0])
        .args(&cc[1..])
        .arg("--version")
        .output()
        .map_err(|e| format!("libkerrt: cannot run C compiler `{}`: {e}", cc.join(" ")))?;
    if !out.status.success() {
        return Err(format!(
            "libkerrt: `{} --version` failed: {}",
            cc.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn build_into(dir: &Path, opts: &RtBuildOpts) -> Result<(), String> {
    let io = |what: &str, e: std::io::Error| format!("libkerrt: {what}: {e}");
    fs::write(dir.join("runtime_v2.h"), RUNTIME_V2_H).map_err(|e| io("writing runtime_v2.h", e))?;
    fs::write(dir.join("rt_round.h"), RT_ROUND_H).map_err(|e| io("writing rt_round.h", e))?;
    let mut units: Vec<(&str, &str)> = vec![("runtime_v2.c", RUNTIME_V2_C)];
    for (hn, h, cn, c) in RUNTIME_V6_UNITS {
        fs::write(dir.join(hn), h).map_err(|e| io(&format!("writing {hn}"), e))?;
        units.push((cn, c));
    }
    let mut objs = Vec::new();
    let compile = |(name, text): (&str, &str)| -> Result<PathBuf, String> {
        let src = dir.join(name);
        fs::write(&src, text).map_err(|e| io(&format!("writing {name}"), e))?;
        let obj = dir.join(name.replace(".c", ".o"));
        let cc = Command::new(&opts.cc[0])
            .args(&opts.cc[1..])
            .arg("-c")
            .args(compile_flags(opts))
            .arg("-pthread")
            .arg("-I")
            .arg(dir)
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .output()
            .map_err(|e| io(&format!("running `{}`", opts.cc.join(" ")), e))?;
        if !cc.status.success() {
            return Err(format!(
                "libkerrt: compiling {name} failed:\n{}{}",
                String::from_utf8_lossy(&cc.stdout),
                String::from_utf8_lossy(&cc.stderr)
            ));
        }
        Ok(obj)
    };
    // Units share only the headers written above. Bound the fan-out and
    // keep the archive and first reported error in source order. The
    // scope joins every compiler before the staging directory can go away.
    let jobs = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    for batch in units.chunks(jobs) {
        std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for &unit in batch {
                workers.push(std::thread::Builder::new().spawn_scoped(scope, move || compile(unit))
                    .map_err(|e| io("starting runtime compiler", e))?);
            }
            for worker in workers {
                objs.push(worker.join().map_err(|_| "runtime compiler thread panicked")??);
            }
            Ok::<_, String>(())
        })?;
    }

    let ar_prog = std::env::var("AR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "ar".into());
    let ar = Command::new(&ar_prog)
        .arg("rcs")
        .arg(dir.join("libkerrt.a"))
        .args(&objs)
        .output()
        .map_err(|e| io(&format!("running `{ar_prog}`"), e))?;
    if !ar.status.success() {
        return Err(format!(
            "libkerrt: `{ar_prog} rcs` failed:\n{}",
            String::from_utf8_lossy(&ar.stderr)
        ));
    }
    Ok(())
}

fn private_dir_builder() -> fs::DirBuilder {
    let mut b = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        b.mode(0o700);
    }
    b
}

fn create_private_dir_all(p: &Path) -> Result<(), String> {
    let mut b = private_dir_builder();
    b.recursive(true);
    b.create(p)
        .map_err(|e| format!("libkerrt: creating cache directory {}: {e}", p.display()))
}

fn unique_staging_dir(parent: &Path, tag: &str) -> Result<PathBuf, String> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    loop {
        let p = parent.join(format!(
            ".tmp-{tag}-{}-{}-{nanos}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match private_dir_builder().create(&p) {
            Ok(()) => return Ok(p),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!("libkerrt: creating staging dir {}: {e}", p.display()))
            }
        }
    }
}

struct RemoveOnDrop(PathBuf);
impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        // After a successful publish the staging path no longer exists.
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::c_emit_v2::{emit_c11, EmitMode};
    use crate::lir::*;
    use crate::mir::{DefPath, Literal, SpanId, Sym};
    use std::time::Instant;

    fn clang_opts(opt_level: u8, sanitize: bool, pic: bool) -> RtBuildOpts {
        RtBuildOpts {
            cc: test_cc_argv(),
            opt_level,
            sanitize,
            pic,
            numerical: crate::pkg::manifest::NumericalBackend::Reference,
        }
    }

    /// A fresh cache root per test so builds and hits are observable.
    fn test_root(name: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join("ker_native_rt_tests")
            .join(format!("{}_{}", std::process::id(), name));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test root");
        dir
    }

    fn sym(name: &str) -> Sym {
        Sym(
            "test@1".into(),
            vec!["Core".into()],
            DefPath {
                namespace: "value".into(),
                path: vec![name.into()],
                disambiguator: 0,
            },
        )
    }

    fn block(params: &[u32], insts: Vec<(Vec<V>, Op, SpanId)>, term: Term) -> Block {
        Block {
            params: params.iter().copied().map(V).collect(),
            insts,
            end: (term, SpanId(0)),
            cold: false,
        }
    }

    /// `add(a, b) = a + b` (checked, span 42) and `main() = add(40, 2)`.
    fn add_program() -> Lir {
        let i = Val::copy(Rep::I64);
        let add = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![i, i, i],
            blocks: vec![block(
                &[0, 1],
                vec![(vec![V(2)], Op::Pure(ADD_I64, vec![V(0), V(1)]), SpanId(42))],
                Term::Return(V(2)),
            )],
        };
        let main = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![i, i, i],
            blocks: vec![block(
                &[],
                vec![
                    (vec![V(0)], Op::Const(Literal::I64(40)), SpanId(0)),
                    (vec![V(1)], Op::Const(Literal::I64(2)), SpanId(0)),
                    (
                        vec![V(2)],
                        Op::Call(Target::Direct(sym("add")), vec![V(0), V(1)]),
                        SpanId(0),
                    ),
                ],
                Term::Return(V(2)),
            )],
        };
        let mut lir = Lir {
            sigs: vec![
                Signature::normal(vec![i, i], i),
                Signature::normal(vec![], i),
            ],
            ..Lir::default()
        };
        lir.funcs.insert(sym("add"), add);
        lir.funcs.insert(sym("main"), main);
        lir
    }

    fn run(cmd: &mut Command, what: &str) -> std::process::Output {
        let out = cmd.output().unwrap_or_else(|e| panic!("{what}: {e}"));
        assert!(
            out.status.success(),
            "{what} failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        out
    }

    #[test]
    fn builds_and_caches_exe_and_pic_asan_variants() {
        let root = test_root("variants");
        let plain = ensure_libkerrt_in(&root, &clang_opts(2, false, false)).expect("plain build");
        let pic_asan = ensure_libkerrt_in(&root, &clang_opts(1, true, true)).expect("pic+asan build");
        assert!(plain.built && pic_asan.built);
        assert_ne!(plain.key, pic_asan.key, "config must change the key");
        assert_ne!(plain.archive_path, pic_asan.archive_path);
        for a in [&plain, &pic_asan] {
            assert!(a.archive_path.is_file(), "{}", a.archive_path.display());
            assert_eq!(
                fs::read_to_string(a.include_dir.join("runtime_v2.h")).unwrap(),
                RUNTIME_V2_H
            );
            let listing = run(Command::new("ar").arg("t").arg(&a.archive_path), "ar t");
            assert!(String::from_utf8_lossy(&listing.stdout).contains("runtime_v2.o"));
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = fs::metadata(&a.include_dir).unwrap().permissions().mode();
                assert_eq!(mode & 0o077, 0, "cache entry must be private to the user");
            }
        }
        // No staging directories left behind.
        let leftovers: Vec<_> = fs::read_dir(root.join("rt"))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with(".tmp-"))
            .collect();
        assert!(leftovers.is_empty(), "staging dirs leaked: {leftovers:?}");
        assert!(ensure_libkerrt_in(&root, &clang_opts(4, false, false)).is_err());
        assert!(ensure_libkerrt_in(&root, &RtBuildOpts { cc: vec![], ..clang_opts(2, false, false) }).is_err());
    }

    #[test]
    fn cache_hit_skips_recompile_and_repairs_corruption() {
        let root = test_root("cache_hit");
        let opts = clang_opts(2, false, false);
        let first = ensure_libkerrt_in(&root, &opts).expect("first build");
        assert!(first.built);
        let mtime = fs::metadata(&first.archive_path).unwrap().modified().unwrap();

        let t = Instant::now();
        let second = ensure_libkerrt_in(&root, &opts).expect("cache hit");
        let elapsed = t.elapsed();
        assert!(!second.built, "second call must be a cache hit");
        assert_eq!(second.archive_path, first.archive_path);
        assert_eq!(fs::metadata(&second.archive_path).unwrap().modified().unwrap(), mtime);
        // Only `cc --version` runs on a hit; a runtime compile takes far longer.
        assert!(elapsed.as_secs_f64() < 1.0, "cache hit took {elapsed:?}");

        // A truncated archive is detected and rebuilt rather than linked.
        fs::write(&first.archive_path, b"").unwrap();
        let repaired = ensure_libkerrt_in(&root, &opts).expect("repair");
        assert!(repaired.built);
        assert!(fs::metadata(&repaired.archive_path).unwrap().len() > 0);
    }

    #[test]
    fn concurrent_builders_publish_one_complete_archive() {
        let root = test_root("concurrent");
        let opts = clang_opts(0, false, false);
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let (root, opts) = (root.clone(), opts.clone());
                std::thread::spawn(move || ensure_libkerrt_in(&root, &opts).expect("concurrent build"))
            })
            .collect();
        let results: Vec<RtArtifact> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(results.windows(2).all(|w| w[0].archive_path == w[1].archive_path));
        assert!(entry_is_valid(&results[0].include_dir));
        let leftovers = fs::read_dir(root.join("rt"))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with(".tmp-"))
            .count();
        assert_eq!(leftovers, 0);
    }

    #[test]
    fn c_emit_v2_exe_links_against_libkerrt_under_asan() {
        let root = test_root("link_exe");
        let opts = clang_opts(1, true, false);
        let rt = ensure_libkerrt_in(&root, &opts).expect("libkerrt");
        let c = emit_c11(&add_program(), &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit exe");
        let gen = root.join("gen.c");
        fs::write(&gen, c).unwrap();
        let bin = root.join("prog");
        run(
            Command::new(&opts.cc[0])
                .args(compile_flags(&opts))
                .arg("-I")
                .arg(&rt.include_dir)
                .arg(&gen)
                .arg(&rt.archive_path)
                .args(link_args(&opts))
                .arg("-o")
                .arg(&bin),
            "link exe against libkerrt.a",
        );
        let out = run(&mut Command::new(&bin), "run exe");
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "42");
    }

    #[test]
    fn c_emit_v2_shared_library_links_against_pic_libkerrt() {
        let root = test_root("link_shared");
        let opts = clang_opts(2, false, true);
        let rt = ensure_libkerrt_in(&root, &opts).expect("libkerrt pic");
        let c = emit_c11(&add_program(), &[sym("add")], EmitMode::Shared).expect("emit shared");
        let gen = root.join("shared.c");
        fs::write(&gen, c).unwrap();
        let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
        let lib = root.join(format!("libkeradd.{ext}"));
        run(
            Command::new(&opts.cc[0])
                .arg("-shared")
                .args(compile_flags(&opts))
                .arg("-I")
                .arg(&rt.include_dir)
                .arg(&gen)
                .arg(&rt.archive_path)
                .args(link_args(&opts))
                .arg("-o")
                .arg(&lib),
            "link shared library against libkerrt.a",
        );

        let driver = root.join("driver.c");
        fs::write(
            &driver,
            r#"
#define KER_RT_EMBEDDER_ONLY
#include "runtime_v2.h"
#include <stdio.h>
#include <string.h>
extern int32_t kt_export_add(KtCtx *ctx, int64_t a, int64_t b, int64_t *out);
int main(void) {
    KtCtx *a = kt_ctx_new(), *b = kt_ctx_new();
    if (!a || !b) return 10;
    int64_t out = 0;
    if (kt_export_add(a, 20, 22, &out) != K_OK || out != 42) return 11;
    if (kt_export_add(a, INT64_MAX, 1, &out) != K_TRAP) return 12;
    if (!kt_ctx_poisoned(a)) return 13;
    uint32_t code = 0, span = 0;
    const char *msg = NULL;
    if (kt_ctx_error(a, &code, &span, &msg) != 1 || span != 42) return 14;
    if (kt_ctx_poisoned(b) || kt_export_add(b, 100, 23, &out) != K_OK || out != 123) return 15;
    kt_ctx_free(a);
    kt_ctx_free(b);
    printf("SHARED_LIBKERRT_OK\n");
    return 0;
}
"#,
        )
        .unwrap();
        let bin = root.join("driver");
        run(
            Command::new(&opts.cc[0])
                .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"])
                .arg("-I")
                .arg(&rt.include_dir)
                .arg(&driver)
                .arg(&lib)
                .arg(format!("-Wl,-rpath,{}", root.display()))
                .arg("-o")
                .arg(&bin),
            "link driver against shared library",
        );
        let out = run(&mut Command::new(&bin), "run shared driver");
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "SHARED_LIBKERRT_OK");

        // `--emit-header` / `--emit-python` output must match the real runtime
        // ABI: the header coexists with `runtime_v2.h`, and the ctypes wrapper
        // drives the real library (not a mock).
        use crate::bindgen::{emit_c_header, emit_python_wrapper, AbiTy, ExportParam, ExportSig};
        let exports = vec![ExportSig {
            name: "add".into(),
            c_symbol: "kt_export_add".into(),
            params: vec![
                ExportParam { name: "a".into(), ty: AbiTy::I64 },
                ExportParam { name: "b".into(), ty: AbiTy::I64 },
            ],
            ret: AbiTy::I64,
            doc: Some("Checked addition.".into()),
        }];
        fs::write(root.join("keradd.h"), emit_c_header("keradd", "sha256:test", &exports)).unwrap();
        let lib_name = lib.file_name().unwrap().to_string_lossy().into_owned();
        fs::write(
            root.join("keradd.py"),
            emit_python_wrapper("keradd", &lib_name, "sha256:test", &exports),
        )
        .unwrap();
        let both = root.join("both_headers.c");
        fs::write(
            &both,
            "#define KER_RT_EMBEDDER_ONLY\n#include \"runtime_v2.h\"\n#include \"keradd.h\"\n\
             int main(void) { KtCtx *c = kt_ctx_new(); int64_t o = 0;\n\
             int32_t s = kt_export_add(c, 1, 2, &o); kt_ctx_free(c); return s == KT_STATUS_OK && o == 3 ? 0 : 1; }\n",
        )
        .unwrap();
        let both_bin = root.join("both_headers");
        run(
            Command::new(&opts.cc[0])
                .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-Wpedantic"])
                .arg("-I")
                .arg(&rt.include_dir)
                .arg("-I")
                .arg(&root)
                .arg(&both)
                .arg(&lib)
                .arg(format!("-Wl,-rpath,{}", root.display()))
                .arg("-o")
                .arg(&both_bin),
            "compile generated header alongside runtime_v2.h",
        );
        run(&mut Command::new(&both_bin), "run generated-header client");

        let py = r#"
import sys
sys.path.insert(0, sys.argv[1])
import keradd
with keradd.KerContext() as a, keradd.KerContext() as b:
    assert a.add(20, 22) == 42
    try:
        a.add((1 << 63) - 1, 1)
        raise SystemExit("expected a trap")
    except keradd.KerTrapError as e:
        assert e.span == 42, repr(e)
    assert a.poisoned and not b.poisoned
    assert b.add(100, 23) == 123
print("PYTHON_LIBKERRT_OK")
"#;
        let out = run(
            Command::new("python3").args(["-c", py]).arg(&root),
            "python ctypes wrapper against libkerrt-linked library",
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "PYTHON_LIBKERRT_OK");
    }
}
