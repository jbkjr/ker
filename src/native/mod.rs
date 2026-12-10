//! Native back end: frozen [`Program`](crate::core_ir::Program) → C11 →
//! binary, with Perceus reference counting and FBIP in-place reuse.
//!
//! **Interface frozen at M1.** M2B owns everything under `src/native/` and
//! implements these entry points (adding private submodules freely); the
//! signatures and public types below must not change without updating the
//! CLI and the differential tests.
//!
//! Effect strategy hints come from the IR: each handler clause carries a
//! [`ResumeKind`](crate::core_ir::ResumeKind) (`Never` = abort,
//! `Tail` = direct/evidence passing, `Once`, `Many` = multi-shot). A back
//! end that cannot run a clause shape returns [`NativeError`] with code
//! `E_NATIVE_UNSUPPORTED` and the clause's `source`/`span`.

pub mod link;

use std::fmt;
use std::path::{Path, PathBuf};

use crate::core_ir::Program;
use crate::span::Span;

/// Options for native compilation.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeOptions {
    /// Path of the binary to produce.
    pub output: PathBuf,
    /// C optimization level (0–3).
    pub opt_level: u8,
    /// C compiler to invoke; `None` picks `$CC`, then `cc`/`clang`.
    pub cc: Option<String>,
    /// Perceus/FBIP in-place reuse (`false` is `--no-reuse`).
    pub reuse: bool,
    /// Build with `-fsanitize=address,undefined`.
    pub sanitize: bool,
    /// Keep the generated C file next to the output (`<output>.c`).
    pub keep_c: bool,
    /// Count allocations, reuses and frees (reported by
    /// `Console.bench_report_stats`).
    pub stats: bool,
    /// Extra flags passed to the C compiler.
    pub extra_cflags: Vec<String>,
    /// Build a shared library exporting `kt_export_<name>` entry points
    /// (`ker build --shared`) instead of an executable.
    pub shared: bool,
    /// Also write a C header for the shared library's exports (`--emit-header`).
    pub emit_header: Option<PathBuf>,
    /// Also write a Python `ctypes` wrapper module (`--emit-python`).
    pub emit_python: Option<PathBuf>,
    /// v0.8 `[numerical] backend` of the package being built.
    pub numerical: crate::pkg::manifest::NumericalBackend,
}

impl Default for NativeOptions {
    fn default() -> Self {
        NativeOptions {
            output: PathBuf::from("a.out"),
            opt_level: 2,
            cc: None,
            reuse: true,
            sanitize: false,
            keep_c: false,
            stats: false,
            extra_cflags: Vec::new(),
            shared: false,
            emit_header: None,
            emit_python: None,
            numerical: crate::pkg::manifest::NumericalBackend::Reference,
        }
    }
}

/// What a successful native build produced.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeCompileReport {
    pub binary_path: PathBuf,
    /// The kept C file, when `keep_c` was set.
    pub c_path: Option<PathBuf>,
    /// Size of the generated C source in bytes.
    pub c_bytes: usize,
    /// Number of IR functions compiled.
    pub functions: usize,
    /// The C compiler command and its version line.
    pub compiler: String,
    /// Wall-clock time spent in the C compiler.
    pub compile_ms: u128,
    pub warnings: Vec<String>,
}

/// A native compilation failure.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeError {
    /// `E_UNIMPL`, `E_NATIVE_UNSUPPORTED`, `E_CC_NOT_FOUND`, `E_CC_FAILED`, `E_IO`, ...
    pub code: String,
    pub message: String,
    /// Source location responsible, when there is one (index into
    /// [`Program::sources`]).
    pub source: Option<u32>,
    pub span: Option<Span>,
}

impl NativeError {
    pub fn new(code: &str, message: impl Into<String>) -> NativeError {
        NativeError {
            code: code.to_string(),
            message: message.into(),
            source: None,
            span: None,
        }
    }
}

impl fmt::Display for NativeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for NativeError {}

/// The lowered program: C11 source plus what the build needs to know.
struct Lowered {
    c: String,
    functions: usize,
    exports: Vec<crate::bindgen::ExportSig>,
}

fn lir_errors(stage: &str, errs: Vec<String>) -> NativeError {
    // Back-end refusals surface as `E_NATIVE_UNSUPPORTED`; anything else is
    // an internal invariant violation of the pipeline.
    let unsupported = errs.iter().any(|e| e.contains("E_NATIVE_UNSUPPORTED") || e.contains("unsupported") || e.contains("cannot"));
    let mut msg = errs.join("; ");
    if msg.len() > 4000 {
        let mut cut = 4000;
        while !msg.is_char_boundary(cut) {
            cut -= 1;
        }
        msg.truncate(cut);
        msg.push_str(" ...");
    }
    NativeError::new(if unsupported { "E_NATIVE_UNSUPPORTED" } else { "E_INTERNAL_IR" }, format!("native {stage}: {msg}"))
}

/// A violated `@fbip` contract, found by the LIR verifier, as the
/// user-facing compile error `E_FBIP` located at the offending function.
fn fbip_error(program: &Program, errs: &[String]) -> Option<NativeError> {
    let (e, what) = errs.iter().find_map(|e| {
        let what = if e.contains("@fbip") {
            "is marked `@fbip` but allocates, or loses memory it should reuse in place"
        } else if e.contains("call requires unique owner") {
            "passes a value that may be shared to an `@fbip` function, which needs a uniquely owned argument"
        } else {
            return None;
        };
        Some((e, what))
    })?;
    let detail = e.rsplit("): ").next().unwrap_or(e);
    // Lowered definitions are named `f<function index>_<name>`; code the back
    // end synthesizes (a function value's wrapper or lambda, a handler
    // clause) has no such name, so the error points at the `@fbip` function
    // whose contract it breaks instead.
    let named = e
        .split("path: [\"f")
        .nth(1)
        .and_then(|r| r.split('_').next()?.parse::<usize>().ok())
        .and_then(|id| program.functions.get(id));
    let (f, msg) = match named {
        Some(f) => {
            let name = f.origin.clone().unwrap_or_else(|| f.name.clone());
            (f, format!("`{name}` {what} ({detail})"))
        }
        None => {
            let f = program.functions.iter().find(|f| f.fbip.is_some())?;
            let name = f.origin.clone().unwrap_or_else(|| f.name.clone());
            (
                f,
                format!(
                    "`{name}` is marked `@fbip`, and a function value or handler clause breaks its contract: it {what} ({detail})"
                ),
            )
        }
    };
    let mut err = NativeError::new("E_FBIP", msg);
    err.source = Some(f.source);
    err.span = Some(f.span);
    Some(err)
}

/// `E_TCO` for each `@tco` function the back end did not compile as a loop
/// (`crate::c_emit_v2::tco_violations`, rc2 Fable H5): the source-level
/// check accepted it, but a recursive call still uses C stack per step.
fn tco_errors(program: &Program, lir: &crate::lir::Lir) -> Vec<NativeError> {
    crate::c_emit_v2::tco_violations(lir)
        .into_iter()
        .map(|(sym, member, why)| {
            let function = |sym: &crate::mir::Sym| {
                let id = sym.2.path.last().and_then(|n| n.strip_prefix('f')).and_then(|r| r.split('_').next()?.parse::<usize>().ok());
                let f = id.and_then(|i| program.functions.get(i));
                let name = f.map(|f| f.origin.clone().unwrap_or_else(|| f.name.clone())).unwrap_or_else(|| format!("{sym:?}"));
                (f, name)
            };
            let (f, name) = function(&sym);
            let why = match member {
                Some(m) => format!("`{}`, a function of its recursive cycle, makes a call into the cycle that is not a loop ({why})", function(&m).1),
                None => why,
            };
            let mut err = NativeError::new(
                "E_TCO",
                format!("`{name}` is marked `@tco`, but {why}: it would use stack space for every step instead of running as a loop"),
            );
            if let Some(f) = f {
                err.source = Some(f.source);
                err.span = Some(f.span);
            }
            err
        })
        .collect()
}

/// The back end's `@tco` check for `ker check` (rc2 Fable H5): lowers the
/// program as a build would and reports `E_TCO` for every `@tco` function
/// not compiled as a loop. A program the back end cannot lower for another
/// reason reports nothing here (its build reports that).
pub fn tco_check(program: &Program) -> Vec<NativeError> {
    if !program.functions.iter().any(|f| f.tco) {
        return Vec::new();
    }
    let opts = NativeOptions::default();
    let Ok(lowered) = crate::lower_mir::lower_core_to_mir_full(program, &opts) else { return Vec::new() };
    let Ok(lir) = crate::lower_lir::lower_mir_to_lir(&lowered.mir) else { return Vec::new() };
    tco_errors(program, &lir)
}

fn shared_module_name(output: &Path) -> String {
    let out_path = if output.extension().is_none() {
        output.with_extension(dylib_ext())
    } else {
        output.to_path_buf()
    };
    let module = out_path
        .file_stem()
        .map(|s| {
            let s = s.to_string_lossy();
            s.strip_prefix("lib").unwrap_or(&s).to_string()
        })
        .unwrap_or_else(|| "ker".into());
    if module.is_empty() { "ker".to_string() } else { module }
}

fn kt_tensor_dtype_code(d: crate::tensor::DType) -> u16 {
    use crate::tensor::DType as D;
    match d {
        D::F64 => 1,
        D::I64 => 4,
        D::F32 => 6,
        D::BF16 => 7,
        D::F16 => 8,
        D::I32 => 9,
        D::Bool => 10,
    }
}

/// Core IR → MIR → LIR → C11 (`runtime_v2.h`).
fn lower(program: &Program, opts: &NativeOptions) -> Result<Lowered, NativeError> {
    crate::core_ir::verify(program).map_err(|e| NativeError::new("E_INTERNAL_IR", e.join("; ")))?;
    let lowered = crate::lower_mir::lower_core_to_mir_full(program, opts)?;
    let functions = lowered.mir.defs.len();
    let mut lir = crate::lower_lir::lower_mir_to_lir(&lowered.mir).map_err(|e| fbip_error(program, &e).unwrap_or_else(|| lir_errors("lowering", e)))?;
    if opts.shared {
        for &fid in &program.exports {
            if let (Some(Some(sym)), Some(func)) = (lowered.fn_syms.get(fid.index()), program.functions.get(fid.index())) {
                let offset = func.captures.len();
                for (pi, (_, ty)) in func.params.iter().enumerate() {
                    if let crate::core_ir::IrType::Tensor(dt, dims) = ty {
                        lir.export_tensor_params.insert(
                            (sym.clone(), offset + pi),
                            crate::lir::ExportTensorSpec {
                                dtype: kt_tensor_dtype_code(*dt),
                                dims: dims.clone(),
                            },
                        );
                    }
                }
            }
        }
    }
    if let Some(e) = tco_errors(program, &lir).into_iter().next() {
        return Err(e);
    }
    let mode = if opts.shared {
        crate::c_emit_v2::EmitMode::Shared
    } else {
        match &lowered.entry {
            Some(e) => crate::c_emit_v2::EmitMode::Exe { entry: e.clone() },
            None => return Err(NativeError::new("E_NATIVE_UNSUPPORTED", "the program has no `main` function to build")),
        }
    };
    let mut config = crate::c_emit_v2::EmitConfig::new(mode);
    config.stats = opts.stats;
    config.reuse = opts.reuse;
    let exports = if opts.shared { lowered.exports.clone() } else { Vec::new() };
    let sigs = if opts.shared {
        crate::bindgen::export_sigs_from_lir(&lir, &exports)
            .map_err(|e| NativeError::new("E_NATIVE_UNSUPPORTED", format!("shared-library export: {e}")))?
    } else {
        Vec::new()
    };
    let mut c = crate::c_emit_v2::emit_c11_with_config(&lir, &exports, &config).map_err(|e| lir_errors("C emission", e))?;
    if opts.shared
        && sigs.iter().any(|e| {
            e.ret == crate::bindgen::AbiTy::Tensor
                || e.params.iter().any(|p| p.ty == crate::bindgen::AbiTy::Tensor)
        })
    {
        let module = shared_module_name(&opts.output);
        c.push('\n');
        c.push_str(&crate::bindgen::emit_dlpack_c_shim(&module));
    }
    Ok(Lowered { c, functions, exports: sigs })
}

/// Translate a program to a single C11 translation unit targeting the
/// runtime ABI v2 (`runtime_v2.h`, linked from `libkerrt.a`).
pub fn compile_to_c(program: &Program, opts: &NativeOptions) -> Result<String, NativeError> {
    if (opts.emit_header.is_some() || opts.emit_python.is_some()) && !opts.shared {
        return Err(NativeError::new("E_NATIVE_UNSUPPORTED", "`--emit-header` / `--emit-python` need `--shared`"));
    }
    lower(program, opts).map(|l| l.c)
}

/// The C compiler candidates to try, each as a program plus fixed leading
/// arguments. `$CC`/`opts.cc` may carry arguments (`ccache clang`,
/// `clang -m64`): they are split on whitespace and passed as separate
/// argv entries, never through a shell. A value naming an existing file is
/// used as-is (a path that itself contains spaces).
fn compiler_candidates(opts: &NativeOptions) -> Vec<Vec<String>> {
    let spec = opts
        .cc
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("CC").ok().filter(|s| !s.trim().is_empty()));
    match spec {
        Some(s) if std::path::Path::new(&s).is_file() => vec![vec![s]],
        Some(s) => vec![s.split_ascii_whitespace().map(str::to_owned).collect()],
        None => vec![vec!["cc".into()], vec!["clang".into()]],
    }
}

/// A private sibling of `output` for the linker to write
/// (`.ker-link-<pid>-<counter>-<nanos>.tmp`: bounded, so a long `-o` name
/// never makes it exceed `NAME_MAX`; Astra rc4 Low). Fable rc3 High: the linker never writes
/// the final path itself, so concurrent builds sharing a target directory
/// never see a half-written or missing executable; [`publish_linked`]
/// renames the finished file into place.
pub(crate) fn link_tmp_path(output: &Path) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let parent = output.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
    parent.join(format!(".ker-link-{}-{}-{}.tmp", std::process::id(), n, nanos))
}

fn reject_symlink(target: &Path) -> Result<(), NativeError> {
    match std::fs::symlink_metadata(target) {
        Ok(m) if m.file_type().is_symlink() => Err(NativeError::new(
            "E_TREE_SYMLINK",
            format!("{} is a symlink; refusing to write build output through a symlink", target.display()),
        )),
        _ => Ok(()),
    }
}

/// Write a build artifact (`--keep-c`, `--emit-header`, `--emit-python`) via
/// a private `create_new` sibling temp file + atomic `rename`, refusing any
/// symlink at `target` (Daybreak Blue DB-1 TOCTOU hardening). Even if an
/// attacker swaps `target` to a symlink between the pre-rename `lstat` check
/// and `rename`, POSIX `rename(2)` replaces the symlink entry itself and
/// never opens or modifies the symlink target.
fn write_output_atomic(target: &Path, bytes: &[u8]) -> Result<(), NativeError> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);

    reject_symlink(target)?;
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let (tmp, mut file) = loop {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let cand = parent.join(format!(".ker-out-{}-{}-{}.tmp", std::process::id(), n, nanos));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&cand) {
            Ok(f) => break (cand, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(NativeError::new("E_IO", format!("{}: {}", target.display(), e))),
        }
    };
    let write_res = file.write_all(bytes).and_then(|()| file.flush());
    drop(file);
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(NativeError::new("E_IO", format!("{}: {}", target.display(), e)));
    }
    if let Err(e) = reject_symlink(target) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    std::fs::rename(&tmp, target).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        NativeError::new("E_IO", format!("{}: {}", target.display(), e))
    })
}

/// Rename the linker's temporary output onto `output` (atomic on one file
/// system). The temporary file is removed when the rename fails.
pub(crate) fn publish_linked(tmp: &Path, output: &Path) -> Result<(), NativeError> {
    if let Err(e) = reject_symlink(output) {
        let _ = std::fs::remove_file(tmp);
        return Err(e);
    }
    // macOS compilers drop debug info next to a binary linked with `-g`
    // (`<tmp>.dSYM`); it follows the binary, best effort.
    let with_dsym = |p: &Path| {
        let mut s = p.as_os_str().to_os_string();
        s.push(".dSYM");
        PathBuf::from(s)
    };
    let tmp_dsym = with_dsym(tmp);
    if tmp_dsym.is_dir() {
        let out_dsym = with_dsym(output);
        let _ = std::fs::remove_dir_all(&out_dsym);
        if std::fs::rename(&tmp_dsym, &out_dsym).is_err() {
            let _ = std::fs::remove_dir_all(&tmp_dsym);
        }
    }
    std::fs::rename(tmp, output).map_err(|e| {
        let _ = std::fs::remove_file(tmp);
        NativeError::new("E_IO", format!("{}: {}", output.display(), e))
    })
}

/// The platform's shared-library file extension.
fn dylib_ext() -> &'static str {
    if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    }
}

/// Compile a program to a native executable (or, with `opts.shared`, a
/// shared library plus optional C header / Python bindings) at
/// `opts.output`, linked against the cached `libkerrt.a`.
pub fn build_binary(
    program: &Program,
    opts: &NativeOptions,
) -> Result<NativeCompileReport, NativeError> {
    use std::{
        fs,
        io::Write,
        process::Command,
        sync::atomic::{AtomicU64, Ordering},
        time::Instant,
    };
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if opts.opt_level > 3 {
        return Err(NativeError::new(
            "E_CC_FAILED",
            "optimization level must be 0–3",
        ));
    }
    let lowered = if (opts.emit_header.is_some() || opts.emit_python.is_some()) && !opts.shared {
        return Err(NativeError::new("E_NATIVE_UNSUPPORTED", "`--emit-header` / `--emit-python` need `--shared`"));
    } else {
        lower(program, opts)?
    };
    let c = &lowered.c;
    let io = |e: std::io::Error| NativeError::new("E_IO", e.to_string());
    // A shared library gets the platform extension unless one was given.
    let out_path = if opts.shared && opts.output.extension().is_none() {
        opts.output.with_extension(dylib_ext())
    } else {
        opts.output.clone()
    };
    let output = std::path::absolute(&out_path).map_err(io)?;
    let c_path = {
        let mut p = out_path.as_os_str().to_os_string();
        p.push(".c");
        PathBuf::from(p)
    };
    reject_symlink(&output)?;
    if opts.keep_c {
        reject_symlink(&c_path)?;
    }
    if let Some(h) = &opts.emit_header {
        reject_symlink(h)?;
    }
    if let Some(py) = &opts.emit_python {
        reject_symlink(py)?;
    }
    let candidates = compiler_candidates(opts);
    // The runtime archive, built once per compiler configuration.
    let mut rt_opts = crate::native_rt::RtBuildOpts { cc: candidates[0].clone(), opt_level: opts.opt_level, sanitize: opts.sanitize, pic: opts.shared, numerical: opts.numerical };
    let mut rt = crate::native_rt::ensure_libkerrt(&rt_opts);
    if rt.is_err() && candidates.len() > 1 {
        for cand in &candidates[1..] {
            rt_opts.cc = cand.clone();
            rt = crate::native_rt::ensure_libkerrt(&rt_opts);
            if rt.is_ok() {
                break;
            }
        }
    }
    let rt = rt.map_err(|e| NativeError::new(if e.contains("No such file") || e.contains("not found") { "E_CC_NOT_FOUND" } else { "E_CC_FAILED" }, format!("building libkerrt.a: {e}")))?;
    // A private fresh staging directory prevents accidental clobbering of
    // another invocation's C translation unit.
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    let temp = loop {
        let p = std::env::temp_dir().join(format!(
            "ker-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match builder.create(&p) {
            Ok(()) => break p,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io(e)),
        }
    };
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(temp.clone());
    let path = temp.join("unit.c");
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(io)?
        .write_all(c.as_bytes())
        .map_err(io)?;
    let mut flags: Vec<std::ffi::OsString> = ["-std=c11", "-x", "c", "-fstrict-aliasing"]
        .iter()
        .map(Into::into)
        .collect();
    flags.push(format!("-O{}", opts.opt_level).into());
    if opts.shared {
        flags.push("-fPIC".into());
    }
    if opts.sanitize {
        flags.extend(
            [
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-g",
                "-fno-sanitize-recover=all",
            ]
            .iter()
            .map(Into::into),
        );
    }
    flags.extend(opts.extra_cflags.iter().map(Into::into));
    // Generated code compares a value with itself for a source `x == x`:
    // that is the program's business, not a diagnostic about the back end.
    // After the caller's flags, so that their `-Wall` does not bring it back.
    flags.push("-Wno-tautological-compare".into());
    flags.push("-I".into());
    flags.push(rt.include_dir.clone().into());
    flags.push(path.clone().into());
    flags.push("-x".into());
    flags.push("none".into());
    flags.push(rt.archive_path.clone().into());
    if opts.shared {
        flags.push(if cfg!(target_os = "macos") { "-dynamiclib" } else { "-shared" }.into());
        if cfg!(target_os = "macos") {
            // The linker writes a temporary sibling (below); the library's
            // install name stays the final path, as with `-o <output>`.
            flags.push("-install_name".into());
            flags.push(output.clone().into());
        }
    }
    // Fable rc3 High: link into a private sibling, then rename it onto the
    // final path, so a concurrent build never observes a partial output.
    let link_tmp = link_tmp_path(&output);
    flags.push("-o".into());
    flags.push(link_tmp.clone().into());
    flags.extend(crate::native_rt::link_args(&rt_opts).into_iter().map(Into::into));
    flags.push("-lm".into());
    let argv = rt_opts.cc.clone();
    let version_text = Command::new(&argv[0])
        .args(&argv[1..])
        .arg("--version")
        .output()
        .ok()
        .and_then(|v| String::from_utf8(v.stdout).ok())
        .unwrap_or_default();
    // GCC (not Clang) gives up var-tracking assignments for the large
    // functions the back end emits when debug info is on (`-g`, as under
    // `--sanitize`) and says so in a note with source context. Turning it
    // off up front keeps the build quiet; the debug info is the same.
    if is_gcc(&version_text) {
        flags.push("-fno-var-tracking-assignments".into());
    }
    let start = Instant::now();
    let result = Command::new(&argv[0]).args(&argv[1..]).args(&flags).output();
    let cc = argv.join(" ");
    let result = result.map_err(|e| {
        let _ = fs::remove_file(&link_tmp);
        NativeError::new(
            if e.kind() == std::io::ErrorKind::NotFound {
                "E_CC_NOT_FOUND"
            } else {
                "E_CC_FAILED"
            },
            format!("{cc}: {e}"),
        )
    })?;
    let compile_ms = start.elapsed().as_millis();
    let stderr = String::from_utf8_lossy(&result.stderr);
    if !result.status.success() {
        let _ = fs::remove_file(&link_tmp);
        return Err(NativeError::new(
            "E_CC_FAILED",
            format!("{cc}: {}\n{stderr}", result.status),
        ));
    }
    publish_linked(&link_tmp, &output)?;
    if opts.keep_c {
        write_output_atomic(&c_path, c.as_bytes())?;
    }
    if opts.shared {
        let module = shared_module_name(&out_path);
        let abi_hash = crate::sha256::sha256_hex(format!("{:?}", lowered.exports).as_bytes());
        let abi_hash = &abi_hash[..16];
        if let Some(h) = &opts.emit_header {
            let header = crate::bindgen::emit_c_header(&module, abi_hash, &lowered.exports);
            write_output_atomic(h, header.as_bytes())?;
        }
        if let Some(py) = &opts.emit_python {
            let lib_file = out_path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            let wrapper = crate::bindgen::emit_python_wrapper(&module, &lib_file, abi_hash, &lowered.exports);
            write_output_atomic(py, wrapper.as_bytes())?;
        }
    }
    let version = version_text.lines().next().unwrap_or_default();
    Ok(NativeCompileReport {
        binary_path: out_path,
        c_path: opts.keep_c.then_some(c_path),
        c_bytes: c.len(),
        functions: lowered.functions,
        compiler: format!("{cc}: {version}"),
        compile_ms,
        warnings: compiler_warnings(&stderr),
    })
}

/// The compiler's diagnostics, without GCC's informational note that a large
/// function's debug info is rebuilt without var-tracking assignments (with
/// `-g`, as under `--sanitize`): it says nothing about the program, and a
/// `In function` header left with no diagnostic under it goes too, and so
/// do the source-context lines GCC prints under the note (` 4005 | ...`,
/// `      |   ^~~`). Builds pass `-fno-var-tracking-assignments` to GCC
/// (see [`is_gcc`]), so the note only reaches this filter from a compiler
/// that hides its identity.
fn compiler_warnings(stderr: &str) -> Vec<String> {
    let lines: Vec<&str> = stderr.lines().collect();
    // Source context: `<spaces><line number> | text` or `<spaces>| carets`.
    let context = |l: &str| {
        let t = l.trim_start();
        t.starts_with('|') || t.split_once('|').is_some_and(|(n, _)| !n.trim().is_empty() && n.trim().bytes().all(|b| b.is_ascii_digit()))
    };
    let mut dropped = vec![false; lines.len()];
    let mut i = 0;
    while i < lines.len() {
        if lines[i].contains("note: variable tracking size limit exceeded") {
            dropped[i] = true;
            i += 1;
            while i < lines.len() && context(lines[i]) {
                dropped[i] = true;
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    let mut out = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        if dropped[i] {
            continue;
        }
        if l.contains(": In function") {
            let next = (i + 1..lines.len()).find(|&j| !dropped[j]).map(|j| lines[j]);
            if next.is_none_or(|n| n.contains(": In function")) {
                continue;
            }
        }
        out.push((*l).to_owned());
    }
    out
}

/// Whether `cc --version` output names GCC (whatever the driver is called:
/// `cc`, `gcc`, `x86_64-linux-gnu-gcc-12`), not Clang, which also claims
/// GNU compatibility but never prints the FSF copyright line.
fn is_gcc(version_text: &str) -> bool {
    let v = version_text.to_ascii_lowercase();
    !v.contains("clang") && (v.contains("free software foundation") || v.starts_with("gcc") || v.contains("(gcc)"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gcc_var_tracking_note_is_not_a_warning() {
        let gcc = "unit.c: In function 'kt_f12_main':\nunit.c:4005:13: note: variable tracking size limit exceeded with '-fvar-tracking-assignments', retrying without\n";
        assert!(compiler_warnings(gcc).is_empty());
        let real = "unit.c: In function 'f':\nunit.c:3:1: warning: unused variable 'x'\n";
        assert_eq!(compiler_warnings(real).len(), 2);
        // GCC 12+ prints source context under the note: it goes with it.
        let ctx = "unit.c: In function 'kt_f12_main':\nunit.c:4005:13: note: variable tracking size limit exceeded with '-fvar-tracking-assignments', retrying without\n 4005 | KtValue kt_f12_main(KtCtx *kt_ctx) {\n      |         ^~~~~~~~~~~\n";
        assert!(compiler_warnings(ctx).is_empty(), "{:?}", compiler_warnings(ctx));
        // A real warning's context in the same function is kept.
        let mixed = format!("{ctx}unit.c:9:5: warning: unused variable 'y'\n    9 |     int y;\n      |         ^\n");
        assert_eq!(compiler_warnings(&mixed).len(), 4, "{:?}", compiler_warnings(&mixed));
    }

    #[test]
    fn gcc_is_detected_from_its_version_banner() {
        assert!(is_gcc("gcc (Debian 12.2.0-14) 12.2.0\nCopyright (C) 2022 Free Software Foundation, Inc.\n"));
        assert!(is_gcc("cc (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0\nCopyright (C) 2021 Free Software Foundation, Inc.\n"));
        assert!(!is_gcc("Apple clang version 17.0.0 (clang-1700.0.13.3)\nTarget: arm64-apple-darwin24.0.0\n"));
        assert!(!is_gcc("Debian clang version 14.0.6\nTarget: x86_64-pc-linux-gnu\n"));
        assert!(!is_gcc(""));
    }
    use crate::core_ir::{Atom, IrExpr, IrRhs, LocalId};

    /// Bindings without a shared library are refused loudly instead of
    /// silently producing an executable without them.
    #[test]
    fn bindings_need_shared() {
        let checked = crate::driver::check_str("lib.ker", "fn main() -> Unit ! {Console} {\n  println(\"hi\")\n}\n");
        assert!(checked.ok(), "{}", checked.render());
        let program = crate::lower::lower_program(&checked).unwrap();
        let out = std::env::temp_dir().join(format!("ker-shared-guard-{}", std::process::id()));
        for opts in [
            NativeOptions { output: out.clone(), emit_header: Some(out.with_extension("h")), ..NativeOptions::default() },
            NativeOptions { output: out.clone(), emit_python: Some(out.with_extension("py")), ..NativeOptions::default() },
        ] {
            let e = build_binary(&program, &opts).unwrap_err();
            assert_eq!(e.code, "E_NATIVE_UNSUPPORTED");
            assert!(!out.exists(), "no binary may be produced");
        }
    }

    /// A straight-line function of any length compiles in bounded stack:
    /// MIR lowering and verification, LIR lowering (effect analysis,
    /// ownership, verification) and C emission of a 60,000-`let` chain all
    /// run on a 512 KiB thread (one recursive call per `let` would need
    /// several megabytes).
    #[test]
    fn long_let_chain_compiles_in_bounded_stack() {
        const LETS: u32 = 60_000;
        let checked = crate::driver::check_str(
            "chain.ker",
            "fn main() -> Unit ! {Console} {\n  let x0 = 1;\n  let x1 = wrapping_add(x0, 1);\n  let s = show(x1) ++ \"!\";\n  println(s)\n}\n",
        );
        assert!(checked.ok(), "{}", checked.render());
        let mut program = crate::lower::lower_program(&checked).unwrap();
        let main = program.entry.unwrap().index();
        let f = &mut program.functions[main];
        // `let x0 = 1; let x1 = wrapping_add(x0, 1); rest` becomes
        // `let x0 = 1; let c1 = wrapping_add(x0, 1); ...; let x1 =
        // wrapping_add(cN, 1); rest`, built from the inside out.
        let IrExpr::Let { var: x0, ty: t0, rhs: r0, body } = std::mem::replace(&mut f.body, IrExpr::Atom(Atom::Unit)) else {
            panic!("template: first let");
        };
        let IrExpr::Let { var: x1, ty, rhs: add, body: rest } = *body else {
            panic!("template: second let");
        };
        let step = |from: LocalId| {
            let mut rhs = add.clone();
            let IrRhs::Builtin { args, .. } = &mut rhs else {
                panic!("template: builtin");
            };
            assert_eq!(args[0], Atom::Local(x0));
            args[0] = Atom::Local(from);
            rhs
        };
        let first = f.num_locals;
        let link = |k: u32| LocalId(first + k);
        let mut e = IrExpr::Let { var: x1, ty: ty.clone(), rhs: step(link(LETS - 1)), body: rest };
        for k in (0..LETS).rev() {
            let from = if k == 0 { x0 } else { link(k - 1) };
            e = IrExpr::Let { var: link(k), ty: ty.clone(), rhs: step(from), body: Box::new(e) };
        }
        f.body = IrExpr::Let { var: x0, ty: t0, rhs: r0, body: Box::new(e) };
        f.num_locals += LETS;
        let opts = NativeOptions::default();
        let c = std::thread::scope(|s| {
            std::thread::Builder::new()
                .stack_size(512 << 10)
                .spawn_scoped(s, || lower(&program, &opts).map(|l| l.c))
                .unwrap()
                .join()
                .unwrap()
        })
        .unwrap();
        assert_eq!(c.matches(" = kt_i64_wrapping_add(").count(), LETS as usize + 1);
        // The IR's own drop glue recurses once per `let`; that is the
        // IR's business, and this thread's stack is not the subject here.
        std::mem::forget(program);
    }
}
