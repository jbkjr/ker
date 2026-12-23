//! Native back end: frozen [`Program`](crate::core_ir::Program) → C11 →
//! binary, with Perceus reference counting and FBIP in-place reuse.
//!
//! **Interface frozen at M1.** M2B owns everything under `src/native/` and
//! implements these entry points (adding private submodules freely); the
//! signatures and public types below must not change without updating the
//! CLI and the differential tests.
//!
//! A handler clause is compiled by its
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

thread_local! {
    /// v1.2: set while `ker lsp` handles a message on this thread.
    static NO_EXEC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// v1.2 (`ker lsp`): run `f` on this thread with every child process the
/// toolchain could start (`cc`/`clang`, `pkg-config`, `ar`, a `Process`
/// effect) refused: the language server only parses and checks.
pub fn forbid_exec<R>(f: impl FnOnce() -> R) -> R {
    let prev = NO_EXEC.with(|c| c.replace(true));
    let r = f();
    NO_EXEC.with(|c| c.set(prev));
    r
}

/// May this thread start a child process (see [`forbid_exec`])?
pub fn exec_allowed() -> bool {
    !NO_EXEC.with(|c| c.get())
}

/// `Err(E_LSP_NO_EXEC)` under [`forbid_exec`].
pub(crate) fn guard_exec(what: &str) -> Result<(), NativeError> {
    if exec_allowed() {
        Ok(())
    } else {
        Err(NativeError::new("E_LSP_NO_EXEC", format!("the language server never runs {what}; build from a terminal with `ker build`")))
    }
}

impl std::error::Error for NativeError {}

/// The lowered program: C11 source plus what the build needs to know.
struct Lowered {
    c: String,
    functions: usize,
    exports: Vec<crate::bindgen::ExportSig>,
    has_device: bool,
    device_kernels: Vec<crate::bindgen::DeviceKernelAbi>,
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

/// v1.1: the device runtime's sources (`rt_device.{h,c}` and
/// `ker_accel_abi.h` in the `runtime/` directory of the source tree this
/// `ker` was built from), when present. Only a unit that uses `Device`
/// compiles and links `rt_device.c` (plus `-ldl` on Linux); no other unit
/// ever includes `rt_device.h` or references `dlopen`.
pub fn device_runtime_dir() -> Option<PathBuf> {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime");
    (d.join("rt_device.c").is_file() && d.join("rt_device.h").is_file() && d.join("ker_accel_abi.h").is_file()).then_some(d)
}

/// [`device_runtime_dir`] for a program that uses `Device` or carries baked
/// `@kernel`s (`None` for one that does not).
pub fn device_runtime(program: &Program) -> Result<Option<PathBuf>, NativeError> {
    if !program.device.used && program.device.kernels.is_empty() {
        return Ok(None);
    }
    match device_runtime_dir() {
        Some(d) => Ok(Some(d)),
        None => Err(NativeError::new(
            "E_NATIVE_UNSUPPORTED",
            "this program uses `std::device`, but this `ker` has no device runtime (runtime/rt_device.c): run it with `ker run --eval`",
        )),
    }
}

fn format_ir_type(program: &Program, ty: &crate::core_ir::IrType) -> String {
    use crate::core_ir::IrType as T;
    match ty {
        T::Int => "Int".into(),
        T::Float => "Float".into(),
        T::Bool => "Bool".into(),
        T::String => "String".into(),
        T::Unit => "Unit".into(),
        T::Never => "Never".into(),
        T::I8 => "I8".into(),
        T::I16 => "I16".into(),
        T::I32 => "I32".into(),
        T::U8 => "U8".into(),
        T::U16 => "U16".into(),
        T::U32 => "U32".into(),
        T::U64 => "U64".into(),
        T::F32 => "F32".into(),
        T::Char => "Char".into(),
        T::Bytes => "Bytes".into(),
        T::Cap(e) => {
            let name = program.effects.get(e.index()).map(|x| x.name.as_str()).unwrap_or("Cap");
            format!("Cap({name})")
        }
        T::Array(elem) => format!("Array[{}]", format_ir_type(program, elem)),
        T::Tuple(xs) => format!("({})", xs.iter().map(|x| format_ir_type(program, x)).collect::<Vec<_>>().join(", ")),
        T::Record(fs) => {
            let fields: Vec<String> = fs.iter().map(|(k, v)| format!("{k}: {}", format_ir_type(program, v))).collect();
            format!("{{{}}}", fields.join(", "))
        }
        T::OpenRecord(..) => crate::eval::value::type_name(program, ty),
        T::Adt(id, args) => {
            let raw = program.types.get(id.index()).map(|t| t.name.as_str()).unwrap_or("Adt");
            let name = raw.strip_prefix("std::").unwrap_or(raw);
            if args.is_empty() {
                name.to_string()
            } else {
                format!("{name}[{}]", args.iter().map(|a| format_ir_type(program, a)).collect::<Vec<_>>().join(", "))
            }
        }
        T::Fn(ps, ret) => format!(
            "({}) -> {}",
            ps.iter().map(|p| format_ir_type(program, p)).collect::<Vec<_>>().join(", "),
            format_ir_type(program, ret)
        ),
        T::Cont(ps, ret) => format!(
            "Cont(({}) -> {})",
            ps.iter().map(|p| format_ir_type(program, p)).collect::<Vec<_>>().join(", "),
            format_ir_type(program, ret)
        ),
        T::Param(i) => format!("Param({i})"),
        T::Erased => "Erased".into(),
        T::Tensor(dt, dims) => format!("Tensor[{dt:?}, {dims:?}]"),
        T::ParamValue(_) | T::TensorOf(..) | T::IndexSet(..) | T::Dtype(_) => crate::eval::value::type_name(program, ty),
    }
}

fn canonical_handle_spec(program: &Program, ty: &crate::core_ir::IrType) -> crate::lir::ExportHandleSpec {
    let kind_name = format_ir_type(program, ty);
    // Type ids are unique within a library, and a handle never leaves its own.
    let digest = crate::sha256::sha256(format!("{ty:?}").as_bytes());
    let type_tag = u64::from_le_bytes(digest[..8].try_into().unwrap()) | 1;
    crate::lir::ExportHandleSpec { kind_name, type_tag }
}

/// Core IR → MIR → LIR → C11 (`runtime_v2.h`).
fn lower(program: &Program, opts: &NativeOptions) -> Result<Lowered, NativeError> {
    crate::core_ir::verify(program).map_err(|e| NativeError::new("E_INTERNAL_IR", e.join("; ")))?;
    let lowered = crate::lower_mir::lower_core_to_mir_full(program, opts)?;
    let functions = lowered.mir.defs.len();
    let mut lir = crate::lower_lir::lower_mir_to_lir(&lowered.mir).map_err(|e| fbip_error(program, &e).unwrap_or_else(|| lir_errors("lowering", e)))?;
    let has_device = program.device.used || !program.device.kernels.is_empty();
    if has_device {
        lir.device = program.device.clone();
    }
    lir.entry_reads_args = program.entry_reads_args;
    lir.ffi = program.ffi.clone();
    if opts.shared {
        for &fid in &program.exports {
            if let (Some(Some(sym)), Some(func)) = (lowered.fn_syms.get(fid.index()), program.functions.get(fid.index())) {
                let surface = program.export_surfaces.get(&fid);
                let spec = |(kind_name, type_tag): &(String, u64)| crate::lir::ExportHandleSpec { kind_name: kind_name.clone(), type_tag: *type_tag };
                let params = func
                    .params
                    .iter()
                    .enumerate()
                    .map(|(pi, (_, ty))| {
                        let sp = surface.and_then(|s| s.params.get(pi));
                        crate::lir::ExportParamAbi {
                            handle: sp.map(|p| spec(&p.handle)).unwrap_or_else(|| canonical_handle_spec(program, ty)),
                            tensor: match ty {
                                crate::core_ir::IrType::Tensor(dt, dims) => Some(crate::lir::ExportTensorSpec { dtype: kt_tensor_dtype_code(*dt), dims: dims.clone() }),
                                _ => None,
                            },
                            half: sp.and_then(|p| p.half),
                            fin: sp.and_then(|p| p.fin),
                        }
                    })
                    .collect();
                let result_handle = surface.map(|s| spec(&s.result_handle)).unwrap_or_else(|| canonical_handle_spec(program, &func.ret));
                lir.export_abis.insert(sym.clone(), crate::lir::ExportAbi { params, result_handle });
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
    let device_kernels = if opts.shared && has_device {
        crate::bindgen::device_kernels_from_lir(&lir)
    } else {
        Vec::new()
    };
    let mut c = crate::c_emit_v2::emit_c11_with_config(&lir, &exports, &config).map_err(|e| lir_errors("C emission", e))?;
    let uses_tensors = sigs.iter().any(|e| {
        e.ret == crate::bindgen::AbiTy::Tensor
            || e.params.iter().any(|p| p.ty == crate::bindgen::AbiTy::Tensor)
    });
    if opts.shared && (uses_tensors || has_device) {
        let module = shared_module_name(&opts.output);
        c.push('\n');
        c.push_str(&crate::bindgen::emit_dlpack_c_shim(&module));
        if has_device {
            c.push('\n');
            c.push_str(&crate::bindgen::emit_device_c_shim(&module, &device_kernels));
        }
    }
    Ok(Lowered { c, functions, exports: sigs, has_device, device_kernels })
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

fn select_runtime(opts: &NativeOptions, pic: bool) -> Result<(crate::native_rt::RtBuildOpts, crate::native_rt::RtArtifact, String), NativeError> {
    use crate::native_rt::{default_cache_root, ensure_with_version, RtBuildOpts};
    let root = default_cache_root();
    let mut error = String::new();
    for cc in compiler_candidates(opts) {
        let config = RtBuildOpts { cc, opt_level: opts.opt_level, sanitize: opts.sanitize, pic, numerical: opts.numerical };
        match ensure_with_version(&root, &config) {
            Ok((rt, version)) => return Ok((config, rt, version)),
            Err(e) => error = e,
        }
    }
    let code = if error.contains("No such file") || error.contains("not found") { "E_CC_NOT_FOUND" } else { "E_CC_FAILED" };
    Err(NativeError::new(code, format!("building libkerrt.a: {error}")))
}

pub(crate) fn with_dsym(p: &Path) -> PathBuf {
    let mut s = p.as_os_str().to_os_string();
    s.push(".dSYM");
    PathBuf::from(s)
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
    guard_exec("the C compiler")?;
    if opts.opt_level > 3 {
        return Err(NativeError::new(
            "E_CC_FAILED",
            "optimization level must be 0–3",
        ));
    }
    if (opts.emit_header.is_some() || opts.emit_python.is_some()) && !opts.shared {
        return Err(NativeError::new("E_NATIVE_UNSUPPORTED", "`--emit-header` / `--emit-python` need `--shared`"));
    }
    let device_dir = device_runtime(program)?;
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
    // Daybreak Blue T4: pin every verified parent directory as an OwnedFd
    // BEFORE lowering or invoking `cc`, so a parent-directory swap during
    // compilation cannot redirect any output.
    const WHY_OUT: &str = "refusing to write build output through a symlink";
    let pinned_out = crate::fs_atomic::PinnedOutputTarget::pin_existing(&out_path, WHY_OUT)
        .map_err(crate::fs_atomic::FsAtomicError::into_native_error)?;
    let pinned_c = if opts.keep_c {
        Some(
            crate::fs_atomic::PinnedOutputTarget::pin_existing(&c_path, WHY_OUT)
                .map_err(crate::fs_atomic::FsAtomicError::into_native_error)?,
        )
    } else {
        None
    };
    let pinned_header = match &opts.emit_header {
        Some(h) => Some(
            crate::fs_atomic::PinnedOutputTarget::pin_existing(h, WHY_OUT)
                .map_err(crate::fs_atomic::FsAtomicError::into_native_error)?,
        ),
        None => None,
    };
    let pinned_python = match &opts.emit_python {
        Some(py) => Some(
            crate::fs_atomic::PinnedOutputTarget::pin_existing(py, WHY_OUT)
                .map_err(crate::fs_atomic::FsAtomicError::into_native_error)?,
        ),
        None => None,
    };
    let lowered = lower(program, opts)?;
    let c = &lowered.c;
    let (rt_opts, rt, version_text) = select_runtime(opts, opts.shared)?;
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
    if let Some(d) = &device_dir {
        flags.push("-I".into());
        flags.push(d.clone().into());
    }
    flags.push(path.clone().into());
    // v1.1: only a `Device` unit compiles in the device runtime.
    if let Some(d) = &device_dir {
        flags.push(d.join("rt_device.c").into());
    }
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
    // Daybreak Blue T4 + Fable rc3 High: link into our private 0o700 staging
    // temp directory (never into `output`'s parent path, which could be swapped
    // while `cc` runs), then publish into the pinned `dirfd`.
    let link_tmp = temp.join(if opts.shared {
        format!("linked.{}", dylib_ext())
    } else {
        "linked.bin".to_string()
    });
    flags.push("-o".into());
    flags.push(link_tmp.clone().into());
    flags.extend(crate::native_rt::link_args(&rt_opts).into_iter().map(Into::into));
    flags.push("-lm".into());
    if device_dir.is_some() && !cfg!(target_os = "macos") {
        flags.push("-ldl".into());
    }
    let argv = rt_opts.cc.clone();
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
    let link_tmp_dsym = with_dsym(&link_tmp);
    if std::fs::symlink_metadata(&link_tmp_dsym).is_ok_and(|m| m.is_dir()) {
        pinned_out
            .publish_dsym_from(&link_tmp_dsym)
            .map_err(crate::fs_atomic::FsAtomicError::into_native_error)?;
    }
    pinned_out
        .publish_file_from(&link_tmp, 0o755)
        .map_err(crate::fs_atomic::FsAtomicError::into_native_error)?;
    if let Some(pc) = &pinned_c {
        pc.write_bytes_atomic(c.as_bytes(), 0o644)
            .map_err(crate::fs_atomic::FsAtomicError::into_native_error)?;
    }
    if opts.shared {
        let module = shared_module_name(&out_path);
        let abi_seed = if lowered.has_device {
            format!("{:?}|device|{:?}", lowered.exports, lowered.device_kernels)
        } else {
            format!("{:?}", lowered.exports)
        };
        let abi_hash = crate::sha256::sha256_hex(abi_seed.as_bytes());
        let abi_hash = &abi_hash[..16];
        if let Some(ph) = &pinned_header {
            let header = crate::bindgen::emit_c_header_with_device(
                &module,
                abi_hash,
                &lowered.exports,
                lowered.has_device,
                &lowered.device_kernels,
            );
            ph.write_bytes_atomic(header.as_bytes(), 0o644)
                .map_err(crate::fs_atomic::FsAtomicError::into_native_error)?;
        }
        if let Some(pp) = &pinned_python {
            let lib_file = out_path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            let wrapper = crate::bindgen::emit_python_wrapper_with_device(
                &module,
                &lib_file,
                abi_hash,
                &lowered.exports,
                lowered.has_device,
                &lowered.device_kernels,
            );
            pp.write_bytes_atomic(wrapper.as_bytes(), 0o644)
                .map_err(crate::fs_atomic::FsAtomicError::into_native_error)?;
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
