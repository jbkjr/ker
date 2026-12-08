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

use std::fmt;
use std::path::PathBuf;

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
    /// (`ker build --shared`) instead of an executable. Wired in v0.2b
    /// Wave 2b-3; until then [`compile_to_c`] rejects it.
    pub shared: bool,
    /// Also write a C header for the shared library's exports (`--emit-header`).
    pub emit_header: Option<PathBuf>,
    /// Also write a Python `ctypes` wrapper module (`--emit-python`).
    pub emit_python: Option<PathBuf>,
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

mod c_emit;
mod effect_pass;
mod perceus;
mod runtime_c;
mod verify_ir;

/// Translate a program to a single self-contained C11 translation unit.
pub fn compile_to_c(program: &Program, opts: &NativeOptions) -> Result<String, NativeError> {
    if opts.shared || opts.emit_header.is_some() || opts.emit_python.is_some() {
        return Err(shared_export_unsupported());
    }
    crate::core_ir::verify(program).map_err(|e| NativeError::new("E_INTERNAL_IR", e.join("; ")))?;
    if !program.core_impls.is_empty() {
        return Err(NativeError::new("E_NATIVE_UNSUPPORTED", "hand-written Eq/Ord/Show impls reached inside a container run on the reference evaluator only (`ker run FILE`)"));
    }
    let mut program = program.clone();
    strip_evidence(&mut program);
    translate(&program, opts)
}

/// The error for `--shared` / `--emit-header` / `--emit-python` until the
/// v0.2b pipeline (core IR → MIR → LIR → C11 + `libkerrt.a`) is connected.
/// The v0.1 back end only produces executables, and must never hand one back
/// when a shared library was asked for.
pub fn shared_export_unsupported() -> NativeError {
    NativeError::new(
        "E_NATIVE_UNSUPPORTED",
        "shared-library export (`--shared`, `--emit-header`, `--emit-python`) is not available yet: \
         v0.2b Wave 2b-3 wires it through core IR → MIR → LIR → C11 linked against libkerrt.a; \
         nothing was written",
    )
}

/// IR v2 `Mask`/`Dup` evidence wrappers are transparent to the v0.1 native
/// prototype, whose handler lookup is innermost-by-effect (the v0.1
/// semantics): replace each by the call it wraps. Everything else IR v2
/// adds is refused by [`v2_gate`].
fn strip_evidence(p: &mut Program) {
    use crate::core_ir::{IrExpr, IrRhs};
    for f in &mut p.functions {
        let mut work: Vec<&mut IrExpr> = vec![&mut f.body];
        while let Some(e) = work.pop() {
            match e {
                IrExpr::Let { rhs, body, .. } => {
                    while let IrRhs::Mask { body: inner, .. } | IrRhs::Dup { body: inner, .. } = rhs {
                        let inner = std::mem::replace(&mut **inner, IrRhs::Atom(crate::core_ir::Atom::Unit));
                        *rhs = inner;
                    }
                    if let IrRhs::Expr(inner) | IrRhs::Loop { body: inner, .. } = rhs {
                        work.push(inner);
                    }
                    work.push(body);
                }
                IrExpr::Switch { arms, default, .. } => {
                    for a in arms.iter_mut() {
                        work.push(&mut a.body);
                    }
                    if let Some(d) = default {
                        work.push(d);
                    }
                }
                _ => {}
            }
        }
    }
}

/// Refuse, with `E_NATIVE_UNSUPPORTED`, every IR v2 form the outgoing v0.1
/// native prototype cannot run (it is replaced wholesale in v0.2b): loops,
/// `var` assignment, scoped handlers, `finally`, targeted performs, the new
/// builtins and struct field reads.
fn v2_gate(program: &Program, reachable: &[bool]) -> Result<(), NativeError> {
    use crate::core_ir::{BuiltinOp, Field, IrExpr, IrRhs};
    for f in &program.functions {
        if !reachable.get(f.id.index()).copied().unwrap_or(false) {
            continue;
        }
        let mut work: Vec<&IrExpr> = vec![&f.body];
        while let Some(e) = work.pop() {
            match e {
                IrExpr::Let { rhs, body, .. } => {
                    let why = match rhs {
                        IrRhs::Loop { .. } | IrRhs::Break { .. } | IrRhs::Continue { .. } => Some("a loop (`for`/`while`/`break`/`continue`/`return`)".to_string()),
                        IrRhs::Assign { .. } => Some("a `var` assignment".to_string()),
                        IrRhs::Handle(h) if h.scoped => Some("a scoped handler (`as h` / `cap effect`)".to_string()),
                        IrRhs::Handle(h) if h.finally.is_some() => Some("a `finally` clause".to_string()),
                        IrRhs::Perform { target: Some(_), .. } => Some("an operation on a capability handle".to_string()),
                        IrRhs::FieldGet { field: Field::Ctor(_), .. } => Some("a struct field read".to_string()),
                        IrRhs::Builtin { op, .. }
                            if matches!(
                                op,
                                BuiltinOp::Num(..)
                                    | BuiltinOp::StrChars
                                    | BuiltinOp::FormatSpec
                                    | BuiltinOp::DebugTrace
                                    | BuiltinOp::OpenReadDir
                                    | BuiltinOp::OpenWriteDir
                                    | BuiltinOp::FloorMod
                                    | BuiltinOp::StrTrim
                                    | BuiltinOp::StrSplit
                                    | BuiltinOp::StrJoin
                                    | BuiltinOp::ParseInt
                                    | BuiltinOp::ParseFloat
                            ) =>
                        {
                            Some(format!("the builtin `{}`", op.name()))
                        }
                        _ => None,
                    };
                    if let Some(why) = why {
                        return Err(NativeError {
                            code: "E_NATIVE_UNSUPPORTED".into(),
                            message: format!("native back end cannot compile {}: {} is an IR v2 form the v0.1 native prototype does not support (v0.2b replaces it); run it on the evaluator", f.name, why),
                            source: Some(f.source),
                            span: Some(f.span),
                        });
                    }
                    if let IrRhs::Expr(inner) = rhs {
                        work.push(inner);
                    }
                    work.push(body);
                }
                IrExpr::Switch { arms, default, .. } => {
                    work.extend(arms.iter().map(|a| &a.body));
                    if let Some(d) = default {
                        work.push(d);
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// The back end proper, for a program that passed the IR verifier. Every
/// pass walks a `let` chain in a loop, so its stack use is bounded by the
/// nesting of the program (switch arms, nested expressions), never by the
/// length of a function.
fn translate(program: &Program, opts: &NativeOptions) -> Result<String, NativeError> {
    // Only functions reachable from `main` and the global initializers are
    // compiled (and held to the native ABI's restrictions).
    let analysis = effect_pass::analyze(program)?;
    v2_gate(program, &analysis.reachable)?;
    let mut trees = Vec::with_capacity(program.functions.len());
    for f in &program.functions {
        if !analysis.reachable[f.id.index()] {
            trees.push(None);
            continue;
        }
        let tree = perceus::function(f, opts.reuse);
        verify_ir::verify(program, f, &tree).map_err(|e| NativeError {
            code: "E_INTERNAL_IR".into(),
            message: format!("ownership verification of {}: {e}", f.name),
            source: Some(f.source),
            span: Some(f.span),
        })?;
        trees.push(Some(tree));
    }
    c_emit::emit(program, opts, &analysis, &trees)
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

/// Compile a program to a native executable at `opts.output`.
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
    let c = compile_to_c(program, opts)?;
    let io = |e: std::io::Error| NativeError::new("E_IO", e.to_string());
    if opts.opt_level > 3 {
        return Err(NativeError::new(
            "E_CC_FAILED",
            "optimization level must be 0–3",
        ));
    }
    let output = std::path::absolute(&opts.output).map_err(io)?;
    let c_path = {
        let mut p = opts.output.as_os_str().to_os_string();
        p.push(".c");
        PathBuf::from(p)
    };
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
    let mut flags: Vec<std::ffi::OsString> = ["-std=c11", "-x", "c"]
        .iter()
        .map(Into::into)
        .collect();
    flags.push(format!("-O{}", opts.opt_level).into());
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
    flags.push(path.clone().into());
    flags.push("-o".into());
    flags.push(output.clone().into());
    // The program runs on a dedicated large-stack thread (stack guard).
    flags.push("-pthread".into());
    flags.push("-lm".into());
    let start = Instant::now();
    let mut attempt = None;
    for argv in compiler_candidates(opts) {
        let r = Command::new(&argv[0]).args(&argv[1..]).args(&flags).output();
        let missing = matches!(&r, Err(e) if e.kind() == std::io::ErrorKind::NotFound);
        attempt = Some((argv, r));
        if !missing {
            break;
        }
    }
    let (argv, result) = attempt.expect("at least one compiler candidate");
    let cc = argv.join(" ");
    let result = result.map_err(|e| {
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
        return Err(NativeError::new(
            "E_CC_FAILED",
            format!("{cc}: {}\n{stderr}", result.status),
        ));
    }
    if opts.keep_c {
        fs::write(&c_path, &c).map_err(io)?;
    }
    let version = Command::new(&argv[0])
        .args(&argv[1..])
        .arg("--version")
        .output()
        .ok()
        .and_then(|v| String::from_utf8(v.stdout).ok())
        .and_then(|v| v.lines().next().map(str::to_owned))
        .unwrap_or_default();
    Ok(NativeCompileReport {
        binary_path: opts.output.clone(),
        c_path: opts.keep_c.then_some(c_path),
        c_bytes: c.len(),
        functions: program.functions.len(),
        compiler: format!("{cc}: {version}"),
        compile_ms,
        warnings: stderr.lines().map(str::to_owned).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_ir::{Atom, IrExpr, IrRhs, LocalId};

    /// Until Wave 2b-3, asking for a shared library (or its bindings) fails
    /// loudly instead of silently producing an executable.
    #[test]
    fn shared_export_is_rejected_until_wave_2b3() {
        let checked = crate::driver::check_str("lib.ker", "fn main() -> Unit ! {Console} {\n  println(\"hi\")\n}\n");
        assert!(checked.ok(), "{}", checked.render());
        let program = crate::lower::lower_program(&checked).unwrap();
        let out = std::env::temp_dir().join(format!("ker-shared-guard-{}", std::process::id()));
        for opts in [
            NativeOptions { output: out.clone(), shared: true, ..NativeOptions::default() },
            NativeOptions { output: out.clone(), emit_header: Some(out.with_extension("h")), ..NativeOptions::default() },
            NativeOptions { output: out.clone(), emit_python: Some(out.with_extension("py")), ..NativeOptions::default() },
        ] {
            let e = compile_to_c(&program, &opts).unwrap_err();
            assert_eq!(e.code, "E_NATIVE_UNSUPPORTED");
            assert!(e.message.contains("Wave 2b-3"), "{}", e.message);
            let e = build_binary(&program, &opts).unwrap_err();
            assert_eq!(e.code, "E_NATIVE_UNSUPPORTED");
            assert!(!out.exists(), "no binary may be produced");
        }
    }

    /// A straight-line function of any length compiles in bounded stack:
    /// the effect analysis, ownership lowering, ownership verification and
    /// C emission of a 60,000-`let` chain all run on a 512 KiB thread (one
    /// recursive call per `let` would need several megabytes), and so does
    /// dropping the ownership tree.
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
                .spawn_scoped(s, || translate(&program, &opts))
                .unwrap()
                .join()
                .unwrap()
        })
        .unwrap();
        assert_eq!(c.matches(" = kt_int(kt_signed((uint64_t)(l").count(), LETS as usize + 1);
        // Long runs of statements are cut into bounded basic blocks.
        assert!(c.matches("goto ktb").count() >= LETS as usize / 32, "{}", c.matches("goto ktb").count());
        // The IR's own drop glue recurses once per `let`; that is the
        // IR's business, and this thread's stack is not the subject here.
        std::mem::forget(program);
    }
}
