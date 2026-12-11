//! Ker v0.2b Verified LIR -> Strict C11 Emitter.
//!
//! Consumes ONLY verified, non-suspending LIR (enforced by calling
//! `verify_lir_for_emission(lir)?` before any emission). Emits strict ISO C11
//! compiling warning-free under:
//!   `clang -std=c11 -O2 -Wall -Wextra -Werror -fstrict-aliasing -fsanitize=address,undefined`
//!   `gcc -std=c11 -O2 -Wall -Wextra -Werror -Wmisleading-indentation -fstrict-aliasing`

use crate::lir::*;
use crate::mir::{Instance, Label, Literal, Sym};
use crate::verify_lir::verify_lir_for_emission;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

/// Emission target mode for generated C11.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmitMode {
    /// Standalone executable with a C `main()` invoking `entry`.
    Exe { entry: Sym },
    /// Shared library exporting C-ABI `kt_export_<name>` entry points via `kt_ctx_run`.
    Shared,
    /// v0.4 separate compilation: a package object (`pkg_a.o`) with no
    /// `main` and no C-ABI exports. Everything is `static` except the
    /// functions in [`EmitConfig::link_export`], which keep their
    /// package-prefixed external names so that a client translation unit
    /// links against them ([`EmitConfig::link_import`]).
    Library,
}

/// Native CLI emission configuration (`ker build` / `ker run` semantics).
///
/// Compared to the legacy [`emit_c11`] wrapper, an `EmitConfig` build:
/// - `Exe`: runs `main` on a 256 MiB pthread stack (`-DKT_STACK_THREAD=0` uses the
///   initial stack, guarded by its rlimit), prints traps as a single
///   `<category>: <detail>` stderr line and exits 1, exits 0 without printing the
///   entry result, and with `stats` prints `STATS label=exit ...` on stdout once the
///   program's globals are released (so a leak-free run reports `live_bytes=0`);
/// - `Shared`: emits exports with the `bindgen` ABI (`BytesView` / `F64Slice`
///   adapters, no out-parameter for `Unit` results);
/// - `reuse = false` lowers FBIP `DropReuse` to a plain drop (fresh allocation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmitConfig {
    pub mode: EmitMode,
    pub stats: bool,
    pub reuse: bool,
    /// v0.4: functions this unit defines with external linkage under the
    /// given package-prefixed C name (the functions of a package object).
    /// A function that is not [`linkable_syms`]-eligible, or that this
    /// unit has to emit in another shape (continuation frames, tail
    /// requests, TRMC), stays `static`; [`LinkReport::provided`] lists
    /// what was actually exported.
    pub link_export: BTreeMap<Sym, String>,
    /// v0.4: functions whose bodies come from another object, as
    /// `(external C name, expected C prototype)`. The unit declares them
    /// `extern` and emits no body, but only when the prototype it computes
    /// itself is the same and the function is eligible here too; otherwise
    /// it compiles its own `static` copy (never a mismatched call).
    pub link_import: BTreeMap<Sym, (String, String)>,
}

impl EmitConfig {
    pub fn new(mode: EmitMode) -> Self {
        Self {
            mode,
            stats: false,
            reuse: true,
            link_export: BTreeMap::new(),
            link_import: BTreeMap::new(),
        }
    }
}

/// What [`emit_c11_linked`] did with the cross-object functions.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LinkReport {
    /// `(function, external C name, C prototype)` defined with external linkage.
    pub provided: Vec<(Sym, String, String)>,
    /// `(function, external C name)` declared `extern` (no body emitted).
    pub imported: Vec<(Sym, String)>,
}

/// Is `rep` a plain scalar carried by value in the same C type in every
/// translation unit (no layout, descriptor or image dependence)?
fn link_scalar(rep: Rep) -> bool {
    matches!(
        rep,
        Rep::Unit | Rep::I64 | Rep::F64 | Rep::I32 | Rep::F32 | Rep::U8 | Rep::Bool | Rep::I8 | Rep::I16 | Rep::U16 | Rep::U32 | Rep::U64 | Rep::Char
    )
}

/// v0.4 separate compilation: the functions of `lir` whose compiled code is
/// independent of the translation unit's image, so one object file can
/// define them for another unit's callers. Such a function takes and
/// returns only scalars (plus the leading evidence word), holds only scalar
/// or evidence values, performs no effect, allocates nothing, installs no
/// handler, reads no global, takes no part in a merged tail cycle or
/// `@tco` loop, tail-calls only itself, and calls only primitives and other
/// such functions. Descriptor ids, handler ids, global slots and closure
/// layouts are per-unit numbering, so anything that touches them stays in
/// the unit that numbered them.
pub fn linkable_syms(lir: &Lir) -> BTreeSet<Sym> {
    let mut cand: BTreeSet<Sym> = BTreeSet::new();
    for (sym, fun) in &lir.funcs {
        let sig = &lir.sigs[fun.sig.index()];
        if lir.tco.contains(sym) || lir.tail_cycles.contains_key(sym) || !sig.unique_params.is_empty() {
            continue;
        }
        let params_ok = sig.params.iter().enumerate().all(|(i, p)| link_scalar(p.rep) || (i == 0 && p.rep == Rep::Evidence));
        if !params_ok || !link_scalar(sig.result.rep) {
            continue;
        }
        if fun.vals.iter().any(|v| !link_scalar(v.rep) && v.rep != Rep::Evidence) {
            continue;
        }
        let ops_ok = fun.blocks.iter().all(|b| {
            b.insts.iter().all(|(_, op, _)| {
                matches!(op, Op::Const(_) | Op::Pure(..) | Op::Borrow(_) | Op::Dup(_) | Op::Drop(_) | Op::Call(Target::Direct(_) | Target::Prim(_), _))
            }) && match &b.end.0 {
                Term::Jump(_) | Term::Branch(..) | Term::Switch(..) | Term::Return(_) | Term::Trap(..) => true,
                Term::Invoke { callee: Target::Direct(_) | Target::Prim(_), suspend: None, .. } => true,
                Term::TailCall(Target::Direct(t), _) => t == sym,
                _ => false,
            }
        });
        if ops_ok {
            cand.insert(sym.clone());
        }
    }
    // Callees must be eligible too (greatest fixpoint).
    loop {
        let drop: Vec<Sym> = cand
            .iter()
            .filter(|s| {
                lir.funcs[*s].blocks.iter().any(|b| {
                    let call_bad = b.insts.iter().any(|(_, op, _)| matches!(op, Op::Call(Target::Direct(t), _) if !cand.contains(t)));
                    let term_bad = matches!(&b.end.0, Term::Invoke { callee: Target::Direct(t), .. } if !cand.contains(t));
                    call_bad || term_bad
                })
            })
            .cloned()
            .collect();
        if drop.is_empty() {
            break;
        }
        for s in drop {
            cand.remove(&s);
        }
    }
    cand
}

/// Emit with native CLI semantics plus v0.4 cross-object linkage
/// ([`EmitConfig::link_export`] / [`EmitConfig::link_import`]).
pub fn emit_c11_linked(lir: &Lir, exports: &[Sym], config: &EmitConfig) -> Result<(String, LinkReport), Vec<String>> {
    let mut report = LinkReport::default();
    let c = emit_c11_core(lir, exports, config.mode.clone(), Some(config.clone()), Some(&mut report))?;
    Ok((c, report))
}

/// Gate LIR through `verify_lir_for_emission` and emit a self-contained C11
/// translation unit targeting `runtime_v2.h` / `runtime_v2.c` (legacy test-harness
/// semantics: `main` prints the entry result, traps exit 3).
pub fn emit_c11(lir: &Lir, exports: &[Sym], mode: EmitMode) -> Result<String, Vec<String>> {
    emit_c11_impl(lir, exports, mode, None)
}

/// Emit with native CLI semantics (see [`EmitConfig`]).
pub fn emit_c11_with_config(
    lir: &Lir,
    exports: &[Sym],
    config: &EmitConfig,
) -> Result<String, Vec<String>> {
    emit_c11_impl(lir, exports, config.mode.clone(), Some(config.clone()))
}

/// True when `sig` is `(Evidence)` or `()`: an entry/export may take the root
/// (empty) evidence, so unhandled host effects run natively.
fn takes_root_evidence(sig: &Signature) -> bool {
    sig.params.first() == Some(&Val::copy(Rep::Evidence))
}

fn emit_c11_impl(
    lir: &Lir,
    exports: &[Sym],
    mode: EmitMode,
    config: Option<EmitConfig>,
) -> Result<String, Vec<String>> {
    emit_c11_core(lir, exports, mode, config, None)
}

fn emit_c11_core(
    lir: &Lir,
    exports: &[Sym],
    mode: EmitMode,
    config: Option<EmitConfig>,
    link_report: Option<&mut LinkReport>,
) -> Result<String, Vec<String>> {
    // Mandatory verified-LIR gate (also rejects general suspension with E_NATIVE_UNSUPPORTED).
    verify_lir_for_emission(lir)?;

    let mut errors = Vec::new();
    if let EmitMode::Exe { ref entry } = mode {
        match lir.funcs.get(entry) {
            None => errors.push(format!("unknown entry function {entry:?}")),
            Some(fun) => {
                let sig = &lir.sigs[fun.sig.index()];
                let n_user = sig.params.len() - usize::from(takes_root_evidence(sig));
                if n_user != 0 {
                    errors.push(format!(
                        "Exe entry function {entry:?} must take 0 parameters, found {}",
                        sig.params.len()
                    ));
                }
            }
        }
    }

    let mut export_names = Vec::with_capacity(exports.len());
    let mut seen_export_names = BTreeSet::new();
    for sym in exports {
        let Some(fun) = lir.funcs.get(sym) else {
            errors.push(format!("unknown exported function {sym:?}"));
            continue;
        };
        let sig = &lir.sigs[fun.sig.index()];
        // F4: Public C ABI adapters cannot verify context-local / non-foreign ownership
        // preconditions with kt_unique() alone; reject unique_params exports explicitly.
        if !sig.unique_params.is_empty() {
            errors.push(format!(
                "cannot export function {sym:?} with unique_params {:?} in C ABI export (kt_unique does not prove context-local ownership)",
                sig.unique_params
            ));
        }
        if sig.params.iter().any(|v| v.rep == Rep::Prompt) {
            errors.push(format!(
                "cannot export prompt-taking handler clause {sym:?} in C ABI export"
            ));
        }
        if sig.params.iter().skip(1).any(|v| v.rep == Rep::Evidence) {
            errors.push(format!("cannot export evidence-taking function {sym:?} in C ABI export"));
        }
        if config.is_some() {
            for p in sig.params.iter().skip(usize::from(takes_root_evidence(sig))).chain([&sig.result]) {
                if let Err(e) = crate::bindgen::abi_ty_from_lir(lir, *p) {
                    errors.push(format!("cannot export {sym:?}: {e}"));
                }
            }
            if sig.params.iter().any(|p| p.rep == Rep::Unit) {
                errors.push(format!("cannot export {sym:?}: Unit parameters have no C ABI"));
            }
        }
        match validate_export_suffix(sym) {
            Ok(cname) => {
                if !seen_export_names.insert(cname.clone()) {
                    errors.push(format!("duplicate export symbol name `{cname}`"));
                }
                export_names.push((sym.clone(), cname));
            }
            Err(msg) => errors.push(msg),
        }
    }

    // F8: Validate complete C11 identifier namespace for all external symbols.
    let mut extern_cnames = BTreeMap::new();
    let mut seen_extern_names = BTreeSet::new();
    for sym in lir.externs.keys() {
        // v1.2 Wave 3: an `extern "C"` thunk (`kt_x_<n>`) is a static
        // function this unit defines; the C symbol it calls is checked here.
        if let Some(i) = crate::ffi::thunk_index(&raw_symbol_name(sym)) {
            match lir.ffi.externs.get(i) {
                Some(x) => {
                    if let Err(msg) = validate_c_symbol("extern", &x.c_symbol) {
                        errors.push(msg);
                    }
                    for t in x.handles() {
                        if let Err(msg) = validate_c_symbol("drop", &t.drop) {
                            errors.push(msg);
                        }
                    }
                    extern_cnames.insert(sym.clone(), crate::ffi::thunk_name(i));
                }
                None => errors.push(format!("extern thunk {sym:?} has no foreign signature")),
            }
            continue;
        }
        match validate_extern_c_name(sym) {
            Ok(cname) => {
                if !seen_extern_names.insert(cname.clone()) {
                    errors.push(format!("duplicate extern symbol name `{cname}`"));
                }
                extern_cnames.insert(sym.clone(), cname);
            }
            Err(msg) => errors.push(msg),
        }
    }

    // Validate layout boxing compatibility (Pod/Dual boxed cells must satisfy align <= 64).
    for (i, fun) in lir.funcs.values().enumerate() {
        for block in &fun.blocks {
            for (_, op, _) in &block.insts {
                if let Op::Box(k, _) | Op::Unbox(k, _) = op {
                    let d = &lir.layouts[k.index()];
                    if d.kind.is_pod() && d.align > 64 {
                        errors.push(format!(
                            "function #{i}: cannot box/unbox POD layout {} with align {} > 64",
                            k.0, d.align
                        ));
                    }
                }
            }
        }
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    let mut emitter = Emitter::new(lir, extern_cnames, export_names, mode);
    emitter.config = config;
    emitter.resolve_linkage();
    emitter.emit_unit()?;
    if let Some(r) = link_report {
        r.provided = emitter.link_provided.iter().map(|(s, (n, p))| (s.clone(), n.clone(), p.clone())).collect();
        r.imported = emitter.link_imported.iter().map(|(s, n)| (s.clone(), n.clone())).collect();
    }
    Ok(emitter.out)
}

/// Complete list of all 44 ISO/IEC 9899:2011 (C11) keywords (§6.4.1).
const C11_KEYWORDS: &[&str] = &[
    "auto",
    "break",
    "case",
    "char",
    "const",
    "continue",
    "default",
    "do",
    "double",
    "else",
    "enum",
    "extern",
    "float",
    "for",
    "goto",
    "if",
    "inline",
    "int",
    "long",
    "register",
    "restrict",
    "return",
    "short",
    "signed",
    "sizeof",
    "static",
    "struct",
    "switch",
    "typedef",
    "union",
    "unsigned",
    "void",
    "volatile",
    "while",
    "_Alignas",
    "_Alignof",
    "_Atomic",
    "_Bool",
    "_Complex",
    "_Generic",
    "_Imaginary",
    "_Noreturn",
    "_Static_assert",
    "_Thread_local",
];

/// Standard C11 / POSIX identifiers, macros, and library symbols reserved in the C namespace.
const C_STDLIB_AND_MACRO_SYMBOLS: &[&str] = &[
    // C11 standard macros, types, and convenience keywords
    "BUFSIZ",
    "EOF",
    "FILENAME_MAX",
    "FOPEN_MAX",
    "L_tmpnam",
    "TMP_MAX",
    "NULL",
    "RAND_MAX",
    "CLOCKS_PER_SEC",
    "TIME_UTC",
    "NAN",
    "INFINITY",
    "DECIMAL_DIG",
    "HUGE",
    "HUGE_VAL",
    "HUGE_VALF",
    "HUGE_VALL",
    "MAXFLOAT",
    "true",
    "false",
    "bool",
    "alignas",
    "alignof",
    "offsetof",
    "noreturn",
    "thread_local",
    "static_assert",
    "complex",
    "imaginary",
    "I",
    "setjmp",
    "longjmp",
    "sigsetjmp",
    "siglongjmp",
    "jmp_buf",
    "sigjmp_buf",
    "alloca",
    "stdin",
    "stdout",
    "stderr",
    "errno",
    "FILE",
    "DIR",
    "memory_order",
    "atomic_flag",
    "kill_dependency",
    "math_errhandling",
    "fpclassify",
    "isfinite",
    "isinf",
    "isnan",
    "isnormal",
    "signbit",
    "isgreater",
    "isgreaterequal",
    "isless",
    "islessequal",
    "islessgreater",
    "isunordered",
    // <stdio.h>
    "remove",
    "rename",
    "tmpfile",
    "tmpnam",
    "fclose",
    "fflush",
    "fopen",
    "freopen",
    "setbuf",
    "setvbuf",
    "fprintf",
    "fscanf",
    "printf",
    "scanf",
    "snprintf",
    "sprintf",
    "sscanf",
    "vfprintf",
    "vfscanf",
    "vprintf",
    "vscanf",
    "vsnprintf",
    "vsprintf",
    "vsscanf",
    "fgetc",
    "fgets",
    "fputc",
    "fputs",
    "getc",
    "getchar",
    "putc",
    "putchar",
    "puts",
    "ungetc",
    "fread",
    "fwrite",
    "fgetpos",
    "fseek",
    "fsetpos",
    "ftell",
    "rewind",
    "clearerr",
    "feof",
    "ferror",
    "perror",
    "fileno",
    "fdopen",
    "popen",
    "pclose",
    "dprintf",
    "vdprintf",
    "getline",
    "getdelim",
    "asprintf",
    "vasprintf",
    // <stdlib.h>
    "atof",
    "atoi",
    "atol",
    "atoll",
    "strtod",
    "strtof",
    "strtold",
    "strtol",
    "strtoll",
    "strtoul",
    "strtoull",
    "rand",
    "srand",
    "aligned_alloc",
    "calloc",
    "free",
    "malloc",
    "realloc",
    "abort",
    "atexit",
    "at_quick_exit",
    "exit",
    "getenv",
    "quick_exit",
    "system",
    "bsearch",
    "qsort",
    "abs",
    "labs",
    "llabs",
    "div",
    "ldiv",
    "lldiv",
    "mblen",
    "mbtowc",
    "wctomb",
    "mbstowcs",
    "wcstombs",
    "posix_memalign",
    "setenv",
    "unsetenv",
    "mkstemp",
    "realpath",
    // <string.h>
    "memcpy",
    "memmove",
    "strcpy",
    "strncpy",
    "strcat",
    "strncat",
    "memcmp",
    "strcmp",
    "strcoll",
    "strncmp",
    "strxfrm",
    "memchr",
    "strchr",
    "strcspn",
    "strpbrk",
    "strrchr",
    "strspn",
    "strstr",
    "strtok",
    "memset",
    "strerror",
    "strlen",
    "strnlen",
    "strdup",
    "strndup",
    "strtok_r",
    "strerror_r",
    "stpcpy",
    "stpncpy",
    "memccpy",
    "bzero",
    "bcopy",
    "bcmp",
    "index",
    "rindex",
    "ffs",
    // <inttypes.h>
    "imaxabs",
    "imaxdiv",
    "strtoimax",
    "strtoumax",
    "wcstoimax",
    "wcstoumax",
    // <math.h>
    "acos",
    "acosf",
    "acosl",
    "asin",
    "asinf",
    "asinl",
    "atan",
    "atanf",
    "atanl",
    "atan2",
    "atan2f",
    "atan2l",
    "cos",
    "cosf",
    "cosl",
    "sin",
    "sinf",
    "sinl",
    "tan",
    "tanf",
    "tanl",
    "acosh",
    "acoshf",
    "acoshl",
    "asinh",
    "asinhf",
    "asinhl",
    "atanh",
    "atanhf",
    "atanhl",
    "cosh",
    "coshf",
    "coshl",
    "sinh",
    "sinhf",
    "sinhl",
    "tanh",
    "tanhf",
    "tanhl",
    "exp",
    "expf",
    "expl",
    "exp2",
    "exp2f",
    "exp2l",
    "expm1",
    "expm1f",
    "expm1l",
    "frexp",
    "frexpf",
    "frexpl",
    "ilogb",
    "ilogbf",
    "ilogbl",
    "ldexp",
    "ldexpf",
    "ldexpl",
    "log",
    "logf",
    "logl",
    "log10",
    "log10f",
    "log10l",
    "log1p",
    "log1pf",
    "log1pl",
    "log2",
    "log2f",
    "log2l",
    "logb",
    "logbf",
    "logbl",
    "modf",
    "modff",
    "modfl",
    "scalbn",
    "scalbnf",
    "scalbnl",
    "scalbln",
    "scalblnf",
    "scalblnl",
    "cbrt",
    "cbrtf",
    "cbrtl",
    "fabs",
    "fabsf",
    "fabsl",
    "hypot",
    "hypotf",
    "hypotl",
    "pow",
    "powf",
    "powl",
    "sqrt",
    "sqrtf",
    "sqrtl",
    "erf",
    "erff",
    "erfl",
    "erfc",
    "erfcf",
    "erfcl",
    "lgamma",
    "lgammaf",
    "lgammal",
    "tgamma",
    "tgammaf",
    "tgammal",
    "ceil",
    "ceilf",
    "ceill",
    "floor",
    "floorf",
    "floorl",
    "nearbyint",
    "nearbyintf",
    "nearbyintl",
    "rint",
    "rintf",
    "rintl",
    "lrint",
    "lrintf",
    "lrintl",
    "llrint",
    "llrintf",
    "llrintl",
    "round",
    "roundf",
    "roundl",
    "lround",
    "lroundf",
    "lroundl",
    "llround",
    "llroundf",
    "llroundl",
    "trunc",
    "truncf",
    "truncl",
    "fmod",
    "fmodf",
    "fmodl",
    "remainder",
    "remainderf",
    "remainderl",
    "remquo",
    "remquof",
    "remquol",
    "copysign",
    "copysignf",
    "copysignl",
    "nan",
    "nanf",
    "nanl",
    "nextafter",
    "nextafterf",
    "nextafterl",
    "nexttoward",
    "nexttowardf",
    "nexttowardl",
    "fdim",
    "fdimf",
    "fdiml",
    "fmax",
    "fmaxf",
    "fmaxl",
    "fmin",
    "fminf",
    "fminl",
    "fma",
    "fmaf",
    "fmal",
    "j0",
    "j1",
    "jn",
    "y0",
    "y1",
    "yn",
    "gamma",
    "signgam",
    // <signal.h>, <time.h>, <unistd.h>, <fcntl.h>
    "signal",
    "raise",
    "kill",
    "time",
    "clock",
    "difftime",
    "mktime",
    "asctime",
    "ctime",
    "gmtime",
    "localtime",
    "strftime",
    "timespec_get",
    "nanosleep",
    "sleep",
    "usleep",
    "read",
    "write",
    "open",
    "close",
    "lseek",
    "pipe",
    "dup",
    "dup2",
    "fork",
    "execve",
    "wait",
    "waitpid",
    "getpid",
    "getppid",
];

const RESERVED_PREFIXES: &[&str] = &["kt_", "KT_", "K_", "Kt", "ker_", "Ker_", "KER_"];

fn is_reserved_prefix(name: &str) -> bool {
    RESERVED_PREFIXES.iter().any(|p| name.starts_with(p))
}

fn is_all_upper_or_digit_or_underscore(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

/// Comprehensive C11 (§7.1.3 / §7.31) + POSIX reserved-namespace guard.
fn is_reserved_c11_posix_name(name: &str) -> bool {
    if C_STDLIB_AND_MACRO_SYMBOLS.contains(&name) {
        return true;
    }
    // POSIX reserves all `*_t` typedef names (int*_t, uint*_t, size_t, ssize_t, ptrdiff_t, etc.).
    if name.ends_with("_t") {
        return true;
    }
    // Reject all-UPPERCASE identifiers containing `_` (C11/POSIX header macro namespace).
    if name.contains('_')
        && name.bytes().any(|b| b.is_ascii_uppercase())
        && is_all_upper_or_digit_or_underscore(name)
    {
        return true;
    }
    const RESERVED_STD_PREFIXES: &[&str] = &[
        "INT",
        "UINT",
        "PTRDIFF_",
        "SIZE_",
        "RSIZE_",
        "SIG_",
        "WCHAR_",
        "WINT_",
        "FLT_",
        "DBL_",
        "LDBL_",
        "FP_",
        "MATH_",
        "HUGE_",
        "CHAR_",
        "SCHAR_",
        "UCHAR_",
        "SHRT_",
        "USHRT_",
        "LONG_",
        "ULONG_",
        "LLONG_",
        "ULLONG_",
        "MB_",
        "LC_",
        "FE_",
        "ATOMIC_",
        "MEMORY_ORDER_",
        "PTHREAD_",
        "O_",
        "F_",
        "S_",
        "SEEK_",
        "EXIT_",
        "TIME_",
        "L_",
        "POSIX_",
        "STDC_",
        "va_",
        "atomic_",
        "memory_order",
        "pthread_",
        "cnd_",
        "mtx_",
        "thrd_",
        "tss_",
        "sched_",
        "struct_",
    ];
    if RESERVED_STD_PREFIXES.iter().any(|p| name.starts_with(p)) {
        return true;
    }
    // C11 §7.31.4 <inttypes.h>: PRI* and SCN* format-specifier macro families.
    if let Some(rest) = name
        .strip_prefix("PRI")
        .or_else(|| name.strip_prefix("SCN"))
    {
        if rest
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        {
            return true;
        }
    }
    // C11 §7.31.7 <signal.h>: SIG[A-Z0-9_]* (SIGINT, SIGSEGV, SIGABRT, ...).
    if let Some(rest) = name.strip_prefix("SIG") {
        if is_all_upper_or_digit_or_underscore(rest) {
            return true;
        }
    }
    // C11 §7.31.3 <errno.h>: E[A-Z0-9]+ (EINVAL, ENOMEM, E2BIG, ...).
    if let Some(rest) = name.strip_prefix('E') {
        if !rest.is_empty()
            && rest
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        {
            return true;
        }
    }
    // C11 §7.31.2 <ctype.h> & §7.31.14 <wctype.h>: `is` / `to` followed by lowercase letter.
    // C11 §7.31.11 <stdlib.h> & §7.31.12 <string.h> & §7.31.13 <wchar.h>: `str`, `mem`, `wcs` + lowercase.
    // C11 §7.31.8 <stdatomic.h>: `memory_` + lowercase.
    const C11_LOWER_FAMILIES: &[&str] = &["is", "to", "str", "mem", "wcs", "memory_"];
    for fam in C11_LOWER_FAMILIES {
        if let Some(rest) = name.strip_prefix(fam) {
            if rest.bytes().next().is_some_and(|b| b.is_ascii_lowercase()) {
                return true;
            }
        }
    }
    // C11 §7.31.1 <complex.h>: reserved complex math functions (`cerf`, `cerfc`, `cexp2`,
    // `cexpm1`, `clog10`, `clog1p`, `clog2`, `clgamma`, `ctgamma`, plus `f`/`l` variants)
    // and standard <complex.h> / <wchar.h> / <fenv.h> / <locale.h> / <signal.h> / <time.h> / <uchar.h> names.
    const C11_COMPLEX_PREFIXES: &[&str] = &[
        "cerf", "cexp", "clog", "clgamma", "ctgamma", "cabs", "cacos", "casin", "catan",
        "ccos", "csin", "ctan", "cpow", "csqrt", "carg", "cimag", "conj", "cproj", "creal",
    ];
    for cp in C11_COMPLEX_PREFIXES {
        if name == *cp
            || name.strip_prefix(cp).is_some_and(|r| matches!(r, "f" | "l" | "c" | "cf" | "cl" | "h" | "hf" | "hl" | "2" | "2f" | "2l" | "m1" | "m1f" | "m1l" | "10" | "10f" | "10l" | "1p" | "1pf" | "1pl"))
        {
            return true;
        }
    }
    const C11_EXTRA_STDLIB_SYMBOLS: &[&str] = &[
        // <wchar.h> / <wctype.h>
        "fwide", "fwprintf", "fwscanf", "swprintf", "swscanf", "vfwprintf", "vfwscanf",
        "vswprintf", "vswscanf", "vwprintf", "vwscanf", "wprintf", "wscanf",
        "fgetwc", "fgetws", "fputwc", "fputws", "getwc", "getwchar", "putwc", "putwchar",
        "ungetwc", "btowc", "wctob", "mbsinit", "mbrlen", "mbrtowc", "wcrtomb",
        "mbsrtowcs", "wcsrtombs", "wmemchr", "wmemcmp", "wmemcpy", "wmemmove", "wmemset",
        "wctrans", "wctype",
        // <fenv.h>
        "feclearexcept", "fegetexceptflag", "feraiseexcept", "fesetexceptflag",
        "fetestexcept", "fegetround", "fesetround", "fegetenv", "feholdexcept",
        "fesetenv", "feupdateenv",
        // <locale.h> / <signal.h> / <time.h> / <uchar.h> / <stdlib.h> / <threads.h>
        "setlocale", "localeconv", "signal", "raise", "clock", "difftime", "mktime", "time",
        "asctime", "ctime", "gmtime", "localtime", "strftime", "timespec_get",
        "mbrtoc16", "c16rtomb", "mbrtoc32", "c32rtomb", "quick_exit", "at_quick_exit",
        "aligned_alloc", "call_once", "mblen", "mbtowc", "wctomb", "mbstowcs", "wcstombs",
        "bsearch", "qsort", "div", "ldiv", "lldiv", "abs", "labs", "llabs", "rand", "srand",
        "getenv", "system", "atexit", "atof", "atoi", "atol", "atoll",
        // <stdio.h> additions
        "remove", "rename", "tmpfile", "tmpnam", "fclose", "fflush", "fopen", "freopen",
        "setbuf", "setvbuf", "fprintf", "fscanf", "printf", "scanf", "snprintf", "sprintf",
        "sscanf", "vfprintf", "vfscanf", "vprintf", "vscanf", "vsnprintf", "vsprintf",
        "vsscanf", "fgetc", "fgets", "fputc", "fputs", "getc", "getchar", "putc", "putchar",
        "puts", "ungetc", "fread", "fwrite", "fgetpos", "fseek", "fsetpos", "ftell",
        "rewind", "clearerr", "feof", "ferror", "perror",
    ];
    if C11_EXTRA_STDLIB_SYMBOLS.contains(&name) {
        return true;
    }
    false
}

fn raw_symbol_name(sym: &Sym) -> String {
    let mut s = sym.2.path.join("_");
    if sym.2.disambiguator != 0 {
        let _ = write!(s, "_{}", sym.2.disambiguator);
    }
    s
}

fn validate_c11_ident_base(kind: &str, sym: &Sym, name: &str) -> Result<(), String> {
    if sym.2.path.is_empty() || sym.2.path.iter().any(|s| s.is_empty()) || name.is_empty() {
        return Err(format!("{kind} symbol {sym:?} produces empty C identifier"));
    }
    validate_c_symbol(kind, name)
}

/// v1.2: the C11 identifier rules every symbol Ker names in C must follow
/// (`extern "C"` symbols and `drop` functions too): ASCII, no leading `_`
/// or `__`, not a C11 keyword, not `main`, not the runtime's `kt_` (and
/// similar) prefixes, and not a C11/POSIX reserved library name (`malloc`,
/// `free`, `getenv`, `system`, ...).
pub(crate) fn validate_c_symbol(kind: &str, name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err(format!("{kind} symbol is empty"));
    }
    if name.starts_with('_') {
        return Err(format!(
            "{kind} symbol `{name}` uses reserved leading `_` C11 identifier"
        ));
    }
    if name.contains("__") {
        return Err(format!(
            "{kind} symbol `{name}` contains reserved `__` sequence"
        ));
    }
    let bytes = name.as_bytes();
    if !bytes[0].is_ascii_alphabetic()
        || !bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_')
    {
        return Err(format!(
            "{kind} symbol `{name}` is not a valid ASCII C11 identifier"
        ));
    }
    if C11_KEYWORDS.contains(&name) {
        return Err(format!(
            "{kind} symbol `{name}` conflicts with C11 keyword"
        ));
    }
    if name == "main" {
        return Err(format!(
            "{kind} symbol `main` conflicts with C entry point"
        ));
    }
    if is_reserved_prefix(name) {
        return Err(format!(
            "{kind} symbol `{name}` uses reserved runtime/emitter prefix"
        ));
    }
    if is_reserved_c11_posix_name(name) {
        return Err(format!(
            "{kind} symbol `{name}` conflicts with C11/POSIX reserved header namespace"
        ));
    }
    Ok(())
}

fn validate_extern_c_name(sym: &Sym) -> Result<String, String> {
    let name = raw_symbol_name(sym);
    validate_c11_ident_base("extern", sym, &name)?;
    Ok(name)
}

fn validate_export_suffix(sym: &Sym) -> Result<String, String> {
    let name = raw_symbol_name(sym);
    validate_c11_ident_base("export", sym, &name)?;
    Ok(name)
}

/// Sanitize an internal function suffix for `kt_fn_{idx}_{short}` so it NEVER
/// produces `__`, leading `_`, or non-ASCII characters.
fn sanitize_internal_suffix(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_underscore = true; // also strips leading '_'
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_underscore = false;
        } else if !prev_underscore {
            out.push('_');
            prev_underscore = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        out.push_str("fn");
    }
    out
}

fn size_align(lir: &Lir, r: Rep) -> (u32, u32) {
    match r {
        Rep::Unit => (0, 1),
        Rep::Bool | Rep::U8 | Rep::I8 => (1, 1),
        Rep::I16 | Rep::U16 => (2, 2),
        Rep::I32 | Rep::F32 | Rep::U32 | Rep::Char => (4, 4),
        Rep::U64
        | Rep::I64
        | Rep::F64
        | Rep::Ref(_)
        | Rep::Evidence
        | Rep::Prompt
        | Rep::Token(_)
        | Rep::FnPtr(_) => (8, 8),
        Rep::Erased => (16, 8),
        Rep::Pod(k) => {
            let d = &lir.layouts[k.index()];
            (d.size, d.align)
        }
    }
}

/// Strict-C11 string literal for arbitrary bytes (octal escapes never merge with
/// following digits; `?` is escaped against trigraphs).
fn c_string_literal(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() + 2);
    s.push('"');
    for &b in bytes {
        match b {
            b'"' => s.push_str("\\\""),
            b'\\' => s.push_str("\\\\"),
            b'?' => s.push_str("\\?"),
            0x20..=0x7e => s.push(b as char),
            _ => {
                let _ = write!(s, "\\{b:03o}");
            }
        }
    }
    s.push('"');
    s
}

fn is_zst(lir: &Lir, r: Rep) -> bool {
    size_align(lir, r).0 == 0
}

struct FinSite {
    id: usize,
    target: Target,
    args: Vec<V>,
}

/// Straight-line statements emitted before a basic-block boundary is
/// forced. Unoptimized compilation is quadratic in the length of a basic
/// block (clang's GlobalISel localizer and post-legalizer lowering scan the
/// block for every constant and stack address), so 12,000 `let`s in one
/// block took six seconds to compile at `-O0`.
const BLOCK_STATEMENTS: usize = 32;

/// The `kt_c11_dev_*` wrappers behind `RtOp::Device` (see
/// [`Emitter::emit_device_support`]) over the frozen `rt_device.h` ABI:
/// session and program tables, and device tensors as reference-counted
/// `KtDevBox` runtime objects. Each status-returning wrapper gives `0` or
/// a `DeviceError` tag and leaves its result in a take slot.
const DEVICE_C_HELPERS: &str = r#"/* A device tensor's reference: the payload of exactly one KtDevBox. The box
 * releases it when its count reaches zero; a session's close releases the
 * device tensors still alive on it first (and leaves each record, emptied,
 * to its box), so dropping a box before or after its session closes is
 * safe and nothing is released twice.
 *
 * v1.2: KtC11Dev hangs off KtCtx::device_state (via kt_device_ctx_get_aux /
 * kt_device_ctx_set_aux) instead of _Thread_local, so multiple KtCtx* instances
 * on one thread never interfere and all memory drains cleanly on trap/ctx_free. */
typedef struct KtC11DevRef { KtDeviceTensor *t; int64_t sess; struct KtC11DevRef *prev, *next; } KtC11DevRef;
typedef struct { KtDeviceProgram *p; int64_t sess; size_t spec; } KtC11DevProg;
typedef struct {
    KtDeviceSession **sess; size_t nsess, capsess;
    KtC11DevRef *refs;
    KtC11DevProg *prog; size_t nprog, capprog;
    int64_t take_handle;
    KtHeader *take_err;
    KtTensor *take_tensor;
    KtDevBox *take_dev;
    KtValue *take_out; size_t ntake_out, captake_out;
    KtDeviceTensor **run_in; KtDeviceTensor **run_out; KtDevBox **run_box; uint8_t *run_owned; size_t caprun_in, caprun_out;
} KtC11Dev;
static void kt_c11_dev_drain_cb(KtCtx *kt_ctx, void *kt_aux, int kt_is_ctx_free) {
    (void)kt_is_ctx_free;
    KtC11Dev *kt_d = (KtC11Dev *)kt_aux;
    if (!kt_d) return;
    while (kt_d->refs) {
        KtC11DevRef *kt_r = kt_d->refs;
        kt_d->refs = kt_r->next;
        if (kt_r->t) kt_dev_tensor_drop(kt_ctx, kt_r->t);
        free(kt_r);
    }
    free(kt_d->sess);
    free(kt_d->prog);
    free(kt_d->take_out);
    free(kt_d->run_in);
    free(kt_d->run_out);
    free(kt_d);
}
static KtC11Dev *kt_c11_dev_get(KtCtx *kt_ctx) {
    KtC11Dev *kt_d = (KtC11Dev *)kt_device_ctx_get_aux(kt_ctx);
    if (!kt_d) {
        kt_device_register_pins(kt_ctx, kt_c11_device_pins, KT_C11_NPINS);
        kt_d = (KtC11Dev *)calloc(1u, sizeof *kt_d);
        if (!kt_d) kt_trap(kt_ctx, KT_ERR_OOM, 0U, "device: out of memory");
        kt_device_ctx_set_aux(kt_ctx, kt_d, kt_c11_dev_drain_cb);
    }
    return kt_d;
}
static void *kt_c11_dev_grow(KtCtx *kt_ctx, void *kt_p, size_t *kt_cap, size_t kt_need, size_t kt_elem) {
    if (kt_need <= *kt_cap) return kt_p;
    size_t kt_n = *kt_cap ? *kt_cap : 16;
    while (kt_n < kt_need) kt_n *= 2;
    void *kt_q = realloc(kt_p, kt_n * kt_elem);
    if (!kt_q) kt_trap(kt_ctx, KT_ERR_OOM, 0U, "device: out of memory");
    *kt_cap = kt_n;
    return kt_q;
}
static int64_t kt_c11_dev_fail(KtCtx *kt_ctx, KtC11Dev *kt_d, int32_t kt_st, KtHeader *kt_err, const char *kt_why) {
    if (kt_d->take_err) kt_drop(kt_ctx, kt_d->take_err);
    kt_d->take_err = kt_err ? kt_err : &kt_str_new(kt_ctx, kt_why, strlen(kt_why))->h;
    return (int64_t)(kt_st >= 1 && kt_st <= 6 ? kt_st : KT_DEV_ERR_PLUGIN);
}
static KtDeviceSession *kt_c11_dev_session(const KtC11Dev *kt_d, int64_t kt_h) {
    if (!kt_d || kt_h < 0 || (size_t)kt_h >= kt_d->nsess) return NULL;
    return kt_d->sess[kt_h];
}
static void kt_c11_dev_unlink(KtC11Dev *kt_d, KtC11DevRef *kt_r) {
    if (kt_r->prev) kt_r->prev->next = kt_r->next;
    else if (kt_d) kt_d->refs = kt_r->next;
    if (kt_r->next) kt_r->next->prev = kt_r->prev;
    kt_r->prev = kt_r->next = NULL;
}
/* The KtDevBox drop function: the box's count reached zero. */
static void kt_c11_dev_drop_cb(KtCtx *kt_ctx, void *kt_payload) {
    KtC11DevRef *kt_r = (KtC11DevRef *)kt_payload;
    if (kt_r->t) kt_dev_tensor_drop(kt_ctx, kt_r->t);
    kt_r->t = NULL;
    KtC11Dev *kt_d = (KtC11Dev *)kt_device_ctx_get_aux(kt_ctx);
    kt_c11_dev_unlink(kt_d, kt_r);
    free(kt_r);
}
/* A box owning the (one) reference kt_t of a device tensor on session kt_h. */
static KtDevBox *kt_c11_dev_box(KtCtx *kt_ctx, KtC11Dev *kt_d, int64_t kt_h, KtDeviceTensor *kt_t) {
    KtC11DevRef *kt_r = (KtC11DevRef *)malloc(sizeof *kt_r);
    if (!kt_r) {
        kt_dev_tensor_drop(kt_ctx, kt_t);
        kt_trap(kt_ctx, KT_ERR_OOM, 0U, "device: out of memory");
    }
    kt_r->t = kt_t;
    kt_r->sess = kt_h;
    kt_r->prev = NULL;
    kt_r->next = kt_d->refs;
    if (kt_d->refs) kt_d->refs->prev = kt_r;
    kt_d->refs = kt_r;
    return kt_dev_box_new(kt_ctx, kt_r, kt_c11_dev_drop_cb, kt_h);
}
/* The device tensor of box kt_b if it is alive on session kt_h. */
static KtDeviceTensor *kt_c11_dev_tensor(const KtDevBox *kt_b, int64_t kt_h) {
    const KtC11DevRef *kt_r = kt_b ? (const KtC11DevRef *)kt_b->payload : NULL;
    return kt_r && kt_r->t && kt_r->sess == kt_h ? kt_r->t : NULL;
}
KT_MAYBE_UNUSED static int64_t kt_c11_dev_open(KtCtx *kt_ctx, const void *kt_name) {
    KtC11Dev *kt_d = kt_c11_dev_get(kt_ctx);
    KtDeviceSession *kt_s = NULL;
    KtHeader *kt_err = NULL;
    int32_t kt_st = kt_device_open(kt_ctx, kt_sdata(kt_name), &kt_s, &kt_err);
    if (kt_st != KT_DEV_ERR_OK || !kt_s) return kt_c11_dev_fail(kt_ctx, kt_d, kt_st ? kt_st : KT_DEV_ERR_UNAVAILABLE, kt_err, "device::open failed");
    kt_d->sess = kt_c11_dev_grow(kt_ctx, kt_d->sess, &kt_d->capsess, kt_d->nsess + 1, sizeof *kt_d->sess);
    kt_d->sess[kt_d->nsess] = kt_s;
    kt_d->take_handle = (int64_t)kt_d->nsess++;
    return 0;
}
KT_MAYBE_UNUSED static uint8_t kt_c11_dev_close(KtCtx *kt_ctx, int64_t kt_h) {
    KtC11Dev *kt_d = kt_c11_dev_get(kt_ctx);
    KtDeviceSession *kt_s = kt_c11_dev_session(kt_d, kt_h);
    if (!kt_s) return (uint8_t)0;
    /* Device tensors still referenced from Ker values: release them now (the
     * session frees its buffers); their boxes keep the emptied records. */
    for (KtC11DevRef *kt_r = kt_d->refs; kt_r; kt_r = kt_r->next) {
        if (kt_r->t && kt_r->sess == kt_h) {
            kt_dev_tensor_drop(kt_ctx, kt_r->t);
            kt_r->t = NULL;
        }
    }
    for (size_t kt_i = 0; kt_i < kt_d->nprog; kt_i++) {
        KtC11DevProg *kt_e = &kt_d->prog[kt_i];
        if (kt_e->p && kt_e->sess == kt_h) {
            kt_device_program_release(kt_ctx, kt_e->p);
            kt_e->p = NULL;
        }
    }
    kt_d->sess[kt_h] = NULL;
    kt_device_close(kt_ctx, kt_s);
    return (uint8_t)0;
}
KT_MAYBE_UNUSED static int64_t kt_c11_dev_take_handle(KtCtx *kt_ctx) {
    KtC11Dev *kt_d = kt_c11_dev_get(kt_ctx);
    return kt_d->take_handle;
}
KT_MAYBE_UNUSED static KtHeader *kt_c11_dev_take_err(KtCtx *kt_ctx) {
    KtC11Dev *kt_d = kt_c11_dev_get(kt_ctx);
    KtHeader *kt_e = kt_d->take_err;
    kt_d->take_err = NULL;
    return kt_e ? kt_e : &kt_str_new(kt_ctx, "", 0)->h;
}
KT_MAYBE_UNUSED static KtHeader *kt_c11_dev_take_tensor(KtCtx *kt_ctx) {
    KtC11Dev *kt_d = kt_c11_dev_get(kt_ctx);
    KtTensor *kt_t = kt_d->take_tensor;
    kt_d->take_tensor = NULL;
    if (!kt_t) kt_trap(kt_ctx, KT_ERR_INVALID, 0U, "device: no downloaded tensor");
    return &kt_t->h;
}
KT_MAYBE_UNUSED static KtHeader *kt_c11_dev_take_dev(KtCtx *kt_ctx) {
    KtC11Dev *kt_d = kt_c11_dev_get(kt_ctx);
    KtDevBox *kt_b = kt_d->take_dev;
    kt_d->take_dev = NULL;
    if (!kt_b) kt_trap(kt_ctx, KT_ERR_INVALID, 0U, "device: no uploaded tensor");
    return &kt_b->h;
}
KT_MAYBE_UNUSED static KtHeader *kt_c11_dev_take_outputs(KtCtx *kt_ctx) {
    KtC11Dev *kt_d = kt_c11_dev_get(kt_ctx);
    size_t kt_n = kt_d->ntake_out;
    kt_d->ntake_out = 0;
    KtStorage *kt_a = kt_array_new_val(kt_ctx, NULL, 0U);
    for (size_t kt_i = 0; kt_i < kt_n; kt_i++) kt_a = kt_array_push_val(kt_ctx, kt_a, kt_d->take_out[kt_i]);
    return &kt_a->h;
}
KT_MAYBE_UNUSED static int64_t kt_c11_dev_upload(KtCtx *kt_ctx, int64_t kt_h, const void *kt_x) {
    KtC11Dev *kt_d = kt_c11_dev_get(kt_ctx);
    KtDeviceSession *kt_s = kt_c11_dev_session(kt_d, kt_h);
    if (!kt_s) return kt_c11_dev_fail(kt_ctx, kt_d, KT_DEV_ERR_LOST, NULL, "the device session is closed");
    KtDeviceTensor *kt_t = NULL;
    KtHeader *kt_err = NULL;
    int32_t kt_st = kt_device_upload(kt_ctx, kt_s, (const KtTensor *)kt_x, &kt_t, &kt_err);
    if (kt_st != KT_DEV_ERR_OK || !kt_t) return kt_c11_dev_fail(kt_ctx, kt_d, kt_st, kt_err, "device::to_device failed");
    if (kt_d->take_dev) kt_drop(kt_ctx, &kt_d->take_dev->h);
    kt_d->take_dev = kt_c11_dev_box(kt_ctx, kt_d, kt_h, kt_t);
    return 0;
}
KT_MAYBE_UNUSED static int64_t kt_c11_dev_download(KtCtx *kt_ctx, int64_t kt_h, const KtDevBox *kt_x) {
    KtC11Dev *kt_d = kt_c11_dev_get(kt_ctx);
    KtDeviceSession *kt_s = kt_c11_dev_session(kt_d, kt_h);
    if (!kt_s) return kt_c11_dev_fail(kt_ctx, kt_d, KT_DEV_ERR_LOST, NULL, "the device session is closed");
    KtDeviceTensor *kt_dt = kt_c11_dev_tensor(kt_x, kt_h);
    if (!kt_dt) return kt_c11_dev_fail(kt_ctx, kt_d, KT_DEV_ERR_LOST, NULL, "the device tensor belongs to a closed or another session");
    KtTensor *kt_t = NULL;
    KtHeader *kt_err = NULL;
    int32_t kt_st = kt_device_download(kt_ctx, kt_s, kt_dt, &kt_t, &kt_err);
    if (kt_st != KT_DEV_ERR_OK || !kt_t) return kt_c11_dev_fail(kt_ctx, kt_d, kt_st, kt_err, "device::to_host failed");
    if (kt_d->take_tensor) kt_drop(kt_ctx, &kt_d->take_tensor->h);
    kt_d->take_tensor = kt_t;
    return 0;
}
KT_MAYBE_UNUSED static int64_t kt_c11_dev_sync(KtCtx *kt_ctx, int64_t kt_h) {
    KtC11Dev *kt_d = kt_c11_dev_get(kt_ctx);
    KtDeviceSession *kt_s = kt_c11_dev_session(kt_d, kt_h);
    if (!kt_s) return kt_c11_dev_fail(kt_ctx, kt_d, KT_DEV_ERR_LOST, NULL, "the device session is closed");
    KtHeader *kt_err = NULL;
    int32_t kt_st = kt_device_sync(kt_ctx, kt_s, &kt_err);
    return kt_st == KT_DEV_ERR_OK ? 0 : kt_c11_dev_fail(kt_ctx, kt_d, kt_st, kt_err, "device::sync failed");
}
KT_MAYBE_UNUSED static KtHeader *kt_c11_dev_info(KtCtx *kt_ctx, int64_t kt_h) {
    KtC11Dev *kt_d = kt_c11_dev_get(kt_ctx);
    KtDeviceSession *kt_s = kt_c11_dev_session(kt_d, kt_h);
    if (!kt_s) return &kt_str_new(kt_ctx, "closed", 6)->h;
    return kt_device_info(kt_ctx, kt_s);
}
KT_MAYBE_UNUSED static int64_t kt_c11_dev_compile(KtCtx *kt_ctx, int64_t kt_h, int64_t kt_k) {
    KtC11Dev *kt_d = kt_c11_dev_get(kt_ctx);
    KtDeviceSession *kt_s = kt_c11_dev_session(kt_d, kt_h);
    if (!kt_s) return kt_c11_dev_fail(kt_ctx, kt_d, KT_DEV_ERR_LOST, NULL, "the device session is closed");
    if (kt_k < 0 || (size_t)kt_k >= KT_C11_NKERNELS) kt_trap(kt_ctx, KT_ERR_INVALID, 0U, "device: unknown kernel spec");
    KtDeviceProgram *kt_p = NULL;
    KtHeader *kt_err = NULL;
    int32_t kt_st = kt_device_compile(kt_ctx, kt_s, &kt_c11_kernels[kt_k], &kt_p, &kt_err);
    if (kt_st != KT_DEV_ERR_OK || !kt_p) return kt_c11_dev_fail(kt_ctx, kt_d, kt_st, kt_err, "device::compile failed");
    kt_d->prog = kt_c11_dev_grow(kt_ctx, kt_d->prog, &kt_d->capprog, kt_d->nprog + 1, sizeof *kt_d->prog);
    kt_d->prog[kt_d->nprog] = (KtC11DevProg){kt_p, kt_h, (size_t)kt_k};
    kt_d->take_handle = (int64_t)kt_d->nprog++;
    return 0;
}
/* Run program kt_p on the device tensors of array kt_ins (borrowed). An
 * input whose box is uniquely referenced (the array holds its only
 * reference: no other Ker value is an alias of it) and which appears once
 * among the inputs is handed to the run, which may donate its buffer; the
 * box is emptied first. Any other input is only read, so an alias made
 * before a `device::donate` stays live. */
KT_MAYBE_UNUSED static int64_t kt_c11_dev_run(KtCtx *kt_ctx, int64_t kt_h, int64_t kt_p, const void *kt_ins) {
    KtC11Dev *kt_d = kt_c11_dev_get(kt_ctx);
    KtDeviceSession *kt_s = kt_c11_dev_session(kt_d, kt_h);
    if (!kt_s) return kt_c11_dev_fail(kt_ctx, kt_d, KT_DEV_ERR_LOST, NULL, "the device session is closed");
    if (kt_p < 0 || (size_t)kt_p >= kt_d->nprog || !kt_d->prog[kt_p].p || kt_d->prog[kt_p].sess != kt_h)
        return kt_c11_dev_fail(kt_ctx, kt_d, KT_DEV_ERR_LOST, NULL, "the kernel belongs to a closed or another session");
    const KtKernelSpec *kt_spec = &kt_c11_kernels[kt_d->prog[kt_p].spec];
    const KtStorage *kt_a = (const KtStorage *)kt_ins;
    if (kt_a->dtype != KT_DTYPE_VAL) kt_trap(kt_ctx, KT_ERR_INVALID, 0U, "device: kernel inputs are not device tensors");
    const KtValue *kt_vs = (const KtValue *)kt_a->data;
    size_t kt_n = (size_t)(kt_a->bytes / sizeof(KtValue));
    if (kt_n != kt_spec->n_inputs) kt_trap(kt_ctx, KT_ERR_INVALID, 0U, "device: kernel input count mismatch");
    size_t kt_slot = sizeof(KtDeviceTensor *) + sizeof(KtDevBox *) + 1;
    kt_d->run_in = kt_c11_dev_grow(kt_ctx, kt_d->run_in, &kt_d->caprun_in, kt_n + 1, kt_slot);
    kt_d->run_box = (KtDevBox **)(void *)(kt_d->run_in + kt_d->caprun_in);
    kt_d->run_owned = (uint8_t *)(void *)(kt_d->run_box + kt_d->caprun_in);
    for (size_t kt_i = 0; kt_i < kt_n; kt_i++) {
        KtDevBox *kt_b = kt_vs[kt_i].tag == KT_REF ? (KtDevBox *)(void *)kt_vs[kt_i].u.p : NULL;
        if (!kt_b || kt_b->h.desc_id != KT_D_DEV_HANDLE) kt_trap(kt_ctx, KT_ERR_INVALID, 0U, "device: a kernel input is not a device tensor");
        KtDeviceTensor *kt_t = kt_c11_dev_tensor(kt_b, kt_h);
        if (!kt_t) return kt_c11_dev_fail(kt_ctx, kt_d, KT_DEV_ERR_LOST, NULL, "a kernel input belongs to a closed or another session");
        kt_d->run_in[kt_i] = kt_t;
        kt_d->run_box[kt_i] = kt_b;
    }
    for (size_t kt_i = 0; kt_i < kt_n; kt_i++) {
        uint8_t kt_own = kt_unique(&kt_d->run_box[kt_i]->h) ? 1U : 0U;
        for (size_t kt_j = 0; kt_own && kt_j < kt_n; kt_j++) {
            if (kt_j != kt_i && (kt_d->run_box[kt_j] == kt_d->run_box[kt_i] || kt_d->run_in[kt_j] == kt_d->run_in[kt_i])) kt_own = 0U;
        }
        kt_d->run_owned[kt_i] = kt_own;
    }
    /* An owned input's reference moves to the run (which releases it on
     * every path): empty its box first. */
    for (size_t kt_i = 0; kt_i < kt_n; kt_i++) {
        if (!kt_d->run_owned[kt_i]) continue;
        KtDevBox *kt_b = kt_d->run_box[kt_i];
        KtC11DevRef *kt_r = (KtC11DevRef *)kt_b->payload;
        kt_b->payload = NULL;
        kt_r->t = NULL;
        kt_c11_dev_unlink(kt_d, kt_r);
        free(kt_r);
    }
    uint32_t kt_m = kt_spec->n_user_outputs;
    kt_d->run_out = kt_c11_dev_grow(kt_ctx, kt_d->run_out, &kt_d->caprun_out, (size_t)kt_m + 1, sizeof(KtDeviceTensor *));
    for (uint32_t kt_i = 0; kt_i < kt_m; kt_i++) kt_d->run_out[kt_i] = NULL;
    KtHeader *kt_err = NULL;
    int32_t kt_st = kt_device_run(kt_ctx, kt_s, kt_d->prog[kt_p].p, (KtDeviceTensor *const *)kt_d->run_in, kt_d->run_owned, (uint32_t)kt_n, kt_d->run_out, kt_m, &kt_err);
    if (kt_st != KT_DEV_ERR_OK) return kt_c11_dev_fail(kt_ctx, kt_d, kt_st, kt_err, "device kernel run failed");
    kt_d->take_out = kt_c11_dev_grow(kt_ctx, kt_d->take_out, &kt_d->captake_out, (size_t)kt_m + 1, sizeof(KtValue));
    for (uint32_t kt_i = 0; kt_i < kt_m; kt_i++) {
        KtDevBox *kt_o = kt_c11_dev_box(kt_ctx, kt_d, kt_h, kt_d->run_out[kt_i]);
        kt_d->take_out[kt_i] = kt_ref_inline(&kt_o->h);
        kt_d->ntake_out = (size_t)kt_i + 1;
    }
    kt_d->ntake_out = kt_m;
    return 0;
}
/* `runtime_stats::report` in a program that uses a device: the host line,
 * then the device's (`STATS label=<label>.device ...`). */
KT_MAYBE_UNUSED static uint8_t kt_c11_dev_report_stats(KtCtx *kt_ctx, const KtStorage *kt_label) {
    kt_host_bench_report_stats(kt_ctx, kt_label);
    if (!kt_ctx || !kt_ctx->stats_enabled) return (uint8_t)0;
    KaStats kt_ds;
    memset(&kt_ds, 0, sizeof kt_ds);
    kt_device_ctx_stats(kt_ctx, &kt_ds);
    printf("STATS device live_buffers=%" PRIu64 " live_bytes=%" PRIu64 " donations=%" PRIu64 " donation_misses=%" PRIu64 "\n",
           kt_ds.live_buffers, kt_ds.live_bytes, kt_ds.donations_hit, kt_ds.donations_miss);
    return (uint8_t)0;
}

"#;
/// Stack bytes allowed for each byte of C emitted into a function body.
/// Everything that takes stack space there is written out: a variable, a
/// temporary for a call, a value the unoptimized register allocator spills
/// around a sanitizer check. `declared_frame_bounds_hold` holds the bound
/// against the frames clang reports, unoptimized and optimized, with and
/// without the sanitizers.
const FRAME_BYTES_PER_TEXT_BYTE: u64 = 4;
/// Extra bytes for stack structures whose declarations are short text:
/// a prompt (`KtPrompt`, statically asserted to fit), an evidence frame
/// and a finalizer environment (per field).
const FRAME_BYTES_PER_PROMPT: u64 = 512;
const FRAME_BYTES_PER_EV_FRAME: u64 = 128;
const FRAME_BYTES_PER_FIN_FIELD: u64 = 64;
/// The most stack kept in reserve for frames (beyond this, a function too
/// large to fit simply fails its own stack check).
const MAX_STACK_EXTRA: u64 = 1 << 30;

/// A conservative bound on a function's C stack frame at any optimization
/// level and under the sanitizers: from the text of its body and its stack
/// structures, plus a page for saved registers, alignment and inlined
/// runtime helpers, rounded up to a page.
fn frame_bytes(text: usize, structs: u64) -> u64 {
    (text as u64)
        .saturating_mul(FRAME_BYTES_PER_TEXT_BYTE)
        .saturating_add(structs)
        .saturating_add(4096)
        .saturating_add(4095)
        & !4095
}

struct Emitter<'a> {
    lir: &'a Lir,
    mode: EmitMode,
    out: String,
    fn_names: BTreeMap<Sym, (usize, String)>,
    extern_names: BTreeMap<Sym, String>,
    exports: Vec<(Sym, String)>,
    label_keys: BTreeMap<Label, u64>,
    scoped_labels: BTreeSet<Label>,
    cyclic_sigs: BTreeSet<Sig>,
    sig_order: Vec<Sig>,
    pod_order: Vec<Layout>,
    immortal_singletons: BTreeSet<(Layout, u16)>,
    tape_posts: BTreeSet<Sym>,
    /// Native CLI configuration (`None` = legacy `emit_c11` semantics).
    config: Option<EmitConfig>,
    /// Uniform closure signature -> `(env layout, thunk)` bindings (dispatch table).
    closure_envs: BTreeMap<Sig, BTreeMap<Layout, Sym>>,
    /// Sum of every generated function's declared frame bound
    /// (`KT_STACK_EXTRA`): see [`frame_bytes`].
    stack_extra: u64,
    /// The largest single generated frame bound (`KT_STACK_MAX_FRAME`): the
    /// stack margin never shrinks below it plus the runtime pad.
    max_frame: u64,
    /// rc3 (Fable H4): each emitted function's frame bound, so a shared
    /// export's margin counts only what it can reach.
    frame_of: BTreeMap<Sym, u64>,
    /// Serial for the labels of forced basic-block boundaries.
    cut_serial: usize,
    /// Straight-line statements since the last basic-block boundary.
    run: usize,
    /// Handlers whose resuming clauses read captured values: the
    /// representation of each slot of the `KtPromptCaps_<hid>` container.
    handler_caps: BTreeMap<HandlerId, Vec<Rep>>,
    /// v0.3: some handler claims yields (`Term::ClaimYield`), so functions
    /// that may see one pass save continuation frames.
    yield_program: bool,
    /// v0.3 rc3: the functions a yield may be raised in or pass out of
    /// (`crate::tco::yielding_funcs`); only those (and claiming handlers)
    /// keep continuation frames.
    yielding: BTreeSet<Sym>,
    /// Closure signatures continuations are called through (`KT_D_CONT`).
    cont_sigs: BTreeSet<Sig>,
    /// The frame sites of the function being emitted, with its index.
    frames: Option<(usize, FrameFn)>,
    /// The block whose terminator is being emitted.
    cur_block: usize,
    /// The function being emitted saves continuation frames.
    frame_active: bool,
    /// v0.3: the tail-recursion-modulo-cons sites of the function being
    /// emitted, by block (see `crate::tco::trmc_sites`).
    trmc_cur: BTreeMap<usize, crate::tco::TrmcSite>,
    /// v0.3 indirect tail calls: functions emitted as a `_tb` body that
    /// returns tail calls as requests to the driver under their own name.
    tail_bounce: BTreeSet<Sym>,
    /// Closure signatures a tail request may dispatch through.
    tail_clo_sigs: BTreeSet<Sig>,
    /// Whether the function being emitted is in `tail_bounce`.
    tb_cur: bool,
    /// v0.4: functions defined here with external linkage: `(C name, prototype)`.
    link_provided: BTreeMap<Sym, (String, String)>,
    /// v0.4: functions declared `extern` here (bodies in another object).
    link_imported: BTreeMap<Sym, String>,
}

/// The capture slots each handler's prompt container holds (from its
/// `StorePromptCaps`).
fn collect_handler_caps(lir: &Lir) -> BTreeMap<HandlerId, Vec<Rep>> {
    let mut caps = BTreeMap::new();
    for f in lir.funcs.values() {
        for b in &f.blocks {
            for (_, op, _) in &b.insts {
                if let Op::StorePromptCaps(h, _, vs) = op {
                    caps.insert(*h, vs.iter().map(|v| f.vals[v.index()].rep).collect());
                }
            }
        }
    }
    caps
}

impl<'a> Emitter<'a> {
    fn new(
        lir: &'a Lir,
        extern_names: BTreeMap<Sym, String>,
        exports: Vec<(Sym, String)>,
        mode: EmitMode,
    ) -> Self {
        let mut fn_names = BTreeMap::new();
        for (idx, sym) in lir.funcs.keys().enumerate() {
            let short = sym
                .2
                .path
                .last()
                .map(|s| sanitize_internal_suffix(s))
                .unwrap_or_else(|| "fn".to_string());
            let cname = format!("kt_fn_{idx}_{short}");
            fn_names.insert(sym.clone(), (idx, cname));
        }

        // Track scoped labels (dynamic runtime label keys with bit 63 set) separately from
        // ambient labels (static injective interned keys starting at 1, bit 63 always 0).
        let mut scoped_labels = BTreeSet::new();
        for h in &lir.handlers {
            if h.scoped_instance || matches!(h.label.instance, Instance::Skolem(_)) {
                scoped_labels.insert(h.label.clone());
            }
        }
        let mut label_keys = BTreeMap::new();
        let mut next_label_key = 1u64;
        for h in &lir.handlers {
            if !scoped_labels.contains(&h.label) && !label_keys.contains_key(&h.label) {
                label_keys.insert(h.label.clone(), next_label_key);
                next_label_key += 1;
            }
        }
        let mut immortal_singletons = BTreeSet::new();
        let mut tape_posts = BTreeSet::new();
        let mut closure_envs: BTreeMap<Sig, BTreeMap<Layout, Sym>> = BTreeMap::new();
        for fun in lir.funcs.values() {
            for block in &fun.blocks {
                for (_, op, _) in &block.insts {
                    match op {
                        Op::Mask(_, lbl) | Op::MaskBehind(_, lbl, _) | Op::DupEvidence(_, lbl) => {
                            if matches!(lbl.instance, Instance::Skolem(_)) {
                                scoped_labels.insert(lbl.clone());
                            } else if !scoped_labels.contains(lbl)
                                && !label_keys.contains_key(lbl)
                            {
                                label_keys.insert(lbl.clone(), next_label_key);
                                next_label_key += 1;
                            }
                        }
                        Op::AllocTag(k, tag, fields) if fields.is_empty() => {
                            immortal_singletons.insert((*k, *tag));
                        }
                        Op::TapePush { post, .. } => {
                            tape_posts.insert(post.clone());
                        }
                        Op::MakeClosure {
                            clo,
                            env,
                            code,
                            caps,
                        } => {
                            if let LayoutKind::Runtime(RtObj::Closure(cs)) =
                                lir.layouts[clo.index()].kind
                            {
                                closure_envs.entry(cs).or_default().insert(*env, code.clone());
                            }
                            if caps.is_empty() {
                                let tag = lir.layouts[env.index()].tags.iter().next().copied();
                                immortal_singletons.insert((*env, tag.unwrap_or(0)));
                            }
                        }
                        Op::Call(Target::Closure(_, cs), _) => {
                            closure_envs.entry(*cs).or_default();
                        }
                        _ => {}
                    }
                }
                if let Term::Invoke { callee: Target::Closure(_, cs), .. }
                | Term::TailCall(Target::Closure(_, cs), _) = &block.end.0
                {
                    closure_envs.entry(*cs).or_default();
                }
                if let Term::Perform { label, .. } = &block.end.0 {
                    if matches!(label.instance, Instance::Skolem(_)) {
                        scoped_labels.insert(label.clone());
                    } else if !scoped_labels.contains(label) && !label_keys.contains_key(label) {
                        label_keys.insert(label.clone(), next_label_key);
                        next_label_key += 1;
                    }
                }
            }
        }

        // v0.3: a claimed continuation is called as a closure of its arm's
        // `k` signature (the parameter after the operation's arguments).
        let mut yield_program = false;
        let mut cont_sigs = BTreeSet::new();
        for fun in lir.funcs.values() {
            for block in &fun.blocks {
                if let Term::ClaimYield { arms, .. } = &block.end.0 {
                    yield_program = true;
                    for (_, _, (ab, _)) in arms {
                        for p in &fun.blocks[ab.index()].params {
                            if let Rep::Ref(l) = fun.vals[p.index()].rep {
                                if let LayoutKind::Runtime(RtObj::Closure(cs)) = lir.layouts[l.index()].kind {
                                    let s = &lir.sigs[cs.index()];
                                    if s.status.abort
                                        && s.params.len() == 2
                                        && s.params[0].rep == Rep::Evidence
                                    {
                                        cont_sigs.insert(cs);
                                        closure_envs.entry(cs).or_default();
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let (sig_order, cyclic_sigs) = compute_sig_order(lir);
        let pod_order = compute_pod_order(lir);
        let yielding = crate::tco::yielding_funcs(&lir.funcs, &lir.layouts, &lir.handlers);
        let (tail_bounce, tail_clo_sigs) = compute_tail_bounce(lir, &yielding);

        Self {
            lir,
            mode,
            out: String::with_capacity(8192),
            fn_names,
            extern_names,
            exports,
            label_keys,
            scoped_labels,
            cyclic_sigs,
            sig_order,
            pod_order,
            immortal_singletons,
            tape_posts,
            config: None,
            closure_envs,
            stack_extra: 0,
            max_frame: 0,
            frame_of: BTreeMap::new(),
            cut_serial: 0,
            run: 0,
            handler_caps: collect_handler_caps(lir),
            yield_program,
            yielding,
            cont_sigs,
            frames: None,
            cur_block: 0,
            frame_active: false,
            trmc_cur: BTreeMap::new(),
            tail_bounce,
            tail_clo_sigs,
            tb_cur: false,
            link_provided: BTreeMap::new(),
            link_imported: BTreeMap::new(),
        }
    }

    /// The C prototype of `sym` as this unit declares it (`ret(params)`).
    fn link_proto(&self, sym: &Sym) -> String {
        let sig = &self.lir.sigs[self.lir.funcs[sym].sig.index()];
        let mut params = String::from("KtCtx *");
        for p in &sig.params {
            let _ = write!(params, ", {}", self.c_type(p.rep));
        }
        format!("{}({})", self.c_type(sig.result.rep), params)
    }

    /// Whether this unit would emit `sym` as one plain C function under its
    /// own name (no frames, tail-request or TRMC variant, not inlined).
    fn plain_shape(&self, sym: &Sym) -> bool {
        let fun = &self.lir.funcs[sym];
        !self.tail_bounce.contains(sym)
            && !(self.yield_program && needs_frames(self.lir, fun, &self.yielding, sym))
            && crate::tco::emitter_loop_sites(fun, sym, &self.lir.sigs, &self.lir.layouts).iter().all(|s| s.cons.is_none())
            && !inline_clause(self.lir, sym)
    }

    /// v0.4: decide which functions get external linkage or come from
    /// another object, and rename them.
    fn resolve_linkage(&mut self) {
        let Some(cfg) = self.config.clone() else { return };
        if cfg.link_export.is_empty() && cfg.link_import.is_empty() {
            return;
        }
        let eligible = linkable_syms(self.lir);
        for (sym, cname) in &cfg.link_export {
            if eligible.contains(sym) && self.plain_shape(sym) {
                let proto = self.link_proto(sym);
                self.link_provided.insert(sym.clone(), (cname.clone(), proto));
            }
        }
        for (sym, (cname, proto)) in &cfg.link_import {
            if self.link_provided.contains_key(sym) || !eligible.contains(sym) || !self.plain_shape(sym) {
                continue;
            }
            if &self.link_proto(sym) == proto {
                self.link_imported.insert(sym.clone(), cname.clone());
            }
        }
        for (sym, (cname, _)) in &self.link_provided {
            if let Some(e) = self.fn_names.get_mut(sym) {
                e.1 = cname.clone();
            }
        }
        for (sym, cname) in &self.link_imported {
            if let Some(e) = self.fn_names.get_mut(sym) {
                e.1 = cname.clone();
            }
        }
    }

    /// Upper bound on the C size of a value of `rep` (a `KtPod_N` is sized
    /// from its fields: 8 bytes per scalar or pointer, 16 per `KtValue`).
    fn rep_bytes(&self, rep: Rep) -> u64 {
        fn pod(lir: &Lir, k: usize, depth: u32) -> u64 {
            let Some(d) = lir.layouts.get(k) else { return 16 };
            if depth > 64 {
                return u64::from(d.size).max(16);
            }
            let fields: u64 = d
                .fields
                .iter()
                .map(|f| match f.rep {
                    Rep::Pod(k2) => pod(lir, k2.index(), depth + 1),
                    Rep::Erased => 16,
                    _ => 8,
                })
                .fold(0u64, u64::saturating_add);
            fields.max(u64::from(d.size)).saturating_add(7) & !7
        }
        match rep {
            Rep::Pod(k) => pod(self.lir, k.index(), 0),
            Rep::Erased => 16,
            _ => 8,
        }
    }

    /// `sizeof(KtPromptCaps_<hid>)` bound: the prompt plus each capture slot.
    fn prompt_caps_bytes(&self, reps: &[Rep]) -> u64 {
        reps.iter().map(|r| self.rep_bytes(*r)).fold(256u64, u64::saturating_add)
    }

    fn c_type(&self, rep: Rep) -> String {
        match rep {
            Rep::Unit | Rep::U8 | Rep::Bool => "uint8_t".to_string(),
            Rep::I8 => "int8_t".to_string(),
            Rep::I16 => "int16_t".to_string(),
            Rep::U16 => "uint16_t".to_string(),
            Rep::U32 | Rep::Char => "uint32_t".to_string(),
            Rep::U64 => "uint64_t".to_string(),
            Rep::I64 => "int64_t".to_string(),
            Rep::F64 => "double".to_string(),
            Rep::I32 => "int32_t".to_string(),
            Rep::F32 => "float".to_string(),
            Rep::Pod(l) => format!("KtPod_{}", l.0),
            Rep::Ref(_) | Rep::Token(_) => "KtHeader *".to_string(),
            Rep::Erased => "KtValue".to_string(),
            Rep::Evidence => "KtEvidence".to_string(),
            Rep::Prompt => "KtPrompt *".to_string(),
            Rep::FnPtr(s) => format!("KtFn_{}", s.0),
        }
    }

    fn zero_expr(&self, rep: Rep) -> String {
        match rep {
            Rep::Unit | Rep::U8 | Rep::Bool => "(uint8_t)0".to_string(),
            Rep::I8 => "(int8_t)0".to_string(),
            Rep::I16 => "(int16_t)0".to_string(),
            Rep::U16 => "(uint16_t)0".to_string(),
            Rep::U32 | Rep::Char => "UINT32_C(0)".to_string(),
            Rep::U64 => "UINT64_C(0)".to_string(),
            Rep::I64 => "INT64_C(0)".to_string(),
            Rep::I32 => "INT32_C(0)".to_string(),
            Rep::F64 => "0.0".to_string(),
            Rep::F32 => "0.0f".to_string(),
            Rep::Pod(l) => format!("(KtPod_{}){{0}}", l.0),
            Rep::Ref(_) | Rep::Token(_) | Rep::Prompt => "NULL".to_string(),
            Rep::Evidence => "(KtEvidence)NULL".to_string(),
            Rep::Erased => "kt_unit()".to_string(),
            Rep::FnPtr(s) => {
                if self.cyclic_sigs.contains(&s) {
                    format!("(KtFn_{}){{NULL}}", s.0)
                } else {
                    "NULL".to_string()
                }
            }
        }
    }

    fn c_const_literal(&self, lit: &Literal) -> Result<String, Vec<String>> {
        Ok(match lit {
            Literal::Unit => "(uint8_t)0".to_string(),
            Literal::I64(v) => {
                if *v == i64::MIN {
                    "INT64_MIN".to_string()
                } else {
                    format!("INT64_C({v})")
                }
            }
            Literal::I32(v) => {
                if *v == i32::MIN {
                    "INT32_MIN".to_string()
                } else {
                    format!("INT32_C({v})")
                }
            }
            Literal::F64(bits) => format!("kt_f64_from_bits(UINT64_C(0x{bits:016x}))"),
            Literal::F32(bits) => format!("kt_f32_from_bits(UINT32_C(0x{bits:08x}))"),
            Literal::U8(b) => format!("(uint8_t){b}U"),
            Literal::Bool(b) => format!("(uint8_t){}U", if *b { 1 } else { 0 }),
            Literal::I8(v) => format!("(int8_t)({v})"),
            Literal::I16(v) => format!("(int16_t)({v})"),
            Literal::U16(v) => format!("(uint16_t){v}U"),
            Literal::U32(v) => format!("UINT32_C({v})"),
            Literal::U64(v) => format!("UINT64_C({v})"),
            Literal::Char(v) => format!("UINT32_C({v})"),
            Literal::String(_) | Literal::Bytes(_) => {
                return Err(vec![
                    "non-scalar literal requires explicit allocation".to_string()
                ]);
            }
        })
    }

    fn emit_unit(&mut self) -> Result<(), Vec<String>> {
        self.out.push_str(
            "#if !defined(_POSIX_C_SOURCE) && !defined(__APPLE__)\n#define _POSIX_C_SOURCE 200809L\n#endif\n",
        );
        self.emit_preamble();
        self.emit_runtime_helpers();
        if self.lir.device.used || !self.lir.device.kernels.is_empty() {
            self.emit_device_support();
        }
        self.emit_pod_forward_decls();
        self.emit_sig_typedefs();
        self.emit_layouts();
        self.emit_immortal_singletons();
        self.emit_image_table();
        self.emit_extern_decls();
        self.emit_fn_forward_decls();
        self.emit_closure_dispatchers();
        self.emit_tail_steps();
        self.emit_globals_init()?;
        self.emit_c6_trampolines()?;
        self.emit_tape_post_trampolines()?;
        self.emit_handler_clauses()?;
        if self.yield_program {
            // A finalizer box (a `finally` captured into a continuation) is
            // a rc-managed frame object that is never resumed.
            self.out.push_str(
                "KT_MAYBE_UNUSED static KtValue kt_finbox_noresume(KtCtx *kt_ctx, KtContFrame *kt_f, KtEvidence kt_ev, KtPrompt *kt_p, KtValue kt_v, int kt_m) {\n\
                 \x20   (void)kt_f; (void)kt_ev; (void)kt_p; (void)kt_v; (void)kt_m;\n\
                 \x20   kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"internal: finalizer box resumed\");\n\
                 }\n\n",
            );
        }
        self.emit_all_functions()?;
        if self.config.is_some() {
            self.emit_stack_policy();
            self.emit_exports_cli()?;
        } else {
            self.emit_exports();
        }
        if let EmitMode::Exe { entry } = self.mode.clone() {
            if self.config.is_some() {
                self.emit_cli_main(&entry)?;
            } else {
                self.emit_exe_main(&entry);
            }
        }
        Ok(())
    }

    fn emit_preamble(&mut self) {
        self.out.push_str(
r#"/* Generated by Ker v0.2b LIR -> C11 emitter (c_emit_v2.rs). */
#include "runtime_v2.h"
#include "rt_collections.h"
#include "rt_async.h"
#include "rt_rcu.h"
#include "rt_tensor_glue.h"
#include "rt_ffi.h"
#include <pthread.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__clang__) || defined(__GNUC__)
#define KT_MAYBE_UNUSED __attribute__((unused))
#define KT_LIKELY(x) __builtin_expect(!!(x), 1)
#define KT_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define KT_INLINE_CLAUSE inline __attribute__((always_inline))
#else
#define KT_MAYBE_UNUSED
#define KT_LIKELY(x) (x)
#define KT_UNLIKELY(x) (x)
#define KT_INLINE_CLAUSE inline
#endif
#define KT_STR_(x) #x
#define KT_XSTR(x) KT_STR_(x)

_Static_assert(KT_D_BUILTIN_COUNT == 10, "builtin descriptor count mismatch");
_Static_assert(sizeof(void (*)(void)) <= sizeof(uint64_t), "fnptr ABI");

KT_MAYBE_UNUSED static inline double kt_f64_from_bits(uint64_t kt_bits) {
    double kt_d;
    memcpy(&kt_d, &kt_bits, sizeof(kt_d));
    return kt_d;
}

KT_MAYBE_UNUSED static inline float kt_f32_from_bits(uint32_t kt_bits) {
    float kt_f;
    memcpy(&kt_f, &kt_bits, sizeof(kt_f));
    return kt_f;
}

KT_MAYBE_UNUSED static inline float kt_f64_to_f32_checked(KtCtx *kt_ctx, double kt_d) {
    if (isnan(kt_d) || isinf(kt_d)) {
        return (float)kt_d;
    }
    if (KT_UNLIKELY(kt_d > (double)FLT_MAX || kt_d < -(double)FLT_MAX)) {
        kt_trap(kt_ctx, KT_ERR_OVERFLOW, 0U, "f32 clause argument out of range");
    }
    return (float)kt_d;
}

KT_MAYBE_UNUSED static inline int64_t kt_checked_add_i64(KtCtx *kt_ctx, int64_t kt_a, int64_t kt_b, uint32_t kt_span) {
#if (defined(__clang__) || defined(__GNUC__)) && !defined(KER_FORCE_PORTABLE_OVERFLOW)
    int64_t kt_r = 0;
    if (KT_UNLIKELY(__builtin_add_overflow(kt_a, kt_b, &kt_r))) {
        kt_trap(kt_ctx, KT_ERR_OVERFLOW, kt_span, "i64 add overflow");
    }
    return kt_r;
#else
    if ((kt_b > 0 && kt_a > INT64_MAX - kt_b) || (kt_b < 0 && kt_a < INT64_MIN - kt_b)) {
        kt_trap(kt_ctx, KT_ERR_OVERFLOW, kt_span, "i64 add overflow");
    }
    return kt_a + kt_b;
#endif
}

KT_MAYBE_UNUSED static inline int64_t kt_checked_sub_i64(KtCtx *kt_ctx, int64_t kt_a, int64_t kt_b, uint32_t kt_span) {
#if (defined(__clang__) || defined(__GNUC__)) && !defined(KER_FORCE_PORTABLE_OVERFLOW)
    int64_t kt_r = 0;
    if (KT_UNLIKELY(__builtin_sub_overflow(kt_a, kt_b, &kt_r))) {
        kt_trap(kt_ctx, KT_ERR_OVERFLOW, kt_span, "i64 sub overflow");
    }
    return kt_r;
#else
    if ((kt_b < 0 && kt_a > INT64_MAX + kt_b) || (kt_b > 0 && kt_a < INT64_MIN + kt_b)) {
        kt_trap(kt_ctx, KT_ERR_OVERFLOW, kt_span, "i64 sub overflow");
    }
    return kt_a - kt_b;
#endif
}

KT_MAYBE_UNUSED static inline int64_t kt_checked_mul_i64(KtCtx *kt_ctx, int64_t kt_a, int64_t kt_b, uint32_t kt_span) {
#if (defined(__clang__) || defined(__GNUC__)) && !defined(KER_FORCE_PORTABLE_OVERFLOW)
    int64_t kt_r = 0;
    if (KT_UNLIKELY(__builtin_mul_overflow(kt_a, kt_b, &kt_r))) {
        kt_trap(kt_ctx, KT_ERR_OVERFLOW, kt_span, "i64 mul overflow");
    }
    return kt_r;
#else
    if (kt_a > 0) {
        if (kt_b > 0) {
            if (kt_a > INT64_MAX / kt_b) {
                kt_trap(kt_ctx, KT_ERR_OVERFLOW, kt_span, "i64 mul overflow");
            }
        } else if (kt_b < 0) {
            if (kt_b < INT64_MIN / kt_a) {
                kt_trap(kt_ctx, KT_ERR_OVERFLOW, kt_span, "i64 mul overflow");
            }
        }
    } else if (kt_a < 0) {
        if (kt_b > 0) {
            if (kt_a < INT64_MIN / kt_b) {
                kt_trap(kt_ctx, KT_ERR_OVERFLOW, kt_span, "i64 mul overflow");
            }
        } else if (kt_b < 0) {
            if (kt_b < INT64_MAX / kt_a) {
                kt_trap(kt_ctx, KT_ERR_OVERFLOW, kt_span, "i64 mul overflow");
            }
        }
    }
    return kt_a * kt_b;
#endif
}

/* Immortal (rc=0) unit abort packet for zero-allocation ABORT_UNIT primitive. */
KT_MAYBE_UNUSED static KtCons kt_unit_abort_packet = {
    .h = { .desc_id = KT_D_CONS, .tag = 0, .flags = 0 },
    .tail = NULL,
    .head = 0
};

KT_MAYBE_UNUSED static inline uint8_t kt_prim_abort_unit(KtCtx *kt_ctx, uint32_t kt_span) {
    if (!kt_ctx->prompts) {
        kt_trap(kt_ctx, KT_ERR_INVALID, kt_span, "abort without active prompt");
    }
    kt_abort_set(kt_ctx, kt_ctx->prompts, 0U, &kt_unit_abort_packet.h);
    return (uint8_t)0;
}

"#,
        );
    }

    /// v1.1 `std::device` support, emitted only into a unit that uses
    /// `Device`: `rt_device.h`, the baked `KtDevicePin[]` (from the root's
    /// verified `ker.caps`) and `KtKernelSpec[]` (each compiled kernel's
    /// validated StableHLO), and the `kt_c11_dev_*` wrappers the
    /// `RtOp::Device` templates call. Handles are `Int`s into thread-local
    /// tables (a session is thread-affine: a handle used on another thread
    /// finds nothing and fails with `Lost`).
    fn emit_device_support(&mut self) {
        let dev = &self.lir.device;
        let opt = |s: Option<&str>| s.map(|x| c_string_literal(x.as_bytes())).unwrap_or_else(|| "NULL".into());
        let mut t = String::new();
        t.push_str("/* v1.1 std::device (rt_device.h, accelerator ABI 1). */\n#include \"rt_device.h\"\n\n");
        t.push_str("static const KtDevicePin kt_c11_device_pins[] = {\n");
        let _ = writeln!(t, "    {{{}, NULL, NULL, NULL, NULL, NULL, NULL, {}, NULL, 1u}},", c_string_literal(crate::device::REFERENCE_DEVICE.as_bytes()), c_string_literal(b"reference:0"));
        for p in &dev.pins {
            let _ = writeln!(
                t,
                "    {{{}, {}, {}, {}, {}, {}, {}, {}, {}, {}u}},",
                c_string_literal(p.name.as_bytes()),
                c_string_literal(p.plugin_path.as_bytes()),
                c_string_literal(p.plugin_sha256.as_bytes()),
                c_string_literal(p.manifest_path.as_bytes()),
                c_string_literal(p.manifest_sha256.as_bytes()),
                opt(p.provider_path.as_deref()),
                opt(p.provider_sha256.as_deref()),
                c_string_literal(p.target.as_bytes()),
                opt(p.manifest.caps.as_deref()),
                p.abi_major
            );
        }
        t.push_str("};\n#define KT_C11_NPINS (sizeof kt_c11_device_pins / sizeof kt_c11_device_pins[0])\n\n");
        for (i, k) in dev.kernels.iter().enumerate() {
            let _ = writeln!(t, "/* kernel {i}: {} (sha256 {}) */", k.key.replace("*/", "* /"), k.sha256);
            t.push_str(&format!("static const char kt_c11_k{i}_mlir[] =\n"));
            for line in k.mlir.split_inclusive('\n') {
                let _ = writeln!(t, "    {}", c_string_literal(line.as_bytes()));
            }
            t.push_str("    ;\n");
            if !k.aliases.is_empty() {
                let pairs: Vec<String> = k.aliases.iter().map(|(a, b)| format!("{{{a}u, {b}u}}")).collect();
                let _ = writeln!(t, "static const KaAliasPair kt_c11_k{i}_aliases[] = {{{}}};", pairs.join(", "));
            }
        }
        t.push_str("static const KtKernelSpec kt_c11_kernels[] = {\n");
        if dev.kernels.is_empty() {
            t.push_str("    {0},\n");
        }
        for (i, k) in dev.kernels.iter().enumerate() {
            let aliases = if k.aliases.is_empty() { "NULL".to_string() } else { format!("kt_c11_k{i}_aliases") };
            let _ = writeln!(
                t,
                "    {{{}, kt_c11_k{i}_mlir, UINT64_C({}), {}, {}u, {}u, {}u, {}u, {aliases}}},",
                c_string_literal(k.key.as_bytes()),
                k.mlir.len(),
                c_string_literal(k.sha256.as_bytes()),
                k.n_inputs(),
                k.n_user_outputs(),
                u32::from(k.has_guard),
                k.aliases.len()
            );
        }
        let _ = writeln!(t, "}};\n#define KT_C11_NKERNELS ((size_t){})\n", dev.kernels.len());
        t.push_str(DEVICE_C_HELPERS);
        self.out.push_str(&t);
    }

    fn emit_runtime_helpers(&mut self) {
        self.out.push_str(
r#"#define kt_sdata(x) ((const char *)((const KtStorage *)(const void *)(x))->data)
#define kt_slen(x) ((size_t)((const KtStorage *)(const void *)(x))->bytes)

#if defined(__clang__) || defined(__GNUC__)
/* Does a frame of `n` bytes below this function's frame address fit above
 * the stack limit? Every generated function checks its declared bound
 * (the `frame <= n` comment) on entry, so no frame steps over the margin. */
#define KT_STACK_CHECK(kt_c, n) do { uintptr_t kt_top_ = (uintptr_t)__builtin_frame_address(0); if (KT_UNLIKELY(kt_top_ <= (kt_c)->stack_low || kt_top_ - (kt_c)->stack_low < (uintptr_t)(n))) kt_stack_overflow(kt_c); } while (0)
#define KT_COLD __attribute__((cold, noinline))
#else
#define KT_STACK_CHECK(kt_c, n) ((void)(kt_c))
#define KT_COLD
#endif

_Static_assert(sizeof(KtPrompt) <= 256 && sizeof(KtEvFrame) <= 64, "frame allowances (FRAME_BYTES_PER_PROMPT, FRAME_BYTES_PER_EV_FRAME) cover the stack structures");

KT_MAYBE_UNUSED KT_COLD _Noreturn static void kt_stack_overflow(KtCtx *kt_ctx) {
    kt_trap(kt_ctx, KT_ERR_STACK, 0U, "stack overflow: recursion too deep (native stack limit)");
}

KT_MAYBE_UNUSED static int64_t kt_val_as_i64(KtCtx *kt_ctx, KtValue kt_v) {
    if (kt_v.tag != KT_INT) kt_trap(kt_ctx, KT_ERR_CONVERSION, 0U, "conversion: expected an Int value");
    return kt_v.u.i;
}

KT_MAYBE_UNUSED static double kt_val_as_f64(KtCtx *kt_ctx, KtValue kt_v) {
    if (kt_v.tag != KT_FLOAT) kt_trap(kt_ctx, KT_ERR_CONVERSION, 0U, "conversion: expected a Float value");
    return kt_v.u.f;
}

/* Builtin total order over KtValues: tag, then i64 / Law Zero float order /
 * string-or-bytes content (other references by address). */
KT_MAYBE_UNUSED static int kt_cmp_value_builtin(KtValue kt_a, KtValue kt_b, const void *kt_env) {
    (void)kt_env;
    if (kt_a.tag != kt_b.tag) return kt_a.tag < kt_b.tag ? -1 : 1;
    switch (kt_a.tag) {
    case KT_INT:
        return kt_a.u.i < kt_b.u.i ? -1 : (kt_a.u.i > kt_b.u.i ? 1 : 0);
    case KT_FLOAT: {
        uint64_t kt_x = kt_float_order(kt_a.u.f), kt_y = kt_float_order(kt_b.u.f);
        return kt_x < kt_y ? -1 : (kt_x > kt_y ? 1 : 0);
    }
    case KT_REF: {
        if (kt_a.u.p == kt_b.u.p) return 0;
        if (kt_a.u.p && kt_b.u.p && kt_a.u.p->desc_id == KT_D_STORAGE && kt_b.u.p->desc_id == KT_D_STORAGE) {
            int kt_c = kt_str_cmp((const KtStorage *)(const void *)kt_a.u.p, (const KtStorage *)(const void *)kt_b.u.p);
            return kt_c < 0 ? -1 : (kt_c > 0 ? 1 : 0);
        }
        return (uintptr_t)kt_a.u.p < (uintptr_t)kt_b.u.p ? -1 : 1;
    }
    default:
        return 0;
    }
}

/* v0.6 production collections (rt_collections.h). Generated code keeps the
 * opaque KtDict / KtSortedDict handle types; these adapters forward to the
 * wide-paged hash map and the prefix-head B+ tree in libkerrt. */
#define KT_C6_D(x) ((KtV6Dict *)(void *)(x))
#define KT_C6_CD(x) ((const KtV6Dict *)(const void *)(x))
#define KT_C6_S(x) ((KtV6SortedDict *)(void *)(x))
#define KT_C6_CS(x) ((const KtV6SortedDict *)(const void *)(x))
KT_MAYBE_UNUSED static inline KtDict *kt_c6_dict_new(KtCtx *kt_ctx, const KtOrd *kt_o, uint32_t kt_kk, uint32_t kt_vk) {
    return (KtDict *)(void *)kt_v6_dict_new(kt_ctx, kt_o, kt_kk, kt_vk);
}
KT_MAYBE_UNUSED static inline KtDict *kt_c6_dict_put(KtCtx *kt_ctx, KtDict *kt_d, KtValue kt_k, KtValue kt_v) {
    return (KtDict *)(void *)kt_v6_dict_put(kt_ctx, KT_C6_D(kt_d), kt_k, kt_v);
}
KT_MAYBE_UNUSED static inline int kt_c6_dict_get(const KtCtx *kt_ctx, const KtDict *kt_d, KtValue kt_k, KtValue *kt_v) {
    return kt_v6_dict_get(kt_ctx, KT_C6_CD(kt_d), kt_k, kt_v);
}
KT_MAYBE_UNUSED static inline size_t kt_c6_dict_size(const KtDict *kt_d) { return kt_v6_dict_size(KT_C6_CD(kt_d)); }
KT_MAYBE_UNUSED static inline int kt_c6_dict_eq(KtCtx *kt_ctx, const KtDict *kt_a, const KtDict *kt_b, KtCompare kt_f, const void *kt_e) {
    return kt_v6_dict_eq(kt_ctx, KT_C6_CD(kt_a), KT_C6_CD(kt_b), kt_f, kt_e);
}
KT_MAYBE_UNUSED static inline int kt_c6_dict_cmp(KtCtx *kt_ctx, const KtDict *kt_a, const KtDict *kt_b, KtCompare kt_f, const void *kt_e) {
    return kt_v6_dict_cmp(kt_ctx, KT_C6_CD(kt_a), KT_C6_CD(kt_b), kt_f, kt_e);
}
KT_MAYBE_UNUSED static inline int kt_c6_dict_same_bindings(KtCtx *kt_ctx, const KtDict *kt_a, const KtDict *kt_b, KtCompare kt_f, const void *kt_e) {
    return kt_v6_dict_same_bindings(kt_ctx, KT_C6_CD(kt_a), KT_C6_CD(kt_b), kt_f, kt_e);
}
KT_MAYBE_UNUSED static inline KtSortedDict *kt_c6_sorted_new(KtCtx *kt_ctx, const KtOrd *kt_o) {
    return (KtSortedDict *)(void *)kt_v6_sdict_new(kt_ctx, kt_o);
}
KT_MAYBE_UNUSED static inline KtSortedDict *kt_c6_sorted_put(KtCtx *kt_ctx, KtSortedDict *kt_d, KtValue kt_k, KtValue kt_v) {
    return (KtSortedDict *)(void *)kt_v6_sdict_put(kt_ctx, KT_C6_S(kt_d), kt_k, kt_v);
}
KT_MAYBE_UNUSED static inline int kt_c6_sorted_get(const KtSortedDict *kt_d, KtValue kt_k, KtValue *kt_v) {
    return kt_v6_sdict_get(KT_C6_CS(kt_d), kt_k, kt_v);
}
KT_MAYBE_UNUSED static inline size_t kt_c6_sorted_size(const KtSortedDict *kt_d) { return kt_v6_sdict_size(KT_C6_CS(kt_d)); }
KT_MAYBE_UNUSED static inline int kt_c6_sorted_min(const KtSortedDict *kt_d, KtValue *kt_k, KtValue *kt_v) {
    return kt_v6_sdict_min(KT_C6_CS(kt_d), kt_k, kt_v);
}
KT_MAYBE_UNUSED static inline int kt_c6_sorted_max(const KtSortedDict *kt_d, KtValue *kt_k, KtValue *kt_v) {
    return kt_v6_sdict_max(KT_C6_CS(kt_d), kt_k, kt_v);
}
KT_MAYBE_UNUSED static inline int kt_c6_sorted_eq(KtCtx *kt_ctx, const KtSortedDict *kt_a, const KtSortedDict *kt_b, KtCompare kt_f, const void *kt_e) {
    return kt_v6_sdict_eq(kt_ctx, KT_C6_CS(kt_a), KT_C6_CS(kt_b), kt_f, kt_e);
}
KT_MAYBE_UNUSED static inline int kt_c6_sorted_cmp(KtCtx *kt_ctx, const KtSortedDict *kt_a, const KtSortedDict *kt_b, KtCompare kt_f, const void *kt_e) {
    return kt_v6_sdict_cmp(kt_ctx, KT_C6_CS(kt_a), KT_C6_CS(kt_b), kt_f, kt_e);
}
KT_MAYBE_UNUSED static inline KtSortedDict *kt_c6_set_new(KtCtx *kt_ctx, const KtOrd *kt_o) {
    return (KtSortedDict *)(void *)kt_v6_set_new(kt_ctx, kt_o);
}
KT_MAYBE_UNUSED static inline KtSortedDict *kt_c6_set_insert(KtCtx *kt_ctx, KtSortedDict *kt_s, KtValue kt_x) {
    return (KtSortedDict *)(void *)kt_v6_set_insert(kt_ctx, KT_C6_S(kt_s), kt_x);
}
KT_MAYBE_UNUSED static inline int kt_c6_set_contains(const KtSortedDict *kt_s, KtValue kt_x) { return kt_v6_set_contains(KT_C6_CS(kt_s), kt_x); }

/* v0.6 concurrency adapters (rt_async.h / rt_rcu.h). */
KT_MAYBE_UNUSED _Noreturn static void kt_c6_panic_trap(KtCtx *kt_ctx, const KtStorage *kt_m) {
    /* The trap message must outlive the heap (a trap frees it). */
    static _Thread_local char kt_buf[512];
    snprintf(kt_buf, sizeof kt_buf, "panic: %.*s", (int)(kt_m->bytes > 480 ? 480 : kt_m->bytes), (const char *)kt_m->data);
    kt_trap(kt_ctx, KT_ERR_EXPLICIT, 0U, kt_buf);
}
KT_MAYBE_UNUSED static uint8_t kt_c6_panic(KtCtx *kt_ctx, const KtStorage *kt_m) {
    kt_c6_panic_trap(kt_ctx, kt_m);
}
/* `std::shared` cells: process-wide (a handle may cross isolates and pool
 * workers), never freed before exit. */
static pthread_mutex_t kt_c6_cells_mu = PTHREAD_MUTEX_INITIALIZER;
static KtRcuCell **kt_c6_cells;
static size_t kt_c6_ncells, kt_c6_cells_cap;
KT_MAYBE_UNUSED static KtRcuCell *kt_c6_cell(KtCtx *kt_ctx, int64_t kt_h) {
    pthread_mutex_lock(&kt_c6_cells_mu);
    KtRcuCell *kt_c = (kt_h >= 0 && (size_t)kt_h < kt_c6_ncells) ? kt_c6_cells[kt_h] : NULL;
    pthread_mutex_unlock(&kt_c6_cells_mu);
    if (!kt_c) kt_trap(kt_ctx, KT_ERR_INVALID, 0U, "shared: not a cell handle");
    return kt_c;
}
KT_MAYBE_UNUSED static int64_t kt_c6_shared_new(KtCtx *kt_ctx, KtValue kt_v) {
    int kt_err = 0;
    KtRcuCell *kt_c = kt_rcu_cell_new(kt_ctx, kt_v, &kt_err);
    if (!kt_c) kt_trap(kt_ctx, kt_err == KT_RCU_E_TRANSFER ? KT_ERR_THREAD : KT_ERR_OOM, 0U, "shared::new: the value cannot be shared");
    pthread_mutex_lock(&kt_c6_cells_mu);
    if (kt_c6_ncells == kt_c6_cells_cap) {
        size_t kt_n = kt_c6_cells_cap ? 2 * kt_c6_cells_cap : 16;
        KtRcuCell **kt_g = realloc(kt_c6_cells, kt_n * sizeof *kt_g);
        if (!kt_g) {
            pthread_mutex_unlock(&kt_c6_cells_mu);
            kt_trap(kt_ctx, KT_ERR_OOM, 0U, "shared::new: out of memory");
        }
        kt_c6_cells = kt_g;
        kt_c6_cells_cap = kt_n;
    }
    int64_t kt_h = (int64_t)kt_c6_ncells;
    kt_c6_cells[kt_c6_ncells++] = kt_c;
    pthread_mutex_unlock(&kt_c6_cells_mu);
    return kt_h;
}
KT_MAYBE_UNUSED static KtValue kt_c6_shared_read(KtCtx *kt_ctx, int64_t kt_h) {
    KtRcuReader *kt_r = kt_rcu_reader_new(kt_c6_cell(kt_ctx, kt_h));
    if (!kt_r) kt_trap(kt_ctx, KT_ERR_OOM, 0U, "shared::read: out of memory");
    KtValue kt_v = kt_rcu_read_copy(kt_r, kt_ctx);
    kt_rcu_reader_free(kt_r);
    return kt_v;
}
/* v0.6-rc2 (FB2): one atomic step. The displaced value is copied out under
 * the cell's writer lock (kt_rcu_swap_copy), so concurrent swaps never
 * return the same old value or lose one (a read followed by a swap did). */
KT_MAYBE_UNUSED static KtValue kt_c6_shared_swap(KtCtx *kt_ctx, int64_t kt_h, KtValue kt_v) {
    KtValue kt_old = kt_unit();
    int kt_e = kt_rcu_swap_copy(kt_c6_cell(kt_ctx, kt_h), kt_ctx, kt_v, &kt_old);
    if (kt_e != KT_RCU_OK) {
        kt_trap(kt_ctx, kt_e == KT_RCU_E_NOMEM ? KT_ERR_OOM : KT_ERR_THREAD, 0U, "shared::swap: the value cannot be shared");
    }
    return kt_old;
}
/* The process-wide work-stealing pool behind `par_map` (one per program). */
static pthread_once_t kt_c6_pool_once = PTHREAD_ONCE_INIT;
static KtPool *kt_c6_pool_v;
static void kt_c6_pool_init(void) { kt_c6_pool_v = kt_pool_new(0U); }
KT_MAYBE_UNUSED static KtPool *kt_c6_pool(void) {
    pthread_once(&kt_c6_pool_once, kt_c6_pool_init);
    return kt_c6_pool_v;
}
/* `TrapInfo` of a contained trap: the evaluator's category words, and the
 * message without its `category: ` prefix. */
KT_MAYBE_UNUSED static const char *kt_c6_trap_category(uint32_t kt_code, const char *kt_msg) {
    if (kt_msg && strncmp(kt_msg, "panic:", 6) == 0) return "panic";
    switch (kt_code) {
    case KT_ERR_OVERFLOW: case KT_ERR_DIVZERO: return "arithmetic";
    case KT_ERR_BOUNDS: return "bounds";
    case KT_ERR_CONVERSION: return "conversion";
    case KT_ERR_KEY: return "key";
    case KT_ERR_IO: return "io";
    case KT_ERR_CONTRACT: return "contract";
    case KT_ERR_CONT_CONSUMED: case KT_ERR_CONT_EXPIRED: return "continuation";
    case KT_ERR_STACK: return "stack-overflow";
    default: return "internal";
    }
}
KT_MAYBE_UNUSED static KtStorage *kt_c6_cstr(KtCtx *kt_ctx, const char *kt_s) {
    return kt_str_new(kt_ctx, kt_s, strlen(kt_s));
}
KT_MAYBE_UNUSED static const char *kt_c6_trap_message(const char *kt_msg) {
    if (!kt_msg) return "trap";
    const char *kt_p = strstr(kt_msg, ": ");
    /* "arithmetic: ...", "bounds: ...", "panic: ...": drop the category. */
    if (kt_p && kt_p - kt_msg <= 16 && !memchr(kt_msg, ' ', (size_t)(kt_p - kt_msg))) return kt_p + 2;
    return kt_msg;
}

/* ---- v0.6 host `Net`: blocking TCP over process-wide handles, matching
 * NetTable / net_addr in src/host.rs (the same handles, error kinds, paths
 * and messages). Each fallible operation returns a KT_IO_* status and sets
 * every out-string (empty when unused). */
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stddef.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
/* Handles are random positive 63-bit tokens (never 1, 2, 3, ...), so a
 * handle neither reveals how many sockets the process opened nor names
 * another socket when guessed or kept after close; lookups go by token.
 * Each socket is armed as a resource of the context that opened it, before
 * its fd exists, so a trap in that context closes it (no fd leaks); close
 * disarms it, and a context that ends with sockets still open releases them
 * through the same resources. */
typedef struct { int64_t token; int fd; } KtC6NetRes; /* a resource's argument */
typedef struct {
    int64_t token;
    int fd;
    uint8_t kind;     /* 1 listener, 2 connection */
    KtCtx *owner;     /* the context whose resource list holds `res` */
    KtResource *res;
    KtC6NetRes *arg;
} KtC6Net;
static pthread_mutex_t kt_c6_net_mu = PTHREAD_MUTEX_INITIALIZER;
static KtC6Net *kt_c6_net_tab;
static size_t kt_c6_net_n, kt_c6_net_cap;
static const char kt_c6_net_denied[] = "\000ker.caps: ";
#define KT_C6_NET_DENIED_LEN (sizeof kt_c6_net_denied - 1)

/* The table index of token h (of the given kind; 0: either), else -1.
 * Callers hold kt_c6_net_mu. */
static ptrdiff_t kt_c6_net_find(int64_t kt_h, uint8_t kt_kind) {
    if (kt_h <= 0) return -1;
    for (size_t kt_i = 0; kt_i < kt_c6_net_n; kt_i++) {
        if (kt_c6_net_tab[kt_i].token == kt_h) return (kt_kind == 0 || kt_c6_net_tab[kt_i].kind == kt_kind) ? (ptrdiff_t)kt_i : -1;
    }
    return -1;
}
/* A fresh token: cryptographically random (arc4random_buf on Apple,
 * /dev/urandom elsewhere, where a strict POSIX build may hide the BSD
 * call), positive, and unused. 0 when no entropy is available. Callers hold
 * kt_c6_net_mu. */
static int64_t kt_c6_net_token(void) {
    for (int kt_try = 0; kt_try < 16; kt_try++) {
        uint64_t kt_r = 0;
#if defined(__APPLE__)
        arc4random_buf(&kt_r, sizeof kt_r);
#else
#ifdef O_CLOEXEC
        int kt_fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
#else
        int kt_fd = open("/dev/urandom", O_RDONLY);
#endif
        if (kt_fd < 0) return 0;
        size_t kt_got = 0;
        while (kt_got < sizeof kt_r) {
            ssize_t kt_n = read(kt_fd, (unsigned char *)&kt_r + kt_got, sizeof kt_r - kt_got);
            if (kt_n < 0 && errno == EINTR) continue;
            if (kt_n <= 0) break;
            kt_got += (size_t)kt_n;
        }
        close(kt_fd);
        if (kt_got < sizeof kt_r) return 0;
#endif
        int64_t kt_t = (int64_t)(kt_r & UINT64_C(0x7fffffffffffffff));
        if (kt_t != 0 && kt_c6_net_find(kt_t, 0) < 0) return kt_t;
    }
    return 0;
}
/* A socket resource's release (a trap, or a context ending with the socket
 * open): drop the entry and close its fd. A socket that was never published
 * closes the fd its argument holds; one another context already closed
 * names no entry and closes nothing (its fd number may be reused by now). */
static void kt_c6_net_release(void *kt_p) {
    KtC6NetRes *kt_a = kt_p;
    int kt_fd = -1;
    pthread_mutex_lock(&kt_c6_net_mu);
    ptrdiff_t kt_i = kt_a->token ? kt_c6_net_find(kt_a->token, 0) : -1;
    if (kt_i >= 0) {
        kt_fd = kt_c6_net_tab[kt_i].fd;
        kt_c6_net_tab[kt_i] = kt_c6_net_tab[--kt_c6_net_n];
    } else if (!kt_a->token) {
        kt_fd = kt_a->fd;
    }
    pthread_mutex_unlock(&kt_c6_net_mu);
    if (kt_fd >= 0) close(kt_fd);
    free(kt_a);
}
/* Reserve and arm a socket's resource before the socket exists (a trap
 * after this point closes whatever fd `(*kt_arg)->fd` holds). 0 on OOM. */
static KtResource *kt_c6_net_arm(KtCtx *kt_ctx, KtC6NetRes **kt_arg) {
    KtResource *kt_res = kt_resource_reserve(kt_ctx);
    KtC6NetRes *kt_a = malloc(sizeof *kt_a);
    if (!kt_a) {
        kt_resource_disarm(kt_ctx, kt_res);
        return NULL;
    }
    kt_a->token = 0;
    kt_a->fd = -1;
    kt_resource_arm(kt_ctx, kt_res, kt_c6_net_release, kt_a);
    *kt_arg = kt_a;
    return kt_res;
}
/* Undo kt_c6_net_arm for a socket that is not published: close its fd. */
static void kt_c6_net_unarm(KtCtx *kt_ctx, KtResource *kt_res, KtC6NetRes *kt_a) {
    kt_resource_disarm(kt_ctx, kt_res);
    if (kt_a->fd >= 0) close(kt_a->fd);
    free(kt_a);
}
/* Publish armed socket `kt_a->fd` under a fresh token: the token, or -1
 * (no memory or entropy; the socket stays armed and unpublished). */
static int64_t kt_c6_net_add(KtCtx *kt_ctx, KtResource *kt_res, KtC6NetRes *kt_a, uint8_t kt_kind) {
    int64_t kt_h = -1;
    pthread_mutex_lock(&kt_c6_net_mu);
    if (kt_c6_net_n == kt_c6_net_cap) {
        size_t kt_nc = kt_c6_net_cap ? 2 * kt_c6_net_cap : 8;
        KtC6Net *kt_t = realloc(kt_c6_net_tab, kt_nc * sizeof *kt_t);
        if (kt_t) { kt_c6_net_tab = kt_t; kt_c6_net_cap = kt_nc; }
    }
    int64_t kt_tok = kt_c6_net_n < kt_c6_net_cap ? kt_c6_net_token() : 0;
    if (kt_tok > 0) {
        kt_c6_net_tab[kt_c6_net_n++] = (KtC6Net){kt_tok, kt_a->fd, kt_kind, kt_ctx, kt_res, kt_a};
        kt_a->token = kt_tok;
        kt_a->fd = -1;
        kt_h = kt_tok;
    }
    pthread_mutex_unlock(&kt_c6_net_mu);
    return kt_h;
}
/* The open fd of handle h of the given kind (0: either), else -1. */
static int kt_c6_net_get(int64_t kt_h, uint8_t kt_kind) {
    int kt_fd = -1;
    pthread_mutex_lock(&kt_c6_net_mu);
    ptrdiff_t kt_i = kt_c6_net_find(kt_h, kt_kind);
    if (kt_i >= 0) kt_fd = kt_c6_net_tab[kt_i].fd;
    pthread_mutex_unlock(&kt_c6_net_mu);
    return kt_fd;
}
/* Close handle h: drop its entry, disarm its resource when this context
 * armed it (another context's resource stays armed and releases nothing),
 * and close the fd. An unknown handle is a no-op, as in the evaluator. */
KT_MAYBE_UNUSED static void kt_c6_net_close_in(KtCtx *kt_ctx, int64_t kt_h) {
    KtC6Net kt_e = {0};
    int kt_found = 0;
    pthread_mutex_lock(&kt_c6_net_mu);
    ptrdiff_t kt_i = kt_c6_net_find(kt_h, 0);
    if (kt_i >= 0) {
        kt_e = kt_c6_net_tab[kt_i];
        kt_c6_net_tab[kt_i] = kt_c6_net_tab[--kt_c6_net_n];
        kt_found = 1;
    }
    pthread_mutex_unlock(&kt_c6_net_mu);
    if (!kt_found) return;
    if (kt_e.owner == kt_ctx) {
        kt_resource_disarm(kt_ctx, kt_e.res);
        free(kt_e.arg);
    }
    close(kt_e.fd);
}
/* The `net::close` template passes no context: generated code names its own
 * `kt_ctx`, which is the context to disarm in. */
#define kt_c6_net_close(kt_h) kt_c6_net_close_in(kt_ctx, (kt_h))
/* Close every socket context `kt_ctx` still holds (the end of `main`, so a
 * clean run reports `live_bytes=0` with sockets left open). */
KT_MAYBE_UNUSED static void kt_c6_net_close_owned(KtCtx *kt_ctx) {
    for (;;) {
        int64_t kt_h = 0;
        pthread_mutex_lock(&kt_c6_net_mu);
        for (size_t kt_i = 0; kt_i < kt_c6_net_n; kt_i++) {
            if (kt_c6_net_tab[kt_i].owner == kt_ctx) { kt_h = kt_c6_net_tab[kt_i].token; break; }
        }
        pthread_mutex_unlock(&kt_c6_net_mu);
        if (!kt_h) return;
        kt_c6_net_close_in(kt_ctx, kt_h);
    }
}
static KtStorage *kt_c6_net_str(KtCtx *kt_ctx, const char *kt_s, size_t kt_n) {
    return kt_str_new(kt_ctx, kt_s, kt_n);
}
/* Fail with status st, message `msg` (UTF-8) and error path (NULL: ""). */
static int32_t kt_c6_net_fail(KtCtx *kt_ctx, int32_t kt_st, const char *kt_msg, const KtStorage *kt_path, KtStorage **kt_err, KtStorage **kt_opath) {
    *kt_err = kt_c6_net_str(kt_ctx, kt_msg, strlen(kt_msg));
    *kt_opath = kt_path ? kt_c6_net_str(kt_ctx, (const char *)kt_path->data, (size_t)kt_path->bytes) : kt_c6_net_str(kt_ctx, "", 0U);
    return kt_st;
}
static int32_t kt_c6_net_os(KtCtx *kt_ctx, int kt_errno, const KtStorage *kt_path, KtStorage **kt_err, KtStorage **kt_opath) {
    char kt_m[320];
    snprintf(kt_m, sizeof kt_m, "E_NET_IO: %s (os error %d)", strerror(kt_errno), kt_errno);
    return kt_c6_net_fail(kt_ctx, KT_IO_OTHER, kt_m, kt_path, kt_err, kt_opath);
}
static int32_t kt_c6_net_ok(KtCtx *kt_ctx, KtStorage **kt_err, KtStorage **kt_opath) {
    *kt_err = kt_c6_net_str(kt_ctx, "", 0U);
    *kt_opath = kt_c6_net_str(kt_ctx, "", 0U);
    return KT_IO_OK;
}
static void kt_c6_net_nosigpipe(int kt_fd) {
    (void)fcntl(kt_fd, F_SETFD, FD_CLOEXEC);
#ifdef SO_NOSIGPIPE
    int kt_one = 1;
    (void)setsockopt(kt_fd, SOL_SOCKET, SO_NOSIGPIPE, &kt_one, (socklen_t)sizeof kt_one);
#endif
}
#ifdef MSG_NOSIGNAL
#define KT_C6_SEND_FLAGS MSG_NOSIGNAL
#else
#define KT_C6_SEND_FLAGS 0
#endif

/* Strict UTF-8 (no overlongs, surrogates or values past U+10FFFF). */
static int kt_c6_utf8_ok(const unsigned char *kt_s, size_t kt_n) {
    size_t kt_i = 0;
    while (kt_i < kt_n) {
        unsigned char kt_c = kt_s[kt_i];
        size_t kt_len;
        uint32_t kt_cp;
        if (kt_c < 0x80) { kt_i++; continue; }
        else if (kt_c >= 0xC2 && kt_c <= 0xDF) { kt_len = 2; kt_cp = kt_c & 0x1Fu; }
        else if (kt_c >= 0xE0 && kt_c <= 0xEF) { kt_len = 3; kt_cp = kt_c & 0x0Fu; }
        else if (kt_c >= 0xF0 && kt_c <= 0xF4) { kt_len = 4; kt_cp = kt_c & 0x07u; }
        else return 0;
        if (kt_n - kt_i < kt_len) return 0;
        for (size_t kt_j = 1; kt_j < kt_len; kt_j++) {
            unsigned char kt_d = kt_s[kt_i + kt_j];
            if ((kt_d & 0xC0u) != 0x80u) return 0;
            kt_cp = (kt_cp << 6) | (kt_d & 0x3Fu);
        }
        if ((kt_len == 3 && (kt_cp < 0x800u || (kt_cp >= 0xD800u && kt_cp <= 0xDFFFu))) || (kt_len == 4 && (kt_cp < 0x10000u || kt_cp > 0x10FFFFu))) return 0;
        kt_i += kt_len;
    }
    return 1;
}

/* A strict dotted-quad IPv4 literal: exactly four decimal octets of one to
 * three digits, each at most 255, and no leading zeros (`010.0.0.1` is
 * rejected rather than read as decimal or octal, as Rust's parser does). */
static int kt_c6_ipv4(const char *kt_s, struct in_addr *kt_out) {
    uint32_t kt_v = 0;
    for (int kt_part = 0; kt_part < 4; kt_part++) {
        if (kt_part > 0 && *kt_s++ != '.') return 0;
        if (*kt_s < '0' || *kt_s > '9') return 0;
        if (kt_s[0] == '0' && kt_s[1] >= '0' && kt_s[1] <= '9') return 0;
        unsigned kt_o = 0;
        int kt_d = 0;
        while (*kt_s >= '0' && *kt_s <= '9') {
            if (++kt_d > 3) return 0;
            kt_o = kt_o * 10U + (unsigned)(*kt_s++ - '0');
        }
        if (kt_o > 255U) return 0;
        kt_v = (kt_v << 8) | kt_o;
    }
    if (*kt_s != '\0') return 0;
    kt_out->s_addr = htonl(kt_v);
    return 1;
}

/* net_addr: E_NET_DENIED for a refused scope probe, E_NET_INVALID for a
 * port out of range or a host that is not an IP literal or `localhost`.
 * An IPv6 literal may be written bare (`::1`) or bracketed (`[::1]`). */
static int32_t kt_c6_net_addr(KtCtx *kt_ctx, const KtStorage *kt_host, int64_t kt_port, struct sockaddr_storage *kt_sa, socklen_t *kt_len, const KtStorage **kt_epath, KtStorage **kt_err, KtStorage **kt_opath) {
    const char *kt_h = (const char *)kt_host->data;
    size_t kt_hl = (size_t)kt_host->bytes;
    *kt_epath = kt_host;
    if (kt_hl >= KT_C6_NET_DENIED_LEN && memcmp(kt_h, kt_c6_net_denied, KT_C6_NET_DENIED_LEN) == 0) {
        *kt_epath = NULL;
        size_t kt_ml = kt_hl - KT_C6_NET_DENIED_LEN;
        char *kt_m = malloc(kt_ml + 40);
        if (!kt_m) return kt_c6_net_fail(kt_ctx, KT_IO_PERMISSION_DENIED, "E_NET_DENIED: ker.caps", NULL, kt_err, kt_opath);
        memcpy(kt_m, "E_NET_DENIED: ker.caps: ", 24);
        memcpy(kt_m + 24, kt_h + KT_C6_NET_DENIED_LEN, kt_ml);
        *kt_err = kt_c6_net_str(kt_ctx, kt_m, 24 + kt_ml);
        *kt_opath = kt_c6_net_str(kt_ctx, "", 0U);
        free(kt_m);
        return KT_IO_PERMISSION_DENIED;
    }
    if (kt_port < 0 || kt_port > 65535) {
        char kt_m[96];
        snprintf(kt_m, sizeof kt_m, "E_NET_INVALID: port %" PRId64 " is out of range", kt_port);
        return kt_c6_net_fail(kt_ctx, KT_IO_INVALID_INPUT, kt_m, kt_host, kt_err, kt_opath);
    }
    char kt_buf[64];
    int kt_ok = 0;
    memset(kt_sa, 0, sizeof *kt_sa);
    if (kt_hl < sizeof kt_buf && !memchr(kt_h, '\0', kt_hl)) {
        memcpy(kt_buf, kt_h, kt_hl);
        kt_buf[kt_hl] = '\0';
        struct sockaddr_in *kt_v4 = (struct sockaddr_in *)(void *)kt_sa;
        struct sockaddr_in6 *kt_v6 = (struct sockaddr_in6 *)(void *)kt_sa;
        int kt_local = kt_hl == 9;
        for (size_t kt_i = 0; kt_local && kt_i < 9; kt_i++) {
            char kt_c = kt_buf[kt_i];
            if (kt_c >= 'A' && kt_c <= 'Z') kt_c = (char)(kt_c - 'A' + 'a');
            if (kt_c != "localhost"[kt_i]) kt_local = 0;
        }
        if (kt_local) {
            kt_v4->sin_family = AF_INET;
            kt_v4->sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            kt_v4->sin_port = htons((uint16_t)kt_port);
            *kt_len = (socklen_t)sizeof *kt_v4;
            kt_ok = 1;
        } else if (kt_c6_ipv4(kt_buf, &kt_v4->sin_addr)) {
            kt_v4->sin_family = AF_INET;
            kt_v4->sin_port = htons((uint16_t)kt_port);
            *kt_len = (socklen_t)sizeof *kt_v4;
            kt_ok = 1;
        } else if (kt_hl >= 2 && kt_buf[0] == '[' && kt_buf[kt_hl - 1] == ']') {
            kt_buf[kt_hl - 1] = '\0';
            const char *kt_v6s = kt_buf + 1;
            const char *kt_dot = strchr(kt_v6s, '.');
            const char *kt_col = kt_dot ? strrchr(kt_v6s, ':') : NULL;
            struct in_addr kt_tail_v4;
            if (!strchr(kt_v6s, '%')
                && (!kt_dot || (kt_col && kt_c6_ipv4(kt_col + 1, &kt_tail_v4)))
                && inet_pton(AF_INET6, kt_v6s, &kt_v6->sin6_addr) == 1) {
                kt_v6->sin6_family = AF_INET6;
                kt_v6->sin6_port = htons((uint16_t)kt_port);
                *kt_len = (socklen_t)sizeof *kt_v6;
                kt_ok = 1;
            }
        } else if (strchr(kt_buf, ':') && !strchr(kt_buf, '%')) {
            const char *kt_dot = strchr(kt_buf, '.');
            const char *kt_col = kt_dot ? strrchr(kt_buf, ':') : NULL;
            struct in_addr kt_tail_v4;
            if ((!kt_dot || (kt_col && kt_c6_ipv4(kt_col + 1, &kt_tail_v4)))
                && inet_pton(AF_INET6, kt_buf, &kt_v6->sin6_addr) == 1) {
                kt_v6->sin6_family = AF_INET6;
                kt_v6->sin6_port = htons((uint16_t)kt_port);
                *kt_len = (socklen_t)sizeof *kt_v6;
                kt_ok = 1;
            }
        }
    }
    if (kt_ok) return KT_IO_OK;
    char *kt_m = malloc(kt_hl + 64);
    if (!kt_m) return kt_c6_net_fail(kt_ctx, KT_IO_INVALID_INPUT, "E_NET_INVALID: bad host", kt_host, kt_err, kt_opath);
    size_t kt_o = 0;
    memcpy(kt_m, "E_NET_INVALID: `", 16); kt_o = 16;
    memcpy(kt_m + kt_o, kt_h, kt_hl); kt_o += kt_hl;
    memcpy(kt_m + kt_o, "` is not an IP literal or `localhost`", 37); kt_o += 37;
    *kt_err = kt_c6_net_str(kt_ctx, kt_m, kt_o);
    *kt_opath = kt_c6_net_str(kt_ctx, kt_h, kt_hl);
    free(kt_m);
    return KT_IO_INVALID_INPUT;
}

/* `net_listen` (connect = 0) or `net_connect` (connect = 1). */
KT_MAYBE_UNUSED static int32_t kt_c6_net_open(KtCtx *kt_ctx, const KtStorage *kt_host, int64_t kt_port, int kt_connect, int64_t *kt_out, KtStorage **kt_err, KtStorage **kt_opath) {
    struct sockaddr_storage kt_sa;
    socklen_t kt_len = 0;
    const KtStorage *kt_ep = kt_host;
    *kt_out = 0;
    int32_t kt_st = kt_c6_net_addr(kt_ctx, kt_host, kt_port, &kt_sa, &kt_len, &kt_ep, kt_err, kt_opath);
    if (kt_st != KT_IO_OK) return kt_st;
    KtC6NetRes *kt_a = NULL;
    KtResource *kt_res = kt_c6_net_arm(kt_ctx, &kt_a);
    if (!kt_res) return kt_c6_net_os(kt_ctx, ENOMEM, kt_ep, kt_err, kt_opath);
    int kt_e = 0;
    kt_a->fd = socket(kt_sa.ss_family, SOCK_STREAM, 0);
    if (kt_a->fd < 0) {
        kt_e = errno;
    } else {
        kt_c6_net_nosigpipe(kt_a->fd);
        if (kt_connect) {
            if (connect(kt_a->fd, (struct sockaddr *)(void *)&kt_sa, kt_len) == 0) {
                kt_e = 0;
            } else if (errno != EINTR) {
                kt_e = errno;
            } else {
                /* An interrupted connect keeps going in the background (a
                 * retry would fail with EALREADY): wait for it to finish. */
                struct pollfd kt_p = {kt_a->fd, POLLOUT, 0};
                int kt_pr, kt_se = 0;
                socklen_t kt_sl = (socklen_t)sizeof kt_se;
                do { kt_pr = poll(&kt_p, 1, -1); } while (kt_pr < 0 && errno == EINTR);
                if (kt_pr < 0) kt_e = errno;
                else if (getsockopt(kt_a->fd, SOL_SOCKET, SO_ERROR, &kt_se, &kt_sl) != 0) kt_e = errno;
                else kt_e = kt_se;
            }
        } else {
            int kt_one = 1;
            (void)setsockopt(kt_a->fd, SOL_SOCKET, SO_REUSEADDR, &kt_one, (socklen_t)sizeof kt_one);
            if (bind(kt_a->fd, (struct sockaddr *)(void *)&kt_sa, kt_len) != 0 || listen(kt_a->fd, 128) != 0) kt_e = errno;
        }
    }
    int64_t kt_h = kt_e ? -1 : kt_c6_net_add(kt_ctx, kt_res, kt_a, kt_connect ? 2 : 1);
    if (kt_h < 0) {
        kt_c6_net_unarm(kt_ctx, kt_res, kt_a);
        return kt_c6_net_os(kt_ctx, kt_e ? kt_e : ENOMEM, kt_ep, kt_err, kt_opath);
    }
    *kt_out = kt_h;
    return kt_c6_net_ok(kt_ctx, kt_err, kt_opath);
}
KT_MAYBE_UNUSED static int32_t kt_c6_net_accept(KtCtx *kt_ctx, int64_t kt_l, int64_t *kt_out, KtStorage **kt_err, KtStorage **kt_opath) {
    *kt_out = 0;
    int kt_lfd = kt_c6_net_get(kt_l, 1);
    if (kt_lfd < 0) return kt_c6_net_fail(kt_ctx, KT_IO_NOT_FOUND, "E_NET_CLOSED: no such open socket", NULL, kt_err, kt_opath);
    KtC6NetRes *kt_a = NULL;
    KtResource *kt_res = kt_c6_net_arm(kt_ctx, &kt_a);
    if (!kt_res) return kt_c6_net_os(kt_ctx, ENOMEM, NULL, kt_err, kt_opath);
    do { kt_a->fd = accept(kt_lfd, NULL, NULL); } while (kt_a->fd < 0 && errno == EINTR);
    int kt_e = kt_a->fd < 0 ? errno : 0;
    if (!kt_e) kt_c6_net_nosigpipe(kt_a->fd);
    int64_t kt_h = kt_e ? -1 : kt_c6_net_add(kt_ctx, kt_res, kt_a, 2);
    if (kt_h < 0) {
        kt_c6_net_unarm(kt_ctx, kt_res, kt_a);
        return kt_c6_net_os(kt_ctx, kt_e ? kt_e : ENOMEM, NULL, kt_err, kt_opath);
    }
    *kt_out = kt_h;
    return kt_c6_net_ok(kt_ctx, kt_err, kt_opath);
}
KT_MAYBE_UNUSED static int32_t kt_c6_net_read(KtCtx *kt_ctx, int64_t kt_c, int64_t kt_max, KtStorage **kt_out, KtStorage **kt_err, KtStorage **kt_opath) {
    *kt_out = kt_c6_net_str(kt_ctx, "", 0U);
    int kt_fd = kt_c6_net_get(kt_c, 2);
    if (kt_fd < 0) return kt_c6_net_fail(kt_ctx, KT_IO_NOT_FOUND, "E_NET_CLOSED: no such open socket", NULL, kt_err, kt_opath);
    size_t kt_n = kt_max < 0 ? 0U : (kt_max > (INT64_C(1) << 20) ? (size_t)1 << 20 : (size_t)kt_max);
    /* A zero-byte read returns "" at once (the evaluator's empty buffer);
     * it never blocks on, or consumes from, the socket. */
    if (kt_n == 0) return kt_c6_net_ok(kt_ctx, kt_err, kt_opath);
    unsigned char *kt_buf = malloc(kt_n);
    if (!kt_buf) return kt_c6_net_os(kt_ctx, ENOMEM, NULL, kt_err, kt_opath);
    ssize_t kt_got;
    do { kt_got = recv(kt_fd, kt_buf, kt_n, 0); } while (kt_got < 0 && errno == EINTR);
    if (kt_got < 0) {
        int kt_e = errno;
        free(kt_buf);
        return kt_c6_net_os(kt_ctx, kt_e, NULL, kt_err, kt_opath);
    }
    if (!kt_c6_utf8_ok(kt_buf, (size_t)kt_got)) {
        free(kt_buf);
        return kt_c6_net_fail(kt_ctx, KT_IO_INVALID_INPUT, "E_NET_IO: the data read is not UTF-8", NULL, kt_err, kt_opath);
    }
    kt_drop(kt_ctx, &(*kt_out)->h);
    *kt_out = kt_c6_net_str(kt_ctx, (const char *)kt_buf, (size_t)kt_got);
    free(kt_buf);
    return kt_c6_net_ok(kt_ctx, kt_err, kt_opath);
}
KT_MAYBE_UNUSED static int32_t kt_c6_net_write(KtCtx *kt_ctx, int64_t kt_c, const KtStorage *kt_data, int64_t *kt_out, KtStorage **kt_err, KtStorage **kt_opath) {
    *kt_out = 0;
    int kt_fd = kt_c6_net_get(kt_c, 2);
    if (kt_fd < 0) return kt_c6_net_fail(kt_ctx, KT_IO_NOT_FOUND, "E_NET_CLOSED: no such open socket", NULL, kt_err, kt_opath);
    const unsigned char *kt_p = kt_data->data;
    size_t kt_left = (size_t)kt_data->bytes;
    while (kt_left > 0) {
        ssize_t kt_w = send(kt_fd, kt_p, kt_left, KT_C6_SEND_FLAGS);
        if (kt_w < 0 && errno == EINTR) continue;
        if (kt_w < 0) return kt_c6_net_os(kt_ctx, errno, NULL, kt_err, kt_opath);
        if (kt_w == 0) return kt_c6_net_fail(kt_ctx, KT_IO_OTHER, "E_NET_IO: failed to write whole buffer", NULL, kt_err, kt_opath);
        kt_p += kt_w;
        kt_left -= (size_t)kt_w;
    }
    *kt_out = (int64_t)kt_data->bytes;
    return kt_c6_net_ok(kt_ctx, kt_err, kt_opath);
}
/* v1.2 `net_dial(host, port, public_only)`: the checks, the one name
 * resolution and the connect are kt_net_dial_connect (runtime/rt_net.c,
 * the invariants of net_dial_addrs in src/host.rs); the socket it opens
 * is armed and published here like a `net_connect` one. */
KT_MAYBE_UNUSED static int32_t kt_c6_net_dial(KtCtx *kt_ctx, const KtStorage *kt_host, int64_t kt_port, uint8_t kt_public_only, int64_t *kt_out, KtStorage **kt_err, KtStorage **kt_opath) {
    *kt_out = 0;
    const char *kt_h = (const char *)kt_host->data;
    size_t kt_hl = (size_t)kt_host->bytes;
    int kt_marker = kt_hl >= KT_C6_NET_DENIED_LEN && memcmp(kt_h, kt_c6_net_denied, KT_C6_NET_DENIED_LEN) == 0;
    const KtStorage *kt_ep = kt_marker ? NULL : kt_host;
    KtC6NetRes *kt_a = NULL;
    KtResource *kt_res = kt_c6_net_arm(kt_ctx, &kt_a);
    if (!kt_res) return kt_c6_net_os(kt_ctx, ENOMEM, kt_ep, kt_err, kt_opath);
    char kt_m[1024];
    int kt_fd = -1;
    errno = 0;
    int32_t kt_st = kt_net_dial_connect(kt_host, kt_port, kt_public_only != 0, &kt_fd, kt_m, sizeof kt_m);
    int kt_e = errno;
    if (kt_st != KT_IO_OK) {
        kt_c6_net_unarm(kt_ctx, kt_res, kt_a);
        if (kt_st < 0) return kt_c6_net_os(kt_ctx, kt_e ? kt_e : ECONNREFUSED, kt_ep, kt_err, kt_opath);
        return kt_c6_net_fail(kt_ctx, kt_st, kt_m, kt_ep, kt_err, kt_opath);
    }
    kt_a->fd = kt_fd;
    kt_c6_net_nosigpipe(kt_fd);
    int64_t kt_hd = kt_c6_net_add(kt_ctx, kt_res, kt_a, 2);
    if (kt_hd < 0) {
        kt_c6_net_unarm(kt_ctx, kt_res, kt_a);
        return kt_c6_net_os(kt_ctx, ENOMEM, kt_ep, kt_err, kt_opath);
    }
    *kt_out = kt_hd;
    return kt_c6_net_ok(kt_ctx, kt_err, kt_opath);
}
/* v1.2 `net_read_bytes(conn, max)`: as kt_c6_net_read without the UTF-8
 * check. */
KT_MAYBE_UNUSED static int32_t kt_c6_net_read_bytes(KtCtx *kt_ctx, int64_t kt_c, int64_t kt_max, KtStorage **kt_out, KtStorage **kt_err, KtStorage **kt_opath) {
    *kt_out = kt_bytes_new(kt_ctx, NULL, 0U);
    int kt_fd = kt_c6_net_get(kt_c, 2);
    if (kt_fd < 0) return kt_c6_net_fail(kt_ctx, KT_IO_NOT_FOUND, "E_NET_CLOSED: no such open socket", NULL, kt_err, kt_opath);
    size_t kt_n = kt_max < 0 ? 0U : (kt_max > (INT64_C(1) << 20) ? (size_t)1 << 20 : (size_t)kt_max);
    if (kt_n == 0) return kt_c6_net_ok(kt_ctx, kt_err, kt_opath);
    unsigned char *kt_buf = malloc(kt_n);
    if (!kt_buf) return kt_c6_net_os(kt_ctx, ENOMEM, NULL, kt_err, kt_opath);
    ssize_t kt_got;
    do { kt_got = recv(kt_fd, kt_buf, kt_n, 0); } while (kt_got < 0 && errno == EINTR);
    if (kt_got < 0) {
        int kt_e = errno;
        free(kt_buf);
        return kt_c6_net_os(kt_ctx, kt_e, NULL, kt_err, kt_opath);
    }
    kt_drop(kt_ctx, &(*kt_out)->h);
    *kt_out = kt_bytes_new(kt_ctx, kt_buf, (size_t)kt_got);
    free(kt_buf);
    return kt_c6_net_ok(kt_ctx, kt_err, kt_opath);
}
/* The local port of listener l, or -1. */
KT_MAYBE_UNUSED static int64_t kt_c6_net_port(int64_t kt_l) {
    int kt_fd = kt_c6_net_get(kt_l, 1);
    struct sockaddr_storage kt_sa;
    socklen_t kt_len = (socklen_t)sizeof kt_sa;
    if (kt_fd < 0 || getsockname(kt_fd, (struct sockaddr *)(void *)&kt_sa, &kt_len) != 0) return -1;
    if (kt_sa.ss_family == AF_INET) return (int64_t)ntohs(((struct sockaddr_in *)(void *)&kt_sa)->sin_port);
    if (kt_sa.ss_family == AF_INET6) return (int64_t)ntohs(((struct sockaddr_in6 *)(void *)&kt_sa)->sin6_port);
    return -1;
}
KT_MAYBE_UNUSED static KtValue kt_c6_pm_tramp(KtCtx *kt_ctx, KtValue kt_e, KtHeader *kt_clo, void *kt_aux);
KT_MAYBE_UNUSED static KtValue kt_c6_iso_tramp(KtCtx *kt_ctx, KtValue kt_in, void *kt_aux);

/* Removal taking an owned key (released after the lookup). */
KT_MAYBE_UNUSED static KtDict *kt_dict_remove_owned(KtCtx *kt_ctx, KtDict *kt_d, KtValue kt_k) {
    kt_d = (KtDict *)(void *)kt_v6_dict_remove(kt_ctx, KT_C6_D(kt_d), kt_k);
    kt_value_drop(kt_ctx, kt_k);
    return kt_d;
}

KT_MAYBE_UNUSED static KtSortedDict *kt_sorted_remove_owned(KtCtx *kt_ctx, KtSortedDict *kt_d, KtValue kt_k) {
    kt_d = (KtSortedDict *)(void *)kt_v6_sdict_remove(kt_ctx, KT_C6_S(kt_d), kt_k);
    kt_value_drop(kt_ctx, kt_k);
    return kt_d;
}

/* Owned array of the (retained) keys (which=0) or values (which=1) of a dict. */
KT_MAYBE_UNUSED static KtStorage *kt_dict_to_array(KtCtx *kt_ctx, const KtDict *kt_d, int kt_which) {
    KtStorage *kt_r = kt_array_new_val(kt_ctx, NULL, 0U);
    KtV6DictIter kt_it;
    kt_v6_dict_iter(KT_C6_CD(kt_d), &kt_it);
    KtValue kt_k = kt_unit(), kt_v = kt_unit();
    while (kt_v6_dict_iter_next(&kt_it, &kt_k, &kt_v)) {
        KtValue kt_x = kt_which ? kt_v : kt_k;
        kt_value_retain(kt_ctx, kt_x);
        kt_r = kt_array_push_val(kt_ctx, kt_r, kt_x);
    }
    return kt_r;
}

/* Owned array of the (retained) keys/values of a sorted dict or set, in order. */
KT_MAYBE_UNUSED static KtStorage *kt_sorted_to_array(KtCtx *kt_ctx, const KtSortedDict *kt_s, int kt_which) {
    KtStorage *kt_r = kt_array_new_val(kt_ctx, NULL, 0U);
    KtV6SortedIter kt_it;
    kt_v6_sdict_iter(KT_C6_CS(kt_s), &kt_it);
    KtValue kt_k = kt_unit(), kt_v = kt_unit();
    while (kt_v6_sdict_next(&kt_it, &kt_k, &kt_v)) {
        KtValue kt_x = kt_which ? kt_v : kt_k;
        kt_value_retain(kt_ctx, kt_x);
        kt_r = kt_array_push_val(kt_ctx, kt_r, kt_x);
    }
    return kt_r;
}

/* Owned array of the (retained) keys in [lo, hi) of a sorted dict or set. */
KT_MAYBE_UNUSED static KtStorage *kt_sorted_range_keys(KtCtx *kt_ctx, const KtSortedDict *kt_s, KtValue kt_lo, KtValue kt_hi) {
    KtStorage *kt_r = kt_array_new_val(kt_ctx, NULL, 0U);
    KtV6SortedIter kt_it;
    kt_v6_sdict_range(KT_C6_CS(kt_s), kt_lo, kt_hi, &kt_it);
    KtValue kt_k = kt_unit(), kt_v = kt_unit();
    while (kt_v6_sdict_next(&kt_it, &kt_k, &kt_v)) {
        kt_value_retain(kt_ctx, kt_k);
        kt_r = kt_array_push_val(kt_ctx, kt_r, kt_k);
    }
    return kt_r;
}

KT_MAYBE_UNUSED static int64_t kt_u64_to_i64_checked(KtCtx *kt_ctx, uint64_t kt_x) {
    if (KT_UNLIKELY(kt_x > (uint64_t)INT64_MAX)) {
        kt_trap(kt_ctx, KT_ERR_CONVERSION, 0U, "conversion: u64 value out of i64 range");
    }
    return (int64_t)kt_x;
}

KT_MAYBE_UNUSED static uint32_t kt_char_from_i64(KtCtx *kt_ctx, int64_t kt_x) {
    if (KT_UNLIKELY(kt_x < 0 || kt_x > INT64_C(0x10FFFF) || (kt_x >= INT64_C(0xD800) && kt_x <= INT64_C(0xDFFF)))) {
        kt_trap(kt_ctx, KT_ERR_CONVERSION, 0U, "conversion: invalid Unicode scalar value");
    }
    return (uint32_t)kt_x;
}

"#,
        );
    }

    /// C condition (true = mismatch) checking that non-NULL header `p` belongs to
    /// layout `l` (user descriptor, builtin runtime object kind, or closure env set).
    fn desc_mismatch(&self, l: Layout, p: &str) -> Result<String, Vec<String>> {
        let d = &self.lir.layouts[l.index()];
        Ok(match d.kind {
            LayoutKind::Runtime(obj) => {
                let storage = |dt: &str| {
                    format!(
                        "({p}->desc_id != KT_D_STORAGE || ((const KtStorage *)(const void *)({p}))->dtype != {dt})"
                    )
                };
                match obj {
                    RtObj::String => storage("KT_DTYPE_STRING"),
                    RtObj::Bytes => storage("KT_DTYPE_BYTES"),
                    RtObj::ArrayF64 => storage("KT_DTYPE_F64"),
                    RtObj::ArrayI64 => storage("KT_DTYPE_I64"),
                    RtObj::ArrayVal => storage("KT_DTYPE_VAL"),
                    RtObj::Dict => format!(
                        "({p}->desc_id != KT_D_STORAGE || ((const KtStorage *)(const void *)({p}))->epoch != KT_V6_EPOCH_DICT)"
                    ),
                    RtObj::SortedDict | RtObj::Set => format!(
                        "({p}->desc_id != KT_D_STORAGE || ((const KtStorage *)(const void *)({p}))->epoch != KT_V6_EPOCH_SDICT)"
                    ),
                    RtObj::Ord => format!("({p}->desc_id != KT_D_ORD)"),
                    RtObj::Tensor => format!("({p}->desc_id != KT_D_TENSOR)"),
                    RtObj::DevBox => format!("({p}->desc_id != KT_D_DEV_HANDLE)"),
                    RtObj::Foreign => format!("({p}->desc_id != KT_D_FOREIGN)"),
                    RtObj::Closure(cs) => {
                        let mut envs: Vec<String> = self
                            .closure_envs
                            .get(&cs)
                            .map(|m| {
                                m.keys()
                                    .map(|e| {
                                        format!(
                                            "{p}->desc_id != {}U",
                                            image_descriptor_id(*e).unwrap()
                                        )
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        if self.cont_sigs.contains(&cs) {
                            // A first-class continuation called through this
                            // signature is a closure value too.
                            envs.push(format!("{p}->desc_id != KT_D_CONT"));
                        }
                        if envs.is_empty() {
                            "1".to_string()
                        } else {
                            format!("({})", envs.join(" && "))
                        }
                    }
                    RtObj::Dir => {
                        return Err(vec!["linear Dir capability cannot be type-tested".into()]);
                    }
                }
            }
            _ => format!("({p}->desc_id != {}U)", image_descriptor_id(l).unwrap()),
        })
    }

    /// v0.6: the closure trampolines `kt_par_map` (one argument) and
    /// `kt_isolate_run` (no argument) call on another context: a switch on
    /// the closure's env descriptor over every closure signature of that
    /// arity whose parameter and result pack into a `KtValue`.
    ///
    /// Globals: the runtime lends a worker or isolate context the submitting
    /// context's already initialized globals (`rt_async.c`), so the
    /// initializers run once per program, not once per worker and job; a
    /// context that got none (no globals were lent) still initializes its
    /// own.
    ///
    /// v0.6-rc2: a signature shared with a `ctl` / `multi` handler's
    /// continuation is dispatched like any other (Neon B4): its closures are
    /// ordinary closures, and a continuation itself never gets here (it
    /// cannot be marked shared, so `par_map` and `isolate::run` refuse it
    /// first).
    ///
    /// Pods (FB1): a closure over an all-scalar tuple or record reaches the
    /// trampoline through `lower_mir`'s erased wrapper (`erase_pod_closure`),
    /// which boxes with the program's own `Box#n` heap descriptor, so its
    /// signature here is `Erased`. A nominal struct is classified Pod only
    /// after MIR lowering; everywhere else the program boxes it with
    /// `Op::Box` on its Pod layout (`KtBox_N`, `kt_box_pod_N`) and unboxes
    /// it by that descriptor, which is what `pack_kt_value_expr` and
    /// `unpack_kt_value_expr` do here as well.
    fn emit_c6_trampolines(&mut self) -> Result<(), Vec<String>> {
        let has_globals = !self.lir.globals.is_empty();
        let envs = self.closure_envs.clone();
        for arity in [1usize, 0] {
            let (head, elem) = if arity == 1 {
                ("KT_MAYBE_UNUSED static KtValue kt_c6_pm_tramp(KtCtx *kt_ctx, KtValue kt_e, KtHeader *kt_clo, void *kt_aux) {\n    (void)kt_aux;\n    (void)kt_e;\n", "kt_e")
            } else {
                ("KT_MAYBE_UNUSED static KtValue kt_c6_iso_tramp(KtCtx *kt_ctx, KtValue kt_in, void *kt_aux) {\n    (void)kt_aux;\n    KtHeader *kt_clo = kt_in.u.p;\n    KtValue kt_r = kt_unit();\n", "")
            };
            self.out.push_str(head);
            if has_globals {
                self.out.push_str("    if (!kt_ctx->globals) kt_init_program_globals(kt_ctx);\n");
            }
            if arity == 0 {
                self.out.push_str("    if (kt_in.tag != KT_REF || !kt_clo) kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"isolate::run: not a closure\");\n");
            }
            self.out.push_str("    switch (kt_clo->desc_id) {\n");
            for (cs, bindings) in &envs {
                let sig = self.lir.sigs[cs.index()].clone();
                // A leading evidence parameter gets the root (empty) evidence:
                // `par_map` and `isolate::run` take pure closures.
                let ev = usize::from(sig.params.first().is_some_and(|p| p.rep == Rep::Evidence));
                if sig.params.len() != arity + ev {
                    continue;
                }
                let ret_ty = self.c_type(sig.result.rep);
                let Ok(packed) = self.pack_kt_value_expr(sig.result.rep, "kt_x") else { continue };
                let mut call_args = String::from("kt_ctx, kt_clo");
                if ev == 1 {
                    call_args.push_str(", (KtEvidence)NULL");
                }
                let mut prep = String::new();
                if arity == 1 {
                    let p = sig.params[ev];
                    let Ok(un) = self.unpack_kt_value_expr(p.rep, elem, p.mode == Mode::Owned) else { continue };
                    if p.mode == Mode::Owned && matches!(p.rep, Rep::Ref(_) | Rep::Erased) {
                        prep.push_str("kt_value_retain(kt_ctx, kt_e); ");
                    }
                    let _ = write!(prep, "{} kt_a = {}; ", self.c_type(p.rep), un);
                    call_args.push_str(", kt_a");
                }
                for (env, _) in bindings {
                    let id = image_descriptor_id(*env).unwrap();
                    if arity == 1 {
                        let _ = writeln!(self.out, "    case {id}U: {{ {prep}{ret_ty} kt_x = kt_clo_call_{}({call_args}); return {packed}; }}", cs.0);
                    } else {
                        let _ = writeln!(self.out, "    case {id}U: {{ {ret_ty} kt_x = kt_clo_call_{}({call_args}); kt_r = {packed}; break; }}", cs.0);
                    }
                }
            }
            if arity == 1 {
                self.out.push_str("    default: break;\n    }\n    kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"par_map: unsupported closure\");\n}\n\n");
            } else {
                self.out.push_str("    default: kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"isolate::run: unsupported closure\");\n    }\n    kt_value_drop(kt_ctx, kt_in);\n    return kt_r;\n}\n\n");
            }
        }
        Ok(())
    }

    /// One dispatcher per uniform closure signature: switch on the env descriptor
    /// to the unique thunk bound to it (verified one-to-one by `verify_lir`).
    fn emit_closure_dispatchers(&mut self) {
        let envs = self.closure_envs.clone();
        for (cs, bindings) in envs {
            let sig = self.lir.sigs[cs.index()].clone();
            let ret = self.c_type(sig.result.rep);
            let mut params = String::from("KtCtx *kt_ctx, KtHeader *kt_clo");
            let mut args = String::from("kt_ctx, kt_clo");
            for (i, p) in sig.params.iter().enumerate() {
                let _ = write!(params, ", {} kt_a{i}", self.c_type(p.rep));
                let _ = write!(args, ", kt_a{i}");
            }
            let _ = writeln!(
                self.out,
                "KT_MAYBE_UNUSED static {ret} kt_clo_call_{}({params}) {{\n    switch (kt_clo->desc_id) {{",
                cs.0
            );
            for (env, code) in &bindings {
                let cname = &self.fn_names[code].1;
                let _ = writeln!(
                    self.out,
                    "    case {}U: return {cname}({args});",
                    image_descriptor_id(*env).unwrap()
                );
            }
            if self.cont_sigs.contains(&cs) {
                // A continuation called as a closure: resume it with the
                // packed argument under the caller's evidence.
                let a = sig.params[1];
                let packed = self
                    .pack_kt_value_expr(a.rep, "kt_a1")
                    .unwrap_or_else(|_| "kt_unit()".to_string());
                let retain = if a.mode != Mode::Owned && matches!(a.rep, Rep::Ref(_) | Rep::Erased) {
                    "        kt_value_retain(kt_ctx, kt_cin);\n"
                } else {
                    ""
                };
                let z = self.zero_expr(sig.result.rep);
                let _ = writeln!(
                    self.out,
                    "    case KT_D_CONT: {{\n        KtValue kt_cin = {packed};\n{retain}        KtValue kt_cr = kt_cont_call(kt_ctx, kt_clo, kt_a0, kt_cin);\n        if (kt_ctx->status != K_OK) {{\n            return {z};\n        }}"
                );
                if self
                    .emit_kt_value_guard(sig.result.rep, "kt_cr", "continuation result type/descriptor mismatch")
                    .is_ok()
                {
                    let cty = self.c_type(sig.result.rep);
                    let _ = self.emit_consuming_unpack(&cty, "kt_crv", sig.result.rep, "kt_cr", "        ");
                    self.out.push_str("        return kt_crv;\n    }\n");
                } else {
                    let _ = writeln!(self.out, "        return {z};\n    }}");
                }
            }
            let _ = writeln!(
                self.out,
                "    default: break;\n    }}\n    kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"internal: closure descriptor mismatch\");\n}}\n"
            );
        }
    }

    /// Number of per-`KtCtx` global slots: program globals plus one reserved slot
    /// keeping the last shared-mode export result alive for `BytesView`/`F64Slice`.
    fn global_slots(&self) -> usize {
        let reserved = usize::from(
            self.config.is_some() && matches!(self.mode, EmitMode::Shared) && !self.exports.is_empty(),
        );
        self.lir.globals.len() + reserved
    }

    fn emit_globals_init(&mut self) -> Result<(), Vec<String>> {
        let n = self.global_slots();
        let _ = writeln!(
            self.out,
            "KT_MAYBE_UNUSED static void kt_init_program_globals(KtCtx *kt_ctx) {{\n    (void)kt_ctx;"
        );
        if n > 0 {
            let _ = writeln!(self.out, "    kt_ctx_init_globals(kt_ctx, (size_t){n}U);");
        }
        if n > self.lir.globals.len() {
            let _ = writeln!(
                self.out,
                "    kt_ctx_set_global(kt_ctx, (size_t){}U, kt_unit());",
                self.lir.globals.len()
            );
        }
        for (gi, g) in self.lir.globals.iter().enumerate() {
            let cname = self.fn_names[&g.init].1.clone();
            let cty = self.c_type(g.val.rep);
            let packed = self.pack_kt_value_expr(g.val.rep, "kt_g")?;
            let _ = writeln!(
                self.out,
                "    {{\n        {cty} kt_g = {cname}(kt_ctx);\n        kt_ctx_set_global(kt_ctx, (size_t){gi}U, {packed});\n    }}"
            );
        }
        self.out.push_str("}\n\n");
        let _ = writeln!(
            self.out,
            "KT_MAYBE_UNUSED static void kt_release_program_globals(KtCtx *kt_ctx, void *kt_raw) {{\n    (void)kt_raw;\n    kt_ctx_init_globals(kt_ctx, 0U);\n}}\n"
        );
        Ok(())
    }

    fn emit_pod_forward_decls(&mut self) {
        let mut any = false;
        for (i, d) in self.lir.layouts.iter().enumerate() {
            if d.kind.is_pod() {
                let _ = writeln!(self.out, "typedef struct KtPod_{i}_s KtPod_{i};");
                any = true;
            }
        }
        if any {
            self.out.push('\n');
        }
    }

    fn emit_sig_typedefs(&mut self) {
        if self.lir.sigs.is_empty() {
            return;
        }
        // Forward-declare struct wrappers for any cyclic function pointer signatures.
        for &sig_id in &self.cyclic_sigs {
            let _ = writeln!(
                self.out,
                "typedef struct KtFn_{0}_s KtFn_{0};",
                sig_id.0
            );
        }
        // Emit acyclic typedefs in topological order.
        for &sig_id in &self.sig_order {
            if self.cyclic_sigs.contains(&sig_id) {
                continue;
            }
            let sig = &self.lir.sigs[sig_id.index()];
            let ret = self.c_type(sig.result.rep);
            let mut params = String::from("KtCtx *");
            for p in &sig.params {
                let _ = write!(params, ", {}", self.c_type(p.rep));
            }
            let _ = writeln!(
                self.out,
                "typedef {ret} (*KtFn_{0})({params});",
                sig_id.0
            );
        }
        // Emit cyclic struct definitions now that all forward names exist.
        for &sig_id in &self.cyclic_sigs {
            let sig = &self.lir.sigs[sig_id.index()];
            let ret = self.c_type(sig.result.rep);
            let mut params = String::from("KtCtx *");
            for p in &sig.params {
                let _ = write!(params, ", {}", self.c_type(p.rep));
            }
            let _ = writeln!(
                self.out,
                "struct KtFn_{0}_s {{ {ret} (*fn)({params}); }};",
                sig_id.0
            );
        }
        self.out.push('\n');
    }

    fn emit_layouts(&mut self) {
        // 1. Emit Pod & Dual structs in topological dependency order.
        let pod_order = self.pod_order.clone();
        for layout in pod_order {
            let i = layout.0;
            let d = &self.lir.layouts[layout.index()];
            match d.kind {
                LayoutKind::Dual => {
                    let _ = writeln!(
                        self.out,
                        "struct KtPod_{i}_s {{\n\
                         \x20   double primal;\n\
                         \x20   double tangent;\n\
                         }};\n\
                         _Static_assert(sizeof(KtPod_{i}) == 16 && _Alignof(KtPod_{i}) == 8, \"Dual layout {i} ABI\");\n\
                         _Static_assert(offsetof(KtPod_{i}, primal) == 0 && offsetof(KtPod_{i}, tangent) == 8, \"Dual layout {i} offsets\");\n"
                    );
                }
                LayoutKind::Pod => {
                    if d.size == 0 {
                        let _ = writeln!(
                            self.out,
                            "struct KtPod_{i}_s {{\n\
                             \x20   uint8_t _zst;\n\
                             }};\n"
                        );
                    } else {
                        let _ = writeln!(self.out, "struct KtPod_{i}_s {{");
                        let mut cursor = 0u32;
                        let mut first = true;
                        let mut field_asserts = Vec::new();
                        for (fidx, (val, &off)) in d.fields.iter().zip(&d.offsets).enumerate() {
                            let (fsz, _) = size_align(self.lir, val.rep);
                            if fsz == 0 {
                                continue;
                            }
                            if off > cursor {
                                let pad = off - cursor;
                                if first {
                                    let _ = writeln!(
                                        self.out,
                                        "    _Alignas({}) uint8_t _pad_{fidx}[{pad}];",
                                        d.align
                                    );
                                    first = false;
                                } else {
                                    let _ = writeln!(self.out, "    uint8_t _pad_{fidx}[{pad}];");
                                }
                            }
                            let cty = self.c_type(val.rep);
                            if first {
                                let _ = writeln!(
                                    self.out,
                                    "    _Alignas({}) {cty} f{fidx};",
                                    d.align
                                );
                                first = false;
                            } else {
                                let _ = writeln!(self.out, "    {cty} f{fidx};");
                            }
                            field_asserts.push((fidx, off));
                            cursor = off + fsz;
                        }
                        if cursor < d.size {
                            let pad = d.size - cursor;
                            if first {
                                let _ = writeln!(
                                    self.out,
                                    "    _Alignas({}) uint8_t _pad_tail[{pad}];",
                                    d.align
                                );
                            } else {
                                let _ = writeln!(self.out, "    uint8_t _pad_tail[{pad}];");
                            }
                        }
                        let _ = writeln!(self.out, "}};");
                        let _ = writeln!(
                            self.out,
                            "_Static_assert(sizeof(KtPod_{i}) == {} && _Alignof(KtPod_{i}) == {}, \"Pod layout {i} ABI\");",
                            d.size, d.align
                        );
                        for (fidx, off) in field_asserts {
                            let _ = writeln!(
                                self.out,
                                "_Static_assert(offsetof(KtPod_{i}, f{fidx}) == {off}, \"Pod layout {i} f{fidx}\");"
                            );
                        }
                        self.out.push('\n');
                    }
                }
                LayoutKind::Heap | LayoutKind::Runtime(_) => {}
            }

            // Boxed carrier struct + ISO C11 helper for Pod/Dual so Op::Box/Op::Unbox/GuardDescriptor work seamlessly.
            if d.kind.is_pod() && d.align <= 64 {
                let desc_id = image_descriptor_id(layout).unwrap();
                let single_tag = *d.tags.iter().next().unwrap();
                let _ = writeln!(
                    self.out,
                    "typedef struct {{\n\
                     \x20   KtHeader h;\n\
                     \x20   KtPod_{i} payload;\n\
                     }} KtBox_{i};\n\
                     _Static_assert(offsetof(KtBox_{i}, h) == 0 && _Alignof(KtBox_{i}) <= 64, \"Box layout {i} ABI\");\n\
                     _Static_assert(sizeof(KtBox_{i}) <= UINT32_MAX, \"Box layout {i} size fits u32\");\n\
                     KT_MAYBE_UNUSED static inline KtValue kt_box_pod_{i}(KtCtx *kt_ctx, KtPod_{i} kt_val) {{\n\
                     \x20   KtHeader *kt_b = kt_alloc(kt_ctx, {desc_id}U, {single_tag}U);\n\
                     \x20   ((KtBox_{i} *)kt_b)->payload = kt_val;\n\
                     \x20   return kt_ref(kt_b);\n\
                     }}\n"
                );
            }
        }

        // 2. Emit Heap structs (`KtHeader h;` + contiguous strong `KtHeader *` fields + payload).
        for (idx, d) in self.lir.layouts.iter().enumerate() {
            if d.kind != LayoutKind::Heap {
                continue;
            }
            let _ = writeln!(self.out, "typedef struct {{");
            let _ = writeln!(self.out, "    _Alignas({}) KtHeader h;", d.align);
            let mut cursor = 16u32;
            let mut field_asserts = Vec::new();
            for (fidx, (val, &off)) in d.fields.iter().zip(&d.offsets).enumerate() {
                let (fsz, _) = size_align(self.lir, val.rep);
                if fsz == 0 {
                    continue;
                }
                if off > cursor {
                    let pad = off - cursor;
                    let _ = writeln!(self.out, "    uint8_t _pad_{fidx}[{pad}];");
                }
                let cty = self.c_type(val.rep);
                let _ = writeln!(self.out, "    {cty} f{fidx};");
                field_asserts.push((fidx, off));
                cursor = off + fsz;
            }
            if cursor < d.size {
                let pad = d.size - cursor;
                let _ = writeln!(self.out, "    uint8_t _pad_tail[{pad}];");
            }
            let _ = writeln!(self.out, "}} KtHeap_{idx};");
            let _ = writeln!(
                self.out,
                "_Static_assert(sizeof(KtHeap_{idx}) == {} && _Alignof(KtHeap_{idx}) == {}, \"Heap layout {idx} ABI\");",
                d.size, d.align
            );
            let _ = writeln!(
                self.out,
                "_Static_assert(offsetof(KtHeap_{idx}, h) == 0, \"Heap layout {idx} header\");"
            );
            for (fidx, off) in field_asserts {
                let _ = writeln!(
                    self.out,
                    "_Static_assert(offsetof(KtHeap_{idx}, f{fidx}) == {off}, \"Heap layout {idx} f{fidx}\");"
                );
            }
            self.out.push('\n');
        }
    }

    fn emit_image_table(&mut self) {
        let n = self.lir.layouts.len();
        let _ = writeln!(
            self.out,
            "static const KtTypeDesc kt_user_descs[KT_D_BUILTIN_COUNT + {n}] = {{"
        );
        for _ in 0..BUILTIN_DESCRIPTOR_COUNT {
            self.out.push_str("    { 0U, 0U, 0U, 0U },\n");
        }
        for (i, d) in self.lir.layouts.iter().enumerate() {
            match d.kind {
                LayoutKind::Heap => {
                    let nstrong = d
                        .fields
                        .iter()
                        .filter(|v| matches!(v.rep, Rep::Ref(_)))
                        .count();
                    let _ = writeln!(
                        self.out,
                        "    {{ (uint32_t)sizeof(KtHeap_{i}), (uint32_t)_Alignof(KtHeap_{i}), {nstrong}U, KT_SCAN_FIXED }}, /* Layout({i}) desc_id={} */",
                        image_descriptor_id(Layout(i as u32)).unwrap()
                    );
                }
                LayoutKind::Runtime(_) => {
                    let _ = writeln!(
                        self.out,
                        "    {{ 0U, 0U, 0U, 0U }}, /* Runtime object Layout({i}) (builtin descriptor) */"
                    );
                }
                LayoutKind::Pod | LayoutKind::Dual => {
                    if d.align <= 64 {
                        let _ = writeln!(
                            self.out,
                            "    {{ (uint32_t)sizeof(KtBox_{i}), (uint32_t)_Alignof(KtBox_{i}), 0U, KT_SCAN_FIXED }}, /* Boxed Layout({i}) desc_id={} */",
                            image_descriptor_id(Layout(i as u32)).unwrap()
                        );
                    } else {
                        let _ = writeln!(
                            self.out,
                            "    {{ 0U, 0U, 0U, 0U }}, /* Unboxable Pod Layout({i}) */"
                        );
                    }
                }
            }
        }
        let _ = writeln!(
            self.out,
            "}};\n\
             static const KtImage kt_image = {{\n\
             \x20   kt_user_descs,\n\
             \x20   (uint32_t)(KT_D_BUILTIN_COUNT + {n})\n\
             }};\n\
             \n\
             KT_MAYBE_UNUSED static void kt_ensure_image(KtCtx *kt_ctx) {{\n\
             \x20   if (kt_ctx->image == NULL) {{\n\
             \x20       kt_ctx_set_image(kt_ctx, &kt_image);\n\
             \x20   }} else if (kt_ctx->image != &kt_image) {{\n\
             \x20       kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"context bound to different image\");\n\
             \x20   }}\n\
             }}\n"
        );
    }

    fn emit_extern_decls(&mut self) {
        if self.lir.externs.is_empty() {
            return;
        }
        for (sym, sig_id) in &self.lir.externs {
            let cname = &self.extern_names[sym];
            if let Some(x) = crate::ffi::thunk_index(cname).and_then(|i| self.lir.ffi.externs.get(i).map(|x| (i, x))) {
                self.out.push_str(&crate::ffi::thunk_c(x.0, x.1));
                continue;
            }
            let sig = &self.lir.sigs[sig_id.index()];
            let ret = self.c_type(sig.result.rep);
            let mut params = String::from("KtCtx *");
            for p in &sig.params {
                let _ = write!(params, ", {}", self.c_type(p.rep));
            }
            let _ = writeln!(self.out, "extern {ret} {cname}({params});");
        }
        self.out.push('\n');
    }

    fn emit_fn_forward_decls(&mut self) {
        for (sym, fun) in &self.lir.funcs {
            let (_, cname) = &self.fn_names[sym];
            let sig = &self.lir.sigs[fun.sig.index()];
            let ret = self.c_type(sig.result.rep);
            let mut params = String::from("KtCtx *kt_ctx");
            for (i, p) in sig.params.iter().enumerate() {
                let _ = write!(params, ", {} kt_p_{i}", self.c_type(p.rep));
            }
            let linkage = if self.link_imported.contains_key(sym) {
                "extern "
            } else if self.link_provided.contains_key(sym) {
                ""
            } else {
                "KT_MAYBE_UNUSED static "
            };
            let _ = writeln!(self.out, "{linkage}{ret} {cname}({params});");
        }
        if !self.tail_bounce.is_empty() {
            // v0.3 tail requests: a `_tb` body returns a tail call as a
            // request (the step to run, its arguments, and a closure to
            // drop after it) to the driver loop under the function's name.
            // A word holds any argument a request carries: a boxed value
            // or a plain struct (Pod) by value too, and the request has a
            // word for every argument of the widest step (rc2 Fable H5).
            let mut reps: Vec<Rep> = Vec::new();
            for sym in &self.tail_bounce {
                let fun = &self.lir.funcs[sym];
                reps.extend(self.lir.sigs[fun.sig.index()].params.iter().map(|p| p.rep));
            }
            for cs in &self.tail_clo_sigs {
                reps.extend(self.lir.sigs[cs.index()].params.iter().map(|p| p.rep));
            }
            let width = self
                .tail_bounce
                .iter()
                .map(|s| self.lir.sigs[self.lir.funcs[s].sig.index()].params.len())
                .chain(self.tail_clo_sigs.iter().map(|cs| self.lir.sigs[cs.index()].params.len()))
                .max()
                .unwrap_or(0)
                .max(1);
            let mut pods: BTreeSet<String> = BTreeSet::new();
            for r in reps {
                if let Rep::Pod(_) = r {
                    pods.insert(self.c_type(r));
                }
            }
            let mut members = String::from("int64_t i; double d; void *p; KtValue v;");
            for p in &pods {
                let _ = write!(members, " {p} m_{p};");
            }
            let _ = write!(
                self.out,
                "typedef union KtTailWord {{ {members} }} KtTailWord;\n\
                 typedef struct KtTailReq KtTailReq;\n\
                 typedef void (*KtTailStep)(KtCtx *, KtTailReq *, KtTailReq *, void *);\n\
                 struct KtTailReq {{ KtTailStep step; KtHeader *env; int drop_env; KtTailWord a[{width}]; }};\n",
            );
            for sym in self.tail_bounce.clone() {
                let fun = &self.lir.funcs[&sym];
                let (fn_idx, cname) = self.fn_names[&sym].clone();
                let sig = &self.lir.sigs[fun.sig.index()];
                let ret = self.c_type(sig.result.rep);
                let mut params = String::from("KtCtx *kt_ctx");
                for (i, p) in sig.params.iter().enumerate() {
                    let _ = write!(params, ", {} kt_p_{i}", self.c_type(p.rep));
                }
                let _ = writeln!(
                    self.out,
                    "KT_MAYBE_UNUSED static {ret} {cname}_tb({params}, KtTailReq *kt_treq);\n\
                     KT_MAYBE_UNUSED static void kt_tstep_{fn_idx}(KtCtx *kt_ctx, KtTailReq *kt_cur, KtTailReq *kt_next, void *kt_out);"
                );
            }
            for cs in self.tail_clo_sigs.clone() {
                let _ = writeln!(
                    self.out,
                    "KT_MAYBE_UNUSED static void kt_tstepclo_{}(KtCtx *kt_ctx, KtTailReq *kt_cur, KtTailReq *kt_next, void *kt_out);",
                    cs.0
                );
            }
        }
        self.out.push('\n');
    }

    /// The C expression reading tail-request word `i` as a `rep` value.
    fn tail_word_get(&self, rep: Rep, i: usize) -> String {
        let cty = self.c_type(rep);
        match rep {
            Rep::Pod(_) => format!("kt_cur->a[{i}].m_{cty}"),
            Rep::Erased => format!("kt_cur->a[{i}].v"),
            Rep::F64 | Rep::F32 => format!("({cty})kt_cur->a[{i}].d"),
            Rep::Ref(_) | Rep::Evidence => format!("({cty})kt_cur->a[{i}].p"),
            _ => format!("({cty})kt_cur->a[{i}].i"),
        }
    }

    /// The C statement storing `expr` (a `rep` value) in request word `i`.
    fn tail_word_set(&self, rep: Rep, i: usize, expr: &str) -> String {
        match rep {
            Rep::Pod(_) => format!("kt_treq->a[{i}].m_{} = {expr};", self.c_type(rep)),
            Rep::Erased => format!("kt_treq->a[{i}].v = {expr};"),
            Rep::F64 | Rep::F32 => format!("kt_treq->a[{i}].d = (double){expr};"),
            Rep::Ref(_) | Rep::Evidence => format!("kt_treq->a[{i}].p = (void *){expr};"),
            _ => format!("kt_treq->a[{i}].i = (int64_t){expr};"),
        }
    }

    /// v0.3 tail requests: one step per trampolined function (run its `_tb`
    /// body with the request's arguments) and one per closure signature a
    /// request dispatches through (the trampolined thunk bound to the env's
    /// descriptor, or the ordinary dispatcher).
    fn emit_tail_steps(&mut self) {
        if self.tail_bounce.is_empty() {
            return;
        }
        for sym in self.tail_bounce.clone() {
            let fun = &self.lir.funcs[&sym];
            let (fn_idx, cname) = self.fn_names[&sym].clone();
            let sig = self.lir.sigs[fun.sig.index()].clone();
            let ret = self.c_type(sig.result.rep);
            let mut args = String::from("kt_ctx");
            for (i, p) in sig.params.iter().enumerate() {
                let _ = write!(args, ", {}", self.tail_word_get(p.rep, i));
            }
            let _ = writeln!(
                self.out,
                "KT_MAYBE_UNUSED static void kt_tstep_{fn_idx}(KtCtx *kt_ctx, KtTailReq *kt_cur, KtTailReq *kt_next, void *kt_out) {{\n\
                 \x20   (void)kt_cur;\n\
                 \x20   *({ret} *)kt_out = {cname}_tb({args}, kt_next);\n\
                 }}"
            );
        }
        for cs in self.tail_clo_sigs.clone() {
            let sig = self.lir.sigs[cs.index()].clone();
            let ret = self.c_type(sig.result.rep);
            let mut args = String::new();
            for (i, p) in sig.params.iter().enumerate() {
                let _ = write!(args, ", {}", self.tail_word_get(p.rep, i));
            }
            let _ = writeln!(
                self.out,
                "KT_MAYBE_UNUSED static void kt_tstepclo_{}(KtCtx *kt_ctx, KtTailReq *kt_cur, KtTailReq *kt_next, void *kt_out) {{\n\
                 \x20   KtHeader *kt_clo = kt_cur->env;\n\
                 \x20   (void)kt_next;\n\
                 \x20   switch (kt_clo->desc_id) {{",
                cs.0
            );
            let bindings = self.closure_envs.get(&cs).cloned().unwrap_or_default();
            for (env, code) in &bindings {
                if self.tail_bounce.contains(code) {
                    let cname = &self.fn_names[code].1;
                    let _ = writeln!(
                        self.out,
                        "    case {}U: *({ret} *)kt_out = {cname}_tb(kt_ctx, kt_clo{args}, kt_next); return;",
                        image_descriptor_id(*env).unwrap()
                    );
                }
            }
            let _ = writeln!(
                self.out,
                "    default: break;\n    }}\n    *({ret} *)kt_out = kt_clo_call_{}(kt_ctx, kt_clo{args});\n}}",
                cs.0
            );
        }
        self.out.push('\n');
    }

    fn emit_immortal_singletons(&mut self) {
        if self.immortal_singletons.is_empty() {
            return;
        }
        let singletons: Vec<(Layout, u16)> = self.immortal_singletons.iter().copied().collect();
        for (layout, tag) in singletons {
            let desc_id = image_descriptor_id(layout).unwrap();
            let _ = writeln!(
                self.out,
                "KT_MAYBE_UNUSED static KtHeap_{0} kt_immortal_{0}_{tag} = {{\n\
                 \x20   .h = {{ .desc_id = {desc_id}U, .tag = {tag}U, .flags = 0 }}\n\
                 }};",
                layout.0
            );
        }
        self.out.push('\n');
    }

    fn emit_tape_post_trampolines(&mut self) -> Result<(), Vec<String>> {
        if self.tape_posts.is_empty() {
            return Ok(());
        }
        let posts: Vec<Sym> = self.tape_posts.iter().cloned().collect();
        for sym in posts {
            let (fn_idx, callee_name) = self.fn_names[&sym].clone();
            let fun = &self.lir.funcs[&sym];
            let sig = &self.lir.sigs[fun.sig.index()];
            let n_caps = sig.params.len() - 1;
            let _ = writeln!(
                self.out,
                "KT_MAYBE_UNUSED static KtValue kt_post_tramp_{fn_idx}(KtCtx *kt_ctx, KtValue kt_ans, KtValue *kt_caps, size_t kt_n) {{\n\
                 \x20   (void)kt_ctx; (void)kt_caps; (void)kt_n;\n\
                 \x20   if (KT_UNLIKELY(kt_n != (size_t){n_caps}U)) {{\n\
                 \x20       kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"tape capture arity mismatch\");\n\
                 \x20   }}"
            );
            let ans_rep = sig.params[0].rep;
            self.emit_kt_value_guard(ans_rep, "kt_ans", "tape answer type/descriptor mismatch")?;
            if n_caps > 0 {
                self.out.push_str(
                    "    if (KT_UNLIKELY(kt_caps == NULL)) {\n\
                     \x20       kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"tape missing captures\");\n\
                     \x20   }\n",
                );
                for (ci, pval) in sig.params[1..].iter().enumerate() {
                    self.emit_kt_value_guard(
                        pval.rep,
                        &format!("kt_caps[{ci}]"),
                        "tape capture type/descriptor mismatch",
                    )?;
                }
            }
            let mut call_args = vec!["kt_ctx".to_string()];
            let ans_cty = self.c_type(ans_rep);
            self.emit_consuming_unpack(&ans_cty, "kt_pa_0", ans_rep, "kt_ans", "    ")?;
            call_args.push("kt_pa_0".to_string());
            for (ci, pval) in sig.params[1..].iter().enumerate() {
                let cty = self.c_type(pval.rep);
                let var = format!("kt_pa_{}", ci + 1);
                let src = format!("kt_caps[{ci}]");
                self.emit_consuming_unpack(&cty, &var, pval.rep, &src, "    ")?;
                call_args.push(var);
            }
            let ret_cty = self.c_type(sig.result.rep);
            let _ = writeln!(
                self.out,
                "    {ret_cty} kt_pres = {callee_name}({});",
                call_args.join(", ")
            );
            let packed = self.pack_kt_value_expr(sig.result.rep, "kt_pres")?;
            let _ = writeln!(self.out, "    return {packed};\n}}\n");
        }
        Ok(())
    }

    fn emit_consuming_unpack(
        &mut self,
        cty: &str,
        dst_var: &str,
        rep: Rep,
        val_expr: &str,
        indent: &str,
    ) -> Result<(), Vec<String>> {
        if let Rep::Pod(l) = rep {
            let _ = writeln!(
                self.out,
                "{indent}{cty} {dst_var} = ((const KtBox_{0} *)(({val_expr}).u.p))->payload;\n\
                 {indent}kt_drop(kt_ctx, ({val_expr}).u.p);",
                l.0
            );
        } else {
            let expr = self.unpack_kt_value_expr(rep, val_expr, true)?;
            let _ = writeln!(self.out, "{indent}{cty} {dst_var} = {expr};");
        }
        Ok(())
    }

    fn emit_kt_value_guard(
        &mut self,
        rep: Rep,
        val_expr: &str,
        err_msg: &str,
    ) -> Result<(), Vec<String>> {
        let cond = match rep {
            Rep::Unit => format!("({val_expr}).tag != KT_UNIT"),
            Rep::I64 | Rep::Bool => format!("({val_expr}).tag != KT_INT"),
            Rep::I32 => format!(
                "({val_expr}).tag != KT_INT || ({val_expr}).u.i < INT32_MIN || ({val_expr}).u.i > INT32_MAX"
            ),
            Rep::U8 => format!(
                "({val_expr}).tag != KT_INT || ({val_expr}).u.i < 0 || ({val_expr}).u.i > 255"
            ),
            Rep::F64 | Rep::F32 => format!("({val_expr}).tag != KT_FLOAT"),
            Rep::I8 => format!(
                "({val_expr}).tag != KT_INT || ({val_expr}).u.i < INT8_MIN || ({val_expr}).u.i > INT8_MAX"
            ),
            Rep::I16 => format!(
                "({val_expr}).tag != KT_INT || ({val_expr}).u.i < INT16_MIN || ({val_expr}).u.i > INT16_MAX"
            ),
            Rep::U16 => format!(
                "({val_expr}).tag != KT_INT || ({val_expr}).u.i < 0 || ({val_expr}).u.i > INT64_C(65535)"
            ),
            Rep::U32 => format!(
                "({val_expr}).tag != KT_INT || ({val_expr}).u.i < 0 || ({val_expr}).u.i > INT64_C(4294967295)"
            ),
            Rep::U64 => format!("({val_expr}).tag != KT_INT"),
            Rep::Char => format!(
                "({val_expr}).tag != KT_INT || ({val_expr}).u.i < 0 || ({val_expr}).u.i > INT64_C(1114111) || (({val_expr}).u.i >= INT64_C(55296) && ({val_expr}).u.i <= INT64_C(57343))"
            ),
            Rep::Ref(l) | Rep::Pod(l) => {
                let m = self.desc_mismatch(l, &format!("({val_expr}).u.p"))?;
                format!("({val_expr}).tag != KT_REF || ({val_expr}).u.p == NULL || {m}")
            }
            Rep::Erased => format!("({val_expr}).tag > KT_REF"),
            Rep::Evidence | Rep::Prompt | Rep::Token(_) | Rep::FnPtr(_) => {
                return Err(vec![format!(
                    "representation {rep:?} cannot be unpacked from KtValue"
                )]);
            }
        };
        let _ = writeln!(
            self.out,
            "    if (KT_UNLIKELY({cond})) {{\n\
             \x20       kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"{err_msg}\");\n\
             \x20   }}"
        );
        if rep == Rep::F32 {
            let _ = writeln!(
                self.out,
                "    (void)kt_f64_to_f32_checked(kt_ctx, ({val_expr}).u.f);"
            );
        }
        Ok(())
    }

    /// The handler pushed on `prompt` in `fun`, when its clauses read captures.
    fn prompt_caps_handler(&self, fun: &Fun, prompt: V) -> Option<HandlerId> {
        fun.blocks.iter().flat_map(|b| &b.insts).find_map(|(_, op, _)| match op {
            Op::PushPrompt { prompt: p, handler, .. }
                if *p == prompt && self.handler_caps.contains_key(handler) =>
            {
                Some(*handler)
            }
            _ => None,
        })
    }

    fn emit_handler_clauses(&mut self) -> Result<(), Vec<String>> {
        // A handler whose resuming clauses capture locals keeps them next to
        // its stack prompt; the clause reaches them through `kt_prompt`.
        let containers: Vec<(HandlerId, Vec<Rep>)> =
            self.handler_caps.iter().map(|(h, r)| (*h, r.clone())).collect();
        for (hid, reps) in containers {
            let _ = writeln!(self.out, "typedef struct {{\n    KtPrompt p;");
            for (i, r) in reps.iter().enumerate() {
                let cty = self.c_type(*r);
                let _ = writeln!(self.out, "    {cty} c{i};");
            }
            let bound = self.prompt_caps_bytes(&reps);
            let _ = writeln!(
                self.out,
                "}} KtPromptCaps_{0};\n_Static_assert(sizeof(KtPromptCaps_{0}) <= {bound}, \"prompt capture container fits its frame allowance\");\n",
                hid.0
            );
        }
        for (hid, h) in self.lir.handlers.iter().enumerate() {
            if h.clauses.is_empty() {
                continue;
            }
            let has_state = h.state.is_some();
            let mut clause_fns = Vec::with_capacity(h.clauses.len());
            for (ci, sym) in h.clauses.iter().enumerate() {
                let fun = &self.lir.funcs[sym];
                let sig = &self.lir.sigs[fun.sig.index()];
                let callee_name = self.fn_names[sym].1.clone();
                let wrap_name = format!("kt_clause_{hid}_{ci}");
                let _ = writeln!(
                    self.out,
                    "KT_MAYBE_UNUSED static void {wrap_name}(KtCtx *kt_ctx, KtEvidence kt_ev, KtPrompt *kt_prompt, const KtValue *kt_args, KtValue *kt_state, KtValue *kt_out) {{"
                );
                self.out.push_str(
                    "    (void)kt_ctx; (void)kt_ev; (void)kt_prompt; (void)kt_args; (void)kt_state; (void)kt_out;\n",
                );

                // Direct-prompt v0.2b clause ABI: fn(Evidence, Prompt, args...) -> Res
                // Clause itself manages kt_prompt_take / kt_prompt_resume / kt_tape_push / kt_abort_set.
                if sig.params.get(1) == Some(&Val::copy(Rep::Prompt)) {
                    self.out.push_str(
                        "    if (KT_UNLIKELY(kt_prompt == NULL)) {\n\
                         \x20       kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"prompt clause missing prompt\");\n\
                         \x20   }\n",
                    );
                    let arg_count = sig.params.len() - 2;
                    if arg_count > 0 {
                        self.out.push_str(
                            "    if (KT_UNLIKELY(kt_args == NULL)) {\n\
                             \x20       kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"clause missing args\");\n\
                             \x20   }\n",
                        );
                        for (arg_idx, pval) in sig.params[2..].iter().enumerate() {
                            self.emit_kt_value_guard(
                                pval.rep,
                                &format!("kt_args[{arg_idx}]"),
                                "clause argument type/descriptor mismatch",
                            )?;
                        }
                    }
                    // The clause sees only the handlers around its own
                    // handler (its installation-time evidence), never the
                    // prompts pushed inside the handled body.
                    self.out.push_str(
                        "    KtEvFrame kt_clause_barrier;\n\
                         \x20   KtEvidence kt_clause_ev = kt_ev_push_barrier(kt_ctx, &kt_clause_barrier, kt_prompt->outer_evidence, kt_prompt);\n",
                    );
                    let mut call_args = vec!["kt_ctx".to_string(), "kt_clause_ev".to_string(), "kt_prompt".to_string()];
                    for (arg_idx, pval) in sig.params[2..].iter().enumerate() {
                        let pi = 2 + arg_idx;
                        let arg_expr = format!("kt_args[{arg_idx}]");
                        if pval.mode == Mode::Owned {
                            let _ = writeln!(self.out, "    kt_value_retain(kt_ctx, {arg_expr});");
                        }
                        let cty = self.c_type(pval.rep);
                        let unpack = self.unpack_kt_value_expr(
                            pval.rep,
                            &arg_expr,
                            pval.mode == Mode::Owned,
                        )?;
                        let _ = writeln!(self.out, "    {cty} kt_a_{pi} = {unpack};");
                        call_args.push(format!("kt_a_{pi}"));
                    }
                    let ret_ty = self.c_type(sig.result.rep);
                    let _ = writeln!(
                        self.out,
                        "    {ret_ty} kt_res = {callee_name}({});",
                        call_args.join(", ")
                    );
                    let packed = self.pack_kt_value_expr(sig.result.rep, "kt_res")?;
                    self.out.push_str(
                        "    if (KT_LIKELY(kt_ctx->status == K_OK && !(kt_ctx->finalizer_trapped && kt_ctx->finalizer_boundary == NULL))) {\n\
                         \x20       if (kt_out != NULL) {\n",
                    );
                    let _ = writeln!(self.out, "            *kt_out = {packed};");
                    self.out.push_str("        } else {\n");
                    if sig.result.mode == Mode::Owned {
                        match sig.result.rep {
                            Rep::Ref(_) => {
                                self.out.push_str("            kt_drop(kt_ctx, kt_res);\n");
                            }
                            Rep::Erased => {
                                self.out.push_str("            kt_value_drop(kt_ctx, kt_res);\n");
                            }
                            _ => {
                                self.out.push_str("            (void)kt_res;\n");
                            }
                        }
                    } else {
                        self.out.push_str("            (void)kt_res;\n");
                    }
                    self.out.push_str("        }\n    }\n}\n");
                    clause_fns.push(wrap_name);
                    continue;
                }

                // F6: Read handler state WITHOUT clearing `kt_prompt->occupied` prior to
                // invoking the clause, so any trap/longjmp inside a finalizer boundary leaves
                // any surviving outer prompt completely intact (`occupied == 1`, valid state_slot).
                let arg_start = if has_state {
                    self.out.push_str(
                        "    KtValue kt_st_val = kt_unit();\n\
                         \x20   int kt_from_prompt = 0;\n\
                         \x20   if (kt_state != NULL) {\n\
                         \x20       kt_st_val = *kt_state;\n\
                         \x20   } else if (kt_prompt != NULL) {\n\
                         \x20       if (KT_UNLIKELY(!kt_prompt->occupied)) {\n\
                         \x20           kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"empty state\");\n\
                         \x20       }\n\
                         \x20       kt_st_val = kt_prompt->state_slot;\n\
                         \x20       kt_from_prompt = 1;\n\
                         \x20   } else {\n\
                         \x20       kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"stateful clause requires state or prompt\");\n\
                         \x20   }\n",
                    );
                    let st_param = sig.params[1];
                    self.emit_kt_value_guard(
                        st_param.rep,
                        "kt_st_val",
                        "clause state type/descriptor mismatch",
                    )?;
                    2usize
                } else {
                    1usize
                };

                // Validate operation args (including F32 finite range) before retaining any owned parameters.
                let arg_count = sig.params.len() - arg_start;
                if arg_count > 0 {
                    self.out.push_str(
                        "    if (KT_UNLIKELY(kt_args == NULL)) {\n\
                         \x20       kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"clause missing args\");\n\
                         \x20   }\n",
                    );
                    for (arg_idx, pval) in sig.params[arg_start..].iter().enumerate() {
                        self.emit_kt_value_guard(
                            pval.rep,
                            &format!("kt_args[{arg_idx}]"),
                            "clause argument type/descriptor mismatch",
                        )?;
                    }
                }

                // Unpack verified parameters with ownership-preserving retains for Owned params.
                let mut call_args = vec!["kt_ctx".to_string()];
                // Param 0: Evidence (always use prompt's saved outer_evidence when prompt is active)
                let ev_ty = self.c_type(sig.params[0].rep);
                let _ = writeln!(
                    self.out,
                    "    {ev_ty} kt_a_0 = (kt_prompt != NULL) ? kt_prompt->outer_evidence : kt_ev;"
                );
                call_args.push("kt_a_0".to_string());

                // Param 1 (when stateful): state
                if has_state {
                    let st_param = sig.params[1];
                    if st_param.mode == Mode::Owned {
                        self.out.push_str("    kt_value_retain(kt_ctx, kt_st_val);\n");
                    }
                    let cty = self.c_type(st_param.rep);
                    let unpack = self.unpack_kt_value_expr(
                        st_param.rep,
                        "kt_st_val",
                        st_param.mode == Mode::Owned,
                    )?;
                    let _ = writeln!(self.out, "    {cty} kt_a_1 = {unpack};");
                    call_args.push("kt_a_1".to_string());
                }

                // Remaining params: operation arguments from `kt_args[0..]`
                for (arg_idx, pval) in sig.params[arg_start..].iter().enumerate() {
                    let pi = arg_start + arg_idx;
                    let arg_expr = format!("kt_args[{arg_idx}]");
                    if pval.mode == Mode::Owned {
                        let _ = writeln!(self.out, "    kt_value_retain(kt_ctx, {arg_expr});");
                    }
                    let cty = self.c_type(pval.rep);
                    let unpack =
                        self.unpack_kt_value_expr(pval.rep, &arg_expr, pval.mode == Mode::Owned)?;
                    let _ = writeln!(self.out, "    {cty} kt_a_{pi} = {unpack};");
                    call_args.push(format!("kt_a_{pi}"));
                }

                let ret_ty = self.c_type(sig.result.rep);
                let _ = writeln!(
                    self.out,
                    "    {ret_ty} kt_res = {callee_name}({});",
                    call_args.join(", ")
                );
                let packed = self.pack_kt_value_expr(sig.result.rep, "kt_res")?;
                self.out.push_str(
                    "    if (KT_LIKELY(kt_ctx->status == K_OK && !(kt_ctx->finalizer_trapped && kt_ctx->finalizer_boundary == NULL))) {\n",
                );
                self.out.push_str("        if (kt_out != NULL) {\n");
                let _ = writeln!(self.out, "            KtValue kt_out_val = {packed};");
                if has_state {
                    self.out.push_str(
                        "            if (kt_from_prompt) {\n\
                         \x20               KtValue kt_cur_st = kt_prompt_take(kt_ctx, kt_prompt);\n\
                         \x20               kt_prompt_resume(kt_ctx, kt_prompt, kt_out_val, kt_cur_st, kt_out);\n\
                         \x20           } else {\n\
                         \x20               *kt_out = kt_out_val;\n\
                         \x20           }\n",
                    );
                } else {
                    self.out.push_str("            *kt_out = kt_out_val;\n");
                }
                self.out.push_str("        } else {\n");
                if sig.result.mode == Mode::Owned {
                    match sig.result.rep {
                        Rep::Ref(_) => {
                            self.out.push_str("            kt_drop(kt_ctx, kt_res);\n");
                        }
                        Rep::Erased => {
                            self.out.push_str("            kt_value_drop(kt_ctx, kt_res);\n");
                        }
                        _ => {
                            self.out.push_str("            (void)kt_res;\n");
                        }
                    }
                } else {
                    self.out.push_str("            (void)kt_res;\n");
                }
                if has_state {
                    self.out.push_str(
                        "            if (kt_from_prompt) {\n\
                         \x20               KtValue kt_cur_st = kt_prompt_take(kt_ctx, kt_prompt);\n\
                         \x20               KtValue kt_discard = kt_unit();\n\
                         \x20               kt_prompt_resume(kt_ctx, kt_prompt, kt_unit(), kt_cur_st, &kt_discard);\n\
                         \x20           }\n",
                    );
                }
                self.out.push_str("        }\n");
                self.out.push_str("    }\n");
                self.out.push_str("}\n");
                clause_fns.push(wrap_name);
            }
            let _ = writeln!(
                self.out,
                "KT_MAYBE_UNUSED static const KtClause kt_clauses_{hid}[{}] = {{ {} }};\n",
                clause_fns.len(),
                clause_fns.join(", ")
            );
        }
        Ok(())
    }

    fn pack_kt_value_expr(&self, rep: Rep, expr: &str) -> Result<String, Vec<String>> {
        Ok(match rep {
            Rep::Unit => format!("((void)({expr}), kt_unit())"),
            Rep::I64 => format!("kt_int({expr})"),
            Rep::I32
            | Rep::U8
            | Rep::Bool
            | Rep::I8
            | Rep::I16
            | Rep::U16
            | Rep::U32
            | Rep::Char
            | Rep::U64 => format!("kt_int((int64_t)({expr}))"),
            Rep::F64 => format!("kt_float({expr})"),
            Rep::F32 => format!("kt_float((double)({expr}))"),
            Rep::Ref(_) => format!("kt_ref({expr})"),
            Rep::Erased => expr.to_string(),
            Rep::Pod(l) => {
                let d = &self.lir.layouts[l.index()];
                if d.align > 64 {
                    return Err(vec![format!(
                        "cannot pack Pod layout {} with align {} > 64 into KtValue",
                        l.0, d.align
                    )]);
                }
                format!("kt_box_pod_{}(kt_ctx, {expr})", l.0)
            }
            Rep::Evidence | Rep::Prompt | Rep::Token(_) | Rep::FnPtr(_) => {
                return Err(vec![format!(
                    "representation {rep:?} cannot be packed into KtValue"
                )]);
            }
        })
    }

    fn unpack_kt_value_expr(
        &self,
        rep: Rep,
        val_expr: &str,
        owned: bool,
    ) -> Result<String, Vec<String>> {
        Ok(match rep {
            Rep::Unit => "(uint8_t)0".to_string(),
            Rep::I64 => format!("({val_expr}).u.i"),
            Rep::I32 => format!("(int32_t)({val_expr}).u.i"),
            Rep::U8 => format!("(uint8_t)({val_expr}).u.i"),
            Rep::Bool => format!("(uint8_t)(({val_expr}).u.i != 0)"),
            Rep::I8 => format!("(int8_t)({val_expr}).u.i"),
            Rep::I16 => format!("(int16_t)({val_expr}).u.i"),
            Rep::U16 => format!("(uint16_t)({val_expr}).u.i"),
            Rep::U32 | Rep::Char => format!("(uint32_t)({val_expr}).u.i"),
            Rep::U64 => format!("(uint64_t)({val_expr}).u.i"),
            Rep::F64 => format!("({val_expr}).u.f"),
            Rep::F32 => format!("kt_f64_to_f32_checked(kt_ctx, ({val_expr}).u.f)"),
            Rep::Ref(_) => format!("({val_expr}).u.p"),
            Rep::Erased => val_expr.to_string(),
            Rep::Pod(l) => {
                let _ = owned;
                format!("((const KtBox_{} *)(({val_expr}).u.p))->payload", l.0)
            }
            Rep::Evidence | Rep::Prompt | Rep::Token(_) | Rep::FnPtr(_) => {
                return Err(vec![format!(
                    "representation {rep:?} cannot be unpacked from KtValue"
                )]);
            }
        })
    }

    fn emit_all_functions(&mut self) -> Result<(), Vec<String>> {
        let syms: Vec<Sym> = self.lir.funcs.keys().cloned().collect();
        for sym in syms {
            self.emit_function(&sym)?;
        }
        Ok(())
    }

    fn is_native_list_sort(sym: &Sym) -> bool {
        sym.2.path.last().is_some_and(|s| s.contains("$ker_native_list_sort_"))
    }

    fn emit_native_list_sort(&mut self, sym: &Sym) -> Result<(), Vec<String>> {
        let fun = &self.lir.funcs[sym];
        let sig = &self.lir.sigs[fun.sig.index()];
        let (fn_idx, cname) = self.fn_names[sym].clone();
        if self.tail_bounce.contains(sym)
            || (self.yield_program && needs_frames(self.lir, fun, &self.yielding, sym))
        {
            return Err(vec![format!("native list::sort `{cname}` cannot bounce or yield")]);
        }
        let has_ev = sig.params.first() == Some(&Val::copy(Rep::Evidence));
        let list_idx = usize::from(has_ev);
        if sig.params.len() != list_idx + 1 {
            return Err(vec![format!("native list::sort `{cname}` unexpected arity")]);
        }
        let list_param = sig.params[list_idx];
        let (Rep::Ref(list_layout), Rep::Ref(res_layout)) = (list_param.rep, sig.result.rep) else {
            return Err(vec![format!("native list::sort `{cname}` non-ref list signature")]);
        };
        if list_layout != res_layout || list_param.mode != Mode::Owned || sig.result.mode != Mode::Owned {
            return Err(vec![format!("native list::sort `{cname}` ownership/layout mismatch")]);
        }
        let d = &self.lir.layouts[list_layout.index()];
        if d.kind != LayoutKind::Heap || d.fields.len() != 2 || !d.tags.contains(&1) {
            return Err(vec![format!("native list::sort `{cname}` invalid Cons layout")]);
        }
        let tail_matches: Vec<usize> = d
            .fields
            .iter()
            .enumerate()
            .filter_map(|(i, v)| (v.rep == Rep::Ref(list_layout)).then_some(i))
            .collect();
        if tail_matches.len() != 1 {
            return Err(vec![format!("native list::sort `{cname}` ambiguous tail field")]);
        }
        let tail_idx = tail_matches[0];
        let head_idx = 1 - tail_idx;
        let tail_off = d.offsets[tail_idx];
        let head_off = d.offsets[head_idx];
        let head_rep = d.fields[head_idx].rep;
        if head_rep == Rep::Erased {
            return Err(vec![format!("native list::sort `{cname}` erased head unsupported")]);
        }
        let (head_sz, _) = size_align(self.lir, head_rep);

        let mut cmp_sym: Option<Sym> = None;
        for block in &fun.blocks {
            for (_, op, _) in &block.insts {
                if let Op::Call(Target::Direct(callee), _) = op {
                    cmp_sym = Some(callee.clone());
                }
            }
            if let Term::Invoke { callee: Target::Direct(callee), .. } = &block.end.0 {
                cmp_sym = Some(callee.clone());
            }
        }

        let entry_block = &fun.blocks[fun.entry.index()];
        let mut params = String::from("KtCtx *kt_ctx");
        for &pv in &entry_block.params {
            let cty = self.c_type(fun.vals[pv.index()].rep);
            let _ = write!(params, ", {cty} kt_v_{}", pv.0);
        }
        let list_v = entry_block.params[list_idx].0;
        let ev_v_opt = has_ev.then(|| entry_block.params[0].0);
        let storage = if self.link_provided.contains_key(sym) { "" } else { "KT_MAYBE_UNUSED static " };

        if let Some(cmp_sym) = cmp_sym {
            let cmp_fun = self
                .lir
                .funcs
                .get(&cmp_sym)
                .ok_or_else(|| vec![format!("native list::sort `{cname}` missing comparator")])?;
            if self.yield_program && needs_frames(self.lir, cmp_fun, &self.yielding, &cmp_sym) {
                return Err(vec![format!("native list::sort `{cname}` comparator may yield")]);
            }
            let cmp_sig = &self.lir.sigs[cmp_fun.sig.index()];
            let cmp_cname = self.fn_names[&cmp_sym].1.clone();
            let cmp_has_ev = cmp_sig.params.first() == Some(&Val::copy(Rep::Evidence));
            let cmp_off = usize::from(cmp_has_ev);
            if cmp_sig.params.len() != cmp_off + 2 {
                return Err(vec![format!("native list::sort `{cname}` comparator arity mismatch")]);
            }
            let p0 = cmp_sig.params[cmp_off];
            let p1 = cmp_sig.params[cmp_off + 1];
            if p0.rep != head_rep || p1.rep != head_rep {
                return Err(vec![format!("native list::sort `{cname}` comparator rep mismatch")]);
            }
            let head_cty = self.c_type(head_rep);
            let env_ty = format!("KtListSortEnv_{fn_idx}");
            let cmp_shim = format!("kt_list_sort_cmp_{fn_idx}");
            if cmp_has_ev {
                let _ = writeln!(self.out, "typedef struct {{ KtCtx *ctx; KtEvidence ev; }} {env_ty};");
            }
            let _ = writeln!(self.out, "static int {cmp_shim}(KtValue kt_a, KtValue kt_b, const void *kt_env) {{");
            if cmp_has_ev {
                let _ = writeln!(self.out, "    const {env_ty} *kt_e = (const {env_ty} *)kt_env;");
                let _ = writeln!(self.out, "    KtCtx *kt_ctx = kt_e->ctx;");
                let _ = writeln!(self.out, "    KtEvidence kt_ev = kt_e->ev;");
            } else {
                let _ = writeln!(self.out, "    KtCtx *kt_ctx = (KtCtx *)(uintptr_t)kt_env;");
            }
            if head_sz == 0 {
                let zero = self.zero_expr(head_rep);
                let _ = writeln!(self.out, "    (void)kt_a;");
                let _ = writeln!(self.out, "    (void)kt_b;");
                let _ = writeln!(self.out, "    {head_cty} kt_ha = {zero};");
                let _ = writeln!(self.out, "    {head_cty} kt_hb = {zero};");
            } else {
                let li = list_layout.0;
                let _ = writeln!(self.out, "    const KtHeap_{li} *kt_ca = (const KtHeap_{li} *)(const void *)kt_a.u.p;");
                let _ = writeln!(self.out, "    const KtHeap_{li} *kt_cb = (const KtHeap_{li} *)(const void *)kt_b.u.p;");
                let _ = writeln!(self.out, "    {head_cty} kt_ha = kt_ca->f{head_idx};");
                let _ = writeln!(self.out, "    {head_cty} kt_hb = kt_cb->f{head_idx};");
            }
            if p0.mode == Mode::Owned && matches!(head_rep, Rep::Ref(_)) {
                let _ = writeln!(self.out, "    kt_retain(kt_ctx, kt_ha);");
            }
            if p1.mode == Mode::Owned && matches!(head_rep, Rep::Ref(_)) {
                let _ = writeln!(self.out, "    kt_retain(kt_ctx, kt_hb);");
            }
            if cmp_has_ev {
                let _ = writeln!(self.out, "    int64_t kt_r = {cmp_cname}(kt_ctx, kt_ev, kt_ha, kt_hb);");
            } else {
                let _ = writeln!(self.out, "    int64_t kt_r = {cmp_cname}(kt_ctx, kt_ha, kt_hb);");
            }
            let _ = writeln!(self.out, "    return (kt_r > INT64_C(0)) - (kt_r < INT64_C(0));");
            let _ = writeln!(self.out, "}}
");

            let h_off = if head_sz == 0 { 0u32 } else { head_off };
            let _ = writeln!(self.out, "{storage}KtHeader *{cname}({params}) {{ /* frame <= 512 */");
            let _ = writeln!(self.out, "    KT_STACK_CHECK(kt_ctx, 512U);");
            if !cmp_has_ev {
                if let Some(ev_v) = ev_v_opt {
                    let _ = writeln!(self.out, "    (void)kt_v_{ev_v};");
                }
            }
            let _ = writeln!(
                self.out,
                "    static const KtV6ListLayout kt_lay = {{ (uint32_t){tail_off}U, (uint32_t){h_off}U, (uint16_t)1U, (uint16_t)KT_V6_HEAD_CELL }};"
            );
            let _ = writeln!(self.out, "    KtOrd kt_ord;");
            let _ = writeln!(self.out, "    memset(&kt_ord, 0, sizeof kt_ord);");
            let _ = writeln!(self.out, "    kt_ord.h.desc_id = KT_D_ORD;");
            let _ = writeln!(self.out, "    kt_ord.kind = KT_KEY_GENERIC;");
            let _ = writeln!(self.out, "    kt_ord.cmp = {cmp_shim};");
            if cmp_has_ev {
                let ev_expr = match ev_v_opt {
                    Some(v) => format!("kt_v_{v}"),
                    None => "(KtEvidence)NULL".to_string(),
                };
                let _ = writeln!(self.out, "    {env_ty} kt_env = {{ kt_ctx, {ev_expr} }};");
                let _ = writeln!(self.out, "    kt_ord.data = (const void *)&kt_env;");
            } else {
                let _ = writeln!(self.out, "    kt_ord.data = (const void *)kt_ctx;");
            }
            let _ = writeln!(self.out, "    return kt_v6_list_sort(kt_ctx, kt_v_{list_v}, &kt_lay, &kt_ord);");
            let _ = writeln!(self.out, "}}
");
            return Ok(());
        }

        let (head_kind, ord_kind) = match head_rep {
            Rep::I64 => ("KT_V6_HEAD_I64", None),
            Rep::F64 => ("KT_V6_HEAD_F64", None),
            Rep::Ref(hl) => match self.lir.layouts[hl.index()].kind {
                LayoutKind::Runtime(RtObj::String) => ("KT_V6_HEAD_REF", Some("KT_KEY_STRING")),
                LayoutKind::Runtime(RtObj::Bytes) => ("KT_V6_HEAD_REF", Some("KT_KEY_BYTES")),
                other => return Err(vec![format!("native list::sort `{cname}` unexpected builtin ref head {other:?}")]),
            },
            other => return Err(vec![format!("native list::sort `{cname}` unexpected builtin head {other:?}")]),
        };

        let _ = writeln!(self.out, "{storage}KtHeader *{cname}({params}) {{ /* frame <= 512 */");
        let _ = writeln!(self.out, "    KT_STACK_CHECK(kt_ctx, 512U);");
        if let Some(ev_v) = ev_v_opt {
            let _ = writeln!(self.out, "    (void)kt_v_{ev_v};");
        }
        let _ = writeln!(
            self.out,
            "    static const KtV6ListLayout kt_lay = {{ (uint32_t){tail_off}U, (uint32_t){head_off}U, (uint16_t)1U, (uint16_t){head_kind} }};"
        );
        if let Some(ok) = ord_kind {
            let _ = writeln!(self.out, "    KtOrd kt_ord;");
            let _ = writeln!(self.out, "    memset(&kt_ord, 0, sizeof kt_ord);");
            let _ = writeln!(self.out, "    kt_ord.h.desc_id = KT_D_ORD;");
            let _ = writeln!(self.out, "    kt_ord.kind = {ok};");
            let _ = writeln!(self.out, "    return kt_v6_list_sort(kt_ctx, kt_v_{list_v}, &kt_lay, &kt_ord);");
        } else {
            let _ = writeln!(self.out, "    return kt_v6_list_sort(kt_ctx, kt_v_{list_v}, &kt_lay, NULL);");
        }
        let _ = writeln!(self.out, "}}
");
        Ok(())
    }

    fn emit_function(&mut self, sym: &Sym) -> Result<(), Vec<String>> {
        if self.link_imported.contains_key(sym) {
            // v0.4: the body lives in the providing package's object.
            return Ok(());
        }
        if Self::is_native_list_sort(sym) {
            return self.emit_native_list_sort(sym);
        }
        let fun = &self.lir.funcs[sym];
        let sig = &self.lir.sigs[fun.sig.index()];
        let (fn_idx, cname) = self.fn_names[sym].clone();

        // Collect all ArmFinally sites in this function so we can emit capture structs & trampolines first.
        let mut fin_sites = Vec::new();
        let mut fin_prompts = BTreeSet::new();
        let mut arm_site_map: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for (bi, block) in fun.blocks.iter().enumerate() {
            for (ii, (_, op, _)) in block.insts.iter().enumerate() {
                if let Op::ArmFinally(prompt, target, args) = op {
                    let id = fin_sites.len();
                    fin_prompts.insert(*prompt);
                    arm_site_map.insert((bi, ii), id);
                    fin_sites.push(FinSite {
                        id,
                        target: target.clone(),
                        args: args.clone(),
                    });
                }
            }
        }

        // Emit finalizer capture structs & trampoline functions at file scope.
        for site in &fin_sites {
            let env_ty = format!("KtFinEnv_{fn_idx}_{}", site.id);
            let tramp_fn = format!("kt_fin_tramp_{fn_idx}_{}", site.id);
            let _ = writeln!(self.out, "typedef struct {{");
            let mut has_fields = false;
            if let Target::Indirect(_, callee_sig) = site.target {
                let _ = writeln!(self.out, "    KtFn_{} callee;", callee_sig.0);
                has_fields = true;
            }
            for (ai, arg) in site.args.iter().enumerate() {
                let cty = self.c_type(fun.vals[arg.index()].rep);
                let _ = writeln!(self.out, "    {cty} a{ai};");
                has_fields = true;
            }
            if !has_fields {
                self.out.push_str("    uint8_t _dummy;\n");
            }
            let _ = writeln!(self.out, "}} {env_ty};");

            let _ = writeln!(
                self.out,
                "static void {tramp_fn}(KtCtx *kt_ctx, void *kt_raw_env) {{\n\
                 \x20   {env_ty} *kt_env = ({env_ty} *)kt_raw_env;\n\
                 \x20   (void)kt_ctx;\n\
                 \x20   (void)kt_env;"
            );
            let arg_exprs: Vec<String> = (0..site.args.len())
                .map(|ai| format!("kt_env->a{ai}"))
                .collect();
            let call_expr = self.emit_call_expr_with_args(
                &site.target,
                &arg_exprs,
                Some("kt_env->callee"),
                0,
            )?;
            let _ = writeln!(self.out, "    (void)({call_expr});\n}}\n");
        }

        // v0.3: a function a yield may pass through saves continuation
        // frames; it is emitted as `<name>_impl`, re-entered at a saved
        // call site by its resume function.
        let own_prompts: BTreeSet<V> = fun
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|(outs, op, _)| match op {
                Op::Call(Target::Prim(p), _) if *p == NEW_PROMPT => outs.first().copied(),
                _ => None,
            })
            .collect();
        let frames = if self.yield_program && needs_frames(self.lir, fun, &self.yielding, sym) {
            Some(analyze_frames(self.lir, fun, &own_prompts)?)
        } else {
            None
        };
        // v0.3 tail recursion modulo cons: the body runs as a loop that
        // writes each recursive result through `*kt_holep`; a wrapper under
        // the function's own name owns the result under construction.
        // A trampoline step gives its loop sites up (`compute_tail_bounce`).
        let trmc_sites = if frames.is_none() && !self.tail_bounce.contains(sym) {
            crate::tco::emitter_loop_sites(fun, sym, &self.lir.sigs, &self.lir.layouts)
        } else {
            vec![]
        };
        let trmc = trmc_sites.iter().any(|s| s.cons.is_some());
        let looping = !trmc_sites.is_empty();
        self.trmc_cur = trmc_sites.into_iter().map(|s| (s.block.index(), s)).collect();
        let tb = self.tail_bounce.contains(sym);
        self.tb_cur = tb;
        let impl_name = if frames.is_some() {
            format!("{cname}_impl")
        } else if trmc {
            format!("{cname}_trmc")
        } else if tb {
            format!("{cname}_tb")
        } else {
            cname.clone()
        };
        if let Some(ff) = &frames {
            self.emit_frame_decls(fun, fn_idx, &impl_name, ff, &fin_sites)?;
        }

        // Function signature.
        let ret = self.c_type(sig.result.rep);
        let entry_block = &fun.blocks[fun.entry.index()];
        let mut params = String::from("KtCtx *kt_ctx");
        let mut entry_param_set = BTreeSet::new();
        for &pv in &entry_block.params {
            entry_param_set.insert(pv);
            let cty = self.c_type(fun.vals[pv.index()].rep);
            let _ = write!(params, ", {cty} kt_v_{}", pv.0);
        }
        let plain_params = params.clone();
        if frames.is_some() {
            params.push_str(", KtContFrame *kt_rf, KtEvidence kt_rev, KtValue kt_rv, int kt_rmulti");
        }
        if trmc {
            params.push_str(", KtHeader ***kt_holep");
        }
        if tb {
            params.push_str(", KtTailReq *kt_treq");
        }
        let inl = if frames.is_none() && !trmc && !tb && inline_clause(self.lir, sym) { "KT_INLINE_CLAUSE " } else { "" };
        // An inlined clause is a leaf (`inline_clause`: no calls, at most
        // four small blocks), so its frame is a few hundred bytes and it
        // cannot recurse. Its callers (a checked function's perform site,
        // or the clause table entry such a site calls) keep it within the
        // stack margin, which holds a frame of up to `KT_STACK_MAX_FRAME`
        // below the deepest check, so it skips its own check (rc2: the
        // check reloads the limit on every step of a Tail loop).
        let check_stack = inl.is_empty();
        let storage = if self.link_provided.contains_key(sym) { "" } else { "KT_MAYBE_UNUSED static " };
        let _ = write!(self.out, "{storage}{inl}{ret} {impl_name}({params}) {{");
        // The frame bound comment and stack check go here once the body's
        // text (and so its bound) is known.
        let body_start = self.out.len();
        self.out.push('\n');
        self.run = 0;

        // Silence unused parameter warnings for entry params.
        for &pv in &entry_block.params {
            let _ = writeln!(self.out, "    (void)kt_v_{};", pv.0);
        }

        // Collect all NEW_PROMPT defs and Mask/DupEvidence defs for stack storage.
        let mut prompt_storage_vars = BTreeSet::new();
        let mut ev_frame_vars = BTreeSet::new();
        for block in &fun.blocks {
            for (outs, op, _) in &block.insts {
                match op {
                    Op::Call(Target::Prim(p), _) if *p == NEW_PROMPT => {
                        if let Some(&v) = outs.first() {
                            prompt_storage_vars.insert(v);
                        }
                    }
                    Op::Mask(..) | Op::MaskBehind(..) | Op::DupEvidence(..) => {
                        if let Some(&v) = outs.first() {
                            ev_frame_vars.insert(v);
                        }
                    }
                    _ => {}
                }
            }
        }

        // Declare all non-entry SSA locals with zero initialization (prevents -Wmaybe-uninitialized).
        for (vi, val) in fun.vals.iter().enumerate() {
            let v = V(vi as u32);
            if entry_param_set.contains(&v) {
                continue;
            }
            let cty = self.c_type(val.rep);
            let zero = self.zero_expr(val.rep);
            let _ = writeln!(self.out, "    {cty} kt_v_{vi} = {zero};");
            let _ = writeln!(self.out, "    (void)kt_v_{vi};");
            self.statement_boundary();
        }

        // Declare stack KtPrompt and KtEvFrame storage slots at function scope
        // (a capture container for a handler whose clauses read captures).
        for pv in &prompt_storage_vars {
            match self.prompt_caps_handler(fun, *pv) {
                Some(hid) => {
                    let _ = writeln!(self.out, "    KtPromptCaps_{} kt_p_{};", hid.0, pv.0);
                }
                None => {
                    let _ = writeln!(self.out, "    KtPrompt kt_p_{};", pv.0);
                }
            }
        }
        for ev in &ev_frame_vars {
            let _ = writeln!(
                self.out,
                "    KtEvFrame kt_ev_{0} = {{ NULL, UINT64_C(0), INT64_C(0), UINT64_C(0), UINT32_C(0) }};\n    (void)kt_ev_{0};",
                ev.0
            );
        }

        // Declare finalizer dispatch slots and stack environments.
        for &fp in &fin_prompts {
            let _ = writeln!(self.out, "    KtEntry kt_fin_fn_{} = NULL;", fp.0);
            let _ = writeln!(self.out, "    void *kt_fin_arg_{} = NULL;", fp.0);
        }
        for site in &fin_sites {
            let _ = writeln!(
                self.out,
                "    KtFinEnv_{fn_idx}_{0} kt_fin_env_{0};",
                site.id
            );
        }
        // v0.3: per-perform-site prompt lookup caches.
        for bi in 0..fun.blocks.len() {
            if perform_ic(fun, bi, frames.is_some()) {
                let _ = writeln!(
                    self.out,
                    "    const KtPrompt *kt_ic_top_{bi} = NULL;\n    uint64_t kt_ic_gen_{bi} = UINT64_C(0);\n    KtPrompt *kt_ic_pp_{bi} = NULL;\n    (void)kt_ic_top_{bi}; (void)kt_ic_gen_{bi}; (void)kt_ic_pp_{bi};"
                );
            }
        }
        // v0.3: the claimed handler state handed to a claiming clause arm.
        for block in &fun.blocks {
            if let Term::ClaimYield { prompt, .. } = &block.end.0 {
                let _ = writeln!(
                    self.out,
                    "    KtValue kt_ystate_{0} = kt_unit();\n    (void)kt_ystate_{0};",
                    prompt.0
                );
            }
        }
        if let Some(ff) = &frames {
            self.out.push_str("    (void)kt_rf; (void)kt_rev; (void)kt_rv; (void)kt_rmulti;\n");
            for &fp in &fin_prompts {
                let _ = writeln!(
                    self.out,
                    "    KtContFrame *kt_fin_box_{0} = NULL;\n    (void)kt_fin_box_{0};",
                    fp.0
                );
            }
            for site in &fin_sites {
                let _ = writeln!(self.out, "    KtFinAct_{fn_idx}_{0} kt_fin_act_{0};\n    (void)kt_fin_act_{0};", site.id);
            }
            for (i, site) in ff.sites.iter().enumerate() {
                match site.invoke_result {
                    Some(rep) => {
                        let cty = self.c_type(rep);
                        let z = self.zero_expr(rep);
                        let _ = writeln!(self.out, "    {cty} kt_sr_{i} = {z};\n    (void)kt_sr_{i};");
                    }
                    None => {
                        let _ = writeln!(self.out, "    KtValue kt_pv_{i} = kt_unit();\n    (void)kt_pv_{i};");
                    }
                }
            }
            self.out
                .push_str("    if (KT_UNLIKELY(kt_rf != NULL)) {\n        goto kt_resume_dispatch;\n    }\n");
        }

        let block_prompts = compute_block_prompts(fun);
        self.frame_active = frames.is_some();
        self.frames = frames.map(|ff| (fn_idx, ff));

        // Emit entry block first (no label, since verify_lir guarantees 0 predecessors -> avoids -Wunused-label).
        self.emit_block(
            fun,
            fn_idx,
            fun.entry.index(),
            &arm_site_map,
            &fin_prompts,
            &block_prompts[fun.entry.index()],
            looping,
        )?;

        // Emit all remaining blocks with labels.
        for bi in 0..fun.blocks.len() {
            if bi == fun.entry.index() {
                continue;
            }
            self.emit_block(
                fun,
                fn_idx,
                bi,
                &arm_site_map,
                &fin_prompts,
                &block_prompts[bi],
                true,
            )?;
        }

        let frames = self.frames.take().map(|(_, ff)| ff);
        if let Some(ff) = &frames {
            self.emit_frame_tail(fun, fn_idx, ff, &arm_site_map, &fin_prompts, &fin_sites, &own_prompts)?;
        }
        self.frame_active = false;
        self.out.push_str("}\n\n");
        // Prompts: a capture container is sized from its slots. By-value
        // Pod values (params, locals, temporaries) count twice: the variable
        // and the copy a call or aggregate construction makes of it.
        let prompt_bytes = prompt_storage_vars
            .iter()
            .map(|pv| match self.prompt_caps_handler(fun, *pv) {
                Some(hid) => {
                    let reps = self.handler_caps.get(&hid).cloned().unwrap_or_default();
                    self.prompt_caps_bytes(&reps).max(FRAME_BYTES_PER_PROMPT)
                }
                None => FRAME_BYTES_PER_PROMPT,
            })
            .fold(0u64, u64::saturating_add);
        let pod_bytes = fun
            .vals
            .iter()
            .filter(|v| matches!(v.rep, Rep::Pod(_)))
            .map(|v| self.rep_bytes(v.rep).saturating_mul(2))
            .fold(0u64, u64::saturating_add);
        let structs = prompt_bytes
            .saturating_add(pod_bytes)
            .saturating_add((ev_frame_vars.len() as u64).saturating_mul(FRAME_BYTES_PER_EV_FRAME))
            .saturating_add(
                fin_sites
                    .iter()
                    .map(|s| (s.args.len() as u64 + 1).saturating_mul(FRAME_BYTES_PER_FIN_FIELD))
                    .sum::<u64>(),
            );
        let frame = frame_bytes(self.out.len() - body_start, structs);
        self.stack_extra = self.stack_extra.saturating_add(frame).min(MAX_STACK_EXTRA);
        self.max_frame = self.max_frame.max(frame).min(MAX_STACK_EXTRA);
        self.frame_of.insert(sym.clone(), frame);
        let check = if check_stack { format!("\n    KT_STACK_CHECK(kt_ctx, {frame}U);") } else { String::new() };
        self.out.insert_str(body_start, &format!(" /* frame <= {frame} */\n    (void)kt_ctx;{check}"));
        if let Some(ff) = &frames {
            self.emit_frame_fns(fun, fn_idx, &cname, &impl_name, &plain_params, ff)?;
        }
        self.tb_cur = false;
        if tb {
            // The driver: run the body, then each step it requests, until
            // a step finishes without requesting another. A request's
            // closure is dropped once its step has run.
            let args: Vec<String> = entry_block.params.iter().map(|p| format!("kt_v_{}", p.0)).collect();
            let _ = writeln!(
                self.out,
                "KT_MAYBE_UNUSED static {ret} {cname}({plain_params}) {{\n\
                 \x20   KtTailReq kt_req;\n\
                 \x20   kt_req.step = NULL;\n\
                 \x20   {ret} kt_r = {impl_name}(kt_ctx{comma}{args}, &kt_req);\n\
                 \x20   while (kt_req.step != NULL) {{\n\
                 \x20       KtTailReq kt_cur = kt_req;\n\
                 \x20       kt_req.step = NULL;\n\
                 \x20       kt_cur.step(kt_ctx, &kt_cur, &kt_req, (void *)&kt_r);\n\
                 \x20       if (kt_cur.drop_env) {{\n\
                 \x20           kt_drop(kt_ctx, kt_cur.env);\n\
                 \x20       }}\n\
                 \x20   }}\n\
                 \x20   return kt_r;\n\
                 }}\n",
                comma = if args.is_empty() { "" } else { ", " },
                args = args.join(", "),
            );
        }
        if trmc {
            self.trmc_cur.clear();
            // The result under construction: `kt_root`, with `*kt_hole` the
            // one field still waiting for a value (always NULL meanwhile, so
            // an abort or trap drops a well-formed prefix).
            let args: Vec<String> = entry_block.params.iter().map(|p| format!("kt_v_{}", p.0)).collect();
            let z = self.zero_expr(sig.result.rep);
            let _ = writeln!(
                self.out,
                "KT_MAYBE_UNUSED static {ret} {cname}({plain_params}) {{\n\
                 \x20   KtHeader *kt_root = NULL;\n\
                 \x20   KtHeader **kt_hole = &kt_root;\n\
                 \x20   {ret} kt_r = {impl_name}(kt_ctx{comma}{args}, &kt_hole);\n\
                 \x20   if (KT_UNLIKELY(kt_ctx->status != K_OK)) {{\n\
                 \x20       kt_drop(kt_ctx, kt_root);\n\
                 \x20       (void)kt_r;\n\
                 \x20       return {z};\n\
                 \x20   }}\n\
                 \x20   *kt_hole = kt_r;\n\
                 \x20   return kt_root;\n\
                 }}\n",
                comma = if args.is_empty() { "" } else { ", " },
                args = args.join(", "),
            );
        }
        Ok(())
    }

    /// v0.3 TRMC: a recursive call wrapped in a constructor. The cell is
    /// built now with the call's field NULL, linked where the previous
    /// result goes, and the call becomes a jump back to the entry.
    #[allow(clippy::too_many_arguments)]
    fn emit_trmc_block(
        &mut self,
        fun: &Fun,
        fn_idx: usize,
        bi: usize,
        site: &crate::tco::TrmcSite,
        arm_site_map: &BTreeMap<(usize, usize), usize>,
        fin_prompts: &BTreeSet<V>,
        active_prompts: &mut Vec<(V, HandlerId)>,
    ) -> Result<(), Vec<String>> {
        let block = &fun.blocks[bi];
        let upto = site.inst.unwrap_or(block.insts.len());
        for (ii, (outs, op, span)) in block.insts[..upto].iter().enumerate() {
            self.emit_op(fun, fn_idx, bi, ii, outs, op, span.0, arm_site_map, fin_prompts, active_prompts)?;
            self.statement_boundary();
        }
        for (outs, op, span) in &site.hoist {
            self.emit_op(fun, fn_idx, bi, upto, outs, op, span.0, arm_site_map, fin_prompts, active_prompts)?;
        }
        if let Some(cons) = &site.cons {
            let _ = writeln!(self.out, "    kt_v_{} = NULL;", cons.result.0);
            let (outs, op, span) = &cons.alloc;
            self.emit_op(fun, fn_idx, bi, upto, outs, op, span.0, arm_site_map, fin_prompts, active_prompts)?;
            let _ = writeln!(
                self.out,
                "    **kt_holep = kt_v_{c};\n    *kt_holep = &((KtHeap_{l} *)kt_v_{c})->f{s};",
                c = cons.cell.0,
                l = cons.layout.0,
                s = cons.slot
            );
        }
        self.emit_edge(fun, &(fun.entry, site.args.clone()), &[], "    ");
        Ok(())
    }

    /// Counts a straight-line statement and forces a basic-block boundary
    /// once the run reaches [`BLOCK_STATEMENTS`], so that unoptimized C
    /// compiles in linear time.
    fn statement_boundary(&mut self) {
        self.run += 1;
        if self.run >= BLOCK_STATEMENTS {
            self.run = 0;
            self.cut_serial += 1;
            let n = self.cut_serial;
            let _ = writeln!(self.out, "    goto kt_cut_{n}; kt_cut_{n}: ;");
        }
    }

    /// F2: Immediately unwind all remaining active prompts in this function in LIFO order
    /// (running each armed outer language finalizer under `kt_finalizer_run` and popping its
    /// prompt) without executing ANY intervening user code, delivering the first deferred trap
    /// via `kt_finalizer_finish` as soon as the prompt stack empties outside any finalizer boundary.
    fn emit_deferred_trap_unwind(
        &mut self,
        fun: &Fun,
        active_prompts: &[(V, HandlerId)],
        fin_prompts: &BTreeSet<V>,
        indent: &str,
    ) {
        let sig = &self.lir.sigs[fun.sig.index()];
        let z = self.zero_expr(sig.result.rep);
        let _ = writeln!(
            self.out,
            "{indent}if (kt_ctx->status == K_ABORT && kt_ctx->abort.packet != NULL) {{\n\
             {indent}    kt_drop(kt_ctx, kt_ctx->abort.packet);\n\
             {indent}}}\n\
             {indent}kt_ctx->abort = (KtAbort){{0}};\n\
             {indent}kt_ctx->status = K_TRAP;"
        );
        for &(pv, _) in active_prompts.iter().rev() {
            if fin_prompts.contains(&pv) {
                let _ = writeln!(
                    self.out,
                    "{indent}{{\n\
                     {indent}    KtEntry kt_uf = kt_fin_fn_{0};\n\
                     {indent}    void *kt_ua = kt_fin_arg_{0};\n\
                     {indent}    kt_fin_fn_{0} = NULL;\n\
                     {indent}    kt_fin_arg_{0} = NULL;\n\
                     {indent}    if (kt_uf) {{\n\
                     {indent}        kt_ctx->status = K_OK;\n\
                     {indent}        kt_ctx->abort = (KtAbort){{0}};\n\
                     {indent}        (void)kt_finalizer_run(kt_ctx, kt_uf, kt_ua);\n\
                     {indent}        if (!kt_ctx->poisoned) {{\n\
                     {indent}            if (kt_ctx->status == K_ABORT && kt_ctx->abort.packet != NULL) {{\n\
                     {indent}                kt_drop(kt_ctx, kt_ctx->abort.packet);\n\
                     {indent}            }}\n\
                     {indent}            kt_ctx->abort = (KtAbort){{0}};\n\
                     {indent}            kt_ctx->status = K_TRAP;\n\
                     {indent}        }}\n\
                     {indent}    }}\n\
                     {indent}}}",
                    pv.0
                );
            }
            let _ = writeln!(
                self.out,
                "{indent}if (!kt_ctx->poisoned) {{\n\
                 {indent}    kt_prompt_pop(kt_ctx, kt_v_{0});\n\
                 {indent}}}",
                pv.0
            );
        }
        let _ = writeln!(
            self.out,
            "{indent}if (!kt_ctx->poisoned && kt_ctx->prompts == NULL && kt_ctx->finalizer_boundary == NULL && kt_ctx->finalizer_trapped) {{\n\
             {indent}    kt_finalizer_finish(kt_ctx);\n\
             {indent}}}\n\
             {indent}return {z};"
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_block(
        &mut self,
        fun: &Fun,
        fn_idx: usize,
        bi: usize,
        arm_site_map: &BTreeMap<(usize, usize), usize>,
        fin_prompts: &BTreeSet<V>,
        entry_prompts: &[(V, HandlerId)],
        emit_label: bool,
    ) -> Result<(), Vec<String>> {
        let block = &fun.blocks[bi];
        if emit_label {
            let _ = writeln!(self.out, "kt_bb_{bi}: ;");
        }
        self.run = 0;
        let mut active_prompts = entry_prompts.to_vec();
        if let Some(site) = self.trmc_cur.get(&bi).cloned() {
            if entry_prompts.is_empty() {
                return self.emit_trmc_block(fun, fn_idx, bi, &site, arm_site_map, fin_prompts, &mut active_prompts);
            }
        }
        for (ii, (outs, op, span)) in block.insts.iter().enumerate() {
            self.emit_op(
                fun,
                fn_idx,
                bi,
                ii,
                outs,
                op,
                span.0,
                arm_site_map,
                fin_prompts,
                &mut active_prompts,
            )?;
            self.statement_boundary();
        }
        self.cur_block = bi;
        self.emit_term(fun, &block.end.0, block.end.1 .0, &active_prompts, fin_prompts)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_op(
        &mut self,
        fun: &Fun,
        fn_idx: usize,
        bi: usize,
        ii: usize,
        outs: &[V],
        op: &Op,
        span: u32,
        arm_site_map: &BTreeMap<(usize, usize), usize>,
        fin_prompts: &BTreeSet<V>,
        active_prompts: &mut Vec<(V, HandlerId)>,
    ) -> Result<(), Vec<String>> {
        match op {
            Op::YieldStart {
                prompt,
                op_idx,
                args,
            } => {
                // The clause stub of a capturing operation: hand the
                // operation to its handler's prompt as a yield.
                self.out.push_str("    {\n");
                let arr = if args.is_empty() {
                    "NULL".to_string()
                } else {
                    let mut packed = Vec::with_capacity(args.len());
                    for a in args {
                        let w = fun.vals[a.index()];
                        packed.push(self.pack_kt_value_expr(w.rep, &format!("kt_v_{}", a.0))?);
                    }
                    let _ = writeln!(self.out, "        KtValue kt_ya[{}] = {{ {} }};", args.len(), packed.join(", "));
                    for (ai, a) in args.iter().enumerate() {
                        let w = fun.vals[a.index()];
                        if w.mode != Mode::Owned && matches!(w.rep, Rep::Ref(_) | Rep::Erased) {
                            let _ = writeln!(self.out, "        kt_value_retain(kt_ctx, kt_ya[{ai}]);");
                        }
                    }
                    "kt_ya".to_string()
                };
                let _ = writeln!(
                    self.out,
                    "        kt_yield_start(kt_ctx, kt_v_{}, {op_idx}U, {arr}, {}U);\n    }}",
                    prompt.0,
                    args.len()
                );
            }
            Op::ContResumeState(st) => {
                let w = fun.vals[st.index()];
                let packed = self.pack_kt_value_expr(w.rep, &format!("kt_v_{}", st.0))?;
                let _ = writeln!(self.out, "    {{\n        KtValue kt_rst = {packed};");
                if w.mode != Mode::Owned && matches!(w.rep, Rep::Ref(_) | Rep::Erased) {
                    self.out.push_str("        kt_value_retain(kt_ctx, kt_rst);\n");
                }
                self.out.push_str("        kt_cont_set_resume_state(kt_ctx, kt_rst);\n    }\n");
            }
            Op::ContClauseEnd(k, ev, None) => {
                let _ = writeln!(
                    self.out,
                    "    kt_cont_clause_end(kt_ctx, (KtCont *)(void *)kt_v_{}, kt_v_{});",
                    k.0, ev.0
                );
            }
            Op::ContClauseEnd(k, ev, Some(av)) => {
                // The clause's answer survives unless unwinding the
                // continuation aborts outwards (dropped: the caller sees
                // K_ABORT) or runs it to completion (its answer replaces it).
                let dst = outs[0];
                let w = fun.vals[av.index()];
                let cty = self.c_type(w.rep);
                let z = self.zero_expr(w.rep);
                let _ = writeln!(
                    self.out,
                    "    {{\n        KtValue kt_crec = kt_unit();\n        int kt_crecd = kt_cont_clause_end_v(kt_ctx, (KtCont *)(void *)kt_v_{}, kt_v_{}, &kt_crec);\n        if (KT_LIKELY(kt_ctx->status == K_OK && !kt_crecd)) {{\n            kt_v_{} = kt_v_{};\n        }} else {{",
                    k.0, ev.0, dst.0, av.0
                );
                if w.mode == Mode::Owned && matches!(w.rep, Rep::Ref(_) | Rep::Erased) {
                    let packed = self.pack_kt_value_expr(w.rep, &format!("kt_v_{}", av.0))?;
                    let _ = writeln!(self.out, "            kt_value_drop(kt_ctx, {packed});");
                }
                let _ = writeln!(self.out, "            kt_v_{} = {z};\n            if (kt_ctx->status == K_OK) {{", dst.0);
                self.emit_kt_value_guard(w.rep, "kt_crec", "recovered continuation answer type/descriptor mismatch")?;
                self.emit_consuming_unpack(&cty, "kt_crv", w.rep, "kt_crec", "                ")?;
                let _ = writeln!(self.out, "                kt_v_{} = kt_crv;\n            }}\n        }}\n    }}", dst.0);
            }
            Op::Const(lit) => {
                let dst = outs[0];
                let expr = self.c_const_literal(lit)?;
                let _ = writeln!(self.out, "    kt_v_{} = {expr};", dst.0);
            }
            Op::FnRef(sym) => {
                let dst = outs[0];
                let (_, cname) = &self.fn_names[sym];
                let target_sig = self.lir.funcs[sym].sig;
                if self.cyclic_sigs.contains(&target_sig) {
                    let _ = writeln!(
                        self.out,
                        "    kt_v_{} = (KtFn_{}){{ &{cname} }};",
                        dst.0, target_sig.0
                    );
                } else {
                    let _ = writeln!(self.out, "    kt_v_{} = &{cname};", dst.0);
                }
            }
            Op::Pure(prim, args) => {
                let dst = outs[0];
                let arg_exprs: Vec<String> = args.iter().map(|v| format!("kt_v_{}", v.0)).collect();
                let expr = self.emit_prim_expr(*prim, &arg_exprs, span)?;
                let _ = writeln!(self.out, "    kt_v_{} = {expr};", dst.0);
            }
            Op::Pack(layout, fields) => {
                let dst = outs[0];
                let d = &self.lir.layouts[layout.index()];
                let tag = *d.tags.iter().next().unwrap();
                match d.kind {
                    LayoutKind::Dual => {
                        let _ = writeln!(
                            self.out,
                            "    kt_v_{} = (KtPod_{}){{ .primal = kt_v_{}, .tangent = kt_v_{} }};",
                            dst.0, layout.0, fields[0].0, fields[1].0
                        );
                    }
                    LayoutKind::Pod => {
                        let _ = writeln!(self.out, "    kt_v_{} = (KtPod_{}){{0}};", dst.0, layout.0);
                        for (fidx, (&fv, fval)) in fields.iter().zip(&d.fields).enumerate() {
                            if !is_zst(self.lir, fval.rep) {
                                let _ =
                                    writeln!(self.out, "    kt_v_{}.f{fidx} = kt_v_{};", dst.0, fv.0);
                            }
                        }
                    }
                    LayoutKind::Runtime(_) => {
                        return Err(vec!["Pack cannot construct a runtime object".into()]);
                    }
                    LayoutKind::Heap => {
                        let desc_id = image_descriptor_id(*layout).unwrap();
                        let _ = writeln!(
                            self.out,
                            "    {{\n\
                             \x20       KtHeader *kt_raw = kt_alloc(kt_ctx, {desc_id}U, {tag}U);\n\
                             \x20       KtHeap_{0} *kt_obj = (KtHeap_{0} *)kt_raw;",
                            layout.0
                        );
                        if d.fields.iter().all(|f| is_zst(self.lir, f.rep)) {
                            self.out.push_str("        (void)kt_obj;\n");
                        } else {
                            for (fidx, (&fv, fval)) in fields.iter().zip(&d.fields).enumerate() {
                                if !is_zst(self.lir, fval.rep) {
                                    let _ = writeln!(
                                        self.out,
                                        "        kt_obj->f{fidx} = kt_v_{};",
                                        fv.0
                                    );
                                }
                            }
                        }
                        let _ = writeln!(self.out, "        kt_v_{} = kt_raw;\n    }}", dst.0);
                    }
                }
            }
            Op::AllocTag(layout, tag, kvs) => {
                let dst = outs[0];
                if kvs.is_empty() {
                    let _ = writeln!(
                        self.out,
                        "    kt_v_{} = &kt_immortal_{}_{tag}.h;",
                        dst.0, layout.0
                    );
                } else {
                    let d = &self.lir.layouts[layout.index()];
                    let desc_id = image_descriptor_id(*layout).unwrap();
                    let _ = writeln!(
                        self.out,
                        "    {{\n\
                         \x20       KtHeader *kt_raw = kt_alloc(kt_ctx, {desc_id}U, {tag}U);\n\
                         \x20       KtHeap_{0} *kt_obj = (KtHeap_{0} *)kt_raw;",
                        layout.0
                    );
                    if d.size > 16 {
                        let _ = writeln!(
                            self.out,
                            "        memset((unsigned char *)kt_raw + sizeof(KtHeader), 0, sizeof(KtHeap_{0}) - sizeof(KtHeader));",
                            layout.0
                        );
                    }
                    let mut wrote_any = false;
                    for &(fidx, fv) in kvs {
                        let fval = d.fields[fidx as usize];
                        if !is_zst(self.lir, fval.rep) {
                            let _ = writeln!(
                                self.out,
                                "        kt_obj->f{fidx} = kt_v_{};",
                                fv.0
                            );
                            wrote_any = true;
                        }
                    }
                    if !wrote_any {
                        self.out.push_str("        (void)kt_obj;\n");
                    }
                    let _ = writeln!(self.out, "        kt_v_{} = kt_raw;\n    }}", dst.0);
                }
            }
            Op::Field(base, idx) => {
                let dst = outs[0];
                let fidx = *idx as usize;
                match fun.vals[base.index()].rep {
                    Rep::Pod(layout) => {
                        let d = &self.lir.layouts[layout.index()];
                        let fval = d.fields[fidx];
                        if is_zst(self.lir, fval.rep) {
                            let z = self.zero_expr(fval.rep);
                            let _ = writeln!(self.out, "    kt_v_{} = {z};", dst.0);
                        } else if d.kind == LayoutKind::Dual {
                            let member = if fidx == 0 { "primal" } else { "tangent" };
                            let _ =
                                writeln!(self.out, "    kt_v_{} = kt_v_{}.{member};", dst.0, base.0);
                        } else {
                            let _ =
                                writeln!(self.out, "    kt_v_{} = kt_v_{}.f{fidx};", dst.0, base.0);
                        }
                    }
                    Rep::Ref(layout) => {
                        let d = &self.lir.layouts[layout.index()];
                        let fval = d.fields[fidx];
                        if is_zst(self.lir, fval.rep) {
                            let z = self.zero_expr(fval.rep);
                            let _ = writeln!(self.out, "    kt_v_{} = {z};", dst.0);
                        } else {
                            let _ = writeln!(
                                self.out,
                                "    kt_v_{} = ((const KtHeap_{} *)kt_v_{})->f{fidx};",
                                dst.0, layout.0, base.0
                            );
                        }
                    }
                    other => {
                        return Err(vec![format!("Field on non-layout rep {other:?}")]);
                    }
                }
            }
            Op::Box(layout, val) => {
                let dst = outs[0];
                let d = &self.lir.layouts[layout.index()];
                if d.kind.is_ref() {
                    let _ = writeln!(self.out, "    kt_v_{} = kt_ref(kt_v_{});", dst.0, val.0);
                } else {
                    let _ = writeln!(
                        self.out,
                        "    kt_v_{} = kt_box_pod_{}(kt_ctx, kt_v_{});",
                        dst.0, layout.0, val.0
                    );
                }
            }
            Op::Unbox(layout, val) => {
                let dst = outs[0];
                let d = &self.lir.layouts[layout.index()];
                if d.kind.is_ref() {
                    let _ = writeln!(self.out, "    kt_v_{} = kt_v_{}.u.p;", dst.0, val.0);
                } else {
                    let _ = writeln!(
                        self.out,
                        "    {{\n\
                         \x20       KtPod_{0} kt_unboxed = ((const KtBox_{0} *)kt_v_{1}.u.p)->payload;\n\
                         \x20       kt_drop(kt_ctx, kt_v_{1}.u.p);\n\
                         \x20       kt_v_{2} = kt_unboxed;\n\
                         \x20   }}",
                        layout.0, val.0, dst.0
                    );
                }
            }
            Op::Borrow(val) => {
                let dst = outs[0];
                let _ = writeln!(self.out, "    kt_v_{} = kt_v_{};", dst.0, val.0);
            }
            Op::Dup(val) => {
                let dst = outs[0];
                match fun.vals[val.index()].rep {
                    Rep::Ref(_) => {
                        let _ = writeln!(
                            self.out,
                            "    kt_retain(kt_ctx, kt_v_{0});\n    kt_v_{1} = kt_v_{0};",
                            val.0, dst.0
                        );
                    }
                    Rep::Erased => {
                        let _ = writeln!(
                            self.out,
                            "    kt_value_retain(kt_ctx, kt_v_{0});\n    kt_v_{1} = kt_v_{0};",
                            val.0, dst.0
                        );
                    }
                    other => return Err(vec![format!("Dup on non-reference rep {other:?}")]),
                }
            }
            Op::Drop(val) => match fun.vals[val.index()].rep {
                r @ Rep::Ref(_) if self.lir.rt_obj_of(r) == Some(RtObj::Dir) => {
                    let _ = writeln!(
                        self.out,
                        "    kt_dir_close(kt_ctx, (KtDir *)(void *)kt_v_{});",
                        val.0
                    );
                }
                Rep::Ref(_) => {
                    let _ = writeln!(self.out, "    kt_drop(kt_ctx, kt_v_{});", val.0);
                }
                Rep::Erased => {
                    let _ = writeln!(self.out, "    kt_value_drop(kt_ctx, kt_v_{});", val.0);
                }
                other => return Err(vec![format!("Drop on non-object rep {other:?}")]),
            },
            Op::DropReuse(_layout, val) if self.config.as_ref().is_some_and(|c| !c.reuse) => {
                // Reuse disabled: release now; the NULL token makes AllocReuse allocate
                // fresh and FreeToken a no-op.
                let _ = writeln!(
                    self.out,
                    "    kt_drop(kt_ctx, kt_v_{});\n    kt_v_{} = NULL;",
                    val.0, outs[0].0
                );
            }
            Op::DropReuse(_layout, val) => {
                let dst = outs[0];
                let _ = writeln!(
                    self.out,
                    "    kt_v_{} = kt_drop_reuse(kt_ctx, kt_v_{});",
                    dst.0, val.0
                );
            }
            Op::AllocReuse(layout, tok, tag, fields) => {
                let dst = outs[0];
                let d = &self.lir.layouts[layout.index()];
                let desc_id = image_descriptor_id(*layout).unwrap();
                let _ = writeln!(
                    self.out,
                    "    {{\n\
                     \x20       KtHeader *kt_raw = kt_alloc_reuse(kt_ctx, kt_v_{0}, {desc_id}U, {tag}U);\n\
                     \x20       KtHeap_{1} *kt_obj = (KtHeap_{1} *)kt_raw;",
                    tok.0, layout.0
                );
                if d.fields.iter().all(|f| is_zst(self.lir, f.rep)) {
                    self.out.push_str("        (void)kt_obj;\n");
                } else {
                    for (fidx, (&fv, fval)) in fields.iter().zip(&d.fields).enumerate() {
                        if !is_zst(self.lir, fval.rep) {
                            let _ =
                                writeln!(self.out, "        kt_obj->f{fidx} = kt_v_{};", fv.0);
                        }
                    }
                }
                let _ = writeln!(self.out, "        kt_v_{} = kt_raw;\n    }}", dst.0);
            }
            Op::FreeToken(tok) => {
                let _ = writeln!(self.out, "    kt_free_token(kt_ctx, kt_v_{});", tok.0);
            }
            Op::PushPrompt {
                prompt,
                handler,
                outer_evidence,
                state,
            } => {
                let h = &self.lir.handlers[handler.index()];
                let clauses_expr = if h.clauses.is_empty() {
                    "NULL".to_string()
                } else {
                    format!("kt_clauses_{}", handler.0)
                };
                self.out.push_str("    {\n");
                if h.scoped_instance {
                    let _ = writeln!(
                        self.out,
                        "        if (kt_ctx->next_generation >= UINT64_C(0x7fffffffffffffff)) {{\n\
                         \x20           kt_trap(kt_ctx, KT_ERR_OVERFLOW, {span}U, \"scoped prompt label overflow\");\n\
                         \x20       }}\n\
                         \x20       uint64_t kt_lkey = UINT64_C(0x8000000000000000) | (kt_ctx->next_generation++);"
                    );
                } else {
                    let key = self.label_keys[&h.label];
                    let _ = writeln!(self.out, "        uint64_t kt_lkey = UINT64_C({key});");
                }
                let state_expr = match state {
                    None => "kt_unit()".to_string(),
                    Some(sv) => {
                        let srep = fun.vals[sv.index()].rep;
                        self.pack_kt_value_expr(srep, &format!("kt_v_{}", sv.0))?
                    }
                };
                let _ = writeln!(
                    self.out,
                    "        kt_prompt_push(kt_ctx, kt_v_{}, kt_lkey, kt_v_{}, {state_expr}, {clauses_expr});\n    }}",
                    prompt.0, outer_evidence.0
                );
                active_prompts.push((*prompt, *handler));
            }
            Op::PopPrompt(prompt) => {
                let popped = active_prompts.pop();
                let _ = writeln!(self.out, "    kt_prompt_pop(kt_ctx, kt_v_{});", prompt.0);
                // Release the captures the handler's clauses read.
                let caps = popped
                    .filter(|(pv, _)| pv == prompt)
                    .and_then(|(_, h)| self.handler_caps.get(&h).map(|r| (h, r.clone())));
                if let Some((hid, reps)) = caps {
                    for (i, r) in reps.iter().enumerate() {
                        let slot = format!("((KtPromptCaps_{} *)(void *)kt_v_{})->c{i}", hid.0, prompt.0);
                        match r {
                            Rep::Ref(_) => {
                                let _ = writeln!(self.out, "    if ({slot} != NULL) {{\n        kt_drop(kt_ctx, (KtHeader *)(void *){slot});\n        {slot} = NULL;\n    }}");
                            }
                            Rep::Erased => {
                                let _ = writeln!(self.out, "    kt_value_drop(kt_ctx, {slot});\n    {slot} = kt_unit();");
                            }
                            _ => {}
                        }
                    }
                }
                // F2: Only flush deferred finalizer traps once the outermost prompt has popped
                // outside any finalizer boundary on a K_OK path (normal deferred-trap unwind
                // handles active traps directly without running intervening user code).
                self.out.push_str(
                    "    if (KT_UNLIKELY(kt_ctx->finalizer_trapped && kt_ctx->finalizer_boundary == NULL && kt_ctx->prompts == NULL && kt_ctx->status == K_OK)) {\n\
                     \x20       kt_finalizer_finish(kt_ctx);\n\
                     \x20   }\n",
                );
            }
            Op::StorePromptCaps(hid, prompt, caps) => {
                for (i, c) in caps.iter().enumerate() {
                    let _ = writeln!(
                        self.out,
                        "    ((KtPromptCaps_{} *)(void *)kt_v_{})->c{i} = kt_v_{};",
                        hid.0, prompt.0, c.0
                    );
                }
            }
            Op::PromptCap(hid, prompt, idx) => {
                let dst = outs[0];
                let rep = fun.vals[dst.index()].rep;
                let slot = format!("((KtPromptCaps_{} *)(void *)kt_v_{})->c{idx}", hid.0, prompt.0);
                let _ = writeln!(self.out, "    kt_v_{} = {slot};", dst.0);
                match rep {
                    Rep::Ref(_) => {
                        let _ = writeln!(self.out, "    kt_retain(kt_ctx, (KtHeader *)(void *)kt_v_{});", dst.0);
                    }
                    Rep::Erased => {
                        let _ = writeln!(self.out, "    kt_value_retain(kt_ctx, kt_v_{});", dst.0);
                    }
                    _ => {}
                }
            }
            Op::PromptTake(_hid, prompt) => {
                let dst = outs[0];
                let dst_rep = fun.vals[dst.index()].rep;
                let dst_cty = self.c_type(dst_rep);
                // v0.3: `kt_prompt_take`, inline (a tail clause's state read
                // is then a load the C compiler sees through). A scalar
                // state resumed in this block with nothing between that
                // could re-enter the handler stays in the cell (`occupied`
                // never visibly changes).
                let clear = if state_pair(fun, bi, ii).is_some() {
                    String::new()
                } else {
                    format!("\n        kt_v_{}->occupied = 0;", prompt.0)
                };
                let _ = writeln!(
                    self.out,
                    "    {{\n\
                     \x20       if (KT_UNLIKELY(!kt_v_{0}->occupied)) {{\n\
                     \x20           kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"empty state\");\n\
                     \x20       }}{clear}\n\
                     \x20       KtValue kt_tk = kt_v_{0}->state_slot;",
                    prompt.0
                );
                self.emit_kt_value_guard(dst_rep, "kt_tk", "prompt state type/descriptor mismatch")?;
                self.emit_consuming_unpack(&dst_cty, "kt_tk_val", dst_rep, "kt_tk", "        ")?;
                let _ = writeln!(self.out, "        kt_v_{} = kt_tk_val;\n    }}", dst.0);
            }
            Op::PromptResume {
                handler: _,
                prompt,
                value,
                state,
            } => {
                let dst = outs[0];
                let val_rep = fun.vals[value.index()].rep;
                let val_cty = self.c_type(val_rep);
                let packed_val = self.pack_kt_value_expr(val_rep, &format!("kt_v_{}", value.0))?;
                let packed_st = match state {
                    None => "kt_unit()".to_string(),
                    Some(sv) => {
                        let srep = fun.vals[sv.index()].rep;
                        self.pack_kt_value_expr(srep, &format!("kt_v_{}", sv.0))?
                    }
                };
                // Paired with a scalar take in this block: the cell stayed
                // occupied, so only the new state is stored.
                let paired = (0..ii).rev().any(|j| state_pair(fun, bi, j) == Some(ii));
                let claim = if paired {
                    String::new()
                } else {
                    format!(
                        "\n        if (KT_UNLIKELY(kt_v_{0}->occupied)) {{\n            kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"occupied state\");\n        }}",
                        prompt.0
                    )
                };
                // The paired take checked the cell's tag for this same
                // scalar rep, so only the payload changes.
                let store = if paired { format!("kt_v_{}->state_slot.u = kt_sv.u;", prompt.0) } else {
                    format!("kt_v_{0}->state_slot = kt_sv;\n        kt_v_{0}->occupied = 1;", prompt.0)
                };
                let _ = writeln!(
                    self.out,
                    "    {{\n\
                     \x20       KtValue kt_rv = {packed_val};\n\
                     \x20       KtValue kt_sv = {packed_st};\n\
                     \x20       KtValue kt_ro = kt_rv;\n\
                     \x20       (void)kt_ro;{claim}\n\
                     \x20       {store}\n\
                     \x20       kt_ctx->status = K_OK;"
                );
                self.emit_consuming_unpack(&val_cty, "kt_ro_val", val_rep, "kt_ro", "        ")?;
                let _ = writeln!(self.out, "        kt_v_{} = kt_ro_val;\n    }}", dst.0);
            }
            Op::TapePush { prompt, post, caps } => {
                let (post_idx, _) = self.fn_names[post];
                if caps.is_empty() {
                    let _ = writeln!(
                        self.out,
                        "    kt_tape_push(kt_ctx, kt_v_{}, kt_post_tramp_{post_idx}, NULL, (size_t)0U);",
                        prompt.0
                    );
                } else {
                    self.out.push_str("    {\n        KtValue kt_tcaps[");
                    let _ = write!(self.out, "{}", caps.len());
                    self.out.push_str("] = { ");
                    for (ci, cap) in caps.iter().enumerate() {
                        if ci > 0 {
                            self.out.push_str(", ");
                        }
                        let crep = fun.vals[cap.index()].rep;
                        let packed = self.pack_kt_value_expr(crep, &format!("kt_v_{}", cap.0))?;
                        self.out.push_str(&packed);
                    }
                    let _ = writeln!(
                        self.out,
                        " }};\n        kt_tape_push(kt_ctx, kt_v_{}, kt_post_tramp_{post_idx}, kt_tcaps, (size_t){}U);\n    }}",
                        prompt.0,
                        caps.len()
                    );
                }
            }
            Op::TapeFold { prompt, value } => {
                let dst = outs[0];
                let val_rep = fun.vals[value.index()].rep;
                let val_cty = self.c_type(val_rep);
                let packed_in = self.pack_kt_value_expr(val_rep, &format!("kt_v_{}", value.0))?;
                let _ = writeln!(
                    self.out,
                    "    {{\n\
                     \x20       KtValue kt_tfi = {packed_in};\n\
                     \x20       KtValue kt_tfo = kt_tape_fold(kt_ctx, kt_v_{}, kt_tfi);",
                    prompt.0
                );
                self.emit_kt_value_guard(val_rep, "kt_tfo", "tape fold result type/descriptor mismatch")?;
                self.emit_consuming_unpack(&val_cty, "kt_tf_val", val_rep, "kt_tfo", "        ")?;
                let _ = writeln!(self.out, "        kt_v_{} = kt_tf_val;\n    }}", dst.0);
            }
            Op::AbortPrompt {
                prompt,
                op_id,
                packet,
            } => {
                let pkt_expr = match packet {
                    Some(pv) => format!("kt_v_{}", pv.0),
                    None => "&kt_unit_abort_packet.h".to_string(),
                };
                let _ = writeln!(
                    self.out,
                    "    kt_abort_set(kt_ctx, kt_v_{}, {op_id}U, {pkt_expr});",
                    prompt.0
                );
            }
            Op::ArmFinally(prompt, target, args) => {
                let site_id = arm_site_map[&(bi, ii)];
                let _ = writeln!(
                    self.out,
                    "    kt_fin_env_{site_id} = (KtFinEnv_{fn_idx}_{site_id}){{0}};"
                );
                if let Target::Indirect(fn_v, _) = target {
                    let _ =
                        writeln!(self.out, "    kt_fin_env_{site_id}.callee = kt_v_{};", fn_v.0);
                }
                for (ai, arg) in args.iter().enumerate() {
                    let _ = writeln!(
                        self.out,
                        "    kt_fin_env_{site_id}.a{ai} = kt_v_{};",
                        arg.0
                    );
                }
                let _ = writeln!(
                    self.out,
                    "    kt_fin_fn_{0} = kt_fin_tramp_{fn_idx}_{site_id};\n\
                     \x20   kt_fin_arg_{0} = &kt_fin_env_{site_id};",
                    prompt.0
                );
            }
            Op::RunFinally(prompt) => {
                // F2: Save/restore pending status & abort across the normal-return language
                // finalizer and run it under kt_finalizer_run so inner traps are deferred while
                // remaining outer finalizers run. If this finalizer trapped (or we are already
                // unwinding a deferred trap), enter direct K_TRAP unwind IMMEDIATELY so NO
                // intervening user code can execute before outer finalizers drain.
                let _ = writeln!(
                    self.out,
                    "    {{\n\
                     \x20       KtEntry kt_f = kt_fin_fn_{0};\n\
                     \x20       void *kt_a = kt_fin_arg_{0};\n\
                     \x20       kt_fin_fn_{0} = NULL;\n\
                     \x20       kt_fin_arg_{0} = NULL;\n\
                     \x20       if (kt_f) {{\n\
                     \x20           uint32_t kt_saved_status = kt_ctx->status;\n\
                     \x20           KtAbort kt_saved_abort = kt_ctx->abort;\n\
                     \x20           kt_ctx->status = K_OK;\n\
                     \x20           kt_ctx->abort = (KtAbort){{0}};\n\
                     \x20           int32_t kt_fin_st = kt_finalizer_run(kt_ctx, kt_f, kt_a);\n\
                     \x20           if (!kt_ctx->poisoned) {{\n\
                     \x20               if (kt_fin_st == K_TRAP || kt_saved_status == K_TRAP) {{\n\
                     \x20                   if (kt_saved_status == K_ABORT && kt_saved_abort.packet != NULL) {{\n\
                     \x20                       kt_drop(kt_ctx, kt_saved_abort.packet);\n\
                     \x20                   }}\n\
                     \x20                   kt_ctx->abort = (KtAbort){{0}};\n\
                     \x20                   kt_ctx->status = K_TRAP;\n\
                     \x20               }} else if (kt_fin_st == K_ABORT) {{\n\
                     \x20                   /* Reference 3.1: an abort out of the finalizer replaces the abort in flight. */\n\
                     \x20                   if (kt_saved_status == K_ABORT && kt_saved_abort.packet != NULL) {{\n\
                     \x20                       kt_drop(kt_ctx, kt_saved_abort.packet);\n\
                     \x20                   }}\n\
                     \x20               }} else if (KT_UNLIKELY(kt_fin_st == K_YIELD || kt_ctx->status == K_YIELD)) {{\n\
                     \x20                   kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"internal: a finally clause yielded (rc2 backstop)\");\n\
                     \x20               }} else {{\n\
                     \x20                   kt_ctx->status = kt_saved_status;\n\
                     \x20                   kt_ctx->abort = kt_saved_abort;\n\
                     \x20               }}\n\
                     \x20           }}\n\
                     \x20       }}\n\
                     \x20   }}",
                    prompt.0
                );
                if self.frame_active {
                    // v0.3: this function's reference to a boxed finalizer.
                    let _ = writeln!(
                        self.out,
                        "    if (kt_fin_box_{0} != NULL) {{\n        kt_drop(kt_ctx, &kt_fin_box_{0}->hdr);\n        kt_fin_box_{0} = NULL;\n    }}",
                        prompt.0
                    );
                }
                self.out.push_str(
                    "    if (KT_UNLIKELY(kt_ctx->status == K_TRAP || (kt_ctx->finalizer_trapped && kt_ctx->finalizer_boundary == NULL))) {\n",
                );
                self.emit_deferred_trap_unwind(fun, active_prompts, fin_prompts, "        ");
                self.out.push_str("    }\n");
            }
            Op::Mask(ev, label) | Op::MaskBehind(ev, label, _) | Op::DupEvidence(ev, label) => {
                // F3 & F5: Stack-allocate a real KtEvFrame ({ parent, label_key, delta }) with
                // delta = +1 for Mask and delta = -1 for DupEvidence, supporting both static
                // ambient label keys and dynamic scoped-prompt label keys. MaskBehind
                // (Fable rc3 B1) is a +1 frame with a nonzero `behind`.
                let dst = outs[0];
                let delta = if matches!(op, Op::Mask(..) | Op::MaskBehind(..)) {
                    "INT64_C(1)"
                } else {
                    "INT64_C(-1)"
                };
                let lkey_expr = if self.scoped_labels.contains(label)
                    || matches!(label.instance, Instance::Skolem(_))
                {
                    let scoped_prompt = active_prompts.iter().rev().find_map(|&(pv, hid)| {
                        let h = &self.lir.handlers[hid.index()];
                        if h.scoped_instance && h.label == *label {
                            Some(pv)
                        } else {
                            None
                        }
                    });
                    match scoped_prompt {
                        Some(pv) => format!("kt_v_{}->label_key", pv.0),
                        None => {
                            return Err(vec![format!(
                                "E_NATIVE_UNSUPPORTED: scoped evidence op for {label:?} lacks an active dynamic prompt key in scope (the scoped handle escapes its handler statically)"
                            )]);
                        }
                    }
                } else {
                    let key = self.label_keys[label];
                    format!("UINT64_C({key})")
                };
                if let Op::MaskBehind(_, _, behind) = op {
                    let _ = writeln!(
                        self.out,
                        "    kt_v_{0} = kt_ev_push_mask_behind(kt_ctx, &kt_ev_{0}, kt_v_{1}, {lkey_expr}, {delta}, UINT32_C({behind}));",
                        dst.0, ev.0
                    );
                } else {
                    let _ = writeln!(
                        self.out,
                        "    kt_v_{0} = kt_ev_push_mask(kt_ctx, &kt_ev_{0}, kt_v_{1}, {lkey_expr}, {delta});",
                        dst.0, ev.0
                    );
                }
            }
            Op::MakeClosure { env, caps, .. } => {
                let dst = outs[0];
                let d = &self.lir.layouts[env.index()];
                let tag = d.tags.iter().next().copied().unwrap_or(0);
                if caps.is_empty() {
                    let _ = writeln!(
                        self.out,
                        "    kt_v_{} = &kt_immortal_{}_{tag}.h;",
                        dst.0, env.0
                    );
                } else {
                    let desc_id = image_descriptor_id(*env).unwrap();
                    let _ = writeln!(
                        self.out,
                        "    {{\n        KtHeader *kt_raw = kt_alloc(kt_ctx, {desc_id}U, {tag}U);\n        KtHeap_{0} *kt_obj = (KtHeap_{0} *)kt_raw;",
                        env.0
                    );
                    let mut wrote = false;
                    for (fidx, (&cv, fval)) in caps.iter().zip(&d.fields).enumerate() {
                        if !is_zst(self.lir, fval.rep) {
                            let _ = writeln!(self.out, "        kt_obj->f{fidx} = kt_v_{};", cv.0);
                            wrote = true;
                        }
                    }
                    if !wrote {
                        self.out.push_str("        (void)kt_obj;\n");
                    }
                    let _ = writeln!(self.out, "        kt_v_{} = kt_raw;\n    }}", dst.0);
                }
            }
            Op::GetGlobal(idx) => {
                let dst = outs[0];
                let rep = fun.vals[dst.index()].rep;
                let cty = self.c_type(rep);
                let _ = writeln!(
                    self.out,
                    "    {{\n        KtValue kt_g = kt_ctx_get_global(kt_ctx, (size_t){idx}U);\n        (void)kt_g;"
                );
                self.emit_consuming_unpack(&cty, "kt_gv", rep, "kt_g", "        ")?;
                let _ = writeln!(self.out, "        kt_v_{} = kt_gv;\n    }}", dst.0);
            }
            Op::SetGlobal(idx, v) => {
                let w = fun.vals[v.index()];
                let packed = self.pack_kt_value_expr(w.rep, &format!("kt_v_{}", v.0))?;
                if w.mode != Mode::Owned && matches!(w.rep, Rep::Ref(_) | Rep::Erased) {
                    let _ = writeln!(self.out, "    kt_value_retain(kt_ctx, {packed});");
                }
                let _ = writeln!(
                    self.out,
                    "    kt_ctx_set_global(kt_ctx, (size_t){idx}U, {packed});"
                );
            }
            Op::AllocLit(lit) => {
                let dst = outs[0];
                match lit {
                    Literal::String(text) => {
                        let _ = writeln!(
                            self.out,
                            "    kt_v_{} = (KtHeader *)(void *)kt_str_new(kt_ctx, {}, (size_t){}U);",
                            dst.0,
                            c_string_literal(text.as_bytes()),
                            text.len()
                        );
                    }
                    Literal::Bytes(bytes) => {
                        let _ = writeln!(
                            self.out,
                            "    kt_v_{} = (KtHeader *)(void *)kt_bytes_new(kt_ctx, (const uint8_t *){}, (size_t){}U);",
                            dst.0,
                            c_string_literal(bytes),
                            bytes.len()
                        );
                    }
                    other => {
                        return Err(vec![format!("AllocLit of non-object literal {other:?}")]);
                    }
                }
            }
            Op::RtCall(rop, args) => {
                self.emit_rt_call(fun, *rop, args, outs)?;
            }
            Op::Call(Target::Prim(p), _) if *p == NEW_PROMPT => {
                let dst = outs[0];
                match self.prompt_caps_handler(fun, dst) {
                    Some(hid) => {
                        let _ = writeln!(
                            self.out,
                            "    kt_p_{0} = (KtPromptCaps_{1}){{0}};\n    kt_v_{0} = &kt_p_{0}.p;",
                            dst.0, hid.0
                        );
                    }
                    None => {
                        let _ = writeln!(
                            self.out,
                            "    kt_p_{0} = (KtPrompt){{0}};\n    kt_v_{0} = &kt_p_{0};",
                            dst.0
                        );
                    }
                }
            }
            Op::Call(target, args) => {
                let dst = outs[0];
                let arg_exprs: Vec<String> = args.iter().map(|v| format!("kt_v_{}", v.0)).collect();
                let expr = self.emit_call_expr_with_args(target, &arg_exprs, None, span)?;
                let _ = writeln!(self.out, "    kt_v_{} = {expr};", dst.0);
                if !matches!(target, Target::Prim(_)) {
                    self.out.push_str(
                        "    if (KT_UNLIKELY(kt_ctx->status == K_TRAP || (kt_ctx->finalizer_trapped && kt_ctx->finalizer_boundary == NULL))) {\n",
                    );
                    self.emit_deferred_trap_unwind(fun, active_prompts, fin_prompts, "        ");
                    self.out.push_str("    }\n");
                }
            }
        }
        Ok(())
    }

    fn emit_prim_expr(
        &self,
        prim: PrimId,
        args: &[String],
        span: u32,
    ) -> Result<String, Vec<String>> {
        match prim {
            ADD_I64 => Ok(format!(
                "kt_checked_add_i64(kt_ctx, {}, {}, {span}U)",
                args[0], args[1]
            )),
            SUB_I64 => Ok(format!(
                "kt_checked_sub_i64(kt_ctx, {}, {}, {span}U)",
                args[0], args[1]
            )),
            MUL_I64 => Ok(format!(
                "kt_checked_mul_i64(kt_ctx, {}, {}, {span}U)",
                args[0], args[1]
            )),
            NEG_I64 => Ok(format!(
                "kt_checked_sub_i64(kt_ctx, INT64_C(0), {}, {span}U)",
                args[0]
            )),
            EQ_I64 => Ok(format!("(uint8_t)(({}) == ({}))", args[0], args[1])),
            NE_I64 => Ok(format!("(uint8_t)(({}) != ({}))", args[0], args[1])),
            LT_I64 => Ok(format!("(uint8_t)(({}) < ({}))", args[0], args[1])),
            LE_I64 => Ok(format!("(uint8_t)(({}) <= ({}))", args[0], args[1])),
            GT_I64 => Ok(format!("(uint8_t)(({}) > ({}))", args[0], args[1])),
            GE_I64 => Ok(format!("(uint8_t)(({}) >= ({}))", args[0], args[1])),
            EQ_I32 => Ok(format!("(uint8_t)(({}) == ({}))", args[0], args[1])),
            ADD_F64 => Ok(format!("(({}) + ({}))", args[0], args[1])),
            SUB_F64 => Ok(format!("(({}) - ({}))", args[0], args[1])),
            MUL_F64 => Ok(format!("(({}) * ({}))", args[0], args[1])),
            DIV_F64 => Ok(format!("(({}) / ({}))", args[0], args[1])),
            NEG_F64 => Ok(format!("(-({}))", args[0])),
            EQ_F64 => Ok(format!(
                "(uint8_t)(kt_float_order({}) == kt_float_order({}))",
                args[0], args[1]
            )),
            NE_F64 => Ok(format!(
                "(uint8_t)(kt_float_order({}) != kt_float_order({}))",
                args[0], args[1]
            )),
            LT_F64 => Ok(format!(
                "(uint8_t)(kt_float_order({}) < kt_float_order({}))",
                args[0], args[1]
            )),
            LE_F64 => Ok(format!(
                "(uint8_t)(kt_float_order({}) <= kt_float_order({}))",
                args[0], args[1]
            )),
            GT_F64 => Ok(format!(
                "(uint8_t)(kt_float_order({}) > kt_float_order({}))",
                args[0], args[1]
            )),
            GE_F64 => Ok(format!(
                "(uint8_t)(kt_float_order({}) >= kt_float_order({}))",
                args[0], args[1]
            )),
            IEEE_EQ_F64 => Ok(format!("(uint8_t)(({}) == ({}))", args[0], args[1])),
            IEEE_NE_F64 => Ok(format!("(uint8_t)(({}) != ({}))", args[0], args[1])),
            IEEE_LT_F64 => Ok(format!("(uint8_t)(({}) < ({}))", args[0], args[1])),
            IEEE_LE_F64 => Ok(format!("(uint8_t)(({}) <= ({}))", args[0], args[1])),
            IEEE_GT_F64 => Ok(format!("(uint8_t)(({}) > ({}))", args[0], args[1])),
            IEEE_GE_F64 => Ok(format!("(uint8_t)(({}) >= ({}))", args[0], args[1])),
            NOT_BOOL => Ok(format!("(uint8_t)(({}) == 0)", args[0])),
            ABORT_UNIT => Ok(format!("kt_prim_abort_unit(kt_ctx, {span}U)")),
            ROOT_EVIDENCE => Ok("(KtEvidence)NULL".to_string()),
            YIELD_UNIT => Err(vec!["E_NATIVE_UNSUPPORTED: general suspension".to_string()]),
            NEW_PROMPT => Err(vec![
                "NEW_PROMPT must be lowered via Op::Call stack prompt allocation".to_string(),
            ]),
            _ => Err(vec![format!("unknown primitive {prim:?}")]),
        }
    }

    fn emit_call_expr_with_args(
        &self,
        target: &Target,
        arg_exprs: &[String],
        indirect_override: Option<&str>,
        span: u32,
    ) -> Result<String, Vec<String>> {
        match target {
            Target::Prim(p) => self.emit_prim_expr(*p, arg_exprs, span),
            Target::Direct(sym) => {
                let (_, cname) = &self.fn_names[sym];
                let mut all = String::from("kt_ctx");
                for a in arg_exprs {
                    let _ = write!(all, ", {a}");
                }
                Ok(format!("{cname}({all})"))
            }
            Target::Extern(sym) => {
                let cname = &self.extern_names[sym];
                let mut all = String::from("kt_ctx");
                for a in arg_exprs {
                    let _ = write!(all, ", {a}");
                }
                Ok(format!("{cname}({all})"))
            }
            Target::Closure(v, sig_id) => {
                if indirect_override.is_some() {
                    return Err(vec!["E_NATIVE_UNSUPPORTED: closure finalizer target".into()]);
                }
                let mut all = format!("kt_ctx, kt_v_{}", v.0);
                for a in arg_exprs {
                    let _ = write!(all, ", {a}");
                }
                Ok(format!("kt_clo_call_{}({all})", sig_id.0))
            }
            Target::Indirect(v, sig_id) => {
                let callee = match indirect_override {
                    Some(expr) => expr.to_string(),
                    None => format!("kt_v_{}", v.0),
                };
                let fn_expr = if self.cyclic_sigs.contains(sig_id) {
                    format!("({callee}).fn")
                } else {
                    callee
                };
                let mut all = String::from("kt_ctx");
                for a in arg_exprs {
                    let _ = write!(all, ", {a}");
                }
                Ok(format!("{fn_expr}({all})"))
            }
        }
    }

    fn target_sig(&self, target: &Target) -> Result<Signature, Vec<String>> {
        match target {
            Target::Direct(s) => Ok(self.lir.sigs[self.lir.funcs[s].sig.index()].clone()),
            Target::Extern(s) => Ok(self.lir.sigs[self.lir.externs[s].index()].clone()),
            Target::Prim(p) => primitive(*p)
                .map(|pr| pr.sig)
                .ok_or_else(|| vec![format!("unknown primitive {p:?}")]),
            Target::Indirect(_, sig_id) | Target::Closure(_, sig_id) => {
                Ok(self.lir.sigs[sig_id.index()].clone())
            }
        }
    }

    /// Emit parallel-copy block parameter assignments followed by `goto kt_bb_<dst>;`.
    /// Uses temporaries whenever >= 2 params are assigned so swap/loop backedges
    /// can NEVER clobber live source values.
    fn emit_edge(&mut self, fun: &Fun, edge: &Edge, implicits: &[&str], indent: &str) {
        let dst = edge.0;
        let dst_params = &fun.blocks[dst.index()].params;
        let mut pairs: Vec<(V, String)> = Vec::with_capacity(dst_params.len());
        for (i, &expr) in implicits.iter().enumerate() {
            pairs.push((dst_params[i], expr.to_string()));
        }
        for (i, &src_v) in edge.1.iter().enumerate() {
            pairs.push((
                dst_params[implicits.len() + i],
                format!("kt_v_{}", src_v.0),
            ));
        }

        match pairs.len() {
            0 => {
                let _ = writeln!(self.out, "{indent}goto kt_bb_{};", dst.0);
            }
            1 => {
                let (pv, ref rhs) = pairs[0];
                if rhs != &format!("kt_v_{}", pv.0) {
                    let _ = writeln!(self.out, "{indent}kt_v_{} = {rhs};", pv.0);
                }
                let _ = writeln!(self.out, "{indent}goto kt_bb_{};", dst.0);
            }
            _ => {
                let _ = writeln!(self.out, "{indent}{{");
                for (i, (pv, rhs)) in pairs.iter().enumerate() {
                    let cty = self.c_type(fun.vals[pv.index()].rep);
                    let _ = writeln!(self.out, "{indent}    {cty} kt_e{i} = {rhs};");
                }
                for (i, (pv, _)) in pairs.iter().enumerate() {
                    let _ = writeln!(self.out, "{indent}    kt_v_{} = kt_e{i};", pv.0);
                }
                let _ = writeln!(self.out, "{indent}    goto kt_bb_{};", dst.0);
                let _ = writeln!(self.out, "{indent}}}");
            }
        }
    }

    fn emit_term(
        &mut self,
        fun: &Fun,
        term: &Term,
        span: u32,
        active_prompts: &[(V, HandlerId)],
        fin_prompts: &BTreeSet<V>,
    ) -> Result<(), Vec<String>> {
        match term {
            Term::ClaimYield {
                prompt,
                arms,
                unmatched,
            } => {
                // v0.3: the yield site already suspended this handler into
                // the continuation's head frame and jumped here; take the
                // yield (a detached continuation) into its clause's arm.
                let stateful = fun.blocks.iter().flat_map(|b| b.insts.iter()).any(|(_, op, _)| {
                    matches!(op, Op::PushPrompt { prompt: p, handler, .. }
                        if p == prompt && self.lir.handlers[handler.index()].state.is_some())
                });
                let _ = writeln!(
                    self.out,
                    "    {{\n        uint32_t kt_yop = 0U;\n        if (kt_yield_pending(kt_ctx, kt_v_{}, &kt_yop, NULL)) {{\n            switch (kt_yop) {{",
                    prompt.0
                );
                for (op_idx, multi, edge) in arms {
                    let params = fun.blocks[edge.0.index()].params.clone();
                    let nargs = params.len() - 1 - usize::from(stateful);
                    let mode = if *multi { "KT_CONT_MULTI" } else { "KT_CONT_ONESHOT" };
                    let _ = writeln!(
                        self.out,
                        "            case {op_idx}U: {{\n\
                         \x20               KtValue kt_ya[KT_YIELD_MAX_ARGS];\n\
                         \x20               KtCont *kt_yk = kt_yield_claim_detached(kt_ctx, kt_v_{}, (uint8_t){mode}, NULL, kt_ya, KT_YIELD_MAX_ARGS);",
                        prompt.0
                    );
                    let mut implicits: Vec<String> = Vec::with_capacity(params.len());
                    for (j, p) in params[..nargs].iter().enumerate() {
                        let rep = fun.vals[p.index()].rep;
                        self.emit_kt_value_guard(rep, &format!("kt_ya[{j}]"), "yield argument type/descriptor mismatch")?;
                        let cty = self.c_type(rep);
                        self.emit_consuming_unpack(&cty, &format!("kt_yv_{j}"), rep, &format!("kt_ya[{j}]"), "                ")?;
                        implicits.push(format!("kt_yv_{j}"));
                    }
                    implicits.push("(KtHeader *)(void *)kt_yk".to_string());
                    if stateful {
                        let rep = fun.vals[params[nargs + 1].index()].rep;
                        let _ = writeln!(
                            self.out,
                            "                KtValue kt_yst = kt_ystate_{0};\n                kt_ystate_{0} = kt_unit();",
                            prompt.0
                        );
                        self.emit_kt_value_guard(rep, "kt_yst", "claimed handler state type/descriptor mismatch")?;
                        let cty = self.c_type(rep);
                        self.emit_consuming_unpack(&cty, "kt_ysv", rep, "kt_yst", "                ")?;
                        implicits.push("kt_ysv".to_string());
                    }
                    let imp: Vec<&str> = implicits.iter().map(String::as_str).collect();
                    self.emit_edge(fun, edge, &imp, "                ");
                    self.out.push_str("            }\n");
                }
                let _ = writeln!(
                    self.out,
                    "            default: break;\n            }}\n            kt_trap(kt_ctx, KT_ERR_INVALID, {span}U, \"internal: a yield claimed by a handler without its clause\");\n        }}\n    }}"
                );
                self.emit_edge(fun, unmatched, &[], "    ");
            }
            Term::Jump(edge) => {
                self.emit_edge(fun, edge, &[], "    ");
            }
            Term::Branch(cond, then_edge, else_edge) => {
                let then_cold = fun.blocks[then_edge.0.index()].cold;
                let else_cold = fun.blocks[else_edge.0.index()].cold;
                let cond_expr = if then_cold && !else_cold {
                    format!("KT_UNLIKELY(kt_v_{} != 0)", cond.0)
                } else if else_cold && !then_cold {
                    format!("KT_LIKELY(kt_v_{} != 0)", cond.0)
                } else {
                    format!("kt_v_{}", cond.0)
                };
                let _ = writeln!(self.out, "    if ({cond_expr}) {{");
                self.emit_edge(fun, then_edge, &[], "        ");
                self.out.push_str("    } else {\n");
                self.emit_edge(fun, else_edge, &[], "        ");
                self.out.push_str("    }\n");
            }
            Term::Switch(scrut, arms, default) => {
                if arms.is_empty() {
                    let _ = writeln!(self.out, "    (void)kt_v_{};", scrut.0);
                    self.emit_edge(fun, default, &[], "    ");
                    return Ok(());
                }
                let srep = fun.vals[scrut.index()].rep;
                match srep {
                    Rep::I64 => {
                        let _ = writeln!(self.out, "    switch ((uint64_t)kt_v_{}) {{", scrut.0);
                    }
                    Rep::I32 => {
                        let _ = writeln!(self.out, "    switch ((uint32_t)kt_v_{}) {{", scrut.0);
                    }
                    Rep::U8 | Rep::Bool => {
                        let _ = writeln!(self.out, "    switch ((uint32_t)kt_v_{}) {{", scrut.0);
                    }
                    Rep::Ref(_) => {
                        let _ =
                            writeln!(self.out, "    switch ((uint32_t)kt_v_{}->tag) {{", scrut.0);
                    }
                    Rep::Pod(k) => {
                        let single_tag = *self.lir.layouts[k.index()].tags.iter().next().unwrap();
                        let _ = writeln!(
                            self.out,
                            "    (void)kt_v_{};\n    switch ((uint32_t){single_tag}U) {{",
                            scrut.0
                        );
                    }
                    other => {
                        return Err(vec![format!("invalid switch representation {other:?}")]);
                    }
                }
                for (tag, edge) in arms {
                    let case_lit = match srep {
                        Rep::I64 => format!("UINT64_C({tag})"),
                        Rep::I32 => format!("UINT32_C({tag})"),
                        _ => format!("{tag}U"),
                    };
                    let _ = writeln!(self.out, "    case {case_lit}: {{");
                    self.emit_edge(fun, edge, &[], "        ");
                    self.out.push_str("    }\n");
                }
                self.out.push_str("    default: {\n");
                self.emit_edge(fun, default, &[], "        ");
                self.out.push_str("    }\n    }\n");
            }
            Term::Invoke {
                callee,
                args,
                ok,
                abort,
                suspend,
            } => {
                if suspend.is_some() {
                    return Err(vec!["E_NATIVE_UNSUPPORTED: general suspension".to_string()]);
                }
                let sig = self.target_sig(callee)?;
                let ret_ty = self.c_type(sig.result.rep);
                let arg_exprs: Vec<String> = args.iter().map(|v| format!("kt_v_{}", v.0)).collect();
                let call_expr = self.emit_call_expr_with_args(callee, &arg_exprs, None, span)?;
                let call_expr = match self.frame_site() {
                    // v0.3: a yield passing through saves this site's frame;
                    // a resume re-enters at `kt_sp_<i>` with the result.
                    Some(i) => {
                        let _ = writeln!(
                            self.out,
                            "    kt_sr_{i} = {call_expr};\nkt_sp_{i}: ;\n    if (KT_UNLIKELY(kt_ctx->status == K_YIELD)) {{\n        goto kt_ys_{i};\n    }}"
                        );
                        format!("kt_sr_{i}")
                    }
                    None => call_expr,
                };
                let _ = writeln!(
                    self.out,
                    "    {{\n\
                     \x20       {ret_ty} kt_res = {call_expr};\n\
                     \x20       if (KT_LIKELY(kt_ctx->status == K_OK && !(kt_ctx->finalizer_trapped && kt_ctx->finalizer_boundary == NULL))) {{"
                );
                self.emit_edge(fun, ok, &["kt_res"], "            ");
                self.out.push_str(
                    "        } else if (KT_UNLIKELY(kt_ctx->status == K_TRAP || (kt_ctx->finalizer_trapped && kt_ctx->finalizer_boundary == NULL))) {\n",
                );
                self.emit_deferred_trap_unwind(fun, active_prompts, fin_prompts, "            ");
                self.out.push_str("        } else {\n");
                self.emit_edge(fun, abort, &[], "            ");
                self.out.push_str("        }\n    }\n");
            }
            Term::Perform {
                evidence,
                label,
                op_idx,
                args,
                result,
                ok,
                abort,
            } => {
                let lkey_expr = if self.scoped_labels.contains(label)
                    || matches!(label.instance, Instance::Skolem(_))
                {
                    let scoped_prompt = active_prompts.iter().rev().find_map(|&(pv, hid)| {
                        let h = &self.lir.handlers[hid.index()];
                        if h.scoped_instance && h.label == *label {
                            Some(pv)
                        } else {
                            None
                        }
                    });
                    match scoped_prompt {
                        Some(pv) => format!("kt_v_{}->label_key", pv.0),
                        None => {
                            return Err(vec![format!(
                                "E_NATIVE_UNSUPPORTED: scoped Perform for {label:?} lacks an active dynamic prompt key (the scoped handle escapes its handler statically)"
                            )]);
                        }
                    }
                } else {
                    let key = self.label_keys[label];
                    format!("UINT64_C({key})")
                };
                if perform_ic(fun, self.cur_block, self.frame_active) {
                    // v0.3: the prompt a perform finds depends only on its
                    // evidence (an entry parameter: fixed for this
                    // activation) and the prompt stack, identified by its
                    // top prompt and that prompt's unique generation.
                    let _ = writeln!(
                        self.out,
                        "    {{\n\
                         \x20       KtPrompt *kt_pp;\n\
                         \x20       if (KT_LIKELY(kt_ctx->prompts != NULL && kt_ic_top_{b} == kt_ctx->prompts && kt_ic_gen_{b} == kt_ctx->prompts->generation)) {{\n\
                         \x20           kt_pp = kt_ic_pp_{b};\n\
                         \x20       }} else {{\n\
                         \x20           kt_pp = kt_prompt_find_ev(kt_ctx, kt_v_{e}, {lkey_expr});\n\
                         \x20           kt_ic_top_{b} = kt_ctx->prompts;\n\
                         \x20           kt_ic_gen_{b} = kt_ctx->prompts != NULL ? kt_ctx->prompts->generation : UINT64_C(0);\n\
                         \x20           kt_ic_pp_{b} = kt_pp;\n\
                         \x20       }}",
                        b = self.cur_block,
                        e = evidence.0
                    );
                } else {
                    let _ = writeln!(
                        self.out,
                        "    {{\n\
                         \x20       KtPrompt *kt_pp = kt_prompt_find_ev(kt_ctx, kt_v_{}, {lkey_expr});",
                        evidence.0
                    );
                }
                self.emit_host_fallback(fun, label, *op_idx, args, *result, ok)?;
                // An uncaught `Throw.throw` ends the program like the
                // evaluator's E_UNHANDLED_THROW (exit code 1).
                if *op_idx == 0
                    && args.len() == 1
                    && label.effect.2.path.last().is_some_and(|n| {
                        // MIR names an effect instance `<name>#<n>`.
                        let name = n.rsplit_once('#').map_or(n.as_str(), |(b, _)| b);
                        name.rsplit("::").next() == Some("Throw")
                    })
                {
                    let r = fun.vals[args[0].index()].rep;
                    let msg = if self.lir.rt_obj_of(r) == Some(RtObj::String) {
                        format!("kt_v_{}", args[0].0)
                    } else {
                        "NULL".to_string()
                    };
                    let _ = writeln!(
                        self.out,
                        "        if (KT_UNLIKELY(kt_pp == NULL)) {{\n\
                         \x20           kt_trap_uncaught_throw(kt_ctx, {span}U, {msg});\n\
                         \x20       }}"
                    );
                }
                let _ = writeln!(
                    self.out,
                    "        if (KT_UNLIKELY(kt_pp == NULL || kt_pp->clauses == NULL)) {{\n\
                     \x20           kt_trap(kt_ctx, KT_ERR_INVALID, {span}U, \"unhandled effect perform\");\n\
                     \x20       }}"
                );
                // v0.3 tail handler specialization: when the prompt found is
                // one of this program's handlers for the label (its clause
                // table), call the clause body directly with typed
                // arguments: no boxing, no indirect call, and the C compiler
                // may inline the clause into the loop that performs it.
                let fast: Vec<(usize, Sym)> = if self.frame_active || self.scoped_labels.contains(label) {
                    vec![]
                } else {
                    self.lir
                        .handlers
                        .iter()
                        .enumerate()
                        .filter(|(_, h)| h.label == *label && !h.scoped_instance)
                        .filter_map(|(hid, h)| {
                            let sym = h.clauses.get(*op_idx as usize)?;
                            let sig = &self.lir.sigs[self.lir.funcs[sym].sig.index()];
                            let direct = sig.params.get(1) == Some(&Val::copy(Rep::Prompt))
                                && sig.params.len() == args.len() + 2
                                && sig.params[2..].iter().zip(args.iter()).all(|(p, a)| {
                                    let av = fun.vals[a.index()];
                                    p.rep == av.rep
                                        && !matches!(av.rep, Rep::Pod(_))
                                        && (p.mode == av.mode || (p.mode == Mode::Copy && av.mode == Mode::Copy))
                                });
                            direct.then(|| (hid, sym.clone()))
                        })
                        .take(4)
                        .collect()
                };
                // Every path below sets `kt_pout` before it is read. A
                // direct call whose result has the perform's own
                // representation goes straight to the continuation instead
                // (rc2: no boxing round trip through a stack slot whose
                // address the generic call takes, no tag check).
                self.out.push_str(if fast.is_empty() { "        KtValue kt_pout = kt_unit();\n" } else { "        KtValue kt_pout;\n" });
                let res_cty = self.c_type(result.rep);
                for (i, (hid, sym)) in fast.iter().enumerate() {
                    let sig = self.lir.sigs[self.lir.funcs[sym].sig.index()].clone();
                    let cname = self.fn_names[sym].1.clone();
                    let ret_ty = self.c_type(sig.result.rep);
                    let packed = self.pack_kt_value_expr(sig.result.rep, "kt_fres")?;
                    let inlined = inline_clause(self.lir, sym);
                    let mut call_args = if inlined {
                        String::from("kt_ctx, kt_pp->outer_evidence, kt_pp")
                    } else {
                        String::from("kt_ctx, kt_fcev, kt_pp")
                    };
                    for a in args {
                        let _ = write!(call_args, ", kt_v_{}", a.0);
                    }
                    if inlined {
                        // Pure leaf clause (no calls, performs, or prompts): never reads
                        // evidence, so avoid an external `kt_ev_push_barrier` call per op.
                        let _ = writeln!(
                            self.out,
                            "        {}if (kt_pp->clauses == kt_clauses_{hid}) {{\n\
                             \x20           {ret_ty} kt_fres = {cname}({call_args});\n\
                             \x20           if (KT_LIKELY(kt_ctx->status == K_OK && !(kt_ctx->finalizer_trapped && kt_ctx->finalizer_boundary == NULL))) {{",
                            if i == 0 { "" } else { "else " }
                        );
                    } else {
                        let _ = writeln!(
                            self.out,
                            "        {}if (kt_pp->clauses == kt_clauses_{hid}) {{\n\
                             \x20           KtEvFrame kt_fcb;\n\
                             \x20           KtEvidence kt_fcev = kt_ev_push_barrier(kt_ctx, &kt_fcb, kt_pp->outer_evidence, kt_pp);\n\
                             \x20           {ret_ty} kt_fres = {cname}({call_args});\n\
                             \x20           if (KT_LIKELY(kt_ctx->status == K_OK && !(kt_ctx->finalizer_trapped && kt_ctx->finalizer_boundary == NULL))) {{",
                            if i == 0 { "" } else { "else " }
                        );
                    }
                    let direct = sig.result.rep == result.rep && sig.result.mode == result.mode && !matches!(result.rep, Rep::Pod(_));
                    if direct {
                        let _ = writeln!(self.out, "                {res_cty} kt_res = kt_fres;");
                        self.emit_edge(fun, ok, &["kt_res"], "                ");
                    } else {
                        let _ = writeln!(self.out, "                kt_pout = {packed};");
                    }
                    self.out.push_str(
                        "            } else {\n\
                         \x20               (void)kt_fres;\n\
                         \x20               kt_pout = kt_unit();\n\
                         \x20           }\n\
                         \x20       }\n",
                    );
                }
                if !fast.is_empty() {
                    self.out.push_str("        else {\n        kt_pout = kt_unit();\n");
                }
                let pargs_ptr = if args.is_empty() {
                    "NULL"
                } else {
                    self.out.push_str("        KtValue kt_pargs[");
                    let _ = write!(self.out, "{}", args.len());
                    self.out.push_str("] = { ");
                    for (ai, av) in args.iter().enumerate() {
                        if ai > 0 {
                            self.out.push_str(", ");
                        }
                        let arep = fun.vals[av.index()].rep;
                        let packed = self.pack_kt_value_expr(arep, &format!("kt_v_{}", av.0))?;
                        self.out.push_str(&packed);
                    }
                    self.out.push_str(" };\n");
                    "kt_pargs"
                };
                let _ = writeln!(
                    self.out,
                    "        kt_pp->clauses[{op_idx}U](kt_ctx, kt_pp->outer_evidence, kt_pp, {pargs_ptr}, NULL, &kt_pout);"
                );
                let needs_arg_drop: Vec<usize> = args
                    .iter()
                    .enumerate()
                    .filter_map(|(ai, av)| {
                        let v = fun.vals[av.index()];
                        if v.mode == Mode::Owned || matches!(v.rep, Rep::Pod(_)) {
                            Some(ai)
                        } else {
                            None
                        }
                    })
                    .collect();
                if !needs_arg_drop.is_empty() {
                    self.out.push_str("        if (!kt_ctx->poisoned) {\n");
                    for ai in needs_arg_drop {
                        let _ = writeln!(
                            self.out,
                            "            kt_value_drop(kt_ctx, kt_pargs[{ai}]);"
                        );
                    }
                    self.out.push_str("        }\n");
                }
                if !fast.is_empty() {
                    self.out.push_str("        }\n");
                }
                if let Some(i) = self.frame_site() {
                    // v0.3: a yield from the clause saves this site's frame;
                    // a resume re-enters at `kt_sp_<i>` with the answer.
                    let _ = writeln!(
                        self.out,
                        "        kt_pv_{i} = kt_pout;\n    }}\nkt_sp_{i}: ;\n    if (KT_UNLIKELY(kt_ctx->status == K_YIELD)) {{\n        goto kt_ys_{i};\n    }}\n    {{\n        KtValue kt_pout = kt_pv_{i};"
                    );
                }
                self.out.push_str(
                    "        if (KT_LIKELY(kt_ctx->status == K_OK && !(kt_ctx->finalizer_trapped && kt_ctx->finalizer_boundary == NULL))) {\n",
                );
                self.emit_kt_value_guard(
                    result.rep,
                    "kt_pout",
                    "perform result type/descriptor mismatch",
                )?;
                self.emit_consuming_unpack(&res_cty, "kt_res", result.rep, "kt_pout", "            ")?;
                self.emit_edge(fun, ok, &["kt_res"], "            ");
                self.out.push_str(
                    "        } else if (KT_UNLIKELY(kt_ctx->status == K_TRAP || (kt_ctx->finalizer_trapped && kt_ctx->finalizer_boundary == NULL))) {\n",
                );
                self.emit_deferred_trap_unwind(fun, active_prompts, fin_prompts, "            ");
                self.out.push_str("        } else {\n");
                self.emit_edge(fun, abort, &[], "            ");
                self.out.push_str("        }\n    }\n");
            }
            Term::ClaimAbort {
                prompt,
                matched,
                unmatched,
            } => {
                // F2: Never enter matched handler body or unmatched trap when a deferred finalizer
                // trap is unwinding; unwind active outer prompts directly instead.
                // F11: Validate kt_claimed_op <= INT32_MAX so uint32_t -> int32_t is 100% defined.
                let _ = writeln!(
                    self.out,
                    "    {{\n\
                     \x20       uint32_t kt_claimed_op = 0U;\n\
                     \x20       KtHeader *kt_claimed_pkt = kt_abort_claim(kt_ctx, kt_v_{0}, &kt_claimed_op);\n\
                     \x20       if (kt_ctx->status == K_OK && !(kt_ctx->finalizer_trapped && kt_ctx->finalizer_boundary == NULL)) {{\n\
                     \x20           if (KT_UNLIKELY(kt_claimed_op > (uint32_t)INT32_MAX)) {{\n\
                     \x20               kt_drop(kt_ctx, kt_claimed_pkt);\n\
                     \x20               kt_trap(kt_ctx, KT_ERR_OVERFLOW, {span}U, \"abort op_id exceeds INT32_MAX\");\n\
                     \x20           }}\n\
                     \x20           int32_t kt_op_i32 = (int32_t)kt_claimed_op;\n\
                     \x20           KtValue kt_pkt_val = kt_claimed_pkt ? kt_ref(kt_claimed_pkt) : kt_unit();",
                    prompt.0
                );
                self.emit_edge(fun, matched, &["kt_op_i32", "kt_pkt_val"], "            ");
                self.out.push_str(
                    "        } else if (KT_UNLIKELY(kt_ctx->status == K_TRAP || (kt_ctx->finalizer_trapped && kt_ctx->finalizer_boundary == NULL))) {\n\
                     \x20           if (kt_claimed_pkt != NULL) {\n\
                     \x20               kt_drop(kt_ctx, kt_claimed_pkt);\n\
                     \x20           }\n",
                );
                self.emit_deferred_trap_unwind(fun, active_prompts, fin_prompts, "            ");
                self.out.push_str("        } else {\n");
                self.emit_edge(fun, unmatched, &[], "            ");
                self.out.push_str("        }\n    }\n");
            }
            Term::GuardDescriptor {
                value,
                layout,
                matched,
                unmatched,
            } => {
                let m = self.desc_mismatch(*layout, &format!("kt_v_{}.u.p", value.0))?;
                let _ = writeln!(
                    self.out,
                    "    if (kt_v_{0}.tag == KT_REF && kt_v_{0}.u.p != NULL && !{m}) {{",
                    value.0
                );
                self.emit_edge(fun, matched, &[], "        ");
                self.out.push_str("    } else {\n");
                self.emit_edge(fun, unmatched, &[], "        ");
                self.out.push_str("    }\n");
            }
            Term::TailCall(target, args) => {
                let arg_exprs: Vec<String> = args.iter().map(|v| format!("kt_v_{}", v.0)).collect();
                // v0.3: in a trampolined body, a tail call into the
                // trampoline (a member, or any closure of a dispatchable
                // signature) is returned to the driver as a request.
                let step = match target {
                    Target::Direct(g) if self.tb_cur && self.tail_bounce.contains(g) => {
                        Some((format!("kt_tstep_{}", self.fn_names[g].0), "NULL".to_string(), false))
                    }
                    Target::Closure(cv, cs) if self.tb_cur && self.tail_clo_sigs.contains(cs) => Some((
                        format!("kt_tstepclo_{}", cs.0),
                        format!("kt_v_{}", cv.0),
                        fun.vals[cv.index()].mode == Mode::Owned,
                    )),
                    _ => None,
                };
                if let Some((step, env, drop_env)) = step {
                    let _ = writeln!(
                        self.out,
                        "    kt_treq->step = {step};\n    kt_treq->env = {env};\n    kt_treq->drop_env = {};",
                        u8::from(drop_env)
                    );
                    for (i, a) in args.iter().enumerate() {
                        let set = self.tail_word_set(fun.vals[a.index()].rep, i, &format!("kt_v_{}", a.0));
                        let _ = writeln!(self.out, "    {set}");
                    }
                    let z = self.zero_expr(self.lir.sigs[fun.sig.index()].result.rep);
                    let _ = writeln!(self.out, "    return {z};");
                } else if let Some(cv) = match target {
                    Target::Closure(cv, _) if fun.vals[cv.index()].mode == Mode::Owned => Some(*cv),
                    _ => None,
                } {
                    // An owned closure is consumed by its tail call: drop it
                    // once the call has returned.
                    let call_expr = self.emit_call_expr_with_args(target, &arg_exprs, None, span)?;
                    let ret = self.c_type(self.lir.sigs[fun.sig.index()].result.rep);
                    let _ = writeln!(
                        self.out,
                        "    {{\n        {ret} kt_tr = {call_expr};\n        kt_drop(kt_ctx, kt_v_{});\n        return kt_tr;\n    }}",
                        cv.0
                    );
                } else {
                    let call_expr = self.emit_call_expr_with_args(target, &arg_exprs, None, span)?;
                    let _ = writeln!(self.out, "    return {call_expr};");
                }
            }
            Term::Return(val) => {
                let _ = writeln!(self.out, "    return kt_v_{};", val.0);
            }
            Term::Propagate => {
                let sig = &self.lir.sigs[fun.sig.index()];
                let z = self.zero_expr(sig.result.rep);
                let _ = writeln!(self.out, "    return {z};");
            }
            Term::Trap(code, trap_span) => {
                let legacy = match code {
                    TrapCode::Allocation => Some(("KT_ERR_OOM", "allocation trap")),
                    TrapCode::Arithmetic => Some(("KT_ERR_OVERFLOW", "arithmetic trap")),
                    TrapCode::Bounds => Some(("KT_ERR_INVALID", "bounds trap")),
                    TrapCode::Contract => Some(("KT_ERR_INVALID", "contract trap")),
                    TrapCode::Explicit => Some(("KT_ERR_INVALID", "explicit trap")),
                    _ => None,
                };
                let custom = self.lir.trap_messages.get(&(*code, *trap_span));
                let (c_code, msg) = match (legacy, custom) {
                    (Some((c, m)), None) => (c, m.to_string()),
                    _ => {
                        let (c, prefix, detail) = code.c_info();
                        let detail = custom.map(String::as_str).unwrap_or(detail);
                        (c, format!("{prefix}: {detail}"))
                    }
                };
                let _ = writeln!(
                    self.out,
                    "    kt_trap(kt_ctx, {c_code}, {}U, {});",
                    trap_span.0,
                    c_string_literal(msg.as_bytes())
                );
            }
        }
        Ok(())
    }

    fn rt_arg_expr(&self, ty: RtTy, v: V) -> String {
        let raw = format!("kt_v_{}", v.0);
        let cast = |t: &str| format!("(({t} *)(void *){raw})");
        match ty {
            RtTy::Obj(o) => match o {
                RtObj::String | RtObj::Bytes | RtObj::ArrayF64 | RtObj::ArrayI64 | RtObj::ArrayVal => {
                    cast("KtStorage")
                }
                RtObj::Dict => cast("KtDict"),
                RtObj::SortedDict | RtObj::Set => cast("KtSortedDict"),
                RtObj::Ord => cast("KtOrd"),
                RtObj::Dir => cast("KtDir"),
                RtObj::Tensor => cast("KtTensor"),
                RtObj::DevBox => cast("KtDevBox"),
                RtObj::Foreign | RtObj::Closure(_) => raw,
            },
            _ => raw,
        }
    }

    /// Instantiate a single-result `RtSpec::c` template (`$c`, `$N`, `$rN`).
    fn rt_template_expr(&self, spec: &RtSpec, args: &[V]) -> String {
        let t: Vec<char> = spec.c.chars().collect();
        let mut out = String::with_capacity(t.len() + 16);
        let mut i = 0;
        while i < t.len() {
            if t[i] == '$' && i + 1 < t.len() {
                if t[i + 1] == 'c' {
                    out.push_str("kt_ctx");
                    i += 2;
                    continue;
                }
                let raw = t[i + 1] == 'r';
                let start = if raw { i + 2 } else { i + 1 };
                let mut j = start;
                while j < t.len() && t[j].is_ascii_digit() {
                    j += 1;
                }
                if j > start {
                    let n: usize = t[start..j].iter().collect::<String>().parse().unwrap_or(0);
                    if raw {
                        let _ = write!(out, "kt_v_{}", args[n].0);
                    } else {
                        out.push_str(&self.rt_arg_expr(spec.params[n].0, args[n]));
                    }
                    i = j;
                    continue;
                }
            }
            out.push(t[i]);
            i += 1;
        }
        out
    }

    fn rt_result_expr(ty: RtTy, e: String) -> String {
        match ty {
            RtTy::Bool => format!("(uint8_t)(({e}) != 0)"),
            RtTy::Obj(_) => format!("(KtHeader *)(void *)({e})"),
            _ => e,
        }
    }

    fn emit_rt_call(&mut self, fun: &Fun, op: RtOp, args: &[V], outs: &[V]) -> Result<(), Vec<String>> {
        let _ = fun;
        let spec = rt_op_spec(op).ok_or_else(|| vec![format!("ill-formed runtime op {op:?}")])?;
        if !spec.c.is_empty() {
            let e = Self::rt_result_expr(spec.results[0].0, self.rt_template_expr(&spec, args));
            let _ = writeln!(self.out, "    kt_v_{} = {e};", outs[0].0);
            return Ok(());
        }
        let a: Vec<String> = args
            .iter()
            .enumerate()
            .map(|(i, v)| self.rt_arg_expr(spec.params[i].0, *v))
            .collect();
        let o: Vec<u32> = outs.iter().map(|v| v.0).collect();
        enum Payload<'p> {
            None,
            Obj(&'p str, &'p str),
            Dir,
            Exists,
        }
        let io = |call: String, payload: Payload| -> String {
            let mut b = String::from("    {\n        KtStorage *kt_e = NULL;\n");
            let mut tail = String::new();
            let mut extra = String::new();
            match payload {
                Payload::None => {}
                Payload::Obj(cty, dflt) => {
                    let _ = writeln!(b, "        {cty} *kt_p = NULL;");
                    extra.push_str(", &kt_p");
                    let _ = writeln!(tail, "        if (kt_p == NULL) kt_p = {dflt};");
                    let _ = writeln!(tail, "        kt_v_{} = (KtHeader *)(void *)kt_p;", o[1]);
                }
                Payload::Dir => {
                    b.push_str("        KtDir *kt_p = NULL;\n");
                    extra.push_str(", &kt_p");
                    let _ = writeln!(tail, "        kt_v_{} = (KtHeader *)(void *)kt_p;", o[1]);
                }
                Payload::Exists => {
                    b.push_str("        int kt_x = 0;\n");
                    extra.push_str(", &kt_x");
                    let _ = writeln!(tail, "        kt_v_{} = (uint8_t)(kt_x != 0);", o[1]);
                }
            }
            let _ = writeln!(b, "        int kt_st = {call}{extra}, &kt_e);");
            b.push_str(&tail);
            b.push_str("        if (kt_e == NULL) kt_e = kt_str_new(kt_ctx, \"\", 0U);\n");
            let _ = writeln!(b, "        kt_v_{} = (int32_t)kt_st;", o[0]);
            let _ = writeln!(b, "        kt_v_{} = (KtHeader *)(void *)kt_e;\n    }}", o[o.len() - 1]);
            b
        };
        let empty_str = "kt_str_new(kt_ctx, \"\", 0U)";
        let code = match op {
            RtOp::I64CheckedAdd | RtOp::I64CheckedSub | RtOp::I64CheckedMul => {
                let f = match op {
                    RtOp::I64CheckedAdd => "add",
                    RtOp::I64CheckedSub => "sub",
                    _ => "mul",
                };
                format!(
                    "    {{\n        int64_t kt_r = 0;\n        int kt_ok = kt_i64_checked_{f}({}, {}, &kt_r);\n        kt_v_{} = (uint8_t)(kt_ok != 0);\n        kt_v_{} = kt_ok ? kt_r : INT64_C(0);\n    }}\n",
                    a[0], a[1], o[0], o[1]
                )
            }
            RtOp::Num(nop @ (NumOp::CheckedAdd | NumOp::CheckedSub | NumOp::CheckedMul), k) => {
                let f = match nop {
                    NumOp::CheckedAdd => "add",
                    NumOp::CheckedSub => "sub",
                    _ => "mul",
                };
                let cty = self.c_type(k.rep());
                format!(
                    "    {{\n        {cty} kt_r = 0;\n        int kt_ok = kt_{}_checked_{f}({}, {}, &kt_r);\n        kt_v_{} = (uint8_t)(kt_ok != 0);\n        kt_v_{} = kt_ok ? kt_r : ({cty})0;\n    }}\n",
                    k.rt_name(), a[0], a[1], o[0], o[1]
                )
            }
            RtOp::ParseInt | RtOp::ParseFloat => {
                let (cty, f) = if op == RtOp::ParseInt {
                    ("int64_t", "kt_parse_int")
                } else {
                    ("double", "kt_parse_float")
                };
                format!(
                    "    {{\n        {cty} kt_r = 0;\n        int kt_ok = {f}({}, &kt_r);\n        kt_v_{} = (uint8_t)(kt_ok != 0);\n        kt_v_{} = kt_ok ? kt_r : ({cty})0;\n    }}\n",
                    a[0], o[0], o[1]
                )
            }
            RtOp::DictGet | RtOp::SortedGet => {
                let call = if op == RtOp::DictGet {
                    format!("kt_c6_dict_get(kt_ctx, {}, {}, &kt_r)", a[0], a[1])
                } else {
                    format!("kt_c6_sorted_get({}, {}, &kt_r)", a[0], a[1])
                };
                format!(
                    "    {{\n        KtValue kt_r = kt_unit();\n        int kt_f = {call};\n        if (kt_f) kt_value_retain(kt_ctx, kt_r); else kt_r = kt_unit();\n        kt_v_{} = (uint8_t)(kt_f != 0);\n        kt_v_{} = kt_r;\n    }}\n",
                    o[0], o[1]
                )
            }
            RtOp::SortedMin | RtOp::SortedMax | RtOp::SetMin | RtOp::SetMax => {
                let f = if matches!(op, RtOp::SortedMin | RtOp::SetMin) { "kt_c6_sorted_min" } else { "kt_c6_sorted_max" };
                format!(
                    "    {{\n        KtValue kt_k = kt_unit(), kt_x = kt_unit();\n        int kt_f = {f}({}, &kt_k, &kt_x);\n        if (kt_f) {{ kt_value_retain(kt_ctx, kt_k); kt_value_retain(kt_ctx, kt_x); }} else {{ kt_k = kt_unit(); kt_x = kt_unit(); }}\n        kt_v_{} = (uint8_t)(kt_f != 0);\n        kt_v_{} = kt_k;\n        kt_v_{} = kt_x;\n    }}\n",
                    a[0], o[0], o[1], o[2]
                )
            }
            RtOp::IsolateRun => format!(
                "    {{\n        KtIsolateResult kt_ir;\n        memset(&kt_ir, 0, sizeof kt_ir);\n        (void)kt_isolate_run(kt_ctx, kt_c6_iso_tramp, {}, NULL, NULL, &kt_ir);\n        int kt_ok = kt_ir.status == KT_ISO_OK;\n        kt_v_{} = (uint8_t)(kt_ok != 0);\n        kt_v_{} = kt_ok ? kt_ir.value : kt_unit();\n        kt_v_{} = (KtHeader *)(void *)kt_c6_cstr(kt_ctx, kt_ok ? \"\" : kt_c6_trap_category(kt_ir.err, kt_ir.msg));\n        kt_v_{} = (KtHeader *)(void *)kt_c6_cstr(kt_ctx, kt_ok ? \"\" : kt_c6_trap_message(kt_ir.msg));\n    }}\n",
                a[0], o[0], o[1], o[2], o[3]
            ),
            RtOp::NetListen | RtOp::NetConnect | RtOp::NetAccept | RtOp::NetRead | RtOp::NetWrite => {
                let (decl, call, val) = match op {
                    RtOp::NetListen | RtOp::NetConnect => (
                        "int64_t kt_nv = 0;",
                        format!("kt_c6_net_open(kt_ctx, {}, {}, {}, &kt_nv", a[0], a[1], i32::from(op == RtOp::NetConnect)),
                        "kt_nv",
                    ),
                    RtOp::NetAccept => ("int64_t kt_nv = 0;", format!("kt_c6_net_accept(kt_ctx, {}, &kt_nv", a[0]), "kt_nv"),
                    RtOp::NetRead => (
                        "KtStorage *kt_nv = NULL;",
                        format!("kt_c6_net_read(kt_ctx, {}, {}, &kt_nv", a[0], a[1]),
                        "(KtHeader *)(void *)kt_nv",
                    ),
                    _ => ("int64_t kt_nv = 0;", format!("kt_c6_net_write(kt_ctx, {}, {}, &kt_nv", a[0], a[1]), "kt_nv"),
                };
                format!(
                    "    {{\n        {decl}\n        KtStorage *kt_ne = NULL, *kt_np = NULL;\n        int32_t kt_nst = {call}, &kt_ne, &kt_np);\n        kt_v_{} = kt_nst;\n        kt_v_{} = {val};\n        kt_v_{} = (KtHeader *)(void *)kt_ne;\n        kt_v_{} = (KtHeader *)(void *)kt_np;\n    }}\n",
                    o[0], o[1], o[2], o[3]
                )
            }
            RtOp::NetDial | RtOp::NetReadBytes | RtOp::NetWriteBytes => {
                let (decl, call, val) = match op {
                    RtOp::NetDial => ("int64_t kt_nv = 0;", format!("kt_c6_net_dial(kt_ctx, {}, {}, {}, &kt_nv", a[0], a[1], a[2]), "kt_nv"),
                    RtOp::NetReadBytes => (
                        "KtStorage *kt_nv = NULL;",
                        format!("kt_c6_net_read_bytes(kt_ctx, {}, {}, &kt_nv", a[0], a[1]),
                        "(KtHeader *)(void *)kt_nv",
                    ),
                    _ => ("int64_t kt_nv = 0;", format!("kt_c6_net_write(kt_ctx, {}, {}, &kt_nv", a[0], a[1]), "kt_nv"),
                };
                format!(
                    "    {{\n        {decl}\n        KtStorage *kt_ne = NULL, *kt_np = NULL;\n        int32_t kt_nst = {call}, &kt_ne, &kt_np);\n        kt_v_{} = kt_nst;\n        kt_v_{} = {val};\n        kt_v_{} = (KtHeader *)(void *)kt_ne;\n        kt_v_{} = (KtHeader *)(void *)kt_np;\n    }}\n",
                    o[0], o[1], o[2], o[3]
                )
            }
            RtOp::HostEnvVar => format!(
                "    {{\n        uint8_t kt_pr = 0;\n        KtStorage *kt_ev = NULL, *kt_ne = NULL, *kt_np = NULL;\n        int32_t kt_nst = kt_host_env_var(kt_ctx, {}, &kt_pr, &kt_ev, &kt_ne, &kt_np);\n        kt_v_{} = kt_nst;\n        kt_v_{} = kt_pr;\n        kt_v_{} = (KtHeader *)(void *)kt_ev;\n        kt_v_{} = (KtHeader *)(void *)kt_ne;\n        kt_v_{} = (KtHeader *)(void *)kt_np;\n    }}\n",
                a[0], o[0], o[1], o[2], o[3], o[4]
            ),
            RtOp::ProcessSpawn => format!(
                "    {{\n        int64_t kt_ps = -1;\n        KtStorage *kt_so = NULL, *kt_se = NULL, *kt_sc = NULL, *kt_sm = NULL;\n        int kt_ran = kt_host_process_spawn(kt_ctx, {}, {}, {}, {}, ({}) ? {} : NULL, {}, {}, &kt_ps, &kt_so, &kt_se, &kt_sc, &kt_sm);\n        kt_v_{} = (uint8_t)(kt_ran != 0);\n        kt_v_{} = kt_ps;\n        kt_v_{} = (KtHeader *)(void *)kt_so;\n        kt_v_{} = (KtHeader *)(void *)kt_se;\n        kt_v_{} = (KtHeader *)(void *)kt_sc;\n        kt_v_{} = (KtHeader *)(void *)kt_sm;\n    }}\n",
                a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], o[0], o[1], o[2], o[3], o[4], o[5]
            ),
            RtOp::ParMap(_, ok) => {
                let dt = match ok {
                    0 => "KT_DTYPE_I64",
                    1 => "KT_DTYPE_F64",
                    _ => "KT_DTYPE_VAL",
                };
                format!(
                    "    kt_v_{} = (KtHeader *)(void *)kt_par_map(kt_ctx, kt_c6_pool(), (KtStorage *)(void *)({}), kt_c6_pm_tramp, ({}).u.p, NULL, (uint16_t){dt});\n",
                    o[0], a[0], a[1]
                )
            }
            RtOp::ArrayTakeSlotVal => format!(
                "    {{\n        KtValue kt_r = kt_array_take_slot_val(kt_ctx, {}, {});\n        kt_v_{} = kt_v_{};\n        kt_v_{} = kt_r;\n    }}\n",
                a[0], a[1], o[0], args[0].0, o[1]
            ),
            RtOp::ArrayPutSlotVal => format!(
                "    kt_array_put_slot_val(kt_ctx, {}, {}, {});\n    kt_v_{} = kt_v_{};\n",
                a[0], a[1], a[2], o[0], args[0].0
            ),
            RtOp::HostReadFile => io(format!("kt_host_read_file(kt_ctx, {}", a[0]), Payload::Obj("KtStorage", empty_str)),
            RtOp::HostWriteFile => io(format!("kt_host_write_file(kt_ctx, {}, {}", a[0], a[1]), Payload::None),
            RtOp::DirOpen { writable } => io(
                format!("kt_dir_open(kt_ctx, {}, {}", a[0], i32::from(writable)),
                Payload::Dir,
            ),
            RtOp::DirReadText => io(format!("kt_dir_read_text(kt_ctx, {}, {}", a[0], a[1]), Payload::Obj("KtStorage", empty_str)),
            RtOp::DirReadBytes => io(
                format!("kt_dir_read_bytes(kt_ctx, {}, {}", a[0], a[1]),
                Payload::Obj("KtStorage", "kt_bytes_new(kt_ctx, NULL, 0U)"),
            ),
            RtOp::DirReadRange => io(
                format!("kt_dir_read_range(kt_ctx, {}, {}, {}, {}", a[0], a[1], a[2], a[3]),
                Payload::Obj("KtStorage", "kt_bytes_new(kt_ctx, NULL, 0U)"),
            ),
            RtOp::DirList => io(
                format!("kt_dir_list(kt_ctx, {}, {}", a[0], a[1]),
                Payload::Obj("KtStorage", "kt_array_new_val(kt_ctx, NULL, 0U)"),
            ),
            RtOp::DirExists => io(format!("kt_dir_exists(kt_ctx, {}, {}", a[0], a[1]), Payload::Exists),
            RtOp::DirWriteText => io(format!("kt_dir_write_text(kt_ctx, {}, {}, {}", a[0], a[1], a[2]), Payload::None),
            RtOp::DirWriteBytes => io(format!("kt_dir_write_bytes(kt_ctx, {}, {}, {}", a[0], a[1], a[2]), Payload::None),
            RtOp::DirCreateDir => io(format!("kt_dir_create_dir(kt_ctx, {}, {}", a[0], a[1]), Payload::None),
            RtOp::DirRemoveFile => io(format!("kt_dir_remove_file(kt_ctx, {}, {}", a[0], a[1]), Payload::None),
            RtOp::DirRemoveDir => io(format!("kt_dir_remove_dir(kt_ctx, {}, {}", a[0], a[1]), Payload::None),
            RtOp::DirRename => io(format!("kt_dir_rename(kt_ctx, {}, {}, {}", a[0], a[1], a[2]), Payload::None),
            other => return Err(vec![format!("runtime op {other:?} has no C emission")]),
        };
        self.out.push_str(&code);
        Ok(())
    }

    /// Built-in host effect: when no Ker handler is installed for `label`, run the
    /// runtime implementation natively (the Perform's owned arguments are consumed).
    fn emit_host_fallback(
        &mut self,
        fun: &Fun,
        label: &Label,
        op_idx: u32,
        args: &[V],
        result: Val,
        ok: &Edge,
    ) -> Result<(), Vec<String>> {
        let Some(hop) = self
            .lir
            .host_effects
            .get(label)
            .and_then(|ops| ops.get(op_idx as usize))
            .copied()
            .flatten()
        else {
            return Ok(());
        };
        let spec = rt_op_spec(hop).ok_or_else(|| vec![format!("ill-formed host op {hop:?}")])?;
        if spec.c.is_empty() || spec.results.len() != 1 {
            return Err(vec![format!("host op {hop:?} cannot back a Perform")]);
        }
        let expr = Self::rt_result_expr(spec.results[0].0, self.rt_template_expr(&spec, args));
        let res_cty = self.c_type(result.rep);
        let _ = writeln!(
            self.out,
            "        if (kt_pp == NULL) {{\n            {res_cty} kt_hres = {expr};"
        );
        for (a, &(_, m)) in args.iter().zip(&spec.params) {
            let w = fun.vals[a.index()];
            if w.mode == Mode::Owned && m != Mode::Owned {
                match w.rep {
                    r @ Rep::Ref(_) if self.lir.rt_obj_of(r) == Some(RtObj::Dir) => {
                        let _ = writeln!(self.out, "            kt_dir_close(kt_ctx, (KtDir *)(void *)kt_v_{});", a.0);
                    }
                    Rep::Ref(_) => {
                        let _ = writeln!(self.out, "            kt_drop(kt_ctx, kt_v_{});", a.0);
                    }
                    Rep::Erased => {
                        let _ = writeln!(self.out, "            kt_value_drop(kt_ctx, kt_v_{});", a.0);
                    }
                    _ => {}
                }
            }
        }
        self.emit_edge(fun, ok, &["kt_hres"], "            ");
        self.out.push_str("        }\n");
        Ok(())
    }

    /// C type of a value crossing the bindgen ABI: the same struct tags and
    /// members as the generated header (`bindgen::emit_c_header`), so both
    /// translation units declare compatible types (C11 6.2.7).
    fn abi_c_type(&self, ty: &crate::bindgen::AbiTy, rep: Rep) -> String {
        use crate::bindgen::AbiTy;
        match ty {
            AbiTy::BytesView => "KtBytesView".into(),
            AbiTy::F64Slice => "KtF64Slice".into(),
            AbiTy::OpaqueHandle(_) | AbiTy::Tensor => "KtOpaqueHandle *".into(),
            AbiTy::Dual => "KtAbiDual".into(),
            _ => self.c_type(rep),
        }
    }

    /// The two member names of a two-`F64` Pod layout crossing as `KtAbiDual`.
    fn dual_members(&self, rep: Rep) -> (&'static str, &'static str) {
        match rep {
            Rep::Pod(k) if self.lir.layouts.get(k.index()).is_some_and(|d| d.kind == LayoutKind::Dual) => ("primal", "tangent"),
            _ => ("f0", "f1"),
        }
    }

    /// C condition (true = valid) for a non-NULL opaque handle `p` of
    /// layout `l`: a live heap object of this context, or an immortal
    /// singleton this context handed out and the host has not dropped
    /// (rc3: `kt_handle_valid`, so another context's handle is rejected);
    /// then its descriptor must match.
    fn handle_checks(&self, l: Layout, p: &str) -> Result<(String, String), Vec<String>> {
        Ok((format!("kt_handle_valid(kt_ctx, {p})"), self.desc_mismatch(l, p)?))
    }

    /// Shared-library exports with the `bindgen` ABI:
    /// `int32_t kt_export_<name>(KtCtx *, params..., [ret *out])`.
    fn emit_exports_cli(&mut self) -> Result<(), Vec<String>> {
        use crate::bindgen::{abi_ty_from_lir, AbiTy};
        if self.exports.is_empty() {
            return Ok(());
        }
        self.out.push_str(
            "/* Identical to the generated embedder header's ABI types. */\n\
             #ifndef KER_EXPORT_ABI_TYPES\n\
             #define KER_EXPORT_ABI_TYPES\n\
             typedef struct KtAbiDual { double primal; double tangent; } KtAbiDual;\n\
             typedef struct KtBytesView { const uint8_t *data; size_t len; } KtBytesView;\n\
             typedef struct KtF64Slice { const double *data; size_t len; } KtF64Slice;\n\
             #endif\n\
             #ifndef KER_RT_STATUS_INVALID_DEFINED\n\
             #define KER_RT_STATUS_INVALID_DEFINED\n\
             enum { KT_STATUS_INVALID = 4 };\n\
             #endif\n\n",
        );
        let res_slot = self.lir.globals.len();
        let n_slots = self.global_slots();
        let exports = self.exports.clone();
        for (sym, name) in exports {
            let fun = &self.lir.funcs[&sym];
            let sig = self.lir.sigs[fun.sig.index()].clone();
            let internal = self.fn_names[&sym].1.clone();
            let ev = takes_root_evidence(&sig);
            let user: Vec<Val> = sig.params[usize::from(ev)..].to_vec();
            let mut ptys = Vec::new();
            for p in &user {
                ptys.push(abi_ty_from_lir(self.lir, *p).map_err(|e| vec![e])?);
            }
            let rty = abi_ty_from_lir(self.lir, sig.result).map_err(|e| vec![e])?;
            let frame = format!("KtExportFrame_{name}");
            let thunk = format!("kt_thunk_{name}");
            let _ = writeln!(self.out, "typedef struct {{");
            for (i, (p, t)) in user.iter().zip(&ptys).enumerate() {
                let _ = writeln!(self.out, "    {} p{i};", self.abi_c_type(t, p.rep));
            }
            let ret_abi = self.abi_c_type(&rty, sig.result.rep);
            let _ = writeln!(self.out, "    int has_out;\n    int invalid;\n    {ret_abi} out;\n}} {frame};\n");
            let _ = writeln!(
                self.out,
                "static void {thunk}(KtCtx *kt_ctx, void *kt_raw_arg) {{\n    {frame} *kt_f = ({frame} *)kt_raw_arg;\n    kt_ensure_image(kt_ctx);"
            );
            if n_slots > 0 {
                let _ = writeln!(
                    self.out,
                    "    if (kt_ctx->nglobals == 0) {{\n        kt_init_program_globals(kt_ctx);\n    }}"
                );
            }
            let mut call_args = String::from("kt_ctx");
            if ev {
                call_args.push_str(", (KtEvidence)NULL");
            }
            let mut temps_to_drop = Vec::new();
            // Validate every untrusted scalar and handle before anything is
            // allocated or retained: a bad argument is a trap.
            for (i, (p, t)) in user.iter().zip(&ptys).enumerate() {
                match t {
                    AbiTy::OpaqueHandle(_) => {
                        let Rep::Ref(l) = p.rep else {
                            return Err(vec![format!("E_NATIVE_UNSUPPORTED: export `{name}` handle parameter {i} is not a reference")]);
                        };
                        let h = format!("((KtHeader *)(void *)kt_f->p{i})");
                        let (owned, mismatch) = self.handle_checks(l, h.as_str())?;
                        let _ = writeln!(
                            self.out,
                            "    if (!kt_f->p{i}) kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"invalid handle argument {i}: NULL\");\n    if (!{owned}) kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"invalid handle argument {i}: not a live object of this context\");\n    if ({mismatch}) kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"invalid handle argument {i}: wrong type\");"
                        );
                    }
                    AbiTy::Tensor => {
                        let _ = writeln!(
                            self.out,
                            "    if (!kt_f->p{i}) {{ kt_ctx_set_error(kt_ctx, KT_ERR_INVALID, 0U, \"invalid tensor argument {i}: NULL\"); kt_f->invalid = 1; return; }}"
                        );
                        let _ = writeln!(
                            self.out,
                            "    KtHeader *kt_th{i} = (KtHeader *)(void *)kt_f->p{i};\n    if (!kt_handle_valid(kt_ctx, kt_th{i})) {{ kt_ctx_set_error(kt_ctx, KT_ERR_INVALID, 0U, \"invalid tensor argument {i}: not a live object of this context\"); kt_f->invalid = 1; return; }}\n    if (kt_th{i}->desc_id != KT_D_TENSOR) {{ kt_ctx_set_error(kt_ctx, KT_ERR_INVALID, 0U, \"invalid tensor argument {i}: not a tensor\"); kt_f->invalid = 1; return; }}"
                        );
                        if let Some(spec) = self.lir.export_tensor_params.get(&(sym.clone(), i)) {
                            let dt_name = match spec.dtype {
                                1 => "F64",
                                4 => "I64",
                                6 => "F32",
                                7 => "BF16",
                                8 => "F16",
                                9 => "I32",
                                10 => "Bool",
                                _ => "unknown",
                            };
                            let _ = writeln!(
                                self.out,
                                "    const KtTensor *kt_tv{i} = (const KtTensor *)(const void *)kt_th{i};\n    if (kt_tensor_dtype(kt_tv{i}) != (uint16_t){}U) {{ kt_ctx_set_error(kt_ctx, KT_ERR_INVALID, 0U, \"invalid tensor argument {i}: dtype mismatch (expected {dt_name})\"); kt_f->invalid = 1; return; }}\n    if (kt_tensor_ndim(kt_tv{i}) != (uint32_t){}U) {{ kt_ctx_set_error(kt_ctx, KT_ERR_INVALID, 0U, \"invalid tensor argument {i}: rank mismatch (expected rank {})\"); kt_f->invalid = 1; return; }}",
                                spec.dtype,
                                spec.dims.len(),
                                spec.dims.len(),
                            );
                            if spec.dims.iter().any(|&d| d >= 0) {
                                let _ = writeln!(self.out, "    const int64_t *kt_td{i} = kt_tensor_dims(kt_tv{i});");
                                for (ax, &dim) in spec.dims.iter().enumerate() {
                                    if dim >= 0 {
                                        let _ = writeln!(
                                            self.out,
                                            "    if (kt_td{i}[{ax}U] != INT64_C({dim})) {{ kt_ctx_set_error(kt_ctx, KT_ERR_INVALID, 0U, \"invalid tensor argument {i}: shape mismatch on axis {ax} (expected {dim})\"); kt_f->invalid = 1; return; }}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                    AbiTy::BytesView | AbiTy::F64Slice => {
                        let _ = writeln!(
                            self.out,
                            "    if (!kt_f->p{i}.data && kt_f->p{i}.len) kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"invalid argument {i}: NULL data with nonzero length\");"
                        );
                    }
                    _ if p.rep == Rep::Char => {
                        let _ = writeln!(
                            self.out,
                            "    if (kt_f->p{i} > 0x10FFFFU || (kt_f->p{i} >= 0xD800U && kt_f->p{i} <= 0xDFFFU)) kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"invalid Char argument {i}: not a Unicode scalar value\");"
                        );
                    }
                    _ => {}
                }
            }
            for (i, (p, t)) in user.iter().zip(&ptys).enumerate() {
                match t {
                    AbiTy::BytesView => {
                        let data = format!("(kt_f->p{i}.data ? kt_f->p{i}.data : (const uint8_t *)\"\")");
                        let ctor = if self.lir.rt_obj_of(p.rep) == Some(RtObj::Bytes) {
                            format!("kt_bytes_new(kt_ctx, {data}, kt_f->p{i}.len)")
                        } else {
                            format!("kt_str_new(kt_ctx, (const char *){data}, kt_f->p{i}.len)")
                        };
                        let _ = writeln!(self.out, "    KtHeader *kt_a{i} = (KtHeader *)(void *){ctor};");
                        if p.mode != Mode::Owned {
                            temps_to_drop.push(i);
                        }
                    }
                    AbiTy::F64Slice => {
                        let _ = writeln!(
                            self.out,
                            "    KtHeader *kt_a{i} = (KtHeader *)(void *)kt_array_new_f64(kt_ctx, kt_f->p{i}.data, kt_f->p{i}.len);"
                        );
                        if p.mode != Mode::Owned {
                            temps_to_drop.push(i);
                        }
                    }
                    AbiTy::OpaqueHandle(_) | AbiTy::Tensor => {
                        let _ = writeln!(self.out, "    KtHeader *kt_a{i} = (KtHeader *)(void *)kt_f->p{i};");
                        if p.mode == Mode::Owned {
                            let _ = writeln!(self.out, "    kt_retain(kt_ctx, kt_a{i});");
                        }
                    }
                    AbiTy::Dual => {
                        let (a, b) = self.dual_members(p.rep);
                        let _ = writeln!(
                            self.out,
                            "    {} kt_a{i};\n    kt_a{i}.{a} = kt_f->p{i}.primal;\n    kt_a{i}.{b} = kt_f->p{i}.tangent;",
                            self.c_type(p.rep)
                        );
                    }
                    AbiTy::Bool => {
                        // C `_Bool` semantics: any nonzero byte is true.
                        let _ = writeln!(self.out, "    uint8_t kt_a{i} = kt_f->p{i} ? 1U : 0U;");
                    }
                    _ => {
                        let _ = writeln!(self.out, "    {} kt_a{i} = kt_f->p{i};", self.c_type(p.rep));
                    }
                }
                let _ = write!(call_args, ", kt_a{i}");
            }
            let ret_c = self.c_type(sig.result.rep);
            let _ = writeln!(self.out, "    {ret_c} kt_r = {internal}({call_args});");
            for i in temps_to_drop {
                let _ = writeln!(self.out, "    if (!kt_ctx->poisoned) kt_drop(kt_ctx, kt_a{i});");
            }
            self.out.push_str("    kt_finalizer_finish(kt_ctx);\n    if (kt_ctx->status != K_OK) return;\n    kt_ctx_set_error(kt_ctx, 0U, 0U, NULL);\n");
            let owned_ref = sig.result.mode == Mode::Owned && matches!(sig.result.rep, Rep::Ref(_));
            match &rty {
                AbiTy::Unit => self.out.push_str("    (void)kt_r;\n    (void)kt_f;\n"),
                AbiTy::BytesView | AbiTy::F64Slice => {
                    if !owned_ref {
                        self.out.push_str("    kt_retain(kt_ctx, kt_r);\n");
                    }
                    let _ = writeln!(
                        self.out,
                        "    kt_ctx_set_global(kt_ctx, (size_t){res_slot}U, kt_ref(kt_r));"
                    );
                    if matches!(rty, AbiTy::BytesView) {
                        self.out.push_str(
                            "    kt_f->out.data = (const uint8_t *)((const KtStorage *)(const void *)kt_r)->data;\n    kt_f->out.len = (size_t)((const KtStorage *)(const void *)kt_r)->bytes;\n",
                        );
                    } else {
                        self.out.push_str(
                            "    kt_f->out.data = kt_array_f64((const KtStorage *)(const void *)kt_r, &kt_f->out.len);\n",
                        );
                    }
                }
                AbiTy::OpaqueHandle(_) | AbiTy::Tensor => {
                    if owned_ref {
                        self.out.push_str(
                            "    if (!kt_f->has_out) { kt_drop(kt_ctx, kt_r); kt_r = NULL; }\n",
                        );
                    } else {
                        // The host owns every handle it receives (kt_handle_drop).
                        self.out.push_str("    if (kt_f->has_out) kt_retain(kt_ctx, kt_r);\n");
                    }
                    // rc3 (Fable H3/L1): record an immortal handle so the
                    // host can drop it once, here only.
                    self.out.push_str(
                        "    if (kt_f->has_out) kt_handle_issue(kt_ctx, kt_r);\n    kt_f->out = (KtOpaqueHandle *)(void *)kt_r;\n",
                    );
                }
                AbiTy::Dual => {
                    let (a, b) = self.dual_members(sig.result.rep);
                    let _ = writeln!(self.out, "    kt_f->out.primal = kt_r.{a};\n    kt_f->out.tangent = kt_r.{b};");
                }
                _ => self.out.push_str("    kt_f->out = kt_r;\n"),
            }
            self.out.push_str("}\n\n");
            let mut c_params = String::from("KtCtx *kt_ctx");
            for (i, (p, t)) in user.iter().zip(&ptys).enumerate() {
                let _ = write!(c_params, ", {} kt_p{i}", self.abi_c_type(t, p.rep));
            }
            if rty != AbiTy::Unit {
                let _ = write!(c_params, ", {ret_abi} *kt_out");
            }
            let _ = writeln!(
                self.out,
                "int32_t kt_export_{name}({c_params});\nint32_t kt_export_{name}({c_params}) {{\n    if (!kt_ctx) return K_TRAP;\n    {frame} kt_frame;\n    memset(&kt_frame, 0, sizeof(kt_frame));"
            );
            for i in 0..user.len() {
                let _ = writeln!(self.out, "    kt_frame.p{i} = kt_p{i};");
            }
            if rty != AbiTy::Unit {
                self.out.push_str("    kt_frame.has_out = (kt_out != NULL);\n");
            }
            let (stack_sum, stack_max) = self.export_stack(&sym);
            let _ = writeln!(
                self.out,
                "    int32_t kt_st = kt_ctx_run_margin(kt_ctx, {thunk}, &kt_frame, KT_EXPORT_MARGIN({stack_sum}U), KT_EXPORT_MIN_MARGIN({stack_max}U));"
            );
            self.out.push_str("    if (kt_st != K_OK) return kt_st;\n    if (kt_frame.invalid) return KT_STATUS_INVALID;\n");
            if rty != AbiTy::Unit {
                self.out.push_str("    if (kt_out) {\n        *kt_out = kt_frame.out;\n    }\n");
            }
            self.out.push_str("    return K_OK;\n}\n\n");
        }
        Ok(())
    }

    /// rc3 (Fable H4): the stack an export of a shared library needs below
    /// its limit, as `(sum, max)` of the frame bounds of the functions it
    /// can reach (its `KT_STACK_EXTRA` and `KT_STACK_MAX_FRAME`), so an
    /// unrelated large function (say `main`) does not inflate it. Reached:
    /// direct calls, the clauses of every handler of an effect it performs,
    /// finalizers, closures and function values it makes, and every global
    /// initializer. A call through a closure or function pointer reaches
    /// every thunk of its signature (a closure may come back from the host
    /// as a handle) or every function value; resuming a continuation may run
    /// any frame function, so it counts the whole library.
    fn export_stack(&self, root: &Sym) -> (u64, u64) {
        let lir = self.lir;
        let mut thunks: BTreeMap<Sig, BTreeSet<&Sym>> = BTreeMap::new();
        let mut fn_values: BTreeSet<&Sym> = BTreeSet::new();
        for fun in lir.funcs.values() {
            for b in &fun.blocks {
                for (_, op, _) in &b.insts {
                    match op {
                        Op::MakeClosure { clo, code, .. } => {
                            if let LayoutKind::Runtime(RtObj::Closure(cs)) = lir.layouts[clo.index()].kind {
                                thunks.entry(cs).or_default().insert(code);
                            }
                            fn_values.insert(code);
                        }
                        Op::FnRef(s) => {
                            fn_values.insert(s);
                        }
                        _ => {}
                    }
                }
            }
        }
        let whole = (self.stack_extra, self.max_frame);
        let mut seen: BTreeSet<Sym> = BTreeSet::new();
        let mut stack: Vec<Sym> = vec![root.clone()];
        stack.extend(lir.globals.iter().map(|g| g.init.clone()));
        let target = |t: &Target, stack: &mut Vec<Sym>| -> bool {
            match t {
                Target::Direct(g) => stack.push(g.clone()),
                Target::Closure(_, cs) => {
                    if self.cont_sigs.contains(cs) {
                        return false;
                    }
                    stack.extend(thunks.get(cs).into_iter().flatten().map(|s| (*s).clone()));
                }
                Target::Indirect(..) => stack.extend(fn_values.iter().map(|s| (*s).clone())),
                Target::Extern(_) | Target::Prim(_) => {}
            }
            true
        };
        while let Some(s) = stack.pop() {
            if seen.contains(&s) {
                continue;
            }
            let Some(fun) = lir.funcs.get(&s) else { continue };
            seen.insert(s);
            for b in &fun.blocks {
                for (_, op, _) in &b.insts {
                    let ok = match op {
                        Op::Call(t, _) | Op::ArmFinally(_, t, _) => target(t, &mut stack),
                        Op::MakeClosure { code, .. } => {
                            stack.push(code.clone());
                            true
                        }
                        Op::FnRef(g) | Op::TapePush { post: g, .. } => {
                            stack.push(g.clone());
                            true
                        }
                        _ => true,
                    };
                    if !ok {
                        return whole;
                    }
                }
                let ok = match &b.end.0 {
                    Term::Invoke { callee, .. } | Term::TailCall(callee, _) => target(callee, &mut stack),
                    Term::Perform { label, .. } => {
                        for h in &lir.handlers {
                            if h.label.effect == label.effect {
                                stack.extend(h.clauses.iter().cloned());
                            }
                        }
                        true
                    }
                    _ => true,
                };
                if !ok {
                    return whole;
                }
            }
        }
        let frames = seen.iter().filter_map(|s| self.frame_of.get(s).copied());
        let (sum, max) = frames.fold((0u64, 0u64), |(a, m), f| (a.saturating_add(f), m.max(f)));
        (sum.min(MAX_STACK_EXTRA), max.min(MAX_STACK_EXTRA))
    }

    /// The stack-guard policy shared by executables and shared libraries:
    /// how much stack is kept below the limit that every generated frame
    /// checks on entry.
    fn emit_stack_policy(&mut self) {
        let extra = self.stack_extra;
        let max_frame = self.max_frame;
        let _ = write!(
            self.out,
            r#"/* The sum of every generated function's frame bound (a frame merged
 * by inlining is at most the sum of the frames merged into it) and the
 * largest single bound. A function checks its own frame against the
 * limit on entry, so the margin below the limit holds the runtime's trap
 * path below the deepest checked frame and that frame itself. The margin
 * is never cut below KT_STACK_MIN_MARGIN: a thread stack too small for it
 * traps on its first checked frame instead. */
#define KT_STACK_EXTRA {extra}u
#define KT_STACK_MAX_FRAME {max_frame}u
#if defined(__SANITIZE_ADDRESS__)
#define KT_STACK_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define KT_STACK_ASAN 1
#endif
#endif
#ifdef KT_STACK_ASAN
/* AddressSanitizer's interceptors run on the trap path, and its redzones
 * can double a frame beyond the bound computed here. */
#define KT_STACK_PAD ((size_t)4 << 20)
#define KT_STACK_MIN_MARGIN (2 * (size_t)KT_STACK_MAX_FRAME + ((size_t)192 << 10))
#else
#define KT_STACK_PAD ((size_t)256 << 10)
#define KT_STACK_MIN_MARGIN ((size_t)KT_STACK_MAX_FRAME + ((size_t)128 << 10))
#endif
#define KT_STACK_MARGIN (((size_t)1 << 20) + KT_STACK_PAD + (size_t)KT_STACK_EXTRA)
/* rc3: a shared-library export keeps the margin of what it can reach. */
#define KT_EXPORT_MARGIN(extra) (((size_t)1 << 20) + KT_STACK_PAD + (size_t)(extra))
#ifdef KT_STACK_ASAN
#define KT_EXPORT_MIN_MARGIN(mf) (2 * (size_t)(mf) + ((size_t)192 << 10))
#else
#define KT_EXPORT_MIN_MARGIN(mf) ((size_t)(mf) + ((size_t)128 << 10))
#endif

"#
        );
    }

    /// Native CLI `main`: 256 MiB stack thread + guard, category trap line, exit 3.
    fn emit_cli_main(&mut self, entry: &Sym) -> Result<(), Vec<String>> {
        let fun = &self.lir.funcs[entry];
        let sig = self.lir.sigs[fun.sig.index()].clone();
        let internal = self.fn_names[entry].1.clone();
        let ret_c = self.c_type(sig.result.rep);
        let ev_arg = if takes_root_evidence(&sig) { ", (KtEvidence)NULL" } else { "" };
        let stats = self.config.as_ref().is_some_and(|c| c.stats);
        let drop_res = if sig.result.mode == Mode::Owned {
            match sig.result.rep {
                r @ Rep::Ref(_) if self.lir.rt_obj_of(r) == Some(RtObj::Dir) => {
                    "        kt_dir_close(kt_ctx, (KtDir *)(void *)kt_r);\n"
                }
                Rep::Ref(_) => "        kt_drop(kt_ctx, kt_r);\n",
                Rep::Erased => "        kt_value_drop(kt_ctx, kt_r);\n",
                _ => "        (void)kt_r;\n",
            }
        } else {
            "        (void)kt_r;\n"
        };
        let release_globals = if self.global_slots() > 0 {
            "    if (kt_st == K_OK) {\n        kt_st = kt_ctx_run(kt_ctx, kt_release_program_globals, NULL);\n    }\n"
        } else {
            ""
        };
        let stats_on = if stats { "    kt_ctx_set_stats_enabled(kt_ctx, 1);\n" } else { "" };
        let reuse_off = if self.config.as_ref().is_some_and(|c| !c.reuse) {
            "    kt_ctx_set_storage_reuse(kt_ctx, 0);\n"
        } else {
            ""
        };
        // v1.1: a `Device` unit registers its baked pins on the main context
        // and reports the device runtime's counters on the exit stats line.
        // v1.2: a `main` that reads `Args` refuses a non-UTF-8 argument
        // before it runs (the evaluator's E_ARGS_NOT_UTF8, exit 2).
        let args_check = if self.lir.entry_reads_args {
            "    {\n        int kt_bad = kt_args_first_invalid_utf8(argc, argv);\n        if (kt_bad >= 0) {\n            fprintf(stderr, \"error[E_ARGS_NOT_UTF8]: program argument %d is not valid UTF-8\\n\", kt_bad);\n            return 2;\n        }\n    }\n"
        } else {
            ""
        };
        let device = self.lir.device.used || !self.lir.device.kernels.is_empty();
        let device_init = if device { "    kt_device_register_pins(kt_ctx, kt_c11_device_pins, KT_C11_NPINS);\n" } else { "" };
        let stats_print = match (stats, device) {
            (false, _) => "",
            (true, false) => "    {\n        KtStats kt_s = kt_stats(kt_ctx);\n        printf(\"STATS label=exit allocs=%\" PRIu64 \" adt_allocs=%\" PRIu64 \" reuses=%\" PRIu64 \" adt_reuses=%\" PRIu64 \" frees=%\" PRIu64 \" live_bytes=%\" PRIu64 \" continuation_allocs=%\" PRIu64 \"\\n\",\n               kt_s.allocations, kt_s.adt_allocs, kt_s.reuses, kt_s.adt_reuses, kt_s.frees, kt_s.live_bytes, kt_s.cont_allocs);\n        fflush(stdout);\n    }\n",
            (true, true) => "    {\n        KtStats kt_s = kt_stats(kt_ctx);\n        KaStats kt_ds;\n        memset(&kt_ds, 0, sizeof kt_ds);\n        kt_device_ctx_stats(kt_ctx, &kt_ds);\n        printf(\"STATS label=exit allocs=%\" PRIu64 \" adt_allocs=%\" PRIu64 \" reuses=%\" PRIu64 \" adt_reuses=%\" PRIu64 \" frees=%\" PRIu64 \" live_bytes=%\" PRIu64 \" continuation_allocs=%\" PRIu64 \" device_live_bytes=%\" PRIu64 \" device_donations=%\" PRIu64 \" device_donation_misses=%\" PRIu64 \"\\n\",\n               kt_s.allocations, kt_s.adt_allocs, kt_s.reuses, kt_s.adt_reuses, kt_s.frees, kt_s.live_bytes, kt_s.cont_allocs, kt_ds.live_bytes, kt_ds.donations_hit, kt_ds.donations_miss);\n        fflush(stdout);\n    }\n",
        };
        let _ = write!(
            self.out,
            r#"#include <pthread.h>
#include <sys/resource.h>

static void kt_main_thunk(KtCtx *kt_ctx, void *kt_raw_arg) {{
    (void)kt_raw_arg;
    kt_ensure_image(kt_ctx);
    kt_init_program_globals(kt_ctx);
    {ret_c} kt_r = {internal}(kt_ctx{ev_arg});
    kt_finalizer_finish(kt_ctx);
    if (kt_ctx->status == K_OK) {{
{drop_res}    }}
    /* sockets `main` left open close here, releasing their resources */
    kt_c6_net_close_owned(kt_ctx);
}}

static void kt_cli_report_trap(uint32_t kt_code, const char *kt_msg) {{
    static const char *const kt_known[] = {{
        "arithmetic:", "bounds:", "conversion:", "key:", "hole:", "io:", "internal:",
        "panic:", "par_map:", "contract ", "E_PROVER_SOUNDNESS_BUG", "stack overflow"
    }};
    if (kt_msg == NULL) kt_msg = "trap";
    for (size_t kt_i = 0; kt_i < sizeof(kt_known) / sizeof(kt_known[0]); kt_i++) {{
        if (strncmp(kt_msg, kt_known[kt_i], strlen(kt_known[kt_i])) == 0) {{
            fprintf(stderr, "%s\n", kt_msg);
            return;
        }}
    }}
    const char *kt_cat = "internal";
    switch (kt_code) {{
    case KT_ERR_OVERFLOW: case KT_ERR_DIVZERO: kt_cat = "arithmetic"; break;
    case KT_ERR_BOUNDS: kt_cat = "bounds"; break;
    case KT_ERR_CONVERSION: kt_cat = "conversion"; break;
    case KT_ERR_KEY: kt_cat = "key"; break;
    case KT_ERR_IO: kt_cat = "io"; break;
    case KT_ERR_CONTRACT: kt_cat = "contract assert"; break;
    case KT_ERR_CONT_CONSUMED: case KT_ERR_CONT_EXPIRED: kt_cat = "continuation"; break;
    case KT_ERR_UNCAUGHT_THROW:
        fprintf(stderr, "%s\n", kt_msg);
        return;
    case KT_ERR_STACK:
        fprintf(stderr, "stack overflow: recursion too deep (native stack limit)\n");
        return;
    default: break;
    }}
    fprintf(stderr, "%s: %s\n", kt_cat, kt_msg);
}}

#ifndef KT_STACK_THREAD
#define KT_STACK_THREAD 1 /* 0 runs on the initial stack (guarded by its rlimit) */
#endif
#ifndef KT_STACK_BYTES
#define KT_STACK_BYTES (((size_t)256 << 20) + KT_STACK_MARGIN)
#endif
static uintptr_t kt_stack_limit_value;
static int kt_exit_code;

#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
static void kt_stack_init(size_t kt_size) {{
    uintptr_t kt_top = (uintptr_t)__builtin_frame_address(0);
    size_t kt_margin = kt_size > 2 * KT_STACK_MARGIN ? KT_STACK_MARGIN : kt_size / 4;
    if (kt_margin < KT_STACK_MIN_MARGIN) kt_margin = KT_STACK_MIN_MARGIN;
    /* A stack too small for the margin traps on the first checked frame. */
    size_t kt_usable = kt_margin < kt_size ? kt_size - kt_margin : 0;
    kt_stack_limit_value = kt_top > kt_usable ? kt_top - kt_usable : kt_top;
}}

/* v1.2: the program arguments (argv[1..]) and the environment snapshot
 * `main` took before any thread started; `Args` / `Env` read the main
 * context's copies. */
static int kt_host_argc;
static char **kt_host_argv;

static int kt_main_body(void) {{
    KtCtx *kt_ctx = kt_ctx_new();
    if (!kt_ctx) {{
        fprintf(stderr, "internal: failed to allocate context\n");
        return 1;
    }}
    if (kt_ctx_set_args(kt_ctx, kt_host_argc > 1 ? kt_host_argc - 1 : 0, (const char *const *)(kt_host_argc > 1 ? kt_host_argv + 1 : NULL)) != 0 || kt_ctx_inherit_env(kt_ctx) != 0) {{
        fprintf(stderr, "internal: failed to allocate context\n");
        kt_ctx_free(kt_ctx);
        return 1;
    }}
{stats_on}{reuse_off}{device_init}    kt_ctx->stack_low = kt_stack_limit_value;
    int32_t kt_st = kt_ctx_run(kt_ctx, kt_main_thunk, NULL);
{release_globals}{stats_print}    int kt_rc = 0;
    if (kt_st == K_TRAP) {{
        uint32_t kt_code = 0U, kt_span = 0U;
        const char *kt_msg = NULL;
        (void)kt_ctx_error(kt_ctx, &kt_code, &kt_span, &kt_msg);
        kt_cli_report_trap(kt_code, kt_msg);
        /* a fatal trap: same exit code as the evaluator (an uncaught
         * `Throw` is 1 there too) */
        kt_rc = kt_code == KT_ERR_UNCAUGHT_THROW ? 1 : 3;
    }} else if (kt_st == K_ABORT) {{
        kt_ctx_abort_discard(kt_ctx);
        fprintf(stderr, "internal: unhandled effect abort\n");
        kt_rc = 1;
    }} else if (kt_st != K_OK) {{
        fprintf(stderr, "internal: unexpected program status\n");
        kt_rc = 1;
    }}
    kt_ctx_free(kt_ctx);
    return kt_rc;
}}

#if KT_STACK_THREAD
static void *kt_main_thread(void *kt_arg) {{
    (void)kt_arg;
    kt_stack_init(KT_STACK_BYTES);
    kt_exit_code = kt_main_body();
    return NULL;
}}
#endif

int main(int argc, char **argv) {{
    kt_host_argc = argc;
    kt_host_argv = argv;
{args_check}    if (kt_env_snapshot_process() != 0) {{
        fputs("internal: cannot copy the environment\n", stderr);
        return 1;
    }}
#if KT_STACK_THREAD
    pthread_attr_t kt_attr;
    if (pthread_attr_init(&kt_attr) == 0) {{
        pthread_t kt_thread;
        int kt_threaded = pthread_attr_setstacksize(&kt_attr, KT_STACK_BYTES) == 0 &&
                          pthread_create(&kt_thread, &kt_attr, kt_main_thread, NULL) == 0;
        pthread_attr_destroy(&kt_attr);
        if (kt_threaded) {{
            if (pthread_join(kt_thread, NULL) != 0) {{
                fputs("internal: cannot join the program thread\n", stderr);
                return 1;
            }}
            return kt_exit_code;
        }}
    }}
#endif
    struct rlimit kt_rl;
    size_t kt_size = (size_t)8 << 20;
    if (getrlimit(RLIMIT_STACK, &kt_rl) == 0 && kt_rl.rlim_cur != RLIM_INFINITY && kt_rl.rlim_cur < kt_size) {{
        kt_size = (size_t)kt_rl.rlim_cur;
    }}
    kt_stack_init(kt_size);
    (void)kt_exit_code;
    return kt_main_body();
}}
"#
        );
        Ok(())
    }

    fn emit_exports(&mut self) {
        if self.exports.is_empty() {
            return;
        }
        let exports = self.exports.clone();
        for (sym, export_name) in exports {
            let fun = &self.lir.funcs[&sym];
            let sig = &self.lir.sigs[fun.sig.index()];
            let (_, internal_name) = &self.fn_names[&sym];
            let ret_ty = self.c_type(sig.result.rep);

            let frame_ty = format!("KtExportFrame_{export_name}");
            let thunk_fn = format!("kt_thunk_{export_name}");

            let _ = writeln!(self.out, "typedef struct {{");
            for (i, p) in sig.params.iter().enumerate() {
                let _ = writeln!(self.out, "    {} p{i};", self.c_type(p.rep));
            }
            let _ = writeln!(self.out, "    int has_out;");
            let _ = writeln!(self.out, "    {ret_ty} result;");
            let _ = writeln!(self.out, "}} {frame_ty};\n");

            let _ = writeln!(
                self.out,
                "static void {thunk_fn}(KtCtx *kt_ctx, void *kt_raw_arg) {{\n\
                 \x20   {frame_ty} *kt_f = ({frame_ty} *)kt_raw_arg;\n\
                 \x20   kt_ensure_image(kt_ctx);"
            );
            debug_assert!(sig.unique_params.is_empty());
            let n_slots = self.global_slots();
            if n_slots > 0 {
                let _ = writeln!(
                    self.out,
                    "    if (kt_ctx->nglobals == 0) {{\n        kt_init_program_globals(kt_ctx);\n    }}"
                );
            }
            let mut call_args = String::from("kt_ctx");
            for i in 0..sig.params.len() {
                let _ = write!(call_args, ", kt_f->p{i}");
            }
            let _ = writeln!(self.out, "    kt_f->result = {internal_name}({call_args});");
            self.out.push_str("    kt_finalizer_finish(kt_ctx);\n");
            // If caller passed out == NULL and return value is owned heap/erased, drop it inside the thunk.
            if sig.result.mode == Mode::Owned {
                match sig.result.rep {
                    Rep::Ref(_) => {
                        self.out.push_str(
                            "    if (kt_ctx->status == K_OK && !kt_f->has_out) { kt_drop(kt_ctx, kt_f->result); kt_f->result = NULL; }\n",
                        );
                    }
                    Rep::Erased => {
                        self.out.push_str(
                            "    if (kt_ctx->status == K_OK && !kt_f->has_out) { kt_value_drop(kt_ctx, kt_f->result); kt_f->result = kt_unit(); }\n",
                        );
                    }
                    _ => {}
                }
            }
            self.out.push_str("}\n\n");

            let mut c_params = String::from("KtCtx *kt_ctx");
            for (i, p) in sig.params.iter().enumerate() {
                let _ = write!(c_params, ", {} kt_p{i}", self.c_type(p.rep));
            }
            let _ = write!(c_params, ", {ret_ty} *kt_out");

            let _ = writeln!(
                self.out,
                "int32_t kt_export_{export_name}({c_params});\n\
                 int32_t kt_export_{export_name}({c_params}) {{\n\
                 \x20   if (!kt_ctx) return K_TRAP;\n\
                 \x20   {frame_ty} kt_frame;\n\
                 \x20   memset(&kt_frame, 0, sizeof(kt_frame));"
            );
            for i in 0..sig.params.len() {
                let _ = writeln!(self.out, "    kt_frame.p{i} = kt_p{i};");
            }
            let _ = writeln!(
                self.out,
                "    kt_frame.has_out = (kt_out != NULL);\n\
                 \x20   int32_t kt_st = kt_ctx_run(kt_ctx, {thunk_fn}, &kt_frame);\n\
                 \x20   if (kt_st == K_OK && kt_out) {{\n\
                 \x20       *kt_out = kt_frame.result;\n\
                 \x20   }}\n\
                 \x20   return kt_st;\n\
                 }}\n"
            );
        }
    }

    fn emit_exe_main(&mut self, entry: &Sym) {
        let fun = &self.lir.funcs[entry];
        let sig = &self.lir.sigs[fun.sig.index()];
        let ev_arg = if takes_root_evidence(sig) { ", (KtEvidence)NULL" } else { "" };
        let (_, internal_name) = &self.fn_names[entry];
        let ret_rep = sig.result.rep;
        let ret_ty = self.c_type(ret_rep);

        let _ = writeln!(
            self.out,
            "typedef struct {{\n\
             \x20   {ret_ty} result;\n\
             }} KtMainFrame;\n\
             \n\
             static void kt_main_thunk(KtCtx *kt_ctx, void *kt_raw_arg) {{\n\
             \x20   KtMainFrame *kt_f = (KtMainFrame *)kt_raw_arg;\n\
             \x20   kt_ensure_image(kt_ctx);\n\
             \x20   kt_init_program_globals(kt_ctx);\n\
             \x20   kt_f->result = {internal_name}(kt_ctx{ev_arg});\n\
             \x20   kt_finalizer_finish(kt_ctx);\n\
             }}\n\
             \n\
             int main(int argc, char **argv) {{\n\
             \x20   KtCtx *kt_ctx = kt_ctx_new();\n\
             \x20   if (!kt_ctx || kt_ctx_set_args(kt_ctx, argc > 1 ? argc - 1 : 0, (const char *const *)(argc > 1 ? argv + 1 : NULL)) != 0 || kt_ctx_inherit_env(kt_ctx) != 0) {{\n\
             \x20       fprintf(stderr, \"Ker: failed to allocate context\\n\");\n\
             \x20       if (kt_ctx) kt_ctx_free(kt_ctx);\n\
             \x20       return 3;\n\
             \x20   }}\n\
             \x20   KtMainFrame kt_frame;\n\
             \x20   memset(&kt_frame, 0, sizeof(kt_frame));\n\
             \x20   int32_t kt_st = kt_ctx_run(kt_ctx, kt_main_thunk, &kt_frame);\n\
             \x20   if (kt_st == K_OK) {{"
        );

        match ret_rep {
            Rep::Unit => {
                self.out.push_str("        printf(\"()\\n\");\n");
            }
            Rep::I64 => {
                self.out
                    .push_str("        printf(\"%\" PRId64 \"\\n\", kt_frame.result);\n");
            }
            Rep::I32 => {
                self.out
                    .push_str("        printf(\"%\" PRId32 \"\\n\", kt_frame.result);\n");
            }
            Rep::U8 | Rep::U16 => {
                self.out
                    .push_str("        printf(\"%u\\n\", (unsigned)kt_frame.result);\n");
            }
            Rep::I8 | Rep::I16 => {
                self.out
                    .push_str("        printf(\"%d\\n\", (int)kt_frame.result);\n");
            }
            Rep::U32 | Rep::Char => {
                self.out
                    .push_str("        printf(\"%\" PRIu32 \"\\n\", kt_frame.result);\n");
            }
            Rep::U64 => {
                self.out
                    .push_str("        printf(\"%\" PRIu64 \"\\n\", kt_frame.result);\n");
            }
            Rep::Bool => {
                self.out.push_str(
                    "        printf(\"%s\\n\", kt_frame.result ? \"true\" : \"false\");\n",
                );
            }
            Rep::F64 => {
                self.out
                    .push_str("        printf(\"%.17g\\n\", kt_frame.result);\n");
            }
            Rep::F32 => {
                self.out
                    .push_str("        printf(\"%.9g\\n\", (double)kt_frame.result);\n");
            }
            Rep::Pod(l) => {
                if self.lir.layouts[l.index()].kind == LayoutKind::Dual {
                    self.out.push_str(
                        "        printf(\"Dual(%.17g, %.17g)\\n\", kt_frame.result.primal, kt_frame.result.tangent);\n",
                    );
                } else {
                    let _ = writeln!(self.out, "        printf(\"Pod<{}>\\n\");", l.0);
                }
            }
            Rep::Ref(l) => {
                let _ = writeln!(
                    self.out,
                    "        printf(\"Ref<{}>(tag=%u)\\n\", kt_frame.result ? (unsigned)kt_frame.result->tag : 0U);",
                    l.0
                );
                if sig.result.mode == Mode::Owned {
                    self.out.push_str("        kt_drop(kt_ctx, kt_frame.result);\n");
                }
            }
            Rep::Erased => {
                self.out.push_str(
                    "        switch (kt_frame.result.tag) {\n\
                     \x20       case KT_UNIT: printf(\"()\\n\"); break;\n\
                     \x20       case KT_INT: printf(\"%\" PRId64 \"\\n\", kt_frame.result.u.i); break;\n\
                     \x20       case KT_FLOAT: printf(\"%.17g\\n\", kt_frame.result.u.f); break;\n\
                     \x20       case KT_REF: printf(\"ErasedRef(desc=%u)\\n\", kt_frame.result.u.p ? kt_frame.result.u.p->desc_id : 0U); break;\n\
                     \x20       default: printf(\"Erased(tag=%\" PRIu64 \")\\n\", kt_frame.result.tag); break;\n\
                     \x20       }\n",
                );
                if sig.result.mode == Mode::Owned {
                    self.out
                        .push_str("        kt_value_drop(kt_ctx, kt_frame.result);\n");
                }
            }
            Rep::FnPtr(s) => {
                let _ = writeln!(self.out, "        printf(\"FnPtr<{}>\\n\");", s.0);
            }
            Rep::Evidence | Rep::Prompt | Rep::Token(_) => {
                self.out.push_str("        printf(\"ok\\n\");\n");
            }
        }

        self.out.push_str(
            "        if (getenv(\"KER_PRINT_STATS\")) {\n\
             \x20           KtStats kt_s = kt_stats(kt_ctx);\n\
             \x20           fprintf(stderr, \"KER_STATS allocations=%\" PRIu64 \" reuses=%\" PRIu64 \" frees=%\" PRIu64 \" live_blocks=%\" PRIu64 \"\\n\",\n\
             \x20                   kt_s.allocations, kt_s.reuses, kt_s.frees, kt_s.live_blocks);\n\
             \x20       }\n\
             \x20       kt_ctx_free(kt_ctx);\n\
             \x20       return 0;\n\
             \x20   }\n\
             \x20   if (kt_st == K_TRAP) {\n\
             \x20       uint32_t kt_code = 0U, kt_span = 0U;\n\
             \x20       const char *kt_msg = NULL;\n\
             \x20       (void)kt_ctx_error(kt_ctx, &kt_code, &kt_span, &kt_msg);\n\
             \x20       fprintf(stderr, \"Ker trap %u at %u: %s\\n\", kt_code, kt_span, kt_msg ? kt_msg : \"unknown\");\n\
             \x20       kt_ctx_free(kt_ctx);\n\
             \x20       return 3;\n\
             \x20   }\n\
             \x20   if (kt_st == K_ABORT) {\n\
             \x20       kt_ctx_abort_discard(kt_ctx);\n\
             \x20       fprintf(stderr, \"Ker unhandled abort\\n\");\n\
             \x20       kt_ctx_free(kt_ctx);\n\
             \x20       return 1;\n\
             \x20   }\n\
             \x20   kt_ctx_free(kt_ctx);\n\
             \x20   return 2;\n\
             }\n",
        );
    }
}

/// How a frame holds a saved value.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SavedKind {
    /// Copied bits (scalars, Pods, function pointers, borrowed pointers).
    Plain,
    /// An owned refcounted heap object.
    OwnedRef,
    /// An owned linear directory handle (resumable once).
    OwnedDir,
    /// An owned `KtValue`.
    OwnedErased,
}

impl Emitter<'_> {
    fn saved_kind(&self, fun: &Fun, v: V) -> SavedKind {
        let val = fun.vals[v.index()];
        if val.mode != Mode::Owned {
            return SavedKind::Plain;
        }
        match val.rep {
            r @ Rep::Ref(_) if self.lir.rt_obj_of(r) == Some(RtObj::Dir) => SavedKind::OwnedDir,
            Rep::Ref(_) => SavedKind::OwnedRef,
            Rep::Erased => SavedKind::OwnedErased,
            _ => SavedKind::Plain,
        }
    }

    /// The capture container slots of `prompt`'s handler, if it has one.
    fn prompt_cap_reps(&self, fun: &Fun, prompt: V) -> Option<(HandlerId, Vec<Rep>)> {
        let hid = self.prompt_caps_handler(fun, prompt)?;
        Some((hid, self.handler_caps.get(&hid).cloned().unwrap_or_default()))
    }

    fn fin_sites_on(fun: &Fun, arm_site_map: &BTreeMap<(usize, usize), usize>, prompt: V) -> Vec<usize> {
        let mut out = Vec::new();
        for (&(bi, ii), &sid) in arm_site_map {
            if let Op::ArmFinally(p, _, _) = &fun.blocks[bi].insts[ii].1 {
                if *p == prompt {
                    out.push(sid);
                }
            }
        }
        out
    }

    /// File-scope declarations of a frame function: one payload struct per
    /// site, the finalizer boxes and the prototypes of its frame functions.
    fn emit_frame_decls(
        &mut self,
        fun: &Fun,
        fn_idx: usize,
        impl_name: &str,
        ff: &FrameFn,
        fin_sites: &[FinSite],
    ) -> Result<(), Vec<String>> {
        let sig = &self.lir.sigs[fun.sig.index()];
        if matches!(sig.result.rep, Rep::Evidence | Rep::Prompt | Rep::Token(_) | Rep::FnPtr(_)) {
            return Err(vec![format!(
                "E_NATIVE_UNSUPPORTED: a function returning {:?} that a yield may pass through",
                sig.result.rep
            )]);
        }
        for (i, site) in ff.sites.iter().enumerate() {
            let _ = writeln!(self.out, "typedef struct {{\n    uint64_t kt_pad;");
            for &v in &site.saved {
                let cty = self.c_type(fun.vals[v.index()].rep);
                let _ = writeln!(self.out, "    {cty} v{};", v.0);
            }
            for &v in &site.foreign_prompts {
                let _ = writeln!(self.out, "    uint64_t k{};", v.0);
            }
            for &(p, _) in &site.prompts {
                let _ = writeln!(self.out, "    KtPromptSaved ps{};", p.0);
                if let Some((_, reps)) = self.prompt_cap_reps(fun, p) {
                    for (j, r) in reps.iter().enumerate() {
                        let cty = self.c_type(*r);
                        let _ = writeln!(self.out, "    {cty} c{}_{j};", p.0);
                    }
                }
                let _ = writeln!(self.out, "    KtContFrame *b{};", p.0);
            }
            let _ = writeln!(self.out, "}} KtFr_{fn_idx}_{i};");
        }
        // Finalizer boxes: a `finally` env moved into a rc-managed object
        // when its prompt is suspended, shared by every resumed copy so the
        // clause runs once per dynamic entry. Each activation that resumes
        // the frame runs it through its own `KtFinAct` (rc2 Neon): a shallow
        // copy of the env with this activation's evidence and prompt, so a
        // resumed copy never re-points the shared box at its own frame.
        for site in fin_sites {
            let s = site.id;
            let _ = writeln!(
                self.out,
                "typedef struct {{\n    uint32_t done;\n    KtFinEnv_{fn_idx}_{s} env;\n}} KtFinBox_{fn_idx}_{s};\n\
                 typedef struct {{\n    KtContFrame *box;\n    KtFinEnv_{fn_idx}_{s} env;\n}} KtFinAct_{fn_idx}_{s};"
            );
            let arg_exprs: Vec<String> = (0..site.args.len()).map(|ai| format!("kt_env->a{ai}")).collect();
            let call_expr =
                self.emit_call_expr_with_args(&site.target, &arg_exprs, Some("kt_env->callee"), 0)?;
            let _ = writeln!(
                self.out,
                "KT_MAYBE_UNUSED static void kt_finbox_tramp_{fn_idx}_{s}(KtCtx *kt_ctx, void *kt_raw) {{\n\
                 \x20   KtFinAct_{fn_idx}_{s} *kt_act = (KtFinAct_{fn_idx}_{s} *)kt_raw;\n\
                 \x20   KtFinBox_{fn_idx}_{s} *kt_b = (KtFinBox_{fn_idx}_{s} *)kt_cont_frame_payload(kt_act->box);\n\
                 \x20   if (kt_b->done) {{\n        return;\n    }}\n\
                 \x20   kt_b->done = 1U;\n\
                 \x20   KtFinEnv_{fn_idx}_{s} *kt_env = &kt_act->env;\n\
                 \x20   (void)kt_env;\n\
                 \x20   (void)({call_expr});\n}}"
            );
            let _ = writeln!(
                self.out,
                "KT_MAYBE_UNUSED static void kt_finbox_drop_{fn_idx}_{s}(KtCtx *kt_ctx, KtContFrame *kt_f) {{\n\
                 \x20   KtFinBox_{fn_idx}_{s} *kt_b = (KtFinBox_{fn_idx}_{s} *)kt_cont_frame_payload(kt_f);\n\
                 \x20   (void)kt_ctx;\n\
                 \x20   if (kt_b->done) {{\n        return;\n    }}\n\
                 \x20   kt_b->done = 1U;"
            );
            for (ai, a) in site.args.iter().enumerate() {
                match self.saved_kind(fun, *a) {
                    SavedKind::OwnedRef => {
                        let _ = writeln!(self.out, "    kt_drop(kt_ctx, kt_b->env.a{ai});");
                    }
                    SavedKind::OwnedDir => {
                        let _ = writeln!(
                            self.out,
                            "    kt_dir_close(kt_ctx, (KtDir *)(void *)kt_b->env.a{ai});"
                        );
                    }
                    SavedKind::OwnedErased => {
                        let _ = writeln!(self.out, "    kt_value_drop(kt_ctx, kt_b->env.a{ai});");
                    }
                    SavedKind::Plain => {}
                }
            }
            self.out.push_str("}\n");
        }
        let ret = self.c_type(sig.result.rep);
        let mut params = String::from("KtCtx *kt_ctx");
        for &pv in &fun.blocks[fun.entry.index()].params {
            let cty = self.c_type(fun.vals[pv.index()].rep);
            let _ = write!(params, ", {cty} kt_v_{}", pv.0);
        }
        let _ = writeln!(
            self.out,
            "KT_MAYBE_UNUSED static {ret} {impl_name}({params}, KtContFrame *kt_rf, KtEvidence kt_rev, KtValue kt_rv, int kt_rmulti);\n\
             KT_MAYBE_UNUSED static KtValue kt_resume_{fn_idx}(KtCtx *, KtContFrame *, KtEvidence, KtPrompt *, KtValue, int);\n\
             KT_MAYBE_UNUSED static void kt_dropfr_{fn_idx}(KtCtx *, KtContFrame *);\n\
             KT_MAYBE_UNUSED static void kt_unwind_{fn_idx}(KtCtx *, KtContFrame *, KtEvidence);\n"
        );
        Ok(())
    }

    /// Moves prompt `q`'s finalizer, captures and state into the frame
    /// payload `kt_pl` and takes it off the prompt stack.
    fn emit_suspend_prompt(
        &mut self,
        fun: &Fun,
        fn_idx: usize,
        q: V,
        target: bool,
        fin_prompts: &BTreeSet<V>,
        fin_sites_q: &[usize],
    ) {
        let n = q.0;
        if fin_prompts.contains(&q) {
            let _ = writeln!(
                self.out,
                "        if (kt_fin_fn_{n} != NULL && kt_fin_box_{n} == NULL) {{"
            );
            for &s in fin_sites_q {
                let _ = writeln!(
                    self.out,
                    "            if (kt_fin_arg_{n} == (void *)&kt_fin_env_{s}) {{\n\
                     \x20               kt_fin_box_{n} = kt_cont_frame_new(kt_ctx, kt_finbox_noresume, NULL, kt_finbox_drop_{fn_idx}_{s}, UINT32_C({s}), 0U, (uint32_t)sizeof(KtFinBox_{fn_idx}_{s}));\n\
                     \x20               KtFinBox_{fn_idx}_{s} *kt_fbp = (KtFinBox_{fn_idx}_{s} *)kt_cont_frame_payload(kt_fin_box_{n});\n\
                     \x20               kt_fbp->done = 0U;\n\
                     \x20               kt_fbp->env = kt_fin_env_{s};\n\
                     \x20           }}"
                );
            }
            let _ = writeln!(
                self.out,
                "        }}\n\
                 \x20       if (kt_fin_fn_{n} == NULL && kt_fin_box_{n} != NULL) {{\n\
                 \x20           kt_drop(kt_ctx, &kt_fin_box_{n}->hdr);\n\
                 \x20           kt_fin_box_{n} = NULL;\n\
                 \x20       }}\n\
                 \x20       kt_pl->b{n} = kt_fin_box_{n};\n\
                 \x20       kt_fin_box_{n} = NULL;\n\
                 \x20       kt_fin_fn_{n} = NULL;\n\
                 \x20       kt_fin_arg_{n} = NULL;"
            );
        }
        if let Some((hid, reps)) = self.prompt_cap_reps(fun, q) {
            for (j, r) in reps.iter().enumerate() {
                let slot = format!("((KtPromptCaps_{} *)(void *)kt_v_{n})->c{j}", hid.0);
                let _ = writeln!(self.out, "        kt_pl->c{n}_{j} = {slot};");
                match r {
                    Rep::Ref(_) => {
                        let _ = writeln!(self.out, "        {slot} = NULL;");
                    }
                    Rep::Erased => {
                        let _ = writeln!(self.out, "        {slot} = kt_unit();");
                    }
                    _ => {}
                }
            }
        }
        let f = if target { "kt_prompt_suspend_target" } else { "kt_prompt_suspend" };
        let _ = writeln!(self.out, "        {f}(kt_ctx, kt_v_{n}, &kt_pl->ps{n});");
    }

    /// Suspension and resume code of every site, and the resume dispatch.
    #[allow(clippy::too_many_arguments)]
    fn emit_frame_tail(
        &mut self,
        fun: &Fun,
        fn_idx: usize,
        ff: &FrameFn,
        arm_site_map: &BTreeMap<(usize, usize), usize>,
        fin_prompts: &BTreeSet<V>,
        fin_sites: &[FinSite],
        own_prompts: &BTreeSet<V>,
    ) -> Result<(), Vec<String>> {
        let sig = &self.lir.sigs[fun.sig.index()];
        let zret = self.zero_expr(sig.result.rep);
        self.out.push_str("kt_resume_dispatch: ;\n    switch (kt_rf->pc) {\n");
        for (i, site) in ff.sites.iter().enumerate() {
            let _ = writeln!(self.out, "    case {}U: goto kt_rs_{};", 2 * i, 2 * i);
            if site.claim.is_some() {
                let _ = writeln!(self.out, "    case {}U: goto kt_rs_{};", 2 * i + 1, 2 * i + 1);
            }
        }
        let _ = writeln!(
            self.out,
            "    default: break;\n    }}\n    kt_trap(kt_ctx, KT_ERR_INVALID, 0U, \"internal: continuation frame pc\");"
        );
        let block_prompts = compute_block_prompts(fun);
        for (i, site) in ff.sites.iter().enumerate() {
            let unw = if site.prompts.is_empty() {
                "NULL".to_string()
            } else {
                format!("kt_unwind_{fn_idx}")
            };
            let mut flag_names: Vec<&str> = Vec::new();
            if !site.prompts.is_empty() {
                flag_names.push("KT_FRAME_FLAG_PROMPT");
                if site.prompts.iter().any(|(p, _)| fin_prompts.contains(p)) {
                    flag_names.push("KT_FRAME_FLAG_FINALLY");
                }
            }
            flag_names.push("KT_FRAME_FLAG_CANCEL");
            if site.owns_cont {
                flag_names.push("KT_FRAME_FLAG_OWNS_CONT");
            }
            let flags = if flag_names.len() == 1 {
                format!("(uint32_t){}", flag_names[0])
            } else {
                format!("(uint32_t)({})", flag_names.join(" | "))
            };
            let pl_ty = format!("KtFr_{fn_idx}_{i}");
            // ---- suspension
            let _ = writeln!(self.out, "kt_ys_{i}: ;");
            for claim_path in [true, false] {
                let claim = match (&site.claim, claim_path) {
                    (Some(c), true) => Some(c),
                    (_, true) => continue,
                    _ => None,
                };
                let pc = 2 * i + usize::from(claim.is_some());
                if let Some((p, _, _)) = claim {
                    let _ = writeln!(
                        self.out,
                        "    if (kt_yield_pending(kt_ctx, kt_v_{}, NULL, NULL)) {{",
                        p.0
                    );
                } else {
                    self.out.push_str("    {\n");
                }
                let _ = writeln!(
                    self.out,
                    "        KtContFrame *kt_yf = kt_cont_frame_new(kt_ctx, kt_resume_{fn_idx}, {unw}, kt_dropfr_{fn_idx}, UINT32_C({pc}), {flags}, (uint32_t)sizeof({pl_ty}));\n\
                     \x20       {pl_ty} *kt_pl = ({pl_ty} *)kt_cont_frame_payload(kt_yf);\n\
                     \x20       (void)kt_pl;"
                );
                for &v in &site.saved {
                    let _ = writeln!(self.out, "        kt_pl->v{0} = kt_v_{0};", v.0);
                    let keep = claim.is_some_and(|(_, _, live)| live.contains(&v));
                    if keep {
                        match self.saved_kind(fun, v) {
                            SavedKind::OwnedRef => {
                                let _ = writeln!(self.out, "        kt_retain(kt_ctx, kt_v_{});", v.0);
                            }
                            SavedKind::OwnedErased => {
                                let _ = writeln!(self.out, "        kt_value_retain(kt_ctx, kt_v_{});", v.0);
                            }
                            SavedKind::OwnedDir => {
                                return Err(vec![
                                    "E_NATIVE_UNSUPPORTED: a directory handle live in a handler clause across a captured continuation".into(),
                                ]);
                            }
                            SavedKind::Plain => {}
                        }
                    }
                }
                for &t in &site.tokens {
                    let keep = claim.is_some_and(|(_, _, live)| live.contains(&t));
                    if !keep {
                        let _ = writeln!(
                            self.out,
                            "        kt_free_token(kt_ctx, kt_v_{0});\n        kt_v_{0} = NULL;",
                            t.0
                        );
                    }
                }
                for &v in &site.foreign_prompts {
                    let _ = writeln!(self.out, "        kt_pl->k{0} = kt_v_{0}->label_key;", v.0);
                }
                for (q, _) in site.prompts.iter().rev() {
                    let target = claim.is_some_and(|(p, _, _)| p == q);
                    let fsq = Self::fin_sites_on(fun, arm_site_map, *q);
                    self.emit_suspend_prompt(fun, fn_idx, *q, target, fin_prompts, &fsq);
                }
                self.out.push_str("        kt_yield_push_frame(kt_ctx, kt_yf);\n");
                if let Some((p, ab, _)) = claim {
                    let _ = writeln!(
                        self.out,
                        "        if (kt_pl->ps{0}.occupied) {{\n\
                         \x20           kt_ystate_{0} = kt_pl->ps{0}.state_slot;\n\
                         \x20           kt_value_retain(kt_ctx, kt_ystate_{0});\n\
                         \x20       }}\n\
                         \x20       goto kt_bb_{ab};\n    }}",
                        p.0
                    );
                } else {
                    let _ = writeln!(self.out, "        return {zret};\n    }}");
                }
            }
            // ---- resume (and unwind)
            for claim_path in [false, true] {
                if claim_path && site.claim.is_none() {
                    continue;
                }
                let pc = 2 * i + usize::from(claim_path);
                let _ = writeln!(
                    self.out,
                    "kt_rs_{pc}: {{\n\
                     \x20   {pl_ty} *kt_pl = ({pl_ty} *)kt_cont_frame_payload(kt_rf);\n\
                     \x20   (void)kt_pl;"
                );
                for &p in own_prompts {
                    if self.prompt_caps_handler(fun, p).is_some() {
                        let _ = writeln!(self.out, "    kt_v_{0} = &kt_p_{0}.p;", p.0);
                    } else {
                        let _ = writeln!(self.out, "    kt_v_{0} = &kt_p_{0};", p.0);
                    }
                }
                if let Some(e) = site.entry_ev {
                    let _ = writeln!(self.out, "    kt_v_{} = kt_rev;", e.0);
                }
                for &(b, ii) in &site.replay {
                    let (outs, op, span) = &fun.blocks[b].insts[ii];
                    let mut active = block_prompts[b].clone();
                    for (_, op2, _) in &fun.blocks[b].insts[..ii] {
                        match op2 {
                            Op::PushPrompt { prompt, handler, .. } => active.push((*prompt, *handler)),
                            Op::PopPrompt(_) => {
                                active.pop();
                            }
                            _ => {}
                        }
                    }
                    match op {
                        Op::PushPrompt {
                            prompt,
                            outer_evidence,
                            ..
                        } => {
                            let n = prompt.0;
                            let _ = writeln!(
                                self.out,
                                "    kt_prompt_restore(kt_ctx, kt_v_{n}, &kt_pl->ps{n}, kt_v_{}, kt_rmulti == 1);",
                                outer_evidence.0
                            );
                            if let Some((hid, reps)) = self.prompt_cap_reps(fun, *prompt) {
                                for (j, r) in reps.iter().enumerate() {
                                    let slot = format!("((KtPromptCaps_{} *)(void *)kt_v_{n})->c{j}", hid.0);
                                    let _ = writeln!(self.out, "    {slot} = kt_pl->c{n}_{j};");
                                    match r {
                                        Rep::Ref(_) => {
                                            let _ = writeln!(
                                                self.out,
                                                "    if (kt_rmulti == 1) {{\n        if ({slot} != NULL) {{\n            kt_retain(kt_ctx, (KtHeader *)(void *){slot});\n        }}\n    }} else {{\n        kt_pl->c{n}_{j} = NULL;\n    }}"
                                            );
                                        }
                                        Rep::Erased => {
                                            let _ = writeln!(
                                                self.out,
                                                "    if (kt_rmulti == 1) {{\n        kt_value_retain(kt_ctx, {slot});\n    }} else {{\n        kt_pl->c{n}_{j} = kt_unit();\n    }}"
                                            );
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            if claim_path && site.claim.as_ref().is_some_and(|(p, _, _)| p == prompt) {
                                let _ = writeln!(
                                    self.out,
                                    "    if (kt_rmulti != 2) {{\n\
                                     \x20       KtValue kt_nst = kt_unit();\n\
                                     \x20       if (kt_cont_take_resume_state(kt_ctx, &kt_nst)) {{\n\
                                     \x20           if (kt_v_{n}->occupied) {{\n\
                                     \x20               kt_value_drop(kt_ctx, kt_v_{n}->state_slot);\n\
                                     \x20           }}\n\
                                     \x20           kt_v_{n}->state_slot = kt_nst;\n\
                                     \x20           kt_v_{n}->occupied = 1U;\n\
                                     \x20       }}\n\
                                     \x20   }}"
                                );
                            }
                        }
                        _ => {
                            let mut act = active.clone();
                            self.emit_op(
                                fun,
                                fn_idx,
                                b,
                                ii,
                                outs,
                                op,
                                span.0,
                                arm_site_map,
                                fin_prompts,
                                &mut act,
                            )?;
                        }
                    }
                }
                // Finalizer boxes, run through this activation's evidence and
                // prompt (never written into the shared box).
                for (q, _) in &site.prompts {
                    if !fin_prompts.contains(q) {
                        continue;
                    }
                    let n = q.0;
                    let _ = writeln!(
                        self.out,
                        "    kt_fin_box_{n} = kt_pl->b{n};\n\
                         \x20   if (kt_fin_box_{n} != NULL) {{\n\
                         \x20       if (kt_rmulti == 1) {{\n\
                         \x20           kt_retain(kt_ctx, &kt_fin_box_{n}->hdr);\n\
                         \x20       }} else {{\n\
                         \x20           kt_pl->b{n} = NULL;\n\
                         \x20       }}\n\
                         \x20       kt_fin_arg_{n} = kt_fin_box_{n};\n\
                         \x20       switch (kt_fin_box_{n}->pc) {{"
                    );
                    for s in Self::fin_sites_on(fun, arm_site_map, *q) {
                        let _ = writeln!(
                            self.out,
                            "        case {s}U: {{\n\
                             \x20           KtFinBox_{fn_idx}_{s} *kt_fbp = (KtFinBox_{fn_idx}_{s} *)kt_cont_frame_payload(kt_fin_box_{n});\n\
                             \x20           kt_fin_act_{s}.box = kt_fin_box_{n};\n\
                             \x20           kt_fin_act_{s}.env = kt_fbp->env;\n\
                             \x20           kt_fin_arg_{n} = &kt_fin_act_{s};\n\
                             \x20           kt_fin_fn_{n} = kt_finbox_tramp_{fn_idx}_{s};"
                        );
                        let fsite = fin_sites.iter().find(|f| f.id == s).unwrap();
                        for (ai, a) in fsite.args.iter().enumerate() {
                            if matches!(fun.vals[a.index()].rep, Rep::Evidence | Rep::Prompt) {
                                let _ = writeln!(self.out, "            kt_fin_act_{s}.env.a{ai} = kt_v_{};", a.0);
                            }
                        }
                        self.out.push_str("            break;\n        }\n");
                    }
                    self.out.push_str("        default: break;\n        }\n    }\n");
                }
                let ev_arg = site
                    .ev_arg
                    .map(|e| format!("kt_v_{}", e.0))
                    .unwrap_or_else(|| "(KtEvidence)NULL".to_string());
                // Unwinding (kt_rmulti == 2) is a resume in cancel mode: the
                // innermost frame gets a cancel abort instead of a value, so
                // every frame leaves through its ordinary abort path (its
                // finally clauses innermost first, each prompt popped), and a
                // handler suspended here claims an abort aimed at it and
                // carries on, as in the reference evaluator.
                let _ = &zret;
                for &v in &site.saved {
                    let n = v.0;
                    match self.saved_kind(fun, v) {
                        SavedKind::Plain => {
                            let _ = writeln!(self.out, "    kt_v_{n} = kt_pl->v{n};");
                        }
                        SavedKind::OwnedRef => {
                            let _ = writeln!(
                                self.out,
                                "    kt_v_{n} = kt_pl->v{n};\n    if (kt_rmulti == 1) {{\n        kt_retain(kt_ctx, kt_v_{n});\n    }} else {{\n        kt_pl->v{n} = NULL;\n    }}"
                            );
                        }
                        SavedKind::OwnedErased => {
                            let _ = writeln!(
                                self.out,
                                "    kt_v_{n} = kt_pl->v{n};\n    if (kt_rmulti == 1) {{\n        kt_value_retain(kt_ctx, kt_v_{n});\n    }} else {{\n        kt_pl->v{n} = kt_unit();\n    }}"
                            );
                        }
                        SavedKind::OwnedDir => {
                            let _ = writeln!(
                                self.out,
                                "    if (kt_rmulti == 1) {{\n        kt_trap(kt_ctx, KT_ERR_CONT_CONSUMED, 0U, \"a directory handle cannot be resumed twice\");\n    }}\n    kt_v_{n} = kt_pl->v{n};\n    kt_pl->v{n} = NULL;"
                            );
                        }
                    }
                }
                for &t in &site.tokens {
                    let _ = writeln!(self.out, "    kt_v_{} = NULL;", t.0);
                }
                for &v in &site.foreign_prompts {
                    let _ = writeln!(
                        self.out,
                        "    kt_v_{0} = kt_prompt_find(kt_ctx, kt_pl->k{0}, (size_t)0U);\n    if (KT_UNLIKELY(kt_v_{0} == NULL)) {{\n        kt_trap(kt_ctx, KT_ERR_CONT_EXPIRED, 0U, \"a resumed continuation lost a handler it names\");\n    }}",
                        v.0
                    );
                }
                let _ = writeln!(
                    self.out,
                    "    {{\n        KtValue kt_r = kt_cont_frame_resume(kt_ctx, kt_rf->next, {ev_arg}, NULL, kt_rv, kt_rmulti);\n        if (KT_LIKELY(kt_ctx->status == K_OK)) {{"
                );
                match site.invoke_result {
                    Some(rep) => {
                        self.emit_kt_value_guard(rep, "kt_r", "resumed call result type/descriptor mismatch")?;
                        let cty = self.c_type(rep);
                        self.emit_consuming_unpack(&cty, "kt_ru", rep, "kt_r", "            ")?;
                        let _ = writeln!(self.out, "            kt_sr_{i} = kt_ru;");
                    }
                    None => {
                        let _ = writeln!(self.out, "            kt_pv_{i} = kt_r;");
                    }
                }
                let _ = writeln!(self.out, "        }}\n        goto kt_sp_{i};\n    }}\n}}");
            }
        }
        Ok(())
    }

    /// The frame site index of the terminator being emitted, if any.
    fn frame_site(&self) -> Option<usize> {
        self.frames
            .as_ref()
            .and_then(|(_, ff)| ff.site_of_block.get(&self.cur_block).copied())
    }

    /// The wrapper with the plain ABI, the resume, unwind and drop functions
    /// of a frame function.
    fn emit_frame_fns(
        &mut self,
        fun: &Fun,
        fn_idx: usize,
        cname: &str,
        impl_name: &str,
        plain_params: &str,
        ff: &FrameFn,
    ) -> Result<(), Vec<String>> {
        let sig = &self.lir.sigs[fun.sig.index()];
        let ret = self.c_type(sig.result.rep);
        let entry = &fun.blocks[fun.entry.index()].params;
        let pass: Vec<String> = entry.iter().map(|p| format!("kt_v_{}", p.0)).collect();
        let zeros: Vec<String> = entry
            .iter()
            .map(|p| self.zero_expr(fun.vals[p.index()].rep))
            .collect();
        let pass_s: String = pass.iter().map(|s| format!(", {s}")).collect();
        let zeros_s: String = zeros.iter().map(|s| format!(", {s}")).collect();
        let _ = writeln!(
            self.out,
            "KT_MAYBE_UNUSED static {ret} {cname}({plain_params}) {{\n    return {impl_name}(kt_ctx{pass_s}, NULL, (KtEvidence)NULL, kt_unit(), 0);\n}}"
        );
        let packed = self.pack_kt_value_expr(sig.result.rep, "kt_res")?;
        let _ = writeln!(
            self.out,
            "KT_MAYBE_UNUSED static KtValue kt_resume_{fn_idx}(KtCtx *kt_ctx, KtContFrame *kt_f, KtEvidence kt_ev, KtPrompt *kt_p, KtValue kt_v, int kt_multi) {{\n\
             \x20   (void)kt_p;\n\
             \x20   {ret} kt_res = {impl_name}(kt_ctx{zeros_s}, kt_f, kt_ev, kt_v, kt_multi == 2 ? 2 : (kt_multi ? 1 : 0));\n\
             \x20   if (kt_ctx->status != K_OK) {{\n        (void)kt_res;\n        return kt_unit();\n    }}\n\
             \x20   return {packed};\n}}\n\
             KT_MAYBE_UNUSED static void kt_unwind_{fn_idx}(KtCtx *kt_ctx, KtContFrame *kt_f, KtEvidence kt_ev) {{\n\
             \x20   (void){impl_name}(kt_ctx{zeros_s}, kt_f, kt_ev, kt_unit(), 2);\n}}\n\
             KT_MAYBE_UNUSED static void kt_dropfr_{fn_idx}(KtCtx *kt_ctx, KtContFrame *kt_f) {{\n\
             \x20   (void)kt_ctx;\n\
             \x20   switch (kt_f->pc >> 1) {{"
        );
        for (i, site) in ff.sites.iter().enumerate() {
            let _ = writeln!(
                self.out,
                "    case {i}U: {{\n        KtFr_{fn_idx}_{i} *kt_pl = (KtFr_{fn_idx}_{i} *)kt_cont_frame_payload(kt_f);\n        (void)kt_pl;"
            );
            for &v in &site.saved {
                let n = v.0;
                match self.saved_kind(fun, v) {
                    SavedKind::OwnedRef => {
                        let _ = writeln!(
                            self.out,
                            "        if (kt_pl->v{n} != NULL) {{\n            kt_drop(kt_ctx, kt_pl->v{n});\n        }}"
                        );
                    }
                    SavedKind::OwnedDir => {
                        let _ = writeln!(
                            self.out,
                            "        if (kt_pl->v{n} != NULL) {{\n            kt_dir_close(kt_ctx, (KtDir *)(void *)kt_pl->v{n});\n        }}"
                        );
                    }
                    SavedKind::OwnedErased => {
                        let _ = writeln!(self.out, "        kt_value_drop(kt_ctx, kt_pl->v{n});");
                    }
                    SavedKind::Plain => {}
                }
            }
            for &(p, _) in &site.prompts {
                let n = p.0;
                let _ = writeln!(self.out, "        kt_prompt_saved_drop(kt_ctx, &kt_pl->ps{n});");
                if let Some((_, reps)) = self.prompt_cap_reps(fun, p) {
                    for (j, r) in reps.iter().enumerate() {
                        match r {
                            Rep::Ref(_) => {
                                let _ = writeln!(
                                    self.out,
                                    "        if (kt_pl->c{n}_{j} != NULL) {{\n            kt_drop(kt_ctx, (KtHeader *)(void *)kt_pl->c{n}_{j});\n        }}"
                                );
                            }
                            Rep::Erased => {
                                let _ = writeln!(self.out, "        kt_value_drop(kt_ctx, kt_pl->c{n}_{j});");
                            }
                            _ => {}
                        }
                    }
                }
                let _ = writeln!(
                    self.out,
                    "        if (kt_pl->b{n} != NULL) {{\n            kt_drop(kt_ctx, &kt_pl->b{n}->hdr);\n        }}"
                );
            }
            self.out.push_str("        break;\n    }\n");
        }
        self.out.push_str("    default: break;\n    }\n}\n\n");
        Ok(())
    }
}

/// v0.3 continuations: one call site of a frame function where a yield can
/// pass (an `Invoke` or a `Perform`). A yield there saves the site's frame:
/// the values live across the call, the prompts pushed in this function, and
/// how to rebuild the evidence the rest of the function runs under.
struct FrameSite {
    /// `Invoke` (the callee's result rep) or `Perform` (`None`).
    invoke_result: Option<Rep>,
    /// Values saved in the frame (live across the call; never evidence,
    /// this function's own prompts or reuse tokens).
    saved: Vec<V>,
    /// Reuse tokens live across the call: freed at suspension.
    tokens: Vec<V>,
    /// Prompt values of callers live across the call: re-found by label key.
    foreign_prompts: Vec<V>,
    /// Prompts active at the call, outermost first.
    prompts: Vec<(V, HandlerId)>,
    /// The handler prompt (outermost here) whose yields this function claims,
    /// the block that claims them, and the values live there.
    claim: Option<(V, usize, BTreeSet<V>)>,
    /// Evidence the call hands its callee.
    ev_arg: Option<V>,
    /// Evidence definitions and prompt pushes replayed on resume, in program order.
    replay: Vec<(usize, usize)>,
    /// The entry evidence parameter (rebound to the resume evidence).
    entry_ev: Option<V>,
    /// A clause's own detached continuation is saved in the frame: it may
    /// still owe `finally` hooks that only its clause's end runs, so a
    /// cancelled chain holding this frame must be resumed in cancel mode,
    /// never just dropped (`KT_FRAME_FLAG_OWNS_CONT`).
    owns_cont: bool,
}

/// The yield sites of a frame function.
struct FrameFn {
    sites: Vec<FrameSite>,
    site_of_block: BTreeMap<usize, usize>,
}

/// Is `fun` a frame function: in a program that claims yields, one that may
/// see a yield pass through one of its calls?
/// v0.3: when instruction `ii` of block `bi` takes a scalar handler state
/// that the same block resumes with a scalar state before anything that
/// could re-enter the handler or unwind through it (only constants, pure
/// primitives, field reads and borrows between), the index of that resume.
/// The pair then leaves the state in its cell: a trap in between leaves the
/// old state there, which is safe to drop because it is a scalar.
fn state_pair(fun: &Fun, bi: usize, ii: usize) -> Option<usize> {
    let insts = &fun.blocks[bi].insts;
    let (outs, Op::PromptTake(_, prompt), _) = insts.get(ii)? else { return None };
    let scalar = |v: V| {
        let r = fun.vals[v.index()].rep;
        r.is_int_scalar() || matches!(r, Rep::F64 | Rep::F32 | Rep::Unit)
    };
    if !outs.first().is_some_and(|&v| scalar(v)) {
        return None;
    }
    let take_rep = fun.vals[outs[0].index()].rep;
    for (j, (_, op, _)) in insts.iter().enumerate().skip(ii + 1) {
        match op {
            Op::PromptResume { prompt: p, state, .. } if p == prompt => {
                return state.is_some_and(|s| scalar(s) && fun.vals[s.index()].rep == take_rep).then_some(j);
            }
            Op::Const(_) | Op::Pure(..) | Op::Field(..) | Op::Borrow(_) => {}
            _ => return None,
        }
    }
    None
}

/// v0.3 tail handler specialization: a handler clause body small and plain
/// enough to inline into every perform site that calls it directly (only
/// state access, pure primitives and local control flow: no calls, prompts
/// or `setjmp`, so a C compiler can always honor `always_inline`).
fn inline_clause(lir: &Lir, sym: &Sym) -> bool {
    let is_clause = lir.handlers.iter().any(|h| h.clauses.contains(sym));
    let Some(fun) = lir.funcs.get(sym) else { return false };
    let direct = lir.sigs[fun.sig.index()].params.get(1) == Some(&Val::copy(Rep::Prompt));
    is_clause
        && direct
        && fun.blocks.len() <= 4
        && fun.blocks.iter().all(|b| {
            b.insts.len() <= 24
                && b.insts.iter().all(|(_, op, _)| {
                    matches!(
                        op,
                        Op::Const(_) | Op::Pure(..) | Op::Field(..) | Op::Borrow(_) | Op::PromptTake(..) | Op::PromptResume { .. }
                    )
                })
                && matches!(b.end.0, Term::Return(_) | Term::Jump(_) | Term::Branch(..) | Term::Switch(..) | Term::Trap(..))
        })
}

/// Whether block `bi`'s perform caches its prompt lookup: its evidence is
/// an entry parameter (fixed for the activation) and the function saves no
/// continuation frames.
fn perform_ic(fun: &Fun, bi: usize, frames: bool) -> bool {
    !frames
        && matches!(&fun.blocks[bi].end.0, Term::Perform { evidence, .. }
            if fun.blocks[fun.entry.index()].params.contains(evidence))
}

/// v0.3 indirect tail calls. A function joins the trampoline set when it
/// makes a tail call through a closure, or a direct tail call into a member;
/// each such call then returns a request to the driver loop instead of
/// growing the C stack. Frame (yield) functions, TRMC functions and those
/// whose parameters don't fit a request word stay plain.
/// rc2 (Fable H5): the single check behind `@tco`, on the LIR the emitter
/// compiles. Every call an `@tco` function makes to a function of its own
/// recursive cycle must have become a loop: a jump (`form_tail_loops`), a
/// tail-recursion-modulo-cons or unique-parameter self loop
/// (`emitter_loop_sites`), or a tail request of the trampoline
/// (`compute_tail_bounce`). rc4 (Fable H2): so must every such call made by
/// the other members of that cycle. Returns each violating `@tco` function,
/// the cycle member whose call is not a loop (when it is not the function
/// itself), and a reason.
pub fn tco_violations(lir: &Lir) -> Vec<(Sym, Option<Sym>, String)> {
    if lir.tco.is_empty() {
        return Vec::new();
    }
    let yielding = crate::tco::yielding_funcs(&lir.funcs, &lir.layouts, &lir.handlers);
    let (bounce, _) = compute_tail_bounce(lir, &yielding);
    let callees = |fun: &Fun| -> BTreeSet<Sym> {
        let mut out = BTreeSet::new();
        for b in &fun.blocks {
            for (_, op, _) in &b.insts {
                if let Op::Call(Target::Direct(g), _) = op {
                    out.insert(g.clone());
                }
            }
            match &b.end.0 {
                Term::Invoke { callee: Target::Direct(g), .. } | Term::TailCall(Target::Direct(g), _) => {
                    out.insert(g.clone());
                }
                _ => {}
            }
        }
        out
    };
    let graph: BTreeMap<&Sym, BTreeSet<Sym>> = lir.funcs.iter().map(|(s, f)| (s, callees(f))).collect();
    let reach = |from: &Sym| -> BTreeSet<Sym> {
        let mut seen = BTreeSet::new();
        let mut stack: Vec<Sym> = graph.get(from).map(|c| c.iter().cloned().collect()).unwrap_or_default();
        while let Some(s) = stack.pop() {
            if seen.insert(s.clone()) {
                stack.extend(graph.get(&s).into_iter().flatten().cloned());
            }
        }
        seen
    };
    // The loop sites `emit_function` keeps: none in a function that saves
    // continuation frames or is a trampoline step.
    let yield_program = lir.funcs.values().any(|fun| fun.blocks.iter().any(|b| matches!(b.end.0, Term::ClaimYield { .. })));
    // Why `m` (an `@tco` function or a member of its recursive cycle, as
    // judged by `cycle`) makes a call into the cycle that is not a loop.
    let violation = |m: &Sym, fun: &Fun, cycle: &dyn Fn(&Sym) -> bool| -> Option<&'static str> {
        let looped = if bounce.contains(m) || (yield_program && needs_frames(lir, fun, &yielding, m)) {
            Vec::new()
        } else {
            crate::tco::emitter_loop_sites(fun, m, &lir.sigs, &lir.layouts)
        };
        let covered = |b: usize, inst: Option<usize>| looped.iter().any(|s| s.block.index() == b && s.inst == inst);
        for (bi, b) in fun.blocks.iter().enumerate() {
            for (ii, (_, op, _)) in b.insts.iter().enumerate() {
                if let Op::Call(Target::Direct(g), _) = op {
                    if cycle(g) && !covered(bi, Some(ii)) {
                        return Some("a recursive call was not compiled as a loop");
                    }
                }
            }
            match &b.end.0 {
                Term::Invoke { callee: Target::Direct(g), .. } if cycle(g) && !covered(bi, None) => {
                    return Some("a recursive call was not compiled as a loop");
                }
                // rc3 (Fable H1): a tail request needs both ends in the
                // trampoline; a callee outside it is a plain C call.
                Term::TailCall(Target::Direct(g), _) if cycle(g) && !(bounce.contains(m) && bounce.contains(g)) => {
                    return Some("a recursive tail call could not be compiled as a loop or a trampoline step");
                }
                _ => {}
            }
        }
        None
    };
    let mut out = Vec::new();
    for f in &lir.tco {
        let Some(fun) = lir.funcs.get(f) else { continue };
        // Its recursive cycle: in the call graph, or merged into it (rc4).
        let merged = lir.tail_cycles.get(f).cloned().unwrap_or_default();
        let from_f: BTreeSet<Sym> = reach(f).into_iter().chain(merged.iter().cloned()).collect();
        let cycle = |g: &Sym| merged.contains(g) || (from_f.contains(g) && reach(g).contains(f));
        if let Some(w) = violation(f, fun, &cycle) {
            out.push((f.clone(), None, w.to_string()));
            continue;
        }
        // rc4 (Fable H2): the guarantee covers the whole cycle. A member
        // that joins the trampoline gives its own TRMC or self loop up
        // (`compute_tail_bounce`), so that call would be plain C recursion.
        for g in from_f.iter().filter(|g| *g != f && cycle(g)) {
            let Some(gfun) = lir.funcs.get(g) else { continue };
            if let Some(w) = violation(g, gfun, &cycle) {
                out.push((f.clone(), Some(g.clone()), w.to_string()));
                break;
            }
        }
    }
    out
}

fn compute_tail_bounce(lir: &Lir, yielding: &BTreeSet<Sym>) -> (BTreeSet<Sym>, BTreeSet<Sig>) {
    let packs = |reps: &mut dyn Iterator<Item = Rep>| -> bool {
        let reps: Vec<Rep> = reps.collect();
        reps.len() <= crate::tco::TAIL_REQ_MAX_ARGS && reps.iter().all(|r| crate::tco::word_packable(*r))
    };
    let fits = |sym: &Sym, fun: &Fun| -> bool {
        let sig = &lir.sigs[fun.sig.index()];
        !needs_frames(lir, fun, yielding, sym) && packs(&mut sig.params.iter().map(|p| p.rep))
    };
    let clo_ok = |cs: &Sig| packs(&mut lir.sigs[cs.index()].params.iter().map(|p| p.rep));
    // Plain candidates have no loop sites of their own. A function with
    // loop sites (a TRMC or unique-parameter self loop) joins only a direct
    // tail cycle through an `@tco` function, and then gives its loop sites
    // up (rc3, Fable H1: the cycle's guarantee wins over a self loop).
    let mut cands: BTreeSet<Sym> = BTreeSet::new();
    let mut loopers: BTreeSet<Sym> = BTreeSet::new();
    for (s, f) in &lir.funcs {
        if !fits(s, f) {
            continue;
        }
        if crate::tco::emitter_loop_sites(f, s, &lir.sigs, &lir.layouts).is_empty() {
            cands.insert(s.clone());
        } else {
            loopers.insert(s.clone());
        }
    }
    let mut set: BTreeSet<Sym> = BTreeSet::new();
    let mut clo_sigs = BTreeSet::new();
    // A cycle of direct tail calls (a component `form_tail_loops` left
    // unmerged) runs through the trampoline: seed its members.
    let all: BTreeSet<&Sym> = cands.iter().chain(loopers.iter()).collect();
    let direct: BTreeMap<&Sym, BTreeSet<&Sym>> = all
        .iter()
        .map(|&s| {
            let gs = lir.funcs[s]
                .blocks
                .iter()
                .filter_map(|b| match &b.end.0 {
                    Term::TailCall(Target::Direct(g), _) if all.contains(g) => Some(g),
                    _ => None,
                })
                .collect();
            (s, gs)
        })
        .collect();
    let reach: BTreeMap<&Sym, BTreeSet<&Sym>> = all
        .iter()
        .map(|&s| {
            let mut seen: BTreeSet<&Sym> = BTreeSet::new();
            let mut stack: Vec<&Sym> = direct[s].iter().copied().collect();
            while let Some(g) = stack.pop() {
                if seen.insert(g) {
                    stack.extend(direct[g].iter().copied());
                }
            }
            (s, seen)
        })
        .collect();
    for &s in &all {
        if !reach[s].contains(s) {
            continue;
        }
        let tco_cycle = || reach[s].iter().any(|g| lir.tco.contains(*g) && reach[g].contains(s));
        if cands.contains(s) || tco_cycle() {
            set.insert(s.clone());
        }
    }
    // A looper left out cuts its cycle: members reached only through it
    // are no longer in a trampolined cycle.
    loop {
        let before = set.len();
        let keep: BTreeSet<Sym> = set
            .iter()
            .filter(|s| {
                let mut seen: BTreeSet<&Sym> = BTreeSet::new();
                let mut stack: Vec<&Sym> = direct[*s].iter().copied().filter(|g| set.contains(*g)).collect();
                while let Some(g) = stack.pop() {
                    if seen.insert(g) {
                        stack.extend(direct[g].iter().copied().filter(|h| set.contains(*h)));
                    }
                }
                seen.contains(*s) || cands.contains(*s)
            })
            .cloned()
            .collect();
        set = keep;
        if set.len() == before {
            break;
        }
    }
    for s in &cands {
        for b in &lir.funcs[s].blocks {
            if let Term::TailCall(Target::Closure(_, cs), _) = &b.end.0 {
                if clo_ok(cs) {
                    set.insert(s.clone());
                    clo_sigs.insert(*cs);
                }
            }
        }
    }
    loop {
        let mut changed = false;
        for s in &cands {
            if set.contains(s) {
                continue;
            }
            if lir.funcs[s].blocks.iter().any(|b| matches!(&b.end.0, Term::TailCall(Target::Direct(g), _) if set.contains(g))) {
                set.insert(s.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // A closure thunk joins only through its own tail calls; one that
    // does not is still reached through `kt_clo_call_<sig>`.
    (set, clo_sigs)
}

fn needs_frames(lir: &Lir, fun: &Fun, yielding: &BTreeSet<Sym>, me: &Sym) -> bool {
    // A function suspends when a yield can pass through it: either it can
    // abort and one of its calls may yield (the yield escapes to a caller's
    // handler), or it claims yields of its own prompt (a handler whose
    // `abort` status is fully discharged still captures its own body's
    // frame into the continuation).
    crate::tco::needs_frames(&lir.sigs, fun, yielding, me)
}

fn analyze_frames(lir: &Lir, fun: &Fun, own_prompts: &BTreeSet<V>) -> Result<FrameFn, Vec<String>> {
    use crate::lower_lir::{lir_op_uses, lir_term_uses};
    let n = fun.blocks.len();
    // Liveness at block entry.
    let mut live_in: Vec<BTreeSet<V>> = vec![BTreeSet::new(); n];
    loop {
        let mut changed = false;
        for bi in (0..n).rev() {
            let blk = &fun.blocks[bi];
            let mut live = BTreeSet::new();
            for s in term_succs(&blk.end.0) {
                let sb = &fun.blocks[s.index()];
                live.extend(live_in[s.index()].iter().filter(|v| !sb.params.contains(v)));
            }
            live.extend(lir_term_uses(&blk.end.0));
            for (outs, op, _) in blk.insts.iter().rev() {
                for o in outs {
                    live.remove(o);
                }
                live.extend(lir_op_uses(op));
            }
            for p in &blk.params {
                live.remove(p);
            }
            if live != live_in[bi] {
                live_in[bi] = live;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Definitions: Err((block, param index)) or Ok((block, inst)).
    let mut defs: BTreeMap<V, Result<(usize, usize), (usize, usize)>> = BTreeMap::new();
    for (bi, blk) in fun.blocks.iter().enumerate() {
        for (pi, p) in blk.params.iter().enumerate() {
            defs.insert(*p, Err((bi, pi)));
        }
        for (ii, (outs, _, _)) in blk.insts.iter().enumerate() {
            for o in outs {
                defs.insert(*o, Ok((bi, ii)));
            }
        }
    }
    // Reverse postorder (a dominator precedes what it dominates).
    let mut rpo_ix = vec![usize::MAX; n];
    {
        let mut post = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        let mut stack = vec![(fun.entry.index(), 0usize)];
        seen[fun.entry.index()] = true;
        while let Some((b, i)) = stack.pop() {
            let succs = term_succs(&fun.blocks[b].end.0);
            if i < succs.len() {
                stack.push((b, i + 1));
                let s = succs[i].index();
                if !seen[s] {
                    seen[s] = true;
                    stack.push((s, 0));
                }
            } else {
                post.push(b);
            }
        }
        for (k, b) in post.iter().rev().enumerate() {
            rpo_ix[*b] = k;
        }
    }
    let block_prompts = compute_block_prompts(fun);
    let mut push_site: BTreeMap<V, (usize, usize)> = BTreeMap::new();
    let mut arm_ev: BTreeMap<V, Vec<V>> = BTreeMap::new();
    for (bi, blk) in fun.blocks.iter().enumerate() {
        for (ii, (_, op, _)) in blk.insts.iter().enumerate() {
            match op {
                Op::PushPrompt { prompt, .. } => {
                    push_site.insert(*prompt, (bi, ii));
                }
                Op::ArmFinally(p, _, args) => {
                    arm_ev.entry(*p).or_default().extend(
                        args.iter().filter(|a| fun.vals[a.index()].rep == Rep::Evidence),
                    );
                }
                _ => {}
            }
        }
    }
    let mut claims: BTreeMap<V, usize> = BTreeMap::new();
    for (bi, blk) in fun.blocks.iter().enumerate() {
        if let Term::ClaimYield { prompt, .. } = &blk.end.0 {
            claims.insert(*prompt, bi);
        }
    }
    let clause_conts = clause_cont_values(lir, fun);
    let mut out = FrameFn {
        sites: Vec::new(),
        site_of_block: BTreeMap::new(),
    };
    for (bi, blk) in fun.blocks.iter().enumerate() {
        let (invoke_result, call_args): (Option<Rep>, &[V]) = match &blk.end.0 {
            Term::Invoke { callee, args, .. } => {
                let sig = match callee {
                    Target::Direct(s) => lir.sigs[lir.funcs[s].sig.index()].clone(),
                    Target::Extern(s) => lir.sigs[lir.externs[s].index()].clone(),
                    Target::Indirect(_, s) | Target::Closure(_, s) => lir.sigs[s.index()].clone(),
                    Target::Prim(p) => match primitive(*p) {
                        Some(pr) => pr.sig,
                        None => return Err(vec![format!("unknown primitive {p:?}")]),
                    },
                };
                (Some(sig.result.rep), args.as_slice())
            }
            Term::Perform { .. } => (None, &[]),
            _ => continue,
        };
        if rpo_ix[bi] == usize::MAX {
            continue;
        }
        let mut prompts = block_prompts[bi].clone();
        for (_, op, _) in &blk.insts {
            match op {
                Op::PushPrompt { prompt, handler, .. } => prompts.push((*prompt, *handler)),
                Op::PopPrompt(_) => {
                    prompts.pop();
                }
                _ => {}
            }
        }
        let mut across = BTreeSet::new();
        for e in term_edges(&blk.end.0) {
            let sb = &fun.blocks[e.0.index()];
            across.extend(live_in[e.0.index()].iter().filter(|v| !sb.params.contains(v)));
            across.extend(e.1.iter().copied());
        }
        let mut site = FrameSite {
            invoke_result,
            saved: Vec::new(),
            tokens: Vec::new(),
            foreign_prompts: Vec::new(),
            prompts: prompts.clone(),
            claim: None,
            ev_arg: call_args
                .iter()
                .copied()
                .find(|a| fun.vals[a.index()].rep == Rep::Evidence),
            replay: Vec::new(),
            entry_ev: None,
            owns_cont: false,
        };
        let mut ev_needed: Vec<V> = Vec::new();
        for &v in &across {
            match fun.vals[v.index()].rep {
                Rep::Evidence => ev_needed.push(v),
                Rep::Prompt if own_prompts.contains(&v) => {}
                Rep::Prompt => site.foreign_prompts.push(v),
                Rep::Token(_) => site.tokens.push(v),
                _ => site.saved.push(v),
            }
        }
        site.owns_cont = site.saved.iter().any(|v| clause_conts.contains(v));
        ev_needed.extend(site.ev_arg);
        let mut replay: BTreeSet<(usize, usize, usize)> = BTreeSet::new();
        for &(p, _) in &prompts {
            let Some(&(pb, pi)) = push_site.get(&p) else {
                return Err(vec![format!(
                    "E_NATIVE_UNSUPPORTED: prompt {p:?} live across a suspension has no push in its function"
                )]);
            };
            replay.insert((rpo_ix[pb], pb, pi));
            if let Op::PushPrompt { outer_evidence, .. } = &fun.blocks[pb].insts[pi].1 {
                ev_needed.push(*outer_evidence);
            }
            ev_needed.extend(arm_ev.get(&p).into_iter().flatten().copied());
        }
        let mut seen_ev = BTreeSet::new();
        while let Some(ev) = ev_needed.pop() {
            if !seen_ev.insert(ev) {
                continue;
            }
            match defs.get(&ev) {
                Some(Err((pb, _))) if *pb == fun.entry.index() => {
                    if site.entry_ev.is_some_and(|e| e != ev) {
                        return Err(vec![
                            "E_NATIVE_UNSUPPORTED: a function with two evidence parameters live across a suspension"
                                .into(),
                        ]);
                    }
                    site.entry_ev = Some(ev);
                }
                Some(Ok((db, di))) => {
                    match &fun.blocks[*db].insts[*di].1 {
                        Op::Mask(src, _) | Op::MaskBehind(src, _, _) | Op::DupEvidence(src, _) => {
                            ev_needed.push(*src);
                        }
                        Op::Call(Target::Prim(p), _) if *p == ROOT_EVIDENCE => {}
                        other => {
                            return Err(vec![format!(
                                "E_NATIVE_UNSUPPORTED: evidence defined by {other:?} live across a suspension"
                            )]);
                        }
                    }
                    replay.insert((rpo_ix[*db], *db, *di));
                }
                _ => {
                    return Err(vec![
                        "E_NATIVE_UNSUPPORTED: evidence joined at a block parameter live across a suspension"
                            .into(),
                    ]);
                }
            }
        }
        site.replay = replay.into_iter().map(|(_, b, i)| (b, i)).collect();
        if let Some(&(p0, _)) = prompts.first() {
            if let Some(&cb) = claims.get(&p0) {
                site.claim = Some((p0, cb, live_in[cb].clone()));
            }
        }
        for (depth, (p, _)) in prompts.iter().enumerate() {
            if depth > 0 && claims.contains_key(p) {
                return Err(vec![
                    "E_NATIVE_UNSUPPORTED: a yield-claiming handler nested inside another prompt of its function"
                        .into(),
                ]);
            }
        }
        out.site_of_block.insert(bi, out.sites.len());
        out.sites.push(site);
    }
    Ok(out)
}

/// The values of `fun` that hold (an alias of) a continuation claimed by one
/// of its `ClaimYield` arms: the arm's implicit `k` parameter, the operand of
/// every `ContClauseEnd`, and whatever `Dup`, `Borrow` or a block edge passes
/// them on to. Such a value is live until its clause ends.
fn clause_cont_values(lir: &Lir, fun: &Fun) -> BTreeSet<V> {
    let mut conts: BTreeSet<V> = BTreeSet::new();
    for blk in &fun.blocks {
        for (_, op, _) in &blk.insts {
            if let Op::ContClauseEnd(k, _, _) = op {
                conts.insert(*k);
            }
        }
        if let Term::ClaimYield { prompt, arms, .. } = &blk.end.0 {
            let stateful = fun.blocks.iter().flat_map(|b| b.insts.iter()).any(|(_, op, _)| {
                matches!(op, Op::PushPrompt { prompt: p, handler, .. }
                    if p == prompt && lir.handlers[handler.index()].state.is_some())
            });
            for (_, _, edge) in arms {
                let params = &fun.blocks[edge.0.index()].params;
                let implicit = params.len().saturating_sub(edge.1.len());
                if let Some(ix) = implicit.checked_sub(1 + usize::from(stateful)) {
                    conts.insert(params[ix]);
                }
            }
        }
    }
    if conts.is_empty() {
        return conts;
    }
    loop {
        let before = conts.len();
        for blk in &fun.blocks {
            for (outs, op, _) in &blk.insts {
                if let Op::Dup(v) | Op::Borrow(v) = op {
                    if conts.contains(v) {
                        conts.extend(outs.iter().copied());
                    } else if outs.iter().any(|o| conts.contains(o)) {
                        conts.insert(*v);
                    }
                }
            }
            for e in term_edges(&blk.end.0) {
                let params = &fun.blocks[e.0.index()].params;
                let off = params.len().saturating_sub(e.1.len());
                for (i, a) in e.1.iter().enumerate() {
                    let p = params[off + i];
                    if conts.contains(a) {
                        conts.insert(p);
                    } else if conts.contains(&p) {
                        conts.insert(*a);
                    }
                }
            }
        }
        if conts.len() == before {
            return conts;
        }
    }
}

/// Every successor block of a terminator.
fn term_succs(t: &Term) -> Vec<B> {
    match t {
        Term::Jump(e) => vec![e.0],
        Term::Branch(_, a, b) => vec![a.0, b.0],
        Term::ClaimAbort {
            matched, unmatched, ..
        }
        | Term::GuardDescriptor {
            matched, unmatched, ..
        } => vec![matched.0, unmatched.0],
        Term::Switch(_, arms, def) => arms
            .iter()
            .map(|(_, e)| e.0)
            .chain(std::iter::once(def.0))
            .collect(),
        Term::Invoke {
            ok, abort, suspend, ..
        } => std::iter::once(ok.0)
            .chain(std::iter::once(abort.0))
            .chain(suspend.iter().map(|s| s.edge.0))
            .collect(),
        Term::Perform { ok, abort, .. } => vec![ok.0, abort.0],
        Term::ClaimYield {
            arms, unmatched, ..
        } => arms
            .iter()
            .map(|(_, _, e)| e.0)
            .chain(std::iter::once(unmatched.0))
            .collect(),
        Term::TailCall(..) | Term::Return(_) | Term::Propagate | Term::Trap(..) => vec![],
    }
}

/// Every edge (with its arguments) of a terminator.
fn term_edges(t: &Term) -> Vec<&Edge> {
    match t {
        Term::Jump(e) => vec![e],
        Term::Branch(_, a, b) => vec![a, b],
        Term::ClaimAbort {
            matched, unmatched, ..
        }
        | Term::GuardDescriptor {
            matched, unmatched, ..
        } => vec![matched, unmatched],
        Term::Switch(_, arms, def) => arms.iter().map(|(_, e)| e).chain(std::iter::once(def)).collect(),
        Term::Invoke {
            ok, abort, suspend, ..
        } => std::iter::once(ok)
            .chain(std::iter::once(abort))
            .chain(suspend.iter().map(|s| &s.edge))
            .collect(),
        Term::Perform { ok, abort, .. } => vec![ok, abort],
        Term::ClaimYield {
            arms, unmatched, ..
        } => arms.iter().map(|(_, _, e)| e).chain(std::iter::once(unmatched)).collect(),
        Term::TailCall(..) | Term::Return(_) | Term::Propagate | Term::Trap(..) => vec![],
    }
}

/// Compute the statically-known active `(prompt_var, HandlerId)` stack at the entry
/// of each basic block (verified identical across CFG joins by `verify_lir`).
fn compute_block_prompts(fun: &Fun) -> Vec<Vec<(V, HandlerId)>> {
    let n = fun.blocks.len();
    let mut entry_prompts: Vec<Option<Vec<(V, HandlerId)>>> = vec![None; n];
    entry_prompts[fun.entry.index()] = Some(Vec::new());
    let mut q = VecDeque::from([fun.entry]);
    while let Some(b) = q.pop_front() {
        let mut prompts = entry_prompts[b.index()].as_ref().unwrap().clone();
        let block = &fun.blocks[b.index()];
        for (_, op, _) in &block.insts {
            match op {
                Op::PushPrompt {
                    prompt, handler, ..
                } => prompts.push((*prompt, *handler)),
                Op::PopPrompt(_) => {
                    prompts.pop();
                }
                _ => {}
            }
        }
        // A claimed yield leaves its prompt in the continuation.
        let mut claimed = prompts.clone();
        claimed.pop();
        let succs: Vec<(B, &Vec<(V, HandlerId)>)> = match &block.end.0 {
            Term::ClaimYield {
                arms, unmatched, ..
            } => arms
                .iter()
                .map(|(_, _, e)| (e.0, &claimed))
                .chain(std::iter::once((unmatched.0, &prompts)))
                .collect(),
            t => term_succs(t).into_iter().map(|b| (b, &prompts)).collect(),
        };
        for (dst, ps) in succs {
            if entry_prompts[dst.index()].is_none() {
                entry_prompts[dst.index()] = Some(ps.clone());
                q.push_back(dst);
            }
        }
    }
    entry_prompts
        .into_iter()
        .map(|o| o.unwrap_or_default())
        .collect()
}

/// Topologically sort Pod/Dual layouts (verified acyclic by `verify_lir`).
fn compute_pod_order(lir: &Lir) -> Vec<Layout> {
    fn visit(
        lir: &Lir,
        k: Layout,
        seen: &mut BTreeSet<Layout>,
        out: &mut Vec<Layout>,
    ) {
        if !seen.insert(k) {
            return;
        }
        let d = &lir.layouts[k.index()];
        for f in &d.fields {
            if let Rep::Pod(child) = f.rep {
                visit(lir, child, seen, out);
            }
        }
        out.push(k);
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for (i, d) in lir.layouts.iter().enumerate() {
        if d.kind.is_pod() {
            visit(lir, Layout(i as u32), &mut seen, &mut out);
        }
    }
    out
}

/// Topologically sort signatures by `Rep::FnPtr(Sig)` references, identifying any
/// cyclic signatures that need a C struct wrapper.
fn compute_sig_order(lir: &Lir) -> (Vec<Sig>, BTreeSet<Sig>) {
    let n = lir.sigs.len();
    let mut deps: Vec<BTreeSet<Sig>> = vec![BTreeSet::new(); n];
    for (i, sig) in lir.sigs.iter().enumerate() {
        for v in sig.params.iter().chain(std::iter::once(&sig.result)) {
            if let Rep::FnPtr(target) = v.rep {
                deps[i].insert(target);
            }
        }
    }
    // Kahn's algorithm for deterministic topological order; remaining nodes form cycles.
    let mut indeg = vec![0usize; n];
    let mut rev: Vec<Vec<usize>> = vec![vec![]; n];
    for (u, ds) in deps.iter().enumerate() {
        indeg[u] = ds.len();
        for d in ds {
            rev[d.index()].push(u);
        }
    }
    let mut ready: BTreeSet<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(u) = ready.pop_first() {
        order.push(Sig(u as u32));
        for &v in &rev[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                ready.insert(v);
            }
        }
    }
    let ordered_set: BTreeSet<Sig> = order.iter().copied().collect();
    let mut cyclic = BTreeSet::new();
    for i in 0..n {
        let s = Sig(i as u32);
        if !ordered_set.contains(&s) {
            cyclic.insert(s);
        }
    }
    (order, cyclic)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mir::{DefPath, Instance, SpanId};
    use std::path::PathBuf;
    use std::process::Command;

    const S: SpanId = SpanId(0);
    const U: Val = Val::copy(Rep::Unit);
    const I: Val = Val::copy(Rep::I64);
    const I32V: Val = Val::copy(Rep::I32);
    const F: Val = Val::copy(Rep::F64);
    const C: Val = Val::copy(Rep::Bool);
    const EV: Val = Val::copy(Rep::Evidence);
    const P: Val = Val::copy(Rep::Prompt);
    const ER: Val = Val::owned(Rep::Erased);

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

    fn inst(out: &[u32], op: Op) -> (Vec<V>, Op, SpanId) {
        (out.iter().copied().map(V).collect(), op, S)
    }

    fn inst_span(out: &[u32], op: Op, span: u32) -> (Vec<V>, Op, SpanId) {
        (out.iter().copied().map(V).collect(), op, SpanId(span))
    }

    fn block(params: &[u32], insts: Vec<(Vec<V>, Op, SpanId)>, term: Term) -> Block {
        Block {
            params: params.iter().copied().map(V).collect(),
            insts,
            end: (term, S),
            cold: false,
        }
    }

    fn cold_block(params: &[u32], insts: Vec<(Vec<V>, Op, SpanId)>, term: Term, span: u32) -> Block {
        Block {
            params: params.iter().copied().map(V).collect(),
            insts,
            end: (term, SpanId(span)),
            cold: true,
        }
    }

    fn edge(b: u32, vs: &[u32]) -> Edge {
        (B(b), vs.iter().copied().map(V).collect())
    }

    fn runtime_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("runtime")
    }

    fn test_tmp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join("ker_c_emit_v2_tests")
            .join(format!("{}_{}", std::process::id(), name));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test temp dir");
        dir
    }

    fn parse_stats(stderr: &str) -> (u64, u64, u64, u64) {
        let line = stderr
            .lines()
            .find(|l| l.starts_with("KER_STATS "))
            .unwrap_or_else(|| panic!("missing KER_STATS in stderr:\n{stderr}"));
        let mut allocs = 0;
        let mut reuses = 0;
        let mut frees = 0;
        let mut live = 0;
        for part in line.split_whitespace().skip(1) {
            let (k, v) = part.split_once('=').expect("k=v");
            let n: u64 = v.parse().expect("u64 stat");
            match k {
                "allocations" => allocs = n,
                "reuses" => reuses = n,
                "frees" => frees = n,
                "live_blocks" => live = n,
                _ => {}
            }
        }
        (allocs, reuses, frees, live)
    }

    /// Compile emitted C11 + runtime_v2.c (and any extra C files) into an executable
    /// with strict warnings + ASan + UBSan, then execute it and return (exit_code, stdout, stderr).
    fn compile_and_run_exe(
        name: &str,
        c_code: &str,
        extra_c_files: &[(&str, &str)],
        print_stats: bool,
    ) -> (i32, String, String) {
        compile_and_run_exe_with_flags(name, c_code, extra_c_files, &[], print_stats)
    }

    fn compile_and_run_exe_with_flags(
        name: &str,
        c_code: &str,
        extra_c_files: &[(&str, &str)],
        extra_cflags: &[&str],
        print_stats: bool,
    ) -> (i32, String, String) {
        let dir = test_tmp_dir(name);
        let rt_dir = runtime_dir();
        let gen_c = dir.join("gen.c");
        std::fs::write(&gen_c, c_code).expect("write gen.c");

        let mut extra_paths = Vec::new();
        for (fname, content) in extra_c_files {
            let p = dir.join(fname);
            std::fs::write(&p, content).expect("write extra c");
            extra_paths.push(p);
        }

        let gen_obj = dir.join("gen.o");
        let mut compile_gen_cmd = crate::native_rt::test_cc_command();
        compile_gen_cmd
            .args([
                "-c",
                "-std=c11",
                "-O2",
                "-g",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-Wshadow",
                "-Wmisleading-indentation",
                "-fstrict-aliasing",
                "-fsanitize=address,undefined",
            ])
            .args(extra_cflags)
            .arg("-I")
            .arg(&rt_dir)
            .arg(&gen_c)
            .arg("-o")
            .arg(&gen_obj);
        let compile_gen = compile_gen_cmd.output().expect("run clang -c on gen.c");
        assert!(
            compile_gen.status.success(),
            "clang -Wpedantic -Wshadow failed on generated C for {name}:\nstdout:\n{}\nstderr:\n{}\n--- C CODE ---\n{c_code}",
            String::from_utf8_lossy(&compile_gen.stdout),
            String::from_utf8_lossy(&compile_gen.stderr),
        );

        let bin = dir.join("prog");
        let mut cmd = crate::native_rt::test_cc_command();
        cmd.args([
            "-std=c11",
            "-O2",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wmisleading-indentation",
            "-fstrict-aliasing",
            "-fsanitize=address,undefined",
        ])
        .args(extra_cflags)
        .arg("-I")
        .arg(&rt_dir)
        .arg(&gen_obj)
        .arg(rt_dir.join("runtime_v2.c"))
        .arg(rt_dir.join("rt_collections.c"));
        for p in &extra_paths {
            cmd.arg(p);
        }
        cmd.arg("-o").arg(&bin);

        let compile = cmd.output().expect("run clang");
        assert!(
            compile.status.success(),
            "clang failed for {name}:\nstdout:\n{}\nstderr:\n{}\n--- C CODE ---\n{c_code}",
            String::from_utf8_lossy(&compile.stdout),
            String::from_utf8_lossy(&compile.stderr),
        );

        let mut run = Command::new(&bin);
        if print_stats {
            run.env("KER_PRINT_STATS", "1");
        }
        let out = run.output().expect("run compiled binary");
        let code = out.status.code().unwrap_or(-1);
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        (code, stdout, stderr)
    }

    // -------------------------------------------------------------------------
    // TEST 1: @fbip(0) unique cell reuse loop + linked-list node reuse
    //         (0 allocations during loop, reuses > 0, live_blocks == 0, 0 ASan/UBSan)
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_fbip_unique_reuse_loop_and_list() {
        let r0 = Val::owned(Rep::Ref(Layout(0)));
        let k0 = Val::owned(Rep::Token(Layout(0)));

        // Layout 0: Heap cell { a: I64, b: I64 } (32B, align 8, class 1)
        let cell_layout = LayoutDef {
            kind: LayoutKind::Heap,
            size: 32,
            align: 8,
            fields: vec![I, I],
            offsets: vec![16, 24],
            tags: BTreeSet::from([0]),
            allocation_class: 1,
        };

        // Sig 0: @fbip(0) fn fbip_loop(unique cell: Ref(0), n: I64) -> Ref(0)
        // Loops n times: extracts (a, b), DropReuse(cell), AllocReuse(tok, 0, [b, a + 1]), decrements counter!
        // Note: counter increments from 0 to n (since lir only has ADD_I64 and EQ_I64).
        let mut s_fbip = Signature::normal(vec![r0, I], r0);
        s_fbip.fbip = true;
        s_fbip.unique_params.insert(0);

        // Sig 1: main() -> I64
        let s_main = Signature::normal(vec![], I);

        // fbip_loop vals:
        // 0: cell_in (r0), 1: limit (I), 2: zero (I), 3: one (I),
        // 4: cur_cell (r0), 5: i (I), 6: done (C),
        // 7: a (I), 8: b (I), 9: a_plus_1 (I), 10: tok (k0), 11: next_cell (r0), 12: next_i (I),
        // 13: final_cell (r0)
        let fbip_fun = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![r0, I, I, I, r0, I, C, I, I, I, k0, r0, I, r0],
            blocks: vec![
                block(
                    &[0, 1],
                    vec![
                        inst(&[2], Op::Const(Literal::I64(0))),
                        inst(&[3], Op::Const(Literal::I64(1))),
                    ],
                    Term::Jump(edge(1, &[0, 2])),
                ),
                block(
                    &[4, 5],
                    vec![inst(&[6], Op::Pure(EQ_I64, vec![V(5), V(1)]))],
                    Term::Branch(V(6), edge(3, &[4]), edge(2, &[])),
                ),
                block(
                    &[],
                    vec![
                        inst(&[7], Op::Field(V(4), 0)),
                        inst(&[8], Op::Field(V(4), 1)),
                        inst(&[9], Op::Pure(ADD_I64, vec![V(7), V(3)])),
                        inst(&[10], Op::DropReuse(Layout(0), V(4))),
                        inst(&[11], Op::AllocReuse(Layout(0), V(10), 0, vec![V(8), V(9)])),
                        inst(&[12], Op::Pure(ADD_I64, vec![V(5), V(3)])),
                    ],
                    Term::Jump(edge(1, &[11, 12])),
                ),
                block(&[13], vec![], Term::Return(V(13))),
            ],
        };

        // main() allocates 1 initial cell (10, 20), runs fbip_loop(cell, 1000),
        // reads out a + b (after 1000 swaps+increments: 10+500=510, 20+500=520 => sum 1030),
        // drops the cell, returns 1030.
        // vals: 0:10(I), 1:20(I), 2:1000(I), 3:cell(r0), 4:out_cell(r0), 5:a(I), 6:b(I), 7:sum(I)
        let main_fun = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![I, I, I, r0, r0, I, I, I],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Const(Literal::I64(10))),
                    inst(&[1], Op::Const(Literal::I64(20))),
                    inst(&[2], Op::Const(Literal::I64(1000))),
                    inst(&[3], Op::Pack(Layout(0), vec![V(0), V(1)])),
                    inst(
                        &[4],
                        Op::Call(Target::Direct(sym("fbip_loop")), vec![V(3), V(2)]),
                    ),
                    inst(&[5], Op::Field(V(4), 0)),
                    inst(&[6], Op::Field(V(4), 1)),
                    inst(&[7], Op::Pure(ADD_I64, vec![V(5), V(6)])),
                    inst(&[], Op::Drop(V(4))),
                ],
                Term::Return(V(7)),
            )],
        };

        let mut lir = Lir {
            layouts: vec![cell_layout],
            sigs: vec![s_fbip, s_main],
            ..Lir::default()
        };
        lir.funcs.insert(sym("fbip_loop"), fbip_fun);
        lir.funcs.insert(sym("main"), main_fun);

        // 1A: Exe mode test checking exact output, stats (1 alloc total = 0 inside loop, 1000 reuses, 0 live).
        let c_code = emit_c11(&lir, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 fbip exe");
        let (code, stdout, stderr) = compile_and_run_exe("test1_fbip_exe", &c_code, &[], true);
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(stdout.trim(), "1030");
        let (allocs, reuses, frees, live) = parse_stats(&stderr);
        assert_eq!(allocs, 1, "expected 1 initial alloc and 0 during loop");
        assert_eq!(reuses, 1000, "expected 1000 in-place reuses");
        assert_eq!(frees, 1, "expected 1 free on drop");
        assert_eq!(live, 0, "expected 0 live blocks");

        // 1B: Direct harness verifying allocations == 0 strictly across the @fbip(0) call itself!
        // F4 forbids exporting `fbip_loop` directly because it has `unique_params`; verify that
        // rejection first, then drive `fbip_loop` through a non-unique exported wrapper that
        // snapshots KtStats immediately before & after calling `fbip_loop`!
        let mut lir2 = lir.clone();
        let err_unique_export =
            emit_c11(&lir2, &[sym("fbip_loop")], EmitMode::Shared).expect_err("F4 must reject unique_params export");
        assert!(
            err_unique_export.iter().any(|e| e.contains("unique_params")),
            "expected unique_params export error, got: {err_unique_export:?}"
        );

        let s_bench = Signature::normal(vec![I, I, I], r0);
        let s_snap = Signature::normal(vec![], U);
        lir2.sigs.push(s_bench); // Sig(2)
        lir2.sigs.push(s_snap); // Sig(3)
        lir2.externs.insert(sym("snap_before"), Sig(3));
        lir2.externs.insert(sym("snap_after"), Sig(3));
        lir2.funcs.insert(
            sym("run_fbip_bench"),
            Fun {
                sig: Sig(2),
                entry: B(0),
                vals: vec![I, I, I, r0, U, r0, U],
                blocks: vec![block(
                    &[0, 1, 2],
                    vec![
                        inst(&[3], Op::Pack(Layout(0), vec![V(0), V(1)])),
                        inst(&[4], Op::Call(Target::Extern(sym("snap_before")), vec![])),
                        inst(
                            &[5],
                            Op::Call(Target::Direct(sym("fbip_loop")), vec![V(3), V(2)]),
                        ),
                        inst(&[6], Op::Call(Target::Extern(sym("snap_after")), vec![])),
                    ],
                    Term::Return(V(5)),
                )],
            },
        );
        let shared_c2 = emit_c11(&lir2, &[sym("run_fbip_bench")], EmitMode::Shared)
            .expect("emit_c11 fbip shared wrapper");
        let harness = r#"
#include "runtime_v2.h"
#include <assert.h>
#include <stdio.h>

typedef struct { KtHeader h; int64_t a; int64_t b; } TestCell;
static KtStats g_before, g_after;
uint8_t snap_before(KtCtx *ctx) { g_before = kt_stats(ctx); return 0; }
uint8_t snap_after(KtCtx *ctx) { g_after = kt_stats(ctx); return 0; }
extern int32_t kt_export_run_fbip_bench(KtCtx *ctx, int64_t a, int64_t b, int64_t n, KtHeader **out);

int main(void) {
    KtCtx *ctx = kt_ctx_new();
    assert(ctx != NULL);
    KtHeader *out = NULL;
    assert(kt_export_run_fbip_bench(ctx, 10, 20, 5000, &out) == K_OK);
    assert(out != NULL);

    /* STRICT @fbip(0) check: ZERO allocations during the 5000-iter loop! */
    assert(g_after.allocations - g_before.allocations == 0);
    assert(g_after.reuses - g_before.reuses == 5000);
    TestCell *tc = (TestCell *)out;
    assert(tc->a == 2510 && tc->b == 2520);

    kt_drop(ctx, out);
    KtStats end = kt_stats(ctx);
    assert(end.live_blocks == 0);
    kt_ctx_free(ctx);
    printf("FBIP_STRICT_OK\n");
    return 0;
}
"#;
        let (code2, stdout2, stderr2) = compile_and_run_exe(
            "test1_fbip_strict",
            &shared_c2,
            &[("harness.c", harness)],
            false,
        );
        assert_eq!(code2, 0, "stderr:\n{stderr2}");
        assert_eq!(stdout2.trim(), "FBIP_STRICT_OK");

        // 1C: Strong-pointer linked-list traversal & in-place map/reuse (Layout with nstrong = 1, Switch on tag).
        let rn = Val::owned(Rep::Ref(Layout(0)));
        let brn = Val::borrowed(Rep::Ref(Layout(0)));
        let kn = Val::owned(Rep::Token(Layout(0)));
        // Node layout: strong next pointer at 16, i64 val at 24; tags {0 = Nil, 1 = Cons}
        let node_layout = LayoutDef {
            kind: LayoutKind::Heap,
            size: 32,
            align: 8,
            fields: vec![rn, I],
            offsets: vec![16, 24],
            tags: BTreeSet::from([0, 1]),
            allocation_class: 1,
        };
        // Extern mk_nil() -> Ref(0) (creates tag=0 node with next=NULL, val=0)
        // Function inc_list(node: Ref(0)) -> Ref(0) recursively maps val -> val + 10 using DropReuse + AllocReuse!
        let s_nil = Signature::normal(vec![], rn);
        let s_map = Signature::normal(vec![rn], rn);
        let s_sum = Signature::normal(vec![rn], I);
        let s_entry = Signature::normal(vec![], I);

        // inc_list(n: Ref(0)) -> Ref(0):
        // b0(0:rn): Switch(0, [(0, b1), (1, b2)], default b1)
        // b1(): Return(0)  (Nil unchanged)
        // b2(): 1:brn=Field(0,0); 2:I=Field(0,1); 3:rn=Dup(1); 4:kn=DropReuse(0,0);
        //       5:rn=Call(inc_list, [3]); 6:I=Const(10); 7:I=ADD_I64(2,6);
        //       8:rn=AllocReuse(0, 4, 1, [5, 7]); Return(8)
        let inc_list = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![rn, brn, I, rn, kn, rn, I, I, rn],
            blocks: vec![
                block(
                    &[0],
                    vec![],
                    Term::Switch(V(0), vec![(0, edge(1, &[])), (1, edge(2, &[]))], edge(1, &[])),
                ),
                block(&[], vec![], Term::Return(V(0))),
                block(
                    &[],
                    vec![
                        inst(&[1], Op::Field(V(0), 0)),
                        inst(&[2], Op::Field(V(0), 1)),
                        inst(&[3], Op::Dup(V(1))),
                        inst(&[4], Op::DropReuse(Layout(0), V(0))),
                        inst(&[5], Op::Call(Target::Direct(sym("inc_list")), vec![V(3)])),
                        inst(&[6], Op::Const(Literal::I64(10))),
                        inst(&[7], Op::Pure(ADD_I64, vec![V(2), V(6)])),
                        inst(&[8], Op::AllocReuse(Layout(0), V(4), 1, vec![V(5), V(7)])),
                    ],
                    Term::Return(V(8)),
                ),
            ],
        };

        // sum_drop(n: Ref(0)) -> I64: sums list values while consuming/dropping every node!
        // b0(0:rn): 1:I=Const(0); Jump(b1, [0, 1])
        // b1(2:rn, 3:I): Switch(2, [(0, b2), (1, b3)], default b2)
        // b2(): Drop(2); Return(3)
        // b3(): 4:brn=Field(2,0); 5:I=Field(2,1); 6:rn=Dup(4); Drop(2); 7:I=ADD_I64(3,5); Jump(b1, [6, 7])
        let sum_drop = Fun {
            sig: Sig(2),
            entry: B(0),
            vals: vec![rn, I, rn, I, brn, I, rn, I],
            blocks: vec![
                block(
                    &[0],
                    vec![inst(&[1], Op::Const(Literal::I64(0)))],
                    Term::Jump(edge(1, &[0, 1])),
                ),
                block(
                    &[2, 3],
                    vec![],
                    Term::Switch(V(2), vec![(0, edge(2, &[])), (1, edge(3, &[]))], edge(2, &[])),
                ),
                block(&[], vec![inst(&[], Op::Drop(V(2)))], Term::Return(V(3))),
                block(
                    &[],
                    vec![
                        inst(&[4], Op::Field(V(2), 0)),
                        inst(&[5], Op::Field(V(2), 1)),
                        inst(&[6], Op::Dup(V(4))),
                        inst(&[], Op::Drop(V(2))),
                        inst(&[7], Op::Pure(ADD_I64, vec![V(3), V(5)])),
                    ],
                    Term::Jump(edge(1, &[6, 7])),
                ),
            ],
        };

        // main(): builds [1, 2, 3], calls inc_list -> [11, 12, 13], sums -> 36!
        let list_main = Fun {
            sig: Sig(3),
            entry: B(0),
            vals: vec![rn, I, I, I, rn, rn, rn, rn, I],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Extern(sym("mk_nil")), vec![])),
                    inst(&[1], Op::Const(Literal::I64(1))),
                    inst(&[2], Op::Const(Literal::I64(2))),
                    inst(&[3], Op::Const(Literal::I64(3))),
                    // Use DropReuse/AllocReuse? Or extern mk_cons for building since Pack requires 1 tag.
                    inst(&[4], Op::Call(Target::Extern(sym("mk_cons")), vec![V(0), V(3)])),
                    inst(&[5], Op::Call(Target::Extern(sym("mk_cons")), vec![V(4), V(2)])),
                    inst(&[6], Op::Call(Target::Extern(sym("mk_cons")), vec![V(5), V(1)])),
                    inst(&[7], Op::Call(Target::Direct(sym("inc_list")), vec![V(6)])),
                    inst(&[8], Op::Call(Target::Direct(sym("sum_drop")), vec![V(7)])),
                ],
                Term::Return(V(8)),
            )],
        };

        let s_cons = Signature::normal(vec![rn, I], rn);
        let mut lir_list = Lir {
            layouts: vec![node_layout],
            sigs: vec![s_nil, s_map, s_sum, s_entry, s_cons],
            ..Lir::default()
        };
        lir_list.externs.insert(sym("mk_nil"), Sig(0));
        lir_list.externs.insert(sym("mk_cons"), Sig(4));
        lir_list.funcs.insert(sym("inc_list"), inc_list);
        lir_list.funcs.insert(sym("sum_drop"), sum_drop);
        lir_list.funcs.insert(sym("main"), list_main);

        let list_c = emit_c11(&lir_list, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 list");
        let list_helpers = r#"
#include "runtime_v2.h"
typedef struct { KtHeader h; KtHeader *next; int64_t val; } ListNode;
KtHeader *mk_nil(KtCtx *ctx) {
    ListNode *n = (ListNode *)kt_alloc(ctx, KT_D_BUILTIN_COUNT + 0U, 0U);
    n->next = NULL;
    n->val = 0;
    return &n->h;
}
KtHeader *mk_cons(KtCtx *ctx, KtHeader *tail, int64_t head) {
    ListNode *n = (ListNode *)kt_alloc(ctx, KT_D_BUILTIN_COUNT + 0U, 1U);
    n->next = tail;
    n->val = head;
    return &n->h;
}
"#;
        let (code3, stdout3, stderr3) = compile_and_run_exe(
            "test1_linked_list",
            &list_c,
            &[("helpers.c", list_helpers)],
            true,
        );
        assert_eq!(code3, 0, "stderr:\n{stderr3}");
        assert_eq!(stdout3.trim(), "36");
        let (a3, r3, f3, l3) = parse_stats(&stderr3);
        assert_eq!(a3, 4, "1 nil + 3 cons");
        assert_eq!(r3, 3, "all 3 cons cells reused in-place by inc_list");
        assert_eq!(f3, 4, "all 4 nodes freed");
        assert_eq!(l3, 0, "zero leaks");
    }

    // -------------------------------------------------------------------------
    // TEST 2: Unboxed Dual arithmetic function (0 heap allocs, exact primal & tangent)
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_unboxed_dual_arithmetic() {
        let dual_layout = LayoutDef {
            kind: LayoutKind::Dual,
            size: 16,
            align: 8,
            fields: vec![F, F],
            offsets: vec![0, 8],
            tags: BTreeSet::from([0]),
            allocation_class: 0,
        };
        let dval = Val::copy(Rep::Pod(Layout(0)));

        // @fbip(0) fn dual_add(x: Dual, y: Dual) -> Dual
        let mut s_add = Signature::normal(vec![dval, dval], dval);
        s_add.fbip = true;
        // @fbip(0) fn main() -> Dual
        let mut s_main = Signature::normal(vec![], dval);
        s_main.fbip = true;

        // dual_add(x, y):
        // 0:x, 1:y, 2:xp, 3:xt, 4:yp, 5:yt, 6:rp, 7:rt, 8:res
        let dual_add = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![dval, dval, F, F, F, F, F, F, dval],
            blocks: vec![block(
                &[0, 1],
                vec![
                    inst(&[2], Op::Field(V(0), 0)),
                    inst(&[3], Op::Field(V(0), 1)),
                    inst(&[4], Op::Field(V(1), 0)),
                    inst(&[5], Op::Field(V(1), 1)),
                    inst(&[6], Op::Pure(ADD_F64, vec![V(2), V(4)])),
                    inst(&[7], Op::Pure(ADD_F64, vec![V(3), V(5)])),
                    inst(&[8], Op::Pack(Layout(0), vec![V(6), V(7)])),
                ],
                Term::Return(V(8)),
            )],
        };

        // main(): dual_add(Dual(1.5, 0.25), dual_add(Dual(2.25, 0.75), Dual(-0.5, 3.0)))
        // = Dual(3.25, 4.0)
        let main_fun = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![F, F, F, F, F, F, dval, dval, dval, dval, dval],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Const(Literal::F64(1.5f64.to_bits()))),
                    inst(&[1], Op::Const(Literal::F64(0.25f64.to_bits()))),
                    inst(&[2], Op::Const(Literal::F64(2.25f64.to_bits()))),
                    inst(&[3], Op::Const(Literal::F64(0.75f64.to_bits()))),
                    inst(&[4], Op::Const(Literal::F64((-0.5f64).to_bits()))),
                    inst(&[5], Op::Const(Literal::F64(3.0f64.to_bits()))),
                    inst(&[6], Op::Pack(Layout(0), vec![V(0), V(1)])),
                    inst(&[7], Op::Pack(Layout(0), vec![V(2), V(3)])),
                    inst(&[8], Op::Pack(Layout(0), vec![V(4), V(5)])),
                    inst(
                        &[9],
                        Op::Call(Target::Direct(sym("dual_add")), vec![V(7), V(8)]),
                    ),
                    inst(
                        &[10],
                        Op::Call(Target::Direct(sym("dual_add")), vec![V(6), V(9)]),
                    ),
                ],
                Term::Return(V(10)),
            )],
        };

        let mut lir = Lir {
            layouts: vec![dual_layout],
            sigs: vec![s_add, s_main],
            ..Lir::default()
        };
        lir.funcs.insert(sym("dual_add"), dual_add);
        lir.funcs.insert(sym("main"), main_fun);

        let c_code = emit_c11(&lir, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 dual");
        assert!(
            c_code.contains("double primal;") && c_code.contains("double tangent;"),
            "Dual struct must emit inline primal/tangent fields"
        );
        let (code, stdout, stderr) = compile_and_run_exe("test2_dual", &c_code, &[], true);
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(stdout.trim(), "Dual(3.25, 4)");
        let (allocs, reuses, frees, live) = parse_stats(&stderr);
        assert_eq!(allocs, 0, "unboxed Dual must perform 0 heap allocations");
        assert_eq!(reuses, 0);
        assert_eq!(frees, 0);
        assert_eq!(live, 0);
    }

    // -------------------------------------------------------------------------
    // TEST 3: Effect abort + ArmFinally/RunFinally + ClaimAbort
    //         (matched, unmatched propagation across nested prompts, finalizer runs once, 0 leaks,
    //          plus trapping inner finalizer letting outer finalizer run first!)
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_effect_abort_finally_and_claim() {
        let r0 = Val::owned(Rep::Ref(Layout(0)));
        let cell_layout = LayoutDef {
            kind: LayoutKind::Heap,
            size: 32,
            align: 8,
            fields: vec![I, I],
            offsets: vec![16, 24],
            tags: BTreeSet::from([0]),
            allocation_class: 1,
        };
        let label_outer = Label {
            effect: sym("OuterEff"),
            args: vec![],
            instance: Instance::Ambient,
        };
        let label_inner = Label {
            effect: sym("InnerEff"),
            args: vec![],
            instance: Instance::Ambient,
        };

        // Sigs:
        // 0: main() -> I64
        // 1: inner_abort_self(cell: r0) -> I64  (Status::ABORT)
        // 2: inner_abort_outer(cell: r0) -> I64 (Status::ABORT)
        // 3: cleanup_drop(cell: r0, tag: I) -> U (Status::NORMAL)
        // 4: extern log_fin(tag: I) -> U (Status::NORMAL)
        // 5: extern abort_parent_prompt(op: I32, payload: r0) -> U (Status::ABORT)
        // 6: extern get_fin_log() -> I64 (Status::NORMAL)
        let s_main = Signature::normal(vec![], I);
        let mut s_inner = Signature::normal(vec![r0], I);
        s_inner.status = Status::ABORT;
        let s_cleanup = Signature::normal(vec![r0, I], U);
        let s_log = Signature::normal(vec![I], U);
        let mut s_abort_parent = Signature::normal(vec![I32V, r0], U);
        s_abort_parent.status = Status::ABORT;
        let s_get_log = Signature::normal(vec![], I);

        // cleanup_drop(cell, tag): calls log_fin(tag), drops cell, returns ()
        let cleanup_fun = Fun {
            sig: Sig(2),
            entry: B(0),
            vals: vec![r0, I, U],
            blocks: vec![block(
                &[0, 1],
                vec![
                    inst(&[2], Op::Call(Target::Extern(sym("log_fin")), vec![V(1)])),
                    inst(&[], Op::Drop(V(0))),
                ],
                Term::Return(V(2)),
            )],
        };

        // inner_abort_self(cell): pushes prompt(InnerEff), arms cleanup_drop(cell, 1),
        // invokes ABORT_UNIT -> abort path runs RunFinally, ClaimAbort matches -> drops pkt, pops prompt, returns 100!
        // vals: 0:cell(r0), 1:p(P), 2:ev(EV), 3:tag1(I), 4:ok_u(U), 5:ret_ok(I),
        //       6:op(I32), 7:pkt(ER), 8:ret_matched(I)
        let inner_self = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![r0, P, EV, I, U, I, I32V, ER, I],
            blocks: vec![
                block(
                    &[0],
                    vec![
                        inst(&[1], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                        inst(&[2], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                        inst(&[3], Op::Const(Literal::I64(1))),
                        inst(
                            &[],
                            Op::PushPrompt {
                                prompt: V(1),
                                handler: HandlerId(1),
                                outer_evidence: V(2),
                                state: None,
                            },
                        ),
                        inst(
                            &[],
                            Op::ArmFinally(V(1), Target::Direct(sym("cleanup_drop")), vec![V(0), V(3)]),
                        ),
                    ],
                    Term::Invoke {
                        callee: Target::Prim(ABORT_UNIT),
                        args: vec![],
                        ok: edge(1, &[]),
                        abort: edge(2, &[]),
                        suspend: None,
                    },
                ),
                // ok (not taken dynamically)
                block(
                    &[4],
                    vec![
                        inst(&[], Op::RunFinally(V(1))),
                        inst(&[], Op::PopPrompt(V(1))),
                        inst(&[5], Op::Const(Literal::I64(999))),
                    ],
                    Term::Return(V(5)),
                ),
                // abort
                block(
                    &[],
                    vec![inst(&[], Op::RunFinally(V(1)))],
                    Term::ClaimAbort {
                        prompt: V(1),
                        matched: edge(3, &[]),
                        unmatched: edge(4, &[]),
                    },
                ),
                // matched
                block(
                    &[6, 7],
                    vec![
                        inst(&[], Op::Drop(V(7))),
                        inst(&[], Op::PopPrompt(V(1))),
                        inst(&[8], Op::Const(Literal::I64(100))),
                    ],
                    Term::Return(V(8)),
                ),
                // unmatched
                block(&[], vec![inst(&[], Op::PopPrompt(V(1)))], Term::Propagate),
            ],
        };

        // inner_abort_outer(cell): pushes prompt(InnerEff), arms cleanup_drop(cell, 2),
        // packs payload cell (77, 88), invokes extern abort_parent_prompt(7, payload).
        // Abort targets OUTER prompt! So inner's RunFinally(P_inner) runs cleanup_drop(2),
        // ClaimAbort(P_inner) is UNMATCHED -> PopPrompt(P_inner) -> Propagate!
        // vals: 0:cell(r0), 1:p(P), 2:ev(EV), 3:tag2(I), 4:op7(I32), 5:77(I), 6:88(I), 7:pkt_cell(r0),
        //       8:ok_u(U), 9:ret_ok(I), 10:op(I32), 11:pkt(ER), 12:ret_m(I)
        let inner_outer = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![r0, P, EV, I, I32V, I, I, r0, U, I, I32V, ER, I],
            blocks: vec![
                block(
                    &[0],
                    vec![
                        inst(&[1], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                        inst(&[2], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                        inst(&[3], Op::Const(Literal::I64(2))),
                        inst(
                            &[],
                            Op::PushPrompt {
                                prompt: V(1),
                                handler: HandlerId(1),
                                outer_evidence: V(2),
                                state: None,
                            },
                        ),
                        inst(
                            &[],
                            Op::ArmFinally(V(1), Target::Direct(sym("cleanup_drop")), vec![V(0), V(3)]),
                        ),
                        inst(&[4], Op::Const(Literal::I32(7))),
                        inst(&[5], Op::Const(Literal::I64(77))),
                        inst(&[6], Op::Const(Literal::I64(88))),
                        inst(&[7], Op::Pack(Layout(0), vec![V(5), V(6)])),
                    ],
                    Term::Invoke {
                        callee: Target::Extern(sym("abort_parent_prompt")),
                        args: vec![V(4), V(7)],
                        ok: edge(1, &[]),
                        abort: edge(2, &[]),
                        suspend: None,
                    },
                ),
                block(
                    &[8],
                    vec![
                        inst(&[], Op::RunFinally(V(1))),
                        inst(&[], Op::PopPrompt(V(1))),
                        inst(&[9], Op::Const(Literal::I64(998))),
                    ],
                    Term::Return(V(9)),
                ),
                block(
                    &[],
                    vec![inst(&[], Op::RunFinally(V(1)))],
                    Term::ClaimAbort {
                        prompt: V(1),
                        matched: edge(3, &[]),
                        unmatched: edge(4, &[]),
                    },
                ),
                block(
                    &[10, 11],
                    vec![
                        inst(&[], Op::Drop(V(11))),
                        inst(&[], Op::PopPrompt(V(1))),
                        inst(&[12], Op::Const(Literal::I64(997))),
                    ],
                    Term::Return(V(12)),
                ),
                block(&[], vec![inst(&[], Op::PopPrompt(V(1)))], Term::Propagate),
            ],
        };

        // main():
        // 1) Push outer prompt P_outer, arm cleanup_drop(c_outer, 3).
        // 2) Call inner_abort_self(c1) -> matches inside inner, returns 100, log has [1].
        // 3) Invoke inner_abort_outer(c2) -> aborts to P_outer!
        //    inner runs cleanup_drop(2) and propagates;
        //    main's abort path runs cleanup_drop(3), then ClaimAbort(P_outer) MATCHES!
        //    Unboxes packet (via GuardDescriptor Layout(0)) -> extracts 77 + 88 = 165, drops packet!
        //    Calls get_fin_log() -> base-10 encoded sequence 123!
        //    Returns 100 + 165 + 123000 = 123265 (encoding all three checks uniquely!).
        let main_fun = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![
                P, EV, I, I, r0, r0, r0, // 0..6
                I, // 7: r1 (from inner_self)
                I, // 8: ok_r2 (unused path)
                I32V, ER, // 9: op_id, 10: pkt
                r0, I, I, I, // 11: unboxed pkt, 12: f0, 13: f1, 14: sum_pkt
                I, I, // 15: fin_log (encoded 123000), 16: total
                I, I, // 17: s1, 18: ret_bad
                I, // 19: ok_ret
            ],
            blocks: vec![
                // b0: push outer prompt, arm outer finalizer, invoke inner_self
                block(
                    &[],
                    vec![
                        inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                        inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                        inst(&[2], Op::Const(Literal::I64(3))),
                        inst(&[3], Op::Const(Literal::I64(0))),
                        inst(&[4], Op::Pack(Layout(0), vec![V(2), V(3)])),
                        inst(&[5], Op::Pack(Layout(0), vec![V(2), V(3)])),
                        inst(&[6], Op::Pack(Layout(0), vec![V(2), V(3)])),
                        inst(
                            &[],
                            Op::PushPrompt {
                                prompt: V(0),
                                handler: HandlerId(0),
                                outer_evidence: V(1),
                                state: None,
                            },
                        ),
                        inst(
                            &[],
                            Op::ArmFinally(V(0), Target::Direct(sym("cleanup_drop")), vec![V(4), V(2)]),
                        ),
                    ],
                    Term::Invoke {
                        callee: Target::Direct(sym("inner_abort_self")),
                        args: vec![V(5)],
                        ok: edge(1, &[]),
                        abort: edge(3, &[]),
                        suspend: None,
                    },
                ),
                // b1(7: r1): now invoke inner_abort_outer(V(6))
                block(
                    &[7],
                    vec![],
                    Term::Invoke {
                        callee: Target::Direct(sym("inner_abort_outer")),
                        args: vec![V(6)],
                        ok: edge(2, &[]),
                        abort: edge(4, &[]),
                        suspend: None,
                    },
                ),
                // b2(8: ok_r2): unreachable dynamically
                block(
                    &[8],
                    vec![
                        inst(&[], Op::RunFinally(V(0))),
                        inst(&[], Op::PopPrompt(V(0))),
                        inst(&[19], Op::Const(Literal::I64(-1))),
                    ],
                    Term::Return(V(19)),
                ),
                // b3: abort from inner_self (must drop V(6) before trapping/cleaning)
                cold_block(
                    &[],
                    vec![
                        inst(&[], Op::Drop(V(6))),
                        inst(&[], Op::RunFinally(V(0))),
                    ],
                    Term::Trap(TrapCode::Explicit, SpanId(30)),
                    30,
                ),
                // b4: abort from inner_outer (expected!)
                block(
                    &[],
                    vec![inst(&[], Op::RunFinally(V(0)))],
                    Term::ClaimAbort {
                        prompt: V(0),
                        matched: edge(5, &[]),
                        unmatched: edge(8, &[]),
                    },
                ),
                // b5(9: op_id, 10: pkt): check descriptor Layout(0)
                block(
                    &[9, 10],
                    vec![],
                    Term::GuardDescriptor {
                        value: V(10),
                        layout: Layout(0),
                        matched: edge(6, &[]),
                        unmatched: edge(7, &[]),
                    },
                ),
                // b6: descriptor matched -> unbox, read fields, drop, pop prompt, compute answer
                block(
                    &[],
                    vec![
                        inst(&[11], Op::Unbox(Layout(0), V(10))),
                        inst(&[12], Op::Field(V(11), 0)),
                        inst(&[13], Op::Field(V(11), 1)),
                        inst(&[], Op::Drop(V(11))),
                        inst(&[], Op::PopPrompt(V(0))),
                        inst(&[14], Op::Pure(ADD_I64, vec![V(12), V(13)])),
                        inst(&[15], Op::Call(Target::Extern(sym("get_fin_log")), vec![])),
                        inst(&[17], Op::Pure(ADD_I64, vec![V(7), V(14)])),
                        inst(&[16], Op::Pure(ADD_I64, vec![V(17), V(15)])),
                    ],
                    Term::Return(V(16)),
                ),
                // b7: descriptor mismatch
                block(
                    &[],
                    vec![
                        inst(&[], Op::Drop(V(10))),
                        inst(&[], Op::PopPrompt(V(0))),
                        inst(&[18], Op::Const(Literal::I64(-2))),
                    ],
                    Term::Return(V(18)),
                ),
                // b8: unmatched outer prompt (should never happen)
                cold_block(
                    &[],
                    vec![],
                    Term::Trap(TrapCode::Explicit, SpanId(31)),
                    31,
                ),
            ],
        };

        let mut lir = Lir {
            layouts: vec![cell_layout],
            sigs: vec![
                s_main,
                s_inner,
                s_cleanup,
                s_log,
                s_abort_parent,
                s_get_log,
            ],
            handlers: vec![
                HandlerDesc {
                    label: label_outer,
                    scoped_instance: false,
                    clauses: vec![],
                    state: None,
                },
                HandlerDesc {
                    label: label_inner,
                    scoped_instance: true, // also exercises scoped_instance runtime label key!
                    clauses: vec![],
                    state: None,
                },
            ],
            ..Lir::default()
        };
        lir.externs.insert(sym("log_fin"), Sig(3));
        lir.externs.insert(sym("abort_parent_prompt"), Sig(4));
        lir.externs.insert(sym("get_fin_log"), Sig(5));
        lir.funcs.insert(sym("cleanup_drop"), cleanup_fun);
        lir.funcs.insert(sym("inner_abort_self"), inner_self);
        lir.funcs.insert(sym("inner_abort_outer"), inner_outer);
        lir.funcs.insert(sym("main"), main_fun);

        let c_code = emit_c11(&lir, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 effects");
        let helpers = r#"
#include "runtime_v2.h"
static int64_t g_fin_log = 0;
uint8_t log_fin(KtCtx *ctx, int64_t tag) {
    (void)ctx;
    g_fin_log = g_fin_log * 10 + tag;
    return 0;
}
int64_t get_fin_log(KtCtx *ctx) {
    (void)ctx;
    return g_fin_log * 1000;
}
uint8_t abort_parent_prompt(KtCtx *ctx, int32_t op, KtHeader *payload) {
    if (!ctx->prompts || !ctx->prompts->parent) {
        kt_trap(ctx, KT_ERR_INVALID, 0U, "no parent prompt");
    }
    kt_abort_set(ctx, ctx->prompts->parent, (uint32_t)op, payload);
    return 0;
}
"#;
        let (code, stdout, stderr) = compile_and_run_exe(
            "test3_effects_finally",
            &c_code,
            &[("eff_helpers.c", helpers)],
            true,
        );
        assert_eq!(code, 0, "stderr:\n{stderr}");
        // 100 (inner_self) + (77+88=165) (claimed packet) + 123000 (finalizer order 1 -> 2 -> 3!)
        assert_eq!(stdout.trim(), "123265");
        let (_allocs, _reuses, _frees, live) = parse_stats(&stderr);
        assert_eq!(live, 0, "zero leaks after matched & unmatched abort + finalizers");

        // 3B: Trapping inner finalizer MUST still allow outer language finalizer to run,
        // and then raise the FIRST trap (exit 3) at ClaimAbort!
        let mut lir_trap = lir.clone();
        // Replace cleanup_drop with one that logs tag and traps if tag == 2 (inner_abort_outer's finalizer)!
        // Use extern log_fin_or_trap(tag: I) -> U.
        lir_trap.funcs.get_mut(&sym("cleanup_drop")).unwrap().blocks[0].insts[0].1 =
            Op::Call(Target::Extern(sym("log_fin")), vec![V(1)]);
        let trap_helpers = r#"
#include "runtime_v2.h"
#include <stdio.h>
uint8_t log_fin(KtCtx *ctx, int64_t tag) {
    printf("FIN:%lld\n", (long long)tag);
    fflush(stdout);
    if (tag == 2) {
        kt_trap(ctx, KT_ERR_INVALID, 222U, "inner finalizer trapped");
    }
    return 0;
}
int64_t get_fin_log(KtCtx *ctx) { (void)ctx; return 0; }
uint8_t abort_parent_prompt(KtCtx *ctx, int32_t op, KtHeader *payload) {
    kt_abort_set(ctx, ctx->prompts->parent, (uint32_t)op, payload);
    return 0;
}
"#;
        let c_code_trap = emit_c11(&lir_trap, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 trapping finally");
        let (code_t, stdout_t, stderr_t) = compile_and_run_exe(
            "test3b_trapping_finally",
            &c_code_trap,
            &[("trap_helpers.c", trap_helpers)],
            false,
        );
        assert_eq!(code_t, 3, "expected trap exit 3, stderr:\n{stderr_t}");
        assert_eq!(
            stdout_t, "FIN:1\nFIN:2\n",
            "a trap is fatal: no user code (FIN:3, the outer finalizer) may run after FIN:2 trapped"
        );
        assert!(
            stderr_t.contains("inner finalizer trapped") && stderr_t.contains("222"),
            "deferred first finalizer error must be reported, got:\n{stderr_t}"
        );
    }

    // -------------------------------------------------------------------------
    // TEST 4: GuardDescriptor + Box/Unbox + typed indirect FnRef calls +
    //         checked I64 overflow trap (exit 3)
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_guard_descriptor_box_unbox_indirect_and_overflow_trap() {
        let r0 = Val::owned(Rep::Ref(Layout(0)));
        let d_val = Val::copy(Rep::Pod(Layout(1)));

        let l0 = LayoutDef {
            kind: LayoutKind::Heap,
            size: 32,
            align: 8,
            fields: vec![I, I],
            offsets: vec![16, 24],
            tags: BTreeSet::from([0]),
            allocation_class: 1,
        };
        let l1 = LayoutDef {
            kind: LayoutKind::Dual,
            size: 16,
            align: 8,
            fields: vec![F, F],
            offsets: vec![0, 8],
            tags: BTreeSet::from([0]),
            allocation_class: 0,
        };
        let l2 = LayoutDef {
            kind: LayoutKind::Heap,
            size: 24,
            align: 8,
            fields: vec![I],
            offsets: vec![16],
            tags: BTreeSet::from([0]),
            allocation_class: 2,
        };

        // Sig 0: fn(I64) -> I64  (for indirect FnRef)
        // Sig 1: fn(Erased) -> I64 (guards Layout(0), else guards Layout(1), else returns -1)
        // Sig 2: fn() -> I64 (main)
        let s_unary = Signature::normal(vec![I], I);
        let s_inspect = Signature::normal(vec![ER], I);
        let s_main = Signature::normal(vec![], I);

        // add_seven(x) -> x + 7
        let add_seven = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![I, I, I],
            blocks: vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Const(Literal::I64(7))),
                    inst(&[2], Op::Pure(ADD_I64, vec![V(0), V(1)])),
                ],
                Term::Return(V(2)),
            )],
        };

        // inspect_erased(v: Erased) -> I64:
        // If Layout(0): unbox heap cell, return f0 + f1, drop cell.
        // Else if Layout(1): unbox boxed Dual, return 1000.
        // Else: drop v, return 5.
        let inspect = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![ER, r0, I, I, I, d_val, I, I],
            blocks: vec![
                block(
                    &[0],
                    vec![],
                    Term::GuardDescriptor {
                        value: V(0),
                        layout: Layout(0),
                        matched: edge(1, &[]),
                        unmatched: edge(2, &[]),
                    },
                ),
                block(
                    &[],
                    vec![
                        inst(&[1], Op::Unbox(Layout(0), V(0))),
                        inst(&[2], Op::Field(V(1), 0)),
                        inst(&[3], Op::Field(V(1), 1)),
                        inst(&[], Op::Drop(V(1))),
                        inst(&[4], Op::Pure(ADD_I64, vec![V(2), V(3)])),
                    ],
                    Term::Return(V(4)),
                ),
                block(
                    &[],
                    vec![],
                    Term::GuardDescriptor {
                        value: V(0),
                        layout: Layout(1),
                        matched: edge(3, &[]),
                        unmatched: edge(4, &[]),
                    },
                ),
                block(
                    &[],
                    vec![
                        inst(&[5], Op::Unbox(Layout(1), V(0))),
                        inst(&[6], Op::Const(Literal::I64(1000))),
                    ],
                    Term::Return(V(6)),
                ),
                block(
                    &[],
                    vec![
                        inst(&[], Op::Drop(V(0))),
                        inst(&[7], Op::Const(Literal::I64(5))),
                    ],
                    Term::Return(V(7)),
                ),
            ],
        };

        // main():
        // 1) Box Layout(0){10, 20} -> inspect_erased -> 30
        // 2) Box Layout(1)(Dual(1.0, 2.0)) -> inspect_erased -> 1000
        // 3) Box Layout(2){99} -> inspect_erased -> 5 (unmatched branch!)
        // 4) Indirect FnRef(add_seven)(30 + 1000 + 5) -> 1042!
        let r2 = Val::owned(Rep::Ref(Layout(2)));
        let fn0 = Val::copy(Rep::FnPtr(Sig(0)));
        let main_ok = Fun {
            sig: Sig(2),
            entry: B(0),
            vals: vec![
                I, I, r0, ER, I, // 0..4: heap0
                F, F, d_val, ER, I, // 5..9: dual1
                I, r2, ER, I, // 10..13: heap2 (unmatched)
                I, I, fn0, I, // 14..17: sum + indirect call
            ],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Const(Literal::I64(10))),
                    inst(&[1], Op::Const(Literal::I64(20))),
                    inst(&[2], Op::Pack(Layout(0), vec![V(0), V(1)])),
                    inst(&[3], Op::Box(Layout(0), V(2))),
                    inst(
                        &[4],
                        Op::Call(Target::Direct(sym("inspect_erased")), vec![V(3)]),
                    ),
                    inst(&[5], Op::Const(Literal::F64(1.0f64.to_bits()))),
                    inst(&[6], Op::Const(Literal::F64(2.0f64.to_bits()))),
                    inst(&[7], Op::Pack(Layout(1), vec![V(5), V(6)])),
                    inst(&[8], Op::Box(Layout(1), V(7))),
                    inst(
                        &[9],
                        Op::Call(Target::Direct(sym("inspect_erased")), vec![V(8)]),
                    ),
                    inst(&[10], Op::Const(Literal::I64(99))),
                    inst(&[11], Op::Pack(Layout(2), vec![V(10)])),
                    inst(&[12], Op::Box(Layout(2), V(11))),
                    inst(
                        &[13],
                        Op::Call(Target::Direct(sym("inspect_erased")), vec![V(12)]),
                    ),
                    inst(&[14], Op::Pure(ADD_I64, vec![V(4), V(9)])),
                    inst(&[15], Op::Pure(ADD_I64, vec![V(14), V(13)])),
                    inst(&[16], Op::FnRef(sym("add_seven"))),
                    inst(
                        &[17],
                        Op::Call(Target::Indirect(V(16), Sig(0)), vec![V(15)]),
                    ),
                ],
                Term::Return(V(17)),
            )],
        };

        let mut lir = Lir {
            layouts: vec![l0, l1, l2],
            sigs: vec![s_unary, s_inspect, s_main],
            ..Lir::default()
        };
        lir.funcs.insert(sym("add_seven"), add_seven);
        lir.funcs.insert(sym("inspect_erased"), inspect);
        lir.funcs.insert(sym("main"), main_ok);

        let c_code = emit_c11(&lir, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 test4 ok");
        let (code, stdout, stderr) = compile_and_run_exe("test4_guard_indirect", &c_code, &[], true);
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(stdout.trim(), "1042");
        let (_a, _r, _f, live) = parse_stats(&stderr);
        assert_eq!(live, 0, "zero leaks in box/unbox/guard");

        // 4B: Checked I64 overflow trap -> exit 3!
        let ovf_main = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![I, I, I],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Const(Literal::I64(i64::MAX))),
                    inst(&[1], Op::Const(Literal::I64(1))),
                    inst_span(&[2], Op::Pure(ADD_I64, vec![V(0), V(1)]), 77),
                ],
                Term::Return(V(2)),
            )],
        };
        let mut lir_ovf = Lir {
            sigs: vec![Signature::normal(vec![], I)],
            ..Lir::default()
        };
        lir_ovf.funcs.insert(sym("main"), ovf_main);
        let c_ovf = emit_c11(&lir_ovf, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 overflow");
        let (code_ovf, _stdout_ovf, stderr_ovf) =
            compile_and_run_exe("test4_overflow_trap", &c_ovf, &[], false);
        assert_eq!(code_ovf, 3, "checked I64 overflow must exit 3, stderr:\n{stderr_ovf}");
        assert!(
            stderr_ovf.contains("i64 add overflow") && stderr_ovf.contains("at 77"),
            "expected overflow diagnostic with span 77, got:\n{stderr_ovf}"
        );
    }

    // -------------------------------------------------------------------------
    // TEST 5: EmitMode::Shared compiled to a real .dylib + loaded via python3 ctypes
    //         with 2 isolated KtCtx* instances (trap poisons A, B stays healthy!)
    //         + C embedder-only header boundary test under ASan/UBSan!
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_shared_dylib_python_ctypes_two_contexts() {
        let cell_layout = LayoutDef {
            kind: LayoutKind::Heap,
            size: 32,
            align: 8,
            fields: vec![I, I],
            offsets: vec![16, 24],
            tags: BTreeSet::from([0]),
            allocation_class: 1,
        };
        let r0 = Val::owned(Rep::Ref(Layout(0)));
        let s_add = Signature::normal(vec![I, I], I);
        let s_pack_sum = Signature::normal(vec![I, I], I);

        // checked_add(a, b) -> a + b (traps on INT64_MAX + 1!)
        let checked_add = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![I, I, I],
            blocks: vec![block(
                &[0, 1],
                vec![inst_span(&[2], Op::Pure(ADD_I64, vec![V(0), V(1)]), 42)],
                Term::Return(V(2)),
            )],
        };

        // alloc_and_sum(a, b) -> packs Heap Layout(0){a, b}, reads fields, drops, returns a + b
        // (verifies automatic kt_ctx_set_image works transparently across isolated KtCtxs!)
        let alloc_and_sum = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![I, I, r0, I, I, I],
            blocks: vec![block(
                &[0, 1],
                vec![
                    inst(&[2], Op::Pack(Layout(0), vec![V(0), V(1)])),
                    inst(&[3], Op::Field(V(2), 0)),
                    inst(&[4], Op::Field(V(2), 1)),
                    inst(&[], Op::Drop(V(2))),
                    inst(&[5], Op::Pure(ADD_I64, vec![V(3), V(4)])),
                ],
                Term::Return(V(5)),
            )],
        };

        let mut lir = Lir {
            layouts: vec![cell_layout],
            sigs: vec![s_add, s_pack_sum],
            ..Lir::default()
        };
        lir.funcs.insert(sym("checked_add"), checked_add);
        lir.funcs.insert(sym("alloc_and_sum"), alloc_and_sum);

        let exports = vec![sym("checked_add"), sym("alloc_and_sum")];
        let shared_c = emit_c11(&lir, &exports, EmitMode::Shared).expect("emit_c11 shared");

        // 5A: Verify C embedder compiling with #define KER_RT_EMBEDDER_ONLY under ASan + UBSan!
        let embedder_c = r#"
#define KER_RT_EMBEDDER_ONLY
#include "runtime_v2.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

extern int32_t kt_export_checked_add(KtCtx *ctx, int64_t a, int64_t b, int64_t *out);
extern int32_t kt_export_alloc_and_sum(KtCtx *ctx, int64_t a, int64_t b, int64_t *out);

int main(void) {
    KtCtx *ctx_a = kt_ctx_new();
    KtCtx *ctx_b = kt_ctx_new();
    assert(ctx_a && ctx_b);

    int64_t out = 0;
    assert(kt_export_alloc_and_sum(ctx_a, 10, 32, &out) == K_OK && out == 42);
    assert(kt_export_alloc_and_sum(ctx_b, 100, 23, &out) == K_OK && out == 123);

    /* Trigger checked overflow trap in Context A */
    assert(kt_export_checked_add(ctx_a, INT64_MAX, 1, &out) == K_TRAP);
    assert(kt_ctx_poisoned(ctx_a) == 1);
    uint32_t code = 0, span = 0;
    const char *msg = NULL;
    assert(kt_ctx_error(ctx_a, &code, &span, &msg) == 1);
    assert(code == 2 && span == 42 && msg != NULL && strstr(msg, "overflow") != NULL);

    /* Poisoned Context A rejects subsequent calls */
    assert(kt_export_checked_add(ctx_a, 1, 2, &out) == K_TRAP);

    /* Context B remains completely healthy */
    assert(kt_ctx_poisoned(ctx_b) == 0);
    assert(kt_export_alloc_and_sum(ctx_b, 200, 345, &out) == K_OK && out == 545);
    assert(kt_export_checked_add(ctx_b, 7, 8, &out) == K_OK && out == 15);

    kt_ctx_free(ctx_a);
    kt_ctx_free(ctx_b);
    printf("EMBEDDER_ASAN_OK\n");
    return 0;
}
"#;
        let (ec, eout, eerr) = compile_and_run_exe(
            "test5_embedder_asan",
            &shared_c,
            &[("embedder.c", embedder_c)],
            false,
        );
        assert_eq!(ec, 0, "embedder ASan test failed:\n{eerr}");
        assert_eq!(eout.trim(), "EMBEDDER_ASAN_OK");

        // 5B: Build a real .dylib (`clang -shared -fPIC`) and drive it from `python3` `ctypes`!
        let dir = test_tmp_dir("test5_dylib_python");
        let rt_dir = runtime_dir();
        let gen_c = dir.join("shared.c");
        std::fs::write(&gen_c, &shared_c).expect("write shared.c");
        let dylib_ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let dylib_path = dir.join(format!("libker_test.{dylib_ext}"));

        let build = crate::native_rt::test_cc_command()
            .args([
                "-shared",
                "-fPIC",
                "-std=c11",
                "-O2",
                "-g",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wmisleading-indentation",
                "-fstrict-aliasing",
            ])
            .arg("-I")
            .arg(&rt_dir)
            .arg(&gen_c)
            .arg(rt_dir.join("runtime_v2.c"))
            .arg(rt_dir.join("rt_collections.c"))
            .arg("-o")
            .arg(&dylib_path)
            .output()
            .expect("build shared dylib");
        assert!(
            build.status.success(),
            "clang -shared failed:\n{}",
            String::from_utf8_lossy(&build.stderr)
        );

        let py_script = r#"
import ctypes, sys

lib = ctypes.CDLL(sys.argv[1])

lib.kt_ctx_new.restype = ctypes.c_void_p
lib.kt_ctx_new.argtypes = []
lib.kt_ctx_free.restype = None
lib.kt_ctx_free.argtypes = [ctypes.c_void_p]
lib.kt_ctx_poisoned.restype = ctypes.c_int32
lib.kt_ctx_poisoned.argtypes = [ctypes.c_void_p]
lib.kt_ctx_error.restype = ctypes.c_int32
lib.kt_ctx_error.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_char_p),
]

lib.kt_export_checked_add.restype = ctypes.c_int32
lib.kt_export_checked_add.argtypes = [
    ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64)
]
lib.kt_export_alloc_and_sum.restype = ctypes.c_int32
lib.kt_export_alloc_and_sum.argtypes = [
    ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64)
]

K_OK = 0
K_TRAP = 3
KT_ERR_OVERFLOW = 2
INT64_MAX = (1 << 63) - 1

ctx_a = lib.kt_ctx_new()
ctx_b = lib.kt_ctx_new()
assert ctx_a and ctx_b and ctx_a != ctx_b

out = ctypes.c_int64(0)

# Both contexts healthy initially and auto-bind KtImage
assert lib.kt_export_alloc_and_sum(ctx_a, 11, 22, ctypes.byref(out)) == K_OK
assert out.value == 33
assert lib.kt_export_alloc_and_sum(ctx_b, 40, 2, ctypes.byref(out)) == K_OK
assert out.value == 42

# Trigger trap in Context A
st = lib.kt_export_checked_add(ctx_a, INT64_MAX, 1, ctypes.byref(out))
assert st == K_TRAP, f"expected K_TRAP, got {st}"
assert lib.kt_ctx_poisoned(ctx_a) == 1

code = ctypes.c_uint32(0)
span = ctypes.c_uint32(0)
msg = ctypes.c_char_p(None)
has_err = lib.kt_ctx_error(ctx_a, ctypes.byref(code), ctypes.byref(span), ctypes.byref(msg))
assert has_err == 1
assert code.value == KT_ERR_OVERFLOW, f"unexpected error code {code.value}"
assert span.value == 42, f"unexpected span {span.value}"
assert msg.value is not None and b"overflow" in msg.value, f"unexpected msg {msg.value}"

# Context A remains poisoned on further calls
assert lib.kt_export_checked_add(ctx_a, 1, 1, ctypes.byref(out)) == K_TRAP

# Context B is completely unaffected & computes exact results!
assert lib.kt_ctx_poisoned(ctx_b) == 0
assert lib.kt_export_alloc_and_sum(ctx_b, 1000, 234, ctypes.byref(out)) == K_OK
assert out.value == 1234
assert lib.kt_export_checked_add(ctx_b, -50, 125, ctypes.byref(out)) == K_OK
assert out.value == 75

lib.kt_ctx_free(ctx_a)
lib.kt_ctx_free(ctx_b)
print("PYTHON_CTYPES_ISOLATION_OK")
"#;
        let py = Command::new("python3")
            .arg("-c")
            .arg(py_script)
            .arg(&dylib_path)
            .output()
            .expect("run python3 ctypes test");
        assert!(
            py.status.success(),
            "python3 ctypes failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&py.stdout),
            String::from_utf8_lossy(&py.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&py.stdout).trim(),
            "PYTHON_CTYPES_ISOLATION_OK"
        );
    }

    // -------------------------------------------------------------------------
    // TEST 6: Rejects suspend-containing LIR with E_NATIVE_UNSUPPORTED & rejects
    //         unverified/malformed LIR at the gate!
    // -------------------------------------------------------------------------
    #[test]
    fn rejects_suspend_and_unverified_lir() {
        // 6A: Invoke with suspend: Some(...)
        let mut s_sus = Signature::normal(vec![I], I);
        s_sus.status = Status::SUSPEND;
        let mut lir_sus = Lir {
            sigs: vec![s_sus],
            ..Lir::default()
        };
        lir_sus.funcs.insert(
            sym("main"),
            Fun {
                sig: Sig(0),
                entry: B(0),
                vals: vec![I, U],
                blocks: vec![
                    block(
                        &[0],
                        vec![],
                        Term::Invoke {
                            callee: Target::Prim(YIELD_UNIT),
                            args: vec![],
                            ok: edge(1, &[]),
                            abort: edge(2, &[]),
                            suspend: Some(Suspend {
                                edge: edge(3, &[]),
                                resume_at: B(1),
                                live_across: vec![V(0)],
                            }),
                        },
                    ),
                    block(&[1], vec![], Term::Return(V(0))),
                    block(&[], vec![], Term::Propagate),
                    block(&[], vec![], Term::Propagate),
                ],
            },
        );
        let err = emit_c11(&lir_sus, &[sym("main")], EmitMode::Shared)
            .expect_err("must reject suspend LIR");
        assert!(
            err.iter().any(|e| e.contains("E_NATIVE_UNSUPPORTED")),
            "expected E_NATIVE_UNSUPPORTED, got: {err:?}"
        );

        // 6B: TailCall to suspending target
        let mut s_tc = Signature::normal(vec![], U);
        s_tc.status = Status::SUSPEND;
        let mut lir_tc = Lir {
            sigs: vec![s_tc],
            ..Lir::default()
        };
        lir_tc.funcs.insert(
            sym("main"),
            Fun {
                sig: Sig(0),
                entry: B(0),
                vals: vec![],
                blocks: vec![block(
                    &[],
                    vec![],
                    Term::TailCall(Target::Prim(YIELD_UNIT), vec![]),
                )],
            },
        );
        let err_tc = emit_c11(&lir_tc, &[], EmitMode::Exe { entry: sym("main") })
            .expect_err("must reject suspending tailcall");
        assert!(
            err_tc.iter().any(|e| e.contains("E_NATIVE_UNSUPPORTED")),
            "expected E_NATIVE_UNSUPPORTED, got: {err_tc:?}"
        );

        // 6C: Unverified/malformed LIR (leaked owner) must be refused!
        let r0 = Val::owned(Rep::Ref(Layout(0)));
        let mut lir_bad = Lir {
            layouts: vec![LayoutDef {
                kind: LayoutKind::Heap,
                size: 32,
                align: 8,
                fields: vec![I, I],
                offsets: vec![16, 24],
                tags: BTreeSet::from([0]),
                allocation_class: 1,
            }],
            sigs: vec![Signature::normal(vec![r0], U)],
            ..Lir::default()
        };
        lir_bad.funcs.insert(
            sym("main"),
            Fun {
                sig: Sig(0),
                entry: B(0),
                vals: vec![r0, U],
                blocks: vec![block(
                    &[0],
                    vec![inst(&[1], Op::Const(Literal::Unit))],
                    Term::Return(V(1)),
                )],
            },
        );
        let err_bad = emit_c11(&lir_bad, &[sym("main")], EmitMode::Shared)
            .expect_err("must reject unverified LIR");
        assert!(
            err_bad.iter().any(|e| e.contains("leaked owner")),
            "expected verifier error, got: {err_bad:?}"
        );
    }

    // -------------------------------------------------------------------------
    // TEST 7: Edge cases — parallel-copy swap backedge, TailCall, FreeToken on
    //         abort, Mask/DupEvidence, i64::MIN / -0.0 consts, Pod with padding!
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_parallel_copy_swap_tailcall_freetoken_and_padded_pod() {
        let label_e = Label {
            effect: sym("E"),
            args: vec![],
            instance: Instance::Ambient,
        };
        let cell_layout = LayoutDef {
            kind: LayoutKind::Heap,
            size: 32,
            align: 8,
            fields: vec![I, I],
            offsets: vec![16, 24],
            tags: BTreeSet::from([0]),
            allocation_class: 1,
        };
        // Padded Pod: U8 at 0, I32 at 4, I64 at 8, align 16, size 32!
        let padded_pod = LayoutDef {
            kind: LayoutKind::Pod,
            size: 32,
            align: 16,
            fields: vec![Val::copy(Rep::U8), I32V, I],
            offsets: vec![0, 4, 8],
            tags: BTreeSet::from([0]),
            allocation_class: 0,
        };
        let pod_v = Val::copy(Rep::Pod(Layout(1)));
        let r0 = Val::owned(Rep::Ref(Layout(0)));
        let k0 = Val::owned(Rep::Token(Layout(0)));

        // Sig 0: swap_loop(a: I, b: I, steps: I) -> I  (parallel-copy swaps (a, b) -> (b, a) every step!)
        // After 5 swaps of (100, 7), a == 7, b == 100 -> returns a (7)!
        let s_swap = Signature::normal(vec![I, I, I], I);
        let swap_loop = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![I, I, I, I, I, I, I, I, C, I],
            blocks: vec![
                block(
                    &[0, 1, 2],
                    vec![
                        inst(&[3], Op::Const(Literal::I64(0))),
                        inst(&[4], Op::Const(Literal::I64(1))),
                    ],
                    Term::Jump(edge(1, &[0, 1, 3])),
                ),
                block(
                    &[5, 6, 7],
                    vec![inst(&[8], Op::Pure(EQ_I64, vec![V(7), V(2)]))],
                    Term::Branch(V(8), edge(3, &[]), edge(2, &[])),
                ),
                block(
                    &[],
                    vec![inst(&[9], Op::Pure(ADD_I64, vec![V(7), V(4)]))],
                    // Swap V(5) and V(6) in parallel on backedge!
                    Term::Jump(edge(1, &[6, 5, 9])),
                ),
                block(&[], vec![], Term::Return(V(5))),
            ],
        };

        // Sig 1: tail_entry(a: I, b: I, n: I) -> I  (TailCall -> swap_loop)
        let tail_entry = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![I, I, I],
            blocks: vec![block(
                &[0, 1, 2],
                vec![],
                Term::TailCall(Target::Direct(sym("swap_loop")), vec![V(0), V(1), V(2)]),
            )],
        };

        // Sig 2: token_abort_cleanup(cell: r0) -> I (Status::ABORT)
        // DropReuse(cell) -> tok, Invoke ABORT_UNIT -> abort path frees token via FreeToken!
        let mut s_tok = Signature::normal(vec![r0], I);
        s_tok.status = Status::ABORT;
        let tok_fun = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![r0, k0, U, I],
            blocks: vec![
                block(
                    &[0],
                    vec![inst(&[1], Op::DropReuse(Layout(0), V(0)))],
                    Term::Invoke {
                        callee: Target::Prim(ABORT_UNIT),
                        args: vec![],
                        ok: edge(1, &[]),
                        abort: edge(2, &[]),
                        suspend: None,
                    },
                ),
                block(
                    &[2],
                    vec![
                        inst(&[], Op::FreeToken(V(1))),
                        inst(&[3], Op::Const(Literal::I64(0))),
                    ],
                    Term::Return(V(3)),
                ),
                block(&[], vec![inst(&[], Op::FreeToken(V(1)))], Term::Propagate),
            ],
        };

        // main(): tests padded_pod Pack/Field, i64::MIN const, Mask/DupEvidence, TailCall swap_loop,
        // and caught abort with FreeToken cleanup!
        let s_main = Signature::normal(vec![], I);
        let main_fun = Fun {
            sig: Sig(2),
            entry: B(0),
            vals: vec![
                Val::copy(Rep::U8), I32V, I, pod_v, I, // 0..4: padded pod (val=35)
                I, I, I, I, // 5..8: swap_loop(100, 7, 5) -> 7
                P, EV, EV, EV, // 9..12: prompt + mask + dup_evidence
                r0, I, I32V, ER, I, // 13..17: cell, ok_res, op, pkt, sum
                I, // 18: i64::MIN test
            ],
            blocks: vec![
                block(
                    &[],
                    vec![
                        inst(&[0], Op::Const(Literal::U8(9))),
                        inst(&[1], Op::Const(Literal::I32(-12))),
                        inst(&[2], Op::Const(Literal::I64(35))),
                        inst(&[3], Op::Pack(Layout(1), vec![V(0), V(1), V(2)])),
                        inst(&[4], Op::Field(V(3), 2)),
                        inst(&[5], Op::Const(Literal::I64(100))),
                        inst(&[6], Op::Const(Literal::I64(7))),
                        inst(&[7], Op::Const(Literal::I64(5))),
                        inst(
                            &[8],
                            Op::Call(Target::Direct(sym("tail_entry")), vec![V(5), V(6), V(7)]),
                        ),
                        inst(&[18], Op::Const(Literal::I64(i64::MIN))),
                        inst(&[9], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                        inst(&[10], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                        inst(&[11], Op::Mask(V(10), label_e.clone())),
                        inst(&[12], Op::DupEvidence(V(11), label_e.clone())),
                        inst(
                            &[],
                            Op::PushPrompt {
                                prompt: V(9),
                                handler: HandlerId(0),
                                outer_evidence: V(12),
                                state: None,
                            },
                        ),
                        inst(&[13], Op::Pack(Layout(0), vec![V(4), V(18)])),
                    ],
                    Term::Invoke {
                        callee: Target::Direct(sym("token_abort_cleanup")),
                        args: vec![V(13)],
                        ok: edge(1, &[]),
                        abort: edge(2, &[]),
                        suspend: None,
                    },
                ),
                block(
                    &[14],
                    vec![inst(&[], Op::PopPrompt(V(9)))],
                    Term::Return(V(14)),
                ),
                block(
                    &[],
                    vec![],
                    Term::ClaimAbort {
                        prompt: V(9),
                        matched: edge(3, &[]),
                        unmatched: edge(4, &[]),
                    },
                ),
                block(
                    &[15, 16],
                    vec![
                        inst(&[], Op::Drop(V(16))),
                        inst(&[], Op::PopPrompt(V(9))),
                        inst(&[17], Op::Pure(ADD_I64, vec![V(4), V(8)])),
                    ],
                    Term::Return(V(17)),
                ),
                cold_block(&[], vec![], Term::Trap(TrapCode::Explicit, SpanId(99)), 99),
            ],
        };

        let mut lir = Lir {
            layouts: vec![cell_layout, padded_pod],
            sigs: vec![s_swap, s_tok, s_main],
            handlers: vec![HandlerDesc {
                label: label_e,
                scoped_instance: false,
                clauses: vec![],
                state: None,
            }],
            ..Lir::default()
        };
        lir.funcs.insert(sym("swap_loop"), swap_loop);
        lir.funcs.insert(sym("tail_entry"), tail_entry);
        lir.funcs.insert(sym("token_abort_cleanup"), tok_fun);
        lir.funcs.insert(sym("main"), main_fun);

        let c_code = emit_c11(&lir, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 edge cases");
        let (code, stdout, stderr) = compile_and_run_exe("test7_edge_cases", &c_code, &[], true);
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(stdout.trim(), "42"); // 35 (padded pod) + 7 (parallel-copy swap after 5 swaps)
        let (allocs, _reuses, frees, live) = parse_stats(&stderr);
        assert_eq!(allocs, 1);
        assert_eq!(frees, 1, "FreeToken on abort path must free the token");
        assert_eq!(live, 0, "zero leaks");
    }

    // -------------------------------------------------------------------------
    // TEST 8: Remaining op/term coverage — Borrow, PushPrompt with owned state &
    //         handler clauses, indirect ArmFinally, cyclic FnPtr sig, Switch on
    //         scalars/Pod, and bit-exact F32 / -0.0 F64 constants!
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_borrow_stateful_prompt_indirect_finally_cyclic_fnptr_and_switch() {
        let label_s = Label {
            effect: sym("StatefulEff"),
            args: vec![],
            instance: Instance::Ambient,
        };
        let cell_layout = LayoutDef {
            kind: LayoutKind::Heap,
            size: 32,
            align: 8,
            fields: vec![I, I],
            offsets: vec![16, 24],
            tags: BTreeSet::from([0]),
            allocation_class: 1,
        };
        let zst_pod = LayoutDef {
            kind: LayoutKind::Pod,
            size: 0,
            align: 1,
            fields: vec![U],
            offsets: vec![0],
            tags: BTreeSet::from([0]),
            allocation_class: 0,
        };
        let r0 = Val::owned(Rep::Ref(Layout(0)));
        let br0 = Val::borrowed(Rep::Ref(Layout(0)));
        let zst_v = Val::copy(Rep::Pod(Layout(1)));

        // Sig 0: cyclic FnPtr signature! fn(FnPtr(Sig(0)), I64) -> I64
        let fn_cyc = Val::copy(Rep::FnPtr(Sig(0)));
        let s_cyc = Signature::normal(vec![fn_cyc, I], I);
        // Sig 1: indirect finalizer fn(Ref(0)) -> Unit
        let s_fin = Signature::normal(vec![r0], U);
        let fn_fin = Val::copy(Rep::FnPtr(Sig(1)));
        // Sig 2: stateful clause fn(Evidence, Borrowed Ref(0), I64) -> I64 (conforms to F6 clause ABI)
        let s_clause = Signature::normal(vec![EV, br0, I], I);
        // Sig 3: main() -> I64
        let s_main = Signature::normal(vec![], I);

        // cyc_apply(f: FnPtr(0), x: I64) -> if x == 0 { return 10 } else { return x + 1 }
        // (and called via FnRef(cyc_apply) passing itself as arg0 to test cyclic struct-wrapped FnPtr!)
        let cyc_step = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![fn_cyc, I, I, C, I, I, I],
            blocks: vec![
                block(
                    &[0, 1],
                    vec![
                        inst(&[2], Op::Const(Literal::I64(0))),
                        inst(&[3], Op::Pure(EQ_I64, vec![V(1), V(2)])),
                    ],
                    Term::Branch(V(3), edge(1, &[]), edge(2, &[])),
                ),
                block(
                    &[],
                    vec![inst(&[4], Op::Const(Literal::I64(10)))],
                    Term::Return(V(4)),
                ),
                block(
                    &[],
                    vec![
                        inst(&[5], Op::Const(Literal::I64(0))),
                        inst(
                            &[6],
                            Op::Call(Target::Indirect(V(0), Sig(0)), vec![V(0), V(5)]),
                        ),
                    ],
                    Term::Return(V(6)),
                ),
            ],
        };

        // drop_fin(c: Ref(0)) -> Unit
        let drop_fin = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![r0, U],
            blocks: vec![block(
                &[0],
                vec![
                    inst(&[], Op::Drop(V(0))),
                    inst(&[1], Op::Const(Literal::Unit)),
                ],
                Term::Return(V(1)),
            )],
        };

        // clause_fn(ev: EV, st: Borrowed Ref(0), x: I64) -> st.f0 + x
        let clause_fn = Fun {
            sig: Sig(2),
            entry: B(0),
            vals: vec![EV, br0, I, I, I],
            blocks: vec![block(
                &[0, 1, 2],
                vec![
                    inst(&[3], Op::Field(V(1), 0)),
                    inst(&[4], Op::Pure(ADD_I64, vec![V(3), V(2)])),
                ],
                Term::Return(V(4)),
            )],
        };

        // main():
        // 1) Create cell {25, 7}, Borrow(cell), read fields via borrow -> 32.
        // 2) PushPrompt with state: Some(state_cell) (owned Ref, auto-dropped by kt_prompt_pop!),
        //    and ArmFinally using Target::Indirect(FnRef(drop_fin), [cell]).
        // 3) RunFinally + PopPrompt.
        // 4) Call cyclic FnPtr: cyc_step(cyc_step, 1) -> 10.
        // 5) Pack ZST pod, Switch on Pod, Switch on I64 -> return 32 + 10 = 42!
        let main_fun = Fun {
            sig: Sig(3),
            entry: B(0),
            vals: vec![
                I, I, r0, br0, I, I, I, // 0..6: cell, borrow, fields, sum=32
                r0, P, EV, fn_fin, // 7..10: state_cell, prompt, ev, fin_fnref
                fn_cyc, I, I, // 11..13: cyc_fnref, 1, cyc_res=10
                U, zst_v, // 14..15: unit, zst_pod
                F, Val::copy(Rep::F32), // 16..17: -0.0 f64, 1.25 f32
                I, I, // 18: total=42, 19: bad=-1
            ],
            blocks: vec![
                block(
                    &[],
                    vec![
                        inst(&[0], Op::Const(Literal::I64(25))),
                        inst(&[1], Op::Const(Literal::I64(7))),
                        inst(&[2], Op::Pack(Layout(0), vec![V(0), V(1)])),
                        inst(&[3], Op::Borrow(V(2))),
                        inst(&[4], Op::Field(V(3), 0)),
                        inst(&[5], Op::Field(V(3), 1)),
                        inst(&[6], Op::Pure(ADD_I64, vec![V(4), V(5)])),
                        inst(&[7], Op::Pack(Layout(0), vec![V(0), V(1)])),
                        inst(&[8], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                        inst(&[9], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                        inst(
                            &[],
                            Op::PushPrompt {
                                prompt: V(8),
                                handler: HandlerId(0),
                                outer_evidence: V(9),
                                state: Some(V(7)),
                            },
                        ),
                        inst(&[10], Op::FnRef(sym("drop_fin"))),
                        inst(
                            &[],
                            Op::ArmFinally(V(8), Target::Indirect(V(10), Sig(1)), vec![V(2)]),
                        ),
                        inst(&[], Op::RunFinally(V(8))),
                        inst(&[], Op::PopPrompt(V(8))),
                        inst(&[11], Op::FnRef(sym("cyc_step"))),
                        inst(&[12], Op::Const(Literal::I64(1))),
                        inst(
                            &[13],
                            Op::Call(Target::Indirect(V(11), Sig(0)), vec![V(11), V(12)]),
                        ),
                        inst(&[14], Op::Const(Literal::Unit)),
                        inst(&[15], Op::Pack(Layout(1), vec![V(14)])),
                        inst(&[16], Op::Const(Literal::F64((-0.0f64).to_bits()))),
                        inst(&[17], Op::Const(Literal::F32(1.25f32.to_bits()))),
                    ],
                    Term::Switch(V(15), vec![(0, edge(1, &[]))], edge(2, &[])),
                ),
                block(
                    &[],
                    vec![inst(&[18], Op::Pure(ADD_I64, vec![V(6), V(13)]))],
                    Term::Switch(V(18), vec![(42, edge(3, &[]))], edge(2, &[])),
                ),
                block(
                    &[],
                    vec![inst(&[19], Op::Const(Literal::I64(-1)))],
                    Term::Return(V(19)),
                ),
                block(&[], vec![], Term::Return(V(18))),
            ],
        };

        let mut lir = Lir {
            layouts: vec![cell_layout, zst_pod],
            sigs: vec![s_cyc, s_fin, s_clause, s_main],
            handlers: vec![HandlerDesc {
                label: label_s,
                scoped_instance: false,
                clauses: vec![sym("clause_fn")],
                state: Some(r0),
            }],
            ..Lir::default()
        };
        lir.funcs.insert(sym("cyc_step"), cyc_step);
        lir.funcs.insert(sym("drop_fin"), drop_fin);
        lir.funcs.insert(sym("clause_fn"), clause_fn);
        lir.funcs.insert(sym("main"), main_fun);

        let c_code = emit_c11(&lir, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 test8");
        let (code, stdout, stderr) = compile_and_run_exe("test8_full_ops", &c_code, &[], true);
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(stdout.trim(), "42");
        let (allocs, _reuses, frees, live) = parse_stats(&stderr);
        assert_eq!(allocs, 2, "cell + stateful prompt state_cell");
        assert_eq!(frees, 2, "indirect ArmFinally + kt_prompt_pop both freed cleanly");
        assert_eq!(live, 0, "zero leaks");
    }

    // -------------------------------------------------------------------------
    // TEST 9 (F1 + F2): Nested normal-return & nested locally-claimed-abort
    //         where an inner finalizer traps BEFORE outer finalizers run
    //         (including trapping finalizer holding an active stack KtPrompt!)
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_f1_f2_nested_finalizer_traps_normal_and_locally_claimed_abort() {
        let lbl_outer = Label {
            effect: sym("OuterF2"),
            args: vec![],
            instance: Instance::Ambient,
        };
        let lbl_mid = Label {
            effect: sym("MidF2"),
            args: vec![],
            instance: Instance::Ambient,
        };
        let lbl_inner = Label {
            effect: sym("InnerF2"),
            args: vec![],
            instance: Instance::Ambient,
        };

        // 9A: Nested normal return — inner finalizer traps (with an active inner stack KtPrompt!).
        //     A trap is fatal: neither the outer finalizer nor post-outer-prompt code may run,
        //     and the first trap's details are kept.
        let s_main = Signature::normal(vec![], I);
        let s_void = Signature::normal(vec![], U);
        let s_log = Signature::normal(vec![I], U);

        // fin_with_prompt(tag: I) -> U: pushes a local stack KtPrompt, calls extern log_fin(tag)
        // (which traps for tag == 1 BEFORE PopPrompt runs, exercising F1 saved_prompts restore!),
        // then pops prompt normally if it didn't trap.
        let fin_with_prompt = Fun {
            sig: Sig(2),
            entry: B(0),
            vals: vec![I, P, EV, U],
            blocks: vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[2], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(1),
                            handler: HandlerId(2),
                            outer_evidence: V(2),
                            state: None,
                        },
                    ),
                    inst(&[3], Op::Call(Target::Extern(sym("log_fin")), vec![V(0)])),
                    inst(&[], Op::PopPrompt(V(1))),
                ],
                Term::Return(V(3)),
            )],
        };

        // inner_normal(): pushes P_inner, arms fin_with_prompt(1), runs RunFinally + PopPrompt, returns ()
        let inner_normal = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![P, EV, I, U],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(&[2], Op::Const(Literal::I64(1))),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(2),
                            outer_evidence: V(1),
                            state: None,
                        },
                    ),
                    inst(
                        &[],
                        Op::ArmFinally(V(0), Target::Direct(sym("fin_with_prompt")), vec![V(2)]),
                    ),
                    inst(&[], Op::RunFinally(V(0))),
                    inst(&[], Op::PopPrompt(V(0))),
                    inst(&[3], Op::Const(Literal::Unit)),
                ],
                Term::Return(V(3)),
            )],
        };

        // main_normal(): pushes P_outer, arms log_fin(2), calls inner_normal(),
        // runs RunFinally(P_outer), PopPrompt(P_outer), then calls log_fin(99) (MUST NOT RUN!).
        let main_normal = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![P, EV, I, U, I, U, I],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(&[2], Op::Const(Literal::I64(2))),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(0),
                            outer_evidence: V(1),
                            state: None,
                        },
                    ),
                    inst(
                        &[],
                        Op::ArmFinally(V(0), Target::Extern(sym("log_fin")), vec![V(2)]),
                    ),
                    inst(&[3], Op::Call(Target::Direct(sym("inner_normal")), vec![])),
                    inst(&[], Op::RunFinally(V(0))),
                    inst(&[], Op::PopPrompt(V(0))),
                    inst(&[4], Op::Const(Literal::I64(99))),
                    inst(&[5], Op::Call(Target::Extern(sym("log_fin")), vec![V(4)])),
                    inst(&[6], Op::Const(Literal::I64(0))),
                ],
                Term::Return(V(6)),
            )],
        };

        let mut lir_norm = Lir {
            sigs: vec![s_main.clone(), s_void, s_log.clone()],
            handlers: vec![
                HandlerDesc {
                    label: lbl_outer.clone(),
                    scoped_instance: false,
                    clauses: vec![],
                    state: None,
                },
                HandlerDesc {
                    label: lbl_mid.clone(),
                    scoped_instance: false,
                    clauses: vec![],
                    state: None,
                },
                HandlerDesc {
                    label: lbl_inner.clone(),
                    scoped_instance: false,
                    clauses: vec![],
                    state: None,
                },
            ],
            ..Lir::default()
        };
        lir_norm.externs.insert(sym("log_fin"), Sig(2));
        lir_norm.funcs.insert(sym("fin_with_prompt"), fin_with_prompt.clone());
        lir_norm.funcs.insert(sym("inner_normal"), inner_normal);
        lir_norm.funcs.insert(sym("main"), main_normal);

        let c_norm = emit_c11(&lir_norm, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 F2 normal");
        let helpers_norm = r#"
#include "runtime_v2.h"
#include <stdio.h>
uint8_t log_fin(KtCtx *ctx, int64_t tag) {
    printf("NORM_FIN:%lld\n", (long long)tag);
    fflush(stdout);
    if (tag == 1) {
        kt_trap(ctx, KT_ERR_INVALID, 201U, "inner normal finalizer trap");
    }
    if (tag == 2) {
        /* Second trap in outer finalizer must NOT overwrite first trap (201)! */
        kt_trap(ctx, KT_ERR_OVERFLOW, 202U, "outer second trap");
    }
    return 0;
}
"#;
        let (cn, outn, errn) = compile_and_run_exe(
            "test9a_f1_f2_normal_return",
            &c_norm,
            &[("h.c", helpers_norm)],
            false,
        );
        assert_eq!(cn, 3, "expected trap exit 3, stderr:\n{errn}");
        assert_eq!(
            outn, "NORM_FIN:1\n",
            "a trap is fatal: neither the outer finalizer nor tag 99 may run after the inner trap"
        );
        assert!(
            errn.contains("inner normal finalizer trap") && errn.contains("at 201"),
            "first deferred trap (201) must be raised, got:\n{errn}"
        );

        // 9B: Nested locally-claimed abort — main (P_outer, F_outer) -> middle (P_mid, F_mid) ->
        //     inner (P_inner, F_inner traps + F1 active prompt) aborts targeting P_mid!
        //     middle claims abort locally (MUST NOT flush early!), pops P_mid, returns to main;
        //     main runs F_outer, pops P_outer -> first deferred trap (301) fires before tag 99!
        let mut s_abort = Signature::normal(vec![], U);
        s_abort.status = Status::ABORT;

        // inner_abort(): pushes P_inner, arms fin_with_prompt(1), invokes extern abort_to_parent()
        let inner_abort = Fun {
            sig: Sig(3),
            entry: B(0),
            vals: vec![P, EV, I, U, I32V, ER, U],
            blocks: vec![
                block(
                    &[],
                    vec![
                        inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                        inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                        inst(&[2], Op::Const(Literal::I64(1))),
                        inst(
                            &[],
                            Op::PushPrompt {
                                prompt: V(0),
                                handler: HandlerId(2),
                                outer_evidence: V(1),
                                state: None,
                            },
                        ),
                        inst(
                            &[],
                            Op::ArmFinally(V(0), Target::Direct(sym("fin_with_prompt")), vec![V(2)]),
                        ),
                    ],
                    Term::Invoke {
                        callee: Target::Extern(sym("abort_to_parent")),
                        args: vec![],
                        ok: edge(1, &[]),
                        abort: edge(2, &[]),
                        suspend: None,
                    },
                ),
                block(
                    &[3],
                    vec![
                        inst(&[], Op::RunFinally(V(0))),
                        inst(&[], Op::PopPrompt(V(0))),
                    ],
                    Term::Return(V(3)),
                ),
                block(
                    &[],
                    vec![inst(&[], Op::RunFinally(V(0)))],
                    Term::ClaimAbort {
                        prompt: V(0),
                        matched: edge(3, &[]),
                        unmatched: edge(4, &[]),
                    },
                ),
                block(
                    &[4, 5],
                    vec![
                        inst(&[], Op::Drop(V(5))),
                        inst(&[], Op::PopPrompt(V(0))),
                        inst(&[6], Op::Const(Literal::Unit)),
                    ],
                    Term::Return(V(6)),
                ),
                block(&[], vec![inst(&[], Op::PopPrompt(V(0)))], Term::Propagate),
            ],
        };

        // middle_claim(): pushes P_mid, arms log_fin(2), invokes inner_abort();
        // on abort: RunFinally(P_mid), ClaimAbort(P_mid) MATCHES locally, drops pkt, pops P_mid, returns ()!
        let middle_claim = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![P, EV, I, U, I32V, ER, U],
            blocks: vec![
                block(
                    &[],
                    vec![
                        inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                        inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                        inst(&[2], Op::Const(Literal::I64(2))),
                        inst(
                            &[],
                            Op::PushPrompt {
                                prompt: V(0),
                                handler: HandlerId(1),
                                outer_evidence: V(1),
                                state: None,
                            },
                        ),
                        inst(
                            &[],
                            Op::ArmFinally(V(0), Target::Extern(sym("log_fin")), vec![V(2)]),
                        ),
                    ],
                    Term::Invoke {
                        callee: Target::Direct(sym("inner_abort")),
                        args: vec![],
                        ok: edge(1, &[]),
                        abort: edge(2, &[]),
                        suspend: None,
                    },
                ),
                block(
                    &[3],
                    vec![
                        inst(&[], Op::RunFinally(V(0))),
                        inst(&[], Op::PopPrompt(V(0))),
                    ],
                    Term::Return(V(3)),
                ),
                block(
                    &[],
                    vec![inst(&[], Op::RunFinally(V(0)))],
                    Term::ClaimAbort {
                        prompt: V(0),
                        matched: edge(3, &[]),
                        unmatched: edge(4, &[]),
                    },
                ),
                block(
                    &[4, 5],
                    vec![
                        inst(&[], Op::Drop(V(5))),
                        inst(&[], Op::PopPrompt(V(0))),
                        inst(&[6], Op::Const(Literal::Unit)),
                    ],
                    Term::Return(V(6)),
                ),
                cold_block(&[], vec![], Term::Trap(TrapCode::Explicit, SpanId(88)), 88),
            ],
        };

        // main_claim(): pushes P_outer, arms log_fin(3), calls middle_claim(),
        // runs RunFinally(P_outer), PopPrompt(P_outer), then calls log_fin(99) (MUST NOT RUN!).
        let main_claim = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![P, EV, I, U, I, U, I],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(&[2], Op::Const(Literal::I64(3))),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(0),
                            outer_evidence: V(1),
                            state: None,
                        },
                    ),
                    inst(
                        &[],
                        Op::ArmFinally(V(0), Target::Extern(sym("log_fin")), vec![V(2)]),
                    ),
                    inst(&[3], Op::Call(Target::Direct(sym("middle_claim")), vec![])),
                    inst(&[], Op::RunFinally(V(0))),
                    inst(&[], Op::PopPrompt(V(0))),
                    inst(&[4], Op::Const(Literal::I64(99))),
                    inst(&[5], Op::Call(Target::Extern(sym("log_fin")), vec![V(4)])),
                    inst(&[6], Op::Const(Literal::I64(0))),
                ],
                Term::Return(V(6)),
            )],
        };

        let mut lir_claim = Lir {
            sigs: vec![s_main, Signature::normal(vec![], U), s_log, s_abort],
            handlers: vec![
                HandlerDesc {
                    label: lbl_outer,
                    scoped_instance: false,
                    clauses: vec![],
                    state: None,
                },
                HandlerDesc {
                    label: lbl_mid,
                    scoped_instance: false,
                    clauses: vec![],
                    state: None,
                },
                HandlerDesc {
                    label: lbl_inner,
                    scoped_instance: false,
                    clauses: vec![],
                    state: None,
                },
            ],
            ..Lir::default()
        };
        lir_claim.externs.insert(sym("log_fin"), Sig(2));
        lir_claim.externs.insert(sym("abort_to_parent"), Sig(3));
        lir_claim.funcs.insert(sym("fin_with_prompt"), fin_with_prompt);
        lir_claim.funcs.insert(sym("inner_abort"), inner_abort);
        lir_claim.funcs.insert(sym("middle_claim"), middle_claim);
        lir_claim.funcs.insert(sym("main"), main_claim);

        let c_claim = emit_c11(&lir_claim, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 F2 claimed abort");
        let helpers_claim = r#"
#include "runtime_v2.h"
#include <stdio.h>
static KtCons g_pkt = { .h = { .desc_id = KT_D_CONS, .tag = 0, .flags = 0 }, .tail = NULL, .head = 0 };
uint8_t log_fin(KtCtx *ctx, int64_t tag) {
    printf("CLAIM_FIN:%lld\n", (long long)tag);
    fflush(stdout);
    if (tag == 1) {
        kt_trap(ctx, KT_ERR_INVALID, 301U, "inner claimed-abort finalizer trap");
    }
    return 0;
}
uint8_t abort_to_parent(KtCtx *ctx) {
    if (!ctx->prompts || !ctx->prompts->parent) {
        kt_trap(ctx, KT_ERR_INVALID, 0U, "missing parent prompt");
    }
    kt_abort_set(ctx, ctx->prompts->parent, 0U, &g_pkt.h);
    return 0;
}
"#;
        let (cc, outc, errc) = compile_and_run_exe(
            "test9b_f1_f2_claimed_abort",
            &c_claim,
            &[("h.c", helpers_claim)],
            false,
        );
        assert_eq!(cc, 3, "expected trap exit 3, stderr:\n{errc}");
        assert_eq!(
            outc, "CLAIM_FIN:1\n",
            "a trap is fatal: neither the mid (2) nor the outer (3) finalizer, nor 99, may run after it"
        );
        assert!(
            errc.contains("inner claimed-abort finalizer trap") && errc.contains("at 301"),
            "first deferred trap (301) must be raised, got:\n{errc}"
        );
    }

    // -------------------------------------------------------------------------
    // TEST 10 (F3 + F5): Real runtime skip-depth KtEvFrame for Mask & DupEvidence
    //         on BOTH nested same-label ambient prompts AND dynamic scoped prompts
    //         (verified 0-alloc / @fbip(0) clean under ASan/UBSan!)
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_f3_f5_runtime_mask_dup_evidence_and_scoped_prompts() {
        let lbl_eff = Label {
            effect: sym("Eff"),
            args: vec![],
            instance: Instance::Ambient,
        };
        let lbl_other = Label {
            effect: sym("Other"),
            args: vec![],
            instance: Instance::Ambient,
        };
        let lbl_scoped = Label {
            effect: sym("ScopedEff"),
            args: vec![],
            instance: Instance::Skolem(crate::mir::Binder(0)),
        };

        // Extern: find_top_state(ev: EV) -> I64
        // Finds matching prompt using kt_prompt_find_ev(ctx, ev, ctx->prompts->label_key)
        // and returns its state_slot.u.i (or -1 if NULL)!
        let s_find = Signature::normal(vec![EV], I);
        let s_main = Signature::normal(vec![], I);

        // main() (Normative eval.rs innermost-out Dup/Mask semantics):
        // Part A (Ambient nested same-label prompts + unrelated intervening prompt):
        //   P0: Eff(state=100) -> P1: Other(state=999) -> P2: Eff(state=200)
        //   r0  = find_top_state(ev0)             => 200 (hits inner Eff)
        //   ev_mo  = Mask(ev0, Other)
        //   r1  = find_top_state(ev_mo)           => 200 (Mask(Other) does NOT skip Eff!)
        //   ev_me  = Mask(ev_mo, Eff)
        //   r2  = find_top_state(ev_me)           => 100 (Mask(Eff) hits outer Eff!)
        //   ev_de  = DupEvidence(ev_mo, Eff)      // outer Dup
        //   ev_dme = Mask(ev_de, Eff)             // dup<Eff>{ mask<Eff>{ ... } }
        //   r3  = find_top_state(ev_dme)          => 200 (outer Dup cancels inner Mask -> inner Eff!)
        //   ev_mde = DupEvidence(ev_me, Eff)      // mask<Eff>{ dup<Eff>{ ... } }
        //   r3b = find_top_state(ev_mde)          => 100 (inner Dup saturates at 0 -> outer Mask still skips!)
        //   ev_m2  = Mask(ev_me, Eff)
        //   r4  = find_top_state(ev_m2)           => -1  (skip=2 exceeds 2 nested prompts -> NULL!)
        // Part B (Dynamic scoped prompt label key propagation):
        //   P3: ScopedEff(state=777)
        //   r5  = find_top_state(ev0)             => 777 (finds scoped prompt via dynamic label_key)
        //   ev_ms  = Mask(ev0, ScopedEff)
        //   r6  = find_top_state(ev_ms)           => -1  (dynamic label_key skipped!)
        //   ev_ds  = DupEvidence(ev0, ScopedEff)  // outer Dup on scoped label
        //   ev_dms = Mask(ev_ds, ScopedEff)       // dup<Scoped>{ mask<Scoped>{ ... } }
        //   r7  = find_top_state(ev_dms)          => 777 (outer Dup cancels inner Mask on dynamic key!)
        //   ev_mds = DupEvidence(ev_ms, ScopedEff)// mask<Scoped>{ dup<Scoped>{ ... } }
        //   r7b = find_top_state(ev_mds)          => -1  (inner Dup does NOT cancel outer Mask!)
        // Sum = 200+200+100+200+100+(-1)+777+(-1)+777+(-1) = 2351!
        let main_fun = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![
                P, P, P, P, // 0..3: P0, P1, P2, P3
                EV, EV, EV, EV, EV, EV, EV, // 4..10: ev0, ev_mo, ev_me, ev_de, ev_dme, ev_mde, ev_m2
                EV, EV, EV, EV, // 11..14: ev_ms, ev_ds, ev_dms, ev_mds
                I, I, I, I, // 15..18: 100, 999, 200, 777
                I, I, I, I, I, I, // 19..24: r0, r1, r2, r3, r3b, r4
                I, I, I, I, // 25..28: r5, r6, r7, r7b
                I, I, I, I, I, I, I, I, I, // 29..37: partial sums
            ],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[1], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[2], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[3], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[4], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(&[15], Op::Const(Literal::I64(100))),
                    inst(&[16], Op::Const(Literal::I64(999))),
                    inst(&[17], Op::Const(Literal::I64(200))),
                    inst(&[18], Op::Const(Literal::I64(777))),
                    // Push P0 (Eff, 100), P1 (Other, 999), P2 (Eff, 200)
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(0),
                            outer_evidence: V(4),
                            state: Some(V(15)),
                        },
                    ),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(1),
                            handler: HandlerId(1),
                            outer_evidence: V(4),
                            state: Some(V(16)),
                        },
                    ),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(2),
                            handler: HandlerId(0),
                            outer_evidence: V(4),
                            state: Some(V(17)),
                        },
                    ),
                    inst(&[19], Op::Call(Target::Extern(sym("find_top_state")), vec![V(4)])),
                    inst(&[5], Op::Mask(V(4), lbl_other.clone())),
                    inst(&[20], Op::Call(Target::Extern(sym("find_top_state")), vec![V(5)])),
                    inst(&[6], Op::Mask(V(5), lbl_eff.clone())),
                    inst(&[21], Op::Call(Target::Extern(sym("find_top_state")), vec![V(6)])),
                    inst(&[7], Op::DupEvidence(V(5), lbl_eff.clone())),
                    inst(&[8], Op::Mask(V(7), lbl_eff.clone())),
                    inst(&[22], Op::Call(Target::Extern(sym("find_top_state")), vec![V(8)])),
                    inst(&[9], Op::DupEvidence(V(6), lbl_eff.clone())),
                    inst(&[23], Op::Call(Target::Extern(sym("find_top_state")), vec![V(9)])),
                    inst(&[10], Op::Mask(V(6), lbl_eff.clone())),
                    inst(&[24], Op::Call(Target::Extern(sym("find_top_state")), vec![V(10)])),
                    // Push P3 (ScopedEff, 777) on top
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(3),
                            handler: HandlerId(2),
                            outer_evidence: V(4),
                            state: Some(V(18)),
                        },
                    ),
                    inst(&[25], Op::Call(Target::Extern(sym("find_top_state")), vec![V(4)])),
                    inst(&[11], Op::Mask(V(4), lbl_scoped.clone())),
                    inst(&[26], Op::Call(Target::Extern(sym("find_top_state")), vec![V(11)])),
                    inst(&[12], Op::DupEvidence(V(4), lbl_scoped.clone())),
                    inst(&[13], Op::Mask(V(12), lbl_scoped.clone())),
                    inst(&[27], Op::Call(Target::Extern(sym("find_top_state")), vec![V(13)])),
                    inst(&[14], Op::DupEvidence(V(11), lbl_scoped.clone())),
                    inst(&[28], Op::Call(Target::Extern(sym("find_top_state")), vec![V(14)])),
                    // Pop all 4 prompts in LIFO order
                    inst(&[], Op::PopPrompt(V(3))),
                    inst(&[], Op::PopPrompt(V(2))),
                    inst(&[], Op::PopPrompt(V(1))),
                    inst(&[], Op::PopPrompt(V(0))),
                    // Sum r0..r7b
                    inst(&[29], Op::Pure(ADD_I64, vec![V(19), V(20)])),
                    inst(&[30], Op::Pure(ADD_I64, vec![V(29), V(21)])),
                    inst(&[31], Op::Pure(ADD_I64, vec![V(30), V(22)])),
                    inst(&[32], Op::Pure(ADD_I64, vec![V(31), V(23)])),
                    inst(&[33], Op::Pure(ADD_I64, vec![V(32), V(24)])),
                    inst(&[34], Op::Pure(ADD_I64, vec![V(33), V(25)])),
                    inst(&[35], Op::Pure(ADD_I64, vec![V(34), V(26)])),
                    inst(&[36], Op::Pure(ADD_I64, vec![V(35), V(27)])),
                    inst(&[37], Op::Pure(ADD_I64, vec![V(36), V(28)])),
                ],
                Term::Return(V(37)),
            )],
        };

        let mut lir = Lir {
            sigs: vec![s_main, s_find],
            handlers: vec![
                HandlerDesc {
                    label: lbl_eff,
                    scoped_instance: false,
                    clauses: vec![],
                    state: Some(I),
                },
                HandlerDesc {
                    label: lbl_other,
                    scoped_instance: false,
                    clauses: vec![],
                    state: Some(I),
                },
                HandlerDesc {
                    label: lbl_scoped.clone(),
                    scoped_instance: true,
                    clauses: vec![],
                    state: Some(I),
                },
            ],
            ..Lir::default()
        };
        lir.externs.insert(sym("find_top_state"), Sig(1));
        lir.funcs.insert(sym("main"), main_fun);

        let c_code = emit_c11(&lir, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 F3/F5");
        let helpers = r#"
#include "runtime_v2.h"
#include <assert.h>
static size_t g_step = 0;
static const int64_t g_expected[10] = { 200, 200, 100, 200, 100, -1, 777, -1, 777, -1 };
int64_t find_top_state(KtCtx *ctx, KtEvidence ev) {
    assert(ctx->prompts != NULL);
    uint64_t key = ctx->prompts->label_key;
    KtPrompt *p = kt_prompt_find_ev(ctx, ev, key);
    int64_t got = p ? p->state_slot.u.i : -1;
    assert(g_step < 10 && got == g_expected[g_step]);
    ++g_step;
    return got;
}
"#;
        let (code, stdout, stderr) = compile_and_run_exe(
            "test10_f3_f5_evidence",
            &c_code,
            &[("ev_helpers.c", helpers)],
            true,
        );
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(stdout.trim(), "2351");
        let (allocs, _reuses, _frees, live) = parse_stats(&stderr);
        assert_eq!(allocs, 0, "stack KtEvFrame Mask/Dup must perform 0 heap allocations!");
        assert_eq!(live, 0);

        // Verify emit_c11 rejects Mask on a scoped label when no active scoped prompt exists.
        let mut lir_bad_scoped = Lir {
            sigs: vec![Signature::normal(vec![EV], U)],
            handlers: vec![HandlerDesc {
                label: lbl_scoped.clone(),
                scoped_instance: true,
                clauses: vec![],
                state: None,
            }],
            ..Lir::default()
        };
        lir_bad_scoped.funcs.insert(
            sym("bad_scoped"),
            Fun {
                sig: Sig(0),
                entry: B(0),
                vals: vec![EV, EV, U],
                blocks: vec![block(
                    &[0],
                    vec![
                        inst(&[1], Op::Mask(V(0), lbl_scoped)),
                        inst(&[2], Op::Const(Literal::Unit)),
                    ],
                    Term::Return(V(2)),
                )],
            },
        );
        let err = emit_c11(&lir_bad_scoped, &[sym("bad_scoped")], EmitMode::Shared)
            .expect_err("must reject scoped Mask without active scoped prompt");
        assert!(
            err.iter().any(|e| e.contains("scoped prompt")),
            "expected scoped prompt error, got: {err:?}"
        );
    }

    // -------------------------------------------------------------------------
    // TEST 11 (F6): Stateful handler clause wrappers (prompt take/resume,
    //         explicit state pointer, owned vs borrowed state/args, POD state,
    //         out == NULL cleanup) AND invalid clause signature rejection!
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_f6_stateful_handler_clauses_and_rejection() {
        let cell_layout = LayoutDef {
            kind: LayoutKind::Heap,
            size: 32,
            align: 8,
            fields: vec![I, I],
            offsets: vec![16, 24],
            tags: BTreeSet::from([0]),
            allocation_class: 1,
        };
        let dual_layout = LayoutDef {
            kind: LayoutKind::Dual,
            size: 16,
            align: 8,
            fields: vec![F, F],
            offsets: vec![0, 8],
            tags: BTreeSet::from([0]),
            allocation_class: 0,
        };
        let r0 = Val::owned(Rep::Ref(Layout(0)));
        let br0 = Val::borrowed(Rep::Ref(Layout(0)));
        let d1 = Val::copy(Rep::Pod(Layout(1)));

        let lbl_ref = Label {
            effect: sym("RefStateEff"),
            args: vec![],
            instance: Instance::Ambient,
        };
        let lbl_pod = Label {
            effect: sym("PodStateEff"),
            args: vec![],
            instance: Instance::Ambient,
        };

        // Sigs:
        // 0: main() -> I64
        // 1: clause_borrowed(ev: EV, st: BR, x: I64) -> I64  (returns st.f0 + st.f1 + x)
        // 2: clause_owned(ev: EV, st: R, arg: R) -> R        (drops st, drops arg, packs new cell {st.f0 + arg.f0, st.f1 + arg.f1})
        // 3: clause_pod(ev: EV, st: Dual, add: I64) -> I64   (returns add + 1000)
        // 4: extern invoke_clauses() -> I64
        let s_main = Signature::normal(vec![], I);
        let s_cl_br = Signature::normal(vec![EV, br0, I], I);
        let s_cl_own = Signature::normal(vec![EV, r0, r0], r0);
        let s_cl_pod = Signature::normal(vec![EV, d1, I], I);
        let s_invoke = Signature::normal(vec![], I);

        let cl_br = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![EV, br0, I, I, I, I, I],
            blocks: vec![block(
                &[0, 1, 2],
                vec![
                    inst(&[3], Op::Field(V(1), 0)),
                    inst(&[4], Op::Field(V(1), 1)),
                    inst(&[5], Op::Pure(ADD_I64, vec![V(3), V(4)])),
                    inst(&[6], Op::Pure(ADD_I64, vec![V(5), V(2)])),
                ],
                Term::Return(V(6)),
            )],
        };

        let cl_own = Fun {
            sig: Sig(2),
            entry: B(0),
            vals: vec![EV, r0, r0, I, I, I, I, I, I, r0],
            blocks: vec![block(
                &[0, 1, 2],
                vec![
                    inst(&[3], Op::Field(V(1), 0)),
                    inst(&[4], Op::Field(V(1), 1)),
                    inst(&[5], Op::Field(V(2), 0)),
                    inst(&[6], Op::Field(V(2), 1)),
                    inst(&[], Op::Drop(V(1))),
                    inst(&[], Op::Drop(V(2))),
                    inst(&[7], Op::Pure(ADD_I64, vec![V(3), V(5)])),
                    inst(&[8], Op::Pure(ADD_I64, vec![V(4), V(6)])),
                    inst(&[9], Op::Pack(Layout(0), vec![V(7), V(8)])),
                ],
                Term::Return(V(9)),
            )],
        };

        let cl_pod = Fun {
            sig: Sig(3),
            entry: B(0),
            vals: vec![EV, d1, I, I, I],
            blocks: vec![block(
                &[0, 1, 2],
                vec![
                    inst(&[3], Op::Const(Literal::I64(1000))),
                    inst(&[4], Op::Pure(ADD_I64, vec![V(2), V(3)])),
                ],
                Term::Return(V(4)),
            )],
        };

        let main_fun = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![
                P, P, EV, // 0..2
                I, I, r0, // 3..5: state cell {10, 20}
                F, F, d1, // 6..8: state dual (1.5, 2.5)
                I, // 9: result
            ],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[1], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[2], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(&[3], Op::Const(Literal::I64(10))),
                    inst(&[4], Op::Const(Literal::I64(20))),
                    inst(&[5], Op::Pack(Layout(0), vec![V(3), V(4)])),
                    inst(&[6], Op::Const(Literal::F64(1.5f64.to_bits()))),
                    inst(&[7], Op::Const(Literal::F64(2.5f64.to_bits()))),
                    inst(&[8], Op::Pack(Layout(1), vec![V(6), V(7)])),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(0),
                            outer_evidence: V(2),
                            state: Some(V(5)),
                        },
                    ),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(1),
                            handler: HandlerId(1),
                            outer_evidence: V(2),
                            state: Some(V(8)),
                        },
                    ),
                    inst(&[9], Op::Call(Target::Extern(sym("invoke_clauses")), vec![])),
                    inst(&[], Op::PopPrompt(V(1))),
                    inst(&[], Op::PopPrompt(V(0))),
                ],
                Term::Return(V(9)),
            )],
        };

        let mut lir = Lir {
            layouts: vec![cell_layout, dual_layout],
            sigs: vec![s_main, s_cl_br, s_cl_own, s_cl_pod, s_invoke],
            handlers: vec![
                HandlerDesc {
                    label: lbl_ref.clone(),
                    scoped_instance: false,
                    clauses: vec![sym("clause_borrowed"), sym("clause_owned")],
                    state: Some(r0),
                },
                HandlerDesc {
                    label: lbl_pod,
                    scoped_instance: false,
                    clauses: vec![sym("clause_pod")],
                    state: Some(d1),
                },
            ],
            ..Lir::default()
        };
        lir.externs.insert(sym("invoke_clauses"), Sig(4));
        lir.funcs.insert(sym("clause_borrowed"), cl_br);
        lir.funcs.insert(sym("clause_owned"), cl_own);
        lir.funcs.insert(sym("clause_pod"), cl_pod);
        lir.funcs.insert(sym("main"), main_fun);

        let c_code = emit_c11(&lir, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 F6 stateful clauses");
        let helpers = r#"
#include "runtime_v2.h"
#include <assert.h>
typedef struct { KtHeader h; int64_t a; int64_t b; } TestCell;
int64_t invoke_clauses(KtCtx *ctx) {
    KtPrompt *p_pod = ctx->prompts;
    KtPrompt *p_ref = p_pod->parent;
    assert(p_pod && p_ref && p_pod->clauses && p_ref->clauses);

    /* 1. Direct prompt take/resume via state == NULL for borrowed-state clause */
    KtValue arg1[1] = { kt_int(5) };
    KtValue out1 = kt_unit();
    p_ref->clauses[0](ctx, NULL, p_ref, arg1, NULL, &out1);
    assert(p_ref->occupied == 1);
    assert(out1.tag == KT_INT && out1.u.i == 35); /* 10 + 20 + 5 */

    /* 2. Explicit state pointer for owned-state + owned-arg clause (allocates {13, 24}) */
    TestCell *arg_cell = (TestCell *)kt_alloc(ctx, KT_D_BUILTIN_COUNT + 0U, 0U);
    arg_cell->a = 3; arg_cell->b = 4;
    KtValue arg2[1] = { kt_ref(&arg_cell->h) };
    KtValue taken = kt_prompt_take(ctx, p_ref);
    KtValue out2 = kt_unit();
    p_ref->clauses[1](ctx, NULL, p_ref, arg2, &taken, &out2);
    assert(out2.tag == KT_REF && out2.u.p != NULL);
    TestCell *res_cell = (TestCell *)out2.u.p;
    int64_t sum2 = res_cell->a + res_cell->b; /* 13 + 24 = 37 */
    kt_value_drop(ctx, out2);
    /* Also call with out == NULL to verify owned return value is dropped cleanly */
    p_ref->clauses[1](ctx, NULL, p_ref, arg2, &taken, NULL);
    kt_value_drop(ctx, arg2[0]);
    KtValue dummy_out = kt_unit();
    kt_prompt_resume(ctx, p_ref, kt_unit(), taken, &dummy_out);
    assert(p_ref->occupied == 1);

    /* 3. POD-state handler clause via prompt take/resume */
    KtValue arg3[1] = { kt_int(7) };
    KtValue out3 = kt_unit();
    p_pod->clauses[0](ctx, NULL, p_pod, arg3, NULL, &out3);
    assert(p_pod->occupied == 1);
    assert(out3.tag == KT_INT && out3.u.i == 1007);

    return out1.u.i + sum2 + out3.u.i; /* 35 + 37 + 1007 = 1079 */
}
"#;
        let (code, stdout, stderr) = compile_and_run_exe(
            "test11_f6_stateful_clauses",
            &c_code,
            &[("clause_helpers.c", helpers)],
            true,
        );
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(stdout.trim(), "1079");
        let (_allocs, _reuses, _frees, live) = parse_stats(&stderr);
        assert_eq!(live, 0, "zero leaks across borrowed/owned/POD clause invocations");

        // Verify emit_c11 rejects an invalid stateful clause signature (wrong state param type).
        let mut lir_bad = lir.clone();
        lir_bad.sigs.push(Signature::normal(vec![EV, I], I));
        let bad_sig_id = Sig((lir_bad.sigs.len() - 1) as u32);
        lir_bad.funcs.insert(
            sym("bad_clause"),
            Fun {
                sig: bad_sig_id,
                entry: B(0),
                vals: vec![EV, I],
                blocks: vec![block(&[0, 1], vec![], Term::Return(V(1)))],
            },
        );
        lir_bad.handlers[0].clauses = vec![sym("bad_clause")];
        let err = emit_c11(&lir_bad, &[], EmitMode::Exe { entry: sym("main") })
            .expect_err("must reject invalid stateful clause signature");
        assert!(
            err.iter().any(|e| e.contains("does not match handler state")),
            "expected clause ABI error, got: {err:?}"
        );
    }

    // -------------------------------------------------------------------------
    // TEST 12 (F8): Complete C11 identifier namespace validation + -Wshadow hygiene
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_f8_c11_namespace_validation_and_shadow_hygiene() {
        let base_lir = || -> Lir {
            let mut l = Lir {
                sigs: vec![Signature::normal(vec![], I)],
                ..Lir::default()
            };
            l.funcs.insert(
                sym("ok_fn"),
                Fun {
                    sig: Sig(0),
                    entry: B(0),
                    vals: vec![I],
                    blocks: vec![block(
                        &[],
                        vec![inst(&[0], Op::Const(Literal::I64(1)))],
                        Term::Return(V(0)),
                    )],
                },
            );
            l
        };

        // All reserved/conflicting extern names must be rejected by emit_c11!
        let bad_externs = [
            "int",
            "return",
            "restrict",
            "_Alignas",
            "_Atomic",
            "_Generic",
            "_Noreturn",
            "_Static_assert",
            "_Thread_local",
            "_hidden",
            "foo__bar",
            "123bad",
            "foo-bar",
            "main",
            "kt_alloc",
            "KT_ERR_OOM",
            "K_OK",
            "KtHeader",
            "ker_init",
            "Ker_rt",
            "KER_X",
            "printf",
            "malloc",
            "memcpy",
            "abort",
            "pthread_create",
            "atomic_init",
            // Comprehensive C11 §7.31 + POSIX reserved macros / typedefs / stdlib names
            "INT16_MAX",
            "isalpha",
            "strwidget",
            "memwidget",
            "wcswidget",
            "cerf",
            "strsignal",
            "fwide",
            "memory_widget",
            "INT8_MIN",
            "UINT64_MAX",
            "INT64_C",
            "PTRDIFF_MAX",
            "SIZE_MAX",
            "RSIZE_MAX",
            "SIG_DFL",
            "SIGINT",
            "SIGSEGV",
            "WCHAR_MAX",
            "WINT_MAX",
            "PRId64",
            "PRIxPTR",
            "SCNu32",
            "FLT_MAX",
            "DBL_EPSILON",
            "LDBL_MAX",
            "FP_NAN",
            "MATH_ERRNO",
            "HUGE_VAL",
            "CHAR_BIT",
            "SCHAR_MAX",
            "UCHAR_MAX",
            "SHRT_MAX",
            "USHRT_MAX",
            "LONG_MAX",
            "ULONG_MAX",
            "LLONG_MAX",
            "ULLONG_MAX",
            "MB_LEN_MAX",
            "LC_ALL",
            "FE_TONEAREST",
            "ATOMIC_INT_LOCK_FREE",
            "MEMORY_ORDER_RELAXED",
            "PTHREAD_MUTEX_INITIALIZER",
            "EINVAL",
            "ENOMEM",
            "E2BIG",
            "O_RDONLY",
            "F_GETFL",
            "S_IRUSR",
            "SEEK_SET",
            "BUFSIZ",
            "EOF",
            "FILENAME_MAX",
            "FOPEN_MAX",
            "L_tmpnam",
            "TMP_MAX",
            "NULL",
            "EXIT_FAILURE",
            "RAND_MAX",
            "CLOCKS_PER_SEC",
            "TIME_UTC",
            "NAN",
            "INFINITY",
            "DECIMAL_DIG",
            "true",
            "false",
            "bool",
            "alignas",
            "alignof",
            "offsetof",
            "va_list",
            "setjmp",
            "longjmp",
            "stdin",
            "stdout",
            "stderr",
            "errno",
            "int32_t",
            "uint64_t",
            "size_t",
            "ssize_t",
            "ptrdiff_t",
            "intptr_t",
            "uintptr_t",
            "intmax_t",
            "uintmax_t",
            "max_align_t",
            "wchar_t",
            "wint_t",
            "FILE",
            "fpos_t",
            "div_t",
            "ldiv_t",
            "lldiv_t",
            "jmp_buf",
            "sig_atomic_t",
            "atomic_int",
            "memory_order",
            "pthread_mutex_t",
            "time_t",
            "clock_t",
            "struct_foo",
            "CUSTOM_MACRO",
            "isnan",
            "isinf",
            "sin",
            "sqrt",
        ];
        for bad_name in bad_externs {
            let mut l = base_lir();
            l.externs.insert(sym(bad_name), Sig(0));
            let res = emit_c11(&l, &[sym("ok_fn")], EmitMode::Shared);
            assert!(
                res.is_err(),
                "extern name `{bad_name}` MUST be rejected by F8 namespace validation"
            );
        }

        // Empty path extern must also be rejected
        {
            let mut l = base_lir();
            let empty_sym = Sym(
                "test@1".into(),
                vec!["Core".into()],
                DefPath {
                    namespace: "value".into(),
                    path: vec![],
                    disambiguator: 0,
                },
            );
            l.externs.insert(empty_sym, Sig(0));
            assert!(emit_c11(&l, &[sym("ok_fn")], EmitMode::Shared).is_err());
        }

        // Reserved export suffixes must also be rejected
        for bad_exp in [
            "int",
            "_priv",
            "a__b",
            "main",
            "kt_foo",
            "KT_X",
            "K_Y",
            "KtZ",
            "ker_a",
            "Ker_b",
            "INT16_MAX",
            "UINT64_MAX",
            "PRId64",
            "FLT_MAX",
            "EINVAL",
            "ATOMIC_INT_LOCK_FREE",
            "size_t",
            "FILE",
        ] {
            let mut l = Lir {
                sigs: vec![Signature::normal(vec![], I)],
                ..Lir::default()
            };
            l.funcs.insert(
                sym(bad_exp),
                Fun {
                    sig: Sig(0),
                    entry: B(0),
                    vals: vec![I],
                    blocks: vec![block(
                        &[],
                        vec![inst(&[0], Op::Const(Literal::I64(1)))],
                        Term::Return(V(0)),
                    )],
                },
            );
            let res = emit_c11(&l, &[sym(bad_exp)], EmitMode::Shared);
            assert!(
                res.is_err(),
                "export suffix `{bad_exp}` MUST be rejected by F8 namespace validation"
            );
        }

        // E2E -Wshadow hygiene test: externs named `ctx`, `res`, `out`, `state`, `v_0` AND
        // internal functions named `_weird`, `foo__bar`, `int` compile cleanly under
        // `-Wall -Wextra -Werror -Wpedantic -Wshadow` and execute with exact result!
        let mut l_hygiene = Lir {
            sigs: vec![Signature::normal(vec![], I), Signature::normal(vec![I], I)],
            ..Lir::default()
        };
        for ext_name in ["ctx", "res", "out", "state", "v_0"] {
            l_hygiene.externs.insert(sym(ext_name), Sig(0));
        }
        l_hygiene.funcs.insert(
            sym("_weird"),
            Fun {
                sig: Sig(1),
                entry: B(0),
                vals: vec![I, I, I],
                blocks: vec![block(
                    &[0],
                    vec![
                        inst(&[1], Op::Call(Target::Extern(sym("ctx")), vec![])),
                        inst(&[2], Op::Pure(ADD_I64, vec![V(0), V(1)])),
                    ],
                    Term::Return(V(2)),
                )],
            },
        );
        l_hygiene.funcs.insert(
            sym("foo__bar"),
            Fun {
                sig: Sig(0),
                entry: B(0),
                vals: vec![I, I, I, I, I, I, I, I],
                blocks: vec![block(
                    &[],
                    vec![
                        inst(&[0], Op::Call(Target::Extern(sym("res")), vec![])),
                        inst(&[1], Op::Call(Target::Extern(sym("out")), vec![])),
                        inst(&[2], Op::Call(Target::Extern(sym("state")), vec![])),
                        inst(&[3], Op::Call(Target::Extern(sym("v_0")), vec![])),
                        inst(&[4], Op::Pure(ADD_I64, vec![V(0), V(1)])),
                        inst(&[5], Op::Pure(ADD_I64, vec![V(4), V(2)])),
                        inst(&[6], Op::Pure(ADD_I64, vec![V(5), V(3)])),
                        inst(&[7], Op::Call(Target::Direct(sym("_weird")), vec![V(6)])),
                    ],
                    Term::Return(V(7)),
                )],
            },
        );
        let c_hygiene = emit_c11(
            &l_hygiene,
            &[],
            EmitMode::Exe {
                entry: sym("foo__bar"),
            },
        )
        .expect("emit_c11 shadow hygiene");
        let ext_defs = r#"
#include "runtime_v2.h"
int64_t ctx(KtCtx *c) { (void)c; return 10; }
int64_t res(KtCtx *c) { (void)c; return 1; }
int64_t out(KtCtx *c) { (void)c; return 2; }
int64_t state(KtCtx *c) { (void)c; return 3; }
int64_t v_0(KtCtx *c) { (void)c; return 4; }
"#;
        let (code, stdout, stderr) = compile_and_run_exe(
            "test12_f8_shadow_hygiene",
            &c_hygiene,
            &[("exts.c", ext_defs)],
            false,
        );
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(stdout.trim(), "20");
    }

    // -------------------------------------------------------------------------
    // TEST 13 (F9 + F10 + F11 + F12): Boxed Pod singleton tag initialization,
    //         KtBox u32 _Static_assert, defined ClaimAbort op_id conversion,
    //         fnptr ABI _Static_assert, and pure ISO C11 overflow fallback!
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_f9_f10_f11_f12_pod_tag_box_assert_opid_and_portable_overflow() {
        // F9 + F10: Pod layout with singleton non-zero tag {7}
        let pod_tag7 = LayoutDef {
            kind: LayoutKind::Pod,
            size: 16,
            align: 8,
            fields: vec![I, I],
            offsets: vec![0, 8],
            tags: BTreeSet::from([7]),
            allocation_class: 0,
        };
        let pod_v = Val::copy(Rep::Pod(Layout(0)));
        let lbl = Label {
            effect: sym("OpIdEff"),
            args: vec![],
            instance: Instance::Ambient,
        };

        // Sigs:
        // 0: main() -> I64
        // 1: extern check_box_tag(v: Erased) -> I64  (consumes v, asserts tag == 7, drops v, returns tag)
        // 2: extern abort_with_op(op_flag: I64) -> U (Status::ABORT)
        let s_main = Signature::normal(vec![], I);
        let s_check_tag = Signature::normal(vec![ER], I);
        let mut s_abort_op = Signature::normal(vec![I], U);
        s_abort_op.status = Status::ABORT;

        // main(flag_const):
        // 1. Pack Pod(0){11, 22}, Box(0), call check_box_tag -> returns 7 (F9 verified!)
        // 2. PushPrompt, Invoke abort_with_op(flag), ClaimAbort -> returns tag + (op_id == INT32_MAX ? 100 : 0)
        let make_lir = |op_flag: i64| -> Lir {
            let main_fun = Fun {
                sig: Sig(0),
                entry: B(0),
                vals: vec![
                    I, I, pod_v, ER, I, // 0..4: pod + box + tag_res
                    P, EV, I, // 5..7: prompt, ev, op_flag
                    U, I, // 8..9: ok unused
                    I32V, ER, I, I, // 10..13: claimed op, pkt, 100, total
                ],
                blocks: vec![
                    block(
                        &[],
                        vec![
                            inst(&[0], Op::Const(Literal::I64(11))),
                            inst(&[1], Op::Const(Literal::I64(22))),
                            inst(&[2], Op::Pack(Layout(0), vec![V(0), V(1)])),
                            inst(&[3], Op::Box(Layout(0), V(2))),
                            inst(
                                &[4],
                                Op::Call(Target::Extern(sym("check_box_tag")), vec![V(3)]),
                            ),
                            inst(&[5], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                            inst(&[6], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                            inst(&[7], Op::Const(Literal::I64(op_flag))),
                            inst(
                                &[],
                                Op::PushPrompt {
                                    prompt: V(5),
                                    handler: HandlerId(0),
                                    outer_evidence: V(6),
                                    state: None,
                                },
                            ),
                        ],
                        Term::Invoke {
                            callee: Target::Extern(sym("abort_with_op")),
                            args: vec![V(7)],
                            ok: edge(1, &[]),
                            abort: edge(2, &[]),
                            suspend: None,
                        },
                    ),
                    block(
                        &[8],
                        vec![
                            inst(&[], Op::PopPrompt(V(5))),
                            inst(&[9], Op::Const(Literal::I64(-1))),
                        ],
                        Term::Return(V(9)),
                    ),
                    block(
                        &[],
                        vec![],
                        Term::ClaimAbort {
                            prompt: V(5),
                            matched: edge(3, &[]),
                            unmatched: edge(4, &[]),
                        },
                    ),
                    block(
                        &[10, 11],
                        vec![
                            inst(&[], Op::Drop(V(11))),
                            inst(&[], Op::PopPrompt(V(5))),
                            inst(&[12], Op::Const(Literal::I64(100))),
                            inst(&[13], Op::Pure(ADD_I64, vec![V(4), V(12)])),
                        ],
                        Term::Return(V(13)),
                    ),
                    cold_block(&[], vec![], Term::Trap(TrapCode::Explicit, SpanId(70)), 70),
                ],
            };
            let mut l = Lir {
                layouts: vec![pod_tag7.clone()],
                sigs: vec![s_main.clone(), s_check_tag.clone(), s_abort_op.clone()],
                handlers: vec![HandlerDesc {
                    label: lbl.clone(),
                    scoped_instance: false,
                    clauses: vec![],
                    state: None,
                }],
                ..Lir::default()
            };
            l.externs.insert(sym("check_box_tag"), Sig(1));
            l.externs.insert(sym("abort_with_op"), Sig(2));
            l.funcs.insert(sym("main"), main_fun);
            l
        };

        let c_ok = emit_c11(&make_lir(0), &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 F9-F12");
        // Verify F10 & F12 static assertions and portable fallback guard are emitted!
        assert!(
            c_ok.contains("_Static_assert(sizeof(KtBox_0) <= UINT32_MAX"),
            "missing F10 KtBox u32 _Static_assert"
        );
        assert!(
            c_ok.contains("_Static_assert(sizeof(void (*)(void)) <= sizeof(uint64_t), \"fnptr ABI\");"),
            "missing F12 fnptr ABI _Static_assert"
        );
        assert!(
            c_ok.contains("defined(__clang__) || defined(__GNUC__)") && c_ok.contains("#else"),
            "missing F12 portable ISO C11 overflow fallback"
        );

        let helpers = r#"
#include "runtime_v2.h"
#include <assert.h>
static KtCons g_pkt = { .h = { .desc_id = KT_D_CONS, .tag = 0, .flags = 0 }, .tail = NULL, .head = 0 };
int64_t check_box_tag(KtCtx *ctx, KtValue v) {
    assert(v.tag == KT_REF && v.u.p != NULL);
    int64_t tag = (int64_t)v.u.p->tag;
    kt_value_drop(ctx, v);
    return tag;
}
uint8_t abort_with_op(KtCtx *ctx, int64_t flag) {
    uint32_t op = flag == 0 ? (uint32_t)INT32_MAX : ((uint32_t)INT32_MAX + 1U);
    kt_abort_set(ctx, ctx->prompts, op, &g_pkt.h);
    return 0;
}
"#;
        // 13A: Valid op_id == INT32_MAX + boxed Pod tag == 7 -> 107, 0 leaks!
        let (c1, out1, err1) = compile_and_run_exe(
            "test13a_f9_f10_f11_ok",
            &c_ok,
            &[("h.c", helpers)],
            true,
        );
        assert_eq!(c1, 0, "stderr:\n{err1}");
        assert_eq!(out1.trim(), "107");
        let (_a, _r, _f, live) = parse_stats(&err1);
        assert_eq!(live, 0);

        // 13B (F11): op_id == (uint32_t)INT32_MAX + 1U MUST trap cleanly instead of impl-defined cast!
        let c_bad_op = emit_c11(&make_lir(1), &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 F11 overflow op");
        let (c2, _out2, err2) = compile_and_run_exe(
            "test13b_f11_opid_overflow",
            &c_bad_op,
            &[("h.c", helpers)],
            false,
        );
        assert_eq!(c2, 3, "expected trap exit 3 for op_id > INT32_MAX, stderr:\n{err2}");
        assert!(
            err2.contains("abort op_id exceeds INT32_MAX"),
            "expected op_id overflow message, got:\n{err2}"
        );

        // 13C (F12): Force pure ISO C11 `#else` overflow fallback with `-DKER_FORCE_PORTABLE_OVERFLOW`
        // under Clang UBSan and exercise boundary valid & trapping add/sub/mul cases!
        let mut l_ovf = Lir {
            sigs: vec![Signature::normal(vec![I, I], I)],
            ..Lir::default()
        };
        l_ovf.funcs.insert(
            sym("add_checked"),
            Fun {
                sig: Sig(0),
                entry: B(0),
                vals: vec![I, I, I],
                blocks: vec![block(
                    &[0, 1],
                    vec![inst_span(&[2], Op::Pure(ADD_I64, vec![V(0), V(1)]), 55)],
                    Term::Return(V(2)),
                )],
            },
        );
        let shared_ovf = emit_c11(&l_ovf, &[sym("add_checked")], EmitMode::Shared)
            .expect("emit_c11 portable overflow");
        // Append a tiny static test harness directly into the TU (compiled with -DKER_FORCE_PORTABLE_OVERFLOW)
        // so we directly invoke kt_checked_{add,sub,mul}_i64's pure ISO C11 `#else` branches!
        let mut combined_c = shared_ovf;
        combined_c.push_str(
            r#"
#include <assert.h>
typedef struct { int kind; int64_t a, b, out; } OvfReq;
static void run_ovf_req(KtCtx *kt_ctx, void *raw) {
    OvfReq *req = (OvfReq *)raw;
    if (req->kind == 0) req->out = kt_checked_add_i64(kt_ctx, req->a, req->b, 11U);
    else if (req->kind == 1) req->out = kt_checked_sub_i64(kt_ctx, req->a, req->b, 12U);
    else req->out = kt_checked_mul_i64(kt_ctx, req->a, req->b, 13U);
}
static int32_t try_op(int kind, int64_t a, int64_t b, int64_t *out) {
    KtCtx *c = kt_ctx_new();
    OvfReq req = { kind, a, b, 0 };
    int32_t st = kt_ctx_run(c, run_ovf_req, &req);
    if (st == K_OK && out) *out = req.out;
    kt_ctx_free(c);
    return st;
}
int main(void) {
    int64_t r = 0;
    /* Valid boundary cases */
    assert(try_op(0, INT64_MAX, 0, &r) == K_OK && r == INT64_MAX);
    assert(try_op(0, INT64_MIN, INT64_MAX, &r) == K_OK && r == -1);
    assert(try_op(0, 0, INT64_MIN, &r) == K_OK && r == INT64_MIN);
    assert(try_op(1, -1, INT64_MIN, &r) == K_OK && r == INT64_MAX);
    assert(try_op(1, -1, INT64_MAX, &r) == K_OK && r == INT64_MIN);
    assert(try_op(1, INT64_MIN, INT64_MIN, &r) == K_OK && r == 0);
    assert(try_op(2, INT64_MIN, 1, &r) == K_OK && r == INT64_MIN);
    assert(try_op(2, 1, INT64_MIN, &r) == K_OK && r == INT64_MIN);
    assert(try_op(2, -1, -INT64_MAX, &r) == K_OK && r == INT64_MAX);
    assert(try_op(2, 0, INT64_MIN, &r) == K_OK && r == 0);
    /* Trapping overflow cases (0 UBSan errors!) */
    assert(try_op(0, INT64_MAX, 1, NULL) == K_TRAP);
    assert(try_op(0, INT64_MIN, -1, NULL) == K_TRAP);
    assert(try_op(0, INT64_MIN, INT64_MIN, NULL) == K_TRAP);
    assert(try_op(1, 0, INT64_MIN, NULL) == K_TRAP);
    assert(try_op(1, INT64_MIN, 1, NULL) == K_TRAP);
    assert(try_op(1, -2, INT64_MAX, NULL) == K_TRAP);
    assert(try_op(2, INT64_MIN, -1, NULL) == K_TRAP);
    assert(try_op(2, -1, INT64_MIN, NULL) == K_TRAP);
    assert(try_op(2, INT64_MAX, 2, NULL) == K_TRAP);
    assert(try_op(2, INT64_MIN, 2, NULL) == K_TRAP);
    assert(try_op(2, 2, INT64_MIN / 2 - 1, NULL) == K_TRAP);
    printf("PORTABLE_OVERFLOW_OK\n");
    return 0;
}
"#,
        );
        let (c3, out3, err3) = compile_and_run_exe_with_flags(
            "test13c_f12_portable_overflow",
            &combined_c,
            &[],
            &["-DKER_FORCE_PORTABLE_OVERFLOW"],
            false,
        );
        assert_eq!(c3, 0, "portable overflow fallback failed:\n{err3}");
        assert_eq!(out3.trim(), "PORTABLE_OVERFLOW_OK");
    }

    // -------------------------------------------------------------------------
    // TEST 14 (F2 Residual): Deferred finalizer trap MUST unwind directly through
    //         outer prompts WITHOUT EVER running intervening user code (both
    //         cross-function, intra-function, locally-claimed abort, and nested
    //         outer finalizer sub-calls!).
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_f2_deferred_trap_never_runs_intervening_user_code() {
        let lbl_outer = Label {
            effect: sym("F2Outer"),
            args: vec![],
            instance: Instance::Ambient,
        };
        let lbl_mid = Label {
            effect: sym("F2Mid"),
            args: vec![],
            instance: Instance::Ambient,
        };
        let lbl_inner = Label {
            effect: sym("F2Inner"),
            args: vec![],
            instance: Instance::Ambient,
        };

        let s_main = Signature::normal(vec![], I);
        let s_void = Signature::normal(vec![], U);
        let s_log = Signature::normal(vec![I], U);
        let mut s_abort = Signature::normal(vec![], U);
        s_abort.status = Status::ABORT;

        // 14A: Cross-function normal return with trapping intervening user code BOTH
        //      inside inner (after PopPrompt(P_inner)) AND inside main (between inner()
        //      and RunFinally(P_outer)), PLUS after PopPrompt(P_outer)!
        let inner_cross = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![P, EV, I, I, U],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(&[2], Op::Const(Literal::I64(1))),
                    inst(&[3], Op::Const(Literal::I64(77))),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(2),
                            outer_evidence: V(1),
                            state: None,
                        },
                    ),
                    inst(
                        &[],
                        Op::ArmFinally(V(0), Target::Extern(sym("log_fin")), vec![V(2)]),
                    ),
                    inst(&[], Op::RunFinally(V(0))),
                    inst(&[], Op::PopPrompt(V(0))),
                    // Intervening trapping user code after inner prompt pop — MUST NOT RUN!
                    inst(&[4], Op::Call(Target::Extern(sym("bad_user")), vec![V(3)])),
                ],
                Term::Return(V(4)),
            )],
        };
        let main_cross = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![P, EV, I, U, I, U, I, U, I],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(&[2], Op::Const(Literal::I64(2))),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(0),
                            outer_evidence: V(1),
                            state: None,
                        },
                    ),
                    inst(
                        &[],
                        Op::ArmFinally(V(0), Target::Extern(sym("log_fin")), vec![V(2)]),
                    ),
                    inst(&[3], Op::Call(Target::Direct(sym("inner_cross")), vec![])),
                    // Intervening trapping user code between inner_cross() and RunFinally(P_outer) — MUST NOT RUN!
                    inst(&[4], Op::Const(Literal::I64(88))),
                    inst(&[5], Op::Call(Target::Extern(sym("bad_user")), vec![V(4)])),
                    inst(&[], Op::RunFinally(V(0))),
                    inst(&[], Op::PopPrompt(V(0))),
                    inst(&[6], Op::Const(Literal::I64(99))),
                    inst(&[7], Op::Call(Target::Extern(sym("bad_user")), vec![V(6)])),
                    inst(&[8], Op::Const(Literal::I64(0))),
                ],
                Term::Return(V(8)),
            )],
        };

        let mut lir_cross = Lir {
            sigs: vec![s_main.clone(), s_void.clone(), s_log.clone()],
            handlers: vec![
                HandlerDesc {
                    label: lbl_outer.clone(),
                    scoped_instance: false,
                    clauses: vec![],
                    state: None,
                },
                HandlerDesc {
                    label: lbl_mid.clone(),
                    scoped_instance: false,
                    clauses: vec![],
                    state: None,
                },
                HandlerDesc {
                    label: lbl_inner.clone(),
                    scoped_instance: false,
                    clauses: vec![],
                    state: None,
                },
            ],
            ..Lir::default()
        };
        lir_cross.externs.insert(sym("log_fin"), Sig(2));
        lir_cross.externs.insert(sym("bad_user"), Sig(2));
        lir_cross.funcs.insert(sym("inner_cross"), inner_cross);
        lir_cross.funcs.insert(sym("main"), main_cross);

        let helpers_cross = r#"
#include "runtime_v2.h"
#include <stdio.h>
uint8_t log_fin(KtCtx *ctx, int64_t tag) {
    printf("F2_CROSS:%lld\n", (long long)tag);
    fflush(stdout);
    if (tag == 1) {
        kt_trap(ctx, KT_ERR_INVALID, 401U, "first inner cross finalizer trap");
    }
    return 0;
}
uint8_t bad_user(KtCtx *ctx, int64_t tag) {
    printf("BAD_USER:%lld\n", (long long)tag);
    fflush(stdout);
    kt_trap(ctx, KT_ERR_OVERFLOW, 777U, "intervening user code erroneously ran");
}
"#;
        let c_cross = emit_c11(&lir_cross, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 F2 cross");
        let (cc1, out1, err1) = compile_and_run_exe(
            "test14a_f2_cross_intervening",
            &c_cross,
            &[("h.c", helpers_cross)],
            false,
        );
        assert_eq!(cc1, 3, "expected trap exit 3, stderr:\n{err1}");
        assert_eq!(
            out1, "F2_CROSS:1\n",
            "a trap is fatal: neither intervening user code nor the outer finalizer may execute"
        );
        assert!(
            err1.contains("first inner cross finalizer trap") && err1.contains("at 401"),
            "first trap (401) must be preserved, got:\n{err1}"
        );

        // 14B: Intra-function nested prompts with trapping user code sitting directly between
        //      inner PopPrompt and outer RunFinally in the SAME basic block!
        let main_intra = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![P, P, EV, I, I, I, U, I, U, I],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[1], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[2], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(&[3], Op::Const(Literal::I64(20))),
                    inst(&[4], Op::Const(Literal::I64(10))),
                    inst(&[5], Op::Const(Literal::I64(55))),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(0),
                            outer_evidence: V(2),
                            state: None,
                        },
                    ),
                    inst(
                        &[],
                        Op::ArmFinally(V(0), Target::Extern(sym("log_fin")), vec![V(3)]),
                    ),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(1),
                            handler: HandlerId(2),
                            outer_evidence: V(2),
                            state: None,
                        },
                    ),
                    inst(
                        &[],
                        Op::ArmFinally(V(1), Target::Extern(sym("log_fin")), vec![V(4)]),
                    ),
                    inst(&[], Op::RunFinally(V(1))),
                    inst(&[], Op::PopPrompt(V(1))),
                    // Intervening trapping user code between inner pop and outer finally — MUST NOT RUN!
                    inst(&[6], Op::Call(Target::Extern(sym("bad_user")), vec![V(5)])),
                    inst(&[], Op::RunFinally(V(0))),
                    inst(&[], Op::PopPrompt(V(0))),
                    inst(&[7], Op::Const(Literal::I64(99))),
                    inst(&[8], Op::Call(Target::Extern(sym("bad_user")), vec![V(7)])),
                    inst(&[9], Op::Const(Literal::I64(0))),
                ],
                Term::Return(V(9)),
            )],
        };
        let mut lir_intra = lir_cross.clone();
        lir_intra.funcs.clear();
        lir_intra.funcs.insert(sym("main"), main_intra);
        let helpers_intra = r#"
#include "runtime_v2.h"
#include <stdio.h>
uint8_t log_fin(KtCtx *ctx, int64_t tag) {
    printf("F2_INTRA:%lld\n", (long long)tag);
    fflush(stdout);
    if (tag == 10) {
        kt_trap(ctx, KT_ERR_INVALID, 411U, "first intra inner finalizer trap");
    }
    return 0;
}
uint8_t bad_user(KtCtx *ctx, int64_t tag) {
    printf("BAD_INTRA:%lld\n", (long long)tag);
    fflush(stdout);
    kt_trap(ctx, KT_ERR_OVERFLOW, 555U, "intra intervening user code ran");
}
"#;
        let c_intra = emit_c11(&lir_intra, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 F2 intra");
        let (cc2, out2, err2) = compile_and_run_exe(
            "test14b_f2_intra_intervening",
            &c_intra,
            &[("h.c", helpers_intra)],
            false,
        );
        assert_eq!(cc2, 3, "expected trap exit 3, stderr:\n{err2}");
        assert_eq!(
            out2, "F2_INTRA:10\n",
            "a trap is fatal: neither intervening user code nor the outer finalizer may execute"
        );
        assert!(
            err2.contains("first intra inner finalizer trap") && err2.contains("at 411"),
            "first trap (411) must be preserved, got:\n{err2}"
        );

        // 14C: Locally-claimed abort where matched handler body AND caller between middle & outer
        //      BOTH contain trapping user code — NEITHER may run, ALL 3 finalizers must run,
        //      and first trap (421) must be preserved!
        let inner_ab = Fun {
            sig: Sig(3),
            entry: B(0),
            vals: vec![P, EV, I, U, I32V, ER, U],
            blocks: vec![
                block(
                    &[],
                    vec![
                        inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                        inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                        inst(&[2], Op::Const(Literal::I64(1))),
                        inst(
                            &[],
                            Op::PushPrompt {
                                prompt: V(0),
                                handler: HandlerId(2),
                                outer_evidence: V(1),
                                state: None,
                            },
                        ),
                        inst(
                            &[],
                            Op::ArmFinally(V(0), Target::Extern(sym("log_fin")), vec![V(2)]),
                        ),
                    ],
                    Term::Invoke {
                        callee: Target::Extern(sym("abort_to_parent")),
                        args: vec![],
                        ok: edge(1, &[]),
                        abort: edge(2, &[]),
                        suspend: None,
                    },
                ),
                block(
                    &[3],
                    vec![
                        inst(&[], Op::RunFinally(V(0))),
                        inst(&[], Op::PopPrompt(V(0))),
                    ],
                    Term::Return(V(3)),
                ),
                block(
                    &[],
                    vec![inst(&[], Op::RunFinally(V(0)))],
                    Term::ClaimAbort {
                        prompt: V(0),
                        matched: edge(3, &[]),
                        unmatched: edge(4, &[]),
                    },
                ),
                block(
                    &[4, 5],
                    vec![
                        inst(&[], Op::Drop(V(5))),
                        inst(&[], Op::PopPrompt(V(0))),
                        inst(&[6], Op::Const(Literal::Unit)),
                    ],
                    Term::Return(V(6)),
                ),
                block(&[], vec![inst(&[], Op::PopPrompt(V(0)))], Term::Propagate),
            ],
        };
        let middle_ab = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![P, EV, I, U, I32V, ER, I, U],
            blocks: vec![
                block(
                    &[],
                    vec![
                        inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                        inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                        inst(&[2], Op::Const(Literal::I64(2))),
                        inst(
                            &[],
                            Op::PushPrompt {
                                prompt: V(0),
                                handler: HandlerId(1),
                                outer_evidence: V(1),
                                state: None,
                            },
                        ),
                        inst(
                            &[],
                            Op::ArmFinally(V(0), Target::Extern(sym("log_fin")), vec![V(2)]),
                        ),
                    ],
                    Term::Invoke {
                        callee: Target::Direct(sym("inner_ab")),
                        args: vec![],
                        ok: edge(1, &[]),
                        abort: edge(2, &[]),
                        suspend: None,
                    },
                ),
                block(
                    &[3],
                    vec![
                        inst(&[], Op::RunFinally(V(0))),
                        inst(&[], Op::PopPrompt(V(0))),
                    ],
                    Term::Return(V(3)),
                ),
                block(
                    &[],
                    vec![inst(&[], Op::RunFinally(V(0)))],
                    Term::ClaimAbort {
                        prompt: V(0),
                        matched: edge(3, &[]),
                        unmatched: edge(4, &[]),
                    },
                ),
                block(
                    &[4, 5],
                    vec![
                        inst(&[], Op::Drop(V(5))),
                        inst(&[], Op::PopPrompt(V(0))),
                        // Intervening user code in locally claimed abort handler — MUST NOT RUN!
                        inst(&[6], Op::Const(Literal::I64(66))),
                        inst(&[7], Op::Call(Target::Extern(sym("bad_user")), vec![V(6)])),
                    ],
                    Term::Return(V(7)),
                ),
                cold_block(&[], vec![], Term::Trap(TrapCode::Explicit, SpanId(88)), 88),
            ],
        };
        let main_ab = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![P, EV, I, U, I, U, I],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(&[2], Op::Const(Literal::I64(3))),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(0),
                            outer_evidence: V(1),
                            state: None,
                        },
                    ),
                    inst(
                        &[],
                        Op::ArmFinally(V(0), Target::Extern(sym("log_fin")), vec![V(2)]),
                    ),
                    inst(&[3], Op::Call(Target::Direct(sym("middle_ab")), vec![])),
                    // Intervening user code between middle_ab() and outer finalizer — MUST NOT RUN!
                    inst(&[4], Op::Const(Literal::I64(77))),
                    inst(&[5], Op::Call(Target::Extern(sym("bad_user")), vec![V(4)])),
                    inst(&[], Op::RunFinally(V(0))),
                    inst(&[], Op::PopPrompt(V(0))),
                    inst(&[6], Op::Const(Literal::I64(0))),
                ],
                Term::Return(V(6)),
            )],
        };
        let mut lir_ab = Lir {
            sigs: vec![s_main.clone(), s_void.clone(), s_log.clone(), s_abort],
            handlers: lir_cross.handlers.clone(),
            ..Lir::default()
        };
        lir_ab.externs.insert(sym("log_fin"), Sig(2));
        lir_ab.externs.insert(sym("bad_user"), Sig(2));
        lir_ab.externs.insert(sym("abort_to_parent"), Sig(3));
        lir_ab.funcs.insert(sym("inner_ab"), inner_ab);
        lir_ab.funcs.insert(sym("middle_ab"), middle_ab);
        lir_ab.funcs.insert(sym("main"), main_ab);

        let helpers_ab = r#"
#include "runtime_v2.h"
#include <stdio.h>
uint8_t log_fin(KtCtx *ctx, int64_t tag) {
    printf("F2_ABORT:%lld\n", (long long)tag);
    fflush(stdout);
    if (tag == 1) {
        kt_trap(ctx, KT_ERR_INVALID, 421U, "first abort finalizer trap");
    }
    return 0;
}
uint8_t bad_user(KtCtx *ctx, int64_t tag) {
    printf("BAD_ABORT_USER:%lld\n", (long long)tag);
    fflush(stdout);
    kt_trap(ctx, KT_ERR_OVERFLOW, 666U, "intervening abort handler code ran");
}
uint8_t abort_to_parent(KtCtx *ctx) {
    /* Allocate a real managed heap packet so discarding it during trap unwind is also ASan-checked! */
    KtCons *pkt = kt_cons(ctx, NULL, 99);
    kt_abort_set(ctx, ctx->prompts->parent, 0U, &pkt->h);
    return 0;
}
"#;
        let c_ab = emit_c11(&lir_ab, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 F2 abort intervening");
        let (cc3, out3, err3) = compile_and_run_exe(
            "test14c_f2_abort_intervening",
            &c_ab,
            &[("h.c", helpers_ab)],
            false,
        );
        assert_eq!(cc3, 3, "expected trap exit 3, stderr:\n{err3}");
        assert_eq!(
            out3, "F2_ABORT:1\n",
            "a trap is fatal: neither the abort handler, caller code nor the remaining finalizers may run"
        );
        assert!(
            err3.contains("first abort finalizer trap") && err3.contains("at 421"),
            "first trap (421) must be preserved, got:\n{err3}"
        );

        // 14D: Outer finalizer MUST still execute its own internal calls & sub-prompts normally
        //      even though kt_ctx->finalizer_trapped == 1 from an inner finalizer!
        let outer_fin_helper = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![P, EV, I, I, U],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(&[2], Op::Const(Literal::I64(21))),
                    inst(&[3], Op::Const(Literal::I64(22))),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(1),
                            outer_evidence: V(1),
                            state: None,
                        },
                    ),
                    inst(
                        &[],
                        Op::ArmFinally(V(0), Target::Extern(sym("log_fin")), vec![V(2)]),
                    ),
                    inst(&[], Op::RunFinally(V(0))),
                    inst(&[], Op::PopPrompt(V(0))),
                    // Must execute after non-trapping sub-finalizer even while outer finalizer_trapped == 1!
                    inst(&[4], Op::Call(Target::Extern(sym("log_fin")), vec![V(3)])),
                ],
                Term::Return(V(4)),
            )],
        };
        let main_nestfin = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![P, P, EV, I, I, U, I],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[1], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[2], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(&[3], Op::Const(Literal::I64(1))),
                    inst(&[4], Op::Const(Literal::I64(99))),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(0),
                            outer_evidence: V(2),
                            state: None,
                        },
                    ),
                    inst(
                        &[],
                        Op::ArmFinally(V(0), Target::Direct(sym("outer_fin_helper")), vec![]),
                    ),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(1),
                            handler: HandlerId(2),
                            outer_evidence: V(2),
                            state: None,
                        },
                    ),
                    inst(
                        &[],
                        Op::ArmFinally(V(1), Target::Extern(sym("log_fin")), vec![V(3)]),
                    ),
                    inst(&[], Op::RunFinally(V(1))),
                    inst(&[], Op::PopPrompt(V(1))),
                    inst(&[5], Op::Call(Target::Extern(sym("bad_user")), vec![V(4)])),
                    inst(&[], Op::RunFinally(V(0))),
                    inst(&[], Op::PopPrompt(V(0))),
                    inst(&[6], Op::Const(Literal::I64(0))),
                ],
                Term::Return(V(6)),
            )],
        };
        let mut lir_nestfin = lir_cross;
        lir_nestfin.funcs.clear();
        lir_nestfin
            .funcs
            .insert(sym("outer_fin_helper"), outer_fin_helper);
        lir_nestfin.funcs.insert(sym("main"), main_nestfin);
        let helpers_nestfin = r#"
#include "runtime_v2.h"
#include <stdio.h>
uint8_t log_fin(KtCtx *ctx, int64_t tag) {
    printf("F2_NESTFIN:%lld\n", (long long)tag);
    fflush(stdout);
    if (tag == 1) {
        kt_trap(ctx, KT_ERR_INVALID, 431U, "inner trap before complex outer finalizer");
    }
    return 0;
}
uint8_t bad_user(KtCtx *ctx, int64_t tag) {
    printf("BAD_NESTFIN:%lld\n", (long long)tag);
    fflush(stdout);
    kt_trap(ctx, KT_ERR_OVERFLOW, 999U, "bad user ran");
}
"#;
        let c_nestfin = emit_c11(&lir_nestfin, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 F2 nestfin");
        let (cc4, out4, err4) = compile_and_run_exe(
            "test14d_f2_trap_skips_outer_finalizer",
            &c_nestfin,
            &[("h.c", helpers_nestfin)],
            false,
        );
        assert_eq!(cc4, 3, "expected trap exit 3, stderr:\n{err4}");
        assert_eq!(
            out4, "F2_NESTFIN:1\n",
            "a trap is fatal: the outer finalizer (21, 22) must not run after the inner trap"
        );
        assert!(
            err4.contains("inner trap before complex outer finalizer") && err4.contains("at 431"),
            "first trap (431) must be preserved, got:\n{err4}"
        );
    }

    // -------------------------------------------------------------------------
    // TEST 15 (F6 Residual): Trapping stateful handler clause inside
    //         `kt_finalizer_run` MUST leave surviving outer prompt with
    //         `occupied == 1`, original `state_slot` intact, and 0 leaks!
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_f6_clause_trap_inside_finalizer_preserves_outer_prompt_state() {
        let cell_layout = LayoutDef {
            kind: LayoutKind::Heap,
            size: 32,
            align: 8,
            fields: vec![I, I],
            offsets: vec![16, 24],
            tags: BTreeSet::from([0]),
            allocation_class: 1,
        };
        let r0 = Val::owned(Rep::Ref(Layout(0)));
        let br0 = Val::borrowed(Rep::Ref(Layout(0)));
        let lbl = Label {
            effect: sym("TrapClauseEff"),
            args: vec![],
            instance: Instance::Ambient,
        };

        // Sigs:
        // 0: main() -> I64
        // 1: clause_borrow_trap(ev: EV, st: BR, x: I) -> I  (reads st.f0 + x, traps if x == 0!)
        // 2: clause_owned_trap(ev: EV, st: R, x: I) -> I    (drops st, then traps via trigger_trap!)
        // 3: extern trigger_trap(x: I) -> I
        // 4: extern run_clause_trap_test() -> I
        let s_main = Signature::normal(vec![], I);
        let s_cl_br = Signature::normal(vec![EV, br0, I], I);
        let s_cl_own = Signature::normal(vec![EV, r0, I], I);
        let s_trap = Signature::normal(vec![I], I);
        let s_run = Signature::normal(vec![], I);

        let cl_br_trap = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![EV, br0, I, I, I, I, C, I],
            blocks: vec![
                block(
                    &[0, 1, 2],
                    vec![
                        inst(&[3], Op::Field(V(1), 0)),
                        inst(&[4], Op::Pure(ADD_I64, vec![V(3), V(2)])),
                        inst(&[5], Op::Const(Literal::I64(0))),
                        inst(&[6], Op::Pure(EQ_I64, vec![V(2), V(5)])),
                    ],
                    Term::Branch(V(6), edge(1, &[]), edge(2, &[])),
                ),
                block(
                    &[],
                    vec![inst(
                        &[7],
                        Op::Call(Target::Extern(sym("trigger_trap")), vec![V(4)]),
                    )],
                    Term::Return(V(7)),
                ),
                block(&[], vec![], Term::Return(V(4))),
            ],
        };

        let cl_own_trap = Fun {
            sig: Sig(2),
            entry: B(0),
            vals: vec![EV, r0, I, I],
            blocks: vec![block(
                &[0, 1, 2],
                vec![
                    inst(&[], Op::Drop(V(1))),
                    inst(
                        &[3],
                        Op::Call(Target::Extern(sym("trigger_trap")), vec![V(2)]),
                    ),
                ],
                Term::Return(V(3)),
            )],
        };

        let main_fun = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![P, EV, I, I, r0, I],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(&[2], Op::Const(Literal::I64(10))),
                    inst(&[3], Op::Const(Literal::I64(20))),
                    inst(&[4], Op::Pack(Layout(0), vec![V(2), V(3)])),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(0),
                            outer_evidence: V(1),
                            state: Some(V(4)),
                        },
                    ),
                    inst(
                        &[5],
                        Op::Call(Target::Extern(sym("run_clause_trap_test")), vec![]),
                    ),
                    inst(&[], Op::PopPrompt(V(0))),
                ],
                Term::Return(V(5)),
            )],
        };

        let mut lir = Lir {
            layouts: vec![cell_layout],
            sigs: vec![s_main, s_cl_br, s_cl_own, s_trap, s_run],
            handlers: vec![HandlerDesc {
                label: lbl,
                scoped_instance: false,
                clauses: vec![sym("clause_borrow_trap"), sym("clause_owned_trap")],
                state: Some(r0),
            }],
            ..Lir::default()
        };
        lir.externs.insert(sym("trigger_trap"), Sig(3));
        lir.externs.insert(sym("run_clause_trap_test"), Sig(4));
        lir.funcs.insert(sym("clause_borrow_trap"), cl_br_trap);
        lir.funcs.insert(sym("clause_owned_trap"), cl_own_trap);
        lir.funcs.insert(sym("run_f6_entry"), main_fun);

        let shared_c = emit_c11(&lir, &[sym("run_f6_entry")], EmitMode::Shared)
            .expect("emit_c11 F6 trap-safe clause");
        let harness = r#"
#include "runtime_v2.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

typedef struct { KtHeader h; int64_t a; int64_t b; } TestCell;

extern int32_t kt_export_run_f6_entry(KtCtx *ctx, int64_t *out);

int64_t trigger_trap(KtCtx *ctx, int64_t x) {
    (void)x;
    kt_trap(ctx, KT_ERR_INVALID, 601U, "clause trapped inside finalizer");
}

typedef struct { KtPrompt *p; int clause_idx; } FinCall;

static void call_trapping_clause(KtCtx *ctx, void *raw) {
    FinCall *fc = (FinCall *)raw;
    KtValue arg[1] = { kt_int(0) };
    KtValue out = kt_unit();
    fc->p->clauses[fc->clause_idx](ctx, NULL, fc->p, arg, NULL, &out);
}

static KtPrompt *g_outer_prompt = NULL;

int64_t run_clause_trap_test(KtCtx *ctx) {
    KtPrompt *p = ctx->prompts;
    assert(p != NULL && p->occupied == 1 && p->clauses != NULL);
    g_outer_prompt = p;

    /* 1. Borrowed-state clause traps inside kt_finalizer_run! */
    FinCall fc0 = { p, 0 };
    assert(kt_finalizer_run(ctx, call_trapping_clause, &fc0) == K_TRAP);
    assert(ctx->poisoned == 0 && ctx->finalizer_trapped == 1);
    /* Outer prompt MUST still be occupied with original intact state {10, 20}! */
    assert(p->occupied == 1);
    assert(p->state_slot.tag == KT_REF && p->state_slot.u.p != NULL);
    TestCell *c = (TestCell *)p->state_slot.u.p;
    assert(c->a == 10 && c->b == 20);
    assert(kt_unique(&c->h) == 1);

    /* 2. Owned-state clause drops its retained copy then traps inside kt_finalizer_run! */
    FinCall fc1 = { p, 1 };
    assert(kt_finalizer_run(ctx, call_trapping_clause, &fc1) == K_TRAP);
    assert(ctx->poisoned == 0 && ctx->finalizer_trapped == 1);
    assert(p->occupied == 1);
    assert(p->state_slot.tag == KT_REF && p->state_slot.u.p == &c->h);
    assert(c->a == 10 && c->b == 20);
    assert(kt_unique(&c->h) == 1);

    /* 3. Verify outer prompt is STILL healthy enough to pop with 0 leaked blocks BEFORE poison! */
    KtPrompt sub_p = {0};
    TestCell *sub_cell = (TestCell *)kt_alloc(ctx, KT_D_BUILTIN_COUNT + 0U, 0U);
    sub_cell->a = 100; sub_cell->b = 200;
    kt_prompt_push(ctx, &sub_p, UINT64_C(999), NULL, kt_ref(&sub_cell->h), p->clauses);
    FinCall fc_sub = { &sub_p, 0 };
    assert(kt_finalizer_run(ctx, call_trapping_clause, &fc_sub) == K_TRAP);
    assert(sub_p.occupied == 1 && sub_p.state_slot.u.p == &sub_cell->h);
    assert(kt_stats(ctx).live_blocks == 2); /* outer cell + sub_cell */
    kt_prompt_pop(ctx, &sub_p);
    assert(kt_stats(ctx).live_blocks == 1); /* sub_cell freed cleanly, ZERO leaks! */

    /* Leave finalizer_trapped = 1 so unwind pops outer p (freeing outer cell) and delivers trap 601! */
    return 0;
}

int main(void) {
    KtCtx *ctx = kt_ctx_new();
    assert(ctx != NULL);
    int64_t out = -1;
    assert(kt_export_run_f6_entry(ctx, &out) == K_TRAP);
    assert(kt_ctx_poisoned(ctx) == 1);
    uint32_t code = 0, span = 0;
    const char *msg = NULL;
    assert(kt_ctx_error(ctx, &code, &span, &msg) == 1);
    assert(code == KT_ERR_INVALID && span == 601U);
    assert(msg != NULL && strstr(msg, "clause trapped inside finalizer") != NULL);
    assert(kt_stats(ctx).live_blocks == 0);
    kt_ctx_free(ctx);
    printf("F6_TRAP_SAFE_CLAUSE_OK\n");
    return 0;
}
"#;
        let (code, stdout, stderr) = compile_and_run_exe(
            "test15_f6_clause_trap_safe",
            &shared_c,
            &[("harness.c", harness)],
            false,
        );
        assert_eq!(code, 0, "F6 trap-safe clause test failed:\n{stderr}");
        assert_eq!(stdout.trim(), "F6_TRAP_SAFE_CLAUSE_OK");
    }

    // -------------------------------------------------------------------------
    // TEST 16 (New Medium): F32 clause marshaling finite range check!
    //         Valid f32 (1.5, ±FLT_MAX, 1e-300, NAN, ±INFINITY) pass cleanly;
    //         out-of-range finite doubles (1e300, -1e300, nextafter(FLT_MAX, +inf))
    //         trap with KT_ERR_OVERFLOW and ZERO UBSan float-cast-overflow errors!
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_f32_clause_marshaling_finite_range_check() {
        let f32v = Val::copy(Rep::F32);
        let lbl_stateless = Label {
            effect: sym("F32Eff"),
            args: vec![],
            instance: Instance::Ambient,
        };
        let lbl_stateful = Label {
            effect: sym("F32StateEff"),
            args: vec![],
            instance: Instance::Ambient,
        };

        // Sigs:
        // 0: main() -> I64
        // 1: clause_f32(ev: EV, x: F32) -> F32
        // 2: clause_f32_state(ev: EV, st: F32, x: F32) -> F32
        // 3: extern run_f32_clause_checks() -> I64
        let s_main = Signature::normal(vec![], I);
        let s_cl = Signature::normal(vec![EV, f32v], f32v);
        let s_cl_st = Signature::normal(vec![EV, f32v, f32v], f32v);
        let s_run = Signature::normal(vec![], I);

        let cl_f32 = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![EV, f32v],
            blocks: vec![block(&[0, 1], vec![], Term::Return(V(1)))],
        };
        let cl_f32_st = Fun {
            sig: Sig(2),
            entry: B(0),
            vals: vec![EV, f32v, f32v],
            blocks: vec![block(&[0, 1, 2], vec![], Term::Return(V(1)))],
        };
        let main_fun = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![P, P, EV, f32v, I],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[1], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[2], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(&[3], Op::Const(Literal::F32(2.5f32.to_bits()))),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(0),
                            outer_evidence: V(2),
                            state: None,
                        },
                    ),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(1),
                            handler: HandlerId(1),
                            outer_evidence: V(2),
                            state: Some(V(3)),
                        },
                    ),
                    inst(
                        &[4],
                        Op::Call(Target::Extern(sym("run_f32_clause_checks")), vec![]),
                    ),
                    inst(&[], Op::PopPrompt(V(1))),
                    inst(&[], Op::PopPrompt(V(0))),
                ],
                Term::Return(V(4)),
            )],
        };

        let mut lir = Lir {
            sigs: vec![s_main, s_cl, s_cl_st, s_run],
            handlers: vec![
                HandlerDesc {
                    label: lbl_stateless,
                    scoped_instance: false,
                    clauses: vec![sym("clause_f32")],
                    state: None,
                },
                HandlerDesc {
                    label: lbl_stateful,
                    scoped_instance: false,
                    clauses: vec![sym("clause_f32_state")],
                    state: Some(f32v),
                },
            ],
            ..Lir::default()
        };
        lir.externs.insert(sym("run_f32_clause_checks"), Sig(3));
        lir.funcs.insert(sym("clause_f32"), cl_f32);
        lir.funcs.insert(sym("clause_f32_state"), cl_f32_st);
        lir.funcs.insert(sym("run_f32_entry"), main_fun);

        let shared_c = emit_c11(&lir, &[sym("run_f32_entry")], EmitMode::Shared)
            .expect("emit_c11 F32 clause checks");
        assert!(
            shared_c.contains("kt_f64_to_f32_checked"),
            "emitter must emit kt_f64_to_f32_checked helper"
        );

        let harness = r#"
#include "runtime_v2.h"
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

extern int32_t kt_export_run_f32_entry(KtCtx *ctx, int64_t *out);

static int g_mode = 0;
static double g_test_val = 0.0;

int64_t run_f32_clause_checks(KtCtx *ctx) {
    KtPrompt *p_st = ctx->prompts;
    KtPrompt *p_sl = p_st->parent;
    assert(p_st && p_sl && p_st->clauses && p_sl->clauses);

    if (g_mode == 0) {
        /* Valid values: 1.5, ±FLT_MAX, -0.0, 1e-300 (underflow ok), NAN, +INF, -INF */
        KtValue out = kt_unit();
        KtValue a1[1] = { kt_float(1.5) };
        p_sl->clauses[0](ctx, NULL, p_sl, a1, NULL, &out);
        assert(out.tag == KT_FLOAT && out.u.f == 1.5);

        KtValue a_max[1] = { kt_float((double)FLT_MAX) };
        p_sl->clauses[0](ctx, NULL, p_sl, a_max, NULL, &out);
        assert(out.tag == KT_FLOAT && out.u.f == (double)FLT_MAX);

        KtValue a_nmax[1] = { kt_float(-(double)FLT_MAX) };
        p_sl->clauses[0](ctx, NULL, p_sl, a_nmax, NULL, &out);
        assert(out.tag == KT_FLOAT && out.u.f == -(double)FLT_MAX);

        KtValue a_tiny[1] = { kt_float(1e-300) };
        p_sl->clauses[0](ctx, NULL, p_sl, a_tiny, NULL, &out);
        assert(out.tag == KT_FLOAT && out.u.f == 0.0);

        KtValue a_nan[1] = { kt_float((double)NAN) };
        p_sl->clauses[0](ctx, NULL, p_sl, a_nan, NULL, &out);
        assert(out.tag == KT_FLOAT && isnan(out.u.f));

        KtValue a_pinf[1] = { kt_float((double)INFINITY) };
        p_sl->clauses[0](ctx, NULL, p_sl, a_pinf, NULL, &out);
        assert(out.tag == KT_FLOAT && isinf(out.u.f) && out.u.f > 0.0);

        KtValue a_ninf[1] = { kt_float(-(double)INFINITY) };
        p_sl->clauses[0](ctx, NULL, p_sl, a_ninf, NULL, &out);
        assert(out.tag == KT_FLOAT && isinf(out.u.f) && out.u.f < 0.0);

        /* Stateful f32 clause with valid state and valid arg */
        p_st->clauses[0](ctx, NULL, p_st, a1, NULL, &out);
        assert(out.tag == KT_FLOAT && out.u.f == 2.5);
        return 123;
    } else if (g_mode == 1) {
        /* Out-of-range finite f32 arg must trap cleanly with KT_ERR_OVERFLOW! */
        KtValue arg[1] = { kt_float(g_test_val) };
        KtValue out = kt_unit();
        p_sl->clauses[0](ctx, NULL, p_sl, arg, NULL, &out);
        return -1;
    } else {
        /* Out-of-range finite f32 explicit state must also trap cleanly with KT_ERR_OVERFLOW! */
        KtValue bad_st = kt_float(g_test_val);
        KtValue arg[1] = { kt_float(1.5) };
        KtValue out = kt_unit();
        p_st->clauses[0](ctx, NULL, p_st, arg, &bad_st, &out);
        return -1;
    }
}

static void assert_traps_overflow(int mode, double val) {
    KtCtx *ctx = kt_ctx_new();
    assert(ctx != NULL);
    g_mode = mode;
    g_test_val = val;
    int64_t out = 0;
    assert(kt_export_run_f32_entry(ctx, &out) == K_TRAP);
    assert(kt_ctx_poisoned(ctx) == 1);
    uint32_t code = 0, span = 0;
    const char *msg = NULL;
    assert(kt_ctx_error(ctx, &code, &span, &msg) == 1);
    assert(code == KT_ERR_OVERFLOW);
    assert(msg != NULL && strstr(msg, "f32 clause argument out of range") != NULL);
    kt_ctx_free(ctx);
}

int main(void) {
    /* Valid f32 marshaling cases */
    {
        KtCtx *ctx = kt_ctx_new();
        assert(ctx != NULL);
        g_mode = 0;
        int64_t out = 0;
        assert(kt_export_run_f32_entry(ctx, &out) == K_OK && out == 123);
        assert(kt_stats(ctx).live_blocks == 0);
        kt_ctx_free(ctx);
    }
    /* Trapping finite out-of-range cases (0 UBSan float-cast-overflow errors!) */
    assert_traps_overflow(1, 1e300);
    assert_traps_overflow(1, -1e300);
    assert_traps_overflow(1, nextafter((double)FLT_MAX, (double)INFINITY));
    assert_traps_overflow(1, nextafter(-(double)FLT_MAX, -(double)INFINITY));
    assert_traps_overflow(2, 1e300);
    printf("F32_RANGE_CHECK_OK\n");
    return 0;
}
"#;
        let (code, stdout, stderr) = compile_and_run_exe(
            "test16_f32_clause_range",
            &shared_c,
            &[("harness.c", harness)],
            false,
        );
        assert_eq!(code, 0, "F32 clause range check failed:\n{stderr}");
        assert_eq!(stdout.trim(), "F32_RANGE_CHECK_OK");
    }

    // -------------------------------------------------------------------------
    // TEST 17 (Fable LOW 1): Clause wrapper ALWAYS forwards `kt_prompt->outer_evidence`
    //         instead of the caller's inner masked evidence!
    // -------------------------------------------------------------------------
    #[test]
    fn fable_low1_clause_wrapper_enforces_prompt_outer_evidence() {
        let lbl = Label {
            effect: sym("OuterScopeEff"),
            args: vec![],
            instance: Instance::Ambient,
        };
        // Sigs:
        // 0: main() -> I64
        // 1: clause_fn(ev: EV, p: P) -> I64  (checks skip depth of `ev` via extern)
        // 2: extern check_ev_skip(ev: EV) -> I64
        // 3: extern drive_clause_outer_ev() -> I64
        let s_main = Signature::normal(vec![], I);
        let s_cl = Signature::normal(vec![EV, P], I);
        let s_chk = Signature::normal(vec![EV], I);
        let s_drv = Signature::normal(vec![], I);

        let cl_fun = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![EV, P, I],
            blocks: vec![block(
                &[0, 1],
                vec![inst(
                    &[2],
                    Op::Call(Target::Extern(sym("check_ev_skip")), vec![V(0)]),
                )],
                Term::Return(V(2)),
            )],
        };
        let main_fun = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![P, EV, I],
            blocks: vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(0),
                            outer_evidence: V(1),
                            state: None,
                        },
                    ),
                    inst(
                        &[2],
                        Op::Call(Target::Extern(sym("drive_clause_outer_ev")), vec![]),
                    ),
                    inst(&[], Op::PopPrompt(V(0))),
                ],
                Term::Return(V(2)),
            )],
        };

        let mut lir = Lir {
            sigs: vec![s_main, s_cl, s_chk, s_drv],
            handlers: vec![HandlerDesc {
                label: lbl,
                scoped_instance: false,
                clauses: vec![sym("clause_fn")],
                state: None,
            }],
            ..Lir::default()
        };
        lir.externs.insert(sym("check_ev_skip"), Sig(2));
        lir.externs.insert(sym("drive_clause_outer_ev"), Sig(3));
        lir.funcs.insert(sym("clause_fn"), cl_fun);
        lir.funcs.insert(sym("main"), main_fun);

        let c_code = emit_c11(&lir, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 outer_ev test");
        let helpers = r#"
#include "runtime_v2.h"
#include <assert.h>

int64_t check_ev_skip(KtCtx *ctx, KtEvidence ev) {
    assert(ctx->prompts != NULL);
    /* Must receive prompt's saved outer_evidence (NULL, skip == 0), NOT inner masked frame! */
    return (int64_t)kt_evidence_skip(ev, ctx->prompts->label_key);
}

int64_t drive_clause_outer_ev(KtCtx *ctx) {
    KtPrompt *p = ctx->prompts;
    assert(p != NULL && p->clauses != NULL);
    KtEvFrame inner_mask;
    KtEvidence masked = kt_ev_push_mask(ctx, &inner_mask, NULL, p->label_key, 1);
    assert(kt_evidence_skip(masked, p->label_key) == 1);
    KtValue out = kt_unit();
    /* Pass inner masked evidence as arg; wrapper MUST substitute p->outer_evidence! */
    p->clauses[0](ctx, masked, p, NULL, NULL, &out);
    assert(out.tag == KT_INT);
    return out.u.i;
}
"#;
        let (code, stdout, stderr) = compile_and_run_exe(
            "test17_fable_low1_outer_ev",
            &c_code,
            &[("helpers.c", helpers)],
            true,
        );
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(stdout.trim(), "0", "clause must receive prompt->outer_evidence (skip 0), not inner masked evidence (skip 1)");
        let (_a, _r, _f, live) = parse_stats(&stderr);
        assert_eq!(live, 0);
    }

    #[test]
    fn e2e_law_zero_float_total_order_and_ieee() {
        let s_main = Signature::normal(vec![], Val::copy(Rep::I64));
        let f = Val::copy(Rep::F64);
        let b = Val::copy(Rep::Bool);
        let i = Val::copy(Rep::I64);
        let qnan1 = Literal::F64(0x7ff8_0000_0000_0001u64);
        let qnan2 = Literal::F64(0xfff8_0000_0000_0002u64);
        let neg_zero = Literal::F64(0x8000_0000_0000_0000u64);
        let pos_zero = Literal::F64(0x0000_0000_0000_0000u64);
        let pos_inf = Literal::F64(0x7ff0_0000_0000_0000u64);

        // Check 5 Law Zero + IEEE truths packed into a 5-bit mask:
        // bit 0: EQ_F64(qnan1, qnan2) == true
        // bit 1: EQ_F64(-0.0, +0.0) == true
        // bit 2: LT_F64(+inf, qnan1) == true
        // bit 3: IEEE_EQ_F64(qnan1, qnan1) == false
        // bit 4: NE_F64(qnan1, qnan2) == false
        let main_fun = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![
                f, f, f, f, f, // V(0..5): qnan1, qnan2, -0.0, +0.0, +inf
                b, b, b, b, b, // V(5..10): c0, c1, c2, c3, c4
                i, i, // V(10)=0, V(11)=1
            ],
            blocks: vec![
                block(
                    &[],
                    vec![
                        inst(&[0], Op::Const(qnan1)),
                        inst(&[1], Op::Const(qnan2)),
                        inst(&[2], Op::Const(neg_zero)),
                        inst(&[3], Op::Const(pos_zero)),
                        inst(&[4], Op::Const(pos_inf)),
                        inst(&[5], Op::Pure(EQ_F64, vec![V(0), V(1)])),
                        inst(&[6], Op::Pure(EQ_F64, vec![V(2), V(3)])),
                        inst(&[7], Op::Pure(LT_F64, vec![V(4), V(0)])),
                        inst(&[8], Op::Pure(IEEE_EQ_F64, vec![V(0), V(0)])),
                        inst(&[9], Op::Pure(NE_F64, vec![V(0), V(1)])),
                        inst(&[10], Op::Const(Literal::I64(0))),
                        inst(&[11], Op::Const(Literal::I64(1))),
                    ],
                    Term::Branch(V(5), (B(1), vec![]), (B(6), vec![])),
                ),
                block(&[], vec![], Term::Branch(V(6), (B(2), vec![]), (B(6), vec![]))),
                block(&[], vec![], Term::Branch(V(7), (B(3), vec![]), (B(6), vec![]))),
                block(&[], vec![], Term::Branch(V(8), (B(6), vec![]), (B(4), vec![]))),
                block(&[], vec![], Term::Branch(V(9), (B(6), vec![]), (B(5), vec![]))),
                block(&[], vec![], Term::Return(V(11))),
                block(&[], vec![], Term::Return(V(10))),
            ],
        };

        let mut lir = Lir {
            sigs: vec![s_main],
            ..Lir::default()
        };
        lir.funcs.insert(sym("main"), main_fun);

        let c_code = emit_c11(&lir, &[], EmitMode::Exe { entry: sym("main") })
            .expect("emit_c11 law zero float test");
        let (code, stdout, stderr) =
            compile_and_run_exe("test18_law_zero_float", &c_code, &[], true);
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(stdout.trim(), "1", "Law Zero + IEEE float checks failed");
        let (_a, _r, _f, live) = parse_stats(&stderr);
        assert_eq!(live, 0);
    }
}
