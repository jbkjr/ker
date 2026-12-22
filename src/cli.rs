//! Command-line interface.
//!
//! Front-end commands (`check`, `fmt`, `hash`, `audit`, `query`, `iface`,
//! `ir`, `graph`), execution (`run` on the reference evaluator or the native
//! back end, `build`), `test` (tests and shrinking properties) and `repl`.
//! v0.4 package and tooling commands (`new`, `init`, `doc`, `lsp`/`kerd`,
//! and package-directory forms) live in `cli_v04.rs`.
//!
//! Exit codes: `0` success; `1` compile errors, failed tests or a failed
//! build; `2` usage or I/O errors; `3` a runtime trap under the evaluator.
//! `run --native` forwards the native program's own exit code.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::core_ir::{IrExpr, IrRhs, Program};
use crate::diag::Diagnostic;
use crate::driver::{self, CheckOptions, Checked};
use crate::eval::{self, StdHost, TestOptions};
use crate::hash;
use crate::json::Json;
use crate::lower;
use crate::native::{self, NativeError, NativeOptions};
use crate::span::{SourceId, Span};
use crate::tools;
use crate::trace::{EffectKind, RecordingHost, ReplayHost, Trace, TracePolicy};

#[path = "cli_v04.rs"]
mod v04;

/// The toolchain version `ker --version` reports (the v1.2 language and
/// tools, equal to the crate version in `Cargo.toml`). It equals
/// [`crate::pkg::TOOL_VERSION`], the `tool_version` of every JSON report.
macro_rules! ker_version {
    () => {
        "1.2.0"
    };
}

const VERSION: &str = ker_version!();

const USAGE: &str = concat!(
    "ker ",
    ker_version!(),
    " — a capability-secure, effect-typed functional language\n\
\n\
usage: ker <command> [options] <file.ker>\n\
       ker <command> [options] [PACKAGE_DIR]   a directory with ker.toml (default: `.` when it has one)\n\
\n\
packages:\n\
  new NAME [--lib]             create a binary (or library) package in ./NAME\n\
  init [DIR] [--lib] [--name N] make DIR (default `.`) a package\n\
  lock [--update] [DIR]        add new dependencies and prune unused pins in ker.lock (default: .)\n\
                               --update reselects all versions and refreshes digests\n\
  --git-cache DIR              vendored checkouts for package commands and lsp/kerd\n\
  build/run/check/test/hash/graph/iface/query/audit accept a package directory;\n\
                               dependencies compile once to .kiface + native objects under\n\
                               target/ (--target-dir DIR or KER_TARGET_DIR to move it);\n\
                               `ker build --json` reports the build; `ker test` caches passing\n\
                               tests by a hermetic key (--no-cache to rerun; `itest`s\n\
                               always run). `ker test --asan` instruments selected native tests\n\
                               reaching C with ASan and UBSan. Properties reaching C are unsupported.\n\
\n\
tools:\n\
  doc [--format md|html] [--out DIR] [--target-dir DIR] PATH\n\
                               render `///` documentation of a file or package\n\
  doc --test [--json] [--target-dir DIR] PATH\n\
                               run fenced ```ker examples (in doc comments or a .md file)\n\
  mutate [--json] [--min-kill PCT] [--timeout SECS] FILE|PACKAGE_DIR\n\
                               mutation testing: mutate operators, literals and branches,\n\
                               rerun the tests, report the kill rate and every survivor\n\
  lsp (alias: kerd)            the language server on stdin/stdout (LSP, JSON-RPC)\n\
\n\
commands:\n\
  run [--eval|--native] [--allow-eval-fallback] [--contracts=default|verify-proved] FILE\n\
                               run `main` (default: the reference evaluator, instant startup,\n\
                               multi-shot handlers). --native compiles to C first and fails on\n\
                               unsupported features unless --allow-eval-fallback is passed;\n\
                               --native-only, --no-reuse, --asan and --opt <0-3> imply --native;\n\
                               --stats works on both\n\
  run --record PATH [--trace-mask EFFECT,...] FILE | run --replay PATH [--trace-mask EFFECT,...] FILE\n\
                               record every host effect of an evaluator run (stdout, stderr,\n\
                               stdin, files, clock, randomness, network, processes) to a\n\
                               digest-sealed NDJSON trace, or rerun from a trace with no host\n\
                               access; masked effects stay live and are never recorded\n\
  test [--seed N] [--samples N] [--filter TEXT [--exact]] [--in SOURCE] [--contracts=default|verify-proved] [--release] [--json] FILE\n\
                               run every `test`, unit and property (seeded, shrinking, replayable);\n\
                               refuses programs with unfilled `?hole`s;\n\
                               --exact matches the whole name instead of a substring;\n\
                               --in runs only the tests of one source file, as the report names it\n\
  build [-o PATH] [--opt <0-3>] [--no-reuse] [--asan] [--keep-c] [--stats] [--release] [--contracts=default|verify-proved] FILE\n\
                               compile to a native executable (refuses programs with holes);\n\
                               --shared builds a shared library of the file's non-generic functions;\n\
                               with it, --emit-header PATH writes a C header and\n\
                               --emit-python PATH a ctypes wrapper\n\
  build --emit-stablehlo [-o OUT.mlir] [--json] FILE|PACKAGE_DIR\n\
                               export every `@kernel total fn` as a validated StableHLO MLIR\n\
                               module (several are separated by `// -----`); stdout without -o\n\
  repl                         interactive session: expressions, `let`, declarations, :help\n\
  check [--json] [--release] [--strict] [--perf] [--contracts=default|verify-proved] FILE\n\
                               type- and effect-check (--strict rejects `?hole`s;\n\
                               JSON: versioned diagnostics + holes; --perf adds non-fatal\n\
                               reuse_lost / copy_in_loop / tco_broken / non_tail_handler /\n\
                               device_no_donate advisories)\n\
  fmt [--check|--write] FILE   format canonically (prints to stdout by default)\n\
  hash [--json] FILE           content digests of every definition\n\
  graph [--json] FILE          dependency graph with definition and dependency digests\n\
  audit [--json] FILE          capability manifest with call-chain provenance\n\
  query [--json] Q FILE        search by type (`(Int) -> Int`) or effects (`! {Console}`,\n\
                               `exact ! {}`, `subset ! {Console, Rand}`)\n\
  iface [--json] FILE          signatures only (inferred types, effects, contracts)\n\
  ir FILE                      print the Core IR\n\
\n\
exit codes: 0 ok, 1 errors / failed tests, 2 usage or I/O, 3 runtime trap\n"
);

/// Entry point used by `main.rs`.
pub fn main() -> i32 {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    // Unlocked handles: the evaluator thread writes program output to stdout.
    run_os(&args, &mut std::io::stdout(), &mut std::io::stderr())
}

/// v1.2: run a command from raw (OS) arguments. For `ker run`, everything
/// after the first `--` belongs to the program (`Args`) and is split off
/// before Ker validates its own options, byte for byte: empty, flag-shaped,
/// repeated and non-UTF-8 arguments pass through unchanged. Ker's own
/// arguments must be UTF-8.
pub fn run_os(args: &[std::ffi::OsString], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let (own, passthrough) = match args.first() {
        Some(cmd) if cmd == "run" => match args.iter().position(|a| a == "--") {
            Some(i) => (&args[..i], Some(args[i + 1..].to_vec())),
            None => (args, None),
        },
        _ => (args, None),
    };
    let mut strs = Vec::with_capacity(own.len());
    for (i, a) in own.iter().enumerate() {
        match a.to_str() {
            Some(s) => strs.push(s.to_string()),
            None => {
                let _ = writeln!(err, "error: argument {} to `ker` is not valid UTF-8 (pass program arguments after `--`)", i + 1);
                return 2;
            }
        }
    }
    run_with(&strs, passthrough, out, err)
}

/// Parsed command-line options of one command.
struct Opts {
    flags: Vec<String>,
    values: HashMap<String, Vec<String>>,
    positional: Vec<String>,
    /// v1.2 `ker run ... -- ARGS`: the program's arguments, verbatim.
    passthrough: Vec<std::ffi::OsString>,
    /// Whether the command line had that `--` at all.
    dashdash: bool,
}

impl Opts {
    fn has(&self, f: &str) -> bool {
        self.flags.iter().any(|x| x == f)
    }

    fn value(&self, f: &str) -> Option<&str> {
        self.values.get(f).and_then(|v| v.last()).map(|s| s.as_str())
    }

    fn values_of(&self, f: &str) -> &[String] {
        self.values.get(f).map(|v| v.as_slice()).unwrap_or(&[])
    }

    fn file(&self, i: usize) -> Option<&str> {
        self.positional.get(i).map(|s| s.as_str())
    }
}

fn parse_opts(args: &[String], bools: &[&str], valued: &[&str]) -> Result<Opts, String> {
    let mut o = Opts { flags: Vec::new(), values: HashMap::new(), positional: Vec::new(), passthrough: Vec::new(), dashdash: false };
    let mut i = 0;
    let mut only_positional = false;
    while i < args.len() {
        let a = &args[i];
        i += 1;
        if only_positional || !a.starts_with('-') || a == "-" {
            o.positional.push(a.clone());
            continue;
        }
        if a == "--" {
            only_positional = true;
            continue;
        }
        let (name, inline) = match a.split_once('=') {
            Some((n, v)) => (n.to_string(), Some(v.to_string())),
            None => (a.clone(), None),
        };
        let name = match name.as_str() {
            "-o" => "--out".to_string(),
            "-h" => "--help".to_string(),
            "--sanitize" => "--asan".to_string(),
            _ => name,
        };
        if name == "--help" {
            if inline.is_some() {
                return Err(format!("option `{}` does not take a value", name));
            }
            o.flags.push(name);
            continue;
        }
        if valued.contains(&name.as_str()) {
            let v = match inline {
                Some(v) => v,
                None => {
                    let Some(v) = args.get(i) else { return Err(format!("option `{}` needs a value", name)) };
                    i += 1;
                    v.clone()
                }
            };
            o.values.entry(name).or_default().push(v);
        } else if bools.contains(&name.as_str()) {
            if inline.is_some() {
                return Err(format!("option `{}` does not take a value", name));
            }
            o.flags.push(name);
        } else {
            return Err(format!("unknown option `{}`", a));
        }
    }
    Ok(o)
}

/// Run a command; returns the exit code.
pub fn run(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let os: Vec<std::ffi::OsString> = args.iter().map(std::ffi::OsString::from).collect();
    run_os(&os, out, err)
}

fn run_with(args: &[String], passthrough: Option<Vec<std::ffi::OsString>>, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let Some(cmd) = args.first() else {
        let _ = write!(err, "{}", USAGE);
        return 2;
    };
    let rest = &args[1..];
    if cmd == "mutate" {
        // v0.6: mutation testing parses its own options (`ker mutate --help`
        // prints its usage line).
        if rest.iter().any(|a| a == "--help" || a == "-h") {
            let _ = writeln!(out, "usage: ker mutate FILE|PACKAGE_DIR [--timeout SECS | --timeout-ms N] [--jobs N] [--seed N] [--samples N] [--min-kill PCT] [--json] [--list]");
            return 0;
        }
        let ker = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("ker"));
        return crate::mutate::run_cli(&ker, rest, out, err);
    }
    let spec: (&[&str], &[&str]) = match cmd.as_str() {
        "check" => (&["--json", "--release", "--strict", "--perf"], &["--contracts", "--git-cache", "--target-dir"]),
        "hash" | "audit" | "query" | "graph" | "iface" => (&["--json"], &["--git-cache", "--target-dir"]),
        "fmt" => (&["--check", "--write"], &[]),
        "ir" | "repl" => (&[], &[]),
        "lsp" | "kerd" => (&[], &["--git-cache"]),
        "lock" => (&["--update"], &["--git-cache"]),
        "new" => (&["--lib"], &[]),
        "init" => (&["--lib"], &["--name"]),
        "doc" => (&["--test", "--json"], &["--out", "--format", "--git-cache", "--target-dir"]),
        "run" => (&["--eval", "--native", "--native-only", "--allow-eval-fallback", "--no-reuse", "--stats", "--asan"], &["--opt", "--contracts", "--git-cache", "--target-dir", "--record", "--replay", "--trace-mask"]),
        "build" => (&["--no-reuse", "--asan", "--keep-c", "--stats", "--native-only", "--release", "--shared", "--json", "--emit-stablehlo"], &["--out", "--opt", "--contracts", "--emit-header", "--emit-python", "--git-cache", "--target-dir"]),
        "test" => (&["--json", "--exact", "--no-cache", "--release", "--asan"], &["--seed", "--samples", "--filter", "--in", "--contracts", "--git-cache", "--target-dir"]),
        "help" | "--help" | "-h" => {
            let _ = write!(out, "{}", USAGE);
            return 0;
        }
        "version" | "--version" | "-V" => {
            // Review S17: `version` takes no arguments or options.
            if let Some(extra) = rest.first() {
                let what = if extra.starts_with('-') { "unknown option" } else { "unexpected argument" };
                let _ = writeln!(err, "error: {} `{}` (`ker {}` takes no arguments)\n\n{}", what, extra, cmd, USAGE);
                return 2;
            }
            let _ = writeln!(out, "ker {}", VERSION);
            return 0;
        }
        other => {
            let _ = writeln!(err, "unknown command `{}`\n\n{}", other, USAGE);
            return 2;
        }
    };
    let mut opts = match parse_opts(rest, spec.0, spec.1) {
        Ok(o) => o,
        Err(e) => {
            let _ = writeln!(err, "error: {} (for `ker {}`)\n\n{}", e, cmd, USAGE);
            return 2;
        }
    };
    if let Some(pt) = passthrough {
        opts.passthrough = pt;
        opts.dashdash = true;
    }
    if opts.has("--help") {
        let _ = write!(out, "{}", USAGE);
        return 0;
    }
    // Review C3: every command takes a fixed number of positional arguments,
    // and option values are validated before any file is read.
    let arity = match cmd.as_str() {
        "repl" | "lsp" | "kerd" => 0,
        "query" => 2,
        _ => 1,
    };
    if let Some(extra) = opts.positional.get(arity) {
        let _ = writeln!(err, "error: unexpected argument `{}` (`ker {}` takes {} file argument{})\n\n{}", extra, cmd, arity, if arity == 1 { "" } else { "s" }, USAGE);
        return 2;
    }
    if opts.value("--opt").is_some() {
        if let Err(code) = opt_level(&opts, err) {
            return code;
        }
    }
    let verify_proved = match contracts_verify_proved(&opts, err) {
        Ok(v) => v,
        Err(code) => return code,
    };
    if cmd == "test" {
        if let Err(code) = test_numbers(&opts, err) {
            return code;
        }
        if opts.has("--exact") && opts.value("--filter").is_none() {
            let _ = writeln!(err, "error: --exact needs --filter NAME");
            return 2;
        }
    }
    if cmd == "run" && opts.has("--eval") {
        let native_only: Vec<&str> = ["--native", "--native-only", "--allow-eval-fallback", "--no-reuse", "--asan", "--opt"].into_iter().filter(|f| opts.has(f) || opts.value(f).is_some()).collect();
        if !native_only.is_empty() {
            let _ = writeln!(err, "error: --eval runs the reference evaluator, so it cannot be combined with {}", native_only.join(", "));
            return 2;
        }
    }
    if cmd == "run" {
        if let Err(code) = check_trace_options(&opts, err) {
            return code;
        }
    }
    if cmd == "build" && !opts.has("--shared") {
        let bindings: Vec<&str> = ["--emit-header", "--emit-python"].into_iter().filter(|f| opts.value(f).is_some()).collect();
        if !bindings.is_empty() {
            let _ = writeln!(err, "error: {} describes a shared library's exports, so it needs --shared", bindings.join(" and "));
            return 2;
        }
    }
    match cmd.as_str() {
        "new" | "init" => return v04::cmd_new_init(cmd, &opts, out, err),
        "doc" => return v04::cmd_doc(&opts, out, err),
        "lsp" | "kerd" => return v04::cmd_lsp(&opts, err),
        "lock" => return v04::cmd_lock(&opts, out, err),
        _ => {}
    }
    if cmd == "build" && opts.has("--emit-stablehlo") {
        let native: Vec<&str> = ["--shared", "--no-reuse", "--asan", "--keep-c", "--stats", "--native-only", "--opt", "--emit-header", "--emit-python"]
            .into_iter()
            .filter(|f| opts.has(f) || opts.value(f).is_some())
            .collect();
        if !native.is_empty() {
            let _ = writeln!(err, "error: --emit-stablehlo exports `@kernel` functions as MLIR, so it cannot be combined with {}", native.join(", "));
            return 2;
        }
        if let Some(root) = v04::package_root(opts.file(0)) {
            return v04::package_stablehlo(&opts, &root, out, err);
        }
        if let Some(code) = v04::not_a_package(opts.file(0), err) {
            return code;
        }
        let Some(path) = opts.file(0) else { return usage(err) };
        let pinned_out = match pin_stablehlo_target(&opts, err) {
            Ok(p) => p,
            Err(code) => return code,
        };
        let copts = CheckOptions { release: opts.has("--release"), strict: false, contracts_verify_proved: verify_proved, shared_exports: false };
        let mut c = match driver::load_path(Path::new(path)).map(|front| driver::check_with(front, copts)) {
            Ok(c) => c,
            Err(e) => {
                let _ = writeln!(err, "error: {}", crate::diag::escape_controls(&e));
                return 2;
            }
        };
        return cmd_emit_stablehlo(&mut c, &opts, None, pinned_out.as_ref(), out, err);
    }
    if cmd == "build" && opts.has("--json") && opts.has("--shared") {
        let _ = writeln!(err, "error: --json reports package builds; it cannot be combined with --shared");
        return 2;
    }
    // v0.4: a package directory (or no path inside a package) selects the
    // package form of the command.
    if v04::PACKAGE_COMMANDS.contains(&cmd.as_str()) {
        let path_index = if cmd == "query" { 1 } else { 0 };
        let path = opts.file(path_index);
        if let Some(root) = v04::package_root(path) {
            if opts.has("--shared") {
                let _ = writeln!(err, "error: --shared builds a library from one file; package builds produce objects under target/");
                return 2;
            }
            return v04::package_command(cmd, &opts, &root, out, err);
        }
        if let Some(code) = v04::not_a_package(path, err) {
            return code;
        }
        if cmd == "test" && opts.has("--asan") {
            let _ = writeln!(err, "error: `ker test --asan` needs a package directory with tests that reach C");
            return 2;
        }
        if cmd == "build" && opts.has("--json") {
            let _ = writeln!(err, "error: `ker build --json` reports package builds; pass a package directory");
            return 2;
        }
    }
    let json = opts.has("--json");
    // Review F12: with `--json`, a file that cannot be read still produces a
    // versioned JSON document on stdout (exit 2).
    if json {
        let tool = match cmd.as_str() {
            "check" => "ker",
            "hash" => "ker hash",
            "audit" => "ker audit",
            "query" => "ker query",
            "test" => "ker test",
            "iface" => "ker iface",
            _ => "ker graph",
        };
        let path = if cmd == "query" { opts.file(1) } else { opts.file(0) };
        if let Some(path) = path {
            if let Err(e) = std::fs::read_to_string(path) {
                let msg = format!("cannot read {}: {}", path, e);
                let doc = Json::obj()
                    .with("schema_version", 1i64).with("protocol", crate::json::PROTOCOL_VERSION)
                    .with("tool", tool)
                    .with("tool_version", crate::pkg::TOOL_VERSION)
                    .with("file", path)
                    .with("ok", false)
                    .with("code", "E_IO")
                    .with("error", msg.as_str())
                    .with("error_count", 1i64)
                    .with("diagnostics", Json::Array(Vec::new()));
                let _ = writeln!(out, "{}", doc.to_pretty());
                let _ = writeln!(err, "error: {}", crate::diag::escape_controls(&msg));
                return 2;
            }
        }
    }
    match cmd.as_str() {
        "check" => {
            let Some(path) = opts.file(0) else { return usage(err) };
            let copts = CheckOptions { release: opts.has("--release"), strict: opts.has("--strict"), contracts_verify_proved: verify_proved, shared_exports: false };
            let mut c = match driver::load_path(Path::new(path)).map(|front| driver::check_with(front, copts)) {
                Ok(c) => c,
                Err(e) => {
                    let _ = writeln!(err, "error: {}", crate::diag::escape_controls(&e));
                    return 2;
                }
            };
            report_check(&mut c, &opts, out)
        }
        "fmt" => cmd_fmt(&opts, out, err),
        "hash" => with_checked(opts.file(0), err, |c, _err| {
            let r = &c.resolved;
            let d = hash::digest_program(r);
            let module = hash::module_hash(r, r.entry_module(), &d);
            let defs = sorted_user_defs(c);
            if json {
                let items: Vec<Json> = defs
                    .iter()
                    .map(|x| Json::obj().with("name", x.name.as_str()).with("kind", x.kind.as_str()).with("def_digest", d.def_digest(x.id)).with("dep_digest", d.dep_digest(x.id)))
                    .collect();
                let j = header("ker hash", c).with("module_hash", module).with("definitions", Json::Array(items));
                let _ = writeln!(out, "{}", j.to_pretty());
            } else {
                let _ = writeln!(out, "module {}", module);
                for x in defs {
                    let _ = writeln!(out, "{:<10} {:<24} def {}  deps {}", x.kind.as_str(), x.name, &d.def_digest(x.id)[..16], &d.dep_digest(x.id)[..16]);
                }
            }
            exit_ok(c)
        }),
        "graph" => with_checked(opts.file(0), err, |c, _err| {
            let _ = write!(out, "{}", graph(c, json));
            exit_ok(c)
        }),
        "audit" => with_checked(opts.file(0), err, |c, _err| {
            let mut a = tools::audit(c);
            if json {
                // Single-file JSON envelopes keep the crate version, like
                // `ker check --json`.
                let _ = writeln!(out, "{}", a.to_json().to_pretty());
            } else {
                // Fable rc3 Medium: the human header names the toolchain's
                // release (as `ker --version` does), not the crate's
                // pre-release version.
                a.tool_version = crate::pkg::TOOL_VERSION.to_string();
                let _ = write!(out, "{}", a.render());
            }
            exit_ok(c)
        }),
        "query" => {
            let (Some(q), path) = (opts.file(0), opts.file(1)) else { return usage(err) };
            with_checked(path, err, |c, err| run_query(c, q, None, json, out, err))
        }
        "iface" => with_checked(opts.file(0), err, |c, _err| {
            if json {
                let _ = writeln!(out, "{}", iface_json(c).to_pretty());
            } else {
                let _ = write!(out, "{}", tools::iface(c));
            }
            exit_ok(c)
        }),
        "ir" => with_lowered(opts.file(0), err, |_c, p, _err| {
            let _ = write!(out, "{}", p);
            0
        }),
        "run" => with_lowered_opts(
            opts.file(0),
            CheckOptions { release: false, strict: false, contracts_verify_proved: verify_proved, shared_exports: false },
            err,
            |c, p, err| cmd_run(c, p, &opts, err),
        ),
        "build" => with_lowered_opts(
            opts.file(0),
            CheckOptions { release: opts.has("--release"), strict: false, contracts_verify_proved: verify_proved, shared_exports: opts.has("--shared") },
            err,
            |c, p, err| cmd_build(c, p, &opts, out, err),
        ),
        "test" if json => with_checked_opts(
            opts.file(0),
            CheckOptions { release: opts.has("--release"), strict: false, contracts_verify_proved: verify_proved, shared_exports: false },
            err,
            |c, err| {
                // Review C5: `--json` callers always get a versioned document on stdout.
                if !c.ok() {
                    let _ = writeln!(out, "{}", test_compile_failure_json(c, "check", &c.diagnostics).to_pretty());
                    return 1;
                }
                match lower::lower_program_with(c, c.opts.release, c.opts.contracts_verify_proved) {
                    Ok(p) => cmd_test(c, &p, &opts, out, err),
                    Err(diags) => {
                        let _ = writeln!(out, "{}", test_compile_failure_json(c, "lower", &diags).to_pretty());
                        1
                    }
                }
            },
        ),
        "test" => with_lowered_opts(
            opts.file(0),
            CheckOptions { release: opts.has("--release"), strict: false, contracts_verify_proved: verify_proved, shared_exports: false },
            err,
            |c, p, err| cmd_test(c, p, &opts, out, err),
        ),
        "repl" => crate::repl::run_repl(),
        _ => usage(err),
    }
}

/// `ker check` output for a checked program (file or package), plus the
/// `--perf` advisories. Exit 0 unless the program has errors: advisories
/// never fail a check.
fn report_check(c: &mut Checked, opts: &Opts, out: &mut dyn Write) -> i32 {
    driver::check_backend(c);
    let perf = if opts.has("--perf") && c.ok() { Some(crate::perf::perf_diagnostics(c)) } else { None };
    if opts.has("--json") {
        let mut doc = c.report_json().with("tool_version", crate::pkg::TOOL_VERSION);
        if let Some(p) = &perf {
            doc = doc.with("perf", crate::perf::perf_json(c, p));
        }
        let _ = writeln!(out, "{}", doc.to_pretty());
    } else {
        let _ = write!(out, "{}", c.render());
        for h in c.holes() {
            let _ = writeln!(out, "{}", h.render(&c.sources));
        }
        if let Some(p) = &perf {
            for d in p {
                let _ = writeln!(out, "{}", d.diagnostic.render(&c.sources));
            }
            let _ = writeln!(out, "perf: {} advisor{}", p.len(), if p.len() == 1 { "y" } else { "ies" });
        }
        if c.ok() {
            let _ = writeln!(out, "ok: no errors");
        }
    }
    exit_ok(c)
}

/// Whether `ker run` options select the native back end.
fn wants_native(opts: &Opts) -> bool {
    ["--native", "--native-only", "--no-reuse", "--asan"].iter().any(|f| opts.has(f)) || opts.value("--opt").is_some()
}

fn run_query(c: &Checked, q: &str, package: Option<&str>, json: bool, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    // Review C5: an ill-typed file has no trustworthy types to search.
    if !c.ok() {
        if json {
            let _ = writeln!(out, "{}", c.report_json().to_pretty());
        } else {
            let _ = write!(err, "{}", c.render());
            let _ = writeln!(err, "{} error(s); nothing was searched.", c.errors().count());
        }
        return 1;
    }
    match tools::query(c, q, package) {
        Ok(res) => {
            if json {
                let _ = writeln!(out, "{}", res.to_json().to_pretty());
            } else {
                let _ = write!(out, "{}", res.render());
            }
            0
        }
        Err(e) => {
            let _ = writeln!(err, "error: {}", e);
            2
        }
    }
}

/// `ker iface --json FILE`: the signature of every user definition.
fn iface_json(c: &Checked) -> Json {
    use crate::resolve::DefKind;
    let items: Vec<Json> = sorted_user_defs(c)
        .into_iter()
        .filter(|d| {
            matches!(d.kind, DefKind::Fn | DefKind::Let | DefKind::Type | DefKind::Alias | DefKind::Effect | DefKind::Trait)
                && !crate::resolve::is_synthetic_name(&d.name)
        })
        .map(|d| {
            let sig = if matches!(d.kind, DefKind::Fn) { tools::signature(c, d.id) } else { d.name.clone() };
            Json::obj().with("name", d.name.as_str()).with("kind", d.kind.as_str()).with("pub", d.is_pub).with("signature", sig)
        })
        .collect();
    header("ker iface", c).with("ok", c.ok()).with("items", Json::Array(items)).with("text", tools::iface(c))
}

fn exit_ok(c: &Checked) -> i32 {
    if c.ok() {
        0
    } else {
        1
    }
}

fn usage(err: &mut dyn Write) -> i32 {
    let _ = write!(err, "{}", USAGE);
    2
}

/// The `ker test --json` document for a program that failed to compile:
/// the same schema as a test report (no tests ran) plus the diagnostics.
fn test_compile_failure_json(c: &Checked, phase: &str, diags: &[crate::diag::Diagnostic]) -> Json {
    let errors = diags.iter().filter(|d| d.is_error()).count();
    test_failure_json(c, phase, errors, diags.iter().map(|d| d.to_json(&c.sources)).collect())
}

/// The document of a `ker test` that ran nothing.
fn test_failure_json(c: &Checked, phase: &str, errors: usize, diags: Vec<Json>) -> Json {
    header("ker test", c)
        .with("ok", false)
        .with("phase", phase)
        .with("passed", 0i64)
        .with("failed", 0i64)
        .with("setup_error", Json::Null)
        .with("tests", Json::Array(Vec::new()))
        .with("error_count", errors)
        .with("diagnostics", Json::Array(diags))
}

/// `--seed` and `--samples` of `ker test`, validated.
fn test_numbers(opts: &Opts, err: &mut dyn Write) -> Result<(u64, u32), i32> {
    let seed = match opts.value("--seed").map(|s| s.parse::<u64>()) {
        None => eval::DEFAULT_SEED,
        Some(Ok(s)) => s,
        Some(Err(_)) => {
            let _ = writeln!(err, "error: --seed takes a non-negative integer");
            return Err(2);
        }
    };
    let samples = match opts.value("--samples").map(|s| s.parse::<u32>()) {
        None => eval::DEFAULT_SAMPLES,
        Some(Ok(n)) if n > 0 => n,
        Some(_) => {
            let _ = writeln!(err, "error: --samples takes a positive integer");
            return Err(2);
        }
    };
    Ok((seed, samples))
}

fn header(tool: &str, c: &Checked) -> Json {
    let f = c.sources.get(c.entry);
    Json::obj().with("schema_version", 1i64).with("protocol", crate::json::PROTOCOL_VERSION).with("tool", tool).with("tool_version", crate::pkg::TOOL_VERSION).with("file", f.name.as_str()).with("source_digest", f.sha256_digest())
}

fn with_checked(path: Option<&str>, err: &mut dyn Write, f: impl FnOnce(&Checked, &mut dyn Write) -> i32) -> i32 {
    with_checked_opts(path, CheckOptions::default(), err, f)
}

/// `with_checked` for a build profile (`--release`, `--strict`, `--contracts`).
fn with_checked_opts(path: Option<&str>, check_opts: CheckOptions, err: &mut dyn Write, f: impl FnOnce(&Checked, &mut dyn Write) -> i32) -> i32 {
    let Some(path) = path else { return usage(err) };
    match driver::load_path(Path::new(path)).map(|front| driver::check_with(front, check_opts)) {
        Ok(c) => f(&c, err),
        Err(e) => {
            let _ = writeln!(err, "error: {}", crate::diag::escape_controls(&e));
            2
        }
    }
}

/// Check and lower; compile errors are reported on `err` (exit 1). Warnings
/// in user code (redundant arms, holes) are shown too.
fn with_lowered(path: Option<&str>, err: &mut dyn Write, f: impl FnOnce(&Checked, &Program, &mut dyn Write) -> i32) -> i32 {
    with_lowered_opts(path, CheckOptions::default(), err, f)
}

fn with_lowered_opts(path: Option<&str>, check_opts: CheckOptions, err: &mut dyn Write, f: impl FnOnce(&Checked, &Program, &mut dyn Write) -> i32) -> i32 {
    with_checked_opts(path, check_opts, err, |c, err| {
        if !c.ok() {
            let _ = write!(err, "{}", c.render());
            let _ = writeln!(err, "{} error(s); nothing was run.", c.errors().count());
            return 1;
        }
        match lower::lower_program_with(c, c.opts.release, c.opts.contracts_verify_proved) {
            Ok(p) => f(c, &p, err),
            Err(diags) => {
                for d in diags {
                    let _ = writeln!(err, "{}", d.render(&c.sources));
                }
                1
            }
        }
    })
}

/// rc2: whether an output path names a Ker source (`.ker`) or a package
/// manifest (`ker.toml`), which no build/binding output may write to.
/// Compared case-insensitively and regardless of whether the exact casing
/// already exists, so behaviour is identical on case-sensitive (Linux) and
/// case-insensitive (macOS/Windows) file systems.
pub(super) fn clobbers_source(target: &Path) -> bool {
    target.extension().is_some_and(|e| e.eq_ignore_ascii_case("ker"))
        || target
            .file_name()
            .is_some_and(|n| n.eq_ignore_ascii_case(crate::pkg::manifest::MANIFEST_FILE))
}

/// Pin `--emit-stablehlo --out` before loading or checking sources so a
/// parent-directory swap during compilation cannot redirect the MLIR write
/// (Daybreak Blue T4).
fn pin_stablehlo_target(
    opts: &Opts,
    err: &mut dyn Write,
) -> Result<Option<crate::fs_atomic::PinnedOutputTarget>, i32> {
    let Some(out_str) = opts.value("--out") else {
        return Ok(None);
    };
    let t = Path::new(out_str);
    if clobbers_source(t) {
        let _ = writeln!(err, "error: the MLIR output `{}` would overwrite a source file.\nhint: choose another output with `-o OUT.mlir`.", t.display());
        return Err(1);
    }
    match crate::fs_atomic::PinnedOutputTarget::pin_existing(
        t,
        "refusing to write MLIR output through a symlink",
    ) {
        Ok(pinned) => Ok(Some(pinned)),
        Err(e) => {
            let _ = writeln!(err, "error: cannot write {}: {}", t.display(), e);
            Err(2)
        }
    }
}

/// Do two paths name the same file? Existing files are compared by identity
/// (device and inode on Unix, which also sees through case-insensitive file
/// systems, symlinks and `./`); otherwise by canonicalized parent directory
/// plus file name.
fn same_file(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(x), Ok(y)) = (std::fs::metadata(a), std::fs::metadata(b)) {
            return x.dev() == y.dev() && x.ino() == y.ino();
        }
    }
    fn norm(p: &Path) -> Option<PathBuf> {
        if let Ok(c) = p.canonicalize() {
            return Some(c);
        }
        let parent = match p.parent() {
            Some(x) if !x.as_os_str().is_empty() => x.to_path_buf(),
            _ => PathBuf::from("."),
        };
        Some(parent.canonicalize().ok()?.join(p.file_name()?))
    }
    match (norm(a), norm(b)) {
        (Some(x), Some(y)) => x == y,
        _ => a == b,
    }
}

fn sorted_user_defs(c: &Checked) -> Vec<&crate::resolve::DefInfo> {
    let mut defs: Vec<_> = c.resolved.defs.iter().filter(|x| !x.is_std).collect();
    defs.sort_by_key(|x| (x.module, x.item, x.method));
    defs
}

/// Directory tools skip package metadata and generated roots. Nested modules
/// named `trust` or `target` are ordinary source code.
pub(crate) fn skip_source_entry(root: &Path, dir: &Path, name: &str, is_dir: bool) -> bool {
    let package = || dir.join(crate::pkg::manifest::MANIFEST_FILE).is_file();
    if is_dir {
        name.starts_with('.') || (matches!(name, "target" | "ker-target") && (dir == root || package()))
    } else {
        name == crate::pkg::caps::TRUST_FILE && package()
    }
}

fn collect_ker_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)?.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for p in entries {
        let meta = std::fs::symlink_metadata(&p)?;
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if meta.file_type().is_symlink() || skip_source_entry(root, dir, name, meta.is_dir()) {
            continue;
        }
        if meta.is_dir() {
            collect_ker_files(root, &p, out)?;
        } else if p.extension().and_then(|e| e.to_str()) == Some("ker") {
            out.push(p);
        }
    }
    Ok(())
}

fn fmt_one_file(path: &str, check: bool, write: bool, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            let _ = writeln!(err, "error: cannot read {}: {}", path, e);
            return 2;
        }
    };
    match crate::fmt::format_source(&text) {
        Ok(formatted) => {
            if check {
                if formatted == text {
                    0
                } else {
                    let _ = writeln!(err, "{} is not formatted", path);
                    1
                }
            } else if write {
                if formatted != text {
                    if let Err(e) = std::fs::write(path, &formatted) {
                        let _ = writeln!(err, "error: cannot write {}: {}", path, e);
                        return 2;
                    }
                }
                0
            } else {
                let _ = write!(out, "{}", formatted);
                0
            }
        }
        Err(diags) => {
            let mut sm = crate::span::SourceMap::new();
            sm.add(path, vec![], text.as_str());
            for d in diags {
                let _ = writeln!(err, "{}", d.render(&sm));
            }
            1
        }
    }
}

fn cmd_fmt(opts: &Opts, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let Some(path) = opts.file(0) else { return usage(err) };
    let check = opts.has("--check");
    let write = opts.has("--write");
    if Path::new(path).is_dir() {
        if !check && !write {
            let _ = writeln!(err, "error: `ker fmt` on a directory requires `--check` or `--write`");
            return 2;
        }
        let mut files = Vec::new();
        if let Err(e) = collect_ker_files(Path::new(path), Path::new(path), &mut files) {
            let _ = writeln!(err, "error: cannot read directory {}: {}", path, e);
            return 2;
        }
        let mut status = 0;
        for f in files {
            let rc = fmt_one_file(&f.display().to_string(), check, write, out, err);
            if rc != 0 {
                status = if status == 2 || rc == 2 { 2 } else { 1 };
            }
        }
        return status;
    }
    fmt_one_file(path, check, write, out, err)
}

// ---------------------------------------------------------------------------
// graph

/// The definition nodes of `ker graph --json`.
fn graph_json(c: &Checked) -> Json {
    let r = &c.resolved;
    let g = r.graph_with_dispatch();
    let d = hash::digest_program(r);
    let nodes: Vec<Json> = sorted_user_defs(c)
        .iter()
        .map(|x| {
            let mut deps: Vec<String> = g.deps(x.id).iter().map(|&dep| if r.def(dep).is_std { r.def(dep).qualified.clone() } else { r.def(dep).name.clone() }).collect();
            deps.sort();
            deps.dedup();
            Json::obj().with("name", x.name.as_str()).with("kind", x.kind.as_str()).with("def_digest", d.def_digest(x.id)).with("dep_digest", d.dep_digest(x.id)).with("recursive", g.is_recursive(x.id)).with("deps", deps)
        })
        .collect();
    Json::Array(nodes)
}

fn graph(c: &Checked, json: bool) -> String {
    let r = &c.resolved;
    let g = r.graph_with_dispatch();
    let d = hash::digest_program(r);
    let module = hash::module_hash(r, r.entry_module(), &d);
    let defs = sorted_user_defs(c);
    let dep_names = |x: &crate::resolve::DefInfo| -> Vec<String> {
        let mut v: Vec<String> = g.deps(x.id).iter().map(|&dep| if r.def(dep).is_std { r.def(dep).qualified.clone() } else { r.def(dep).name.clone() }).collect();
        v.sort();
        v.dedup();
        v
    };
    if json {
        let nodes: Vec<Json> = defs
            .iter()
            .map(|x| {
                Json::obj()
                    .with("name", x.name.as_str())
                    .with("kind", x.kind.as_str())
                    .with("def_digest", d.def_digest(x.id))
                    .with("dep_digest", d.dep_digest(x.id))
                    .with("recursive", g.is_recursive(x.id))
                    .with("deps", dep_names(x))
            })
            .collect();
        let edges: usize = defs.iter().map(|x| dep_names(x).len()).sum();
        format!("{}\n", header("ker graph", c).with("module_hash", module).with("node_count", defs.len()).with("edge_count", edges).with("nodes", Json::Array(nodes)).to_pretty())
    } else {
        let mut s = format!("module {}\n", module);
        for x in defs {
            let deps = dep_names(x);
            let rec = if g.is_recursive(x.id) { " (recursive)" } else { "" };
            s.push_str(&format!("{} {}{}  def {}  deps {}\n", x.kind.as_str(), x.name, rec, &d.def_digest(x.id)[..16], &d.dep_digest(x.id)[..16]));
            if !deps.is_empty() {
                s.push_str(&format!("    -> {}\n", deps.join(", ")));
            }
        }
        s
    }
}

// ---------------------------------------------------------------------------
// run / build / test

fn contracts_verify_proved(opts: &Opts, err: &mut dyn Write) -> Result<bool, i32> {
    match opts.value("--contracts") {
        None | Some("default") => Ok(false),
        Some("verify-proved") => Ok(true),
        Some(v) => {
            let _ = writeln!(err, "error: --contracts takes `default` or `verify-proved` (got `{}`)", v);
            Err(2)
        }
    }
}

fn opt_level(opts: &Opts, err: &mut dyn Write) -> Result<u8, i32> {
    match opts.value("--opt") {
        None => Ok(2),
        Some(v) => match v.parse::<u8>() {
            Ok(n) if n <= 3 => Ok(n),
            _ => {
                let _ = writeln!(err, "error: --opt takes 0, 1, 2 or 3 (got `{}`)", v);
                Err(2)
            }
        },
    }
}

fn render_native_error(e: &NativeError, c: &Checked) -> String {
    let mut s = format!("error[{}]: {}\n", e.code, e.message);
    if let (Some(src), Some(span)) = (e.source, e.span) {
        if let Some(f) = c.sources.files().get(src as usize) {
            let lc = f.line_col(span.start);
            s.push_str(&format!("  --> {}:{}:{}\n\n", crate::diag::escape_controls(&f.name), lc.line, lc.col));
            s.push_str(&crate::diag::render_snippet(f, span));
        }
    }
    if e.code == "E_UNIMPL" || e.code == "E_NATIVE_UNSUPPORTED" {
        s.push_str("\nhint: pass `--allow-eval-fallback` to fall back to the reference evaluator, or run `ker run --eval FILE` directly.\n");
    }
    s
}

fn native_exit(e: &NativeError) -> i32 {
    match e.code.as_str() {
        "E_CC_NOT_FOUND" | "E_IO" => 2,
        _ => 1,
    }
}

fn run_on_evaluator(c: &Checked, p: &Program, opts: &Opts, stats: bool, err: &mut dyn Write) -> i32 {
    let args = match program_args(c, opts, err) {
        Ok(a) => a,
        Err(code) => return code,
    };
    let mut host = StdHost::with_args(args);
    let result = eval::run_main_with(p, &mut host);
    report_eval(c, p, result, stats, err)
}

/// v1.2: the program's arguments for the evaluator's `Args`. When `main`
/// performs `Args`, a non-UTF-8 argument stops the run before `main` starts
/// (`E_ARGS_NOT_UTF8`, exit 2, naming its index only), as the native entry
/// point does.
fn program_args(c: &Checked, opts: &Opts, err: &mut dyn Write) -> Result<Vec<String>, i32> {
    let uses_args = crate::tools::main_effects(c).iter().any(|l| l == "Args");
    let mut out = Vec::with_capacity(opts.passthrough.len());
    for (i, a) in opts.passthrough.iter().enumerate() {
        match a.to_str() {
            Some(s) => out.push(s.to_string()),
            None if uses_args => {
                let _ = writeln!(err, "{}", args_not_utf8_message(i));
                return Err(2);
            }
            None => out.push(String::new()),
        }
    }
    Ok(out)
}

/// The `E_ARGS_NOT_UTF8` line (the native entry point prints the same).
pub fn args_not_utf8_message(index: usize) -> String {
    format!("error[E_ARGS_NOT_UTF8]: program argument {} is not valid UTF-8", index)
}

/// `--record` / `--replay` / `--trace-mask` (L5): rejected up front when
/// combined with each other wrongly or with a native-only option, since a
/// trace is taken at the reference evaluator's host boundary.
fn check_trace_options(opts: &Opts, err: &mut dyn Write) -> Result<(), i32> {
    let (record, replay) = (opts.value("--record").is_some(), opts.value("--replay").is_some());
    if replay && opts.dashdash {
        let _ = writeln!(err, "error: --replay answers `Args` from the trace, so it cannot take program arguments after `--`");
        return Err(2);
    }
    if record && replay {
        let _ = writeln!(err, "error: --record and --replay cannot be combined: record a run first, then replay its trace");
        return Err(2);
    }
    if opts.value("--trace-mask").is_some() && !record && !replay {
        let _ = writeln!(err, "error: --trace-mask chooses which effects stay outside a trace, so it needs --record or --replay");
        return Err(2);
    }
    if record || replay {
        let native: Vec<&str> = ["--native", "--native-only", "--allow-eval-fallback", "--no-reuse", "--asan", "--opt"].into_iter().filter(|f| opts.has(f) || opts.value(f).is_some()).collect();
        if !native.is_empty() {
            let which = if record { "--record" } else { "--replay" };
            let _ = writeln!(err, "error: {which} traces the reference evaluator's host effects, so it cannot be combined with {}", native.join(", "));
            return Err(2);
        }
        trace_policy(opts, err)?;
    }
    Ok(())
}

fn trace_policy(opts: &Opts, err: &mut dyn Write) -> Result<TracePolicy, i32> {
    let mut kinds = Vec::new();
    for list in opts.values_of("--trace-mask") {
        for name in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            match EffectKind::parse(name) {
                Some(k) => kinds.push(k),
                None => {
                    let known: Vec<&str> = EffectKind::ALL.iter().map(|k| k.as_str()).collect();
                    let _ = writeln!(err, "error: --trace-mask: `{name}` is not a host effect (expected one of {})", known.join(", "));
                    return Err(2);
                }
            }
        }
    }
    Ok(TracePolicy::masking(&kinds))
}

/// Deterministic SHA-256 over all user source files in `c` (single-file or
/// package input), recorded in the L5 trace header as `program_hash`.
fn program_hash(c: &Checked) -> String {
    let mut parts: Vec<(&str, String, &str)> = c
        .sources
        .files()
        .iter()
        .filter(|f| !f.name.starts_with("<std") && f.module.first().map(|m| m.as_str()) != Some("std"))
        .map(|f| {
            let role = if f.id == c.entry { "entry" } else { "mod" };
            let key = if f.id == c.entry {
                f.module.join("::")
            } else if f.name.starts_with("pkg:") || f.name.starts_with("kiface:") {
                f.name.clone()
            } else {
                f.module.join("::")
            };
            (role, key, f.sha256_digest())
        })
        .collect();
    parts.sort();
    let mut buf = String::from("ker-program-hash/v1\n");
    for (role, key, digest) in parts {
        buf.push_str(role);
        buf.push('\t');
        buf.push_str(&key);
        buf.push('\t');
        buf.push_str(digest);
        buf.push('\n');
    }
    format!("sha256:{}", crate::sha256::sha256_hex(buf.as_bytes()))
}

/// Whether writing the `--record` trace to `target` would overwrite the entry
/// file or any loaded source file of `c`.
fn record_would_overwrite_source(c: &Checked, opts: &Opts, target: &Path) -> Option<String> {
    if let Some(arg0) = opts.file(0) {
        let p = Path::new(arg0);
        if p.is_file() && same_file(p, target) {
            return Some(arg0.to_string());
        }
    }
    let root = Path::new(opts.file(0).unwrap_or("."));
    for f in c.sources.files() {
        if f.name.starts_with('<') {
            continue;
        }
        if let Some(rest) = f.name.strip_prefix("pkg:") {
            if let Some((_, rel)) = rest.split_once('/') {
                let cand = root.join(rel);
                if cand.is_file() && same_file(&cand, target) {
                    return Some(cand.display().to_string());
                }
            }
        } else {
            let p = Path::new(&f.name);
            if p.is_file() && same_file(p, target) {
                return Some(f.name.clone());
            }
        }
    }
    None
}

/// Runs `main` on the evaluator behind a recording or replaying host. A
/// recorded run writes its trace even when it traps, so the failure can be
/// replayed. A replay verifies `--trace-mask` against the trace header before
/// running live effects, verifies `program_hash`, streams verified `Stdout`
/// and `Stderr` in exact recorded interleaved order, and aborts immediately
/// on the first divergence (`E_REPLAY_MISMATCH`), any recorded calls left
/// over (`E_REPLAY_UNCONSUMED`), or a trace that fails its digest
/// (`E_TRACE_DIGEST`).
fn run_traced(c: &Checked, p: &Program, opts: &Opts, stats: bool, err: &mut dyn Write) -> i32 {
    if let Some(path) = opts.value("--record") {
        let policy = match trace_policy(opts, err) {
            Ok(p) => p,
            Err(code) => return code,
        };
        if let Some(src) = record_would_overwrite_source(c, opts, Path::new(path)) {
            let _ = writeln!(err, "error: the trace output `{path}` would overwrite the source file `{src}`.\nhint: choose another path for `--record`.");
            return 2;
        }
        // v1.0-final (Fable audit): pin the trace's parent directory (no
        // symlink along it or at the leaf, `E_TREE_SYMLINK`) before the
        // program runs, then publish through that `dirfd` atomically.
        let pinned = match crate::fs_atomic::PinnedOutputTarget::pin_existing(Path::new(path), "refusing to write the --record trace through a symlink") {
            Ok(t) => t,
            Err(e) => {
                let _ = writeln!(err, "error: cannot write the trace to {path}: {e}");
                return 2;
            }
        };
        let name = c.sources.get(c.entry).name.clone();
        let ph = program_hash(c);
        let args = match program_args(c, opts, err) {
            Ok(a) => a,
            Err(code) => return code,
        };
        let mut host = RecordingHost::new_with_hash(StdHost::with_args(args), &name, ph, &policy);
        let result = eval::run_main_with(p, &mut host);
        let (_, trace) = host.finish();
        let _ = std::io::stdout().flush();
        // v1.2: a trace may hold arguments and environment values, so it is
        // private to its owner (0600).
        if let Err(e) = pinned.write_bytes_atomic(trace.to_ndjson().as_bytes(), 0o600) {
            let _ = writeln!(err, "error: cannot write the trace to {path}: {e}");
            return 2;
        }
        return report_eval(c, p, result, stats, err);
    }
    let Some(path) = opts.value("--replay") else { return run_on_evaluator(c, p, opts, stats, err) };
    let cli_policy = match trace_policy(opts, err) {
        Ok(p) => p,
        Err(code) => return code,
    };
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            let _ = writeln!(err, "error: cannot read the trace {path}: {e}");
            return 2;
        }
    };
    let trace = match Trace::from_ndjson(&text) {
        Ok(t) => t,
        Err(e) if e.code == "E_TRACE_SYNTAX" => match Trace::from_json(&text) {
            Ok(t) => t,
            Err(_) => {
                let _ = writeln!(err, "{e}");
                return 1;
            }
        },
        Err(e) => {
            let _ = writeln!(err, "{e}");
            return 1;
        }
    };
    // H2: never trust `"masked"` from the trace header alone; require the CLI
    // `--trace-mask` set to match before executing any code or live effects.
    if let Err(e) = trace.check_policy(&cli_policy) {
        let _ = writeln!(err, "{e}");
        return 1;
    }
    let ph = program_hash(c);
    let prog_check = trace.check_program_hash(&ph);
    // If any effect is masked (live effects would execute), refuse a
    // mismatched program immediately before executing a single instruction.
    if let Err(ref pe) = prog_check {
        if !trace.masked.is_empty() {
            let _ = writeln!(err, "{pe}");
            return 1;
        }
    }
    let mut host = match ReplayHost::with_policy(trace, &cli_policy, StdHost::new()) {
        Ok(h) => h,
        Err(e) => {
            let _ = writeln!(err, "{e}");
            return 1;
        }
    };
    // Astra #10: emit verified Stdout and Stderr immediately in recorded
    // interleaved order when the program matches (suppress output when
    // program_hash mismatches so no stale output leaks before the error).
    host.stream_output = prog_check.is_ok();
    let result = eval::run_main_with(p, &mut host);
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    if let Err(e) = host.finish() {
        let _ = writeln!(err, "{e}");
        if let Err(pe) = prog_check {
            let _ = writeln!(err, "{pe}");
        }
        return 1;
    }
    if let Err(pe) = prog_check {
        let _ = writeln!(err, "{pe}");
        return 1;
    }
    report_eval(c, p, result, stats, err)
}

fn report_eval(c: &Checked, p: &Program, result: Result<eval::RunOutcome, eval::EvalError>, stats: bool, err: &mut dyn Write) -> i32 {
    match result {
        Ok(outcome) => {
            if stats {
                let _ = writeln!(err, "{}", outcome.stats.report_line("total"));
            }
            0
        }
        Err(e) => {
            let _ = std::io::stdout().flush();
            let _ = write!(err, "{}", e.render(&p.sources, Some(&c.sources)));
            e.exit_code()
        }
    }
}

/// A private per-run temporary directory, removed with everything in it
/// when dropped.
struct RunDir {
    path: PathBuf,
}

impl RunDir {
    fn create(tag: &str) -> std::io::Result<RunDir> {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let path = std::env::temp_dir().join(format!("ker-{}-{}-{}", tag, std::process::id(), nanos));
        std::fs::create_dir(&path)?;
        Ok(RunDir { path })
    }
}

impl Drop for RunDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn exit_code(status: std::process::ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return 128 + sig;
        }
    }
    1
}

fn cmd_run(c: &Checked, p: &Program, opts: &Opts, err: &mut dyn Write) -> i32 {
    if p.entry.is_none() {
        let _ = writeln!(err, "error: {} has no `main` function to run.\nhint: add `fn main() -> Unit ! {{Console}} {{ ... }}`, or use `ker test` to run its tests.", c.sources.get(c.entry).name);
        return 1;
    }
    for d in c.user_diagnostics().filter(|d| !d.is_error()) {
        let _ = writeln!(err, "{}", d.render(&c.sources));
    }
    let stats = opts.has("--stats");
    if opts.value("--record").is_some() || opts.value("--replay").is_some() {
        return run_traced(c, p, opts, stats, err);
    }
    // Review C3: native-only options select the native back end on their own
    // (`--eval` with any of them is rejected up front in `run`).
    if !wants_native(opts) {
        return run_on_evaluator(c, p, opts, stats, err);
    }
    let opt = match opt_level(opts, err) {
        Ok(o) => o,
        Err(code) => return code,
    };
    // Review C10: the binary and every sidecar the toolchain writes next to it
    // (the C file, macOS `.dSYM` bundles under --asan) live in one per-run
    // directory that is removed as a whole.
    let dir = match RunDir::create("run") {
        Ok(d) => d,
        Err(e) => {
            let _ = writeln!(err, "error: cannot create a temporary directory: {}", e);
            return 2;
        }
    };
    let nopts = NativeOptions { output: dir.path.join("main"), opt_level: opt, reuse: !opts.has("--no-reuse"), sanitize: opts.has("--asan"), stats, ..NativeOptions::default() };
    match native::build_binary(p, &nopts) {
        Ok(report) => {
            for w in &report.warnings {
                let _ = writeln!(err, "warning: {}", w);
            }
            let status = std::process::Command::new(&report.binary_path).args(&opts.passthrough).status();
            drop(dir);
            match status {
                Ok(s) => exit_code(s),
                Err(e) => {
                    let _ = writeln!(err, "error: cannot run the native binary: {}", e);
                    2
                }
            }
        }
        Err(e) if opts.has("--allow-eval-fallback") && !opts.has("--native-only") && (e.code == "E_NATIVE_UNSUPPORTED" || e.code == "E_UNIMPL") => {
            let _ = write!(err, "{}", render_native_error(&e, c));
            let _ = writeln!(err, "note: falling back to the reference evaluator because `--allow-eval-fallback` was passed.");
            run_on_evaluator(c, p, opts, stats, err)
        }
        Err(e) => {
            let _ = write!(err, "{}", render_native_error(&e, c));
            native_exit(&e)
        }
    }
}

/// Every `?hole` in the lowered program (all reachable from an entry point).
pub fn ir_holes(p: &Program) -> Vec<(String, u32, Span)> {
    fn push_rhs<'a>(rhs: &'a IrRhs, work: &mut Vec<&'a IrExpr>) {
        match rhs {
            IrRhs::Expr(inner) | IrRhs::Loop { body: inner, .. } => work.push(inner),
            IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => push_rhs(body, work),
            _ => {}
        }
    }
    let mut out = Vec::new();
    let mut work: Vec<&IrExpr> = p.functions.iter().map(|f| &f.body).collect();
    while let Some(e) = work.pop() {
        match e {
            IrExpr::Let { rhs, body, .. } => {
                push_rhs(rhs, &mut work);
                work.push(body);
            }
            IrExpr::Switch { arms, default, .. } => {
                work.extend(arms.iter().map(|a| &a.body));
                if let Some(d) = default {
                    work.push(d);
                }
            }
            IrExpr::Hole { name, source, span, .. } => out.push((name.clone(), *source, *span)),
            IrExpr::Atom(_) | IrExpr::Trap { .. } => {}
        }
    }
    out.sort_by_key(|h| (h.1, h.2.start));
    out.dedup();
    out
}

fn collect_holes(c: &Checked, p: &Program) -> Vec<(String, u32, Span)> {
    let mut holes: Vec<(String, u32, Span)> = c.holes().iter().map(|h| (h.name.clone(), h.source.0, h.span)).collect();
    holes.extend(ir_holes(p));
    holes.sort_by_key(|h| (h.1, h.2.start));
    holes.dedup();
    holes
}

/// The functions a `--shared` library exports: the entry module's `pub`
/// non-generic functions (never private helpers or the prelude). An export
/// may diverge and use runtime host effects except `Args` and `Env`.
fn shared_exports(c: &Checked, p: &Program) -> Result<Program, Vec<String>> {
    use crate::resolve::DefKind;
    use crate::types::Ty;
    let r = &c.resolved;
    let entry = r.entry_module();
    let mut public: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut errors = Vec::new();
    for d in &r.defs {
        if d.is_std || d.kind != DefKind::Fn || d.module != entry || !d.is_pub || d.name == "main" || crate::resolve::is_synthetic_name(&d.name) {
            continue;
        }
        public.insert(d.name.as_str());
        if let Some(row) = c.typed.fn_rows.get(&d.id) {
            let mut labels = Vec::new();
            let mut t = c.typed.subst.zonk(row);
            let mut process_inputs = Vec::new();
            while let Ty::RowExt(l, _, rest) = t {
                // Divergence and host effects (Console, FS, Clock, Rand, ...)
                // run on the runtime's own handlers; any other effect would
                // reach an export boundary with nothing to handle it.
                // The hidden `Foreign~unsync` (Wave 6A F2) is a typing
                // marker with no runtime presence.
                let host = l == "Diverge" || l == crate::types::FOREIGN_UNSYNC || p.effects.iter().any(|e| e.name == l && e.host);
                // v1.2: `Args` and `Env` read the *executable's* arguments
                // and environment, which a library loaded into another
                // process does not own.
                if l == "Args" || l == "Env" {
                    process_inputs.push(l);
                } else if !host {
                    labels.push(l);
                }
                t = *rest;
            }
            if !process_inputs.is_empty() {
                errors.push(format!(
                    "`pub fn {}` performs {{{}}}: a --shared export cannot read the host process's command-line arguments or environment (take them as parameters instead)",
                    d.name,
                    process_inputs.join(", ")
                ));
            }
            if !labels.is_empty() {
                errors.push(format!(
                    "`pub fn {}` performs {{{}}}, which nothing handles at a --shared export boundary (make it private, or handle these effects inside a `pub fn` wrapper)",
                    d.name,
                    labels.join(", ")
                ));
            }
        }
    }
    if !errors.is_empty() {
        return Err(errors);
    }
    let mut q = p.clone();
    q.exports.retain(|f| {
        let name = &p.functions[f.index()].name;
        public.contains(name.split('<').next().unwrap_or(name))
    });
    Ok(q)
}

/// v0.8 `ker build --emit-stablehlo`: every `@kernel` of a checked file or
/// package as validated StableHLO MLIR (modules separated by `// -----`,
/// the `mlir-opt --split-input-file` convention), to `--out` or stdout.
/// `--json` reports the kernels (protocol 2) instead of printing the MLIR.
fn cmd_emit_stablehlo(c: &mut Checked, opts: &Opts, package: Option<(&str, &std::collections::BTreeSet<usize>)>, pinned_out: Option<&crate::fs_atomic::PinnedOutputTarget>, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let scope = package.map(|(_, m)| m);
    let package = package.map(|(n, _)| n);
    let json = opts.has("--json");
    let tool = "ker build";
    let fail = |c: &Checked, out: &mut dyn Write, err: &mut dyn Write| {
        if json {
            let mut doc = c.report_json().with("tool", tool).with("tool_version", crate::pkg::TOOL_VERSION).with("emit", "stablehlo");
            if let Some(p) = package {
                doc = doc.with("package", p);
            }
            let _ = writeln!(out, "{}", doc.to_pretty());
        }
        let _ = write!(err, "{}", c.render());
        1
    };
    if !c.ok() {
        return fail(c, out, err);
    }
    let kernels = match lower::emit_kernels_in(c, scope) {
        Ok(k) => k,
        Err(diags) => {
            for mut d in diags {
                d.stamp(&c.sources);
                c.diagnostics.push(d);
            }
            crate::diag::sort_diagnostics(&mut c.diagnostics);
            return fail(c, out, err);
        }
    };
    if kernels.is_empty() {
        let d = Diagnostic::error("E_NO_KERNELS", c.entry, crate::span::Span::DUMMY, "there is no `@kernel total fn` to export to StableHLO").with_hint("Mark a pure tensor function `@kernel total fn` (its tensors need static shapes).");
        c.diagnostics.push(d);
        return fail(c, out, err);
    }
    let text: String = kernels.iter().map(|k| k.mlir.as_str()).collect::<Vec<_>>().join("// -----\n");
    let target = opts.value("--out").map(PathBuf::from);
    if let Some(t) = &target {
        if clobbers_source(t) || c.sources.files().iter().any(|f| same_file(Path::new(&f.name), t)) {
            let _ = writeln!(err, "error: the MLIR output `{}` would overwrite a source file.\nhint: choose another output with `-o OUT.mlir`.", t.display());
            return 1;
        }
        // Daybreak Blue T4: publish through the pre-pinned parent `dirfd`.
        let fallback_pin;
        let pinned = match pinned_out {
            Some(p) => p,
            None => match crate::fs_atomic::PinnedOutputTarget::pin_existing(
                t,
                "refusing to write MLIR output through a symlink",
            ) {
                Ok(p) => {
                    fallback_pin = p;
                    &fallback_pin
                }
                Err(e) => {
                    let _ = writeln!(err, "error: cannot write {}: {}", t.display(), e);
                    return 2;
                }
            },
        };
        if let Err(e) = pinned.write_bytes_atomic(text.as_bytes(), 0o644) {
            let _ = writeln!(err, "error: cannot write {}: {}", t.display(), e);
            return 2;
        }
    }
    if json {
        let rows: Vec<Json> = kernels
            .iter()
            .map(|k| {
                let lc = c.sources.files().get(k.source.0 as usize).map(|f| f.line_col(k.span.start));
                let ops: Vec<(String, Json)> = k.module.op_counts.iter().map(|(n, v)| (n.clone(), Json::from(*v))).collect();
                let mut row = Json::obj()
                    .with("name", k.name.as_str())
                    .with("module", k.module.module_name.as_str())
                    .with("func", k.module.func_name.as_str())
                    .with("line", lc.as_ref().map(|l| l.line).unwrap_or(0))
                    .with("arg_types", Json::Array(k.module.arg_types.iter().map(|s| Json::from(s.as_str())).collect()))
                    .with("result_types", Json::Array(k.module.result_types.iter().map(|s| Json::from(s.as_str())).collect()))
                    .with("op_counts", Json::Object(ops))
                    .with("gathers", k.module.gathers)
                    .with("guarded_gathers", k.module.guarded_gathers)
                    .with("scatters", k.module.scatters)
                    .with("guarded_scatters", k.module.guarded_scatters)
                    .with("validated", true);
                if target.is_none() {
                    row = row.with("mlir", k.mlir.as_str());
                }
                row
            })
            .collect();
        let mut doc = header(tool, c).with("ok", true).with("emit", "stablehlo").with("kernel_count", kernels.len()).with("kernels", Json::Array(rows));
        doc = doc.with("output", target.as_ref().map(|t| Json::from(t.display().to_string())).unwrap_or(Json::Null));
        if let Some(p) = package {
            doc = doc.with("package", p);
        }
        let _ = writeln!(out, "{}", doc.to_pretty());
    } else if let Some(t) = &target {
        let _ = writeln!(out, "wrote {} validated StableHLO kernel{} to {}", kernels.len(), if kernels.len() == 1 { "" } else { "s" }, t.display());
    } else {
        let _ = write!(out, "{}", text);
    }
    0
}

fn cmd_build(c: &Checked, p: &Program, opts: &Opts, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let Some(path) = opts.file(0) else { return usage(err) };
    let shared = opts.has("--shared");
    let filtered;
    let p = if shared {
        match shared_exports(c, p) {
            Ok(q) => {
                filtered = q;
                &filtered
            }
            Err(es) => {
                for e in es {
                    let _ = writeln!(err, "error[E_NATIVE_UNSUPPORTED]: {e}");
                }
                let _ = writeln!(err, "hint: omit --shared (and --emit-header/--emit-python) to build an executable.");
                return 1;
            }
        }
    } else {
        p
    };
    // A shared library exports functions; only an executable needs `main`.
    if p.entry.is_none() && !shared {
        let _ = writeln!(err, "error: {} has no `main` function to build.\nhint: add `fn main() -> Unit ! {{Console}} {{ ... }}`, or use `ker test` to run its tests.", c.sources.get(c.entry).name);
        return 1;
    }
    // Review C7: every hole blocks a build, including holes in functions the
    // lowering dropped as unreachable (`ir_holes` only sees reachable code).
    let holes = collect_holes(c, p);
    if !holes.is_empty() {
        for (name, src, span) in &holes {
            if let Some(f) = c.sources.files().get(*src as usize) {
                let lc = f.line_col(span.start);
                let _ = writeln!(err, "-- CANNOT BUILD: TYPED HOLE ------------------------------ {}:{}:{}\n", crate::diag::escape_controls(&f.name), lc.line, lc.col);
                let _ = writeln!(err, "The program still contains the hole `?{}`. A native binary cannot be built until it is filled.\n", name);
                let _ = write!(err, "{}", crate::diag::render_snippet(f, *span));
            }
        }
        let _ = writeln!(err, "\nhint: `ker check --json {}` lists ranked candidates for each hole; `ker run` can still execute the program up to the hole.", path);
        return 1;
    }
    let opt = match opt_level(opts, err) {
        Ok(o) => o,
        Err(code) => return code,
    };
    let output = match opts.value("--out") {
        Some(o) => PathBuf::from(o),
        None => PathBuf::from(Path::new(path).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "a.out".into())),
    };
    // Review F7: never let the binary (or the kept C file) overwrite the
    // program's own source, e.g. `ker build prog` for an extensionless file.
    let kept_c = {
        let mut p = output.as_os_str().to_os_string();
        p.push(".c");
        PathBuf::from(p)
    };
    // v0.8-final: the same holds for the `--shared` binding files.
    let mut targets: Vec<(PathBuf, &str, &str)> = vec![(output.clone(), "the output binary", "--out PATH")];
    if opts.has("--keep-c") {
        targets.push((kept_c, "the kept C file", "--out PATH"));
    }
    if let Some(h) = opts.value("--emit-header") {
        targets.push((PathBuf::from(h), "the C header", "--emit-header PATH"));
    }
    if let Some(p) = opts.value("--emit-python") {
        targets.push((PathBuf::from(p), "the Python wrapper", "--emit-python PATH"));
    }
    for (target, what, flag) in &targets {
        let victim = if same_file(Path::new(path), target) {
            Some(path.to_string())
        } else if clobbers_source(target) {
            Some(target.display().to_string())
        } else {
            None
        };
        if let Some(victim) = victim {
            let also = if *flag == "--out PATH" { " (or give the source a `.ker` extension)" } else { "" };
            let _ = writeln!(err, "error: {what} `{}` would overwrite the source file `{victim}`.\nhint: choose another output with `{flag}`{also}.", target.display());
            return 2;
        }
    }
    let nopts = NativeOptions {
        output,
        opt_level: opt,
        reuse: !opts.has("--no-reuse"),
        sanitize: opts.has("--asan"),
        keep_c: opts.has("--keep-c"),
        stats: opts.has("--stats"),
        shared,
        emit_header: opts.value("--emit-header").map(PathBuf::from),
        emit_python: opts.value("--emit-python").map(PathBuf::from),
        ..NativeOptions::default()
    };
    match native::build_binary(p, &nopts) {
        Ok(r) => {
            for w in &r.warnings {
                let _ = writeln!(err, "warning: {}", w);
            }
            let _ = writeln!(out, "built {} ({} functions, {} bytes of C, {} in {} ms)", r.binary_path.display(), r.functions, r.c_bytes, r.compiler, r.compile_ms);
            if let Some(cpath) = &r.c_path {
                let _ = writeln!(out, "kept C source: {}", cpath.display());
            }
            0
        }
        Err(e) if shared => {
            // Not `render_native_error`: its evaluator-fallback hint does not apply here.
            let _ = writeln!(err, "error[{}]: {}", e.code, e.message);
            let _ = writeln!(err, "hint: omit --shared (and --emit-header/--emit-python) to build an executable.");
            native_exit(&e)
        }
        Err(e) => {
            let _ = write!(err, "{}", render_native_error(&e, c));
            native_exit(&e)
        }
    }
}

fn cmd_test(c: &Checked, p: &Program, opts: &Opts, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let (seed, samples) = match test_numbers(opts, err) {
        Ok(n) => n,
        Err(code) => return code,
    };
    if let Some(code) = test_hole_gate(c, p, opts.file(0).unwrap_or("<file>"), opts.has("--json"), out, err) {
        return code;
    }
    let topts = TestOptions {
        seed,
        samples,
        filter: opts.value("--filter").map(|s| s.to_string()),
        exact: opts.has("--exact"),
        in_source: opts.value("--in").map(|s| s.to_string()),
        file: opts.file(0).map(|s| s.to_string()),
        live_itests: true,
        release: c.opts.release,
        contracts_verify_proved: c.opts.contracts_verify_proved,
        ..TestOptions::default()
    };
    if let Some(code) = test_source_gate(c, p, &topts, opts.has("--json"), out, err) {
        return code;
    }
    cmd_test_run(c, p, &topts, opts, out)
}

/// `ker test --in` must name a source of the program
/// (`E_TEST_UNKNOWN_SOURCE`), in file and package mode alike:
/// `Some(exit code)` when it does not.
fn test_source_gate(c: &Checked, p: &Program, topts: &TestOptions, json: bool, out: &mut dyn Write, err: &mut dyn Write) -> Option<i32> {
    let msg = topts.unknown_in_source(&p.sources)?;
    let code = "E_TEST_UNKNOWN_SOURCE";
    if json {
        let doc = test_failure_json(c, "select", 1, vec![Json::obj().with("code", code).with("severity", "error").with("message", msg.as_str())]);
        let _ = writeln!(out, "{}", doc.with("code", code).with("error", msg.as_str()).to_pretty());
    }
    let _ = writeln!(err, "error[{code}]: {}", crate::diag::escape_controls(&msg));
    Some(1)
}

/// `ker test` refuses a program with typed holes (`E_HOLE_IN_TEST`), in
/// file and package mode alike: `Some(exit code)` when it has one.
fn test_hole_gate(c: &Checked, p: &Program, path: &str, json: bool, out: &mut dyn Write, err: &mut dyn Write) -> Option<i32> {
    let holes = collect_holes(c, p);
    if !holes.is_empty() {
        let mut hole_diags: Vec<Diagnostic> = holes
            .iter()
            .map(|(name, src, span)| {
                let mut d = Diagnostic::error(
                    "E_HOLE_IN_TEST",
                    SourceId(*src),
                    *span,
                    format!("The program still contains the typed hole `?{}`. `ker test` refuses programs with unfilled holes.", name),
                )
                .with_hint(format!("Fill `?{}` first (run `ker check --json {}` to see ranked candidates).", name, path));
                d.stamp(&c.sources);
                d
            })
            .collect();
        crate::diag::sort_diagnostics(&mut hole_diags);
        if json {
            let _ = writeln!(out, "{}", test_compile_failure_json(c, "holes", &hole_diags).to_pretty());
        } else {
            for d in &hole_diags {
                let _ = writeln!(err, "{}", d.render(&c.sources));
            }
        }
        return Some(1);
    }
    None
}

fn cmd_test_run(c: &Checked, p: &Program, topts: &TestOptions, opts: &Opts, out: &mut dyn Write) -> i32 {
    let report = eval::run_tests(p, topts);
    if opts.has("--json") {
        let _ = writeln!(out, "{}", report.to_json(&p.sources, Some(&c.sources)).to_pretty());
    } else {
        let _ = write!(out, "{}", report.render(&p.sources, Some(&c.sources)));
    }
    if report.ok() {
        0
    } else {
        1
    }
}
