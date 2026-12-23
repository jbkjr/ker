//! Ker v1.2 Wave 1 gate: `Args` / `Env` host effects, the `ker.caps`
//! scope chain (confused deputy), process environment filtering, L5 trace
//! v2, and the atomic `net_dial` / `net_read_bytes` / `net_write_bytes`.
//!
//! - `args()` is identical on the evaluator, `ker run --native` and a built
//!   binary (empty, flag-shaped, repeated, a nested `--`); a non-UTF-8
//!   argument is `E_ARGS_NOT_UTF8` (exit 2) before `main` runs, when `main`
//!   reads `Args`.
//! - `env_var`: exact `env_vars` grants (empty denies all, wildcards are
//!   refused), a denied lookup is the same whether or not the variable is
//!   set, `E_ENV_NAME` and `E_ENV_NOT_UTF8`.
//! - `cli::with_args`, `cli::with_env`, `cli::parse_args`; `itest` may read
//!   `Args` / `Env`, `test` may not; `--shared` refuses an `Args` export.
//! - Every restricted package on the call chain must grant `env_vars`,
//!   `read_dirs` and `net_hosts` (app -> a (narrow) -> b (wide)), on both
//!   back ends; a restricted dependency's child process inherits only its
//!   granted variables.
//! - Trace v2: `Args` / `Env` recorded, files 0600, replay after the
//!   environment changed, a revoked grant fails closed, `--replay` with
//!   `--` is refused, and no denied or masked value reaches the trace.
//! - `net_dial`: a binary loopback round trip (NULs) on both back ends with
//!   an empty native heap, strict LDH names, SSRF refusals (also through
//!   IPv4-mapped and NAT64 forms) before any connect, and `*.suffix`
//!   matching proper subdomains only, checked before any DNS query.

use std::ffi::OsString;
use std::os::unix::ffi::OsStringExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

const KER: &str = env!("CARGO_BIN_EXE_ker");

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ker-v12-w1-{}-{}-{}", tag, std::process::id(), n));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p.canonicalize().unwrap())
    }

    fn write(&self, rel: &str, text: &str) -> PathBuf {
        let p = self.0.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, text).unwrap();
        p
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn both(o: &Output) -> String {
    format!("stdout:\n{}\nstderr:\n{}", text(&o.stdout), text(&o.stderr))
}

fn assert_ok(what: &str, o: &Output) {
    assert_eq!(code(o), 0, "{what} failed:\n{}", both(o));
}

fn assert_clean(what: &str, err: &str) {
    for bad in ["AddressSanitizer", "runtime error:", "LeakSanitizer", "UndefinedBehaviorSanitizer"] {
        assert!(!err.contains(bad), "{what}: sanitizer report:\n{err}");
    }
}

/// `ker <args>` in `dir` with `envs` set (sanitizers halt on a report;
/// the test resolver variables are cleared unless `envs` sets them).
fn ker_env(dir: &Path, args: &[OsString], envs: &[(&str, OsString)]) -> Output {
    let mut c = Command::new(KER);
    c.args(args)
        .current_dir(dir)
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .env("KER_MEM_LIMIT_MB", "1024")
        .env_remove("KER_TEST_RESOLVE")
        .env_remove("KER_TEST_RESOLVE_LOG")
        .env_remove("KER_TARGET_DIR");
    for (k, v) in envs {
        c.env(k, v);
    }
    c.output().unwrap()
}

fn os(args: &[&str]) -> Vec<OsString> {
    args.iter().map(OsString::from).collect()
}

fn ker_in(dir: &Path, args: &[&str]) -> Output {
    ker_env(dir, &os(args), &[])
}

/// The program's own output: native `STATS` lines removed.
fn program_output(stdout: &str) -> String {
    stdout.lines().filter(|l| !l.starts_with("STATS ")).map(|l| format!("{l}\n")).collect()
}

fn live_bytes(stdout: &str) -> i64 {
    let head = "STATS label=exit ";
    let line = stdout.lines().find(|l| l.starts_with(head)).unwrap_or_else(|| panic!("no exit STATS line in:\n{stdout}"));
    line[head.len()..].split_whitespace().filter_map(|kv| kv.split_once('=')).find(|(k, _)| *k == "live_bytes").map(|(_, v)| v.parse().unwrap()).unwrap()
}

/// `target` runs on the evaluator and natively under ASan with identical
/// output and an empty native heap at exit. Returns the output.
fn parity_env(dir: &Path, target: &str, envs: &[(&str, OsString)]) -> String {
    let e = ker_env(dir, &os(&["run", "--eval", target]), envs);
    assert_ok(&format!("ker run --eval {target}"), &e);
    let n = ker_env(dir, &os(&["run", "--native-only", "--asan", "--stats", target]), envs);
    assert_clean(target, &text(&n.stderr));
    assert_ok(&format!("ker run --native-only --asan {target}"), &n);
    let (eo, no) = (text(&e.stdout), text(&n.stdout));
    assert_eq!(eo, program_output(&no), "{target}: the evaluator and the native binary disagree\nnative stderr:\n{}", text(&n.stderr));
    assert_eq!(live_bytes(&no), 0, "{target}: native heap not empty at exit:\n{no}");
    eo
}

fn manifest(name: &str, deps: &[&str]) -> String {
    let mut s = format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n");
    for d in deps {
        s.push_str(&format!("{d} = {{ path = \"../{d}\" }}\n"));
    }
    s
}

/// The current digest of every dependency of the package in `app`.
fn dep_digests(app: &Path) -> Vec<(String, String)> {
    let o = ker_in(app, &["audit", "--json"]);
    assert_ok("ker audit --json", &o);
    let j = ker::json::Json::parse(&text(&o.stdout)).unwrap();
    let Some(ker::json::Json::Array(deps)) = j.get("dependencies") else { panic!("no dependencies:\n{}", text(&o.stdout)) };
    deps.iter().map(|d| (d.get("name").and_then(|v| v.as_str()).unwrap().to_string(), d.get("digest").and_then(|v| v.as_str()).unwrap().to_string())).collect()
}

/// Write `app/ker.caps` granting each `(dependency, body)` at its digest.
fn grant_all(app: &Path, grants: &[(&str, &str)]) {
    let _ = std::fs::remove_file(app.join("ker.caps"));
    let digests = dep_digests(app);
    let mut s = String::new();
    for (dep, body) in grants {
        let d = &digests.iter().find(|(n, _)| n == dep).unwrap_or_else(|| panic!("no dependency `{dep}` in {digests:?}")).1;
        s.push_str(&format!("[grant.{dep}]\ndigest = \"{d}\"\n{body}\n"));
    }
    std::fs::write(app.join("ker.caps"), s).unwrap();
}

// ---------------------------------------------------------------------------
// Args

const ARGS: &str = "fn main() ! {Console, Args} {\n  println(show(args()))\n}\n";

#[test]
fn args_are_identical_on_the_evaluator_native_and_a_built_binary() {
    let t = TempDir::new("args");
    t.write("args.ker", ARGS);
    t.write("plain.ker", "fn main() ! Console {\n  println(\"plain\")\n}\n");
    let cases: [(&[&str], &str); 4] = [
        (&[], "[]\n"),
        (&["", "--flag", "x", "x", "--", "y"], "[\"\", \"--flag\", \"x\", \"x\", \"--\", \"y\"]\n"),
        (&["-v", "--out=a b", "--", "--"], "[\"-v\", \"--out=a b\", \"--\", \"--\"]\n"),
        (&["--native"], "[\"--native\"]\n"),
    ];
    let b = ker_in(&t.0, &["build", "-o", "args_bin", "args.ker"]);
    assert_ok("ker build args.ker", &b);
    for (args, want) in cases {
        for backend in ["--eval", "--native-only"] {
            let mut a = os(&["run", backend, "args.ker"]);
            if !args.is_empty() {
                a.push("--".into());
                a.extend(os(args));
            }
            let o = ker_env(&t.0, &a, &[]);
            assert_ok(&format!("{backend} {args:?}"), &o);
            assert_eq!(text(&o.stdout), want, "{backend} {args:?}");
        }
        let o = Command::new(t.path("args_bin")).args(args).output().unwrap();
        assert_ok(&format!("args_bin {args:?}"), &o);
        assert_eq!(text(&o.stdout), want, "built binary {args:?}");
    }

    // A non-UTF-8 argument: exit 2 before `main`, with only its index.
    let bad = OsString::from_vec(vec![b'o', b'k', 0xff]);
    for backend in ["--eval", "--native-only"] {
        let o = ker_env(&t.0, &[OsString::from("run"), backend.into(), "args.ker".into(), "--".into(), "fine".into(), bad.clone()], &[]);
        assert_eq!(code(&o), 2, "{backend}: {}", both(&o));
        assert_eq!(text(&o.stderr).trim_end(), "error[E_ARGS_NOT_UTF8]: program argument 1 is not valid UTF-8", "{backend}");
        assert!(text(&o.stdout).is_empty(), "{backend}: main ran: {}", both(&o));
    }
    let o = Command::new(t.path("args_bin")).arg(&bad).output().unwrap();
    assert_eq!(code(&o), 2, "built binary: {}", both(&o));
    assert_eq!(text(&o.stderr).trim_end(), "error[E_ARGS_NOT_UTF8]: program argument 0 is not valid UTF-8");
    assert!(!text(&o.stderr).contains("ok"), "the argument's bytes were echoed");

    // Package mode passes them the same way.
    t.write("pkg/ker.toml", &manifest("pkg", &[]));
    t.write("pkg/src/main.ker", ARGS);
    for backend in ["--eval", "--native-only"] {
        let o = ker_in(&t.path("pkg"), &["run", backend, ".", "--", "", "-x", "--", "-x"]);
        assert_ok(backend, &o);
        assert_eq!(text(&o.stdout), "[\"\", \"-x\", \"--\", \"-x\"]\n", "package {backend}");
        let o = ker_env(&t.path("pkg"), &[OsString::from("run"), backend.into(), ".".into(), "--".into(), bad.clone()], &[]);
        assert_eq!(code(&o), 2, "package {backend}: {}", both(&o));
    }

    // A `main` that does not read `Args` ignores its arguments.
    for backend in ["--eval", "--native-only"] {
        let o = ker_env(&t.0, &[OsString::from("run"), backend.into(), "plain.ker".into(), "--".into(), bad.clone()], &[]);
        assert_ok(backend, &o);
        assert_eq!(text(&o.stdout), "plain\n");
    }
}

// ---------------------------------------------------------------------------
// Env

const ENV: &str = r#"fn nul() -> String {
  match str::from_codepoint(0) {
    Some(s) => s,
    None => "",
  }
}

fn main() ! {Console, Env} {
  println(show(env_var("KER_V12_SET")))
  println(show(env_var("KER_V12_EMPTY")))
  println(show(env_var("KER_V12_UNSET")))
  println(show(env_var("")))
  println(show(env_var("a=b")))
  println(show(str::contains(show(env_var("a" ++ nul() ++ "b")), "E_ENV_NAME")))
  println(show(env_var("KER_V12_BAD")))
  println(show(env::get("KER_V12_SET")))
}
"#;

#[test]
fn env_var_results_agree_between_back_ends() {
    let t = TempDir::new("env");
    t.write("env.ker", ENV);
    let envs = [("KER_V12_SET", OsString::from("hello world")), ("KER_V12_EMPTY", OsString::new()), ("KER_V12_BAD", OsString::from_vec(vec![b'a', 0xfe]))];
    let out = parity_env(&t.0, "env.ker", &envs);
    let name = "E_ENV_NAME: an environment variable name must be non-empty and contain no `=` or NUL";
    assert_eq!(
        out,
        format!(
            "Ok(Some(\"hello world\"))\nOk(Some(\"\"))\nOk(None)\nErr(IoError(InvalidInput, \"\", \"{name}\"))\nErr(IoError(InvalidInput, \"a=b\", \"{name}\"))\ntrue\nErr(IoError(InvalidInput, \"KER_V12_BAD\", \"E_ENV_NOT_UTF8: the value of `KER_V12_BAD` is not valid UTF-8\"))\nOk(Some(\"hello world\"))\n"
        )
    );
}

const CLI: &str = r#"use std::cli
use std::cli::{Parsed, Help, Failed}

fn spec() -> cli::CliSpec {
  cli::with_arg(cli::with_arg(cli::spec("tool", "t"), cli::flag("verbose", "v", "more")), cli::positional("input", "file", true))
}

fn summary(r: cli::CliResult) -> String {
  match r {
    Parsed(m) => "verbose={cli::has_flag(m, "verbose")} input={show(cli::value(m, "input"))}",
    Help(_) => "help",
    Failed(c, _) => c,
  }
}

fn main() ! {Console, Args, Env} {
  println(summary(cli::parse_args(spec())))
  println(summary(cli::with_args(["in.txt"], fn() { cli::parse_args(spec()) })))
  println(show(cli::with_env(["K": "v"], fn() { (env_var("K"), env_var("KER_V12_SET")) })))
  println(show(env::with_vars([:], fn() { env_var("KER_V12_SET") })))
}
"#;

#[test]
fn cli_parse_args_with_args_and_with_env() {
    let t = TempDir::new("cli");
    t.write("cli.ker", CLI);
    let envs = [("KER_V12_SET", OsString::from("live"))];
    for backend in ["--eval", "--native-only"] {
        let o = ker_env(&t.0, &os(&["run", backend, "cli.ker", "--", "-v", "x.ker"]), &envs);
        assert_ok(backend, &o);
        assert_eq!(text(&o.stdout), "verbose=true input=Some(\"x.ker\")\nverbose=false input=Some(\"in.txt\")\n(Ok(Some(\"v\")), Ok(None))\nOk(None)\n", "{backend}");
    }
}

#[test]
fn itest_may_read_args_and_env_but_test_may_not_and_shared_exports_may_not() {
    let t = TempDir::new("hermetic");
    t.write("t.ker", "test \"reads args\" {\n  let n = len(args())\n  assert n >= 0\n}\n");
    t.write("e.ker", "test \"reads env\" {\n  let ok = env_var(\"HOME\") != Ok(Some(\"\"))\n  assert ok\n}\n");
    for (f, needs) in [("t.ker", "`Args` (it reads the command-line arguments)"), ("e.ker", "`Env` (it reads environment variables)")] {
        let o = ker_in(&t.0, &["test", f]);
        assert_ne!(code(&o), 0, "{}", both(&o));
        assert!(text(&o.stderr).contains("NONHERMETIC TEST") && text(&o.stderr).contains(needs), "{}", both(&o));
        let o = ker_in(&t.0, &["check", "--json", f]);
        assert!(text(&o.stdout).contains("\"code\": \"E_NONHERMETIC_TEST\""), "{}", both(&o));
    }
    t.write("i.ker", "itest \"reads args and env\" {\n  let n = len(args())\n  assert n >= 0\n  let bad = env_var(\"\") != Ok(None)\n  assert bad\n}\n");
    let o = ker_in(&t.0, &["test", "i.ker"]);
    assert_ok("ker test i.ker", &o);

    let lib = if cfg!(target_os = "macos") { "libx.dylib" } else { "libx.so" };
    t.write("s.ker", "pub fn argc() -> Int ! Args {\n  len(args())\n}\n");
    let o = ker_in(&t.0, &["build", "--shared", "-o", lib, "s.ker"]);
    assert_ne!(code(&o), 0, "{}", both(&o));
    assert!(both(&o).contains("cannot read the host process's command-line arguments or environment"), "{}", both(&o));
    t.write("v.ker", "pub fn home() -> Bool ! Env {\n  env_var(\"HOME\") == Ok(None)\n}\n");
    let o = ker_in(&t.0, &["build", "--shared", "-o", lib, "v.ker"]);
    assert_ne!(code(&o), 0, "{}", both(&o));
    assert!(both(&o).contains("cannot read the host process's command-line arguments or environment"), "{}", both(&o));
}

const ENVLIB: &str = r#"pub fn get(name: String) -> String ! Env {
  show(env_var(name))
}
"#;

const ENV_APP: &str = r#"use envlib

fn main() ! {Console, Env} {
  println(envlib::get("KER_V12_A"))
  println(envlib::get("KER_V12_B"))
  println(envlib::get("KER_V12_C"))
  println(envlib::get("ker_v12_a"))
}
"#;

#[test]
fn env_vars_grants_are_exact_and_denials_are_indistinguishable() {
    let t = TempDir::new("envgrant");
    t.write("envlib/ker.toml", &manifest("envlib", &[]));
    t.write("envlib/src/lib.ker", ENVLIB);
    t.write("app/ker.toml", &manifest("app", &["envlib"]));
    t.write("app/src/main.ker", ENV_APP);
    let app = t.path("app");
    // KER_V12_B is set, KER_V12_C is not: both denials must read the same.
    let envs = [("KER_V12_A", OsString::from("alpha")), ("KER_V12_B", OsString::from("beta-secret"))];
    let denied = "Err(IoError(PermissionDenied, \"\", \"E_ENV_DENIED: ker.caps: dependency `envlib` may not read this environment variable\"))";

    grant_all(&app, &[("envlib", "caps = [\"Env\"]\nenv_vars = [\"KER_V12_A\"]")]);
    let out = parity_env(&app, ".", &envs);
    assert_eq!(out, format!("Ok(Some(\"alpha\"))\n{denied}\n{denied}\n{denied}\n"));
    assert!(!out.contains("beta-secret"));

    // An `Env` grant with no (or empty) `env_vars` reads nothing.
    for body in ["caps = [\"Env\"]", "caps = [\"Env\"]\nenv_vars = []"] {
        grant_all(&app, &[("envlib", body)]);
        let out = parity_env(&app, ".", &envs);
        assert_eq!(out, format!("{denied}\n{denied}\n{denied}\n{denied}\n"), "{body}");
    }

    // Wildcards, empty and malformed names, and `env_vars` without `Env`
    // are refused when the grant is read.
    for body in [
        "caps = [\"Env\"]\nenv_vars = [\"KER_*\"]",
        "caps = [\"Env\"]\nenv_vars = [\"*\"]",
        "caps = [\"Env\"]\nenv_vars = [\"\"]",
        "caps = [\"Env\"]\nenv_vars = [\"A=B\"]",
        "caps = [\"Console\"]\nenv_vars = [\"KER_V12_A\"]",
    ] {
        grant_all(&app, &[("envlib", body)]);
        let o = ker_in(&app, &["check", "."]);
        assert_ne!(code(&o), 0, "{body}: {}", both(&o));
        assert!(both(&o).contains("E_CAPS_SYNTAX"), "{body}: {}", both(&o));
    }

    // Without an `Env` grant the dependency does not check at all.
    grant_all(&app, &[("envlib", "caps = [\"Console\"]")]);
    let o = ker_in(&app, &["run", "."]);
    assert_ne!(code(&o), 0, "{}", both(&o));
}

// ---------------------------------------------------------------------------
// The scope chain (confused deputy) and process environments

const DEP_B: &str = r#"pub fn get(name: String) -> String ! Env {
  show(env_var(name))
}

pub fn read(path: String) -> String ! ReadFS {
  match read_file(path) {
    Ok(s) => "read {s}",
    Err(e) => "denied {show(e.kind())}",
  }
}

pub fn dial(host: String, port: Int) -> String ! Net {
  match net::dial(host, port, false) {
    Ok(c) => {
      net::close(c)
      "connected"
    },
    Err(e) => show(e),
  }
}
"#;

const DEP_A: &str = r#"use b

pub fn get(name: String) -> String ! Env {
  b::get(name)
}

pub fn read(path: String) -> String ! ReadFS {
  b::read(path)
}

pub fn dial(host: String, port: Int) -> String ! Net {
  b::dial(host, port)
}
"#;

const DEPUTY_APP: &str = r#"use a
use b

fn main() ! {Console, Env, ReadFS, Net} {
  println("b env shared: " ++ b::get("KER_V12_SHARED"))
  println("b env secret: " ++ b::get("KER_V12_SECRET"))
  println("a env shared: " ++ a::get("KER_V12_SHARED"))
  println("a env secret: " ++ a::get("KER_V12_SECRET"))
  println("b read secret: " ++ b::read("secret/s.txt"))
  println("a read pub: " ++ a::read("pub/p.txt"))
  println("a read secret: " ++ a::read("secret/s.txt"))
  match net::listen("127.0.0.1", 0) {
    Ok(l) => {
      let port = net::port(l)
      println("b dial: " ++ b::dial("127.0.0.1", port))
      println("a dial: " ++ a::dial("127.0.0.1", port))
      net::close_listener(l)
    },
    Err(e) => println(show(e)),
  }
}
"#;

#[test]
fn every_restricted_package_on_the_call_chain_must_grant_the_scope() {
    let t = TempDir::new("deputy");
    t.write("b/ker.toml", &manifest("b", &[]));
    t.write("b/src/lib.ker", DEP_B);
    t.write("a/ker.toml", &manifest("a", &["b"]));
    t.write("a/src/lib.ker", DEP_A);
    t.write("app/ker.toml", &manifest("app", &["a", "b"]));
    t.write("app/src/main.ker", DEPUTY_APP);
    t.write("app/pub/p.txt", "P");
    t.write("app/secret/s.txt", "S");
    let app = t.path("app");
    grant_all(
        &app,
        &[
            ("a", "caps = [\"Env\", \"ReadFS\", \"Net\"]\nenv_vars = [\"KER_V12_SHARED\"]\nread_dirs = [\"pub\"]"),
            ("b", "caps = [\"Env\", \"ReadFS\", \"Net\"]\nenv_vars = [\"KER_V12_SHARED\", \"KER_V12_SECRET\"]\nread_dirs = [\"pub\", \"secret\"]\nnet_hosts = [\"127.0.0.1\"]"),
        ],
    );
    let envs = [("KER_V12_SHARED", OsString::from("shared")), ("KER_V12_SECRET", OsString::from("s3cr3t"))];
    let out = parity_env(&app, ".", &envs);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "b env shared: Ok(Some(\"shared\"))", "{out}");
    assert_eq!(lines[1], "b env secret: Ok(Some(\"s3cr3t\"))", "{out}");
    assert_eq!(lines[2], "a env shared: Ok(Some(\"shared\"))", "{out}");
    assert_eq!(lines[3], "a env secret: Err(IoError(PermissionDenied, \"\", \"E_ENV_DENIED: ker.caps: dependency `a` may not read this environment variable\"))", "{out}");
    assert_eq!(lines[4], "b read secret: read S", "{out}");
    assert_eq!(lines[5], "a read pub: read P", "{out}");
    assert_eq!(lines[6], "a read secret: denied PermissionDenied", "{out}");
    assert_eq!(lines[7], "b dial: connected", "{out}");
    assert!(lines[8].starts_with("a dial: IoError(PermissionDenied") && lines[8].contains("E_NET_DENIED: ker.caps: dependency `a` may dial no host (not `127.0.0.1`)"), "{out}");
    assert!(!out.contains("a env secret: Ok"), "{out}");
}

/// Wave 6A (DB-1, F1): `b` is granted the secret, `a` is not. A closure or
/// constant of `b` that `a` runs (through a closure call, a std
/// higher-order function, a public or private package constant) runs
/// under `a`'s grants too: the scope follows the dynamic call chain, not
/// only the static one. The root package passing `b`'s closure around is
/// never restricted, and an effect or trap that leaves `a`'s code early
/// leaves no restriction behind.
const DYN_B: &str = r#"pub let reader = fn(p: String) { show_read(p) }

let helper = fn(p: String) { show_read(p) }

total fn show_read(p: String) -> String ! ReadFS {
  match read_file(p) {
    Ok(s) => "read {s}",
    Err(e) => "denied {show(e.kind())}",
  }
}

pub fn load(p: String) -> String ! ReadFS {
  helper(p)
}

pub fn read_allowed(p: String) -> String ! ReadFS {
  show_read(p)
}

pub fn make_reader() -> (String) -> String ! ReadFS {
  fn(p) { show_read(p) }
}

pub total fn get_env(n: String) -> String ! Env {
  show(env_var(n))
}

pub fn make_env() -> (String) -> String ! Env {
  fn(n) { get_env(n) }
}

pub total fn read_total(p: String) -> String ! ReadFS {
  show_read(p)
}
"#;

const DYN_A: &str = r#"use b

pub fn via_global(p: String) -> String ! ReadFS {
  b::reader(p)
}

pub fn via_load(p: String) -> String ! ReadFS {
  b::load(p)
}

pub total fn invoke(f: (String) -> String ! e, p: String) -> String ! e {
  f(p)
}

pub total fn invoke_all(f: (String) -> String ! e, ps: Array[String]) -> Array[String] ! e {
  map(ps, f)
}

pub fn make_closure() -> (String) -> String ! ReadFS {
  fn(p) { b::read_total(p) }
}
"#;

const DYN_APP: &str = r#"use a
use b

fn main() ! {Console, Env, ReadFS} {
  println("b direct: " ++ b::read_allowed("secret/s.txt"))
  println("a via b's constant: " ++ a::via_global("secret/s.txt"))
  println("a via b's private constant: " ++ a::via_load("secret/s.txt"))
  println("a invokes b's closure: " ++ a::invoke(b::make_reader(), "secret/s.txt"))
  println("a maps b's closure: " ++ show(a::invoke_all(b::make_reader(), ["pub/p.txt", "secret/s.txt"])))
  println("a invokes b's env closure: " ++ a::invoke(b::make_env(), "KER_V12_SECRET"))
  println("a's own closure: " ++ (a::make_closure())("secret/s.txt"))
  println("app invokes b's closure: " ++ (b::make_reader())("secret/s.txt"))
  let thrown = attempt(fn() { a::invoke(fn(p) { throw("boom {p}") }, "x") })
  println("thrown through a: " ++ show(thrown))
  println("b after the throw: " ++ b::read_allowed("secret/s.txt"))
  let trapped = isolate::run(fn() {
    a::invoke(fn(p) {
      panic("trap in a")
      p
    }, "x")
  })
  println("trapped in a: " ++ (match trapped {
    Ok(_) => "ok",
    Err(_) => "trapped",
  }))
  println("b after the trap: " ++ b::read_allowed("secret/s.txt"))
}
"#;

#[test]
fn closures_and_constants_run_under_every_restricted_caller_s_scope() {
    let t = TempDir::new("dynscope");
    t.write("b/ker.toml", &manifest("b", &[]));
    t.write("b/src/lib.ker", DYN_B);
    t.write("a/ker.toml", &manifest("a", &["b"]));
    t.write("a/src/lib.ker", DYN_A);
    t.write("app/ker.toml", &manifest("app", &["a", "b"]));
    t.write("app/src/main.ker", DYN_APP);
    t.write("app/pub/p.txt", "P");
    t.write("app/secret/s.txt", "S");
    let app = t.path("app");
    grant_all(
        &app,
        &[("a", "caps = [\"ReadFS\"]\nread_dirs = [\"pub\"]"), ("b", "caps = [\"Env\", \"ReadFS\"]\nenv_vars = [\"KER_V12_SECRET\"]\nread_dirs = [\"pub\", \"secret\"]")],
    );
    let envs = [("KER_V12_SECRET", OsString::from("s3cr3t"))];
    let out = parity_env(&app, ".", &envs);
    let want = [
        "b direct: read S",
        "a via b's constant: denied PermissionDenied",
        "a via b's private constant: denied PermissionDenied",
        "a invokes b's closure: denied PermissionDenied",
        "a maps b's closure: [\"read P\", \"denied PermissionDenied\"]",
        "a invokes b's env closure: Err(IoError(PermissionDenied, \"\", \"E_ENV_DENIED: ker.caps: dependency `a` may not read this environment variable\"))",
        "a's own closure: denied PermissionDenied",
        "app invokes b's closure: read S",
        "thrown through a: Err(\"boom x\")",
        "b after the throw: read S",
        "trapped in a: trapped",
        "b after the trap: read S",
    ];
    assert_eq!(out.lines().collect::<Vec<_>>(), want, "{out}");
    assert!(!out.contains("s3cr3t"), "{out}");
}

const SPAWNER: &str = r#"use std::process

pub fn env_of() -> String ! {process::Process} {
  match process::run(process::command("/usr/bin/printenv"), 5000) {
    Ok(o) => o.stdout,
    Err(e) => "error {e.code}: {e.message}",
  }
}
"#;

const SPAWN_APP: &str = r#"use spawner
use std::process

fn main() ! {Console, process::Process} {
  let child = spawner::env_of()
  println("dep keep: " ++ show(str::contains(child, "KER_V12_KEEP=keep")))
  println("dep drop: " ++ show(str::contains(child, "KER_V12_DROP")))
  let mine = match process::run(process::command("/usr/bin/printenv"), 5000) {
    Ok(o) => o.stdout,
    Err(e) => e.message,
  }
  println("root keep: " ++ show(str::contains(mine, "KER_V12_KEEP=keep")))
  println("root drop: " ++ show(str::contains(mine, "KER_V12_DROP=drop")))
}
"#;

#[test]
fn a_restricted_dependency_s_child_process_inherits_only_granted_variables() {
    let t = TempDir::new("spawnenv");
    t.write("spawner/ker.toml", &manifest("spawner", &[]));
    t.write("spawner/src/lib.ker", SPAWNER);
    t.write("app/ker.toml", &manifest("app", &["spawner"]));
    t.write("app/src/main.ker", SPAWN_APP);
    let app = t.path("app");
    let envs = [("KER_V12_KEEP", OsString::from("keep")), ("KER_V12_DROP", OsString::from("drop"))];
    grant_all(&app, &[("spawner", "caps = [\"Process\", \"Env\"]\nenv_vars = [\"KER_V12_KEEP\"]")]);
    let out = parity_env(&app, ".", &envs);
    assert_eq!(out, "dep keep: true\ndep drop: false\nroot keep: true\nroot drop: true\n");
    // Without an `Env` grant the child inherits nothing.
    grant_all(&app, &[("spawner", "caps = [\"Process\"]")]);
    let out = parity_env(&app, ".", &envs);
    assert_eq!(out, "dep keep: false\ndep drop: false\nroot keep: true\nroot drop: true\n");
}

// ---------------------------------------------------------------------------
// L5 trace v2

const TRACED: &str = "fn main() ! {Console, Args, Env} {\n  println(show(args()))\n  println(show(env_var(\"KER_V12_T\")))\n}\n";

/// Reads `KER_V12_T` without printing it (the console output is traced).
const TRACED_QUIET: &str = "fn main() ! {Console, Env} {\n  println(show(env_var(\"KER_V12_T\") != Ok(None)))\n}\n";

#[test]
fn traces_record_args_and_env_and_replay_them_after_the_environment_changes() {
    let t = TempDir::new("trace");
    t.write("tr.ker", TRACED);
    t.write("q.ker", TRACED_QUIET);
    let rec = ker_env(&t.0, &os(&["run", "--record", "t.ndjson", "tr.ker", "--", "a", "--b", ""]), &[("KER_V12_T", OsString::from("first"))]);
    assert_ok("record", &rec);
    let want = "[\"a\", \"--b\", \"\"]\nOk(Some(\"first\"))\n";
    assert_eq!(text(&rec.stdout), want);
    let meta = std::fs::metadata(t.path("t.ndjson")).unwrap();
    assert_eq!(meta.permissions().mode() & 0o777, 0o600, "trace file mode");
    let trace = std::fs::read_to_string(t.path("t.ndjson")).unwrap();
    assert!(trace.contains("ker-trace/v2"), "{trace}");
    assert!(trace.contains("\"effect\":\"Args\"") && trace.contains("\"effect\":\"Env\""), "{trace}");

    // Replay answers from the trace, whatever the environment says now.
    for env in [Some("second"), None] {
        let envs: Vec<(&str, OsString)> = env.map(|v| vec![("KER_V12_T", OsString::from(v))]).unwrap_or_default();
        let rep = ker_env(&t.0, &os(&["run", "--replay", "t.ndjson", "tr.ker"]), &envs);
        assert_ok("replay", &rep);
        assert_eq!(text(&rep.stdout), want);
    }
    // Program arguments come from the trace: `--replay` takes none.
    let rep = ker_in(&t.0, &["run", "--replay", "t.ndjson", "tr.ker", "--", "x"]);
    assert_eq!(code(&rep), 2, "{}", both(&rep));

    // A masked `Env` stays out of the trace and fails closed on replay.
    let rec = ker_env(&t.0, &os(&["run", "--record", "m.ndjson", "--trace-mask", "Env", "q.ker"]), &[("KER_V12_T", OsString::from("masked-v4lue"))]);
    assert_ok("record masked", &rec);
    let bytes = std::fs::read(t.path("m.ndjson")).unwrap();
    assert!(!bytes.windows(12).any(|w| w == b"masked-v4lue"), "a masked value reached the trace");
    let rep = ker_env(&t.0, &os(&["run", "--replay", "m.ndjson", "--trace-mask", "Env", "q.ker"]), &[("KER_V12_T", OsString::from("masked-v4lue"))]);
    assert_ne!(code(&rep), 0, "{}", both(&rep));
    assert!(text(&rep.stderr).contains("E_REPLAY_MASKED"), "{}", both(&rep));
    assert!(!text(&rep.stdout).contains("true"), "{}", both(&rep));
    // Unmasked, the same program records the reply itself.
    let rec = ker_env(&t.0, &os(&["run", "--record", "u.ndjson", "q.ker"]), &[("KER_V12_T", OsString::from("plain-v4lue"))]);
    assert_ok("record unmasked", &rec);
    assert!(std::fs::read_to_string(t.path("u.ndjson")).unwrap().contains("plain-v4lue"));
}

#[test]
fn a_denied_lookup_never_reaches_the_trace_and_a_revoked_grant_fails_closed_on_replay() {
    let t = TempDir::new("tracegrant");
    t.write("envlib/ker.toml", &manifest("envlib", &[]));
    t.write("envlib/src/lib.ker", ENVLIB);
    t.write("app/ker.toml", &manifest("app", &["envlib"]));
    t.write("app/src/main.ker", ENV_APP);
    let app = t.path("app");
    let envs = [("KER_V12_A", OsString::from("alpha-v4lue")), ("KER_V12_B", OsString::from("beta-s3cr3t"))];
    grant_all(&app, &[("envlib", "caps = [\"Env\"]\nenv_vars = [\"KER_V12_A\"]")]);
    let rec = ker_env(&app, &os(&["run", "--record", "../g.ndjson", "."]), &envs);
    assert_ok("record", &rec);
    assert!(text(&rec.stdout).starts_with("Ok(Some(\"alpha-v4lue\"))\n"), "{}", both(&rec));
    let bytes = std::fs::read(t.path("g.ndjson")).unwrap();
    assert!(!bytes.windows(11).any(|w| w == b"beta-s3cr3t"), "a denied value reached the trace");
    assert!(!bytes.windows(9).any(|w| w == b"KER_V12_B"), "a denied lookup was recorded");
    let rep = ker_in(&app, &["run", "--replay", "../g.ndjson", "."]);
    assert_ok("replay", &rep);
    assert_eq!(text(&rep.stdout), text(&rec.stdout));

    // Revoke the grant: the live check runs before the trace can answer.
    grant_all(&app, &[("envlib", "caps = [\"Env\"]\nenv_vars = []")]);
    let rep = ker_in(&app, &["run", "--replay", "../g.ndjson", "."]);
    assert_ne!(code(&rep), 0, "a revoked grant replayed: {}", both(&rep));
    assert!(!text(&rep.stdout).contains("alpha-v4lue"), "{}", both(&rep));
}

// ---------------------------------------------------------------------------
// net_dial

const NET_IP_AND_SSRF: &str = r#"fn dialed(r: Result[Conn, IoError]) -> String ! Net {
  match r {
    Ok(c) => {
      net::close(c)
      "connected"
    },
    Err(e) => show(e),
  }
}

fn main() ! {Console, Net} {
  match net::listen("127.0.0.1", 0) {
    Err(e) => println("listen: " ++ show(e)),
    Ok(l) => {
      let port = net::port(l)
      match net::dial("127.0.0.1", port, false) {
        Err(e) => println("dial: " ++ show(e)),
        Ok(c) => {
          match net::accept(l) {
            Err(e) => println("accept: " ++ show(e)),
            Ok(s) => {
              let data = match bytes::from_array([0, 1, 255, 0, 65, 0]) {
                Some(b) => b,
                None => bytes::from_string(""),
              }
              println(show(net::write_bytes(c, data)))
              println(show(net::read_bytes(s, 64)))
              println(show(net::write_bytes(s, bytes::from_string("pong"))))
              println(show(net::read_bytes(c, 64)))
              println(show(net::read_bytes(s, 0)))
              net::close(s)
            },
          }
          net::close(c)
        },
      }
      net::close_listener(l)
    },
  }
  println(dialed(net::dial("0x7f.1", 80, false)))
  println(dialed(net::dial("2130706433", 80, false)))
  println(dialed(net::dial("Example.com", 80, true)))
  println(dialed(net::dial("a..b", 80, true)))
  println(dialed(net::dial("-a.com", 80, true)))
  println(dialed(net::dial("169.254.169.254", 80, true)))
  println(dialed(net::dial("10.0.0.1", 80, true)))
  println(dialed(net::dial("127.0.0.1", 80, true)))
  println(dialed(net::dial("192.0.0.1", 80, true)))
  println(dialed(net::dial("198.18.0.1", 80, true)))
  println(dialed(net::dial("192.0.2.1", 80, true)))
  println(dialed(net::dial("198.51.100.1", 80, true)))
  println(dialed(net::dial("203.0.113.1", 80, true)))
  println(dialed(net::dial("::ffff:127.0.0.1", 80, true)))
  println(dialed(net::dial("[::ffff:7f00:1]", 80, true)))
  println(dialed(net::dial("64:ff9b::7f00:1", 80, true)))
  println(dialed(net::dial("64:ff9b:1::1", 80, true)))
  println(dialed(net::dial("2001:db8::1", 80, true)))
  println(dialed(net::dial("2002:101:101::1", 80, true)))
  println(dialed(net::dial("2001::1", 80, true)))
  println(dialed(net::dial("::1.1.1.1", 80, true)))
  println(dialed(net::dial("::1", 80, true)))
  println(dialed(net::dial("127.0.0.1", 0, false)))
}
"#;

const NET_DNS: &str = r#"fn dialed(r: Result[Conn, IoError]) -> String ! Net {
  match r {
    Ok(c) => {
      net::close(c)
      "connected"
    },
    Err(e) => show(e),
  }
}

fn main() ! {Console, Net} {
  match net::listen("127.0.0.1", 0) {
    Err(e) => println("listen: " ++ show(e)),
    Ok(l) => {
      let port = net::port(l)
      println(dialed(net::dial("internal.test", port, false)))
      net::close_listener(l)
    },
  }
  println(dialed(net::dial("0x7f.1", 80, false)))
  println(dialed(net::dial("internal.test", 80, true)))
  println(dialed(net::dial("nope.test", 80, true)))
}
"#;

struct CaptureStdHost {
    inner: ker::host::StdHost,
    stdout: String,
}

impl ker::host::HostEnv for CaptureStdHost {
    fn println(&mut self, s: &str) {
        self.stdout.push_str(s);
        self.stdout.push('\n');
    }
    fn print(&mut self, s: &str) {
        self.stdout.push_str(s);
    }
    fn read_line(&mut self) -> Result<String, String> {
        self.inner.read_line()
    }
    fn bench_report_stats(&mut self, label: &str, stats: &ker::host::EvalStats) {
        self.inner.bench_report_stats(label, stats);
    }
    fn read_file(&mut self, path: &str) -> Result<String, ker::host::HostIoError> {
        self.inner.read_file(path)
    }
    fn write_file(&mut self, path: &str, content: &str) -> Result<(), ker::host::HostIoError> {
        self.inner.write_file(path, content)
    }
    fn open_read_dir(&mut self, path: &str) -> Result<u64, ker::host::HostIoError> {
        self.inner.open_read_dir(path)
    }
    fn open_write_dir(&mut self, path: &str) -> Result<u64, ker::host::HostIoError> {
        self.inner.open_write_dir(path)
    }
    fn dir_read_text(&mut self, handle: u64, path: &str) -> Result<String, ker::host::HostIoError> {
        self.inner.dir_read_text(handle, path)
    }
    fn dir_list_dir(&mut self, handle: u64, path: &str) -> Result<Vec<String>, ker::host::HostIoError> {
        self.inner.dir_list_dir(handle, path)
    }
    fn dir_write_text(&mut self, handle: u64, path: &str, content: &str) -> Result<(), ker::host::HostIoError> {
        self.inner.dir_write_text(handle, path, content)
    }
    fn dir_close(&mut self, handle: u64) {
        self.inner.dir_close(handle)
    }
    fn now_ms(&mut self) -> i64 {
        self.inner.now_ms()
    }
    fn uniform(&mut self) -> f64 {
        self.inner.uniform()
    }
    fn rand_int(&mut self, lo: i64, hi: i64) -> i64 {
        self.inner.rand_int(lo, hi)
    }
    fn net(&mut self, op: &str, args: &[ker::json::Json]) -> Result<ker::json::Json, ker::host::HostIoError> {
        self.inner.net(op, args)
    }
    fn process(&mut self, req: &ker::json::Json) -> Result<ker::json::Json, ker::host::HostIoError> {
        self.inner.process(req)
    }
    fn args(&mut self) -> Vec<String> {
        self.inner.args()
    }
    fn env_var(&mut self, name: &str) -> Result<Option<String>, ker::host::HostIoError> {
        self.inner.env_var(name)
    }
    fn check_dial_scope(&mut self, spec: &str, host: &str) -> String {
        self.inner.check_dial_scope(spec, host)
    }
}

fn eval_path_with_test_resolver(
    target: &Path,
    map: Vec<(&'static str, Vec<&'static str>)>,
) -> (String, Vec<String>) {
    use std::sync::{Arc, Mutex};
    let prog = if target.is_dir() {
        let mut coord = ker::pkg::kiface::BuildCoordinator::new(&target.join("target"));
        let (wb, checked, _) = coord.check_root(target).expect("check_root");
        assert!(checked.ok(), "check failed:\n{}", checked.render());
        let policy = ker::pkg::scope::ScopePolicy::for_graph(&wb.graph).expect("scope policy");
        ker::pkg::scope::lower_confined(&checked, &policy, false, false, &[]).expect("lower")
    } else {
        let front = ker::driver::load_path(target).expect("load_path");
        let checked = ker::driver::check_with(front, ker::driver::CheckOptions::default());
        assert!(checked.ok(), "check failed:\n{}", checked.render());
        ker::lower::lower_program_with(&checked, false, false).expect("lower")
    };
    let log = Arc::new(Mutex::new(Vec::<String>::new()));
    let inner = ker::host::StdHost::new()
        .with_test_resolve_log(log.clone())
        .with_test_resolver(move |name, port| {
            for (k, ips) in &map {
                if *k == name {
                    let addrs: Vec<std::net::SocketAddr> = ips
                        .iter()
                        .map(|ip| std::net::SocketAddr::new(ip.parse().unwrap(), port))
                        .collect();
                    return Ok(addrs);
                }
            }
            Err(ker::host::HostIoError {
                kind: ker::host::IoKind::NotFound,
                message: format!("E_NET_RESOLVE: `{name}` does not resolve"),
            })
        });
    let mut host = CaptureStdHost { inner, stdout: String::new() };
    ker::eval::run_main_with(&prog, &mut host).expect("eval run_main_with");
    let queries = log.lock().unwrap().clone();
    (host.stdout, queries)
}

#[test]
fn net_dial_round_trips_bytes_and_refuses_invalid_and_non_public_hosts() {
    let t = TempDir::new("net");
    t.write("net.ker", NET_IP_AND_SSRF);
    let mut outs = Vec::new();
    for backend in ["--eval", "--native-only"] {
        let mut args = vec!["run", backend];
        if backend == "--native-only" {
            args.extend(["--asan", "--stats"]);
        }
        args.push("net.ker");
        let o = ker_env(&t.0, &os(&args), &[]);
        assert_clean(backend, &text(&o.stderr));
        assert_ok(backend, &o);
        let out = text(&o.stdout);
        if backend == "--native-only" {
            assert_eq!(live_bytes(&out), 0, "{out}");
        }
        outs.push(program_output(&out));
    }
    assert_eq!(outs[0], outs[1], "the evaluator and the native binary disagree");
    let out = &outs[0];
    let l: Vec<&str> = out.lines().collect();
    assert_eq!(l[0], "Ok(6)");
    assert_eq!(l[1], "Ok(b\"\\x00\\x01\\xff\\x00A\\x00\")");
    assert_eq!(l[2], "Ok(4)");
    assert_eq!(l[3], "Ok(b\"pong\")");
    assert_eq!(l[4], "Ok(b\"\")");
    let invalid = |h: &str| format!("IoError(InvalidInput, \"{h}\", \"E_NET_INVALID: `{h}` is not an IP literal or a lowercase DNS name\")");
    assert_eq!(l[5], invalid("0x7f.1"));
    assert_eq!(l[6], invalid("2130706433"));
    assert_eq!(l[7], invalid("Example.com"));
    assert_eq!(l[8], invalid("a..b"));
    assert_eq!(l[9], invalid("-a.com"));
    let ssrf = |h: &str, ip: &str| format!("IoError(PermissionDenied, \"{h}\", \"E_NET_DENIED: `{h}` resolves to the non-public address {ip}\")");
    assert_eq!(l[10], ssrf("169.254.169.254", "169.254.169.254"));
    assert_eq!(l[11], ssrf("10.0.0.1", "10.0.0.1"));
    assert_eq!(l[12], ssrf("127.0.0.1", "127.0.0.1"));
    assert_eq!(l[13], ssrf("192.0.0.1", "192.0.0.1"));
    assert_eq!(l[14], ssrf("198.18.0.1", "198.18.0.1"));
    assert_eq!(l[15], ssrf("192.0.2.1", "192.0.2.1"));
    assert_eq!(l[16], ssrf("198.51.100.1", "198.51.100.1"));
    assert_eq!(l[17], ssrf("203.0.113.1", "203.0.113.1"));
    assert_eq!(l[18], ssrf("::ffff:127.0.0.1", "::ffff:127.0.0.1"));
    assert_eq!(l[19], ssrf("[::ffff:7f00:1]", "::ffff:127.0.0.1"));
    assert_eq!(l[20], ssrf("64:ff9b::7f00:1", "64:ff9b::7f00:1"));
    assert_eq!(l[21], ssrf("64:ff9b:1::1", "64:ff9b:1::1"));
    assert_eq!(l[22], ssrf("2001:db8::1", "2001:db8::1"));
    assert_eq!(l[23], ssrf("2002:101:101::1", "2002:101:101::1"));
    assert_eq!(l[24], ssrf("2001::1", "2001::1"));
    assert_eq!(l[25], ssrf("::1.1.1.1", "::101:101"));
    assert_eq!(l[26], ssrf("::1", "::1"));
    assert_eq!(l[27], "IoError(InvalidInput, \"127.0.0.1\", \"E_NET_INVALID: port 0 is out of range\")");

    // In-process injected resolver (zero ambient env or filesystem side effects):
    let dns_file = t.write("net_dns.ker", NET_DNS);
    let (dns_out, queries) = eval_path_with_test_resolver(
        &dns_file,
        vec![("internal.test", vec!["127.0.0.1", "10.1.2.3"])],
    );
    assert_eq!(queries, vec!["internal.test", "internal.test", "nope.test"]);
    let dl: Vec<&str> = dns_out.lines().collect();
    assert_eq!(dl[0], "connected");
    assert_eq!(dl[1], invalid("0x7f.1"));
    assert_eq!(dl[2], ssrf("internal.test", "127.0.0.1"));
    assert_eq!(dl[3], "IoError(NotFound, \"nope.test\", \"E_NET_RESOLVE: `nope.test` does not resolve\")");
}

#[test]
fn dial_host_classification_units() {
    use ker::host::{dial_host, ip_is_public, DialHost};
    use ker::pkg::caps::host_matches;
    for bad in ["0x7f.1", "2130706433", "1.2.3.04", "Example.com", "a_b.com", "", "a..b", "-a.com", "a-.com", "a.123", "[127.0.0.1]", "::1%lo0"] {
        assert!(dial_host(bad).is_err(), "{bad:?} validated");
    }
    let long = format!("{}.com", "a".repeat(64));
    assert!(dial_host(&long).is_err());
    for good in ["a.example.com", "x1-y.io", "localhost", "127.0.0.1", "::1", "[::1]", "64:ff9b::7f00:1"] {
        assert!(dial_host(good).is_ok(), "{good:?} refused");
    }
    assert!(matches!(dial_host("a.example.com"), Ok(DialHost::Name(_))));
    let ip = |s: &str| s.parse::<std::net::IpAddr>().unwrap();
    for np in [
        "0.1.2.3", "10.0.0.1", "100.64.0.1", "100.127.255.255", "127.0.0.1",
        "169.254.169.254", "172.16.0.1", "172.31.255.255",
        "192.0.0.0", "192.0.0.1", "192.0.0.255",
        "192.0.2.0", "192.0.2.1", "192.0.2.255",
        "192.168.1.1",
        "198.18.0.0", "198.18.0.1", "198.19.255.255",
        "198.51.100.0", "198.51.100.42", "198.51.100.255",
        "203.0.113.0", "203.0.113.9", "203.0.113.255",
        "224.0.0.1", "240.0.0.1", "255.255.255.255",
        "::", "::1", "::1.1.1.1", "::127.0.0.1",
        "fc00::1", "fd12::1", "fe80::1", "ff02::1",
        "2001:db8::", "2001:db8::1", "2001:db8:ffff::1",
        "2002::1", "2002:0101:0101::1",
        "2001::1", "2001:0:4136:e378::1",
        "64:ff9b:1::", "64:ff9b:1::1", "64:ff9b:1:ffff::1",
        "::ffff:127.0.0.1", "::ffff:10.0.0.1", "::ffff:192.0.2.1", "::ffff:198.18.0.1",
        "64:ff9b::7f00:1", "64:ff9b::a9fe:a9fe", "64:ff9b::c000:201",
    ] {
        assert!(!ip_is_public(&ip(np)), "{np} is public");
    }
    for p in [
        "1.1.1.1", "93.184.216.34", "100.128.0.1", "172.32.0.1",
        "192.0.1.1", "192.0.3.1", "198.17.255.255", "198.20.0.1",
        "198.51.101.1", "203.0.114.1",
        "2606:4700::1111", "2001:4860:4860::8888", "2001:db9::1", "2003::1", "64:ff9b:2::1",
        "::ffff:1.1.1.1", "64:ff9b::101:101",
    ] {
        assert!(ip_is_public(&ip(p)), "{p} is not public");
    }
    assert!(host_matches("*.example.com", "a.example.com"));
    assert!(host_matches("*.example.com", "b.a.example.com"));
    assert!(!host_matches("*.example.com", "example.com"));
    assert!(!host_matches("*.example.com", "evilexample.com"));
    assert!(!host_matches("*.example.com", ".example.com"));
    assert!(!host_matches("example.com", "a.example.com"));
    assert!(host_matches("::1", "[::1]"));
    assert!(!host_matches("*.0.0.1", "127.0.0.1"));
}

const WILD: &str = r#"pub fn dial(host: String, port: Int) -> String ! Net {
  match net::dial(host, port, false) {
    Ok(c) => {
      net::close(c)
      "connected"
    },
    Err(e) => show(e),
  }
}
"#;

const WILD_APP: &str = r#"use wild

fn main() ! {Console, Net} {
  match net::listen("127.0.0.1", 0) {
    Ok(l) => {
      let port = net::port(l)
      println(wild::dial("a.example.com", port))
      println(wild::dial("example.com", port))
      println(wild::dial("evilexample.com", port))
      println(wild::dial("b.a.example.com", port))
      net::close_listener(l)
    },
    Err(e) => println(show(e)),
  }
}
"#;

#[test]
fn wildcard_net_hosts_match_proper_subdomains_only_before_any_dns_query() {
    let t = TempDir::new("wild");
    t.write("wild/ker.toml", &manifest("wild", &[]));
    t.write("wild/src/lib.ker", WILD);
    t.write("app/ker.toml", &manifest("app", &["wild"]));
    t.write("app/src/main.ker", WILD_APP);
    let app = t.path("app");

    // 1. In-process Rust evaluator with explicit test resolver & query log (zero env/FS hooks).
    let fake_dns = || {
        vec![
            ("a.example.com", vec!["127.0.0.1"]),
            ("b.a.example.com", vec!["127.0.0.1"]),
            ("example.com", vec!["127.0.0.1"]),
            ("evilexample.com", vec!["127.0.0.1"]),
        ]
    };

    grant_all(&app, &[("wild", "caps = [\"Net\"]\nnet_hosts = [\"*.example.com\", \"127.0.0.1\"]")]);
    let (out, queries) = eval_path_with_test_resolver(&app, fake_dns());
    let l: Vec<&str> = out.lines().collect();
    assert_eq!(l[0], "connected", "eval: {out}");
    assert!(l[1].contains("E_NET_DENIED: ker.caps: dependency `wild` may dial only `*.example.com`, `127.0.0.1` (not `example.com`)"), "eval: {out}");
    assert!(l[2].contains("E_NET_DENIED: ker.caps: dependency `wild` may dial only `*.example.com`, `127.0.0.1` (not `evilexample.com`)"), "eval: {out}");
    assert_eq!(l[3], "connected", "eval: {out}");
    assert_eq!(queries, vec!["a.example.com", "b.a.example.com"], "a denied name was looked up");

    // A name granted by pattern that resolves to a non-public address needs that address granted literally.
    grant_all(&app, &[("wild", "caps = [\"Net\"]\nnet_hosts = [\"*.example.com\"]")]);
    let (out2, queries2) = eval_path_with_test_resolver(&app, fake_dns());
    let l2: Vec<&str> = out2.lines().collect();
    assert!(l2[0].contains("E_NET_DENIED: ker.caps: dependency `wild` may not dial `a.example.com`: it resolves to the non-public address 127.0.0.1, which its grant does not list"), "{out2}");
    assert_eq!(queries2, vec!["a.example.com", "b.a.example.com"]);

    // 2. Test-only C harness compiling runtime/rt_net.c with -DKER_TEST_NET_HOOKS under ASan+UBSan
    //    to verify the exact C scope-chain & pre-DNS check invariants without polluting release builds!
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let rt_dir = repo_root.join("runtime");
    let harness_c = t.write(
        "test_rt_net_wild.c",
        r#"#include "runtime_v2.h"
#include <arpa/inet.h>
#include <assert.h>
#include <netinet/in.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

typedef struct { int port; } RunArg;

static void check_case(KtCtx *c, const char *spec_s, const char *host_s, int port, int expect_ok, const char *expect_sub) {
    KtStorage *spec = kt_str_new(c, spec_s, strlen(spec_s));
    KtStorage *host = kt_str_new(c, host_s, strlen(host_s));
    KtStorage *checked = kt_caps_check_dial(c, spec, host);
    int fd = -1;
    char msg[512];
    int32_t rc = kt_net_dial_connect(checked, (int64_t)port, 0, &fd, msg, sizeof msg);
    if (expect_ok) {
        assert(rc == KT_IO_OK && fd >= 0);
        close(fd);
    } else {
        assert(rc == KT_IO_PERMISSION_DENIED && fd < 0);
        assert(strstr(msg, expect_sub) != NULL);
    }
    kt_drop(c, &checked->h);
    kt_drop(c, &host->h);
    kt_drop(c, &spec->h);
}

static void thunk(KtCtx *c, void *arg) {
    int port = ((RunArg *)arg)->port;
    const char *spec_both = "wild\x01*.example.com\x02" "127.0.0.1";
    check_case(c, spec_both, "a.example.com", port, 1, "");
    check_case(c, spec_both, "example.com", port, 0, "E_NET_DENIED: ker.caps: dependency `wild`");
    check_case(c, spec_both, "evilexample.com", port, 0, "E_NET_DENIED: ker.caps: dependency `wild`");
    check_case(c, spec_both, "b.a.example.com", port, 1, "");

    const char *spec_wild_only = "wild\x01*.example.com";
    check_case(c, spec_wild_only, "a.example.com", port, 0, "resolves to the non-public address 127.0.0.1");
}

int main(void) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    assert(srv >= 0);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    assert(bind(srv, (struct sockaddr *)&addr, sizeof addr) == 0);
    assert(listen(srv, 8) == 0);
    socklen_t alen = sizeof addr;
    assert(getsockname(srv, (struct sockaddr *)&addr, &alen) == 0);
    int port = ntohs(addr.sin_port);

    KtCtx *ctx = kt_ctx_new();
    assert(ctx != NULL);
    RunArg ra = { port };
    assert(kt_ctx_run(ctx, thunk, &ra) == 0);
    kt_ctx_free(ctx);
    close(srv);
    puts("RT_NET_WILD_OK");
    return 0;
}
"#,
    );
    let harness_bin = t.path("test_rt_net_wild");
    let cc_bin = std::env::var("CC").ok().filter(|s| !s.trim().is_empty()).unwrap_or_else(|| "cc".into());
    let mut cc_parts = cc_bin.split_ascii_whitespace();
    let cc_exe = cc_parts.next().unwrap_or("cc");
    let comp = Command::new(cc_exe)
        .args(cc_parts)
        .args([
            "-std=c11",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DKER_TEST_NET_HOOKS",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-I",
        ])
        .arg(&rt_dir)
        .arg(&harness_c)
        .arg(rt_dir.join("rt_net.c"))
        .arg(rt_dir.join("rt_async.c"))
        .arg(rt_dir.join("rt_collections.c"))
        .arg(rt_dir.join("runtime_v2.c"))
        .arg("-lm")
        .arg("-lpthread")
        .arg("-o")
        .arg(&harness_bin)
        .output()
        .expect("compile test_rt_net_wild");
    assert!(comp.status.success(), "compile test_rt_net_wild failed:\n{}", text(&comp.stderr));

    let c_log = t.path("rt_net_wild.log");
    let run = Command::new(&harness_bin)
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("KER_TEST_RESOLVE", "a.example.com=127.0.0.1;b.a.example.com=127.0.0.1;example.com=127.0.0.1;evilexample.com=127.0.0.1")
        .env("KER_TEST_RESOLVE_LOG", &c_log)
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .expect("run test_rt_net_wild");
    assert_clean("test_rt_net_wild", &text(&run.stderr));
    assert_ok("test_rt_net_wild", &run);
    assert!(text(&run.stdout).contains("RT_NET_WILD_OK"), "{}", both(&run));
    assert_eq!(
        std::fs::read_to_string(&c_log).unwrap(),
        "a.example.com\nb.a.example.com\na.example.com\n",
        "C runtime queried a denied hostname"
    );
}

#[test]
fn release_binaries_and_ker_run_ignore_ker_test_resolve_env_hooks() {
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::Arc;

    let t = TempDir::new("no-dns-hook");
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let hits = Arc::new(AtomicUsize::new(0));
    let stop_bg = stop.clone();
    let hits_bg = hits.clone();
    let bg = std::thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            if let Ok((_s, _)) = listener.accept() {
                hits_bg.fetch_add(1, Ordering::Relaxed);
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });

    t.write(
        "probe.ker",
        &format!(
            "fn main() ! {{Console, Net}} {{\n  match net::dial(\"env-hook-blocked.invalid\", {port}, false) {{\n    Ok(c) => {{ net::close(c); println(\"CONNECTED\") }},\n    Err(e) => println(show(e)),\n  }}\n}}\n"
        ),
    );
    let bin = t.path("probe-bin");
    let built = ker_in(&t.0, &["build", "probe.ker", "--out", bin.to_str().unwrap()]);
    assert_ok("build probe", &built);

    let log_eval = t.path("eval_should_not_exist.log");
    let log_native = t.path("native_should_not_exist.log");

    let eval_out = ker_env(
        &t.0,
        &os(&["run", "--eval", "probe.ker"]),
        &[
            ("KER_TEST_RESOLVE", OsString::from("env-hook-blocked.invalid=127.0.0.1")),
            ("KER_TEST_RESOLVE_LOG", log_eval.clone().into_os_string()),
        ],
    );
    assert_ok("eval probe", &eval_out);
    assert!(
        text(&eval_out.stdout).contains("E_NET_RESOLVE"),
        "ker run --eval must ignore KER_TEST_RESOLVE:\n{}",
        both(&eval_out)
    );
    assert!(!log_eval.exists(), "ker run --eval must NOT create KER_TEST_RESOLVE_LOG file!");

    let nat_out = Command::new(&bin)
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("KER_TEST_RESOLVE", "env-hook-blocked.invalid=127.0.0.1")
        .env("KER_TEST_RESOLVE_LOG", &log_native)
        .output()
        .expect("run compiled probe-bin");
    assert_ok("native probe", &nat_out);
    assert!(
        text(&nat_out.stdout).contains("E_NET_RESOLVE"),
        "compiled Ker binary must ignore KER_TEST_RESOLVE:\n{}",
        both(&nat_out)
    );
    assert!(!log_native.exists(), "compiled Ker binary must NOT create KER_TEST_RESOLVE_LOG file!");

    stop.store(true, Ordering::Relaxed);
    let _ = bg.join();
    assert_eq!(hits.load(Ordering::Relaxed), 0, "ambient KER_TEST_RESOLVE must never redirect a dial!");
}

#[test]
fn root_callbacks_and_fns_passed_to_restricted_dep_cannot_launder_authority() {
    let t = TempDir::new("root-cb-scope");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write(
        "dep/src/lib.ker",
        r#"pub fn call_env(f: (String) -> Result[Option[String], IoError] ! e, name: String) -> String ! e {
  match f(name) {
    Ok(v) => "ok:" ++ show(v),
    Err(err) => "err:" ++ show(err),
  }
}

pub fn call_read(f: (String) -> Result[String, IoError] ! e, path: String) -> String ! e {
  match f(path) {
    Ok(s) => "ok:" ++ s,
    Err(err) => "err:" ++ show(err),
  }
}
"#,
    );
    t.write("app/ker.toml", &manifest("app", &["dep"]));
    t.write(
        "app/src/main.ker",
        r#"use dep

fn root_env(name: String) -> Result[Option[String], IoError] ! Env {
  env_var(name)
}

fn main() ! {Console, Env, ReadFS} {
  println("root env before: " ++ show(env_var("KER_ROOT_SECRET")))
  println("dep closure allowed: " ++ dep::call_env(fn(k: String) { env_var(k) }, "KER_PUBLIC_MODE"))
  println("dep closure secret: " ++ dep::call_env(fn(k: String) { env_var(k) }, "KER_ROOT_SECRET"))
  println("dep named fn secret: " ++ dep::call_env(root_env, "KER_ROOT_SECRET"))
  println("dep read pub: " ++ dep::call_read(fn(p: String) { read_file(p) }, "pub/ok.txt"))
  println("dep read secret: " ++ dep::call_read(fn(p: String) { read_file(p) }, "secret/k.txt"))
  println("root env after: " ++ show(env_var("KER_ROOT_SECRET")))
  println("root read after: " ++ show(read_file("secret/k.txt")))
}
"#,
    );
    t.write("app/pub/ok.txt", "PUB");
    t.write("app/secret/k.txt", "TOPSECRET");
    let app = t.path("app");
    grant_all(
        &app,
        &[(
            "dep",
            "caps = [\"Env\", \"ReadFS\"]\nenv_vars = [\"KER_PUBLIC_MODE\"]\nread_dirs = [\"pub\"]",
        )],
    );
    let envs = [
        ("KER_PUBLIC_MODE", OsString::from("demo")),
        ("KER_ROOT_SECRET", OsString::from("s3cr3t_val")),
    ];
    let out = parity_env(&app, ".", &envs);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 8, "{out}");
    assert_eq!(lines[0], "root env before: Ok(Some(\"s3cr3t_val\"))", "{out}");
    assert_eq!(lines[1], "dep closure allowed: ok:Some(\"demo\")", "{out}");
    assert!(lines[2].starts_with("dep closure secret: err:") && lines[2].contains("E_ENV_DENIED") && !lines[2].contains("s3cr3t_val"), "{out}");
    assert!(lines[3].starts_with("dep named fn secret: err:") && lines[3].contains("E_ENV_DENIED") && !lines[3].contains("s3cr3t_val"), "{out}");
    assert_eq!(lines[4], "dep read pub: ok:PUB", "{out}");
    assert!(lines[5].starts_with("dep read secret: err:") && lines[5].contains("PermissionDenied") && !lines[5].contains("TOPSECRET"), "{out}");
    assert_eq!(lines[6], "root env after: Ok(Some(\"s3cr3t_val\"))", "{out}");
    assert_eq!(lines[7], "root read after: Ok(\"TOPSECRET\")", "{out}");
}

#[test]
fn test_cache_invalidates_on_revoked_caps_scope_and_mem_limit() {
    // Revoking a `ker.caps` scope (`env_vars`) or changing
    // `KER_MEM_LIMIT_MB` must invalidate cached test passes.
    let t = TempDir::new("pkg-cache-caps");
    t.write("depc/ker.toml", &manifest("depc", &[]));
    t.write(
        "depc/src/lib.ker",
        "use std::env\npub fn read_my_var() -> Result[Option[String], IoError] ! Env = env::get(\"MY_VAR\")\n",
    );
    t.write("app/ker.toml", &manifest("app", &["depc"]));
    t.write(
        "app/src/lib.ker",
        r#"use depc::{read_my_var}
test "scoped_env" {
  let r = handle read_my_var() {
    env_var(k) => resume(Ok(Some("mock:" ++ k))),
  }
  match r {
    Ok(Some(v)) => assert(v == "mock:MY_VAR"),
    _ => assert(false),
  }
}

test "alloc_tensor" {
  let t: Tensor[Float, Fin[1000000]] = tensor::zeros()
  assert(tensor::len(t) == 1000000)
}
"#,
    );
    let app = t.path("app");
    grant_all(&app, &[("depc", "caps = [\"Env\"]\nenv_vars = [\"MY_VAR\"]")]);

    // 1. First run passes and populates the cache.
    let r1 = ker_in(&app, &["test", "--filter", "scoped_env", "."]);
    assert_ok("initial scoped_env run", &r1);
    assert!(text(&r1.stdout).contains("0 hit(s), 1 ran"), "{}", both(&r1));

    // 2. Second run with identical ker.caps hits the cache.
    let r2 = ker_in(&app, &["test", "--filter", "scoped_env", "."]);
    assert_ok("warm scoped_env run", &r2);
    assert!(text(&r2.stdout).contains("1 hit(s), 0 ran"), "{}", both(&r2));

    // 3. Revoke MY_VAR in ker.caps: the cached pass MUST NOT survive.
    grant_all(&app, &[("depc", "caps = [\"Env\"]\nenv_vars = []")]);
    let r3 = ker_in(&app, &["test", "--filter", "scoped_env", "."]);
    assert_eq!(code(&r3), 1, "revoked env_vars must invalidate cache and fail:\n{}", both(&r3));
    assert!(!text(&r3.stdout).contains("cached: ok"), "stale cache hit after revocation:\n{}", both(&r3));

    // 4. KER_MEM_LIMIT_MB must also be part of the cache key.
    let m1 = ker_env(&app, &os(&["test", "--filter", "alloc_tensor", "."]), &[("KER_MEM_LIMIT_MB", OsString::from("1024"))]);
    assert_ok("alloc_tensor with 1024 MB", &m1);
    let m2 = ker_env(&app, &os(&["test", "--filter", "alloc_tensor", "."]), &[("KER_MEM_LIMIT_MB", OsString::from("1"))]);
    assert_eq!(code(&m2), 1, "1 MB memory limit must invalidate cached pass and fail:\n{}", both(&m2));
    assert!(!text(&m2.stdout).contains("cached: ok"), "stale cache hit under tighter KER_MEM_LIMIT_MB:\n{}", both(&m2));
}
