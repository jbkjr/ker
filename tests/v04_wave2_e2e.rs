//! Ker v0.4 Wave 4-2 end-to-end gate (PLAN_V1.md §2.4 and §5 `v0.4` row).
//!
//! 1. Cross-package native separate compilation: pkg A compiles once into
//!    `pkg_a.kiface` + `pkg_a.o`; pkg B (`Tail` `State`) and pkg C (`Many`
//!    `enumerate`) link against it under ASan with `live_bytes=0` and zero
//!    rebuilds of pkg A; warm == clean on private edits.
//! 2. The `ker` CLI: `new`/`init` → `check` → `test` (hermetic cache,
//!    `itest` never cached) → `build` → `run`, `doc`, `lsp`, `check --perf`,
//!    `repl`, and JSON protocol v2.

mod common;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use common::BuiltCommandExt;

use ker::native::NativeOptions;
use ker::pkg::kiface::{BuildCoordinator, BuildOutcome};

// ---------------------------------------------------------------------------
// Fixtures

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A scratch directory removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(0);
        let p = std::env::temp_dir().join(format!("ker-v04w2-{}-{}-{}-{}", tag, std::process::id(), n, nanos));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p.canonicalize().unwrap())
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn join(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write(root: &Path, rel: &str, text: &str) {
    let p = root.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, text).unwrap();
}

fn edit(path: &Path, from: &str, to: &str) {
    let text = std::fs::read_to_string(path).unwrap();
    assert!(text.contains(from), "{} does not contain {:?}", path.display(), from);
    std::fs::write(path, text.replacen(from, to, 1)).unwrap();
}

fn manifest(name: &str, deps: &[(&str, &str)]) -> String {
    let mut s = format!("[package]\nname = \"{}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n", name);
    for (d, path) in deps {
        s.push_str(&format!("{} = {{ path = \"{}\" }}\n", d, path));
    }
    s
}

fn ker_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ker"))
}

/// Run `ker` with `args` in `cwd`; returns (exit code, stdout, stderr).
fn ker(cwd: &Path, args: &[&str]) -> (i32, String, String) {
    ker_stdin(cwd, args, None)
}

fn ker_stdin(cwd: &Path, args: &[&str], stdin: Option<&[u8]>) -> (i32, String, String) {
    let mut cmd = Command::new(ker_bin());
    cmd.args(args).current_dir(cwd).stdin(if stdin.is_some() { Stdio::piped() } else { Stdio::null() }).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn ker");
    if let Some(input) = stdin {
        let mut si = child.stdin.take().unwrap();
        si.write_all(input).unwrap();
        drop(si);
    }
    let out = child.wait_with_output().expect("wait ker");
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).to_string(), String::from_utf8_lossy(&out.stderr).to_string())
}

fn run_binary(path: &Path) -> (i32, String, String) {
    let out = Command::new(path).output_built().expect("run native binary");
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).to_string(), String::from_utf8_lossy(&out.stderr).to_string())
}

fn stat(stdout: &str, key: &str) -> u64 {
    let line = stdout.lines().find(|l| l.starts_with("STATS ")).unwrap_or_else(|| panic!("no STATS line in {:?}", stdout));
    line.split_whitespace()
        .find_map(|kv| kv.strip_prefix(&format!("{}=", key)))
        .unwrap_or_else(|| panic!("no {} in {:?}", key, line))
        .parse()
        .unwrap()
}

fn program_output(stdout: &str) -> String {
    stdout.lines().filter(|l| !l.starts_with("STATS ")).map(|l| format!("{}\n", l)).collect()
}

fn mtime(p: &Path) -> std::time::SystemTime {
    std::fs::metadata(p).unwrap().modified().unwrap()
}

// ---------------------------------------------------------------------------
// 1. Cross-package native separate compilation

/// Package A, module `pkg_a`: generic, effect-polymorphic entries
/// (specialized in clients from the `.kiface` templates) and monomorphic
/// helpers (linked from `pkg_a.o`).
const A_LIB: &str = r#"/// Package A: helpers shared by B and C.
pub total fn map_pair(f: (a) -> b ! e, p: (a, a)) -> (b, b) ! e {
  let (x, y) = p
  (f(x), f(y))
}

/// A monomorphic helper: compiled once into pkg_a.o.
pub total fn scale(n: Int) -> Int {
  n * factor()
}

total fn factor() -> Int { 3 }

/// A generic whose body calls a private helper.
pub fn apply_offset(f: (Int) -> a ! e, n: Int) -> a ! e {
  f(offset(n))
}

fn offset(n: Int) -> Int { n + 1 }
"#;

/// Package A, module `pkg_a::list`.
const A_LIST: &str = r#"pub type Seq[a] = SNil | SCons(a, Seq[a])

pub total fn map(xs: Seq[a], f: (a) -> b ! e) -> Seq[b] ! e {
  match xs {
    SNil => SNil,
    SCons(x, rest) => SCons(f(x), map(rest, f)),
  }
}

pub total fn from_pair(p: (a, a)) -> Seq[a] {
  let (x, y) = p
  SCons(x, SCons(y, SNil))
}

pub total fn sum(xs: Seq[Int]) -> Int {
  match xs {
    SNil => 0,
    SCons(x, rest) => x + sum(rest),
  }
}
"#;

/// Package B: `map_pair` under a tail-resumptive `State` handler.
const B_MAIN: &str = r#"use pkg_a

effect State {
  get() -> Int
  put(n: Int) -> Unit
}

fn main() ! Console {
  let r = handle pkg_a::map_pair(fn(x) { let s = get(); put(s + x); s + x }, (1, 2)) state n = 10 {
    return(v) => v,
    get() => resume(n),
    put(m) => { n = m; resume() },
  }
  println("{r}")
  println("scale={pkg_a::scale(7)}")
  println("offset={pkg_a::apply_offset(fn(k) { k * 2 }, 4)}")
}
"#;

/// Package C: `map_pair` and `list::map` under a multi-shot `enumerate`.
const C_MAIN: &str = r#"use pkg_a
use pkg_a::list

effect Choose {
  multi choose() -> Bool
}

fn enumerate(body: () -> Int ! {Choose}) -> Array[Int] {
  handle body() {
    return(x) => [x],
    choose() => resume(true) ++ resume(false),
  }
}

fn main() ! Console {
  let rs = enumerate(fn() {
    let p = pkg_a::map_pair(fn(x) { if choose() { x } else { x * 10 } }, (1, 2))
    let xs = list::map(list::from_pair(p), fn(y) { y + pkg_a::scale(1) })
    list::sum(xs)
  })
  println(show(rs))
  println("offset={pkg_a::apply_offset(fn(k) { k }, 1)}")
}
"#;

fn native_workspace(tag: &str) -> TempDir {
    let dir = TempDir::new(tag);
    let root = dir.path();
    write(root, "pkg_a/ker.toml", &manifest("pkg_a", &[]));
    write(root, "pkg_a/src/lib.ker", A_LIB);
    write(root, "pkg_a/src/list.ker", A_LIST);
    write(root, "pkg_b/ker.toml", &manifest("pkg_b", &[("pkg_a", "../pkg_a")]));
    write(root, "pkg_b/src/main.ker", B_MAIN);
    write(root, "pkg_c/ker.toml", &manifest("pkg_c", &[("pkg_a", "../pkg_a")]));
    write(root, "pkg_c/src/main.ker", C_MAIN);
    dir
}

fn asan_stats(out: PathBuf) -> NativeOptions {
    NativeOptions { output: out, opt_level: 1, sanitize: true, stats: true, ..NativeOptions::default() }
}

const B_EXPECTED: &str = "(11, 13)\nscale=21\noffset=10\n";
const C_EXPECTED: &str = "[9, 27, 18, 36]\noffset=2\n";

#[test]
fn cross_package_native_separate_compilation_hard_gate() {
    let ws = native_workspace("native");
    let target = ws.join("target");
    let mut co = BuildCoordinator::new(&target);

    // pkg B: pkg A compiles once (.kiface + .o); B links against pkg_a.o.
    let nb = co.build_native(&ws.join("pkg_b"), &asan_stats(ws.join("bin/pkg_b"))).unwrap();
    assert_eq!(nb.workspace.get("pkg_a").unwrap().outcome, BuildOutcome::Rebuilt);
    let a_obj = co.object_path("pkg_a", &nb.profile);
    let a_kiface = co.kiface_path("pkg_a");
    assert!(a_obj.is_file() && a_kiface.is_file());
    let a_obj_entry = nb.objects.iter().find(|o| o.name == "pkg_a").unwrap();
    assert!(a_obj_entry.compiled);
    let provided: Vec<&str> = a_obj_entry.manifest.symbols.iter().map(|s| s.origin.as_str()).collect();
    assert!(provided.contains(&"pkg_a::scale") && provided.contains(&"pkg_a::factor"), "pkg_a.o exports its monomorphic code: {:?}", provided);
    assert!(!provided.contains(&"pkg_a::map_pair") && !provided.contains(&"pkg_a::list::map"), "generics are specialized in clients: {:?}", provided);
    let b = nb.binary.as_ref().unwrap();
    assert!(b.imported.contains(&"pkg_a::scale".to_string()), "B calls pkg A's compiled scale: {:?}", b.imported);
    let (code, stdout, stderr) = run_binary(&b.binary_path);
    assert_eq!(code, 0, "{}", stderr);
    assert_eq!(program_output(&stdout), B_EXPECTED);
    assert_eq!(stat(&stdout, "continuation_allocs"), 0, "Tail State: zero continuation allocations");
    assert_eq!(stat(&stdout, "live_bytes"), 0, "no leaks under ASan");
    let (a_obj_t, a_kiface_t) = (mtime(&a_obj), mtime(&a_kiface));
    assert_eq!((co.rebuild_count("pkg_a"), co.object_build_count("pkg_a")), (1, 1));

    // pkg C: a distinct consumer under a Many handler; 0 rebuilds of pkg A.
    let nc = co.build_native(&ws.join("pkg_c"), &asan_stats(ws.join("bin/pkg_c"))).unwrap();
    assert_eq!(nc.workspace.get("pkg_a").unwrap().outcome, BuildOutcome::Fresh);
    assert!(!nc.objects.iter().find(|o| o.name == "pkg_a").unwrap().compiled);
    let c = nc.binary.as_ref().unwrap();
    assert!(c.imported.contains(&"pkg_a::scale".to_string()), "{:?}", c.imported);
    let (code, stdout, stderr) = run_binary(&c.binary_path);
    assert_eq!(code, 0, "{}", stderr);
    assert_eq!(program_output(&stdout), C_EXPECTED);
    assert_eq!(stat(&stdout, "live_bytes"), 0, "balanced RC under Many");
    assert_eq!(stat(&stdout, "allocs"), stat(&stdout, "frees"), "every allocation freed");
    assert_eq!((co.rebuild_count("pkg_a"), co.object_build_count("pkg_a")), (1, 1), "0 rebuild of pkg A for C");
    assert_eq!((mtime(&a_obj), mtime(&a_kiface)), (a_obj_t, a_kiface_t), "pkg A's .o and .kiface untouched");
    // A second coordinator (a fresh `ker` process) reuses them too.
    let mut co2 = BuildCoordinator::new(&target);
    co2.build_native(&ws.join("pkg_b"), &asan_stats(ws.join("bin/pkg_b2"))).unwrap();
    assert_eq!((co2.rebuild_count("pkg_a"), co2.object_build_count("pkg_a")), (0, 0));
    assert_eq!(co.persisted_build_count("pkg_a"), 1);

    // Warm == clean (1): a private non-generic body edit in A. A's ABI
    // hash is unchanged, B stays warm (no client re-typecheck of its
    // specializations), pkg_a.o is recompiled and B only relinks.
    let abi_before = co2.build_workspace(&ws.join("pkg_b")).unwrap().get("pkg_a").unwrap().kiface.abi_iface_hash.clone();
    edit(&ws.join("pkg_a/src/lib.ker"), "total fn factor() -> Int { 3 }", "total fn factor() -> Int { 5 }");
    let warm_b = co.build_native(&ws.join("pkg_b"), &asan_stats(ws.join("bin/pkg_b"))).unwrap();
    assert_eq!(warm_b.workspace.get("pkg_a").unwrap().outcome, BuildOutcome::Rebuilt);
    assert_eq!(warm_b.workspace.get("pkg_b").unwrap().outcome, BuildOutcome::Warm);
    assert_eq!(warm_b.workspace.get("pkg_a").unwrap().kiface.abi_iface_hash, abi_before, "private body edit keeps A's ABI hash");
    assert!(warm_b.objects.iter().find(|o| o.name == "pkg_a").unwrap().compiled);
    assert!(warm_b.binary.as_ref().unwrap().client_object_reused, "B relinks only");
    let (_, warm_out, _) = run_binary(&warm_b.binary.as_ref().unwrap().binary_path);
    assert_eq!(program_output(&warm_out), "(11, 13)\nscale=35\noffset=10\n");
    assert_eq!(stat(&warm_out, "live_bytes"), 0);

    // Warm == clean (2): a private helper called by an exported generic
    // changes A's specialized-generic (Tier 3) hash and rebuilds the
    // specialized clients.
    let (b_before, c_before) = (co.rebuild_count("pkg_b"), co.rebuild_count("pkg_c"));
    edit(&ws.join("pkg_a/src/lib.ker"), "fn offset(n: Int) -> Int { n + 1 }", "fn offset(n: Int) -> Int { n + 100 }");
    let wb2 = co.build_native(&ws.join("pkg_b"), &asan_stats(ws.join("bin/pkg_b"))).unwrap();
    assert_eq!(wb2.workspace.get("pkg_b").unwrap().outcome, BuildOutcome::Rebuilt);
    let wc2 = co.build_native(&ws.join("pkg_c"), &asan_stats(ws.join("bin/pkg_c"))).unwrap();
    assert_eq!(wc2.workspace.get("pkg_a").unwrap().outcome, BuildOutcome::Fresh);
    assert_eq!(wc2.workspace.get("pkg_c").unwrap().outcome, BuildOutcome::Rebuilt);
    assert_eq!((co.rebuild_count("pkg_b"), co.rebuild_count("pkg_c")), (b_before + 1, c_before + 1));
    let (_, warm_b_out, _) = run_binary(&wb2.binary.as_ref().unwrap().binary_path);
    let (_, warm_c_out, _) = run_binary(&wc2.binary.as_ref().unwrap().binary_path);

    // A clean build in a fresh target directory gives the same outputs.
    let mut clean = BuildCoordinator::new(&ws.join("clean-target"));
    let cb = clean.build_native(&ws.join("pkg_b"), &asan_stats(ws.join("bin/clean_b"))).unwrap();
    let cc = clean.build_native(&ws.join("pkg_c"), &asan_stats(ws.join("bin/clean_c"))).unwrap();
    let (_, clean_b_out, _) = run_binary(&cb.binary.as_ref().unwrap().binary_path);
    let (_, clean_c_out, _) = run_binary(&cc.binary.as_ref().unwrap().binary_path);
    assert_eq!(program_output(&warm_b_out), program_output(&clean_b_out), "warm == clean (B)");
    assert_eq!(program_output(&warm_c_out), program_output(&clean_c_out), "warm == clean (C)");
    assert_eq!(program_output(&clean_b_out), "(11, 13)\nscale=35\noffset=208\n");
    assert_eq!(program_output(&clean_c_out), "[13, 31, 22, 40]\noffset=101\n");
    assert_eq!(stat(&clean_c_out, "live_bytes"), 0);
}

// ---------------------------------------------------------------------------
// 2. The `ker` CLI on packages

use ker::json::Json;

fn json_of(stdout: &str) -> Json {
    Json::parse(stdout).unwrap_or_else(|e| panic!("not JSON ({}): {}", e, stdout))
}

fn int_at(j: &Json, path: &[&str]) -> i64 {
    let mut cur = j;
    for k in path {
        cur = cur.get(k).unwrap_or_else(|| panic!("no `{}` in {}", k, j.to_compact()));
    }
    cur.as_i64().unwrap_or_else(|| panic!("`{}` is not an integer in {}", path.join("."), j.to_compact()))
}

fn assert_protocol_v2(j: &Json, what: &str) {
    assert_eq!(j.get("protocol").and_then(Json::as_i64), Some(2), "{} lacks protocol 2: {}", what, j.to_compact());
    assert!(j.get("schema_version").and_then(Json::as_i64).is_some(), "{} lacks schema_version", what);
    assert!(j.get("tool").and_then(Json::as_str).is_some(), "{} lacks tool", what);
}

const EXTRA_TESTS: &str = r#"
total fn port(s: String) -> Int {
  if s == "http" { 80 } else { 443 }
}

test "ports are positive" {
  assert(port("http") > 0)
}

itest "live configuration" {
  assert(port("https") == 443)
}
"#;

#[test]
fn cli_package_lifecycle_new_check_test_cache_build_run() {
    let dir = TempDir::new("cli-life");
    let (code, out, err) = ker(dir.path(), &["new", "demo"]);
    assert_eq!(code, 0, "{out}{err}");
    assert!(out.contains("created binary package `demo`"), "{out}");
    let demo = dir.join("demo");
    for f in ["ker.toml", "ker.caps", "src/main.ker"] {
        assert!(demo.join(f).is_file(), "ker new wrote {f}");
    }
    // `ker new` refuses an existing non-empty directory.
    let (code, _, err) = ker(dir.path(), &["new", "demo"]);
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("E_SCAFFOLD_EXISTS"), "{err}");

    let main = demo.join("src/main.ker");
    let text = std::fs::read_to_string(&main).unwrap();
    std::fs::write(&main, format!("{text}{EXTRA_TESTS}")).unwrap();

    // check (no path: the current directory's ker.toml)
    let (code, out, err) = ker(&demo, &["check"]);
    assert_eq!(code, 0, "{out}{err}");
    assert!(out.contains("ok: no errors"), "{out}");

    // test: first run fills the cache; the itest always runs.
    let (code, out, err) = ker(&demo, &["test"]);
    assert_eq!(code, 0, "{out}{err}");
    assert!(out.contains("cache: 0 hit(s), 3 ran, 1 itest (never cached)"), "{out}");
    let (code, out, _) = ker(&demo, &["test"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("cache: 2 hit(s), 1 ran, 1 itest (never cached)"), "second run reports cache hits: {out}");
    assert!(out.contains("ok    test \"ports are positive\" (cached"), "{out}");
    assert!(out.contains("ok    test \"live configuration\"\n"), "the itest ran again: {out}");
    assert!(!out.contains("\"live configuration\" (cached"), "{out}");
    assert!(out.contains("result: 3 passed (2 cached), 0 failed"), "{out}");

    // --no-cache runs everything; --json carries the cache report.
    let (code, out, _) = ker(&demo, &["test", "--no-cache"]);
    assert_eq!(code, 0);
    assert!(out.contains("cache: disabled (--no-cache), 3 ran"), "{out}");
    let (code, out, _) = ker(&demo, &["test", "--json"]);
    assert_eq!(code, 0);
    let j = json_of(&out);
    assert_protocol_v2(&j, "ker test --json");
    assert_eq!(int_at(&j, &["cache", "hits"]), 2);
    assert_eq!(int_at(&j, &["cache", "itest_never_cached"]), 1);
    assert_eq!(int_at(&j, &["passed"]), 3);
    assert_eq!(j.get("cache").and_then(|c| c.get("key_fields")).and_then(Json::as_array).map(|a| a.len()), Some(14));

    // Editing what one test depends on invalidates exactly that test.
    edit(&main, "\"hello from \" ++ who", "\"hello from \" ++ who ++ \"\"");
    let (code, out, _) = ker(&demo, &["test"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("cache: 1 hit(s), 2 ran, 1 itest (never cached)"), "{out}");

    // A failing test is reported and never cached.
    std::fs::write(demo.join("src/main.ker"), std::fs::read_to_string(&main).unwrap() + "\ntest \"broken\" {\n  assert(port(\"http\") == 1)\n}\n").unwrap();
    for _ in 0..2 {
        let (code, out, _) = ker(&demo, &["test"]);
        assert_eq!(code, 1, "{out}");
        assert!(out.contains("FAIL  test \"broken\""), "{out}");
    }
    edit(&main, "assert(port(\"http\") == 1)", "assert(port(\"http\") == 80)");

    // build → target/bin/demo; run on the evaluator and natively.
    let (code, out, err) = ker(&demo, &["build"]);
    assert_eq!(code, 0, "{out}{err}");
    let bin = demo.join("target/bin/demo");
    assert!(bin.is_file(), "{out}");
    let (code, bout, _) = run_binary(&bin);
    assert_eq!((code, bout.as_str()), (0, "hello from demo\n"));
    let (code, out, err) = ker(&demo, &["run"]);
    assert_eq!((code, out.as_str()), (0, "hello from demo\n"), "{err}");
    let (code, out, err) = ker(dir.path(), &["run", "--native", "demo"]);
    assert_eq!((code, out.as_str()), (0, "hello from demo\n"), "{err}");
    let (code, out, _) = ker(&demo, &["build", "--json"]);
    assert_eq!(code, 0, "{out}");
    let j = json_of(&out);
    assert_protocol_v2(&j, "ker build --json");
    assert_eq!(j.get("ok").and_then(Json::as_bool), Some(true));
    assert!(j.get("binary").and_then(Json::as_str).is_some_and(|b| b.ends_with("target/bin/demo")));

    // init --lib in an existing directory; commands take the directory.
    let lib = dir.join("tools");
    std::fs::create_dir_all(&lib).unwrap();
    let (code, out, err) = ker(&lib, &["init", "--lib"]);
    assert_eq!(code, 0, "{out}{err}");
    assert!(out.contains("created library package `tools`"), "{out}");
    assert!(lib.join("src/lib.ker").is_file());
    let (code, out, err) = ker(dir.path(), &["check", "tools"]);
    assert_eq!(code, 0, "{out}{err}");
    let (code, out, err) = ker(dir.path(), &["test", "tools"]);
    assert_eq!(code, 0, "{out}{err}");
    let (code, _, err) = ker(&lib, &["init"]);
    assert_eq!(code, 1, "init never overwrites: {err}");

    // A directory without ker.toml is a clear usage error.
    std::fs::create_dir_all(dir.join("plain")).unwrap();
    let (code, _, err) = ker(dir.path(), &["check", "plain"]);
    assert_eq!(code, 2);
    assert!(err.contains("without a ker.toml"), "{err}");
}

const APP_MAIN: &str = r#"use mathlib

fn main() ! Console {
  println("triple={mathlib::triple(7)}")
  println("twice={mathlib::twice(fn(x) { x + 1 }, 1)}")
}
"#;

const MATHLIB: &str = r#"/// Triples a number.
pub total fn triple(n: Int) -> Int {
  n * 3
}

/// Applies `f` twice.
pub fn twice(f: (a) -> a ! e, x: a) -> a ! e {
  f(f(x))
}

test "triple" {
  assert(triple(2) == 6)
}
"#;

#[test]
fn cli_package_tools_on_a_dependency_workspace_speak_json_v2() {
    let dir = TempDir::new("cli-ws");
    let root = dir.path();
    write(root, "mathlib/ker.toml", &manifest("mathlib", &[]));
    write(root, "mathlib/src/lib.ker", MATHLIB);
    write(root, "app/ker.toml", &manifest("app", &[("mathlib", "../mathlib")]));
    write(root, "app/src/main.ker", APP_MAIN);

    let (code, out, err) = ker(root, &["run", "app"]);
    assert_eq!((code, out.as_str()), (0, "triple=21\ntwice=3\n"), "{err}");
    let (code, out, err) = ker(root, &["check", "--json", "app"]);
    assert_eq!(code, 0, "{err}");
    assert_protocol_v2(&json_of(&out), "check --json");

    // build: mathlib compiles once into an object; a second build reuses it.
    let (code, out, err) = ker(root, &["build", "--json", "app"]);
    assert_eq!(code, 0, "{out}{err}");
    let j = json_of(&out);
    assert_eq!(int_at(&j, &["objects_compiled"]), 1, "{out}");
    let linked = j.get("linked_symbols").and_then(Json::as_array).unwrap();
    assert!(linked.iter().any(|s| s.as_str() == Some("mathlib::triple")), "{out}");
    let (code, out, _) = ker(root, &["build", "--json", "app"]);
    assert_eq!(code, 0);
    assert_eq!(int_at(&json_of(&out), &["objects_compiled"]), 0, "warm build reuses mathlib.o: {out}");
    let (code, bout, _) = run_binary(&root.join("app/target/bin/app"));
    assert_eq!((code, bout.as_str()), (0, "triple=21\ntwice=3\n"));

    for (args, what) in [
        (vec!["hash", "--json", "mathlib"], "hash"),
        (vec!["graph", "--json", "app"], "graph"),
        (vec!["iface", "--json", "mathlib"], "iface"),
        (vec!["audit", "--json", "app"], "audit"),
        (vec!["query", "--json", "(Int) -> Int", "mathlib"], "query"),
        (vec!["test", "--json", "mathlib"], "test"),
    ] {
        let (code, out, err) = ker(root, &args);
        assert_eq!(code, 0, "{what}: {out}{err}");
        assert_protocol_v2(&json_of(&out), what);
    }
    let (_, out, _) = ker(root, &["graph", "--json", "app"]);
    let order: Vec<String> = json_of(&out).get("build_order").and_then(Json::as_array).unwrap().iter().filter_map(|s| s.as_str().map(str::to_string)).collect();
    assert_eq!(order, ["mathlib", "app"]);
    let (_, out, _) = ker(root, &["hash", "--json", "mathlib"]);
    let hashes = json_of(&out);
    let defs = hashes.get("hashes").and_then(|h| h.get("defs").or_else(|| h.get("definitions"))).and_then(Json::as_array).unwrap_or_else(|| panic!("{out}"));
    assert!(!defs.is_empty());
    let (_, out, _) = ker(root, &["iface", "mathlib"]);
    assert!(out.contains("triple(n: Int) -> Int"), "{out}");
}

#[test]
fn cli_json_v2_on_single_files() {
    let dir = TempDir::new("cli-json");
    write(dir.path(), "p.ker", "/// Adds one.\nfn inc(n: Int) -> Int { n + 1 }\n\ntest \"inc\" {\n  assert(inc(1) == 2)\n}\n\nfn main() ! Console {\n  println(show(inc(1)))\n}\n");
    for args in [
        vec!["check", "--json", "p.ker"],
        vec!["test", "--json", "p.ker"],
        vec!["audit", "--json", "p.ker"],
        vec!["iface", "--json", "p.ker"],
        vec!["query", "--json", "(Int) -> Int", "p.ker"],
        vec!["hash", "--json", "p.ker"],
        vec!["graph", "--json", "p.ker"],
    ] {
        let (code, out, err) = ker(dir.path(), &args);
        assert_eq!(code, 0, "{args:?}: {out}{err}");
        assert_protocol_v2(&json_of(&out), &args.join(" "));
    }
    // Unreadable files still produce a protocol-2 document.
    let (code, out, _) = ker(dir.path(), &["iface", "--json", "missing.ker"]);
    assert_eq!(code, 2);
    let j = json_of(&out);
    assert_protocol_v2(&j, "E_IO");
    assert_eq!(j.get("code").and_then(Json::as_str), Some("E_IO"));
    // Single-file test output is unchanged (no cache line).
    let (code, out, _) = ker(dir.path(), &["test", "p.ker"]);
    assert_eq!(code, 0);
    assert!(!out.contains("cache:"), "{out}");
}

// ---------------------------------------------------------------------------
// 3. ker check --perf

const PERF_POSITIVE: &str = r#"type List[a] = Nil | Cons(a, List[a])

fn keep(a: List[Int], b: List[Int]) -> List[Int] { b }

fn bump(xs: List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => Cons(h + 1, keep(xs, t)),
  }
}

fn sum(xs: List[Int]) -> Int {
  match xs {
    Nil => 0,
    Cons(h, t) => h + sum(t),
  }
}

fn fill(n: Int) -> Array[Int] {
  var xs = [0, 0, 0]
  var seen = 0
  for i in range(0, n) {
    let snapshot = xs
    xs[0] = i
    // rc2 (Fable F-H10): `snapshot` must still be alive after the update
    // for it to copy; a dead alias is not reported.
    seen += snapshot[1]
  }
  xs[1] = seen
  xs
}

effect Ask {
  ctl ask() -> Int
}

fn twice() -> Int ! {Ask} { ask() + ask() }

fn main() ! {Console} {
  let r = handle twice() {
    return(v) => v,
    ask() => resume(1) + 1,
  }
  println(show(r))
  println(show(sum(bump(Cons(1, Cons(2, Nil))))))
  println(show(fill(2)[0]))
}
"#;

const PERF_NEGATIVE: &str = r#"use std::list::{List, Cons, Nil}

@fbip(0)
fn reverse(xs: List[Int], acc: List[Int]) -> List[Int] {
  match xs {
    Nil => acc,
    Cons(h, t) => reverse(t, Cons(h, acc)),
  }
}

fn inc_all(xs: List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => Cons(h + 1, inc_all(t)),
  }
}

fn count(n: Int, acc: Int) -> Int {
  if n == 0 { acc } else { count(n - 1, acc + n) }
}

fn fill(n: Int) -> Array[Int] {
  var xs = [0, 0, 0]
  for i in range(0, n) {
    xs[0] = i
  }
  xs
}

effect Counter {
  get() -> Int
  put(n: Int) -> Unit
}

fn tick() -> Int ! {Counter} {
  put(get() + 1)
  get()
}

fn main() ! {Console} {
  let r = handle tick() state n = 10 {
    return(v) => v,
    get() => resume(n),
    put(m) => { n = m; resume() },
  }
  println(show(r))
  println(show(reverse(inc_all(Cons(1, Cons(2, Nil))), Nil)))
  println(show(count(10, 0)))
  println(show(fill(2)[0]))
}
"#;

/// (line, col) of the first occurrence of `needle` on the line containing `anchor`.
fn line_col(src: &str, anchor: &str, needle: &str) -> (i64, i64) {
    for (i, line) in src.lines().enumerate() {
        if line.contains(anchor) {
            let col = line.find(needle).unwrap_or_else(|| panic!("{needle} not on line {line}"));
            return (i as i64 + 1, col as i64 + 1);
        }
    }
    panic!("no line containing {anchor}");
}

#[test]
fn check_perf_reports_exact_spans_and_is_non_fatal() {
    let dir = TempDir::new("perf");
    write(dir.path(), "pos.ker", PERF_POSITIVE);
    write(dir.path(), "neg.ker", PERF_NEGATIVE);

    let (code, out, err) = ker(dir.path(), &["check", "--perf", "pos.ker"]);
    assert_eq!(code, 0, "advisories are non-fatal: {out}{err}");
    for code in ["W_PERF_REUSE_LOST", "W_PERF_COPY_IN_LOOP", "W_PERF_TCO_BROKEN", "W_PERF_NON_TAIL_HANDLER"] {
        assert!(out.contains(&code.replace("W_", "").replace('_', " ")) || out.contains(code), "{code} missing: {out}");
    }
    assert!(out.contains("perf: 4 advisories") && out.contains("ok: no errors"), "{out}");

    let (code, out, _) = ker(dir.path(), &["check", "--perf", "--json", "pos.ker"]);
    assert_eq!(code, 0);
    let j = json_of(&out);
    assert_protocol_v2(&j, "check --perf --json");
    let perf = j.get("perf").unwrap();
    assert_eq!(int_at(perf, &["advisory_count"]), 4);
    for kind in ["reuse_lost", "copy_in_loop", "tco_broken", "non_tail_handler"] {
        assert_eq!(int_at(perf, &["by_kind", kind]), 1, "{kind}");
    }
    let adv = perf.get("advisories").and_then(Json::as_array).unwrap();
    let at = |kind: &str| {
        let a = adv.iter().find(|a| a.get("kind").and_then(Json::as_str) == Some(kind)).unwrap();
        (int_at(a, &["span", "line"]), int_at(a, &["span", "col"]))
    };
    // reuse_lost: the aliasing reference `xs` inside the rebuilding arm.
    assert_eq!(at("reuse_lost"), line_col(PERF_POSITIVE, "keep(xs, t)", "xs, t"));
    // tco_broken: exactly the non-tail recursive call.
    assert_eq!(at("tco_broken"), line_col(PERF_POSITIVE, "h + sum(t)", "sum(t)"));
    // copy_in_loop: the in-place update while `snapshot` aliases `xs`.
    assert_eq!(at("copy_in_loop"), line_col(PERF_POSITIVE, "xs[0] = i", "xs[0]"));
    // non_tail_handler: the `ctl` clause that resumes in non-tail position.
    assert_eq!(at("non_tail_handler"), line_col(PERF_POSITIVE, "ask() => resume(1) + 1", "ask()"));

    // Silent on unique reverse (@fbip(0)), TRMC, a tail-recursive loop, a
    // unique in-place loop update and a tail-resumptive State handler.
    let (code, out, err) = ker(dir.path(), &["check", "--perf", "neg.ker"]);
    assert_eq!(code, 0, "{out}{err}");
    assert!(out.contains("perf: 0 advisories"), "{out}");
    let (_, out, _) = ker(dir.path(), &["check", "--perf", "--json", "neg.ker"]);
    assert_eq!(int_at(json_of(&out).get("perf").unwrap(), &["advisory_count"]), 0);
    let (code, out, _) = ker(dir.path(), &["run", "neg.ker"]);
    assert_eq!((code, out.as_str()), (0, "11\nCons(3, Cons(2, Nil))\n55\n1\n"));

    // Real errors still fail the check.
    write(dir.path(), "bad.ker", "fn main() ! Console {\n  println(1 + \"x\")\n}\n");
    let (code, _, _) = ker(dir.path(), &["check", "--perf", "bad.ker"]);
    assert_eq!(code, 1);
}

// ---------------------------------------------------------------------------
// 4. ker doc / ker doc --test

const DOC_LIB: &str = r#"/// Geometry helpers.

/// The area of a rectangle.
///
/// ```ker
/// test "area" { assert(6 == 2 * 3) }
/// ```
pub total fn area(w: Int, h: Int) -> Int {
  w * h
}

/// Never compiles.
///
/// ```ker,compile_fail
/// fn broken() -> Int { "no" }
/// ```
pub total fn perimeter(w: Int, h: Int) -> Int {
  2 * (w + h)
}
"#;

#[test]
fn doc_renders_html_and_markdown_and_runs_doctests() {
    let dir = TempDir::new("doc");
    write(dir.path(), "geo.ker", DOC_LIB);
    let (code, out, err) = ker(dir.path(), &["doc", "geo.ker"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("area") && out.contains("The area of a rectangle."), "{out}");
    let (code, out, err) = ker(dir.path(), &["doc", "--format", "html", "--out", "site", "geo.ker"]);
    assert_eq!(code, 0, "{out}{err}");
    let html: Vec<_> = std::fs::read_dir(dir.join("site")).unwrap().map(|e| e.unwrap().path()).collect();
    assert_eq!(html.len(), 1, "{out}");
    let page = std::fs::read_to_string(&html[0]).unwrap();
    assert!(page.contains("<") && page.contains("The area of a rectangle."), "{page}");
    let (code, out, _) = ker(dir.path(), &["doc", "--format", "md", "--out", "md", "geo.ker"]);
    assert_eq!(code, 0, "{out}");
    assert!(std::fs::read_dir(dir.join("md")).unwrap().any(|e| e.unwrap().path().extension().is_some_and(|x| x == "md")));

    let (code, out, _) = ker(dir.path(), &["doc", "--test", "geo.ker"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("doctests: 2 passed, 0 failed, 0 skipped"), "{out}");
    let (code, out, _) = ker(dir.path(), &["doc", "--test", "--json", "geo.ker"]);
    assert_eq!(code, 0);
    let j = json_of(&out);
    assert_protocol_v2(&j, "doc --test --json");
    assert_eq!(int_at(&j, &["passed"]), 2);

    // A failing example fails the run.
    write(dir.path(), "bad.md", "# Bad\n\n```ker\nfn main() ! Console {\n  println(1 + \"x\")\n}\n```\n");
    let (code, out, _) = ker(dir.path(), &["doc", "--test", "bad.md"]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("FAIL"), "{out}");

    // The v0.4 reference chapter passes as a Markdown doctest suite.
    let chapter = Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/reference/03-packages-and-tools.md");
    let (code, out, _) = ker(dir.path(), &["doc", "--test", chapter.to_str().unwrap()]);
    assert_eq!(code, 0, "{out}");

    // A package directory documents its own modules.
    write(dir.path(), "geo_pkg/ker.toml", &manifest("geo_pkg", &[]));
    write(dir.path(), "geo_pkg/src/lib.ker", DOC_LIB);
    let (code, out, err) = ker(dir.path(), &["doc", "geo_pkg"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("The area of a rectangle."), "{out}");
    let (code, out, _) = ker(dir.path(), &["doc", "--test", "geo_pkg"]);
    assert_eq!(code, 0, "{out}");
}

// ---------------------------------------------------------------------------
// 5. kerd / ker lsp

fn frame(body: &str) -> Vec<u8> {
    format!("Content-Length: {}\r\n\r\n{}", body.len(), body).into_bytes()
}

fn unframe(mut s: &str) -> Vec<Json> {
    let mut out = Vec::new();
    while let Some(i) = s.find("Content-Length: ") {
        let rest = &s[i + 16..];
        let end = rest.find("\r\n").unwrap();
        let n: usize = rest[..end].parse().unwrap();
        let body_start = rest.find("\r\n\r\n").unwrap() + 4;
        out.push(Json::parse(&rest[body_start..body_start + n]).unwrap());
        s = &rest[body_start + n..];
    }
    out
}

fn lsp_session(cmd: &str) -> Vec<Json> {
    let dir = TempDir::new("lsp");
    let text = "fn double(n: Int) -> Int {\n  n * 2\n}\n\nfn answer(k: Int) -> Int {\n  ?fill\n}\n";
    let uri = "file:///tmp/kerd_demo.ker";
    let open = Json::obj().with("jsonrpc", "2.0").with("method", "textDocument/didOpen").with(
        "params",
        Json::obj().with("textDocument", Json::obj().with("uri", uri).with("languageId", "ker").with("version", 1i64).with("text", text)),
    );
    let pos = |l: i64, c: i64| Json::obj().with("line", l).with("character", c);
    let td = Json::obj().with("uri", uri);
    let msgs = [
        Json::obj().with("jsonrpc", "2.0").with("id", 1i64).with("method", "initialize").with("params", Json::obj()),
        Json::obj().with("jsonrpc", "2.0").with("method", "initialized").with("params", Json::obj()),
        open,
        Json::obj().with("jsonrpc", "2.0").with("id", 2i64).with("method", "textDocument/hover").with("params", Json::obj().with("textDocument", td.clone()).with("position", pos(0, 4))),
        Json::obj().with("jsonrpc", "2.0").with("id", 3i64).with("method", "textDocument/codeAction").with(
            "params",
            Json::obj().with("textDocument", td.clone()).with("range", Json::obj().with("start", pos(5, 2)).with("end", pos(5, 7))).with("context", Json::obj().with("diagnostics", Json::Array(vec![]))),
        ),
        Json::obj().with("jsonrpc", "2.0").with("id", 4i64).with("method", "shutdown"),
        Json::obj().with("jsonrpc", "2.0").with("method", "exit"),
    ];
    let mut input = Vec::new();
    for m in &msgs {
        input.extend(frame(&m.to_compact()));
    }
    let (code, out, err) = ker_stdin(dir.path(), &[cmd], Some(&input));
    assert_eq!(code, 0, "clean shutdown/exit: {err}");
    unframe(&out)
}

#[test]
fn lsp_and_kerd_round_trip_with_hole_code_actions() {
    for cmd in ["lsp", "kerd"] {
        let replies = lsp_session(cmd);
        let by_id = |id: i64| replies.iter().find(|m| m.get("id").and_then(Json::as_i64) == Some(id)).unwrap_or_else(|| panic!("no reply {id}: {replies:?}"));
        let caps = by_id(1).get("result").and_then(|r| r.get("capabilities")).unwrap();
        assert!(caps.get("codeActionProvider").is_some() && caps.get("hoverProvider").is_some());
        let hover = by_id(2).get("result").and_then(|r| r.get("contents")).and_then(|c| c.get("value")).and_then(Json::as_str).unwrap_or("");
        assert!(hover.contains("double"), "{hover}");
        let actions = by_id(3).get("result").and_then(Json::as_array).unwrap();
        assert!(!actions.is_empty(), "?fill has candidates");
        let titles: Vec<&str> = actions.iter().filter_map(|a| a.get("title").and_then(Json::as_str)).collect();
        assert!(titles.iter().any(|t| t.contains("?fill") && t.contains('k')), "{titles:?}");
        let first = &actions[0];
        assert_eq!(first.get("kind").and_then(Json::as_str), Some("quickfix"));
        let edits = first.get("edit").and_then(|e| e.get("changes")).and_then(|c| c.get("file:///tmp/kerd_demo.ker")).and_then(Json::as_array).unwrap();
        assert_eq!(int_at(&edits[0], &["range", "start", "line"]), 5);
        assert!(by_id(4).get("result").is_some());
        assert!(replies.iter().any(|m| m.get("method").and_then(Json::as_str) == Some("textDocument/publishDiagnostics")));
    }
}

// ---------------------------------------------------------------------------
// 6. ker repl

#[test]
fn repl_piped_session_keeps_declarations_and_commands() {
    let dir = TempDir::new("repl");
    let script = r#"let base = 40
fn add(a: Int, b: Int = 2) -> Int { a + b }
add(base)
add(b: 10, a: 1)
struct Point { x: Int, y: Int = 7 }
let p = Point { x: 1 }
p.y
enum Shape { Circle(Int), Square(Int) }
fn area(s: Shape) -> Int {
  match s {
    Circle(r) => 3 * r * r,
    Square(w) => w * w,
  }
}
area(Square(4))
type Color = Red | Green
trait Describe[a] {
  fn describe(x: a) -> String
}
impl Describe[Int] {
  fn describe(x) { "int" }
}
describe(3)
effect Ask {
  ask() -> Int
}
fn answer(body: () -> a ! {Ask | e}) -> a ! e {
  handle body() {
    return(x) => x,
    ask() => resume(5),
  }
}
with answer(); ask() + 1
handle ask() { return(x) => x * 2, ask() => resume(4) }
use std::list::{List, Cons, Nil}
Cons(1, Nil)
/// Doubles a number.
fn dbl(n: Int) -> Int { n * 2 }
:type add(1)
:effects ask()
:doc dbl
:help
:reset
base
:quit
1 + 1
"#;
    let (code, out, err) = ker_stdin(dir.path(), &["repl"], Some(script.as_bytes()));
    assert_eq!(code, 0, "{err}");
    assert!(err.is_empty(), "piped stdin is clean: {err}");
    assert!(!out.contains("ker>"), "no prompts when piped: {out}");
    for want in [
        "base : Int = 40",
        "defined fn add(a: Int, b: Int = 2) -> Int",
        "42 : Int",
        "11 : Int",
        "defined struct Point",
        "p : Point = Point { x: 1, y: 7 }",
        "7 : Int",
        "defined type Shape",
        "16 : Int",
        "defined type Color",
        "defined trait Describe",
        "\"int\" : String",
        "defined effect Ask",
        "6 : Int",
        "8 : Int",
        "Cons(1, Nil) : List[Int]",
        "add(1) : Int",
        "ask() ! {Ask}",
        "fn dbl(n: Int) -> Int\n  Doubles a number.",
        ":doc <name>",
        "forgot ",
        "I can't find a variable or function named `base`",
    ] {
        assert!(out.contains(want), "missing {want:?} in:\n{out}");
    }
    assert!(!out.lines().any(|l| l == "2 : Int"), "input after :quit is not evaluated: {out}");
}
