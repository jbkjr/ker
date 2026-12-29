//! v1.0-rc2a regression suite (Stream A of Wave 10-2: independent held-out
//! grading + Daybreak Blue).
//!
//! One section per checklist item: `Send` rejects closures that smuggle a
//! prompt-bound continuation to `par_map` / `isolate::run` / `task::spawn`;
//! an uncaught `Throw[E]` leaving `main` prints its `Display` (or `Show`) on
//! both back ends; an abortive `perform` ends a `Tail` clause path in native
//! lowering; `@fbip(0)` functions may call zero-allocation helpers (`range`
//! included); `sorted_dict::remove` and `group_by`; the atomic
//! `--emit-stablehlo` write; and the 1.0.0 version. Programs that run are
//! checked on `--eval` and on `--native-only --asan --stats` (same stdout,
//! `live_bytes == 0`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

const KER: &str = env!("CARGO_BIN_EXE_ker");

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ker-v10-rc2a-{}-{}-{}", tag, std::process::id(), n));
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
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn ker_in(dir: &Path, args: &[&str]) -> Output {
    Command::new(KER)
        .args(args)
        .current_dir(dir)
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .unwrap()
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn both(o: &Output) -> String {
    format!("{}\n{}", text(&o.stdout), text(&o.stderr))
}

fn assert_clean_sanitizers(what: &str, err: &str) {
    for bad in ["AddressSanitizer", "runtime error:", "LeakSanitizer", "UndefinedBehaviorSanitizer", "E_NATIVE_UNSUPPORTED"] {
        assert!(!err.contains(bad), "{what}: {bad} in stderr:\n{err}");
    }
}

fn program_output(stdout: &str) -> String {
    stdout.lines().filter(|l| !l.starts_with("STATS ")).map(|l| format!("{l}\n")).collect()
}

fn stats_for(stdout: &str, label: &str) -> BTreeMap<String, i64> {
    let head = format!("STATS label={label} ");
    let line = stdout
        .lines()
        .find(|l| l.starts_with(&head))
        .unwrap_or_else(|| panic!("no `{head}` line in:\n{stdout}"));
    line[head.len()..]
        .split_whitespace()
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (k.to_string(), v.parse().unwrap()))
        .collect()
}

/// Write `src` as `name.ker` and run it on `--eval` and on
/// `--native-only --asan --stats`: both exit with `want_code`, print the
/// same stdout, raise no sanitizer report and leave `live_bytes == 0`.
/// Returns the program's stdout and the two stderrs.
fn parity_code(dir: &Path, name: &str, src: &str, want_code: i32) -> (String, String, String) {
    let file = format!("{name}.ker");
    std::fs::write(dir.join(&file), src).unwrap();
    let ev = ker_in(dir, &["run", "--eval", &file]);
    let nat = ker_in(dir, &["run", "--native-only", "--asan", "--stats", &file]);
    let (eo, ee, no, ne) = (text(&ev.stdout), text(&ev.stderr), text(&nat.stdout), text(&nat.stderr));
    assert_clean_sanitizers(&file, &ne);
    assert_eq!(code(&ev), want_code, "{file}: eval exit\nstdout:\n{eo}\nstderr:\n{ee}");
    assert_eq!(code(&nat), want_code, "{file}: native exit\nstdout:\n{no}\nstderr:\n{ne}");
    assert_eq!(eo, program_output(&no), "{file}: eval/native stdout mismatch\nnative stderr:\n{ne}");
    assert_eq!(stats_for(&no, "exit")["live_bytes"], 0, "{file}: native heap leaked:\n{no}");
    (eo, ee, ne)
}

fn parity(dir: &Path, name: &str, src: &str) -> String {
    parity_code(dir, name, src, 0).0
}

/// `ker check --json` fails with `want` among its diagnostics.
fn check_err(dir: &Path, name: &str, src: &str, want: &str) {
    let file = format!("{name}.ker");
    std::fs::write(dir.join(&file), src).unwrap();
    let o = ker_in(dir, &["check", "--json", &file]);
    let all = both(&o);
    assert_ne!(code(&o), 0, "{name}: expected `{want}`, but the check passed:\n{src}\n{all}");
    assert!(all.contains(want), "{name}: expected `{want}`:\n{src}\n{all}");
}

/// `ker check` passes.
fn check_ok(dir: &Path, name: &str, src: &str) {
    let file = format!("{name}.ker");
    std::fs::write(dir.join(&file), src).unwrap();
    let o = ker_in(dir, &["check", &file]);
    assert_eq!(code(&o), 0, "ker check {file}:\n{src}\n{}", both(&o));
}

// ============================================================================
// 1. `Send`: no prompt-bound continuation crosses to another thread
// ============================================================================

/// A `yield` clause of `control` whose body is `body`.
fn yield_clause(body: &str) -> String {
    format!(
        "effect Yield {{ ctl yield() -> Unit }}\n\
         struct Box1[a] {{ v: a }}\n\
         opaque type Wrap[a] = Wrap(a)\n\
         fn wrap(f: () -> Int) -> () -> Int {{ f }}\n\
         fn control() -> Int {{\n  handle {{ yield(); 7 }} {{\n    yield() => {{\n      {body}\n    }}\n  }}\n}}\n\
         fn main() ! Console {{ println(show(control())) }}\n"
    )
}

#[test]
fn item01_send_rejects_captured_continuations() {
    let t = TempDir::new("send");
    // The held-out repro (Sol task 15): `ker check` used to accept it.
    let repro = "effect Yield { ctl yield() -> Unit }\n\
                 fn control() -> Int {\n  handle { yield(); 7 } {\n    yield() => {\n      let k = resume\n      let xs = par_map([1], fn(_) { k(()) })\n      xs[0]\n    }\n  }\n}\n\
                 fn main() ! Console { println(show(control())) }\n";
    check_err(&t.0, "repro", repro, "E_NOT_SEND");
    let cases = [
        ("alias", "let k = resume\n      let xs = par_map([1], fn(_) { k(()) })\n      xs[0]"),
        ("direct", "let xs = par_map([1], fn(_) { resume(()) })\n      xs[0]"),
        ("tuple", "let p = (resume, 1)\n      let xs = par_map([1], fn(_) { let (k, _) = p; k(()) })\n      xs[0]"),
        ("struct", "let b = Box1 { v: resume }\n      let xs = par_map([1], fn(_) { (b.v)(()) })\n      xs[0]"),
        ("opaque", "let w = Wrap(resume)\n      let xs = par_map([1], fn(_) { let Wrap(k) = w; k(()) })\n      xs[0]"),
        ("nested_inner", "let k = resume\n      let xs = par_map([1], fn(_) { let h = fn() { k(()) }; h() })\n      xs[0]"),
        ("nested_let", "let k = resume\n      let g = fn() { k(()) }\n      let xs = par_map([1], fn(_) { g() })\n      xs[0]"),
        ("nested_twice", "let k = resume\n      let g = fn() { k(()) }\n      let h = fn() { g() }\n      let xs = par_map([1], fn(_) { h() })\n      xs[0]"),
        ("nested_isolate", "let k = resume\n      let g = fn() { k(()) }\n      match isolate::run(fn() { g() }) { Ok(v) => v, Err(_) => 0 }"),
        ("element", "let xs = par_map([resume], fn(k) { k(()) })\n      xs[0]"),
        ("isolate", "let k = resume\n      match isolate::run(fn() { k(()) }) { Ok(v) => v, Err(_) => 0 }"),
        ("spawn", "let k = resume\n      let (r, _) = task::group(fn() { let t = task::spawn(fn() { k(()) }); 1 })\n      r"),
        ("spawn_finally", "let k = resume\n      let (r, _) = task::group(fn() { let t = task::spawn_finally(fn() { 1 }, fn() { k(()) }); 1 })\n      r"),
    ];
    // A closure returned by a function (`let g = wrap(fn() { k(()) })`) is
    // left to the run-time crossing checks; see
    // `thread_bound_values_never_cross_threads`.
    for (name, body) in cases {
        check_err(&t.0, name, &yield_clause(body), "E_NOT_SEND");
    }
}

#[test]
fn item01_send_still_accepts_plain_closures_and_local_resume() {
    let t = TempDir::new("send-ok");
    let cases = [
        ("pure_closure", "let xs = par_map([1, 2], fn(x) { x + 1 })\n      resume(()) + xs[0]", "9\n"),
        ("local_resume", "let k = resume\n      k(())", "7\n"),
        ("data_capture", "let n = 5\n      let xs = par_map([1, 2], fn(x) { x + n })\n      resume(()) + xs[1]", "14\n"),
        ("nested_data_capture", "let n = 5\n      let g = fn() { n }\n      let h = fn() { g() + 1 }\n      let xs = par_map([1], fn(_) { h() })\n      resume(()) + xs[0]", "13\n"),
        // A handler inside the parallel closure owns its own `resume`.
        ("inner_handler", "let xs = par_map([1], fn(_) { handle { yield(); 3 } { yield() => resume(()) } })\n      resume(()) + xs[0]", "10\n"),
        ("isolate_data", "match isolate::run(fn() { 40 + 2 }) { Ok(v) => resume(()) + v, Err(_) => 0 }", "49\n"),
    ];
    for (name, body, want) in cases {
        let src = yield_clause(body);
        check_ok(&t.0, name, &src);
        assert_eq!(parity(&t.0, name, &src), want, "{name}");
    }
    // Generic code passes `Send` through its own bound.
    check_ok(&t.0, "generic", "fn double_all(xs: Array[a], f: (a) -> a) -> Array[a] where Send[a] {\n  par_map(xs, f)\n}\n\nfn main() ! Console { println(show(double_all([1, 2], fn(x) { x * 2 }))) }\n");
    check_err(&t.0, "generic_unbounded", "fn double_all(xs: Array[a], f: (a) -> a) -> Array[a] {\n  par_map(xs, f)\n}\n\nfn main() { () }\n", "E_NOT_SEND");
}

// ============================================================================
// 2. An uncaught `Throw[E]` in `main`: `Display` text, stderr, exit 1
// ============================================================================

#[test]
fn item02_uncaught_throw_prints_display_on_both_back_ends() {
    let t = TempDir::new("uncaught");
    let cases = [
        // The held-out repro (Sol task 03): `Display[Fault]` wins.
        ("display", "type Fault = Bad\nimpl Display[Fault] { fn display(e) { \"BAD\" } }\nfn main() ! Throw[Fault] { throw(Bad) }\n", "", "Uncaught error: BAD"),
        // No `Display`: `Show`.
        ("show", "type Fault = Bad(Int)\nfn main() ! Throw[Fault] { throw(Bad(4)) }\n", "", "Uncaught error: Bad(4)"),
        // Text stays text.
        ("string", "fn main() ! {Console, Throw[String]} {\n  println(\"start\")\n  throw(\"too big: 5\")\n}\n", "start\n", "Uncaught error: too big: 5"),
        // Through a `Throw[Error]` conversion boundary.
        ("error", "fn main() ! {Console, Throw[Error]} {\n  println(\"start\")\n  throw(error::new(\"boom\"))\n}\n", "start\n", "Uncaught error: Error(\"boom\")"),
        // A `finally` still runs first, from a nested function.
        (
            "finally",
            "type Fault = Bad\nimpl Display[Fault] { fn display(e) { \"BAD\" } }\nfn risky(n: Int) -> Int ! Throw[Fault] { if n > 2 { throw(Bad) } else { n } }\nfn main() ! {Console, Throw[Fault]} {\n  let r = handle {\n    println(\"in\")\n    risky(5)\n  } { finally => println(\"fin\") }\n  println(show(r))\n}\n",
            "in\nfin\n",
            "Uncaught error: BAD",
        ),
    ];
    for (name, src, want_out, want_err) in cases {
        let (out, ee, ne) = parity_code(&t.0, name, src, 1);
        assert_eq!(out, want_out, "{name}");
        assert!(ee.contains(want_err), "{name}: eval stderr lacks `{want_err}`:\n{ee}");
        assert!(ne.contains(want_err), "{name}: native stderr lacks `{want_err}`:\n{ne}");
    }
    // Caught throws are unaffected.
    let src = "type Fault = Bad\nimpl Display[Fault] { fn display(e) { \"BAD\" } }\nfn main() ! {Console, Throw[Fault]} {\n  let r = handle { throw(Bad); 1 } { throw(e) => 2 }\n  println(show(r))\n}\n";
    assert_eq!(parity(&t.0, "caught", src), "2\n");
}

// ============================================================================
// 3. An abortive `perform` ends a path of a `Tail` clause (native lowering)
// ============================================================================

const SANDBOX: &str = "effect Files { read(k: String) -> String }\n\
type Fault = Missing(String)\n\
fn sandbox(body: () -> a ! {Files | e}) -> (a, Dict[String, String]) ! {Throw[Fault] | e} {\n\
  handle body() state files = ([:]: Dict[String, String]) {\n\
    return(x) => (x, files),\n\
    read(k) => match files.get(k) {\n\
      Some(value) => resume(value),\n\
      None => throw(Missing(k)),\n\
    },\n\
  }\n\
}\n";

#[test]
fn item03_abortive_perform_ends_a_tail_clause_path() {
    let t = TempDir::new("tail-abort");
    // Sol task 11 (direct): the callback's own handler catches its throw.
    let direct = format!(
        "{SANDBOX}fn main() ! Console {{\n  let value = handle {{\n    let _ = sandbox(fn() {{\n      handle {{ throw(Missing(\"direct\")); \"OK\" }} {{ throw(e) => \"CALLBACK\" }}\n    }})\n    \"OK\"\n  }} {{ throw(e) => \"CALLER\" }}\n  println(value)\n}}\n"
    );
    assert_eq!(parity(&t.0, "direct_min", &direct), "OK\n");
    // Error authority: the clause's throw reaches the caller; the
    // callback's own throw stays with the callback.
    let authority = format!(
        "{SANDBOX}fn main() ! Console {{\n  let outer = handle {{\n    let (v, _) = sandbox(fn() {{ read(\"missing\") }})\n    v\n  }} {{ throw(e) => \"CALLER\" }}\n  println(outer)\n  let inner = handle {{\n    let (v, _) = sandbox(fn() {{\n      handle {{ throw(Missing(\"direct\")); \"OK\" }} {{ throw(e) => \"CALLBACK\" }}\n    }})\n    v\n  }} {{ throw(e) => \"CALLER\" }}\n  println(inner)\n}}\n"
    );
    assert_eq!(parity(&t.0, "error_authority", &authority), "CALLER\nCALLBACK\n");
}

// ============================================================================
// 4. `@fbip(0)` may call zero-allocation helpers (`range` included)
// ============================================================================

#[test]
fn item04_fbip_zero_allocation_summaries() {
    let t = TempDir::new("fbip");
    // A `for i in range(...)` loop: `range` builds a value, not a heap cell.
    let src = "@fbip(0)\nfn sum_to(n: Int) -> Int {\n  var s = 0\n  for i in range(0, n) {\n    for j in range(0, i) {\n      s = s + j\n    }\n  }\n  s\n}\n\nfn main() ! Console { println(show(sum_to(10))) }\n";
    assert_eq!(parity(&t.0, "range_loop", src), "120\n");
    // Plain helpers, a self-recursive one included.
    let src = "fn clamp(x: Int, hi: Int) -> Int { if x < 0 { 0 } else if x > hi { hi } else { x } }\nfn steps(x: Int, acc: Int) -> Int { if x <= 0 { acc } else { steps(x - 1, acc + clamp(x, 3)) } }\n@fbip(0)\nfn total(n: Int) -> Int {\n  var s = 0\n  for i in range(0, n) {\n    s = s + clamp(i, 4) + steps(i, 0)\n  }\n  s\n}\n\nfn main() ! Console { println(show(total(8))) }\n";
    assert_eq!(parity(&t.0, "helpers", src), "86\n");
    // Not weakened: an allocating helper, and a fresh array, still fail.
    let cases = [
        ("alloc_helper", "use std::list::{List, Cons, Nil}\nfn mk(n: Int) -> List[Int] { Cons(n, Nil) }\n@fbip(0)\nfn head_of(n: Int) -> Int {\n  match mk(n) {\n    Cons(x, _) => x,\n    Nil => 0,\n  }\n}\nfn main() ! Console { println(show(head_of(3))) }\n"),
        ("fresh_array", "@fbip(0)\nfn wrap(n: Int) -> Array[Int] { [n] }\nfn main() ! Console { println(show(wrap(3))) }\n"),
        ("alloc_in_loop", "use std::list::{List, Cons, Nil}\n@fbip(0)\nfn build(n: Int) -> List[Int] {\n  var acc: List[Int] = Nil\n  for i in range(0, n) {\n    acc = Cons(i, acc)\n  }\n  acc\n}\nfn main() ! Console { println(show(build(3))) }\n"),
    ];
    for (name, src) in cases {
        let file = format!("{name}.ker");
        t.write(&file, src);
        let o = ker_in(&t.0, &["run", "--native-only", &file]);
        assert_ne!(code(&o), 0, "{name}: an allocating `@fbip(0)` function compiled:\n{}", both(&o));
        assert!(both(&o).contains("E_FBIP"), "{name}: expected E_FBIP:\n{}", both(&o));
    }
}

// ============================================================================
// 5. `sorted_dict::remove` and `group_by`
// ============================================================================

#[test]
fn item05_sorted_dict_remove() {
    let t = TempDir::new("sdict");
    // Scalar keys and values (runtime B+ tree in native): both back ends.
    let src = "fn main() ! Console {\n  let d = sorted_dict::from_array([(3, \"c\"), (1, \"a\"), (2, \"b\")])\n  let d2 = sorted_dict::remove(d, 2)\n  println(show(sorted_dict::entries(d2)))\n  println(show(d2.remove(9).keys()))\n  println(show(sorted_dict::len(sorted_dict::remove(sorted_dict::remove(d, 1), 3))))\n  println(show(d.len()))\n}\n";
    assert_eq!(parity(&t.0, "scalar", src), "[(1, \"a\"), (3, \"c\")]\n[1, 3]\n1\n3\n");
    // Prelude representation: both back ends.
    let src = "fn main() ! Console {\n  let d = sorted_dict::from_array([((2, 1), [1]), ((1, 5), [2, 3]), ((3, 0), [])])\n  let d2 = d.remove((1, 5))\n  println(show(d2.entries()))\n  println(show(sorted_dict::remove(d2, (7, 7)).len()))\n  println(show(sorted_dict::remove(sorted_dict::remove(d2, (2, 1)), (3, 0)).len()))\n}\n";
    assert_eq!(parity(&t.0, "tuple_keys", src), "[((2, 1), [1]), ((3, 0), [])]\n2\n0\n");
}

#[test]
fn item05_group_by_keeps_first_seen_and_element_order() {
    let t = TempDir::new("group");
    let src = "type Color = Red | Green | Blue derive(Eq, Ord, Show)\n\nfn main() ! Console {\n  let g = group_by([5, 2, 7, 4, 1, 8], fn(x) { x % 3 })\n  println(show(dict::entries(g)))\n  let w = array::group_by([\"apple\", \"bob\", \"avocado\", \"cat\", \"banana\"], fn(s) { len(s) })\n  println(show(w.entries()))\n  let c = group_by([Red, Blue, Red, Green, Blue], fn(x) { x })\n  println(show(c.keys()))\n  let e: Dict[Int, Array[Int]] = group_by([], fn(x: Int) { x })\n  println(show(dict::len(e)))\n}\n";
    assert_eq!(
        parity(&t.0, "group", src),
        "[(2, [5, 2, 8]), (1, [7, 4, 1])]\n[(5, [\"apple\"]), (3, [\"bob\", \"cat\"]), (7, [\"avocado\"]), (6, [\"banana\"])]\n[Red, Blue, Green]\n0\n"
    );
    // The key function runs once per element, in order (and may perform).
    let src = "fn main() ! Console {\n  let g = group_by([3, 1, 3], fn(x) {\n    println(\"key {x}\")\n    x\n  })\n  println(show(g.entries()))\n}\n";
    assert_eq!(parity(&t.0, "group_effects", src), "key 3\nkey 1\nkey 3\n[(3, [3, 3]), (1, [1])]\n");
}

// ============================================================================
// 6. `--emit-stablehlo -o`: atomic sibling write, no write through a link
// ============================================================================

const KERNEL: &str = "@kernel\ntotal fn kd(x: Tensor[F64, Fin[2]]) -> Tensor[F64, Fin[2]] {\n  x + x\n}\n\nfn main() { () }\n";

#[test]
fn item06_emit_stablehlo_writes_atomically() {
    let t = TempDir::new("hlo");
    t.write("k.ker", KERNEL);
    let o = ker_in(&t.0, &["build", "--emit-stablehlo", "-o", "out.mlir", "k.ker"]);
    assert_eq!(code(&o), 0, "{}", both(&o));
    let mlir = std::fs::read_to_string(t.0.join("out.mlir")).unwrap();
    assert!(mlir.contains("module @kd"), "{mlir}");
    // Overwriting replaces the file.
    std::fs::write(t.0.join("out.mlir"), "stale").unwrap();
    let o = ker_in(&t.0, &["build", "--emit-stablehlo", "-o", "out.mlir", "k.ker"]);
    assert_eq!(code(&o), 0, "{}", both(&o));
    assert_eq!(std::fs::read_to_string(t.0.join("out.mlir")).unwrap(), mlir);
    // No temporary file is left behind.
    let leftovers: Vec<String> = std::fs::read_dir(&t.0).unwrap().filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().to_string()).filter(|n| n.contains(".tmp.")).collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

#[cfg(unix)]
#[test]
fn item06_emit_stablehlo_refuses_a_symlinked_output() {
    let t = TempDir::new("hlo-link");
    t.write("k.ker", KERNEL);
    t.write("victim.txt", "keep me\n");
    std::os::unix::fs::symlink(t.0.join("victim.txt"), t.0.join("link.mlir")).unwrap();
    let o = ker_in(&t.0, &["build", "--emit-stablehlo", "-o", "link.mlir", "k.ker"]);
    assert_eq!(code(&o), 2, "{}", both(&o));
    assert!(text(&o.stderr).contains("symbolic link"), "{}", both(&o));
    assert_eq!(std::fs::read_to_string(t.0.join("victim.txt")).unwrap(), "keep me\n");
    assert!(std::fs::symlink_metadata(t.0.join("link.mlir")).unwrap().file_type().is_symlink());
}

// ============================================================================
// 7. Release version (v1.2: 1.2.0)
// ============================================================================

#[test]
fn item07_version_is_1_2_0() {
    let t = TempDir::new("version");
    assert_eq!(env!("CARGO_PKG_VERSION"), "1.2.0");
    assert_eq!(ker::pkg::TOOL_VERSION, "1.2.0");
    let o = ker_in(&t.0, &["--version"]);
    assert_eq!(code(&o), 0, "{}", both(&o));
    assert_eq!(text(&o.stdout).trim(), "ker 1.2.0");
    t.write("k.ker", KERNEL);
    let o = ker_in(&t.0, &["check", "--json", "k.ker"]);
    assert_eq!(code(&o), 0, "{}", both(&o));
    assert!(text(&o.stdout).contains("\"tool_version\": \"1.2.0\""), "{}", text(&o.stdout));
}

// ============================================================================
// v1.0-final FB-1: `main`'s uncaught-`Throw` boundary wraps the entry, not
// `main` itself, so a caller of `main` still catches what it declares
// ============================================================================

/// `ker` in `dir` with `input` on stdin.
fn ker_stdin(dir: &Path, args: &[&str], input: &str) -> Output {
    use std::io::Write as _;
    use std::process::Stdio;
    let mut child = Command::new(KER)
        .args(args)
        .current_dir(dir)
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn final_fb1_attempt_and_handlers_catch_mains_own_errors() {
    let t = TempDir::new("fb1");
    // The audit's repro: `main` converted `Throw[Fault]` to text before
    // `attempt` could catch it (`Uncaught error: Bad(7)`).
    t.write("attempt.ker", "type Fault = Bad(Int)\nfn main() ! Throw[Fault] { throw(Bad(7)) }\n\ntest \"attempt main\" {\n  let r = attempt(main)\n  assert r == Err(Bad(7))\n}\n");
    // A `Throw[Fault]` handler around `main()` inside a `Throw[String]`
    // one: the inner handler gets the `Fault`.
    t.write("nested.ker", "type Fault = Bad(Int)\nfn main() ! Throw[Fault] { throw(Bad(7)) }\nfn outer() -> String ! Throw[String] {\n  handle {\n    handle {\n      main()\n      \"none\"\n    } { throw(e) => match e { Bad(n) => \"fault {n}\" } }\n  } { throw(s) => \"string \" ++ s }\n}\n\ntest \"handled\" {\n  assert attempt(outer) == Ok(\"fault 7\")\n}\n");
    for f in ["attempt.ker", "nested.ker"] {
        let o = ker_in(&t.0, &["test", "--no-cache", f]);
        assert_eq!(code(&o), 0, "ker test {f}:\n{}", both(&o));
        assert!(text(&o.stdout).contains("1 passed, 0 failed"), "ker test {f}:\n{}", both(&o));
    }
    // The same calls from a running program, on both back ends: `main`
    // re-entered under `attempt` and under nested handlers.
    let reentry = "type Fault = Bad(Int)\n\
                   fn main() ! {Console, Throw[Fault]} {\n  let mode = read_line()\n  if mode == \"outer\" {\n    println(show(attempt(main)))\n    let h = handle {\n      handle {\n        main()\n        \"none\"\n      } { throw(e) => match e { Bad(n) => \"fault {n}\" } }\n    } { throw(s) => \"string \" ++ s }\n    println(h)\n  } else {\n    throw(Bad(7))\n  }\n}\n";
    t.write("reentry.ker", reentry);
    let ev = ker_stdin(&t.0, &["run", "--eval", "reentry.ker"], "outer\ninner\ninner\n");
    let nat = ker_stdin(&t.0, &["run", "--native-only", "--asan", "--stats", "reentry.ker"], "outer\ninner\ninner\n");
    assert_clean_sanitizers("reentry", &text(&nat.stderr));
    assert_eq!((code(&ev), text(&ev.stdout).as_str()), (0, "Err(Bad(7))\nfault 7\n"), "eval:\n{}", both(&ev));
    assert_eq!((code(&nat), program_output(&text(&nat.stdout))), (0, text(&ev.stdout)), "native:\n{}", both(&nat));
    assert_eq!(stats_for(&text(&nat.stdout), "exit")["live_bytes"], 0, "native heap leaked:\n{}", both(&nat));
    // Uncaught at the top it is still the error's text on stderr, exit 1.
    let ev = ker_stdin(&t.0, &["run", "--eval", "reentry.ker"], "inner\n");
    let nat = ker_stdin(&t.0, &["run", "--native-only", "reentry.ker"], "inner\n");
    for (o, which) in [(&ev, "eval"), (&nat, "native")] {
        assert_eq!(code(o), 1, "{which}:\n{}", both(o));
        assert!(text(&o.stderr).contains("Uncaught error: Bad(7)"), "{which}:\n{}", both(o));
    }
    let display = "type Fault = Bad(Int)\nimpl Display[Fault] {\n  fn display(e) {\n    match e { Bad(n) => \"bad {n}\" }\n  }\n}\nfn main() ! Throw[Fault] { throw(Bad(7)) }\n";
    let (out, ee, ne) = parity_code(&t.0, "display", display, 1);
    assert_eq!(out, "");
    assert!(ee.contains("Uncaught error: bad 7"), "eval stderr:\n{ee}");
    assert!(ne.contains("Uncaught error: bad 7"), "native stderr:\n{ne}");
}

// ============================================================================
// v1.0-final H1: `Send` hint, aliased-continuation results, and the same
// runtime refusal of a smuggled continuation on both back ends
// ============================================================================

#[test]
fn final_h1_send_hint_names_the_bound() {
    let t = TempDir::new("send-hint");
    let src = "fn double_all(xs: Array[a], f: (a) -> a) -> Array[a] {\n  par_map(xs, f)\n}\n\nfn main() { () }\n";
    t.write("g.ker", src);
    let o = ker_in(&t.0, &["check", "--json", "g.ker"]);
    assert_ne!(code(&o), 0, "{}", both(&o));
    let out = text(&o.stdout);
    assert!(out.contains("\"code\": \"E_NOT_SEND\""), "{out}");
    assert!(out.contains("\"hint\": \"Add `where Send[a]` to the enclosing function's signature.\""), "{out}");
    assert!(out.contains("\"protocol\": 2"), "{out}");
    let o = ker_in(&t.0, &["check", "g.ker"]);
    assert!(both(&o).contains("hint: Add `where Send[a]` to the enclosing function's signature."), "{}", both(&o));
    // With the bound the same function checks.
    check_ok(&t.0, "bounded", &src.replace("-> Array[a] {", "-> Array[a] where Send[a] {"));
}

/// A `yield` handler of result type `Option[Int]` whose clause runs `body`.
fn yield_option_clause(body: &str) -> String {
    format!(
        "effect Yield {{ ctl yield() -> Unit }}\n\
         fn control() -> Option[Int] {{\n  handle {{\n    yield()\n    Some(7)\n  }} {{\n    yield() => {{\n      {body}\n    }}\n  }}\n}}\n\
         fn main() ! Console {{ println(show(control())) }}\n"
    )
}

#[test]
fn final_h1_captured_result_of_an_aliased_continuation_is_send() {
    let t = TempDir::new("send-alias-result");
    // `finished` is the handler's result (`Option[Int]`), not a continuation.
    let src = yield_option_clause("let k = resume\n      let finished = k(())\n      let xs = par_map([1], fn(_) { finished })\n      xs[0]");
    check_ok(&t.0, "alias_result", &src);
    assert_eq!(parity(&t.0, "alias_result", &src), "Some(7)\n");
    // As with `resume(())` written directly.
    check_ok(&t.0, "direct_result", &yield_option_clause("let finished = resume(())\n      let xs = par_map([1], fn(_) { finished })\n      xs[0]"));
    // The continuation itself is still refused.
    check_err(&t.0, "alias_itself", &yield_option_clause("let k = resume\n      let xs = par_map([1], fn(_) { k(()) })\n      xs[0]"), "E_NOT_SEND");
}

#[test]
fn final_h1_smuggled_continuation_is_refused_on_both_back_ends() {
    let t = TempDir::new("send-smuggle");
    // A destructuring `let` hides the `resume`-capturing closure from the
    // checker; native refuses it at run time, and now so does the evaluator.
    let par = "effect Yield { ctl yield() -> Unit }\n\
               fn control() -> Int {\n  handle {\n    yield()\n    7\n  } {\n    yield() => {\n      let (g, _) = (fn() { resume(()) }, 1)\n      let xs = par_map([1], fn(_) { g() })\n      xs[0]\n    }\n  }\n}\n\
               fn main() ! Console { println(show(control())) }\n";
    check_ok(&t.0, "smuggle_par", par);
    let ev = ker_in(&t.0, &["run", "--eval", "smuggle_par.ker"]);
    let nat = ker_in(&t.0, &["run", "--native-only", "--asan", "smuggle_par.ker"]);
    assert_clean_sanitizers("smuggle_par", &text(&nat.stderr));
    for (o, which) in [(&ev, "eval"), (&nat, "native")] {
        assert_eq!(code(o), 3, "{which}:\n{}", both(o));
        assert_eq!(text(&o.stdout), "", "{which}:\n{}", both(o));
        assert!(text(&o.stderr).contains("par_map: a continuation cannot cross threads"), "{which}:\n{}", both(o));
    }
    assert!(text(&ev.stderr).contains("E_CONT_THREAD"), "{}", both(&ev));
    // An empty input crosses nothing, on both.
    let empty = par.replace("par_map([1], fn(_) { g() })\n      xs[0]", "par_map([], fn(_) { g() })\n      xs.len()");
    assert_eq!(parity(&t.0, "smuggle_empty", &empty), "0\n");
    // `isolate::run` returns the refusal as a value on both.
    let iso = "effect Yield { ctl yield() -> Unit }\n\
               fn control() -> String {\n  handle {\n    yield()\n    \"seven\"\n  } {\n    yield() => {\n      let (g, _) = (fn() { resume(()) }, 1)\n      match isolate::run(fn() { g() }) {\n        Ok(v) => v,\n        Err(e) => \"{e.category}: {e.message}\",\n      }\n    }\n  }\n}\n\
               fn main() ! Console { println(control()) }\n";
    check_ok(&t.0, "smuggle_iso", iso);
    assert_eq!(parity(&t.0, "smuggle_iso", iso), "internal: the input cannot cross the isolate boundary\n");
}

/// How a thread crossing ends.
#[derive(Clone, Copy)]
enum Crossing {
    /// Both back ends print this.
    Prints(&'static str),
    /// Both back ends trap (exit 3) with this message.
    Traps(&'static str),
    /// The evaluator prints this; native code refuses the program.
    EvalOnly(&'static str),
}

/// Run one row of `thread_bound_values_never_cross_threads`.
fn crossing_ends(dir: &Path, name: &str, what: &str, src: &str, outcome: Crossing) {
    check_ok(dir, name, src);
    match outcome {
        Crossing::Prints(out) => assert_eq!(parity(dir, name, src), format!("{out}\n"), "{what}:\n{src}"),
        Crossing::Traps(msg) => {
            let (out, ee, ne) = parity_code(dir, name, src, 3);
            assert_eq!(out, "", "{what}:\n{src}");
            assert!(ee.contains(msg) && ne.contains(msg), "{what}: expected `{msg}`:\n{src}\neval:\n{ee}\nnative:\n{ne}");
        }
        Crossing::EvalOnly(out) => {
            let file = format!("{name}.ker");
            let ev = ker_in(dir, &["run", "--eval", &file]);
            assert_eq!(text(&ev.stdout), format!("{out}\n"), "{what}:\n{src}\n{}", both(&ev));
            let nat = ker_in(dir, &["run", "--native-only", &file]);
            assert!(text(&nat.stderr).contains("E_NATIVE_UNSUPPORTED"), "{what}:\n{src}\n{}", both(&nat));
        }
    }
}

/// A value bound to its thread never reaches another one, whether or not the
/// checker sees it. Each row hides a value of one kind in a closure `w`
/// behind a destructuring `let` (so only the run-time checks apply) and moves
/// `w` across one thread crossing. A continuation or a device tensor is
/// refused there on both back ends: `par_map` and the shared cells trap and
/// `isolate::run` returns `Err`. A scoped capability, a directory or a device
/// session that a pure closure captured can't be used through it, so moving
/// the closure is harmless. `task::spawn` tasks run on the group's own
/// thread. Foreign handles exist only natively, where `kt_header_mark_shared`
/// refuses them too (`runtime/test_ffi_v12.c`).
#[test]
fn thread_bound_values_never_cross_threads() {
    use Crossing::*;
    let cont = "par_map: a continuation cannot cross threads";
    // (kind, the code binding `w` and running `CROSS`, how `main` calls `run()`, its extra effects).
    let kinds = [
        ("continuation", "effect Ask { ctl ask() -> Int }\nfn run() -> Int ! {EFFS} {\n  handle { ask() + 10 } {\n    ask() => {\n      let (w, _) = (fn() { resume(5) }, 0)\n      CROSS\n    }\n  }\n}\n", "run()", ""),
        ("scoped capability", "cap effect V { get() -> Int }\nfn run() -> Int ! {EFFS} {\n  handle {\n    let (w, _) = (fn() { let _ = h; 0 }, 0)\n    CROSS\n  } as h { get() => resume(0) }\n}\n", "run()", ""),
        ("directory", "fn run() -> Int ! {ReadFS, Throw[IoError], EFFS} {\n  fs::open_read_dir(\".\", fn(dir) {\n    let (w, _) = (fn() { let _ = dir; 0 }, 0)\n    CROSS\n  })\n}\n", "handle { run() } { throw(_) => -9 }", ", ReadFS"),
        ("device session", "fn run() -> Int ! {DeviceOpen, Throw[DeviceError], EFFS} {\n  with gpu <- device::open(\"reference\")\n  let (w, _) = (fn() { let _ = gpu; 0 }, 0)\n  CROSS\n}\n", "handle { run() } { throw(_) => -9 }", ", DeviceOpen"),
        ("device tensor", "total fn x0() -> Tensor[F32, Fin[2]] { tensor::cast_f32(tensor::from_array([1.0, 2.0])) }\nfn run() -> Int ! {DeviceOpen, Throw[DeviceError], EFFS} {\n  with gpu <- device::open(\"reference\")\n  let t = device::to_device(gpu, x0())\n  let (w, _) = (fn() { let _ = t; 0 }, 0)\n  CROSS\n}\n", "handle { run() } { throw(_) => -9 }", ", DeviceOpen"),
    ];
    // (crossing, expression, outcome for a continuation, for a device tensor, what the harmless kinds print).
    let crossings = [
        ("par_map element", "par_map([w], fn(f) { f() })[0]", Traps(cont), Traps(cont), "0"),
        ("par_map capture", "par_map([1], fn(x) { w() + x })[0]", Traps(cont), Traps(cont), "1"),
        ("par_map unused capture", "par_map([1], fn(x) { let _ = w; x })[0]", Traps(cont), Traps(cont), "1"),
        ("par_map result", "len(par_map([1], fn(x) { w }))", Traps(cont), Traps(cont), "1"),
        ("nested par_map", "par_map([1, 2], fn(y) { par_map([1], fn(x) { w() + x })[0] + y })[0]", Traps(cont), Traps(cont), "2"),
        ("isolate input", "match isolate::run(fn() { w() }) { Ok(v) => v, Err(_) => -1 }", Prints("-1"), Prints("-1"), "0"),
        ("isolate result", "match isolate::run(fn() { w }) { Ok(_) => 1, Err(_) => -1 }", Prints("-1"), Prints("-1"), "1"),
        ("par_map in an isolate", "match isolate::run(fn() { par_map([1], fn(x) { w() + x })[0] }) { Ok(v) => v, Err(_) => -1 }", Prints("-1"), Prints("-1"), "1"),
        ("task capture", "{ let (r, _) = task::group(fn() { let t = task::spawn(fn() { w() }); match task::join(t) { Done(v) => v, _ => -2 } }); r }", Prints("15"), Prints("0"), "0"),
        ("task result", "{ let (r, _) = task::group(fn() { let t = task::spawn(fn() { w }); match task::join(t) { Done(_) => 1, _ => -2 } }); r }", Prints("1"), Prints("1"), "1"),
        ("shared::new", "{ let s = shared::new(w); 0 }", Traps("shared::new: the value cannot be shared"), Traps("shared::new: the value cannot be shared"), "0"),
        ("shared::swap", "{ let s = shared::new(fn() { 1 }); let _ = shared::swap(s, w); 0 }", Traps("shared::swap: "), Traps("shared::swap: "), "0"),
    ];
    let mut rows: Vec<(String, String, Crossing)> = Vec::new();
    for (kind, template, call, main_effs) in kinds {
        for (crossing, expr, on_cont, on_tensor, harmless) in crossings {
            let sync = if crossing.starts_with("shared") { ", Sync" } else { "" };
            let src = template.replace("CROSS", expr).replace(", EFFS}", &format!("{sync}}}"));
            let src = src.replace(" ! {EFFS}", if sync.is_empty() { "" } else { " ! {Sync}" });
            let src = format!("{src}fn main() ! {{Console{main_effs}{sync}}} {{ println(show({call})) }}\n");
            let outcome = match kind {
                "continuation" => on_cont,
                "device tensor" => on_tensor,
                // Native code can't yet capture a linear directory in a closure.
                "directory" => EvalOnly(harmless),
                _ => Prints(harmless),
            };
            rows.push((format!("{kind} through {crossing}"), src, outcome));
        }
    }
    // A continuation made on the other thread can't come back either.
    let made_there = "handle { ask() } { return(x) => fn() { x }, ask() => fn() { resume(1)() } }";
    let back = [
        ("par_map result", format!("println(show(len(par_map([1], fn(_) {{ {made_there} }}))))"), Traps("par_map: a result cannot cross threads")),
        ("nested par_map result", format!("println(show(par_map([1], fn(_) {{ len(par_map([1], fn(_) {{ {made_there} }})) }})))"), Traps("par_map: a result cannot cross threads")),
        // Values checked for an earlier result are not walked again; a bad one beside them still is.
        ("later par_map result beside a checked value", format!("println(show(par_map([1], fn(_) {{ let ok = [fn() {{ 7 }}]; len(par_map([0, 1], fn(i) {{ if i == 0 {{ (ok, fn() {{ 0 }}) }} else {{ (ok, {made_there}) }} }})) }})))"), Traps("par_map: a result cannot cross threads")),
        ("isolate result", format!("println(match isolate::run(fn() {{ {made_there} }}) {{ Ok(_) => \"ok\", Err(e) => \"{{e.category}}: {{e.message}}\" }})"), Prints("internal: the result cannot cross the isolate boundary")),
        ("par_map result in an isolate", format!("println(match isolate::run(fn() {{ len(par_map([1], fn(_) {{ {made_there} }})) }}) {{ Ok(_) => \"ok\", Err(e) => e.category }})"), Prints("internal")),
    ];
    for (what, body, outcome) in back {
        rows.push((format!("a continuation made on the other side, through {what}"), format!("effect Ask {{ ctl ask() -> Int }}\nfn main() ! Console {{\n  {body}\n}}\n"), outcome));
    }
    // Results that can't hold a function are not walked at all.
    let table = "fn main() ! Console {\n  println(show(par_map([0], fn(n) {\n    let ids = array::range(0, n + 3000)\n    let table = ids.map(fn(i) { (i, i + 1) })\n    par_map(ids, fn(_) { table })[0][1].1\n  })))\n}\n";
    rows.push(("one table as every nested par_map result".into(), table.into(), Prints("[2]")));
    let t = TempDir::new("thread-bound");
    std::thread::scope(|s| {
        for (part, chunk) in rows.chunks(rows.len().div_ceil(4)).enumerate() {
            let dir = &t.0;
            s.spawn(move || {
                for (i, (what, src, outcome)) in chunk.iter().enumerate() {
                    crossing_ends(dir, &format!("p{part}_{i}"), what, src, *outcome);
                }
            });
        }
    });
}

#[test]
fn top_level_let_initializers_may_use_hofs_handles_and_tensors() {
    let t = TempDir::new("globals");
    // Dict/SortedDict/Set literals, HOFs, direct closure calls, local handles
    // (tail, abort, multi-shot, finally), captured local var, tensors/AD, and
    // par_map reading initialized globals.
    let src = r#"
use std::list::{List, Cons, Nil}
use std::tensor
use std::ad

effect Ask { ask() -> Int }
effect Choose { multi choose() -> Bool }

fn inc(x: Int) -> Int { x + 1 }

struct Tag { n: Int }
impl Ord[Tag] {
  fn cmp(a, b) {
    let f = fn(t: Tag) { t.n }
    cmp(f(a), f(b))
  }
}

let d: Dict[String, Int] = ["a": 1, "b": 2]
let empty_d: Dict[String, Int] = [:]
let sd: SortedDict[String, Int] = sorted_dict::from_array([("k", 9)])
let st: Set[Int] = set::from_array([3, 1, 3])
let mapped: Array[Int] = map([1, 2, 3], fn(x) { x + 10 })
let tabs: Array[Int] = tabulate(4, fn(i) { i * i })
let lst: List[Int] = to_list([5, 6])
let direct_call: Int = (fn() { 42 })()
let nested_d: Dict[String, Dict[String, Int]] = ["outer": ["inner": 77]]
let tail_h: Int = handle { ask() + 1 } { ask() => resume(40) }
let abort_h: Result[Int, String] = attempt(fn() { throw("nope"); 0 })
let multi_h: Array[Int] = handle {
  if choose() { [1] } else { [2] }
} {
  choose() => resume(true) ++ resume(false)
}
let fin_h: Int = {
  var log = 0
  let v = handle {
    log += 10
    ask()
  } {
    ask() => resume(5),
    finally => { log += 1 },
  }
  v + log
}
let cap_var: Int = {
  var s = 0
  let bump = fn() { s += 3 }
  bump()
  bump()
  s
}
let tcomp: Tensor[Int, Fin[3]] = [i => ix::ordinal(i) * 2]
let grad_v: Float = ad::grad(fn(x: Float) { x * x })(3.0)
let sized_sum: Int = {
  with ts <- tensor::sized([10, 20, 30])
  sum(for i => ts[i])
}
let map_before_multi: Array[Int] = {
  let a = map([1, 2], fn(x) { x + 1 })
  handle {
    if choose() { a } else { [9] }
  } {
    choose() => resume(true) ++ resume(false)
  }
}
let sorted_tags: Array[Tag] = sort([Tag { n: 3 }, Tag { n: 1 }, Tag { n: 2 }])
let stored_eff: () -> Int ! Ask = fn() { ask() + 2 }
let stored_ref: (Int) -> Int = inc

fn main() ! Console {
  // Also use `map` with a yielding closure in `main`, sharing `map` with global `mapped`.
  let in_main = handle {
    map([1, 2], fn(x) { if choose() { x } else { 0 - x } })
  } {
    choose() => resume(true) ++ resume(false)
  }
  let par_vals = par_map([0, 1], fn(i) {
    d.get_or("a", 0) + mapped[i] + tabs[i]
  })
  let from_stored = handle { stored_eff() } { ask() => resume(9) }
  println("{d.get_or("a", 0)} {empty_d.len()} {sd.get_or("k", 0)} {st.len()}")
  println("{mapped} {tabs} {lst} {direct_call}")
  println("{nested_d.get_or("outer", [:]).get_or("inner", 0)} {tail_h} {abort_h} {multi_h}")
  println("{fin_h} {cap_var} {tcomp[2]} {grad_v} {sized_sum}")
  println("{map_before_multi} {in_main} {par_vals}")
  println("{sorted_tags[0].n} {from_stored} {stored_ref(5)}")
}
"#;
    let out = parity(&t.0, "globals_all", src);
    assert_eq!(
        out,
        "1 0 9 2\n[11, 12, 13] [0, 1, 4, 9] Cons(5, Cons(6, Nil)) 42\n77 41 Err(\"nope\") [1, 2]\n16 6 4 6.0 60\n[2, 3, 9] [1, 2, 1, -2, -1, 2, -1, -2] [12, 14]\n1 11 6\n"
    );

    // Unused pure global in an imported module must not break native builds.
    t.write("consts.ker", "pub let unused_d: Dict[String, Int] = [\"a\": 1]\npub let used_x: Int = 7\n");
    let use_mod = "use consts\nfn main() ! Console { println(show(consts::used_x)) }\n";
    assert_eq!(parity(&t.0, "unused_mod_global", use_mod), "7\n");
}

#[test]
fn trait_methods_over_an_associated_type_take_generic_arguments() {
    let t = TempDir::new("assoc-method");
    let src = r#"
type Bag = Bag(Int)
type Wrap[t] = Wrap(t)
type PairBox = PairBox(String, Int)

trait Coll[a] {
  type Item
  fn combine(c: a, init: b, f: (b, Item) -> b) -> b
  fn id_b(c: a, x: b) -> b
}

impl Coll[Bag] {
  type Item = Int
  fn combine(c, init, f) {
    match c { Bag(n) => f(init, n) }
  }
  fn id_b(c, x) {
    match c { Bag(_) => x }
  }
}

impl Coll[Wrap[t]] {
  type Item = t
  fn combine(c, init, f) {
    match c { Wrap(v) => f(init, v) }
  }
  fn id_b(c, x) {
    match c { Wrap(_) => x }
  }
}

trait PairLike[a] {
  type K
  type V
  fn fold_kv(p: a, init: b, f: (b, K, V) -> b) -> b
}

impl PairLike[PairBox] {
  type K = String
  type V = Int
  fn fold_kv(p, init, f) {
    match p { PairBox(k, v) => f(init, k, v) }
  }
}

trait SubColl[a] : Coll[a] {
  fn sub_fold(c: a, init: b, f: (b, Item) -> b) -> b
}

impl SubColl[Bag] {
  fn sub_fold(c, init, f) {
    combine(c, init, f)
  }
}

fn main() ! Console {
  let r1: String = combine(Bag(42), "val=", fn(acc: String, n: Int) { acc ++ show(n) })
  let r2: String = id_b(Bag(1), "kept")
  let r3: Int = combine(Wrap("abc"), 10, fn(acc: Int, s: String) { acc + str::len(s) })
  let r4: String = fold_kv(PairBox("k", 7), "p:", fn(acc: String, k: String, v: Int) { "{acc}{k}={v}" })
  let r5: String = sub_fold(Bag(9), "sub=", fn(acc: String, n: Int) { acc ++ show(n) })
  println("{r1} {r2} {r3} {r4} {r5}")
}
"#;
    assert_eq!(
        parity(&t.0, "assoc_generic_method", src),
        "val=42 kept 13 p:k=7 sub=9\n"
    );
}

#[test]
fn row_polymorphic_record_functions_run_on_both_backends() {
    let t = TempDir::new("row-poly-rec");
    let src = r#"
fn get_x(r: { x: Int | rest }) -> Int {
  r.x
}

fn get_val(r: { v: a | rest }) -> a {
  r.v
}

fn bump_x(r: { x: Int | rest }) -> { x: Int | rest } {
  { ..r, x: r.x + 1 }
}

fn match_x(r: { x: Int | rest }) -> Int {
  match r {
    { x, .. } => x,
  }
}

fn add_xy(r: { x: Int, y: Int | rest }) -> Int {
  get_x(r) + r.y
}

type Tag = Tag(Int)

trait Picker[a] {
  fn pick_x(self: a, r: { x: Int | rest }) -> Int
  fn pick_plus(self: a, r: { x: Int | rest }) -> Int {
    pick_x(self, r) + 1
  }
}

impl Picker[Tag] {
  fn pick_x(self, r) {
    match self { Tag(k) => k + r.x }
  }
}

fn main() ! Console {
  let a = get_x({ a: "hello", x: 42 })
  let b = get_x({ x: 7, z: true })
  let c = get_x({ x: 5 })
  let d = get_x({ z: false, a: "bye", x: 9 }) + get_x({ a: "ok", x: 3, z: true })
  let s: String = get_val({ k: 1, v: "hi" ++ "!" })
  let u = bump_x({ label: "dyn:" ++ "ok", x: 10 })
  let m = match_x({ flag: true, x: 13 })
  let xy = add_xy({ tag: "t", x: 4, y: 6 })
  let xs = map([{ a: "p", x: 1 }, { a: "q", x: 2 }], get_x)
  let t1 = pick_x(Tag(100), { extra: "e", x: 5 })
  let t2 = pick_plus(Tag(100), { flag: true, x: 5 })
  fn local_x(r: { x: Int | rest }) -> Int { r.x }
  let lx = local_x({ p: "a", x: 8 }) + local_x({ x: 9, q: false })
  println("{a} {b} {c} {d} {s} {u.label}:{u.x} {m} {xy} {show(xs)} {t1} {t2} {lx}")
}
"#;
    assert_eq!(
        parity(&t.0, "row_poly_records", src),
        "42 7 5 12 hi! dyn:ok:11 13 10 [1, 2] 105 106 17\n"
    );
}

// ============================================================================
// `var_scope` / `with_crossing` escape payload unboxing
// ============================================================================

#[test]
fn escapes_from_var_scopes_and_with_blocks_unbox_their_payload_per_arm() {
    let t = TempDir::new("escape-payload");

    // 1. A `total fn` with `break` and `return` inside an `Int`-typed `var_scope`.
    let break_and_return = "total fn f() -> Int {\n\
                 \x20 var acc = 0\n\
                 \x20 for i in range(0, 5) {\n\
                 \x20   let v: Int = {\n\
                 \x20     var x = i\n\
                 \x20     let g = fn() { x += 1 }\n\
                 \x20     g()\n\
                 \x20     if i == 1 { break }\n\
                 \x20     if i == 3 { return 99 }\n\
                 \x20     x\n\
                 \x20   }\n\
                 \x20   acc += v\n\
                 \x20 }\n\
                 \x20 acc\n\
                 }\n\
                 fn main() ! Console { println(show(f())) }\n";
    assert_eq!(parity(&t.0, "break_and_return", break_and_return), "1\n");

    // 2. `with_crossing` in a non-Unit block with `break`, `continue`, and `return`.
    let with_non_unit = "fn wrap(x: Int, k: (Int) -> a ! e) -> a ! e { k(x + 1) }\n\
                         fn run_with(stop: Int, ret_at: Int) -> Int {\n\
                           var acc = 0\n\
                           for i in range(0, 6) {\n\
                             let v: Int = {\n\
                               with w <- wrap(i)\n\
                               if i == 1 { continue }\n\
                               if i == stop { break }\n\
                               if i == ret_at { return 99 }\n\
                               w\n\
                             }\n\
                             acc += v\n\
                           }\n\
                           acc\n\
                         }\n\
                         fn main() ! Console {\n\
                           println(show((run_with(2, 4), run_with(5, 3), run_with(9, 9))))\n\
                         }\n";
    assert_eq!(parity(&t.0, "with_non_unit", with_non_unit), "(1, 99, 19)\n");

    // 3. `break`/`continue` without `return` inside non-Unit `var_scope` and `with_crossing`
    //    (both scalar `Int` and heap `String` block types).
    let no_return_non_unit = "fn wrap(x: Int, k: (Int) -> a ! e) -> a ! e { k(x + 1) }\n\
                              fn var_no_ret() -> (Int, String) {\n\
                                var acc = 0\n\
                                var out = \"\"\n\
                                for i in range(0, 5) {\n\
                                  let v: Int = {\n\
                                    var x = i\n\
                                    let g = fn() { x += 1 }\n\
                                    g()\n\
                                    if i == 1 { continue }\n\
                                    if i == 3 { break }\n\
                                    x\n\
                                  }\n\
                                  let s: String = {\n\
                                    var tag = \"v\"\n\
                                    let h = fn() { tag = tag ++ show(i) }\n\
                                    h()\n\
                                    if i == 2 { continue }\n\
                                    tag\n\
                                  }\n\
                                  acc += v\n\
                                  out = out ++ s\n\
                                }\n\
                                (acc, out)\n\
                              }\n\
                              fn with_no_ret() -> (Int, String) {\n\
                                var acc = 0\n\
                                var out = \"\"\n\
                                for i in range(0, 5) {\n\
                                  let v: Int = {\n\
                                    with w <- wrap(i)\n\
                                    if i == 1 { continue }\n\
                                    if i == 3 { break }\n\
                                    w\n\
                                  }\n\
                                  let s: String = {\n\
                                    with w <- wrap(i)\n\
                                    if i == 2 { break }\n\
                                    \"w\" ++ show(w)\n\
                                  }\n\
                                  acc += v\n\
                                  out = out ++ s\n\
                                }\n\
                                (acc, out)\n\
                              }\n\
                              fn main() ! Console { println(show((var_no_ret(), with_no_ret()))) }\n";
    assert_eq!(parity(&t.0, "no_return_non_unit", no_return_non_unit), "((1, \"v0\"), (1, \"w1\"))\n");

    // 4. `return expr` from a `Unit`-typed `var_scope` or `with_crossing` block
    //    compiles natively.
    let ret_from_unit = "fn wrap(x: Int, k: (Int) -> a ! e) -> a ! e { k(x + 10) }\n\
                         fn from_with_unit() -> Int {\n\
                           for i in range(0, 6) {\n\
                             with v <- wrap(i)\n\
                             if i == 3 { return v }\n\
                           }\n\
                           -1\n\
                         }\n\
                         fn from_var_unit() -> String {\n\
                           for i in range(0, 6) {\n\
                             var label = \"item\"\n\
                             let g = fn() { label = label ++ \"-\" ++ show(i) }\n\
                             g()\n\
                             if i == 2 { return label }\n\
                           }\n\
                           \"none\"\n\
                         }\n\
                         fn main() ! Console { println(show((from_with_unit(), from_var_unit()))) }\n";
    assert_eq!(parity(&t.0, "ret_from_unit", ret_from_unit), "(13, \"item-2\")\n");

    // 5. Mismatched function return type vs block type: `return` (Unit) from Int block,
    //    and `return String` from Int block.
    let mismatched_ret = "fn wrap(x: Int, k: (Int) -> a ! e) -> a ! e { k(x * 2) }\n\
                          fn ret_unit_from_int(limit: Int) -> Unit ! Console {\n\
                            for i in range(0, 5) {\n\
                              let v: Int = {\n\
                                var x = i\n\
                                let g = fn() { x += 1 }\n\
                                g()\n\
                                if i == limit { return }\n\
                                x\n\
                              }\n\
                              println(show(v))\n\
                            }\n\
                          }\n\
                          fn ret_str_from_int(hit: Int) -> String {\n\
                            var total = 0\n\
                            for i in range(0, 5) {\n\
                              let v: Int = {\n\
                                with w <- wrap(i)\n\
                                if i == hit { return \"hit:\" ++ show(w) }\n\
                                w\n\
                              }\n\
                              total += v\n\
                            }\n\
                            \"sum:\" ++ show(total)\n\
                          }\n\
                          fn main() ! Console {\n\
                            ret_unit_from_int(2)\n\
                            println(ret_str_from_int(3))\n\
                            println(ret_str_from_int(9))\n\
                          }\n";
    assert_eq!(parity(&t.0, "mismatched_ret", mismatched_ret), "1\n2\nhit:6\nsum:20\n");

    // 6. Nested `var_scope` + `with_crossing` escaping across multiple layers with live heap values.
    let nested = "fn wrap(x: Int, k: (Int) -> a ! e) -> a ! e { k(x + 1) }\n\
                  fn nested_escapes(mode: Int) -> String {\n\
                    var outer = \"start\"\n\
                    let touch = fn() { outer = outer ++ \"!\" }\n\
                    touch()\n\
                    for i in range(0, 5) {\n\
                      let v: Int = {\n\
                        var inner = i\n\
                        let bump_inner = fn() { inner += 10 }\n\
                        bump_inner()\n\
                        let u: String = {\n\
                          with w <- wrap(inner)\n\
                          let live_tmp = \"tmp-\" ++ show(w)\n\
                          if mode == 0 and i == 1 { break }\n\
                          if mode == 1 and i == 1 { continue }\n\
                          if mode == 2 and i == 2 { return outer ++ \"|\" ++ live_tmp }\n\
                          live_tmp\n\
                        }\n\
                        outer = outer ++ \":\" ++ u\n\
                        inner\n\
                      }\n\
                      let _ = v\n\
                    }\n\
                    outer\n\
                  }\n\
                  fn main() ! Console {\n\
                    println(nested_escapes(0))\n\
                    println(nested_escapes(1))\n\
                    println(nested_escapes(2))\n\
                  }\n";
    assert_eq!(
        parity(&t.0, "nested_escapes", nested),
        "start!:tmp-11\nstart!:tmp-11:tmp-13:tmp-14:tmp-15\nstart!:tmp-11:tmp-12|tmp-13\n"
    );

    // 7. Unconditionally escaping (`Never`-typed) `var_scope` block and outer `var` writeback on escape.
    let never_and_writeback = "fn wrap(x: Int, k: (Int) -> a ! e) -> a ! e { k(x + 1) }\n\
                               fn never_tail(flag: Bool) -> Int {\n\
                                 var seen = 0\n\
                                 for i in range(0, 5) {\n\
                                   let _: Int = {\n\
                                     var x = i\n\
                                     let g = fn() { x += 10; seen += x }\n\
                                     g()\n\
                                     if flag { break } else { return seen + 100 }\n\
                                   }\n\
                                 }\n\
                                 seen\n\
                               }\n\
                               fn writeback_on_with_break() -> Int {\n\
                                 var acc = 0\n\
                                 for i in range(0, 5) {\n\
                                   let v: Int = {\n\
                                     with w <- wrap(i)\n\
                                     acc += w\n\
                                     if i == 2 { break }\n\
                                     w\n\
                                   }\n\
                                   let _ = v\n\
                                 }\n\
                                 acc\n\
                               }\n\
                               fn main() ! Console {\n\
                                 println(show((never_tail(true), never_tail(false), writeback_on_with_break())))\n\
                               }\n";
    assert_eq!(parity(&t.0, "never_and_writeback", never_and_writeback), "(10, 110, 6)\n");
}

#[test]
fn user_index_and_index_set_impls_serve_indexing() {
    let t = TempDir::new("user-index");
    let src = r#"
struct Pair { a: Int, b: Int }
impl Index[Pair] {
  type Key = Int
  type Val = Int
  fn index(p, k) { if k == 0 { p.a } else { p.b } }
  fn has(p, k) { k == 0 or k == 1 }
}
impl IndexSet[Pair] {
  fn set_at(p, k, v) { if k == 0 { Pair { a: v, b: p.b } } else { Pair { a: p.a, b: v } } }
}

struct Grid[a] { val: a }
impl Index[Grid[a]] {
  type Key = Int
  type Val = a
  fn index(g, k) { g.val }
  fn has(g, k) { true }
}
impl IndexSet[Grid[a]] {
  fn set_at(g, k, v) { Grid { val: v } }
}

struct MyMap[k, v] { v: v }
impl Index[MyMap[k, v]] {
  type Key = k
  type Val = v
  fn index(m, k) { m.v }
  fn has(m, k) { true }
}

struct WrapPair { p: Pair }

total fn get_pair(p: Pair, k: Int) -> Int {
  if p.has(k) { p[k] } else { -1 }
}

total fn get_map(m: MyMap[String, Int]) -> Int {
  if m.has("a") { m["a"] } else { 0 }
}

fn poly_get(c: a, k: a::Key) -> a::Val where Index[a] {
  c[k]
}

fn poly_set(c: a, k: a::Key, v: a::Val) -> a where IndexSet[a] {
  var x = c
  x[k] = v
  x
}

fn main() ! Console {
  var p = Pair { a: 7, b: 9 }
  let r0 = p[0]
  p[1] = 20
  p[0] += 3
  let r1 = p[0] + p[1]

  var g = Grid { val: 42 }
  let g0 = g[0]
  g[0] = 55
  let g1 = g[0]

  var w = WrapPair { p: Pair { a: 1, b: 2 } }
  w.p[0] = 10
  w.p[1] += 5
  let wr = w.p[0] + w.p[1]

  let m = MyMap { v: 99 }
  let mr = get_map(m)
  let pr = get_pair(p, 1)

  let pg = poly_get(p, 0) + poly_get(g, 0) + poly_get([100], 0)
  let ps = poly_set(p, 0, 5)[0]
  let gs = poly_set(Grid { val: "hi" }, 0, "ok")[0]

  println("{r0} {r1} {g0} {g1} {wr} {mr} {pr} {pg} {ps} {gs}")
}
"#;
    assert_eq!(
        parity(&t.0, "user_index", src),
        "7 30 42 55 17 99 20 165 5 ok\n"
    );
    let vp = ker_in(&t.0, &["run", "--eval", "--contracts=verify-proved", "user_index.ker"]);
    assert_eq!(code(&vp), 0, "verify-proved eval failed:\n{}", both(&vp));
    assert_eq!(program_output(&text(&vp.stdout)), "7 30 42 55 17 99 20 165 5 ok\n");
}

#[test]
fn return_polymorphic_default_methods_run_on_both_backends() {
    let t = TempDir::new("return-poly-default");
    let src = r#"
trait Default[a] {
  fn default() -> a
  fn default2() -> a { default() }
  fn default_array(n: Int) -> Array[a] { tabulate(n, fn(_) { default() }) }
  fn pair_with(x: b) -> (a, b) { (default(), x) }
}

impl Default[Int] {
  fn default() { 7 }
}

impl Default[String] {
  fn default() { "ok" }
}

fn main() ! Console {
  let x: Int = default2()
  let s: String = default2()
  let xs: Array[Int] = default_array(3)
  let ss: Array[String] = default_array(2)
  let p: (Int, String) = pair_with("hi")
  let q: (String, Int) = pair_with(9)
  println("{x + 1} {s} {xs[0] + xs[2]} {ss[1]} {p.0}:{p.1} {q.0}:{q.1}")
}
"#;
    assert_eq!(
        parity(&t.0, "return_poly_default", src),
        "8 ok 14 ok 7:hi ok:9\n"
    );
}

#[test]
fn associated_types_named_only_in_where_clauses_resolve() {
    let t = TempDir::new("where-only-assoc");
    let src = r#"
trait Make[a] {
  type Out
  fn make(x: a) -> Out
}

trait Score[b] {
  fn score(x: b) -> Int
}

struct Seed { n: Int }
struct Mid { s: String }
struct Final { k: Int }

impl Make[Seed] {
  type Out = Mid
  fn make(x) { Mid { s: "abc" } }
}

impl Make[Mid] {
  type Out = Final
  fn make(x) { Final { k: str::len(x.s) * 10 } }
}

impl Score[Mid] {
  fn score(x) { str::len(x.s) }
}

impl Score[Final] {
  fn score(x) { x.k }
}

fn elem_len(c: a, k: a::Key) -> Int where Index[a], Len[a::Val] {
  len(c.index(k))
}

fn show_at(c: a, k: a::Key) -> String where Index[a], Show[a::Val] {
  show(c.index(k))
}

fn run_score(x: a) -> Int where Make[a], Score[a::Out] {
  score(make(x))
}

fn run_two_step(x: a) -> Int where Make[a, Out = b], Make[b], Score[b::Out] {
  score(make(make(x)))
}

trait Peek[a] {
  type Item
  fn peek(self: a) -> Item
  fn render(self: a, x: Item) -> String
  fn peek_text(self: a) -> String { render(self, peek(self)) }
}

struct Tag { n: Int }

struct Holder { item: Tag }
impl Peek[Holder] {
  type Item = Tag
  fn peek(h) { h.item }
  fn render(h, t) { "T" ++ show(t.n) }
}

fn main() ! Console {
  let l1 = elem_len(["hello", "world"], 0) + 1
  let d: Dict[String, Array[Int]] = ["a": [1, 2, 3]]
  let l2 = elem_len(d, "a")
  let s1 = show_at([42], 0)
  let sc1 = run_score(Seed { n: 1 })
  let sc2 = run_two_step(Seed { n: 1 })
  let pk = peek_text(Holder { item: Tag { n: 7 } })
  println("{l1} {l2} {s1} {sc1} {sc2} {pk}")
}
"#;
    assert_eq!(
        parity(&t.0, "where_only_assoc", src),
        "6 3 42 3 30 T7\n"
    );
}

#[test]
fn builtin_iterables_support_iter_and_next() {
    let t = TempDir::new("builtin-iter");
    let src = r#"
use std::list::{Cons, Nil}

fn collect_sum(c: a) -> Int where Iterable[a, Iter = it], Iterator[it, Item = Int] {
  var cur = iter(c)
  var acc = 0
  while true {
    match next(cur) {
      Some((x, rest)) => {
        acc += x
        cur = rest
      }
      None => break,
    }
  }
  acc
}

fn first_item(c: a) -> Option[x] where Iterable[a, Iter = it], Iterator[it, Item = x] {
  match next(iter(c)) {
    Some((v, _)) => Some(v),
    None => None,
  }
}

struct Bag { xs: Array[Int] }
impl Iterable[Bag] {
  type Item = Int
  type Iter = Cursor[Array[Int]]
  fn iter(b) { iter(b.xs) }
}

fn main() ! Console {
  let a_sum = collect_sum([10, 20, 30])
  let empty_first: Option[Int] = first_item([])
  let l_sum = collect_sum(Cons(1, Cons(2, Cons(3, Nil))))
  let d = ["a": 4, "b": 6]
  var dit = iter(d)
  var d_sum = 0
  while true {
    match next(dit) {
      Some(((_, v), rest)) => {
        d_sum += v
        dit = rest
      }
      None => break,
    }
  }
  let sd = sorted_dict::from_array([("b", 2), ("a", 1)])
  let sd_first = match next(iter(sd)) {
    Some(((k, v), rest)) => match next(rest) {
      Some(((k2, v2), rest2)) => match next(rest2) {
        None => "{k}={v},{k2}={v2}",
        Some(_) => "extra",
      },
      None => "short",
    },
    None => "none",
  }
  let s_sum = collect_sum(set::from_array([5, 7]))
  let mk = iter
  let step = next
  let fc = match step(mk([99])) {
    Some((x, _)) => x,
    None => -1,
  }
  var bag_sum = 0
  for x in (Bag { xs: [2, 3, 4] }) {
    bag_sum += x
  }
  println("{a_sum} {show(empty_first)} {l_sum} {d_sum} {sd_first} {s_sum} {fc} {bag_sum}")
}
"#;
    assert_eq!(
        parity(&t.0, "builtin_iter", src),
        "60 None 6 10 a=1,b=2 12 99 9\n"
    );
}

#[test]
fn format_specs_use_display_and_hide_opaque_fields() {
    let t = TempDir::new("fmt-display");
    t.write(
        "secret_mod.ker",
        r#"
pub opaque struct DispSecret { token: String }
impl Display[DispSecret] {
  fn display(self) -> String { "<redacted-display>" }
}

pub opaque struct BothSecret { token: String }
impl Show[BothSecret] {
  fn show(self) -> String { "<redacted-show>" }
}
impl Display[BothSecret] {
  fn display(self) -> String { "<redacted-display>" }
}

pub fn make_disp() -> DispSecret { DispSecret { token: "DISP_TOP_SECRET" } }
pub fn make_both() -> BothSecret { BothSecret { token: "BOTH_TOP_SECRET" } }
"#,
    );
    let src = r#"
use secret_mod

opaque struct LocalSecret { token: String }
impl Display[LocalSecret] {
  fn display(self) -> String { "<redacted>" }
}

fn fmt_pad(x: a) -> String where Display[a] {
  "{x:>12}"
}

fn main() ! Console {
  let ls = LocalSecret { token: "LOCAL_TOP_SECRET" }
  let ds = secret_mod::make_disp()
  let bs = secret_mod::make_both()
  let arr_s = show([bs])
  let n = 42
  let f = 3.5
  println("local={ls:>12}")
  println("disp={ds:>20}")
  println("both={bs:>20} arr={arr_s} arrfmt={[bs]:>18}")
  println("poly={fmt_pad(ls)}|{fmt_pad(n)}")
  println("prim={n:04d}|{f:.2f}|{true:>5}")
}
"#;
    let out = parity(&t.0, "fmt_display", src);
    assert!(!out.contains("TOP_SECRET"), "leaked opaque fields:\n{out}");
    assert_eq!(
        out,
        "local=  <redacted>\n\
disp=  <redacted-display>\n\
both=  <redacted-display> arr=[<redacted-show>] arrfmt= [<redacted-show>]\n\
poly=  <redacted>|          42\n\
prim=0042|3.50| true\n"
    );
}

#[test]
fn specialization_keys_distinguish_float_widths_enums_nested_types_and_devices() {
    let t = TempDir::new("mono-keys");

    // 1. `tensor::to_bytes` keeps each float width's dtype.
    let trap_src = r#"
total fn wrap(x: a) -> Tensor[a, Fin[2]] {
  tensor::full(x)
}

total fn check_both(a: F32, b: F16, c: BF16) -> (Tensor[F16, Fin[2]], Int, Int, Int) {
  let t32: Tensor[F32, Fin[2]] = wrap(a)
  let t16: Tensor[F16, Fin[2]] = wrap(b)
  let tb16: Tensor[BF16, Fin[2]] = wrap(c)
  (t16 + tensor::ones(), len(tensor::to_bytes(t32)), len(tensor::to_bytes(t16)), len(tensor::to_bytes(tb16)))
}

fn main() ! Console {
  let x32: F32 = 1.0
  let o16: Tensor[F16, Fin[1]] = tensor::ones()
  let ob16: Tensor[BF16, Fin[1]] = tensor::ones()
  let (sum16, n32, n16, nb16) = check_both(x32, o16[0], ob16[0])
  println("{show(sum16)} {n32},{n16},{nb16}")
}
"#;
    assert_eq!(parity(&t.0, "float_widths", trap_src), "tensor([2.0, 2.0]) 8,4,4\n");

    // 2. Default methods + nested containers (Option, Array, Tuple, Record, Fn).
    let trait_nested_src = r#"
trait Tag[a] {
  fn tag(x: a) -> String
  fn tagged(x: a) -> String { "[" ++ tag(x) ++ "]" }
}

impl Tag[F32] { fn tag(x: F32) -> String = "F32" }
impl Tag[F16] { fn tag(x: F16) -> String = "F16" }
impl Tag[BF16] { fn tag(x: BF16) -> String = "BF16" }

struct Boxed[a] { v: a }
impl Tag[Boxed[F32]] { fn tag(x: Boxed[F32]) -> String = "BoxF32" }
impl Tag[Boxed[F16]] { fn tag(x: Boxed[F16]) -> String = "BoxF16" }
impl Tag[Boxed[BF16]] { fn tag(x: Boxed[BF16]) -> String = "BoxBF16" }

impl Tag[Option[F32]] { fn tag(x: Option[F32]) -> String = "OptF32" }
impl Tag[Option[F16]] { fn tag(x: Option[F16]) -> String = "OptF16" }
impl Tag[Array[F32]] { fn tag(x: Array[F32]) -> String = "ArrF32" }
impl Tag[Array[BF16]] { fn tag(x: Array[BF16]) -> String = "ArrBF16" }
impl Tag[(F32, Int)] { fn tag(x: (F32, Int)) -> String = "TupF32" }
impl Tag[(F16, Int)] { fn tag(x: (F16, Int)) -> String = "TupF16" }
impl Tag[(F32) -> Int] { fn tag(x: (F32) -> Int) -> String = "FnF32" }
impl Tag[(F16) -> Int] { fn tag(x: (F16) -> Int) -> String = "FnF16" }

struct RecWrap[a] { r: a }
impl Tag[RecWrap[{ v: F32 }]] { fn tag(x: RecWrap[{ v: F32 }]) -> String = "RecF32" }
impl Tag[RecWrap[{ v: F16 }]] { fn tag(x: RecWrap[{ v: F16 }]) -> String = "RecF16" }

fn show_tag(x: a) -> String where Tag[a] { tag(x) }
fn show_def(x: a) -> String where Tag[a] { tagged(x) }
fn call_wrap(f: (a) -> String, x: a) -> String { f(x) }

fn main() ! Console {
  let x32: F32 = 1.0
  let o16: Tensor[F16, Fin[1]] = tensor::ones()
  let ob16: Tensor[BF16, Fin[1]] = tensor::ones()
  let x16: F16 = o16[0]
  let xb16: BF16 = ob16[0]
  let f32_fn: (F32) -> Int = fn(_: F32) { 1 }
  let f16_fn: (F16) -> Int = fn(_: F16) { 2 }
  println("{show_tag(x32)},{show_tag(x16)},{show_tag(xb16)}")
  println("{show_def(x32)},{show_def(x16)},{show_def(xb16)}")
  println("{call_wrap(tag, x32)},{call_wrap(tag, x16)},{call_wrap(tag, xb16)}")
  println("{show_tag(Boxed { v: x32 })},{show_tag(Boxed { v: x16 })},{show_tag(Boxed { v: xb16 })}")
  println("{show_tag(Some(x32))},{show_tag(Some(x16))},{show_tag([x32])},{show_tag([xb16])}")
  println("{show_tag((x32, 1))},{show_tag((x16, 1))},{show_tag(f32_fn)},{show_tag(f16_fn)}")
  println("{show_tag(RecWrap { r: { v: x32 } })},{show_tag(RecWrap { r: { v: x16 } })}")
}
"#;
    assert_eq!(
        parity(&t.0, "trait_nested", trait_nested_src),
        "F32,F16,BF16\n\
[F32],[F16],[BF16]\n\
F32,F16,BF16\n\
BoxF32,BoxF16,BoxBF16\n\
OptF32,OptF16,ArrF32,ArrBF16\n\
TupF32,TupF16,FnF32,FnF16\n\
RecF32,RecF16\n"
    );

    // 3. Tuples/nested enum tensor shapes.
    let enum_shapes_src = r#"
type Color = Red | Blue derive(Ix)
type Side = Left | Right derive(Ix)

trait Tag[a] {
  fn tag(x: a) -> String
  fn tagged(x: a) -> String { "<" ++ tag(x) ++ ">" }
}

impl Tag[Tensor[Float, Color]] { fn tag(x: Tensor[Float, Color]) -> String = "Color" }
impl Tag[Tensor[Float, Side]] { fn tag(x: Tensor[Float, Side]) -> String = "Side" }
impl Tag[Tensor[Float, (Color,)]] { fn tag(x: Tensor[Float, (Color,)]) -> String = "TupColor" }
impl Tag[Tensor[Float, Fin[2]]] { fn tag(x: Tensor[Float, Fin[2]]) -> String = "Fin2" }
impl Tag[Tensor[Float, (Color, Side)]] { fn tag(x: Tensor[Float, (Color, Side)]) -> String = "CS" }
impl Tag[Tensor[Float, (Side, Color)]] { fn tag(x: Tensor[Float, (Side, Color)]) -> String = "SC" }
impl Tag[Tensor[Float, (Fin[2], Color)]] { fn tag(x: Tensor[Float, (Fin[2], Color)]) -> String = "F2C" }
impl Tag[Tensor[Float, (Fin[2], Side)]] { fn tag(x: Tensor[Float, (Fin[2], Side)]) -> String = "F2S" }
impl Tag[Option[Tensor[Float, Color]]] { fn tag(x: Option[Tensor[Float, Color]]) -> String = "OptColor" }
impl Tag[Option[Tensor[Float, Side]]] { fn tag(x: Option[Tensor[Float, Side]]) -> String = "OptSide" }

fn show_tag(x: a) -> String where Tag[a] { tag(x) }
fn show_def(x: a) -> String where Tag[a] { tagged(x) }

fn main() ! Console {
  let tc: Tensor[Float, Color] = tensor::ones()
  let ts: Tensor[Float, Side] = tensor::ones()
  let ttc: Tensor[Float, (Color,)] = tensor::ones()
  let tf2: Tensor[Float, Fin[2]] = tensor::ones()
  let tcs: Tensor[Float, (Color, Side)] = tensor::ones()
  let tsc: Tensor[Float, (Side, Color)] = tensor::ones()
  let tf2c: Tensor[Float, (Fin[2], Color)] = tensor::ones()
  let tf2s: Tensor[Float, (Fin[2], Side)] = tensor::ones()
  println("{show_tag(tc)},{show_tag(ts)},{show_tag(ttc)},{show_tag(tf2)}")
  println("{show_def(tc)},{show_def(ts)}")
  println("{show_tag(tcs)},{show_tag(tsc)},{show_tag(tf2c)},{show_tag(tf2s)}")
  println("{show_tag(Some(tc))},{show_tag(Some(ts))}")
}
"#;
    assert_eq!(
        parity(&t.0, "enum_shapes", enum_shapes_src),
        "Color,Side,TupColor,Fin2\n\
<Color>,<Side>\n\
CS,SC,F2C,F2S\n\
OptColor,OptSide\n"
    );

    // 4. DeviceTensor with F32/F16/BF16 and distinct derive(Ix) enum shapes.
    let device_src = r#"
type Color = Red | Blue derive(Ix)
type Side = Left | Right derive(Ix)

trait Tag[a] {
  fn tag(x: a) -> String
}

impl Tag[DeviceTensor[F32, Fin[2], d]] { fn tag(x: DeviceTensor[F32, Fin[2], d]) -> String = "DevF32" }
impl Tag[DeviceTensor[F16, Fin[2], d]] { fn tag(x: DeviceTensor[F16, Fin[2], d]) -> String = "DevF16" }
impl Tag[DeviceTensor[BF16, Fin[2], d]] { fn tag(x: DeviceTensor[BF16, Fin[2], d]) -> String = "DevBF16" }
impl Tag[DeviceTensor[Float, Color, d]] { fn tag(x: DeviceTensor[Float, Color, d]) -> String = "DevColor" }
impl Tag[DeviceTensor[Float, Side, d]] { fn tag(x: DeviceTensor[Float, Side, d]) -> String = "DevSide" }

fn show_tag(x: a) -> String where Tag[a] { tag(x) }

fn main() ! {Console, DeviceOpen, Throw[DeviceError]} {
  let h32: Tensor[F32, Fin[2]] = tensor::ones()
  let h16: Tensor[F16, Fin[2]] = tensor::ones()
  let hb16: Tensor[BF16, Fin[2]] = tensor::ones()
  let hc: Tensor[Float, Color] = tensor::ones()
  let hs: Tensor[Float, Side] = tensor::ones()
  with gpu <- device::open("reference")
  let d32 = device::to_device(gpu, h32)
  let d16 = device::to_device(gpu, h16)
  let db16 = device::to_device(gpu, hb16)
  let dc = device::to_device(gpu, hc)
  let ds = device::to_device(gpu, hs)
  println("{show_tag(d32)},{show_tag(d16)},{show_tag(db16)},{show_tag(dc)},{show_tag(ds)}")
}
"#;
    assert_eq!(
        parity(&t.0, "device_tensor", device_src),
        "DevF32,DevF16,DevBF16,DevColor,DevSide\n"
    );
}

#[test]
fn cursor_next_on_dict_sorted_dict_set_is_linear() {
    let t = TempDir::new("cursor-next-linear");

    // 1. Correctness on eval + native (--asan --stats, live_bytes == 0):
    //    runtime Dict/SortedDict/Set, non-rt_coll Dict[Key, Int], persistent
    //    cursor reuse, generic wrapper `struct Wrap[c] { cur: Cursor[c] }`,
    //    and a custom Iterable returning a Dict's cursor, `Cursor[Array[(Int, Int)]]`.
    let correctness_src = r#"
struct Key { k: Int }
struct Wrap[c] { cur: Cursor[c] }

struct DictBox { inner: Dict[Int, Int] }
impl Iterable[DictBox] {
  type Item = (Int, Int)
  type Iter = Cursor[Array[(Int, Int)]]
  fn iter(self) { iter(self.inner) }
}

fn sum_pairs(it: i) -> Int where Iterator[i, Item = (Int, Int)] {
  var cur = it
  var acc = 0
  while true {
    match next(cur) {
      Some(((k, v), rest)) => {
        acc += k + v
        cur = rest
      },
      None => break,
    }
  }
  acc
}

fn sum_elems(it: i) -> Int where Iterator[i, Item = Int] {
  var cur = it
  var acc = 0
  while true {
    match next(cur) {
      Some((x, rest)) => {
        acc += x
        cur = rest
      },
      None => break,
    }
  }
  acc
}

fn main() ! Console {
  var d: Dict[Int, Int] = dict::empty()
  var sd: SortedDict[Int, Int] = sorted_dict::empty()
  var s: Set[Int] = set::empty()
  var kd: Dict[Key, Int] = dict::empty()
  for i in range(1, 6) {
    d = dict::insert(d, i, i * 10)
    sd = sorted_dict::insert(sd, 6 - i, i * 10)
    s = set::insert(s, i)
    kd = dict::insert(kd, Key { k: i }, i * 2)
  }
  let c0 = iter(d)
  let r1 = sum_pairs(c0)
  let r2 = sum_pairs(c0)
  let w = Wrap { cur: iter(d) }
  let rw = sum_pairs(w.cur)
  let rsd = sum_pairs(iter(sd))
  let rs = sum_elems(iter(s))
  var rkd = 0
  var kcur = iter(kd)
  while true {
    match next(kcur) {
      Some(((k, v), rest)) => {
        rkd += k.k + v
        kcur = rest
      },
      None => break,
    }
  }
  var rbox = 0
  for (k, v) in (DictBox { inner: d }) {
    rbox += k + v
  }
  let empty_d: Dict[Int, Int] = dict::empty()
  let empty_res = match next(iter(empty_d)) {
    Some(_) => 1,
    None => 0,
  }
  println("{r1} {r2} {rw} {rsd} {rs} {rkd} {rbox} {empty_res}")
}
"#;
    assert_eq!(
        parity(&t.0, "cursor_correctness", correctness_src),
        "165 165 165 165 15 45 165 0\n"
    );

    // 2. Native allocation scaling: stepping a cursor over N=100 vs N=400
    //    must scale linearly (< 6x allocs), not quadratically (~16x allocs).
    let scaling_src = r#"
fn drain_dict(d: Dict[Int, Int]) -> Int {
  var cur = iter(d)
  var acc = 0
  while true {
    match next(cur) {
      Some(((k, v), rest)) => {
        acc += k + v
        cur = rest
      },
      None => break,
    }
  }
  acc
}

fn drain_sorted(d: SortedDict[Int, Int]) -> Int {
  var cur = iter(d)
  var acc = 0
  while true {
    match next(cur) {
      Some(((k, v), rest)) => {
        acc += k + v
        cur = rest
      },
      None => break,
    }
  }
  acc
}

fn drain_set(s: Set[Int]) -> Int {
  var cur = iter(s)
  var acc = 0
  while true {
    match next(cur) {
      Some((x, rest)) => {
        acc += x
        cur = rest
      },
      None => break,
    }
  }
  acc
}

fn bench_n(n: Int, tag: String) -> Int ! RuntimeStats {
  var d: Dict[Int, Int] = dict::empty()
  var sd: SortedDict[Int, Int] = sorted_dict::empty()
  var s: Set[Int] = set::empty()
  for i in range(0, n) {
    d = dict::insert(d, i, i)
    sd = sorted_dict::insert(sd, i, i)
    s = set::insert(s, i)
  }
  runtime_stats::reset()
  let a = drain_dict(d)
  runtime_stats::report("dict_" ++ tag)
  runtime_stats::reset()
  let b = drain_sorted(sd)
  runtime_stats::report("sorted_" ++ tag)
  runtime_stats::reset()
  let c = drain_set(s)
  runtime_stats::report("set_" ++ tag)
  a + b + c
}

fn main() ! {Console, RuntimeStats} {
  let x1 = bench_n(100, "100")
  let x2 = bench_n(400, "400")
  println("{x1} {x2}")
}
"#;
    let file = "cursor_scaling.ker";
    t.write(file, scaling_src);
    let nat = ker_in(&t.0, &["run", "--native-only", "--stats", file]);
    let (no, ne) = (text(&nat.stdout), text(&nat.stderr));
    assert_clean_sanitizers(file, &ne);
    assert_eq!(code(&nat), 0, "native failed:\nstdout:\n{no}\nstderr:\n{ne}");
    assert_eq!(stats_for(&no, "exit")["live_bytes"], 0, "leaked:\n{no}");
    for kind in ["dict", "sorted", "set"] {
        let s100 = stats_for(&no, &format!("{kind}_100"));
        let s400 = stats_for(&no, &format!("{kind}_400"));
        let w100 = s100["allocs"] + s100["reuses"];
        let w400 = s400["allocs"] + s400["reuses"];
        assert!(
            w400 < w100 * 6,
            "{kind} cursor scaling looks quadratic: work(100)={w100} (allocs={}, reuses={}), work(400)={w400} (allocs={}, reuses={}), ratio {:.2}x\n{no}",
            s100["allocs"],
            s100["reuses"],
            s400["allocs"],
            s400["reuses"],
            w400 as f64 / w100.max(1) as f64
        );
    }
}

fn ker_in_timed(dir: &Path, args: &[&str], limit_secs: u64) -> Output {
    use std::process::Stdio;
    use std::time::{Duration, Instant};
    let mut child = Command::new(KER)
        .args(args)
        .current_dir(dir)
        .env("KER_MEM_LIMIT_MB", "512")
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(limit_secs);
    loop {
        if child.try_wait().unwrap().is_some() {
            return child.wait_with_output().unwrap();
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("ker {:?} timed out after {limit_secs}s", args);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn long_chains_of_option_fields_compile_natively() {
    // Many different instances of one generic type are not a self-nesting type.
    let t = TempDir::new("option-chain");
    let mut src = String::new();
    for i in 0..24 {
        src.push_str(&format!("struct S{i} {{ v: Int, next: Option[S{}] }}\n", i + 1));
    }
    src.push_str("struct S24 { v: Int }\nfn main() ! Console {\n  let s = S0 { v: 24, next: None }\n  println(show(s.v))\n}\n");
    t.write("chain.ker", &src);
    let nat = ker_in_timed(&t.0, &["run", "--native-only", "chain.ker"], 60);
    assert_eq!((code(&nat), text(&nat.stdout)), (0, "24\n".to_string()), "{}", both(&nat));
}

#[test]
fn self_nesting_types_do_not_hang_or_exhaust_memory() {
    let t = TempDir::new("self-nesting");

    // 1. The evaluator runs a self-nesting type;
    //    native fails quickly with a clear depth-limit error instead of OOMing.
    let native_src = "\
use std::list::{List}
type Nest[a] = Nil | Cons(a, Nest[List[a]])
fn f(x: Nest[Int]) -> Int { match x { Nil => 0, Cons(v, _) => v } }
fn main() ! Console { println(show(f(Cons(7, Nil)))) }
";
    t.write("nest_native.ker", native_src);
    let chk = ker_in_timed(&t.0, &["check", "nest_native.ker"], 10);
    assert_eq!(code(&chk), 0, "check failed:\n{}", both(&chk));
    let ev = ker_in_timed(&t.0, &["run", "--eval", "nest_native.ker"], 10);
    assert_eq!((code(&ev), text(&ev.stdout)), (0, "7\n".to_string()), "eval failed:\n{}", both(&ev));
    let nat = ker_in_timed(&t.0, &["run", "--native-only", "nest_native.ker"], 10);
    assert_ne!(code(&nat), 0, "native unexpectedly succeeded:\n{}", both(&nat));
    let nat_all = both(&nat);
    assert!(
        nat_all.contains("E_NATIVE_UNSUPPORTED") && nat_all.contains("Nest"),
        "expected clear E_NATIVE_UNSUPPORTED depth error mentioning Nest:\n{nat_all}"
    );

    // 2. `x == x` runs cleanly in the evaluator,
    //    and native fails quickly with a clear depth-limit error.
    let eq_src = "\
use std::list::{List}
type Nest[a] = Nil | Cons(a, Nest[List[a]])
fn main() ! Console { let x: Nest[Int] = Cons(7, Nil); println(if x == x { \"same\" } else { \"differ\" }) }
";
    t.write("nest_eq.ker", eq_src);
    let ev = ker_in_timed(&t.0, &["run", "--eval", "nest_eq.ker"], 10);
    assert_eq!((code(&ev), text(&ev.stdout)), (0, "same\n".to_string()), "eval failed:\n{}", both(&ev));
    let nat = ker_in_timed(&t.0, &["run", "--native-only", "nest_eq.ker"], 10);
    assert_ne!(code(&nat), 0, "native unexpectedly succeeded:\n{}", both(&nat));
    let nat_all = both(&nat);
    assert!(
        nat_all.contains("E_NATIVE_UNSUPPORTED") && nat_all.contains("Nest"),
        "expected clear E_NATIVE_UNSUPPORTED depth error mentioning Nest:\n{nat_all}"
    );

    // 3. `x == x` on `Nest[Int]` beside a hand-written `Eq` impl: an impl on a
    //    type the nested type cannot hold doesn't matter; one on a type it holds
    //    at a fixed type runs; one on a type that grows with the nesting is
    //    refused, since no fixed set of instantiations says where it runs.
    let eq_with_impl_src = "\
use std::list::{List}
type Other = Other(Int)
impl Eq[Other] { fn eq(self: Other, o: Other) -> Bool { true } }
type Nest[a] = Nil | Cons(a, Nest[List[a]])
fn main() ! Console { let x: Nest[Int] = Cons(7, Nil); println(if x == x { \"same\" } else { \"differ\" }) }
";
    t.write("nest_eq_impl.ker", eq_with_impl_src);
    let ev = ker_in_timed(&t.0, &["run", "--eval", "nest_eq_impl.ker"], 10);
    assert_eq!((code(&ev), text(&ev.stdout)), (0, "same\n".to_string()), "eval failed:\n{}", both(&ev));
    let held = eq_with_impl_src.replace("{ true }", "{ false }").replace("Cons(a, Nest", "Cons(a, Other, Nest").replace("Cons(7, Nil)", "Cons(7, Other(1), Nil)");
    t.write("nest_eq_impl_held.ker", &held);
    let ev = ker_in_timed(&t.0, &["run", "--eval", "nest_eq_impl_held.ker"], 10);
    assert_eq!((code(&ev), text(&ev.stdout)), (0, "differ\n".to_string()), "the held type's impl should run:\n{}", both(&ev));
    let growing = eq_with_impl_src
        .replace("type Other = Other(Int)", "type Other[t] = Other(t)")
        .replace("impl Eq[Other] { fn eq(self: Other, o: Other)", "impl Eq[Other[Int]] { fn eq(self: Other[Int], o: Other[Int])")
        .replace("Cons(a, Nest", "Cons(a, Other[a], Nest")
        .replace("Cons(7, Nil)", "Cons(7, Other(1), Nil)");
    t.write("nest_eq_impl_growing.ker", &growing);
    let ev = ker_in_timed(&t.0, &["run", "--eval", "nest_eq_impl_growing.ker"], 10);
    let ev_all = both(&ev);
    assert!(
        code(&ev) != 0 && ev_all.contains("UNSUPPORTED RUNTIME") && ev_all.contains("nested data type"),
        "expected a refusal naming the nested data type:\n{ev_all}"
    );

    // 4. Exponentially-growing and mutually-recursive self-nesting types:
    //    eval works quickly; native rejects quickly without high memory.
    let exp_mutual_src = "\
use std::list::{List}
type PairNest[a] = PEnd | PStep(a, PairNest[(a, a)])
type MA[a] = MA0 | MA1(MB[List[a]])
type MB[a] = MB0 | MB1(MA[List[a]])
fn main() ! Console {
  let p: PairNest[Int] = PStep(3, PEnd)
  let m: MA[Int] = MA1(MB0)
  println(\"{p == p} {m == m}\")
}
";
    t.write("nest_exp_mutual.ker", exp_mutual_src);
    let ev = ker_in_timed(&t.0, &["run", "--eval", "nest_exp_mutual.ker"], 10);
    assert_eq!((code(&ev), text(&ev.stdout)), (0, "true true\n".to_string()), "eval failed:\n{}", both(&ev));
    let nat = ker_in_timed(&t.0, &["run", "--native-only", "nest_exp_mutual.ker"], 10);
    assert_ne!(code(&nat), 0, "native unexpectedly succeeded:\n{}", both(&nat));
    assert!(both(&nat).contains("E_NATIVE_UNSUPPORTED"), "expected E_NATIVE_UNSUPPORTED:\n{}", both(&nat));

    // 5. Polymorphic recursion over `Nest[a]` hits `E_MONO_LIMIT` quickly on both backends.
    let poly_rec_src = "\
use std::list::{List}
type Nest[a] = Nil | Cons(a, Nest[List[a]])
fn depth(x: Nest[a]) -> Int { match x { Nil => 0, Cons(_, xs) => 1 + depth(xs) } }
fn main() ! Console { let x: Nest[Int] = Cons(7, Nil); println(show(depth(x))) }
";
    t.write("nest_poly_rec.ker", poly_rec_src);
    for flag in ["--eval", "--native-only"] {
        let out = ker_in_timed(&t.0, &["run", flag, "nest_poly_rec.ker"], 10);
        assert_ne!(code(&out), 0, "{flag} unexpectedly succeeded:\n{}", both(&out));
        assert!(both(&out).contains("MONO LIMIT"), "{flag} expected MONO LIMIT:\n{}", both(&out));
    }
}

/// `check`, the evaluator and native code all accept `src` and print `want`.
fn runs_everywhere(name: &str, src: &str, want: &str) {
    let t = TempDir::new(name);
    t.write("p.ker", src);
    for mode in ["--eval", "--native-only"] {
        let o = ker_in_timed(&t.0, &["run", mode, "p.ker"], 60);
        assert_eq!((code(&o), text(&o.stdout)), (0, want.to_string()), "{name} {mode}:\n{}", both(&o));
    }
}

#[test]
fn bounded_type_parameters_missing_from_the_type_still_lower() {
    runs_everywhere("unused-bound", r#"fn unused(x: Int) -> Int where Eq[a] = x + 1
fn main() ! Console { println(show(unused(41))) }
"#, "42\n");
    // `a` defaults to `Int`; it was lost and printed `()`.
    runs_everywhere("defaulted-add", r#"fn f() -> String where Add[a], FromInt[a], Show[a] {
  let x: a = 1 + 2
  show(x)
}
fn main() ! Console { println(f()) }
"#, "3\n");
}

#[test]
fn blanket_impls_satisfy_supertraits() {
    let src = r#"trait Other[a] { fn o(self: a) -> Int }
trait Super[a] { fn s(self: a) -> Int }
trait Sub[a]: Super[a] { fn sub(self: a) -> Int }

impl Super[a] where Other[a] { fn s(self) = self.o() }
impl Sub[a] where Other[a] { fn sub(self) = self.o() }
impl Other[Int] { fn o(self) = self }

fn main() ! Console { println(show((5).sub())) }
"#;
    runs_everywhere("blanket-super", src, "5\n");
    // `Super` needs `Other` too, which `Sub`'s own bounds do not promise.
    let t = TempDir::new("blanket-super-missing");
    t.write("p.ker", &src.replace("trait Super[a]", "trait More[a] { fn m(self: a) -> Int }\ntrait Super[a]").replace("impl Super[a] where Other[a]", "impl Super[a] where Other[a], More[a]"));
    let o = ker_in_timed(&t.0, &["check", "p.ker"], 60);
    assert!(code(&o) == 1 && both(&o).contains("MISSING SUPERTRAIT IMPL"), "{}", both(&o));
}

#[test]
fn a_blanket_impl_proves_a_bound_on_a_type_parameter() {
    // One matcher picks the impl: `impl Tag[a]` matches a type parameter
    // as it matches a type, and its own bounds are then asked for.
    let src = r#"trait Tag[a] { fn tag(self: a) -> Int }
impl Tag[a] { fn tag(self) = 7 }
fn f(x: a) -> Int { x.tag() }
fn main() ! Console { println(show(f("s") + f(1))) }
"#;
    runs_everywhere("blanket-param", src, "14\n");
    let t = TempDir::new("blanket-param-bound");
    t.write("p.ker", &src.replace("impl Tag[a] {", "trait Other[a] { fn o(self: a) -> Int }\nimpl Tag[a] where Other[a] {"));
    let o = ker_in_timed(&t.0, &["check", "p.ker"], 60);
    assert!(code(&o) == 1 && both(&o).contains("MISSING BOUND") && both(&o).contains("`Other[a]`"), "{}", both(&o));
}

#[test]
fn recursive_data_types_are_trusted_dict_keys_in_total_fn() {
    runs_everywhere("nat-key", r#"type Nat = Z | S(Nat)
total fn ok() -> Int {
  let k = S(Z)
  let d = dict::insert([:], k, 42)
  d[k]
}
fn main() ! Console { println(show(ok())) }
"#, "42\n");
    let refused = |name: &str, src: &str| {
        let t = TempDir::new(name);
        t.write("p.ker", src);
        let o = ker_in_timed(&t.0, &["check", "p.ker"], 60);
        assert!(code(&o) == 1 && both(&o).contains("TOTAL OBLIGATION"), "{name}:\n{}", both(&o));
    };
    // The hand-written `Ord` hides one level down, at another type argument.
    refused("hidden-ord", r#"struct Bad { n: Int }
impl Eq[Bad] { total fn eq(a: Bad, b: Bad) -> Bool = true }
impl Ord[Bad] { total fn cmp(a: Bad, b: Bad) -> Ordering = Less }
type BoxRec[a] = Leaf(a) | Wrap(BoxRec[Bad])
total fn f() -> Int {
  let k: BoxRec[Int] = Wrap(Leaf(Bad { n: 1 }))
  let d = dict::insert([:], k, 42)
  d[k]
}
fn main() -> Int = f()
"#);
    // A nested type never repeats an instance; its declaration is walked
    // once, so its derived `Ord` is trusted without looping.
    let t = TempDir::new("non-regular");
    t.write("p.ker", r#"type N[a] = E | C(a, N[(a, a)], N[List[a]])
use std::list::{List}
total fn f() -> Int {
  let k: N[Int] = E
  let d = dict::insert([:], k, 42)
  d[k]
}
fn main() ! Console { println(show(f())) }
"#);
    let o = ker_in_timed(&t.0, &["run", "--eval", "p.ker"], 60);
    assert!(code(&o) == 0 && both(&o).contains("42"), "{}", both(&o));
}

#[test]
fn where_clauses_on_compound_types_count_for_data_and_send() {
    let src = r#"fn need_data(x: a) -> a where Data[a] = x
fn f(xs: Array[a]) -> Array[a] where Data[Array[a]] = need_data(xs)
fn g(r: { x: Int | m }) -> { x: Int | m } where Data[{ x: Int | m }] = need_data(r)
fn main() ! Console { println(show(len(f([1])) + g({ x: 1, y: 2 }).x)) }
"#;
    runs_everywhere("compound-data", src, "2\n");
    let t = TempDir::new("compound-data-missing");
    t.write("p.ker", &src.replace(" where Data[Array[a]]", ""));
    let o = ker_in_timed(&t.0, &["check", "p.ker"], 60);
    assert!(code(&o) == 1 && both(&o).contains("NOT DATA"), "{}", both(&o));
}

#[test]
fn an_invariant_may_continue_with_a_matrix_product() {
    let t = TempDir::new("invariant-matmul");
    t.write("p.ker", r#"struct M {
  a: Tensor[Float, (Fin[2], Fin[2])],
  b: Tensor[Float, (Fin[2], Fin[2])],
}
  spec invariant a
    @ b == a

fn main() -> Int = 0
"#);
    let o = ker_in_timed(&t.0, &["check", "p.ker"], 60);
    assert_eq!(code(&o), 0, "{}", both(&o));
}

#[test]
fn a_catch_all_arm_ends_the_exhaustiveness_search() {
    let t = TempDir::new("catch-all");
    // Seven pigeons in six boxes: each `=> 0` arm is a pigeon in no box, each
    // `=> 1` arm two pigeons in the same box.
    let (pigeons, boxes) = (7usize, 6usize);
    let n = pigeons * boxes;
    let mut hard = format!("type B = F | T\nfn hard(x: ({})) -> Int {{\n  match x {{\n", vec!["B"; n].join(","));
    for p in 0..pigeons {
        let mut cols = vec!["_"; n];
        cols[p * boxes..(p + 1) * boxes].fill("F");
        hard.push_str(&format!("    ({}) => 0,\n", cols.join(",")));
    }
    for b in 0..boxes {
        for p in 0..pigeons {
            for q in (p + 1)..pigeons {
                let mut cols = vec!["_"; n];
                cols[p * boxes + b] = "T";
                cols[q * boxes + b] = "T";
                hard.push_str(&format!("    ({}) => 1,\n", cols.join(",")));
            }
        }
    }
    hard.push_str("    _ => 2,\n  }\n}\nfn main() -> Int = 0\n");
    t.write("p.ker", &hard);
    let o = ker_in_timed(&t.0, &["check", "p.ker"], 60);
    assert_eq!(code(&o), 0, "{}", both(&o));
    // Without the catch-all the checker still gives up.
    let i = hard.rfind("    _ =>").expect("a catch-all arm");
    let end = i + hard[i..].find('\n').unwrap() + 1;
    t.write("q.ker", &format!("{}{}", &hard[..i], &hard[end..]));
    let o = ker_in_timed(&t.0, &["check", "q.ker"], 60);
    assert_eq!(code(&o), 1, "{}", both(&o));
}

#[test]
fn send_is_checked_through_named_wrappers() {
    let t = TempDir::new("send-wrappers");
    // A wrapper that hands its callback to another thread says so.
    let wrap = "effect E { ctl ask() -> Int }\nstruct Xs { v: Array[Int] }\nfn run_pm(xs: Xs, f: (Int) -> b) -> Array[b] where Send[b], Send[(Int) -> b] = par_map(xs.v, f)\n";
    for (name, decls, call) in [
        ("call", "", "run_pm(xs, fn(x) { k(x) })"),
        ("dot", "", "xs.run_pm(fn(x) { k(x) })"),
        ("pipe", "", "xs |> run_pm(fn(x) { k(x) })"),
        ("with", "", "{ with x <- run_pm(xs); k(x) }"),
        ("two wrappers", "fn twice(xs: Xs, g: (Int) -> b) -> Array[b] where Send[b], Send[(Int) -> b] = run_pm(xs, fn(x) { g(x) })\n", "twice(xs, fn(x) { k(x) })"),
    ] {
        let src = format!("{wrap}{decls}fn bad() -> Int =\n  handle {{ ask() }} {{ ask() => {{ let k = resume; let xs = Xs {{ v: [1] }}; let r = {call}; r[0] }} }}\nfn main() ! Console {{ println(show(bad())) }}\n");
        t.write("p.ker", &src);
        let o = ker_in(&t.0, &["check", "p.ker"]);
        assert!(code(&o) == 1 && both(&o).contains("captures a continuation"), "{name}: {}", both(&o));
    }
    // Plain closures, and an `Int` that `resume` returned, still cross.
    runs_everywhere("send-wrappers-ok", r#"fn run_pm(xs: Array[Int], f: (Int) -> Int) -> Array[Int] = par_map(xs, f)
fn scaled(k: Int) -> Array[Int] = run_pm([1, 2], fn(x) { x * k })
fn later(n: Int, f: (Int) -> Int) -> Int = if n > 50 { grouped(1) } else { par_map([n], f)[0] }
effect N { ctl num() -> Int }
fn grouped(n: Int) -> Int =
  handle { num() + n } { num() => { let r = resume(4); later(r, fn(x) { x + r }) } }
fn main() ! Console { println(show(scaled(3))); println(show(grouped(2))) }
"#, "[3, 6]\n12\n");
}

#[test]
fn send_bounds_on_impls_and_capability_operations_accept_plain_data() {
    let par = "trait ParRun[a] { fn par_go(self: a) -> Int }\nimpl ParRun[a] where Send[a] { fn par_go(self) { par_map([self], fn(_) { 1 })[0] } }\nstruct Job[f] { n: Int, f: f }\nfn all(x: a) -> Int where ParRun[a] { x.par_go() }\n";
    let spawn = |body: &str| {
        format!("effect Local {{ op() -> Int }}\nfn main() ! Console {{\n  let r = handle {{ handle {{ handle {{ {body}; 0 }} as h {{\n    async_spawn(_, _) => throw(42),\n    async_join(_) => throw(0),\n    async_cancel(_) => throw(0),\n    async_yield() => resume(()),\n    async_sleep(_) => resume(()),\n    async_now() => resume(0),\n  }} }} {{ throw(x) => x }} }} {{ op() => resume(1) }}\n  println(show(r))\n}}\n")
    };
    runs_everywhere("send-impl-ok", &format!("{par}fn infer(x) {{ x.par_go() }}\nfn main() ! Console {{ println(show(3.par_go() + all(Job {{ n: 1, f: \"t\" }}) + all([1, 2]) + infer(Some(2)))) }}\n"), "4\n");
    runs_everywhere("send-op-ok", &spawn("let _ = h.async_spawn(fn() { 7 }, None)"), "42\n");
}

/// Each program passes `check` (and prints the text, if it has a `main`), or
/// fails it with the text.
fn checks(name: &str, cases: &[(&str, Result<&str, &str>)]) {
    let t = TempDir::new(name);
    for (i, (src, want)) in cases.iter().enumerate() {
        t.write("p.ker", src);
        let run = src.contains("fn main()") && want.is_ok();
        let o = ker_in_timed(&t.0, &[if run { "run" } else { "check" }, "p.ker"], 60);
        match want {
            Ok(out) => assert!(code(&o) == 0 && (!run || String::from_utf8_lossy(&o.stdout) == *out), "{name} {i}: {}", both(&o)),
            Err(msg) => assert!(code(&o) == 1 && both(&o).contains(msg), "{name} {i}: {}", both(&o)),
        }
    }
}

#[test]
fn resume_as_a_value_keeps_the_handler_state() {
    let h = |body: &str| format!("effect E {{ ctl op() -> Int }}\nfn main() ! Console {{\n  let (v, st) = handle {{ op() + 1 }} state n = 1 {{\n    op() => {{ {body} }},\n    return(x) => (x, n),\n  }}\n  println(\"{{v}} {{st}}\")\n}}\n");
    let cases = [
        (h("n = 99; let mk = fn() { let k = resume; k }; mk()(5)"), Ok("6 99\n")),
        (h("n = 99; fn run(x: Int) { let k = resume; k(x) }; run(5)"), Ok("6 99\n")),
        (h("n = 99; let _h = fn(x: Int) { let k = resume; k(x) }; resume(5)"), Ok("6 99\n")),
        (h("n = n + 1; let g = fn(x: Int) { resume(x) }; g(n)"), Ok("3 2\n")),
        (h("n = n + 1; fn g(x: Int) { resume(x) }; g(n)"), Ok("3 2\n")),
        // A lambda takes the state where it is made, not where it runs.
        (h("let g = fn(x: Int) { resume(x) }; n = n + 1; g(n)"), Err("STATE AFTER RESUME")),
        (h("let g = fn(x: Int) { resume(x) }; let r = g(5); n = 99; r"), Err("STATE AFTER RESUME")),
        (h("let g = fn(x: Int) { resume(x) }; let r = [1].map(g); n = 99; r[0]"), Err("STATE AFTER RESUME")),
    ];
    checks("resume-value-state", &cases.iter().map(|(s, w)| (s.as_str(), *w)).collect::<Vec<_>>());
}

/// A closure over `resume` carries the state from where it is made, so it may
/// run anywhere: in other code, after its clause returned, or never.
#[test]
fn a_continuation_of_a_stateful_handler_is_an_ordinary_value() {
    // Made in the rest of a `with` block or the scope of a captured `var`.
    runs_everywhere("state-closure-scopes", r#"effect E { ctl op(i: Int) -> Int }
fn one(k: () -> a ! e) -> a ! e { k() }
fn twice(k: () -> a ! e) -> a ! e { let _ = k(); k() }
fn call(f: () -> a ! e) -> a ! e { f() }
fn run(m: Int) -> (Int, Int) {
  handle { op(1) * 10 + op(2) } state n = 1 {
    op(i) => {
      if m == 0 { let k = { with one(); n = n * 2; resume }; k(i) }
      else if m == 1 { let k = { with one(); n = n * 3; fn(x: Int) { resume(x + 1) } }; k(i) }
      else if m == 2 { let k = { with one(); n = n * 4; fn g(x: Int) { resume(x + 2) }; g }; k(i) }
      else if m == 3 { var x = i; let up = fn() { x += 1; x }; n = n + up(); let k = resume; let _ = up(); k(x) }
      else if m == 4 { { with one(); n = n + 1; with one(); n = n + 1 }; resume(n) }
      else if m == 5 { let k = { with one(); n = n + 5; with one(); fn(x: Int) { resume(x + n) } }; k(i) }
      else if m == 6 { { with twice(); n = n + 1 }; let r = { f: resume, g: 1 }; (r.f)(r.g) }
      else { var x = 0; let f = fn() { x += 1 }; f(); if x > 0 { n = n + x } else { n = 0 }; call(fn() { resume(i) }) }
    },
    return(x) => (x, n),
  }
}
fn main() ! Console { for m in range(0, 8) { println("{m} {show(run(m))}") } }
"#, r#"0 (12, 4)
1 (23, 9)
2 (34, 16)
3 (34, 6)
4 (35, 5)
5 (83, 11)
6 (11, 5)
7 (12, 3)
"#);
    // Every representation of the state, each continuation resumed twice over.
    runs_everywhere("state-representations", r#"effect Y { multi yld(i: Int) -> Int }
struct P { name: String, xs: Array[Int] }
type T[s] = Done(Int, s) | More(Array[() -> T[s] ! {Diverge}])
fn body() -> Int ! {Y} { let a = yld(1); let b = yld(a + 1); a * 10 + b }
fn g1() -> T[String] { handle body() state s = "" { yld(i) => { s = s ++ show(i); More([fn() { resume(i) }, fn() { resume(i + 5) }]) }, return(x) => Done(x, s) } }
fn g2() -> T[(Int, Float)] { handle body() state s = (0, 0.5) { yld(i) => { s = (s.0 + i, s.1 * 2.0); More([fn() { resume(i) }, fn() { resume(i + 5) }]) }, return(x) => Done(x, s) } }
fn g3() -> T[P] { handle body() state s = (P { name: "p", xs: [] }) { yld(i) => { s = P { ..s, xs: s.xs ++ [i] }; More([fn() { resume(i) }, fn() { resume(i + 5) }]) }, return(x) => Done(x, s) } }
fn g4() -> T[Option[Array[Int]]] { handle body() state s = None { yld(i) => { s = match s { None => Some([i]), Some(v) => Some(v ++ [i]) }; More([fn() { resume(i) }, fn() { resume(i + 5) }]) }, return(x) => Done(x, s) } }
fn g5() -> T[Float] { handle body() state s = 1.0 { yld(i) => { s = s / 2.0; let k = resume; More([fn() { k(i) }, fn() { let r = k; r(i + 5) }]) }, return(x) => Done(x, s) } }
fn walk(t: T[s], sh: (s) -> String) -> String { match t { Done(x, s) => "{x}:{sh(s)}", More(ks) => { var o = "("; for k in ks { o = o ++ walk(k(), sh) ++ " " }; o ++ ")" } } }
fn main() ! Console {
  println(walk(g1(), fn(s) { s }))
  println(walk(g2(), fn(s) { show(s) }))
  println(walk(g3(), fn(s) { "{s.name}{show(s.xs)}" }))
  println(walk(g4(), fn(s) { show(s) }))
  println(walk(g5(), fn(s) { show(s) }))
}
"#, r#"((12:12 17:12 ) (67:17 72:17 ) )
((12:(3, 2.0) 17:(3, 2.0) ) (67:(8, 2.0) 72:(8, 2.0) ) )
((12:p[1, 2] 17:p[1, 2] ) (67:p[1, 7] 72:p[1, 7] ) )
((12:Some([1, 2]) 17:Some([1, 2]) ) (67:Some([1, 7]) 72:Some([1, 7]) ) )
((12:0.25 17:0.25 ) (67:0.25 72:0.25 ) )
"#);
    // Dropped, and resumed after the handler returned.
    runs_everywhere("state-dropped", r#"effect Y { multi yld(i: Int) -> Int }
type G = Done(Int, Array[String]) | More((Int) -> G ! {Diverge})
fn start(n: Int) -> G { handle { var t = 0; for i in range(0, n) { t += yld(i) }; t } state s = ["s"] { yld(i) => { s = s ++ [show(i)]; More(fn(v: Int) { resume(v) }) }, return(x) => Done(x, s) } }
fn drive(g: G, n: Int) -> String { match g { Done(x, s) => "{x} {show(s)}", More(k) => if n == 0 { "dropped" } else { drive(k(n), n - 1) } } }
fn main() ! Console {
  println(drive(start(3), 9)); println(drive(start(3), 2)); println(drive(start(0), 0))
  match start(2) { Done(_, _) => (), More(k) => { let a = k(1); println(drive(a, 5)); let b = k(2); println(drive(b, 5)) } }
}
"#, r#"24 ["s", "0", "1", "2"]
dropped
0 ["s"]
6 ["s", "0", "1"]
7 ["s", "0", "1"]
"#);
    // Two handlers' continuations interleaved, under a third handler.
    runs_everywhere("state-interleaved", r#"effect Y { multi yld(i: Int) -> Unit }
effect Log { log(s: String) -> Unit }
type G = End(Int) | Next(Int, () -> G ! {Log, Diverge})
fn gen(a: Int, n: Int) -> G ! {Log, Diverge} {
  handle { for i in range(0, n) { log("g{a}.{i}"); yld(a * i) } } state c = a {
    yld(i) => { c = c + i; Next(c, fn() { resume() }) },
    return(_u) => End(c),
  }
}
fn zip(x: G, y: G, acc: Int) -> Int ! {Log, Diverge} {
  match (x, y) { (Next(a, f), Next(b, g)) => { log("{a}/{b}"); zip(f(), g(), acc * 3 + a - b) }, (End(a), End(b)) => acc + a + b, (End(a), Next(b, _)) => acc - a - b, (Next(a, _), End(b)) => acc * a * b }
}
fn logged(f: () -> Int ! {Log | e}) -> (Int, Array[String]) ! e { handle f() state l = [] { log(s) => { l = l ++ [s]; resume() }, return(x) => (x, l) } }
fn main() ! Console {
  println(show(logged(fn() { zip(gen(1, 3), gen(2, 3), 0) }))); println(show(logged(fn() { zip(gen(5, 2), gen(2, 4), 0) }))); println(show(logged(fn() { zip(gen(5, 4), gen(2, 2), 1) })))
}
"#, r#"(-7, ["g1.0", "g2.0", "1/2", "g1.1", "g2.1", "2/4", "g1.2", "g2.2", "4/8"])
(-3, ["g5.0", "g2.0", "5/2", "g5.1", "g2.1", "10/4", "g2.2"])
(1920, ["g5.0", "g2.0", "5/2", "g5.1", "g2.1", "10/4", "g5.2"])
"#);
}

#[test]
fn contracts_call_only_their_own_handlers() {
    let ask = "effect Ask { multi ask() -> Bool }\n";
    let cases = [
        ("fn f() { assert handle { ask() } { ask() => { let k = resume; let j = k; j(true) } } }", Ok("")),
        ("fn f(x: Int) -> Int requires handle { ask() } { ask() => resume(x > 0) } { x }", Ok("")),
        ("fn f() -> Bool = handle { ask() } { ask() => { let k = resume; assert k(true); false } }", Err("can't resume a handler outside it")),
        ("fn f() -> Bool = handle { ask() } { ask() => { let k = resume; assert { let j = k; j(true) }; false } }", Err("can't resume a handler outside it")),
        ("fn f() -> Bool = handle { ask() } { ask() => { assert { let (j, _) = (resume, 0); j(true) }; false } }", Err("can't resume a handler outside it")),
        // The innermost contract is the boundary.
        ("fn f() { assert { var x = 0; assert { x = 1; true }; x == 1 } }", Err("cannot mutate the outer `var` `x`")),
        ("fn f() { assert { handle { ask() } { ask() => { assert { resume(true) }; resume(true) } } } }", Err("can't resume a handler")),
    ];
    let cases: Vec<_> = cases.iter().map(|(s, w)| (format!("{ask}{s}\n"), *w)).collect();
    checks("contract-marks", &cases.iter().map(|(s, w)| (s.as_str(), *w)).collect::<Vec<_>>());
}

#[test]
fn a_contract_resuming_a_handler_is_refused_once_for_that_reason() {
    let t = TempDir::new("contract-resume");
    t.write("p.ker", "effect Say { ctl say(s: String) -> Unit }\nfn f() -> Unit ! {Console} {\n  handle say(\"x\") {\n    say(s) => { println(s); assert resume(()) == (); () },\n  }\n}\n");
    let o = ker_in_timed(&t.0, &["check", "p.ker"], 60);
    let out = both(&o);
    assert!(code(&o) == 1 && out.matches("IMPURE CONTRACT").count() == 1 && out.contains("can't resume a handler"), "{out}");
    assert!(!out.contains("prints text"), "{out}");
}

#[test]
fn masked_handlers_take_undetermined_instances_in_order() {
    runs_everywhere("open-handlers", r#"effect Ask[a] { ask() -> a }
fn m1(f: () -> b ! e) -> b ! {Ask[a] | e} { f() }
fn m2(f: () -> Int ! e) -> Int ! {Ask[Int], Ask[Int] | e} { f() }
fn both() -> (a, b) ! {Ask[a], Ask[b]} { (ask(), m1(fn() { ask() })) }
fn with_100(f: () -> r ! {Ask[Int] | e}) -> r ! e { handle f() { ask() => resume(100) } }
fn main() ! Console {
  let r = handle { handle { handle { let a: Int = ask(); (a, m2(fn() { ask() })) } { ask() => resume(1) } } { ask() => resume(2) } } { ask() => resume(3) }
  let s: (Int, Int) = with_100(fn() { handle { both() } { ask() => resume(7) } })
  println("{r} {s}")
}
"#, "(1, 3) (7, 100)\n");
}

#[test]
fn function_values_keep_the_order_of_effects_that_could_coincide() {
    let defs = r#"effect Ask[a] { ask() -> a }
fn callee(f: () -> a ! {Ask[a] | e}, g: () -> b ! {Ask[b] | e}) -> (a, b) ! {Ask[b], Ask[a] | e} { (f(), g()) }
fn use_it(h: (() -> a ! {Ask[a] | e}, () -> b ! {Ask[b] | e}) -> (a, b) ! {Ask[a], Ask[b] | e}, f: () -> a ! {Ask[a] | e}, g: () -> b ! {Ask[b] | e}) -> (a, b) ! {Ask[a], Ask[b] | e} { h(f, g) }
fn run(h: (() -> Int ! {Ask[Int] | e}, () -> Int ! {Ask[Int] | e}) -> (Int, Int) ! {Ask[Int], Ask[Int] | e}) -> (Int, Int) ! e {
  handle { handle { h(fn() { ask() }, fn() { ask() }) } { ask() => resume(1) } } { ask() => resume(2) }
}
"#;
    let main = |body: &str| format!("{defs}fn main() ! Console {{ println(show({body})) }}\n");
    let cases = [
        // A call reorders the two through its evidence; a function value
        // has none, so it is refused where they may coincide.
        (main("run(fn(f, g) { use_it(fn(x1, x2) { callee(x1, x2) }, f, g) })"), Ok("(1, 2)\n")),
        (main("run(fn(f, g) { use_it(callee, f, g) })"), Err("its two `Ask[Int]` effects in the other order")),
        (format!("{defs}fn caller(f: () -> a ! {{Ask[a] | e}}, g: () -> b ! {{Ask[b] | e}}) -> (a, b) ! {{Ask[a], Ask[b] | e}} {{\n  let h: (() -> a ! {{Ask[a] | e}}, () -> b ! {{Ask[b] | e}}) -> (a, b) ! {{Ask[a], Ask[b] | e}} = callee\n  h(f, g)\n}}\n"), Err("which can stand for the same effect")),
        (format!("{defs}fn caller(f: () -> a ! {{Ask[a] | e}}, g: () -> b ! {{Ask[b] | e}}) -> (a, b) ! {{Ask[a], Ask[b] | e}} {{\n  let h: (() -> a ! {{Ask[a] | e}}, () -> b ! {{Ask[b] | e}}) -> (a, b) ! {{Ask[a], Ask[b] | e}} = fn(x1, x2) {{ callee(x1, x2) }}\n  h(f, g)\n}}\nfn main() ! Console {{ println(show(run(fn(f, g) {{ caller(f, g) }}))) }}\n"), Ok("(1, 2)\n")),
        // Instances that never coincide reorder freely.
        (format!("{defs}fn main() ! Console {{\n  let r = handle {{ handle {{ use_it(callee, fn() {{ ask() }}, fn() {{ ask() }}) }} {{ ask() => resume(1) }} }} {{ ask() => resume(\"two\") }}\n  println(show(r))\n}}\n"), Ok("(1, \"two\")\n")),
        (r#"fn a() -> Int ! {Throw[Int], Throw[String]} { throw(3) }
fn b(f: () -> Int ! {Throw[String], Throw[Int]}) -> Int ! {Throw[String], Throw[Int]} { f() }
fn catch_int(body: () -> Int ! {Throw[Int] | e}) -> Int ! e { handle body() { throw(v) => v } }
fn catch_str(body: () -> Int ! {Throw[String] | e}) -> Int ! e { handle body() { throw(v) => 0 } }
fn main() ! Console { println(show(catch_str(fn() { catch_int(fn() { b(a) }) }))) }
"#.to_string(), Ok("3\n")),
    ];
    checks("effect-order", &cases.iter().map(|(s, w)| (s.as_str(), *w)).collect::<Vec<_>>());
    // A label the run time matches by its type arguments is known when the
    // program runs, or the program is refused when it is compiled: a
    // handler, a perform (`?` included) or the evidence of a call at a type
    // only the code performing an operation knows (its own type variable
    // `b`, alone or inside another type), reached directly or through a
    // generic function, is refused by `ker check` and by both back ends; a
    // generic handler used at known types runs. Each `Err` line must appear.
    let poly = "effect Ask[a] { ask() -> a }\neffect Poly[a] { op(f: () -> Int ! {Ask[b]}, x: b) -> Int }\n";
    let give = "total fn give(x: c, f: () -> Int ! {Ask[c]}) -> Int { handle f() { ask() => resume(x) } }\n";
    let worker = "total fn worker() -> Int ! {Poly[Int]} { op(fn() { 4 + ask() }, 7) }\n";
    let refused = "handler for `Ask[b]`, where `b` is the operation `Poly.op`'s own type variable";
    let labels = [
        (format!("{poly}{give}{worker}total fn inner() -> Int ! {{Ask[Int]}} {{ handle worker() {{ op(f, x) => resume(give(x, f)) }} }}\ntotal fn run() -> Int {{ handle inner() {{ ask() => resume(100) }} }}\nfn main() ! Console {{ println(show(run())) }}\n"), Err(refused)),
        // A `?` throws at the operation's `Throw[b]`: refused where it
        // performs.
        ("effect Poly[a] { op(r: Result[Int, b]) -> Int }\ntotal fn worker() -> Int ! {Poly[Int]} { op(Err(\"x\")) + op(Ok(5)) }\nfn run() -> Int { handle worker() { op(r) => resume(handle { r? } { throw(e) => 100 }) } }\nfn main() ! Console { println(show(run())) }\n".to_string(), Err("This performs `Throw.throw` at `Throw[b]`, where `b` is the operation `Poly.op`'s own type variable")),
        (format!("{poly}{worker}total fn run() -> Int {{ handle worker() {{ op(f, x) => resume(handle f() {{ ask() => resume(x) }}) }} }}\nfn main() ! Console {{ println(show(run())) }}\n"), Err(refused)),
        (format!("{poly}type Wrap = Wrap(() -> Int ! {{Poly[Int]}})\n{give}total fn open(w: Wrap) -> Int {{ let Wrap(g) = w; handle g() {{ op(f2, x2) => resume(give(x2, f2)) }} }}\ntotal fn w0() -> Int ! {{Poly[Int]}} {{ op(fn() {{ open(ask()) }}, Wrap(fn() {{ 7 }})) }}\ntotal fn body() -> Int ! {{Ask[Wrap]}} {{ open(ask()) }}\ntotal fn run(p: Wrap) -> Int {{ handle body() {{ ask() => resume(p) }} }}\nfn main() ! Console {{ println(show(run(Wrap(w0)))) }}\n"), Err(refused)),
        // Two rules meet here. The termination check takes a function an
        // operation is given that performs `Ask[b]` to reach no handler, so
        // it accepts handling `Poly` and `Ask[Wrap]` in this program, which
        // would run `w` inside `w` without end. It may do so because a
        // handler at `b` is refused, and that refusal stops this program.
        ("effect Ask[a] { ask() -> a }\neffect Poly { op(x: b, f: () -> Int ! {Ask[b]}) -> Int }\ntype Wrap = Wrap(() -> Int ! {Poly})\ntotal fn run_poly(g: () -> Int ! {Poly | e}) -> Int ! e {\n  handle g() { op(x, f) => resume(handle f() { ask() => resume(x) }) }\n}\ntotal fn w() -> Int ! {Poly} { op(Wrap(fn() { 0 }), fn() { let Wrap(g) = ask(); run_poly(g) }) }\ntotal fn run() -> Int { handle { let Wrap(g) = ask(); run_poly(g) } { ask() => resume(Wrap(w)) } }\nfn main() ! Console { println(show(run())) }\n".to_string(), Err(refused)),
        // A type holding `b` (`Array[b]`): a generic function's handler,
        // its perform, and the evidence a call to it passes on are each
        // refused.
        ("effect Ask[a] { ask() -> a }\neffect Poly { op(x: Array[b], f: () -> Int ! {Ask[Int]}) -> Int ! {Ask[Int]} }\ntotal fn priv(x: c, f: () -> Int ! e) -> Int ! e {\n  handle { let _ = ask(); f() } { ask() => resume(x) }\n}\ntotal fn run() -> Int {\n  handle {\n    handle (op([10], fn() { 4 + ask() })) { op(x, f) => resume(priv(x, f)) }\n  } { ask() => resume(200) }\n}\nfn main() ! Console { println(show(run())) }\n".to_string(), Err("This call passes on the effect `Ask[Array[b]]`, where `b` is the operation `Poly.op`'s own type variable\nThis performs `Ask.ask` at `Ask[Array[b]]`, where `b` is the operation `Poly.op`'s own type variable, brought here by a clause handling `op`: only the code performing `op` knows what type it is. The running program finds the handler for an operation of `Ask` by the effect's type arguments")),
        (format!("effect Ask[a] {{ ask() -> a }}\n{give}total fn run() -> Int {{ give(7, fn() {{ 4 + ask() }}) + give(\"ab\", fn() {{ len(ask()) }}) }}\nfn main() ! Console {{ println(show(run())) }}\n"), Ok("13\n")),
        // A named handler at `b` is reached through its handle, not by
        // its type arguments.
        ("effect Ask[a] { ask() -> a }\neffect Poly { op(x: b) -> Int }\ntotal fn run() -> Int {\n  handle (op(7)) {\n    op(x) => resume(handle { let _ = h.ask(); 11 } as h { ask() => resume(x) })\n  }\n}\nfn main() ! Console { println(show(run())) }\n".to_string(), Ok("11\n")),
        // `b` only in a function type's effects: the run-time label is
        // `Ask[() -> Int]` whatever `b` is.
        ("effect Ask[a] { ask() -> a }\neffect Poly[a] { op(f: () -> Int ! {Ask[() -> Int ! {Ask[b]}]}, x: b) -> Int }\ntotal fn worker() -> Int ! {Poly[Int]} { op(fn() { 1 }, 7) }\ntotal fn run() -> Int { handle worker() { op(f, x) => resume(handle f() { ask() => resume(fn() { 2 }) }) } }\nfn main() ! Console { println(show(run())) }\n".to_string(), Ok("1\n")),
    ];
    let on_both = |name: &str, rows: &[(String, Result<&str, &str>)]| {
        checks(name, &rows.iter().map(|(s, w)| (s.as_str(), (*w).map_err(|m| m.lines().next().unwrap_or("")))).collect::<Vec<_>>());
        let t = TempDir::new(&format!("{name}-run"));
        for (i, (src, want)) in rows.iter().enumerate() {
            t.write("p.ker", src);
            for mode in ["--eval", "--native-only"] {
                let o = ker_in_timed(&t.0, &["run", mode, "p.ker"], 60);
                match want {
                    Ok(out) => assert_eq!((code(&o), text(&o.stdout)), (0, out.to_string()), "{name} {i} {mode}:\n{}", both(&o)),
                    Err(msg) => assert!(code(&o) == 1 && msg.lines().all(|m| both(&o).contains(m)), "{name} {i} {mode}:\n{}", both(&o)),
                }
            }
        }
    };
    on_both("effect-labels", &labels);
    // The running program tells labels apart by what it keeps of their
    // types: an index is an `Int`, an `F16` an `F32`, a tensor its element
    // type and axis sizes. Occurrences it can't tell apart keep their
    // order through a function value as if they might coincide; through a
    // calling function, or at data types of the program's own, they
    // reorder. A tensor parameter keeps its index sets, a tensor its
    // half-precision element type.
    let ask = "effect Ask[a] { ask() -> a }\nfn big() -> Fin[500] { match ix::from_int(499) { Some(x) => x, None => big() } }\nfn two() -> Fin[2] { match ix::from_int(1) { Some(x) => x, None => two() } }\n";
    let fin = |hd_arg: &str, row: &str, take: &str, give_big: &str, give_two: &str, call: &str| {
        format!("{ask}fn hd(g: () -> Int ! {{Ask[{hd_arg}] | e}}) -> Int ! {{Diverge | e}} {{ handle g() {{ ask() => resume({give_big}) }} }}\nfn body() -> Int ! {{{row}}} {{\n  {take}\n  if i == two() {{ 1 }} else {{ 0 }}\n}}\nfn run() -> Int ! Diverge {{ handle hd({call}) {{ ask() => resume({give_two}) }} }}\nfn main() ! {{Console, Diverge}} {{ println(show(run())) }}\n")
    };
    let ints = "values of types `Fin[2]` and `Fin[500]` are both plain integers, so the running program can't tell these two effects apart";
    let tensor = |hd_shape: &str, shape: &str, other: &str| {
        format!("effect Ask[a] {{ ask() -> a }}\ntype Two = A | B derive(Ix)\nfn hd(g: () -> Int ! {{Ask[Tensor[Int, {hd_shape}]] | e}}) -> Int ! e {{ handle g() {{ ask() => resume(tensor::from_array([5, 5])) }} }}\nfn body() -> Int ! {{Ask[Tensor[Int, {shape}]], Ask[Tensor[Int, {other}]]}} {{\n  let t: Tensor[Int, {shape}] = ask()\n  let xs = tensor::to_array(t)\n  xs[0] + xs[1]\n}}\nfn run() -> Int {{ handle hd(body) {{ ask() => resume(tensor::from_array([1, 2])) }} }}\nfn main() ! Console {{ println(show(run())) }}\n")
    };
    let half = "effect Ask[a] { ask() -> a }\nfn one() -> F16 { let t: Tensor[F16, Fin[1]] = tensor::ones(); t[0] }\nfn zero() -> F32 { let t: Tensor[F32, Fin[1]] = tensor::zeros(); t[0] }\nfn hd(g: () -> Int ! {Ask[F16] | e}) -> Int ! e { handle g() { ask() => resume(one()) } }\nfn body() -> Int ! {Ask[F32], Ask[F16]} { let x: F32 = ask(); if x == zero() { 1 } else { 0 } }\nfn run() -> Int { handle hd(body) { ask() => resume(zero()) } }\nfn main() ! Console { println(show(run())) }\n";
    let run_time = [
        (fin("Fin[500]", "Ask[Fin[2]], Ask[Fin[500]]", "let i: Fin[2] = ask()", "big()", "two()", "body"), Err(ints)),
        (fin("Fin[500]", "Ask[Fin[2]], Ask[Fin[500]]", "let i: Fin[2] = ask()", "big()", "two()", "fn() { body() }"), Ok("1\n")),
        (format!("type Box[t] = Box(t)\n{}", fin("Box[Fin[500]]", "Ask[Box[Fin[2]]], Ask[Box[Fin[500]]]", "let Box(i): Box[Fin[2]] = ask()", "Box(big())", "Box(two())", "body")), Err(ints)),
        (format!("type Small = Small(Fin[2])\ntype Big = Big(Fin[500])\n{}", fin("Big", "Ask[Small], Ask[Big]", "let Small(i) = ask()", "Big(big())", "Small(two())", "body")), Ok("1\n")),
        (half.to_string(), Err("values of types `F32` and `F16` are both 32-bit floats")),
        (half.replace("hd(body)", "hd(fn() { body() })"), Ok("1\n")),
        (tensor("Fin[2]", "(Fin[2],)", "Fin[2]"), Err("tensors of types `Tensor[Int, (Fin[2],)]` and `Tensor[Int, Fin[2]]` are alike")),
        (tensor("Fin[2]", "Two", "Fin[2]"), Err("tensors of types `Tensor[Int, Two]` and `Tensor[Int, Fin[2]]` are alike")),
        (tensor("Fin[2]", "Two", "Fin[2]").replace("hd(body)", "hd(fn() { body() })"), Ok("3\n")),
        (tensor("Fin[3]", "Fin[2]", "Fin[3]").replace("[5, 5]", "[5, 5, 5]"), Ok("3\n")),
        ("effect Sh[s] { get() -> Tensor[Int, s] }\nfn hd(g: () -> Int ! {Sh[Fin[3]] | e}) -> Int ! e { handle g() { get() => resume(tensor::from_array([100, 100, 100])) } }\nfn body() -> Int ! {Sh[Fin[2]], Sh[Fin[3]]} {\n  let xs = tensor::to_array(get())\n  xs[0] + xs[1]\n}\nfn run() -> Int { handle hd(body) { get() => resume(tensor::from_array([1, 2])) } }\nfn main() ! Console { println(show(run())) }\n".to_string(), Ok("3\n")),
        ("effect Ask[a] { ask() -> a }\nfn hd(g: () -> Int ! {Ask[Tensor[F16, Fin[1]]] | e}) -> Int ! e { handle g() { ask() => resume(tensor::ones()) } }\nfn body() -> Int ! {Ask[Tensor[BF16, Fin[1]]], Ask[Tensor[F16, Fin[1]]]} {\n  let t: Tensor[BF16, Fin[1]] = ask()\n  let z: Tensor[BF16, Fin[1]] = tensor::zeros()\n  if t[0] == z[0] { 1 } else { 0 }\n}\nfn run() -> Int { handle hd(body) { ask() => resume(tensor::zeros()) } }\nfn main() ! Console { println(show(run())) }\n".to_string(), Ok("1\n")),
    ];
    on_both("run-time-labels", &run_time);
    // A device session, a named handler's scope and a data type's
    // effect-row argument stand for no values: every site gives a label
    // holding one the same run-time argument, and the program runs.
    let session = |decls: &str, handled: &str| format!("{decls}fn run() -> Int ! {{DeviceOpen, Throw[DeviceError]}} {{\n  with gpu <- device::open(\"reference\")\n  let h: Tensor[Float, Fin[2]] = tensor::ones()\n  let dt = device::to_device(gpu, h)\n  {handled}\n}}\nfn main() ! {{Console, DeviceOpen}} {{\n  let r = handle run() {{ throw(_) => -1 }}\n  println(show(r))\n}}\n");
    checks("labels-without-values", &[
        (&session("type Tag[d] = Tag(Int)\neffect Ask[a] { ask() -> a }\nfn mk_tag(dt: DeviceTensor[Float, Fin[2], d]) -> Tag[d] { let _ = dt; Tag(42) }\n", "let tag = mk_tag(dt)\n  handle { let Tag(n) = ask(); n } { ask() => resume(tag) }"), Ok("42\n")),
        (&session("type DevErr[d] = DevErr(Int)\nfn mk_err(dt: DeviceTensor[Float, Fin[2], d]) -> DevErr[d] { let _ = dt; DevErr(42) }\n", "handle { throw(mk_err(dt)) } { throw(DevErr(n)) => n }"), Ok("42\n")),
        (&session("effect AskDev[d] { ask_d() -> DeviceTensor[Float, Fin[2], d] }\n", "let back = handle { device::to_host(gpu, ask_d()) } { ask_d() => resume(dt) }\n  if back[0] == 1.0 { 42 } else { 0 }"), Ok("42\n")),
        ("type Work[e] = Work(() -> Int ! e)\neffect Ask[a] { ask() -> a }\nfn provide(v: t, body: () -> Int ! {Ask[t] | e}) -> Int ! e { handle body() { ask() => resume(v) } }\nfn run_work(w: Work[e]) -> Int ! e { let Work(f) = w; f() }\nfn main() ! Console {\n  let f: () -> Int = fn() { 42 }\n  let w = Work(f)\n  println(show(provide(w, fn() { let got = ask(); let _ = if false { got } else { w }; run_work(got) })))\n}\n", Ok("42\n")),
        ("cap effect Cell { tag() -> Int }\neffect AskS[s] { ask_s() -> Int }\ntotal fn use_s(f: () -> Int ! {Cell@s}) -> Int ! {AskS[s]} { let _ = f; ask_s() }\ntotal fn run() -> Int {\n  handle {\n    handle use_s(fn() { h.tag() }) { ask_s() => resume(42) }\n  } as h { tag() => resume(1) }\n}\nfn main() ! Console { println(show(run())) }\n", Ok("42\n")),
    ]);
}

#[test]
fn a_handler_of_an_effect_whose_parameter_is_an_effect_row_runs() {
    // An effect's argument of kind effect row is kept by no run-time label:
    // the handler and the perform meet, and the clause's answer is printed.
    checks("effect-row-parameter", &[("effect Run[e] { ctl go(f: () -> Int ! e) -> Int }\nfn h(body) {\n  handle body() {\n    go(f) => 0\n  }\n}\nfn main() ! Console {\n  println(show(h(fn() { go(fn() { println(\"a\"); 1 }) })))\n}\n", Ok("0\n"))]);
}

#[test]
fn a_function_value_keeps_the_order_of_one_effect_at_two_rows() {
    // `Run[{B}]` and `Run[{A}]` are one label at run time, so a function
    // value can't be used at a type that lists them in the other order.
    let decls = "effect A { a() -> Int }\neffect B { b() -> Int }\neffect Run[e] { go(f: () -> Int ! e) -> Int }\nfn h1(body) { handle body() { go(f) => resume(1) } }\nfn h2(body) { handle body() { go(f) => resume(2) } }\nfn call(k) { k() }\n";
    let main = "fn main() ! Console {\n  let fa: () -> Int ! {A} = fn() { a() }\n  let fb: () -> Int ! {B} = fn() { b() }\n  let k = fn() { if false { go(fb) } else { go(fa) } }\n  let other = fn() { if false { go(fa) } else { go(fb) } }\n  let k2 = if true { k } else { other }\n  println(show(h1(fn() { h2(fn() { call(k2) }) })))\n}\n";
    checks("effect-row-reorder", &[(&format!("{decls}{main}"), Err("This function value is used at a type that lists"))]);
}

#[test]
fn every_command_judges_the_labels_of_functions_nothing_calls() {
    // A handler at an operation's own type variable is refused wherever it
    // is written, called or not, by every command: in a single file, in a
    // library package and in a package that depends on it.
    let bad = "effect Ask[a] { ask() -> a }\neffect Poly { op(x: b) -> Int }\npub total fn bad() -> Int {\n  handle (op(7)) {\n    op(x) => resume(handle { let _ = ask(); 1 } { ask() => resume(x) })\n  }\n}\npub fn good() -> Int = 42\n";
    let refused = "This `handle` installs a handler for `Ask[b]`";
    let t = TempDir::new("judge-uncalled");
    t.write("one.ker", &format!("{bad}fn main() ! Console {{ println(show(good())) }}\n"));
    for args in [&["check", "one.ker"][..], &["run", "--eval", "one.ker"], &["run", "--native-only", "one.ker"]] {
        let o = ker_in_timed(&t.0, args, 120);
        assert!(code(&o) == 1 && both(&o).contains(refused), "{args:?}: {}", both(&o));
    }
    let toml = |n: &str, deps: &str| format!("[package]\nname = \"{n}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n{deps}");
    t.write("mylib/ker.toml", &toml("mylib", ""));
    t.write("mylib/src/lib.ker", bad);
    t.write("app/ker.toml", &toml("app", "\n[dependencies]\nmylib = { path = \"../mylib\" }\n"));
    t.write("app/src/main.ker", "use mylib::{good}\nfn main() ! Console { println(show(good())) }\n");
    for (dir, args) in [("mylib", &["check", "."][..]), ("mylib", &["test", "."]), ("app", &["check", "."]), ("app", &["run", "--eval", "."]), ("app", &["run", "--native-only", "."])] {
        let o = ker_in_timed(&t.0.join(dir), args, 300);
        assert!(code(&o) == 1 && both(&o).contains(refused), "{dir} {args:?}: {}", both(&o));
    }
}

#[test]
fn plain_data_holds_no_capability_or_continuation() {
    checks("plain-data-refs", &[
        (r#"cap effect Vault { get() -> Int }
fn helper(d: a, x: b) -> b where Data[b] { let _ = d; x }
fn load(x: b) -> b ! {ReadFS, Throw[IoError]} where Data[b] { fs::open_read_dir(".", fn(d) { helper(d, x) }) }
fn first() -> Int ! {ReadFS, Throw[IoError]} { fs::open_read_dir(".", fn(d) { let p = (42, d); let r = { n: p.0, dir: d }; r.n }) }
fn main() ! Console {
  let a = handle { let run = fn(k: () -> Int) { h.get() + k() }; with run; 40 } as h { get() => resume(2) }
  println(show(a))
}
"#, Ok("42\n")),
        (r#"effect Ask { ctl ask() -> Int }
fn f() -> Int ! Sync = handle { ask() } { ask() => { let p = (42, resume); let c = shared::new(p.0); let k = p.1; k(shared::read(c)) } }
"#, Ok("")),
    ]);
}

#[test]
fn a_send_bound_checks_only_the_arguments_it_names() {
    checks("send-own-args", &[
        (r#"effect Ask { ctl ask() -> Int }
fn mk(seed: a) -> (((Int) -> Int) -> Int) where Send[a] = fn(cb) { cb(1) }
fn f() -> Int = handle { ask() } { ask() => { let r = mk(0); r(fn(n) { resume(n) }) } }
fn main() ! Console { println(show(f())) }
"#, Ok("1\n")),
        (r#"effect Ask { ctl ask() -> Int }
fn cache(f: () -> a) -> a where Send[a] = f()
fn f() -> Int = handle { ask() } { ask() => cache(fn() { resume(1) }) }
fn main() ! Console { println(show(f())) }
"#, Ok("1\n")),
    ]);
}

#[test]
fn given_bounds_and_prelude_methods_are_found() {
    let deep: String = (1..22).map(|i| format!("struct D{i} {{ a: D{}, b: D{} }}\n", i - 1, i - 1)).collect();
    checks("bounds-and-methods", &[
        ("fn same(a: { x: Int | m }, b: { x: Int | m }) -> Bool where Eq[{ x: Int | m }] = a == b\nfn main() ! Console { println(show(same({ x: 1, y: 2 }, { x: 1, y: 3 }))) }\n", Ok("false\n")),
        ("fn bad(a: { x: Int | m }, b: { x: Int | m }) -> Bool = a == b\n", Err("Add `where Eq[m]`")),
        ("fn good(a: { x: Int | m }, b: { x: Int | m }) -> Bool where Eq[m] = a == b\nfn main() ! Console { println(show(good({ x: 1, y: 2 }, { x: 1, y: 3 }))) }\n", Ok("false\n")),
        ("use std::bigint\nfn main() ! Console { let n = bigint::from_int(1); println(show(n.show() == show(n))) }\n", Ok("true\n")),
        ("trait T[a] { fn go(self: a) -> Int }\nimpl T[() -> Int ! e] where OneShot[e] { fn go(self) { 1 } }\nfn main() ! Console { let f: () -> Int = fn() { 42 }; println(show(f.go())) }\n", Ok("1\n")),
        ("trait T[a] { fn go(self: a) -> Int }\nimpl T[() -> a ! e] where OneShot[a] { fn go(self) { 1 } }\n", Err("")),
        // A chain of structs that each hold two of the one before.
        (&format!("struct D0 {{ x: Int, y: Int }}\n{deep}total fn f(p: D21) -> Shared[D21] ! Sync = shared::new(p)\n"), Ok("")),
    ]);
}

#[test]
fn associated_types_need_their_impl_and_kind() {
    let inner = "trait Inner[a] { type Item; fn item(x: a) -> Item }\ntrait Outer[a] { fn num(x: a) -> Int }\nstruct Wrap[a] { v: a }\nimpl Inner[String] { type Item = String; fn item(x) = x }\nimpl Inner[Bool] { type Item = Int; fn item(x) = if x { 1 } else { 0 } }\nimpl Outer[Wrap[a]] where Inner[a, Item = Int] { fn num(w) = item(w.v) + 1 }\n";
    let cases = [
        (format!("{inner}fn main() ! Console {{ println(show(num(Wrap {{ v: true }}))) }}\n"), Ok("2\n")),
        (format!("{inner}fn main() ! Console {{ println(show(num(Wrap {{ v: \"s\" }}))) }}\n"), Err("TYPE MISMATCH")),
        ("trait Tr[a] { type Out; fn id_out(x: a, y: Out) -> Out }\ntype Work[e] = Work(() -> Int ! e)\nimpl Tr[Work[e]] { type Out = Array[e]; fn id_out(w, y) = y }\n".into(), Err("KIND MISMATCH")),
        ("trait Tr[a] { type Out; fn mk(x: a) -> Out }\nfn f(x: a, y: a::Out) -> a::Out { y }\n".into(), Err("MISSING BOUND")),
        ("fn bad(c: Cursor[Int]) -> Option[Int] { match next(c) { Some((x, _)) => Some(x), None => None } }\n".into(), Err("Iterator[Cursor[Int]]")),
        ("fn bad(c: Cursor[c]) -> Option[Int] where Iterable[c] { match next(c) { Some((x, _)) => Some(x), None => None } }\n".into(), Err("Iterator[Cursor[c]]")),
        ("fn bad(c: i) -> Option[Int] where Iterator[i, Item = String] { match next(c) { Some((x, _)) => Some(x), None => None } }\n".into(), Err("TYPE MISMATCH")),
        ("fn main() ! Console { match next(iter([7])) { Some((x, _)) => println(show(x)), None => println(\"none\") } }\n".into(), Ok("7\n")),
        ("trait Parse[a] { type Err; fn parse(s: String) -> a ! Throw[Err]; fn with_parse(f: () -> a ! Throw[Err]) -> a ! Throw[Err] }\n".into(), Ok("")),
        ("fn set_zero(c: c, v: String) -> c where IndexSet[c, Key = Int, Val = String] { set_at(c, 0, v) }\nfn main() ! Console { println(show(set_zero([\"a\"], \"b\"))) }\n".into(), Ok("[\"b\"]\n")),
    ];
    checks("assoc-types", &cases.iter().map(|(s, w)| (s.as_str(), *w)).collect::<Vec<_>>());
}

#[test]
fn replay_compares_what_has_an_eq() {
    let t = TempDir::new("replay-eq");
    t.write("ker.toml", "[package]\nname = \"rp\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    t.write("src/key.ker", "pub opaque struct Key { n: Int }\nimpl Eq[Key] { fn eq(a: Key, b: Key) -> Bool = a.n == b.n }\npub fn mk(n: Int) -> Key = Key { n }\npub opaque struct Secret { n: Int }\npub fn hide(n: Int) -> Secret = Secret { n }\n");
    let main = |k: usize| format!("use rp::key::{{Key, Secret, mk, hide}}\nstruct Wrap {{ s: Secret }}\neffect Fetch {{ fetch(k: Key, w: Wrap) -> Int }}\nfn main() ! Console {{\n  let (a, tr) = handle {{ Fetch::record(fn() {{ fetch(mk(1), Wrap {{ s: hide(1) }}) }}) }} {{ fetch(_, _) => resume(100) }}\n  println(\"{{a}} {{Fetch::replay(tr, fn() {{ fetch(mk({k}), Wrap {{ s: hide(2) }}) }})}}\")\n}}\n");
    t.write("src/main.ker", &main(1));
    let o = ker_in(&t.0, &["run", "."]);
    assert!(code(&o) == 0 && String::from_utf8_lossy(&o.stdout) == "100 100\n", "{}", both(&o));
    t.write("src/main.ker", &main(999));
    let o = ker_in(&t.0, &["run", "."]);
    assert!(code(&o) == 3 && both(&o).contains("replay_follows_the_recorded_transcript"), "{}", both(&o));
}

#[test]
fn every_run_of_a_law_body_has_to_hold() {
    let t = TempDir::new("law-runs");
    let src = |law: &str| format!("effect E {{\n  step() -> Bool\n  law always() {{ {law} }}\n}}\nfn run_twice(body: () -> a ! {{E | e}}) -> a ! e {{\n  handle {{ let _ = body(); body() }} state seen = false {{\n    step() => {{ let r = seen; seen = true; resume(r) }},\n  }}\n}}\ntest laws E for run_twice\n");
    for (law, want) in [("step()", 1), ("step() or true", 0)] {
        t.write("p.ker", &src(law));
        let o = ker_in(&t.0, &["test", "p.ker"]);
        assert_eq!(code(&o), want, "{law}: {}", both(&o));
    }
}

#[test]
fn a_dependencys_program_opens_no_devices_for_its_users() {
    let t = TempDir::new("dep-main-device");
    let toml = |n: &str, deps: &str| format!("[package]\nname = \"{n}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n{deps}");
    t.write("dep/ker.toml", &toml("dep", ""));
    t.write("dep/src/lib.ker", "pub fn one() -> Int = 1\n");
    t.write("dep/src/main.ker", "fn main() ! {Console, DeviceOpen} {\n  let r = handle { device::open(\"metal\", fn(gpu) { let _ = gpu; 1 }) } { throw(_) => 0 }\n  println(show(r))\n}\n");
    t.write("app/ker.toml", &toml("app", "\n[dependencies]\ndep = { path = \"../dep\" }\n"));
    t.write("app/src/main.ker", "use dep::{one}\nfn main() ! Console { println(show(one())) }\n");
    let o = ker_in(&t.0.join("app"), &["check", "."]);
    assert_eq!(code(&o), 0, "{}", both(&o));
}

#[test]
fn a_tail_resume_in_a_loop_body_or_other_exit_runs_on_both_backends() {
    let t = TempDir::new("tail-resume");

    // 1. Direct tail `resume(x)` in `for` loop (Unit and owned String return),
    //    `while` loop with threaded `var`, `if`/`match` arms in loop tail,
    //    one-shot `ctl` in loop, stateful handler, and tail closure in loop.
    let src = "\
effect Choose {
  multi choose(xs: Array[Int]) -> Int
}
effect Pick {
  ctl pick(xs: Array[Int]) -> Int
}
effect Step {
  multi step(xs: Array[Int]) -> Int
}
effect Ask {
  ctl ask() -> Int
}

fn generic_tail(body: () -> a ! Ask) -> a {
  handle { body() } {
    ask() => {
      let f = fn() { resume(42) }
      f()
    }
  }
}

fn main() ! Console {
  // for-in over Array, Unit handled result
  handle {
    let x = Choose::choose([1, 2, 3])
    println(\"arr:{x}\")
  } {
    choose(xs) => {
      for x in xs {
        resume(x)
      }
    }
  }

  // while loop with threaded var ending in resume
  handle {
    let x = Choose::choose([10, 20])
    println(\"while:{x}\")
  } {
    choose(xs) => {
      var i = 0
      while i < len(xs) {
        let v = xs[i]
        i += 1
        resume(v)
      }
    }
  }

  // non-Unit owned String handled result discarded at end of loop body (no leak)
  let _ = handle {
    let x = Choose::choose([4, 5])
    let s = \"owned:{x}\"
    println(s)
    s
  } {
    choose(xs) => {
      for x in xs {
        resume(x)
      }
      \"done\"
    }
  }

  // one-shot ctl inside loop if-arm
  handle {
    let x = Pick::pick([1, 2, 3])
    println(\"ctl:{x}\")
  } {
    pick(xs) => {
      for x in xs {
        if x == 2 {
          resume(x)
        }
      }
    }
  }

  // match in loop tail + inline_tail_closure in loop tail
  handle {
    let x = Choose::choose([1, 2])
    println(\"clo:{x}\")
  } {
    choose(xs) => {
      for x in xs {
        match x {
          1 => {
            let go = fn() {
              println(\"in_go\")
              resume(100)
            }
            go()
          }
          _ => resume(x * 10)
        }
      }
    }
  }

  // stateful multi handler with loop ending in resume
  handle {
    let x = Step::step([1, 2, 3])
    println(\"st:{x}\")
  } state n = 10 {
    step(xs) => {
      n += 1
      for x in xs {
        resume(x + n)
      }
    }
  }

  // Exit::Join (if mutating var) with direct resume and inline_tail_closure
  let j = handle {
    let a = Ask::ask()
    a * 10
  } {
    ask() => {
      var v = 1
      let r = if true {
        v = 2
        let x = v
        let f = fn() { resume(x) }
        f()
      } else {
        v = 3
        resume(v)
      }
      r + v
    }
  }
  println(\"join:{j}\")

  // generic handler with inline_tail_closure in Exit::Value
  println(\"gen:{generic_tail(fn() { Ask::ask() + 1 })}\")
}
";
    let out = parity(&t.0, "tail_resume", src);
    assert_eq!(
        out,
        "arr:1\narr:2\narr:3\nwhile:10\nwhile:20\nowned:4\nowned:5\nctl:2\nin_go\nclo:100\nclo:20\nst:12\nst:13\nst:14\njoin:22\ngen:43\n"
    );
}

#[test]
fn named_dot_call_arguments_are_captured_like_any_other() {
    let t = TempDir::new("named-arg-captures");
    // Each function is lifted into handler bodies and clauses, so a local its
    // named arguments mention must be among the captures.
    let out = parity(
        &t.0,
        "named_args",
        r#"
cap effect H[a] { ctl scoped(tag: a, step: Int = 7, k: () -> Int = fn() { 0 }) -> Int; ctl op(x: Int, y: a) -> Int }
effect S { ctl go(k: () -> Int) -> Int }
fn named(i: Int) -> Int { handle { h.op(y: i, x: 1) } as h { scoped(t, s, k) => resume(k()), op(x, y) => resume(x * 10 + y) } }
fn crossing(i: Int) -> (Int, Int) {
  handle {
    let a = handle { with h.scoped(step: 5, tag: i); 3 } as h {
      scoped(tag, step, k) => { let r = resume; r(tag + step * 100 + k()) },
      op(x, y) => resume(x + y),
    };
    with go();
    a
  } state n = 10 {
    go(k) => { n = n + 1; let r = resume; let v = k(); let fs = [r]; (fs[0])(v) },
    return(x) => (x, n),
  }
}
fn main() ! Console { println(show(named(2))); println(show(crossing(1))) }
"#,
    );
    assert_eq!(out, "12\n(504, 11)\n");
}

#[test]
fn scoped_operations_find_the_activation_their_handle_names() {
    let t = TempDir::new("scoped-activations");

    // Every case below escapes or re-enters a scoped handler (`with`, `var`,
    // or `handle ... as h`): native code must reach the activation the handle
    // names, or trap as the evaluator does when that one is gone.
    let cases: &[(&str, &str, i32, Option<&str>)] = &[
        (
            "continuation_of_an_inner_activation_resumed_in_the_outer_body",
            r#"
effect Ask { multi ask(i: Int) -> Int }
effect Out { multi yld(i: Int) -> Int }
type K = Done(Int) | More(() -> Int ! {Diverge}, (Int) -> K ! {Diverge})
fn go(n: Int) -> K {
  handle {
    handle {
      let a = h.ask(n);
      let r = if n > 0 {
        match go(n - 1) {
          More(_, k) => match k(100 * n) { Done(x) => x, More(_, k2) => match k2(7) { Done(y) => y + h.ask(50), More(_, _) => 0 - 1 } },
          Done(x) => x,
        }
      } else { yld(1) + h.ask(2) + yld(3) };
      let b = h.ask(n + 10);
      a * 1000 + r * 10 + b
    } as h { ask(i) => resume(i + n * 1000), return(x) => x }
  } {
    yld(i) => More(fn() { i }, fn(v: Int) { resume(v) }),
    return(x) => Done(x),
  }
}
fn fin(k: K) -> Int { match k { Done(x) => x, More(_, f) => fin(f(5)) } }
fn main() ! Console { for n in range(0, 4) { println(show(fin(go(n)))) } }
"#,
            0,
            Some("130\n1023511\n12239122\n125397233\n"),
        ),
        (
            "one_effect_at_several_arguments",
            r#"
effect E[a] { tick() -> Int, put(x: a) -> Unit }
fn pass(f: () -> a ! e) -> a ! e { f() }
fn main() ! Console {
  let a = handle pass(fn() { h.tick() }) as h { tick() => resume(1), put(_x) => resume() };
  let b = handle pass(fn() { h.put(3); h.tick() }) as h { tick() => resume(2), put(x) => { println("i {x}"); resume() } };
  let c = handle pass(fn() { h.put("s"); h.tick() }) as h { tick() => resume(3), put(x) => { println("s {x}"); resume() } };
  let d = handle pass(fn() { h.put([]); h.tick() }) as h { tick() => resume(4), put(x) => { println("n {array::len(x)}"); resume() } };
  let e = handle pass(fn() { h.put([7]); h.tick() }) as h { tick() => resume(5), put(x) => { println("a {show(x)}"); resume() } };
  let f = handle pass(fn() { h.put(None); h.tick() }) as h { tick() => resume(6), put(x) => { println("o {is_none(x)}"); resume() } };
  let g = handle pass(fn() { h.put(Some(1)); h.tick() }) as h { tick() => resume(7), put(x) => { println("o {show(x)}"); resume() } };
  println(show([a, b, c, d, e, f, g]))
}
fn is_none(x: Option[a]) -> Bool { match x { None => true, Some(_) => false } }
"#,
            0,
            Some("i 3\ns s\nn 0\na [7]\no true\no Some(1)\n[1, 2, 3, 4, 5, 6, 7]\n"),
        ),
        (
            "operations_that_do_not_mention_every_effect_parameter",
            r#"
effect Stack[a, b] { push(x: a) -> Unit, tag(x: b) -> Unit, size() -> Int }
fn pass(f: () -> a ! e) -> a ! e { f() }
fn count(xs: Array[a], t: b) -> Int {
  handle {
    let _ = pass(fn() { for x in xs { s.push(x) }; s.tag(t) });
    let size = s.size;
    { with pass(); s.size() + size() }
  } state n = 0 as s {
    push(_x) => { n += 1; resume() },
    tag(_x) => { n += 10; resume() },
    size() => resume(n),
  }
}
fn main() ! Console {
  println(show([count([1, 2], "x"), count(["a"], 2.5), count([[1]], (1, 2)), count([1.5, 2.5, 3.5], 1)]))
}
"#,
            0,
            Some("[24, 22, 22, 26]\n"),
        ),
        (
            "m01_resume_reentry",
            r#"
effect Pause {
  ctl pause() -> (() -> Int),
}
fn run_cb(cb: (() -> Int) -> Int ! e, body: () -> Int) -> Int ! e { cb(body) }
fn owner(n: Int, cb: (() -> Int) -> Int ! e) -> Int ! e {
  with run_cb(cb)
  return n * 100 + 7
}
fn main() ! Console {
  let res = handle {
    let body1 = pause()
    owner(0, fn(_b0) { body1() }) + 1000
  } {
    pause() => owner(1, fn(body1) { resume(body1) }),
  }
  println(show(res))
}
"#,
            0,
            Some("107\n"),
        ),
        (
            "m01b_resume_stored",
            r#"
effect Pause {
  ctl pause() -> (() -> Int),
}
fn run_cb(cb: (() -> Int) -> Int ! e, body: () -> Int) -> Int ! e { cb(body) }
fn owner(n: Int, cb: (() -> Int) -> Int ! e) -> Int ! e {
  with run_cb(cb)
  return n * 100 + 7
}
fn main() ! Console {
  let res = handle {
    let body1 = pause()
    owner(0, fn(_b0) { body1() }) + 1000
  } {
    pause() => {
      let box = (resume, 0)
      owner(1, fn(body1) { (box.0)(body1) })
    },
  }
  println(show(res))
}
"#,
            0,
            Some("107\n"),
        ),
        (
            "m02_par_map_indirect",
            r#"
fn run_with(pm: (Array[Int], (Int) -> Int) -> Array[Int], n: Int, body: () -> Int) -> Int {
  if n == 0 { body() } else { pm([0], fn(_i) { owner(0, pm, body) })[0] + 1000 }
}
fn owner(n: Int, pm: (Array[Int], (Int) -> Int) -> Array[Int], cb: () -> Int) -> Int {
  with run_with(pm, n)
  if n == 0 { return cb() } else { return 107 }
}
fn main() ! Console {
  let pm = par_map
  println(show(owner(1, pm, fn() { 999 })))
}
"#,
            3,
            Some(""),
        ),
        (
            "m02b_par_map_global",
            r#"
let g_pm: (Array[Int], (Int) -> Int) -> Array[Int] = par_map
fn run_with(n: Int, body: () -> Int) -> Int {
  if n == 0 { body() } else { g_pm([0], fn(_i) { owner(0, body) })[0] + 1000 }
}
fn owner(n: Int, cb: () -> Int) -> Int {
  with run_with(n)
  if n == 0 { return cb() } else { return 107 }
}
fn main() ! Console {
  println(show(owner(1, fn() { 999 })))
}
"#,
            3,
            Some(""),
        ),
        (
            "m03_core_impl_show",
            r#"
struct Wrap { body: () -> Int ! {} }
impl Show[Wrap] {
  fn show(w: Wrap) -> String { show(owner(0, fn(_b0) { (w.body)() }) + 1000) }
}
total fn run_with(cb: (() -> Int ! {}) -> Int ! {}, body: () -> Int ! {}) -> Int { cb(body) }
total fn owner(n: Int, cb: (() -> Int ! {}) -> Int ! {}) -> Int {
  with run_with(cb)
  return n * 100 + 7
}
fn main() ! Console {
  let res = [1].map(fn(k) {
    owner(k, fn(body1) { str::len(show([Wrap { body: body1 }])) })
  })[0]
  println(show(res))
}
"#,
            3,
            None,
        ),
        (
            "m04_core_impl_eq",
            r#"
struct Wrap { body: () -> Int ! {} }
impl Eq[Wrap] {
  fn eq(a: Wrap, _b: Wrap) -> Bool { owner(0, fn(_b0) { (a.body)() }) == 107 }
}
total fn run_with(cb: (() -> Int ! {}) -> Int ! {}, body: () -> Int ! {}) -> Int { cb(body) }
total fn owner(n: Int, cb: (() -> Int ! {}) -> Int ! {}) -> Int {
  with run_with(cb)
  return n * 100 + 7
}
fn main() ! Console {
  let res = [1].map(fn(k) {
    owner(k, fn(body1) {
      let w = Wrap { body: body1 }
      if [w] == [w] { 999 } else { 888 }
    })
  })[0]
  println(show(res))
}
"#,
            3,
            None,
        ),
        (
            "m05_core_impl_ord",
            r#"
struct Wrap { body: () -> Int ! {} }
impl Eq[Wrap] { fn eq(_a: Wrap, _b: Wrap) -> Bool { true } }
impl Ord[Wrap] {
  fn cmp(a: Wrap, _b: Wrap) -> Ordering { cmp(owner(0, fn(_b0) { (a.body)() }), 107) }
}
total fn run_with(cb: (() -> Int ! {}) -> Int ! {}, body: () -> Int ! {}) -> Int { cb(body) }
total fn owner(n: Int, cb: (() -> Int ! {}) -> Int ! {}) -> Int {
  with run_with(cb)
  return n * 100 + 7
}
fn main() ! Console {
  let res = [1].map(fn(k) {
    owner(k, fn(body1) {
      let w = Wrap { body: body1 }
      match cmp([w], [w]) { Equal => 999, _ => 888 }
    })
  })[0]
  println(show(res))
}
"#,
            3,
            None,
        ),
        (
            "m06_non_resuming_clause",
            r#"
effect Escape { ctl abort_with(cb: () -> Int) -> Int }
fn run_with(cb: (() -> Int) -> Int ! e, body: () -> Int) -> Int ! e { cb(body) }
fn owner(n: Int, cb: (() -> Int) -> Int ! e) -> Int ! e {
  with run_with(cb)
  return n * 100 + 7
}
fn main() ! Console {
  let res = handle {
    owner(1, fn(body1) { abort_with(body1) })
  } {
    abort_with(body1) => owner(0, fn(_b0) { body1() }) + 1000,
  }
  println(show(res))
}
"#,
            3,
            None,
        ),
        (
            "m07_outer_return_clause",
            r#"
effect Dummy { nop() -> Unit }
fn run_with(cb: (() -> Int) -> Int ! e, body: () -> Int) -> Int ! e { cb(body) }
fn owner(n: Int, cb: (() -> Int) -> Int ! e) -> Int ! e {
  with run_with(cb)
  return n * 100 + 7
}
fn main() ! {Console, Sync} {
  let slot = shared::new(fn() { 0 })
  let res = handle {
    owner(1, fn(body1) { let _ = shared::swap(slot, body1); 0 })
  } {
    return(_) => {
      let b1 = shared::read(slot)
      owner(0, fn(_b0) { b1() }) + 1000
    },
    nop() => resume(()),
  }
  println(show(res))
}
"#,
            3,
            None,
        ),
        (
            "m08_outer_finally_clause",
            r#"
effect Abort { bail() -> Never }
fn run_with(cb: (() -> Int) -> Int ! e, body: () -> Int) -> Int ! e { cb(body) }
fn owner(n: Int, cb: (() -> Int) -> Int ! e) -> Int ! e {
  with run_with(cb)
  return n * 100 + 7
}
fn main() ! {Console, Sync} {
  let slot = shared::new(fn() { 0 })
  let out = shared::new(0)
  let _ = handle {
    owner(1, fn(body1) { let _ = shared::swap(slot, body1); bail() })
  } {
    bail() => -1,
    finally => {
      let b1 = shared::read(slot)
      let _ = shared::swap(out, owner(0, fn(_b0) { b1() }) + 1000)
      ()
    },
  }
  println(show(shared::read(out)))
}
"#,
            3,
            None,
        ),
        (
            "m09_task_spawn_finally",
            r#"
fn run_with(n: Int, body: () -> Int) -> Int ! {Async[Int], Throw[String]} {
  if n == 0 {
    body()
  } else {
    let _ = task::spawn_finally(fn() { 0 }, fn() {
      match attempt(fn() { let (r, _) = task::group(fn() { owner(0, body) }); r }) {
        Ok(v) => v + 1000,
        Err(_) => -2,
      }
    })
    throw("abort")
  }
}
fn owner(n: Int, cb: () -> Int) -> Int ! {Async[Int], Throw[String]} {
  with run_with(n)
  if n == 0 { return cb() } else { return 107 }
}
fn main() ! Console {
  match attempt(fn() { task::group(fn() { owner(1, fn() { 999 }) }) }) {
    Ok((v, _)) => println(show(v)),
    Err(e) => println("err:" ++ e),
  }
}
"#,
            3,
            None,
        ),
        (
            "m10_sequential_with_escape",
            r#"
fn run_with(cb: (() -> Int) -> Int ! e, body: () -> Int) -> Int ! e { cb(body) }
fn owner(n: Int, cb: (() -> Int) -> Int ! e) -> Int ! e {
  with run_with(cb)
  return n * 100 + 7
}
fn main() ! {Console, Sync} {
  let slot = shared::new(fn() { 0 })
  let _ = owner(1, fn(body1) { let _ = shared::swap(slot, body1); 0 })
  let saved = shared::read(slot)
  println(show(owner(0, fn(_b0) { saved() })))
}
"#,
            3,
            None,
        ),
        (
            "m10b_direct_shared_with_escape",
            r#"
fn save_body(slot: Shared[() -> Int], body: () -> Int) -> Int ! Sync {
  let _ = shared::swap(slot, body)
  0
}
fn owner(n: Int, slot: Shared[() -> Int]) -> Int ! Sync {
  if n == 0 {
    with _ <- (fn(k) { let saved = shared::read(slot); let _ = saved(); k(()) })
    return 7
  } else {
    with save_body(slot)
    return 107
  }
}
fn main() ! {Console, Sync} {
  let slot = shared::new(fn() { 0 })
  let _ = owner(1, slot)
  println(show(owner(0, slot)))
}
"#,
            3,
            None,
        ),
        (
            "w01_resume_var_wrong_no",
            r#"
effect Ask { ask() -> Int }
effect Pause { ctl pause() -> Int }
fn owner(n: Int, go: () -> Int ! {Ask | e}) -> Int ! {Ask | e} {
  var x = n * 100
  let read = fn() { x }
  if n == 0 { go() } else {
    handle go() { ask() => resume(read()) }
  }
}
fn main() ! Console {
  let res = handle {
    handle {
      let _ = pause()
      owner(0, fn() { ask() })
    } {
      pause() => owner(1, fn() { resume(0) }),
    }
  } {
    ask() => resume(999),
  }
  println(show(res))
}
"#,
            0,
            Some("100\n"),
        ),
        (
            "w02_same_effect_perform_wrong_no",
            r#"
effect Box {
  get() -> Int,
  trigger() -> Int,
}
fn owner(n: Int, cb: () -> Int ! e) -> Int ! {Box | e} {
  handle {
    let read = fn() { h.get() }
    if n == 0 { cb() } else { trigger() + read() }
  } as h {
    get() => resume(n * 100 + 7),
    trigger() => resume(0),
  }
}
fn main() ! Console {
  let res = handle {
    handle owner(1, fn() { 999 }) {
      get() => resume(777),
      trigger() => resume(owner(0, fn() { 1 })),
    }
  } {
    get() => resume(0),
    trigger() => resume(0),
  }
  println(show(res))
}
"#,
            0,
            Some("108\n"),
        ),
        (
            "finally_in_recursive_handlers",
            r#"
cap effect C { tick() -> Int }
fn go(n: Int) -> Int ! {Console, Diverge} {
  handle {
    let f = fn() { c.tick() }
    handle { if n > 0 { go(n - 1) + f() } else { f() } } { finally => println("fin " ++ show(n) ++ " " ++ show(f())) }
  } as c state s = n * 10 { tick() => { s += 1; resume(s) }, return(x) => x * 100 + s }
}
fn main() ! {Console, Diverge} { println(show(go(3))) }
"#,
            0,
            Some("fin 0 2\nfin 1 12\nfin 2 22\nfin 3 32\n113335332\n"),
        ),
        (
            "multi_resumed_in_recursive_handlers",
            r#"
effect Amb { multi flip() -> Bool }
cap effect C { tick() -> Int }
fn go(n: Int) -> Array[Int] ! Diverge {
  handle {
    handle {
      let a = c.tick()
      let b = flip()
      let r = if n > 0 and b { go(n - 1)[0] } else { 0 }
      let d = c.tick()
      [a * 1000 + d * 100 + r + (if flip() { c.tick() } else { 0 })]
    } as c state s = n { tick() => { s += 1; resume(s) } }
  } { flip() => resume(true) ++ resume(false) }
}
fn main() ! {Console, Diverge} { println(show(go(2))) }
"#,
            0,
            Some("[6912, 6907, 3405, 3400]\n"),
        ),
        (
            "several_clause_shapes_per_effect",
            r#"
cap effect C { ctl ask(n: Int) -> Int }
fn run(n: Int, f: (Int) -> Int ! e) -> Int ! {Diverge | e} {
  if n == 0 { f(1) }
  else if n % 3 == 0 { handle run(n - 1, fn(x) { c.ask(x) + f(x) }) as c { ask(m) => resume(m * 2) } }
  else if n % 3 == 1 { handle run(n - 1, fn(x) { c.ask(x) + f(x) }) as c state s = n { ask(m) => { s += m; resume(s) + 1 } } }
  else { handle run(n - 1, fn(x) { if x > 100 { c.ask(x) } else { f(x + n) } }) as c { ask(m) => m } }
}
fn main() ! {Console, Diverge} { println(show(range(0, 9).map(fn(n) { run(n, fn(x) { x }) }))) }
"#,
            0,
            Some("[1, 4, 6, 12, 20, 25, 41, 57, 65]\n"),
        ),
        (
            "interleaved_outliving_continuations",
            r#"
effect Pause { multi pause(n: Int) -> Int }
cap effect C { tick() -> Int }
type Step = Done(Int) | More(Int, (Int) -> Step ! Diverge)
fn prog(n: Int) -> Int ! Pause {
  handle {
    let a = c.tick()
    let p = pause(a)
    var loc = p
    let bump = fn(d: Int) { loc += d; loc }
    let q = pause(bump(1))
    c.tick() * 1000 + bump(q) * 10 + c.tick()
  } as c state s = n { tick() => { s += 1; resume(s) } }
}
fn start(n: Int) -> Step { handle prog(n) { return(v) => Done(v), pause(v) => More(v, fn(x) { resume(x) }) } }
fn drive(a: Step, b: Step) -> Int ! {Console, Diverge} {
  match (a, b) {
    (More(x, k), More(y, j)) => { println(show(x) ++ "," ++ show(y)); drive(j(x), k(y)) },
    (Done(x), Done(y)) => x * 100000 + y,
    _ => -1,
  }
}
fn main() ! {Console, Diverge} { println(show(drive(start(10), start(20)))) }
"#,
            0,
            Some("11,21\n12,22\n1235322363\n"),
        ),
        (
            "par_map_tasks_with_their_own_handlers",
            r#"
cap effect Ask { ask() -> Int }
fn each_(xs: Array[Int], f: (Int) -> () ! e) -> () ! e { for x in xs { f(x) } }
fn first(xs: Array[Int], k: Int) -> Int {
  {
    with x <- each_(xs)
    if x > k { return x }
  }
  -1
}
fn main() ! Console {
  let r = par_map([1, 2, 3, 4, 5, 6, 7, 8], fn(i) {
    var n = 0
    each_([1, 2, 3], fn(x) { n = n + x * i })
    n + (handle h.ask() + i as h { ask() => resume(10 * i) })
  })
  println(show(r))
  println(show(par_map([0, 1, 2, 3], fn(i) { first([1, 2, 3], i) })))
}
"#,
            0,
            Some("[17, 34, 51, 68, 85, 102, 119, 136]\n[1, 2, 3, -1]\n"),
        ),
        (
            "impls_with_their_own_handlers",
            r#"
effect Ask { ask() -> Int }
struct W { n: Int }
impl Show[W] {
  fn show(w: W) -> String {
    var t = 0
    for y in [1, 2, 3] { let f = fn(x: Int) { t = t + x * w.n }; f(y) }
    let z = handle ask() + ask() { ask() => resume(w.n) }
    show(t) ++ ":" ++ show(z)
  }
}
fn main() ! Console {
  println(show([W { n: 1 }, W { n: 2 }]))
  let r = handle { let s = show([W { n: ask() }]); str::len(s) + ask() } { ask() => resume(7) }
  println(show(r))
}
"#,
            0,
            Some("[6:2, 12:4]\n14\n"),
        ),
        (
            "a_return_in_a_par_map_worker",
            r#"
fn each(xs: Array[Int], k: (Int) -> Int) -> Array[Int] { par_map(xs, k) }
fn f() -> Array[Int] {
  with i <- each([1, 2])
  if i == 2 { return [7] }
  i * 10
}
fn main() ! Console { println(show(f())) }
"#,
            3,
            Some(""),
        ),
    ];

    for (name, src, want_eval_exit, want_eval_out) in cases {
        let file = format!("{name}.ker");
        t.write(&file, src);
        let ev = ker_in(&t.0, &["run", "--eval", &file]);
        assert_eq!(
            code(&ev),
            *want_eval_exit,
            "{file}: eval exit\n{}",
            both(&ev)
        );
        if let Some(out) = want_eval_out {
            assert_eq!(text(&ev.stdout), *out, "{file}: eval stdout");
        }
        let nat = ker_in(&t.0, &["run", "--native-only", &file]);
        assert_eq!((code(&nat), text(&nat.stdout)), (*want_eval_exit, text(&ev.stdout)), "{file}:\n{}", both(&nat));
        if *want_eval_exit != 0 {
            // Both back ends give the same reason, which names `par_map`.
            assert!(text(&ev.stderr).contains("E_PROMPT_EXITED"), "{file}:\n{}", both(&ev));
            let reason = text(&ev.stderr).lines().find(|l| l.contains("from here") || l.contains("isn't running here")).map(str::to_string).unwrap_or_else(|| panic!("{file}:\n{}", both(&ev)));
            assert!(reason.contains("`par_map` worker") && text(&nat.stderr).contains(&reason), "{file}:\n{}\n{}", both(&ev), both(&nat));
        }
    }
}

#[test]
fn a_function_capturing_a_var_may_be_called_from_lambdas_and_hofs() {
    let t = TempDir::new("captured-var");

    // 1. A function capturing a `var` in `tabulate` called from a `.map` lambda.
    let tabulate_map = r#"
fn f(n: Int) -> Array[Int] {
  var g = [1, 2, 3]
  g[0] = n
  tabulate(2, fn(i) { g[i] })
}
fn main() ! Console {
  println(show([7, 8].map(fn(k) { f(k) })))
}
"#;
    assert_eq!(parity(&t.0, "tabulate_map", tabulate_map), "[[7, 2], [8, 2]]\n");

    // 2. A non-recursive `total fn` with local closure capturing `var`,
    //    passed directly to `map` and `par_map`.
    let map_and_par_map = r#"
total fn count_up(n: Int) -> Int {
  var acc = 0
  let add = fn(d: Int) { acc += d }
  add(n)
  add(1)
  acc
}
fn main() ! Console {
  println(show(map([1, 2, 3], count_up)))
  println(show(par_map([10, 20], count_up)))
}
"#;
    assert_eq!(parity(&t.0, "map_and_par_map", map_and_par_map), "[2, 3, 4]\n[11, 21]\n");

    // 3. The `invert_matrix` pattern with nested `tabulate`, `throw`, and `attempt`.
    let invert_matrix = r#"
fn invert_2x2(a: Array[Array[Float]]) -> Array[Array[Float]] ! Throw[String] {
  let n = len(a)
  var aug = tabulate(n, fn(i) {
    tabulate(2 * n, fn(j) {
      if j < n { a[i][j] } else if j - n == i { 1.0 } else { 0.0 }
    })
  })
  for col in range(0, n) {
    let diag = aug[col][col]
    if abs(diag) < 1e-12 { throw("singular") }
    for j in range(0, 2 * n) { aug[col][j] = aug[col][j] / diag }
    for r in range(0, n) {
      if r != col {
        let factor = aug[r][col]
        for j in range(0, 2 * n) { aug[r][j] = aug[r][j] - factor * aug[col][j] }
      }
    }
  }
  tabulate(n, fn(i) { tabulate(n, fn(j) { aug[i][n + j] }) })
}
fn main() ! Console {
  let a = [[2.0, 0.0], [0.0, 4.0]]
  match attempt(fn() { invert_2x2(a) }) {
    Ok(inv) => println(show(inv)),
    Err(e) => println("err:" ++ e),
  }
  match attempt(fn() { invert_2x2([[0.0, 1.0], [0.0, 1.0]]) }) {
    Ok(_) => println("unexpected"),
    Err(e) => println("err:" ++ e),
  }
}
"#;
    assert_eq!(parity(&t.0, "invert_matrix", invert_matrix), "[[0.5, 0.0], [0.0, 0.25]]\nerr:singular\n");

    // 4. `same_hof` + `set::contains` in lambda (dag.ker pattern).
    let same_hof = r#"
fn step(seed: Int) -> (Array[Int], Int, Bool) {
  var g = seed
  let xs = [1, 2].map(fn(i) { g += i; g })
  let r = match attempt(fn() { g + xs[1] }) { Ok(v) => v, Err(_) => -1 }
  var done = set::insert(set::empty(), "a")
  let ok = all(["a"], fn(d) { set::contains(done, d) })
  (xs, r, ok)
}
fn main() ! Console {
  println(show([10, 20].map(fn(s) { step(s) })))
}
"#;
    assert_eq!(parity(&t.0, "same_hof", same_hof), "[([11, 13], 26, true), ([21, 23], 46, true)]\n");

    // 5. A recursive function whose captured `var` is read inside a nested
    //    activation.
    let genuine_rec = r#"
fn rec(n: Int, prev: () -> Int ! e) -> Int ! e {
  var x = n * 100 + 7
  let rd = fn() { x }
  if n == 0 { prev() + rd() } else { rec(n - 1, rd) }
}
fn main() ! Console {
  println(show(rec(2, fn() { 0 })))
}
"#;
    assert_eq!(parity(&t.0, "genuine_rec", genuine_rec), "114\n");

    // 6. One scope used from hundreds of closures.
    let uses: String = (0..300).map(|i| format!("  let _ = [1, 2].map(fn(v) {{ add(v + {i}) }})\n")).collect();
    let many = format!("fn main() ! Console {{\n  var t = 1\n  let add = fn(k: Int) {{ t = (t + k) % 1000; t }}\n{uses}  println(show(t))\n}}\n");
    assert_eq!(parity(&t.0, "many", &many), "601\n");
}

#[test]
fn a_loop_var_holding_a_function_may_be_reassigned() {
    let t = TempDir::new("loop-fnptr");
    let src = r#"
fn add1(x: Int) -> Int { x + 1 }
fn add2(x: Int) -> Int { x + 2 }

fn run(k: Int) -> (Int, Int, Int) {
  // 1. Capture-free lambda in `var f`, reassigned via `if` in `while` loop.
  var f: (Int) -> Int = fn(x) { x + 1 }
  var i = 0
  while i < 1 {
    f = if i == 0 { fn(x) { x + 2 } } else { fn(x) { x + 1 } }
    i += 1
  }

  // 2. Named fn ref in `var g`, reassigned to capturing closure in `while` loop.
  var g: (Int) -> Int = add1
  var j = 0
  while j < 2 {
    g = if j == 1 { fn(x) { x + k } } else { add2 }
    j += 1
  }

  // 3. Named fn ref in `var h`, reassigned inside `for` loop.
  var h: (Int) -> Int = add1
  for n in range(0, 3) {
    if n == 2 {
      h = add2
    }
  }

  (f(40), g(40), h(40))
}

fn main() ! Console {
  println(show(run(10)))
}
"#;
    assert_eq!(parity(&t.0, "loop_fnptr", src), "(42, 50, 42)\n");
}

#[test]
fn never_compiles_inside_adts_and_function_types() {
    let t = TempDir::new("never-types");
    let src = r#"
effect Stop { stop() -> Never }

fn fail_direct() -> Never ! Stop { stop() }

fn call_diverging(f: () -> Never ! Stop) -> Int ! Stop {
  let x: Int = f()
  x + 1
}

fn absurd(_: Never) -> Int { 0 }

fn unwrap_infallible(r: Result[Int, Never], g: (Never) -> Int) -> Int {
  match r {
    Ok(n) => n,
    Err(e) => g(e),
  }
}

fn main() ! Console {
  let opt: Option[Never] = None
  let opt2: Option[Never] = None
  let r: Result[Int, Never] = Ok(42)
  let xs: Array[Never] = []
  let d: Dict[Int, Never] = dict::empty()
  let a = handle {
    let n: Int = fail_direct()
    n + 10
  } {
    stop() => 7
  }
  let f: () -> Never ! Stop = fail_direct
  let b = handle { call_diverging(f) } {
    stop() => 99
  }
  let c = handle {
    var acc = 1
    acc += 1
    let g = fn() { acc }
    let _ = g()
    fail_direct()
  } {
    stop() => 123
  }
  let u = unwrap_infallible(r, absurd)
  println("{show(opt)} {show(opt == opt2)} {show(r)} {show(xs)} {show(dict::len(d))} {a} {b} {c} {u}")
}
"#;
    assert_eq!(
        parity(&t.0, "never_types", src),
        "None true Ok(42) [] 0 7 99 123 42\n"
    );
}

#[test]
fn deep_exit_and_join_chains_compile() {
    let t = TempDir::new("exit-chain");
    let mut arms = String::new();
    let mut ifs = String::new();
    let mut trmc_ifs = String::new();
    for i in 0..70 {
        arms.push_str(&format!("    \"op{i}\" => {i},\n"));
        let kw = if i == 0 { "if" } else { "else if" };
        ifs.push_str(&format!("  {kw} k == {i} {{ {i} }}\n"));
        trmc_ifs.push_str(&format!("  {kw} n == -{i} - 1 {{ Nil }}\n"));
    }
    let src = format!(
        r#"type IntList = Nil | Cons(Int, IntList)

@tco
fn dispatch(op: String, n: Int) -> Int {{
  match op {{
{arms}    _ => if n <= 0 {{ 77 }} else {{ dispatch(op, n - 1) }},
  }}
}}

@tco
fn if_chain(k: Int, n: Int) -> Int {{
{ifs}  else {{ if n <= 0 {{ 88 }} else {{ if_chain(k, n - 1) }} }}
}}

@tco
fn trmc_chain(n: Int) -> IntList {{
{trmc_ifs}  else {{ if n <= 0 {{ Nil }} else {{ Cons(n, trmc_chain(n - 1)) }} }}
}}

fn list_len(xs: IntList) -> Int {{
  var cur = xs
  var acc = 0
  while true {{
    match cur {{
      Nil => break,
      Cons(_, rest) => {{
        acc += 1
        cur = rest
      }},
    }}
  }}
  acc
}}

fn main() ! Console {{
  let a = dispatch("go", 500)
  let b = if_chain(999, 500)
  let c = list_len(trmc_chain(200))
  println("{{a}} {{b}} {{c}}")
}}
"#
    );
    assert_eq!(parity(&t.0, "exit_chain", &src), "77 88 200\n");
}

#[test]
fn open_dir_errors_convert_through_throw_natively() {
    let t = TempDir::new("open-dir-throw");
    std::fs::create_dir_all(t.0.join("sub")).unwrap();
    let src = r#"
struct MyErr { msg: String }

impl ToError[MyErr] {
  fn to_error(self) -> Error {
    error::new("MY_ERR:" ++ self.msg)
  }
}

fn read_missing() -> String ! { FS, Throw[Error] } {
  with d <- fs::open_read_dir(".")
  d.read_at("definitely_missing_xyz_999.txt")?
}

fn write_then_read() -> String ! { FS, Throw[Error] } {
  {
    with w <- fs::open_write_dir("sub")
    w.write_at("out.txt", "hello")?
  }
  with r <- fs::open_read_dir("sub")
  r.read_at("out.txt")?
}

fn throw_user_err() -> String ! { FS, Throw[Error] } {
  with d <- fs::open_read_dir(".")
  let _ = d.read_at("definitely_missing_xyz_999.txt")
  throw(MyErr { msg: "boom" })
}

fn main() ! { FS, Console } {
  let a = handle { read_missing() } {
    throw(_) => "caught_missing"
  }
  let b = handle { write_then_read() } {
    throw(e) => "err:" ++ show(e)
  }
  let c = handle { throw_user_err() } {
    throw(e) => e.message()
  }
  println("{a} {b} {c}")
}
"#;
    assert_eq!(
        parity(&t.0, "open_dir_throw", src),
        "caught_missing hello MY_ERR:boom\n"
    );
}

#[test]
fn structs_and_enums_with_record_row_parameters_run_natively() {
    let t = TempDir::new("record-row");
    let src = r#"
struct Wrap[m] { r: { x: Int | m } }
struct Outer[m] { w: Wrap[m] }
struct Mixed[a, m] { r: { x: a | m } }
type Boxed[m] = Empty | Full({ x: Int | m })

trait HasX[t] {
  fn get_x(self: t) -> Int
}

impl HasX[Wrap[m]] {
  fn get_x(self: Wrap[m]) -> Int = self.r.x
}

fn unwrap_x(w: Wrap[m]) -> Int = w.r.x

fn box_x(b: Boxed[m]) -> Int {
  match b {
    Empty => 0,
    Full(r) => r.x,
  }
}

fn main() ! Console {
  let w1 = Wrap { r: { x: 10, s: "hi" ++ "!" } }
  let w2 = Wrap { r: { flag: true, x: 32 } }
  let w3 = Wrap { r: { x: 7 } }
  let o1 = Outer { w: w1 }
  let o2 = Outer { w: w2 }
  let m1 = Mixed { r: { x: "ok", extra: 5 } }
  let b1 = Full({ x: 11, s: "a" })
  let b2 = if true { Empty } else { b1 }
  let b3 = Full({ x: 22, k: false })
  let sum = unwrap_x(w1) + unwrap_x(w2) + unwrap_x(w3)
  let tr_sum = w1.get_x() + w2.get_x() + o1.w.r.x + o2.w.r.x
  let bx = box_x(b1) + box_x(b2) + box_x(b3)
  println("{sum} {tr_sum} {bx} {m1.r.x} {show(w1 == w1)} {show(w3)}")
}
"#;
    assert_eq!(
        parity(&t.0, "record_row", src),
        "49 84 33 ok true Wrap { r: {x: 7} }\n"
    );
}

#[test]
fn core_inst_keys_distinguish_fin_and_tensor_shapes() {
    // `Box[Fin[2]]` vs `Box[Int]` and `Box[Tensor[Float, C]]`
    // vs `Box[Tensor[Float, S]]` erase to identical IrType args, so `check_core_insts`
    // must compare canonical surface `spec_key`s and refuse to hijack the other
    // instantiation inside containers.
    let t = TempDir::new("core-inst-surface-keys");
    let fin_src = r#"struct Box[a] { v: a }
impl Eq[Box[Fin[2]]] { total fn eq(self: Box[Fin[2]], other: Box[Fin[2]]) -> Bool { true } }
fn main() ! Console {
  let f: Fin[2] = 0
  let _ = [Box { v: f }] == [Box { v: f }]
  println(show([Box { v: 0 }] == [Box { v: 1 }]))
}
"#;
    t.write("fin_key.ker", fin_src);
    let ev = ker_in_timed(&t.0, &["run", "--eval", "fin_key.ker"], 30);
    assert_ne!(code(&ev), 0, "Box[Fin[2]] impl must not hijack Box[Int]:\n{}", both(&ev));
    assert!(both(&ev).contains("UNSUPPORTED RUNTIME"), "expected E_UNSUPPORTED_RUNTIME:\n{}", both(&ev));

    let tensor_src = r#"type C = R | G derive(Ix)
type S = L | M derive(Ix)
struct Box[a] { v: a }
impl Eq[Box[Tensor[Float, C]]] { total fn eq(self: Box[Tensor[Float, C]], other: Box[Tensor[Float, C]]) -> Bool { true } }
fn main() ! Console {
  let c: Tensor[Float, C] = tensor::from_array([1.0, 2.0])
  let s1: Tensor[Float, S] = tensor::from_array([1.0, 2.0])
  let s2: Tensor[Float, S] = tensor::from_array([3.0, 4.0])
  let _ = [Box { v: c }] == [Box { v: c }]
  println(show([Box { v: s1 }] == [Box { v: s2 }]))
}
"#;
    t.write("tensor_key.ker", tensor_src);
    let ev = ker_in_timed(&t.0, &["run", "--eval", "tensor_key.ker"], 30);
    assert_ne!(code(&ev), 0, "Box[Tensor[Float, C]] impl must not hijack Box[Tensor[Float, S]]:\n{}", both(&ev));
    assert!(both(&ev).contains("UNSUPPORTED RUNTIME"), "expected E_UNSUPPORTED_RUNTIME:\n{}", both(&ev));

    // Positive control: single instantiation Box[Fin[2]] alone still works.
    let ok_src = r#"struct Box[a] { v: a }
impl Eq[Box[Fin[2]]] { total fn eq(self: Box[Fin[2]], other: Box[Fin[2]]) -> Bool { true } }
fn main() ! Console {
  let f0: Fin[2] = 0
  let f1: Fin[2] = 1
  println(show([Box { v: f0 }] == [Box { v: f1 }]))
}
"#;
    t.write("keys_ok.ker", ok_src);
    let ev = ker_in_timed(&t.0, &["run", "--eval", "keys_ok.ker"], 30);
    assert_eq!((code(&ev), text(&ev.stdout)), (0, "true\n".to_string()), "{}", both(&ev));
}

/// A value holding a tensor whose size is known only at run time is still
/// a concrete type: its hand-written `Eq`, `Ord` and `Show` run inside
/// containers as they do directly, in each `tensor::sized` scope.
#[test]
fn hand_written_impls_run_inside_containers_of_runtime_sized_tensors() {
    let t = TempDir::new("core-inst-runtime-sized");
    let src = r#"struct Row[a] { v: a, k: Int }
impl Eq[Row[a]] { total fn eq(p: Row[a], q: Row[a]) -> Bool { p.k == q.k } }
impl Ord[Row[a]] { total fn cmp(p: Row[a], q: Row[a]) -> Ordering { cmp(p.k, q.k) } }
impl Show[Row[a]] { total fn show(p: Row[a]) -> String { "row{p.k}" } }
fn one(xs: Array[Float]) -> String {
  with v <- tensor::sized(xs)
  let x = Row { v: v, k: 1 }
  let y = Row { v: v + v, k: 1 }
  show(([x] == [y], Some(x) == Some(y), [x] < [y], show((x, [y]))))
}
fn two(xs: Array[Float]) -> String {
  with w <- tensor::sized(xs)
  let x = Row { v: w, k: 3 }
  let y = Row { v: w, k: 2 }
  show(([x] == [y], show(sort([x, y]))))
}
fn main() ! Console { println(one([1.0, 2.0])); println(two([5.0])) }
"#;
    assert_eq!(parity(&t.0, "sized_rows", src), "(true, true, false, \"(row1, [row1])\")\n(false, \"[row2, row3]\")\n");
}

#[test]
fn core_inst_collision_checks_are_per_trait_and_scoped_to_props() {
    // `cmp_insts` must distinguish `Eq`, `Ord`, and `Show`
    // so `show([Box[Int]])` does not collide with `impl Eq[Box[Fin[2]]]`.
    let t = TempDir::new("core-inst-per-trait-and-props");
    let show_src = r#"struct Box[a] { v: a }
impl Eq[Box[Fin[2]]] {
  total fn eq(self: Box[Fin[2]], other: Box[Fin[2]]) -> Bool { true }
}
fn main() ! Console {
  let f0: Fin[2] = 0
  let f1: Fin[2] = 1
  println(show([Box { v: f0 }] == [Box { v: f1 }]))
  println(show([Box { v: 0 }]))
}
"#;
    t.write("per_trait.ker", show_src);
    let ev = ker_in_timed(&t.0, &["run", "--eval", "per_trait.ker"], 30);
    assert_eq!((code(&ev), text(&ev.stdout)), (0, "true\n[Box { v: 0 }]\n".to_string()), "{}", both(&ev));

    // An unused `Box[Int]` in `main()` must not silently
    // drop `Eq[Box[Fin[2]]]` from `core_inst_impls` during `ker test`.
    let law_src = r#"struct Box[a] { v: a }
impl Eq[Box[Fin[2]]] {
  total fn eq(self: Box[Fin[2]], other: Box[Fin[2]]) -> Bool { true }
}
effect Flip {
  flip() -> Unit
  law idem() { flip(); flip() } == { flip() }
}
fn h(body: () -> a ! {Flip | e}) -> a ! e {
  let z: Fin[2] = 0
  let o: Fin[2] = 1
  handle body() state st = (Box { v: z }) {
    flip() => {
      st = if st.v == z { Box { v: o } } else { Box { v: z } }
      resume(())
    },
  }
}
test laws Flip for h
fn main() ! Console {
  let _ = Box { v: 0 }
  println("ok")
}
"#;
    t.write("unused_law.ker", law_src);
    let tr = ker_in_timed(&t.0, &["test", "--no-cache", "unused_law.ker"], 30);
    assert_eq!(code(&tr), 0, "effect law should pass despite unused Box[Int] in main:\n{}", both(&tr));

    // An unused `Box[Fin[2]]` in `main()` must not silently drop `Ord[Box[Int]]`
    // used to normalize generated `SortedDict[Box[Int], Int]` in a property test.
    let ord_src = r#"struct Box[a] { v: a }
impl Ord[Box[Int]] {
  total fn cmp(self: Box[Int], other: Box[Int]) -> Ordering { cmp(other.v, self.v) }
}
test "sorted_dict contains own keys" (d: SortedDict[Box[Int], Int]) {
  let ks = sorted_dict::keys(d)
  if len(ks) == 0 { true } else { sorted_dict::contains(d, ks[0]) }
}
fn main() ! Console {
  let z: Fin[2] = 0
  let _ = Box { v: z }
  println("ok")
}
"#;
    t.write("unused_ord.ker", ord_src);
    let tr = ker_in_timed(&t.0, &["test", "--no-cache", "unused_ord.ker"], 30);
    assert_eq!(code(&tr), 0, "SortedDict prop should pass despite unused Box[Fin[2]] in main:\n{}", both(&tr));
}

#[test]
fn non_recursive_deep_and_wide_adts_compile_natively() {
    // `ir_ty_extent` cap in MIR lowering must apply only to
    // recursive ADTs, so wide/deep non-recursive instantiations (`P[a, a]` x10,
    // 55-deep `W[W[...]]`) compile natively while non-regular recursive types
    // still fail cleanly with `E_NATIVE_UNSUPPORTED`.
    runs_everywhere(
        "wide-pair",
        r#"struct P[a, b] { l: a, r: b }
fn dup(x: a) -> P[a, a] { P { l: x, r: x } }
fn main() ! Console {
  let _ = dup(dup(dup(dup(dup(dup(dup(dup(dup(dup(1))))))))))
  println("ok")
}
"#,
        "ok\n",
    );

    // 55-deep non-recursive `W[W[...]]` (exceeds MAX_MIR_TYPE_DEPTH = 48).
    let mut expr = "1".to_string();
    for _ in 0..55 {
        expr = format!("wrap({expr})");
    }
    runs_everywhere(
        "deep-wrap",
        &format!(
            "struct W[a] {{ v: a }}\n\
             fn wrap(x: a) -> W[a] {{ W {{ v: x }} }}\n\
             fn main() ! Console {{\n\
               let _ = {expr}\n\
               println(\"deep-ok\")\n\
             }}\n"
        ),
        "deep-ok\n",
    );

    // Negative control: non-regular recursive ADT (even inside a non-recursive
    // wrapper `P`) must still be rejected cleanly natively.
    let t = TempDir::new("nonregular-rec");
    let rec_src = r#"struct P[a, b] { l: a, r: b }
type Nest[a] = Leaf(a) | Wrap(Nest[(a, a)])
fn main() ! Console {
  let p = P { l: Leaf(1), r: Leaf(2) }
  println(match p.l { Leaf(n) => show(n), Wrap(_) => "w" })
}
"#;
    t.write("rec.ker", rec_src);
    let ev = ker_in_timed(&t.0, &["run", "--eval", "rec.ker"], 20);
    assert_eq!((code(&ev), text(&ev.stdout)), (0, "1\n".to_string()), "{}", both(&ev));
    let nat = ker_in_timed(&t.0, &["run", "--native-only", "rec.ker"], 20);
    assert_ne!(code(&nat), 0, "expected E_NATIVE_UNSUPPORTED:\n{}", both(&nat));
    assert!(both(&nat).contains("E_NATIVE_UNSUPPORTED"), "{}", both(&nat));
}

#[test]
fn negated_literals_do_not_wrap() {
    checks("neg-literals", &[
        ("fn main() ! Console {\n  let a: Float = -0\n  let b: Float = --9223372036854775808\n  let c: I8 = -128\n  let d: F32 = -0\n  let e = -9223372036854775808\n  println(\"{a} {b} {c} {d} {e}\")\n}\n", Ok("-0.0 9.223372036854776e18 -128 -0.0 -9223372036854775808\n")),
        ("fn main() ! Console {\n  println(match isolate::run(fn() { --9223372036854775808 }) { Ok(v) => \"{v}\", Err(e) => e.category })\n}\n", Ok("arithmetic\n")),
    ]);
}

#[test]
fn seeded_empty_rand_int_traps_bounds_on_both_backends() {
    // `seeded`'s `rand_int(lo, hi)` when `lo > hi` must trap
    // with category `"bounds"` (matching host `Rand::rand_int`), not `"panic"`,
    // on both evaluator and native backends.
    runs_everywhere(
        "seeded-bounds-trap",
        r#"fn cat(r: Result[Int, TrapInfo]) -> String {
  match r {
    Ok(_) => "ok",
    Err(t) => t.category,
  }
}
fn main() ! Console {
  let c_seeded = cat(isolate::run(fn() { seeded(1, fn() { rand_int(10, 0) }) }))
  let c_panic = cat(isolate::run(fn() { panic("boom"); 0 }))
  let ok_v = seeded(1, fn() { rand_int(5, 5) })
  println("{c_seeded} {c_panic} {ok_v}")
}
"#,
        "bounds panic 5\n",
    );
}

#[test]
fn an_erased_twin_that_is_never_compared_leaves_properties_and_laws_alone() {
    let t = TempDir::new("prop-core-inst-per-prop");

    // 1. Unrelated prop touching Boxed[Fin[2]] must not break effect law's Eq[Boxed[Int]].
    let eff_src = r#"struct Boxed[a] { v: a }

impl Eq[Boxed[Int]] {
  fn eq(x: Boxed[Int], y: Boxed[Int]) -> Bool = x.v % 2 == y.v % 2
}

effect Tick {
  bump() -> Unit
  law two_bumps(x: Int) { bump(); bump(); x } == { x }
}

fn run_tick(body: () -> a ! {Tick | e}) -> a ! e {
  let init: Boxed[Int] = Boxed { v: 0 }
  handle body() state s = init {
    bump() => { s = Boxed { v: s.v + 1 }; resume(()) },
  }
}

test laws Tick for run_tick

test "unrelated prop uses Fin" (n: Int) {
  let idx: Fin[2] = 0
  let _b: Boxed[Fin[2]] = Boxed { v: idx }
  n == n
}
"#;
    t.write("effect_law.ker", eff_src);
    let r1 = ker_in_timed(&t.0, &["test", "--no-cache", "--samples", "10", "effect_law.ker"], 30);
    assert_eq!(code(&r1), 0, "unrelated Fin prop must not break effect law:\n{}", both(&r1));

    // 2. Unrelated prop touching Boxed[Fin[2]] must not corrupt Set[Boxed[Int]] prop Ord.
    let set_src = r#"struct Boxed[a] { v: a }

impl Eq[Boxed[a]] where Eq[a] {
  fn eq(x: Boxed[a], y: Boxed[a]) -> Bool = x.v == y.v
}

impl Ord[Boxed[a]] where Ord[a] {
  total fn cmp(x: Boxed[a], y: Boxed[a]) -> Ordering = cmp(y.v, x.v)
}

test "set boxed int sorted" (s: Set[Boxed[Int]]) {
  let xs = set::to_array(s)
  var ok = true
  var i = 0
  while i + 1 < array::len(xs) {
    if cmp(xs[i], xs[i + 1]) != Less { ok = false }
    i += 1
  }
  ok
}

test "unrelated prop uses Fin" (n: Int) {
  let idx: Fin[2] = 0
  let _b: Boxed[Fin[2]] = Boxed { v: idx }
  n == n
}
"#;
    t.write("set_prop.ker", set_src);
    let r2 = ker_in_timed(&t.0, &["test", "--no-cache", "--samples", "10", "set_prop.ker"], 30);
    assert_eq!(code(&r2), 0, "unrelated Fin prop must not break Set[Boxed[Int]] prop:\n{}", both(&r2));

    // 3. The same inside one property: the set is built by `from_array` at
    // `Boxed[Int]`, statically, and `Boxed[Fin[2]]` is never compared.
    let same_set_src = r#"struct Boxed[a] { v: a }

impl Eq[Boxed[a]] where Eq[a] {
  fn eq(x: Boxed[a], y: Boxed[a]) -> Bool = x.v == y.v
}

impl Ord[Boxed[a]] where Ord[a] {
  total fn cmp(x: Boxed[a], y: Boxed[a]) -> Ordering = cmp(y.v, x.v)
}

test "colliding set prop" (s: Set[Boxed[Int]]) {
  let idx: Fin[2] = 0
  let _b: Boxed[Fin[2]] = Boxed { v: idx }
  len(set::to_array(s)) >= 0
}

test "clean ok" {
  assert(true)
}
"#;
    t.write("same_set.ker", same_set_src);
    let r3 = ker_in_timed(&t.0, &["test", "--no-cache", "--samples", "10", "same_set.ker"], 30);
    assert_eq!(code(&r3), 0, "an uncompared erased twin must not disturb the property:\n{}", both(&r3));
    assert!(both(&r3).contains("2 passed, 0 failed"), "{}", both(&r3));

    // 4. The same inside one effect law's handler: the state's `Eq[Boxed[Int]]`
    // decides (bumping twice keeps the parity), and `Boxed[Fin[2]]` is never
    // compared.
    let same_eff_src = r#"struct Boxed[a] { v: a }

impl Eq[Boxed[Int]] {
  fn eq(x: Boxed[Int], y: Boxed[Int]) -> Bool = x.v % 2 == y.v % 2
}

effect Tick {
  bump() -> Unit
  law two_bumps(x: Int) { bump(); bump(); x } == { x }
}

fn run_tick(body: () -> a ! {Tick | e}) -> a ! e {
  let idx: Fin[2] = 0
  let _other: Boxed[Fin[2]] = Boxed { v: idx }
  let init: Boxed[Int] = Boxed { v: 0 }
  handle body() state s = init {
    bump() => { s = Boxed { v: s.v + 1 }; resume(()) },
  }
}

test laws Tick for run_tick
"#;
    t.write("same_eff.ker", same_eff_src);
    let r4 = ker_in_timed(&t.0, &["test", "--no-cache", "--samples", "10", "same_eff.ker"], 30);
    assert_eq!(code(&r4), 0, "the state's own Eq impl must decide the law:\n{}", both(&r4));
}

// ============================================================================
// Associated types: one answer for every head
// ============================================================================

/// A trait with an associated type and an impl for a compound head only.
const WRAPPED_ITEM: &str = "trait It[c] { type Item  fn first(self: c) -> Item }
type W[c] = W(c)
impl It[W[Array[a]]] { type Item = a  fn first(self) { let W(xs) = self; xs[0] } }
";

#[test]
fn associated_types_follow_given_equations_on_any_head() {
    let t = TempDir::new("assoc-heads");
    // A given equation on a compound head is the answer; a plain given makes
    // it abstract, the same type every time.
    let compound = format!(
        "{WRAPPED_ITEM}fn eq(w: W[c]) -> Option[String] where It[W[c], Item = String] {{ Some(first(w)) }}
fn pair(w: W[c]) -> Int where It[W[c]] {{ len([first(w), first(w)]) }}
fn main() ! Console {{ match eq(W([\"yes\"])) {{ Some(s) => println(s), None => println(\"none\") }}; println(show(pair(W([1])))) }}
"
    );
    assert_eq!(parity(&t.0, "compound", &compound), "yes\n2\n");
    let nested = "trait It[c] { type Item  fn first(self: c) -> Item }
type W[c] = W(c)
impl It[W[W[Array[a]]]] { type Item = Array[a]  fn first(self) { let W(W(xs)) = self; xs } }
fn eq(w: W[W[c]]) -> Int where It[W[W[c]], Item = Array[Int]] { len(first(w)) + first(w)[0] }
fn pair(w: W[W[c]]) -> Int where It[W[W[c]]] { len([first(w), first(w)]) }
fn main() ! Console { println(show(eq(W(W([5, 6]))))); println(show(pair(W(W([\"a\"]))))) }
";
    assert_eq!(parity(&t.0, "nested", nested), "7\n2\n");
    // `c::Item` under `where Iterable[c, Item = Int]`, in the signature and
    // in a local `fn`'s.
    let projected = "fn add_all(xs: c) -> c::Item where Iterable[c, Item = Int] {
  var t = 0
  for x in xs { t += x }
  t
}
fn total(c: c) -> Int where Iterable[c, Item = Int] {
  fn inner(xs: c) -> c::Item {
    var t = 0
    for x in xs { t += x }
    t
  }
  inner(c)
}
fn count(it: i) -> Int where Iterator[i, Item = t] {
  match next(it) { Some((_, rest)) => 1 + count(rest), None => 0 }
}
fn main() ! Console { println(show(add_all([1, 2, 3]))); println(show(total([4, 5]))); println(show(count(iter([\"a\", \"b\"])))) }
";
    assert_eq!(parity(&t.0, "projected", projected), "6\n9\n2\n");
    // One abstract type for every spelling of a subject: record fields and
    // effects in another order.
    let spellings = format!(
        "{WRAPPED_ITEM}effect A {{ a() -> Int }}\neffect B {{ b() -> Int }}
fn fields(a: W[{{ x: Int, y: c }}], b: W[{{ y: c, x: Int }}]) -> Int where It[W[{{ x: Int, y: c }}]] {{ len([first(a), first(b)]) }}
fn rows(f: W[() -> c ! {{A, B}}], g: W[() -> c ! {{B, A}}]) -> Int where It[W[() -> c ! {{A, B}}]] {{ len([first(f), first(g)]) }}
fn main() {{ () }}
"
    );
    check_ok(&t.0, "spellings", &spellings);
}

#[test]
fn associated_type_givens_are_never_contradicted() {
    let t = TempDir::new("assoc-contradict");
    let mismatch = "I expected this to be `Option[Int]`, but it is `Option[String]`.";
    let bodies = [
        ("call", "fn bad(w: W[c]) -> Option[Int] where It[W[c], Item = String] { Some(first(w)) }"),
        ("nested", "fn bad(w: W[W[c]]) -> Option[Int] where It[W[W[c]], Item = String] { Some(first(w)) }"),
        ("dot", "fn bad(w: W[c]) -> Option[Int] where It[W[c], Item = String] { Some(w.first()) }"),
        ("local", "fn bad(w: W[c]) -> Option[Int] where It[W[c], Item = String] {\n  fn inner(v: W[c]) -> Option[Int] { Some(first(v)) }\n  inner(w)\n}"),
        ("impl_where", "trait Get[c] { fn get(self: c) -> Option[Int] }\nimpl Get[W[c]] where It[W[c], Item = String] { fn get(self) { Some(first(self)) } }"),
        (
            "supertrait",
            "trait Sub[c] : It[c] { fn noop(self: c) -> Int }\nimpl Sub[W[Array[a]]] { fn noop(self) { 0 } }\nfn bad(w: W[c]) -> Option[Int] where Sub[W[c], Item = String] { Some(first(w)) }",
        ),
    ];
    for (name, body) in bodies {
        check_err(&t.0, name, &format!("{WRAPPED_ITEM}{body}\nfn main() {{ () }}\n"), mismatch);
    }
    let value = format!("{WRAPPED_ITEM}fn bad(w: W[c]) -> Option[Int] where It[W[c], Item = String] {{ let f = first; Some(f(w)) }}\nfn main() {{ () }}\n");
    check_err(&t.0, "value", &value, "I expected this to be `String`, but it is `Int`.");
    // Without an equation the associated type is abstract.
    let plain = format!("{WRAPPED_ITEM}fn bad(w: W[c]) -> Option[Int] where It[W[c]] {{ Some(first(w)) }}\nfn main() {{ () }}\n");
    check_err(&t.0, "plain", &plain, "but it is `Option[W[c]::Item]`");
    // A caller proves each equation, even from a generic body.
    let caller = format!(
        "{WRAPPED_ITEM}fn want(w: W[c]) -> String where It[W[c], Item = String] {{ first(w) }}\nfn mid(w: W[c]) -> String where It[W[c]] {{ want(w) }}\nfn main() {{ () }}\n"
    );
    check_err(&t.0, "caller", &caller, "I expected this to be `W[c]::Item`, but it is `String`.");
    let cursor = "fn bad(cur: Cursor[c]) -> Option[Int] where Iterator[Cursor[c], Item = String] {
  match next(cur) { Some((x, _)) => Some(x), None => None }
}
fn main() { () }
";
    check_err(&t.0, "cursor", cursor, mismatch);
}

#[test]
fn associated_types_need_their_trait() {
    let t = TempDir::new("assoc-trait");
    // Without a bound, `c::Elt` means the only trait with an `Elt`, and each
    // use needs that trait. With several, the signature has to say which.
    let elt = "trait C[a] { type Elt  fn get(self: a) -> Elt }\nimpl C[Int] { type Elt = String  fn get(self) { \"hi\" } }\nfn pick(x: c::Elt, c: c) = x\n";
    assert_eq!(parity(&t.0, "only_trait", &format!("{elt}fn main() ! Console {{ println(pick(\"ok\", 3)) }}\n")), "ok\n");
    check_err(&t.0, "only_trait_item", &format!("{elt}fn main() ! Console {{ println(pick(\"ok\", true)) }}\n"), "`pick` needs `C[Bool]`, but there is no such impl.");
    let ambiguous = "fn pick(xs: c, d: c::Item) = d\nfn main() ! Console { println(show(pick([1, 2], 3))) }\n";
    check_err(&t.0, "which_trait", ambiguous, "E_MISSING_BOUND");
    assert_eq!(parity(&t.0, "which_trait_said", &ambiguous.replace("c::Item) =", "c::Item) where Iterable[c] =")), "3\n");
    // A local `fn`'s bound on a compound type is checked like one on a variable.
    let local = format!("{WRAPPED_ITEM}fn outer(w: W[c]) -> Int {{\n  fn inner(v: W[c]) -> Int where It[W[c], Item = Int] {{ 1 }}\n  inner(w)\n}}\nfn main() {{ () }}\n");
    check_err(&t.0, "local", &local, "There is no `It[W[c]]`.");
}
