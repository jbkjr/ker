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
        ("nested_let", "let k = resume\n      let g = fn() { k(()) }\n      let xs = par_map([1], fn(_) { g() })\n      xs[0]"),
        ("nested_inner", "let k = resume\n      let xs = par_map([1], fn(_) { let h = fn() { k(()) }; h() })\n      xs[0]"),
        ("through_call", "let k = resume\n      let g = wrap(fn() { k(()) })\n      let xs = par_map([1], fn(_) { g() })\n      xs[0]"),
        ("element", "let xs = par_map([resume], fn(k) { k(()) })\n      xs[0]"),
        ("isolate", "let k = resume\n      match isolate::run(fn() { k(()) }) { Ok(v) => v, Err(_) => 0 }"),
        ("spawn", "let k = resume\n      let (r, _) = task::group(fn() { let t = task::spawn(fn() { k(()) }); 1 })\n      r"),
        ("spawn_finally", "let k = resume\n      let (r, _) = task::group(fn() { let t = task::spawn_finally(fn() { 1 }, fn() { k(()) }); 1 })\n      r"),
    ];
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
