//! v0.4 Track 4-1A gates.
//!
//! * Named and default function arguments: defaults are pure, evaluated
//!   afresh at each call that omits them, typed with the function's type
//!   parameters in scope; named arguments reorder but keep source evaluation
//!   order. Everything is desugared during name resolution, so `--eval` and
//!   `--native-only --asan` agree with no back-end changes.
//! * Struct field defaults (`Config {}`), nested and heap-carrying.
//! * L1 executable laws on traits (one generated `ker test` property per
//!   concrete `impl`, shrunk counterexample naming trait, impl and law) and
//!   on effects (`test laws E[T] for handler`: a Call/Reply record/replay
//!   harness comparing result, final state and outer trace).
//! * `@unlawful` opt-outs with a mandatory reason, the law status lattice
//!   (only `Proved` licenses rewrites; sampling gives `Tested`), and
//!   `ker audit` text and JSON reporting.
//! * `ker fmt` round-trips every new form.

use std::{
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

use ker::ast::LawStatus;
use ker::driver::{self, Checked};
use ker::json::Json;

const KER: &str = env!("CARGO_BIN_EXE_ker");

// ---------------------------------------------------------------------------
// Harness

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A scratch directory removed on drop.
struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("ker-v04a-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn file(&self, name: &str, src: &str) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, src).unwrap();
        p
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn ker(args: &[&str], file: &Path) -> Output {
    Command::new(KER)
        .args(args)
        .arg(file)
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .unwrap()
}

fn check(src: &str) -> Checked {
    driver::check_str("test.ker", src)
}

fn errors(src: &str) -> Vec<String> {
    check(src).user_diagnostics().filter(|d| d.is_error()).map(|d| d.code.clone()).collect()
}

fn assert_clean_check(src: &str) {
    let c = check(src);
    let errs: Vec<String> = c.user_diagnostics().filter(|d| d.is_error()).map(|d| format!("{}: {}", d.code, d.message)).collect();
    assert!(errs.is_empty(), "unexpected errors:\n{}\n--- source:\n{src}", errs.join("\n"));
}

/// Exactly one error, with this code, and its message mentions `needle`.
fn assert_error(src: &str, code: &str, needle: &str) {
    let c = check(src);
    let errs: Vec<_> = c.user_diagnostics().filter(|d| d.is_error()).collect();
    let all: Vec<String> = errs.iter().map(|d| format!("{}: {}", d.code, d.message)).collect();
    assert_eq!(errs.len(), 1, "want exactly one {code} error, got:\n{}\n--- source:\n{src}", all.join("\n"));
    assert_eq!(errs[0].code, code, "got:\n{}", all.join("\n"));
    assert!(errs[0].message.contains(needle), "{code} message lacks {needle:?}: {}", errs[0].message);
}

/// The program's own output (stats lines from either back end removed).
fn program_output(stdout: &str) -> String {
    stdout.lines().filter(|l| !l.starts_with("STATS ") && !l.starts_with("[stats ")).map(|l| format!("{l}\n")).collect()
}

fn run_eval(file: &Path) -> String {
    let o = ker(&["run", "--eval"], file);
    assert_eq!(o.status.code(), Some(0), "eval failed:\n{}\n{}", text(&o.stdout), text(&o.stderr));
    program_output(&text(&o.stdout))
}

fn live_bytes(stdout: &str) -> i64 {
    let line = stdout.lines().find(|l| l.starts_with("STATS label=exit ")).unwrap_or_else(|| panic!("no exit STATS line in:\n{stdout}"));
    line.split_whitespace().find_map(|kv| kv.strip_prefix("live_bytes=")).unwrap().parse().unwrap()
}

/// `--eval` and `--native-only --asan` print the same, with an empty native
/// heap at exit. Returns the output.
fn parity(src: &str) -> String {
    let t = Temp::new("parity");
    let f = t.file("p.ker", src);
    let eo = run_eval(&f);
    let o = ker(&["run", "--native-only", "--asan", "--stats"], &f);
    let (no, ne) = (text(&o.stdout), text(&o.stderr));
    for bad in ["AddressSanitizer", "runtime error:", "LeakSanitizer", "UndefinedBehaviorSanitizer"] {
        assert!(!ne.contains(bad), "sanitizer report:\n{ne}");
    }
    assert_eq!(o.status.code(), Some(0), "native failed:\n{no}\n{ne}");
    assert_eq!(eo, program_output(&no), "eval and native disagree");
    assert_eq!(live_bytes(&no), 0, "native leaked:\n{no}");
    eo
}

/// `ker test --json` on `src`: exit code and the report.
fn ker_test(src: &str, extra: &[&str]) -> (i32, Json) {
    let t = Temp::new("test");
    let f = t.file("t.ker", src);
    let mut args = vec!["test", "--json"];
    args.extend_from_slice(extra);
    let o = ker(&args, &f);
    let j = Json::parse(&text(&o.stdout)).unwrap_or_else(|e| panic!("bad JSON ({e}):\n{}\n{}", text(&o.stdout), text(&o.stderr)));
    (o.status.code().unwrap_or(-1), j)
}

/// `ker test` (text) on `src`: exit code and stdout.
fn ker_test_text(src: &str) -> (i32, String) {
    let t = Temp::new("test");
    let f = t.file("t.ker", src);
    let o = ker(&["test"], &f);
    (o.status.code().unwrap_or(-1), text(&o.stdout) + &text(&o.stderr))
}

fn tests_of(report: &Json) -> Vec<Json> {
    report.get("tests").and_then(Json::as_array).unwrap_or_else(|| panic!("no tests array in {}", report.to_compact())).to_vec()
}

fn test_named<'a>(tests: &'a [Json], name: &str) -> &'a Json {
    tests
        .iter()
        .find(|t| t.get("name").and_then(Json::as_str) == Some(name))
        .unwrap_or_else(|| panic!("no test named {name:?} in {:?}", tests.iter().map(|t| t.get("name").and_then(Json::as_str).unwrap_or("?").to_string()).collect::<Vec<_>>()))
}

fn status(t: &Json) -> &str {
    t.get("status").and_then(Json::as_str).unwrap()
}

fn str_at<'a>(j: &'a Json, path: &[&str]) -> &'a str {
    let mut cur = j;
    for k in path {
        cur = cur.get(k).unwrap_or_else(|| panic!("missing {k} in {}", j.to_compact()));
    }
    cur.as_str().unwrap_or_else(|| panic!("{path:?} is not a string in {}", j.to_compact()))
}

fn strings(j: &Json, key: &str) -> Vec<String> {
    j.get(key).and_then(Json::as_array).unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect()
}

fn audit_json(src: &str) -> Json {
    let t = Temp::new("audit");
    let f = t.file("a.ker", src);
    let o = ker(&["audit", "--json"], &f);
    assert_eq!(o.status.code(), Some(0), "audit failed:\n{}", text(&o.stderr));
    Json::parse(&text(&o.stdout)).unwrap()
}

fn audit_text(src: &str) -> String {
    let t = Temp::new("audit");
    let f = t.file("a.ker", src);
    let o = ker(&["audit"], &f);
    assert_eq!(o.status.code(), Some(0), "audit failed:\n{}", text(&o.stderr));
    text(&o.stdout)
}

fn law_rows(audit: &Json) -> Vec<Json> {
    audit.get("laws").and_then(Json::as_array).unwrap().to_vec()
}

fn law_row<'a>(rows: &'a [Json], owner: &str, instance: &str, law: &str) -> &'a Json {
    rows.iter()
        .find(|r| str_at(r, &["owner"]) == owner && str_at(r, &["instance"]) == instance && str_at(r, &["law"]) == law)
        .unwrap_or_else(|| panic!("no law row {owner} / {instance} / {law}"))
}

fn fmt(src: &str) -> String {
    ker::fmt::format_source(src).unwrap_or_else(|d| panic!("fmt failed: {:?}", d.iter().map(|d| d.message.clone()).collect::<Vec<_>>()))
}

// ---------------------------------------------------------------------------
// Named and default arguments

const ARGS_PROGRAM: &str = r#"struct Inner { label: String = "in", n: Int = 7 }

struct Config {
  host: String = "localhost",
  port: Int = 8080,
  inner: Inner = Inner {},
  tags: Array[String] = ["a", "b"],
}

struct Point { x: Int, y: Int = 0 }

fn step(x: Int, delta: Int = 1, scale: Int = 2) -> Int {
  (x + delta) * scale
}

fn add(x: Int, acc: Array[Int] = []) -> Array[Int] {
  push(acc, x)
}

fn wrap(x: a, fallback: Option[a] = None) -> Option[a] {
  match fallback {
    Some(_) => fallback,
    None => Some(x),
  }
}

fn greet(name: String, greeting: String = "hello", punct: String = "!") -> String {
  "{greeting}, {name}{punct}"
}

trait Shape[t] {
  fn area(s: t, scale: Int = 1) -> Int
}

struct Sq { side: Int }

impl Shape[Sq] {
  fn area(s: Sq, scale: Int) -> Int = s.side * s.side * scale
}

effect Log { log(msg: String, level: Int = 0) -> Unit }

fn collect(body: () -> a ! {Log | e}) -> (a, Array[String]) ! e {
  handle body() state out = [] {
    log(m, l) => {
      out = push(out, "{l}:{m}")
      resume(())
    },
    return(x) => (x, out),
  }
}

fn main() ! Console {
  let c = Config { port: 9090 }
  println("{c.host} {c.port} {c.inner.label} {c.inner.n} {len(c.tags)}")
  let d = Config {}
  println("{d.host} {d.port} {d.inner.n}")
  let p = Point { x: 3 }
  println("{p.x} {p.y}")
  println("{step(10)} {step(10, scale: 5)} {step(scale: 5, x: 10)} {step(delta: 0, x: 1)}")
  let a1 = add(1)
  let a2 = add(2)
  println("{len(a1)} {len(a2)} {a2[0]}")
  println(show(wrap(3)))
  println(show(wrap("x", fallback: Some("y"))))
  println(greet("ker"))
  println(greet(punct: "?", name: "you"))
  println(greet("x", greeting: "hi"))
  println("{area(Sq { side: 3 })} {area(Sq { side: 3 }, scale: 2)}")
  let (_, logs) = collect(fn() {
    log("a")
    log("b", level: 2)
    log(level: 1, msg: "c")
  })
  println(show(logs))
  println("{10 |> step(scale: 3)}")
}
"#;

const ARGS_EXPECTED: &str = r#"localhost 9090 in 7 2
localhost 8080 7
3 0
22 55 55 2
1 1 2
Some(3)
Some("y")
hello, ker!
hello, you?
hi, x!
9 18
["0:a", "2:b", "1:c"]
33
"#;

/// Defaults on top-level functions, generic functions, trait methods, effect
/// operations and (nested, heap-carrying) struct fields; named arguments in
/// any order, mixed with positional ones and after `|>`. Both back ends agree
/// and the native heap is empty at exit.
#[test]
fn defaults_and_named_args_eval_native_parity() {
    assert_eq!(parity(ARGS_PROGRAM), ARGS_EXPECTED);
}

/// A default is evaluated afresh at each call that omits it (never shared
/// between calls), and is not evaluated when the argument is given.
#[test]
fn defaults_are_fresh_per_call_and_lazy() {
    let src = r#"fn fresh() -> Array[Int] = []

fn add(x: Int, acc: Array[Int] = fresh()) -> Array[Int] {
  push(acc, x)
}

fn boom() -> Int = [0][1]

fn pick(x: Int, y: Int = boom()) -> Int = x + y

fn main() ! Console {
  let a = add(1)
  let b = add(2)
  let c = add(3, acc: a)
  println("{show(a)} {show(b)} {show(c)}")
  println("{pick(1, y: 2)} {pick(y: 5, x: 1)}")
}
"#;
    assert_eq!(parity(src), "[1] [2] [1, 3]\n3 6\n");
}

/// Named arguments given out of order are still evaluated left to right as
/// written.
#[test]
fn named_args_keep_source_evaluation_order() {
    let src = r#"fn note(tag: String, v: Int) -> Int ! Stdout {
  println(tag)
  v
}

fn sub(a: Int, b: Int, c: Int = 100) -> Int = a - b + c

fn main() ! Console {
  let r = sub(b: note("b", 1), a: note("a", 10))
  println("{r}")
  let s = sub(c: note("c", 0), b: note("b", 2), a: note("a", 5))
  println("{s}")
}
"#;
    assert_eq!(parity(src), "b\na\n109\nc\nb\na\n3\n");
}

/// A default is typed against the parameter, with the function's type
/// parameters (and the trait parameter, for a trait method) in scope.
#[test]
fn defaults_are_typed_with_type_params_in_scope() {
    assert_clean_check("fn first(xs: Array[a], fallback: Option[a] = None) -> Option[a] = fallback\nfn main() { let _ = first([1]) }\n");
    assert_clean_check("trait Zero[a] { fn zero() -> a\n fn or_zero(x: Option[a], z: a = zero()) -> a }\nfn main() {}\n");
    let errs = errors("fn f(x: Int = \"s\") -> Int = x\nfn main() { let _ = f() }\n");
    assert_eq!(errs, vec!["E_TYPE_MISMATCH"], "{errs:?}");
}

/// Defaults must be pure: a default that performs an effect is rejected.
#[test]
fn defaults_must_be_pure() {
    let errs = errors("fn f(x: Int = { println(\"hi\"); 1 }) -> Int = x\nfn main() ! Console { let _ = f() }\n");
    assert!(!errs.is_empty() && errs.iter().all(|e| e == "E_UNHANDLED_EFFECT"), "{errs:?}");
}

#[test]
fn default_param_order() {
    assert_error("fn f(a: Int = 1, b: Int) -> Int = a + b\nfn main() { let _ = f(1, 2) }\n", "E_DEFAULT_PARAM_ORDER", "b");
    assert_error("effect E { op(a: Int = 1, b: Int) -> Int }\nfn main() {}\n", "E_DEFAULT_PARAM_ORDER", "b");
}

#[test]
fn positional_after_named() {
    assert_error("fn f(a: Int, b: Int = 1) -> Int = a + b\nfn main() { let _ = f(b: 1, 2) }\n", "E_ARG_POS_AFTER_NAMED", "positional");
}

#[test]
fn unknown_named_argument() {
    assert_error("fn f(a: Int, b: Int = 1) -> Int = a + b\nfn main() { let _ = f(1, c: 2) }\n", "E_ARG_UNKNOWN", "`c`");
}

#[test]
fn duplicate_argument() {
    assert_error("fn f(a: Int, b: Int = 1) -> Int = a + b\nfn main() { let _ = f(1, b: 2, b: 3) }\n", "E_ARG_DUPLICATE", "`b`");
    assert_error("fn f(a: Int, b: Int = 1) -> Int = a + b\nfn main() { let _ = f(1, a: 2) }\n", "E_ARG_DUPLICATE", "`a`");
    assert_error("fn f(a: Int, b: Int = 1) -> Int = a + b\nfn main() { let _ = 1 |> f(a: 2) }\n", "E_ARG_DUPLICATE", "piped");
}

#[test]
fn missing_argument() {
    assert_error("fn f(a: Int, b: Int = 1) -> Int = a + b\nfn main() { let _ = f(b: 2) }\n", "E_ARG_MISSING", "`a`");
    assert_error("fn f(a: Int, b: Int, c: Int = 1) -> Int = a + b\nfn main() { let _ = f(c: 2) }\n", "E_ARG_MISSING", "`a`, `b`");
}

#[test]
fn named_argument_on_indirect_call() {
    assert_error("fn f(a: Int, b: Int = 1) -> Int = a + b\nfn main() { let g = f\n let _ = g(1, b: 2) }\n", "E_ARG_NAMED_INDIRECT", "local function value");
    assert_error("fn main() { let _ = Some(x: 1) }\n", "E_ARG_NAMED_INDIRECT", "constructor");
    assert_error("fn main() { let _ = show(x: 1) }\n", "E_ARG_NAMED_INDIRECT", "built-in");
}

#[test]
fn unsupported_default_positions() {
    let src = "type T = A { x: Int = 1 } | B\nfn main() {}\n";
    assert_eq!(errors(src), vec!["E_DEFAULT_PARAM_UNSUPPORTED"]);
    let src = "trait Foo[a] { fn m(x: a, y: Int) -> a }\nimpl Foo[Int] { fn m(x: Int, y: Int = 2) -> Int = x }\nfn main() {}\n";
    assert_eq!(errors(src), vec!["E_DEFAULT_PARAM_UNSUPPORTED"]);
    let errs = errors("fn main() { fn g(x: Int = 1) -> Int = x\n let _ = g(1) }\n");
    assert_eq!(errs, vec!["E_DEFAULT_PARAM_UNSUPPORTED"]);
}

/// A struct literal may leave out exactly the fields with defaults.
#[test]
fn struct_defaults_and_missing_fields() {
    assert_clean_check("struct C { a: Int = 1, b: String = \"x\" }\nfn main() { let c = C {}\n let _ = c.a }\n");
    let errs = errors("struct C { a: Int, b: Int = 2 }\nfn main() { let _ = C { b: 3 } }\n");
    assert_eq!(errs.len(), 1, "{errs:?}");
    assert!(errs[0].contains("MISSING_FIELD"), "{errs:?}");
}

// ---------------------------------------------------------------------------
// Trait laws

const MONOID: &str = r#"trait Monoid[a] {
  fn empty() -> a
  fn combine(x: a, y: a) -> a
  law left_id(x: a) { combine(empty(), x) == x }
  law right_id(x: a) { combine(x, empty()) == x }
  law assoc(x: a, y: a, z: a) { combine(combine(x, y), z) == combine(x, combine(y, z)) }
}
"#;

#[test]
fn lawful_impl_passes_generated_law_tests() {
    let src = format!("{MONOID}\nimpl Monoid[Int] {{\n  fn empty() -> Int = 0\n  fn combine(x: Int, y: Int) -> Int = x + y\n}}\n\nimpl Monoid[String] {{\n  fn empty() -> String = \"\"\n  fn combine(x: String, y: String) -> String = x ++ y\n}}\n");
    let (code, report) = ker_test(&src, &[]);
    assert_eq!(code, 0, "{}", report.to_compact());
    let tests = tests_of(&report);
    assert_eq!(tests.len(), 6);
    for name in ["law Monoid[Int]::left_id", "law Monoid[Int]::assoc", "law Monoid[String]::right_id"] {
        let t = test_named(&tests, name);
        assert_eq!(status(t), "passed");
        assert_eq!(str_at(t, &["kind"]), "law");
        assert_eq!(str_at(t, &["law", "owner"]), "Monoid");
        assert_eq!(str_at(t, &["law_status"]), "tested");
    }
}

/// A broken impl fails with a shrunk counterexample, and the failure names the
/// trait, the impl and the law.
#[test]
fn unlawful_impl_fails_with_shrunk_counterexample() {
    let src = format!("{MONOID}\nimpl Monoid[Int] {{\n  fn empty() -> Int = 0\n  fn combine(x: Int, y: Int) -> Int = x - y\n}}\n");
    let (code, report) = ker_test(&src, &[]);
    assert_ne!(code, 0);
    let tests = tests_of(&report);
    let right = test_named(&tests, "law Monoid[Int]::right_id");
    assert_eq!(status(right), "passed", "x - 0 == x");
    let left = test_named(&tests, "law Monoid[Int]::left_id");
    assert_eq!(status(left), "failed");
    let cx = left.get("counterexample").unwrap();
    assert_eq!(strings(cx, "params"), vec!["x"]);
    assert_eq!(strings(cx, "shrunk_counterexample"), vec!["1"]);
    assert!(str_at(cx, &["failure"]).contains("the law returned false"));
    assert!(str_at(cx, &["replay_cmd"]).contains("law Monoid[Int]::left_id"));
    let assoc = test_named(&tests, "law Monoid[Int]::assoc");
    assert_eq!(status(assoc), "failed");
    let shrunk = strings(assoc.get("counterexample").unwrap(), "shrunk_counterexample");
    assert_eq!(shrunk.len(), 3);
    assert!(shrunk.iter().all(|v| v == "0" || v == "1" || v == "-1"), "not shrunk: {shrunk:?}");

    let (_, out) = ker_test_text(&src);
    assert!(out.contains("FAIL  law Monoid[Int]::left_id"), "{out}");
    assert!(out.contains("shrunk"), "{out}");
    assert!(out.contains("tested"), "{out}");
}

/// `@unlawful(law, "reason")` skips one law; `@unlawful("reason")` all of
/// them. The skipped laws generate no tests and are reported by `ker audit`.
#[test]
fn unlawful_opt_outs_skip_tests_and_show_in_audit() {
    let src = format!(
        "{MONOID}\n@unlawful(assoc, \"subtraction is not associative\")\nimpl Monoid[Int] {{\n  fn empty() -> Int = 0\n  fn combine(x: Int, y: Int) -> Int = x - y\n}}\n\n@unlawful(\"float rounding\")\nimpl Monoid[Float] {{\n  fn empty() -> Float = 0.0\n  fn combine(x: Float, y: Float) -> Float = x + y\n}}\n\ntest \"anchor\" {{ assert(true) }}\n"
    );
    let (_, report) = ker_test(&src, &["--filter", "Monoid[Int]::right_id"]);
    assert_eq!(tests_of(&report).len(), 1);
    let (_, report) = ker_test(&src, &[]);
    let names: Vec<String> = tests_of(&report).iter().map(|t| str_at(t, &["name"]).to_string()).collect();
    assert!(!names.iter().any(|n| n.contains("assoc") || n.contains("Float")), "{names:?}");
    assert!(names.contains(&"law Monoid[Int]::right_id".to_string()));

    let audit = audit_json(&src);
    let rows = law_rows(&audit);
    assert_eq!(rows.len(), 6);
    let assoc = law_row(&rows, "Monoid", "Int", "assoc");
    assert_eq!(str_at(assoc, &["status"]), "unlawful");
    assert_eq!(str_at(assoc, &["reason"]), "subtraction is not associative");
    assert_eq!(assoc.get("unlawful").and_then(Json::as_bool), Some(true));
    assert_eq!(assoc.get("licenses_rewrites").and_then(Json::as_bool), Some(false));
    assert!(matches!(assoc.get("test"), Some(Json::Null)));
    for law in ["left_id", "right_id", "assoc"] {
        let r = law_row(&rows, "Monoid", "Float", law);
        assert_eq!(str_at(r, &["status"]), "unlawful");
        assert_eq!(str_at(r, &["reason"]), "float rounding");
    }
    let left = law_row(&rows, "Monoid", "Int", "left_id");
    assert_eq!(str_at(left, &["status"]), "tested");
    assert_eq!(str_at(left, &["test"]), "law Monoid[Int]::left_id");
    assert_eq!(str_at(left, &["kind"]), "trait");

    let txt = audit_text(&src);
    assert!(txt.contains("laws (6 total, 4 @unlawful; only proved laws license rewrites):"), "{txt}");
    assert!(txt.contains("Monoid[Int]::assoc") && txt.contains("UNLAWFUL: \"subtraction is not associative\""), "{txt}");
    assert!(txt.contains("Monoid[Int]::left_id") && txt.contains("tested by `ker test` (sampled, not proved)"), "{txt}");
}

#[test]
fn unlawful_needs_a_reason() {
    let base = "trait T[a] {\n  fn m(x: a) -> a\n  law l(x: a) { m(x) == x }\n}\n";
    let imp = "impl T[Int] { fn m(x: Int) -> Int = x }\nfn main() {}\n";
    assert_error(&format!("{base}@unlawful(\"\")\n{imp}"), "E_UNLAWFUL_REASON", "reason");
    assert_error(&format!("{base}@unlawful(\"   \")\n{imp}"), "E_UNLAWFUL_REASON", "reason");
    assert_error(&format!("{base}@unlawful(l)\n{imp}"), "E_UNLAWFUL_REASON", "reason");
    assert_error(&format!("{base}@unlawful\n{imp}"), "E_UNLAWFUL_REASON", "reason");
    assert_error(&format!("{base}@unlawful(\"why\")\nfn main() {{}}\n"), "E_UNLAWFUL_REASON", "impl");
    assert_error(&format!("{base}@unlawful(nope, \"r\")\n{imp}"), "E_UNKNOWN_LAW", "`l`");
    assert_clean_check(&format!("{base}@unlawful(l, \"identity is fine but documented\")\n{imp}"));
}

#[test]
fn law_declaration_errors() {
    assert_error("trait T[a] {\n  fn m(x: a) -> a\n  law l(x) { m(x) == x }\n}\nfn main() {}\n", "E_LAW_PARAM_TYPE", "x");
    assert_error("trait T[a] {\n  fn m(x: a) -> a\n  law l(m: a) { m == m }\n}\nfn main() {}\n", "E_LAW_PARAM_SHADOWS", "`m`");
}

/// `requires` guards a law (inputs failing the guard pass vacuously);
/// `law l(..) { lhs } == { rhs }` states an equation; a generic impl's laws
/// are reported as unchecked (no concrete inputs to generate).
#[test]
fn law_guards_equations_and_generic_impls() {
    let src = r#"trait Counter[a] {
  fn dec(x: a) -> a
  fn norm(x: a) -> a
  law nonneg(x: a) requires x > 0 { dec(x) >= 0 }
  law idem(x: a) { norm(norm(x)) } == { norm(x) }
}

impl Counter[Int] {
  fn dec(x: Int) -> Int = x - 1
  fn norm(x: Int) -> Int = if x < 0 { 0 - x } else { x }
}

trait Pick[a] {
  fn pick(x: a, y: a) -> a
  law same(x: a) { pick(x, x) == x }
}

impl Pick[Option[t]] {
  fn pick(x: Option[t], y: Option[t]) -> Option[t] = x
}
"#;
    let (code, report) = ker_test(src, &[]);
    assert_eq!(code, 0, "{}", report.to_compact());
    let tests = tests_of(&report);
    assert_eq!(tests.len(), 2);
    assert_eq!(status(test_named(&tests, "law Counter[Int]::nonneg")), "passed");
    assert_eq!(status(test_named(&tests, "law Counter[Int]::idem")), "passed");

    // Without the guard the same law fails at 0.
    let unguarded = src.replace(" requires x > 0", "");
    let (_, report) = ker_test(&unguarded, &[]);
    let t = tests_of(&report);
    let nonneg = test_named(&t, "law Counter[Int]::nonneg");
    assert_eq!(status(nonneg), "failed");
    assert_eq!(strings(nonneg.get("counterexample").unwrap(), "shrunk_counterexample"), vec!["0"]);

    let rows = law_rows(&audit_json(src));
    let generic = law_row(&rows, "Pick", "Option[t]", "same");
    assert_eq!(str_at(generic, &["status"]), "unchecked");
    assert!(audit_text(src).contains("unchecked (generic impl: no generated inputs)"));
}

#[test]
fn law_status_lattice() {
    assert_eq!(LawStatus::Unchecked.as_str(), "unchecked");
    assert_eq!(LawStatus::Tested.as_str(), "tested");
    assert_eq!(LawStatus::Proved.as_str(), "proved");
    assert_eq!(LawStatus::Unlawful("r".into()).as_str(), "unlawful");
    assert!(LawStatus::Proved.licenses_rewrites());
    for s in [LawStatus::Unchecked, LawStatus::Tested, LawStatus::Unlawful("r".into())] {
        assert!(!s.licenses_rewrites(), "{s:?} must not license rewrites");
    }
}

// ---------------------------------------------------------------------------
// Effect laws

const STATE: &str = r#"effect State[s] {
  get() -> s
  put(v: s) -> Unit
  law get_put(v: s) {
    put(v)
    get() == v
  }
  law put_get(v: s) { put(v); get() } == { put(v); v }
  law put_put(a: s, b: s) { put(a); put(b) } == { put(b) }
}

fn run_state(init: Int, body: () -> a ! {State[Int] | e}) -> (a, Int) ! e {
  handle body() state s = init {
    get() => resume(s),
    put(v) => {
      s = v
      resume(())
    },
    return(x) => (x, s),
  }
}
"#;

#[test]
fn lawful_handler_passes_effect_laws() {
    let src = format!("{STATE}\ntest laws State[Int] for run_state\n");
    let (code, report) = ker_test(&src, &[]);
    assert_eq!(code, 0, "{}", report.to_compact());
    let tests = tests_of(&report);
    assert_eq!(tests.len(), 3);
    for law in ["get_put", "put_get", "put_put"] {
        let t = test_named(&tests, &format!("law State[Int]::{law} for run_state"));
        assert_eq!(status(t), "passed");
        assert_eq!(str_at(t, &["kind"]), "law");
        assert_eq!(t.get("law").and_then(|l| l.get("effect")).and_then(Json::as_bool), Some(true));
        assert_eq!(str_at(t, &["law", "instance"]), "State[Int] for run_state");
    }
}

/// A handler that adds instead of storing breaks every law: the failure shows
/// each side's observation (result, final state, outer trace) and its
/// Call/Reply transcript, and the counterexample uses the handler's own
/// parameter names for its setup arguments.
#[test]
fn buggy_handler_fails_with_transcript_diff() {
    let src = format!(
        "{STATE}\nfn sloppy(init: Int, body: () -> a ! {{State[Int] | e}}) -> (a, Int) ! e {{\n  handle body() state s = init {{\n    get() => resume(s),\n    put(v) => {{\n      s = s + v\n      resume(())\n    }},\n    return(x) => (x, s),\n  }}\n}}\n\ntest laws State[Int] for sloppy\n"
    );
    let (code, report) = ker_test(&src, &[]);
    assert_ne!(code, 0);
    let tests = tests_of(&report);
    let pp = test_named(&tests, "law State[Int]::put_put for sloppy");
    assert_eq!(status(pp), "failed");
    let cx = pp.get("counterexample").unwrap();
    assert_eq!(strings(cx, "params"), vec!["init", "a", "b"]);
    assert_eq!(strings(cx, "shrunk_counterexample"), vec!["0", "1", "0"]);
    let failure = str_at(cx, &["failure"]);
    assert!(failure.contains("the two sides are observably different"), "{failure}");
    // rc4: `return(x) => (x, s)` projects the handler state into the result,
    // so the observation is ((result, stdout, stderr), done) with no extra
    // state snapshot: equality is observational (Fable rc3 laws).
    assert!(failure.contains("left (handler result, stdout, stderr) = ((((), 1), [], []), true), right = ((((), 0), [], []), true)"), "{failure}");
    assert!(failure.contains("left transcript (Call, Reply) = [(State::Call::Put(1), State::Reply::Put(())), (State::Call::Put(0), State::Reply::Put(()))]"), "{failure}");
    assert!(failure.contains("right transcript = [(State::Call::Put(0), State::Reply::Put(()))]"), "{failure}");

    let gp = test_named(&tests, "law State[Int]::get_put for sloppy");
    assert_eq!(status(gp), "failed");
    let failure = str_at(gp, &["counterexample", "failure"]);
    assert!(failure.contains("the law returned false under the handler"), "{failure}");
    assert!(failure.contains("State::Call::Get, State::Reply::Get("), "{failure}");
}

/// The outer trace is part of the observation: a handler that logs each
/// `put` to stdout breaks `put_put` even though the final state agrees.
#[test]
fn outer_trace_is_compared() {
    let src = format!(
        "{STATE}\nfn noisy(init: Int, body: () -> a ! {{State[Int] | e}}) -> (a, Int) ! {{Stdout | e}} {{\n  handle body() state s = init {{\n    get() => resume(s),\n    put(v) => {{\n      println(\"put\")\n      s = v\n      resume(())\n    }},\n    return(x) => (x, s),\n  }}\n}}\n\ntest laws State[Int] for noisy\n"
    );
    let (_, report) = ker_test(&src, &[]);
    let tests = tests_of(&report);
    assert_eq!(status(test_named(&tests, "law State[Int]::get_put for noisy")), "passed");
    assert_eq!(status(test_named(&tests, "law State[Int]::put_get for noisy")), "passed");
    let pp = test_named(&tests, "law State[Int]::put_put for noisy");
    assert_eq!(status(pp), "failed");
    let failure = str_at(pp, &["counterexample", "failure"]);
    assert!(failure.contains(r#"[("println", "put"), ("println", "put")]"#), "{failure}");
    assert!(failure.contains(r#"right = ((((), 0), [("println", "put")], []), true)"#), "{failure}");
}

/// The derived transcript helpers are ordinary functions: `E::record` returns
/// the result with its `(Call, Reply)` transcript, and `E::replay` answers the
/// same computation from that transcript with no handler.
#[test]
fn record_and_replay() {
    let src = format!(
        "{STATE}\nfn main() ! Console {{\n  let ((r, trace), s) = run_state(5, fn() {{ State::record(fn() {{ put(get() + 1); get() }}) }})\n  println(\"{{r}} {{s}}\")\n  println(show(trace))\n  let again = State::replay(trace, fn() {{ put(get() + 1); get() }})\n  println(show(again))\n}}\n"
    );
    assert_eq!(
        parity(&src),
        "6 6\n[(State::Call::Get, State::Reply::Get(5)), (State::Call::Put(6), State::Reply::Put(())), (State::Call::Get, State::Reply::Get(6))]\n6\n"
    );
}

#[test]
fn effect_law_audit_rows() {
    let src = format!("{STATE}\ntest laws State[Int] for run_state\n\neffect Ping {{\n  ping(n: Int) -> Int\n  law echo(n: Int) {{ ping(n) == n }}\n}}\n");
    let rows = law_rows(&audit_json(&src));
    assert_eq!(rows.len(), 4);
    let gp = law_row(&rows, "State", "State[Int] for run_state", "get_put");
    assert_eq!(str_at(gp, &["kind"]), "effect");
    assert_eq!(str_at(gp, &["status"]), "tested");
    assert_eq!(str_at(gp, &["test"]), "law State[Int]::get_put for run_state");
    let echo = law_row(&rows, "Ping", "", "echo");
    assert_eq!(str_at(echo, &["status"]), "unchecked");
    let txt = audit_text(&src);
    assert!(txt.contains("State[Int]::get_put for run_state"), "{txt}");
    assert!(txt.contains("Ping::echo") && txt.contains("unchecked (no `test laws` binding)"), "{txt}");
}

#[test]
fn effect_law_binding_errors() {
    let e = "effect E {\n  op(x: Int) -> Int\n  law l(x: Int) { op(x) == x }\n}\n";
    assert_error(&format!("{e}test laws E for nope\n"), "E_LAW_BINDING", "nope");
    assert_error(&format!("{e}test laws Nope for h\n"), "E_LAW_BINDING", "Nope");
    assert_error("effect E { op(x: Int) -> Int }\nfn h(body: () -> a ! {E | e}) -> a ! e { handle body() { op(x) => resume(x) } }\ntest laws E for h\n", "E_LAW_BINDING", "no laws");
    assert_error(&format!("{e}fn h(body: () -> a ! {{E | e}}) -> a ! e {{ handle body() {{ op(x) => resume(x) }} }}\ntest laws E[Int] for h\n"), "E_LAW_BINDING", "type argument");
    assert_clean_check(&format!("{e}fn h(body: () -> a ! {{E | e}}) -> a ! e {{ handle body() {{ op(x) => resume(x) }} }}\ntest laws E for h\n"));
}

// ---------------------------------------------------------------------------
// Tool output

/// The functions the resolver derives (default thunks, transcript helpers)
/// stay out of `ker audit` definitions and `ker iface`; signatures show
/// defaults.
#[test]
fn derived_functions_are_hidden_from_tools() {
    let src = format!("{STATE}\ntest laws State[Int] for run_state\n\nstruct C {{ a: Int = 1 }}\n\nfn step(x: Int, by: Int = 1) -> Int = x + by\n\nfn main() {{ let _ = step(C {{}}.a) }}\n");
    let audit = audit_json(&src);
    let defs = audit.get("definitions").and_then(Json::as_array).unwrap();
    let names: Vec<&str> = defs.iter().map(|d| d.get("name").and_then(Json::as_str).unwrap()).collect();
    assert_eq!(names, vec!["main", "run_state", "step"]);
    let step = defs.iter().find(|d| d.get("name").and_then(Json::as_str) == Some("step")).unwrap();
    assert_eq!(str_at(step, &["signature"]), "fn step(x: Int, by: Int = 1) -> Int");
    let t = Temp::new("iface");
    let f = t.file("i.ker", &src);
    let iface = text(&ker(&["iface"], &f).stdout);
    assert!(!iface.contains("$default") && !iface.contains("State::record"), "{iface}");
    assert!(iface.contains("fn step(x: Int, by: Int = 1) -> Int"), "{iface}");
}

// ---------------------------------------------------------------------------
// Formatting

const FMT_CANONICAL: &str = r#"struct Config {
  host: String = "localhost",
  port: Int = 8080,
  tags: Array[String] = ["a", "b"],
}

trait Monoid[a] {
  fn empty() -> a
  fn combine(x: a, y: a, scale: Int = 1) -> a

  law left_id(x: a) { combine(empty(), x) == x }
  law nonneg(x: a) requires x > empty() { combine(x, x) >= x }
  law comm(x: a, y: a) { combine(x, y) } == { combine(y, x) }
}

effect State[s] {
  get() -> s
  put(v: s, force: Bool = false) -> Unit

  law get_put(v: s) {
    put(v)
    get() == v
  }
}

@unlawful(comm, "only commutative for small values")
@unlawful("documented: \"approximate\"")
impl Monoid[Int] {
  fn empty() -> Int = 0

  fn combine(x: Int, y: Int, scale: Int) -> Int = x + y
}

fn step(x: Int, delta: Int = 1, scale: Int = 2) -> Int {
  (x + delta) * scale
}

test laws State[Int] for run

fn main() {
  let c = Config { port: 9090 }
  let d = Config {}
  let _ = step(scale: 5, x: 10)
  let _ = 10 |> step(delta: 0)
}
"#;

#[test]
fn fmt_round_trips_new_forms() {
    let once = fmt(FMT_CANONICAL);
    assert_eq!(once, FMT_CANONICAL, "fmt changed canonical text");
    let messy = "struct Config { host: String = \"localhost\", port: Int=8080 }\ntrait T[a] { fn m(x: a, k: Int=1) -> a\n law l(x: a) requires x == x { m(x) == x }\n law e(x: a) { m(x) } == { x } }\n@unlawful( l , \"why\" )\nimpl T[Int] { fn m(x: Int, k: Int) -> Int = x }\nfn f(a: Int, b: Int = 2) -> Int = a\nfn main() { let _ = f(b : 3, a: 1) }\ntest laws E[Int] for h\n";
    let a = fmt(messy);
    let b = fmt(&a);
    assert_eq!(a, b, "fmt is not idempotent");
    for needle in ["port: Int = 8080", "k: Int = 1", "law l(x: a) requires x == x { m(x) == x }", "law e(x: a) { m(x) } == { x }", "@unlawful(l, \"why\")", "b: Int = 2", "f(b: 3, a: 1)", "test laws E[Int] for h"] {
        assert!(a.contains(needle), "missing {needle:?} in:\n{a}");
    }
}
