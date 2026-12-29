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

/// Each built-in impl of a type answers for its own `@unlawful` notes, and a
/// prelude trait, in scope everywhere, is shown by its bare name.
#[test]
fn unlawful_notes_on_built_in_impls_of_one_type() {
    let foo = "type Foo = Foo(Int)\n";
    let show = "impl Show[Foo] { fn show(x: Foo) -> String = \"foo\" }\n";
    let eq = "impl Eq[Foo] { fn eq(a: Foo, b: Foo) -> Bool = true }\n";
    let main = "fn main() {}\n";
    let nolaw = "@unlawful(nolaw, \"r\")\n";
    let all = "@unlawful(\"eq is constant here\")\n";
    for (src, owner) in [
        (format!("{foo}{nolaw}{eq}{main}"), "Eq"),
        (format!("{foo}{show}{nolaw}{eq}{main}"), "Eq"),
        (format!("{foo}{all}{eq}{nolaw}{show}{main}"), "Show"),
    ] {
        assert_error(&src, "E_UNKNOWN_LAW", &format!("the law `nolaw`, but `{owner}` declares no laws"));
    }
    for src in [format!("{foo}{all}{eq}{main}"), format!("{foo}{show}{all}{eq}{main}")] {
        let txt = audit_text(&src);
        assert!(txt.contains(" Eq[Foo]::*") && txt.contains("UNLAWFUL: \"eq is constant here\""), "{txt}");
        assert_eq!(str_at(law_row(&law_rows(&audit_json(&src)), "Eq", "Foo", "*"), &["status"]), "unlawful");
    }
}

#[test]
fn law_declaration_errors() {
    assert_error("trait T[a] {\n  fn m(x: a) -> a\n  law l(x) { m(x) == x }\n}\nfn main() {}\n", "E_LAW_PARAM_TYPE", "x");
    assert_error("trait T[a] {\n  fn m(x: a) -> a\n  law l(m: a) { m == m }\n}\nfn main() {}\n", "E_LAW_PARAM_SHADOWS", "`m`");
    // A law must hold at every instance, so its body may use only what
    // every instance has.
    assert_error("trait T[a] {\n  fn m(x: a) -> a\n  law l(x: a) requires x > 0 { m(x) == x }\n}\nfn main() {}\n", "E_LAW_NOT_GENERIC", "only type-checks when `a` is `Int`");
    // A law is hermetic where it is written, impl or no impl.
    assert_error("trait T[a] {\n  fn m(x: a) -> a\n  law l(x: a) { println(\"hi\"); m(x) == x }\n}\nfn main() {}\n", "E_NONHERMETIC_TEST", "the law `T::l` calls `println`");
    // An instance lacking a bound the law needs names the law and the impl;
    // inputs no generator can make are refused at the declaration too.
    let c = check("trait T[a] {\n  fn m(x: a) -> a\n  law l(x: a) { m(x) == x }\n}\nstruct F { f: (Int) -> Int }\nimpl T[F] { fn m(x: F) -> F = x }\nfn main() {}\n");
    let errs: Vec<String> = c.user_diagnostics().filter(|d| d.is_error()).map(|d| format!("{}: {}", d.code, d.message)).collect();
    assert_eq!(errs.len(), 2, "{errs:#?}");
    assert!(errs.iter().any(|e| e.starts_with("E_NO_IMPL: The law `T::l` needs `Eq[F]`")), "{errs:#?}");
    assert!(errs.iter().any(|e| e.starts_with("E_PROP_GEN: `ker test` generates the input `x` from its type, but `F` has no `Arbitrary`")), "{errs:#?}");
}

/// `requires` guards a law (inputs failing the guard pass vacuously);
/// `law l(..) { lhs } == { rhs }` states an equation; a generic impl's laws
/// are reported as unchecked (no concrete inputs to generate).
#[test]
fn law_guards_equations_and_generic_impls() {
    let src = r#"trait Counter[a] {
  fn dec(x: a) -> a
  fn norm(x: a) -> a
  fn n(x: a) -> Int
  law nonneg(x: a) requires n(x) > 0 { n(dec(x)) >= 0 }
  law idem(x: a) { norm(norm(x)) } == { norm(x) }
}

impl Counter[Int] {
  fn dec(x: Int) -> Int = x - 1
  fn norm(x: Int) -> Int = if x < 0 { 0 - x } else { x }
  fn n(x: Int) -> Int = x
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
    let unguarded = src.replace(" requires n(x) > 0", "");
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
    // The observation is ((result, stdout, stderr), entered, done, final
    // states): the handler state is compared even when `return` also shows it.
    assert!(failure.contains("left ((handler result, stdout, stderr), entered the body, finished it, final state) = ((((), 1), [], []), true, true, [[], [], 1]), right = ((((), 0), [], []), true, true, [[], [], 0])"), "{failure}");
    assert!(failure.contains("left transcript (Call, Reply) = [(State::Call::Put(1), State::Reply::Put(())), (State::Call::Put(0), State::Reply::Put(()))]"), "{failure}");
    assert!(failure.contains("right transcript = [(State::Call::Put(0), State::Reply::Put(()))]"), "{failure}");

    let gp = test_named(&tests, "law State[Int]::get_put for sloppy");
    assert_eq!(status(gp), "failed");
    let failure = str_at(gp, &["counterexample", "failure"]);
    assert!(failure.contains("the law returned false under the handler"), "{failure}");
    assert!(failure.contains("State::Call::Get, State::Reply::Get("), "{failure}");
}

/// A setup argument whose name a law parameter already uses is generated
/// under a name no program can write, so a law may name a parameter after
/// the renamed one (`handler_x`) and every argument is sampled on its own.
#[test]
fn setup_arguments_never_collide_with_law_parameters() {
    let law = |rhs: &str| format!("effect State {{\n  get() -> Int\n  law same(x: Int, handler_x: Int) {{ get() + x + handler_x }} == {{ {rhs} }}\n}}\nfn h(x: Int, body: () -> a ! {{State | e}}) -> a ! e {{\n  handle body() state st = x {{ get() => resume(st) }}\n}}\ntest laws State for h\n");
    let (code, report) = ker_test(&law("handler_x + x + get()"), &[]);
    assert_eq!(code, 0, "{}", report.to_compact());
    let (code, report) = ker_test(&law("handler_x + x"), &[]);
    assert_ne!(code, 0);
    let tests = tests_of(&report);
    let t = test_named(&tests, "law State::same for h");
    assert_eq!(status(t), "failed");
    let cx = t.get("counterexample").unwrap();
    assert_eq!(strings(cx, "params"), vec!["$handler_x", "x", "handler_x"]);
    assert!(str_at(cx, &["failure"]).contains("the two sides are observably different"), "{}", report.to_compact());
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
    assert!(failure.contains(r#"right = ((((), 0), [("println", "put")], []), true, true, [[], [("println", "put")], 0])"#), "{failure}");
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

#[test]
fn guarded_law_does_not_count_rejected_samples() {
    // Rejected `requires` samples must not count toward
    // `samples_run` or `passed_samples`, and guarded laws should run up to
    // the requested number of accepted samples instead of silently exiting 0.
    let t = Temp::new("guarded-samples");
    let f_false_pass = t.file(
        "false_pass.ker",
        r#"trait Pos[a] {
  fn n(x: a) -> Int
  law pos3(a: a, b: a, c: a) requires n(a) > 0 and n(b) > 0 and n(c) > 0 {
    n(a) < 900000 and n(b) < 900000 and n(c) < 900000
  }
}
impl Pos[Int] { fn n(x: Int) -> Int = x }
"#,
    );
    let o = ker(&["test", "--seed", "42", "--samples", "100"], &f_false_pass);
    assert_eq!(o.status.code(), Some(1), "guarded law with failing large inputs should fail:\n{}{}", text(&o.stdout), text(&o.stderr));

    let f_counts = t.file(
        "counts.ker",
        r#"trait Rare[a] {
  fn id(x: a) -> a
  fn n(x: a) -> Int
  law rare_bad(x: a) requires n(x) > 500000 { id(x) != x }
}
impl Rare[Int] { fn id(x: Int) -> Int = x
  fn n(x: Int) -> Int = x }
"#,
    );
    let o2 = ker(&["test", "--json", "--seed", "42", "--samples", "100"], &f_counts);
    assert_eq!(o2.status.code(), Some(1), "{}{}", text(&o2.stdout), text(&o2.stderr));
    let j = Json::parse(&text(&o2.stdout)).unwrap();
    let test0 = &j.get("tests").and_then(Json::as_array).unwrap()[0];
    let samples_run = test0.get("samples").and_then(Json::as_i64).unwrap();
    let passed_before = test0.get("counterexample").and_then(|c| c.get("passed_samples")).and_then(Json::as_i64).unwrap();
    assert_eq!(samples_run, 1, "first accepted sample failed, so samples_run must be 1:\n{}", j.to_pretty());
    assert_eq!(passed_before, 0, "0 accepted samples passed before failure:\n{}", j.to_pretty());

    // Only a law's own guard rejects a sample: a panic is a failure,
    // whatever its message says.
    let f_panic = t.file("panic.ker", "fn check(x: Int) -> Bool {\n  if x != 12345 { panic(\"ker:requires-rejected\") }\n  false\n}\ntest \"panics\" (x: Int) { check(x) }\n");
    let o3 = ker(&["test", "--seed", "42"], &f_panic);
    assert_eq!(o3.status.code(), Some(1), "{}{}", text(&o3.stdout), text(&o3.stderr));
    assert!(text(&o3.stdout).contains("E_TRAP_PANIC"), "{}", text(&o3.stdout));
}

#[test]
fn effect_equivalence_laws_catch_ignored_body_and_post_resume_var() {
    // Equivalence laws must fail if the handler never enters
    // `body()` (including `by obs`), and must observe captured `var` mutations
    // happening after `resume(...)` / before the handler returns.
    let t = Temp::new("eff-laws");
    let f = t.file(
        "eff_laws.ker",
        r#"effect Sq {
  sq(n: Int) -> Int
  law pure(n: Int) { sq(n) } == { n * n }
}
fn ignore_body(body: () -> a ! {Sq | e}) -> Int ! e { 0 }
test laws Sq for ignore_body

effect Writer {
  tell(w: String) -> Unit
  contents() -> String
  law tell_tell(a: String, b: String) { tell(a); tell(b) } == { tell(a ++ b) }
}
fn ignore_writer(body: () -> a ! {Writer | e}) -> Unit ! e { () }
fn written() -> String ! Writer = contents()
test laws Writer for ignore_writer by written

effect Log {
  ctl emit(x: Int) -> Unit
  law coalesce(a: Int, b: Int) { emit(a); emit(b) } == { emit(a + b) }
}
fn post_resume_var(body: () -> a ! {Log | e}) -> a ! e {
  var count = 0
  let r = handle body() {
    emit(_) => {
      let v = resume(())
      count = count + 1
      v
    }
  }
  r
}
test laws Log for post_resume_var
"#,
    );
    let o = ker(&["test", "--json", "--seed", "42", "--samples", "20"], &f);
    assert_eq!(o.status.code(), Some(1), "all 3 broken handlers must fail:\n{}{}", text(&o.stdout), text(&o.stderr));
    let j = Json::parse(&text(&o.stdout)).unwrap();
    assert_eq!(j.get("passed").and_then(Json::as_i64), Some(0), "none of the 3 broken handlers may pass:\n{}", j.to_pretty());
    assert_eq!(j.get("failed").and_then(Json::as_i64), Some(3), "all 3 broken handlers must fail:\n{}", j.to_pretty());
    // A handler that never runs the body exercises no sample of the law.
    let tests = tests_of(&j);
    let never = test_named(&tests, "law Sq::pure for ignore_body");
    assert_eq!(str_at(never, &["error", "code"]), "E_PROP_VACUOUS", "{}", j.to_pretty());

    // Control: a legitimate aborting ctl handler and a lawful post-resume var handler must still pass.
    let f_ok = t.file(
        "eff_laws_ok.ker",
        r#"effect Fail {
  ctl fail() -> Unit
  law abort_seq(x: Int) { fail(); x } == { fail(); 0 }
}
fn run_fail(body: () -> a ! {Fail | e}) -> Option[a] ! e {
  handle body() {
    fail() => None,
    return(x) => Some(x),
  }
}
test laws Fail for run_fail

effect SumLog {
  ctl emit(x: Int) -> Unit
  law coalesce(a: Int, b: Int) { emit(a); emit(b) } == { emit(a + b) }
}
fn lawful_post_resume(body: () -> a ! {SumLog | e}) -> a ! e {
  var total = 0
  let r = handle body() {
    emit(x) => {
      let v = resume(())
      total = total + x
      v
    }
  }
  r
}
test laws SumLog for lawful_post_resume

effect Note {
  note(s: String) -> Unit
  law idem(s: String) { note(s); note(s) } == { note(s) }
}
fn gated(on: Bool, body: () -> r ! {Note | e}) -> Option[r] ! e {
  if on { Some(handle body() { note(_) => resume(()) }) } else { None }
}
test laws Note for gated without state
"#,
    );
    let ok = ker(&["test", "--seed", "42", "--samples", "20"], &f_ok);
    assert_eq!(ok.status.code(), Some(0), "valid aborting & post-resume handlers must pass:\n{}{}", text(&ok.stdout), text(&ok.stderr));
}

#[test]
fn proptest_collections_normalize_with_custom_ord_keys() {
    // Generated and shrunk Set, SortedDict, and Dict values must
    // preserve invariants under the key type's custom `Ord` impl.
    let t = Temp::new("custom-ord-colls");
    let f = t.file(
        "custom_ord.ker",
        r#"struct Rev { x: Int }
impl Eq[Rev] { total fn eq(a: Rev, b: Rev) -> Bool = a.x == b.x }
impl Ord[Rev] { total fn cmp(a: Rev, b: Rev) -> Ordering = cmp(b.x, a.x) }

struct Mod2 { x: Int }
impl Eq[Mod2] { total fn eq(a: Mod2, b: Mod2) -> Bool = a.x % 2 == b.x % 2 }
impl Ord[Mod2] { total fn cmp(a: Mod2, b: Mod2) -> Ordering = cmp(a.x % 2, b.x % 2) }

test "set contains own items" (s: Set[Rev]) {
  all(s.to_array(), fn(k) { s.contains(k) })
}

test "sdict lookup own keys" (d: SortedDict[Rev, Int]) {
  all(d.keys(), fn(k) { d.contains(k) })
}

test "dict deduplicates mod2 keys" (d: Dict[Mod2, Int]) {
  len(d.keys()) <= 2
}
"#,
    );
    let o = ker(&["test", "--seed", "42", "--samples", "50"], &f);
    assert_eq!(o.status.code(), Some(0), "custom-Ord collections must maintain invariants:\n{}{}", text(&o.stdout), text(&o.stderr));
}

#[test]
fn effect_laws_compare_a_generic_eq_handler_state_structurally() {
    // A law never uses the generic `impl Eq[Bag[a]]` (which would ignore
    // the order): the final states hold the items in different orders.
    let t = Temp::new("generic-eq-law");
    let f = t.file(
        "generic_eq.ker",
        r#"struct Bag[a] { xs: Array[a] }
impl Eq[Bag[a]] where Ord[a], Eq[a] {
  total fn eq(x: Bag[a], y: Bag[a]) -> Bool = sort(x.xs) == sort(y.xs)
}

effect Put[t] {
  add(x: t) -> Unit
  law comm(a: t, b: t) { add(a); add(b) } == { add(b); add(a) }
}

fn run_int(body: () -> r ! {Put[Int] | e}) -> r ! e {
  handle body() state b = (Bag { xs: [] }) {
    add(x) => {
      b = Bag { xs: push(b.xs, x) }
      resume(())
    }
  }
}

fn run_str(body: () -> r ! {Put[String] | e}) -> r ! e {
  handle body() state b = (Bag { xs: [] }) {
    add(x) => {
      b = Bag { xs: push(b.xs, x) }
      resume(())
    }
  }
}

test laws Put[Int] for run_int
test laws Put[String] for run_str
"#,
    );
    let o = ker(&["test", "--seed", "42", "--samples", "25"], &f);
    let out = text(&o.stdout);
    assert_eq!(o.status.code(), Some(1), "{out}{}", text(&o.stderr));
    for law in ["law Put[Int]::comm for run_int", "law Put[String]::comm for run_str"] {
        assert!(out.contains(&format!("FAIL  {law}")), "{law} must compare the states structurally:\n{out}");
    }
}

#[test]
fn effect_laws_compare_observations_with_eq_impls_that_have_no_type_parameters() {
    // The replies differ only in `ver`, which each `Eq` ignores: the law
    // uses `impl Eq[Box[Int]]`, not the generic one.
    let t = Temp::new("law-observation-eq");
    for (head, used) in [("impl Eq[Box[Int]]", true), ("impl Eq[Box[a]] where Eq[a]", false)] {
        let f = t.file(
            "obs.ker",
            &format!(
                r#"struct Box[a] {{ v: a, ver: Int }}
{head} {{ total fn eq(x, y) -> Bool = x.v == y.v }}
effect Ver {{
  bump(k: Int) -> Box[Int]
  law b(x: Int) {{ bump(x) }} == {{ bump(x + 1) }}
}}
fn h(body: () -> r ! {{Ver | e}}) -> r ! e {{
  handle body() {{
    bump(k) => resume(Box {{ v: 7, ver: k }})
  }}
}}
test laws Ver for h
"#
            ),
        );
        let o = ker(&["test", "--no-cache", "--samples", "20"], &f);
        assert_eq!(o.status.code(), Some(if used { 0 } else { 1 }), "{head}:\n{}{}", text(&o.stdout), text(&o.stderr));
    }
}

#[test]
fn props_over_sets_survive_an_inconsistent_ord() {
    // `cmp` here is not an order; generating the set must not panic.
    let t = Temp::new("inconsistent-ord");
    let f = t.file(
        "bad.ker",
        r#"struct Bad { n: Int }
impl Eq[Bad] { total fn eq(a: Bad, b: Bad) -> Bool = a.n == b.n }
impl Ord[Bad] { total fn cmp(a: Bad, b: Bad) -> Ordering = if a.n % 3 == 0 { Less } else if b.n % 2 == 0 { Greater } else { Less } }
test "any set" (s: Set[Bad]) { len(s.to_array()) >= 0 }
"#,
    );
    let o = ker(&["test", "--seed", "1", "--samples", "1000"], &f);
    assert_eq!(o.status.code(), Some(0), "{}{}", text(&o.stdout), text(&o.stderr));
}

#[test]
fn effect_laws_compare_long_handler_states() {
    let t = Temp::new("long-law-state");
    let f = t.file(
        "long.ker",
        r#"effect Log {
  add(n: Int) -> Unit
  law fill(k: Int) { add(k); add(0) } == { add(k); add(0) }
}
type Cells[a] = End | Cell(a, Cells[a])
fn build(n: Int) -> Cells[Int] {
  var l = End
  for i in range(0, n) { l = Cell(i, l) }
  l
}
fn keep(body: () -> a ! {Log | e}) -> (a, Cells[Int]) ! e {
  handle body() state s = build(120000) {
    add(n) => { s = Cell(n, s); resume(()) },
    return(x) => (x, s),
  }
}
test laws Log for keep
"#,
    );
    let o = ker(&["test", "--samples", "2"], &f);
    assert_eq!(o.status.code(), Some(0), "{}{}", text(&o.stdout), text(&o.stderr));
}

#[test]
fn effect_laws_see_every_final_handler_state() {
    let t = Temp::new("law-states");
    // Each law's two sides give the same result and leave these two final states.
    for (name, law, left, right, src) in [
        ("a `multi` clause that drops the body", "law E::bad for run_e", "[[], [], 0]", "[[], [], 1]", r#"effect C { multi stop() -> Unit }
effect E {
  set(n: Int) -> Unit
  law bad(x: Int) { set(x); 0 } == { set(x + 1); 0 }
}
fn run_e(body: () -> Int ! {E | e}) -> Int ! e {
  handle {
    handle { let r = body(); stop(); r } state s = 0 {
      set(n) => { s = n; resume(()) },
    }
  } { stop() => 0 }
}
test laws E for run_e
"#),
        ("a `multi` clause that resumes twice", "law E::bad for run_e", "[[], [], 0, 0]", "[[], [], 1, 0]", r#"effect C { multi flip() -> Bool }
effect E {
  set(n: Int) -> Unit
  law bad(x: Int) { set(x); 0 } == { set(x + 1); 0 }
}
fn run_e(body: () -> Int ! {E | e}) -> Int ! e {
  handle {
    handle {
      let r = body()
      if flip() { r } else { set(0); r }
    } state s = 0 {
      set(n) => { s = n; resume(()) },
    }
  } { flip() => { let _ = resume(true); resume(false) } }
}
test laws E for run_e
"#),
        ("a handler installed around `resume`", "law E::bad for run_e", "[[], [], 1]", "[[], [], 2]", r#"effect D { op() -> Unit }
effect E {
  ctl flip(b: Bool) -> Unit
  law bad() { flip(true); 0 } == { flip(false); 0 }
}
fn run_e(body: () -> Int ! {E | e}) -> Int ! e {
  handle body() {
    flip(b) => handle resume(()) state s = if b { 1 } else { 2 } { op() => resume(()) },
  }
}
test laws E for run_e
"#),
        ("a captured value with a generic `Eq`", "law Put::comm for run_c", "[[], [], Bag { xs: [0, 1] }]", "[[], [], Bag { xs: [1, 0] }]", r#"struct Bag[a] { xs: Array[a] }
impl Eq[Bag[a]] where Ord[a], Eq[a] {
  total fn eq(x: Bag[a], y: Bag[a]) -> Bool = sort(x.xs) == sort(y.xs)
}
effect Put {
  add(x: Int) -> Unit
  law comm(a: Int, b: Int) { add(a); add(b) } == { add(b); add(a) }
}
fn run_c(body: () -> r ! {Put | e}) -> (r, () -> Int) ! e {
  handle body() state b = (Bag { xs: [] }) {
    add(x) => { b = Bag { xs: push(b.xs, x) }; resume(()) },
    return(r) => (r, fn() { len(b.xs) }),
  }
}
test laws Put for run_c
"#),
    ] {
        let f = t.file("law.ker", src);
        let o = ker(&["test", "--json", "--samples", "20"], &f);
        assert_eq!(o.status.code(), Some(1), "{name}: {}{}", text(&o.stdout), text(&o.stderr));
        let j = Json::parse(&text(&o.stdout)).unwrap();
        let tests = tests_of(&j);
        let failure = str_at(test_named(&tests, law), &["counterexample", "failure"]);
        assert!(failure.contains(&format!("{left}), right = ")) && failure.contains(&format!("{right}); left transcript")), "{name}: {failure}");
    }
}

#[test]
fn law_support_code_never_breaks_other_tests() {
    let t = Temp::new("law-support");
    for src in [
        r#"struct Wrap[a] { v: a }
impl Eq[Wrap[a]] where Eq[a] { total fn eq(x: Wrap[a], y: Wrap[a]) -> Bool = x.v == y.v }
struct HasFn { f: (Int) -> Int }
effect E {
  op() -> Unit
  law idem() { op(); op() } == { op() }
}
fn run_e(body: () -> a ! {E | e}) -> a ! e {
  handle body() state w = (Wrap { v: HasFn { f: fn(x: Int) { x } } }) {
    op() => { w = Wrap { v: HasFn { f: fn(x: Int) { x + 1 } } }; resume(()) }
  }
}
test laws E for run_e
"#,
        r#"struct Bag[a] { xs: Array[a] }
impl Ord[Bag[a]] where Ord[a] {
  total fn cmp(x: Bag[a], y: Bag[a]) -> Ordering = cmp(sort(x.xs), sort(y.xs))
}
test "use" { assert(len((Bag { xs: [Bag { xs: [1] }] }).xs) == 1) }
test "unrelated" (n: Int) { n == n }
"#,
        r#"struct Bag[a] { xs: Array[a] }
impl Eq[Bag[a]] where Eq[a] { total fn eq(x: Bag[a], y: Bag[a]) -> Bool = x.xs == y.xs }
effect E {
  op(x: Int) -> Int
  law id(x: Int) { op(x) } == { x }
}
fn run_e(body: () -> a ! {E | e}) -> a ! e = handle body() { op(x) => resume(x) }
test laws E for run_e
test "use" { assert(len((Bag { xs: [Bag { xs: [1] }] }).xs) == 1) }
"#,
    ] {
        let f = t.file("ok.ker", src);
        let o = ker(&["test", "--samples", "20"], &f);
        assert_eq!(o.status.code(), Some(0), "{}{}", text(&o.stdout), text(&o.stderr));
    }
}

#[test]
fn a_mismatch_in_a_law_property_names_the_law_and_rewrites_nothing() {
    // The property is made up at the impl: no source text there is the
    // mismatched expression, so no `show(...)` rewrite of the impl.
    let c = check("trait T[a] {\n  type Out\n  fn o(x: a) -> Out\n  law l(x: a) { o(x) == 1 }\n}\nimpl T[Int] { type Out = String; fn o(x: Int) -> String = show(x) }\n");
    let d = c.user_diagnostics().find(|d| d.code == "E_TYPE_MISMATCH").unwrap_or_else(|| panic!("{}", c.render()));
    assert!(d.repairs.is_empty(), "{:?}", d.repairs);
    assert!(d.hint.as_deref().is_some_and(|h| h.contains("law `T::l` is checked for `Int`")), "{:?}", d.hint);
}

#[test]
fn nested_data_types_are_generated_by_their_declaration() {
    // A nested data type is not refused for growing: its values are
    // generated level by level.
    let (code, out) = ker_test_text("type Nest[a] = Leaf(a) | Node(Nest[Array[a]])\n\ntest \"leaf\" (x: Nest[Int]) {\n  match x {\n    Leaf(n) => n == n,\n    Node(_) => false,\n  }\n}\n");
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("x = Node(Leaf([]))"), "{out}");
    // A field of a fixed type beside the growing one is generated too.
    let (code, out) = ker_test_text("type Tg[a] = W(a) | O(Option[Int]) | D(Tg[Array[a]])\n\ntest \"no option\" (x: Tg[Int]) {\n  match x {\n    O(_) => false,\n    _ => true,\n  }\n}\n");
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("x = O("), "{out}");
    let (code, out) = ker_test_text("type Tg[a] = W(a) | S(Set[Int]) | D(Tg[Array[a]])\n\ntest \"empty sets\" (x: Tg[Int]) {\n  match x {\n    D(S(s)) => len(s) == 0,\n    _ => true,\n  }\n}\n");
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("x = D(S(Set(["), "{out}");
    // What it holds at any level is still checked; a collection whose key
    // type is written out (`Set[Int]`) is generated at every level.
    let c = check(
        r#"type Nest[a] = Leaf(a) | Node(Nest[Array[a]])
type Keyed[a] = Here(Set[a]) | Deeper(Keyed[Array[a]])
test "index" (x: Nest[Fin[3]]) { let _ = x; true }
test "half" (x: Nest[(Int, F16)]) { let _ = x; true }
test "keys" (x: Keyed[Int]) { let _ = x; true }
type Tagged[a] = Tags(Set[Int]) | Wrap(a) | Down(Tagged[Array[a]])
test "fixed keys" (x: Tagged[Int]) { let _ = x; true }
"#,
    );
    let errs: Vec<String> = c.user_diagnostics().filter(|d| d.is_error()).map(|d| format!("{}: {}", d.code, d.message)).collect();
    assert_eq!(errs.len(), 3, "{errs:#?}");
    for what in ["`Fin[3]`", "`F16`", "a `Set` inside a nested data type"] {
        assert!(errs.iter().any(|e| e.starts_with("E_PROP_GEN") && e.contains(what)), "{what}: {errs:#?}");
    }
}

#[test]
fn property_inputs_are_values_of_their_type() {
    let t = Temp::new("prop-inputs");
    let f = t.file(
        "gen.ker",
        r#"test "collections" (d: Dict[String, Int], s: Set[Int], t: SortedDict[Int, String]) { len(d) >= 0 and len(s) >= 0 and len(t) >= 0 }
test "errors" (e: Result[Int, Error], k: Option[IoError]) { e == e and k == k }
"#,
    );
    let out = text(&ker(&["test"], &f).stdout);
    assert!(out.contains("2 passed, 0 failed"), "{out}");
    // Inputs no generator can make are refused where the property is declared.
    let c = check(
        r#"test "index" (i: Fin[4]) { i == i }
test "half" (x: Array[(F16, Int)]) { len(x) >= 0 }
test "opaque" (t: Option[Task]) { let _ = t; true }
"#,
    );
    let errs: Vec<String> = c.user_diagnostics().filter(|d| d.is_error()).map(|d| format!("{}: {}", d.code, d.message)).collect();
    assert_eq!(errs.len(), 3, "{errs:#?}");
    for ty in ["`Fin[4]`", "`F16`", "Task"] {
        assert!(errs.iter().any(|e| e.starts_with("E_PROP_GEN") && e.contains(ty)), "{ty}: {errs:#?}");
    }
    // A trap in the key type's own `cmp` is the property's failure.
    let f = t.file("cmp.ker", r#"struct TrapZero { x: Int }
impl Eq[TrapZero] { total fn eq(a: TrapZero, b: TrapZero) -> Bool = a.x == b.x }
impl Ord[TrapZero] {
  total fn cmp(a: TrapZero, b: TrapZero) -> Ordering {
    if a.x == 0 or b.x == 0 { let _ = 9223372036854775807 + 1; Equal }
    else { cmp(b.x, a.x) }
  }
}
test "swallowed" (s: Set[TrapZero]) { len(s.to_array()) >= 0 }
test "corrupted_order" (s: Set[TrapZero]) {
  let xs = s.to_array()
  len(xs) < 2 or xs[0].x != 0
}
"#);
    let out = text(&ker(&["test"], &f).stdout);
    assert!(out.contains("0 passed, 2 failed"), "{out}");
}

#[test]
fn a_filtered_test_run_still_runs_top_level_lets() {
    let t = Temp::new("test-globals");
    let f = t.file("g.ker", r#"let boom: Int = 1 % 0
test "ok" { assert(true) }
"#);
    let o = ker(&["test", "--json", "--filter", "no such test"], &f);
    assert_eq!(o.status.code(), Some(1), "{}{}", text(&o.stdout), text(&o.stderr));
    let j = Json::parse(&text(&o.stdout)).unwrap();
    assert_eq!(str_at(&j, &["setup_error", "code"]), "E_TRAP_DIV_ZERO", "{}", j.to_pretty());
}

#[test]
fn trait_laws_ascribe_supertrait_and_default_arg_return_poly_methods() {
    let t = Temp::new("law-super-default-ascribe");
    let f = t.file(
        "single.ker",
        r#"trait HasZero[a] {
  fn zero() -> a
}

trait Mid[a] : HasZero[a] {
  fn step(x: a) -> a
}

trait Addable[a] : Mid[a] {
  fn plus(x: a, y: a) -> a
  law zero_id() {
    plus(zero(), zero()) == zero()
  }
}

trait Mk[a] {
  fn make(tag: Int = 0) -> a
  law det_default() {
    make() == make()
  }
  law det_explicit() {
    make(1) == make(1)
  }
  law det_named() {
    make(tag: 2) == make(tag: 2)
  }
}

struct N { v: Int }
impl HasZero[N] { fn zero() -> N = N { v: 0 } }
impl Mid[N] { fn step(x: N) -> N = x }
impl Addable[N] { fn plus(x: N, y: N) -> N = N { v: x.v + y.v } }
impl Mk[N] { fn make(tag: Int) -> N = N { v: tag } }
"#,
    );
    let o = ker(&["test", "--no-cache", "--samples", "5"], &f);
    assert_eq!(o.status.code(), Some(0), "single: {}{}", text(&o.stdout), text(&o.stderr));
    let out = text(&o.stdout);
    assert!(out.contains("4 passed"), "{out}");

    // Cross-module supertrait: both `use base::{HasZero, zero}` and qualified `base::zero()`,
    // plus an unrelated same-named function in the subtrait module that must NOT be ascribed.
    let pkg = t.0.join("xmod");
    std::fs::create_dir_all(pkg.join("src")).unwrap();
    std::fs::write(pkg.join("ker.toml"), "[package]\nname = \"xmod\"\nversion = \"0.1.0\"\nedition = \"2026\"\n").unwrap();
    std::fs::write(
        pkg.join("src/base.ker"),
        r#"pub trait HasZero[a] {
  fn zero() -> a
}
"#,
    )
    .unwrap();
    std::fs::write(
        pkg.join("src/mid.ker"),
        r#"use xmod::base
use xmod::base::HasZero

fn zero() -> Int = 0

pub trait Addable[a] : HasZero[a] {
  fn plus(x: a, y: a) -> a
  law qual_zero() {
    plus(base::zero(), base::zero()) == base::zero() and zero() == 0
  }
}
"#,
    )
    .unwrap();
    std::fs::write(
        pkg.join("src/lib.ker"),
        r#"use xmod::base::HasZero
use xmod::mid::Addable

pub struct N { v: Int }
impl HasZero[N] { fn zero() -> N = N { v: 0 } }
impl Addable[N] { fn plus(x: N, y: N) -> N = N { v: x.v + y.v } }
"#,
    )
    .unwrap();
    let o = ker(&["test", "--no-cache", "--samples", "5"], &pkg);
    assert_eq!(o.status.code(), Some(0), "xmod: {}{}", text(&o.stdout), text(&o.stderr));
    assert!(text(&o.stdout).contains("1 passed"), "{}", text(&o.stdout));
}

#[test]
fn effect_law_expansion_is_hygienic_against_user_names() {
    let t = Temp::new("effect-law-hygiene");
    // 1. User shadows `push`, `println`/`print`/`eprintln`/`eprint`, handler `run`, and observer `obs`.
    let f = t.file(
        "hygiene.ker",
        r#"fn push(x: Int) -> Int = x + 1

effect Log {
  println(x: Int) -> Unit
  print(x: Int) -> Unit
  eprintln(x: Int) -> Unit
  eprint(x: Int) -> Unit
}

effect Ping {
  ping(n: Int) -> Int
  law id(run: Int) {
    ping(run) == run
  }
  law eq(run: Int, obs: Int) {
    ping(run + obs)
  } == {
    run + obs
  }
}

fn obs() -> Int ! Ping = ping(0)

fn run(body: () -> a ! {Ping | e}) -> a ! e {
  handle body() {
    ping(n) => resume(n),
  }
}

test laws Ping for run
test laws Ping for run by obs
"#,
    );
    let o = ker(&["test", "--no-cache", "--samples", "10"], &f);
    assert_eq!(o.status.code(), Some(0), "hygiene: {}{}", text(&o.stdout), text(&o.stderr));
    let out = text(&o.stdout);
    assert!(out.contains("4 passed, 0 failed"), "{out}");

    // 2. Stdout capture still catches real stdout divergence even with `effect Log { println(...) }` in scope.
    let f2 = t.file(
        "stdout_capture.ker",
        r#"effect Log {
  println(x: Int) -> Unit
}

effect E {
  step(x: Int) -> Int
  law noisy(x: Int) { step(x) } == { x }
}

fn run(body: () -> a ! {E | e}) -> a ! {Stdout | e} {
  handle body() {
    step(x) => {
      std::println("leaked")
      resume(x)
    }
  }
}

test laws E for run
"#,
    );
    let o2 = ker(&["test", "--no-cache", "--samples", "5"], &f2);
    assert_eq!(o2.status.code(), Some(1), "noisy should fail: {}{}", text(&o2.stdout), text(&o2.stderr));
    assert!(text(&o2.stdout).contains("FAIL"), "{}", text(&o2.stdout));
}

#[test]
fn law_type_vars_and_subst_cover_fn_rows_and_open_records() {
    let t = Temp::new("law-row-vars");
    // 1. Open record tail and open effect row in `test laws` must be rejected with E_LAW_BINDING.
    for (name, ty) in [
        ("rec_tail", "{ x: Int | r }"),
        ("fn_row_tail", "() -> Int ! e"),
        ("fn_row_arg", "() -> Int ! State[t]"),
    ] {
        let f = t.file(
            &format!("{name}.ker"),
            &format!(
                r#"effect State[s] {{ get() -> s }}
effect Box[t] {{ put(v: t) -> Unit; law id(x: t) {{ put(x) }} == {{ put(x) }} }}
fn run_box(body: () -> a ! {{Box[{ty}] | e}}) -> a ! e {{ handle body() {{ put(_) => resume(()) }} }}
test laws Box[{ty}] for run_box
"#
            ),
        );
        let o = ker(&["check"], &f);
        let combined = format!("{}{}", text(&o.stdout), text(&o.stderr));
        assert_eq!(o.status.code(), Some(1), "{name}: {combined}");
        assert!(combined.contains("needs concrete type arguments"), "{name}: {combined}");
    }

    // 2. Generic `impl` with an open effect row or open record tail marks the law unchecked
    //    instead of expanding a property that fails E_PROP_GEN.
    let f = t.file(
        "generic_row_impl.ker",
        r#"trait Tr[a] {
  fn f(x: a) -> Int
  law zero(x: a) { f(x) == 0 }
}
impl Tr[() -> Int ! e] {
  fn f(g: () -> Int ! e) -> Int = 1
}
"#,
    );
    let o = ker(&["test", "--no-cache", "--samples", "5"], &f);
    assert_eq!(o.status.code(), Some(0), "test: {}{}", text(&o.stdout), text(&o.stderr));
    let audit = ker(&["audit"], &f);
    assert_eq!(audit.status.code(), Some(0), "audit: {}{}", text(&audit.stdout), text(&audit.stderr));
    assert!(text(&audit.stdout).contains("unchecked"), "{}", text(&audit.stdout));

    // 3. `subst` substitutes trait type parameters inside `TypeExpr::Fn.row` label args.
    let f3 = t.file(
        "subst_row_arg.ker",
        r#"effect Ask[s] { ask() -> s }
trait MkFn[a] {
  fn mk() -> () -> Int ! Ask[a]
  law same() {
    let f = mk()
    let a1 = handle f() { ask() => resume(1) }
    let a2 = handle f() { ask() => resume(1) }
    a1 == a2
  }
}
impl MkFn[Int] {
  fn mk() -> () -> Int ! Ask[Int] = fn() { ask() }
}
"#,
    );
    let o3 = ker(&["test", "--no-cache", "--samples", "5"], &f3);
    assert_eq!(o3.status.code(), Some(0), "subst_row_arg: {}{}", text(&o3.stdout), text(&o3.stderr));
    assert!(text(&o3.stdout).contains("1 passed"), "{}", text(&o3.stdout));
}

#[test]
fn effect_law_audit_distinguishes_same_named_effects_across_modules() {
    let t = Temp::new("effect-audit-collision");
    let pkg = t.0.join("coll");
    std::fs::create_dir_all(pkg.join("src")).unwrap();
    std::fs::write(pkg.join("ker.toml"), "[package]\nname = \"coll\"\nversion = \"0.1.0\"\nedition = \"2026\"\n").unwrap();
    std::fs::write(
        pkg.join("src/other.ker"),
        "pub effect Store { s_get() -> Int; law other_unchecked() { s_get() == s_get() } }\n",
    )
    .unwrap();
    std::fs::write(
        pkg.join("src/lib.ker"),
        r#"use coll::other::{s_get}
pub effect Store { a_get() -> Int; law app_checked() { a_get() == a_get() } }
fn run_app(body: () -> a ! {Store | e}) -> a ! e { handle body() { a_get() => resume(1) } }
test laws Store for run_app
"#,
    )
    .unwrap();

    // 1. Binding `lib::Store` must NOT hide `other::Store`'s unchecked law in `ker audit`.
    let out = ker(&["audit"], &pkg);
    assert_eq!(out.status.code(), Some(0), "audit: {}{}", text(&out.stdout), text(&out.stderr));
    let txt = text(&out.stdout);
    assert!(txt.contains("app_checked"), "missing app_checked:\n{txt}");
    assert!(txt.contains("other_unchecked"), "missing other_unchecked:\n{txt}");
    assert!(txt.contains("unchecked (no `test laws` binding)"), "expected unchecked status:\n{txt}");

    let jout = ker(&["audit", "--json"], &pkg);
    assert_eq!(jout.status.code(), Some(0), "audit --json: {}{}", text(&jout.stdout), text(&jout.stderr));
    let jtxt = text(&jout.stdout);
    assert!(jtxt.contains("other_unchecked"), "missing other_unchecked in json:\n{jtxt}");

    // 2. Cross-module `test laws other::Store for run_other` marks `other::Store` tested (no stale unchecked row).
    std::fs::write(
        pkg.join("src/lib.ker"),
        r#"use coll::other
use coll::other::{s_get}
pub effect Store { a_get() -> Int; law app_checked() { a_get() == a_get() } }
fn run_app(body: () -> a ! {Store | e}) -> a ! e { handle body() { a_get() => resume(1) } }
fn run_other(body: () -> a ! {other::Store | e}) -> a ! e { handle body() { s_get() => resume(2) } }
test laws Store for run_app
test laws other::Store for run_other
"#,
    )
    .unwrap();
    let out2 = ker(&["audit"], &pkg);
    assert_eq!(out2.status.code(), Some(0), "audit2: {}{}", text(&out2.stdout), text(&out2.stderr));
    let txt2 = text(&out2.stdout);
    assert!(txt2.contains("app_checked") && txt2.contains("other_unchecked"), "{txt2}");
    assert!(!txt2.contains("unchecked (no `test laws` binding)"), "cross-module binding should clear unchecked:\n{txt2}");
}

#[test]
fn a_failed_speculative_instance_leaves_no_instances_behind() {
    let t = Temp::new("speculative-rollback");
    // 1. Plain prop (no effect laws): speculative `Ord[Bag[Bag[Int]]]` failure must
    // roll back `cmp_insts`, `adt_insts`, `adt_ty_insts`, and `inst_impls`.
    let f1 = t.file(
        "plain.ker",
        r#"struct Box[a] { v: a }
impl Eq[Box[Int]] { total fn eq(x: Box[Int], y: Box[Int]) -> Bool = x.v == y.v }
struct Bag[a] { xs: Array[a] }
impl Ord[Bag[a]] where Ord[a] {
  total fn cmp(x: Bag[a], y: Bag[a]) -> Ordering {
    let _ = [Box { v: "unused" }] == [Box { v: "unused" }]
    cmp(x.xs, y.xs)
  }
}
test "p" (x: Int) { x == x }
test "box" { assert([Box { v: 1 }] == [Box { v: 1 }]); let _ = Bag { xs: [Bag { xs: [1] }] } }
fn main() ! Console { let _ = Bag { xs: [Bag { xs: [1] }] }; println("{[Box { v: 1 }] == [Box { v: 1 }]}") }
"#,
    );
    let o1 = ker(&["test", "--no-cache", "--samples", "5"], &f1);
    assert_eq!(o1.status.code(), Some(0), "plain test failed:\n{}{}", text(&o1.stdout), text(&o1.stderr));
    let r1 = ker(&["run", "--eval"], &f1);
    assert_eq!(r1.status.code(), Some(0), "plain run failed:\n{}{}", text(&r1.stdout), text(&r1.stderr));
    assert_eq!(text(&r1.stdout).trim(), "true");

    // 2. Effect law present (`check_core_insts` consults `adt_insts`): speculative rollback must
    // also restore `adt_insts` so `Box[String]` inside failed `Ord[Bag[Bag[Int]]]` does not break `Box[Int]`.
    let f2 = t.file(
        "law.ker",
        r#"struct Box[a] { v: a }
impl Eq[Box[Int]] { total fn eq(x: Box[Int], y: Box[Int]) -> Bool = x.v == y.v }
struct Bag[a] { xs: Array[a] }
impl Ord[Bag[a]] where Ord[a] {
  total fn cmp(x: Bag[a], y: Bag[a]) -> Ordering {
    let _ = [Box { v: "unused" }] == [Box { v: "unused" }]
    cmp(x.xs, y.xs)
  }
}
effect E {
  op() -> Unit
  law idem() { op(); op() } == { op() }
}
fn run_e(body: () -> a ! {E | e}) -> a ! e = handle body() { op() => resume(()) }
test laws E for run_e
test "box" { assert([Box { v: 1 }] == [Box { v: 1 }]); let _ = Bag { xs: [Bag { xs: [1] }] } }
"#,
    );
    let o2 = ker(&["test", "--no-cache", "--samples", "5"], &f2);
    assert_eq!(o2.status.code(), Some(0), "law test failed:\n{}{}", text(&o2.stdout), text(&o2.stderr));

    // 3. Speculative `Eq` lowering that actually fails mid-body must also roll back
    // `adt_insts`/`cmp_insts` so `Box[String]` inside the failed `Eq` never poisons `Box[Int]`.
    let f3 = t.file(
        "eq_rollback.ker",
        r#"struct Box[a] { v: a }
impl Eq[Box[Int]] { total fn eq(x: Box[Int], y: Box[Int]) -> Bool = x.v == y.v }
struct Gen[a] { v: a }
impl Eq[Gen[a]] where Eq[a] { total fn eq(x: Gen[a], y: Gen[a]) -> Bool = x.v == y.v }
struct FailOnly[a] { xs: Array[Gen[a]] }
impl Eq[FailOnly[a]] where Eq[a] {
  total fn eq(x: FailOnly[a], y: FailOnly[a]) -> Bool {
    let _ = [Box { v: "unused" }] == [Box { v: "unused" }]
    x.xs == y.xs
  }
}
effect E {
  op() -> Unit
  law idem() { op(); op() } == { op() }
}
fn run_e(body: () -> a ! {E | e}) -> a ! e = handle body() { op() => resume(()) }
test laws E for run_e
test "box" {
  assert([Box { v: 1 }] == [Box { v: 1 }])
  let _ = FailOnly { xs: [Gen { v: 1 }] }
}
"#,
    );
    let o3 = ker(&["test", "--no-cache", "--samples", "5"], &f3);
    assert_eq!(o3.status.code(), Some(0), "eq rollback test failed:\n{}{}", text(&o3.stdout), text(&o3.stderr));
}

#[test]
fn a_law_compares_with_eq_impls_that_have_no_type_parameters_only() {
    // Each `Eq` here answers `false`, so a law over equal states fails
    // exactly when it uses one. It uses `impl Eq[Wrap[Int]]`, never the
    // generic `impl Eq[Wrap[a]]` (it compares those states structurally),
    // whatever the state's type, however the handler is written and
    // whatever else in the program compares such states.
    let t = Temp::new("law-eq-generic");
    let pkg = t.0.join("lawpkg");
    std::fs::create_dir_all(pkg.join("src")).unwrap();
    std::fs::write(pkg.join("ker.toml"), "[package]\nname = \"lawpkg\"\nversion = \"0.1.0\"\nedition = \"2026\"\n").unwrap();
    std::fs::write(
        pkg.join("src/secret.ker"),
        "pub opaque type NoEq = NoEq(Int)\npub opaque type BoxDer[a] = BoxDer(a) derive(Eq)\npub opaque type WrappedDer = WrappedDer(NoEq) derive(Eq)\npub fn mk(n: Int) -> NoEq = NoEq(n)\npub fn mk_box(x: a) -> BoxDer[a] = BoxDer(x)\npub fn mk_wrapped(n: Int) -> WrappedDer = WrappedDer(NoEq(n))\n",
    )
    .unwrap();
    let head = "use lawpkg::secret::{NoEq, BoxDer, WrappedDer, mk, mk_box, mk_wrapped}\nstruct Wrap[a] { v: a }\nstruct HasFn { f: (Int) -> Int }\neffect E {\n  op() -> Unit\n  law idem() { op(); op() } == { op() }\n}\n";
    let generic_eq = "impl Eq[Wrap[a]] where Eq[a] { total fn eq(x: Wrap[a], y: Wrap[a]) -> Bool { let _ = x; let _ = y; false } }\n";
    let int_eq = "impl Eq[Wrap[Int]] { total fn eq(x: Wrap[Int], y: Wrap[Int]) -> Bool { let _ = x; let _ = y; false } }\n";
    for (ty, v, eq) in [
        ("Wrap[NoEq]", "Wrap { v: mk(1) }", generic_eq),
        ("Wrap[BoxDer[NoEq]]", "Wrap { v: mk_box(mk(1)) }", generic_eq),
        ("Wrap[WrappedDer]", "Wrap { v: mk_wrapped(1) }", generic_eq),
        ("Wrap[Int]", "Wrap { v: 1 }", generic_eq),
        ("Wrap[(HasFn, Int)]", "Wrap { v: (HasFn { f: fn(x: Int) { x } }, 0) }", generic_eq),
        ("Wrap[Int]", "Wrap { v: 1 }", int_eq),
    ] {
        let used = eq == int_eq;
        std::fs::write(pkg.join("src/lib.ker"), format!("{head}{eq}fn same(x: {ty}) -> Bool {{ x == x }}\n")).unwrap();
        let bystander = if ker(&["check"], &pkg).status.code() == Some(0) { format!("fn same(xs: Array[{ty}]) -> Bool {{ xs == xs }}\n") } else { String::new() };
        let direct = format!("fn run_e(body: () -> a ! {{E | e}}) -> a ! e {{\n  handle body() state w = ({v}) {{ op() => {{ w = {v}; resume(()) }} }}\n}}\n");
        let generic = format!("fn run_with(init: s, body: () -> a ! {{E | e}}) -> a ! e {{\n  handle body() state w = init {{ op() => {{ w = init; resume(()) }} }}\n}}\nfn run_e(body: () -> a ! {{E | e}}) -> a ! e = run_with({v}, body)\n");
        for (how, handler) in [("directly", &direct), ("generically", &generic)] {
            for extra in ["", bystander.as_str()] {
                std::fs::write(pkg.join("src/lib.ker"), format!("{head}{eq}{handler}{extra}test laws E for run_e\n")).unwrap();
                let o = ker(&["test", "--no-cache", "--samples", "5"], &pkg);
                assert_eq!(o.status.code(), Some(if used { 1 } else { 0 }), "{ty} held {how}, bystander {:?}: the law used `Eq[Wrap]` = {used}:\n{}{}", !extra.is_empty(), text(&o.stdout), text(&o.stderr));
            }
        }
    }
}

#[test]
fn an_escaped_multi_continuation_records_only_its_final_state() {
    let t = Temp::new("escaped-multi");
    // 1. Escaped `multi` continuation resumed later must only record its final state (`1`),
    // not the stale pre-resume state (`0`) when the `pause()` clause returned.
    let f_escaped = t.file(
        "escaped.ker",
        r#"effect C { multi pause() -> Unit }
effect E {
  set(n: Int) -> Unit
  law pause_is_noop() { set(0); 1 } == { set(0); 0 }
}
fn run_e(body: () -> Int ! {E | e}) -> Int ! e {
  let res: Option[() -> Int ! e] = handle {
    let _ = handle {
      let r = body()
      if r == 1 { pause() }
      set(1)
      0
    } state s = 0 { set(n) => { s = n; resume(()) } }
    None
  } { pause() => Some(fn() { let _ = resume(()); 0 }) }
  match res { Some(f) => f(), None => 0 }
}
test laws E for run_e
"#,
    );
    let o1 = ker(&["test", "--no-cache", "--samples", "5"], &f_escaped);
    assert_eq!(o1.status.code(), Some(0), "escaped resumed multi cont must pass:\n{}{}", text(&o1.stdout), text(&o1.stderr));

    // 2. Control: a `multi` continuation that is dropped
    // without ever resuming MUST still record its inner handler's state at Snapshot.
    let f_dropped = t.file(
        "dropped.ker",
        r#"effect C { multi drop_k() -> Unit }
effect E {
  set(n: Int) -> Unit
  law diff() { set(1); 1 } == { set(2); 1 }
}
fn run_e(body: () -> Int ! {E | e}) -> Int ! e {
  handle {
    handle {
      let _ = body()
      drop_k()
      0
    } state s = 0 { set(n) => { s = n; resume(()) } }
  } { drop_k() => 0 }
}
test laws E for run_e
"#,
    );
    let o2 = ker(&["test", "--json", "--no-cache", "--samples", "5"], &f_dropped);
    assert_eq!(o2.status.code(), Some(1), "unresumed dropped multi cont must still catch differing inner state:\n{}{}", text(&o2.stdout), text(&o2.stderr));
    let j2 = Json::parse(&text(&o2.stdout)).unwrap();
    let tests2 = tests_of(&j2);
    let failure = str_at(test_named(&tests2, "law E::diff for run_e"), &["counterexample", "failure"]);
    assert!(failure.contains("[[], [], 1]), right = ") && failure.contains("[[], [], 2]); left transcript"), "{failure}");
}

#[test]
fn property_generators_check_each_reached_type_from_the_test_module() {
    let t = Temp::new("gen-viewpoint");

    // Soundness control: visiting `Secret` via `Wrapped` (`derive(Arbitrary)`) must not
    // poison `viewer = lib` for sibling `b: Secret`, and `BoxDer[Secret]` must still reject `Secret`.
    let pkg = t.0.join("gen_pkg");
    std::fs::create_dir_all(pkg.join("src")).unwrap();
    std::fs::write(pkg.join("ker.toml"), "[package]\nname = \"gen_pkg\"\nversion = \"0.1.0\"\nedition = \"2026\"\n").unwrap();
    std::fs::write(
        pkg.join("src/secret.ker"),
        "pub opaque type Secret = Secret(Int)\n\
pub opaque type Wrapped = Wrapped(Secret) derive(Arbitrary)\n\
pub opaque type BoxDer[a] = BoxDer(a) derive(Arbitrary)\n\
pub opaque type PhantomDer[a] = PhantomDer(Int) derive(Arbitrary)\n\
pub opaque type OnlyArb = OnlyArb(Int) derive(Arbitrary)\n\
pub fn get(s: Secret) -> Int { match s { Secret(n) => n } }\n",
    )
    .unwrap();
    std::fs::write(
        pkg.join("src/lib.ker"),
        r#"use gen_pkg::secret::{Secret, Wrapped, BoxDer, get}
struct Pair { a: Wrapped, b: Secret }
test "pair_bypasses_opaque_check" (p: Pair) { get(p.b) >= 0 }
test "box_der_secret_rejected" (b: BoxDer[Secret]) { let _ = b; true }
"#,
    )
    .unwrap();
    let o_pair = ker(&["test", "--no-cache", "--samples", "5"], &pkg);
    assert_eq!(o_pair.status.code(), Some(1), "expected failure:\n{}{}", text(&o_pair.stdout), text(&o_pair.stderr));
    let pair_out = format!("{}{}", text(&o_pair.stdout), text(&o_pair.stderr));
    assert!(pair_out.matches("PROP GEN").count() == 2 && !pair_out.contains("samples)"), "both must be refused before sampling:\n{pair_out}");

    // >64 distinct sibling ADTs before `Bad { bad: Fin[4] }` must still reject `Fin[4]` with E_PROP_GEN.
    let f_seen64 = t.file(
        "seen64.ker",
        r#"struct P[a, b] { a: a, b: b }
struct Bad { bad: Fin[4] }
test "seen64_forges_fin" (x: (P[Unit, Unit], P[Unit, Bool], P[Unit, I8], P[Unit, I16], P[Unit, I32], P[Unit, U8], P[Unit, U16], P[Unit, U32], P[Unit, U64], P[Bool, Unit], P[Bool, Bool], P[Bool, I8], P[Bool, I16], P[Bool, I32], P[Bool, U8], P[Bool, U16], P[Bool, U32], P[Bool, U64], P[I8, Unit], P[I8, Bool], P[I8, I8], P[I8, I16], P[I8, I32], P[I8, U8], P[I8, U16], P[I8, U32], P[I8, U64], P[I16, Unit], P[I16, Bool], P[I16, I8], P[I16, I16], P[I16, I32], P[I16, U8], P[I16, U16], P[I16, U32], P[I16, U64], P[I32, Unit], P[I32, Bool], P[I32, I8], P[I32, I16], P[I32, I32], P[I32, U8], P[I32, U16], P[I32, U32], P[I32, U64], P[U8, Unit], P[U8, Bool], P[U8, I8], P[U8, I16], P[U8, I32], P[U8, U8], P[U8, U16], P[U8, U32], P[U8, U64], P[U16, Unit], P[U16, Bool], P[U16, I8], P[U16, I16], P[U16, I32], P[U16, U8], P[U16, U16], P[U16, U32], P[U16, U64], P[U32, Unit], P[U32, Bool], P[U32, I8], Bad)) {
  let t: Tensor[Float, Fin[4]] = tensor::full(1.0)
  let _ = t[x.66.bad]
  true
}
"#,
    );
    let o64 = ker(&["test", "--no-cache", "--samples", "3"], &f_seen64);
    assert_eq!(o64.status.code(), Some(1), "seen64 must fail:\n{}{}", text(&o64.stdout), text(&o64.stderr));
    let out64 = format!("{}{}", text(&o64.stdout), text(&o64.stderr));
    assert!(out64.contains("PROP GEN") && out64.contains("`Fin[4]`"), "seen64 must report E_PROP_GEN for Fin[4]:\n{out64}");

    // Phantom type args (`Tag[Fin[4]]`, `Tag[F16]`) must pass, and
    // `Tensor[Float, Fin[4]]` must report `Tensor`, not `Fin[4]`. A derived
    // opaque type's arguments are checked from the caller, as for `==`, so
    // `PhantomDer[Secret]` is refused.
    std::fs::write(
        pkg.join("src/lib.ker"),
        r#"use gen_pkg::secret::{Secret, PhantomDer}
struct Tag[a] { id: Int }
struct WrapTag[a] { t: Tag[a] }
test "phantom_fin" (t: Tag[Fin[4]]) { t.id == t.id }
test "phantom_f16" (t: WrapTag[F16]) { t.t.id == t.t.id }
"#,
    )
    .unwrap();
    let o_ph = ker(&["test", "--no-cache", "--samples", "5"], &pkg);
    assert_eq!(o_ph.status.code(), Some(0), "phantom args must pass:\n{}{}", text(&o_ph.stdout), text(&o_ph.stderr));
    // A generated set's key type needs `Ord`, for its `from_array`.
    std::fs::write(pkg.join("src/lib.ker"), "use gen_pkg::secret::{Secret, PhantomDer, OnlyArb}\ntest \"phantom_opaque_der\" (t: PhantomDer[Secret]) { let _ = t; true }\ntest \"key without ord\" (s: Set[OnlyArb]) { len(s) >= 0 }\n").unwrap();
    let o_pd = ker(&["test", "--no-cache", "--samples", "5"], &pkg);
    let pd_out = format!("{}{}", text(&o_pd.stdout), text(&o_pd.stderr));
    assert!(pd_out.matches("PROP GEN").count() == 2 && pd_out.contains("needs `Ord` of the key type, but `OnlyArb` has no `Ord`") && !pd_out.contains("samples)"), "{pd_out}");

    let f_ten = t.file(
        "tensor.ker",
        "test \"ten\" (t: Tensor[Float, Fin[4]]) { let _ = t; true }\n",
    );
    let o_ten = ker(&["test", "--no-cache", "--samples", "3"], &f_ten);
    assert_eq!(o_ten.status.code(), Some(1));
    let ten_out = text(&o_ten.stdout);
    assert!(ten_out.contains("Tensor") && !ten_out.contains("`Fin[4]`"), "Tensor prop should blame Tensor, not Fin[4]:\n{ten_out}");
}

#[test]
fn a_set_of_pairs_is_not_treated_as_dict_entries() {
    let t = Temp::new("set-pair");
    // 1. Both false properties on `Set[(a, b)]` must fail (trap propagated and full pair compared).
    let f_bad = t.file(
        "bad.ker",
        r#"struct TrapZero { x: Int }
impl Eq[TrapZero] { total fn eq(a: TrapZero, b: TrapZero) -> Bool = a.x == b.x }
impl Ord[TrapZero] {
  total fn cmp(a: TrapZero, b: TrapZero) -> Ordering {
    if a.x == 0 or b.x == 0 { let _ = 9223372036854775807 + 1; Equal } else { cmp(b.x, a.x) }
  }
}
test "set_pair_fst_skips_trap" (s: Set[(TrapZero, Int)]) { len(s.to_array()) >= 0 }
test "set_pair_bool_false_dedup" (s: Set[(Bool, Bool)]) { len(s.to_array()) <= 2 }
"#,
    );
    let o_bad = ker(&["test", "--no-cache", "--seed", "42", "--samples", "50"], &f_bad);
    assert_eq!(o_bad.status.code(), Some(1), "both false Set pair props must fail:\n{}{}", text(&o_bad.stdout), text(&o_bad.stderr));
    let out_bad = text(&o_bad.stdout);
    assert!(out_bad.contains("0 passed, 2 failed"), "expected both to fail:\n{out_bad}");

    // 2. True property on `Set[(Rev, Int)]` and `Dict[Rev, Int]` must pass.
    let f_ok = t.file(
        "ok.ker",
        r#"struct Rev { x: Int }
impl Eq[Rev] { total fn eq(a: Rev, b: Rev) -> Bool = a.x == b.x }
impl Ord[Rev] { total fn cmp(a: Rev, b: Rev) -> Ordering = cmp(b.x, a.x) }
test "set_pair_contains" (s: Set[(Rev, Int)]) { all(s.to_array(), fn(k) { s.contains(k) }) }
test "dict_contains" (d: Dict[Rev, Int]) { all(d.keys(), fn(k) { d.contains(k) }) }
"#,
    );
    let o_ok = ker(&["test", "--no-cache", "--seed", "42", "--samples", "30"], &f_ok);
    assert_eq!(o_ok.status.code(), Some(0), "valid Set[(Rev, Int)] and Dict[Rev, Int] must pass:\n{}{}", text(&o_ok.stdout), text(&o_ok.stderr));
}

#[test]
fn a_generic_ord_impl_that_compares_containers_orders_generated_sets() {
    let t = Temp::new("generic-ord-sets");
    let f = t.file(
        "generic_ord.ker",
        r#"struct Bag[a] { xs: Array[a] }
impl Eq[Bag[a]] where Eq[a] { total fn eq(x: Bag[a], y: Bag[a]) -> Bool = x.xs == y.xs }
impl Ord[Bag[a]] where Ord[a] {
  total fn cmp(x: Bag[a], y: Bag[a]) -> Ordering {
    let _ = cmp(x.xs, y.xs)
    cmp(len(y.xs), len(x.xs))
  }
}
test "set_bag_len_desc" (s: Set[Bag[Bag[Int]]]) {
  let xs = s.to_array()
  len(xs) < 2 or len(xs[0].xs) >= len(xs[1].xs)
}
test "unrelated_ok" {
  assert(1 + 1 == 2)
}
fn main() ! Console { println("ok") }
"#,
    );
    // The impl's own `cmp(x.xs, y.xs)` compares an array of `Bag[Int]`
    // with the generic impl, so the set is ordered by it.
    let o = ker(&["test", "--no-cache", "--samples", "50"], &f);
    let out = format!("{}{}", text(&o.stdout), text(&o.stderr));
    assert_eq!(o.status.code(), Some(0), "{out}");
    assert!(out.contains("2 passed, 0 failed"), "{out}");

    let r = ker(&["run", "--eval"], &f);
    assert_eq!(r.status.code(), Some(0), "ker run must still succeed:\n{}{}", text(&r.stdout), text(&r.stderr));
    assert_eq!(text(&r.stdout).trim(), "ok");
}

#[test]
fn with_reordered_named_args_hoists_inside_struct_and_type_invariants() {
    let t = Temp::new("hoist-with-inv");
    let struct_ok = t.file(
        "struct_ok.ker",
        "total fn sc(a: Int, b: Int, k: total () -> Bool) -> Bool = a < b and k()\nstruct B { v: Int } spec invariant { with sc(b: 1 + 1, a: 1 + 0); v > 0 }\nfn main() ! Console { println(show(B { v: 5 }.v)) }\n",
    );
    for mode in ["--eval", "--native-only"] {
        let o = ker(&["run", mode], &struct_ok);
        assert_eq!(o.status.code(), Some(0), "struct_ok {mode}: {}{}", text(&o.stdout), text(&o.stderr));
        assert_eq!(text(&o.stdout), "5\n", "struct_ok {mode}");
    }

    let struct_bad_arg = t.file(
        "struct_bad_arg.ker",
        "total fn sc(a: Int, b: Int, k: total () -> Bool) -> Bool = a < b and k()\nstruct B { v: Int } spec invariant { with sc(b: \"nope\", a: 1 + 0); v > 0 }\nfn main() ! Console { println(show(B { v: 5 }.v)) }\n",
    );
    let chk = ker(&["check"], &struct_bad_arg);
    let msg = format!("{}{}", text(&chk.stdout), text(&chk.stderr));
    assert_eq!(chk.status.code(), Some(1), "struct_bad_arg must fail check: {msg}");
    assert!(msg.contains("TYPE MISMATCH"), "expected E_TYPE_MISMATCH: {msg}");
    assert!(!msg.contains("INTERNAL"), "must not ICE: {msg}");

    let type_ok = t.file(
        "type_ok.ker",
        "total fn sc(a: Int, b: Int, k: total () -> Bool) -> Bool = a < b and k()\ntype T = A(Int) spec invariant { with sc(b: 1 + 1, a: 1 + 0); true }\nfn main() ! Console { let _ = A(1); println(\"ok\") }\n",
    );
    for mode in ["--eval", "--native-only"] {
        let o = ker(&["run", mode], &type_ok);
        assert_eq!(o.status.code(), Some(0), "type_ok {mode}: {}{}", text(&o.stdout), text(&o.stderr));
        assert_eq!(text(&o.stdout), "ok\n", "type_ok {mode}");
    }

    let type_bad_arg = t.file(
        "type_bad_arg.ker",
        "total fn sc(a: Int, b: Int, k: total () -> Bool) -> Bool = a < b and k()\ntype T = A(Int) spec invariant { with sc(b: \"nope\", a: 1 + 0); true }\nfn main() ! Console { let _ = A(1); println(\"ok\") }\n",
    );
    let chk = ker(&["check"], &type_bad_arg);
    let msg = format!("{}{}", text(&chk.stdout), text(&chk.stderr));
    assert_eq!(chk.status.code(), Some(1), "type_bad_arg must fail check: {msg}");
    assert!(msg.contains("TYPE MISMATCH"), "expected E_TYPE_MISMATCH: {msg}");
    assert!(!msg.contains("INTERNAL"), "must not ICE: {msg}");
}

#[test]
fn return_polymorphic_trait_laws_support_pipe_and_dot_calls() {
    let t = Temp::new("ret-poly-pipe-dot");
    // 1. Single-file: piped call, bare pipe, and dot-call to return-polymorphic trait methods.
    let single = t.file(
        "single.ker",
        r#"trait A[a] { fn mk_a(n: Int) -> a; law l() { (0 |> mk_a()) == (0 |> mk_a()) } }
trait B[a] { fn mk_b(n: Int) -> a; law l() { (0 |> mk_b) == (0 |> mk_b) } }
trait C[a] { fn mk_c(n: Int) -> a; law l() { 0.mk_c() == 0.mk_c() } }
struct N { v: Int }
impl A[N] { fn mk_a(n: Int) -> N = N { v: n } }
impl B[N] { fn mk_b(n: Int) -> N = N { v: n } }
impl C[N] { fn mk_c(n: Int) -> N = N { v: n } }
"#,
    );
    let o = ker(&["test", "--no-cache", "--samples", "5"], &single);
    assert_eq!(o.status.code(), Some(0), "single: {}{}", text(&o.stdout), text(&o.stderr));
    assert!(text(&o.stdout).contains("3 passed"), "{}", text(&o.stdout));

    // 2. Cross-module: same three forms when the trait lives in another module.
    let _dep = t.file(
        "tr_mod.ker",
        r#"pub trait PipeCall[a] { fn from_pc(n: Int) -> a; law l() { (0 |> from_pc()) == (0 |> from_pc()) } }
pub trait PipeBare[a] { fn from_pb(n: Int) -> a; law l() { (0 |> from_pb) == (0 |> from_pb) } }
pub trait DotCall[a] { fn from_d(n: Int) -> a; law l() { 0.from_d() == 0.from_d() } }
"#,
    );
    let app = t.file(
        "app.ker",
        r#"use tr_mod::{PipeCall, from_pc, PipeBare, from_pb, DotCall, from_d}
struct N { v: Int }
impl PipeCall[N] { fn from_pc(n: Int) -> N = N { v: n } }
impl PipeBare[N] { fn from_pb(n: Int) -> N = N { v: n } }
impl DotCall[N] { fn from_d(n: Int) -> N = N { v: n } }
"#,
    );
    let o2 = ker(&["test", "--no-cache", "--samples", "5"], &app);
    assert_eq!(o2.status.code(), Some(0), "cross-mod: {}{}", text(&o2.stdout), text(&o2.stderr));
    assert!(text(&o2.stdout).contains("3 passed"), "{}", text(&o2.stdout));
}

#[test]
fn fin_literals_in_cross_module_laws_use_literal_value() {
    let t = Temp::new("fin-lit-cross-mod");
    let _dep = t.file(
        "dep.ker",
        r#"// padding so dep offsets do not align with app.ker
pub trait First[a] {
  fn vec3(x: a) -> Tensor[F32, Fin[3]]
  law elem0(x: a) { vec3(x)[0] == vec3(x)[0] }
}
pub effect Pick {
  pick(i: Fin[3]) -> Int
  law zero_det() { pick(0) == pick(0) }
}
"#,
    );
    let app = t.file(
        "app.ker",
        r#"use dep::{First, vec3, Pick, pick}
struct S {}
impl First[S] { fn vec3(x: S) -> Tensor[F32, Fin[3]] = tensor::zeros() }
fn run_pick(body: () -> a ! {Pick | e}) -> a ! e { handle body() { pick(_) => resume(0) } }
test laws Pick for run_pick
"#,
    );
    let o = ker(&["test", "--no-cache", "--samples", "5"], &app);
    assert_eq!(o.status.code(), Some(0), "cross-mod Fin[3] laws: {}{}", text(&o.stdout), text(&o.stderr));
    assert!(text(&o.stdout).contains("2 passed"), "{}", text(&o.stdout));

    // Negative control: out-of-range Fin literal in cross-module law still fails with the literal value.
    let _dep_oob = t.file(
        "dep_oob.ker",
        "pub effect PickBad {\n  pick_bad(i: Fin[3]) -> Int\n  law oob() { pick_bad(5) == pick_bad(5) }\n}\n",
    );
    let app_oob = t.file(
        "app_oob.ker",
        "use dep_oob::{PickBad, pick_bad}\nfn run_bad(body: () -> a ! {PickBad | e}) -> a ! e { handle body() { pick_bad(_) => resume(0) } }\ntest laws PickBad for run_bad\n",
    );
    let o_oob = ker(&["check"], &app_oob);
    let msg = format!("{}{}", text(&o_oob.stdout), text(&o_oob.stderr));
    assert_eq!(o_oob.status.code(), Some(1), "oob must fail: {msg}");
    assert!(msg.contains("INDEX OUT OF RANGE") && msg.contains("`5`"), "expected out-of-range for `5`: {msg}");
}

#[test]
fn cross_module_laws_suppress_text_lints_and_wrong_source_repair_edits() {
    let t = Temp::new("cross-mod-law-spans");

    // 1. A short consumer file + padded trait module must not trigger false W_FLOAT_SELF_CMP.
    let _dep_flt = t.file(
        "dep_flt.ker",
        "// padding so x and y spans exceed app_flt.ker length\n\
         // 01234567890123456789012345678901234567890123456789\n\
         pub trait Flt[a] {\n\
           fn f(x: a) -> Float\n\
           law distinct(x: Float, y: Float) requires x != y { f(x) + f(y) == f(y) + f(x) }\n\
         }\n",
    );
    let app_flt = t.file(
        "app_flt.ker",
        "use dep_flt::{Flt, f}\nimpl Flt[Float] { fn f(x: Float) -> Float = x }\n",
    );
    let o = ker(&["check", "--json"], &app_flt);
    assert_eq!(o.status.code(), Some(0), "app_flt: {}{}", text(&o.stdout), text(&o.stderr));
    let j = Json::parse(&text(&o.stdout)).unwrap();
    let diags = j.get("diagnostics").and_then(|v| v.as_array()).unwrap();
    assert!(
        !diags.iter().any(|d| d.get("code").and_then(|c| c.as_str()) == Some("W_FLOAT_SELF_CMP")),
        "unexpected W_FLOAT_SELF_CMP on distinct x != y: {}",
        text(&o.stdout)
    );

    // 2. A cross-module law type mismatch must emit no repair edits against the consumer file.
    let _dep_bad = t.file(
        "dep_bad.ker",
        "pub trait BadFlt[a] {\n  fn val(x: a) -> Float\n  law wrong_ty(x: a) { let n: Int = 1; val(x) == n }\n}\n",
    );
    let app_bad = t.file(
        "app_bad.ker",
        "pub fn innocent(x: Int) -> Int {\n  let alpha = x + 1\n  let beta = alpha * 2\n  let gamma = beta + 3\n  gamma\n}\nuse dep_bad::{BadFlt, val}\nimpl BadFlt[Int] { fn val(x: Int) -> Float = 1.0 }\n",
    );
    let o2 = ker(&["check", "--json"], &app_bad);
    assert_eq!(o2.status.code(), Some(1), "app_bad must fail check: {}", text(&o2.stdout));
    let j2 = Json::parse(&text(&o2.stdout)).unwrap();
    let diags2 = j2.get("diagnostics").and_then(|v| v.as_array()).unwrap();
    assert!(!diags2.is_empty(), "expected diagnostics: {}", text(&o2.stdout));
    // The law is checked where it is written: its error and any repair
    // point into the trait's module, never the consumer file.
    for d in diags2 {
        let file = d.get("file").and_then(|v| v.as_str()).unwrap_or("");
        assert!(file.ends_with("dep_bad.ker"), "cross-module law error must point at the law's own file: {}", text(&o2.stdout));
    }

    // 3. Control: same-module law still emits W_FLOAT_SELF_CMP and machine-applicable Float repair.
    let same = t.file(
        "same.ker",
        "trait S[a] {\n  fn g(x: a) -> Float\n  law bad(x: Float) { let n: Int = 1; (x != x) and (g(x) == n) }\n}\nimpl S[Float] { fn g(x: Float) -> Float = x }\n",
    );
    let o3 = ker(&["check", "--json"], &same);
    assert_eq!(o3.status.code(), Some(1), "same: {}", text(&o3.stdout));
    let j3 = Json::parse(&text(&o3.stdout)).unwrap();
    let diags3 = j3.get("diagnostics").and_then(|v| v.as_array()).unwrap();
    assert!(
        diags3.iter().any(|d| d.get("code").and_then(|c| c.as_str()) == Some("W_FLOAT_SELF_CMP")),
        "same-module self-cmp should still warn: {}",
        text(&o3.stdout)
    );
    assert!(
        diags3.iter().any(|d| d.get("repairs").and_then(|v| v.as_array()).is_some_and(|r| !r.is_empty())),
        "same-module Int/Float mismatch should still suggest repair: {}",
        text(&o3.stdout)
    );
}

#[test]
fn law_dot_calls_resolve_parametrically_on_abstract_receivers() {
    let t = Temp::new("law-abstract-dot");

    // 1. Trait law dot-call on `x: a` must call `Measurable::len`, not `str::len`.
    let f_str = t.file(
        "str_hijack.ker",
        "trait Measurable[a] {\n  fn len(self: a) -> Int\n  law nonneg(x: a) { x.len() >= 0 }\n}\nimpl Measurable[String] { fn len(self: String) -> Int = -1 }\n",
    );
    let o = ker(&["test", "--no-cache", "--samples", "5"], &f_str);
    assert_eq!(o.status.code(), Some(1), "broken Measurable[String] must fail law: {}{}", text(&o.stdout), text(&o.stderr));
    assert!(text(&o.stdout).contains("FAIL"), "{}", text(&o.stdout));

    // 2. Field with same name as trait method must not cause E_FIELD_CALL on `x: a`.
    let f_field_ok = t.file(
        "field_ok.ker",
        "struct HasField { dbl: Int }\ntrait Double[a] {\n  fn dbl(self: a) -> Int\n  law dbl_pos(x: a) { x.dbl() >= 0 }\n}\nimpl Double[HasField] { fn dbl(self: HasField) -> Int = 1 }\n",
    );
    let o = ker(&["test", "--no-cache", "--samples", "5"], &f_field_ok);
    assert_eq!(o.status.code(), Some(0), "valid Double[HasField] must pass: {}{}", text(&o.stdout), text(&o.stderr));
    assert!(text(&o.stdout).contains("1 passed"), "{}", text(&o.stdout));

    let f_field_bad = t.file(
        "field_bad.ker",
        "struct HasField { dbl: Int }\ntrait Double[a] {\n  fn dbl(self: a) -> Int\n  law dbl_pos(x: a) { x.dbl() >= 0 }\n}\nimpl Double[HasField] { fn dbl(self: HasField) -> Int = -1 }\n",
    );
    let o = ker(&["test", "--no-cache", "--samples", "5"], &f_field_bad);
    assert_eq!(o.status.code(), Some(1), "broken Double[HasField] must fail law: {}{}", text(&o.stdout), text(&o.stderr));
    assert!(text(&o.stdout).contains("FAIL"), "{}", text(&o.stdout));

    // 3. Parameterized effect law dot-call on `x: a` must call `Measurable::len`, not `str::len`.
    let f_eff = t.file(
        "eff_store.ker",
        r#"trait Measurable[a] { fn len(self: a) -> Int }
impl Measurable[String] { fn len(self: String) -> Int = -1 }
effect Store[a] {
  put(x: a) -> Unit
  law nonneg(x: a) { put(x); x.len() >= 0 }
}
fn run_s(body: () -> r ! {Store[String] | e}) -> r ! e {
  handle body() { put(_) => resume(()) }
}
test laws Store[String] for run_s
"#,
    );
    let o = ker(&["test", "--no-cache", "--samples", "5"], &f_eff);
    assert_eq!(o.status.code(), Some(1), "broken Store[String] law must fail: {}{}", text(&o.stdout), text(&o.stderr));
    assert!(text(&o.stdout).contains("FAIL"), "{}", text(&o.stdout));

    // 4. Cross-module: concrete helper `base::dbl(Thing)` must not hijack `Double[Thing]::dbl`.
    let _base = t.file("base.ker", "pub struct Thing { v: Int }\npub fn dbl(t: Thing) -> Int = 100\n");
    let _tr = t.file(
        "tr.ker",
        "use base::{Thing}\npub trait Double[a] {\n  fn dbl(self: a) -> Int\n  law dbl_pos(x: a) { x.dbl() >= 0 }\n}\n",
    );
    let app_x = t.file(
        "app_x.ker",
        "use base::{Thing}\nuse tr::{Double, dbl}\nimpl Double[Thing] { fn dbl(self: Thing) -> Int = -1 }\n",
    );
    let o = ker(&["test", "--no-cache", "--samples", "5"], &app_x);
    assert_eq!(o.status.code(), Some(1), "broken cross-mod Double[Thing] must fail: {}{}", text(&o.stdout), text(&o.stderr));
    assert!(text(&o.stdout).contains("FAIL"), "{}", text(&o.stdout));

    // 5. Concrete receivers inside a law (`s: String`, `[x]: Array[a]`, `h: Helper`) still resolve concretely.
    let _helper = t.file("helper_mod.ker", "pub struct Helper { v: Int }\npub fn dbl(h: Helper) -> Int = 100\n");
    let f_concrete = t.file(
        "concrete_recv.ker",
        r#"use helper_mod::{Helper}
trait Measurable[a] {
  fn len(self: a) -> Int
  law ok(x: a, s: String) { x.len() >= 0 and s.len() >= 0 and [x].len() == 1 }
}
impl Measurable[Int] { fn len(self: Int) -> Int = 1 }

trait Double[a] {
  fn dbl(self: a) -> Int
  law matches_helper(x: a) { let h = Helper { v: 1 }; x.dbl() == h.dbl() }
}
impl Double[Helper] { fn dbl(self: Helper) -> Int = -1 }
"#,
    );
    let o = ker(&["test", "--no-cache", "--samples", "5"], &f_concrete);
    let out = format!("{}{}", text(&o.stdout), text(&o.stderr));
    assert_eq!(o.status.code(), Some(1), "Double[Helper] (-1 != 100) must fail while Measurable[Int] passes: {out}");
    assert!(out.contains("ok    law Measurable[Int]::ok"), "Measurable[Int] must pass: {out}");
    assert!(out.contains("FAIL  law Double[Helper]::matches_helper"), "Double[Helper] must fail: {out}");
}

#[test]
fn trait_law_with_associated_type_same_and_cross_module() {
    let t = Temp::new("law-assoc-type");

    // 1. Cross-module: trait in `dep_assoc` with associated type `Inner` used in law parameter and body annotation.
    let _dep = t.file(
        "dep_assoc.ker",
        r#"pub trait Wrapper[w] {
  type Inner
  fn wrap(x: Inner) -> w
  fn unwrap(v: w) -> Inner

  law roundtrip(x: Inner) {
    let y: Inner = unwrap(wrap(x))
    y == x
  }
}
"#,
    );
    let app_ok = t.file(
        "app_ok.ker",
        r#"use dep_assoc::{Wrapper, wrap, unwrap}
pub struct MyBox { v: Int }
pub struct Tag { id: Int }
pub struct TagBox { t: Tag }

impl Wrapper[MyBox] {
  type Inner = Int
  fn wrap(x: Int) -> MyBox = MyBox { v: x }
  fn unwrap(b: MyBox) -> Int = b.v
}

impl Wrapper[TagBox] {
  type Inner = Tag
  fn wrap(x: Tag) -> TagBox = TagBox { t: x }
  fn unwrap(b: TagBox) -> Tag = b.t
}
"#,
    );
    let o = ker(&["test", "--no-cache", "--samples", "5"], &app_ok);
    let out = format!("{}{}", text(&o.stdout), text(&o.stderr));
    assert_eq!(o.status.code(), Some(0), "cross-module assoc-type laws must pass: {out}");
    assert!(out.contains("ok    law dep_assoc::Wrapper[MyBox]::roundtrip"), "MyBox law missing: {out}");
    assert!(out.contains("ok    law dep_assoc::Wrapper[TagBox]::roundtrip"), "TagBox law missing: {out}");

    // 2. Broken cross-module impl must fail the law.
    let app_bad = t.file(
        "app_bad.ker",
        r#"use dep_assoc::{Wrapper, wrap, unwrap}
pub struct BadBox { v: Int }
impl Wrapper[BadBox] {
  type Inner = Int
  fn wrap(x: Int) -> BadBox = BadBox { v: x + 1 }
  fn unwrap(b: BadBox) -> Int = b.v
}
"#,
    );
    let o = ker(&["test", "--no-cache", "--samples", "5"], &app_bad);
    let out = format!("{}{}", text(&o.stdout), text(&o.stderr));
    assert_eq!(o.status.code(), Some(1), "broken cross-module assoc-type law must fail: {out}");
    assert!(out.contains("FAIL  law dep_assoc::Wrapper[BadBox]::roundtrip"), "BadBox law must fail: {out}");

    // 3. Same-module trait law using associated type.
    let same = t.file(
        "same_assoc.ker",
        r#"trait Boxed[w] {
  type Elem
  fn put(x: Elem) -> w
  fn get(b: w) -> Elem
  law id(x: Elem) {
    let r: Elem = get(put(x))
    r == x
  }
}
struct IntBox { n: Int }
impl Boxed[IntBox] {
  type Elem = Int
  fn put(x: Int) -> IntBox = IntBox { n: x }
  fn get(b: IntBox) -> Int = b.n
}
"#,
    );
    let o = ker(&["test", "--no-cache", "--samples", "5"], &same);
    let out = format!("{}{}", text(&o.stdout), text(&o.stderr));
    assert_eq!(o.status.code(), Some(0), "same-module assoc-type law must pass: {out}");
    assert!(out.contains("ok    law Boxed[IntBox]::id"), "IntBox law missing: {out}");
}

#[test]
fn return_polymorphic_laws_do_not_hijack_std_dot_cap_or_typed_calls() {
    let t = Temp::new("ret-poly-no-hijack");

    // 1. Stdlib dot-call `"hello".len()` must resolve to `std::str::len`, not `Measurable::len`.
    let std_dot = t.file(
        "std_dot.ker",
        r#"trait Measurable[a] {
  fn len(s: String) -> a
  law std_dot_ok(x: a) {
    "hello".len() == 5 and len("a") == len("a")
  }
}
struct Boxed { v: Int }
impl Measurable[Boxed] {
  fn len(s: String) -> Boxed = Boxed { v: str::len(s) }
}
"#,
    );
    let o1 = ker(&["test", "--no-cache", "--samples", "5"], &std_dot);
    assert_eq!(o1.status.code(), Some(0), "std_dot: {}{}", text(&o1.stdout), text(&o1.stderr));
    assert!(text(&o1.stdout).contains("ok    law Measurable[Boxed]::std_dot_ok"), "{}", text(&o1.stdout));

    // 2. Capability op call `h.build(4)` must not be ascribed to `Maker::build`.
    let _capmod = t.file("capmod.ker", "pub cap effect Gen { build(n: Int) -> Int }\n");
    let cap_dot = t.file(
        "cap_dot.ker",
        r#"use capmod
trait Maker[a] {
  fn build(n: Int) -> a
  law check_cap(x: a) {
    let v = handle { h.build(4) } as h { capmod::build(k) => resume(k + 1) }
    v == 5 and build(0) == build(0)
  }
}
struct S { v: Int }
impl Maker[S] { fn build(n: Int) -> S = S { v: n } }
"#,
    );
    let o2 = ker(&["test", "--no-cache", "--samples", "5"], &cap_dot);
    assert_eq!(o2.status.code(), Some(0), "cap_dot: {}{}", text(&o2.stdout), text(&o2.stderr));
    assert!(text(&o2.stdout).contains("ok    law Maker[S]::check_cap"), "{}", text(&o2.stdout));

    // 3. Explicitly typed calls to another instance (`5 |> make`, `5.make()`, `make(5)`) must check.
    let other_inst = t.file(
        "other_inst.ker",
        r#"trait Maker[a] {
  fn make(n: Int) -> a
  law other_inst(x: a) {
    let i: Int = 5 |> make
    let j: Int = 5.make()
    let k: Int = make(5)
    i == 5 and j == 5 and k == 5 and make(0) == make(0)
  }
}
impl Maker[Int] { fn make(n: Int) -> Int = n }
struct Boxed { v: Int }
impl Maker[Boxed] { fn make(n: Int) -> Boxed = Boxed { v: n } }
"#,
    );
    let o3 = ker(&["test", "--no-cache", "--samples", "5"], &other_inst);
    assert_eq!(o3.status.code(), Some(0), "other_inst: {}{}", text(&o3.stdout), text(&o3.stderr));
    assert!(text(&o3.stdout).contains("2 passed"), "{}", text(&o3.stdout));
}

const LAWFUL_S: &str = "fn run(body: () -> a ! {S | e}) -> a ! e { handle body() { get() => resume(1) } }\ntest laws S for run\n";

#[test]
fn two_laws_of_one_trait_or_effect_need_two_names() {
    for (kind, src) in [
        ("trait `S`", "trait S[a] {\n  fn op(x: a) -> a\n  law c(x: a) { op(x) == x }\n  law c(x: a, y: a) { op(x) == op(x) }\n}\nimpl S[Int] { fn op(x: Int) -> Int = x + 1 }\n".to_string()),
        ("effect `S`", format!("effect S {{\n  get() -> Int\n  law c() {{ get() == 2 }}\n  law c(x: Int) {{ get() == get() }}\n}}\n{LAWFUL_S}")),
    ] {
        let c = check(&src);
        let errs: Vec<_> = c.errors().collect();
        assert_eq!(errs.len(), 1, "{}", c.render());
        assert_eq!((errs[0].code.as_str(), errs[0].span.start), ("E_DUPLICATE", src.rfind("law c").unwrap() + 4), "{}", c.render());
        assert!(errs[0].message.starts_with(&format!("The {kind} already has a law named `c`.")), "{}", errs[0].message);
    }
}

#[test]
fn a_written_test_named_like_a_laws_test_is_a_duplicate_in_either_order() {
    let decl = "trait M[a] {\n  fn f(x: a) -> a\n  law c(x: a) { f(x) == x }\n}\n";
    let imp = "impl M[Int] { fn f(x: Int) -> Int = x + 1 }\n";
    for written in ["test \"law M[Int]::c\" { assert(true) }\n", "test \"law M[Int]::c\" (x: Int) { x == x }\n"] {
        for src in [format!("{decl}{written}{imp}"), format!("{decl}{imp}{written}")] {
            let c = check(&src);
            let errs: Vec<_> = c.errors().collect();
            assert_eq!(errs.len(), 1, "{}", c.render());
            assert_eq!((errs[0].code.as_str(), errs[0].span.start), ("E_DUPLICATE", src.find(written).unwrap()), "{}", c.render());
            assert_eq!(errs[0].message, "Two tests in this module are named \"law M[Int]::c\". A name identifies a test in `--filter` and `replay:` lines; rename one.");
        }
    }
}

#[test]
fn a_repeated_test_laws_line_checks_the_laws_once() {
    let t = Temp::new("repeated-binding");
    let f = t.file("twice.ker", &format!("effect S {{\n  get() -> Int\n  law c() {{ get() == get() }}\n}}\n{LAWFUL_S}test laws S for run\ntest laws S for run without state\n"));
    let o = ker(&["test"], &f);
    let s = text(&o.stdout);
    assert_eq!(o.status.code(), Some(0), "{s}{}", text(&o.stderr));
    assert!(s.contains("result: 2 passed, 0 failed") && s.contains("ok    law S::c for run (") && s.contains("ok    law S::c for run without state ("), "{s}");
}

#[test]
fn a_trait_and_an_effect_of_one_name_each_test_their_own_law() {
    let t = Temp::new("trait-and-effect");
    let f = t.file("both.ker", &format!("trait S[a] {{\n  fn op(x: a) -> a\n  law c(x: a) {{ op(x) == x }}\n}}\neffect S {{\n  get() -> Int\n  law c() {{ get() == get() }}\n}}\nimpl S[Int] {{ fn op(x: Int) -> Int = x + 1 }}\n{LAWFUL_S}"));
    let o = ker(&["test"], &f);
    let s = text(&o.stdout);
    assert_eq!(o.status.code(), Some(1), "{s}{}", text(&o.stderr));
    assert!(s.contains("FAIL  law S[Int]::c (") && s.contains("ok    law S::c for run (") && s.contains("result: 1 passed, 1 failed"), "{s}");
}

#[test]
fn an_effect_whose_operations_read_alike_in_a_transcript_is_not_recordable() {
    let decl = "effect S { get_x(a: Int) -> Int; getX(a: Int) -> Int; law l() { getX(1) == getX(1) } }\nfn run(body: () -> a ! {S | e}) -> a ! e { handle body() { get_x(a) => resume(a), getX(a) => resume(a) } }\n";
    assert_eq!(errors(decl), Vec::<String>::new(), "naming neither helper records nothing");
    for (code, at, rest) in [
        ("E_NOT_RECORDABLE", "S::record", "fn main() { let _ = run(fn() { S::record(fn() { get_x(1) }) }) }\n"),
        ("E_NOT_RECORDABLE", "S::replay", "fn main() { let _ = S::replay([], fn() { 1 }) }\n"),
        ("E_LAW_BINDING", "laws S", "test laws S for run\n"),
    ] {
        let src = format!("{decl}{rest}");
        let c = check(&src);
        let errs: Vec<_> = c.errors().collect();
        assert_eq!(errs.len(), 1, "{}", c.render());
        assert_eq!(errs[0].code, code, "{}", c.render());
        assert!(errs[0].message.contains("`get_x` and `getX`"), "{}", c.render());
        assert!((errs[0].span.start..errs[0].span.end).contains(&src.find(at).unwrap()), "{}", c.render());
    }
}
