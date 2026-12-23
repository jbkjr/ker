//! M2A acceptance gate: the reference evaluator, the property-test runner,
//! the complete CLI and the REPL.
//!
//! Library tests compile snippets with `driver::check_str` and
//! `lower::lower_program`, then run them on the evaluator with a hermetic
//! `CaptureHost`. CLI tests drive the real `ker` binary.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use ker::core_ir::Program;
use ker::diag::RepairEdit;
use ker::driver::{self, Checked};
use ker::eval::{self, CaptureHost, EvalError, TestKind, TestOptions, TestReport};
use ker::json::Json;
use ker::lower;
use ker::repl::{self, Flow, Repl, SessionOptions};

// ---------------------------------------------------------------------------
// Helpers

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn example_path(name: &str) -> PathBuf {
    root().join("examples").join(format!("{}.ker", name))
}

fn read_example(name: &str) -> String {
    std::fs::read_to_string(example_path(name)).unwrap_or_else(|e| panic!("cannot read example {}: {}", name, e))
}

/// An example's declarations with its `main` replaced by `main_src`.
fn example_with_main(name: &str, main_src: &str) -> String {
    let text = read_example(name);
    let cut = text.find("\nfn main(").map(|i| i + 1).unwrap_or(text.len());
    format!("{}{}\n", &text[..cut], main_src)
}

fn compile(src: &str) -> (Checked, Program) {
    let c = driver::check_str("snippet.ker", src);
    assert!(c.ok(), "snippet failed to check:\n{}\n--- source ---\n{}", c.render(), src);
    match lower::lower_program(&c) {
        Ok(p) => (c, p),
        Err(diags) => panic!("lowering failed:\n{}", diags.iter().map(|d| d.render(&c.sources)).collect::<Vec<_>>().join("\n")),
    }
}

struct Ran {
    value: String,
    host: CaptureHost,
}

fn run_with(src: &str, mut host: CaptureHost) -> Result<Ran, EvalError> {
    let (_c, p) = compile(src);
    let outcome = eval::run_main_with(&p, &mut host)?;
    Ok(Ran { value: outcome.value, host })
}

fn run(src: &str) -> Result<Ran, EvalError> {
    run_with(src, CaptureHost::new())
}

/// The `Show` of `main`'s return value.
fn value(src: &str) -> String {
    match run(src) {
        Ok(r) => r.value,
        Err(e) => panic!("unexpected trap: {}\n--- source ---\n{}", e, src),
    }
}

fn trap(src: &str) -> EvalError {
    match run(src) {
        Ok(r) => panic!("expected a trap, but main returned {}\n--- source ---\n{}", r.value, src),
        Err(e) => e,
    }
}

fn floats(tuple: &str) -> Vec<f64> {
    tuple.trim_matches(|c| c == '(' || c == ')').split(',').map(|s| s.trim().parse::<f64>().unwrap_or_else(|_| panic!("not a float tuple: {}", tuple))).collect()
}

fn run_tests_src(src: &str, seed: u64) -> TestReport {
    let (_, p) = compile(src);
    let opts = TestOptions { seed, file: Some("snippet.ker".into()), ..TestOptions::default() };
    eval::run_tests(&p, &opts)
}

fn ker(args: &[&str]) -> Output {
    ker_in(&root(), args)
}

fn ker_in(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ker")).args(args).current_dir(dir).output().expect("failed to start ker")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn json_of(o: &Output) -> Json {
    Json::parse(&stdout(o)).unwrap_or_else(|e| panic!("stdout is not JSON ({:?}):\n{}\nstderr:\n{}", e, stdout(o), stderr(o)))
}

fn jstr(j: &Json, key: &str) -> String {
    j.get(key).and_then(|v| v.as_str()).unwrap_or_else(|| panic!("missing string field `{}`", key)).to_string()
}

fn jint(j: &Json, key: &str) -> i64 {
    j.get(key).and_then(|v| v.as_i64()).unwrap_or_else(|| panic!("missing integer field `{}`", key))
}

fn jarr<'a>(j: &'a Json, key: &str) -> &'a [Json] {
    j.get(key).and_then(|v| v.as_array()).unwrap_or_else(|| panic!("missing array field `{}`", key))
}

fn strings(xs: &[Json]) -> Vec<String> {
    xs.iter().map(|x| x.as_str().expect("expected a string").to_string()).collect()
}

/// A scratch directory unique to this test, removed when dropped.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let dir = std::env::temp_dir().join(format!("ker-eval-cli-{}-{}", std::process::id(), tag));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, text).unwrap();
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// Flagship examples, end to end through the CLI

const EXAMPLE_OUTPUT: [(&str, &str); 8] = [
    ("00_hello", "sum_of_squares([1, 2, 3, 4, 5]) = 55\narea(Circle(2.0)) = 12.566370614359172\narea(Rect(3.0, 4.0)) = 12.0\n"),
    ("01_bank_effects", "bob now has 60\n"),
    ("02_red_black_fbip", "black_height = 2\nsorted = Cons(2, Cons(4, Cons(7, Cons(10, Cons(12, Cons(15, Cons(20, Nil)))))))\n"),
    ("03_bayesian_inference", "Exact P(rain | wet)       = 0.3576876756322762\nMonte Carlo (seed=42)     = 0.3607218921645555\n"),
    ("04_autodiff", "cubic(3) = 18\nd/dx (x^3 - x^2) at x=2 = 8.0\nd/dx (3x^2 - 2x + 1) at x=2 = 10.0\n"),
    ("05_reverse_fbip", "sum = 50005000\n"),
    (
        "07_security_audit",
        "score = 0.08\nwrote /sandbox/out.txt\nwrite /sandbox/out.txt -> Ok(\"portfolio_score=0.08\")\nwrite /etc/passwd -> Err(\"sandbox blocked write outside /sandbox/: /etc/passwd\")\n",
    ),
    (
        "08_reverse_ad_ml",
        "Trained via pure effect-handler backprop:\n  w    = 2.4994692972118715 (true: 2.5)\n  b    = -0.9988669274633958 (true: -1.0)\n  loss = 4.656381828693208e-7\n",
    ),
];

#[test]
fn flagship_examples_check_format_test_and_run() {
    for (name, expected) in EXAMPLE_OUTPUT {
        let path = format!("examples/{}.ker", name);
        let o = ker(&["check", &path]);
        assert_eq!(code(&o), 0, "{}: check failed:\n{}{}", name, stdout(&o), stderr(&o));
        let o = ker(&["fmt", "--check", &path]);
        assert_eq!(code(&o), 0, "{}: not canonically formatted:\n{}{}", name, stdout(&o), stderr(&o));
        let o = ker(&["test", &path]);
        assert_eq!(code(&o), 0, "{}: tests failed:\n{}{}", name, stdout(&o), stderr(&o));
        assert!(stdout(&o).contains(" 0 failed"), "{}: {}", name, stdout(&o));
        let o = ker(&["run", &path]);
        assert_eq!(code(&o), 0, "{}: run failed:\n{}", name, stderr(&o));
        assert_eq!(stdout(&o), expected, "{}: unexpected output", name);
    }
}

#[test]
fn reverse_example_reports_evaluator_stats_on_stderr() {
    let o = ker(&["run", "--stats", "examples/05_reverse_fbip.ker"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert_eq!(stdout(&o), "sum = 50005000\n");
    let err = stderr(&o);
    assert!(err.contains("[stats unique_reverse_10000] mode=eval"), "{}", err);
    assert!(err.contains("performs=1 resumes=0 handlers=0"), "{}", err);
    assert!(err.contains("[stats total] mode=eval"), "{}", err);
}

#[test]
fn typed_hole_example_checks_with_a_ranked_hole_and_cannot_run_or_build() {
    let path = "examples/06_typed_hole_demo.ker";
    let o = ker(&["check", "--json", path]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let j = json_of(&o);
    let holes = jarr(&j, "holes");
    assert_eq!(holes.len(), 1);
    assert_eq!(jstr(&holes[0], "name"), "base_case");
    let first = &jarr(&holes[0], "candidates")[0];
    assert_eq!(jstr(first, "expr"), "acc");
    assert_eq!(code(&ker(&["fmt", "--check", path])), 0);
    let o = ker(&["test", path]);
    assert_eq!(code(&o), 1);
    assert!(stderr(&o).contains("?base_case"), "{}", stderr(&o));
    let o = ker(&["run", path]);
    assert_eq!(code(&o), 1);
    assert!(stderr(&o).contains("has no `main` function to run"), "{}", stderr(&o));
    let o = ker(&["build", path]);
    assert_eq!(code(&o), 1);
    assert!(stderr(&o).contains("has no `main` function to build"), "{}", stderr(&o));
}

#[test]
fn reachable_hole_traps_on_the_evaluator_and_blocks_native_build() {
    let dir = TempDir::new("hole");
    dir.write(
        "hole.ker",
        "fn f(x: Int) -> Int {\n  if x > 0 { x } else { ?negative_case }\n}\n\nfn main() -> Unit ! {Console} {\n  println(show(f(1)));\n  println(show(f(0 - 1)))\n}\n",
    );
    let o = ker_in(&dir.0, &["run", "hole.ker"]);
    assert_eq!(code(&o), 3, "{}", stderr(&o));
    assert_eq!(stdout(&o), "1\n");
    let err = stderr(&o);
    assert!(err.contains("negative_case"), "{}", err);
    assert!(err.contains("(trap category: hole, code: E_HOLE)"), "{}", err);
    assert!(err.contains("hole.ker:2:"), "{}", err);
    let o = ker_in(&dir.0, &["build", "hole.ker"]);
    assert_eq!(code(&o), 1);
    assert!(stderr(&o).contains("CANNOT BUILD: TYPED HOLE"), "{}", stderr(&o));
    assert!(stderr(&o).contains("?negative_case"), "{}", stderr(&o));
}

// ---------------------------------------------------------------------------
// Flagship semantics on the evaluator

#[test]
fn bayesian_posterior_is_exact_via_multishot_enumerate() {
    let src = example_with_main("03_bayesian_inference", "fn main() -> Float {\n  posterior(model)\n}");
    let v = value(&src);
    assert_eq!(v, "0.3576876756322762");
    let p: f64 = v.parse().unwrap();
    assert!((p - 0.16038 / 0.44838).abs() < 1e-9, "{}", p);
    assert!((p - 0.35769).abs() < 1e-4);
}

#[test]
fn seeded_monte_carlo_is_deterministic() {
    let src = example_with_main("03_bayesian_inference", "fn main() -> Float {\n  seeded(42, fn() { estimate(20000, model) })\n}");
    let a = value(&src);
    let b = value(&src);
    assert_eq!(a, b, "seeded(42) must be reproducible");
    assert_eq!(a, "0.3607218921645555");
    assert!((a.parse::<f64>().unwrap() - 0.35769).abs() < 0.02);
}

#[test]
fn forward_mode_autodiff_derivative_of_cubic() {
    let src = example_with_main("04_autodiff", "fn main() -> (Float, Int) {\n  (deriv(cubic, 2.0), cubic(3))\n}");
    assert_eq!(value(&src), "(8.0, 18)");
}

#[test]
fn reverse_mode_autodiff_training_converges() {
    let src = example_with_main("08_reverse_ad_ml", "fn main() -> (Float, Float, Float) {\n  train(120, 0.1, 0.0, 0.0)\n}");
    let v = floats(&value(&src));
    let (w, b, loss) = (v[0], v[1], v[2]);
    assert!((w - 2.5).abs() < 0.01, "w = {}", w);
    assert!((b + 1.0).abs() < 0.01, "b = {}", b);
    assert!(loss < 0.0001, "loss = {}", loss);
}

#[test]
fn bank_handler_order_decides_rollback() {
    let src = example_with_main(
        "01_bank_effects",
        "fn main() -> (Result[Unit, String], Int, Result[Int, String], Int) {\n  let bank = [\"alice\": 100, \"bob\": 0];\n  let (r, after) = leaky(bank, 140);\n  let ok = match atomic(bank, 60) {\n    Ok(b) => b.get_or(\"bob\", 0),\n    Err(_) => -1,\n  };\n  let failed = match atomic(bank, 140) {\n    Ok(_) => Ok(0),\n    Err(e) => Err(e),\n  };\n  (r, after.get_or(\"alice\", 0), failed, ok)\n}",
    );
    // leaky: the failed transfer's partial write survives; atomic: it is rolled back.
    assert_eq!(value(&src), "(Err(\"overdraft: alice\"), -40, Err(\"overdraft: alice\"), 60)");
}

#[test]
fn red_black_tree_property_passes_every_sample() {
    let report = run_tests_src(&read_example("02_red_black_fbip"), 42);
    assert!(report.ok(), "{}", report.render(&[], None));
    let prop = report.outcomes.iter().find(|o| o.kind == TestKind::Prop).expect("the example has a prop");
    assert_eq!(prop.name, "insertion sorts and deduplicates");
    assert_eq!(prop.samples_run, 100);
    assert!(prop.passed);
    // Another seed explores different trees and still passes.
    assert!(run_tests_src(&read_example("02_red_black_fbip"), 7).ok());
}

#[test]
fn sandbox_blocks_etc_passwd_and_never_touches_the_host_fs() {
    let ran = run(&read_example("07_security_audit")).unwrap();
    assert!(ran.host.stdout.contains("write /etc/passwd -> Err(\"sandbox blocked write outside /sandbox/: /etc/passwd\")"), "{}", ran.host.stdout);
    assert!(ran.host.stdout.contains("write /sandbox/out.txt -> Ok(\"portfolio_score=0.08\")"), "{}", ran.host.stdout);
    assert!(ran.host.files.is_empty(), "the sandbox leaked writes to the host: {:?}", ran.host.files);
}

// ---------------------------------------------------------------------------
// Handler semantics

const ASK: &str = "effect Ask {\n  ask() -> Int,\n}\n\n";

#[test]
fn nested_same_effect_handlers_innermost_wins_and_clause_runs_outside() {
    let src = format!(
        "{}fn outer(body: () -> Int ! {{Ask}}) -> Int {{\n  handle body() {{\n    ask() => resume(10),\n  }}\n}}\n\n\
         fn inner(body: () -> Int ! {{Ask, Ask}}) -> Int ! {{Ask}} {{\n  handle body() {{\n    ask() => resume(ask() + 1),\n  }}\n}}\n\n\
         fn main() -> Int {{\n  outer(fn() {{ inner(fn() {{ ask() * 100 }}) }})\n}}\n",
        ASK
    );
    // The inner handler answers the body's ask; its clause's own ask() goes to
    // the outer handler (10), so the body sees 11. Were the clause run under
    // the inner handler, it would loop forever. The checker agrees: with
    // scoped labels the body's row is {Ask, Ask}, the second for the clause.
    assert_eq!(value(&src), "1100");
}

#[test]
fn return_clause_transforms_the_result_with_handler_state() {
    let src = "effect Tick {\n  tick() -> Unit,\n}\n\n\
               fn count_ticks(body: () -> a ! {Tick}) -> (a, Int) {\n  handle body() state n = 0 {\n    return(x) => (x, n * 10),\n    tick() => {\n      n = n + 1\n      resume()\n    }\n  }\n}\n\n\
               fn main() -> (String, Int) {\n  count_ticks(fn() {\n    tick();\n    tick();\n    tick();\n    \"done\"\n  })\n}\n";
    assert_eq!(value(src), "(\"done\", 30)");
}

#[test]
fn abort_handler_discards_the_continuation() {
    let src = "effect Abort {\n  abort(msg: String) -> Never,\n}\n\n\
               fn catch(body: () -> Int ! {Abort, Console}) -> Result[Int, String] ! {Console} {\n  handle body() {\n    return(x) => Ok(x),\n    abort(m) => Err(m),\n  }\n}\n\n\
               fn main() -> (Result[Int, String], Result[Int, String]) ! {Console} {\n  let failed = catch(fn() {\n    println(\"before\");\n    let x = 1 + abort(\"stop\");\n    println(\"after\");\n    x\n  });\n  let fine = catch(fn() { 41 + 1 });\n  (failed, fine)\n}\n";
    let ran = run(src).unwrap();
    assert_eq!(ran.value, "(Err(\"stop\"), Ok(42))");
    assert_eq!(ran.host.stdout, "before\n", "code after an aborting operation must not run");
}

const CHOOSE_STATE: &str = "effect Choose {\n  multi choose() -> Bool,\n}\n\neffect State {\n  get() -> Int,\n  put(v: Int) -> Unit,\n}\n\n\
fn all_choices(body: () -> a ! {Choose | e}) -> Array[a] ! e {\n  handle body() {\n    return(x) => [x],\n    choose() => resume(true) ++ resume(false),\n  }\n}\n\n\
fn run_state(s0: Int, body: () -> a ! {State | e}) -> (a, Int) ! e {\n  handle body() state s = s0 {\n    return(x) => (x, s),\n    get() => resume(s),\n    put(v) => {\n      s = v\n      resume()\n    }\n  }\n}\n\n\
fn program() -> Int ! {Choose, State} {\n  let a = if choose() { 1 } else { 2 };\n  put(get() + a);\n  let b = if choose() { 10 } else { 20 };\n  put(get() + b);\n  get()\n}\n\n";

#[test]
fn multishot_choose_inside_state_threads_one_state_through_every_branch() {
    let src = format!("{}fn main() -> (Array[Int], Int) {{\n  run_state(0, fn() {{ all_choices(program) }})\n}}\n", CHOOSE_STATE);
    assert_eq!(value(&src), "([11, 31, 43, 63], 63)");
}

#[test]
fn multishot_state_inside_choose_forks_the_state_per_branch() {
    let src = format!("{}fn main() -> Array[(Int, Int)] {{\n  all_choices(fn() {{ run_state(0, program) }})\n}}\n", CHOOSE_STATE);
    assert_eq!(value(&src), "[(11, 11), (21, 21), (12, 12), (22, 22)]");
}

#[test]
fn deep_recursion_and_long_tail_loops_do_not_overflow() {
    let src = "fn sum_to(n: Int) -> Int\n  decreases n\n{\n  if n <= 0 { 0 } else { n + sum_to(n - 1) }\n}\n\n\
               fn count(n: Int, acc: Int) -> Int\n  decreases n\n{\n  if n <= 0 { acc } else { count(n - 1, acc + 1) }\n}\n\n\
               fn main() -> (Int, Int) {\n  (sum_to(200000), count(300000, 0))\n}\n";
    assert_eq!(value(src), "(20000100000, 300000)");
}

// ---------------------------------------------------------------------------
// Values, Show, Compare and host effects

#[test]
fn show_compare_and_dict_get_follow_the_design() {
    let src = "fn main() -> (String, Bool, Bool, Bool, Option[String], Option[String], String) {\n  let m = [1: \"a\", 2: \"b\"];\n  let nan = 0.0 / 0.0;\n  (\n    show(0.1 + 0.2),\n    nan == nan,\n    [1, 2] < [1, 3],\n    Some(3) == Some(3),\n    m.get(2),\n    dict::get(m, 9),\n    show([Some(1.0), None]),\n  )\n}\n";
    // Law Zero: `==` on Float is the total order, so `nan == nan`.
    assert_eq!(value(src), "(\"0.30000000000000004\", true, true, true, Some(\"b\"), None, \"[Some(1.0), None]\")");
}

#[test]
fn console_and_fs_go_through_the_host() {
    let src = "fn main() -> String ! {Console, FS, Throw[IoError]} {\n  let name = read_line();\n  fs::write_text(\"/data/greeting.txt\", \"hello \" ++ name);\n  println(\"saved\");\n  fs::read_text(\"/data/greeting.txt\")\n}\n";
    let ran = run_with(src, CaptureHost::with_stdin(&["Ada"])).unwrap();
    assert_eq!(ran.value, "\"hello Ada\"");
    assert_eq!(ran.host.stdout, "saved\n");
    assert_eq!(ran.host.files.get("/data/greeting.txt").map(String::as_str), Some("hello Ada"));
    // A missing file is a value, not a trap: `read_file` returns `Result[String, IoError]`.
    let missing = "fn main() -> (Bool, String, String) ! {FS} {\n  match read_file(\"/missing.txt\") {\n    Ok(_) => (false, \"\", \"\"),\n    Err(e) => (e.kind() == NotFound, e.path(), e.message()),\n  }\n}\n";
    assert_eq!(value(missing), "(true, \"/missing.txt\", \"no such file\")");
    let e = trap("fn main() -> String ! {FS, Throw[IoError]} {\n  fs::read_text(\"/missing.txt\")\n}\n");
    assert_eq!(e.code.as_str(), "E_UNHANDLED_THROW", "{:?}", e);
}

// ---------------------------------------------------------------------------
// Traps

const IDENT: &str = "fn ident(x: Int) -> Int {\n  x\n}\n\nfn fident(x: Float) -> Float {\n  x\n}\n\n";

#[test]
fn builtin_traps_have_the_shared_categories_and_codes() {
    let cases = [
        ("ident(9223372036854775807) + 1", "arithmetic", "E_TRAP_OVERFLOW"),
        ("ident(0 - 9223372036854775807) - 2", "arithmetic", "E_TRAP_OVERFLOW"),
        ("ident(4611686018427387904) * 2", "arithmetic", "E_TRAP_OVERFLOW"),
        ("int::quot(ident(0 - 9223372036854775807) - 1, ident(0 - 1))", "arithmetic", "E_TRAP_OVERFLOW"),
        ("int::quot(1, ident(0))", "arithmetic", "E_TRAP_DIV_ZERO"),
        ("int::rem(1, ident(0))", "arithmetic", "E_TRAP_DIV_ZERO"),
        ("bit_shl(1, ident(64))", "bounds", "E_TRAP_SHIFT"),
        ("[1, 2, 3][ident(99)]", "bounds", "E_TRAP_BOUNDS"),
        ("to_int(fident(0.0) / fident(0.0))", "conversion", "E_TRAP_CONVERSION"),
    ];
    for (expr, category, code) in cases {
        let src = format!("{}fn main() -> Int {{\n  {}\n}}\n", IDENT, expr);
        let e = trap(&src);
        assert_eq!((e.category.as_str(), e.code.as_str()), (category, code), "{}: {}", expr, e);
        assert!(e.span.is_some(), "{}: trap has no source span", expr);
    }
    // In range, the same operations are fine.
    let ok = format!("{}fn main() -> (Int, Int, Int, Int) {{\n  (ident(9223372036854775806) + 1, int::quot(7, ident(2)), int::rem(7, ident(2)), bit_shl(1, ident(63)))\n}}\n", IDENT);
    assert_eq!(value(&ok), "(9223372036854775807, 3, 1, -9223372036854775808)");
}

const CONTRACTS: &str = "fn walk(n: Int) -> Int\n  decreases n\n{\n  if n == 100 { 0 } else { walk(n + 1) }\n}\n\n\
fn pos(x: Int) -> Int\n  ensures result > 0\n{\n  x\n}\n\n\
fn need(x: Int) -> Int\n  requires x > 0\n{\n  x\n}\n\n\
fn ident(x: Int) -> Int {\n  x\n}\n\n";

/// The source text a trap's span covers.
fn blamed(src: &str, e: &EvalError) -> String {
    let s = e.span.unwrap_or_else(|| panic!("no blame span: {}", e));
    src[s.start..s.end].to_string()
}

#[test]
fn contract_failures_blame_the_contract() {
    let cases = [
        ("need(ident(0 - 1))", "contract:requires", "E_CONTRACT_REQUIRES", "requires x > 0"),
        ("pos(ident(0 - 1))", "contract:ensures", "E_CONTRACT_ENSURES", "ensures result > 0"),
        ("walk(5)", "contract:decreases", "E_CONTRACT_DECREASES", "decreases n"),
        ("{\n  assert ident(1) == 3;\n  0\n}", "contract:assert", "E_CONTRACT_ASSERT", "assert ident(1) == 3"),
    ];
    for (expr, category, code, blame) in cases {
        let src = format!("{}fn main() -> Int {{\n  {}\n}}\n", CONTRACTS, expr);
        let e = trap(&src);
        assert_eq!((e.category.as_str(), e.code.as_str()), (category, code), "{}: {}", expr, e);
        assert!(blamed(&src, &e).starts_with(blame), "{}: blamed `{}`", expr, blamed(&src, &e));
    }
    // Satisfied contracts stay silent.
    let src = format!("{}fn main() -> Int {{\n  need(ident(2)) + pos(ident(3)) + walk(100)\n}}\n", CONTRACTS);
    assert_eq!(value(&src), "5");
}

#[test]
fn runtime_trap_renders_plain_english_with_a_snippet_through_the_cli() {
    let dir = TempDir::new("trap");
    dir.write("t.ker", &format!("{}fn main() -> Unit ! {{Console}} {{\n  println(show(need(ident(0 - 1))))\n}}\n", CONTRACTS));
    let o = ker_in(&dir.0, &["run", "t.ker"]);
    assert_eq!(code(&o), 3);
    let err = stderr(&o);
    assert!(err.contains("-- CONTRACT FAILED: REQUIRES"), "{}", err);
    assert!(err.contains("t.ker:14:3"), "{}", err);
    assert!(err.contains("requires x > 0\n"), "{}", err);
    assert!(err.contains("(trap category: contract:requires, code: E_CONTRACT_REQUIRES)"), "{}", err);
}

// ---------------------------------------------------------------------------
// Property tests: generation, shrinking, replay

const FALSE_PROPS: &str = "test \"all small\" (n: Int) {\n  n < 10\n}\n\n\
test \"short arrays\" (xs: Array[Int]) {\n  len(xs) < 3\n}\n\n\
test \"no big pairs\" (a: Int, b: Int) {\n  a + b < 50\n}\n\n\
type Tree = Leaf | Node(Tree, Int, Tree)\n\n\
fn size(t: Tree) -> Int {\n  match t {\n    Leaf => 0,\n    Node(l, _, r) => size(l) + 1 + size(r),\n  }\n}\n\n\
test \"trees are tiny\" (t: Tree) {\n  size(t) < 2\n}\n";

#[test]
fn false_props_shrink_to_minimal_counterexamples() {
    let report = run_tests_src(FALSE_PROPS, 42);
    assert_eq!(report.failed(), 4);
    let shrunk = |name: &str| {
        let o = report.outcomes.iter().find(|o| o.name == name).unwrap();
        assert!(!o.passed);
        let cx = o.counterexample.as_ref().unwrap_or_else(|| panic!("{}: no counterexample", name));
        assert_eq!(cx.seed, 42);
        let replay = cx.replay_cmd.as_deref().unwrap_or_default();
        assert!(replay.contains("--seed 42") && replay.contains(&format!("--filter '{}'", name)), "{}", replay);
        cx.shrunk_counterexample.clone()
    };
    assert_eq!(shrunk("all small"), ["10"]);
    assert_eq!(shrunk("short arrays"), ["[0, 0, 0]"]);
    assert_eq!(shrunk("no big pairs"), ["0", "50"]);
    assert_eq!(shrunk("trees are tiny"), ["Node(Node(Leaf, 0, Leaf), 0, Leaf)"]);
}

#[test]
fn prop_runs_are_deterministic_per_seed() {
    let a = run_tests_src(FALSE_PROPS, 42);
    let b = run_tests_src(FALSE_PROPS, 42);
    for (x, y) in a.outcomes.iter().zip(&b.outcomes) {
        let (cx, cy) = (x.counterexample.as_ref().unwrap(), y.counterexample.as_ref().unwrap());
        assert_eq!(cx.raw_counterexample, cy.raw_counterexample, "{}", x.name);
        assert_eq!(cx.shrunk_counterexample, cy.shrunk_counterexample, "{}", x.name);
        assert_eq!(cx.passed_samples, cy.passed_samples, "{}", x.name);
    }
    // A different seed finds a different raw input but the same minimal one.
    let c = run_tests_src(FALSE_PROPS, 7);
    let small = c.outcomes.iter().find(|o| o.name == "all small").unwrap().counterexample.as_ref().unwrap();
    assert_eq!(small.seed, 7);
    assert_eq!(small.shrunk_counterexample, ["10"]);
}

/// Split a replay command (`ker test --seed 42 --filter 'a b' f.ker`).
fn shell_words(cmd: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut any = false;
    for ch in cmd.chars() {
        match ch {
            '\'' => {
                quoted = !quoted;
                any = true;
            }
            ' ' if !quoted => {
                if any {
                    words.push(std::mem::take(&mut cur));
                    any = false;
                }
            }
            c => {
                cur.push(c);
                any = true;
            }
        }
    }
    if any {
        words.push(cur);
    }
    words
}

#[test]
fn cli_test_json_reports_counterexamples_and_replay_reproduces_them() {
    let dir = TempDir::new("props");
    dir.write("props.ker", FALSE_PROPS);
    let o = ker_in(&dir.0, &["test", "--json", "props.ker"]);
    assert_eq!(code(&o), 1, "failing props must exit 1");
    let j = json_of(&o);
    assert_eq!(jint(&j, "schema_version"), 1);
    assert_eq!(jstr(&j, "tool"), "ker test");
    assert_eq!(jint(&j, "seed"), 42);
    assert_eq!(jint(&j, "samples"), 100);
    assert_eq!(jint(&j, "failed"), 4);
    let tests = jarr(&j, "tests");
    let small = tests.iter().find(|t| jstr(t, "name") == "all small").unwrap();
    assert_eq!(jstr(small, "kind"), "prop");
    assert_eq!(jstr(small, "status"), "failed");
    let cx = small.get("counterexample").unwrap();
    assert_eq!(strings(jarr(cx, "params")), ["n"]);
    assert_eq!(strings(jarr(cx, "shrunk_counterexample")), ["10"]);
    let raw = strings(jarr(cx, "raw_counterexample"));
    let replay = jstr(cx, "replay_cmd");
    let words = shell_words(&replay);
    assert_eq!(words[0], "ker");
    let args: Vec<&str> = words[1..].iter().map(String::as_str).collect();
    let mut with_json = args.clone();
    with_json.insert(1, "--json");
    let o = ker_in(&dir.0, &with_json);
    assert_eq!(code(&o), 1);
    let j2 = json_of(&o);
    let tests2 = jarr(&j2, "tests");
    assert_eq!(tests2.len(), 1, "the replay command filters to one prop");
    let cx2 = tests2[0].get("counterexample").unwrap();
    assert_eq!(strings(jarr(cx2, "raw_counterexample")), raw);
    assert_eq!(strings(jarr(cx2, "shrunk_counterexample")), ["10"]);
    // --samples is honoured.
    let o = ker_in(&dir.0, &["test", "--json", "--samples", "5", "--filter", "trees are tiny", "props.ker"]);
    assert_eq!(jint(&json_of(&o), "samples"), 5);
}

#[test]
fn passing_tests_report_ok_json_and_human_text() {
    let o = ker(&["test", "--json", "examples/02_red_black_fbip.ker"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let j = json_of(&o);
    assert_eq!(jint(&j, "schema_version"), 1);
    assert_eq!(j.get("ok"), Some(&Json::Bool(true)));
    assert_eq!(jint(&j, "passed"), 3);
    let tests = jarr(&j, "tests");
    assert_eq!(jstr(&tests[2], "kind"), "prop");
    assert_eq!(jint(&tests[2], "samples"), 100);
    let o = ker(&["test", "--seed", "9", "examples/05_reverse_fbip.ker"]);
    assert_eq!(code(&o), 0);
    assert!(stdout(&o).contains("(seed 9, 100 samples per prop)"), "{}", stdout(&o));
}

// ---------------------------------------------------------------------------
// CLI: checker, repairs and agent tools

#[test]
fn check_json_repair_applies_once_and_refuses_a_stale_digest() {
    let dir = TempDir::new("repair");
    let text = "fn half(x: Int) -> Int {\n  x / 2\n}\n";
    let path = dir.write("half.ker", text);
    let o = ker_in(&dir.0, &["check", "--json", "half.ker"]);
    assert_eq!(code(&o), 1, "a file with errors must exit 1");
    let j = json_of(&o);
    assert_eq!(jint(&j, "schema_version"), 1);
    assert_eq!(j.get("ok"), Some(&Json::Bool(false)));
    let d = &jarr(&j, "diagnostics")[0];
    assert_eq!(jstr(d, "code"), "E_INT_DIV");
    let r = jarr(d, "repairs").iter().find(|r| jstr(r, "replacement").starts_with("int::quot(")).expect("a quot repair");
    let edit = RepairEdit {
        description: jstr(r, "description"),
        start: jint(r, "start") as usize,
        end: jint(r, "end") as usize,
        replacement: jstr(r, "replacement"),
        required_digest: jstr(r, "required_digest"),
        applicability: jstr(r, "applicability"),
    };
    assert_eq!(edit.required_digest, jstr(&j, "source_digest"));
    let fixed = edit.apply(text).expect("the repair applies to the file it was computed for");
    assert_eq!(fixed, "fn half(x: Int) -> Int {\n  int::quot(x, 2)\n}\n");
    std::fs::write(&path, &fixed).unwrap();
    let o = ker_in(&dir.0, &["check", "half.ker"]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
    // The file changed, so the old edit's digest no longer matches.
    assert!(edit.apply(&fixed).is_err(), "a stale repair must be refused");
}

#[test]
fn fmt_check_flags_unformatted_files_and_write_fixes_them() {
    let dir = TempDir::new("fmt");
    dir.write("ugly.ker", "fn   f(x)  {x*2}\n");
    let o = ker_in(&dir.0, &["fmt", "--check", "ugly.ker"]);
    assert_eq!(code(&o), 1);
    let o = ker_in(&dir.0, &["fmt", "ugly.ker"]);
    assert_eq!(code(&o), 0);
    let formatted = stdout(&o);
    assert!(formatted.contains("fn f(x)"), "{}", formatted);
    assert_eq!(code(&ker_in(&dir.0, &["fmt", "--write", "ugly.ker"])), 0);
    assert_eq!(code(&ker_in(&dir.0, &["fmt", "--check", "ugly.ker"])), 0);
    assert_eq!(std::fs::read_to_string(dir.0.join("ugly.ker")).unwrap(), formatted);
}

#[test]
fn audit_json_lists_the_capability_manifest() {
    let o = ker(&["audit", "--json", "examples/07_security_audit.ker"]);
    assert_eq!(code(&o), 0);
    let j = json_of(&o);
    assert_eq!(jint(&j, "schema_version"), 1);
    assert_eq!(jstr(&j, "tool"), "ker audit");
    // `main` only prints: the manifest names the one `Console` member it uses.
    assert_eq!(strings(jarr(&j, "program")), ["Stdout"]);
    let defs = jarr(&j, "definitions");
    let main = defs.iter().find(|d| jstr(d, "name") == "main").unwrap();
    assert_eq!(strings(jarr(main, "effects")), ["Stdout"]);
    let save = defs.iter().find(|d| jstr(d, "name") == "save_report").unwrap();
    assert_eq!(strings(jarr(save, "effects")), ["Stdout", "WriteFS"]);
    let sandbox = defs.iter().find(|d| jstr(d, "name") == "sandboxed_fs").unwrap();
    assert!(jstr(sandbox, "signature").contains("{FS, SandboxErr | e}"), "{}", jstr(sandbox, "signature"));
    let o = ker(&["audit", "examples/00_hello.ker"]);
    assert_eq!(code(&o), 0);
    assert!(stdout(&o).contains("PURE/TOTAL"), "{}", stdout(&o));
}

#[test]
fn query_json_finds_definitions_by_type_and_effect() {
    let o = ker(&["query", "--json", "(Int) -> Int", "examples/00_hello.ker"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let j = json_of(&o);
    assert_eq!(jstr(&j, "tool"), "ker query");
    let names: Vec<String> = jarr(&j, "results").iter().map(|r| jstr(r, "name")).collect();
    assert!(names.contains(&"square".to_string()), "{:?}", names);
    let o = ker(&["query", "--json", "! {Console}", "examples/07_security_audit.ker"]);
    let names: Vec<String> = jarr(&json_of(&o), "results").iter().map(|r| jstr(r, "name")).collect();
    assert!(names.contains(&"main".to_string()), "{:?}", names);
}

#[test]
fn hash_json_is_semantic_and_stable() {
    let o = ker(&["hash", "--json", "examples/00_hello.ker"]);
    assert_eq!(code(&o), 0);
    let j = json_of(&o);
    assert_eq!(jint(&j, "schema_version"), 1);
    assert_eq!(jstr(&j, "tool"), "ker hash");
    let module_hash = jstr(&j, "module_hash");
    assert_eq!(module_hash.len(), 64);
    let names: Vec<String> = jarr(&j, "definitions").iter().map(|d| jstr(d, "name")).collect();
    for n in ["square", "total", "sum_of_squares", "Shape", "area", "main"] {
        assert!(names.contains(&n.to_string()), "{} missing from {:?}", n, names);
    }
    for d in jarr(&j, "definitions") {
        assert_eq!(jstr(d, "def_digest").len(), 64);
        assert_eq!(jstr(d, "dep_digest").len(), 64);
    }
    // Comments and layout change the source digest but not the semantic hash.
    let dir = TempDir::new("hash");
    dir.write("copy.ker", &format!("// a new comment\n\n{}", read_example("00_hello")));
    let j2 = json_of(&ker_in(&dir.0, &["hash", "--json", "copy.ker"]));
    assert_eq!(jstr(&j2, "module_hash"), module_hash);
    assert_ne!(jstr(&j2, "source_digest"), jstr(&j, "source_digest"));
}

#[test]
fn graph_json_has_nodes_edges_and_recursion() {
    let o = ker(&["graph", "--json", "examples/05_reverse_fbip.ker"]);
    assert_eq!(code(&o), 0);
    let j = json_of(&o);
    assert_eq!(jstr(&j, "tool"), "ker graph");
    let nodes = jarr(&j, "nodes");
    assert_eq!(jint(&j, "node_count") as usize, nodes.len());
    let edges: usize = nodes.iter().map(|n| jarr(n, "deps").len()).sum();
    assert_eq!(jint(&j, "edge_count") as usize, edges);
    let node = |name: &str| nodes.iter().find(|n| jstr(n, "name") == name).unwrap_or_else(|| panic!("no node {}", name));
    assert_eq!(node("build_list").get("recursive"), Some(&Json::Bool(true)));
    assert_eq!(node("reverse").get("recursive"), Some(&Json::Bool(false)));
    assert!(strings(jarr(node("reverse"), "deps")).contains(&"reverse_acc".to_string()));
    let o = ker(&["graph", "examples/05_reverse_fbip.ker"]);
    assert!(stdout(&o).contains("-> "), "{}", stdout(&o));
}

#[test]
fn iface_prints_signatures_only() {
    let o = ker(&["iface", "examples/00_hello.ker"]);
    assert_eq!(code(&o), 0);
    let s = stdout(&o);
    assert!(s.contains("fn square(x: a) -> a where Mul[a]"), "{}", s);
    assert!(s.contains("fn total(xs: Array[Int]) -> Int"), "{}", s);
    assert!(s.contains("fn main() -> Unit ! {Console}"), "{}", s);
    assert!(!s.contains("fold("), "bodies leaked into the interface:\n{}", s);
}

#[test]
fn cli_exit_codes_distinguish_errors_usage_and_traps() {
    let dir = TempDir::new("exit");
    dir.write("bad.ker", "fn main() -> Unit ! {Console} {\n  println(1 + \"a\")\n}\n");
    let o = ker_in(&dir.0, &["run", "bad.ker"]);
    assert_eq!(code(&o), 1);
    assert!(stderr(&o).contains("nothing was run"), "{}", stderr(&o));
    assert_eq!(code(&ker_in(&dir.0, &["check", "bad.ker"])), 1);
    dir.write("trap.ker", "fn main() -> Unit ! {Console} {\n  println(show([1][3]))\n}\n");
    assert_eq!(code(&ker_in(&dir.0, &["run", "trap.ker"])), 3);
    assert_eq!(code(&ker(&["run"])), 2, "missing file argument");
    assert_eq!(code(&ker(&["run", "--bogus", "examples/00_hello.ker"])), 2, "unknown option");
    assert_eq!(code(&ker(&["run", "no/such/file.ker"])), 2, "unreadable file");
    assert_eq!(code(&ker(&["frobnicate"])), 2, "unknown command");
    let o = ker(&["--version"]);
    assert_eq!(code(&o), 0);
    assert!(stdout(&o).starts_with("ker "), "{}", stdout(&o));
    let o = ker(&["run", "--eval", "examples/00_hello.ker"]);
    assert_eq!(code(&o), 0);
    assert_eq!(stdout(&o), EXAMPLE_OUTPUT[0].1);
}

// ---------------------------------------------------------------------------
// REPL

fn repl_session(lines: &[&str]) -> String {
    let input = format!("{}\n", lines.join("\n"));
    let mut out = Vec::new();
    let code = repl::run_session(&mut input.as_bytes(), &mut out, SessionOptions { real_io: false, prompts: false, banner: false });
    assert_eq!(code, 0);
    String::from_utf8(out).unwrap()
}

#[test]
fn repl_evaluates_expressions_with_their_types() {
    let out = repl_session(&["1 + 2", "\"hi\" ++ \"!\"", "[1, 2, 3] |> map(fn(x) { x * 10 })", "println(\"side effect\")", "[]"]);
    assert_eq!(out, "3 : Int\n\"hi!\" : String\n[10, 20, 30] : Array[Int]\nside effect\n[] : Array[a]\n");
}

#[test]
fn repl_impl_replaces_the_impl_with_the_same_head() {
    // An `impl` replaces an earlier one for the same trait and the same
    // type, however its type variables are named and whether the type is
    // written through an alias, as redefining a `fn` replaces it.
    let out = repl_session(&[
        "struct Box[a] { v: a }",
        "impl Show[Box[a]] where Show[a] { fn show(self: Box[a]) -> String = \"A:\" ++ show(self.v) }",
        "impl Show[Box[b]] where Show[b] { fn show(self: Box[b]) -> String = \"B:\" ++ show(self.v) }",
        "show(Box { v: 1 })",
        "struct Wrap { x: Int }",
        "alias W = Wrap",
        "impl Show[Wrap] { fn show(self: Wrap) -> String = \"A\" }",
        "impl Show[W] { fn show(self: W) -> String = \"B\" }",
        "show(Wrap { x: 1 })",
        "impl Show[Box[Int]] { fn show(self: Box[Int]) -> String = \"C\" }",
    ]);
    assert!(out.contains("defined impl Show[Wrap]\n") && !out.contains("impl impl"), "{out}");
    assert!(out.contains("\"B:1\" : String"), "a renamed impl must replace the old one:\n{out}");
    assert!(out.contains("\"B\" : String"), "an impl through an alias must replace the old one:\n{out}");
    // A head that only overlaps (an instance of the generic one) is not the
    // same impl: it is still refused, and it is the only refusal.
    assert_eq!(out.matches("Two impls of `Show` overlap").count(), 1, "only the overlapping impl may be refused:\n{out}");
}

#[test]
fn repl_accumulates_and_replaces_declarations() {
    let out = repl_session(&[
        "let x = 40 + 2",
        "fn double(n) { n * 2 }",
        "double(x)",
        "fn double(n) { n * 3 }",
        "double(x)",
        "type Shape = Circle(Float) | Rect(Float, Float)",
        "fn area(s) {",
        "  match s {",
        "    Circle(r) => 3.0 * r * r,",
        "    Rect(w, h) => w * h,",
        "  }",
        "}",
        "area(Rect(2.0, 3.0))",
        "let y = 1; y + x",
    ]);
    let expected = "x : Int = 42\n\
                    defined fn double(n: Int) -> Int\n\
                    84 : Int\n\
                    redefined fn double(n: Int) -> Int\n\
                    126 : Int\n\
                    defined type Shape\n\
                    defined fn area(s: Shape) -> Float\n\
                    6.0 : Float\n\
                    43 : Int\n";
    assert_eq!(out, expected);
}

#[test]
fn repl_type_command_shows_types_and_effects_without_running() {
    let out = repl_session(&["fn double(n) { n * 2 }", ":type double", ":t map", ":type println(\"never printed\")", ":type double(4) + 1"]);
    assert_eq!(
        out,
        "defined fn double(n: Int) -> Int\n\
         fn double(n: Int) -> Int\n\
         fn map(xs: Array[a], f: (a) -> b ! e) -> Array[b] ! e\n\
         println(\"never printed\") : Unit ! {Stdout}\n\
         double(4) + 1 : Int\n"
    );
}

#[test]
fn repl_errors_point_at_what_the_user_typed() {
    let out = repl_session(&["1 + \"a\"", "nope", "int::quot(1, 0)", "fn main() { 1 }"]);
    assert!(out.contains("-- TYPE MISMATCH"), "{}", out);
    assert!(out.contains("<input>:1:5"), "{}", out);
    assert!(out.contains("1 | 1 + \"a\""), "{}", out);
    assert!(out.contains("I can't find a variable or function named `nope`."), "{}", out);
    assert!(out.contains("(trap category: arithmetic, code: E_TRAP_DIV_ZERO)"), "{}", out);
    assert!(out.contains("1 | int::quot(1, 0)"), "{}", out);
    assert!(out.contains("no need for `fn main`"), "{}", out);
    assert!(!out.contains("<repl>"), "synthesized locations leaked:\n{}", out);
    // A session `var` is rewritten for the compiler; its errors still quote
    // the user's line.
    let out = repl_session(&["var n = 1", "n = n + \"a\"", "n += \"b\"", "var m: String = 3", "var n = n + \"c\""]);
    for (line, col) in [("n = n + \"a\"", 9), ("n += \"b\"", 6), ("var m: String = 3", 17), ("var n = n + \"c\"", 13)] {
        assert!(out.contains(&format!("1 | {line}\n")) && out.contains(&format!("<input>:1:{col}\n")), "{line}:\n{out}");
    }
    assert!(!out.contains("let n") && !out.contains("__ker_repl"), "rewritten source leaked:\n{out}");
}

#[test]
fn repl_parse_errors_in_a_var_line_or_an_assignment_point_at_the_fault() {
    let out = repl_session(&["var x = )", "var w = 1 1", "var ok = 1", "ok = )", "ok += 1 1", "ok[0] = (1 1)", "ok"]);
    let faults: Vec<(&str, &str)> = out.split("-- PARSE ---").skip(1).map(|d| (d.lines().next().unwrap().rsplit(' ').next().unwrap(), d.lines().nth(2).unwrap())).collect();
    assert_eq!(
        faults,
        [
            ("<input>:1:9", "I was expecting an expression, but found `)`."),
            ("<input>:1:11", "I was expecting a newline or `;` after this `var`, but found the number `1`."),
            ("<input>:1:6", "I was expecting an expression, but found `)`."),
            ("<input>:1:9", "I was expecting a newline or `;` after this assignment, but found the number `1`."),
            ("<input>:1:12", "I was expecting `)` to close the parentheses, but found the number `1`."),
        ],
        "{out}"
    );
    assert!(out.ends_with("1 : Int\n"), "{out}");
    // A `var` or an assignment that stops short waits for its value.
    assert!(Repl::needs_more("var x =") && Repl::needs_more("ok += "));
    let out = repl_session(&["var x =", "  1", "x =", "  x + 1", "var y =", "", "x"]);
    assert!(out.contains("x : Int = 2\n") && out.contains("I was expecting an expression, but found the end of the file.") && out.ends_with("2 : Int\n"), "{out}");
}

#[test]
fn audit_and_iface_list_every_let_of_a_file_and_no_repl_snapshot() {
    let dir = TempDir::new("audit-lets");
    dir.write("lets.ker", "let __ker_repl_snap_0 = fn() { read_file(\"a\") }\nlet plain = fn() { read_file(\"a\") }\nfn main() { println(\"x\") }\n");
    for cmd in ["audit", "iface"] {
        let o = ker_in(&dir.0, &[cmd, "lets.ker"]);
        assert!(stdout(&o).contains("plain") && stdout(&o).contains("__ker_repl_snap_0"), "{cmd}: {}", stdout(&o));
    }
    // A session keeps the values its constants read before an update; they
    // are not the user's definitions.
    let out = repl_session(&["var n = 1", "let m = n", "n = n + 1", "(m, n)", ":audit", ":iface", ":list", "let k: Int = ?h"]);
    assert!(out.contains("(1, 2) : (Int, Int)\n") && !out.contains("snap"), "{out}");
}

#[test]
fn repl_explains_unhandled_effects_and_holes() {
    let out = repl_session(&["effect Ask {", "  ask() -> Int,", "}", "ask() + 1", "handle ask() + 1 {", "  ask() => resume(41),", "}", "?answer + 1"]);
    assert!(out.contains("defined effect Ask\n"), "{}", out);
    assert!(out.contains("this expression performs `Ask` but nothing handles it"), "{}", out);
    assert!(out.contains("\n42 : Int\n"), "{}", out);
    assert!(out.contains("-- HOLE ?answer <input>:1:1"), "{}", out);
    assert!(out.contains("goal:    Int"), "{}", out);
    assert!(!out.contains("main() : Int"), "the synthesized main must not be a hole candidate:\n{}", out);
}

#[test]
fn repl_rejects_a_broken_definition_and_keeps_the_old_one() {
    let out = repl_session(&["fn f(x: Int) -> Int { x + 1 }", "fn f(x: Int) -> Int { x ++ \"a\" }", "f(1)"]);
    assert!(out.contains("nothing was defined"), "{}", out);
    assert!(out.ends_with("2 : Int\n"), "{}", out);
}

#[test]
fn repl_commands_list_test_audit_iface_reset_and_quit() {
    let out = repl_session(&[
        ":list",
        "fn inc(n: Int) -> Int { n + 1 }",
        "test \"inc works\" { assert inc(1) == 2 }",
        ":list",
        ":test",
        ":iface",
        ":audit",
        ":nonsense",
        ":reset",
        "inc(1)",
        ":quit",
        "1 + 1",
    ]);
    assert!(out.starts_with("(nothing defined yet)\n"), "{}", out);
    assert!(out.contains("defined test \"inc works\" (run it with :test)"), "{}", out);
    assert!(out.contains("fn inc(n: Int) -> Int { n + 1 }\n\ntest \"inc works\""), "{}", out);
    assert!(out.contains("ok    test \"inc works\""), "{}", out);
    assert!(out.contains("1 passed, 0 failed"), "{}", out);
    assert!(out.contains("fn inc(n: Int) -> Int\n"), "{}", out);
    assert!(out.contains("PURE/TOTAL"), "{}", out);
    assert!(out.contains("unknown command `:nonsense`"), "{}", out);
    assert!(out.contains("forgot 2 definition(s)"), "{}", out);
    assert!(out.contains("named `inc`"), "{}", out);
    assert!(!out.contains("2 : Int"), ":quit must stop the session:\n{}", out);
}

#[test]
fn repl_load_adds_a_files_declarations_and_skips_main() {
    let path = example_path("01_bank_effects");
    let out = repl_session(&[&format!(":load {}", path.display()), "atomic([\"alice\": 10], 50)", ":test"]);
    assert!(out.contains("(skipped `fn main`"), "{}", out);
    assert!(out.contains("defined fn transfer(from: String, to: String, amount: Int) -> Unit ! {Fail, Store}"), "{}", out);
    assert!(out.contains("Err(\"overdraft: alice\") : Result[Dict[String, Int], String]"), "{}", out);
    assert!(out.contains("1 passed, 0 failed"), "{}", out);
}

#[test]
fn repl_session_vars_types_assignments_and_isolation() {
    // Type annotations checked, `;` in blocks/strings accepted, `n = n + 1` works.
    let out = repl_session(&[
        "var bad: Int = \"oops\"",
        "bad",
        "var y = { let a = 1; a + 2 }",
        "var s = \"a;b\"",
        "var n = 1",
        "n = n + 1",
        "(y, s, n)",
    ]);
    assert!(out.contains("TYPE MISMATCH"), "type annotation must be checked:\n{out}");
    assert!(out.contains("named `bad`"), "failed var must not be defined:\n{out}");
    assert!(out.contains("y : Int = 3\n"), "{out}");
    assert!(out.contains("s : String = \"a;b\"\n"), "{out}");
    assert!(out.contains("n : Int = 2\n"), "{out}");
    assert!(out.contains("(3, \"a;b\", 2) : (Int, String, Int)\n"), "{out}");

    // No `v` capture, no retroactive `let` mutation, and an immutable `let`.
    let out = repl_session(&[
        "var v = 10",
        "var a = 1",
        "let b = a",
        "a += v",
        "(a, b)",
        "let c = 10",
        "c = 20",
        "c",
    ]);
    assert!(out.contains("a : Int = 11\n"), "x += v must not capture v:\n{out}");
    assert!(out.contains("(11, 1) : (Int, Int)\n"), "mutating var a must not mutate let b:\n{out}");
    assert!(!out.contains("c : Int = 20"), "immutable let must reject assignment:\n{out}");
    assert!(out.ends_with("10 : Int\n"), "c must remain 10:\n{out}");

    // A `var` may take over a `let` of the same name and read its value;
    // constants computed from the `let` keep the value they saw.
    let out = repl_session(&["let x = 100", "let y = x", "var x = x + 1", "(x, y)"]);
    assert!(out.contains("x : Int = 101\n") && out.ends_with("(101, 100) : (Int, Int)\n"), "{out}");

    // A value read in a string, or by a `var` updated since, stays too.
    let out = repl_session(&["var x = 1", "let s = \"x={x}\"", "var y = x", "y += 1", "x = 9", "(s, y, x)"]);
    assert!(out.ends_with("(\"x=1\", 2, 9) : (String, Int, Int)\n"), "{out}");

    // An update whose value traps defines nothing.
    let out = repl_session(&["var z = 1", "z = int::quot(z, 0)", "z"]);
    assert!(out.contains("E_TRAP_DIV_ZERO") && out.contains("nothing was defined") && out.ends_with("1 : Int\n"), "{out}");

    // A doc comment with `=`, and `///` and a tab before `var`.
    let out = repl_session(&[
        "/// p = q\nvar d = 5",
        "d += 1",
        ":doc d",
        "var\tm = 7",
        "m",
    ]);
    assert!(out.contains("d : Int = 6\n"), "{out}");
    assert!(out.contains("p = q"), ":doc d must preserve doc comment:\n{out}");
    assert!(out.contains("m : Int = 7\n"), "{out}");
    assert!(out.ends_with("7 : Int\n"), "{out}");

    // >128 compound updates must stay flat (no MAX_PARSE_DEPTH blowup).
    let mut lines: Vec<String> = vec!["var k = 0".into()];
    for _ in 0..140 {
        lines.push("k += 1".into());
    }
    lines.push("k".into());
    let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
    let out = repl_session(&refs);
    assert!(out.ends_with("140 : Int\n"), "140 updates should succeed:\n{}", &out[out.len().saturating_sub(300)..]);
}

#[test]
fn repl_preserves_distinct_uses_and_intra_file_duplicates() {
    // Multiple `use` statements from the same module must
    // not clobber each other (both interactively and via `:load`).
    let dir = TempDir::new("repl-distinct-uses");
    let use_file = dir.write(
        "uses.ker",
        "use std::list::{List, Cons}\nuse std::list::{Nil}\npub fn one_elem() -> List[Int] = Cons(1, Nil)\n",
    );
    let out = repl_session(&[&format!(":load {}", use_file.display()), "one_elem()"]);
    assert!(!out.contains("error(s)"), "multi-use :load must succeed:\n{out}");
    assert!(out.contains("Cons(1, Nil) : List[Int]\n"), "{out}");

    let out = repl_session(&["use std::list::{List, Cons}", "use std::list::{Nil}", "Cons(1, Nil)"]);
    assert!(out.contains("Cons(1, Nil) : List[Int]\n"), "interactive multi-use must succeed:\n{out}");

    // `:load` refuses a file that defines a name twice.
    let dup_fn = dir.write("dup_fn.ker", "fn f() -> Int = 1\nfn f() -> Int = 2\n");
    let out = repl_session(&[&format!(":load {}", dup_fn.display()), "f()"]);
    assert!(out.contains("nothing was defined"), "duplicate fn in file must fail :load:\n{out}");
    assert!(out.contains("named `f`"), "f must not be defined after failed :load:\n{out}");

    let dup_test = dir.write("dup_test.ker", "test \"t\" { assert(false) }\ntest \"t\" { assert(true) }\n");
    let out = repl_session(&[&format!(":load {}", dup_test.display()), ":test"]);
    assert!(out.contains("-- DUPLICATE"), "duplicate test in file must fail :load:\n{out}");
    assert!(out.contains("no tests defined yet"), "{out}");
}

#[test]
fn repl_rolls_back_shadowing_definition_that_breaks_existing_constant() {
    // A brand-new `fn abs` shadowing a prelude function used
    // by `let k = abs(-5)` must be rolled back.
    let out = repl_session(&["let k = abs(-5)", "fn abs(x: Int) -> Int = 1 % 0", "1 + 1", "k"]);
    assert!(out.contains("E_TRAP_DIV_ZERO"), "{out}");
    assert!(out.contains("nothing was defined"), "{out}");
    assert!(out.ends_with("2 : Int\n5 : Int\n"), "session must remain usable after rollback:\n{out}");
}

#[test]
fn repl_test_enforces_vacuous_guarded_laws_and_runs_itest_on_real_host() {
    // `:test`, like `ker test`, fails a vacuous guarded law and runs an
    // `itest` on the real host.
    let dir = TempDir::new("repl-test-laws");
    let marker = dir.write("marker.txt", "hello");
    let src = format!(
        "trait V[a] {{\n  fn p(x: a) -> Int\n  law l(x: a) requires (x != x) {{ p(x) == p(x) }}\n}}\n\
         impl V[Int] {{ fn p(x: Int) -> Int = x }}\n\
         itest \"live\" {{\n  match read_file(\"{}\") {{\n    Ok(s) => assert(s == \"hello\"),\n    Err(_) => assert(false),\n  }}\n}}\n",
        marker.display()
    );
    let file = dir.write("laws.ker", &src);
    let out = repl_session(&[&format!(":load {}", file.display()), ":test"]);
    assert!(out.contains("ok    test \"live\""), "itest must run on real host:\n{out}");
    assert!(out.contains("FAIL  law V[Int]::l"), "vacuous guarded law must fail:\n{out}");
    assert!(out.contains("E_PROP_VACUOUS"), "{out}");
}

#[test]
fn iface_prints_built_in_bounds_and_divergence_carried_from_a_parameter() {
    let dir = TempDir::new("iface-bounds");
    let file = dir.write(
        "bounds.ker",
        "fn safe(h) { match isolate::run(h) { Ok(v) => v, Err(_) => 0 } }\n\
         fn plain(n: Int) -> Int { safe(fn() { n + 1 }) }\n\
         fn two(a, b) { safe(a) + safe(b) }\n\
         fn apply(f, x) { f(x) }\n\
         fn same(x, y) { x == y }\n\
         fn send_it(xs, f) { par_map(xs, f) }\n\
         fn pure_user(f: () -> Int ! e) -> Int ! e where Pure[e] { f() }\n\
         pub fn sendit(xs: Array[a], f: (a) -> b) -> Array[b] ! {Diverge} where Send[a], Send[b] { par_map(xs, f) }\n\
         fn main() ! {Console, Diverge} { println(show(plain(1))) }\n",
    );
    let o = ker_in(&dir.0, &["iface", file.to_str().unwrap()]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let txt = stdout(&o);
    for want in [
        "\nfn safe(h: () -> Int ! e) -> Int ! e1 where Pure[e], Send[() -> Int ! e]\n  // may diverge if the function given as `h` may\n\n",
        "\nfn two(a: () -> Int ! e, b: () -> Int ! e1) -> Int ! e2 where Pure[e], Send[() -> Int ! e], Pure[e1], Send[() -> Int ! e1]\n  // may diverge if the function given as `a` or `b` may\n\n",
        "\nfn send_it(xs: Array[a], f: (a) -> b ! e) -> Array[b] ! e1 where Pure[e], Send[a], Send[b], Send[(a) -> b ! e]\n  // may diverge if the function given as `f` may\n\n",
        // Trait bounds come first; a written bound is printed as written.
        "\nfn same(x: a, y: a) -> Bool where Eq[a]\n\n",
        "\nfn pure_user(f: () -> Int ! e) -> Int ! e where Pure[e]\n\n",
        "\npub fn sendit(xs: Array[a], f: (a) -> b ! {Diverge}) -> Array[b] ! {Diverge} where Send[a], Send[b]\n\n",
        // No built-in bound, no `where`.
        "\nfn plain(n: Int) -> Int\n\n",
        "\nfn apply(f: (a) -> b ! e, x: a) -> b ! e\n\n",
    ] {
        assert!(txt.contains(want), "missing {want:?} in:\n{txt}");
    }
}

#[test]
fn iface_includes_structs_and_row_aliases_and_hides_synthetic_defaults() {
    // `ker iface` (text & `--json`)
    // includes `struct` and `row` aliases and omits `$default:` helpers.
    let dir = TempDir::new("iface-structs");
    let file = dir.write(
        "iface.ker",
        "pub alias R = {Stdout}\npub struct S { x: Int = 1 }\npub fn f(s: S, d: Int = 2) -> Int = s.x + d\n",
    );
    let o_text = ker_in(&dir.0, &["iface", file.to_str().unwrap()]);
    assert_eq!(code(&o_text), 0, "{}", stderr(&o_text));
    let txt = stdout(&o_text);
    assert!(txt.contains("pub alias R = {Stdout}"), "missing row alias in iface text:\n{txt}");
    assert!(txt.contains("pub struct S { x: Int = 1 }"), "missing struct in iface text:\n{txt}");
    assert!(!txt.contains("$default:"), "synthetic default leaked into iface text:\n{txt}");

    let o_json = ker_in(&dir.0, &["iface", "--json", file.to_str().unwrap()]);
    assert_eq!(code(&o_json), 0, "{}", stderr(&o_json));
    let j = json_of(&o_json);
    let names: Vec<(String, String)> = jarr(&j, "items")
        .iter()
        .map(|it| (jstr(it, "name"), jstr(it, "kind")))
        .collect();
    assert!(names.iter().any(|(n, k)| n == "R" && k == "alias"), "missing row alias in iface --json: {names:?}");
    assert!(names.iter().any(|(n, k)| n == "S" && k == "type"), "missing struct in iface --json: {names:?}");
    assert!(names.iter().any(|(n, k)| n == "f" && k == "fn"), "missing fn in iface --json: {names:?}");
    assert!(names.iter().all(|(n, _)| !n.starts_with('$')), "synthetic default leaked into iface --json: {names:?}");

    // LSP documentSymbol: `$default:` helpers must not appear.
    let mut db = ker::ide::kerd::KerdDb::new();
    let uri = format!("file://{}", file.display());
    db.set_file(uri.clone(), std::fs::read_to_string(&file).unwrap());
    let syms = db.symbols(&uri);
    assert!(syms.iter().all(|s| !s.name.starts_with('$')), "synthetic default leaked into LSP symbols: {syms:?}");
}

#[test]
fn repl_flow_and_multiline_detection() {
    let mut r = Repl::new();
    let mut out = Vec::new();
    assert_eq!(r.submit(":help", &mut out), Flow::Continue);
    assert!(String::from_utf8_lossy(&out).contains(":type <expr>"));
    assert_eq!(r.submit(":q", &mut out), Flow::Quit);
    assert!(Repl::needs_more("fn f(x) {"));
    assert!(Repl::needs_more("[1, 2,"));
    assert!(Repl::needs_more("1 +"));
    assert!(Repl::needs_more("\"unterminated"));
    assert!(!Repl::needs_more("1 + 2"));
    assert!(!Repl::needs_more(":type 1 +"));
    assert!(!Repl::needs_more("fn f(x) { x }"));
    assert!(!Repl::needs_more("1 + )"), "a stray closer is an error to report, not a reason to wait");
    // A multi-line declaration whose first line is complete on its own.
    let out = repl_session(&["fn safe_div(a: Int, b: Int) -> Int", "  requires b != 0", "{", "  int::quot(a, b)", "}", "safe_div(10, 2)"]);
    assert_eq!(out, "defined fn safe_div(a: Int, b: Int) -> Int\n5 : Int\n");
}

#[test]
fn repl_binary_reads_piped_stdin() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_ker")).arg("repl").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    {
        use std::io::Write;
        let stdin = child.stdin.as_mut().unwrap();
        stdin.write_all(b"let base = 7\nbase * 6\nprintln(\"from the repl\")\n:quit\n").unwrap();
    }
    let o = child.wait_with_output().unwrap();
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert_eq!(stdout(&o), "base : Int = 7\n42 : Int\nfrom the repl\n");
}

// ---------------------------------------------------------------------------
// Review findings C1–C3 and C5–C10 (REVIEW_FINDINGS.md), plus the runtime
// halves of A5 and A11.

/// A multi-shot handler: since v0.3 the native back end runs it (eval parity).
const MULTI_SHOT_SRC: &str = "effect Choose {\n  multi choose() -> Bool,\n}\n\nfn all(body: () -> Int ! {Choose}) -> Array[Int] {\n  handle body() {\n    return(x) => [x],\n    choose() => resume(true) ++ resume(false),\n  }\n}\n\nfn main() -> Unit ! {Console} {\n  println(show(all(fn() { if choose() { 1 } else { 2 } })))\n}\n";

#[test]
fn c1_a_global_read_before_initialization_traps_instead_of_reading_unit() {
    // The checker rejects such programs (E_CYCLIC_CONSTANT); forge the IR to
    // reach the evaluator's own guard.
    let (_c, mut p) = compile("let a: Int = 1\nlet b: Int = a + 1\nfn main() -> Int { b }\n");
    let gid = |p: &Program, n: &str| p.globals.iter().find(|g| g.name == n || g.name.ends_with(&format!("::{}", n))).unwrap_or_else(|| panic!("no global {}", n)).clone();
    let (a, b) = (gid(&p, "a"), gid(&p, "b"));
    p.functions[a.init.index()].body = ker::core_ir::IrExpr::Atom(ker::core_ir::Atom::Global(b.id));
    let e = eval::run_main_with(&p, &mut CaptureHost::new()).expect_err("reading `b` before it is initialized must trap");
    assert_eq!(e.code, "E_TRAP_UNINIT_GLOBAL", "{}", e);
    assert_eq!(e.category.as_str(), "internal");
    assert!(e.message.contains("`b`"), "{}", e.message);

    let dir = TempDir::new("c1");
    dir.write("cyc.ker", "let a: Int = a\n\nfn main() -> Unit ! {Console} {\n  println(show(a))\n}\n");
    let o = ker_in(&dir.0, &["run", "cyc.ker"]);
    assert_eq!(code(&o), 1, "{}", stderr(&o));
    assert!(stdout(&o).is_empty(), "nothing may run: {}", stdout(&o));
    assert!(stderr(&o).contains("CYCLIC CONSTANT"), "{}", stderr(&o));
}

#[test]
fn c2_generators_use_least_fixed_point_inhabitability() {
    // A finite constructor beside one that can never finish.
    let r = run_tests_src("type Loop = Next(Loop)\ntype Fine = Yes | Nope(Loop)\n\ntest \"always\" (x: Fine) {\n  x == Yes\n}\n", 42);
    assert!(r.ok(), "{}", r.render(&[], None));
    assert_eq!(r.outcomes[0].samples_run, eval::DEFAULT_SAMPLES);

    // Mutual recursion with a base case two types away: generation
    // terminates, and shrinking never grows a value.
    let src = "type A = Aa(B) | Az\ntype B = Bb(A)\n\nfn depth(a: A) -> Int {\n  match a {\n    Az => 0,\n    Aa(Bb(x)) => 1 + depth(x),\n  }\n}\n\ntest \"shallow\" (x: A) {\n  depth(x) < 3\n}\n\ntest \"finite\" (x: A) {\n  depth(x) >= 0\n}\n";
    let r = run_tests_src(src, 42);
    let shallow = r.outcomes.iter().find(|o| o.name == "shallow").unwrap();
    let cx = shallow.counterexample.as_ref().expect("depth 3 values exist");
    assert_eq!(cx.shrunk_counterexample, vec!["Aa(Bb(Aa(Bb(Aa(Bb(Az))))))".to_string()], "the minimal failing value");
    assert!(r.outcomes.iter().find(|o| o.name == "finite").unwrap().passed);

    // No finite value at all: a clean E_PROP_GEN, not a hang.
    let r = run_tests_src("type A = Aa(B)\ntype B = Bb(A)\n\ntest \"never\" (x: A) {\n  true\n}\n", 42);
    let e = r.outcomes[0].error.as_ref().expect("generation must fail");
    assert_eq!(e.code, "E_PROP_GEN");
    assert!(e.message.contains("finite"), "{}", e.message);
    assert_eq!(r.outcomes[0].samples_run, 0);

    // Generic recursion stays generatable.
    let r = run_tests_src("type Rose[a] = Rose(a, Array[Rose[a]])\n\nfn size(t: Rose[Int]) -> Int ! {Div} {\n  match t {\n    Rose(_, kids) => 1 + fold(kids, 0, fn(acc, k) { acc + size(k) }),\n  }\n}\n\ntest \"positive\" (t: Rose[Int]) {\n  size(t) >= 1\n}\n", 7);
    assert!(r.ok(), "{}", r.render(&[], None));
}

#[test]
fn c3_native_options_imply_native_and_bad_arguments_are_usage_errors() {
    let dir = TempDir::new("c3");
    dir.write("multi.ker", MULTI_SHOT_SRC);
    dir.write("bad.ker", "fn main() -> Unit ! {Console} {\n  println(1 + \"a\")\n}\n");

    // A closure capturing a linear Dir: still refused natively.
    dir.write(
        "dircap.ker",
        "fn main() -> Unit ! {Console, FS} {\n  let r = attempt(fn() {\n    fs::open_read_dir(\".\", fn(d) {\n      let f = fn() { d.read_at(\"dircap.ker\") }\n      match f() { Ok(_) => 1, Err(_) => 2 }\n    })\n  })\n  println(show(r))\n}\n",
    );

    // --native-only alone selects the native back end, which runs multi-shot
    // handlers natively since v0.3 ...
    let o = ker_in(&dir.0, &["run", "--native-only", "multi.ker"]);
    assert_eq!(code(&o), 0, "stdout:\n{}\nstderr:\n{}", stdout(&o), stderr(&o));
    assert_eq!(stdout(&o), "[1, 2]\n");
    assert!(!stderr(&o).contains("falling back"), "{}", stderr(&o));
    // ... and refuses what it cannot compile instead of silently running the evaluator.
    let o = ker_in(&dir.0, &["run", "--native-only", "dircap.ker"]);
    assert_eq!(code(&o), 1, "stdout:\n{}\nstderr:\n{}", stdout(&o), stderr(&o));
    assert!(stdout(&o).is_empty(), "{}", stdout(&o));
    assert!(stderr(&o).contains("E_NATIVE_UNSUPPORTED"), "{}", stderr(&o));
    // --opt alone also selects native and fails loudly unless --allow-eval-fallback is passed.
    let o = ker_in(&dir.0, &["run", "--opt", "1", "dircap.ker"]);
    assert_eq!(code(&o), 1, "stdout:\n{}\nstderr:\n{}", stdout(&o), stderr(&o));
    assert!(stderr(&o).contains("E_NATIVE_UNSUPPORTED"), "{}", stderr(&o));
    assert!(stderr(&o).contains("--allow-eval-fallback"), "{}", stderr(&o));
    // With --allow-eval-fallback, native falls back to the reference evaluator with a note.
    let o = ker_in(&dir.0, &["run", "--opt", "1", "--allow-eval-fallback", "dircap.ker"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(stderr(&o).contains("falling back to the reference evaluator"), "{}", stderr(&o));
    assert_eq!(stdout(&o), "Ok(1)\n");

    for (args, why) in [
        (vec!["run", "--eval", "--native-only", "multi.ker"], "--eval with a native-only option"),
        (vec!["run", "--eval", "--asan", "multi.ker"], "--eval with --asan"),
        (vec!["run", "--eval", "--opt", "2", "multi.ker"], "--eval with --opt"),
        (vec!["run", "--opt", "9", "multi.ker"], "--opt out of range"),
        (vec!["run", "--opt", "x", "bad.ker"], "--opt is validated before the file is checked"),
        (vec!["build", "--opt", "4", "multi.ker"], "build --opt out of range"),
        (vec!["run", "multi.ker", "extra.ker"], "extra positional argument"),
        (vec!["check", "multi.ker", "extra.ker"], "extra positional argument"),
        (vec!["query", "(Int) -> Int", "multi.ker", "extra"], "query takes two"),
        (vec!["test", "--seed", "x", "bad.ker"], "--seed is validated before the file is checked"),
        (vec!["test", "--exact", "multi.ker"], "--exact needs --filter"),
    ] {
        let o = ker_in(&dir.0, &args);
        assert_eq!(code(&o), 2, "{}: {:?}\nstderr:\n{}", why, args, stderr(&o));
    }
}

#[test]
fn c5_query_and_test_json_report_compile_errors() {
    let dir = TempDir::new("c5");
    dir.write("bad.ker", "fn f(x: Int) -> Int {\n  x + true\n}\n");
    let o = ker_in(&dir.0, &["query", "--json", "(Int) -> Int", "bad.ker"]);
    assert_eq!(code(&o), 1, "{}", stdout(&o));
    let j = json_of(&o);
    assert_eq!(jint(&j, "schema_version"), 1);
    assert_eq!(j.get("ok").and_then(|v| v.as_bool()), Some(false));
    assert!(!jarr(&j, "diagnostics").is_empty());
    let o = ker_in(&dir.0, &["query", "(Int) -> Int", "bad.ker"]);
    assert_eq!(code(&o), 1);
    assert!(stderr(&o).contains("nothing was searched"), "{}", stderr(&o));

    let o = ker_in(&dir.0, &["test", "--json", "bad.ker"]);
    assert_eq!(code(&o), 1);
    let j = json_of(&o);
    assert_eq!(jint(&j, "schema_version"), 1);
    assert_eq!(jstr(&j, "tool"), "ker test");
    assert_eq!(jstr(&j, "phase"), "check");
    assert_eq!(j.get("ok").and_then(|v| v.as_bool()), Some(false));
    assert!(jarr(&j, "tests").is_empty());
    let diags = jarr(&j, "diagnostics");
    assert!(diags.iter().any(|d| d.get("code").and_then(|c| c.as_str()) == Some("E_TYPE_MISMATCH")), "{}", stdout(&o));
}

#[test]
fn c6_repl_rolls_back_a_redefinition_that_breaks_a_constant() {
    let out = repl_session(&["fn f(x: Int) -> Int { x + 1 }", "let k = f(1)", "fn f(x: Int) -> Int { int::quot(x, 0) }", "k", "f(5)"]);
    assert!(out.contains("a top-level constant fails to initialize; nothing was defined."), "{}", out);
    assert!(out.contains("E_TRAP_DIV_ZERO"), "{}", out);
    assert!(out.ends_with("2 : Int\n6 : Int\n"), "the old `f` and `k` are intact:\n{}", out);
}

#[test]
fn c7_build_rejects_holes_in_unreachable_functions() {
    let dir = TempDir::new("c7");
    dir.write("dead.ker", "fn unused(x: Int) -> Int {\n  ?todo\n}\n\nfn main() -> Unit ! {Console} {\n  println(\"hi\")\n}\n");
    let o = ker_in(&dir.0, &["build", "-o", "dead_bin", "dead.ker"]);
    assert_eq!(code(&o), 1, "{}", stdout(&o));
    assert!(stderr(&o).contains("CANNOT BUILD: TYPED HOLE") && stderr(&o).contains("`?todo`"), "{}", stderr(&o));
    assert!(!dir.0.join("dead_bin").exists());
    // `run` still works up to the hole (here: it is never reached).
    let o = ker_in(&dir.0, &["run", "dead.ker"]);
    assert_eq!((code(&o), stdout(&o).as_str()), (0, "hi\n"));
}

#[test]
fn c8_replay_selects_exactly_one_prop() {
    let dir = TempDir::new("c8");
    dir.write("p.ker", "test \"one\" (x: Int) {\n  x < 5\n}\n\ntest \"one more\" (x: Int) {\n  x > -5\n}\n");
    let o = ker_in(&dir.0, &["test", "--json", "p.ker"]);
    let j = json_of(&o);
    let tests = jarr(&j, "tests");
    let one = tests.iter().find(|t| jstr(t, "name") == "one").unwrap();
    let replay = jstr(one.get("counterexample").unwrap(), "replay_cmd");
    assert!(replay.contains("--exact --filter one "), "{}", replay);
    let words = shell_words(&replay);
    assert_eq!(&words[..2], &["ker", "test"]);
    let mut args: Vec<&str> = words[2..].iter().map(|s| s.as_str()).collect();
    args.insert(0, "--json");
    let o = ker_in(&dir.0, &[&["test"][..], &args[..]].concat());
    let j = json_of(&o);
    let names: Vec<String> = jarr(&j, "tests").iter().map(|t| jstr(t, "name")).collect();
    assert_eq!(names, vec!["one".to_string()], "a substring filter would also run `one more`");
    // Substring filtering is still the default.
    let j = json_of(&ker_in(&dir.0, &["test", "--json", "--filter", "one", "p.ker"]));
    assert_eq!(jarr(&j, "tests").len(), 2);

    // The REPL prints a replay hint that works inside the session.
    let out = repl_session(&["test \"one\" (x: Int) { x < 5 }", "test \"one more\" (x: Int) { x > -5 }", ":test"]);
    let hint = out.lines().find(|l| l.contains("replay: :test")).unwrap_or_else(|| panic!("no REPL replay hint:\n{}", out)).trim().trim_start_matches("replay: ").to_string();
    assert!(hint.starts_with(":test --seed 42 --exact one"), "{}", hint);
    let first = out.lines().filter(|l| l.contains("shrunk")).map(str::to_string).collect::<Vec<_>>();
    let again = repl_session(&["test \"one\" (x: Int) { x < 5 }", "test \"one more\" (x: Int) { x > -5 }", hint.as_str()]);
    assert!(again.contains("running 1 test(s)"), "{}", again);
    assert!(again.contains(&first[0]) || first.iter().any(|f| again.contains(f.as_str())), "replay reproduces the counterexample:\n{}\n---\n{}", out, again);
}

#[test]
fn c9_dict_counterexamples_shrink_to_distinct_keys() {
    let r = run_tests_src("test \"empty\" (m: Dict[Int, Int]) {\n  dict::len(m) == 0\n}\n", 42);
    let cx = r.outcomes[0].counterexample.as_ref().expect("non-empty dicts exist");
    assert_eq!(cx.shrunk_counterexample, vec!["[0: 0]".to_string()]);
    let r = run_tests_src("test \"no big keys\" (m: Dict[Int, Bool]) {\n  dict::len(m) < 2\n}\n", 42);
    let cx = r.outcomes[0].counterexample.as_ref().expect("two-entry dicts exist");
    assert_eq!(cx.shrunk_counterexample, vec!["[0: false, 1: false]".to_string()], "keys shrink as far as distinctness allows");
}

#[test]
fn c10_native_runs_leave_nothing_in_the_temp_dir() {
    let dir = TempDir::new("c10");
    let tmp = dir.0.join("tmp");
    std::fs::create_dir_all(&tmp).unwrap();
    dir.write("hello.ker", "fn main() -> Unit ! {Console} {\n  println(\"hi\")\n}\n");
    for extra in [&[][..], &["--asan"][..]] {
        let args: Vec<&str> = [&["run", "--native"][..], extra, &["hello.ker"][..]].concat();
        let o = Command::new(env!("CARGO_BIN_EXE_ker")).args(&args).current_dir(&dir.0).env("TMPDIR", &tmp).output().unwrap();
        assert_eq!((code(&o), stdout(&o).as_str()), (0, "hi\n"), "{:?}: {}", args, stderr(&o));
        // Review S18: macOS tools may leave their own cache (`xcrun_db`) in
        // TMPDIR; only Ker's staging directories and debug bundles count.
        let left: Vec<String> = std::fs::read_dir(&tmp)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("ker-") || n.ends_with(".dSYM"))
            .collect();
        assert!(left.is_empty(), "{:?} leaked {:?}", args, left);
    }
}

/// A caller that gives up on a run often stops only the process it started,
/// with a signal that process cannot catch. The program must end with it.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_native_program_ends_with_the_ker_run_that_started_it() {
    use std::io::{BufRead, BufReader, Read};
    let dir = TempDir::new("run-ends");
    let tmp = dir.0.join("tmp");
    std::fs::create_dir_all(&tmp).unwrap();
    // Announces itself, then waits for input that never comes. It runs for
    // as long as this test holds its stdin open: it cannot end early, and it
    // cannot be left behind when the test ends.
    dir.write("waits.ker", "fn main() -> Unit ! {Console} {\n  eprintln(\"ready\")\n  let _ = read_line()\n  ()\n}\n");
    let mut ker = Command::new(env!("CARGO_BIN_EXE_ker"))
        .args(["run", "--native-only", "waits.ker"])
        .current_dir(&dir.0)
        .env("TMPDIR", &tmp)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // `Child::wait` would close stdin, and the program would then end
    // without being stopped.
    let stdin = ker.stdin.take().unwrap();
    let mut line = String::new();
    BufReader::new(ker.stderr.take().unwrap()).read_line(&mut line).unwrap();
    assert_eq!(line, "ready\n");
    ker.kill().unwrap();
    ker.wait().unwrap();
    // The program inherited stdout, and the pipe ends only when nothing
    // holds it any more.
    let mut stdout = ker.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = stdout.read_to_end(&mut Vec::new());
        let _ = tx.send(());
    });
    assert!(rx.recv_timeout(std::time::Duration::from_secs(30)).is_ok(), "the program outlived `ker run`");
    drop(stdin);
}

#[test]
fn a5_a11_runtime_contract_check_and_record_dispatch() {
    let e = trap("fn ignore(k: () -> Int) -> Int { 9 }\nfn f() -> Int\n  ensures result == 1\n{\n  with ignore;\n  1\n}\nfn main() -> Int { f() }\n");
    assert_eq!(e.category.as_str(), "contract:ensures", "{}", e);
    // v0.2a orphan rule: record-headed impls are rejected (`E_ORPHAN_IMPL`),
    // so dispatch is exercised on nominal types (positional constructors:
    // struct literals are runtime-gated until Wave 3).
    let src = "trait Pick[a] { fn pick(x: a) -> Int }\ntype X = X(Int)\ntype Y = Y(Int)\ntype XY = XY(Int, Int)\nimpl Pick[X] { fn pick(r) { 1 } }\nimpl Pick[Y] { fn pick(r) { 2 } }\nimpl Pick[XY] { fn pick(r) { match r { XY(x, y) => x + y } } }\nfn main() -> (Int, Int, Int) { (pick(Y(7)), pick(X(7)), pick(XY(30, 7))) }\n";
    assert_eq!(value(src), "(2, 1, 37)");
}

/// v0.2b Wave 2b-3: `ker build --shared` builds a shared library (PIC,
/// linked against libkerrt) and `--emit-header` / `--emit-python` write its
/// C header and Python `ctypes` wrapper.
#[test]
fn build_shared_writes_library_header_and_python() {
    let dir = TempDir::new("shared");
    dir.write("prog.ker", "fn main() -> Unit ! {Console} {\n  println(\"hi\")\n}\n");
    dir.write("lib.ker", "pub fn add(a: Int, b: Int) -> Int {\n  a + b\n}\n\npub fn scale(x: Float, k: Float) -> Float {\n  x * k\n}\n");
    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };

    // A library without `main`: every non-generic `pub` top-level function is
    // exported, with a C header and a Python `ctypes` wrapper.
    let args = ["build", "--shared", "--emit-header", "lib.h", "--emit-python", "lib.py", "-o", "liblib", "lib.ker"];
    let o = ker_in(&dir.0, &args);
    assert_eq!(code(&o), 0, "{args:?}\nstdout:\n{}\nstderr:\n{}", stdout(&o), stderr(&o));
    let lib = dir.0.join(format!("liblib.{ext}"));
    assert!(lib.exists(), "{} must be written", lib.display());
    let h = std::fs::read_to_string(dir.0.join("lib.h")).unwrap();
    assert!(h.contains("int32_t kt_export_add(KtCtx *ctx, int64_t p0, int64_t p1, int64_t *out);"), "{h}");
    assert!(h.contains("int32_t kt_export_scale(KtCtx *ctx, double p0, double p1, double *out);"), "{h}");
    assert!(h.contains("KER_EXPORT_ABI_HASH"), "{h}");
    let py = std::fs::read_to_string(dir.0.join("lib.py")).unwrap();
    assert!(py.contains("Ker module `lib`"), "{py}");
    assert!(py.contains(&format!("liblib.{ext}")), "{py}");
    assert!(py.contains("def add(self, p0: int, p1: int) -> int:"), "{py}");
    assert!(py.contains("def scale(self, p0: float, p1: float) -> float:"), "{py}");

    // A program with `main` also builds as a library (`main` is not exported).
    let o = ker_in(&dir.0, &["build", "--shared", "-o", "libprog", "prog.ker"]);
    assert_eq!(code(&o), 0, "stdout:\n{}\nstderr:\n{}", stdout(&o), stderr(&o));
    assert!(dir.0.join(format!("libprog.{ext}")).exists());

    // Binding outputs without --shared are a usage error.
    let o = ker_in(&dir.0, &["build", "--emit-header", "prog.h", "prog.ker"]);
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    assert!(stderr(&o).contains("needs --shared"), "{}", stderr(&o));
    assert!(!dir.0.join("prog.h").exists());
    let o = ker_in(&dir.0, &["build", "--emit-header"]);
    assert_eq!(code(&o), 2, "{}", stderr(&o));
}

#[test]
fn test_body_must_be_unit_and_suggests_assert() {
    // A bare non-Unit tail expression in `test` must be rejected
    // at check time with a hint suggesting `assert`.
    let c = driver::check_str("bool_tail.ker", "test \"forgot_assert\" { 1 == 2 }\n");
    assert!(!c.ok(), "expected non-Unit test body to be rejected");
    let rendered = c.render();
    assert!(rendered.contains("assert"), "expected hint suggesting `assert`:\n{rendered}");

    let c2 = driver::check_str("int_tail.ker", "test \"forgot_assert_int\" { 1 + 2 }\n");
    assert!(!c2.ok(), "expected Int test body to be rejected");
    let rendered2 = c2.render();
    assert!(rendered2.contains("assert"), "expected hint suggesting `assert`:\n{rendered2}");

    // Unit-producing test bodies still check cleanly.
    let ok = driver::check_str(
        "unit_body.ker",
        "test \"empty\" {}\ntest \"assert\" { assert(1 == 1) }\ntest \"discard\" { let _ = 1 == 2 }\ntest \"unit\" { () }\n",
    );
    assert!(ok.ok(), "valid Unit test bodies should check:\n{}", ok.render());
}

#[test]
fn return_exits_early_in_test_itest_and_prop() {
    // `return` inside `test`, `itest`, and property `test` must typecheck
    // against Unit/Bool and exit immediately rather than falling through as `()`.
    let src = r#"
struct Box { x: Int }
fn fail() -> Result[Box, String] { Err("boom") }

test "return in match arm exits before field access" {
  let b = match fail() {
    Ok(v) => v,
    Err(_) => return,
  }
  assert b.x == 42
}

test "bare return exits before assert false" {
  return
  assert false
}

itest "itest bare return exits early" {
  return
  assert false
}

test "prop return true exits before false" (x: Int) {
  return true
  false
}
"#;
    let report = run_tests_src(src, 42);
    assert!(report.ok(), "expected all early-return tests to pass:\n{}", report.render(&[], None));
    assert_eq!(report.passed(), 4);

    // Returning the wrong type inside a test or property must fail typecheck.
    let bad_test = driver::check_str("bad_ret_test.ker", "test \"bad\" { return \"not unit\" }\n");
    assert!(!bad_test.ok(), "returning String from a test must fail check");
    let bad_prop = driver::check_str("bad_ret_prop.ker", "test \"bad\" (x: Int) { return \"not bool\"; false }\n");
    assert!(!bad_prop.ok(), "returning String from a prop must fail check");
}

#[test]
fn shrinker_does_not_grow_recursive_adt_or_widen_nullary_ctor() {
    // Shrinking must not grow `Result[Node, Int]` / `Wrap[R]` into
    // a 2000-level tower or turn a nullary ctor (`Small`) into a 3-ary ctor (`Big(0, 0, 0)`).
    let src = r#"
type Node = Mk(Result[Node, Int])
type Wrap[a] = Wrap(a) | Empty
type R = MkR(Wrap[R])
type E = Big(Int, Int, Int) | Small

test "res_rec" (r: Result[Node, Int]) { false }
test "wrap_rec" (w: Wrap[R]) { false }
test "nullary_vs_3ary" (e: E) { false }
"#;
    let report = run_tests_src(src, 42);
    assert_eq!(report.outcomes.len(), 3);
    for o in &report.outcomes {
        assert!(!o.passed, "expected {} to fail", o.name);
        let cx = o.counterexample.as_ref().expect("counterexample");
        let shrunk = &cx.shrunk_counterexample[0];
        assert!(cx.shrink_steps < 50, "{} ran {} shrink steps (shrunk = {})", o.name, cx.shrink_steps, shrunk);
        match o.name.as_str() {
            "res_rec" => assert_eq!(shrunk, "Err(0)", "res_rec should shrink to Err(0), got {shrunk}"),
            "wrap_rec" => assert_eq!(shrunk, "Empty", "wrap_rec should shrink to Empty, got {shrunk}"),
            "nullary_vs_3ary" => assert_eq!(shrunk, "Small", "nullary_vs_3ary should shrink to Small, got {shrunk}"),
            other => panic!("unexpected test {other}"),
        }
    }
}

#[test]
fn replay_command_preserves_release_and_verify_proved_flags() {
    // Printed `replay:` commands must preserve `--release` and
    // `--contracts=verify-proved` in both single-file and package modes.
    let dir = TempDir::new("replay-flags");
    let file = dir.write(
        "replay.ker",
        r#"fn spec_pos(x: Int) -> Int spec requires x > 0 { x }

test "fails_only_release" (n: Int) {
  match isolate::run(fn() { spec_pos(-1) }) {
    Ok(_) => false,
    Err(_) => true,
  }
}

test "fails_always" (n: Int) { false }
"#,
    );
    let o = ker_in(&dir.0, &["test", "--seed", "42", "--release", "--exact", "--filter", "fails_only_release", "replay.ker"]);
    assert_eq!(code(&o), 1, "expected release failure:\n{}{}", stdout(&o), stderr(&o));
    let out = stdout(&o);
    let replay_line = out.lines().find(|l| l.contains("replay:")).unwrap_or_else(|| panic!("no replay line:\n{out}"));
    assert!(replay_line.contains("--release"), "replay command omitted --release:\n{replay_line}");

    let o2 = ker_in(&dir.0, &["test", "--seed", "42", "--contracts=verify-proved", "--exact", "--filter", "fails_always", file.to_str().unwrap()]);
    assert_eq!(code(&o2), 1, "expected failure:\n{}{}", stdout(&o2), stderr(&o2));
    let out2 = stdout(&o2);
    let replay2 = out2.lines().find(|l| l.contains("replay:")).unwrap_or_else(|| panic!("no replay line:\n{out2}"));
    assert!(replay2.contains("--contracts=verify-proved"), "replay command omitted --contracts=verify-proved:\n{replay2}");

    // Package mode too.
    let pkg = dir.0.join("pkg");
    std::fs::create_dir_all(pkg.join("src")).unwrap();
    std::fs::write(pkg.join("ker.toml"), "[package]\nname = \"replaypkg\"\nversion = \"0.1.0\"\nedition = \"2026\"\n").unwrap();
    std::fs::write(
        pkg.join("src/lib.ker"),
        "fn spec_pos(x: Int) -> Int spec requires x > 0 { x }\ntest \"fails_only_release\" (n: Int) {\n  match isolate::run(fn() { spec_pos(-1) }) { Ok(_) => false, Err(_) => true }\n}\n",
    )
    .unwrap();
    let po = ker_in(&dir.0, &["test", "--no-cache", "--seed", "42", "--release", "pkg"]);
    assert_eq!(code(&po), 1, "expected pkg release failure:\n{}{}", stdout(&po), stderr(&po));
    let pout = stdout(&po);
    let preplay = pout.lines().find(|l| l.contains("replay:")).unwrap_or_else(|| panic!("no pkg replay line:\n{pout}"));
    assert!(preplay.contains("--release"), "package replay omitted --release:\n{preplay}");
}

#[test]
fn proptest_generates_and_shrinks_fixed_scalars_f32_char_and_bytes() {
    // Proptest must generate and shrink I8..U64, F32, Char, Bytes
    // without E_PROP_GEN or starving Option[Bytes]/Array[F32] to None/[].
    let src = r#"
test "i8_eq" (x: I8) { x == x }
test "i16_eq" (x: I16) { x == x }
test "i32_eq" (x: I32) { x == x }
test "u8_eq" (x: U8) { x == x }
test "u16_eq" (x: U16) { x == x }
test "u32_eq" (x: U32) { x == x }
test "u64_eq" (x: U64) { x == x }
test "f32_eq" (x: F32) { x == x }
test "char_eq" (x: Char) { x == x }
test "bytes_eq" (x: Bytes) { x == x }

test "opt_bytes_not_starved" (x: Option[Bytes]) {
  match x { None => true, Some(_) => false }
}

test "arr_f32_not_starved" (xs: Array[F32]) {
  len(xs) == 0
}

test "u8_shrinks_to_bound" (x: U8) { x < 200 }
test "i8_shrinks_to_bound" (x: I8) { x > -100 }
test "u64_shrinks_to_bound" (x: U64) { x < 10 }
test "char_shows_as_character" (c: Char) { false }
"#;
    let report = run_tests_src(src, 42);
    for (name, shrunk) in [("u8_shrinks_to_bound", "200"), ("i8_shrinks_to_bound", "-100"), ("u64_shrinks_to_bound", "10"), ("char_shows_as_character", "'a'")] {
        let o = report.outcomes.iter().find(|o| o.name == name).unwrap();
        let cx = o.counterexample.as_ref().unwrap_or_else(|| panic!("{name} must fail with a counterexample: {o:?}"));
        assert_eq!(cx.shrunk_counterexample, [shrunk], "{name}");
    }
    for o in &report.outcomes {
        match o.name.as_str() {
            "u8_shrinks_to_bound" | "i8_shrinks_to_bound" | "u64_shrinks_to_bound" | "char_shows_as_character" => {}
            "opt_bytes_not_starved" | "arr_f32_not_starved" => {
                assert!(!o.passed, "{} must fail (wrapper must not starve to None/[])", o.name);
                assert!(o.error.is_none(), "{} must fail with a counterexample, not trap: {:?}", o.name, o.error);
            }
            _ => {
                assert!(o.passed, "{} should pass, got {:?}", o.name, o.error);
            }
        }
    }
}

/// A property's inputs are generated from its parameters' types, so a
/// parameter whose type still has a type variable is refused rather than
/// sampled at `()`; so is a law parameter left generic by its binding.
#[test]
fn property_parameters_need_concrete_types() {
    for src in [
        "test \"all_eq\" (x: a, y: a) { x == y }\n",
        "test \"all_eq\" (x, y) { x == y }\n",
        "test \"rev\" (xs: Array[a]) { array::reverse(array::reverse(xs)) == xs }\n",
        "effect E[s] {\n  get() -> s\n  law same(x: b) { x == x }\n}\nfn run(body: () -> r ! {E[Int] | e}) -> r ! e { handle body() { get() => resume(0) } }\ntest laws E[Int] for run\n",
    ] {
        let c = driver::check_str("poly.ker", src);
        let codes: Vec<&str> = c.user_diagnostics().filter(|d| d.is_error()).map(|d| d.code.as_str()).collect();
        assert!(codes.contains(&"E_PROP_POLY"), "{src}: {}", c.render());
    }
    let c = driver::check_str("poly.ker", "test \"all_eq\" (x: a, y: a) { x == y }\n");
    let d = c.user_diagnostics().find(|d| d.code == "E_PROP_POLY").unwrap();
    assert!(d.hint.as_deref().unwrap_or("").contains("`x: Int`"), "{}", c.render());
}

#[test]
fn repl_needs_more_handles_raw_strings_and_interpolations() {
    // Raw strings ending in `\` and interpolated strings
    // with quoted unbalanced brackets must not leave `needs_more` waiting.
    assert!(!Repl::needs_more(r##"r#"\"#"##));
    assert!(!Repl::needs_more(r##"r"\""##));
    assert!(!Repl::needs_more(r##""{ "(" ++ "x" }""##));
    assert!(Repl::needs_more(r##"r#"unterminated"##));
    assert!(Repl::needs_more(r##""{ (1 +"##));
    let out = repl_session(&[r##"r#"\"#"##, "1 + 2", r##""{ "(" ++ "x" }""##, "3 + 4"]);
    assert_eq!(out, "\"\\\\\" : String\n3 : Int\n\"(x\" : String\n7 : Int\n");
}
