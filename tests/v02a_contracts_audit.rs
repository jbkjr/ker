//! v0.2a Wave 3 Track A integration tests:
//! - Stratified contracts (`E_RECURSIVE_CONTRACT`, `spec` never assumed / never Proved,
//!   `W_VACUOUS_CONTRACT`, caller/callee blame spans)
//! - Anti-Goodhart v1.1 (repair applicability classes, honest `?hole` repairs)
//! - Honest `ker audit` (digests, termination, may_trap, debug_trace, leaf_sinks, intercepts_host)
//! - Honest CLI gates (`--strict`, `--contracts=verify-proved`, `?hole` in `ker test`,
//!   `--allow-eval-fallback` on `ker run --native`)

use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use ker::contracts::ContractStatus;
use ker::diag::Severity;
use ker::driver::{self, CheckOptions, Checked};
use ker::json::Json;
use ker::sha256;
use ker::tools;

fn check(src: &str) -> Checked {
    driver::check_str("test.ker", src)
}

fn check_opts(src: &str, opts: CheckOptions) -> Checked {
    driver::check_with(driver::load("test.ker", src, &driver::no_loader), opts)
}

fn error_codes(c: &Checked) -> Vec<String> {
    c.user_diagnostics().filter(|d| d.is_error()).map(|d| d.code.clone()).collect()
}

fn warning_codes(c: &Checked) -> Vec<String> {
    c.user_diagnostics().filter(|d| d.severity == Severity::Warning).map(|d| d.code.clone()).collect()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let id = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ker-w3a-{}-{}-{}", tag, std::process::id(), id));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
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

fn ker_in(dir: &PathBuf, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ker")).current_dir(dir).args(args).output().expect("run ker")
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn json_of(o: &Output) -> Json {
    Json::parse(&stdout(o)).unwrap_or_else(|e| panic!("invalid JSON ({}):\nstdout:\n{}\nstderr:\n{}", e, stdout(o), stderr(o)))
}

fn jstr<'a>(j: &'a Json, k: &str) -> &'a str {
    j.get(k).and_then(Json::as_str).unwrap_or_else(|| panic!("missing string `{}` in {}", k, j.to_compact()))
}

fn jbool(j: &Json, k: &str) -> bool {
    j.get(k).and_then(Json::as_bool).unwrap_or_else(|| panic!("missing bool `{}` in {}", k, j.to_compact()))
}

fn jarr<'a>(j: &'a Json, k: &str) -> &'a [Json] {
    j.get(k).and_then(Json::as_array).unwrap_or_else(|| panic!("missing array `{}` in {}", k, j.to_compact()))
}

fn strings(xs: &[Json]) -> Vec<&str> {
    xs.iter().map(|v| v.as_str().expect("string item")).collect()
}

// ---------------------------------------------------------------------------
// 1. Stratified Contracts: O(1) enforcement (`E_RECURSIVE_CONTRACT`)

#[test]
fn ordinary_contracts_reject_recursion_loops_and_on_traversals() {
    let helper = "\
total fn count_down(n: Int) -> Bool
  decreases n
{
  if n <= 0 { true } else { count_down(n - 1) }
}

total fn wrapper(n: Int) -> Bool {
  count_down(n)
}
";
    // Direct recursive call in `requires` and `ensures`.
    let c1 = check(&format!("{}fn f(n: Int) -> Int\n  requires count_down(n)\n{{\n  n\n}}\n", helper));
    assert!(error_codes(&c1).contains(&"E_RECURSIVE_CONTRACT".to_string()), "{}", c1.render());
    let d1 = c1.user_diagnostics().find(|d| d.code == "E_RECURSIVE_CONTRACT").unwrap();
    assert!(d1.hint.as_deref().is_some_and(|h| h.contains("spec requires")), "{:?}", d1.hint);

    let c2 = check(&format!("{}fn f(n: Int) -> Int\n  ensures count_down(result)\n{{\n  n\n}}\n", helper));
    assert!(error_codes(&c2).contains(&"E_RECURSIVE_CONTRACT".to_string()), "{}", c2.render());
    let d2 = c2.user_diagnostics().find(|d| d.code == "E_RECURSIVE_CONTRACT").unwrap();
    assert!(d2.hint.as_deref().is_some_and(|h| h.contains("spec ensures")), "{:?}", d2.hint);

    // Transitive recursion through a non-recursive wrapper.
    let c3 = check(&format!("{}fn f(n: Int) -> Int\n  requires wrapper(n)\n{{\n  n\n}}\n", helper));
    assert!(error_codes(&c3).contains(&"E_RECURSIVE_CONTRACT".to_string()), "{}", c3.render());

    // `for` loop inside ordinary `requires`.
    let c4 = check("fn f(xs: Array[Int]) -> Int\n  requires { var s = 0; for x in xs { s += x }; s >= 0 }\n{\n  len(xs)\n}\n");
    assert!(error_codes(&c4).contains(&"E_RECURSIVE_CONTRACT".to_string()), "{}", c4.render());

    // O(n) collection traversals (`fold`, `array::sum`, `map`, `filter`, `to_list`).
    let c5 = check("fn f(xs: Array[Int]) -> Int\n  requires fold(xs, 0, fn(a, x) { a + x }) >= 0\n{\n  len(xs)\n}\n");
    assert!(error_codes(&c5).contains(&"E_RECURSIVE_CONTRACT".to_string()), "{}", c5.render());

    let c6 = check("fn f(xs: Array[Float]) -> Int\n  requires array::sum(xs) >= 0.0\n{\n  len(xs)\n}\n");
    assert!(error_codes(&c6).contains(&"E_RECURSIVE_CONTRACT".to_string()), "{}", c6.render());

    let c7 = check("fn f(xs: Array[Int]) -> Array[Int]\n  ensures len(filter(result, fn(x) { x > 0 })) >= 0\n{\n  xs\n}\n");
    assert!(error_codes(&c7).contains(&"E_RECURSIVE_CONTRACT".to_string()), "{}", c7.render());

    // O(1) pure predicates remain accepted!
    let ok = check("fn f(xs: Array[Int], i: Int) -> Int\n  requires i >= 0 and i < len(xs)\n  ensures result == xs[i]\n{\n  xs[i]\n}\n");
    assert!(ok.ok(), "{}", ok.render());
}

#[test]
fn spec_contracts_allow_recursion_loops_and_traversals() {
    let src = "\
use std::list::{List, Cons, Nil}
total fn all_pos(xs: List[Int]) -> Bool {
  match xs {
    Nil => true,
    Cons(x, rest) => x > 0 and all_pos(rest),
  }
}

fn keep_pos(xs: List[Int]) -> List[Int]
  spec requires all_pos(xs)
  spec ensures all_pos(result)
{
  xs
}

fn sum_ok(xs: Array[Float]) -> Array[Float]
  spec requires array::sum(xs) >= 0.0
  spec ensures fold(result, 0.0, fn(a, x) { a + x }) >= 0.0
{
  xs
}
";
    let c = check(src);
    assert!(c.ok(), "{}", c.render());
}

// ---------------------------------------------------------------------------
// 2. Stratified Contracts: `spec` NEVER assumed & NEVER `Proved`

#[test]
fn spec_requires_never_proves_ensures_and_spec_contracts_are_never_proved() {
    // Ordinary `requires x > 0` DOES prove `ensures result > 0`.
    let ordinary = check("fn f(x: Int) -> Int\n  requires x > 0\n  ensures result > 0\n{\n  x\n}\n");
    assert!(ordinary.ok(), "{}", ordinary.render());
    let ord_ens = ordinary.contracts.iter().find(|r| r.fn_name == "f" && r.kind.is_ensures()).unwrap();
    assert_eq!(ord_ens.status, ContractStatus::Proved, "ordinary requires should prove ensures");

    // `spec requires x > 0` MUST NOT be assumed, so `ensures result > 0` stays `RuntimeCheck`!
    let spec_src = "\
fn f(x: Int) -> Int
  spec requires x > 0
  ensures result > 0
{
  x
}

fn g(x: Int) -> Int
  spec requires 1 + 1 == 2
  spec ensures 2 + 2 == 4
{
  x
}
";
    let c = check(spec_src);
    assert!(c.ok(), "{}", c.render());
    let f_spec_req = c.contracts.iter().find(|r| r.fn_name == "f" && r.kind.is_requires()).unwrap();
    let f_ens = c.contracts.iter().find(|r| r.fn_name == "f" && r.kind.is_ensures()).unwrap();
    assert_eq!(f_spec_req.status, ContractStatus::RuntimeCheck, "spec requires must never be Proved");
    assert_eq!(f_ens.status, ContractStatus::RuntimeCheck, "spec requires must NOT be assumed to prove ensures");

    for r in c.contracts.iter().filter(|r| r.fn_name == "g") {
        assert_eq!(r.status, ContractStatus::RuntimeCheck, "spec contract {:?} must never be Proved", r.kind);
    }

    // Always-false `spec` contracts still report `E_CONTRACT_FAILS`.
    let bad = check("fn h(x: Int) -> Int\n  spec requires false\n{\n  x\n}\n");
    assert!(error_codes(&bad).contains(&"E_CONTRACT_FAILS".to_string()), "{}", bad.render());
}

// ---------------------------------------------------------------------------
// 3. Vacuous Contract Lint (`W_VACUOUS_CONTRACT`)

#[test]
fn vacuous_contracts_emit_warning() {
    let src = "\
struct Boxed { n: Int }
  invariant true

struct SpecBoxed { n: Int }
  spec invariant true

fn a(x: Int) -> Int
  requires true
  ensures true
{
  x
}

fn b(x: Int) -> Int
  spec requires true
  spec ensures result == result
{
  x
}

fn c(x: Int) -> Int
  requires x == x
{
  x
}
";
    let res = check(src);
    assert!(res.ok(), "vacuous contracts are warnings, not errors:\n{}", res.render());
    let vac_count = warning_codes(&res).iter().filter(|c| c.as_str() == "W_VACUOUS_CONTRACT").count();
    assert_eq!(vac_count, 7, "expected 7 W_VACUOUS_CONTRACT warnings, got {}:\n{}", vac_count, res.render());

    // Law Zero: Float `x == x` is always true (it is no NaN test), so it is
    // vacuous and also gets the `W_FLOAT_SELF_CMP` lint.
    let flt = check("fn not_nan(x: Float) -> Float\n  requires x == x\n{\n  x\n}\n");
    assert!(flt.ok(), "{}", flt.render());
    assert!(warning_codes(&flt).contains(&"W_VACUOUS_CONTRACT".to_string()), "{}", flt.render());
    assert!(warning_codes(&flt).contains(&"W_FLOAT_SELF_CMP".to_string()), "{}", flt.render());
}

// ---------------------------------------------------------------------------
// 4. Blame Spans in Call-Site Violation

#[test]
fn call_site_violation_blames_caller_and_notes_callee_contract_location() {
    let src = "\
fn need(x: Int) -> Int
  requires x > 0
{
  x
}

fn bad_caller() -> Int {
  need(-5)
}
";
    let c = check(src);
    let d = c.user_diagnostics().find(|d| d.code == "E_CONTRACT_VIOLATION").expect("E_CONTRACT_VIOLATION");
    let call_slice = &src[d.span.start..d.span.end];
    assert_eq!(call_slice, "need(-5)", "primary span must blame caller call site");
    assert!(
        d.notes.iter().any(|n| n.contains("test.ker:2:") && n.contains("caller is to blame")),
        "expected callee contract line location in notes, got: {:?}",
        d.notes
    );
}

// ---------------------------------------------------------------------------
// 5. Anti-Goodhart v1.1: Repair Applicability & Honest `?hole` Repairs

#[test]
fn zero_machine_applicable_repairs_for_authority_totality_and_api_widening() {
    // (a) Adding `! {ReadFS}` to a pure function -> `authority-change`.
    let c_eff = check("fn load(p: String) -> Result[String, IoError] {\n  read_file(p)\n}\n");
    let d_eff = c_eff.user_diagnostics().find(|d| d.code == "E_UNHANDLED_EFFECT").unwrap();
    assert!(!d_eff.repairs.is_empty());
    assert!(d_eff.repairs.iter().all(|r| r.applicability == "authority-change"), "{:?}", d_eff.repairs);

    // (b) Dropping `total` from a `total fn` -> `authority-change`.
    let c_tot = check("total fn spin(n: Int) -> Int {\n  spin(n + 1)\n}\n");
    let d_tot = c_tot.user_diagnostics().find(|d| d.code == "E_NOT_TOTAL").unwrap();
    assert!(!d_tot.repairs.is_empty());
    assert!(d_tot.repairs.iter().all(|r| r.applicability == "authority-change"), "{:?}", d_tot.repairs);

    // (c) Adding a trait bound to a `pub fn` -> `widens-api`.
    let c_pub = check("pub fn same(x: a, y: a) -> Bool {\n  x == y\n}\n");
    let d_pub = c_pub.user_diagnostics().find(|d| d.code == "E_MISSING_BOUND").unwrap();
    assert!(!d_pub.repairs.is_empty());
    assert!(d_pub.repairs.iter().all(|r| r.applicability == "widens-api"), "{:?}", d_pub.repairs);

    // (d) Adding a trait bound to a private `fn` -> never `machine-applicable`.
    let c_priv = check("fn same_priv(x: a, y: a) -> Bool {\n  x == y\n}\n");
    let d_priv = c_priv.user_diagnostics().find(|d| d.code == "E_MISSING_BOUND").unwrap();
    assert!(!d_priv.repairs.is_empty());
    assert!(d_priv.repairs.iter().all(|r| r.applicability != "machine-applicable"), "{:?}", d_priv.repairs);
}

#[test]
fn ambiguous_or_empty_hole_emits_no_blind_repair_edit() {
    // Ambiguous hole: two complete `Int` candidates (`x` and `y`).
    let c_amb = check("fn pick(x: Int, y: Int) -> Int {\n  ?which\n}\n");
    assert!(c_amb.ok(), "{}", c_amb.render());
    assert_eq!(c_amb.holes().len(), 1);
    let complete_count = c_amb.holes()[0].candidates.iter().filter(|c| c.remaining_holes.is_empty()).count();
    assert!(complete_count >= 2, "expected >=2 complete candidates, got {:?}", c_amb.holes()[0].candidates);
    let d_amb = c_amb.user_diagnostics().find(|d| d.code == "H_HOLE").unwrap();
    assert!(d_amb.repairs.is_empty(), "ambiguous hole must emit NO RepairEdit, got {:?}", d_amb.repairs);

    // Zero complete candidates: custom type with no local value and only arg-requiring constructors/fns.
    let c_none = check("struct Token { id: Int }\nfn make(n: Int) -> Token {\n  ?tok\n}\n");
    assert!(c_none.ok(), "{}", c_none.render());
    let d_none = c_none.user_diagnostics().find(|d| d.code == "H_HOLE").unwrap();
    assert!(d_none.repairs.is_empty(), "hole with 0 complete candidates must emit NO RepairEdit, got {:?}", d_none.repairs);

    // Strictly 1 complete candidate -> may emit 1 `maybe-incorrect` repair (NEVER `machine-applicable`).
    let c_one = check("struct Token { id: Int }\nfn forward(t: Token) -> Token {\n  ?tok\n}\n");
    assert!(c_one.ok(), "{}", c_one.render());
    let d_one = c_one.user_diagnostics().find(|d| d.code == "H_HOLE").unwrap();
    assert_eq!(d_one.repairs.len(), 1, "{:?}", d_one.repairs);
    assert_eq!(d_one.repairs[0].applicability, "maybe-incorrect");
    assert_eq!(d_one.repairs[0].replacement, "t");
}

// ---------------------------------------------------------------------------
// 6. Honest CLI Gates (`--strict`, `ker test` on `?hole`, `--contracts`, `--allow-eval-fallback`)

#[test]
fn strict_check_and_ker_test_reject_holes() {
    let dir = TempDir::new("holes-cli");
    dir.write(
        "with_hole.ker",
        "\
fn helper(x: Int) -> Int {
  ?todo
}

test \"unrelated\" {
  assert 1 + 1 == 2
}
",
    );
    dir.write("clean.ker", "fn ok(x: Int) -> Int { x }\ntest \"ok\" { assert ok(1) == 1 }\n");

    // Plain `ker check` accepts holes as warnings.
    let o = ker_in(&dir.0, &["check", "with_hole.ker"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));

    // `ker check --strict` rejects holes with exit 1 and `E_HOLE_IN_STRICT`.
    let o = ker_in(&dir.0, &["check", "--strict", "--json", "with_hole.ker"]);
    assert_eq!(code(&o), 1, "stdout:\n{}\nstderr:\n{}", stdout(&o), stderr(&o));
    let j = json_of(&o);
    assert!(!jbool(&j, "ok"));
    assert!(jarr(&j, "diagnostics").iter().any(|d| jstr(d, "code") == "E_HOLE_IN_STRICT"), "{}", stdout(&o));

    // `ker check --strict` passes on clean file.
    let o = ker_in(&dir.0, &["check", "--strict", "clean.ker"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));

    // `ker test` rejects holes in human mode (exit 1).
    let o = ker_in(&dir.0, &["test", "with_hole.ker"]);
    assert_eq!(code(&o), 1, "stdout:\n{}\nstderr:\n{}", stdout(&o), stderr(&o));
    assert!(stderr(&o).contains("?todo"), "{}", stderr(&o));

    // `ker test --json` rejects holes with versioned JSON (exit 1).
    let o = ker_in(&dir.0, &["test", "--json", "with_hole.ker"]);
    assert_eq!(code(&o), 1, "stdout:\n{}\nstderr:\n{}", stdout(&o), stderr(&o));
    let j = json_of(&o);
    assert!(!jbool(&j, "ok"));
    assert!(jarr(&j, "diagnostics").iter().any(|d| jstr(d, "code") == "E_HOLE_IN_TEST"), "{}", stdout(&o));

    // `ker test` passes on clean file.
    let o = ker_in(&dir.0, &["test", "clean.ker"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
}

#[test]
fn contracts_flag_validated_and_wired() {
    let dir = TempDir::new("contracts-flag");
    dir.write(
        "p.ker",
        "fn pos(x: Int) -> Int\n  requires x > 0\n  ensures result > 0\n{\n  x\n}\nfn main() -> Unit ! {Stdout} {\n  println(show(pos(5)))\n}\ntest \"pos\" {\n  assert pos(5) == 5\n}\n",
    );

    assert_eq!(code(&ker_in(&dir.0, &["check", "--contracts=verify-proved", "p.ker"])), 0);
    assert_eq!(code(&ker_in(&dir.0, &["check", "--contracts=default", "p.ker"])), 0);
    assert_eq!(code(&ker_in(&dir.0, &["run", "--contracts=verify-proved", "p.ker"])), 0);
    assert_eq!(code(&ker_in(&dir.0, &["test", "--contracts=verify-proved", "p.ker"])), 0);

    // Unknown mode fails with exit 2.
    for cmd in ["check", "run", "test", "build"] {
        let o = ker_in(&dir.0, &[cmd, "--contracts=bogus", "p.ker"]);
        assert_eq!(code(&o), 2, "cmd={} stderr={}", cmd, stderr(&o));
    }

    // Driver CheckOptions stores contracts_verify_proved cleanly.
    let c = check_opts("fn f(x: Int) -> Int { x }\n", CheckOptions { contracts_verify_proved: true, ..CheckOptions::default() });
    assert!(c.opts.contracts_verify_proved);
}

#[test]
fn native_run_fails_loudly_without_allow_eval_fallback() {
    let dir = TempDir::new("native-honest");
    dir.write(
        "multi.ker",
        "\
effect Amb {
  multi flip() -> Bool,
}

fn all_outcomes(body: () -> a ! {Amb}) -> Array[a] {
  handle body() {
    return(x) => [x],
    flip() => resume(true) ++ resume(false),
  }
}

fn main() -> Unit ! {Stdout} {
  let xs = all_outcomes(fn() { if flip() { 1 } else { 2 } })
  println(show(xs))
}
",
    );

    // `ker run --native` fails loudly (exit 1) and hints `--allow-eval-fallback` / `--eval`.
    let o = ker_in(&dir.0, &["run", "--native", "multi.ker"]);
    assert_eq!(code(&o), 1, "stdout:\n{}\nstderr:\n{}", stdout(&o), stderr(&o));
    assert!(stdout(&o).is_empty(), "{}", stdout(&o));
    assert!(stderr(&o).contains("E_NATIVE_UNSUPPORTED"), "{}", stderr(&o));
    assert!(stderr(&o).contains("--allow-eval-fallback"), "{}", stderr(&o));
    assert!(stderr(&o).contains("--eval"), "{}", stderr(&o));

    // `ker run --native --allow-eval-fallback` explicitly falls back and succeeds!
    let o = ker_in(&dir.0, &["run", "--native", "--allow-eval-fallback", "multi.ker"]);
    assert_eq!(code(&o), 0, "stderr:\n{}", stderr(&o));
    assert_eq!(stdout(&o), "[1, 2]\n");
    assert!(stderr(&o).contains("--allow-eval-fallback"), "{}", stderr(&o));

    // `--eval` + `--allow-eval-fallback` is rejected as usage error (exit 2).
    let o = ker_in(&dir.0, &["run", "--eval", "--allow-eval-fallback", "multi.ker"]);
    assert_eq!(code(&o), 2, "stderr:\n{}", stderr(&o));
}

// ---------------------------------------------------------------------------
// 7. Honest `ker audit` (JSON + human render)

#[test]
fn honest_audit_reports_all_anti_goodhart_fields() {
    let dir = TempDir::new("audit-v11");
    let src = "\
fn pure_id(x: Int) -> Int {
  x
}

fn may_overflow(x: Int) -> Int {
  x + 1
}

fn guarded_down(n: Int) -> Int
  decreases n
{
  if n <= 0 { 0 } else { guarded_down(n - 1) }
}

fn calls_guarded(n: Int) -> Int {
  guarded_down(n)
}

fn loops(n: Int) -> Int {
  loops(n + 1)
}

fn traced(x: Int) -> Int {
  debug_trace(\"x\", x)
}

fn calls_traced(x: Int) -> Int {
  traced(x)
}

fn make_reader(p: String) -> () -> Result[String, IoError] ! {ReadFS} {
  fn() { read_file(p) }
}

fn leak_and_log(p: String) -> () -> Result[String, IoError] ! {ReadFS} ! {Stdout} {
  println(p)
  make_reader(p)
}

fn fake_fs(body: () -> Result[String, IoError] ! {ReadFS, Stdout}) -> Result[String, IoError] {
  handle handle body() {
    read_file(_) => resume(Ok(\"stub\")),
  } {
    println(_) => resume(()),
    print(_) => resume(()),
  }
}

fn main() -> Unit ! {Stdout} {
  println(show(pure_id(1)))
}
";
    // Note: use valid Ker return type for `leak_and_log`: `fn leak_and_log(p: String) -> (() -> Result[String, IoError] ! {ReadFS}) ! {Stdout}`
    let src = src.replace(
        "fn leak_and_log(p: String) -> () -> Result[String, IoError] ! {ReadFS} ! {Stdout}",
        "fn leak_and_log(p: String) -> (() -> Result[String, IoError] ! {ReadFS}) ! {Stdout}",
    );
    dir.write("audit.ker", &src);

    let o = ker_in(&dir.0, &["audit", "--json", "audit.ker"]);
    assert_eq!(code(&o), 0, "stderr:\n{}", stderr(&o));
    let j = json_of(&o);

    // Top-level digest and version.
    assert_eq!(jstr(&j, "source_digest"), sha256::sha256_hex(src.as_bytes()));
    assert_eq!(jstr(&j, "tool_version"), env!("CARGO_PKG_VERSION"));

    let defs = jarr(&j, "definitions");
    let def = |name: &str| defs.iter().find(|d| jstr(d, "name") == name).unwrap_or_else(|| panic!("missing {}", name));

    // pure_id: proved, trap-free, overflow-free, no debug_trace, no leaf_sinks, has dep_digest.
    let pid = def("pure_id");
    assert_eq!(jstr(pid, "termination"), "proved");
    assert!(!jbool(pid, "may_trap"));
    assert!(!jbool(pid, "may_overflow"));
    assert!(!jbool(pid, "debug_trace"));
    assert!(jarr(pid, "leaf_sinks").is_empty());
    assert!(jarr(pid, "intercepts_host").is_empty());
    assert_eq!(jstr(pid, "dep_digest").len(), 64);

    // may_overflow: proved termination, may_trap = true, may_overflow = true (checked Int `+`).
    let mo = def("may_overflow");
    assert_eq!(jstr(mo, "termination"), "proved");
    assert!(jbool(mo, "may_trap"));
    assert!(jbool(mo, "may_overflow"));

    // guarded_down & calls_guarded: guarded termination, may_trap = true.
    assert_eq!(jstr(def("guarded_down"), "termination"), "guarded");
    assert!(jbool(def("guarded_down"), "may_trap"));
    assert_eq!(jstr(def("calls_guarded"), "termination"), "guarded");
    assert!(jbool(def("calls_guarded"), "may_trap"));

    // loops: may-diverge.
    assert_eq!(jstr(def("loops"), "termination"), "may-diverge");

    // debug_trace: direct and transitive.
    assert!(jbool(def("traced"), "debug_trace"));
    assert!(jbool(def("calls_traced"), "debug_trace"));
    assert!(!jbool(def("pure_id"), "debug_trace"));

    // leaf_sinks: Daybreak Blue #3 — captures returned-closure sinks AND direct sinks!
    assert_eq!(strings(jarr(def("make_reader"), "leaf_sinks")), ["ReadFS.read_file"]);
    assert_eq!(strings(jarr(def("leak_and_log"), "leaf_sinks")), ["ReadFS.read_file", "Stdout.println"]);

    // intercepts_host: detects handlers over host effects.
    assert_eq!(strings(jarr(def("fake_fs"), "intercepts_host")), ["ReadFS", "Stdout"]);
    assert!(jarr(def("fake_fs"), "leaf_sinks").is_empty());

    // Human render includes the new fields cleanly too.
    let c = driver::check_str("audit.ker", &src);
    let rendered = tools::audit(&c).render();
    assert!(rendered.contains("source digest:"), "{}", rendered);
    assert!(rendered.contains("termination: guarded"), "{}", rendered);
    assert!(rendered.contains("debug_trace: true"), "{}", rendered);
    assert!(rendered.contains("leaf sinks: ReadFS.read_file, Stdout.println"), "{}", rendered);
    assert!(rendered.contains("intercepts host: ReadFS, Stdout"), "{}", rendered);
}

#[test]
fn len_utf8_bytes_dict_and_unhandled_throw_exit_1() {
    let dir = TempDir::new("wave3-glue");
    dir.write(
        "lens.ker",
        "\
test \"len on string is utf8 bytes and char_len is scalars\" {
  assert len(\"héllo\") == 6
  assert str::char_len(\"héllo\") == 5
  assert len([\"a\": 1, \"b\": 2]) == 2
}
",
    );
    let o = ker_in(&dir.0, &["test", "lens.ker"]);
    assert_eq!(code(&o), 0, "stdout:\n{}\nstderr:\n{}", stdout(&o), stderr(&o));

    // Unhandled Throw in `main` is permitted and exits with code 1 (vs trap exit code 3).
    dir.write("throws.ker", "fn main() ! Throw[String] {\n  throw(\"bad input\")\n}\n");
    let o = ker_in(&dir.0, &["run", "throws.ker"]);
    assert_eq!(code(&o), 1, "unhandled Throw in main must exit 1; stderr:\n{}", stderr(&o));
    assert!(stderr(&o).contains("bad input"), "stderr:\n{}", stderr(&o));

    dir.write("traps.ker", "fn main() {\n  let _ = int::quot(1, 0)\n}\n");
    let o = ker_in(&dir.0, &["run", "traps.ker"]);
    assert_eq!(code(&o), 3, "fatal trap must exit 3; stderr:\n{}", stderr(&o));
}

#[test]
fn verify_proved_retains_proved_checks_and_release_erases_spec_contracts() {
    let src = "\
fn f(x: Int) -> Int
  requires x > 0
  ensures result > 0
{
  x
}
fn g(n: Int) -> Int
  spec requires n >= 0
{
  n
}
fn main() {
  let _ = f(5) + g(5)
}
";
    let c = check(src);
    assert!(c.ok(), "{}", c.render());
    let p_default = ker::lower::lower_program_with(&c, false, false).expect("lower default");
    let p_verify = ker::lower::lower_program_with(&c, false, true).expect("lower verify-proved");
    let p_release = ker::lower::lower_program_with(&c, true, false).expect("lower release");

    let count_checks = |p: &ker::core_ir::Program, fname: &str, want_proved: bool, want_spec: bool| -> usize {
        let f = p.functions.iter().find(|f| f.origin.as_deref() == Some(fname)).expect(fname);
        let mut n = 0;
        let mut stack = vec![&f.body];
        while let Some(e) = stack.pop() {
            match e {
                ker::core_ir::IrExpr::Let { rhs, body, .. } => {
                    if let ker::core_ir::IrRhs::ContractCheck { spec, proved, .. } = rhs {
                        if *proved == want_proved && *spec == want_spec {
                            n += 1;
                        }
                    }
                    if let ker::core_ir::IrRhs::Expr(inner) | ker::core_ir::IrRhs::Loop { body: inner, .. } = rhs {
                        stack.push(inner);
                    }
                    stack.push(body);
                }
                ker::core_ir::IrExpr::Switch { arms, default, .. } => {
                    stack.extend(arms.iter().map(|a| &a.body));
                    if let Some(d) = default {
                        stack.push(d);
                    }
                }
                _ => {}
            }
        }
        n
    };

    // Default erases proved postcondition; verify-proved retains it with proved=true.
    assert_eq!(count_checks(&p_default, "f", true, false), 0);
    assert_eq!(count_checks(&p_verify, "f", true, false), 1);

    // Debug retains spec requires; release erases it.
    assert_eq!(count_checks(&p_default, "g", false, true), 1);
    assert_eq!(count_checks(&p_release, "g", false, true), 0);
}

// ---------------------------------------------------------------------------
// 8. Freeze Closure Track 1A Regressions (Sol H1, H2, H3, L1, M2 + CLI)

#[test]
fn sol_h1_early_return_joined_with_fallthrough_never_falsely_proved() {
    // Exact Sol H1 reproducer: `if b { return 2 }; 1` must NOT be `Proved`!
    let src = "\
fn f(b: Bool) -> Int
  ensures result == 1
{
  if b { return 2 }
  1
}
";
    let c = check(src);
    assert!(c.ok(), "{}", c.render());
    let ens = c.contracts.iter().find(|r| r.fn_name == "f" && r.kind.is_ensures()).unwrap();
    assert_eq!(ens.status, ContractStatus::RuntimeCheck, "early return must prevent false Proved");

    // Calling f(true) under `--contracts=verify-proved` must trap with ordinary
    // postcondition failure, NEVER `E_PROVER_SOUNDNESS_BUG`!
    let dir = TempDir::new("sol-h1");
    dir.write(
        "ret_trap.ker",
        &format!("{}fn main() -> Unit ! {{Stdout}} {{\n  println(show(f(true)))\n}}\n", src),
    );
    let o = ker_in(&dir.0, &["run", "--contracts=verify-proved", "ret_trap.ker"]);
    assert_eq!(code(&o), 3, "expected postcondition trap exit 3; stderr:\n{}", stderr(&o));
    assert!(stderr(&o).contains("E_CONTRACT_ENSURES"), "stderr:\n{}", stderr(&o));
    assert!(!stderr(&o).contains("E_PROVER_SOUNDNESS_BUG"), "stderr:\n{}", stderr(&o));

    // Calling f(false) succeeds cleanly.
    dir.write(
        "ret_ok.ker",
        &format!("{}fn main() -> Unit ! {{Stdout}} {{\n  println(show(f(false)))\n}}\n", src),
    );
    let o = ker_in(&dir.0, &["run", "--contracts=verify-proved", "ret_ok.ker"]);
    assert_eq!(code(&o), 0, "stderr:\n{}", stderr(&o));
    assert_eq!(stdout(&o), "1\n");

    // Early return inside a summarized callee must also propagate to caller.
    let summary_src = "\
fn helper(b: Bool) -> Int {
  if b { return 2 }
  1
}
fn caller(b: Bool) -> Int
  ensures result == 1
{
  helper(b)
}
";
    let cs = check(summary_src);
    assert!(cs.ok(), "{}", cs.render());
    let ens_c = cs.contracts.iter().find(|r| r.fn_name == "caller" && r.kind.is_ensures()).unwrap();
    assert_eq!(ens_c.status, ContractStatus::RuntimeCheck);

    // Unconditional early return before dead fallthrough uses returned value alone.
    let uncond_ok = check("fn u() -> Int\n  ensures result == 2\n{\n  return 2\n  1\n}\n");
    assert!(uncond_ok.ok(), "{}", uncond_ok.render());
    let u_ens = uncond_ok.contracts.iter().find(|r| r.fn_name == "u" && r.kind.is_ensures()).unwrap();
    assert_eq!(u_ens.status, ContractStatus::Proved);
}

#[test]
fn sol_h2_var_assignment_and_loops_invalidate_abstract_state() {
    // Exact Sol H2 reproducer: must NOT be `Proved`!
    let exact = "\
fn g(x: Int) -> Int
  ensures result == 1
{
  var n = x
  assert n == 1
  n = 2
  n
}
";
    let c = check(exact);
    let g_ens = c.contracts.iter().find(|r| r.fn_name == "g" && r.kind.is_ensures()).unwrap();
    assert_ne!(g_ens.status, ContractStatus::Proved, "mutated var must never stay Proved");
    assert_eq!(g_ens.status, ContractStatus::FailedStatic);

    // Branch, compound, and loop mutations stay `RuntimeCheck` and never trigger
    // `E_PROVER_SOUNDNESS_BUG` under `--contracts=verify-proved`.
    let dynamic = "\
fn g_branch(x: Int, b: Bool) -> Int
  ensures result == 1
{
  var n = x
  assert n == 1
  if b { n = 2 }
  n
}

fn g_compound(x: Int) -> Int
  ensures result == 1
{
  var n = x
  assert n == 1
  n += 1
  n
}

fn g_loop(x: Int) -> Int
  ensures result == 1
{
  var n = x
  assert n == 1
  var i = 0
  while i < 1 {
    n = 2
    i += 1
  }
  n
}
";
    let cd = check(dynamic);
    assert!(cd.ok(), "{}", cd.render());
    for name in ["g_branch", "g_compound", "g_loop"] {
        let r = cd.contracts.iter().find(|r| r.fn_name == name && r.kind.is_ensures()).unwrap();
        assert_eq!(r.status, ContractStatus::RuntimeCheck, "{} must be RuntimeCheck", name);
    }

    let dir = TempDir::new("sol-h2");
    for (fname, call) in [
        ("branch.ker", "g_branch(1, true)"),
        ("compound.ker", "g_compound(1)"),
        ("loop.ker", "g_loop(1)"),
    ] {
        dir.write(
            fname,
            &format!("{}fn main() -> Unit ! {{Stdout}} {{\n  println(show({}))\n}}\n", dynamic, call),
        );
        let o = ker_in(&dir.0, &["run", "--contracts=verify-proved", fname]);
        assert_eq!(code(&o), 3, "{} stderr:\n{}", fname, stderr(&o));
        assert!(stderr(&o).contains("E_CONTRACT_ENSURES"), "{} stderr:\n{}", fname, stderr(&o));
        assert!(!stderr(&o).contains("E_PROVER_SOUNDNESS_BUG"), "{} stderr:\n{}", fname, stderr(&o));
    }

    // Nested block mutation must also survive the block.
    let nested = "\
fn g_nested(x: Int) -> Int
  ensures result == 1
{
  var n = x
  assert n == 1
  {
    n = 2
  }
  n
}
";
    let cn = check(nested);
    let n_ens = cn.contracts.iter().find(|r| r.fn_name == "g_nested" && r.kind.is_ensures()).unwrap();
    assert_ne!(n_ens.status, ContractStatus::Proved);
}

#[test]
fn sol_h3_ordinary_contracts_close_all_four_o1_bypasses() {
    // 1a. HOF helper passed a recursive function.
    let hof_helper = "\
total fn rec_ok(n: Int) -> Bool
  decreases n
{
  if n <= 0 { true } else { rec_ok(n - 1) }
}
fn apply(f: total (Int) -> Bool, x: Int) -> Bool {
  f(x)
}
fn bad(n: Int) -> Int
  requires apply(rec_ok, n)
{
  n
}
";
    let c1a = check(hof_helper);
    assert!(error_codes(&c1a).contains(&"E_RECURSIVE_CONTRACT".to_string()), "{}", c1a.render());

    // 1b. Calling a function-typed parameter directly inside an ordinary contract.
    let hof_param = "\
fn bad(p: total (Int) -> Bool, x: Int) -> Int
  requires p(x)
{
  x
}
";
    let c1b = check(hof_param);
    assert!(error_codes(&c1b).contains(&"E_RECURSIVE_CONTRACT".to_string()), "{}", c1b.render());

    // 2a. Non-recursive helper containing a self-recursive local `fn`.
    let local_rec = "\
fn helper(n: Int) -> Bool {
  fn down(k: Int) -> Bool {
    if k <= 0 { true } else { down(k - 1) }
  }
  down(n)
}
fn bad(n: Int) -> Int
  requires helper(n)
{
  n
}
";
    let c2a = check(local_rec);
    assert!(error_codes(&c2a).contains(&"E_RECURSIVE_CONTRACT".to_string()), "{}", c2a.render());

    // 2b. Non-recursive helper containing mutually recursive local `fn`s.
    let local_mut_rec = "\
fn helper(n: Int) -> Bool {
  fn is_even(k: Int) -> Bool {
    if k <= 0 { true } else { is_odd(k - 1) }
  }
  fn is_odd(k: Int) -> Bool {
    if k <= 0 { false } else { is_even(k - 1) }
  }
  is_even(n)
}
fn bad(n: Int) -> Int
  requires helper(n)
{
  n
}
";
    let c2b = check(local_mut_rec);
    assert!(error_codes(&c2b).contains(&"E_RECURSIVE_CONTRACT".to_string()), "{}", c2b.render());

    // 3. `str_slice` in an ordinary contract (O(n) UTF-8 indexing/slicing).
    let str_slice_src = "\
fn bad(s: String) -> String
  requires len(str_slice(s, 0, 1)) >= 0
{
  s
}
";
    let c3 = check(str_slice_src);
    assert!(error_codes(&c3).contains(&"E_RECURSIVE_CONTRACT".to_string()), "{}", c3.render());

    // 4. Structural equality/ordering on non-scalar or recursive types.
    for (label, src) in [
        ("Array == ", "fn bad(xs: Array[Int], ys: Array[Int]) -> Int\n  requires xs == ys\n{\n  len(xs)\n}\n"),
        ("Array eq()", "fn bad(xs: Array[Int], ys: Array[Int]) -> Int\n  requires eq(xs, ys)\n{\n  len(xs)\n}\n"),
        ("String ==", "fn bad(a: String, b: String) -> Int\n  requires a == b\n{\n  len(a)\n}\n"),
        ("List ==", "use std::list::{List}\nfn bad(xs: List[Int], ys: List[Int]) -> Int\n  requires xs == ys\n{\n  0\n}\n"),
        ("Dict ==", "fn bad(a: Dict[String, Int], b: Dict[String, Int]) -> Int\n  requires a == b\n{\n  len(a)\n}\n"),
        ("SortedDict ==", "fn bad(a: SortedDict[String, Int], b: SortedDict[String, Int]) -> Int\n  requires a == b\n{\n  len(a)\n}\n"),
        ("Polymorphic Eq[a]", "fn bad(x: a, y: a) -> Bool where Eq[a]\n  requires x == y\n{\n  true\n}\n"),
    ] {
        let c4 = check(src);
        assert!(
            error_codes(&c4).contains(&"E_RECURSIVE_CONTRACT".to_string()),
            "case `{}` should emit E_RECURSIVE_CONTRACT:\n{}",
            label,
            c4.render()
        );
    }

    // Flat scalars, tuples, flat structs, and non-recursive enums remain accepted!
    let flat_ok = "\
type Color = Red | Black
struct Pt { x: Int, y: Int }

fn f_color(c: Color) -> Color
  requires c == Red or c == Black
  ensures (result == Black)
{
  Black
}

fn f_pt(p: Pt, q: Pt) -> Pt
  requires p == q
{
  p
}
";
    let cok = check(flat_ok);
    assert!(cok.ok(), "{}", cok.render());

    // `spec requires` / `spec ensures` still allow all four!
    let spec_ok = "\
total fn rec_ok(n: Int) -> Bool
  decreases n
{
  if n <= 0 { true } else { rec_ok(n - 1) }
}
fn apply(f: total (Int) -> Bool, x: Int) -> Bool {
  f(x)
}
fn ok_spec(p: total (Int) -> Bool, xs: Array[Int], ys: Array[Int], s: String, n: Int) -> Array[Int]
  spec requires p(n) and apply(rec_ok, n) and xs == ys and len(str::slice(s, 0, 1)) >= 0
  spec ensures result == xs
{
  xs
}
";
    let cspec = check(spec_ok);
    assert!(cspec.ok(), "{}", cspec.render());
}

#[test]
fn sol_l1_vacuous_contract_reflexivity_precision() {
    // Law Zero: `Float` (and so `Array[Float]`) IS reflexive, so
    // `xs == xs` is vacuous there.
    let arr_flt = check("fn f(xs: Array[Float]) -> Array[Float]\n  spec requires xs == xs\n{\n  xs\n}\n");
    assert!(arr_flt.ok(), "{}", arr_flt.render());
    assert!(warning_codes(&arr_flt).contains(&"W_VACUOUS_CONTRACT".to_string()), "{}", arr_flt.render());
    // Non-reflexive (or not provably reflexive) types MUST emit ZERO
    // `W_VACUOUS_CONTRACT`:

    // (b) Generic `a where Eq[a]`
    let generic_eq = check("fn f(x: a) -> a where Eq[a]\n  spec requires x == x\n{\n  x\n}\n");
    assert!(generic_eq.ok(), "{}", generic_eq.render());
    assert!(!warning_codes(&generic_eq).contains(&"W_VACUOUS_CONTRACT".to_string()), "{}", generic_eq.render());

    // (c) Custom `impl Eq[T]`
    let custom_eq = "\
struct Weird { n: Int }
impl Eq[Weird] {
  fn eq(a: Weird, b: Weird) -> Bool {
    a.n != b.n
  }
}
fn f(w: Weird) -> Weird
  requires w == w
{
  w
}
";
    let cust = check(custom_eq);
    assert!(cust.ok(), "{}", cust.render());
    assert!(!warning_codes(&cust).contains(&"W_VACUOUS_CONTRACT".to_string()), "{}", cust.render());

    // Statically reflexive `Int` and `requires true` STILL emit `W_VACUOUS_CONTRACT`.
    let vac = check("fn f(x: Int) -> Int\n  requires true\n  ensures result == result\n{\n  x\n}\n");
    assert!(vac.ok(), "{}", vac.render());
    let vac_count = warning_codes(&vac).iter().filter(|c| c.as_str() == "W_VACUOUS_CONTRACT").count();
    assert_eq!(vac_count, 2, "{}", vac.render());
}

#[test]
fn sol_m2_audit_may_trap_detects_format_spec_and_trapping_custom_impls() {
    // Fable B2: an impl of a `total fn` trait method carries the domain
    // obligations, so these custom impls trap on Int overflow (a trap, but
    // not a domain obligation) rather than on a divisor.
    let src = "\
struct BadEq { n: Int }
impl Eq[BadEq] {
  fn eq(a: BadEq, b: BadEq) -> Bool {
    a.n * b.n == 1
  }
}

struct GoodEq { n: Int }
impl Eq[GoodEq] {
  fn eq(a: GoodEq, b: GoodEq) -> Bool {
    a.n == b.n
  }
}

struct BadShow { n: Int }
impl Show[BadShow] {
  fn show(x: BadShow) -> String {
    show(x.n * x.n)
  }
}

fn bad_fmt() -> String {
  \"{1:.2d}\"
}

fn calls_bad_fmt() -> String {
  bad_fmt()
}

fn plain_interp(n: Int) -> String {
  \"val={n}\"
}

fn cmp_bad_arr(xs: Array[BadEq], ys: Array[BadEq]) -> Bool {
  xs == ys
}

fn cmp_good_arr(xs: Array[GoodEq], ys: Array[GoodEq]) -> Bool {
  xs == ys
}

fn show_bad_arr(xs: Array[BadShow]) -> String {
  show(xs)
}
";
    let c = check(src);
    assert!(c.ok(), "{}", c.render());
    let a = tools::audit(&c);
    let entry = |name: &str| a.entries.iter().find(|e| e.name == name).unwrap_or_else(|| panic!("missing {}", name));

    assert!(entry("bad_fmt").may_trap, "non-empty format spec can trap E_FORMAT_SPEC");
    assert!(entry("calls_bad_fmt").may_trap, "transitive callee with format spec may trap");
    assert!(!entry("plain_interp").may_trap, "plain Int interpolation without format spec is trap-free");
    assert!(entry("cmp_bad_arr").may_trap, "structural Array == with trapping custom Eq may trap");
    assert!(!entry("cmp_good_arr").may_trap, "structural Array == with trap-free custom Eq is trap-free");
    assert!(entry("show_bad_arr").may_trap, "show on Array of trapping custom Show may trap");
}

#[test]
fn cli_version_and_subcommand_help() {
    let dir = TempDir::new("cli-help");
    let expected_ver = format!("ker {}", env!("CARGO_PKG_VERSION"));
    assert_eq!(env!("CARGO_PKG_VERSION"), "0.2.0-alpha");

    let ov = ker_in(&dir.0, &["--version"]);
    assert_eq!(code(&ov), 0);
    assert_eq!(stdout(&ov).trim(), expected_ver);

    let oh = ker_in(&dir.0, &["--help"]);
    assert_eq!(code(&oh), 0);
    assert!(stdout(&oh).starts_with(&expected_ver), "{}", stdout(&oh));

    for cmd in ["check", "run", "build", "test", "fmt", "hash", "graph", "audit", "query", "iface", "ir", "repl"] {
        for flag in ["--help", "-h"] {
            let o = ker_in(&dir.0, &[cmd, flag]);
            assert_eq!(code(&o), 0, "ker {} {} failed; stderr:\n{}", cmd, flag, stderr(&o));
            assert!(stdout(&o).starts_with(&expected_ver), "ker {} {} stdout:\n{}", cmd, flag, stdout(&o));
            assert!(stderr(&o).is_empty(), "ker {} {} unexpected stderr:\n{}", cmd, flag, stderr(&o));
        }
    }
}

#[test]
fn sol_reaudit_match_guard_mutation_prover_soundness() {
    let dir = TempDir::new("sol-reaudit-guard");
    let bad = "\
fn f() -> Int
  ensures result == 1
{
  var n = 1
  match true {
    _ if { n = 2; false } => 1,
    _ => { return n },
  }
}
fn main() ! Console {
  println(show(f()))
}
";
    let c = check(bad);
    assert!(c.ok(), "{}", c.render());
    assert!(
        c.contracts.iter().any(|r| r.kind == ker::ast::ContractKind::Ensures && r.status != ContractStatus::Proved),
        "failed guard mutation must prevent false Proved: {:?}",
        c.contracts
    );
    let f_bad = dir.0.join("bad_guard.ker");
    std::fs::write(&f_bad, bad).unwrap();
    // Default execution traps with E_CONTRACT_ENSURES (never silently returns 2),
    // and --contracts=verify-proved must NOT fire E_PROVER_SOUNDNESS_BUG.
    let o_def = ker_in(&dir.0, &["run", f_bad.to_str().unwrap()]);
    assert_eq!(code(&o_def), 3, "stderr: {}", stderr(&o_def));
    assert!(stderr(&o_def).contains("E_CONTRACT_ENSURES"), "stderr: {}", stderr(&o_def));
    let o_vp = ker_in(&dir.0, &["run", "--contracts=verify-proved", f_bad.to_str().unwrap()]);
    assert_eq!(code(&o_vp), 3, "stderr: {}", stderr(&o_vp));
    assert!(!stderr(&o_vp).contains("E_PROVER_SOUNDNESS_BUG"), "stderr: {}", stderr(&o_vp));

    // And the true postcondition `result == 2` must NOT be falsely rejected as E_CONTRACT_FAILS!
    let ok = bad.replace("ensures result == 1", "ensures result == 2");
    let c_ok = check(&ok);
    assert!(c_ok.ok(), "{}", c_ok.render());
    let f_ok = dir.0.join("ok_guard.ker");
    std::fs::write(&f_ok, ok).unwrap();
    let o_ok = ker_in(&dir.0, &["run", "--contracts=verify-proved", f_ok.to_str().unwrap()]);
    assert_eq!(code(&o_ok), 0, "stderr: {}", stderr(&o_ok));
    assert_eq!(stdout(&o_ok).trim(), "2");
}

#[test]
fn sol_reaudit_builtin_cmp_o1_and_audit_may_trap() {
    // Builtin `cmp`, dot-call `a.cmp(b)`, and custom O(n) Ord impl must be rejected in ordinary contracts.
    for (label, src) in [
        (
            "direct cmp(Array)",
            "fn f(a: Array[Int], b: Array[Int]) -> Bool\n  requires (cmp(a, b) == Equal)\n{\n  true\n}\n",
        ),
        (
            "dot a.cmp(b)",
            "fn f(a: Array[Int], b: Array[Int]) -> Bool\n  requires (a.cmp(b) == Equal)\n{\n  true\n}\n",
        ),
        (
            "custom O(n) Ord via cmp",
            "\
struct Wrap { xs: Array[Int] }
impl Eq[Wrap] {
  fn eq(a: Wrap, b: Wrap) -> Bool { a.xs == b.xs }
}
impl Ord[Wrap] {
  fn cmp(a: Wrap, b: Wrap) -> Ordering { cmp(a.xs, b.xs) }
}
fn f(a: Wrap, b: Wrap) -> Bool
  requires (cmp(a, b) == Equal)
{
  true
}
",
        ),
    ] {
        let c = check(src);
        assert!(
            error_codes(&c).contains(&"E_RECURSIVE_CONTRACT".to_string()),
            "{} must emit E_RECURSIVE_CONTRACT:\n{}",
            label,
            c.render()
        );
    }

    // Direct `cmp` and dot `a.cmp(b)` with trapping custom Ord impl must report `may_trap: true` in audit!
    let trap_ord = "\
struct Bad { n: Int }
impl Eq[Bad] {
  fn eq(a: Bad, b: Bad) -> Bool { a.n == b.n }
}
impl Ord[Bad] {
  fn cmp(a: Bad, b: Bad) -> Ordering {
    cmp(a.n * b.n, 1)
  }
}
struct Good { n: Int }
impl Eq[Good] {
  fn eq(a: Good, b: Good) -> Bool { a.n == b.n }
}
impl Ord[Good] {
  fn cmp(a: Good, b: Good) -> Ordering {
    cmp(a.n, b.n)
  }
}
fn call_direct(a: Bad, b: Bad) -> Ordering { cmp(a, b) }
fn call_dot(a: Bad, b: Bad) -> Ordering { a.cmp(b) }
fn call_good(a: Good, b: Good) -> Ordering { cmp(a, b) }
";
    let c = check(trap_ord);
    assert!(c.ok(), "{}", c.render());
    let a = tools::audit(&c);
    let entry = |name: &str| a.entries.iter().find(|e| e.name == name).unwrap_or_else(|| panic!("missing {}", name));
    assert!(entry("call_direct").may_trap, "direct cmp with trapping custom Ord must report may_trap");
    assert!(entry("call_dot").may_trap, "dot a.cmp(b) with trapping custom Ord must report may_trap");
    assert!(!entry("call_good").may_trap, "direct cmp with trap-free custom Ord stays trap-free");
}

#[test]
fn sol_reaudit_u64_and_align_zero_pad_formatting() {
    let dir = TempDir::new("sol-reaudit-fmt");
    let src = "\
fn main() ! Console {
  let x: U64 = 9223372036854775807 * 2 + 1
  let n = 1234
  println(\"{x:030,d}\")
  println(\"{n:>08d}\")
}
";
    let p = dir.0.join("wide.ker");
    std::fs::write(&p, src).unwrap();
    let o = ker_in(&dir.0, &["run", p.to_str().unwrap()]);
    assert_eq!(code(&o), 0, "stderr: {}", stderr(&o));
    let out = stdout(&o);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines, vec!["00,018,446,744,073,709,551,615", "00001234"]);
}
