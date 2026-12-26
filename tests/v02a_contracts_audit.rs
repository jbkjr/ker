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
fn contracts_read_piped_dot_calls_like_calls() {
    let spellings = ["r.f(1)", "1 |> r.f", "1 |> r.f()", "1 |> r.f(_)"];
    let pure_f = "fn f(r: R, x: Int) -> Int = x + 1";
    for sp in spellings {
        for clause in [
            format!("fn g(r: R) -> Int requires {{ let y: Int = {sp}; true }} = 0"),
            format!("fn g(r: R) -> Int ensures {{ let y: Int = {sp}; result == 0 }} = 0"),
        ] {
            for src in [
                format!("struct R {{}}\n{pure_f}\n{clause}\n"),
                format!("{clause}\n{pure_f}\nstruct R {{}}\n"),
            ] {
                let c = check(&src);
                assert!(c.ok(), "expected `{sp}` to be accepted:\n{}", c.render());
            }
        }
    }
    // A recursive or effectful callee is still refused in every spelling.
    let rec_f = "total fn f(r: R, x: Int) -> Int decreases x = if x <= 0 { 0 } else { f(r, x - 1) }";
    let eff_f = "fn f(r: R, x: Int) -> Int ! Console { println(\"f\"); x + 1 }";
    for sp in spellings {
        let rec = check(&format!("struct R {{}}\n{rec_f}\nfn g(r: R) -> Int requires {{ let y: Int = {sp}; true }} = 0\n"));
        assert!(error_codes(&rec).contains(&"E_RECURSIVE_CONTRACT".to_string()), "`{sp}` should reject recursive f:\n{}", rec.render());
        let eff = check(&format!("struct R {{}}\n{eff_f}\nfn g(r: R) -> Int requires {{ let y: Int = {sp}; true }} = 0\n"));
        let codes = error_codes(&eff);
        assert!(codes.contains(&"E_IMPURE_CONTRACT".to_string()), "`{sp}` should reject effectful f:\n{}", eff.render());
        assert!(!codes.contains(&"E_RECURSIVE_CONTRACT".to_string()), "`{sp}` should not also emit E_RECURSIVE_CONTRACT:\n{}", eff.render());
    }
    // Piped O(n) comparisons are refused in every spelling, matching `a.cmp(b)`.
    for sp in ["a.cmp(b)", "b |> a.cmp", "b |> a.cmp()", "b |> a.cmp(_)"] {
        let c = check(&format!("fn f(a: Array[Int], b: Array[Int]) -> Bool\n  requires (({sp}) == Equal)\n{{\n  true\n}}\n"));
        assert!(error_codes(&c).contains(&"E_RECURSIVE_CONTRACT".to_string()), "`{sp}` should emit E_RECURSIVE_CONTRACT:\n{}", c.render());
    }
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

    // A closure capturing a linear Dir: still natively unsupported (since
    // v0.3 multi-shot handlers are not; `multi.ker` runs natively).
    dir.write(
        "dircap.ker",
        "fn main() -> Unit ! {Console, FS} {\n  let r = attempt(fn() {\n    fs::open_read_dir(\".\", fn(d) {\n      let f = fn() { d.read_at(\"dircap.ker\") }\n      match f() { Ok(_) => 1, Err(_) => 2 }\n    })\n  })\n  println(show(r))\n}\n",
    );
    let o = ker_in(&dir.0, &["run", "--native", "multi.ker"]);
    assert_eq!((code(&o), stdout(&o).as_str()), (0, "[1, 2]\n"), "stderr:\n{}", stderr(&o));

    // `ker run --native` fails loudly (exit 1) and hints `--allow-eval-fallback` / `--eval`.
    let o = ker_in(&dir.0, &["run", "--native", "dircap.ker"]);
    assert_eq!(code(&o), 1, "stdout:\n{}\nstderr:\n{}", stdout(&o), stderr(&o));
    assert!(stdout(&o).is_empty(), "{}", stdout(&o));
    assert!(stderr(&o).contains("E_NATIVE_UNSUPPORTED"), "{}", stderr(&o));
    assert!(stderr(&o).contains("--allow-eval-fallback"), "{}", stderr(&o));
    assert!(stderr(&o).contains("--eval"), "{}", stderr(&o));

    // `ker run --native --allow-eval-fallback` explicitly falls back and succeeds!
    let o = ker_in(&dir.0, &["run", "--native", "--allow-eval-fallback", "dircap.ker"]);
    assert_eq!(code(&o), 0, "stderr:\n{}", stderr(&o));
    assert_eq!(stdout(&o), "Ok(1)\n");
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

fn bad_fmt(x: a) -> String where Display[a] {
  \"{x:.2d}\"
}

fn calls_bad_fmt() -> String {
  bad_fmt(1)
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

    assert!(entry("bad_fmt").may_trap, "a format spec on a type parameter can trap E_FORMAT_SPEC");
    assert!(entry("calls_bad_fmt").may_trap, "transitive callee with format spec may trap");
    assert!(!entry("plain_interp").may_trap, "plain Int interpolation without format spec is trap-free");
    assert!(entry("cmp_bad_arr").may_trap, "structural Array == with trapping custom Eq may trap");
    assert!(!entry("cmp_good_arr").may_trap, "structural Array == with trap-free custom Eq is trap-free");
    assert!(entry("show_bad_arr").may_trap, "show on Array of trapping custom Show may trap");
}

#[test]
fn an_inferred_bound_dispatches_like_the_same_bound_written_out() {
    // A goal an unannotated function keeps as a bound is proved by that
    // bound, so its code dispatches on it: what it may run, for the audit
    // and for `@exact`, is what the annotated twin may run. For a type with
    // unknown parts (`TT[Box[a]]`) and for a plain type variable (`UU[a]`),
    // at top level and in a local `fn`.
    let src = "trait TT[a] { fn tt(self: a, x: Int) -> Int }\n\
type Box[a] = B(Array[a])\n\
impl TT[Box[Int]] { fn tt(self, x) { x * x } }\n\
impl TT[Box[String]] { fn tt(self, x) { debug_trace(\"z\", x) } }\n\
trait UU[a] { fn uu(self: a, x: Int) -> Int }\n\
impl UU[Int] { fn uu(self, x) { x * x } }\n\
impl UU[String] { fn uu(self, x) { debug_trace(\"z\", x) } }\n\
fn f_open(xs, x) { B(xs).tt(x) }\n\
fn f_annot(xs: Array[a], x: Int) -> Int where TT[Box[a]] { B(xs).tt(x) }\n\
fn g_open(y, x) { y.uu(x) }\n\
fn g_annot(y: a, x: Int) -> Int where UU[a] { y.uu(x) }\n\
fn g_local(y, x) { fn go(z) { z.uu(x) }\n go(y) }\n";
    let c = check(src);
    assert!(c.ok(), "{}", c.render());
    let a = tools::audit(&c);
    let entry = |name: &str| a.entries.iter().find(|e| e.name == name).unwrap_or_else(|| panic!("missing {}", name));
    for name in ["f_open", "f_annot", "g_open", "g_annot", "g_local"] {
        let e = entry(name);
        assert!(e.may_overflow && e.debug_trace, "{name} may run either impl: {e:?}");
    }

    let exact = "use std::tensor\n\
trait TT[a] { fn tt(self: a, x: Tensor[Float, Fin[3]]) -> Float }\n\
type Box[a] = B(Array[a])\n\
impl TT[Box[Int]] { fn tt(self, x) { tensor::reduce_sum(x) } }\n\
impl TT[Box[String]] { fn tt(self, x) { tensor::sum_strict(x) } }\n\
impl TT[Int] { fn tt(self, x) { tensor::reduce_sum(x) } }\n\
impl TT[String] { fn tt(self, x) { tensor::sum_strict(x) } }\n";
    for f in [
        "@exact fn e(xs, x) { B(xs).tt(x) }",
        "@exact fn e(xs: Array[a], x: Tensor[Float, Fin[3]]) -> Float where TT[Box[a]] { B(xs).tt(x) }",
        "@exact fn e(y, x) { y.tt(x) }",
        "@exact fn e(y: a, x: Tensor[Float, Fin[3]]) -> Float where TT[a] { y.tt(x) }",
        "@exact fn e(y, x) { fn go(z) { z.tt(x) }\n go(y) }",
        "@exact fn e(xs, x) { fn go(ys) { B(ys).tt(x) }\n go(xs) }",
    ] {
        let c = check(&format!("{exact}{f}\n"));
        assert!(error_codes(&c).contains(&"E_EXACT_INDIRECT_CALL".to_string()), "{f}\n{}", c.render());
    }
}

#[test]
fn cli_version_and_subcommand_help() {
    let dir = TempDir::new("cli-help");
    // The CLI reports the language release (1.2.0), which the crate version now matches.
    let expected_ver = "ker 1.2.0".to_string();
    assert_eq!(env!("CARGO_PKG_VERSION"), "1.2.0");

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
fn f(c: Bool) -> Int
  ensures result == 1
{
  var n = 1
  match true {
    _ if { n = 2; c } => 1,
    _ => { return n },
  }
}
fn main() ! Console {
  println(show(f(false)))
}
";
    // A guard known to be false: the later arm always returns the written `n`.
    let decided = check(&bad.replace("fn f(c: Bool)", "fn f()").replace("n = 2; c", "n = 2; false").replace("f(false)", "f()"));
    assert!(decided.errors().any(|d| d.code == "E_CONTRACT_FAILS"), "{}", decided.render());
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


// ---------------------------------------------------------------------------
// 9. Wave 2b-2B: `verify-proved` oracle for proved domain obligations, and
//    prover-backed `ker audit` obligation / `ensures` counts.

/// A `total fn` corpus whose index, key, divisor and `array::dot`
/// obligations the prover discharges (loops over `range`, `indices`,
/// `enumerate`, guards, `requires`, recursion with `decreases`, local
/// `total fn`s, in-place updates).
const TOTAL_DOMAIN_CORPUS: &str = r#"total fn dot_range(xs: Array[Int], ys: Array[Int]) -> Int
  requires len(xs) == len(ys)
{
  var acc = 0
  for i in range(0, len(xs)) {
    acc = acc + xs[i] * ys[i]
  }
  acc
}

total fn dot_enum(xs: Array[Int], ys: Array[Int]) -> Int
  requires len(xs) == len(ys)
{
  var acc = 0
  for (i, x) in xs.enumerate() {
    acc = acc + x * ys[i]
  }
  acc
}

total fn stencil(xs: Array[Int]) -> Array[Int] {
  var out: Array[Int] = []
  for i in range(1, len(xs) - 1) {
    out = push(out, xs[i - 1] + xs[i] + xs[i + 1])
  }
  out
}

total fn ring(xs: Array[Int], k: Int) -> Int
  requires len(xs) > 0
{
  xs[k % len(xs)]
}

total fn last_or(xs: Array[Int], d: Int) -> Int {
  if len(xs) > 0 { xs[len(xs) - 1] } else { d }
}

total fn bsearch(xs: Array[Int], want: Int, lo: Int, hi: Int) -> Int
  requires 0 <= lo and lo <= hi and hi <= len(xs)
  decreases hi - lo
{
  if lo >= hi {
    -1
  } else {
    let mid = int::quot(lo + hi, 2)
    if xs[mid] == want {
      mid
    } else if xs[mid] < want {
      bsearch(xs, want, mid + 1, hi)
    } else {
      bsearch(xs, want, lo, mid)
    }
  }
}

total fn search(xs: Array[Int], want: Int) -> Int {
  bsearch(xs, want, 0, len(xs))
}

total fn count_of(d: Dict[String, Int], k: String) -> Int {
  if d.contains(k) { d[k] + 1 } else { 0 }
}

total fn sorted_count(d: SortedDict[Int, Int], k: Int) -> Int
  requires d.contains(k)
{
  d[k]
}

total fn safe_div(a: Int, b: Int) -> Int {
  if b != 0 { int::quot(a, b) + int::rem(a, b) + a % b } else { 0 }
}

total fn dotf(a: Array[Float], b: Array[Float]) -> Float {
  if len(a) == len(b) { array::dot(a, b) } else { 0.0 }
}

total fn with_local(xs: Array[Int]) -> Int {
  total fn first(ys: Array[Int]) -> Int {
    if len(ys) > 0 { ys[0] } else { 0 }
  }
  first(xs) + first([7])
}

total fn bump(xs0: Array[Int]) -> Array[Int] {
  var xs = xs0
  for i in range(0, len(xs)) {
    xs[i] = xs[i] + 1
  }
  xs
}

test "total corpus runs under verify-proved" {
  assert dot_range([1, 2, 3], [4, 5, 6]) == 32
  assert dot_enum([1, 2, 3], [4, 5, 6]) == 32
  assert stencil([1, 2, 3, 4, 5]) == [6, 9, 12]
  assert stencil([]) == []
  assert ring([10, 20, 30], -1) == 30
  assert ring([10, 20, 30], 7) == 20
  assert last_or([], 9) == 9
  assert last_or([1, 2], 9) == 2
  assert search([1, 3, 5, 7, 9], 7) == 3
  assert search([1, 3, 5, 7, 9], 4) == -1
  assert search([], 4) == -1
  assert count_of(["a": 1], "a") == 2
  assert count_of(["a": 1], "z") == 0
  assert safe_div(-7, 2) == -3
  assert safe_div(7, 0) == 0
  assert dotf([1.0, 2.0], [3.0, 4.0]) == 11.0
  assert dotf([1.0], []) == 0.0
  assert with_local([5]) == 12
  assert bump([1, 2]) == [2, 3]
}

fn main() -> Unit ! Console {
  println(show(search([2, 4, 6], 6)))
}
"#;

const DOMAIN_MSG: &str = "statically proved domain obligation failed";

/// `proved` checks of domain obligations in every function lowered from
/// `origin` (instances and lifted lambdas / local `fn`s), or in all
/// functions when `origin` is `None`.
fn domain_checks(p: &ker::core_ir::Program, origin: Option<&str>) -> usize {
    let mut n = 0;
    for f in p.functions.iter().filter(|f| origin.is_none() || f.origin.as_deref() == origin) {
        let mut stack = vec![&f.body];
        while let Some(e) = stack.pop() {
            match e {
                ker::core_ir::IrExpr::Let { rhs, body, .. } => {
                    if let ker::core_ir::IrRhs::ContractCheck { proved, message, kind, .. } = rhs {
                        if message.starts_with(DOMAIN_MSG) {
                            assert!(*proved, "domain checks are only emitted as proved checks: {message}");
                            assert_eq!(*kind, ker::core_ir::ContractKind::Assert);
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
    }
    n
}

#[test]
fn verify_proved_retains_proved_index_key_divisor_and_dot_checks() {
    let src = "\
total fn get(xs: Array[Int], i: Int) -> Int
  requires 0 <= i and i < len(xs)
{
  xs[i]
}

total fn lookup(d: Dict[String, Int], k: String) -> Int {
  if d.contains(k) { d[k] } else { 0 }
}

total fn sorted_lookup(d: SortedDict[Int, Int], k: Int) -> Int
  requires d.contains(k)
{
  d[k]
}

total fn qr(a: Int, b: Int) -> Int
  requires b != 0
{
  int::quot(a, b) + a % b + int::rem(a, b)
}

total fn dotp(a: Array[Float], b: Array[Float]) -> Float
  requires len(a) == len(b)
{
  array::dot(a, b)
}

fn plain(xs: Array[Int], i: Int, b: Int) -> Int {
  xs[i] % b
}

fn main() -> Unit ! Console {
  let s = sorted_dict::from_array([(1, 10)])
  println(show(get([1, 2, 3], 2) + lookup([\"a\": 1], \"a\") + sorted_lookup(s, 1) + qr(7, 2) + plain([4], 0, 3)))
  println(show(dotp([1.0, 2.0], [3.0, 4.0])))
}
";
    let c = check(src);
    assert!(c.ok(), "{}", c.render());

    // The prover's record: every proved site, by kind.
    use ker::contracts::DomainKind;
    let proved = c.obligations.proved_domain_checks();
    let count = |k: DomainKind| proved.values().filter(|v| **v == k).count();
    assert_eq!(count(DomainKind::ArrayIndex), 1, "{:?}", c.obligations);
    assert_eq!(count(DomainKind::KeyIndex), 2, "{:?}", c.obligations);
    assert_eq!(count(DomainKind::Divisor), 3, "{:?}", c.obligations);
    assert_eq!(count(DomainKind::DotLength), 1, "{:?}", c.obligations);
    let plain_def = c.resolved.defs.iter().find(|d| d.name == "plain").unwrap().id;
    let plain_sites: Vec<_> = c.obligations.for_def(plain_def).collect();
    assert_eq!(plain_sites.len(), 2, "{:?}", plain_sites);
    assert!(plain_sites.iter().all(|s| !s.proved), "plain `fn` sites are never proved: {:?}", plain_sites);

    // Default and release lowering add no duplicate checks.
    let p_default = ker::lower::lower_program_with(&c, false, false).expect("lower default");
    let p_release = ker::lower::lower_program_with(&c, true, false).expect("lower release");
    assert_eq!(domain_checks(&p_default, None), 0);
    assert_eq!(domain_checks(&p_release, None), 0);

    // `verify-proved` guards each proved operation with a `proved` check.
    let p = ker::lower::lower_program_with(&c, false, true).expect("lower verify-proved");
    assert_eq!(domain_checks(&p, Some("get")), 2, "`0 <= i` and `i < len(xs)`");
    assert_eq!(domain_checks(&p, Some("lookup")), 1, "`d.has(k)`");
    assert_eq!(domain_checks(&p, Some("sorted_lookup")), 1, "`d.has(k)`");
    assert_eq!(domain_checks(&p, Some("qr")), 3, "`b != 0` for quot, `%` and rem");
    assert_eq!(domain_checks(&p, Some("dotp")), 1, "`len(a) == len(b)`");
    assert_eq!(domain_checks(&p, Some("plain")), 0, "unproved sites keep only their ordinary run-time checks");
    let ir = p.to_string();
    assert!(ir.contains("check assert (proved)"), "{}", ir);
    for what in ["0 <= i for `xs[i]`", "i < len(xs) for `xs[i]`", "d.has(k) for `d[k]`", "b != 0", "len(a) == len(b)"] {
        assert!(ir.contains(&format!("{DOMAIN_MSG}: {what}")), "missing `{what}` in:\n{ir}");
    }

    // The guarded program still runs, with no soundness-bug firing.
    let mut host = ker::eval::CaptureHost::default();
    ker::eval::run_main_with(&p, &mut host).unwrap_or_else(|e| panic!("trap: {}", e));
    assert_eq!(host.stdout, "20\n11.0\n");
    let dir = TempDir::new("vp-domain");
    dir.write("p.ker", src);
    let o = ker_in(&dir.0, &["run", "--contracts=verify-proved", "p.ker"]);
    assert_eq!(code(&o), 0, "stdout:\n{}\nstderr:\n{}", stdout(&o), stderr(&o));
    assert!(!stderr(&o).contains("E_PROVER_SOUNDNESS_BUG"), "{}", stderr(&o));
}

const RC2_VERIFY_PROVED: &str = "\
total fn set_arr(xs0: Array[Int], i: Int) -> Array[Int]
  requires 0 <= i and i < len(xs0)
{
  var xs = xs0
  xs[i] = 5
  xs
}

total fn add_arr(xs0: Array[Int], i: Int) -> Array[Int]
  requires 0 <= i and i < len(xs0)
{
  var xs = xs0
  xs[i] += 1
  xs
}

total fn add_dict(m0: Dict[String, Int], k: String) -> Dict[String, Int]
  requires m0.contains(k)
{
  var m = m0
  m[k] += 1
  m
}

total fn dot_method(a: Array[Float], b: Array[Float]) -> Float
  requires len(a) == len(b)
{
  a.dot(b)
}

total fn dot_pipe(a: Array[Float], b: Array[Float]) -> Float
  requires len(a) == len(b)
{
  a |> array::dot(_, b)
}

total fn pipe_quot(x: Int, y: Int) -> Int
  requires y != 0
{
  x |> int::quot(_, y)
}

total fn idx_method(xs: Array[Int], i: Int) -> Int
  requires 0 <= i and i < len(xs)
{
  index(xs, i)
}

total fn proved_assert(x: Int) -> Int
  requires x > 0
{
  assert x > 0
  x
}

total fn countdown(n: Int) -> Int
  requires n >= 0
  decreases n
{
  if n == 0 { 0 } else { countdown(n - 1) }
}

fn main() -> Unit ! Console {
  println(show(set_arr([1, 2], 1)))
  println(show(add_arr([1, 2], 0)))
  println(show(add_dict([\"a\": 1], \"a\")))
  println(show(dot_method([1.0, 2.0], [3.0, 4.0])))
  println(show(dot_pipe([1.0, 2.0], [3.0, 4.0])))
  println(show(pipe_quot(7, 2)))
  println(show(idx_method([4, 5], 1)))
  println(show(proved_assert(3)))
  println(show(countdown(3)))
}
";

const RC2_VERIFY_PROVED_OUT: &str = "[1, 5]\n[2, 2]\n[\"a\": 2]\n11.0\n11.0\n3\n5\n3\n0\n";

/// `(proved)` contract checks (of any kind) in functions lowered from `origin`.
fn proved_checks(p: &ker::core_ir::Program, origin: &str) -> Vec<String> {
    let mut out = Vec::new();
    for f in p.functions.iter().filter(|f| f.origin.as_deref() == Some(origin)) {
        let mut stack = vec![&f.body];
        while let Some(e) = stack.pop() {
            match e {
                ker::core_ir::IrExpr::Let { rhs, body, .. } => {
                    if let ker::core_ir::IrRhs::ContractCheck { proved: true, message, .. } = rhs {
                        out.push(message.clone());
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
    }
    out
}

#[test]
fn rc2_h4_verify_proved_guards_assignments_methods_pipes_index_assert_and_decreases() {
    let c = check(RC2_VERIFY_PROVED);
    assert!(c.ok(), "{}", c.render());
    let p = ker::lower::lower_program_with(&c, false, true).expect("lower verify-proved");
    // Domain obligations: the assignment targets (`xs[i] = v`, `xs[i] += 1`,
    // `m[k] += 1`), dot/pipe calls that used to return before the check,
    // and a direct `index(xs, i)` call.
    for (f, n) in [("set_arr", 2), ("add_arr", 2), ("add_dict", 1), ("dot_method", 1), ("dot_pipe", 1), ("pipe_quot", 1), ("idx_method", 2)] {
        assert_eq!(domain_checks(&p, Some(f)), n, "{f}:\n{p}");
    }
    // A proved `assert` and a proved `decreases` measure are `(proved)`
    // checks too, so a wrong proof is blamed on the prover.
    assert!(!proved_checks(&p, "proved_assert").is_empty(), "{p}");
    assert!(proved_checks(&p, "countdown").iter().any(|m| m.contains("decreases") || m.contains("measure")), "{:?}\n{p}", proved_checks(&p, "countdown"));
    // Default lowering still adds none of them.
    let d = ker::lower::lower_program_with(&c, false, false).expect("lower default");
    assert_eq!(domain_checks(&d, None), 0);
    for f in ["proved_assert", "countdown"] {
        assert!(proved_checks(&d, f).is_empty(), "{f}");
    }
    // The guarded program runs on the evaluator...
    let mut host = ker::eval::CaptureHost::default();
    ker::eval::run_main_with(&p, &mut host).unwrap_or_else(|e| panic!("trap: {}", e));
    assert_eq!(host.stdout, RC2_VERIFY_PROVED_OUT);
    let dir = TempDir::new("rc2-vp");
    dir.write("p.ker", RC2_VERIFY_PROVED);
    let o = ker_in(&dir.0, &["run", "--eval", "--contracts=verify-proved", "p.ker"]);
    assert_eq!((code(&o), stdout(&o)), (0, RC2_VERIFY_PROVED_OUT.to_string()), "{}", stderr(&o));
    // ...and natively, with every check present in the generated C.
    let o = ker_in(&dir.0, &["build", "--keep-c", "--contracts=verify-proved", "-o", "vp", "p.ker"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let csrc = std::fs::read_to_string(dir.0.join("vp.c")).expect("kept C");
    let in_c = csrc.matches("statically proved, so the prover is unsound").count();
    assert!(in_c >= 11, "expected the 10 domain checks and the assert in the C, found {in_c}");
    let run = Command::new(dir.0.join("vp")).output().expect("run native");
    assert_eq!((code(&run), stdout(&run)), (0, RC2_VERIFY_PROVED_OUT.to_string()), "{}", stderr(&run));
}

#[test]
fn rc2_m_total_fn_proves_slice_split_and_shift_domains() {
    let rejected = [
        ("sl", "total fn sl(s: String, a: Int, b: Int) -> String {\n  str::slice(s, a, b)\n}\n"),
        ("sp", "total fn sp(s: String, sep: String) -> Array[String] {\n  str::split(s, sep)\n}\n"),
        ("shl", "total fn shl(x: Int, n: Int) -> Int {\n  bit_shl(x, n)\n}\n"),
        ("shr", "total fn shr(x: Int, n: Int) -> Int {\n  bit_shr(x, n)\n}\n"),
        ("shl_pipe", "total fn shl_pipe(x: Int, n: Int) -> Int {\n  x |> bit_shl(_, n)\n}\n"),
        // `len` counts UTF-8 bytes, `slice` takes char indices.
        ("bytes", "total fn bytes(s: String, b: Int) -> String\n  requires 0 <= b and b <= len(s)\n{\n  str::slice(s, 0, b)\n}\n"),
        ("neg_shift", "total fn neg_shift(x: Int) -> Int {\n  bit_shl(x, 64)\n}\n"),
        ("empty_sep", "total fn empty_sep(s: String) -> Array[String] {\n  str::split(s, \"\")\n}\n"),
    ];
    for (name, src) in rejected {
        let c = check(src);
        assert!(error_codes(&c).contains(&"E_TOTAL_OBLIGATION".to_string()), "{name} must be rejected:\n{}", c.render());
    }
    let accepted = "\
total fn ok_sp(s: String) -> Array[String] {
  str::split(s, \",\")
}

total fn ok_sp2(s: String, sep: String) -> Array[String]
  requires len(sep) > 0
{
  str::split(s, sep)
}

total fn ok_shl(x: Int) -> Int {
  bit_shl(x, 3) + bit_shr(x, 63)
}

total fn ok_shl2(x: Int, n: Int) -> Int {
  if 0 <= n and n < 64 { bit_shl(x, n) } else { 0 }
}

total fn ok_sl(s: String, a: Int, b: Int) -> String {
  let n = str::char_len(s)
  if 0 <= a and a <= b and b <= n { str::slice(s, a, b) } else { \"\" }
}

total fn ok_sl2(s: String, a: Int, b: Int) -> String {
  if 0 <= a and a <= b and b <= s.char_len() { str::slice(s, a, b) } else { \"\" }
}

total fn ok_sl3() -> String {
  str::slice(\"h\u{e9}llo\", 1, 5)
}

total fn ok_sl4(s: String) -> String {
  str::slice(s, 0, str::char_len(s))
}

fn main() -> Unit ! Console {
  println(\"{ok_sp(\"a,b\")} {ok_sp2(\"a-b\", \"-\")} {ok_shl(8)} {ok_shl2(1, 4)} {ok_sl(\"abc\", 1, 3)} {ok_sl2(\"abc\", 0, 9)} {ok_sl3()} {ok_sl4(\"xy\")}\")
}
";
    let c = check(accepted);
    assert!(c.ok(), "{}", c.render());
    let dir = TempDir::new("rc2-total-domain");
    dir.write("p.ker", accepted);
    let o = ker_in(&dir.0, &["run", "--contracts=verify-proved", "p.ker"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert_eq!(stdout(&o), "[\"a\", \"b\"] [\"a\", \"b\"] 64 16 bc  \u{e9}llo xy\n");
    // A plain `fn` keeps the run-time trap and is not rejected.
    let plain = check("fn sl(s: String, a: Int, b: Int) -> String {\n  str::slice(s, a, b)\n}\n");
    assert!(plain.ok(), "{}", plain.render());
}

/// Forge every recorded proof: each new guard then fires as a prover bug.
#[test]
fn rc2_h4_forged_proofs_on_new_guards_blame_the_prover() {
    for (call, f) in [("set_arr([1], 3)", "set_arr"), ("add_dict([\"a\": 1], \"b\")", "add_dict"), ("idx_method([1], 4)", "idx_method"), ("pipe_quot(1, 0)", "pipe_quot")] {
        let src = RC2_VERIFY_PROVED.replace("total fn", "fn").replace("  requires 0 <= i and i < len(xs0)\n", "").replace("  requires 0 <= i and i < len(xs)\n", "").replace("  requires m0.contains(k)\n", "").replace("  requires y != 0\n", "");
        let main_at = src.find("fn main()").unwrap();
        let src = format!("{}fn main() -> Unit ! Console {{\n  println(show({call}))\n}}\n", &src[..main_at]);
        let mut c = check(&src);
        assert!(c.ok(), "{}", c.render());
        for s in c.obligations.sites.iter_mut() {
            s.proved = true;
        }
        let forged = ker::lower::lower_program_with(&c, false, true).expect("lower");
        assert!(domain_checks(&forged, Some(f)) >= 1, "{f}");
        let e = ker::eval::run_main_with(&forged, &mut ker::eval::CaptureHost::default()).expect_err("traps");
        assert_eq!(e.code, "E_PROVER_SOUNDNESS_BUG", "{f}: {}", e);
    }
}

#[test]
fn verify_proved_domain_check_fires_as_prover_soundness_bug_when_the_proof_is_wrong() {
    // Forge the prover's record (as a prover bug would): mark the plain
    // `fn`'s unproved index and divisor as proved. The oracle must then
    // blame the prover, before the operation's ordinary trap.
    let src = "\
fn at(xs: Array[Int], i: Int) -> Int {
  xs[i]
}

fn div(a: Int, b: Int) -> Int {
  int::quot(a, b)
}

fn main() -> Unit ! Console {
  println(show(at([1], 5)))
}
";
    let div_main = src.replace("show(at([1], 5))", "show(div(1, 0))");
    // Lowering starts from `main`: only the called function is lowered.
    for (src, ordinary, n_checks) in [(src.to_string(), "E_TRAP_BOUNDS", 2), (div_main, "E_TRAP_DIV_ZERO", 1)] {
        let mut c = check(&src);
        assert!(c.ok(), "{}", c.render());
        let honest = ker::lower::lower_program_with(&c, false, true).expect("lower");
        assert_eq!(domain_checks(&honest, None), 0, "nothing in a plain `fn` is proved");
        let e = ker::eval::run_main_with(&honest, &mut ker::eval::CaptureHost::default()).expect_err("traps");
        assert_eq!(e.code, ordinary, "{}", e);
        for s in c.obligations.sites.iter_mut() {
            s.proved = true;
        }
        let forged = ker::lower::lower_program_with(&c, false, true).expect("lower");
        assert_eq!(domain_checks(&forged, None), n_checks, "two index checks, or one divisor check");
        let e = ker::eval::run_main_with(&forged, &mut ker::eval::CaptureHost::default()).expect_err("traps");
        assert_eq!(e.code, "E_PROVER_SOUNDNESS_BUG", "{}", e);
        // Default lowering never emits them, even from a forged record.
        let default = ker::lower::lower_program_with(&c, false, false).expect("lower");
        assert_eq!(domain_checks(&default, None), 0);
    }
}

/// ```ker fences of a Markdown file.
fn ker_fences(md: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur: Option<String> = None;
    for line in md.lines() {
        match (&mut cur, line.trim()) {
            (None, "```ker") => cur = Some(String::new()),
            (Some(_), "```") => out.push(cur.take().unwrap()),
            (Some(buf), _) => {
                buf.push_str(line);
                buf.push('\n');
            }
            (None, _) => {}
        }
    }
    out
}

#[test]
fn verify_proved_total_fn_corpus_fires_no_prover_soundness_bug() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut corpus: Vec<(String, String)> = vec![("inline corpus".to_string(), TOTAL_DOMAIN_CORPUS.to_string())];
    for dir in ["examples", "tests/programs"] {
        let mut files: Vec<PathBuf> = std::fs::read_dir(root.join(dir)).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "ker")).collect();
        files.sort();
        for f in files {
            if f.file_name().is_some_and(|n| n.to_string_lossy().contains("hole")) {
                continue;
            }
            corpus.push((f.display().to_string(), std::fs::read_to_string(&f).unwrap()));
        }
    }
    for md in ["TUTORIAL.md", "docs/reference/01-surface-and-effects.md"] {
        for (i, block) in ker_fences(&std::fs::read_to_string(root.join(md)).unwrap()).into_iter().enumerate() {
            corpus.push((format!("{md} block #{}", i + 1), block));
        }
    }
    let corpus: Vec<_> = corpus.into_iter().filter(|(_, s)| s.contains("total fn")).collect();
    assert!(corpus.len() >= 5, "expected a real `total fn` corpus, got {}", corpus.len());

    let dir = TempDir::new("vp-corpus");
    let mut proved_checks = 0;
    for (i, (label, src)) in corpus.iter().enumerate() {
        let c = check(src);
        assert!(c.ok(), "{label}:\n{}", c.render());
        let p = ker::lower::lower_program_with(&c, false, true).unwrap_or_else(|_| panic!("{label}: lower verify-proved"));
        proved_checks += domain_checks(&p, None);
        let file = format!("c{i}.ker");
        dir.write(&file, src);
        let mut cmds: Vec<&str> = Vec::new();
        if src.contains("test \"") {
            cmds.push("test");
        }
        if src.contains("fn main(") {
            cmds.push("run");
        }
        for cmd in cmds {
            let base = ker_in(&dir.0, &[cmd, &file]);
            let o = ker_in(&dir.0, &[cmd, "--contracts=verify-proved", &file]);
            let all = format!("{}{}", stdout(&o), stderr(&o));
            assert!(!all.contains("E_PROVER_SOUNDNESS_BUG"), "{label} ({cmd}):\n{all}");
            assert_eq!(code(&o), code(&base), "{label} ({cmd}): verify-proved changed the outcome:\n{all}");
        }
    }
    // The oracle actually ran: the corpus's proved sites became checks.
    assert!(proved_checks >= 20, "only {proved_checks} proved domain checks across the corpus");
}

#[test]
fn audit_reports_prover_backed_obligation_and_ensures_counts() {
    let src = "\
total fn pick(xs: Array[Int], i: Int, d: Int) -> Int
  requires 0 <= i and i < len(xs)
  requires d != 0
  ensures d != 0
  ensures result >= 0
{
  int::quot(xs[i], d)
}

total fn use_pick(xs: Array[Int]) -> Int {
  if len(xs) > 0 { pick(xs, 0, 2) } else { 0 }
}

fn raw(xs: Array[Int], i: Int) -> Int {
  xs[i]
}

fn id(x: Int) -> Int {
  x
}
";
    let c = check(src);
    assert!(c.ok(), "{}", c.render());
    let a = tools::audit(&c);

    // JSON: exact counts per definition; the existing fields are unchanged.
    let json = a.to_json();
    let defs = json.get("definitions").and_then(|d| d.as_array()).unwrap();
    let row = |name: &str| {
        let d = defs.iter().find(|d| d.get("name").and_then(|n| n.as_str()) == Some(name)).unwrap_or_else(|| panic!("missing {name}"));
        let n = |k: &str| d.get(k).and_then(|v| v.as_i64()).unwrap_or_else(|| panic!("{name}.{k}"));
        (n("proved_obligations"), n("unproved_domain_obligations"), n("proved_ensures"), n("total_ensures"), d.get("may_trap").and_then(|v| v.as_bool()).unwrap(), d.get("termination").and_then(|v| v.as_str()).unwrap().to_string())
    };
    // `pick`: index + divisor proved; `ensures d != 0` proved, `ensures result >= 0` stays a run-time check.
    assert_eq!(row("pick"), (2, 0, 1, 2, true, "proved".to_string()));
    // `use_pick`: both callee `requires` proved at the call.
    assert_eq!(row("use_pick"), (2, 0, 0, 0, true, "proved".to_string()));
    // Plain `fn`: its index is not statically proved.
    assert_eq!(row("raw"), (0, 1, 0, 0, true, "proved".to_string()));
    assert_eq!(row("id"), (0, 0, 0, 0, false, "proved".to_string()));
    let pick = a.entries.iter().find(|e| e.name == "pick").unwrap();
    assert_eq!((pick.proved_obligations, pick.unproved_domain_obligations, pick.proved_ensures, pick.total_ensures), (2, 0, 1, 2));

    // Text: one line per definition with something to report, none otherwise.
    let text = a.render();
    let lines: Vec<&str> = text.lines().filter(|l| l.contains("obligations:")).map(|l| l.trim()).collect();
    assert_eq!(
        lines,
        vec![
            "obligations: 2 proved, 0 unproved; ensures: 1/2 proved",
            "obligations: 0 proved, 1 unproved; ensures: 0/0 proved",
            "obligations: 2 proved, 0 unproved; ensures: 0/0 proved",
        ],
        "{text}"
    );
    let id_block: Vec<&str> = text.lines().skip_while(|l| !l.trim_start().starts_with("id ")).take(3).collect();
    assert!(!id_block.iter().any(|l| l.contains("obligations:")), "{text}");
}

#[test]
fn audit_may_overflow_detects_compound_assign_in_loops_and_nested_blocks() {
    let src = "\
total fn sum_for(xs: Array[Int]) -> Int {
  var total = 0
  for i in range(0, len(xs)) {
    total += xs[i]
  }
  total
}

fn sum_while(n: Int) -> Int {
  var total = 0
  var i = 0
  while i < n {
    total += i
    i += 1
  }
  total
}

fn sub_in_if(flag: Bool, x: Int) -> Int {
  var acc = 10
  if flag {
    acc -= x
  }
  acc
}

fn mul_in_local(x: Int) -> Int {
  fn step(v: Int) -> Int {
    var r = 2
    r *= v
    r
  }
  step(x)
}

fn safe_float_for(xs: Array[Float]) -> Float {
  var total = 0.0
  for i in range(0, len(xs)) {
    total += xs[i]
  }
  total
}
";
    let c = check(src);
    assert!(c.ok(), "{}", c.render());
    let a = tools::audit(&c);
    let may_ov = |name: &str| {
        a.entries
            .iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| panic!("missing audit entry for {name}"))
            .may_overflow
    };
    assert!(may_ov("sum_for"), "for-loop += on Int must set may_overflow");
    assert!(may_ov("sum_while"), "while-loop += on Int must set may_overflow");
    assert!(may_ov("sub_in_if"), "if-block -= on Int must set may_overflow");
    assert!(may_ov("mul_in_local"), "local fn *= on Int must set may_overflow");
    assert!(!may_ov("safe_float_for"), "for-loop += on Float must not set may_overflow");
}

#[test]
fn audit_rows_for_lets_and_trait_defaults_follow_what_their_code_runs() {
    let src = "\
trait Sq[a] {
  fn sq(x: a) -> Int
  fn sq2(x: a) -> Int { sq(x) * sq(x) }
  fn loud(x: a) -> () ! {Stdout} { println(\"{sq(x)}\") }
  fn pick(x: a) -> Bool { [true, false][sq(x)] }
}

impl Sq[Int] {
  fn sq(x: Int) -> Int { x * x }
}

trait Chain[a] {
  total fn triple(x: a, n: Int) -> Int { n * 3 }
  total fn chained(x: a, n: Int) -> Int { triple(x, n) }
  fn shout(x: a) -> () ! {Stdout} { loud(1) }
}

impl Chain[Bool] {}

total fn call(n: Int) -> Int { chained(false, n) }

let big: Int = 4611686018427387904
let prod: Int = big * 4
let square: (Int) -> Int = fn(x) { x * x }

fn outer(n: Int) -> Int {
  fn inner(x: Int) -> Int { x * x }
  inner(n)
}

fn main() ! {Stdout} {
  println(\"{square(3)} {prod} {outer(2)} {sq2(3)} {pick(1)} {call(1)}\")
  loud(2)
  shout(true)
}
";
    let c = check(src);
    assert!(c.ok(), "{}", c.render());
    let a = tools::audit(&c);
    let row = |name: &str| a.entries.iter().find(|e| e.name == name).unwrap_or_else(|| panic!("missing audit entry for {name}"));
    // A default body is a callable of its own: what it may do flows to
    // the defaults and functions that run it.
    for name in ["prod", "square", "Sq.sq2", "outer", "main", "Chain.chained", "call"] {
        assert!(row(name).may_overflow && row(name).may_trap, "{name} may overflow");
    }
    assert!(!row("big").may_overflow && !row("big").may_trap, "a literal in range cannot trap");
    assert_eq!(row("Sq.loud").leaf_sinks, vec!["Stdout.println".to_string()]);
    let stdout_chain = row("Sq.loud").provenance.iter().find(|(l, _)| l == "Stdout").map(|(_, ch)| ch.join(" -> "));
    assert_eq!(stdout_chain.as_deref(), Some("Sq.loud -> Stdout.println"));
    let shout_chain = row("Chain.shout").provenance.iter().find(|(l, _)| l == "Stdout").map(|(_, ch)| ch.join(" -> "));
    assert_eq!(shout_chain.as_deref(), Some("Chain.shout -> Sq.loud -> Stdout.println"));
    assert_eq!((row("Sq.pick").proved_obligations, row("Sq.pick").unproved_domain_obligations), (0, 1));
    assert_eq!(row("Sq.sq2").unproved_domain_obligations, 0, "obligations of a sibling default are not this method's");
    // A local function's flags belong to the function that declares it.
    assert!(!a.entries.iter().any(|e| e.name.contains("::")), "{:?}", a.entries.iter().map(|e| &e.name).collect::<Vec<_>>());
}

#[test]
fn audit_reports_overflow_in_narrowing_conditional_updates_and_int_tensors() {
    let src = "\
total fn generic_lit() -> a where FromInt[a] { 300 }
total fn ok_i8_lit() -> I8 { 1 }
total fn if_add(c: Bool, x: Int) -> Int { var y = x; if c { y += 1 }; y }
fn if_idx(c: Bool, xs: Array[Int], i: Int) -> Array[Int] { var a = xs; if c { a[i] = 1 }; a }
total fn narrow_u64(n: Int) -> U64 { from_int(n) }
total fn t_add(a: Tensor[Int, Fin[1]], b: Tensor[Int, Fin[1]]) -> Tensor[Int, Fin[1]] { a + b }
total fn t_neg(a: Tensor[Int, Fin[1]]) -> Tensor[Int, Fin[1]] { tensor::neg(a) }
total fn t_scale(k: Int, a: Tensor[Int, Fin[1]]) -> Tensor[Int, Fin[1]] { tensor::scale(k, a) }
fn t_cast_i64(a: Tensor[Float, Fin[1]]) -> Tensor[Int, Fin[1]] { tensor::cast_i64(a) }
total fn t_float_add(a: Tensor[Float, Fin[1]], b: Tensor[Float, Fin[1]]) -> Tensor[Float, Fin[1]] { a + b }
";
    let c = check(src);
    assert!(c.ok(), "{}", c.render());
    let a = tools::audit(&c);
    let entry = |name: &str| {
        a.entries
            .iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| panic!("missing audit entry for {name}"))
    };
    for name in ["generic_lit", "if_add", "narrow_u64", "t_add", "t_neg", "t_scale", "t_cast_i64"] {
        let e = entry(name);
        assert!(e.may_overflow, "{name} must report may_overflow: true");
        assert!(e.may_trap, "{name} must report may_trap: true");
    }
    let idx_e = entry("if_idx");
    assert!(idx_e.may_trap, "if_idx must report may_trap: true");
    assert!(idx_e.unproved_domain_obligations >= 1, "if_idx has an unproved index obligation");

    let ok_e = entry("ok_i8_lit");
    assert!(!ok_e.may_overflow, "in-range 1 : I8 must stay may_overflow: false");
    assert!(!ok_e.may_trap, "in-range 1 : I8 must stay may_trap: false");

    let tf = entry("t_float_add");
    assert!(!tf.may_overflow, "float tensor addition must stay may_overflow: false");
}
