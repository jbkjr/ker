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

    // Float `x == x` checks `!is_nan(x)` and is NOT vacuous.
    let flt = check("fn not_nan(x: Float) -> Float\n  requires x == x\n{\n  x\n}\n");
    assert!(flt.ok(), "{}", flt.render());
    assert!(!warning_codes(&flt).contains(&"W_VACUOUS_CONTRACT".to_string()), "{}", flt.render());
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
    let c_eff = check("fn load(p: String) -> String {\n  read_file(p)\n}\n");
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

fn make_reader(p: String) -> () -> String ! {ReadFS} {
  fn() { read_file(p) }
}

fn leak_and_log(p: String) -> () -> String ! {ReadFS} ! {Stdout} {
  println(p)
  make_reader(p)
}

fn fake_fs(body: () -> String ! {ReadFS, Stdout}) -> String {
  handle handle body() {
    read_file(_) => resume(\"stub\"),
  } {
    println(_) => resume(()),
    print(_) => resume(()),
  }
}

fn main() -> Unit ! {Stdout} {
  println(show(pure_id(1)))
}
";
    // Note: use valid Ker return type for `leak_and_log`: `fn leak_and_log(p: String) -> (() -> String ! {ReadFS}) ! {Stdout}`
    let src = src.replace(
        "fn leak_and_log(p: String) -> () -> String ! {ReadFS} ! {Stdout}",
        "fn leak_and_log(p: String) -> (() -> String ! {ReadFS}) ! {Stdout}",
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

    // pure_id: proved, trap-free, no debug_trace, no leaf_sinks, has dep_digest.
    let pid = def("pure_id");
    assert_eq!(jstr(pid, "termination"), "proved");
    assert!(!jbool(pid, "may_trap"));
    assert!(!jbool(pid, "debug_trace"));
    assert!(jarr(pid, "leaf_sinks").is_empty());
    assert!(jarr(pid, "intercepts_host").is_empty());
    assert_eq!(jstr(pid, "dep_digest").len(), 64);

    // may_overflow: proved termination, may_trap = true (checked Int `+`).
    let mo = def("may_overflow");
    assert_eq!(jstr(mo, "termination"), "proved");
    assert!(jbool(mo, "may_trap"));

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

    dir.write("traps.ker", "fn main() {\n  let _ = quot(1, 0)\n}\n");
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
