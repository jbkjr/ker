//! v1.2+ Track 2B: the contracts prover after its bitvector (Z3) and Lean 4
//! verification (`scripts/verify_prover_bv.py`, `verification/ProverSoundness.lean`).
//!
//! Each soundness bug fixed in that work gets two kinds of test:
//! - at the library level, the faulty claim is no longer `Proved` (a `total
//!   fn` now gets `E_TOTAL_OBLIGATION` for it), while a near-identical
//!   program without the defect's trigger is still proved, so the fix costs
//!   no precision there;
//! - end to end, a runnable version fails under `--contracts=verify-proved`
//!   with the ordinary contract or trap error on the reference evaluator and
//!   on the native back end under AddressSanitizer, never with
//!   `E_PROVER_SOUNDNESS_BUG` (a proved check that failed).
//!
//! The edge-case corpus (i64::MIN/MAX, dead branches, `abs`, `min`/`max`,
//! `%`, `int::quot`, `int::rem`, `floor_div`, midpoint binary search,
//! checked arithmetic) must check cleanly, prove its obligations, and run
//! with every proved check retained on both back ends with identical output.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use ker::ast::ContractKind;
use ker::contracts::{ContractStatus, DomainKind};
use ker::driver::{self, Checked};

const KER: &str = env!("CARGO_BIN_EXE_ker");
const SOUNDNESS_BUG: &str = "E_PROVER_SOUNDNESS_BUG";

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A scratch directory removed on drop.
struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("ker-v12-prover-bv-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&p);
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

fn ker(dir: &Path, args: &[&str], file: &Path) -> Output {
    Command::new(KER)
        .current_dir(dir)
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .args(args)
        .arg(file)
        .output()
        .expect("run ker")
}

fn assert_clean(what: &str, err: &str) {
    for bad in ["AddressSanitizer", "runtime error:", "LeakSanitizer", "UndefinedBehaviorSanitizer"] {
        assert!(!err.contains(bad), "{what}: sanitizer report:\n{err}");
    }
}

/// The program's own output: stats report lines removed.
fn program_output(stdout: &str) -> String {
    stdout.lines().filter(|l| !l.starts_with("STATS ") && !l.starts_with("[stats ")).map(|l| format!("{l}\n")).collect()
}

struct Run {
    code: i32,
    out: String,
    err: String,
}

/// `ker run --eval --contracts=verify-proved`.
fn eval_verify(dir: &Path, file: &Path) -> Run {
    let o = ker(dir, &["run", "--eval", "--contracts=verify-proved"], file);
    Run { code: o.status.code().unwrap_or(-1), out: program_output(&text(&o.stdout)), err: text(&o.stderr) }
}

/// `ker run --native-only --asan --contracts=verify-proved`, sanitizer-clean.
fn native_verify(dir: &Path, file: &Path) -> Run {
    let o = ker(dir, &["run", "--native-only", "--asan", "--contracts=verify-proved"], file);
    let r = Run { code: o.status.code().unwrap_or(-1), out: program_output(&text(&o.stdout)), err: text(&o.stderr) };
    assert_clean(&file.display().to_string(), &r.err);
    r
}

fn check(src: &str) -> Checked {
    driver::check_str("test.ker", src)
}

fn error_codes(c: &Checked) -> Vec<String> {
    c.user_diagnostics().filter(|d| d.is_error()).map(|d| d.code.clone()).collect()
}

/// Statuses of `fn_name`'s contracts of one kind.
fn statuses(c: &Checked, fn_name: &str, kind: ContractKind) -> Vec<ContractStatus> {
    c.contracts.iter().filter(|r| r.fn_name == fn_name && r.kind == kind).map(|r| r.status).collect()
}

/// `(proved, total)` domain sites of one kind in `fn_name`'s body.
fn sites(c: &Checked, fn_name: &str, kind: DomainKind) -> (usize, usize) {
    let mut proved = 0;
    let mut total = 0;
    for s in c.obligations.sites.iter().filter(|s| s.kind == kind && c.resolved.def(s.def).name == fn_name) {
        total += 1;
        proved += s.proved as usize;
    }
    (proved, total)
}

/// The defect's `total fn` is rejected for exactly its one `assert`
/// (no longer proved), and the companion without the trigger is proved.
fn assert_unproved_vs_companion(buggy: &str, fn_name: &str, companion: &str, companion_fn: &str) {
    let c = check(buggy);
    assert!(error_codes(&c).iter().any(|e| e == "E_TOTAL_OBLIGATION"), "{}", c.render());
    assert_eq!(sites(&c, fn_name, DomainKind::Assert), (0, 1), "{}", c.render());
    let k = check(companion);
    assert!(k.ok(), "{}", k.render());
    assert_eq!(sites(&k, companion_fn, DomainKind::Assert), (1, 1), "companion assert must stay proved\n{}", k.render());
}

/// The runnable version fails on both back ends with the ordinary error
/// (exit 3), before printing anything, and never as a soundness bug.
fn assert_ordinary_failure(tag: &str, src: &str, eval_code: &str, native_msg: &str) {
    let dir = Temp::new(tag);
    let f = dir.file(&format!("{tag}.ker"), src);
    let e = eval_verify(&dir.0, &f);
    assert_eq!(e.code, 3, "eval {tag}: stdout:\n{}\nstderr:\n{}", e.out, e.err);
    assert!(e.err.contains(eval_code), "eval {tag}: expected {eval_code}:\n{}", e.err);
    assert!(!e.err.contains(SOUNDNESS_BUG), "eval {tag}:\n{}", e.err);
    assert_eq!(e.out, "", "eval {tag}");
    let n = native_verify(&dir.0, &f);
    assert_eq!(n.code, 3, "native {tag}: stdout:\n{}\nstderr:\n{}", n.out, n.err);
    assert!(n.err.contains(native_msg), "native {tag}: expected `{native_msg}`:\n{}", n.err);
    assert!(!n.err.contains(SOUNDNESS_BUG), "native {tag}:\n{}", n.err);
    assert_eq!(n.out, "", "native {tag}");
}

// ---------------------------------------------------------------------------
// 1. Int reasoning on a non-Int value: `requires x > 1 ensures x >= 2` was
//    proved for a `Float` (interval facts were recorded for any type).

const FLOAT_ENSURES: &str = "\
fn at_least_two(x: Float) -> Bool
  requires x > 1
  ensures result
{
  x >= 2
}

fn main() ! Console {
  println(show(at_least_two(1.5)))
}
";

#[test]
fn float_comparisons_are_not_reasoned_about_as_int() {
    let c = check(FLOAT_ENSURES);
    assert!(c.ok(), "{}", c.render());
    assert_eq!(statuses(&c, "at_least_two", ContractKind::Ensures), vec![ContractStatus::RuntimeCheck], "{}", c.render());
    let total = check(&FLOAT_ENSURES.replace("fn at_least_two", "total fn at_least_two"));
    assert_eq!(statuses(&total, "at_least_two", ContractKind::Ensures), vec![ContractStatus::RuntimeCheck]);
    // The same contract on `Int` is still proved.
    let int = check(&FLOAT_ENSURES.replace("x: Float", "x: Int").replace("1.5", "2"));
    assert!(int.ok(), "{}", int.render());
    assert_eq!(statuses(&int, "at_least_two", ContractKind::Ensures), vec![ContractStatus::Proved], "{}", int.render());
}

#[test]
fn float_ensures_fails_as_an_ordinary_postcondition_on_both_back_ends() {
    assert_ordinary_failure("float", FLOAT_ENSURES, "E_CONTRACT_ENSURES", "contract ensures: postcondition of `at_least_two` failed");
}

// ---------------------------------------------------------------------------
// 2. A stale `char_len(s) != 0` fact survived `s = ""`.

const CHARLEN: &str = "\
fn f(s0: String) -> Int {
  var s = s0
  if str::char_len(s) != 0 {
    s = \"\"
    assert str::char_len(s) > 0
  }
  0
}

fn main() ! Console {
  println(show(f(\"abc\")))
}
";

#[test]
fn char_len_facts_are_dropped_on_reassignment() {
    let total = CHARLEN.replace("fn f(", "total fn f(");
    let companion = total.replace("    s = \"\"\n", "");
    assert_unproved_vs_companion(&total, "f", &companion, "f");
}

#[test]
fn char_len_assert_fails_as_an_ordinary_assert_on_both_back_ends() {
    assert_ordinary_failure("charlen", CHARLEN, "E_CONTRACT_ASSERT", "contract assert: assertion failed: str::char_len(s) > 0");
}

// ---------------------------------------------------------------------------
// 3. A pipe call (`1 |> inc`) to a closure that writes a captured `var`
//    did not invalidate it.

const PIPE: &str = "\
fn bump(c: Int) -> Int {
  var n = c
  let inc = fn(k: Int) {
    n = n + k
    n
  }
  let _ = if c == 0 {
    1 |> inc
  } else {
    0
  }
  assert n == c
  n
}

fn main() ! Console {
  println(show(bump(0)))
}
";

#[test]
fn pipe_calls_invalidate_captured_vars() {
    let total = PIPE.replace("fn bump(", "total fn bump(");
    let companion = total.replace("    n = n + k\n    n\n", "    k + 1\n");
    assert_unproved_vs_companion(&total, "bump", &companion, "bump");
}

#[test]
fn pipe_assert_fails_as_an_ordinary_assert_on_both_back_ends() {
    assert_ordinary_failure("pipe", PIPE, "E_CONTRACT_ASSERT", "contract assert: assertion failed: n == c");
}

// ---------------------------------------------------------------------------
// 4. A `match` guard that assigns the scrutinee's `var`: later arms still
//    assumed the scrutinee's pattern facts about the variable.

const GUARD: &str = "\
fn g(x0: Int) -> Int {
  var x = x0
  match x {
    _ if { x = 7
           false } => 0,
    5 => {
      assert x == 5
      1
    },
    _ => 2,
  }
}

fn main() ! Console {
  println(show(g(5)))
}
";

#[test]
fn match_guards_that_mutate_the_scrutinee_drop_its_facts() {
    let total = GUARD.replace("fn g(", "total fn g(");
    let companion = total.replace("_ if { x = 7\n           false } => 0", "_ if x > 100 => 0");
    assert_unproved_vs_companion(&total, "g", &companion, "g");
}

#[test]
fn guard_assert_fails_as_an_ordinary_assert_on_both_back_ends() {
    assert_ordinary_failure("guard", GUARD, "E_CONTRACT_ASSERT", "contract assert: assertion failed: x == 5");
}

// ---------------------------------------------------------------------------
// 5. `resume(..)` runs the rest of the handled computation, which may write
//    captured `var`s: facts about them did not survive it soundly.

const RESUME: &str = "\
effect Tick { ctl tick() -> Int }

fn r(c: Int) -> Int {
  var n = 0
  let out = handle {
    let _ = tick()
    n = 5
    0
  } {
    tick() => {
      n = 1
      let v = resume(0)
      assert n == 1
      v
    },
  }
  out + c
}

fn main() ! Console {
  println(show(r(0)))
}
";

#[test]
fn resume_invalidates_vars_the_continuation_writes() {
    let total = RESUME.replace("fn r(", "total fn r(");
    let companion = total
        .replace("    n = 5\n", "")
        .replace("      let v = resume(0)\n      assert n == 1\n      v\n", "      assert n == 1\n      resume(0)\n");
    assert_unproved_vs_companion(&total, "r", &companion, "r");
}

#[test]
fn resume_assert_fails_as_an_ordinary_assert_on_both_back_ends() {
    assert_ordinary_failure("resume", RESUME, "E_CONTRACT_ASSERT", "contract assert: assertion failed: n == 1");
}

// ---------------------------------------------------------------------------
// 6. A user `Eq` impl was assumed reflexive (`a == a` proved) and trap-free
//    (a call that could overflow inside it was erased with its contract).

const USER_EQ: &str = "\
struct M { x: Int }

impl Eq[M] {
  fn eq(a: M, b: M) -> Bool = a.x < b.x
}

fn refl(a: M) -> Int
  requires a == a
{
  a.x
}

fn main() ! Console {
  println(show(refl(M { x: 1 })))
}
";

const USER_EQ_TRAP: &str = "\
struct M { x: Int }

impl Eq[M] {
  fn eq(a: M, b: M) -> Bool = a.x * b.x == 1
}

fn f(a: M, b: M) -> Int
  requires a == b or true
{
  a.x
}

fn main() ! Console {
  println(show(f(M { x: 9223372036854775807 }, M { x: 2 })))
}
";

#[test]
fn user_eq_impls_are_neither_reflexive_nor_trap_free_to_the_prover() {
    let c = check(USER_EQ);
    assert!(c.ok(), "{}", c.render());
    assert_eq!(statuses(&c, "refl", ContractKind::Requires), vec![ContractStatus::RuntimeCheck], "{}", c.render());
    let t = check(USER_EQ_TRAP);
    assert!(t.ok(), "{}", t.render());
    assert_ne!(statuses(&t, "f", ContractKind::Requires), vec![ContractStatus::Proved], "a contract that can trap must be kept: {}", t.render());
}

#[test]
fn user_eq_requires_fails_as_an_ordinary_precondition_on_both_back_ends() {
    assert_ordinary_failure("usereq", USER_EQ, "E_CONTRACT_REQUIRES", "contract requires: precondition of `refl` failed");
}

#[test]
fn user_eq_overflow_inside_a_contract_traps_on_both_back_ends() {
    assert_ordinary_failure("usertrap", USER_EQ_TRAP, "E_TRAP_OVERFLOW", "i64 mul overflow");
    // Without `verify-proved` the contract is kept as well, so it still traps.
    let dir = Temp::new("usertrap-default");
    let f = dir.file("usertrap.ker", USER_EQ_TRAP);
    let o = ker(&dir.0, &["run", "--eval"], &f);
    assert_eq!(o.status.code(), Some(3), "{}", text(&o.stderr));
    assert!(text(&o.stderr).contains("E_TRAP_OVERFLOW"), "{}", text(&o.stderr));
}

// ---------------------------------------------------------------------------
// 7. Edge-case corpus: everything here is proved and runs with every proved
//    check retained on both back ends.

const EDGE: &str = r#"total fn neg_of_above_min(x: Int) -> Int
  requires x > -9223372036854775808
{
  -x
}

total fn neg_nonneg(x: Int) -> Int
  requires x >= 0
  ensures result <= 0
{
  -x
}

total fn succ_below_max(x: Int) -> Int
  requires x >= 0 and x < 9223372036854775807
  ensures result > 0
{
  x + 1
}

total fn pred_above_min(x: Int) -> Int
  requires x <= 0 and x > -9223372036854775808
  ensures result < 0
{
  x - 1
}

total fn dead_branch(x: Int) -> Int
  requires x >= 0
{
  if x < 0 {
    assert x < -5
    int::quot(x, 0)
  } else {
    x
  }
}

total fn bucket(xs: Array[Int], k: Int) -> Int
  requires len(xs) > 0
{
  xs[k % len(xs)]
}

total fn mod_any(k: Int, m: Int) -> Int
  requires m > 0
  ensures result >= 0
{
  k % m
}

total fn mod_small(k: Int, m: Int) -> Int
  requires m > 0 and m <= 1000
  ensures result >= 0 and result <= 999
{
  k % m
}

total fn half_index(xs: Array[Int]) -> Int
  requires len(xs) > 0
{
  xs[int::quot(len(xs), 2)]
}

total fn third_index(xs: Array[Int]) -> Int
  requires len(xs) > 0
{
  xs[floor_div(len(xs), 3)]
}

total fn rem_by_seven(x: Int) -> Int
  ensures result > -7 and result < 7
{
  int::rem(x, 7)
}

total fn quot_by_lit(x: Int) -> Int {
  int::quot(x, 2) + int::quot(x, -3)
}

total fn floor_mid(xs: Array[Int], lo: Int, hi: Int) -> Int
  requires 0 <= lo and lo < hi and hi <= len(xs)
{
  xs[floor_div(lo + hi, 2)]
}

total fn quot_mid(xs: Array[Int], lo: Int, hi: Int) -> Int
  requires 0 <= lo and lo < hi and hi <= len(xs)
{
  xs[int::quot(lo + hi, 2)]
}

total fn bsearch(xs: Array[Int], t: Int, lo: Int, hi: Int) -> Int
  requires 0 <= lo and hi <= len(xs)
  decreases hi - lo
{
  if lo >= hi {
    -1
  } else {
    let mid = lo + int::quot(hi - lo, 2)
    if xs[mid] == t {
      mid
    } else if xs[mid] < t {
      bsearch(xs, t, mid + 1, hi)
    } else {
      bsearch(xs, t, lo, mid)
    }
  }
}

total fn bsearch_floor(xs: Array[Int], t: Int, lo: Int, hi: Int) -> Int
  requires 0 <= lo and hi <= len(xs)
  decreases hi - lo
{
  if lo >= hi {
    -1
  } else {
    let mid = lo + floor_div(hi - lo, 2)
    if xs[mid] == t {
      mid
    } else if xs[mid] < t {
      bsearch_floor(xs, t, mid + 1, hi)
    } else {
      bsearch_floor(xs, t, lo, mid)
    }
  }
}

total fn clamp_index(xs: Array[Int], i: Int) -> Int
  requires len(xs) > 0
{
  if i < 0 { xs[0] } else if i >= len(xs) { xs[len(xs) - 1] } else { xs[i] }
}

fn min_max(a: Int, b: Int) -> Int
  ensures result >= min(a, b) and result <= max(a, b)
{
  min(a, b) + int::quot(max(a, b) - min(a, b), 2)
}

total fn abs_nonneg(x: Int) -> Int
  requires x > -9223372036854775808
{
  abs(x)
}

total fn checked_sum(a: Int, b: Int) -> Int
  requires a >= 0 and a <= 1000 and b >= 0 and b <= 1000
  ensures result >= 0 and result <= 2000
{
  a + b
}

total fn checked_prod(a: Int, b: Int) -> Int
  requires a >= -3037000499 and a <= 3037000499 and b >= -3037000499 and b <= 3037000499
  ensures result <= 9223372030926249001
{
  a * b
}

fn main() ! Console {
  println(show(neg_of_above_min(9223372036854775807)))
  println(show(neg_of_above_min(-9223372036854775807)))
  println(show(neg_nonneg(9223372036854775807)))
  println(show(succ_below_max(9223372036854775806)))
  println(show(pred_above_min(-9223372036854775807)))
  println(show(dead_branch(4)))
  println(show(bucket([1, 2, 3], -7)))
  println(show(bucket([1, 2, 3], 9223372036854775807)))
  println(show(bucket([1, 2, 3], -9223372036854775808)))
  println(show(mod_any(-9223372036854775808, 9223372036854775807)))
  println(show(mod_any(9223372036854775807, 2)))
  println(show(mod_small(-9223372036854775808, 1000)))
  println(show(half_index([5])))
  println(show(half_index([5, 6, 7, 8])))
  println(show(third_index([5, 6])))
  println(show(rem_by_seven(-9223372036854775808)))
  println(show(rem_by_seven(9223372036854775807)))
  println(show(quot_by_lit(-9223372036854775808)))
  println(show(floor_mid([1, 2, 3, 4, 5], 0, 5)))
  println(show(floor_mid([1, 2, 3, 4, 5], 3, 4)))
  println(show(quot_mid([1, 2, 3, 4, 5], 4, 5)))
  let ys = [1, 3, 5, 7, 9, 11, 13]
  println(show(bsearch(ys, 11, 0, len(ys))))
  println(show(bsearch(ys, 4, 0, len(ys))))
  println(show(bsearch_floor(ys, 1, 0, len(ys))))
  println(show(bsearch_floor(ys, 13, 0, len(ys))))
  println(show(clamp_index(ys, -9223372036854775808)))
  println(show(clamp_index(ys, 9223372036854775807)))
  println(show(abs_nonneg(-9223372036854775807)))
  println(show(min_max(-9223372036854775808, -9223372036854775807)))
  println(show(min_max(9223372036854775807, 9223372036854775806)))
  println(show(checked_sum(1000, 1000)))
  println(show(checked_prod(-3037000499, -3037000499)))
}
"#;

const EDGE_OUT: &str = "\
-9223372036854775807
9223372036854775807
-9223372036854775807
9223372036854775807
-9223372036854775808
4
3
2
2
9223372036854775806
1
192
5
7
5
-1
0
-1537228672809129302
3
4
5
5
-1
0
6
1
13
9223372036854775807
-9223372036854775808
9223372036854775806
2000
9223372030926249001
";

#[test]
fn edge_corpus_is_proved() {
    let c = check(EDGE);
    assert!(c.ok(), "{}", c.render());
    // The ensures are interval facts at the i64 boundaries (`result` is bound
    // to the body's interval, so relational ensures such as `result > x` are
    // out of the prover's reach and stay run-time checks either way).
    let proved_ensures = ["neg_nonneg", "succ_below_max", "pred_above_min", "mod_any", "mod_small", "rem_by_seven", "checked_sum", "checked_prod"];
    for f in proved_ensures {
        assert_eq!(statuses(&c, f, ContractKind::Ensures), vec![ContractStatus::Proved], "`ensures` of {f}:\n{}", c.render());
    }
    assert_eq!(statuses(&c, "min_max", ContractKind::Ensures), vec![ContractStatus::RuntimeCheck]);
    // Every obligation in a `total fn` is proved (it would be an error otherwise),
    // and each kind of site the corpus is about is really there.
    let in_total = |s: &&ker::contracts::DomainSite| c.resolved.def(s.def).name != "min_max" && c.resolved.def(s.def).name != "main";
    assert!(c.obligations.sites.iter().filter(in_total).all(|s| s.proved), "{:?}", c.obligations.sites);
    // `x < 0` under `requires x >= 0` is dead: its `assert x < -5` and
    // `int::quot(x, 0)` are never reached, so they carry no obligation.
    assert_eq!(sites(&c, "dead_branch", DomainKind::Assert), (0, 0));
    assert_eq!(sites(&c, "dead_branch", DomainKind::Divisor), (0, 0));
    for f in ["bucket", "half_index", "third_index", "floor_mid", "quot_mid", "clamp_index"] {
        let (p, t) = sites(&c, f, DomainKind::ArrayIndex);
        assert!(t > 0 && p == t, "{f}: {p}/{t} index sites proved");
    }
    for f in ["bsearch", "bsearch_floor"] {
        assert_eq!(sites(&c, f, DomainKind::ArrayIndex), (2, 2), "{f}");
        assert_eq!(statuses(&c, f, ContractKind::Decreases), vec![ContractStatus::Proved], "{f}");
    }
    for f in ["bucket", "mod_any", "mod_small", "rem_by_seven", "quot_by_lit"] {
        let (p, t) = sites(&c, f, DomainKind::Divisor);
        assert!(t > 0 && p == t, "{f}: {p}/{t} divisor sites proved");
    }
}

#[test]
fn edge_corpus_runs_with_proved_checks_on_both_back_ends() {
    let dir = Temp::new("edge");
    let f = dir.file("edge.ker", EDGE);
    let e = eval_verify(&dir.0, &f);
    assert_eq!(e.code, 0, "eval: stdout:\n{}\nstderr:\n{}", e.out, e.err);
    assert!(!e.err.contains(SOUNDNESS_BUG), "{}", e.err);
    assert_eq!(e.out, EDGE_OUT);
    let n = native_verify(&dir.0, &f);
    assert_eq!(n.code, 0, "native: stdout:\n{}\nstderr:\n{}", n.out, n.err);
    assert!(!n.err.contains(SOUNDNESS_BUG), "{}", n.err);
    assert_eq!(n.out, EDGE_OUT);
}

/// One step past each boundary the contracts reject the call: statically
/// when the argument is a literal, and at run time, with the ordinary
/// precondition error, when the prover cannot see the value.
#[test]
fn edge_boundaries_outside_the_contracts_fail_ordinarily() {
    let head = EDGE.split("fn main()").next().unwrap();
    let calls = [
        ("succ", "succ_below_max(9223372036854775807)", "succ_below_max(v[0])"),
        ("neg", "neg_of_above_min(-9223372036854775808)", "neg_of_above_min(v[1])"),
        ("prod", "checked_prod(3037000500, 3037000500)", "checked_prod(v[2], v[2])"),
        ("bsearch", "bsearch([1, 2], 2, 0, 3)", "bsearch([1, 2], 2, 0, v[3])"),
    ];
    for (tag, literal, opaque) in calls {
        let c = check(&format!("{head}fn main() ! Console {{\n  println(show({literal}))\n}}\n"));
        assert!(!c.ok() && c.render().contains("always breaks its precondition"), "{tag}:\n{}", c.render());
        let src = format!("{head}fn main() ! Console {{\n  let v = [9223372036854775807, -9223372036854775808, 3037000500, 3]\n  println(show({opaque}))\n}}\n");
        assert_ordinary_failure(&format!("edge-{tag}"), &src, "E_CONTRACT_REQUIRES", "contract requires");
    }
}

#[test]
fn callee_and_placeholder_pipe_evaluation_order_match_runtime() {
    let callee_src = r#"
fn id(n: Int) -> Int { n }
fn bad() -> Int ensures result == 0 {
  var x = 0
  var r = 0
  let _ = ({ x = 1; id })({ r = x; 0 })
  r
}
fn main() ! Console { println(show(bad())) }
"#;
    let c = check(callee_src);
    assert!(!c.ok() && c.diagnostics.iter().any(|d| d.code == "E_CONTRACT_FAILS"), "{}", c.render());

    let pipe_src = r#"
fn take2(a: Int, b: Int) -> Int { a + b }
fn bad() -> Int ensures result == 0 {
  var x = 0
  var r = 0
  let _ = { x = 1; 0 } |> take2({ r = x; 0 }, _)
  r
}
fn main() ! Console { println(show(bad())) }
"#;
    let c2 = check(pipe_src);
    assert!(!c2.ok() && c2.diagnostics.iter().any(|d| d.code == "E_CONTRACT_FAILS"), "{}", c2.render());
}

#[test]
fn later_subexpression_mutations_do_not_make_earlier_operands_soundly_proved() {
    let arg_mut_has = r#"
fn bad() -> Bool ensures result {
  var xs: Array[Int] = []
  xs.has({ xs = [1, 2]; 0 })
}
fn main() ! Console { println(show(bad())) }
"#;
    assert_eq!(statuses(&check(arg_mut_has), "bad", ContractKind::Ensures), vec![ContractStatus::RuntimeCheck]);
    assert_ordinary_failure("arg-mut-has", arg_mut_has, "E_CONTRACT_ENSURES", "contract ensures");

    let bin_mut_mod = r#"
fn bad(n: Int) -> Bool ensures result {
  var x = n
  x == (({ x = 0; 10 }) % 1)
}
fn main() ! Console { println(show(bad(42))) }
"#;
    assert_eq!(statuses(&check(bin_mut_mod), "bad", ContractKind::Ensures), vec![ContractStatus::RuntimeCheck]);
    assert_ordinary_failure("bin-mut-mod", bin_mut_mod, "E_CONTRACT_ENSURES", "contract ensures");

    let dict_assign_mut_key = r#"
fn bad() -> Bool ensures result {
  var d: Dict[String, Int] = [:]
  var k = "a"
  d[k] = { k = "b"; 1 }
  d.contains(k)
}
fn main() ! Console { println(show(bad())) }
"#;
    assert_eq!(statuses(&check(dict_assign_mut_key), "bad", ContractKind::Ensures), vec![ContractStatus::RuntimeCheck]);
    assert_ordinary_failure("dict-assign-mut-key", dict_assign_mut_key, "E_CONTRACT_ENSURES", "contract ensures");

    let call_site_mut = r#"
fn need_pos(a: Int, b: Int) -> Int requires a > 0 { a + b }
total fn bad(n: Int) -> Int {
  var x = n
  need_pos(x, { x = 1; 0 })
}
"#;
    let c_call = check(call_site_mut);
    assert!(!c_call.ok() && c_call.diagnostics.iter().any(|d| d.code == "E_TOTAL_OBLIGATION"), "{}", c_call.render());

    let index_mut_base = r#"
total fn bad() -> Int {
  var xs: Array[Int] = []
  xs[{ xs = [1, 2]; 0 }]
}
"#;
    let c_idx = check(index_mut_base);
    assert!(!c_idx.ok() && c_idx.diagnostics.iter().any(|d| d.code == "E_TOTAL_OBLIGATION"), "{}", c_idx.render());

    let for_range_mut = r#"
total fn bad() -> Int {
  var lo = 5
  for i in range(lo, { lo = 10; 6 }) {
    assert i >= 10
  }
  0
}
"#;
    let c_for = check(for_range_mut);
    assert!(!c_for.ok() && c_for.diagnostics.iter().any(|d| d.code == "E_TOTAL_OBLIGATION"), "{}", c_for.render());
}
