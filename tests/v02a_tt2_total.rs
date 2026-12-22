//! Pass TT-2A integration tests:
//! - Mathematical `total fn` (`L2`): static proof obligations (`E_TOTAL_OBLIGATION`) for
//!   array/dict/generic indexing, integer division/modulo, callee `requires`, and static `decreases`.
//! - Plain `fn` stays unchanged with runtime checks (zero Day-1 friction).
//! - Deterministic symbolic difference-logic / range / membership prover.
//! - `Index::has`, `array::indices`, `array::enumerate`, `last` & `floor_div` preconditions.
//! - Separate `may_overflow` field in `ker audit` (JSON + human) and honest termination status.
//! - `--contracts=verify-proved` soundness verification (0 `E_PROVER_SOUNDNESS_BUG`s).

use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use ker::contracts::ContractStatus;
use ker::driver::{self, Checked};
use ker::json::Json;
use ker::tools;

fn check(src: &str) -> Checked {
    driver::check_str("tt2.ker", src)
}

fn error_codes(c: &Checked) -> Vec<String> {
    c.user_diagnostics().filter(|d| d.is_error()).map(|d| d.code.clone()).collect()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let id = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ker-tt2-{}-{}-{}", tag, std::process::id(), id));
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

// ---------------------------------------------------------------------------
// 1. Array indexing proofs: range, indices, enumerate, stencil, modulo ring

#[test]
fn total_dot_stencil_ring_and_enumerate_are_proved() {
    let src = "\
total fn dot_range(xs: Array[Int], ys: Array[Int]) -> Int
  requires len(xs) == len(ys)
{
  var acc = 0
  for i in range(0, len(xs)) {
    acc = acc + xs[i] * ys[i]
  }
  acc
}

total fn dot_indices(xs: Array[Int], ys: Array[Int]) -> Int
  requires len(xs) == len(ys)
{
  var acc = 0
  for i in xs.indices() {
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

total fn bump_in_place(xs0: Array[Int]) -> Array[Int] {
  var xs = xs0
  for i in range(0, len(xs)) {
    xs[i] = xs[i] + 1
  }
  xs
}

total fn push_then_read(xs0: Array[Int], v: Int) -> Int {
  var xs = xs0
  xs = xs.push(v)
  xs[0]
}

test \"proved total functions run cleanly\" {
  assert dot_range([1, 2, 3], [4, 5, 6]) == 32
  assert dot_indices([1, 2, 3], [4, 5, 6]) == 32
  assert dot_enum([1, 2, 3], [4, 5, 6]) == 32
  assert stencil([1, 2, 3, 4, 5]) == [6, 9, 12]
  assert stencil([]) == []
  assert stencil([10]) == []
  assert ring([10, 20, 30], -1) == 30
  assert ring([10, 20, 30], 7) == 20
  assert bump_in_place([1, 2, 3]) == [2, 3, 4]
  assert push_then_read([], 42) == 42
}
";
    let c = check(src);
    assert!(c.ok(), "expected 0 errors, got:\n{}", c.render());

    // Execute with --contracts=verify-proved to ensure 0 E_PROVER_SOUNDNESS_BUGs.
    let dir = TempDir::new("proved-arr");
    dir.write("p.ker", src);
    let o = ker_in(&dir.0, &["test", "--contracts=verify-proved", "p.ker"]);
    assert_eq!(code(&o), 0, "stdout:\n{}\nstderr:\n{}", stdout(&o), stderr(&o));
    assert!(!stderr(&o).contains("E_PROVER_SOUNDNESS_BUG"), "{}", stderr(&o));
}

#[test]
fn unproved_array_indexing_rejected_in_total_fn_but_accepted_in_plain_fn() {
    let bad = "total fn bad_idx(xs: Array[Int], i: Int) -> Int {\n  xs[i]\n}\n";
    let c = check(bad);
    assert!(error_codes(&c).contains(&"E_TOTAL_OBLIGATION".to_string()), "{}", c.render());
    let d = c.user_diagnostics().find(|d| d.code == "E_TOTAL_OBLIGATION").unwrap();
    assert!(d.message.contains("0 <= i and i < len(xs)"), "{}", d.message);
    assert!(d.hint.as_deref().is_some_and(|h| h.contains("requires") && h.contains("drop `total`")), "{:?}", d.hint);

    // Plain `fn` stays 100% accepted with runtime bounds check!
    let plain = "fn ok_idx(xs: Array[Int], i: Int) -> Int {\n  xs[i]\n}\n";
    assert!(check(plain).ok(), "{}", check(plain).render());

    // Guarding or lifting into `requires` or using `.has(i)` discharges the obligation.
    let ok = "\
total fn ok_req(xs: Array[Int], i: Int) -> Int
  requires 0 <= i and i < len(xs)
{
  xs[i]
}

total fn ok_guard(xs: Array[Int], i: Int) -> Int {
  if 0 <= i and i < len(xs) { xs[i] } else { 0 }
}

total fn ok_has(xs: Array[Int], i: Int) -> Int
  requires xs.has(i)
{
  xs[i]
}
";
    assert!(check(ok).ok(), "{}", check(ok).render());
}

// ---------------------------------------------------------------------------
// 2. Integer division / modulo obligations

#[test]
fn division_and_modulo_require_nonzero_divisor_in_total_fn() {
    for (label, bad_src) in [
        ("floor_div", "total fn bad_div(a: Int, b: Int) -> Int { floor_div(a, b) }\n"),
        ("mod", "total fn bad_mod(a: Int, b: Int) -> Int { a % b }\n"),
        ("int::quot", "total fn bad_quot(a: Int, b: Int) -> Int { int::quot(a, b) }\n"),
        ("int::rem", "total fn bad_rem(a: Int, b: Int) -> Int { int::rem(a, b) }\n"),
    ] {
        let c = check(bad_src);
        assert!(
            error_codes(&c).contains(&"E_TOTAL_OBLIGATION".to_string()),
            "{} must emit E_TOTAL_OBLIGATION:\n{}",
            label,
            c.render()
        );
    }

    // Plain `fn` still accepts unguarded division.
    assert!(check("fn ok_div(a: Int, b: Int) -> Int { floor_div(a, b) }\n").ok());

    // Discharging via `requires b != 0`, `if b != 0`, early return, `match`, or constant divisor.
    let ok = "\
total fn div_req(a: Int, b: Int) -> Int
  requires b != 0
{
  floor_div(a, b) + (a % b) + int::quot(a, b) + int::rem(a, b)
}

total fn div_guard(a: Int, b: Int) -> Int {
  if b != 0 { floor_div(a, b) } else { 0 }
}

total fn div_early_return(a: Int, b: Int) -> Int {
  if b == 0 { return 0 }
  floor_div(a, b)
}

total fn div_match(a: Int, b: Int) -> Int {
  match b {
    0 => 0,
    _ => floor_div(a, b),
  }
}

total fn div_const(a: Int) -> Int {
  floor_div(a, 2) + (a % 3)
}

test \"total division runs\" {
  assert div_req(7, 2) == 3 + 1 + 3 + 1
  assert div_guard(7, 0) == 0
  assert div_guard(7, 2) == 3
  assert div_early_return(7, 0) == 0
  assert div_early_return(7, 2) == 3
  assert div_match(7, 0) == 0
  assert div_match(7, 2) == 3
  assert div_const(7) == 4
}
";
    let c = check(ok);
    assert!(c.ok(), "{}", c.render());
    let dir = TempDir::new("proved-div");
    dir.write("d.ker", ok);
    let o = ker_in(&dir.0, &["test", "--contracts=verify-proved", "d.ker"]);
    assert_eq!(code(&o), 0, "stderr:\n{}", stderr(&o));
    assert!(!stderr(&o).contains("E_PROVER_SOUNDNESS_BUG"), "{}", stderr(&o));
}

// ---------------------------------------------------------------------------
// 3. Dict / SortedDict / Generic Index membership obligations

#[test]
fn dict_sorted_dict_and_generic_index_membership_obligations() {
    let bad_dict = "total fn bad_dict(d: Dict[String, Int], k: String) -> Int {\n  d[k]\n}\n";
    let c = check(bad_dict);
    assert!(error_codes(&c).contains(&"E_TOTAL_OBLIGATION".to_string()), "{}", c.render());
    let d = c.user_diagnostics().find(|d| d.code == "E_TOTAL_OBLIGATION").unwrap();
    assert!(d.message.contains("d.contains(k)"), "{}", d.message);

    let bad_sdict = "total fn bad_sdict(d: SortedDict[String, Int], k: String) -> Int {\n  d[k]\n}\n";
    assert!(error_codes(&check(bad_sdict)).contains(&"E_TOTAL_OBLIGATION".to_string()));

    // Plain `fn` stays accepted!
    assert!(check("fn ok_dict(d: Dict[String, Int], k: String) -> Int { d[k] }\n").ok());

    let ok = "\
total fn dict_guard(d: Dict[String, Int], k: String) -> Int {
  if d.contains(k) { d[k] } else { 0 }
}

total fn dict_req(d: Dict[String, Int], k: String) -> Int
  requires d.contains(k)
{
  d[k]
}

total fn dict_has_req(d: Dict[String, Int], k: String) -> Int
  requires d.has(k)
{
  d[k]
}

total fn dict_get_or(d: Dict[String, Int], k: String) -> Int {
  d.get_or(k, 0)
}

total fn dict_upsert_then_read(d0: Dict[String, Int], k: String, v: Int) -> Int {
  var d = d0
  d[k] = v
  d[k]
}

total fn sdict_req(d: SortedDict[String, Int], k: String) -> Int
  requires d.contains(k)
{
  d[k]
}

struct PairBox { a: Int, b: Int }

impl Index[PairBox] {
  type Key = Int
  type Val = Int
  total fn index(self, k) {
    if k == 0 { self.a } else { self.b }
  }
  total fn has(self, k) {
    k == 0 or k == 1
  }
}

total fn generic_get(c: c, k: c::Key) -> c::Val where Index[c]
  requires c.has(k)
{
  index(c, k)
}

total fn pair_get(p: PairBox, k: Int) -> Int
  requires p.has(k)
{
  index(p, k)
}

test \"dict and generic Index::has run\" {
  let d = [\"x\": 10]
  assert dict_guard(d, \"x\") == 10
  assert dict_guard(d, \"y\") == 0
  assert dict_req(d, \"x\") == 10
  assert dict_has_req(d, \"x\") == 10
  assert dict_get_or(d, \"y\") == 0
  assert dict_upsert_then_read([:], \"k\", 99) == 99
  let sd = sorted_dict::from_array([(\"a\", 7)])
  assert sdict_req(sd, \"a\") == 7
  assert sd.has(\"a\")
  assert not sd.has(\"b\")
  let p = PairBox { a: 3, b: 4 }
  assert p.has(0) and not p.has(2)
  assert pair_get(p, 0) == 3
  assert generic_get(p, 1) == 4
}
";
    let c = check(ok);
    assert!(c.ok(), "{}", c.render());

    // Generic `Index` without `c.has(k)` must be rejected in `total fn`.
    let bad_gen = "total fn bad_gen(c: c, k: c::Key) -> c::Val where Index[c] {\n  index(c, k)\n}\n";
    let cg = check(bad_gen);
    assert!(error_codes(&cg).contains(&"E_TOTAL_OBLIGATION".to_string()), "{}", cg.render());

    let dir = TempDir::new("proved-dict");
    dir.write("m.ker", ok);
    let o = ker_in(&dir.0, &["test", "--contracts=verify-proved", "m.ker"]);
    assert_eq!(code(&o), 0, "stderr:\n{}", stderr(&o));
    assert!(!stderr(&o).contains("E_PROVER_SOUNDNESS_BUG"), "{}", stderr(&o));
}

// ---------------------------------------------------------------------------
// 4. Callee ordinary `requires` discharge in `total fn`

#[test]
fn callee_requires_must_be_discharged_in_total_fn() {
    let base = "\
total fn need_pos(x: Int) -> Int
  requires x > 0
{
  x
}
";
    let bad = format!("{}total fn caller_bad(x: Int) -> Int {{\n  need_pos(x)\n}}\n", base);
    let cb = check(&bad);
    assert!(error_codes(&cb).contains(&"E_TOTAL_OBLIGATION".to_string()), "{}", cb.render());

    // Calling prelude `last(xs)` without `len(xs) > 0` must also fail in `total fn`.
    let bad_last = "total fn bad_last(xs: Array[Int]) -> Int {\n  last(xs)\n}\n";
    assert!(error_codes(&check(bad_last)).contains(&"E_TOTAL_OBLIGATION".to_string()));

    // Discharging via guard or lifting into `requires` succeeds.
    let ok = format!(
        "{}\
total fn caller_guard(x: Int) -> Int {{
  if x > 0 {{ need_pos(x) }} else {{ 0 }}
}}

total fn caller_lift(x: Int) -> Int
  requires x > 0
{{
  need_pos(x)
}}

total fn ok_last(xs: Array[Int]) -> Int
  requires len(xs) > 0
{{
  last(xs)
}}

total fn ok_last_lit() -> Int {{
  last([1, 2, 3])
}}
",
        base
    );
    let co = check(&ok);
    assert!(co.ok(), "{}", co.render());
}

// ---------------------------------------------------------------------------
// 5. Static `decreases` proofs for `total fn`

#[test]
fn total_fn_decreases_must_be_statically_proved() {
    // Provable `decreases n`, `decreases hi - lo` (binary search), `decreases len(xs) - i`.
    let good = "\
total fn count_down(n: Int) -> Int
  decreases n
{
  if n <= 0 { 0 } else { 1 + count_down(n - 1) }
}

total fn bsearch(xs: Array[Int], target: Int, lo: Int, hi: Int) -> Int
  requires 0 <= lo and hi <= len(xs)
  decreases hi - lo
{
  if lo >= hi {
    -1
  } else {
    let mid = floor_div(lo + hi, 2)
    if xs[mid] == target {
      mid
    } else if xs[mid] < target {
      bsearch(xs, target, mid + 1, hi)
    } else {
      bsearch(xs, target, lo, mid)
    }
  }
}

total fn bsearch_quot(xs: Array[Int], target: Int, lo: Int, hi: Int) -> Int
  requires 0 <= lo and hi <= len(xs)
  decreases hi - lo
{
  if lo >= hi {
    -1
  } else {
    let mid = lo + int::quot(hi - lo, 2)
    if xs[mid] == target {
      mid
    } else if xs[mid] < target {
      bsearch_quot(xs, target, mid + 1, hi)
    } else {
      bsearch_quot(xs, target, lo, mid)
    }
  }
}

total fn log2(n: Int) -> Int
  decreases n
{
  if n <= 1 { 0 } else { 1 + log2(floor_div(n, 2)) }
}

test \"proved recursive total functions\" {
  assert count_down(5) == 5
  assert bsearch([1, 3, 5, 7, 9], 7, 0, 5) == 3
  assert bsearch([1, 3, 5, 7, 9], 4, 0, 5) == -1
  assert bsearch_quot([1, 3, 5, 7, 9], 9, 0, 5) == 4
  assert log2(16) == 4
}
";
    let c = check(good);
    assert!(c.ok(), "{}", c.render());
    for name in ["count_down", "bsearch", "bsearch_quot", "log2"] {
        let dec = c
            .contracts
            .iter()
            .find(|r| r.fn_name == name && r.kind == ker::ast::ContractKind::Decreases)
            .unwrap_or_else(|| panic!("missing decreases report for {}", name));
        assert_eq!(dec.status, ContractStatus::Proved, "{} decreases must be Proved", name);
    }

    // Audit reports `termination: "proved"` (NEVER `"guarded"`) for `total fn`!
    let a = tools::audit(&c);
    for name in ["count_down", "bsearch", "bsearch_quot", "log2"] {
        let e = a.entries.iter().find(|e| e.name == name).unwrap();
        assert_eq!(e.termination, "proved", "{} must have proved termination", name);
    }

    let dir = TempDir::new("proved-dec");
    dir.write("dec.ker", good);
    let o = ker_in(&dir.0, &["test", "--contracts=verify-proved", "dec.ker"]);
    assert_eq!(code(&o), 0, "stderr:\n{}", stderr(&o));
    assert!(!stderr(&o).contains("E_PROVER_SOUNDNESS_BUG"), "{}", stderr(&o));

    // Unprovable `decreases` in `total fn` MUST emit `E_TOTAL_OBLIGATION`:
    for (label, bad_src) in [
        ("constant decreases 1", "total fn bad(n: Int) -> Int\n  decreases 1\n{\n  bad(n)\n}\n"),
        ("unguarded decreases n", "total fn bad(n: Int) -> Int\n  decreases n\n{\n  bad(n - 1)\n}\n"),
        ("increasing decreases n", "total fn bad(n: Int) -> Int\n  decreases n\n{\n  if n <= 0 { 0 } else { bad(n + 1) }\n}\n"),
    ] {
        let cb = check(bad_src);
        assert!(
            error_codes(&cb).contains(&"E_TOTAL_OBLIGATION".to_string()),
            "{} must emit E_TOTAL_OBLIGATION:\n{}",
            label,
            cb.render()
        );
    }

    // Plain `fn` with runtime-guarded `decreases` stays accepted and audits as `guarded`.
    let plain_guarded = "fn g(n: Int) -> Int\n  decreases n\n{\n  if n <= 0 { 0 } else { g(n - 1) }\n}\n";
    let cg = check(plain_guarded);
    assert!(cg.ok(), "{}", cg.render());
    let ag = tools::audit(&cg);
    assert_eq!(ag.entries.iter().find(|e| e.name == "g").unwrap().termination, "guarded");
}

// ---------------------------------------------------------------------------
// 6. 64-bit Int overflow outside `total fn` + separate `may_overflow` in `ker audit`

#[test]
fn overflow_outside_total_fn_and_audit_may_overflow_field() {
    let src = "\
total fn id(x: Int) -> Int {
  x
}

total fn wrap_add(x: Int, y: Int) -> Int {
  wrapping_add(x, y)
}

total fn float_sq(x: Float) -> Float {
  x * x + 1.0
}

total fn sum_squares(n: Int) -> Int {
  var acc = 0
  for i in range(0, n) {
    acc = acc + i * i
  }
  acc
}

total fn abs_val(x: Int) -> Int {
  if x < 0 { -x } else { x }
}

total fn calls_abs(x: Int) -> Int {
  abs_val(x)
}

fn trunc_int(x: Float) -> Int {
  to_int(x)
}

fn quot_fn(a: Int, b: Int) -> Int {
  int::quot(a, b)
}

fn fdiv_fn(a: Int, b: Int) -> Int {
  floor_div(a, b)
}

trait Base[a] { fn value(x: a, v: Int) -> Int }
trait Sub[a]: Base[a] { fn ok(x: a) -> Bool }
struct W[a] { x: a }
impl Base[W[a]] { fn value(x, v) { v + 1 } }
impl Sub[W[a]] where Send[a] { fn ok(x) { true } }
fn work(y: a, v: Int) -> Int where Sub[a] { value(y, v) }
fn through_supertrait(v: Int) -> Int { work(W { x: 1 }, v) }
fn inferred_via(x, v) { work(W { x: x }, v) }
fn calls_inferred_via(v: Int) -> Int { inferred_via(1, v) }
";
    let c = check(src);
    assert!(c.ok(), "64-bit overflow must NOT trigger E_TOTAL_OBLIGATION:\n{}", c.render());

    let dir = TempDir::new("audit-overflow");
    dir.write("ov.ker", src);
    let o = ker_in(&dir.0, &["audit", "--json", "ov.ker"]);
    assert_eq!(code(&o), 0, "stderr:\n{}", stderr(&o));
    let j = json_of(&o);
    let defs = jarr(&j, "definitions");
    let def = |name: &str| defs.iter().find(|d| jstr(d, "name") == name).unwrap_or_else(|| panic!("missing {}", name));

    // Pure non-overflowing total functions: may_trap=false, may_overflow=false.
    for name in ["id", "wrap_add", "float_sq"] {
        assert!(!jbool(def(name), "may_trap"), "{} may_trap should be false", name);
        assert!(!jbool(def(name), "may_overflow"), "{} may_overflow should be false", name);
        assert_eq!(jstr(def(name), "termination"), "proved");
    }

    // Overflowing functions (direct & transitive): may_overflow=true.
    // A conditional impl's supertrait runs through its subtrait's bound.
    for name in ["sum_squares", "abs_val", "calls_abs", "trunc_int", "quot_fn", "fdiv_fn", "through_supertrait", "inferred_via", "calls_inferred_via"] {
        assert!(jbool(def(name), "may_overflow"), "{} may_overflow should be true", name);
    }

    // Human render includes `may_overflow:` clearly.
    let rendered = tools::audit(&c).render();
    assert!(rendered.contains("may_overflow: true"), "{}", rendered);
    assert!(rendered.contains("may_overflow: false"), "{}", rendered);
}

// ---------------------------------------------------------------------------
// 7. Reassignment invalidation soundness (Sol H2 preserved for relational facts!)

#[test]
fn reassignment_invalidates_stale_relational_and_membership_facts() {
    // 1. Shrinking `xs` inside `for i in xs.indices()` must NOT allow `xs[i]`.
    let bad_shrink = "\
total fn bad_shrink(xs0: Array[Int]) -> Int {
  var xs = xs0
  var s = 0
  for i in xs.indices() {
    s = s + xs[i]
    xs = []
  }
  s
}
";
    assert!(error_codes(&check(bad_shrink)).contains(&"E_TOTAL_OBLIGATION".to_string()));

    // 2. Removing a key from `d` invalidates `d.contains(k)`.
    let bad_remove = "\
total fn bad_remove(d0: Dict[String, Int], k: String) -> Int
  requires d0.contains(k)
{
  var d = d0
  d = dict::remove(d, k)
  d[k]
}
";
    assert!(error_codes(&check(bad_remove)).contains(&"E_TOTAL_OBLIGATION".to_string()));

    // 3. Reassigning index `i` in an `if` branch invalidates `i < len(xs)`.
    let bad_branch_mut = "\
total fn bad_branch(xs: Array[Int], b: Bool, j: Int) -> Int
  requires len(xs) > 0
{
  var i = 0
  if b {
    i = j
  }
  xs[i]
}
";
    assert!(error_codes(&check(bad_branch_mut)).contains(&"E_TOTAL_OBLIGATION".to_string()));

    // 4. Reassigning `b` invalidates `b != 0`.
    let bad_div_mut = "\
total fn bad_div_mut(a: Int, b0: Int, c: Int) -> Int
  requires b0 != 0
{
  var b = b0
  b = c
  floor_div(a, b)
}
";
    assert!(error_codes(&check(bad_div_mut)).contains(&"E_TOTAL_OBLIGATION".to_string()));
}

#[test]
fn match_guards_local_total_fn_and_prelude_has_helpers() {
    let ok = "\
total fn match_guard_idx(xs: Array[Int], i: Int) -> Int {
  match i {
    k if 0 <= k and k < len(xs) => xs[k],
    _ => 0,
  }
}

total fn match_guard_dict(d: Dict[String, Int], k: String) -> Int {
  match k {
    key if d.contains(key) => d[key],
    _ => 0,
  }
}

test \"match guards and array/dict/sorted_dict has\" {
  assert match_guard_idx([10, 20, 30], 1) == 20
  assert match_guard_idx([10, 20, 30], 5) == 0
  assert match_guard_dict([\"a\": 7], \"a\") == 7
  assert match_guard_dict([\"a\": 7], \"b\") == 0
  let xs = [10, 20]
  assert xs.has(0) and xs.has(1) and not xs.has(-1) and not xs.has(2)
  let d = [\"k\": 1]
  assert d.has(\"k\") and not d.has(\"z\")
  assert to_array(xs.indices()) == [0, 1]
  assert xs.enumerate() == [(0, 10), (1, 20)]
}
";
    let c = check(ok);
    assert!(c.ok(), "{}", c.render());
    let dir = TempDir::new("guards-helpers");
    dir.write("g.ker", ok);
    let o = ker_in(&dir.0, &["test", "--contracts=verify-proved", "g.ker"]);
    assert_eq!(code(&o), 0, "stderr:\n{}", stderr(&o));
    assert!(!stderr(&o).contains("E_PROVER_SOUNDNESS_BUG"), "{}", stderr(&o));

    // Local `total fn` inside a plain `fn` also enforces `E_TOTAL_OBLIGATION`.
    let local_bad = "\
fn outer(xs: Array[Int], i: Int) -> Int {
  total fn inner(a: Array[Int], k: Int) -> Int {
    a[k]
  }
  inner(xs, i)
}
";
    assert!(error_codes(&check(local_bad)).contains(&"E_TOTAL_OBLIGATION".to_string()));
}

// ---------------------------------------------------------------------------
// v0.2a freeze hardening (Fable audit H1/H2/M2, Low #1).

fn assert_total_obligation(src: &str) -> Checked {
    let c = check(src);
    assert!(error_codes(&c).iter().any(|x| x == "E_TOTAL_OBLIGATION"), "expected E_TOTAL_OBLIGATION, got {:?}\n{}\n--- source ---\n{}", error_codes(&c), c.render(), src);
    c
}

fn assert_checks(src: &str) {
    let c = check(src);
    assert!(c.ok(), "expected the program to check:\n{}\n--- source ---\n{}", c.render(), src);
}

#[test]
fn h1_condition_side_effects_do_not_leave_stale_facts() {
    // A condition that mutates `xs` after testing it must not let the
    // branch rely on the test.
    for src in [
        // `if` then-branch
        "total fn f(xs0: Array[Int], i: Int) -> Int { var xs = xs0; if 0 <= i and i < len(xs) and { xs = []; true } { xs[i] } else { 0 } }",
        // mutation through a captured-`var` closure call
        "total fn f(xs0: Array[Int]) -> Int { var xs = xs0; let shrink = fn() { xs = []; true }; if len(xs) > 0 and shrink() { xs[0] } else { 0 } }",
        // match guard
        "total fn f(xs0: Array[Int], k: Int) -> Int {\n  var xs = xs0\n  match k {\n    n if 0 <= n and n < len(xs) and { xs = []; true } => xs[n],\n    _ => 0,\n  }\n}",
        // else branch of an `or`
        "total fn f(xs0: Array[Int], i: Int) -> Int { var xs = xs0; if i < 0 or i >= len(xs) or { xs = []; false } { 0 } else { xs[i] } }",
        // later operand of a short-circuit `and`
        "total fn f(xs0: Array[Int], i: Int) -> Int { var xs = xs0; if 0 <= i and i < len(xs) and { xs = []; true } and xs[i] > 0 { 1 } else { 0 } }",
        // side effect in the index operand
        "total fn f(xs0: Array[Int]) -> Int { var xs = xs0; if len(xs) > 0 { xs[{ xs = []; 0 }] } else { 0 } }",
        // `while` condition
        "total fn f(xs0: Array[Int], i: Int) -> Int { var xs = xs0; for _ in range(0, 1) { if 0 <= i and i < len(xs) and { xs = []; true } { return xs[i] } }; 0 }",
    ] {
        assert_total_obligation(src);
    }
    // The same guards without the mutation still prove the access, also for
    // a captured `var` tested through `len(...)`.
    assert_checks("total fn f(xs0: Array[Int], i: Int) -> Int { var xs = xs0; if 0 <= i and i < len(xs) { xs[i] } else { 0 } }");
    assert_checks("total fn f(xs0: Array[Int], i: Int) -> Int { var xs = xs0; let peek = fn() { len(xs) }; if 0 <= i and i < len(xs) { xs[i] + peek() } else { 0 } }");
    // A fact established *after* the mutation is fine.
    assert_checks("total fn f(xs0: Array[Int]) -> Int { var xs = xs0; if { xs = [1, 2]; true } and len(xs) > 1 { xs[1] } else { 0 } }");
}

#[test]
fn an_assert_that_assigns_a_var_is_rejected() {
    // It would change what the assert just proved about a later index.
    let src = "fn f(xs0: Array[Int], i: Int) -> Int { var xs = xs0; assert 0 <= i and i < len(xs) and { xs = []; true }; xs[i] }\nfn main() -> Int = f([1], 0)\n";
    let c = check(src);
    assert!(c.errors().any(|d| d.code == "E_IMPURE_CONTRACT"), "{}", c.render());
}

#[test]
fn h2_total_fn_may_not_call_a_trapping_plain_fn() {
    let defs = "fn g(xs: Array[Int], i: Int) -> Int { xs[i] }\n\
                fn h(xs: Array[Int], i: Int) -> Int { g(xs, i) }\n\
                fn d(a: Int, b: Int) -> Int { a % b }\n\
                fn asserting(i: Int) -> Int { assert i > 0; i }\n\
                fn needs(xs: Array[Int], i: Int) -> Int requires 0 <= i and i < len(xs) { xs[i] }\n\
                fn calls_needs(xs: Array[Int]) -> Int { needs(xs, 0) }\n\
                fn rec_bad(xs: Array[Int], n: Int) -> Int { if n <= 0 { xs[0] } else { rec_bad(xs, n - 1) } }\n\
                fn add1(x: Int) -> Int { x + 1 }\n\
                fn safe(xs: Array[Int], i: Int) -> Int { if 0 <= i and i < len(xs) { xs[i] } else { 0 } }\n\
                ";
    for body in [
        "total fn f(xs: Array[Int], i: Int) -> Int { g(xs, i) }",
        "total fn f(xs: Array[Int], i: Int) -> Int { h(xs, i) }",
        "total fn f(a: Int, b: Int) -> Int { d(a, b) }",
        "total fn f(i: Int) -> Int { asserting(i) }",
        "total fn f(xs: Array[Int]) -> Int { calls_needs(xs) }",
        "total fn f(xs: Array[Int]) -> Int { rec_bad(xs, 3) }",
        // a local non-`total` `fn`
        "total fn f(xs: Array[Int], i: Int) -> Int {\n  fn get(j: Int) -> Int { xs[j] }\n  get(i)\n}",
    ] {
        let c = assert_total_obligation(&format!("{defs}{body}"));
        let d = c.user_diagnostics().find(|d| d.code == "E_TOTAL_OBLIGATION").unwrap();
        assert!(d.hint.as_deref().is_some_and(|h| h.contains("as `total fn`")), "{:?}", d.hint);
    }
    // Harmless or self-guarded helpers stay callable; a helper's `requires`
    // is still checked at the call site as before.
    for body in [
        "total fn f(x: Int) -> Int { add1(x) }",
        "total fn f(xs: Array[Int], i: Int) -> Int { safe(xs, i) }",
        "total fn f(xs: Array[Int]) -> Int { if len(xs) > 0 { needs(xs, 0) } else { 0 } }",
    ] {
        assert_checks(&format!("{defs}{body}"));
    }
    // Plain functions calling trapping helpers are unchanged.
    assert_checks(&format!("{defs}fn f(xs: Array[Int], i: Int) -> Int {{ g(xs, i) }}"));
}

#[test]
fn h2_prelude_total_fns_stay_callable_from_total_fn() {
    assert_checks(
        "total fn f(xs: Array[Int]) -> Int {\n  let ys = xs.map(fn(x) { x + 1 }).filter(fn(x) { x > 0 })\n  let s = ys.fold(0, fn(a, x) { a + x })\n  if ys.all(fn(x) { x > 0 }) and ys.any(fn(x) { x > 1 }) { s } else { len(sort(ys)) }\n}",
    );
}

#[test]
fn m2_unproved_assert_in_total_fn_is_an_obligation() {
    let c = assert_total_obligation("total fn f(xs: Array[Int], i: Int) -> Int { assert 0 <= i and i < len(xs); xs[i] }");
    let d = c.user_diagnostics().find(|d| d.code == "E_TOTAL_OBLIGATION").unwrap();
    assert!(d.message.contains("assert"), "{}", d.message);
    // A statically proved `assert` is fine.
    assert_checks("total fn f(xs: Array[Int], i: Int) -> Int requires 0 <= i and i < len(xs) { assert i < len(xs); xs[i] }");
    // Plain `fn` and `test` keep runtime assertions.
    assert_checks("fn f(xs: Array[Int], i: Int) -> Int { assert 0 <= i and i < len(xs); xs[i] }\ntest \"t\" { assert f([1, 2], 1) == 2 }");
}

#[test]
fn low1_while_in_total_fn_suggests_for_or_recursion() {
    let c = check("total fn f(n: Int) -> Int {\n  var i = 0\n  while i < n {\n    i += 1\n  }\n  i\n}");
    let d = c.user_diagnostics().find(|d| d.code == "E_NOT_TOTAL").unwrap_or_else(|| panic!("{}", c.render()));
    let hint = d.hint.clone().unwrap_or_default();
    assert!(hint.contains("`for`") && hint.contains("`decreases`") && hint.contains("recursive `total fn`"), "{hint}");
}

#[test]
fn b2_impls_of_total_trait_methods_carry_domain_obligations_without_total() {
    let st = "struct V { xs: Array[Int] }\n";
    for imp in [
        "impl Eq[V] { fn eq(a, b) { a.xs[0] == b.xs[0] } }",
        "impl Ord[V] { fn cmp(a, b) { cmp(a.xs[0], b.xs[0]) } }",
        "impl Add[V] { fn add(a, b) { V { xs: [a.xs[0] + b.xs[0]] } } }",
        "impl Show[V] { fn show(a) { \"V{a.xs[0]}\" } }",
        "impl Eq[V] { fn eq(a, b) { int::quot(len(a.xs), len(b.xs)) == 1 } }",
    ] {
        let c = assert_total_obligation(&format!("{st}{imp}\ntotal fn f(a: V, b: V) -> Bool {{ a == b }}\n"));
        let d = c.user_diagnostics().find(|d| d.code == "E_TOTAL_OBLIGATION").unwrap();
        let line = c.sources.get(d.source).line_col(d.span.start).line;
        assert_eq!(line, 2, "the obligation is reported in the impl body: {}", c.render());
    }
    // Trap-free impls without `total` check; so does a guarded index.
    assert_checks(&format!("{st}impl Eq[V] {{ fn eq(a, b) {{ a.xs == b.xs }} }}\ntotal fn f(a: V, b: V) -> Bool {{ a == b }}\n"));
    assert_checks(&format!(
        "{st}impl Show[V] {{ fn show(a) {{ let xs = a.xs; if len(xs) > 0 {{ \"V{{xs[0]}}\" }} else {{ \"V\" }} }} }}\n"
    ));
    // A non-`total` trait method keeps runtime checks in its impls.
    assert_checks("trait Pick[c] {\n  fn pick(self: c) -> Int\n}\nstruct W { xs: Array[Int] }\nimpl Pick[W] { fn pick(self) { self.xs[0] } }\n");
    // `Index::index` impls are checked as `total` too (callers prove `has`).
    assert_total_obligation(
        "struct B { xs: Array[Int] }\nimpl Index[B] {\n  type Key = Int\n  type Val = Int\n  fn index(self, k) { self.xs[k] }\n  fn has(self, k) { 0 <= k and k < len(self.xs) }\n}\n",
    );
}

#[test]
fn m3_trapping_plain_fn_used_as_a_value_in_total_fn_is_an_obligation() {
    let defs = "fn g(i: Int) -> Int { [1, 2][i] }\ntotal fn apply(f: total (Int) -> Int, i: Int) -> Int { f(i) }\n";
    for body in [
        "total fn t(xs: Array[Int], i: Int) -> Array[Int] { xs.map(g) }",
        "total fn t(xs: Array[Int], i: Int) -> Int { let h = g; h(i) }",
        "total fn t(xs: Array[Int], i: Int) -> Int { [g][0](i) }",
        "total fn t(xs: Array[Int], i: Int) -> Int { apply(g, i) }",
    ] {
        let c = assert_total_obligation(&format!("{defs}{body}\n"));
        let n = c.user_diagnostics().filter(|d| d.code == "E_TOTAL_OBLIGATION").count();
        assert_eq!(n, 1, "exactly one obligation for `{body}`:\n{}", c.render());
        let d = c.user_diagnostics().find(|d| d.code == "E_TOTAL_OBLIGATION").unwrap();
        assert!(d.message.contains("`g`") && d.message.contains("value"), "{}", d.message);
    }
    // A direct call reports once, with the callee message.
    let c = assert_total_obligation(&format!("{defs}total fn t(i: Int) -> Int {{ g(i) }}\n"));
    assert_eq!(c.user_diagnostics().filter(|d| d.code == "E_TOTAL_OBLIGATION").count(), 1, "{}", c.render());
    // Trap-free plain helpers and `total` helpers are fine as values.
    assert_checks("fn s(i: Int) -> Int { i * 2 }\ntotal fn tg(i: Int) -> Int requires 0 <= i and i < 2 { [1, 2][i] }\ntotal fn t(xs: Array[Int]) -> Array[Int] { xs.map(s) }\ntotal fn u(i: Int) -> Int { let h = s; h(i) }\n");
    // A plain `fn` may pass trapping helpers around.
    assert_checks(&format!("{defs}fn t(xs: Array[Int]) -> Array[Int] {{ xs.map(g) }}\n"));
    // Even a `total fn` with a `requires` precondition (or `last`, `int::quot`, `index`)
    // cannot be passed as an indirect value inside a `total fn`.
    assert_total_obligation(
        "total fn div1(x: Int) -> Int requires x != 0 { int::quot(10, x) }\ntotal fn bad(xs: Array[Int]) -> Array[Int] { xs.map(div1) }\n",
    );
    assert_total_obligation("total fn bad(xs: Array[Array[Int]]) -> Array[Int] { xs.map(last) }\n");
    assert_total_obligation("total fn bad() -> Int { let f = int::quot; f(10, 0) }\n");
    assert_total_obligation("total fn bad(xs: Array[Int]) -> Int { let f = index; f(xs, 99) }\n");
}
