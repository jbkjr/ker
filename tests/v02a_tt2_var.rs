//! Pass TT-2B: Koka-style `var` as a scoped `State@x` handler.
//!
//! A `var` used across a closure or handler boundary (a lambda, a local
//! `fn`, a `with` continuation, a `handle` body or clause) is *captured*:
//! its declaration installs a scoped `LocalState@x` handler (a fresh skolem
//! `x`) around the rest of its block, so closures share it by reference,
//! the effect is discharged at the block's end (pure functions stay pure),
//! and a closure that uses it can't outlive the block (skolem escape) or
//! cross a thread (`LocalState` is not thread-safe). `with f(a); rest` is
//! literally `f(a, fn() { rest })`. Every other `var` stays a plain local.

use ker::driver::{self, Checked};
use ker::eval::{self, CaptureHost};
use ker::lower;

// ---------------------------------------------------------------------------
// Helpers

fn check(src: &str) -> Checked {
    driver::check_str("tt2.ker", src)
}

fn codes(c: &Checked) -> Vec<String> {
    c.errors().map(|d| d.code.clone()).collect()
}

fn ok(src: &str) -> Checked {
    let c = check(src);
    assert!(c.ok(), "expected no errors for:\n{}\n{}", src, c.render());
    c
}

fn rejects(src: &str, code: &str) -> Checked {
    let c = check(src);
    assert!(codes(&c).iter().any(|x| x == code), "expected {} for:\n{}\ngot {:?}\n{}", code, src, codes(&c), c.render());
    c
}

fn program(src: &str) -> ker::core_ir::Program {
    let c = ok(src);
    lower::lower_program(&c).unwrap_or_else(|ds| panic!("lowering failed: {:?}", ds.iter().map(|d| d.message.clone()).collect::<Vec<_>>()))
}

fn out(src: &str) -> String {
    let p = program(src);
    let mut host = CaptureHost::default();
    eval::run_main_with(&p, &mut host).unwrap_or_else(|e| panic!("trap: {}\n{}", e, src));
    host.stdout
}

/// Names of the synthetic scoped effects lowered for captured `var`s.
fn var_effects(p: &ker::core_ir::Program) -> Vec<String> {
    p.effects.iter().filter(|e| e.name.contains("#var.")).map(|e| e.name.clone()).collect()
}

const TWICE: &str = "fn twice(k: () -> Unit ! e) -> Unit ! e {\n  k();\n  k()\n}\n\
fn pair(k: () -> Int ! e) -> (Int, Int) ! e { (k(), k()) }\n\
fn apply(f: () -> Unit ! e) -> Unit ! e { f() }\n";

const AMB: &str = "use std::list::{List, Cons, Nil}\n\
effect Amb { multi flip() -> Bool, }\n\
effect Tick { tick() -> Unit, }\n\
fn app(xs: List[a], ys: List[a]) -> List[a] {\n  match xs {\n    Nil => ys,\n    Cons(x, rest) => Cons(x, app(rest, ys)),\n  }\n}\n\
fn enumerate(body: () -> a ! {Amb | e}) -> List[a] ! e {\n  handle body() {\n    return(x) => Cons(x, Nil),\n    flip() => app(resume(true), resume(false)),\n  }\n}\n";

// ---------------------------------------------------------------------------
// Pure functions stay pure

#[test]
fn a_counter_in_a_map_callback_keeps_the_function_pure() {
    let src = "fn bump_all(xs: Array[Int]) -> Array[Int] {\n  var count = 0;\n  xs.map(fn(x) { count += 1; x + count })\n}\n\
total fn scaled(xs: Array[Int]) -> Array[Int] {\n  var k = 0;\n  xs.map(fn(x) { k += 1; x * k })\n}\n\
fn main() -> Unit ! {Console} { println(show(bump_all([10, 20, 30]))); println(show(scaled([5, 5, 5]))) }\n";
    let c = ok(src);
    assert_eq!(c.resolved.captured_vars.len(), 2);
    assert_eq!(out(src), "[11, 22, 33]\n[5, 10, 15]\n");
}

#[test]
fn an_uncaptured_var_stays_a_plain_local() {
    let src = "fn plain(xs: Array[Int]) -> Int {\n  var s = 0;\n  for x in xs { s += x };\n  var i = 0;\n  while i < 3 { s += i; i += 1 };\n  s\n}\n\
fn main() -> Unit ! {Console} { println(show(plain([1, 2]))) }\n";
    let c = ok(src);
    assert!(c.resolved.captured_vars.is_empty());
    let p = program(src);
    assert!(var_effects(&p).is_empty(), "{:?}", var_effects(&p));
    assert_eq!(out(src), "6\n");
    // Only captured `var`s get a handler.
    let p = program("fn apply(f: () -> Unit ! e) -> Unit ! e { f() }\nfn f() -> Int {\n  var a = 0;\n  var b = 0;\n  a += 1;\n  apply(fn() { b += 1 });\n  a + b\n}\nfn main() -> Unit { let _ = f(); }\n");
    assert_eq!(var_effects(&p), vec!["f#var.b".to_string()]);
}

// ---------------------------------------------------------------------------
// `with f(a); rest` is `f(a, fn() { rest })`

#[test]
fn with_and_an_explicit_closure_agree() {
    let with_form = format!("{}fn main() -> Unit ! {{Console}} {{\n  var n = 0;\n  with twice();\n  n += 1;\n  println(\"n={{n}}\")\n}}\n", TWICE);
    let call_form = format!("{}fn main() -> Unit ! {{Console}} {{\n  var n = 0;\n  twice(fn() {{ n += 1; println(\"n={{n}}\") }})\n}}\n", TWICE);
    assert_eq!(out(&with_form), "n=1\nn=2\n");
    assert_eq!(out(&with_form), out(&call_form));
    let pairs = format!(
        "{}fn w() -> (Int, Int) {{\n  var n = 0;\n  with pair();\n  n += 1;\n  n\n}}\nfn c() -> (Int, Int) {{\n  var n = 0;\n  pair(fn() {{ n += 1; n }})\n}}\nfn main() -> Unit ! {{Console}} {{ println(show((w(), c()))) }}\n",
        TWICE
    );
    assert_eq!(out(&pairs), "((1, 2), (1, 2))\n");
}

#[test]
fn with_and_an_explicit_closure_agree_under_multi() {
    let src = format!(
        "{}fn w() -> List[Int] {{\n  var n = 0;\n  with enumerate();\n  let _ = flip();\n  n += 1;\n  n\n}}\n\
fn c() -> List[Int] {{\n  var n = 0;\n  enumerate(fn() {{ let _ = flip(); n += 1; n }})\n}}\n\
fn main() -> Unit ! {{Console}} {{ println(show(w())); println(show(c())) }}\n",
        AMB
    );
    assert_eq!(out(&src), "Cons(1, Cons(2, Nil))\nCons(1, Cons(2, Nil))\n");
}

#[test]
fn a_closed_pure_callback_rejects_a_var_crossing_it_either_way() {
    rejects("fn run(k: () -> Int) -> Int { k() }\nfn f() -> Int {\n  var n = 0;\n  with run;\n  n += 1;\n  n\n}\n", "E_UNHANDLED_EFFECT");
    rejects("fn run(k: () -> Int) -> Int { k() }\nfn f() -> Int {\n  var n = 0;\n  run(fn() { n += 1; n })\n}\n", "E_UNHANDLED_EFFECT");
}

#[test]
fn a_var_crossing_a_pure_callback_is_reported_once_per_closure() {
    let c = rejects(
        "fn run(k: () -> Int) -> Int { k() }\nfn f() -> Int {\n  var n = 0;\n  run(fn() { n += 1; n + n }) + run(fn() { n * n })\n}\n",
        "E_UNHANDLED_EFFECT",
    );
    let msgs: Vec<String> = c.errors().map(|d| d.message.clone()).collect();
    assert_eq!(msgs.len(), 2, "{msgs:#?}");
    // The `Diverge` every unannotated function type carries isn't an
    // effect the reader chose; it isn't listed.
    assert!(msgs.iter().all(|m| m.ends_with("a function value here may use no effects.")), "{msgs:#?}");
    let c = rejects("fn run(k: () -> Int) -> Int { k() }\nfn f() -> Int ! {Console} { run(fn() { println(\"x\"); 1 }) }\n", "E_UNHANDLED_EFFECT");
    assert!(c.errors().any(|d| d.message.ends_with("the surrounding function value may use no effects.")), "{}", c.render());
    // Nor is it listed among what a call needs, where it is allowed.
    let c = rejects(
        "effect Obs { obs(n: Int) -> Int }\nfn run1(b: () -> Int ! e) -> Int ! e { b() }\nfn owner(n: Int, cb: (Int) -> Int ! e) -> Int ! {Obs | e} where OneShot[e] {\n  var x = n\n  let bump = fn(d: Int) { x += d; x }\n  with run1()\n  var t = bump(1)\n  if n > 0 { t += owner(n - 1, fn(k: Int) { bump(k) + cb(k) }) }\n  t\n}\n",
        "E_UNHANDLED_EFFECT",
    );
    assert!(c.errors().any(|d| d.message.contains("which needs `{Obs | e}`, but the surrounding function value may only use {Obs, var x | e}.")), "{}", c.render());
}

// ---------------------------------------------------------------------------
// Closures, local functions and handlers share the `var`

#[test]
fn nested_closures_local_fns_and_places_share_an_outer_var() {
    let src = format!(
        "{}fn places() -> (Array[Int], Dict[String, Int]) {{\n  var xs = [1, 2, 3];\n  var d = [\"a\": 1];\n  let set_x = fn(i: Int, v: Int) {{ xs[i] = v }};\n  let set_d = fn(k: String, v: Int) {{ d[k] = v }};\n  set_x(0, 10);\n  set_d(\"b\", 2);\n  apply(fn() {{ apply(fn() {{ xs[2] += 100 }}) }});\n  (xs, d)\n}}\n\
fn rec_local() -> Int {{\n  var acc = 0;\n  fn go(n: Int) -> Unit {{\n    if n > 0 {{\n      acc += n;\n      go(n - 1)\n    }}\n  }}\n  go(4);\n  acc\n}}\n\
effect E {{ op() -> Unit, }}\n\
fn in_handler() -> Int {{\n  var t = 0;\n  handle {{ op(); t += 10; op() }} {{\n    op() => {{ t += 1; resume(()) }},\n  }};\n  t\n}}\n\
fn main() -> Unit ! {{Console}} {{ println(show(places())); println(show(rec_local())); println(show(in_handler())) }}\n",
        TWICE
    );
    assert_eq!(out(&src), "([10, 2, 103], [\"a\": 1, \"b\": 2])\n10\n12\n");
}

#[test]
fn control_transfer_and_outer_vars_cross_a_captured_var_scope() {
    // `break` / `continue` / `return` after a captured `var` leave its
    // scope; an outer `var` assigned there (`total`) and handler state
    // (`s`) are written back; each iteration gets a fresh `var`.
    let src = format!(
        "{}fn loops(xs: Array[Int]) -> Int {{\n  var total = 0;\n  for x in xs {{\n    var seen = 0;\n    apply(fn() {{ seen += x }});\n    if seen > 100 {{ return -1 }}\n    if seen < 0 {{ continue }}\n    if seen == 7 {{ break }}\n    total += seen\n  }};\n  total\n}}\n\
effect Tick {{ tick() -> Unit, }}\n\
fn clause_state() -> Int {{\n  handle {{ tick(); tick() }} state s = 0 {{\n    return(_) => s,\n    tick() => {{\n      var k = 1;\n      apply(fn() {{ k += 1 }});\n      s += k;\n      resume(())\n    }},\n  }}\n}}\n\
fn fresh() -> Array[Int] {{\n  var acc = [];\n  for i in [1, 2, 3] {{\n    var c = 0;\n    apply(fn() {{ c += i }});\n    acc = push(acc, c)\n  }};\n  acc\n}}\n\
fn checked() -> Int {{\n  var i = 0;\n  var hits = 0;\n  while i < 5 {{\n    apply(fn() {{ hits += 1 }});\n    assert hits > 0;\n    i += 1\n  }};\n  hits\n}}\n\
fn main() -> Unit ! {{Console}} {{\n  println(show((loops([1, 2, -5, 7, 9]), loops([200]))));\n  println(show(clause_state()));\n  println(show(fresh()));\n  println(show(checked()))\n}}\n",
        TWICE
    );
    assert_eq!(out(&src), "(3, -1)\n4\n[1, 2, 3]\n5\n");
}

// ---------------------------------------------------------------------------
// Fable's `multi` conformance pair

#[test]
fn a_var_inside_a_multi_handler_is_per_branch() {
    let src = format!(
        "{}fn inside() -> List[(Int, Int)] {{\n  enumerate(fn() {{\n    var n = 0;\n    let bump = fn() {{ n += 1 }};\n    let _ = flip();\n    bump();\n    (n, n)\n  }})\n}}\nfn main() -> Unit ! {{Console}} {{ println(show(inside())) }}\n",
        AMB
    );
    assert_eq!(out(&src), "Cons((1, 1), Cons((1, 1), Nil))\n");
}

#[test]
fn a_var_outside_a_multi_handler_is_shared_by_every_branch() {
    let src = format!(
        "{}fn outside() -> (List[Int], Int) {{\n  var visits = 0;\n  let xs = enumerate(fn() {{\n    visits += 1;\n    let b = flip();\n    visits += 1;\n    if b {{ 1 }} else {{ 0 }}\n  }});\n  (xs, visits)\n}}\nfn main() -> Unit ! {{Console}} {{ println(show(outside())) }}\n",
        AMB
    );
    assert_eq!(out(&src), "(Cons(1, Cons(0, Nil)), 3)\n");
}

#[test]
fn handler_state_under_a_multi_handler_stays_per_branch() {
    let src = format!(
        "{}fn counted() -> List[Int] {{\n  enumerate(fn() {{\n    handle {{\n      let _ = flip();\n      tick();\n      tick()\n    }} state s = 0 {{\n      return(_) => s,\n      tick() => {{ s += 1; resume(()) }},\n    }}\n  }})\n}}\nfn main() -> Unit ! {{Console}} {{ println(show(counted())) }}\n",
        AMB
    );
    assert_eq!(out(&src), "Cons(2, Cons(2, Nil))\n");
    // ... and a closure still can't assign it.
    rejects(
        "effect Tick { tick() -> Unit, }\nfn f(b: () -> Unit ! {Tick}) -> Int {\n  handle b() state n = 0 {\n    return(_) => n,\n    tick() => { let g = fn() { n += 1 }; g(); resume(()) },\n  }\n}\n",
        "E_VAR_CAPTURE_MUT",
    );
}

// ---------------------------------------------------------------------------
// Escape and thread safety

#[test]
fn a_closure_using_a_var_cannot_outlive_its_block() {
    // Returned from the function.
    rejects("fn bad() -> () -> Int { var n = 0; fn() { n += 1; n } }\n", "E_UNHANDLED_EFFECT");
    rejects("fn bad() -> () -> Int ! e { var n = 0; fn() { n += 1; n } }\n", "E_UNHANDLED_EFFECT");
    // Stored in an outer variable.
    rejects("fn bad() -> Int { var g = fn() { 0 }; { var n = 0; g = fn() { n += 1; n } }; g() }\n", "E_VAR_ESCAPE");
    rejects("fn bad() -> Int { var g = fn() { 0 }; { var n = 0; fn bump() -> Int { n += 1; n }; g = bump }; g() }\n", "E_VAR_ESCAPE");
    // Returned from the declaring block inside a data structure.
    rejects("fn bad() -> Int { let gs = { var n = 0; [fn() { n }] }; 1 }\n", "E_VAR_ESCAPE");
    // Used inside the block: fine.
    ok("fn good() -> Int { let r = { var n = 0; let g = fn() { n += 1; n }; g() + g() }; r }\n");
}

#[test]
fn a_closures_var_state_is_named_by_the_var() {
    let c = rejects("fn bad() -> Int { var n = 0; let g = fn() { n += 1; n }; let s: () -> String = g; 0 }\n", "E_TYPE_MISMATCH");
    assert!(c.render().contains("var n") && !c.render().contains("LocalState"), "{}", c.render());
}

#[test]
fn a_closure_using_a_var_is_not_thread_safe() {
    let par = "fn par(f: () -> a ! e) -> a ! e where ThreadSafe[e] { f() }\n";
    rejects(&format!("{}fn bad() -> Int {{ var n = 0; par(fn() {{ n += 1; n }}) }}\n", par), "E_NOT_THREADSAFE");
    ok(&format!("{}fn good() -> Int {{ var n = 0; let m = n; par(fn() {{ m + 1 }}) }}\n", par));
    rejects("fn send_it(x: a) -> a where Send[a] { x }\nfn bad() -> Int { var n = 0; let f = send_it(fn() { n += 1; n }); f() }\n", "E_NOT_SEND");
}

#[test]
fn prover_invalidates_captured_vars_across_calls_and_inside_closures() {
    // A closure that wipes an outer `var` array MUST invalidate `len(arr) > 0`
    // after calling it so `total fn` never erases an unsafe index check!
    rejects(
        "total fn sneaky_clear(xs: Array[Int]) -> Int\n  requires len(xs) > 0\n{\n  var arr = xs\n  let wipe = fn() { arr = [] }\n  wipe()\n  arr[0]\n}\n",
        "E_TOTAL_OBLIGATION",
    );
    // Inside a closure body, an outer captured `var` may have changed before
    // the closure is called (`arr = []` before `read0()`), so `arr[0]` must NOT
    // assume `len(arr) > 0` from creation time!
    rejects(
        "total fn sneaky_capture(xs: Array[Int]) -> Int\n  requires len(xs) > 0\n{\n  var arr = xs\n  let read0 = fn() { arr[0] }\n  arr = []\n  read0()\n}\n",
        "E_TOTAL_OBLIGATION",
    );
    // Meanwhile, an uncaptured parameter `xs` keeps its `len(xs) > 0` fact
    // even when another local `var count` IS captured by a closure!
    ok(
        "total fn safe_uncaptured(xs: Array[Int]) -> Int\n  requires len(xs) > 0\n{\n  var count = 0\n  let _ = xs.map(fn(x) { count += 1; x + count })\n  xs[0]\n}\n",
    );
}

#[test]
fn assert_on_captured_var_inside_closure_still_prevents_escape() {
    // A closure whose only use of an outer `var` is inside `assert` still
    // needs `LocalState@x` and cannot escape `x`'s declaring block!
    rejects(
        "fn leak() -> () -> Unit {\n  var x = 0\n  let f = fn() { assert x == 0 }\n  f\n}\n",
        "E_VAR_ESCAPE",
    );
    rejects(
        "fn leak_block() -> Int {\n  let gs = { var x = 0; [fn() { assert x == 0 }] }\n  len(gs)\n}\n",
        "E_VAR_ESCAPE",
    );
    // In-scope `assert` reading a captured `var` (both outside and inside a
    // non-escaping closure) remains valid and pure!
    assert_eq!(
        out("fn ok_assert() -> Int {\n  var x = 0\n  let bump = fn() { x += 1 }\n  let check = fn() { assert x == 1 }\n  bump()\n  check()\n  assert x == 1\n  x\n}\nfn main() ! Console { println(show(ok_assert())) }\n"),
        "1\n"
    );
}

// ---------------------------------------------------------------------------
// v0.2a freeze hardening (Fable M1): a contract may not read a `var`.

#[test]
fn m1_contract_reading_a_var_is_impure() {
    // The escaping local `fn` from the audit.
    let c = rejects(
        "fn mk() -> (Int) -> Int {\n  var n = 10\n  fn g(x: Int) -> Int\n    requires x > n\n  { x }\n  g\n}",
        "E_IMPURE_CONTRACT",
    );
    let d = c.errors().find(|d| d.code == "E_IMPURE_CONTRACT").unwrap();
    assert!(d.message.contains("`n`") && d.message.contains("snapshot it with `let`"), "{}", d.message);
    // Non-escaping, and `ensures`, too.
    rejects("fn f() -> Int {\n  var n = 10\n  fn g(x: Int) -> Int\n    requires x > n\n  { x }\n  n += 1\n  g(20)\n}", "E_IMPURE_CONTRACT");
    rejects("fn f() -> Int {\n  var n = 10\n  fn g(x: Int) -> Int\n    ensures result >= n\n  { x }\n  g(20)\n}", "E_IMPURE_CONTRACT");
    // A `let` snapshot or a parameter is fine.
    ok("fn mk() -> (Int) -> Int {\n  var n = 10\n  n += 1\n  let n0 = n\n  fn g(x: Int) -> Int\n    requires x > n0\n  { x }\n  g\n}");
    ok("fn g(x: Int, n: Int) -> Int\n  requires x > n\n{ x }\nfn f() -> Int {\n  var n = 10\n  g(20, n)\n}");
    // An in-scope `assert` on a `var` is unchanged.
    assert_eq!(out("fn main() ! Console {\n  var x = 1\n  assert x == 1\n  x += 1\n  assert x == 2\n  println(\"{x}\")\n}"), "2\n");
}
