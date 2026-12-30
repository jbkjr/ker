//! Ker v0.2a Wave 2B Part 2 exit gate: surface semantics (nominal structs,
//! named variants, receiver dot-calls, `var`, loops and early exit, field
//! and index places, `with` crossing, handler state as a clause-scoped
//! `var`), traits (supertraits, associated types and equality bounds,
//! default methods, honest `opaque`, the orphan rule), pure arithmetic,
//! collections and `std::dict`, scoped capabilities and typed errors
//! (`Throw`, `?`, `ToError` at the declared row). Most of these check only;
//! the evaluator support lands in Wave 3 (`E_UNSUPPORTED_RUNTIME`).

use ker::driver::{self, Checked, CheckOptions};
use ker::eval::{self, CaptureHost};
use ker::lower;

// ---------------------------------------------------------------------------
// Helpers

fn check(src: &str) -> Checked {
    driver::check_str("test.ker", src)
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

fn diag<'a>(c: &'a Checked, code: &str) -> &'a ker::diag::Diagnostic {
    c.diagnostics.iter().find(|d| d.code == code).unwrap_or_else(|| panic!("no {} in\n{}", code, c.render()))
}

fn modules(main: &str, files: &[(&str, &str)]) -> Checked {
    let files: Vec<(String, String)> = files.iter().map(|(n, t)| (n.to_string(), t.to_string())).collect();
    let loader = driver::memory_loader(files);
    driver::check(driver::load("main.ker", main, &loader))
}

/// Check, lower and evaluate `main`, returning its printed output.
fn output(src: &str) -> String {
    let c = ok(src);
    let p = match lower::lower_program(&c) {
        Ok(p) => p,
        Err(ds) => panic!("lowering failed:\n{}", ds.iter().map(|d| d.render(&c.sources)).collect::<Vec<_>>().join("\n")),
    };
    let mut host = CaptureHost::default();
    eval::run_main_with(&p, &mut host).unwrap_or_else(|e| panic!("trap: {}", e));
    host.stdout
}

/// The program checks but lowering refuses it until Wave 3.
fn runtime_gated(src: &str) {
    let c = ok(src);
    let errs = lower::lower_program(&c).expect_err("expected E_UNSUPPORTED_RUNTIME");
    assert!(errs.iter().any(|d| d.code == "E_UNSUPPORTED_RUNTIME"), "{:?}", errs.iter().map(|d| &d.code).collect::<Vec<_>>());
}

// ---------------------------------------------------------------------------
// Nominal structs and named variants

const SHAPES: &str = r#"struct Pos { x: Int, y: Int }
struct Item { name: String, pos: Pos }
struct Config { host: String, port: Int }

type Shape = Circle { r: Float } | Rect { w: Float, h: Float } | Empty

fn area(s: Shape) -> Float {
  match s {
    Circle { r } => 3.0 * r * r,
    Rect { w, .. } => w * w,
    Empty => 0.0,
  }
}

fn configure(host: String) -> Config {
  let c = Config { host, port: 80 };
  Config { ..c, port: 8080 }
}

fn port_of(c: Config) -> Int { c.port }
fn circle() -> Shape { Circle { r: 2.0 } }
fn x_of(i: Item) -> Int { i.pos.x }
"#;

#[test]
fn structs_punning_update_named_variants_and_field_reads_check() {
    ok(&format!("{}fn main() -> Int {{ port_of(configure(\"h\")) }}\n", SHAPES));
}

#[test]
fn struct_literal_errors() {
    rejects("struct P { x: Int, y: Int }\nfn f() -> P { P { x: 1 } }\n", "E_MISSING_FIELD");
    rejects("struct P { x: Int }\nfn f() -> P { P { x: 1, z: 2 } }\n", "E_UNKNOWN_FIELD");
    rejects("struct P { x: Int }\nfn f() -> P { P { x: 1, x: 2 } }\n", "E_DUPLICATE");
    rejects("type Q = Q(Int)\nfn f() -> Q { Q { x: 1 } }\n", "E_NOT_A_STRUCT");
    rejects("struct P { x: Int }\nfn f() -> P { P { x: \"no\" } }\n", "E_TYPE_MISMATCH");
    rejects("struct P { x: Int }\nfn f(p: P) -> Int { p.z }\n", "E_RECORD_FIELD");
    // `{ ..base }` copies a struct; a multi-variant base could be another variant.
    rejects("type S = A { v: Int } | B { v: Int }\nfn f(s: S) -> S { A { ..s, v: 1 } }\n", "E_STRUCT_UPDATE");
}

#[test]
fn struct_literals_and_field_reads_run() {
    assert_eq!(output("struct P { x: Int, y: Int }\nfn main() -> Unit ! {Console} { let p = P { y: 2, x: 1 }; let q = P { ..p, x: 9 }; println(show((p.x, p.y, q.x, q.y))) }\n"), "(1, 2, 9, 2)\n");
    assert_eq!(output("struct P { x: Int }\nfn get(p: P) -> Int { p.x }\nfn main() -> Unit ! {Console} { println(show(get(P(1)))) }\n"), "1\n");
}

// ---------------------------------------------------------------------------
// Honest `opaque` and `derive`

const UTIL: &str = "pub opaque struct S { v: Int }\npub opaque struct T { v: Int } derive(Eq)\npub fn mk() -> S { S { v: 1 } }\npub fn mkt() -> T { T { v: 1 } }\npub fn v_of(s: S) -> Int { s.v }\n";

#[test]
fn opaque_fields_are_private_and_derive_nothing_outside_their_module() {
    let c = modules("use util\nfn f(s: util::S) -> Int { s.v }\n", &[("util.ker", UTIL)]);
    assert!(codes(&c).contains(&"E_PRIVATE_FIELD".to_string()), "{}", c.render());
    let c = modules("use util\nfn g() -> Bool { util::mk() == util::mk() }\n", &[("util.ker", UTIL)]);
    assert!(codes(&c).contains(&"E_NOT_COMPARABLE".to_string()), "{}", c.render());
    // The owner opts in with `derive(...)`; inside its module it is transparent.
    let c = modules("use util\nfn h() -> Bool { util::mkt() == util::mkt() }\nfn i() -> Int { util::v_of(util::mk()) }\n", &[("util.ker", UTIL)]);
    assert!(c.ok(), "{}", c.render());
    let c = modules("use util\nfn s() -> String { show(util::mk()) }\n", &[("util.ker", UTIL)]);
    assert!(codes(&c).contains(&"E_NO_IMPL".to_string()), "{}", c.render());
}

#[test]
fn dict_sorted_dict_and_set_all_have_ord() {
    // Law Zero: `Ord[Dict]` is lexicographic on the entries, consistent
    // with its order-sensitive `==`.
    ok("fn f(a: Dict[Int, Int], b: Dict[Int, Int]) -> Bool { a < b }\n");
    ok("fn f(a: Set[Int], b: Set[Int]) -> Bool { a < b }\n");
    rejects("fn f(a: Dict[Int, Int -> Int], b: Dict[Int, Int -> Int]) -> Bool { a < b }\n", "E_NOT_COMPARABLE");
    ok("fn f(a: Dict[Int, Int], b: Dict[Int, Int]) -> Bool { a == b }\n");
    ok("fn f(a: SortedDict[Int, Int], b: SortedDict[Int, Int]) -> Bool { a < b }\n");
}

#[test]
fn derive_on_a_transparent_type_is_a_redundancy_warning() {
    let c = ok("struct P { x: Int } derive(Eq, Show)\n");
    let w: Vec<&str> = c.diagnostics.iter().filter(|d| d.code == "W_REDUNDANT_DERIVE").map(|d| d.code.as_str()).collect();
    assert_eq!(w.len(), 2, "{}", c.render());
    rejects("struct P { x: Int } derive(Add)\n", "E_NOT_DERIVABLE");
    rejects("struct P { x: Int } derive(Nope)\n", "E_UNKNOWN_TRAIT");
    // The owner may replace a derived core trait, but must provide its method,
    // and may not both derive and implement it.
    rejects("struct P { x: Int }\nimpl Eq[P] { }\n", "E_MISSING_METHOD");
    rejects("struct P { x: Int } derive(Eq)\nimpl Eq[P] { fn eq(a, b) { true } }\n", "E_COHERENCE");
}

// ---------------------------------------------------------------------------
// Receiver dot-calls

const BAG: &str = "struct Bag { items: Array[Int], f: (Int) -> Int }\nfn size(b: Bag) -> Int { len(b.items) }\nfn add_to(b: Bag, n: Int) -> Int { size(b) + n }\n";

#[test]
fn dot_calls_resolve_field_then_defining_module_then_trait_method() {
    let c = ok(&format!("{}fn a(b: Bag) -> Int {{ b.size() + b.add_to(2) }}\nfn c(xs: Array[Int]) -> Int {{ xs.len() }}\nfn d(l: List[Int]) -> Int {{ l.len() }}\n", "use std::list::{List}\n".to_string() + BAG));
    assert_eq!(c.typed.dot_calls.len(), 4);
    // Trait method on the head type.
    ok("trait Named[a] { fn name(self: a) -> String }\nstruct P { x: Int }\nimpl Named[P] { fn name(p) { \"p\" } }\nfn f(p: P) -> String { p.name() }\n");
    // A closure field needs parentheses.
    let c = rejects(&format!("{}fn e(b: Bag) -> Int {{ b.f(1) }}\n", BAG), "E_FIELD_CALL");
    let d = diag(&c, "E_FIELD_CALL");
    assert!(d.hint.as_deref().is_some_and(|h| h.contains("(b.f)(...)")), "{:?}", d.hint);
    assert_eq!(d.repairs[0].replacement, "(b.f)");
    ok(&format!("{}fn e(b: Bag) -> Int {{ (b.f)(1) }}\n", BAG));
    rejects(&format!("{}fn g(b: Bag) -> Int {{ b.nope() }}\n", BAG), "E_NO_METHOD");
    rejects(&format!("{}fn h(b: Bag) -> Int {{ b.size(1) }}\n", BAG), "E_ARITY");
}

#[test]
fn dot_calls_run() {
    assert_eq!(output("fn main() -> Unit ! {Console} { println(show([1, 2].len())) }\n"), "2\n");
}

/// The declarations as one program in the order written, and reversed.
fn both_orders(decls: &[&str]) -> [String; 2] {
    let mut decls = decls.to_vec();
    let written = decls.join("\n");
    decls.reverse();
    [written, decls.join("\n")]
}

#[test]
fn a_bare_pipe_into_a_dot_call_is_checked_like_the_call_in_either_order() {
    // `x |> r.f` is `r.f(x)`, so both callers get the same error.
    let cases = [
        ("fn f(r: R, x: Int) -> Int = x + 1", "fn g(r: R) -> Int = \"no\" |> r.f", "fn g(r: R) -> Int = r.f(\"no\")", "E_TYPE_MISMATCH"),
        ("fn f(r: R, x: Int) -> Int = x + 1", "fn g(r: R) -> String = 1 |> r.f", "fn g(r: R) -> String = r.f(1)", "E_TYPE_MISMATCH"),
        ("fn f(r: R, x: Int) -> Int ! Console { println(\"f\"); x }", "fn g(r: R) -> Int = 1 |> r.f", "fn g(r: R) -> Int = r.f(1)", "E_UNHANDLED_EFFECT"),
        ("fn f(r: R, x: Int) -> Int { while x > 0 {}; x }", "total fn g(r: R) -> Int = 1 |> r.f", "total fn g(r: R) -> Int = r.f(1)", "E_DIVERGENCE"),
        ("fn f(r: R, x: Int, y: Int) -> Int = x + y", "fn g(r: R) -> Int = 1 |> r.f", "fn g(r: R) -> Int = r.f(1)", "E_ARITY"),
    ];
    for (f, pipe, call, code) in cases {
        for caller in [pipe, call] {
            for src in both_orders(&["struct R {}", f, caller]) {
                rejects(&src, code);
            }
        }
    }
    // Only a written argument list fills defaults: `1 |> r.f` passes `1` alone.
    let f = "fn f(r: R, x: Int, y: Int = 10) -> Int = x + y";
    for src in both_orders(&["struct R {}", f, "fn g(r: R) -> Int = 1 |> r.f"]) {
        rejects(&src, "E_ARITY");
    }
    for src in both_orders(&["struct R {}", f, "fn g(r: R) -> Int = 1 |> r.f()", "fn main() ! Console { println(show(g(R {}))) }"]) {
        assert_eq!(output(&src), "11\n");
    }
}

#[test]
fn a_bare_pipe_into_a_dot_call_runs_in_either_order() {
    let decls = [
        "struct R { by: Int }",
        "fn f(r: R, x: Int) -> Int = x + r.by",
        "fn each(r: R, xs: Array[Int]) -> Array[Int] ! Console { println(\"each\"); map(xs, fn(x) { x |> r.f }) }",
        "fn g(r: R) -> Array[Int] ! Console = [1, 2] |> r.each",
        "fn main() ! Console { println(show(g(R { by: 3 }))) }",
    ];
    for src in both_orders(&decls) {
        assert_eq!(output(&src), "each\n[4, 5]\n");
    }
}

#[test]
fn a_with_statement_on_a_piped_dot_call_may_omit_defaults_in_either_order() {
    // The call is complete before its result takes the continuation, so
    // `f` gets the default it omits.
    for call in ["1 |> r.f(20)", "20 |> r.f(1, _)"] {
        let g = format!("fn g(r: R) -> Int {{\n  with ({call})\n  3\n}}");
        let decls = [
            "struct R {}",
            "fn f(r: R, x: Int, y: Int, z: Int = 100) -> ((() -> Int) -> Int) = fn(k: () -> Int) { k() + x + y + z }",
            &g,
            "fn main() ! Console { println(show(g(R {}))) }",
        ];
        for src in both_orders(&decls) {
            assert_eq!(output(&src), "124\n");
        }
    }
    // Crossing control flow in the continuation lowers the same `with`.
    let decls = [
        "struct R {}",
        "fn f(r: R, x: Int, y: Int, z: Int = 100) -> ((() -> Int) -> Int) = fn(k: () -> Int) { k() + x + y + z }",
        "fn g(r: R) -> Int {\n  with (1 |> r.f(20))\n  return 3\n}",
        "fn main() ! Console { println(show(g(R {}))) }",
    ];
    for src in both_orders(&decls) {
        assert_eq!(output(&src), "3\n");
    }
}

#[test]
fn a_with_statement_on_a_piped_plain_call_may_omit_defaults_in_either_order() {
    for call in ["1 |> f(20)", "20 |> f(1, _)", "1 |> f(z: 100, y: 20)"] {
        let g = format!("fn g() -> Int {{\n  with ({call})\n  3\n}}");
        let decls = [
            "fn f(x: Int, y: Int, z: Int = 100) -> ((() -> Int) -> Int) = fn(k: () -> Int) { k() + x + y + z }",
            &g,
            "fn main() ! Console { println(show(g())) }",
        ];
        for src in both_orders(&decls) {
            assert_eq!(output(&src), "124\n");
        }
    }
}

// ---------------------------------------------------------------------------
// `var`, loops, places, early exit

#[test]
fn var_loops_and_places_check() {
    ok(r#"struct Pos { x: Int, y: Int }
struct Item { name: String, pos: Pos }
fn shift(q: Array[Item], i: Int, dx: Int) -> Array[Item] {
  var q2 = q;
  q2[i].pos.x += dx;
  q2
}
fn grid_set(g: Array[Array[Int]], i: Int, j: Int, v: Int) -> Array[Array[Int]] {
  var grid = g;
  grid[i][j] = v;
  grid
}
fn sum_loop(xs: Array[Int]) -> Int {
  var total = 0;
  for x in xs {
    if x < 0 { continue }
    if x > 100 { break }
    total += x % 10;
  }
  while total > 100 {
    total -= 100;
  }
  total
}
fn first_neg(xs: Array[Int]) -> Int {
  for x in xs {
    if x < 0 { return x }
  }
  0
}
fn bump(d: Dict[String, Int]) -> Dict[String, Int] {
  var m = d;
  m["a"] = 1;
  m
}
"#);
}

#[test]
fn var_rules() {
    rejects("fn f() -> Int { let x = 1; x = 2; x }\n", "E_IMMUTABLE_ASSIGN");
    rejects("fn f() -> Int { var x = 1; x = \"s\"; x }\n", "E_TYPE_MISMATCH");
    rejects("struct P { x: Int }\nfn f(p: P) -> P { var q = p; q.y = 1; q }\n", "E_RECORD_FIELD");
    // TT-2B: lambdas, local functions and handlers share an outer `var`
    // (a scoped `LocalState@t` handler installed at its declaration).
    assert_eq!(output("fn main() -> Unit ! {Console} { var t = 0; let g = fn(y: Int) { t = y; 1 }; let s = g(5) + t; println(show(s)) }\n"), "6\n");
    assert_eq!(output("fn main() -> Unit ! {Console} { var t = 1; fn g(y: Int) -> Int { t += y; t }; let a = g(2); let b = g(3); println(show((a, b, t))) }\n"), "(3, 6, 6)\n");
    assert_eq!(
        output("effect E { op() -> Unit, }\nfn main() -> Unit ! {Console} { var t = 0; handle { op(); op() } { op() => { t += 1; resume(()) }, }; println(show(t)) }\n"),
        "2\n"
    );
    ok("fn f() -> Int { var t = 0; let g = fn(y: Int) { t + y }; g(1) }\n");
    // ... but a closure using one can't outlive the `var`'s block.
    rejects("fn f() -> Int { var g = fn() { 0 }; { var n = 0; g = fn() { n += 1; n } }; g() }\n", "E_VAR_ESCAPE");
    rejects("fn f() -> () -> Int { var n = 0; fn() { n += 1; n } }\n", "E_UNHANDLED_EFFECT");
    // Handler state still travels with each continuation: a closure can't
    // assign it.
    rejects(
        &format!("{}fn f(b: () -> Unit ! {{Tick}}) -> Unit {{\n  handle b() state n = 0 {{\n    tick() => {{ let g = fn() {{ n += 1 }}; g(); resume(()) }},\n    get() => resume(n),\n    return(x) => x,\n  }}\n}}\n", TICK),
        "E_VAR_CAPTURE_MUT",
    );
    rejects("fn f() -> Int { var x = 1; x /= 2; x }\n", "E_INT_DIV");
}

#[test]
fn control_transfer_rules() {
    rejects("fn f() -> Int { break; 1 }\n", "E_BREAK_OUTSIDE_LOOP");
    rejects("fn f(xs: Array[Int]) -> Int { for x in xs { let g = fn() { continue }; }; 0 }\n", "E_BREAK_OUTSIDE_LOOP");
    rejects("effect E { op() -> Unit, }\nfn f(xs: Array[Int], b: () -> Unit ! {E}) -> Int { for x in xs { handle b() { op() => { break }, } }; 0 }\n", "E_CONTROL_BOUNDARY");
    rejects("effect E { op() -> Unit, }\nfn f(b: () -> Unit ! {E}) -> Int { handle b() { op() => { return 1 }, }; 0 }\n", "E_CONTROL_BOUNDARY");
    // `return` in a lambda returns from the lambda.
    ok("fn f() -> String { let g = fn(x: Int) { return x + 1 }; show(g(1) + 1) }\n");
    rejects("fn f() -> String { return 1 }\n", "E_TYPE_MISMATCH");
}

#[test]
fn loops_and_vars_run() {
    assert_eq!(output("fn main() -> Unit ! {Console} { var x = 1; x += 1; println(show(x)) }\n"), "2\n");
    assert_eq!(output("fn main() -> Unit ! {Console} { var s = 0; for x in [1, 2, 3] { s += x }; println(show(s)) }\n"), "6\n");
    assert_eq!(output("fn main() -> Unit ! {Console} { println(show((7 % 2, -7 % 2))) }\n"), "(1, 1)\n");
}

// ---------------------------------------------------------------------------
// Fable Twist B: `with` crossing

#[test]
fn with_crossing_records_vars_and_control_transfers() {
    // TT-2B: `total` crosses the continuation, so it is captured (a cell
    // with `LocalState@total`), and `twice` must let that effect through.
    let c = ok(r#"fn twice(k: () -> Int ! e) -> Int ! e { k() + k() }
fn crossing(xs: Array[Int]) -> Int {
  var total = 0;
  for x in xs {
    with twice;
    total += x;
    if x > 3 { break }
    x
  };
  total
}
"#);
    assert_eq!(c.typed.with_crossings.len(), 1);
    let w = c.typed.with_crossings.values().next().unwrap();
    assert_eq!(w.vars.len(), 1);
    assert!(c.resolved.captured_vars.contains(&w.vars[0]));
    assert!(w.breaks && !w.continues && !w.returns);
    // A closed pure continuation can't mutate an outer `var`, exactly as
    // `twice(fn() { total += x; x })` can't.
    rejects("fn twice(k: () -> Int) -> Int { k() + k() }\nfn f() -> Int {\n  var total = 0;\n  with twice;\n  total += 1;\n  total\n}\n", "E_UNHANDLED_EFFECT");
    // Nothing crosses: the pure fast path (no entry).
    let c = ok("fn twice(k: () -> Int) -> Int { k() + k() }\nfn f() -> Int {\n  with twice;\n  1\n}\n");
    assert!(c.typed.with_crossings.is_empty());
}

#[test]
fn with_binds_a_pattern() {
    ok("fn each(xs: Array[Int], k: (Int) -> Int) -> Int { k(xs[0]) }\nfn f(xs: Array[Int]) -> Int {\n  with x <- each(xs);\n  x + 1\n}\n");
    rejects("fn each(xs: Array[Int], k: (Int) -> Int) -> Int { k(xs[0]) }\nfn f(xs: Array[Int]) -> String {\n  with x <- each(xs);\n  x ++ \"\"\n}\n", "E_TYPE_MISMATCH");
}

// ---------------------------------------------------------------------------
// Fable Twist D: handler state as a clause-scoped `var`

fn prelude_state_handlers() -> usize {
    ok("fn z() -> Int { 0 }\n").typed.state_var_handlers.len()
}

const TICK: &str = "effect Tick {\n  tick() -> Unit,\n  get() -> Int,\n}\n";

#[test]
fn handler_state_is_a_clause_scoped_var() {
    let c = ok(&format!(
        "{}fn counter(f: () -> Unit ! {{Tick}}) -> (Unit, Int) {{\n  handle f() state n = 0 {{\n    tick() => {{ n += 1; resume(()) }},\n    get() => resume(n),\n    return(x) => (x, n),\n  }}\n}}\n",
        TICK
    ));
    // (The prelude's own stateful handlers count too.)
    assert_eq!(c.typed.state_var_handlers.len(), prelude_state_handlers() + 1);
    // Changing the state after `resume` could never be observed.
    rejects(
        &format!("{}fn f(b: () -> Unit ! {{Tick}}) -> Unit {{\n  handle b() state n = 0 {{\n    tick() => {{ resume(()); n += 1 }},\n    get() => resume(n),\n    return(x) => x,\n  }}\n}}\n", TICK),
        "E_STATE_AFTER_RESUME",
    );
    // Read-only in `return`.
    rejects(
        &format!("{}fn f(b: () -> Unit ! {{Tick}}) -> Int {{\n  handle b() state n = 0 {{\n    tick() => resume(()),\n    get() => resume(n),\n    return(x) => {{ n += 1; n }},\n  }}\n}}\n", TICK),
        "E_IMMUTABLE_ASSIGN",
    );
    // The v0.1 two-argument `resume(v, s)` is gone.
    rejects(
        &format!("{}fn f(b: () -> Unit ! {{Tick}}) -> Int {{\n  handle b() state n = 0 {{\n    tick() => resume((), n + 1),\n    get() => resume(n, n),\n    return(x) => n,\n  }}\n}}\n", TICK),
        "E_RESUME_STATE_ARG",
    );
}

#[test]
fn resume_unit_is_sugar_and_takes_only_the_result() {
    let c = ok(&format!(
        "{}fn counter(f: () -> Unit ! {{Tick}}) -> Int {{\n  handle f() state n = 0 {{\n    tick() => {{\n      n = n + 1\n      resume()\n    }}\n    get() => resume(n),\n    return(x) => n,\n  }}\n}}\n",
        TICK
    ));
    // (The prelude's own stateful handlers count too.)
    assert_eq!(c.typed.state_var_handlers.len(), prelude_state_handlers() + 1);
    // `resume()` is `resume(())`, so it only fits a Unit-returning operation.
    rejects(
        &format!("{}fn f(b: () -> Unit ! {{Tick}}) -> Int {{\n  handle b() state n = 0 {{\n    tick() => resume(),\n    get() => resume(),\n    return(x) => n,\n  }}\n}}\n", TICK),
        "E_TYPE_MISMATCH",
    );
}

#[test]
fn var_mode_handlers_lower_and_run() {
    // Assignment before `resume`, compound assignment, and per-branch
    // assignment in tail-position `if` all thread the state.
    let out = output(&format!(
        "{}fn counter(f: () -> Unit ! {{Tick}}) -> Int {{\n  handle f() state n = 0 {{\n    tick() => {{\n      if n < 2 {{\n        n += 1\n        resume()\n      }} else {{\n        n = n * 10\n        resume()\n      }}\n    }}\n    get() => resume(n * 100),\n    return(x) => n,\n  }}\n}}\nfn main() -> Unit ! {{Console}} {{\n  println(show(counter(fn() {{\n    tick()\n    tick()\n    let _ = get()\n    tick()\n  }})))\n}}\n",
        TICK
    ));
    assert_eq!(out, "20\n");
    // An assignment inside a branch whose value is used later (here the
    // statement `if`): the state is a mutable slot.
    let out = output(&format!(
        "{}fn counter(f: () -> Unit ! {{Tick}}) -> Int {{\n  handle f() state n = 0 {{\n    tick() => {{\n      if n < 2 {{ n = n + 1 }}\n      resume()\n    }}\n    get() => resume(n),\n    return(x) => n,\n  }}\n}}\nfn main() -> Unit ! {{Console}} {{ println(show(counter(fn() {{ tick(); tick(); tick() }}))) }}\n",
        TICK
    ));
    assert_eq!(out, "2\n");
}

// ---------------------------------------------------------------------------
// Typed errors: `Throw`, `?`, Fable Twist C

const PARSE: &str = "type Bad = Bad\nfn parse(s: String) -> Result[Int, IoError] { Ok(1) }\nfn parse_bad(s: String) -> Result[Int, Bad] { Ok(1) }\n";

#[test]
fn try_throws_the_error_type() {
    ok(&format!("{}fn load(s: String) -> Int ! {{Throw[IoError]}} {{ parse(s)? + 1 }}\n", PARSE));
    rejects(&format!("{}fn load(s: String) -> Int {{ parse(s)? + 1 }}\n", PARSE), "E_UNHANDLED_EFFECT");
    let c = rejects("fn f(o: Option[Int]) -> Int ! {Throw[Error]} { o? }\n", "E_TYPE_MISMATCH");
    assert!(diag(&c, "E_TYPE_MISMATCH").message.contains("Option"));
}

#[test]
fn twist_c_converts_to_the_declared_throw_error_through_to_error() {
    let c = ok(&format!("{}fn load(s: String) -> Int ! {{Throw[Error]}} {{\n  let n = parse(s)?;\n  n + 1\n}}\n", PARSE));
    assert_eq!(c.typed.throw_conversions.len(), 1);
    // No `ToError[Bad]`.
    rejects(&format!("{}fn load(s: String) -> Int ! {{Throw[Error]}} {{ parse_bad(s)? }}\n", PARSE), "E_NO_IMPL");
    // A user `ToError` impl makes it convertible.
    ok(&format!("{}impl ToError[Bad] {{ fn to_error(b) {{ error::new(\"bad\") }} }}\nfn load(s: String) -> Int ! {{Throw[Error]}} {{ parse_bad(s)? }}\n", PARSE));
    // `fs::read_text` throws `IoError`; a `Throw[Error]` row accepts it.
    let c = ok("fn rd(p: String) -> String ! {FS, Throw[Error]} { fs::read_text(p) }\n");
    assert_eq!(c.typed.throw_conversions.len(), 1);
    ok("fn rd(p: String) -> Result[String, IoError] ! {FS} { fs::try_read_text(p) }\n");
}

// ---------------------------------------------------------------------------
// Scoped capabilities

#[test]
fn read_dir_and_write_dir_are_scoped_capabilities() {
    // Opening can fail (`Throw[IoError]`); each operation returns a `Result`.
    ok("fn f() -> Result[String, IoError] ! {FS, Throw[IoError]} { fs::open_read_dir(\"data\", fn(dir) { dir.read_at(\"a.txt\") }) }\n");
    ok("fn f() -> Result[Array[String], IoError] ! {FS, Throw[IoError]} { fs::open_read_dir(\"data\", fn(dir) { dir.list_at(\".\") }) }\n");
    ok("fn f() -> Result[Unit, IoError] ! {FS, Throw[IoError]} { fs::open_write_dir(\"out\", fn(dir) { dir.write_at(\"a.txt\", \"hi\") }) }\n");
    // The `with` form binds the capability, not `Unit`.
    ok("fn f() -> Result[String, IoError] ! {FS, Throw[IoError]} {\n  with dir <- fs::open_read_dir(\"data\")\n  dir.read_at(\"a.txt\")\n}\n");
    rejects("fn f() -> Result[String, IoError] ! {FS} { fs::open_read_dir(\"data\", fn(dir) { dir.read_at(\"a.txt\") }) }\n", "E_UNHANDLED_EFFECT");
    // Opening a directory needs `FS`.
    rejects("fn f() -> Result[String, IoError] ! {Throw[IoError]} { fs::open_read_dir(\"data\", fn(dir) { dir.read_at(\"a.txt\") }) }\n", "E_UNHANDLED_EFFECT");
    // The capability can't escape the call that opened it.
    rejects("fn f() -> Unit ! {FS, Throw[IoError]} { let d = fs::open_read_dir(\"data\", fn(dir) { dir }); () }\n", "E_SKOLEM_ESCAPE");
    rejects("fn f() -> String ! {FS, Throw[IoError]} { fs::open_read_dir(\"data\", fn(dir) { dir.write_at(\"a\") }) }\n", "E_RECORD_FIELD");
    // It runs (the evaluator confines it to the opened directory; see
    // tests/v02a_eval_oracle.rs).
    let c = ok("fn main() -> Unit ! {FS} {\n  let _ = attempt(fn() { fs::open_write_dir(\"out\", fn(dir) { dir.write_at(\"a.txt\", \"hi\") }) })\n}\n");
    lower::lower_program(&c).expect("lowers");
}

// ---------------------------------------------------------------------------
// Traits: default methods, supertraits, associated types, coherence

const CONTAINER: &str = r#"struct Bag { items: Array[Int] }
trait Container[c] {
  type Elem
  fn size(self: c) -> Int
  fn first(self: c) -> Elem
  fn is_empty(self: c) -> Bool { size(self) == 0 }
}
impl Container[Bag] {
  type Elem = Int;
  fn size(b) { len(b.items) }
  fn first(b) { b.items[0] }
}
"#;

#[test]
fn default_methods_associated_types_and_projections() {
    ok(&format!(
        "{}fn a(b: Bag) -> Int {{ first(b) + size(b) }}\nfn e(b: Bag) -> Bool {{ is_empty(b) }}\nfn gen_first(c: c) -> c::Elem where Container[c] {{ first(c) }}\nfn g(b: Bag) -> Int {{ gen_first(b) }}\n",
        CONTAINER
    ));
    rejects(&format!("{}fn a(b: Bag) -> String {{ first(b) }}\n", CONTAINER), "E_TYPE_MISMATCH");
    // A default body is checked once, generically.
    rejects(&CONTAINER.replace("size(self) == 0", "size(self) + 1"), "E_TYPE_MISMATCH");
    rejects(&CONTAINER.replace("  type Elem = Int;\n", ""), "E_MISSING_ASSOC_TYPE");
    rejects(&CONTAINER.replace("  type Elem = Int;\n", "  type Elem = Int;\n  type Other = Int;\n"), "E_UNKNOWN_ASSOC_TYPE");
    rejects(&CONTAINER.replace("  fn first(b) { b.items[0] }\n", ""), "E_MISSING_METHOD");
    // A projection on a type parameter is abstract.
    rejects(&format!("{}fn h(c: c) -> Int where Container[c] {{ first(c) }}\n", CONTAINER), "E_TYPE_MISMATCH");
    // The default body runs at the impl's type.
    assert_eq!(output(&format!("{}fn main() -> Unit ! {{Console}} {{ println(show((is_empty(Bag([1])), is_empty(Bag([]))))) }}\n", CONTAINER)), "(false, true)\n");
}

#[test]
fn unknown_qualified_type_paths_are_errors_and_forward_projections_resolve() {
    // Unresolved lowercase-qualified type paths must never degrade to a silent Ty::Error wildcard.
    rejects("fn cast(x: a) -> b {\n  let y: z::W = x;\n  y\n}\n", "E_UNKNOWN_TYPE");
    rejects("fn f(x: z::W) -> Int { 1 }\n", "E_UNKNOWN_TYPE");
    rejects("fn f(x: z::Item) -> Int { 1 }\n", "E_UNKNOWN_TYPE");
    rejects("type Bad = Bad(z::W)\n", "E_UNKNOWN_TYPE");
    rejects("alias Bad = z::W\n", "E_UNKNOWN_TYPE");
    // A value's name is not a type: the hint names its type with a type
    // variable, which checks.
    let bag = "trait Bag[c] {\n  type Elt\n  fn take(x: c) -> Elt\n}\n";
    let c = rejects(&format!("{bag}fn inferred_use(x) -> x::Elt {{\n  take(x)\n}}\n"), "E_UNKNOWN_TYPE");
    assert!(diag(&c, "E_UNKNOWN_TYPE").hint.as_deref().is_some_and(|h| h.contains("(`x: t`) and write `t::Elt`, with `where Bag[t]`")), "{}", c.render());
    ok(&format!("{bag}fn inferred_use(x: t) -> t::Elt where Bag[t] {{\n  take(x)\n}}\n"));
    // Other silent Ty::Error sites in declarations: undeclared var in impl assoc type,
    // unknown/undeclared types in row aliases.
    rejects(
        "trait Coll[a] { type Item\n fn head(c: a) -> Item }\ntype Bag = Bag(Int)\nimpl Coll[Bag] { type Item = z\n fn head(c) { 1 } }\n",
        "E_UNKNOWN_TYPE",
    );
    rejects("alias Bad = { Throw[DoesNotExist] }\nfn f() -> Int ! {Bad} { throw(1) }\n", "E_UNKNOWN_TYPE");
    rejects("alias Bad = { Throw[z] }\nfn f() -> Int ! {Bad} { throw(1) }\n", "E_UNKNOWN_TYPE");
    // Unresolved lowercase-qualified type inside a row alias (used and unused).
    rejects("alias Bad = { Throw[z::W] }\nfn f() -> Int ! {Bad} { throw(1) }\n", "E_UNKNOWN_TYPE");
    rejects("alias UnusedBad = { Throw[z::W] }\n", "E_UNKNOWN_TYPE");

    // Legitimate forward projection where `c::Item` appears before `c: c` in a signature
    // (including when `Coll::Item` shares the name `Item` with prelude `Iterator::Item`).
    let coll = "trait Coll[a] {\n  type Item\n  fn head(c: a) -> Item\n}\ntype Bag = Bag(Int)\nimpl Coll[Bag] {\n  type Item = Int\n  fn head(c) { match c { Bag(n) => n } }\n}\n";
    let fwd = format!(
        "{coll}fn fwd(x: c::Item, c: c) -> c::Item where Coll[c] {{\n  let _ = head(c);\n  x\n}}\nfn fwd_head(x: c::Item, c: c) -> c::Item where Coll[c] {{\n  let _ = x;\n  head(c)\n}}\n"
    );
    let mut good = ok(&format!("{fwd}fn g() -> Int {{ fwd(10, Bag(42)) + fwd_head(1, Bag(2)) }}\n"));
    assert!(good.typed.first_error_type(&good.resolved).is_none());
    good.typed.expr_types.insert(ker::ast::NodeId(999_999), ker::types::Ty::Error);
    assert!(good.typed.first_error_type(&good.resolved).is_some());
    assert_eq!(
        output(&format!("{fwd}fn main() -> Unit ! {{Console}} {{ println(show((fwd(10, Bag(42)), fwd_head(1, Bag(2))))) }}\n")),
        "(10, 2)\n"
    );
    rejects(&format!("{fwd}fn bad() -> Int {{ fwd(\"NOT_AN_INT\", Bag(42)) }}\n"), "E_TYPE_MISMATCH");
}

#[test]
fn associated_type_equality_bounds() {
    let sum = "fn total(c: c) -> Int where Iterable[c, Item = Int] {\n  var t = 0;\n  for x in c { t += x; }\n  t\n}\n";
    ok(&format!("{}fn a() -> Int {{ total([1, 2, 3]) }}\nfn b(l: List[Int]) -> Int {{ total(l) }}\n", "use std::list::{List}\n".to_string() + sum));
    rejects(&format!("{}fn a() -> Int {{ total([\"x\"]) }}\n", sum), "E_TYPE_MISMATCH");
    rejects("fn f(c: c) -> Int where Iterable[c, Nope = Int] { 0 }\n", "E_UNKNOWN_ASSOC_TYPE");
}

#[test]
fn generalization_keeps_predicates_of_unannotated_and_partly_annotated_fns() {
    // An unannotated wrapper around `par_map` must keep `Send` predicates.
    let par_cont = "effect Yield { ctl yield(x: Int) -> Int }\n\
fn run_par(xs, f) { par_map(xs, f) }\n\
fn main() -> Unit ! {Console} {\n\
  let res = handle { yield(1) } {\n\
    yield(x) => {\n\
      let k = resume;\n\
      let _ = run_par([k], fn(c) { 7 });\n\
      resume(x)\n\
    },\n\
  };\n\
  println(show(res))\n\
}\n";
    rejects(par_cont, "E_NOT_SEND");

    // Captured continuation through unannotated wrapper.
    let par_capture = "effect Yield { ctl yield(x: Int) -> Int }\n\
fn run_par(xs, f) { par_map(xs, f) }\n\
fn main() -> Unit ! {Console} {\n\
  let res = handle { yield(1) } {\n\
    yield(x) => {\n\
      let k = resume;\n\
      let _ = run_par([1], fn(_) { k(1) });\n\
      resume(x)\n\
    },\n\
  };\n\
  println(show(res))\n\
}\n";
    rejects(par_capture, "E_NOT_SEND");

    // Local unannotated wrapper must also preserve `Send`.
    let local_par_cont = "effect Yield { ctl yield(x: Int) -> Int }\n\
fn main() -> Unit ! {Console} {\n\
  fn run_par(xs, f) { par_map(xs, f) }\n\
  let res = handle { yield(1) } {\n\
    yield(x) => {\n\
      let k = resume;\n\
      let _ = run_par([k], fn(c) { 7 });\n\
      resume(x)\n\
    },\n\
  };\n\
  println(show(res))\n\
}\n";
    rejects(local_par_cont, "E_NOT_SEND");

    // A `Send` the impl a default selects asks for is the scheme's too.
    let late_send = "effect Ask { multi ask() -> Int }\ntrait Go[a] { fn go(x: a) -> Int }\nstruct Col[k, v] { key: k, vals: Array[v] }\n\
impl Go[Col[k, Int]] where Send[k] { fn go(c) { len(par_map([1, 2], fn(i: Int) { c.key })) } }\nimpl Go[Col[k, Float]] where Send[k] { fn go(c) { 0 } }\n\
fn describe(key, vals) {\n  var total = None\n  for v in vals { total = match total { None => Some(v), Some(t) => Some(t + v) } }\n  go(Col { key: key, vals: vals })\n}\nfn empty(key) { describe(key, []) }\n";
    rejects(&format!("{late_send}fn main() ! Console {{ println(show(handle ask() {{ ask() => {{ let k = resume\n empty(k) }} }})) }}\n"), "E_NOT_SEND");
    assert_eq!(output(&format!("{late_send}fn main() ! Console {{ println(show(empty(3))) }}\n")), "2\n");

    // Valid unannotated `par_map` wrapper still works.
    assert_eq!(
        output("fn run_par(xs, f) { par_map(xs, f) }\nfn main() -> Unit ! {Console} { println(show(run_par([1, 2], fn(x) { x * 2 }))) }\n"),
        "[2, 4]\n"
    );

    // Unannotated `Data` wrapper and rigid `Data` check.
    let data_base = "fn needs_data(x: a) -> Int where Data[a] { 1 }\nfn wrap_data(x) { needs_data(x) }\n";
    rejects(&format!("{data_base}fn bad() -> Int {{ wrap_data(fn() {{ 42 }}) }}\n"), "E_NOT_DATA");
    ok(&format!("{data_base}fn good() -> Int {{ wrap_data(42) }}\n"));
    rejects("fn needs_data(x: a) -> Int where Data[a] { 1 }\nfn bad(x: a) -> Int { needs_data(x) }\n", "E_NOT_DATA");
    ok("fn needs_data(x: a) -> Int where Data[a] { 1 }\nfn good(x: a) -> Int where Data[a] { needs_data(x) }\n");

    // Partially annotated `where Send[a]` / `OneShot[e]` / `ThreadSafe[e]`.
    let partial_send = "effect LocalEff { ask() -> Int }\nfn needs_send(x: a) -> Int where Send[a] { 1 }\nfn wrap_send(x: a) where Send[a] { needs_send(x) }\n";
    rejects(&format!("{partial_send}fn bad() -> Int {{ wrap_send(fn() {{ ask() }}) }}\n"), "E_NOT_SEND");
    ok(&format!("{partial_send}fn good() -> Int {{ wrap_send(fn() {{ 42 }}) }}\n"));

    let partial_oneshot = "effect Flip { multi flip() -> Bool }\neffect Ask { ask() -> Int }\nfn wrap_os(f: () -> Int ! e) where OneShot[e] { f() }\n";
    rejects(&format!("{partial_oneshot}fn bad() -> Int ! {{Flip}} {{ wrap_os(fn() {{ let _ = flip(); 1 }}) }}\n"), "E_NOT_ONESHOT");
    ok(&format!("{partial_oneshot}fn good() -> Int ! {{Ask}} {{ wrap_os(fn() {{ ask() }}) }}\n"));

    let partial_ts = "effect LocalEff { ask() -> Int }\nfn wrap_ts(f: () -> Int ! e) where ThreadSafe[e] { f() }\n";
    rejects(&format!("{partial_ts}fn bad() -> Int ! {{LocalEff}} {{ wrap_ts(fn() {{ ask() }}) }}\n"), "E_NOT_THREADSAFE");
    ok(&format!("{partial_ts}fn good() -> Int ! {{Console}} {{ wrap_ts(fn() {{ println(\"ok\"); 1 }}) }}\n"));

    // Partially annotated function with `where Coll[a, Item = String]`.
    let coll = "trait Coll[a] {\n  type Item\n  fn head(c: a) -> Item\n}\ntype Bag = Bag(Int)\nimpl Coll[Bag] {\n  type Item = Int\n  fn head(c) { match c { Bag(n) => n } }\n}\ntype StrBag = StrBag(String)\nimpl Coll[StrBag] {\n  type Item = String\n  fn head(c) { match c { StrBag(s) => s } }\n}\nfn expect_str(c: a) where Coll[a, Item = String] {\n  let s: String = head(c);\n  len(s)\n}\n";
    rejects(&format!("{coll}fn bad() -> Int {{ expect_str(Bag(42)) }}\n"), "E_TYPE_MISMATCH");
    assert_eq!(
        output(&format!("{coll}fn main() -> Unit ! {{Console}} {{ println(show(expect_str(StrBag(\"hi\")))) }}\n")),
        "2\n"
    );

    // Unannotated function returning an associated type must keep `AssocEq`.
    let unann_assoc = "trait Coll[a] {\n  type Item\n  fn head(c: a) -> Item\n}\ntype Bag = Bag(Int)\nimpl Coll[Bag] {\n  type Item = Int\n  fn head(c) { match c { Bag(n) => n } }\n}\nfn get_head(c) { head(c) }\n";
    rejects(&format!("{unann_assoc}fn bad() -> String {{ get_head(Bag(42)) }}\n"), "E_TYPE_MISMATCH");
    assert_eq!(
        output(&format!("{unann_assoc}fn main() -> Unit ! {{Console}} {{ println(show(get_head(Bag(42)) + 1)) }}\n")),
        "43\n"
    );
}

#[test]
fn impl_matching_ignores_row_order_in_repeated_parameters() {
    // Reordered record rows in a repeated impl type parameter `(a, a)`.
    let rec_src = "trait SamePair[a] { fn sp(x: a) -> Int }\n\
impl SamePair[(a, a)] { fn sp(x) { 42 } }\n\
fn main() -> Unit ! {Console} {\n\
  let r1 = { x: 1, y: 2 };\n\
  let r2 = { y: 3, x: 4 };\n\
  let n: Int = sp((r1, r2));\n\
  println(show(n + 1))\n\
}\n";
    assert_eq!(output(rec_src), "43\n");

    // Reordered effect rows in a repeated impl type parameter `(a, a)`.
    let eff_src = "effect E1 { e1() -> Int }\n\
effect E2 { e2() -> Int }\n\
trait SamePair[a] { fn sp(x: a) -> Int }\n\
impl SamePair[(a, a)] { fn sp(x) { 42 } }\n\
fn main() -> Unit ! {Console} {\n\
  let f1: () -> Int ! {E1, E2} = fn() { e1() + e2() };\n\
  let f2: () -> Int ! {E2, E1} = fn() { e2() + e1() };\n\
  let n: Int = sp((f1, f2));\n\
  println(show(n + 1))\n\
}\n";
    assert_eq!(output(eff_src), "43\n");

    // Nested reordered record rows inside an array.
    let nested_src = "trait SamePair[a] { fn sp(x: a) -> Int }\n\
impl SamePair[(a, a)] { fn sp(x) { 42 } }\n\
fn main() -> Unit ! {Console} {\n\
  let a1 = [{ x: 1, y: 2 }];\n\
  let a2 = [{ y: 3, x: 4 }];\n\
  let n: Int = sp((a1, a2));\n\
  println(show(n + 1))\n\
}\n";
    assert_eq!(output(nested_src), "43\n");
}

#[test]
fn impls_that_differ_only_in_effects_overlap() {
    let src = "effect E1 { e1() -> Int }\n\
effect E2 { e2() -> Int }\n\
trait Tag[a] { fn tag(x: a) -> Int }\n\
impl Tag[() -> Int ! {E1}] {\n\
  fn tag(f) { handle f() { e1() => resume(100), } }\n\
}\n\
impl Tag[() -> Int ! {E2}] {\n\
  fn tag(f) { handle f() { e2() => resume(200), } }\n\
}\n\
fn run_tag(x: a) -> Int where Tag[a] { tag(x) }\n\
fn main() -> Unit ! {Console} {\n\
  let f1: () -> Int ! {E1} = fn() { e1() };\n\
  let f2: () -> Int ! {E2} = fn() { e2() };\n\
  println(show((tag(f2), run_tag(f1), run_tag(f2))))\n\
}\n";
    let c = check(src);
    assert!(codes(&c).contains(&"E_COHERENCE".to_string()), "{}", c.render());
    // Also when the effects sit inside a type argument.
    let boxed = "struct Box[a] { v: a }\n\
impl Eq[Box[() -> Int ! {}]] { fn eq(x: Box[() -> Int ! {}], y: Box[() -> Int ! {}]) -> Bool { (x.v)() == (y.v)() } }\n\
impl Eq[Box[() -> Int ! Console]] { fn eq(x: Box[() -> Int ! Console], y: Box[() -> Int ! Console]) -> Bool { false } }\n";
    let r = rejects(boxed, "E_COHERENCE").render();
    assert!(r.contains("overlap") && r.contains("differ only in effects"), "{r}");
}

#[test]
fn an_impl_is_chosen_from_a_type_only_when_one_head_fits() {
    let impls = ["impl T[Box[Int]] { fn t(self) = \"int\" }\n", "impl T[Box[String]] { fn t(self) = \"str\" }\n"];
    let head = "trait T[a] { fn t(self: a) -> String }\ntype Box[a] = B(Array[a])\n";
    for (x, y) in [(0, 1), (1, 0)] {
        let defs = format!("{}{}{}", head, impls[x], impls[y]);
        // Nothing says which impl: ambiguous in either order, never the
        // first one declared.
        let c = rejects(&format!("{}fn main() ! Console {{ let b = B([]); println(b.t()) }}\n", defs), "E_AMBIGUOUS_IMPL");
        assert!(c.render().contains("for example `: Box["), "{}", c.render());
        // A later annotation or use settles it.
        assert_eq!(output(&format!("{}fn main() ! Console {{\n  let b = B([])\n  println(b.t())\n  let c: Box[String] = b\n  ()\n}}\n", defs)), "str\n");
        // An unannotated function keeps the choice open for its callers.
        assert_eq!(output(&format!("{}fn f(xs) {{ B(xs).t() }}\nfn main() ! Console {{ println(f([\"x\"])); println(f([1])) }}\n", defs)), "str\nint\n");
    }
    // One head that fits is taken, so later code may rely on it.
    let one = format!("{}{}fn main() ! Console {{ let b = B([]); println(b.t()) }}\n", head, impls[1]);
    assert_eq!(output(&one), "str\n");
    // The impl a default selects is chosen before the scheme is built, so
    // its bounds on the function's own types are the scheme's, checked at
    // each use: on a type parameter, or on the rest of a record.
    let late = "trait Name[a] { fn name(x: a) -> String }\nimpl Name[Int] { fn name(x) { \"int\" } }\ntrait Table[a] { fn table(x: a) -> String }\nstruct Col[k, v] { key: k, vals: Array[v] }\n\
impl Table[Col[k, Int]] where Name[k] { fn table(c) { name(c.key) ++ \" ints\" } }\nimpl Table[Col[k, Float]] where Name[k] { fn table(c) { name(c.key) ++ \" floats\" } }\n\
fn describe(key, vals) {\n  var total = None\n  for v in vals { total = match total { None => Some(v), Some(t) => Some(t + v) } }\n  table(Col { key: key, vals: vals })\n}\nfn empty(key) { describe(key, []) }\n";
    assert_eq!(output(&format!("{late}fn main() ! Console {{ println(describe(1, [1.5])); println(empty(2)) }}\n")), "int floats\nint ints\n");
    let c = rejects(&format!("{late}fn main() ! Console {{ println(empty(2)); println(empty(\"k\")) }}\n"), "E_NO_IMPL");
    assert!(diag(&c, "E_NO_IMPL").message.contains("`empty` needs `Name[String]`"), "{}", c.render());
    let record = late.replace("Name[k]", "Show[k]").replace("name(c.key)", "show(c.key)").replace("fn empty(key) {", "fn empty(key) { let n = key.x + 1;");
    assert_eq!(output(&format!("{record}fn main() ! Console {{ println(empty({{ x: 1, y: \"a\" }})) }}\n")), "{x: 1, y: \"a\"} ints\n");
    rejects(&format!("{record}fn main() ! Console {{ println(empty({{ x: 2, f: fn(i: Int) {{ i }} }})) }}\n"), "E_NO_IMPL");
}

#[test]
fn a_type_nothing_fixes_in_a_recursive_group_is_settled_as_outside_it() {
    // `f` fixes nothing about the elements of the `[]` it passes to `g` in
    // their recursive group: that type is `f`'s unknown, and `g`'s `Add`
    // bound defaults it to `Int`, as it would outside a group.
    let g = "fn g(n, x) { if n <= 0 { if len(x) > 0 { show(len([x[0] + x[0]])) } else { \"e\" } } else { f(n - 1) } }\n";
    assert_eq!(output(&format!("fn f(n) {{ if n <= 0 {{ \"\" }} else {{ g(n - 1, []) }} }}\n{g}fn main() ! Console {{ println(f(3)); println(g(0, [1.5])) }}\n")), "e\n1\n");
    // A caller that fixes the type is checked at it.
    assert_eq!(output(&format!("fn f(n) {{ if n <= 0 {{ \"\" }} else {{ g(n - 1, [2]) }} }}\n{g}fn main() ! Console {{ println(f(3)) }}\n")), "1\n");
    // What `f` asks of its unknown is not `g`'s bound: `g` takes elements
    // that can't be shown.
    let shown = "fn f(n) { if n <= 0 { \"\" } else { let b = []; show(b) ++ g(n - 1, b) } }\nfn g(n, y) { if n <= 0 { show(len(y)) } else { f(n - 1) } }\n";
    assert_eq!(output(&format!("{shown}fn main() ! Console {{ println(f(2)); println(g(0, [fn(x: Int) {{ x }}])) }}\n")), "[]\n1\n");
    // A goal on unknowns that several impls fit is ambiguous: `f`'s own,
    // or one its call asks for `g`.
    let defs = "trait T[a] { fn t(self: a) -> String }\ntype PP[a, b] = PP(a, b)\nimpl T[PP[Int, Array[b]]] { fn t(self) { \"int\" } }\nimpl T[PP[String, Array[b]]] { fn t(self) { \"string\" } }\n";
    for f in [
        "fn f(n, x) { if n <= 0 { \"done\" } else { let b = []; let r = PP(x, b).t(); r ++ g(n - 1, x, b) } }\nfn g(n, x, y) { if n <= 0 { show(len(y)) } else { f(n - 1, x) } }\n",
        "fn f(n, x) { if n <= 0 { \"done\" } else { g(n - 1, x, []) } }\nfn g(n, x, y) { if n <= 0 { PP(x, y).t() } else { f(n - 1, x) } }\n",
    ] {
        let c = rejects(&format!("{defs}{f}fn main() ! Console {{ println(f(1, 1)); println(f(1, true)) }}\n"), "E_AMBIGUOUS_IMPL");
        assert!(diag(&c, "E_AMBIGUOUS_IMPL").message.contains("I can't tell which impl of `T` applies to `PP[a, Array["), "{}", c.render());
    }
    // What a default in the group selects is owed by the group's callers.
    let late = "trait T[a] { fn t(self: a) -> String }\ntype PP[a, b] = PP(a, b)\nimpl T[PP[a, Array[Int]]] where Show[a] { fn t(self) { match self { PP(a, _) => show(a) } } }\nimpl T[PP[a, Array[String]]] { fn t(self) { \"s\" } }\n\
fn f(n, x) { if n <= 0 { \"done\" } else { g(n - 1, x, []) } }\nfn g(n, x, y) { if n <= 0 { let k = if len(y) > 0 { len([y[0] + y[0]]) } else { 0 }; PP(x, y).t() ++ show(k) } else { f(n - 1, x) } }\n";
    assert_eq!(output(&format!("{late}fn main() ! Console {{ println(f(1, 1)); println(g(0, true, [2])) }}\n")), "10\ntrue1\n");
    let c = rejects(&format!("{late}fn main() ! Console {{ println(f(1, fn(x: Int) {{ x }})) }}\n"), "E_NO_IMPL");
    assert!(diag(&c, "E_NO_IMPL").message.contains("can't be shown as text"), "{}", c.render());
    // A caller's unknown takes its default from everything asked of it,
    // its own goals and its callee's bounds, in any order: here `Int`.
    let owed = "fn f(n) { if n <= 0 { \"\" } else { let b = []; show(b) ++ g(n - 1, b) } }\nfn g(n, x) { if n <= 0 { if len(x) > 0 { show(len([x[0] + x[0]])) } else { \"e\" } } else { f(n - 1) } }\n";
    assert_eq!(output(&format!("{owed}fn main() ! Console {{ println(f(1)); println(f(3)) }}\n")), "[]e\n[][]e\n");
    // An unknown takes its default from everything asked of it, in any
    // order: `Add` gives `Int` beside `Show`, `Div` gives `Float` beside `Add`.
    // `name` fixes no type itself; it prints the one chosen.
    let named = "trait Name[a] { fn name(xs: Array[a]) -> String }\nimpl Name[Int] { fn name(xs) { \"Int\" } }\nimpl Name[Float] { fn name(xs) { \"Float\" } }\n";
    for (body, chosen) in [("println(show(b)); if len(b) > 0 { println(show(b[0] + b[0])) }", "Int"), ("if len(b) > 0 { println(show(b[0] / b[0] + b[0])) }; println(show(b))", "Float")] {
        assert_eq!(output(&format!("{named}fn main() ! Console {{ let b = []; {body}; println(name(b)) }}\n")), format!("[]\n{chosen}\n"));
    }
    let arrays = "trait T[a] { fn t(self: a) -> String }\ntype PP[a, b] = PP(a, b)\nimpl T[PP[Array[Int], Array[Int]]] { fn t(self) { \"int\" } }\nimpl T[PP[Array[String], Array[String]]] { fn t(self) { \"string\" } }\n";
    let both = "fn f(n) { if n <= 0 { \"done\" } else { let a = []; let b = []; let r = PP(a, b).t(); g(n - 1, a) ++ h(n - 1, b) ++ r } }\nfn g(n, x) { if n <= 0 { show(len(x)) } else { f(n - 1) } }\nfn h(n, x) { if n <= 0 { show(len(x)) } else { f(n - 1) } }\n";
    rejects(&format!("{arrays}{both}fn main() ! Console {{ println(f(3)) }}\n"), "E_AMBIGUOUS_IMPL");
}

#[test]
fn supertraits_need_their_impls_and_are_given() {
    let base = "trait Named[a] { fn name(self: a) -> String }\ntrait Greeter[a] : Named[a] { fn greet(self: a) -> String }\nstruct P { x: Int }\n";
    rejects(&format!("{}impl Greeter[P] {{ fn greet(p) {{ \"hi\" }} }}\n", base), "E_MISSING_SUPERTRAIT_IMPL");
    // `where Greeter[a]` also gives `Named[a]`.
    ok(&format!("{}impl Named[P] {{ fn name(p) {{ \"p\" }} }}\nimpl Greeter[P] {{ fn greet(p) {{ \"hi \" ++ name(p) }} }}\nfn f(x: a) -> String where Greeter[a] {{ name(x) ++ greet(x) }}\n", base));
    rejects("trait T[a] : Nope[a] { fn t(self: a) -> Int }\n", "E_UNKNOWN_TRAIT");
}

#[test]
fn supertrait_impls_must_hold_for_every_instantiation() {
    let defs = "type Box[a] = Box(a)\n\
trait Super[a] { fn s(x: a) -> Int }\n\
trait Sub[a] : Super[a] { fn sub(x: a) -> Int }\n";

    // 1. Narrower supertrait impl (`Super[Box[Int]]`) does not justify `Sub[Box[a]]`.
    rejects(
        &format!("{defs}impl Super[Box[Int]] {{ fn s(x) {{ 10 }} }}\nimpl Sub[Box[a]] {{ fn sub(x) {{ 20 }} }}\n"),
        "E_MISSING_SUPERTRAIT_IMPL",
    );

    // 2. Conditionally bounded supertrait impl (`Super[Box[a]] where Super[a]`)
    //    does not justify unbounded `Sub[Box[a]]`.
    rejects(
        &format!("{defs}impl Super[Box[a]] where Super[a] {{ fn s(x) {{ 10 }} }}\nimpl Sub[Box[a]] {{ fn sub(x) {{ 20 }} }}\n"),
        "E_MISSING_SUPERTRAIT_IMPL",
    );
    // ...but bounded `Sub[Box[a]] where Super[a]` (or `where Sub[a]`) is valid.
    ok(&format!("{defs}impl Super[Box[a]] where Super[a] {{ fn s(x) {{ 10 }} }}\nimpl Sub[Box[a]] where Super[a] {{ fn sub(x) {{ 20 }} }}\n"));
    ok(&format!("{defs}impl Super[Box[a]] where Super[a] {{ fn s(x) {{ 10 }} }}\nimpl Sub[Box[a]] where Sub[a] {{ fn sub(x) {{ 20 }} }}\n"));

    // 3. Structural supertrait (`Eq`) must actually hold for the impl head type.
    rejects(
        "type FnBox = FnBox(() -> Int)\ntrait MyOrd[a] : Eq[a] { fn my_ord(x: a) -> Int }\nimpl MyOrd[FnBox] { fn my_ord(x) { 0 } }\n",
        "E_MISSING_SUPERTRAIT_IMPL",
    );
    // With an explicit `impl Eq[FnBox]`, `impl MyOrd[FnBox]` is allowed.
    ok("type FnBox = FnBox(() -> Int)\ntrait MyOrd[a] : Eq[a] { fn my_ord(x: a) -> Int }\nimpl Eq[FnBox] { fn eq(x, y) { true } }\nimpl MyOrd[FnBox] { fn my_ord(x) { 0 } }\n");

    // 4. Generic type with structural supertrait needs `where Eq[a]`.
    rejects(
        "type Box[a] = Box(a)\ntrait MyOrd[a] : Eq[a] { fn my_ord(x: a) -> Int }\nimpl MyOrd[Box[a]] { fn my_ord(x) { 0 } }\n",
        "E_MISSING_SUPERTRAIT_IMPL",
    );
    ok("type Box[a] = Box(a)\ntrait MyOrd[a] : Eq[a] { fn my_ord(x: a) -> Int }\nimpl MyOrd[Box[a]] where Eq[a] { fn my_ord(x) { 0 } }\n");

    // 5. External opaque type without `Eq` cannot satisfy `Eq` supertrait.
    let c = modules(
        "use secret\ntrait MyOrd[a] : Eq[a] { fn my_ord(x: a) -> Int }\nimpl MyOrd[secret::Secret] { fn my_ord(x) { 0 } }\n",
        &[("secret.ker", "pub opaque struct Secret { pin: Int }\n")],
    );
    assert!(codes(&c).contains(&"E_MISSING_SUPERTRAIT_IMPL".to_string()), "{}", c.render());

    // 6. Repeated type parameter in supertrait (`(a, a)`) does not cover `(a, b)`.
    rejects(
        "trait Super[a] { fn s(x: a) -> Int }\ntrait Sub[a] : Super[a] { fn sub(x: a) -> Int }\nimpl Super[(a, a)] { fn s(x) { 1 } }\nimpl Sub[(a, b)] { fn sub(x) { 2 } }\n",
        "E_MISSING_SUPERTRAIT_IMPL",
    );
    ok("trait Super[a] { fn s(x: a) -> Int }\ntrait Sub[a] : Super[a] { fn sub(x: a) -> Int }\nimpl Super[(a, b)] { fn s(x) { 1 } }\nimpl Sub[(a, a)] { fn sub(x) { 2 } }\n");
}

#[test]
fn an_open_record_tail_needs_a_bound_for_structural_traits() {
    // Annotated open record tails may contain functions or opaque values, so
    // they need a bound on the rest of the record, and the error says which.
    for (name, body, tr) in [
        ("eq_rec", "a == b", "Eq"),
        ("lt_rec", "a < b", "Ord"),
        ("cmp_rec", "cmp(a, b) == Less", "Ord"),
        ("show_rec", "show(a) == \"\"", "Show"),
        ("disp_rec", "\"{a}\" == \"\"", "Display"),
    ] {
        let src = format!("fn {name}(a: {{ x: Int | r }}, b: {{ x: Int | r }}) -> Bool {{ {body} }}\n");
        let c = rejects(&src, "E_MISSING_BOUND");
        let d = diag(&c, "E_MISSING_BOUND");
        assert_eq!(d.hint.as_deref(), Some(format!("Add `where {tr}[r]` to the function signature.").as_str()), "{}", c.render());
        // With the bound it checks, and the caller must supply comparable fields.
        let bounded = format!("fn {name}(a: {{ x: Int | r }}, b: {{ x: Int | r }}) -> Bool where {tr}[r] {{ {body} }}\n");
        ok(&bounded);
        let call = format!("{bounded}fn main() -> Bool {{ let v = {{ x: 1, f: fn() {{ 1 }} }}; {name}(v, v) }}\n");
        rejects(&call, "E_NO_IMPL");
    }
    assert_eq!(
        output("fn same(a: { x: Int | r }, b: { x: Int | r }) -> Bool where Eq[r] { a == b }\nfn main() ! Console { println(show((same({ x: 1, y: \"a\" }, { x: 1, y: \"a\" }), same({ x: 1, y: \"a\" }, { x: 1, y: \"b\" })))) }\n"),
        "(true, false)\n"
    );
    // `Send` and `Data` on the rest of a record work the same way.
    let needs = "fn needs_send(x: a) -> Int where Send[a] { 1 }\nfn needs_data(x: a) -> Int where Data[a] { 2 }\n";
    rejects(&format!("{needs}fn f(a: {{ x: Int | r }}) -> Int {{ needs_send(a) }}\n"), "E_NOT_SEND");
    ok(&format!("{needs}fn f(a: {{ x: Int | r }}) -> Int where Send[r] {{ needs_send(a) }}\n"));
    ok(&format!("{needs}fn f(a: {{ x: Int | r }}) -> Int where Data[r] {{ needs_data(a) }}\n"));
    // Other traits still take types, and no trait above takes an effect row.
    rejects("trait Named[a] { fn name(x: a) -> String }\nfn f(a: { x: Int | r }) -> Int where Named[r] { 1 }\n", "E_KIND_MISMATCH");
    rejects("fn f(g: () -> Int ! e) -> Int where Eq[e] { 1 }\n", "E_KIND_MISMATCH");

    // Unannotated open record helper propagates the structural obligation to its callers.
    ok("fn eq_x(a, b) { let _ = a.x; a == b }\nfn main() -> Bool { eq_x({ x: 1, y: \"hi\" }, { x: 1, y: \"hi\" }) and eq_x({ x: 2 }, { x: 2 }) }\n");
    rejects(
        "fn eq_x(a, b) { let _ = a.x; a == b }\nfn main() -> Bool { let r = { x: 1, f: fn() { 1 } }; eq_x(r, r) }\n",
        "E_NO_IMPL",
    );
    rejects(
        "fn show_x(a) { let _ = a.x; show(a) }\nfn main() -> String { show_x({ x: 1, f: fn() { 1 } }) }\n",
        "E_NO_IMPL",
    );
    // Closed records without functions remain valid.
    ok("fn eq_closed(a: { x: Int, y: String }, b: { x: Int, y: String }) -> Bool { a == b }\n");
}

#[test]
fn send_and_data_look_inside_adt_fields() {
    let base = "effect L { ask() -> Int }\n\
struct W { f: () -> Int ! {L} }\n\
struct Outer { w: W }\n\
struct PureFnBox { f: () -> Int }\n\
type RecBad = End | More(RecBad, () -> Int ! {L})\n\
type Tree = Leaf(Int) | Node(Tree, Tree)\n\
fn needs_send(x: a) -> Int where Send[a] { 1 }\n\
fn needs_data(x: a) -> Int where Data[a] { 2 }\n";

    // Struct wrapping a non-thread-safe closure fails both Send and Data.
    rejects(&format!("{base}fn f(w: W) -> Int {{ needs_send(w) }}\n"), "E_NOT_SEND");
    rejects(&format!("{base}fn f(w: W) -> Int {{ needs_data(w) }}\n"), "E_NOT_DATA");
    rejects(&format!("{base}fn f(w: W) -> Array[Int] {{ par_map([w, w], fn(x: W) {{ 0 }}) }}\n"), "E_NOT_SEND");
    // Multi-level nesting and recursive ADT with bad field.
    rejects(&format!("{base}fn f(o: Outer) -> Int {{ needs_send(o) }}\n"), "E_NOT_SEND");
    rejects(&format!("{base}fn f(o: Outer) -> Int {{ needs_data(o) }}\n"), "E_NOT_DATA");
    rejects(&format!("{base}fn f(r: RecBad) -> Int {{ needs_send(r) }}\n"), "E_NOT_SEND");
    rejects(&format!("{base}fn f(r: RecBad) -> Int {{ needs_data(r) }}\n"), "E_NOT_DATA");
    // Pure closure in a struct is Send, but not Data.
    ok(&format!("{base}fn f(b: PureFnBox) -> Int {{ needs_send(b) }}\n"));
    rejects(&format!("{base}fn f(b: PureFnBox) -> Int {{ needs_data(b) }}\n"), "E_NOT_DATA");
    // Plain recursive ADT is both Send and Data.
    ok(&format!("{base}fn f(t: Tree) -> Int {{ needs_send(t) + needs_data(t) }}\n"));
    // Foreign handle wrapped in a struct is neither Send nor Data.
    let ffi = "extern \"C\" {\n  type Handle drop my_free\n}\n\
struct WrapH { h: Handle }\n\
fn needs_send(x: a) -> Int where Send[a] { 1 }\n\
fn needs_data(x: a) -> Int where Data[a] { 2 }\n";
    rejects(&format!("{ffi}fn f(w: WrapH) -> Int {{ needs_send(w) }}\n"), "E_NOT_SEND");
    rejects(&format!("{ffi}fn f(w: WrapH) -> Int {{ needs_data(w) }}\n"), "E_NOT_DATA");
}

#[test]
fn trait_verdicts_do_not_depend_on_the_size_of_type_arguments() {
    let big = format!("({})", vec!["Int"; 70].join(", "));
    let big_val = format!("({})", vec!["1"; 70].join(", "));
    // `Send` still sees the closure when the other argument is large.
    let send = "effect LocalEff { ask() -> Int }\ntype Task[e, a] = T(() -> Int ! e, a)\nfn needs_send(x: a) -> Int where Send[a] { 1 }\n";
    rejects(&format!("{send}fn main() -> Int {{ needs_send(T(fn() {{ ask() }}, 1)) }}\n"), "E_NOT_SEND");
    rejects(&format!("{send}fn main() -> Int {{ needs_send(T(fn() {{ ask() }}, {big_val})) }}\n"), "E_NOT_SEND");
    // A hand-written impl inside a regular type is used at any argument size.
    let eq = "type Tagged[a] = T(a)\nimpl Eq[Tagged[Int]] { fn eq(x: Tagged[Int], y: Tagged[Int]) -> Bool { true } }\ntype Pair[a] = P(a, Tagged[Int])\n";
    ok(&format!("{eq}fn f(x: Pair[Int]) -> Bool {{ x == x }}\n"));
    ok(&format!("{eq}fn f(x: Pair[{big}]) -> Bool {{ x == x }}\n"));
}

#[test]
fn nested_types_are_judged_by_what_their_recursion_wraps() {
    // Each fact below shows only in an argument the recursion passes, not
    // in the arguments the value's type is written with.
    let needs_send = "fn needs_send(x: a) -> Int where Send[a] { 1 }\n";
    rejects(&format!("effect Local {{ ask() -> Int }}\ntype N[a] = L(a) | M(N[() -> Int ! {{Local}}])\n{needs_send}fn f(x: N[Int]) -> Int {{ needs_send(x) }}\n"), "E_NOT_SEND");
    ok(&format!("type N[a] = L(a) | M(N[() -> Int])\n{needs_send}fn f(x: N[Int]) -> Int {{ needs_send(x) }}\n"));
    rejects("type N[a] = L(a) | M(N[() -> Int])\nfn same(x: N[Int]) -> Bool { x == x }\n", "E_NOT_COMPARABLE");
    // An impl covering every `Box` still needs its argument comparable.
    rejects(
        "type Box[a] = Box(a)\nimpl Eq[Box[a]] where Eq[a] { fn eq(x: Box[a], y: Box[a]) -> Bool { true } }\ntype N[a] = L(a) | M(N[Box[() -> Int]])\nfn same(x: N[Int]) -> Bool { x == x }\n",
        "E_NOT_COMPARABLE",
    );
    ok("type Box[a] = Box(a)\nimpl Eq[Box[a]] where Eq[a] { fn eq(x: Box[a], y: Box[a]) -> Bool { true } }\ntype N[a] = L(a) | M(N[Box[Array[a]]])\nfn same(x: N[Int]) -> Bool { x == x }\n");
    // `Pair[a, Int]` as written matches no impl, but a value of `N[Int]`
    // holds a `Pair[Int, Int]`, which has one: running the comparison is
    // refused rather than done structurally.
    runtime_gated(
        "type Pair[x, y] = P(x, y)\nimpl Eq[Pair[Int, Int]] { fn eq(a: Pair[Int, Int], b: Pair[Int, Int]) -> Bool { true } }\ntype N[a] = L(Pair[a, Int]) | M(N[Array[a]])\n\
fn main() ! Console { let x: N[Int] = L(P(1, 1)); let y: N[Int] = L(P(2, 1)); println(show(x == y)) }\n",
    );
}

#[test]
fn structural_traits_refuse_opaque_and_foreign_values_nested_in_types() {
    // 1. Wrapping stdlib opaque `Task` (direct, 2-level, container field, recursive).
    let task_defs = "struct Wrap { t: Task }\nstruct Outer { w: Wrap }\nstruct WrapArr { ts: Array[Task] }\nstruct WrapDict { d: Dict[String, Task] }\ntype Rec = Nil | Cons(Task, Rec)\n";
    rejects(&format!("{task_defs}fn f(a: Wrap, b: Wrap) -> Bool {{ a == b }}\n"), "E_NOT_COMPARABLE");
    rejects(&format!("{task_defs}fn f(a: Wrap, b: Wrap) -> Bool {{ a < b }}\n"), "E_NOT_COMPARABLE");
    rejects(&format!("{task_defs}fn f(a: Wrap) -> String {{ show(a) }}\n"), "E_NO_IMPL");
    rejects(&format!("{task_defs}fn f(a: Wrap) -> String {{ \"{{a}}\" }}\n"), "E_NO_IMPL");
    rejects(&format!("{task_defs}fn f(a: Outer, b: Outer) -> Bool {{ a == b }}\n"), "E_NOT_COMPARABLE");
    rejects(&format!("{task_defs}fn f(a: WrapArr) -> String {{ show(a) }}\n"), "E_NO_IMPL");
    rejects(&format!("{task_defs}fn f(a: WrapDict, b: WrapDict) -> Bool {{ a == b }}\n"), "E_NOT_COMPARABLE");
    rejects(&format!("{task_defs}fn f(a: Rec, b: Rec) -> Bool {{ a == b }}\n"), "E_NOT_COMPARABLE");

    // 2. Cross-module opaque structs with and without derives/impls.
    let lib = "\
pub opaque struct Bare { tok: String }
pub opaque struct EqOnly { tok: String } derive(Eq)
pub opaque struct ImplEqShow { tok: String }
impl Eq[ImplEqShow] { fn eq(a, b) { true } }
impl Show[ImplEqShow] { fn show(a) { \"<shown>\" } }
pub opaque struct DispOnly { tok: String }
impl Display[DispOnly] { fn display(a) { \"<disp>\" } }
pub opaque struct Inner { x: Int }
pub opaque struct DerivedOuter { i: Inner } derive(Eq, Show)
pub struct PlainOuter { i: Inner }
";
    let c = modules("use lib\nstruct W { s: lib::Bare }\nfn f(a: W, b: W) -> Bool { a == b }\n", &[("lib.ker", lib)]);
    assert!(codes(&c).contains(&"E_NOT_COMPARABLE".to_string()), "{}", c.render());
    let c = modules("use lib\nstruct W { s: lib::Bare }\nfn f(a: W) -> String { show(a) }\n", &[("lib.ker", lib)]);
    assert!(codes(&c).contains(&"E_NO_IMPL".to_string()), "{}", c.render());

    // `EqOnly` has `derive(Eq)` so wrapping it allows `==`, but not `<` or `show`.
    let c = modules("use lib\nstruct W { s: lib::EqOnly }\nfn f(a: W, b: W) -> Bool { a == b }\n", &[("lib.ker", lib)]);
    assert!(c.ok(), "{}", c.render());
    let c = modules("use lib\nstruct W { s: lib::EqOnly }\nfn f(a: W, b: W) -> Bool { a < b }\n", &[("lib.ker", lib)]);
    assert!(codes(&c).contains(&"E_NOT_COMPARABLE".to_string()), "{}", c.render());
    let c = modules("use lib\nstruct W { s: lib::EqOnly }\nfn f(a: W) -> String { show(a) }\n", &[("lib.ker", lib)]);
    assert!(codes(&c).contains(&"E_NO_IMPL".to_string()), "{}", c.render());

    // `ImplEqShow` has hand-written `Eq` and `Show`: wrapping allows `==`, `show`, `"{w}"`, not `<`.
    let c = modules("use lib\nstruct W { s: lib::ImplEqShow }\nfn f(a: W, b: W) -> (Bool, String, String) { (a == b, show(a), \"{a}\") }\n", &[("lib.ker", lib)]);
    assert!(c.ok(), "{}", c.render());
    let c = modules("use lib\nstruct W { s: lib::ImplEqShow }\nfn f(a: W, b: W) -> Bool { a < b }\n", &[("lib.ker", lib)]);
    assert!(codes(&c).contains(&"E_NOT_COMPARABLE".to_string()), "{}", c.render());

    // `DispOnly` has only `Display` (no `Show`): wrapping must not allow `"{w}"` to leak via structural `Show`.
    let c = modules("use lib\nstruct W { s: lib::DispOnly }\nfn f(a: W) -> String { \"{a}\" }\n", &[("lib.ker", lib)]);
    assert!(codes(&c).contains(&"E_NO_IMPL".to_string()), "{}", c.render());
    // Interpolating a container shows its parts with `Show`, and asks what
    // that `Show` asks, not what the part's `Display` does.
    let named = "struct Box[t] { v: t }\ntrait Named[a] { total fn name(self: a) -> String }\nimpl Show[Box[t]] where Named[t] { total fn show(b) { name(b.v) } }\nimpl Display[Box[t]] { total fn display(b) { \"Box\" } }\n";
    rejects(&format!("{named}fn f() -> String {{ \"{{[Box {{ v: true }}]}}\" }}\n"), "E_NO_IMPL");
    ok(&format!("{named}fn f() -> String {{ \"{{Box {{ v: true }}}}\" }}\n"));
    // A part at a type parameter asks the caller for `Display`, whose
    // dictionary gives the `Show` it shows parts with.
    ok("fn f(x: a) -> String where Display[a] { \"{[x]} {(x, 1)}\" }\n");

    // Same-module `DerivedOuter` explicitly derives `Eq, Show` over `lib::Inner`: allowed externally.
    let c = modules("use lib\nfn f(a: lib::DerivedOuter, b: lib::DerivedOuter) -> (Bool, String) { (a == b, show(a)) }\n", &[("lib.ker", lib)]);
    assert!(c.ok(), "{}", c.render());
    // Non-opaque `PlainOuter` did NOT derive `Eq` over `lib::Inner`: blocked externally.
    let c = modules("use lib\nfn f(a: lib::PlainOuter, b: lib::PlainOuter) -> Bool { a == b }\n", &[("lib.ker", lib)]);
    assert!(codes(&c).contains(&"E_NOT_COMPARABLE".to_string()), "{}", c.render());

    // 3. Foreign handle wrapped in a struct cannot be compared or shown.
    let ffi = "extern \"C\" {\n  type Handle drop my_free\n}\nstruct WrapH { h: Handle }\n";
    rejects(&format!("{ffi}fn f(a: WrapH, b: WrapH) -> Bool {{ a == b }}\n"), "E_NOT_COMPARABLE");
    rejects(&format!("{ffi}fn f(a: WrapH) -> String {{ show(a) }}\n"), "E_NO_IMPL");
    rejects(&format!("{ffi}fn f(a: WrapH) -> String {{ \"{{a}}\" }}\n"), "E_NO_IMPL");

    // 4. Explicit `impl Eq` on a function-holding field allows `Eq` on a wrapper, but not `Show`.
    let fnbox = "type FnBox = FnBox(() -> Int)\nimpl Eq[FnBox] { fn eq(a, b) { true } }\nstruct W { b: FnBox }\n";
    ok(&format!("{fnbox}fn f(a: W, b: W) -> Bool {{ a == b }}\n"));
    rejects(&format!("{fnbox}fn f(a: W) -> String {{ show(a) }}\n"), "E_NO_IMPL");

    // 5. Plain recursive ADT remains valid for structural traits.
    ok("type Tree = Leaf(Int) | Node(Tree, Tree)\nfn f(a: Tree, b: Tree) -> (Bool, Ordering, String) { (a == b, cmp(a, b), show(a)) }\n");
}

#[test]
fn dot_calls_respect_module_privacy() {
    // Private prelude helpers must not be reachable via dot-call.
    rejects("fn f(d: Dict[String, Int]) -> Option[Int] { d.dict__get(\"a\") }\n", "E_NO_METHOD");
    // Public std sub-module methods, prelude exports, and builtins still work via dot-call.
    ok("fn f(d: Dict[String, Int], xs: Array[Int]) -> (Option[Int], Array[Int], String) { (d.get(\"a\"), xs.push(1), xs.show()) }\n");

    // Cross-module private helper on a `pub opaque struct` must not be reachable via dot-call.
    let vault = "\
pub opaque struct Vault { key: Int }
pub fn open() -> Vault { Vault { key: 9999 } }
pub fn tag(v: Vault) -> Int { 1 }
fn secret_key(v: Vault) -> Int { v.key }
pub fn internal_ok() -> Int { open().secret_key() }
";
    let c = modules("use vault\nfn f() -> Int { vault::open().secret_key() }\n", &[("vault.ker", vault)]);
    assert!(codes(&c).contains(&"E_NO_METHOD".to_string()), "{}", c.render());
    // Public helper on the same type remains callable via dot-call, and same-module private dot-call still works.
    let c = modules("use vault\nfn f() -> Int { vault::open().tag() + vault::internal_ok() }\n", &[("vault.ker", vault)]);
    assert!(c.ok(), "{}", c.render());
}

#[test]
fn mutually_recursive_functions_keep_their_where_bounds() {
    // Direct pair of mutually recursive bounded generic functions.
    let pair = "\
fn a(x: t, n: Int) -> String where Show[t] { if n <= 0 { show(x) } else { b(x, n - 1) } }
fn b(x: t, n: Int) -> String where Show[t] { if n <= 0 { show(x) } else { a(x, n - 1) } }
fn main() ! Console { println(a(1, 3)) }
";
    ok(pair);
    assert_eq!(output(pair), "1\n");

    // Mutually recursive Tree / Forest formatter with `where Show[a]`.
    let tree = "\
type Tree[a] = Node(a, Array[Tree[a]])
fn show_tree(t: Tree[a]) -> String where Show[a] {
  match t { Node(v, cs) => show(v) ++ \"[\" ++ show_forest(cs) ++ \"]\" }
}
fn show_forest(ts: Array[Tree[a]]) -> String where Show[a] {
  str::join(map(ts, fn(t) { show_tree(t) }), \", \")
}
fn main() ! Console { println(show_tree(Node(1, [Node(2, []), Node(3, [])]))) }
";
    ok(tree);
    assert_eq!(output(tree), "1[2[], 3[]]\n");

    // A missing bound in an earlier SCC member is still rejected and blamed on
    // that member, not the last member.
    let bad = "\
fn a(x: t, n: Int) -> String { if n <= 0 { show(x) } else { b(x, n - 1) } }
fn b(x: t, n: Int) -> String where Show[t] { if n <= 0 { show(x) } else { a(x, n - 1) } }
";
    let c = rejects(bad, "E_MISSING_BOUND");
    let d = diag(&c, "E_MISSING_BOUND");
    // Repair must target line 1 (`a`), not line 2 (`b`).
    let line2_start = bad.find("fn b").unwrap();
    assert!(d.repairs.iter().all(|r| r.start < line2_start), "repair targeted wrong fn: {:?}", d.repairs);
}

#[test]
fn orphan_rule_and_overlap() {
    rejects("impl Add[Array[Int]] { fn add(x, y) { x } }\n", "E_ORPHAN_IMPL");
    rejects("trait Pick[a] { fn pick(x: a) -> Int }\nimpl Pick[{x: Int}] { fn pick(r) { 1 } }\n", "E_ORPHAN_IMPL");
    rejects("trait Pick[a] { fn pick(x: a) -> Int }\nalias R = {x: Int}\nimpl Pick[R] { fn pick(r) { 1 } }\n", "E_ORPHAN_IMPL");
    // Own trait on a std type, or a std trait on an own type: fine.
    ok("trait Pick[a] { fn pick(x: a) -> Int }\nimpl Pick[Int] { fn pick(r) { 1 } }\n");
    ok("struct V { x: Int }\nimpl Concat[V] { fn concat(a, b) { a } }\n");
    rejects("trait Pick[a] { fn pick(x: a) -> Int }\nstruct V { x: Int }\nimpl Pick[V] { fn pick(r) { 1 } }\nimpl Pick[V] { fn pick(r) { 2 } }\n", "E_COHERENCE");
}

// ---------------------------------------------------------------------------
// Arithmetic

#[test]
fn num_array_is_deleted_and_array_math_moved_to_array_module() {
    rejects("fn f() -> Array[Float] { [1.0] + [2.0] }\n", "E_NO_IMPL");
    ok("fn f() -> Float { array::sum([1.0, 2.0]) + array::dot([1.0], [2.0]) }\nfn g() -> Array[Float] { array::scale(2.0, [1.0]) }\n");
    // `sum` is the generic prelude fold again (Add + FromInt); `dot`/`scale` stay moved.
    ok("fn f() -> Float { sum([1.0, 2.0]) }\nfn g() -> Int { sum([1, 2]) }\n");
    let c = rejects("fn f() -> Float { dot([1.0], [2.0]) }\n", "E_UNBOUND");
    assert!(diag(&c, "E_UNBOUND").hint.as_deref().is_some_and(|h| h.contains("array::dot")));
    let src = "fn main() -> Unit ! {Console} {\n  println(show(array::sum([1.0, 2.5])));\n  println(show(array::dot([1.0, 2.0], [3.0, 4.0])))\n}\n";
    assert_eq!(output(src), "3.5\n11.0\n");
}

#[test]
fn int_division_floor_div_int_quot_and_percent() {
    let c = rejects("fn f(a: Int, b: Int) -> Int { a / b }\n", "E_INT_DIV");
    let d = diag(&c, "E_INT_DIV");
    assert!(d.hint.as_deref().is_some_and(|h| h.contains("floor_div") && h.contains("to_float")));
    assert_eq!(d.repairs[0].replacement, "floor_div(a, b)");
    ok("fn f(a: Int, b: Int) -> Int { a % b }\n");
    rejects("fn f(a: Float, b: Float) -> Float { a % b }\n", "E_TYPE_MISMATCH");
    let src = "fn main() -> Unit ! {Console} {\n  println(show((floor_div(-7, 2), -7 % 2, int::quot(-7, 2), int::rem(-7, 2))))\n}\n";
    assert_eq!(output(src), "(-4, 1, -3, -1)\n");
}

#[test]
fn law_zero_comparisons_agree_with_numpy_cmp_on_float() {
    let src = "fn main() -> Unit ! {Console} {\n  let nan = 0.0 / 0.0;\n  let other = 0.0 / 0.0;\n  println(show((nan < 1.0, nan == other, lt(1.0, nan), -0.0 == 0.0)));\n  println(show((cmp(nan, 1.0), cmp(1.0, nan), cmp(nan, nan), cmp(1, 2))));\n  println(show((float::ieee_eq(nan, other), float::ieee_lt(1.0, nan), float::ieee_eq(-0.0, 0.0))))\n}\n";
    assert_eq!(output(src), "(false, true, true, true)\n(Greater, Less, Equal, Less)\n(false, false, true)\n");
}

// ---------------------------------------------------------------------------
// Collections and `std::dict`

#[test]
fn for_loops_route_through_iterable() {
    ok("fn f(d: Dict[String, Int]) -> Int {\n  var t = 0;\n  for (k, v) in d { t += v; }\n  t\n}\n");
    ok("use std::list::{List}\nfn f(s: Set[Int], l: List[Int]) -> Int {\n  var t = 0;\n  for x in s { t += x; }\n  for y in l { t += y; }\n  t\n}\n");
    rejects("fn f(x: Int) -> Int { for y in x { y }; 0 }\n", "E_NO_IMPL");
    rejects("use std::list::{List}\nfn f(l: List[String]) -> Int { var t = 0; for y in l { t += y; }; t }\n", "E_TYPE_MISMATCH");
    rejects("fn f(xs: Array[Option[Int]]) -> Int { for Some(y) in xs { y }; 0 }\n", "E_REFUTABLE_PATTERN");
}

#[test]
fn indexing_routes_through_index() {
    let c = ok("fn f(d: Dict[String, Int], m: SortedDict[Int, String]) -> (Int, String) { (d[\"a\"], m[1]) }\n");
    let _ = c;
    rejects("fn f(d: Dict[String, Int]) -> Int { d[1] }\n", "E_TYPE_MISMATCH");
    rejects("struct P { x: Int }\nfn f(p: P) -> Int { p[0] }\n", "E_TYPE_MISMATCH");
    // A map finds its keys through their `Ord`.
    rejects("fn f(d: Dict[k, Int], x: k) -> Int { d[x] }\n", "E_MISSING_BOUND");
    rejects("fn f(d: SortedDict[k, Int], x: k) -> SortedDict[k, Int] { var e = d; e[x] = 1; e }\n", "E_MISSING_BOUND");
    ok("fn f(d: Dict[k, Int], x: k) -> Int where Ord[k] { d[x] }\n");
    assert_eq!(output("fn main() -> Unit ! {Console} { let d: Dict[String, Int] = [\"a\": 1]; println(show(d[\"a\"])) }\n"), "1\n");
}

#[test]
fn dict_literals_take_their_type_from_the_expected_type() {
    ok("fn f() -> Dict[String, Int] { [\"a\": 1, \"b\": 2] }\nfn g() -> SortedDict[String, Int] { [\"a\": 1] }\nfn h() -> Dict[String, Int] { [:] }\n");
    // Defaults to `Dict`.
    let c = ok("fn f() -> Int { let d = [\"a\": 1]; dict::len(d) }\n");
    let _ = c;
    rejects("fn f() -> Dict[String, Int] { [\"a\": \"b\"] }\n", "E_TYPE_MISMATCH");
    // Keys need `Ord`.
    rejects("fn f() -> Int { let h = fn(x: Int) { x }; let d = [h: 1]; 0 }\n", "E_NO_IMPL");
}

#[test]
fn std_dict_runs() {
    let src = r#"fn main() -> Unit ! {Console} {
  let d = dict::insert(dict::insert(dict::insert(dict::empty(), "b", 2), "a", 1), "b", 20);
  println(show(dict::entries(d)));
  println(show((dict::get(d, "a"), dict::get(d, "z"), dict::len(dict::remove(d, "b")))));
  let sd = sorted_dict::from_array([(3, "c"), (1, "a"), (2, "b")]);
  println(show(sorted_dict::entries(sd)));
  println(show((sorted_dict::min_entry(sd), sorted_dict::max_entry(sd), sorted_dict::range(sd, 2, 3))));
  println(show((set::to_array(set::from_array([3, 1, 3, 2])), array::unique([3, 1, 3, 2]))))
}
"#;
    assert_eq!(
        output(src),
        "[(\"b\", 20), (\"a\", 1)]\n(Some(1), None, 1)\n[(1, \"a\"), (2, \"b\"), (3, \"c\")]\n(Some((1, \"a\")), Some((3, \"c\")), [(2, \"b\")])\n([1, 2, 3], [3, 1, 2])\n"
    );
}

#[test]
fn head_type_functions_dispatch_on_list_option_and_result() {
    let src = "fn main() -> Unit ! {Console} {\n  let l = to_list([1, 2, 3]);\n  println(show(l.map(fn(x) { x * 10 })));\n  println(show((len(l), fold(l, 0, fn(a, x) { a + x }), any(l, fn(x) { x > 2 }), all(l, fn(x) { x > 2 }))));\n  println(show((Some(2).map(fn(x) { x + 1 }), l.filter(fn(x) { x != 2 }), to_array(l), last([4, 5]))))\n}\n";
    assert_eq!(output(src), "Cons(10, Cons(20, Cons(30, Nil)))\n(3, 6, true, false)\n(Some(3), Cons(1, Cons(3, Nil)), [1, 2, 3], 5)\n");
}

// ---------------------------------------------------------------------------
// Surface diagnostics

#[test]
fn grid_tuple_index_and_negative_index_hints() {
    let c = rejects("fn f(grid: Array[Array[Int]], i: Int, j: Int) -> Int { grid[i, j] }\n", "E_INDEX_TUPLE");
    let d = diag(&c, "E_INDEX_TUPLE");
    assert!(d.hint.as_deref().is_some_and(|h| h.contains("grid[i][j]")));
    assert_eq!(d.repairs[0].replacement, "grid[i][j]");
    let c = rejects("fn f(xs: Array[Int]) -> Int { xs[-1] }\n", "E_NEGATIVE_INDEX");
    assert!(diag(&c, "E_NEGATIVE_INDEX").hint.as_deref().is_some_and(|h| h.contains("last(xs)")));
}

#[test]
fn interpolation_needs_display() {
    ok("fn f(n: Int, s: String) -> String { \"n = {n}, s = {s}\" }\n");
    rejects("fn f() -> String { let g = fn(x: Int) { x }; \"g = {g}\" }\n", "E_NO_IMPL");
}

#[test]
fn parameters_must_be_irrefutable() {
    ok("fn f((a, b): (Int, Int)) -> Int { a + b }\n");
    rejects("fn f(Some(x): Option[Int]) -> Int { x }\n", "E_REFUTABLE_PARAM");
    rejects("fn f() -> Int { let g = fn(Some(x): Option[Int]) { x }; 0 }\n", "E_REFUTABLE_PARAM");
    ok("test \"t\" ((a, b): (Int, Int)) { a + b == b + a }\n");
    rejects("test \"t\" (Some(x): Option[Int]) { x == x }\n", "E_REFUTABLE_PARAM");
}

#[test]
fn pipe_placeholder() {
    ok("fn sub(a: Int, b: Int) -> Int { a - b }\nfn f(x: Int) -> Int { x |> sub(10, _) }\n");
    // (Two placeholders are a parse error.)
    let c = check("fn sub(a: Int, b: Int) -> Int { a - b }\nfn f(x: Int) -> Int { x |> sub(_, _) }\n");
    assert!(c.render().contains("only one `_` placeholder"), "{}", c.render());
    rejects("fn f(x: Int) -> Int { _ }\n", "E_PLACEHOLDER");
    rejects("fn sub(a: Int, b: String) -> Int { a }\nfn f(x: Int) -> Int { x |> sub(10, _) }\n", "E_TYPE_MISMATCH");
}

#[test]
fn brace_eq_is_always_an_assignment_block() {
    ok("fn f(o: Option[Int]) -> Int {\n  var x = 0\n  match o {\n    Some(v) => { x = v }\n    None => {}\n  }\n  x\n}\n");
    // With no `var x` in scope, `{ x = 1 }` is not a record: records use `:`.
    rejects("fn f() -> {x: Int} { { x = 1 } }\n", "E_UNBOUND");
    ok("fn f() -> {x: Int} { { x: 1 } }\n");
}

// ---------------------------------------------------------------------------
// Invariants

#[test]
fn invariants_are_pure_bools_and_plain_ones_are_o1() {
    let c = ok("struct Config { host: String, port: Int }\n  invariant port > 0\n");
    assert!(c.typed.invariants.iter().all(|i| !i.spec));
    rejects("struct Config { port: Int }\n  invariant port\n", "E_TYPE_MISMATCH");
    let looped = "total fn rec(n: Int) -> Bool\n  decreases n\n{\n  if n <= 0 { true } else { rec(n - 1) }\n}\n";
    rejects(&format!("{}struct S {{ n: Int }}\n  invariant rec(n)\n", looped), "E_INVARIANT_NOT_O1");
    let c = ok(&format!("{}struct S {{ n: Int }}\n  spec invariant rec(n)\n", looped));
    assert!(c.typed.invariants.iter().any(|i| i.spec));
    rejects("effect E { op() -> Bool, }\nstruct S { n: Int }\n  invariant op()\n", "E_IMPURE_CONTRACT");
}

// ---------------------------------------------------------------------------
// `OneShot` tightening on flexible tails

#[test]
fn a_local_closure_called_in_a_oneshot_region_does_not_absorb_multi_effects() {
    // Without tail closure, `k`'s open row would absorb the ambient `Amb`
    // and a later use could make it `flip` inside the one-shot clause.
    let src = "effect Amb { multi flip() -> Bool, }\neffect Ask { ask() -> Int, }\nfn f() -> Int ! {Amb} {\n  let k = fn() { 1 };\n  let r = handle ask() { ask() => { let _ = k(); resume(1) }, };\n  let ks = [k, fn() { if flip() { 1 } else { 2 } }];\n  r\n}\n";
    rejects(src, "E_UNHANDLED_EFFECT");
    ok(&src.replace("if flip() { 1 } else { 2 }", "2"));
    // Outside a one-shot region the closure's row stays open.
    ok(&src.replace("let r = handle ask() { ask() => { let _ = k(); resume(1) }, };", "let r = k();"));
}

// ---------------------------------------------------------------------------
// `debug_trace`

#[test]
fn debug_trace_is_a_compile_error_in_release() {
    let src = "fn f(x: Int) -> Int { debug_trace(\"x\", x) + 1 }\n";
    ok(src);
    let c = driver::check_with(driver::load("t.ker", src, &driver::no_loader), CheckOptions { release: true, ..CheckOptions::default() });
    assert!(codes(&c).contains(&"E_DEBUG_TRACE_IN_RELEASE".to_string()), "{}", c.render());
    assert_eq!(output("fn main() -> Unit ! {Console} { println(show(debug_trace(\"x\", 1) + 1)) }\n"), "2\n");
}

// ===========================================================================
// Wave 2C-2: arithmetic trait split, effect split, lazy ranges and policy
// combinators, owner impls of the core traits, Twist C witnesses, sized
// scalars, row-query labels.

/// The entry module's definition named `name`.
fn def_named(c: &Checked, name: &str) -> ker::resolve::DefId {
    let r = &c.resolved;
    r.defs.iter().find(|d| d.name == name && d.module == r.entry_module()).unwrap_or_else(|| panic!("no def {}", name)).id
}

fn sig(c: &Checked, name: &str) -> String {
    ker::tools::signature(c, def_named(c, name))
}

// --- Arithmetic traits -------------------------------------------------------

#[test]
fn arithmetic_is_split_into_add_sub_mul_div_neg() {
    let c = ok("fn twice(x) = x + x\nfn sq(x) = x * x\nfn half(x) = x / 2.0\nfn neg(x) = -x\n");
    assert_eq!(sig(&c, "twice"), "fn twice(x: a) -> a where Add[a]");
    assert_eq!(sig(&c, "sq"), "fn sq(x: a) -> a where Mul[a]");
    assert_eq!(sig(&c, "neg"), "fn neg(x: a) -> a where Neg[a]");
    // A literal's type is never generalized: `x / 2.0` defaults to `Float`
    // (annotate `where Div[a], FromFloat[a]` for the polymorphic version).
    assert_eq!(sig(&c, "half"), "fn half(x: Float) -> Float");
    ok("fn half(x: a) -> a where Div[a], FromFloat[a] { x / 2.0 }\n");
    // Each operator needs exactly its own bound.
    let c = rejects("fn f(x: a) -> a where Add[a] { x * x }\n", "E_MISSING_BOUND");
    assert!(diag(&c, "E_MISSING_BOUND").message.contains("Mul"), "{}", c.render());
    ok("fn f(x: a) -> a where Add[a], Mul[a] { x * x + x }\n");
    // `Num` is gone.
    rejects("fn f(x: a) -> a where Num[a] { x }\n", "E_UNKNOWN_TRAIT");
}

#[test]
fn there_is_never_a_div_on_integers() {
    rejects("fn f(a: Int, b: Int) -> Int { a / b }\n", "E_INT_DIV");
    rejects("fn h(x: a) -> a where Div[a] { x / x }\nfn g() -> Int { h(3) }\n", "E_NO_IMPL");
    rejects("fn f(a: I32, b: I32) -> I32 { a / b }\n", "E_NO_IMPL");
    ok("fn f(a: Float, b: Float) -> Float { a / b }\nfn g(a: F32, b: F32) -> F32 { a / b }\n");
}

#[test]
fn polymorphic_literals_default_and_never_coerce_variables() {
    // Literals in operators take the other operand's type.
    ok("fn poly(x: a) -> a where Add[a], Sub[a], Mul[a], FromFloat[a] { 3.0 * x * x - 2.0 * x + 1.0 }\n");
    ok("fn f(x: Float) -> Float { 2 * x + 1 }\n");
    ok("fn f(x: I32) -> I32 { x * 2 + 1 }\n");
    // A mixed literal expression defaults to `Float`.
    ok("fn f() -> Float { 1 + 2.0 }\n");
    // Unconstrained literals default to `Int` / `Float`.
    let c = ok("fn f() = 1 + 2\nfn g() = 1.5 * 2.0\n");
    assert_eq!(sig(&c, "f"), "fn f() -> Int");
    assert_eq!(sig(&c, "g"), "fn g() -> Float");
    // A variable is never converted: only literals are.
    rejects("fn f(n: Int) -> Float { let x = n; x + 1.0 }\n", "E_TYPE_MISMATCH");
    // A float literal never becomes an integer.
    rejects("fn f(x: Int) -> Int { x + 1.5 }\n", "E_TYPE_MISMATCH");
    // A literal at a type parameter needs `FromInt` (with a hint).
    let c = rejects("fn f(x: a) -> a where Add[a] { x + 1 }\n", "E_TYPE_MISMATCH");
    assert!(diag(&c, "E_TYPE_MISMATCH").hint.as_deref().is_some_and(|h| h.contains("FromInt")), "{}", c.render());
    ok("fn f(x: a) -> a where Add[a], FromInt[a] { x + 1 }\n");
    // `1 + "a"` blames the string, as before.
    let c = rejects("fn f() = 1 + \"a\"\n", "E_TYPE_MISMATCH");
    assert_eq!(diag(&c, "E_TYPE_MISMATCH").span.start, 13);
}

const DUAL: &str = "type D = D(Float, Float)\n\
impl Add[D] { fn add(a, b) { let D(x, dx) = a; let D(y, dy) = b; D(x + y, dx + dy) } }\n\
impl Mul[D] { fn mul(a, b) { let D(x, dx) = a; let D(y, dy) = b; D(x * y, x * dy + dx * y) } }\n\
impl FromInt[D] { fn from_int(n) { D(to_float(n), 0.0) } }\n\
impl FromFloat[D] { fn from_float(c) { D(c, 0.0) } }\n\
fn poly(x: a) -> a where Add[a], Mul[a], FromFloat[a] { 3.0 * x * x + 1.0 }\n";

#[test]
fn literals_convert_through_from_int_and_from_float_on_user_types() {
    let c = ok(&format!("{}fn f(x: D) -> D {{ x * 2 + 1 }}\n", DUAL));
    // The two literals record `from_int` conversions (method instances).
    let from_int = c.resolved.trait_named("FromInt").unwrap();
    let n = c.typed.insts.values().filter(|i| matches!(i.target, ker::infer::Target::Value(ker::resolve::ValueRef::Method(t, 0)) if t == from_int)).count();
    assert!(n >= 2, "{} from_int instances", n);
    // Without `FromInt[D]` an integer literal at `D` is a mismatch.
    rejects(&format!("{}fn f(x: D) -> D {{ x * 2 }}\n", DUAL.replace("impl FromInt[D] { fn from_int(n) { D(to_float(n), 0.0) } }\n", "")), "E_TYPE_MISMATCH");
    // It runs, on `Float` and on the dual numbers.
    let out = output(&format!(
        "{}fn main() -> Unit ! {{Stdout}} {{\n  println(show(poly(2.0)));\n  let D(v, dv) = poly(D(2.0, 1.0));\n  println(show(v) ++ \" \" ++ show(dv))\n}}\n",
        DUAL
    ));
    assert_eq!(out, "13.0\n13.0 12.0\n");
}

#[test]
fn neg_is_not_defined_on_unsigned_scalars() {
    ok("fn f(x: I16) -> I16 { -x }\nfn g(x: F32) -> F32 { -x }\n");
    rejects("fn f(x: U32) -> U32 { -x }\n", "E_NO_IMPL");
    rejects("fn f(x: U8) -> U8 { -x }\n", "E_NO_IMPL");
}

// --- Effects -----------------------------------------------------------------

#[test]
fn console_and_fs_are_row_aliases_of_split_effects() {
    ok("fn f() -> Unit ! {Console} { println(\"o\"); eprintln(\"e\"); let _ = read_line(); () }\n");
    ok("fn f() -> Unit ! {Stdout} { println(\"o\") }\n");
    rejects("fn f() -> Unit ! {Stdout} { eprintln(\"e\") }\n", "E_UNHANDLED_EFFECT");
    rejects("fn f() -> String ! {Stdout} { read_line() }\n", "E_UNHANDLED_EFFECT");
    ok("fn f(p: String) -> Result[Unit, IoError] ! {FS} {\n  match read_file(p) {\n    Ok(s) => write_file(p, s),\n    Err(e) => Err(e),\n  }\n}\n");
    rejects("fn f(p: String) -> Result[Unit, IoError] ! {ReadFS} { write_file(p, \"x\") }\n", "E_UNHANDLED_EFFECT");
    // A row alias is not one effect: it can't be handled as one.
    rejects("fn f(body: () -> String ! {FS}) -> String {\n  handle body() {\n    FS::read_file(p) => resume(Ok(\"\")),\n  }\n}\n", "E_HANDLE_ROW_ALIAS");
    // Handling each member separately works.
    ok("fn f(body: () -> String ! {FS | e}) -> String ! e {\n  handle handle body() {\n    read_file(p) => resume(Ok(\"\")),\n  } {\n    write_file(p, c) => resume(Ok(())),\n  }\n}\n");
    // Rows print with the alias folded back.
    let c = ok("fn f() -> Unit ! {Stdout, Stderr, Stdin} { println(\"o\") }\n");
    assert_eq!(sig(&c, "f"), "fn f() -> Unit ! {Console}");
}

#[test]
fn fs_read_text_throws_io_error_and_try_read_text_returns_it() {
    ok("fn rd(p: String) -> String ! {ReadFS, Throw[IoError]} { fs::read_text(p) }\n");
    rejects("fn rd(p: String) -> String ! {ReadFS} { fs::read_text(p) }\n", "E_UNHANDLED_EFFECT");
    ok("fn rd(p: String) -> Result[String, IoError] ! {ReadFS} { fs::try_read_text(p) }\n");
    rejects("fn rd(p: String) -> Result[String, IoError] { fs::try_read_text(p) }\n", "E_UNHANDLED_EFFECT");
}

#[test]
fn runtime_stats_is_its_own_effect() {
    rejects("fn main() -> Unit ! {Console} { runtime_stats::reset() }\n", "E_UNHANDLED_EFFECT");
    rejects("fn main() -> Unit ! {Console} { bench_reset_stats() }\n", "E_UNHANDLED_EFFECT");
    ok("fn main() -> Unit ! {RuntimeStats} { runtime_stats::reset(); runtime_stats::report(\"x\") }\n");
}

#[test]
fn stderr_output_is_captured_separately() {
    let src = "fn main() -> Unit ! {Console} { println(\"out\"); eprintln(\"err\") }\n";
    let c = ok(src);
    let p = lower::lower_program(&c).unwrap();
    let mut host = CaptureHost::default();
    eval::run_main_with(&p, &mut host).unwrap();
    assert_eq!(host.stdout, "out\n");
    assert_eq!(host.stderr, "err\n");
}

// --- Lazy ranges and combinators ----------------------------------------------

#[test]
fn range_is_lazy_and_iterable() {
    ok("fn f() -> Range { range(0, 3) }\n");
    rejects("fn f() -> Array[Int] { range(0, 3) }\n", "E_TYPE_MISMATCH");
    ok("fn f() -> Array[Int] { array::range(0, 3) }\nfn g() -> Array[Int] { to_array(range(0, 3)) }\n");
    // `for` walks it through `Iterable[Range]` (the loop itself runs in Wave 3).
    ok("fn f() -> Int {\n  var s = 0;\n  for i in range(0, 4) { s += i };\n  s\n}\n");
    let out = output(
        "fn main() -> Unit ! {Stdout} {\n  let r = range(2, 6);\n  println(show(to_array(r)));\n  println(show(len(r)));\n  println(show(fold(r, 0, fn(a, x) { a + x })));\n  println(show(r.map(fn(x) { x * x })));\n  println(show(r.filter(fn(x) { int::rem(x, 2) == 0 })));\n  println(show(any(r, fn(x) { x == 5 })));\n  println(show(all(r, fn(x) { x > 2 })));\n  println(show(to_list(range(0, 3))));\n  println(show(to_array(range(5, 1))))\n}\n",
    );
    assert_eq!(out, "[2, 3, 4, 5]\n4\n14\n[4, 9, 16, 25]\n[2, 4]\ntrue\nfalse\nCons(0, Cons(1, Cons(2, Nil)))\n[]\n");
}

#[test]
fn attempt_and_the_policy_combinators() {
    let out = output(
        "fn main() -> Unit ! {Stdout, Clock} {\n  println(show(attempt(fn() { 1 })));\n  println(show(attempt(fn() { if true { throw(\"no\") } else { 2 } })));\n  println(show(transactional(fn(body) { body() + 1 }, fn() { 41 })));\n  println(show(with_timeout(60000, fn() { checkpoint(); 7 })));\n  println(show(attempt(fn() { with_temp_dir(fn() { fs::write_text(\"a\", \"hi\"); fs::read_text(\"a\") }) })));\n  println(show(attempt(fn() { with_temp_dir(fn() { fs::read_text(\"missing\") }) })))\n}\n",
    );
    assert_eq!(
        out,
        "Ok(1)\nErr(\"no\")\nOk(42)\nOk(7)\nOk(\"hi\")\nErr(IoError(NotFound, \"missing\", \"no such file in the temporary directory\"))\n"
    );
    // `with_temp_dir` discharges both file effects: no FS is left over.
    ok("fn f() -> Result[String, IoError] { attempt(fn() { with_temp_dir(fn() { fs::write_text(\"a\", \"x\"); fs::read_text(\"a\") }) }) }\n");
    // `with_timeout` needs the clock.
    rejects("fn f() -> Result[Int, Timeout] { with_timeout(10, fn() { 1 }) }\n", "E_UNHANDLED_EFFECT");
}

// --- Owner impls of the core traits -------------------------------------------

const MONEY: &str = "type Money = Money(Int, String)\n\
impl Eq[Money] { fn eq(x, y) { let Money(a, _) = x; let Money(b, _) = y; a == b } }\n\
impl Ord[Money] { fn cmp(x, y) { let Money(a, _) = x; let Money(b, _) = y; cmp(b, a) } }\n\
impl Show[Money] { fn show(m) { let Money(a, c) = m; show(a) ++ \" \" ++ c } }\n";

#[test]
fn owner_impls_replace_the_derived_core_traits() {
    ok(MONEY);
    ok(&format!("{}impl Display[Money] {{ fn display(m) {{ \"$\" }} }}\nimpl Arbitrary[Money] {{ fn arbitrary(size) {{ Money(rand_int(0, size), \"USD\") }} }}\n", MONEY));
    let out = output(&format!(
        "{}fn same(x: a, y: a) -> Bool where Eq[a] {{ x == y }}\n\
fn main() -> Unit ! {{Stdout}} {{\n  let a = Money(5, \"USD\");\n  let b = Money(5, \"EUR\");\n  let c = Money(6, \"USD\");\n  println(show(a == b));\n  println(show(a != b));\n  println(show(same(a, c)));\n  println(show(a < c));\n  println(show(a > c));\n  println(show(a <= b));\n  println(show(a >= c));\n  println(show(a));\n  println(show(map([a, c], show)))\n}}\n",
        MONEY
    ));
    // `Ord` is reversed by the impl, `Eq` ignores the currency, `Show` is custom.
    assert_eq!(out, "true\nfalse\nfalse\nfalse\ntrue\ntrue\ntrue\n5 USD\n[\"5 USD\", \"6 USD\"]\n");
}

#[test]
fn core_impls_keep_the_orphan_overlap_and_owner_rules() {
    // Not the owner: builtins, records, another module's type.
    rejects("impl Eq[Int] { fn eq(x, y) { true } }\n", "E_COHERENCE");
    rejects("impl Show[{x: Int}] { fn show(r) { \"r\" } }\n", "E_COHERENCE");
    let c = modules("use lib\nimpl Eq[lib::T] { fn eq(x, y) { true } }\n", &[("lib.ker", "pub type T = T(Int)\n")]);
    assert!(c.errors().any(|d| d.code == "E_COHERENCE"), "{}", c.render());
    // Two impls overlap; deriving and implementing at once is ambiguous.
    rejects("type T = T(Int)\nimpl Eq[T] { fn eq(x, y) { true } }\nimpl Eq[T] { fn eq(x, y) { false } }\n", "E_COHERENCE");
    rejects("type T = T(Int) derive(Show)\nimpl Show[T] { fn show(x) { \"t\" } }\n", "E_COHERENCE");
    // The method must be there, with the right type.
    rejects("type T = T(Int)\nimpl Eq[T] { }\n", "E_MISSING_METHOD");
    rejects("type T = T(Int)\nimpl Eq[T] { fn eq(x, y) { 1 } }\n", "E_TYPE_MISMATCH");
    rejects("type T = T(Int)\nimpl Eq[T] { fn equal(x, y) { true } }\n", "E_UNKNOWN_METHOD");
    // An owner impl makes an otherwise non-derivable type comparable.
    ok("type F = F(() -> Int)\nimpl Eq[F] { fn eq(x, y) { true } }\nfn f(a: F, b: F) -> Bool { a == b }\n");
}

#[test]
fn an_opaque_types_owner_impl_is_visible_outside_its_module() {
    let lib = "pub opaque type Id = Id(Int)\npub fn id(n: Int) -> Id { Id(n) }\n";
    let main = "use lib\nfn f(a: lib::Id, b: lib::Id) -> Bool { a == b }\n";
    let c = modules(main, &[("lib.ker", lib)]);
    assert!(c.errors().any(|d| d.code == "E_NOT_COMPARABLE"), "{}", c.render());
    let c = modules(main, &[("lib.ker", &format!("{}impl Eq[Id] {{ fn eq(x, y) {{ true }} }}\n", lib))]);
    assert!(c.ok(), "{}", c.render());
}

#[test]
fn derived_operations_over_an_overridden_type_call_the_owner_impls() {
    // Nested inside containers, the hand-written impls still decide (Wave 3).
    let src = format!(
        "{}fn main() -> Unit ! {{Stdout}} {{\n  println(show([Money(1, \"a\")] == [Money(1, \"b\")]))\n  println(show(Some(Money(1, \"a\"))))\n  println(show((Money(1, \"a\"), 2) < (Money(2, \"a\"), 1)))\n  println(\"{{[Money(3, \"x\")]}}\")\n}}\n",
        MONEY
    );
    // `cmp` is reversed: Money(1) > Money(2).
    assert_eq!(output(&src), "true\nSome(1 a)\nfalse\n[3 x]\n");
    // A hand-written `Arbitrary` still waits.
    runtime_gated("type M = M(Int)\nimpl Arbitrary[M] { fn arbitrary(size) { M(size) } }\ntest \"p\"(m: M) { m == m }\n");
    // Derived uses of other types are unaffected.
    assert_eq!(output(&format!("{}fn main() -> Unit ! {{Stdout}} {{ println(show([1, 2] == [1, 2])) }}\n", MONEY)), "true\n");
}

// --- Twist C -------------------------------------------------------------------

#[test]
fn twist_c_converts_only_at_a_declared_function_boundary() {
    let src = format!(
        "{}fn load(s: String) -> Int ! {{Throw[Error]}} {{\n  let a = parse(s)?;\n  let b = parse(s)?;\n  if a > b {{ throw(\"bigger\") }} else {{ a + b }}\n}}\n",
        PARSE
    );
    let c = ok(&src);
    let load = def_named(&c, "load");
    let ws: Vec<String> = c.typed.throw_witnesses[&load].iter().map(|t| ker::types::TyPrinter::new(&c.resolved, &c.typed.subst).ty(t)).collect();
    // Exactly the converted error types, each once, in first-use order.
    assert_eq!(ws, ["IoError", "String"]);
    assert_eq!(c.typed.throw_witnesses.len(), 1, "{:?}", c.typed.throw_witnesses);
    // Inside a handler body the throw still reaches the boundary.
    ok(&format!("{}effect Ask {{\n  ask() -> Int,\n}}\nfn f(s: String) -> Int ! {{Throw[Error]}} {{\n  handle ask() + parse(s)? {{\n    ask() => resume(1),\n  }}\n}}\n", PARSE));
    // A lambda is not the boundary: its throw would escape the function.
    rejects(&format!("{}fn f(s: String) -> () -> Int ! {{Throw[Error]}} {{\n  fn() {{ parse(s)? }}\n}}\n", PARSE), "E_UNHANDLED_EFFECT");
    rejects("fn run(k: () -> Int ! {Throw[Error]}) -> Int ! {Throw[Error]} { k() }\nfn f() -> Int ! {Throw[Error]} { run(fn() { throw(\"x\") }) }\n", "E_UNHANDLED_EFFECT");
    // Nor is a function whose row was inferred.
    rejects("fn g() -> Int ! {Throw[Error]} { 1 }\nfn f() = { let _ = g(); throw(\"x\") }\nfn h() -> Int ! {Throw[String]} { f() }\n", "E_UNHANDLED_EFFECT");
}

#[test]
fn impl_method_taking_trait_row_converts_try_through_to_error() {
    let base = "\
type Low = Low(Int)
type Raw = Raw(Int)
impl ToError[Low] { fn to_error(self) { error::new(\"low\") } }
fn get(x: Int) -> Result[Int, Low] { Ok(x) }
fn get_raw(x: Int) -> Result[Int, Raw] { Ok(x) }
";
    let ir_body = |src: &str| {
        let c = ok(src);
        let p = lower::lower_program(&c).expect("lowers");
        let text = p.to_string();
        text.split_once('\n').map_or(text.clone(), |(_, rest)| rest.to_string())
    };
    let witnesses = |c: &Checked| -> Vec<String> {
        let mut out: Vec<String> = c
            .typed
            .throw_witnesses
            .values()
            .flatten()
            .map(|t| ker::types::TyPrinter::new(&c.resolved, &c.typed.subst).ty(t))
            .collect();
        out.sort();
        out
    };

    // An impl method omitting its row converts through `ToError` just like the twin that writes the trait's row.
    let no_row = format!(
        "{base}trait Read[a] {{ fn read(x: a) -> Int ! Throw[Error] }}\nimpl Read[Int] {{ fn read(x) {{ get(x)? }} }}\nfn main() ! Console {{ let _ = attempt(fn() {{ read(1) }}); () }}\n"
    );
    let with_row = format!(
        "{base}trait Read[a] {{ fn read(x: a) -> Int ! Throw[Error] }}\nimpl Read[Int] {{ fn read(x) -> Int ! Throw[Error] {{ get(x)? }} }}\nfn main() ! Console {{ let _ = attempt(fn() {{ read(1) }}); () }}\n"
    );
    let c_no = ok(&no_row);
    let c_with = ok(&with_row);
    assert_eq!(c_no.typed.throw_conversions.len(), 1);
    assert_eq!(c_with.typed.throw_conversions.len(), 1);
    assert_eq!(witnesses(&c_no), ["Low"]);
    assert_eq!(witnesses(&c_with), ["Low"]);
    assert_eq!(ir_body(&no_row), ir_body(&with_row));

    // Open trait row, trait parameter instantiated to `Error`, and generic impl with `ToError` bound.
    let open_no = format!(
        "{base}trait Run[a] {{ fn run(x: a, f: () -> Int ! e) -> Int ! {{Throw[Error] | e}} }}\nimpl Run[Int] {{ fn run(x, f) {{ get(f())? }} }}\nfn main() ! Console {{ let _ = attempt(fn() {{ run(1, fn() {{ 2 }}) }}); () }}\n"
    );
    let open_with = format!(
        "{base}trait Run[a] {{ fn run(x: a, f: () -> Int ! e) -> Int ! {{Throw[Error] | e}} }}\nimpl Run[Int] {{ fn run(x: Int, f: () -> Int ! e) -> Int ! {{Throw[Error] | e}} {{ get(f())? }} }}\nfn main() ! Console {{ let _ = attempt(fn() {{ run(1, fn() {{ 2 }}) }}); () }}\n"
    );
    let open_ir = ir_body(&open_no);
    assert!(open_ir.contains("call ToError[Low].to_error"), "{open_ir}");
    assert_eq!(open_ir, ir_body(&open_with));

    let param_err = format!(
        "{base}trait Fail[a] {{ fn fail(x: a) -> Int ! Throw[a] }}\nimpl Fail[Error] {{ fn fail(x) {{ get(1)? }} }}\n"
    );
    ok(&param_err);
    let param_int = format!(
        "{base}trait Fail[a] {{ fn fail(x: a) -> Int ! Throw[a] }}\nimpl Fail[Int] {{ fn fail(x) {{ get(x)? }} }}\n"
    );
    rejects(&param_int, "E_UNHANDLED_EFFECT");

    let bounded_no = format!(
        "{base}struct Box[a] {{ v: a }}\ntrait Unwrap[a] {{ fn unwrap(x: a) -> Int ! Throw[Error] }}\nimpl Unwrap[Box[b]] where ToError[b] {{ fn unwrap(x) {{ let r: Result[Int, b] = Err(x.v); r? }} }}\nfn main() ! Console {{ let _ = attempt(fn() {{ unwrap(Box {{ v: Low(1) }}) }}); () }}\n"
    );
    let bounded_with = format!(
        "{base}struct Box[a] {{ v: a }}\ntrait Unwrap[a] {{ fn unwrap(x: a) -> Int ! Throw[Error] }}\nimpl Unwrap[Box[b]] where ToError[b] {{ fn unwrap(x: Box[b]) -> Int ! Throw[Error] {{ let r: Result[Int, b] = Err(x.v); r? }} }}\nfn main() ! Console {{ let _ = attempt(fn() {{ unwrap(Box {{ v: Low(1) }}) }}); () }}\n"
    );
    let bounded_ir = ir_body(&bounded_no);
    assert!(bounded_ir.contains("call ToError[Low].to_error"), "{bounded_ir}");
    assert_eq!(bounded_ir, ir_body(&bounded_with));

    // Missing `ToError` impl is refused with `E_NO_IMPL` in both forms.
    rejects(&format!("{base}trait Read[a] {{ fn read(x: a) -> Int ! Throw[Error] }}\nimpl Read[Int] {{ fn read(x) {{ get_raw(x)? }} }}\n"), "E_NO_IMPL");
    rejects(&format!("{base}trait Read[a] {{ fn read(x: a) -> Int ! Throw[Error] }}\nimpl Read[Int] {{ fn read(x) -> Int ! Throw[Error] {{ get_raw(x)? }} }}\n"), "E_NO_IMPL");

    // A trait row without `Throw[Error]` refuses `?` as an unhandled effect.
    let pure_trait = format!("{base}trait Pure[a] {{ fn read(x: a) -> Int }}\nimpl Pure[Int] {{ fn read(x) {{ get(x)? }} }}\n");
    let c_pure = rejects(&pure_trait, "E_UNHANDLED_EFFECT");
    assert!(diag(&c_pure, "E_UNHANDLED_EFFECT").message.contains("is declared pure"), "{}", c_pure.render());

    let log_trait = format!("{base}trait Log[a] {{ fn read(x: a) -> Int ! Console }}\nimpl Log[Int] {{ fn read(x) {{ get(x)? }} }}\n");
    rejects(&log_trait, "E_UNHANDLED_EFFECT");

    // Inside a no-row impl method, a lambda and a local `fn` behave as in a written-row function.
    let lam_no = format!(
        "{base}trait Read[a] {{ fn read(x: a) -> Int ! Throw[Error] }}\nfn run_k(k: () -> Int ! Throw[Error]) -> Int ! Throw[Error] {{ k() }}\nimpl Read[Int] {{ fn read(x) {{ run_k(fn() {{ get(x)? }}) }} }}\n"
    );
    let lam_with = format!(
        "{base}trait Read[a] {{ fn read(x: a) -> Int ! Throw[Error] }}\nfn run_k(k: () -> Int ! Throw[Error]) -> Int ! Throw[Error] {{ k() }}\nimpl Read[Int] {{ fn read(x) -> Int ! Throw[Error] {{ run_k(fn() {{ get(x)? }}) }} }}\n"
    );
    rejects(&lam_no, "E_UNHANDLED_EFFECT");
    rejects(&lam_with, "E_UNHANDLED_EFFECT");

    let local_row_no = format!(
        "{base}trait Read[a] {{ fn read(x: a) -> Int ! Throw[Error] }}\nimpl Read[Int] {{ fn read(x) {{ fn h(y: Int) -> Int ! Throw[Error] {{ get(y)? }}; h(x) }} }}\n"
    );
    let local_row_with = format!(
        "{base}trait Read[a] {{ fn read(x: a) -> Int ! Throw[Error] }}\nimpl Read[Int] {{ fn read(x) -> Int ! Throw[Error] {{ fn h(y: Int) -> Int ! Throw[Error] {{ get(y)? }}; h(x) }} }}\n"
    );
    rejects(&local_row_no, "E_UNHANDLED_EFFECT");
    rejects(&local_row_with, "E_UNHANDLED_EFFECT");

    let local_inferred_no = format!(
        "{base}trait Read[a] {{ fn read(x: a) -> Int ! Throw[Error] }}\nimpl Read[Int] {{ fn read(x) {{ fn h(y: Int) {{ get(y)? }}; h(x) }} }}\nfn main() ! Console {{ let _ = attempt(fn() {{ read(1) }}); () }}\n"
    );
    let local_inferred_with = format!(
        "{base}trait Read[a] {{ fn read(x: a) -> Int ! Throw[Error] }}\nimpl Read[Int] {{ fn read(x) -> Int ! Throw[Error] {{ fn h(y: Int) {{ get(y)? }}; h(x) }} }}\nfn main() ! Console {{ let _ = attempt(fn() {{ read(1) }}); () }}\n"
    );
    let local_ir = ir_body(&local_inferred_no);
    assert!(local_ir.contains("call ToError[Low].to_error"), "{local_ir}");
    assert_eq!(local_ir, ir_body(&local_inferred_with));

    // A `total` impl method sees the `ToError::to_error` call in both the totality check and the termination pass.
    let total_ok_no = format!(
        "{base}trait Read[a] {{ total fn read(x: a) -> Int ! Throw[Error] }}\nimpl Read[Int] {{ total fn read(x) {{ get(x)? }} }}\n"
    );
    let total_ok_with = format!(
        "{base}trait Read[a] {{ total fn read(x: a) -> Int ! Throw[Error] }}\nimpl Read[Int] {{ total fn read(x) -> Int ! Throw[Error] {{ get(x)? }} }}\n"
    );
    let ct_no = ok(&total_ok_no);
    let ct_with = ok(&total_ok_with);
    assert!(ker::termination::check(&ct_no.resolved, &ct_no.typed, &ct_no.sources, false).is_accepted());
    assert!(ker::termination::check(&ct_with.resolved, &ct_with.typed, &ct_with.sources, false).is_accepted());

    let mutual_no = "\
type E = E(Int)
trait Read[a] { total fn read(x: a) -> Int ! Throw[Error] }
impl ToError[E] { total fn to_error(self) { handle { read(1) } { throw(e) => e, return(_) => error::new(\"ok\") } } }
fn get(x: Int) -> Result[Int, E] { Err(E(x)) }
impl Read[Int] { total fn read(x) { get(x)? } }
";
    let mutual_with = "\
type E = E(Int)
trait Read[a] { total fn read(x: a) -> Int ! Throw[Error] }
impl ToError[E] { total fn to_error(self) { handle { read(1) } { throw(e) => e, return(_) => error::new(\"ok\") } } }
fn get(x: Int) -> Result[Int, E] { Err(E(x)) }
impl Read[Int] { total fn read(x) -> Int ! Throw[Error] { get(x)? } }
";
    rejects(mutual_no, "E_DIVERGENCE");
    rejects(mutual_with, "E_DIVERGENCE");
    for src in [mutual_no, mutual_with] {
        let front = driver::load("test.ker", src, &driver::no_loader);
        let c = driver::check_labels_off(front);
        assert!(c.ok(), "labels_off should check:\n{}", c.render());
        let res = ker::termination::check(&c.resolved, &c.typed, &c.sources, true);
        let owners: Vec<&str> = res.objections.iter().map(|o| o.owner_name()).collect();
        assert!(owners.contains(&"Read.read"), "expected Read.read objection, got {owners:?}");
        assert!(owners.contains(&"ToError.to_error"), "expected ToError.to_error objection, got {owners:?}");
    }
}

#[test]
fn trait_default_body_converts_try_at_its_method_row() {
    let base = "\
type Low = Low(Int)
impl ToError[Low] { fn to_error(self) { error::new(\"low\") } }
fn get(x: Int) -> Result[Int, Low] { Ok(x) }
";

    // A trait default body converts `?` at its trait method's written row.
    let with_other_functions = format!(
        "{base}fn log_one() -> Int ! Console {{ 1 }}\ntrait Read[a] {{ fn read(x: a) -> Int ! Throw[Error] {{ get(1)? }} }}\nimpl Read[Int] {{}}\nfn plain() -> Int {{ 1 }}\n"
    );
    let uses_before_definitions = "\
impl Read[Int] {}
trait Read[a] { fn read(x: a) -> Int ! Throw[Error] { get(1)? } }
fn get(x: Int) -> Result[Int, Low] { Ok(x) }
impl ToError[Low] { fn to_error(self) { error::new(\"low\") } }
type Low = Low(Int)
";
    assert_eq!(ok(&with_other_functions).typed.throw_conversions.len(), 1);
    assert_eq!(ok(uses_before_definitions).typed.throw_conversions.len(), 1);

    // The same body as a trait default, as an impl method without a row, and as a `fn` with the row written.
    let as_default = format!(
        "{base}trait Read[a] {{ fn read(x: a) -> Int ! Throw[Error] {{ get(1)? }} }}\nimpl Read[Int] {{}}\nfn main() ! Console {{ let _ = attempt(fn() {{ read(1) }}); () }}\n"
    );
    let as_impl = format!(
        "{base}trait Read[a] {{ fn read(x: a) -> Int ! Throw[Error] }}\nimpl Read[Int] {{ fn read(x) {{ get(1)? }} }}\nfn main() ! Console {{ let _ = attempt(fn() {{ read(1) }}); () }}\n"
    );
    let as_fn = format!(
        "{base}fn read(x: Int) -> Int ! Throw[Error] {{ get(1)? }}\nfn main() ! Console {{ let _ = attempt(fn() {{ read(1) }}); () }}\n"
    );
    for src in [&as_default, &as_impl, &as_fn] {
        let c = ok(src);
        assert_eq!(c.typed.throw_conversions.len(), 1, "expected 1 conversion in:\n{src}");
        let p = lower::lower_program(&c).expect("lowers");
        assert!(p.to_string().contains("call ToError[Low].to_error"), "expected to_error call in IR:\n{}", p);
    }

    // A default body whose trait method has no `Throw[Error]` refuses `?` with `E_UNHANDLED_EFFECT`.
    let def_console = format!(
        "{base}trait Log[a] {{ fn read(x: a) -> Int ! Console {{ get(1)? }} }}\nimpl Log[Int] {{}}\n"
    );
    let c_console = rejects(&def_console, "E_UNHANDLED_EFFECT");
    assert!(diag(&c_console, "E_UNHANDLED_EFFECT").message.contains("only allows the effects it declares"), "{}", c_console.render());

    let def_pure = format!(
        "{base}trait Pure[a] {{ fn read(x: a) -> Int {{ get(1)? }} }}\nimpl Pure[Int] {{}}\n"
    );
    let c_pure = rejects(&def_pure, "E_UNHANDLED_EFFECT");
    assert!(diag(&c_pure, "E_UNHANDLED_EFFECT").message.contains("is declared pure"), "{}", c_pure.render());

    // `?` inside an inner `handle` does not convert into the inner handler's `Throw[Error]`
    // in a trait default body, an impl method without a row, or a `fn` with a written row.
    let inner_pre = "\
type Low = Low(Int)
impl ToError[Low] { fn to_error(self) { error::new(\"low\") } }
fn pending() -> Result[Int, e] { Ok(1) }
fn pure_err() -> Int ! Throw[Error] { 1 }
";
    let inner_body = "handle { var k = fn(g) { g() }; let _ = k(fn() { 1 }); let _ = k(pure_err); let r = pending(); let _ = r?; match r { Ok(_) => true, Err(Low(n)) => n == 1 } } { throw(e) => false }";
    let inner_default = format!(
        "{inner_pre}trait T[a] {{ fn f(x: a) -> Bool ! Console {{ {inner_body} }} }}\nimpl T[Int] {{}}\n"
    );
    let inner_impl = format!(
        "{inner_pre}trait T[a] {{ fn f(x: a) -> Bool ! Console }}\nimpl T[Int] {{ fn f(x) {{ {inner_body} }} }}\n"
    );
    let inner_fn = format!(
        "{inner_pre}fn f(x: Int) -> Bool ! Console {{ {inner_body} }}\n"
    );
    for src in [&inner_default, &inner_impl, &inner_fn] {
        rejects(src, "E_TYPE_MISMATCH");
    }

    let inner_attempt_default = format!(
        "{base}trait T[a] {{ fn f(x: a) -> Result[Int, Error] ! Console {{ with attempt(); get(1)? }} }}\nimpl T[Int] {{}}\n"
    );
    let inner_attempt_impl = format!(
        "{base}trait T[a] {{ fn f(x: a) -> Result[Int, Error] ! Console }}\nimpl T[Int] {{ fn f(x) {{ with attempt(); get(1)? }} }}\n"
    );
    let inner_attempt_fn = format!(
        "{base}fn f(x: Int) -> Result[Int, Error] ! Console {{ with attempt(); get(1)? }}\n"
    );
    for src in [&inner_attempt_default, &inner_attempt_impl, &inner_attempt_fn] {
        rejects(src, "E_UNHANDLED_EFFECT");
    }
}

#[test]
fn a_try_inside_a_check_does_not_convert() {
    // A check (`assert`, `requires`, `ensures`, `invariant`) has no boundary row, so a `?` inside a check does not convert.
    let pre = "\
type Low = Low(Int)
impl ToError[Low] { fn to_error(self) { error::new(\"low\") } }
fn pending() -> Result[Int, e] { Ok(1) }
total fn pure_err() -> Int ! Throw[Error] { 1 }
";
    let check_body = "assert handle { var k = fn(g) { g() }; let _ = k(fn() { 1 }); let _ = k(pure_err); let r = pending(); let _ = r?; match r { Ok(_) => true, Err(Low(n)) => n == 1 } } { throw(e) => false }; 1";
    let in_fn = format!(
        "{pre}fn m(x: Int) -> Int ! Throw[Error] {{ {check_body} }}\n"
    );
    let in_impl = format!(
        "{pre}trait T[a] {{ fn m(x: a) -> Int ! Throw[Error] }}\nimpl T[Int] {{ fn m(x) {{ {check_body} }} }}\n"
    );
    let in_default = format!(
        "{pre}trait T[a] {{ fn m(x: a) -> Int ! Throw[Error] {{ {check_body} }} }}\nimpl T[Int] {{}}\n"
    );
    // The same body as a contract. A contract may not read a `var`, so the closure is bound with `let`.
    let contract_body = "handle { let k = if true { fn(g) { g() } } else { fn(g) { g() } }; let _ = k(fn() { 1 }); let _ = k(pure_err); let r = pending(); let _ = r?; match r { Ok(_) => true, Err(Low(n)) => n == 1 } } { throw(e) => false }";
    let in_requires = format!(
        "{pre}fn m(x: Int) -> Int ! Throw[Error]\n  spec requires {contract_body}\n{{ 1 }}\n"
    );
    for src in [&in_fn, &in_impl, &in_default, &in_requires] {
        rejects(src, "E_TYPE_MISMATCH");
    }
}

#[test]
fn an_error_type_nothing_fixes_settles_at_the_end_of_the_body() {
    // An error type nothing fixes stays open until the end of the body, where it defaults to `Error`.
    let pre = "fn pending() -> Result[Int, e] { Ok(1) }\n";
    let dot_body = "let r = pending(); let v = r?; match r { Ok(_) => v, Err(e) => str::len(e.message()) }";
    let dot_fn = format!("{pre}fn m(x: Int) -> Int ! Throw[Error] {{ {dot_body} }}\n");
    let dot_impl = format!("{pre}trait T[a] {{ fn m(x: a) -> Int ! Throw[Error] }}\nimpl T[Int] {{ fn m(x) {{ {dot_body} }} }}\n");
    let dot_default = format!("{pre}trait T[a] {{ fn m(x: a) -> Int ! Throw[Error] {{ {dot_body} }} }}\nimpl T[Int] {{}}\n");
    for src in [&dot_fn, &dot_impl, &dot_default] {
        rejects(src, "E_NO_METHOD");
    }

    let qual_body = "let r = pending(); let v = r?; match r { Ok(_) => v, Err(e) => str::len(error::message(e)) }";
    let main = "fn main() ! Console { let _ = attempt(fn() { m(1) }); () }\n";
    let qual_fn = format!("{pre}fn m(x: Int) -> Int ! Throw[Error] {{ {qual_body} }}\n{main}");
    let qual_impl = format!("{pre}trait T[a] {{ fn m(x: a) -> Int ! Throw[Error] }}\nimpl T[Int] {{ fn m(x) {{ {qual_body} }} }}\n{main}");
    let qual_impl_row = format!("{pre}trait T[a] {{ fn m(x: a) -> Int ! Throw[Error] }}\nimpl T[Int] {{ fn m(x) -> Int ! Throw[Error] {{ {qual_body} }} }}\n{main}");
    let qual_default = format!("{pre}trait T[a] {{ fn m(x: a) -> Int ! Throw[Error] {{ {qual_body} }} }}\nimpl T[Int] {{}}\n{main}");

    let c_twin = ok(&qual_impl_row);
    for src in [&qual_fn, &qual_impl, &qual_default] {
        let c = ok(src);
        assert_eq!(c.typed.throw_conversions.len(), c_twin.typed.throw_conversions.len(), "{src}");
    }
}

// --- Sized scalars -------------------------------------------------------------

#[test]
fn sized_scalars_are_ordinary_types_with_overflow_aware_ops() {
    ok("fn f(a: I8, b: I16, c: U16, d: U32, e: U64) -> (I8, I16, U16, U32, U64) { (a + a, b * b, c - c, d + 1, e * 2) }\n");
    ok("fn f(x: U32, y: U32) -> Option[U32] { checked_add(x, y) }\nfn g(x: U16, y: U16) -> U16 { saturating_sub(x, y) }\nfn h(x: I8, y: I8) -> I8 { wrapping_mul(x, y) }\n");
    rejects("fn f(x: U16, y: U32) -> U32 { x + y }\n", "E_TYPE_MISMATCH");
    rejects("fn f(x: U64) -> U64 { x + 1.0 }\n", "E_TYPE_MISMATCH");
    rejects("fn f() -> U8 { sqrt(4) }\n", "E_NO_IMPL");
    // They run at their own width (Wave 3).
    assert_eq!(output("fn main() -> Unit ! {Console} { let x: U32 = 7; let y: U8 = 250; println(show((x + 1, wrapping_add(y, 10), saturating_add(y, 10), checked_add(y, 10)))) }\n"), "(8, 4, 255, None)\n");
    // `Int` itself gets checked and saturating arithmetic from the prelude.
    let out = output(
        "fn main() -> Unit ! {Stdout} {\n  println(show(checked_add(9223372036854775807, 1)));\n  println(show(checked_add(40, 2)));\n  println(show(checked_mul(-9223372036854775808, -1)));\n  println(show(saturating_add(9223372036854775807, 5)));\n  println(show(saturating_sub(-9223372036854775808, 5)));\n  println(show(wrapping_add(9223372036854775807, 1)))\n}\n",
    );
    assert_eq!(out, "None\nSome(42)\nNone\n9223372036854775807\n-9223372036854775808\n-9223372036854775808\n");
}

#[test]
fn an_integer_literal_must_fit_its_fixed_width_type() {
    // Refused where the literal is written, in every position, at the value
    // the program means (`-129` is the literal -129).
    for (src, lit) in [
        ("fn f() -> U8 { let x: U8 = 256; x }\n", "256"),
        ("total fn f() -> U8 { let y: U8 = 300; y }\n", "300"),
        ("fn f(x: U8) -> Bool { x < 300 }\n", "300"),
        ("fn f(x: U8) -> Bool { 300 > x }\n", "300"),
        ("fn f(x: I16) -> I16 { x + 40000 }\n", "40000"),
        ("fn f() -> I8 { -129 }\n", "-129"),
        ("fn f() -> I32 { 2147483648 }\n", "2147483648"),
        ("fn g(x: U32) -> U32 { x }\nfn f() -> U32 { g(4294967296) }\n", "4294967296"),
        ("fn f(x: U16 = 65536) -> U16 { x }\n", "65536"),
        ("fn f() -> Array[U8] { [1, 256] }\n", "256"),
        ("struct S { a: I8 }\nfn f() -> S { S { a: 128 } }\n", "128"),
        ("fn f(x: U8) -> Bool requires x != 256 { true }\n", "256"),
        ("fn f() -> I8 { --9223372036854775808 }\n", "--9223372036854775808"),
    ] {
        let c = rejects(src, "E_INT_LITERAL_RANGE");
        let d = diag(&c, "E_INT_LITERAL_RANGE");
        assert_eq!(&src[d.span.start..d.span.end], lit, "{}", c.render());
    }
    assert!(diag(&rejects("fn f(x: U8) -> Bool { x < 300 }\n", "E_INT_LITERAL_RANGE"), "E_INT_LITERAL_RANGE").message.contains("from 0 to 255"));
    // Both ends of every range fit.
    assert_eq!(
        output("fn main() ! Console { let a: I8 = -128; let b: I8 = 127; let c: U8 = 255; let d: I32 = -2147483648; let e: U64 = 9223372036854775807; let f: I8 = -(-127); println(show((a, b, c, d, e, f))) }\n"),
        "(-128, 127, 255, -2147483648, 9223372036854775807, 127)\n"
    );
    // At a type parameter the type is not known where the literal is
    // written: the conversion checks it when it runs.
    ok("fn f(x: a) -> a where Add[a], FromInt[a] { x + 300 }\nfn g(x: U8) -> U8 { f(x) }\n");
}

// --- Row queries -----------------------------------------------------------------

#[test]
fn row_queries_resolve_shadowed_effects_and_expand_aliases_where_declared() {
    // The entry module's own `Stdout` gets an `#id` label; a query names it
    // as the entry module sees it.
    let c = ok("effect Stdout {\n  emit(s: String) -> Unit,\n}\nfn mine() -> Unit ! {Stdout} { emit(\"x\") }\nfn host() -> Unit ! {Stderr} { eprintln(\"x\") }\n");
    let names = |q: &str| -> Vec<String> { ker::tools::query(&c, q, None).unwrap().hits.into_iter().map(|h| h.name).collect() };
    assert_eq!(names("! {Stdout}"), ["mine"]);
    assert_eq!(names("exact ! {Stdout}"), ["mine"]);
    // `Console` names a group: any member matches an `includes` query. Its
    // members are read in the prelude, which declares it, so the entry
    // module's `Stdout` is not one of them.
    assert_eq!(names("! {Console}"), ["host"]);
    assert_eq!(names("subset ! {Console}"), ["host"]);
    assert_eq!(names("subset ! {Stderr}"), ["host"]);
}

// ---------------------------------------------------------------------------
// Wave 2D: gestalt polish

#[test]
fn unused_values_are_errors() {
    // The lost-update bug: values are immutable, so a discarded result is
    // almost always a mistake.
    let c = rejects("fn f(d: Dict[String, Int]) -> Dict[String, Int] {\n  dict::insert(d, \"a\", 1)\n  d\n}\n", "E_UNUSED_VALUE");
    let d = diag(&c, "E_UNUSED_VALUE");
    assert!(d.hint.as_deref().is_some_and(|h| h.contains("let _ = ...")), "{:?}", d.hint);
    rejects("fn f(x: Int) -> Int {\n  x + 1\n  x\n}\n", "E_UNUSED_VALUE");
    ok("fn f(d: Dict[String, Int]) -> Dict[String, Int] {\n  let _ = dict::insert(d, \"a\", 1)\n  d\n}\n");
    // Unit and Never statements are fine.
    ok("fn f() -> Int ! {Console} {\n  println(\"x\")\n  1\n}\n");
    ok("effect Bail { bail(msg: String) -> Never }\nfn f() -> Int ! Bail {\n  bail(\"no\")\n  1\n}\n");
}

#[test]
fn result_names_the_return_value_only_in_ensures() {
    ok("fn f(x: Int) -> Int\n  ensures result > x\n{\n  x + 1\n}\n");
    ok("fn f() -> Int {\n  let result = 3\n  result\n}\n");
    let c = rejects("fn f() -> Int { result }\n", "E_RESULT_OUTSIDE_ENSURES");
    assert!(diag(&c, "E_RESULT_OUTSIDE_ENSURES").hint.as_deref().is_some_and(|h| h.contains("let result")));
    // A parameter named `result` shadows the return value in `ensures`:
    // the postcondition below is about the argument, so it holds.
    let out = output("fn f(result: Int) -> Int\n  ensures result == 5\n{\n  0\n}\n\nfn main() ! Console {\n  println(show(f(5)))\n}\n");
    assert_eq!(out, "0\n");
}

#[test]
fn abort_ops_default_to_never_and_total_fn_is_checked() {
    ok("effect Bail { bail(msg: String) -> Never }\nfn f(x: Int) -> Int ! Bail {\n  if x < 0 { bail(\"negative\") } else { x }\n}\n");
    // `total fn` on trait and impl methods.
    ok("trait Size[a] { total fn size(x: a) -> Int }\nimpl Size[Int] { total fn size(x) { 1 } }\nfn g() -> Int { size(3) }\n");
    // A failed termination proof drops `total` as its repair.
    let src = "pub total fn spin(n: Int) -> Int { spin(n + 1) }\n";
    let c = rejects(src, "E_NOT_TOTAL");
    let r = &diag(&c, "E_NOT_TOTAL").repairs[0];
    assert_eq!((&src[r.start..r.end], r.replacement.as_str()), ("total ", ""));
}

#[test]
fn recursive_groups_mix_annotated_and_inferred_definitions() {
    let src = r#"type Nat = Z | Succ(Nat)
fn f(x) { if false { g(x) } else { x } }
fn g(y: a) -> a { f(y) }
fn both(x, y) { if false { pr(x, y) } else { (y, x) } }
fn pr(x: a, y: b) -> (b, a) { both(x, y) }
fn runs(h) { if false { cb(h) } else { h() } }
fn cb(h: () -> a ! {Diverge | e}) -> a ! {Diverge | e} { runs(h) }
// A callback that calls back into the group takes on its divergence.
pub fn run_hof(k: () -> r ! e) -> r ! e { k() }
fn count(n: Nat) -> Int { run_hof(fn() { match n { Z => 0, Succ(m) => 1 + count(m) } }) }
fn main() ! Console {
  println("{f(1)} {f("hi")} {g(2)} {g("ok")}")
  println("{show(pr(1, "x"))} {show(both([1], 2.5))}")
  println("{cb(fn() { println("in"); 3 })} {runs(fn() { "r" })}")
  println("{count(Succ(Succ(Z)))}")
}
"#;
    ok(src);
    assert_eq!(output(src), "1 hi 2 ok\n(\"x\", 1) (2.5, [1])\nin\n3 r\n2\n");
    // An inferred definition is typed from its own body, as it would be
    // outside the group: the annotated caller does not lend it its types.
    rejects("struct S { val: Int }\nfn ann(n: Int) -> Int { if n <= 0 { 0 } else { unann(S { val: n }, n - 1) } }\nfn unann(x, n) { if n <= 0 { x.val } else { ann(n - 1) } }\n", "E_TYPE_MISMATCH");
    rejects("fn f(x) { if false { g(x) } else { x + 1 } }\nfn g(y: a) -> a { f(y) }\n", "E_TYPE_MISMATCH");
    let c = check("fn f(x) { if false { g(x) } else { x } }\nfn g(y: a) -> a { while true {}; f(y) }\ntotal fn bad() -> Int { f(1) }\n");
    assert!(c.errors().any(|d| d.code == "E_NOT_TOTAL" || d.code == "E_DIVERGENCE"), "{}", c.render());
}

#[test]
fn divergence_reaches_every_use_of_a_mixed_recursive_group() {
    // Both `f` and `g` have `decreases n` so `scc_div == false` at `prepare`;
    // only the annotated peer `g` diverges (via `spin()`).
    // 1. Passing unannotated `f` as a value to a total callback inside `g` must fail.
    let pass_total_in_ann = "\
fn spin() { while true {} }
total fn apply(h: (Int) -> Int) -> Int { h(0) }
fn f(n) decreases n { if n <= 0 { 0 } else { g(n - 1, 0) } }
fn g(n: Int, y: a) -> a decreases n {
  spin()
  let _ = apply(f)
  if n <= 0 { y } else { let _ = f(n - 1); y }
}
";
    let c = check(pass_total_in_ann);
    assert!(c.errors().any(|d| d.code == "E_DIVERGENCE" || d.code == "E_EFFECT_MISMATCH"), "{}", c.render());

    // 2. Unannotated peer `h` returns `f` as a value; `scc_div_uses` must add
    //    `Diverge` to `f`'s value-use row BEFORE `h`'s scheme is generalized,
    //    so a non-total caller passing `h(0)` to a total callback is rejected.
    let return_val_from_unann = "\
fn spin() { while true {} }
total fn apply(cb: (Int) -> Int) -> Int { cb(0) }
fn f(n) decreases n { if n <= 0 { 0 } else { g(n - 1, 0) } }
fn h(n) decreases n { if n <= 0 { f } else { let _ = g(n - 1, 0); f } }
fn g(n: Int, y: a) -> a decreases n {
  spin()
  if n <= 0 { y } else { let _ = h(n - 1)(0); y }
}
fn caller() -> Int {
  let cb = h(0)
  apply(cb)
}
";
    let c = check(return_val_from_unann);
    assert!(c.errors().any(|d| d.code == "E_DIVERGENCE" || d.code == "E_EFFECT_MISMATCH"), "{}", c.render());

    // 3. Same SCC, but `caller` passes `h(0)` to a callback that allows `Diverge`: accepted and runs.
    let return_val_ok = "\
fn spin() { while true {} }
fn apply_div(cb: (Int) -> Int ! Diverge) -> Int ! Diverge { cb(0) }
fn f(n) decreases n { if n <= 0 { 42 } else { g(n - 1, 0) } }
fn h(n) decreases n { if n <= 0 { f } else { let _ = g(n - 1, 0); f } }
fn g(n: Int, y: a) -> a decreases n {
  if false { spin() }
  if n <= 0 { y } else { let _ = h(n - 1)(0); y }
}
fn main() ! Console {
  let cb = h(0)
  println(\"{apply_div(cb)} {g(0, \"ok\")}\")
}
";
    ok(return_val_ok);
    assert_eq!(output(return_val_ok), "42 ok\n");

    // 4. Polymorphic unannotated `f` called at rigid `a` in diverging annotated `g`
    //    AND returned as a value by unannotated `h` (both rigid-leak and scc_div_uses).
    let poly_val_reject = "\
fn spin() { while true {} }
total fn apply2(cb: (Int, Int) -> Int) -> Int { cb(0, 1) }
fn f(n, x) decreases n { if n <= 0 { x } else { g(n - 1, x) } }
fn h(n) decreases n { if n <= 0 { f } else { let _ = g(n - 1, 0); f } }
fn g(n: Int, y: a) -> a decreases n {
  spin()
  if n <= 0 { y } else { let _ = f(n - 1, y); let _ = h(n - 1)(0, 1); y }
}
fn caller() -> Int {
  let cb = h(0)
  apply2(cb)
}
";
    let c = check(poly_val_reject);
    assert!(c.errors().any(|d| d.code == "E_DIVERGENCE" || d.code == "E_EFFECT_MISMATCH"), "{}", c.render());
}

#[test]
fn finally_reads_handler_state_by_name() {
    let src = "effect Tick { tick() -> Unit }\n\nfn count(body: () -> Unit ! {Tick, Console}) -> Int ! Console {\n  handle body() state n = 0 {\n    return(u) => n,\n    tick() => {\n      n += 1\n      resume()\n    }\n    finally => println(\"ticks: {n}\"),\n  }\n}\n\nfn main() ! Console {\n  let _ = count(fn() { tick() })\n}\n";
    ok(src);
    assert_eq!(output(src), "ticks: 1\n");
}

#[test]
fn local_fn_resolves_forward_associated_types_and_checks_projections() {
    let base = "\
trait C[a] { type Item; fn get(self: a) -> Item }
trait Other[a] { type Item; fn oget(self: a) -> Item }
impl C[Int] { type Item = String; fn get(self) = \"hi\" }
impl Other[Int] { type Item = Bool; fn oget(self) = true }
";
    // 1. Forward projection `x: c::Item` before `c: c`, disambiguated by `where C[c]`.
    let good = format!(
        "{base}fn main() ! Console {{\n  fn pick(x: c::Item, c: c) -> c::Item where C[c] = x\n  println(pick(\"ok\", 1))\n}}\n"
    );
    ok(&good);
    assert_eq!(output(&good), "ok\n");

    // 2. Mismatched projected type MUST be rejected (both forward and reversed parameter order).
    let bad_fwd = format!(
        "{base}fn main() -> Int {{\n  fn pick(x: c::Item, c: c) -> c::Item where C[c] = x\n  pick(99, 1)\n}}\n"
    );
    rejects(&bad_fwd, "E_TYPE_MISMATCH");

    let bad_rev = format!(
        "{base}fn main() -> Int {{\n  fn pick(c: c, x: c::Item) -> c::Item where C[c] = x\n  pick(1, 99)\n}}\n"
    );
    rejects(&bad_rev, "E_TYPE_MISMATCH");

    // 3. Local `fn` referencing an enclosing generic function's rigid associated type.
    let nested = format!(
        "{base}fn outer(c: a, v: a::Item) -> a::Item where C[a] {{\n  fn id(x: a::Item) -> a::Item = x\n  id(v)\n}}\nfn main() ! Console {{ println(outer(1, \"nested\")) }}\n"
    );
    ok(&nested);
    assert_eq!(output(&nested), "nested\n");
}

#[test]
fn open_record_givens_ignore_field_order() {
    // Record fields are unordered, so `where Eq[{ y: Int, x: Int | m }]`
    // must satisfy `a == b` for `{ x: Int, y: Int | m }`, and similarly for
    // `Show` and supertrait entailment.
    let src = "\
fn same(a: { x: Int, y: Int | m }, b: { x: Int, y: Int | m }) -> Bool where Eq[{ y: Int, x: Int | m }] = a == b
fn main() ! Console { println(show(same({ x: 1, y: 2, z: 3 }, { x: 1, y: 2, z: 3 }))) }
";
    ok(src);
    assert_eq!(output(src), "true\n");

    let show_src = "\
fn render(a: { x: Int, y: Int | m }) -> String where Show[{ y: Int, x: Int | m }] = show(a)
fn main() ! Console { println(render({ x: 1, y: 2 })) }
";
    ok(show_src);

    let super_src = "\
struct Wrap[a] { v: a }
trait Sup[a] { fn sup(self: a) -> Int }
impl Sup[Wrap[a]] where Eq[a] { fn sup(self) { 1 } }
trait Sub[a]: Sup[a] { fn sub(self: a) -> Int }
impl Sub[Wrap[{ x: Int, y: Int | m }]] where Eq[{ y: Int, x: Int | m }] { fn sub(self) { 1 } }
";
    ok(super_src);
}

#[test]
fn a_type_parameter_named_like_a_module_projects_its_associated_type() {
    // 1. Type parameter sharing a prelude sub-module name (`list`, `str`).
    let src = r#"trait B[c] { type Item; fn u(self: c) -> Item }
impl B[Int] { type Item = String; fn u(self) { "ok" } }
fn f(x: list) -> list::Item where B[list] { u(x) }
fn main() ! Console { println(f(1)) }
"#;
    ok(src);
    assert_eq!(output(src), "ok\n");

    // 2. Type parameter sharing an imported user module name (`c`).
    let loader = driver::memory_loader(vec![("c.ker".into(), "pub fn dummy() -> Int { 1 }\n".into())]);
    let c_mod = driver::check(driver::load(
        "main.ker",
        "use c\ntrait B[a] { type Item; fn u(self: a) -> Item }\nfn f(x: c) -> c::Item where B[c] { u(x) }\n",
        &loader,
    ));
    assert!(c_mod.ok(), "imported module `c` must not block type param `c::Item`:\n{}", c_mod.render());
    // The type parameter is nearer than the module, even one with a type `Item`.
    let loader = driver::memory_loader(vec![("c.ker".into(), "pub type Item = Thing(Int)\n".into())]);
    let c_item = driver::check(driver::load(
        "main.ker",
        "use c\nfn first(xs: c) -> Option[c::Item] where Iterable[c] {\n  for x in xs { return Some(x) }\n  None\n}\nfn g() -> Option[Int] { first([1]) }\n",
        &loader,
    ));
    assert!(c_item.ok(), "type param `c` must shadow module `c` in `c::Item`:\n{}", c_item.render());

    // 3. Negative control: unknown type on a module that is NOT a type param in scope still fails E_UNKNOWN_TYPE.
    rejects("fn bad(x: list::NonExistent) -> Int { 0 }\n", "E_UNKNOWN_TYPE");
}

#[test]
fn contracts_cannot_resume_through_an_operator() {
    let h = |clause: &str| {
        format!(
            "effect E {{ ctl op() -> Int }}
struct Hook {{ f: total () -> Int }}
impl Eq[Hook] {{ total fn eq(a: Hook, b: Hook) -> Bool {{ let _ = (a.f)(); true }} }}
impl Neg[Hook] {{ total fn neg(a: Hook) -> Hook {{ let _ = (a.f)(); a }} }}
impl Display[Hook] {{ total fn display(a: Hook) -> String {{ let _ = (a.f)(); \"\" }} }}
fn main() ! Console {{
  let v = handle {{ op() }} {{ op() => {{ {clause} }} }}
  println(show(v))
}}
"
        )
    };
    // The closure can't be total: a second call would resume twice.
    for check in ["h == h", "{ let _ = -h; true }", "{ let _ = \"{h}\"; true }"] {
        rejects(&h(&format!("let h = Hook {{ f: fn() {{ resume(1) }} }}; assert {check}; resume(2)")), "E_DIVERGENCE");
    }
    let src = h("let h = Hook { f: fn() { 1 } }; assert h == h; let (f, k) = (fn() { 1 }, resume); assert f() == 1; k(42)");
    ok(&src);
    assert_eq!(output(&src), "42\n");
}

#[test]
fn contracts_laws_and_asserts_have_no_bare_control_flow() {
    let ping = |law: &str| format!("effect Ping {{\n  ping(x: Int) -> Int\n  {law}\n}}\n");
    let refused: Vec<(String, &str)> = vec![
        ("fn h(x: Int) -> Int requires { if x < 0 { return false }; true } { x }\n".into(), "E_RETURN_OUTSIDE_FN"),
        ("fn h(x: Int) -> Int ensures { return true } { x }\n".into(), "E_RETURN_OUTSIDE_FN"),
        ("trait Mon[a] {\n  fn op(x: a, y: a) -> a\n  law comm(x: a, y: a) { if true { return true }; op(x, y) == op(y, x) }\n}\n".into(), "E_RETURN_OUTSIDE_FN"),
        ("trait T[a] {\n  fn id(x: a) -> a\n  law sneaky(x: a) requires { return true } { false }\n}\n".into(), "E_RETURN_OUTSIDE_FN"),
        ("trait T[a] {\n  fn id(x: a) -> a\n  law eq(x: a) { return true; id(x) } == { x }\n}\n".into(), "E_RETURN_OUTSIDE_FN"),
        ("effect Cell {\n  get() -> Int,\n  put(x: Int) -> Unit,\n  law put_get(x: Int) { put(x); get() } == { put(x); return x }\n}\n".into(), "E_RETURN_OUTSIDE_FN"),
        (ping("law bool_req(x: Int) requires { return true } { let _ = ping(x); false }"), "E_RETURN_OUTSIDE_FN"),
        (ping("law bool_body(x: Int) { let _ = ping(x); return true; false }"), "E_RETURN_OUTSIDE_FN"),
        (ping("law equiv_lhs(x: Int) { return 0; ping(x) } == { 0 }"), "E_RETURN_OUTSIDE_FN"),
        (ping("law equiv_rhs(x: Int) { 0 } == { return 0; ping(x) }"), "E_RETURN_OUTSIDE_FN"),
        ("fn pick(x: Int) -> Int {\n  assert { if x > 0 { return 1 }; true }\n  2\n}\n".into(), "E_RETURN_OUTSIDE_FN"),
        ("fn f() {\n  for i in range(0, 3) { assert { if i == 1 { break }; true } }\n}\n".into(), "E_BREAK_OUTSIDE_LOOP"),
        ("fn f() {\n  for i in range(0, 3) { assert { if i == 1 { continue }; true } }\n}\n".into(), "E_BREAK_OUTSIDE_LOOP"),
    ];
    for (src, code) in &refused {
        let c = rejects(src, code);
        // An `assert` sits inside a function body or loop, so the message
        // says why the jump can't reach it.
        if src.contains("assert") {
            let m = &diag(&c, code).message;
            assert!(m.contains("can't leave an `assert`"), "{m}");
        }
    }
    // A function written inside one starts a new body, where `return` is fine.
    ok("fn h(x: Int) -> Int spec requires { let f = fn(y: Int) { if y < 0 { return false }; true }; f(x) } { x }\n");
    ok(&ping("law via_lambda(x: Int) {\n    let f = fn(y: Int) { return y }\n    fn g(y: Int) -> Int { return y }\n    ping(f(x)) == ping(g(x))\n  }"));
    ok("fn pick(x: Int) -> Int {\n  assert { let f = fn(y: Int) { if y > 0 { return true }; false }; f(x) }\n  2\n}\n");
}

#[test]
fn try_converts_associated_error_type_via_to_error() {
    // 1. Direct `?` on trait method returning `Result[a, DecodeErr]` + unannotated `let`.
    let src = r#"trait Decode[a] {
  type DecodeErr
  fn decode(s: String) -> Result[a, DecodeErr]
}
struct Cfg { port: Int }
impl Decode[Cfg] {
  type DecodeErr = String
  fn decode(s: String) -> Result[Cfg, String] {
    if s == "ok" { Ok(Cfg { port: 80 }) } else { Err("bad") }
  }
}
fn load(s: String) -> Cfg ! Throw[Error] { decode(s)? }
fn load_let(s: String) -> Cfg ! Throw[Error] {
  let c = decode(s)?
  c
}
fn main() ! Console {
  println(show(attempt(fn() { load("ok") })))
  println(show(attempt(fn() { load("no") })))
  println(show(attempt(fn() { load_let("no") })))
}
"#;
    ok(src);
    assert_eq!(output(src), "Ok(Cfg { port: 80 })\nErr(Error(\"bad\"))\nErr(Error(\"bad\"))\n");

    // 2. Associated error type that is itself `Error`.
    let same_err = r#"trait Decode[a] {
  type DecodeErr
  fn decode(s: String) -> Result[a, DecodeErr]
}
struct Cfg { port: Int }
impl Decode[Cfg] {
  type DecodeErr = Error
  fn decode(s: String) -> Result[Cfg, Error] {
    if s == "ok" { Ok(Cfg { port: 80 }) } else { Err(to_error("boom")) }
  }
}
fn load(s: String) -> Cfg ! Throw[Error] { decode(s)? }
fn main() ! Console {
  println(show(attempt(fn() { load("no") })))
}
"#;
    ok(same_err);
    assert_eq!(output(same_err), "Err(Error(\"boom\"))\n");

    // 3. Negative control: associated error type without `ToError` impl is rejected.
    let no_impl = r#"trait Decode[a] {
  type DecodeErr
  fn decode(s: String) -> Result[a, DecodeErr]
}
struct Cfg { port: Int }
struct RawErr { code: Int }
impl Decode[Cfg] {
  type DecodeErr = RawErr
  fn decode(s: String) -> Result[Cfg, RawErr] { Err(RawErr { code: 1 }) }
}
fn load(s: String) -> Cfg ! Throw[Error] { decode(s)? }
"#;
    rejects(no_impl, "E_NO_IMPL");
}

#[test]
fn boundary_converts_an_error_type_not_yet_known() {
    // `?` before and after the error type settles converts the same way;
    // a partly annotated function generalizes over `ToError[e]`; an error
    // type nothing settles is `Error`.
    let src = r#"fn pending() -> Result[Int, e] { Ok(1) }
fn later() -> Int ! Throw[Error] {
  var r = pending()
  let v = r?
  r = Err("late")
  v + r?
}
fn sooner() -> Int ! Throw[Error] {
  var r = pending()
  r = Err("soon")
  let v = r?
  v + r?
}
fn load(r) -> Int ! Throw[Error] { r? }
fn never() -> Int ! Throw[Error] { pending()? }
fn main() ! Console {
  println(show(attempt(fn() { later() })))
  println(show(attempt(fn() { sooner() })))
  println(show(attempt(fn() { load(Err("no")) })))
  println(show(attempt(fn() { load(Ok(3)) })))
  println(show(attempt(fn() { never() })))
}
"#;
    assert_eq!(output(src), "Err(Error(\"late\"))\nErr(Error(\"soon\"))\nErr(Error(\"no\"))\nOk(3)\nOk(1)\n");

    let no_impl = r#"fn pending() -> Result[Int, e] { Ok(1) }
fn load() -> Int ! Throw[Error] {
  var r = pending()
  let v = r?
  r = Err(true)
  v
}
"#;
    let c = rejects(no_impl, "E_NO_IMPL");
    assert!(diag(&c, "E_NO_IMPL").message.contains("ToError[Bool]"), "{}", c.render());
}

#[test]
fn trait_associated_types_shadow_prelude_types() {
    // Associated types named `Error`, `Cursor`, `Fin` take precedence
    // over prelude types inside their trait declaration.
    let src = r#"trait Parser[a] {
  type Error
  type Cursor
  type Fin
  fn parse_val(self: a) -> Error
  fn init_cursor(self: a) -> Cursor
  fn finish(self: a, c: Cursor) -> Fin
}

impl Parser[Int] {
  type Error = String
  type Cursor = Int
  type Fin = Bool
  fn parse_val(self: Int) -> String { "bad" }
  fn init_cursor(self: Int) -> Int { self + 1 }
  fn finish(self: Int, c: Int) -> Bool { c > self }
}

fn main() ! Console {
  let c = init_cursor(10)
  println("{parse_val(10)} {c} {finish(10, c)}")
}
"#;
    ok(src);
    assert_eq!(output(src), "bad 11 true\n");
}

#[test]
fn trait_default_method_body_can_name_associated_types() {
    // A trait's own (and supertrait's) associated types and type param
    // are in scope in default method bodies, including when shadowing prelude types.
    let src = r#"trait Bag[c] {
  type Elem
  type Error
  fn take_one(self: c) -> Option[Elem]
  fn err_val(self: c) -> Error

  fn take_pair(self: c) -> Array[Elem] {
    let me: c = self
    var out: Array[Elem] = []
    match take_one(me) {
      None => out,
      Some(x) => out.push(x),
    }
  }

  fn get_err(self: c) -> Array[Error] {
    let e: Error = err_val(self)
    [e]
  }
}

struct Box1 { v: Int }
impl Bag[Box1] {
  type Elem = Int
  type Error = String
  fn take_one(self: Box1) -> Option[Int] { Some(self.v) }
  fn err_val(self: Box1) -> String { "oops" }
}

fn main() ! Console {
  let b = Box1 { v: 7 }
  println("{show(take_pair(b))} {show(get_err(b))}")
}
"#;
    ok(src);
    assert_eq!(output(src), "[7] [\"oops\"]\n");
}

/// A mismatch against an abstract associated type, or between a named type
/// and the record type field access infers, says what to write, and what it
/// says compiles.
#[test]
fn mismatch_hints_for_projections_and_records_work_when_followed() {
    let plain = "trait It[c] {\n  type Item\n  fn one(x: c) -> Item\n}\nfn needs_int(x: c) -> Int where It[c, Item = Int] {\n  one(x)\n}\nfn only_plain(x: c) -> Int where It[c] {\n  needs_int(x)\n}\n";
    let c = rejects(plain, "E_TYPE_MISMATCH");
    assert!(diag(&c, "E_TYPE_MISMATCH").hint.as_deref().is_some_and(|h| h.contains("`It[c, Item = Int]`")), "{}", c.render());
    ok(&plain.replace("where It[c] {", "where It[c, Item = Int] {"));

    let record = "struct Item { qty: Int }\nfn total(xs) { var s = 0; for x in xs { s += x.qty }; s }\nfn main() ! Console { println(show(total([Item { qty: 2 }]))) }\n";
    let c = rejects(record, "E_TYPE_MISMATCH");
    assert!(diag(&c, "E_TYPE_MISMATCH").hint.as_deref().is_some_and(|h| h.contains("`Item` is not a record") && h.contains("`: Array[Item]`")), "{}", c.render());
    ok(&record.replace("fn total(xs)", "fn total(xs: Array[Item])"));
    ok(&record.replace("Item { qty: 2 }", "{ qty: 2 }"));
}

// ---------------------------------------------------------------------------
// Instance selection: one matcher, every obligation of the chosen impl

#[test]
fn associated_type_equalities_of_a_chosen_impl_are_proved() {
    let c_int = "trait C[a] { type Item; total fn get(self: a) -> Item }\nimpl C[Int] { type Item = String; total fn get(self) = \"hi\" }\nstruct W[t] { x: t }\n";
    // A supertrait's impl needing `Item = Int` is not entailed by a bare `C[t]`.
    rejects(
        "trait C[a] { type Item; fn get(self: a) -> Item }\nimpl C[Int] { type Item = String; fn get(self) = \"hi\" }\nstruct W[t] { x: t }\n\
         trait Sup[a] { fn value(self: a) -> Int }\nimpl Sup[W[t]] where C[t, Item = Int] { fn value(self) = get(self.x) }\n\
         trait Sub[a]: Sup[a] { fn sub(self: a) -> Int }\nimpl Sub[W[t]] where C[t] { fn sub(self) = 0 }\n",
        "E_MISSING_SUPERTRAIT_IMPL",
    );
    // Interpolation through a hand-written `Show` needs its `Item = Int`.
    rejects(
        &format!("{c_int}impl Show[W[t]] where C[t, Item = Int] {{ total fn show(self) = show(get(self.x) + 1) }}\nfn main() ! Console {{ let w = W {{ x: 1 }}; println(\"{{w}}\") }}\n"),
        "E_TYPE_MISMATCH",
    );
    // ... and its ordinary bounds.
    rejects(
        "trait C[a] { total fn val(self: a) -> String }\nstruct W[t] { x: t }\nimpl Show[W[t]] where C[t] { total fn show(self) = val(self.x) }\nfn main() ! Console { let w = W { x: 1 }; println(\"{w}\") }\n",
        "E_NO_IMPL",
    );
    // A user trait's projection on a cursor means that trait's impl.
    rejects(
        "trait C[a] { type Item; fn get(self: a) -> Item }\nimpl C[Cursor[Array[Int]]] { type Item = String; fn get(self) = \"hi\" }\nfn main() ! Console { let x: Int = get(iter([1])); println(show(x + 1)) }\n",
        "E_TYPE_MISMATCH",
    );
    // The cursor of a `Dict` or `Set` walks the array it snapshots.
    let src = "fn main() ! Console {\n  let d = [\"a\": 1]\n  let c: Cursor[Array[(String, Int)]] = iter(d)\n  match next(c) { Some((kv, _)) => println(show(kv)), None => println(\"none\") }\n  let s: Cursor[Array[Int]] = iter(set::from_array([2]))\n  match next(s) { Some((x, _)) => println(show(x)), None => println(\"none\") }\n}\n";
    assert_eq!(output(src), "(\"a\", 1)\n2\n");
}

#[test]
fn a_repeated_generic_slot_matches_only_an_equal_row() {
    let first = "trait C[t] { type Item; fn value(self: t) -> Item }\nimpl C[({ x: Int | r }, { y: Int | r })] { type Item = String; fn value(self) = \"bad\" }\n";
    let second = "impl C[({ x: Int }, { y: Int, z: Bool })] { type Item = Int; fn value(self) = 2 }\n";
    let main = "fn main() ! Console { let i: Int = value(({ x: 1 }, { y: 2, z: true })); println(show(i + 1)) }\n";
    assert_eq!(output(&format!("{first}{second}{main}")), "3\n");
    let swapped = format!("trait C[t] {{ type Item; fn value(self: t) -> Item }}\n{second}impl C[({{ x: Int | r }}, {{ y: Int | r }})] {{ type Item = String; fn value(self) = \"bad\" }}\n{main}");
    assert_eq!(output(&swapped), "3\n");
    // Rows are compared without regard to label order.
    assert_eq!(output(&format!("{first}{main}").replace("{ y: 2, z: true }", "{ y: 2 }").replace("let i: Int", "let i: String").replace("show(i + 1)", "i")), "bad\n");
}

#[test]
fn a_specialized_override_needs_no_more_than_the_derived_instance() {
    let base = "trait C[a] { total fn val(self: a) -> String }\nstruct W[t] { x: t }\n";
    let c = rejects(
        &format!("{base}impl Show[W[Option[t]]] where C[t] {{\n  total fn show(self) = match self.x {{ Some(v) => val(v), None => \"\" }}\n}}\n"),
        "E_SPECIALIZED_IMPL_BOUND",
    );
    assert!(diag(&c, "E_SPECIALIZED_IMPL_BOUND").message.contains("C[t]"), "{}", c.render());
    // An associated-type equality counts as a bound.
    rejects(
        "trait C[a] { type Item; total fn get(self: a) -> Item }\nimpl C[Int] { type Item = String; total fn get(self) = \"hi\" }\nstruct W[t] { x: t }\nstruct Pair[t] { x: t }\n\
         impl Show[W[Pair[t]]] where C[t, Item = Int] { total fn show(self) = show(get(self.x.x) + 1) }\n",
        "E_SPECIALIZED_IMPL_BOUND",
    );
    // What the derived instance already needs is fine, and a generic caller
    // that relies on it reaches the override.
    let src = format!(
        "{base}impl Show[W[Option[t]]] where Show[t] {{\n  total fn show(self) = match self.x {{ Some(v) => \"some \" ++ show(v), None => \"none\" }}\n}}\n\
         fn render(w: W[a]) -> String where Show[a] = show(w)\nfn main() ! Console {{ println(render(W {{ x: Some(1) }})); println(render(W {{ x: 2 }})) }}\n"
    );
    assert_eq!(output(&src), "some 1\nW { x: 2 }\n");
    // An override for every instantiation may ask for more.
    ok(&format!("{base}impl Show[W[t]] where C[t] {{ total fn show(self) = val(self.x) }}\n"));
}

#[test]
fn local_generic_functions_carry_their_bounds_to_each_use() {
    let src = "trait C[a] { type Item; fn get(self: a) -> Item }\nimpl C[Int] { type Item = String; fn get(self) = \"hi\" }\nimpl C[Bool] { type Item = Int; fn get(self) = 1 }\n\
               fn main() ! Console {\n  fn pick(x: c::Item, c: c) -> c::Item where C[c] = x\n  println(pick(\"ok\", 1))\n  println(show(pick(5, true)))\n}\n";
    assert_eq!(output(src), "ok\n5\n");
    // The projection in the signature is the one the bound selects.
    rejects("trait C[a] { type Item; fn get(self: a) -> Item }\nimpl C[Int] { type Item = String; fn get(self) = \"hi\" }\n\
             fn main() ! Console {\n  fn pick(x: c::Item, c: c) -> c::Item where C[c] = x\n  println(show(pick(5, 1) + 1))\n}\n", "E_TYPE_MISMATCH");
    let src = "fn outer(n: Int) -> String {\n  fn inner(x: a) -> String where Show[a] { show(x) ++ \"!\" }\n  inner(n) ++ inner(\"s\")\n}\nfn main() ! Console { println(outer(3)) }\n";
    assert_eq!(output(src), "3!\"s\"!\n");
    // A body's own constraint generalizes like a written bound.
    let src = "fn main() ! Console {\n  fn twice(x) { show(x) ++ show(x) }\n  println(twice(1) ++ twice(true))\n}\n";
    assert_eq!(output(src), "11truetrue\n");
    // Each use must meet the bound.
    rejects("fn outer() -> String {\n  fn inner(x: a) -> String where Show[a] = \"\"\n  inner(fn() { 1 })\n}\n", "E_NO_IMPL");
    rejects("fn outer2(y: b) -> String where Eq[b] {\n  fn inner2(x: c) -> Bool where Ord[c] { x < x }\n  show(inner2(y))\n}\n", "E_MISSING_BOUND");
}

#[test]
fn a_local_fn_that_names_a_generic_function_keeps_what_its_use_asks() {
    // `it` and `cnt` ask what their collection iterates as, which a local
    // `fn` naming them (directly, or through a `let`) carries to its uses.
    let src = "fn it(xs) { iter(xs) }\nfn cnt(xs) { var n = 0\n  for _ in xs { n = n + 1 }\n  n }\n\
               fn main() ! Console {\n  fn loc(xs) { it }\n  let f = loc(1)\n  let _ = f([1, 2])\n  fn len_of(xs) { let h = cnt\n  h(xs) }\n  println(show(len_of([1, 2, 3])))\n}\n";
    assert_eq!(output(src), "3\n");
}

#[test]
fn an_inferred_definition_in_a_recursive_group_gets_its_own_bounds() {
    let src = "fn f(x) { if false { g(x) } else { show(x) } }\nfn g(y: a) -> String where Show[a] = f(y)\nfn main() ! Console { println(g(1)); println(g(\"hi\")) }\n";
    assert_eq!(output(src), "1\n\"hi\"\n");
    for order in [
        "fn f(x: a, n: Int) -> String where Show[a] {\n  if n == 0 { show(x) } else { g(x, n - 1) }\n}\nfn g(x, n) { f(x, n) }\n",
        "fn g(x, n) { f(x, n) }\nfn f(x: a, n: Int) -> String where Show[a] {\n  if n == 0 { show(x) } else { g(x, n - 1) }\n}\n",
    ] {
        assert_eq!(output(&format!("{order}fn main() ! Console {{ println(f(3, 2) ++ g(\"hi\", 2)) }}\n")), "3\"hi\"\n");
    }
    // Used at two types inside the group.
    let src = "fn f(x: a, n: Int) -> String where Show[a] {\n  if n == 0 { show(x) } else { g(x, n - 1) ++ g(true, 0) }\n}\nfn g(x, n) { if n == 1 { show(x) } else { f(x, n) } }\nfn main() ! Console { println(f(3, 1)) }\n";
    assert_eq!(output(src), "3true\n");
}

#[test]
fn impls_are_told_apart_without_effects_and_must_fit_them_where_used() {
    // Impls for the pure instance only; an impl for the effectful inner
    // type does not make the outer one comparable.
    let types = "struct Wrap[a] { f: a }\nstruct Mid[a] { x: a }\nstruct Outer { m: Mid[Wrap[() -> Int ! Console]] }\n\
impl Eq[Mid[Wrap[() -> Int ! {}]]] { total fn eq(self: Mid[Wrap[() -> Int ! {}]], other: Mid[Wrap[() -> Int ! {}]]) -> Bool { (self.x.f)() == (other.x.f)() } }\n\
impl Show[Mid[Wrap[() -> Int ! {}]]] { total fn show(self) = \"pure\" }\n\
impl Eq[Wrap[() -> Int ! Console]] { total fn eq(self: Wrap[() -> Int ! Console], other: Wrap[() -> Int ! Console]) -> Bool { false } }\n";
    let pure = format!("{types}fn main() ! Console {{\n  let m = Mid {{ x: Wrap {{ f: fn() {{ 1 }} }} }}\n  println(show(m == m))\n  println(show([m]))\n  println(show([m] == [m] and (m, 1) == (m, 2)))\n}}\n");
    assert_eq!(output(&pure), "true\n[pure]\nfalse\n");
    let uses = ["show(m == m)", "show(m)", "\"{m}\"", "show([m])", "show([m] == [m])", "show((m, 1) == (m, 1))", "show(Outer { m })", "show(Outer { m } == Outer { m })"];
    for use_ in uses {
        let src = format!("{types}fn main() ! Console {{\n  let f: () -> Int ! Console = fn() {{ println(\"RAN\"); 1 }}\n  let m = Mid {{ x: Wrap {{ f }} }}\n  println({use_})\n}}\n");
        let c = check(&src);
        assert!(codes(&c).iter().any(|x| x == "E_NO_IMPL" || x == "E_NOT_COMPARABLE"), "{use_}:\n{}", c.render());
    }
}

#[test]
fn an_irrefutable_unguarded_arm_is_a_catch_all() {
    let n = 60;
    let params: Vec<String> = (0..n).map(|i| format!("b{i}: Bool")).collect();
    let mut src = format!("fn f({}) -> Int {{\n  match ({}) {{\n", params.join(", "), (0..n).map(|i| format!("b{i}")).collect::<Vec<_>>().join(", "));
    // Clauses of a random-looking 3-SAT instance, then `(_, ..., _)`.
    let mut seed = 7u64;
    for _ in 0..300 {
        let mut cols = vec!["_"; n];
        for _ in 0..3 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = (seed >> 33) as usize % n;
            cols[v] = if seed & (1 << 20) == 0 { "true" } else { "false" };
        }
        src.push_str(&format!("    ({}) => 1,\n", cols.join(", ")));
    }
    src.push_str(&format!("    ({}) => 0,\n  }}\n}}\n", vec!["_"; n].join(", ")));
    let c = check(&src);
    assert!(!codes(&c).iter().any(|x| x == "E_MATCH_TOO_COMPLEX" || x == "E_NONEXHAUSTIVE"), "{}", c.render());
}

#[test]
fn a_projection_without_a_bound_names_every_trait_that_has_the_type() {
    let c = rejects("fn firstish(c: c, d: c::Item) -> c::Item = d\n", "E_MISSING_BOUND");
    let shown = c.render();
    assert!(shown.contains("`where Iterable[c]`") && shown.contains("`where Iterator[c]`"), "{shown}");
}

#[test]
fn an_impl_for_a_closed_record_does_not_answer_for_an_open_one() {
    let types = "trait T[a] { type Out  fn t(self: a) -> Out }\nstruct W[a] { v: a }\n\
impl T[W[{x: Int}]] { type Out = Int  fn t(self) { 5 } }\nimpl T[W[{x: Int, y: String}]] { type Out = String  fn t(self) { \"both\" } }\n";
    let src = format!("{types}fn main() ! Console {{ println(show(t(W {{ v: {{x: 1}} }}))); println(t(W {{ v: {{x: 1, y: \"s\"}} }})) }}\n");
    assert_eq!(output(&src), "5\nboth\n");
    rejects(&format!("{types}fn f(a: {{x: Int | r}}) -> Int {{ t(W {{ v: a }}) + 1 }}\n"), "E_NO_IMPL");
    // A derivable trait takes the derived instance there, which asks it of
    // the rest of the record too.
    let eq = "struct W[a] { v: a }\nimpl Eq[W[{x: Int}]] { fn eq(a, b) { a.v.x == b.v.x } }\n";
    rejects(&format!("{eq}fn same(a: {{x: Int | r}}, b: {{x: Int | r}}) -> Bool {{ W {{ v: a }} == W {{ v: b }} }}\n"), "E_MISSING_BOUND");
}

#[test]
fn an_impl_for_any_effects_serves_functions_generic_in_effects() {
    let types = "trait Named[a] { fn name(self: a) -> String }\nstruct Job[a] { label: String, work: a }\n";
    let any = "impl Named[Job[() -> b ! e]] { fn name(self) { self.label } }\n";
    let timed = "fn timed(j: Job[() -> b ! e]) -> b ! {Console | e} { println(\"start {name(j)}\")\n (j.work)() }\n";
    // `quick` has no annotation: naming the job does not fix its effects.
    let quick = "fn quick(f) { println(name(Job { label: \"quick\", work: f }))\n f() }\n";
    let main = "fn main() ! Console {\n  println(show(timed(Job { label: \"add\", work: fn() { 1 + 2 } })))\n  quick(fn() { println(\"hi\") })\n}\n";
    assert_eq!(output(&format!("{types}{any}{timed}{quick}{main}")), "start add\n3\nquick\nhi\n");
    // The tail of the impl's row stands for whatever the row has besides one
    // `Throw[String]`, wherever that is in the row.
    let throws = "impl Named[Job[() -> Int ! {Throw[String] | e}]] { fn name(self) { self.label } }\n\
fn g() -> Int ! {Throw[Int], Throw[String]} { throw(\"x\") }\nfn main() ! Console { println(name(Job { label: \"g\", work: g })) }\n";
    assert_eq!(output(&format!("{types}{throws}")), "g\n");
    let pure = "impl Named[Job[() -> b ! {}]] { fn name(self) { self.label } }\n";
    rejects(&format!("{types}{pure}{timed}"), "E_NO_IMPL");
    // Nothing fixes the effects of `fn() { x }`, which is no reason for `f`
    // not to be generic in `x`: the type of `x` picks the impl at each use.
    let kept = "struct P[a, b] { a: a, b: b }\nimpl Named[P[() -> c ! e, Int]] { fn name(self) { \"int\" } }\n\
impl Named[P[() -> c ! e, String]] { fn name(self) { \"string\" } }\nfn f(x) { name(P { a: fn() { x }, b: x }) }\n\
fn main() ! Console { println(f(1))\n println(f(\"s\")) }\n";
    assert_eq!(output(&format!("{types}{kept}")), "int\nstring\n");
}

#[test]
fn a_top_level_let_settles_its_own_type() {
    // Each row: a `let` whose value leaves a type unknown, what the message
    // calls unknown, what the hint shows, and the declaration it leads to.
    let rows = [
        ("let empty = []", "`a`", "`let empty: Array[Int] = []`", "let empty: Array[Int] = []"),
        ("let none = None", "`a`", "`let none: Option[Int] = None`", "let none: Option[Int] = None"),
        ("let both = ([], None)", "`a` and `b`", "`let both: (Array[Int], Option[Int]) = ([], None)`", "let both: (Array[Int], Option[Int]) = ([], None)"),
        ("let z = tensor::zeros()", "`a` and `b`", "`let z: Tensor[Float, Fin[3]] = tensor::zeros()`", "let z: Tensor[Float, Fin[3]] = tensor::zeros()"),
        ("let z: Tensor[Float, _] = tensor::zeros()", "`a`", "`let z: Tensor[Float, Fin[3]] = tensor::zeros()`", "let z: Tensor[Float, Fin[3]] = tensor::zeros()"),
        ("let same = fn(x) { x }", "`a`", "Write it as a function, `fn same(x) { x }`, which works at many types", "fn same(x) { x }"),
        ("let get_x = fn(r) { r.x + 1 }", "the rest of the record (`e`)", "`fn get_x(r) { r.x + 1 }`", "fn get_x(r) { r.x + 1 }"),
        (
            "let twice = fn(x) {\n  let y = x\n  (y, y)\n}",
            "`a`",
            "`fn twice(x) { ... }`",
            "fn twice(x) {\n  let y = x\n  (y, y)\n}",
        ),
        ("let fs = [fn(r) { r.x + 1 }]", "the rest of the record (`e`)", "`let fs: Array[({x: Int}) -> Int] = [fn(r) { r.x + 1 }]`", "let fs: Array[({x: Int}) -> Int] = [fn(r) { r.x + 1 }]"),
    ];
    let main = "\nfn main() ! Console { println(\"ok\") }\n";
    for (decl, unknown, hint, repaired) in rows {
        let c = check(&format!("{decl}{main}"));
        assert_eq!(codes(&c), ["E_UNSETTLED_LET"], "{}", c.render());
        let d = diag(&c, "E_UNSETTLED_LET");
        assert!(d.message.contains(&format!("its value doesn't settle {unknown}.")), "{}", c.render());
        assert!(d.hint.as_ref().is_some_and(|h| h.contains(hint)), "{}", c.render());
        assert_eq!(output(&format!("{repaired}{main}")), "ok\n");
    }
    // A use elsewhere doesn't settle it, in any order.
    let (empty, g) = ("let empty = []\n", "fn g() -> Int { len(empty ++ [1]) }\n");
    for order in [[empty, g], [g, empty]] {
        rejects(&format!("{}{main}", order.concat()), "E_UNSETTLED_LET");
    }
    // The value, the default of a number literal or the annotation settles
    // these, and unknown effects leave no type unknown.
    let settled = "let inc = fn(x) { x + 1 }\nlet k = fn() { 1 }\nlet call: (() -> Int) -> Int = fn(f) { f() }\nlet xs = [1, 2]\nlet empty: Array[String] = []\n\
fn main() ! Console { println(\"{inc(1)} {k()} {call(fn() { 4 })} {len(xs)} {len(empty)}\") }\n";
    assert_eq!(output(settled), "2 1 4 2 0\n");
    // A goal on the unknown effects of a `let` is no bound of the function
    // that asks it: the function's own signature names the type it needs.
    let types = "trait T[a] { fn t(self: a) -> String }\nstruct P[a, b] { a: a, b: b }\nimpl T[P[Int, () -> Int ! e]] { fn t(self) { \"int\" } }\n\
impl T[P[String, () -> Int ! e]] { fn t(self) { \"str\" } }\nlet k = fn() { 1 }\n";
    let main = "fn main() ! Console { println(f(1)) }\n";
    rejects(&format!("{types}fn f(x) {{ t(P {{ a: x, b: k }}) }}\n{main}"), "E_AMBIGUOUS_IMPL");
    assert_eq!(output(&format!("{types}fn f(x: Int) {{ t(P {{ a: x, b: k }}) }}\n{main}")), "int\n");
}

#[test]
fn a_type_argument_that_no_impl_depends_on_is_unit() {
    // Nothing settles `a` where `f` is only named. The impl for the bound is
    // the same whatever `a` is, so `a` is `()`, as without the bound.
    let types = "trait T[a] { fn t(self: a) -> String }\nstruct P[a, b] { a: a, b: b }\n";
    let main = "fn main() ! Console {\n  let _ = f\n  let g = f\n  println(g(1))\n}\n";
    let rows = [
        ("impl T[P[a, Array[Int]]] { fn t(self) { \"one\" } }\n", "fn f(x: a) -> String where T[P[a, Array[Int]]] { t(P { a: x, b: [1] }) }\n"),
        ("impl T[Array[a]] { fn t(self) { \"one\" } }\n", "fn f(x: a) -> String where T[Array[a]] { t([x]) }\n"),
        // The same inside a local function that is generic in `y`.
        (
            "impl T[Array[a]] { fn t(self) { \"one\" } }\nfn h(x: a) -> String where T[Array[a]] { t([x]) }\n",
            "fn f(x) {\n  fn loc(y) { let _ = h\n    h(y) }\n  if loc(\"s\") == loc(true) { loc(x) } else { \"no\" }\n}\n",
        ),
    ];
    for (imp, f) in rows {
        assert_eq!(output(&format!("{types}{imp}{f}{main}")), "one\n");
    }
    // An impl that does depend on `a` leaves the use undecided.
    let two = "impl T[P[Int, Bool]] { fn t(self) { \"int\" } }\nimpl T[P[String, Bool]] { fn t(self) { \"string\" } }\n\
fn f(x: a) -> String where T[P[a, Bool]] { t(P { a: x, b: true }) }\nfn main() { let _ = f }\n";
    rejects(&format!("{types}{two}"), "E_AMBIGUOUS_IMPL");
}

#[test]
fn a_tensor_shown_beside_its_slice_keeps_the_shape_settled_last() {
    // `Show` holds for the slice whatever its shape is, and the shape is
    // settled only after that, from the signature of `ten` below `main`.
    let src = "fn main() ! Console {\n  let a = tensor::slice(ten(), [0, 0], [1, 2])\n  let b = tensor::slice(ten(), [0, 0], [2, 1])\n  println(show(a))\n  println(show(b))\n}\n\
fn ten() -> Tensor[Float, (Fin[2], Fin[2])] { tensor::ones() }\n";
    assert_eq!(output(src), "tensor([[1.0, 1.0]])\ntensor([[1.0], [1.0]])\n");
}

#[test]
fn an_impl_head_with_a_type_variable_only_inside_effects_is_refused() {
    let head = |ty: &str| format!("trait T[x] {{ fn go(self: x) -> String }}\nstruct Job[a, e] {{ a: a, run: () -> Int ! e }}\nimpl T[{ty}] {{ fn go(self) {{ \"go\" }} }}\n");
    for ty in ["() -> Int ! {Throw[a] | e}", "(Int, Array[() -> Int ! {Throw[Array[a]]}])", "(b, () -> Int ! {Throw[{ x: Int | a }]})", "() -> Int ! {Throw[() -> a] | e}"] {
        let c = check(&head(ty));
        assert_eq!(codes(&c), ["E_IMPL_EFFECT_PARAM"], "{}", c.render());
        let d = diag(&c, "E_IMPL_EFFECT_PARAM");
        assert!(d.message.contains("mentions `a` only inside effects") && d.message.contains("doesn't keep the effects"), "{}", c.render());
        assert!(d.hint.as_ref().is_some_and(|h| h.contains("Mention `a` outside the effects too") && h.contains("generic function")), "{}", c.render());
    }
    for ty in ["(a, () -> Int ! {Throw[a] | e})", "() -> a ! {Throw[a] | e}", "() -> Int ! {Throw[() -> Int ! e]}", "Job[a, e]", "() -> Int ! {Throw[Int] | e}"] {
        ok(&head(ty));
    }
    // A generic function does get the type, from each call.
    let f = "trait Tag[a] { fn tag(self: Option[a]) -> String }\nimpl Tag[Int] { fn tag(self) { \"int\" } }\nimpl Tag[String] { fn tag(self) { \"string\" } }\n\
fn thrown(f: () -> Int ! {Throw[a] | e}) -> String where Tag[a] { let none: Option[a] = None\n tag(none) }\n\
fn a() -> Int ! {Throw[Int]} { throw(1) }\nfn b() -> Int ! {Throw[String]} { throw(\"b\") }\nfn main() ! Console { println(thrown(a))\n println(thrown(b)) }\n";
    assert_eq!(output(f), "int\nstring\n");
}

#[test]
fn a_law_names_its_own_traits_associated_type() {
    // `Iterable` and `Iterator` have an `Item` too.
    let src = "trait Holder[h] { type Item\n fn get(x: h) -> Item\n law l(x: h) { let a: h::Item = get(x); a == get(x) } }\n\
impl Holder[Int] { type Item = String\n fn get(x: Int) -> String = \"v{x}\" }\nfn main() ! Console { println(\"k\") }\n";
    assert_eq!(output(src), "k\n");
}

#[test]
fn a_bound_names_an_associated_type_in_the_body_without_a_result_type() {
    let last = "fn last(xs: c) where Iterable[c] { var l: Option[c::Item] = None; for y in xs { l = Some(y) }; l }\n";
    assert_eq!(output(&format!("{last}fn main() ! Console {{ println(\"{{last([1, 2])}}\") }}\n")), "Some(2)\n");
}

#[test]
fn a_type_an_error_leaves_unknown_brings_no_second_error() {
    let c = check("fn main() -> Unit ! {Console} {\n  println(\"{tensor::dot(undefined_name, tensor::ones())}\")\n}\n");
    assert_eq!(codes(&c), ["E_UNBOUND"], "{}", c.render());
    // An unknown the error has no part in is still reported.
    let c = check("fn main() -> Unit ! {Console} {\n  println(undefined_name)\n  println(\"{tensor::exp(tensor::ones())}\")\n}\n");
    assert!(codes(&c).iter().any(|x| x == "E_TENSOR_DTYPE"), "{}", c.render());
}

#[test]
fn a_wrong_tensor_is_not_also_an_undetermined_one() {
    let main = |body: &str| check(&format!("fn main() ! Console {{\n  {body}\n}}\n"));
    // `a @ a` does not type, so nothing is asked of the type it would have.
    let c = main("let a: Tensor[Float, (Fin[2], Fin[3])] = tensor::zeros()\n  println(show(a @ a))");
    assert_eq!(codes(&c), ["E_TYPE_MISMATCH"], "{}", c.render());
    // `blur` could have said what `t` is.
    let c = main("let t = tensor::zeros()\n  let u: Tensor[Float, Fin[2]] = blur(t)\n  println(show(u))");
    assert_eq!(codes(&c), ["E_UNBOUND"], "{}", c.render());
    let c = main("let w: Tensor[Fin[2]] = tensor::zeros()\n  println(show(w))");
    assert_eq!(codes(&c), ["E_TYPE_ARITY"], "{}", c.render());
    // Two mistakes are two errors.
    let c = main("let w: Tensor[Float, Fin[2]] = tensor::from_array([1, 2] ++ [n])\n  println(show(w))");
    let mut both = codes(&c);
    both.sort();
    assert_eq!(both, ["E_TYPE_MISMATCH", "E_UNBOUND"], "{}", c.render());
}

#[test]
fn a_trait_is_told_to_name_its_associated_type_alone() {
    let trait_of = |item: &str| format!("trait Container[c] {{ type Elem\n fn items(x: c) -> Array[{item}] }}\nimpl Container[Int] {{ type Elem = Int\n fn items(x: Int) -> Array[Int] = [x] }}\nfn main() ! Console {{ println(show(items(3))) }}\n");
    let c = check(&trait_of("c::Elem"));
    assert_eq!(codes(&c), ["E_UNSUPPORTED"], "{}", c.render());
    assert_eq!(diag(&c, "E_UNSUPPORTED").hint.as_deref(), Some("Write `Elem`."));
    assert_eq!(output(&trait_of("Elem")), "[3]\n");
}

/// The error codes of `src`, whose check must end within a generous limit.
fn codes_in_time(src: &'static str) -> Vec<String> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::Builder::new().stack_size(64 << 20).spawn(move || tx.send(codes(&check(src)))).unwrap();
    rx.recv_timeout(std::time::Duration::from_secs(60)).unwrap_or_else(|e| panic!("checking did not finish ({e}):\n{src}"))
}

#[test]
fn an_impl_for_a_misspelled_type_reports_only_the_name() {
    // The bound on `a` asks nothing, since nobody knows what `a` is.
    assert_eq!(codes_in_time("trait Nm[a] { fn nm(x: a) -> String }\nimpl Nm[Foo[a]] where Nm[a] { fn nm(o) { nm(o) } }\n"), ["E_UNKNOWN_TYPE"]);
    // The impl may be the one a use means, whatever else the use's type lacks.
    let used = "trait Nm[a] { type Out\n fn nm(x: a) -> Out }\nstruct Bar[a] { v: a }\n\
impl Nm[Foo[a]] where Nm[Bar[a]] { type Out = a\n fn nm(o) { o.v } }\nfn main() ! Console { println(show(1 + nm(Bar { v: 1 }))) }\n";
    assert_eq!(codes_in_time(used), ["E_UNKNOWN_TYPE"]);
}

#[test]
fn a_parameter_that_only_an_alias_mentions_is_the_unit_type() {
    let types = "trait Nm[a] { fn nm(x: a) -> String }\nalias P[a] = ()\nalias Tagged[u] = Int\n";
    // `Nm[a]` is asked of `()`, which this impl is for.
    let unit = "trait Nm[a] { fn nm(x: a) -> String }\nalias P[a] = ()\nimpl Nm[P[a]] where Nm[a] { fn nm(o) { \"u\" } }\n\
fn main() ! Console { println(nm(())) }\n";
    assert!(codes_in_time(unit).is_empty());
    assert_eq!(output(unit), "u\n");
    let add = "impl Nm[Unit] { fn nm(o) { \"u\" } }\nimpl Nm[Tagged[u]] where Nm[u], Add[u] { fn nm(o) { \"tagged\" } }\nfn main() ! Console { println(nm(3)) }\n";
    rejects(&format!("{types}{add}"), "E_NO_IMPL");
    let plain = add.replace(", Add[u]", "");
    assert_eq!(output(&format!("{types}{plain}")), "tagged\n");
    // So a total method that calls the bound's method calls itself.
    let total = "trait A[a] { total fn mk() -> a\n total fn fa(x: a) -> String }\nalias P[a] = ()\n\
impl A[P[u]] where A[u] { total fn mk() { () }\n total fn fa(x) { let v: u = mk(); fa(v) } }\n";
    rejects(total, "E_DIVERGENCE");
}
