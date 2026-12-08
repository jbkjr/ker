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
fn associated_type_equality_bounds() {
    let sum = "fn total(c: c) -> Int where Iterable[c, Item = Int] {\n  var t = 0;\n  for x in c { t += x; }\n  t\n}\n";
    ok(&format!("{}fn a() -> Int {{ total([1, 2, 3]) }}\nfn b(l: List[Int]) -> Int {{ total(l) }}\n", "use std::list::{List}\n".to_string() + sum));
    rejects(&format!("{}fn a() -> Int {{ total([\"x\"]) }}\n", sum), "E_TYPE_MISMATCH");
    rejects("fn f(c: c) -> Int where Iterable[c, Nope = Int] { 0 }\n", "E_UNKNOWN_ASSOC_TYPE");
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
    assert!(c.typed.invariants.iter().all(|i| i.cheap && !i.spec));
    rejects("struct Config { port: Int }\n  invariant port\n", "E_TYPE_MISMATCH");
    let looped = "total fn rec(n: Int) -> Bool\n  decreases n\n{\n  if n <= 0 { true } else { rec(n - 1) }\n}\n";
    rejects(&format!("{}struct S {{ n: Int }}\n  invariant rec(n)\n", looped), "E_INVARIANT_NOT_O1");
    let c = ok(&format!("{}struct S {{ n: Int }}\n  spec invariant rec(n)\n", looped));
    assert!(c.typed.invariants.iter().any(|i| i.spec && !i.cheap));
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

// --- Row queries -----------------------------------------------------------------

#[test]
fn row_queries_match_shadowed_effects_by_name_and_expand_aliases() {
    // The entry module's own `Stdout` gets an `#id` label; a query by name
    // still finds it.
    let c = ok("effect Stdout {\n  emit(s: String) -> Unit,\n}\nfn mine() -> Unit ! {Stdout} { emit(\"x\") }\nfn host() -> Unit ! {Stderr} { eprintln(\"x\") }\n");
    let names = |q: &str| -> Vec<String> { ker::tools::query(&c, q).unwrap().hits.into_iter().map(|h| h.name).collect() };
    assert_eq!(names("! {Stdout}"), ["mine"]);
    assert_eq!(names("exact ! {Stdout}"), ["mine"]);
    // `Console` names a group: any member matches an `includes` query
    // (by name, like any other label).
    assert_eq!(names("! {Console}"), ["host", "mine"]);
    assert_eq!(names("subset ! {Console}"), ["host", "mine"]);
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
fn finally_reads_handler_state_by_name() {
    let src = "effect Tick { tick() -> Unit }\n\nfn count(body: () -> Unit ! {Tick, Console}) -> Int ! Console {\n  handle body() state n = 0 {\n    return(u) => n,\n    tick() => {\n      n += 1\n      resume()\n    }\n    finally => println(\"ticks: {n}\"),\n  }\n}\n\nfn main() ! Console {\n  let _ = count(fn() { tick() })\n}\n";
    ok(src);
    assert_eq!(output(src), "ticks: 1\n");
}
