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
  let c = Config { host, port = 80 };
  Config { ..c, port = 8080 }
}

fn port_of(c: Config) -> Int { c.port }
fn circle() -> Shape { Circle { r = 2.0 } }
fn x_of(i: Item) -> Int { i.pos.x }
"#;

#[test]
fn structs_punning_update_named_variants_and_field_reads_check() {
    ok(&format!("{}fn main() -> Int {{ port_of(configure(\"h\")) }}\n", SHAPES));
}

#[test]
fn struct_literal_errors() {
    rejects("struct P { x: Int, y: Int }\nfn f() -> P { P { x = 1 } }\n", "E_MISSING_FIELD");
    rejects("struct P { x: Int }\nfn f() -> P { P { x = 1, z = 2 } }\n", "E_UNKNOWN_FIELD");
    rejects("struct P { x: Int }\nfn f() -> P { P { x = 1, x = 2 } }\n", "E_DUPLICATE");
    rejects("type Q = Q(Int)\nfn f() -> Q { Q { x = 1 } }\n", "E_NOT_A_STRUCT");
    rejects("struct P { x: Int }\nfn f() -> P { P { x = \"no\" } }\n", "E_TYPE_MISMATCH");
    rejects("struct P { x: Int }\nfn f(p: P) -> Int { p.z }\n", "E_RECORD_FIELD");
    // `{ ..base }` copies a struct; a multi-variant base could be another variant.
    rejects("type S = A { v: Int } | B { v: Int }\nfn f(s: S) -> S { A { ..s, v = 1 } }\n", "E_STRUCT_UPDATE");
}

#[test]
fn struct_literals_and_field_reads_are_runtime_gated() {
    runtime_gated("struct P { x: Int }\nfn main() -> Int { let p = P { x = 1 }; 0 }\n");
    runtime_gated("struct P { x: Int }\nfn get(p: P) -> Int { p.x }\nfn main() -> Int { get(P(1)) }\n");
}

// ---------------------------------------------------------------------------
// Honest `opaque` and `derive`

const UTIL: &str = "pub opaque struct S { v: Int }\npub opaque struct T { v: Int } derive(Eq)\npub fn mk() -> S { S { v = 1 } }\npub fn mkt() -> T { T { v = 1 } }\npub fn v_of(s: S) -> Int { s.v }\n";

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
fn std_dict_has_no_ord_but_sorted_dict_does() {
    rejects("fn f(a: Dict[Int, Int], b: Dict[Int, Int]) -> Bool { a < b }\n", "E_NOT_COMPARABLE");
    ok("fn f(a: Dict[Int, Int], b: Dict[Int, Int]) -> Bool { a == b }\n");
    ok("fn f(a: SortedDict[Int, Int], b: SortedDict[Int, Int]) -> Bool { a < b }\n");
}

#[test]
fn derive_on_a_transparent_type_is_a_redundancy_warning() {
    let c = ok("struct P { x: Int } derive(Eq, Show)\n");
    let w: Vec<&str> = c.diagnostics.iter().filter(|d| d.code == "W_REDUNDANT_DERIVE").map(|d| d.code.as_str()).collect();
    assert_eq!(w.len(), 2, "{}", c.render());
    rejects("struct P { x: Int } derive(Num)\n", "E_NOT_DERIVABLE");
    rejects("struct P { x: Int } derive(Nope)\n", "E_UNKNOWN_TRAIT");
    rejects("struct P { x: Int }\nimpl Eq[P] { }\n", "E_COHERENCE");
}

// ---------------------------------------------------------------------------
// Receiver dot-calls

const BAG: &str = "struct Bag { items: Array[Int], f: (Int) -> Int }\nfn size(b: Bag) -> Int { len(b.items) }\nfn add_to(b: Bag, n: Int) -> Int { size(b) + n }\n";

#[test]
fn dot_calls_resolve_field_then_defining_module_then_trait_method() {
    let c = ok(&format!("{}fn a(b: Bag) -> Int {{ b.size() + b.add_to(2) }}\nfn c(xs: Array[Int]) -> Int {{ xs.len() }}\nfn d(l: List[Int]) -> Int {{ l.len() }}\n", BAG));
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
fn dot_calls_are_runtime_gated() {
    runtime_gated("fn main() -> Int { [1, 2].len() }\n");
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
    // Lambdas, local functions and handlers see read-only snapshots.
    rejects("fn f() -> Int { var t = 0; let g = fn(y: Int) { t = y; 1 }; g(1) + t }\n", "E_VAR_CAPTURE_MUT");
    rejects("fn f() -> Int { var t = 0; fn g(y: Int) -> Int { t += y; 1 }; g(1) }\n", "E_VAR_CAPTURE_MUT");
    rejects("effect E { op() -> Unit, }\nfn f(b: () -> Unit ! {E}) -> Int { var t = 0; handle b() { op() => { t = 1; resume(()) }, }; t }\n", "E_VAR_CAPTURE_MUT");
    ok("fn f() -> Int { var t = 0; let g = fn(y: Int) { t + y }; g(1) }\n");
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
fn loops_and_vars_are_runtime_gated() {
    runtime_gated("fn main() -> Int { var x = 1; x += 1; x }\n");
    runtime_gated("fn main() -> Int { for x in [1] { x }; 0 }\n");
    runtime_gated("fn main() -> Int { 7 % 2 }\n");
}

// ---------------------------------------------------------------------------
// Fable Twist B: `with` crossing

#[test]
fn with_crossing_records_vars_and_control_transfers() {
    let c = ok(r#"fn twice(k: () -> Int) -> Int { k() + k() }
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
    assert!(w.breaks && !w.continues && !w.returns);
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

const TICK: &str = "effect Tick {\n  tick() -> Unit,\n  get() -> Int,\n}\n";

#[test]
fn handler_state_is_a_clause_scoped_var() {
    let c = ok(&format!(
        "{}fn counter(f: () -> Unit ! {{Tick}}) -> (Unit, Int) {{\n  handle f() state n = 0 {{\n    tick() => {{ n += 1; resume(()) }},\n    get() => resume(n),\n    return(x) => (x, n),\n  }}\n}}\n",
        TICK
    ));
    assert_eq!(c.typed.state_var_handlers.len(), 1);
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
    // A clause passing the state to `resume(v, s)` selects the v0.1
    // protocol, where the state is immutable.
    rejects(
        &format!("{}fn f(b: () -> Unit ! {{Tick}}) -> Int {{\n  handle b() state n = 0 {{\n    tick() => {{ n += 1; resume((), n) }},\n    get() => resume(n, n),\n    return(x) => n,\n  }}\n}}\n", TICK),
        "E_IMMUTABLE_ASSIGN",
    );
}

#[test]
fn legacy_two_argument_resume_keeps_immutable_state() {
    let c = ok(&format!(
        "{}fn counter(f: () -> Unit ! {{Tick}}) -> Int {{\n  handle f() state n = 0 {{\n    tick() => resume((), n + 1),\n    get() => resume(n, n),\n    return(x) => n,\n  }}\n}}\n",
        TICK
    ));
    assert!(c.typed.state_var_handlers.is_empty());
}

#[test]
fn var_mode_handlers_are_runtime_gated() {
    runtime_gated(&format!(
        "{}fn counter(f: () -> Unit ! {{Tick}}) -> Int {{\n  handle f() state n = 0 {{\n    tick() => {{ n += 1; resume(()) }},\n    get() => resume(n),\n    return(x) => n,\n  }}\n}}\nfn main() -> Int {{ counter(fn() {{ tick() }}) }}\n",
        TICK
    ));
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
    ok(&format!("{}impl ToError[Bad] {{ fn to_error(b) {{ Error(\"bad\") }} }}\nfn load(s: String) -> Int ! {{Throw[Error]}} {{ parse_bad(s)? }}\n", PARSE));
    // `fs::read_text` throws `IoError`; a `Throw[Error]` row accepts it.
    let c = ok("fn rd(p: String) -> String ! {FS, Throw[Error]} { fs::read_text(p) }\n");
    assert_eq!(c.typed.throw_conversions.len(), 1);
    ok("fn rd(p: String) -> Result[String, IoError] ! {FS} { fs::try_read_text(p) }\n");
}

// ---------------------------------------------------------------------------
// Scoped capabilities

#[test]
fn read_dir_and_write_dir_are_scoped_capabilities() {
    ok("fn f() -> String ! {FS} { fs::open_read_dir(\"data\", fn(dir) { dir.read_at(\"a.txt\") }) }\n");
    ok("fn f() -> Array[String] ! {FS} { fs::open_read_dir(\"data\", fn(dir) { dir.list_at(\".\") }) }\n");
    ok("fn f() -> Unit ! {FS} { fs::open_write_dir(\"out\", fn(dir) { dir.write_at(\"a.txt\", \"hi\") }) }\n");
    // Opening a directory needs `FS`.
    rejects("fn f() -> String { fs::open_read_dir(\"data\", fn(dir) { dir.read_at(\"a.txt\") }) }\n", "E_UNHANDLED_EFFECT");
    // The capability can't escape the call that opened it.
    rejects("fn f() -> Unit ! {FS} { let d = fs::open_read_dir(\"data\", fn(dir) { dir }); () }\n", "E_SKOLEM_ESCAPE");
    rejects("fn f() -> String ! {FS} { fs::open_read_dir(\"data\", fn(dir) { dir.write_at(\"a\") }) }\n", "E_RECORD_FIELD");
    runtime_gated("fn main() -> Unit ! {FS} { fs::open_write_dir(\"out\", fn(dir) { dir.write_at(\"a.txt\", \"hi\") }) }\n");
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
    runtime_gated(&format!("{}fn main() -> Bool {{ is_empty(Bag([1])) }}\n", CONTAINER));
}

#[test]
fn associated_type_equality_bounds() {
    let sum = "fn total(c: c) -> Int where Iterable[c, Item = Int] {\n  var t = 0;\n  for x in c { t += x; }\n  t\n}\n";
    ok(&format!("{}fn a() -> Int {{ total([1, 2, 3]) }}\nfn b(l: List[Int]) -> Int {{ total(l) }}\n", sum));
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
    rejects("impl Num[Array[Int]] { fn add(x, y) { x } fn sub(x, y) { x } fn mul(x, y) { x } fn neg(x) { x } }\n", "E_ORPHAN_IMPL");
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
    let c = rejects("fn f() -> Float { sum([1.0, 2.0]) }\n", "E_UNBOUND");
    assert!(diag(&c, "E_UNBOUND").hint.as_deref().is_some_and(|h| h.contains("array::sum")));
    let src = "fn main() -> Unit ! {Console} {\n  println(show(array::sum([1.0, 2.5])));\n  println(show(array::dot([1.0, 2.0], [3.0, 4.0])))\n}\n";
    assert_eq!(output(src), "3.5\n11.0\n");
}

#[test]
fn int_division_floor_div_floor_mod_and_percent() {
    let c = rejects("fn f(a: Int, b: Int) -> Int { a / b }\n", "E_INT_DIV");
    let d = diag(&c, "E_INT_DIV");
    assert!(d.hint.as_deref().is_some_and(|h| h.contains("floor_div") && h.contains("to_float")));
    assert_eq!(d.repairs[0].replacement, "floor_div(a, b)");
    ok("fn f(a: Int, b: Int) -> Int { a % b }\n");
    rejects("fn f(a: Float, b: Float) -> Float { a % b }\n", "E_TYPE_MISMATCH");
    let src = "fn main() -> Unit ! {Console} {\n  println(show((floor_div(-7, 2), floor_mod(-7, 2), quot(-7, 2), rem(-7, 2))))\n}\n";
    assert_eq!(output(src), "(-4, 1, -3, -1)\n");
}

#[test]
fn ieee_comparisons_and_numpy_cmp_on_float() {
    let src = "fn main() -> Unit ! {Console} {\n  let nan = 0.0 / 0.0;\n  println(show((nan < 1.0, nan == nan, lt(1.0, 2.0))));\n  println(show((cmp(nan, 1.0), cmp(1.0, nan), cmp(nan, nan), cmp(1, 2))))\n}\n";
    assert_eq!(output(src), "(false, false, true)\n(Greater, Less, Equal, Less)\n");
}

// ---------------------------------------------------------------------------
// Collections and `std::dict`

#[test]
fn for_loops_route_through_iterable() {
    ok("fn f(d: Dict[String, Int]) -> Int {\n  var t = 0;\n  for (k, v) in d { t += v; }\n  t\n}\n");
    ok("fn f(s: SortedSet[Int], l: List[Int]) -> Int {\n  var t = 0;\n  for x in s { t += x; }\n  for y in l { t += y; }\n  t\n}\n");
    rejects("fn f(x: Int) -> Int { for y in x { y }; 0 }\n", "E_NO_IMPL");
    rejects("fn f(l: List[String]) -> Int { var t = 0; for y in l { t += y; }; t }\n", "E_TYPE_MISMATCH");
    rejects("fn f(xs: Array[Option[Int]]) -> Int { for Some(y) in xs { y }; 0 }\n", "E_REFUTABLE_PATTERN");
}

#[test]
fn indexing_routes_through_index() {
    let c = ok("fn f(d: Dict[String, Int], m: SortedDict[Int, String]) -> (Int, String) { (d[\"a\"], m[1]) }\n");
    let _ = c;
    rejects("fn f(d: Dict[String, Int]) -> Int { d[1] }\n", "E_TYPE_MISMATCH");
    rejects("struct P { x: Int }\nfn f(p: P) -> Int { p[0] }\n", "E_TYPE_MISMATCH");
    runtime_gated("fn main() -> Int { let d: Dict[String, Int] = {\"a\": 1}; d[\"a\"] }\n");
}

#[test]
fn dict_literals_take_their_type_from_the_expected_type() {
    ok("fn f() -> Dict[String, Int] { {\"a\": 1, \"b\": 2} }\nfn g() -> SortedDict[String, Int] { {\"a\": 1} }\nfn h() -> Dict[String, Int] { {:} }\n");
    // Defaults to `Dict`.
    let c = ok("fn f() -> Int { let d = {\"a\": 1}; dict::len(d) }\n");
    let _ = c;
    rejects("fn f() -> Dict[String, Int] { {\"a\": \"b\"} }\n", "E_TYPE_MISMATCH");
    // Keys need `Ord`.
    rejects("fn f() -> Int { let h = fn(x: Int) { x }; let d = {h: 1}; 0 }\n", "E_NO_IMPL");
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
  println(show((set::to_array(set::from_array([3, 1, 3, 2])), sorted_set::to_array(sorted_set::from_array([3, 1, 2])))))
}
"#;
    assert_eq!(
        output(src),
        "[(\"b\", 20), (\"a\", 1)]\n(Some(1), None, 1)\n[(1, \"a\"), (2, \"b\"), (3, \"c\")]\n(Some((1, \"a\")), Some((3, \"c\")), [(2, \"b\")])\n([3, 1, 2], [1, 2, 3])\n"
    );
}

#[test]
fn head_type_functions_dispatch_on_list_option_and_result() {
    let src = "fn main() -> Unit ! {Console} {\n  let l = to_list([1, 2, 3]);\n  println(show(map(l, fn(x) { x * 10 })));\n  println(show((len(l), fold(l, 0, fn(a, x) { a + x }), any(l, fn(x) { x > 2 }), all(l, fn(x) { x > 2 }))));\n  println(show((map(Some(2), fn(x) { x + 1 }), filter(l, fn(x) { x != 2 }), to_array(l), last([4, 5]))))\n}\n";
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
fn brace_eq_assigns_an_in_scope_var_otherwise_builds_a_record() {
    let c = ok("fn f(o: Option[Int]) -> Int {\n  var x = 0;\n  match o {\n    Some(v) => { x = v },\n    None => (),\n  };\n  x\n}\n");
    assert_eq!(c.typed.brace_eq_assigns.len(), 1);
    let c = ok("fn f() -> {x: Int} { { x = 1 } }\n");
    assert!(c.typed.brace_eq_assigns.is_empty());
}

// ---------------------------------------------------------------------------
// Invariants

#[test]
fn invariants_are_pure_bools_and_plain_ones_are_o1() {
    let c = ok("struct Config { host: String, port: Int }\n  invariant port > 0\n");
    assert!(c.typed.invariants.iter().all(|i| i.cheap && !i.spec));
    rejects("struct Config { port: Int }\n  invariant port\n", "E_TYPE_MISMATCH");
    let looped = "@total fn rec(n: Int) -> Bool\n  decreases n\n{\n  if n <= 0 { true } else { rec(n - 1) }\n}\n";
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
    let c = driver::check_with(driver::load("t.ker", src, &driver::no_loader), CheckOptions { release: true });
    assert!(codes(&c).contains(&"E_DEBUG_TRACE_IN_RELEASE".to_string()), "{}", c.render());
    runtime_gated("fn main() -> Int { debug_trace(\"x\", 1) }\n");
}
