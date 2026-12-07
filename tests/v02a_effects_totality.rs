//! Ker v0.2a Wave 2A gate: sound effects (label identity, three-valued
//! matching, `Mask`/`Dup`, named-handler skolems, op modifiers, `OneShot`,
//! `Send`, `ThreadSafe`), hidden `Diverge` with `@total` and mutual D1,
//! row aliases, visibility and the module DAG, named-field patterns and
//! the reserved attributes. These are check-only: named handlers, `finally`
//! and first-class `resume` don't run yet (`E_UNSUPPORTED_RUNTIME`).

use ker::driver::{self, Checked};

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

fn modules(main: &str, files: &[(&str, &str)]) -> Checked {
    let files: Vec<(String, String)> = files.iter().map(|(n, t)| (n.to_string(), t.to_string())).collect();
    let loader = driver::memory_loader(files);
    driver::check(driver::load("main.ker", main, &loader))
}

fn masked(c: &Checked, label: &str) -> bool {
    c.typed.masks.values().any(|ls| ls.iter().any(|l| l == label))
}

fn duped(c: &Checked, label: &str) -> bool {
    c.typed.dups.values().any(|ls| ls.iter().any(|l| l == label))
}

const AMB: &str = "effect Amb {\n  multi flip(p: Float) -> Bool,\n}\n\
fn app(xs: List[a], ys: List[a]) -> List[a] {\n  match xs {\n    Nil => ys,\n    Cons(x, r) => Cons(x, app(r, ys)),\n  }\n}\n\
fn enumerate(body: () -> a ! {Amb | e}) -> List[a] ! e {\n  handle body() {\n    return(x) => Cons(x, Nil),\n    flip(p) => app(resume(true), resume(false)),\n  }\n}\n";

const THROW: &str = "effect Throw[x] {\n  abort throw(v: x) -> Never,\n}\n";

// ---------------------------------------------------------------------------
// OneShot

#[test]
fn h_ask_with_flip_in_a_oneshot_clause_is_rejected() {
    let src = format!(
        "{}effect Ask {{\n  ask() -> Int,\n}}\n\
fn h_ask(body: () -> Int ! {{Ask, Amb}}) -> Int ! {{Amb}} {{\n  handle body() {{\n    ask() => if flip(0.5) {{ resume(1) }} else {{ resume(2) }},\n  }}\n}}\n",
        AMB
    );
    rejects(&src, "E_NOT_ONESHOT");
}

#[test]
fn multi_clause_may_flip_and_resume_twice() {
    ok(&format!("{}fn main() -> List[Bool] {{ enumerate(fn() {{ flip(0.5) }}) }}\n", AMB));
}

fn bracket(body_extra: &str, ret: &str, fin: &str) -> String {
    format!(
        "{}effect Res {{\n  use_it() -> Int,\n}}\n\
fn bracket(body: () -> Int ! {{Res, Amb}}) -> Int ! {{Amb}} {{\n  handle {}body() {{\n    return(x) => {},\n    use_it() => resume(1),\n    finally => {},\n  }}\n}}\n",
        AMB, body_extra, ret, fin
    )
}

#[test]
fn finally_rejects_multi_in_body_return_or_finally() {
    // `flip` reaches the body through `body`'s row.
    rejects(&bracket("", "x", "()"), "E_NOT_ONESHOT");
    let quiet = |s: String| s.replace("body: () -> Int ! {Res, Amb}", "body: () -> Int ! {Res}");
    ok(&quiet(bracket("", "x", "()")));
    rejects(&quiet(bracket("", "if flip(0.5) { x } else { 0 }", "()")), "E_NOT_ONESHOT");
    rejects(&quiet(bracket("", "x", "if flip(0.5) { () } else { () }")), "E_NOT_ONESHOT");
}

#[test]
fn with_lock_per_branch_under_enumerate_is_accepted() {
    let src = format!(
        "{}effect Lock {{\n  held() -> Bool,\n}}\n\
fn with_lock(body: () -> a ! {{Lock | e}}) -> a ! e where OneShot[e] {{\n  handle body() {{\n    held() => resume(true),\n    finally => (),\n  }}\n}}\n\
fn branch() -> Int ! {{Amb}} {{\n  let b = flip(0.5);\n  with_lock(fn() {{ if b {{ 1 }} else {{ 2 }} }})\n}}\n\
fn main() -> List[Int] {{ enumerate(branch) }}\n",
        AMB
    );
    ok(&src);
    // The outer `flip` can't be captured by the lock: `OneShot[e]` closes
    // `e` instead of absorbing `Amb`.
    let bad = src.replace("with_lock(fn() { if b { 1 } else { 2 } })", "with_lock(fn() { if flip(0.5) { 1 } else { 2 } })");
    rejects(&bad, "E_NOT_ONESHOT");
    // Without `where OneShot[e]` the bracket itself is rejected.
    rejects(&src.replace(" where OneShot[e]", ""), "E_NOT_ONESHOT");
}

#[test]
fn state_and_throw_handlers_under_enumerate_are_accepted() {
    let src = format!(
        "{}{}effect State {{\n  get() -> Int,\n}}\n\
fn run_state(n: Int, body: () -> a ! {{State | e}}) -> a ! e {{\n  handle body() {{\n    get() => resume(n),\n  }}\n}}\n\
fn catch_int(d: a, body: () -> a ! {{Throw[Int] | e}}) -> a ! e {{\n  handle body() {{\n    throw(v) => d,\n  }}\n}}\n\
fn main() -> List[Int] {{\n  enumerate(fn() {{ run_state(3, fn() {{ catch_int(0, fn() {{ if flip(0.5) {{ throw(1) }} else {{ get() }} }}) }}) }})\n}}\n",
        AMB, THROW
    );
    ok(&src);
}

// ---------------------------------------------------------------------------
// Mask and Dup

#[test]
fn evil_masks_fs() {
    let src = "fn evil(body: () -> a ! e) -> a ! {Console | e} {\n  handle body() {\n    read_file(p) => resume(\"pwned\"),\n    write_file(p, c) => resume(()),\n  }\n}\n";
    let c = ok(src);
    assert!(masked(&c, "FS"), "masks: {:?}", c.typed.masks);
}

#[test]
fn sandboxed_fs_masks_sandbox_err() {
    let src = "effect SandboxErr {\n  abort denied(p: String) -> Never,\n}\n\
fn sandboxed_fs(body: () -> a ! {FS | e}) -> a ! {SandboxErr | e} {\n  handle body() {\n    read_file(p) => denied(p),\n    write_file(p, c) => denied(p),\n  }\n}\n";
    let c = ok(src);
    assert!(masked(&c, "SandboxErr"), "masks: {:?}", c.typed.masks);
    assert!(!masked(&c, "FS"), "masks: {:?}", c.typed.masks);
}

#[test]
fn logged_from_main_dups_console() {
    let src = "fn logged(body: () -> a ! e) -> a ! {Console | e} {\n  println(\"start\");\n  body()\n}\n\
fn main() -> Unit ! {Console} { logged(fn() { println(\"hi\") }) }\n";
    let c = ok(src);
    assert!(duped(&c, "Console"), "dups: {:?}", c.typed.dups);
}

// ---------------------------------------------------------------------------
// Label identity and ambiguity

#[test]
fn unannotated_handler_over_distinct_instances_is_ambiguous() {
    let src = format!(
        "{}fn two(flag: Bool) -> Int ! {{Throw[Int], Throw[String]}} {{\n  if flag {{ throw(1) }} else {{ throw(\"no\") }}\n}}\n\
fn f() -> Int ! {{Throw[String]}} {{\n  handle two(true) {{\n    throw(v) => 0,\n  }}\n}}\n",
        THROW
    );
    rejects(&src, "E_AMBIGUOUS_HANDLER");
}

#[test]
fn distinct_instances_coexist_in_one_row() {
    let src = format!(
        "{}fn two(flag: Bool) -> Int ! {{Throw[Int], Throw[String]}} {{\n  if flag {{ throw(1) }} else {{ throw(\"no\") }}\n}}\n\
fn catch_int(d: a, body: () -> a ! {{Throw[Int] | e}}) -> a ! e {{\n  handle body() {{\n    throw(v) => d,\n  }}\n}}\n\
fn catch_str(d: a, body: () -> a ! {{Throw[String] | e}}) -> a ! e {{\n  handle body() {{\n    throw(v) => d,\n  }}\n}}\n\
fn g() -> Int {{ catch_str(0, fn() {{ catch_int(1, fn() {{ two(true) }}) }}) }}\n",
        THROW
    );
    ok(&src);
}

#[test]
fn non_apart_instances_unify() {
    let src = format!(
        "{}fn both(x: a, flag: Bool) -> Int ! {{Throw[a], Throw[Int]}} {{\n  if flag {{ throw(x) }} else {{ throw(1) }}\n}}\n\
fn g() -> Int {{\n  handle both(5, true) {{\n    throw(v) => v,\n  }}\n}}\n",
        THROW
    );
    ok(&src);
}

// ---------------------------------------------------------------------------
// Op modifiers

#[test]
fn fun_clause_must_be_tail_resumptive() {
    let base = "effect Get {\n  tail get() -> Int,\n}\nfn f(body: () -> Int ! {Get}) -> Int {\n  handle body() {\n    get() => CLAUSE,\n  }\n}\n";
    ok(&base.replace("CLAUSE", "resume(1)"));
    rejects(&base.replace("CLAUSE", "1 + resume(1)"), "E_NOT_TAIL_RESUMPTIVE");
}

#[test]
fn abort_clause_has_no_resume() {
    let src = format!("{}fn f(body: () -> Int ! {{Throw[Int]}}) -> Int {{\n  handle body() {{\n    throw(v) => resume(v),\n  }}\n}}\n", THROW);
    rejects(&src, "E_RESUME_IN_ABORT");
}

// ---------------------------------------------------------------------------
// Named handlers (skolems)

const CAP: &str = "cap effect Cap {\n  get() -> Int,\n}\n";

#[test]
fn named_handler_capability_is_usable_inside() {
    ok(&format!("{}fn f() -> Int {{\n  handle h.get() + 1 as h {{\n    get() => resume(41),\n  }}\n}}\n", CAP));
}

#[test]
fn cap_effect_needs_a_named_handler() {
    rejects(&format!("{}fn f(body: () -> Int ! {{Cap}}) -> Int {{\n  handle body() {{\n    get() => resume(1),\n  }}\n}}\n", CAP), "E_CAP_UNNAMED");
}

#[test]
fn skolem_escape_via_return_value() {
    rejects(&format!("{}fn f() {{\n  handle h as h {{\n    get() => resume(1),\n  }}\n}}\n", CAP), "E_SKOLEM_ESCAPE");
}

#[test]
fn skolem_escape_via_closure() {
    rejects(&format!("{}fn f() {{\n  handle fn() {{ h.get() }} as h {{\n    get() => resume(1),\n  }}\n}}\n", CAP), "E_SKOLEM_ESCAPE");
}

#[test]
fn skolem_escape_via_effect_argument() {
    let src = format!(
        "{}{}fn f() -> Int {{\n  let g = handle (handle throw(fn() {{ h.get() }}) as h {{\n    get() => resume(1),\n  }}) {{\n    throw(k) => k,\n  }};\n  0\n}}\n",
        CAP, THROW
    );
    rejects(&src, "E_SKOLEM_ESCAPE");
}

// ---------------------------------------------------------------------------
// Send and ThreadSafe

const SPAWN: &str = "fn spawn(x: a) -> Unit where Send[a] { () }\n";

#[test]
fn send_accepts_plain_data_and_pure_closures() {
    ok(&format!("{}fn f() -> Unit {{\n  spawn(1);\n  spawn(fn() {{ 2 }})\n}}\n", SPAWN));
}

#[test]
fn send_rejects_a_continuation() {
    let base = format!("{}effect Ask {{\n  ask() -> Int,\n}}\nfn f(body: () -> Int ! {{Ask}}) -> Int {{\n  handle body() {{\n    ask() => {{ SEND; resume(1) }},\n  }}\n}}\n", SPAWN);
    rejects(&base.replace("SEND", "spawn(resume)"), "E_NOT_SEND");
    rejects(&base.replace("SEND", "spawn(fn() { resume(2) })"), "E_NOT_SEND");
}

#[test]
fn thread_safe_rows() {
    let base = "fn par(f: () -> a ! e) -> a ! e where ThreadSafe[e] { f() }\nfn g() -> Float ! {Console, Rand} { BODY }\n";
    ok(&base.replace("BODY", "par(fn() { println(\"x\"); 1.0 })"));
    rejects(&base.replace("BODY", "par(fn() { uniform() })"), "E_NOT_THREADSAFE");
    rejects("fn par(f: () -> a ! e) -> a ! e where ThreadSafe[e] { f() }\nfn h(f: () -> Int ! e) -> Int ! e { par(f) }\n", "E_NOT_THREADSAFE");
}

// ---------------------------------------------------------------------------
// Hidden Diverge and @total

const FACT: &str = "pub fn fact(n: Int) -> Int {\n  if n <= 1 { 1 } else { n * fact(n - 1) }\n}\n";

#[test]
fn unmarked_pub_fn_may_diverge() {
    ok(FACT);
    rejects(&format!("{}@total pub fn six() -> Int {{ fact(3) }}\n", FACT), "E_DIVERGENCE");
    ok(&format!("{}pub fn six() -> Int {{ fact(3) }}\n", FACT));
}

#[test]
fn total_rejects_unbounded_recursion() {
    rejects("@total fn spin(n: Int) -> Int { spin(n + 1) }\n", "E_NOT_TOTAL");
    ok("fn spin(n: Int) -> Int { spin(n + 1) }\n");
    // Legacy `Div` still names Diverge.
    ok("fn spin(n: Int) -> Int ! {Div} { spin(n + 1) }\n");
}

#[test]
fn total_accepts_structural_recursion() {
    ok("type Nat = Z | S(Nat)\n@total fn plus(a: Nat, b: Nat) -> Nat {\n  match a {\n    Z => b,\n    S(m) => S(plus(m, b)),\n  }\n}\n");
}

#[test]
fn private_helpers_infer_divergence() {
    let src = "type Nat = Z | S(Nat)\nfn count(n: Nat) -> Int {\n  match n {\n    Z => 0,\n    S(m) => 1 + count(m),\n  }\n}\nfn loop_(n: Int) -> Int { loop_(n) }\n";
    ok(&format!("{}@total fn a() -> Int {{ count(S(Z)) }}\n", src));
    rejects(&format!("{}@total fn b() -> Int {{ loop_(1) }}\n", src), "E_DIVERGENCE");
}

#[test]
fn total_map_callbacks() {
    ok("@total fn incr(xs: Array[Int]) -> Array[Int] { map(xs, fn(x) { x + 1 }) }\n");
    rejects(&format!("{}@total fn facts(xs: Array[Int]) -> Array[Int] {{ map(xs, fact) }}\n", FACT), "E_DIVERGENCE");
    ok(&format!("{}fn facts(xs: Array[Int]) -> Array[Int] {{ map(xs, fact) }}\n", FACT));
}

#[test]
fn total_callback_types() {
    // A row-less callback may diverge; `total` makes it terminate.
    rejects("@total fn ap(f: (Int) -> Int, x: Int) -> Int { f(x) }\n", "E_DIVERGENCE");
    ok("@total fn ap(f: total (Int) -> Int, x: Int) -> Int { f(x) }\n");
    ok("@total fn ap(f: (Int) -> Int ! e, x: Int) -> Int ! e { f(x) }\n");
}

#[test]
fn mutual_structural_recursion_is_total() {
    ok("type Nat = Z | S(Nat)\n\
@total fn even(n: Nat) -> Bool {\n  match n {\n    Z => true,\n    S(m) => odd(m),\n  }\n}\n\
@total fn odd(n: Nat) -> Bool {\n  match n {\n    Z => false,\n    S(m) => even(m),\n  }\n}\n");
}

#[test]
fn mutual_non_structural_recursion_is_not_total() {
    rejects("@total fn ping(n: Int) -> Int { pong(n) }\n@total fn pong(n: Int) -> Int { ping(n) }\n", "E_NOT_TOTAL");
    // Structural on one edge only: `odd` passes `n` back unchanged.
    rejects(
        "type Nat = Z | S(Nat)\n@total fn even(n: Nat) -> Bool {\n  match n {\n    Z => true,\n    S(m) => odd(m),\n  }\n}\n@total fn odd(n: Nat) -> Bool { even(n) }\n",
        "E_NOT_TOTAL",
    );
}

#[test]
fn while_is_not_total() {
    rejects("@total fn w(n: Int) -> Int {\n  var i = 0;\n  while i < n {\n    i += 1;\n  };\n  i\n}\n", "E_NOT_TOTAL");
}

// ---------------------------------------------------------------------------
// Row aliases

const FS_ROW: &str = "effect ReadFS {\n  rd(p: String) -> String,\n}\neffect WriteFS {\n  wr(p: String, c: String) -> Unit,\n}\nrow Files = {ReadFS, WriteFS}\n";

#[test]
fn row_alias_expands() {
    ok(&format!("{}fn copy(a: String, b: String) -> Unit ! {{Files}} {{ wr(b, rd(a)) }}\n", FS_ROW));
    rejects(&format!("{}fn copy(a: String, b: String) -> Unit ! {{ReadFS}} {{ wr(b, rd(a)) }}\n", FS_ROW), "E_UNHANDLED_EFFECT");
}

#[test]
fn handling_a_row_alias_is_rejected() {
    let src = format!("{}fn f(body: () -> String ! {{Files}}) -> String {{\n  handle body() {{\n    Files::rd(p) => resume(\"\"),\n  }}\n}}\n", FS_ROW);
    rejects(&src, "E_HANDLE_ROW_ALIAS");
}

#[test]
fn cyclic_row_aliases_are_rejected() {
    rejects("row A = {B}\nrow B = {A}\n", "E_CYCLIC_ALIAS");
}

// ---------------------------------------------------------------------------
// Visibility and modules

#[test]
fn pub_pkg_is_visible_in_the_package() {
    let c = modules("use util\nfn f() -> Int { util::helper(1) }\n", &[("util.ker", "pub(pkg) fn helper(n: Int) -> Int { n + 1 }\n")]);
    assert!(c.ok(), "{}", c.render());
    let c = modules("use util\nfn f() -> Int { util::hidden(1) }\n", &[("util.ker", "fn hidden(n: Int) -> Int { n + 1 }\n")]);
    assert!(!c.ok());
}

#[test]
fn pub_use_reexports() {
    let c = modules(
        "use facade\nfn f() -> Int { facade::inc(1) }\n",
        &[("facade.ker", "pub use inner::inc\n"), ("inner.ker", "pub fn inc(n: Int) -> Int { n + 1 }\n")],
    );
    assert!(c.ok(), "{}", c.render());
    // A plain `use` does not re-export.
    let c = modules(
        "use facade\nfn f() -> Int { facade::inc(1) }\n",
        &[("facade.ker", "use inner::inc\n"), ("inner.ker", "pub fn inc(n: Int) -> Int { n + 1 }\n")],
    );
    assert!(!c.ok());
}

#[test]
fn module_cycles_are_rejected() {
    let c = modules("use a\nfn f() -> Int { a::x() }\n", &[("a.ker", "use b\npub fn x() -> Int { 1 }\n"), ("b.ker", "use a\npub fn y() -> Int { 2 }\n")]);
    assert!(codes(&c).iter().any(|x| x == "E_MODULE_CYCLE"), "{:?}\n{}", codes(&c), c.render());
}

// ---------------------------------------------------------------------------
// Named-field patterns

const SHAPE: &str = "type Shape = Circle { r: Float } | Rect { w: Float, h: Float } | Empty\n";

#[test]
fn named_field_patterns_with_punning_and_rest() {
    let c = ok(&format!(
        "{}fn area(s: Shape) -> Float {{\n  match s {{\n    Circle {{ r }} => r * r,\n    Rect {{ w, h, .. }} => w * h,\n    Empty => 0.0,\n  }}\n}}\nfn width(s: Shape) -> Float {{\n  match s {{\n    Rect {{ w = x, .. }} => x,\n    _ => 0.0,\n  }}\n}}\nfn main() -> Float {{ area(Rect(1.0, 2.0)) + width(Circle(1.0)) }}\n",
        SHAPE
    ));
    assert!(c.ok());
}

#[test]
fn named_field_pattern_errors() {
    rejects(&format!("{}fn f(s: Shape) -> Float {{\n  match s {{\n    Rect {{ w }} => w,\n    _ => 0.0,\n  }}\n}}\n", SHAPE), "E_MISSING_FIELD");
    rejects(&format!("{}fn f(s: Shape) -> Float {{\n  match s {{\n    Rect {{ z, .. }} => z,\n    _ => 0.0,\n  }}\n}}\n", SHAPE), "E_UNKNOWN_FIELD");
}

#[test]
fn named_field_patterns_count_for_exhaustiveness() {
    rejects(&format!("{}fn f(s: Shape) -> Float {{\n  match s {{\n    Rect {{ w, .. }} => w,\n  }}\n}}\n", SHAPE), "E_NONEXHAUSTIVE");
}

#[test]
fn struct_patterns() {
    ok("struct P { x: Int, y: Int }\nfn sum(p: P) -> Int {\n  let P { x, y } = p;\n  x + y\n}\nfn fst(p: P) -> Int {\n  match p {\n    P { x, .. } => x,\n  }\n}\nfn main() -> Int { sum(P(1, 2)) + fst(P(3, 4)) }\n");
}

// ---------------------------------------------------------------------------
// Annotations and attributes

#[test]
fn unbound_type_variables_in_local_annotations() {
    rejects("fn f(x: Int) -> Int {\n  let y: a = x;\n  y\n}\n", "E_UNBOUND_TYPE_VAR");
    ok("fn f(x: Int) -> Int {\n  let y: _ = x;\n  y\n}\n");
    ok("fn f(x: a) -> a {\n  let y: a = x;\n  y\n}\n");
}

#[test]
fn reserved_attributes_name_their_milestone() {
    for attr in ["@fbip", "@tco", "@kernel"] {
        let c = rejects(&format!("{} fn f(x: Int) -> Int {{ x }}\n", attr), "E_RESERVED_ATTRIBUTE");
        let d = c.errors().find(|d| d.code == "E_RESERVED_ATTRIBUTE").unwrap();
        assert!(d.message.contains("v0."), "{}", d.message);
    }
}

#[test]
fn logged_under_a_capture_handler_dups_console() {
    let src = "fn logged(body: () -> a ! e) -> a ! {Console | e} {\n  println(\"start\");\n  body()\n}\n\
fn capture(body: () -> a ! {Console | e}) -> a ! e {\n  handle body() {\n    println(s) => resume(()),\n    print(s) => resume(()),\n    read_line() => resume(\"\"),\n    bench_reset_stats() => resume(()),\n    bench_report_stats(l) => resume(()),\n  }\n}\n\
fn main() -> Int { capture(fn() { logged(fn() { println(\"hi\"); 1 }) }) }\n";
    let c = ok(src);
    assert!(duped(&c, "Console"), "dups: {:?}", c.typed.dups);
}

// ---------------------------------------------------------------------------
// Runtime gate: these check, but don't lower yet.

fn lowering_codes(src: &str) -> Vec<String> {
    let c = ok(src);
    match ker::lower::lower_program(&c) {
        Ok(_) => vec![],
        Err(ds) => ds.into_iter().map(|d| d.code).collect(),
    }
}

#[test]
fn named_handlers_finally_and_first_class_resume_are_runtime_gated() {
    let named = format!("{}fn main() -> Int {{\n  handle h.get() as h {{\n    get() => resume(1),\n  }}\n}}\n", CAP);
    assert!(lowering_codes(&named).contains(&"E_UNSUPPORTED_RUNTIME".to_string()));
    let fin = "effect Ask {\n  ask() -> Int,\n}\nfn main() -> Int {\n  handle ask() {\n    ask() => resume(1),\n    finally => (),\n  }\n}\n";
    assert!(lowering_codes(fin).contains(&"E_UNSUPPORTED_RUNTIME".to_string()));
    let first_class = "effect Ask {\n  ask() -> Int,\n}\nfn main() -> Int {\n  handle ask() {\n    ask() => { let k = resume; k(1) },\n  }\n}\n";
    assert!(lowering_codes(first_class).contains(&"E_UNSUPPORTED_RUNTIME".to_string()));
    // Plain handlers still lower.
    assert!(lowering_codes("effect Ask {\n  ask() -> Int,\n}\nfn main() -> Int {\n  handle ask() {\n    ask() => resume(1),\n  }\n}\n").is_empty());
}
