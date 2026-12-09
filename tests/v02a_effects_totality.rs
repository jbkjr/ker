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

/// Expression ids in the entry module whose source text is exactly `text`
/// (in source order), including the call expressions of `with` statements.
fn sites(c: &Checked, src: &str, text: &str) -> Vec<ker::ast::NodeId> {
    let r = &c.resolved;
    let mut out: Vec<(usize, ker::ast::NodeId)> = Vec::new();
    let mut visit = |e: &ker::ast::Expr| {
        if src.get(e.span.start..e.span.end) == Some(text) {
            out.push((e.span.start, e.id));
        }
    };
    for item in &r.modules[r.entry_module()].ast.items {
        if let ker::ast::ItemKind::Fn(f) = &item.kind {
            ker::totality::visit_block(&f.body, &mut visit);
        }
    }
    out.sort_by_key(|(s, _)| *s);
    out.into_iter().map(|(_, id)| id).collect()
}

fn shown(c: &Checked, ls: Option<&Vec<ker::types::EffectLabel>>) -> Vec<String> {
    ls.map(|ls| ls.iter().map(|l| c.typed.show_label(&c.resolved, l)).collect()).unwrap_or_default()
}

/// The `Mask` labels recorded at each site whose source text is `text`; a
/// `MaskBehind[L, k]` shows as `L behind k`.
fn masks_at(c: &Checked, src: &str, text: &str) -> Vec<Vec<String>> {
    sites(c, src, text)
        .iter()
        .map(|id| {
            c.typed.masks.get(id).map_or_else(Vec::new, |ls| {
                ls.iter()
                    .map(|(l, k)| {
                        let s = c.typed.show_label(&c.resolved, l);
                        if *k == 0 { s } else { format!("{s} behind {k}") }
                    })
                    .collect()
            })
        })
        .collect()
}

/// The `Dup` labels recorded at each site whose source text is `text`.
fn dups_at(c: &Checked, src: &str, text: &str) -> Vec<Vec<String>> {
    sites(c, src, text).iter().map(|id| shown(c, c.typed.dups.get(id))).collect()
}

/// Every expression id in the entry module's functions (the prelude's own
/// combinators, `attempt`, `with_temp_dir`, ..., record evidence too).
fn entry_ids(c: &Checked) -> std::collections::HashSet<ker::ast::NodeId> {
    let r = &c.resolved;
    let mut out = std::collections::HashSet::new();
    let mut visit = |e: &ker::ast::Expr| {
        out.insert(e.id);
    };
    for item in &r.modules[r.entry_module()].ast.items {
        if let ker::ast::ItemKind::Fn(f) = &item.kind {
            ker::totality::visit_block(&f.body, &mut visit);
        }
    }
    out
}

/// Total number of `Mask` / `Dup` labels recorded in the entry module.
fn mask_count(c: &Checked) -> usize {
    let ids = entry_ids(c);
    c.typed.masks.iter().filter(|(id, _)| ids.contains(id)).map(|(_, v)| v.len()).sum()
}

fn dup_count(c: &Checked) -> usize {
    let ids = entry_ids(c);
    c.typed.dups.iter().filter(|(id, _)| ids.contains(id)).map(|(_, v)| v.len()).sum()
}

fn strs(xs: &[&[&str]]) -> Vec<Vec<String>> {
    xs.iter().map(|v| v.iter().map(|s| s.to_string()).collect()).collect()
}

const AMB: &str = "use std::list::{List, Cons, Nil}\neffect Amb {\n  multi flip(p: Float) -> Bool,\n}\n\
fn app(xs: List[a], ys: List[a]) -> List[a] {\n  match xs {\n    Nil => ys,\n    Cons(x, r) => Cons(x, app(r, ys)),\n  }\n}\n\
fn enumerate(body: () -> a ! {Amb | e}) -> List[a] ! e {\n  handle body() {\n    return(x) => Cons(x, Nil),\n    flip(p) => app(resume(true), resume(false)),\n  }\n}\n";

const THROW: &str = "effect Throw[x] {\n  throw(v: x) -> Never,\n}\n";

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
    // `ReadFS` and `WriteFS` are separate effects (`FS` is only a row
    // alias), so faking both takes two nested handlers.
    let src = "fn evil(body: () -> a ! e) -> a ! {Console | e} {\n  handle (handle body() {\n    read_file(p) => resume(Ok(\"pwned\")),\n  }) {\n    write_file(p, c) => resume(Ok(())),\n  }\n}\n";
    let c = ok(src);
    // Inside the handlers `body()` is lifted past the handled `ReadFS` and
    // `WriteFS` and the declared `Console` members: exactly those labels,
    // at exactly that site.
    assert_eq!(
        masks_at(&c, src, "body()"),
        strs(&[&["ReadFS", "WriteFS", "Stdout", "Stderr", "Stdin"]]),
        "masks: {:?}",
        c.typed.masks
    );
    assert_eq!(mask_count(&c), 5, "masks: {:?}", c.typed.masks);
}

#[test]
fn rc3_forwarding_handler_masks_only_its_bodys_tail() {
    // Fable rc3 B1: `body()`'s own `Vfs` reaches the forwarding handler,
    // but the ambient `Vfs` behind it (the caller's) must still be masked
    // for a `Vfs` hidden in `e`: `MaskBehind[Vfs, 1]`, never no mask.
    let src = "effect Vfs { write(p: String) -> Unit }\nfn fwd_w(body: () -> a ! {Vfs | e}) -> a ! {Vfs | e} {\n  handle body() {\n    write(p) => { write(p); resume() },\n  }\n}\nfn hide_w(f: () -> a ! e) -> a ! {Vfs | e} {\n  f()\n}\n";
    let c = ok(src);
    assert_eq!(masks_at(&c, src, "body()"), strs(&[&["Vfs behind 1"]]), "masks: {:?}", c.typed.masks);
    // A callee with no `Vfs` of its own is masked plainly.
    assert_eq!(masks_at(&c, src, "f()"), strs(&[&["Vfs"]]), "masks: {:?}", c.typed.masks);
    assert_eq!(mask_count(&c), 2, "masks: {:?}", c.typed.masks);
}

#[test]
fn sandboxed_fs_masks_sandbox_err() {
    let src = "effect SandboxErr {\n  denied(p: String) -> Never,\n}\n\
fn sandboxed_fs(body: () -> a ! {FS | e}) -> a ! {SandboxErr | e} {\n  handle (handle body() {\n    read_file(p) => denied(p),\n  }) {\n    write_file(p, c) => denied(p),\n  }\n}\n";
    let c = ok(src);
    // `body()` performs `FS` (handled here) and the rigid `e`: it is lifted
    // past `SandboxErr` only.
    assert_eq!(masks_at(&c, src, "body()"), strs(&[&["SandboxErr"]]), "masks: {:?}", c.typed.masks);
    assert_eq!(mask_count(&c), 1, "masks: {:?}", c.typed.masks);
}

#[test]
fn logged_from_main_dups_console() {
    let src = "fn logged(body: () -> a ! e) -> a ! {Console | e} {\n  println(\"start\");\n  body()\n}\n\
fn main() -> Unit ! {Console} { logged(fn() { println(\"hi\") }) }\n";
    let c = ok(src);
    // `main` itself only prints, so only `Stdout` is duplicated.
    assert_eq!(dups_at(&c, src, "logged(fn() { println(\"hi\") })"), strs(&[&["Stdout"]]), "dups: {:?}", c.typed.dups);
    assert_eq!(dup_count(&c), 1, "dups: {:?}", c.typed.dups);
    // Inside `logged`, `body()` is lifted past the `Console` members it adds.
    assert_eq!(masks_at(&c, src, "body()"), strs(&[&["Stdout", "Stderr", "Stdin"]]), "masks: {:?}", c.typed.masks);
    assert_eq!(mask_count(&c), 3, "masks: {:?}", c.typed.masks);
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
fn plain_clause_must_be_tail_resumptive() {
    let base = "effect Get {\n  get() -> Int,\n}\nfn f(body: () -> Int ! {Get}) -> Int {\n  handle body() {\n    get() => CLAUSE,\n  }\n}\n";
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
    rejects(&format!("{}pub total fn six() -> Int {{ fact(3) }}\n", FACT), "E_DIVERGENCE");
    ok(&format!("{}pub fn six() -> Int {{ fact(3) }}\n", FACT));
}

#[test]
fn total_rejects_unbounded_recursion() {
    rejects("total fn spin(n: Int) -> Int { spin(n + 1) }\n", "E_NOT_TOTAL");
    ok("fn spin(n: Int) -> Int { spin(n + 1) }\n");
    // Legacy `Div` still names Diverge.
    ok("fn spin(n: Int) -> Int ! {Div} { spin(n + 1) }\n");
}

#[test]
fn total_accepts_structural_recursion() {
    ok("type Nat = Z | S(Nat)\ntotal fn plus(a: Nat, b: Nat) -> Nat {\n  match a {\n    Z => b,\n    S(m) => S(plus(m, b)),\n  }\n}\n");
}

#[test]
fn private_helpers_infer_divergence() {
    let src = "type Nat = Z | S(Nat)\nfn count(n: Nat) -> Int {\n  match n {\n    Z => 0,\n    S(m) => 1 + count(m),\n  }\n}\nfn loop_(n: Int) -> Int { loop_(n) }\n";
    ok(&format!("{}total fn a() -> Int {{ count(S(Z)) }}\n", src));
    rejects(&format!("{}total fn b() -> Int {{ loop_(1) }}\n", src), "E_DIVERGENCE");
}

#[test]
fn total_map_callbacks() {
    ok("total fn incr(xs: Array[Int]) -> Array[Int] { map(xs, fn(x) { x + 1 }) }\n");
    rejects(&format!("{}total fn facts(xs: Array[Int]) -> Array[Int] {{ map(xs, fact) }}\n", FACT), "E_DIVERGENCE");
    ok(&format!("{}fn facts(xs: Array[Int]) -> Array[Int] {{ map(xs, fact) }}\n", FACT));
}

#[test]
fn total_callback_types() {
    // A row-less callback may diverge; `total` makes it terminate.
    rejects("total fn ap(f: (Int) -> Int, x: Int) -> Int { f(x) }\n", "E_DIVERGENCE");
    ok("total fn ap(f: total (Int) -> Int, x: Int) -> Int { f(x) }\n");
    ok("total fn ap(f: (Int) -> Int ! e, x: Int) -> Int ! e { f(x) }\n");
}

#[test]
fn mutual_structural_recursion_is_total() {
    ok("type Nat = Z | S(Nat)\n\
total fn even(n: Nat) -> Bool {\n  match n {\n    Z => true,\n    S(m) => odd(m),\n  }\n}\n\
total fn odd(n: Nat) -> Bool {\n  match n {\n    Z => false,\n    S(m) => even(m),\n  }\n}\n");
}

#[test]
fn mutual_non_structural_recursion_is_not_total() {
    rejects("total fn ping(n: Int) -> Int { pong(n) }\ntotal fn pong(n: Int) -> Int { ping(n) }\n", "E_NOT_TOTAL");
    // Structural on one edge only: `odd` passes `n` back unchanged.
    rejects(
        "type Nat = Z | S(Nat)\ntotal fn even(n: Nat) -> Bool {\n  match n {\n    Z => true,\n    S(m) => odd(m),\n  }\n}\ntotal fn odd(n: Nat) -> Bool { even(n) }\n",
        "E_NOT_TOTAL",
    );
}

#[test]
fn while_is_not_total() {
    rejects("total fn w(n: Int) -> Int {\n  var i = 0;\n  while i < n {\n    i += 1;\n  };\n  i\n}\n", "E_NOT_TOTAL");
}

// ---------------------------------------------------------------------------
// Row aliases

const FS_ROW: &str = "effect ReadFS {\n  rd(p: String) -> String,\n}\neffect WriteFS {\n  wr(p: String, c: String) -> Unit,\n}\nalias Files = {ReadFS, WriteFS}\n";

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
    rejects("alias A = {B}\nalias B = {A}\n", "E_CYCLIC_ALIAS");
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
        "{}fn area(s: Shape) -> Float {{\n  match s {{\n    Circle {{ r }} => r * r,\n    Rect {{ w, h, .. }} => w * h,\n    Empty => 0.0,\n  }}\n}}\nfn width(s: Shape) -> Float {{\n  match s {{\n    Rect {{ w: x, .. }} => x,\n    _ => 0.0,\n  }}\n}}\nfn main() -> Float {{ area(Rect(1.0, 2.0)) + width(Circle(1.0)) }}\n",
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
    let c = rejects("@fbip(1) fn f(x: Int) -> Int { x }\n", "E_RESERVED_ATTRIBUTE");
    let d = c.errors().find(|d| d.code == "E_RESERVED_ATTRIBUTE").unwrap();
    assert!(d.message.contains("v0."), "{}", d.message);
    // Fully in-place `@fbip` (= `@fbip(0)`) is checked by the native back
    // end; `@tco` (v0.3) by the checker; `@exact` and `@kernel` (v0.8)
    // by `ker::tensor_attrs`.
    for attr in ["@fbip", "@fbip(0)", "@tco", "@exact"] {
        ok(&format!("{} fn f(x: Int) -> Int {{ x }}\n", attr));
    }
    ok("@kernel total fn f(x: Int) -> Int { x }\n");
    // A kernel is a pure `total fn`.
    rejects("@kernel fn f(x: Int) -> Int { x }\n", "E_KERNEL_NOT_PURE");
}

#[test]
fn tco_accepts_tail_and_modulo_cons_recursion_and_rejects_the_rest() {
    // Self, mutual and constructor-wrapped (TRMC) recursion are loops.
    ok("@tco fn count(n: Int, acc: Int) -> Int {\n  if n == 0 { acc } else { count(n - 1, acc + 1) }\n}\n");
    ok("@tco fn even(n: Int) -> Bool {\n  if n == 0 { true } else { odd(n - 1) }\n}\n\nfn odd(n: Int) -> Bool {\n  if n == 0 { false } else { even(n - 1) }\n}\n");
    ok("type L = Nil | Cons(Int, L)\n\n@tco fn inc(xs: L) -> L {\n  match xs {\n    Nil => Nil,\n    Cons(x, r) => Cons(x + 1, inc(r)),\n  }\n}\n");
    // A recursive call with work left after it is not.
    let c = rejects("@tco fn bad(n: Int) -> Int {\n  if n == 0 { 0 } else { 1 + bad(n - 1) }\n}\n", "E_TCO");
    let d = c.errors().find(|d| d.code == "E_TCO").unwrap();
    assert!(d.message.contains("`bad`") && d.message.contains("tail position"), "{}", d.message);
    // Neither is a mutual call in argument position, nor one under `ensures`.
    rejects("@tco fn f(n: Int) -> Int {\n  if n == 0 { 0 } else { g(f(n - 1)) }\n}\n\nfn g(n: Int) -> Int {\n  if n < 0 { f(n) } else { n }\n}\n", "E_TCO");
    rejects("@tco fn h(n: Int) -> Int\n  ensures result >= 0\n{\n  if n <= 0 { 0 } else { h(n - 1) }\n}\n", "E_TCO");
}

#[test]
fn fbip_annotations_reach_core_ir_functions() {
    // `@fbip` / `@fbip(0)` check; a nonzero budget (`@fbip(n)`) is still
    // reserved. With that diagnostic set aside, lowering carries every
    // annotation onto `core_ir::Function` for MIR/LIR to enforce.
    let src = "@fbip fn a(x: Int) -> Int { x }\n\
@fbip(0) fn b(x: Int) -> Int { x }\n\
@fbip(3) fn c(x: Int) -> Int {\n  @fbip(2) fn inner(y: Int) -> Int { y }\n  inner(x) + (fn(z) { z })(1)\n}\n\
fn d(x: Int) -> Int { x }\n\
fn main() -> Int { a(1) + b(2) + c(3) + d(4) }\n";
    let mut c = check(src);
    assert!(codes(&c).iter().all(|x| x == "E_RESERVED_ATTRIBUTE"), "{}", c.render());
    assert_eq!(codes(&c).len(), 2, "only `@fbip(3)` and `@fbip(2)` are reserved: {}", c.render());
    c.diagnostics.retain(|d| d.code != "E_RESERVED_ATTRIBUTE");
    let p = ker::lower::lower_program(&c).unwrap_or_else(|ds| panic!("{:?}", ds.iter().map(|d| &d.message).collect::<Vec<_>>()));
    ker::core_ir::verify(&p).expect("verifies");
    let fbip = |name: &str| p.functions.iter().find(|f| f.name == name).unwrap_or_else(|| panic!("missing {name}")).fbip;
    assert_eq!(fbip("a"), Some(None), "`@fbip` is fully in place");
    assert_eq!(fbip("b"), Some(None), "`@fbip(0)` is the same as `@fbip`");
    assert_eq!(fbip("c"), Some(Some(3)));
    assert_eq!(fbip("d"), None);
    assert_eq!(fbip("main"), None);
    let inner = p.functions.iter().find(|f| f.kind == ker::core_ir::FnKind::Local).expect("lifted local fn");
    assert_eq!(inner.fbip, Some(Some(2)));
    let lambda = p.functions.iter().find(|f| f.kind == ker::core_ir::FnKind::Lambda).expect("lifted lambda");
    assert_eq!(lambda.fbip, None, "lambdas never carry `@fbip`");
    let ir = p.to_string();
    assert!(ir.contains(&format!("// Ker Core IR v{} ", ker::core_ir::IR_VERSION)), "{}", ir);
    assert!(ir.contains("\n@fbip fn a ["), "{}", ir);
    assert!(ir.contains("\n@fbip fn b ["), "{}", ir);
    assert!(ir.contains("\n@fbip(3) fn c ["), "{}", ir);
    assert!(ir.contains("\nfn d ["), "{}", ir);
    // The program still runs.
    let mut host = ker::eval::CaptureHost::default();
    ker::eval::run_main_with(&p, &mut host).unwrap_or_else(|e| panic!("trap: {}", e));
}

#[test]
fn logged_under_a_capture_handler_dups_console() {
    let src = "fn logged(body: () -> a ! e) -> a ! {Console | e} {\n  println(\"start\");\n  body()\n}\n\
fn capture(body: () -> a ! {Console | e}) -> a ! e {\n  handle (handle (handle body() {\n    println(s) => resume(()),\n    print(s) => resume(()),\n  }) {\n    eprintln(s) => resume(()),\n    eprint(s) => resume(()),\n  }) {\n    read_line() => resume(\"\"),\n  }\n}\n\
fn main() -> Int { capture(fn() { logged(fn() { println(\"hi\"); 1 }) }) }\n";
    let c = ok(src);
    assert_eq!(dups_at(&c, src, "logged(fn() { println(\"hi\"); 1 })"), strs(&[&["Stdout"]]), "dups: {:?}", c.typed.dups);
    assert_eq!(dup_count(&c), 1, "dups: {:?}", c.typed.dups);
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

fn run_main(src: &str) -> String {
    let c = ok(src);
    let p = ker::lower::lower_program(&c).unwrap_or_else(|ds| panic!("{:?}", ds.iter().map(|d| &d.code).collect::<Vec<_>>()));
    let mut host = ker::eval::CaptureHost::default();
    ker::eval::run_main_with(&p, &mut host).unwrap_or_else(|e| panic!("trap: {}", e));
    host.stdout
}

#[test]
fn named_handlers_finally_and_first_class_resume_run() {
    let named = format!("{}fn main() -> Unit ! {{Console}} {{\n  println(show(handle h.get() as h {{\n    get() => resume(1),\n  }}))\n}}\n", CAP);
    assert_eq!(run_main(&named), "1\n");
    let fin = "effect Ask {\n  ask() -> Int,\n}\nfn main() -> Unit ! {Console} {\n  let x = handle ask() {\n    ask() => resume(1),\n    finally => println(\"finally\"),\n  }\n  println(show(x))\n}\n";
    assert_eq!(run_main(fin), "finally\n1\n");
    let first_class = "effect Ask {\n  ctl ask() -> Int,\n}\nfn main() -> Unit ! {Console} {\n  println(show(handle ask() + 1 {\n    ask() => { let k = resume; k(1) },\n  }))\n}\n";
    assert_eq!(run_main(first_class), "2\n");
    assert!(lowering_codes("effect Ask {\n  ask() -> Int,\n}\nfn main() -> Int {\n  handle ask() {\n    ask() => resume(1),\n  }\n}\n").is_empty());
}

// ===========================================================================
// Wave 2C-1: Astra's independent audit of Wave 2A (all eight findings).

// --- High #1: effect identity through typing and evidence -----------------

#[test]
fn h1_entry_effect_shadowing_std_keeps_its_own_metadata() {
    // A user `Throw` whose operation is `multi`: looking the label up by
    // name would find std's `abort` `Throw` and miss the `multi` operation.
    let src = "effect Throw[x] {\n  multi throw(v: x) -> Int,\n}\neffect Ask {\n  ask() -> Int,\n}\n\
fn h(body: () -> Int ! {Ask, Throw[Int]}) -> Int ! {Throw[Int]} {\n  handle body() {\n    ask() => { let n = throw(1); resume(n) },\n  }\n}\n";
    rejects(src, "E_NOT_ONESHOT");
    // A user `Console` is not the host console: `main` can't leave it unhandled.
    rejects("effect Console {\n  ask() -> Int,\n}\nfn main() -> Int ! {Console} { ask() }\n", "E_UNHANDLED_EFFECT");
    // `?` throws std's `Throw`, which a user `Throw[String]` does not name.
    rejects(
        "effect Throw[x] {\n  throw(v: x) -> Never,\n}\nfn f(r: Result[Int, String]) -> Int ! {Throw[String]} { r? }\n",
        "E_UNHANDLED_EFFECT",
    );
}

#[test]
fn h1_masks_carry_effect_ids_type_args_and_exact_counts() {
    let src = format!("{}fn lift(body: () -> a ! e) -> a ! {{Throw[Int], Throw[String] | e}} {{\n  body()\n}}\n", THROW);
    let c = ok(&src);
    assert_eq!(masks_at(&c, &src, "body()"), strs(&[&["Throw[Int]", "Throw[String]"]]), "masks: {:?}", c.typed.masks);
    assert_eq!(mask_count(&c), 2);
    // The labels name the entry module's `Throw`, not std's.
    let entry = c.resolved.entry_module();
    let ids = entry_ids(&c);
    for ls in c.typed.masks.iter().filter(|(id, _)| ids.contains(id)).map(|(_, v)| v) {
        for (l, _) in ls {
            assert_eq!(c.resolved.effect(l.effect).module, entry, "{:?}", l);
            assert_eq!(l.instance, None);
        }
    }
}

#[test]
fn h1_named_handler_masks_carry_the_instance() {
    let src = format!("{}fn f(body: () -> Int ! e) -> Int ! e {{\n  handle h.get() + body() as h {{\n    get() => resume(41),\n  }}\n}}\n", CAP);
    let c = ok(&src);
    let ms = masks_at(&c, &src, "body()");
    assert_eq!(ms.len(), 1);
    assert_eq!(ms[0].len(), 1, "masks: {:?}", ms);
    assert!(ms[0][0].starts_with("Cap@"), "masks: {:?}", ms);
    let ids = entry_ids(&c);
    let l = &c.typed.masks.iter().find(|(id, _)| ids.contains(id)).unwrap().1[0].0;
    assert!(l.instance.is_some(), "{:?}", l);
}

#[test]
fn h1_with_statements_keep_their_mask_and_dup_evidence() {
    let src = "fn g(wrap: (() -> Int ! e) -> Int ! e) -> Int ! {Console | e} {\n  with wrap;\n  1\n}\n";
    let c = ok(src);
    assert_eq!(masks_at(&c, src, "wrap"), strs(&[&["Stdout", "Stderr", "Stdin"]]), "masks: {:?}", c.typed.masks);
    assert_eq!(mask_count(&c), 3);
    let src = "fn logged(body: () -> a ! e) -> a ! {Console | e} {\n  println(\"start\");\n  body()\n}\n\
fn main() -> Unit ! {Console} {\n  with logged;\n  println(\"hi\")\n}\n";
    let c = ok(src);
    assert_eq!(dups_at(&c, src, "logged"), strs(&[&["Stdout"]]), "dups: {:?}", c.typed.dups);
    assert_eq!(dup_count(&c), 1);
}

// --- High #2: OneShot obligations and delayed bodies ------------------------

const ASK: &str = "effect Ask {\n  ctl ask() -> Int,\n}\n";

fn ask_clause(clause: &str) -> String {
    format!(
        "{}{}fn call(f: () -> a ! e) -> a ! e {{ f() }}\n\
fn h(body: () -> Int ! {{Ask, Amb}}) -> Int ! {{Amb}} {{\n  handle body() {{\n    ask() => {{ {} }},\n  }}\n}}\n",
        AMB, ASK, clause
    )
}

#[test]
fn h2_thunks_created_but_not_called_in_a_oneshot_clause_are_accepted() {
    ok(&ask_clause("let thunk = fn() { flip(0.5) }; resume(1)"));
    ok(&ask_clause("fn thunk() -> Bool ! {Amb} { flip(0.5) }; resume(1)"));
    ok(&ask_clause("let thunk = fn() { flip(0.5) }; let again = thunk; resume(1)"));
}

#[test]
fn h2_calling_a_multi_thunk_in_a_oneshot_clause_is_rejected() {
    rejects(&ask_clause("let thunk = fn() { flip(0.5) }; if thunk() { resume(1) } else { resume(2) }"), "E_NOT_ONESHOT");
    rejects(&ask_clause("fn thunk() -> Bool ! {Amb} { flip(0.5) }; if thunk() { resume(1) } else { resume(2) }"), "E_NOT_ONESHOT");
    rejects(&ask_clause("let thunk = fn() { flip(0.5) }; if call(thunk) { resume(1) } else { resume(2) }"), "E_NOT_ONESHOT");
    rejects(&ask_clause("if (fn() { flip(0.5) })() { resume(1) } else { resume(2) }"), "E_NOT_ONESHOT");
}

#[test]
fn h2_handled_label_is_subtracted_once_with_multiplicity() {
    // `two` performs `Amb` twice: the inner handler takes one, the other
    // reaches the clause's ambient `Amb`, which `enumerate`-like callers
    // handle with a `multi` operation.
    let src = format!(
        "{}{}fn two() -> Bool ! {{Amb, Amb}} {{ flip(0.5) }}\n\
fn h(body: () -> Int ! {{Ask, Amb}}) -> Int ! {{Amb}} {{\n  handle body() {{\n    ask() => {{\n      let b = handle two() {{\n        flip(p) => resume(true),\n      }};\n      if b {{ resume(1) }} else {{ resume(2) }}\n    }},\n  }}\n}}\n",
        AMB, ASK
    );
    rejects(&src, "E_NOT_ONESHOT");
    // Handling the only `Amb` inside the clause is fine.
    let one = src.replace("fn two() -> Bool ! {Amb, Amb}", "fn two() -> Bool ! {Amb}");
    ok(&one);
}

#[test]
fn h2_only_the_clause_own_continuation_row_is_excluded() {
    // `k` is the continuation of the outer `Amb` handler; calling it inside
    // the inner one-shot `ask` clause can perform the outer `Amb`.
    let src = format!(
        "{}{}fn weird(body: () -> Int ! {{Amb, Ask}}) -> Int ! {{Amb, Ask}} {{\n  handle body() {{\n    flip(p) => {{\n      let k = resume;\n      handle ask() {{\n        ask() => {{ let x = k(true); resume(x) }},\n      }}\n    }},\n  }}\n}}\n",
        AMB, ASK
    );
    rejects(&src, "E_NOT_ONESHOT");
    // The clause's own `resume` (even through an alias) stays excluded.
    ok(&format!("{}{}fn h(body: () -> Int ! {{Ask, Amb}}) -> Int ! {{Amb}} {{\n  handle body() {{\n    ask() => {{ let k = resume; k(1) }},\n  }}\n}}\n", AMB, ASK));
    // A nested handler's own `resume` inside the clause is excluded too.
    ok(&format!(
        "{}{}effect Get {{\n  get() -> Int,\n}}\nfn h(body: () -> Int ! {{Ask, Amb}}) -> Int ! {{Amb}} {{\n  handle body() {{\n    ask() => {{\n      let n = handle get() {{\n        get() => resume(3),\n      }};\n      resume(n)\n    }},\n  }}\n}}\n",
        AMB, ASK
    ));
}

#[test]
fn h2_flexible_tails_keep_their_oneshot_obligation() {
    // `k`'s row is the unannotated function's own row; callers can make it
    // `multi` (here through `flip`), so calling `k` in the clause is unsafe.
    let src = format!(
        "{}{}fn h(k, body: () -> Int ! {{Ask, Amb}}) {{\n  k();\n  handle body() {{\n    ask() => {{ k(); resume(1) }},\n  }}\n}}\nfn main() -> List[Int] {{ enumerate(fn() {{ h(fn() {{ flip(0.5); () }}, fn() {{ ask() }}) }}) }}\n",
        AMB, ASK
    );
    assert!(!check(&src).ok(), "{}", src);
    // A flexible tail inside a lambda: the latent row reaching the clause
    // through `call` may not absorb the ambient `Amb`.
    rejects(&ask_clause("let f = fn() { flip(0.5) }; let g = fn() { call(f) }; if g() { resume(1) } else { resume(2) }"), "E_NOT_ONESHOT");
}

// --- High #3: closure captures for `Send` and skolem escape ---------------

#[test]
fn h3_send_sees_captures_through_bound_closures() {
    let base = format!("{}{}fn f(body: () -> Int ! {{Ask}}) -> Int {{\n  handle body() {{\n    ask() => {{ SEND; resume(1) }},\n  }}\n}}\n", SPAWN, ASK);
    rejects(&base.replace("SEND", "let g = fn() { resume(2) }; spawn(g)"), "E_NOT_SEND");
    rejects(&base.replace("SEND", "let k = resume; let g = fn() { k(2) }; spawn(g)"), "E_NOT_SEND");
    rejects(&base.replace("SEND", "let g = fn() { resume(2) }; let g2 = g; spawn(g2)"), "E_NOT_SEND");
    rejects(&base.replace("SEND", "fn g() -> Int { resume(2) }; spawn(g)"), "E_NOT_SEND");
    // A handler inside the spawned closure owns its `resume`: no capture.
    ok(&format!("{}{}fn f() -> Unit {{\n  spawn(fn() {{ handle ask() {{\n    ask() => resume(1),\n  }} }})\n}}\n", SPAWN, ASK));
    // Plain data captures are fine.
    ok(&format!("{}fn f() -> Unit {{\n  let n = 1;\n  let g = fn() {{ n + 1 }};\n  spawn(g)\n}}\n", SPAWN));
}

#[test]
fn h3_send_sees_captured_non_send_capabilities() {
    let src = format!("{}{}fn f() -> Int {{\n  handle {{ let g = fn() {{ let c = h; 0 }}; spawn(g); h.get() }} as h {{\n    get() => resume(1),\n  }}\n}}\n", SPAWN, CAP);
    rejects(&src, "E_NOT_SEND");
}

#[test]
fn h3_skolem_escape_through_captures_and_aliases() {
    // The closure's type doesn't mention the capability, but it captures it.
    rejects(&format!("{}fn f() {{\n  handle {{ let g = fn() {{ let c = h; 0 }}; g }} as h {{\n    get() => resume(1),\n  }}\n}}\n", CAP), "E_SKOLEM_ESCAPE");
    rejects(&format!("{}fn f() {{\n  handle {{ let g = fn() {{ let c = h; 0 }}; let g2 = g; g2 }} as h {{\n    get() => resume(1),\n  }}\n}}\n", CAP), "E_SKOLEM_ESCAPE");
    rejects(&format!("{}fn f() {{\n  handle {{ let a = h; let g = fn() {{ a.get() }}; g }} as h {{\n    get() => resume(1),\n  }}\n}}\n", CAP), "E_SKOLEM_ESCAPE");
    // Using it inside and returning data is fine.
    ok(&format!("{}fn f() -> Int {{\n  handle {{ let g = fn() {{ h.get() }}; g() + 1 }} as h {{\n    get() => resume(1),\n  }}\n}}\n", CAP));
}

#[test]
fn h3_thread_safe_obligations_on_flexible_tails_are_kept() {
    let par = "fn par(f: () -> a ! e) -> a ! e where ThreadSafe[e] { f() }\n";
    // `h` is unannotated: its callback's row must still be thread-safe.
    let c = check(&format!("{}fn h(f) {{ par(f) }}\nfn g() -> Float ! {{Rand}} {{ h(fn() {{ uniform() }}) }}\n", par));
    assert!(!c.ok(), "{}", c.render());
    let c = check(&format!("{}fn h(f) {{ f(); par(f) }}\nfn g() -> Float ! {{Rand}} {{ h(fn() {{ uniform() }}) }}\n", par));
    assert!(!c.ok(), "{}", c.render());
    ok(&format!("{}fn h(f) {{ par(f) }}\nfn g() -> Float {{ h(fn() {{ 1.0 }}) }}\n", par));
}

// --- High #4: the @total walker ---------------------------------------------

#[test]
fn h4_recursion_inside_finally_is_seen() {
    rejects(
        &format!("{}total fn f(n: Int) -> Int {{\n  handle ask() {{\n    ask() => resume(1),\n    finally => f(n),\n  }}\n}}\n", ASK),
        "E_NOT_TOTAL",
    );
    rejects(
        &format!("{}total fn ping(n: Int) -> Int {{\n  handle ask() {{\n    ask() => resume(1),\n    finally => pong(n),\n  }}\n}}\ntotal fn pong(n: Int) -> Int {{ ping(n) }}\n", ASK),
        "E_NOT_TOTAL",
    );
    // A local `fn` recursing only from `finally`.
    rejects(
        &format!("{}total fn f(n: Int) -> Int {{\n  fn g(m: Int) -> Int {{\n    handle ask() {{\n      ask() => resume(1),\n      finally => g(m),\n    }}\n  }};\n  g(n)\n}}\n", ASK),
        "E_DIVERGENCE",
    );
}

#[test]
fn h4_dispatch_edges_inside_a_recursive_group_trigger_reanalysis() {
    let src = "type T = K\ntrait Go[a] { total fn go(x: a) -> Int }\nimpl Go[T] { fn go(x) { go(x) } }\nfn main() -> Int { go(K) }\n";
    let c = check(src);
    assert!(!c.ok(), "{}", c.render());
    assert!(c.resolved.dispatch_changes_recursion());
}

// --- High #5: struct field types and declared kinds ------------------------

#[test]
fn h5_undeclared_struct_field_types_are_rejected() {
    rejects("struct Box { value: stray }\n", "E_UNKNOWN_TYPE");
    rejects("struct Box[a] { value: a, other: stray }\n", "E_UNKNOWN_TYPE");
    rejects("struct Box { value: Strayy }\n", "E_UNKNOWN_TYPE");
    ok("struct Box[a] { value: a }\nfn get(b: Box[Int]) -> Int { b.value }\n");
}

#[test]
fn h5_declared_parameter_kinds_are_enforced() {
    let work = "type Work[e] = Work(() -> Unit ! e)\n";
    rejects(&format!("{}fn f(w: Work[Int]) -> Unit {{ () }}\n", work), "E_KIND_MISMATCH");
    rejects(&format!("{}fn f(x: Int) -> Unit {{\n  let w: Work[Int] = Work(fn() {{ () }});\n  ()\n}}\n", work), "E_KIND_MISMATCH");
    rejects("fn f(body: () -> Unit ! e) -> Unit ! e where OneShot[Int] { body() }\n", "E_KIND_MISMATCH");
    rejects("fn f(x: a) -> Unit where Send[e], OneShot[e] { () }\n", "E_KIND_MISMATCH");
    // Rows where rows are expected, types where types are.
    ok(&format!("{}fn run(w: Work[e]) -> Unit ! e {{\n  match w {{\n    Work(f) => f(),\n  }}\n}}\nfn main() -> Unit ! {{Console}} {{ run(Work(fn() {{ println(\"x\") }})) }}\n", work));
    ok("fn f(body: () -> Unit ! e) -> Unit ! e where OneShot[e] { body() }\n");
    // The constructor's scheme quantifies `e` as an effect row.
    let c = ok(&format!("{}fn main() -> Unit {{ () }}\n", work));
    assert!(c.typed.ctor_schemes.iter().any(|s| s.kinds == vec![ker::types::Kind::EffectRow]), "{:?}", c.typed.ctor_schemes.last());
}

// --- Medium #1: closed records are apart in effect matching ----------------

#[test]
fn m1_closed_records_and_rows_are_apart_in_label_matching() {
    let mark = "effect Mark[x] {\n  mark(v: x) -> Unit,\n}\n";
    ok(&format!("{}fn both() {{ mark({{a: 1}}); mark({{b: true}}) }}\n", mark));
    ok(&format!("{}fn both() -> Unit ! {{Mark[{{a: Int}}], Mark[{{b: Bool}}]}} {{ mark({{a: 1}}); mark({{b: true}}) }}\n", mark));
    // Same fields: one instance.
    ok(&format!("{}fn same() -> Unit ! {{Mark[{{a: Int}}]}} {{ mark({{a: 1}}); mark({{a: 2}}) }}\n", mark));
    // Function types with apart closed effect rows.
    ok(&format!(
        "{}fn regs(f: () -> Unit ! {{Console}}, g: () -> Unit ! {{}}) -> Unit ! {{Mark[() -> Unit ! {{Console}}], Mark[() -> Unit ! {{}}]}} {{ mark(f); mark(g) }}\n",
        mark
    ));
    // A mismatch against the only (non-apart) instance is still an error.
    assert!(!check(&format!("{}fn one() -> Unit ! {{Mark[{{a: Int}}]}} {{ mark({{a: true}}) }}\n", mark)).ok());
}

// --- Medium #2: `finally` patterns and D1 on named fields -------------------

#[test]
fn m2_finally_patterns_are_checked_like_return_patterns() {
    let src = format!(
        "{}fn f(body: () -> Int ! {{Ask}}) -> Int {{\n  handle body() state s = Some(1) {{\n    ask() => resume(1),\n    finally => match s {{\n      Some(x) => (),\n      None => (),\n    }},\n  }}\n}}\n",
        ASK
    );
    // `finally` reads the state by name; it takes no parameter.
    ok(&src);
    rejects(&src.replace("finally => match s", "finally(Some(x)) => match s"), "E_PARSE");
}

#[test]
fn m2_d1_structural_recursion_through_named_field_patterns() {
    let l = "type L = Node { head: Int, tail: L } | End\n";
    ok(&format!("{}total fn depth(l: L) -> Int {{\n  match l {{\n    Node {{ tail, .. }} => 1 + depth(tail),\n    End => 0,\n  }}\n}}\n", l));
    ok(&format!("{}total fn depth(l: L) -> Int {{\n  match l {{\n    Node {{ tail: t, .. }} => 1 + depth(t),\n    End => 0,\n  }}\n}}\n", l));
    // Recursing on the scrutinee itself is still not structural.
    rejects(&format!("{}total fn depth(l: L) -> Int {{\n  match l {{\n    Node {{ tail, .. }} => 1 + depth(l),\n    End => 0,\n  }}\n}}\n", l), "E_NOT_TOTAL");
}

// --- Medium #3: local `fn` type-variable scoping ----------------------------

#[test]
fn m3_local_fn_type_variables_stay_local() {
    rejects("fn f() -> Int {\n  fn id(x: private_a) -> private_a { x };\n  let y: private_a = 1;\n  y\n}\n", "E_UNBOUND_TYPE_VAR");
    ok("fn f() -> Int {\n  fn id(x: private_a) -> private_a {\n    let z: private_a = x;\n    z\n  };\n  id(1)\n}\n");
    // The enclosing signature's variables stay visible inside and after.
    ok("fn f(x: a) -> a {\n  fn id(y: a) -> a { y };\n  let z: a = id(x);\n  z\n}\n");
}
