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

/// Unconsumed ambient labels lifted over a callee's tail in `c`, with how many
/// equal callee labels sit in front of each (`MaskBehind[L, k]`).
fn coercion_masks(c: &ker::types::RowCoercion) -> Vec<(&ker::types::EffectLabel, usize)> {
    if !c.has_tail {
        return Vec::new();
    }
    let mut used = vec![false; c.amb.len()];
    for (_, t) in &c.callee {
        if let ker::types::CoercionTarget::Amb(j) = *t {
            if let Some(u) = used.get_mut(j) {
                *u = true;
            }
        }
    }
    c.amb
        .iter()
        .enumerate()
        .filter(|(j, _)| !used[*j])
        .map(|(j, l)| {
            let k = c
                .callee
                .iter()
                .filter(|(cl, t)| cl == l && matches!(*t, ker::types::CoercionTarget::Amb(j2) if j2 < j))
                .count();
            (l, k)
        })
        .collect()
}

/// Ambient labels contracted (targeted more than once) in `c`.
fn coercion_dups(c: &ker::types::RowCoercion) -> Vec<&ker::types::EffectLabel> {
    let mut seen = vec![false; c.amb.len()];
    let mut out = Vec::new();
    for (_, t) in &c.callee {
        if let ker::types::CoercionTarget::Amb(j) = *t {
            if let Some(s) = seen.get_mut(j) {
                if *s {
                    out.push(&c.amb[j]);
                } else {
                    *s = true;
                }
            }
        }
    }
    out
}

/// The `Mask` labels recorded at each site whose source text is `text`; a
/// `MaskBehind[L, k]` shows as `L behind k`.
fn masks_at(c: &Checked, src: &str, text: &str) -> Vec<Vec<String>> {
    sites(c, src, text)
        .iter()
        .map(|id| {
            c.typed.coercions.get(id).map_or_else(Vec::new, |cs| {
                cs.iter()
                    .flat_map(coercion_masks)
                    .map(|(l, k)| {
                        let s = c.typed.show_label(&c.resolved, l);
                        if k == 0 { s } else { format!("{s} behind {k}") }
                    })
                    .collect()
            })
        })
        .collect()
}

/// The `Dup` labels recorded at each site whose source text is `text`.
fn dups_at(c: &Checked, src: &str, text: &str) -> Vec<Vec<String>> {
    sites(c, src, text)
        .iter()
        .map(|id| {
            c.typed.coercions.get(id).map_or_else(Vec::new, |cs| {
                cs.iter().flat_map(coercion_dups).map(|l| c.typed.show_label(&c.resolved, l)).collect()
            })
        })
        .collect()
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
    c.typed.coercions.iter().filter(|(id, _)| ids.contains(id)).flat_map(|(_, cs)| cs).map(|c| coercion_masks(c).len()).sum()
}

fn dup_count(c: &Checked) -> usize {
    let ids = entry_ids(c);
    c.typed.coercions.iter().filter(|(id, _)| ids.contains(id)).flat_map(|(_, cs)| cs).map(|c| coercion_dups(c).len()).sum()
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
        "coercions: {:?}",
        c.typed.coercions
    );
    assert_eq!(mask_count(&c), 5, "coercions: {:?}", c.typed.coercions);
}

#[test]
fn rc3_forwarding_handler_masks_only_its_bodys_tail() {
    // Fable rc3 B1: `body()`'s own `Vfs` reaches the forwarding handler,
    // but the ambient `Vfs` behind it (the caller's) must still be masked
    // for a `Vfs` hidden in `e`: `MaskBehind[Vfs, 1]`, never no mask.
    let src = "effect Vfs { write(p: String) -> Unit }\nfn fwd_w(body: () -> a ! {Vfs | e}) -> a ! {Vfs | e} {\n  handle body() {\n    write(p) => { write(p); resume() },\n  }\n}\nfn hide_w(f: () -> a ! e) -> a ! {Vfs | e} {\n  f()\n}\n";
    let c = ok(src);
    assert_eq!(masks_at(&c, src, "body()"), strs(&[&["Vfs behind 1"]]), "coercions: {:?}", c.typed.coercions);
    // A callee with no `Vfs` of its own is masked plainly.
    assert_eq!(masks_at(&c, src, "f()"), strs(&[&["Vfs"]]), "coercions: {:?}", c.typed.coercions);
    assert_eq!(mask_count(&c), 2, "coercions: {:?}", c.typed.coercions);
}

#[test]
fn sandboxed_fs_masks_sandbox_err() {
    let src = "effect SandboxErr {\n  denied(p: String) -> Never,\n}\n\
fn sandboxed_fs(body: () -> a ! {FS | e}) -> a ! {SandboxErr | e} {\n  handle (handle body() {\n    read_file(p) => denied(p),\n  }) {\n    write_file(p, c) => denied(p),\n  }\n}\n";
    let c = ok(src);
    // `body()` performs `FS` (handled here) and the rigid `e`: it is lifted
    // past `SandboxErr` only.
    assert_eq!(masks_at(&c, src, "body()"), strs(&[&["SandboxErr"]]), "coercions: {:?}", c.typed.coercions);
    assert_eq!(mask_count(&c), 1, "coercions: {:?}", c.typed.coercions);
}

#[test]
fn logged_from_main_dups_console() {
    let src = "fn logged(body: () -> a ! e) -> a ! {Console | e} {\n  println(\"start\");\n  body()\n}\n\
fn main() -> Unit ! {Console} { logged(fn() { println(\"hi\") }) }\n";
    let c = ok(src);
    // `main` itself only prints, so only `Stdout` is duplicated.
    assert_eq!(dups_at(&c, src, "logged(fn() { println(\"hi\") })"), strs(&[&["Stdout"]]), "coercions: {:?}", c.typed.coercions);
    assert_eq!(dup_count(&c), 1, "coercions: {:?}", c.typed.coercions);
    // Inside `logged`, `body()` is lifted past the `Console` members it adds.
    assert_eq!(masks_at(&c, src, "body()"), strs(&[&["Stdout", "Stderr", "Stdin"]]), "coercions: {:?}", c.typed.coercions);
    assert_eq!(mask_count(&c), 3, "coercions: {:?}", c.typed.coercions);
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
fn skolem_escape_is_reported_whatever_the_expected_type() {
    // An annotated result can't hold the capability's label, so the body's
    // value doesn't fit it; that is still the capability escaping.
    for (ret, clause) in [("() -> Int", ""), ("(Int, () -> Int)", ""), ("() -> Int", "\n    return(g) => g,")] {
        let body = if ret.starts_with('(') && ret.contains(", ") { "(1, g)" } else { "g" };
        let src = format!("{}fn f() -> {} {{\n  handle {{ let g = fn() {{ h.get() }}; {} }} as h {{\n    get() => resume(1),{}\n  }}\n}}\n", CAP, ret, body, clause);
        let c = rejects(&src, "E_SKOLEM_ESCAPE");
        assert!(!codes(&c).iter().any(|x| x == "E_TYPE_MISMATCH"), "{}", c.render());
    }
    // A type that mentions the capability names it as written.
    let c = check(&format!("{}fn f() {{\n  handle {{ let g = fn() {{ h.get() }}; let s: () -> String = g; 0 }} as h {{\n    get() => resume(1),\n  }}\n}}\n", CAP));
    assert!(c.render().contains("Cap@h"), "{}", c.render());
}

#[test]
fn nested_named_handlers_of_one_effect_stay_apart() {
    ok("cap effect H[a] {\n  ctl op(x: a) -> a\n}\nfn two(x: a, y: b) -> (b, a) {\n  handle {\n    handle { let p = h.op(x); let q = k.op(y); (q, p) } as k { op(v) => resume(v) }\n  } as h { op(v) => resume(v) }\n}\n");
}

#[test]
fn skolem_escape_via_effect_argument() {
    let src = format!(
        "{}{}fn f() -> Int {{\n  let g = handle (handle throw(fn() {{ h.get() }}) as h {{\n    get() => resume(1),\n  }}) {{\n    throw(k) => k,\n  }};\n  0\n}}\n",
        CAP, THROW
    );
    rejects(&src, "E_SKOLEM_ESCAPE");
    // A named handler's arguments are fixed before its instance exists, so
    // no handler can be installed at `Echo[Packet[s]]@s` ...
    let packet = "cap effect Echo[a] { echo_ker(x: a) -> a }\ntype Packet[s] = Pack(() -> Int ! {Echo[Packet[s]]@s})\n";
    rejects(
        &format!("{packet}total fn count() -> Int {{\n  handle {{\n    match h.echo_ker(Pack(fn() {{ 0 }})) {{ Pack(f) => 1 + f() }}\n  }} as h {{\n    echo_ker(x) => resume(x)\n  }}\n}}\n"),
        "E_SKOLEM_ESCAPE",
    );
    // ... so a `Packet` cannot be handed to its own function, and taking one
    // apart is total.
    ok(&format!("{packet}total fn peek(p: Packet[s]) -> Int {{ match p {{ Pack(_) => 0 }} }}\n"));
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
fn an_unannotated_fn_passes_its_signature_predicates_to_callers() {
    // The body may assume them, so each one must end in the inferred
    // scheme for every caller to prove.
    let send = format!("{}fn relay(x: a) where Send[a] {{ spawn(x) }}\neffect Ask {{\n  ask() -> Int,\n}}\nfn f(body: () -> Int ! {{Ask}}) -> Int {{\n  handle body() {{\n    ask() => {{ relay(resume); resume(1) }},\n  }}\n}}\n", SPAWN);
    rejects(&send, "E_NOT_SEND");
    let rows = "fn par(f: () -> a ! e) -> a ! e where ThreadSafe[e] { f() }\nfn par2(f: () -> a ! e) where ThreadSafe[e] { par(f) }\nfn g() -> Float ! {Rand} { BODY }\n";
    ok(&rows.replace("BODY", "1.0"));
    rejects(&rows.replace("BODY", "par2(fn() { uniform() })"), "E_NOT_THREADSAFE");
    let assoc = "fn total_of(c: c) where Iterable[c, Item = Int] {\n  var s = 0\n  for x in c { s = s + x }\n  s\n}\nfn g() -> Int { total_of(ARG) }\n";
    ok(&assoc.replace("ARG", "[1, 2]"));
    rejects(&assoc.replace("ARG", "[\"a\"]"), "E_TYPE_MISMATCH");
}

#[test]
fn a_local_fn_assumes_its_written_predicates_and_its_uses_meet_them() {
    // A local `fn`'s `where OneShot[e]`, `ThreadSafe[e]`, `Send[a]` or
    // `Data[a]` holds in its body, and each use proves it: through the
    // generalized scheme, or once for a variable of the enclosing function.
    // Recursive, nested and handling local functions, and one used at two
    // types.
    for (src, want) in [
        ("fn main() ! Console {\n  fn twice(cb: (Int) -> Int ! e) -> Int ! e where OneShot[e] { cb(1) + cb(2) }\n  println(show(twice(fn(k: Int) { k + 2 })))\n}\n", "7\n"),
        ("fn main() ! Console {\n  fn chk(x: a) -> Int where Data[a] { 1 }\n  fn snd(x: a) -> Int where Send[a] { 1 }\n  println(show(chk(3) + chk(\"s\") + snd(4) + snd([1])))\n}\n", "4\n"),
        ("fn main() ! Console {\n  fn par(f: () -> a ! e) -> a ! e where ThreadSafe[e] { f() }\n  println(show(par(fn() { println(\"x\"); 1.0 })))\n}\n", "x\n1.0\n"),
        ("fn outer(x: a) -> Int where Data[a] {\n  fn chk(y: a) -> Int where Data[a] { 1 }\n  chk(x)\n}\nfn main() ! Console { println(show(outer(2))) }\n", "1\n"),
        ("fn main() ! Console {\n  fn walk(n: Int, x: a) -> Int where Data[a] { if n <= 0 { 0 } else { 1 + walk(n - 1, x) } }\n  println(show(walk(3, 1) + walk(2, \"s\")))\n}\n", "5\n"),
        ("fn main() ! Console {\n  fn outer(z) {\n    fn inner(x: a) -> Int where Send[a] { 1 }\n    inner(z) + 1\n  }\n  println(show(outer(3)))\n}\n", "2\n"),
        ("effect Lock { held() -> Bool }\nfn main() ! Console {\n  fn with_lock(body: () -> a ! {Lock | e}) -> a ! e where OneShot[e] {\n    handle body() {\n      held() => resume(true),\n      finally => (),\n    }\n  }\n  println(show(with_lock(fn() { if held() { 1 } else { 0 } })))\n}\n", "1\n"),
    ] {
        assert_eq!(run_main(src), want, "{src}");
    }
    for (src, code) in [
        ("effect Amb { multi flip() -> Bool }\nfn g() -> Int ! {Amb} {\n  fn once(cb: () -> Int ! e) -> Int ! e where OneShot[e] { cb() }\n  once(fn() { if flip() { 1 } else { 2 } })\n}\nfn main() { () }\n", "E_NOT_ONESHOT"),
        ("effect Lock { held() -> Bool }\neffect Amb { multi flip() -> Bool }\nfn g() -> Int ! {Amb} {\n  fn with_lock(body: () -> a ! {Lock | e}) -> a ! e where OneShot[e] {\n    handle body() {\n      held() => resume(true),\n      finally => (),\n    }\n  }\n  with_lock(fn() { if flip() and held() { 1 } else { 0 } })\n}\nfn main() { () }\n", "E_NOT_ONESHOT"),
        ("fn main() ! Console {\n  fn chk(x: a) -> Int where Data[a] { 1 }\n  println(show(chk(3) + chk(fn(y: Int) { y })))\n}\n", "E_NOT_DATA"),
        ("fn main() ! Console {\n  fn walk(n: Int, x: a) -> Int where Data[a] { if n <= 0 { 0 } else { 1 + walk(n - 1, x) } }\n  println(show(walk(3, 1) + walk(2, fn() { 1 })))\n}\n", "E_NOT_DATA"),
        ("fn outer(x: a) -> Int {\n  fn chk(y: a) -> Int where Data[a] { 1 }\n  chk(x)\n}\nfn main() { () }\n", "E_NOT_DATA"),
        ("effect Ask { ctl ask() -> Int }\nfn f(body: () -> Int ! {Ask}) -> Int {\n  fn relay(x: a) -> Unit where Send[a] { () }\n  handle body() {\n    ask() => { relay(resume); resume(1) },\n  }\n}\nfn main() { () }\n", "E_NOT_SEND"),
        ("effect Ask { ctl ask() -> Int }\nfn f(body: () -> Int ! {Ask}) -> Int {\n  fn outer(z) {\n    fn inner(x: a) -> Int where Send[a] { 1 }\n    inner(z)\n  }\n  handle body() {\n    ask() => { let _ = outer(resume); resume(1) },\n  }\n}\nfn main() { () }\n", "E_NOT_SEND"),
        ("fn g() -> Float ! {Console, Rand} {\n  fn par(f: () -> a ! e) -> a ! e where ThreadSafe[e] { f() }\n  par(fn() { uniform() })\n}\nfn main() { () }\n", "E_NOT_THREADSAFE"),
    ] {
        rejects(src, code);
    }
}

#[test]
fn thread_safe_rows() {
    let base = "fn par(f: () -> a ! e) -> a ! e where ThreadSafe[e] { f() }\nfn g() -> Float ! {Console, Rand} { BODY }\n";
    ok(&base.replace("BODY", "par(fn() { println(\"x\"); 1.0 })"));
    rejects(&base.replace("BODY", "par(fn() { uniform() })"), "E_NOT_THREADSAFE");
    rejects("fn par(f: () -> a ! e) -> a ! e where ThreadSafe[e] { f() }\nfn h(f: () -> Int ! e) -> Int ! e { par(f) }\n", "E_NOT_THREADSAFE");
    ok("fn par(f: () -> a ! e) -> a ! e where ThreadSafe[e] { f() }\nfn h(f: () -> Int ! e) -> Int ! e where Pure[e] { par(f) }\n");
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
    // `odd` passes `n` back unchanged, but `even` shrinks it, so the
    // argument is smaller every way around: this ends.
    ok("type Nat = Z | S(Nat)\ntotal fn even(n: Nat) -> Bool {\n  match n {\n    Z => true,\n    S(m) => odd(m),\n  }\n}\ntotal fn odd(n: Nat) -> Bool { even(n) }\n");
    // `odd` grows it back: `even(S(m))` calls itself again on `S(m)`.
    let c = rejects(
        "type Nat = Z | S(Nat)\ntotal fn even(n: Nat) -> Bool {\n  match n {\n    Z => true,\n    S(m) => odd(m),\n  }\n}\ntotal fn odd(n: Nat) -> Bool { even(S(n)) }\n",
        "E_NOT_TOTAL",
    );
    assert!(c.render().contains("`even` calls `odd` here, and `odd` calls `even` back, with no argument structurally smaller around that cycle"), "{}", c.render());
}

#[test]
fn recursion_follows_the_callee_a_dot_call_resolves_to() {
    // `x.contains(k)` and `x.step()` name every function of that name
    // only to order inference; the recursion is through the one chosen.
    ok("struct P { v: Int }\ntotal fn contains(p: P, k: Int) -> Bool = other(p.v)\ntotal fn other(k: Int) -> Bool = set::from_array([k]).contains(k)\nfn main() -> Bool { (P { v: 1 }).contains(2) }\n");
    ok("struct P { v: Int }\ntotal fn contains(p: P, k: Int = pick()) -> Bool = other(p.v)\ntotal fn pick() -> Int = 0\ntotal fn other(k: Int) -> Bool = set::from_array([k]).contains(k)\nfn main() -> Bool { (P { v: 1 }).contains() }\n");
    let c = modules(
        "use nett\nstruct P { v: Int }\ntotal fn step(p: P) -> Int = other(p.v)\ntotal fn other(k: Int) -> Int = nett::mk(k).step()\nfn main() -> Int { (P { v: 1 }).step() }\n",
        &[("nett.ker", "pub struct R { v: Int }\npub total fn mk(v: Int) -> R = R { v: v }\npub total fn step(r: R) -> Int = r.v + 1\n")],
    );
    assert!(c.ok(), "{}", c.render());
    // A real cycle through a dot-call, or through the default it omits.
    rejects("struct P { v: Int }\ntotal fn contains(p: P, k: Int) -> Bool = other(p.v)\ntotal fn other(k: Int) -> Bool = (P { v: k }).contains(k)\n", "E_NOT_TOTAL");
    rejects("struct P { v: Int }\ntotal fn contains(p: P, k: Int = pick()) -> Bool = p.v == k\ntotal fn pick() -> Int = if (P { v: 0 }).contains() { 1 } else { 0 }\n", "E_NOT_TOTAL");
}

#[test]
fn while_is_not_total() {
    rejects("total fn w(n: Int) -> Int {\n  var i = 0;\n  while i < n {\n    i += 1;\n  };\n  i\n}\n", "E_NOT_TOTAL");
}

#[test]
fn a_total_function_may_not_have_diverge_among_its_own_effects() {
    // One place per row where the word `total` can be written: the program
    // is refused with `Diverge` in the function's own effects, whatever its
    // body does, and accepted without.
    for (place, body) in [
        ("total fn f() -> Int ROW { BODY }\n", "1"),
        ("total fn f() -> Int ROW { BODY }\n", "while true {}; 1"),
        ("total fn f() -> Int ROW { BODY }\n", "f()"),
        ("pub total fn f() -> Int ROW { BODY }\n", "1"),
        ("pub(pkg) total fn f() -> Int ROW { BODY }\n", "1"),
        ("fn main() -> Int { total fn f() -> Int ROW { BODY }; f() }\n", "1"),
        ("trait A[a] { total fn val(x: a) -> Int ROW }\n", ""),
        ("trait A[a] { total fn val(x: a) -> Int ROW { BODY } }\n", "1"),
        ("trait A[a] { fn val(x: a) -> Int }\nimpl A[Int] { total fn val(x) -> Int ROW { BODY } }\n", "x"),
        ("trait A[a] { total fn val(x: a) -> Int }\nimpl A[Int] { total fn val(x) -> Int ROW { BODY } }\n", "x"),
    ] {
        let at = |row: &str, body: &str| place.replace("ROW", row).replace("BODY", body);
        let c = rejects(&at("! {Diverge}", body), "E_NOT_TOTAL");
        let d = c.errors().find(|d| d.message.contains("`Diverge` among its effects")).unwrap_or_else(|| panic!("{}", c.render()));
        assert!(d.message.contains("can't stand together"), "{}", d.message);
        let hint = d.hint.as_deref().unwrap_or_default();
        assert!(hint.contains("Drop `Diverge`") && hint.contains("drop `total`"), "{hint}");
        ok(&at("", if body.is_empty() || body == "x" { body } else { "1" }));
    }
}

#[test]
fn every_spelling_of_diverge_contradicts_total() {
    // The effects are read as resolved: a bare label, the older name `Div`,
    // an alias, a row that goes on in a variable, and the label with an
    // instance.
    let alias = "alias Slow = {Diverge}\nalias Slower = {Slow, Console}\n";
    for row in ["Diverge", "{Div}", "{Console, Diverge}", "Slow", "{Slower}", "{Diverge | e}", "{Diverge@s}", "{Div@s}"] {
        let c = rejects(&format!("{alias}total fn f(g: () -> Int ! e) -> Int ! {row} {{ 1 }}\n"), "E_NOT_TOTAL");
        assert_eq!(codes(&c), ["E_NOT_TOTAL"], "{}", c.render());
        ok(&format!("{alias}fn f(g: () -> Int ! e) -> Int ! {row} {{ 1 }}\n"));
    }
    // A program's own effect of that name is another effect.
    ok("effect Diverge { stop() -> Int }\ntotal fn f() -> Int ! {Diverge} { stop() }\n");
}

#[test]
fn a_total_function_may_have_an_effect_variable_and_mention_diverge_in_a_type() {
    // It finishes if what it is handed does.
    ok("total fn f(g: () -> Int ! e) -> Int ! e { g() }\n");
    ok("fn main() -> Int { total fn f(g: () -> Int ! e) -> Int ! e { g() }; f(fn() { while true {}; 1 }) }\n");
    ok("trait A[a] { total fn val(x: a, g: () -> Int ! e) -> Int ! e }\nimpl A[Int] { total fn val(x, g) -> Int ! e { g() } }\n");
    // Taking or returning a function that may run forever is not running it.
    ok("total fn f(g: (Int) -> Int ! {Diverge}) -> Int { 1 }\n");
    rejects("total fn f(g: (Int) -> Int ! {Diverge}) -> Int { g(1) }\n", "E_DIVERGENCE");
    ok("total fn make() -> (() -> Unit ! {Diverge}) { fn() { while true {} } }\n");
}

#[test]
fn a_function_type_may_not_be_total_and_diverge() {
    for place in [
        "fn f(g: TYPE) -> Int { 1 }\n",
        "struct S { g: TYPE }\n",
        "alias F = TYPE\nfn f(g: F, h: F) -> F { g }\n",
        "fn f() -> Int { let g: TYPE = fn(x) { x }; g(1) }\n",
    ] {
        let c = rejects(&place.replace("TYPE", "total (Int) -> Int ! {Diverge}"), "E_NOT_TOTAL");
        assert_eq!(codes(&c), ["E_NOT_TOTAL"], "{}", c.render());
        ok(&place.replace("TYPE", "total (Int) -> Int"));
        ok(&place.replace("TYPE", "(Int) -> Int ! {Diverge}"));
    }
    ok("fn f(g: total (Int) -> Int ! e) -> Int ! e { g(1) }\n");
}

const PLAIN_VAL: &str = "type L = N | C(Int, L)\ntype R = R(Int, Array[R])\ntrait A[a] { fn val(x: a) -> Int }\n";

#[test]
fn a_total_impl_of_a_plain_trait_method_must_finish() {
    // The body of an impl that writes `total` is checked as a `total fn`'s,
    // with its messages; without the word it may run forever.
    for (body, code, says) in [
        ("while true {}; x", "E_NOT_TOTAL", "A `while` loop might run forever"),
        ("spin()", "E_DIVERGENCE", "`val` is declared `total fn`, but it calls `spin`"),
        ("fn go(n: Int) -> Int { spin() }; go(x)", "E_DIVERGENCE", "`val` is declared `total fn`, but it calls `go`"),
    ] {
        let at = |total: &str| format!("{PLAIN_VAL}fn spin() -> Int {{ while true {{}}; 1 }}\nimpl A[Int] {{ {total}fn val(x) {{ {body} }} }}\n");
        let c = rejects(&at("total "), code);
        assert!(c.render().contains(says), "{}", c.render());
        ok(&at(""));
    }
    // Bodies that finish.
    for (ty, body) in [("Int", "x"), ("L", "match x { N => 0, C(n, _) => n }"), ("L", "fn spin() { while true {} }; 1")] {
        ok(&format!("{PLAIN_VAL}impl A[{ty}] {{ total fn val(x) {{ {body} }} }}\n"));
    }
    // The other effects the trait's method has stay available.
    ok("trait A[a] { fn val(x: a) -> Int ! {Console} }\nimpl A[Int] { total fn val(x) { println(\"c\"); x } }\n");
    // A trait that says the method may run forever leaves it plain too.
    let slow = |body: &str| format!("trait A[a] {{ fn val(x: a) -> Int ! {{Diverge}} }}\nimpl A[Int] {{ total fn val(x) {{ {body} }} }}\n");
    ok(&slow("x"));
    rejects(&slow("while true {}; x"), "E_NOT_TOTAL");
}

#[test]
fn a_total_impl_of_a_plain_trait_method_is_told_what_it_can_do() {
    // It wrote `total`, so it may drop it.
    let looping = format!("{PLAIN_VAL}impl A[Int] {{ total fn val(x) {{ while true {{}}; x }} }}\n");
    let c = rejects(&looping, "E_NOT_TOTAL");
    let d = c.errors().next().unwrap();
    assert!(d.hint.as_deref().is_some_and(|h| h.ends_with(", or drop `total` from `total fn`.")), "{}", c.render());
    let r = &d.repairs[0];
    assert_eq!((&looping[r.start..r.end], r.replacement.as_str()), ("total ", ""));
    // Where the trait declares the method `total`, it may not.
    let c = rejects("trait A[a] { total fn val(x: a) -> Int }\nimpl A[Int] { total fn val(x) { val(x + 1) } }\n", "E_DIVERGENCE");
    let d = c.errors().next().unwrap();
    assert!(d.hint.as_deref().is_some_and(|h| h.contains("`A` declares `val` total") && !h.contains("or drop `total`")) && d.repairs.is_empty(), "{}", c.render());
}

#[test]
fn a_call_of_a_plain_trait_method_goes_by_the_traits_declaration() {
    let in_trait = "`val` `total` in the trait `A` (`total fn val`)";
    // `total` on the impl promises nothing to a caller, not even one whose
    // types select that impl.
    let callers = |total: &str| format!("{PLAIN_VAL}impl A[Int] {{ {total}fn val(x) {{ x }} }}\n");
    for total in ["", "total "] {
        let known = rejects(&format!("{}total fn g(n: Int) -> Int {{ val(n) }}\n", callers(total)), "E_DIVERGENCE");
        assert!(known.render().contains("`g` is declared `total fn`, but it calls `val`, which might not terminate") && known.render().contains(in_trait), "{}", known.render());
        rejects(&format!("{}total fn g(n: a) -> Int where A[a] {{ val(n) }}\n", callers(total)), "E_DIVERGENCE");
        ok(&format!("{}fn g(n: Int) -> Int {{ val(n) }}\n", callers(total)));
        // Nor to another impl that writes `total`.
        for body in ["val(1)", "1.val()", "sum(map([1], val))"] {
            let c = rejects(&format!("{}impl A[L] {{ total fn val(x) {{ {body} }} }}\n", callers(total)), "E_DIVERGENCE");
            assert!(c.render().contains(in_trait), "{}", c.render());
        }
    }
    // Nor to the impl's own body, where the method is the trait's as well,
    // on a part of the argument or not; nor to a `where` bound of the impl.
    for (ty, body) in [
        ("Int", "val(x + 1)"),
        ("L", "match x { N => 0, C(n, t) => n + val(t) }"),
        ("L", "match x { N => 0, C(n, t) => n + t.val() }"),
        ("L", "total fn go(l: L) -> Int { val(l) }; match x { N => 0, C(n, t) => n + go(t) }"),
        ("R", "match x { R(n, ks) => n + sum(map(ks, val)) }"),
    ] {
        let c = rejects(&format!("{PLAIN_VAL}impl A[{ty}] {{ total fn val(x) {{ {body} }} }}\n"), "E_DIVERGENCE");
        assert!(c.render().contains(in_trait), "{}", c.render());
    }
    rejects(&format!("{PLAIN_VAL}impl A[R] {{ total fn val(x) {{ match x {{ R(n, ks) => n + sum(map(ks, fn(k) {{ val(k) }})) }} }} }}\n"), "E_DIVERGENCE");
    rejects(&format!("{PLAIN_VAL}type P[t] = P(t)\nimpl A[P[t]] where A[t] {{ total fn val(x) {{ match x {{ P(h) => val(h) }} }} }}\n"), "E_DIVERGENCE");
    // What the advice says works: the trait's word, under which the
    // recursion is judged like any other; and so does a function of the
    // impl's own that holds the recursion.
    ok("type L = N | C(Int, L)\ntrait A[a] { total fn val(x: a) -> Int }\nimpl A[L] { total fn val(x) { match x { N => 0, C(n, t) => n + val(t) } } }\n");
    rejects("trait A[a] { total fn val(x: a) -> Int }\nimpl A[Int] { total fn val(x) { val(x + 1) } }\n", "E_DIVERGENCE");
    ok(&format!("{PLAIN_VAL}total fn len(l: L) -> Int {{ match l {{ N => 0, C(n, t) => n + len(t) }} }}\nimpl A[L] {{ total fn val(x) {{ len(x) }} }}\n"));
}

#[test]
fn a_call_that_may_not_finish_is_reported_apart_from_its_other_effects() {
    // A function that must finish can declare the effects of `emit`, but
    // not that it may run forever: that is a second mistake, with its own
    // advice.
    let emit = "pub fn emit() -> Int ! {Stdout} { print(\"hi\"); 1 }\n";
    let drop = "Declare `emit` as `total fn`, so that it is checked to finish, or let the caller diverge.";
    let held = "Declare `emit` as `total fn`, so that it is checked to finish. `A` declares `val` total, so every impl of it must finish, and neither a `decreases` clause nor dropping `total` changes that.";
    for (caller, finishing) in [
        ("total fn g() -> Int ! {} { emit() }\n", drop),
        ("total fn g() -> Int { emit() }\n", drop),
        ("total fn g() -> Int ! {Stdin} { emit() }\n", drop),
        ("fn m() -> Int { total fn g() -> Int { emit() }; 1 }\n", drop),
        ("trait A[a] { fn val(x: a) -> Int }\nimpl A[Int] { total fn val(x) -> Int { emit() } }\n", drop),
        ("trait A[a] { total fn val(x: a) -> Int { emit() } }\n", drop),
        ("trait A[a] { total fn val(x: a) -> Int }\nimpl A[Int] { fn val(x) -> Int { emit() } }\n", held),
        ("trait A[a] { total fn val(x: a) -> Int }\nimpl A[Int] { total fn val(x) -> Int { emit() } }\n", held),
    ] {
        let src = format!("{emit}{caller}");
        let c = check(&src);
        let mut found = codes(&c);
        found.sort();
        assert_eq!(found, ["E_DIVERGENCE", "E_UNHANDLED_EFFECT"], "{}", c.render());
        let of = |code: &str| c.errors().find(|d| d.code == code).unwrap();
        let effects = of("E_UNHANDLED_EFFECT");
        assert!(effects.message.contains("it calls `emit`, which needs `Stdout` (it prints text)"), "{}", effects.message);
        assert!(effects.hint.as_deref().is_some_and(|h| h.contains("or add `Stdout` to its signature (`! {Stdout}`)")), "{:?}", effects.hint);
        let finish = of("E_DIVERGENCE");
        assert!(finish.message.contains("but it calls `emit`, which might not terminate"), "{}", finish.message);
        assert_eq!((finish.hint.as_deref(), finish.repairs.len()), (Some(finishing), 0));
        assert!(c.errors().all(|d| d.repairs.iter().all(|r| !r.replacement.contains("Diverge"))), "{}", c.render());
        // The edit offered for a function with a signature of its own leaves
        // only the call that may not finish, and with that mended the
        // program is accepted.
        if let ([r], "total fn g") = (&effects.repairs[..], &caller[..10]) {
            let applied = format!("{}{}{}", &src[..r.start], r.replacement, &src[r.end..]);
            assert_eq!(codes(&check(&applied)), ["E_DIVERGENCE"], "{applied}");
            ok(&applied.replace("pub fn emit", "pub total fn emit"));
        } else {
            assert!(!caller.starts_with("total fn g"), "no repair: {}", c.render());
        }
    }
    // Where `total` and `Diverge` are written together, no edit adds to
    // those effects and keeps the two; without `total` it does, but for a
    // row that the trait refuses whatever is added.
    for (place, plain) in [
        ("TOTAL fn g() -> Int ! {Diverge} { emit() }\n", 1),
        ("trait A[a] { fn val(x: a) -> Int }\nimpl A[Int] { TOTAL fn val(x) -> Int ! {Diverge} { emit() } }\n", 1),
        ("alias Slow = {Diverge}\ntrait A[a] { total fn val(x: a) -> Int }\nimpl A[Int] { TOTAL fn val(x) -> Int ! {Slow} { emit() } }\n", 0),
    ] {
        let edits = |word: &str| check(&format!("{emit}{}", place.replace("TOTAL ", word))).errors().filter(|d| d.code == "E_UNHANDLED_EFFECT").map(|d| d.repairs.len()).collect::<Vec<_>>();
        assert_eq!((edits("total "), edits("")), (vec![0], vec![plain]), "{place}");
    }
    // A plain function may run forever without saying so.
    let c = check(&format!("{emit}fn g() -> Int ! {{}} {{ emit() }}\n"));
    assert_eq!(codes(&c), ["E_UNHANDLED_EFFECT"], "{}", c.render());
}

#[test]
fn advice_to_a_function_that_must_finish_never_adds_diverge() {
    // Each program has a function that must finish, by its own word (`drop`)
    // or by its trait's (`held`), and something in it that may not.
    let defs = "type Bad = Bad((Bad) -> Int)\neffect R { r_get() -> (() -> Int ! {R}) }\neffect St[b] { get_st() -> b, put_st(v: b) -> Unit }\ntype H = H(() -> Int ! {St[H]})\n\
fn spin() -> Int { while true {}; 1 }\nfn each(x: Int) -> Int { while true {}; x }\nfn opt(x: Int = spin()) -> Int { x }\nfn wrap(f) { isolate::run(f) }\n";
    let drop = ", or drop `total` from `total fn`.";
    let caller = ", or let the caller diverge.";
    let held = ". `A` declares `val` total, so every impl of it must finish, and neither a `decreases` clause nor dropping `total` changes that.";
    for (ty, body, own, advice) in [
        ("Int", "while true {}; 1", drop, "To fix this, replace the `while` loop with a `for` over a finite collection or `range(...)`, or with a recursive `total fn` that has a `decreases` measure"),
        ("Bad", "match x { Bad(f) => 1 }", drop, "To fix this, do without taking a `Bad` apart here"),
        ("Int", "handle 1 { r_get() => resume(fn() { 0 }) }", drop, "To fix this, do without handling `R` here"),
        ("H", "handle 1 { get_st() => resume(x), put_st(_) => resume(()) }", drop, "To fix this, do without handling `St` here"),
        ("Int", "spin()", caller, "Declare `spin` as `total fn`, so that it is checked to finish"),
        ("Int", "sum(map([x], each))", caller, "`map` finishes only if `each` does, and `each` might not terminate: declare `each` as `total fn`"),
        ("Int", "opt()", caller, "Make that default value terminate (call only `total fn`s from it)"),
        ("Int", "let w = wrap; let r = w(spin); 1", caller, "Give it a function that always finishes"),
    ] {
        for (src, end) in [
            (format!("{defs}total fn g(x: {ty}) -> Int {{ {body} }}\n"), own),
            (format!("{defs}fn m() -> Int {{ total fn g(x: {ty}) -> Int {{ {body} }}; 1 }}\n"), own),
            (format!("{defs}trait A[a] {{ total fn val(x: a) -> Int }}\nimpl A[{ty}] {{ fn val(x) {{ {body} }} }}\n"), held),
            (format!("{defs}trait A[a] {{ total fn val(x: a) -> Int }}\nimpl A[{ty}] {{ total fn val(x) {{ {body} }} }}\n"), held),
        ] {
            let c = check(&src);
            assert!(!c.ok(), "{src}");
            for d in c.errors() {
                assert_eq!(d.hint, Some(format!("{advice}{end}")), "{src}\n{}", c.render());
                assert!(d.repairs.iter().all(|r| r.description == "drop `total`" && end == drop), "{}", c.render());
            }
        }
    }
    // A trait's method is made to finish in its trait. Only a closure's
    // type may allow `Diverge` instead, and only one not written `total`.
    for body in ["val(\"a\")", "sum(map([\"a\"], val))", "app(fn() { val(\"a\") })"] {
        let src = |total: &str| format!("fn app(f: total () -> Int) -> Int {{ 1 }}\ntrait A[a] {{ {total}fn val(x: a) -> Int }}\nimpl A[String] {{ fn val(x) {{ 1 }} }}\nimpl A[Int] {{ total fn val(x) {{ {body} }} }}\n");
        let c = check(&src(""));
        assert!(c.errors().any(|d| d.hint.as_deref().is_some_and(|h| h.contains("`val` `total` in the trait `A` (`total fn val`)"))), "{}", c.render());
        assert!(c.errors().all(|d| d.repairs.iter().all(|r| !r.replacement.contains("Diverge"))), "{}", c.render());
        ok(&src("total "));
    }
    let c = rejects("fn app(f: total () -> Int) -> Int { 1 }\nfn a(n: Int) -> Int { app(fn() { b(n) }) }\nfn b(n: Int) -> Int { while true {}; a(n) }\n", "E_DIVERGENCE");
    assert!(c.render().contains("declare `b` as `total fn`, or allow `Diverge` in the expected function type (only if it isn't written `total`)"), "{}", c.render());
    // Functions that call each other around a cycle.
    let c = rejects("total fn a(n: Int) -> Int { b(n) }\ntotal fn b(n: Int) -> Int { a(n) }\n", "E_NOT_TOTAL");
    let hint = "To fix this, pass parts of the parameters (what a pattern binds, a field, an element) so that some argument is smaller each time around the cycle (a `decreases` measure covers only a function that calls itself), or drop `total` from `total fn`.";
    assert!(c.errors().all(|d| d.hint.as_deref() == Some(hint)), "{}", c.render());
    // A closure that resumes, given to a function type written `total`,
    // which can't be mended by adding `Diverge` to it.
    let c = rejects("effect E { ctl op() -> Int }\nfn run(f: total () -> Bool) -> Int { 0 }\nfn m() -> Int { handle { op() + 1 } { op() => { let _ = run(fn() { resume(5) == 6 }); resume(6) } } }\n", "E_DIVERGENCE");
    assert!(c.render().contains("to the effects of that function type (`Diverge` only if it isn't written `total`)"), "{}", c.render());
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
fn reserved_attributes_say_what_to_use() {
    let c = rejects("@fbip(1) fn f(x: Int) -> Int { x }\n", "E_RESERVED_ATTRIBUTE");
    let d = c.errors().find(|d| d.code == "E_RESERVED_ATTRIBUTE").unwrap();
    assert!(d.hint.as_deref().is_some_and(|h| h.contains("`@fbip`")), "{:?}", d.hint);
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
    // Nor is one in the scope of a captured `var`: the refusal names the
    // `var`, and what it advises is accepted.
    let step = "var c = 0\n    let g = fn() { c += n }\n    g()\n";
    let c = rejects(&format!("@tco fn f(n: Int, a: Int) -> Int {{\n  if n == 0 {{ a }} else {{\n    {step}    f(n - 1, a + c)\n  }}\n}}\n"), "E_TCO");
    let d = c.errors().find(|d| d.code == "E_TCO").unwrap();
    assert!(d.message.contains("scope of the `var` `c`"), "{}", d.message);
    let hint = format!("{d:?}");
    assert!(hint.contains("Move `var c`") && hint.contains("remove `@tco`"), "{hint}");
    ok(&format!("@tco fn f(n: Int, a: Int) -> Int {{\n  if n == 0 {{ a }} else {{\n    let d = {{\n    {step}    c\n    }}\n    f(n - 1, a + d)\n  }}\n}}\n"));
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
    assert_eq!(dups_at(&c, src, "logged(fn() { println(\"hi\"); 1 })"), strs(&[&["Stdout"]]), "coercions: {:?}", c.typed.coercions);
    assert_eq!(dup_count(&c), 1, "coercions: {:?}", c.typed.coercions);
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
    assert_eq!(masks_at(&c, &src, "body()"), strs(&[&["Throw[Int]", "Throw[String]"]]), "coercions: {:?}", c.typed.coercions);
    assert_eq!(mask_count(&c), 2);
    // The labels name the entry module's `Throw`, not std's.
    let entry = c.resolved.entry_module();
    let ids = entry_ids(&c);
    for (l, _) in c.typed.coercions.iter().filter(|(id, _)| ids.contains(id)).flat_map(|(_, cs)| cs).flat_map(coercion_masks) {
        assert_eq!(c.resolved.effect(l.effect).module, entry, "{:?}", l);
        assert_eq!(l.instance, None);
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
    let l = c.typed.coercions.iter().filter(|(id, _)| ids.contains(id)).flat_map(|(_, cs)| cs).flat_map(coercion_masks).next().unwrap().0;
    assert!(l.instance.is_some(), "{:?}", l);
}

#[test]
fn h1_with_statements_keep_their_mask_and_dup_evidence() {
    let src = "fn g(wrap: (() -> Int ! e) -> Int ! e) -> Int ! {Console | e} {\n  with wrap;\n  1\n}\n";
    let c = ok(src);
    assert_eq!(masks_at(&c, src, "wrap"), strs(&[&["Stdout", "Stderr", "Stdin"]]), "coercions: {:?}", c.typed.coercions);
    assert_eq!(mask_count(&c), 3);
    let src = "fn logged(body: () -> a ! e) -> a ! {Console | e} {\n  println(\"start\");\n  body()\n}\n\
fn main() -> Unit ! {Console} {\n  with logged;\n  println(\"hi\")\n}\n";
    let c = ok(src);
    assert_eq!(dups_at(&c, src, "logged"), strs(&[&["Stdout"]]), "coercions: {:?}", c.typed.coercions);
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
fn a_closure_that_calls_a_one_shot_resume_is_not_total() {
    let prog = |op: &str, validate: &str, clause: &str| {
        format!("effect E {{ {op} op() -> Int }}\n{validate}\nfn run() -> Int {{ handle {{ op() + 1 }} {{ op() => {{ {clause} }} }} }}\n")
    };
    let spec = "fn validate(probe: total () -> Bool) -> Int spec requires probe() { 0 }";
    let asserts = "fn validate(probe: total () -> Bool) -> Int { assert probe(); 0 }";
    // Checking the contract would resume, and the clause resumes again.
    rejects(&prog("ctl", spec, "let _ = validate(fn() { resume(5) == 6 }); resume(6)"), "E_DIVERGENCE");
    rejects(&prog("ctl", asserts, "let _ = validate(fn() { resume(5) == 6 }); resume(6)"), "E_DIVERGENCE");
    rejects(&prog("ctl", asserts, "let k = resume; let _ = validate(fn() { k(5) == 6 }); resume(6)"), "E_DIVERGENCE");
    // A `multi` continuation may be resumed again; an unmarked function
    // type may diverge.
    ok(&prog("multi", asserts, "let _ = validate(fn() { resume(5) == 6 }); resume(6)"));
    ok(&prog("ctl", "fn call(f: () -> Bool) -> Bool { f() }", "let _ = call(fn() { resume(5) == 6 }); 0"));
    // An assertion that calls a closure that doesn't resume is pure.
    ok(&prog("ctl", "", "let pair = { good: fn() { true }, go: fn() { resume(5) } }; assert (pair.good)(); (pair.go)()"));
    // Given to a function type whose effects are written out, the closure
    // needs `Diverge` there, and the message says how to give it.
    let logged = |row: &str| prog("ctl", &format!("fn logged(f: () -> Int ! {{{row}}}) -> Int ! {{{row}}} {{ f() }}"), "logged(fn() { resume(3) })");
    let c = rejects(&logged("Console"), "E_DIVERGENCE");
    assert!(c.render().contains("add `Diverge`, or a row variable such as `| e`, to the effects of that function type"), "{}", c.render());
    ok(&logged("Console, Diverge").replace("fn run() -> Int", "fn run() -> Int ! {Console, Diverge}"));
}

#[test]
fn h3_skolem_escape_through_captures_and_aliases() {
    // A closure that only holds the capability can't use it: every use
    // performs the capability's label, which its type would then mention.
    ok(&format!("{}fn f() {{\n  handle {{ let g = fn() {{ let c = h; 0 }}; g }} as h {{\n    get() => resume(1),\n  }}\n}}\n", CAP));
    ok(&format!("{}fn f() {{\n  handle {{ let g = fn() {{ let c = h; 0 }}; let g2 = g; g2 }} as h {{\n    get() => resume(1),\n  }}\n}}\n", CAP));
    // One that uses it escapes through its type.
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
    let go = c.resolved.defs.iter().find(|d| d.kind == ker::resolve::DefKind::ImplMethod && d.name.ends_with("go")).unwrap().id;
    assert!(!c.resolved.graph.is_recursive(go) && c.resolved.graph_with_dispatch().is_recursive(go));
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

#[test]
fn a_parameter_passed_to_a_row_parameter_is_a_row() {
    let work = "type Work[e] = Work(() -> Unit ! e)\n";
    let run = "fn main() -> Unit ! {Console} { run(W(Work(fn() { println(\"x\") }))) }\n";
    // Through a wrapper declared after or before `Work`, an alias, or the
    // type itself; the signature reads `e` as the row the body gives it.
    for decl in ["type Wrap[e] = W(Work[e])\n", "alias Job[e] = Work[e]\ntype Wrap[e] = W(Job[e])\n"] {
        let body = "fn run(w: Wrap[e]) -> Unit ! e {\n  match w {\n    W(Work(f)) => f(),\n  }\n}\n";
        ok(&format!("{}{}{}{}", work, decl, body, run));
        ok(&format!("{}{}{}{}", decl, work, body, run));
    }
    ok("type Task[e] = T(() -> Int ! e) | More(Task[e])\nfn main() -> Unit { () }\n");
    let c = ok(&format!("{}type Wrap[e] = W(Work[e])\nfn main() -> Unit {{ () }}\n", work));
    assert!(c.typed.ctor_schemes.iter().filter(|s| s.kinds == vec![ker::types::Kind::EffectRow]).count() == 2, "{:?}", c.typed.ctor_schemes);
    // The same variable as a row there and a type elsewhere is a clash.
    rejects(&format!("{}type Bad[e] = B(Work[e], e)\n", work), "E_KIND_MISMATCH");
    rejects(&format!("{}type Wrap[e] = W(Work[e])\nfn f(w: Wrap[Int]) -> Unit {{ () }}\n", work), "E_KIND_MISMATCH");
    // An effect's row parameter takes a row in a signature too, alone or
    // with the same row as the tail.
    let defer = "effect Defer[e] { ctl later(k: () -> Unit ! e) -> Unit }\n";
    ok(&format!("{defer}fn count(body: () -> Unit ! {{Defer[e]}}) -> Int {{ handle {{ body(); 0 }} {{ later(_) => 1 + resume(()) }} }}\n"));
    ok(&format!("{defer}fn run(body: () -> Unit ! {{Defer[e] | e}}) -> Int ! e {{ handle {{ body(); 0 }} {{ later(_) => 1 + resume(()) }} }}\n"));
    rejects(&format!("{defer}fn f(body: () -> Unit ! {{Defer[Int]}}) -> Unit {{ () }}\n"), "E_KIND_MISMATCH");
    // An operation that hands back a function performing the effect itself
    // through that row is still refused at every handler in total code.
    rejects(
        "effect E[e] { get_() -> (() -> Int ! {E[e] | e}) }\n\
total fn h(body: () -> Int ! {E[e] | e}) -> Int ! e { handle body() { get_() => resume(fn() { get_()() }) } }\n",
        "E_NOT_TOTAL",
    );
}

#[test]
fn parameter_kinds_do_not_depend_on_declaration_or_field_order() {
    let kinds_of = |c: &Checked, name: &str| {
        let t = c.resolved.types.iter().find(|t| t.name == name).expect("declared");
        t.param_kinds.clone()
    };
    use ker::types::Kind::{EffectRow, Type};
    // A use passed to a parameter whose kind is not known yet constrains
    // nothing: recursive and mutually recursive types find their kinds in
    // any order of fields and declarations.
    let cases: [(&[&str], &str, Vec<ker::types::Kind>); 5] = [
        (&["type L[e] = Nil | Cons(L[e], () -> Int ! e)\n", "type L[e] = Nil | Cons(() -> Int ! e, L[e])\n"], "L", vec![EffectRow]),
        (&["type A[e] = AN | A(B[e])\ntype B[f] = B(A[f], () -> Int ! f)\n", "type B[f] = B(A[f], () -> Int ! f)\ntype A[e] = AN | A(B[e])\n", "type B[f] = B(() -> Int ! f, A[f])\ntype A[e] = AN | A(B[e])\n"], "A", vec![EffectRow]),
        (&["type S[e, a] = Done(a) | More(S[e, a], () -> a ! e)\n", "type S[e, a] = Done(a) | More(() -> a ! e, S[e, a])\n"], "S", vec![EffectRow, Type]),
        (&["type N[e] = N(Option[N[e]], () -> Int ! e)\n"], "N", vec![EffectRow]),
        // Nothing constrains `e`: it is a type.
        (&["type P[e] = P(P[e]) | Q\n"], "P", vec![Type]),
    ];
    for (decls, name, kinds) in cases {
        for d in decls {
            let c = ok(&format!("{}fn main() -> Unit {{ () }}\n", d));
            assert_eq!(kinds_of(&c, name), kinds, "{}", d);
        }
    }
    // A parameter used both as a row and as a type is refused whatever the
    // order, also through an alias or across an effect's operations.
    for src in [
        "type A[e] = AN | A(B[e], e)\ntype B[f] = B(A[f], () -> Int ! f)\n",
        "type A[e] = AN | A(e, B[e])\ntype B[f] = B(() -> Int ! f, A[f])\n",
        "type B[f] = B(A[f], () -> Int ! f)\ntype A[e] = AN | A(B[e], e)\n",
        "type B[f] = B(() -> Int ! f, A[f])\ntype A[e] = AN | A(e, B[e])\n",
        "alias Bad[e] = (Work[e], e)\ntype Work[e] = Work(() -> Unit ! e)\n",
        "type Work[e] = Work(() -> Unit ! e)\nalias Bad[e] = (e, Work[e])\n",
        "effect E[e] { ctl a(x: e) -> Unit, ctl b(w: Work[e]) -> Unit }\ntype Work[e] = Work(() -> Unit ! e)\n",
        "type Work[e] = Work(() -> Unit ! e)\neffect E[e] { ctl b(w: Work[e]) -> Unit, ctl a(x: e) -> Unit }\n",
    ] {
        rejects(&format!("{}fn main() -> Unit {{ () }}\n", src), "E_KIND_MISMATCH");
    }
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

#[test]
fn with_and_builtin_callbacks_close_flexible_tails_to_one_shot_under_finally() {
    // `with x <- f()` inside `handle ... finally` must close `f`'s flexible tail,
    // matching its literal expansion `f(fn(x) { ... })`.
    let with_body = r#"
effect Amb { multi flip() -> Bool }
fn main() ! Console {
  let r = handle {
    let run = fn(f) {
      handle { with x <- f(); println("body {x}"); x } {
        finally => println("FINALLY"),
      }
    }
    run(fn(k: (Int) -> Int ! Console) { k(if flip() { 1 } else { 2 }) })
  } { flip() => resume(true) + resume(false) }
  println("r={r}")
}
"#;
    let c = check(with_body);
    assert!(!c.ok(), "with in finally body must not admit multi:\n{with_body}");
    // The refusal names the region and the `multi` operation, and says
    // what to write for the effects the callback may use.
    let says = |c: &Checked, needle: &str| c.errors().any(|d| d.message.contains(needle) || d.hint.as_deref().is_some_and(|h| h.contains(needle)));
    for needle in ["`multi` operation `flip` may resume more than once", "is called (`f()`) in the body of a handler with `finally`", "Handle `Amb` inside this function value", "(`! {Stdout, Stderr, Stdin}`)"] {
        assert!(says(&c, needle), "missing `{needle}`:\n{}", c.render());
    }

    // `with` inside `finally => { ... }` must also reject `multi`.
    let with_finally = r#"
effect Amb { multi flip() -> Bool }
fn main() ! Console {
  let r = handle {
    let run = fn(f) {
      handle { 1 } {
        finally => { with x <- f(); println("FIN {x}") },
      }
    }
    run(fn(k: (Int) -> Unit ! Console) { k(if flip() { 1 } else { 2 }) })
  } { flip() => resume(true) + resume(false) }
  println("r={r}")
}
"#;
    let c = check(with_finally);
    assert!(!c.ok(), "with in finally clause must not admit multi");
    assert!(says(&c, "is called (`f()`) in a `finally` clause"), "{}", c.render());

    // `fs::open_read_dir` with an unannotated callback inside `handle ... finally`.
    let open_dir_cb = r#"
effect Amb { multi flip() -> Bool }
fn main() ! {Console, ReadFS, Throw[IoError]} {
  let r = handle {
    let run = fn(cb) {
      handle { fs::open_read_dir(".", cb) } {
        finally => println("FINALLY"),
      }
    }
    run(fn(_d) { if flip() { 1 } else { 2 } })
  } { flip() => resume(true) + resume(false) }
  println("r={r}")
}
"#;
    assert!(!check(open_dir_cb).ok(), "open_read_dir callback must not admit multi");

    // `tensor::sized` with an unannotated callback inside `handle ... finally`.
    let tensor_cb = r#"
use std::tensor
effect Amb { multi flip() -> Bool }
fn main() ! Console {
  let r = handle {
    let run = fn(cb) {
      handle { tensor::sized([1.0], cb) } {
        finally => println("FINALLY"),
      }
    }
    run(fn(_t) { if flip() { 1 } else { 2 } })
  } { flip() => resume(true) + resume(false) }
  println("r={r}")
}
"#;
    assert!(!check(tensor_cb).ok(), "tensor::sized callback must not admit multi");

    // Valid controls: one-shot `with` and rigid `OneShot[e]` still pass, while
    // unconstrained rigid `e` through `with` is rejected.
    let rigid_with = r#"
fn run_hof(k: () -> Int ! e) -> Int ! e { k() }
fn good(f: () -> Int ! e) -> Int ! e where OneShot[e] {
  handle { with run_hof(); f() } { finally => () }
}
"#;
    ok(rigid_with);
    let rigid_with_bad = r#"
fn run_hof(k: () -> Int ! e) -> Int ! e { k() }
fn bad(f: () -> Int ! e) -> Int ! e {
  handle { with run_hof(); f() } { finally => () }
}
"#;
    rejects(rigid_with_bad, "E_NOT_ONESHOT");
}

#[test]
fn with_checks_the_rest_of_the_block_for_send() {
    // 1. `with _ <- par_map(...)` capturing `resume`
    let with_resume = r#"
effect Ask { ctl ask() -> Int }
fn run() -> Int {
  handle { ask() + 10 } {
    ask() => {
      let xs = { with _ <- par_map([1, 2]); resume(5) }
      xs[0] + xs[1]
    }
  }
}
"#;
    rejects(with_resume, "E_NOT_SEND");

    // 2. `with _ <- par_map(...)` capturing thread-affine `cap effect` handle
    let with_cap = r#"
cap effect Vault { secret() -> Int }
fn run() -> Array[Int] {
  handle {
    with _ <- par_map([1, 2])
    let _ = h
    42
  } as h { secret() => resume(1) }
}
"#;
    rejects(with_cap, "E_NOT_SEND");


    // Valid controls: `with` over `par_map` with plain captures or an internal handler still passes.
    let valid_with = r#"
effect Ask { ctl ask() -> Int }
fn run() -> Array[Int] {
  let offset = 10
  with x <- par_map([1, 2])
  handle { ask() + x + offset } { ask() => resume(1) }
}
"#;
    ok(valid_with);
}

#[test]
fn op_polymorphic_clause_types_cannot_escape_their_clause() {
    // 1. Device session closure escaped via op-polymorphic row `e`
    let dev_escape = r#"
effect AskCb { yield_cb(f: () -> String ! e) -> Unit }
fn main() -> Unit ! {DeviceOpen, Throw[DeviceError]} {
  var saved = fn() { "none" }
  handle {
    with gpu <- device::open("reference")
    yield_cb(fn() { device::info(gpu) })
  } {
    yield_cb(cb) => { saved = cb; resume(()) }
  }
}
"#;
    rejects(dev_escape, "E_SKOLEM_ESCAPE");

    // 2. Effect escape (`Boom.boom` escaped out of its handler)
    let eff_escape = r#"
effect SwapCb { ctl swap_cb(f: () -> Int ! e) -> Array[() -> Int ! e] }
effect Boom { boom() -> Int }
fn main() -> Unit ! Console {
  let k = 10
  var saved = []
  handle {
    handle { let _ = swap_cb(fn() { boom() + k }) } { boom() => resume(1) }
    let cbs = swap_cb(fn() { 2 + k })
    println(show(cbs[0]()))
  } {
    swap_cb(cb) => { let prev = saved; saved = [cb]; resume(prev) }
  }
}
"#;
    rejects(eff_escape, "E_SKOLEM_ESCAPE");

    // 3. Type confusion (`Int` cast to `String` via op-polymorphic `a`)
    let type_confusion = r#"
effect Confuse { ctl swap(x: a) -> Option[a] }
fn main() -> Unit ! Console {
  var saved = None
  handle {
    let _ = swap(42)
    match swap("hello") {
      Some(s) => println(s),
      None => println("NONE"),
    }
  } {
    swap(x) => { let prev = saved; saved = Some(x); resume(prev) }
  }
}
"#;
    rejects(type_confusion, "E_SKOLEM_ESCAPE");

    // 4. Escaping op-polymorphic `a` via handler result directly
    let result_escape = r#"
effect Leak { ctl leak(x: a) -> Unit }
fn f() {
  handle { leak(42); None } {
    leak(x) => Some(x),
  }
}
"#;
    rejects(result_escape, "E_SKOLEM_ESCAPE");

    // 5. Escaping op-polymorphic `a` via handler `state`
    let state_escape = r#"
effect Confuse { ctl swap(x: a) -> Option[a] }
fn main() -> Unit ! Console {
  handle {
    let _ = swap(42)
    match swap("hello") {
      Some(s) => println(s),
      None => println("NONE"),
    }
  } state saved = None {
    swap(x) => { let prev = saved; saved = Some(x); resume(prev) }
  }
}
"#;
    rejects(state_escape, "E_SKOLEM_ESCAPE");

    // 6. Valid op-polymorphic clauses that keep `a` scoped to `resume` still pass
    let valid_poly = r#"
effect Id { id_op(x: a) -> a }
effect Pair { dup_op(x: a) -> (a, a) }
fn main() ! Console {
  let a = handle { id_op(42) } { id_op(x) => resume(x) }
  let (b, c) = handle { dup_op("ok") } { dup_op(x) => resume((x, x)) }
  println("{a} {b} {c}")
}
"#;
    ok(valid_poly);
}

#[test]
fn a_row_cycle_through_a_callbacks_open_tail_is_an_infinite_type() {
    let pure_cycle = r#"
fn run(f: () -> Unit ! {Stdout | e}) -> Unit ! e { () }
fn main() -> Unit {
  let g = fn() { () }
  var x = g
  run(fn() { g(); x = g })
}
"#;
    rejects(pure_cycle, "E_INFINITE_TYPE");

    let device_cycle = r#"
fn main() -> Unit ! {DeviceOpen, Throw[DeviceError]} {
  let g = fn() { () }
  var x = g
  device::open("reference", fn(_) { g(); x = g })
}
"#;
    rejects(device_cycle, "E_INFINITE_TYPE");
}

#[test]
fn a_large_type_without_recursion_is_not_negatively_recursive() {
    let fields = vec!["Int"; 39].join(", ");
    let mut src = String::from("type Big =\n  | F((Int) -> Int)\n");
    for i in 0..900 {
        src.push_str(&format!("  | C{i}({fields})\n"));
    }
    src.push_str("total fn tag(b: Big) -> Int { match b { F(_) => 1, _ => 0 } }\n");
    ok(&src);
}

#[test]
fn a_nested_type_is_negatively_recursive_through_what_its_recursion_wraps() {
    // `L`'s function takes an `a`, and the recursion passes `T2[a]`, which
    // holds an `N`: the function can take an `N`, though no entry argument
    // holds one.
    let knot = "type N[a] = L((a) -> Int ! {}) | M(N[T2[a]])\ntype T2[a] = C(a) | D(N[a])\n";
    rejects(&format!("{knot}total fn sf(t: T2[Int]) -> Int {{ match t {{ D(M(L(f))) => f(t), _ => 0 }} }}\n"), "E_NOT_TOTAL");
    // The same through an effect that supplies its argument to the function.
    let supplied = "effect Ask[x] { ask() -> x }\ntype N[a] = L(() -> Int ! {Ask[a]}) | M(N[T2[a]])\ntype T2[a] = C(a) | D(N[a])\n";
    rejects(&format!("{supplied}total fn sf(t: T2[Int]) -> Int {{ match t {{ D(M(L(f))) => handle f() {{ ask() => resume(t) }}, _ => 0 }} }}\n"), "E_NOT_TOTAL");
    // The recursion passes `Array[a]`, and the function only performs an
    // effect over the row parameter, which no value of `T` is: a `T` meets
    // a `T` only directly.
    ok("effect Run[e] { run() -> (() -> Int ! e) }\ntype T[a, e] = Leaf(() -> a ! {Run[e]}) | Node(T[Array[a], e])\n\
total fn size(t: T[Int, e]) -> Int { match t { Leaf(_) => 1, Node(_) => 2 } }\n\
total fn count() -> Int { 40 + size(Node(Leaf(fn() { [1] }))) }\n");
}

#[test]
fn an_effect_refers_to_itself_through_what_a_nested_type_wraps() {
    // `E`'s operation returns `N[Int]`; only the recursion wraps a function
    // performing `E`.
    let c = rejects(
        "effect E { get_it() -> N[Int] }\ntype N[a] = L(a) | M(N[() -> Int ! {E}])\n\
total fn go() -> Int ! {E} { match get_it() { M(L(f)) => f(), _ => 0 } }\n\
total fn knot() -> Int { handle go() { get_it() => resume(M(L(go))) } }\n",
        "E_NOT_TOTAL",
    );
    assert!(c.render().contains("Handling `E` may not terminate"), "{}", c.render());
    // At an instantiation: `Run[T2[Int]]` hands out a `T2[Int]`, whose
    // recursion holds a function performing `Run[T2[Int]]`.
    let c = rejects(
        "effect Run[x] { run() -> x }\ntype N[a] = L(a) | M(N[T2[a]]) | F(() -> Int ! {Run[a]})\ntype T2[a] = C(a) | D(N[a])\n\
total fn body() -> Int ! {Run[T2[Int]]} { match run() { C(n) => n, D(_) => 0 } }\n\
total fn h() -> Int { handle body() { run() => resume(C(1)) } }\n",
        "E_NOT_TOTAL",
    );
    assert!(c.render().contains("Handling `Run` may not terminate"), "{}", c.render());
    // A state-like effect at a type holding a function that performs it:
    // `get_st` hands that function to the code performing the effect.
    let c = rejects(
        "effect St[b] { get_st() -> b, put_st(v: b) -> Unit }\ntype Holder = H(() -> Int ! {St[Holder]})\n\
total fn h(x: Holder, body: () -> Int ! {St[Holder]}) -> Int { handle body() { get_st() => resume(x), put_st(_) => resume(()) } }\n",
        "E_NOT_TOTAL",
    );
    assert!(c.render().contains("Handling `St` may not terminate"), "{}", c.render());
    // An operation that returns a function performing its own effect.
    let c = rejects("effect R { r_get() -> (() -> Int ! {R}) }\ntotal fn h() -> Int { handle 1 { r_get() => resume(fn() { 0 }) } }\n", "E_NOT_TOTAL");
    assert!(c.render().contains("Handling `R` may not terminate"), "{}", c.render());
    // An operation that takes such a function only gives it to the
    // handler, whose clauses run outside it.
    ok("effect G { give(k: () -> Int ! {G}) -> Int }\ntotal fn h() -> Int { handle give(fn() { 1 }) { give(_) => resume(0) } }\n");
    // An operation that returns a function taking such a function: the
    // code performing the effect gives it out again.
    ok("effect K { get_k() -> ((() -> Int ! {K}) -> Int ! {}) }\n\
total fn h() -> Int { handle { let k = get_k(); k(fn() { 1 }) } { get_k() => resume(fn(_) { 41 }) } }\n");
    // A type holding a function that performs the effect at another
    // argument: handling `Ask[Holder]` supplies no `Ask[Holder]` function.
    ok("effect Ask[a] { ask() -> a }\ntype Holder = H(() -> Int ! {Ask[Int]})\n\
total fn h(x: Holder, body: () -> Int ! {Ask[Holder]}) -> Int { handle body() { ask() => resume(x) } }\n");
}

#[test]
fn d2_field_projection_on_negative_types_requires_div() {
    // `.field` on a negatively recursive struct or single-variant sum type.
    rejects(
        "struct Fix { f: (Fix) -> Int ! {} }\n\
total fn go(x: Fix) -> Int { (x.f)(x) }\n",
        "E_NOT_TOTAL",
    );
    rejects(
        "type Fix = Mk { f: (Fix) -> Int ! {} }\n\
total fn go(x: Fix) -> Int { (x.f)(x) }\n",
        "E_NOT_TOTAL",
    );
    rejects(
        "struct Fix { f: (Fix) -> Int ! {} }\n\
fn go(x: Fix) -> Int { (x.f)(x) }\n\
total fn main() -> Int { go(Fix { f: go }) }\n",
        "E_DIVERGENCE",
    );
    // A function that takes a function that takes a `Fix`: a flip under a
    // flip still counts.
    let c = rejects(
        "struct Fix { f: ((Fix) -> Int ! {}) -> Int ! {} }\n\
total fn go(x: Fix) -> Int { (x.f)(fn(_) { 0 }) }\n",
        "E_NOT_TOTAL",
    );
    assert!(c.render().contains("`Fix` contains a function that can hand a `Fix` to a function it receives"), "{}", c.render());
    // The same through a data type whose parameter sits under two flips.
    rejects(
        "type Sink[a] = Sink((a) -> Int ! {})\ntype W[a] = W(Sink[Sink[a]])\nstruct V { w: W[V] }\n\
total fn go(x: V) -> Int { match x.w { W(_) => 0 } }\n",
        "E_NOT_TOTAL",
    );
    // A cell holds its value in the type's own direction: a widget holding
    // a cell of its parent is taken apart in total code.
    ok("struct Widget { name: String, on_click: () -> Int ! {Sync}, parent: Shared[Option[Widget]] }\n\
total fn click(w: Widget) -> Int ! {Sync} { let f = w.on_click; f() }\n");
    // A cell of the type that an operation's result hands in is taken in.
    rejects(
        "effect E[a] { get() -> a }\ntype T = T(() -> Int ! {E[Shared[Option[T]]], Sync})\n\
total fn peek(t: T) -> Int { match t { T(_) => 1 } }\n",
        "E_NOT_TOTAL",
    );
    // A cell the handler hands in, which the handled code writes back,
    // cannot hold a function that takes a function performing the effect,
    // even when the cell is made and written by functions passed in: a
    // cell's contents must be `Send`, and the check looks inside a
    // function's parameter types (the comment on `Polarities`).
    let c = rejects(
        "effect E { ctl getcell() -> Shared[Option[T]] }\ntype T = T((() -> Int ! {E, Sync}) -> Int ! {Sync})\n\
total fn run(mk: () -> Shared[Option[T]] ! {Sync}, wr: (Shared[Option[T]], T) -> Unit ! {Sync}) -> Int ! {Sync} {\n\
  let g = fn(th: () -> Int ! {E, Sync}) { handle th() { getcell() => { let c = mk(); let r = resume(c); match shared::read(c) { Some(T(g2)) => r + g2(th), None => r } } } }\n\
  let t = T(g)\n  g(fn() { let c = getcell(); wr(c, t); 1 })\n}\n\
fn main() ! {Console, Sync} { println(show(run(fn() { shared::new(None) }, fn(c, t) { let _ = shared::swap(c, Some(t)); () }))) }\n",
        "E_NOT_SEND",
    );
    assert!(c.render().contains("its type includes a function performing `E`"), "{}", c.render());
    // Plain fn still checks; positive struct field access stays total.
    ok("struct Fix { f: (Fix) -> Int ! {} }\nfn go(x: Fix) -> Int { (x.f)(x) }\n");
    ok("struct Good { f: () -> Int ! {} }\ntotal fn go(x: Good) -> Int { (x.f)() }\n");
}

#[test]
fn d2_d3_parametric_effect_landins_knot_requires_div() {
    // A positive-looking recursive type referencing itself in an effect row.
    rejects(
        "effect Ask[a] { ask() -> a }\n\
type Rec = Mk(() -> Unit ! {Ask[Rec]})\n\
total fn go() ! {Ask[Rec]} { let Mk(f) = ask(); f() }\n\
total fn main() { handle go() { ask() => resume(Mk(go)), } }\n",
        "E_NOT_TOTAL",
    );
    // Polymorphic handler wrapper still blocked by D2 on Rec.
    rejects(
        "effect Ask[a] { ask() -> a }\n\
type Rec = Mk(() -> Unit ! {Ask[Rec]})\n\
total fn run_ask(x: a, body: () -> Unit ! {Ask[a]}) { handle body() { ask() => resume(x), } }\n\
total fn go() ! {Ask[Rec]} { let Mk(f) = ask(); f() }\n\
total fn main() { run_ask(Mk(go), go) }\n",
        "E_NOT_TOTAL",
    );
    // Struct field projection + parametric effect.
    rejects(
        "effect Ask[a] { ask() -> a }\n\
struct Rec { f: () -> Unit ! {Ask[Rec]} }\n\
total fn go() ! {Ask[Rec]} { (ask().f)() }\n\
total fn main() { handle go() { ask() => resume(Rec { f: go }), } }\n",
        "E_NOT_TOTAL",
    );
    // D3 directly on instantiated handle of Ask[Rec].
    rejects(
        "effect Ask[a] { ask() -> a }\n\
type Rec = Mk(() -> Unit ! {Ask[Rec]})\n\
total fn run(r: Rec, body: () -> Unit ! {Ask[Rec]}) {\n\
  handle body() { ask() => resume(r), }\n\
}\n",
        "E_NOT_TOTAL",
    );
    // An effect over no parameter whose operation hands out the type that
    // holds a function performing it: taking a `Packet` apart is total, and
    // handling `Ask` is refused, at every handler.
    let packet = "effect Ask { get_p() -> Packet }\ntype Packet = Pack(() -> Int ! {Ask})\n\
total fn go() -> Int ! {Ask} { match get_p() { Pack(f) => f() } }\n";
    ok(&format!("{packet}total fn inspect(p: Packet) -> Int {{ let Pack(_) = p; 1 }}\n"));
    let c = rejects(&format!("{packet}total fn run(p: Packet) -> Int {{ handle go() {{ get_p() => resume(p) }} }}\n"), "E_NOT_TOTAL");
    assert!(c.render().contains("Handling `Ask` may not terminate"), "{}", c.render());
    // A scheduler handing out tasks that ask it for the next task: plain
    // code takes a task apart and runs it, and prints 11; handling `Sched`
    // in total code is refused.
    let sched = |total: &str| {
        format!(
            "effect Sched {{ next() -> Option[Task] }}\ntype Task = Task(() -> Int ! {{Sched}})\n\
{total}fn run_all(first: Task, rest: Array[Task]) -> Int {{\n  let Task(f) = first\n  handle f() state i = 0 {{\n    \
next() => {{ if i < len(rest) {{ let t = rest[i]; i = i + 1; resume(Some(t)) }} else {{ resume(None) }} }},\n  }}\n}}\n\
fn main() ! Console {{\n  let leaf = Task(fn() {{ 1 }})\n  let mid = Task(fn() {{ match next() {{ Some(Task(g)) => 10 + g(), None => 0 }} }})\n  \
println(show(run_all(mid, [leaf])))\n}}\n"
        )
    };
    let c = ok(&sched(""));
    let prog = ker::lower::lower_program(&c).expect("lower");
    let mut host = ker::eval::CaptureHost::new();
    ker::eval::run_main_with(&prog, &mut host).unwrap_or_else(|e| panic!("trap: {}", e));
    assert_eq!(host.stdout, "11\n");
    let c = rejects(&sched("total "), "E_NOT_TOTAL");
    assert!(c.render().contains("Handling `Sched` may not terminate"), "{}", c.render());
    // A declaration that hands in a function performing the effect is
    // refused at every handler, a generic one too: `run` at `a = Int`
    // hands `step` itself.
    let c = rejects(
        "effect Src[a] { load() -> Parcel }\ntype Parcel = Parcel(() -> Int ! {Src[Int]})\n\
total fn run(p: Parcel, body: () -> Int ! {Src[a]}) -> Int { handle body() { load() => resume(p) } }\n\
total fn step() -> Int ! {Src[Int]} { let Parcel(f) = load(); f() }\ntotal fn go() -> Int { run(Parcel(step), step) }\n",
        "E_NOT_TOTAL",
    );
    assert!(c.render().contains("Handling `Src` may not terminate"), "{}", c.render());
    // An operation's own type variable is chosen by the code performing
    // it. A handler given a function performing `Ask[b]` cannot run it
    // under a handler of `Ask[Wrap]`, so handling `Ask[Wrap]` is total;
    // one that hands back a function taking such a function gives it to
    // code that chose `b`, so it is refused.
    let chosen = |op: &str, more: &str| {
        format!(
            "effect Ask[a] {{ ask() -> a }}\neffect Poly[a] {{ {op} }}\n{more}type Wrap = Wrap(() -> Int ! {{Poly[Int]}})\n\
total fn run_ask(w: Wrap, body: () -> Int ! {{Ask[Wrap]}}) -> Int {{ handle body() {{ ask() => resume(w) }} }}\n"
        )
    };
    ok(&chosen("op(f: () -> Int ! {Ask[b]}) -> Int", ""));
    rejects(&chosen("op() -> ((() -> Int ! {Ask[b]}) -> Int ! {})", ""), "E_NOT_TOTAL");
    // The same holds of a function that performs a capability effect at an
    // instance the operation's performer chose, whatever else it names:
    // every handler makes its own instance, so none runs it.
    ok(&chosen(
        "op(f: () -> Int ! {Echo[Box]@s}) -> Int",
        "cap effect Echo[a] { echo(x: a) -> Int }\ntype Box = Box(() -> Int ! {Ask[Wrap]})\n",
    ));
    // A nested type passes ever larger arguments to itself: the check
    // gives up, and says so.
    let c = rejects(
        "effect Ask[x] { ask() -> x }\ntype N[a] = L(() -> Int ! {Ask[a]}) | M(N[Array[a]])\n\
total fn give(x: N[Int], body: () -> Int ! {Ask[N[Int]]}) -> Int { handle body() { ask() => resume(x) } }\n",
        "E_NOT_TOTAL",
    );
    assert!(c.render().contains("gave up at its limits on how large the types it follows grow"), "{}", c.render());
    // A `var` is a channel the operations' types do not show (the comment
    // on `Polarities`), closed by two facts: a closure that reads the
    // `var` cannot be stored in it, and a function an operation hands out
    // cannot read it.
    rejects("total fn knot() -> Int {\n  var f = fn() { 0 }\n  f = fn() { f() + 1 }\n  f()\n}\n", "E_INFINITE_TYPE");
    rejects(
        "effect E { do_it(k: () -> Int ! {E}) -> Int }\ntotal fn run() -> Int {\n  var saved: () -> Int ! {E} = fn() { 0 }\n  \
handle {\n    let _ = do_it(fn() { saved() })\n    saved()\n  } {\n    do_it(k) => { saved = k; resume(0) }\n  }\n}\n",
        "E_UNHANDLED_EFFECT",
    );
    // Controls: non-self-referential parametric effects and non-supplying Throw stay total.
    ok("effect Ask[a] { ask() -> a }\ntotal fn main() -> Int { handle ask() { ask() => resume(42), } }\n");
    ok("effect Ask[a] { ask() -> a }\ntotal fn main() -> Int { handle { let f: () -> Int ! {} = ask(); f() } { ask() => resume(fn() { 42 }), } }\n");
    ok("type Err = Err(String, () -> Unit ! {Throw[Err]})\ntotal fn msg(e: Err) -> String { let Err(s, _) = e; s }\n");
}

/// How a `Packet` holding a function that performs `Ask[Packet]` fares
/// when a handler supplies the packet through the operation's type.
#[derive(Clone, Copy)]
enum Knot {
    /// The handler can supply the packet to the function it holds, and
    /// `get` hands it to `read_packet`, which runs it.
    Refused,
    /// The handler can supply the packet, but only inside a function the
    /// reader passes to the operation, out of `get`'s reach: this body of
    /// `read_packet`, written at `Packet`, runs it there. That function's
    /// type allows no `Diverge`, so the match is refused as divergence.
    RefusedReading(&'static str),
    /// The handler cannot supply a packet.
    Accepted,
}

/// An operation of `Ask[a]` and how a handler and a reader use it. `get`
/// is the body of `get() -> Option[a] ! {Ask[a]}`; `clause` handles the
/// operation in `supply(x: a, ...)`.
struct Shape {
    what: &'static str,
    decls: &'static str,
    op: &'static str,
    clause: &'static str,
    get: &'static str,
    knot: Knot,
}

const SUPPLY_SHAPES: &[Shape] = &[
    Shape { what: "returns the parameter in a box of a box", decls: "type Box[a] = Box(a)\n", op: "ask_ker() -> Box[Box[a]]", clause: "ask_ker() => resume(Box(Box(x)))", get: "match ask_ker() { Box(Box(y)) => Some(y) }", knot: Knot::Refused },
    Shape { what: "returns the parameter three boxes deep", decls: "type Box[a] = Box(a)\n", op: "ask_ker() -> Box[Box[Box[a]]]", clause: "ask_ker() => resume(Box(Box(Box(x))))", get: "match ask_ker() { Box(Box(Box(y))) => Some(y) }", knot: Knot::Refused },
    Shape { what: "returns the parameter in an option of an option", decls: "", op: "ask_ker() -> Option[Option[a]]", clause: "ask_ker() => resume(Some(Some(x)))", get: "match ask_ker() { Some(Some(y)) => Some(y), _ => None }", knot: Knot::Refused },
    Shape { what: "returns the parameter in a recursive list of lists", decls: "type L[a] = Nil | Cons(a, L[a])\n", op: "ask_ker() -> L[L[a]]", clause: "ask_ker() => resume(Cons(Cons(x, Nil), Nil))", get: "match ask_ker() { Cons(Cons(y, _), _) => Some(y), _ => None }", knot: Knot::Refused },
    Shape { what: "returns the parameter in a pair holding a pair in its second argument", decls: "type Pr[a, b] = Pr(a, b)\n", op: "ask_ker() -> Pr[Int, Pr[Int, a]]", clause: "ask_ker() => resume(Pr(0, Pr(0, x)))", get: "match ask_ker() { Pr(_, Pr(_, y)) => Some(y) }", knot: Knot::Refused },
    Shape { what: "returns the parameter in a box of a tuple holding a box", decls: "type Box[a] = Box(a)\n", op: "ask_ker() -> Box[(Int, Box[a])]", clause: "ask_ker() => resume(Box((0, Box(x))))", get: "match ask_ker() { Box((_, Box(y))) => Some(y) }", knot: Knot::Refused },
    Shape { what: "returns the parameter in a box of a record holding a box", decls: "type Box[a] = Box(a)\n", op: "ask_ker() -> Box[{v: Box[a]}]", clause: "ask_ker() => resume(Box({v: Box(x)}))", get: "match ask_ker() { Box({v: Box(y)}) => Some(y) }", knot: Knot::Refused },
    Shape { what: "returns the parameter in an array of arrays", decls: "", op: "ask_ker() -> Array[Array[a]]", clause: "ask_ker() => resume([[x]])", get: "let xs = ask_ker()\n  if len(xs) > 0 {\n    let ys = xs[0]\n    if len(ys) > 0 { Some(ys[0]) } else { None }\n  } else { None }", knot: Knot::Refused },
    Shape { what: "returns the parameter in a dictionary whose values are dictionaries", decls: "", op: "ask_ker() -> Dict[Int, Dict[Int, a]]", clause: "ask_ker() => resume(dict::from_array([(0, dict::from_array([(0, x)]))]))", get: "match dict::get(ask_ker(), 0) { Some(d) => dict::get(d, 0), None => None }", knot: Knot::Refused },
    Shape { what: "returns a function returning the parameter in a box of a box", decls: "type Box[a] = Box(a)\n", op: "ask_ker() -> (() -> Box[Box[a]] ! {})", clause: "ask_ker() => resume(fn() { Box(Box(x)) })", get: "let g = ask_ker()\n  match g() { Box(Box(y)) => Some(y) }", knot: Knot::Refused },
    Shape { what: "takes a callback that takes the parameter in a box of a box", decls: "type Box[a] = Box(a)\n", op: "ask_ker(k: (Box[Box[a]]) -> b ! {}) -> b", clause: "ask_ker(k) => resume(k(Box(Box(x))))", get: "ask_ker(fn(bb) { match bb { Box(Box(y)) => Some(y) } })", knot: Knot::Refused },
    Shape { what: "returns a type whose parameter is only ever taken", decls: "type Sink[a] = Sink((a) -> Int ! {})\n", op: "ask_ker() -> Sink[a]", clause: "ask_ker() => resume(Sink(fn(p) { 0 }))", get: "match ask_ker() { Sink(_) => None }", knot: Knot::Accepted },
    Shape { what: "returns a type whose parameter is only ever taken, applied to itself", decls: "type Sink[a] = Sink((a) -> Int ! {})\n", op: "ask_ker() -> Sink[Sink[a]]", clause: "ask_ker() => resume(Sink(fn(s) { match s { Sink(k) => k(x) } }))", get: "match ask_ker() { Sink(_) => None }", knot: Knot::RefusedReading("match ask_ker() { Sink(g) => g(Sink(fn(p) { match p { Pack(f) => 1 + supply(p, f) } })) }") },
    Shape { what: "returns a type whose parameter is only ever taken, three deep", decls: "type Sink[a] = Sink((a) -> Int ! {})\n", op: "ask_ker() -> Sink[Sink[Sink[a]]]", clause: "ask_ker() => resume(Sink(fn(_) { 0 }))", get: "match ask_ker() { Sink(_) => None }", knot: Knot::Accepted },
    Shape { what: "returns a type whose parameter is only ever taken, four deep", decls: "type Sink[a] = Sink((a) -> Int ! {})\n", op: "ask_ker() -> Sink[Sink[Sink[Sink[a]]]]", clause: "ask_ker() => resume(Sink(fn(s3) { match s3 { Sink(k3) => k3(Sink(fn(s1) { match s1 { Sink(k1) => k1(x) } })) } }))", get: "match ask_ker() { Sink(_) => None }", knot: Knot::RefusedReading("match ask_ker() { Sink(g4) => g4(Sink(fn(s2) { match s2 { Sink(g2) => g2(Sink(fn(p) { match p { Pack(f) => 1 + supply(p, f) } })) } })) }") },
    Shape { what: "returns a type whose parameter no field uses", decls: "type Ph[a] = Ph(Int)\n", op: "ask_ker() -> Ph[a]", clause: "ask_ker() => resume(Ph(0))", get: "match ask_ker() { Ph(_) => None }", knot: Knot::Accepted },
    Shape { what: "returns the parameter in two types that hold each other", decls: "type Tw[a] = Tw(Tx[a])\ntype Tx[a] = Tx(a) | Tb(Tw[a])\n", op: "ask_ker() -> Tw[Tx[a]]", clause: "ask_ker() => resume(Tw(Tx(Tx(x))))", get: "match ask_ker() { Tw(Tx(Tx(y))) => Some(y), _ => None }", knot: Knot::Refused },
    Shape { what: "returns the parameter in a nested type applied to itself", decls: "type Nest[a] = Flat(a) | Deep(Nest[Array[a]])\n", op: "ask_ker() -> Nest[Nest[a]]", clause: "ask_ker() => resume(Flat(Flat(x)))", get: "match ask_ker() { Flat(Flat(y)) => Some(y), _ => None }", knot: Knot::Refused },
    Shape { what: "returns a function performing a second effect at the parameter in a box of a box", decls: "type Box[a] = Box(a)\neffect Tell[b] { told(v: b) -> Never }\n", op: "ask_ker() -> (() -> Int ! {Tell[Box[Box[a]]]})", clause: "ask_ker() => resume(fn() { told(Box(Box(x))) })", get: "let g = ask_ker()\n  handle g() { return(_) => None, told(v) => match v { Box(Box(y)) => Some(y) } }", knot: Knot::Refused },
    Shape { what: "returns a function performing a second effect that never mentions its parameter", decls: "type Box[a] = Box(a)\neffect Tag[b] { ping() -> Int }\n", op: "ask_ker() -> Box[Box[() -> Int ! {Tag[a]}]]", clause: "ask_ker() => resume(Box(Box(fn() { ping() })))", get: "match ask_ker() { Box(Box(_)) => None }", knot: Knot::Accepted },
    Shape { what: "takes a function performing a second effect that only hands its parameter out", decls: "type Box[a] = Box(a)\neffect Log[b] { log_ev(v: b) -> Unit }\n", op: "ask_ker(t: Box[Box[() -> Int ! {Log[a]}]]) -> Int", clause: "ask_ker(Box(Box(t))) => resume(handle t() { log_ev(_) => resume(()) })", get: "let _ = ask_ker(Box(Box(fn() { 0 })))\n  None", knot: Knot::Accepted },
    Shape { what: "takes a function performing a second effect that takes its parameter in", decls: "effect Reader[b] { read_env() -> b }\n", op: "ask_ker(t: () -> Int ! {Reader[a]}) -> Int", clause: "ask_ker(t) => resume(handle t() { read_env() => resume(x) })", get: "let _ = ask_ker(fn() { 0 })\n  None", knot: Knot::RefusedReading("ask_ker(fn() { let p = read_env()\n    match p { Pack(f) => 1 + supply(p, f) } })") },
];

/// A program over `shape` whose `Packet` holds a function performing
/// `{packet_row}`, run by `rest`. No function in it is recursive.
fn supply_program(shape: &Shape, packet_row: &str, rest: &str) -> String {
    let Shape { decls, op, clause, get, .. } = shape;
    format!(
        "type Other = Other(Int)\n{decls}effect Ask[a] {{ {op} }}\ntype Packet = Pack(() -> Int ! {{{packet_row}}})\n\
total fn supply(x: a, body: () -> Int ! {{Ask[a]}}) -> Int {{\n  handle body() {{ {clause} }}\n}}\n\
total fn get() -> Option[a] ! {{Ask[a]}} {{\n  {get}\n}}\n{rest}"
    )
}

#[test]
fn a_packet_performing_an_effect_at_itself_is_refused_when_the_operation_hands_the_parameter_out_through_data_types() {
    for shape in SUPPLY_SHAPES {
        let through_get = "match get() { Some(Pack(f)) => 1 + f(), None => 0 }";
        let (read, refused) = match shape.knot {
            Knot::Refused => (through_get, Some("E_NOT_TOTAL")),
            Knot::RefusedReading(body) => (body, Some("E_DIVERGENCE")),
            Knot::Accepted => (through_get, None),
        };
        let src = supply_program(
            shape,
            "Ask[Packet]",
            &format!("total fn read_packet() -> Int ! {{Ask[Packet]}} {{\n  {read}\n}}\ntotal fn count() -> Int {{ supply(Pack(read_packet), read_packet) }}\n"),
        );
        match refused {
            Some(code) => {
                let c = rejects(&src, code);
                assert!(c.render().contains("`Packet` contains a function that can take in a `Packet`, directly or through the functions and effects it uses (a negatively recursive type)"), "operation that {}:\n{}", shape.what, c.render());
            }
            None => {
                ok(&src);
            }
        }
    }
}

#[test]
fn a_packet_performing_the_effect_at_int_or_at_another_type_is_accepted_for_every_operation_type() {
    for shape in SUPPLY_SHAPES {
        ok(&supply_program(
            shape,
            "Ask[Int]",
            "total fn read_int() -> Int ! {Ask[Int]} { match get() { Some(n) => n, None => 0 } }\n\
total fn count() -> Int { supply(41, fn() { match Pack(read_int) { Pack(f) => f() } }) }\n",
        ));
        ok(&supply_program(
            shape,
            "Ask[Other]",
            "total fn read_other() -> Int ! {Ask[Other]} { match get() { Some(Other(n)) => n, None => 0 } }\n\
total fn count() -> Int { supply(Other(41), fn() { match Pack(read_other) { Pack(f) => f() } }) }\n",
        ));
    }
}

#[test]
fn while_requires_diverge_everywhere() {
    // Pure lambda with explicit empty effect row.
    rejects("fn main() -> Int { let f: () -> Unit ! {} = fn() { while true {} }; 0 }\n", "E_DIVERGENCE");
    // Unannotated lambda infers Diverge so a total caller cannot run it.
    rejects("total fn main() -> Int { let f = fn() { while true {} }; f(); 0 }\n", "E_DIVERGENCE");
    // Top-level constant initializer.
    rejects("let x: Int = { while true {}; 0 }\n", "E_DIVERGENCE");
    // Local total fn (with and without explicit return type).
    rejects("fn main() -> Int { total fn inner() -> Unit { while true {} }; inner(); 0 }\n", "E_NOT_TOTAL");
    rejects("fn main() -> Int { total fn inner() { while true {} }; inner(); 0 }\n", "E_NOT_TOTAL");
    // Contracts: decreases, spec requires, requires, assert.
    rejects("fn f(n: Int) -> Int decreases { while true {}; n } { n }\n", "E_IMPURE_CONTRACT");
    rejects("fn f(n: Int) -> Int spec requires { while true {}; true } { n }\n", "E_IMPURE_CONTRACT");
    rejects("fn f(n: Int) -> Int requires { while true {}; true } { n }\n", "E_IMPURE_CONTRACT");
    rejects("fn f() -> Int { assert { while true {}; true }; 0 }\n", "E_IMPURE_CONTRACT");
    // Controls: creating (not calling) a diverging closure in a total fn is total; plain fn while still works.
    ok("total fn make() -> (() -> Unit ! {Diverge}) { fn() { while true {} } }\n");
    ok("fn spin() -> Unit { while true {} }\n");
}

#[test]
fn implicit_trait_calls_and_closures_count_for_termination() {
    // 1. Comparison operators ==, !=, <, <=, >, >= (self and mutual recursion).
    rejects("struct S { x: Int }\nimpl Eq[S] { fn eq(a, b) { a == b } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nimpl Eq[S] { fn eq(a, b) { a != b } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nimpl Ord[S] { fn cmp(a, b) { if a < b { Less } else { Equal } } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nimpl Ord[S] { fn cmp(a, b) { if a <= b { Less } else { Equal } } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nimpl Eq[S] { fn eq(a, b) { f(a) } }\ntotal fn f(s: S) -> Bool { s == s }\n", "E_NOT_TOTAL");
    // 2. Compound assignment +=, -=, *=, /=.
    rejects("struct S { x: Int }\nimpl Add[S] { fn add(a, b) { var r = a; r += b; r } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nimpl Sub[S] { fn sub(a, b) { var r = a; r -= b; r } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nimpl Add[S] { fn add(a, b) { f(a) } }\ntotal fn f(s: S) -> S { var r = s; r += s; r }\n", "E_NOT_TOTAL");
    // 3. Builtins with trait bounds: show(x) and cmp(a, b).
    rejects("struct S { x: Int }\nimpl Show[S] { fn show(s) { show(s) } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nimpl Ord[S] { fn cmp(a, b) { cmp(a, b) } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nimpl Show[S] { fn show(s) { f(s) } }\ntotal fn f(s: S) -> String { show(s) }\n", "E_NOT_TOTAL");
    // 4. Derived / structural wrappers: struct W { s: S }, (S, Int), [S], sort, list::sort, Set, SortedDict, Dict, array::unique.
    rejects("struct S { x: Int }\nstruct W { s: S }\nimpl Eq[S] { fn eq(a, b) { W { s: a } == W { s: b } } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nimpl Eq[S] { fn eq(a, b) { [a] == [b] } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nstruct W { s: S }\nimpl Show[S] { fn show(s) { show(W { s }) } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nstruct W { s: S }\nimpl Ord[S] { fn cmp(a, b) { let _ = sort([W { s: a }, W { s: b }]); Equal } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nimpl Ord[S] { fn cmp(a, b) { let _ = sort([(a, 1), (b, 2)]); Equal } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nstruct W { s: S }\nimpl Ord[S] { fn cmp(a, b) { let _ = set::insert(set::empty(), W { s: a }); Equal } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nstruct W { s: S }\nimpl Ord[S] { fn cmp(a, b) { let _ = [W { s: a }: 1]; Equal } }\n", "E_DIVERGENCE");
    // 5. String interpolation "{s}" (Display and Show fallback).
    rejects("struct S { x: Int }\nimpl Display[S] { fn display(s) { \"User({s})\" } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nimpl Show[S] { fn show(s) { \"User({s})\" } }\n", "E_DIVERGENCE");
    rejects("struct S { x: Int }\nimpl Display[S] { fn display(s) { f(s) } }\ntotal fn f(s: S) -> String { \"{s}\" }\n", "E_NOT_TOTAL");
    // The parts of an interpolated container are shown with `Show`.
    rejects("struct S { x: Int }\nimpl Show[S] { fn show(s) { \"{[s]}\" } }\nimpl Display[S] { fn display(s) { \"D\" } }\n", "E_DIVERGENCE");
    // 6. `for` over custom Iterable / Iterator calling back into impl or total fn.
    rejects(
        "struct S { x: Int }\nstruct It { x: Int }\n\
impl Iterator[It] { type Item = Int; fn next(it) { Some((it.x, it)) } }\n\
impl Iterable[S] { type Item = Int; type Iter = It; fn iter(s) { for _ in s { () }; It { x: s.x } } }\n",
        "E_DIVERGENCE",
    );
    // 7. Trait default methods using == and default <-> impl mutual recursion.
    rejects(
        "struct S { x: Int }\ntrait T[a] : Eq[a] { total fn eq_self(x: a) -> Bool { x == x } }\n\
impl T[S] {}\nimpl Eq[S] { fn eq(a, b) { eq_self(a) } }\n",
        "E_DIVERGENCE",
    );
    rejects(
        "trait Cyc[a] {\n  total fn f1(x: a) -> Int { f2(x) }\n  total fn f2(x: a) -> Int\n}\n\
impl Cyc[Int] {\n  total fn f2(x: Int) -> Int { f1(x) }\n}\n\
total fn boom(x: Int) -> Int { f1(x) }\n",
        "E_DIVERGENCE",
    );
    // A supertrait's impl that a whole dictionary selects, through a
    // function whose signature is inferred.
    rejects(
        "struct W[a] { x: a }\ntrait Base[a] { total fn value(x: a) -> Int }\ntrait Sub[a]: Base[a] { total fn ok(x: a) -> Bool }\n\
impl Base[W[a]] { total fn value(x) { go(1) } }\nimpl Sub[W[a]] { total fn ok(x) { true } }\n\
total fn work(y: a) -> Int where Sub[a] { value(y) }\ntotal fn via(x) { work(W { x: x }) }\ntotal fn go(x: Int) -> Int { via(x) }\n",
        "E_DIVERGENCE",
    );
    // ... and a blanket impl that answers that impl's bound on its parameter.
    rejects(
        "struct W[a] { x: a }\ntrait Cee[a] { total fn c(x: a) -> Int }\nimpl Cee[a] { total fn c(x) { go(1) } }\n\
trait Base[a] { total fn value(x: a) -> Int }\ntrait Sub[a]: Base[a] { total fn ok(x: a) -> Bool }\n\
impl Base[W[a]] where Cee[a] { total fn value(x) { c(x.x) } }\nimpl Sub[W[a]] { total fn ok(x) { true } }\n\
total fn work(y: a) -> Int where Sub[a] { value(y) }\ntotal fn via(x) { work(W { x: x }) }\ntotal fn go(x: Int) -> Int { via(x) }\n",
        "E_DIVERGENCE",
    );
    // Contract recursion through an inherited default method.
    rejects(
        "trait Cyc[a] {\n  total fn f1(x: a) -> Int { f2(x) }\n  total fn f2(x: a) -> Int\n}\n\
impl Cyc[Int] {\n  total fn f2(x: Int) -> Int requires f1(x) == 0 { 0 }\n}\n",
        "E_IMPURE_CONTRACT",
    );
    // 8. Recursive private fn passing closure to pure total fn or calling itself in assert.
    rejects(
        "total fn call_it(g: () -> Int ! {}) -> Int { g() }\n\
fn spin() -> Int { call_it(fn() { spin() }) }\n",
        "E_DIVERGENCE",
    );
    rejects("fn spin() -> Int { assert spin() == 0; 0 }\n", "E_IMPURE_CONTRACT");
    // 9. Lambda inside fn with `decreases` called from total fn.
    rejects(
        "fn spin(x: Int) -> Int decreases x { let g = fn() { spin(x) }; g() }\n\
total fn call_spin() -> Int { spin(5) }\n",
        "E_DIVERGENCE",
    );
    // 10. Contract recursion via `==`.
    rejects(
        "struct S { x: Int }\n\
impl Eq[S] { fn eq(a, b) { f(a) } }\n\
fn f(a: S) -> Bool requires a == a { true }\n",
        "E_IMPURE_CONTRACT",
    );
    // Controls: structural recursion via ==, show, cmp, and interpolation stays total!
    ok("type Tree = Leaf(Int) | Node(Tree, Tree)\n\
impl Eq[Tree] {\n  fn eq(a, b) {\n    match (a, b) {\n      (Leaf(x), Leaf(y)) => x == y,\n      (Node(l1, r1), Node(l2, r2)) => l1 == l2 and r1 == r2,\n      _ => false,\n    }\n  }\n}\n\
impl Show[Tree] {\n  fn show(t) {\n    match t {\n      Leaf(x) => show(x),\n      Node(l, r) => \"(\" ++ show(l) ++ \", \" ++ show(r) ++ \")\",\n    }\n  }\n}\n\
impl Display[Tree] {\n  fn display(t) {\n    match t {\n      Leaf(x) => \"{x}\",\n      Node(l, r) => \"({l}, {r})\",\n    }\n  }\n}\n\
impl Ord[Tree] {\n  fn cmp(a, b) {\n    match (a, b) {\n      (Leaf(x), Leaf(y)) => cmp(x, y),\n      (Leaf(_), Node(_, _)) => Less,\n      (Node(_, _), Leaf(_)) => Greater,\n      (Node(l1, r1), Node(l2, r2)) => match cmp(l1, l2) {\n        Equal => cmp(r1, r2),\n        other => other,\n      },\n    }\n  }\n}\n");
    // A `Display` that interpolates a container of its own type runs `Show`
    // on the parts, not itself.
    ok("type Tree = Leaf(Int) | Node(Array[Tree])\nimpl Display[Tree] { fn display(t) { match t { Leaf(n) => \"{n}\", Node(kids) => \"node{kids}\" } } }\n");
    for part in ["[s]", "(s, s)", "r"] {
        ok(&format!("struct S {{ x: Int }}\nimpl Show[S] {{ fn show(s) {{ \"S\" }} }}\nimpl Display[S] {{ fn display(s) {{ let r = {{a: s}}; \"{{{part}}}\" }} }}\n"));
    }
}

#[test]
fn an_element_of_a_container_part_is_a_strict_subterm() {
    // A method reaching itself through the built-in instances of a
    // container is called on the container's elements, position for
    // position: on the elements of a part of a parameter, it shrinks.
    let tree = |cont: &str, imp: &str| format!("type T = L(Int) | N({cont})\n{imp}\n");
    let eq = |cont: &str, rec: &str| tree(cont, &format!("impl Eq[T] {{ total fn eq(a, b) {{ match (a, b) {{ (L(x), L(y)) => x == y, (N(xs), N(ys)) => {rec}, _ => false }} }} }}"));
    let show = |cont: &str, rec: &str| tree(cont, &format!("impl Show[T] {{ total fn show(t) {{ match t {{ L(n) => \"{{n}}\", N(xs) => {rec} }} }} }}"));
    for cont in ["Array[T]", "Option[T]", "Dict[String, T]", "(T, Int)", "Array[Option[T]]", "Result[T, Int]"] {
        ok(&eq(cont, "xs == ys"));
        ok(&eq(cont, "not (xs != ys)"));
        ok(&eq(cont, "{ let p = xs; let q = ys; p == q }"));
        ok(&show(cont, "show(xs)"));
        ok(&show(cont, "\"n{xs}\""));
        ok(&tree(cont, "impl Ord[T] { total fn cmp(a, b) { match (a, b) { (L(x), L(y)) => cmp(x, y), (L(_), N(_)) => Less, (N(_), L(_)) => Greater, (N(xs), N(ys)) => if xs < ys { Less } else { cmp(xs, ys) } } } }"));
    }
    // Position zero shrinks at every call; the other operand is unknown.
    ok(&eq("Array[T]", "xs == [b]"));
    // A derived wrapper is a container too, and so is a mutual helper's
    // parameter.
    ok("type T = L(Int) | N(W)\ntype W = W(Array[T])\nimpl Eq[T] { total fn eq(a, b) { match (a, b) { (L(x), L(y)) => x == y, (N(v), N(w)) => v == w, _ => false } } }\n");
    ok("type T = L(Int) | N(Array[T])\ntotal fn same(p: Array[T], q: Array[T]) -> Bool { p == q }\nimpl Eq[T] { total fn eq(a, b) { match (a, b) { (L(x), L(y)) => x == y, (N(xs), N(ys)) => same(xs, ys), _ => false } } }\n");
    // Elements of a container built around the parameters, or of a `var`
    // the check does not follow, are not known to shrink.
    rejects(&eq("Array[T]", "[a] == [b]"), "E_DIVERGENCE");
    rejects(&eq("Option[T]", "Some(a) == Some(b)"), "E_DIVERGENCE");
    rejects(&show("Array[T]", "show([t])"), "E_DIVERGENCE");
    rejects(&show("Array[T]", "\"{[t]}\""), "E_DIVERGENCE");
    rejects(&eq("Array[T]", "{ var v = xs; var w = ys; v = [a]; w = [b]; v == w }"), "E_DIVERGENCE");
    rejects("type T = L(Int) | N(Array[T])\ntotal fn same(p: Array[T], q: Array[T]) -> Bool { p == q }\nimpl Eq[T] { total fn eq(a, b) { same([a], [b]) } }\n", "E_NOT_TOTAL");
}

#[test]
fn an_element_a_loop_or_a_built_in_index_reads_is_a_strict_subterm() {
    let t = "type T = L(Int) | N(Array[T])\n";
    ok(&format!("{t}total fn size(t: T) -> Int {{ match t {{ L(_) => 1, N(kids) => {{ var s = 1; for k in kids {{ s = s + size(k) }}; s }} }} }}\n"));
    ok(&format!("{t}total fn sum(t: T) -> Int {{ match t {{ L(n) => n, N(kids) => {{ var s = 0; for i in range(0, len(kids)) {{ let k = kids[i]; s = s + sum(k) }}; s }} }} }}\n"));
    ok(&format!("{t}total fn same(xs: Array[T], ys: Array[T]) -> Bool {{ for i in range(0, len(xs)) {{ if i < len(ys) and not (xs[i] == ys[i]) {{ return false }} }}; len(xs) == len(ys) }}\nimpl Eq[T] {{ total fn eq(a, b) {{ match (a, b) {{ (L(x), L(y)) => x == y, (N(xs), N(ys)) => same(xs, ys), _ => false }} }} }}\n"));
    ok("type J = JN(Int) | JO(Dict[String, J])\ntotal fn depth(j: J) -> Int { match j { JN(_) => 0, JO(d) => if has(d, \"k\") { 1 + depth(d[\"k\"]) } else { 1 } } }\n");
    // What a user `Index` or `Iterable` gives is its own code's choice.
    rejects("type T = L(Int) | N(W)\ntype W = W(Int)\nimpl Index[W] { type Key = Int; type Val = T; total fn index(w, k) { N(W(k)) } total fn has(w, k) { true } }\ntotal fn f(t: T) -> Int { match t { N(w) => f(w[0]), L(n) => n } }\n", "E_NOT_TOTAL");
    rejects("type T = L(Int) | N(Bag)\nstruct Bag { n: Int }\nstruct It { left: Int }\n\
impl Iterator[It] { type Item = T; fn next(it) { if it.left <= 0 { None } else { Some((N(Bag { n: 1 }), It { left: it.left - 1 })) } } }\n\
impl Iterable[Bag] { type Item = T; type Iter = It; fn iter(b) { It { left: b.n } } }\n\
total fn f(t: T) -> Int { match t { L(n) => n, N(bag) => { var s = 0; for k in bag { s = s + f(k) }; s } } }\n", "E_NOT_TOTAL");
}

#[test]
fn a_component_of_a_tuple_part_is_a_strict_part() {
    let t = "type T = L(Int) | N(Array[(String, T)])\n";
    ok(&format!("{t}total fn size(t: T) -> Int {{ match t {{ L(_) => 1, N(kids) => {{ var n = 1; for (name, k) in kids {{ n = n + size(k) }}; n }} }} }}\n"));
    ok(&format!("{t}total fn size(t: T) -> Int {{ match t {{ L(_) => 1, N(kids) => {{ var n = 1; for p in kids {{ let (name, k) = p; n = n + size(k) }}; n }} }} }}\n"));
    // A tuple built around the parameter is not a part of it.
    rejects(&format!("{t}total fn size(t: T) -> Int {{ match t {{ L(_) => 1, N(kids) => {{ let (name, k) = (\"x\", t); size(k) }} }} }}\n"), "E_NOT_TOTAL");
}

#[test]
fn a_local_function_used_only_by_calls_runs_at_each_call() {
    let t = "type T = L(Int) | N(Array[T])\n";
    let size = |body: &str| format!("{t}total fn size(t: T) -> Int {{ match t {{ L(_) => 1, N(ks) => {{ {body} }} }} }}\n");
    // A lambda a `let` binds, a `total` local `fn`, a name for the function
    // itself: each call runs it on what that call passes.
    ok(&size("let one = fn(k) { size(k) }; var n = 1; for k in ks { n = n + one(k) }; n"));
    ok(&size("total fn one(k: T) -> Int { size(k) }; var n = 1; for k in ks { n = n + one(k) }; n"));
    ok(&size("let again = size; var n = 1; for k in ks { n = n + again(k) }; n"));
    ok(&format!("type T = L(Int) | N(Array[(String, T)])\ntotal fn size(t: T) -> Int {{ match t {{ L(_) => 1, N(kids) => {{ let one = fn((name, k)) {{ size(k) }}; var n = 1; for p in kids {{ n = n + one(p) }}; n }} }} }}\n"));
    let show = |body: &str| format!("{t}impl Show[T] {{ fn show(t) {{ match t {{ L(n) => show(n), N(ks) => {{ {body} }} }} }} }}\n");
    ok(&show("let one = fn(k) { \"<{show(k)}>\" }; var s = \"N\"; for k in ks { s = \"{s} {one(k)}\" }; s"));
    // One call on the whole value is enough to loop.
    rejects(&size("let one = fn(k) { size(k) }; var n = 1; for k in ks { n = n + one(k) }; n + one(t)"), "E_NOT_TOTAL");
    rejects(&size("let again = size; again(t)"), "E_NOT_TOTAL");
    rejects(&show("let one = fn(k) { \"<{show(k)}>\" }; var s = \"N\"; for k in ks { s = \"{s} {one(k)}\" }; \"{s}{one(t)}\""), "E_DIVERGENCE");
    // A name for it runs it where that name is called.
    ok(&size("let one = fn(k) { size(k) }; let two = one; var n = 1; for k in ks { n = n + two(k) }; n"));
    // Used other than by calls, it may run anywhere on anything: once
    // with its parameters unknown.
    rejects(&size("let one = fn(k) { size(k) }; let two = [one]; var n = 1; for k in ks { n = n + two[0](k) }; n"), "E_NOT_TOTAL");
    // A call through a local name is not a direct call, so no measure
    // covers it.
    let c = rejects("total fn spin(n: Int) -> Int\n  decreases n\n{ let again = spin; if n <= 0 { 0 } else { again(n - 1) } }\n", "E_NOT_TOTAL");
    assert!(c.render().contains("calls itself here through a local name bound to it rather than by its own name, where its `decreases` measure is not checked"), "{}", c.render());
    // Nor is a call whose head is a block or an ascription ending in its
    // name, and the message says that is how it was called.
    for head in ["{ spin }", "(spin: (Int) -> Int)"] {
        let c = rejects(&format!("total fn spin(n: Int) -> Int\n  decreases n\n{{ if n <= 0 {{ 0 }} else {{ {head}(n - 1) }} }}\n"), "E_NOT_TOTAL");
        assert!(c.render().contains("calls itself here through a block or an ascription that ends in its name, not by its name alone"), "{}", c.render());
    }
}

#[test]
fn a_function_handed_to_another_runs_as_that_ones_summary_says() {
    let t = "type Tr = Leaf(Int) | Node(Array[Tr])\n";
    let show = |node: &str| format!("{t}impl Show[Tr] {{ fn show(t) {{ match t {{ Leaf(n) => show(n), Node(ks) => {node} }} }} }}\n");
    let size = |node: &str| format!("{t}total fn size(t: Tr) -> Int {{ match t {{ Leaf(_) => 1, Node(ks) => {node} }} }}\n");
    // The prelude's `map`, `fold`, `all` and `any` call what they are
    // handed on elements of the array they are given.
    ok(&show("{ let parts = map(ks, show); \"N{parts}\" }"));
    ok(&show("{ let parts = map(ks, fn(k) { show(k) }); \"N{parts}\" }"));
    ok(&show("fold(ks, \"N\", fn(acc, k) { \"{acc} {show(k)}\" })"));
    ok(&show("{ let one = fn(k) { \"<{show(k)}>\" }; let parts = map(ks, one); \"N{parts}\" }"));
    ok(&show("{ let render: (Tr) -> String ! {} = show; let parts = map(ks, render); \"N{parts}\" }"));
    ok(&size("1 + sum(map(ks, fn(k) { size(k) }))"));
    ok(&size("fold(ks, 1, fn(acc, k) { acc + size(k) })"));
    ok(&format!("{t}impl Eq[Tr] {{ total fn eq(a, b) {{ match (a, b) {{ (Leaf(x), Leaf(y)) => x == y, (Node(xs), Node(ys)) => len(xs) == len(ys) and all(xs, fn(x) {{ any(ys, fn(y) {{ x == y }}) }}), _ => false }} }} }}\n"));
    // Helpers of your own: recursion on an index, a `for`, list recursion,
    // and one helper handing it on to another.
    ok(&format!("{t}total fn each_from(xs: Array[Tr], f: (Tr) -> String ! e, i: Int, acc: String) -> String ! e\n  requires i >= 0\n  decreases len(xs) - i\n{{ if i >= len(xs) {{ acc }} else {{ each_from(xs, f, i + 1, \"{{acc}} {{f(xs[i])}}\") }} }}\nimpl Show[Tr] {{ fn show(t) {{ match t {{ Leaf(n) => show(n), Node(ks) => each_from(ks, show, 0, \"\") }} }} }}\n"));
    ok(&format!("total fn total_of(xs: Array[Tr], f: (Tr) -> Int ! e) -> Int ! e {{ var s = 0; for x in xs {{ s = s + f(x) }}; s }}\n{}", size("1 + total_of(ks, size)")));
    ok("type L[a] = Nil | Cons(a, L[a])\ntype Rose = Rose(Int, L[Rose])\ntotal fn lmap(xs: L[a], f: (a) -> b ! e) -> L[b] ! e { match xs { Nil => Nil, Cons(h, t) => Cons(f(h), lmap(t, f)) } }\ntotal fn lsum(xs: L[Int]) -> Int { match xs { Nil => 0, Cons(h, t) => h + lsum(t) } }\ntotal fn size(r: Rose) -> Int { match r { Rose(_, ks) => 1 + lsum(lmap(ks, size)) } }\n");
    ok(&format!("total fn inner(xs: Array[Tr], f: (Tr) -> Int ! e) -> Int ! e {{ fold(xs, 0, fn(acc, x) {{ acc + f(x) }}) }}\ntotal fn outer(f: (Tr) -> Int ! e, xs: Array[Tr]) -> Int ! e {{ inner(xs, f) }}\n{}", size("1 + outer(size, ks)")));
    // Applied to the whole value, or to a value built around a part.
    rejects(&show("{ let parts = map([t], show); \"N{parts}\" }"), "E_DIVERGENCE");
    rejects(&show("{ let parts = map(ks, fn(k) { show(t) }); \"N{parts}\" }"), "E_DIVERGENCE");
    rejects(&show("{ let parts = map(ks, fn(k) { show(Node([k])) }); \"N{parts}\" }"), "E_DIVERGENCE");
    // A local `fn` handed over and also called on the whole value.
    rejects(&show("{ fn go(k: Tr) -> String { show(k) }; let parts = map(ks, go); \"{parts}{go(t)}\" }"), "E_DIVERGENCE");
}

#[test]
fn a_hand_over_is_refused_where_the_callee_can_call_it_on_what_is_not_a_part() {
    let t = "type Tr = Leaf(Int) | Node(Array[Tr])\n";
    let n = "type N = Z | S(N)\n";
    // The callee swaps its arrays when it calls itself: from the first
    // call, `f` is applied to parts of `ys` too.
    let c = rejects(&format!("{t}total fn h(f: (Tr) -> String ! e, xs: Array[Tr], ys: Array[Tr], n: Int) -> String ! e\n  decreases n\n{{ if n <= 0 {{ if len(xs) > 0 {{ f(xs[0]) }} else {{ \"\" }} }} else {{ h(f, ys, xs, n - 1) }} }}\nimpl Show[Tr] {{ fn show(t) {{ match t {{ Leaf(n) => show(n), Node(ks) => h(show, ks, [t], 1) }} }} }}\n"), "E_DIVERGENCE");
    assert!(c.render().contains("is handed to `h` here, and `h` calls it on something I can't show is structurally smaller"), "{}", c.render());
    // It swaps its two function parameters.
    let c = rejects(&format!("{t}total fn h(f: (Tr) -> String ! e, g: (Tr) -> String ! e, xs: Array[Tr], t: Tr, n: Int) -> String ! e\n  decreases n\n{{ if n <= 0 {{ \"{{f(t)}}\" }} else if len(xs) > 0 {{ \"{{g(xs[0])}}{{h(g, f, xs, t, n - 1)}}\" }} else {{ \"\" }} }}\nfn other(t: Tr) -> String {{ \"x\" }}\nimpl Show[Tr] {{ fn show(t) {{ match t {{ Leaf(n) => show(n), Node(ks) => h(other, show, ks, t, 1) }} }} }}\n"), "E_DIVERGENCE");
    assert!(c.render().contains("when it calls itself, passes something else in its place"), "{}", c.render());
    // One parameter, called on a part and on the whole: every row counts,
    // for a lambda as for a name.
    rejects(&format!("{t}total fn both(xs: Array[Tr], ys: Array[Tr], f: (Tr) -> String ! e) -> String ! e {{ if len(xs) > 0 and len(ys) > 0 {{ \"{{f(xs[0])}}{{f(ys[0])}}\" }} else {{ \"\" }} }}\nimpl Show[Tr] {{ fn show(t) {{ match t {{ Leaf(n) => show(n), Node(ks) => both(ks, [t], fn(k) {{ show(k) }}) }} }} }}\n"), "E_DIVERGENCE");
    rejects(&format!("{n}total fn both(a: N, b: N, cb: (N) -> Bool ! {{}}) -> Bool {{ cb(a) and cb(b) }}\ntotal fn visit(n: N) -> Bool {{ match n {{ Z => true, S(k) => both(k, n, fn(x) {{ visit(x) }}) }} }}\n"), "E_NOT_TOTAL");
    rejects(&format!("{n}total fn bounce(a: N, b: N, flag: N, cb: (N) -> Bool ! {{}}) -> Bool {{ match flag {{ S(k) => bounce(b, a, k, cb), Z => cb(a) }} }}\ntotal fn visit(n: N) -> Bool {{ match n {{ Z => true, S(m) => bounce(m, n, S(Z), visit) }} }}\n"), "E_NOT_TOTAL");
    // A measure, a precondition or a postcondition is the callee's code too.
    let show_n = |apply: &str| format!("{n}{apply}\nimpl Show[N] {{ fn show(n) {{ match n {{ Z => \"z\", S(k) => apply(n, k, show) }} }} }}\n");
    rejects(&show_n("total fn apply(n: N, child: N, cb: (N) -> String ! {}) -> String\n  decreases if cb(n) == \"z\" { 0 } else { 1 }\n{ cb(child) }"), "E_DIVERGENCE");
    rejects(&show_n("total fn apply(n: N, child: N, cb: (N) -> String ! {}) -> String\n  spec ensures cb(n) == result\n{ cb(child) }"), "E_DIVERGENCE");
    rejects(&show_n("total fn apply(n: N, child: N, cb: (N) -> String ! {}) -> String\n  requires cb(n) != \"\"\n{ cb(child) }"), "E_DIVERGENCE");
    // A callee that keeps it, returns it, or hands it to an effect.
    let c = rejects(&format!("{n}total fn keep(k: (N) -> Bool ! {{}}) -> (N) -> Bool ! {{}} {{ k }}\ntotal fn visit(n: N) -> Bool {{ match n {{ Z => true, S(m) => keep(visit)(m) }} }}\n"), "E_NOT_TOTAL");
    assert!(c.render().contains("`visit` is handed to `keep` here, which may keep it or pass it on rather than only call it"), "{}", c.render());
    rejects(&format!("{n}total fn same(f: (N) -> Int ! {{}}) -> (N) -> Int ! {{}} {{ f }}\ntotal fn loop(n: N) -> Int {{ let g = same(loop); g(n) }}\n"), "E_NOT_TOTAL");
    rejects(&format!("{n}effect Use {{ deliver(f: (N) -> Bool ! {{}}) -> Bool }}\ntotal fn apply(n: N, cb: (N) -> Bool ! {{}}) -> Bool ! Use {{ cb(n) and deliver(cb) }}\ntotal fn visit(n: N) -> Bool {{ match n {{ Z => true, S(m) => handle apply(m, visit) {{ return(z) => z, deliver(f) => resume(f(n)) }} }} }}\n"), "E_NOT_TOTAL");
    rejects(&format!("{n}struct Box {{ f: (N) -> Bool ! {{}} }}\ntotal fn box(n: N, k: (N) -> Bool ! {{}}) -> Box {{ let v = k(n); Box {{ f: fn(x) {{ v and k(x) }} }} }}\ntotal fn visit(n: N) -> Bool {{ match n {{ Z => true, S(m) => {{ let b = box(m, visit); let g = b.f; g(n) }} }} }}\n"), "E_NOT_TOTAL");
    // A closure that captures a `var` and calls the function on it.
    rejects(&format!("{n}total fn h(n: N, k: () -> Int ! e) -> Int ! e {{ match n {{ Z => k(), S(m) => {{ var cur = m; let g = fn() {{ h(cur, k) }}; cur = n; h(m, g) }} }} }}\n"), "E_NOT_TOTAL");
    // A call the callee makes is not a direct call, so no measure covers it.
    let c = rejects("total fn invoke(x: Int, k: (Int) -> Bool ! {}) -> Bool { k(x) }\ntotal fn spin(n: Int) -> Bool\n  decreases n\n{ if n == 0 { true } else { invoke(n, spin) } }\n", "E_NOT_TOTAL");
    assert!(c.render().contains("`spin` is handed to `invoke` here, which calls it where its `decreases` measure is not checked"), "{}", c.render());
}

#[test]
fn an_impl_handed_to_a_generic_function_for_a_bound_runs_as_its_summary_says() {
    let t = "type Tr = Leaf(Int) | Node(Array[Tr])\n";
    let eq = |helpers: &str, call: &str| format!("{t}{helpers}impl Eq[Tr] {{ total fn eq(a, b) {{ match (a, b) {{ (Leaf(x), Leaf(y)) => x == y, (Node(xs), Node(ys)) => {call}, _ => false }} }} }}\n");
    // The prelude's generic `eq` compares what it is given, here arrays of
    // parts: the impl runs on their elements.
    ok(&eq("", "eq(xs, ys)"));
    // A generic function's own `==`, in either order, or passed on at the
    // bound's own type to another.
    ok(&eq("total fn weird(a: t, b: t) -> Bool where Eq[t] { b == a }\n", "weird(xs, ys)"));
    ok(&eq("total fn inner(x: s, y: s) -> Bool where Eq[s] { x == y }\ntotal fn outer(a: t, b: t) -> Bool where Eq[t] { inner(a, b) }\n", "outer(xs, ys)"));
    // At the type itself, on parts.
    ok(&eq("total fn same(a: t, b: t) -> Bool where Eq[t] { a == b }\n", "all(xs, fn(x) { any(ys, fn(y) { same(x, y) }) })"));
    // `Ord` the same way.
    ok(&format!("{t}total fn order(a: t, b: t) -> Ordering where Ord[t] {{ cmp(a, b) }}\nimpl Eq[Tr] {{ total fn eq(a, b) {{ cmp(a, b) == Equal }} }}\nimpl Ord[Tr] {{ total fn cmp(a, b) {{ match (a, b) {{ (Leaf(x), Leaf(y)) => cmp(x, y), (Leaf(_), Node(_)) => Less, (Node(_), Leaf(_)) => Greater, (Node(xs), Node(ys)) => order(xs, ys) }} }} }}\n"));
    // A generic function handed by name, or through a name a `let` binds,
    // calls the impl as its bound summary says, on what it is called with.
    ok(&eq("", "len(xs) == len(ys) and all(zip_with(xs, ys, eq), fn(b) { b })"));
    ok(&eq("", "{ let same = eq\n len(xs) == len(ys) and all(zip_with(ys, xs, same), fn(b) { b }) }"));
    // A trait method handed by name at a type whose built-in instance
    // reaches the impl runs it on parts of what it is called with.
    ok("type Tr = Leaf(Int) | Node(Array[(String, Tr)])\nimpl Show[Tr] { fn show(t) { match t { Leaf(n) => show(n), Node(kids) => { let parts = map(kids, show)\n \"N{parts}\" } } } }\n");
}

#[test]
fn a_dot_call_or_a_pipe_calls_what_inference_chose_with_the_receiver_first() {
    let t = "type Tr = Leaf(Int) | Node(Array[Tr])\n";
    let show = |node: &str| format!("{t}impl Show[Tr] {{ fn show(t) {{ match t {{ Leaf(n) => show(n), Node(ks) => {node} }} }} }}\n");
    ok(&show("{ let p = ks.map(show); \"N{p}\" }"));
    ok(&show("{ let p = ks.map(fn(k) { show(k) }); \"N{p}\" }"));
    ok(&show("ks.fold(\"N\", fn(acc, k) { \"{acc} {show(k)}\" })"));
    ok(&show("{ let p = ks |> map(show); \"N{p}\" }"));
    ok(&format!("struct Nd {{ v: Int, kids: Array[Nd] }}\nimpl Show[Nd] {{ fn show(n) {{ let p = n.kids.map(show); \"{{n.v}}{{p}}\" }} }}\n"));
    ok("type N = Z | S(N)\nimpl Show[N] { fn show(n) { match n { Z => \"z\", S(k) => { let go: (N) -> String ! {} = show; k |> go() } } } }\n");
    // A callback handed to an impl method is called as its code says.
    ok("type N = Z | S(N)\ntrait Print[a] { total fn render(x: a, f: (N) -> String ! {}) -> String }\nimpl Print[N] { total fn render(x, f) { f(x) } }\nimpl Show[N] { fn show(n) { match n { Z => \"z\", S(k) => render(k, show) } } }\n");
    // On the whole value, each loops.
    rejects(&format!("{t}total fn size(t: Tr) -> Int {{ match t {{ Leaf(_) => 1, Node(ks) => t.size() }} }}\n"), "E_NOT_TOTAL");
    rejects(&format!("{t}total fn size(t: Tr) -> Int {{ match t {{ Leaf(_) => 1, Node(ks) => t |> size() }} }}\n"), "E_NOT_TOTAL");
    rejects(&show("{ let p = ks.map(fn(k) { show(t) }); \"N{p}\" }"), "E_DIVERGENCE");
    rejects("type N = Z | S(N)\ntrait Print[a] { total fn render(x: a, f: (N) -> String ! {}) -> String }\nimpl Print[N] { total fn render(x, f) { f(S(x)) } }\nimpl Show[N] { fn show(n) { match n { Z => \"z\", S(k) => render(k, show) } } }\n", "E_DIVERGENCE");
}

#[test]
fn a_callee_that_never_calls_what_it_is_handed_makes_no_call() {
    let n = "type N = Z | S(N)\n";
    ok(&format!("{n}total fn ignore(cb: (N) -> String ! {{}}) -> String {{ \"ok\" }}\nimpl Show[N] {{ fn show(n) {{ match n {{ Z => \"z\", S(k) => ignore(show) }} }} }}\n"));
    ok(&format!("{n}total fn f(n: N) -> Bool {{\n  let unused = fn() {{ f(n) }}\n  true\n}}\n"));
    ok(&format!("{n}impl Show[N] {{ fn show(n) {{ match n {{ Z => \"z\", S(k) => {{ let go: (N) -> String ! {{}} = show; let again = go; again(k) }} }} }} }}\n"));
    // A block that ends in it, or an ascription of it, is it.
    ok(&format!("{n}impl Show[N] {{ fn show(n) {{ match n {{ Z => \"z\", S(k) => {{ let go: (N) -> String ! {{}} = show; {{go}}(k) }} }} }} }}\n"));
    ok(&format!("{n}impl Show[N] {{ fn show(n) {{ match n {{ Z => \"z\", S(k) => (show : (N) -> String ! {{}})(k) }} }} }}\n"));
    rejects(&format!("{n}impl Show[N] {{ fn show(n) {{ match n {{ Z => \"z\", S(k) => {{ let go: (N) -> String ! {{}} = show; {{go}}(n) }} }} }} }}\n"), "E_DIVERGENCE");
    // Calling it on the whole value, or keeping it, still loops.
    rejects(&format!("{n}total fn call(cb: (N) -> String ! {{}}, n: N) -> String {{ cb(n) }}\nimpl Show[N] {{ fn show(n) {{ match n {{ Z => \"z\", S(k) => call(show, n) }} }} }}\n"), "E_DIVERGENCE");
    rejects(&format!("{n}total fn keep(cb: (N) -> String ! {{}}) -> Array[(N) -> String ! {{}}] {{ [cb] }}\nimpl Show[N] {{ fn show(n) {{ match n {{ Z => \"z\", S(k) => keep(show)[0](n) }} }} }}\n"), "E_DIVERGENCE");
}

#[test]
fn a_name_for_the_function_that_is_also_used_as_a_value_is_refused() {
    let n = "type N = Z | S(N)\n";
    let t = "type Tr = Leaf(Int) | Node(Array[Tr])\n";
    // Called through a pipe and returned from a block: the block hands it
    // out, and the call of what it returns loops.
    rejects(&format!("{n}total fn f(n: N) -> Bool {{\n  let g = f\n  match n {{ Z => true, S(k) => (k |> g()) == {{ g }}(n) }}\n}}\n"), "E_NOT_TOTAL");
    rejects(&format!("{n}impl Show[N] {{ fn show(n) {{ match n {{ Z => \"z\", S(k) => {{ let g: (N) -> String ! {{}} = show; (k |> g()) ++ {{ g }}(n) }} }} }} }}\n"), "E_DIVERGENCE");
    // Handed to `map` through a placeholder pipe and to a lambda that calls
    // it on the whole value.
    rejects(&format!("{t}total fn size(t: Tr) -> Int {{\n  match t {{\n    Leaf(_) => 1,\n    Node(ks) => {{\n      let g = size\n      let _ = ks |> map(_, g)\n      let again = fn(f: (Tr) -> Int ! {{}}) {{ f(t) }}\n      again(g)\n    }}\n  }}\n}}\n"), "E_NOT_TOTAL");
    // A callee that returns what it was handed has no summary, however it
    // also calls it.
    rejects(&format!("{t}total fn keep(xs: Array[Tr], f: (Tr) -> Int ! {{}}) -> Array[(Tr) -> Int ! {{}}] {{\n  let g = f\n  let a = xs |> map(_, g)\n  [g]\n}}\ntotal fn size(t: Tr) -> Int {{\n  match t {{\n    Leaf(_) => 1,\n    Node(ks) => {{\n      let fs = keep(ks, size)\n      if len(fs) > 0 {{ fs[0](t) }} else {{ 0 }}\n    }}\n  }}\n}}\n"), "E_NOT_TOTAL");
    // A callee that calls it from a block it hands out has none either,
    // whatever an unused lambda would do with it.
    rejects(&format!("{n}total fn run(n: N, cb: (N) -> Bool ! {{}}) -> Bool {{\n  let g = cb\n  let unused = fn() {{ n |> g() }}\n  {{ g }}(n)\n}}\ntotal fn f(n: N) -> Bool {{\n  match n {{ Z => true, S(k) => f(k) == run(n, f) }}\n}}\n"), "E_NOT_TOTAL");
    // A generic helper whose bound reaches the impl through a pipe and a
    // block calls it on both its arguments.
    rejects(&format!("{n}total fn both(x: t, y: t) -> String where Show[t] {{\n  let g = fn(v) {{ show(v) }}\n  (x |> g()) ++ {{g}}(y)\n}}\nimpl Show[N] {{ fn show(n) {{ match n {{ Z => \"z\", S(k) => both(k, n) }} }} }}\n"), "E_DIVERGENCE");
}

#[test]
fn a_local_generic_function_runs_the_impl_its_bound_is_given() {
    let n = "type N = Z | S(N)\n";
    let show = |local: &str, call: &str| format!("{n}impl Show[N] {{ fn show(n) {{\n  {local}\n  match n {{ Z => \"z\", S(k) => {call} }}\n}} }}\n");
    // Each calls `show` on the whole value it is given.
    rejects(&show("total fn render(x: a) -> String where Show[a] { show(x) }", "show(k) ++ render(n)"), "E_DIVERGENCE");
    rejects(&show("total fn render(x: a) -> String where Show[a] { show(x) }", "{ let ss = map([n], render); show(k) ++ show(ss) }"), "E_DIVERGENCE");
    rejects(&show("total fn render(x: a) -> String where Display[a] { \"{x}\" }", "show(k) ++ render(n)"), "E_DIVERGENCE");
    rejects(&format!("{n}impl Eq[N] {{ total fn eq(a, b) {{\n  total fn same(x: t) -> Bool where Eq[t] {{ x == x }}\n  match a {{ Z => true, S(k) => (k == k) and same(a) }}\n}} }}\n"), "E_DIVERGENCE");
}

#[test]
fn local_functions_that_never_reach_the_recursion_are_walked_once_per_argument() {
    // 4^5 calls of `a`, each with nothing to pass: walked once each.
    ok("type N = Z | S(N)\ntotal fn f(n: N) -> Bool {\n  let a = fn() { true }\n  let b = fn() { a() and a() and a() and a() }\n  let c = fn() { b() and b() and b() and b() }\n  let d = fn() { c() and c() and c() and c() }\n  let e = fn() { d() and d() and d() and d() }\n  let g = fn() { e() and e() and e() and e() }\n  match n { Z => true, S(k) => g() and g() and g() and g() and f(k) }\n}\n");
}

#[test]
fn a_generic_helper_that_calls_itself_has_no_bound_summary() {
    let c = rejects("type L[a] = Nil | Cons(a, L[a])\ntype Rose = Rose(Int, L[Rose])\ntotal fn leq(xs: L[t], ys: L[t]) -> Bool where Eq[t] {\n  match (xs, ys) { (Nil, Nil) => true, (Cons(x, xt), Cons(y, yt)) => x == y and leq(xt, yt), _ => false }\n}\nimpl Eq[Rose] { fn eq(a, b) { match (a, b) { (Rose(n, ks), Rose(m, js)) => n == m and leq(ks, js) } } }\n", "E_DIVERGENCE");
    assert!(c.render().contains("which passes that bound on to itself when it calls itself"), "{}", c.render());
}

#[test]
fn a_bound_hand_over_is_refused_where_the_callee_can_call_the_impl_on_what_is_not_a_part() {
    let t = "type Tr = Leaf(Int) | Node(Array[Tr])\n";
    let n = "type N = Z | S(N)\n";
    let eq = |helpers: &str, call: &str| format!("{t}{helpers}impl Eq[Tr] {{ total fn eq(a, b) {{ match (a, b) {{ (Leaf(x), Leaf(y)) => x == y, (Node(_), Node(_)) => {call}, _ => false }} }} }}\n");
    // The callee compares the whole values it was given.
    let c = rejects(&format!("{n}total fn both(a: t, b: t) -> Bool where Eq[t] {{ a == a and b == b }}\nimpl Eq[N] {{ total fn eq(a, b) {{ match a {{ Z => true, S(k) => both(k, a) }} }} }}\n"), "E_DIVERGENCE");
    assert!(c.render().contains("`Eq[N].eq` is handed to `both` here through the `Eq` bound of `both`, and `both` calls it on something I can't show is structurally smaller"), "{}", c.render());
    rejects(&eq("total fn inner(x: s, y: s) -> Bool where Eq[s] { x == y }\ntotal fn outer(a: t, b: t) -> Bool where Eq[t] { inner(a, b) }\n", "outer(a, b)"), "E_DIVERGENCE");
    // It uses the bound on values it builds, through a supertrait, a
    // default method or another trait, or passes it on built into another
    // dictionary: not followed.
    let c = rejects(&eq("total fn weird(a: t, b: t) -> Bool where Eq[t] { [a] == [b] }\n", "weird(a, b)"), "E_DIVERGENCE");
    assert!(c.render().contains("through the `Eq` bound of `weird`, which uses that bound otherwise than by calling its method directly on values of the bound's own type"), "{}", c.render());
    rejects(&eq("total fn inner(x: s, y: s) -> Bool where Eq[s] { x == y }\ntotal fn outer(a: t, b: t) -> Bool where Eq[t] { inner([a], [b]) }\n", "outer(a, b)"), "E_DIVERGENCE");
    rejects(&eq("total fn mk(a: t) -> (t) -> Bool ! {} where Eq[t] { fn(x) { x == a } }\n", "{ let g = mk(a)\n g(b) }"), "E_DIVERGENCE");
    rejects(&format!("{t}trait Sz[a] {{ total fn sz(x: a) -> Int\n total fn sz2(x: a) -> Int {{ sz(x) + 1 }} }}\ntotal fn via(x: t) -> Int where Sz[t] {{ sz2(x) }}\nimpl Sz[Tr] {{ total fn sz(t) {{ match t {{ Leaf(_) => 1, Node(_) => via(t) }} }} }}\n"), "E_DIVERGENCE");
    rejects(&format!("{n}total fn use_both(x: t, y: t) -> String where Show[t], Display[t] {{ let small = show(x)\n \"{{small}} {{y}}\" }}\nimpl Show[N] {{ fn show(n) {{ match n {{ Z => \"z\", S(k) => use_both(k, n) }} }} }}\n"), "E_DIVERGENCE");
    // A use on parts of the bound's type runs whichever impl is selected
    // for those parts at the caller's types: here a hand-written
    // `Eq[Wrap[Tr]]` that compares values built around them.
    let w = "struct Wrap[a] { v: a }\ntype Tr = Leaf(Int) | Node(Array[Wrap[Tr]])\nimpl Eq[Wrap[Tr]] { total fn eq(x, y) { Node([x]) == Node([y]) } }\n";
    rejects(&format!("{w}total fn g(xs: Array[Wrap[t]], ys: Array[Wrap[t]]) -> Bool where Eq[t] {{ xs == ys }}\nimpl Eq[Tr] {{ total fn eq(a, b) {{ match (a, b) {{ (Leaf(p), Leaf(q)) => p == q, (Node(xs), Node(ys)) => g(xs, ys), _ => false }} }} }}\n"), "E_DIVERGENCE");
    rejects(&format!("{w}impl Eq[Tr] {{ total fn eq(a, b) {{ match (a, b) {{ (Leaf(p), Leaf(q)) => p == q, (Node(xs), Node(ys)) => xs == ys, _ => false }} }} }}\n"), "E_DIVERGENCE");
    // A generic function handed by name and called on the whole values.
    let c = rejects(&eq("", "all(zip_with([a], [b], eq), fn(x) { x })"), "E_DIVERGENCE");
    assert!(c.render().contains("is handed to `eq` here through the `Eq` bound of `eq`, and `eq` calls it on something I can't show is structurally smaller"), "{}", c.render());
    // A derived instance handed to a function that calls it on the whole
    // value, or keeps it.
    rejects(&format!("{t}impl Show[Tr] {{ fn show(t) {{ match t {{ Leaf(n) => show(n), Node(_) => {{ let parts = map([(\"a\", t)], show)\n \"N{{parts}}\" }} }} }} }}\n"), "E_DIVERGENCE");
    let c = rejects("type Tr = Leaf(Int) | Node(Array[(String, Tr)])\ntotal fn keep(f: ((String, Tr)) -> String) -> ((String, Tr)) -> String { f }\nimpl Show[Tr] { fn show(t) { match t { Leaf(n) => show(n), Node(kids) => { let g = keep(show)\n let parts = map(kids, g)\n \"N{parts}\" } } } }\n", "E_DIVERGENCE");
    assert!(c.render().contains("is handed to `keep` here, which may keep it or pass it on"), "{}", c.render());
    // A call through the bound is not a direct call: no measure covers it.
    let c = rejects(&format!("{n}fn depth(n: N) -> Int {{ match n {{ Z => 0, S(k) => 1 + depth(k) }} }}\ntotal fn same(a: t, b: t) -> Bool where Eq[t] {{ a == b }}\nimpl Eq[N] {{ fn eq(a, b) decreases depth(a) {{ match (a, b) {{ (Z, Z) => true, (S(x), S(y)) => same(x, y), _ => false }} }} }}\n"), "E_DIVERGENCE");
    assert!(c.render().contains("is handed to `same` here through the `Eq` bound of `same`, which calls it where its `decreases` measure is not checked"), "{}", c.render());
}

#[test]
fn a_field_read_from_a_part_is_a_strict_part() {
    let t = "struct T { v: Int, kids: Array[T] }\n";
    ok(&format!("{t}impl Eq[T] {{ total fn eq(a, b) {{ a.v == b.v and a.kids == b.kids }} }}\n"));
    ok(&format!("{t}impl Show[T] {{ total fn show(t) {{ \"T({{t.v}}, {{t.kids}})\" }} }}\n"));
    ok(&format!("{t}impl Eq[T] {{ total fn eq(a, b) {{ let xs = a.kids; let ys = b.kids; a.v == b.v and xs == ys }} }}\n"));
    ok(&format!("{t}total fn size(t: T) -> Int {{ var n = 1; for k in t.kids {{ n = n + size(k) }}; n }}\n"));
    ok(&format!("{t}total fn first(t: T) -> Int {{ if len(t.kids) > 0 {{ first(t.kids[0]) }} else {{ t.v }} }}\n"));
    ok("struct Nd { v: Int, next: Option[Nd] }\ntotal fn depth(n: Nd) -> Int { match n.next { None => 1, Some(m) => 1 + depth(m) } }\n");
    ok("type R = R({ v: Int, next: Option[R] })\ntotal fn depth(r: R) -> Int { match r { R(x) => match x.next { None => 1, Some(m) => 1 + depth(m) } } }\n");
    ok("type P = P((Int, Option[P]))\ntotal fn depth(p: P) -> Int { match p { P(x) => match x.1 { None => 1, Some(m) => 1 + depth(m) } } }\n");
    // A field of a value that is not a part of a parameter is not one.
    rejects(&format!("{t}impl Eq[T] {{ total fn eq(a, b) {{ T {{ v: 0, kids: [a] }}.kids == T {{ v: 0, kids: [b] }}.kids }} }}\n"), "E_DIVERGENCE");
    rejects(&format!("{t}total fn size(t: T) -> Int {{ var u = t; u = T {{ v: 0, kids: [t] }}; var n = 1; for k in u.kids {{ n = n + size(k) }}; n }}\n"), "E_NOT_TOTAL");
    rejects(&format!("{t}fn grow(t: T) -> T {{ T {{ v: 0, kids: [t] }} }}\ntotal fn size(t: T) -> Int {{ var n = 1; for k in t.grow().kids {{ n = n + size(k) }}; n }}\n"), "E_NOT_TOTAL");
}

#[test]
fn recursion_ends_when_every_run_of_calls_shrinks_some_argument() {
    let l = "type L = Nil | Cons(Int, L)\n";
    let n = "type N = Z | S(N)\n";
    // `merge(xs, b)` shrinks `a`, `merge(a, ys)` shrinks `b`: neither shrinks
    // at every call, but every run of calls shrinks one of them.
    ok(&format!("{l}total fn merge(a: L, b: L) -> L {{ match (a, b) {{ (Nil, _) => b, (_, Nil) => a, (Cons(x, xs), Cons(y, ys)) => if x <= y {{ Cons(x, merge(xs, b)) }} else {{ Cons(y, merge(a, ys)) }} }} }}\n"));
    ok(&format!("{n}total fn ack(m: N, n: N) -> N {{ match (m, n) {{ (Z, _) => S(n), (S(m1), Z) => ack(m1, S(Z)), (S(m1), S(n1)) => ack(m1, ack(m, n1)) }} }}\n"));
    ok(&format!("{l}total fn interleave(a: L, b: L) -> L {{ match a {{ Nil => b, Cons(x, xs) => Cons(x, interleave(b, xs)) }} }}\n"));
    ok(&format!("{n}total fn f(a: N, b: N, c: N) -> Int {{ match a {{ Z => 0, S(a1) => f(b, c, a1) }} }}\n"));
    ok(&format!("{n}total fn f(a: N, b: N) -> Int {{ match a {{ Z => 0, S(a1) => g(b, a1) }} }}\ntotal fn g(a: N, b: N) -> Int {{ match b {{ Z => 0, S(_) => f(b, a) }} }}\n"));
    // Their twins, where some run of calls shrinks nothing.
    let c = rejects(&format!("{n}total fn f(a: N, b: N) -> Int {{ match a {{ Z => 0, S(_) => f(b, a) }} }}\n"), "E_NOT_TOTAL");
    assert!(c.render().contains("`f` calls itself here, but I can't see an argument that gets structurally smaller"), "{}", c.render());
    rejects(&format!("{n}total fn f(a: N, b: N, c: N) -> Int {{ match a {{ Z => 0, S(_) => f(b, c, a) }} }}\n"), "E_NOT_TOTAL");
    rejects(&format!("{l}total fn merge(a: L, b: L) -> L {{ match (a, b) {{ (Nil, _) => b, (_, Nil) => a, (Cons(x, xs), Cons(y, ys)) => if x <= y {{ Cons(x, merge(xs, b)) }} else {{ Cons(y, merge(a, b)) }} }} }}\n"), "E_NOT_TOTAL");
    rejects(&format!("{n}total fn ack(m: N, n: N) -> N {{ match (m, n) {{ (Z, _) => S(n), (S(m1), Z) => ack(m, S(Z)), (S(m1), S(n1)) => ack(m1, ack(m, n1)) }} }}\n"), "E_NOT_TOTAL");
    let c = rejects(&format!("{n}total fn f(a: N) -> Int {{ match a {{ Z => 0, S(m) => g(m) }} }}\ntotal fn g(a: N) -> Int {{ h(S(S(a))) }}\ntotal fn h(a: N) -> Int {{ f(a) }}\n"), "E_NOT_TOTAL");
    assert!(c.render().contains("`f` calls `g` here, `g` calls `h`, and `h` calls `f` back, with no argument structurally smaller around that cycle"), "{}", c.render());
    // Numbers are not sizes.
    rejects("total fn f(n: Int) -> Int { if n <= 0 { 0 } else { f(n - 1) } }\n", "E_NOT_TOTAL");
}

#[test]
fn a_group_whose_calls_combine_past_the_cap_is_refused_as_too_large() {
    // A swap and a rotation of eight parameters combine into all 40,320
    // orders of them, which the check follows: the swap twice gives `f`
    // back what it was given, so it is refused as never smaller.
    let c = rejects("type N = Z | S(N)\ntotal fn f(a: N, b: N, c: N, d: N, e: N, g: N, h: N, i: N) -> Int { match a { Z => 0, S(_) => f(b, a, c, d, e, g, h, i) + f(b, c, d, e, g, h, i, a) } }\n", "E_NOT_TOTAL");
    assert!(c.render().contains("I can't see an argument that gets structurally smaller"), "{}", c.render());
    // A ring of functions of one parameter relates each member's parameter
    // to each one's: a thousand are followed, and one more is too many.
    let ring = |n: usize| "type N = Z | S(N)\n".to_string() + &(0..n).map(|i| format!("total fn f{i}(a: N) -> Int {{ match a {{ Z => 0, S(k) => f{}(k) }} }}\n", (i + 1) % n)).collect::<String>();
    ok(&ring(1000));
    let c = rejects(&ring(1001), "E_NOT_TOTAL");
    let shown = c.render();
    assert!(shown.contains("more combinations of its calls than I can follow (over 10,000 distinct ways its arguments can relate, which relate over 1,000,000 parameters in all)"), "{shown}");
    // Each takes one argument, so passing arguments in fewer orders is no
    // advice for them.
    assert!(shown.contains("split the functions that call each other into smaller groups") && !shown.contains("fewer different orders"), "{shown}");
}

#[test]
fn an_impl_of_a_total_trait_method_is_told_what_it_can_change() {
    let t = "type Tr = Leaf(Int) | Node(Array[Tr])\n";
    // Through a generic function that uses the bound on values built from
    // its parameters: call the method on the parts here.
    let c = rejects(&format!("{t}total fn same(x: a, y: a) -> Bool where Eq[a] {{ [x] == [y] }}\nimpl Eq[Tr] {{ total fn eq(a, b) {{ match (a, b) {{ (Leaf(x), Leaf(y)) => x == y, (Node(xs), Node(ys)) => same(xs, ys), _ => false }} }} }}\n"), "E_DIVERGENCE");
    let shown = c.render();
    assert!(shown.contains("call `eq` on the parts here yourself rather than passing them to `same`") && shown.contains("`Eq` declares `eq` total") && !shown.contains("add a `decreases` clause"), "{shown}");
    // Through a bound reached from a supertrait, which is followed: `same`
    // compares the values it was given, not parts of them.
    let c = rejects(&format!("{t}trait Big[a]: Eq[a] {{ total fn big(x: a) -> Bool }}\nimpl Big[Tr] {{ total fn big(x) {{ true }} }}\ntotal fn same(x: a, y: a) -> Bool where Big[a] {{ x == y }}\nimpl Eq[Tr] {{ total fn eq(a, b) {{ match (a, b) {{ (Leaf(x), Leaf(y)) => x == y, (Node(_), Node(_)) => same(a, b), _ => false }} }} }}\n"), "E_DIVERGENCE");
    let shown = c.render();
    assert!(shown.contains("through the `Big` bound of `same`, and `same` calls it on something I can't show is structurally smaller") && shown.contains("`Eq` declares `eq` total"), "{shown}");
    ok(&format!("{t}impl Eq[Tr] {{ total fn eq(a, b) {{ match (a, b) {{ (Leaf(x), Leaf(y)) => x == y, (Node(xs), Node(ys)) => xs == ys, _ => false }} }} }}\n"));
    // On values built around the arguments: call it on their parts.
    let c = rejects(&format!("{t}impl Eq[Tr] {{ fn eq(a, b) {{ [a] == [b] }} }}\n"), "E_DIVERGENCE");
    let shown = c.render();
    assert!(shown.contains("call it on parts of its arguments") && !shown.contains("drop `total`"), "{shown}");
}

#[test]
fn a_whole_dictionary_runs_only_what_its_receiver_calls() {
    // `price` passes a `Sellable[P]`, whose supertrait is `Priced`, to code
    // that calls `active` (ok) or reaches `price` (a real cycle).
    let p = "trait Priced[a] { total fn price(x: a) -> Int }\nstruct P { cents: Int, on: Bool }\nstruct Box[a] { item: a }\n\
impl Priced[Box[a]] where Priced[a] { total fn price(b) { price(b.item) } }\n";
    let sellable = "trait Sellable[a]: Priced[a] { total fn active(x: a) -> Bool }\nimpl Sellable[P] { total fn active(x) { x.on } }\n";
    let price = |cond: &str| format!("impl Priced[P] {{ total fn price(x) {{ if {cond} {{ x.cents }} else {{ 0 }} }} }}\n");
    let uses = |body: &str| format!("total fn available(x: a) -> Bool where Sellable[a] {{ {body} }}\n");
    let outer = "total fn outer(x: a) -> Bool where Sellable[a] { available(x) }\n";
    let check = "total fn check(f: total (P) -> Bool, x: P) -> Bool { f(x) }\n";
    let blanket = |body: &str| format!("impl Sellable[Box[a]] where Sellable[a] {{ total fn active(b) {{ {body} }} }}\n");
    for (unused, used) in [
        (uses("active(x)") + &price("available(x)"), uses("price(x) > 0") + &price("available(x)")),
        (uses("active(x)") + outer + &price("outer(x)"), uses("price(x) > 0") + outer + &price("outer(x)")),
        (uses("active(x)") + check + &price("check(available, x)"), uses("price(x) > 0") + check + &price("check(available, x)")),
        (uses("active(x)") + &blanket("active(b.item)") + &price("available(Box { item: x })"), uses("active(x)") + &blanket("price(b.item) > 0") + &price("available(Box { item: x })")),
        (blanket("active(b.item)") + &price("active(Box { item: x })"), blanket("price(b.item) > 0") + &price("active(Box { item: x })")),
        (uses("active(x)") + "total fn go(x: a) -> Bool where Sellable[a] { total fn local(y) { active(y) }; local(x) }\n" + &price("go(x)"), uses("active(x)") + "total fn go(x: a) -> Bool where Sellable[a] { total fn local(y) { price(y) > 0 }; local(x) }\n" + &price("go(x)")),
    ] {
        ok(&format!("{p}{sellable}{unused}"));
        rejects(&format!("{p}{sellable}{used}"), "E_DIVERGENCE");
    }
    // A local `fn` runs only if `go`'s own code reaches it: by a call, as a
    // value, or through a local `fn` that is reached.
    let go = |locals: &str, body: &str| format!("total fn go(x: a) -> Bool where Sellable[a] {{\n  total fn cyc(y: a) -> Bool {{ price(y) > 0 }}\n{locals}  {body}\n}}\n{}", price("go(x)"));
    let ap = "total fn ap(f: total (a) -> Bool, y: a) -> Bool { f(y) }\n";
    for (unused, used) in [
        (go("", "active(x)"), go("", "cyc(x)")),
        (go("  total fn via(y: a) -> Bool { cyc(y) }\n", "active(x)"), go("  total fn via(y: a) -> Bool { cyc(y) }\n", "via(x)")),
        (go("  total fn out(y: a) -> Bool { total fn deep(z: a) -> Bool { price(z) > 0 }; active(y) }\n", "out(x)"), go("  total fn out(y: a) -> Bool { total fn deep(z: a) -> Bool { price(z) > 0 }; deep(y) }\n", "out(x)")),
        (go("", "active(x)") + ap, go("", "ap(cyc, x)") + ap),
    ] {
        ok(&format!("{p}{sellable}{unused}"));
        rejects(&format!("{p}{sellable}{used}"), "E_DIVERGENCE");
    }
    // ... and of a lambda a `let` binds to one name. Naming it is reaching
    // it; a `var` or a tuple of lambdas is the enclosing code's.
    let lam = |locals: &str, body: &str| format!("total fn go(x: a) -> Bool where Sellable[a] {{\n  let cyc = fn(y: a) {{ price(y) > 0 }}\n{locals}  {body}\n}}\n{}", price("go(x)"));
    let via = "  let via = fn(y: a) { cyc(y) }\n";
    for (unused, used) in [
        (lam("", "active(x)"), lam("", "cyc(x)")),
        (lam(via, "active(x)"), lam(via, "via(x)")),
        (lam("", "active(x)") + ap, lam("", "ap(cyc, x)") + ap),
        (lam("", "active(x)"), lam("  let g = cyc\n", "active(x)")),
        (lam("", "active(x)"), go("  var cyc2 = fn(y: a) { price(y) > 0 }\n", "active(x)")),
        (lam("", "active(x)"), go("  let (c1, c2) = (fn(y: a) { price(y) > 0 }, fn(y: a) { true })\n", "active(x)")),
    ] {
        ok(&format!("{p}{sellable}{unused}"));
        rejects(&format!("{p}{sellable}{used}"), "E_DIVERGENCE");
    }
    // ... and in a trait's default method that an impl inherits.
    let inherited = |body: &str| format!("trait Sellable[a]: Priced[a] {{\n  total fn active(x: a) -> Bool\n  total fn go(x: a) -> Bool {{\n    total fn cyc(y: a) -> Bool {{ price(y) > 0 }}\n    {body}\n  }}\n}}\nimpl Sellable[P] {{ total fn active(x) {{ x.on }} }}\n{}", price("go(x)"));
    ok(&format!("{p}{}", inherited("active(x)")));
    rejects(&format!("{p}{}", inherited("cyc(x)")), "E_DIVERGENCE");
    // A need is on one bound: `price` on the `Priced[b]` of a `Limit` is not
    // run of the `Priced` that `Sellable[a]` gives `P`.
    let limit = "struct L { n: Int }\nimpl Priced[L] { total fn price(x) { x.n } }\n";
    let two = |bounds: &str, body: &str| format!("total fn two(x: a, s: b) -> Bool where {bounds} {{ {body} }}\n");
    let swapped = "total fn outer(s: b, x: a) -> Bool where Sellable[a], Priced[b] { two(x, s) }\n";
    for (unused, used) in [
        (two("Sellable[a], Priced[b]", "price(s) > 0 and active(x)") + &price("two(x, L { n: 1 })"), two("Sellable[a], Priced[b]", "price(x) > 0 and active(x)") + &price("two(x, L { n: 1 })")),
        (two("Priced[a], Priced[b]", "price(s) > 0") + &price("two(x, L { n: 1 })"), two("Priced[a], Priced[b]", "price(x) > 0") + &price("two(x, L { n: 1 })")),
        (two("Priced[a], Priced[b]", "price(x) > 0") + &price("two(L { n: 1 }, x)"), two("Priced[a], Priced[b]", "price(s) > 0") + &price("two(L { n: 1 }, x)")),
        (two("Sellable[a], Priced[a]", "active(x)") + &price("two(x, L { n: 1 })"), two("Sellable[a], Priced[a]", "price(x) > 0") + &price("two(x, L { n: 1 })")),
        (two("Sellable[a], Priced[b]", "price(s) > 0") + swapped + &price("outer(L { n: 1 }, x)"), two("Sellable[a], Priced[b]", "price(x) > 0") + swapped + &price("outer(L { n: 1 }, x)")),
        (two("Sellable[a], Priced[b]", "price(s) > 0") + &price("two(x, Box { item: L { n: 1 } })"), two("Sellable[a], Priced[b]", "price(s) > 0") + &price("two(x, Box { item: x })")),
    ] {
        ok(&format!("{p}{sellable}{limit}{unused}"));
        rejects(&format!("{p}{sellable}{limit}{used}"), "E_DIVERGENCE");
    }
    // A second supertrait, and a default method, that `active` doesn't run.
    let named = "trait Named[a] { total fn name(x: a) -> Int }\nimpl Named[P] { total fn name(x) { 1 } }\n";
    ok(&format!("{p}{named}trait Sellable[a]: Named[a], Priced[a] {{ total fn active(x: a) -> Bool }}\nimpl Sellable[P] {{ total fn active(x) {{ x.on }} }}\n{}{}", uses("active(x) and name(x) > 0"), price("available(x)")));
    let with_default = |active: &str| format!("trait Sellable[a]: Priced[a] {{\n  total fn active(x: a) -> Bool {{ {active} }}\n  total fn worth(x: a) -> Int {{ price(x) * 2 }}\n}}\nimpl Sellable[P] {{}}\n{}{}", uses("active(x)"), price("available(x)"));
    ok(&format!("{p}{}", with_default("true")));
    rejects(&format!("{p}{}", with_default("worth(x) > 0")), "E_DIVERGENCE");
    // ... and of a bound beside it.
    let beside = |active: &str| format!("trait Sellable[a]: Priced[a] {{\n  total fn active(x: a) -> Bool {{ {active} }}\n}}\nimpl Sellable[P] {{}}\n{limit}{}{}", two("Sellable[a], Priced[b]", "active(x) and price(s) > 0"), price("two(x, L { n: 1 })"));
    ok(&format!("{p}{}", beside("true")));
    rejects(&format!("{p}{}", beside("price(x) > 0")), "E_DIVERGENCE");
}

#[test]
fn open_dir_cannot_be_used_as_a_value() {
    rejects(
        "fn main() -> Int { ({ fs::open_read_dir })(\".\", fn(_) { 1 }) }\n",
        "E_DIR_CAP_VALUE",
    );
    rejects(
        "fn main() -> Int { ({ fs::open_write_dir })(\".\", fn(_) { 1 }) }\n",
        "E_DIR_CAP_VALUE",
    );
    rejects(
        "fn main() { let _ = fs::open_read_dir; () }\n",
        "E_DIR_CAP_VALUE",
    );
    rejects(
        "fn main() { let _ = fs::open_write_dir; () }\n",
        "E_DIR_CAP_VALUE",
    );
    rejects(
        "fn main() -> Int ! {ReadFS, Throw[IoError]} { with _ <- ({ fs::open_read_dir })(\".\"); 1 }\n",
        "E_DIR_CAP_VALUE",
    );
}

#[test]
fn finally_refuses_multi_shot_through_unannotated_mutual_recursion() {
    // 1. Annotated `search` calling unannotated same-SCC `explore` inside `finally`.
    rejects(
        "effect Amb { multi flip() -> Bool }\n\
fn search(depth: Int) -> Int ! {Amb, Console} {\n\
  handle {\n\
    if depth <= 0 { 0 } else { explore(depth - 1) }\n\
  } {\n\
    finally => println(\"close depth={depth}\"),\n\
  }\n\
}\n\
fn explore(n: Int) {\n\
  if flip() { search(n) } else { println(\"ran after close!\"); 1 }\n\
}\n",
        "E_NOT_ONESHOT",
    );

    // 2. Both mutually recursive functions unannotated.
    rejects(
        "effect Amb { multi flip() -> Bool }\n\
fn search(depth: Int) {\n\
  handle {\n\
    if depth <= 0 { 0 } else { explore(depth - 1) }\n\
  } {\n\
    finally => println(\"close\"),\n\
  }\n\
}\n\
fn explore(n: Int) {\n\
  if flip() { search(n) } else { 1 }\n\
}\n",
        "E_NOT_ONESHOT",
    );

    // 3. Valid control: mutually recursive unannotated functions performing only OneShot effects.
    ok("fn search(depth: Int) {\n\
  handle {\n\
    if depth <= 0 { 0 } else { explore(depth - 1) }\n\
  } {\n\
    finally => println(\"close\"),\n\
  }\n\
}\n\
fn explore(n: Int) {\n\
  println(\"step {n}\")\n\
  search(n)\n\
}\n");

    // 4. Valid control: calling a polymorphic std op (`println`) inside `finally` under `Amb`.
    ok("effect Amb { multi flip() -> Bool }\n\
fn ok_fin() -> Int ! {Amb, Console} {\n\
  let x = if flip() { 1 } else { 2 }\n\
  handle {\n\
    println(show(x))\n\
    x\n\
  } {\n\
    finally => println(\"done\"),\n\
  }\n\
}\n");
}

#[test]
fn local_fn_contracts_count_as_captures() {
    // 1. Referencing `resume` in a local `fn` `requires` must fail `E_NOT_SEND`.
    rejects(
        "effect P { ctl p() -> Int }\n\
fn run() -> Int {\n\
  handle { p() } {\n\
    p() => {\n\
      fn worker(x: Int) -> Int requires { let _ = resume; x > 0 } { x }\n\
      let xs = par_map([1, 2], worker)\n\
      resume(xs[0])\n\
    }\n\
  }\n\
}\n",
        "E_NOT_SEND",
    );

    // 2. Referencing a non-thread-safe capability `h` in a local `fn` `requires` must fail `E_NOT_SEND`.
    rejects(
        "cap effect C { ping() -> Int }\n\
fn run() -> Array[Int] {\n\
  handle {\n\
    fn worker(x: Int) -> Int requires { let _ = h; x > 0 } { x }\n\
    par_map([1, 2], worker)\n\
  } as h { ping() => resume(1) }\n\
}\n",
        "E_NOT_SEND",
    );

    // 3. Call-like op clause with local `fn` referencing `resume` in `requires` must fail `E_NOT_TAIL_RESUMPTIVE`.
    rejects(
        "effect P { p() -> Int }\n\
fn run() -> Int {\n\
  handle { p() } {\n\
    p() => {\n\
      fn helper(x: Int) -> Int requires { let _ = resume; x > 0 } { x }\n\
      resume(helper(1))\n\
    }\n\
  }\n\
}\n",
        "E_NOT_TAIL_RESUMPTIVE",
    );
}

#[test]
fn contracts_and_asserts_cannot_mutate_outer_vars_or_resume() {
    // 1. Plain assignment to outer `var` in `requires`.
    rejects(
        "fn make_validator() -> ((Int) -> Int) {\n\
  var checked = false\n\
  fn validate(n: Int) -> Int requires { checked = true; n >= 0 } { n }\n\
  validate\n\
}\n",
        "E_IMPURE_CONTRACT",
    );

    // 2. Compound assignment `+=` to outer `var` in `requires`.
    rejects(
        "fn f() -> Int {\n\
  var checks = 0\n\
  fn g(n: Int) -> Int requires { checks += 1; n >= 0 } { n }\n\
  g(1)\n\
}\n",
        "E_IMPURE_CONTRACT",
    );

    // 3. Outer `var` mutation in `assert`.
    rejects(
        "fn f() -> Int {\n\
  var checks = 0\n\
  assert { checks += 1; checks > 0 }\n\
  checks\n\
}\n",
        "E_IMPURE_CONTRACT",
    );

    // 4. Calling outer `resume` inside `requires` and `assert` (direct and piped).
    rejects(
        "effect Ask { ctl ask() -> Int }\n\
fn f() -> Int {\n\
  handle { ask() } {\n\
    ask() => {\n\
      fn g(x: Int) -> Int requires { let _ = resume(1); x > 0 } { x }\n\
      g(1)\n\
    }\n\
  }\n\
}\n",
        "E_IMPURE_CONTRACT",
    );
    rejects(
        "effect Ask { ctl ask() -> Int }\n\
fn f() -> Int {\n\
  handle { ask() } {\n\
    ask() => { assert { let _ = resume(1); true }; 0 }\n\
  }\n\
}\n",
        "E_IMPURE_CONTRACT",
    );
    rejects(
        "effect Ask { ctl ask() -> Int }\n\
fn f() -> Int {\n\
  handle { ask() } {\n\
    ask() => { assert { let _ = 1 |> resume; true }; 0 }\n\
  }\n\
}\n",
        "E_IMPURE_CONTRACT",
    );

    // 5. Valid controls: reading an outer `var` in `assert`, mutating a local `var`
    //    declared inside `assert`, and a self-contained pure `handle` inside `assert`.
    ok("effect Ask { ask() -> Int }\n\
fn good() -> Int {\n\
  var x = 1\n\
  assert(x == 1)\n\
  assert { var s = 0; s += 1; s == 1 }\n\
  assert { handle { ask() } { ask() => resume(1) } == 1 }\n\
  x\n\
}\n");
}

#[test]
fn implicit_to_error_conversion_counts_for_termination() {
    // 1. Non-total ToError impl used via implicit Throw[Error] conversion in total fn.
    rejects(
        "struct E {}\n\
impl ToError[E] { fn to_error(x) { to_error(x) } }\n\
total fn main() ! Throw[Error] { throw(E {}) }\n",
        "E_DIVERGENCE",
    );

    // 2. Mutually recursive total fn <-> ToError::to_error via implicit throw conversion.
    rejects(
        "struct E {}\n\
impl ToError[E] { total fn to_error(x) { handle { f() } { throw(e) => e } } }\n\
total fn f() -> Error ! Throw[Error] { throw(E {}) }\n\
total fn main() { let _ = handle { f() } { throw(e) => e }; () }\n",
        "E_DIVERGENCE",
    );

    // 3. `?` operator variant with diverging ToError impl.
    rejects(
        "struct MyErr { msg: String }\n\
fn spin(x: Int) -> Int { spin(x) }\n\
impl ToError[MyErr] { fn to_error(e) { let _ = spin(0); error::new(e.msg) } }\n\
total fn load(r: Result[Int, MyErr]) -> Int ! Throw[Error] { r? }\n",
        "E_DIVERGENCE",
    );

    // 4. Valid controls: total ToError impl (without needing `total` keyword on impl method)
    //    and built-in String / IoError conversions in `total fn`.
    ok("struct Bad { msg: String }\n\
impl ToError[Bad] { fn to_error(b) { error::new(b.msg) } }\n\
total fn load_bad(r: Result[Int, Bad]) -> Int ! Throw[Error] { r? }\n\
total fn load_str(r: Result[Int, String]) -> Int ! Throw[Error] { r? }\n\
total fn load_io(r: Result[Int, IoError]) -> Int ! Throw[Error] { r? }\n");
}

#[test]
fn a_directory_escapes_only_through_types() {
    // `fs::open_read_dir` / `open_write_dir` escape via outer var, closure, handler.
    // 7. Escaping `d` into outer `var saved = None`.
    rejects(
        "fn f() -> Unit ! {ReadFS, Throw[IoError]} {\n\
  var saved = None\n\
  fs::open_read_dir(\".\", fn(d) { saved = Some(d); () })\n\
}\n",
        "E_SKOLEM_ESCAPE",
    );
    // 8. `with d <- fs::open_read_dir(".")` escaping into outer `var`.
    rejects(
        "fn f() -> Unit ! {ReadFS, Throw[IoError]} {\n\
  var saved = None\n\
  with d <- fs::open_read_dir(\".\")\n\
  saved = Some(d)\n\
}\n",
        "E_SKOLEM_ESCAPE",
    );
    rejects(
        "effect Stash[a] { ctl stash(x: a) -> Unit }\n\
fn f() -> Unit ! {ReadFS, Throw[IoError]} {\n\
  let _ = handle {\n\
    fs::open_read_dir(\".\", fn(d) { stash(d); () })\n\
  } { stash(_) => () }\n\
}\n",
        "E_SKOLEM_ESCAPE",
    );

    // 11. Valid controls: cap op returning an ADT (Result/Option), stashing a non-capturing
    //     closure, `with h.run_in(); h.get()`, and normal `fs::open_read_dir` usage.
    ok("cap effect V {\n\
  ctl stash(f: () -> Int) -> Unit\n\
  ctl run_in(k: () -> Int) -> Int\n\
  get() -> Option[Int]\n\
}\n\
fn good_cap() -> (Option[Int], () -> Int, Int) {\n\
  let a = handle { h.get() } as h { stash(_) => resume(()), run_in(k) => resume(k()), get() => resume(Some(1)) }\n\
  let b = handle { h.stash(fn() { 1 }); fn() { 0 } } as h { stash(f) => f, run_in(k) => resume(k()), get() => resume(None) }\n\
  let c = handle { with h.run_in(); let _ = h; 42 } as h { stash(_) => resume(()), run_in(k) => resume(k()), get() => resume(Some(42)) }\n\
  (a, b, c)\n\
}\n\
fn good_dir() -> Result[String, IoError] ! {ReadFS, Throw[IoError]} {\n\
  with d <- fs::open_read_dir(\".\")\n\
  d.read_at(\"a.txt\")\n\
}\n");
}

#[test]
fn task_group_requires_send_results() {
    // 1. Direct `async_spawn` returning a non-Send closure.
    rejects(
        "effect NonTS { ping() -> Int }\n\
fn f() -> Int {\n\
  let d = 0\n\
  let (r, _) = task::group(fn() {\n\
    let t = async_spawn(fn() { let g: () -> Int ! NonTS = fn() { ping() + d }; g }, None)\n\
    match task::join(t) { Done(g) => handle { g() } { ping() => resume(42) }, _ => -1 }\n\
  })\n\
  r\n\
}\n",
        "E_NOT_SEND",
    );

    // 3. `task::group` itself enforces `Send[a]` even on an opaque `body` parameter.
    rejects(
        "effect NonTS { ping() -> Int }\n\
fn f(body: () -> Int ! Async[() -> Int ! NonTS]) -> Int {\n\
  let (r, _) = task::group(body)\n\
  r\n\
}\n",
        "E_NOT_SEND",
    );

    // 4. Positive controls: `task::group` body may use a non-Send capability on the current
    //    thread while spawning Send tasks, and empty `task::group` stays accepted.
    ok("cap effect LocalCap { get() -> Int }\n\
fn good() -> (Int, Int) {\n\
  let a = handle {\n\
    let (r, _) = task::group(fn() {\n\
      let x = h.get()\n\
      let t = task::spawn(fn() { x + 1 })\n\
      match task::join(t) { Done(v) => v, _ => 0 }\n\
    })\n\
    r\n\
  } as h { get() => resume(41) }\n\
  let (b, _) = task::group(fn() { 7 })\n\
  (a, b)\n\
}\n");
}

#[test]
fn public_total_defaults_do_not_force_diverge() {
    // 1. `pub total fn` default arg callable from `total fn`.
    ok("pub total fn add1(x: Int = 1) -> Int { x + 1 }\n\
total fn caller() -> Int { add1() }\n");

    // 2. `pub struct` default field value usable from `total fn`.
    ok("pub struct S { x: Int = 1 }\n\
total fn make() -> S { S {} }\n");

    // 3. `pub trait` `total fn` default arg usable from `total fn`.
    ok("pub trait Add[a] { total fn add_opt(self: a, x: Int = 1) -> Int }\n\
impl Add[Int] { fn add_opt(self, x) { self + x } }\n\
total fn caller(n: Int) -> Int { n.add_opt() }\n");

    // 4. Negative controls: diverging default expressions still require `Diverge`.
    rejects(
        "fn spin(n: Int) -> Int { spin(n) }\n\
pub total fn bad(x: Int = spin(0)) -> Int { x }\n",
        "E_DIVERGENCE",
    );
    rejects(
        "fn spin(n: Int) -> Int { spin(n) }\n\
pub struct Bad { x: Int = spin(0) }\n\
total fn make() -> Bad { Bad {} }\n",
        "E_DIVERGENCE",
    );
}

#[test]
fn impl_where_bounds_on_builtin_predicates_are_assumed_and_enforced() {
    // 1. `impl ... where Send[a]` provides `Send[a]` inside the method and accepts Send args.
    ok("trait Run[a] { fn go(self: a) -> Int }\n\
struct B[a] { v: a }\n\
impl Run[B[a]] where Send[a] { fn go(self) { par_map([self.v], fn(_) { 1 })[0] } }\n\
fn call_concrete() -> Int { B { v: 10 }.go() }\n\
fn call_generic(b: B[a]) -> Int where Send[a] { b.go() }\n");

    // 2. Violating `where Send[a]` at concrete or unannotated generic call site is rejected.
    rejects(
        "effect NonTS { ping() -> Int }\n\
trait Run[a] { fn go(self: a) -> Int }\n\
struct B[a] { v: a }\n\
impl Run[B[a]] where Send[a] { fn go(self) { par_map([self.v], fn(_) { 1 })[0] } }\n\
fn bad() -> Int {\n\
  let f: () -> Int ! NonTS = fn() { ping() }\n\
  B { v: f }.go()\n\
}\n",
        "E_NOT_SEND",
    );
    rejects(
        "trait Run[a] { fn go(self: a) -> Int }\n\
struct B[a] { v: a }\n\
impl Run[B[a]] where Send[a] { fn go(self) { par_map([self.v], fn(_) { 1 })[0] } }\n\
fn bad_generic(b: B[a]) -> Int { b.go() }\n",
        "E_NOT_SEND",
    );

    // 3. `impl ... where Data[a]` works for plain data and rejects functions.
    ok("fn need_data(x: a) -> Int where Data[a] { let _ = x; 1 }\n\
trait Pack[a] { fn pack(self: a) -> Int }\n\
struct B[a] { v: a }\n\
impl Pack[B[a]] where Data[a] { fn pack(self) { need_data(self.v) } }\n\
fn good() -> Int { B { v: 10 }.pack() }\n");
    rejects(
        "fn need_data(x: a) -> Int where Data[a] { let _ = x; 1 }\n\
trait Pack[a] { fn pack(self: a) -> Int }\n\
struct B[a] { v: a }\n\
impl Pack[B[a]] where Data[a] { fn pack(self) { need_data(self.v) } }\n\
fn bad() -> Int { B { v: fn() { 1 } }.pack() }\n",
        "E_NOT_DATA",
    );

    // 4. `impl ... where OneShot[e]` accepts one-shot rows and rejects `multi` rows.
    ok("fn need_os(f: () -> Int ! e) -> Int ! e where OneShot[e] { f() }\n\
trait RunW[a] { fn run(self: a) -> Int }\n\
struct W[e] { f: () -> Int ! e }\n\
impl RunW[W[e]] where OneShot[e] { fn run(self) { let _ = need_os; 1 } }\n\
fn good() -> Int { W { f: fn() { 1 } }.run() }\n");
    rejects(
        "effect Amb { multi flip() -> Bool }\n\
fn need_os(f: () -> Int ! e) -> Int ! e where OneShot[e] { f() }\n\
trait RunW[a] { fn run(self: a) -> Int }\n\
struct W[e] { f: () -> Int ! e }\n\
impl RunW[W[e]] where OneShot[e] { fn run(self) { let _ = need_os; 1 } }\n\
fn bad() -> Int {\n\
  let f: () -> Int ! Amb = fn() { if flip() { 1 } else { 2 } }\n\
  W { f: f }.run()\n\
}\n",
        "E_NOT_ONESHOT",
    );
}

#[test]
fn generic_impl_default_body_runs_what_each_use_selects() {
    let base = "trait Q[a] { total fn q(x: a) -> Int }\n\
trait P[a] : Q[a] { total fn p(x: a) -> Int }\n\
trait Tr[a] : Q[a] {\n\
  total fn go(x: a) -> Int { q(x) }\n\
}\n\
struct Box[a] { v: a }\n\
struct Good {}\n\
struct Bad {}\n\
impl Q[Good] { total fn q(x: Good) -> Int { 0 } }\n\
impl P[Good] { total fn p(x: Good) -> Int { 0 } }\n\
impl P[Bad] { total fn p(x: Bad) -> Int { 0 } }\n\
impl Q[Box[a]] where Q[a] { total fn q(b: Box[a]) -> Int { q(b.v) } }\n\
impl Tr[Box[a]] where P[a] {}\n\
total fn both(x: a, y: b) -> Int where Tr[a], Tr[b] { go(x) + go(y) }\n";

    // Expanding `Tr[Box[a]]::go` at two concrete types in one dispatch site must
    // inspect both `Box[Good]` and `Box[Bad]`, regardless of argument order.
    for call in [
        "both(Box { v: Good {} }, Box { v: Bad {} })",
        "both(Box { v: Bad {} }, Box { v: Good {} })",
    ] {
        let src = format!(
            "{base}impl Q[Bad] {{ total fn q(x: Bad) -> Int {{ spin() }} }}\n\
total fn spin() -> Int {{ {call} }}\n"
        );
        rejects(&src, "E_NOT_TOTAL");
    }

    // Control: when both types' impls are non-recursive, calling `both` stays total.
    let ok_src = format!(
        "{base}impl Q[Bad] {{ total fn q(x: Bad) -> Int {{ 1 }} }}\n\
total fn safe() -> Int {{ both(Box {{ v: Good {{}} }}, Box {{ v: Bad {{}} }}) }}\n"
    );
    ok(&ok_src);
}

#[test]
fn deferred_oneshot_on_a_rigid_tail_is_not_dropped() {
    // `helper` and `outer` call each other, and only `outer` is annotated, so
    // `OneShot[e]` is settled after both are inferred.
    let src = "effect Choice { multi flip() -> Bool }\n\
fn z() -> Int ! { Console, Diverge } = 0\n\
fn once(g: () -> Int ! { Console | r }) -> Int ! { Console | r } where OneShot[r] { g() }\n\
fn helper(g: () -> Int ! { Console | r }) where OneShot[r] {\n  let _ = if false { outer(z) } else { 0 }\n  once(g)\n}\n\
fn outer(f: () -> Int ! { Console, Diverge | e }) -> Int ! { Console, Diverge | e }WHERE { helper(f) }\n";
    rejects(&src.replace("WHERE", ""), "E_NOT_ONESHOT");
    let bounded = src.replace("WHERE", " where OneShot[e]");
    ok(&bounded);
    // `helper` keeps the requirement for callers outside the group.
    rejects(&format!("{bounded}fn m() -> Int ! {{ Console, Diverge, Choice }} {{ helper(fn() {{ if flip() {{ 1 }} else {{ 2 }} }}) }}\n"), "E_NOT_ONESHOT");
}

#[test]
fn div_infer_uses_div_only_tail_not_graph_deps() {
    // Structurally recursive functions that merely return or reference a
    // diverging function without calling it remain total.
    let references_only = r#"
type Nat = Z | Succ(Nat)
fn spin() { while true {} }
fn pick(n: Nat) -> (() -> Unit ! Diverge) {
  match n { Z => spin, Succ(m) => pick(m) }
}
fn make_thunk(n: Nat) -> (() -> Unit ! Diverge) {
  match n { Z => fn() { spin() }, Succ(m) => make_thunk(m) }
}
total fn top(n: Nat) -> Int {
  match n { Z => 0, Succ(m) => helper(m) }
}
fn helper(n: Nat) -> Int {
  let _ = spin
  match n { Z => 0, Succ(m) => top(m) }
}
total fn ok() -> Int {
  let _ = pick(Z)
  let _ = make_thunk(Z)
  top(Succ(Z)) + 42
}
fn main() ! Console { println(show(ok())) }
"#;
    assert_eq!(run_main(references_only), "42\n");

    // Unmarked private structurally recursive functions wrapped in a total
    // row-polymorphic HOF still infer `Diverge` when divergence comes from a
    // parameter or boxed closure.
    let wrapped_in_hof = r#"
type Nat = Z | Succ(Nat)
total fn run_total(k: () -> r ! e) -> r ! e { k() }
fn count(n: Nat, cb: () -> Unit ! Diverge) -> Int {
  let r = run_total(fn() { match n { Z => 0, Succ(m) => 1 + count(m, cb) } })
  if false { cb() }
  r
}
fn count_box(n: Nat) -> Int {
  let bx = (fn() { while true {} }, 0)
  let r = run_total(fn() { match n { Z => 0, Succ(m) => 1 + count_box(m) } })
  if false { (bx.0)() }
  r
}
fn main() ! Console {
  println(show(count(Succ(Z), fn() { while true {} })))
  println(show(count_box(Succ(Z))))
}
"#;
    assert_eq!(run_main(wrapped_in_hof), "1\n1\n");

    // Controls: a declared row must NOT take on non-Diverge effects or rigid
    // effect tails, and `total fn` calling `count` must still be rejected.
    rejects(
        "type Nat = Z | Succ(Nat)\n\
total fn run_total(k: () -> r ! e) -> r ! e { k() }\n\
fn count(n: Nat, cb: () -> Unit ! Diverge) -> Int {\n\
  let r = run_total(fn() { match n { Z => 0, Succ(m) => 1 + count(m, cb) } })\n\
  if false { cb() }\n\
  r\n\
}\n\
total fn bad() -> Int { count(Z, fn() { while true {} }) }\n",
        "E_DIVERGENCE",
    );
    rejects(
        "fn leak_console() -> Int { println(\"no\"); 1 }\n",
        "E_UNHANDLED_EFFECT",
    );
    rejects(
        "fn leak_tail(g: () -> Int ! e) -> Int { g() }\n",
        "E_UNHANDLED_EFFECT",
    );
}

#[test]
fn a_function_that_declares_no_effects_is_refused_when_it_prints_after_calling_a_closure_twice() {
    let quiet = |print: &str| {
        format!(
            "fn quiet(xs: Array[Int]) -> Int {{\n  let double = fn(x: Int) {{ x * 2 }}\n  let a = double(3)\n  let ys = map(xs, fn(x) {{ double(x) + 1 }})\n  {print}\n  a + len(ys)\n}}\n\
fn main() -> Unit ! {{Console}} {{ println(show(quiet([1, 2]))) }}\n"
        )
    };
    rejects(&quiet("println(\"declared nowhere\")"), "E_UNHANDLED_EFFECT");
    assert_eq!(run_main(&quiet("")), "8\n");
}

#[test]
fn a_function_that_declares_no_effects_is_refused_when_it_prints_after_a_handler_resumes_in_a_closure() {
    let quiet = |clause: &str, print: &str| {
        format!(
            "effect Ask {{ multi ask() -> Int }}\nfn quiet() -> Int {{\n  let n = handle {{ ask() }} {{ ask() => {clause} }}\n  {print}\n  n\n}}\n\
fn main() -> Unit ! {{Console}} {{ println(show(quiet())) }}\n"
        )
    };
    for (clause, want) in [("{ let again = fn() { resume(1) }\n again() + again() }", "2\n"), ("fold([1, 2], 0, fn(acc, x) { acc + resume(x) })", "3\n")] {
        rejects(&quiet(clause, "println(\"declared nowhere\")"), "E_UNHANDLED_EFFECT");
        assert_eq!(run_main(&quiet(clause, "")), want);
    }
}

#[test]
fn a_function_that_declares_no_effects_is_refused_when_a_closure_runs_its_effect_generic_argument() {
    // `e` may be any effect: here the argument prints.
    let main = "fn main() -> Unit ! {Console} { println(show(quiet(fn() { println(\"declared nowhere\")\n 1 }))) }\n";
    let quiet = |row: &str| format!("fn quiet(g: () -> Int ! e) -> Int{row} {{\n  let h = fn() {{ g() }}\n  h()\n}}\n{main}");
    rejects(&quiet(""), "E_UNHANDLED_EFFECT");
    assert_eq!(run_main(&quiet(" ! e")), "declared nowhere\n1\n");
}

#[test]
fn a_choice_between_closures_whose_effects_repeat_diverge_is_typed_in_either_order() {
    // `h` runs a looping helper over `fallback`, then `go` itself loops, so
    // the two closures have the same effects with `Diverge` once and twice.
    let go = |first: &str, second: &str| {
        format!(
            "fn spin(k: () -> Int ! e) -> Int ! e {{ while false {{}}\n k() }}\nfn go(fallback) {{\n  let base = fallback()\n  let h = fn() {{ spin(fallback) }}\n  while false {{}}\n\
  let next = if base > 0 {{ {first} }} else {{ {second} }}\n  next()\n}}\nfn main() ! Console {{ println(show(go(fn() {{ 2 }}))) }}\n"
        )
    };
    assert_eq!(run_main(&go("fallback", "h")), "2\n");
    assert_eq!(run_main(&go("h", "fallback")), "2\n");
}

#[test]
fn a_closure_called_in_a_body_that_declares_no_effects_may_still_be_called_where_others_are_allowed() {
    // `double` is called in the body, then in a closure that performs an
    // effect the body handles.
    let handled = "effect Tick { tick() -> Int }\nfn quiet() -> Int {\n  let double = fn(x: Int) { x * 2 }\n  let a = double(3)\n\
  let b = handle { let g = fn(x: Int) { double(x) + tick() }\n g(1) + g(2) } { tick() => resume(10) }\n  a + b\n}\n\
fn main() -> Unit ! {Console} { println(show(quiet())) }\n";
    assert_eq!(run_main(handled), "32\n");
    // `double` still has no effects of its own, so it may be used as a
    // function that must always finish, whatever the body does before or
    // after: a closure that logs calls it, or the body has a loop.
    let used_total = |before: &str, after: &str| {
        format!(
            "effect Log {{ log(m: String) -> Unit }}\neffect Ask {{ multi ask() -> Int }}\nfn quiet() -> Int {{\n  let double = fn(x: Int) {{ x * 2 }}\n  let a = double(3)\n  {before}\n\
  let always: total (Int) -> Int = double\n  let calls = fn(x: Int) {{ double(x) }}\n  let too: total (Int) -> Int = calls\n  {after}\n  a + always(1) + too(1)\n}}\n\
fn main() -> Unit ! {{Console}} {{ println(show(quiet())) }}\n"
        )
    };
    let logs = "let logs = fn(x: Int) { log(\"in\")\n double(x) }";
    let resumes = "let _ = handle { ask() } { ask() => { let k = fn() { resume(1) }\n let j: total () -> Int = k\n while false {}\n j() } }";
    for (before, after) in [(logs, ""), ("while false {}", ""), ("", "while false {}"), ("", resumes), (logs, resumes)] {
        assert_eq!(run_main(&used_total(before, after)), "10\n", "{before} / {after}");
    }
    // Also on other threads, whose functions must be pure.
    let par = "fn quiet(xs: Array[Int]) -> Int {\n  let double = fn(x: Int) { x * 2 }\n  let a = double(3)\n  let ys = par_map(xs, fn(x) { double(x) + 1 })\n  while false {}\n\
  let zs = par_map(xs, double)\n  a + len(ys) + len(zs)\n}\nfn main() -> Unit ! {Console} { println(show(quiet([1, 2]))) }\n";
    assert_eq!(run_main(par), "10\n");
    // The body's own hidden `Diverge` stays inferred: `f` may run forever,
    // so a `total fn` can't call it, whichever way the loop reaches it.
    let loops = "fn spin() -> Int { while true {}\n 1 }\nfn f(c: Bool) -> Int {\n  let one = fn() { 1 }\n  let a = one()\n  let k = if c { one } else { spin }\n  a + k()\n}\n";
    assert_eq!(run_main(&format!("{loops}fn main() -> Unit ! {{Console}} {{ println(show(f(true))) }}\n")), "2\n");
    rejects(&format!("{loops}total fn t() -> Int {{ f(false) }}\n"), "E_DIVERGENCE");
}

#[test]
fn retry_deferred_preds_does_not_self_justify_mono_send_or_data() {
    // An unannotated peer (`mono`) whose flexible parameter unifies with
    // `(Rigid(b), Option[?v])` from an unbounded annotated peer must not
    // self-justify `Send` or `Data` via its own `where` bound.
    rejects(
        "effect Ask { ctl ask() -> Int }\n\
fn outer(x: b) -> Int {\n\
  let h = helper\n\
  h((x, None))\n\
}\n\
fn helper(p: a) where Send[a] {\n\
  let _ = if false { outer(0) } else { 0 }\n\
  let _ = par_map([p], fn(v) { v })\n\
  0\n\
}\n",
        "E_NOT_SEND",
    );
    rejects(
        "cap effect Vault { read() -> Int }\n\
fn outer(x: b) -> Int {\n\
  let h = helper\n\
  h((x, None))\n\
}\n\
fn helper(p: a) where Send[a] {\n\
  let _ = if false { outer(0) } else { 0 }\n\
  let _ = par_map([p], fn(_) { 1 })\n\
  0\n\
}\n\
fn go() -> Int ! Diverge { handle outer(v) as v { read() => resume(1) } }\n",
        "E_NOT_SEND",
    );
    rejects(
        "fn need_data(x: c) -> Int where Data[c] { let _ = x; 1 }\n\
fn outer(x: b) -> Int { helper((x, None)) }\n\
fn helper(p: a) where Data[a] {\n\
  let _ = if false { outer(0) } else { 0 }\n\
  need_data(p)\n\
}\n",
        "E_NOT_DATA",
    );
    // Control: when `outer` DOES declare `where Send[b]` / `where Data[b]`, it passes.
    ok(
        "fn outer(x: b) -> Int where Send[b] {\n\
  let h = helper\n\
  h((x, None))\n\
}\n\
fn helper(p: a) where Send[a] {\n\
  let _ = if false { outer(0) } else { 0 }\n\
  let _ = par_map([p], fn(v) { v })\n\
  0\n\
}\n",
    );
}

#[test]
fn phantom_adt_type_params_do_not_break_send_or_data() {
    // `struct Tag[a] { n: Int }` holds no `a` payload; phantom type
    // arguments must not be flagged by `Send`, `Data`, or impl `where Send`.
    let src = r#"
effect Local { ping() -> Int }
trait ParRun[a] { fn par_go(self: a) -> Int }
impl ParRun[a] where Send[a] { fn par_go(self) { par_map([self], fn(_) { 1 })[0] } }
fn need_send(x: a) -> Int where Send[a] { let _ = x; 1 }
fn need_data(x: a) -> Int where Data[a] { let _ = x; 1 }
struct Tag[a] { n: Int }
fn main() ! Console {
  let t1: Tag[() -> Int] = Tag { n: 1 }
  let t2: Tag[() -> Int ! Local] = Tag { n: 2 }
  println(show(t1.par_go() + need_send(t2) + need_data(t1)))
}
"#;
    assert_eq!(run_main(src), "3\n");

    // Control: a real field holding a non-Send value or opaque `Shared[non-Send]`
    // is still rejected.
    rejects(
        "effect Local { ping() -> Int }\n\
struct Hold[a] { v: a }\n\
fn need_send(x: a) -> Int where Send[a] { let _ = x; 1 }\n\
fn bad(f: () -> Int ! Local) -> Int { need_send(Hold { v: f }) }\n",
        "E_NOT_SEND",
    );

    // An effect-row parameter needs `ThreadSafe` to cross, the same way
    // whether a function's row ends in it or a nested data type, walked by
    // its declaration, is given it.
    let cell = |decl: &str, ty: &str, bound: &str| format!("{decl}fn new_cell() -> Shared[Option[{ty}]] ! {{Sync}}{bound} {{ shared::new(None) }}\n");
    let flat = "type R[e] = R(() -> Int ! {Sync | e})\n";
    let nested = "type N[x, e] = Leaf(() -> Int ! {Sync | e}, x) | More(N[Array[x], e])\n";
    for (decl, ty) in [(flat, "R[e]"), (nested, "N[Int, e]")] {
        let c = rejects(&cell(decl, ty, ""), "E_NOT_SEND");
        assert!(c.render().contains("Add `where ThreadSafe[e]`"), "{}", c.render());
        ok(&cell(decl, ty, " where ThreadSafe[e]"));
        // A pure row holds no effect but `Diverge`, which is thread-safe.
        ok(&cell(decl, ty, " where Pure[e]"));
    }
}

/// A callback that resumes the caller's own continuation has the caller's open
/// effects, and may be passed to a function that also diverges.
#[test]
fn a_callback_may_share_the_callers_open_tail_with_a_diverging_callee() {
    ok(r#"
effect Ask { ctl ask() -> String }
fn run_cb(cb: (String) -> a ! e) -> a ! {Diverge | e} { cb("x") }
fn main() ! Console {
  let r = handle { let p = ask(); fn() { p } } {
    ask() => run_cb(fn(path: String) { resume(path) }),
  }
  println(r())
}
"#);
}

#[test]
fn entry_module_user_throw_is_not_std_throw() {
    // Entry-module user `effect Throw` must not escape `main` unchecked.
    rejects(
        "effect Throw { ping() -> Int }\nfn main() ! { Throw } { let _ = Throw::ping() }\n",
        "E_UNHANDLED_EFFECT",
    );
    rejects(
        "effect Throw { ping(s: String) -> Int }\nfn main() ! { Throw } { let _ = Throw::ping(\"hi\") }\n",
        "E_UNHANDLED_EFFECT",
    );
    rejects(
        "effect Throw { throw(s: String) -> Never }\nfn main() ! { Throw } { Throw::throw(\"hi\") }\n",
        "E_UNHANDLED_EFFECT",
    );

    // Evaluator must not treat an unhandled user `effect Throw { throw(s) }` as std `E_UNHANDLED_THROW`.
    let user_src = "effect Throw { throw(s: String) -> Never }\n\
fn fire() -> Never ! { Throw } { Throw::throw(\"hi\") }\n\
fn main() -> Int { handle { let _ = fire(); 0 } { throw(s) => 1 } }\n";
    let c = ok(user_src);
    let prog = ker::lower::lower_program(&c).expect("lower");
    let fire_id = prog.functions.iter().find(|f| f.name == "fire").expect("fire fn").id;
    let mut host = ker::eval::CaptureHost::new();
    let err = ker::eval::run_function_with(&prog, fire_id, &mut host).expect_err("unhandled user Throw");
    assert_eq!(err.code, "E_UNHANDLED_EFFECT", "got {err:?}");
    assert!(!err.is_unhandled_throw, "got {err:?}");

    // Native C codegen must not emit `kt_trap_uncaught_throw` for a user `effect Throw`,
    // while keeping it for `std::Throw`.
    let ping_src = "effect Throw { ping(s: String) -> Int }\n\
fn main() -> Int { handle Throw::ping(\"hi\") { ping(s) => resume(1) } }\n";
    let c_ping = ok(ping_src);
    let prog_ping = ker::lower::lower_program(&c_ping).expect("lower ping");
    let c_code = ker::native::compile_to_c(&prog_ping, &ker::native::NativeOptions::default()).expect("compile_to_c");
    assert!(!c_code.contains("kt_trap_uncaught_throw"), "user Throw emitted kt_trap_uncaught_throw");

    let std_src = "effect Throw { ping(s: String) -> Int }\n\
fn main() ! { std::Throw[String] } {\n\
  let _ = handle Throw::ping(\"hi\") { ping(s) => resume(1) };\n\
  std::throw(\"boom\")\n\
}\n";
    let c_std = ok(std_src);
    let prog_std = ker::lower::lower_program(&c_std).expect("lower std");
    let c_std_code = ker::native::compile_to_c(&prog_std, &ker::native::NativeOptions::default()).expect("compile_to_c std");
    assert!(c_std_code.contains("kt_trap_uncaught_throw"), "std Throw must emit kt_trap_uncaught_throw");
}

#[test]
fn use_and_pub_use_collisions_are_rejected() {
    // 1. `pub use other::x` colliding with own `pub fn x()` in `mid.ker` must fail E_DUPLICATE.
    let c1 = modules(
        "use mid\nfn main() -> Int { mid::x() }\n",
        &[
            ("other.ker", "pub fn x() -> String { \"from_other\" }\n"),
            ("mid.ker", "pub use other::x\npub fn x() -> Int { 42 }\npub fn internal() -> Int { x() }\n"),
        ],
    );
    assert!(codes(&c1).iter().any(|x| x == "E_DUPLICATE"), "expected E_DUPLICATE, got {:?}\n{}", codes(&c1), c1.render());

    // 2. Two imports bringing different items under the same name must fail E_DUPLICATE.
    let c2 = modules(
        "use a::f\nuse b::f\nfn main() -> Int { f() }\n",
        &[
            ("a.ker", "pub fn f() -> Int { 1 }\n"),
            ("b.ker", "pub fn f() -> Int { 2 }\n"),
        ],
    );
    assert!(codes(&c2).iter().any(|x| x == "E_DUPLICATE"), "expected E_DUPLICATE, got {:?}\n{}", codes(&c2), c2.render());

    // 3. Two `pub use` re-exports colliding on the same name must fail E_DUPLICATE.
    let c3 = modules(
        "use mid\nfn main() -> Int { mid::f() }\n",
        &[
            ("a.ker", "pub fn f() -> Int { 1 }\n"),
            ("b.ker", "pub fn f() -> Int { 2 }\n"),
            ("mid.ker", "pub use a::f\npub use b::f\n"),
        ],
    );
    assert!(codes(&c3).iter().any(|x| x == "E_DUPLICATE"), "expected E_DUPLICATE, got {:?}\n{}", codes(&c3), c3.render());

    // 4. Control: importing and re-exporting the exact same item is allowed.
    let c4 = modules(
        "use mid\nfn main() -> Int { mid::f() }\n",
        &[
            ("a.ker", "pub fn f() -> Int { 1 }\n"),
            ("mid.ker", "use a::{f}\npub use a::{f}\n"),
        ],
    );
    assert!(c4.ok(), "same-item re-export must succeed:\n{}", c4.render());
}

#[test]
fn every_use_form_reaches_a_reexported_module() {
    let files = [
        ("leaf.ker", "pub fn hi() -> Int { 7 }\n"),
        ("mid.ker", "pub use leaf\n"),
    ];
    for (label, main_src) in [
        ("use mid::leaf", "use mid::leaf\nfn main() -> Int { leaf::hi() }\n"),
        ("use mid::{leaf}", "use mid::{leaf}\nfn main() -> Int { leaf::hi() }\n"),
        ("use mid::leaf::hi", "use mid::leaf::hi\nfn main() -> Int { hi() }\n"),
        ("use mid::leaf::{hi}", "use mid::leaf::{hi}\nfn main() -> Int { hi() }\n"),
    ] {
        let c = modules(main_src, &files);
        assert!(c.ok(), "`{label}` must check:\n{}", c.render());
    }
}

#[test]
fn std_imports_reach_only_public_std_items() {
    // Consistent `std` imports, `std::str::trim`, and `derive(std::Eq)` when shadowed.
    let c_std_ok = check(
        r#"use std::list::Cons
use std::list::Nil
use std::Option
trait Eq[a] { fn custom_eq(x: a) -> Bool }
struct Boxed { x: Int } derive(std::Eq)
fn main() -> Bool {
  let _xs = Cons(1, Nil)
  let _o: Option[Int] = Some(1)
  let _s = std::str::trim(" hi ")
  Boxed { x: 1 } == Boxed { x: 1 }
}
"#,
    );
    assert!(c_std_ok.ok(), "valid std imports/qualifiers must check:\n{}", c_std_ok.render());

    // `use std::{my_local_fn}` and `use std::dict__insert` must be rejected.
    let c_local = check("use std::{my_local_fn}\nfn my_local_fn() -> Int { 1 }\nfn main() -> Int { my_local_fn() }\n");
    assert!(!c_local.ok(), "use std::{{my_local_fn}} must be rejected");
    assert!(c_local.render().contains("`std` has no public item named `my_local_fn`"), "{}", c_local.render());
    let c_priv = check("use std::dict__insert\nfn main() -> Int { 1 }\n");
    assert!(!c_priv.ok(), "use std::dict__insert must be rejected");
    assert!(c_priv.render().contains("`std` has no public module or item named `dict__insert`"), "{}", c_priv.render());

    // A `std` sub-module is imported when `std` exports it, and `std::prim`
    // is the prelude's own: no `use` form brings it or one of its items in.
    let c_sub_ok = check("use std::str\nuse std::str::{trim}\nuse std::list::map\nfn main() -> Int { 1 }\n");
    assert!(c_sub_ok.ok(), "public std sub-module imports must check:\n{}", c_sub_ok.render());
    for sub in ker::resolve::STD_SUBS {
        let c = check(&format!("use std::{sub}\nfn main() -> Int {{ 1 }}\n"));
        assert!(c.ok(), "`use std::{sub}` must check:\n{}", c.render());
    }
    for (import, message) in [
        ("use std::prim", "`std` has no public module or item named `prim`"),
        ("use std::{prim}", "`std` has no public item named `prim`"),
        ("use std::prim::{parse_int}", "I don't know the module `std::prim`"),
        ("use std::prim::parse_int", "I don't know the module `std::prim::parse_int`"),
        ("pub use std::prim", "`std` has no public module or item named `prim`"),
    ] {
        let c = check(&format!("{import}\nfn main() -> Int {{ 1 }}\n"));
        assert!(!c.ok(), "`{import}` must be rejected");
        assert!(c.render().contains(message), "`{import}`:\n{}", c.render());
    }
    for src in [
        "fn main() -> Option[Int] { prim::parse_int(\"1\") }\n",
        "fn main() -> Option[Int] { std::prim::parse_int(\"1\") }\n",
    ] {
        let c = check(src);
        assert!(!c.ok() && c.render().contains("UNBOUND"), "{src}\n{}", c.render());
    }
}

#[test]
fn a_qualified_std_path_loads_its_module_by_itself() {
    // A qualified `std::json::parse` loads `std::json` by itself, so
    // `main.ker` checks the same whether or not `a.ker` imports it.
    for a_src in ["use std::json\npub fn ok() -> Int { 1 }\n", "pub fn ok() -> Int { 1 }\n"] {
        let c = modules("use a\nfn main() -> Int { let _ = std::json::parse(\"42\"); a::ok() }\n", &[("a.ker", a_src)]);
        assert!(c.ok(), "a qualified std::json path must not depend on a.ker:\n{}", c.render());
    }

    // Control: direct `use std::json` allows both `json::parse` and `std::json::parse`.
    let c_json_ok = check(
        "use std::json\nfn main() -> Int { let _ = json::parse(\"1\"); let _ = std::json::parse(\"2\"); 0 }\n",
    );
    assert!(c_json_ok.ok(), "direct use std::json must allow json:: and std::json:::\n{}", c_json_ok.render());
}

#[test]
fn embedded_std_item_imports_allow_qualified_std_access_without_reexport_leak() {
    // 1. `use std::fs::{base_name}` and `use std::fs::base_name` still allow `std::fs::dir_name`.
    for src in [
        "use std::fs::{base_name}\nfn main() -> String { base_name(\"a/b\") ++ std::fs::dir_name(\"a/b\") }\n",
        "use std::fs::base_name\nfn main() -> String { base_name(\"a/b\") ++ std::fs::dir_name(\"a/b\") }\n",
    ] {
        let c = check(src);
        assert!(c.ok(), "direct item import from std::fs must keep std::fs::... working:\n{}", c.render());
    }

    // 2. `use std::json::{parse}` still allows `std::json::parse`.
    let c_json = check("use std::json::{parse}\nfn main() -> Int { let _ = parse(\"1\"); let _ = std::json::parse(\"2\"); 0 }\n");
    assert!(c_json.ok(), "use std::json::{{parse}} must keep std::json::parse working:\n{}", c_json.render());

    // 3. `use a::json` (re-exported via `a.ker: pub use std::json`) allows `json::parse`.
    let c_reexport_ok = modules(
        "use a::json\nfn main() -> Int { let _ = json::parse(\"1\"); 0 }\n",
        &[("a.ker", "pub use std::json\n")],
    );
    assert!(c_reexport_ok.ok(), "use a::json must still allow json::parse:\n{}", c_reexport_ok.render());

    // ...and `std::json::parse` names the embedded module by itself.
    let c_qualified = modules(
        "use a::json\nfn main() -> Int { let _ = std::json::parse(\"1\"); 0 }\n",
        &[("a.ker", "pub use std::json\n")],
    );
    assert!(c_qualified.ok(), "std::json::parse must work without its own import:\n{}", c_qualified.render());
}

#[test]
fn a_qualified_path_names_a_submodule_of_a_module_in_scope() {
    let files = [("a.ker", "pub fn ok() -> Int { 1 }\n"), ("a/inner.ker", "pub fn two() -> Int { 2 }\n")];
    // `std` is always in scope; `use a` puts `a` in scope.
    for src in ["fn main() -> Int { match std::json::parse(\"3\") { Ok(std::json::JInt(n)) => n, _ => 0 } }\n", "use a\nfn main() -> Int { a::ok() + a::inner::two() }\n"] {
        let c = modules(src, &files);
        assert!(c.ok(), "{src}\n{}", c.render());
    }
    // A path needs its first segment in scope.
    for src in ["fn main() -> Int { a::inner::two() }\n", "use a::{ok}\nfn main() -> Int { ok() + a::inner::two() }\n"] {
        let c = modules(src, &files);
        assert!(codes(&c).iter().any(|x| x == "E_UNBOUND"), "{src}\n{}", c.render());
    }
}

#[test]
fn contract_purity_accepts_local_handle_forms_and_rejects_outer_resume_closures() {
    // Self-contained `handle` blocks inside `assert` using `var`,
    // tuple/match destructuring, or outer plain-data bindings are pure.
    ok("effect Ask { multi ask() -> Bool }\n\
fn f() {\n\
  let x = 1\n\
  assert handle { ask() } { ask() => { var k = resume; k(true) } }\n\
  assert handle { ask() } { ask() => { let (k, _) = (resume, 0); k(true) } }\n\
  assert handle { ask() } { ask() => match Some(resume) { Some(k) => k(true), None => false } }\n\
  assert handle { ask() } { ask() => { let p = (resume, x); (p.0)(true) } }\n\
}\n");

    // Closures capturing an outer `resume` must be rejected inside
    // `assert`, `spec requires`, and helper calls inside contracts.
    rejects(
        "effect Ask { ctl ask() -> Int }\n\
total fn go() -> Int {\n\
  handle { ask() + 1 } {\n\
    ask() => { let c = fn() { resume(41) == 42 }; assert { let _ = c(); true }; resume(41) }\n\
  }\n\
}\n",
        "E_IMPURE_CONTRACT",
    );
    rejects(
        "effect Ask { ctl ask() -> Int }\n\
fn go() -> Int {\n\
  handle { ask() + 1 } {\n\
    ask() => {\n\
      let c = fn() { resume(41) == 42 }\n\
      fn inner(x: Int) -> Int spec requires c() { x }\n\
      let _ = inner(1)\n\
      resume(41)\n\
    }\n\
  }\n\
}\n",
        "E_IMPURE_CONTRACT",
    );
    rejects(
        "effect Ask { ctl ask() -> Bool }\n\
fn call(f: () -> Bool) -> Bool { f() }\n\
fn go() -> Bool {\n\
  handle { ask() } {\n\
    ask() => { let c = fn() { resume(true) }; assert call(c); resume(true) }\n\
  }\n\
}\n",
        "E_IMPURE_CONTRACT",
    );
    // Outer `resume` destructured inside `assert` is still impure.
    rejects(
        "effect Ask { ctl ask() -> Bool }\n\
fn go() -> Bool {\n\
  handle { ask() } {\n\
    ask() => { assert { let (k, _) = (resume, 0); k(true) }; resume(true) }\n\
  }\n\
}\n",
        "E_IMPURE_CONTRACT",
    );
}

#[test]
fn an_operation_is_abortive_when_its_result_resolves_to_never() {
    // 1. `alias Bot = Never`: `-> Bot` is abortive (no `resume`, rejects `resume`, rejects `ctl`).
    let c_alias_ok = check(
        r#"alias Bot = Never
effect E { fail() -> Bot }
fn run() -> Int {
  handle { let _: Bot = fail(); 0 } { fail() => 42 }
}
"#,
    );
    assert!(c_alias_ok.ok(), "alias Bot = Never op must be abortive:\n{}", c_alias_ok.render());

    let c_alias_resume = check(
        r#"alias Bot = Never
effect E { fail() -> Bot }
fn run() -> Int {
  handle { let _: Bot = fail(); 0 } { fail() => resume(fail()) }
}
"#,
    );
    assert!(
        codes(&c_alias_resume).iter().any(|x| x == "E_RESUME_IN_ABORT"),
        "resuming an `alias Bot = Never` op must fail E_RESUME_IN_ABORT, got {:?}\n{}",
        codes(&c_alias_resume),
        c_alias_resume.render()
    );

    let c_alias_ctl = check(
        r#"alias Bot = Never
effect E { ctl boom() -> Bot }
"#,
    );
    assert!(
        !c_alias_ctl.ok(),
        "`ctl boom() -> Bot` where `Bot = Never` must be rejected:\n{}",
        c_alias_ctl.render()
    );

    // 2. Shadowed `type Never = Oops`: `-> Never` is a plain call-like op (allows `resume`, requires `resume`).
    let c_shadow_ok = check(
        r#"type Never = Oops
effect E { get() -> Never }
fn run() -> Int {
  handle {
    let Oops = get()
    7
  } {
    get() => resume(Oops)
  }
}
"#,
    );
    assert!(c_shadow_ok.ok(), "shadowed `type Never = Oops` op must allow resume:\n{}", c_shadow_ok.render());

    let c_shadow_no_resume = check(
        r#"type Never = Oops
effect E { get() -> Never }
fn run() -> Int {
  handle {
    let Oops = get()
    7
  } {
    get() => 99
  }
}
"#,
    );
    assert!(
        codes(&c_shadow_no_resume).iter().any(|x| x == "E_NOT_TAIL_RESUMPTIVE"),
        "shadowed `type Never = Oops` op without resume must fail E_NOT_TAIL_RESUMPTIVE, got {:?}\n{}",
        codes(&c_shadow_no_resume),
        c_shadow_no_resume.render()
    );

    // 3. Qualified `std::Never` is abortive even when `Never` is shadowed.
    let c_std_never = check(
        r#"type Never = Oops
effect E { fail() -> std::Never }
fn run() -> Int {
  handle { let _: std::Never = fail(); 0 } { fail() => 11 }
}
"#,
    );
    assert!(c_std_never.ok(), "`-> std::Never` must be abortive even when Never is shadowed:\n{}", c_std_never.render());

    // 4. A parameterized alias expands with its arguments.
    ok("alias Id[a] = a\nalias Pick[a, b] = b\neffect E { fail() -> Id[Pick[Int, Never]] }\nfn run() -> Int {\n  handle { fail() } { fail() => 3 }\n}\n");
    rejects("alias Id[a] = a\neffect E { get() -> Id[Never] }\nfn run() -> Int {\n  handle { get() } { get() => resume(get()) }\n}\n", "E_RESUME_IN_ABORT");

    // 5. An operation returning `Never` already aborts, so a modifier on it
    // is refused wherever `Never` comes from; on a user type named `Never`
    // it is an ordinary modifier.
    for src in ["effect E { ctl stop() -> Never }\n", "alias Bot = Never\neffect E { multi stop() -> Bot }\n"] {
        let c = rejects(src, "E_OP_MODIFIER");
        assert_eq!(codes(&c), vec!["E_OP_MODIFIER"], "{}", c.render());
    }
    ok("type Never = Oops\neffect E { ctl get() -> Never }\nfn run() -> Int {\n  handle { let Oops = get(); 1 } { get() => 2 }\n}\n");
}

#[test]
fn imported_effects_may_share_an_operation_name() {
    let files = |main: &str| {
        driver::check(driver::load(
            "main.ker",
            main,
            &driver::memory_loader(vec![
                ("a.ker".into(), "pub effect E1 { op() -> Int }\n".into()),
                ("b.ker".into(), "pub effect E2 { op() -> Int }\n".into()),
            ]),
        ))
    };
    for main in [
        "use a::E1\nuse b::E2\nfn f() -> Int ! {E1, E2} { E1::op() + E2::op() }\n",
        "use a::E1\nfn op() -> Int { 100 }\nfn f() -> Int ! E1 { E1::op() + op() }\n",
    ] {
        let c = files(main);
        assert!(c.ok(), "{main}:\n{}", c.render());
    }
    for main in ["use a::{op}\nuse b::{op}\n", "use a::op\nfn op() -> Int { 1 }\n"] {
        let c = files(main);
        assert!(codes(&c).iter().any(|x| x == "E_DUPLICATE"), "{main}:\n{}", c.render());
    }
}

#[test]
fn an_imported_name_wins_over_an_operation_its_effect_brings_along() {
    let files = |main: &str, n: &str| {
        driver::check(driver::load(
            "main.ker",
            main,
            &driver::memory_loader(vec![
                ("a.ker".into(), "pub effect E1 { op() -> Int }\n".into()),
                ("b.ker".into(), "pub fn op() -> String = \"b\"\npub struct Pt { x: Int }\n".into()),
                ("n.ker".into(), n.into()),
            ]),
        ))
    };
    let body = "fn f() -> String ! E1 { let n: Int = E1::op(); let s: String = op(); s }\n";
    for uses in ["use a::E1\nuse b::op\n", "use b::op\nuse a::E1\n", "use a::{E1}\nuse b::{op}\n"] {
        let c = files(&format!("{uses}{body}"), "");
        assert!(c.ok(), "{uses}:\n{}", c.render());
    }
    // Each visibility level binds its own candidates: inside `n` the
    // explicit `op` wins, while to other modules the re-exported effect's
    // operation is the only `op`, whatever the order of the `use` lines.
    let uses = ["use b::op", "pub use a::E1", "use b::Pt"];
    let main = "use n\nuse a::E1\nfn f() -> String { let v: Int = handle { n::op() } { E1::op() => resume(23) }; n::mine() }\n";
    for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        let n = format!("{}\npub fn mine() -> String = op()\n", order.map(|i| uses[i]).join("\n"));
        let c = files(main, &n);
        assert!(c.ok(), "{n}:\n{}", c.render());
    }
}

#[test]
fn an_inferred_member_of_a_recursive_group_takes_the_bounds_its_body_needs() {
    // An annotated peer's facts reach the inferred member through its body,
    // in either declaration order, and nothing of the peer's own variables
    // leaks onto it.
    for (src, out) in [
        ("fn f(x) { if false { let _ = g(1, 2); x } else { x } }\nfn g(x: a, y: b) -> a where Send[(a, b)] { f(x) }\nfn main() ! Console { println(show(f(42))) }\n", "42\n"),
        ("fn f(x) { if false { let _ = g(1, 2); x } else { x } }\nfn g(x: a, y: b) -> a where Data[(a, b)] { f(x) }\nfn main() ! Console { println(show(f(42))) }\n", "42\n"),
        (
            "trait Map[a] { type Out; fn run(self: a) -> Out }\nimpl Map[Int] { type Out = String; fn run(self) { \"ok\" } }\n\
             fn f(x) { if false { let _ = g(1, \"s\"); x } else { x } }\nfn g(x: a, y: b) -> a where Map[a, Out = b] { f(x) }\nfn main() ! Console { println(show(f(42))) }\n",
            "42\n",
        ),
        ("fn g(x: a) -> a where Send[a] { let _ = par_map([x], fn(v) { v }); f(x) }\nfn f(x) { if false { g(x) } else { x } }\nfn main() ! Console { println(\"{f(1)} {g(\"hi\")}\") }\n", "1 hi\n"),
        ("fn g(x: a) -> a where Data[a] { f(x) }\nfn f(x) { if false { g(x) } else { x } }\nfn main() ! Console { println(\"{f(1)} {g(\"hi\")}\") }\n", "1 hi\n"),
        ("fn f(x) { if false { g(x) } else { x } }\nfn g(x: a) -> a where Show[a] { let _ = show(x); f(x) }\nfn main() ! Console { println(\"{f(1)} {g(\"hi\")}\") }\n", "1 hi\n"),
        ("fn g(x: a) -> a where Show[a] { let _ = show(x); f(x) }\nfn f(x) { if false { g(x) } else { x } }\nfn main() ! Console { println(\"{f(1)} {g(\"hi\")}\") }\n", "1 hi\n"),
    ] {
        ok(src);
        assert_eq!(run_main(src), out, "{src}");
    }
    // Two annotated peers do not lend each other bounds.
    rejects("fn g1(x: a) -> a where Show[a] { let _ = show(x); g2(x) }\nfn g2(x: b) -> b { let _ = show(x); g1(x) }\n", "E_MISSING_BOUND");
    rejects("fn g1(x: a) -> a where Send[a] { let _ = par_map([x], fn(v) { v }); g2(x) }\nfn g2(x: b) -> b { let _ = par_map([x], fn(v) { v }); g1(x) }\n", "E_NOT_SEND");
    // The inferred member's scheme still asks its callers for the bound.
    rejects("fn f(x) { if false { g(x) } else { x } }\nfn g(x: a) -> a where Show[a] { let _ = show(x); f(x) }\nfn main() { let _ = f(fn() { 1 }); () }\n", "E_NO_IMPL");
}

#[test]
fn a_function_value_refused_at_a_call_hears_where_the_callee_closed_its_effects() {
    // The callee's body fixed its parameter's effects, so the refusal
    // comes at the caller's function value: it names the callee, the call
    // inside it and why, and the hint names the parameter to annotate.
    let says = |c: &Checked, needle: &str| c.errors().any(|d| d.message.contains(needle) || d.hint.as_deref().is_some_and(|h| h.contains(needle)));
    let one_shot = "fn run(f) {\n  handle { f() } { finally => println(\"FINALLY\") }\n}\nfn main() ! Console {\n  run(fn() { println(\"hi\") })\n}\n";
    let c = check(one_shot);
    assert!(!c.ok(), "{one_shot}");
    for needle in ["`run` calls it (`f()`) in the body of a handler with `finally`", "the type of `run`'s parameter that receives this function value (`! {Stdout}`)"] {
        assert!(says(&c, needle), "missing `{needle}`:\n{}", c.render());
    }
    let followed = one_shot.replace("fn run(f) {", "fn run(f: () -> () ! {Stdout}) {");
    assert_eq!(run_main(&followed), "hi\nFINALLY\n");

    let thread_safe = "fn par(f: () -> a ! e) -> a ! e where ThreadSafe[e] { f() }\nfn run(g) { par(fn() { g() }) }\nfn main() ! Console { run(fn() { print(\"hi\") }) }\n";
    let c = check(thread_safe);
    assert!(!c.ok(), "{thread_safe}");
    for needle in ["`run` passes it to `par`, which may run it on another thread", "If these effects are thread-safe, write them in the type of `run`'s parameter"] {
        assert!(says(&c, needle), "missing `{needle}`:\n{}", c.render());
    }
    let followed = thread_safe.replace("fn run(g) {", "fn run(g: () -> () ! {Stdout}) {");
    assert_eq!(run_main(&followed), "hi");
}

// ===========================================================================
// The effect row an impl's method writes is the row of a function: the body
// stays within it, and it is read and checked like any other. It also stays
// within the row the trait gives the method, which is what callers go by.

const ROWS: &str = "effect Ask[a] { ask() -> a }\neffect Put[a] { put(x: a) -> Unit }\neffect Emit { emit(x: Int) -> Unit }\nstruct Box[a] { v: a }\nalias Two[a] = {Ask[a], Emit}\n";

/// The errors' codes and the source text each is reported at.
fn code_at(c: &Checked, src: &str) -> Vec<(String, String)> {
    c.errors().map(|d| (d.code.clone(), src[d.span.start..d.span.end].to_string())).collect()
}

#[test]
fn the_body_of_an_impls_method_stays_within_the_row_it_writes() {
    // (the trait's row, the method's, a body that has more effects, one that
    // doesn't).
    for (total, of_trait, row, more, less) in [
        ("", "Console", "{}", "println(\"x\"); 1", "1"),
        ("", "{Console, Emit}", "Emit", "println(\"x\"); 1", "emit(1); 1"),
        ("", "{Console, Emit}", "Emit", "let g = fn() { println(\"x\"); 1 }; g()", "let g = fn() { emit(1); 1 }; g()"),
        ("", "{Console | e}", "e", "println(\"x\"); f()", "f()"),
        ("", "{Console | e}", "Console", "f()", "println(\"x\"); 1"),
        ("", "{Console | e}", "{}", "f()", "1"),
        ("", "{Put[Int], Put[String]}", "Put[Int]", "put(\"x\"); 1", "put(1); 1"),
        ("", "Two[Int]", "Emit", "ask()", "emit(1); 1"),
        ("", "{Console, Diverge}", "Diverge", "println(\"x\"); 1", "while false {}; 1"),
        ("total ", "Console", "{}", "println(\"x\"); 1", "1"),
        ("total ", "{Console | e}", "e", "println(\"x\"); f()", "f()"),
    ] {
        let sig = |name: &str, x: &str, row: &str| format!("{total}fn {name}(x: {x}, f: () -> Int ! e) -> Int ! {row}");
        let of_impl = |body: &str| format!("{ROWS}trait T[a] {{ {} }}\nimpl T[Int] {{ {} {{ {body} }} }}\n", sig("m", "a", of_trait), sig("m", "Int", row));
        let of_fn = |body: &str| format!("{ROWS}{} {{ {body} }}\n", sig("m", "Int", row));
        let (c, as_fn) = (rejects(&of_impl(more), "E_UNHANDLED_EFFECT"), check(&of_fn(more)));
        assert_eq!(code_at(&c, &of_impl(more)), code_at(&as_fn, &of_fn(more)), "{}\n{}", c.render(), as_fn.render());
        ok(&of_fn(less));
        ok(&of_impl(less));
        // A method that writes no row has the trait's.
        ok(&of_impl(more).replace(&format!("{} {{", sig("m", "Int", row)), &format!("{total}fn m(x: Int, f: () -> Int ! e) -> Int {{")));
    }
    // A generic impl, whose head decides what the trait's row is.
    let generic = |row: &str, body: &str| {
        format!("{ROWS}trait T[a] {{ type Err; fn m(x: a) -> Int ! {{Console, Throw[Err]}} }}\nimpl T[Box[b]] where Show[b] {{ type Err = b; fn m(x: Box[b]) -> Int ! {row} {{ {body} }} }}\n")
    };
    ok(&generic("Throw[b]", "throw(x.v)"));
    ok(&generic("Console", "println(show(x.v)); 1"));
    assert_eq!(codes(&check(&generic("Throw[b]", "println(show(x.v)); 1"))), ["E_UNHANDLED_EFFECT"]);
    assert_eq!(codes(&check(&generic("Console", "throw(x.v)"))), ["E_UNHANDLED_EFFECT"]);
    // A trait's default body, against the trait's row.
    ok("trait T[a] { fn m(x: a) -> Int ! Console { println(\"x\"); 1 } }\n");
    rejects("trait T[a] { fn m(x: a) -> Int ! {} { println(\"x\"); 1 } }\n", "E_UNHANDLED_EFFECT");
}

#[test]
fn the_row_an_impls_method_writes_stays_within_the_traits() {
    for (total, of_trait, more, less) in [
        ("", "", "Console", "{}"),
        ("", "{}", "Console", "{}"),
        ("", "Stdout", "Console", "Stdout"),
        ("", "Console", "{Console, Emit}", "Console"),
        ("", "Ask[Int]", "Ask[String]", "Ask[Int]"),
        ("", "Ask[a]", "Ask[String]", "Ask[Int]"),
        ("", "Ask[Int]", "Two[Int]", "Ask[_]"),
        // Two of one effect fit where one is, as in a call.
        ("", "Ask[Int]", "{Ask[Int], Ask[String]}", "{Ask[Int], Ask[Int]}"),
        ("", "{Console, Emit}", "{Emit, Ask[Int]}", "{Emit, Stdout}"),
        // The rest of an open row is the trait's.
        ("", "Console", "{Console | e}", "Console"),
        ("", "Console", "e", "Console"),
        ("", "{Console | e}", "{Console, Emit | e}", "{Console | e}"),
        ("", "{Console | e}", "{Emit | r}", "r"),
        ("total ", "Console", "{Console, Emit}", "Console"),
        ("total ", "", "Console", "{}"),
    ] {
        let of_trait = if of_trait.is_empty() { String::new() } else { format!(" ! {of_trait}") };
        let at = |row: &str| format!("{ROWS}trait T[a] {{ {total}fn m(x: a) -> Int{of_trait} }}\nimpl T[Int] {{ {total}fn m(x) -> Int ! {row} {{ 1 }} }}\n");
        let c = check(&at(more));
        assert_eq!(code_at(&c, &at(more)), [("E_EFFECT_MISMATCH".to_string(), more.to_string())], "{}", c.render());
        ok(&at(less));
    }
    // `Diverge` is an effect among them: a trait whose method is `total`
    // doesn't allow it, one whose method is plain does.
    let slow = |total: &str| format!("trait T[a] {{ {total}fn m(x: a) -> Int }}\nimpl T[Int] {{ fn m(x) -> Int ! Diverge {{ 1 }} }}\n");
    let c = check(&slow("total "));
    assert_eq!(code_at(&c, &slow("total ")), [("E_EFFECT_MISMATCH".to_string(), "Diverge".to_string())], "{}", c.render());
    ok(&slow(""));
    // The message names both rows, and the way out.
    let c = rejects("trait Say[a] { fn say(x: a) -> Int ! Stdout }\nimpl Say[Int] { fn say(x) -> Int ! {Stdout, ReadFS} { 1 } }\n", "E_EFFECT_MISMATCH");
    let d = c.errors().next().unwrap();
    assert_eq!(d.message, "`say` declares the effects `{ReadFS, Stdout}`, but the trait `Say` allows it only `{Stdout}`.");
    assert!(d.hint.as_deref().is_some_and(|h| h.contains("may have fewer effects than its trait's, never more")), "{}", c.render());
    let c = rejects(&format!("{ROWS}trait T[a] {{ fn m(x: a) -> Int ! Ask[Int] }}\nimpl T[Int] {{ fn m(x) -> Int ! {{Ask[Int], Ask[Int], Emit}} {{ 1 }} }}\n"), "E_EFFECT_MISMATCH");
    assert_eq!(c.errors().next().unwrap().message, "`m` declares the effects `{Ask[Int], Ask[Int], Emit}`, but the trait `T` allows it only `{Ask[Int]}`.");
}

#[test]
fn the_row_an_impls_method_writes_is_read_like_a_functions() {
    // A row that can't be read is one mistake, whatever the trait's row is.
    for (row, code, right) in [
        ("Nope", "E_UNKNOWN_EFFECT", "Emit"),
        ("Int", "E_UNKNOWN_EFFECT", "Emit"),
        ("Ask", "E_TYPE_ARITY", "Ask[Int]"),
        ("Ask[Int, Int]", "E_TYPE_ARITY", "Ask[Int]"),
        ("Emit[Int]", "E_TYPE_ARITY", "Emit"),
        ("Two", "E_TYPE_ARITY", "Two[Int]"),
        ("Throw", "E_TYPE_ARITY", "Throw[Int]"),
        ("Diverge[Int]", "E_TYPE_ARITY", "Diverge"),
        ("Ask[Nope]", "E_UNKNOWN_TYPE", "Ask[Int]"),
        ("Ask[Box]", "E_TYPE_ARITY", "Ask[Box[Int]]"),
        ("Ask[Int[Int]]", "E_TYPE_ARITY", "Ask[Int]"),
        ("Ask[() -> Int ! Ask]", "E_TYPE_ARITY", "Ask[() -> Int ! Ask[Int]]"),
        ("Ask[total () -> Int ! Diverge]", "E_NOT_TOTAL", "Ask[() -> Int ! Diverge]"),
    ] {
        let of_fn = |row: &str| format!("{ROWS}fn m(x: Int) -> Int ! {row} {{ 1 }}\n");
        let as_fn = check(&of_fn(row));
        for of_trait in [right, "{}"] {
            let of_impl = |row: &str| format!("{ROWS}trait T[a] {{ fn m(x: a) -> Int ! {of_trait} }}\nimpl T[Int] {{ fn m(x: Int) -> Int ! {row} {{ 1 }} }}\n");
            let c = rejects(&of_impl(row), code);
            assert_eq!(code_at(&c, &of_impl(row)), code_at(&as_fn, &of_fn(row)), "{}\n{}", c.render(), as_fn.render());
            ok(&of_impl(of_trait));
        }
        ok(&of_fn(right));
    }
    // An associated type is what the impl's own bounds say it is.
    let item = |bound: &str| {
        format!("trait It[c] {{ type Item; fn first(x: c) -> Item }}\nstruct Box[a] {{ v: a }}\ntrait T[a] {{ fn m(x: a) -> Int ! Throw[Int] }}\nimpl T[Box[b]]{bound} {{ fn m(x: Box[b]) -> Int ! Throw[b::Item] {{ throw(first(x.v)) }} }}\n")
    };
    ok(&item(" where It[b, Item = Int]"));
    for (bound, code) in [("", "E_MISSING_BOUND"), (" where It[b]", "E_EFFECT_MISMATCH")] {
        let c = rejects(&item(bound), code);
        assert_eq!(code_at(&c, &item(bound))[0], (code.to_string(), if bound.is_empty() { "b::Item" } else { "Throw[b::Item]" }.to_string()), "{}", c.render());
    }
}

#[test]
fn a_method_with_fewer_effects_than_its_traits_reaches_the_same_handlers() {
    // Callers lay the handlers out by the trait's row. Each method performs
    // the same operations whether it writes that row or fewer effects.
    let program = |nested: &str, text: &str, fails: &str| {
        format!(
            "effect Ask[a] {{ ask() -> a }}
effect Put[a] {{ put(x: a) -> Int }}
trait Go[a] {{
  fn nested(x: a, f: () -> Int ! e) -> Int ! {{Ask[Int] | e}}
  fn text(x: a) -> Int ! {{Put[Int], Put[String]}}
  fn fails(x: a) -> Int ! {{Throw[Int], Throw[String]}}
}}
impl Go[Int] {{
  fn nested(x, f) -> Int ! {nested} {{ let g = fn() {{ f() + 1 }}; g() + f() }}
  fn text(x) -> Int ! {text} {{ put(\"abc\") }}
  fn fails(x) -> Int ! {fails} {{ throw(\"four\") }}
}}
fn inner(body: () -> a ! {{Ask[Int], Ask[Int] | e}}) -> a ! {{Ask[Int] | e}} {{ handle body() {{ ask() => resume(1) }} }}
fn two(body: () -> a ! {{Ask[Int], Ask[Int] | e}}) -> a ! e {{ handle inner(body) {{ ask() => resume(100) }} }}
fn asks() -> Int ! {{Ask[Int], Ask[Int]}} {{ nested(0, fn() {{ ask() }}) }}
fn int(body: () -> a ! {{Put[Int] | e}}) -> a ! e {{ handle body() {{ put(n) => resume(n) }} }}
fn string(body: () -> a ! {{Put[String] | e}}) -> a ! e {{ handle body() {{ put(s) => resume(len(s)) }} }}
fn int_thrown(body: () -> Int ! {{Throw[Int] | e}}) -> Int ! e {{ handle body() {{ throw(n) => n }} }}
fn string_thrown(body: () -> Int ! {{Throw[String] | e}}) -> Int ! e {{ handle body() {{ throw(s) => len(s) }} }}
fn main() ! Console {{
  println(show(two(asks)))
  println(show(string(fn() {{ int(fn() {{ text(0) }}) }})))
  println(show(int(fn() {{ string(fn() {{ text(0) }}) }})))
  println(show(string_thrown(fn() {{ int_thrown(fn() {{ fails(0) }}) }})))
}}
"
        )
    };
    let want = "201\n3\n3\n4\n";
    prints(&program("{Ask[Int] | e}", "{Put[Int], Put[String]}", "{Throw[Int], Throw[String]}"), want);
    prints(&program("e", "Put[String]", "Throw[String]"), want);
}

/// A trait's method `m` with the effects `Ask[L]`, `Ping` and `Ask[R]`, an
/// impl for `Pair[a, b]` that is `method` and stands beside `beside`, and a
/// use at `Pair[Int, Int]`, where the two `Ask`s are one effect: 12 answers
/// the `Ask[L]`, 27 the `Ask[R]`, and 5 the `ping`.
fn at_equal_asks(method: &str, beside: &str) -> String {
    format!(
        "effect Ask[a] {{ ask() -> a }}
effect Ping {{ ping() -> Int }}
fn ask_of(x: t) -> t ! Ask[t] {{ ask() }}
struct Pair[a, b] {{ fst: a, snd: b }}
trait Two[p] {{ type L; type R; fn m(x: p, n: Int) -> String ! {{Ask[L], Ping, Ask[R]}} }}
{beside}
impl Two[Pair[a, b]] where Show[a], Show[b] {{ type L = a; type R = b
  {method}
}}
fn left(body: () -> String ! {{Ask[Int] | e}}) -> String ! e {{ handle body() {{ ask() => resume(12) }} }}
fn pings(body: () -> String ! {{Ping | e}}) -> String ! e {{ handle body() {{ ping() => resume(5) }} }}
fn right(body: () -> String ! {{Ask[Int] | e}}) -> String ! e {{ handle body() {{ ask() => resume(27) }} }}
fn use_m() -> String ! {{Ask[Int], Ping, Ask[Int]}} {{ m(Pair {{ fst: 1, snd: 2 }}, 3) }}
fn use_left() -> String ! {{Ping, Ask[Int]}} {{ left(use_m) }}
fn use_pings() -> String ! {{Ask[Int]}} {{ pings(use_left) }}
fn main() ! Console {{ println(right(use_pings)) }}
"
    )
}

/// The names of the functions that `src`'s impl methods `m` are compiled to.
fn functions_of_m(src: &str) -> Vec<String> {
    let c = ok(src);
    let p = ker::lower::lower_program(&c).unwrap_or_else(|ds| panic!("{:?}", ds.iter().map(|d| &d.message).collect::<Vec<_>>()));
    p.functions.iter().filter(|f| f.kind == ker::core_ir::FnKind::Method && f.name.contains("].m")).map(|f| f.name.clone()).collect()
}

const BOTH_ASKS: &str = "show(ask_of(x.snd)) ++ \"|\" ++ show(ask_of(x.fst))";

#[test]
fn a_method_that_reorders_its_traits_effects_is_one_function_whose_calls_of_itself_loop() {
    // The order in which the labels are written says nothing, also where two
    // of them turn out to be one effect.
    for row in ["{Ask[a], Ping, Ask[b]}", "{Ask[b], Ask[a], Ping}", "{Ping, Ask[b], Ask[a]}"] {
        let method = |attr: &str| format!("{attr}fn m(x: Pair[a, b], n: Int) -> String ! {row} {{ if n <= 0 {{ {BOTH_ASKS} }} else {{ m(x, n - 1) }} }}");
        for attr in ["", "@tco "] {
            let src = at_equal_asks(&method(attr), "");
            assert_eq!(functions_of_m(&src).len(), 1, "{row}: {:?}", functions_of_m(&src));
            prints(&src, "27|12\n");
        }
        // The same code in a function that the method calls.
        let own = format!("fn own(x: Pair[a, b], n: Int) -> String ! {row} where Show[a], Show[b] {{ if n <= 0 {{ {BOTH_ASKS} }} else {{ own(x, n - 1) }} }}");
        prints(&at_equal_asks("fn m(x, n) { own(x, n) }", &own), "27|12\n");
    }
}

#[test]
fn a_method_that_reorders_its_traits_effects_is_one_function_in_a_cycle_with_another() {
    let back = "fn back(x: Pair[a, b], n: Int) -> String ! {Ask[a], Ping, Ask[b]} where Show[a], Show[b] { m(x, n) }";
    let src = at_equal_asks(&format!("fn m(x: Pair[a, b], n: Int) -> String ! {{Ask[b], Ping, Ask[a]}} {{ if n <= 0 {{ {BOTH_ASKS} }} else {{ back(x, n - 1) }} }}"), back);
    assert_eq!(functions_of_m(&src).len(), 1, "{:?}", functions_of_m(&src));
    prints(&src, "27|12\n");
}

#[test]
fn a_method_that_leaves_out_an_effect_reaches_the_right_one_of_two_that_are_equal() {
    let (l, r, ping) = ("show(ask_of(x.fst))", "show(ask_of(x.snd))", "show(ping())");
    // Behind the `Ask` that a row leaves out, the other one is reached
    // through a second function.
    for (row, body, want, functions) in [
        ("{Ask[b]}", r.to_string(), "27\n", 2),
        ("{Ask[b], Ping}", format!("{r} ++ \"|\" ++ {ping}"), "27|5\n", 2),
        ("{Ping, Ask[b]}", format!("{r} ++ \"|\" ++ {ping}"), "27|5\n", 2),
        ("{Ask[b], Ask[a]}", format!("{r} ++ \"|\" ++ {l}"), "27|12\n", 1),
        ("{Ping, Ask[a]}", format!("{l} ++ \"|\" ++ {ping}"), "12|5\n", 1),
    ] {
        let src = at_equal_asks(&format!("fn m(x: Pair[a, b], n: Int) -> String ! {row} {{ {body} }}"), "");
        assert_eq!(functions_of_m(&src).len(), functions, "{row}: {:?}", functions_of_m(&src));
        prints(&src, want);
    }
}

#[test]
fn how_often_a_method_names_an_effect_of_its_trait_says_nothing() {
    // One time too many, in each place, and with every effect twice.
    for row in ["{Ask[b], Ask[a], Ask[a], Ping}", "{Ask[a], Ping, Ping, Ask[b]}", "{Ask[b], Ping, Ask[a], Ask[b], Ping, Ask[a]}"] {
        for (attr, body) in [("", BOTH_ASKS.to_string()), ("@tco ", format!("if n <= 0 {{ {BOTH_ASKS} }} else {{ m(x, n - 1) }}"))] {
            let src = at_equal_asks(&format!("{attr}fn m(x: Pair[a, b], n: Int) -> String ! {row} {{ {body} }}"), "");
            assert_eq!(functions_of_m(&src).len(), 1, "{row}: {:?}", functions_of_m(&src));
            prints(&src, "27|12\n");
        }
    }
    // The fields of a record in it, too, are written in any order.
    let src = "effect Ask[a] { ask() -> a }
fn ask_of(d: t) -> t ! Ask[t] { ask() }
struct Pair[a, b] { fst: a, snd: b }
trait Two[p] { type L; type R; fn m(x: p, n: Int) -> String ! {Ask[{k: Int, v: L}], Ask[{k: Int, v: R}]} }
impl Two[Pair[a, b]] where Show[a], Show[b] { type L = a; type R = b
  @tco fn m(x: Pair[a, b], n: Int) -> String ! {Ask[{v: b, k: Int}], Ask[{v: a, k: Int}]} {
    if n <= 0 { show(ask_of({ k: 0, v: x.snd }).v) ++ \"|\" ++ show(ask_of({ k: 0, v: x.fst }).v) } else { m(x, n - 1) }
  }
}
fn left(body: () -> String ! {Ask[{k: Int, v: Int}] | e}) -> String ! e { handle body() { ask() => resume({ k: 1, v: 12 }) } }
fn use_m() -> String ! {Ask[{k: Int, v: Int}], Ask[{k: Int, v: Int}]} { m(Pair { fst: 1, snd: 2 }, 3) }
fn use_left() -> String ! Ask[{k: Int, v: Int}] { left(use_m) }
fn main() ! Console { println(handle use_left() { ask() => resume({ k: 2, v: 27 }) }) }
";
    assert_eq!(functions_of_m(src).len(), 1, "{:?}", functions_of_m(src));
    prints(src, "27|12\n");
    // Fewer times than the trait, whose second `Ask` a callee still reaches.
    let program = |row: &str| {
        format!(
            "effect Ask[a] {{ ask() -> a }}
fn ask_of(x: t) -> t ! Ask[t] {{ ask() }}
fn second(x: a, y: b) -> b ! {{Ask[a], Ask[b]}} {{ ask_of(y) }}
trait T[a] {{ fn m(x: a, n: Int) -> Int ! {{Ask[Int], Ask[Int]}} }}
impl T[Int] {{ @tco fn m(x: Int, n: Int) -> Int ! {row} {{ if n <= 0 {{ second(x, x) }} else {{ m(x, n - 1) }} }} }}
fn use_m() -> Int ! {{Ask[Int], Ask[Int]}} {{ m(0, 3) }}
fn first(body: () -> Int ! {{Ask[Int] | e}}) -> Int ! e {{ handle body() {{ ask() => resume(7) }} }}
fn use_first() -> Int ! Ask[Int] {{ first(use_m) }}
fn main() ! Console {{ println(show(handle use_first() {{ ask() => resume(9) }})) }}
"
        )
    };
    for row in ["Ask[Int]", "{Ask[Int], Ask[Int]}", "{Ask[Int], Ask[Int], Ask[Int]}"] {
        let src = program(row);
        assert_eq!(functions_of_m(&src).len(), 1, "{row}: {:?}", functions_of_m(&src));
        prints(&src, "9\n");
    }
}

#[test]
fn a_call_that_asks_more_often_than_the_traits_row_goes_by_that_row() {
    // The third `Ask` of `third` finds no place of its own. Which handler
    // answers it is the same however often the method names the effect.
    let program = |row: &str| {
        format!(
            "effect Ask[a] {{ ask() -> a }}
fn ask_of(x: t) -> t ! Ask[t] {{ ask() }}
fn third(x: a, y: b, z: c) -> c ! {{Ask[a], Ask[b], Ask[c]}} {{ ask_of(z) }}
trait T[a] {{ fn m(x: a) -> Int ! Ask[Int] }}
impl T[Int] {{ fn m(x: Int) -> Int ! {row} {{ handle third(x, x, x) {{ ask() => resume(1) }} }} }}
fn main() ! Console {{ println(show(handle m(0) {{ ask() => resume(7) }})) }}
"
        )
    };
    // The first line names the source.
    let ir = |src: &str| match ker::lower::lower_program(&ok(src)) {
        Ok(p) => p.to_string().lines().skip(1).collect::<Vec<_>>().join("\n"),
        Err(ds) => panic!("{:?}", ds.iter().map(|d| &d.message).collect::<Vec<_>>()),
    };
    let (once, twice) = (program("Ask[Int]"), program("{Ask[Int], Ask[Int]}"));
    assert_eq!(ir(&once), ir(&twice));
    prints(&once, "1\n");
    prints(&twice, "1\n");
}

#[test]
fn a_method_that_leaves_out_one_of_two_equal_effects_is_entered_through_a_second_function() {
    // What is left between the two rows is the effect that is not named,
    // however often the others are.
    for row in ["{Ask[b]}", "{Ask[b], Ask[b]}", "{Ask[b], Ping, Ask[b]}"] {
        let src = at_equal_asks(&format!("fn m(x: Pair[a, b], n: Int) -> String ! {row} {{ show(ask_of(x.snd)) }}"), "");
        let names = functions_of_m(&src);
        assert_eq!(names.len(), 2, "{row}: {names:?}");
        assert!(names.iter().any(|n| n.ends_with("#body")), "{row}: {names:?}");
        prints(&src, "27\n");
    }
}

#[test]
fn the_row_a_method_writes_decides_what_its_body_throws() {
    // As in a function, an error becomes an `Error` where that is the only
    // `Throw` the row has, whatever others the trait's row has.
    let program = |row: &str| {
        format!(
            "type Low = Low(Int)
impl ToError[Low] {{ fn to_error(e) {{ error::new(\"low\") }} }}
trait Read[a] {{ fn read(x: a) -> Int ! {{Throw[Error], Throw[Low]}} }}
impl Read[Int] {{ fn read(x) -> Int ! {row} {{ let r: Result[Int, Low] = Err(Low(x)); r? }} }}
fn low(body: () -> Int ! {{Throw[Low] | e}}) -> Int ! e {{ handle body() {{ throw(l) => 1 }} }}
fn error(body: () -> Int ! {{Throw[Error] | e}}) -> Int ! e {{ handle body() {{ throw(e) => 2 }} }}
fn main() ! Console {{ println(show(error(fn() {{ low(fn() {{ read(1) }}) }}))) }}
"
        )
    };
    prints(&program("{Throw[Error], Throw[Low]}"), "1\n");
    prints(&program("Throw[Low]"), "1\n");
    prints(&program("Throw[Error]"), "2\n");
}

// ===========================================================================
// A built-in that runs a function finishes only if that function does:
// `isolate::run` and `par_map` carry the hidden `Diverge` of the function
// they are given, through a `Pure[e]` row (no effect but `Diverge`).

/// `src` run by the native back end (compiled to C).
fn run_native(src: &str) -> String {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("ker-pure-{}-{}", std::process::id(), n));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.ker");
    std::fs::write(&file, src).unwrap();
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_ker")).args(["run", "--native"]).arg(&file).output().expect("run ker");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(o.status.success(), "native run failed for:\n{src}\n{}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8_lossy(&o.stdout).into_owned()
}

/// Accepted, and both back ends print `want`.
fn prints(src: &str, want: &str) {
    assert_eq!(run_main(src), want, "evaluator:\n{src}");
    assert_eq!(run_native(src), want, "native:\n{src}");
}

const RUN_HELPERS: &str = "total fn two() -> Int { 2 }\nfn lp(again: Bool) -> Int { while again {}\n  1 }\nfn forever() -> Int ! Diverge { while true {}\n  1 }\n";

#[test]
fn isolate_run_finishes_only_if_its_thunk_does() {
    let iso = |thunk: &str| format!("match isolate::run({thunk}) {{ Ok(x) => x, Err(_) => 0 }}");
    // A thunk that may not terminate: the call may not either.
    rejects(&format!("{RUN_HELPERS}total fn hidden() -> Int {{ {} }}\ntotal fn invoke(k: () -> Int ! {{}}) -> Int {{ k() }}\nfn main() ! Console {{ println(show(invoke(hidden))) }}\n", iso("forever")), "E_DIVERGENCE");
    rejects(&format!("{RUN_HELPERS}total fn spin(again: Bool) -> Int {{ {} }}\n", iso("fn() { lp(again) }")), "E_DIVERGENCE");
    rejects(&format!("total fn spin(again: Bool) -> Int {{ {} }}\n", iso("fn() { while again {}\n  1 }")), "E_DIVERGENCE");
    rejects(&format!("total fn spin() -> Int {{\n  let k = fn() {{ while true {{}}\n  1 }}\n  {} }}\n", iso("k")), "E_DIVERGENCE");
    // A plain `fn` may isolate one, and then may not terminate itself.
    let plain = format!("{RUN_HELPERS}fn h() -> Int {{ {} }}\n", iso("fn() { lp(false) }"));
    ok(&plain);
    rejects(&format!("{plain}total fn t() -> Int {{ h() }}\n"), "E_DIVERGENCE");
    // A thunk that terminates keeps the call total, on both back ends.
    for (thunk, want) in [("fn() { 1 }", "1\n"), ("fn() { two() }", "2\n"), ("two", "2\n"), ("fn() { var s = 0\n  for y in [1, 2, 3] { s += y }\n  s }", "6\n")] {
        prints(&format!("{RUN_HELPERS}total fn t() -> Int {{ {} }}\nfn main() ! Console {{ println(show(t())) }}\n", iso(thunk)), want);
    }
}

#[test]
fn an_isolate_run_thunk_stays_pure() {
    let in_fn = |row: &str, thunk: &str| format!("{RUN_HELPERS}effect Ask {{ ask() -> Int }}\nfn t() -> Int ! {row} {{ match isolate::run({thunk}) {{ Ok(x) => x, Err(_) => 0 }} }}\n");
    // An effect inside the thunk is reported where it is performed.
    rejects(&in_fn("Console", "fn() { println(\"x\")\n  1 }"), "E_UNHANDLED_EFFECT");
    rejects(&in_fn("Sync", "fn() { shared::read(shared::new(1)) }"), "E_UNHANDLED_EFFECT");
    rejects(&in_fn("Ask", "fn() { ask() }"), "E_UNHANDLED_EFFECT");
    // A function value that performs one doesn't fit the thunk's type.
    let printer = "fn printer() -> Int ! Console { println(\"x\")\n  1 }\n";
    rejects(&format!("{printer}{}", in_fn("Console", "printer")), "E_EFFECT_MISMATCH");
    rejects("fn t(k: () -> Int ! Console) -> Int ! Console { match isolate::run(k) { Ok(x) => x, Err(_) => 0 } }\n", "E_EFFECT_MISMATCH");
    rejects("extern \"C\" { fn c_f() -> Int ! Foreign }\nfn t() -> Int ! {Foreign, Diverge} { match isolate::run(fn() { c_f() }) { Ok(x) => x, Err(_) => 0 } }\n", "E_UNHANDLED_EFFECT");
    rejects("extern \"C\" { fn c_f() -> Int ! Foreign }\nfn t() -> Int ! {Foreign, Diverge} { match isolate::run(c_f) { Ok(x) => x, Err(_) => 0 } }\n", "E_EFFECT_MISMATCH");
    // What it captures must still be `Send`.
    rejects("effect Ask { ctl ask() -> Int }\nfn main() ! Console {\n  let r = handle { ask() } { ask() => { let k = resume\n    match isolate::run(fn() { k(1) }) { Ok(x) => x, Err(_) => 0 } } }\n  println(show(r))\n}\n", "E_NOT_SEND");
}

#[test]
fn a_wrapper_passes_on_the_pure_bound() {
    let guarded = "fn guarded(f: () -> a ! e) -> Result[a, TrapInfo] ! e where Pure[e], Send[a], Send[() -> a ! e] { isolate::run(f) }\n";
    let use_it = |thunk: &str| format!("{guarded}total fn t() -> Int {{ match guarded({thunk}) {{ Ok(x) => x, Err(_) => 0 }} }}\nfn main() ! Console {{ println(show(t())) }}\n");
    prints(&use_it("fn() { 1 }"), "1\n");
    rejects(&use_it("fn() { while true {}\n  1 }"), "E_DIVERGENCE");
    rejects(&format!("{guarded}fn main() ! Console {{ let _ = guarded(fn() {{ println(\"x\")\n  1 }})\n  () }}\n"), "E_UNHANDLED_EFFECT");
    // A row with a real effect doesn't satisfy `Pure`.
    rejects(&format!("{guarded}fn u(k: () -> Int ! Console) -> Int ! Console {{ match guarded(k) {{ Ok(x) => x, Err(_) => 0 }} }}\n"), "E_EFFECT_MISMATCH");
    // Without the bound, the row parameter may hold any effect.
    let c = rejects(&guarded.replace("where Pure[e], ", "where "), "E_NOT_PURE");
    assert!(c.errors().any(|d| d.hint.as_deref() == Some("Add `where Pure[e]` to the signature.")), "{}", c.render());
    // An inferred wrapper's scheme asks for it too.
    rejects("fn wrap(f) { isolate::run(f) }\nfn main() ! Console { let _ = wrap(fn() { println(\"x\")\n  1 })\n  () }\n", "E_UNHANDLED_EFFECT");
    // `Pure` is sealed, like every built-in predicate.
    rejects("type Box = Box(Int)\nimpl Pure[Box] {}\n", "E_SEALED_TRAIT");
    rejects("type Box = Box(Int)\nimpl Send[Box] {}\n", "E_SEALED_TRAIT");
}

#[test]
fn an_inferred_wrapper_carries_its_thunks_diverge() {
    // The helper's row is its thunk's row, so it is total exactly when the
    // thunk is: refused from a `total fn` or an `assert` with one that may
    // not finish, accepted with one that does, and from a plain caller.
    let iso = "match isolate::run(h) { Ok(v) => v, Err(_) => 0 }";
    let helpers = [
        format!("fn w(h) {{ {iso} }}\n"),
        format!("fn w(h) {{ {} }}\n", iso.replace("run(h)", "run(fn() { h() })")),
        format!("fn w0(h) {{ {iso} }}\nfn w(h) {{ w0(h) + 0 }}\n"),
        format!("fn w(h) {{ println(\"a\")\n  {iso} }}\n"),
        format!("fn w(h) {{ let r = {iso}\n  println(\"a\")\n  r }}\n"),
    ];
    for w in &helpers {
        let row = if w.contains("println") { " ! Console" } else { "" };
        let total = |thunk: &str| format!("{RUN_HELPERS}{w}total fn t() -> Int{row} {{ w({thunk}) }}\nfn main() ! Console {{ println(show(t())) }}\n");
        rejects(&total("fn() { lp(false) }"), "E_DIVERGENCE");
        let want = if row.is_empty() { "2\n" } else { "a\n2\n" };
        prints(&total("fn() { two() }"), want);
        prints(&format!("{RUN_HELPERS}{w}fn t() -> Int{row} {{ w(fn() {{ lp(false) }}) }}\nfn main() ! Console {{ println(show(t())) }}\n"), &want.replace('2', "1"));
    }
    rejects(&format!("{RUN_HELPERS}{}fn t() -> Int {{ assert w(fn() {{ lp(false) }}) == 1\n  1 }}\n", helpers[0]), "E_IMPURE_CONTRACT");
    // A helper bound to a lambda, and one called inside a lambda.
    rejects(&format!("{RUN_HELPERS}total fn t() -> Int {{ let w = fn(h) {{ {iso} }}\n  w(fn() {{ lp(false) }}) }}\n"), "E_DIVERGENCE");
    rejects(&format!("{RUN_HELPERS}{}total fn t() -> Int {{ let g = fn() {{ w(fn() {{ lp(false) }}) }}\n  g() }}\n", helpers[0]), "E_DIVERGENCE");
    // The same through `par_map`.
    let pm = |f: &str| format!("{RUN_HELPERS}fn w(h, xs) {{ par_map(xs, h) }}\ntotal fn t() -> Int {{ len(w({f}, [1, 2])) }}\nfn main() ! Console {{ println(show(t())) }}\n");
    rejects(&pm("fn(x) { lp(false) }"), "E_DIVERGENCE");
    prints(&pm("fn(x) { x + two() }"), "2\n");
    // A parameter written without a row may diverge; `total` says it doesn't.
    let mine = |ty: &str| format!("total fn mine(t: {ty}) -> Int {{ match isolate::run(t) {{ Ok(v) => v, Err(_) => 0 }} }}\n");
    rejects(&mine("() -> Int"), "E_DIVERGENCE");
    prints(&format!("{}fn main() ! Console {{ println(show(mine(fn() {{ 3 }}))) }}\n", mine("total () -> Int")), "3\n");
    rejects(&format!("{RUN_HELPERS}{}fn f() -> Int {{ mine(fn() {{ lp(false) }}) }}\n", mine("total () -> Int")), "E_DIVERGENCE");
}

#[test]
fn a_closure_that_isolates_stays_open_to_other_effects() {
    // Its row carries the thunk's `Diverge` and nothing else, so it can
    // still stand where another effect is allowed.
    let logged = "fn logged(f: () -> Int ! {Console | e}) -> Int ! {Console | e} { println(\"go\")\n  f() }\n";
    let iso = |h: &str| format!("match isolate::run({h}) {{ Ok(v) => v, Err(_) => 0 }}");
    let main = |defs: &str, body: &str| format!("{RUN_HELPERS}{logged}{defs}fn main() ! Console {{ {body} }}\n");
    prints(&main("", &format!("let k = if true {{ fn() {{ {} }} }} else {{ fn() {{ println(\"x\")\n  2 }} }}\n  println(show(k()))", iso("fn() { 1 }"))), "1\n");
    prints(&main("", &format!("let k = fn() {{ {} }}\n  println(show(logged(k)))", iso("fn() { 1 }"))), "go\n1\n");
    prints(&main("", &format!("let h = fn() {{ 1 }}\n  let k = fn() {{ {} }}\n  println(show(logged(k)))", iso("h"))), "go\n1\n");
    prints(&main(&format!("fn mk2(n) {{ fn() {{ {} }} }}\n", iso("fn() { n + 1 }")), "println(show(logged(mk2(3))))"), "go\n4\n");
    prints(&main(&format!("fn mk(h) {{ fn() {{ {} }} }}\n", iso("h")), "println(show(logged(mk(fn() { 1 }))))"), "go\n1\n");
    let steps = "let fs = [parallel(fn(x) { x * x }), fn(xs) { println(\"n\")\n    xs }]\n  for f in fs { println(show(f([1, 2]))) }";
    prints(&main("fn parallel(f) { fn(xs) { par_map(xs, f) } }\n", steps), "[1, 4]\nn\n[1, 2]\n");
    let logged2 = "fn logged2(f: (() -> Int ! {Diverge}) -> Int ! {Console, Diverge | e}) -> Int ! {Console, Diverge | e} { println(\"go\")\n  f(fn() { 5 }) }\n";
    prints(&format!("{logged2}fn safe(h) {{ {} }}\nfn main() ! {{Console, Diverge}} {{ println(show(logged2(safe))) }}\n", iso("h")), "go\n5\n");
    // The same shapes with a thunk that may not finish, in total code.
    let total = |defs: &str, body: &str| format!("{RUN_HELPERS}{defs}total fn t() -> Int {{ {body} }}\n");
    rejects(&total(&format!("fn mk(h) {{ fn() {{ {} }} }}\n", iso("h")), "let k = mk(fn() { lp(false) })\n  k()"), "E_DIVERGENCE");
    rejects(&total(&format!("fn mk2(n: Bool) {{ fn() {{ {} }} }}\n", iso("fn() { lp(n) }")), "let k = mk2(false)\n  k()"), "E_DIVERGENCE");
    rejects(&total("fn parallel(f) { fn(xs) { par_map(xs, f) } }\n", "let p = parallel(fn(x) { lp(false) })\n  len(p([1]))"), "E_DIVERGENCE");
    rejects(&total(&format!("fn safe(h) {{ {} }}\nfn ap(w, h) {{ w(h) }}\n", iso("h")), "ap(safe, fn() { lp(false) })"), "E_DIVERGENCE");
    rejects(&total("", &format!("let k = fn() {{ {} }}\n  k()", iso("fn() { lp(false) }"))), "E_DIVERGENCE");
    // A closure whose thunk calls its own recursive group may not finish,
    // so it doesn't fit a total function type.
    let group = format!("fn a(n: Int) -> Int {{ if n <= 0 {{ 0 }} else {{ let k = mk(n)\n  k() }} }}\nfn mk(n) {{ fn() {{ {} }} }}\nfn need(f: total () -> Int) -> Int {{ f() }}\n", iso("fn() { a(n - 1) }"));
    rejects(&format!("{group}fn f(n: Int) -> Int {{ need(mk(n)) }}\n"), "E_EFFECT_MISMATCH");
    prints(&format!("{group}fn main() ! {{Console, Diverge}} {{ let k = mk(3)\n  println(show(k())) }}\n"), "0\n");
}

#[test]
fn par_map_is_total_when_its_callback_is() {
    let pm = |f: &str| format!("total fn sq(x: Int) -> Int {{ x * x }}\ntotal fn p(xs: Array[Int]) -> Array[Int] {{ par_map(xs, {f}) }}\nfn main() ! Console {{ println(show(p([1, 2, 3]))) }}\n");
    prints(&pm("fn(x) { 7 }"), "[7, 7, 7]\n");
    prints(&pm("fn(x) { sq(x) }"), "[1, 4, 9]\n");
    prints(&pm("sq"), "[1, 4, 9]\n");
    rejects(&pm("fn(x) { while true {}\n  x }"), "E_DIVERGENCE");
    rejects("fn main() ! Console { println(show(par_map([1], fn(x) { println(\"x\")\n  x }))) }\n", "E_UNHANDLED_EFFECT");
}

#[test]
fn a_pure_bound_crosses_a_package_interface() {
    let dir = std::env::temp_dir().join(format!("ker-pure-pkg-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let write = |p: &str, t: &str| {
        let p = dir.join(p);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, t).unwrap();
    };
    write("lib/ker.toml", "[package]\nname = \"lib\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n");
    // `guarded` states the bound; `run_it` reaches `isolate::run` through a
    // private helper whose row is inferred.
    write("lib/src/lib.ker", "pub total fn guarded(f: () -> a ! e) -> Result[a, TrapInfo] ! e where Pure[e], Send[a], Send[() -> a ! e] { isolate::run(f) }\nfn safe(h) { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } }\npub total fn run_it(f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] { safe(f) }\n");
    write("app/ker.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\nlib = { path = \"../lib\" }\n");
    let check = |thunk: &str| {
        write("app/src/main.ker", &format!("use lib\ntotal fn t() -> Int {{ match lib::guarded({thunk}) {{ Ok(x) => x, Err(_) => 0 }} + lib::run_it({thunk}) }}\nfn main() ! Console {{ println(show(t())) }}\n"));
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_ker")).args(["run", "."]).current_dir(dir.join("app")).output().expect("run ker");
        format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
    };
    assert_eq!(check("fn() { 1 }"), "2\n");
    let looping = check("fn() { while true {}\n  1 }");
    assert_eq!(looping.matches("-- DIVERGENCE").count(), 2, "{looping}");
    assert!(check("fn() { println(\"x\")\n  1 }").contains("UNHANDLED EFFECT"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_value_read_out_of_what_a_function_only_hands_back_is_a_part_of_what_it_was_given() {
    let t = "type Tr = Leaf | Node(Array[Tr])\n";
    let js = "type Js = Num(Int) | Obj(Dict[String, Js])\n";
    // Read with `for`, `map` by name and by lambda, `fold`, `let`, a dot-call
    // and a pipe, out of what a prelude or user function returns.
    ok(&format!("{t}total fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => {{ var n = 0\n for k in filter(ks, fn(q) {{ true }}) {{ n = n + depth(k) }}\n n }} }} }}\n"));
    ok(&format!("{t}total fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => 1 + sum(map(filter(ks, fn(q) {{ true }}), depth)) }} }}\n"));
    ok(&format!("{t}total fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => 1 + sum(map(filter(ks, fn(k) {{ true }}), fn(k) {{ depth(k) }})) }} }}\n"));
    ok(&format!("{t}total fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => fold(list::to_array(to_list(ks)), 0, fn(acc, k) {{ acc + depth(k) }}) }} }}\n"));
    ok(&format!("{t}total fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => {{ let q = filter(ks, fn(q) {{ true }})\n q.map(depth) |> sum() }} }} }}\n"));
    ok(&format!("{t}total fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => fold(array::enumerate(ks), 0, fn(acc, e) {{ let (i, k) = e\n acc + i + depth(k) }}) }} }}\n"));
    // Through a dictionary's entries and values, and `dict::map_values`,
    // whose summary reads its callback's argument out of the entries.
    ok(&format!("{js}impl Show[Js] {{ fn show(j) {{ match j {{ Num(n) => \"{{n}}\", Obj(d) => fold(d.entries(), \"\", fn(acc, e) {{ let (k, x) = e\n \"{{acc}}{{k}}:{{show(x)}}\" }}) }} }} }}\n"));
    ok(&format!("{js}impl Show[Js] {{ fn show(j) {{ match j {{ Num(n) => \"{{n}}\", Obj(d) => str::join(map(dict::values(d), show), \",\") }} }} }}\n"));
    ok(&format!("{js}impl Show[Js] {{ fn show(j) {{ match j {{ Num(n) => \"{{n}}\", Obj(d) => {{ let m = dict::map_values(d, show)\n str::join(dict::values(m), \",\") }} }} }} }}\n"));
    // An option read out of a call.
    ok(&format!("{t}total fn left(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => if len(ks) == 0 {{ 1 }} else {{ match option::filter(Some(ks[0]), fn(q) {{ true }}) {{ Some(k) => 1 + left(k), None => 1 }} }} }} }}\n"));
    // A literal array or tuple holds what its elements are.
    ok("type U = L | One(U)\nimpl Show[U] { fn show(u) { match u { L => \"l\", One(k) => { let kids = [k]\n str::join(kids.map(show), \",\") } } } }\n");
    ok(&format!("{t}total fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => {{ let p = (1, ks)\n sum(map(p.1, depth)) }} }} }}\n"));
}

#[test]
fn a_value_read_out_of_a_call_is_no_part_unless_the_callee_only_hands_back_what_it_is_given() {
    let t = "type Tr = Leaf | Node(Array[Tr])\n";
    // Not generic.
    rejects(&format!("{t}total fn wrap(xs: Array[Tr]) -> Array[Tr] {{ [Node(xs)] }}\ntotal fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => sum(map(wrap(ks), depth)) }} }}\n"), "E_NOT_TOTAL");
    // A callback that returns `a`.
    rejects(&format!("{t}total fn grow(xs: Array[a], mk: total (Array[a]) -> a) -> Array[a] {{ [mk(xs)] }}\ntotal fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => sum(map(grow(ks, fn(ys) {{ Node(ys) }}), depth)) }} }}\n"), "E_NOT_TOTAL");
    // The whole value, an argument that is no part, a fresh cell above `a`.
    let pick = "total fn pick(xs: Array[a]) -> Array[a] { xs }\n";
    rejects(&format!("{t}total fn same(x: a) -> a {{ x }}\ntotal fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => depth(same(t)) }} }}\n"), "E_NOT_TOTAL");
    rejects(&format!("{t}{pick}total fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => depth(pick([t])[0]) }} }}\n"), "E_NOT_TOTAL");
    rejects(&format!("{t}total fn pair(p: (Int, Tr)) -> Int {{ match p {{ (_, Leaf) => 0, (n, Node(ks)) => pair(array::enumerate([p.1])[0]) }} }}\n"), "E_NOT_TOTAL");
    // A value read out of a function value or a cell is no part of anything.
    rejects("struct Lazy[a] { thunk: total () -> a }\ntype Tr = Leaf | Node(Lazy[Tr])\ntotal fn force(l: Lazy[a]) -> a { (l.thunk)() }\ntotal fn depth(t: Tr) -> Int { match t { Leaf => 0, Node(l) => 1 + depth(force(l)) } }\n", "E_NOT_TOTAL");
    rejects("type Tr = Leaf | Node(Shared[Tr])\ntotal fn depth(t: Tr) -> Int ! Sync { match t { Leaf => 0, Node(c) => 1 + depth(shared::read(c)) } }\n", "E_NOT_TOTAL");
    // A bound whose method takes a callback on `a`: the impl hands it a tree
    // it built.
    rejects(&format!("{t}trait Parts[a] {{ total fn parts(x: a, init: b, f: total (b, a) -> b) -> b }}\nimpl Parts[Tr] {{ total fn parts(x: Tr, init: b, f: total (b, Tr) -> b) -> b {{ f(init, Node([x])) }} }}\ntotal fn collect(xs: Array[a]) -> Array[a] where Parts[a] {{ fold(xs, [], fn(acc, x) {{ parts(x, acc, fn(a2, y) {{ push(a2, y) }}) }}) }}\ntotal fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => 1 + sum(map(collect(ks), depth)) }} }}\n"), "E_NOT_TOTAL");
    // A callback whose row mentions `a`, handled by the callee.
    rejects(&format!("{t}effect Yield[a] {{ yield(x: a) -> Unit }}\ntotal fn gather(xs: Array[a], f: total (a) -> Unit ! {{Yield[a]}}) -> Array[a] {{ handle {{ for x in xs {{ f(x) }}\n [] }} {{ yield(y) => push(resume(()), y) }} }}\ntotal fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => 1 + sum(map(gather(ks, fn(k) {{ yield(Node([k])) }}), depth)) }} }}\n"), "E_NOT_TOTAL");
}

#[test]
fn a_function_that_can_make_a_value_from_a_type_hands_back_no_part() {
    let t = "type Tr = Leaf | Node(Array[Tr])\n";
    let walk = |fab: &str| format!("{t}{fab}total fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => {{ var n = 0\n for k in fab(ks) {{ n = n + depth(k) }}\n n }} }} }}\n");
    // A tensor's elements, at any element type, directly or through a
    // helper or a function that is only mentioned.
    let zeros = "total fn zeros2() -> Array[b] { let z: Tensor[b, Fin[2]] = tensor::zeros()\n tensor::to_array(z) }\n";
    rejects(&walk("total fn fab(xs: Array[a]) -> Array[a] { let z: Tensor[a, Fin[2]] = tensor::zeros()\n tensor::to_array(z) }\n"), "E_NOT_TOTAL");
    rejects(&walk(&format!("{zeros}total fn fab(xs: Array[a]) -> Array[a] {{ zeros2() }}\n")), "E_NOT_TOTAL");
    rejects(&walk(&format!("{zeros}total fn fab(xs: Array[a]) -> Array[a] {{ let f = zeros2\n xs }}\n")), "E_NOT_TOTAL");
    // Shaped like the prelude's device run: handles in, an effect that does
    // not mention `a`, an array of `a` out that it was not given.
    rejects(&walk("type E = E\ntotal fn fab(xs: Array[a]) -> Array[a] ! Throw[E] { if len(xs) < 0 { throw(E) } else { let z: Tensor[a, Fin[1]] = tensor::zeros()\n tensor::to_array(z) } }\n").replace("-> Int {", "-> Int ! Throw[E] {"), "E_NOT_TOTAL");
    // A bound whose method can hand back a type variable of its own, which
    // an impl makes with a tensor: impls are not read, so the method's type
    // at the use decides.
    rejects(&walk("trait Conv[b] { total fn conv(x: b) -> Array[c] }\nimpl Conv[Int] { total fn conv(x: Int) -> Array[c] { let z: Tensor[c, Fin[1]] = tensor::zeros()\n tensor::to_array(z) } }\ntotal fn fab2(xs: Array[a], n: b) -> Array[a] where Conv[b] { conv(n) }\ntotal fn fab(xs: Array[a]) -> Array[a] { fab2(xs, 1) }\n"), "E_NOT_TOTAL");
    // The same walk through a standard-library function that only hands
    // back what it is given finishes.
    ok(&walk("").replace("fab(ks)", "filter(ks, fn(q) { true })"));
}

#[test]
fn a_function_value_bound_in_one_run_of_a_local_function_is_not_the_one_another_run_calls() {
    let n = "type N = Z | S(N)\n";
    // The outer run's `inner` captures the whole argument, whichever order
    // the calls come in, also through a callee's summary.
    rejects(&format!("{n}total fn count(n: N) -> Int {{\n total fn visit(m: N) -> Int {{\n let inner = fn() {{ count(m) }}\n match m {{ Z => 0, S(k) => visit(k) + inner() }} }}\n visit(n) }}\n"), "E_NOT_TOTAL");
    rejects(&format!("{n}total fn count(n: N) -> Int {{\n total fn visit(m: N) -> Int {{\n let inner = fn() {{ count(m) }}\n match m {{ Z => 0, S(k) => inner() + visit(k) }} }}\n visit(n) }}\n"), "E_NOT_TOTAL");
    rejects(&format!("{n}total fn each(n: N, cb: total (N) -> Int) -> Int {{\n total fn visit(m: N) -> Int {{\n let inner = fn() {{ cb(m) }}\n match m {{ Z => 0, S(k) => visit(k) + inner() }} }}\n visit(n) }}\ntotal fn count(n: N) -> Int {{ 1 + each(n, count) }}\n"), "E_NOT_TOTAL");
    // Bound where it captures only a part, it is called on that part.
    ok(&format!("{n}total fn count(n: N) -> Int {{\n total fn visit(m: N) -> Int {{\n match m {{ Z => 0, S(k) => {{ let inner = fn() {{ count(k) }}\n visit(k) + inner() }} }} }}\n visit(n) }}\n"));
}

#[test]
fn a_call_through_a_block_or_an_ascription_is_not_a_direct_call() {
    // No `decreases` measure is checked on it, so a measure cannot justify it.
    rejects("total fn f(n: Int) -> Int decreases n {\n if n <= 0 { 0 } else { 1 + { f }(n) } }\n", "E_NOT_TOTAL");
    rejects("total fn f(n: Int) -> Int decreases n {\n if n <= 0 { 0 } else { 1 + (f: (Int) -> Int ! {})(n) } }\n", "E_NOT_TOTAL");
    // On a strict part, it is structural recursion all the same.
    ok("type N = Z | S(N)\ntotal fn f(n: N) -> Int { match n { Z => 0, S(k) => 1 + { f }(k) } }\ntotal fn g(n: N) -> Int { match n { Z => 0, S(k) => 1 + (g: (N) -> Int ! {})(k) } }\n");
}

#[test]
fn a_callback_a_bound_method_is_handed_directly_or_inside_a_tuple_or_a_struct_may_be_called_on_anything() {
    let n = "type N = Z | S(N)\n";
    // The impl calls it on a value it built, wherever in the method's
    // parameters it sits.
    let visit = |k: &str, arg: &str, call: &str| format!("{n}struct Hook[t] {{ run: total (t) -> Int }}\ntrait Visit[a] {{ total fn visit(x: a, k: {k}) -> Int }}\nimpl Visit[N] {{ total fn visit(x, k) {{ {call}(S(x)) }} }}\ntotal fn helper(x: a, f: total (a) -> Int) -> Int where Visit[a] {{ visit(x, {arg}) }}\ntotal fn count(n: N) -> Int {{ match n {{ Z => 0, S(k) => 1 + helper(k, fn(q) {{ count(q) }}) }} }}\n");
    rejects(&visit("total (a) -> Int", "fn(y) { f(y) }", "k"), "E_NOT_TOTAL");
    rejects(&visit("(total (a) -> Int, Int)", "(fn(y) { f(y) }, 0)", "(k.0)"), "E_NOT_TOTAL");
    rejects(&visit("Hook[a]", "Hook { run: fn(y) { f(y) } }", "(k.run)"), "E_NOT_TOTAL");
}

#[test]
fn a_field_of_a_record_with_an_open_row_is_no_part_of_what_the_record_was_built_from() {
    let n = "type N = Z | S(N)\ntotal fn pair(x: a, y: b) -> {x: a, y: b} { {x: x, y: y} }\ntotal fn use_y(p: {x: N, y: N}, f: (N) -> Int ! {}) -> Int { f(p.y) }\n";
    // Narrowed to an open row, the record's other fields are not known.
    rejects(&format!("{n}total fn narrow(p: {{x: a | r}}) -> {{x: a | r}} {{ p }}\ntotal fn count(n: N) -> Int {{ match n {{ Z => 0, S(k) => 1 + use_y(narrow(pair(k, k)), count) }} }}\n"), "E_NOT_TOTAL");
    // Closed, each field is what it was built from: the whole value, or a
    // part.
    rejects(&format!("{n}total fn count(n: N) -> Int {{ match n {{ Z => 0, S(k) => 1 + use_y({{x: k, y: n}}, count) }} }}\n"), "E_NOT_TOTAL");
    ok(&format!("{n}total fn count(n: N) -> Int {{ match n {{ Z => 0, S(k) => 1 + use_y({{x: k, y: k}}, count) }} }}\n"));
}

#[test]
fn a_value_a_supertrait_method_hands_back_is_no_part_of_what_it_was_given() {
    let n = "type N = Z | S(Array[N])\ntrait Base[t] { total fn make(xs: t) -> t }\ntrait Child[t] : Base[t] { total fn dummy(x: t) -> Int }\nimpl Base[Array[a]] { total fn make(xs) { let z: Tensor[a, Fin[2]] = tensor::zeros()\n tensor::to_array(z) } }\nimpl Child[Array[a]] { total fn dummy(x) { 0 } }\n";
    let count = "total fn g(xs: Array[a]) -> Array[a] { via(xs) }\ntotal fn count(n: N) -> Int { match n { Z => 0, S(ks) => 1 + sum(map(g(ks), count)) } }\n";
    // Through the bound's own trait or through the trait it extends: the
    // impl makes the elements it hands back.
    rejects(&format!("{n}total fn via(x: t) -> t where Child[t] {{ make(x) }}\n{count}"), "E_NOT_TOTAL");
    rejects(&format!("{n}total fn via(x: t) -> t where Base[t] {{ make(x) }}\n{count}"), "E_NOT_TOTAL");
}

#[test]
fn a_field_read_by_its_label_out_of_a_record_is_what_the_record_holds_there() {
    let n = "type N = Z | S(N)\n";
    let show = |arm: &str| format!("{n}impl Show[N] {{ fn show(n) {{ match n {{ Z => \"z\", S(k) => {arm} }} }} }}\n");
    // Out of a literal, by a field or by a pattern.
    ok(&show("\"s\" ++ show({v: k}.v)"));
    ok(&show("{ let {v} = {v: k}\n \"s\" ++ show(v) }"));
    ok(&show("\"s\" ++ show({kids: k, n: 1}.kids)"));
    ok("type R = R({ v: Int, next: Option[R] })\ntotal fn depth(r: R) -> Int { match r { R(row) => { let { v, next } = row; match next { None => 1, Some(m) => 1 + depth(m) } } } }\n");
    // The record holds the whole value there.
    rejects(&show("\"s\" ++ show({v: n}.v)"), "E_DIVERGENCE");
    rejects(&show("{ let {v} = {v: n}\n \"s\" ++ show(v) }"), "E_DIVERGENCE");
}

#[test]
fn a_structural_instance_runs_the_target_on_parts_of_what_its_operands_hold() {
    let t = "type Tr = Leaf(Int) | Node(Array[Tr])\n";
    let eq = |arm: &str| format!("{t}impl Eq[Tr] {{ fn eq(a, b) {{ match (a, b) {{ (Leaf(x), Leaf(y)) => x == y, (Node(xs), Node(ys)) => {arm}, _ => false }} }} }}\n");
    let show = |arm: &str| format!("{t}impl Show[Tr] {{ fn show(t) {{ match t {{ Leaf(n) => \"{{n}}\", Node(ks) => {arm} }} }} }}\n");
    // A value made of parts, by a function that only hands back what it is
    // given, a literal or a constructor, beside scalars and other data types.
    ok(&eq("filter(xs, fn(k) { true }) == filter(ys, fn(k) { true })"));
    ok(&eq("array::enumerate(xs) == array::enumerate(ys)"));
    ok(&eq("(xs, 1) == (ys, 1)"));
    ok(&eq("[xs] == [ys]"));
    ok(&show("\"N\" ++ show(filter(ks, fn(k) { true }))"));
    ok(&show("\"N{(1, ks)}\""));
    ok(&show("if len(ks) == 0 { \"n\" } else { \"n\" ++ show((1, option::filter(Some(ks[len(ks) - 1]), fn(q) { true }))) }"));
    // The operands themselves, a value a function made, and a container
    // holding the whole value are not parts.
    rejects(&eq("[a] == [b]"), "E_DIVERGENCE");
    rejects(&show("\"N{(1, t)}\""), "E_DIVERGENCE");
    rejects(&format!("{t}total fn pad(xs: Array[a]) -> Array[(Tr, a)] {{ map(xs, fn(x) {{ (Node([Leaf(0), Leaf(0)]), x) }}) }}\nimpl Eq[Tr] {{ fn eq(a, b) {{ match (a, b) {{ (Leaf(x), Leaf(y)) => x == y, (Node(xs), Node(ys)) => pad(xs) == pad(ys), _ => false }} }} }}\n"), "E_DIVERGENCE");
    // A value rebuilt from a part has the impl's own type: the instance
    // runs the target on it, and it is as large as what it was built from.
    rejects("type Box[t] = Box(t)\nimpl Show[Box[t]] where Show[t] { fn show(b) { match b { Box(y) => show([Box(y)]) } } }\n", "E_DIVERGENCE");
    rejects("type Box[t] = Box(t)\ntotal fn rebox(b: Box[a]) -> Box[a] { match b { Box(y) => Box(y) } }\nimpl Show[Box[t]] where Show[t] { fn show(b) { \"{[rebox(b)]}\" } }\n", "E_DIVERGENCE");
}

#[test]
fn a_container_a_callee_builds_is_no_part_of_what_it_was_given() {
    let t = "type Tr = Leaf | Node(Array[Tr])\n";
    // `each2` calls `f` on a strict part of the pair, which is `ks` itself,
    // not a part of it.
    let each2 = "total fn each2(p: (Array[a], Array[a]), f: total (Array[a]) -> Int) -> Int { f(p.0) }\n";
    rejects(&format!("{t}{each2}total fn twice(xs: Array[a]) -> (Array[a], Array[a]) {{ (xs, xs) }}\ntotal fn forest(ks: Array[Tr]) -> Int {{ if len(ks) == 0 {{ 0 }} else {{ each2(twice(ks), forest) }} }}\n"), "E_NOT_TOTAL");
    rejects(&format!("{t}{each2}total fn forest(ks: Array[Tr]) -> Int {{ if len(ks) == 0 {{ 0 }} else {{ each2((ks, ks), forest) }} }}\n"), "E_NOT_TOTAL");
    // Its elements are parts.
    ok(&format!("{t}total fn each(xs: Array[a], f: total (a) -> Int) -> Int {{ var n = 0\n for x in xs {{ n = n + f(x) }}\n n }}\ntotal fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => 1 + each(filter(ks, fn(q) {{ true }}), depth) }} }}\n"));
}

#[test]
fn a_value_of_a_type_with_no_variable_beside_the_parts_is_passed_over_unless_it_can_hold_the_impls_own_type() {
    let t = "type Tr = Leaf(Int) | Node(Array[Tr])\n";
    let eq = |arm: &str| format!("{t}impl Eq[Tr] {{ fn eq(a, b) {{ match (a, b) {{ (Leaf(x), Leaf(y)) => x == y, (Node(xs), Node(ys)) => {arm}, _ => false }} }} }}\n");
    let show = |arm: &str| format!("{t}impl Show[Tr] {{ fn show(t) {{ match t {{ Leaf(n) => \"{{n}}\", Node(ks) => {arm} }} }} }}\n");
    // A count, a string, a sum or a choice computed beside the kids is a
    // fresh scalar, which no `Tr` impl runs on.
    ok(&eq("(len(xs), xs) == (len(ys), ys)"));
    ok(&eq("{n: len(xs), kids: xs} == {n: len(ys), kids: ys}"));
    ok(&eq("[(\"n\" ++ \"x\", xs)] == [(\"n\" ++ \"x\", ys)]"));
    ok(&show("\"N{(len(ks), ks)}\""));
    ok(&show("{ let n = len(ks)\n \"N{(n, ks)}\" }"));
    ok(&show("{ var s = \"N\"\n for (i, k) in array::enumerate(ks) { s = s ++ \"{(i + 1, k)}\" }\n s }"));
    ok(&show("show((if len(ks) > 1 { 1 } else { 0 }, ks))"));
    // Beside the whole value, or holding a `Tr` that was built: the impl
    // runs on it.
    rejects(&show("\"N{(len(ks), t)}\""), "E_DIVERGENCE");
    rejects(&eq("(len(xs), a) == (len(ys), b)"), "E_DIVERGENCE");
    rejects(&show("{ let m = Node(ks)\n \"N{(m, 1)}\" }"), "E_DIVERGENCE");
    rejects(&show("show((len(ks), [Node(ks)]))"), "E_DIVERGENCE");
    rejects(&format!("{t}fn grow(ks: Array[Tr]) -> Array[Tr] {{ [Node(ks)] }}\nimpl Show[Tr] {{ fn show(t) {{ match t {{ Leaf(n) => \"{{n}}\", Node(ks) => show((len(ks), grow(ks))) }} }} }}\n"), "E_DIVERGENCE");
}

#[test]
fn a_constructor_with_no_field_holds_no_value_beside_the_parts() {
    let n = "type N = Z | S(N)\ntype L[a] = Nil | Cons(a, L[a])\n";
    let show = |arg: &str| format!("{n}impl Show[N] {{ fn show(x) {{ match x {{ Z => \"Z\", S(k) => \"S\" ++ show({arg}) }} }} }}\n");
    ok(&show("Cons(k, Nil)"));
    ok(&show("(k, [])"));
    ok(&show("Cons(k, Cons(k, Nil))"));
    // What else stands beside the parts still counts.
    rejects(&show("Cons(S(k), Nil)"), "E_DIVERGENCE");
    rejects(&show("Cons(k, Cons(x, Nil))"), "E_DIVERGENCE");
    rejects(&show("(x, [])"), "E_DIVERGENCE");
}

#[test]
fn a_data_type_holding_itself_at_other_arguments_is_not_known_under_a_structural_instance() {
    let n = "type N = Z | S(N)\n";
    // A regular recursive wrapper holds only what it holds at the top.
    ok(&format!("{n}type L[a] = Nil | Cons(a, L[a])\nimpl Show[N] {{ fn show(x) {{ match x {{ Z => \"Z\", S(k) => \"S\" ++ show(Cons(k, Nil)) }} }} }}\n"));
    // One that holds itself at a larger argument is refused, and at once.
    rejects(&format!("{n}type Nest[a] = Flat(a) | Deep(Nest[Array[a]])\nimpl Show[N] {{ fn show(x) {{ match x {{ Z => \"Z\", S(k) => \"S\" ++ show(Flat(k)) }} }} }}\n"), "E_DIVERGENCE");
}

#[test]
fn a_row_variable_a_bound_names_costs_like_a_type_variable() {
    // The impl `bump` runs at is chosen by the record's fields, so it can make an `N`.
    rejects(
        "type N = Z | S(N)\ntype W[t] = W(t)\ntrait Bump[t] { total fn bump(p: t) -> t }\nimpl Bump[W[{x: Int, y: N}]] { total fn bump(p) { let W(q) = p; W({x: 0, y: S(q.y)}) } }\ntotal fn via(p: {x: Int | r}) -> {x: Int | r} where Bump[W[{x: Int | r}]] { let W(q) = bump(W(p)); q }\ntotal fn g(k: a) -> a where Bump[W[{x: Int, y: a}]] { via({x: 0, y: k}).y }\ntotal fn count(n: N) -> Int { match n { Z => 0, S(k) => 1 + count(g(k)) } }\n",
        "E_NOT_TOTAL",
    );
}

#[test]
fn a_long_chain_of_calls_each_given_the_last_result_many_times_checks() {
    let step = "  let p = pick(k, p, p, p, p, p, p, p, p)\n".repeat(15);
    ok(&format!("total fn pick(x: a, y: b, z: c, w: d, v: e, u: f, t: g, s: h, r: i) -> Option[a] {{ Some(x) }}\ntotal fn apply(x: a, k: total (a) -> Int) -> Int {{ k(x) }}\ntype N = Z | S(N)\ntotal fn count(n: N) -> Int {{\n match n {{ Z => 0, S(k) => {{\n  let p = Some(k)\n{step}  apply(p, fn(_) {{ count(k) }})\n }} }}\n}}\n"));
}

#[test]
fn a_trusted_built_in_given_a_function_inside_its_argument_is_no_proof_that_only_parts_come_back() {
    // `debug_trace` runs `Show` at its argument's type, and that impl calls the function it is handed on a value it made.
    rejects("type N = Z | S(N)\ntype Hook[t] = Hook(t, total (t) -> Int)\nimpl Show[Hook[N]] { total fn show(h) { let Hook(x, f) = h; show(f(S(x))) } }\ntotal fn helper(x: a, f: total (a) -> Int) -> Int where Show[Hook[a]] {\n  let h = debug_trace(\"call\", Hook(x, fn(y) { f(y) }))\n  0\n}\ntotal fn count(n: N) -> Int { match n { Z => 0, S(k) => 1 + helper(k, fn(q) { count(q) }) } }\n", "E_NOT_TOTAL");
}

#[test]
fn a_generic_function_named_at_a_type_holding_a_function_is_no_proof_that_only_parts_come_back() {
    let head = "type N = Z | S(N)\ntype Hook[t] = Hook(t, total (t) -> Int)\nimpl Show[Hook[N]] { total fn show(h) { let Hook(x, f) = h; show(f(S(x))) } }\n";
    let count = "total fn count(n: N) -> Int { match n { Z => 0, S(k) => 1 + len(helper(k, fn(q) { count(q) })) } }\n";
    // `render` shows plain data where it is written, and a value holding a function where `helper` names it.
    rejects(&format!("{head}total fn render(v: b) -> String where Show[b] {{ show(v) }}\ntotal fn helper(x: a, f: total (a) -> Int) -> String where Show[Hook[a]] {{ render(Hook(x, fn(y) {{ f(y) }})) }}\n{count}"), "E_NOT_TOTAL");
    rejects(&format!("{head}total fn helper(x: a, f: total (a) -> Int) -> String where Show[Hook[a]] {{\n  total fn render(v: b) -> String where Show[b] {{ show(v) }}\n  render(Hook(x, fn(y) {{ f(y) }}))\n}}\n{count}"), "E_NOT_TOTAL");
}

#[test]
fn what_a_standard_library_function_hands_back_is_followed_and_what_a_programs_own_copy_hands_back_is_not() {
    let t = "type Tr = Leaf | Node(Array[Tr])\n";
    let depth = |sel: &str| format!("{t}total fn keep(xs: Array[a], f: (a) -> Bool ! e) -> Array[a] ! e {{ keep_from(xs, f, 0, []) }}\ntotal fn keep_from(xs: Array[a], f: (a) -> Bool ! e, i: Int, acc: Array[a]) -> Array[a] ! e\n  requires i >= 0\n  decreases len(xs) - i\n{{ if i >= len(xs) {{ acc }} else {{ keep_from(xs, f, i + 1, if f(xs[i]) {{ push(acc, xs[i]) }} else {{ acc }}) }} }}\ntotal fn depth(t: Tr) -> Int {{ match t {{ Leaf => 0, Node(ks) => 1 + sum(map({sel}(ks, fn(q) {{ true }}), fn(k) {{ depth(k) }})) }} }}\n");
    ok(&depth("filter"));
    rejects(&depth("keep"), "E_NOT_TOTAL");
}

#[test]
fn a_recursive_local_function_sees_the_local_functions_declared_before_it() {
    let n = "type N = Z | S(N)\n";
    let count = |body: &str| format!("{n}total fn count(n: N, base: Int) -> Int {{\n{body}\n}}\n");
    // A sibling it calls, one that reads the enclosing function's parameter, one two blocks out, and one inside it that calls it back on a part.
    ok(&count("  total fn weight(x: Int) -> Int { x + 1 }\n  total fn visit(m: N) -> Int { match m { Z => weight(0), S(k) => 1 + visit(k) } }\n  visit(n)"));
    ok(&count("  total fn weight(x: Int) -> Int { x + base }\n  total fn visit(m: N) -> Int { match m { Z => 0, S(k) => weight(visit(k)) } }\n  visit(n)"));
    ok("total fn sumto(n: Int) -> Int {\n  total fn inc(x: Int) -> Int { x + 1 }\n  total fn go(i: Int, acc: Int) -> Int decreases i { if i <= 0 { acc } else { go(i - 1, inc(acc)) } }\n  go(n, 0)\n}\n");
    ok(&count("  total fn weight(x: Int) -> Int { x + 1 }\n  let r = {\n    let q = {\n      total fn visit(m: N) -> Int { match m { Z => weight(0), S(k) => 1 + visit(k) } }\n      visit(n)\n    }\n    q\n  }\n  r"));
    ok(&count("  total fn even(m: N) -> Int {\n    total fn odd(j: N) -> Int { match j { Z => 0, S(k) => 1 + even(k) } }\n    match m { Z => 0, S(k) => 1 + odd(k) }\n  }\n  even(n)"));
    // A sibling that calls it on the whole argument, one that grows the argument, and one that hands back the enclosing function's parameter.
    rejects(&count("  total fn again(f: total (N) -> Int, x: N) -> Int { f(x) }\n  total fn visit(m: N) -> Int { match m { Z => 0, S(k) => 1 + again(visit, m) } }\n  visit(n)"), "E_NOT_TOTAL");
    rejects(&count("  total fn grow(x: N) -> N { S(x) }\n  total fn visit(m: N) -> Int { match m { Z => 0, S(k) => 1 + visit(grow(k)) } }\n  visit(n)"), "E_NOT_TOTAL");
    rejects(&count("  total fn same() -> N { n }\n  total fn visit(m: N) -> Int { match m { Z => 0, S(k) => 1 + visit(same()) } }\n  visit(n)"), "E_NOT_TOTAL");
}

#[test]
fn a_value_of_a_type_reached_along_many_paths_beside_the_parts_checks_at_once() {
    // Each type holds the next twice: 2^28 paths to the last, each asked about once.
    let mut src = String::from("type Tr = Leaf | Node(Array[Tr])\n");
    for i in 0..28 {
        src += &format!("type T{i} = T{i}(T{j}, T{j})\n", j = i + 1);
    }
    src += "type T28 = T28\ntotal fn t28() -> T28 { T28 }\n";
    for i in (0..28).rev() {
        src += &format!("total fn t{i}() -> T{i} {{ let x = t{j}(); T{i}(x, x) }}\n", j = i + 1);
    }
    src += "impl Eq[Tr] { fn eq(a, b) { match (a, b) { (Node(xs), Node(ys)) => [(xs, t0())] == [(ys, t0())], (Leaf, Leaf) => true, _ => false } } }\n";
    ok(&src);
}

#[test]
fn a_value_held_twice_by_each_value_around_it_is_asked_about_once() {
    // Each `let` holds the last twice through one type variable: 2^30 paths to the children.
    let mut src = String::from("type Tr = Leaf | Node(Array[Tr])\ntype D[a] = D(a, a)\nimpl Show[Tr] { fn show(t) { match t { Leaf => \".\", Node(ks) => {\n let p0 = D(ks, ks)\n");
    for i in 1..30 {
        src += &format!(" let p{i} = D(p{j}, p{j})\n", j = i - 1);
    }
    ok(&(src.clone() + " show(p29)\n} } } }\n"));
    // And the value itself among them is found.
    rejects(&(src + " show(D(p29, D(p29, [t])))\n} } } }\n"), "E_DIVERGENCE");
}

/// Whether a function may run forever is settled twice: before types are
/// known and after, when a walk over the children with `for` is seen to
/// finish and a dot-call is seen to call back. A function that changes
/// between the two has the effect it ends up with, and whatever holds it
/// compiles: a type with an effect parameter, or a generic function's
/// inferred result.
#[test]
fn a_function_whose_divergence_is_settled_once_types_are_known_is_held_by_any_value() {
    let head = "type Tree = Leaf | Node(Array[Tree])\n\
fn size(t: Tree) -> Int { match t { Leaf => 1, Node(ks) => { var n = 1; for k in ks { n = n + size(k) }; n } } }\n";
    for (decls, call) in [
        ("struct Visitor[e] { visit: (Tree) -> Int ! e }\n", "let v = Visitor { visit: size }; println(show((v.visit)(two)))"),
        ("fn pair(x: a) { (x, size) }\n", "let p = pair(1); println(show((p.1)(two)))"),
        ("fn later(x: a) { fn(t: Tree) { size(t) + 0 } }\n", "let f = later(1); println(show(f(two)))"),
        ("fn some(x: a) { Some((x, size)) }\n", "match some(1) { Some(p) => println(show((p.1)(two))), None => println(\"none\") }"),
        ("fn list(x: a) { [size] }\n", "let fs = list(1); println(show((fs[0])(two)))"),
        ("struct Cb[e] { f: (Tree) -> Int ! e }\nfn wrap(x: a) { (x, Cb { f: size }) }\n", "let p = wrap(1); println(show((p.1.f)(two)))"),
        ("fn rec(x: a) { { v: x, f: size } }\n", "let p = rec(1); println(show((p.f)(two)))"),
    ] {
        let src = format!("{head}{decls}fn main() ! Console {{ let two = Node([Leaf, Leaf]); {call} }}\n");
        assert_eq!(run_main(&src), "3\n", "{src}");
    }
    // The other way: `spin` is seen to call itself back only through the dot-call.
    let head = "type N = Z\nfn spin(x: N) -> Int { x.again() }\nfn again(x: N) -> Int { spin(x) }\nstruct Cb[e] { f: (N) -> Int ! e }\n";
    for decls in ["fn pair(x: a) { (x, spin) }\nfn main() ! Console { let p = pair(1); println(\"built\") }\n", "fn later(x: a) { fn(n: N) { spin(n) + 0 } }\nfn main() ! Console { let f = later(1); println(\"built\") }\n"] {
        ok(&format!("{head}{decls}"));
    }
    // And a caller that must finish is refused for it, with nothing else reported.
    for decls in ["type T = Leaf | Node(Array[T])\nimpl Show[T] { fn show(t) { let c = Cb { f: spin }; show((c.f)(Z)) } }\n", "total fn run() -> Int { let c = Cb { f: spin }; (c.f)(Z) }\n"] {
        let c = rejects(&format!("{head}{decls}"), "E_DIVERGENCE");
        assert!(codes(&c).iter().all(|x| x == "E_DIVERGENCE"), "{}", c.render());
    }
}

/// An impl that exists only for functions that finish is selected once
/// `f0` is known to finish, which only the type check tells (it calls
/// itself through a dot-call). That impl calls back into its caller, so
/// the two run forever, and the program is refused for it.
#[test]
fn an_impl_selected_only_once_a_function_is_known_to_finish_that_calls_back_is_refused() {
    let src = "type T = Z | S(T)\n\
fn use_on(m: T, x: T, f: (T) -> Int ! e) -> Int ! e { 1 + f(x) }\n\
fn f0(t: T) -> Int { match t { Z => 0, S(x) => Z.use_on(x, f0) } }\n\
trait Visit[a] { total fn visit(k: a, t: T) -> Int }\n\
impl Visit[(T) -> Int ! {}] { total fn visit(k, t) { match t { Z => 4, S(x) => 1 + visit_again(t) } } }\n\
fn visit_again(t: T) -> Int { visit(f0, t) }\n\
fn main() ! Console { println(show(visit_again(S(S(Z))))) }\n";
    let c = rejects(src, "E_DIVERGENCE");
    assert!(codes(&c).iter().all(|x| x == "E_DIVERGENCE"), "{}", c.render());
}

/// `size` is known to finish only once types say which function `ks.map`,
/// `ks.fold` or `ks.filter` calls. Handed where a function that finishes is
/// wanted, it type-checks under that answer: the program runs.
#[test]
fn a_function_known_to_finish_only_once_types_are_known_is_taken_where_one_that_finishes_is_wanted() {
    for node in [
        "1 + sum(ks.map(size))",
        "ks.fold(1, fn(n, k) { n + size(k) })",
        "{ var n = 1; for k in ks.filter(fn(x) { true }) { n = n + size(k) }; n }",
    ] {
        let src = format!(
            "type Tree = Leaf | Node(Array[Tree])\n\
fn size(t: Tree) -> Int {{ match t {{ Leaf => 1, Node(ks) => {node} }} }}\n\
fn snd_pure(p: (total (Tree) -> Int, a)) -> a {{ p.1 }}\n\
fn main() ! Console {{ let tup = (size, 42); println(show(snd_pure(tup))) }}\n"
        );
        assert_eq!(run_main(&src), "42\n", "{src}");
    }
}

/// Each function of the chain is known to finish only once the one before
/// it is: then `key` selects its only impl, for a function that finishes,
/// and the dot-call after it is known. Each check of the types settles one
/// more, and the program, however long the chain, runs.
#[test]
fn a_chain_of_functions_each_known_to_finish_once_the_one_before_is_runs() {
    let mut src = String::from(
        "type T = Z | S(T)\n\
fn use_on(m: T, x: T, f: (T) -> Int ! e) -> Int ! e { 1 + f(x) }\n\
trait Key[a] { type Out\n total fn key(k: a) -> Out }\n\
impl Key[(T) -> Int ! {}] { type Out = T\n total fn key(k) { Z } }\n\
fn f0(t: T) -> Int { match t { Z => 0, S(x) => Z.use_on(x, f0) } }\n",
    );
    for i in 1..12 {
        src += &format!("fn f{i}(t: T) -> Int {{ match t {{ Z => 0, S(x) => key(f{}).use_on(x, f{i}) }} }}\n", i - 1);
    }
    src += "fn main() ! Console { println(show(f11(S(S(Z))))) }\n";
    assert_eq!(run_main(&src), "2\n", "{src}");
}

/// `h` hands itself to `pa`, whose only impl is for functions that finish
/// and calls what it is handed on a part. Two answers agree with
/// themselves: `h` finishes (the impl is found, and the check proves it),
/// and `h` may run forever (no impl is found). The check takes the first,
/// with fewer functions that may run forever, and the program runs. When
/// the impl calls `h` back on something that is not a part, only the
/// second agrees, and the program is refused. Written as a dot-call,
/// `h.pa(m)`, the call gets the same first answer and the same verdicts.
#[test]
fn of_two_answers_that_agree_with_themselves_the_one_where_more_functions_finish_is_taken() {
    let src = "type Nat = Z | S(Nat)\ntrait A[a] { total fn pa(x: a, t: Nat) -> Int }\n\
impl A[(Nat) -> Int ! {}] { total fn pa(f, t) { 1 + f(t) } }\n\
fn h(t: Nat) -> Int { match t { Z => 0, S(m) => pa(h, m) } }\n\
fn main() ! Console { println(show(h(S(S(S(Z)))))) }\n";
    for src in [src.to_string(), src.replace("pa(h, m)", "h.pa(m)")] {
        assert_eq!(run_main(&src), "3\n", "{src}");
        rejects(&src.replace("1 + f(t)", "1 + f(S(t))"), "E_NO_IMPL");
    }
}

/// A chain of `.map` calls, each link a function known to finish only once
/// the one before it is, and a trait call selecting an impl for functions
/// that finish: the whole chain is known to finish, and the program runs.
#[test]
fn a_chain_of_dot_calls_each_known_to_finish_once_the_one_before_is_is_accepted() {
    let mut src = String::from("type Tree = Leaf | Node(Array[Tree])\ntype Wrap[a] = Wrap(a)\n");
    let node = |i: usize| if i == 0 { "Tree".to_string() } else { format!("N{i}") };
    for i in 1..8 {
        src += &format!("type N{i} = N{i} {{ kids: Array[N{i}] }}\ntrait P{i}[a] {{ type Out; total fn p{i}(w: a, y: Out) -> Out }}\n");
        src += &format!("impl P{i}[Wrap[total ({}) -> Int]] {{ type Out = N{i}; total fn p{i}(w, y) {{ y }} }}\n", node(i - 1));
    }
    src += "fn f0(t: Tree) -> Int { match t { Leaf => 1, Node(ks) => 1 + sum(ks.map(f0)) } }\n";
    for i in 1..8 {
        let total = if i == 7 { "total " } else { "" };
        src += &format!("{total}fn f{i}(x) -> Int {{ let _ = p{i}(Wrap(f{}), x); 1 + sum(x.kids.map(f{i})) }}\n", i - 1);
    }
    src += "fn main() ! Console { println(show(f7(N7 { kids: [N7 { kids: [] }] }))) }\n";
    assert_eq!(run_main(&src), "2\n", "{src}");
}

/// The only impl of `A` is for a wrapped function that finishes, and it
/// calls `h` back. Known to finish, `h` finds the impl, and the call back
/// means it may run forever; known to run forever, it finds no impl, and
/// then it finishes. Checking again under each answer comes back round, so
/// the program is refused for that alone, naming both functions, with none
/// of what either answer's types say. Written for any effects, the impl is
/// found either way and the program is accepted.
#[test]
fn a_program_whose_answer_comes_back_round_is_refused_for_that_alone() {
    let src = |row: &str| {
        format!(
            "type Tree = Leaf | Node(Tree)\ntype Wrap[a] = Wrap(a)\ntrait A[a] {{ fn pa(x: a) -> Int }}\n\
impl A[Wrap[{row}]] {{ fn pa(x) {{ if false {{ h(Node(Leaf)) }} else {{ 42 }} }} }}\n\
fn h(t: Tree) -> Int {{ match t {{ Leaf => 0, Node(k) => pa(Wrap(fn() {{ h(k) }})) }} }}\n\
fn main() ! Console {{ println(show(h(Node(Leaf)))) }}\n"
        )
    };
    let c = rejects(&src("total () -> Int"), "E_DIVERGENCE");
    let errors: Vec<_> = c.errors().collect();
    assert_eq!(errors.len(), 1, "{}", c.render());
    assert!(errors[0].message.contains("I can't settle whether `A[Wrap[total () -> Int]].pa` and `h` might run forever. Whether they finish"), "{}", c.render());
    assert_eq!(run_main(&src("() -> Int ! e")), "42\n");
    // A function every answer round the circle holds is not named, though
    // the reason each gives differs: here `spin` calls itself through `pb`
    // while `pb`'s impl is found, and directly once it is not.
    let spin = "type Tree = Leaf | Node(Tree)\ntype Wrap[a] = Wrap(a)\ntrait A[a] { total fn pa(x: a) -> Int }\n\
impl A[Wrap[total () -> Int]] { total fn pa(x) { if false { h(Node(Leaf)) } else { 42 } } }\n\
fn h(t: Tree) -> Int { match t { Leaf => 0, Node(k) => pa(Wrap(fn() { h(k) })) } }\n\
trait B[a] { fn pb(x: a) -> Int }\nimpl B[Wrap[total () -> Int]] { fn pb(x) { spin() } }\n\
fn spin() -> Int { let _ = pb(Wrap(fn() { h(Leaf) })); spin() }\n\
fn main() ! Console { println(show(h(Node(Leaf)))) }\n";
    let c = rejects(spin, "E_DIVERGENCE");
    assert!(c.render().contains("I can't settle whether `A[Wrap[total () -> Int]].pa`, `h` and `B[Wrap[total () -> Int]].pb` might run forever."), "{}", c.render());
}

/// A contract that calls a trait method on a value whose type, and so the
/// impl it selects, is known only once a dot-call is: under the calls the
/// last check of the types found, the impl does not call back, and the
/// program is accepted, as it is with the dot-call written as a call.
#[test]
fn a_contract_is_judged_on_the_calls_the_settled_types_select() {
    for size in ["ks.map(size)", "map(ks, size)"] {
        let src = format!(
            "type Tree = Leaf | Node(Array[Tree])\ntype Wrap[a] = Wrap(a)\ntype Bar = Bar\n\
trait Pick[a] {{ type Out; total fn pick(w: a) -> Out }}\n\
impl Pick[Wrap[total (Tree) -> Int]] {{ type Out = Bar; total fn pick(w) {{ Bar }} }}\n\
trait Ping[a] {{ total fn ping(x: a, t: Tree) -> Int }}\n\
impl Ping[Unit] {{ total fn ping(x, t) {{ match t {{ Leaf => 0, Node(ks) => sum(ks.map(fn(k) {{ ping(x, k) + target(k) }})) }} }} }}\n\
impl Ping[Bar] {{ total fn ping(x, t) {{ 1 }} }}\n\
fn size(t: Tree) -> Int {{ match t {{ Leaf => 1, Node(ks) => 1 + sum({size}) }} }}\n\
total fn target(t: Tree) -> Int\n  spec ensures ping(pick(Wrap(size)), t) >= 0\n{{ match t {{ Leaf => 0, Node(ks) => sum(ks.map(target)) }} }}\n\
fn main() ! Console {{ println(show(target(Node([Leaf])))) }}\n"
        );
        assert_eq!(run_main(&src), "0\n", "{src}");
    }
}

/// The value an `if`, a `match` or a block chooses is what is true of any
/// one of its arms. An empty array, `None` or a `return` beside the
/// children hands on only children, so showing what it holds shows parts,
/// and the program runs; a value made beside the children holds what both
/// hold. The value itself in one arm is not a part, and neither is an
/// empty value: a direct call with one, or two impls handing each other an
/// empty value, are refused.
#[test]
fn a_chosen_value_is_what_is_true_of_any_one_of_its_arms() {
    let head = "type T = Leaf | Node(Array[T])\n";
    let show = |node: &str| format!("{head}impl Show[T] {{ fn show(t) {{ match t {{ Leaf => \".\", Node(ks) => {node} }} }} }}\n");
    let main = "fn main() ! Console { println(show(Node([Leaf, Node([Leaf, Leaf])]))) }\n";
    let join = |kids: &str| format!("{{ let kids = {kids}; str::join(map(kids, show), \",\") }}");
    // Forty matches, each choosing the one below it or `[]`.
    let nested = (0..40).fold("ks".to_string(), |e, _| format!("match ({e}, true) {{ (ys, true) => ys, _ => [] }}"));
    for (node, out) in [
        (join(&nested), ".,.,.\n"),
        // Two records with the same fields written in different orders.
        (join("{ let p = if array::len(ks) > 0 { { a: ks, b: [] } } else { { b: ks, a: ks } }; p.a }"), ".,.,.\n"),
        (join("{ let p = if array::len(ks) == 0 { { b: ks, a: ks } } else { { a: ks, b: [] } }; p.a }"), ".,.,.\n"),
        // Two values of one type made in different shapes, read side by side.
        (join("{ let d = dict::insert(dict::empty(), 1, ks); let o = if array::len(ks) > 100 { Some(ks) } else { dict::get(d, 1) }; match o { Some(v) => v, None => [] } }"), ".,.,.\n"),
        (join("{ let d = dict::insert(dict::empty(), 1, Some(ks)); let o = if array::len(ks) > 100 { Some(Some(ks)) } else { dict::get(d, 1) }; match o { Some(Some(v)) => v, _ => [] } }"), ".,.,.\n"),
        (join("{ let o = if array::len(ks) > 100 { None } else { option::filter(Some(ks), fn(v) { true }) }; match o { Some(v) => v, None => ks } }"), ".,.,.\n"),
        // An arm that no value made by either choice can take.
        (join("{ let r: Result[Array[T], Array[T]] = if array::len(ks) > 1 { Ok(ks) } else { Ok([]) }; match r { Ok(v) => v, Err(v) => v } }"), ".,.,.\n"),
        (join("if array::len(ks) == 0 { [] } else { ks }"), ".,.,.\n"),
        (join("match t { Leaf => [], Node(xs) => xs }"), ".,.,.\n"),
        (join("if array::len(ks) > 0 { ks } else { [] }"), ".,.,.\n"),
        (join("{ let a = ks; let b = a; b }"), ".,.,.\n"),
        (join("if array::len(ks) > 5 { [] } else { if array::len(ks) > 0 { ks } else { [] } }"), ".,.,.\n"),
        (join("if array::len(ks) > 1 { [ks[0], ks[1]] } else { ks }"), ".,.,.\n"),
        (join("match array::len(ks) { 0 => return \"\", _ => ks }"), ".,.,.\n"),
        ("{ let o = if array::len(ks) > 0 { Some(ks) } else { None }; match o { Some(v) => str::join(map(v, show), \",\"), None => \"\" } }".to_string(), ".,.,.\n"),
        ("{ var s = \"\"; for k in (if array::len(ks) == 0 { [] } else { ks }) { s = s ++ show(k) }; s }".to_string(), "...\n"),
    ] {
        let src = format!("{}{main}", show(&node));
        assert_eq!(run_main(&src), out, "{src}");
    }
    let refused = [
        show(&join("if array::len(ks) > 0 { [t] } else { [] }")),
        show(&join("if array::len(ks) > 0 { [t] } else { ks }")),
        show(&join("{ let p = if array::len(ks) > 0 { { a: ks, b: [] } } else { { b: [t], a: ks } }; p.b }")),
        show(&join("{ let d = dict::insert(dict::empty(), 1, [t]); let o = if array::len(ks) > 100 { Some(ks) } else { dict::get(d, 1) }; match o { Some(v) => v, None => [] } }")),
        show(&join("{ let d = dict::insert(dict::empty(), 1, Some([t])); let o = if array::len(ks) > 100 { Some(Some(ks)) } else { dict::get(d, 1) }; match o { Some(Some(v)) => v, _ => [] } }")),
        show(&join("{ let o = if array::len(ks) > 100 { None } else { option::filter(Some([t]), fn(v) { true }) }; match o { Some(v) => v, None => ks } }")),
        show(&join("{ let r: Result[Array[T], Array[T]] = if array::len(ks) > 1 { Ok(ks) } else { Err([t]) }; match r { Ok(v) => v, Err(v) => v } }")),
        show("{ let o = if array::len(ks) > 0 { Some([t]) } else { None }; match o { Some(v) => str::join(map(v, show), \",\"), None => \"\" } }"),
        show("if array::len(ks) > 0 { show(if true { ks[0] } else { Leaf }) } else { \"\" }"),
        format!("{head}type U = U(Array[T])\nimpl Show[T] {{ fn show(t) {{ show(U(match t {{ Leaf => [], Node(ks) => ks }})) }} }}\n\
impl Show[U] {{ fn show(u) {{ match u {{ U(xs) => show(if len(xs) > 0 {{ xs[0] }} else {{ Leaf }}) }} }} }}\n"),
        format!("{head}type U = U(Option[T])\nimpl Show[T] {{ fn show(t) {{ show(U(match t {{ Leaf => None, Node(ks) => if array::len(ks) > 0 {{ Some(ks[0]) }} else {{ None }} }})) }} }}\n\
impl Show[U] {{ fn show(u) {{ match u {{ U(o) => match o {{ Some(x) => show(x), None => show(Leaf) }} }} }} }}\n"),
    ];
    for src in refused {
        rejects(&format!("{src}{main}"), "E_DIVERGENCE");
    }
    rejects(
        &format!("{head}total fn f(t: T) -> Int {{ let xs = match t {{ Leaf => [], Node(ks) => ks }}; f(if array::len(xs) > 0 {{ xs[0] }} else {{ Leaf }}) }}\n"),
        "E_NOT_TOTAL",
    );
    // Two values that do not line up at all are nothing known, and a part
    // beside them is still a part. Only a program with a type error has
    // been found to make such a pair: arms of one type line up.
    let beside = |first: &str| {
        let node = format!("handle {{ show(({first}, if array::len(ks) >= 0 {{ {{ a: 1, b: 2 }} }} else {{ let x: Never = abort(); x }})) }} {{ abort() => \"\" }}");
        check(&format!("effect Abort {{ abort() -> Never }}\n{}{main}", show(&node)))
    };
    let part = codes(&beside("ks"));
    assert!(part.contains(&"E_TYPE_MISMATCH".to_string()) && !part.contains(&"E_DIVERGENCE".to_string()), "{part:?}");
    assert!(codes(&beside("[t]")).contains(&"E_DIVERGENCE".to_string()));
}

/// A `total fn` with a measure that calls itself from a closure is refused
/// (the check there is against the call that made the closure), and the
/// advice is to call it by its name, not to add the measure it has.
#[test]
fn a_function_with_a_measure_refused_for_a_call_from_a_closure_is_not_told_to_add_one() {
    for body in ["let again = fn() { go(i - 1) }; again()", "fn again() -> Int { go(i - 1) }\n again()"] {
        let src = format!("total fn go(i: Int) -> Int decreases i {{ if i <= 0 {{ 0 }} else {{ {body} }} }}\n");
        let c = rejects(&src, "E_NOT_TOTAL");
        let text = c.render();
        assert!(text.contains("checked there when the call runs") && !text.contains("add a `decreases`"), "{text}");
    }
}

/// A generic helper that unwraps its argument before it shows or compares
/// what is inside reaches the impl being checked on the values of that
/// impl's type inside the argument, however deep the helper unwraps.
#[test]
fn a_helper_with_a_bound_called_on_a_wrapped_value_reaches_the_impl_on_what_is_wrapped() {
    let head = "type T = Leaf | Node(Array[T])\n\
total fn show_opt(o: Option[a]) -> String where Show[a] { match o { Some(x) => show(x), None => \"\" } }\n\
total fn show_fst(p: (a, Int)) -> String where Show[a] { show(p.0) }\n\
total fn show_all(xs: Array[a]) -> String where Show[a] { str::join(map(xs, fn(x) { show(x) }), \",\") }\n\
total fn outer(o: Option[a]) -> String where Show[a] { show_opt(o) }\n";
    let show = |body: &str| format!("{head}impl Show[T] {{ fn show(t) {{ match t {{ Leaf => \".\", Node(ks) => {body} }} }} }}\n");
    // The children, wrapped: the helper unwraps them and each is shown.
    // The last hands the helper on as a function: `map` calls it on what
    // `[ks]` holds.
    let handed_on = "str::join(map([ks], show_all), \"/\")";
    for body in ["show_opt(Some(ks))", "show_fst((ks, 0))", "show_all([ks])", "outer(Some(ks))", handed_on] {
        ok(&show(body));
    }
    assert_eq!(run_main(&format!("{}fn main() ! Console {{ println(show(Node([Leaf, Node([Leaf])]))) }}\n", show(handed_on))), ".,.\n");
    // The value itself, wrapped: unwrapping gives it back.
    for body in [
        "show_opt(Some([t]))",
        "show_fst(([t], 0))",
        "show_all([[t]])",
        "outer(Some([t]))",
        "show_opt(Some((t, 1)))",
        "show_opt(Some({v: t}))",
        "{ let o = Some([t]); show_opt(o) }",
        "(Some([t]) |> show_opt())",
        "str::join(map([[t]], show_all), \"/\")",
    ] {
        rejects(&show(body), "E_DIVERGENCE");
    }
    // The same through a standard-library function that compares what two dictionaries hold.
    let eq = |a: &str, b: &str| {
        format!(
            "use std::dict\ntype T = Leaf | Node(Array[T])\nimpl Eq[T] {{ fn eq(a, b) {{ match (a, b) {{\n  (Node(xs), Node(ys)) => dict::same_bindings(dict::insert(dict::empty(), \"k\", {a}), dict::insert(dict::empty(), \"k\", {b})),\n  (Leaf, Leaf) => true,\n  _ => false,\n}} }} }}\n"
        )
    };
    ok(&eq("xs", "ys"));
    rejects(&eq("[a]", "[b]"), "E_DIVERGENCE");
}

/// A direct call of a function with a `decreases` measure is one by its
/// name, a pipe, named arguments, or a dot-call the solver resolved to it.
/// Wherever such a call sits and at whatever type arguments, the measure is
/// checked there when the program runs, or the program is refused: a call
/// in the rest of a `with` block, which runs as a function of its own, is
/// checked like one in the body; a call at other type arguments compares
/// the measure the callee computes with its own impls; and a call in one of
/// the function's own contracts is refused, however it is written.
#[test]
fn a_direct_call_of_a_measured_function_is_checked_wherever_it_sits_and_however_it_is_written() {
    // (type arguments, [(form, call)]): `go` is entered at `Int, Bool`.
    let columns: [(&str, [(&str, &str); 5]); 3] = [
        ("same", [("name", "go(x, y, i)"), ("dot", "x.go(y, i)"), ("pipe", "(x |> go(y, i))"), ("named", "go(i: i, x: x, y: y)"), ("dot named", "x.go(y: y, i: i)")]),
        ("swapped", [("name", "go(y, x, 1 - i)"), ("dot", "y.go(x, 1 - i)"), ("pipe", "(y |> go(x, 1 - i))"), ("named", "go(i: 1 - i, x: y, y: x)"), ("dot named", "y.go(y: x, i: 1 - i)")]),
        ("one changed", [("name", "go(Box(true), y, 1 - i)"), ("dot", "Box(true).go(y, 1 - i)"), ("pipe", "(Box(true) |> go(y, 1 - i))"), ("named", "go(i: 1 - i, x: Box(true), y: y)"), ("dot named", "Box(true).go(y: y, i: 1 - i)")]),
    ];
    let measure = "decreases match x { Box(v) => if flag(v) { i } else { 1 - i } }";
    let mut table = Vec::new();
    for (targs, forms) in columns {
        for (form, call) in forms {
            let step = format!("if i < 0 {{ 0 }} else {{ 1 + {call} }}");
            let sites = [
                ("body", measure.to_string(), format!("{{ {step} }}")),
                ("rest of a with", measure.to_string(), format!("{{ with wrap()\n  {step}\n}}")),
                ("rest of two withs", measure.to_string(), format!("{{ with wrap()\n  with wrap()\n  {step}\n}}")),
                ("a lambda handed on", measure.to_string(), format!("{{ wrap(fn() {{ {step} }}) }}")),
                ("a local fn", measure.to_string(), format!("{{ fn h() -> Int {{ {step} }}\n  h() }}")),
                ("the measure", format!("decreases {call}"), "{ 1 }".to_string()),
                ("requires", format!("requires {call} >= 0 {measure}"), "{ 1 }".to_string()),
                ("ensures", format!("ensures {call} >= 0 {measure}"), "{ 1 }".to_string()),
            ];
            for (site, contracts, body) in sites {
                let src = format!(
                    "type Box[t] = Box(t)\ntrait Flag[t] {{ total fn flag(x: t) -> Bool }}\nimpl Flag[Int] {{ total fn flag(x) {{ true }} }}\nimpl Flag[Bool] {{ total fn flag(x) {{ false }} }}\n\
total fn wrap(body: total () -> Int) -> Int {{ body() }}\nfn go(x: Box[a], y: Box[b], i: Int) -> Int where Flag[a], Flag[b] {contracts} {body}\nfn main() -> Int {{ go(Box(7), Box(true), 1) }}\n"
                );
                let c = check(&src);
                let at = format!("{targs} / {form} / {site}");
                let outcome = if !c.ok() {
                    if matches!(site, "the measure" | "requires" | "ensures") {
                        assert!(codes(&c).iter().any(|x| x == "E_IMPURE_CONTRACT"), "{at}: expected E_IMPURE_CONTRACT, got {:?}\n{src}", codes(&c));
                    }
                    format!("refused {:?}", codes(&c))
                } else {
                    let p = ker::lower::lower_program(&c).unwrap_or_else(|ds| panic!("{at}: {:?}", ds.iter().map(|d| &d.message).collect::<Vec<_>>()));
                    let mut host = ker::eval::CaptureHost::new();
                    match ker::eval::run_main_with(&p, &mut host) {
                        Err(e) if e.code == "E_CONTRACT_DECREASES" => "stops on the measure".to_string(),
                        other => panic!("{at}: accepted and ran to {:?}\n{src}", other.map(|o| o.value)),
                    }
                };
                table.push((site, format!("{at}: {outcome}")));
            }
        }
    }
    assert_eq!(table.len(), 120);
    // The contract sites are refused; a lambda handed on may not finish, so
    // its caller is refused; the body, both `with` rows and the local `fn`
    // stop on the measure, whichever form names the function at whichever
    // types.
    for (site, row) in &table {
        match *site {
            "the measure" | "requires" | "ensures" => assert!(row.contains("refused"), "{row}"),
            "a lambda handed on" => assert!(row.contains("E_DIVERGENCE"), "{row}"),
            _ => assert!(row.ends_with("stops on the measure"), "{row}"),
        }
    }
}

/// A local `fn` that calls the function it sits in checks that function's
/// measure at the call, whether it has a measure of its own, is generic, or
/// sits in another local `fn` with a measure.
#[test]
fn a_local_function_checks_the_measure_of_the_function_it_calls_back() {
    let bodies = [
        "fn h(j: Int) -> Int decreases j { if j < 0 { 0 } else { go(x, i) + h(j - 1) } }\n  h(1)",
        "fn h(y: a) -> Int { if i < 0 { 0 } else { 1 + go(x, i) } }\n  h(1) + h(true)",
        "fn g(j: Int) -> Int decreases j { fn h() -> Int { if j < 0 { 0 } else { g(j) } }\n  h() }\n  g(i)",
    ];
    for body in bodies {
        let src = format!("type N = Z | S(N)\nfn go(x: N, i: Int) -> Int decreases i {{ {body} }}\nfn main() -> Int {{ go(Z, 1) }}\n");
        let c = ok(&src);
        let p = ker::lower::lower_program(&c).unwrap_or_else(|ds| panic!("{:?}", ds.iter().map(|d| &d.message).collect::<Vec<_>>()));
        let mut host = ker::eval::CaptureHost::new();
        match ker::eval::run_main_with(&p, &mut host) {
            Err(e) if e.code == "E_CONTRACT_DECREASES" => {}
            other => panic!("ran to {:?}\n{src}", other.map(|o| o.value)),
        }
    }
}

/// A block with a `with` among its statements is worth what the `with`
/// function hands back, not the function its tail names: called, handed on
/// or bound, it is a function value the recursion check does not know, and
/// the name in its tail is a use of the function as a value. A block with
/// no `with` is still the function its tail names.
#[test]
fn a_block_holding_a_with_is_not_the_function_its_last_expression_names() {
    let change = "type N = Z | S(N)\ntotal fn change(body: total () -> (total (N) -> Int)) -> (total (N) -> Int) {\n  let f = body()\n  fn(x) { f(S(x)) }\n}\ntotal fn apply(f: total (N) -> Int, x: N) -> Int { f(x) }\n";
    for (case, use_) in [
        ("called", "1 + ({ with change()\n  count })(k)"),
        ("handed on", "1 + apply({ with change()\n  count }, k)"),
        ("bound", "{ let g = { with change()\n  count }; 1 + g(k) }"),
    ] {
        let src = format!("{change}total fn count(n: N) -> Int {{ match n {{ Z => 0, S(k) => {use_} }} }}\n");
        let c = rejects(&src, "E_NOT_TOTAL");
        assert!(c.render().contains("uses itself as a value"), "{case}:\n{}", c.render());
    }
    ok("type N = Z | S(N)\ntotal fn count(n: N) -> Int { match n { Z => 0, S(k) => 1 + ({ let z = 0; count })(k) } }\n");
}

/// A `total fn` that calls itself at other type arguments has its measure
/// proved there only when the measure runs no code they choose: `decreases
/// i` carries over to the swapped call, `decreases` over an impl of a trait
/// at the swapped types does not.
#[test]
fn a_measure_proves_a_call_at_other_type_arguments_only_when_it_runs_no_code_they_choose() {
    ok("total fn go(x: a, y: b, i: Int) -> Int decreases i { if i <= 0 { 0 } else { 1 + go(y, x, i - 1) } }\nfn main() -> Int { go(7, true, 3) }\n");
    let c = rejects(
        "trait Flag[t] { total fn flag(x: t) -> Bool }\nimpl Flag[Int] { total fn flag(x) { true } }\nimpl Flag[Bool] { total fn flag(x) { false } }\n\
total fn go(x: a, y: b, i: Int) -> Int where Flag[a], Flag[b]\n  decreases if flag(x) { i } else { 1 - i }\n{\n  1 + go(y, x, 1 - i)\n}\n",
        "E_TOTAL_OBLIGATION",
    );
    assert!(c.render().contains("at other type arguments"), "{}", c.render());
}

/// A built-in trusted to hand back only what it is given (`push`, array
/// `++`) makes a value that holds what its arguments hold: mapping over
/// `ls ++ rs` or `push(ks, k)` calls `show` on parts, while `ls ++ [t]` or
/// `push(ks, t)` holds the whole value again.
#[test]
fn a_trusted_built_in_makes_a_value_holding_what_its_arguments_hold() {
    let two = "type T = Tip | Branch(Array[T], Array[T])\n";
    let one = "type T = Tip | Branch(T, Array[T])\n";
    let arr = "type T = Tip | Branch(Array[T])\n";
    let show = |ty: &str, pat: &str, body: &str| format!("{ty}impl Show[T] {{\n  fn show(t) {{ match t {{ Tip => \".\", {pat} => {body} }} }}\n}}\n");
    ok(&show(two, "Branch(ls, rs)", "str::join(map(ls ++ rs, show), \",\")"));
    ok(&show(one, "Branch(k, ks)", "str::join(map(push(ks, k), show), \",\")"));
    ok(&show(arr, "Branch(xs)", "show(map(xs ++ [], show))"));
    rejects(&show(two, "Branch(ls, rs)", "str::join(map(ls ++ [t], show), \",\")"), "E_DIVERGENCE");
    rejects(&show(one, "Branch(k, ks)", "str::join(map(push(ks, t), show), \",\")"), "E_DIVERGENCE");
}

/// A built-in index read out of a dictionary built where it is written
/// reads its value, as one out of an array reads its element: `d[1]` after
/// `let d = dict::insert(dict::empty(), 1, xs)` is `xs`, while a dictionary
/// holding `[t]` or a rebuilt `Branch(xs)` holds the whole value again.
#[test]
fn an_index_into_a_made_dictionary_reads_its_value() {
    let show = |value: &str| format!("use std::dict\ntype T = Tip | Branch(Array[T])\nimpl Show[T] {{\n  fn show(t) {{ match t {{ Tip => \".\", Branch(xs) => {{ let d = dict::insert(dict::empty(), 1, {value}); if dict::has(d, 1) {{ show(d[1]) }} else {{ \"\" }} }} }} }}\n}}\n");
    ok(&show("xs"));
    rejects(&show("[t]"), "E_DIVERGENCE");
    rejects(&show("Branch(xs)"), "E_DIVERGENCE");
}

/// A generic function handed a dictionary that reaches the impl through a
/// built-in structural instance (`eq` or `lt` on arrays inside `impl Eq` or
/// `impl Ord`) asks of its arguments what the operator asks of its
/// operands: two filtered arrays of parts hold only parts, while a tuple
/// or an array holding the whole value holds it again.
#[test]
fn a_bound_handed_over_at_a_structural_instance_asks_what_the_operator_asks() {
    let eq = |body: &str| format!("type T = Tip | Branch(Array[T])\nimpl Eq[T] {{ fn eq(a, b) {{\n  match (a, b) {{ (Branch(xs), Branch(ys)) => {{ let us = filter(xs, fn(x) {{ true }}); let vs = filter(ys, fn(y) {{ true }}); {body} }}, _ => true }}\n}} }}\n");
    let ord = |body: &str| format!("type T = Tip | Branch(Array[T])\nimpl Eq[T] {{ fn eq(x, y) {{ true }} }}\nimpl Ord[T] {{ fn cmp(a, b) {{\n  match (a, b) {{ (Branch(xs), Branch(ys)) => {{ let us = filter(xs, fn(x) {{ true }}); let vs = filter(ys, fn(y) {{ true }}); if {body} {{ Less }} else {{ Equal }} }}, _ => Equal }}\n}} }}\n");
    ok(&eq("eq(us, vs)"));
    ok(&ord("lt(us, vs)"));
    rejects(&eq("eq((us, Some(a)), (vs, Some(b)))"), "E_DIVERGENCE");
    rejects(&ord("lt([a], [b])"), "E_DIVERGENCE");
}

/// A local function inside a type's or a struct's invariant is checked as
/// one anywhere else is: whether it finishes, and whether its contract
/// calls it back.
#[test]
fn a_local_function_in_an_invariant_is_checked_as_anywhere_else() {
    for (decl, arg) in [("struct B { x: Int }", "x"), ("type P = P(Int)", "1")] {
        let inv = |g: &str| format!("{decl}\n  spec invariant {{ {g}; g({arg}) >= 0 }}\nfn main() {{ }}\n");
        ok(&inv("total fn g(n: Int) -> Int { n }"));
        rejects(&inv("total fn g(n: Int) -> Int { g(n) }"), "E_NOT_TOTAL");
        rejects(&inv("total fn g(n: Int) -> Int requires g(n) >= 0 { n }"), "E_IMPURE_CONTRACT");
        rejects(&inv("total fn g(n: Int) -> Int ensures g(n) >= 0 { n }"), "E_IMPURE_CONTRACT");
    }
}

/// A function handed to a library function by its name is given what a
/// lambda calling it in its place is given: here a value chosen between a
/// part and nothing of it, mapped over as a `Result`, a `Dict` or a
/// `List`. Both spellings run; holding the whole value instead, both are
/// refused.
#[test]
fn a_function_handed_by_its_name_is_given_what_a_lambda_calling_it_is_given() {
    let mapped = [
        ("use std::result", "let res: Result[T, Int] = if true { Ok(V) } else { Err(0) }\n match result::map(res, F) { Ok(s) => s, Err(_) => \"\" }"),
        ("use std::dict", "let d = if true { dict::insert(dict::empty(), 1, V) } else { dict::empty() }\n match dict::get(dict::map_values(d, F), 1) { Some(s) => s, None => \"\" }"),
        ("use std::list\nuse std::list::{Cons, Nil}", "let e = Nil\n let xs = if true { Cons(V, e) } else { e }\n str::join(list::to_array(list::map(xs, F)), \",\")"),
    ];
    for (uses, body) in mapped {
        for f in ["show", "fn(x) { show(x) }"] {
            let src = |v: &str| format!("{uses}\ntype T = Leaf | Pair(T, T)\nimpl Show[T] {{ fn show(t) {{ match t {{ Leaf => \".\", Pair(l, r) => {{\n {} }} }} }} }}\nfn main() ! Console {{ println(show(Pair(Leaf, Pair(Leaf, Leaf)))) }}\n", body.replace('F', f).replace('V', v));
            assert_eq!(run_main(&src("l")), ".\n", "{}", src("l"));
            rejects(&src("t"), "E_DIVERGENCE");
        }
    }
}

#[test]
fn a_for_over_a_standard_collection_binds_what_its_iterable_impl_hands_back() {
    // The keys and values of a dictionary, sorted or not, and the elements
    // of a list or a set, are parts of a value the collection is a part of.
    let dict = "type D = D(Dict[String, D])\nimpl Show[D] { fn show(d) { let D(m) = d\n var o = \"\"\n for (k, v) in m { o = o ++ k ++ show(v) }\n \"[\" ++ o ++ \"]\" } }\n";
    assert_eq!(run_main(&format!("{dict}fn main() ! Console {{ println(show(D(dict::from_array([(\"a\", D(dict::empty()))])))) }}\n")), "[a[]]\n");
    let sorted = "type S = S(SortedDict[Int, S])\nimpl Show[S] { fn show(s) { let S(m) = s\n var o = \"\"\n for (k, v) in m { o = o ++ \"{k}\" ++ show(v) }\n \"[\" ++ o ++ \"]\" } }\n";
    assert_eq!(run_main(&format!("{sorted}fn main() ! Console {{ println(show(S(sorted_dict::from_array([(1, S(sorted_dict::empty()))])))) }}\n")), "[1[]]\n");
    let list = "use std::list\nuse std::list::{List, Cons, Nil}\nstruct G { kids: List[G] }\ntotal fn size(f: G) -> Int { var n = 1\n for k in f.kids { n = n + size(k) }\n n }\n";
    assert_eq!(run_main(&format!("{list}fn main() ! Console {{ println(\"{{size(G {{ kids: Cons(G {{ kids: Nil }}, Nil) }})}}\") }}\n")), "2\n");
    let set = "type T = Leaf | Node(Set[T])\ntotal fn size(t: T) -> Int { match t { Leaf => 1, Node(ks) => { var n = 1\n for k in ks { n = n + size(k) }\n n } } }\n";
    assert_eq!(run_main(&format!("{set}fn main() ! Console {{ println(\"{{size(Node(set::from_array([Leaf])))}}\") }}\n")), "2\n");
    // Not when the loop walks a collection that holds the value itself,
    // goes through an `Iterable` impl of the program's own, or walks
    // something that is not a part: each of these would run forever.
    let whole = |head: &str, body: &str| format!("{head}type D = D(Dict[String, D])\n{body}\nimpl Show[D] {{ fn show(d) {{ var o = \"\"\n for x in walk(d) {{ o = o ++ show(x) }}\n \"[\" ++ o ++ \"]\" }} }}\nfn main() ! Console {{ println(show(D(dict::empty()))) }}\n");
    let mine = "struct Mine { whole: D }\nstruct MineIt { whole: D, done: Bool }\nimpl Iterable[Mine] {\n  type Item = D\n  type Iter = MineIt\n  fn iter(self) { MineIt { whole: self.whole, done: false } }\n}\nimpl Iterator[MineIt] {\n  type Item = D\n  fn next(self) { if self.done { None } else { Some((self.whole, MineIt { whole: self.whole, done: true })) } }\n}\nfn walk(d: D) -> Mine { Mine { whole: d } }";
    rejects(&whole("", mine), "E_DIVERGENCE");
    rejects(&whole("use std::list\nuse std::list::{List, Cons, Nil}\n", "fn walk(d: D) -> List[D] { Cons(d, Nil) }"), "E_DIVERGENCE");
    rejects(&whole("", "fn walk(d: D) -> Array[D] { [d] }"), "E_DIVERGENCE");
    let inline = |for_: &str| format!("type D = D(Dict[String, D])\nimpl Show[D] {{ fn show(d) {{ let D(m) = d\n var o = \"\"\n {for_}\n \"[\" ++ o ++ \"]\" }} }}\nfn main() ! Console {{ println(show(D(dict::from_array([(\"a\", D(dict::empty()))])))) }}\n");
    rejects(&inline("for (k, v) in dict::from_array([(\"a\", d)]) { o = o ++ k ++ show(v) }"), "E_DIVERGENCE");
    rejects(&inline("for x in [d] { o = o ++ show(x) }"), "E_DIVERGENCE");
    rejects(&inline("for (k, v) in m { o = o ++ k ++ show(d) }"), "E_DIVERGENCE");
    rejects("type D = D(Dict[String, D])\ntotal fn size(d: D, c: Shared[Dict[String, D]]) -> Int ! Sync { var n = 1\n for (_, v) in shared::read(c) { n = n + size(v, c) }\n n }\n", "E_NOT_TOTAL");
}

#[test]
fn a_bound_of_another_trait_that_runs_the_impl_method_is_followed() {
    // `"{x}"` under a `Display` bound shows `x` with its `Show` impl.
    let json = "type J = Null | Num(Int) | Arr(Array[J]) | Obj(Array[(String, J)])\nfn commas(xs: Array[a]) -> String where Display[a] { str::join(map(xs, fn(x) { \"{x}\" }), \", \") }\nimpl Show[J] { fn show(j) { match j { Null => \"null\", Num(n) => \"{n}\", Arr(xs) => \"[\" ++ commas(xs) ++ \"]\", Obj(fs) => \"o\" } } }\n";
    assert_eq!(run_main(&format!("{json}fn main() ! Console {{ println(show(Arr([Num(1), Obj([])]))) }}\n")), "[1, o]\n");
    let pr = |arm: &str| format!("type T = Leaf | Node(Array[T])\ntotal fn pr(x: a) -> String where Display[a] {{ \"{{x}}\" }}\nimpl Show[T] {{ fn show(t) {{ match t {{ Leaf => \".\", Node(ks) => {arm} }} }} }}\nfn main() ! Console {{ println(show(Node([Leaf, Node([Leaf])]))) }}\n");
    assert_eq!(run_main(&pr("{ var s = \"(\"\n for k in ks { s = s ++ pr(k) }\n s ++ \")\" }")), "(.(.))\n");
    // Given the whole value, it is refused, and the message names the bound.
    let c = rejects(&pr("pr(t)"), "E_DIVERGENCE");
    assert!(c.errors().any(|d| d.message.contains("through the `Display` bound of `pr`")), "{}", c.render());
    // A supertrait's method under a subtrait's bound runs the supertrait's
    // impl at the bound's own type.
    let sub = |helper: &str| format!("type T = Leaf | Node(T)\ntrait Pr[t] {{ total fn pr(x: t) -> Int\n  total fn other(x: t) -> Int }}\nimpl Pr[T] {{ fn pr(t) {{ match t {{ Leaf => 1, Node(k) => helper(k) }} }}\n  fn other(t) {{ 0 }} }}\ntrait Sub[t] : Pr[t] {{ total fn sub(x: t) -> Int{helper_default} }}\nimpl Sub[T] {{ {sub_impl} }}\ntotal fn helper(x: a) -> Int where Sub[a] {{ {helper} }}\nfn main() ! Console {{ println(\"{{pr(Node(Node(Leaf)))}}\") }}\n", helper_default = if helper == "sub(x)" { " { pr(x) }" } else { "" }, sub_impl = if helper == "sub(x)" { "" } else { "fn sub(t) { 0 }" });
    assert_eq!(run_main(&sub("pr(x)")), "1\n");
    // A default method of the trait is code the bound summary does not
    // read: the call through it is refused as reaching `pr` by dispatch.
    let c = rejects(&sub("sub(x)"), "E_DIVERGENCE");
    let shown = c.render();
    assert!(shown.contains("can reach itself here through trait dispatch") && shown.contains("call `pr` on the parts here yourself"), "{shown}");
}

/// The hint of the first error `src` gets.
fn hint_of(src: &str) -> String {
    let c = check(src);
    let hint = c.errors().find_map(|d| d.hint.clone());
    hint.unwrap_or_else(|| panic!("no hint:\n{}", c.render()))
}

#[test]
fn a_function_handed_to_another_is_advised_to_call_itself_directly() {
    // Handed to `map`, by name or inside a lambda: call it directly, where
    // a `decreases` measure is checked.
    for f in ["sum_to", "fn(k) { sum_to(k) }"] {
        let h = hint_of(&format!("total fn sum_to(n: Int) -> Int {{ if n <= 0 {{ 0 }} else {{ fold(map([n - 1], {f}), n, fn(a, b) {{ a + b }}) }} }}\n"));
        assert!(h.contains("call it directly in its own code, with a `decreases` measure") && h.contains("to `map`"), "{h}");
    }
}

#[test]
fn a_call_that_runs_a_function_that_may_not_finish_names_it() {
    // A function that may not finish handed to one that runs it: the hint
    // names what was handed and how to make it finish.
    let slow = "fn slow(n: Int) -> Int { var i = n\n while i > 0 { i -= 1 }\n i }\n";
    let h = hint_of(&format!("{slow}total fn go(n: Int) -> Bool {{ match isolate::run(fn() {{ slow(n) }}) {{ Ok(_) => true, Err(_) => false }} }}\n"));
    assert!(h.starts_with("`isolate::run` finishes only if the function written here does"), "{h}");
    let h = hint_of(&format!("{slow}total fn go(xs: Array[Int]) -> Array[Int] {{ par_map(xs, slow) }}\n"));
    assert!(h.starts_with("`par_map` finishes only if `slow` does") && h.contains("declare `slow` as `total fn`"), "{h}");
    let h = hint_of("total fn go(xs: Array[Int], f: (Int) -> Int) -> Array[Int] { map(xs, f) }\n");
    assert!(h.starts_with("`map` finishes only if `f` does") && h.contains("give `f` a function type that must finish"), "{h}");
    let h = hint_of("trait Area[a] { fn area(x: a) -> Float }\nstruct Sq { s: Float }\nimpl Area[Sq] { fn area(q: Sq) -> Float = q.s * q.s }\ntotal fn total_area(xs) { sum(map(xs, area)) }\nfn main() ! Console { println(show(total_area([Sq { s: 2.0 }]))) }\n");
    assert!(h.contains("declare `area` `total` in the trait `Area`"), "{h}");
    // A function that is not `total` is not one of these.
    let h = hint_of(&format!("{slow}fn helper(n: Int) -> Int {{ slow(n) }}\ntotal fn go(n: Int) -> Int {{ helper(n) }}\n"));
    assert!(h.starts_with("Declare `helper` as `total fn`, so that it is checked to finish") && !h.contains("D1"), "{h}");
}

#[test]
fn a_row_repair_is_offered_only_where_applying_it_helps() {
    // Code that is not `total` may always diverge, so a signature's row
    // is repaired for the effects it leaves out, such as `Stdout`: applied,
    // the edit changes the text, and the program is accepted.
    for src in [
        "fn hello() -> Int ! {} { println(\"x\")\n 1 }\n",
        "fn hello() -> Int ! {Stdin} { println(read_line())\n 1 }\n",
        "fn hello() -> (Int) ! {} { println(\"x\")\n 1 }\n",
    ] {
        let c = check(src);
        let rp = c.errors().flat_map(|d| d.repairs.iter()).find(|r| r.description == "allow Stdout in the signature").cloned();
        let rp = rp.unwrap_or_else(|| panic!("no repair for:\n{src}\n{}", c.render()));
        let fixed = format!("{}{}{}", &src[..rp.start], rp.replacement, &src[rp.end..]);
        assert_ne!(fixed, src);
        ok(&fixed);
    }
    // An impl of a method its trait declares total can't allow `Diverge`,
    // whatever its own signature says, so it is offered no such edit.
    for (row, code) in [("", "E_DIVERGENCE"), (" ! {Diverge}", "E_EFFECT_MISMATCH")] {
        let c = rejects(&format!("type J = J(Array[J])\nimpl Show[J] {{ fn show(j: J) -> String{row} {{ show(j) }} }}\n"), code);
        assert!(c.errors().all(|d| d.repairs.iter().all(|r| !r.description.starts_with("allow "))), "{}", c.render());
    }
}

#[test]
fn a_show_impl_handed_for_a_display_bound_is_charged_with_what_that_bound_needs() {
    // `impl Show[T]` answers `Display[T]`: what `helper` needs on its
    // `Display` bound runs `show`, whichever other bound it has and in
    // whichever order.
    let t = "type T = L | N(T)\n";
    let main = "fn main() ! Console { println(show(L)) }\n";
    for (helper, call) in [
        ("fn helper(x: a) -> String where Display[a], Show[a] { \"x\" ++ \"{x}\" }", "\"(\" ++ helper(t) ++ \")\""),
        ("fn helper(x: a) -> String where Display[a], Show[a] { \"{x}\" }", "helper(t)"),
        ("fn helper(x: a, y: b) -> String where Display[a], Show[b] { \"{x}\" }", "helper(t, t)"),
        ("fn helper(x: a, y: b) -> String where Show[b], Display[a] { \"{x}\" }", "helper(t, t)"),
    ] {
        rejects(&format!("{t}{helper}\nimpl Show[T] {{ fn show(t) {{ {call} }} }}\n{main}"), "E_DIVERGENCE");
    }
    // Through a `total fn` the impl calls.
    rejects(&format!("{t}fn helper(x: a) -> String where Display[a], Show[a] {{ \"{{x}}\" }}\ntotal fn boom(t: T) -> String {{ helper(t) }}\nimpl Show[T] {{ fn show(t) {{ boom(t) }} }}\nfn main() ! Console {{ println(boom(L)) }}\n"), "E_NOT_TOTAL");
    // On a part of the value, the call is followed.
    let parts = |helper: &str, call: &str| format!("{t}{helper}\nimpl Show[T] {{ fn show(t) {{ match t {{ L => \"l\", N(k) => {call} }} }} }}\nfn main() ! Console {{ println(show(N(N(L)))) }}\n");
    assert_eq!(run_main(&parts("fn helper(x: a) -> String where Display[a], Show[a] { \"x\" ++ \"{x}\" }", "\"(\" ++ helper(k) ++ \")\"")), "(x(xl))\n");
    assert_eq!(run_main(&parts("fn helper(x: a, y: b) -> String where Show[b], Display[a] { \"{x}\" }", "helper(k, k)")), "l\n");
}

#[test]
fn a_display_dictionary_shows_parts_with_the_types_show() {
    // A type with its own `Display` and `Show`: a helper that shows a
    // value holding its parameter (an array, a struct, an `Option`) shows
    // the parameter with `Show`, so `show` handing it the whole value runs
    // itself again.
    let t = "type T = Leaf | Node(Array[T])\nimpl Display[T] { fn display(t) { \"D\" } }\n";
    for body in ["\"{[x]}\"", "\"{W { v: x }}\"", "\"{Some(x)}\""] {
        for bounds in ["Show[a], Display[a]", "Display[a]"] {
            rejects(&format!("{t}struct W[a] {{ v: a }}\ntotal fn pr(x: a) -> String where {bounds} {{ {body} }}\nimpl Show[T] {{ fn show(t) {{ pr(t) }} }}\nfn main() ! Console {{ println(show(Leaf)) }}\n"), "E_DIVERGENCE");
        }
    }
    // Through an array built around the value, and through a `total fn`.
    rejects(&format!("{t}total fn join2(xs: Array[a]) -> String where Show[a], Display[a] {{ \"{{xs}}\" }}\nimpl Show[T] {{ fn show(t) {{ match t {{ Leaf => \"l\", Node(ks) => join2([t]) }} }} }}\nfn main() ! Console {{ println(show(Node([Leaf]))) }}\n"), "E_DIVERGENCE");
    rejects(&format!("{t}total fn pr(x: a) -> String where Show[a], Display[a] {{ \"{{[x]}}\" }}\ntotal fn f(t: T) -> String {{ pr(t) }}\nimpl Show[T] {{ fn show(t) {{ f(t) }} }}\nfn main() ! Console {{ println(f(Leaf)) }}\n"), "E_NOT_TOTAL");
    // Displayed by itself, the value runs its own `Display`, not `show`.
    assert_eq!(run_main(&format!("{t}total fn pr(x: a) -> String where Show[a], Display[a] {{ \"{{x}}\" }}\nimpl Show[T] {{ fn show(t) {{ pr(t) }} }}\nfn main() ! Console {{ println(show(Leaf)) }}\n")), "D\n");
    // On parts of the value, the helper is followed.
    assert_eq!(run_main(&format!("{t}total fn pr(xs: Array[a]) -> String where Display[a] {{ \"{{xs}}\" }}\nimpl Show[T] {{ fn show(t) {{ match t {{ Leaf => \"l\", Node(ks) => pr(ks) }} }} }}\nfn main() ! Console {{ println(show(Node([Leaf]))) }}\n")), "[l]\n");
    // A dict literal holds its keys and values: shown on a part, the
    // helper is followed; shown on the whole value, it is refused, and the
    // message names the bound whose dictionary shows the parts.
    let on = |arg: &str, bounds: &str, shown: &str| format!("{t}trait Nm[a] : Show[a] {{ total fn nm(x: a) -> String }}\nimpl Nm[T] {{ fn nm(t) {{ \"n\" }} }}\ntotal fn pr(x: a) -> String where {bounds} {{ {shown} }}\nimpl Show[T] {{ fn show(t) {{ match t {{ Leaf => \"l\", Node(ks) => {{ var s = \"\"\n for k in ks {{ s = s ++ pr({arg}) }}\n s }} }} }} }}\nfn main() ! Console {{ println(show(Node([Leaf]))) }}\n");
    for bounds in ["Display[a]", "Show[a], Display[a]", "Nm[a], Display[a]"] {
        assert_eq!(run_main(&on("k", bounds, "\"{[\"a\": x]}\"")), "[\"a\": l]\n");
        assert_eq!(run_main(&on("k", bounds, "let d = [\"a\": x]\n \"{d}\"")), "[\"a\": l]\n");
        rejects(&on("t", bounds, "\"{[\"a\": x]}\""), "E_DIVERGENCE");
    }
    let c = rejects(&on("t", "Nm[a], Display[a]", "\"{[\"a\": x]}\""), "E_DIVERGENCE");
    assert!(c.render().contains("is handed to `pr` here through the `Display` bound of `pr`"), "{}", c.render());
}

#[test]
fn a_subtrait_dictionary_shows_parts_with_the_types_show() {
    // `Pretty` has `Display` as a supertrait, so its dictionary shows a
    // value holding the parameter with the type's `Show` too: refused on
    // the whole value, followed on an element.
    let on = |bounds: &str, show: &str| format!("type T = Leaf | Node(Array[T])\nimpl Display[T] {{ fn display(t) {{ \"D\" }} }}\ntrait Pretty[a] : Display[a] {{ total fn pp(x: a) -> String }}\nimpl Pretty[T] {{ fn pp(t) {{ \"p\" }} }}\ntotal fn pr(x: a) -> String where {bounds} {{ \"{{[x]}}\" }}\nimpl Show[T] {{ fn show(t) {{ {show} }} }}\nfn main() ! Console {{ println(show(Node([Leaf, Node([Leaf])]))) }}\n");
    for bounds in ["Pretty[a], Show[a]", "Pretty[a]"] {
        let c = rejects(&on(bounds, "pr(t)"), "E_DIVERGENCE");
        assert!(c.render().contains("is handed to `pr` here through the `Pretty` bound of `pr`"), "{}", c.render());
        assert_eq!(run_main(&on(bounds, "match t { Leaf => \"l\", Node(ks) => { var s = \"\"\n for k in ks { s = s ++ pr(k) }\n s } }")), "[l][[l]]\n");
    }
}
