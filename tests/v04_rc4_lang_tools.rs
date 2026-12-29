//! v0.4-rc4b Stream B regressions (Fable and Astra v0.4-rc3 audits).
//!
//! * Laws: closures compare by their typed code (captures, alpha-renamed
//!   binders, callee classes), never by rewriting Debug text, so string
//!   literals that look like positions or ids stay significant.
//! * Observational law equality: a user `impl Eq` decides state equality, a
//!   handler whose `return` projects its state is compared by its result
//!   only, and `without state` / `by obs` choose the observation.
//! * Explicit `requires` reject intrinsic: only the generated guard's
//!   `$law::reject()` discards a sample.
//! * Nested reordered `with` arguments run in source order on eval and
//!   native; `E::replay` never mistakes a module type named like a
//!   primitive for the primitive; cross-module law bodies qualify their
//!   type annotations; `E::record` / `E::replay` reach imported effects.
//! * kerd / LSP: package mode runs the batch package phase (trust, caps,
//!   lock, `ker.toml`), stamps its inputs, overlays open dependency
//!   buffers, tracks missing modules, checks `tests/` with the
//!   dev-dependencies, answers go-to-definition with real `file://` URIs
//!   and never offers a hole fill that breaks an open importer. A seeded
//!   mixed open/disk fuzzer agrees with batch `ker check` after every step.
//! * docgen: fences inside CommonMark list items run (`10.`, wide markers,
//!   continuation indent); fences inside HTML comments do not.
//! * `--perf` `copy_in_loop` classifies variables by resolved binder and
//!   follows multi-hop aliases and live `match` binders.

use std::{
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

use ker::ide::{docgen, kerd::KerdDb};
use ker::json::Json;

const KER: &str = env!("CARGO_BIN_EXE_ker");

// ---------------------------------------------------------------------------
// Harness

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A fresh scratch directory under Cargo's target tmp dir, removed on drop.
struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Self {
        let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("rc4b-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&p).unwrap();
        // Canonical, so `file://` URIs and package roots agree.
        Self(p.canonicalize().unwrap())
    }
    fn file(&self, name: &str, src: &str) -> PathBuf {
        let p = self.0.join(name);
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::write(&p, src).unwrap();
        p
    }
    fn remove(&self, name: &str) {
        std::fs::remove_file(self.0.join(name)).unwrap();
    }
    fn uri(&self, name: &str) -> String {
        format!("file://{}", self.0.join(name).display())
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Run {
    code: i32,
    out: String,
    err: String,
}

impl Run {
    fn all(&self) -> String {
        format!("{}{}", self.out, self.err)
    }
}

fn ker_at(t: &Temp, dir: &std::path::Path, args: &[&str]) -> Run {
    let o: Output = Command::new(KER)
        .args(args)
        .current_dir(dir)
        .env("HOME", t.0.join(".home"))
        .env("KER_HOME", t.0.join(".kerhome"))
        .env_remove("KER_TARGET_DIR")
        .output()
        .expect("run ker");
    Run { code: o.status.code().unwrap_or(-1), out: String::from_utf8_lossy(&o.stdout).into_owned(), err: String::from_utf8_lossy(&o.stderr).into_owned() }
}

fn ker_in(t: &Temp, dir: &str, args: &[&str]) -> Run {
    ker_at(t, &t.0.join(dir), args)
}

fn ker(t: &Temp, args: &[&str]) -> Run {
    ker_in(t, "", args)
}

/// `ker test --no-cache` on one file.
fn test_file(t: &Temp, name: &str, src: &str) -> Run {
    let p = t.file(name, src);
    ker(t, &["test", "--no-cache", p.to_str().unwrap()])
}

fn passes(r: &Run, name: &str) {
    assert!(r.all().contains(&format!("ok    {name} (")), "expected `{name}` to pass:\n{}", r.all());
}

fn fails(r: &Run, name: &str) {
    assert!(r.all().contains(&format!("FAIL  {name} (")), "expected `{name}` to fail:\n{}", r.all());
}

const CELL_H: &str = "fn h(body: () -> a ! {Cell | e}) -> a ! e { handle body() { ping(n) => resume(n) } }\ntest laws Cell for h\n";

// ---------------------------------------------------------------------------
// 1. Typed closure comparison

#[test]
fn closures_compare_by_typed_code_not_debug_text() {
    let t = Temp::new("closure");
    // String literals spelled like the old rewriter's positions and ids.
    for (name, a, b) in [("lit_source", "source: 1", "source: 2"), ("lit_fnid", "FnId(3)", "FnId(4)"), ("lit_plain", "a", "b"), ("lit_span", "span: 1..2", "span: 3..4")] {
        let src = format!("effect Cell {{\n  ping(n: Int) -> Int\n  law same(n: Int) {{ let _ = ping(n); fn() {{ \"{a}\" }} }} == {{ let _ = ping(n); fn() {{ \"{b}\" }} }}\n}}\n{CELL_H}");
        let r = test_file(&t, &format!("{name}.ker"), &src);
        assert_ne!(r.code, 0, "{name}: {}", r.all());
        fails(&r, "law Cell::same for h");
    }
    // Different code, alpha-renamed binders, equal literals.
    let r = test_file(
        &t,
        "code.ker",
        &format!("effect Cell {{\n  ping(n: Int) -> Int\n  law l1(n: Int) {{ let k = ping(n); fn(x: Int) {{ x + k }} }} == {{ let k = ping(n); fn(x: Int) {{ k + x }} }}\n  law l2(n: Int) {{ let k = ping(n); fn(x: Int) {{ x * 0 + k }} }} == {{ let k = ping(n); fn(x: Int) {{ k }} }}\n  law l3(n: Int) {{ let k = ping(n); fn(x: Int) {{ x }} }} == {{ let k = ping(n); fn(y: Int) {{ y }} }}\n  law l4(n: Int) {{ let k = ping(n); fn() {{ \"source: 1\" }} }} == {{ let j = ping(n); fn() {{ \"source: 1\" }} }}\n}}\n{CELL_H}"),
    );
    fails(&r, "law Cell::l1 for h");
    fails(&r, "law Cell::l2 for h");
    passes(&r, "law Cell::l3 for h");
    passes(&r, "law Cell::l4 for h");
    // Closures held in handler state, whose strings differ.
    let r = test_file(
        &t,
        "state.ker",
        "effect Log {\n  note(s: String) -> Unit\n  law idem(s: String) { note(s); note(s) } == { note(s) }\n}\nfn h(body: () -> a ! {Log | e}) -> a ! e {\n  handle body() state last = fn() { \"source: 0\" } {\n    note(s) => {\n      let prev = last\n      last = if prev() == \"source: 1\" { fn() { \"source: 2\" } } else { fn() { \"source: 1\" } }\n      resume(())\n    },\n  }\n}\ntest laws Log for h\n",
    );
    fails(&r, "law Log::idem for h");
}

#[test]
fn closure_keys_are_stable_across_unrelated_code() {
    // The same lambda compares equal however many functions precede it
    // (positions and function ids are normalized, not rewritten in text).
    let t = Temp::new("closure-stable");
    let pad: String = (0..40).map(|i| format!("fn pad{i}() -> Int {{ {i} }}\n")).collect();
    let r = test_file(
        &t,
        "pad.ker",
        &format!("{pad}effect Cell {{\n  ping(n: Int) -> Int\n  law same(n: Int) {{ let k = ping(n); fn(x: Int) {{ pad3() + x + k }} }} == {{ let k = ping(n); fn(z: Int) {{ pad3() + z + k }} }}\n}}\n{CELL_H}"),
    );
    assert_eq!(r.code, 0, "{}", r.all());
    passes(&r, "law Cell::same for h");
}

// ---------------------------------------------------------------------------
// 2. Observational handler equality

const STATE_EFFECT: &str = "effect State {\n  get() -> Int\n  put(v: Int) -> Unit\n  law put_put(a: Int, b: Int) { put(a); put(b) } == { put(b) }\n}\nstruct Versioned { v: Int, ver: Int }\n";

const VSTATE: &str = "fn vstate(body: () -> a ! {State | e}) -> a ! e {\n  handle body() state s = (Versioned { v: 0, ver: 0 }) {\n    get() => resume(s.v),\n    put(x) => {\n      s = Versioned { v: x, ver: s.ver + 1 }\n      resume(())\n    },\n  }\n}\n";

const SLOPPY: &str = "fn sloppy(body: () -> a ! {State | e}) -> a ! e {\n  handle body() state s = 0 {\n    get() => resume(s),\n    put(v) => {\n      s = s + v\n      resume(())\n    },\n  }\n}\n";

#[test]
fn user_eq_impls_decide_state_equality() {
    let t = Temp::new("eq");
    // Without an `Eq` the version counter makes the sides differ.
    let r = test_file(&t, "raw.ker", &format!("{STATE_EFFECT}{VSTATE}test laws State for vstate\n"));
    fails(&r, "law State::put_put for vstate");
    // The user's `Eq` ignores the version: lawful.
    let r = test_file(&t, "eq.ker", &format!("{STATE_EFFECT}impl Eq[Versioned] {{\n  fn eq(x: Versioned, y: Versioned) -> Bool = x.v == y.v\n}}\n{VSTATE}test laws State for vstate\n"));
    assert_eq!(r.code, 0, "{}", r.all());
    passes(&r, "law State::put_put for vstate");
    // An `Eq` that is too coarse still lets a real difference through the result.
    let r = test_file(&t, "eqbad.ker", &format!("{STATE_EFFECT}impl Eq[Versioned] {{\n  fn eq(x: Versioned, y: Versioned) -> Bool = true\n}}\n{VSTATE}{SLOPPY}test laws State for vstate\ntest laws State for sloppy\n"));
    passes(&r, "law State::put_put for vstate");
    fails(&r, "law State::put_put for sloppy");
    // The state's own `Eq` applies at the type the run gives it: in a
    // handler generic over its state with no `Eq` bound, and in what a
    // closure in the state captured. Nothing else in the program changes
    // that (the unused function compares an array of them).
    let generic = "fn run_with(init: t, update: (t, Int) -> t ! {}, body: () -> a ! {State | e}) -> a ! e {\n  handle body() state s = init {\n    get() => resume(0),\n    put(x) => {\n      s = update(s, x)\n      resume(())\n    },\n  }\n}\nfn vstate(body: () -> a ! {State | e}) -> a ! e = run_with(Versioned { v: 0, ver: 0 }, fn(s, x) { Versioned { v: x, ver: s.ver + 1 } }, body)\n";
    let held = "fn hold(s: Versioned) -> () -> Versioned { fn() { s } }\nfn vstate(body: () -> a ! {State | e}) -> a ! e {\n  handle body() state s = hold(Versioned { v: 0, ver: 0 }) {\n    get() => resume(s().v),\n    put(x) => {\n      s = hold(Versioned { v: x, ver: s().ver + 1 })\n      resume(())\n    },\n  }\n}\n";
    let eq = "impl Eq[Versioned] {\n  fn eq(x: Versioned, y: Versioned) -> Bool = x.v == y.v\n}\n";
    let unused = "fn unused(xs: Array[Versioned]) -> Bool { xs == xs }\n";
    for (name, handler) in [("generic", generic), ("held", held)] {
        for extra in ["", unused] {
            let r = test_file(&t, &format!("{name}.ker"), &format!("{STATE_EFFECT}{eq}{handler}{extra}test laws State for vstate\n"));
            passes(&r, "law State::put_put for vstate");
            let r = test_file(&t, &format!("{name}_raw.ker"), &format!("{STATE_EFFECT}{handler}{extra}test laws State for vstate\n"));
            fails(&r, "law State::put_put for vstate");
        }
    }
}

#[test]
fn state_projecting_handler_opts_out_explicitly() {
    let t = Temp::new("project");
    // `return` renders the chunks into one string, but the raw chunks still
    // differ: a handler that hides its representation says `without state`
    // (v0.4-rc5: no implicit opt-out).
    let r = test_file(
        &t,
        "writer.ker",
        "effect Writer {\n  tell(w: String) -> Unit\n  law tell_tell(a: String, b: String) { tell(a); tell(b) } == { tell(a ++ b) }\n}\nfn chunks(xs: Array[String], i: Int, acc: String) -> String = if i >= len(xs) { acc } else { chunks(xs, i + 1, acc ++ xs[i]) }\nfn writer(body: () -> a ! {Writer | e}) -> (a, String) ! e {\n  handle body() state out = [] {\n    tell(w) => {\n      out = push(out, w)\n      resume(())\n    },\n    return(x) => (x, chunks(out, 0, \"\")),\n  }\n}\ntest laws Writer for writer\ntest laws Writer for writer without state\n",
    );
    fails(&r, "law Writer::tell_tell for writer");
    passes(&r, "law Writer::tell_tell for writer without state");
    // A projection that exposes the bug still fails (sloppy adds).
    let r = test_file(
        &t,
        "proj_bad.ker",
        "effect State[s] {\n  get() -> s\n  put(v: s) -> Unit\n  law put_put(a: s, b: s) { put(a); put(b) } == { put(b) }\n}\nfn sloppy(init: Int, body: () -> a ! {State[Int] | e}) -> (a, () -> Int) ! e {\n  handle body() state s = init {\n    get() => resume(s),\n    put(v) => {\n      s = s + v\n      resume(())\n    },\n    return(x) => {\n      let fin = s\n      (x, fn() { fin })\n    },\n  }\n}\ntest laws State[Int] for sloppy\n",
    );
    fails(&r, "law State[Int]::put_put for sloppy");
}

#[test]
fn without_state_and_by_observer_choose_the_observation() {
    let t = Temp::new("observe");
    let sq = "effect Sq {\n  sq(n: Int) -> Int\n  law pure_sq(n: Int) { sq(n) } == { n * n }\n  law twice(n: Int) { let _ = sq(n); sq(n) } == { n * n }\n}\nfn memo(body: () -> a ! {Sq | e}) -> a ! e {\n  handle body() state cache = [] {\n    sq(n) => {\n      cache = push(cache, (n, n * n))\n      resume(n * n)\n    },\n  }\n}\nfn bad_memo(body: () -> a ! {Sq | e}) -> a ! e {\n  handle body() state cache = [] {\n    sq(n) => {\n      cache = push(cache, (n, n * n))\n      resume(n * n + len(cache) - 1)\n    },\n  }\n}\n";
    let r = test_file(&t, "sq.ker", &format!("{sq}test laws Sq for memo\ntest laws Sq for memo without state\ntest laws Sq for bad_memo without state\n"));
    // A cache is visible in the final state by default ...
    fails(&r, "law Sq::pure_sq for memo");
    // ... and not with `without state`, where only results count.
    passes(&r, "law Sq::pure_sq for memo without state");
    passes(&r, "law Sq::twice for memo without state");
    fails(&r, "law Sq::twice for bad_memo without state");

    let obs = "fn observe() -> Int ! {State} = get()\n";
    let r = test_file(&t, "by.ker", &format!("{STATE_EFFECT}{VSTATE}{SLOPPY}{obs}test laws State for vstate by observe\ntest laws State for sloppy by observe\n"));
    passes(&r, "law State::put_put for vstate by observe");
    fails(&r, "law State::put_put for sloppy by observe");

    // The formatter keeps the observation clause.
    let src = format!("{STATE_EFFECT}{VSTATE}{obs}test laws State for vstate by observe\ntest laws State for vstate without state\n");
    let out = ker::fmt::format_source(&src).unwrap();
    assert!(out.contains("test laws State for vstate by observe"), "{out}");
    assert!(out.contains("test laws State for vstate without state"), "{out}");
    assert_eq!(ker::fmt::format_source(&out).unwrap(), out);
}

#[test]
fn stateful_handlers_still_fail_on_hidden_state() {
    let t = Temp::new("hidden");
    let r = test_file(
        &t,
        "store.ker",
        "effect Store {\n  set(k: Int, v: Int) -> Unit\n  lookup(k: Int) -> Int\n  law set_set(k: Int, a: Int, b: Int) { set(k, a); set(k, b) } == { set(k, b) }\n}\nfn has(m: Array[(Int, Int)], k: Int, i: Int) -> Bool = if i >= len(m) { false } else if m[i].0 == k { true } else { has(m, k, i + 1) }\nfn first_wins(body: () -> a ! {Store | e}) -> a ! e {\n  handle body() state m = [] {\n    set(k, v) => {\n      if has(m, k, 0) { resume(()) } else {\n        m = push(m, (k, v))\n        resume(())\n      }\n    },\n    lookup(k) => resume(0),\n  }\n}\ntest laws Store for first_wins\n",
    );
    fails(&r, "law Store::set_set for first_wins");
}

// ---------------------------------------------------------------------------
// 3. Explicit `requires` reject intrinsic

#[test]
fn only_the_generated_guard_rejects_samples() {
    let t = Temp::new("reject");
    // Guards that are always true but contain an `if` returning `true`: no
    // sample may be silently discarded, so the false bodies fail at b = false.
    let r = test_file(
        &t,
        "guard.ker",
        &format!("trait Flip[a] {{\n  fn flip(x: a) -> a\n  law keeps(b: Bool) requires (if b == false {{ true }} else {{ true }}) {{ b }}\n  law never(x: a) requires x != x {{ true }}\n}}\nimpl Flip[Bool] {{ fn flip(x: Bool) -> Bool = x }}\neffect Cell {{\n  ping(n: Int) -> Int\n  law echo(b: Bool) requires (if b == false {{ true }} else {{ true }}) {{ let _ = ping(1); b }} == {{ let _ = ping(1); true }}\n  law truthy(b: Bool) requires (if b == false {{ true }} else {{ true }}) {{ b }}\n}}\n{CELL_H}"),
    );
    assert_ne!(r.code, 0, "{}", r.all());
    fails(&r, "law Flip[Bool]::keeps");
    fails(&r, "law Cell::echo for h");
    fails(&r, "law Cell::truthy for h");
    assert!(r.all().contains("b = false"), "{}", r.all());
    // An always-false guard is vacuous.
    assert!(r.all().contains("E_PROP_VACUOUS"), "{}", r.all());
    // A user function that returns `false` the way the old intrinsic did is
    // an ordinary call.
    let r = test_file(
        &t,
        "user.ker",
        &format!("fn admit() -> Bool {{ false }}\nfn reject() -> Bool {{ false }}\neffect Cell {{\n  ping(n: Int) -> Int\n  law l(b: Bool) requires true {{ let _ = ping(1); admit() or reject() }} == {{ let _ = ping(1); true }}\n}}\n{CELL_H}"),
    );
    fails(&r, "law Cell::l for h");
    // A real guard still protects the sides.
    let r = test_file(
        &t,
        "div.ker",
        &format!("effect Cell {{\n  ping(n: Int) -> Int\n  law div(a: Int, b: Int) requires b != 0 {{ ping(floor_div(a, b)) }} == {{ ping(floor_div(a, b)) }}\n}}\n{CELL_H}"),
    );
    assert_eq!(r.code, 0, "{}", r.all());
    passes(&r, "law Cell::div for h");
}

// ---------------------------------------------------------------------------
// 4. Nested reordered `with`, replay comparability, cross-module laws

#[test]
fn nested_reordered_with_runs_in_source_order() {
    let t = Temp::new("with");
    let p = t.file(
        "w.ker",
        "fn t(s: String, v: Int) -> Int ! Console {\n  println(s)\n  v\n}\nfn h(a: Int, b: Int, c: Int, k: () -> Int ! Console) -> Int ! Console {\n  println(\"h {a} {b} {c}\")\n  k()\n}\nfn main() ! Console {\n  let x = {\n    with h(c: {\n      with h(c: t(\"ic\", 3), a: t(\"ia\", 1), b: t(\"ib\", 2))\n      println(\"inner body\")\n      30\n    }, a: t(\"oa\", 10), b: t(\"ob\", 20))\n    println(\"outer body\")\n    9\n  }\n  println(show(x))\n}\n",
    );
    let want = "ic\nia\nib\nh 1 2 3\ninner body\noa\nob\nh 10 20 30\nouter body\n9\n";
    for args in [vec!["run"], vec!["run", "--native"]] {
        let mut a = args.clone();
        a.push(p.to_str().unwrap());
        let r = ker(&t, &a);
        assert_eq!((r.code, r.out.as_str()), (0, want), "{args:?}: {}", r.all());
    }
}

#[test]
fn replay_never_takes_a_module_type_for_a_primitive() {
    let t = Temp::new("prim");
    // `other` declares a non-comparable `Int`; the effect's `Int` is the
    // primitive, so the mismatching replay is caught.
    t.file("other.ker", "pub struct Int { f: () -> String }\n");
    let p = t.file(
        "main.ker",
        "use other\neffect E { ping(n: Int) -> Int }\nfn h(body: () -> a ! {E | e}) -> a ! e { handle body() { ping(n) => resume(n * 10) } }\nfn main() ! Console {\n  let (r, tr) = h(fn() { E::record(fn() { ping(1) }) })\n  println(show(r))\n  println(show(E::replay(tr, fn() { ping(2) })))\n}\n",
    );
    let r = ker(&t, &["run", p.to_str().unwrap()]);
    assert_eq!(r.code, 3, "{}", r.all());
    assert_eq!(r.out, "10\n", "{}", r.all());
    assert!(r.all().contains("replay_follows_the_recorded_transcript"), "{}", r.all());
}

#[test]
fn cross_module_law_bodies_qualify_type_annotations() {
    let t = Temp::new("annot");
    t.file(
        "aa.ker",
        "pub struct Token { n: Int }\nstruct Box { v: Int }\npub trait Rule[a] {\n  fn pick(x: a) -> a\n  law annot(x: a) {\n    let b: Box = Box { v: 1 }\n    let f = fn(q: Box) { q.v }\n    var c: Box = b\n    c = Box { v: 1 }\n    fn local(k: Box) -> Box { k }\n    let g = fn(t: Token) { true }\n    f(local(c)) == 1 and g(Token { n: 2 }) and (b: Box).v == 1\n  }\n}\n",
    );
    let r = test_file(&t, "main.ker", "use aa\nstruct Box { w: String }\nstruct Token { s: String }\nimpl aa::Rule[Int] { fn pick(x: Int) -> Int = x }\n");
    assert_eq!(r.code, 0, "{}", r.all());
    passes(&r, "law aa::Rule[Int]::annot");
}

#[test]
fn record_and_replay_reach_imported_effects() {
    let t = Temp::new("imported");
    t.file("aa.ker", "pub effect E { ping(n: Int) -> Int }\npub fn ha(body: () -> a ! {E | e}) -> a ! e { handle body() { ping(n) => resume(n + 1) } }\n");
    let p = t.file(
        "main.ker",
        "use aa::{E, ping, ha}\nfn main() ! Console {\n  let (r, tr) = ha(fn() { E::record(fn() { ping(1) }) })\n  println(show(r))\n  println(show(E::replay(tr, fn() { ping(1) })))\n}\n",
    );
    let r = ker(&t, &["run", p.to_str().unwrap()]);
    assert_eq!((r.code, r.out.as_str()), (0, "2\n2\n"), "{}", r.all());
    // Through the module path as well.
    let p = t.file(
        "qual.ker",
        "use aa\nfn main() ! Console {\n  let (r, tr) = aa::ha(fn() { aa::E::record(fn() { aa::ping(1) }) })\n  println(show(r))\n  println(show(aa::E::replay(tr, fn() { aa::ping(1) })))\n}\n",
    );
    let r = ker(&t, &["run", p.to_str().unwrap()]);
    assert_eq!((r.code, r.out.as_str()), (0, "2\n2\n"), "{}", r.all());
}

// ---------------------------------------------------------------------------
// 5. kerd / LSP: package mode through the batch pipeline

fn mani(name: &str, deps: &[(&str, &str)], dev: &[(&str, &str)]) -> String {
    let mut s = format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n");
    for (d, p) in deps {
        s.push_str(&format!("{d} = {{ path = \"{p}\" }}\n"));
    }
    if !dev.is_empty() {
        s.push_str("\n[dev-dependencies]\n");
        for (d, p) in dev {
            s.push_str(&format!("{d} = {{ path = \"{p}\" }}\n"));
        }
    }
    s
}

const MAIN: &str = "use lib\nuse app::geo\n\nfn main() ! Console {\n  println(show(lib::twice(21) + geo::g()))\n}\n";

fn base(t: &Temp) {
    t.file("lib/ker.toml", &mani("lib", &[], &[]));
    t.file("lib/src/lib.ker", "pub fn twice(x: Int) -> Int = x * 2\n");
    t.file("app/ker.toml", &mani("app", &[("lib", "../lib")], &[]));
    t.file("app/src/geo.ker", "pub fn g() -> Int = 1\n");
    t.file("app/src/main.ker", MAIN);
}

fn codes(db: &mut KerdDb, uri: &str) -> Vec<String> {
    let mut v: Vec<String> = db.diagnostics(uri).into_iter().filter(|d| d.is_error()).map(|d| d.code).collect();
    v.sort();
    v
}

/// The error codes of package-mode `ker check --json` in `dir`.
fn batch_codes(t: &Temp, dir: &str) -> Vec<String> {
    let r = ker_in(t, dir, &["check", "--json"]);
    let j = Json::parse(&r.out).unwrap_or_else(|e| panic!("{e}: {}", r.all()));
    let mut v: Vec<String> = j
        .get("diagnostics")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter(|d| d.get("severity").and_then(Json::as_str) == Some("error"))
        .filter_map(|d| d.get("code").and_then(Json::as_str).map(str::to_owned))
        .collect();
    v.sort();
    v.dedup();
    v
}

/// LSP and batch agree on the package's error codes.
fn agree(t: &Temp, db: &mut KerdDb, uri: &str, label: &str) -> Vec<String> {
    let mut lsp = codes(db, uri);
    lsp.dedup();
    let batch = batch_codes(t, "app");
    assert_eq!(lsp, batch, "{label}: lsp {:?}", db.diagnostics(uri));
    lsp
}

#[test]
fn lsp_package_phase_matches_batch_for_trust_caps_and_toml() {
    let t = Temp::new("pkgphase");
    base(&t);
    let uri = t.uri("app/src/main.ker");
    let mut db = KerdDb::new();
    db.set_file(uri.clone(), MAIN);
    assert!(agree(&t, &mut db, &uri, "init").is_empty());
    // trust.ker naming a function that does not exist, then garbage.
    t.file("app/trust.ker", "trusted pure nosuch {\n  symbol = \"sqrt\"\n  foreign_lib_digest = \"sha256:00\"\n  source_digest = \"sha256:00\"\n  reviewer = \"x\"\n  note = \"y\"\n}\n");
    assert!(!agree(&t, &mut db, &uri, "trust unknown fn").is_empty());
    t.file("app/trust.ker", "garbage {{{\n");
    assert!(!agree(&t, &mut db, &uri, "trust garbage").is_empty());
    t.remove("app/trust.ker");
    assert!(agree(&t, &mut db, &uri, "trust removed").is_empty());
    // ker.caps: a grant naming an unknown dependency, then garbage.
    t.file("app/ker.caps", "[grant.nosuch]\ndigest = \"sha256:00\"\ncaps = [\"Clock\"]\n");
    assert!(!agree(&t, &mut db, &uri, "grant unknown dep").is_empty());
    t.file("app/ker.caps", "this is not toml [[[\n");
    assert!(!agree(&t, &mut db, &uri, "caps garbage").is_empty());
    t.remove("app/ker.caps");
    assert!(agree(&t, &mut db, &uri, "caps removed").is_empty());
    // ker.toml: the dependency disappears and comes back.
    t.file("app/ker.toml", &mani("app", &[], &[]));
    assert!(!codes(&mut db, &uri).is_empty());
    t.file("app/ker.toml", &mani("app", &[("lib", "../lib")], &[]));
    assert!(agree(&t, &mut db, &uri, "dep back").is_empty());
    // The package is renamed: `use app::geo` no longer resolves.
    t.file("app/ker.toml", &mani("app2", &[("lib", "../lib")], &[]));
    assert!(agree(&t, &mut db, &uri, "renamed").contains(&"E_UNKNOWN_MODULE".to_string()));
    t.file("app/ker.toml", &mani("app", &[("lib", "../lib")], &[]));
    assert!(agree(&t, &mut db, &uri, "renamed back").is_empty());
    // The dependency's own ker.toml needs a missing package.
    t.file("lib/ker.toml", &mani("lib", &[("zz", "../zz")], &[]));
    assert!(!agree(&t, &mut db, &uri, "transitive missing").is_empty());
    t.file("lib/ker.toml", &mani("lib", &[], &[]));
    assert!(agree(&t, &mut db, &uri, "transitive fixed").is_empty());
}

#[test]
fn lsp_lock_digests_match_batch() {
    let t = Temp::new("lock");
    base(&t);
    let lock = |dg: &str| format!("version = 1\nroot = \"app\"\n\n[package.app]\nversion = \"0.1.0\"\nsource = \"root\"\ndigest = \"sha256:{}\"\ndependencies = [\"lib\"]\n\n[package.lib]\nversion = \"0.1.0\"\nsource = \"path+../lib\"\ndigest = \"{dg}\"\ndependencies = []\n", "0".repeat(64));
    // The real digest of `lib`, from the batch mismatch message.
    let digest = |t: &Temp| {
        t.file("app/ker.lock", &lock(&format!("sha256:{}", "0".repeat(64))));
        let r = ker_in(t, "app", &["check"]);
        let all = r.all();
        let at = all.find("found sha256:").unwrap_or_else(|| panic!("{all}")) + "found ".len();
        all[at..at + 71].to_string()
    };
    let dg = digest(&t);
    t.file("app/ker.lock", &lock(&dg));
    let uri = t.uri("app/src/main.ker");
    let mut db = KerdDb::new();
    db.set_file(uri.clone(), MAIN);
    assert!(agree(&t, &mut db, &uri, "locked").is_empty());
    // The dependency changes on disk: the lock no longer matches.
    t.file("lib/src/lib.ker", "pub fn twice(x: Int) -> Int = x * 3\n");
    assert_eq!(agree(&t, &mut db, &uri, "lock mismatch"), vec!["E_LOCK_DIGEST_MISMATCH"]);
    t.file("lib/src/lib.ker", "pub fn twice(x: Int) -> Int = x * 2\n");
    assert!(agree(&t, &mut db, &uri, "restored").is_empty());
    // A Clock grant pinned to a digest other than the lock's.
    t.file("lib/src/lib.ker", "pub fn twice(x: Int) -> Int = x * 2\npub fn noisy() -> Int ! Clock { 1 }\n");
    let dg2 = digest(&t);
    t.file("app/ker.lock", &lock(&dg2));
    t.file("app/ker.caps", &format!("[grant.lib]\ndigest = \"{dg2}\"\ncaps = [\"Clock\"]\n"));
    assert!(agree(&t, &mut db, &uri, "granted").is_empty());
    t.file("app/ker.caps", &format!("[grant.lib]\ndigest = \"{dg}\"\ncaps = [\"Clock\"]\n"));
    assert_eq!(agree(&t, &mut db, &uri, "grant != lock"), vec!["E_CAPS_DIGEST_MISMATCH"]);
    t.remove("app/ker.caps");
    assert_eq!(agree(&t, &mut db, &uri, "ungranted"), vec!["E_CAPS_UNGRANTED"]);
}

#[test]
fn lsp_whole_package_checks_match_batch() {
    let t = Temp::new("coherence");
    base(&t);
    t.file("app/src/geo.ker", "pub trait Tr[a] { fn m(x: a) -> Int }\npub fn g() -> Int = 1\n");
    t.file("app/src/x1.ker", "use app::geo::{Tr}\nimpl Tr[Int] { fn m(x: Int) -> Int = 1 }\n");
    t.file("app/src/x2.ker", "use app::geo::{Tr}\nimpl Tr[Int] { fn m(x: Int) -> Int = 2 }\n");
    // Batch reports the duplicate impl in `x2.ker`, which imports neither
    // `main.ker` nor `x1.ker`.
    let r = ker_in(&t, "app", &["check", "--json"]);
    assert!(r.out.contains("E_COHERENCE") && r.out.contains("pkg:app/src/x2.ker"), "{}", r.all());
    let (main, x1, x2) = (t.uri("app/src/main.ker"), t.uri("app/src/x1.ker"), t.uri("app/src/x2.ker"));
    let x1_src = "use app::geo::{Tr}\nimpl Tr[Int] { fn m(x: Int) -> Int = 1 }\n";
    let x2_src = "use app::geo::{Tr}\nimpl Tr[Int] { fn m(x: Int) -> Int = 2 }\n";
    let mut db = KerdDb::new();
    db.set_file(main.clone(), MAIN);
    db.set_file(x1.clone(), x1_src);
    db.set_file(x2.clone(), x2_src);
    assert!(codes(&mut db, &main).is_empty());
    assert!(codes(&mut db, &x1).is_empty());
    assert_eq!(codes(&mut db, &x2), vec!["E_COHERENCE"]);
    // Removing the other impl in an open buffer clears it.
    db.set_file(x1.clone(), "use app::geo::{Tr}\n");
    assert!(codes(&mut db, &x2).is_empty(), "{:?}", db.diagnostics(&x2));
    db.set_file(x1.clone(), x1_src);
    assert_eq!(codes(&mut db, &x2), vec!["E_COHERENCE"]);
    // A second `main` is a whole-package error too.
    let dup = format!("{MAIN}fn main() ! Console {{ println(\"x\") }}\n");
    t.file("app/src/main.ker", &dup);
    db.set_file(main.clone(), dup.as_str());
    let mut lsp = codes(&mut db, &main);
    lsp.dedup();
    let r = ker_in(&t, "app", &["check", "--json"]);
    for c in &lsp {
        assert!(r.out.contains(c.as_str()), "{c}: {}", r.all());
    }
    assert!(!lsp.is_empty());
}

#[test]
fn lsp_overlays_open_dependency_buffers() {
    let t = Temp::new("depopen");
    base(&t);
    let (main, lib) = (t.uri("app/src/main.ker"), t.uri("lib/src/lib.ker"));
    let mut db = KerdDb::new();
    db.set_file(main.clone(), MAIN);
    db.set_file(lib.clone(), "pub fn twice(x: Int) -> Int = x * 2\n");
    assert!(codes(&mut db, &main).is_empty());
    // Edited in the editor only: the dependency's buffer wins over disk.
    db.set_file(lib.clone(), "pub fn twice(x: Int) -> String = \"s\"\n");
    assert!(!codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
    db.set_file(lib.clone(), "pub fn twice(x: Int) -> Int = x * 2\n");
    assert!(codes(&mut db, &main).is_empty());
    // Closed again: disk is read (and stamped) once more.
    db.close_file(&lib);
    t.file("lib/src/lib.ker", "pub fn twice(x: Int) -> String = \"s\"\n");
    assert!(!codes(&mut db, &main).is_empty());
    t.file("lib/src/lib.ker", "pub fn twice(x: Int) -> Int = x * 2\n");
    assert!(codes(&mut db, &main).is_empty());
}

#[test]
fn lsp_tracks_missing_modules_and_files() {
    // Package: a module that does not exist yet.
    let t = Temp::new("newmod");
    base(&t);
    let src = "use app::extra\n\nfn main() ! Console {\n  println(show(extra::e()))\n}\n";
    t.file("app/src/main.ker", src);
    let uri = t.uri("app/src/main.ker");
    let mut db = KerdDb::new();
    db.set_file(uri.clone(), src);
    assert!(codes(&mut db, &uri).contains(&"E_UNKNOWN_MODULE".to_string()), "{:?}", db.diagnostics(&uri));
    // Created on disk with no notification: the next query sees it.
    t.file("app/src/extra.ker", "pub fn e() -> Int = 1\n");
    assert!(codes(&mut db, &uri).is_empty(), "{:?}", db.diagnostics(&uri));
    t.remove("app/src/extra.ker");
    assert!(codes(&mut db, &uri).contains(&"E_UNKNOWN_MODULE".to_string()), "{:?}", db.diagnostics(&uri));

    // Loose files: `use b` before `b.ker` exists.
    let t = Temp::new("newfile");
    let a = t.uri("a.ker");
    let mut db = KerdDb::new();
    db.set_file(a.clone(), "use b\nfn g() -> Int { b::f() }\n");
    assert!(codes(&mut db, &a).contains(&"E_UNKNOWN_MODULE".to_string()), "{:?}", db.diagnostics(&a));
    t.file("b.ker", "pub fn f() -> Int { 1 }\n");
    assert!(codes(&mut db, &a).is_empty());
    // A module opened in the editor that is not on disk resolves too.
    db.set_file(a.clone(), "use b\nuse c\nfn g() -> Int { b::f() + c::k() }\n");
    assert!(codes(&mut db, &a).contains(&"E_UNKNOWN_MODULE".to_string()), "{:?}", db.diagnostics(&a));
    db.set_file(t.uri("c.ker"), "pub fn k() -> Int { 2 }\n");
    assert!(codes(&mut db, &a).is_empty());
    db.close_file(&t.uri("c.ker"));
    assert!(codes(&mut db, &a).contains(&"E_UNKNOWN_MODULE".to_string()), "{:?}", db.diagnostics(&a));
}

#[test]
fn lsp_checks_tests_with_dev_dependencies() {
    let t = Temp::new("tests");
    base(&t);
    t.file("fx/ker.toml", &mani("fx", &[], &[]));
    t.file("fx/src/lib.ker", "pub fn fixture() -> Int { 7 }\n");
    t.file("app/ker.toml", &mani("app", &[("lib", "../lib")], &[("fx", "../fx")]));
    let test_src = "use fx\nuse lib\nfn helper() -> Int { fx::fixture() + lib::twice(1) }\n";
    t.file("app/tests/t.ker", test_src);
    let uri = t.uri("app/tests/t.ker");
    let mut db = KerdDb::new();
    db.set_file(uri.clone(), test_src);
    assert!(codes(&mut db, &uri).is_empty(), "{:?}", db.diagnostics(&uri));
    // The same import from `src/` is not allowed: dev-dependencies are for tests.
    let src_uri = t.uri("app/src/uses_fx.ker");
    t.file("app/src/uses_fx.ker", "use fx\npub fn y() -> Int { fx::fixture() }\n");
    db.set_file(src_uri.clone(), "use fx\npub fn y() -> Int { fx::fixture() }\n");
    assert!(!codes(&mut db, &src_uri).is_empty());
    let r = ker_in(&t, "app", &["check"]);
    assert_ne!(r.code, 0, "{}", r.all());
}

#[test]
fn lsp_definition_in_package_mode_returns_file_uris() {
    let t = Temp::new("def");
    base(&t);
    let uri = t.uri("app/src/main.ker");
    let mut db = KerdDb::new();
    db.set_file(uri.clone(), MAIN);
    assert!(codes(&mut db, &uri).is_empty());
    let line = MAIN.lines().position(|l| l.contains("lib::twice")).unwrap();
    let col = MAIN.lines().nth(line).unwrap().find("twice").unwrap() + 1;
    let loc = db.goto_definition(&uri, line, col).expect("definition of lib::twice");
    assert_eq!(loc.uri, t.uri("lib/src/lib.ker"));
    assert_eq!((loc.span.start, loc.span.end), (7, 12));
    let col = MAIN.lines().nth(line).unwrap().find("geo::g").unwrap() + 5;
    let loc = db.goto_definition(&uri, line, col).expect("definition of geo::g");
    assert_eq!(loc.uri, t.uri("app/src/geo.ker"));
    assert_eq!((loc.span.start, loc.span.end), (7, 8));
}

#[test]
fn hole_fills_never_break_an_open_importer() {
    let t = Temp::new("xcontract");
    let a_src = "pub fn f() -> Int { ?h }\npub fn zero() -> Int { 0 }\n";
    let cases = [
        ("contract", "use a\nfn g() -> Int { floor_div(10, a::f()) }\n"),
        ("requires", "use a\nfn need(n: Int) -> Int\n  requires n > 0\n{ n }\nfn g() -> Int { need(a::f()) }\n"),
    ];
    for (name, b_src) in cases {
        let dir = format!("{name}/");
        t.file(&format!("{dir}a.ker"), a_src);
        t.file(&format!("{dir}b.ker"), b_src);
        let (a, b) = (t.uri(&format!("{dir}a.ker")), t.uri(&format!("{dir}b.ker")));
        let mut db = KerdDb::new();
        db.set_file(a.clone(), a_src);
        db.set_file(b.clone(), b_src);
        let before = codes(&mut db, &b);
        let holes = db.holes(&a);
        assert_eq!(holes.len(), 1, "{name}");
        let offered: Vec<String> = holes[0].candidates.iter().map(|c| c.expr.clone()).collect();
        assert!(!offered.is_empty(), "{name}: no candidates");
        for bad in ["0", "zero()", "a::zero()"] {
            assert!(!offered.iter().any(|c| c == bad), "{name}: offered `{bad}` in {offered:?}");
        }
        // Every offered fill keeps the importer as it was.
        for c in &offered {
            let mut fresh = KerdDb::new();
            fresh.set_file(a.clone(), a_src.replace("?h", c));
            fresh.set_file(b.clone(), b_src);
            assert_eq!(codes(&mut fresh, &b), before, "{name}: `{c}` breaks b.ker");
        }
        // Ranks are dense after filtering.
        for (i, c) in holes[0].candidates.iter().enumerate() {
            assert_eq!(c.rank as usize, i + 1);
        }
        // Completion at the hole offers the same filtered list. Its search
        // and the one above each stop at a deadline of their own, so one may
        // have got further than the other: what the shorter list has, the
        // longer has in the same order, and neither offers a filtered fill.
        let comps: Vec<String> = db.completions(&a, 0, a_src.find("?h").unwrap(), "").into_iter().map(|c| c.label).collect();
        assert!(!comps.is_empty(), "{name}: no completions");
        for bad in ["0", "zero()", "a::zero()"] {
            assert!(!comps.iter().any(|c| c == bad), "{name}: completion offered `{bad}` in {comps:?}");
        }
        let (short, long) = if comps.len() <= offered.len() { (&comps, &offered) } else { (&offered, &comps) };
        let mut rest = long.iter();
        assert!(short.iter().all(|c| rest.any(|l| l == c)), "{name}: {comps:?} against {offered:?}");
    }
}

// ---------------------------------------------------------------------------
// 6. Seeded mixed open/disk fuzzer: LSP vs batch after every step

/// xorshift64*: deterministic and dependency-free.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn chance(&mut self, p: f64) -> bool {
        (self.next() % 10_000) as f64 / 10_000.0 < p
    }
}

const MODS: usize = 6;
const SLOTS: &[&[&str]] = &[
    &["pub struct S{k} { a: Int }", "struct S{k} { a: Int }", "pub struct S{k} { b: Int }", "pub struct S{k} { a: String }"],
    &["pub fn mk{k}() -> S{k} { S{k} { a: 1 } }", "pub fn mk{k}() -> S{k} { S{k} { a: one{k}() } }", ""],
    &["fn one{k}() -> Int { 1 }", "fn one{k}() -> Int { 2 }", "fn one{k}() -> String { \"s\" }"],
    &["pub fn f{k}(x: Int) -> Int { h{k}(x) }", "pub fn f{k}(x: String) -> Int { 1 }", "fn f{k}(x: Int) -> Int { x }", "pub total fn f{k}(x: Int) -> Int { h{k}(x) }"],
    &["fn h{k}(x: Int) -> Int { x }", "fn h{k}(x: Int) -> Int { x + 1 }", "fn h{k}(x: Int) -> Int { h{k}(x) }", "total fn h{k}(x: Int) -> Int { x }", ""],
    &["pub fn needs{k}(n: Int) -> Int\n  requires n > 0\n{ n }", "pub fn needs{k}(n: Int) -> Int { n }"],
    &["pub let p{k} = 3", "pub let p{k} = 0 - 1", ""],
];
const USES: &[&str] = &[
    "fn c{k}_{j}() -> Int { m{j}::f{j}(1) }",
    "fn d{k}_{j}() -> Int { m{j}::mk{j}().a }",
    "fn e{k}_{j}() -> Int { m{j}::needs{j}(m{j}::p{j}) }",
    "total fn t{k}_{j}(n: Int) -> Int { m{j}::f{j}(n) }",
];

#[derive(Clone)]
struct ModState {
    deps: std::collections::BTreeSet<usize>,
    slots: Vec<usize>,
    uses: std::collections::BTreeSet<(usize, usize)>,
}

fn render(k: usize, st: &ModState) -> String {
    let fill = |s: &str, j: usize| s.replace("{k}", &k.to_string()).replace("{j}", &j.to_string());
    let mut out = String::new();
    for j in &st.deps {
        out.push_str(&format!("use m{j}\n"));
    }
    for (s, &c) in SLOTS.iter().zip(&st.slots) {
        let line = fill(s[c], 0);
        if !line.is_empty() {
            out.push_str(&line);
            out.push('\n');
        }
    }
    for &(j, u) in &st.uses {
        if st.deps.contains(&j) {
            out.push_str(&fill(USES[u], j));
            out.push('\n');
        }
    }
    out
}

fn mutate(rng: &mut Rng, st: &mut ModState, k: usize) {
    if k == 0 || rng.chance(0.6) {
        let s = rng.below(SLOTS.len());
        st.slots[s] = rng.below(SLOTS[s].len());
    } else if rng.chance(0.4) {
        let j = rng.below(k);
        if !st.deps.remove(&j) {
            st.deps.insert(j);
        }
    } else {
        let u = (rng.below(k), rng.below(USES.len()));
        if !st.uses.remove(&u) {
            st.uses.insert(u);
        }
    }
}

/// Every diagnostic of `file` from batch `ker check --json` on `world` with
/// the open buffers laid over it: (code, start byte).
fn batch_diags(t: &Temp, world: &std::path::Path, bufs: &std::collections::BTreeMap<String, String>, file: &str, n: usize) -> Vec<(String, usize)> {
    let m = t.0.join(format!("mirror-{n}"));
    std::fs::create_dir_all(&m).unwrap();
    for e in std::fs::read_dir(world).unwrap() {
        let e = e.unwrap();
        std::fs::copy(e.path(), m.join(e.file_name())).unwrap();
    }
    for (name, text) in bufs {
        std::fs::write(m.join(name), text).unwrap();
    }
    let r = ker_at(t, &m, &["check", "--json", file]);
    let j = Json::parse(&r.out).unwrap_or_else(|e| panic!("{e}: {}", r.all()));
    let mut out: Vec<(String, usize)> = j
        .get("diagnostics")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter(|d| d.get("file").and_then(Json::as_str) == Some(file))
        .map(|d| (d.get("code").and_then(Json::as_str).unwrap().to_owned(), d.get("span").and_then(|s| s.get("start")).and_then(Json::as_i64).unwrap() as usize))
        .collect();
    out.sort();
    let _ = std::fs::remove_dir_all(&m);
    out
}

#[test]
fn mixed_open_and_disk_fuzz_agrees_with_batch() {
    const WALKS: u64 = 6;
    const STEPS: usize = 20;
    let mut mismatches = Vec::new();
    let mut compared = 0;
    for seed in 0..WALKS {
        let t = Temp::new("fuzz");
        let world = t.0.join("w");
        std::fs::create_dir_all(&world).unwrap();
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (seed + 1).wrapping_mul(0x1000_0000_01B3));
        let mut sts: Vec<ModState> = (0..MODS)
            .map(|k| {
                let mut deps: std::collections::BTreeSet<usize> = (0..k).filter(|_| rng.chance(0.5)).collect();
                if k > 0 && deps.is_empty() {
                    deps.insert(k - 1);
                }
                let uses = deps.iter().flat_map(|&j| [(j, rng.below(USES.len())), (j, rng.below(USES.len()))]).collect();
                ModState { deps, slots: vec![0; SLOTS.len()], uses }
            })
            .collect();
        let names: Vec<String> = (0..MODS).map(|k| format!("m{k}.ker")).collect();
        let mut disk: Vec<Option<String>> = (0..MODS).map(|k| Some(render(k, &sts[k]))).collect();
        for k in 0..MODS {
            std::fs::write(world.join(&names[k]), disk[k].as_ref().unwrap()).unwrap();
        }
        let uri = |k: usize| format!("file://{}", world.join(&names[k]).display());
        let mut db = KerdDb::new();
        let mut bufs: std::collections::BTreeMap<String, String> = Default::default();
        for _ in 0..=rng.below(2) {
            let k = rng.below(MODS);
            bufs.insert(names[k].clone(), disk[k].clone().unwrap());
            db.set_file(uri(k), disk[k].clone().unwrap());
        }
        let mut step = 0;
        while step < STEPS {
            let k = rng.below(MODS);
            let open = bufs.contains_key(&names[k]);
            let next = |rng: &mut Rng, sts: &mut Vec<ModState>| {
                mutate(rng, &mut sts[k], k);
                render(k, &sts[k])
            };
            let op = match rng.below(6) {
                0 | 1 if open => {
                    let text = next(&mut rng, &mut sts);
                    bufs.insert(names[k].clone(), text.clone());
                    db.set_file(uri(k), text);
                    "edit"
                }
                2 if !open && disk[k].is_some() => {
                    let text = next(&mut rng, &mut sts);
                    std::fs::write(world.join(&names[k]), &text).unwrap();
                    disk[k] = Some(text);
                    "disk"
                }
                3 if !open => {
                    let text = match &disk[k] {
                        Some(d) if rng.chance(0.7) => d.clone(),
                        _ => next(&mut rng, &mut sts),
                    };
                    bufs.insert(names[k].clone(), text.clone());
                    db.set_file(uri(k), text);
                    "open"
                }
                4 if open && bufs.len() > 1 => {
                    bufs.remove(&names[k]);
                    db.close_file(&uri(k));
                    "close"
                }
                5 if !open && disk[k].is_some() => {
                    std::fs::remove_file(world.join(&names[k])).unwrap();
                    disk[k] = None;
                    "delete"
                }
                5 if !open => {
                    let text = next(&mut rng, &mut sts);
                    std::fs::write(world.join(&names[k]), &text).unwrap();
                    disk[k] = Some(text);
                    "recreate"
                }
                _ => continue,
            };
            step += 1;
            for name in bufs.keys().cloned().collect::<Vec<_>>() {
                let k = names.iter().position(|n| *n == name).unwrap();
                let mut lsp: Vec<(String, usize)> = db.diagnostics(&uri(k)).into_iter().map(|d| (d.code, d.span.start)).collect();
                lsp.sort();
                let batch = batch_diags(&t, &world, &bufs, &name, step);
                compared += 1;
                if lsp != batch {
                    mismatches.push(format!("seed {seed} step {step} ({op} m{k}) {name}: lsp {lsp:?} batch {batch:?}"));
                }
            }
        }
    }
    assert!(compared >= (WALKS as usize) * STEPS, "only {compared} comparisons");
    assert!(mismatches.is_empty(), "{} mismatches:\n{}", mismatches.len(), mismatches.join("\n"));
}

// ---------------------------------------------------------------------------
// 7. docgen: list items and HTML comments

#[test]
fn fences_inside_list_items_run_and_comments_hide_them() {
    let f = "test \"must fail\" { assert(1 == 2) }";
    // (markdown, Ker fences CommonMark sees: checked against pandoc 3)
    let cases = [
        (format!("# T\n\n- item\n\n    ```ker\n    {f}\n    ```\n"), 1),
        (format!("# T\n\n- item\n\n  ```ker\n  {f}\n  ```\n"), 1),
        (format!("# T\n\n- ```ker\n  {f}\n  ```\n"), 1),
        (format!("# T\n\n1. item\n\n   ```ker\n   {f}\n   ```\n"), 1),
        (format!("# T\n\n10. item\n\n    ```ker\n    {f}\n    ```\n"), 1),
        (format!("# T\n\n123. item\n\n     ```ker\n     {f}\n     ```\n"), 1),
        (format!("# T\n\n1) item\n\n   ```ker\n   {f}\n   ```\n"), 1),
        (format!("# T\n\n-    item\n\n     ```ker\n     {f}\n     ```\n"), 1),
        (format!("# T\n\n- a\n  - b\n\n        ```ker\n        {f}\n        ```\n"), 0),
        (format!("# T\n\n- a\n  - b\n\n    ```ker\n    {f}\n    ```\n"), 1),
        (format!("# T\n\n> - item\n>\n>   ```ker\n>   {f}\n>   ```\n"), 1),
        (format!("# T\n\n- item\n\n  > ```ker\n  > {f}\n  > ```\n"), 1),
        (format!("# T\n\npara\n\n    ```ker\n    {f}\n    ```\n"), 0),
        (format!("# T\n\n- item\n\npara\n\n    ```ker\n    {f}\n    ```\n"), 0),
        (format!("# T\n\n- item\n\n     ```ker\n     {f}\n     ```\n"), 1),
        (format!("# T\n\n- item\n\n      ```ker\n      {f}\n      ```\n"), 0),
        (format!("# T\n\n- - -\n\n    ```ker\n    {f}\n    ```\n"), 0),
        (format!("# T\n\n* item\n\n  ~~~ker\n  {f}\n  ~~~\n"), 1),
        (format!("# T\n\n-\n  ```ker\n  {f}\n  ```\n"), 1),
        (format!("# T\n\n- item\n\n  ```ker\n  {f}\n```\n"), 1),
        (format!("# T\n\n<!--\n```ker\n{f}\n```\n-->\n"), 0),
        (format!("# T\n\n<!-- hidden -->\n```ker\n{f}\n```\n"), 1),
        (format!("# T\n\n<!--\nnote\n-->\n\n```ker\n{f}\n```\n"), 1),
        (format!("# T\n\n<!-- a\n``` b -->\n```ker\n{f}\n```\n"), 1),
    ];
    for (md, want) in &cases {
        let got = docgen::markdown_doctests("t.md", md).iter().filter(|d| !d.source.starts_with("E_DOCTEST_UNTERMINATED")).count();
        assert_eq!(got, *want, "{md}");
    }
    // End to end: the `10.` item's example runs and fails.
    let t = Temp::new("doc");
    let p = t.file("ordered.md", &cases[4].0);
    let r = ker(&t, &["doc", "--test", p.to_str().unwrap()]);
    assert_eq!(r.code, 1, "{}", r.all());
    assert!(r.all().contains("doctests: 0 passed, 1 failed"), "{}", r.all());
    let p = t.file("comment.md", &cases[20].0);
    let r = ker(&t, &["doc", "--test", p.to_str().unwrap()]);
    assert_eq!(r.code, 0, "{}", r.all());
}

/// A failing property in a doctest prints its counterexample but no
/// `ker test` replay command: the example lives in a page, not in a file
/// `ker test` could run.
#[test]
fn a_doctest_property_prints_no_ker_test_replay() {
    let t = Temp::new("doc-replay");
    let p = t.file("page.md", "# T\n\n```ker\ntest \"named\" (count: Int) { count < 0 }\n```\n");
    let r = ker(&t, &["doc", "--test", p.to_str().unwrap()]);
    assert_eq!(r.code, 1, "{}", r.all());
    assert!(r.all().contains("counterexample:") && !r.all().contains("replay:"), "{}", r.all());
}

// ---------------------------------------------------------------------------
// 8. --perf by binder identity

fn arr_main(body: &str) -> String {
    format!("fn fill(n: Int) -> Int {{\n  var xs = [0, 0, 0, 0, 0, 0, 0, 0]\n  var acc = 0\n  var prev = [1]\n{body}\n  acc + xs[0] + prev[0]\n}}\nfn main() ! Console {{ println(show(fill(1000))) }}\n")
}

#[test]
fn perf_copy_in_loop_uses_binders_hops_and_match() {
    let t = Temp::new("perf");
    let cases = [
        ("two_hops", true, arr_main("  for i in range(0, n) {\n    let a = xs\n    let b = a\n    xs[0] = i\n    acc += b[1]\n  }")),
        ("three_hops", true, arr_main("  for i in range(0, n) {\n    let a = xs\n    let b = (a, 1)\n    let (c, _) = b\n    xs[0] = i\n    acc += c[1]\n  }")),
        ("match_binder_live", true, arr_main("  for i in range(0, n) {\n    match (xs, i) {\n      (ys, _) => {\n        xs[0] = i\n        acc += ys[1]\n      },\n    }\n  }")),
        ("match_other_binder", false, arr_main("  for i in range(0, n) {\n    match (xs, i) {\n      (_, k) => {\n        xs[0] = k\n        acc += k\n      },\n    }\n  }")),
        ("hops_dead", false, arr_main("  for i in range(0, n) {\n    let a = xs\n    let b = a\n    acc += b[1]\n    xs[0] = i\n  }")),
        ("reassigned_alias", false, arr_main("  for i in range(0, n) {\n    var s = xs\n    s = prev\n    xs[0] = i\n    acc += s[0]\n  }")),
        ("shadow_outer", true, arr_main("  var scratch = prev\n  for i in range(0, n) {\n    if i < 0 {\n      var scratch = [0]\n      scratch[0] = 1\n    }\n    scratch = xs\n    xs[0] = i\n  }\n  acc += scratch[0]")),
        ("inner_local_dead", false, arr_main("  for i in range(0, n) {\n    var scratch = prev\n    xs[0] = i\n    scratch = xs\n    acc += scratch[0]\n  }")),
        ("shadowed_let", false, arr_main("  for i in range(0, n) {\n    let s = xs\n    let s = prev\n    xs[0] = i\n    acc += s[0]\n  }")),
        ("while_live", true, arr_main("  var i = 0\n  while i < n {\n    let s = xs\n    xs[0] = i\n    acc += s[1]\n    i += 1\n  }")),
    ];
    for (name, want, src) in cases {
        let p = t.file(&format!("{name}.ker"), &src);
        let r = ker(&t, &["check", "--perf", "--json", p.to_str().unwrap()]);
        assert_eq!(r.all().contains("W_PERF_COPY_IN_LOOP"), want, "{name}: {}", r.all());
    }
}

#[test]
fn offline_registry_pins_match_batch_and_editor_until_explicit_update() {
    let t = Temp::new("registry");
    base(&t);
    let manifest = format!("{}lib = {{ registry = \"../mirror\", version = \"^0.1.0\" }}\n", mani("app", &[], &[]));
    t.file("app/ker.toml", &manifest);
    let install = |v: &str, body: &str| {
        t.file(&format!("mirror/lib/{v}/ker.toml"), &mani("lib", &[], &[]).replace("0.1.0", v));
        t.file(&format!("mirror/lib/{v}/src/lib.ker"), body);
    };
    let original = "pub fn twice(x: Int) -> Int = x * 2\n";
    install("0.1.0", original);
    let uri = t.uri("app/src/main.ker");
    let mut db = KerdDb::new();
    db.set_file(&uri, MAIN);
    let check = |db: &mut KerdDb, why| agree(&t, db, &uri, why);
    assert!(check(&mut db, "unlocked").is_empty());
    assert!(!t.0.join("app/ker.lock").exists());
    let lock = || std::fs::read_to_string(t.0.join("app/ker.lock")).unwrap();
    assert_eq!(ker_in(&t, "app", &["lock"]).code, 0);
    let initial = lock();
    install("0.1.1", "pub fn other() -> Int = 3\n");
    assert!(check(&mut db, "new incompatible API is ignored").is_empty());
    for target in ["target", "../fresh"] {
        let r = ker_in(&t, "app", &["run", "--target-dir", target]);
        assert_eq!(r.out, "43\n", "{}", r.all());
    }
    assert_eq!(ker(&t, &["lock", "app"]).code, 0);
    assert_eq!(lock(), initial);
    t.file("app/ker.toml", &manifest.replace("^0.1.0", "=0.1.1"));
    assert_eq!(check(&mut db, "incompatible"), ["E_LOCK_STALE"]);
    t.file("app/ker.toml", &manifest);
    std::fs::create_dir(t.0.join("elsewhere")).unwrap();
    t.file("app/ker.toml", &manifest.replace("../mirror", "../elsewhere"));
    assert_eq!(check(&mut db, "different source"), ["E_LOCK_STALE"]);
    t.file("app/ker.toml", &manifest);
    t.remove("mirror/lib/0.1.0/ker.toml");
    assert_eq!(check(&mut db, "missing"), ["E_DEP_NOT_FOUND"]);
    assert_ne!(ker(&t, &["lock", "app"]).code, 0);
    install("0.1.0", "// changed\npub fn twice(x: Int) -> Int = x * 9\n");
    assert_eq!(check(&mut db, "tampered"), ["E_LOCK_DIGEST_MISMATCH"]);
    assert_ne!(ker(&t, &["lock", "app"]).code, 0);
    assert_eq!(lock(), initial);
    install("0.1.0", original);
    assert!(check(&mut db, "restored").is_empty());
    t.remove("mirror/lib/0.1.0/src/lib.ker");
    assert_eq!(check(&mut db, "file removed"), ["E_LOCK_DIGEST_MISMATCH"]);
    install("0.1.0", original);
    assert!(check(&mut db, "file restored").is_empty());
    assert_eq!(ker(&t, &["lock", "--update", "app"]).code, 0);
    assert!(lock().contains("version = \"0.1.1\""));
    assert!(!check(&mut db, "new API after update").is_empty());
    t.remove("app/ker.lock");
    assert!(!check(&mut db, "unlocked 0.1.1").is_empty());
    install("0.1.2", original);
    assert!(check(&mut db, "unlocked sees 0.1.2").is_empty());
}

#[test]
fn lock_includes_dev_closure_and_git_cache_is_explicit() {
    let t = Temp::new("git-lock");
    base(&t);
    let git = "lib = { git = \"https://example.invalid/lib\", rev = \"abcdef0\" }";
    t.file("app/ker.toml", &format!("{}{git}\n[dev-dependencies]\nfixtures = {{ path = \"../fixtures\" }}\n", mani("app", &[], &[])));
    t.file("fixtures/ker.toml", &mani("fixtures", &[("helper", "../helper")], &[]));
    t.file("fixtures/src/lib.ker", "pub fn val() -> Int = 1\n");
    t.file("helper/ker.toml", &mani("helper", &[], &[]));
    t.file("helper/src/lib.ker", "pub fn val() -> Int = 1\n");
    let run = |cmd| ker(&t, &[cmd, "--git-cache", "vendor", "app"]);
    assert!(run("lock").err.contains("E_DEP_GIT_NOT_VENDORED"));
    let uri = t.uri("app/src/main.ker");
    let mut db = KerdDb::new();
    db.set_file(&uri, MAIN);
    db.set_git_cache(Some(t.0.join("vendor")));
    assert_eq!(codes(&mut db, &uri), ["E_DEP_GIT_NOT_VENDORED"]);
    let dir = "vendor/https___example.invalid_lib/abcdef0";
    t.file(&format!("{dir}/ker.toml"), &mani("lib", &[], &[]));
    t.file(&format!("{dir}/src/lib.ker"), "pub fn twice(x: Int) -> Int = x * 2\n");
    assert!(codes(&mut db, &uri).is_empty());
    for cmd in ["lock", "check", "test", "audit", "run"] {
        let r = run(cmd);
        assert_eq!(r.code, 0, "{cmd}: {}", r.all());
    }
    let lock = std::fs::read_to_string(t.0.join("app/ker.lock")).unwrap();
    assert!(lock.contains("[package.helper]") && lock.contains("[package.fixtures]") && !lock.contains("vendor"));
    assert!(ker(&t, &["check", "app"]).err.contains("E_DEP_GIT_NOT_VENDORED"));
    t.file("helper/src/lib.ker", "// changed\n");
    assert_eq!(run("check").code, 0);
    for cmd in ["test", "audit", "lock"] {
        assert!(run(cmd).err.contains("E_LOCK_DIGEST_MISMATCH"));
    }
}

#[test]
fn warm_contract_locations_follow_comment_only_edits_on_both_backends() {
    let t = Temp::new("contract-location");
    base(&t);
    t.file("app/src/main.ker", "use lib\nfn main() { println(show(lib::pos(0))) }\n");
    let run = |mode: &str, target: &str| ker_in(&t, "app", &["run", mode, "--target-dir", target]);
    for (lines, line, span) in [(0, ":2:3", ":28..47]"), (7, ":9:3", ":105..124]")] {
        t.file("lib/src/lib.ker", &format!("{}pub fn pos(x: Int) -> Int\n  spec requires x > 0\n{{ x }}\n", "// New doc\n".repeat(lines)));
        for (mode, location) in [("--eval", line), ("--native-only", span)] {
            let warm = run(mode, "target");
            let cold = run(mode, &format!("../fresh-{mode}-{lines}"));
            assert_eq!((warm.code, cold.code), (3, 3), "{} {}", warm.all(), cold.all());
            assert_eq!(warm.err, cold.err);
            assert!(warm.err.contains(location), "{}", warm.err);
        }
    }
}

fn mirror_lib(t: &Temp, version: &str, factor: i32) {
    let dir = format!("mirror/lib/{version}");
    t.file(&format!("{dir}/ker.toml"), &mani("lib", &[], &[]).replace("0.1.0", version));
    t.file(&format!("{dir}/src/lib.ker"), &format!("pub fn twice(x: Int) -> Int = x * {factor}\n"));
}

const REGISTRY_LIB: &str = "lib = { registry = \"../mirror\", version = \"^0.1.0\" }\n";

#[test]
fn lock_normal_source_precedes_earlier_dev_alias_in_both_directions() {
    use ker::pkg::lock::{resolve_locked_workspace, Lockfile, ResolveOptions};
    let path = "lib = { path = \"../mirror/lib/0.1.0\" }\n";
    for (normal, dev, source) in [
        (REGISTRY_LIB, path, "registry+../mirror"),
        (path, REGISTRY_LIB, "path+../mirror/lib/0.1.0"),
    ] {
        let t = Temp::new("lock-alias");
        base(&t);
        mirror_lib(&t, "0.1.0", 2);
        t.file("app/ker.toml", &format!("{}{normal}[dev-dependencies]\na_dev = {{ path = \"../a_dev\" }}\n", mani("app", &[], &[])));
        t.file("a_dev/ker.toml", &format!("{}{dev}", mani("a_dev", &[], &[])));
        t.file("a_dev/src/lib.ker", "pub fn one() -> Int = 1\n");
        let root = t.0.join("app");
        let lock = ker(&t, &["lock", "app"]);
        assert_eq!(lock.code, 0, "{}", lock.all());
        let initial = Lockfile::load(&root).unwrap();
        let check = ker_in(&t, "app", &["check"]);
        assert_eq!(check.code, 0, "{source}: {}", check.all());
        assert_eq!(initial.packages["lib"].source.to_text(), source);
        assert_eq!(initial.packages["app"].dependencies, ["a_dev", "lib"]);
        let graph = resolve_locked_workspace(&root, &ResolveOptions { include_dev: true, ..Default::default() }).unwrap();
        assert_eq!(graph.order, ["lib", "a_dev", "app"]);
        // Older locks could store the dev source ID. Replacing it requires
        // explicit review even when both sources happen to share a directory.
        let mut old = initial.clone();
        old.packages.get_mut("lib").unwrap().source = ker::pkg::lock::LockSource::parse(
            if normal == path { "registry+../mirror" } else { "path+../mirror/lib/0.1.0" }
        ).unwrap();
        old.write(&root).unwrap();
        for cmd in ["check", "test", "lock"] {
            assert!(ker_in(&t, "app", &[cmd]).err.contains("E_LOCK_STALE"));
        }
        assert_eq!(Lockfile::load(&root).unwrap(), old);
        assert_eq!(ker_in(&t, "app", &["lock", "--update"]).code, 0);
        assert_eq!(Lockfile::load(&root).unwrap(), initial);
        mirror_lib(&t, "0.1.1", 3);
        if normal == path {
            // A new lock must still respect the selected normal path.
            t.remove("app/ker.lock");
            assert_eq!(ker_in(&t, "app", &["lock"]).code, 0);
            assert_eq!(Lockfile::load(&root).unwrap(), initial);
        }
        let uri = t.uri("app/src/main.ker");
        let mut db = KerdDb::new();
        db.set_file(&uri, MAIN);
        assert!(agree(&t, &mut db, &uri, "shared dev checkout").is_empty());
        for cmd in ["lock", "build", "run", "test", "audit", "hash", "graph", "iface"] {
            let r = ker_in(&t, "app", &[cmd]);
            assert_eq!(r.code, 0, "{source} {cmd}: {}", r.all());
            if cmd == "run" {
                assert_eq!(r.out, "43\n");
            }
        }
        assert_eq!(Lockfile::load(&root).unwrap(), initial);
        mirror_lib(&t, "0.1.0", 9);
        for cmd in ["check", "test", "lock"] {
            assert!(ker_in(&t, "app", &[cmd]).err.contains("E_LOCK_DIGEST_MISMATCH"));
        }
        assert_eq!(Lockfile::load(&root).unwrap(), initial);
    }
}

#[test]
fn lock_reconciles_new_and_removed_names_without_upgrading_retained_pins() {
    use ker::pkg::lock::Lockfile;
    let t = Temp::new("lock-reconcile");
    base(&t);
    let manifest = format!("{}{REGISTRY_LIB}", mani("app", &[], &[]));
    t.file("app/ker.toml", &manifest);
    mirror_lib(&t, "0.1.0", 2);
    let lock = || Lockfile::load(&t.0.join("app")).unwrap();
    let relock = || {
        let r = ker_in(&t, "app", &["lock"]);
        assert_eq!(r.code, 0, "{}", r.all());
    };
    relock();
    let first = lock();
    mirror_lib(&t, "0.1.1", 3);
    let uri = t.uri("app/src/main.ker");
    let mut db = KerdDb::new();
    db.set_file(&uri, MAIN);
    assert!(agree(&t, &mut db, &uri, "original pin").is_empty());
    for v in ["0.1.0", "0.1.2"] {
        t.file(&format!("mirror/extra/{v}/ker.toml"), &mani("extra", &[], &[]).replace("0.1.0", v));
        t.file(&format!("mirror/extra/{v}/src/lib.ker"), "pub fn val() -> Int = 4\n");
    }
    t.file("helper/ker.toml", &mani("helper", &[], &[]));
    t.file("helper/src/lib.ker", "pub fn val() -> Int = 5\n");
    t.file("fixtures/ker.toml", &mani("fixtures", &[("helper", "../helper")], &[]));
    t.file("fixtures/src/lib.ker", "pub fn val() -> Int = 6\n");
    let added = format!("{manifest}extra = {{ registry = \"../mirror\", version = \"^0.1.0\" }}\n[dev-dependencies]\nfixtures = {{ path = \"../fixtures\" }}\n");
    t.file("app/ker.toml", &added);
    assert_eq!(agree(&t, &mut db, &uri, "addition needs lock"), ["E_LOCK_MISSING_ENTRY"]);
    assert_eq!(lock(), first);
    relock();
    let expanded = lock();
    assert_eq!(expanded.packages["lib"], first.packages["lib"]);
    assert_eq!(expanded.packages["extra"].version.to_string(), "0.1.2");
    assert!(expanded.packages.contains_key("helper"));
    // Migrate a v1 lock that was generated without root dev dependencies.
    let app = t.0.join("app");
    let prod = ker::pkg::lock::resolve_locked_workspace(&app, &Default::default()).unwrap();
    prod.to_lockfile().write(&app).unwrap();
    assert_eq!(ker_in(&t, "app", &["check"]).code, 0);
    assert!(ker_in(&t, "app", &["test"]).err.contains("E_LOCK_MISSING_ENTRY"));
    relock();
    assert_eq!(lock(), expanded);
    assert!(agree(&t, &mut db, &uri, "added").is_empty());
    assert_eq!(ker_in(&t, "app", &["test"]).code, 0);
    t.file("app/ker.toml", &manifest);
    t.remove("mirror/extra/0.1.2/ker.toml");
    assert_eq!(agree(&t, &mut db, &uri, "removal needs lock"), ["E_LOCK_STALE"]);
    relock();
    assert_eq!(lock(), first);
    assert!(agree(&t, &mut db, &uri, "removed").is_empty());
    assert_eq!(ker_in(&t, "app", &["run"]).out, "43\n");
    assert_eq!(ker_in(&t, "app", &["lock", "--update"]).code, 0);
    assert_eq!(lock().packages["lib"].version.to_string(), "0.1.1");
    assert!(agree(&t, &mut db, &uri, "updated").is_empty());
    assert_eq!(ker_in(&t, "app", &["run"]).out, "64\n");
}

#[test]
fn lock_rejects_extra_positionals_without_writing() {
    let t = Temp::new("lock-arity");
    base(&t);
    for args in [&["lock", "app", "lib"][..], &["lock", "--update", "app", "--", "lib"]] {
        let r = ker(&t, args);
        assert_eq!(r.code, 2, "{}", r.all());
        assert!(r.err.contains("unexpected argument"));
        assert!(!t.0.join("app/ker.lock").exists());
    }
}

#[test]
fn lock_graph_edits_never_replace_a_bad_retained_pin() {
    let t = Temp::new("lock-retained");
    base(&t);
    let manifest = format!("{}{REGISTRY_LIB}", mani("app", &[], &[]));
    t.file("app/ker.toml", &manifest);
    mirror_lib(&t, "0.1.0", 2);
    assert_eq!(ker_in(&t, "app", &["lock"]).code, 0);
    mirror_lib(&t, "0.1.1", 3);
    t.file("newlib/ker.toml", &mani("newlib", &[], &[]));
    t.file("newlib/src/lib.ker", "pub fn val() -> Int = 1\n");
    let edited = format!("{manifest}newlib = {{ path = \"../newlib\" }}\n");
    let read = || std::fs::read_to_string(t.0.join("app/ker.lock")).unwrap();
    let initial = read();
    let reject = |code: &str| {
        let before = read();
        let r = ker_in(&t, "app", &["lock"]);
        assert!(r.code != 0 && r.err.contains(code), "{}", r.all());
        assert_eq!(read(), before);
    };
    t.file("app/ker.toml", &edited.replace("^0.1.0", "=0.1.1"));
    reject("E_LOCK_STALE");
    t.file("app/ker.toml", &edited.replace(REGISTRY_LIB, "lib = { path = \"../mirror/lib/0.1.0\" }\n"));
    reject("E_LOCK_STALE");
    t.file("app/ker.toml", &edited);
    t.remove("mirror/lib/0.1.0/ker.toml");
    reject("E_DEP_NOT_FOUND");
    mirror_lib(&t, "0.1.0", 9);
    reject("E_LOCK_DIGEST_MISMATCH");
    mirror_lib(&t, "0.1.0", 2);
    // A referenced package table missing from an existing lock is corruption.
    t.file("app/ker.lock", initial.split_once("[package.lib]").unwrap().0);
    reject("E_LOCK_SYNTAX");
    t.file("app/ker.lock", &initial);
    assert_eq!(ker_in(&t, "app", &["lock"]).code, 0);
    assert_eq!(ker_in(&t, "app", &["run"]).out, "43\n");
}
