//! v0.4-rc2 Stream B regressions (Astra and Fable v0.4-rc1 audits).
//!
//! * Laws: a literally-false effect law fails under a handler that drops
//!   the continuation (A7 / F-B6); qualified impl laws resolve against the
//!   dependency's trait (A6 / F-B7 / F-H4); `test laws E[a]` is rejected
//!   (F-B8); final state is observed and closures never compare equal by
//!   accident (F-B9); nullary trait laws run and test (F-H5).
//! * `E::record` / `E::replay` for any effect; replay checks operation,
//!   arguments and that the whole transcript was consumed (A15 / F-M3).
//! * Named arguments right of `|>` run in source order; dot-calls fill
//!   defaults (A9 / F-M6). `ker fmt` is idempotent on block defaults (F-M7).
//! * The evaluator traps unbounded recursion with exit 3 (F-H11).
//! * `ker check --json` hole candidates type-check (F-H9 / F-L3), and
//!   diagnostics never name `$default:` functions.
//! * kerd / LSP: transitive interface fingerprint (F-B5), fixpoint
//!   propagation (A10), `E_TCO` (F-H2), `E_MODULE_CYCLE` (F-H6), `didChange`
//!   clamping (F-H7), bounded `codeAction` (F-H8), batch-aligned imports and
//!   recoverable transport errors (F-M8 / F-L6).
//! * docgen fences (F-H1) and `--perf` liveness / back-end TCO (A20 / F-H10).

use std::{
    io::Cursor,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

use ker::ide::{docgen, kerd::KerdDb, lsp::*};
use ker::json::Json;

const KER: &str = env!("CARGO_BIN_EXE_ker");

// ---------------------------------------------------------------------------
// Harness

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A scratch directory removed on drop.
struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("ker-rc2b-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn file(&self, name: &str, src: &str) -> PathBuf {
        let p = self.0.join(name);
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::write(&p, src).unwrap();
        p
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

fn run(t: &Temp, args: &[&str], env: &[(&str, &str)]) -> Run {
    let mut cmd = Command::new(KER);
    cmd.args(args).current_dir(&t.0).env("HOME", t.0.join("home")).env("KER_HOME", t.0.join("kerhome"));
    for (k, v) in env {
        cmd.env(k, v);
    }
    let o: Output = cmd.output().expect("run ker");
    Run { code: o.status.code().unwrap_or(-1), out: String::from_utf8_lossy(&o.stdout).into_owned(), err: String::from_utf8_lossy(&o.stderr).into_owned() }
}

fn ker(t: &Temp, args: &[&str]) -> Run {
    run(t, args, &[])
}

fn json(r: &Run) -> Json {
    Json::parse(&r.out).unwrap_or_else(|e| panic!("not JSON ({e:?}): {}", r.all()))
}

fn codes(j: &Json, severity: &str) -> Vec<String> {
    j.get("diagnostics")
        .and_then(Json::as_array)
        .map(|ds| {
            ds.iter()
                .filter(|d| d.get("severity").and_then(Json::as_str) == Some(severity))
                .filter_map(|d| d.get("code").and_then(Json::as_str).map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Laws

const STATE: &str = "effect State[s] {\n  get() -> s\n  put(v: s) -> Unit\n  law put_put(a: s, b: s) { put(a); put(b) } == { put(b) }\n}\n";

#[test]
fn false_effect_law_fails_under_a_dropping_handler() {
    let t = Temp::new("l1");
    let p = t.file(
        "l1.ker",
        "effect Cell {\n  ctl get() -> Int\n  law absurd(v: Int) {\n    let _ = get()\n    false\n  }\n}\nfn drop_it(body: () -> a ! {Cell | e}) -> Int ! e {\n  handle body() {\n    get() => 0,\n    return(x) => 1,\n  }\n}\ntest laws Cell for drop_it\n",
    );
    let r = ker(&t, &["test", "--no-cache", p.to_str().unwrap()]);
    assert_ne!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("FAIL  law Cell::absurd for drop_it"), "{}", r.all());
    assert!(r.all().contains("the law returned false under the handler"), "{}", r.all());
}

#[test]
fn final_state_is_observed() {
    let t = Temp::new("l2");
    let p = t.file(
        "l2.ker",
        &format!("{STATE}fn sloppy(init: Int, body: () -> a ! {{State[Int] | e}}) -> a ! e {{\n  handle body() state s = init {{\n    get() => resume(s),\n    put(v) => {{\n      s = s + v\n      resume(())\n    }},\n  }}\n}}\ntest laws State[Int] for sloppy\n"),
    );
    let r = ker(&t, &["test", "--no-cache", p.to_str().unwrap()]);
    assert_ne!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("FAIL  law State[Int]::put_put for sloppy"), "{}", r.all());
}

#[test]
fn closures_with_different_captures_are_observably_different() {
    // `Acc` has no zero-argument probe, so the only difference between the
    // two sides is the state captured by the returned closure: it must not
    // compare equal by accident (rc1 passed this law).
    let t = Temp::new("l2b");
    let p = t.file(
        "l2b.ker",
        "effect Acc {\n  add(v: Int) -> Unit\n  law last_wins(a: Int, b: Int) { add(a); add(b) } == { add(b) }\n}\nfn sloppy(body: () -> a ! {Acc | e}) -> (a, () -> Int) ! e {\n  handle body() state s = 0 {\n    add(v) => {\n      s = s + v\n      resume(())\n    },\n    return(x) => {\n      let fin = s\n      (x, fn() { fin })\n    },\n  }\n}\ntest laws Acc for sloppy\n",
    );
    let r = ker(&t, &["test", "--no-cache", p.to_str().unwrap()]);
    assert_ne!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("FAIL  law Acc::last_wins for sloppy"), "{}", r.all());
    // A lawful handler of the same shape passes: equal captures are equal.
    let p = t.file("ok.ker", &std::fs::read_to_string(&p).unwrap().replace("s = s + v", "s = v"));
    let r = ker(&t, &["test", "--no-cache", p.to_str().unwrap()]);
    assert_eq!(r.code, 0, "{}", r.all());
}

#[test]
fn law_bindings_need_concrete_types() {
    let t = Temp::new("l3");
    let p = t.file(
        "l3.ker",
        "effect State[s] {\n  get() -> s\n  put(v: s) -> Unit\n  law get_put(v: s) {\n    put(v)\n    get() == v\n  }\n}\nfn run_state(init: b, body: () -> a ! {State[b] | e}) -> (a, b) ! e {\n  handle body() state s = init {\n    get() => resume(init),\n    put(v) => {\n      s = v\n      resume(())\n    },\n    return(x) => (x, s),\n  }\n}\ntest laws State[a] for run_state\n",
    );
    let r = ker(&t, &["test", "--no-cache", p.to_str().unwrap()]);
    assert_ne!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("E_LAW_BINDING") || r.all().contains("LAW BINDING"), "{}", r.all());
    assert!(r.all().contains("needs concrete type arguments"), "{}", r.all());
}

#[test]
fn nullary_trait_laws_run_and_test() {
    let t = Temp::new("l4");
    let p = t.file(
        "l4.ker",
        "trait Monoid[a] {\n  fn empty() -> a\n  fn combine(x: a, y: a) -> a\n  law empty_idem() { combine(empty(), empty()) == empty() }\n}\nimpl Monoid[Int] {\n  fn empty() -> Int = 0\n  fn combine(x: Int, y: Int) -> Int = x + y\n}\nfn main() ! Console { println(\"{combine(1, 2)}\") }\n",
    );
    let r = ker(&t, &["run", p.to_str().unwrap()]);
    assert_eq!((r.code, r.out.as_str()), (0, "3\n"), "{}", r.all());
    let r = ker(&t, &["test", "--no-cache", p.to_str().unwrap()]);
    assert_eq!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("ok    law Monoid[Int]::empty_idem"), "{}", r.all());
}

#[test]
fn qualified_impl_laws_resolve_to_the_dependency_trait() {
    let t = Temp::new("pk");
    t.file("dep/ker.toml", "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n");
    t.file(
        "dep/src/lib.ker",
        "pub trait Monoid[a] {\n  fn empty() -> a\n  fn combine(x: a, y: a) -> a\n  law left_id(x: a) { combine(empty(), x) == x }\n  law assoc(x: a, y: a, z: a) { combine(combine(x, y), z) == combine(x, combine(y, z)) }\n}\n\npub fn step(x: Int, by: Int = 1) -> Int = x + by\n",
    );
    t.file("app/ker.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\ndep = { path = \"../dep\" }\n");
    t.file(
        "app/src/main.ker",
        "use dep\n\n// Violates both laws of dep::Monoid.\nimpl dep::Monoid[Int] {\n  fn empty() -> Int = 1\n  fn combine(x: Int, y: Int) -> Int = x - y\n}\n\nfn main() -> Unit ! Console {\n  println(\"{dep::step(1)} {dep::combine(2, 3)}\")\n}\n\ntest \"anchor\" { assert(true) }\n",
    );
    let app = t.0.join("app");
    let app = app.to_str().unwrap();
    let r = ker(&t, &["run", app]);
    assert_eq!((r.code, r.out.as_str()), (0, "2 -1\n"), "{}", r.all());
    let r = ker(&t, &["test", "--no-cache", app]);
    assert_ne!(r.code, 0, "{}", r.all());
    for law in ["left_id", "assoc"] {
        assert!(r.all().contains(&format!("::{law}")) && r.all().contains("FAIL  law"), "{law}: {}", r.all());
    }
}

// ---------------------------------------------------------------------------
// Record / replay

#[test]
fn record_exists_for_lawless_effects() {
    let t = Temp::new("r1");
    let p = t.file(
        "r1.ker",
        "effect Ping { ping(n: Int) -> Int }\nfn h(body: () -> a ! {Ping | e}) -> a ! e {\n  handle body() { ping(n) => resume(n + 1) }\n}\nfn main() ! Console {\n  let (r, t) = h(fn() { Ping::record(fn() { ping(1) + ping(2) }) })\n  println(\"{r} {show(t)}\")\n}\n",
    );
    for args in [vec!["run"], vec!["run", "--native"]] {
        let mut a = args.clone();
        a.push(p.to_str().unwrap());
        let r = ker(&t, &a);
        assert_eq!(r.code, 0, "{args:?}: {}", r.all());
        assert!(r.out.starts_with("5 "), "{args:?}: {}", r.all());
        assert!(r.out.contains("Ping::Call::Ping(1)") && r.out.contains("Ping::Reply::Ping(3)"), "{args:?}: {}", r.all());
    }
}

/// `E::record` exists however the program names it, a trait's default
/// method included.
#[test]
fn record_exists_when_named_in_a_trait_default() {
    let t = Temp::new("r1d");
    let p = t.file(
        "r1d.ker",
        "effect Ping { ping(n: Int) -> Int }\ntrait Rec[a] {\n  fn go(x: a) -> Int ! Console {\n    let (r, t) = handle { Ping::record(fn() { ping(1) }) } { ping(n) => resume(n + 1) }\n    println(show(t))\n    r\n  }\n}\nimpl Rec[Int] {}\nfn main() ! Console { println(\"{go(3)}\") }\n",
    );
    for args in [vec!["run"], vec!["run", "--native"]] {
        let mut a = args.clone();
        a.push(p.to_str().unwrap());
        let r = ker(&t, &a);
        assert_eq!(r.code, 0, "{args:?}: {}", r.all());
        assert!(r.out.ends_with("\n2\n") && r.out.contains("Ping::Reply::Ping(2)"), "{args:?}: {}", r.all());
    }
}

/// `E::record` needs every operation of `E` to resume exactly once. That is
/// decided from each operation's resolved kind: a user type named `Never` is
/// an ordinary result, an alias of `Never` aborts. Recording an effect that
/// has an abortive or `multi` operation is refused where `E::record` is
/// named; an effect nobody records costs nothing.
#[test]
fn record_needs_every_operation_to_resume_once() {
    let t = Temp::new("r1k");
    let shadow = t.file(
        "shadow.ker",
        "type Never = Oops\neffect E { get() -> Never }\nfn work() -> Int ! E { let Oops = get(); 7 }\nfn main() ! Console {\n  let (a, tr) = handle { E::record(fn() { work() }) } { get() => resume(Oops) }\n  println(\"{a} {E::replay(tr, fn() { work() })}\")\n}\n",
    );
    for args in [vec!["run"], vec!["run", "--native"]] {
        let mut a = args.clone();
        a.push(shadow.to_str().unwrap());
        let r = ker(&t, &a);
        assert_eq!((r.code, r.out.as_str()), (0, "7 7\n"), "{args:?}: {}", r.all());
    }
    let refused = [
        ("alias Bot = Never\neffect E { fail() -> Bot; get() -> Int }\n", "fail() => 0, get() => resume(5)", "`fail` never resumes"),
        ("effect E { get() -> Int; multi flip() -> Bool }\n", "get() => resume(5), flip() => resume(true)", "`flip` is `multi`"),
    ];
    for (decl, clauses, why) in refused {
        for helper in ["E::record(fn() { work() })", "E::replay([], fn() { work() })"] {
            let src = format!("{decl}fn work() -> Int ! E {{ get() }}\nfn main() ! Console {{\n  let r = handle {{ {helper} }} {{ {clauses} }}\n  println(\"{{show(r)}}\")\n}}\n");
            let c = ker::driver::check_str("rec.ker", &src);
            let errs: Vec<_> = c.errors().collect();
            assert_eq!(errs.len(), 1, "{}", c.render());
            let name = &helper[..helper.find('(').unwrap()];
            let at = src.find(name).unwrap();
            assert_eq!((errs[0].code.as_str(), errs[0].span.start), ("E_NOT_RECORDABLE", at), "{}", c.render());
            assert!(errs[0].message.contains(&format!("`{name}` needs every operation of `E` to resume exactly once")) && errs[0].message.contains(why), "{}", errs[0].message);
        }
    }
    // A capability effect is handled only by a named handler.
    for helper in ["E::record(fn() { 1 })", "E::replay([], fn() { 1 })"] {
        let src = format!("cap effect E {{ get() -> Int }}\nfn main() ! Console {{\n  let r = {helper}\n  println(\"{{show(r)}}\")\n}}\n");
        let c = ker::driver::check_str("rec.ker", &src);
        let errs: Vec<_> = c.errors().collect();
        let name = &helper[..helper.find('(').unwrap()];
        assert_eq!((errs[0].code.as_str(), errs[0].span.start), ("E_NOT_RECORDABLE", src.find(name).unwrap()), "{}", c.render());
        assert!(errs[0].message.contains("capability effect") && !errs.iter().any(|d| d.code == "E_UNBOUND"), "{}", c.render());
    }
    // Without a use, the same effects check, laws or not.
    for decl in ["alias Bot = Never\neffect E { fail() -> Bot; get() -> Int\n  law same() { get() == get() } }\n", "effect E { get() -> Int; multi flip() -> Bool }\n"] {
        let c = ker::driver::check_str("rec.ker", &format!("{decl}fn main() {{ () }}\n"));
        assert!(c.ok(), "{}", c.render());
    }
}

const REPLAY: &str = "effect State[s] {\n  get() -> s\n  put(v: s) -> Unit\n}\nfn run_state(init: Int, body: () -> a ! {State[Int] | e}) -> (a, Int) ! e {\n  handle body() state s = init {\n    get() => resume(s),\n    put(v) => {\n      s = v\n      resume(())\n    },\n    return(x) => (x, s),\n  }\n}\n";

fn replay_program(replayed: &str) -> String {
    format!("{REPLAY}fn main() ! Console {{\n  let ((r, trace), s) = run_state(5, fn() {{ State::record(fn() {{ put(get() + 1); get() }}) }})\n  println(\"{{r}} {{s}}\")\n  let again = State::replay(trace, fn() {{ {replayed} }})\n  println(\"replayed {{again}}\")\n}}\n")
}

#[test]
fn replay_follows_the_transcript_exactly() {
    let t = Temp::new("r2");
    // The same calls replay.
    let ok = t.file("ok.ker", &replay_program("put(get() + 1); get()"));
    let r = ker(&t, &["run", ok.to_str().unwrap()]);
    assert_eq!((r.code, r.out.as_str()), (0, "6 6\nreplayed 6\n"), "{}", r.all());
    // Different arguments, a different operation, or a transcript left
    // unconsumed all trap.
    for (tag, body) in [("args", "put(get() + 1000); get()"), ("op", "let _ = get(); get()"), ("short", "get()")] {
        let p = t.file(&format!("{tag}.ker"), &replay_program(body));
        for args in [vec!["run"], vec!["run", "--native"]] {
            let mut a = args.clone();
            a.push(p.to_str().unwrap());
            let r = ker(&t, &a);
            assert_eq!(r.code, 3, "{tag} {args:?}: {}", r.all());
            assert!(r.all().contains("replay_follows_the_recorded_transcript"), "{tag} {args:?}: {}", r.all());
        }
    }
}

// ---------------------------------------------------------------------------
// Named and dot-call arguments, fmt

#[test]
fn piped_named_args_run_in_source_order() {
    let t = Temp::new("o1");
    let p = t.file(
        "o1.ker",
        "fn note(tag: String, v: Int) -> Int ! Stdout {\n  println(tag)\n  v\n}\nfn sub3(a: Int, b: Int, c: Int = 100) -> Int = a + b * 10 + c\nfn main() ! Console {\n  let r1 = sub3(1, c: note(\"c\", 3), b: note(\"b\", 2))\n  println(\"{r1}\")\n  let r2 = 1 |> sub3(c: note(\"c\", 3), b: note(\"b\", 2))\n  println(\"{r2}\")\n}\n",
    );
    for args in [vec!["run"], vec!["run", "--native"]] {
        let mut a = args.clone();
        a.push(p.to_str().unwrap());
        let r = ker(&t, &a);
        assert_eq!((r.code, r.out.as_str()), (0, "c\nb\n24\nc\nb\n24\n"), "{args:?}: {}", r.all());
    }
}

#[test]
fn dot_calls_fill_defaults() {
    let t = Temp::new("dot");
    let p = t.file(
        "d.ker",
        "struct P { x: Int }\nfn shift(p: P, by: Int = 10) -> Int = p.x + by\nfn main() ! Console {\n  let p = P { x: 1 }\n  println(\"{shift(p)} {p.shift(by: 2)}\")\n  println(\"{p.shift()}\")\n}\n",
    );
    for args in [vec!["run"], vec!["run", "--native"]] {
        let mut a = args.clone();
        a.push(p.to_str().unwrap());
        let r = ker(&t, &a);
        assert_eq!((r.code, r.out.as_str()), (0, "11 3\n11\n"), "{args:?}: {}", r.all());
    }
}

#[test]
fn fmt_is_idempotent_on_block_defaults() {
    let src = "struct Cfg {\n  n: Int = {\n    // c\n    let k = 2\n    k * 3\n  },\n}\n\nfn f(x: Int = {\n  let y = 1\n  y + 1\n}) -> Int = x\n\nfn main() ! Console {\n  println(\"{Cfg {}.n} {f()}\")\n}\n";
    let once = ker::fmt::format_source(src).expect("formats");
    let twice = ker::fmt::format_source(&once).expect("formats again");
    assert_eq!(once, twice);
    assert!(once.contains("// c"), "{once}");
    let t = Temp::new("fmt");
    let p = t.file("f.ker", &once);
    let r = ker(&t, &["run", p.to_str().unwrap()]);
    assert_eq!((r.code, r.out.as_str()), (0, "6 2\n"), "{}", r.all());
}

// ---------------------------------------------------------------------------
// Evaluator depth

#[test]
fn unbounded_recursion_traps_cleanly() {
    let t = Temp::new("stack");
    let p = t.file("s.ker", "fn f(n: Int) -> Int { 1 + f(n + 1) }\nfn main() ! Console { println(show(f(0))) }\n");
    let start = Instant::now();
    let r = ker(&t, &["run", p.to_str().unwrap()]);
    assert_eq!(r.code, 3, "{}", r.all());
    assert!(r.all().contains("STACK OVERFLOW") && r.all().contains("E_TRAP_STACK_OVERFLOW") || r.all().contains("stack overflow"), "{}", r.all());
    assert!(start.elapsed().as_secs() < 60);
    // Deep but bounded recursion still runs.
    let p = t.file("ok.ker", "fn f(n: Int) -> Int = if n == 0 { 0 } else { 1 + f(n - 1) }\nfn main() ! Console { println(show(f(100000))) }\n");
    let r = ker(&t, &["run", p.to_str().unwrap()]);
    assert_eq!((r.code, r.out.as_str()), (0, "100000\n"), "{}", r.all());
}

// ---------------------------------------------------------------------------
// Holes and `$default:` names

fn hole_candidates(j: &Json) -> Vec<String> {
    let mut out = Vec::new();
    for h in j.get("holes").and_then(Json::as_array).into_iter().flatten() {
        for c in h.get("candidates").and_then(Json::as_array).into_iter().flatten() {
            if c.get("remaining_holes").and_then(Json::as_array).is_none_or(|r| r.is_empty()) {
                out.push(c.get("expr").and_then(Json::as_str).unwrap_or_default().to_owned());
            }
        }
    }
    out
}

#[test]
fn batch_hole_candidates_type_check() {
    let t = Temp::new("holes");
    let cases = [
        ("self_const", "let c: Int = ?h\nfn main() ! Console { println(show(c)) }\n"),
        ("shadow", "fn x() -> Int { 1 }\nfn f(n: Int) -> Int {\n  let x = \"str\"\n  ?h\n}\n"),
        ("never", "fn f() -> Never { ?h }\n"),
        ("effect", "effect Ask { ask() -> Int }\nfn pure_one(n: Int) -> Int { ?h }\nfn eff() -> Int ! {Ask} { ?k }\n"),
        ("default_arg", "fn f(x: Int = ?h) -> Int { x }\n"),
        ("struct_default", "struct S { a: Int = ?h }\n"),
        ("two", "fn f(a: Int, b: Bool) -> (Int, Bool) { (?x, ?y) }\n"),
    ];
    for (name, src) in cases {
        let p = t.file(&format!("{name}.ker"), src);
        let j = json(&ker(&t, &["check", "--json", p.to_str().unwrap()]));
        for c in hole_candidates(&j) {
            assert!(!c.contains('$'), "{name}: synthetic candidate {c}");
            // Fill every hole with this candidate where it fits and recheck.
            let mut filled = src.to_owned();
            for h in j.get("holes").and_then(Json::as_array).unwrap().iter().rev() {
                let cands: Vec<&str> = h.get("candidates").and_then(Json::as_array).into_iter().flatten().filter_map(|x| x.get("expr").and_then(Json::as_str)).collect();
                if !cands.contains(&c.as_str()) {
                    continue;
                }
                let s = h.get("span").unwrap();
                let (a, b) = (s.get("start").and_then(Json::as_i64).unwrap() as usize, s.get("end").and_then(Json::as_i64).unwrap() as usize);
                filled.replace_range(a..b, &c);
            }
            let q = t.file(&format!("{name}_filled.ker"), &filled);
            let j2 = json(&ker(&t, &["check", "--json", q.to_str().unwrap()]));
            assert!(codes(&j2, "error").is_empty(), "{name}: `{c}` does not type-check: {:?}\n{filled}", codes(&j2, "error"));
        }
        for d in j.get("diagnostics").and_then(Json::as_array).into_iter().flatten() {
            for r in d.get("repairs").and_then(Json::as_array).into_iter().flatten() {
                assert!(!r.get("replacement").and_then(Json::as_str).unwrap_or_default().contains('$'), "{name}: {}", d.to_compact());
            }
        }
    }
}

#[test]
fn diagnostics_never_name_default_functions() {
    let t = Temp::new("dflt");
    let p = t.file("d.ker", "fn g(y: Int = h()) -> Int { y }\nfn h() -> Int ! Console { 1 }\nfn main() ! Console { println(show(g())) }\n");
    let r = ker(&t, &["check", "--json", p.to_str().unwrap()]);
    assert!(!r.out.contains("$default"), "{}", r.out);
    let j = json(&r);
    assert!(codes(&j, "error").contains(&"E_UNHANDLED_EFFECT".to_string()), "{}", r.out);
    assert!(r.out.contains("default of `g.y`"), "{}", r.out);
    // No signature repair for a signature that does not exist in the source.
    for d in j.get("diagnostics").and_then(Json::as_array).into_iter().flatten() {
        if d.get("code").and_then(Json::as_str) == Some("E_UNHANDLED_EFFECT") {
            assert!(d.get("repairs").and_then(Json::as_array).is_none_or(|r| r.is_empty()), "{}", d.to_compact());
        }
    }
    let r = ker(&t, &["check", p.to_str().unwrap()]);
    assert!(!r.all().contains("$default"), "{}", r.all());
}

// ---------------------------------------------------------------------------
// kerd / LSP

fn error_codes(db: &mut KerdDb, uri: &str) -> Vec<String> {
    let mut v: Vec<String> = db.diagnostics(uri).into_iter().filter(|d| d.is_error()).map(|d| d.code).collect();
    v.sort();
    v
}

#[test]
fn private_types_behind_pub_signatures_invalidate_dependents() {
    let mut db = KerdDb::new();
    db.set_file("b.ker", "struct S { a: Int }\npub fn mk() -> S { S { a: 1 } }\n");
    db.set_file("a.ker", "use b\nfn g() -> Int { b::mk().a }\n");
    assert!(error_codes(&mut db, "a.ker").is_empty());
    db.set_file("b.ker", "struct S { c: Int }\npub fn mk() -> S { S { c: 1 } }\n");
    assert_eq!(error_codes(&mut db, "a.ker"), vec!["E_RECORD_FIELD"]);

    // A private `use` decides what the pub signature's `T` means.
    let mut db = KerdDb::new();
    db.set_file("x.ker", "pub type T = Mk(Int)\n");
    db.set_file("y.ker", "pub type T = Mk(String)\n");
    db.set_file("b.ker", "use x::{T, Mk}\npub fn f() -> T { Mk(1) }\n");
    db.set_file("a.ker", "use b\nuse x::{Mk}\nfn g() -> Int {\n  match b::f() { Mk(n) => n }\n}\n");
    assert!(error_codes(&mut db, "a.ker").is_empty());
    db.set_file("b.ker", "use y::{T, Mk}\npub fn f() -> T { Mk(\"s\") }\n");
    assert!(!error_codes(&mut db, "a.ker").is_empty());
    db.set_file("b.ker", "use x::{T, Mk}\npub fn f() -> T { Mk(1) }\n");
    assert!(error_codes(&mut db, "a.ker").is_empty());
}

#[test]
fn invalidation_reaches_a_fixpoint() {
    // client -> util -> base, where util only starts importing base in an
    // edit (Astra A10): client must learn its new dependency.
    let mut db = KerdDb::new();
    db.set_file("base.ker", "pub fn get() -> Int { 1 }\n");
    db.set_file("util.ker", "pub fn n() -> Int { 1 }\n");
    db.set_file("client.ker", "use util\nfn c() -> Int { util::n() }\n");
    assert!(error_codes(&mut db, "client.ker").is_empty());
    db.set_file("util.ker", "use base\npub fn n() -> Int { base::get() }\n");
    assert!(error_codes(&mut db, "client.ker").is_empty());
    db.set_file("base.ker", "pub fn get() -> Bool { true }\n");
    let c = db.checked("client.ker").unwrap();
    let base = c.sources.files().iter().find(|f| f.name == "base.ker").expect("client depends on base");
    assert!(base.text.contains("Bool"), "client still checked against the old base");
    assert_eq!(error_codes(&mut db, "util.ker"), vec!["E_TYPE_MISMATCH"]);
}

#[test]
fn lsp_reports_backend_tco_and_module_cycles() {
    let mut db = KerdDb::new();
    db.set_file("t.ker", include_str!("rc2/a14_fbip_unique_mutual.ker"));
    assert_eq!(error_codes(&mut db, "t.ker"), vec!["E_TCO", "E_TCO"]);

    let mut db = KerdDb::new();
    db.set_file("a.ker", "use b\npub fn f() -> Int { 1 }\n");
    db.set_file("b.ker", "use a\npub fn g() -> Int { 2 }\n");
    assert_eq!(error_codes(&mut db, "a.ker"), vec!["E_MODULE_CYCLE"]);
    assert_eq!(error_codes(&mut db, "b.ker"), vec!["E_MODULE_CYCLE"]);
}

fn frame(msg: &str) -> Vec<u8> {
    format!("Content-Length: {}\r\n\r\n{}", msg.len(), msg).into_bytes()
}

fn session(input: Vec<u8>) -> (bool, Vec<Json>) {
    let mut server = LspServer::new();
    let mut output = Vec::new();
    let clean = server.run(&mut Cursor::new(input), &mut output).expect("transport");
    let mut cursor = Cursor::new(output);
    let mut msgs = Vec::new();
    while let Some(body) = read_lsp_message(&mut cursor).unwrap() {
        msgs.push(Json::parse(&body).unwrap());
    }
    (clean, msgs)
}

fn open(uri: &str, text: &str) -> String {
    Json::obj()
        .with("jsonrpc", "2.0")
        .with("method", "textDocument/didOpen")
        .with("params", Json::obj().with("textDocument", Json::obj().with("uri", uri).with("languageId", "ker").with("version", 1i64).with("text", text)))
        .to_compact()
}

fn last_codes(msgs: &[Json], uri: &str) -> Vec<String> {
    msgs.iter()
        .filter(|m| m.get("method").and_then(Json::as_str) == Some("textDocument/publishDiagnostics"))
        .filter(|m| m.get("params").and_then(|p| p.get("uri")).and_then(Json::as_str) == Some(uri))
        .last()
        .and_then(|m| m.get("params")?.get("diagnostics")?.as_array().map(<[Json]>::to_vec))
        .unwrap_or_default()
        .iter()
        .filter_map(|d| d.get("code").and_then(Json::as_str).map(str::to_owned))
        .collect()
}

const INIT: &str = r#"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{}}"#;
const SHUTDOWN: &str = r#"{"jsonrpc":"2.0","id":99,"method":"shutdown"}"#;
const EXIT: &str = r#"{"jsonrpc":"2.0","method":"exit"}"#;

#[test]
fn did_change_clamps_positions_and_ignores_range_length() {
    let uri = "file:///rc2b/clamp.ker";
    for change in [
        // End character far past the end of the line.
        r#"{"range":{"start":{"line":0,"character":0},"end":{"line":0,"character":100}},"text":"fn f() -> Int { \"s\" }"}"#,
        // A deprecated `rangeLength` that disagrees with the range.
        r#"{"range":{"start":{"line":0,"character":16},"end":{"line":0,"character":17}},"rangeLength":5,"text":"\"s\""}"#,
        // An end line past the end of the document.
        r#"{"range":{"start":{"line":0,"character":16},"end":{"line":0,"character":17}},"text":"\"s\""},{"range":{"start":{"line":7,"character":0},"end":{"line":9,"character":3}},"text":"\n"}"#,
    ] {
        let edit = format!(r#"{{"jsonrpc":"2.0","method":"textDocument/didChange","params":{{"textDocument":{{"uri":"{uri}","version":2}},"contentChanges":[{change}]}}}}"#);
        let mut input = Vec::new();
        for m in [INIT, &open(uri, "fn f() -> Int { 1 }\n"), &edit, SHUTDOWN, EXIT] {
            input.extend(frame(m));
        }
        let (clean, msgs) = session(input);
        assert!(clean);
        assert_eq!(last_codes(&msgs, uri), vec!["E_TYPE_MISMATCH"], "{change}");
    }
}

#[test]
fn transport_errors_answer_and_keep_serving() {
    let uri = "file:///rc2b/t.ker";
    let mut input = Vec::new();
    input.extend(frame(INIT));
    // A malformed header block and a body that is not UTF-8: each gets a
    // JSON-RPC error and the server goes on.
    input.extend(b"Content-Length: nope\r\n\r\n");
    input.extend(b"Content-Length: 2\r\n\r\n\xff\xfe");
    input.extend(frame(&open(uri, "fn f() -> Int { \"s\" }\n")));
    input.extend(frame(SHUTDOWN));
    input.extend(frame(EXIT));
    let (clean, msgs) = session(input);
    assert!(clean, "the server must keep serving after transport errors");
    let errors = msgs.iter().filter(|m| m.get("error").and_then(|e| e.get("code")).and_then(Json::as_i64) == Some(-32700)).count();
    assert_eq!(errors, 2, "{msgs:?}");
    assert_eq!(last_codes(&msgs, uri), vec!["E_TYPE_MISMATCH"]);
    // v1.2 (Astra + Fable): a body over the size limit is refused at once
    // and ends the session; its bytes are never drained.
    let mut input = frame(INIT);
    input.extend(format!("Content-Length: {}\r\n\r\n", MAX_LSP_MESSAGE_BYTES + 1).into_bytes());
    input.extend(std::iter::repeat_n(b' ', MAX_LSP_MESSAGE_BYTES + 1));
    input.extend(frame(&open(uri, "fn f() -> Int { \"s\" }\n")));
    let mut cursor = Cursor::new(input);
    let mut out = Vec::new();
    let refused = LspServer::new().run(&mut cursor, &mut out);
    assert!(refused.as_ref().is_err_and(|e| e.contains("too large")), "{refused:?}");
    assert!((cursor.position() as usize) < 64 * 1024, "the oversized body must not be drained");
    // End of input inside a header block ends the session without a panic.
    let mut input = frame(INIT);
    input.extend(b"Content-Length: 10\r\n");
    let mut server = LspServer::new();
    let mut out = Vec::new();
    assert_eq!(server.run(&mut Cursor::new(input), &mut out), Ok(false));
}

#[test]
fn lsp_imports_resolve_like_the_batch_driver() {
    let t = Temp::new("imports");
    let main = "use util\nfn g() -> Int { util::h() }\n";
    let util = "pub fn h() -> Int { 1 }\n";
    // An unopened sibling on disk resolves, as in batch.
    let m = t.file("w3/main.ker", main);
    t.file("w3/util.ker", util);
    let uri = format!("file://{}", m.display());
    let mut db = KerdDb::new();
    db.set_file(uri.clone(), main);
    assert!(error_codes(&mut db, &uri).is_empty(), "{:?}", db.diagnostics(&uri));
    // A module open in another directory does not.
    let m = t.file("w1/main.ker", main);
    let u = t.file("w2/util.ker", util);
    let (mu, uu) = (format!("file://{}", m.display()), format!("file://{}", u.display()));
    let mut db = KerdDb::new();
    db.set_file(uu, util);
    db.set_file(mu.clone(), main);
    let mut lsp = error_codes(&mut db, &mu);
    let batch = json(&ker(&t, &["check", "--json", m.to_str().unwrap()]));
    let mut batch = codes(&batch, "error");
    lsp.sort();
    batch.sort();
    assert_eq!(lsp, batch);
    assert!(lsp.contains(&"E_UNKNOWN_MODULE".to_string()), "{lsp:?}");
}

#[test]
fn code_action_on_a_large_file_is_bounded() {
    let mut src: String = (0..1000).map(|i| format!("fn f{i}(x: Int) -> Int {{ x + {i} }}\n")).collect();
    src.extend((0..4).map(|k| format!("fn g{k}(a: Int, b: Int) -> Int {{ ?h{k} }}\n")));
    let mut db = KerdDb::new();
    db.set_file("p.ker", src.clone());
    let _ = db.diagnostics("p.ker");
    let start = Instant::now();
    let holes = db.holes("p.ker");
    let first = start.elapsed();
    assert_eq!(holes.len(), 4);
    assert!(holes.iter().all(|h| !h.candidates.is_empty()));
    assert!(first.as_secs_f64() < 2.0, "codeAction synthesis took {first:?}");
    // A second request on the same revision is served from the cache.
    let start = Instant::now();
    assert_eq!(db.holes("p.ker"), holes);
    assert!(start.elapsed().as_secs_f64() < 0.5);
    // Every offered fill type-checks.
    for h in &holes {
        for c in &h.candidates {
            let mut filled = src.clone();
            filled.replace_range(h.span.start..h.span.end, &c.expr);
            let checked = ker::driver::check_str("p.ker", &filled);
            assert!(checked.ok(), "`{}` for ?{}: {}", c.expr, h.name, checked.render());
        }
    }
}

// ---------------------------------------------------------------------------
// docgen

#[test]
fn fences_follow_commonmark_and_info_strings() {
    use docgen::DocTestMode::*;
    assert_eq!(docgen::fence_mode("ker"), Some(Run));
    assert_eq!(docgen::fence_mode("Ker"), Some(Run));
    assert_eq!(docgen::fence_mode("ker title=\"x\""), Some(Run));
    assert_eq!(docgen::fence_mode("ker,no_run"), Some(NoRun));
    assert_eq!(docgen::fence_mode("ker, compile_fail"), Some(CompileFail));
    assert_eq!(docgen::fence_mode("KER,ignore"), Some(Ignore));
    assert_eq!(docgen::fence_mode("rust"), None);
    assert_eq!(docgen::fence_mode(""), None);
    let md = "# t\n\n````ker\nlet a = 1\n```\nnot a close\n```\n````\n\n~~~Ker\nassert(true)\n~~~\n\n```ker\nassert(true)\n";
    let tests = docgen::markdown_doctests("t.md", md);
    assert_eq!(tests.iter().map(|t| (t.line, t.mode)).collect::<Vec<_>>(), vec![(3, Run), (10, Run), (14, Malformed)]);
    assert!(tests[0].source.contains("not a close"));
    assert!(tests[2].source.contains("E_DOCTEST_UNTERMINATED"));
}

#[test]
fn doctests_fail_loudly_and_time_out() {
    let t = Temp::new("doc");
    let p = t.file(
        "lib.ker",
        "/// Tilde fence that fails.\n/// ~~~ker\n/// assert(1 == 2)\n/// ~~~\npub fn a() -> Int { 1 }\n\n/// Four backticks.\n/// ````Ker title=\"x\"\n/// assert(2 == 2)\n/// ````\npub fn b() -> Int { 2 }\n\n/// Compiles, never runs.\n/// ```ker,no_run\n/// fn spin(n: Int) -> Int { spin(n) }\n/// fn main() { let _ = spin(0) }\n/// ```\npub fn c() -> Int { 3 }\n\n/// Runs forever.\n/// ```ker\n/// fn spin(n: Int) -> Int { if n < 0 { 0 } else { spin(n + 1) } }\n/// fn main() { let _ = spin(0) }\n/// ```\npub fn d() -> Int { 4 }\n\n/// Unterminated.\n/// ```ker\n/// assert(true)\npub fn e() -> Int { 5 }\n",
    );
    let start = Instant::now();
    let r = run(&t, &["doc", "--test", p.to_str().unwrap()], &[("KER_DOCTEST_TIMEOUT_SECS", "2")]);
    assert!(start.elapsed().as_secs() < 60);
    assert_eq!(r.code, 1, "{}", r.all());
    assert!(r.all().contains("doctests: 2 passed, 3 failed, 0 skipped"), "{}", r.all());
    assert!(r.all().contains("E_DOCTEST_TIMEOUT"), "{}", r.all());
    assert!(r.all().contains("E_DOCTEST_UNTERMINATED"), "{}", r.all());
    assert!(r.all().contains("assertion failed: 1 == 2"), "{}", r.all());
    // A Markdown page gets the same fence rules.
    let md = t.file("guide.md", "# Guide\n\n~~~ker\nassert(1 == 2)\n~~~\n\n```ker\nassert(true)\n");
    let r = ker(&t, &["doc", "--test", md.to_str().unwrap()]);
    assert_eq!(r.code, 1, "{}", r.all());
    assert!(r.all().contains("E_DOCTEST_UNTERMINATED") && r.all().contains("1 == 2"), "{}", r.all());
    // The loader-taking entry point the CLI calls keeps its signature.
    let checked = ker::driver::check_str("doc.ker", "/// ```ker\n/// assert(true)\n/// ```\npub fn z() -> Int { 1 }\n");
    let docs = docgen::extract_docs(&checked);
    let report = docgen::run_doctests_with_loader(&docs[0], &ker::driver::no_loader);
    assert_eq!(report.iter().map(|r| r.status).collect::<Vec<_>>(), vec![docgen::DocTestStatus::Pass]);
}

// ---------------------------------------------------------------------------
// --perf

fn perf(src: &str) -> Vec<(String, usize)> {
    let checked = ker::driver::check_str("perf.ker", src);
    assert!(checked.ok(), "{}", checked.render());
    let file = checked.sources.get(checked.entry);
    ker::perf::perf_diagnostics(&checked)
        .into_iter()
        .map(|p| (p.kind.to_string(), file.line_col(p.diagnostic.span.start).line))
        .collect()
}

fn arr(body: &str) -> String {
    format!("fn fill(n: Int) -> Int {{\n  var xs = [0, 0, 0, 0]\n  var acc = 0\n  var prev = [1]\n{body}\n  acc + xs[0] + prev[0]\n}}\nfn main() ! Console {{ println(show(fill(10))) }}\n")
}

#[test]
fn copy_in_loop_follows_statement_order_and_liveness() {
    let copy = |body: &str| perf(&arr(body)).iter().any(|(k, _)| k == "copy_in_loop");
    // Copies (native stats confirm one allocation per iteration).
    assert!(copy("  for i in range(0, n) {\n    let snapshot = xs\n    xs[0] = i\n    acc += snapshot[1]\n  }"));
    assert!(copy("  for i in range(0, n) {\n    prev = xs\n    xs[0] = i\n  }"));
    assert!(copy("  for i in range(0, n) {\n    if i >= 0 {\n      let snapshot = xs\n      xs[0] = i\n      acc += snapshot[1]\n    }\n  }"));
    assert!(copy("  for i in range(0, n) {\n    let pair = (xs, i)\n    xs[0] = i\n    acc += pair.1\n  }"));
    // No copy: the alias is dead before the update, or made after it.
    assert!(!copy("  for i in range(0, n) {\n    let snapshot = xs\n    xs[0] = i\n  }"));
    assert!(!copy("  for i in range(0, n) {\n    let a = xs\n    let k = a[1]\n    xs[0] = k + i\n  }"));
    assert!(!copy("  for i in range(0, n) {\n    xs[0] = i\n    let a = xs\n    acc += a[1]\n  }"));
    assert!(!copy("  for i in range(0, n) {\n    xs[0] = i\n  }"));
}

#[test]
fn tco_broken_covers_non_tail_shapes_and_the_back_end() {
    let found = perf(
        "fn a(n: Int) -> Int { if n == 0 { 0 } else { 1 + a(n - 1) } }\nfn b(n: Int) -> Int {\n  if n == 0 { 0 } else {\n    let r = b(n - 1)\n    r\n  }\n}\nfn c(n: Int) -> Int { if n == 0 { 0 } else { match c(n - 1) { 0 => 1, k => k } } }\nfn d(n: Int) -> Int { if n == 0 { 0 } else if d(n - 1) > 0 { 1 } else { 2 } }\nfn e(n: Int) -> Int { if n == 0 { 0 } else { e(n - 1) } }\nfn main() ! Console { println(show(a(3) + b(3) + c(3) + d(3) + e(3))) }\n",
    );
    let lines: Vec<usize> = found.iter().filter(|(k, _)| k == "tco_broken").map(|(_, l)| *l).collect();
    assert_eq!(lines, vec![1, 4, 8, 9], "{found:?}");
    // Mutual recursion between `@fbip` functions with unique parameters:
    // syntactically tail calls, but the back end cannot loop them.
    let src = include_str!("rc2/a14_fbip_unique_mutual.ker").replace("@tco\n", "");
    let found = perf(&src);
    let fns: Vec<usize> = found.iter().filter(|(k, _)| k == "tco_broken").map(|(_, l)| *l).collect();
    assert_eq!(fns.len(), 2, "{found:?}");
}
