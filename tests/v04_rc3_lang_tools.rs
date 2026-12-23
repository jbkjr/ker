//! v0.4-rc3 Stream B regressions (Fable and Astra v0.4-rc2 audits).
//!
//! * Laws: the harness compares final handler states directly, with no
//!   injected probe operations; `requires` guards run before either side
//!   and an always-false guard is `E_PROP_VACUOUS`; closures compare
//!   structurally (alpha-equivalent lambdas with equal captures are equal).
//! * Law hygiene: free names in a dependency trait's law resolve in the
//!   declaring module, private helpers included, never in the impl's.
//! * `E::replay` compares argument types by module-qualified identity.
//! * Argument order: the pipe's left side is bound before named arguments
//!   run; `with` named arguments run in source order.
//! * Dot-calls on trait methods with defaults (`n.scale()`).
//! * TRMC constructor frames do not count toward the evaluator's depth
//!   limit; unbounded recursion still traps with exit 3.
//! * kerd / LSP: disk-read dependencies are fingerprinted and re-stamped,
//!   `didChangeWatchedFiles` / `didSave`, framing resync, package mode,
//!   go-to-definition into unopened files, range-limited and caller-safe
//!   hole code actions.
//! * docgen: TCO back-end check in doctests, blockquote fences, member
//!   snippets. `--perf` aliases through struct fields and `if`/`match`, and
//!   no advisory for an iteration-local alias assigned after the update.
//! * `ker fmt` keeps `(c.f)(x)`; totality diagnostics never name
//!   `$default:` functions.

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
        let p = std::env::temp_dir().join(format!("ker-rc3b-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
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

fn ker_in(t: &Temp, dir: &str, args: &[&str]) -> Run {
    let o: Output = Command::new(KER)
        .args(args)
        .current_dir(t.0.join(dir))
        .env("HOME", t.0.join("home"))
        .env("KER_HOME", t.0.join("kerhome"))
        .env_remove("KER_TARGET_DIR")
        .output()
        .expect("run ker");
    Run { code: o.status.code().unwrap_or(-1), out: String::from_utf8_lossy(&o.stdout).into_owned(), err: String::from_utf8_lossy(&o.stderr).into_owned() }
}

fn ker(t: &Temp, args: &[&str]) -> Run {
    ker_in(t, "", args)
}

/// `ker test --no-cache` on one file.
fn test_file(t: &Temp, name: &str, src: &str) -> Run {
    let p = t.file(name, src);
    ker(t, &["test", "--no-cache", p.to_str().unwrap()])
}

// ---------------------------------------------------------------------------
// 1. Structural law harness

#[test]
fn laws_compare_final_handler_states_without_probes() {
    let t = Temp::new("state");
    // An overwrite that is ignored (first write wins) is only visible in the
    // handler's final state: the law fails.
    let r = test_file(
        &t,
        "store.ker",
        "effect Store {\n  set(k: Int, v: Int) -> Unit\n  lookup(k: Int) -> Int\n  law set_set(k: Int, a: Int, b: Int) { set(k, a); set(k, b) } == { set(k, b) }\n}\nfn has(m: Array[(Int, Int)], k: Int, i: Int) -> Bool = if i >= len(m) { false } else if m[i].0 == k { true } else { has(m, k, i + 1) }\nfn first_wins(body: () -> a ! {Store | e}) -> a ! e {\n  handle body() state m = [] {\n    set(k, v) => {\n      if has(m, k, 0) { resume(()) } else {\n        m = push(m, (k, v))\n        resume(())\n      }\n    },\n    lookup(k) => resume(0),\n  }\n}\ntest laws Store for first_wins\n",
    );
    assert_ne!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("FAIL  law Store::set_set for first_wins"), "{}", r.all());
    // A textbook stack whose `pop` traps on an empty stack: no injected
    // probe pops it, so the lawful handler passes.
    let r = test_file(
        &t,
        "stack.ker",
        "effect Stack {\n  pushv(v: Int) -> Unit\n  pop() -> Int\n  law push_pop(v: Int) { pushv(v); pop() } == { v }\n}\nfn drop_last(xs: Array[Int]) -> Array[Int] = go(xs, 0, [])\nfn go(xs: Array[Int], i: Int, acc: Array[Int]) -> Array[Int] = if i >= len(xs) - 1 { acc } else { go(xs, i + 1, push(acc, xs[i])) }\nfn run_stack(body: () -> a ! {Stack | e}) -> a ! e {\n  handle body() state st = [] {\n    pushv(v) => {\n      st = push(st, v)\n      resume(())\n    },\n    pop() => {\n      let top = st[len(st) - 1]\n      st = drop_last(st)\n      resume(top)\n    },\n  }\n}\ntest laws Stack for run_stack\n",
    );
    assert_eq!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("ok    law Stack::push_pop for run_stack"), "{}", r.all());
}

#[test]
fn guarded_laws_check_the_guard_before_either_side() {
    let t = Temp::new("guard");
    // Each side divides by `b`: the guard must reject `b == 0` first.
    let r = test_file(
        &t,
        "div.ker",
        "effect Cell {\n  ping(n: Int) -> Int\n  law div(a: Int, b: Int) requires b != 0 { ping(floor_div(a, b)) } == { ping(floor_div(a, b)) }\n}\nfn h(body: () -> a ! {Cell | e}) -> a ! e { handle body() { ping(n) => resume(n) } }\ntest laws Cell for h\n",
    );
    assert_eq!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("ok    law Cell::div for h"), "{}", r.all());
    let r = test_file(
        &t,
        "vac.ker",
        "effect Cell {\n  ping(n: Int) -> Int\n  law never(x: Int) requires x != x { ping(1) } == { ping(2) }\n}\nfn h(body: () -> a ! {Cell | e}) -> a ! e { handle body() { ping(n) => resume(n) } }\ntest laws Cell for h\n",
    );
    assert_ne!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("E_PROP_VACUOUS"), "{}", r.all());
}

#[test]
fn closures_compare_structurally() {
    let t = Temp::new("closure");
    // Reflexive: two alpha-equivalent lambdas with equal captures.
    let r = test_file(
        &t,
        "refl.ker",
        "effect Cell {\n ping(n: Int) -> Int\n law refl(n: Int) { let k = ping(n); fn() { k } } == { let k = ping(n); fn() { k } }\n}\nfn h(body: () -> a ! {Cell | e}) -> a ! e { handle body() { ping(n) => resume(n) } }\ntest laws Cell for h\n",
    );
    assert_eq!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("ok    law Cell::refl for h"), "{}", r.all());
    // Handler states agree; only the returned closure differs.
    let r = test_file(
        &t,
        "buggy.ker",
        "effect Cell {\n  ctl ping(n: Int) -> Int\n  law silent(n: Int) { let _ = ping(n); 0 } == { 0 }\n}\nfn buggy(body: () -> a ! {Cell | e}) -> (a, () -> Int) ! e {\n  handle body() {\n    ping(n) => {\n      let (x, _) = resume(n)\n      (x, fn() { n })\n    },\n    return(x) => (x, fn() { 0 }),\n  }\n}\nfn lawful(body: () -> a ! {Cell | e}) -> (a, () -> Int) ! e {\n  handle body() {\n    ping(n) => resume(n),\n    return(x) => (x, fn() { 0 }),\n  }\n}\ntest laws Cell for buggy\ntest laws Cell for lawful\n",
    );
    assert_ne!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("FAIL  law Cell::silent for buggy"), "{}", r.all());
    assert!(r.all().contains("ok    law Cell::silent for lawful"), "{}", r.all());
}

// ---------------------------------------------------------------------------
// 2. Lexical law hygiene

#[test]
fn law_free_names_resolve_in_the_declaring_module() {
    let t = Temp::new("hygiene");
    // The impl module's `verdict` (true) must not capture the law's.
    t.file("aa.ker", "pub fn verdict() -> Bool = false\npub trait Rule[a] {\n  fn pick(x: a) -> a\n  law false_one(x: a) {\n    let ignored = fn(verdict: Bool) { verdict }\n    verdict()\n  }\n}\n");
    let r = test_file(&t, "main.ker", "use aa\nfn verdict() -> Bool = true\nimpl aa::Rule[Int] { fn pick(x: Int) -> Int = x }\n");
    assert_ne!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("FAIL  law aa::Rule[Int]::false_one"), "{}", r.all());

    // Packages: the law uses the dependency's private `check`; the root's
    // own `check` (always true) must not capture it.
    let mani = |name: &str, deps: &str| format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n{deps}");
    t.file("dep/ker.toml", &mani("dep", ""));
    t.file(
        "dep/src/lib.ker",
        "pub trait Monoid[a] {\n  fn empty() -> a\n  fn combine(x: a, y: a) -> a\n  law checked(x: a) { check(x) }\n  law shadowy(x: a) {\n    let f = fn(check: Bool) { check }\n    f(check(x))\n  }\n}\n\nfn check(x: a) -> Bool where Monoid[a], Eq[a] = combine(x, empty()) == x\n",
    );
    t.file("app/ker.toml", &mani("app", "dep = { path = \"../dep\" }\n"));
    t.file(
        "app/src/main.ker",
        "use dep::{Monoid}\n\nfn check(x: Int) -> Bool = true\n\nimpl Monoid[Int] {\n  fn empty() -> Int = 1\n  fn combine(x: Int, y: Int) -> Int = x - y\n}\n\nfn main() -> Unit ! Console { println(\"ok\") }\n",
    );
    let r = ker_in(&t, "app", &["test", "--no-cache"]);
    assert_ne!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("FAIL  law dep::Monoid[Int]::checked"), "{}", r.all());
    assert!(r.all().contains("FAIL  law dep::Monoid[Int]::shadowy"), "{}", r.all());
    assert!(!r.all().contains("UNBOUND"), "{}", r.all());
}

#[test]
fn cross_module_law_dot_calls_resolve_in_declaring_module() {
    let t = Temp::new("law-dot");
    t.file(
        "tr.ker",
        "pub trait Double[a] {\n  fn dbl(self: a) -> Int\n  law dbl_pos(x: a) { x.dbl() >= 0 }\n}\n",
    );

    // 1. Implementing module's own `fn dbl` (private or pub) must not capture `x.dbl()`.
    let r = test_file(
        &t,
        "priv_shadow.ker",
        "use tr::{Double}\nstruct N { v: Int }\nfn dbl(self: N) -> Int = 100\nimpl Double[N] { fn dbl(self: N) -> Int = -1 }\n",
    );
    assert_ne!(r.code, 0, "private fn dbl hijacked law dot-call: {}", r.all());
    assert!(r.all().contains("FAIL  law tr::Double[N]::dbl_pos"), "{}", r.all());

    let r = test_file(
        &t,
        "pub_shadow.ker",
        "use tr::{Double}\npub struct N { v: Int }\npub fn dbl(self: N) -> Int = 100\nimpl Double[N] { fn dbl(self: N) -> Int = -1 }\n",
    );
    assert_ne!(r.code, 0, "pub fn dbl hijacked law dot-call: {}", r.all());
    assert!(r.all().contains("FAIL  law tr::Double[N]::dbl_pos"), "{}", r.all());

    // 2. Without importing `dbl` (only `Double`), `x.dbl()` still resolves in `tr`.
    let r = test_file(
        &t,
        "no_import.ker",
        "use tr::{Double}\nstruct N { v: Int }\nimpl Double[N] { fn dbl(self: N) -> Int = -1 }\n",
    );
    assert_ne!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("FAIL  law tr::Double[N]::dbl_pos"), "{}", r.all());
    assert!(!r.all().contains("NO METHOD"), "{}", r.all());

    // 3. A struct field named `dbl` in the implementing module must not trigger E_FIELD_CALL.
    let r = test_file(
        &t,
        "field_shadow.ker",
        "use tr::{Double}\nstruct N { dbl: Int }\nimpl Double[N] { fn dbl(self: N) -> Int = -1 }\n",
    );
    assert_ne!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("FAIL  law tr::Double[N]::dbl_pos"), "{}", r.all());
    assert!(!r.all().contains("FIELD CALL"), "{}", r.all());
}

#[test]
fn cross_module_laws_qualify_handle_clauses_and_local_fn_rows_and_bounds() {
    let t = Temp::new("law-handle-local");
    t.file(
        "tr.ker",
        "effect Ask { ask() -> Int }\ntrait LocalNum[b] { fn to_n(x: b) -> Int }\nimpl LocalNum[Int] { fn to_n(x: Int) -> Int = x }\npub trait Eval[a] {\n  fn eval_it(x: a) -> Int\n  law uses_handle(x: a) {\n    let k = handle ask() { ask() => resume(10) }\n    eval_it(x) == k\n  }\n  law uses_local_fn(x: a) {\n    fn f() -> Int ! Ask { ask() }\n    fn g(y: b) -> Int where LocalNum[b] { to_n(y) }\n    let k = handle f() { Ask::ask() => resume(g(10)) }\n    eval_it(x) == k\n  }\n}\n",
    );
    let r = test_file(
        &t,
        "app.ker",
        "use tr::{Eval, eval_it}\nstruct S { v: Int }\nimpl Eval[S] { fn eval_it(x: S) -> Int = 10 }\n",
    );
    assert_eq!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("ok    law tr::Eval[S]::uses_handle"), "{}", r.all());
    assert!(r.all().contains("ok    law tr::Eval[S]::uses_local_fn"), "{}", r.all());
}

// ---------------------------------------------------------------------------
// 3. Replay comparability

#[test]
fn replay_compares_module_qualified_types() {
    let t = Temp::new("replay");
    // `other::Token` holds a function, but the effect's `Token` is this
    // module's comparable enum: replay compares it, and the mismatch traps.
    t.file("other.ker", "pub struct Token { f: () -> Int }\n");
    let p = t.file(
        "main.ker",
        "use other\npub type Token = Num(Int)\neffect E { ping(t: Token) -> Int }\nfn h(body: () -> a ! {E | e}) -> a ! e { handle body() { ping(t) => resume(7) } }\nfn main() ! Console {\n let (r, tr) = h(fn() { E::record(fn() { ping(Num(1)) }) })\n println(show(E::replay(tr, fn() { ping(Num(2)) })))\n}\n",
    );
    let r = ker(&t, &["run", p.to_str().unwrap()]);
    assert_eq!(r.code, 3, "{}", r.all());
    assert!(r.all().contains("replay_follows_the_recorded_transcript"), "{}", r.all());
}

// ---------------------------------------------------------------------------
// 4–5. Argument order and dot-calls

#[test]
fn pipe_and_with_arguments_run_in_order() {
    let t = Temp::new("order");
    let p = t.file(
        "pipe.ker",
        "fn first(a: Int, b: Int, c: Int) -> Int = a\nfn main() ! Console {\n var x = 1\n let y = x |> first(c: { x = 2; 0 }, b: 0)\n println(show(y))\n}\n",
    );
    let r = ker(&t, &["run", p.to_str().unwrap()]);
    assert_eq!((r.code, r.out.as_str()), (0, "1\n"), "{}", r.all());
    let p = t.file(
        "with.ker",
        "fn note(t: String) -> Int ! Console { println(t); 0 }\nfn h(a: Int, b: Int, c: Int, k: () -> Int) -> Int = k()\nfn main() ! Console {\n let x = { with h(0, c: note(\"c\"), b: note(\"b\")); 1 }\n println(show(x))\n}\n",
    );
    let r = ker(&t, &["run", p.to_str().unwrap()]);
    assert_eq!((r.code, r.out.as_str()), (0, "c\nb\n1\n"), "{}", r.all());
}

#[test]
fn dot_calls_reach_trait_methods_with_defaults() {
    let t = Temp::new("dot");
    let p = t.file(
        "d.ker",
        "trait Scale[a] {\n  fn scale(x: a, by: Int = 2) -> a\n}\nimpl Scale[Int] { fn scale(x: Int, by: Int) -> Int = x * by }\nfn main() ! Console {\n  let n = 5\n  println(\"{n.scale()} {n.scale(3)} {n.scale(by: 4)}\")\n}\n",
    );
    let r = ker(&t, &["run", p.to_str().unwrap()]);
    assert_eq!((r.code, r.out.as_str()), (0, "10 15 20\n"), "{}", r.all());
}

// ---------------------------------------------------------------------------
// 6. TRMC evaluation depth

#[test]
fn trmc_frames_do_not_count_toward_eval_depth() {
    let t = Temp::new("trmc");
    let p = t.file(
        "g.ker",
        "use std::list::{List, Cons, Nil}\nfn g(n: Int) -> List[Int] = if n == 0 { Nil } else { Cons(n, g(n - 1)) }\nfn llen(xs: List[Int], acc: Int) -> Int { match xs { Nil => acc, Cons(_, r) => llen(r, acc + 1) } }\nfn main() ! Console { println(show(llen(g(3000000), 0))) }\n",
    );
    let r = ker(&t, &["run", p.to_str().unwrap()]);
    assert_eq!((r.code, r.out.as_str()), (0, "3000000\n"), "{}", r.all());
    let p = t.file("s.ker", "fn f(n: Int) -> Int { 1 + f(n + 1) }\nfn main() ! Console { println(show(f(0))) }\n");
    let start = Instant::now();
    let r = ker(&t, &["run", p.to_str().unwrap()]);
    assert_eq!(r.code, 3, "{}", r.all());
    assert!(r.all().contains("E_TRAP_STACK_OVERFLOW"), "{}", r.all());
    assert!(start.elapsed().as_secs() < 120);
}

// ---------------------------------------------------------------------------
// 7. kerd / LSP

fn error_codes(db: &mut KerdDb, uri: &str) -> Vec<String> {
    db.diagnostics(uri).into_iter().filter(|d| d.is_error()).map(|d| d.code).collect()
}

#[test]
fn disk_dependencies_are_fingerprinted() {
    let t = Temp::new("disk");
    t.file("b.ker", "pub fn f() -> Int { 1 }\n");
    let (a, c) = (t.uri("a.ker"), t.uri("c.ker"));
    let mut db = KerdDb::new();
    db.set_file(a.clone(), "use b\nfn g() -> Int { b::f() }\n");
    db.set_file(c.clone(), "use b\nfn h() -> Int { b::f() + 1 }\n");
    assert!(error_codes(&mut db, &a).is_empty());
    assert!(error_codes(&mut db, &c).is_empty());
    // Only the unopened file changes: both dependents see it.
    t.file("b.ker", "pub fn f() -> String { \"s\" }\n");
    assert_eq!(error_codes(&mut db, &a), vec!["E_TYPE_MISMATCH"]);
    assert_eq!(error_codes(&mut db, &c), vec!["E_TYPE_MISMATCH"]);
    t.file("b.ker", "pub fn f() -> Int { 1 }\n");
    assert!(error_codes(&mut db, &c).is_empty());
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

fn rpc(method: &str, id: Option<i64>, params: Json) -> String {
    let mut m = Json::obj().with("jsonrpc", "2.0").with("method", method).with("params", params);
    if let Some(id) = id {
        m.push_field("id", id);
    }
    m.to_compact()
}

fn open(uri: &str, text: &str) -> String {
    rpc("textDocument/didOpen", None, Json::obj().with("textDocument", Json::obj().with("uri", uri).with("languageId", "ker").with("version", 1i64).with("text", text)))
}

fn publishes(msgs: &[Json], uri: &str) -> Vec<Vec<String>> {
    msgs.iter()
        .filter(|m| m.get("method").and_then(Json::as_str) == Some("textDocument/publishDiagnostics"))
        .filter(|m| m.get("params").and_then(|p| p.get("uri")).and_then(Json::as_str) == Some(uri))
        .map(|m| {
            m.get("params").and_then(|p| p.get("diagnostics")).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|d| d.get("code").and_then(Json::as_str).map(str::to_owned)).collect()
        })
        .collect()
}

fn reply<'a>(msgs: &'a [Json], id: i64) -> &'a Json {
    msgs.iter().find(|m| m.get("id").and_then(Json::as_i64) == Some(id)).unwrap_or_else(|| panic!("no reply {id}: {msgs:?}"))
}

const INIT: &str = r#"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{}}"#;
const SHUTDOWN: &str = r#"{"jsonrpc":"2.0","id":99,"method":"shutdown"}"#;
const EXIT: &str = r#"{"jsonrpc":"2.0","method":"exit"}"#;

#[test]
fn lsp_watched_files_save_and_definition_into_unopened_files() {
    let t = Temp::new("watch");
    t.file("b.ker", "pub fn f() -> Int { 1 }\n");
    let c = t.uri("c.ker");
    let b = t.uri("b.ker");
    let mut server = LspServer::new();
    // v1.2: unopened files are read only under an authorized workspace root.
    let init = rpc("initialize", Some(0), Json::obj().with("rootUri", t.uri("")));
    let caps = server.handle(Json::parse(&init).unwrap());
    let sync = caps[0].get("result").and_then(|r| r.get("capabilities")).and_then(|c| c.get("textDocumentSync")).unwrap();
    assert!(sync.get("save").is_some(), "{sync:?}");
    let msgs = server.handle(Json::parse(&open(&c, "use b\nfn h() -> Int { b::f() + 1 }\n")).unwrap());
    assert_eq!(publishes(&msgs, &c), vec![Vec::<String>::new()]);
    t.file("b.ker", "pub fn f() -> String { \"s\" }\n");
    let watched = Json::obj().with("changes", Json::Array(vec![Json::obj().with("uri", b.as_str()).with("type", 2i64)]));
    let msgs = server.handle(Json::parse(&rpc("workspace/didChangeWatchedFiles", None, watched)).unwrap());
    assert_eq!(publishes(&msgs, &c), vec![vec!["E_TYPE_MISMATCH".to_string()]]);
    t.file("b.ker", "pub fn f() -> Int { 1 }\n");
    let msgs = server.handle(Json::parse(&rpc("textDocument/didSave", None, Json::obj().with("textDocument", Json::obj().with("uri", b.as_str())))).unwrap());
    assert_eq!(publishes(&msgs, &c), vec![Vec::<String>::new()]);
    // Go to the definition of `f` in the unopened `b.ker`.
    let def = Json::obj().with("textDocument", Json::obj().with("uri", c.as_str())).with("position", Json::obj().with("line", 1i64).with("character", 19i64));
    let msgs = server.handle(Json::parse(&rpc("textDocument/definition", Some(5), def)).unwrap());
    let loc = reply(&msgs, 5).get("result").unwrap();
    assert_eq!(loc.get("uri").and_then(Json::as_str), Some(b.as_str()), "{loc:?}");
    let start = loc.get("range").and_then(|r| r.get("start")).unwrap();
    assert_eq!((start.get("line").and_then(Json::as_i64), start.get("character").and_then(Json::as_i64)), (Some(0), Some(7)));
}

#[test]
fn lsp_framing_resyncs_after_a_header_without_content_length() {
    let mut input = frame(INIT);
    // Junk glued before a header.
    input.extend(b"x");
    input.extend(frame(r#"{"jsonrpc":"2.0","id":77,"method":"foo/bar"}"#));
    // A header block with no Content-Length: its body is then glued to the
    // next frame's header line.
    input.extend(b"Content-Type: a\r\n\r\n");
    input.extend(br#"{"jsonrpc":"2.0","id":78,"method":"foo/bar"}"#);
    input.extend(frame(r#"{"jsonrpc":"2.0","id":79,"method":"foo/baz"}"#));
    // A garbage line before a valid frame.
    input.extend(b"hello\r\n");
    input.extend(frame(r#"{"jsonrpc":"2.0","id":80,"method":"foo/qux"}"#));
    input.extend(frame(SHUTDOWN));
    input.extend(frame(EXIT));
    let (clean, msgs) = session(input);
    assert!(clean, "{msgs:?}");
    for id in [77, 79, 80] {
        assert_eq!(reply(&msgs, id).get("error").and_then(|e| e.get("code")).and_then(Json::as_i64), Some(-32601), "{msgs:?}");
    }
    let parse_errors = msgs.iter().filter(|m| m.get("error").and_then(|e| e.get("code")).and_then(Json::as_i64) == Some(-32700)).count();
    assert!(parse_errors >= 3, "{msgs:?}");
    assert_eq!(reply(&msgs, 99).get("result"), Some(&Json::Null));
}

#[test]
fn lsp_package_mode_resolves_dependencies_and_enforces_caps() {
    let t = Temp::new("pkg");
    let mani = |name: &str, deps: &str| format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n{deps}");
    t.file("lib/ker.toml", &mani("lib", ""));
    t.file("lib/src/lib.ker", "pub fn twice(x: Int) -> Int = x * 2\n");
    t.file("app/ker.toml", &mani("app", "lib = { path = \"../lib\" }\n"));
    t.file("app/src/geo.ker", "pub fn g() -> Int = 1\n");
    let main = "use lib\nuse app::geo\n\nfn main() ! Console {\n  println(show(lib::twice(21) + geo::g()))\n}\n";
    t.file("app/src/main.ker", main);
    let uri = t.uri("app/src/main.ker");
    let mut db = KerdDb::new();
    db.set_file(uri.clone(), main);
    assert!(error_codes(&mut db, &uri).is_empty(), "{:?}", db.diagnostics(&uri));
    // The dependency gains an effect the root's ker.caps does not grant.
    t.file("lib/src/lib.ker", "pub fn twice(x: Int) -> Int = x * 2\npub fn noisy() -> Int ! Clock { 1 }\n");
    assert_eq!(error_codes(&mut db, &uri), vec!["E_CAPS_UNGRANTED"]);
    t.file("lib/src/lib.ker", "pub fn twice(x: Int) -> Int = x * 2\n");
    assert!(error_codes(&mut db, &uri).is_empty());
    // An unopened module of the package changes on disk.
    t.file("app/src/geo.ker", "pub fn g() -> String = \"s\"\n");
    assert_eq!(error_codes(&mut db, &uri), vec!["E_TYPE_MISMATCH"]);
    // The batch check agrees.
    let r = ker_in(&t, "app", &["check"]);
    assert!(r.all().contains("TYPE MISMATCH"), "{}", r.all());
}

#[test]
fn code_actions_synthesize_only_the_requested_holes() {
    // 1000 functions and 12 `total` functions with one hole each.
    let mut src: String = (0..1000).map(|i| format!("fn f{i}(x: Int) -> Int {{ x + {i} }}\n")).collect();
    let first = src.len();
    src.extend((0..12).map(|k| format!("total fn g{k}(a: Int, b: Int) -> Int {{ ?h{k} }}\n")));
    let mut db = KerdDb::new();
    db.set_file("p.ker", src.clone());
    let _ = db.diagnostics("p.ker");
    let at = first + src[first..].find('?').unwrap();
    let start = Instant::now();
    let holes = db.holes_in("p.ker", at, at);
    let took = start.elapsed();
    assert_eq!((holes.len(), holes[0].name.as_str(), holes[0].span.start), (1, "h0", at));
    assert!(!holes[0].candidates.is_empty());
    assert!(took.as_secs_f64() < 2.0, "one hole took {took:?}");
    for c in &holes[0].candidates {
        let mut filled = src.clone();
        filled.replace_range(holes[0].span.start..holes[0].span.end, &c.expr);
        assert!(ker::driver::check_str("p.ker", &filled).ok(), "`{}`", c.expr);
    }

    // One function with ten holes, all requested.
    let src = format!("fn f(a: Int, b: Int) -> Int {{\n  {}\n}}\n", (0..10).map(|i| format!("?h{i}")).collect::<Vec<_>>().join(" + "));
    let mut db = KerdDb::new();
    db.set_file("one.ker", src.clone());
    let _ = db.diagnostics("one.ker");
    let start = Instant::now();
    let holes = db.holes_in("one.ker", 0, src.len());
    let took = start.elapsed();
    assert_eq!(holes.len(), 10);
    assert!(holes.iter().all(|h| !h.candidates.is_empty()));
    assert!(took.as_secs_f64() < 2.0, "ten holes took {took:?}");
}

#[test]
fn hole_fills_never_break_callers() {
    // `g` divides by `f()`: filling `?h` with `0`, `zero()` or `len("")`
    // makes `g` an `E_CONTRACT_VIOLATION`.
    let src = "fn f() -> Int { ?h }\nfn zero() -> Int { 0 }\nfn g() -> Int { floor_div(10, f()) }\n";
    let mut db = KerdDb::new();
    db.set_file("p.ker", src);
    let holes = db.holes_in("p.ker", 0, src.len());
    assert_eq!(holes.len(), 1);
    let exprs: Vec<&str> = holes[0].candidates.iter().map(|c| c.expr.as_str()).collect();
    for bad in ["0", "zero()", "len(\"\")"] {
        assert!(!exprs.contains(&bad), "{exprs:?}");
    }
    for c in &holes[0].candidates {
        let mut filled = src.to_string();
        filled.replace_range(holes[0].span.start..holes[0].span.end, &c.expr);
        let checked = ker::driver::check_str("p.ker", &filled);
        assert!(checked.ok(), "`{}`: {}", c.expr, checked.render());
    }
    // Fills checked in place are limited by count, not by time, so the
    // same request always offers the same few.
    assert!(exprs.len() <= 4, "{exprs:?}");
    let again = db.holes_in("p.ker", 0, src.len());
    assert_eq!(again[0].candidates.iter().map(|c| c.expr.as_str()).collect::<Vec<_>>(), exprs);
    // A total function's self-recursion stays checked in its copies.
    let src = "total fn f(n: Int) -> Int { if n <= 0 { 0 } else { ?h } }\n";
    let mut db = KerdDb::new();
    db.set_file("t.ker", src);
    let holes = db.holes_in("t.ker", 0, src.len());
    assert!(!holes[0].candidates.is_empty());
    for c in &holes[0].candidates {
        let filled = src.replace("?h", &c.expr);
        let checked = ker::driver::check_str("t.ker", &filled);
        assert!(checked.ok(), "`{}`: {}", c.expr, checked.render());
    }
}

// ---------------------------------------------------------------------------
// 8. docgen

#[test]
fn doctests_see_blockquotes_members_and_backend_tco() {
    let t = Temp::new("doc");
    let md = "# T\n\n> ```ker\n> test \"must fail\" { assert(1 == 2) }\n> ```\n";
    assert_eq!(docgen::markdown_doctests("bq.md", md).len(), 1);
    let p = t.file("bq.md", md);
    let r = ker(&t, &["doc", "--test", p.to_str().unwrap()]);
    assert_eq!(r.code, 1, "{}", r.all());
    assert!(r.all().contains("doctests: 0 passed, 1 failed"), "{}", r.all());

    let fence = |name: &str| format!("  /// ```ker\n  /// test \"{name}\" {{ assert(1 == 2) }}\n  /// ```\n");
    let src = format!(
        "pub trait Tr[a] {{\n{}  fn m(x: a) -> Int\n}}\npub struct S {{\n{}  a: Int,\n}}\npub type T =\n{}  | A\n  | B\npub effect E {{\n{}  op() -> Int\n}}\n",
        fence("trait_method"),
        fence("field"),
        fence("ctor"),
        fence("op")
    );
    let p = t.file("kinds.ker", &src);
    let r = ker(&t, &["doc", "--test", p.to_str().unwrap()]);
    assert_eq!(r.code, 1, "{}", r.all());
    for name in ["trait_method", "field", "ctor", "op"] {
        assert!(r.all().contains(&format!("FAIL  test \"{name}\"")), "{name}: {}", r.all());
    }
    assert!(r.all().contains("doctests: 0 passed, 4 failed"), "{}", r.all());

    // `@tco` calls the back end cannot loop fail to compile, as in `ker check`.
    let a14: String = include_str!("rc2/a14_fbip_unique_mutual.ker").lines().map(|l| format!("/// {l}\n")).collect();
    let p = t.file("tco.ker", &format!("/// ```ker,compile_fail\n{a14}/// ```\npub fn x() -> Int {{ 1 }}\n"));
    let r = ker(&t, &["doc", "--test", p.to_str().unwrap()]);
    assert_eq!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("doctests: 1 passed, 0 failed"), "{}", r.all());
}

// ---------------------------------------------------------------------------
// 9. --perf

fn arr_main(body: &str) -> String {
    format!("fn fill(n: Int) -> Int {{\n  var xs = [0, 0, 0, 0, 0, 0, 0, 0]\n  var acc = 0\n  var prev = [1]\n{body}\n  acc + xs[0] + prev[0]\n}}\nfn main() ! Console {{ println(show(fill(1000))) }}\n")
}

#[test]
fn perf_copy_in_loop_follows_aliases() {
    let t = Temp::new("perf");
    let cases = [
        ("struct_live", true, format!("struct W {{ a: Array[Int] }}\n{}", arr_main("  for i in range(0, n) {\n    let w = W { a: xs }\n    xs[0] = i\n    acc += w.a[1]\n  }"))),
        ("struct_dead", false, format!("struct W {{ a: Array[Int] }}\n{}", arr_main("  for i in range(0, n) {\n    let w = W { a: xs }\n    acc += w.a[1]\n    xs[0] = i\n  }"))),
        ("if_alias", true, arr_main("  for i in range(0, n) {\n    let ys = if i > 0 { xs } else { prev }\n    xs[0] = i\n    acc += ys[0]\n  }")),
        ("match_alias", true, arr_main("  for i in range(0, n) {\n    let ys = match i { 0 => prev, _ => xs }\n    xs[0] = i\n    acc += ys[0]\n  }")),
        ("shadowed", false, arr_main("  for i in range(0, n) {\n    let s = xs\n    let s = prev\n    xs[0] = i\n    acc += s[0]\n  }")),
        ("scratch_after", false, "fn f(n: Int) -> Int {\n var xs = [0]\n for i in range(0,n) {\n   var scratch = [1]\n   xs[0] = i\n   scratch = xs\n }\n xs[0]\n}\n".to_string()),
        ("scratch_before", true, "fn f(n: Int) -> Int {\n var xs = [0]\n var t = 0\n for i in range(0,n) {\n   var scratch = [1]\n   scratch = xs\n   xs[0] = i\n   t += scratch[0]\n }\n t + xs[0]\n}\n".to_string()),
        ("outer_assign", true, "fn f(n: Int) -> Int {\n var xs = [0]\n var keep = [1]\n for i in range(0,n) {\n   xs[0] = i\n   keep = xs\n }\n xs[0] + keep[0]\n}\n".to_string()),
    ];
    for (name, want, src) in cases {
        let p = t.file(&format!("{name}.ker"), &src);
        let r = ker(&t, &["check", "--perf", "--json", p.to_str().unwrap()]);
        assert_eq!(r.all().contains("W_PERF_COPY_IN_LOOP"), want, "{name}: {}", r.all());
    }
}

// ---------------------------------------------------------------------------
// 10. Polish

#[test]
fn fmt_keeps_parenthesized_field_calls() {
    let src = "struct C { f: (Int) -> Int }\nfn g(c: C, x: Int) -> Int { (c.f)(x) }\nfn h(c: C) -> Int { c.f.abs() }\n";
    let out = ker::fmt::format_source(src).unwrap();
    assert!(out.contains("(c.f)(x)"), "{out}");
    assert!(out.contains("c.f.abs()"), "{out}");
    assert_eq!(ker::fmt::format_source(&out).unwrap(), out);
}

#[test]
fn totality_diagnostics_never_name_default_functions() {
    let src = "fn g() -> Int { g() }\ntotal fn f(x: Int = g()) -> Int { x }\ntotal fn h() -> Int { f() }\n";
    let c = ker::driver::check_str("d.ker", src);
    let text = c.render();
    assert!(c.diagnostics.iter().any(|d| d.code == "E_DIVERGENCE"), "{text}");
    assert!(!text.contains("$default"), "{text}");
    assert!(text.contains("the default value of `x` in `f`"), "{text}");
}
