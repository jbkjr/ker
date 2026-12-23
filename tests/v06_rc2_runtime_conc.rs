//! v0.6-rc2 (stream A) regression tests for concurrency and the native
//! runtime, each run on the evaluator and as a native executable under
//! ASan + UBSan with `--stats` (identical output, `live_bytes=0`) unless the
//! behavior is native-only:
//!
//! - FB1: Pod tuples, records and structs cross `par_map` and `isolate::run`.
//! - Neon B4: a program with a `multi` handler keeps its `par_map` and
//!   `isolate` trampolines.
//! - FB2: `Sync` marks every `shared::` operation; pure `par_map` callbacks,
//!   top-level `let` and a `main` without `Sync` are rejected on both
//!   back ends. (The atomic swap is tested in runtime/test_async_v6.c.)
//! - FB3: `Dict`, `SortedDict` and `Set` cross `par_map`, `isolate::run` and
//!   `Shared` (empty, non-empty, nested, String keys).
//! - H9: Pod globals compile natively; every global is initialized once and
//!   shared with workers and isolates.
//! - Fable H1: `par_map` -> `isolate::run` -> `par_map` on one pool finishes.
//! - Native `Net`: random handles, `max == 0` reads, strict IPv4, `[::1]`,
//!   sockets left open released at exit.
//! - Neon H2: an aborted `task::group` runs pending `finally` cleanups LIFO,
//!   and a normal end never runs one twice.
//! - H6 / Neon H9: a native process timeout kills the whole process group,
//!   also while draining after the child exited; shells are refused by base
//!   name ignoring case.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const KER: &str = env!("CARGO_BIN_EXE_ker");

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ker-v06-rc2a-{}-{}-{}", tag, std::process::id(), n));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p.canonicalize().unwrap())
    }

    fn write(&self, rel: &str, text: &str) -> PathBuf {
        let p = self.0.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, text).unwrap();
        p
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// `ker <args>` in `dir` with sanitizers set to halt on the first report;
/// killed (and the test failed) if it runs longer than `limit`, so a
/// deadlock fails instead of hanging the suite.
fn ker_limit(dir: &Path, args: &[&str], limit: Duration) -> Output {
    let mut child = Command::new(KER)
        .args(args)
        .current_dir(dir)
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let (mut out, mut err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let ro = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = std::io::Read::read_to_end(&mut out, &mut b);
        b
    });
    let re = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = std::io::Read::read_to_end(&mut err, &mut b);
        b
    });
    let start = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break st;
        }
        if start.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            panic!("`ker {}` did not finish within {:?} (deadlock?)", args.join(" "), limit);
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    Output { status, stdout: ro.join().unwrap(), stderr: re.join().unwrap() }
}

fn ker_in(dir: &Path, args: &[&str]) -> Output {
    ker_limit(dir, args, Duration::from_secs(600))
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn assert_ok(what: &str, o: &Output) {
    assert_eq!(code(o), 0, "{what} failed:\nstdout:\n{}\nstderr:\n{}", text(&o.stdout), text(&o.stderr));
}

fn assert_clean(what: &str, err: &str) {
    for bad in ["AddressSanitizer", "runtime error:", "LeakSanitizer", "UndefinedBehaviorSanitizer"] {
        assert!(!err.contains(bad), "{what}: sanitizer report:\n{err}");
    }
}

/// The program's own output: native `STATS` lines removed.
fn program_output(stdout: &str) -> String {
    stdout.lines().filter(|l| !l.starts_with("STATS ")).map(|l| format!("{l}\n")).collect()
}

fn exit_stats(stdout: &str) -> BTreeMap<String, i64> {
    let head = "STATS label=exit ";
    let line = stdout.lines().find(|l| l.starts_with(head)).unwrap_or_else(|| panic!("no exit STATS line in:\n{stdout}"));
    line[head.len()..].split_whitespace().filter_map(|kv| kv.split_once('=')).map(|(k, v)| (k.to_string(), v.parse().unwrap())).collect()
}

/// Native run under ASan + UBSan with `--stats`: clean, exit 0, an empty
/// heap at exit. Returns (program stdout, stderr).
fn native(dir: &Path, target: &str, limit: Duration) -> (String, String) {
    let n = ker_limit(dir, &["run", "--native-only", "--asan", "--stats", target], limit);
    let (no, ne) = (text(&n.stdout), text(&n.stderr));
    assert_clean(target, &ne);
    assert_ok(&format!("ker run --native-only --asan {target}"), &n);
    assert_eq!(exit_stats(&no)["live_bytes"], 0, "{target}: native heap not empty at exit:\n{no}");
    (program_output(&no), ne)
}

/// `target` runs on the evaluator and natively with identical stdout (see
/// [`native`]). Returns (stdout, evaluator stderr, native stderr).
fn parity_full(dir: &Path, target: &str) -> (String, String, String) {
    let e = ker_in(dir, &["run", "--eval", target]);
    assert_ok(&format!("ker run --eval {target}"), &e);
    let (no, ne) = native(dir, target, Duration::from_secs(600));
    let eo = text(&e.stdout);
    assert_eq!(eo, no, "{target}: the evaluator and the native binary disagree");
    (eo, text(&e.stderr), ne)
}

fn parity(dir: &Path, target: &str) -> String {
    parity_full(dir, target).0
}

// ---------------------------------------------------------------------------
// FB1: Pod values cross threads

const FB1: &str = r#"struct Point { x: Int, y: Int }

fn main() ! {Console} {
  let xs = [1, 2, 3]
  println(show(par_map(xs, fn(x) { (x, x * 2) })))
  println(show(isolate::run(fn() { (10, 20) })))
  let ps = par_map(xs, fn(x) { Point { x: x, y: x + 1 } })
  println(show(ps[2].y))
  println(show(par_map(ps, fn(p) { p.x + p.y })))
  println(show(par_map(ps, fn(p) { (p.x, p) })[1].1.y))
  let pairs = par_map(xs, fn(x) { (x, -x) })
  println(show(par_map(pairs, fn(pr) { (pr.1, pr.0) })))
  println(show(par_map([1.5, 2.5], fn(f) { (f, f * 2.0) })))
  println(show(par_map(xs, fn(x) { { a: x, b: x * x } })[2].b))
  match isolate::run(fn() { Point { x: 5, y: 6 } }) {
    Ok(p) => println("iso point {p.x} {p.y}"),
    Err(_) => println("err"),
  }
  let q = Point { x: 7, y: 8 }
  match isolate::run(fn() { (q, q.x) }) {
    Ok((p, n)) => println("iso pair {p.y} {n}"),
    Err(_) => println("err"),
  }
}
"#;

#[test]
fn fb1_pod_tuples_records_and_structs_cross_par_map_and_isolate() {
    let t = TempDir::new("fb1");
    t.write("fb1.ker", FB1);
    let out = parity(&t.0, "fb1.ker");
    for want in ["[(1, 2), (2, 4), (3, 6)]\n", "Ok((10, 20))\n", "4\n", "[3, 5, 7]\n", "3\n", "[(-1, 1), (-2, 2), (-3, 3)]\n", "9\n", "iso point 5 6\n", "iso pair 8 7\n"] {
        assert!(out.contains(want), "missing {want:?} in:\n{out}");
    }
}

// ---------------------------------------------------------------------------
// Neon B4: trampolines next to a `multi` handler

const B4: &str = r#"effect Pick { multi pick() -> Int, }
fn total() -> Int {
  handle pick() * 10 { return(x) => x, pick() => resume(1) + resume(2) }
}
fn main() ! {Console} {
  println(show(total()))
  println(show(par_map([1, 2, 3], fn(x) { x + 1 })))
  println(show(isolate::run(fn() { total() })))
  println(show(par_map([1, 2], fn(x) { total() + x })))
}
"#;

#[test]
fn b4_multi_handler_programs_keep_their_par_map_and_isolate_trampolines() {
    let t = TempDir::new("b4");
    t.write("b4.ker", B4);
    assert_eq!(parity(&t.0, "b4.ker"), "30\n[2, 3, 4]\nOk(30)\n[31, 32]\n");
}

// ---------------------------------------------------------------------------
// FB2: the `Sync` effect

const SYNC_OK: &str = r#"fn bump(c: Shared[Int]) -> Int ! Sync {
  shared::swap(c, shared::read(c) + 1)
}

fn main() ! {Console, Sync} {
  let c = shared::new(41)
  let old = bump(c)
  println("old {old} now {shared::read(c)}")
  let xs = par_map([1, 2, 3], fn(x) { x * x })
  let _ = shared::swap(c, xs[2])
  println(show(shared::read(c)))
}
"#;

#[test]
fn fb2_sync_marks_shared_cells_and_keeps_par_map_deterministic() {
    let t = TempDir::new("sync");
    t.write("ok.ker", SYNC_OK);
    assert_eq!(parity(&t.0, "ok.ker"), "old 41 now 42\n9\n");
    let bad = [
        ("callback.ker", "fn main() ! {Console, Sync} {\n  let c = shared::new(0)\n  println(show(par_map([1, 2, 3], fn(x) { shared::swap(c, x) })))\n}\n", "UNHANDLED EFFECT"),
        ("toplevel.ker", "let c = shared::new(0)\nfn main() ! {Console} {\n  println(\"x\")\n}\n", "IMPURE CONSTANT"),
        ("nomain.ker", "fn main() ! {Console} {\n  let c = shared::new(0)\n  println(show(shared::read(c)))\n}\n", "UNHANDLED EFFECT"),
        ("isolate.ker", "fn main() ! {Console, Sync} {\n  let c = shared::new(0)\n  println(show(isolate::run(fn() { shared::read(c) })))\n}\n", "UNHANDLED EFFECT"),
    ];
    for (file, src, head) in bad {
        t.write(file, src);
        for mode in ["--eval", "--native-only"] {
            let o = ker_in(&t.0, &["run", mode, file]);
            let e = text(&o.stderr) + &text(&o.stdout);
            assert_eq!(code(&o), 1, "{file} {mode} should be rejected:\n{e}");
            assert!(e.contains(head) && e.contains("Sync"), "{file} {mode}: expected {head} naming Sync:\n{e}");
        }
    }
}

/// `app` -> `dep` (whose `src/lib.ker` is `lib`), with no `ker.caps` yet.
fn granted_workspace(t: &TempDir, dep: &str, lib: &str, app_main: &str) {
    t.write(&format!("{dep}/ker.toml"), &format!("[package]\nname = \"{dep}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n"));
    t.write(&format!("{dep}/src/lib.ker"), lib);
    t.write("app/ker.toml", &format!("[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n{dep} = {{ path = \"../{dep}\" }}\n"));
    t.write("app/src/main.ker", app_main);
}

/// Write the grant `body` for `dep` at the digest `ker check` reports.
fn grant(t: &TempDir, dep: &str, body: &str) {
    t.write("app/ker.caps", &format!("[grant.{dep}]\ndigest = \"sha256:{}\"\n{body}", "0".repeat(64)));
    let o = ker_in(&t.path("app"), &["check", "."]);
    let e = text(&o.stderr) + &text(&o.stdout);
    let i = e.find("is now sha256:").unwrap_or_else(|| panic!("no digest hint:\n{e}"));
    let d: String = e[i + "is now ".len()..].chars().take(71).collect();
    t.write("app/ker.caps", &format!("[grant.{dep}]\ndigest = \"{d}\"\n{body}"));
}

#[test]
fn fb2_a_dependency_needs_the_sync_capability_for_shared_cells() {
    let t = TempDir::new("synccap");
    granted_workspace(
        &t,
        "counter",
        "pub fn bump(c: Shared[Int]) -> Int ! {Sync} {\n  shared::swap(c, shared::read(c) + 1)\n}\n",
        "use counter\n\nfn main() ! {Console, Sync} {\n  let c = shared::new(1)\n  let _ = counter::bump(c)\n  println(show(shared::read(c)))\n}\n",
    );
    grant(&t, "counter", "caps = [\"Console\"]\n");
    let o = ker_in(&t.path("app"), &["run", "."]);
    assert_eq!(code(&o), 1, "{}", text(&o.stderr));
    assert!(text(&o.stderr).contains("E_CAPS_UNGRANTED") && text(&o.stderr).contains("Sync"), "{}", text(&o.stderr));
    grant(&t, "counter", "caps = [\"Sync\"]\n");
    assert_eq!(parity(&t.path("app"), "."), "2\n");
}

// ---------------------------------------------------------------------------
// FB3: collections cross threads and cells

const FB3: &str = r#"fn build_dict(n: Int) -> Dict[String, Int] {
  var d = dict::empty()
  var i = 0
  while i < n {
    d = dict::insert(d, "k{i}", i * 2)
    i += 1
  }
  d
}

fn build_sorted() -> SortedDict[Int, String] {
  var sd = sorted_dict::empty()
  for k in [42, 7, 19, 3, 88] { sd = sorted_dict::insert(sd, k, "v{k}") }
  sd
}

fn build_set() -> Set[String] {
  var s = set::empty()
  for w in ["pear", "apple", "fig"] { s = set::insert(s, w) }
  s
}

fn main() ! {Console, Sync} {
  let d = build_dict(300)
  let e: Dict[String, Int] = dict::empty()
  let sd = build_sorted()
  let s = build_set()
  println(show(par_map([1, 5, 299], fn(x) { dict::get(d, "k{x}") })))
  let made = par_map([2, 3], fn(n) { dict::insert(dict::insert(dict::empty(), "a", n), "b", n + 1) })
  println(show(dict::get(made[1], "b")))
  println(show(par_map([0], fn(x) { dict::len(e) + x })))
  println(show(isolate::run(fn() { sorted_dict::keys(sd) })))
  match isolate::run(fn() { set::insert(s, "kiwi") }) {
    Ok(t) => println(show(set::to_array(t))),
    Err(_) => println("err"),
  }
  match isolate::run(fn() { d }) {
    Ok(dd) => println("iso dict len {dict::len(dd)} k7={dict::get(dd, "k7")}"),
    Err(t) => println("err {t.message}"),
  }
  let c = shared::new(d)
  let old = shared::swap(c, dict::insert(d, "new", 1))
  println("old len {dict::len(old)} now len {dict::len(shared::read(c))} new={dict::get(shared::read(c), "new")}")
  let cs = shared::new(s)
  println(show(set::to_array(shared::read(cs))))
  let nested = shared::new([sd, sd])
  println(show(sorted_dict::keys(shared::read(nested)[1])))
  let ce = shared::new(e)
  println(show(dict::len(shared::read(ce))))
}
"#;

#[test]
fn fb3_dicts_sorted_dicts_and_sets_cross_par_map_isolate_and_shared() {
    let t = TempDir::new("fb3");
    t.write("fb3.ker", FB3);
    let out = parity(&t.0, "fb3.ker");
    for want in [
        "[Some(2), Some(10), Some(598)]\n",
        "Some(4)\n",
        "[0]\n",
        "Ok([3, 7, 19, 42, 88])\n",
        "[\"apple\", \"fig\", \"kiwi\", \"pear\"]\n",
        "iso dict len 300 k7=Some(14)\n",
        "old len 300 now len 301 new=Some(1)\n",
        "[\"apple\", \"fig\", \"pear\"]\n",
        "[3, 7, 19, 42, 88]\n",
    ] {
        assert!(out.contains(want), "missing {want:?} in:\n{out}");
    }
    assert!(out.ends_with("0\n"), "{out}");
}

// ---------------------------------------------------------------------------
// H9: globals once, shared with workers; Fable H1: nested pools

const H9: &str = r#"struct Point { x: Int, y: Int }

let pair = (1, 2)
let origin = Point { x: 3, y: 4 }
let table = debug_trace("table init", array::range(0, 1000))

fn main() ! {Console} {
  let xs = array::range(0, 64)
  var total = 0
  var round = 0
  while round < 20 {
    let ys = par_map(xs, fn(i) { table[i * 7] + pair.1 + origin.y })
    total += ys[63]
    round += 1
  }
  println(show(total))
  println(show(isolate::run(fn() { table[999] + pair.0 + origin.x })))
  let r = par_map([1, 2, 3, 4], fn(x) {
    match isolate::run(fn() { par_map([x, x + 1], fn(y) { y * 10 + table[1] }) }) {
      Ok(a) => a[0] + a[1],
      Err(_) => -1,
    }
  })
  println(show(r))
}
"#;

#[test]
fn h9_pod_globals_are_initialized_once_and_shared_with_workers_and_isolates() {
    let t = TempDir::new("h9");
    t.write("h9.ker", H9);
    let (out, eerr, nerr) = parity_full(&t.0, "h9.ker");
    assert_eq!(out, format!("{}\nOk(1003)\n[32, 52, 72, 92]\n", 20 * (441 + 2 + 4)));
    for (who, err) in [("evaluator", &eerr), ("native", &nerr)] {
        assert_eq!(err.matches("table init").count(), 1, "{who}: the global must be initialized exactly once:\n{err}");
    }
}

const NESTED: &str = r#"fn inner(x: Int) -> Int {
  match isolate::run(fn() { par_map(array::range(x, x + 500), fn(y) { y * 2 }) }) {
    Ok(a) => a[0] + a[499],
    Err(_) => -1,
  }
}

fn main() ! {Console} {
  var round = 0
  var acc = 0
  while round < 5 {
    let r = par_map(array::range(0, 64), fn(x) {
      let direct = par_map([x, x + 1], fn(y) { y * 2 })
      inner(x) + direct[1] - direct[0]
    })
    acc += r[0] + r[63]
    round += 1
  }
  println(show(acc))
}
"#;

#[test]
fn h1_par_map_isolate_par_map_on_one_pool_does_not_deadlock() {
    let t = TempDir::new("h1");
    t.write("nested.ker", NESTED);
    // inner(x) = 4x + 998. A direct map in the worker adds two.
    let want = format!("{}\n", 5 * (1000 + 4 * 63 + 1000));
    let e = ker_limit(&t.0, &["run", "--eval", "nested.ker"], Duration::from_secs(300));
    assert_ok("eval nested", &e);
    assert_eq!(text(&e.stdout), want);
    let (out, _) = native(&t.0, "nested.ker", Duration::from_secs(300));
    assert_eq!(out, want);
}

// ---------------------------------------------------------------------------
// Native Net

const NET_NATIVE: &str = r#"fn show_read(r: Result[String, IoError]) -> String {
  match r {
    Ok(s) => "ok [{s}]",
    Err(e) => "err {e}",
  }
}

fn main() ! {Console, Net} {
  match net_listen("127.0.0.1", 0) {
    Err(e) => println("listen failed {e}"),
    Ok(l) => {
      let port = net_port(l)
      match net_connect("127.0.0.1", port) {
        Err(e) => println("connect failed {e}"),
        Ok(c) => {
          match net_accept(l) {
            Err(e) => println("accept failed {e}"),
            Ok(s) => {
              println("tokens big: {l > 65536 and c > 65536 and s > 65536}")
              println("tokens distinct: {l != c and c != s and l != s}")
              println("guessed 1: {show_read(net_read(1, 4))}")
              println("guessed 2: {show_read(net_read(2, 4))}")
              println("max 0: {show_read(net_read(s, 0))}")
              println("max -5: {show_read(net_read(s, -5))}")
              let _ = net_write(c, "hello")
              println("read: {show_read(net_read(s, 64))}")
              net_close(s)
              net_close(s)
              println("after close: {show_read(net_read(s, 4))}")
            },
          }
          // `c` and `l` stay open: `main` releases them when it returns
        },
      }
    },
  }
  match net::listen("[::1]", 0) {
    Err(e) => println("listen [::1] failed: {e}"),
    Ok(l6) => {
      match net::connect("[::1]", net::port(l6)) {
        Err(e) => println("connect [::1] failed: {e}"),
        Ok(c6) => {
          match net::accept(l6) {
            Err(e) => println("accept [::1] failed: {e}"),
            Ok(s6) => {
              let _ = net::write(c6, "v6")
              match net::read(s6, 8) {
                Ok(m) => println("got {m} over [::1]"),
                Err(e) => println("read failed: {e}"),
              }
            },
          }
        },
      }
    },
  }
}
"#;

const NET_HOSTS: &str = r#"fn main() ! {Console, Net} {
  for h in ["010.0.0.1", "1.2.3.04", "256.0.0.1", "1.2.3", "[127.0.0.1]", "[::1", "::00001", "[::00001]", "0:0:0:00000::1", "::1%lo0"] {
    match net::listen(h, 0) {
      Ok(_) => println("{h} accepted"),
      Err(e) => println("{e}"),
    }
    match net::dial(h, 9, true) {
      Ok(_) => println("{h} dialled"),
      Err(e) => println("{e}"),
    }
  }
}
"#;

#[test]
fn native_net_handles_are_random_tokens_and_reads_and_hosts_are_strict() {
    let t = TempDir::new("net");
    t.write("net.ker", NET_NATIVE);
    let (out, _) = native(&t.0, "net.ker", Duration::from_secs(300));
    for want in [
        "tokens big: true\n",
        "tokens distinct: true\n",
        "guessed 1: err IoError(NotFound, \"\", \"E_NET_CLOSED: no such open socket\")\n",
        "guessed 2: err IoError(NotFound, \"\", \"E_NET_CLOSED: no such open socket\")\n",
        "max 0: ok []\n",
        "max -5: ok []\n",
        "read: ok [hello]\n",
        "after close: err IoError(NotFound, \"\", \"E_NET_CLOSED: no such open socket\")\n",
    ] {
        assert!(out.contains(want), "missing {want:?} in:\n{out}");
    }
    // IPv6 loopback may be absent on a CI host; when it is there, brackets work.
    assert!(out.contains("got v6 over [::1]\n") || out.contains("listen [::1] failed: IoError(Other"), "{out}");
}

#[test]
fn malformed_ip_literals_are_refused_on_both_back_ends() {
    let t = TempDir::new("nethosts");
    t.write("hosts.ker", NET_HOSTS);
    let out = parity(&t.0, "hosts.ker");
    for h in ["010.0.0.1", "1.2.3.04", "256.0.0.1", "1.2.3", "[127.0.0.1]", "[::1", "::00001", "[::00001]", "0:0:0:00000::1", "::1%lo0"] {
        assert!(out.contains(&format!("E_NET_INVALID: `{h}` is not an IP literal or `localhost`")), "{h} not refused:\n{out}");
        assert!(out.contains(&format!("E_NET_INVALID: `{h}` is not an IP literal or a lowercase DNS name")), "{h} not refused by dial:\n{out}");
    }
}

// ---------------------------------------------------------------------------
// Neon H2: task::group cleanups

const GROUP: &str = r#"fn work(n: Int) -> Int {
  n * 10
}

fn aborted() -> Int ! {Throw[String]} {
  let (r, _) = task::group(fn() {
    let t0 = task::spawn_finally(fn() { work(0) }, fn() { debug_trace("fin 0 must not run", -100) })
    let _ = task::join(t0)
    let _ = task::spawn_finally(fn() { work(1) }, fn() { debug_trace("fin 1", -1) })
    let _ = task::spawn(fn() { work(2) })
    let t3 = task::spawn_finally(fn() { work(3) }, fn() { debug_trace("fin 3 at cancel", -3) })
    task::cancel(t3)
    let _ = task::spawn_finally(fn() { work(4) }, fn() { debug_trace("fin 4", -4) })
    if work(1) > 5 {
      throw("boom")
    }
    7
  })
  r
}

fn normal() -> Array[Outcome[Int]] {
  let (_, outs) = task::group(fn() {
    let _ = task::spawn_finally(fn() { work(5) }, fn() { debug_trace("fin 5 must not run", -5) })
    let _ = task::spawn_finally(fn() { work(6) }, fn() { debug_trace("fin 6 must not run", -6) })
    let t7 = task::spawn_finally(fn() { work(7) }, fn() { debug_trace("fin 7 at cancel", -7) })
    task::cancel(t7)
    0
  })
  outs
}

fn main() ! {Console} {
  let r = handle aborted() {
    throw(e) => {
      println("caught {e}")
      -1
    },
  }
  println("aborted -> {r}")
  for o in normal() {
    match o {
      Done(v) => println("done {v}"),
      Cancelled(Some(v)) => println("cancelled, finally {v}"),
      InvalidTask => println("invalid task"),
      Cancelled(None) => println("cancelled"),
    }
  }
}
"#;

#[test]
fn h2_an_aborted_task_group_runs_pending_cleanups_lifo_and_a_normal_end_runs_none_twice() {
    let t = TempDir::new("group");
    t.write("group.ker", GROUP);
    let (out, eerr, nerr) = parity_full(&t.0, "group.ker");
    assert_eq!(out, "caught boom\naborted -> -1\ndone 50\ndone 60\ncancelled, finally -7\n");
    for (who, err) in [("evaluator", &eerr), ("native", &nerr)] {
        let fins: Vec<&str> = err.lines().filter(|l| l.contains("fin ")).collect();
        assert_eq!(
            fins,
            [
                "[debug_trace] fin 3 at cancel: -3",
                "[debug_trace] fin 4: -4",
                "[debug_trace] fin 1: -1",
                "[debug_trace] fin 7 at cancel: -7",
            ],
            "{who} cleanups:\n{err}"
        );
    }
}

// ---------------------------------------------------------------------------
// H6 / Neon H9: native process timeout and shells

fn have_perl() -> bool {
    Command::new("perl").args(["-e", "exit 0"]).stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success())
}

#[test]
fn native_process_timeout_kills_the_group_even_after_the_child_exits_and_shells_are_refused_ignoring_case() {
    let t = TempDir::new("proc");
    let pidfile = t.path("grandchild.pid");
    let perl = have_perl();
    // A grandchild keeps stdout open after the child exits: the timeout must
    // still fire, and kill it with the child's process group.
    let hold = if perl {
        format!(
            "  let hold = process::args(process::command(\"perl\"), [\"-e\", \"fork and exit; open(F, '>', shift); print F $$; close F; sleep 30\", \"{}\"])\n  println(report(process::run(hold, 700)))\n",
            pidfile.display()
        )
    } else {
        String::new()
    };
    let src = format!(
        "use std::process\n\nfn report(r: Result[process::ProcessOutput, process::ProcessError]) -> String {{\n  match r {{\n    Ok(o) => \"status {{o.status}} out [{{o.stdout}}]\",\n    Err(e) => \"error {{e.code}}: {{e.message}}\",\n  }}\n}}\n\nfn main() ! {{Console, process::Process}} {{\n{hold}  println(report(process::run(process::command(\"/bin/SH\"), 2000)))\n  println(report(process::run(process::command(\"/usr/bin/Env\"), 2000)))\n  println(report(process::run(process::args(process::command(\"echo\"), [\"fine\"]), 2000)))\n}}\n"
    );
    t.write("proc.ker", &src);
    let start = Instant::now();
    let (out, _) = native(&t.0, "proc.ker", Duration::from_secs(300));
    let took = start.elapsed();
    assert!(out.contains("error E_PROCESS_SHELL: `/bin/SH` interprets its arguments as code"), "{out}");
    assert!(out.contains("error E_PROCESS_SHELL: `/usr/bin/Env` interprets its arguments as code"), "{out}");
    assert!(out.ends_with("status 0 out [fine\n]\n"), "{out}");
    if perl {
        assert!(out.starts_with("error E_PROCESS_TIMEOUT: `perl` ran longer than 700 ms\n"), "{out}");
        // compiling dominates; the grandchild alone would hold the run for 30 s
        assert!(took < Duration::from_secs(25), "the timeout did not cover draining: {took:?}");
        let pid = std::fs::read_to_string(&pidfile).expect("the grandchild wrote its pid");
        let alive = Command::new("kill").args(["-0", pid.trim()]).stderr(Stdio::null()).status().is_ok_and(|s| s.success());
        assert!(!alive, "grandchild {pid} survived the timeout");
    }
}

#[test]
fn task_handles_are_scoped_before_work_or_cleanup() {
    let t = TempDir::new("scope");
    t.write("scope.ker", r#"fn main() ! Console {
  let (expired, _) = task::group(fn() { task::spawn(fn() { 1 }) })
  let (r, xs) = task::group(fn() {
    let a = task::spawn(fn() { debug_trace("outer", 10) })
    let (q, ys) = task::group(fn() {
      let b = task::spawn_finally(fn() { debug_trace("wrong", 20) }, fn() { debug_trace("cleanup", -20) })
      let invalid = task::join(a)
      let rejected = task::try_cancel(a)
      let _ = debug_trace("after rejection", 0)
      let accepted = task::try_cancel(b)
      task::cancel(b)
      (invalid, rejected, accepted, task::join(b))
    })
    task::cancel(expired)
    (q, ys, task::join(expired), task::join(a), task::join(a))
  })
  println(show(r))
  println(show(xs))
}
"#);
    let (out, eval, native) = parity_full(&t.0, "scope.ker");
    assert_eq!(out, "((InvalidTask, false, true, Cancelled(Some(-20))), [Cancelled(Some(-20))], InvalidTask, Done(10), Done(10))\n[Done(10)]\n");
    for err in [eval, native] {
        let events: Vec<_> = err.lines().filter(|line| line.starts_with("[debug_trace]")).collect();
        assert_eq!(events, ["[debug_trace] after rejection: 0", "[debug_trace] cleanup: -20", "[debug_trace] outer: 10"]);
    }
}

#[test]
fn shared_lifetime_in_a_running_program_and_across_transfers() {
    let t = TempDir::new("shared-lifetime");
    t.write("cells.ker", r#"fn exercise(a: Array[Int]) ! {Sync, RuntimeStats, Console} {
  var i = 0
  var n = 0
  while i < 512 {
    let s = shared::new(a)
    if i == 511 { runtime_stats::report("held") }
    n += shared::read(s)[0]
    i += 1
  }
  println(show(n))
}

fn aliases() ! {Console, Sync} {
  let cell = shared::new(4)
  let wrap = shared::new([cell])
  let from_pool = par_map([cell, cell], fn(h) { isolate::run(fn() { h }) })
  let inner = shared::read(wrap)[0]
  match (from_pool[0], from_pool[1]) {
    (Ok(a), Ok(b)) => {
      println(show(shared::swap(a, 7)))
      println(show(shared::read(inner)))
      println(show(shared::read(b)))
    },
    _ => println("transfer failed"),
  }
}

fn main() ! {Console, Sync, RuntimeStats} {
  var a: Array[Int] = []
  while len(a) < 8192 { a = push(a, len(a)) }
  exercise(a)
  runtime_stats::report("gone")
  aliases()
  runtime_stats::report("released")
}
"#);
    for backend in ["--eval", "--asan"] {
        let result = ker_in(&t.0, &["run", backend, "--stats", "cells.ker"]);
        assert_ok(backend, &result);
        let (out, err) = (text(&result.stdout), text(&result.stderr));
        assert_clean(backend, &err);
        assert_eq!(program_output(&out), "0\n4\n7\n7\n");
        let stats = if backend == "--eval" { &err } else { &out };
        let held = stats.lines().find(|line| line.contains("held")).unwrap();
        assert!(held.contains("shared_cells=1 "), "{stats}");
        let bytes: u64 = held.split("snapshot_bytes=").nth(1).unwrap().split_whitespace().next().unwrap().parse().unwrap();
        assert!(bytes >= 8192 * 8, "{stats}");
        for label in ["gone", "released", if backend == "--eval" { "total" } else { "exit" }] {
            let line = stats.lines().find(|line| line.contains(label)).unwrap();
            assert!(line.contains("shared_cells=0 snapshot_bytes=0"), "{stats}");
        }
        if backend == "--asan" {
            assert_eq!(exit_stats(&out)["live_bytes"], 0);
        }
    }
}

#[test]
fn shared_swap_rejects_indirect_cycles_and_native_traps_drain_handles() {
    let t = TempDir::new("shared-cycle");
    t.write("cycle.ker", r#"type Node = End | Link(Shared[Node])
fn main() ! Sync {
  let a = shared::new(End)
  let b = shared::new(Link(a))
  let _ = shared::swap(a, Link(b))
  ()
}
"#);
    for backend in ["--eval", "--asan"] {
        let result = ker_in(&t.0, &["run", backend, "--stats", "cycle.ker"]);
        let err = text(&result.stderr);
        assert_clean(backend, &err);
        assert_eq!(code(&result), 3, "{err}");
        // Both back ends report the cycle in the same words.
        let msg = "shared::swap: the value refers back to this cell, so storing it would make a cycle";
        assert!(err.lines().any(|l| l.strip_prefix("internal: ").unwrap_or(l) == msg), "{err}");
        if backend == "--asan" {
            let stats = exit_stats(&text(&result.stdout));
            assert_eq!((stats["live_bytes"], stats["shared_cells"], stats["snapshot_bytes"]), (0, 0, 0));
        }
    }
}

#[test]
fn task_handles_from_workers_and_isolates_cannot_alias_a_local_task() {
    let t = TempDir::new("scope-transfer");
    t.write("transfer.ker", r#"fn expired(v: Int) -> Task {
  let (t, _) = task::group(fn() { task::spawn(fn() { v }) })
  t
}
fn main() ! Console {
  let xs = par_map([1, 2, 3], expired)
  let (q, ys) = task::group(fn() {
    let t = task::spawn(fn() { 77 })
    let other = isolate::run(fn() { expired(4) })
    let old = match other {
      Ok(u) => task::join(u),
      Err(_) => Done(-1),
    }
    let r = task::join(xs[1])
    let s = task::try_cancel(xs[0])
    (r, s, old, task::join(t))
  })
  println(show(q))
  println(show(ys))
}
"#);
    assert_eq!(parity(&t.0, "transfer.ker"), "(InvalidTask, false, InvalidTask, Done(77))\n[Done(77)]\n");
    t.write("private.ker", "fn forged() -> Task { Task(1, -1) }\n");
    let check = ker_in(&t.0, &["check", "private.ker"]);
    assert!(!check.status.success() && text(&check.stdout).contains("`Task` is a constructor of the opaque type `Task`"));
}

#[test]
fn large_frames_on_worker_and_isolate_stacks_trap_cleanly() {
    let t = TempDir::new("worker-stack");

    // 1. Recursive descend + >1 MiB frame in isolate::run at --opt 0 (and --asan).
    let f_iso = t.write(
        "iso_big.ker",
        r#"alias T0 = (Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int)
alias T1 = (T0, T0, T0, T0)
alias T2 = (T1, T1, T1, T1)
alias T3 = (T2, T2, T2, T2)
alias T4 = (T3, T3, T3, T3)
alias T5 = (T4, T4, T4, T4)

fn mk(x: Int) -> T5 {
  let t0: T0 = (x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x)
  let t1: T1 = (t0, t0, t0, t0)
  let t2: T2 = (t1, t1, t1, t1)
  let t3: T3 = (t2, t2, t2, t2)
  let t4: T4 = (t3, t3, t3, t3)
  (t4, t4, t4, t4)
}

fn big(x: Int) -> Int {
  let a0 = mk(x)
  let a1 = mk(x + 1)
  let a2 = mk(x + 2)
  let a3 = mk(x + 3)
  a0.0.0.0.0.0.0 + a1.0.0.0.0.0.0 + a2.0.0.0.0.0.0 + a3.0.0.0.0.0.0
}

fn descend(d: Int, trigger: Bool) -> Int {
  if d <= 0 { if trigger { big(1) } else { 1 } } else { descend(d - 1, trigger) + 1 }
}

fn main() ! Console {
  var lo = 0
  var hi = 200000
  while lo + 1 < hi {
    let mid = lo + int::quot(hi - lo, 2)
    match isolate::run(fn() { descend(mid, false) }) {
      Ok(_) => { lo = mid },
      Err(_) => { hi = mid },
    }
  }
  let d = lo
  match isolate::run(fn() { descend(d, true) }) {
    Ok(v) => println("ok:{v}"),
    Err(e) => println("trapped:{e.category}"),
  }
}
"#,
    );
    let bin_iso = t.path("iso_big_bin");
    let build = ker_in(&t.0, &["build", "--opt", "0", "--stats", f_iso.to_str().unwrap(), "-o", bin_iso.to_str().unwrap()]);
    assert_eq!(code(&build), 0, "build iso_big failed:\n{}", text(&build.stderr));
    let run = Command::new(&bin_iso).current_dir(&t.0).output().unwrap();
    let out = text(&run.stdout);
    let err = text(&run.stderr);
    assert_eq!(code(&run), 0, "iso_big crashed or failed (expected clean trap):\nstdout:\n{out}\nstderr:\n{err}");
    assert!(out.contains("trapped:stack-overflow"), "expected trapped:stack-overflow:\n{out}");
    assert_eq!(exit_stats(&out)["live_bytes"], 0, "iso_big leaked:\n{out}");

    // 1b. Same under --opt 0 --asan.
    let bin_iso_asan = t.path("iso_big_asan_bin");
    let build = ker_in(&t.0, &["build", "--opt", "0", "--asan", "--stats", f_iso.to_str().unwrap(), "-o", bin_iso_asan.to_str().unwrap()]);
    assert_eq!(code(&build), 0, "build iso_big_asan failed:\n{}", text(&build.stderr));
    let run = Command::new(&bin_iso_asan)
        .current_dir(&t.0)
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .unwrap();
    let out = text(&run.stdout);
    let err = text(&run.stderr);
    assert_clean("iso_big_asan", &err);
    assert_eq!(code(&run), 0, "iso_big_asan crashed or failed:\nstdout:\n{out}\nstderr:\n{err}");
    assert!(out.contains("trapped:stack-overflow"), "expected trapped:stack-overflow under ASan:\n{out}");
    assert_eq!(exit_stats(&out)["live_bytes"], 0, "iso_big_asan leaked:\n{out}");

    // 2. Recursive descend + >1 MiB frame in par_map at --opt 0.
    let f_pm = t.write(
        "pm_big.ker",
        r#"alias T0 = (Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int)
alias T1 = (T0, T0, T0, T0)
alias T2 = (T1, T1, T1, T1)
alias T3 = (T2, T2, T2, T2)
alias T4 = (T3, T3, T3, T3)
alias T5 = (T4, T4, T4, T4)

fn mk(x: Int) -> T5 {
  let t0: T0 = (x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x)
  let t1: T1 = (t0, t0, t0, t0)
  let t2: T2 = (t1, t1, t1, t1)
  let t3: T3 = (t2, t2, t2, t2)
  let t4: T4 = (t3, t3, t3, t3)
  (t4, t4, t4, t4)
}

fn big(x: Int) -> Int {
  let a0 = mk(x)
  let a1 = mk(x + 1)
  let a2 = mk(x + 2)
  let a3 = mk(x + 3)
  a0.0.0.0.0.0.0 + a1.0.0.0.0.0.0 + a2.0.0.0.0.0.0 + a3.0.0.0.0.0.0
}

fn descend(d: Int, trigger: Bool) -> Int {
  if d <= 0 { if trigger { big(1) } else { 1 } } else { descend(d - 1, trigger) + 1 }
}

fn main() ! Console {
  var lo = 0
  var hi = 200000
  while lo + 1 < hi {
    let mid = lo + int::quot(hi - lo, 2)
    match isolate::run(fn() { descend(mid, false) }) {
      Ok(_) => { lo = mid },
      Err(_) => { hi = mid },
    }
  }
  let d = lo - 5
  let _ = par_map([d, d], fn(depth) { descend(depth, true) })
  println("ok")
}
"#,
    );
    let bin_pm = t.path("pm_big_bin");
    let build = ker_in(&t.0, &["build", "--opt", "0", "--stats", f_pm.to_str().unwrap(), "-o", bin_pm.to_str().unwrap()]);
    assert_eq!(code(&build), 0, "build pm_big failed:\n{}", text(&build.stderr));
    let run = Command::new(&bin_pm).current_dir(&t.0).output().unwrap();
    let out = text(&run.stdout);
    let err = text(&run.stderr);
    assert_eq!(code(&run), 3, "pm_big crashed instead of trapping stack overflow:\nstdout:\n{out}\nstderr:\n{err}");
    assert!(err.contains("stack overflow"), "expected stack overflow trap:\n{err}");
    assert_eq!(exit_stats(&out)["live_bytes"], 0, "pm_big leaked:\n{out}");

    // 3. Zero-recursion >8 MiB frame in isolate::run and direct par_map([1], big) at --opt 0.
    let mut big_lets = String::new();
    for i in 0..34 {
        big_lets.push_str(&format!("  let a{i} = mk(x + {i})\n"));
    }
    let f_zero = t.write(
        "zero_rec_big.ker",
        &format!(
            r#"alias T0 = (Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int)
alias T1 = (T0, T0, T0, T0)
alias T2 = (T1, T1, T1, T1)
alias T3 = (T2, T2, T2, T2)
alias T4 = (T3, T3, T3, T3)
alias T5 = (T4, T4, T4, T4)

fn mk(x: Int) -> T5 {{
  let t0: T0 = (x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x)
  let t1: T1 = (t0, t0, t0, t0)
  let t2: T2 = (t1, t1, t1, t1)
  let t3: T3 = (t2, t2, t2, t2)
  let t4: T4 = (t3, t3, t3, t3)
  (t4, t4, t4, t4)
}}

fn big(x: Int) -> Int {{
{big_lets}  a0.0.0.0.0.0.0 + a33.0.0.0.0.0.0
}}

fn main() ! Console {{
  println("main:{{big(1)}}")
  match isolate::run(fn() {{ big(1) }}) {{
    Ok(v) => println("iso:{{v}}"),
    Err(e) => println("trapped:{{e.category}}"),
  }}
  let ys = par_map([1], big)
  println("pm:{{ys[0]}}")
}}
"#
        ),
    );
    let bin_zero = t.path("zero_big_bin");
    let build = ker_in(&t.0, &["build", "--opt", "0", "--stats", f_zero.to_str().unwrap(), "-o", bin_zero.to_str().unwrap()]);
    assert_eq!(code(&build), 0, "build zero_rec_big failed:\n{}", text(&build.stderr));
    let run = Command::new(&bin_zero).current_dir(&t.0).output().unwrap();
    let out = text(&run.stdout);
    let err = text(&run.stderr);
    assert_eq!(code(&run), 0, "zero_rec_big crashed:\nstdout:\n{out}\nstderr:\n{err}");
    assert!(out.contains("main:35\niso:35\npm:35\n"), "unexpected zero_rec_big output:\n{out}");
    assert_eq!(exit_stats(&out)["live_bytes"], 0, "zero_rec_big leaked:\n{out}");
}
