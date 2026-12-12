//! v0.6 Wave 6-2: the whole v0.6 surface end to end, through the real `ker`
//! binary, on the reference evaluator and as native binaries under ASan.
//!
//! - Concurrency: `par_map`, `isolate::run` (arithmetic, bounds, `panic`
//!   and stack-overflow traps contained), `Shared` cells and structured task
//!   groups print the same on both back ends, with an empty native heap.
//! - Native collections (`Dict`, `SortedDict`, `Set`, `array::sort`,
//!   `list::sort`, string search) agree with the evaluator.
//! - `use std::{bigint, regex, arena, csv, json, bytes, fs, time, process,
//!   cli}` loads in single files and packages, in `ker run` (both back
//!   ends), `ker test`, `ker doc --test`, the REPL and the language server.
//! - `Net`: a loopback exchange and its error codes agree between back
//!   ends; in a package, `ker.caps` must grant `Net` and the hosts are deny
//!   by default, enforced on both back ends.
//! - `std::process`: argv-only processes, shell refusal, timeouts, spawn
//!   errors and handler mocks agree between back ends; a dependency needs
//!   the `Process` grant.
//! - `ker run --record` / `--replay` in single-file and package mode: a
//!   replay answers from the trace alone, and an edited trace, a diverging
//!   run and a short run fail with `E_TRACE_DIGEST`, `E_REPLAY_MISMATCH`
//!   and `E_REPLAY_UNCONSUMED`; masked effects stay out of the trace.
//! - `ker mutate --json` speaks protocol 2; `ker audit` shows `[native]`.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

const KER: &str = env!("CARGO_BIN_EXE_ker");

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ker-v06-e2e-{}-{}-{}", tag, std::process::id(), n));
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

/// `ker <args>` in `dir`, with sanitizers set to halt on the first report.
fn ker_in(dir: &Path, args: &[&str]) -> Output {
    Command::new(KER)
        .args(args)
        .current_dir(dir)
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .unwrap()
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

/// `target` (a file or a package directory, relative to `dir`) runs on the
/// evaluator and natively under ASan with identical output and an empty
/// native heap at exit. Returns the output.
fn parity(dir: &Path, target: &str) -> String {
    let e = ker_in(dir, &["run", "--eval", target]);
    assert_ok(&format!("ker run --eval {target}"), &e);
    let n = ker_in(dir, &["run", "--native-only", "--asan", "--stats", target]);
    assert_clean(target, &text(&n.stderr));
    assert_ok(&format!("ker run --native-only --asan {target}"), &n);
    let (eo, no) = (text(&e.stdout), text(&n.stdout));
    assert_eq!(eo, program_output(&no), "{target}: the evaluator and the native binary disagree");
    assert_eq!(exit_stats(&no)["live_bytes"], 0, "{target}: native heap not empty at exit:\n{no}");
    eo
}

// ---------------------------------------------------------------------------
// Concurrency

const CONCURRENCY: &str = r#"fn show_trap(r: Result[Int, TrapInfo]) -> String {
  match r {
    Ok(v) => "ok {v}",
    Err(t) => "trapped {t.category}",
  }
}

fn deep(n: Int) -> Int {
  if n == 0 { 0 } else { 1 + deep(n - 1) }
}

fn describe(o: Outcome[Int]) -> String {
  match o {
    Done(v) => "done {v}",
    InvalidTask => "invalid task",
    Cancelled(None) => "cancelled",
    Cancelled(Some(v)) => "cancelled finally {v}",
  }
}

fn main() ! {Console, Sync} {
  let xs = [1, 2, 3, 4, 5, 6, 7, 8]
  let k = 10
  println(show(par_map(xs, fn(x) { x * x + k })))
  println(show(par_map([1.5, 2.5], fn(x) { x * 2.0 })))
  println(show(par_map(xs, fn(x) { "n{x}" })))
  let z = 0
  println(show_trap(isolate::run(fn() { 7 * 6 })))
  println(show_trap(isolate::run(fn() { int::quot(1, z) })))
  println(show_trap(isolate::run(fn() { xs[100] })))
  println(show_trap(isolate::run(fn() {
    panic("boom")
    1
  })))
  println(show_trap(isolate::run(fn() { deep(100000000) })))
  let c = shared::new(41)
  let old = shared::swap(c, 42)
  println("old {old} now {shared::read(c)}")
  let names = shared::new(["a", "b"])
  let _ = shared::swap(names, ["c"])
  println(show(shared::read(names)))
  let (sum, outcomes) = task::group(fn() {
    let a = task::spawn(fn() { 10 * 10 })
    let b = task::spawn(fn() { 7 })
    let c2 = task::spawn_finally(fn() { 1000 }, fn() { -1 })
    let d = task::spawn(fn() { 3 })
    task::cancel(c2)
    task::cancel(d)
    task::sleep(25)
    task::yield_now()
    let t = task::now()
    let e = task::spawn(fn() { 5 })
    match (task::join(a), task::join(b)) {
      (Done(x), Done(y)) => x + y + t,
      _ => 0,
    }
  })
  println("sum {sum}")
  for o in outcomes {
    println(describe(o))
  }
}
"#;

#[test]
fn concurrency_surface_agrees_between_eval_and_native_under_asan() {
    let t = TempDir::new("conc");
    t.write("conc.ker", CONCURRENCY);
    let out = parity(&t.0, "conc.ker");
    let expected = "[11, 14, 19, 26, 35, 46, 59, 74]\n[3.0, 5.0]\n[\"n1\", \"n2\", \"n3\", \"n4\", \"n5\", \"n6\", \"n7\", \"n8\"]\n\
                    ok 42\ntrapped arithmetic\ntrapped bounds\ntrapped panic\ntrapped stack-overflow\n\
                    old 41 now 42\n[\"c\"]\nsum 132\ndone 100\ndone 7\ncancelled finally -1\ncancelled\ndone 5\n";
    assert_eq!(out, expected);
}

const COLLECTIONS: &str = r#"fn main() ! {Console} {
  var d = dict::empty()
  var i = 0
  while i < 500 {
    d = dict::insert(d, "k{i % 97}", i)
    i += 1
  }
  println("dict len {dict::len(d)} k5={dict::get(d, "k5")} first={dict::keys(d)[0]}")
  var sd = sorted_dict::empty()
  for k in [42, 7, 19, 3, 88, 7] {
    sd = sorted_dict::insert(sd, k, k * 10)
  }
  println("sorted keys {sorted_dict::keys(sd)} min={sorted_dict::min_entry(sd)} range={sorted_dict::range(sd, 5, 50)}")
  var s = set::empty()
  for w in ["pear", "apple", "fig", "apple"] {
    s = set::insert(s, w)
  }
  println("set {set::to_array(s)} has fig {set::contains(s, "fig")} max={set::max(s)}")
  println(show(array::sort([5, -2, 9, 0, 5, 3])))
  println(show(list::to_array(list::sort(to_list(["b", "a", "c"])))))
  println(show(str::contains("haystack with needle", "needle")))
  println(show(array::sort([3.5, -0.0, 0.0, -1.25])))
}
"#;

#[test]
fn native_collections_sort_and_search_agree_with_the_evaluator() {
    let t = TempDir::new("coll");
    t.write("coll.ker", COLLECTIONS);
    let out = parity(&t.0, "coll.ker");
    assert!(out.starts_with("dict len 97 k5=Some(490) first=k0\n"), "{out}");
    assert!(out.contains("sorted keys [3, 7, 19, 42, 88] min=Some((3, 30)) range=[(7, 70), (19, 190), (42, 420)]"), "{out}");
    assert!(out.contains("[-2, 0, 3, 5, 5, 9]\n[\"a\", \"b\", \"c\"]\ntrue\n[-1.25, -0.0, 0.0, 3.5]\n"), "{out}");
}

// ---------------------------------------------------------------------------
// `use std::...` everywhere

#[test]
fn std_json_csv_and_bigint_boundaries_agree_across_backends() {
    use ker::stdlib::{bigint::BigInt, json_codec};

    let t = TempDir::new("stdlib-boundaries");
    let program = r#"use std::json
use std::csv
use std::bigint

fn main() ! Console {
  for s in ["-9223372036854775808", "9223372036854775807", "-9223372036854775809", "9223372036854775808", "1.0", "1e0"] {
    match json::parse(s) {
      Err(e) => println(e.code),
      Ok(j) => match json::as_int(j) {
        Ok(i) => println(show(i)),
        Err(e) => println(e.code),
      },
    }
  }
  match json::format_strict(json::to_json_schema(json::SInt)) {
    Ok(s) => println(s),
    Err(e) => println(e.code),
  }
  let dup = json::JObj([("x", json::JNull), ("x", json::JInt(1))])
  match json::format_strict(json::JArr([dup])) {
    Err(e) => println(e.code),
    Ok(s) => println(s),
  }
  let row = ["a🙂b", "猫", ""]
  let line = csv::format_record(row, "🙂")
  let rows = csv::fold_records(str::chars(line), "🙂", [], fn(acc, r) { push(acc, r) })
  println(show(rows == Ok([row])))
  match csv::try_format_record(row, "||") {
    Err(e) => println(show(str::starts_with(e.message, "E_CSV_DELIMITER"))),
    Ok(s) => println(s),
  }
  var xs = []
  for s in BIGINT_INPUT {
    match bigint::parse(s) {
      Some(x) => { xs = push(xs, x) }
      None => panic("invalid fixture")
    }
  }
  println(str::join(map(bigint::sort_numeric(xs), bigint::to_string), ","))
}
"#;
    let numbers = ["1000000000", "-1", "999999999", "0", "-1000000000", "1", "-2", "1", "123456789012345678901234567890", "-123456789012345678901234567890"];
    t.write("bounds.ker", &program.replace("BIGINT_INPUT", &format!("{numbers:?}")));
    let out = parity(&t.0, "bounds.ker");
    let mut xs = numbers.map(|n| BigInt::parse(n).unwrap());
    xs.sort();
    let sorted = xs.map(|n| n.to_string()).join(",");
    let bounds = json_codec::to_json_schema(&json_codec::Schema::Int, &[]);
    let schema = json_codec::format_strict(&bounds).unwrap();
    let (lo, hi) = (i64::MIN, i64::MAX);
    assert_eq!(out, format!("{lo}\n{hi}\nE_JSON_NUMBER\nE_JSON_NUMBER\nE_DECODE_TYPE\nE_DECODE_TYPE\n{schema}\nE_JSON_DUPLICATE_KEY\ntrue\ntrue\n{sorted}\n"));
}

const STD_MAIN: &str = r#"use std::bigint
use std::regex::{compile, is_match}
use std::time
use std::csv
use std::json
use std::bytes
use std::fs
use std::arena
use std::process
use std::cli

fn main() ! {Console} {
  println(bigint::to_string(bigint::mul(bigint::from_int(99999999999), bigint::from_int(99999999999))))
  match compile("a+b") {
    Ok(re) => println(show(is_match(re, "xaab"))),
    Err(e) => println("bad pattern"),
  }
  println(time::format_iso8601(time::from_unix_ms(1796812200000)))
  println(show(fs::normalize("a/./b/../c")))
  println(show(csv::parse("a,b\n1,2\n")))
  println(show(json::parse("[1, 2.5, true]")))
  println(show(bytes::pack_int(bytes::U16, bytes::Big, 258)))
  let (ar, id) = arena::insert(arena::empty(), "node")
  println(show(arena::get(ar, id)))
  println(process::command("ls").program)
  println(show(cli::has_flag(cli::Matches { flags: ["v"], values: dict::empty(), rest: [] }, "v")))
}
"#;

const STD_OUT: &str = "9999999999800000000001\ntrue\n2026-12-09T10:30:00.000Z\nSome(\"a/c\")\nOk([[\"a\", \"b\"], [\"1\", \"2\"]])\nOk(JArr([JInt(1), JFloat(2.5), JBool(true)]))\nSome([1, 2])\nSome(\"node\")\nls\ntrue\n";

/// A minimal LSP client: the `publishDiagnostics` (uri, codes) the server
/// sends for `docs` (uri, text).
fn lsp_diagnostics(docs: &[(&str, &str)]) -> Vec<(String, Vec<String>)> {
    fn frame(body: String) -> Vec<u8> {
        let mut v = format!("Content-Length: {}\r\n\r\n", body.len()).into_bytes();
        v.extend(body.into_bytes());
        v
    }
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n");
    let mut child = Command::new(KER).arg("lsp").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(&frame(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":{}}}"#.to_string())).unwrap();
    stdin.write_all(&frame(r#"{"jsonrpc":"2.0","method":"initialized","params":{}}"#.to_string())).unwrap();
    for (uri, src) in docs {
        let body = format!(r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"{uri}","languageId":"ker","version":1,"text":"{}"}}}}}}"#, esc(src));
        stdin.write_all(&frame(body)).unwrap();
    }
    stdin.write_all(&frame(r#"{"jsonrpc":"2.0","id":2,"method":"shutdown"}"#.to_string())).unwrap();
    stdin.write_all(&frame(r#"{"jsonrpc":"2.0","method":"exit"}"#.to_string())).unwrap();
    drop(stdin);
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut out = Vec::new();
    loop {
        let mut len = None;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap() == 0 {
                child.wait().unwrap();
                return out;
            }
            let line = line.trim();
            if line.is_empty() {
                break;
            }
            if let Some(v) = line.strip_prefix("Content-Length:") {
                len = Some(v.trim().parse::<usize>().unwrap());
            }
        }
        let mut body = vec![0; len.expect("Content-Length header")];
        reader.read_exact(&mut body).unwrap();
        let msg = ker::json::Json::parse(&text(&body)).unwrap();
        if msg.get("method").and_then(|m| m.as_str()) == Some("textDocument/publishDiagnostics") {
            let params = msg.get("params").unwrap();
            let uri = params.get("uri").and_then(|u| u.as_str()).unwrap().to_string();
            let codes = match params.get("diagnostics") {
                Some(ker::json::Json::Array(ds)) => ds.iter().map(|d| d.get("code").and_then(|c| c.as_str()).unwrap_or("").to_string()).collect(),
                _ => vec![],
            };
            out.push((uri, codes));
        }
    }
}

#[test]
fn std_modules_load_in_files_packages_tests_doctests_repl_and_lsp() {
    let t = TempDir::new("std");
    // Single file, both back ends.
    t.write("one.ker", STD_MAIN);
    assert_eq!(parity(&t.0, "one.ker"), STD_OUT);

    // A package whose binary and library modules import std modules, and
    // whose tests use them.
    t.write("stdpkg/ker.toml", "[package]\nname = \"stdpkg\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    let pkg_main = STD_MAIN.replace("use std::cli\n", "use std::cli\nuse stdpkg::util\n").replace("time::from_unix_ms(1796812200000)", "time::from_unix_ms(util::stamp())");
    t.write("stdpkg/src/main.ker", &format!("{pkg_main}\ntest \"std in a package test\" {{\n  let ok = csv::parse(\"a\\n\") == Ok([[\"a\"]])\n  assert ok\n}}\n"));
    t.write("stdpkg/src/util.ker", "use std::time\n\npub fn stamp() -> Int { time::days_from_civil(2026, 12, 9) * 86400000 + 37800000 }\n\ntest \"a library module uses std\" {\n  let ok = time::format_iso8601(time::from_unix_ms(stamp())) == \"2026-12-09T10:30:00.000Z\"\n  assert ok\n}\n");
    assert_eq!(parity(&t.0, "stdpkg"), STD_OUT);
    let tests = ker_in(&t.path("stdpkg"), &["test", "."]);
    assert_ok("ker test (package)", &tests);
    assert!(text(&tests.stdout).contains("2 passed"), "{}", text(&tests.stdout));

    // `ker test` on a single file and `ker doc --test` on Markdown.
    t.write("t.ker", "use std::regex\n\ntest \"regex in a file test\" {\n  let ok = match regex::compile(\"b+\") {\n    Ok(r) => regex::find(r, \"abbc\") == Some((1, 3)),\n    Err(_) => false,\n  }\n  assert ok\n}\n");
    assert_ok("ker test (file)", &ker_in(&t.0, &["test", "t.ker"]));
    t.write("guide.md", "# Guide\n\n```ker\nuse std::bigint\n\nfn main() ! Console {\n  println(bigint::to_string(bigint::from_int(7)))\n}\n```\n");
    let doc = ker_in(&t.0, &["doc", "--test", "guide.md"]);
    assert_ok("ker doc --test", &doc);
    assert!(text(&doc.stdout).contains("1 passed, 0 failed"), "{}", text(&doc.stdout));

    // The REPL.
    let mut repl = Command::new(KER).arg("repl").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    repl.stdin.take().unwrap().write_all(b"use std::bigint\nbigint::to_string(bigint::mul(bigint::from_int(4294967296), bigint::from_int(4294967296)))\n").unwrap();
    let r = repl.wait_with_output().unwrap();
    assert!(text(&r.stdout).contains("\"18446744073709551616\" : String"), "{}\n{}", text(&r.stdout), text(&r.stderr));

    // The language server: a module from std resolves; a missing item of it is reported.
    let diags = lsp_diagnostics(&[
        ("file:///good.ker", "use std::json\n\nfn main() ! Console {\n  println(show(json::parse(\"[1]\")))\n}\n"),
        ("file:///bad.ker", "use std::json\n\nfn main() ! Console {\n  println(json::no_such_function())\n}\n"),
    ]);
    let of = |uri: &str| diags.iter().rev().find(|(u, _)| u == uri).map(|(_, c)| c.clone()).unwrap_or_else(|| panic!("no diagnostics for {uri}: {diags:?}"));
    assert_eq!(of("file:///good.ker"), Vec::<String>::new());
    assert_eq!(of("file:///bad.ker"), vec!["E_UNBOUND".to_string()]);
}

// ---------------------------------------------------------------------------
// Net

const NET: &str = r#"fn main() ! {Console, Net} {
  match net::listen("127.0.0.1", 0) {
    Err(e) => println("listen failed"),
    Ok(l) => {
      let port = net::port(l)
      match net::connect("127.0.0.1", port) {
        Err(e) => println("connect failed"),
        Ok(c) => {
          match net::accept(l) {
            Err(e) => println("accept failed"),
            Ok(s) => {
              match net::write(c, "ping") {
                Ok(n) => println("wrote {n}"),
                Err(e) => println("write failed"),
              }
              match net::read(s, 64) {
                Ok(m) => println("server got {m}"),
                Err(e) => println("read failed"),
              }
              let _ = net::write(s, "pong")
              match net::read(c, 64) {
                Ok(m) => println("client got {m}"),
                Err(e) => println("read failed"),
              }
              net::close(s)
            },
          }
          net::close(c)
          match net::read(c, 4) {
            Ok(_) => println("read after close"),
            Err(e) => println("{e}"),
          }
        },
      }
      net::close_listener(l)
    },
  }
  match net::connect("example.com", 80) {
    Ok(_) => println("unexpected"),
    Err(e) => println("{e}"),
  }
  match net::listen("127.0.0.1", 70000) {
    Ok(_) => println("unexpected"),
    Err(e) => println("{e}"),
  }
}
"#;

const NETLIB: &str = "pub fn probe(host: String, port: Int) -> String ! {Net} {\n  match net::connect(host, port) {\n    Ok(c) => {\n      net::close(c)\n      \"connected\"\n    },\n    Err(e) => \"refused: {e}\",\n  }\n}\n";

const NET_APP: &str = "use netlib\n\nfn main() ! {Console, Net} {\n  match net::listen(\"127.0.0.1\", 0) {\n    Err(e) => println(\"listen failed\"),\n    Ok(l) => {\n      let port = net::port(l)\n      println(netlib::probe(\"127.0.0.1\", port))\n      println(netlib::probe(\"10.255.255.1\", port))\n      net::close_listener(l)\n    },\n  }\n}\n";

/// `app` → `dep` (whose `src/lib.ker` is `lib`), with no `ker.caps` yet.
fn two_package_workspace(t: &TempDir, dep: &str, lib: &str, app_main: &str) {
    t.write(&format!("{dep}/ker.toml"), &format!("[package]\nname = \"{dep}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n"));
    t.write(&format!("{dep}/src/lib.ker"), lib);
    t.write("app/ker.toml", &format!("[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n{dep} = {{ path = \"../{dep}\" }}\n"));
    t.write("app/src/main.ker", app_main);
}

/// The digest `ker check` reports for `dep` after pinning a wrong one;
/// writes the grant `body` at the right digest.
fn grant(t: &TempDir, dep: &str, body: &str) {
    t.write("app/ker.caps", &format!("[grant.{dep}]\ndigest = \"sha256:{}\"\n{body}", "0".repeat(64)));
    let o = ker_in(&t.path("app"), &["check", "."]);
    let e = text(&o.stderr) + &text(&o.stdout);
    let i = e.find("is now sha256:").unwrap_or_else(|| panic!("no digest hint:\n{e}"));
    let d: String = e[i + "is now ".len()..].chars().take(71).collect();
    t.write("app/ker.caps", &format!("[grant.{dep}]\ndigest = \"{d}\"\n{body}"));
}

#[test]
fn net_loopback_agrees_between_back_ends_and_ker_caps_scopes_hosts() {
    let t = TempDir::new("net");
    t.write("net.ker", NET);
    let out = parity(&t.0, "net.ker");
    assert!(out.starts_with("wrote 4\nserver got ping\nclient got pong\n"), "{out}");
    assert!(out.contains("E_NET_CLOSED"), "{out}");
    assert!(out.contains("E_NET_INVALID: `example.com` is not an IP literal or `localhost`"), "{out}");
    assert!(out.contains("E_NET_INVALID: port 70000 is out of range"), "{out}");

    // A dependency gets no `Net` without a grant...
    two_package_workspace(&t, "netlib", NETLIB, NET_APP);
    let app = t.path("app");
    let o = ker_in(&app, &["run", "."]);
    assert_eq!(code(&o), 1);
    assert!(text(&o.stderr).contains("E_CAPS_UNGRANTED"), "{}", text(&o.stderr));

    // ...reaches no host with a bare `Net` grant (deny by default)...
    grant(&t, "netlib", "caps = [\"Net\"]\n");
    let out = parity(&app, ".");
    assert_eq!(out.matches("E_NET_DENIED: ker.caps: dependency `netlib` may connect to no host").count(), 2, "{out}");
    assert!(!out.contains("connected"), "{out}");

    // ...and exactly its `net_hosts` with them.
    grant(&t, "netlib", "caps = [\"Net\"]\nnet_hosts = [\"127.0.0.1\"]\n");
    let out = parity(&app, ".");
    assert!(out.starts_with("connected\n"), "{out}");
    assert!(out.contains("may connect to only `127.0.0.1` (not `10.255.255.1`)"), "{out}");
}

// ---------------------------------------------------------------------------
// Processes

const PROCESS: &str = r#"use std::process

fn report(r: Result[process::ProcessOutput, process::ProcessError]) -> String {
  match r {
    Ok(o) => "status {o.status} out [{o.stdout}] err-empty {o.stderr == ""}",
    Err(e) => "error {e.code}: {e.message}",
  }
}

fn count(n: String) -> String ! {process::Process} {
  match process::run(process::args(process::command("seq"), ["1", n]), 10000) {
    Ok(o) => "status {o.status} lines {len(str::split(o.stdout, "\n"))}",
    Err(e) => "error {e.code}",
  }
}

fn main() ! {Console, process::Process} {
  println(report(process::run(process::with_stdin(process::command("cat"), "piped text"), 5000)))
  println(report(process::run(process::in_dir(process::command("pwd"), "/"), 5000)))
  println(report(process::run(process::env(process::clear_env(process::args(process::command("printenv"), ["K"])), "K", "V"), 5000)))
  println(report(process::run(process::command("false"), 5000)))
  println(report(process::run(process::command("/no/such/program"), 5000)))
  println(report(process::run(process::args(process::command("sleep"), ["5"]), 200)))
  println(report(process::run(process::args(process::command("/bin/sh"), ["-c", "id"]), 5000)))
  println(count("50000"))
  let mocked = handle count("3") {
    process::spawn(spec, t) => resume(Ok(process::ProcessOutput { status: 7, stdout: "abc", stderr: "" })),
  }
  println(mocked)
}
"#;

#[test]
fn processes_run_by_argv_on_both_back_ends_and_need_a_grant_in_dependencies() {
    let t = TempDir::new("proc");
    t.write("proc.ker", PROCESS);
    let out = parity(&t.0, "proc.ker");
    for want in [
        "status 0 out [piped text] err-empty true\n",
        "status 0 out [/\n] err-empty true\n",
        "status 0 out [V\n] err-empty true\n",
        "status 1 out [] err-empty true\n",
        "error E_PROCESS_SPAWN: cannot start `/no/such/program`",
        "error E_PROCESS_TIMEOUT",
        "error E_PROCESS_SHELL",
    ] {
        assert!(out.contains(want), "missing {want:?} in:\n{out}");
    }
    assert!(out.ends_with("status 0 lines 50001\nstatus 7 lines 1\n"), "{out}");

    two_package_workspace(&t, "runner", "use std::process\n\npub fn echo(s: String) -> String ! {process::Process} {\n  match process::run(process::args(process::command(\"echo\"), [s]), 5000) {\n    Ok(o) => o.stdout,\n    Err(e) => e.code,\n  }\n}\n", "use runner\nuse std::process\n\nfn main() ! {Console, process::Process} {\n  print(runner::echo(\"from a dependency\"))\n}\n");
    let o = ker_in(&t.path("app"), &["run", "."]);
    assert_eq!(code(&o), 1);
    assert!(text(&o.stderr).contains("E_CAPS_UNGRANTED"), "{}", text(&o.stderr));
    grant(&t, "runner", "caps = [\"Process\"]\n");
    assert_eq!(parity(&t.path("app"), "."), "from a dependency\n");
}

// ---------------------------------------------------------------------------
// Record / replay

const TRACED: &str = r#"use std::process

fn main() ! {Console, Stdin, Clock, Rand, ReadFS, WriteFS, process::Process} {
  let name = read_line()
  let t = now_ms()
  let r = rand_int(1, 1000000)
  match write_file("out.txt", "hello {name} {r}") {
    Ok(_) => println("wrote"),
    Err(_) => println("write failed"),
  }
  match read_file("input.txt") {
    Ok(s) => println("input {s}"),
    Err(_) => println("no input"),
  }
  match process::run(process::args(process::command("cat"), ["input.txt"]), 5000) {
    Ok(o) => println("cat {o.stdout}"),
    Err(e) => println("cat failed"),
  }
  eprintln("rolled {r} at {t}")
}
"#;

fn run_with_stdin(dir: &Path, args: &[&str], stdin: &str) -> Output {
    let mut c = Command::new(KER).args(args).current_dir(dir).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    c.stdin.take().unwrap().write_all(stdin.as_bytes()).unwrap();
    c.wait_with_output().unwrap()
}

#[test]
fn ker_run_records_and_replays_files_and_packages_strictly() {
    let t = TempDir::new("trace");
    t.write("traced.ker", TRACED);
    t.write("input.txt", "v1");
    let rec = run_with_stdin(&t.0, &["run", "--record", "t.ndjson", "traced.ker"], "ada\n");
    assert_ok("--record", &rec);
    let trace = std::fs::read_to_string(t.path("t.ndjson")).unwrap();
    for effect in ["Stdin", "Clock", "Rand", "WriteFS", "ReadFS", "Process", "Stdout", "Stderr"] {
        assert!(trace.contains(&format!("\"effect\":\"{effect}\"")), "{effect} is recorded:\n{trace}");
    }
    assert!(trace.lines().last().unwrap().contains("\"digest\":\"sha256:"), "{trace}");
    assert!(text(&rec.stdout).contains("input v1\ncat v1\n"), "{}", text(&rec.stdout));

    // The replay answers every effect from the trace: different stdin, a
    // changed input file and a fresh clock and RNG make no difference.
    t.write("input.txt", "v2");
    let rep = run_with_stdin(&t.0, &["run", "--replay", "t.ndjson", "traced.ker"], "bob\n");
    assert_ok("--replay", &rep);
    assert_eq!(text(&rep.stdout), text(&rec.stdout));
    assert_eq!(text(&rep.stderr), text(&rec.stderr));

    // An edited trace fails its digest.
    t.write("edited.ndjson", &trace.replace("ada", "eve"));
    let o = ker_in(&t.0, &["run", "--replay", "edited.ndjson", "traced.ker"]);
    assert_eq!(code(&o), 1);
    assert!(text(&o.stderr).contains("error[E_TRACE_DIGEST]"), "{}", text(&o.stderr));

    // A run that asks something else diverges; one that stops early leaves calls over.
    t.write("other.ker", &TRACED.replace("\"out.txt\"", "\"elsewhere.txt\""));
    let o = ker_in(&t.0, &["run", "--replay", "t.ndjson", "other.ker"]);
    assert_eq!(code(&o), 1);
    assert!(text(&o.stderr).contains("error[E_REPLAY_MISMATCH] at call #3"), "{}", text(&o.stderr));
    t.write("short.ker", "fn main() ! {Stdin} {\n  let _ = read_line()\n  ()\n}\n");
    let o = ker_in(&t.0, &["run", "--replay", "t.ndjson", "short.ker"]);
    assert_eq!(code(&o), 1);
    assert!(text(&o.stderr).contains("error[E_REPLAY_UNCONSUMED]"), "{}", text(&o.stderr));

    // Masked effects are passed to the live host and never recorded.
    let rec = run_with_stdin(&t.0, &["run", "--record", "m.ndjson", "--trace-mask", "Clock,Rand,Stderr", "traced.ker"], "ada\n");
    assert_ok("--record --trace-mask", &rec);
    let masked = std::fs::read_to_string(t.path("m.ndjson")).unwrap();
    assert!(masked.lines().next().unwrap().contains("\"masked\":[\"Stderr\",\"Clock\",\"Rand\"]"), "{masked}");
    for effect in ["Clock", "Rand", "Stderr"] {
        assert!(!masked.contains(&format!("\"effect\":\"{effect}\"")), "{effect} stays out of the trace:\n{masked}");
    }

    // Option misuse is a usage error.
    for args in [&["run", "--record", "a", "--replay", "b", "traced.ker"][..], &["run", "--record", "a", "--native", "traced.ker"], &["run", "--trace-mask", "Clock", "traced.ker"], &["run", "--record", "a", "--trace-mask", "Bogus", "traced.ker"]] {
        assert_eq!(code(&ker_in(&t.0, args)), 2, "{args:?}");
    }

    // Package mode, with a dependency's caps-scoped Net denial recorded and replayed.
    two_package_workspace(&t, "netlib", NETLIB, NET_APP);
    grant(&t, "netlib", "caps = [\"Net\"]\nnet_hosts = [\"127.0.0.1\"]\n");
    let app = t.path("app");
    let rec = ker_in(&app, &["run", "--record", "../p.ndjson", "."]);
    assert_ok("package --record", &rec);
    assert!(std::fs::read_to_string(t.path("p.ndjson")).unwrap().contains("\"effect\":\"Net\""));
    let rep = ker_in(&app, &["run", "--replay", "../p.ndjson", "."]);
    assert_ok("package --replay", &rep);
    assert_eq!(text(&rep.stdout), text(&rec.stdout));
    assert!(text(&rep.stdout).starts_with("connected\nrefused: "), "{}", text(&rep.stdout));
}

// ---------------------------------------------------------------------------
// Tools

#[test]
fn ker_mutate_json_speaks_protocol_2() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let o = ker_in(&root, &["mutate", "src/stdlib/ker/process.ker", "--json", "--min-kill", "80", "--timeout", "60"]);
    assert_ok("ker mutate --json", &o);
    let j = ker::json::Json::parse(&text(&o.stdout)).unwrap();
    assert_eq!(j.get("protocol").and_then(|v| v.as_i64()), Some(2), "{}", text(&o.stdout));
    assert_eq!(j.get("tool_version").and_then(|v| v.as_str()), Some("1.2.0"));
    match j.get("kill_rate") {
        Some(ker::json::Json::Float(f)) => assert!(*f >= 0.8, "{f}"),
        other => panic!("kill_rate: {other:?}"),
    }
}

#[test]
fn ker_audit_shows_a_dependencys_native_c_and_its_grant() {
    let t = TempDir::new("audit");
    t.write("c_math/ker.toml", "[package]\nname = \"c_math\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/fast_add.c\"]\n");
    t.write("c_math/src/lib.ker", "pub fn add(a: Int, b: Int) -> Int { a + b }\n");
    t.write("c_math/csrc/fast_add.c", "long ker_fast_add(long a, long b) { return a + b; }\n");
    t.write("app/ker.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\nc_math = { path = \"../c_math\" }\n");
    t.write("app/src/main.ker", "use c_math\n\nfn main() ! Console {\n  println(\"{c_math::add(2, 3)}\")\n}\n");
    let app = t.path("app");
    let o = ker_in(&app, &["audit", "."]);
    let out = text(&o.stdout);
    assert!(out.contains("native:") && out.contains("csrc/fast_add.c") && out.contains("NOT granted"), "{out}\n{}", text(&o.stderr));
    grant(&t, "c_math", "caps = [\"NativeFFI\"]\n");
    let out = text(&ker_in(&app, &["audit", "."]).stdout);
    assert!(out.contains("native:") && !out.contains("NOT granted"), "{out}");
    let j = ker::json::Json::parse(&text(&ker_in(&app, &["audit", "--json", "."]).stdout)).unwrap();
    assert!(j.to_pretty().contains("\"native_ffi_granted\": true"), "{}", j.to_pretty());
}
