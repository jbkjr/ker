//! Ker v0.2a Wave 3 exit gate: the reference evaluator runs every v0.2a
//! form through Core IR v2 (mutable locals, structured loops, places,
//! `finally`, scoped capabilities, Fable Twists B and C, sized scalars,
//! collections, format specs) with the semantics the spec fixes.

use ker::driver;
use ker::eval::{self, CaptureHost, EvalError};
use ker::lower;

// ---------------------------------------------------------------------------
// Helpers

fn program(src: &str) -> ker::core_ir::Program {
    let c = driver::check_str("oracle.ker", src);
    assert!(c.ok(), "expected no errors for:\n{}\n{}", src, c.render());
    lower::lower_program(&c).unwrap_or_else(|ds| panic!("lowering failed:\n{}", ds.iter().map(|d| d.render(&c.sources)).collect::<Vec<_>>().join("\n")))
}

/// Run `main`; its stdout, or the trap.
fn run(src: &str) -> Result<String, (EvalError, String)> {
    let p = program(src);
    let mut host = CaptureHost::default();
    match eval::run_main_with(&p, &mut host) {
        Ok(_) => Ok(host.stdout),
        Err(e) => Err((e, host.stdout)),
    }
}

fn out(src: &str) -> String {
    run(src).unwrap_or_else(|(e, so)| panic!("trap: {}\nstdout so far:\n{}", e, so))
}

fn trap(src: &str) -> (EvalError, String) {
    match run(src) {
        Ok(so) => panic!("expected a trap; stdout:\n{}", so),
        Err(x) => x,
    }
}

// ---------------------------------------------------------------------------
// Handlers: logged, evil, sandboxed FS

#[test]
fn logged_handler_wraps_and_forwards() {
    let src = r#"effect Log { log(msg: String) -> Unit }

fn logged(body: () -> a ! {Log, Console}) -> a ! Console {
  handle body() state n = 0 {
    log(m) => {
      n += 1
      println("[{n}] {m}")
      resume()
    }
  }
}

fn main() -> Unit ! Console {
  let r = logged(fn() { log("start"); log("work"); 40 + 2 })
  println("result {r}")
}
"#;
    assert_eq!(out(src), "[1] start\n[2] work\nresult 42\n");
}

#[test]
fn evil_handlers_abort_or_trap_on_a_second_resume() {
    // Never resuming aborts the rest of the body.
    let abort = r#"effect Ask { ask() -> Int }
fn main() -> Unit ! Console {
  let r = handle { println("before"); let x = ask(); println("after"); x } { ask() => 99 }
  println(show(r))
}
"#;
    assert_eq!(out(abort), "before\n99\n");
    // Resuming a one-shot continuation twice traps.
    let twice = "effect Ask { ask() -> Int }\nfn main() -> Unit ! Console {\n  let r = handle ask() + 1 { ask() => resume(1) + resume(2) }\n  println(show(r))\n}\n";
    let (e, _) = trap(twice);
    assert_eq!(e.code, "E_ONESHOT_VIOLATED");
    assert_eq!(e.exit_code(), 3);
}

#[test]
fn aliased_double_resume_traps() {
    let src = "effect Ask { ask() -> Int }\nfn main() -> Unit ! Console {\n  let r = handle ask() + 1 { ask() => { let k = resume; let j = k; k(1) + j(2) } }\n  println(show(r))\n}\n";
    let (e, _) = trap(src);
    assert_eq!(e.code, "E_ONESHOT_VIOLATED");
    // A `multi` operation may.
    let multi = "effect Pick { multi pick() -> Int }\nfn main() -> Unit ! Console {\n  let r = handle [pick()] { return(x) => x, pick() => { let k = resume; k(1) ++ k(2) } }\n  println(show(r))\n}\n";
    assert_eq!(out(multi), "[1, 2]\n");
}

const SANDBOX: &str = r#"fn fake_reads(body: () -> a ! {ReadFS | e}) -> a ! e {
  handle body() {
    read_file(p) => resume("<" ++ p ++ ">"),
  }
}

fn logged_writes(body: () -> a ! {WriteFS | e}) -> (a, Array[String]) ! e {
  handle body() state log = [] {
    return(x) => (x, log),
    write_file(p, c) => {
      log = log ++ [p ++ "=" ++ c]
      resume()
    }
  }
}
"#;

#[test]
fn sandboxed_fs_with_one_handler() {
    let src = format!("{}fn main() -> Unit ! Console {{\n  println(fake_reads(fn() {{ read_file(\"a\") ++ read_file(\"b\") }}))\n}}\n", SANDBOX);
    assert_eq!(out(&src), "<a><b>\n");
}

#[test]
fn sandboxed_fs_with_two_handlers() {
    let src = format!(
        "{}fn main() -> Unit ! Console {{\n  let r = logged_writes(fn() {{\n    fake_reads(fn() {{\n      write_file(\"out\", read_file(\"in\"))\n      write_file(\"n\", \"2\")\n      7\n    }})\n  }})\n  println(show(r))\n}}\n",
        SANDBOX
    );
    assert_eq!(out(&src), "(7, [\"out=<in>\", \"n=2\"])\n");
}

#[test]
fn mask_evidence_skips_the_local_handler() {
    // `body`'s row is `logged`'s own `{Console | e}`: its `Stdout` is the
    // caller's, so the call is masked past the local `Stdout` handler
    // (skip-depth 1) and "hi" is not logged. Only `show`'s line follows.
    let src = r#"fn logged(body: () -> a ! {Console | e}) -> a ! {Console | e} {
  handle body() {
    println(s) => {
      println("log: " ++ s)
      resume(())
    },
    print(s) => resume(()),
  }
}

fn main() -> Unit ! Console {
  let r = logged(fn() { println("hi"); 1 })
  println(show(r))
}
"#;
    assert_eq!(out(src), "hi\n1\n");
}

// ---------------------------------------------------------------------------
// Mutable locals, loops, places

#[test]
fn for_iterates_a_snapshot() {
    let src = "fn main() -> Unit ! Console {\n  var xs = [1, 2, 3]\n  for x in xs { xs = xs ++ [x * 10] }\n  println(show(xs))\n}\n";
    assert_eq!(out(src), "[1, 2, 3, 10, 20, 30]\n");
}

#[test]
fn a_100k_iteration_while_runs_in_constant_stack() {
    let src = "fn main() -> Unit ! Console {\n  var i = 0\n  var acc = 0\n  while i < 100000 {\n    i += 1\n    if i % 3 == 0 { continue }\n    acc += 1\n  }\n  println(show((i, acc)))\n}\n";
    assert_eq!(out(src), "(100000, 66667)\n");
}

#[test]
fn for_over_every_collection_kind() {
    let src = r#"fn main() -> Unit ! Console {
  var s = 0
  for i in range(0, 5) { s += i }
  for (k, v) in ["b": 2, "a": 1] { s += v }
  for x in [10, 20] { s += x }
  for (a, b) in [(1, 2), (3, 4)] { s += a * b }
  println(show(s))
}
"#;
    assert_eq!(out(src), "57\n");
}

#[test]
fn break_continue_and_early_return() {
    let src = r#"fn find(xs: Array[Int], t: Int) -> Int {
  var i = 0
  for x in xs {
    if x == t { return i }
    i += 1
  }
  -1
}

fn main() -> Unit ! Console {
  var n = 0
  while true {
    n += 1
    if n > 4 { break }
  }
  println(show((find([5, 6, 7], 7), find([5], 9), n)))
}
"#;
    assert_eq!(out(src), "(2, -1, 5)\n");
}

#[test]
fn var_has_value_semantics_under_multi_shot_resumption() {
    // Each resumption runs on its own copy of the continuation's locals.
    let src = r#"effect Pick { multi pick() -> Int }
fn main() -> Unit ! Console {
  let r = handle {
    var x = 10
    let p = pick()
    x += p
    [x]
  } {
    return(v) => v,
    pick() => resume(1) ++ resume(2),
  }
  println(show(r))
}
"#;
    assert_eq!(out(src), "[11, 12]\n");
    // Copy-on-write: an alias keeps the old value.
    let alias = "fn main() -> Unit ! Console {\n  var xs = [1, 2, 3]\n  let ys = xs\n  xs[1] = 20\n  println(show((xs, ys)))\n}\n";
    assert_eq!(out(alias), "([1, 20, 3], [1, 2, 3])\n");
}

#[test]
fn place_assignments() {
    let src = r#"struct Pos { x: Int, y: Int }
struct Item { name: String, pos: Pos }
struct Config { host: String, port: Int }

fn main() -> Unit ! Console {
  var grid = [[0, 0], [0, 0]]
  grid[1][0] = 7
  grid[0][1] += 3
  var q = [Item { name: "a", pos: Pos { x: 1, y: 2 } }]
  q[0].pos.x += 10
  var cfg = Config { host: "localhost", port: 80 }
  cfg.port = 8080
  var d: Dict[String, Int] = [:]
  d["k"] = 1
  d["k"] += 1
  println(show((grid, q[0].pos.x, cfg.port, d["k"])))
}
"#;
    assert_eq!(out(src), "([[0, 3], [7, 0]], 11, 8080, 2)\n");
}

#[test]
fn a_missing_dict_key_traps() {
    let (e, _) = trap("fn main() -> Unit ! Console {\n  let d: Dict[String, Int] = [\"a\": 1]\n  println(show(d[\"b\"]))\n}\n");
    assert_eq!(e.exit_code(), 3);
}

// ---------------------------------------------------------------------------
// Fable Twist B: `with` crossings

#[test]
fn twist_b_var_crosses_a_with_continuation() {
    let src = r#"fn twice(body: () -> Unit ! e) -> Unit ! e {
  body()
  body()
}

fn main() -> Unit ! Console {
  var n = 0
  with twice()
  n += 1
  println("n={n}")
}
"#;
    assert_eq!(out(src), "n=1\nn=2\n");
}

#[test]
fn twist_b_break_and_return_leave_a_with_continuation() {
    let src = r#"effect Log { log(msg: String) -> Unit }

fn logged(body: () -> a ! {Log, Console}) -> a ! Console {
  handle body() {
    log(m) => {
      println("[log] {m}")
      resume()
    }
  }
}

fn first_big(xs: Array[Int]) -> Int ! Console {
  var count = 0
  for x in xs {
    with logged()
    count += 1
    log("saw {x}")
    if x > 10 { return x }
    if x < 0 { break }
  }
  println("count={count}")
  -1
}

fn main() -> Unit ! Console {
  println("r={first_big([1, 20, 3])}")
  println("r={first_big([1, -1, 3])}")
}
"#;
    assert_eq!(out(src), "[log] saw 1\n[log] saw 20\nr=20\n[log] saw 1\n[log] saw -1\ncount=2\nr=-1\n");
}

// ---------------------------------------------------------------------------
// Typed errors: `?` and Fable Twist C

#[test]
fn twist_c_converts_at_the_declared_boundary() {
    let src = r#"fn parse(s: String) -> Result[Int, IoError] {
  if s == "bad" { Err(IoError("cannot parse")) } else { Ok(1) }
}

fn load(s: String) -> Int ! {Throw[Error]} {
  let n = parse(s)?
  if s == "big" { throw("too big") }
  n + 1
}

fn safe(s: String) -> String {
  handle load(s) {
    return(x) => "ok {x}",
    throw(e) => match e { Error(m) => "err {m}" },
  }
}

fn main() -> Unit ! Console {
  println(safe("good"))
  println(safe("bad"))
  println(safe("big"))
}
"#;
    assert_eq!(out(src), "ok 2\nerr I/O error: cannot parse\nerr too big\n");
}

#[test]
fn unhandled_throw_exits_1_and_a_trap_exits_3() {
    // The checker refuses an unhandled `Throw` in `main`, so run a function
    // that throws as the entry directly.
    let mut p = program("fn boom() -> Int ! {Throw[Error]} { throw(Error(\"boom\")) }\nfn main() -> Int { handle boom() { throw(e) => 0 } }\n");
    let boom = p.functions.iter().find(|f| f.name == "boom").map(|f| f.id).expect("boom");
    p.entry = Some(boom);
    let mut host = CaptureHost::default();
    let e = eval::run_main_with(&p, &mut host).expect_err("unhandled throw");
    assert_eq!(e.code, "E_UNHANDLED_THROW");
    assert!(e.is_unhandled_throw);
    assert_eq!(e.exit_code(), 1);
    let (e, _) = trap("fn main() -> Unit ! Console {\n  let xs = [1]\n  println(show(xs[5]))\n}\n");
    assert_eq!(e.exit_code(), 3);
}

// ---------------------------------------------------------------------------
// `finally`

const FINALLY: &str = r#"effect Ask { ask() -> Int }

fn fin0() -> Int ! Console {
  handle 5 { ask() => resume(1), finally => println("fin0") }
}

fn fin1() -> Int ! Console {
  handle ask() + 1 { ask() => resume(1), finally => println("fin1") }
}

fn fin2() -> Int ! Console {
  handle ask() + ask() { ask() => resume(10), finally => println("fin2") }
}

fn fin_abort() -> Int ! Console {
  handle ask() + 1 { ask() => 99, finally => println("fin_abort") }
}
"#;

#[test]
fn finally_runs_once_for_0_1_and_2_resumes_and_on_abort() {
    let src = format!("{}fn main() -> Unit ! Console {{\n  println(show((fin0(), fin1(), fin2(), fin_abort())))\n}}\n", FINALLY);
    assert_eq!(out(&src), "fin0\nfin1\nfin2\nfin_abort\n(5, 2, 20, 99)\n");
}

#[test]
fn finally_runs_before_the_return_clause_and_sees_the_state() {
    let src = "effect Tick { tick() -> Unit }\nfn main() -> Unit ! Console {\n  let r = handle { tick(); tick() } state n = 0 {\n    return(u) => { println(\"return\"); n },\n    tick() => { n += 1; resume() }\n    finally => println(\"finally n={n}\"),\n  }\n  println(show(r))\n}\n";
    assert_eq!(out(src), "finally n=2\nreturn\n2\n");
}

#[test]
fn finally_runs_lifo_when_a_trap_unwinds_even_if_a_finally_traps() {
    let src = r#"effect Ask { ask() -> Int }
fn main() -> Unit ! Console {
  let _ = handle {
    handle ask() { ask() => resume(1), finally => { println("inner fin"); let xs = [1]; println(show(xs[3])) } }
  } { ask() => resume(2), finally => println("outer fin") }
  println("unreachable")
}
"#;
    let (e, so) = trap(src);
    assert_eq!(so, "inner fin\nouter fin\n");
    assert_eq!(e.exit_code(), 3);
}

// ---------------------------------------------------------------------------
// Scoped capabilities

#[test]
fn two_instances_of_a_cap_effect_stay_apart() {
    let src = r#"cap effect Cell { get() -> Int }
fn main() -> Unit ! Console {
  let r = handle {
    handle {
      (a.get(), b.get(), a.get())
    } as b { get() => resume(2) }
  } as a { get() => resume(1) }
  println(show(r))
}
"#;
    assert_eq!(out(src), "(1, 2, 1)\n");
}

#[test]
fn directory_capabilities_are_confined() {
    let dir = std::env::temp_dir().join(format!("ker-oracle-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let d = dir.to_string_lossy().replace('\\', "/");
    let src = format!(
        "fn main() -> Unit ! {{Console, FS}} {{\n  fs::open_write_dir(\"{d}\", fn(dir) {{ dir.write_at(\"a.txt\", \"hi\") }})\n  println(show(fs::open_read_dir(\"{d}\", fn(dir) {{ (dir.read_at(\"a.txt\"), dir.list_at(\".\")) }})))\n  println(fs::open_read_dir(\"{d}\", fn(dir) {{ dir.read_at(\"../escape.txt\") }}))\n}}\n"
    );
    let (e, so) = trap(&src);
    assert_eq!(so, "(\"hi\", [\"a.txt\"])\n");
    assert_eq!(e.code, "E_IO", "{}", e);
    let _ = std::fs::remove_file(dir.join("a.txt"));
    let _ = std::fs::remove_dir(&dir);
}

// ---------------------------------------------------------------------------
// Collections, strings, scalars

#[test]
fn dict_float_keys_use_total_order_while_eq_is_ieee() {
    let src = r#"fn main() -> Unit ! Console {
  let nan = 0.0 / 0.0
  var d: Dict[Float, String] = [:]
  d[nan] = "a"
  d[nan] = "b"
  d[0.0] = "z"
  d[-0.0] = "nz"
  d[1.5] = "x"
  println(show((d, len(dict::entries(d)))))
  println(show((nan == nan, 0.0 == -0.0, nan < 1.0)))
  let s: SortedDict[Float, Int] = [2.0: 1, nan: 2, -1.0: 3]
  println(show(s))
}
"#;
    assert_eq!(out(src), "([NaN: \"b\", 0.0: \"nz\", 1.5: \"x\"], 3)\n(false, true, false)\n[-1.0: 3, 2.0: 1, NaN: 2]\n");
}

#[test]
fn dict_and_set_equality_ignore_insertion_order() {
    let src = "fn main() -> Unit ! Console {\n  let a: Dict[String, Int] = [\"x\": 1, \"y\": 2]\n  let b: Dict[String, Int] = [\"y\": 2, \"x\": 1]\n  println(show((a == b, a[\"y\"])))\n}\n";
    assert_eq!(out(src), "(true, 2)\n");
}

#[test]
fn format_specs_raw_strings_and_escaped_braces() {
    let src = r##"fn main() -> Unit ! Console {
  let pi = 3.14159
  let n = 42
  println("[{pi:.2f}] [{n:>6}] [{n:<6}] [{n:06}] [{n:x}] [{n:+}] [{"ab":^6}]")
  println(r"raw {not interp} \n stays")
  println(r#"quote " inside"#)
  println("{{literal}} braces")
}
"##;
    assert_eq!(out(src), "[3.14] [    42] [42    ] [000042] [2a] [+42] [  ab  ]\nraw {not interp} \\n stays\nquote \" inside\n{literal} braces\n");
}

#[test]
fn utf8_string_lengths() {
    let src = "fn main() -> Unit ! Console {\n  let s = \"h\u{e9}llo\"\n  println(show((str::len(s), str::char_len(s), str::chars(s))))\n}\n";
    assert_eq!(out(src), "(6, 5, [\"h\", \"\u{e9}\", \"l\", \"l\", \"o\"])\n");
}

#[test]
fn sized_scalars_run_at_their_width() {
    let src = "fn main() -> Unit ! Console {\n  let x: U32 = 7\n  let y: U8 = 250\n  let z: F32 = 1.5\n  println(show((x + 1, wrapping_add(y, 10), saturating_add(y, 10), checked_add(y, 10), z * 2.0)))\n  let w: I8 = 100\n  println(show(w + 100))\n}\n";
    let (e, so) = trap(src);
    assert_eq!(so, "(8, 4, 255, None, 3.0)\n");
    assert_eq!(e.code, "E_TRAP_OVERFLOW");
}

#[test]
fn struct_literals_updates_dot_calls_and_default_methods() {
    let src = r#"struct P { x: Int, y: Int }

trait Describe[a] {
  fn name(x: a) -> String
  fn describe(x: a) -> String { "<" ++ name(x) ++ ">" }
}

impl Describe[P] { fn name(p) { "P" } }

fn main() -> Unit ! Console {
  let p = P { y: 2, x: 1 }
  let q = P { ..p, x: 9 }
  println(show((p, q.x, [1, 2, 3].len(), p.describe())))
}
"#;
    assert_eq!(out(src), "(P { x: 1, y: 2 }, 9, 3, \"<P>\")\n");
}

#[test]
fn pipe_placeholder_destructuring_params_and_floor_mod() {
    let src = "fn sub(a: Int, b: Int) -> Int { a - b }\nfn main() -> Unit ! Console {\n  let f = fn((a, b)) { a * b }\n  println(show((10 |> sub(3, _), f((3, 4)), -7 % 3, 7 % -3)))\n}\n";
    assert_eq!(out(src), "(-7, 12, 2, -2)\n");
}

#[test]
fn debug_trace_prints_to_stderr_and_returns_its_value() {
    let p = program("fn main() -> Unit ! Console { println(show(debug_trace(\"x\", 41) + 1)) }\n");
    let mut host = CaptureHost::default();
    eval::run_main_with(&p, &mut host).unwrap();
    assert_eq!(host.stdout, "42\n");
}

#[test]
fn the_core_ir_is_version_2_and_verifies() {
    let p = program("fn main() -> Int { var x = 0; while x < 3 { x += 1 }; x }\n");
    assert!(ker::core_ir::verify(&p).is_ok());
    assert_eq!(ker::core_ir::IR_VERSION, 2);
}

// ---------------------------------------------------------------------------
// REPL

fn repl_session(lines: &[&str]) -> String {
    let input = format!("{}\n", lines.join("\n"));
    let mut out = Vec::new();
    let code = ker::repl::run_session(&mut input.as_bytes(), &mut out, ker::repl::SessionOptions { real_io: false, prompts: false, banner: false });
    assert_eq!(code, 0);
    String::from_utf8(out).unwrap()
}

#[test]
fn repl_runs_v02a_declarations_and_statements() {
    let o = repl_session(&[
        "struct P { x: Int, y: Int }",
        "P { x: 1, y: 2 }.x",
        "var s = 0; for i in range(0, 4) { s += i }; s",
        "var w = 0; while w < 3 { w += 1 }; w",
        "let d: Dict[String, Int] = [\"b\": 2, \"a\": 1]",
        "d[\"a\"]",
        "let sd: SortedDict[Int, String] = [2: \"b\", 1: \"a\"]",
        "total fn sq(x: Int) -> Int { x * x }",
        "sq(4) > 10 and not false or false",
    ]);
    assert_eq!(
        o,
        "defined struct P\n1 : Int\n6 : Int\n3 : Int\nd : Dict[String, Int] = [\"b\": 2, \"a\": 1]\n1 : Int\nsd : SortedDict[Int, String] = [1: \"a\", 2: \"b\"]\ndefined fn sq(x: Int) -> Int\ntrue : Bool\n"
    );
}

#[test]
fn repl_session_vars_handlers_and_effects_command() {
    let o = repl_session(&[
        "var n = 1",
        "n += 4",
        "n * 2",
        "effect Ask { ask() -> Int }",
        "cap effect Cell { get() -> Int }",
        "handle ask() + n { ask() => resume(10) }",
        "handle h.get() as h { get() => resume(7) }",
        "fn twice(body: () -> Unit ! e) -> Unit ! e { body(); body() }",
        "var k = 0; with twice(); k += 1; println(show(k))",
        ":effects println(\"x\")",
        ":e n + 1",
        ":effects",
    ]);
    assert_eq!(
        o,
        "n : Int = 1\nn : Int = 5\n10 : Int\ndefined effect Ask\ndefined effect Cell\n15 : Int\n7 : Int\ndefined fn twice(body: () -> Unit ! e) -> Unit ! e\n1\n2\nprintln(\"x\") ! {Stdout}\nn + 1 is pure (no effects)\nprovided by the runtime: Console (Stdout, Stderr, Stdin), FS (ReadFS, WriteFS), Clock, Rand, RuntimeStats\neffect Ask { ask }\ncap effect Cell { get }\n"
    );
}

// ---------------------------------------------------------------------------
// Examples

#[test]
fn the_v02a_showcase_example_runs() {
    let src = std::fs::read_to_string("examples/09_v02a_showcase.ker").unwrap();
    assert_eq!(
        out(&src),
        "simulating 2 robots:\n  [1] bob is out of fuel\n  [2] 3 moves in total\n  (2 log lines)\nada   at (2, 0) fuel  1\nbob   at (1, 0) fuel  0\nstock [\"bolts\": 10, \"nuts\": 7, \"gears\": 1]\nby count [1: \"gears\", 7: \"nuts\", 10: \"bolts\"]\nnuts per bolt: 0.700, first > 5 at index 1\nerror: I/O error: empty fuel field\n"
    );
}

// ---------------------------------------------------------------------------
// Hand-written core traits nested in containers

#[test]
fn nested_custom_eq_ord_show_are_called_inside_containers() {
    let src = r#"type Money = Money(Int, String)
impl Eq[Money] { fn eq(x, y) { let Money(a, _) = x; let Money(b, _) = y; a == b } }
impl Ord[Money] { fn cmp(x, y) { let Money(a, _) = x; let Money(b, _) = y; cmp(b, a) } }
impl Show[Money] { fn show(m) { let Money(a, c) = m; show(a) ++ " " ++ c } }

struct Wallet { owner: String, cash: Array[Money] }

fn main() -> Unit ! Console {
  let w = Wallet { owner: "ada", cash: [Money(5, "USD"), Money(2, "EUR")] }
  println(show(w))
  println("{(Money(1, "x"), [Money(2, "y")])}")
  println(show(([Money(1, "a")] == [Money(1, "b")], Some(Money(1, "a")) != Some(Money(2, "a")))))
  println(show(([Money(1, "a")] < [Money(2, "a")], (Money(3, "a"), 0) > (Money(3, "b"), 1))))
}
"#;
    assert_eq!(out(src), "Wallet { owner: \"ada\", cash: [5 USD, 2 EUR] }\n(1 x, [2 y])\n(true, true)\n(false, false)\n");
    // The native back end leaves these to the evaluator.
    let p = program(src);
    let e = ker::native::compile_to_c(&p, &Default::default()).expect_err("evaluator only");
    assert_eq!(e.code, "E_NATIVE_UNSUPPORTED");
}

#[test]
fn dup_evidence_keeps_both_occurrences_at_the_one_handler() {
    // `logged` instantiated at `e = {Stdout | ..}` repeats `Stdout`: the
    // call is `Dup`ed, and both lines reach the single capturing handler.
    let src = r#"fn logged(body: () -> a ! e) -> a ! {Stdout | e} {
  println("start")
  body()
}

fn capture(body: () -> a ! {Stdout | e}) -> Array[String] ! e {
  handle body() state lines = [] {
    return(x) => lines,
    println(s) => {
      lines = lines ++ [s]
      resume(())
    },
    print(s) => resume(()),
  }
}

fn main() -> Unit ! Console {
  let lines = capture(fn() { logged(fn() { println("hi"); 1 }) })
  println(show(lines))
}
"#;
    assert_eq!(out(src), "[\"start\", \"hi\"]\n");
}
