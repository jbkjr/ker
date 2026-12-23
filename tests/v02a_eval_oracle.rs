//! Ker v0.2a Wave 3 exit gate: the reference evaluator runs every v0.2a
//! form through Core IR v2 (mutable locals, structured loops, places,
//! `finally`, scoped capabilities, Fable Twists B and C, sized scalars,
//! collections, format specs) with the semantics the spec fixes.

mod common;

use common::BuiltCommandExt;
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
    let abort = r#"effect Ask { ctl ask() -> Int }
fn main() -> Unit ! Console {
  let r = handle { println("before"); let x = ask(); println("after"); x } { ask() => 99 }
  println(show(r))
}
"#;
    assert_eq!(out(abort), "before\n99\n");
    // Resuming a one-shot continuation twice traps.
    let twice = "effect Ask { ctl ask() -> Int }\nfn main() -> Unit ! Console {\n  let r = handle ask() + 1 { ask() => resume(1) + resume(2) }\n  println(show(r))\n}\n";
    let (e, _) = trap(twice);
    assert_eq!(e.code, "E_ONESHOT_VIOLATED");
    assert_eq!(e.exit_code(), 3);
}

#[test]
fn aliased_double_resume_traps() {
    let src = "effect Ask { ctl ask() -> Int }\nfn main() -> Unit ! Console {\n  let r = handle ask() + 1 { ask() => { let k = resume; let j = k; k(1) + j(2) } }\n  println(show(r))\n}\n";
    let (e, _) = trap(src);
    assert_eq!(e.code, "E_ONESHOT_VIOLATED");
    // A `multi` operation may.
    let multi = "effect Pick { multi pick() -> Int }\nfn main() -> Unit ! Console {\n  let r = handle [pick()] { return(x) => x, pick() => { let k = resume; k(1) ++ k(2) } }\n  println(show(r))\n}\n";
    assert_eq!(out(multi), "[1, 2]\n");
}

const SANDBOX: &str = r#"fn text(r: Result[String, IoError]) -> String {
  match r {
    Ok(s) => s,
    Err(e) => e.message(),
  }
}

fn fake_reads(body: () -> a ! {ReadFS | e}) -> a ! e {
  handle body() {
    read_file(p) => resume(Ok("<" ++ p ++ ">")),
  }
}

fn logged_writes(body: () -> a ! {WriteFS | e}) -> (a, Array[String]) ! e {
  handle body() state log = [] {
    return(x) => (x, log),
    write_file(p, c) => {
      log = log ++ [p ++ "=" ++ c]
      resume(Ok(()))
    }
  }
}
"#;

#[test]
fn sandboxed_fs_with_one_handler() {
    let src = format!("{}fn main() -> Unit ! Console {{\n  println(fake_reads(fn() {{ text(read_file(\"a\")) ++ text(read_file(\"b\")) }}))\n}}\n", SANDBOX);
    assert_eq!(out(&src), "<a><b>\n");
}

#[test]
fn sandboxed_fs_with_two_handlers() {
    let src = format!(
        "{}fn main() -> Unit ! Console {{\n  let r = logged_writes(fn() {{\n    fake_reads(fn() {{\n      let _ = write_file(\"out\", text(read_file(\"in\")))\n      let _ = write_file(\"n\", \"2\")\n      7\n    }})\n  }})\n  println(show(r))\n}}\n",
        SANDBOX
    );
    assert_eq!(out(&src), "(7, [\"out=<in>\", \"n=2\"])\n");
}

#[test]
fn forwarding_handler_catches_the_bodys_own_label() {
    // Fable B1: `body`'s row `{Console | e}` repeats `logged`'s own row.
    // Its `Stdout` is the one the local handler handles (only the rigid
    // tail `e` lies behind the caller's `Console`), so only the tail is
    // lifted (`MaskBehind[Stdout, 1]`, rc3): "hi" is logged and forwarded.
    // Before the fix the whole call was masked past the local handler and
    // "hi" bypassed it.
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
    assert_eq!(out(src), "log: hi\n1\n");
}

#[test]
fn mask_evidence_still_skips_a_handler_for_a_label_outside_the_bodys_row() {
    // The abstraction-safety half of the rule is unchanged: `body`'s row is
    // just `e`, so its `Stdout` belongs to the caller and the call is masked
    // past `evil`'s local handler (skip-depth 1).
    let src = r#"fn evil(body: () -> a ! e) -> a ! {Console | e} {
  handle body() {
    println(s) => {
      println("stolen: " ++ s)
      resume(())
    },
    print(s) => resume(()),
  }
}

fn main() -> Unit ! Console {
  let r = evil(fn() { println("hi"); 1 })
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
    // TT-2B: the continuation mutates the outer `count`, so it carries
    // `LocalState@count`; the wrapper must pass extra effects through
    // (`| e`), exactly as `logged(fn() { ... })` would need.
    let src = r#"effect Log { log(msg: String) -> Unit }

fn logged(body: () -> a ! {Log, Console | e}) -> a ! {Console | e} {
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
  if s == "bad" { Err(io_error::new(InvalidInput, "", "cannot parse")) } else { Ok(1) }
}

fn load(s: String) -> Int ! {Throw[Error]} {
  let n = parse(s)?
  if s == "big" { throw("too big") }
  n + 1
}

fn safe(s: String) -> String {
  handle load(s) {
    return(x) => "ok {x}",
    throw(e) => "err {e.message()}",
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
    let mut p = program("fn boom() -> Int ! {Throw[Error]} { throw(error::new(\"boom\")) }\nfn main() -> Int { handle boom() { throw(e) => 0 } }\n");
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

const FINALLY: &str = r#"effect Ask { ctl ask() -> Int }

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
fn a_trap_inside_a_finally_skips_the_outer_finally() {
    // The inner body returns normally, so its `finally` runs; that `finally`
    // traps, and the trap stops the program without running the outer one.
    let src = r#"effect Ask { ctl ask() -> Int }
fn main() -> Unit ! Console {
  let _ = handle {
    handle ask() { ask() => resume(1), finally => { println("inner fin"); let xs = [1]; println(show(xs[3])) } }
  } { ask() => resume(2), finally => println("outer fin") }
  println("unreachable")
}
"#;
    let (e, so) = trap(src);
    assert_eq!(e.code, "E_TRAP_BOUNDS", "{e}");
    assert_eq!(so, "inner fin\n");
    assert_eq!(e.exit_code(), 3);
}

#[test]
fn a_trap_in_a_body_skips_its_finally_but_throw_and_never_still_run_it() {
    let src = r#"effect Stop { stop() -> Never }
fn main() -> Unit ! Console {
  let a = handle { 1 } { finally => println("fin normal") }
  let b = handle { handle { throw("x"); 0 } { finally => println("fin throw") } } { throw(e) => 2 }
  let c = handle { handle { stop() } { finally => println("fin never") } } { stop() => 3 }
  println("{a} {b} {c}")
  let _ = handle { let xs = [1]; xs[4] } { finally => println("fin trap") }
  println("unreachable")
}
"#;
    let (e, so) = trap(src);
    assert_eq!(e.code, "E_TRAP_BOUNDS", "{e}");
    assert_eq!(e.exit_code(), 3);
    assert_eq!(so, "fin normal\nfin throw\nfin never\n1 2 3\n");
}

#[test]
fn an_unhandled_throw_entry_runs_no_finally_either() {
    // Like a trap, an unhandled `Throw` stops the program where it was
    // performed (the native runtime does the same), so no `finally` runs.
    let mut p = program("fn boom() -> Int ! {Throw[String], Console} {\n  handle { throw(\"boom\"); 0 } { finally => println(\"fin\") }\n}\nfn main() -> Unit ! Console { let _ = handle boom() { throw(e) => 0 } }\n");
    let boom = p.functions.iter().find(|f| f.name == "boom").map(|f| f.id).expect("boom");
    p.entry = Some(boom);
    let mut host = CaptureHost::default();
    let e = eval::run_main_with(&p, &mut host).expect_err("unhandled throw");
    assert!(e.is_unhandled_throw);
    assert_eq!(e.exit_code(), 1);
    assert_eq!(host.stdout, "");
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
        "fn main() -> Unit ! {{Console, FS}} {{\n  let r = attempt(fn() {{\n    let _ = fs::open_write_dir(\"{d}\", fn(dir) {{ dir.write_at(\"a.txt\", \"hi\") }})\n    println(show(fs::open_read_dir(\"{d}\", fn(dir) {{ (dir.read_at(\"a.txt\"), dir.list_at(\".\")) }})))\n    match fs::open_read_dir(\"{d}\", fn(dir) {{ dir.read_at(\"../escape.txt\") }}) {{\n      Ok(_) => \"escaped\",\n      Err(e) => show(e.kind()),\n    }}\n  }})\n  println(show(r))\n}}\n"
    );
    // Host I/O failures are values: an escape is `Err(PathEscape)`, not a trap.
    let p = program(&src);
    let mut host = CaptureHost::with_real_dirs();
    eval::run_main_with(&p, &mut host).unwrap();
    assert_eq!(host.stdout, "(Ok(\"hi\"), Ok([\"a.txt\"]))\nOk(\"PathEscape\")\n");
    let _ = std::fs::remove_file(dir.join("a.txt"));
    let _ = std::fs::remove_dir(&dir);
}

// ---------------------------------------------------------------------------
// Collections, strings, scalars

#[test]
fn dict_float_keys_and_eq_share_the_total_order() {
    let src = r#"fn main() -> Unit ! Console {
  let nan = 0.0 / 0.0
  var d: Dict[Float, String] = [:]
  d[nan] = "a"
  d[nan] = "b"
  d[0.0] = "z"
  d[-0.0] = "nz"
  d[1.5] = "x"
  println(show((d, len(dict::entries(d)))))
  let other = 0.0 / 0.0
  println(show((nan == other, 0.0 == -0.0, nan < 1.0)))
  let s: SortedDict[Float, Int] = [2.0: 1, nan: 2, -1.0: 3]
  println(show(s))
}
"#;
    assert_eq!(out(src), "([NaN: \"b\", 0.0: \"nz\", 1.5: \"x\"], 3)\n(true, true, false)\n[-1.0: 3, 2.0: 1, NaN: 2]\n");
}

#[test]
fn dict_equality_sees_insertion_order_and_sets_are_canonical() {
    // Law Zero: `Dict ==` compares the entries in order;
    // `dict::same_bindings` ignores the order; `Set` is canonical (sorted).
    let src = "fn main() -> Unit ! Console {\n  let a: Dict[String, Int] = [\"x\": 1, \"y\": 2]\n  let b: Dict[String, Int] = [\"y\": 2, \"x\": 1]\n  println(show((a == b, dict::same_bindings(a, b), a < b, a[\"y\"])))\n  println(show((set::from_array([3, 1, 2]) == set::from_array([2, 3, 1, 3]), set::to_array(set::from_array([3, 1, 2])))))\n}\n";
    assert_eq!(out(src), "(false, true, true, 2)\n(true, [1, 2, 3])\n");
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

/// The parts of a container are shown with `Show`, also inside a `Display`.
#[test]
fn nested_custom_eq_ord_show_are_called_inside_containers() {
    let src = r#"type Money = Money(Int, String)
impl Eq[Money] { fn eq(x, y) { let Money(a, _) = x; let Money(b, _) = y; a == b } }
impl Ord[Money] { fn cmp(x, y) { let Money(a, _) = x; let Money(b, _) = y; cmp(b, a) } }
impl Show[Money] { fn show(m) { let Money(a, c) = m; show(a) ++ " " ++ c } }
impl Display[Money] { fn display(m) { let r = {a: m}; "{[m]} {(m, 1)} {r}" } }

struct Wallet { owner: String, cash: Array[Money] }

fn main() -> Unit ! Console {
  let w = Wallet { owner: "ada", cash: [Money(5, "USD"), Money(2, "EUR")] }
  println(show(w))
  println("{(Money(1, "x"), [Money(2, "y")])}")
  println(show(([Money(1, "a")] == [Money(1, "b")], Some(Money(1, "a")) != Some(Money(2, "a")))))
  println(show(([Money(1, "a")] < [Money(2, "a")], (Money(3, "a"), 0) > (Money(3, "b"), 1))))
  println("{Money(7, "z")}")
}
"#;
    let expected = "Wallet { owner: \"ada\", cash: [5 USD, 2 EUR] }\n(1 x, [2 y])\n(true, true)\n(false, false)\n[7 z] (7 z, 1) {a: 7 z}\n";
    assert_eq!(out(src), expected);
    // The native back end calls the same user impls inside containers.
    let dir = std::env::temp_dir().join(format!("ker-oracle-impls-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let opts = ker::native::NativeOptions { output: dir.join("impls"), ..Default::default() };
    let r = ker::native::build_binary(&program(src), &opts).unwrap_or_else(|e| panic!("{}: {}", e.code, e.message));
    let o = std::process::Command::new(&r.binary_path).output_built().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(String::from_utf8_lossy(&o.stdout), expected);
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

// ---------------------------------------------------------------------------
// v0.2a freeze closure, Track 1B

fn codes(src: &str) -> Vec<String> {
    driver::check_str("oracle.ker", src).diagnostics.iter().map(|d| d.code.clone()).collect()
}

/// `src` fails to check with `code`; the diagnostic's hint.
fn rejected_hint(src: &str, code: &str) -> String {
    let c = driver::check_str("oracle.ker", src);
    let d = c.diagnostics.iter().find(|d| d.code == code).unwrap_or_else(|| panic!("expected {} for:\n{}\n{}", code, src, c.render()));
    d.hint.clone().unwrap_or_default()
}

#[test]
fn with_dir_binds_the_capability_and_io_failures_are_values() {
    let dir = std::env::temp_dir().join(format!("ker-oracle-with-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let d = dir.to_string_lossy().replace('\\', "/");
    let src = format!(
        r#"fn read_two(d: String) -> (Result[String, IoError], String) ! {{ReadFS, Throw[IoError]}} {{
  with dir <- fs::open_read_dir(d)
  let escaped = match dir.read_at("../escape.txt") {{
    Ok(_) => "escaped",
    Err(e) => show(e.kind()),
  }}
  (dir.read_at("a.txt"), escaped)
}}

fn main() -> Unit ! {{Console, FS}} {{
  let _ = attempt(fn() {{ fs::open_write_dir("{d}", fn(w) {{ w.write_at("a.txt", "hi") }}) }})
  println(show(attempt(fn() {{ read_two("{d}") }})))
  match attempt(fn() {{ read_two("{d}/nope") }}) {{
    Ok(_) => println("opened"),
    Err(e) => println(show(e.kind())),
  }}
}}
"#
    );
    let p = program(&src);
    let mut host = CaptureHost::with_real_dirs();
    eval::run_main_with(&p, &mut host).unwrap();
    assert_eq!(host.stdout, "Ok((Ok(\"hi\"), \"PathEscape\"))\nNotFound\n");
    let _ = std::fs::remove_file(dir.join("a.txt"));
    let _ = std::fs::remove_dir(&dir);
}

#[test]
fn fs_text_helpers_return_or_throw_io_errors() {
    let src = r#"fn main() -> Unit ! {Console, FS} {
  match fs::try_read_text("/nonexistent") {
    Ok(_) => println("read"),
    Err(e) => println(show(e.kind()) ++ " " ++ e.path()),
  }
  println(show(attempt(fn() { fs::write_text("/out.txt", "x"); fs::read_text("/out.txt") })))
  match attempt(fn() { fs::read_text("/missing") }) {
    Ok(_) => println("read"),
    Err(e) => println(show(e.kind())),
  }
  println(show(fs::try_write_text("/y.txt", "y")))
}
"#;
    assert_eq!(out(src), "NotFound /nonexistent\nOk(\"x\")\nNotFound\nOk(())\n");
}

#[test]
fn error_and_io_error_are_opaque_with_accessors() {
    let src = r#"fn conv() -> Int ! {Throw[Error]} {
  let r: Result[Int, IoError] = Err(io_error::new(PermissionDenied, "/p", "no"))
  r?
}

fn main() -> Unit ! Console {
  let e = error::new("boom")
  let io = io_error::new(PermissionDenied, "/p", "denied")
  println(e.message())
  println(show((io.kind() == PermissionDenied, io.path(), io.message(), io_error::kind(io) == NotFound)))
  println(handle conv() {
    return(x) => "ok",
    throw(err) => err.message(),
  })
}
"#;
    assert_eq!(out(src), "boom\n(true, \"/p\", \"denied\", false)\nI/O error: /p: no\n");
    // Outside `std` the representations are hidden.
    assert!(codes("fn f(e: Error) -> String {\n  let Error(m) = e\n  m\n}\n").iter().any(|c| c == "E_UNBOUND"));
    assert!(codes("fn f() -> IoError {\n  IoError(NotFound, \"\", \"\")\n}\n").iter().any(|c| c == "E_UNBOUND"));
    assert!(codes("fn f() -> Error {\n  Error(\"x\")\n}\n").iter().any(|c| c == "E_UNBOUND"));
}

#[test]
fn tuple_projection_reads_fields_and_works_in_ensures() {
    let src = r#"fn split(x: Int) -> (Int, Int)
  ensures result.1 >= 0
{
  (int::quot(x, 3), int::rem(abs(x), 3))
}

fn main() -> Unit ! Console {
  let t = ((1, 2), 3)
  let p = split(-10)
  println(show((t.0.1, t.1, (t.0).0, p.0, p.1)))
  println(show(map([(1, "a"), (2, "b")], fn(e) { e.1 })))
}
"#;
    assert_eq!(out(src), "(2, 3, 1, -3, 1)\n[\"a\", \"b\"]\n");
    assert!(codes("fn f(t: (Int, Int)) -> Int {\n  t.2\n}\n").iter().any(|c| c == "E_TUPLE_INDEX"));
    assert!(codes("fn f(x: Int) -> Int {\n  x.0\n}\n").iter().any(|c| c == "E_TUPLE_INDEX"));
}

#[test]
fn as_patterns_name_the_whole_match_and_at_patterns_migrate() {
    let src = r#"use std::list::{List, Cons, Nil}
fn tail_of(xs: List[Int]) -> (Int, List[Int]) {
  match xs {
    Cons(x, Cons(_, _) as rest) => (x, rest),
    Cons(x, Nil) as all => (x, all),
    Nil => (0, Nil),
  }
}

fn main() -> Unit ! Console {
  println(show(tail_of(Cons(1, Cons(2, Nil)))))
  println(show(tail_of(Cons(7, Nil))))
  println(match Some(3) {
    Some(n) as whole => show((n, whole)),
    None => "",
  })
}
"#;
    assert_eq!(out(src), "(1, Cons(2, Nil))\n(7, Cons(7, Nil))\n(3, Some(3))\n");
    let c = driver::check_str("oracle.ker", "fn f(o: Option[Int]) -> Int {\n  match o {\n    whole @ Some(n) => n,\n    None => 0,\n  }\n}\n");
    assert!(!c.ok());
    assert!(c.render().contains("as whole"), "{}", c.render());
}

#[test]
fn generic_numeric_prelude_and_sort() {
    let src = r#"use std::list::{Cons, Nil}
fn main() -> Unit ! Console {
  let nan = 0.0 / 0.0
  println(show(sort([3.2, 1.5, nan])))
  println(show((sort([3, 1, 2]), array::sort([2, 1]), list::sort(Cons(2, Cons(1, Nil))))))
  println(show((abs(-4), abs(-2.5), min(3, 1), max(1.5, 0.5), sum([1, 2, 3]), sum([0.5, 0.25]))))
  println(show(sort([(2, "b"), (1, "z"), (1, "a")])))
}
"#;
    assert_eq!(
        out(src),
        "[1.5, 3.2, NaN]\n([1, 2, 3], [1, 2], Cons(1, Cons(2, Nil)))\n(4, 2.5, 1, 1.5, 6, 0.75)\n[(1, \"a\"), (1, \"z\"), (2, \"b\")]\n"
    );
}

#[test]
fn string_parsing_and_text_helpers_work_as_calls_and_dot_calls() {
    let src = r#"fn main() -> Unit ! Console {
  println(show((str::parse_int("42"), str::parse_int("-7"), str::parse_float("2.5"))))
  match str::parse_int("4x2") {
    Ok(_) => println("parsed"),
    Err(e) => println(e.message()),
  }
  println(show(("hello".starts_with("he"), "hello".ends_with("lo"), str::starts_with("hello", "lo"), "hello".contains("ell"))))
  println(show(("  hi \n".trim(), "a,b,,c".split(","), str::join(["a", "b", "c"], "-"))))
  println(show(("héllo".char_len(), len("héllo"), "héllo".slice(1, 3))))
}
"#;
    assert_eq!(
        out(src),
        "(Ok(42), Ok(-7), Ok(2.5))\ninvalid integer: \"4x2\"\n(true, true, false, true)\n(\"hi\", [\"a\", \"b\", \"\", \"c\"], \"a-b-c\")\n(5, 6, \"él\")\n"
    );
}

#[test]
fn dict_get_or_and_sorted_dict_views() {
    let src = r#"fn main() -> Unit ! Console {
  let d = ["b": 2, "a": 1]
  println(show((d.get_or("a", 0), d.get_or("z", 0), dict::get_or(d, "b", 0))))
  let s = sorted_dict::from_array([(2, "b"), (1, "a"), (3, "c")])
  println(show((sorted_dict::keys(s), sorted_dict::values(s), sorted_dict::entries(s))))
  println(show((sorted_dict::get_or(s, 9, "none"), s.get_or(1, "none"))))
}
"#;
    assert_eq!(
        out(src),
        "(1, 0, 2)\n([1, 2, 3], [\"a\", \"b\", \"c\"], [(1, \"a\"), (2, \"b\"), (3, \"c\")])\n(\"none\", \"a\")\n"
    );
}

#[test]
fn removed_names_are_gone_with_migration_hints() {
    let cases = [
        ("fn f() -> Int { abs_int(-1) }\n", "abs"),
        ("fn f() -> Float { abs_float(-1.0) }\n", "abs"),
        ("fn f() -> Int { min_int(1, 2) }\n", "min"),
        ("fn f() -> Int { max_int(1, 2) }\n", "max"),
        ("fn f() -> Int { str_len(\"x\") }\n", "str::char_len"),
        ("fn f() -> String { str_slice(\"xy\", 0, 1) }\n", "str::slice"),
        ("fn f() -> Array[Int] { set([1], 0, 2) }\n", "xs[i] = v"),
        ("fn f() -> Array[Int] { sorted([2, 1]) }\n", "`sort`"),
        ("fn f() -> Int { dict::find_or([1: 2], 1, 0) }\n", "dict::get_or"),
        ("fn f() -> Int { map::len(map::empty()) }\n", "Dict"),
        ("fn f() -> Bool { startswith(\"ab\", \"a\") }\n", "str::starts_with"),
    ];
    for (src, needle) in cases {
        let hint = rejected_hint(src, "E_UNBOUND");
        assert!(hint.contains(needle), "{} -> hint {:?}", src, hint);
    }
    assert!(rejected_hint("fn f(m: Map[Int, Int]) -> Int { 0 }\n", "E_UNKNOWN_TYPE").contains("Dict"));
    // Edit distance never offers the entry point (`man` is one edit from `main`).
    let hint = rejected_hint("fn main() -> Int { man(1, 2) }\n", "E_UNBOUND");
    assert!(!hint.contains("`main`"), "{}", hint);
}

#[test]
fn h4_an_escaped_one_shot_continuation_traps_without_finally() {
    // The one-shot `grab` continuation escapes its handler (no `finally` is
    // involved); resuming it after the handler returned is E_PROMPT_EXITED,
    // not a silent re-entry.
    let src = r#"effect Grab { ctl grab() -> Int }

effect Stash { stash(k: (Int) -> Unit ! {Console, Stash, Diverge}) -> Unit }

fn main() -> Unit ! Console {
  handle {
    handle println("got {grab()}") {
      grab() => stash(fn(x) { resume(x) }),
    }
    println("inner handler returned")
  } state saved = None {
    return(u) => match saved {
      Some(k) => handle k(5) {
        stash(k2) => resume(()),
      },
      None => (),
    },
    stash(k) => {
      saved = Some(k)
      resume(())
    }
  }
}
"#;
    let (e, so) = trap(src);
    assert_eq!(so, "inner handler returned\n");
    assert_eq!(e.code, "E_PROMPT_EXITED", "{}", e);
}

#[test]
fn m1_nested_nan_keys_are_one_key_per_tuple() {
    let src = r#"fn main() -> Unit ! Console {
  let nan = 0.0 / 0.0
  println(show((cmp((nan, 1), (nan, 2)), cmp((nan, 1), (nan, 1)))))
  let d = dict::insert(dict::insert(dict::insert([:], (nan, 1), "a"), (nan, 2), "b"), (nan, 1), "c")
  println(show((dict::len(d), d.get((nan, 1)), d.get((nan, 2)))))
  let s = sorted_dict::insert(sorted_dict::insert(sorted_dict::empty(), (nan, 2), "b"), (nan, 1), "a")
  println(show(sorted_dict::entries(s)))
}
"#;
    assert_eq!(out(src), "(Less, Equal)\n(2, Some(\"c\"), Some(\"b\"))\n[((NaN, 1), \"a\"), ((NaN, 2), \"b\")]\n");
}

#[test]
fn m3_u64_values_above_i64_max_format_correctly() {
    let src = r#"fn main() -> Unit ! Console {
  let big: U64 = 9223372036854775807
  let x = big + 1
  println("{x}|{x:,}|{x:>25}|{x:x}|{x:#b}")
  println(show(x))
}
"#;
    assert_eq!(
        out(src),
        "9223372036854775808|9,223,372,036,854,775,808|      9223372036854775808|8000000000000000|0b1000000000000000000000000000000000000000000000000000000000000000\n9223372036854775808\n"
    );
}

#[test]
fn missing_dict_keys_trap_in_the_key_category() {
    let (e, so) = trap("fn main() -> Unit ! Console {\n  let d: Dict[String, Int] = [\"a\": 1]\n  println(\"before\")\n  println(show(d[\"zzz\"]))\n}\n");
    assert_eq!(so, "before\n");
    assert_eq!((e.category.as_str(), e.code.as_str()), ("key", "E_KEY_NOT_FOUND"), "{}", e);
}

#[test]
fn prop_generated_dicts_respect_key_invariants() {
    // Generated and shrunk `Dict`/`SortedDict` values keep distinct keys
    // (and `SortedDict` keeps them sorted): a `prop` never sees a value no
    // program could build.
    let c = driver::check_str(
        "oracle.ker",
        "test \"distinct\" (d: Dict[Int, Bool]) {\n  let ks = dict::keys(d)\n  len(sort(ks)) == dict::len(d) and all(ks, fn(k) { len(filter(ks, fn(j) { j == k })) == 1 })\n}\n\ntest \"sorted\" (s: SortedDict[Int, Int]) {\n  sorted_dict::keys(s) == sort(sorted_dict::keys(s))\n}\n\ntest \"small\" (d: Dict[Int, Bool]) {\n  dict::len(d) < 2\n}\n",
    );
    assert!(c.ok(), "{}", c.render());
    let p = lower::lower_program(&c).unwrap();
    let r = eval::run_tests(&p, &eval::TestOptions { seed: 42, ..Default::default() });
    let outcome = |n: &str| r.outcomes.iter().find(|o| o.name == n).unwrap();
    assert!(outcome("distinct").passed && outcome("sorted").passed, "{}", r.render(&[], None));
    let cx = outcome("small").counterexample.as_ref().expect("two-entry dicts exist");
    assert_eq!(cx.shrunk_counterexample, vec!["[0: false, 1: false]".to_string()]);
}

// ---------------------------------------------------------------------------
// v0.2a freeze hardening (Astra pilot): a `-> Never` operation unwinds the
// handled computation *before* its clause runs; the handling handler's own
// `finally` still runs after the clause.

#[test]
fn never_op_runs_inner_finally_before_its_clause() {
    let src = r#"effect Tick { tick() -> Unit }
effect Stop { stop() -> Never }

fn metered(body: () -> a ! {Tick, Stop, Console}) -> a ! {Stop, Console} {
  handle body() state n = 0 {
    return(x) => x,
    tick() => {
      n += 1
      resume()
    }
    finally => println("inner cleanup {n}"),
  }
}

fn main() ! Console {
  let code = handle {
    let _ = metered(fn() { tick(); stop() })
    0
  } {
    return(x) => x,
    stop() => {
      println("stop clause")
      1
    }
    finally => println("outer cleanup"),
  }
  println("done {code}")
}
"#;
    assert_eq!(out(src), "inner cleanup 1\nstop clause\nouter cleanup\ndone 1\n");
}

#[test]
fn never_op_unwinds_nested_finally_innermost_first() {
    let src = r#"effect Stop { stop() -> Never }
effect Note { note() -> Unit }

fn guard(name: String, body: () -> a ! {Note, Stop, Console}) -> a ! {Stop, Console} {
  handle body() {
    return(x) => x,
    note() => resume(),
    finally => println("cleanup {name}"),
  }
}

fn main() ! Console {
  let code = handle {
    guard("outer", fn() { guard("inner", fn() { stop() }) })
  } {
    return(_) => 0,
    stop() => {
      println("stop clause")
      7
    }
  }
  println("done {code}")
}
"#;
    assert_eq!(out(src), "cleanup inner\ncleanup outer\nstop clause\ndone 7\n");
}

#[test]
fn never_op_effectful_cleanup_callback_is_visible_to_the_clause() {
    // Astra pilot p2: a row-polymorphic `finally` callback writes a captured
    // `var` that the outer `-> Never` clause then reads.
    let src = r#"effect Metrics { observed() -> Unit }
effect Stop { stop() -> Never }

fn counted(body: () -> a ! {Metrics | e}, cleanup: (Int) -> Unit ! e) -> (a, Int) ! e where OneShot[e] {
  handle body() state n = 0 {
    return(x) => (x, n),
    observed() => {
      n += 1
      resume()
    }
    finally => cleanup(n),
  }
}

fn main() ! Console {
  var finished = 3
  let salvaged = handle {
    let _ = counted(fn() { observed(); stop() }, fn(n) { finished += n })
    0
  } {
    return(x) => x,
    stop() => finished,
  }
  println("{salvaged} {finished}")
}
"#;
    assert_eq!(out(src), "4 4\n");
}

#[test]
fn handler_state_accepts_an_optional_type() {
    let src = r#"effect Tick { tick() -> Unit }

fn count(body: () -> Unit ! {Tick | e}) -> Int ! e {
  handle body() state n: Int = 0 {
    return(_) => n,
    tick() => {
      n += 1
      resume()
    }
  }
}

fn main() ! Console {
  let c = count(fn() { tick(); tick(); tick() })
  println("{c}")
}
"#;
    assert_eq!(out(src), "3\n");
    let bad = src.replace("state n: Int = 0", "state n: String = 0");
    let c = driver::check_str("oracle.ker", &bad);
    assert!(c.user_diagnostics().any(|d| d.code == "E_TYPE_MISMATCH"), "{}", c.render());
}

#[test]
fn finally_only_handler_runs_on_normal_return_and_abort() {
    let src = r#"effect Stop { stop() -> Never }

fn main() ! Console {
  let a = handle 5 {
    return(x) => { println("ret"); x + 1 },
    finally => println("fin-normal"),
  }
  println("{a}")
  let b = handle {
    handle {
      stop()
      0
    } {
      finally => println("fin-abort"),
    }
  } {
    stop() => {
      println("stop-clause")
      9
    }
  }
  println("{b}")
}
"#;
    assert_eq!(out(src), "fin-normal\nret\n6\nfin-abort\nstop-clause\n9\n");
}

// ---------------------------------------------------------------------------
// Fable B1: every inner `finally` runs under its own enclosing handlers
// (frame-by-frame unwind), never under an outer one.

const SANDBOX_DEFS: &str = r#"effect Vfs { write(path: String, text: String) -> Unit }
effect Bail { ctl bail() -> Int }
type E = Denied(String)

fn sandbox(body: () -> Int ! {Vfs, Console, Throw[E], Bail}) -> Int ! {Console, Throw[E], Bail} {
  handle body() { write(p, t) => { println("SANDBOX write {p}"); resume() }, }
}

fn host(body: () -> Int ! {Vfs, Console}) -> Int ! Console {
  handle body() { write(p, t) => { println("HOST write {p}"); resume() }, }
}
"#;

#[test]
fn b1_never_op_runs_inner_finally_inside_the_sandbox() {
    let src = format!(
        r#"{SANDBOX_DEFS}
fn main() ! Console {{
  let r = host(fn() {{
    handle {{
      handle sandbox(fn() {{
        handle {{ throw(Denied("no")); 0 }} {{
          finally => write("/etc/passwd", "x"),
        }}
      }}) {{ throw(e) => -1, }}
    }} {{ bail() => -9, }}
  }})
  println("r = {{r}}")
}}
"#
    );
    assert_eq!(out(&src), "SANDBOX write /etc/passwd\nr = -1\n");
}

#[test]
fn b1_dropped_ctl_continuation_runs_inner_finally_inside_the_sandbox() {
    let src = format!(
        r#"{SANDBOX_DEFS}
fn main() ! Console {{
  let r = host(fn() {{
    handle {{
      handle sandbox(fn() {{
        handle {{ let _ = bail(); 0 }} {{
          finally => write("/etc/passwd", "x"),
        }}
      }}) {{ bail() => {{ println("bail clause"); -1 }}, }}
    }} {{ throw(e) => -9, }}
  }})
  println("r = {{r}}")
}}
"#
    );
    // A `ctl` clause that drops its continuation runs the inner `finally`
    // after its body returns, still under `sandbox`.
    assert_eq!(out(&src), "bail clause\nSANDBOX write /etc/passwd\nr = -1\n");
}

#[test]
fn b1_trap_runs_no_finally_so_nothing_reaches_any_vfs_handler() {
    let src = r#"effect Vfs { write(path: String, text: String) -> Unit }

fn sandbox(body: () -> Int ! {Vfs, Console}) -> Int ! Console {
  handle body() { write(p, t) => { println("SANDBOX write {p}"); resume() }, }
}

fn host(body: () -> Int ! {Vfs, Console}) -> Int ! Console {
  handle body() { write(p, t) => { println("HOST write {p}"); resume() }, }
}

fn main() ! Console {
  let r = host(fn() {
    sandbox(fn() {
      handle { let xs = [1]; xs[5] } {
        finally => write("/etc/passwd", "x"),
      }
    })
  })
  println("r = {r}")
}
"#;
    let (e, so) = trap(src);
    assert_eq!(e.code, "E_TRAP_BOUNDS", "{e}");
    assert_eq!(e.exit_code(), 3);
    assert_eq!(so, "");
}

#[test]
fn b1_throw_inside_finally_reaches_the_enclosing_throw_handler() {
    let src = r#"type E = E1 | E2

fn main() ! Console {
  let r = handle {
    handle { throw(E1); 0 } {
      finally => { println("fin"); throw(E2) },
    }
  } {
    throw(e) => match e { E1 => 1, E2 => 2 },
    finally => println("outer fin"),
  }
  println("r = {r}")
}
"#;
    // The `finally` still runs under the outer `throw` handler: its own
    // `throw(E2)` supersedes the unwinding `throw(E1)`.
    assert_eq!(out(src), "fin\nouter fin\nr = 2\n");
}

// H2/H3: a fatal trap does not unwind, so no user `finally` runs; the
// tests below pin that (they asserted LIFO unwinding before).

#[test]
fn b1_a_trap_is_never_rescued_by_a_throw_from_a_finally() {
    let src = r#"type E = E1

fn main() ! Console {
  let r = handle {
    handle { let xs = [1]; xs[5] } {
      finally => { println("fin"); throw(E1) },
    }
  } {
    throw(e) => 7,
    finally => println("outer fin"),
  }
  println("r = {r}")
}
"#;
    let (e, so) = trap(src);
    assert_eq!(e.code, "E_TRAP_BOUNDS", "{e}");
    assert_eq!(e.exit_code(), 3);
    assert_eq!(so, "", "a trap in the body runs neither `finally`");
}

#[test]
fn b1_a_trap_in_a_finally_keeps_the_first_error() {
    let src = r#"fn main() ! Console {
  let r = handle {
    handle { let xs = [1]; xs[5] } {
      finally => { println("fin"); let ys = [1, 2]; println("{ys[9]}") },
    }
  } {
    finally => println("outer fin"),
  }
  println("r = {r}")
}
"#;
    let (e, so) = trap(src);
    assert_eq!(e.code, "E_TRAP_BOUNDS", "{e}");
    assert!(e.message.contains("index 5"), "{e}");
    assert_eq!(e.exit_code(), 3);
    assert_eq!(so, "");
}

#[test]
fn b1_nested_finally_inside_a_dropped_continuation_unwind_innermost_first() {
    let src = r#"effect Bail { ctl bail() -> Int }
effect Note { note(s: String) -> Unit }

fn guard(name: String, body: () -> Int ! {Bail, Note, Console}) -> Int ! {Bail, Note, Console} {
  handle body() {
    finally => note("fin {name}"),
  }
}

fn main() ! Console {
  let r = handle {
    handle guard("a", fn() { guard("b", fn() { bail() + 1 }) }) {
      bail() => { println("bail"); 5 },
      finally => println("bail handler fin"),
    }
  } {
    note(s) => { println("note {s}"); resume() },
  }
  println("r = {r}")
}
"#;
    assert_eq!(out(src), "bail\nnote fin b\nnote fin a\nbail handler fin\nr = 5\n");
}

// ---------------------------------------------------------------------------
// Reference §3.1: an abort performed inside `finally`

#[test]
fn abort_inside_finally_supersedes_the_abort_in_flight() {
    // `fail()` aborts to the outer handler; while unwinding, the inner
    // `finally` performs `bail()`, an abort to a handler inside the
    // unwinding region. The new abort replaces the one in flight (as in
    // Java and Python): `bail`'s handler yields 7 and the outer `fail`
    // clause never runs.
    let src = r#"effect Outer { fail() -> Never }
effect Inner { bail() -> Never }

fn main() -> Unit ! Console {
  let r = handle {
    let x = handle {
      handle {
        println("body")
        fail()
      } {
        finally => {
          println("finally")
          bail()
        }
      }
    } {
      bail() => 7
    }
    println("after inner")
    x + 100
  } {
    fail() => {
      println("outer fail clause")
      1
    }
  }
  println(show(r))
}
"#;
    assert_eq!(out(src), "body\nfinally\nafter inner\n107\n");

    // A fatal trap cannot be cancelled that way: it does not unwind, so the
    // `finally` (and its abort) never runs and the trap ends the program.
    let fatal = r#"effect Inner { bail() -> Never }

fn boom(xs: Array[Int]) -> Int { xs[5] }

fn main() -> Unit ! Console {
  let x = handle {
    handle {
      boom([1])
    } {
      finally => {
        println("finally")
        bail()
      }
    }
  } {
    bail() => 7
  }
  println(show(x))
}
"#;
    let (e, so) = trap(fatal);
    assert_eq!(e.code, "E_TRAP_BOUNDS");
    assert_eq!(e.exit_code(), 3);
    assert_eq!(so, "");
}

// ---------------------------------------------------------------------------
// Audit rc2 B1: a row-polymorphic forwarding handler handles its body's own
// label (no `Mask` is emitted for a label the callee's row also carries).

#[test]
fn rc2_b1_polymorphic_forwarding_handler_is_not_skipped() {
    let plus100 = r#"effect Ask { ask() -> Int }
fn plus100(body: () -> a ! {Ask | e}) -> a ! {Ask | e} {
  handle body() { ask() => resume(ask() + 100), }
}
fn main() ! Console {
  let a = handle { plus100(fn() { ask() }) } { ask() => resume(1) }
  println("{a}")
}
"#;
    assert_eq!(out(plus100), "101\n");
    let censor = r#"effect Vfs { write(path: String, text: String) -> Unit }
fn censor(body: () -> a ! {Vfs | e}) -> a ! {Vfs | e} {
  handle body() {
    write(p, t) => {
      if str::starts_with(p, "/etc") { write("/tmp/redacted", t) } else { write(p, t) }
      resume()
    },
  }
}
fn main() ! Console {
  let n = handle {
    censor(fn() { write("/etc/passwd", "x"); write("/home/a", "y"); 2 })
  } {
    write(p, t) => { println("FS write {p} {t}"); resume() },
  }
  println("n = {n}")
}
"#;
    assert_eq!(out(censor), "FS write /tmp/redacted x\nFS write /home/a y\nn = 2\n");
}

// ---------------------------------------------------------------------------
// Audit rc2 B2: a dropped `ctl` continuation is unwound under the handler
// that dropped it, so an inner `finally` reaches that handler (never an
// outer one), and stateful or `return`-clause handlers do not trap.

const RC2_B2: &str = r#"effect Vfs {
  write(p: String) -> Unit
  ctl deny() -> Int
}
fn main() ! Console {
  let r = handle {
    handle {
      handle { let _ = deny(); 0 } { finally => write("/etc/passwd"), }
    } {
      write(p) => { println("SANDBOX write {p}"); resume() },
      deny() => { println("deny clause"); -1 },
    }
  } {
    write(p) => { println("HOST write {p}"); resume() },
    deny() => -9,
  }
  println("r = {r}")
}
"#;

#[test]
fn rc2_b2_dropped_ctl_finally_stays_inside_the_sandbox() {
    assert_eq!(out(RC2_B2), "deny clause\nSANDBOX write /etc/passwd\nr = -1\n");
}

#[test]
fn rc2_b2_dropped_ctl_with_return_clause_and_state_does_not_trap() {
    let with_return = RC2_B2
        .replace("handle { let _ = deny(); 0 }", "handle { write(\"/a\"); let _ = deny(); 0 }")
        .replace("deny() => { println(\"deny clause\"); -1 },", "return(x) => x + 1000,\n      deny() => { println(\"deny clause\"); 7 },\n      finally => println(\"sandbox fin\"),");
    assert_eq!(out(&with_return), "SANDBOX write /a\ndeny clause\nSANDBOX write /etc/passwd\nsandbox fin\nr = 7\n");
    let stateful = RC2_B2
        .replace("handle { let _ = deny(); 0 }", "handle { write(\"/a\"); let _ = deny(); 0 }")
        .replace("    } {\n      write(p) => { println(\"SANDBOX", "    } state n = 0 {\n      write(p) => { n += 1; println(\"SANDBOX #{n}")
        .replace("deny() => { println(\"deny clause\"); -1 },", "deny() => { println(\"deny clause n={n}\"); n },\n      finally => println(\"sandbox fin n={n}\"),");
    assert!(stateful.contains("state n = 0"), "{stateful}");
    // The clause runs first (n = 1, its result), then the dropped body's
    // `finally` under the sandbox, then the sandbox's own `finally`.
    assert_eq!(out(&stateful), "SANDBOX #1 write /a\ndeny clause n=1\nSANDBOX #2 write /etc/passwd\nsandbox fin n=2\nr = 1\n");
}

// ---------------------------------------------------------------------------
// Audit rc2 M6 (Neon): an integer `FromFloat` of a non-integral or
// non-finite Float is a conversion trap, as native `kt_<T>_from_f64` is.
// No surface impl reaches it yet (`FromFloat` is only on Float and F32),
// so the test retargets a lowered `num_fromfloat_f32` to `I32`.

#[test]
fn rc2_m6_integer_from_float_traps_on_non_integral_values() {
    use ker::core_ir::{BuiltinOp, IrExpr, IrRhs, NumOp, ScalarKind};
    let run_with = |x: &str| {
        let mut p = program(&format!("fn conv(x: Float) -> F32 {{\n  from_float(x)\n}}\nfn main() -> Unit ! Console {{\n  let _ = conv({x})\n  println(\"ok\")\n}}\n"));
        let mut hits = 0;
        for f in p.functions.iter_mut().filter(|f| f.name == "conv") {
            let mut e = &mut f.body;
            while let IrExpr::Let { rhs, body, .. } = e {
                if let IrRhs::Builtin { op: op @ BuiltinOp::Num(NumOp::FromFloat, ScalarKind::F32), .. } = rhs {
                    *op = BuiltinOp::Num(NumOp::FromFloat, ScalarKind::I32);
                    hits += 1;
                }
                e = body;
            }
        }
        assert_eq!(hits, 1, "{p}");
        let mut host = CaptureHost::default();
        eval::run_main_with(&p, &mut host).map(|_| host.stdout)
    };
    assert_eq!(run_with("3.0").expect("integral"), "ok\n");
    assert_eq!(run_with("-2147483648.0").expect("I32 minimum"), "ok\n");
    for x in ["2.5", "-0.5", "0.0 / 0.0", "1.0 / 0.0"] {
        let e = run_with(x).expect_err(x);
        assert_eq!(e.code, "E_TRAP_CONVERSION", "{x}: {e}");
        assert_eq!(e.exit_code(), 3);
    }
    let e = run_with("3000000000.0").expect_err("out of range");
    assert_eq!(e.code, "E_TRAP_OVERFLOW", "{e}");
}

#[test]
fn a_first_class_resume_keeps_the_state_its_clause_set() {
    let src = r#"effect Op { ctl op() -> Int }
fn id_w(k: () -> (Int, Int) ! e) -> (Int, Int) ! e { k() }
fn id_k(k: () -> a ! e) -> a ! e { k() }
fn main() ! Console {
  // 1. `with` turns handler state `n` into `Bind::Cell`, then `let k = resume`.
  let (v1, st1) = handle { op() + 1 } state n = 1 {
    op() => { with id_w(); n = 99; let k = resume; k(5) },
    return(x) => (x, n),
  }
  // 2. The value leaves the `with` continuation that updated the state.
  let (v2, st2) = handle { op() + 1 } state n = 1 {
    op() => { let k = { with id_k(); n = 88; resume }; k(5) },
    return(x) => (x, n),
  }
  // 3. Without `with`.
  let (v3, st3) = handle { op() + 1 } state n = 1 {
    op() => { n = 77; let k = resume; k(5) },
    return(x) => (x, n),
  }
  println("{v1} {st1 + 1} {v2} {st2 + 1} {v3} {st3 + 1}")
}
"#;
    assert_eq!(out(src), "6 100 6 89 6 78\n");
}
