//! v0.3 Wave 3-2A native gates: general `ctl` (Once) and `multi` (Many)
//! continuations end to end. Every program runs on the reference evaluator
//! and natively (`--native-only --asan --stats`, ASan/UBSan clean, heap
//! empty at exit) with identical output and exit code, and none is refused
//! with `E_NATIVE_UNSUPPORTED`.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

const KER: &str = env!("CARGO_BIN_EXE_ker");

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A scratch directory removed on drop.
struct Temp(PathBuf);
impl Temp {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("ker-v03-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn file(&self, name: &str, src: &str) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, src).unwrap();
        p
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn ker(args: &[&str], file: &Path) -> Output {
    Command::new(KER)
        .args(args)
        .arg(file)
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .unwrap()
}

fn assert_clean(what: &str, err: &str) {
    for bad in ["AddressSanitizer", "runtime error:", "LeakSanitizer", "UndefinedBehaviorSanitizer", "E_NATIVE_UNSUPPORTED"] {
        assert!(!err.contains(bad), "{what}: {bad} in stderr:\n{err}");
    }
}

/// The program's own output: stats report lines removed.
fn program_output(stdout: &str) -> String {
    stdout.lines().filter(|l| !l.starts_with("STATS ") && !l.starts_with("[stats ")).map(|l| format!("{l}\n")).collect()
}

/// `ker run --eval`: exit code, program output, stderr.
fn eval(file: &Path) -> (i32, String, String) {
    let o = ker(&["run", "--eval"], file);
    (o.status.code().unwrap_or(-1), program_output(&text(&o.stdout)), text(&o.stderr))
}

/// `ker run --native-only --asan --stats`: exit code, raw stdout, stderr.
fn native(file: &Path) -> (i32, String, String) {
    let o = ker(&["run", "--native-only", "--asan", "--stats"], file);
    let (out, err) = (text(&o.stdout), text(&o.stderr));
    assert_clean(&file.display().to_string(), &err);
    (o.status.code().unwrap_or(-1), out, err)
}

/// The counters of the `STATS label=<label>` line.
fn stats(stdout: &str, label: &str) -> BTreeMap<String, i64> {
    let head = format!("STATS label={label} ");
    let line = stdout.lines().find(|l| l.starts_with(&head)).unwrap_or_else(|| panic!("no STATS line for `{label}` in:\n{stdout}"));
    line[head.len()..]
        .split_whitespace()
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (k.to_string(), v.parse().unwrap()))
        .collect()
}

/// Both back ends exit with `code` and print the same output; when the
/// program exits normally the native heap is empty. Returns the program
/// output, the native stdout (with STATS) and the native stderr.
fn same(file: &Path, code: i32) -> (String, String, String) {
    let (ec, eo, ee) = eval(file);
    let (nc, no, ne) = native(file);
    let d = file.display();
    assert_eq!(ec, code, "{d}: eval exit:\n{eo}\n{ee}");
    assert_eq!(nc, code, "{d}: native exit:\n{no}\n{ne}");
    assert_eq!(eo, program_output(&no), "{d}: eval and native disagree\n--- native stderr\n{ne}");
    if code == 0 {
        assert_eq!(stats(&no, "exit")["live_bytes"], 0, "{d}: native leaked:\n{no}");
    }
    (eo, no, ne)
}

/// Write `src` and check eval/native parity with exit 0 and output `want`.
fn gate(t: &Temp, name: &str, src: &str, want: &str) -> String {
    let f = t.file(&format!("{name}.ker"), src);
    let (out, no, _) = same(&f, 0);
    assert_eq!(out, want, "{name}");
    no
}

fn cont_allocs(native_stdout: &str) -> i64 {
    stats(native_stdout, "exit")["continuation_allocs"]
}

// ---------------------------------------------------------------------------
// 1. The examples that need general continuations.

#[test]
fn examples_run_natively_with_eval_parity() {
    // Seeded Monte Carlo and exact enumeration through `multi` handlers.
    let (out, no, _) = same(&root().join("examples/03_bayesian_inference.ker"), 0);
    assert!(!out.is_empty());
    assert!(cont_allocs(&no) > 0, "03 captures continuations:\n{no}");

    // The reverse-mode AD example keeps its Tail / local-tape fast paths:
    // no continuation is captured.
    let (_, no, _) = same(&root().join("examples/08_reverse_ad_ml.ker"), 0);
    assert_eq!(cont_allocs(&no), 0, "08 must stay on the fast paths:\n{no}");

    let (out, _, _) = same(&root().join("examples/09_v02a_showcase.ker"), 0);
    assert!(out.contains("error: I/O error: empty fuel field"), "{out}");
}

#[test]
fn c_sprinkler_exact_inference_natively() {
    // `approx:` samples with an unseeded generator (it differs run to run on
    // either back end); `exact:` is enumeration over two `multi` resumes.
    let f = root().join("tests/programs/c_sprinkler.ker");
    let (ec, eo, ee) = eval(&f);
    let (nc, no, ne) = native(&f);
    assert_eq!((ec, nc), (0, 0), "{eo}{ee}\n{no}{ne}");
    assert_eq!(stats(&no, "exit")["live_bytes"], 0);
    let no = program_output(&no);
    let line = |o: &str, k: &str| -> f64 {
        let l = o.lines().find(|l| l.starts_with(k)).unwrap_or_else(|| panic!("no `{k}` in {o}"));
        l[k.len()..].trim().parse().unwrap()
    };
    let want = 0.16038 / 0.44838;
    assert_eq!(line(&eo, "exact:"), line(&no, "exact:"));
    assert!((line(&no, "exact:") - want).abs() < 1e-12, "{no}");
    for o in [&eo, &no] {
        assert!((line(o, "approx:") - want).abs() < 0.05, "approx far off: {o}");
    }
}

// ---------------------------------------------------------------------------
// 2. The v0.2a multi-shot and one-shot shapes, plus Wave 3-2A's own.

const CHOOSE_STATE: &str = r#"effect Choose {
  multi choose() -> Bool,
}

effect State {
  get() -> Int,
  put(v: Int) -> Unit,
}

fn all_choices(body: () -> a ! {Choose | e}) -> Array[a] ! e {
  handle body() {
    return(x) => [x],
    choose() => resume(true) ++ resume(false),
  }
}

fn run_state(s0: Int, body: () -> a ! {State | e}) -> (a, Int) ! e {
  handle body() state s = s0 {
    return(x) => (x, s),
    get() => resume(s),
    put(v) => {
      s = v
      resume()
    }
  }
}

fn program() -> Int ! {Choose, State} {
  let a = if choose() { 1 } else { 2 };
  put(get() + a);
  let b = if choose() { 10 } else { 20 };
  put(get() + b);
  get()
}

fn main() -> Unit ! {Console} {
  println(show(run_state(0, fn() { all_choices(program) })))
  println(show(all_choices(fn() { run_state(0, program) })))
}
"#;

const MULTI_SHOT_SRC: &str = "effect Choose {\n  multi choose() -> Bool,\n}\n\nfn all(body: () -> Int ! {Choose}) -> Array[Int] {\n  handle body() {\n    return(x) => [x],\n    choose() => resume(true) ++ resume(false),\n  }\n}\n\nfn main() -> Unit ! {Console} {\n  println(show(all(fn() { if choose() { 1 } else { 2 } })))\n}\n";

const WITHARG: &str = "effect Ask { multi ask() -> Int, }\nfn twice(k: () -> Int) -> Int = k() + k()\nfn id(x: Int) -> Int = x\nfn get() -> Int { handle (10 + ask()) { ask() => id({ with twice; resume(1) }), } }\nfn main() -> Unit ! Console = println(show(get()))\n";

const GUARD: &str = "effect Ask { multi ask() -> Int, }\nfn f() -> Int { handle ask() { ask() => match 1 { _ if resume(3) == 0 => 0, _ if resume(5) == 0 => 1, _ => 7, }, } }\nfn main() -> Unit ! Console = println(show(f()))\n";

const VAR_MULTI: &str = r#"effect Pick { multi pick() -> Int }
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
  let r2 = handle {
    var xs = [1, 2, 3]
    let p = pick()
    xs[1] = p
    xs
  } {
    return(v) => [v],
    pick() => resume(5) ++ resume(6),
  }
  println(show(r2))
}
"#;

const H4: &str = r#"effect Grab { ctl grab() -> Int }

effect Stash { stash(k: (Int) -> Unit ! {Console, Stash}) -> Unit }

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

const M07_EARLY_CLAUSE: &str = r#"// A multi clause that answers early on some invocations (dropping its
// continuation unresumed) and resumes twice on others. Each completed branch
// runs its own `finally` once; an early answer drops a continuation that
// never entered one. Handler state commits per resume.
effect Amb { multi flip(tag: Int) -> Bool }

fn leaf(a: Bool, b: Bool) -> Int ! Console {
  let v = if a { if b { 3 } else { 2 } } else { if b { 1 } else { 0 } }
  handle { v } {
    finally => println("  leaf {v} finally"),
  }
}

fn body() -> Int ! {Amb, Console} {
  let a = flip(0)
  let b = flip(if a { 1 } else { 2 })
  leaf(a, b)
}

fn main() -> Unit ! Console {
  let r = handle body() state calls = 0 {
    return(x) => [x * 100 + calls],
    flip(tag) => {
      calls += 1
      if tag == 2 {
        println("  early at tag {tag}, call {calls}")
        [-calls]
      } else {
        resume(true) ++ resume(false)
      }
    },
  }
  println(show(r))
}
"#;

const T01_CLOSURE_FINALLY_CROSS: &str = r#"// A ctl continuation captured inside a closure, through a function whose
// handler has a `finally`, then resumed once with a postlude.
effect Ask { ctl ask() -> Int }

fn apply(f: () -> Int ! {Ask, Console}) -> Int ! {Ask, Console} {
  handle { f() + 1 } {
    finally => println("apply finally"),
  }
}

fn main() -> Unit ! Console {
  let base = 100
  let tag = "t" ++ show(base)
  let r = handle apply(fn() { base + ask() + len(tag) }) {
    return(x) => x * 2,
    ask() => {
      println("ask")
      let v = resume(5)
      println("after {v}")
      v + 1
    },
  }
  println("r = {r}")
}
"#;

const T08_TAPE_DURING_UNWIND: &str = r#"// A tape-recording handler outside a ctl handler that drops its
// continuation: the inner `finally` records onto the tape while the dropped
// continuation unwinds.
effect Tape { push(x: Float) -> Unit }
effect Stop { ctl stop() -> Float }

fn f(x: Float) -> Float ! {Tape, Stop, Console} {
  handle {
    push(x)
    let y = x * x
    push(y)
    if y > 10.0 { stop() + 1.0 } else { y }
  } {
    finally => push(-1.0),
  }
}

fn run(x: Float) -> (Float, Array[Float]) ! Console {
  handle {
    handle f(x) {
      stop() => 0.5,
    }
  } state tape = [] {
    return(v) => (v, tape),
    push(v) => {
      tape = tape.push(v)
      resume()
    },
  }
}

fn main() -> Unit ! Console {
  println(show(run(2.0)))
  println(show(run(4.0)))
}
"#;

const T09_AD_VARIANTS: &str = r#"// One function differentiated three ways: a tail handler (value only), a
// ctl handler with state (forward tangent by the chain rule), and a multi
// handler (central difference: two resumes).
effect Prim { ctl cube(x: Float) -> Float }
effect Pert { multi pert() -> Float }

fn poly(x: Float) -> Float ! {Prim} { cube(x) + 3.0 * x }

fn value(x: Float) -> Float {
  handle poly(x) {
    cube(y) => resume(y * y * y),
  }
}

fn deriv(x: Float) -> Float {
  handle poly(x) state d = 0.0 {
    return(v) => d + 3.0,
    cube(y) => {
      d = 3.0 * y * y
      resume(y * y * y)
    },
  }
}

fn central(x: Float, h: Float) -> Float {
  handle {
    let y = x + pert()
    handle poly(y) {
      cube(z) => resume(z * z * z),
    }
  } {
    pert() => (resume(h) - resume(0.0 - h)) / (2.0 * h),
  }
}

fn main() -> Unit ! Console {
  println(show((value(2.0), deriv(2.0))))
  println(show(central(2.0, 0.5)))
}
"#;

#[test]
fn v02a_multi_and_one_shot_shapes() {
    let t = Temp::new("shapes");
    gate(&t, "choose_state", CHOOSE_STATE, "([11, 31, 43, 63], 63)\n[(11, 11), (21, 21), (12, 12), (22, 22)]\n");
    gate(&t, "multi_shot", MULTI_SHOT_SRC, "[1, 2]\n");
    // First-class `resume` passed to a `with` wrapper that calls it twice.
    gate(&t, "witharg", WITHARG, "22\n");
    // `resume` in match guards.
    gate(&t, "guard", GUARD, "7\n");
    // `var` value semantics under multi-shot resumption, arrays copy-on-write.
    gate(&t, "var_multi", VAR_MULTI, "[11, 12]\n[[1, 5, 3], [1, 6, 3]]\n");
}

#[test]
fn wave_3_2a_own_shapes() {
    let t = Temp::new("own");
    let no = gate(&t, "m07_early_clause", M07_EARLY_CLAUSE, "  leaf 3 finally\n  leaf 2 finally\n  early at tag 2, call 2\n[302, 202, -2]\n");
    assert!(cont_allocs(&no) > 0);
    gate(&t, "t01_closure_finally_cross", T01_CLOSURE_FINALLY_CROSS, "ask\napply finally\nafter 220\nr = 221\n");
    gate(&t, "t08_tape_during_unwind", T08_TAPE_DURING_UNWIND, "(4.0, [2.0, 4.0, -1.0])\n(0.5, [4.0, 16.0, -1.0])\n");
    gate(&t, "t09_ad_variants", T09_AD_VARIANTS, "(14.0, 15.0)\n15.25\n");
}

// ---------------------------------------------------------------------------
// 3. Adversarial gates.

#[test]
fn aliased_one_shot_double_resume_traps_consumed() {
    let t = Temp::new("alias");
    let f = t.file(
        "alias.ker",
        "effect Ask { ctl ask() -> Int }\n\nfn main() -> Unit ! Console {\n  let r = handle ask() + 1 {\n    ask() => {\n      let k2 = resume\n      println(\"first {k2(1)}\")\n      k2(2)\n    },\n  }\n  println(\"r = {r}\")\n}\n",
    );
    let (out, _, ne) = same(&f, 3);
    assert_eq!(out, "first 2\n");
    // KT_ERR_CONT_CONSUMED.
    assert!(ne.contains("continuation: one-shot continuation resumed twice"), "{ne}");
}

#[test]
fn escaped_one_shot_traps_expired() {
    let t = Temp::new("h4");
    let f = t.file("h4.ker", H4);
    let (out, _, ne) = same(&f, 3);
    assert_eq!(out, "inner handler returned\n");
    // KT_ERR_CONT_EXPIRED; the trap runs no user `finally`.
    assert!(ne.contains("continuation: continuation resumed after the handler clause that captured it returned"), "{ne}");
}

const FABLE_B1: &str = r#"// Fable B1: a yield crosses a suspended inner sandbox handler; the dropped
// (or resumed) continuation runs an inner `finally` whose `write` must reach
// the sandbox suspended inside the continuation, never the outer host.
effect Vfs { write(p: String) -> Unit }
effect Bail { ctl bail() -> Int }

fn guarded(resumes: Int) -> Int ! {Console} {
  handle {
    handle {
      handle {
        handle {
          write("before")
          bail() + 100
        } {
          finally => write("from finally"),
        }
      } {
        write(p) => {
          println("  SANDBOX {p}")
          resume()
        },
      }
    } {
      bail() => if resumes == 0 { 7 } else { resume(1) },
    }
  } {
    write(p) => {
      println("  HOST {p}")
      resume()
    },
  }
}

fn main() -> Unit ! Console {
  for n in [0, 1] {
    println("resumes = {n}")
    println("  r = {guarded(n)}")
  }
}
"#;

#[test]
fn fable_b1_suspended_inner_handler_unwind_routes_to_sandbox() {
    let t = Temp::new("b1");
    let out = gate(
        &t,
        "fable_b1",
        FABLE_B1,
        "resumes = 0\n  SANDBOX before\n  SANDBOX from finally\n  r = 7\nresumes = 1\n  SANDBOX before\n  SANDBOX from finally\n  r = 101\n",
    );
    assert!(!out.contains("HOST"), "{out}");
}

const KOKA_VAR: &str = r#"// Koka `var` semantics under multi-shot resumption: a `var` outside the
// handled body is shared state (the second resume sees the first's write);
// one inside is part of the continuation (each resume starts from its copy).
// Arrays are copy-on-write: no branch sees another's update.
effect Pick { multi pick() -> Int }

fn main() -> Unit ! Console {
  var outer = 0
  let r = handle {
    var inner = 0
    let _ = pick()
    outer += 1
    inner += 1
    (outer, inner)
  } {
    return(v) => [v],
    pick() => resume(0) ++ resume(1),
  }
  println(show(r))
  let base = [1, 2, 3]
  let r2 = handle {
    var xs = base
    let p = pick()
    xs[1] = p
    xs = xs.push(p * 10)
    xs
  } {
    return(v) => [v],
    pick() => resume(5) ++ resume(6),
  }
  println(show((r2, base)))
}
"#;

#[test]
fn koka_var_outer_shared_inner_copied_and_arrays_copy_on_write() {
    let t = Temp::new("var");
    gate(&t, "koka_var", KOKA_VAR, "[(1, 1), (2, 1)]\n([[1, 5, 3, 50], [1, 6, 3, 60]], [1, 2, 3])\n");
}

const FINALLY_LIFO: &str = r#"// `finally` order across 0, 1 and 2 resumes. One-shot (`ctl`, 0 or 1
// resumes): two inner handlers with `finally`, one a private library handler
// whose callback's effects are hidden in `e` (the op crosses it masked).
// Multi-shot (0, 1 or 2 resumes): per-branch finally handlers entered after
// the perform, a masking private handler, and a finally around the resumes.
effect Ask { ask() -> Int }
effect Pick { ctl pick() -> Int }
effect Amb { multi amb() -> Int }

fn lib(f: () -> Int ! e) -> Int ! {Console | e} where OneShot[e] {
  handle { ask() * 1000 + f() } {
    ask() => resume(7),
    finally => println("    lib finally"),
  }
}

fn lib_nofin(f: () -> Int ! e) -> Int ! e {
  handle { ask() * 1000 + f() } {
    ask() => resume(7),
  }
}

fn once_body() -> Int ! {Pick, Console} {
  handle {
    lib(fn() { pick() })
  } {
    finally => println("    outer-inner finally"),
  }
}

fn run_once(n: Int) -> Int ! Console {
  handle once_body() {
    return(x) => x,
    pick() => if n == 0 { -1 } else {
      println("    before resume")
      let r = resume(1)
      println("    after resume {r}")
      r + 1
    },
  }
}

fn branch(p: Int) -> Int ! Console {
  handle {
    handle { p * 10 } {
      finally => println("    branch {p} inner finally"),
    }
  } {
    finally => println("    branch {p} outer finally"),
  }
}

fn run_multi(n: Int) -> Array[Int] ! Console {
  handle {
    let p = lib_nofin(fn() { amb() })
    branch(p)
  } {
    return(x) => [x],
    amb() => handle {
      if n == 0 { [0] } else if n == 1 { resume(1) } else { resume(1) ++ resume(2) }
    } {
      finally => println("    clause finally"),
    },
  }
}

fn main() -> Unit ! Console {
  for n in [0, 1] {
    println("once resumes = {n}")
    println("  {run_once(n)}")
  }
  for n in [0, 1, 2] {
    println("multi resumes = {n}")
    println("  {run_multi(n)}")
  }
}
"#;

#[test]
fn finally_lifo_across_zero_one_and_two_resumes_with_masks() {
    let t = Temp::new("lifo");
    let src = t.file("lifo.ker", FINALLY_LIFO);
    let (out, _, _) = same(&src, 0);
    assert_eq!(
        out,
        "once resumes = 0\n    lib finally\n    outer-inner finally\n  -1\n\
         once resumes = 1\n    before resume\n    lib finally\n    outer-inner finally\n    after resume 7001\n  7002\n\
         multi resumes = 0\n    clause finally\n  [0]\n\
         multi resumes = 1\n    branch 7001 inner finally\n    branch 7001 outer finally\n    clause finally\n  [70010]\n\
         multi resumes = 2\n    branch 7001 inner finally\n    branch 7001 outer finally\n    branch 7002 inner finally\n    branch 7002 outer finally\n    clause finally\n  [70010, 70020]\n"
    );
    // The callback's `pick` / `amb` crosses the private handler masked.
    let c = ker::native::compile_to_c(
        &{
            let c = ker::driver::check_str("lifo.ker", FINALLY_LIFO);
            assert!(c.ok(), "{}", c.render());
            ker::lower::lower_program(&c).unwrap()
        },
        &ker::native::NativeOptions::default(),
    )
    .unwrap();
    assert!(c.contains("kt_ev_push_mask("), "a Mask must be live across the suspension");
}

const NESTED_YIELD: &str = r#"// Nested yields: a running `ctl` clause performs an outer `ctl` op whose
// clause resumes with a postlude; a `multi` clause performs an outer `multi`
// op (each of its resumes forks the inner clause too).
effect Ask { ctl ask() -> Int }
effect Log { ctl log(s: String) -> Int }
effect In { multi inner() -> Int }
effect Out { multi outer() -> Int }

fn ctl_nested() -> Int ! Console {
  handle {
    handle ask() * 10 {
      ask() => {
        let base = log("ask clause")
        let r = resume(base)
        r + 1
      },
    }
  } {
    log(s) => {
      println("log {s}")
      let v = resume(4)
      println("log resumed -> {v}")
      v + 1000
    },
  }
}

fn multi_nested() -> Array[Int] {
  handle {
    handle inner() * 10 {
      return(x) => [x],
      inner() => {
        let o = outer()
        resume(o) ++ resume(o + 1)
      },
    }
  } {
    return(xs) => xs,
    outer() => resume(1) ++ resume(5),
  }
}

fn main() -> Unit ! Console {
  println("r = {ctl_nested()}")
  println(show(multi_nested()))
}
"#;

#[test]
fn nested_clause_performing_an_outer_operation() {
    let t = Temp::new("nested");
    gate(&t, "nested_yield", NESTED_YIELD, "log ask clause\nlog resumed -> 41\nr = 1041\n[10, 20, 50, 60]\n");
}

#[test]
fn unhandled_throw_exits_1_and_a_fatal_trap_exits_3() {
    let t = Temp::new("exit");
    let f = t.file(
        "throw.ker",
        "fn risky(n: Int) -> Int ! Throw[String] {\n  if n > 2 { throw(\"too big: {n}\") } else { n }\n}\n\nfn main() -> Unit ! {Console, Throw[String]} {\n  println(\"start\")\n  println(show(risky(1)))\n  println(show(risky(5)))\n}\n",
    );
    let (out, _, ne) = same(&f, 1);
    assert_eq!(out, "start\n1\n");
    assert!(ne.contains("Uncaught error: too big: 5"), "{ne}");
    let f = t.file("trap.ker", "fn main() -> Unit ! Console {\n  println(\"start\")\n  println(\"{int::quot(1, 0)}\")\n}\n");
    let (out, _, ne) = same(&f, 3);
    assert_eq!(out, "start\n");
    assert!(ne.contains("division by zero"), "{ne}");
}

#[test]
fn non_suspending_tail_loops_capture_no_continuation() {
    let t = Temp::new("tail");
    let no = gate(
        &t,
        "tail_loop",
        "effect State { get() -> Int, put(v: Int) -> Unit }\neffect Emit { emit(x: Int) -> Unit }\n\nfn count(n: Int) -> Int ! {State, Emit} {\n  var i = 0\n  while i < n {\n    put(get() + i)\n    if i % 25000 == 0 { emit(i) }\n    i += 1\n  }\n  get()\n}\n\nfn main() -> Unit ! Console {\n  let r = handle {\n    handle count(100000) state s = 0 {\n      get() => resume(s),\n      put(v) => {\n        s = v\n        resume(())\n      },\n    }\n  } state seen = 0 {\n    return(x) => (x, seen),\n    emit(x) => {\n      seen += 1\n      resume(())\n    },\n  }\n  println(show(r))\n}\n",
        "(4999950000, 4)\n",
    );
    assert_eq!(cont_allocs(&no), 0, "{no}");
    // A program with no `ctl`/`multi` clause emits no frame machinery.
    let c = ker::native::compile_to_c(
        &{
            let c = ker::driver::check_str("tail.ker", "effect E { e() -> Int }\nfn main() -> Unit ! Console {\n  println(\"{handle e() + 1 { e() => resume(1) }}\")\n}\n");
            assert!(c.ok(), "{}", c.render());
            ker::lower::lower_program(&c).unwrap()
        },
        &ker::native::NativeOptions::default(),
    )
    .unwrap();
    assert!(!c.contains("KtContFrame *kt_rf"), "a non-suspending program grew frame entry points");
}
