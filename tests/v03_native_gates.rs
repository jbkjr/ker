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

// ---------------------------------------------------------------------------
// Wave 3-3: guaranteed tail calls (self, mutual, indirect), `@tco`, TRMC with
// FBIP reuse, interprocedural borrow inference and tail handler
// specialization. Deep runs cap the native stack at 1 MiB
// (`-DKT_STACK_BYTES=1048576`), so anything that grows the C stack per step
// overflows long before it finishes.

const ASAN_OPTIONS: &str = "detect_leaks=0:halt_on_error=1:abort_on_error=0";
const UBSAN_OPTIONS: &str = "halt_on_error=1:print_stacktrace=1";

/// `ker run --native-only --stats --opt <opt>` (and `--asan`) with the C
/// compiler `cc` and a 1 MiB native stack: exit code, stdout, stderr.
fn native_1mib(file: &Path, cc: &str, opt: &str, asan: bool) -> (i32, String, String) {
    let mut args = vec!["run", "--native-only", "--stats", "--opt", opt];
    if asan {
        args.push("--asan");
    }
    let o = Command::new(KER)
        .args(&args)
        .arg(file)
        .env("CC", format!("{cc} -DKT_STACK_BYTES=1048576"))
        .env("ASAN_OPTIONS", ASAN_OPTIONS)
        .env("UBSAN_OPTIONS", UBSAN_OPTIONS)
        .output()
        .unwrap();
    let (out, err) = (text(&o.stdout), text(&o.stderr));
    assert_clean(&format!("{} [{cc} -O{opt} asan={asan}]", file.display()), &err);
    (o.status.code().unwrap_or(-1), out, err)
}

/// The C compilers a deep run is checked with: `cc`, and GNU GCC when one
/// is installed (`gcc` itself on Linux; Homebrew's `gcc-N` on macOS, where
/// `gcc` is Clang).
fn compilers() -> Vec<&'static str> {
    let mut v = vec!["cc"];
    for g in ["gcc", "gcc-16", "gcc-15", "gcc-14", "gcc-13", "gcc-12"] {
        let gnu = Command::new(g).arg("--version").output().is_ok_and(|o| o.status.success() && text(&o.stdout).contains("Free Software Foundation"));
        if gnu {
            v.push(g);
            break;
        }
    }
    v
}

/// Runs `file` at every optimization level with every compiler (ASan with
/// `cc`), expecting exit 0, output `want` and an empty heap at exit.
fn deep_everywhere(file: &Path, want: &str) {
    for cc in compilers() {
        for opt in ["0", "1", "2", "3"] {
            let asan = cc == "cc";
            let (code, out, err) = native_1mib(file, cc, opt, asan);
            let tag = format!("{} [{cc} -O{opt} asan={asan}]", file.display());
            assert_eq!(code, 0, "{tag}: exit {code}\n{out}\n{err}");
            assert_eq!(program_output(&out), want, "{tag}");
            assert_eq!(stats(&out, "exit")["live_bytes"], 0, "{tag}: leaked\n{out}");
        }
    }
}

const MUTUAL_TCO: &str = r#"// Mutual tail calls: a two-function cycle and a three-state machine.
fn even(n: Int) -> Bool = if n == 0 { true } else { odd(n - 1) }
fn odd(n: Int) -> Bool = if n == 0 { false } else { even(n - 1) }

fn sa(n: Int, acc: Int) -> Int = if n == 0 { acc } else { sb(n - 1, acc + 1) }
fn sb(n: Int, acc: Int) -> Int = if n == 0 { acc } else { sc(n - 1, (acc * 3) % 1000003) }
fn sc(n: Int, acc: Int) -> Int = if n == 0 { acc } else { sa(n - 1, acc + 7) }

fn main() -> Unit ! Console {
  let n = NNN
  println("{even(n)} {odd(n + 1)} {sa(n, 0)}")
}
"#;

/// The three-state machine of [`MUTUAL_TCO`], computed directly.
fn state_machine(n: i64) -> i64 {
    let (mut state, mut acc) = (0, 0i64);
    for _ in 0..n {
        acc = match state {
            0 => acc + 1,
            1 => (acc * 3) % 1000003,
            _ => acc + 7,
        };
        state = (state + 1) % 3;
    }
    acc
}

#[test]
fn mutual_tail_calls_run_ten_million_steps_in_constant_stack() {
    let t = Temp::new("mutual");
    let small = t.file("mutual_small.ker", &MUTUAL_TCO.replace("NNN", "1000"));
    let (out, _, _) = same(&small, 0);
    assert_eq!(out, format!("true true {}\n", state_machine(1000)));
    let big = t.file("mutual_big.ker", &MUTUAL_TCO.replace("NNN", "10000000"));
    deep_everywhere(&big, &format!("true true {}\n", state_machine(10_000_000)));
}

const INDIRECT_TCO: &str = r#"// Tail calls through closures: a function value passed down and called
// in tail position, a generic `apply`, and a capturing lambda per step.
fn bounce(n: Int, acc: Int, k: (Int, Int) -> Int) -> Int {
  if n == 0 { acc } else { k(n - 1, acc + 1) }
}
fn hop(n: Int, acc: Int) -> Int { bounce(n, acc, hop) }
fn apply(f: (Int, Int) -> Int, n: Int, acc: Int) -> Int = f(n, acc)
fn hop2(n: Int, acc: Int) -> Int = if n == 0 { acc } else { apply(hop2, n - 1, acc + 1) }
fn step(n: Int, acc: Int, d: Int) -> Int =
  if n == 0 { acc } else { bounce(n, acc, fn(m, a) { step(m, a + d, d) }) }
fn main() -> Unit ! Console {
  let n = NNN
  println("{hop(n, 0)} {hop2(n, 0)} {step(n, 0, 2)}")
}
"#;

#[test]
fn indirect_and_closure_tail_calls_run_a_million_steps_in_constant_stack() {
    let t = Temp::new("indirect");
    let small = t.file("indirect_small.ker", &INDIRECT_TCO.replace("NNN", "100"));
    let (out, _, _) = same(&small, 0);
    assert_eq!(out, "100 100 300\n");
    let big = t.file("indirect_big.ker", &INDIRECT_TCO.replace("NNN", "1000000"));
    deep_everywhere(&big, "1000000 1000000 3000000\n");
}

const TCO_OK: &str = r#"use std::list::{List, Cons, Nil}

@tco
fn count(n: Int, acc: Int) -> Int {
  if n == 0 { acc } else { count(n - 1, acc + 1) }
}

@tco
fn even(n: Int) -> Bool {
  if n == 0 { true } else { odd(n - 1) }
}

fn odd(n: Int) -> Bool {
  if n == 0 { false } else { even(n - 1) }
}

// Recursion modulo one constructor is a loop too (TRMC).
@tco
fn inc_all(xs: List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(x, rest) => Cons(x + 1, inc_all(rest)),
  }
}

fn build(n: Int, acc: List[Int]) -> List[Int] = if n == 0 { acc } else { build(n - 1, Cons(n, acc)) }

fn total(xs: List[Int], acc: Int) -> Int {
  match xs { Nil => acc, Cons(x, r) => total(r, acc + x) }
}

fn main() -> Unit ! Console {
  let n = NNN
  println("{count(n, 0)} {even(n)} {total(inc_all(build(n, Nil)), 0)}")
}
"#;

#[test]
fn tco_attribute_accepts_loops_and_rejects_non_tail_recursion_naming_the_call() {
    let t = Temp::new("tco");
    let small = t.file("tco_small.ker", &TCO_OK.replace("NNN", "10"));
    let (out, _, _) = same(&small, 0);
    assert_eq!(out, "10 true 65\n");
    let big = t.file("tco_big.ker", &TCO_OK.replace("NNN", "1000000"));
    let (code, out, err) = native_1mib(&big, "cc", "0", true);
    assert_eq!(code, 0, "{out}\n{err}");
    assert_eq!(program_output(&out), "1000000 true 500001500000\n");

    let bad = t.file(
        "tco_bad.ker",
        "@tco\nfn depth(n: Int) -> Int {\n  if n == 0 { 0 } else { 1 + depth(n - 1) }\n}\n\nfn main() ! Console {\n  println(\"{depth(3)}\")\n}\n",
    );
    for args in [&["check"][..], &["run", "--native-only"][..], &["build"][..]] {
        let o = ker(args, &bad);
        let err = text(&o.stderr) + &text(&o.stdout);
        assert_ne!(o.status.code(), Some(0), "{args:?} accepted non-tail @tco recursion");
        assert!(err.contains("tco_bad.ker:3:30"), "{args:?}: no call site in\n{err}");
        assert!(err.contains("`depth` is marked `@tco`, but this recursive call is not in tail position"), "{args:?}:\n{err}");
    }
    let o = ker(&["check", "--json"], &bad);
    assert!(text(&o.stdout).contains("\"code\": \"E_TCO\""), "{}", text(&o.stdout));
}

const TRMC: &str = r#"use std::list::{List, Cons, Nil}

effect Bail { ctl bail(n: Int) -> Int }

type Spine[a] = End | Link(a, Spine[a])

fn build(n: Int, acc: List[Int]) -> List[Int] = if n == 0 { acc } else { build(n - 1, Cons(n, acc)) }

fn sum(xs: List[Int], acc: Int) -> Int {
  match xs { Nil => acc, Cons(x, r) => sum(r, acc + x) }
}

fn spine(n: Int, acc: Spine[Int]) -> Spine[Int] = if n == 0 { acc } else { spine(n - 1, Link(n, acc)) }

// A user ADT, polymorphic and effect-polymorphic: TRMC with reuse too.
fn smap(s: Spine[a], f: (a) -> b ! e) -> Spine[b] ! e {
  match s { End => End, Link(x, r) => Link(f(x), smap(r, f)) }
}

fn ssum(s: Spine[Int], acc: Int) -> Int {
  match s { End => acc, Link(x, r) => ssum(r, acc + x) }
}

@fbip(0)
fn inc_all(xs: List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(x, rest) => Cons(x + 1, inc_all(rest)),
  }
}

@fbip(0)
fn rev(xs: List[Int], acc: List[Int]) -> List[Int] {
  match xs {
    Nil => acc,
    Cons(x, rest) => rev(rest, Cons(x, acc)),
  }
}

// Each section is its own function: one large `main` would have a frame
// bound too big for a 1 MiB stack under ASan. Labels are bound before
// `bench_reset_stats`, so building them is not counted.
fn lists(n: Int) -> Unit ! {Console, RuntimeStats} {
  let (l0, l1, l2) = ("map", "filter", "append")
  let xs = build(n, Nil)
  let tail = build(3, Nil)
  bench_reset_stats()
  let ys = list::map(xs, fn(x: Int) { x * 2 })
  bench_report_stats(l0)
  bench_reset_stats()
  let zs = list::filter(ys, fn(x: Int) { x % 4 == 0 })
  bench_report_stats(l1)
  bench_reset_stats()
  let ws = list::append(zs, tail)
  bench_report_stats(l2)
  println("map/filter/append = {sum(ws, 0)}")
}

fn shared() -> Unit ! {Console, RuntimeStats} {
  let l = "shared"
  let keep = build(5, Nil)
  bench_reset_stats()
  let doubled = list::map(keep, fn(x: Int) { x * 2 })
  bench_report_stats(l)
  println("shared: orig = {sum(keep, 0)} doubled = {sum(doubled, 0)}")
}

fn spines(n: Int) -> Unit ! {Console, RuntimeStats} {
  let l = "spine"
  let sp = spine(n, End)
  bench_reset_stats()
  let sp2 = smap(sp, fn(x: Int) { x * 2 })
  bench_report_stats(l)
  println("spine = {ssum(sp2, 0)}")
}

fn fbip(n: Int) -> Unit ! {Console, RuntimeStats} {
  let (l0, l1) = ("fbip_map", "fbip_rev")
  let us = build(n, Nil)
  bench_reset_stats()
  let us2 = inc_all(us)
  bench_report_stats(l0)
  let vs = build(n, Nil)
  bench_reset_stats()
  let vs2 = rev(vs, Nil)
  bench_report_stats(l1)
  println("fbip = {sum(us2, 0)} {sum(vs2, 0)}")
}

// An abort mid-map leaves the list under construction well formed (its
// hole NULL); the handler drops it.
fn bailed(k: Int) -> Unit ! Console {
  let r = handle list::map(build(k, Nil), fn(x) { if x == 7 { bail(x) } else { x } }) {
    bail(v) => Cons(v * 100, Nil),
  }
  println("bailed = {sum(r, 0)}")
}

fn main() -> Unit ! {Console, RuntimeStats} {
  let n = NNN
  lists(n)
  shared()
  spines(n)
  fbip(n)
  bailed(BAIL)
}
"#;

#[test]
fn trmc_map_filter_append_reuse_unique_cells_in_constant_stack() {
    let t = Temp::new("trmc");
    let small = t.file("trmc_small.ker", &TRMC.replace("NNN", "10").replace("BAIL", "10"));
    let (out, _, _) = same(&small, 0);
    assert_eq!(out, "map/filter/append = 66\nshared: orig = 15 doubled = 30\nspine = 110\nfbip = 65 55\nbailed = 700\n");

    let n: i64 = 1_000_000;
    let big = t.file("trmc_big.ker", &TRMC.replace("NNN", &n.to_string()).replace("BAIL", "100000"));
    let (code, out, err) = native_1mib(&big, "cc", "0", true);
    assert_eq!(code, 0, "{out}\n{err}");
    let want_sum = n / 2 * (n / 2 + 1) * 2 + 6; // multiples of 4 up to 2n, then 1 + 2 + 3
    assert_eq!(
        program_output(&out),
        format!("map/filter/append = {want_sum}\nshared: orig = 15 doubled = 30\nspine = {}\nfbip = {} {}\nbailed = 700\n", n * (n + 1), n * (n + 1) / 2 + n, n * (n + 1) / 2)
    );
    // Unique input: every surviving cell is reused in place and nothing is
    // allocated. `filter` keeps half the cells (and frees the rest);
    // `append` rebuilds the first list's cells and shares the second.
    for (label, reused) in [("map", n), ("filter", n / 2), ("append", n / 2), ("spine", n), ("fbip_map", n), ("fbip_rev", n)] {
        let s = stats(&out, label);
        assert_eq!((s["allocs"], s["adt_reuses"]), (0, reused), "{label}: {s:?}");
    }
    // Shared input: fresh cells, original intact (checked by the output).
    let s = stats(&out, "shared");
    assert_eq!((s["allocs"], s["adt_reuses"]), (5, 0), "shared: {s:?}");
    assert_eq!(stats(&out, "exit")["live_bytes"], 0, "{out}");
    // And with every compiler and optimization level.
    deep_everywhere(&big, &program_output(&out));
}

const BORROW: &str = r#"use std::list::{List, Cons, Nil}

type Tree = Leaf | Node(Tree, Int, Tree)

fn sum_list(xs: List[Int], acc: Int) -> Int {
  match xs { Nil => acc, Cons(x, r) => sum_list(r, acc + x) }
}

fn len_list(xs: List[Int]) -> Int {
  match xs { Nil => 0, Cons(_, r) => 1 + len_list(r) }
}

fn tree_sum(t: Tree) -> Int {
  match t { Leaf => 0, Node(l, v, r) => tree_sum(l) + v + tree_sum(r) }
}

fn build(n: Int, acc: List[Int]) -> List[Int] = if n == 0 { acc } else { build(n - 1, Cons(n, acc)) }

fn tree(d: Int) -> Tree = if d == 0 { Leaf } else { Node(tree(d - 1), d, tree(d - 1)) }

fn main() -> Unit ! Console {
  let xs = build(1000, Nil)
  let t = tree(10)
  // `xs` and `t` are still used after each traversal: borrowed, not moved.
  println("{sum_list(xs, 0)} {len_list(xs)} {tree_sum(t)} {sum_list(xs, 1)} {tree_sum(t)}")
}
"#;

#[test]
fn borrow_inference_traverses_without_reference_counting() {
    use ker::lir::{Mode, Op};
    let t = Temp::new("borrow");
    let f = t.file("borrow.ker", BORROW);
    let (out, _, _) = same(&f, 0);
    assert_eq!(out, "500500 1000 2036 500501 2036\n");

    let c = ker::driver::check_str("borrow.ker", BORROW);
    assert!(c.ok(), "{}", c.render());
    let program = ker::lower::lower_program(&c).unwrap();
    let lowered = ker::lower_mir::lower_core_to_mir_full(&program, &ker::native::NativeOptions::default()).unwrap();
    let lir = ker::lower_lir::lower_mir_to_lir(&lowered.mir).unwrap();
    for name in ["sum_list", "len_list", "tree_sum"] {
        let (_, fun) = lir
            .funcs
            .iter()
            .find(|(s, _)| s.2.path.last().is_some_and(|p| p.ends_with(name)))
            .unwrap_or_else(|| panic!("no LIR function `{name}`"));
        let sig = &lir.sigs[fun.sig.index()];
        assert_eq!(sig.params[0].mode, Mode::Borrowed, "{name}: traversed parameter not inferred borrowed: {sig:?}");
        let rc_ops = fun.blocks.iter().flat_map(|b| &b.insts).filter(|(_, op, _)| matches!(op, Op::Dup(_) | Op::Drop(_))).count();
        assert_eq!(rc_ops, 0, "{name}: {rc_ops} dup/drop ops remain");
    }
}

/// Runs `file` natively at `--opt 2` (no sanitizers) and returns stdout.
fn bench_run(file: &Path) -> String {
    let o = ker(&["run", "--native-only", "--opt", "2", "--stats"], file);
    let (out, err) = (text(&o.stdout), text(&o.stderr));
    assert_eq!(o.status.code(), Some(0), "{}: {out}\n{err}", file.display());
    out
}

/// The `key=value` integer fields of the output line starting with `head`.
fn fields(out: &str, head: &str) -> BTreeMap<String, i64> {
    let line = out.lines().find(|l| l.starts_with(head)).unwrap_or_else(|| panic!("no `{head}` line in:\n{out}"));
    line.split_whitespace().filter_map(|kv| kv.split_once('=')).filter_map(|(k, v)| Some((k.to_string(), v.parse().ok()?))).collect()
}

const TAIL_BENCH: &str = r#"effect Counter { tick() -> Int }

fn spin(i: Int, n: Int) -> Int ! Counter =
  if i == n { tick() } else { let _ = tick(); spin(i + 1, n) }

fn run(n: Int) -> Int {
  handle spin(1, n) state s = 0 {
    return(v) => v,
    tick() => {
      s = s + 1
      resume(s)
    },
  }
}

fn reps(k: Int, n: Int, acc: Int) -> Int = if k == 0 { acc } else { reps(k - 1, n, acc + run(n)) }

fn main() -> Unit ! {Console, Clock} {
  let n = 1000000
  let _ = run(n)
  let t0 = now_ms()
  let r = reps(20, n, 0)
  let t1 = now_ms()
  println("tail ms20={t1 - t0} r={r}")
}
"#;

const ONCE_MANY_BENCH: &str = r#"effect Ask { ctl ask() -> Int }
effect Flip { multi flip() -> Bool }

// `depth` frames between the handler and the perform: the captured
// continuation spans all of them.
fn deep_ask(d: Int) -> Int ! Ask = if d == 0 { ask() } else { 1 + deep_ask(d - 1) }
fn deep_flip(d: Int) -> Int ! Flip = if d == 0 { if flip() { 1 } else { 2 } } else { 1 + deep_flip(d - 1) }

fn once(d: Int) -> Int {
  handle deep_ask(d) { ask() => resume(1) + 1 }
}

fn many(d: Int) -> Int {
  handle deep_flip(d) { flip() => resume(true) + resume(false) }
}

fn once_loop(k: Int, d: Int, acc: Int) -> Int = if k == 0 { acc } else { once_loop(k - 1, d, acc + once(d)) }
fn many_loop(k: Int, d: Int, acc: Int) -> Int = if k == 0 { acc } else { many_loop(k - 1, d, acc + many(d)) }

fn bench(name: String, k: Int, d: Int, multi: Bool) -> Unit ! {Console, Clock} {
  let t0 = now_ms()
  let chk = if multi { many_loop(k, d, 0) } else { once_loop(k, d, 0) }
  let t1 = now_ms()
  println("{name} ops={k} ms={t1 - t0} chk={chk}")
}

fn main() -> Unit ! {Console, Clock} {
  bench("once_d1", 1000000, 1, false)
  bench("once_d32", 200000, 32, false)
  bench("many_d1", 300000, 1, true)
  bench("many_d32", 30000, 32, true)
}
"#;

#[test]
fn effect_throughput_tail_once_and_many() {
    let t = Temp::new("bench");
    // Tail: a 1,000,000-step `State` loop. Best of several runs of 20
    // loops each (the clock has millisecond resolution).
    let f = t.file("tail.ker", TAIL_BENCH);
    let mut best = i64::MAX;
    for _ in 0..7 {
        let out = bench_run(&f);
        let l = fields(&out, "tail ");
        assert_eq!(l["r"], 20_000_000, "{out}");
        assert_eq!(cont_allocs(&out), 0, "a tail-resumptive handler captured a continuation:\n{out}");
        best = best.min(l["ms20"]);
    }
    let per_loop_us = best * 1000 / 20;
    println!("bench tail_state_1m: {per_loop_us} us per 1,000,000 steps ({} ns/op, best of 7)", per_loop_us / 1000);
    assert!(per_loop_us <= 1500, "Tail 1M-step State loop took {per_loop_us} us (> 1.5 ms)");

    // Once (`ctl`) and Many (`multi`) at call depth 1 and 32.
    let f = t.file("once_many.ker", ONCE_MANY_BENCH);
    let out = bench_run(&f);
    assert!(cont_allocs(&out) > 0, "Once/Many captured no continuations:\n{out}");
    for (name, ops, d, multi) in [("once_d1", 1_000_000, 1, false), ("once_d32", 200_000, 32, false), ("many_d1", 300_000, 1, true), ("many_d32", 30_000, 32, true)] {
        let l = fields(&out, &format!("{name} "));
        // once: (depth + 1) + 1 per op; many: (depth + 1) + (depth + 2).
        let want = if multi { ops * (2 * d + 3) } else { ops * (d + 2) };
        assert_eq!(l["chk"], want, "{name}: {out}");
        let ms = l["ms"].max(1);
        let ops_per_sec = ops * 1000 / ms;
        println!("bench {name}: {ops} ops in {} ms = {ops_per_sec} ops/sec, {} ns/op", l["ms"], ms * 1_000_000 / ops);
        // Sanity bound only (machines vary): far below what any build manages.
        assert!(ops_per_sec >= 20_000, "{name}: {ops_per_sec} ops/sec");
    }
}
