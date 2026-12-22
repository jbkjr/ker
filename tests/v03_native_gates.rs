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

#[test]
fn trmc_preserves_evaluation_order_at_a_trap() {
    let t = Temp::new("trmc_order");
    let src = r#"use std::list::{List, Cons, Nil}

@tco
fn build(n: Int) -> List[Int] ! Console {
  println("enter {n}")
  if n == 0 { Nil } else { Cons(int::quot(12, n - 2), build(n - 1)) }
}

fn main() ! Console { println(show(build(4))) }
"#;
    // The head traps with two cells already linked. No deeper call runs.
    let (out, _, err) = same(&t.file("before.ker", src), 3);
    assert_eq!(out, "enter 4\nenter 3\nenter 2\n");
    assert!(err.contains("division by zero"), "{err}");

    // Moving the division after the call disqualifies the rewrite. Even
    // though its result is stored in the same field, the descent must finish.
    let after = src.replace("@tco", "").replace(
        "Cons(int::quot(12, n - 2), build(n - 1))",
        "\n    let rest = build(n - 1)\n    Cons(int::quot(12, n - 2), rest)\n  ",
    );
    let (out, _, err) = same(&t.file("after.ker", &after), 3);
    assert_eq!(out, "enter 4\nenter 3\nenter 2\nenter 1\nenter 0\n");
    assert!(err.contains("division by zero"), "{err}");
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
    let max_us = if std::env::var_os("CI").is_some() { 6000 } else { 1500 };
    assert!(per_loop_us <= max_us, "Tail 1M-step State loop took {per_loop_us} us (> {max_us} us)");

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

// ---------------------------------------------------------------------------
// v0.3-rc2 audit fixes (the Neon static and Fable runtime audits): one
// reproducer per finding, kept in `tests/rc2/`.

fn rc2(name: &str) -> PathBuf {
    root().join("tests/rc2").join(format!("{name}.ker"))
}

/// `ker check --json`: exit code and the diagnostic codes reported.
fn check_codes(file: &Path) -> (i32, Vec<String>) {
    let o = ker(&["check", "--json"], file);
    let out = text(&o.stdout) + &text(&o.stderr);
    let mut codes: Vec<String> = out
        .split("\"code\"")
        .skip(1)
        .filter_map(|r| {
            let r = r.trim_start().strip_prefix(':')?.trim_start().strip_prefix('"')?;
            Some(r.split('"').next()?.to_string())
        })
        .collect();
    codes.sort();
    codes.dedup();
    (o.status.code().unwrap_or(-1), codes)
}

/// Each program prints the same on both back ends (exit 0, ASan/UBSan
/// clean, native heap empty at exit).
fn all_same(names: &[&str]) {
    for name in names {
        same(&rc2(name), 0);
    }
}

/// Runs `file` natively in a 1 MiB stack, with `cc` at `-O0` and `-O2`
/// under ASan and with GNU GCC at `-O2` when one is installed: exit 0,
/// output `want`, an empty heap and no continuation allocated.
fn deep_1mib(file: &Path, want: &str) {
    for (cc, opt, asan) in compilers().into_iter().flat_map(|cc| if cc == "cc" { vec![(cc, "0", true), (cc, "2", true)] } else { vec![(cc, "2", false)] }) {
        let (code, out, err) = native_1mib(file, cc, opt, asan);
        let tag = format!("{} [{cc} -O{opt} asan={asan}]", file.display());
        assert_eq!(code, 0, "{tag}: exit {code}\n{out}\n{err}");
        assert_eq!(program_output(&out), want, "{tag}");
        let s = stats(&out, "exit");
        assert_eq!(s["live_bytes"], 0, "{tag}: leaked\n{out}");
        assert_eq!(s["continuation_allocs"], 0, "{tag}: captured a continuation\n{out}");
    }
}

/// Neon BLOCKER (`kt_trap` use after free), Fable H4 (a `Never` path in a
/// clause) and the handler-state write rule: traps tear down, and a throw
/// out of a tail clause leaves the handler state as it was.
#[test]
fn rc2_trap_teardown_and_never_paths() {
    all_same(&["e10_ic_shadow", "e11_clause_never_state", "e12_n100", "e14b_no_never", "e14c_abort_path"]);
    // A trap after a resume that wrote the state: exit 3 on both.
    same(&rc2("e13_trap_resume_state_uaf"), 3);
}

/// Fable H4: a tail clause with an abortive path runs as a direct call
/// (no continuation) in constant stack, for a million performs and for a
/// hundred thousand throws out of a `finally` handler.
#[test]
fn rc2_never_path_clauses_run_deep_in_one_mib() {
    deep_1mib(&rc2("e14_never_path_clause_stack"), "small = Ok(65)\nbig = Ok(1000003)\n");
    deep_1mib(
        &rc2("e12_n100000"),
        "fin len=7\na = Err(\"thrown at 7 len=8\")\nfin len=99999\nb = Err(\"thrown at 99999 len=100000\")\n",
    );
}

/// Fable H1: borrow inference never lends a value across a perform, an
/// invoke or a handled body that may yield, including through a type
/// parameter; Fable M1: an `@fbip(0)` function after a `multi` resume is
/// still correct.
#[test]
fn rc2_borrow_inference_shapes() {
    all_same(&[
        "min25",
        "min_H1a_perform_heap_arg",
        "min_H1b_console_walk",
        "min_H1c_lend_across_invoke",
        "min_H1d_handle_body_yield",
        "min_H1e_var",
        "min_H1f_effectful_closure",
        "min_H1g_parametric",
        "min_M1_fbip_multishot_alloc",
    ]);
}

/// Neon BLOCKER-1 (`finally` and continuations that may yield) and
/// BLOCKER-2 (a dropped continuation unwinds its `finally` frames once).
#[test]
fn rc2_finally_and_dropped_continuations() {
    all_same(&["n_b1a2", "n_b1a3", "n_b1b2", "n_b1b3", "n_b2a", "n_b2a2", "n_b2a3", "n_b2b", "n_b2b2"]);
    // A `finally` that resumes more than once, or a one-shot region that
    // performs a `multi` operation: rejected statically.
    for name in ["n_b1a", "n_b1b"] {
        let (code, codes) = check_codes(&rc2(name));
        assert_eq!((code, codes), (1, vec!["E_NOT_ONESHOT".to_string()]), "{name}");
    }
}

/// Neon HIGH-1/HIGH-2 and Fable H2: continuations stored in arrays, dicts,
/// variants and tuples, and one escaping its handler.
#[test]
fn rc2_continuations_in_containers() {
    all_same(&["n_h1", "n_h2", "n_h2d", "n_h2e", "n_h2f", "n_h2g", "min_multi_escape"]);
}

/// Statically refused natively, run by the evaluator: a `finally` clause
/// that may capture a continuation.
#[test]
fn rc2_documented_native_refusals() {
    let f = rc2("n_b1c");
    let (ec, _, ee) = eval(&f);
    assert_eq!(ec, 0, "eval\n{ee}");
    let o = ker(&["run", "--native-only"], &f);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stderr).contains("E_NATIVE_UNSUPPORTED"), "{}", text(&o.stderr));
}

/// Neon HIGH-3: a function value called in the body of a handler with
/// `finally` must be one-shot, wherever the value comes from (a parameter
/// called before the region, a tuple field, a higher-order call). An
/// unannotated function closes its row (as in any one-shot region); a
/// `where OneShot[e]` given keeps it polymorphic.
#[test]
fn rc2_oneshot_holes_are_closed() {
    for (name, want) in [("n_h3b", "E_UNHANDLED_EFFECT"), ("n_h3c", "E_UNHANDLED_EFFECT"), ("n_h3d", "E_UNHANDLED_EFFECT"), ("n_h3e", "E_NOT_ONESHOT")] {
        let (code, codes) = check_codes(&rc2(name));
        assert_eq!((code, codes), (1, vec![want.to_string()]), "{name}");
    }
    let (out, _, _) = same(&rc2("oneshot_where_given"), 0);
    assert_eq!(out, "fin\n1\n");
}

/// Fable H3: a `ctl` generator resuming through a tail closure runs in
/// constant C stack (a million yields in 1 MiB, no continuation).
#[test]
fn rc2_tail_closure_resume_runs_in_constant_stack() {
    deep_1mib(&rc2("min_gen_stack"), "1000000\n");
    deep_1mib(&rc2("g5_09_generator_general_1e6"), "2997\n2999997\n");
}

/// Fable H5 / Neon `@tco` findings: what `@tco` rejects (a `return` under
/// `ensures` or a lambda, TRMC through a mutual call), what it accepts
/// (local `fn`s and pipes), and what the back end's check adds.
#[test]
fn rc2_tco_checker_boundaries() {
    for name in ["a03_return_ensures", "a04_mutual_trmc", "a06_lambda_return"] {
        let (code, codes) = check_codes(&rc2(name));
        assert_eq!((code, codes), (1, vec!["E_TCO".to_string()]), "{name}");
    }
    for name in ["a15_local_fn_false_pos", "a15b_local_fn_unannotated", "a16_pipe_false_pos", "c07_nine_args", "c08_struct_arg_indirect", "a05_ctl_self_tail", "tco_loop_over_aborting_clause"] {
        let (code, codes) = check_codes(&rc2(name));
        assert_eq!((code, codes), (0, vec![]), "{name}");
    }
    all_same(&["a15_local_fn_false_pos", "a15b_local_fn_unannotated", "c07_nine_args", "c08_struct_arg_indirect", "a05_ctl_self_tail", "tco_loop_over_aborting_clause"]);
    // A mutual cycle of `@fbip(0)` functions is not compiled as a loop:
    // `ker check` and the native build both report `E_TCO`.
    for name in ["a14_fbip_unique_mutual", "a14b_fbip_unique_mutual_10m"] {
        let f = rc2(name);
        let (code, codes) = check_codes(&f);
        assert_eq!((code, codes), (1, vec!["E_TCO".to_string()]), "{name}");
        let o = ker(&["run", "--native-only"], &f);
        assert_eq!(o.status.code(), Some(1), "{name}");
        assert!(text(&o.stderr).contains("E_TCO"), "{name}: {}", text(&o.stderr));
    }
}

/// Fable H5: `@tco` programs that used C stack per step now run ten
/// million steps in 1 MiB: a local `fn` in the cycle, a pipe, a borrowed
/// parameter given an owned argument (a17, a18), indirect tail calls with
/// nine arguments or a struct or tuple argument, and `list::len`.
#[test]
fn rc2_tco_runs_in_one_mib() {
    for (name, want) in [
        ("a15c_local_fn_10m", "r = 10\nr = 10000000\n"),
        ("a16_pipe_false_pos", "r = 0\n"),
        ("a17_borrowed_param_breaks_tco", "r = 15\nr = 1000\n"),
        ("a18_borrowed_self_tco", "r = 0 11\nr = 1\n"),
        ("c07b_nine_args_10m", "r = 10\nr = 10000000\n"),
        ("c08a_struct_only", "r = 5005\nr = 45045\n"),
        ("c08b_tuple_only", "r = 10\nr = 10000000\n"),
        ("min_L1_list_len_opt0", "1000000\n"),
    ] {
        deep_1mib(&rc2(name), want);
    }
}

/// A large mutual tail cycle (`m` members, each a match of eight arms
/// with tail calls), `@tco` on its first member.
fn big_scc(m: usize, steps: u64) -> String {
    let mut out = vec![format!("// A mutual tail cycle of {m} members.")];
    for i in 0..m {
        if i == 0 {
            out.push("@tco".into());
        }
        out.push(format!("fn g{i}(n: Int, a: Int, c: Int) -> Int {{"));
        out.push(format!("  if n == 0 {{ a * 1000 + c % 1000 + {i} }} else {{ match n % 8 {{"));
        for k in 0..8 {
            let tgt = (i * 7 + k * 3 + 1) % m;
            out.push(format!(
                "    {k} => {{ let b = (a * {} + {i}) % 1000003; if b % 2 == 0 {{ g{tgt}(n - 1, b + 1, c) }} else {{ g{}(n - 1, b, c + 1) }} }},",
                k + 3,
                (tgt + 1) % m
            ));
        }
        out.push(format!("    _ => g{}(n - 1, a, c),", (i + 1) % m));
        out.push("  } }".into());
        out.push("}".into());
    }
    out.push("fn main() ! Console {".into());
    out.push("  println(\"small = {g0(100, 1, 0)}\")".into());
    out.push(format!("  println(\"big = {{g0({steps}, 1, 0)}}\")"));
    out.push("}".into());
    out.join("\n") + "\n"
}

/// Fable H5 (SCC frame bloat): a 60-member tail cycle is not merged into
/// one huge function but runs through the trampoline, ten million steps
/// in 1 MiB, and `ker check` accepts its `@tco`. A smaller effectful cycle
/// (h01) is not merged either, so a handler that recurses through it ten
/// levels deep fits in 1 MiB everywhere, and 300 levels at `-O2`.
#[test]
fn rc2_large_tail_cycles_fit_one_mib() {
    let t = Temp::new("rc2-scc");
    let f = t.file("big_scc_60.ker", &big_scc(60, 10_000_000));
    let (code, codes) = check_codes(&f);
    assert_eq!((code, codes), (0, vec![]));
    deep_1mib(&f, "small = 773693058\nbig = 401019194\n");

    let src = std::fs::read_to_string(rc2("h01_merged_frame_bloat")).unwrap();
    let lines = "  println(\"d=10: {go(1, 10)}\")\n  println(\"d=300: {go(1, 300)}\")\n  println(\"d=2000: {go(1, 2000)}\")\n";
    assert!(src.contains(lines));
    let line = "f4 st=5 a1=s a4=4 a2=[1] a0=false a3=s";
    let d10 = t.file("h01_d10.ker", &src.replace(lines, "  println(\"d=10: {go(1, 10)}\")\n"));
    deep_1mib(&d10, &format!("d=10: {line}\n"));
    let d300 = t.file("h01_d300.ker", &src.replace(lines, "  println(\"d=300: {go(1, 300)}\")\n"));
    for cc in compilers() {
        let (code, out, err) = native_1mib(&d300, cc, "2", false);
        assert_eq!(code, 0, "h01 d=300 [{cc}]: {out}\n{err}");
        assert_eq!(program_output(&out), format!("d=300: {line}\n"), "h01 d=300 [{cc}]");
        assert_eq!(stats(&out, "exit")["live_bytes"], 0, "h01 d=300 [{cc}]");
    }
}

// ---------------------------------------------------------------------------
// v0.3-rc3: Fable's rc2 re-audit.

fn rc3(name: &str) -> PathBuf {
    root().join("tests/rc3").join(format!("{name}.ker"))
}

/// Fable rc2 BLOCKER: a clause holding its own continuation (which owns a
/// `finally`) performs an outer `ctl` operation whose clause drops its
/// continuation; cancelling that chain reaches the inner clause's end, so
/// the `finally` runs exactly once (a plain clause through a helper, a
/// `ctl` clause, a thousand times in a loop, and with the outer clause
/// aborting, throwing or adding a `finally` of its own).
#[test]
fn rc3_dropped_continuation_runs_nested_clause_finally() {
    for (name, want) in [
        ("min_tail_yield_drop_finally", "fin\nr=-1\n"),
        ("min_nested_k_drop_finally", "fin\nr=-1\n"),
        ("v_loop_count", "fins=1000\n"),
        ("v_abort_outer", "fin\nr=70\n"),
        ("v_throw_outer", "fin\nr=Err(\"boom\")\n"),
        ("v_nested_with_direct_finally", "fin\nouter fin\nr=-1\n"),
    ] {
        let (out, _, _) = same(&rc3(name), 0);
        assert_eq!(out, want, "{name}");
    }
}

/// The rc2 audit's generator (`gen_n2.py`): nested `ctl` clauses, each
/// holding its own continuation (with a `finally` in the innermost body)
/// while it performs the next outer operation, directly or through a
/// helper, in tail or non-tail position; the outermost clause drops,
/// aborts, throws or resumes. All 75 variants agree with the evaluator.
fn gen_n2(depth: usize, mode: &str, direct_fin: bool, via_helper: bool, post: bool) -> String {
    let effs: Vec<String> = (0..=depth).map(|i| format!("effect E{i} {{ ctl e{i}(x: Int) -> Int }}")).collect();
    let helpers: Vec<String> = (0..=depth).map(|i| format!("fn h{i}(x: Int) -> Int ! E{i} {{ e{i}(x) }}")).collect();
    let mut body = format!("handle {{ let xs = [1, 2]; e{depth}(1) + len(xs) }} {{ finally => println(\"fin body\") }}");
    for i in (1..=depth).rev() {
        let call = if via_helper { format!("h{}(x + {i})", i - 1) } else { format!("e{}(x + {i})", i - 1) };
        let clause = if post {
            format!("{{ let z = {call}; let r = resume(z); println(\"post {i} r={{r}}\"); r + 1 }}")
        } else {
            format!("{{ let z = {call}; resume(z) }}")
        };
        body = format!("handle {{ {body} }} {{ return(v) => v, e{i}(x) => {clause} }}");
    }
    if direct_fin {
        body = format!("handle {{ {body} }} {{ finally => println(\"fin direct\") }}");
    }
    let outer = match mode {
        "drop" => "0 - 1",
        "abort" => "stop(7)",
        "throw" => "throw(\"t\")",
        "resume" => "{ let r = resume(x * 10); r + 1000 }",
        _ => "len([x, x])",
    };
    format!(
        "{}\neffect Stop {{ stop(x: Int) -> Never }}\n{}\nfn run() -> Int ! {{Console, Throw[String]}} {{\n  handle {{\n    handle {{\n      {body}\n    }} {{\n      return(v) => v,\n      e0(x) => if x < 0 {{ resume(x) }} else {{ {outer} }},\n    }}\n  }} {{ stop(n) => n * 100 }}\n}}\nfn main() -> Unit ! Console {{\n  let r = {{ with attempt()\n    run() }}\n  println(\"r={{r}}\")\n}}\n",
        effs.join("\n"),
        helpers.join("\n")
    )
}

#[test]
fn rc3_nested_clause_continuations_generator_75_of_75() {
    let t = Temp::new("rc3-gen-n2");
    let mut files = Vec::new();
    for depth in [1, 2, 3] {
        for mode in ["drop", "abort", "throw", "resume", "dropheap"] {
            for (df, vh, post) in [(false, false, false), (false, false, true), (false, true, false), (false, true, true), (true, false, false)] {
                let name = format!("n_d{depth}_{mode}_{}_{}_{}", if df { "df" } else { "nf" }, if vh { "vh" } else { "dir" }, if post { "post" } else { "tail" });
                files.push(t.file(&format!("{name}.ker"), &gen_n2(depth, mode, df, vh, post)));
            }
        }
    }
    assert_eq!(files.len(), 75);
    std::thread::scope(|s| {
        for chunk in files.chunks(10) {
            s.spawn(move || {
                for f in chunk {
                    let (out, _, _) = same(f, 0);
                    assert!(out.contains("fin body"), "{}: the innermost finally did not run:\n{out}", f.display());
                }
            });
        }
    });
}

/// Runs `file` natively in a 1 MiB stack like [`deep_1mib`], expecting the
/// evaluator's output (a program may capture continuations elsewhere).
fn deep_1mib_like_eval(file: &Path) {
    let (ec, want, ee) = eval(file);
    assert_eq!(ec, 0, "{}: eval\n{ee}", file.display());
    for (cc, opt, asan) in compilers().into_iter().flat_map(|cc| if cc == "cc" { vec![(cc, "0", true), (cc, "2", true)] } else { vec![(cc, "2", false)] }) {
        let (code, out, err) = native_1mib(file, cc, opt, asan);
        let tag = format!("{} [{cc} -O{opt} asan={asan}]", file.display());
        assert_eq!(code, 0, "{tag}: exit {code}\n{out}\n{err}");
        assert_eq!(program_output(&out), want, "{tag}");
        assert_eq!(stats(&out, "exit")["live_bytes"], 0, "{tag}: leaked\n{out}");
    }
}

/// Fable rc2 H1: an `@tco` cycle whose member has a TRMC self call: the
/// member joins the trampoline and gives its self loop up, so that call is
/// plain C recursion (p01's is rare enough to fit 1 MiB, rc4's c01 is not).
/// Since rc4 (Fable rc3 H2) both `ker check` and the build report `E_TCO`
/// (see `rc4_tco_cycle_member_with_a_degraded_trmc_call`). H2: an unrelated
/// `multi` handler no longer turns frames on for an aborting indirect tail
/// cycle that cannot yield. M2: an indirect tail cycle passes 64 user
/// arguments.
#[test]
fn rc3_tail_cycles_trmc_member_unrelated_multi_and_64_args() {
    for name in ["q07_abort_cycle_with_unrelated_multi", "q04_64_user_args"] {
        let (code, codes) = check_codes(&rc3(name));
        assert_eq!((code, codes), (0, vec![]), "{name}");
    }
    assert_tco_rejected(&rc3("p01_tramp_trmc_member"));
    deep_1mib_like_eval(&rc3("q07_abort_cycle_with_unrelated_multi"));
    // q04's 62-value interpolation has a frame bound (from its C text)
    // too large for the sanitizer margin in 1 MiB, as with h01 at d=300:
    // 1 MiB without the sanitizers, and a million steps under them on the
    // default stack (native and eval agree, no leak).
    let q04 = rc3("q04_64_user_args");
    let (_, want, _) = eval(&q04);
    for cc in compilers() {
        let (code, out, err) = native_1mib(&q04, cc, "2", false);
        assert_eq!(code, 0, "q04 [{cc}]: {out}\n{err}");
        assert_eq!(program_output(&out), want, "q04 [{cc}]");
        assert_eq!(stats(&out, "exit")["live_bytes"], 0, "q04 [{cc}]");
    }
    same(&q04, 0);
    let (out, _, _) = same(&rc3("q07_abort_cycle_with_unrelated_multi"), 0);
    assert_eq!(out, "u = 3\n0\n0\n0\n");
}

/// Fable rc2 H1 (the checker half): a tail call between `@tco` cycle
/// members is accepted only when both ends run through the trampoline, so
/// no accepted `@tco` call falls back to C recursion. Here the callee is
/// out of the trampoline (it needs continuation frames), so the native
/// build reports `E_TCO` instead of overflowing.
#[test]
fn rc3_tco_rejects_a_trampoline_callee_outside_the_trampoline() {
    let t = Temp::new("rc3-tco-callee");
    let f = t.file(
        "callee_frames.ker",
        r#"effect C { ctl c(x: Int) -> Int }

@tco
fn f(n: Int, a: Int) -> Int ! C {
  if n <= 0 { a } else if n % 2 == 0 { g(n - 1, a + c(1)) } else { h(n - 1, a + 1) }
}
fn h(n: Int, a: Int) -> Int ! C { if n <= 0 { a } else { f(n - 1, a) } }
fn g(n: Int, a: Int) -> Int ! C { f(n - 1, a + c(0)) }

fn main() ! Console {
  let r = handle f(100, 0) { c(x) => resume(x) + 0 }
  println("{r}")
}
"#,
    );
    let (ec, eo, ee) = eval(&f);
    assert_eq!(ec, 0, "{eo}{ee}");
    let o = ker(&["run", "--native-only"], &f);
    let err = text(&o.stderr);
    if o.status.code() == Some(1) {
        assert!(err.contains("E_TCO"), "{err}");
    } else {
        // Accepted: then it must have run like the evaluator.
        assert_eq!(o.status.code(), Some(0), "{err}");
        assert_eq!(program_output(&text(&o.stdout)), eo);
    }
}

/// Fable rc2 M1: a `finally` that calls a closure that cannot yield (no
/// value of its type may capture a continuation) compiles natively again,
/// even with a capturing clause in the program; one that can (`n_b1c`, or a
/// `finally` that performs a `ctl` operation) is still refused. L2: the
/// refusal of a `finally`-only handler names its enclosing function as such.
#[test]
fn rc3_finally_calling_a_non_yielding_closure() {
    let (out, _, _) = same(&rc3("r41_metered_cleanup_capturing"), 0);
    assert_eq!(out, "asked\ncleanup 1\n-1\n");
    let (out, _, _) = same(&rc3("r32_fin_closure_direct_drop"), 0);
    assert_eq!(out, "fin\n2\n");
    let f = rc3("t01_closure_finally_cross");
    let (ec, _, ee) = eval(&f);
    assert_eq!(ec, 0, "{ee}");
    let o = ker(&["run", "--native-only"], &f);
    assert_eq!(o.status.code(), Some(1));
    let err = text(&o.stderr);
    assert!(err.contains("a `finally` clause of a handler in `main` may capture a continuation"), "{err}");
    assert!(!err.contains("the `main` handler"), "{err}");
    let o = ker(&["run", "--native-only"], &rc2("n_b1c"));
    assert!(text(&o.stderr).contains("a `finally` clause of the `Nop` handler"), "{}", text(&o.stderr));
}

// ---------------------------------------------------------------------------
// v0.3-rc4: Fable's rc3 re-audit.

fn rc4(name: &str) -> PathBuf {
    root().join("tests/rc4").join(format!("{name}.ker"))
}

/// `ker check` and `ker build` both reject `file` with `E_TCO` (and only
/// that).
fn assert_tco_rejected(file: &Path) {
    let d = file.display();
    let (code, codes) = check_codes(file);
    assert_eq!((code, codes), (1, vec!["E_TCO".to_string()]), "{d}: ker check");
    let t = Temp::new("rc4-tco");
    let o = Command::new(KER).args(["build", "-o"]).arg(t.0.join("out")).arg(file).output().unwrap();
    let err = text(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "{d}: ker build\n{err}");
    assert!(err.contains("E_TCO"), "{d}: ker build\n{err}");
    assert!(!t.0.join("out").exists(), "{d}: ker build wrote an executable");
}

/// Fable rc3 H1: a `finally` that resumes a continuation whose body may
/// yield past it (directly with `resume`, through `let k = resume`, a
/// closure capturing `k`, or a plain operation whose clause calls `k`) is
/// refused natively with `E_NATIVE_UNSUPPORTED` instead of trapping at run
/// time; the evaluator runs it. One whose resumed body cannot yield (k10:
/// its only other operation drops its continuation) still compiles, as do
/// `finally` clauses calling closures that cannot yield (r41, r32).
#[test]
fn rc4_finally_resuming_a_yielding_continuation_is_refused() {
    for name in ["f1_finally_resumes_yielding_cont", "k05_fin_closure", "k12_fin_plain_op_clause_calls_k"] {
        let f = rc4(name);
        let (ec, _, ee) = eval(&f);
        assert_eq!(ec, 0, "{name}: eval\n{ee}");
        let o = ker(&["run", "--native-only"], &f);
        let err = text(&o.stderr);
        assert_eq!(o.status.code(), Some(1), "{name}: {err}");
        assert!(err.contains("E_NATIVE_UNSUPPORTED: a `finally` clause of a handler in `main` may capture a continuation"), "{name}: {err}");
        assert!(!err.contains("internal:"), "{name}: {err}");
    }
    let (out, _, _) = same(&rc4("k10_fin_normal_tdrop"), 0);
    assert_eq!(out, "r=-3\n");
    let (out, _, _) = same(&rc3("r41_metered_cleanup_capturing"), 0);
    assert_eq!(out, "asked\ncleanup 1\n-1\n");
    let (out, _, _) = same(&rc3("r32_fin_closure_direct_drop"), 0);
    assert_eq!(out, "fin\n2\n");
}

/// Fable rc3 H2: an `@tco` function whose cycle has a member with a TRMC
/// self call. Trampolined (c01, effectful) the member gives its TRMC loop
/// up; merged (c06, pure) the call lands in a copy of the member that is no
/// loop either. Either way it would be C recursion per step, so `ker check`
/// and `ker build` report `E_TCO`.
#[test]
fn rc4_tco_cycle_member_with_a_degraded_trmc_call() {
    for name in ["c01_tco_on_f_trmc_g_dense", "c06_pure_tco_f_trmc_g"] {
        assert_tco_rejected(&rc4(name));
    }
    let o = ker(&["check"], &rc4("c01_tco_on_f_trmc_g_dense"));
    let out = text(&o.stdout) + &text(&o.stderr);
    assert!(out.contains("`f` is marked `@tco`, but `g`, a function of its recursive cycle"), "{out}");
}

#[test]
fn function_values_pass_through_effect_operations_and_handler_state() {
    let t = Temp::new("fn-values-effects");
    let src = r#"
effect Send { send(f: (Int) -> Int) -> Int }
effect GetFn { get_fn() -> ((Int) -> Int) }
effect GetFnCtl { ctl get_fn_ctl() -> ((Int) -> Int) }
effect AbortFn { abort_fn(f: (Int) -> Int) -> Never }
effect CtlFn { ctl ctl_send(f: (Int) -> Int) -> ((Int) -> Int) }
effect MultiFn { multi pick(f: (Int) -> Int) -> Int }
effect SwapFn { swap(f: (Int) -> Int) -> ((Int) -> Int) }
effect MultiSwap { multi mswap(f: (Int) -> Int) -> Int }

fn inc(x: Int) -> Int { x + 1 }
fn dbl(x: Int) -> Int { x * 2 }

fn main() ! Console {
  // 1. Perform with top-level fn & capture-free lambda (tail handler).
  let r1 = handle { send(inc) + send(fn(x) { x + 10 }) } {
    send(f) => resume(f(10)),
  }

  // 2. Abortive (`-> Never`) op with top-level fn & capture-free lambda.
  let r2 = handle { abort_fn(inc); 0 } {
    abort_fn(f) => f(41),
  }
  let r2b = handle { abort_fn(fn(x) { x + 3 }); 0 } {
    abort_fn(f) => f(39),
  }

  // 3. `resume(inc)` in tail clause and LocalOnceTape (postlude) clause capturing `dbl`.
  let r3 = handle { get_fn()(5) } {
    get_fn() => resume(inc),
  }
  let r3b = handle { get_fn_ctl()(5) } {
    get_fn_ctl() => {
      let post = dbl
      let ans = resume(fn(x) { x + 2 })
      post(ans)
    }
  }

  // 4. `ctl` op taking and resuming bare functions, and returning a bare function.
  let f4 = handle {
    let g = ctl_send(inc)
    let _ = g(10)
    dbl
  } {
    ctl_send(f) => {
      let _ = f(1)
      let out = resume(dbl)
      let _ = out(2)
      inc
    }
  }
  let r4 = f4(9)

  // 5. `multi` op taking bare fn & capture-free lambda.
  let r5 = handle {
    [pick(inc) + pick(fn(x) { x + 5 })]
  } {
    pick(f) => resume(f(1)) ++ resume(f(2)),
  }

  // 6. Handler state initialized and updated with bare fn & capture-free lambda
  //    (both tail-resumptive and multi-shot `ContResumeState`).
  let r6 = handle {
    let prev = swap(dbl)
    let cur = swap(fn(x) { x + 100 })
    prev(3) + cur(3)
  } state s = inc {
    swap(next) => { let old = s; s = next; resume(old) },
  }
  let r6b = handle {
    [mswap(dbl) + mswap(inc)]
  } state s = inc {
    mswap(next) => {
      let cur = s
      s = next
      resume(cur(10)) ++ resume(next(10))
    }
  }

  // 7. Bare fn and capture-free lambda in runtime Array/Dict containers.
  let fs = [inc, fn(x) { x + 5 }]
  let r7 = fs[0](3) + fs[1](3)

  println("{r1} {r2} {r2b} {r3} {r3b} {r4} {r5} {r6} {r6b} {r7}")
}
"#;
    gate(
        &t,
        "fn_values_effects",
        src,
        "31 42 42 6 14 10 [8, 9, 9, 10] 10 [31, 22, 40, 31] 12\n",
    );
}

#[test]
fn function_values_are_closures_in_every_slot() {
    let t = Temp::new("function-values-every-slot");
    let src = r#"
effect Ask { ask() -> Int }
struct Rec { f: (Int) -> Int, n: Int }
type Op = Unary((Int) -> Int) | Binary((Int, Int) -> Int, Int)

fn inc(x: Int) -> Int { x + 1 }
fn dbl(x: Int) -> Int { x * 2 }
fn add(a: Int, b: Int) -> Int { a + b }
fn run_op(o: Op, x: Int) -> Int { match o { Unary(f) => f(x), Binary(g, y) => g(x, y) } }
fn pick() -> ((Int) -> Int) ! Ask { if ask() > 0 { inc } else { fn(x) { x } } }
fn from_return() -> (Int) -> Int {
  handle { ask() } { ask() => resume(1), return(v) => if v > 0 { dbl } else { fn(x) { x } } }
}
fn through_finally() -> (Int) -> Int { handle { inc } { ask() => resume(1), finally => { () } } }
fn apply(f: (Int) -> Int, x: Int) -> Int { f(x) }

fn main() ! Console {
  let t = (inc, 3)
  let r = Rec { f: dbl, n: 4 }
  let o = Some(inc)
  let d: Dict[String, (Int) -> Int] = ["a": dbl]
  let ops = [Unary(inc), Binary(add, 5), Unary(fn(x) { x * x })]
  var s = 0
  for op in ops { s = s + run_op(op, 7) }
  let ps = par_map([1, 2], fn(i) { if i == 1 { inc } else { fn(x) { x * 3 } } })
  let h = handle { pick() } { ask() => resume(1) }
  let a = attempt(fn() { if true { dbl } else { throw("x") } })
  let known = inc
  var acc = 0
  for i in range(0, 1000) { acc = acc + apply(if i % 2 == 0 { inc } else { dbl }, i) }
  println("{(t.0)(t.1)} {(r.f)(r.n)} {match o { Some(g) => g(1), None => 0 }} {d.get_or("a", inc)(5)} {s}")
  println("{ps[0](1)} {ps[1](1)} {h(1)} {match a { Ok(g) => g(1), Err(_) => 0 }} {from_return()(4)} {through_finally()(4)} {known(41)} {acc}")
}
"#;
    let native = gate(&t, "function_values", src, "4 8 2 10 69\n2 3 2 2 8 5 42 750000\n");
    // A named function or a capture-free lambda used as a value is an
    // immortal closure: the 1,000 function values of the loop allocate nothing.
    let allocs = stats(&native, "exit")["allocs"];
    assert!(allocs < 200, "function values must not allocate: {native}");
}

#[test]
fn a_return_as_the_tail_after_with_returns_from_the_function() {
    let t = Temp::new("with-return");
    let src = r#"
fn wrap(body: () -> Int) -> Int { body() + 100 }
fn wrap_arr(body: () -> Array[Int]) -> Array[Int] { body() ++ [99] }

fn tail_ret() -> Int {
  with wrap()
  return 7
}

fn branch_ret(flag: Bool) -> Int {
  with wrap()
  if flag { return 7 } else { 5 }
}

fn var_scope_tail_ret() -> Int {
  var x = 1
  let bump = fn() { x += 2 }
  bump()
  return x + 10
}

fn arr_tail_ret() -> Array[Int] {
  with wrap_arr()
  return [1, 2, 3]
}

// The inner block's call of its body does not re-enter the outer handler.
fn nested_with_ret() -> Int {
  with wrap()
  with wrap()
  return 11
}

fn main() ! Console {
  println("{tail_ret()} {branch_ret(true)} {branch_ret(false)} {var_scope_tail_ret()} {arr_tail_ret()} {nested_with_ret()}")
}
"#;
    gate(&t, "with_tail_ret", src, "7 7 105 13 [1, 2, 3] 11\n");
}

/// `form_indirect_tail_calls` must not apply direct tail
/// sites using pre-`compact` block/value indices after compacting closure
/// tail sites in the same function.
#[test]
fn indirect_tco_closure_and_direct_sites_in_same_fn() {
    let t = Temp::new("indirect-tco");

    // 1. Precondition-checked direct tail call alongside a closure tail call
    //    (must not substitute `v = 999999` for `u = 0` and trap inside a `total fn`).
    gate(
        &t,
        "contract",
        "total fn safe_get(i: Int, xs: Array[Int], k: total (Int) -> Int) -> Int\n\
           requires i >= 0 and i < len(xs)\n\
         {\n\
           k(xs[i])\n\
         }\n\
         total fn f(b: Bool, xs: Array[Int], k: total (Int) -> Int) -> Int\n\
           requires len(xs) > 0\n\
         {\n\
           if b {\n\
             k(99)\n\
           } else {\n\
             let u = 0\n\
             let v = 999999\n\
             let w = 1\n\
             safe_get(u, xs, k)\n\
           }\n\
         }\n\
         total fn id(x: Int) -> Int { x }\n\
         fn main() ! Console {\n\
           println(show((f(true, [42], id), f(false, [42], id))))\n\
         }\n",
        "(99, 42)\n",
    );

    // 2. Unchecked variant: must print `(99, 10)`, not `(99, 20)`.
    gate(
        &t,
        "silent_wrong_arg",
        "fn id_hof(x: Int, k: (Int) -> Int) -> Int { k(x) }\n\
         fn f(b: Bool, k: (Int) -> Int) -> Int {\n\
           if b {\n\
             k(99)\n\
           } else {\n\
             let u = 10\n\
             let v = 20\n\
             let w = 30\n\
             id_hof(u, k)\n\
           }\n\
         }\n\
         fn id(x: Int) -> Int { x }\n\
         fn main() ! Console {\n\
           println(show((f(true, id), f(false, id))))\n\
         }\n",
        "(99, 10)\n",
    );

    // 3. A stale SSA index must not fall out of the compacted value map.
    gate(
        &t,
        "stale_ssa",
        "fn hof(x: Int, k: (Int) -> a) -> a { k(x) }\n\
         fn f(b: Bool, x: Int) -> Int {\n\
           if b {\n\
             (fn(a: Int) { a + x })(1)\n\
           } else {\n\
             with w <- hof(2)\n\
             w\n\
           }\n\
         }\n\
         fn main() ! Console {\n\
           println(show((f(true, 10), f(false, 10))))\n\
         }\n",
        "(11, 2)\n",
    );

    // 4. Heap values live across both branches so hoisted drops are also exercised under ASan.
    gate(
        &t,
        "heap_values_and_drops",
        "fn hof_str(s: String, k: (String) -> String) -> String { k(s) }\n\
         fn f(b: Bool, seed: String, k: (String) -> String) -> String {\n\
           let tmp = seed ++ \"!\"\n\
           if b {\n\
             k(\"left:\" ++ tmp)\n\
           } else {\n\
             let u = \"good:\" ++ seed\n\
             let v = \"bad:\" ++ tmp\n\
             let _ = v\n\
             hof_str(u, k)\n\
           }\n\
         }\n\
         fn id_s(s: String) -> String { s }\n\
         fn main() ! Console {\n\
           println(show((f(true, \"ok\", id_s), f(false, \"ok\", id_s))))\n\
         }\n",
        "(\"left:ok!\", \"good:ok\")\n",
    );
}

/// A function with an inferred borrowed parameter may consume
/// owned results of unknown origin (direct calls, closure calls, calls taking
/// the borrowed parameter, effectful invokes/performs, globals, and rt calls)
/// while the borrowed parameter remains live.
#[test]
fn borrowed_param_consumes_owned_call_results() {
    let t = Temp::new("borrow-owned-call");

    // 1. A pure direct call `id_str(get_name())` before matching borrowed `x`.
    gate(
        &t,
        "direct_call",
        "fn get_name() -> String { \"world\" }\n\
         fn id_str(s: String) -> String { s }\n\
         fn f(x: Option[Int]) -> Int {\n\
           let _ = id_str(get_name())\n\
           match x {\n\
             Some(n) => n,\n\
             None => 0,\n\
           }\n\
         }\n\
         fn main() ! Console { println(show(f(Some(42)))) }\n",
        "42\n",
    );

    // 2. Closure call, call taking borrowed `x`, chained calls, and CFG join with literal.
    gate(
        &t,
        "closure_and_chained",
        "fn get_name() -> String { \"world\" }\n\
         fn id_str(s: String) -> String { s }\n\
         fn label(x: Option[Int]) -> String {\n\
           match x {\n\
             Some(_) => get_name(),\n\
             None => \"none\",\n\
           }\n\
         }\n\
         fn f(b: Bool, x: Option[Int], make: () -> String) -> Int {\n\
           let _ = id_str(make())\n\
           let _ = id_str(id_str(label(x)))\n\
           let joined = if b { get_name() } else { \"lit\" }\n\
           let _ = id_str(joined)\n\
           let _ = id_str(show(x))\n\
           match x {\n\
             Some(n) => n,\n\
             None => 0,\n\
           }\n\
         }\n\
         fn main() ! Console {\n\
           let mk = fn() { \"hello\" }\n\
           println(show((f(true, Some(7), mk), f(false, None, mk))))\n\
         }\n",
        "(7, 0)\n",
    );

    // 3. Effectful `Invoke` and `Perform` returning owned values, plus `Perform`
    //    consuming an owned call result while borrowed `x` is live.
    gate(
        &t,
        "effects",
        "effect Ask { ask() -> String }\n\
         effect Log { log(s: String) -> Unit }\n\
         fn get_name() -> String { \"world\" }\n\
         fn id_str(s: String) -> String { s }\n\
         fn get_eff() -> String ! {Ask} { ask() }\n\
         fn f(x: Option[Int]) -> Int ! {Ask, Log} {\n\
           let _ = id_str(ask())\n\
           let _ = id_str(get_eff())\n\
           log(get_name())\n\
           match x {\n\
             Some(n) => n,\n\
             None => 0,\n\
           }\n\
         }\n\
         fn main() ! Console {\n\
           let r = handle {\n\
             handle { f(Some(9)) } {\n\
               ask() => resume(\"asked\"),\n\
             }\n\
           } {\n\
             log(s) => { println(s); resume(()) },\n\
           }\n\
           println(show(r))\n\
         }\n",
        "world\n9\n",
    );

    // 4. Global read (including passing the exact same global as the borrowed param),
    //    `RtCall` on a borrowed projected field, and calling a borrowed projected closure
    //    with an owned call result.
    gate(
        &t,
        "global_and_projected_field",
        "type Wrap = Wrap((String) -> String)\n\
         let global_opt: Option[String] = Some(\"shared\")\n\
         fn get_global() -> Option[String] { global_opt }\n\
         fn get_name() -> String { \"world\" }\n\
         fn id_opt(o: Option[String]) -> Option[String] { o }\n\
         fn id_str(s: String) -> String { s }\n\
         fn apply_wrap(w: Wrap) -> String {\n\
           match w {\n\
             Wrap(k) => k(get_name()),\n\
           }\n\
         }\n\
         fn f(x: Option[String]) -> Int {\n\
           let _ = id_opt(global_opt)\n\
           let _ = id_opt(get_global())\n\
           match x {\n\
             Some(s) => {\n\
               let _ = id_str(s ++ \"!\")\n\
               str::char_len(s)\n\
             }\n\
             None => 0,\n\
           }\n\
         }\n\
         fn main() ! Console {\n\
           let w = Wrap(fn(s) { s ++ \"?\" })\n\
           println(show((f(global_opt), f(Some(\"abc\")), f(None), apply_wrap(w))))\n\
         }\n",
        "(6, 3, 0, \"world?\")\n",
    );

    // 5. Local struct/array mutation (`var` field + indexed element update) and
    //    pattern-matching an owned call result while a borrowed param is live
    //    (also matching on a call result).
    gate(
        &t,
        "projected_fields_of_local_and_call_results",
        "struct APod { p0: Bool, p1: U16, p2: I32 }\n\
         struct BoxRec { id: Int, label: String, nums: Array[Int], pod: APod }\n\
         fn get_opt() -> Option[String] { Some(\"hello\") }\n\
         fn get_box() -> BoxRec {\n\
           BoxRec { id: 5, label: \"box\", nums: [1, 2], pod: APod { p0: false, p1: (2 : U16), p2: (3 : I32) } }\n\
         }\n\
         fn id_str(s: String) -> String { s }\n\
         fn f(arg1: Option[Int]) -> Int {\n\
           var m3 = BoxRec { id: -17, label: \"ker\", nums: [3], pod: APod { p0: true, p1: (1 : U16), p2: (-1 : I32) } }\n\
           m3.id += -17\n\
           if len(m3.nums) > 0 { m3.nums[0] = m3.id }\n\
           var m4 = get_box()\n\
           if len(m4.nums) > 0 { m4.nums[0] = m4.id }\n\
           let _ = match get_opt() {\n\
             Some(s) => id_str(s),\n\
             None => \"\",\n\
           }\n\
           let extra = m3.nums[0] + m4.nums[0]\n\
           match arg1 {\n\
             Some(n) => n + extra,\n\
             None => extra,\n\
           }\n\
         }\n\
         fn main() ! Console {\n\
           println(show((f(Some(42)), f(None))))\n\
         }\n",
        "(13, -29)\n",
    );
}

#[test]
fn a_promoted_yield_with_more_than_eight_arguments_is_unsupported_natively() {
    let t = Temp::new("wide_yield");
    let src = r#"effect Big { big(a: Int, b: Int, c: Int, d: Int, e: Int, f: Int, g: Int, h: Int, i: Int) -> Int }
effect Pause { ctl pause(x: Int) -> Int }
fn main() ! Console {
  let r = handle {
    handle { big(1, 2, 3, 4, 5, 6, 7, 8, 9) } {
      big(a, b, c, d, e, f, g, h, i) => resume(pause(a + i) + b + c + d + e + f + g + h),
    }
  } {
    pause(x) => { let res = resume(x * 2); println("after {res}"); res + 1000 }
  }
  println(show(r))
}
"#;
    let f = t.file("wide_yield.ker", src);
    // Evaluator succeeds.
    let ev = ker(&["run", "--eval"], &f);
    assert_eq!(ev.status.code(), Some(0), "{}", text(&ev.stderr));
    assert_eq!(text(&ev.stdout), "after 55\n1055\n");
    // Native refuses it during LIR lowering (no C warnings, no runtime yield
    // arity trap) and names the operation as the program does.
    let o = ker(&["run", "--native-only"], &f);
    let err = text(&o.stderr);
    assert!(!o.status.success(), "{err}");
    assert!(
        err.contains("E_NATIVE_UNSUPPORTED") && err.contains("handler clause `Big.big` captures its continuation with more than 8 operation arguments"),
        "{err}"
    );
    assert!(!err.contains("Sym(") && !err.contains("DefPath"), "{err}");
    // So is a closure that captures an argument of an operation performed at
    // two types.
    let f = t.file(
        "two_types.ker",
        "effect A { ask(x: a) -> Int }\nfn main() ! Console {\n  println(show(handle { ask(1) + ask(\"s\") } { ask(x) => { let g = fn() { let _ = x; 3 }; resume(g()) } }))\n}\n",
    );
    let err = text(&ker(&["run", "--native-only"], &f).stderr);
    assert!(err.contains("error[E_NATIVE_UNSUPPORTED]: native lowering: a closure cannot capture a value whose type is not known here"), "{err}");
}

#[test]
fn a_promoted_yield_on_a_multi_effect_stays_multi_shot() {
    let t = Temp::new("multi_yield");
    // 1. Tail-promoted forwarding clause on a `multi` effect.
    let tail_fwd = r#"effect Flip { multi flip() -> Bool }
fn main() ! Console {
  let r = handle {
    handle { if flip() { 1 } else { 2 } } { flip() => resume(flip()) }
  } { flip() => resume(true) * 10 + resume(false) }
  println(show(r))
}
"#;
    let (out, _, _) = same(&t.file("tail.ker", tail_fwd), 0);
    assert_eq!(out, "12\n");

    // 2. Non-tail (`Once`-shape) clause on a `multi` effect re-entered by an outer `multi` op.
    let once_multi = r#"effect Flip { multi flip() -> Bool }
fn main() ! Console {
  let r = handle {
    handle { if flip() { 1 } else { 2 } } {
      flip() => {
        let b = flip()
        resume(b) + 1
      }
    }
  } { flip() => resume(true) * 10 + resume(false) }
  println(show(r))
}
"#;
    let (out, _, _) = same(&t.file("once.ker", once_multi), 0);
    assert_eq!(out, "23\n");

    // 3. `LocalOnceTape` clause on a `multi` effect promoted to `Yield` by a sibling
    //    `Yield` clause in the same handler keeps `multi: true` on both backends.
    let tape_multi = r#"effect Choice { multi flip() -> Bool, multi stop() -> Int }
fn main() ! Console {
  let r = handle {
    handle {
      if flip() { 1 } else { 2 }
    } {
      flip() => { let b = flip(); resume(b) + 10 },
      stop() => resume(0) + resume(0),
    }
  } {
    flip() => resume(true) * 100 + resume(false),
    stop() => resume(0),
  }
  println(show(r))
}
"#;
    let (out, _, _) = same(&t.file("tape_multi.ker", tape_multi), 0);
    assert_eq!(out, "1112\n");
}

#[test]
fn a_finally_throw_while_aborting_recovers_at_its_handler_which_may_yield_outward() {
    let t = Temp::new("abort_recovery");

    // 1. Clause throws "ab", inner finally throws 1 caught by H2 -> recovers 78.
    let rethrow_min = r#"effect Stop {
  ctl stop(flag: Bool) -> Int
}

fn main() ! Console {
  let out = handle {
    handle {
      handle {
        handle { let _ = stop(false); 10 } { finally => throw(1) }
      } { throw(n) => 77 + n }
    } { stop(flag) => if flag { resume(0) + 1 } else { throw("ab") } }
  } { throw(s) => 555 + len(s) }
  println(show(out))
}
"#;
    let (out, _, _) = same(&t.file("rethrow_min.ker", rethrow_min), 0);
    assert_eq!(out, "78\n");

    // 2. Nested ctl with zero throws, inner finally recovers -> 78.
    let rethrow_nested = r#"effect A { ctl a(f: Bool) -> Int }
effect B { ctl b(f: Bool) -> Int }

fn main() ! Console {
  let out = handle {
    handle {
      handle {
        handle { let _ = b(false); 10 } { finally => throw(1) }
      } { throw(n) => 77 + n }
    } { b(f) => if f { resume(0) + 1 } else { let _ = a(false); 50 } }
  } { a(f) => if f { resume(0) + 1 } else { 99 } }
  println(show(out))
}
"#;
    let (out, _, _) = same(&t.file("rethrow_nested.ker", rethrow_nested), 0);
    assert_eq!(out, "78\n");

    // 3. With H3 return clause, H3 finally, and owned heap answer/abort values (0 leaks).
    let rethrow_owned = r#"effect Stop { ctl stop(flag: Bool) -> String }

fn main() ! Console {
  let out = handle {
    let tag = "outer:" ++ "keep"
    let r = handle {
      handle {
        handle { let _ = stop(false); "body" ++ "!" } { finally => throw("inner" ++ "1") }
      } { throw(msg) => "caught:" ++ msg }
    } {
      return(x) => x ++ "+ret",
      stop(flag) => if flag { resume("ok") ++ "+1" } else { throw("ab" ++ "ort") },
      finally => println("fin3"),
    }
    tag ++ ":" ++ r
  } { throw(s) => "outer_err:" ++ s }
  println(out)
}
"#;
    let (out, _, _) = same(&t.file("rethrow_owned.ker", rethrow_owned), 0);
    assert_eq!(out, "fin3\nouter:keep:caught:inner1+ret\n");

    // 4. Inner recovery from finally yields to outer live ctl handler H4.
    let yield_min = r#"effect Outer { ctl ping() -> Int }
effect Stop { ctl stop(flag: Bool) -> Int }

fn main() ! Console {
  let out = handle {
    handle {
      handle {
        handle { let _ = stop(false); 10 } { finally => throw(1) }
      } { throw(_) => ping() + 7 }
    } { stop(flag) => if flag { resume(0) + 1 } else { 99 } }
  } { ping() => resume(100) + 1000 }
  println(show(out))
}
"#;
    let (out, _, _) = same(&t.file("yield_min.ker", yield_min), 0);
    assert_eq!(out, "1107\n");

    // 5. Across clause abort + helper function boundary + owned values + H4 cancel path.
    let yield_cross = r#"effect Outer { ctl ping(msg: String) -> String }
effect Stop { ctl stop(flag: Bool) -> String }

fn inner(do_abort: Bool) -> String ! {Outer, Throw[String]} {
  let keep = "live:" ++ "val"
  let r = handle {
    handle {
      handle { let _ = stop(false); "never" ++ "!" } { finally => throw(1) }
    } { throw(_) => ping("from_rec:" ++ "1") ++ "+rec" }
  } {
    stop(flag) => if flag { resume("ok") ++ "+1" } else if do_abort { throw("cl_ab" ++ "!") } else { "cl_ok" ++ "!" }
  }
  keep ++ ":" ++ r
}

fn main() ! Console {
  let a = handle {
    handle { inner(false) } { throw(s) => "outer_ab:" ++ s }
  } { ping(m) => "H4(" ++ resume(m ++ "+ok") ++ ")" }
  let b = handle {
    handle { inner(true) } { throw(s) => "outer_ab:" ++ s }
  } { ping(m) => "H4(" ++ resume(m ++ "+ok") ++ ")" }
  let c = handle {
    handle { inner(true) } { throw(s) => "outer_ab:" ++ s }
  } { ping(m) => "H4_cancel:" ++ m }
  println(a)
  println(b)
  println(c)
}
"#;
    let (out, _, _) = same(&t.file("yield_cross.ker", yield_cross), 0);
    assert_eq!(
        out,
        "H4(live:val:from_rec:1+ok+rec)\nH4(live:val:from_rec:1+ok+rec)\nH4_cancel:from_rec:1\n"
    );

    // 6. Normal clause exit with owned answer where inner finally aborts past H3 to H4 (0 leaks),
    //    and normal clause exit with owned answer where inner recovery yields to outer ctl H4.
    let yield_uncaught_and_owned = r#"effect Outer { ctl ping(x: Int) -> Int }
effect Stop { ctl stop(flag: Bool) -> String }

fn main() ! Console {
  let u = handle {
    handle {
      handle { let _ = stop(false); "body" ++ "!" } { finally => throw("from_fin" ++ "!") }
    } { stop(flag) => if flag { resume("ok") ++ "+1" } else { "discarded" ++ "!" } }
  } { throw(s) => "caught_outer:" ++ s }
  println(u)

  let m = handle {
    let pref = "tag:" ++ "m"
    let r = handle {
      handle {
        handle { let _ = stop(false); "never" ++ "!" } { finally => throw(1) }
      } { throw(_) => show(ping(5) + 7) }
    } { stop(flag) => if flag { resume("ok") ++ "+1" } else { "discarded" ++ "!" } }
    pref ++ "=" ++ r
  } { ping(x) => "[" ++ resume(x * 10) ++ "]" }
  println(m)
}
"#;
    let (out, _, _) = same(&t.file("yield_uncaught_and_owned.ker", yield_uncaught_and_owned), 0);
    assert_eq!(out, "caught_outer:from_fin!\n[tag:m=57]\n");
}

#[test]
fn an_escaping_multi_continuation_keeps_its_forwarding_handler_alive() {
    let t = Temp::new("escaping_multi");

    // 1. Forwarding multi handler inside reifying multi handler.
    let forward = r#"effect Y { multi y(n: Int) -> Unit }
type Step = Done | More(Int, () -> Step ! Diverge)

fn reify(body: () -> Unit ! {Y, Diverge}) -> Step {
  handle body() {
    return(_) => Done,
    y(v) => More(v, fn() { resume() }),
  }
}

fn forward(body: () -> Unit ! {Y, Diverge}) -> Unit ! {Y, Diverge} {
  handle body() {
    y(v) => {
      y(v)
      resume()
    }
  }
}

fn main() ! Console {
  let s = reify(fn() {
    forward(fn() {
      y(1)
      y(2)
    })
  })
  match s {
    Done => println("done"),
    More(a, k) => {
      println(show(a))
      match k() {
        Done => println("done"),
        More(b, _) => println(show(b)),
      }
    }
  }
}
"#;
    let (out, _, _) = same(&t.file("forward.ker", forward), 0);
    assert_eq!(out, "1\n2\n");

    // 2. Calling the escaped multi continuation twice (0 leaks).
    let twice = r#"effect Y { multi y(n: Int) -> Unit }
type Step = Done | More(Int, () -> Step ! Diverge)

fn reify(body: () -> Unit ! {Y, Diverge}) -> Step {
  handle body() {
    return(_) => Done,
    y(v) => More(v, fn() { resume() }),
  }
}

fn forward_many(body: () -> Unit ! {Y, Diverge}) -> Unit ! {Y, Diverge} {
  handle body() {
    y(v) => {
      y(v)
      if false { resume(); resume() } else { resume() }
    }
  }
}

fn main() ! Console {
  match reify(fn() { forward_many(fn() { y(1); y(2) }) }) {
    Done => println("done"),
    More(a, k) => {
      println("a={a}")
      match k() {
        Done => println("d1"),
        More(b, _) => println("b1={b}"),
      }
      match k() {
        Done => println("d2"),
        More(b, _) => println("b2={b}"),
      }
    }
  }
}
"#;
    let (out, _, _) = same(&t.file("twice.ker", twice), 0);
    assert_eq!(out, "a=1\nb1=2\nb2=2\n");

    // 3. Control: when the suspended inner handler DOES hold an active finally,
    //    leaving the outer ctl handler without resuming MUST still unwind and run finally.
    let ctrl_fin = r#"effect Outer { ctl emit(n: Int) -> Unit }
effect Inner { ctl stop() -> Unit }

fn main() ! Console {
  let out = handle {
    handle {
      handle {
        stop()
        10
      } {
        finally => println("inner_fin"),
      }
    } {
      stop() => {
        emit(1)
        resume()
      }
    }
  } {
    emit(n) => n + 100,
  }
  println(show(out))
}
"#;
    let (out, _, _) = same(&t.file("ctrl_fin.ker", ctrl_fin), 0);
    assert_eq!(out, "inner_fin\n101\n");
}

#[test]
fn tco_checked_on_trait_methods_local_fns_and_assign_indices() {
    let t = Temp::new("tco-forms");
    let reject_tco = |file: &Path, marked: &str| {
        let d = file.display();
        let (code, codes) = check_codes(file);
        assert_eq!((code, codes), (1, vec!["E_TCO".to_string()]), "{d}: ker check");
        let o = ker(&["check"], file);
        let msg = text(&o.stdout) + &text(&o.stderr);
        assert!(msg.contains(&format!("{marked}, but")), "{d}: {msg}");
        let out_bin = t.0.join(format!("out_{}", file.file_name().unwrap().to_string_lossy()));
        let ob = Command::new(KER).args(["build", "-o"]).arg(&out_bin).arg(file).output().unwrap();
        let berr = text(&ob.stderr);
        assert_eq!(ob.status.code(), Some(1), "{d}: ker build\n{berr}");
        assert!(berr.contains("-- TCO") || berr.contains("E_TCO"), "{d}: ker build\n{berr}");
        assert!(!out_bin.exists(), "{d}: ker build wrote an executable");
    };

    // 1. Non-tail recursive @tco trait default method (direct call and dot call):
    //    both `ker check` and `ker build` must reject with E_TCO naming `bad`.
    let trait_direct = r#"trait T[a] {
  @tco
  fn bad(x: a) -> Int {
    1 + bad(x)
  }
}
struct S {}
impl T[S] {}
fn main() -> Int { (S {}).bad() }
"#;
    reject_tco(&t.file("trait_direct.ker", trait_direct), "The default `bad` of trait `T` is marked `@tco`");

    let trait_dot = r#"trait T[a] {
  @tco
  fn bad(x: a) -> Int {
    1 + x.bad()
  }
}
struct S {}
impl T[S] {}
fn main() -> Int { (S {}).bad() }
"#;
    reject_tco(&t.file("trait_dot.ker", trait_dot), "The default `bad` of trait `T` is marked `@tco`");

    // 2. Control: tail-recursive @tco trait default compiles and agrees.
    let trait_good = r#"trait Count[a] {
  @tco
  fn down(x: a, n: Int) -> Int {
    if n <= 0 { 0 } else { down(x, n - 1) }
  }
}
struct S {}
impl Count[S] {}
fn main() ! Console { println(show((S {}).down(50))) }
"#;
    let (out, _, _) = same(&t.file("trait_good.ker", trait_good), 0);
    assert_eq!(out, "0\n");

    // `@tco` on a trait method binds every impl of it, as `@fbip` does: an
    // impl of a bodiless declaration and an override of a default.
    let trait_impl = r#"trait Count[a] {
  @tco
  fn count(x: a, n: Int) -> Int
}
struct C { k: Int }
impl Count[C] {
  fn count(x: C, n: Int) -> Int {
    if n == 0 { 0 } else { 1 + count(x, n - 1) }
  }
}
fn main() -> Int { count(C { k: 1 }, 10) }
"#;
    reject_tco(&t.file("trait_impl.ker", trait_impl), "`count` is marked `@tco` by its trait `Count`");

    let trait_override = r#"trait Walk[a] {
  @tco
  fn walk(x: a, n: Int) -> Int {
    if n == 0 { 0 } else { x.walk(n - 1) }
  }
}
struct C { k: Int }
impl Walk[C] {
  fn walk(x: C, n: Int) -> Int {
    if n == 0 { 0 } else { 1 + walk(x, n - 1) }
  }
}
fn main() -> Int { C { k: 1 }.walk(10) }
"#;
    reject_tco(&t.file("trait_override.ker", trait_override), "`walk` is marked `@tco` by its trait `Walk`");

    // 3. Local @tco fn with non-tail recursion: both `ker check` and `ker build` reject,
    //    and `ker check` names `bad` (not `main`).
    let local_bad = r#"fn main() -> Int {
  @tco
  fn bad(n: Int) -> Int {
    if n <= 0 { 0 } else { 1 + bad(n - 1) }
  }
  bad(5)
}
"#;
    reject_tco(&t.file("local_bad.ker", local_bad), "`bad` is marked `@tco`");

    // 4. Control: tail-recursive local @tco fn compiles and agrees.
    let local_good = r#"fn main() ! Console {
  @tco
  fn sum_acc(n: Int, acc: Int) -> Int {
    if n <= 0 { acc } else { sum_acc(n - 1, acc + n) }
  }
  println(show(sum_acc(10, 0)))
}
"#;
    let (out, _, _) = same(&t.file("local_good.ker", local_good), 0);
    assert_eq!(out, "55\n");

    // 5. Non-tail recursive call inside `Stmt::Assign` index expression (`xs[bad(n - 1)] = 0`):
    //    rejected by `ker check` and `ker build` with E_TCO, and reported by `--perf`.
    let assign_idx = r#"@tco
fn bad(n: Int) -> Int {
  var xs = [0, 1, 2]
  if n <= 0 { 0 } else {
    xs[bad(n - 1)] = 1
    xs[0]
  }
}
fn main() -> Int { bad(2) }
"#;
    reject_tco(&t.file("assign_idx.ker", assign_idx), "`bad` is marked `@tco`");

    let assign_idx_perf = r#"fn bad(n: Int) -> Int {
  var xs = [0, 1, 2]
  if n <= 0 { 0 } else {
    xs[bad(n - 1)] = 1
    xs[0]
  }
}
fn main() -> Int { bad(2) }
"#;
    let op = ker(&["check", "--perf", "--json"], &t.file("assign_idx_perf.ker", assign_idx_perf));
    assert_eq!(op.status.code(), Some(0), "{}", text(&op.stderr));
    assert!(text(&op.stdout).contains("W_PERF_TCO_BROKEN"), "{}", text(&op.stdout));

    // `--perf` sees the same recursion `E_TCO` does: a dot call in a trait default.
    let dot_perf = trait_dot.replace("  @tco\n", "");
    let op = ker(&["check", "--perf", "--json"], &t.file("trait_dot_perf.ker", &dot_perf));
    assert_eq!(op.status.code(), Some(0), "{}", text(&op.stderr));
    assert!(text(&op.stdout).contains("W_PERF_TCO_BROKEN"), "{}", text(&op.stdout));
}

#[test]
fn a_stateful_clause_may_capture_a_local_var_natively() {
    let t = Temp::new("clause_var");

    // 1. Closure-captured local `var` in stateful plain handler clause.
    let captured = r#"effect E { op() -> Int }

fn main() ! Console {
  let out = handle { op() } state s = 1 {
    op() => {
      var x = 1
      let _ = fn() { x }
      resume(s)
    },
  }
  println(show(out))
}
"#;
    let (out, _, _) = same(&t.file("captured.ker", captured), 0);
    assert_eq!(out, "1\n");

    // 2. Mutating both captured local `var` and handler state `s` across two performs.
    let mutated = r#"effect E { op() -> Int }

fn main() ! Console {
  let out = handle {
    op() + op()
  } state s = 10 {
    op() => {
      var x = 1
      let f = fn() { x }
      x = 2
      s = s + f()
      resume(s)
    },
  }
  println(show(out))
}
"#;
    let (out, _, _) = same(&t.file("mutated.ker", mutated), 0);
    assert_eq!(out, "26\n");

    // 3. Owned String handler state + closure-captured String `var` (verifies 0 leaks under ASan).
    let owned = r#"effect Log { emit(tag: String) -> String }

fn main() ! Console {
  let out = handle {
    emit("a") ++ "|" ++ emit("b")
  } state acc = "init" {
    emit(tag) => {
      var pref = "p:" ++ tag
      let read_p = fn() { pref }
      pref = pref ++ "!"
      acc = acc ++ "," ++ read_p()
      resume(acc)
    },
  }
  println(out)
}
"#;
    let (out, _, _) = same(&t.file("owned.ker", owned), 0);
    assert_eq!(out, "init,p:a!|init,p:a!,p:b!\n");
}

#[test]
fn self_contained_multi_and_ctl_handlers_run_natively_in_finally() {
    let t = Temp::new("finally_handlers");

    // 1. Direct local multi handler inside finally.
    let local_multi = r#"effect Amb { multi flip() -> Bool }

fn main() ! Console {
  let out = handle { 42 } {
    finally => {
      let _ = handle { if flip() { 1 } else { 2 } } { flip() => resume(true) + resume(false) }
      ()
    },
  }
  println(show(out))
}
"#;
    let (out, _, _) = same(&t.file("local_multi.ker", local_multi), 0);
    assert_eq!(out, "42\n");

    // 2. Pure total fn handling Amb locally (both directly and through a helper) + local ctl in finally.
    let pure_total = r#"effect Amb { multi flip() -> Bool }
effect Ask { ctl ask() -> Int }

fn pick() -> Int ! Amb {
  if flip() { 10 } else { 20 }
}

total fn pure_choices() -> Int {
  handle { if flip() { 1 } else { 2 } } { flip() => resume(true) + resume(false) }
}

fn via_helper() -> Int {
  handle { pick() } { flip() => resume(true) + resume(false) }
}

total fn pure_ctl() -> Int {
  handle { ask() + 5 } { ask() => resume(100) + 1 }
}

fn main() ! Console {
  let out = handle { 42 } {
    finally => {
      println("{pure_choices()} {via_helper()} {pure_ctl()}")
    },
  }
  println(show(out))
}
"#;
    let (out, _, _) = same(&t.file("pure_total.ker", pure_total), 0);
    assert_eq!(out, "3 30 106\n42\n");

    // 3. Control: a masked perform inside a local handler in finally that escapes to an outer
    //    ctl handler must STILL be rejected natively (E_NATIVE_UNSUPPORTED).
    let masked_escape = r#"effect Ask { ctl ask() -> Int }

fn under_inner(f: () -> Int ! e) -> Int ! e {
  handle { f() } { ask() => resume(1) + 1 }
}

fn main() ! Console {
  let out = handle {
    handle { 42 } {
      finally => {
        let _ = under_inner(fn() { ask() })
        ()
      },
    }
  } { ask() => resume(10) + 100 }
  println(show(out))
}
"#;
    let f3 = t.file("masked_escape.ker", masked_escape);
    let o3 = ker(&["run", "--native-only"], &f3);
    let err3 = text(&o3.stderr);
    assert_eq!(o3.status.code(), Some(1), "{err3}");
    assert!(err3.contains("E_NATIVE_UNSUPPORTED"), "{err3}");
}

/// A captured `var` compiles natively when the code entered from its scope
/// cannot refer to it, even if that code enters the same scope again.
#[test]
fn captured_var_scopes_allow_code_that_cannot_refer_to_them() {
    let t = Temp::new("captured_var_scopes");
    gate(&t, "outer_operation", r#"effect Ask { ask() -> Int }
fn main() ! Console {
  let r = handle {
    var x = 0
    let bump = fn() { x += 1 }
    bump()
    x + ask()
  } { ask() => resume(5) }
  println(show(r))
}
"#, "6\n");
    gate(&t, "multi_shot", r#"effect Amb { multi flip() -> Bool }
fn main() ! Console {
  let r = handle {
    var x = 0
    let bump = fn() { x += 1 }
    bump()
    if flip() { bump() }
    [x]
  } { flip() => resume(true) ++ resume(false) }
  println(show(r))
}
"#, "[2, 1]\n");
    gate(&t, "recursion", r#"fn walk(n: Int) -> Int {
  var t = 0
  let add = fn(k: Int) { t += k }
  add(n)
  if n > 0 { add(walk(n - 1)); add(1) }
  t
}
fn main() ! Console { println(show(walk(5))) }
"#, "20\n");
    gate(&t, "callback", r#"effect Log {
  log(msg: String) -> Unit,
}

fn run_with_var(cb: () -> Int) -> Int {
  var total = 10
  let bump = fn(d: Int) { total = total + d }
  bump(cb())
  total
}

fn run_log(f: () -> Int ! Log) -> Int ! Log { f() }

fn main() ! Console {
  let _ = handle { run_log(fn() { log("hi"); 1 }) } {
    log(_m) => resume(()),
  }
  println(show(run_with_var(fn() { 7 })))
}
"#, "17\n");
    gate(&t, "core_impl_elsewhere", r#"struct Dummy { a: Int }

impl Eq[Dummy] {
  fn eq(x: Dummy, y: Dummy) -> Bool { x.a == y.a }
}

fn count_opts(xs: Array[Option[Int]]) -> Int {
  var d: Dict[Option[Int], Int] = dict::empty()
  let put = fn(k: Option[Int]) { d = dict::insert(d, k, 1) }
  for x in xs { put(x) }
  dict::len(d)
}

fn main() ! Console {
  let _ = [Dummy { a: 1 }] == [Dummy { a: 1 }]
  println(show(count_opts([Some(1), None, Some(1)])))
}
"#, "2\n");
    gate(&t, "stdout_handled_elsewhere", r#"fn count_and_print(xs: Array[Int]) -> Int ! Stdout {
  var total = 0
  let add = fn(x: Int) { total = total + x }
  for x in xs {
    add(x)
    println(show(total))
  }
  total
}

fn run_silently(f: () -> Unit ! Stdout) -> Unit {
  handle f() {
    print(_s) => resume(()),
    println(_s) => resume(()),
  }
}

fn main() ! Console {
  run_silently(fn() { println("mocked") })
  let r = count_and_print([1, 2, 3])
  println("sum=" ++ show(r))
}
"#, "1\n3\n6\nsum=6\n");

    // The outer computation resumed inside the scope performs `tick`, whose
    // clause refers to `x`; and a `with` continuation that escapes through
    // nested closures and is called once its handler has returned.
    for (name, code, src) in [
        ("inner_clause", 0, r#"effect E { ctl op() -> Int }
effect Tick { tick() -> Unit }
fn main() ! Console {
  let z = handle {
    handle { let a = op(); tick(); let b = op(); tick(); tick(); a + b } {
      op() => {
        var x = 0
        let bump = fn() { x += 1 }
        let r = handle { resume(1) } { tick() => { bump(); resume(()) } }
        r * 100 + x
      },
    }
  } { tick() => resume(()) }
  println(show(z))
}
"#),
        ("escaping_with", 3, r#"type Out = Val(Int) | Esc(() -> Out)

fn run_with(cb: (() -> Out) -> Out, body: () -> Out) -> Out { cb(body) }

fn owner(n: Int, cb: (() -> Out) -> Out) -> Out {
  with run_with(cb)
  return Val(n * 100 + 7)
}

fn main() ! Console {
  let r1 = owner(1, fn(body1) {
    let f1 = fn() { body1() }
    let f2 = fn() { f1() }
    let f3 = fn() { f2() }
    let f4 = fn() { Esc(f3) }
    f4()
  })
  match r1 {
    Esc(escaped) => match owner(2, fn(_body2) { escaped() }) {
      Val(v) => println("hijacked: " ++ show(v)),
      Esc(_) => println("esc"),
    },
    Val(v) => println("val: " ++ show(v)),
  }
}
"#),
    ] {
        let f = t.file(&format!("{name}.ker"), src);
        let ((ec, eo, ee), (nc, no, ne)) = (eval(&f), native(&f));
        assert_eq!((ec, nc, program_output(&no)), (code, code, eo), "{name}: {ee}\n{ne}");
        assert!(code == 0 || ee.contains("E_PROMPT_EXITED") && (ne.contains("from here") || ne.contains("isn't running here")), "{name}: {ee}\n{ne}");
    }
}

/// The rest of a captured `var`'s block runs in a handler that holds it, so
/// each further captured `var` is one function deeper; the variable's handle
/// is passed down through all of them.
#[test]
fn many_captured_vars_run_natively() {
    let t = Temp::new("captured_vars");
    let names = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"];
    let vars: String = names.iter().enumerate().map(|(i, x)| format!("  var {x} = {i}\n")).collect();
    let src = format!("fn main() ! Console {{\n{vars}  let s = fn() {{ a += 1; {} }}\n  println(\"{{s()}} {{s()}} {{a}}\")\n}}\n", names.join(" + "));
    gate(&t, "twelve", &src, "67 68 2\n");
    // Nested handlers, each with a clause that updates a variable of its own.
    let n = 14;
    let each = |f: &dyn Fn(usize) -> String| (0..n).map(f).collect::<String>();
    let src = format!(
        "{}fn main() ! Console {{\n{}  let r = {}{}{}\n  println(\"{{r}} {{v0}} {{v{}}}\")\n}}\n",
        each(&|i| format!("effect E{i} {{ op{i}(x: Int) -> Int }}\n")),
        each(&|i| format!("  var v{i} = 0\n")),
        "handle { ".repeat(n),
        (0..n).map(|i| format!("op{i}({i})")).collect::<Vec<_>>().join(" + "),
        each(&|i| format!(" }} {{ op{i}(x) => {{ v{i} += x; resume(x + v{i}) }} }}")),
        n - 1,
    );
    gate(&t, "nested", &src, "182 0 13\n");
}

/// The type of an argument of a generic operation is known only from the
/// performs; it reaches a function twenty calls away from the clause.
#[test]
fn a_clause_passes_a_generic_argument_through_many_functions() {
    let t = Temp::new("generic_chain");
    let calls: String = (1..20).map(|i| format!("fn h{i}(x: a) -> Int {{ let g = fn() {{ h{}(x) }}; g() }}\n", i - 1)).collect();
    let src = format!(
        "effect A {{ ask(x: a) -> Int }}\nfn h0(x: a) -> Int {{ let ys = [x, x]; len(ys) }}\n{calls}fn main() ! Console {{\n  println(show(handle {{ ask(7) }} {{ ask(x) => resume(h19(x)) }}))\n}}\n"
    );
    gate(&t, "chain", &src, "2\n");
}

/// A clause may keep the value of an operation that has one known type in a
/// data structure, a closure, a first-class continuation or a `var`, also when
/// another parameter, or the operation that hands the value on, has two types.
#[test]
fn a_clause_keeps_a_value_beside_an_operation_performed_at_two_types() {
    let t = Temp::new("two_types_beside");
    let two = |name: &str, op: &str, others: [&str; 2], clause: &str| {
        let [p, q] = others;
        let src = format!("effect G {{ ctl pick{op} }}\nfn main() ! Console {{\n  println(handle {{ \"{{pick({p}, 10)}} {{pick({q}, 20)}}\" }} {{ pick(_, y) => {{ {clause} }} }})\n}}\n");
        gate(&t, name, &src, "10 20\n");
    };
    let (op, others) = ("(x: a, y: b) -> b", ["1", "\"hi\""]);
    two("resume_value", op, others, "let k = resume; k(y)");
    two("resume_closure", op, others, "let f = fn(z) { resume(z) }; f(y)");
    let (op, others) = ("(x: (a, b), y: a) -> a", ["(1, \"hi\")", "(2, true)"]);
    let var = |x: &str| format!("var cur = {x}; if true {{ cur = {x} }}; resume(cur)");
    let captured = |x: &str| format!("let f = fn() {{ let _ = {x}; 1 }}; let _ = f(); resume({x})");
    two("pair_var", op, others, &var("y"));
    two("pair_captured", op, others, &captured("y"));
    // `get` is performed at two types and passes only the `Int` on to `ask`.
    let one = |name: &str, answer: &str, use_: &str, call: &str, clause: &str| {
        let src = format!(
            "effect A {{ ctl get(flag: Bool, x: a) -> a }}\neffect B {{ ctl ask(x: a) -> {answer} }}\nfn main() ! Console {{\n  println(handle {{ handle {{\n    let v = ask(10)\n    \"{{{use_}}} {{get(true, 20)}} {{get(false, \"hi\")}}\"\n  }} {{ get(flag, x) => if flag {{ resume({call}) }} else {{ resume(x) }} }} }} {{ ask(x) => {{ {clause} }} }})\n}}\n"
        );
        gate(&t, name, &src, "10 20 hi\n");
    };
    one("array", "Array[a]", "v[0]", "ask(x)[0]", "resume([x, x])");
    one("tuple", "(a, Int)", "v.0", "ask(x).0", "resume((x, 1))");
    one("function", "() -> a", "v()", "ask(x)()", "resume(fn() { x })");
    one("var", "a", "v", "ask(x)", &var("x"));
    one("captured", "a", "v", "ask(x)", &captured("x"));
}

/// The rest of a block after a `with` may have the type of an operation's own
/// type variable, where a `var` crosses the `with`.
#[test]
fn a_block_with_a_crossed_var_yields_a_generic_operations_argument() {
    let t = Temp::new("generic_block");
    let src = "effect B { ctl ask(x: a) -> a }\nfn run(f: () -> t ! e) -> t ! e { f() }\nfn main() ! Console {\n  println(handle { \"{ask(10)}\" } { ask(x) => {\n    let d = {\n      var c = 1\n      with run()\n      c += 1\n      x\n    }\n    resume(d) } })\n}\n";
    gate(&t, "with", src, "10\n");
    // Native code has no form for a tuple or a data type that holds a value of
    // unknown type, which is what this block's result is kept in.
    for (name, leave) in [("tuple", ""), ("data", "if c > 9 { break }\n        ")] {
        let src = format!("effect B {{ ctl ask(x: a) -> a }}\nfn main() ! Console {{\n  println(handle {{ \"{{ask(10)}} {{ask(\"hi\")}}\" }} {{ ask(x) => {{\n    var d = x\n    for _ in [0] {{\n      d = {{\n        var c = 1\n        let g = fn() {{ c += 1 }}\n        g()\n        {leave}x\n      }}\n    }}\n    resume(d) }} }})\n}}\n");
        let f = t.file(&format!("{name}.ker"), &src);
        let o = ker(&["run", "--eval"], &f);
        assert_eq!(text(&o.stdout), "10 hi\n", "{}", text(&o.stderr));
        let o = ker(&["run", "--native-only"], &f);
        assert!(text(&o.stderr).contains("E_NATIVE_UNSUPPORTED") && text(&o.stderr).contains("cannot hold a value whose type is not known here"), "{}", text(&o.stderr));
    }
}

/// Where native code gives an operation the one type it knows of its performs,
/// a value of another type stops the program, also one that is stored the same
/// way.
#[test]
fn a_value_of_another_type_than_a_slot_is_a_conversion_trap() {
    let t = Temp::new("slot_conversion");
    let src = |v: &str, decls: &str, others: &str| {
        format!("{decls}effect A {{ ctl get(x: a) -> a }}\neffect B {{ ctl ask(x: a) -> a }}\nfn main() ! Console {{\n  println(handle {{ handle {{ \"{{ask({v})}} {{get({v})}} {{{others}}}\" }} {{ get(x) => resume(ask(x)) }} }} {{ ask(x) => {{ let k = resume; k(x) }} }})\n}}\n")
    };
    for (name, v, decls, other) in [("bool", "true", "", "7"), ("f32", "small()", "fn small() -> F32 { 1.5 }\n", "0.1")] {
        let f = t.file(&format!("{name}.ker"), &src(v, decls, &format!("get({other})")));
        let o = ker(&["run", "--native-only"], &f);
        assert_eq!(o.status.code(), Some(3), "{}", text(&o.stderr));
        assert!(text(&o.stderr).contains("conversion: expected a value of type"), "{}", text(&o.stderr));
    }
    // (`get` is performed at a second type, but passes on only a `Bool`.)
    let clause = "effect A { ctl get(on: Bool, x: a) -> a }\neffect B { ctl ask(x: a) -> a }\nfn main() ! Console {\n  println(handle { handle { \"{ask(true)} {get(true, false)} {get(false, 7)}\" } { get(on, x) => if on { resume(ask(x)) } else { resume(x) } } } { ask(x) => { let k = resume; k(x) } })\n}\n";
    gate(&t, "passes", clause, "true false 7\n");
}

/// The state of a handler clause as a local function reads it, when the clause
/// also has a captured `var` or a `with` that comes after the function.
#[test]
fn a_local_function_reads_the_state_a_clause_assigned() {
    let t = Temp::new("local_fn_state");
    let gate = |name: &str, op: &str, state: &str, clause: &str, want: &str| {
        let src = format!(
            "effect E {{ {op}() -> Int }}\nfn run(f: () -> Int ! e) -> Int ! e {{ f() }}\nfn main() ! Console {{\n  let r = handle {{ op() }} state s = {state} {{\n    op() => {{\n      {}\n    }}\n  }}\n  println(\"{{r}}\")\n}}\n",
            clause.replace("; ", "\n      ")
        );
        gate(&t, name, &src, want);
    };
    let var = "var y = 1; let g = fn() { y += 1; y }; s += g()";
    gate("plain", "op", "10", "fn now() -> Int { s }; s += 2; resume(now())", "12\n");
    gate("var", "op", "10", &format!("fn now() -> Int {{ s }}; {var}; resume(now())"), "12\n");
    gate("with", "ctl op", "10", "fn now() -> Int { s }; with run(); s += 2; resume(now())", "12\n");
    gate("generic", "op", "10", &format!("fn now(x: a) -> (a, Int) {{ (x, s) }}; let old = now(true).1; {var}; resume(old * 100 + now(\"hi\").1 + now(false).1)"), "1024\n");
    gate("generic_later", "op", "10", "var y = 1; let g = fn() { y += 1; y }; fn now(x: a) -> (a, Int) { (x, s) }; s += g(); let f = fn() { now(3).1 }; resume(f())", "12\n");
    // A function value keeps the state as it is where the value is made.
    gate("value", "op", "10", &format!("fn now() -> Int {{ s }}; var y = 1; let g = fn() {{ y += 1; y }}; let f = now; s += g(); resume(f() * 100 + now())"), "1012\n");
    gate("unit", "op", "()", "fn now() -> Int { let _ = s; 42 }; var y = 1; let g = fn() { y += 1; y }; s = (); resume(now() + g())", "44\n");
    gate("unit_with", "ctl op", "()", "fn now() -> Int { let _ = s; 42 }; with run(); s = (); resume(now())", "42\n");
}

#[test]
fn a_program_type_named_box_runs_beside_tuples_in_arrays() {
    let t = Temp::new("box_name");
    let src = "struct Box { v: Int }\nfn main() ! Console {\n  let b = Box { v: 1 }\n  let xs = [(1, 2)]\n  println(\"{b.v} {len(xs)} {b}\")\n}\n";
    gate(&t, "box", src, "1 1 Box { v: 1 }\n");
}

#[test]
fn a_measure_may_read_a_parameter_written_as_a_pattern() {
    let t = Temp::new("pattern_measure");
    let src = "fn go((a, b): (Int, Int)) -> Int decreases b { if b <= 0 { a } else { go((a + 1, b - 1)) } }\nfn main() ! Console { println(\"{go((1, 5))}\") }\n";
    gate(&t, "tuple", src, "6\n");
    // A local function's measure reads its captures as well; the check still
    // stops one that does not get smaller.
    let src = "fn main() ! Console {\n  let top = 9\n  fn up((a, _): (Int, Int), (n, m): (Int, Int)) -> Int decreases top - n + m { if n >= top { a } else { up((a + n, 0), (n + 1, m)) } }\n  println(\"{up((0, 0), (5, 1))}\")\n}\n";
    gate(&t, "local", src, "26\n");
    let f = t.file("stuck.ker", "fn go((a, b): (Int, Int)) -> Int decreases b { if b <= 0 { a } else { go((a - 1, b)) } }\nfn main() ! Console { println(\"{go((1, 5))}\") }\n");
    for back_end in ["--eval", "--native-only"] {
        let o = ker(&["run", back_end], &f);
        assert!(!o.status.success() && text(&o.stderr).contains("termination measure of `go` did not decrease"), "{back_end}: {}", text(&o.stderr));
    }
}
