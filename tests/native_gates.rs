mod common;

use common::BuiltCommandExt;
use ker::{
    core_ir::Program,
    driver, lower,
    native::{self, NativeError, NativeOptions},
};
use std::{
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "ker-native-gate-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn lower_checked(c: driver::Checked) -> Program {
    assert!(c.ok(), "{}", c.render());
    lower::lower_program(&c).unwrap_or_else(|e| panic!("{e:?}"))
}
fn program(path: &str) -> Program {
    lower_checked(driver::check_path(Path::new(path)).unwrap())
}
fn source(s: &str) -> Program {
    lower_checked(driver::check_str("native_gate.ker", s))
}
fn opts(out: PathBuf, reuse: bool, sanitize: bool, stats: bool) -> NativeOptions {
    NativeOptions {
        output: out,
        opt_level: 2,
        reuse,
        sanitize,
        stats,
        extra_cflags: vec![
            "-Wall".into(),
            "-Wextra".into(),
            "-Wno-unused-function".into(),
        ],
        ..Default::default()
    }
}
fn execute(p: &Program, reuse: bool, sanitize: bool, stats: bool) -> Result<Output, NativeError> {
    let t = Temp::new();
    // Space and leading dash inside basename exercise argv handling.
    let options = opts(t.0.join("- odd executable"), reuse, sanitize, stats);
    let r = native::build_binary(p, &options)?;
    assert!(
        r.warnings.is_empty(),
        "C compiler warnings: {:?}",
        r.warnings
    );
    Ok(Command::new(r.binary_path)
        .env(
            "ASAN_OPTIONS",
            if cfg!(target_os = "macos") {
                "detect_leaks=0:halt_on_error=1"
            } else {
                "detect_leaks=1:halt_on_error=1"
            },
        )
        .env("UBSAN_OPTIONS", "halt_on_error=1")
        .output_built()
        .unwrap())
}
fn success(o: Output) -> String {
    assert!(
        o.status.success(),
        "status={} stderr={} stdout={}",
        o.status,
        String::from_utf8_lossy(&o.stderr),
        String::from_utf8_lossy(&o.stdout)
    );
    assert!(
        o.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}
fn run(p: &Program, reuse: bool, sanitize: bool, stats: bool) -> String {
    success(execute(p, reuse, sanitize, stats).unwrap())
}
fn stat(s: &str, label: &str, key: &str) -> u64 {
    s.lines()
        .find(|l| l.starts_with(&format!("STATS label={label} ")))
        .unwrap_or_else(|| panic!("missing stats {label}: {s}"))
        .split_whitespace()
        .find_map(|f| f.strip_prefix(&format!("{key}=")))
        .unwrap()
        .parse()
        .unwrap()
}
fn counters(s: &str, label: &str, reuses: u64, allocs: u64) {
    assert_eq!(stat(s, label, "adt_allocs"), allocs, "{s}");
    assert_eq!(stat(s, label, "adt_reuses"), reuses, "{s}");
    assert_eq!(stat(s, "exit", "live_bytes"), 0, "{s}");
}
fn checksum(xs: impl Iterator<Item = i64>) -> i64 {
    xs.enumerate()
        .fold(0, |a, (i, v)| a + v * ((i as i64 + 1) & 7))
}
#[test]
fn unique_fbip() {
    let big = std::fs::read_to_string("benches/bench_reverse_unique.ker").unwrap();
    for (n, p) in [
        (1000, source(&big.replace("100000", "1000"))),
        (100000, program("benches/bench_reverse_unique.ker")),
    ] {
        for reuse in [true, false] {
            let r = run(&p, reuse, n == 100000, true);
            counters(
                &r,
                "unique_reverse_100k",
                if reuse { n } else { 0 },
                if reuse { 0 } else { n },
            );
            assert!(
                r.contains(&format!("checksum={}", checksum((1..=n as i64).rev()))),
                "{r}"
            );
            eprintln!("unique n={n} reuse={reuse}: {r}");
        }
    }
}
#[test]
fn aliased_fbip() {
    let r = run(
        &program("benches/bench_reverse_shared.ker"),
        true,
        true,
        true,
    );
    counters(&r, "shared_reverse_10k", 0, 10000);
    assert!(
        r.contains(&format!(
            "orig={} rev={}",
            checksum(1..=10000),
            checksum((1..=10000).rev())
        )),
        "{r}"
    );
    eprintln!("{r}");
    let r = run(
        &program("benches/bench_reverse_shared_suffix.ker"),
        true,
        true,
        true,
    );
    counters(&r, "shared_suffix_6k_4k", 6000, 4000);
    assert!(
        r.contains(&format!(
            "suffix={} rev={}",
            checksum(1..=4000),
            checksum((1..=4000).rev().chain((100001..=106000).rev()))
        )),
        "{r}"
    );
    eprintln!("{r}");
}
#[test]
fn direct_effects() {
    let r = run(
        &program("benches/bench_direct_effects.ker"),
        true,
        true,
        true,
    );
    let total = (1..=1000000i64).fold(0, |a, i| a + ((i * 3 + 1) ^ (a & 1023)));
    assert!(r.contains(&format!("result={total}")), "{r}");
    assert_eq!(stat(&r, "direct_state_effect_1m", "continuation_allocs"), 0);
    assert_eq!(stat(&r, "exit", "live_bytes"), 0);
    eprintln!("{r}");
}
#[test]
fn bank_and_examples() {
    for (path, expected) in [
        (
            "tests/programs/a_bank.ker",
            vec![
                "bob = 550",
                "atomic(500) rolled back: insufficient funds in alice",
            ],
        ),
        (
            "tests/programs/b_rbtree.ker",
            vec!["black height: ", "sorted: true"],
        ),
        (
            "tests/programs/d_autodiff.ker",
            vec![
                "cubic(3) = 24",
                "cubic'(2.0) = 11.0",
            ],
        ),
    ] {
        let r = run(&program(path), true, true, true);
        for x in expected {
            assert!(r.contains(x), "{r}");
        }
        assert_eq!(stat(&r, "exit", "live_bytes"), 0);
    }
    // v0.3: the multi-shot sprinkler runs natively (exact enumeration).
    let r = run(&program("tests/programs/c_sprinkler.ker"), true, true, true);
    assert!(r.contains("exact:  0.35768767563227627"), "{r}");
    assert_eq!(stat(&r, "exit", "live_bytes"), 0);
}
#[test]
fn handler_nested_and_abort() {
    let p = source(
        r#"use std::list::{List, Cons, Nil}
effect Ask { ask(x: Int) -> Int, }
effect Fail { fail(msg: String) -> Never, }
fn inner() -> Int ! {Ask} {
  handle ask(2) {
    return(x) => x * 3,
    ask(x) => resume(ask(x + 1)),
  }
}
fn explode(xs: List[String]) -> List[String] ! {Fail} {
  let msg = "heap" ++ " string";
  let _ = fail(msg);
  xs
}
fn main() -> Unit ! {Console} {
  let v = handle inner() {
    return(x) => x + 1,
    ask(x) => resume(x + 10),
  };
  assert v == 40;
  let r = handle explode(Cons("some" ++ "thing", Nil)) {
    return(x) => show(x),
    fail(msg) => msg,
  };
  assert r == "heap string";
  println(show(v) ++ " " ++ r)
}
"#,
    );
    let r = run(&p, true, true, true);
    assert!(r.contains("40 heap string"), "{r}");
    assert_eq!(stat(&r, "exit", "live_bytes"), 0);
}
#[test]
fn arithmetic_and_bounds_traps() {
    for (expr, cat) in [
        ("9223372036854775807 + 1", "arithmetic"),
        ("int::quot(-9223372036854775807 - 1, -1)", "arithmetic"),
        ("int::quot(1, 0)", "arithmetic"),
        ("int::rem(1, 0)", "arithmetic"),
        ("bit_shl(1, 64)", "bounds"),
        ("[1,2][99]", "bounds"),
        ("to_int(1.0 / 0.0)", "conversion"),
    ] {
        let p = source(&format!(
            "fn main() -> Unit ! {{Console}} {{ println(show({expr})) }}"
        ));
        let o = execute(&p, true, true, true).unwrap();
        assert!(!o.status.success(), "{expr} did not trap");
        let e = String::from_utf8_lossy(&o.stderr);
        assert!(
            e.contains(cat) && !e.contains("Sanitizer") && !e.contains("runtime error:"),
            "{expr}: {e}"
        );
        assert_eq!(
            stat(&String::from_utf8_lossy(&o.stdout), "exit", "live_bytes"),
            0
        );
    }
}
#[test]
fn identifiers_literals_and_arrays() {
    let p = source(
        r#"
fn int(union: Int, free: Int) -> Int { union + free }
type Marker = NULL
fn abort(value: Int) -> Int { match NULL { NULL => int(value, 1) } }
fn main() -> Unit ! {Console} {
  let free = abort(2);
  println("quote: \" slash: \\ newline: \n */");
  let xs = [free, 4];
  let ys = tabulate(len(xs), fn(j) { if j == 0 { 5 } else { xs[j] } });
  let zs = push(ys, 6);
  assert xs == [3,4];
  assert zs == [5,4,6];
  println(show(zs))
}
"#,
    );
    let r = run(&p, true, true, true);
    assert!(
        r.contains("quote: \" slash: \\ newline: \n */\n[5, 4, 6]"),
        "{r}"
    );
    assert_eq!(stat(&r, "exit", "live_bytes"), 0);
}

#[test]
fn deep_drop_and_token_abort() {
    let p = source(
        r#"use std::list::{List, Cons, Nil}
fn build(n: Int, xs: List[Int]) -> List[Int] decreases n {
    if n <= 0 { xs } else { build(n - 1, Cons(n, xs)) }
}
fn main() -> Unit ! {Console} {
    let _ = build(1000000, Nil);
    println("done")
}
"#,
    );
    let r = run(&p, true, true, true);
    assert!(r.contains("done"));
    assert_eq!(stat(&r, "exit", "adt_allocs"), 1000000);
    assert_eq!(stat(&r, "exit", "live_bytes"), 0);
    let p = source(
        r#"use std::list::{List, Cons, Nil}
effect Fail { fail(msg: String) -> Never, }
fn discard(xs: List[String]) -> List[String] ! {Fail} {
    match xs {
        Nil => Nil,
        Cons(h, t) => {
            let _ = fail("stop" ++ " now");
            Cons(h, t)
        },
    }
}
fn main() -> Unit ! {Console} {
    let r = handle discard(Cons("heap" ++ " value", Nil)) {
        return(x) => show(x),
        fail(msg) => msg,
    };
    println(r)
}
"#,
    );
    let r = run(&p, true, true, true);
    assert!(r.contains("stop now"));
    assert_eq!(stat(&r, "exit", "live_bytes"), 0);
}
#[test]
fn structural_builtins() {
    let p = source(
        r#"
fn main() -> Unit ! {Console} {
    let x = 0.0 / 0.0;
    // Law Zero: `==`/`<=` are the NumPy total order (`NaN == NaN`, last).
    let y = 0.0 / 0.0;
    assert [x] == [y];
    assert [x] <= [y];
    assert [1.0] < [x];
    assert not float::ieee_eq(x, y);
    // Dict keys use the NumPy total order: -0.0 and 0.0 are one key, NaN is a key.
    let m = dict::from_array([(-0.0, 2), (0.0, 3), (x, 4)]);
    assert m.get_or(-0.0, 0) == 3;
    assert m.get_or(0.0, 0) == 3;
    assert m.get_or(x, 0) == 4;
    assert dict::len(m) == 2;
    let a = {z: [1, 2], a: "abc"};
    println(show(a));
    println(show(m));
    println(show(-0.0) ++ " " ++ show(0.00001) ++ " " ++ show(1e16));
    assert str::char_len("aé😀") == 3;
    assert str::slice("aé😀", 1, 3) == "é😀";
    println(show([1.5, 1e-4, 1e-5, 1.0/0.0, x]))
}
"#,
    );
    let r = run(&p, true, true, true);
    assert!(r.contains("{a: \"abc\", z: [1, 2]}"), "{r}");
    assert!(r.contains("-0.0 1e-5 1e16"), "{r}");
    assert!(r.contains("[1.5, 0.0001, 1e-5, inf, NaN]"), "{r}");
    assert_eq!(stat(&r, "exit", "live_bytes"), 0);
}
fn json_num(s: &str, k: &str) -> f64 {
    let key = format!("\"{k}\"");
    let x = s
        .split_once(&key)
        .unwrap_or_else(|| panic!("missing {key}: {s}"))
        .1;
    x.trim_start()
        .strip_prefix(':')
        .unwrap()
        .trim_start()
        .split([',', '}'])
        .next()
        .unwrap()
        .trim()
        .parse()
        .unwrap()
}
fn field(s: &str, k: &str) -> i64 {
    s.split_whitespace()
        .find_map(|s| s.strip_prefix(&format!("{k}=")))
        .unwrap_or_else(|| panic!("missing {k}: {s}"))
        .parse()
        .unwrap()
}
fn command(c: &mut Command) -> String {
    success(c.output().unwrap())
}
#[test]
fn honest_benchmarks() {
    let t = Temp::new();
    let c_rev = t.0.join("c_rev");
    let c_state = t.0.join("c_state");
    for (name, out) in [("reverse", &c_rev), ("state", &c_state)] {
        command(
            cc_command()
                .args([
                    "-std=c11",
                    "-O3",
                    &format!("benches/{name}_baseline.c"),
                    "-lm",
                    "-o",
                ])
                .arg(out),
        );
    }
    let c_rev_out = command(Command::new(&c_rev).args(["100000", "50"]));
    let py_rev =
        command(Command::new("python3").args(["benches/reverse_baseline.py", "100000", "50"]));
    let c_state_out = command(Command::new(&c_state).args(["1000000", "10"]));
    let py_state =
        command(Command::new("python3").args(["benches/state_baseline.py", "1000000", "10"]));
    let asc = checksum(1..=100000);
    let desc = checksum((1..=100000).rev());
    // C allocating baseline starts each repetition with a fresh ascending
    // input; its last result is descending. The other kernels reverse the
    // previous result, so after an even number of repetitions they ascend.
    assert_eq!(json_num(&c_rev_out, "final_inplace") as i64, asc);
    assert_eq!(json_num(&c_rev_out, "final_alloc") as i64, desc);
    assert_eq!(json_num(&py_rev, "final_cons") as i64, asc);
    assert_eq!(json_num(&py_rev, "final_slice") as i64, asc);
    let expected = (1..=1000000i64).fold(0, |a, i| a + ((i * 3 + 1) ^ (a & 1023)));
    assert_eq!(json_num(&c_state_out, "result") as i64, expected);
    assert_eq!(json_num(&py_state, "result") as i64, expected);
    eprintln!("C reverse: {c_rev_out}Python reverse: {py_rev}C state: {c_state_out}Python state: {py_state}");
    for (name, reuse) in [
        ("reverse_timing", true),
        ("reverse_timing", false),
        ("state_timing", true),
    ] {
        let p = program(&format!("benches/bench_{name}.ker"));
        let mut options = opts(t.0.join(format!("ker_{name}_{reuse}")), reuse, false, false);
        options.opt_level = 3;
        let report = native::build_binary(&p, &options).unwrap();
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        let mut samples = Vec::new();
        for _ in 0..3 {
            let s = success(Command::new(&report.binary_path).output_built().unwrap());
            assert!(!s.contains("STATS"));
            if name == "reverse_timing" {
                assert_eq!(field(&s, "checksum"), asc);
            } else {
                assert_eq!(field(&s, "single"), expected);
                assert_eq!(field(&s, "chk"), 0);
            }
            samples.push(field(&s, "elapsed_ms"));
            eprintln!("Ker {name} reuse={reuse}: {s}");
        }
        samples.sort_unstable();
        eprintln!(
            "Ker {name} reuse={reuse} median total kernel ms={}, compile_ms={}",
            samples[1], report.compile_ms
        );
    }
}
#[test]
fn host_evidence_interception() {
    let p = source(
        r#"
fn silently(action: () -> a ! {Console | e}) -> a ! e {
    handle handle handle action() {
        println(s) => resume(()),
        print(s) => resume(()),
    } {
        eprintln(s) => resume(()),
        eprint(s) => resume(()),
    } {
        read_line() => resume("injected"),
    }
}
fn no_stats(action: () -> a ! {RuntimeStats | e}) -> a ! e {
    handle action() {
        bench_reset_stats() => resume(()),
        bench_report_stats(label) => resume(()),
    }
}
fn sandbox(action: () -> a ! {FS | e}) -> a ! e {
    handle handle action() {
        read_file(path) => resume(Ok("sandbox data")),
    } {
        write_file(path, contents) => resume(Ok(())),
    }
}
fn main() -> Unit ! {Console, Clock, Rand} {
    let a = silently(fn() {
        println("MUST NOT PRINT");
        eprintln("MUST NOT PRINT");
        no_stats(fn() { bench_reset_stats(); bench_report_stats("MUST NOT PRINT") });
        read_line()
    });
    let b = sandbox(fn() {
        let _ = write_file("/not-a-real-test-path", "ignored");
        match read_file("/not-a-real-test-path") {
            Ok(s) => s,
            Err(e) => e.message(),
        }
    });
    let c = seeded(17, fn() { (uniform(), rand_int(1, 5)) });
    let d = seeded(17, fn() { (uniform(), rand_int(1, 5)) });
    assert c == d;
    let tick = handle now_ms() { now_ms() => resume(123) };
    assert tick == 123;
    let now = now_ms();
    assert now > 0;
    let five = rand_int(5, 5);
    assert five == 5;
    println(a ++ " " ++ b)
}
"#,
    );
    let s = run(&p, true, true, true);
    assert!(
        s.contains("injected sandbox data") && !s.contains("MUST NOT PRINT"),
        "{s}"
    );
    assert_eq!(stat(&s, "exit", "live_bytes"), 0);
}

#[test]
fn escaping_and_twice_resumed_one_shot_continuations_run_natively() {
    // A `ctl` continuation passed to a wrapper: calling it once runs, calling
    // it twice traps KT_ERR_CONT_CONSUMED (exit 3), as the evaluator does.
    for (wrapper, want) in [("twice", None), ("log_wrapper", Some("30\n"))] {
        let src = format!(
            r#"
effect Ask {{ ctl ask(x: Int) -> Int, }}
fn twice(k: () -> Int ! e) -> Int ! e {{ k() + k() }}
fn log_wrapper(f: () -> Int ! e) -> Int ! e {{ f() }}
fn body() -> Int ! {{Ask}} {{ ask(1) + ask(2) }}
fn main() -> Unit ! {{Console}} {{
  let v = handle body() {{
    return(x) => x,
    ask(x) => {{ with {wrapper}; resume(x * 10) }},
  }};
  println(show(v))
}}
"#
        );
        let p = source(&src);
        match want {
            Some(out) => assert_eq!(run(&p, true, true, true).lines().filter(|l| !l.starts_with("STATS ")).map(|l| format!("{l}\n")).collect::<String>(), out, "{wrapper}"),
            None => {
                let o = execute(&p, true, true, false).unwrap();
                assert_eq!(o.status.code(), Some(3), "{wrapper}: {}", String::from_utf8_lossy(&o.stderr));
                assert!(String::from_utf8_lossy(&o.stderr).contains("one-shot continuation resumed twice"), "{wrapper}");
            }
        }
    }
    // The same in the clause itself.
    let many = source(
        r#"
effect Choose { ctl choose() -> Bool, }
fn main() -> Unit ! {Console} {
  let v = handle (if choose() { 1 } else { 2 }) {
    return(x) => x,
    choose() => resume(true) + resume(false),
  };
  println(show(v))
}
"#,
    );
    let o = execute(&many, true, true, false).unwrap();
    assert_eq!(o.status.code(), Some(3), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8_lossy(&o.stderr).contains("one-shot continuation resumed twice"));
    // Handlers outside the reachable program do not block a build.
    let p = source(
        r#"
effect Choose { ctl choose() -> Bool, }
fn unused() -> Int {
  handle (if choose() { 1 } else { 2 }) { return(x) => x, choose() => resume(true) + resume(false) }
}
fn main() -> Unit ! {Console} { println("reachable only") }
"#,
    );
    assert!(run(&p, true, true, true).contains("reachable only"));
}
#[test]
fn float_show_matches_rust() {
    let lit = |f: f64| -> String {
        if f.is_nan() {
            "(0.0 / 0.0)".into()
        } else if f.is_infinite() {
            format!("({}1.0 / 0.0)", if f < 0.0 { "-" } else { "" })
        } else if f.is_sign_negative() {
            format!("(-{:e})", -f)
        } else {
            format!("{f:e}")
        }
    };
    let mut xs: Vec<f64> = vec![
        2f64.powi(-44),
        -0.0,
        0.0,
        1.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1e16,
        1.5e-5,
        0.1,
        1e-4,
        9.999999999999999e15,
        1e15,
        123456789.125,
        5e-324,
        2.2250738585072014e-308,
        f64::MAX,
        2.0 / 3.0,
        1e23,
        9007199254740993.0,
    ];
    xs.extend((-60..=60).map(|e| 2f64.powi(e)));
    // Deterministic random bit patterns (all magnitudes, subnormals included).
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    while xs.len() < 600 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let f = f64::from_bits(seed);
        if f.is_finite() {
            xs.push(f);
        }
    }
    let body: Vec<String> = xs.iter().map(|&f| lit(f)).collect();
    let p = source(&format!(
        "fn main() -> Unit ! {{Console}} {{ println(show([{}])) }}",
        body.join(", ")
    ));
    let expected = format!(
        "[{}]",
        xs.iter()
            .map(|f| format!("{f:?}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let got = run(&p, true, true, true);
    let got = got.lines().next().unwrap();
    assert!(got.starts_with("[5.684341886080802e-14, -0.0, 0.0, 1.0, NaN, inf, -inf, 1e16, 1.5e-5,"), "{got}");
    for (g, (e, x)) in got
        .trim_matches(['[', ']'])
        .split(", ")
        .zip(expected.trim_matches(['[', ']']).split(", ").zip(&xs))
    {
        assert_eq!(g, e, "show({x:e}) bits={:#x}", x.to_bits());
    }
    assert_eq!(got, expected);
}

#[test]
fn float_show_boundaries_at_each_precision() {
    // The nearest F32 to 1e-4 is slightly below the F64 literal.
    let mut singles = Vec::new();
    let mut doubles = Vec::new();
    for x in [1e-4_f64, 1e16] {
        let b = (x as f32).to_bits();
        for f in [b - 1, b, b + 1].map(f32::from_bits) {
            singles.extend([f, -f]);
        }
        let b = x.to_bits();
        for f in [b - 1, b, b + 1].map(f64::from_bits) {
            doubles.extend([f, -f]);
        }
    }
    let p = source(&format!(
        r#"fn main() ! Console {{
  let xs: Array[F32] = {singles:?}
  let ys: Array[Float] = {doubles:?}
  println(show(xs))
  println(show(ys))
  println(show(show(xs[2]) == "0.0001"))
}}"#
    ));
    let mut host = ker::eval::CaptureHost::new();
    ker::eval::run_main_with(&p, &mut host).unwrap();
    assert_eq!(host.stdout, format!("{singles:?}\n{doubles:?}\ntrue\n"));
    assert_eq!(run(&p, true, true, false), host.stdout);
}

#[test]
fn par_map_traps_in_input_order() {
    // One worker takes chunks from the back, encountering all three failures
    // in reverse order. Multiple workers may race to report different traps.
    let p = source(
        r#"
fn work(i: Int) -> String {
  let xs = [0]
  if i == 5 { panic("lower"); "bad" }
  else if i == 17 { show(xs[i]) }
  else if i == 49 { panic("higher"); "bad" }
  else { "ok{i}" }
}
fn main() ! Console {
  match isolate::run(fn() { par_map(array::range(0, 64), work) }) {
    Err(t) => println("{t.category} {t.message}"), Ok(_) => println("ok")
  }
  match isolate::run(fn() { par_map([5, 17], fn(i) { par_map([0, i], work) }) }) {
    Err(t) => println("{t.category} {t.message}"), Ok(_) => println("ok")
  }
  println(show(par_map([1, 2], work)))
}
"#,
    );
    let mut host = ker::eval::CaptureHost::new();
    ker::eval::run_main_with(&p, &mut host).unwrap();
    assert_eq!(host.stdout, "panic lower\npanic lower\n[\"ok1\", \"ok2\"]\n");
    let (_tmp, bin, _) = build(&p, 2, true, &[]);
    for workers in ["1", "2", "4"] {
        let out = success(sanitizers(Command::new(&bin).env("KER_THREADS", workers)).output_built().unwrap());
        assert_eq!(stat(&out, "exit", "live_bytes"), 0, "{out}");
        assert!(out.starts_with(&host.stdout), "KER_THREADS={workers}: {out}");
    }
}

#[test]
fn int_min_remainder() {
    let p = source(
        r#"
fn r(a: Int, b: Int) -> Int { int::rem(a, b) }
fn main() -> Unit ! {Console} {
  let m = -9223372036854775807 - 1;
  assert int::rem(m, -1) == 0;
  assert r(m, -1) == 0;
  assert r(m, 7) == -1;
  assert r(-7, 2) == -1;
  println(show(r(m, -1)))
}
"#,
    );
    assert!(run(&p, true, true, true).starts_with("0\n"));
    let q = source(
        r#"
fn q(a: Int, b: Int) -> Int { int::quot(a, b) }
fn main() -> Unit ! {Console} { println(show(q(-9223372036854775807 - 1, -1))) }
"#,
    );
    let o = execute(&q, true, true, true).unwrap();
    let e = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(3), "{e}");
    assert!(e.contains("arithmetic") && !e.contains("Sanitizer") && !e.contains("runtime error:"), "{e}");
}
#[test]
fn stateful_handler_reuses_array_in_place() {
    let p = source(
        r#"
effect Log { log(x: Int) -> Unit, }
fn emit(i: Int, n: Int) -> Unit ! {Log} decreases n - i + 1 {
  if i > n { () } else { log(i); emit(i + 1, n) }
}
fn main() -> Unit ! {Console, RuntimeStats} {
  bench_reset_stats();
  let xs = handle emit(1, 2000) state buf = [] {
    return(u) => buf,
    log(x) => {
      buf = push(buf, x)
      resume()
    }
  };
  bench_report_stats("push");
  assert len(xs) == 2000;
  assert xs[0] == 1;
  assert xs[1999] == 2000;
  println(show(len(xs)))
}
"#,
    );
    let s = run(&p, true, true, true);
    assert!(s.contains("\n2000\n") || s.starts_with("2000\n"), "{s}");
    // A unique buffer appends in place; it is copied only when its
    // capacity doubles (4, 8, …, 2048: about log2(2000) growths).
    assert!(stat(&s, "push", "reuses") >= 2000 - 16, "{s}");
    assert!(stat(&s, "push", "allocs") <= 16, "{s}");
    assert_eq!(stat(&s, "exit", "live_bytes"), 0, "{s}");
    // Without reuse every push copies: the counters must tell the difference.
    let s = run(&p, false, false, true);
    assert!(stat(&s, "push", "allocs") >= 2000, "{s}");
    assert_eq!(stat(&s, "exit", "live_bytes"), 0, "{s}");
}
#[test]
fn deep_recursion_traps_cleanly() {
    let deep = source(
        r#"
fn sum_to(n: Int) -> Int decreases n { if n <= 0 { 0 } else { n + sum_to(n - 1) } }
fn main() -> Unit ! {Console} { println(show(sum_to(1000000))); println(show(sum_to(100000000))) }
"#,
    );
    // Heap values live across every frame must be released while unwinding.
    let heap = source(
        r#"use std::list::{Cons, Nil}
fn hold(n: Int) -> Int decreases n {
  if n <= 0 { 0 } else {
    let xs = Cons(n, Nil);
    let r = hold(n - 1);
    match xs { Cons(h, _) => r + h, Nil => r }
  }
}
fn main() -> Unit ! {Console} { println(show(hold(100000000))) }
"#,
    );
    for (p, sanitize) in [(&deep, false), (&deep, true), (&heap, false)] {
        let o = execute(p, true, sanitize, true).unwrap();
        let e = String::from_utf8_lossy(&o.stderr);
        let out = String::from_utf8_lossy(&o.stdout);
        assert_eq!(
            o.status.code(),
            Some(3),
            "sanitize={sanitize}: expected a trap exit, got {} stderr={e}",
            o.status
        );
        assert!(
            e.contains("stack overflow") && !e.contains("Sanitizer") && !e.contains("runtime error:"),
            "sanitize={sanitize}: {e}"
        );
        assert_eq!(stat(&out, "exit", "live_bytes"), 0, "{out}");
        if std::ptr::eq(p, &deep) && !sanitize {
            // A million non-tail frames fit comfortably.
            assert!(out.starts_with("500000500000\n"), "{out}");
        }
    }
}

// ---- Stack bounds, long functions, large literals, CRLF input, wide closure calls ----

/// Run `f` on a thread with a large stack: the front end, the lowering, the
/// IR verifier and the IR's drop glue recurse once per `let`, which a very
/// long function needs room for. The native passes do not (see
/// `long_let_chain_compiles_in_bounded_stack` in `src/native/mod.rs`).
fn roomy<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(1 << 29)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap()
}
/// Build `p` (with statistics) at an optimization level and with extra C
/// flags; the C must compile without warnings. Returns the directory
/// guard, the binary and the C compiler's time in milliseconds.
fn build(p: &Program, opt: u8, sanitize: bool, extra: &[&str]) -> (Temp, PathBuf, u128) {
    let t = Temp::new();
    let mut options = opts(t.0.join("program"), true, sanitize, true);
    options.opt_level = opt;
    options.extra_cflags.extend(extra.iter().map(|s| s.to_string()));
    let r = native::build_binary(p, &options).unwrap();
    assert!(
        r.warnings.is_empty(),
        "C compiler warnings: {:?}",
        r.warnings
    );
    (t, r.binary_path, r.compile_ms)
}
/// The sanitizer settings `execute` runs programs with.
fn sanitizers(c: &mut Command) -> &mut Command {
    c.env(
        "ASAN_OPTIONS",
        if cfg!(target_os = "macos") {
            "detect_leaks=0:halt_on_error=1"
        } else {
            "detect_leaks=1:halt_on_error=1"
        },
    )
    .env("UBSAN_OPTIONS", "halt_on_error=1")
}
/// The program trapped with `message`: exit status 3 (not a signal), no
/// sanitizer report, and every heap value released on the way out.
fn trapped(o: &Output, message: &str, what: &str) {
    let e = String::from_utf8_lossy(&o.stderr);
    let out = String::from_utf8_lossy(&o.stdout);
    assert_eq!(
        o.status.code(),
        Some(3),
        "{what}: expected a trap exit, got {} stderr={e}",
        o.status
    );
    assert!(
        e.contains(message) && !e.contains("Sanitizer") && !e.contains("runtime error:"),
        "{what}: {e}"
    );
    assert_eq!(stat(&out, "exit", "live_bytes"), 0, "{what}: {out}");
}
/// A recursive function with a large C frame: `calls` sixteen-argument
/// closure calls (an operand array each), a forty-field tuple and a
/// twenty-element array of heap values, and heap values held across the
/// recursive call. The heavy branch is never taken, so recursion is cheap.
fn large_frame_source(calls: usize) -> String {
    let params: Vec<String> = (0..16).map(|i| format!("a{i}: Int")).collect();
    let mut s = format!(
        "use std::list::{{Cons, Nil}}\nfn g({}) -> Int {{ wrapping_add(a0, a15) }}\n",
        params.join(", ")
    );
    s += &format!(
        "fn wide(n: Int, f: ({}) -> Int) -> Int decreases n {{\n",
        vec!["Int"; 16].join(", ")
    );
    s += "  let keep = Cons(n, Nil);\n  let label = show(n);\n  if n < 0 {\n";
    s += &format!("    let _ = ({});\n", vec!["n, label"; 20].join(", "));
    s += &format!("    let u = [{}];\n", vec!["label"; 20].join(", "));
    let call = format!("    let _ = f({});\n", vec!["n"; 16].join(", "));
    s += &call.repeat(calls);
    s += "    len(u)\n  } else {\n    let r = wide(n - 1, f);\n";
    s += "    match keep { Cons(h, _) => r + h + str::char_len(label), Nil => r }\n  }\n}\n";
    s += "fn main() -> Unit ! {Console} { println(show(wide(100000000, g))) }\n";
    s
}
#[test]
fn large_frames_trap_cleanly() {
    // Unbounded recursion through a large frame traps (never a bus error)
    // unoptimized, optimized and under the sanitizers at both levels.
    let p = source(&large_frame_source(300));
    for (opt, sanitize) in [(0, false), (2, false), (2, true), (0, true)] {
        let (_t, bin, _) = build(&p, opt, sanitize, &[]);
        let o = sanitizers(&mut Command::new(bin)).output_built().unwrap();
        trapped(
            &o,
            "stack overflow",
            &format!("opt={opt} sanitize={sanitize}"),
        );
    }
    // Keep the unoptimized frame above 1 MiB (confirmed by the C compiler).
    // Sharing the cold trap path halved Clang's per-call stack usage, so
    // the original 14,000 calls now cover only about 550 KiB.
    let o = roomy(|| {
        let p = source(&large_frame_source(30_000));
        let t = Temp::new();
        let mut options = opts(t.0.join("program"), true, false, true);
        options.opt_level = 0;
        options.extra_cflags = vec!["-Wframe-larger-than=1048576".into()];
        let r = native::build_binary(&p, &options).unwrap();
        assert!(
            r.warnings.iter().any(|w| w.contains("frame size")),
            "expected a frame over 1 MiB: {:?}",
            r.warnings
        );
        Command::new(r.binary_path).output_built().unwrap()
    });
    trapped(&o, "stack overflow", "frame over 1 MiB");
}
#[cfg(unix)]
#[test]
fn main_stack_fallback_traps_cleanly() {
    // Without the program thread the guard uses the main stack's resource
    // limit, however small: a limit of 2 MiB or less used to disable it.
    let deep = source(
        r#"
fn sum_to(n: Int) -> Int decreases n { if n <= 0 { 0 } else { n + sum_to(n - 1) } }
fn main() -> Unit ! {Console} { println(show(sum_to(500))); println(show(sum_to(100000000))) }
"#,
    );
    let wide = source(&large_frame_source(300));
    for (name, p) in [("deep", &deep), ("wide", &wide)] {
        for opt in [0, 2] {
            let (_t, bin, _) = build(p, opt, false, &["-DKT_STACK_THREAD=0"]);
            for limit_kb in [None, Some(2048), Some(1024), Some(512)] {
                let o = match limit_kb {
                    None => Command::new(&bin).output_built().unwrap(),
                    Some(kb) => Command::new("sh")
                        .arg("-c")
                        .arg(format!("ulimit -s {kb} && exec \"$0\""))
                        .arg(&bin)
                        .output()
                        .unwrap(),
                };
                let what = format!("{name} opt={opt} stack={limit_kb:?} KiB");
                trapped(&o, "stack overflow", &what);
                if name == "deep" {
                    // Shallow recursion still runs on the smallest stack.
                    assert!(o.stdout.starts_with(b"125250\n"), "{what}");
                }
            }
        }
    }
}
/// The frame bound each generated function declares, and the stack margin
/// the program adds for them (the sum of the bounds).
fn declared_frames(c: &str) -> (std::collections::HashMap<String, u64>, u64) {
    let mut bounds = std::collections::HashMap::new();
    for l in c.lines() {
        if let (true, Some(i)) = (l.starts_with("KT_MAYBE_UNUSED static "), l.find("/* frame <= ")) {
            let head = l.split('(').next().unwrap();
            let name = head.rsplit(' ').next().unwrap().to_string();
            let bound = l[i + 12..].split(' ').next().unwrap().parse().unwrap();
            bounds.insert(name, bound);
        }
    }
    let extra = c
        .lines()
        .find_map(|l| l.strip_prefix("#define KT_STACK_EXTRA "))
        .expect("KT_STACK_EXTRA")
        .trim_end_matches('u')
        .parse()
        .unwrap();
    (bounds, extra)
}
/// `(function, bytes)` for every frame clang reports under
/// `-Wframe-larger-than=1`.
fn reported_frames(warnings: &[String]) -> Vec<(String, u64)> {
    warnings
        .iter()
        .filter_map(|w| {
            let rest = w.split("stack frame size (").nth(1)?;
            let size = rest.split(')').next()?.parse().ok()?;
            Some((rest.split('\'').nth(1)?.to_string(), size))
        })
        .collect()
}
/// Every construct that takes C stack space, many times over: performs
/// under a stateful handler, small and large tuples, records, record
/// updates and arrays of heap values, constructors and matches, closures
/// of every arity called indirectly, and structural builtins.
fn frame_stress_source() -> String {
    let mut s = String::from(
        r#"effect Tick { tick(a: Int, b: Int, c: Int) -> Int, note(s: String) -> Unit, }
type T = A(Int) | B(Int, String) | C(T, T, Int) | D
fn sz(t: T) -> Int { match t { A(x) => x, B(x, s) => x + str::char_len(s), C(l, r, n) => sz(l) + sz(r) + n, D => 0 } }
fn ticks(n: Int) -> Int ! {Tick} {
  let x0 = n;
"#,
    );
    for i in 1..=40 {
        s += &format!("  let x{i} = tick(x{}, {i}, n);\n", i - 1);
        if i % 10 == 0 {
            s += &format!("  note(show(x{i}));\n");
        }
    }
    s += "  x40\n}\nfn performs() -> Int {\n  handle ticks(3) state s = 0 { return(x) => x + s, tick(a, b, c) => { s = s + c\n resume(wrapping_add(a, b)) } note(m) => { s = s + str::char_len(m)\n resume() } }\n}\n";
    s += "fn cells() -> Int {\n  let a = show(1);\n  let b = [1, 2];\n";
    for i in 0..8 {
        let k = (i * 7) % 40 + 1;
        let fields: Vec<String> = (0..k)
            .map(|j| format!("f{j:02}: {}", ["a".to_string(), "b".to_string(), j.to_string()][j % 3]))
            .collect();
        s += &format!("  let t{i} = ({}, {i});\n", vec![format!("a, b, {i}"); k].join(", "));
        s += &format!("  let r{i} = {{{}}};\n", fields.join(", "));
        s += &format!("  let u{i} = {{..r{i}, f00: a ++ \"!\"}};\n");
        s += &format!("  let v{i} = [{}];\n", vec![format!("a, u{i}.f00"); k].join(", "));
    }
    let sum: Vec<String> = (0..8).map(|i| format!("len(v{i}) + str::char_len(u{i}.f00)")).collect();
    s += &format!("  {}\n}}\n", sum.join(" + "));
    s += "fn constructs() -> Int {\n  let t0 = D;\n";
    for i in 1..=40 {
        s += &match i % 4 {
            0 => format!("  let t{i} = A({i});\n"),
            1 => format!("  let t{i} = B({i}, show({i}));\n"),
            2 => format!("  let t{i} = C(t{}, t{}, {i});\n", i - 1, i - 2),
            _ => format!(
                "  let t{i} = match t{} {{ A(x) => A(x + 1), B(x, s) => B(x, s ++ \"!\"), C(l, r, n) => C(r, l, n), D => D }};\n",
                i - 1
            ),
        };
    }
    s += "  sz(t40)\n}\nfn indirect() -> Int {\n  let a = 1;\n  let s = \"x\" ++ show(a);\n";
    for i in 0..24 {
        let k = i % 12;
        let params: Vec<String> = (0..k).map(|j| format!("p{j}: Int")).collect();
        let mut terms: Vec<String> = (0..k).map(|j| format!("p{j}")).collect();
        terms.extend(["a".to_string(), "str::char_len(s)".to_string()]);
        let args: Vec<String> = (0..k).map(|j| j.to_string()).collect();
        s += &format!("  let f{i} = fn({}) {{ {} }};\n", params.join(", "), terms.join(" + "));
        s += &format!("  let r{i} = f{i}({});\n", args.join(", "));
    }
    let sum: Vec<String> = (0..24).map(|i| format!("r{i}")).collect();
    s += &format!("  {}\n}}\n", sum.join(" + "));
    s += "fn builtins() -> Int {\n  let s0 = \"a\";\n  let xs0 = [1, 2, 3];\n  let m0 = [1: \"a\"];\n";
    for i in 1..=12 {
        let h = i - 1;
        s += &format!("  let s{i} = s{h} ++ show({i}) ++ show(xs{h} == xs{h}) ++ show(s{h} < \"b\");\n");
        s += &format!("  let xs{i} = push(tabulate(len(xs{h}), fn(j) {{ if j == 0 {{ len(xs{h}) }} else {{ xs{h}[j] }} }}), str::char_len(s{i}));\n");
        s += &format!("  let m{i} = dict::insert(m{h}, {i} + len(xs{i}), str::slice(s{i}, 0, 1));\n");
        s += &format!("  let q{i} = m{i}.get_or({i}, \"z\") ++ show(m{i}.get(1)) ++ show((1.5 * to_float({i}), {i}, s{h}));\n");
    }
    s += "  str::char_len(s12) + len(xs12) + dict::len(m12) + str::char_len(q12)\n}\n";
    s += "fn main() -> Unit ! {Console} {\n  println(show(performs()) ++ \" \" ++ show(cells()) ++ \" \" ++ show(constructs()) ++ \" \" ++ show(indirect()) ++ \" \" ++ show(builtins()))\n}\n";
    s
}
#[test]
fn frame_stress_runs_natively() {
    // The reference evaluator prints the same line; under the sanitizers.
    assert_eq!(run(&source(&frame_stress_source()), true, true, false), "954 264 40 512 266\n");
}
#[test]
fn declared_frame_bounds_hold() {
    // Every function's stack check and the stack margin rest on the frame
    // bound the emitter declares. Hold it against the frames the C
    // compiler actually lays out: unoptimized, optimized and under both
    // sanitizers (with AddressSanitizer's frame kept on the real stack).
    let stress = source(&frame_stress_source());
    // The reference evaluator prints the same line.
    assert_eq!(run(&stress, true, true, false), "954 264 40 512 266\n");
    let programs = [
        ("stress", stress),
        ("wide", source(&large_frame_source(60))),
        ("a_bank", program("tests/programs/a_bank.ker")),
        ("bank_effects", program("examples/01_bank_effects.ker")),
        ("reverse", program("benches/bench_reverse_unique.ker")),
    ];
    for (name, p) in &programs {
        for (opt, sanitize) in [(0u8, false), (0, true), (2, false), (2, true)] {
            let t = Temp::new();
            let mut options = NativeOptions {
                output: t.0.join("program"),
                opt_level: opt,
                sanitize,
                extra_cflags: vec!["-Wframe-larger-than=1".into()],
                ..Default::default()
            };
            if sanitize {
                options
                    .extra_cflags
                    .push("-fsanitize-address-use-after-return=never".into());
            }
            let (bounds, extra) = declared_frames(&native::compile_to_c(p, &options).unwrap());
            assert_eq!(extra, bounds.values().sum::<u64>(), "{name}");
            let r = native::build_binary(p, &options).unwrap();
            if !r.compiler.contains("clang") {
                eprintln!("declared_frame_bounds_hold: skipped, needs clang's frame report");
                return;
            }
            let mut checked = 0;
            for (function, size) in reported_frames(&r.warnings) {
                let Some(bound) = bounds.get(&function) else {
                    continue; // a runtime function
                };
                // An unoptimized frame is the function's own. An optimized
                // one may hold the frames of functions inlined into it,
                // which is what the margin (the sum of all bounds) is for.
                let limit = if opt == 0 { *bound } else { bound + extra };
                assert!(
                    size <= limit,
                    "{name} opt={opt} sanitize={sanitize}: {function} has a {size}-byte frame, bound {bound}"
                );
                checked += 1;
            }
            // (Optimized, every function may have been inlined away.)
            assert!(
                checked > 0 || opt > 0,
                "{name} opt={opt} sanitize={sanitize}: no frames reported"
            );
        }
    }
}
#[test]
fn long_straight_line_function() {
    // 12,000 sequential lets: every native pass is linear and iterative,
    // and the C is cut into bounded basic blocks (unoptimized clang took
    // seconds on one 12,000-statement block).
    const LETS: i64 = 12000;
    let expected = 1 + (1..LETS).map(|i| i % 7).sum::<i64>();
    let results = roomy(|| {
        let mut s = String::from("fn main() -> Unit ! {Console} {\n  let x0 = 1;\n");
        for i in 1..LETS {
            s += &format!("  let x{i} = wrapping_add(x{}, {});\n", i - 1, i % 7);
        }
        s += &format!("  let label = show(x{}) ++ \"!\";\n  println(label)\n}}\n", LETS - 1);
        let p = source(&s);
        [0, 2].map(|opt| {
            let (_t, bin, ms) = build(&p, opt, false, &[]);
            (opt, ms, Command::new(bin).output_built().unwrap())
        })
    });
    for (opt, ms, o) in results {
        let out = success(o);
        assert!(out.starts_with(&format!("{expected}!\n")), "opt={opt}: {out}");
        assert_eq!(stat(&out, "exit", "live_bytes"), 0, "opt={opt}: {out}");
        let max_ms = if std::env::var_os("CI").is_some() { 10_000 } else { 2_000 };
        assert!(ms < max_ms, "opt={opt}: the C compiler took {ms} ms (limit {max_ms} ms)");
    }
}
#[test]
fn large_literals_are_built_in_place() {
    // 20,000 elements: no stack array, no huge automatic initializer.
    const N: i64 = 20000;
    let elements: Vec<String> = (0..N).map(|i| (i * 37 % 1000).to_string()).collect();
    let expected: i64 = (0..N).map(|i| (i * 37 % 1000) * (i % 7 + 1)).sum();
    let p = source(&format!(
        r#"
fn sum(xs: Array[Int], i: Int, acc: Int) -> Int decreases len(xs) - i {{
  if i >= len(xs) {{ acc }} else {{ sum(xs, i + 1, acc + xs[i] * (int::rem(i, 7) + 1)) }}
}}
fn main() -> Unit ! {{Console}} {{
  let xs = [{}];
  println(show(len(xs)) ++ " " ++ show(sum(xs, 0, 0)))
}}
"#,
        elements.join(", ")
    ));
    for opt in [0, 2] {
        let (_t, bin, ms) = build(&p, opt, false, &[]);
        let max_ms = if std::env::var_os("CI").is_some() { 30_000 } else { 5_000 };
        assert!(ms < max_ms, "opt={opt}: the C compiler took {ms} ms (limit {max_ms} ms)");
        let out = success(Command::new(bin).output_built().unwrap());
        assert!(out.starts_with(&format!("{N} {expected}\n")), "opt={opt}: {out}");
        assert_eq!(stat(&out, "exit", "live_bytes"), 0, "opt={opt}: {out}");
    }
}
#[test]
fn large_cells_and_wide_closure_calls() {
    // Tuples, records, arrays and closures too large for a stack operand
    // array, holding shared heap values and constants; and closures whose
    // captures plus arguments exceed the indirect call's inline buffer
    // (19 + 2 and 8 + 2 values). Exact output, no sanitizer report, no leak.
    let tuple: Vec<String> = (1..7).map(|i| format!("a, b, {i}, c")).collect();
    let record: Vec<String> = (0..20)
        .map(|i| format!("f{i:02}: {}", ["a".to_string(), "b".to_string(), i.to_string(), "c".to_string()][i % 4]))
        .collect();
    let qs: Vec<String> = (1..12).map(|i| format!("  let q{i} = q{} + 1;\n", i - 1)).collect();
    let sum: Vec<String> = (0..12).map(|i| format!("q{i}")).collect();
    let p = source(&format!(
        r#"
fn apply(f: (Int, Int) -> Int, x: Int) -> Int {{ f(x, x + 1) }}
fn total(xs: Array[String], i: Int, acc: Int) -> Int decreases len(xs) - i {{
  if i >= len(xs) {{ acc }} else {{ total(xs, i + 1, acc + str::char_len(xs[i])) }}
}}
fn main() -> Unit ! {{Console}} {{
  let a = show(1) ++ "a";
  let b = [1, 2, 3];
  let c = show(22) ++ "c";
  let t = ({});
  let r = {{{}}};
  let xs = [{}, "lit", a];
  let q0 = len(b);
{}  let f = fn(x: Int, y: Int) {{ x + y + str::char_len(a) + len(b) + str::char_len(c) + {} + len(xs) + str::char_len(r.f03) }};
  let g = fn(x: Int, y: Int) {{ x * y + str::char_len(a) + q0 + q1 + q2 + q3 + q4 + q5 + q6 }};
  println(show(apply(f, 10)) ++ " " ++ show(apply(g, 3)) ++ " " ++ show(total(xs, 0, 0)) ++ " " ++ r.f00 ++ r.f19 ++ " " ++ show(r.f18));
  println(show(t))
}}
"#,
        tuple.join(", "),
        record.join(", "),
        vec!["a, c"; 10].join(", "),
        qs.concat(),
        sum.join(" + "),
    ));
    let unit = r#""1a", [1, 2, 3], N, "22c""#;
    let shown: Vec<String> = (1..7).map(|i| unit.replace('N', &i.to_string())).collect();
    let expected = format!("156 56 55 1a22c 18\n({})\n", shown.join(", "));
    for (opt, sanitize) in [(2, true), (0, true), (0, false)] {
        let (_t, bin, _) = build(&p, opt, sanitize, &[]);
        let out = success(sanitizers(&mut Command::new(bin)).output_built().unwrap());
        assert!(out.starts_with(&expected), "opt={opt} sanitize={sanitize}: {out}");
        assert_eq!(stat(&out, "exit", "live_bytes"), 0, "{out}");
    }
}
/// Run a built program with `input` on its standard input.
fn with_input(bin: &Path, input: &[u8]) -> Output {
    use std::io::Write;
    let mut child = sanitizers(&mut Command::new(bin))
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn_built()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    child.wait_with_output().unwrap()
}
#[test]
fn read_line_strips_one_carriage_return() {
    // A line ends at `\n` or at end of input; one `\r` before that end is
    // dropped (CRLF input), any other `\r` is data. Input must be UTF-8.
    let p = source(
        r#"
fn echo(n: Int) -> Unit ! {Console} decreases n {
  if n > 0 {
    let line = read_line();
    println(show(str::char_len(line)) ++ ":" ++ line);
    echo(n - 1)
  } else { () }
}
fn main() -> Unit ! {Console} { echo(6) }
"#,
    );
    for sanitize in [false, true] {
        let (_t, bin, _) = build(&p, 2, sanitize, &[]);
        let out = success(with_input(&bin, b"abc\r\nxyz\n\r\na\rb\r\nlast\r"));
        assert!(
            out.starts_with("3:abc\n3:xyz\n0:\n3:a\rb\n4:last\n0:\n"),
            "sanitize={sanitize}: {out:?}"
        );
        assert_eq!(stat(&out, "exit", "live_bytes"), 0, "{out}");
        let o = with_input(&bin, b"ok\r\nab\xff\r\nnever read\n");
        assert!(o.stdout.starts_with(b"2:ok\n"), "sanitize={sanitize}");
        // An I/O trap, as in the evaluator (`TrapCategory::Io`).
        trapped(&o, "io: invalid UTF-8", &format!("sanitize={sanitize}"));
    }
}
#[test]
fn self_comparison_compiles_without_warnings() {
    // `x == x` is the program's business: no C diagnostic about it.
    let p = source(
        r#"
fn same(x: Int, s: String, b: Bool) -> Bool { x == x and x <= x and s == s and b == b }
fn main() -> Unit ! {Console} {
  let x = 3;
  println(show(x == x) ++ " " ++ show(x != x) ++ " " ++ show(same(x, "a", false)))
}
"#,
    );
    for opt in [0, 2] {
        let (_t, bin, _) = build(&p, opt, false, &[]);
        let out = success(Command::new(bin).output_built().unwrap());
        assert!(out.starts_with("true false true\n"), "opt={opt}: {out}");
    }
}
#[test]
fn float_digit_stepping() {
    // The shortest-round-trip float printer steps a digit string by one
    // unit in its last place. Drive the runtime's own function: a single
    // digit borrows from the exponent (1e0 steps down to 9e-1).
    // The function is internal to libkerrt, so the harness includes the
    // runtime's source.
    let t = Temp::new();
    std::fs::write(t.0.join("runtime_v2.h"), ker::native_rt::RUNTIME_V2_H).unwrap();
    std::fs::write(t.0.join("runtime_v2.c"), ker::native_rt::RUNTIME_V2_C).unwrap();
    let harness = r#"
#include "runtime_v2.c"
#include <string.h>
static int step(const char *from, int exp, int up, const char *to, int to_exp) {
    char digits[8];
    size_t n = strlen(from);
    memcpy(digits, from, n);
    kt_sci_step(digits, n, &exp, up);
    return memcmp(digits, to, n) == 0 && exp == to_exp;
}
int main(void) {
    if (!step("1", 0, 0, "9", -1)) return 1;
    if (!step("100", 2, 0, "999", 1)) return 2;
    if (!step("5", 0, 0, "4", 0)) return 3;
    if (!step("120", 2, 0, "119", 2)) return 4;
    if (!step("9", -1, 1, "1", 0)) return 5;
    if (!step("999", 1, 1, "100", 2)) return 6;
    if (!step("129", 2, 1, "130", 2)) return 7;
    return 0;
}
"#;
    let unit = t.0.join("step.c");
    std::fs::write(&unit, harness).unwrap();
    let bin = t.0.join("step");
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let mut argv = cc.split_ascii_whitespace();
    let o = Command::new(argv.next().unwrap())
        .args(argv)
        .args(["-std=c11", "-O1", "-pthread"])
        .arg(&unit)
        .arg("-o")
        .arg(&bin)
        .arg("-lm")
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let o = Command::new(&bin).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "failed digit-step case");
}

#[test]
fn pod_call_args_and_finally_frame_bounds_hold() {
    // By-value Pod arguments copied at each call site (and Pod captures inside
    // `KtFinEnv`) must be accounted for in the declared frame bound so `--opt 0`
    // and `--asan` worker threads never SIGBUS or falsely trap stack-overflow.
    let mut calls = String::new();
    let mut sum = String::new();
    for i in 0..120 {
        calls.push_str(&format!("  let s{i} = use1(a0)\n"));
        if i > 0 {
            sum.push_str(" + ");
        }
        sum.push_str(&format!("s{i}"));
    }
    let src = format!(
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

fn use1(a: T5) -> Int {{ a.0.0.0.0.0.0 }}

fn with_fin(x: Int) -> Int {{
  let a0 = mk(x)
  let a1 = mk(x)
  handle {{
    use1(a0)
  }} {{
    finally => {{ let _ = use1(a0) + use1(a1); () }},
  }}
}}

fn big(x: Int) -> Int {{
  let a0 = mk(x)
{calls}  {sum}
}}

fn main() ! Console {{
  match isolate::run(fn() {{ big(1) }}) {{
    Ok(v) => println("iso:" ++ show(v)),
    Err(e) => println("iso_trap:" ++ e.category)
  }}
  let ys = par_map([1, 2], fn(x) {{ big(x) }})
  println("par:" ++ show(ys[0]))
  println("fin:" ++ show(with_fin(1)))
}}
"#
    );
    let p = source(&src);
    for sanitize in [false, true] {
        let t = Temp::new();
        let mut options = NativeOptions {
            output: t.0.join("pod_calls"),
            opt_level: 0,
            sanitize,
            extra_cflags: vec!["-Wframe-larger-than=1".into()],
            ..Default::default()
        };
        if sanitize {
            options
                .extra_cflags
                .push("-fsanitize-address-use-after-return=never".into());
        }
        let (bounds, extra) = declared_frames(&native::compile_to_c(&p, &options).unwrap());
        assert_eq!(extra, bounds.values().sum::<u64>());
        let r = native::build_binary(&p, &options).unwrap();
        if r.compiler.contains("clang") {
            for (function, size) in reported_frames(&r.warnings) {
                if let Some(bound) = bounds.get(&function) {
                    assert!(
                        size <= *bound,
                        "sanitize={sanitize}: {function} has a {size}-byte frame, bound {bound}"
                    );
                }
            }
        }
        let out = success(Command::new(&options.output).output_built().unwrap());
        assert_eq!(out, "iso:120\npar:120\nfin:1\n", "sanitize={sanitize}: {out}");
    }
}

/// A start that the system refuses as busy is tried again; any other result,
/// good or bad, is returned from the first try.
#[test]
fn only_a_busy_start_is_tried_again() {
    use std::io::{Error, ErrorKind};
    let mut tries = 0;
    let third = common::retry_busy(|| {
        tries += 1;
        if tries < 3 { Err(Error::from(ErrorKind::ExecutableFileBusy)) } else { Ok(tries) }
    });
    assert_eq!(third.unwrap(), 3);
    let mut tries = 0;
    let missing: std::io::Result<()> = common::retry_busy(|| {
        tries += 1;
        Err(Error::from(ErrorKind::NotFound))
    });
    assert_eq!((missing.unwrap_err().kind(), tries), (ErrorKind::NotFound, 1));
}

/// A program still open for writing when it is started runs once the writer
/// lets go. Linux refuses such a start; macOS does not, and there this only
/// shows that the program runs.
#[test]
fn a_program_open_for_writing_is_started_once_the_writer_lets_go() {
    let p = source("fn main() -> Unit ! {Console} { println(\"ready\") }");
    let (_t, bin, _) = build(&p, 0, false, &[]);
    let writer = std::fs::OpenOptions::new().write(true).open(&bin).expect("open the built program for writing");
    if let Err(refused) = Command::new(&bin).output() {
        assert_eq!(refused.kind(), std::io::ErrorKind::ExecutableFileBusy);
    }
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(200));
        drop(writer);
    });
    let out = success(Command::new(&bin).output_built().unwrap());
    releaser.join().unwrap();
    assert!(out.starts_with("ready\n"), "{out}");
}

/// The C compiler the tests use: `$CC` (which may carry arguments), else `cc`.
fn cc_command() -> Command {
    let cc = std::env::var("CC").ok().filter(|s| !s.trim().is_empty()).unwrap_or_else(|| "cc".into());
    let mut argv = cc.split_ascii_whitespace();
    let mut cmd = Command::new(argv.next().unwrap_or("cc"));
    cmd.args(argv);
    cmd
}
