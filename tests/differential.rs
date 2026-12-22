//! Differential parity between the two back ends.
//!
//! Every program here runs twice through the real `ker` binary, once with
//! `ker run --eval` (the reference evaluator) and once with
//! `ker run --native --native-only` (compiled C, no fallback), and must
//! print exactly the same stdout and end the same way: a clean exit, or a
//! runtime trap of the same category (both back ends exit 3 on a trap). Key
//! programs also run under `--asan`.
//!
//! Sections: the flagship examples; hand-written edge cases (Float `Show`
//! against Rust's `{:?}`, `int::rem(i64::MIN, -1)`, nested same-effect handlers,
//! return clauses, aborts with live heap values, UTF-8 slicing, map/array
//! comparison, traps); and a seeded generator of pure and stateful-effect
//! programs.

use std::path::{Path, PathBuf};
use std::process::Command;

// ---------------------------------------------------------------------------
// Harness

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// A scratch directory unique to this test, removed when dropped.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let dir = std::env::temp_dir().join(format!("ker-differential-{}-{}", std::process::id(), tag));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, text).unwrap();
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// How a run ended.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Ending {
    Exit0,
    /// A runtime trap of this category (`arithmetic`, `bounds`, `contract:ensures`, ...).
    Trap(String),
    /// Anything else (compile error, unsupported construct, crash): never a pass.
    Failed(i32),
}

struct Run {
    stdout: String,
    stderr: String,
    ending: Ending,
}

const CATEGORIES: [&str; 6] = ["arithmetic", "bounds", "conversion", "hole", "io", "internal"];

fn ker_run(file: &Path, flags: &[&str]) -> Run {
    let o = Command::new(env!("CARGO_BIN_EXE_ker")).arg("run").args(flags).arg(file).output().expect("failed to start ker");
    let stdout = String::from_utf8_lossy(&o.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&o.stderr).into_owned();
    let code = o.status.code().unwrap_or(-1);
    let native = flags.contains(&"--native");
    let ending = if code == 0 {
        Ending::Exit0
    } else if !native && code == 3 {
        // `(trap category: bounds, code: E_TRAP_BOUNDS)`
        match stderr.split("(trap category: ").nth(1).and_then(|s| s.split(',').next()) {
            Some(cat) => Ending::Trap(cat.to_string()),
            None => Ending::Failed(code),
        }
    } else if native && code == 3 {
        // The native runtime prints one line: `bounds: array index`, or
        // `contract ensures: ...` for contracts.
        let line = stderr.lines().find(|l| !l.starts_with("warning:")).unwrap_or("");
        if let Some(rest) = line.strip_prefix("contract ") {
            Ending::Trap(format!("contract:{}", rest.split(':').next().unwrap_or("")))
        } else {
            match line.split(':').next() {
                Some(cat) if CATEGORIES.contains(&cat) => Ending::Trap(cat.to_string()),
                _ => Ending::Failed(code),
            }
        }
    } else {
        Ending::Failed(code)
    };
    Run { stdout, stderr, ending }
}

/// Run `file` on both back ends (and under ASan when asked); assert they
/// agree; return the common stdout and ending.
fn parity(name: &str, file: &Path, asan: bool) -> (String, Ending) {
    let e = ker_run(file, &["--eval"]);
    let n = ker_run(file, &["--native", "--native-only"]);
    let source = std::fs::read_to_string(file).unwrap_or_default();
    assert!(!matches!(e.ending, Ending::Failed(_)), "{}: the evaluator failed ({:?}):\n{}\n--- source ---\n{}", name, e.ending, e.stderr, source);
    assert!(!matches!(n.ending, Ending::Failed(_)), "{}: the native back end failed ({:?}):\n{}\n--- source ---\n{}", name, n.ending, n.stderr, source);
    assert_eq!(e.stdout, n.stdout, "{}: stdout differs (left: eval, right: native)\n--- source ---\n{}", name, source);
    assert_eq!(e.ending, n.ending, "{}: the runs ended differently\neval stderr:\n{}\nnative stderr:\n{}", name, e.stderr, n.stderr);
    if asan {
        let a = ker_run(file, &["--native", "--native-only", "--asan"]);
        assert_eq!(a.stdout, e.stdout, "{}: stdout differs under --asan\nstderr:\n{}", name, a.stderr);
        assert_eq!(a.ending, e.ending, "{}: --asan run ended differently\nstderr:\n{}", name, a.stderr);
    }
    (e.stdout, e.ending)
}

fn parity_src(dir: &TempDir, name: &str, src: &str, asan: bool) -> (String, Ending) {
    let file = dir.write(&format!("{}.ker", name), src);
    parity(name, &file, asan)
}

// ---------------------------------------------------------------------------
// Flagship examples

const EXAMPLES: [(&str, &str, bool); 6] = [
    ("00_hello", "sum_of_squares([1, 2, 3, 4, 5]) = 55\narea(Circle(2.0)) = 12.566370614359172\narea(Rect(3.0, 4.0)) = 12.0\n", false),
    ("01_bank_effects", "bob now has 60\n", true),
    ("02_red_black_fbip", "black_height = 2\nsorted = Cons(2, Cons(4, Cons(7, Cons(10, Cons(12, Cons(15, Cons(20, Nil)))))))\n", true),
    ("04_autodiff", "cubic(3) = 18\nd/dx (x^3 - x^2) at x=2 = 8.0\nd/dx (3x^2 - 2x + 1) at x=2 = 10.0\n", false),
    ("05_reverse_fbip", "sum = 50005000\n", true),
    (
        "07_security_audit",
        "score = 0.08\nwrote /sandbox/out.txt\nwrite /sandbox/out.txt -> Ok(\"portfolio_score=0.08\")\nwrite /etc/passwd -> Err(\"sandbox blocked write outside /sandbox/: /etc/passwd\")\n",
        true,
    ),
];

#[test]
fn flagship_examples_agree_exactly() {
    std::thread::scope(|s| {
        for (name, expected, asan) in EXAMPLES {
            s.spawn(move || {
                let file = root().join("examples").join(format!("{}.ker", name));
                let (out, ending) = parity(name, &file, asan);
                assert_eq!(ending, Ending::Exit0, "{}", name);
                assert_eq!(out, expected, "{}: stdout", name);
            });
        }
    });
}

// ---------------------------------------------------------------------------
// Edge cases

#[test]
fn float_show_matches_rust_debug_on_both_back_ends() {
    let dir = TempDir::new("floats");
    let mut values: Vec<f64> = vec![
        2f64.powi(-44),
        0.1 + 0.2,
        1e16,
        9007199254740993.0,
        1.5e-5,
        1e-4,
        5e-324,
        f64::MAX,
        f64::MIN_POSITIVE,
        1.0 / 3.0,
        100.0,
        123456789012345680.0,
        0.3577,
        -2.5e20,
    ];
    // Powers of two have asymmetric rounding intervals (Review B4).
    for k in (-70..=70).step_by(3) {
        values.push(2f64.powi(k));
        values.push(-(2f64.powi(k)) * 1.0000000000000002);
    }
    let mut src = String::from("fn main() -> Unit ! {Console} {\n");
    // Computed, not parsed: 2^-44 from an exact division.
    src.push_str("  println(show(1.0 / 17592186044416.0));\n");
    for v in &values {
        src.push_str(&format!("  println(show({:e}));\n", v));
    }
    src.push_str("  println(show(0.0 - 0.0));\n  println(show(-0.0))\n}\n");
    let (out, ending) = parity_src(&dir, "floats", &src, false);
    assert_eq!(ending, Ending::Exit0);
    let mut expected = format!("{:?}\n", 2f64.powi(-44));
    for v in &values {
        expected.push_str(&format!("{:?}\n", v));
    }
    expected.push_str("0.0\n-0.0\n");
    assert_eq!(out, expected, "show must be Rust's {{:?}} exactly");
    assert!(out.starts_with("5.684341886080802e-14\n"), "{}", out);
}

/// `1 - 2^-54` rounds to `1`; a fused multiply-add keeps the difference.
#[test]
fn array_dot_rounds_every_step() {
    let dir = TempDir::new("dot");
    let src = "@exact\nfn d() -> Float {\n  let e = 1.0 / 134217728.0\n  array::dot([1.0, 1.0 + e], [-1.0, 1.0 - e])\n}\nfn main() ! Console {\n  println(show(d()))\n}\n";
    let (out, end) = parity_src(&dir, "dot", src, false);
    assert_eq!((out.as_str(), end), ("0.0\n", Ending::Exit0));
}

/// `float::checked_to_int` is total: `None` for NaN, the infinities and
/// values outside `Int`, the truncation otherwise, so a `total fn` can use it.
#[test]
fn float_checked_to_int_is_total_and_agrees() {
    let dir = TempDir::new("checked-to-int");
    let src = "total fn isqrt(n: Int) -> Int\n  requires n >= 0\n{\n  match float::checked_to_int(sqrt(to_float(n))) {\n    Some(r) => r,\n    None => 0,\n  }\n}\nfn main() ! Console {\n  let inf = 1.0 / 0.0\n  for x in [0.0 / 0.0, inf, 0.0 - inf, 9223372036854775808.0, 9223372036854774784.0, -9223372036854775808.0, -9223372036854777856.0, -2.7, 2.7, -0.0] {\n    println(show(float::checked_to_int(x)))\n  }\n  println(show(isqrt(17)))\n}\n";
    let (out, end) = parity_src(&dir, "checked_to_int", src, false);
    assert_eq!(
        (out.as_str(), end),
        ("None\nNone\nNone\nNone\nSome(9223372036854774784)\nSome(-9223372036854775808)\nNone\nSome(-2)\nSome(2)\nSome(0)\n4\n", Ending::Exit0)
    );
}

#[test]
fn integer_edge_cases_agree() {
    let dir = TempDir::new("ints");
    let src = "fn main() -> Unit ! {Console} {\n  let min = -9223372036854775807 - 1;\n  println(show(int::rem(min, -1)));\n  println(show(int::rem(min, -1) == 0));\n  println(show(int::quot(-7, 2)));\n  println(show(int::rem(-7, 2)));\n  println(show(int::rem(7, -2)));\n  println(show(min));\n  println(show(wrapping_add(9223372036854775807, 1)));\n  println(show(wrapping_mul(min, -1)));\n  println(show(bit_shr(-1, 60)))\n}\n";
    let (out, ending) = parity_src(&dir, "ints", src, false);
    assert_eq!(ending, Ending::Exit0);
    assert_eq!(out, "0\ntrue\n-3\n-1\n1\n-9223372036854775808\n-9223372036854775808\n-9223372036854775808\n15\n");
}

#[test]
fn f32_from_int_does_not_double_round() {
    let dir = TempDir::new("f32-from-int");
    let src = r#"fn to_f32(n: Int) -> F32 { from_int(n) }

fn main() ! Console {
  let lo = -9223372036854775807 - 1
  let hi = 9223372036854775807
  let lit: F32 = 9007199791611905
  println(show(to_f32(9007199791611905)))
  println(show(lit))
  println(show(to_f32(-9007199791611905)))
  println(show(to_f32(9007199791611904)))
  println(show(to_f32(9007200865353728)))
  println(show(to_f32(hi)))
  println(show(to_f32(lo)))
}
"#;
    let (out, ending) = parity_src(&dir, "f32_from_int", src, true);
    assert_eq!(ending, Ending::Exit0);
    let expected = [
        9007199791611905_i64 as f32,
        9007199791611905_i64 as f32,
        (-9007199791611905_i64) as f32,
        9007199791611904_i64 as f32,
        9007200865353728_i64 as f32,
        i64::MAX as f32,
        i64::MIN as f32,
    ]
    .iter()
    .map(|v| format!("{:?}\n", v))
    .collect::<String>();
    assert_eq!(out, expected);
}

#[test]
fn range_edge_of_int_operations_do_not_overflow() {
    let dir = TempDir::new("range-edges");
    let src = r#"use std::list

total fn check_edges() -> String {
  let lo = -9223372036854775807 - 1
  let hi = 9223372036854775807
  let l1 = list::to_array(range::to_list(range(0, lo)))
  let l2 = list::to_array(range::to_list(range(hi, -1)))
  let l3 = list::to_array(range::to_list(range(lo, lo)))
  let l4 = list::to_array(range::to_list(range(lo, lo + 1)))
  let l5 = list::to_array(range::to_list(range(lo, lo + 2)))
  let l6 = list::to_array(range::to_list(range(hi - 2, hi)))
  let l7 = list::to_array(range::to_list(range(-2, 2)))
  let l8 = list::to_array(range::to_list(range(-1, 0)))

  let f1 = range::fold(range(1, lo), 42, fn(a, x) { a + x })
  let f2 = range::fold(range(hi, lo), 7, fn(a, x) { a + x })
  let f3 = range::fold(range(-2, 2), [], fn(a, x) { push(a, x) })
  let f4 = range::fold(range(-1, 0), [], fn(a, x) { push(a, x) })

  let m1 = range::map(range(1, lo), fn(x) { x })
  let m2 = range::map(range(lo, lo + 2), fn(x) { x == lo })
  let m3 = range::map(range(hi - 2, hi), fn(x) { hi - x })

  let fl1 = range::filter(range(1, lo), fn(_) { true })
  let fl2 = range::filter(range(-2, 2), fn(x) { x != 0 })

  let a1 = range::any(range(1, lo), fn(_) { true })
  let a2 = range::any(range(lo, 0), fn(x) { x == lo })
  let a3 = range::any(range(lo, hi), fn(x) { x == lo })
  let a4 = range::any(range(-2, 2), fn(x) { x == -1 })
  let a5 = range::any(range(-2, 2), fn(x) { x == 1 })
  let a6 = range::any(range(-2, 2), fn(x) { x == 5 })

  let b1 = range::all(range(1, lo), fn(_) { false })
  let b2 = range::all(range(lo, 0), fn(x) { x > lo })
  let b3 = range::all(range(lo, hi), fn(x) { x > lo })
  let b4 = range::all(range(-2, 2), fn(x) { x < 2 })
  let b5 = range::all(range(-2, 2), fn(x) { x != -1 })
  let b6 = range::all(range(-2, 2), fn(x) { x != 1 })

  let s1 = "{show(l1)}|{show(l2)}|{show(l3)}|{show(l4)}|{show(l5)}|{show(l6)}|{show(l7)}|{show(l8)}"
  let s2 = "{f1}|{f2}|{show(f3)}|{show(f4)}"
  let s3 = "{show(m1)}|{show(m2)}|{show(m3)}|{show(fl1)}|{show(fl2)}"
  let s4 = "{a1},{a2},{a3},{a4},{a5},{a6}|{b1},{b2},{b3},{b4},{b5},{b6}"
  "{s1}\n{s2}\n{s3}\n{s4}"
}

fn main() ! Console {
  println(check_edges())
}
"#;
    let (out, ending) = parity_src(&dir, "range_edges", src, true);
    assert_eq!(ending, Ending::Exit0);
    assert_eq!(
        out,
        "[]|[]|[]|[-9223372036854775808]|[-9223372036854775808, -9223372036854775807]|[9223372036854775805, 9223372036854775806]|[-2, -1, 0, 1]|[-1]\n\
         42|7|[-2, -1, 0, 1]|[-1]\n\
         []|[true, false]|[2, 1]|[]|[-2, -1, 1]\n\
         false,true,true,true,true,false|true,false,false,true,false,false\n"
    );
}

const ASK_LOG: &str = "effect Ask {\n  ask() -> Int,\n}\n\neffect Log {\n  log(msg: String) -> Unit,\n}\n\n\
fn outer(body: () -> a ! {Ask | e}) -> a ! e {\n  handle body() {\n    ask() => resume(100),\n  }\n}\n\n\
fn inner(body: () -> a ! {Ask, Ask | e}) -> a ! {Ask | e} {\n  handle body() {\n    ask() => resume(ask() + 1),\n  }\n}\n\n\
fn logs(body: () -> a ! {Log | e}) -> (a, Int) ! e {\n  handle body() state n = 0 {\n    return(x) => (x, n * 10),\n    log(m) => {\n      n = n + str::char_len(m)\n      resume()\n    }\n  }\n}\n\n";

#[test]
fn nested_same_effect_handlers_shadow_and_pass_through() {
    let dir = TempDir::new("nested");
    let src = format!(
        "{}fn main() -> Unit ! {{Console}} {{\n  println(show(outer(fn() {{ inner(fn() {{ ask() * 2 }}) }})));\n  println(show(outer(fn() {{ logs(fn() {{ log(\"abc\"); log(\"de\"); ask() + 5 }}) }})));\n  println(show(outer(fn() {{ ask() + outer(fn() {{ ask() + 1 }}) }})))\n}}\n",
        ASK_LOG
    );
    let (out, ending) = parity_src(&dir, "nested", &src, true);
    assert_eq!(ending, Ending::Exit0);
    // inner answers the body (its clause asks outer: 100 + 1); logs passes
    // Ask through to outer; the innermost outer shadows the outer one.
    assert_eq!(out, "202\n(105, 50)\n201\n");
}

#[test]
fn non_identity_return_clauses_agree() {
    let dir = TempDir::new("return");
    let src = "effect Tick {\n  tick() -> Unit,\n}\n\n\
fn count(body: () -> a ! {Tick | e}) -> (a, Int) ! e {\n  handle body() state n = 0 {\n    return(x) => (x, n * 10),\n    tick() => {\n      n = n + 1\n      resume()\n    }\n  }\n}\n\n\
fn label(body: () -> Int ! e) -> String ! e {\n  handle body() {\n    return(x) => \"got \" ++ show(x * 2),\n  }\n}\n\n\
fn main() -> Unit ! {Console} {\n  println(show(count(fn() { tick(); tick(); println(\"mid\"); tick(); \"done\" })));\n  println(label(fn() { 21 }));\n  println(show(count(fn() { label(fn() { tick(); 4 }) })))\n}\n";
    let (out, ending) = parity_src(&dir, "return", src, true);
    assert_eq!(ending, Ending::Exit0);
    assert_eq!(out, "mid\n(\"done\", 30)\ngot 42\n(\"got 8\", 10)\n");
}

#[test]
fn aborting_handlers_release_live_heap_values() {
    let dir = TempDir::new("abort");
    let src = "effect Fail {\n  fail(msg: String) -> Never,\n}\n\n\
fn attempt(body: () -> a ! {Fail | e}) -> Result[a, String] ! e {\n  handle body() {\n    return(x) => Ok(x),\n    fail(msg) => Err(msg),\n  }\n}\n\n\
fn work(n: Int) -> Int ! {Fail} {\n  let xs = range(0, n);\n  let label = \"items:\" ++ show(len(xs));\n  let ys = xs.map(fn(x) { show(x) ++ label });\n  if n > 3 { fail(\"too many: \" ++ show(len(ys))) } else { len(ys) }\n}\n\n\
fn main() -> Unit ! {Console} {\n  println(show(attempt(fn() { work(2) })));\n  println(show(attempt(fn() { work(10) })));\n  println(show(attempt(fn() { let big = to_array(range(0, 100)); let s = show(big); if str::char_len(s) > 5 { fail(str::slice(s, 0, 5)) } else { 0 } })));\n  let kept = [\"a\", \"b\"];\n  println(show(attempt(fn() { let more = push(kept, \"c\"); fail(show(more)) })));\n  println(show(kept))\n}\n";
    let (out, ending) = parity_src(&dir, "abort", src, true);
    assert_eq!(ending, Ending::Exit0);
    assert_eq!(out, "Ok(2)\nErr(\"too many: 10\")\nErr(\"[0, 1\")\nErr(\"[\\\"a\\\", \\\"b\\\", \\\"c\\\"]\")\n[\"a\", \"b\"]\n");
}

#[test]
fn utf8_strings_slice_by_scalar_values() {
    let dir = TempDir::new("utf8");
    let src = "fn main() -> Unit ! {Console} {\n  let s = \"héllo wörld 🙂 中文\";\n  println(show(str::char_len(s)));\n  println(str::slice(s, 1, 4));\n  println(str::slice(s, 12, 13));\n  println(show(str::slice(s, 14, 16)));\n  println(show(str::slice(s, 3, 3)));\n  println(show(s));\n  println(show(\"tab\\there \\\"q\\\" back\\\\slash\\nnl\"))\n}\n";
    let (out, ending) = parity_src(&dir, "utf8", src, true);
    assert_eq!(ending, Ending::Exit0);
    assert_eq!(out, "16\néll\n🙂\n\"中文\"\n\"\"\n\"héllo wörld 🙂 中文\"\n\"tab\\there \\\"q\\\" back\\\\slash\\nnl\"\n");
}

#[test]
fn sorted_dict_and_array_equality_and_ordering_agree() {
    let dir = TempDir::new("compare");
    let src = "fn main() -> Unit ! {Console} {\n  let a = sorted_dict::from_array([(3, \"c\"), (1, \"a\"), (2, \"b\")]);\n  let b = sorted_dict::insert(sorted_dict::insert(sorted_dict::insert(sorted_dict::empty(), 1, \"a\"), 2, \"b\"), 3, \"c\");\n  println(show(sorted_dict::entries(a)));\n  println(show(a == b));\n  println(show(a < sorted_dict::insert(b, 4, \"d\")));\n  println(show(sorted_dict::insert(b, 0, \"z\") < a));\n  println(show(sorted_dict::insert(a, 2, \"q\") == b));\n  println(show([1, 2, 3] == [1, 2, 3]));\n  println(show([1, 2] < [1, 2, 0]));\n  println(show([2] > [1, 9, 9]));\n  println(show(\"abc\" < \"abd\"));\n  println(show(\"é\" > \"z\"));\n  println(show((\"x\", 1.5) < (\"x\", 2.0)));\n  println(show({x: 1, y: 2} == {y: 2, x: 1}));\n  println(show([0.0 / 0.0] == [0.0 / 0.0]));\n  println(show(sorted_dict::get(a, 2)));\n  println(show(sorted_dict::get(a, 9)))\n}\n";
    let (out, ending) = parity_src(&dir, "compare", src, true);
    assert_eq!(ending, Ending::Exit0);
    assert_eq!(out, "[(1, \"a\"), (2, \"b\"), (3, \"c\")]\ntrue\ntrue\ntrue\nfalse\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue\nSome(\"b\")\nNone\n");
}

#[test]
fn traps_agree_on_category_and_prior_output() {
    let dir = TempDir::new("traps");
    let cases = [
        ("overflow", "  println(show(9223372036854775807 + 1))", "arithmetic"),
        ("mul_overflow", "  let big = 3037000500;\n  println(show(big * big))", "arithmetic"),
        ("div_zero", "  let z = 0;\n  println(show(int::quot(7, z)))", "arithmetic"),
        ("rem_zero", "  let z = 0;\n  println(show(int::rem(7, z)))", "arithmetic"),
        ("oob", "  let xs = [1, 2, 3];\n  println(show(xs[5]))", "bounds"),
        ("negative_index", "  let xs = [1, 2, 3];\n  println(show(xs[0 - 1]))", "bounds"),
        ("slice", "  println(str::slice(\"héllo\", 2, 9))", "bounds"),
        ("to_int", "  println(show(to_int(0.0 / 0.0)))", "conversion"),
    ];
    std::thread::scope(|s| {
        for (name, body, cat) in cases {
            let dir = &dir;
            s.spawn(move || {
                let src = format!("fn main() -> Unit ! {{Console}} {{\n  println(\"before\");\n{}\n}}\n", body);
                let (out, ending) = parity_src(dir, name, &src, name == "oob");
                assert_eq!(out, "before\n", "{}", name);
                assert_eq!(ending, Ending::Trap(cat.to_string()), "{}", name);
            });
        }
    });
    let src = "fn need(x: Int) -> Int\n  requires x > 0\n{\n  x\n}\n\nfn main() -> Unit ! {Console} {\n  println(show(need(2)));\n  let n = int::rem(str::char_len(\"abc\") * 7, 5) - 2;\n  println(show(need(n)))\n}\n";
    let (out, ending) = parity_src(&dir, "contract", src, false);
    assert_eq!((out.as_str(), ending), ("2\n", Ending::Trap("contract:requires".into())));
}

// ---------------------------------------------------------------------------
// Seeded program generator

/// SplitMix64: deterministic across platforms and runs.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo + 1) as u64) as i64
    }

    fn lit(&mut self, lo: i64, hi: i64) -> String {
        let n = self.range(lo, hi);
        if n < 0 {
            format!("({})", n)
        } else {
            n.to_string()
        }
    }

    fn nonzero(&mut self, m: i64) -> String {
        let n = self.range(1, m);
        if self.below(3) == 0 {
            format!("({})", -n)
        } else {
            n.to_string()
        }
    }

    fn pick<'a>(&mut self, xs: &'a [String]) -> &'a str {
        &xs[self.below(xs.len() as u64) as usize]
    }

    /// An Int expression over `vars`; magnitudes stay far from overflow
    /// (multiplication only by small literals, recursion folded with `rem`).
    fn int(&mut self, vars: &[String], depth: u32) -> String {
        if depth == 0 || self.below(4) == 0 {
            return if !vars.is_empty() && self.below(3) != 0 { self.pick(vars).to_string() } else { self.lit(-20, 20) };
        }
        let d = depth - 1;
        match self.below(11) {
            0 | 1 => format!("({} + {})", self.int(vars, d), self.int(vars, d)),
            2 => format!("({} - {})", self.int(vars, d), self.int(vars, d)),
            3 => format!("({} * {})", self.int(vars, d), self.lit(-9, 9)),
            4 => format!("int::rem({}, {})", self.int(vars, d), self.nonzero(9)),
            5 => format!("int::quot({}, {})", self.int(vars, d), self.nonzero(9)),
            6 => format!("(if {} {{ {} }} else {{ {} }})", self.boolean(vars, d), self.int(vars, d), self.int(vars, d)),
            7 => format!("max({}, {})", self.int(vars, d), self.int(vars, d)),
            8 => format!("min({}, {})", self.int(vars, d), self.int(vars, d)),
            9 => format!("bit_xor({}, {})", self.int(vars, d), self.int(vars, d)),
            _ => format!("abs({})", self.int(vars, d)),
        }
    }

    fn boolean(&mut self, vars: &[String], depth: u32) -> String {
        let d = depth.saturating_sub(1);
        match self.below(7) {
            0 => format!("({} < {})", self.int(vars, d), self.int(vars, d)),
            1 => format!("({} == {})", self.int(vars, d), self.int(vars, d)),
            2 => format!("({} >= {})", self.int(vars, d), self.int(vars, d)),
            3 => format!("({} != {})", self.int(vars, d), self.int(vars, d)),
            4 if depth > 0 => format!("({} and {})", self.boolean(vars, d), self.boolean(vars, d)),
            5 if depth > 0 => format!("({} or {})", self.boolean(vars, d), self.boolean(vars, d)),
            _ => if self.below(2) == 0 { "true" } else { "false" }.to_string(),
        }
    }

    fn float(&mut self, vars: &[String], depth: u32) -> String {
        const LITS: [&str; 8] = ["0.1", "2.5", "1e-7", "3.0e20", "0.3", "1.0", "1234.5678", "6.02e23"];
        if depth == 0 || self.below(4) == 0 {
            return if self.below(2) == 0 { format!("to_float({})", self.int(vars, 1)) } else { LITS[self.below(LITS.len() as u64) as usize].to_string() };
        }
        let d = depth - 1;
        match self.below(6) {
            0 => format!("({} + {})", self.float(vars, d), self.float(vars, d)),
            1 => format!("({} - {})", self.float(vars, d), self.float(vars, d)),
            2 => format!("({} * {})", self.float(vars, d), self.float(vars, d)),
            3 => format!("({} / {}.0)", self.float(vars, d), self.range(1, 9)),
            4 => format!("sqrt(abs({}))", self.float(vars, d)),
            _ => format!("(to_float({}) / 7.0)", self.int(vars, d)),
        }
    }
}

fn vars(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| s.to_string()).collect()
}

/// A pure program: helpers, a `decreases` loop, arrays, maps, floats.
fn pure_program(rng: &mut Rng) -> String {
    let xy = vars(&["x", "y"]);
    let mut s = String::new();
    s.push_str(&format!("fn h1(x: Int, y: Int) -> Int {{\n  {}\n}}\n\n", rng.int(&xy, 3)));
    s.push_str(&format!("fn h2(x: Int) -> Float {{\n  {}\n}}\n\n", rng.float(&vars(&["x"]), 3)));
    s.push_str(&format!(
        "fn steps(i: Int, acc: Int) -> Int\n  decreases i\n{{\n  if i <= 0 {{ acc }} else {{ steps(i - 1, int::rem({}, 100003)) }}\n}}\n\n",
        rng.int(&vars(&["i", "acc"]), 2)
    ));
    s.push_str("fn main() -> Unit ! {Console} {\n");
    s.push_str(&format!("  let a = {};\n", rng.int(&[], 3)));
    s.push_str(&format!("  let b = {};\n", rng.int(&vars(&["a"]), 3)));
    s.push_str(&format!("  let xs = to_array(range(0, {}));\n", rng.range(0, 8)));
    s.push_str(&format!("  let ys = map(xs, fn(v) {{ {} }});\n", rng.int(&vars(&["a", "v"]), 2)));
    s.push_str("  println(show(a) ++ \" \" ++ show(b));\n");
    s.push_str("  println(show(h1(a, b)));\n");
    s.push_str("  println(show(h2(b)));\n");
    s.push_str(&format!("  println(show(h2({})));\n", rng.int(&vars(&["a", "b"]), 2)));
    s.push_str("  println(show(ys));\n");
    s.push_str(&format!("  println(show(filter(ys, fn(v) {{ {} }})));\n", rng.boolean(&vars(&["v", "a"]), 2)));
    s.push_str(&format!("  println(show(fold(ys, {}, fn(acc, v) {{ int::rem({}, 1000003) }})));\n", rng.lit(-5, 5), rng.int(&vars(&["acc", "v", "a"]), 2)));
    s.push_str(&format!("  println(show(steps({}, a)));\n", rng.range(0, 12)));
    s.push_str("  println(show((a, h2(a), \"s\" ++ show(b))));\n");
    s.push_str(&format!("  let m = sorted_dict::from_array(map(xs, fn(v) {{ (int::rem({}, 5), show(v)) }}));\n", rng.int(&vars(&["v", "a"]), 2)));
    s.push_str("  println(show(sorted_dict::entries(m)));\n");
    s.push_str(&format!("  println(show(sorted_dict::get(m, {})));\n", rng.range(-4, 4)));
    s.push_str(&format!("  println(show(ys == map(xs, fn(v) {{ {} }})));\n", rng.int(&vars(&["a", "v"]), 1)));
    s.push_str("  println(show(ys < xs));\n");
    s.push_str(&format!("  println(show({}))\n", rng.float(&vars(&["a", "b"]), 3)));
    s.push_str("}\n");
    s
}

const STATE_PRELUDE: &str = "effect State {\n  get() -> Int,\n  put(v: Int) -> Unit,\n}\n\neffect Fail {\n  fail(msg: String) -> Never,\n}\n\n\
fn run_state(s0: Int, body: () -> a ! {State | e}) -> (a, Int) ! e {\n  handle body() state s = s0 {\n    return(x) => (x, s),\n    get() => resume(s),\n    put(v) => {\n      s = v\n      resume()\n    }\n  }\n}\n\n\
fn attempt(body: () -> a ! {Fail | e}) -> Result[a, String] ! e {\n  handle body() {\n    return(x) => Ok(x),\n    fail(msg) => Err(msg),\n  }\n}\n\n\
fn bump(k: Int) -> Int ! {State} {\n  put(int::rem(get() + k, 1000003));\n  get()\n}\n\n";

/// Statements of a `run_state` body; `vars` grows with each `let`.
fn state_stmts(rng: &mut Rng, vars: &mut Vec<String>, n: usize, out: &mut String, indent: &str) {
    for _ in 0..n {
        match rng.below(6) {
            0 => {
                let v = format!("t{}", vars.len());
                out.push_str(&format!("{}let {} = get();\n", indent, v));
                vars.push(v);
            }
            1 | 2 => out.push_str(&format!("{}put(int::rem({}, 1000003));\n", indent, rng.int(vars, 2))),
            3 => out.push_str(&format!("{}println(\"s=\" ++ show(get()));\n", indent)),
            4 => out.push_str(&format!("{}if {} {{ put({}) }};\n", indent, rng.boolean(vars, 1), rng.int(vars, 2))),
            _ => out.push_str(&format!("{}println(show(bump({})));\n", indent, rng.int(vars, 1))),
        }
    }
}

/// A stateful program: a state handler with a return clause, an aborting
/// handler around it, and effectful lambdas passed to the prelude.
fn stateful_program(rng: &mut Rng) -> String {
    let mut s = String::from(STATE_PRELUDE);
    s.push_str("fn main() -> Unit ! {Console} {\n");
    // 1. Plain state.
    let mut vs = vars(&["t0"]);
    s.push_str(&format!("  let r1 = run_state({}, fn() {{\n    let t0 = get();\n", rng.lit(-50, 50)));
    let n = rng.range(2, 6) as usize;
    state_stmts(rng, &mut vs, n, &mut s, "    ");
    s.push_str(&format!("    {}\n  }});\n  println(show(r1));\n", rng.int(&vs, 2)));
    // 2. State under an aborting handler (may or may not fail).
    let mut vs = vars(&["t0"]);
    s.push_str(&format!("  let r2 = attempt(fn() {{\n    run_state({}, fn() {{\n      let t0 = get();\n", rng.lit(-50, 50)));
    let n = rng.range(1, 4) as usize;
    state_stmts(rng, &mut vs, n, &mut s, "      ");
    s.push_str(&format!("      if get() > {} {{ fail(\"over \" ++ show(get())) }} else {{ () }};\n", rng.lit(-30, 60)));
    let n = rng.range(0, 3) as usize;
    state_stmts(rng, &mut vs, n, &mut s, "      ");
    s.push_str(&format!("      show({})\n    }})\n  }});\n  println(show(r2));\n", rng.int(&vs, 2)));
    // 3. An effectful lambda through fold and map.
    s.push_str(&format!(
        "  let r3 = run_state({}, fn() {{ fold(range(0, {}), 0, fn(acc, v) {{ int::rem(acc + bump({}), 1000003) }}) }});\n  println(show(r3));\n",
        rng.lit(-10, 10),
        rng.range(0, 7),
        rng.int(&vars(&["v", "acc"]), 1)
    ));
    s.push_str(&format!("  let r4 = run_state({}, fn() {{ range(0, {}).map(fn(v) {{ bump(v) * 2 }}) }});\n  println(show(r4))\n", rng.lit(0, 9), rng.range(0, 5)));
    s.push_str("}\n");
    s
}

#[test]
fn seeded_generated_programs_agree() {
    const SEED: u64 = 0x6b65_725f_6469_6666; // "ker_diff"
    const PROGRAMS: usize = 30;
    let dir = TempDir::new("fuzz");
    let mut rng = Rng(SEED);
    let programs: Vec<(String, String)> = (0..PROGRAMS)
        .map(|i| {
            let src = if i % 2 == 0 { pure_program(&mut rng) } else { stateful_program(&mut rng) };
            (format!("gen{:02}", i), src)
        })
        .collect();
    // Deterministic: the same seed yields the same programs.
    let mut again = Rng(SEED);
    assert_eq!(pure_program(&mut again), programs[0].1);
    // `KER_DIFF_DUMP=dir` keeps the generated programs for inspection.
    if let Ok(dump) = std::env::var("KER_DIFF_DUMP") {
        let _ = std::fs::create_dir_all(&dump);
        for (name, src) in &programs {
            let _ = std::fs::write(Path::new(&dump).join(format!("{}.ker", name)), src);
        }
    }

    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    let results: Vec<(String, Ending, usize)> = std::thread::scope(|s| {
        let chunks: Vec<&[(String, String)]> = programs.chunks(PROGRAMS.div_ceil(threads)).collect();
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|chunk| {
                let dir = &dir;
                s.spawn(move || {
                    chunk
                        .iter()
                        .enumerate()
                        .map(|(k, (name, src))| {
                            let (out, ending) = parity_src(dir, name, src, k == 0);
                            (name.clone(), ending, out.lines().count())
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(results.len(), PROGRAMS);
    if std::env::var("KER_DIFF_DUMP").is_ok() {
        for r in &results {
            eprintln!("{}: {:?}, {} line(s)", r.0, r.1, r.2);
        }
    }
    // The generator is meant to produce mostly clean runs with real output;
    // a trap is fine (both back ends agreed on it), but not the norm.
    let clean = results.iter().filter(|r| r.1 == Ending::Exit0).count();
    assert!(clean >= PROGRAMS * 4 / 5, "too many generated programs trapped: {:?}", results);
    assert!(results.iter().all(|r| r.2 >= 3), "every program prints several lines: {:?}", results);
}

#[test]
fn unannotated_recursive_functions_specialize_at_their_callers_types() {
    // A use inside a function's own recursive group is at the group's type,
    // and lowering needs its type arguments like any other use's.
    let dir = TempDir::new("recursive_groups");
    let cases: [(&str, &str, &str); 12] = [
        ("self", "fn f(n, x) { if n <= 0 { [x] } else { f(n - 1, x) } }\nfn main() ! Console { println(show(f(2, \"a\"))); println(show(f(1, 3))) }\n", "[\"a\"]\n[3]\n"),
        ("member_order", "fn f(n, x, y) { if n <= 0 { show(x) ++ \"/\" ++ show(y) } else { g(n - 1, y, x) } }\nfn g(n, a, b) { if n <= 0 { show(a) ++ \":\" ++ show(b) } else { f(n - 1, b, a) } }\nfn main() ! Console { println(f(3, 1, \"s\")); println(f(2, 1, \"s\")); println(g(1, true, 2.5)) }\n", "\"s\":1\n1/\"s\"\n2.5/true\n"),
        ("open_in_caller", "fn f(n) { if n <= 0 { 0 } else { g(n - 1, []) } }\nfn g(n, x) { if n <= 0 { len(x) } else { f(n - 1) } }\nfn main() ! Console { println(show(f(3))); println(show(g(0, [\"a\", \"b\"]))) }\n", "0\n2\n"),
        ("open_in_caller_defaulted", "fn g(n, xs) { if len(xs) == 0 { f(n) } else { let y = xs[0] + xs[0]\n  len([y]) } }\nfn f(n) { if n <= 0 { 0 } else { g(n - 1, []) } }\nfn main() ! Console { println(show(f(3))); println(show(g(0, [2]))) }\n", "0\n1\n"),
        ("open_in_caller_show", "fn f(n) { if n <= 0 { \"\" } else { g(n - 1, []) } }\nfn g(n, x) { if n <= 0 { show(x) } else { f(n - 1) } }\nfn main() ! Console { println(f(3)); println(g(0, [1, 2])) }\n", "[]\n[1, 2]\n"),
        ("partly_annotated", "fn f(n: Int, x) -> Array[a] { if n <= 0 { [x, x] } else { f(n - 1, x) } }\nfn h(n, x: a) { if n <= 0 { show(x) } else { h(n - 1, x) } }\nfn main() ! Console { println(show(f(2, \"c\"))); println(h(3, [1])) }\n", "[\"c\", \"c\"]\n[1]\n"),
        ("as_value", "fn apply(g, a, b) { g(a, b) }\nfn f(n, x) { if n <= 0 { [x] } else { let k = f; k(n - 1, x) } }\nfn h(n, x) { if n <= 0 { [x] } else { apply(h, n - 1, x) } }\nfn main() ! Console { println(show(f(2, \"a\"))); println(show(h(2, 7))) }\n", "[\"a\"]\n[7]\n"),
        ("inferred_bounds", "trait T[a] { fn t(self: a) -> String }\ntype Box[a] = B(Array[a])\nimpl T[Box[Int]] { fn t(self) = \"int\" }\nimpl T[Box[String]] { fn t(self) = \"str\" }\nfn f(n, xs) { if n <= 0 { B(xs).t() } else { g(n - 1, xs) } }\nfn g(n, xs) { if n <= 0 { show(xs) ++ f(0, xs) } else { f(n - 1, xs) } }\nfn sum_all(c, acc) { match next(c) { Some((x, rest)) => sum_all(rest, acc + x), None => acc } }\nfn main() ! Console { println(f(3, [1])); println(g(2, [\"a\"])); println(show(sum_all(iter([4, 5]), 0))); println(show(sum_all(iter([0.5]), 0.25))) }\n", "[1]int\n[\"a\"]str\n9\n0.75\n"),
        ("effect_rows", "fn rep(n, g) { if n <= 0 { () } else { g(); rep(n - 1, g) } }\nfn ping(n, g) { if n <= 0 { 0 } else { g(n); pong(n - 1, g) } }\nfn pong(n, g) { if n <= 0 { 1 } else { ping(n - 1, g) } }\nfn main() ! Console { rep(2, fn() { println(\"hi\") }); println(show(ping(3, fn(i) { println(show(i)) }))); println(show(pong(2, fn(i) { () }))) }\n", "hi\nhi\n3\n1\n1\n1\n"),
        ("split_by_annotation", "fn f(n, x) { if n <= 0 { [x] } else { h(n - 1, x) } }\nfn h(n: Int, x: a) -> Array[a] { if n <= 0 { [x, x] } else { f(n - 1, x) } }\nfn main() ! Console { println(show(f(3, \"a\"))); println(show(h(2, 1))); println(show(f(2, true))) }\n", "[\"a\", \"a\"]\n[1, 1]\n[true]\n"),
        ("omitted_default", "fn f(n: Int, x, sep: String = \"-\") { if n <= 0 { show(x) ++ sep } else { f(n - 1, x) } }\nfn main() ! Console { println(f(2, 1)); println(f(1, \"a\", \"+\")) }\n", "1-\n\"a\"-\n"),
        ("two_types", "fn rev(xs, i, acc) { if i >= len(xs) { acc } else { rev(xs, i + 1, [xs[i]] ++ acc) } }\nfn count(xs, i, p) { if i >= len(xs) { 0 } else { (if p(xs[i]) { 1 } else { 0 }) + count(xs, i + 1, p) } }\nfn main() ! Console { println(show(rev([1, 2, 3], 0, []))); println(show(rev([\"a\", \"b\"], 0, []))); println(show(count([1, 5, 9], 0, fn(x) { x > 2 }))); println(show(count([\"x\", \"yy\"], 0, fn(s) { str::char_len(s) > 1 }))) }\n", "[3, 2, 1]\n[\"b\", \"a\"]\n2\n1\n"),
    ];
    for (name, src, want) in cases {
        let (out, end) = parity_src(&dir, name, src, false);
        assert_eq!(end, Ending::Exit0, "{name}");
        assert_eq!(out, want, "{name}");
    }
}

#[test]
fn get_or_evaluates_defaults_and_preserves_owned_values() {
    let dir = TempDir::new("get_or");
    let src = r#"
fn fallback(n: Int) -> Array[Int] ! Console {
  println(show(n))
  [n]
}
fn main() ! Console {
  var xs = [1]
  let d = [0: xs]
  let s = sorted_dict::insert(sorted_dict::empty(), 0, xs)
  xs = push(xs, 2)
  let a = d.get_or(0, fallback(3))
  let b = sorted_dict::get_or(s, 0, fallback(4))
  let c = d.get_or(1, fallback(5))
  let e = sorted_dict::get_or(s, 1, fallback(6))
  println(show((xs, a, b, c, e)))
}
"#;
    let (out, end) = parity_src(&dir, "owned", src, true);
    assert_eq!(end, Ending::Exit0);
    assert_eq!(out, "3\n4\n5\n6\n([1, 2], [1], [1], [5], [6])\n");
}

#[test]
fn user_types_named_like_std_collections_show_as_user_types() {
    let dir = TempDir::new("user_collection_names");
    // 1. Entry-module `struct Set` shadowing prelude `Set`.
    let (out1, end1) = parity_src(
        &dir,
        "shadow_set",
        "struct Set { items: Array[Int], tag: String }\nfn main() ! Console { println(show(Set { items: [1, 2], tag: \"keep\" })) }\n",
        true,
    );
    assert_eq!(end1, Ending::Exit0);
    assert_eq!(out1, "Set { items: [1, 2], tag: \"keep\" }\n");

    // 2. Entry-module `type Set = FooRepr(Array[Int])` must NOT be registered as std Set.
    let (out2, end2) = parity_src(
        &dir,
        "shadow_repr",
        "type Set = FooRepr(Array[Int])\nfn main() ! Console { println(show(FooRepr([3, 1, 2]))) }\n",
        true,
    );
    assert_eq!(end2, Ending::Exit0);
    assert_eq!(out2, "FooRepr([3, 1, 2])\n");

    // 3. Submodule `m::Dict` alongside real std `Dict` / `Set`.
    dir.write("m.ker", "pub struct Dict { items: Array[(Int, Int)], extra: Int }\n");
    let main_p = dir.write(
        "sub_dict.ker",
        "use m\nfn main() ! Console {\n  println(show(m::Dict { items: [(1, 2)], extra: 10 }))\n  println(show([1: 2]))\n  println(show(set::from_array([2, 1])))\n}\n",
    );
    let ev = ker_run(&main_p, &["--eval"]);
    let nat = ker_run(&main_p, &["--native", "--native-only"]);
    assert_eq!(ev.ending, Ending::Exit0, "eval stderr: {}", ev.stderr);
    assert_eq!(nat.ending, Ending::Exit0, "native stderr: {}", nat.stderr);
    assert_eq!(ev.stdout, nat.stdout, "eval vs native mismatch");
    assert_eq!(ev.stdout, "Dict { items: [(1, 2)], extra: 10 }\n[1: 2]\nSet([1, 2])\n");
}

#[test]
fn user_cap_effects_named_readdir_or_writedir_compile_natively() {
    let dir = TempDir::new("user_dir_cap_effects");
    // 1. Entry-module `cap effect ReadDir` shadowing prelude `ReadDir`.
    let (out1, end1) = parity_src(
        &dir,
        "shadow_readdir",
        r#"cap effect ReadDir { ping() -> Int }
fn main() ! Console {
  let v = handle { h.ping() } as h { ping() => resume(42) }
  println("{v}")
}
"#,
        true,
    );
    assert_eq!(end1, Ending::Exit0);
    assert_eq!(out1, "42\n");

    // 2. Submodule `pub cap effect WriteDir` imported into main.
    dir.write("m.ker", "pub cap effect WriteDir { ping() -> Int }\n");
    let main_p = dir.write(
        "sub_writedir.ker",
        r#"use m::{WriteDir, ping}
fn main() ! Console {
  let v = handle { h.ping() } as h { ping() => resume(99) }
  println("{v}")
}
"#,
    );
    let ev = ker_run(&main_p, &["--eval"]);
    let nat = ker_run(&main_p, &["--native", "--native-only"]);
    assert_eq!(ev.ending, Ending::Exit0, "eval stderr: {}", ev.stderr);
    assert_eq!(nat.ending, Ending::Exit0, "native stderr: {}", nat.stderr);
    assert_eq!(ev.stdout, nat.stdout, "eval vs native mismatch");
    assert_eq!(ev.stdout, "99\n");
}
