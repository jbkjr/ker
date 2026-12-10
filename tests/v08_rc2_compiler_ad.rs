//! v0.8-rc2a regression suite (Stream A of the Round-1 audit fix pass).
//!
//! One test per checklist item: monomorphization keys, first-class index-set
//! openers, `tensor::concatenate` shapes, `ad::stop_gradient`, traced
//! control flow, comprehensions and F32 under AD, exact `scatter_add`, the
//! literal-goal fix, flat tuple index sets, `@exact` / `@kernel` /
//! StableHLO hardening, tensor `total fn` obligations, BF16/F16 operators,
//! `Send` and sugar coverage, and the version / CLI / diagnostics polish.
//! Programs that run are checked on `--eval` and on
//! `--native-only --asan --stats` (same stdout, `live_bytes == 0`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use ker::json::Json;
use ker::tensor::stablehlo::validate_stablehlo_mlir;

const KER: &str = env!("CARGO_BIN_EXE_ker");

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ker-v08-rc2a-{}-{}-{}", tag, std::process::id(), n));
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

fn ker_in(dir: &Path, args: &[&str]) -> Output {
    Command::new(KER)
        .args(args)
        .current_dir(dir)
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .unwrap()
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn both(o: &Output) -> String {
    format!("{}\n{}", text(&o.stdout), text(&o.stderr))
}

fn assert_ok(what: &str, o: &Output) {
    assert_eq!(code(o), 0, "{what} failed:\nstdout:\n{}\nstderr:\n{}", text(&o.stdout), text(&o.stderr));
}

fn assert_clean_sanitizers(what: &str, err: &str) {
    for bad in ["AddressSanitizer", "runtime error:", "LeakSanitizer", "UndefinedBehaviorSanitizer"] {
        assert!(!err.contains(bad), "{what}: sanitizer report:\n{err}");
    }
}

fn program_output(stdout: &str) -> String {
    stdout.lines().filter(|l| !l.starts_with("STATS ")).map(|l| format!("{l}\n")).collect()
}

fn stats_for(stdout: &str, label: &str) -> BTreeMap<String, i64> {
    let head = format!("STATS label={label} ");
    let line = stdout
        .lines()
        .find(|l| l.starts_with(&head))
        .unwrap_or_else(|| panic!("no `{head}` line in:\n{stdout}"));
    line[head.len()..]
        .split_whitespace()
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (k.to_string(), v.parse().unwrap()))
        .collect()
}

/// Write `src` as `name.ker` and run it on `--eval` and on
/// `--native-only --asan --stats`: both succeed with the same stdout, no
/// sanitizer report and `live_bytes == 0`. Returns the program's stdout.
fn parity(dir: &Path, name: &str, src: &str) -> String {
    let file = format!("{name}.ker");
    std::fs::write(dir.join(&file), src).unwrap();
    let ev = ker_in(dir, &["run", "--eval", &file]);
    assert_ok(&format!("ker run --eval {file}"), &ev);
    let nat = ker_in(dir, &["run", "--native-only", "--asan", "--stats", &file]);
    assert_clean_sanitizers(&file, &text(&nat.stderr));
    assert_ok(&format!("ker run --native-only --asan --stats {file}"), &nat);
    let eo = text(&ev.stdout);
    let no = text(&nat.stdout);
    assert_eq!(eo, program_output(&no), "{file}: eval/native stdout mismatch");
    assert_eq!(stats_for(&no, "exit")["live_bytes"], 0, "{file}: native heap leaked:\n{no}");
    eo
}

/// `ker check --json` fails with `want` among its diagnostics.
fn check_err(dir: &Path, name: &str, src: &str, want: &str) -> String {
    let file = format!("{name}.ker");
    std::fs::write(dir.join(&file), src).unwrap();
    let o = ker_in(dir, &["check", "--json", &file]);
    let all = both(&o);
    assert_ne!(code(&o), 0, "{name}: expected `{want}`, but the check passed:\n{all}");
    assert!(all.contains(want), "{name}: expected `{want}`:\n{all}");
    all
}

/// `ker check` passes.
fn check_ok(dir: &Path, name: &str, src: &str) {
    let file = format!("{name}.ker");
    std::fs::write(dir.join(&file), src).unwrap();
    let o = ker_in(dir, &["check", &file]);
    assert_ok(&format!("ker check {file}"), &o);
}

/// Both `ker run --eval` and `ker run --native-only` fail with `want` (an
/// error the compiler reports while lowering, after `ker check` passed).
fn run_err_both(dir: &Path, name: &str, src: &str, want: &str) {
    let file = format!("{name}.ker");
    std::fs::write(dir.join(&file), src).unwrap();
    // The rendered report names the code in its header (`E_AD_UNSUPPORTED`
    // is `-- AD UNSUPPORTED --`).
    let header = format!("-- {} ", want.trim_start_matches("E_").replace('_', " "));
    for mode in ["--eval", "--native-only"] {
        let o = ker_in(dir, &["run", mode, &file]);
        let all = both(&o);
        assert_ne!(code(&o), 0, "{name} {mode}: expected `{want}`, but it ran:\n{all}");
        assert!(all.contains(want) || all.contains(&header), "{name} {mode}: expected `{want}`:\n{all}");
    }
}

// ============================================================================
// 1. Monomorphization keys keep shape-generic instances apart
// ============================================================================

#[test]
fn item01_mono_keys_distinguish_index_sets() {
    let t = TempDir::new("mono");
    let out = parity(
        &t.0,
        "tot",
        r#"total fn tot(t: Tensor[Int, n]) -> Int where Ix[n] {
  sum(for i => t[i])
}

fn main() ! Console {
  let a: Tensor[Int, Fin[1]] = tensor::from_array([5])
  let b: Tensor[Int, Fin[3]] = tensor::from_array([1, 2, 3])
  println(show(tot(a)))
  println(show(tot(b)))
  println(show(tot(b)))
}
"#,
    );
    assert_eq!(out, "5\n6\n6\n");

    let out = parity(
        &t.0,
        "generic_mix",
        r#"total fn loss(t: Tensor[Float, n]) -> Float where Ix[n] {
  tensor::sum_strict(t * t)
}

total fn mk() -> Tensor[Float, n] where Ix[n] {
  tensor::ones()
}

total fn tot(t: Tensor[Int, n]) -> Int where Ix[n] {
  sum(for i => t[i])
}

fn main() ! Console {
  let a: Tensor[Float, Fin[3]] = tensor::from_array([1.0, 2.0, 3.0])
  let b: Tensor[Float, Fin[1]] = tensor::from_array([4.0])
  println(show(ad::grad(loss)(a)))
  println(show(ad::grad(loss)(b)))
  let o1: Tensor[Float, Fin[1]] = mk()
  let o3: Tensor[Float, Fin[3]] = mk()
  let o23: Tensor[Float, (Fin[2], Fin[3])] = mk()
  println(show(o1))
  println(show(o3))
  println(show(o23))
  let v6: Tensor[Int, Fin[6]] = tensor::from_array([1, 2, 3, 4, 5, 6])
  println(show(tot(v6)))
  with x <- tensor::sized([10, 20])
  println(show(tot(x)))
  with y <- tensor::sized([1, 1, 1, 1])
  println(show(tot(y)))
}
"#,
    );
    assert_eq!(
        out,
        "tensor([2.0, 4.0, 6.0])\ntensor([8.0])\ntensor([1.0])\ntensor([1.0, 1.0, 1.0])\ntensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])\n21\n30\n4\n"
    );
}

// ============================================================================
// 2. `tensor::sized` / `refine_shape` / `window` are not first-class values
// ============================================================================

#[test]
fn item02_index_set_openers_are_not_values() {
    let t = TempDir::new("setvalue");
    check_err(
        &t.0,
        "sized_value",
        r#"fn main() ! Console {
  let s = tensor::sized
  let forged: Float = s([42.0], fn(x) { 0.0 })
  println(show(forged))
}
"#,
        "E_TENSOR_SET_VALUE",
    );
    check_err(&t.0, "refine_value", "fn main() {\n  let r = tensor::refine_shape\n  ()\n}\n", "E_TENSOR_SET_VALUE");
    check_err(&t.0, "window_value", "fn main() {\n  let w = tensor::window\n  ()\n}\n", "E_TENSOR_SET_VALUE");
}

// ============================================================================
// 3. `tensor::concatenate` shapes: static rejection, dynamic trap on both
// ============================================================================

#[test]
fn item03_concatenate_shape_soundness() {
    let t = TempDir::new("concat");
    check_err(
        &t.0,
        "static_bad",
        r#"fn main() ! Console {
  let a: Tensor[Float, Fin[2]] = tensor::from_array([1.0, 2.0])
  let b: Tensor[Float, Fin[3]] = tensor::from_array([3.0, 4.0, 5.0])
  let bad: Tensor[Float, Fin[7]] = tensor::concatenate(a, b)
  println(show(bad))
}
"#,
        "E_TYPE_MISMATCH",
    );
    let out = parity(
        &t.0,
        "good",
        r#"fn main() ! Console {
  let a: Tensor[Float, Fin[2]] = tensor::from_array([1.0, 2.0])
  let b: Tensor[Float, Fin[3]] = tensor::from_array([3.0, 4.0, 5.0])
  let ok: Tensor[Float, Fin[5]] = tensor::concatenate(a, b)
  println(show(ok))
  with x <- tensor::sized([1.0, 2.0])
  let good: Tensor[Float, Fin[4]] = tensor::concatenate(x, x)
  println(show(good))
  let m1: Tensor[Float, (Fin[1], Fin[2])] = tensor::from_array([1.0, 2.0])
  let m2: Tensor[Float, (Fin[2], Fin[2])] = tensor::from_array([3.0, 4.0, 5.0, 6.0])
  let m3: Tensor[Float, (Fin[3], Fin[2])] = tensor::concatenate(m1, m2)
  println(show(m3))
}
"#,
    );
    assert_eq!(out, "tensor([1.0, 2.0, 3.0, 4.0, 5.0])\ntensor([1.0, 2.0, 1.0, 2.0])\ntensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])\n");

    // A runtime-sized concatenation claimed at the wrong static size traps
    // with `E_TENSOR_SHAPE` on both backends (it used to forge a tensor).
    t.write(
        "dyn_bad.ker",
        r#"fn main() ! Console {
  with x <- tensor::sized([1.0, 2.0])
  let bad: Tensor[Float, Fin[7]] = tensor::concatenate(x, x)
  println(show(bad))
}
"#,
    );
    let ev = ker_in(&t.0, &["run", "--eval", "dyn_bad.ker"]);
    assert_eq!(code(&ev), 3, "{}", both(&ev));
    assert!(both(&ev).contains("E_TENSOR_SHAPE"), "{}", both(&ev));
    let nat = ker_in(&t.0, &["run", "--native-only", "--asan", "dyn_bad.ker"]);
    assert_clean_sanitizers("dyn_bad", &text(&nat.stderr));
    assert_eq!(code(&nat), 3, "{}", both(&nat));
    assert!(both(&nat).contains("E_TENSOR_SHAPE"), "{}", both(&nat));
    assert!(!text(&nat.stdout).contains("tensor("), "a forged tensor was printed: {}", both(&nat));
}

// ============================================================================
// 4. `ad::stop_gradient` survives into the emitted derivative
// ============================================================================

#[test]
fn item04_stop_gradient_in_higher_order_derivatives() {
    let t = TempDir::new("stopgrad");
    let out = parity(
        &t.0,
        "sg",
        r#"total fn f(x: Float) -> Float {
  x * ad::stop_gradient(x)
}

total fn loss(w: Tensor[Float, Fin[2]]) -> Float {
  let d = w - ad::stop_gradient(w * w)
  tensor::sum_strict(d * d)
}

total fn g(w: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] {
  ad::grad(loss)(w)
}

fn main() ! Console {
  println(show(ad::grad(ad::grad(f))(3.0)))
  let w: Tensor[Float, Fin[2]] = tensor::from_array([2.0, 1.0])
  let e1: Tensor[Float, Fin[2]] = tensor::from_array([1.0, 0.0])
  let (_, t) = ad::jvp(g, w, e1)
  println(show(t))
}
"#,
    );
    assert_eq!(out, "0.0\ntensor([2.0, 0.0])\n");
}

// ============================================================================
// 5. Traced values in composite comparisons and `match`
// ============================================================================

#[test]
fn item05_traced_control_flow_is_ad_unsupported() {
    let t = TempDir::new("tracedcf");
    let progs = [
        (
            "tuple_lt",
            r#"total fn f(x: Float) -> Float {
  if (x, 0.0) < (1.0, 0.0) {
    x * x
  } else {
    5.0 * x * x
  }
}

fn main() ! Console {
  println(show(ad::grad(f)(1.0)))
}
"#,
        ),
        (
            "array_eq",
            r#"total fn f(x: Float) -> Float {
  if [x, 1.0] == [0.0, 1.0] {
    x * x
  } else {
    5.0 * x * x
  }
}

fn main() ! Console {
  println(show(ad::grad(f)(1.0)))
}
"#,
        ),
        (
            "float_match",
            r#"total fn f(x: Float) -> Float {
  match x {
    0.0 => 1.0,
    _ => x * x,
  }
}

fn main() ! Console {
  println(show(ad::grad(f)(1.0)))
}
"#,
        ),
    ];
    for (name, src) in progs {
        run_err_both(&t.0, name, src, "E_AD_UNSUPPORTED");
    }
}

// ============================================================================
// 6. Comprehensions, `reduce_sum(for ...)` and F32 under AD and `@kernel`
// ============================================================================

#[test]
fn item06_comprehensions_and_f32_under_ad_and_kernel() {
    let t = TempDir::new("compad");
    let out = parity(
        &t.0,
        "comp",
        r#"total fn sq(v: Tensor[Float, Fin[3]]) -> Float {
  let w: Tensor[Float, Fin[3]] = [i => v[i] * v[i]]
  tensor::sum_strict(w)
}

total fn rs(x: Tensor[Float, Fin[3]]) -> Float {
  reduce_sum(for i => x[i] * x[i])
}

total fn cube32(x: F32) -> F32 {
  x * x * x
}

fn main() ! Console {
  let v: Tensor[Float, Fin[3]] = tensor::from_array([1.0, 2.0, 3.0])
  println(show(ad::grad(sq)(v)))
  println(show(ad::grad(rs)(v)))
  let two: F32 = 2.0
  let one: F32 = 1.0
  println(show(ad::jvp(cube32, two, one)))
}
"#,
    );
    assert_eq!(out, "tensor([2.0, 4.0, 6.0])\ntensor([2.0, 4.0, 6.0])\n(8.0, 12.0)\n");

    let src = r#"total fn obj(x: Tensor[F64, Fin[3]]) -> Float {
  reduce_sum(for i => x[i] * x[i])
}

@kernel
total fn kg(x: Tensor[F64, Fin[3]]) -> Tensor[F64, Fin[3]] {
  ad::grad(obj)(x)
}

fn main() ! Console {
  let x: Tensor[F64, Fin[3]] = tensor::from_array([1.0, 2.0, 3.0])
  println(show(kg(x)))
}
"#;
    assert_eq!(parity(&t.0, "kernel_comp", src), "tensor([2.0, 4.0, 6.0])\n");
    let o = ker_in(&t.0, &["build", "--emit-stablehlo", "kernel_comp.ker"]);
    assert_ok("emit-stablehlo kernel_comp", &o);
    let mlir = text(&o.stdout);
    assert!(mlir.contains("module @kg"), "{mlir}");
    validate_stablehlo_mlir(&mlir).unwrap_or_else(|e| panic!("invalid MLIR: {e:?}\n{mlir}"));
}

// ============================================================================
// 7. `value_and_grad` of `scatter_add` keeps the exact primal
// ============================================================================

#[test]
fn item07_scatter_add_primal_is_exact() {
    let t = TempDir::new("scatter");
    let out = parity(
        &t.0,
        "sa",
        r#"total fn f(u: Tensor[Float, (Fin[2], Fin[1])]) -> Float {
  let base: Tensor[Float, (Fin[1], Fin[1])] = tensor::from_array([0.1])
  let ids: Tensor[Int, Fin[2]] = tensor::from_array([0, 0])
  tensor::sum_strict(tensor::scatter_add(base, ids, u))
}

fn main() ! Console {
  let u: Tensor[Float, (Fin[2], Fin[1])] = tensor::from_array([0.2, 0.7])
  println(show(f(u)))
  let (v, g) = ad::value_and_grad(f)(u)
  println(show(v))
  println(show(g))
  println(show(float::same_bits(v, f(u))))
}
"#,
    );
    assert_eq!(out, "1.0\n1.0\ntensor([[1.0], [1.0]])\ntrue\n");
}

// ============================================================================
// 8. A literal operand next to a tensor index (`2.0 * v[1]`)
// ============================================================================

#[test]
fn item08_literal_goal_next_to_tensor_index() {
    let t = TempDir::new("litgoal");
    let out = parity(
        &t.0,
        "lit",
        r#"fn main() ! Console {
  let v: Tensor[Float, Fin[3]] = tensor::from_array([1.0, 2.0, 3.0])
  let a = 2.0 * v[1]
  let b: F32 = 2.0
  let w: Tensor[F32, Fin[2]] = tensor::from_array([b, b])
  let c = 3.0 * w[0]
  println(show(a))
  println(show(c))
}
"#,
    );
    assert_eq!(out, "4.0\n6.0\n");
}

// ============================================================================
// 9. Flat tuple index sets
// ============================================================================

#[test]
fn item09_flat_tuple_index_sets() {
    let t = TempDir::new("tupleix");
    let out = parity(
        &t.0,
        "ix",
        r#"type Channel = Red | Green | Blue derive(Ix)

fn main() ! Console {
  let p: (Fin[2], Fin[3]) = (1, 2)
  println(show(ix::ordinal(p)))
  let q: Option[(Fin[2], Fin[3])] = ix::from_int(5)
  println(show(q))
  let r: Option[(Fin[2], Fin[3])] = ix::from_int(6)
  println(show(r))
  let z: Option[(Fin[2], Fin[3])] = ix::from_int(-1)
  println(show(z))
  let c: Option[(Channel, Fin[2])] = ix::from_int(3)
  println(show(c))
  let bp: (Channel, Fin[2]) = (Blue, 1)
  println(show(ix::ordinal(bp)))
}
"#,
    );
    assert_eq!(out, "5\nSome((1, 2))\nNone\nNone\nSome((Green, 1))\n5\n");
    check_err(
        &t.0,
        "nested",
        "fn main() ! Console {\n  let m: Tensor[Float, ((Fin[2], Fin[3]), Fin[4])] = tensor::zeros()\n  println(show(m))\n}\n",
        "E_NESTED_INDEX_SET",
    );
    run_err_both(
        &t.0,
        "single_binder",
        r#"fn main() ! Console {
  let m: Tensor[Float, (Fin[2], Fin[3])] = tensor::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
  let n: Tensor[Float, (Fin[2], Fin[3])] = [p => m[p] * 2.0]
  println(show(n))
}
"#,
        "E_COMPREHENSION_SHAPE",
    );
}

// ============================================================================
// 10. `@exact`, `@kernel` and StableHLO hardening
// ============================================================================

#[test]
fn item10_exact_hardening() {
    let t = TempDir::new("exact");
    check_err(
        &t.0,
        "fn_param",
        "@exact\ntotal fn bad(f: (Float) -> Float, x: Float) -> Float {\n  f(x)\n}\n\nfn main() { () }\n",
        "E_EXACT_INDIRECT_CALL",
    );
    check_err(
        &t.0,
        "generic_method",
        r#"trait Comb[a] {
  fn comb(x: a, y: a) -> a
}

impl Comb[Float] {
  fn comb(x: Float, y: Float) -> Float = x + y
}

@exact
total fn g(x: a) -> a where Comb[a] {
  comb(x, x)
}

fn main() { () }
"#,
        "E_EXACT_INDIRECT_CALL",
    );
    // A function value bound to a known function is followed into it.
    check_err(
        &t.0,
        "let_bound",
        r#"total fn helper(a: Tensor[F64, (Fin[2], Fin[2])], b: Tensor[F64, (Fin[2], Fin[2])]) -> Tensor[F64, (Fin[2], Fin[2])] {
  a @ b
}

@exact
total fn bad(a: Tensor[F64, (Fin[2], Fin[2])], b: Tensor[F64, (Fin[2], Fin[2])]) -> Tensor[F64, (Fin[2], Fin[2])] {
  let f = helper
  f(a, b)
}

fn main() { () }
"#,
        "E_EXACT_FAST_OP",
    );
    // A concrete trait method and `ad::grad(f)(x)` are direct.
    check_ok(
        &t.0,
        "direct_ok",
        r#"trait Comb[a] {
  fn comb(x: a, y: a) -> a
}

impl Comb[Float] {
  fn comb(x: Float, y: Float) -> Float = x + y
}

total fn sq(x: Float) -> Float = x * x

@exact
fn h(x: Float) -> Float {
  let cube = fn(y) { y * y * y }
  let named = sq
  fn twice(y: Float) -> Float = y + y
  comb(x, x) + ad::grad(sq)(x) + cube(x) + named(x) + twice(x)
}

fn main() ! Console {
  println(show(h(1.5)))
}
"#,
    );
    // The derivative graph is validated too: softmax's VJP reduces.
    run_err_both(
        &t.0,
        "ad_graph",
        r#"total fn loss(x: Tensor[F64, Fin[3]]) -> Float {
  let s = tensor::softmax(x)
  s[0]
}

@exact
total fn g(x: Tensor[F64, Fin[3]]) -> Tensor[F64, Fin[3]] {
  ad::grad(loss)(x)
}

fn main() ! Console {
  let x: Tensor[F64, Fin[3]] = tensor::from_array([1.0, 2.0, 3.0])
  println(show(g(x)))
}
"#,
        "E_EXACT_FAST_OP",
    );
}

#[test]
fn item10_kernel_and_stablehlo_hardening() {
    let t = TempDir::new("kernel");
    check_err(
        &t.0,
        "generic",
        "@kernel\ntotal fn gen(x: Tensor[F64, n]) -> Float where Ix[n] {\n  tensor::reduce_sum(x)\n}\n\nfn main() { () }\n",
        "E_KERNEL_SIGNATURE",
    );
    check_err(
        &t.0,
        "fn_param",
        "@kernel\ntotal fn hof(f: (Float) -> Float, x: Tensor[F64, Fin[3]]) -> Float {\n  f(tensor::reduce_sum(x))\n}\n\nfn main() { () }\n",
        "E_KERNEL_SIGNATURE",
    );
    check_err(
        &t.0,
        "impl_method",
        r#"trait Scale[a] {
  fn scale(x: a) -> Float
}

struct W { w: Float }

impl Scale[W] {
  @kernel
  total fn scale(x: W) -> Float = x.w
}

fn main() { () }
"#,
        "E_KERNEL_SIGNATURE",
    );

    // Integer arithmetic wraps in StableHLO, so a kernel may not export it.
    t.write("int_add.ker", "@kernel\ntotal fn isum(x: Tensor[I64, Fin[3]]) -> Tensor[I64, Fin[3]] {\n  x + x\n}\n\nfn main() { () }\n");
    let o = ker_in(&t.0, &["build", "--emit-stablehlo", "--json", "int_add.ker"]);
    assert_ne!(code(&o), 0, "{}", both(&o));
    assert!(both(&o).contains("E_STABLEHLO_UNSUPPORTED") && both(&o).contains("integer `add`"), "{}", both(&o));
    assert!(!both(&o).contains("E_STABLEHLO_UNSUPPORTED: "), "code repeated in the message: {}", both(&o));

    // A kernel that is not differentiated is not described as one.
    t.write(
        "branch.ker",
        "@kernel\ntotal fn kc(x: Tensor[F64, Fin[2]]) -> Float {\n  if x[0] > 0.0 { 1.0 } else { 2.0 }\n}\n\nfn main() { () }\n",
    );
    let o = ker_in(&t.0, &["build", "--emit-stablehlo", "branch.ker"]);
    let all = both(&o);
    assert_ne!(code(&o), 0, "{all}");
    assert!(all.contains("cannot be exported") && all.contains("`>`"), "{all}");
    assert!(!all.contains("differentiat"), "kernel diagnostic mentions differentiation:\n{all}");
}

#[test]
fn item10_package_exports_root_kernels_with_unique_modules() {
    let t = TempDir::new("kpkg");
    t.write("dep/ker.toml", "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    t.write("dep/src/lib.ker", "@kernel\npub total fn dk(x: Tensor[F64, Fin[2]]) -> Tensor[F64, Fin[2]] {\n  x + x\n}\n");
    t.write(
        "app/ker.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\ndep = { path = \"../dep\" }\n",
    );
    t.write("app/src/lib.ker", "@kernel\npub total fn k(x: Tensor[F64, Fin[2]]) -> Tensor[F64, Fin[2]] {\n  x * x\n}\n");
    t.write(
        "app/src/main.ker",
        r#"use dep
use app

@kernel
total fn k(x: Tensor[F64, Fin[2]]) -> Tensor[F64, Fin[2]] {
  dep::dk(x) + app::k(x)
}

fn main() ! Console {
  let x: Tensor[F64, Fin[2]] = tensor::from_array([1.0, 2.0])
  println(show(k(x)))
}
"#,
    );
    let app = t.path("app");
    let o = ker_in(&app, &["build", "--emit-stablehlo", "--json", "."]);
    assert_ok("emit-stablehlo package", &o);
    let doc = Json::parse(&text(&o.stdout)).unwrap();
    let kernels = doc.get("kernels").and_then(|k| k.as_array()).unwrap_or_else(|| panic!("no kernels: {}", text(&o.stdout)));
    let mut modules: Vec<String> = kernels.iter().map(|k| k.get("module").and_then(|m| m.as_str()).unwrap().to_string()).collect();
    modules.sort();
    assert_eq!(modules, vec!["app__k".to_string(), "main__k".to_string()], "{}", text(&o.stdout));
    assert!(!text(&o.stdout).contains("\"dk\""), "a dependency kernel was exported: {}", text(&o.stdout));
    for k in kernels {
        validate_stablehlo_mlir(k.get("mlir").and_then(|m| m.as_str()).unwrap()).unwrap();
    }
}

// ============================================================================
// 11. Trapping tensor builtins are `total fn` obligations
// ============================================================================

#[test]
fn item11_tensor_builtins_are_total_obligations() {
    let t = TempDir::new("total");
    let bad = [
        ("from_array_param", "total fn f(xs: Array[Float]) -> Tensor[Float, Fin[3]] {\n  tensor::from_array(xs)\n}\n"),
        ("from_array_short", "total fn f() -> Tensor[Float, Fin[3]] {\n  tensor::from_array([1.0, 2.0])\n}\n"),
        ("window", "total fn f(t: Tensor[Float, Fin[5]], s: Int) -> Float {\n  with w <- tensor::window(t, s, 2)\n  tensor::reduce_sum(w)\n}\n"),
        ("refine", "total fn f(xs: Array[Int]) -> Int {\n  with m <- tensor::refine_shape(xs, (2, 3))\n  tensor::len(m)\n}\n"),
        (
            "gather",
            "total fn f(t: Tensor[Float, (Fin[4], Fin[2])], ids: Tensor[Int, Fin[3]]) -> Tensor[Float, (Fin[3], Fin[2])] {\n  tensor::gather(t, ids)\n}\n",
        ),
        (
            "gather_oob",
            "total fn f(t: Tensor[Float, (Fin[4], Fin[2])]) -> Tensor[Float, (Fin[3], Fin[2])] {\n  let ids: Tensor[Int, Fin[3]] = tensor::from_array([4, 0, 2])\n  tensor::gather(t, ids)\n}\n",
        ),
        (
            "scatter",
            "total fn f(b: Tensor[Float, (Fin[2], Fin[1])], ids: Tensor[Int, Fin[2]], u: Tensor[Float, (Fin[2], Fin[1])]) -> Tensor[Float, (Fin[2], Fin[1])] {\n  tensor::scatter_add(b, ids, u)\n}\n",
        ),
        ("int_div", "total fn f(a: Tensor[Int, Fin[2]], b: Tensor[Int, Fin[2]]) -> Tensor[Int, Fin[2]] {\n  tensor::div(a, b)\n}\n"),
        ("cast_i64", "total fn f(a: Tensor[Float, Fin[2]]) -> Tensor[Int, Fin[2]] {\n  tensor::cast_i64(a)\n}\n"),
        (
            "via_helper",
            "fn h(t: Tensor[Float, (Fin[4], Fin[2])], ids: Tensor[Int, Fin[3]]) -> Tensor[Float, (Fin[3], Fin[2])] {\n  tensor::gather(t, ids)\n}\n\ntotal fn f(t: Tensor[Float, (Fin[4], Fin[2])], ids: Tensor[Int, Fin[3]]) -> Tensor[Float, (Fin[3], Fin[2])] {\n  h(t, ids)\n}\n",
        ),
        ("as_value", "total fn f() -> Int {\n  let g = tensor::from_array\n  0\n}\n"),
    ];
    for (name, src) in bad {
        check_err(&t.0, name, &format!("{src}\nfn main() {{ () }}\n"), "E_TOTAL_OBLIGATION");
    }
    check_ok(
        &t.0,
        "discharged",
        r#"total fn fa() -> Tensor[Float, Fin[3]] {
  let xs = [1.0, 2.0, 3.0]
  tensor::from_array(xs)
}

total fn win(t: Tensor[Float, Fin[5]], s: Int) -> Float requires 0 <= s and s <= 3 {
  with w <- tensor::window(t, s, 2)
  tensor::reduce_sum(w)
}

total fn rs() -> Int {
  with m <- tensor::refine_shape([1, 2, 3, 4, 5, 6], (2, 3))
  tensor::len(m)
}

total fn g(t: Tensor[Float, (Fin[4], Fin[2])]) -> Tensor[Float, (Fin[3], Fin[2])] {
  let ids: Tensor[Int, Fin[3]] = tensor::from_array([3, 0, 2])
  tensor::gather(t, ids)
}

total fn idiv(a: Tensor[Int, Fin[2]]) -> Tensor[Int, Fin[2]] {
  let b: Tensor[Int, Fin[2]] = tensor::full(2)
  tensor::div(a, b)
}

total fn fdiv(a: Tensor[Float, Fin[2]], b: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] {
  a / b
}

total fn ci(a: Tensor[Int, Fin[2]]) -> Tensor[Int, Fin[2]] {
  tensor::cast_i64(a)
}

@kernel
total fn embed(table: Tensor[Float, (Fin[5], Fin[4])], ids: Tensor[Int, Fin[3]]) -> Tensor[Float, (Fin[3], Fin[4])] {
  tensor::gather(table, ids)
}

fn main() { () }
"#,
    );
    // Outside a `total fn` the same calls check, and still trap at run time.
    check_ok(&t.0, "partial_ok", "fn f(xs: Array[Float]) -> Tensor[Float, Fin[3]] {\n  tensor::from_array(xs)\n}\n\nfn main() { () }\n");
}

// ============================================================================
// 12. BF16/F16 operators, `Send` on tensors, sugar in every body
// ============================================================================

#[test]
fn item12_half_precision_operators_in_call_arguments() {
    let t = TempDir::new("half");
    let out = parity(
        &t.0,
        "half",
        r#"fn idt(x: Tensor[t, s]) -> Tensor[t, s] = x

fn main() ! Console {
  let x: Tensor[Float, Fin[3]] = tensor::from_array([1.5, 2.0, -3.25])
  let a: Tensor[BF16, Fin[3]] = tensor::cast_bf16(x)
  let b: Tensor[F16, Fin[3]] = tensor::cast_f16(x)
  let c = a + a
  let d = b * b
  println(show(tensor::cast_f64(a + a)))
  println(show(tensor::cast_f64(b - b)))
  println(show(tensor::cast_f64(c)))
  println(show(tensor::cast_f64(d)))
  println(show(tensor::cast_f64(-a)))
  println(show(tensor::cast_f64(b / b)))
  println(show(tensor::cast_f64(idt(a * a))))
}
"#,
    );
    assert_eq!(
        out,
        "tensor([3.0, 4.0, -6.5])\ntensor([0.0, 0.0, 0.0])\ntensor([3.0, 4.0, -6.5])\ntensor([2.25, 4.0, 10.5625])\ntensor([-1.5, -2.0, 3.25])\ntensor([1.0, 1.0, 1.0])\ntensor([2.25, 4.0, 10.5625])\n"
    );
}

#[test]
fn item12_send_ignores_tensor_shapes() {
    let t = TempDir::new("send");
    check_ok(
        &t.0,
        "shapes",
        r#"fn spawn(x: a) -> Unit where Send[a] { () }

fn generic(t: Tensor[Float, s]) -> Unit where Ix[s] {
  spawn(t)
}

fn main() ! Console {
  with x <- tensor::sized([1.0, 2.0, 3.0])
  spawn(x)
  println("ok")
}
"#,
    );
    check_err(
        &t.0,
        "element",
        "fn spawn(x: a) -> Unit where Send[a] { () }\n\nfn elem_generic(t: Tensor[e, Fin[2]]) -> Unit {\n  spawn(t)\n}\n\nfn main() { () }\n",
        "E_NOT_SEND",
    );
}

#[test]
fn item12_tensor_sugar_in_defaults_laws_and_invariants() {
    let t = TempDir::new("sugar");
    let src = r#"trait Energy[a] {
  fn vec(x: a) -> Tensor[Float, Fin[3]]
  fn energy(x: a) -> Float {
    let v = vec(x)
    reduce_sum(for i => v[i] * v[i])
  }
  law nonneg(x: a) { sum(for i => vec(x)[i] * vec(x)[i]) >= 0.0 }
}

struct P { m: Tensor[Float, (Fin[2], Fin[2])] } spec invariant reduce_sum(for i => m[i, i]) >= 0.0

impl Energy[Int] {
  fn vec(x: Int) -> Tensor[Float, Fin[3]] = tensor::full(to_float(x))
}

fn main() ! Console {
  println(show(energy(2)))
  let a: Tensor[Float, (Fin[2], Fin[2])] = tensor::from_array([1.0, 2.0, 3.0, 4.0])
  let p = P { m: a @ a }
  println(show(tensor::reduce_sum(p.m)))
}
"#;
    assert_eq!(parity(&t.0, "sugar", src), "12.0\n54.0\n");
    let o = ker_in(&t.0, &["test", "sugar.ker"]);
    assert_ok("ker test sugar.ker", &o);
    assert!(text(&o.stdout).contains("law Energy[Int]::nonneg"), "{}", both(&o));
}

// ============================================================================
// 13. Version, CLI and diagnostics polish
// ============================================================================

#[test]
fn item13_version_iface_audit_and_output_guard() {
    let t = TempDir::new("cli");
    let o = ker_in(&t.0, &["--version"]);
    assert_eq!(text(&o.stdout).trim(), "ker 1.0.0");

    // `ker iface --json` hashes under the package's numerical backend, as
    // `ker hash` does.
    t.write("acc/ker.toml", "[package]\nname = \"acc\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[numerical]\nbackend = \"accelerate\"\n");
    t.write(
        "acc/src/lib.ker",
        "pub total fn mm(a: Tensor[Float, (Fin[2], Fin[2])], b: Tensor[Float, (Fin[2], Fin[2])]) -> Tensor[Float, (Fin[2], Fin[2])] {\n  a @ b\n}\n",
    );
    let acc = t.path("acc");
    let h = ker_in(&acc, &["hash", "--json", "."]);
    assert_ok("ker hash", &h);
    let hd = Json::parse(&text(&h.stdout)).unwrap();
    let i = ker_in(&acc, &["iface", "--json", "."]);
    assert_ok("ker iface", &i);
    let id = Json::parse(&text(&i.stdout)).unwrap();
    let k = id.get("kiface").unwrap();
    for key in ["semantic_dep_hash", "abi_iface_hash"] {
        assert_eq!(
            hd.get("hashes").and_then(|x| x.get(key)).and_then(|v| v.as_str()),
            k.get(key).and_then(|v| v.as_str()),
            "`ker iface` {key} disagrees with `ker hash`"
        );
    }
    assert_eq!(k.get("numerical").and_then(|v| v.as_str()), Some("accelerate"));

    // `ker audit --json` names each fast contraction's module and file,
    // dependencies included.
    t.write("dep/ker.toml", "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    t.write("dep/src/lib.ker", "pub total fn dmm(a: Tensor[F64, (Fin[2], Fin[2])]) -> Tensor[F64, (Fin[2], Fin[2])] {\n  a @ a\n}\n");
    t.write(
        "app/ker.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\ndep = { path = \"../dep\" }\n",
    );
    let main_src = "use dep\n\ntotal fn mm(a: Tensor[F64, (Fin[2], Fin[2])]) -> Tensor[F64, (Fin[2], Fin[2])] {\n  dep::dmm(a) @ a\n}\n\nfn main() ! Console {\n  let a: Tensor[F64, (Fin[2], Fin[2])] = tensor::ones()\n  println(show(mm(a)))\n}\n";
    t.write("app/src/main.ker", main_src);
    let lib_src = "@kernel\npub total fn k(x: Tensor[F64, Fin[2]]) -> Tensor[F64, Fin[2]] {\n  x * x\n}\n";
    t.write("app/src/lib.ker", lib_src);
    let app = t.path("app");
    let a = ker_in(&app, &["audit", "--json", "."]);
    assert_ok("ker audit --json", &a);
    let ad = Json::parse(&text(&a.stdout)).unwrap();
    let fast = ad.get("numerical").and_then(|n| n.get("fast_contractions")).and_then(|f| f.as_array()).unwrap();
    let rows: Vec<(String, String, String)> = fast
        .iter()
        .map(|r| {
            let s = |k: &str| r.get(k).and_then(|v| v.as_str()).unwrap_or_else(|| panic!("fast contraction without `{k}`: {}", text(&a.stdout))).to_string();
            (s("function"), s("module"), s("file"))
        })
        .collect();
    assert!(rows.iter().any(|(f, m, file)| f == "mm" && m == "main" && file.contains("main.ker")), "{rows:?}");
    assert!(rows.iter().any(|(f, m, _)| f == "dmm" && m == "dep"), "{rows:?}");

    // `-o` never overwrites a package source or manifest.
    for (args, victim, before) in [
        (vec!["build", "--emit-stablehlo", ".", "-o", "src/lib.ker"], "app/src/lib.ker", lib_src),
        (vec!["build", ".", "-o", "src/main.ker"], "app/src/main.ker", main_src),
    ] {
        let o = ker_in(&app, &args);
        assert_ne!(code(&o), 0, "{args:?} overwrote a source:\n{}", both(&o));
        assert!(both(&o).contains("would overwrite a source file"), "{}", both(&o));
        assert_eq!(std::fs::read_to_string(t.path(victim)).unwrap(), before, "{args:?} changed {victim}");
    }
    let o = ker_in(&app, &["build", ".", "-o", "ker.toml"]);
    assert_ne!(code(&o), 0, "{}", both(&o));
    assert!(std::fs::read_to_string(t.path("app/ker.toml")).unwrap().starts_with("[package]"));
}

#[test]
fn item13_diagnostics() {
    let t = TempDir::new("diag");
    let all = check_err(&t.0, "fin0", "fn bad(e: Tensor[F64, Fin[0]]) -> Float { e[0] }\n\nfn main() { () }\n", "E_INDEX_OUT_OF_RANGE");
    assert!(all.contains("`Fin[0]` has no valid indices"), "{all}");
    assert!(!all.contains("0 to 0"), "{all}");

    let all = check_err(&t.0, "fin_big", "fn f(t: Tensor[Float, Fin[9223372036854775808]]) -> Float = 0.0\n\nfn main() { () }\n", "E_INT_LITERAL_RANGE");
    assert!(!all.contains("E_RESERVED_SHAPE_SYNTAX"), "{all}");

    let all = check_err(
        &t.0,
        "skolems",
        "fn main() ! Console {\n  with a <- tensor::sized([1.0, 2.0])\n  with b <- tensor::sized([1.0, 2.0])\n  println(show(a + b))\n}\n",
        "E_TYPE_MISMATCH",
    );
    assert!(all.contains("n#1") && all.contains("n#2"), "{all}");

    let all = check_err(&t.0, "comp", "fn main() ! Console {\n  let t = [i => 1.0]\n  println(\"x\")\n}\n", "E_COMPREHENSION_SHAPE");
    assert!(!all.contains("impl"), "an uninferable comprehension suggests an impl:\n{all}");
}

// ============================================================================
// v0.8-final (Fable Round 2): traced containers, runtime shapes in
// `concatenate` / `conv2d`, `window` / kernel / shape obligations in a
// `total fn`, inherited default methods under `@exact`, output guard
// ============================================================================

/// `ker run --eval` and `ker run --native-only --asan` both trap (exit 3)
/// with `want` on stderr, and nothing forged reaches stdout.
fn trap_both(dir: &Path, name: &str, src: &str, want: &str) {
    let file = format!("{name}.ker");
    std::fs::write(dir.join(&file), src).unwrap();
    for args in [vec!["run", "--eval", file.as_str()], vec!["run", "--native-only", "--asan", file.as_str()]] {
        let o = ker_in(dir, &args);
        assert_clean_sanitizers(name, &text(&o.stderr));
        assert_eq!(code(&o), 3, "{name} {args:?}: expected a trap:\n{}", both(&o));
        assert!(both(&o).contains(want), "{name} {args:?}: expected `{want}`:\n{}", both(&o));
        assert!(!text(&o.stdout).contains("tensor("), "{name} {args:?}: a tensor was printed:\n{}", both(&o));
    }
}

const TRACED_CONTAINERS: &str = r#"struct P { a: Float }

total fn f(x: Float) -> Float {
  if Some(x) < Some(0.0) { x * x } else { x }
}

total fn g(x: Float) -> Float {
  if [P { a: x }] < [P { a: 0.0 }] { x * x } else { x }
}

fn s(x: Float) -> Float {
  let v = sort([Some(x), Some(0.0)])
  match v[0] {
    Some(m) => m * 10.0,
    None => 0.0,
  }
}

fn main() ! Console {
  println(show(ad::grad(CALL)(-2.0)))
}
"#;

#[test]
fn final_fb2_traced_values_inside_containers_are_ad_unsupported() {
    let t = TempDir::new("fb2");
    // A differentiated value compared inside a constructor, an array of
    // records, or by `sort` used to take one branch silently.
    for f in ["f", "g", "s"] {
        run_err_both(&t.0, &format!("cmp_{f}"), &TRACED_CONTAINERS.replace("CALL", f), "E_AD_UNSUPPORTED");
    }
    // An array `sum` over differentiated values.
    run_err_both(
        &t.0,
        "arr_sum",
        "fn f(x: Float) -> Float {\n  let xs = [x, x * x]\n  xs.sum()\n}\n\nfn main() ! Console {\n  println(show(ad::value_and_grad(f)(1.5)))\n}\n",
        "E_AD_UNSUPPORTED",
    );
    // The same comparison of a kernel input cannot be exported, but the
    // kernel still runs on the CPU.
    let kernel = "@kernel\ntotal fn kk(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] {\n  if Some(x[0]) < Some(0.0) { x * x } else { x }\n}\n\nfn main() ! Console {\n  let x: Tensor[Float, Fin[2]] = tensor::from_array([-2.0, 3.0])\n  println(show(kk(x)))\n}\n";
    assert_eq!(parity(&t.0, "kernel", kernel), "tensor([4.0, 9.0])\n");
    let o = ker_in(&t.0, &["build", "--emit-stablehlo", "kernel.ker", "-o", "kernel.mlir"]);
    assert_ne!(code(&o), 0, "{}", both(&o));
    assert!(both(&o).contains("STABLEHLO UNSUPPORTED") || both(&o).contains("E_STABLEHLO_UNSUPPORTED"), "{}", both(&o));
    assert!(!t.path("kernel.mlir").exists());
}

#[test]
fn final_h1_concatenate_checks_runtime_shapes_when_it_runs() {
    let t = TempDir::new("h1");
    // Different runtime sets whose sizes add up are accepted and checked
    // when the program runs.
    let out = parity(
        &t.0,
        "mixed",
        "fn main() ! Console {\n  with m <- tensor::refine_shape([1, 2, 3, 4, 5, 6], (3, 2))\n  with w <- tensor::refine_shape([7, 8, 9, 10], (2, 2))\n  let c: Tensor[Int, (Fin[5], Fin[2])] = tensor::concatenate(m, w)\n  println(show(c))\n}\n",
    );
    assert_eq!(out, "tensor([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])\n");
    let out = parity(
        &t.0,
        "same",
        "fn main() ! Console {\n  with m <- tensor::refine_shape([1, 2, 3, 4, 5, 6], (3, 2))\n  let c: Tensor[Int, (Fin[6], Fin[2])] = tensor::concatenate(m, m)\n  println(show(c))\n}\n",
    );
    assert_eq!(out, "tensor([[1, 2], [3, 4], [5, 6], [1, 2], [3, 4], [5, 6]])\n");
    let out = parity(
        &t.0,
        "unannotated",
        "fn main() ! Console {\n  with x <- tensor::sized([1.0, 2.0, 3.0])\n  with y <- tensor::sized([7.0, 8.0])\n  let all = tensor::to_array(tensor::concatenate(x, y))\n  println(show(all))\n  with z <- tensor::sized(all)\n  println(show(sum(for i => z[i])))\n}\n",
    );
    assert_eq!(out, "[1.0, 2.0, 3.0, 7.0, 8.0]\n21.0\n");
    // Trailing axes that disagree at run time trap.
    trap_both(
        &t.0,
        "trailing",
        "fn main() ! Console {\n  with m <- tensor::refine_shape([1, 2, 3, 4, 5, 6], (3, 2))\n  with w <- tensor::refine_shape([7, 8, 9, 10, 11, 12], (2, 3))\n  let c: Tensor[Int, (Fin[5], Fin[2])] = tensor::concatenate(m, w)\n  println(show(c))\n}\n",
        "E_TENSOR_SHAPE",
    );
    // A static mismatch is still a check-time error, and two runtime sets
    // with the same display name are told apart.
    let all = check_err(
        &t.0,
        "names",
        "fn main() ! Console {\n  with m <- tensor::refine_shape([1, 2, 3, 4, 5, 6], (3, 2))\n  with w <- tensor::refine_shape([7, 8, 9, 10], (2, 2))\n  let c: Tensor[Int, (Fin[5], Fin[2], Fin[1])] = tensor::concatenate(m, w)\n  println(show(c))\n}\n",
        "E_TYPE_MISMATCH",
    );
    assert!(all.contains("r#1") && all.contains("r#2") && all.contains("c#1") && all.contains("c#2"), "{all}");
}

const WINDOW_REQUIRES: &str = "total fn win(xs: Array[Float]) -> Float\n  requires len(xs) >= MIN\n{\n  with x <- tensor::sized(xs)\n  with w <- tensor::window(x, 0, 2)\n  sum(for i => w[i])\n}\n\nfn f() -> Float {\n  win([1.0, 2.0, 3.0])\n}\n\nfn main() ! Console {\n  println(show(f()))\n}\n";

#[test]
fn final_h2_window_over_runtime_sizes_in_a_total_fn() {
    let t = TempDir::new("h2");
    check_ok(&t.0, "req", &WINDOW_REQUIRES.replace("MIN", "2"));
    assert_eq!(parity(&t.0, "req_run", &WINDOW_REQUIRES.replace("MIN", "2")), "3.0\n");
    let guarded = "total fn win(xs: Array[Float]) -> Float {\n  with x <- tensor::sized(xs)\n  if 0 + 2 <= tensor::len(x) {\n    with w <- tensor::window(x, 0, 2)\n    sum(for i => w[i])\n  } else {\n    0.0\n  }\n}\n\nfn main() ! Console {\n  println(show(win([1.0, 2.0, 3.0])))\n  println(show(win([1.0])))\n}\n";
    check_ok(&t.0, "tlen", guarded);
    assert_eq!(parity(&t.0, "tlen_run", guarded), "3.0\n0.0\n");
    // A weaker fact proves nothing.
    check_err(&t.0, "weak", &WINDOW_REQUIRES.replace("MIN", "1"), "E_TOTAL_OBLIGATION");
}

const KERNEL_HELPER: &str = r#"total fn helper(t: Tensor[Float, (Fin[5], Fin[2])], ids: Tensor[Int, Fin[3]]) -> Tensor[Float, (Fin[3], Fin[2])] {
  tensor::gather(t, ids)
}

@kernel
total fn gk(t: Tensor[Float, (Fin[5], Fin[2])], ids: Tensor[Int, Fin[3]]) -> Tensor[Float, (Fin[3], Fin[2])] {
  helper(t, ids) * tensor::full(2.0)
}

fn main() ! Console {
  let a: Tensor[Float, (Fin[5], Fin[2])] = tensor::from_array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
  let ids: Tensor[Int, Fin[3]] = tensor::from_array([4, 4, 0])
  println(show(tensor::to_array(gk(a, ids))))
  EXTRA
}
"#;

#[test]
fn final_h3_kernel_gather_exemption_reaches_helpers_and_grad_targets() {
    let t = TempDir::new("h3");
    // A helper reached only from a kernel shares its exemption.
    assert_eq!(parity(&t.0, "helper", &KERNEL_HELPER.replace("EXTRA", "()")), "[16.0, 18.0, 16.0, 18.0, 0.0, 2.0]\n");
    // A helper also called from outside a kernel must discharge it itself.
    let all = check_err(&t.0, "helper_main", &KERNEL_HELPER.replace("EXTRA", "println(show(tensor::to_array(helper(a, ids))))"), "E_TOTAL_OBLIGATION");
    assert!(all.contains("gather"), "{all}");
    // An `ad::grad` target inside a kernel, total or not.
    let grad = r#"QUALfn loss(p: (Tensor[Float, (Fin[4], Fin[2])], Tensor[Int, Fin[3]])) -> Float {
  let (x, ids) = p
  let g = tensor::gather(x, ids)
  tensor::reduce_sum(g * g)
}

@kernel
total fn kg(x: Tensor[Float, (Fin[4], Fin[2])], ids: Tensor[Int, Fin[3]]) -> Tensor[Float, (Fin[4], Fin[2])] {
  let (gx, gi) = ad::grad(loss)((x, ids))
  gx
}

fn main() ! Console {
  let x: Tensor[Float, (Fin[4], Fin[2])] = tensor::from_array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
  let ids: Tensor[Int, Fin[3]] = tensor::from_array([3, 3, 1])
  println(show(tensor::to_array(kg(x, ids))))
}
"#;
    for (name, qual) in [("grad_total", "total "), ("grad_plain", "")] {
        let src = grad.replace("QUAL", qual);
        check_ok(&t.0, name, &src);
        let out = parity(&t.0, &format!("{name}_run"), &src);
        assert!(out.starts_with("[0.0, 0.0, 0.4, 0.6"), "{out}");
        let o = ker_in(&t.0, &["build", "--emit-stablehlo", &format!("{name}.ker"), "-o", &format!("{name}.mlir")]);
        assert_ok(&format!("emit-stablehlo {name}"), &o);
        let mlir = std::fs::read_to_string(t.path(&format!("{name}.mlir"))).unwrap();
        assert!(mlir.contains("tensor<i1>"), "{mlir}");
    }
    // A standalone `total fn` still owes the obligation.
    check_err(
        &t.0,
        "standalone",
        "total fn pick(t: Tensor[Float, Fin[4]], ids: Tensor[Int, Fin[2]]) -> Tensor[Float, Fin[2]] {\n  tensor::gather(t, ids)\n}\n\nfn main() { () }\n",
        "E_TOTAL_OBLIGATION",
    );
}

const DEFAULT_METHOD: &str = r#"trait Op[a] {
  fn go(self: a, m: Tensor[Float, (Fin[2], Fin[2])]) -> Tensor[Float, (Fin[2], Fin[2])] {
    m @ m
  }
}

struct Slow { k: Int }

impl Op[Slow] {IMPL}

@exact
fn f(m: Tensor[Float, (Fin[2], Fin[2])]) -> Tensor[Float, (Fin[2], Fin[2])] {
  CALL
}

fn main() ! Console {
  let m: Tensor[Float, (Fin[2], Fin[2])] = tensor::from_array([1.0, 2.0, 3.0, 4.0])
  println(show(f(m)))
}
"#;

#[test]
fn final_h4_exact_and_audit_follow_inherited_default_methods() {
    let t = TempDir::new("h4");
    for (name, call) in [("plain", "go(Slow { k: 1 }, m)"), ("dot", "Slow { k: 1 }.go(m)")] {
        let src = DEFAULT_METHOD.replace("IMPL", "").replace("CALL", call);
        let all = check_err(&t.0, name, &src, "E_EXACT_FAST_OP");
        assert!(all.contains("Op.go"), "{all}");
    }
    // The audit still reports (and exits 1 for the `@exact` error).
    let a = ker_in(&t.0, &["audit", "--json", "plain.ker"]);
    let ad = Json::parse(&text(&a.stdout)).unwrap_or_else(|e| panic!("ker audit --json: {e:?}\n{}", both(&a)));
    let fast = ad.get("numerical").and_then(|n| n.get("fast_contractions")).and_then(|f| f.as_array()).unwrap();
    assert!(
        fast.iter().any(|r| r.get("function").and_then(|v| v.as_str()) == Some("Op.go")),
        "audit misses the default method's contraction:\n{}",
        text(&a.stdout)
    );
    // An impl that overrides the default with a strict body passes.
    let ok = DEFAULT_METHOD
        .replace("IMPL", "\n  fn go(self: Slow, m: Tensor[Float, (Fin[2], Fin[2])]) -> Tensor[Float, (Fin[2], Fin[2])] {\n    m + m\n  }\n")
        .replace("CALL", "go(Slow { k: 1 }, m)");
    assert_eq!(parity(&t.0, "override", &ok), "tensor([[2.0, 4.0], [6.0, 8.0]])\n");
}

#[test]
fn final_h5_conv2d_checks_runtime_shapes_when_it_runs() {
    let t = TempDir::new("h5");
    // A 3x3 image under a 3x3 kernel gives 1x1, not the claimed 3x3.
    trap_both(
        &t.0,
        "same",
        r#"fn conv_same(m: Tensor[Float, (r, c)]) -> Tensor[Float, (r, c)] where Ix[r], Ix[c] {
  let img: Tensor[Float, (Fin[1], Fin[1], r, c)] = tensor::reshape(m)
  let k: Tensor[Float, (Fin[1], Fin[1], Fin[3], Fin[3])] = tensor::ones()
  let y: Tensor[Float, (Fin[1], Fin[1], r, c)] = tensor::conv2d(img, k)
  let z: Tensor[Float, (Fin[1], Fin[1], r, c)] = y + img
  tensor::reshape(z)
}

fn main() ! Console {
  with m <- tensor::refine_shape([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], (3, 3))
  let out = conv_same(m)
  println(show(out))
  println(show(sum(for i, j => out[i, j])))
}
"#,
        "E_TENSOR_SHAPE",
    );
    let out = parity(
        &t.0,
        "valid",
        r#"fn conv_valid(m: Tensor[Float, (r, c)]) -> Float where Ix[r], Ix[c] {
  let img: Tensor[Float, (Fin[1], Fin[1], r, c)] = tensor::reshape(m)
  let k: Tensor[Float, (Fin[1], Fin[1], Fin[3], Fin[3])] = tensor::ones()
  let y: Tensor[Float, (Fin[1], Fin[1], Fin[2], Fin[2])] = tensor::conv2d(img, k)
  tensor::sum_strict(y)
}

fn main() ! Console {
  with m <- tensor::refine_shape([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0], (4, 4))
  println(show(conv_valid(m)))
}
"#,
    );
    assert_eq!(out, "306.0\n");
}

#[test]
fn final_h6_shape_builtins_are_total_obligations() {
    let t = TempDir::new("h6");
    for (name, body) in [
        ("reshape", "  with x <- tensor::sized(xs)\n  let m: Tensor[Float, (Fin[2], Fin[2])] = tensor::reshape(x)\n  m[1, 1]"),
        ("concat", "  let a: Tensor[Float, Fin[2]] = tensor::from_array([1.0, 2.0])\n  with x <- tensor::sized(xs)\n  let m: Tensor[Float, Fin[4]] = tensor::concatenate(x, a)\n  m[3]"),
        ("broadcast", "  with x <- tensor::sized(xs)\n  let m: Tensor[Float, (Fin[2], Fin[3])] = tensor::broadcast(x)\n  m[1, 2]"),
    ] {
        let src = format!("total fn r(xs: Array[Float]) -> Float {{\n{body}\n}}\n\nfn main() ! Console {{\n  println(show(r([1.0, 2.0, 3.0])))\n}}\n");
        let all = check_err(&t.0, name, &src, "E_TOTAL_OBLIGATION");
        assert!(all.contains(&format!("tensor::{}", if name == "concat" { "concatenate" } else { name })), "{all}");
    }
    // Static sizes and shared index sets discharge the obligations.
    let out = parity(
        &t.0,
        "ok",
        r#"total fn rs(x: Tensor[Float, (Fin[2], Fin[3])]) -> Tensor[Float, Fin[6]] {
  tensor::reshape(x)
}

total fn rs_gen(m: Tensor[Float, (r, c)]) -> Tensor[Float, (Fin[1], c, r, Fin[1])] where Ix[r], Ix[c] {
  tensor::reshape(m)
}

total fn bc(x: Tensor[Float, Fin[3]]) -> Tensor[Float, (Fin[2], Fin[3])] {
  tensor::broadcast(x)
}

total fn bc1(x: Tensor[Float, (Fin[1], c)]) -> Tensor[Float, (Fin[4], c)] where Ix[c] {
  tensor::broadcast(x)
}

total fn cat_rows(a: Tensor[Float, (Fin[1], c)], b: Tensor[Float, (Fin[2], c)]) -> Tensor[Float, (Fin[3], c)] where Ix[c] {
  tensor::concatenate(a, b)
}

total fn ln(x: Tensor[Float, (Fin[2], Fin[3])], g: Tensor[Float, Fin[3]]) -> Tensor[Float, (Fin[2], Fin[3])] {
  tensor::layernorm(x, g, g, 0.00001)
}

total fn cv(x: Tensor[Float, (Fin[1], Fin[1], Fin[4], Fin[4])], k: Tensor[Float, (Fin[1], Fin[1], Fin[3], Fin[3])]) -> Tensor[Float, (Fin[1], Fin[1], Fin[2], Fin[2])] {
  tensor::conv2d(x, k)
}

fn main() ! Console {
  let x: Tensor[Float, (Fin[2], Fin[3])] = tensor::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
  println(show(rs(x)))
  println(show(tensor::shape(rs_gen(x))))
  let v: Tensor[Float, Fin[3]] = tensor::from_array([1.0, 2.0, 3.0])
  println(show(bc(v)))
  let row: Tensor[Float, (Fin[1], Fin[3])] = tensor::from_array([7.0, 8.0, 9.0])
  println(show(tensor::shape(bc1(row))))
  println(show(cat_rows(row, x)))
  println(show(tensor::shape(ln(x, v))))
  let img: Tensor[Float, (Fin[1], Fin[1], Fin[4], Fin[4])] = tensor::ones()
  let k: Tensor[Float, (Fin[1], Fin[1], Fin[3], Fin[3])] = tensor::ones()
  println(show(cv(img, k)))
}
"#,
    );
    assert!(out.starts_with("tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])\n"), "{out}");
    assert!(out.contains("tensor([[7.0, 8.0, 9.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])"), "{out}");
    assert!(out.contains("tensor([[[[9.0, 9.0], [9.0, 9.0]]]])"), "{out}");
}

#[test]
fn final_output_guard_covers_bindings_and_case() {
    let t = TempDir::new("clobber");
    let src = "pub fn f(x: Int) -> Int {\n  x + 1\n}\n\nfn main() ! Console {\n  println(\"hi\")\n}\n";
    let toml = "[package]\nname = \"c\"\nversion = \"0.1.0\"\nedition = \"2026\"\n";
    let lib = if cfg!(target_os = "macos") { "libp.dylib" } else { "libp.so" };
    for (args, victim) in [
        (vec!["build", "--shared", "prog.ker", "-o", lib, "--emit-header", "prog.ker"], "prog.ker"),
        (vec!["build", "--shared", "prog.ker", "-o", lib, "--emit-python", "ker.toml"], "ker.toml"),
        (vec!["build", "--shared", "prog.ker", "-o", lib, "--emit-header", "PROG.KER"], "prog.ker"),
        (vec!["build", "--shared", "prog.ker", "-o", lib, "--emit-python", "Ker.Toml"], "ker.toml"),
        (vec!["build", ".", "-o", "KER.TOML"], "ker.toml"),
        (vec!["build", "prog.ker", "-o", "SRC/MAIN.KER"], "src/main.ker"),
    ] {
        t.write("prog.ker", src);
        t.write("src/main.ker", src);
        t.write("ker.toml", toml);
        let before = std::fs::read(t.path(victim)).unwrap();
        let o = ker_in(&t.0, &args);
        assert_ne!(code(&o), 0, "{args:?} was accepted:\n{}", both(&o));
        assert!(both(&o).contains("would overwrite"), "{args:?}:\n{}", both(&o));
        assert_eq!(std::fs::read(t.path(victim)).unwrap(), before, "{args:?} changed {victim}");
    }
    let o = ker_in(&t.0, &["build", "--shared", "prog.ker", "-o", lib, "--emit-header", "p.h", "--emit-python", "p.py"]);
    assert_ok("ker build --shared with bindings", &o);
    assert!(t.path("p.h").exists() && t.path("p.py").exists());
}
