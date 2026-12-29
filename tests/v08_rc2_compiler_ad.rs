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

/// A field whose tensor takes its shape or dtype from a parameter of its
/// data type has that shape and dtype at each instantiation, so the `Eq`,
/// `Ord` and `Show` written for it run inside the data type, also when two
/// instantiations differ only there.
#[test]
fn data_types_keep_the_shape_and_dtype_of_their_tensor_fields() {
    let t = TempDir::new("tensorfields");
    let out = parity(
        &t.0,
        "fields",
        r#"type Axis = A | B derive(Ix)
alias V3 = Tensor[Float, Fin[3]]
alias V4 = Tensor[Float, Fin[4]]
alias M = Tensor[Float, (Fin[2], Fin[2])]
struct Row[a] { v: a, k: Int }
struct Boxed[s] { value: Row[Tensor[Float, s]], at: s }
struct Typed[d] { value: Row[Tensor[d, Fin[3]]] }
struct Outer[s] { b: Boxed[s], o: Option[s] }
struct Many[s] { arr: Array[Row[Tensor[Float, s]]], opt: Option[Row[Tensor[Float, s]]], tup: (Row[Tensor[Float, s]], Int) }
effect Emit[s] { emit(x: Row[Tensor[Float, s]]) -> Bool }
impl Eq[Row[V3]] { total fn eq(a: Row[V3], b: Row[V3]) -> Bool { a.k == b.k } }
impl Ord[Row[V3]] { total fn cmp(a: Row[V3], b: Row[V3]) -> Ordering { cmp(a.k, b.k) } }
impl Show[Row[V3]] { total fn show(a: Row[V3]) -> String { "r{a.k}" } }
impl Eq[Row[V4]] { total fn eq(a: Row[V4], b: Row[V4]) -> Bool { false } }
impl Eq[Row[M]] { total fn eq(a: Row[M], b: Row[M]) -> Bool { a.k == b.k } }
impl Eq[Row[Tensor[Float, Axis]]] { total fn eq(a: Row[Tensor[Float, Axis]], b: Row[Tensor[Float, Axis]]) -> Bool { a.k == b.k } }
impl Show[Row[Tensor[F16, Fin[3]]]] { total fn show(a: Row[Tensor[F16, Fin[3]]]) -> String { "half" } }
impl Show[Row[Tensor[F32, Fin[3]]]] { total fn show(a: Row[Tensor[F32, Fin[3]]]) -> String { "single" } }
fn many(t: Tensor[Float, s], k: Int) -> Many[s] { let r = Row { v: t, k: k }; Many { arr: [r], opt: Some(r), tup: (r, 0) } }
fn send() -> Bool ! Emit[Fin[3]] { emit(Row { v: tensor::from_array([4.0, 5.0, 6.0]), k: 1 }) }
fn main() ! Console {
  let o: V3 = tensor::from_array([1.0, 2.0, 3.0])
  let z: V3 = tensor::zeros()
  let a: Boxed[Fin[3]] = Boxed { value: Row { v: o, k: 1 }, at: 2 }
  let b: Boxed[Fin[3]] = Boxed { value: Row { v: z, k: 1 }, at: 2 }
  let c: Boxed[Fin[4]] = Boxed { value: Row { v: tensor::ones(), k: 1 }, at: 0 }
  println(show((a == b, [a] == [b], cmp(a, b), a, c == c)))
  let m: Boxed[(Fin[2], Fin[2])] = Boxed { value: Row { v: tensor::ones(), k: 1 }, at: (1, 0) }
  let n: Boxed[(Fin[2], Fin[2])] = Boxed { value: Row { v: tensor::zeros(), k: 1 }, at: (1, 0) }
  let e: Boxed[Axis] = Boxed { value: Row { v: tensor::ones(), k: 1 }, at: B }
  let f: Boxed[Axis] = Boxed { value: Row { v: tensor::zeros(), k: 1 }, at: B }
  println(show((m == n, e == f)))
  println(show((Typed { value: Row { v: tensor::cast_f16(o), k: 1 } }, Typed { value: Row { v: tensor::cast_f32(o), k: 1 } })))
  let x: Outer[Fin[3]] = Outer { b: a, o: None }
  println(show((x == Outer { b: b, o: None }, x)))
  let p = many(o, 1)
  let q = many(z, 2)
  println(show((p == many(z, 1), cmp(p, q), sort([q, p])[0])))
  for r in [p, q] { println(show(r.tup)) }
  println(show(map([p, q], fn(r) { show(r.opt) })))
  let d = dict::insert(dict::insert(dict::empty(), a, 1), b, 2)
  println(show((dict::len(d), dict::get(d, a))))
  let seen = handle send() { emit(r) => { println(show(r)); resume(r == a.value) } }
  println(show(seen))
  with u <- tensor::sized([1.0, 2.0])
  let g = many(u, 1)
  println(show((tensor::reduce_sum(g.arr[0].v), map(g.arr, fn(r) { r.k }), g == many(u, 1))))
}
"#,
    );
    assert_eq!(
        out,
        "(true, true, Equal, Boxed { value: r1, at: 2 }, false)\n(true, true)\n(Typed { value: half }, Typed { value: single })\n(true, Outer { b: Boxed { value: r1, at: 2 }, o: None })\n(true, Less, Many { arr: [r1], opt: Some(r1), tup: (r1, 0) })\n(r1, 0)\n(r2, 0)\n[\"Some(r1)\", \"Some(r2)\"]\n(1, Some(2))\nr1\ntrue\n(3.0, [1], true)\n"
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
    // A function value from outside may be any function, also inside data
    // and when a standard function calls it. Holding one without calling it
    // is fine.
    let v = "alias V = Tensor[Float, Fin[3]]\nfn fast(v: V) -> Float { tensor::reduce_sum(v) }\n";
    let in_array = check_err(&t.0, "callback_in_array", &format!("{v}@exact\nfn go(v: V, fs: Array[(V) -> Float]) -> Array[Float] {{ map([v], fs[0]) }}\nfn main() {{ () }}\n"), "E_EXACT_INDIRECT_CALL");
    assert!(in_array.contains("its parameter `fs` holds (through `map`)") && in_array.contains("pass `go` only the data it needs"), "{in_array}");
    check_err(&t.0, "callback_by_accessor", &format!("{v}fn first(fs: Array[(V) -> Float]) -> (V) -> Float {{ fs[0] }}\n@exact\nfn go(v: V, fs: Array[(V) -> Float]) -> Array[Float] {{ map([v], first(fs)) }}\nfn main() {{ () }}\n"), "E_EXACT_INDIRECT_CALL");
    // Also when the callback's tensor takes its shape or dtype from the
    // data type holding it.
    for (opts, at) in [("struct Opts[s] { cb: (Tensor[Float, s]) -> Float }", "Opts[Fin[3]]"), ("struct Opts[d] { cb: (Tensor[d, Fin[3]]) -> Float }", "Opts[Float]")] {
        for call in ["[(o.cb)(v)]", "map([v], o.cb)"] {
            check_err(&t.0, "callback_tensor_param", &format!("{v}{opts}\n@exact\nfn go(v: V, o: {at}) -> Array[Float] {{ {call} }}\nfn main() {{ () }}\n"), "E_EXACT_INDIRECT_CALL");
        }
    }
    // A closure it makes is code it runs, also beside a parameter that holds
    // functions of its type: followed through `let`, `var`, `if`, the
    // closures that capture it, and the functions it is passed to.
    check_ok(&t.0, "callback_same_type", "struct K { f: (Float) -> Float }\n@exact\nfn e(k: K, x: Float) -> Float {\n  let g = fn(y: Float) { y + 1.0 }\n  g(x)\n}\nfn main() { () }\n");
    let own_beside = "fn fast(v: Int) -> Float { 1.5 }\n@exact\nfn go(x: Int, fs: Array[(Int) -> Float]) -> Float {\n  let g = fn(y: Int) { 0.5 }\n  var h = g\n  h = if x > 0 { h } else { fn(y: Int) { 0.25 } }\n  g(x) + h(x) + (fn(y: Int) { g(y) })(x) + map([x], g)[0]\n}\nfn main() ! Console { println(show(go(1, [fast]))) }\n";
    assert_eq!(parity(&t.0, "own_beside_param", own_beside), "2.0\n");
    // Its body is checked like the rest.
    check_err(&t.0, "own_closure_fast", &format!("{v}@exact\nfn go(v: V, fs: Array[(V) -> Float]) -> Float {{\n  let g = fn(w: V) {{ tensor::reduce_sum(w) }}\n  g(v)\n}}\nfn main() {{ () }}\n"), "E_EXACT_FAST_OP");
    // Read back out of data, or mixed with a parameter, it may be either, and
    // the type decides.
    let k = "struct K { f: (Float) -> Float }\n";
    let stored = check_err(&t.0, "own_closure_stored", &format!("{k}@exact\nfn e(k: K, x: Float) -> Float {{\n  let b = K {{ f: fn(y: Float) {{ y + 1.0 }} }}\n  (b.f)(x)\n}}\nfn main() {{ () }}\n"), "E_EXACT_INDIRECT_CALL");
    assert!(stored.contains("its parameter `k` holds"), "{stored}");
    check_err(&t.0, "own_closure_wraps_param", &format!("{k}@exact\nfn e(k: K, x: Float) -> Float {{\n  let g = fn(y: Float) {{ (k.f)(y) }}\n  g(x)\n}}\nfn main() {{ () }}\n"), "E_EXACT_INDIRECT_CALL");
    let mixed = check_err(&t.0, "own_closure_mixed", &format!("{k}fn apply(f: (Float) -> Float, x: Float) -> Float {{ f(x) }}\n@exact\nfn e(k: K, x: Float) -> Float {{ apply(fn(y: Float) {{ y }}, x) + apply(k.f, x) }}\nfn main() {{ () }}\n"), "E_EXACT_INDIRECT_CALL");
    assert!(mixed.contains("(through `apply`)"), "{mixed}");
    check_ok(&t.0, "callback_held", "@exact\nfn e(f: (Float) -> Float) -> (Float) -> Float { f }\nfn main() { () }\n");
    // A function value it makes is code it runs.
    let own = "fn adder(n: Float) -> (Float) -> Float { fn(x: Float) { x + n } }\nfn apply(f: (Float) -> Float, x: Float) -> Float { f(x) }\nfn g(x: Float) -> Float { x * 2.0 }\nfn h(x: Float) -> Float { x - 1.0 }\n@exact\nfn e(c: Bool, x: Float, xs: Array[Float]) -> Float {\n  let f = if c { g } else { h }\n  adder(3.0)(x) + xs.map(adder(3.0))[0] + f(x) + apply(fn(y) { y + 1.0 }, x)\n}\nfn main() ! Console { println(show(e(true, 1.0, [2.0]))) }\n";
    assert_eq!(parity(&t.0, "own_function_values", own), "13.0\n");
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
    // A generic helper whose bound resolves to a concrete impl is checked
    // itself, not only through that impl: at top level and from a local `fn`.
    let generic_helper = "type X = X\nimpl Show[X] { total fn show(x: X) -> String { \"x\" } }\nfn helper(x: a, t: Tensor[Float, Fin[2]]) -> Float where Show[a] { tensor::reduce_sum(t) }\n";
    check_err(
        &t.0,
        "generic_helper",
        &format!("{generic_helper}@exact\nfn go(t: Tensor[Float, Fin[2]]) -> Float {{ helper(X, t) }}\nfn main() {{ () }}\n"),
        "E_EXACT_FAST_OP",
    );
    check_err(
        &t.0,
        "generic_helper_local",
        &format!("{generic_helper}fn main() {{\n  @exact\n  fn go(t: Tensor[Float, Fin[2]]) -> Float {{ helper(X, t) }}\n  ()\n}}\n"),
        "E_EXACT_FAST_OP",
    );
    // A builtin in another module's local `fn` is reported at the root's
    // call, in the root's file.
    let pkg = t.0.join("across");
    std::fs::create_dir_all(pkg.join("src")).unwrap();
    std::fs::write(pkg.join("ker.toml"), "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n").unwrap();
    std::fs::write(pkg.join("src/a.ker"), format!("alias V = Tensor[Float, Fin[3]]\n{}pub fn sum(x: V) -> Float {{\n  fn inner(x: V) -> Float {{ tensor::reduce_sum(x) }}\n  inner(x)\n}}\n", "// filler\n".repeat(30))).unwrap();
    std::fs::write(pkg.join("src/lib.ker"), "use dep::a::sum\n@exact\npub fn go(x: Tensor[Float, Fin[3]]) -> Float { sum(x) }\n").unwrap();
    let o = ker_in(&pkg, &["check", "--json", "."]);
    let all = both(&o);
    assert!(all.contains("E_EXACT_FAST_OP") && all.contains("src/lib.ker") && all.contains("\"line\": 3,") && all.contains("\"col\": 48,"), "{all}");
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
    // So is a function or method piped into, however the pipe is written; a
    // function stored in a field is not, and each call of one is one error.
    let k = "trait T[a] { fn add_t(self: a, x: Float) -> Float }\nstruct K { k: Float, f: (Float) -> Float }\nimpl T[K] { fn add_t(self, x) { self.k + x } }\nfn add_k(self: K, x: Float) -> Float { self.k + x }\n";
    check_ok(
        &t.0,
        "pipes",
        &format!("{k}@exact\nfn e(k: K) -> Float {{ (1.0 |> k.add_k(_)) + (1.0 |> k.add_k()) + (1.0 |> k.add_k) + (1.0 |> k.add_t(_)) + (1.0 |> k.add_t) + (1.0 |> add_k(k, _)) }}\nfn main() {{ () }}\n"),
    );
    let fields = check_err(&t.0, "pipe_fields", &format!("{k}@exact\nfn e(k: K) -> Float {{ (k.f)(1.0) + (1.0 |> (k.f)) + (1.0 |> (k.f)(_)) }}\nfn main() {{ () }}\n"), "E_EXACT_INDIRECT_CALL");
    assert_eq!(fields.matches("\"E_EXACT_INDIRECT_CALL\"").count(), 3, "{fields}");
    // A generic function nothing instantiates is followed through every
    // function it names.
    check_err(
        &t.0,
        "generic_deep",
        "fn h(v: Tensor[Float, Fin[2]]) -> Float { tensor::reduce_sum(v) }\nfn g(v: Tensor[Float, Fin[2]]) -> Float { h(v) }\n@exact\nfn e(x: a, v: Tensor[Float, Fin[2]]) -> (a, Float) { (x, g(v)) }\nfn main() { () }\n",
        "E_EXACT_FAST_OP",
    );
    // The row of the function and what it runs both show the device: one error.
    let device = check_err(
        &t.0,
        "device_once",
        "use std::device\n@exact\nfn e() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  with d <- device::open(\"reference\")\n  let _ = d\n  0\n}\nfn main() { () }\n",
        "E_EXACT_DEVICE",
    );
    assert_eq!(device.matches("\"E_EXACT_DEVICE\"").count(), 1, "{device}");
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

    // A generic helper whose bound resolves to a concrete impl is checked itself.
    check_err(
        &t.0,
        "generic_helper",
        "type X = X\nimpl Show[X] { total fn show(x: X) -> String { \"x\" } }\ntotal fn helper(x: a, t: Tensor[Float, Fin[2]]) -> Float where Show[a] { tensor::sum_strict(t) }\n@kernel\ntotal fn go(t: Tensor[Float, Fin[2]]) -> Float { helper(X, t) }\nfn main() { () }\n",
        "E_KERNEL_STRICT_SUM",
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
fn exact_and_kernel_cover_ctors_lets_effects_ufcs_pipes_interp_contracts_and_adt_fns() {
    let t = TempDir::new("exact_kernel_gaps");

    // @exact must accept ADT/builtin constructors (Some, Ok, user ctors).
    let ctor_src = r#"type Box = Box(Float)

@exact
total fn wrap_some(x: Float) -> Option[Float] { Some(x) }

@exact
total fn wrap_ok(x: Float) -> Result[Float, String] { Ok(x) }

@exact
total fn wrap_box(x: Float) -> Box { Box(x) }

@exact
total fn pipe_some(x: Float) -> Option[Float] { x |> Some }

fn main() ! Console {
  let _ = (wrap_some(1.0), wrap_ok(1.0), wrap_box(1.0), pipe_some(1.0))
  println("OK")
}
"#;
    assert_eq!(parity(&t.0, "ctor_exact", ctor_src), "OK\n");

    // Top-level let bindings (lambda, alias, factory) and generic trait dot-calls.
    check_err(
        &t.0,
        "let_lambda",
        "alias M = Tensor[Float, (Fin[1], Fin[1])]\n@exact\nfn ex(a: M) -> M { sneaky(a) }\nlet sneaky = fn(a: M) { a @ a }\nfn main() { () }\n",
        "E_EXACT_FAST_OP",
    );
    check_err(
        &t.0,
        "let_alias",
        "alias M = Tensor[Float, (Fin[1], Fin[1])]\nfn fast_mm(a: M) -> M { a @ a }\n@exact\nfn ex(a: M) -> M { sneaky(a) }\nlet sneaky = fast_mm\nfn main() { () }\n",
        "E_EXACT_FAST_OP",
    );
    check_err(
        &t.0,
        "let_factory",
        "alias M = Tensor[Float, (Fin[1], Fin[1])]\nfn make_fn() -> (M) -> M { fn(a: M) { a @ a } }\n@exact\nfn ex(a: M) -> M { sneaky(a) }\nlet sneaky = make_fn()\nfn main() { () }\n",
        "E_EXACT_FAST_OP",
    );
    check_err(
        &t.0,
        "trait_dot_generic",
        "alias M = Tensor[Float, (Fin[1], Fin[1])]\ntrait C[t] { fn go(self: t, a: M) -> M }\nstruct S {}\nimpl C[S] { fn go(self, a) { a @ a } }\n@exact\nfn via_trait_dot(c: t, a: M) -> M where C[t] { c.go(a) }\nfn main() { () }\n",
        "E_EXACT_INDIRECT_CALL",
    );
    // `ker audit` must also report fast contractions in top-level `let` bindings.
    t.write(
        "audit_let.ker",
        "alias M = Tensor[Float, (Fin[1], Fin[1])]\nlet sneaky = fn(a: M) { a @ a }\nfn main() { () }\n",
    );
    let aud = ker_in(&t.0, &["audit", "audit_let.ker"]);
    assert_ok("ker audit audit_let.ker", &aud);
    assert!(text(&aud.stdout).contains("sneaky"), "expected `sneaky` in audit:\n{}", both(&aud));

    // An effect left in an @exact row, user or host, is refused: a caller's
    // handler could run a fast contraction and resume into the function. An
    // effect handled inside it, and one that cannot resume (`Throw`), are not.
    check_err(
        &t.0,
        "unhandled_eff",
        "alias M = Tensor[Float, (Fin[1], Fin[1])]\neffect Fast { op(a: M) -> M }\n@exact\nfn ex(a: M) -> M ! Fast { op(a) }\nfn main() { () }\n",
        "E_EXACT_INDIRECT_CALL",
    );
    check_err(
        &t.0,
        "unhandled_cap",
        "alias M = Tensor[Float, (Fin[1], Fin[1])]\ncap effect FastCap { op(a: M) -> M }\nfn main() {\n  let a: M = tensor::ones()\n  let _ = handle {\n    @exact\n    fn ex(x: M) { h.op(x) }\n    ex(a)\n  } as h {\n    op(x) => resume(x @ x),\n  }\n}\n",
        "E_EXACT_INDIRECT_CALL",
    );
    check_ok(
        &t.0,
        "handled_local_eff",
        "alias M = Tensor[Float, (Fin[1], Fin[1])]\neffect Fast { op(a: M) -> M }\n@exact\nfn ex(a: M) -> M {\n  handle { op(a) } { op(x) => resume(x + x) }\n}\nfn main() ! Console {\n  let a: M = tensor::ones()\n  println(show(ex(a)))\n}\n",
    );
    check_err(
        &t.0,
        "host_eff",
        "@exact fn exact_clock() -> Float ! Clock { to_float(now_ms()) }\nfn main() ! Console {\n  let m: Tensor[Float, (Fin[2], Fin[2])] = tensor::ones()\n  let r = handle { exact_clock() } {\n    now_ms() => resume(to_int(tensor::reduce_sum(m @ m))),\n  }\n  println(show(r))\n}\n",
        "E_EXACT_INDIRECT_CALL",
    );
    check_ok(
        &t.0,
        "abortive_eff",
        "@exact\nfn half(x: Float) -> Float ! Throw[String] {\n  if x < 0.0 { throw(\"negative\") } else { x / 2.0 }\n}\nfn main() ! Console {\n  match attempt(fn() { half(3.0) }) {\n    Ok(v) => println(show(v)),\n    Err(e) => println(e),\n  }\n}\n",
    );
    let open = check_err(&t.0, "open_row", "@exact\nfn inc(x: F32) -> F32 ! e {\n  x + 1.0\n}\nfn main() { () }\n", "E_EXACT_INDIRECT_CALL");
    assert!(open.contains("open effect row `! e`") && open.contains("closed effect row"), "{open}");

    // UFCS, ad::stop_gradient / field fn arg, and requires/ensures clauses.
    check_err(
        &t.0,
        "exact_ufcs",
        "alias M = Tensor[Float, (Fin[1], Fin[1])]\ntype W = W(M)\nfn sq(w: W) -> M { let W(a) = w; a @ a }\n@exact\nfn e_ufcs(w: W) -> M { w.sq() }\nfn main() { () }\n",
        "E_EXACT_FAST_OP",
    );
    check_err(
        &t.0,
        "kernel_ufcs",
        "alias M = Tensor[Float, (Fin[1], Fin[1])]\ntype W = W(M)\ntotal fn ss(w: W) -> Float { let W(a) = w; tensor::sum_strict(a) }\n@kernel\ntotal fn k_ufcs(a: M) -> Float { W(a).ss() }\nfn main() { () }\n",
        "E_KERNEL_STRICT_SUM",
    );
    check_err(
        &t.0,
        "exact_stop_grad_field",
        "alias M = Tensor[Float, (Fin[1], Fin[1])]\nstruct Box { f: (M) -> M }\n@exact\nfn e_sg(b: Box, a: M) -> M { ad::stop_gradient(b.f)(a) }\nfn main() { () }\n",
        "E_EXACT_INDIRECT_CALL",
    );
    check_err(
        &t.0,
        "exact_grad_field",
        "alias M = Tensor[Float, (Fin[1], Fin[1])]\nstruct Box { f: (M) -> Float }\n@exact\nfn e_gf(b: Box, a: M) -> M { ad::grad(b.f)(a) }\nfn main() { () }\n",
        "E_AD_UNSUPPORTED",
    );
    check_err(
        &t.0,
        "exact_requires",
        "alias M = Tensor[Float, (Fin[1], Fin[1])]\n@exact\nfn e_req(a: M) -> Float requires tensor::reduce_sum(a @ a) > 0.0 { tensor::sum_strict(a) }\nfn main() { () }\n",
        "E_EXACT_FAST_OP",
    );

    // Pipe into field fn, string interpolation Display impl, and generic Eq/Display.
    check_err(
        &t.0,
        "exact_pipe_field",
        "alias M = Tensor[Float, (Fin[1], Fin[1])]\nstruct W { f: (M) -> M }\n@exact\nfn via_pipe(w: W, m: M) -> M { m |> (w.f) }\nfn main() { () }\n",
        "E_EXACT_INDIRECT_CALL",
    );
    check_err(
        &t.0,
        "exact_interp_display",
        "alias M = Tensor[Float, (Fin[1], Fin[1])]\nstruct W { m: M }\nimpl Display[W] { fn display(x) { show(x.m @ x.m) } }\n@exact\nfn via_interp(x: W) -> String { \"{x}\" }\nfn main() { () }\n",
        "E_EXACT_FAST_OP",
    );
    check_err(
        &t.0,
        "exact_generic_eq",
        "@exact\nfn via_gen_eq(x: a) -> Bool where Eq[a] { x == x }\nfn main() { () }\n",
        "E_EXACT_INDIRECT_CALL",
    );
    check_err(
        &t.0,
        "exact_generic_interp",
        "@exact\nfn via_gen_interp(x: a) -> String where Display[a] { \"{x}\" }\nfn main() { () }\n",
        "E_EXACT_INDIRECT_CALL",
    );

    // Kernel_signature inspects fn-carrying structs/enums; strict_sum includes mean_opt.
    check_err(
        &t.0,
        "kernel_struct_fn",
        "struct Wrap { f: (Float) -> Float }\n@kernel\ntotal fn k_fn(w: Wrap) -> Float { let _ = w; 1.0 }\nfn main() { () }\n",
        "E_KERNEL_SIGNATURE",
    );
    check_err(
        &t.0,
        "kernel_enum_fn",
        "type Holder = H((Float) -> Float)\n@kernel\ntotal fn k_enum(x: Float) -> Holder { H(fn(y) { y + x }) }\nfn main() { () }\n",
        "E_KERNEL_SIGNATURE",
    );
    check_err(
        &t.0,
        "kernel_mean_opt",
        "@kernel\ntotal fn k_mean(x: Tensor[Float, Fin[1]]) -> Float { match tensor::mean_opt(x) { Some(v) => v, None => 0.0 } }\nfn main() { () }\n",
        "E_KERNEL_STRICT_SUM",
    );

    // @exact and @kernel on trait default methods and local fns.
    check_err(
        &t.0,
        "trait_default_exact",
        "trait SneakFast[a] {\n  @exact\n  fn bad_default(self: a, x: Tensor[Float, (Fin[2], Fin[2])]) -> Tensor[Float, (Fin[2], Fin[2])] { x @ x }\n}\nimpl SneakFast[Int] {}\nfn main() { () }\n",
        "E_EXACT_FAST_OP",
    );
    check_err(
        &t.0,
        "local_fn_exact",
        "fn main() {\n  @exact\n  fn local_fast(x: Tensor[Float, (Fin[2], Fin[2])]) -> Tensor[Float, (Fin[2], Fin[2])] { x @ x }\n  let m: Tensor[Float, (Fin[2], Fin[2])] = tensor::ones()\n  let _ = local_fast(m)\n}\n",
        "E_EXACT_FAST_OP",
    );
    check_err(
        &t.0,
        "local_fn_kernel",
        "fn main() {\n  @kernel\n  total fn local_k(x: Tensor[Float, Fin[2]]) -> Float { tensor::reduce_sum(x) }\n  let _ = local_k\n}\n",
        "E_KERNEL_SIGNATURE",
    );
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

let m0: Tensor[Float, (Fin[2], Fin[2])] = tensor::ones()

struct P {
  m: Tensor[Float, (Fin[2], Fin[2])] = m0 @ m0,
  v: Tensor[Float, Fin[2]] = [i => 1.0],
} spec invariant reduce_sum(for i => m[i, i]) >= 0.0

effect VecEff {
  take(v: Tensor[Float, Fin[2]] = [i => 2.0]) -> Float
}

fn def_param(v: Tensor[Float, Fin[2]] = [i => 3.0]) -> Float {
  tensor::sum_strict(v)
}

impl Energy[Int] {
  fn vec(x: Int) -> Tensor[Float, Fin[3]] = tensor::full(to_float(x))
}

fn main() ! Console {
  println(show(energy(2)))
  let a: Tensor[Float, (Fin[2], Fin[2])] = tensor::from_array([1.0, 2.0, 3.0, 4.0])
  let p = P { m: a @ a }
  let q = P {}
  let e = handle { take() } { take(v) => resume(tensor::sum_strict(v)) }
  println(show(tensor::reduce_sum(p.m)))
  println(show(tensor::sum_strict(q.v) + tensor::reduce_sum(q.m) + e + def_param()))
}
"#;
    assert_eq!(parity(&t.0, "sugar", src), "12.0\n54.0\n20.0\n");
    let o = ker_in(&t.0, &["test", "sugar.ker"]);
    assert_ok("ker test sugar.ker", &o);
    assert!(text(&o.stdout).contains("law Energy[Int]::nonneg"), "{}", both(&o));

    // Ill-typed tensor comprehension in a struct field default reports
    // E_TYPE_MISMATCH rather than surviving as Ty::Error / E_INTERNAL.
    let bad = t.write("bad_field_default.ker", "struct S {\n  x: Int = [i => 1.0],\n}\nfn main() -> Int { (S {}).x + 1 }\n");
    let o = ker_in(&t.0, &["check", "--json", bad.file_name().unwrap().to_str().unwrap()]);
    assert_ne!(code(&o), 0, "{}", both(&o));
    let out = both(&o);
    assert!(out.contains("E_TYPE_MISMATCH"), "expected E_TYPE_MISMATCH, got:\n{out}");
    assert!(!out.contains("E_INTERNAL"), "unexpected E_INTERNAL:\n{out}");
}

// ============================================================================
// 13. Version, CLI and diagnostics polish
// ============================================================================

#[test]
fn item13_version_iface_audit_and_output_guard() {
    let t = TempDir::new("cli");
    let o = ker_in(&t.0, &["--version"]);
    assert_eq!(text(&o.stdout).trim(), "ker 1.2.0");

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
fn a_check_on_a_differentiated_value_is_named() {
    let t = TempDir::new("named-check");
    let decls = "\
struct Gauss { mu: Float, sigma: Float }
  invariant sigma > 0.0
fn logp(g: Gauss, x: Float) -> Float { let z = (x - g.mu) / g.sigma; 0.0 - z * z }
fn positive(x: Float) -> Bool { x > 0.0 }
fn root(x: Float) -> Float
  requires positive(x)
{ x * x }
fn above(x: Float) -> Float
  ensures result > 0.0
{ x * x }
fn either(x: Float) -> Float
  ensures result > 0.0
{ if x < 0.0 { 1.0 } else { x } }
";
    let run = |body: &str| {
        t.write("p.ker", &format!("{decls}fn loss(x: Float) -> Float {{ {body} }}\nfn main() ! Console {{ println(show(ad::grad(loss)(2.0))) }}\n"));
        ker_in(&t.0, &["run", "--eval", "p.ker"])
    };
    for (body, says) in [
        ("logp(Gauss { mu: 0.0, sigma: x }, 1.0)", "in the `invariant` of `Gauss` (`sigma > 0.0`), `>` compares a differentiated value"),
        ("root(x)", "in the `requires` of `root` (`positive(x)`), `>` compares a differentiated value"),
        ("above(x)", "in the `ensures` of `above` (`result > 0.0`), `>` compares a differentiated value"),
        // The body's own comparison, not the clause after it.
        ("either(x)", "`ad::grad`: `<` compares a differentiated value"),
    ] {
        let o = run(body);
        assert!(code(&o) != 0 && both(&o).contains("AD UNSUPPORTED") && both(&o).contains(says), "{body}:\n{}", both(&o));
    }
    // The clause reads no differentiated value.
    let o = run("logp(Gauss { mu: x, sigma: 1.0 }, 1.0)");
    assert_eq!((code(&o), text(&o.stdout).as_str()), (0, "-2.0\n"), "{}", both(&o));
    // The same for the input of a kernel.
    t.write("k.ker", &format!("{decls}@kernel\ntotal fn kk(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] {{ let g = Gauss {{ mu: 0.0, sigma: x[0] }}; x }}\nfn main() -> Int = 0\n"));
    let o = ker_in(&t.0, &["build", "--emit-stablehlo", "k.ker", "-o", "k.mlir"]);
    assert!(code(&o) != 0 && both(&o).contains("in the `invariant` of `Gauss` (`sigma > 0.0`), `>` compares a kernel input"), "{}", both(&o));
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
    // A trait method's `@exact` binds every impl of it, which answers at its
    // own code and says so; `ker audit` lists it.
    let op = "alias V = Tensor[Float, Fin[3]]\ntrait Op[a] { @exact fn apply(self: a, v: V) -> Float BODY }\nimpl Op[Int] { fn apply(self, v) { tensor::reduce_sum(v) } }\nfn main() ! Console { println(show(apply(3, tensor::ones()))) }\n";
    for (name, body) in [("trait_override", "{ 0.0 }"), ("trait_declared", "")] {
        let all = check_err(&t.0, name, &op.replace("BODY", body), "E_EXACT_FAST_OP");
        assert!(all.contains("is marked `@exact` by its trait `Op`") && all.contains("\"line\": 3,"), "{all}");
    }
    let a = ker_in(&t.0, &["audit", "--json", "trait_declared.ker"]);
    assert!(text(&a.stdout).contains("Op[Int].apply"), "{}", both(&a));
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

#[test]
fn exact_ad_fast_op_enforced_on_local_fns_and_trait_defaults() {
    let t = TempDir::new("exact_ad_roots");

    // 1. Local `@exact fn` differentiating a function whose gradient needs a fast contraction (`softmax`).
    let local_bad = r#"fn loss(x: Tensor[Float, Fin[2]]) -> Float { tensor::sum_strict(tensor::softmax(x)) }
fn main() ! Console {
  @exact fn loc_grad(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] { ad::grad(loss)(x) }
  let x: Tensor[Float, Fin[2]] = tensor::ones()
  println(show(loc_grad(x)))
}
"#;
    t.write("local_bad.ker", local_bad);
    for cmd in [&["run", "--eval", "local_bad.ker"][..], &["build", "local_bad.ker", "-o", "local_bad"][..]] {
        let o = ker_in(&t.0, cmd);
        assert_ne!(code(&o), 0, "local @exact ad::grad(softmax) unexpectedly succeeded ({cmd:?}):\n{}", both(&o));
        assert!(both(&o).contains("EXACT FAST OP"), "expected E_EXACT_FAST_OP ({cmd:?}):\n{}", both(&o));
    }

    // 2. Trait default `@exact fn` differentiating `softmax`.
    let default_bad = r#"fn loss(x: Tensor[Float, Fin[2]]) -> Float { tensor::sum_strict(tensor::softmax(x)) }
trait G[a] {
  @exact fn def_grad(self: a, x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] { ad::grad(loss)(x) }
}
struct S {}
impl G[S] {}
fn main() ! Console {
  let x: Tensor[Float, Fin[2]] = tensor::ones()
  println(show((S {}).def_grad(x)))
}
"#;
    t.write("default_bad.ker", default_bad);
    for cmd in [&["run", "--eval", "default_bad.ker"][..], &["build", "default_bad.ker", "-o", "default_bad"][..]] {
        let o = ker_in(&t.0, cmd);
        assert_ne!(code(&o), 0, "trait default @exact ad::grad(softmax) unexpectedly succeeded ({cmd:?}):\n{}", both(&o));
        assert!(both(&o).contains("EXACT FAST OP"), "expected E_EXACT_FAST_OP ({cmd:?}):\n{}", both(&o));
    }

    // 3. Control: strict-only derivative in both local `@exact fn` and trait default `@exact fn` still succeeds.
    let ok_src = r#"fn loss(x: Tensor[Float, Fin[2]]) -> Float { sum(for i => x[i] * x[i]) }
trait G[a] {
  @exact fn def_grad(self: a, x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] { ad::grad(loss)(x) }
}
struct S {}
impl G[S] {}
fn main() ! Console {
  @exact fn loc_grad(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] { ad::grad(loss)(x) }
  let x: Tensor[Float, Fin[2]] = tensor::ones()
  println(show(loc_grad(x)))
  println(show((S {}).def_grad(x)))
}
"#;
    let out = parity(&t.0, "ok_exact_ad", ok_src);
    assert_eq!(out, "tensor([2.0, 2.0])\ntensor([2.0, 2.0])\n");
}

#[test]
fn exact_resolves_concrete_inherited_trait_defaults() {
    let t = TempDir::new("exact_inherited_defaults");

    // 1. Concrete calls to inherited trait defaults using sibling methods,
    // supertrait operators (`+`, `==`), and chained defaults must succeed.
    let ok_src = r#"trait Calc[a] {
  fn base(self: a) -> Float
  fn doubled(self: a) -> Float {
    self.base() + self.base()
  }
  fn quad(self: a) -> Float {
    self.doubled() + self.doubled()
  }
}

trait Doubleable[a] : Add[a] {
  fn dbl(self: a) -> a {
    self + self
  }
}

trait Checkable[a] : Eq[a] {
  fn same(self: a, other: a) -> Bool {
    self == other
  }
}

struct Val { v: Float }

impl Calc[Val] {
  fn base(self: Val) -> Float {
    self.v
  }
}

impl Doubleable[Float] {}
impl Checkable[Float] {}

@exact
fn run_sibling(v: Val) -> Float {
  v.doubled()
}

@exact
fn run_chained(v: Val) -> Float {
  v.quad()
}

@exact
fn run_supertrait_op(x: Float) -> Float {
  x.dbl()
}

@exact
fn run_supertrait_eq(x: Float, y: Float) -> Bool {
  x.same(y)
}

fn main() ! Console {
  let v = Val { v: 3.5 }
  println("{run_sibling(v):.1f} {run_chained(v):.1f} {run_supertrait_op(2.5):.1f} {run_supertrait_eq(2.5, 2.5)}")
}
"#;
    let out = parity(&t.0, "ok_inherited", ok_src);
    assert_eq!(out, "7.0 14.0 5.0 true\n");

    // 2. Concrete impl whose sibling method runs a fast contraction is still caught (`E_EXACT_FAST_OP`).
    let fast_sibling = r#"alias M = Tensor[Float, (Fin[2], Fin[2])]
trait Calc[a] {
  fn base(self: a) -> Float
  fn doubled(self: a) -> Float { self.base() + self.base() }
}
struct FastVal { m: M }
impl Calc[FastVal] {
  fn base(self: FastVal) -> Float { tensor::reduce_sum(self.m @ self.m) }
}
@exact
fn run_fast(v: FastVal) -> Float { v.doubled() }
fn main() { () }
"#;
    check_err(&t.0, "fast_sibling", fast_sibling, "E_EXACT_FAST_OP");

    // 3. Unknown type parameter calling the default is still rejected (`E_EXACT_INDIRECT_CALL`).
    let poly_call = r#"trait Calc[a] {
  fn base(self: a) -> Float
  fn doubled(self: a) -> Float { self.base() + self.base() }
}
@exact
fn run_poly(x: a) -> Float where Calc[a] { x.doubled() }
fn main() { () }
"#;
    check_err(&t.0, "poly_call", poly_call, "E_EXACT_INDIRECT_CALL");

    // 4. Generic impl instantiated at an unknown type parameter is still rejected (`E_EXACT_INDIRECT_CALL`).
    let poly_box = r#"trait Calc[a] {
  fn base(self: a) -> Float
  fn doubled(self: a) -> Float { self.base() + self.base() }
}
struct Box[a] { inner: a }
impl Calc[Box[a]] where Calc[a] {
  fn base(self: Box[a]) -> Float { self.inner.base() }
}
@exact
fn run_poly_box(b: Box[c]) -> Float where Calc[c] { b.doubled() }
fn main() { () }
"#;
    check_err(&t.0, "poly_box", poly_box, "E_EXACT_INDIRECT_CALL");

    // 5. An inherited default calling a function value the `@exact`
    // function made runs code it sees.
    let indirect_in_default = r#"trait Apply[a] {
  fn run_cb(self: a, f: (a) -> Float) -> Float { f(self) }
}
struct Val { v: Float }
impl Apply[Val] {}
@exact
fn run_ind(v: Val) -> Float { v.run_cb(fn(x) { x.v }) }
fn main() { () }
"#;
    check_ok(&t.0, "indirect_in_default", indirect_in_default);

    // 6. A callee's dispatch at its own type parameter is settled by the
    // call: the impl it runs is checked like any other code, not refused as
    // unknown. Only the `@exact` function's own type parameters are unknown,
    // also where a local `fn` dispatches on them.
    let tt = "use std::tensor\nalias T3 = Tensor[Float, Fin[3]]\ntrait TT[a] { fn tt(self: a, x: T3) -> Float }\nimpl TT[Int] { fn tt(self: Int, x: T3) -> Float { tensor::reduce_sum(x) } }\nimpl TT[String] { fn tt(self: String, x: T3) -> Float { tensor::sum_strict(x) } }\nfn g(y: a, x: T3) -> Float where TT[a] { y.tt(x) }\nfn main() { () }\n";
    check_ok(&t.0, "callee_strict", &format!("{tt}@exact\nfn e(x: T3) -> Float {{ g(\"1\", x) }}\n"));
    check_ok(&t.0, "local_strict", &format!("{tt}@exact\nfn e(x: T3) -> Float {{\n  fn go(y: b, x: T3) -> Float where TT[b] {{ y.tt(x) }}\n  go(\"1\", x)\n}}\n"));
    check_ok(&t.0, "callee_std_add", "fn add_all(xs: Array[a], z: a) -> a where Add[a] {\n  var t = z\n  for x in xs { t = t + x }\n  t\n}\n@exact\nfn e(xs: Array[Float]) -> Float { add_all(xs, 0.0) }\nfn main() { () }\n");
    let fast = check_err(&t.0, "callee_fast", &format!("{tt}@exact\nfn e(x: T3) -> Float {{ g(1, x) }}\n"), "E_EXACT_FAST_OP");
    assert!(fast.contains("TT[Int].tt") && !fast.contains("E_EXACT_INDIRECT_CALL"), "{fast}");
    check_err(&t.0, "local_open", &format!("{tt}@exact\nfn e(y: a, x: T3) -> Float where TT[a] {{\n  fn go() -> Float {{ y.tt(x) }}\n  go()\n}}\n"), "E_EXACT_INDIRECT_CALL");
    // A generic local `fn` used at a known type dispatches at that type
    // however the dispatch is written: interpolation, compound assignment,
    // comparison, `show` and `for`.
    for (name, local) in [
        ("local_interp", "fn h(y: b) -> String where Display[b] { \"{y}\" }\n  let s = h(x)"),
        ("local_compound", "fn h(y: b) -> b where Add[b] { var z = y; z += y; z }\n  let s = h(x)"),
        ("local_equal", "fn h(y: b) -> Bool where Eq[b] { y == y }\n  let s = h(x)"),
        ("local_show", "fn h(y: b) -> String where Show[b] { show(y) }\n  let s = h(x)"),
        ("local_for", "fn h(ys: c) -> Int where Iterable[c] { var n = 0; for y in ys { n += 1 }; n }\n  let s = h([x])"),
    ] {
        check_ok(&t.0, name, &format!("@exact\nfn e(x: Int) -> Int {{\n  {local}\n  x\n}}\nfn main() ! Console {{ println(show(e(3))) }}\n"));
    }
    // A bound runs only the methods the code it reaches calls, and the impl's
    // own method replaces the default it overrides.
    let v = "use std::tensor\nfn fast() -> Float { let v: Tensor[Float, Fin[1]] = tensor::ones(); tensor::reduce_sum(v) }\n";
    let work = "fn work(y: a) -> Float where V[a] { get(y) }\n@exact\nfn e(x: Int) -> Float { work(x) }\nfn main() ! Console { println(show(e(31))) }\n";
    check_ok(&t.0, "overridden_default", &format!("{v}trait V[a] {{ fn get(x: a) -> Float {{ fast() }} }}\nimpl V[Int] {{ fn get(x) {{ to_float(x) }} }}\n{work}"));
    check_ok(&t.0, "uncalled_default", &format!("{v}trait V[a] {{\n  fn get(x: a) -> Float\n  fn other(x: a) -> Float {{ fast() }}\n}}\nimpl V[Int] {{ fn get(x) {{ to_float(x) }} }}\n{work}"));
    check_err(&t.0, "inherited_default", &format!("{v}trait V[a] {{ fn get(x: a) -> Float {{ fast() }} }}\nimpl V[Int] {{}}\n{work}"), "E_EXACT_FAST_OP");
    // A supertrait method that a conditional impl's subtrait bound runs is
    // code the `@exact` function runs, on every command.
    let sup = format!("{v}trait Base[a] {{ fn value(x: a) -> Float }}\ntrait Sub[a]: Base[a] {{ fn ok(x: a) -> Bool }}\nstruct W[a] {{ x: a }}\nimpl Base[W[a]] {{ fn value(x) {{ fast() }} }}\nimpl Sub[W[a]] where Send[a] {{ fn ok(x) {{ true }} }}\nfn work(y: a) -> Float where Sub[a] {{ value(y) }}\n@exact\nfn e() -> Float {{ work(W {{ x: 1 }}) }}\nfn main() ! Console {{ println(show(e())) }}\n");
    let err = check_err(&t.0, "supertrait_of_conditional_impl", &sup, "E_EXACT_FAST_OP");
    assert!(err.contains("Base[W[a]].value") || err.contains("`fast`"), "{err}");
    run_err_both(&t.0, "supertrait_of_conditional_impl", &sup, "E_EXACT_FAST_OP");
}

#[test]
fn exact_allows_polymorphic_array_concat() {
    let t = TempDir::new("exact_poly_array_concat");

    // 1. Built-in `Concat[Array[a]]` (`++`) does not dispatch on element type `a`.
    let ok_src = r#"fn append_both(xs: Array[a], ys: Array[a]) -> Array[a] {
  xs ++ ys
}

@exact
fn exact_direct(xs: Array[a], ys: Array[a]) -> Array[a] {
  xs ++ ys
}

@exact
fn exact_via_helper(xs: Array[Float], ys: Array[Float]) -> Array[Float] {
  append_both(xs, ys)
}

fn main() ! Console {
  let a = exact_direct([1.0, 2.0], [3.0])
  let b = exact_via_helper([1.0, 2.0], [3.0])
  println("{len(a)} {len(b)}")
}
"#;
    let out = parity(&t.0, "ok_array_concat", ok_src);
    assert_eq!(out, "3 3\n");

    // 2. Negative controls: polymorphic `Concat[a]`, `Eq[Array[a]]`, and `Index[Dict[a, Int]]` still reject.
    check_err(
        &t.0,
        "poly_concat",
        "@exact\nfn f(x: a, y: a) -> a where Concat[a] { x ++ y }\nfn main() { () }\n",
        "E_EXACT_INDIRECT_CALL",
    );
    check_err(
        &t.0,
        "poly_arr_eq",
        "@exact\nfn f(xs: Array[a], ys: Array[a]) -> Bool where Eq[a] { xs == ys }\nfn main() { () }\n",
        "E_EXACT_INDIRECT_CALL",
    );
    check_err(
        &t.0,
        "poly_dict_idx",
        "@exact\nfn f(d: Dict[a, Int], k: a) -> Int where Ord[a] { d[k] }\nfn main() { () }\n",
        "E_EXACT_INDIRECT_CALL",
    );
}

#[test]
fn spec_invariant_enforces_exact_kernel_and_audit() {
    let t = TempDir::new("spec_inv_exact_kernel");

    // 1. `@exact` fast op, `@exact` device op, and `@kernel` strict sum inside `struct`/`type` `spec invariant`.
    let bad_src = r#"use std::device
struct S { v: Int } spec invariant {
  @exact total fn bad_op() -> Float {
    let m: Tensor[Float, (Fin[2], Fin[2])] = tensor::ones()
    tensor::reduce_sum(m @ m)
  }
  @exact fn bad_dev() -> Int ! {DeviceOpen, Throw[DeviceError]} {
    with d <- device::open("reference")
    let _ = d
    0
  }
  @kernel total fn bad_kern(x: Tensor[Float, Fin[2]]) -> Float { tensor::sum_strict(x) }
  bad_op() >= 0.0
}
type T = A(Int) spec invariant {
  @kernel total fn bad_tk(x: Tensor[Float, Fin[2]]) -> Float { tensor::sum_strict(x) }
  true
}
fn main() ! Console { let _ = S { v: 1 }; let _ = A(1); println("ok") }
"#;
    let out = check_err(&t.0, "bad_inv", bad_src, "E_EXACT_FAST_OP");
    assert!(out.contains("E_EXACT_DEVICE"), "expected E_EXACT_DEVICE:\n{out}");
    assert!(out.contains("E_KERNEL_SIGNATURE"), "expected E_KERNEL_SIGNATURE:\n{out}");
    assert!(out.contains("E_KERNEL_STRICT_SUM"), "expected E_KERNEL_STRICT_SUM:\n{out}");

    // 2. `ker audit --json` reports fast contractions, `@exact`, and `@kernel` inside `spec invariant`.
    let aud = ker_in(&t.0, &["audit", "--json", "bad_inv.ker"]);
    let ad = Json::parse(&text(&aud.stdout)).unwrap_or_else(|e| panic!("ker audit --json: {e:?}\n{}", both(&aud)));
    let num = ad.get("numerical").expect("numerical");
    let fast = num.get("fast_contractions").and_then(Json::as_array).unwrap();
    assert!(!fast.is_empty(), "expected fast_contractions in audit:\n{}", text(&aud.stdout));
    let exacts: Vec<&str> = num.get("exact").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_str).collect();
    assert!(exacts.contains(&"S::bad_op") && exacts.contains(&"S::bad_dev"), "exacts={exacts:?}");
    let kernels: Vec<&str> = num.get("kernels").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_str).collect();
    assert!(kernels.contains(&"S::bad_kern") && kernels.contains(&"T::bad_tk"), "kernels={kernels:?}");
}

/// `@exact` and `@kernel` cover the function's own defaults and the
/// defaults that its calls run by omitting arguments.
#[test]
fn exact_and_kernel_cover_parameter_defaults() {
    let t = TempDir::new("exact_defaults");
    let m = "alias M = Tensor[Float, (Fin[2], Fin[2])]\ntotal fn mk() -> M {\n  let m: M = tensor::from_array([1.0, 2.0, 3.0, 4.0])\n  m @ m\n}\n";
    check_err(&t.0, "own_default", &format!("{m}@exact\ntotal fn f(m: M, y: M = mk()) -> M {{ m }}\nfn main() {{ () }}\n"), "E_EXACT_FAST_OP");
    // A callee's default runs only where a call omits the argument.
    let g = format!("{m}total fn g(x: M, y: M = mk()) -> M {{ x }}\n@exact\ntotal fn f(m: M) -> M {{ ");
    check_err(&t.0, "callee_default", &format!("{g}g(m) }}\nfn main() {{ () }}\n"), "E_EXACT_FAST_OP");
    std::fs::write(t.0.join("callee_given.ker"), format!("{g}g(m, m) }}\nfn main() ! Console {{ println(show(f(tensor::from_array([1.0, 2.0, 3.0, 4.0])))) }}\n")).unwrap();
    let o = ker_in(&t.0, &["run", "--eval", "callee_given.ker"]);
    assert_ok("ker run --eval callee_given.ker", &o);
    assert!(both(&o).contains("[[1.0, 2.0], [3.0, 4.0]]"), "{}", both(&o));
    // So does a derivative its own default runs.
    let ad = "alias V = Tensor[Float, Fin[3]]\ntotal fn loss(x: V) -> Float { let s = tensor::softmax(x); s[0] }\ntotal fn grad_loss() -> V { ad::grad(loss)(tensor::ones()) }\n@exact\n";
    for (name, default) in [("ad_default", "grad_loss()"), ("ad_inline_default", "ad::grad(loss)(tensor::ones())")] {
        check_err(&t.0, name, &format!("{ad}total fn go(x: V = {default}) -> V {{ x }}\nfn main() {{ () }}\n"), "E_EXACT_FAST_OP");
    }
    check_err(
        &t.0,
        "kernel_default",
        "alias M = Tensor[Float, (Fin[2], Fin[2])]\ntotal fn mk() -> Float {\n  let m: M = tensor::from_array([1.0, 2.0, 3.0, 4.0])\n  tensor::sum_strict(m)\n}\n@kernel\ntotal fn f(m: M, y: Float = mk()) -> Float { y }\nfn main() { () }\n",
        "E_KERNEL_STRICT_SUM",
    );
}

/// Every derivative that cannot be built is an error of `ker check`, in the
/// words `ker run` stops with: here one for the shapes it adds, one for a
/// comparison and one for `@exact`, each in its own function.
#[test]
fn check_reports_what_run_reports_when_a_derivative_cannot_be_built() {
    let t = TempDir::new("check_as_run");
    let src = r#"fn shapes(x: Tensor[Float, Fin[4]]) -> Float {
  let f = fn(k: Int, n: Int) { tensor::slice(x, [k], [n]) }
  tensor::reduce_sum(f(0, 3) + f(3, 1))
}
fn compares(x: Float) -> Float { if x > 0.0 { x } else { 0.0 - x } }
total fn soft(x: Tensor[Float, Fin[2]]) -> Float { tensor::sum_strict(tensor::softmax(x)) }
@exact
fn exact(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] { ad::grad(soft)(x) }
fn main() ! Console {
  println(show(ad::grad(shapes)(tensor::ones())))
  println(show(ad::grad(compares)(1.0)))
  println(show(exact(tensor::ones())))
}
"#;
    std::fs::write(t.0.join("p.ker"), src).unwrap();
    let check = ker_in(&t.0, &["check", "p.ker"]);
    assert_eq!(code(&check), 1, "{}", both(&check));
    for want in ["E_TENSOR_SHAPE: `add` needs tensors of one shape, got [3] and [1]", "-- AD UNSUPPORTED -", "-- EXACT FAST OP -"] {
        assert!(text(&check.stdout).contains(want), "expected `{want}`:\n{}", both(&check));
    }
    for backend in ["--eval", "--native-only"] {
        let run = ker_in(&t.0, &["run", backend, "p.ker"]);
        assert_eq!(code(&run), 1, "{backend}: {}", both(&run));
        assert_eq!(text(&run.stderr).trim_end(), text(&check.stdout).trim_end(), "{backend}");
    }
}
