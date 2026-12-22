//! v0.8 Wave 8-2A end-to-end compiler & runtime verification suite.
//!
//! Exercises every v0.8 exit gate through the real `ker` binary, verifying
//! compile-time diagnostics, `ker audit`, `ker hash`, `ker build --emit-stablehlo`,
//! central finite-difference AD accuracy, 6-guard Perceus FBIP tensor reuse,
//! Law Zero & `-0.0` semantics, and exact `--eval == --native-only --asan --stats`
//! parity with `live_bytes == 0` and zero sanitizer reports.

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
        let p = std::env::temp_dir().join(format!("ker-v08-e2e-{}-{}-{}", tag, std::process::id(), n));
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

/// Run `target` on both `--eval` and `--native-only --asan --stats`, asserting
/// zero exit status, zero sanitizer errors, identical program stdout, and
/// `live_bytes == 0` at native exit. Returns `(program_stdout, native_raw_stdout)`.
fn run_parity(dir: &Path, target: &str) -> (String, String) {
    let ev = ker_in(dir, &["run", "--eval", target]);
    assert_ok(&format!("ker run --eval {target}"), &ev);
    let nat = ker_in(dir, &["run", "--native-only", "--asan", "--stats", target]);
    assert_clean_sanitizers(target, &text(&nat.stderr));
    assert_ok(&format!("ker run --native-only --asan --stats {target}"), &nat);
    let eo = text(&ev.stdout);
    let no = text(&nat.stdout);
    assert_eq!(eo, program_output(&no), "{target}: eval/native stdout mismatch");
    assert_eq!(stats_for(&no, "exit")["live_bytes"], 0, "{target}: native heap leaked:\n{no}");
    (eo, no)
}

/// Assert `ker check --json` (or `ker build --emit-stablehlo --json`) fails
/// with diagnostic code `want_code`.
fn assert_check_error(dir: &Path, name: &str, src: &str, want_code: &str) {
    let file = format!("{name}.ker");
    std::fs::write(dir.join(&file), src).unwrap();
    let o = ker_in(dir, &["check", "--json", &file]);
    let out = text(&o.stdout);
    let err = text(&o.stderr);
    assert_ne!(code(&o), 0, "{name}: expected check failure with {want_code}, got exit 0:\n{out}\n{err}");
    let combined = format!("{out}\n{err}");
    assert!(
        combined.contains(want_code),
        "{name}: expected diagnostic code `{want_code}`, got:\nstdout:\n{out}\nstderr:\n{err}"
    );
}

fn assert_def_zero_unproved_obligations(audit_json: &Json, def_name: &str) {
    let defs = audit_json
        .get("definitions")
        .and_then(|v| v.as_array())
        .unwrap_or_else(|| panic!("audit JSON missing definitions:\n{}", audit_json.to_pretty()));
    let entry = defs
        .iter()
        .find(|d| d.get("name").and_then(|v| v.as_str()) == Some(def_name))
        .unwrap_or_else(|| panic!("audit JSON missing def `{def_name}`:\n{}", audit_json.to_pretty()));
    assert_eq!(entry.get("pure_total").and_then(|v| v.as_bool()), Some(true), "{def_name} should be pure_total: {}", entry.to_pretty());
    assert_eq!(
        entry.get("termination").and_then(|v| v.as_str()),
        Some("proved"),
        "{def_name} termination should be proved: {}",
        entry.to_pretty()
    );
    assert_eq!(
        entry.get("unproved_domain_obligations").and_then(|v| v.as_i64()),
        Some(0),
        "{def_name} should have 0 unproved bounds obligations: {}",
        entry.to_pretty()
    );
}

// ============================================================================
// Semantic Gate 1: Symbolic index-typed total matmul (0 bounds obligations),
// Fin[N], derive(Ix) enums, flat 4D product tuples, and all 7 dtypes.
// ============================================================================

#[test]
fn semantic_gate1_symbolic_matmul_zero_obligations_index_sets_and_7_dtypes() {
    let t = TempDir::new("gate1");
    let src = r#"type Channel = Red | Green | Blue derive(Ix)

total fn matmul(a: Tensor[F64, (m, k)], b: Tensor[F64, (k, n)]) -> Tensor[F64, (m, n)] where Ix[m], Ix[k], Ix[n] {
  [i, j => sum(for l => a[i, l] * b[l, j])]
}

total fn read4d(x: Tensor[F64, (b, h, s, d)], ib: b, ih: h, is_: s, id: d) -> Float where Ix[b], Ix[h], Ix[s], Ix[d] {
  x[ib, ih, is_, id]
}

total fn weighted_channels(x: Tensor[F64, Channel], w: Tensor[F64, Channel]) -> Float {
  sum(for c => x[c] * w[c])
}

fn main() ! Console {
  // 1. Symbolic index-typed matmul over Fin[N]
  let a: Tensor[F64, (Fin[2], Fin[3])] = tensor::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
  let b: Tensor[F64, (Fin[3], Fin[2])] = tensor::from_array([7.0, 8.0, 9.0, 10.0, 11.0, 12.0])
  let c = matmul(a, b)
  println(show(c))
  println(show(c == a @ b))

  // 2. Fin[N] including Fin[0] and ix::{ordinal, from_int}
  let empty: Tensor[F64, Fin[0]] = tensor::zeros()
  println(show(tensor::shape(empty)))
  let k_ok: Option[Fin[3]] = ix::from_int(2)
  let k_none: Option[Fin[3]] = ix::from_int(3)
  println(show(k_ok))
  println(show(k_none))

  // 3. derive(Ix) fieldless enum index set
  let rgb: Tensor[F64, Channel] = [ch => if ix::ordinal(ch) == 0 { 0.25 } else if ix::ordinal(ch) == 1 { 0.5 } else { 0.75 }]
  let cw: Tensor[F64, Channel] = tensor::from_array([2.0, 4.0, 8.0])
  println(show(rgb[Green]))
  println(show(ix::ordinal(Blue)))
  let ch_opt: Option[Channel] = ix::from_int(1)
  println(show(ch_opt))
  println(show(weighted_channels(rgb, cw)))

  // 4. Flat product tuple (b, h, s, d) rank-4 tensor
  let t4: Tensor[F64, (Fin[2], Fin[2], Fin[2], Fin[2])] = tensor::from_array([
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
    8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0
  ])
  println(show(read4d(t4, 1, 0, 1, 1)))
  println(show(tensor::shape(t4)))

  // 5. All 7 dtypes: F64, F32, BF16, F16, I64, I32, Bool
  let d_f64: Tensor[F64, Fin[3]] = tensor::from_array([1.25, -2.5, 3.75])
  let d_f32: Tensor[F32, Fin[3]] = tensor::cast_f32(d_f64)
  let d_bf16: Tensor[BF16, Fin[3]] = tensor::cast_bf16(d_f64)
  let d_f16: Tensor[F16, Fin[3]] = tensor::cast_f16(d_f64)
  let d_i64: Tensor[I64, Fin[3]] = tensor::from_array([10, -20, 30])
  let d_i32_a: Tensor[I32, Fin[3]] = tensor::ones()
  let d_i32_b: Tensor[I32, Fin[3]] = d_i32_a + d_i32_a
  let d_bool: Tensor[Bool, Fin[3]] = tensor::gt(d_f64, tensor::zeros())
  println(show(d_f64))
  println(show(d_f32 + d_f32))
  println(show(d_bf16 + d_bf16))
  println(show(d_f16 + d_f16))
  println(show(d_i64 + d_i64))
  println(show(d_i32_b))
  println(show(d_bool))
}
"#;
    t.write("gate1.ker", src);

    // Zero unproved bounds obligations inside total functions
    let aud = ker_in(&t.0, &["audit", "--json", "gate1.ker"]);
    assert_ok("ker audit --json gate1.ker", &aud);
    let j = Json::parse(&text(&aud.stdout)).unwrap();
    assert_def_zero_unproved_obligations(&j, "matmul");
    assert_def_zero_unproved_obligations(&j, "read4d");
    assert_def_zero_unproved_obligations(&j, "weighted_channels");

    let (out, _) = run_parity(&t.0, "gate1.ker");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "tensor([[58.0, 64.0], [139.0, 154.0]])");
    assert_eq!(lines[1], "true");
    assert_eq!(lines[2], "[0]");
    assert_eq!(lines[3], "Some(2)");
    assert_eq!(lines[4], "None");
    assert_eq!(lines[5], "0.5");
    assert_eq!(lines[6], "2");
    assert_eq!(lines[7], "Some(Green)");
    assert_eq!(lines[8], "8.5");
    assert_eq!(lines[9], "11.0");
    assert_eq!(lines[10], "[2, 2, 2, 2]");
    assert_eq!(lines[11], "tensor([1.25, -2.5, 3.75])");
    assert_eq!(lines[12], "tensor([2.5, -5.0, 7.5])");
    assert_eq!(lines[13], "tensor([2.5, -5.0, 7.5])");
    assert_eq!(lines[14], "tensor([2.5, -5.0, 7.5])");
    assert_eq!(lines[15], "tensor([20, -40, 60])");
    assert_eq!(lines[16], "tensor([2, 2, 2])");
    assert_eq!(lines[17], "tensor([true, false, true])");
}

// ============================================================================
// Semantic Gate 2: Static dimension/index mismatch, E_SEALED_TRAIT on user
// `impl Ix[...]`, out-of-range Fin[N] literal index, and E_SKOLEM_ESCAPE
// (direct return, captured `var`, direct callback, and mixing runtime sets).
// ============================================================================

#[test]
fn semantic_gate2_static_rejections_sealed_ix_oob_and_skolem_escape() {
    let t = TempDir::new("gate2");

    // 1. Static dimension mismatch on elementwise add
    assert_check_error(
        &t.0,
        "dim_mismatch_add",
        r#"fn bad() -> Tensor[F64, Fin[3]] {
  let a: Tensor[F64, Fin[3]] = tensor::zeros()
  let b: Tensor[F64, Fin[4]] = tensor::zeros()
  a + b
}
"#,
        "E_TYPE_MISMATCH",
    );

    // 2. Static inner dimension mismatch on matmul
    assert_check_error(
        &t.0,
        "dim_mismatch_mm",
        r#"fn bad() -> Tensor[F64, (Fin[2], Fin[2])] {
  let a: Tensor[F64, (Fin[2], Fin[3])] = tensor::zeros()
  let b: Tensor[F64, (Fin[4], Fin[2])] = tensor::zeros()
  a @ b
}
"#,
        "E_TYPE_MISMATCH",
    );

    // 3. Index-set kind mismatch (enum used to index Fin[3])
    assert_check_error(
        &t.0,
        "ix_mismatch_enum",
        r#"type Channel = Red | Green | Blue derive(Ix)

fn bad(t: Tensor[F64, Fin[3]]) -> Float {
  t[Red]
}
"#,
        "E_TYPE_MISMATCH",
    );

    // 4. Bare integer in non-Fin type position & non-literal Fin argument
    assert_check_error(
        &t.0,
        "bare_int_in_type",
        r#"fn bad(x: Tensor[F64, 3]) -> Tensor[F64, 3] { x }
"#,
        "E_RESERVED_SHAPE_SYNTAX",
    );
    assert_check_error(
        &t.0,
        "fin_non_literal",
        r#"fn bad(x: Tensor[F64, Fin[Int]]) -> Tensor[F64, Fin[Int]] { x }
"#,
        "E_INDEX_SET_LITERAL",
    );

    // 5. User-written `impl Ix[...]` rejected with E_SEALED_TRAIT
    assert_check_error(
        &t.0,
        "sealed_ix",
        r#"type MyIx = A | B

impl Ix[MyIx] {}
"#,
        "E_SEALED_TRAIT",
    );

    // 6. Out-of-range literal indices on Fin[N] (1D, 2D, and Fin[0])
    assert_check_error(
        &t.0,
        "fin_oob_1d",
        r#"fn bad(t: Tensor[F64, Fin[3]]) -> Float { t[3] }
"#,
        "E_INDEX_OUT_OF_RANGE",
    );
    assert_check_error(
        &t.0,
        "fin_oob_2d",
        r#"fn bad(m: Tensor[F64, (Fin[2], Fin[3])]) -> Float { m[0, 3] }
"#,
        "E_INDEX_OUT_OF_RANGE",
    );
    assert_check_error(
        &t.0,
        "fin_oob_empty",
        r#"fn bad(e: Tensor[F64, Fin[0]]) -> Float { e[0] }
"#,
        "E_INDEX_OUT_OF_RANGE",
    );

    // 7. Skolem escape: direct return from `with x <- tensor::sized(...)`
    assert_check_error(
        &t.0,
        "skolem_direct_return",
        r#"fn leak(xs: Array[Float]) {
  with x <- tensor::sized(xs)
  x
}
"#,
        "E_SKOLEM_ESCAPE",
    );

    // 8. Skolem escape via captured outer `var`
    assert_check_error(
        &t.0,
        "skolem_var_capture",
        r#"fn leak_var(xs: Array[Float]) -> Int {
  var escaped = None
  with x <- tensor::sized(xs)
  escaped = Some(x)
  0
}
"#,
        "E_SKOLEM_ESCAPE",
    );

    // 9. Skolem escape via direct callback form `tensor::sized(xs, fn(x) { x })`
    assert_check_error(
        &t.0,
        "skolem_direct_cb",
        r#"fn leak_cb(xs: Array[Float]) {
  tensor::sized(xs, fn(x) { x })
}
"#,
        "E_SKOLEM_ESCAPE",
    );

    // 10. Skolem escape from `tensor::refine_shape` and `tensor::window`
    assert_check_error(
        &t.0,
        "skolem_refine_var",
        r#"fn leak_refine(xs: Array[Float]) -> Int {
  var hold = None
  with m <- tensor::refine_shape(xs, (2, 2))
  hold = Some(m)
  0
}
"#,
        "E_SKOLEM_ESCAPE",
    );
    assert_check_error(
        &t.0,
        "skolem_window_ret",
        r#"fn leak_win(t: Tensor[F64, Fin[4]]) {
  with w <- tensor::window(t, 1, 2)
  w
}
"#,
        "E_SKOLEM_ESCAPE",
    );

    // 11. Two separately opened runtime index sets cannot be mixed
    assert_check_error(
        &t.0,
        "distinct_runtime_skolems",
        r#"fn bad_mix(xs: Array[Float], ys: Array[Float]) -> Float {
  with a <- tensor::sized(xs)
  with b <- tensor::sized(ys)
  sum(for i => a[i] + b[i])
}
"#,
        "E_TYPE_MISMATCH",
    );
}

// ============================================================================
// Semantic Gate 3: Dynamic runtime shape checked ONCE at tensor::{sized,
// refine_shape, window} boundary, zero checks inside `total fn`, matching
// eval == native --asan, plus boundary trap parity.
// ============================================================================

#[test]
fn semantic_gate3_dynamic_boundary_checks_and_zero_inner_obligations() {
    let t = TempDir::new("gate3");
    let ok_src = r#"total fn sum_sq(v: Tensor[F64, n]) -> Float where Ix[n] {
  sum(for i => v[i] * v[i])
}

total fn gram(m: Tensor[F64, (r, c)]) -> Tensor[F64, (r, r)] where Ix[r], Ix[c] {
  let mt = tensor::transpose(m)
  [i, j => sum(for l => m[i, l] * mt[l, j])]
}

fn main() ! Console {
  let raw = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  with v <- tensor::sized(raw)
  println(show(sum_sq(v)))
  with w <- tensor::window(v, 1, 3)
  println(show(sum_sq(w)))
  println(show(tensor::to_array(w)))
  with m <- tensor::refine_shape(raw, (2, 3))
  println(show(gram(m)))
}
"#;
    t.write("dyn_ok.ker", ok_src);

    // Zero unproved bounds obligations inside polymorphic total helpers
    let aud = ker_in(&t.0, &["audit", "--json", "dyn_ok.ker"]);
    assert_ok("ker audit --json dyn_ok.ker", &aud);
    let j = Json::parse(&text(&aud.stdout)).unwrap();
    assert_def_zero_unproved_obligations(&j, "sum_sq");
    assert_def_zero_unproved_obligations(&j, "gram");

    let (out, _) = run_parity(&t.0, "dyn_ok.ker");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "91.0");
    assert_eq!(lines[1], "29.0");
    assert_eq!(lines[2], "[2.0, 3.0, 4.0]");
    assert_eq!(lines[3], "tensor([[14.0, 32.0], [32.0, 77.0]])");

    // Boundary traps on refine_shape mismatch & window out-of-range agree on eval & native
    for (name, trap_src) in [
        (
            "trap_refine",
            r#"fn main() ! Console {
  with m <- tensor::refine_shape([1.0, 2.0, 3.0], (2, 2))
  println(show(m))
}
"#,
        ),
        (
            "trap_window",
            r#"fn main() ! Console {
  with v <- tensor::sized([1.0, 2.0, 3.0, 4.0])
  with w <- tensor::window(v, 2, 5)
  println(show(w))
}
"#,
        ),
    ] {
        let f = format!("{name}.ker");
        t.write(&f, trap_src);
        let ev = ker_in(&t.0, &["run", "--eval", &f]);
        let nat = ker_in(&t.0, &["run", "--native-only", "--asan", &f]);
        assert_clean_sanitizers(name, &text(&nat.stderr));
        assert_ne!(code(&ev), 0, "{name}: eval should trap");
        assert_ne!(code(&nat), 0, "{name}: native should trap");
    }
}

// ============================================================================
// Semantic Gate 4 (Part A): 2-Layer MLP (broadcast biases) + 2D CNN (conv2d +
// bias + relu) with ad::value_and_grad, verified against central finite
// differences AND eval == native --asan --stats (live_bytes == 0).
// ============================================================================

#[test]
fn semantic_gate4_mlp_and_cnn_ad_parity_and_finite_diff() {
    let t = TempDir::new("gate4_mlp_cnn");
    let src = r#"fn check_fd(f: (Array[Float]) -> Float, base: Array[Float], grad: Array[Float], tol: Float) -> Unit {
  let eps = 1e-6
  var max_err = 0.0
  var i = 0
  while i < len(base) {
    var plus = base
    plus[i] = base[i] + eps
    var minus = base
    minus[i] = base[i] - eps
    let fd = (f(plus) - f(minus)) / (2.0 * eps)
    let diff = abs(grad[i] - fd)
    assert(float::is_finite(grad[i]))
    if diff > max_err { max_err = diff }
    i = i + 1
  }
  assert(max_err < tol)
}

total fn mlp_loss(
  p: (
    Tensor[F64, (Fin[3], Fin[4])],
    Tensor[F64, Fin[4]],
    Tensor[F64, (Fin[4], Fin[2])],
    Tensor[F64, Fin[2]],
  ),
) -> Float {
  let (w1, b1, w2, b2) = p
  let x: Tensor[F64, (Fin[3], Fin[3])] = tensor::from_array([
    0.5, -1.2, 0.8,
    -0.4, 0.9, 1.3,
    1.1, 0.3, -0.7
  ])
  let target: Tensor[F64, (Fin[3], Fin[2])] = tensor::from_array([
    0.2, -0.5,
    0.7, 0.1,
    -0.3, 0.9
  ])
  let bb1: Tensor[F64, (Fin[3], Fin[4])] = tensor::broadcast(b1)
  let bb2: Tensor[F64, (Fin[3], Fin[2])] = tensor::broadcast(b2)
  let h = tensor::relu(x @ w1 + bb1)
  let diff = h @ w2 + bb2 - target
  tensor::sum_strict(diff * diff)
}

total fn cnn_loss(
  p: (
    Tensor[F64, (Fin[1], Fin[1], Fin[4], Fin[4])],
    Tensor[F64, (Fin[2], Fin[1], Fin[2], Fin[2])],
    Tensor[F64, (Fin[1], Fin[2], Fin[1], Fin[1])],
  ),
) -> Float {
  let (img, k, b) = p
  let y: Tensor[F64, (Fin[1], Fin[2], Fin[3], Fin[3])] = tensor::conv2d(img, k)
  let bb: Tensor[F64, (Fin[1], Fin[2], Fin[3], Fin[3])] = tensor::broadcast(b)
  let h = tensor::relu(y + bb)
  tensor::sum_strict(h * h)
}

fn main() ! Console {
  // 2-Layer MLP
  let w1_a = [0.2, -0.3, 0.5, 0.1, -0.4, 0.6, -0.2, 0.3, 0.7, -0.1, 0.25, -0.35]
  let b1_a = [0.15, -0.05, 0.2, 0.1]
  let w2_a = [0.3, -0.2, 0.4, 0.1, -0.5, 0.25, 0.15, -0.3]
  let b2_a = [0.05, -0.1]
  let w1: Tensor[F64, (Fin[3], Fin[4])] = tensor::from_array(w1_a)
  let b1: Tensor[F64, Fin[4]] = tensor::from_array(b1_a)
  let w2: Tensor[F64, (Fin[4], Fin[2])] = tensor::from_array(w2_a)
  let b2: Tensor[F64, Fin[2]] = tensor::from_array(b2_a)
  let (mloss, (gw1, gb1, gw2, gb2)) = ad::value_and_grad(mlp_loss)((w1, b1, w2, b2))
  check_fd(fn(a) { mlp_loss((tensor::from_array(a), b1, w2, b2)) }, w1_a, tensor::to_array(gw1), 1e-5)
  check_fd(fn(a) { mlp_loss((w1, tensor::from_array(a), w2, b2)) }, b1_a, tensor::to_array(gb1), 1e-5)
  check_fd(fn(a) { mlp_loss((w1, b1, tensor::from_array(a), b2)) }, w2_a, tensor::to_array(gw2), 1e-5)
  check_fd(fn(a) { mlp_loss((w1, b1, w2, tensor::from_array(a))) }, b2_a, tensor::to_array(gb2), 1e-5)
  println("mlp_fd_ok")
  println(show(mloss))
  println(show(gb1))
  println(show(gb2))

  // 2D CNN
  let img_a = [
    0.2, -0.5, 0.9, 0.4,
    -0.3, 0.8, 0.1, -0.6,
    0.7, 0.3, -0.2, 0.5,
    -0.1, 0.6, -0.4, 0.25
  ]
  let k_a = [0.4, -0.2, 0.3, 0.5, -0.35, 0.25, 0.15, 0.45]
  let cb_a = [0.2, -0.1]
  let img: Tensor[F64, (Fin[1], Fin[1], Fin[4], Fin[4])] = tensor::from_array(img_a)
  let k: Tensor[F64, (Fin[2], Fin[1], Fin[2], Fin[2])] = tensor::from_array(k_a)
  let cb: Tensor[F64, (Fin[1], Fin[2], Fin[1], Fin[1])] = tensor::from_array(cb_a)
  let (closs, (gimg, gk, gcb)) = ad::value_and_grad(cnn_loss)((img, k, cb))
  check_fd(fn(a) { cnn_loss((tensor::from_array(a), k, cb)) }, img_a, tensor::to_array(gimg), 1e-5)
  check_fd(fn(a) { cnn_loss((img, tensor::from_array(a), cb)) }, k_a, tensor::to_array(gk), 1e-5)
  check_fd(fn(a) { cnn_loss((img, k, tensor::from_array(a))) }, cb_a, tensor::to_array(gcb), 1e-5)
  println("cnn_fd_ok")
  println(show(closs))
  println(show(gk))
  println(show(gcb))
}
"#;
    t.write("mlp_cnn.ker", src);
    let (out, _) = run_parity(&t.0, "mlp_cnn.ker");
    assert!(out.contains("mlp_fd_ok\n"), "{out}");
    assert!(out.contains("cnn_fd_ok\n"), "{out}");
}

// ============================================================================
// Semantic Gate 4 (Part B): Transformer attention block (gather + bmm + causal
// select mask + softmax + layernorm + grad) and double-masked select with
// inf/NaN in unselected branches (finite exact gradient, zero NaNs).
// ============================================================================

#[test]
fn semantic_gate4_transformer_attention_and_double_masked_select_ad() {
    let t = TempDir::new("gate4_transformer");
    let src = r#"fn check_fd(f: (Array[Float]) -> Float, base: Array[Float], grad: Array[Float], tol: Float) -> Unit {
  let eps = 1e-6
  var max_err = 0.0
  var i = 0
  while i < len(base) {
    var plus = base
    plus[i] = base[i] + eps
    var minus = base
    minus[i] = base[i] - eps
    let fd = (f(plus) - f(minus)) / (2.0 * eps)
    let diff = abs(grad[i] - fd)
    assert(float::is_finite(grad[i]))
    if diff > max_err { max_err = diff }
    i = i + 1
  }
  assert(max_err < tol)
}

total fn transformer_loss(
  p: (
    Tensor[F64, (Fin[4], Fin[2])],
    Tensor[F64, (Fin[2], Fin[2])],
    Tensor[F64, Fin[2]],
    Tensor[F64, Fin[2]],
  ),
) -> Float {
  let (emb, wq, gamma, beta) = p
  let ids: Tensor[Int, Fin[3]] = tensor::from_array([3, 0, 2])
  let x = tensor::gather(emb, ids)
  let q: Tensor[F64, (Fin[1], Fin[3], Fin[2])] = tensor::reshape(x @ wq)
  let k: Tensor[F64, (Fin[1], Fin[2], Fin[3])] = tensor::reshape(tensor::transpose(x))
  let v: Tensor[F64, (Fin[1], Fin[3], Fin[2])] = tensor::reshape(x)
  let raw_scores = tensor::bmm(q, k)
  let causal_mask: Tensor[Bool, (Fin[1], Fin[3], Fin[3])] = tensor::from_array([
    true, false, false,
    true, true, false,
    true, true, true
  ])
  let neg_big: Tensor[F64, (Fin[1], Fin[3], Fin[3])] = tensor::full(-1000000000.0)
  let masked = tensor::select(causal_mask, raw_scores, neg_big)
  let probs = tensor::softmax(masked)
  let ctx: Tensor[F64, (Fin[3], Fin[2])] = tensor::reshape(tensor::bmm(probs, v))
  let y = tensor::layernorm(ctx, gamma, beta, 1e-5)
  tensor::sum_strict(y * y)
}

total fn double_masked_select_loss(x: Tensor[F64, Fin[4]]) -> Float {
  let zero: Tensor[F64, Fin[4]] = tensor::zeros()
  let one: Tensor[F64, Fin[4]] = tensor::ones()
  let ok = tensor::gt(x, zero)
  let safe_x = tensor::select(ok, x, one)
  let pos_branch = tensor::log(safe_x)
  let pos_inf = one / zero
  let neg_inf = tensor::neg(pos_inf)
  let nan_t = pos_inf - pos_inf
  let step1 = tensor::select(ok, pos_branch, neg_inf)
  let step2 = tensor::select(ok, step1, nan_t)
  let clean = tensor::select(ok, step2, zero)
  tensor::sum_strict(clean)
}

fn main() ! Console {
  // 1. Causal Transformer attention block + central finite differences
  let emb_a = [0.1, 0.25, 0.3, -0.4, -0.15, 0.5, 0.2, -0.2]
  let wq_a = [0.5, -0.25, 0.3, 0.7]
  let g_a = [1.1, 0.9]
  let b_a = [0.05, -0.05]
  let emb: Tensor[F64, (Fin[4], Fin[2])] = tensor::from_array(emb_a)
  let wq: Tensor[F64, (Fin[2], Fin[2])] = tensor::from_array(wq_a)
  let gamma: Tensor[F64, Fin[2]] = tensor::from_array(g_a)
  let beta: Tensor[F64, Fin[2]] = tensor::from_array(b_a)
  let (loss, (gemb, gwq, ggamma, gbeta)) = ad::value_and_grad(transformer_loss)((emb, wq, gamma, beta))
  check_fd(fn(a) { transformer_loss((tensor::from_array(a), wq, gamma, beta)) }, emb_a, tensor::to_array(gemb), 1e-5)
  check_fd(fn(a) { transformer_loss((emb, tensor::from_array(a), gamma, beta)) }, wq_a, tensor::to_array(gwq), 1e-5)
  check_fd(fn(a) { transformer_loss((emb, wq, tensor::from_array(a), beta)) }, g_a, tensor::to_array(ggamma), 1e-5)
  check_fd(fn(a) { transformer_loss((emb, wq, gamma, tensor::from_array(a))) }, b_a, tensor::to_array(gbeta), 1e-5)
  println("transformer_fd_ok")
  println(show(loss))
  println(show(gemb))

  // 2. Double-masked select with inf and NaN in unselected branches:
  //    d/dx log(x) = 1/x where x > 0, and 0.0 where x <= 0 (exact, finite, zero NaNs).
  let xs: Tensor[F64, Fin[4]] = tensor::from_array([2.0, 0.0, -3.0, 0.5])
  let gxs = ad::grad(double_masked_select_loss)(xs)
  let expected: Tensor[F64, Fin[4]] = tensor::from_array([0.5, 0.0, 0.0, 2.0])
  assert(gxs == expected)
  assert(float::is_finite(gxs[0]) and float::is_finite(gxs[1]) and float::is_finite(gxs[2]) and float::is_finite(gxs[3]))
  println(show(gxs))
}
"#;
    t.write("transformer_select.ker", src);
    let (out, _) = run_parity(&t.0, "transformer_select.ker");
    assert!(out.contains("transformer_fd_ok\n"), "{out}");
    assert!(out.contains("tensor([0.5, 0.0, 0.0, 2.0])\n"), "{out}");
}

// ============================================================================
// Semantic Gate 4 (Part C): Higher-order AD (`grad(grad(f))`), `jvp` == `<grad, v>`,
// `vjp`, `stop_gradient`, and finite `multi` probabilistic models (`Fin[K]` and
// `derive(Ix)` enum) inside `ad::grad`, plus `E_AD_OUTER_EFFECT` and
// `E_AD_UNBOUNDED_MULTI` rejections.
// ============================================================================

#[test]
fn semantic_gate4_higher_order_ad_jvp_vjp_and_finite_multi_ad() {
    let t = TempDir::new("gate4_ho_multi");
    let src = r#"type Mode = Alpha | Beta | Gamma derive(Ix)

effect ChooseFin { multi pick_fin() -> Fin[3] }
effect ChooseMode { multi pick_mode() -> Mode }

total fn quartic(x: Float) -> Float {
  let x2 = x * x
  x2 * x2 + 3.0 * x * x
}

total fn quad_tensor(x: Tensor[F64, Fin[3]]) -> Float {
  let w: Tensor[F64, Fin[3]] = tensor::from_array([1.5, -2.0, 4.0])
  tensor::sum_strict(w * x * x)
}

total fn stop_grad_fn(x: Tensor[F64, Fin[3]]) -> Float {
  let sg = ad::stop_gradient(x)
  tensor::sum_strict(x * sg)
}

total fn expected_fin(w: Tensor[F64, Fin[3]]) -> Float {
  let probs: Tensor[F64, Fin[3]] = tensor::from_array([0.2, 0.5, 0.3])
  handle {
    let k = pick_fin()
    w[k] * w[k] * w[k]
  } {
    return(v) => v,
    pick_fin() => sum(for i => probs[i] * resume(i)),
  }
}

total fn expected_mode(w: Tensor[F64, Mode]) -> Float {
  let probs: Tensor[F64, Mode] = tensor::from_array([0.25, 0.5, 0.25])
  handle {
    let m = pick_mode()
    w[m] * w[m]
  } {
    return(v) => v,
    pick_mode() => sum(for i => probs[i] * resume(i)),
  }
}

fn check_fd(f: (Array[Float]) -> Float, base: Array[Float], grad: Array[Float], tol: Float) -> Unit {
  let eps = 1e-6
  var max_err = 0.0
  var i = 0
  while i < len(base) {
    var plus = base
    plus[i] = base[i] + eps
    var minus = base
    minus[i] = base[i] - eps
    let fd = (f(plus) - f(minus)) / (2.0 * eps)
    let diff = abs(grad[i] - fd)
    if diff > max_err { max_err = diff }
    i = i + 1
  }
  assert(max_err < tol)
}

fn main() ! Console {
  // 1. Higher-order AD: d^2/dx^2 (x^4 + 3x^2) = 12x^2 + 6; at x = 2.0 => 54.0
  let d2 = ad::grad(ad::grad(quartic))(2.0)
  assert(abs(d2 - 54.0) < 1e-12)
  println(show(d2))

  // 2. jvp == <grad, v> and vjp agreement on tensor function
  let x: Tensor[F64, Fin[3]] = tensor::from_array([1.0, -2.0, 3.0])
  let v: Tensor[F64, Fin[3]] = tensor::from_array([0.5, 1.0, -0.25])
  let g = ad::grad(quad_tensor)(x)
  let (val_jvp, df_jvp) = ad::jvp(quad_tensor, x, v)
  let (val_vjp, g_vjp) = ad::vjp(quad_tensor, x, 1.0)
  let inner = tensor::sum_strict(g * v)
  assert(abs(df_jvp - inner) < 1e-12)
  assert(abs(val_jvp - val_vjp) < 1e-12)
  assert(g == g_vjp)
  println(show(df_jvp))
  println(show(inner))

  // 3. stop_gradient: d/dx sum(x * stop_grad(x)) = x (not 2*x)
  let gsg = ad::grad(stop_grad_fn)(x)
  assert(gsg == x)
  println(show(gsg))

  // 4. Finite multi over Fin[3]: d/dw_k (p_k * w_k^3) = 3 * p_k * w_k^2
  let wf_a = [1.0, 2.0, 3.0]
  let wf: Tensor[F64, Fin[3]] = tensor::from_array(wf_a)
  let gwf = ad::grad(expected_fin)(wf)
  check_fd(fn(a) { expected_fin(tensor::from_array(a)) }, wf_a, tensor::to_array(gwf), 1e-5)
  println(show(gwf))

  // 5. Finite multi over derive(Ix) enum: d/dw_m (p_m * w_m^2) = 2 * p_m * w_m
  let wm_a = [2.0, 3.0, 4.0]
  let wm: Tensor[F64, Mode] = tensor::from_array(wm_a)
  let gwm = ad::grad(expected_mode)(wm)
  check_fd(fn(a) { expected_mode(tensor::from_array(a)) }, wm_a, tensor::to_array(gwm), 1e-5)
  println(show(gwm))
}
"#;
    t.write("ho_multi.ker", src);
    let (out, _) = run_parity(&t.0, "ho_multi.ker");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "54.0");
    assert_eq!(lines[1], lines[2]);
    assert_eq!(lines[3], "tensor([1.0, -2.0, 3.0])");
    assert_eq!(lines[5], "tensor([1.0, 3.0, 2.0])");
}

#[test]
fn semantic_gate4_ad_compile_time_rejections() {
    let t = TempDir::new("gate4_reject");

    // 1. E_AD_OUTER_EFFECT: unhandled outer effect on differentiated function
    assert_check_error(
        &t.0,
        "ad_outer_effect",
        r#"fn noisy(x: Float) -> Float ! Console {
  println(show(x))
  x * x
}

fn main() ! Console {
  println(show(ad::grad(noisy)(2.0)))
}
"#,
        "E_AD_OUTER_EFFECT",
    );

    // 2. E_AD_UNBOUNDED_MULTI: multi operation returning unbounded Int
    assert_check_error(
        &t.0,
        "ad_unbounded_multi",
        r#"effect Unbounded { multi draw() -> Int }

total fn bad_model(x: Float) -> Float {
  handle {
    let n = draw()
    if n == 0 { x * x } else { x }
  } {
    return(v) => v,
    draw() => 0.5 * resume(0) + 0.5 * resume(1),
  }
}

fn main() ! Console {
  println(show(ad::grad(bad_model)(2.0)))
}
"#,
        "E_AD_UNBOUNDED_MULTI",
    );
}

// ============================================================================
// FBIP 6-Guard Reuse Gate: unique canonical tensor reuses storage in place
// (allocs == 0, reuses > 0, live_bytes == 0), while aliased tensors, broadcast
// views (both shared-storage and unique-storage stride-0!), and `--no-reuse`
// copy safely without mutating aliases.
// ============================================================================

#[test]
fn fbip_6_guard_tensor_reuse_gate() {
    let t = TempDir::new("fbip_tensor");
    let src = r#"fn unique_broadcast_only() -> Tensor[F64, (Fin[2], Fin[3])] {
  let v: Tensor[F64, Fin[3]] = tensor::from_array([10.0, 20.0, 30.0])
  tensor::broadcast(v)
}

fn main() ! {Console, RuntimeStats} {
  let l_u1 = "unique_unary"
  let l_u2 = "unique_binary"
  let l_al = "aliased_neg"
  let l_bs = "bcast_shared"
  let l_bu = "bcast_unique_storage"

  // 1. Unique canonical unary chain: 3 in-place reuses, 0 allocs
  let u: Tensor[F64, Fin[4]] = tensor::from_array([1.0, -2.0, 3.0, -4.0])
  bench_reset_stats()
  let u2 = tensor::neg(tensor::abs(tensor::relu(u)))
  bench_report_stats(l_u1)
  println(show(u2))

  // 2. Unique canonical binary add (lhs unique, rhs kept alive): 1 reuse, 0 allocs, rhs intact
  let x: Tensor[F64, Fin[4]] = tensor::from_array([1.0, 2.0, 3.0, 4.0])
  let y: Tensor[F64, Fin[4]] = tensor::from_array([10.0, 20.0, 30.0, 40.0])
  bench_reset_stats()
  let z = x + y
  bench_report_stats(l_u2)
  println(show(y))
  println(show(z))

  // 3. Aliased tensor (Guard 2 & 3): copies safely, 0 reuses, alias intact
  let a: Tensor[F64, Fin[4]] = tensor::from_array([5.0, 6.0, 7.0, 8.0])
  bench_reset_stats()
  let a2 = tensor::neg(a)
  bench_report_stats(l_al)
  println(show(a))
  println(show(a2))

  // 4. Broadcast view with live source (Guards 3, 4, 5): copies safely, 0 reuses, source intact
  let v: Tensor[F64, Fin[3]] = tensor::from_array([2.0, 4.0, 6.0])
  let bv: Tensor[F64, (Fin[2], Fin[3])] = tensor::broadcast(v)
  bench_reset_stats()
  let bv2 = tensor::neg(bv)
  bench_report_stats(l_bs)
  println(show(v))
  println(show(bv2))

  // 5. Broadcast view with dropped source (unique storage rc==1; Guards 4 & 5 stride-0 reject reuse!)
  let bu = unique_broadcast_only()
  bench_reset_stats()
  let bu2 = tensor::neg(bu)
  bench_report_stats(l_bu)
  println(show(bu2))
}
"#;
    t.write("fbip.ker", src);

    let (out, raw) = run_parity(&t.0, "fbip.ker");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "tensor([-1.0, -0.0, -3.0, -0.0])");
    assert_eq!(lines[1], "tensor([10.0, 20.0, 30.0, 40.0])");
    assert_eq!(lines[2], "tensor([11.0, 22.0, 33.0, 44.0])");
    assert_eq!(lines[3], "tensor([5.0, 6.0, 7.0, 8.0])");
    assert_eq!(lines[4], "tensor([-5.0, -6.0, -7.0, -8.0])");
    assert_eq!(lines[5], "tensor([2.0, 4.0, 6.0])");
    assert_eq!(lines[6], "tensor([[-2.0, -4.0, -6.0], [-2.0, -4.0, -6.0]])");
    assert_eq!(lines[7], "tensor([[-10.0, -20.0, -30.0], [-10.0, -20.0, -30.0]])");

    let s_u1 = stats_for(&raw, "unique_unary");
    assert_eq!(s_u1["allocs"], 0, "unique_unary should allocate 0: {s_u1:?}");
    assert_eq!(s_u1["reuses"], 3, "unique_unary should reuse 3 times: {s_u1:?}");

    let s_u2 = stats_for(&raw, "unique_binary");
    assert_eq!(s_u2["allocs"], 0, "unique_binary should allocate 0: {s_u2:?}");
    assert_eq!(s_u2["reuses"], 1, "unique_binary should reuse once: {s_u2:?}");

    for label in ["aliased_neg", "bcast_shared", "bcast_unique_storage"] {
        let s = stats_for(&raw, label);
        assert_eq!(s["reuses"], 0, "{label} must NOT reuse in place: {s:?}");
        assert!(s["allocs"] > 0, "{label} must allocate a fresh copy: {s:?}");
    }
    assert_eq!(stats_for(&raw, "exit")["live_bytes"], 0);

    // Guard 1: `--no-reuse` disables reuse even on unique canonical tensors
    let nr = ker_in(&t.0, &["run", "--native-only", "--asan", "--stats", "--no-reuse", "fbip.ker"]);
    assert_clean_sanitizers("fbip --no-reuse", &text(&nr.stderr));
    assert_ok("fbip --no-reuse", &nr);
    let nr_raw = text(&nr.stdout);
    assert_eq!(program_output(&nr_raw), out);
    assert_eq!(stats_for(&nr_raw, "unique_unary")["reuses"], 0);
    assert_eq!(stats_for(&nr_raw, "unique_binary")["reuses"], 0);
    assert_eq!(stats_for(&nr_raw, "exit")["live_bytes"], 0);
}

// ============================================================================
// Strict `-0.0` & Law Zero Gate: `sum(for i => x[i])` and `tensor::sum_strict`
// preserve `-0.0` via `float::same_bits` on both backends, left-to-right order
// is preserved, and Law Zero tensor `==`/`cmp` (`-0.0 == 0.0`, `NaN == NaN`,
// `NaN` sorts last) agrees on both backends.
// ============================================================================

#[test]
fn strict_neg_zero_and_law_zero_tensor_gate() {
    let t = TempDir::new("law_zero");
    let src = r#"fn main() ! Console {
  // 1. Strict -0.0 preservation via float::same_bits
  let neg2: Tensor[F64, Fin[2]] = tensor::from_array([-0.0, -0.0])
  let mixed: Tensor[F64, Fin[2]] = tensor::from_array([-0.0, 0.0])
  let empty: Tensor[F64, Fin[0]] = tensor::zeros()
  println(show(float::same_bits(sum(for i => neg2[i]), -0.0)))
  println(show(float::same_bits(tensor::sum_strict(neg2), -0.0)))
  println(show(float::same_bits(sum(for i => mixed[i]), 0.0)))
  println(show(float::same_bits(sum(for i => empty[i]), 0.0)))
  println(show(float::same_bits(tensor::sum_strict(empty), 0.0)))

  // 2. Strict left-to-right order: (1e16 + 1.0) + -1e16 == 0.0
  let cancel: Tensor[F64, Fin[3]] = tensor::from_array([10000000000000000.0, 1.0, -10000000000000000.0])
  println(show(sum(for i => cancel[i])))
  println(show(tensor::sum_strict(cancel)))

  // 3. Law Zero tensor == and cmp (-0.0 == 0.0, NaN == NaN, NaN sorts last)
  let z: Tensor[F64, Fin[1]] = tensor::zeros()
  let o: Tensor[F64, Fin[1]] = tensor::ones()
  let inf_t = o / z
  let nan1 = inf_t - inf_t
  let nan2 = tensor::neg(nan1)
  let a: Tensor[F64, Fin[3]] = tensor::from_array([-0.0, 2.0, nan1[0]])
  let b: Tensor[F64, Fin[3]] = tensor::from_array([0.0, 2.0, nan2[0]])
  let c: Tensor[F64, Fin[3]] = tensor::from_array([0.0, 2.0, 999999.0])
  println(show(a == b))
  println(show(cmp(a, b)))
  println(show(cmp(c, a)))
  println(show(c < a))
  println(show(a > c))

  // 4. Tensors as Dict keys under Law Zero
  let d = dict::insert(dict::empty(), a, 42)
  println(show(dict::get(d, b)))
}
"#;
    t.write("law_zero.ker", src);
    let (out, _) = run_parity(&t.0, "law_zero.ker");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "true");
    assert_eq!(lines[1], "true");
    assert_eq!(lines[2], "true");
    assert_eq!(lines[3], "true");
    assert_eq!(lines[4], "true");
    assert_eq!(lines[5], "0.0");
    assert_eq!(lines[6], "0.0");
    assert_eq!(lines[7], "true");
    assert_eq!(lines[8], "Equal");
    assert_eq!(lines[9], "Less");
    assert_eq!(lines[10], "true");
    assert_eq!(lines[11], "true");
    assert_eq!(lines[12], "Some(42)");
}

// ============================================================================
// `@exact`, `@kernel` & StableHLO CLI Gate
// ============================================================================

#[test]
fn exact_kernel_and_stablehlo_cli_gate() {
    let t = TempDir::new("exact_kernel_shlo");

    // 1. @exact rejects fast contractions: @, reduce_sum, conv2d, and transitive calls
    assert_check_error(
        &t.0,
        "exact_matmul",
        r#"@exact
total fn bad(a: Tensor[F64, (Fin[2], Fin[2])], b: Tensor[F64, (Fin[2], Fin[2])]) -> Tensor[F64, (Fin[2], Fin[2])] {
  a @ b
}
"#,
        "E_EXACT_FAST_OP",
    );
    assert_check_error(
        &t.0,
        "exact_reduce_sum",
        r#"@exact
total fn bad(x: Tensor[F64, Fin[3]]) -> Float {
  tensor::reduce_sum(x)
}
"#,
        "E_EXACT_FAST_OP",
    );
    assert_check_error(
        &t.0,
        "exact_reduce_sum_for",
        r#"@exact
total fn bad(x: Tensor[F64, Fin[3]]) -> Float {
  reduce_sum(for i => x[i])
}
"#,
        "E_EXACT_FAST_OP",
    );
    assert_check_error(
        &t.0,
        "exact_conv2d",
        r#"@exact
total fn bad(
  img: Tensor[F64, (Fin[1], Fin[1], Fin[3], Fin[3])],
  k: Tensor[F64, (Fin[1], Fin[1], Fin[2], Fin[2])],
) -> Tensor[F64, (Fin[1], Fin[1], Fin[2], Fin[2])] {
  tensor::conv2d(img, k)
}
"#,
        "E_EXACT_FAST_OP",
    );
    assert_check_error(
        &t.0,
        "exact_transitive",
        r#"total fn helper(a: Tensor[F64, (Fin[2], Fin[2])], b: Tensor[F64, (Fin[2], Fin[2])]) -> Tensor[F64, (Fin[2], Fin[2])] {
  a @ b
}

@exact
total fn bad(a: Tensor[F64, (Fin[2], Fin[2])], b: Tensor[F64, (Fin[2], Fin[2])]) -> Tensor[F64, (Fin[2], Fin[2])] {
  helper(a, b)
}
"#,
        "E_EXACT_FAST_OP",
    );

    // 2. @kernel rejects strict sum (directly and transitively), non-total fn, and effectful fn
    assert_check_error(
        &t.0,
        "kernel_strict_sum_for",
        r#"@kernel
total fn bad(x: Tensor[F64, Fin[3]]) -> Float {
  sum(for i => x[i])
}
"#,
        "E_KERNEL_STRICT_SUM",
    );
    assert_check_error(
        &t.0,
        "kernel_sum_strict",
        r#"@kernel
total fn bad(x: Tensor[F64, Fin[3]]) -> Float {
  tensor::sum_strict(x)
}
"#,
        "E_KERNEL_STRICT_SUM",
    );
    assert_check_error(
        &t.0,
        "kernel_non_total",
        r#"@kernel
fn bad(x: Tensor[F64, Fin[3]]) -> Float {
  tensor::reduce_sum(x)
}
"#,
        "E_KERNEL_NOT_PURE",
    );
    assert_check_error(
        &t.0,
        "kernel_effectful",
        r#"@kernel
total fn bad(x: Tensor[F64, Fin[3]]) -> Float ! Console {
  println(show(x))
  tensor::reduce_sum(x)
}
"#,
        "E_KERNEL_NOT_PURE",
    );

    // 3. StableHLO export on MLP (+ ad::grad), CNN, and Transformer (with gather guard!)
    let models_src = r#"total fn mlp_obj(p: (Tensor[F64, (Fin[3], Fin[4])], Tensor[F64, Fin[4]])) -> Float {
  let (w, b) = p
  let x: Tensor[F64, (Fin[2], Fin[3])] = tensor::from_array([0.5, -1.0, 0.25, 1.5, 0.0, -0.5])
  let bb: Tensor[F64, (Fin[2], Fin[4])] = tensor::broadcast(b)
  let h = tensor::relu(x @ w + bb)
  tensor::reduce_sum(h * h)
}

@kernel
total fn mlp_grad(
  p: (Tensor[F64, (Fin[3], Fin[4])], Tensor[F64, Fin[4]]),
) -> (Tensor[F64, (Fin[3], Fin[4])], Tensor[F64, Fin[4]]) {
  ad::grad(mlp_obj)(p)
}

@kernel
total fn cnn_forward(
  img: Tensor[F64, (Fin[1], Fin[1], Fin[4], Fin[4])],
  k: Tensor[F64, (Fin[2], Fin[1], Fin[2], Fin[2])],
  b: Tensor[F64, (Fin[1], Fin[2], Fin[1], Fin[1])],
) -> Tensor[F64, (Fin[1], Fin[2], Fin[3], Fin[3])] {
  let y: Tensor[F64, (Fin[1], Fin[2], Fin[3], Fin[3])] = tensor::conv2d(img, k)
  let bb: Tensor[F64, (Fin[1], Fin[2], Fin[3], Fin[3])] = tensor::broadcast(b)
  tensor::relu(y + bb)
}

@kernel
total fn transformer_block(
  emb: Tensor[F64, (Fin[4], Fin[2])],
  ids: Tensor[Int, Fin[3]],
  wq: Tensor[F64, (Fin[2], Fin[2])],
  gamma: Tensor[F64, Fin[2]],
  beta: Tensor[F64, Fin[2]],
) -> Tensor[F64, (Fin[3], Fin[2])] {
  let x = tensor::gather(emb, ids)
  let q: Tensor[F64, (Fin[1], Fin[3], Fin[2])] = tensor::reshape(x @ wq)
  let k: Tensor[F64, (Fin[1], Fin[2], Fin[3])] = tensor::reshape(tensor::transpose(x))
  let v: Tensor[F64, (Fin[1], Fin[3], Fin[2])] = tensor::reshape(x)
  let scores = tensor::bmm(q, k)
  let mask: Tensor[Bool, (Fin[1], Fin[3], Fin[3])] = tensor::from_array([
    true, false, false,
    true, true, false,
    true, true, true
  ])
  let neg_big: Tensor[F64, (Fin[1], Fin[3], Fin[3])] = tensor::full(-1000000000.0)
  let probs = tensor::softmax(tensor::select(mask, scores, neg_big))
  let ctx: Tensor[F64, (Fin[3], Fin[2])] = tensor::reshape(tensor::bmm(probs, v))
  tensor::layernorm(ctx, gamma, beta, 1e-5)
}

fn main() ! Console {
  println("ok")
}
"#;
    t.write("models.ker", models_src);

    // Emit MLIR to file and validate every split module with validate_stablehlo_mlir
    let mlir_path = t.path("models.mlir");
    let emit = ker_in(&t.0, &["build", "--emit-stablehlo", "-o", mlir_path.to_str().unwrap(), "models.ker"]);
    assert_ok("ker build --emit-stablehlo -o models.mlir", &emit);
    let mlir_text = std::fs::read_to_string(&mlir_path).unwrap();
    let modules: Vec<&str> = mlir_text.split("// -----\n").collect();
    assert_eq!(modules.len(), 3, "expected 3 StableHLO modules:\n{mlir_text}");

    let v_mlp = validate_stablehlo_mlir(modules[0]).unwrap_or_else(|es| panic!("mlp invalid: {es:?}\n{}", modules[0]));
    assert_eq!(v_mlp.module_name, "mlp_grad");
    assert_eq!(v_mlp.func_name, "main");
    assert_eq!(v_mlp.result_types, vec!["tensor<3x4xf64>", "tensor<4xf64>"]);

    let v_cnn = validate_stablehlo_mlir(modules[1]).unwrap_or_else(|es| panic!("cnn invalid: {es:?}\n{}", modules[1]));
    assert_eq!(v_cnn.module_name, "cnn_forward");
    assert_eq!(v_cnn.result_types, vec!["tensor<1x2x3x3xf64>"]);
    assert!(v_cnn.op_counts.get("stablehlo.convolution").copied().unwrap_or(0) >= 1, "{:?}", v_cnn.op_counts);

    let v_tr = validate_stablehlo_mlir(modules[2]).unwrap_or_else(|es| panic!("transformer invalid: {es:?}\n{}", modules[2]));
    assert_eq!(v_tr.module_name, "transformer_block");
    assert!(v_tr.gathers >= 1 && v_tr.guarded_gathers == v_tr.gathers, "gather guard missing: {v_tr:?}");
    assert_eq!(
        v_tr.result_types,
        vec!["tensor<3x2xf64>", "tensor<i1>"],
        "transformer with gather must emit trailing tensor<i1> validity guard: {v_tr:?}"
    );

    // Protocol 2 JSON output
    let emit_json = ker_in(&t.0, &["build", "--emit-stablehlo", "--json", "models.ker"]);
    assert_ok("ker build --emit-stablehlo --json", &emit_json);
    let j = Json::parse(&text(&emit_json.stdout)).unwrap();
    assert_eq!(j.get("protocol").and_then(|v| v.as_i64()), Some(2));
    assert_eq!(j.get("ok").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(j.get("kernel_count").and_then(|v| v.as_i64()), Some(3));
    let ks = j.get("kernels").and_then(|v| v.as_array()).unwrap();
    assert_eq!(ks.len(), 3);
    for k in ks {
        assert_eq!(k.get("validated").and_then(|v| v.as_bool()), Some(true));
        let mlir = k.get("mlir").and_then(|v| v.as_str()).unwrap();
        validate_stablehlo_mlir(mlir).unwrap_or_else(|es| panic!("JSON mlir invalid: {es:?}\n{mlir}"));
    }
}

// ============================================================================
// `ker.toml` `[numerical]` & `ker audit` Gate:
// - `[numerical]\nbackend = "accelerate"` vs `"reference"` produces distinct
//   `ker hash` (text and `--json`).
// - Builds and runs cleanly on macOS with Accelerate (`live_bytes == 0`).
// - `ker audit` (text + `--json`) reports numerical backend, fast contractions,
//   `@exact` functions, and `@kernel` functions.
// ============================================================================

#[test]
fn numerical_manifest_hash_accelerate_and_audit_gate() {
    let t = TempDir::new("numerical_pkg");

    let pkg_src = r#"@exact
total fn exact_dot(a: Tensor[F64, Fin[3]], b: Tensor[F64, Fin[3]]) -> Float {
  sum(for i => a[i] * b[i])
}

@kernel
total fn fast_mm(
  a: Tensor[F64, (Fin[2], Fin[3])],
  b: Tensor[F64, (Fin[3], Fin[2])],
) -> Tensor[F64, (Fin[2], Fin[2])] {
  a @ b
}

fn main() ! Console {
  let a: Tensor[F64, (Fin[2], Fin[3])] = tensor::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
  let b: Tensor[F64, (Fin[3], Fin[2])] = tensor::from_array([7.0, 8.0, 9.0, 10.0, 11.0, 12.0])
  println(show(fast_mm(a, b)))
  let v: Tensor[F64, Fin[3]] = tensor::from_array([1.0, 2.0, 3.0])
  println(show(exact_dot(v, v)))
}
"#;

    let mut sem_hashes = BTreeMap::new();
    let mut abi_hashes = BTreeMap::new();
    let mut text_hashes = BTreeMap::new();

    for backend in ["reference", "accelerate"] {
        let dir_name = format!("pkg_{backend}");
        t.write(
            &format!("{dir_name}/ker.toml"),
            &format!(
                "[package]\nname = \"num_demo\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[numerical]\nbackend = \"{backend}\"\n"
            ),
        );
        t.write(&format!("{dir_name}/src/main.ker"), pkg_src);
        let pkg = t.path(&dir_name);

        // 1. `ker hash` (text and JSON)
        let ht = ker_in(&pkg, &["hash", "."]);
        assert_ok(&format!("ker hash {backend}"), &ht);
        text_hashes.insert(backend, text(&ht.stdout));

        let hj = ker_in(&pkg, &["hash", "--json", "."]);
        assert_ok(&format!("ker hash --json {backend}"), &hj);
        let hdoc = Json::parse(&text(&hj.stdout)).unwrap();
        let hashes = hdoc.get("hashes").unwrap();
        sem_hashes.insert(backend, hashes.get("semantic_dep_hash").and_then(|v| v.as_str()).unwrap().to_string());
        abi_hashes.insert(backend, hashes.get("abi_iface_hash").and_then(|v| v.as_str()).unwrap().to_string());

        // 2. `ker run` on both backends (with ASan + stats + live_bytes == 0)
        let (out, _) = run_parity(&pkg, ".");
        assert_eq!(out, "tensor([[58.0, 64.0], [139.0, 154.0]])\n14.0\n");

        // 3. `ker audit` (text + JSON)
        let aud = ker_in(&pkg, &["audit", "."]);
        assert_ok(&format!("ker audit {backend}"), &aud);
        let aud_text = text(&aud.stdout);
        assert!(aud_text.contains(&format!("numerical backend: {backend}")), "{aud_text}");
        assert!(aud_text.contains("fast_mm") && aud_text.contains("@ (tensor::matmul)"), "{aud_text}");
        assert!(!aud_text.contains("@`"), "stray backtick in audit output:\n{aud_text}");
        assert!(aud_text.contains("@exact: exact_dot"), "{aud_text}");
        assert!(aud_text.contains("@kernel: fast_mm"), "{aud_text}");

        let audj = ker_in(&pkg, &["audit", "--json", "."]);
        assert_ok(&format!("ker audit --json {backend}"), &audj);
        let aj = Json::parse(&text(&audj.stdout)).unwrap();
        let num = aj.get("numerical").expect("audit JSON missing numerical");
        assert_eq!(num.get("backend").and_then(|v| v.as_str()), Some(backend));
        let fast = num.get("fast_contractions").and_then(|v| v.as_array()).unwrap();
        assert_eq!(fast.len(), 1, "{}", num.to_pretty());
        assert_eq!(fast[0].get("function").and_then(|v| v.as_str()), Some("fast_mm"));
        assert_eq!(fast[0].get("op").and_then(|v| v.as_str()), Some("@ (tensor::matmul)"));
        let exact = num.get("exact").and_then(|v| v.as_array()).unwrap();
        assert_eq!(exact.len(), 1);
        assert_eq!(exact[0].as_str(), Some("exact_dot"));
        let kernels = num.get("kernels").and_then(|v| v.as_array()).unwrap();
        assert_eq!(kernels.len(), 1);
        assert_eq!(kernels[0].as_str(), Some("fast_mm"));

        // 4. `ker build --emit-stablehlo` also works in package mode
        let shlo = ker_in(&pkg, &["build", "--emit-stablehlo", "--json", "."]);
        assert_ok(&format!("ker build --emit-stablehlo package {backend}"), &shlo);
        let sj = Json::parse(&text(&shlo.stdout)).unwrap();
        assert_eq!(sj.get("kernel_count").and_then(|v| v.as_i64()), Some(1));
    }

    // Distinct `ker hash` between "reference" and "accelerate"
    assert_ne!(text_hashes["reference"], text_hashes["accelerate"], "ker hash text must differ between numerical backends");
    assert_ne!(sem_hashes["reference"], sem_hashes["accelerate"], "semantic_dep_hash must differ between numerical backends");
    assert_eq!(abi_hashes["reference"], abi_hashes["accelerate"], "abi_iface_hash stays equal across numerical backends");

    // On macOS, verify the built Accelerate package binary links Accelerate.framework and runs cleanly
    if cfg!(target_os = "macos") {
        let acc_pkg = t.path("pkg_accelerate");
        let bin = acc_pkg.join("target/bin/num_demo");
        let b = ker_in(&acc_pkg, &["build", "."]);
        assert_ok("ker build pkg_accelerate", &b);
        let run = Command::new(&bin).output().unwrap();
        assert_ok("run Accelerate binary", &run);
        assert_eq!(text(&run.stdout), "tensor([[58.0, 64.0], [139.0, 154.0]])\n14.0\n");
        let otool = Command::new("otool").args(["-L", bin.to_str().unwrap()]).output().unwrap();
        assert_ok("otool -L Accelerate binary", &otool);
        let libs = text(&otool.stdout);
        assert!(libs.contains("Accelerate"), "Accelerate package binary did not link Accelerate framework:\n{libs}");
    }

    // Invalid `[numerical].backend` rejected with E_MANIFEST_NUMERICAL
    t.write(
        "pkg_bad/ker.toml",
        "[package]\nname = \"bad_num\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[numerical]\nbackend = \"cuda_magic\"\n",
    );
    t.write("pkg_bad/src/main.ker", "fn main() ! Console { println(\"hi\") }\n");
    let bad = ker_in(&t.path("pkg_bad"), &["check", "--json", "."]);
    assert_ne!(code(&bad), 0);
    let combined = format!("{}\n{}", text(&bad.stdout), text(&bad.stderr));
    assert!(combined.contains("E_MANIFEST_NUMERICAL"), "{combined}");
}

#[test]
fn derive_ix_generic_enum_parity() {
    let t = TempDir::new("derive_ix_generic");
    let src = r#"type Axis[a] = X | Y | Z derive(Ix)
type Boxed[a] = A | B derive(Ix)
type Side[a, b] = L | R derive(Ix)

fn pick_y(tag: a) -> Float {
  let t: Tensor[Float, Axis[a]] = [i => match i { X => 1.0, Y => 2.0, Z => 3.0 }]
  t[Y]
}

total fn loss(w: Tensor[F64, Axis[Int]]) -> Float {
  sum(for i => w[i] * w[i])
}

fn main() ! Console {
  let t: Tensor[Float, Axis[Int]] = [i => match i { X => 1.0, Y => 2.0, Z => 3.0 }]
  let ts: Tensor[Float, Axis[String]] = [i => match i { X => 10.0, Y => 20.0, Z => 30.0 }]
  let x0: Option[Boxed[Int]] = ix::from_int(0)
  let x1: Option[Boxed[Int]] = ix::from_int(1)
  let x2: Option[Boxed[Int]] = ix::from_int(2)
  let m: Tensor[Int, (Axis[Int], Side[String, Bool])] = [i, j => ix::ordinal(i) * 10 + ix::ordinal(j)]
  let p0: Option[(Axis[Int], Side[String, Bool])] = ix::from_int(3)
  let p_oob: Option[(Axis[Int], Side[String, Bool])] = ix::from_int(6)
  let y_ax: Axis[Int] = Y
  let r_sd: Side[String, Bool] = R
  let ord_p = ix::ordinal((y_ax, r_sd))
  let g = ad::grad(loss)(t)
  let pi = pick_y(1)
  let ps = pick_y("s")
  println("{show(t[Y])} {show(ts[Z])} {show(sum(for i => t[i]))}")
  println("{show(x0)} {show(x1)} {show(x2)}")
  println("{show(m[Y, R])} {show(p0)} {show(p_oob)} {ord_p}")
  println("{show(pi)} {show(ps)}")
  println("{show(g)}")
}
"#;
    t.write("generic_ix.ker", src);
    let (out, _) = run_parity(&t.0, "generic_ix.ker");
    assert_eq!(
        out,
        "2.0 30.0 6.0\nSome(A) Some(B) None\n11 Some((Y, R)) None 3\n2.0 2.0\ntensor([2.0, 4.0, 6.0])\n"
    );
}
