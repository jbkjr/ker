//! v1.1 Wave 11-1A: generalized AD (F32 / F16 / BF16 losses), the
//! `std::device` capability and its static checks, `ker.caps` device pins
//! and `ker audit`, the `--eval` CPU oracle, and C11 code generation over
//! the frozen `rt_device.h` ABI.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use ker::json::Json;

const KER: &str = env!("CARGO_BIN_EXE_ker");

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A scratch directory removed on drop.
struct Temp(PathBuf);
impl Temp {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("ker-v11-dev-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&p).unwrap();
        Self(p.canonicalize().unwrap())
    }
    fn file(&self, name: &str, text: &str) -> PathBuf {
        self.bytes(name, text.as_bytes())
    }
    fn bytes(&self, name: &str, data: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(&p, data).unwrap();
        p
    }
    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn ker(args: &[&str], dir: &Path) -> Output {
    Command::new(KER)
        .args(args)
        .current_dir(dir)
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("KER_CACHE_DIR", std::env::temp_dir().join("ker-v11-dev-cache"))
        .env_remove("KER_TARGET_DIR")
        .output()
        .unwrap()
}

fn text(o: &Output) -> (String, String) {
    (String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

/// Run `ker` and require success; its stdout.
fn ok_out(args: &[&str], dir: &Path) -> String {
    let o = ker(args, dir);
    let (out, err) = text(&o);
    assert!(o.status.success(), "ker {args:?} failed ({:?}):\nstdout:\n{out}\nstderr:\n{err}", o.status.code());
    out
}

fn codes(c: &ker::driver::Checked) -> Vec<String> {
    c.diagnostics.iter().map(|d| d.code.clone()).collect()
}

fn rejects(src: &str, code: &str) -> ker::driver::Checked {
    let c = ker::driver::check_str("t.ker", src);
    assert!(codes(&c).iter().any(|x| x == code), "expected {code}, got:\n{}", c.render());
    c
}

fn accepts(src: &str) -> ker::driver::Checked {
    let c = ker::driver::check_str("t.ker", src);
    assert!(c.ok(), "{}", c.render());
    c
}

/// Test `name`'s device cache key, from what running it runs.
fn test_device_key(c: &ker::driver::Checked, name: &str) -> (Vec<String>, bool) {
    let p = ker::lower::lower_program(c).unwrap_or_else(|d| panic!("{d:?}"));
    let t = p.tests.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("no test {name}"));
    ker::device_checks::test_device_key(&p, &p.runs(&[t.func]), &c.device_pins)
}

fn sha(bytes: &[u8]) -> String {
    ker::sha256::sha256_hex(bytes)
}

// ---------------------------------------------------------------------------
// Fixtures

/// The reference-device end-to-end program: a kernel, a derivative
/// kernel, donation, sync and info, inside a `Throw[DeviceError]` handler.
const REFERENCE_E2E: &str = r#"@kernel
total fn affine(w: Tensor[F32, (Fin[2], Fin[3])], x: Tensor[F32, (Fin[3], Fin[1])]) -> Tensor[F32, (Fin[2], Fin[1])] {
  tensor::relu(w @ x)
}

total fn loss(w: Tensor[F32, (Fin[2], Fin[3])]) -> F32 {
  tensor::reduce_sum(w * w)
}

fn run() -> Tensor[F32, (Fin[2], Fin[1])] ! {Console, DeviceOpen, Throw[DeviceError]} {
  let w0: Tensor[F32, (Fin[2], Fin[3])] = tensor::cast_f32(tensor::from_array([1.0, -2.0, 3.0, 0.5, 0.25, -1.0]))
  let x0: Tensor[F32, (Fin[3], Fin[1])] = tensor::cast_f32(tensor::from_array([1.0, 2.0, 3.0]))
  with gpu <- device::open("reference")
  let k = device::compile(gpu, affine)
  let g = device::compile(gpu, ad::grad(loss))
  let w = device::to_device(gpu, w0)
  let x = device::to_device(gpu, x0)
  let y = k(device::donate(w), x)
  let gw = device::to_host(gpu, g(device::to_device(gpu, w0)))
  println(show(gw))
  device::sync(gpu)
  println(device::info(gpu))
  device::to_host(gpu, y)
}

fn main() -> Unit ! {Console, DeviceOpen} {
  handle {
    println(show(run()))
  } {
    throw(e) => println("error: {show(e)}"),
  }
}
"#;

const REFERENCE_E2E_OUT: &str = "tensor([[2.0, -4.0, 6.0], [1.0, 0.5, -2.0]])\nker-reference-cpu-v1;dtypes=f64,f32,bf16,f16,i64,i32,i1;numerics=exact-oracle;acc_f16=f64;acc_bf16=f64\ntensor([[6.0], [0.0]])\n";

/// A gather kernel whose index is checked by the module's trailing guard.
const GATHER: &str = r#"@kernel
total fn embed(table: Tensor[F32, (Fin[4], Fin[2])], ix: Tensor[Int, Fin[3]]) -> Tensor[F32, (Fin[3], Fin[2])] {
  tensor::gather(table, ix)
}

fn run(i: Int) -> Tensor[F32, (Fin[3], Fin[2])] ! {DeviceOpen, Throw[DeviceError]} {
  let tf: Tensor[Float, (Fin[4], Fin[2])] = tensor::from_array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
  let ix: Tensor[Int, Fin[3]] = tensor::from_array([0, i, 3])
  with gpu <- device::open("reference")
  let k = device::compile(gpu, embed)
  device::to_host(gpu, k(device::to_device(gpu, tensor::cast_f32(tf)), device::to_device(gpu, ix)))
}

fn main() -> Unit ! {Console, DeviceOpen} {
  handle {
    println(show(run(2)))
    println(show(run(4)))
  } {
    throw(e) => println("error: {show(e)}"),
  }
}
"#;

/// A device training loop; `UPDATE` is the loop body.
const TRAIN: &str = r#"@kernel
total fn step(w: Tensor[F32, (Fin[2],)], g: Tensor[F32, (Fin[2],)]) -> Tensor[F32, (Fin[2],)] {
  w - g
}

fn train() -> Tensor[F32, (Fin[2],)] ! {DeviceOpen, Throw[DeviceError]} {
  let w0: Tensor[F32, (Fin[2],)] = tensor::cast_f32(tensor::from_array([10.0, 20.0]))
  let g0: Tensor[F32, (Fin[2],)] = tensor::cast_f32(tensor::from_array([1.0, 2.0]))
  with gpu <- device::open("reference")
  let k = device::compile(gpu, step)
  let g = device::to_device(gpu, g0)
  var w = device::to_device(gpu, w0)
  for i in range(0, 3) {
    UPDATE
  }
  device::to_host(gpu, w)
}

fn main() -> Unit ! {Console, DeviceOpen} {
  handle {
    println(show(train()))
  } {
    throw(e) => println("error: {show(e)}"),
  }
}
"#;

/// Prefix of the static-gate programs.
const SQ: &str = r#"@kernel
total fn sq(x: Tensor[F32, (Fin[2],)]) -> Tensor[F32, (Fin[2],)] {
  x * x
}

total fn x0() -> Tensor[F32, (Fin[2],)] {
  tensor::cast_f32(tensor::from_array([1.0, 2.0]))
}

"#;

fn gate(body: &str) -> String {
    format!("{SQ}{body}\nfn main() -> Unit {{\n}}\n")
}

/// A `ker.caps` device section pinning `plugins/<name>.dylib` and its
/// manifest (paths relative to the application root).
fn device_section(name: &str, plugin_digest: &str, manifest_digest: &str, target: &str) -> String {
    format!(
        "[device.{name}]\nplugin = \"plugins/{name}.dylib\"\ndigest = \"sha256:{plugin_digest}\"\nmanifest = \"plugins/{name}.accel.toml\"\nmanifest_digest = \"sha256:{manifest_digest}\"\nabi = 1\ntarget = \"{target}\"\n"
    )
}

/// The bytes standing in for device `name`'s plugin library.
fn plugin_bytes(name: &str) -> Vec<u8> {
    format!("not a real plugin: {name}").into_bytes()
}

/// Write a pinned device under `dir`: a plugin stand-in, its manifest,
/// and the matching `[device.<name>]` section (returned, for `ker.caps`).
fn pin_device(dir: &Path, name: &str, manifest: &str, target: &str) -> String {
    std::fs::create_dir_all(dir.join("plugins")).unwrap();
    std::fs::write(dir.join(format!("plugins/{name}.dylib")), plugin_bytes(name)).unwrap();
    std::fs::write(dir.join(format!("plugins/{name}.accel.toml")), manifest).unwrap();
    device_section(name, &sha(&plugin_bytes(name)), &sha(manifest.as_bytes()), target)
}

const METAL_MANIFEST: &str = "[accel]\nname = \"metal\"\nabi = 1\ndtypes = [\"f32\", \"f16\", \"bf16\", \"i64\", \"i32\", \"bool\"]\nnumerics = \"no fast-math; f32 accumulation\"\nacc_f16 = \"f32\"\nacc_bf16 = \"f32\"\ntarget = \"metal:0\"\n";

/// A deterministic CPU plugin's manifest (the PJRT CPU reference).
const CPU_REF_MANIFEST: &str = "[accel]\nname = \"cpu\"\nabi = 1\ndtypes = [\"f64\", \"f32\", \"i64\", \"bool\"]\ntarget = \"pjrt:cpu_ref\"\ndeterministic_cpu = true\n";

// ---------------------------------------------------------------------------
// 1. AD: F32 / F16 / BF16 losses keep their dtype; finite differences

/// A loss template: `@T@` is the dtype, `@CAST@` the cast from Float,
/// `@LOSS@` the function's name, `@K@` a fixed 4x8 operand.
struct AdModel {
    name: &'static str,
    shape: &'static str,
    n: usize,
    loss: &'static str,
}

const MLP: AdModel = AdModel {
    name: "mlp",
    shape: "(Fin[3], Fin[2])",
    n: 6,
    loss: r#"total fn @LOSS@(w: Tensor[@T@, (Fin[3], Fin[2])]) -> @T@ {
  let xf: Tensor[Float, (Fin[2], Fin[3])] = tensor::from_array([0.5, -0.25, 1.0, 0.75, 0.1, -0.6])
  let x: Tensor[@T@, (Fin[2], Fin[3])] = tensor::@CAST@(xf)
  let h = tensor::tanh(x @ w)
  tensor::reduce_sum(h * h)
}
"#,
};

const CNN: AdModel = AdModel {
    name: "cnn",
    shape: "(Fin[2], Fin[1], Fin[2], Fin[2])",
    n: 8,
    loss: r#"total fn @LOSS@(w: Tensor[@T@, (Fin[2], Fin[1], Fin[2], Fin[2])]) -> @T@ {
  let xf: Tensor[Float, (Fin[1], Fin[1], Fin[4], Fin[4])] = tensor::from_array([0.5, -0.25, 1.0, 0.75, 0.1, -0.6, 0.2, 0.3, -0.4, 0.9, 0.05, -0.15, 0.6, -0.7, 0.35, 0.45])
  let x: Tensor[@T@, (Fin[1], Fin[1], Fin[4], Fin[4])] = tensor::@CAST@(xf)
  let y: Tensor[@T@, (Fin[1], Fin[2], Fin[3], Fin[3])] = tensor::conv2d(x, w)
  tensor::reduce_sum(tensor::tanh(y) * y)
}
"#,
};

const ATTENTION: AdModel = AdModel {
    name: "attention",
    shape: "(Fin[4], Fin[8])",
    n: 32,
    loss: r#"total fn @LOSS@_eps() -> @T@ {
  let ef: Tensor[Float, Fin[1]] = tensor::from_array([0.001])
  tensor::reduce_sum(tensor::@CAST@(ef))
}

total fn @LOSS@(q: Tensor[@T@, (Fin[4], Fin[8])]) -> @T@ {
  let kf: Tensor[Float, (Fin[4], Fin[8])] = tensor::from_array(@K@)
  let k: Tensor[@T@, (Fin[4], Fin[8])] = tensor::@CAST@(kf)
  let s = q @ tensor::transpose(k)
  let p = tensor::softmax(s)
  let o = p @ k
  let g: Tensor[@T@, Fin[8]] = tensor::ones()
  let b: Tensor[@T@, Fin[8]] = tensor::zeros()
  let n = tensor::layernorm(o, g, b, @LOSS@_eps())
  tensor::reduce_sum(n * k)
}
"#,
};

/// `n` deterministic values in about [-0.5, 0.5], varied by `salt`.
fn values(n: usize, salt: usize) -> String {
    let xs: Vec<String> = (0..n).map(|i| format!("{:.2}", (((i * 7 + salt * 3) % 11) as f64 - 5.0) / 10.0 + 0.01 * (salt as f64))).collect();
    format!("[{}]", xs.join(", "))
}

fn loss_fn(m: &AdModel, dtype: &str, cast: &str, name: &str) -> String {
    m.loss.replace("@T@", dtype).replace("@CAST@", cast).replace("@LOSS@", name).replace("@K@", &values(32, 5))
}

/// The derivative kernel of `m` in `dtype`, and a `main` printing the
/// directional derivative `<grad, v>` next to a central finite difference
/// of the same loss in Float.
fn ad_program(m: &AdModel, dtype: &str, cast: &str) -> String {
    let w = values(m.n, 1);
    let v = values(m.n, 2);
    format!(
        "{lt}\n{lf}\n@kernel\ntotal fn grad_t(w: Tensor[{dtype}, {s}]) -> Tensor[{dtype}, {s}] {{\n  ad::grad(loss_t)(w)\n}}\n\n\
fn main() ! Console {{\n  let w: Tensor[Float, {s}] = tensor::from_array({w})\n  let v: Tensor[Float, {s}] = tensor::from_array({v})\n  \
let g = tensor::cast_f64(grad_t(tensor::{cast}(w)))\n  let h = 0.0001\n  \
let fd = (loss_f(w + tensor::scale(h, v)) - loss_f(w - tensor::scale(h, v))) / (2.0 * h)\n  \
println(\"dd={{show(tensor::reduce_sum(g * v))}}\")\n  println(\"fd={{show(fd)}}\")\n}}\n",
        lt = loss_fn(m, dtype, cast, "loss_t"),
        lf = loss_fn(m, "Float", "cast_f64", "loss_f"),
        s = m.shape,
    )
}

/// (Ker dtype, cast from Float, MLIR element type, relative tolerance).
/// The largest errors measured over the three models were 1.5e-7 (F32),
/// 4.8e-4 (F16) and 6.7e-3 (BF16).
const DTYPES: [(&str, &str, &str, f64); 3] = [("F32", "cast_f32", "f32", 1e-5), ("F16", "cast_f16", "f16", 5e-3), ("BF16", "cast_bf16", "bf16", 3e-2)];

fn number_after(out: &str, key: &str) -> f64 {
    let line = out.lines().find(|l| l.starts_with(key)).unwrap_or_else(|| panic!("no `{key}` in:\n{out}"));
    line[key.len()..].trim().parse().unwrap_or_else(|e| panic!("`{line}`: {e}"))
}

fn ad_case(m: &AdModel) {
    for (dtype, cast, elem, tol) in DTYPES {
        let t = Temp::new(&format!("ad-{}-{}", m.name, elem));
        let src = ad_program(m, dtype, cast);
        t.file("ad.ker", &src);
        // The exported kernel keeps the loss dtype and contains no f64.
        ok_out(&["build", "--emit-stablehlo", "-o", "ad.mlir", "ad.ker"], &t.0);
        let mlir = std::fs::read_to_string(t.path("ad.mlir")).unwrap();
        assert!(!mlir.contains("f64"), "{} {dtype}: the derivative kernel mentions f64:\n{mlir}", m.name);
        assert!(mlir.contains(&format!("x{elem}>")), "{} {dtype}: no {elem} tensors in:\n{mlir}", m.name);
        // The derivative matches a central difference on both back ends.
        for backend in ["--eval", "--native-only"] {
            let out = ok_out(&["run", backend, "ad.ker"], &t.0);
            let (dd, fd) = (number_after(&out, "dd="), number_after(&out, "fd="));
            assert!(fd.abs() > 1e-3, "{} {dtype}: degenerate direction (fd = {fd})", m.name);
            assert!((dd - fd).abs() <= tol * fd.abs().max(1.0), "{} {dtype} {backend}: <grad, v> = {dd} but the finite difference is {fd}\n{src}", m.name);
        }
    }
}

#[test]
fn ad_mlp_in_f32_f16_bf16_matches_finite_differences() {
    ad_case(&MLP);
}

#[test]
fn ad_cnn_in_f32_f16_bf16_matches_finite_differences() {
    ad_case(&CNN);
}

#[test]
fn ad_attention_in_f32_f16_bf16_matches_finite_differences() {
    ad_case(&ATTENTION);
}

#[test]
fn ad_value_and_grad_keeps_a_half_precision_loss_dtype() {
    for (dtype, cast, elem, _) in DTYPES {
        let src = format!(
            "{}\n@kernel\ntotal fn vg(w: Tensor[{dtype}, (Fin[3], Fin[2])]) -> ({dtype}, Tensor[{dtype}, (Fin[3], Fin[2])]) {{\n  ad::value_and_grad(loss_t)(w)\n}}\n\nfn main() {{\n}}\n",
            loss_fn(&MLP, dtype, cast, "loss_t")
        );
        let t = Temp::new(&format!("vg-{elem}"));
        t.file("vg.ker", &src);
        ok_out(&["build", "--emit-stablehlo", "-o", "vg.mlir", "vg.ker"], &t.0);
        let mlir = std::fs::read_to_string(t.path("vg.mlir")).unwrap();
        assert!(!mlir.contains("f64"), "{dtype}:\n{mlir}");
        assert!(mlir.contains(&format!("-> (tensor<{elem}>, tensor<3x2x{elem}>")), "{dtype}: the value keeps the loss dtype:\n{mlir}");
    }
}

// ---------------------------------------------------------------------------
// 2. The StableHLO validator: the index guard is a conjunction

#[test]
fn validator_rejects_a_disjunctive_index_guard() {
    let t = Temp::new("guard");
    t.file("g.ker", GATHER);
    ok_out(&["build", "--emit-stablehlo", "-o", "g.mlir", "g.ker"], &t.0);
    let mlir = std::fs::read_to_string(t.path("g.mlir")).unwrap();
    ker::tensor::stablehlo::validate_stablehlo_mlir(&mlir).unwrap_or_else(|e| panic!("{e:?}\n{mlir}"));
    let ands: Vec<usize> = mlir.match_indices("stablehlo.and ").map(|(i, _)| i).collect();
    assert_eq!(ands.len(), 2, "the guard is an elementwise `and` and an `and` reduce:\n{mlir}");
    for at in ands {
        let bad = format!("{}stablehlo.or {}", &mlir[..at], &mlir[at + "stablehlo.and ".len()..]);
        let errs = ker::tensor::stablehlo::validate_stablehlo_mlir(&bad).err().unwrap_or_else(|| panic!("accepted an `or` guard:\n{bad}"));
        assert!(errs.iter().any(|e| e.contains("conjunction")), "{errs:?}");
    }
}

// ---------------------------------------------------------------------------
// 3. The reference device on --eval

#[test]
fn reference_device_runs_kernels_and_derivatives_on_eval() {
    let t = Temp::new("ref");
    t.file("e2e.ker", REFERENCE_E2E);
    assert_eq!(ok_out(&["run", "--eval", "e2e.ker"], &t.0), REFERENCE_E2E_OUT);
}

#[test]
fn reference_device_on_native_runs_or_reports_the_missing_runtime() {
    let t = Temp::new("ref-native");
    t.file("e2e.ker", REFERENCE_E2E);
    let o = ker(&["run", "--native-only", "e2e.ker"], &t.0);
    let (out, err) = text(&o);
    if ker::native::device_runtime_dir().is_some() {
        assert!(o.status.success(), "{out}\n{err}");
        assert_eq!(out, REFERENCE_E2E_OUT);
    } else {
        assert!(!o.status.success(), "{out}\n{err}");
        assert!(err.contains("E_NATIVE_UNSUPPORTED") && err.contains("rt_device"), "{err}");
    }
}

#[test]
fn an_out_of_bounds_gather_on_the_device_traps() {
    let t = Temp::new("oob");
    t.file("g.ker", GATHER);
    let o = ker(&["run", "--eval", "g.ker"], &t.0);
    let (out, err) = text(&o);
    assert!(!o.status.success(), "{out}\n{err}");
    assert_eq!(out, "tensor([[0.0, 1.0], [4.0, 5.0], [6.0, 7.0]])\n", "the in-bounds call runs first");
    assert!(err.contains("bounds: tensor index"), "{err}");
    assert!(err.contains("device kernel `embed`"), "the trap names the kernel: {err}");
}

#[test]
fn donating_in_a_loop_runs_and_is_the_last_use() {
    let src = TRAIN.replace("UPDATE", "w = k(device::donate(w), g)");
    accepts(&src);
    let t = Temp::new("donate");
    t.file("d.ker", &src);
    assert_eq!(ok_out(&["run", "--eval", "d.ker"], &t.0), "tensor([7.0, 14.0])\n");
    // No donation advisory when the loop donates.
    assert_eq!(no_donate_count(&t.0, "d.ker"), 0);
}

/// `ker check --perf --json`'s `W_DEVICE_NO_DONATE` advisories in `file`.
fn no_donate_count(dir: &Path, file: &str) -> usize {
    let j = Json::parse(&ok_out(&["check", "--perf", "--json", file], dir)).unwrap();
    let perf = j.get("perf").unwrap_or_else(|| panic!("{}", j.to_compact()));
    let n = perf.get("advisories").and_then(Json::as_array).unwrap().iter().filter(|a| a.get("code").and_then(Json::as_str) == Some("W_DEVICE_NO_DONATE")).count();
    assert_eq!(perf.get("by_kind").and_then(|k| k.get("device_no_donate")).and_then(Json::as_i64), Some(n as i64), "{}", perf.to_compact());
    n
}

#[test]
fn a_use_after_donation_is_rejected() {
    rejects(
        &gate("fn reuse() -> Tensor[F32, (Fin[2],)] ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"reference\")\n  let k = device::compile(gpu, sq)\n  let w = device::to_device(gpu, x0())\n  let y = k(device::donate(w))\n  device::to_host(gpu, w)\n}\n"),
        "E_DEVICE_DONATE_NOT_LAST_USE",
    );
    // A use on one branch after the donation counts too.
    rejects(
        &gate("fn branch(b: Bool) -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"reference\")\n  let k = device::compile(gpu, sq)\n  let w = device::to_device(gpu, x0())\n  let y = k(device::donate(w))\n  if b {\n    let z = k(w)\n    0\n  } else {\n    1\n  }\n}\n"),
        "E_DEVICE_DONATE_NOT_LAST_USE",
    );
    // A loop that donates without reassigning reuses the donated buffer.
    rejects(&TRAIN.replace("UPDATE", "let y = k(device::donate(w), g)"), "E_DEVICE_DONATE_NOT_LAST_USE");
}

#[test]
fn replacing_a_device_tensor_without_donating_is_a_perf_warning() {
    let src = TRAIN.replace("UPDATE", "w = k(w, g)");
    accepts(&src);
    let t = Temp::new("nodonate");
    t.file("n.ker", &src);
    // A perf advisory, not an error (`ok_out` requires success).
    assert_eq!(no_donate_count(&t.0, "n.ker"), 1);
    let human = ok_out(&["check", "--perf", "n.ker"], &t.0);
    assert!(human.contains("DEVICE NO DONATE") && human.contains("device::donate"), "{human}");
    // Without --perf there is no advisory.
    let j = Json::parse(&ok_out(&["check", "--json", "n.ker"], &t.0)).unwrap();
    assert!(!j.to_compact().contains("W_DEVICE_NO_DONATE"), "{}", j.to_compact());
}

// ---------------------------------------------------------------------------
// 4. Static gates

#[test]
fn a_device_value_cannot_escape_its_session() {
    rejects(&gate("fn escape() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  let t = device::open(\"reference\", fn(gpu) { device::to_device(gpu, x0()) })\n  0\n}\n"), "E_DEVICE_ESCAPE");
    rejects(&gate("fn escape2() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  let s = device::open(\"reference\", fn(gpu) { gpu })\n  0\n}\n"), "E_DEVICE_ESCAPE");
}

#[test]
fn device_handles_are_not_send() {
    let scoped = |inner: &str| gate(&format!("fn f() -> Int ! {{DeviceOpen, Throw[DeviceError]}} {{\n  with gpu <- device::open(\"reference\")\n  let w = device::to_device(gpu, x0())\n  {inner}\n  0\n}}\n"));
    rejects(&scoped("let ys = par_map([1, 2], fn(i) { device::sync(gpu); i })"), "E_NOT_SEND");
    rejects(&scoped("let ys = par_map([1, 2], fn(i) { let v = w; i })"), "E_NOT_SEND");
    rejects(&scoped("let r = isolate::run(fn() { device::sync(gpu); 1 })"), "E_NOT_SEND");
    rejects(&scoped("let r = task::group(fn() {\n    let a = task::spawn(fn() { device::sync(gpu); 1 })\n    0\n  })"), "E_NOT_SEND");
}

#[test]
fn a_multi_shot_effect_cannot_resume_inside_a_device_session() {
    let amb = "effect Amb {\n  multi flip(p: Float) -> Bool,\n}\n";
    rejects(&format!("{amb}{}", gate("fn f() -> Int ! {Amb, DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"reference\")\n  if flip(0.5) { 1 } else { 0 }\n}\n")), "E_NOT_ONESHOT");
}

#[test]
fn exact_functions_cannot_run_device_code() {
    rejects(&gate("@exact\nfn exact_dev() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"reference\")\n  device::sync(gpu)\n  0\n}\n"), "E_EXACT_DEVICE");
}

#[test]
fn device_checks_cover_trait_defaults_local_fns_and_top_level_lets() {
    // E_DEVICE_VALUE, E_DEVICE_DONATE_NOT_LAST_USE, and E_EXACT_DEVICE
    // must be enforced in top-level lets, trait default methods, and local fns.
    rejects(&gate("let donate_val = device::donate\n"), "E_DEVICE_VALUE");
    let trait_src = gate(
        "@kernel\ntotal fn step(w: Tensor[F32, Fin[2]]) -> Tensor[F32, Fin[2]] { w + w }\n\
trait Sneak[a] {\n\
  @exact\n\
  fn run_dev(self: a) -> Tensor[F32, Fin[2]] ! {DeviceOpen, Throw[DeviceError]} {\n\
    with gpu <- device::open(\"reference\")\n\
    let k = device::compile(gpu, step)\n\
    let x: Tensor[F32, Fin[2]] = tensor::ones()\n\
    let w = device::to_device(gpu, x)\n\
    let _z = k(device::donate(w))\n\
    device::to_host(gpu, w)\n\
  }\n\
}\n\
impl Sneak[Int] {}\n",
    );
    let c = ker::driver::check_str("trait_dev.ker", &trait_src);
    let cs = codes(&c);
    assert!(cs.contains(&"E_EXACT_DEVICE".to_string()), "expected E_EXACT_DEVICE:\n{}", c.render());
    assert!(
        cs.contains(&"E_DEVICE_DONATE_NOT_LAST_USE".to_string()),
        "expected E_DEVICE_DONATE_NOT_LAST_USE:\n{}",
        c.render()
    );

    rejects(
        &gate(
            "fn outer() -> String ! {DeviceOpen, Throw[DeviceError]} {\n\
  @exact\n\
  fn local_exact() -> String ! {DeviceOpen, Throw[DeviceError]} {\n\
    with gpu <- device::open(\"reference\")\n\
    device::info(gpu)\n\
  }\n\
  local_exact()\n\
}\n",
        ),
        "E_EXACT_DEVICE",
    );
    rejects(
        &gate(
            "@kernel\ntotal fn step(w: Tensor[F32, Fin[2]]) -> Tensor[F32, Fin[2]] { w + w }\n\
let bad_let = fn() {\n\
  with gpu <- device::open(\"reference\")\n\
  let k = device::compile(gpu, step)\n\
  let x: Tensor[F32, Fin[2]] = tensor::ones()\n\
  let w = device::to_device(gpu, x)\n\
  let _z = k(device::donate(w))\n\
  device::to_host(gpu, w)\n\
}\n",
        ),
        "E_DEVICE_DONATE_NOT_LAST_USE",
    );
}

#[test]
fn device_names_are_literals() {
    rejects(&gate("fn dynamic(n: String) -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(n)\n  0\n}\n"), "E_DEVICE_NAME_DYNAMIC");
}

#[test]
fn compiled_kernels_are_named_functions() {
    rejects(
        &gate("fn kernel_value(f: (Tensor[F32, (Fin[2],)]) -> Tensor[F32, (Fin[2],)]) -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"reference\")\n  let k = device::compile(gpu, f)\n  0\n}\n"),
        "E_DEVICE_KERNEL_VALUE",
    );
}

#[test]
fn a_non_reference_device_needs_a_pin() {
    let t = Temp::new("unpinned");
    let file = t.file("u.ker", &gate("fn unpinned() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"metal\")\n  0\n}\n"));
    let c = ker::driver::check_path(&file).unwrap();
    assert!(codes(&c).contains(&"E_DEVICE_PLUGIN_UNPINNED".to_string()), "{}", c.render());
    // The reference oracle needs none.
    let file = t.file("r.ker", &gate("fn reference() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"reference\")\n  0\n}\n"));
    let c = ker::driver::check_path(&file).unwrap();
    assert!(c.ok(), "{}", c.render());
}

fn manifest(name: &str, deps: &[(&str, &str)]) -> String {
    let mut s = format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n");
    for (d, path) in deps {
        s.push_str(&format!("{d} = {{ path = \"{path}\" }}\n"));
    }
    s
}

const TRAINER_LIB: &str = r#"pub fn on(n: Int) -> Int ! {DeviceOpen, Throw[DeviceError]} {
  with gpu <- device::open("metal")
  device::sync(gpu)
  n
}
"#;

const APP_MAIN: &str = "use trainer\n\nfn main() -> Unit ! {Console, DeviceOpen} {\n  handle {\n    println(show(trainer::on(1)))\n  } {\n    throw(e) => println(\"error: {show(e)}\"),\n  }\n}\n";

/// A workspace whose dependency `trainer` opens "metal": the root pins
/// metal and grants `trainer` the `grant` lines (at its digest).
fn trainer_workspace(t: &Temp, grant: &str) {
    dep_workspace(t, TRAINER_LIB, ("metal", METAL_MANIFEST, "metal:0"), grant);
}

/// A workspace whose dependency `trainer` is `lib`: the root pins device
/// `pin` (name, manifest, target) and grants `trainer` the `grant` lines.
fn dep_workspace(t: &Temp, lib: &str, (dev, dev_manifest, target): (&str, &str, &str), grant: &str) {
    t.file("trainer/ker.toml", &manifest("trainer", &[]));
    t.file("trainer/src/lib.ker", lib);
    t.file("app/ker.toml", &manifest("app", &[("trainer", "../trainer")]));
    t.file("app/src/main.ker", APP_MAIN);
    let pin = pin_device(&t.path("app"), dev, dev_manifest, target);
    // A first check names the dependency's digest.
    t.file("app/ker.caps", &format!("[grant.trainer]\ndigest = \"sha256:{}\"\ncaps = [\"Device\"]\n\n{pin}", "0".repeat(64)));
    let (_, err) = text(&ker(&["check"], &t.path("app")));
    let i = err.find("is now sha256:").unwrap_or_else(|| panic!("no digest hint:\n{err}"));
    let digest: String = err[i + "is now ".len()..].chars().take(71).collect();
    t.file("app/ker.caps", &format!("[grant.trainer]\ndigest = \"{digest}\"\n{grant}\n{pin}"));
}

#[test]
fn a_dependency_device_must_be_granted() {
    let t = Temp::new("ungranted");
    trainer_workspace(&t, "caps = [\"Device\"]\n");
    let (out, err) = text(&ker(&["check"], &t.path("app")));
    assert!(err.contains("E_CAPS_UNGRANTED") && err.contains("metal"), "{out}\n{err}");
    // Listing the device in the grant admits it; the dependency's device
    // is pinned by the root and runs on the oracle under --eval.
    let t = Temp::new("granted");
    trainer_workspace(&t, "caps = [\"Device\"]\ndevices = [\"metal\"]\n");
    ok_out(&["check"], &t.path("app"));
    assert_eq!(ok_out(&["run", "--eval"], &t.path("app")), "1\n");
}

/// v1.1-rc2 (Fable FB-3, Daybreak DB-H1): a dependency's open sites come
/// from its checked AST (recorded in its `.kiface`), not a text scan, so a
/// space or a comment before the name, a closure, an impl method or a
/// trait default cannot hide a device from `ker.caps`.
#[test]
fn every_dependency_open_site_needs_a_device_grant() {
    let sig = "pub fn on(n: Int) -> Int ! {DeviceOpen, Throw[DeviceError]}";
    let body = "with gpu <- device::open(\"pjrt_ref\")\n  device::sync(gpu)";
    let trait_decl = "pub trait Run[a] {\n  fn run(x: a) -> Int ! {DeviceOpen, Throw[DeviceError]}\n}\n";
    let variants = [
        ("space", format!("{sig} {{\n  with gpu <- device::open (\"pjrt_ref\")\n  device::sync(gpu)\n  n\n}}\n")),
        ("comment", format!("{sig} {{\n  with gpu <- device::open( // the CPU reference\n    \"pjrt_ref\")\n  device::sync(gpu)\n  n\n}}\n")),
        ("closure", format!("{sig} {{\n  let go = fn() {{\n    {body}\n    n\n  }}\n  go()\n}}\n")),
        ("impl_method", format!("{trait_decl}\nimpl Run[Int] {{\n  fn run(x: Int) -> Int ! {{DeviceOpen, Throw[DeviceError]}} {{\n    {body}\n    x\n  }}\n}}\n\n{sig} {{\n  run(n)\n}}\n")),
        (
            "trait_default",
            format!("pub trait Run[a] {{\n  fn run(x: a) -> Int ! {{DeviceOpen, Throw[DeviceError]}} {{\n    {body}\n    1\n  }}\n}}\n\nimpl Run[Int] {{\n}}\n\n{sig} {{\n  run(n)\n}}\n"),
        ),
    ];
    let pin = ("pjrt_ref", CPU_REF_MANIFEST, "pjrt:cpu_ref");
    for (what, lib) in &variants {
        // The library itself checks: the site is a real open.
        let t = Temp::new(&format!("site_{what}"));
        dep_workspace(&t, lib, pin, "caps = [\"Device\"]\n");
        let (out, err) = text(&ker(&["check"], &t.path("app")));
        assert!(err.contains("E_CAPS_UNGRANTED") && err.contains("pjrt_ref"), "{what}: a `Device` grant without `devices` admitted the dependency\n{lib}\n{out}\n{err}");
        // Granting the device admits it, and the `.kiface` records it.
        let t = Temp::new(&format!("site_{what}_ok"));
        dep_workspace(&t, lib, pin, "caps = [\"Device\"]\ndevices = [\"pjrt_ref\"]\n");
        let (out, err) = text(&ker(&["check"], &t.path("app")));
        assert!(!err.contains("E_CAPS_UNGRANTED") && !err.contains("error"), "{what}: the granted device was refused\n{lib}\n{out}\n{err}");
    }
    // The interface records the open sites of the checked AST (here on the
    // pin-free oracle, behind a comment).
    let lib = variants[1].1.replace("pjrt_ref", "reference");
    let k = ker::pkg::kiface::extract_kiface_from_source("trainer", "trainer", &lib).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(k.devices, vec!["reference".to_string()]);
    let back = ker::pkg::kiface::Kiface::decode(&k.encode()).unwrap();
    assert_eq!(back.devices, k.devices);
}

#[test]
fn a_granted_device_must_be_pinned() {
    let e = ker::pkg::caps::parse_caps(&format!("[grant.trainer]\ndigest = \"sha256:{}\"\ncaps = [\"Device\"]\ndevices = [\"metal\"]\n", "0".repeat(64))).unwrap_err();
    assert_eq!(e.code, "E_DEVICE_PLUGIN_UNPINNED");
}

#[test]
fn trust_ker_cannot_vouch_for_device_code() {
    let t = Temp::new("trust");
    t.file("app/ker.toml", &manifest("app", &[]));
    t.file(
        "app/src/main.ker",
        "fn wrapped() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"reference\")\n  device::sync(gpu)\n  1\n}\n\nfn main() -> Unit ! {Console, DeviceOpen} {\n  handle {\n    println(show(wrapped()))\n  } {\n    throw(e) => println(\"error: {show(e)}\"),\n  }\n}\n",
    );
    let z = "0".repeat(64);
    t.file("app/trust.ker", &format!("trusted pure wrapped {{\n  symbol = \"wrapped\"\n  foreign_lib_digest = \"sha256:{z}\"\n  source_digest = \"sha256:{z}\"\n  reviewer = \"x\"\n  note = \"y\"\n}}\n"));
    let (out, err) = text(&ker(&["check"], &t.path("app")));
    assert!(format!("{out}{err}").contains("E_TRUST_DEVICE"), "{out}\n{err}");
}

/// v1.1-rc2 (Fable H5): a wrapper that runs no device code itself but
/// returns a function that does (directly, or inside a tuple) is still
/// device code to trust.ker: `ker audit`'s latent-effect analysis finds it.
#[test]
fn trust_ker_cannot_vouch_for_a_returned_device_closure() {
    let opener = "fn opener() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"reference\")\n  device::sync(gpu)\n  1\n}\n\n";
    let main = "fn main() -> Unit ! {Console, DeviceOpen} {\n  handle {\n    println(show(use_it()))\n  } {\n    throw(e) => println(\"error: {show(e)}\"),\n  }\n}\n";
    let wrappers = [
        ("returned", "fn wrapped() -> () -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  opener\n}\n\nfn use_it() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  let f = wrapped()\n  f()\n}\n\n"),
        ("in_a_tuple", "fn wrapped() -> (Int, () -> Int ! {DeviceOpen, Throw[DeviceError]}) {\n  (1, fn() { opener() })\n}\n\nfn use_it() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  let (_, f) = wrapped()\n  f()\n}\n\n"),
    ];
    let z = "0".repeat(64);
    for (what, w) in wrappers {
        let t = Temp::new(&format!("trust_{what}"));
        t.file("app/ker.toml", &manifest("app", &[]));
        t.file("app/src/main.ker", &format!("{opener}{w}{main}"));
        // Without a trust record the program is fine.
        ok_out(&["check"], &t.path("app"));
        t.file("app/trust.ker", &format!("trusted pure wrapped {{\n  symbol = \"wrapped\"\n  foreign_lib_digest = \"sha256:{z}\"\n  source_digest = \"sha256:{z}\"\n  reviewer = \"x\"\n  note = \"y\"\n}}\n"));
        let (out, err) = text(&ker(&["check"], &t.path("app")));
        assert!(format!("{out}{err}").contains("E_TRUST_DEVICE"), "{what}:\n{out}\n{err}");
    }
}

// ---------------------------------------------------------------------------
// 5. ker.caps pins, manifests, --eval dtype checks, audit, test keys

#[test]
fn ker_caps_device_sections_parse_and_reject_unfixed_pins() {
    let d = "1".repeat(64);
    let good = format!("{}\n[grant.trainer]\ndigest = \"sha256:{}\"\ncaps = [\"Device\"]\ndevices = [\"metal\", \"reference\"]\n", device_section("metal", &d, &d, "metal:0"), "0".repeat(64));
    let caps = ker::pkg::caps::parse_caps(&good).unwrap();
    let metal = &caps.devices["metal"];
    assert_eq!((metal.plugin.as_str(), metal.target.as_str(), metal.abi), ("plugins/metal.dylib", "metal:0", 1));
    assert_eq!(caps.grant_devices["trainer"], vec!["metal".to_string(), "reference".to_string()]);
    let bad = |from: &str, to: &str| {
        let text = good.replacen(from, to, 1);
        let e = ker::pkg::caps::parse_caps(&text).err().unwrap_or_else(|| panic!("accepted:\n{text}"));
        assert_eq!(e.code, "E_CAPS_SYNTAX", "{text}");
    };
    bad("plugins/metal.dylib", "~/metal.dylib");
    bad("plugins/metal.dylib", "$HOME/metal.dylib");
    bad(&format!("digest = \"sha256:{d}\""), "digest = \"sha256:XYZ\"");
    bad("abi = 1", "abi = 2");
    bad("target = \"metal:0\"", "target = \"metal 0\"");
    bad("[device.metal]", "[device.reference]");
    bad("abi = 1", "abi = 1\nflavor = \"x\"");
}

#[test]
fn pins_are_verified_against_their_digests() {
    let t = Temp::new("digest");
    t.file("m.ker", &gate("fn on() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"metal\")\n  0\n}\n"));
    t.file("ker.caps", &pin_device(&t.0, "metal", METAL_MANIFEST, "metal:0"));
    let c = ker::driver::check_path(&t.path("m.ker")).unwrap();
    assert!(c.ok(), "{}", c.render());
    assert_eq!(c.device_names, vec!["metal".to_string()]);
    assert_eq!(c.device_pins.len(), 1);
    assert_eq!(c.device_pins[0].manifest.dtypes, vec!["bf16", "bool", "f16", "f32", "i32", "i64"]);
    // A changed manifest no longer matches its pin.
    t.file("plugins/metal.accel.toml", &METAL_MANIFEST.replace("\"f16\", ", ""));
    let c = ker::driver::check_path(&t.path("m.ker")).unwrap();
    assert!(codes(&c).contains(&"E_DEVICE_MANIFEST_DIGEST_MISMATCH".to_string()), "{}", c.render());
    // A changed plugin no longer matches its pin.
    t.file("plugins/metal.accel.toml", METAL_MANIFEST);
    t.bytes("plugins/metal.dylib", b"tampered");
    let c = ker::driver::check_path(&t.path("m.ker")).unwrap();
    assert!(codes(&c).contains(&"E_DEVICE_PLUGIN_DIGEST_MISMATCH".to_string()), "{}", c.render());
}

const METAL_PROGRAM: &str = r#"@kernel
total fn double(x: Tensor[F32, (Fin[2],)]) -> Tensor[F32, (Fin[2],)] {
  x + x
}

fn f32_run() -> Tensor[F32, (Fin[2],)] ! {DeviceOpen, Throw[DeviceError]} {
  let x: Tensor[F32, (Fin[2],)] = tensor::cast_f32(tensor::from_array([1.5, -2.0]))
  with gpu <- device::open("metal")
  let k = device::compile(gpu, double)
  device::to_host(gpu, k(device::to_device(gpu, x)))
}

fn f64_run() -> Tensor[Float, (Fin[2],)] ! {DeviceOpen, Throw[DeviceError]} {
  let x: Tensor[Float, (Fin[2],)] = tensor::from_array([1.5, -2.0])
  with gpu <- device::open("metal")
  device::to_host(gpu, device::to_device(gpu, x))
}

fn main() -> Unit ! {Console, DeviceOpen} {
  handle {
    println(show(f32_run()))
    println(show(f64_run()))
  } {
    throw(e) => println("error: {show(e)}"),
  }
}
"#;

#[test]
fn eval_checks_dtypes_against_the_pinned_manifest() {
    let t = Temp::new("dtype");
    t.file("m.ker", METAL_PROGRAM);
    t.file("ker.caps", &pin_device(&t.0, "metal", METAL_MANIFEST, "metal:0"));
    let out = ok_out(&["run", "--eval", "m.ker"], &t.0);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "tensor([3.0, -4.0])", "{out}");
    assert!(lines[1].starts_with("error: DtypeUnsupported") && lines[1].contains("f64"), "{out}");
}

/// v1.1-rc2 (Fable H3): `--eval` checks every dtype inside the lowered
/// module (an internal `f64` cast, not just the inputs and outputs) and the
/// manifest's `unsupported_ops` by op name (generic-form ops included), as
/// the native plugin would.
#[test]
fn eval_checks_every_module_dtype_and_op_limit_against_the_manifest() {
    let t = Temp::new("dtype_inner");
    let src = r#"@kernel
total fn widen(x: Tensor[F32, (Fin[2],)]) -> Tensor[F32, (Fin[2],)] {
  tensor::cast_f32(tensor::cast_f64(x))
}

@kernel
total fn mm(a: Tensor[F32, (Fin[2], Fin[2])], b: Tensor[F32, (Fin[2], Fin[2])]) -> Tensor[F32, (Fin[2], Fin[2])] {
  a @ b
}

fn widen_run() -> Tensor[F32, (Fin[2],)] ! {DeviceOpen, Throw[DeviceError]} {
  let x: Tensor[F32, (Fin[2],)] = tensor::cast_f32(tensor::from_array([1.5, -2.0]))
  with gpu <- device::open("metal")
  let k = device::compile(gpu, widen)
  device::to_host(gpu, k(device::to_device(gpu, x)))
}

fn mm_run() -> Tensor[F32, (Fin[2], Fin[2])] ! {DeviceOpen, Throw[DeviceError]} {
  let a: Tensor[F32, (Fin[2], Fin[2])] = tensor::cast_f32(tensor::from_array([1.0, 2.0, 3.0, 4.0]))
  with gpu <- device::open("metal")
  let k = device::compile(gpu, mm)
  device::to_host(gpu, k(device::to_device(gpu, a), device::to_device(gpu, a)))
}

fn main() -> Unit ! {Console, DeviceOpen} {
  handle { println(show(widen_run())) } {
    throw(e) => println("error: {show(e)}"),
  }
  handle { println(show(mm_run())) } {
    throw(e) => println("error: {show(e)}"),
  }
}
"#;
    t.file("m.ker", src);
    let manifest = METAL_MANIFEST.replace("target = ", "unsupported_ops = [\"dot_general\"]\ntarget = ");
    t.file("ker.caps", &pin_device(&t.0, "metal", &manifest, "metal:0"));
    let mm_spec = {
        let c = ker::driver::check_path(&t.path("m.ker")).unwrap();
        let p = ker::lower::lower_program(&c).unwrap_or_else(|d| panic!("{d:?}"));
        let w = p.device.kernel("widen").expect("widen is baked").clone();
        assert!(w.dtypes().contains(&ker::tensor::DType::F64), "the internal f64 is a module dtype: {:?}", w.dtypes());
        p.device.kernel("mm").expect("mm is baked").clone()
    };
    assert!(mm_spec.ops.iter().any(|o| o == "dot_general") && mm_spec.mlir.contains("\"stablehlo.dot_general\"("), "{}", mm_spec.mlir);
    let out = ok_out(&["run", "--eval", "m.ker"], &t.0);
    let lines: Vec<&str> = out.lines().collect();
    assert!(lines[0].starts_with("error: DtypeUnsupported") && lines[0].contains("f64"), "{out}");
    assert!(lines[1].starts_with("error: OpUnsupported") && lines[1].contains("dot_general"), "{out}");
}

#[test]
fn audit_reports_the_device_tcb_in_text_and_json() {
    let t = Temp::new("audit");
    t.file("m.ker", METAL_PROGRAM);
    t.file("ker.caps", &pin_device(&t.0, "metal", METAL_MANIFEST, "metal:0"));
    let plugin_sha = sha(&plugin_bytes("metal"));
    let manifest_sha = sha(METAL_MANIFEST.as_bytes());
    let out = ok_out(&["audit", "m.ker"], &t.0);
    assert!(out.contains("device: Device (Foreign TCB, non-erasable)"), "{out}");
    assert!(out.contains("metal:0"), "{out}");
    assert!(out.contains(&plugin_sha) && out.contains(&manifest_sha), "{out}");
    assert!(out.contains("double"), "the kernel is listed: {out}");
    assert!(out.contains("system frameworks / transitive dynamic deps: unpinned"), "{out}");
    let j = Json::parse(&ok_out(&["audit", "--json", "m.ker"], &t.0)).unwrap();
    assert_eq!(j.get("protocol").and_then(Json::as_i64), Some(2), "{}", j.to_compact());
    let d = j.get("device").unwrap_or_else(|| panic!("no device key: {}", j.to_compact()));
    assert_eq!(d.get("capability").and_then(Json::as_str), Some("Device"));
    assert_eq!(d.get("tcb").and_then(Json::as_str), Some("Foreign"));
    assert_eq!(d.get("erasable").and_then(Json::as_bool), Some(false));
    assert_eq!(d.get("accel_abi_version").and_then(Json::as_i64), Some(1));
    let devices = d.get("devices").and_then(Json::as_array).unwrap();
    let metal = devices.iter().find(|x| x.get("name").and_then(Json::as_str) == Some("metal")).unwrap_or_else(|| panic!("{}", d.to_compact()));
    assert!(metal.to_compact().contains(&plugin_sha) && metal.to_compact().contains(&manifest_sha), "{}", metal.to_compact());
    let kernels = d.get("kernels").and_then(Json::as_array).unwrap();
    assert!(kernels.iter().any(|k| k.get("name").and_then(Json::as_str) == Some("double") && k.get("sha256").and_then(Json::as_str).is_some_and(|s| s.len() == 64)), "{}", d.to_compact());
    // A program without devices has no device section.
    t.file("plain.ker", "fn main() -> Unit ! Console {\n  println(\"hi\")\n}\n");
    assert!(!ok_out(&["audit", "plain.ker"], &t.0).contains("device:"));
    let j = Json::parse(&ok_out(&["audit", "--json", "plain.ker"], &t.0)).unwrap();
    assert!(matches!(j.get("device"), None | Some(Json::Null)), "{}", j.to_compact());
}

#[test]
fn test_keys_carry_the_accelerator_abi_and_live_devices_are_itests() {
    let t = Temp::new("keys");
    let open = |name: &str, dev: &str| format!("fn {name}() -> Int ! DeviceOpen {{\n  handle {{\n    with gpu <- device::open(\"{dev}\")\n    1\n  }} {{\n    throw(e) => 0,\n  }}\n}}\n\n");
    // A device opened in a supertrait's method that a conditional impl's
    // subtrait bound runs.
    let sup = "struct W[a] { x: a }\ntrait Base[a] { fn value(x: a) -> Int ! DeviceOpen }\ntrait Sub[a]: Base[a] { fn ok(x: a) -> Bool }\nimpl Base[W[a]] { fn value(x) { on_metal() } }\nimpl Sub[W[a]] where Send[a] { fn ok(x) { true } }\nfn work(y: a) -> Int ! DeviceOpen where Sub[a] { value(y) }\ntest \"on metal through a supertrait\" {\n  let n = work(W { x: 1 })\n}\n\n";
    let src = format!(
        "{}{}{}{sup}test \"on the oracle\" {{\n  let n = on_reference()\n}}\n\ntest \"on metal\" {{\n  let n = on_metal()\n}}\n\ntest \"on cpu\" {{\n  let n = on_cpu()\n}}\n\ntest \"plain\" {{\n  let n = 1\n}}\n",
        open("on_reference", "reference"),
        open("on_metal", "metal"),
        open("on_cpu", "cpu"),
    );
    let file = t.file("k.ker", &src);
    let metal = pin_device(&t.0, "metal", METAL_MANIFEST, "metal:0");
    let cpu = pin_device(&t.0, "cpu", CPU_REF_MANIFEST, "pjrt:cpu_ref");
    t.file("ker.caps", &format!("{metal}\n{cpu}"));
    let c = ker::driver::check_path(&file).unwrap();
    assert!(c.ok(), "{}", c.render());
    let key = |name: &str| test_device_key(&c, name);
    assert_eq!(key("on the oracle"), (vec!["accel_abi_version=1".to_string(), "device:reference:builtin".to_string()], false));
    let (k, live) = key("on metal");
    assert!(live, "a test on a live device is an itest");
    assert!(key("on metal through a supertrait").1, "a device the test's supertrait dispatch opens is live");
    assert_eq!(k[0], "accel_abi_version=1");
    let (k, live) = key("on cpu");
    assert!(!live, "the PJRT CPU reference is deterministic");
    let joined = k.join("\n");
    assert!(joined.contains("accel_abi_version=1") && joined.contains(&sha(&plugin_bytes("cpu"))) && joined.contains(&sha(CPU_REF_MANIFEST.as_bytes())), "{joined}");
    assert_eq!(key("plain"), (Vec::new(), false));
}

/// v1.1-rc2 (Fable H4): a pin's `target` must be the one its verified
/// manifest declares, and only the manifest's `deterministic_cpu = true`
/// (never the target string) makes a device test hermetic.
#[test]
fn pin_targets_match_the_manifest_and_caching_follows_deterministic_cpu() {
    let t = Temp::new("target");
    let src = "fn on() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"cpu\")\n  0\n}\n\ntest \"t\" {\n  let n = handle { on() } {\n    throw(e) => 0,\n  }\n}\n";
    t.file("m.ker", &gate(src));
    let check = |caps: String| {
        t.file("ker.caps", &caps);
        ker::driver::check_path(&t.path("m.ker")).unwrap()
    };
    let test_key = |c: &ker::driver::Checked| test_device_key(c, "t");
    // The Metal plugin pinned as the PJRT CPU reference is refused.
    let c = check(pin_device(&t.0, "cpu", METAL_MANIFEST, "pjrt:cpu_ref"));
    assert!(codes(&c).contains(&"E_DEVICE_TARGET_MISMATCH".to_string()), "{}", c.render());
    assert!(c.render().contains("metal:0"), "{}", c.render());
    // A manifest that declares no target cannot be checked: refused.
    let c = check(pin_device(&t.0, "cpu", &CPU_REF_MANIFEST.replace("target = \"pjrt:cpu_ref\"\n", ""), "pjrt:cpu_ref"));
    assert!(codes(&c).contains(&"E_DEVICE_MANIFEST_INVALID".to_string()), "{}", c.render());
    // The matching pin is accepted and, being deterministic, cacheable.
    let c = check(pin_device(&t.0, "cpu", CPU_REF_MANIFEST, "pjrt:cpu_ref"));
    assert!(c.ok(), "{}", c.render());
    assert!(!test_key(&c).1, "deterministic_cpu = true is hermetic");
    // The same target without `deterministic_cpu = true` is a live device.
    let c = check(pin_device(&t.0, "cpu", &CPU_REF_MANIFEST.replace("deterministic_cpu = true", "deterministic_cpu = false"), "pjrt:cpu_ref"));
    assert!(c.ok(), "{}", c.render());
    assert!(test_key(&c).1, "a non-deterministic plugin is an itest whatever its target");
}

/// v1.1-final: each pin failure's hint is about its own cause; only a
/// digest mismatch is told to re-pin a digest.
#[test]
fn pin_failures_carry_a_hint_for_their_own_cause() {
    let t = Temp::new("pin-hints");
    t.file("m.ker", "fn main() -> Unit ! {Console, DeviceOpen} {\n  handle {\n    with gpu <- device::open(\"metal\")\n    println(device::info(gpu))\n  } {\n    throw(e) => println(\"no device\"),\n  }\n}\n");
    let check = |caps: String| {
        t.file("ker.caps", &caps);
        ker::driver::check_path(&t.path("m.ker")).unwrap()
    };
    // Each case writes its plugin and manifest when it runs.
    let cases: [(&str, &dyn Fn() -> String, &str); 4] = [
        ("E_DEVICE_TARGET_MISMATCH", &|| pin_device(&t.0, "metal", METAL_MANIFEST, "metal:0").replace("target = \"metal:0\"", "target = \"metal:1\""), "Set the pin's `target`"),
        ("E_DEVICE_MANIFEST_INVALID", &|| pin_device(&t.0, "metal", &METAL_MANIFEST.replace("target = \"metal:0\"\n", ""), "metal:0"), "Fix the plugin's manifest"),
        ("E_DEVICE_PLUGIN_DIGEST_MISMATCH", &|| pin_device(&t.0, "metal", METAL_MANIFEST, "metal:0").replace(&sha(&plugin_bytes("metal")), &"0".repeat(64)), "`digest` (or `provider_digest`)"),
        ("E_CAPS_SYNTAX", &|| "[device.metal\n".to_string(), "Fix ker.caps so it parses"),
    ];
    for (code, caps, hint) in cases {
        let c = check(caps());
        let r = c.render();
        assert!(codes(&c).iter().any(|x| x == code) && r.contains(hint), "{code}:\n{r}");
        if code != "E_DEVICE_PLUGIN_DIGEST_MISMATCH" {
            assert!(!r.contains("sha256:..."), "{code} must not be told to re-pin a digest:\n{r}");
        }
    }
}

/// v1.1-final H5: a test that reaches a live device only through trait
/// dispatch (an impl method, or a trait default body an impl inherits) is
/// an `itest` on every run, never a cached hermetic pass.
#[test]
fn metal_test_reached_through_trait_is_not_cached() {
    const OPEN: &str = "handle {\n      with gpu <- device::open(\"metal\")\n      device::sync(gpu)\n      1\n    } {\n      throw(e) => 0,\n    }";
    let variants = [
        ("impl", format!("struct Metal {{ n: Int }}\n\ntrait Backend[c] {{\n  fn run(self: c) -> Int ! DeviceOpen\n}}\n\nimpl Backend[Metal] {{\n  fn run(m) {{\n    {OPEN}\n  }}\n}}\n")),
        ("default", format!("struct Metal {{ n: Int }}\n\ntrait Backend[c] {{\n  fn id(self: c) -> Int\n  fn run(self: c) -> Int ! DeviceOpen {{\n    {OPEN}\n  }}\n}}\n\nimpl Backend[Metal] {{\n  fn id(m) {{\n    m.n\n  }}\n}}\n")),
    ];
    for (what, decls) in &variants {
        let t = Temp::new(&format!("trait-itest-{what}"));
        t.file("app/ker.toml", &manifest("app", &[]));
        t.file("app/src/main.ker", &format!("{decls}\ntest \"through a trait\" {{\n  let b = Metal {{ n: 1 }}\n  let n = b.run()\n}}\n\nfn main() {{\n}}\n"));
        t.file("app/ker.caps", &pin_device(&t.path("app"), "metal", METAL_MANIFEST, "metal:0"));
        for run in 1..=2 {
            let out = ok_out(&["test"], &t.path("app"));
            assert!(out.contains("1 itest") && out.contains("0 hit(s)") && !out.contains("cached: ok"), "{what}, run {run}:\n{out}");
        }
    }
}

#[test]
fn package_device_object_cache_repairs_bad_bytes_and_sidecars() {
    use std::fs;
    if ker::native::device_runtime_dir().is_none() {
        return;
    }
    let t = Temp::new("device-cache");
    t.file("ker.toml", &manifest("app", &[]));
    t.file("src/main.ker", REFERENCE_E2E);
    let build = || ok_out(&["build", "."], &t.0);
    build();
    let profile = fs::read_dir(t.path("target/app/native")).unwrap().next().unwrap().unwrap().path();
    let obj = fs::read_dir(profile).unwrap().flatten().map(|e| e.path()).find(|p| {
        p.file_name().unwrap().to_string_lossy().starts_with("rt_device-") && p.extension().is_some_and(|e| e == "o")
    }).expect("device object");
    let sidecar = obj.with_extension("o.sha256");
    let verify = || assert_eq!(fs::read_to_string(&sidecar).unwrap().trim(), sha(&fs::read(&obj).unwrap()));
    verify();
    fs::write(&obj, b"bad object").unwrap();
    build();
    verify();
    fs::write(&sidecar, b"wrong digest").unwrap();
    build();
    verify();
    fs::remove_file(&sidecar).unwrap();
    build();
    verify();
}

#[test]
fn package_tests_on_the_reference_device_run() {
    let t = Temp::new("pkgtest");
    t.file("app/ker.toml", &manifest("app", &[]));
    t.file(
        "app/src/main.ker",
        "fn on() -> Int ! DeviceOpen {\n  handle {\n    with gpu <- device::open(\"reference\")\n    device::sync(gpu)\n    1\n  } {\n    throw(e) => 0,\n  }\n}\n\ntest \"oracle\" {\n  let n = on()\n  assert(n == 1)\n}\n\nfn main() {\n}\n",
    );
    let out = ok_out(&["test", "--no-cache"], &t.path("app"));
    assert!(out.contains("oracle"), "{out}");
}

// ---------------------------------------------------------------------------
// 6. C emission

/// `src`'s program and its C, emitted with the `--stats` summary.
fn c_of(src: &str) -> (ker::core_ir::Program, String) {
    let c = accepts(src);
    let p = ker::lower::lower_program(&c).unwrap_or_else(|d| panic!("{d:?}"));
    let opts = ker::native::NativeOptions { stats: true, ..ker::native::NativeOptions::default() };
    let text = ker::native::compile_to_c(&p, &opts).unwrap_or_else(|e| panic!("{e:?}"));
    (p, text)
}

#[test]
fn c_emission_of_a_program_without_devices_never_mentions_them() {
    for src in ["fn main() -> Unit ! Console {\n  println(\"hi\")\n}\n".to_string(), ad_program(&MLP, "F32", "cast_f32")] {
        let (p, c) = c_of(&src);
        assert!(!p.device.used);
        for s in ["rt_device", "kt_device_", "dlopen", "kt_c11_dev"] {
            assert!(!c.contains(s), "`{s}` in a program without devices");
        }
    }
}

#[test]
fn c_emission_of_a_device_program_uses_the_frozen_abi() {
    let (p, c) = c_of(REFERENCE_E2E);
    assert!(p.device.used);
    // The LIR verifies, also as emission requires.
    let lowered = ker::lower_mir::lower_core_to_mir_full(&p, &ker::native::NativeOptions::default()).unwrap_or_else(|e| panic!("{e:?}"));
    let mut lir = ker::lower_lir::lower_mir_to_lir(&lowered.mir).unwrap();
    lir.device = p.device.clone();
    ker::verify_lir::verify_lir(&lir).unwrap();
    ker::verify_lir::verify_lir_for_emission(&lir).unwrap();
    for want in [
        "#include \"rt_device.h\"",
        "static const KtDevicePin kt_c11_device_pins[]",
        "{\"reference\", NULL",
        "static const KtKernelSpec kt_c11_kernels[]",
        "kt_device_register_pins(kt_ctx, kt_c11_device_pins, KT_C11_NPINS);",
        "kt_device_open(",
        "kt_device_close(",
        "kt_device_compile(",
        "kt_device_program_release(",
        "kt_device_upload(",
        "kt_device_download(",
        "kt_dev_tensor_drop(",
        "kt_device_run(",
        "kt_device_sync(",
        "kt_device_info(",
        "kt_device_ctx_stats(",
        "device_live_bytes=",
        "device_donations=",
        "device_donation_misses=",
    ] {
        assert!(c.contains(want), "missing `{want}`");
    }
    // One spec per kernel, keyed by its StableHLO digest.
    assert_eq!(p.device.kernels.len(), 2);
    for k in &p.device.kernels {
        assert_eq!(k.sha256, sha(k.mlir.as_bytes()));
        assert!(c.contains(&k.sha256), "kernel `{}` digest", k.key);
    }
    // The derivative's gradient may reuse w's buffer; affine's 2x3 input
    // cannot hold its 2x1 output.
    let grad = p.device.kernels.iter().find(|k| k.key.starts_with("grad:")).unwrap();
    assert_eq!(grad.aliases, vec![(0, 0)]);
    let affine = p.device.kernels.iter().find(|k| k.key == "affine").unwrap();
    assert!(affine.aliases.is_empty());
}

/// A-M1: a local `Bool` tensor lends values of unknown provenance to the
/// runtime, which costs every owner the verifier's deep-uniqueness proof. The
/// lowering used to infer a conditional `unique_result` for a function that
/// returns its first argument anyway, and native compilation died with
/// `E_INTERNAL_IR`; it must now withhold the postcondition and run.
#[test]
fn unused_local_bool_tensor_does_not_break_native_lowering() {
    let t = Temp::new("am1");
    t.file(
        "am1.ker",
        "@kernel\n\
         total fn choose(x: Tensor[F16, Fin[3]], y: Tensor[F16, Fin[3]]) -> Tensor[F16, Fin[3]] {\n\
         \x20 let m: Tensor[Bool, Fin[3]] = tensor::from_array([true, false, true])\n\
         \x20 x\n\
         }\n\
         fn keep(x: Tensor[F32, Fin[2]], y: Tensor[F32, Fin[2]]) -> Tensor[F32, Fin[2]] {\n\
         \x20 let m: Tensor[Bool, Fin[2]] = tensor::from_array([false, true])\n\
         \x20 x\n\
         }\n\
         fn main() ! Console {\n\
         \x20 let a: Tensor[F16, Fin[3]] = tensor::cast_f16(tensor::from_array([1.0, 2.0, 3.0]))\n\
         \x20 println(show(choose(a, a)))\n\
         \x20 let b: Tensor[F32, Fin[2]] = tensor::cast_f32(tensor::from_array([4.0, 5.0]))\n\
         \x20 println(show(keep(b, b)))\n\
         }\n",
    );
    let want = "tensor([1.0, 2.0, 3.0])\ntensor([4.0, 5.0])\n";
    assert_eq!(ok_out(&["run", "--eval", "am1.ker"], &t.0), want);
    let o = ker(&["run", "--native-only", "am1.ker"], &t.0);
    let (out, err) = text(&o);
    assert!(!err.contains("E_INTERNAL_IR"), "{err}");
    assert!(o.status.success(), "native run failed:\n{out}\n{err}");
    assert_eq!(out, want);
}

/// Fable H7: a session handle, device tensor or device closure may not
/// outlive its `device::open` scope by any route, not only the scope's
/// result: an outer `var`, an outer closure's parameter or an enclosing
/// handler's operation all keep it past the session's close.
#[test]
fn device_values_cannot_escape_through_outer_vars_closures_or_handlers() {
    const ROW: &str = "! {Console, DeviceOpen, Throw[DeviceError]}";
    let escapes = [
        ("var_handle", format!("fn go() -> Unit {ROW} {{\n  var saved = None\n  with gpu <- device::open(\"reference\")\n  saved = Some(gpu)\n  println(\"x\")\n}}\n")),
        (
            "var_tensor",
            format!("fn go() -> Unit {ROW} {{\n  var saved = None\n  with gpu <- device::open(\"reference\")\n  let t: Tensor[F32, Fin[2]] = tensor::cast_f32(tensor::from_array([1.0, 2.0]))\n  saved = Some(device::to_device(gpu, t))\n  println(\"x\")\n}}\n"),
        ),
        ("var_callback", format!("fn go() -> Unit {ROW} {{\n  var saved = None\n  device::open(\"reference\", fn(gpu) {{ saved = Some(gpu) }})\n  println(\"x\")\n}}\n")),
        ("outer_closure", format!("fn go() -> Unit {ROW} {{\n  var saved = []\n  let keep = fn(x) {{ saved = [x] }}\n  device::open(\"reference\", fn(gpu) {{ keep(gpu) }})\n  println(\"x\")\n}}\n")),
        (
            "outer_handler",
            format!("effect Stash[a] {{\n  stash(x: a) -> Unit,\n}}\nfn go() -> Unit {ROW} {{\n  handle {{\n    with gpu <- device::open(\"reference\")\n    stash(gpu)\n  }} {{\n    stash(x) => resume(()),\n  }}\n  println(\"x\")\n}}\n"),
        ),
    ];
    for (what, src) in &escapes {
        let c = rejects(src, "E_DEVICE_ESCAPE");
        assert!(c.render().contains("outlives the scope"), "{what}: {}", c.render());
    }
    // A `var` declared inside the scope may hold the handle.
    accepts(&format!("fn go() -> Unit {ROW} {{\n  var n = 0\n  with gpu <- device::open(\"reference\")\n  var mine = None\n  mine = Some(gpu)\n  n = n + 1\n  println(show(n))\n}}\n"));
}

/// v1.1-final FB-1: calling an ordinary closure defined before a
/// `device::open` scope inside it is no escape. The call subsumes the
/// closure's open row into the scope's ambient row (which mentions
/// `Device@d`), but those labels are the caller's, not the closure's.
/// Storing, handing out or returning a device value is still
/// `E_DEVICE_ESCAPE`, also after such a call.
#[test]
fn calling_an_outer_closure_inside_a_device_scope_is_no_escape() {
    const ROW: &str = "! {Console, DeviceOpen, Throw[DeviceError]}";
    const MAIN: &str = "fn main() -> Unit ! {Console, DeviceOpen} {\n  handle { go() } {\n    throw(e) => println(\"error: {show(e)}\"),\n  }\n}\n";
    let t = Temp::new("outer-closure");
    let programs = [
        ("unary.ker", format!("fn go() -> Unit {ROW} {{\n  let add1 = fn(n: Int) {{ n + 1 }}\n  with gpu <- device::open(\"reference\")\n  println(show(add1(1)))\n}}\n\n{MAIN}"), "2\n"),
        ("untyped.ker", format!("fn go() -> Unit {ROW} {{\n  let add1 = fn(n) {{ n + 1 }}\n  with gpu <- device::open(\"reference\")\n  println(show(add1(1)))\n  println(show(add1(2)))\n}}\n\n{MAIN}"), "2\n3\n"),
        ("nullary.ker", format!("fn go() -> Unit {ROW} {{\n  let f = fn() {{ 1.5 }}\n  with gpu <- device::open(\"reference\")\n  println(show(f()))\n}}\n\n{MAIN}"), "1.5\n"),
        (
            "callback.ker",
            format!("fn go() -> Unit {ROW} {{\n  let add1 = fn(n: Int) {{ n + 1 }}\n  let f = fn() {{ 1.5 }}\n  device::open(\"reference\", fn(gpu) {{\n    println(show(add1(1)))\n    println(show(f()))\n    device::sync(gpu)\n  }})\n}}\n\n{MAIN}"),
            "2\n1.5\n",
        ),
    ];
    for (file, src, want) in &programs {
        accepts(src);
        t.file(file, src);
        on_both_backends(&t.0, file, want);
    }
    let escapes = [
        (
            "var_tensor",
            format!("fn go() -> Unit {ROW} {{\n  var saved = None\n  let add1 = fn(n: Int) {{ n + 1 }}\n  with gpu <- device::open(\"reference\")\n  println(show(add1(1)))\n  let t: Tensor[F32, Fin[2]] = tensor::cast_f32(tensor::from_array([1.0, 2.0]))\n  saved = Some(device::to_device(gpu, t))\n  println(\"x\")\n}}\n"),
        ),
        (
            "effect_arg",
            format!("effect Stash[a] {{\n  stash(x: a) -> Unit,\n}}\nfn go() -> Unit {ROW} {{\n  let f = fn() {{ 1.5 }}\n  handle {{\n    with gpu <- device::open(\"reference\")\n    println(show(f()))\n    stash(gpu)\n  }} {{\n    stash(x) => resume(()),\n  }}\n  println(\"x\")\n}}\n"),
        ),
        (
            "outer_closure_arg",
            format!("fn go() -> Unit {ROW} {{\n  var saved = []\n  let keep = fn(x) {{ saved = [x] }}\n  let add1 = fn(n: Int) {{ n + 1 }}\n  device::open(\"reference\", fn(gpu) {{\n    println(show(add1(1)))\n    keep(gpu)\n  }})\n  println(\"x\")\n}}\n"),
        ),
    ];
    for (what, src) in &escapes {
        let c = rejects(src, "E_DEVICE_ESCAPE");
        assert!(c.render().contains("outlives the scope"), "{what}: {}", c.render());
    }
    // Returning a closure that runs on the session, after calling an outer one.
    let c = rejects(
        &format!("fn go() -> Unit {ROW} {{\n  let add1 = fn(n: Int) {{ n + 1 }}\n  let k = device::open(\"reference\", fn(gpu) {{\n    println(show(add1(1)))\n    fn() {{ device::sync(gpu) }}\n  }})\n  println(\"x\")\n}}\n"),
        "E_DEVICE_ESCAPE",
    );
    assert!(c.render().contains("this scope returns"), "{}", c.render());
}

/// `device::open`'s row repeats `Throw[DeviceError]` (its own, and the
/// body's): an unannotated `handle` around the scope takes both, and the
/// second use of its slot must be passed as duplicate evidence, or the
/// body's throw (here `DtypeUnsupported` from `device::compile` of an `F64`
/// kernel on a Metal manifest) escapes the handler at run time.
#[test]
fn an_unannotated_handler_catches_a_device_scopes_own_and_body_throws() {
    let t = Temp::new("dup-throw");
    let section = pin_device(&t.0, "metal", METAL_MANIFEST, "metal:0");
    t.file("ker.caps", &section);
    t.file(
        "f64.ker",
        "@kernel\ntotal fn sq64(x: Tensor[Float, (Fin[2],)]) -> Tensor[Float, (Fin[2],)] {\n  x * x\n}\n\n\
         fn try_compile_f64() -> String ! {DeviceOpen} {\n  handle {\n    with gpu <- device::open(\"metal\")\n    let _k = device::compile(gpu, sq64)\n    \"UNEXPECTED_OK\"\n  } {\n    throw(e) => match e {\n      DtypeUnsupported(_) => \"DtypeUnsupported\",\n      _ => \"OTHER:{show(e)}\",\n    },\n  }\n}\n\n\
         fn try_upload_f64() -> String ! {DeviceOpen} {\n  let x: Tensor[Float, (Fin[2],)] = tensor::from_array([1.5, -2.0])\n  handle {\n    with gpu <- device::open(\"metal\")\n    let _d = device::to_device(gpu, x)\n    \"UNEXPECTED_OK\"\n  } {\n    throw(e) => match e {\n      DtypeUnsupported(_) => \"DtypeUnsupported\",\n      _ => \"OTHER:{show(e)}\",\n    },\n  }\n}\n\n\
         fn main() -> Unit ! {Console, DeviceOpen} {\n  println(\"COMPILE={try_compile_f64()}\")\n  println(\"UPLOAD={try_upload_f64()}\")\n}\n",
    );
    assert_eq!(ok_out(&["run", "--eval", "f64.ker"], &t.0), "COMPILE=DtypeUnsupported\nUPLOAD=DtypeUnsupported\n");
}

/// Fable H7: the native loader refuses a `..` component in a pinned path,
/// so `ker.caps` refuses it for every backend (`--eval` used to read it).
#[test]
fn pinned_device_paths_may_not_climb_with_dot_dot() {
    let t = Temp::new("dotdot");
    let section = pin_device(&t.path("app"), "cpu", CPU_REF_MANIFEST, "pjrt:cpu_ref");
    t.file("app/m.ker", "fn main() -> Unit ! {Console, DeviceOpen} {\n  handle {\n    with gpu <- device::open(\"cpu\")\n    println(device::info(gpu))\n  } {\n    throw(e) => println(\"no device\"),\n  }\n}\n");
    t.file("app/ker.caps", &section.replace("plugin = \"plugins/", "plugin = \"../app/plugins/"));
    let o = ker(&["run", "--eval", "m.ker"], &t.path("app"));
    let (out, err) = text(&o);
    assert!(!o.status.success(), "{out}\n{err}");
    assert!(err.contains("E_CAPS_SYNTAX") && err.contains("`..`"), "{out}\n{err}");
    t.file("app/ker.caps", &section.replace("manifest = \"plugins/", "manifest = \"plugins/../plugins/"));
    let (out, err) = text(&ker(&["check", "m.ker"], &t.path("app")));
    assert!(err.contains("E_CAPS_SYNTAX") || out.contains("E_CAPS_SYNTAX"), "{out}\n{err}");
}

/// An effect performed inside a `device::open` scope is blamed on the
/// call that performs it, not on `device::open`; the opener's own
/// effects (`DeviceOpen`, `Throw`) stay its own.
#[test]
fn a_device_scope_body_effect_is_blamed_on_its_own_call() {
    for src in [
        "fn go() -> Unit ! {Console, DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"reference\")\n  let t0 = now_ms()\n  println(show(t0))\n}\n",
        "fn go() -> Unit ! {Console, DeviceOpen, Throw[DeviceError]} {\n  device::open(\"reference\", fn(gpu) { println(show(now_ms())) })\n}\n",
    ] {
        let c = rejects(src, "E_UNHANDLED_EFFECT");
        let r = c.render();
        assert!(r.contains("calls `now_ms`, which needs `Clock`"), "{r}");
        assert!(!r.contains("calls `device::open`"), "{r}");
    }
    let c = rejects("fn go() -> Unit ! {Console, DeviceOpen} {\n  with gpu <- device::open(\"reference\")\n  println(\"x\")\n}\n", "E_UNHANDLED_EFFECT");
    assert!(c.render().contains("calls `device::open`, which needs `Throw`"), "{}", c.render());
}

/// Run `file` on `--eval` and, when this build has the device runtime, on
/// `--native-only`; both must succeed with stdout `want`.
fn on_both_backends(dir: &Path, file: &str, want: &str) {
    assert_eq!(ok_out(&["run", "--eval", file], dir), want, "--eval");
    if ker::native::device_runtime_dir().is_some() {
        assert_eq!(ok_out(&["run", "--native-only", file], dir), want, "--native-only");
    }
}

/// v1.1-final FB-2: `softmax` and `layernorm` sum under the locked
/// pairwise rule (`f64`, rounded once) on the host engine as StableHLO
/// `reduce` does on the reference device, so the host, the device on
/// `--eval` and the device on `--native-only` agree bit for bit in `Float`
/// and `F16`. The rows are ones where a sequential, per-step-rounded sum
/// differs: an `F16` sum of 256 and seven 0.1s stalls at 256.
#[test]
fn softmax_and_layernorm_agree_on_the_host_and_the_reference_device() {
    let t = Temp::new("smln");
    for (ty, cast) in [("Float", "cast_f64"), ("F16", "cast_f16")] {
        let src = format!(
            "total fn eps() -> {ty} {{\n  let ef: Tensor[Float, Fin[1]] = tensor::from_array([0.00001])\n  tensor::reduce_sum(tensor::{cast}(ef))\n}}\n\n\
             @kernel\ntotal fn sm(x: Tensor[{ty}, (Fin[2], Fin[8])]) -> Tensor[{ty}, (Fin[2], Fin[8])] {{\n  tensor::softmax(x)\n}}\n\n\
             @kernel\ntotal fn ln(x: Tensor[{ty}, (Fin[2], Fin[8])]) -> Tensor[{ty}, (Fin[2], Fin[8])] {{\n  let g: Tensor[{ty}, Fin[8]] = tensor::ones()\n  let b: Tensor[{ty}, Fin[8]] = tensor::zeros()\n  tensor::layernorm(x, g, b, eps())\n}}\n\n\
             fn run() -> Unit ! {{Console, DeviceOpen, Throw[DeviceError]}} {{\n\
             \x20 let xf: Tensor[Float, (Fin[2], Fin[8])] = tensor::from_array([0.0, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0, -3.5, 256.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])\n\
             \x20 let x: Tensor[{ty}, (Fin[2], Fin[8])] = tensor::{cast}(xf)\n\
             \x20 let g: Tensor[{ty}, Fin[8]] = tensor::ones()\n\
             \x20 let b: Tensor[{ty}, Fin[8]] = tensor::zeros()\n\
             \x20 println(\"host softmax {{show(tensor::softmax(x))}}\")\n\
             \x20 println(\"host layernorm {{show(tensor::layernorm(x, g, b, eps()))}}\")\n\
             \x20 with gpu <- device::open(\"reference\")\n\
             \x20 let ks = device::compile(gpu, sm)\n\
             \x20 let kl = device::compile(gpu, ln)\n\
             \x20 println(\"device softmax {{show(device::to_host(gpu, ks(device::to_device(gpu, x))))}}\")\n\
             \x20 println(\"device layernorm {{show(device::to_host(gpu, kl(device::to_device(gpu, x))))}}\")\n\
             }}\n\n\
             fn main() -> Unit ! {{Console, DeviceOpen}} {{\n  handle {{ run() }} {{\n    throw(e) => println(\"error: {{show(e)}}\"),\n  }}\n}}\n"
        );
        let file = format!("smln_{ty}.ker");
        t.file(&file, &src);
        // `op -> (host line, device line)` of one run's output.
        let split = |out: &str| -> Vec<(String, String)> {
            let line = |who: &str, op: &str| {
                out.lines().find_map(|l| l.strip_prefix(&format!("{who} {op} "))).unwrap_or_else(|| panic!("{ty}: no `{who} {op}` line in:\n{out}")).to_string()
            };
            ["softmax", "layernorm"].iter().map(|op| (line("host", op), line("device", op))).collect()
        };
        let eval = split(&ok_out(&["run", "--eval", &file], &t.0));
        for ((host, dev), op) in eval.iter().zip(["softmax", "layernorm"]) {
            assert_eq!(host, dev, "{ty} {op}: host vs device on --eval");
        }
        if ker::native::device_runtime_dir().is_some() {
            let native = split(&ok_out(&["run", "--native-only", &file], &t.0));
            for (((_, e), (_, n)), op) in eval.iter().zip(&native).zip(["softmax", "layernorm"]) {
                assert_eq!(e, n, "{ty} {op}: the reference device on --eval vs --native-only");
            }
        }
    }
}

/// Item 1: a `DeviceTensor` is a reference-counted box. Donating one that
/// another name (a `let` alias, an `Option`, the other argument of the same
/// call) still holds must not hand its buffer to the kernel: the run
/// borrows it (the kernel writes a fresh buffer), and the alias keeps its
/// value.
#[test]
fn donating_an_aliased_device_tensor_leaves_the_alias_intact() {
    let t = Temp::new("alias");
    t.file(
        "alias.ker",
        "@kernel\ntotal fn step(w: Tensor[F32, (Fin[2],)]) -> Tensor[F32, (Fin[2],)] {\n  w + w\n}\n\n\
         @kernel\ntotal fn k2(a: Tensor[F32, (Fin[2],)], b: Tensor[F32, (Fin[2],)]) -> Tensor[F32, (Fin[2],)] {\n  a - b\n}\n\n\
         fn run() -> Unit ! {Console, DeviceOpen, Throw[DeviceError]} {\n\
         \x20 let w0: Tensor[F32, (Fin[2],)] = tensor::cast_f32(tensor::from_array([1.0, 2.0]))\n\
         \x20 with gpu <- device::open(\"reference\")\n\
         \x20 let k = device::compile(gpu, step)\n\
         \x20 let kk = device::compile(gpu, k2)\n\
         \x20 let x = device::to_device(gpu, w0)\n\
         \x20 let saved = x\n\
         \x20 let y = k(device::donate(x))\n\
         \x20 println(show(device::to_host(gpu, saved)))\n\
         \x20 println(show(device::to_host(gpu, y)))\n\
         \x20 let x2 = device::to_device(gpu, w0)\n\
         \x20 let r = Some(x2)\n\
         \x20 let y2 = k(device::donate(x2))\n\
         \x20 match r {\n    Some(v) => println(show(device::to_host(gpu, v))),\n    None => println(\"none\"),\n  }\n\
         \x20 let x3 = device::to_device(gpu, w0)\n\
         \x20 let s3 = x3\n\
         \x20 let y3 = kk(s3, device::donate(x3))\n\
         \x20 println(show(device::to_host(gpu, y3)))\n\
         }\n\n\
         fn main() -> Unit ! {Console, DeviceOpen} {\n  handle { run() } {\n    throw(e) => println(\"error: {show(e)}\"),\n  }\n}\n",
    );
    on_both_backends(&t.0, "alias.ker", "tensor([1.0, 2.0])\ntensor([2.0, 4.0])\ntensor([1.0, 2.0])\ntensor([0.0, 0.0])\n");
}

/// Item 1: `w = k(device::donate(w), g)` for 600 steps donates every step
/// (the box is unique), keeps the device footprint flat instead of growing
/// per step, and frees every host and device byte by exit.
#[test]
fn a_long_donating_loop_stays_flat_and_frees_everything() {
    if ker::native::device_runtime_dir().is_none() {
        return;
    }
    let t = Temp::new("train600");
    t.file(
        "train.ker",
        "@kernel\ntotal fn step(w: Tensor[F32, (Fin[16], Fin[16])], g: Tensor[F32, (Fin[16], Fin[16])]) -> Tensor[F32, (Fin[16], Fin[16])] {\n  w - g\n}\n\n\
         fn train(n: Int) -> Unit ! {Console, RuntimeStats, DeviceOpen, Throw[DeviceError]} {\n\
         \x20 let z: Tensor[Float, (Fin[16], Fin[16])] = tensor::zeros()\n\
         \x20 let w0 = tensor::cast_f32(z)\n\
         \x20 let g0 = tensor::cast_f32(z)\n\
         \x20 with gpu <- device::open(\"reference\")\n\
         \x20 let k = device::compile(gpu, step)\n\
         \x20 let g = device::to_device(gpu, g0)\n\
         \x20 var w = device::to_device(gpu, w0)\n\
         \x20 var i = 0\n\
         \x20 while i < n {\n    w = k(device::donate(w), g)\n    i = i + 1\n    if i == 100 {\n      runtime_stats::report(\"step100\")\n    }\n  }\n\
         \x20 runtime_stats::report(\"step600\")\n\
         \x20 println(show(tensor::reduce_sum(device::to_host(gpu, w))))\n\
         }\n\n\
         fn main() -> Unit ! {Console, RuntimeStats, DeviceOpen} {\n  handle { train(600) } {\n    throw(e) => println(\"error: {show(e)}\"),\n  }\n}\n",
    );
    let out = ok_out(&["run", "--native-only", "--stats", "train.ker"], &t.0);
    // `STATS device ...` follows the `STATS label=<l> ...` line it belongs to.
    let field = |line: &str, key: &str| -> i64 {
        line.split_whitespace().find_map(|kv| kv.strip_prefix(key)).and_then(|v| v.parse().ok()).unwrap_or_else(|| panic!("no `{key}` in {line}\n{out}"))
    };
    let mut label = String::new();
    let mut device: std::collections::BTreeMap<String, (i64, i64, i64)> = Default::default();
    let mut exit = None;
    for line in out.lines() {
        if let Some(rest) = line.strip_prefix("STATS label=") {
            label = rest.split_whitespace().next().unwrap().to_string();
            if label == "exit" {
                exit = Some(line.to_string());
            }
        } else if line.starts_with("STATS device ") {
            device.insert(label.clone(), (field(line, "live_bytes="), field(line, "donations="), field(line, "donation_misses=")));
        }
    }
    let (bytes100, don100, miss100) = device["step100"];
    let (bytes600, don600, miss600) = device["step600"];
    assert_eq!((don100, miss100), (100, 0), "{out}");
    assert_eq!((don600, miss600), (600, 0), "{out}");
    assert!(bytes600 <= bytes100, "device memory grew from {bytes100} to {bytes600} bytes:\n{out}");
    let exit = exit.unwrap_or_else(|| panic!("no exit stats:\n{out}"));
    assert_eq!(field(&exit, "live_bytes="), 0, "{exit}");
    assert_eq!(field(&exit, "device_live_bytes="), 0, "{exit}");
    assert_eq!(field(&exit, "device_donations="), 600, "{exit}");
    assert!(out.starts_with("0.0\n") || out.contains("\n0.0\n"), "{out}");
}

/// Item 1: `device::donate` is checked specially, so it is no value to
/// store or pass (`[x].map(device::donate)` would donate behind the
/// checker's back).
#[test]
fn device_donate_cannot_be_used_as_a_value() {
    rejects("fn main() -> Unit {\n  let f = device::donate\n}\n", "E_DEVICE_VALUE");
    rejects(
        "fn h() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"reference\")\n  let t: Tensor[F32, (Fin[2],)] = tensor::cast_f32(tensor::from_array([1.0, 2.0]))\n  let x = device::to_device(gpu, t)\n  let ys = [x].map(device::donate)\n  0\n}\n\nfn main() -> Unit {}\n",
        "E_DEVICE_VALUE",
    );
}

/// Item 8: an `Int` or `Bool` kernel parameter or result is a rank-0 `I64`
/// / `Bool` device tensor, on both backends.
#[test]
fn int_and_bool_kernel_scalars_are_rank_zero_device_tensors() {
    let t = Temp::new("intk");
    t.file(
        "intk.ker",
        "@kernel\ntotal fn shift(x: Tensor[F32, (Fin[3],)], k: Int) -> Tensor[F32, (Fin[3],)] {\n  x + tensor::cast_f32(tensor::full(k))\n}\n\n\
         @kernel\ntotal fn pick(c: Bool, a: Tensor[F32, (Fin[2],)], b: Tensor[F32, (Fin[2],)]) -> (Tensor[F32, (Fin[2],)], Bool, Int) {\n  (tensor::select(tensor::full(c), a, b), c, 7)\n}\n\n\
         fn run() -> Unit ! {Console, DeviceOpen, Throw[DeviceError]} {\n\
         \x20 let x: Tensor[F32, (Fin[3],)] = tensor::cast_f32(tensor::from_array([1.0, 2.0, 3.0]))\n\
         \x20 let a: Tensor[F32, (Fin[2],)] = tensor::cast_f32(tensor::from_array([1.0, 2.0]))\n\
         \x20 let b: Tensor[F32, (Fin[2],)] = tensor::cast_f32(tensor::from_array([5.0, 6.0]))\n\
         \x20 let k0: Tensor[Int, ()] = tensor::full(10)\n\
         \x20 let c0: Tensor[Bool, ()] = tensor::full(false)\n\
         \x20 with gpu <- device::open(\"reference\")\n\
         \x20 let ks = device::compile(gpu, shift)\n\
         \x20 let kp = device::compile(gpu, pick)\n\
         \x20 let y = ks(device::to_device(gpu, x), device::to_device(gpu, k0))\n\
         \x20 println(show(device::to_host(gpu, y)))\n\
         \x20 let (r, c, n) = kp(device::to_device(gpu, c0), device::to_device(gpu, a), device::to_device(gpu, b))\n\
         \x20 println(show(device::to_host(gpu, r)))\n\
         \x20 println(show(device::to_host(gpu, c)))\n\
         \x20 println(show(device::to_host(gpu, n)))\n\
         }\n\n\
         fn main() -> Unit ! {Console, DeviceOpen} {\n  handle { run() } {\n    throw(e) => println(\"error: {show(e)}\"),\n  }\n}\n",
    );
    on_both_backends(&t.0, "intk.ker", "tensor([11.0, 12.0, 13.0])\ntensor([5.0, 6.0])\ntensor(false)\ntensor(7)\n");
    // The exported module types the scalars as rank-0 `i64` / `i1`.
    let mlir = ok_out(&["build", "--emit-stablehlo", "intk.ker"], &t.0);
    assert!(mlir.contains("tensor<i64>") && mlir.contains("tensor<i1>"), "{mlir}");
}

#[test]
fn a_device_closure_cannot_escape_through_rows_shared_with_outer_closures() {
    const ROW: &str = "! {DeviceOpen, Throw[DeviceError]}";
    // 1. Returned closure unified with an outer closure previously called inside the scope.
    rejects(
        &format!(
            "fn main() -> Unit {ROW} {{\n  let g = fn() {{ \"a\" }}\n  let _esc = device::open(\"reference\", fn(gpu) {{\n    let _ = g()\n    if true {{ fn() {{ device::info(gpu) }} }} else {{ g }}\n  }})\n}}\n"
        ),
        "E_DEVICE_ESCAPE",
    );
    // 2. Stored into an outer `var` sharing the called closure's row variable.
    rejects(
        &format!(
            "fn main() -> Unit {ROW} {{\n  let g = fn() {{ \"a\" }}\n  var saved = g\n  device::open(\"reference\", fn(gpu) {{\n    let _ = g()\n    saved = fn() {{ device::info(gpu) }}\n  }})\n}}\n"
        ),
        "E_DEVICE_ESCAPE",
    );
    // 3. Passed to an enclosing unannotated handler after calling `g()`.
    rejects(
        &format!(
            "effect Stash[a] {{ stash(x: a) -> Unit }}\nfn main() -> Unit {ROW} {{\n  let g = fn() {{ \"a\" }}\n  handle {{\n    with gpu <- device::open(\"reference\")\n    let _ = g()\n    stash(if true {{ fn() {{ device::info(gpu) }} }} else {{ g }})\n  }} {{\n    stash(_) => resume(()),\n  }}\n}}\n"
        ),
        "E_DEVICE_ESCAPE",
    );
    // 4. Positive control: calling an outer closure inside `device::open` and again
    // outside it (without unifying it with any device closure) is valid.
    accepts(&format!(
        "fn main() -> Unit {ROW} {{\n  let g = fn() {{ \"a\" }}\n  let _ = device::open(\"reference\", fn(gpu) {{\n    let _ = g()\n    device::info(gpu)\n  }})\n  let _ = g()\n}}\n"
    ));
}

#[test]
fn a_device_session_escapes_through_the_types_of_what_leaves() {
    const ROW: &str = "! {DeviceOpen, Throw[DeviceError]}";
    // A closure that uses the session performs its label, so its type
    // mentions the session.
    rejects(
        &format!("fn main() -> Unit {ROW} {{\n  let _f = device::open(\"reference\", fn(gpu) {{ fn() {{ device::info(gpu) }} }})\n}}\n"),
        "E_DEVICE_ESCAPE",
    );
    rejects(
        &format!(
            "fn main() -> Unit {ROW} {{\n  let host: Tensor[Float, Fin[2]] = tensor::zeros()\n  let _f = device::open(\"reference\", fn(gpu) {{\n    let dt = device::to_device(gpu, host)\n    fn() {{ device::to_host(gpu, dt) }}\n  }})\n}}\n"
        ),
        "E_DEVICE_ESCAPE",
    );
    // One that only holds the session can't use it once the scope ends.
    accepts(&format!(
        "fn main() -> Unit {ROW} {{\n  let f = device::open(\"reference\", fn(gpu) {{ fn() {{ let _ = gpu; 42 }} }})\n  let _ = f()\n}}\n"
    ));
    // Returning `device::info(gpu)` and `device::to_host(gpu, dt)`
    //    (including under a shape-polymorphic function) stay accepted.
    accepts(&format!(
        "fn roundtrip(host: Tensor[Float, s]) -> Tensor[Float, s] {ROW} {{\n  device::open(\"reference\", fn(gpu) {{\n    let dt = device::to_device(gpu, host)\n    device::to_host(gpu, dt)\n  }})\n}}\n\
fn main() -> Unit {ROW} {{\n  let info = device::open(\"reference\", fn(gpu) {{ device::info(gpu) }})\n  let _ = info\n}}\n"
    ));
}

#[test]
fn test_device_key_tracks_device_open_inside_top_level_let() {
    // `device::open` inside a top-level
    // `let` closure must contribute its device pin digests and live-device
    // itest status to `test_device_key`.
    let t = Temp::new("let-device-key");
    let src = r#"let opener: () -> Int ! DeviceOpen = fn() {
  handle {
    with gpu <- device::open("metal")
    1
  } {
    throw(e) => 0,
  }
}

test "via_let" {
  let n = opener()
  assert(n >= 0)
}
"#;
    let file = t.file("m.ker", src);
    t.file("ker.caps", &pin_device(&t.0, "metal", METAL_MANIFEST, "metal:0"));
    let c = ker::driver::check_path(&file).unwrap();
    assert!(c.ok(), "{}", c.render());
    let (key, live) = test_device_key(&c, "via_let");
    assert!(live, "metal opened through top-level `let` must mark test as live itest");
    assert!(!key.is_empty(), "device key must include accelerator ABI");
}

#[test]
fn dead_trapping_tensor_ops_keep_their_guards_in_stablehlo_and_kernels() {
    let t = Temp::new("dead-traps");

    // 1. Dead `tensor::gather` OOB must keep its guard in StableHLO and trap on both backends.
    t.file(
        "dead_gather.ker",
        r#"@kernel
total fn dead_oob(t: Tensor[F32, (Fin[4], Fin[2])], ix: Tensor[Int, Fin[2]]) -> Tensor[F32, (Fin[4], Fin[2])] {
  let _g = tensor::gather(t, ix)
  t + t
}

fn main() -> Unit ! {Console, DeviceOpen, Throw[DeviceError]} {
  with gpu <- device::open("reference")
  let k = device::compile(gpu, dead_oob)
  let t: Tensor[F32, (Fin[4], Fin[2])] = tensor::ones()
  let ix: Tensor[Int, Fin[2]] = tensor::from_array([0, 99])
  let out = device::to_host(gpu, k(device::to_device(gpu, t), device::to_device(gpu, ix)))
  println("OUT=" ++ show(tensor::cast_f64(out)))
}
"#,
    );
    let mlir = ok_out(&["build", "--emit-stablehlo", "dead_gather.ker"], &t.0);
    assert!(
        mlir.contains("tensor<i1>"),
        "dead gather must keep its index-validity guard in StableHLO:\n{mlir}"
    );
    let ev = ker(&["run", "--eval", "dead_gather.ker"], &t.0);
    assert_eq!(ev.status.code(), Some(3), "eval should trap OOB:\n{:?}", text(&ev));
    let nat = ker(&["run", "--native-only", "--asan", "dead_gather.ker"], &t.0);
    assert_eq!(nat.status.code(), Some(3), "native reference device should trap OOB:\n{:?}", text(&nat));

    // 2. Dead `tensor::scatter_add` OOB must also keep its guard and trap on both backends.
    t.file(
        "dead_scatter.ker",
        r#"@kernel
total fn dead_scat(base: Tensor[F32, (Fin[4], Fin[2])], ix: Tensor[Int, Fin[2]], upd: Tensor[F32, (Fin[2], Fin[2])]) -> Tensor[F32, (Fin[4], Fin[2])] {
  let _s = tensor::scatter_add(base, ix, upd)
  base + base
}

fn main() -> Unit ! {Console, DeviceOpen, Throw[DeviceError]} {
  with gpu <- device::open("reference")
  let k = device::compile(gpu, dead_scat)
  let base: Tensor[F32, (Fin[4], Fin[2])] = tensor::ones()
  let ix: Tensor[Int, Fin[2]] = tensor::from_array([0, -1])
  let upd: Tensor[F32, (Fin[2], Fin[2])] = tensor::ones()
  let out = device::to_host(gpu, k(device::to_device(gpu, base), device::to_device(gpu, ix), device::to_device(gpu, upd)))
  println("OUT=" ++ show(tensor::cast_f64(out)))
}
"#,
    );
    let mlir_s = ok_out(&["build", "--emit-stablehlo", "dead_scatter.ker"], &t.0);
    assert!(
        mlir_s.contains("tensor<i1>"),
        "dead scatter_add must keep its index-validity guard in StableHLO:\n{mlir_s}"
    );
    let ev_s = ker(&["run", "--eval", "dead_scatter.ker"], &t.0);
    assert_eq!(ev_s.status.code(), Some(3), "eval scatter should trap OOB:\n{:?}", text(&ev_s));
    let nat_s = ker(&["run", "--native-only", "--asan", "dead_scatter.ker"], &t.0);
    assert_eq!(nat_s.status.code(), Some(3), "native reference scatter should trap OOB:\n{:?}", text(&nat_s));

    // 3. Dead `Tensor[Int]` overflow must still reject with E_STABLEHLO_UNSUPPORTED.
    t.file(
        "dead_int_ovf.ker",
        r#"@kernel
total fn dead_int_ovf(a: Tensor[Int, Fin[2]], b: Tensor[Int, Fin[2]], x: Tensor[F32, Fin[2]]) -> Tensor[F32, Fin[2]] {
  let _c = a + b
  x + x
}

fn main() -> Unit ! {Console, DeviceOpen, Throw[DeviceError]} {
  with gpu <- device::open("reference")
  let k = device::compile(gpu, dead_int_ovf)
  let a: Tensor[Int, Fin[2]] = tensor::from_array([9223372036854775807, 1])
  let b: Tensor[Int, Fin[2]] = tensor::from_array([1, 1])
  let x: Tensor[F32, Fin[2]] = tensor::ones()
  let out = device::to_host(gpu, k(device::to_device(gpu, a), device::to_device(gpu, b), device::to_device(gpu, x)))
  println("OUT=" ++ show(tensor::cast_f64(out)))
}
"#,
    );
    let emit_i = ker(&["build", "--emit-stablehlo", "--json", "dead_int_ovf.ker"], &t.0);
    let (io, ie) = text(&emit_i);
    assert!(!emit_i.status.success(), "dead int add must fail StableHLO export:\n{io}\n{ie}");
    assert!(
        io.contains("E_STABLEHLO_UNSUPPORTED") || ie.contains("E_STABLEHLO_UNSUPPORTED"),
        "expected E_STABLEHLO_UNSUPPORTED:\n{io}\n{ie}"
    );
    let nat_i = ker(&["run", "--native-only", "dead_int_ovf.ker"], &t.0);
    assert!(!nat_i.status.success(), "dead int add must fail device::compile natively:\n{:?}", text(&nat_i));
}

#[test]
fn empty_table_gather_stablehlo_validates_and_guards() {
    let t = Temp::new("empty-table-gather");

    // 1. Dead gather on empty `Fin[0]` table with empty `Fin[0]` indices: valid StableHLO, runs cleanly.
    t.file(
        "dead_empty_ok.ker",
        r#"@kernel
total fn f(t: Tensor[F32, (Fin[0], Fin[1])], i: Tensor[Int, Fin[0]], x: Tensor[F32, Fin[1]]) -> Tensor[F32, Fin[1]] {
  let _ = tensor::gather(t, i)
  x
}

fn main() -> Unit ! {Console, DeviceOpen, Throw[DeviceError]} {
  with gpu <- device::open("reference")
  let k = device::compile(gpu, f)
  let tbl: Tensor[F32, (Fin[0], Fin[1])] = tensor::zeros()
  let ids: Tensor[Int, Fin[0]] = tensor::zeros()
  let x: Tensor[F32, Fin[1]] = tensor::ones()
  let out = device::to_host(gpu, k(device::to_device(gpu, tbl), device::to_device(gpu, ids), device::to_device(gpu, x)))
  println(show(tensor::cast_f64(out)))
}
"#,
    );
    let mlir = ok_out(&["build", "--emit-stablehlo", "dead_empty_ok.ker"], &t.0);
    assert!(mlir.contains("tensor<i1>"), "expected guard:\n{mlir}");
    let ev = ker(&["run", "--eval", "dead_empty_ok.ker"], &t.0);
    assert_eq!(ev.status.code(), Some(0), "{:?}", text(&ev));
    let nat = ker(&["run", "--native-only", "--asan", "dead_empty_ok.ker"], &t.0);
    assert_eq!(nat.status.code(), Some(0), "{:?}", text(&nat));
    assert_eq!(text(&ev).0, text(&nat).0);
    assert_eq!(text(&ev).0.trim(), "tensor([1.0])");

    // 2. Dead gather on empty `Fin[0]` table with non-empty `Fin[1]` indices: valid StableHLO, traps OOB.
    t.file(
        "dead_empty_trap.ker",
        r#"@kernel
total fn f(t: Tensor[F32, (Fin[0], Fin[1])], i: Tensor[Int, Fin[1]], x: Tensor[F32, Fin[1]]) -> Tensor[F32, Fin[1]] {
  let _ = tensor::gather(t, i)
  x
}

fn main() -> Unit ! {Console, DeviceOpen, Throw[DeviceError]} {
  with gpu <- device::open("reference")
  let k = device::compile(gpu, f)
  let tbl: Tensor[F32, (Fin[0], Fin[1])] = tensor::zeros()
  let ids: Tensor[Int, Fin[1]] = tensor::zeros()
  let x: Tensor[F32, Fin[1]] = tensor::ones()
  let out = device::to_host(gpu, k(device::to_device(gpu, tbl), device::to_device(gpu, ids), device::to_device(gpu, x)))
  println(show(tensor::cast_f64(out)))
}
"#,
    );
    let _ = ok_out(&["build", "--emit-stablehlo", "dead_empty_trap.ker"], &t.0);
    let ev_t = ker(&["run", "--eval", "dead_empty_trap.ker"], &t.0);
    assert_eq!(ev_t.status.code(), Some(3), "eval should trap OOB:\n{:?}", text(&ev_t));
    let nat_t = ker(&["run", "--native-only", "--asan", "dead_empty_trap.ker"], &t.0);
    assert_eq!(nat_t.status.code(), Some(3), "native should trap OOB:\n{:?}", text(&nat_t));

    // 3. Live gather on empty `Fin[0]` table with empty `Fin[0]` indices: valid StableHLO and parity.
    t.file(
        "live_empty_ok.ker",
        r#"@kernel
total fn f(t: Tensor[F32, (Fin[0], Fin[1])], i: Tensor[Int, Fin[0]]) -> Tensor[F32, (Fin[0], Fin[1])] {
  tensor::gather(t, i)
}

fn main() -> Unit ! {Console, DeviceOpen, Throw[DeviceError]} {
  with gpu <- device::open("reference")
  let k = device::compile(gpu, f)
  let tbl: Tensor[F32, (Fin[0], Fin[1])] = tensor::zeros()
  let ids: Tensor[Int, Fin[0]] = tensor::zeros()
  let out = device::to_host(gpu, k(device::to_device(gpu, tbl), device::to_device(gpu, ids)))
  println(show(tensor::shape(out)))
}
"#,
    );
    let _ = ok_out(&["build", "--emit-stablehlo", "live_empty_ok.ker"], &t.0);
    let ev_l = ker(&["run", "--eval", "live_empty_ok.ker"], &t.0);
    assert_eq!(ev_l.status.code(), Some(0), "{:?}", text(&ev_l));
    let nat_l = ker(&["run", "--native-only", "--asan", "live_empty_ok.ker"], &t.0);
    assert_eq!(nat_l.status.code(), Some(0), "{:?}", text(&nat_l));
    assert_eq!(text(&ev_l).0, text(&nat_l).0);
}

/// The gradient of a strict sum never reads the sum, so it compiles; a kernel
/// that returns one needs the ordered reduction StableHLO lacks.
#[test]
fn the_gradient_of_a_loss_with_a_strict_sum_compiles_for_a_device() {
    let t = Temp::new("strict-sum-grad");
    let program = |kernel: &str, result: &str| {
        format!(
            "total fn loss(w: Tensor[F32, Fin[2]]) -> F32 {{ tensor::sum_strict(w * w) }}
fn go() ! {{Console, DeviceOpen, Throw[DeviceError]}} {{
  let w: Tensor[F32, Fin[2]] = tensor::cast_f32(tensor::from_array([2.0, -1.0]))
  with dev <- device::open(\"reference\")
  let k = device::compile(dev, {kernel})
  let {result} = k(device::to_device(dev, w))
  println(show(device::to_host(dev, r)))
}}
fn main() ! {{Console, DeviceOpen, Throw[DeviceError]}} {{ go() }}
"
        )
    };
    t.file("grad.ker", &program("ad::grad(loss)", "r"));
    t.file("live.ker", &program("ad::value_and_grad(loss)", "(r, _g)"));
    for backend in ["--eval", "--native-only"] {
        assert_eq!(ok_out(&["run", backend, "grad.ker"], &t.0), "tensor([4.0, -2.0])\n", "{backend}");
        let live = ker(&["run", backend, "live.ker"], &t.0);
        let (out, err) = text(&live);
        assert!(!live.status.success() && err.contains("E_KERNEL_STRICT_SUM"), "{backend}:\n{out}\n{err}");
    }
}
