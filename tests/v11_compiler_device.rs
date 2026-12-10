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

const METAL_MANIFEST: &str = "[accel]\nname = \"metal\"\nabi = 1\ndtypes = [\"f32\", \"f16\", \"bf16\", \"i64\", \"i32\", \"bool\"]\nnumerics = \"no fast-math; f32 accumulation\"\nacc_f16 = \"f32\"\nacc_bf16 = \"f32\"\n";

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
    t.file("trainer/ker.toml", &manifest("trainer", &[]));
    t.file("trainer/src/lib.ker", TRAINER_LIB);
    t.file("app/ker.toml", &manifest("app", &[("trainer", "../trainer")]));
    t.file("app/src/main.ker", APP_MAIN);
    let pin = pin_device(&t.path("app"), "metal", METAL_MANIFEST, "metal:0");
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
    let src = format!(
        "{}{}{}test \"on the oracle\" {{\n  let n = on_reference()\n}}\n\ntest \"on metal\" {{\n  let n = on_metal()\n}}\n\ntest \"on cpu\" {{\n  let n = on_cpu()\n}}\n\ntest \"plain\" {{\n  let n = 1\n}}\n",
        open("on_reference", "reference"),
        open("on_metal", "metal"),
        open("on_cpu", "cpu"),
    );
    let file = t.file("k.ker", &src);
    let metal = pin_device(&t.0, "metal", METAL_MANIFEST, "metal:0");
    let cpu = pin_device(&t.0, "cpu", METAL_MANIFEST, "pjrt:cpu_ref");
    t.file("ker.caps", &format!("{metal}\n{cpu}"));
    let c = ker::driver::check_path(&file).unwrap();
    assert!(c.ok(), "{}", c.render());
    let key = |name: &str| {
        let d = c.resolved.defs.iter().find(|d| d.name == name).unwrap_or_else(|| panic!("no {name}"));
        ker::device_checks::test_device_key(&c.resolved, d.id, &c.device_pins)
    };
    assert_eq!(key("on the oracle"), (vec!["accel_abi_version=1".to_string(), "device:reference:builtin".to_string()], false));
    let (k, live) = key("on metal");
    assert!(live, "a test on a live device is an itest");
    assert_eq!(k[0], "accel_abi_version=1");
    let (k, live) = key("on cpu");
    assert!(!live, "the PJRT CPU reference is deterministic");
    let joined = k.join("\n");
    assert!(joined.contains("accel_abi_version=1") && joined.contains(&sha(&plugin_bytes("cpu"))) && joined.contains(&sha(METAL_MANIFEST.as_bytes())), "{joined}");
    assert_eq!(key("plain"), (Vec::new(), false));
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