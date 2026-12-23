//! Regression tests for broadcast adjoints and formatting during tracing.
use std::process::{Command, Output};

use ker::tensor::{DType, TensorVal};

fn ker(src: &str, args: &[&str]) -> Output {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("ker-audit-ad-{}-{id}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("main.ker"), src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_ker"))
        .current_dir(&dir)
        .args(args)
        .arg("main.ker")
        .output()
        .unwrap();
    let emitted = dir.join("kernel.mlir").exists();
    std::fs::remove_dir_all(dir).unwrap();
    assert!(!emitted, "failed export wrote a module");
    out
}

fn parity(src: &str, expected: &str) {
    for mode in ["--eval", "--native-only"] {
        let out = ker(src, &["run", mode]);
        assert!(out.status.success(), "{mode}: {out:?}");
        assert_eq!(String::from_utf8_lossy(&out.stdout), expected, "{mode}");
    }
}

#[test]
fn broadcast_adjoint_rounds_once_across_all_expanded_axes() {
    // In BF16, strict addition of 512 twos stalls at 512. For the first
    // F32 output, rounding after either axis loses a contribution.
    parity(
        r#"total fn loss(b: Tensor[BF16, Fin[1]]) -> BF16 {
  let y: Tensor[BF16, (Fin[512], Fin[1])] = tensor::broadcast(b)
  tensor::reduce_sum(y * y)
}
total fn weighted(b: Tensor[F32, (Fin[2], Fin[1])]) -> F32 {
  let w: Tensor[F32, (Fin[2], Fin[2], Fin[2])] = tensor::cast_f32(tensor::from_array([16777216.0, 1.0, 1.0, 2.0, 1.0, -16777216.0, 3.0, 4.0]))
  let y: Tensor[F32, (Fin[2], Fin[2], Fin[2])] = tensor::broadcast(b)
  tensor::reduce_sum(w * y * y)
}
@kernel
total fn grad(b: Tensor[F32, (Fin[2], Fin[1])]) -> Tensor[F32, (Fin[2], Fin[1])] { ad::grad(weighted)(b) }
fn reference(x: Tensor[F32, (Fin[2], Fin[1])]) ! {DeviceOpen, Throw[DeviceError], Console} {
  with cpu <- device::open("reference")
  let op = device::compile(cpu, grad)
  println(show(device::to_host(cpu, op(device::to_device(cpu, x)))))
}
fn main() ! {DeviceOpen, Console} {
  let b: Tensor[BF16, Fin[1]] = tensor::ones()
  println(show(ad::value_and_grad(loss)(b)))
  println(show(ad::jvp(loss, b, b)))
  let x: Tensor[F32, (Fin[2], Fin[1])] = tensor::ones()
  println(show(grad(x)))
  handle { reference(x) } { throw(e) => println(show(e)), }
  let v: Tensor[F32, Fin[3]] = tensor::cast_f32(tensor::from_array([16777216.0, 1.0, -16777216.0]))
  println(show(tensor::sum_strict(v)))
}
"#,
        "(512.0, tensor([1024.0]))\n(512.0, 1024.0)\ntensor([[4.0], [20.0]])\ntensor([[4.0], [20.0]])\n0.0\n",
    );
}

#[test]
fn unbroadcast_uses_the_pairwise_tree_and_keeps_checked_integers() {
    let t = TensorVal::from_f64(&[2, 3], vec![1e16, 0.0, 0.0, -1e16, 1.0, 1.0]).unwrap();
    assert_eq!(t.unbroadcast_to(&[]).unwrap().f64_data().unwrap(), &[0.0]);
    assert_eq!(t.sum_strict().unwrap().f64_data().unwrap(), &[2.0]);
    let empty = TensorVal::zeros(DType::F16, &[0, 2]).unwrap();
    assert_eq!(
        empty.unbroadcast_to(&[2]).unwrap().f64_data().unwrap(),
        &[0.0, 0.0]
    );
    let ints = TensorVal::from_i32(&[3], vec![i32::MAX, 1, -1]).unwrap();
    assert_eq!(
        ints.unbroadcast_to(&[]).unwrap_err().code(),
        "E_TENSOR_OVERFLOW"
    );
}

#[test]
fn nested_formatting_cannot_choose_a_branch_during_ad() {
    for (text, call) in [
        ("show([x])", "ad::value_and_grad(f)(-2.0)"),
        (r#""{[Some((x, x))]}""#, "ad::jvp(f, -2.0, 1.0)"),
        (r#""{[x]:>10}""#, "ad::vjp(f, -2.0, 1.0)"),
    ] {
        let src = format!(
            r#"total fn f(x: Float) -> Float {{
  if str::contains({text}, "-") {{ x * x }} else {{ x + 1.0 }}
}}
fn main() ! Console {{ println(show({call})) }}
"#
        );
        for mode in ["--eval", "--native-only"] {
            let out = ker(&src, &["run", mode]);
            assert_eq!(out.status.code(), Some(1), "{mode}: {out:?}");
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(
                err.contains("AD UNSUPPORTED") && err.contains("traced value"),
                "{err}"
            );
        }
    }
}

#[test]
fn nested_show_runs_normally_but_cannot_specialize_a_kernel() {
    let src = r#"@kernel
total fn f(x: Tensor[Float, Fin[1]]) -> Tensor[Float, Fin[1]] {
  if str::contains(show([x[0]]), "-") { x * x } else { x + tensor::ones() }
}
total fn constant(x: Float) -> Float {
  if show([1]) == "[1]" { x * x } else { x }
}
fn main() ! Console {
  println(show(f(tensor::full(-2.0))))
  println(show(ad::grad(constant)(2.0)))
}
"#;
    parity(src, "tensor([4.0])\n4.0\n");
    let out = ker(
        src,
        &["build", "--emit-stablehlo", "--json", "-o", "kernel.mlir"],
    );
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let report = String::from_utf8_lossy(&out.stdout);
    assert!(
        report.contains("E_STABLEHLO_UNSUPPORTED") && report.contains("traced value"),
        "{report}"
    );
}

#[test]
fn half_layernorm_host_and_reference_match_the_rounded_derivative() {
    // For [a,-a] and eps=64, y0=a/sqrt(a²+64), dy0/dx0=32/(a²+64)^(3/2).
    parity(
        r#"@kernel
total fn norm(x: Tensor[F16, Fin[2]]) -> Tensor[F16, Fin[2]] {
  let ep: Tensor[F16, Fin[1]] = tensor::cast_f16(tensor::full(64.0))
  let gamma: Tensor[F16, Fin[2]] = tensor::ones()
  tensor::layernorm(x, gamma, tensor::zeros(), ep[0])
}
total fn loss(x: Tensor[F16, Fin[2]]) -> F16 { norm(x)[0] }
@kernel
total fn grad(x: Tensor[F16, Fin[2]]) -> Tensor[F16, Fin[2]] { ad::grad(loss)(x) }
fn reference(x: Tensor[F16, Fin[2]]) ! {DeviceOpen, Throw[DeviceError], Console} {
  with cpu <- device::open("reference")
  let f = device::compile(cpu, norm)
  let g = device::compile(cpu, grad)
  let dx = device::to_device(cpu, x)
  println(show(device::to_host(cpu, f(dx))))
  println(show(device::to_host(cpu, g(dx))))
}
fn main() ! {DeviceOpen, Console} {
  let x: Tensor[F16, Fin[2]] = tensor::cast_f16(tensor::from_array([200.0, -200.0]))
  let v: Tensor[F16, Fin[2]] = tensor::cast_f16(tensor::from_array([1.0, 0.0]))
  println(show(norm(x)))
  println(show(grad(x)))
  println(show(ad::jvp(norm, x, v)))
  handle { reference(x) } { throw(e) => println(show(e)), }
}
"#,
        "tensor([0.99902344, -0.99902344])\ntensor([3.993511e-6, -3.993511e-6])\n(tensor([0.99902344, -0.99902344]), tensor([3.993511e-6, -3.993511e-6]))\ntensor([0.99902344, -0.99902344])\ntensor([3.993511e-6, -3.993511e-6])\n",
    );
}

#[test]
fn negative_zero_broadcast_gradient_survives_device_reduction() {
    // Equality merges the two zeros. Rendering observes their sign.
    parity(
        r#"total fn loss(b: Tensor[Float, Fin[1]]) -> Float {
  let w: Tensor[Float, (Fin[5], Fin[1])] = tensor::ones()
  let bb: Tensor[Float, (Fin[5], Fin[1])] = tensor::broadcast(b)
  tensor::reduce_sum(bb * bb)
}
@kernel
total fn grad(b: Tensor[Float, Fin[1]]) -> Tensor[Float, Fin[1]] { ad::grad(loss)(b) }
fn run_ref(x: Tensor[Float, Fin[1]]) ! {DeviceOpen, Throw[DeviceError],Console} {
  with cpu <- device::open("reference")
  let op = device::compile(cpu, grad)
  let dx = device::to_device(cpu, x)
  println(show(device::to_host(cpu, op(dx))))
}
fn main() ! {DeviceOpen,Console} {
  let x: Tensor[Float, Fin[1]] = tensor::full(-0.0)
  println(show(ad::value_and_grad(loss)(x)))
  println(show(ad::jvp(loss, x, x)))
  println(show(grad(x)))
  handle { run_ref(x) } { throw(e) => println(show(e)), }
}
"#,
        "(0.0, tensor([-0.0]))\n(0.0, 0.0)\ntensor([-0.0])\ntensor([-0.0])\n",
    );
}

#[test]
fn half_layernorm_matches_wide_jacobian_including_affine_terms() {
    use ker::tensor::{ad, DiffGraph};
    for (dt, a) in [(DType::F16, 200.0), (DType::BF16, 2.0_f64.powi(70))] {
        let packed = |v: Vec<f64>| TensorVal::from_f64_as(dt, &[3], v).unwrap();
        let args = [
            packed(vec![a, -a, 0.0]),
            packed(vec![1.5, -2.0, 0.5]),
            packed(vec![0.25, 0.5, -0.25]),
        ];
        let v = [
            packed(vec![1.0, 3.0, 2.5]),
            packed(vec![0.25, -1.0, 1.0]),
            packed(vec![-1.0, 2.0, 3.0]),
        ];
        let w = packed(vec![3.0, 1.0, -2.0]);
        let [x, gamma, beta] = args.each_ref().map(|t| t.to_f64_vec());
        let [dx, dg, db] = v.each_ref().map(|t| t.to_f64_vec());
        let ct = w.to_f64_vec();
        let den = (2.0 * a * a / 3.0 + 1.0).sqrt();
        let h = |i: usize| x[i] / den;
        // Form the full Jacobian explicitly, independently of the AD rules.
        let jac = |i: usize, j: usize| {
            let delta = if i == j { 1.0 } else { 0.0 };
            gamma[i] / den * (delta - (1.0 + h(i) * h(j)) / 3.0)
        };
        let mut g = DiffGraph::new("ln");
        let [xi, gi, bi] = ["x", "g", "b"].map(|name| g.input(name, dt, &[3]));
        let y = g.layernorm(xi, gi, bi, 1.0).unwrap();
        g.set_outputs(&[y]).unwrap();
        let (p, t) = ad::jvp(&g, &args, &v).unwrap();
        let (_, r) = ad::vjp(&g, &args, &[w]).unwrap();
        let expected = packed((0..3).map(|i| gamma[i] * h(i) + beta[i]).collect());
        assert_eq!(args[0].layernorm(1.0, Some(&args[1]), Some(&args[2])).unwrap(), expected);
        assert_eq!(p[0], expected);
        assert_eq!(t[0], packed((0..3).map(|i| {
            (0..3).map(|j| jac(i, j) * dx[j]).sum::<f64>() + h(i) * dg[i] + db[i]
        }).collect()));
        assert_eq!(r[0], packed((0..3).map(|j| (0..3).map(|i| ct[i] * jac(i, j)).sum()).collect()));
        assert_eq!(r[1], packed((0..3).map(|i| ct[i] * h(i)).collect()));
        assert_eq!(r[2], packed(ct));
    }
}

#[test]
fn bf16_layernorm_scales_rows_independently_and_preserves_epsilon() {
    // Squaring the first row overflows F32. Even summing the second
    // overflows, but its first-output derivative is [2,-1,-1]/3.
    let y = "tensor([[1.2265625, -1.2265625, 0.0], [0.0, 0.0, 0.0], [0.7734375, -0.7734375, 0.0]])";
    let dx = "tensor([[2.0497762e-26, 2.0497762e-26, -4.0995524e-26], [0.66796875, -0.33398438, -0.33398438], [0.36132813, -0.103515625, -0.2578125]])";
    parity(
        r#"@kernel
total fn ln(x: Tensor[BF16, (Fin[3], Fin[3])]) -> Tensor[BF16, (Fin[3], Fin[3])] {
  let eps: Tensor[BF16, Fin[1]] = tensor::cast_bf16(tensor::full(1.0))
  let g: Tensor[BF16, Fin[3]] = tensor::ones()
  tensor::layernorm(x, g, tensor::zeros(), eps[0])
}
total fn loss(x: Tensor[BF16, (Fin[3], Fin[3])]) -> BF16 {
  let y = ln(x)
  let first: Tensor[BF16, (Fin[3], Fin[1])] = tensor::slice(y, [0, 0], [3, 1])
  tensor::reduce_sum(first)
}
@kernel
total fn grad(x: Tensor[BF16, (Fin[3], Fin[3])]) -> Tensor[BF16, (Fin[3], Fin[3])] { ad::grad(loss)(x) }
fn run() ! {DeviceOpen, Console, Throw[DeviceError]} {
  let x: Tensor[BF16, (Fin[3], Fin[3])] = tensor::cast_bf16(tensor::from_array([
    1e25, -1e25, 0.0, 3e38, 3e38, 3e38, 1.0, -1.0, 0.0,
  ]))
  println(show(ln(x)))
  println(show(grad(x)))
  with cpu <- device::open("reference")
  let f = device::compile(cpu, ln)
  let g = device::compile(cpu, grad)
  let dx = device::to_device(cpu, x)
  println(show(device::to_host(cpu, f(dx))))
  println(show(device::to_host(cpu, g(dx))))
}
fn main() ! {DeviceOpen, Console} {
  handle { run() } { throw(e) => println(show(e)), }
}
"#,
        &format!("{y}\n{dx}\n{y}\n{dx}\n"),
    );
}

#[test]
fn vjp_on_half_precision_lambda_local_and_wrapper_preserves_dtype() {
    // Lifted lambdas, local fns, and value wrappers must record
    // half-precision return scalars in FnHalf so ad::vjp builds an F16/BF16
    // cotangent graph rather than erasing the return type to F32.
    parity(
        r#"total fn vjp_f16_lambda(x: Tensor[F16, Fin[1]]) -> Tensor[F16, Fin[1]] {
  let (_, g) = ad::vjp(fn(y: Tensor[F16, Fin[1]]) { y[0] }, x, x[0])
  g + x
}

total fn vjp_bf16_local(x: Tensor[BF16, Fin[2]]) -> Tensor[BF16, Fin[2]] {
  total fn pick(y: Tensor[BF16, Fin[2]]) -> BF16 { tensor::sum_strict(y * y) }
  let (_, g) = ad::vjp(pick, x, x[0])
  g + x
}

total fn vjp_f16_wrapper(x: Tensor[F16, Fin[2]]) -> Tensor[F16, Fin[2]] {
  let (_, g) = ad::vjp(tensor::sum_strict, x, x[0])
  g + x
}

fn main() ! Console {
  let x16: Tensor[F16, Fin[1]] = tensor::ones()
  let xbf: Tensor[BF16, Fin[2]] = tensor::ones()
  let x16_2: Tensor[F16, Fin[2]] = tensor::ones()
  println(show(vjp_f16_lambda(x16)))
  println(show(vjp_bf16_local(xbf)))
  println(show(vjp_f16_wrapper(x16_2)))
}
"#,
        "tensor([2.0])\ntensor([3.0, 3.0])\ntensor([2.0, 2.0])\n",
    );
}
