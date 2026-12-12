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
