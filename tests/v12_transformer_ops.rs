use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const KER: &str = env!("CARGO_BIN_EXE_ker");
static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new(source: &str) -> Self {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("v12-ops-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("main.ker"), source).unwrap();
        Self(dir)
    }

    fn ker(&self, args: &[&str]) -> Output {
        Command::new(KER)
            .current_dir(&self.0)
            .args(args)
            .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1")
            .env("UBSAN_OPTIONS", "halt_on_error=1")
            .env(
                "KER_CACHE_DIR",
                Path::new(env!("CARGO_MANIFEST_DIR")).join("target/v12-ops-cache"),
            )
            .env_remove("KER_TARGET_DIR")
            .output()
            .unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn success(output: &Output) -> String {
    assert!(
        output.status.success(),
        "{:?}\n{}\n{}",
        output.status,
        stdout(output),
        stderr(output)
    );
    stdout(output)
}

fn program_output(stdout: &str) -> String {
    stdout
        .lines()
        .filter(|line| !line.starts_with("STATS "))
        .collect::<Vec<_>>()
        .join("\n")
}

fn empty_heap(output: &Output) {
    let err = stderr(output);
    for diagnostic in [
        "AddressSanitizer",
        "UndefinedBehaviorSanitizer",
        "runtime error:",
    ] {
        assert!(!err.contains(diagnostic), "{err}");
    }
    let out = stdout(output);
    let exit = out
        .lines()
        .find(|line| line.starts_with("STATS label=exit "))
        .unwrap_or_else(|| panic!("{out}\n{err}"));
    assert!(
        exit.split_whitespace().any(|part| part == "live_bytes=0"),
        "{exit}"
    );
}

fn parity(fixture: &Fixture) -> String {
    let eval = success(&fixture.ker(&["run", "--eval", "main.ker"]));
    let native = fixture.ker(&["run", "--native-only", "--asan", "--stats", "main.ker"]);
    let native_out = success(&native);
    empty_heap(&native);
    assert_eq!(program_output(&eval), program_output(&native_out));
    program_output(&eval)
}

#[test]
fn permute_and_slice_respect_row_major_axes() {
    let fixture = Fixture::new(
        r#"
fn main() ! Console {
  let m: Tensor[Int, (Fin[2], Fin[3])] = tensor::from_array([0,1,2,3,4,5])
  let mt: Tensor[Int, (Fin[3], Fin[2])] = tensor::permute(m, [1,0])
  let c: Tensor[Int, (Fin[2], Fin[1])] = tensor::slice(m, [0,1], [2,1])
  let qkv: Tensor[Int, (Fin[1], Fin[4], Fin[12])] = tensor::from_array([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47])
  let q: Tensor[Int, (Fin[1], Fin[4], Fin[4])] = tensor::slice(qkv, [0,0,0], [1,4,4])
  let k: Tensor[Int, (Fin[1], Fin[4], Fin[4])] = tensor::slice(qkv, [0,0,4], [1,4,4])
  let v: Tensor[Int, (Fin[1], Fin[4], Fin[4])] = tensor::slice(qkv, [0,0,8], [1,4,4])
  let logits: Tensor[Int, (Fin[1], Fin[4], Fin[8])] = tensor::from_array([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31])
  let last: Tensor[Int, (Fin[1], Fin[1], Fin[8])] = tensor::slice(logits, [0,3,0], [1,1,8])
  let last_t: Tensor[Int, (Fin[8], Fin[1], Fin[1])] = tensor::permute(last, [2,0,1])
  let bt: Tensor[Int, (Fin[1], Fin[2], Fin[3], Fin[2])] = tensor::from_array([0,1,2,3,4,5,6,7,8,9,10,11])
  let bh: Tensor[Int, (Fin[1], Fin[3], Fin[2], Fin[2])] = tensor::permute(bt, [0,2,1,3])
  let back: Tensor[Int, (Fin[1], Fin[2], Fin[3], Fin[2])] = tensor::permute(bh, [0,2,1,3])
  println(show(tensor::to_array(mt)))
  println(show(tensor::to_array(c)))
  println(show(tensor::to_array(q)))
  println(show(tensor::to_array(k)))
  println(show(tensor::to_array(v)))
  println(show(tensor::to_array(last_t)))
  println(show(tensor::to_array(bh)))
  println(show(back == bt))
}
"#,
    );
    assert_eq!(
        parity(&fixture),
        concat!(
            "[0, 3, 1, 4, 2, 5]\n[1, 4]\n",
            "[0, 1, 2, 3, 12, 13, 14, 15, 24, 25, 26, 27, 36, 37, 38, 39]\n",
            "[4, 5, 6, 7, 16, 17, 18, 19, 28, 29, 30, 31, 40, 41, 42, 43]\n",
            "[8, 9, 10, 11, 20, 21, 22, 23, 32, 33, 34, 35, 44, 45, 46, 47]\n",
            "[24, 25, 26, 27, 28, 29, 30, 31]\n",
            "[0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11]\ntrue"
        )
    );
}

#[test]
fn directory_reads_are_binary_scoped_and_replayable() {
    let fixture = Fixture::new(
        r#"
fn dump(r: Result[Bytes, IoError]) ! Console {
  match r {
    Ok(b) => println(show(bytes::to_array(b))),
    Err(e) => println(show(e.kind())),
  }
}

fn main() ! {Console, FS, Throw[IoError]} {
  with rd <- fs::open_read_dir("data")
  dump(rd.read_bytes_at("weights"))
  dump(rd.read_range_at("weights", 1, 2))
  dump(rd.read_range_at("weights", 4, 0))
  dump(rd.read_range_at("weights", 2, 2))
  dump(rd.read_range_at("weights", 3, 2))
  dump(rd.read_range_at("weights", -1, 0))
  dump(rd.read_range_at("weights", 0, -1))
  dump(rd.read_range_at("weights", 9223372036854775807, 9223372036854775807))
  dump(rd.read_bytes_at("other"))
  dump(rd.read_range_at("other", 0, 0))
  dump(rd.read_range_at("../outside", 0, 0))
}
"#,
    );
    std::fs::create_dir(fixture.0.join("data")).unwrap();
    std::fs::write(fixture.0.join("data/weights"), [0, 255, 128, 1]).unwrap();
    std::fs::write(fixture.0.join("outside"), [99]).unwrap();
    std::os::unix::fs::symlink("../outside", fixture.0.join("data/other")).unwrap();

    let expected = "[0, 255, 128, 1]\n[255, 128]\n[]\n[128, 1]\nInvalidInput\nInvalidInput\nInvalidInput\nInvalidInput\nPathEscape\nPathEscape\nPathEscape";
    assert_eq!(parity(&fixture), expected);
    assert_eq!(
        program_output(&success(&fixture.ker(&[
            "run",
            "--eval",
            "--record",
            "trace.json",
            "main.ker"
        ]))),
        expected
    );
    let trace = std::fs::read_to_string(fixture.0.join("trace.json")).unwrap();
    for needle in ["DirReadBytesAt", "DirReadRangeAt", "00ff8001", "ff80"] {
        assert!(trace.contains(needle), "{needle} missing from trace");
    }
    std::fs::remove_file(fixture.0.join("data/weights")).unwrap();
    assert_eq!(
        program_output(&success(&fixture.ker(&[
            "run",
            "--eval",
            "--replay",
            "trace.json",
            "main.ker"
        ]))),
        expected
    );
}

#[test]
fn bytes_get_and_slice_are_bounds_checked() {
    let fixture = Fixture::new(
        r#"
use std::bytes

fn main() ! Console {
  let b = match bytes::from_array([255, 0, 128]) { Some(b) => b, None => bytes::from_string("") }
  println(show(len(b)))
  println(show((bytes::get(b, 0), bytes::get(b, 1), bytes::get(b, -1), bytes::get(b, 3))))
  let part = match bytes::slice(b, 1, 2) { Some(b) => b, None => bytes::from_string("") }
  println(show(bytes::to_array(part)))
  println(show(bytes::slice(b, 3, 0) == Some(bytes::from_string(""))))
  println(show((bytes::slice(b, -1, 0) == None, bytes::slice(b, 0, -1) == None, bytes::slice(b, 4, 0) == None, bytes::slice(b, 1, 9223372036854775807) == None)))
}
"#,
    );
    assert_eq!(
        parity(&fixture),
        "3\n(Some(255), Some(0), None, None)\n[0, 128]\ntrue\n(true, true, true, true)"
    );
}

#[test]
fn tensor_wire_format_preserves_all_seven_dtypes() {
    let cases: [(&str, &[u8]); 7] = [
        (
            "Float",
            &[0, 0, 0, 0, 0, 0, 0, 128, 123, 0, 0, 0, 0, 0, 240, 127],
        ),
        ("F32", &[0, 0, 0, 128, 123, 0, 128, 127]),
        ("F16", &[0, 128, 123, 124]),
        ("BF16", &[0, 128, 133, 127]),
        (
            "Int",
            &[
                254, 255, 255, 255, 255, 255, 255, 255, 8, 7, 6, 5, 4, 3, 2, 1,
            ],
        ),
        ("I32", &[254, 255, 255, 255, 4, 3, 2, 1]),
        ("Bool", &[0, 1]),
    ];
    let mut source = String::from(
        r#"
fn bytes(xs: Array[Int]) -> Bytes {
  match bytes::from_array(xs) { Some(b) => b, None => bytes::from_string("") }
}

fn main() ! Console {
"#,
    );
    for (i, (dtype, raw)) in cases.iter().enumerate() {
        source.push_str(&format!(
            "  let b{i} = bytes({raw:?})\n  let t{i}: Tensor[{dtype}, Fin[2]] = tensor::from_bytes(b{i})\n  println(show(tensor::to_bytes(t{i}) == b{i}))\n"
        ));
    }
    source.push_str(
        r#"
  println(show(tensor::to_array(t4)))
  println(show(tensor::to_array(t6)))
  let z: Tensor[Float, Fin[0]] = tensor::from_bytes(bytes::from_string(""))
  println(show(len(tensor::to_bytes(z))))
  let f: Tensor[F16, (Fin[2], Fin[2])] = tensor::from_bytes(bytes([0, 128, 1, 124, 0, 60, 13, 126]))
  let p: Tensor[F16, (Fin[2], Fin[2])] = tensor::permute(f, [1, 0])
  let w: Tensor[F16, (Fin[2], Fin[1])] = tensor::slice(p, [0, 1], [2, 1])
  println(show(bytes::to_array(tensor::to_bytes(p))))
  println(show(bytes::to_array(tensor::to_bytes(w))))
}
"#,
    );
    assert_eq!(
        parity(&Fixture::new(&source)),
        "true\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue\n[-2, 72623859790382856]\n[false, true]\n0\n[0, 128, 0, 60, 1, 124, 13, 126]\n[0, 60, 13, 126]"
    );
}

#[test]
fn rejects_static_shape_and_bounds_errors() {
    for (result, call) in [
        ("(Fin[2], Fin[3])", "tensor::permute(x, [1, 0])"),
        ("(Fin[3], Fin[2])", "tensor::permute(x, [0, 0])"),
        ("(Fin[3], Fin[2])", "tensor::permute(x, [-1, 0])"),
        ("(Fin[3], Fin[2])", "tensor::permute(x, [1])"),
        ("Fin[6]", "tensor::permute(x, [1, 0])"),
        ("(Fin[2], Fin[2])", "tensor::slice(x, [0, 0], [2, 1])"),
        ("(Fin[2], Fin[2])", "tensor::slice(x, [0, 2], [2, 2])"),
        ("(Fin[2], Fin[2])", "tensor::slice(x, [0, -1], [2, 2])"),
        ("(Fin[2], Fin[2])", "tensor::slice(x, [0, 0], [2, -1])"),
        ("(Fin[2], Fin[2])", "tensor::slice(x, [0], [2, 2])"),
        ("(Fin[2], Fin[2])", "tensor::slice(x, [0, 0], [2])"),
        ("Fin[4]", "tensor::slice(x, [0, 0], [2, 2])"),
    ] {
        let source = format!(
            "fn f(x: Tensor[Int, (Fin[2], Fin[3])]) -> Tensor[Int, {result}] {{ {call} }}\n\
             fn main() ! Console {{ println(show(f(tensor::zeros()))) }}"
        );
        let checked = ker::driver::check_str("shape.ker", &source);
        if call.starts_with("tensor::slice") {
            assert!(
                checked.diagnostics.iter().any(|d| d.code == "E_TYPE_MISMATCH" && d.message.contains("tensor::slice")),
                "{call}: {}", checked.render()
            );
            continue;
        }
        assert!(checked.ok(), "{call}: {}", checked.render());
        let diagnostics = ker::lower::lower_program(&checked)
            .err()
            .unwrap_or_else(|| panic!("{call} was accepted"));
        assert!(
            diagnostics.iter().any(|d| d.code == "E_TYPE_MISMATCH"),
            "{call}: {diagnostics:?}"
        );
    }
}

fn trap_both(source: &str, code: &str) {
    let fixture = Fixture::new(source);
    for flags in [
        &["run", "--eval"][..],
        &["run", "--native-only", "--asan", "--stats"][..],
    ] {
        let output = fixture.ker(&[flags, &["main.ker"]].concat());
        assert_eq!(
            output.status.code(),
            Some(3),
            "{:?}\n{}\n{}",
            flags,
            stdout(&output),
            stderr(&output)
        );
        assert!(
            stderr(&output).contains(code),
            "{:?}\n{}",
            flags,
            stderr(&output)
        );
        if flags.contains(&"--native-only") {
            empty_heap(&output);
        }
    }
}

#[test]
fn dynamic_shapes_and_invalid_wire_values_trap() {
    trap_both(
        r#"
fn main() ! Console {
  let x: Tensor[Int, (Fin[2], Fin[3])] = tensor::zeros()
  var axes = [1, 0]
  axes = [0, 1]
  let p: Tensor[Int, (Fin[3], Fin[2])] = tensor::permute(x, axes)
  println(show(p))
}
"#,
        "E_TENSOR_SHAPE",
    );
    for (params, expr, arg) in [
        ("perm: Array[Int]", "tensor::permute(x, perm)", "[0, 1]"),
        (
            "lens: Array[Int]",
            "tensor::slice(x, [0, 0], lens)",
            "[1, 1]",
        ),
    ] {
        let source = format!(
            r#"
fn rearrange(x: Tensor[Int, (Fin[2], Fin[3])], {params}) -> Tensor[Int, (Fin[2], Fin[2])] {{ {expr} }}
fn main() ! Console {{ println(show(rearrange(tensor::zeros(), {arg}))) }}
"#
        );
        trap_both(&source, "E_TENSOR_SHAPE");
    }
    for (dtype, input) in [
        ("I32", "bytes::from_string(\"X\")"),
        (
            "Bool",
            "match bytes::from_array([2]) { Some(b) => b, None => bytes::from_string(\"\") }",
        ),
    ] {
        let source = format!(
            r#"
fn main() ! Console {{
  let bad: Tensor[{dtype}, Fin[1]] = tensor::from_bytes({input})
  println(show(bad))
}}
"#
        );
        trap_both(&source, "E_TENSOR_SHAPE");
    }
}

#[test]
fn tensor_wire_conversion_is_rejected_during_tracing() {
    for (source, code, name) in [
        (
            r#"
@kernel
total fn f(x: Tensor[F32, Fin[1]]) -> Tensor[F32, Fin[1]] {
  let y: Tensor[F32, Fin[1]] = tensor::from_bytes(bytes::from_string("abcd"))
  x + y
}
fn main() {}
"#,
            "E_STABLEHLO_UNSUPPORTED",
            "from_bytes",
        ),
        (
            r#"
@kernel
total fn f(x: Tensor[F32, Fin[1]]) -> Tensor[F32, Fin[1]] {
  if len(tensor::to_bytes(x)) > 0 { x } else { tensor::zeros() }
}
fn main() {}
"#,
            "E_STABLEHLO_UNSUPPORTED",
            "to_bytes",
        ),
        (
            r#"
total fn loss(x: Tensor[Float, Fin[1]]) -> Float {
  to_float(len(tensor::to_bytes(x)))
}
fn main() ! Console {
  println(show(ad::value_and_grad(loss)(tensor::ones())))
}
"#,
            "E_AD_UNSUPPORTED",
            "to_bytes",
        ),
    ] {
        let fixture = Fixture::new(source);
        let output = if code == "E_STABLEHLO_UNSUPPORTED" {
            fixture.ker(&[
                "build",
                "--emit-stablehlo",
                "-o",
                "kernels.mlir",
                "main.ker",
            ])
        } else {
            fixture.ker(&["run", "--eval", "main.ker"])
        };
        let diagnostic = stderr(&output);
        let code = code.trim_start_matches("E_").replace('_', " ");
        assert!(
            !output.status.success() && diagnostic.contains(&code) && diagnostic.contains(name),
            "{diagnostic}"
        );
    }
}

#[test]
fn permute_slice_grad_matches_finite_differences() {
    let source = r#"
total fn loss(x: Tensor[Float, (Fin[2], Fin[3])]) -> Float {
  let p: Tensor[Float, (Fin[3], Fin[2])] = tensor::permute(x, [1, 0])
  let w: Tensor[Float, (Fin[2], Fin[2])] = tensor::slice(p, [1, 0], [2, 2])
  let weights: Tensor[Float, (Fin[2], Fin[2])] = tensor::from_array([1.0, -2.0, 3.0, -4.0])
  tensor::reduce_sum(w * w * weights)
}

fn main() ! Console {
  let xs = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6]
  let x: Tensor[Float, (Fin[2], Fin[3])] = tensor::from_array(xs)
  let (y, g) = ad::value_and_grad(loss)(x)
  let raw = tensor::to_array(g)
  var maxerr = 0.0
  for i in range(0, 6) {
    var plus = xs
    var minus = xs
    plus[i] = xs[i] + 0.00001
    minus[i] = xs[i] - 0.00001
    let p: Tensor[Float, (Fin[2], Fin[3])] = tensor::from_array(plus)
    let n: Tensor[Float, (Fin[2], Fin[3])] = tensor::from_array(minus)
    let err = (loss(p) - loss(n)) / 0.00002 - raw[i]
    let magnitude = if err < 0.0 { -err } else { err }
    if magnitude > maxerr { maxerr = magnitude }
  }
  println(show(y == loss(x) and maxerr < 0.00000001 and raw[0] == 0.0 and raw[3] == 0.0))
}
"#;
    assert_eq!(parity(&Fixture::new(source)), "true");
}

const ATTENTION: &str = r#"
@kernel
total fn block(qkv: Tensor[F32, (Fin[1], Fin[2], Fin[12])]) -> Tensor[F32, (Fin[1], Fin[1], Fin[3])] {
  let q: Tensor[F32, (Fin[1], Fin[2], Fin[4])] = tensor::slice(qkv, [0,0,0], [1,2,4])
  let k: Tensor[F32, (Fin[1], Fin[2], Fin[4])] = tensor::slice(qkv, [0,0,4], [1,2,4])
  let v: Tensor[F32, (Fin[1], Fin[2], Fin[4])] = tensor::slice(qkv, [0,0,8], [1,2,4])
  let qh = heads(q)
  let kh = heads(k)
  let vh = heads(v)
  let kt: Tensor[F32, (Fin[2], Fin[2], Fin[2])] = tensor::permute(kh, [0,2,1])
  let mf: Tensor[Float, (Fin[2], Fin[2], Fin[2])] = tensor::from_array([0.0, -100.0, 0.0, 0.0, 0.0, -100.0, 0.0, 0.0])
  let probs = tensor::softmax(tensor::bmm(qh, kt) + tensor::cast_f32(mf))
  let context4: Tensor[F32, (Fin[1], Fin[2], Fin[2], Fin[2])] = tensor::reshape(tensor::bmm(probs, vh))
  let merged: Tensor[F32, (Fin[1], Fin[2], Fin[2], Fin[2])] = tensor::permute(context4, [0,2,1,3])
  let context: Tensor[F32, (Fin[2], Fin[4])] = tensor::reshape(merged)
  let gamma: Tensor[F32, Fin[4]] = tensor::ones()
  let beta: Tensor[F32, Fin[4]] = tensor::zeros()
  let eps: Tensor[Float, Fin[1]] = tensor::from_array([0.001])
  let norm = tensor::layernorm(context, gamma, beta, tensor::reduce_sum(tensor::cast_f32(eps)))
  let ids: Tensor[Int, Fin[4]] = tensor::from_array([2, 0, 3, 1])
  let features = tensor::transpose(tensor::gather(tensor::transpose(norm), ids))
  let up: Tensor[Float, (Fin[4], Fin[3])] = tensor::from_array([0.5, -0.2, 0.1, 0.1, 0.2, -0.4, -0.5, 0.3, 0.6, 0.25, 0.4, -0.2])
  let down: Tensor[Float, (Fin[3], Fin[3])] = tensor::from_array([0.1, -0.2, 0.3, 0.5, 0.1, -0.4, -0.3, 0.25, 0.2])
  let logits = tensor::tanh(features @ tensor::cast_f32(up)) @ tensor::cast_f32(down)
  let batched: Tensor[F32, (Fin[1], Fin[2], Fin[3])] = tensor::reshape(logits)
  tensor::slice(batched, [0,1,0], [1,1,3])
}

total fn heads(x: Tensor[F32, (Fin[1], Fin[2], Fin[4])]) -> Tensor[F32, (Fin[2], Fin[2], Fin[2])] {
  let split: Tensor[F32, (Fin[1], Fin[2], Fin[2], Fin[2])] = tensor::reshape(x)
  let reordered: Tensor[F32, (Fin[1], Fin[2], Fin[2], Fin[2])] = tensor::permute(split, [0,2,1,3])
  tensor::reshape(reordered)
}

total fn loss(x: Tensor[F32, (Fin[1], Fin[2], Fin[12])]) -> F32 {
  let y = block(x)
  tensor::reduce_sum(y * y)
}

fn run_device(x: Tensor[F32, (Fin[1], Fin[2], Fin[12])]) ! {Console, DeviceOpen, Throw[DeviceError]} {
  with gpu <- device::open("DEVICE")
  println("DEVICE={device::info(gpu)}")
  let forward = device::compile(gpu, block)
  let backward = device::compile(gpu, ad::value_and_grad(loss))
  let dx = device::to_device(gpu, x)
  let y = device::to_host(gpu, forward(dx))
  let (dl, dg) = backward(dx)
  let l = device::to_host(gpu, dl)
  let g = device::to_host(gpu, dg)
  device::sync(gpu)
  println("device_forward={show(tensor::to_array(tensor::cast_f64(y)))}")
  println("device_loss={show(tensor::reduce_sum(tensor::cast_f64(l)))}")
  println("device_grad={show(tensor::to_array(tensor::cast_f64(g)))}")
}

fn main() ! {Console, DeviceOpen} {
  let xf: Tensor[Float, (Fin[1], Fin[2], Fin[12])] = tensor::from_array([
    0.2, 0.3, -0.5, 0.4, 0.5, -0.7, 0.1, 0.3, 0.1, 0.2, 0.3, -0.4,
    0.6, -0.1, 0.5, 0.3, -0.2, 0.4, 0.7, 0.3, 0.8, -0.3, 0.7, 0.1,
  ])
  let x = tensor::cast_f32(xf)
  let y = block(x)
  let (l, g) = ad::value_and_grad(loss)(x)
  println("host_forward={show(tensor::to_array(tensor::cast_f64(y)))}")
  let lt: Tensor[F32, Fin[1]] = tensor::from_array([l])
  println("host_loss={show(tensor::reduce_sum(tensor::cast_f64(lt)))}")
  println("host_grad={show(tensor::to_array(tensor::cast_f64(g)))}")
  handle { run_device(x) } { throw(e) => println("DEVICE_ERROR={show(e)}"), }
}
"#;

#[cfg(target_os = "macos")]
fn stage_metal(fixture: &Fixture) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dir = fixture.0.join("plugins");
    std::fs::create_dir(&dir).unwrap();
    let result = Command::new("python3")
        .arg(root.join("plugins/build_plugins.py"))
        .arg("--out")
        .arg(&dir)
        .current_dir(root)
        .output()
        .unwrap();
    success(&result);
    let plugin = dir.join("libker_metal.dylib");
    let manifest = dir.join("ker_metal.accel.toml");
    std::fs::copy(
        root.join("plugins/ker_metal/ker_metal.accel.toml"),
        &manifest,
    )
    .unwrap();
    let canonical = |path: &Path| path.canonicalize().unwrap().display().to_string();
    let digest = |path: &Path| ker::sha256::sha256_hex(&std::fs::read(path).unwrap());
    std::fs::write(fixture.0.join("ker.caps"), format!(
        "[device.metal]\nplugin = {:?}\ndigest = \"sha256:{}\"\nmanifest = {:?}\nmanifest_digest = \"sha256:{}\"\nabi = 1\ntarget = \"metal:0\"\n",
        canonical(&plugin), digest(&plugin), canonical(&manifest), digest(&manifest),
    )).unwrap();
}

fn attention_values(output: &str, origin: &str) -> Vec<f64> {
    let mut values = Vec::new();
    for (name, count) in [("forward", 3), ("loss", 1), ("grad", 24)] {
        let prefix = format!("{origin}_{name}=");
        let line = output
            .lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .unwrap_or_else(|| panic!("missing {prefix}\n{output}"));
        let numbers: Vec<f64> = line
            .trim_matches(['[', ']'])
            .split(',')
            .map(|x| x.trim().parse().unwrap())
            .collect();
        assert_eq!(numbers.len(), count, "{line}");
        values.extend(numbers);
    }
    values
}

fn check_attention(device: &str, info: &str) -> Option<Vec<f64>> {
    let fixture = Fixture::new(&ATTENTION.replace("\"DEVICE\"", &format!("\"{device}\"")));
    #[cfg(target_os = "macos")]
    if device == "metal" {
        stage_metal(&fixture);
    }
    let eval = success(&fixture.ker(&["run", "--eval", "main.ker"]));
    let native = fixture.ker(&["run", "--native-only", "--asan", "--stats", "main.ker"]);
    let out = success(&native);
    empty_heap(&native);
    if device == "metal" && out.contains("no Metal GPU device available") {
        eprintln!("Metal unavailable: MTLCreateSystemDefaultDevice returned no device");
        return None;
    }
    assert!(
        out.contains(info) && !out.contains("DEVICE_ERROR="),
        "{out}"
    );
    let exit = out
        .lines()
        .find(|line| line.starts_with("STATS label=exit "))
        .unwrap();
    assert!(
        exit.split_whitespace()
            .any(|part| part == "device_live_bytes=0"),
        "{exit}"
    );
    let expected = attention_values(&eval, "host");
    let mut largest_error = 0.0_f64;
    for actual in [
        attention_values(&eval, "device"),
        attention_values(&out, "host"),
        attention_values(&out, "device"),
    ] {
        for (&a, &b) in actual.iter().zip(&expected) {
            largest_error = largest_error.max((a - b).abs());
            assert!(
                (a - b).abs() <= 2e-4 + b.abs() * 2e-4,
                "{device}: {a} != {b}\n{out}"
            );
        }
    }
    // Only the last query contributes to the loss. Its Q and both
    // tokens' K and V must receive gradients.
    let grad = &expected[4..];
    assert!(grad[..4].iter().all(|&x| x.abs() <= 1e-6), "{grad:?}");
    for piece in grad[4..].chunks_exact(4) {
        assert!(piece.iter().any(|&x| x.abs() > 1e-4), "{grad:?}");
    }
    eprintln!(
        "{device}: 3 logits, 1 loss, 24 gradients, max abs error {largest_error:.3e}; {exit}"
    );
    Some(expected)
}

#[test]
fn causal_attention_and_value_and_grad_on_cpu_and_devices() {
    let reference = check_attention("reference", "ker-reference-cpu-v1").unwrap();
    #[cfg(target_os = "macos")]
    if let Some(metal) = check_attention("metal", "ker-metal-mpsgraph-v1") {
        assert_eq!(reference, metal, "the two evaluator baselines differ");
    }
    #[cfg(not(target_os = "macos"))]
    drop(reference);
}

#[test]
fn signaling_nan_bit_parity_and_3cycle_permute_grad_and_range_error_kind() {
    let snan_src = r#"
fn main() ! Console {
  let b = match bytes::from_array([1, 0, 128, 127, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]) {
    Some(x) => x,
    None => bytes::from_string(""),
  }
  let t: Tensor[F32, (Fin[2], Fin[2])] = tensor::from_bytes(b)
  let r: Tensor[F32, Fin[4]] = tensor::reshape(t)
  let tr: Tensor[F32, (Fin[2], Fin[2])] = tensor::transpose(t)
  let p: Tensor[F32, (Fin[2], Fin[2])] = tensor::permute(t, [1, 0])
  let s: Tensor[F32, (Fin[1], Fin[2])] = tensor::slice(t, [0, 0], [1, 2])
  let c32: Tensor[F32, (Fin[2], Fin[2])] = tensor::cast_f32(t)
  let c64: Tensor[Float, (Fin[2], Fin[2])] = tensor::cast_f64(t)
  let idx: Tensor[Int, Fin[1]] = tensor::from_array([0])
  let g: Tensor[F32, (Fin[1], Fin[2])] = tensor::gather(t, idx)
  println("raw={show(bytes::to_array(tensor::to_bytes(t)))}")
  println("rsh={show(bytes::to_array(tensor::to_bytes(r)))}")
  println("tr={show(bytes::to_array(tensor::to_bytes(tr)))}")
  println("prm={show(bytes::to_array(tensor::to_bytes(p)))}")
  println("slc={show(bytes::to_array(tensor::to_bytes(s)))}")
  println("c32={show(bytes::to_array(tensor::to_bytes(c32)))}")
  println("c64={show(bytes::to_array(tensor::to_bytes(c64)))}")
  println("gat={show(bytes::to_array(tensor::to_bytes(g)))}")
}
"#;
    let out = parity(&Fixture::new(snan_src));
    assert!(out.contains("rsh=[1, 0, 128, 127,"), "{out}");
    assert!(out.contains("c32=[1, 0, 128, 127,"), "{out}");
    assert!(out.contains("c64=[0, 0, 0, 32, 0, 0, 248, 127,"), "{out}");

    // Non-self-inverse 3-cycle permutation [2, 0, 1] grad parity with finite differences.
    let cycle_src = r#"
total fn loss(x: Tensor[Float, (Fin[2], Fin[3], Fin[2])]) -> Float {
  let p: Tensor[Float, (Fin[2], Fin[2], Fin[3])] = tensor::permute(x, [2, 0, 1])
  let w: Tensor[Float, (Fin[2], Fin[2], Fin[3])] = tensor::from_array([
    1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 0.5, -1.5, 2.5, -3.5, 4.5, -5.5,
  ])
  tensor::reduce_sum(p * w)
}

fn main() ! Console {
  let xs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6]
  let x: Tensor[Float, (Fin[2], Fin[3], Fin[2])] = tensor::from_array(xs)
  let g = tensor::to_array(ad::grad(loss)(x))
  var maxerr = 0.0
  for i in range(0, 12) {
    var plus = xs
    var minus = xs
    plus[i] = xs[i] + 0.00001
    minus[i] = xs[i] - 0.00001
    let p: Tensor[Float, (Fin[2], Fin[3], Fin[2])] = tensor::from_array(plus)
    let n: Tensor[Float, (Fin[2], Fin[3], Fin[2])] = tensor::from_array(minus)
    let err = (loss(p) - loss(n)) / 0.00002 - g[i]
    let mag = if err < 0.0 { -err } else { err }
    if mag > maxerr { maxerr = mag }
  }
  println(show(maxerr < 0.00000001))
}
"#;
    assert_eq!(parity(&Fixture::new(cycle_src)), "true");

    // Negative range on an escaping-looking path must report InvalidInput on both backends.
    let range_src = r#"
fn main() ! {Console, ReadFS, Throw[IoError]} {
  with dir <- fs::open_read_dir(".")
  match dir.read_range_at("../outside", -1, 0) {
    Ok(_) => println("unexpected"),
    Err(e) => println(show(e)),
  }
}
"#;
    let range_out = parity(&Fixture::new(range_src));
    assert!(range_out.contains("InvalidInput"), "{range_out}");
}
