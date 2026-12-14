//! v0.8-rc2b Stream B regression suite:
//!   1. C runtime buffer/integer/allocation overflows (`window`, `Fin[MAX]`, `pad`, `scatter_new`)
//!   2. Native `par_map`, `isolate::run`, and `shared::new`/`read`/`swap` across all 7 tensor dtypes
//!   3. `scatter_add` `i64`/`i32` overflow & `Bool` rejection
//!   4. Rust oracle + native step-by-step integer overflow (`sum_strict`, `reduce_sum`, `matmul`, `dot`, `bmm`)
//!      and absurd-size OOM guards
//!   5. `TrapInfo.category` parity (`div/0`, `overflow`, `cast_i64(NaN)`, `bounds`, `Bool`) and exact `Int` scaling
//!   6. End-to-end `ker build --shared --emit-header --emit-python` with DLPack v1.0,
//!      read-only/copy isolation, export boundary dtype/shape validation, and exit finalization safety.

use ker::native_rt::{compile_flags, ensure_libkerrt, ensure_libkerrt_in, link_args, RtBuildOpts};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

const KER: &str = env!("CARGO_BIN_EXE_ker");

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ker-v08-rc2b-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p.canonicalize().unwrap())
    }

    fn write(&self, rel: &str, text: &str) -> PathBuf {
        let p = self.0.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, text).unwrap();
        p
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

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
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

fn run_parity(dir: &Path, target: &str) -> String {
    let ev = ker_in(dir, &["run", "--eval", target]);
    assert_ok(&format!("ker run --eval {target}"), &ev);
    let nat = ker_in(dir, &["run", "--native-only", "--asan", "--stats", target]);
    assert_clean_sanitizers(target, &text(&nat.stderr));
    assert_ok(&format!("ker run --native-only --asan --stats {target}"), &nat);
    let eo = text(&ev.stdout);
    let no = text(&nat.stdout);
    assert_eq!(eo, program_output(&no), "{target}: eval/native stdout mismatch");
    assert_eq!(stats_for(&no, "exit")["live_bytes"], 0, "{target}: native heap leaked:\n{no}");
    eo
}

fn assert_traps_both(dir: &Path, name: &str, src: &str, want_needle: &str) {
    let file = format!("{name}.ker");
    std::fs::write(dir.join(&file), src).unwrap();

    let ev = ker_in(dir, &["run", "--eval", &file]);
    let ev_err = format!("{}\n{}", text(&ev.stdout), text(&ev.stderr));
    assert_ne!(code(&ev), 0, "{name}: --eval unexpectedly exited 0:\n{ev_err}");
    assert!(
        ev_err.contains(want_needle),
        "{name}: --eval expected `{want_needle}`, got:\n{ev_err}"
    );

    let nat = ker_in(dir, &["run", "--native-only", "--asan", &file]);
    let nat_stderr = text(&nat.stderr);
    let nat_err = format!("{}\n{nat_stderr}", text(&nat.stdout));
    assert_clean_sanitizers(name, &nat_stderr);
    assert_ne!(code(&nat), 0, "{name}: --native-only --asan unexpectedly exited 0:\n{nat_err}");
    assert!(
        nat_err.contains(want_needle),
        "{name}: --native-only expected `{want_needle}`, got:\n{nat_err}"
    );
}

// ============================================================================
// 1. CLI `ker build --shared --emit-header --emit-python` + DLPack v1.0 Safety
// ============================================================================

#[test]
fn rc2b_cli_shared_dlpack_v10_readonly_copy_validation_and_exit_safety() {
    let dir = TempDir::new("cli_shared");
    let src = r#"pub fn scale10(x: Tensor[Float, Fin[10]]) -> Tensor[Float, Fin[10]] {
  tensor::scale(2.0, x)
}

pub fn sum10(x: Tensor[Float, Fin[10]]) -> Float {
  tensor::sum_strict(x)
}

pub fn make_big() -> Tensor[Float, Fin[600]] {
  tensor::full(3.5)
}
"#;
    dir.write("tmod.ker", src);
    let lib_name = if cfg!(target_os = "macos") { "libtmod.dylib" } else { "libtmod.so" };
    let build = ker_in(
        &dir.0,
        &[
            "build",
            "--shared",
            "-o",
            lib_name,
            "--emit-header",
            "tmod.h",
            "--emit-python",
            "tmod.py",
            "tmod.ker",
        ],
    );
    assert_ok("ker build --shared tmod.ker", &build);

    let hdr = std::fs::read_to_string(dir.0.join("tmod.h")).unwrap();
    assert!(hdr.contains("DLManagedTensorVersioned"), "missing DLManagedTensorVersioned in header:\n{hdr}");
    assert!(hdr.contains("tmod_tensor_from_dlpack_versioned"), "missing versioned import decl:\n{hdr}");
    assert!(hdr.contains("tmod_tensor_to_dlpack_versioned"), "missing versioned export decl:\n{hdr}");
    assert!(hdr.contains("tmod_tensor_to_dlpack_copy"), "missing copy export decl:\n{hdr}");
    assert!(hdr.contains("kt_export_scale10"), "missing kt_export_scale10:\n{hdr}");

    let py = std::fs::read_to_string(dir.0.join("tmod.py")).unwrap();
    assert!(py.contains("class KerTensor"), "missing KerTensor in python wrapper");
    assert!(py.contains("def tensor_from_dlpack"), "missing tensor_from_dlpack in python wrapper");
    assert!(py.contains("def tensor_to_dlpack"), "missing tensor_to_dlpack in python wrapper");

    // Exercise live from Python 3 + NumPy
    let py_check = r#"
import ctypes
import sys
import numpy as np

sys.path.insert(0, sys.argv[1])
import tmod

_PyCapsule_IsValid = ctypes.PYFUNCTYPE(
    ctypes.c_int, ctypes.py_object, ctypes.c_char_p
)(("PyCapsule_IsValid", ctypes.pythonapi))
_PyCapsule_GetPointer = ctypes.PYFUNCTYPE(
    ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p
)(("PyCapsule_GetPointer", ctypes.pythonapi))
_PyCapsule_SetName = ctypes.PYFUNCTYPE(
    ctypes.c_int, ctypes.py_object, ctypes.c_char_p
)(("PyCapsule_SetName", ctypes.pythonapi))
DELETER_T = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

with tmod.KerContext() as ctx:
    # (a) Import NumPy max_version=(1, 0) capsule directly
    arr4 = np.arange(4, dtype=np.float64)
    t4 = ctx.tensor_from_dlpack(arr4.__dlpack__(max_version=(1, 0)))
    assert t4.shape == (4,) and t4.dtype == "float64"
    t4.close()

    # (b) Valid Fin[10] float tensor roundtrip through exported Ker functions
    x_np = np.arange(10, dtype=np.float64)
    tx = ctx.tensor_from_dlpack(x_np)
    ty = ctx.scale10(tx)
    assert abs(ctx.sum10(ty) - 90.0) < 1e-12
    assert np.allclose(np.from_dlpack(ty), x_np * 2.0)

    # (c) Large (>4KB) outline tensor from Ker: versioned read-only & copy isolation
    big = ctx.make_big()
    assert big.shape == (600,) and big.dtype == "float64"
    v_default = np.from_dlpack(big)
    assert not v_default.flags.writeable, "np.from_dlpack(big) must be read-only"
    try:
        v_default[0] = 999.0
        raise AssertionError("writing to read-only DLPack view must raise ValueError")
    except ValueError:
        pass

    v_nocopy = np.from_dlpack(big, copy=False)
    assert not v_nocopy.flags.writeable
    v_copy = np.from_dlpack(big, copy=True)
    assert v_copy.flags.writeable
    assert not np.shares_memory(v_copy, v_nocopy), "copy=True must NOT share memory with copy=False"
    v_copy[0] = -1234.0
    assert float(v_nocopy[0]) == 3.5

    # Legacy copy=False raises BufferError
    try:
        big.__dlpack__(copy=False)
        raise AssertionError("legacy __dlpack__(copy=False) must raise BufferError")
    except BufferError:
        pass

    # Legacy default __dlpack__() returns defensive copy: mutating it cannot mutate Ker tensor
    leg = big.__dlpack__()
    assert _PyCapsule_IsValid(leg, b"dltensor") == 1
    ptr = _PyCapsule_GetPointer(leg, b"dltensor")
    dlm = ctypes.cast(ptr, ctypes.POINTER(tmod._DLManagedTensor)).contents
    assert _PyCapsule_SetName(leg, b"used_dltensor") == 0
    ctypes.cast(dlm.dl_tensor.data, ctypes.POINTER(ctypes.c_double))[0] = -777.0
    fn = dlm.deleter
    dlm.deleter = None
    DELETER_T(fn)(ptr)
    assert float(np.from_dlpack(big)[0]) == 3.5

    # FB-1: the legacy C exports `tmod_tensor_to_dlpack[_copy]` (DLManagedTensor has no
    # read-only flag) must always copy: writing through them never mutates the live outline tensor.
    raw_big = big._raw_tensor_for(ctx)
    for export in (ctx._lib.tmod_tensor_to_dlpack, ctx._lib.tmod_tensor_to_dlpack_copy):
        out_dlm = ctypes.c_void_p(0)
        assert export(ctx._ctx, raw_big, ctypes.byref(out_dlm)) == 0 and out_dlm.value
        cdlm = ctypes.cast(out_dlm.value, ctypes.POINTER(tmod._DLManagedTensor)).contents
        cdata = ctypes.cast(cdlm.dl_tensor.data, ctypes.POINTER(ctypes.c_double))
        assert cdata[0] == 3.5 and cdata[599] == 3.5
        for k in range(600):
            cdata[k] = -4242.0
        DELETER_T(cdlm.deleter)(out_dlm.value)
        assert float(np.from_dlpack(big)[0]) == 3.5 and float(np.from_dlpack(big)[599]) == 3.5
    assert float(np.from_dlpack(big, copy=True).sum()) == 3.5 * 600
    big.close()

    # A KtCtx is pinned to its creating thread: a call from another thread is refused with a
    # clear KT_ERR_THREAD message (not a bare "trap") and leaves the context usable.
    import threading
    cross = []
    def other_thread():
        try:
            ctx.sum10(tx)
            cross.append("no error")
        except tmod.KerTrapError as e:
            cross.append(str(e))
        except BaseException as e:
            cross.append("unexpected " + repr(e))
    th = threading.Thread(target=other_thread)
    th.start()
    th.join()
    assert len(cross) == 1 and "pinned to the thread that created it" in cross[0], cross
    assert not ctx.poisoned
    assert abs(ctx.sum10(tx) - 45.0) < 1e-12

    # (d) Export boundary dtype & static shape validation (must raise KerError, NOT reinterpret or poison ctx!)
    t_int = ctx.tensor_from_dlpack(np.arange(10, dtype=np.int64))
    try:
        ctx.sum10(t_int)
        raise AssertionError("Int tensor into Tensor[Float, Fin[10]] must raise KerError")
    except tmod.KerError as e:
        assert "dtype" in str(e).lower(), f"unexpected error: {e}"
    assert not ctx.poisoned
    t_int.close()

    t_bad_shape = ctx.tensor_from_dlpack(np.arange(5, dtype=np.float64))
    try:
        ctx.sum10(t_bad_shape)
        raise AssertionError("Fin[5] tensor into Tensor[Float, Fin[10]] must raise KerError")
    except tmod.KerError as e:
        assert "shape" in str(e).lower(), f"unexpected error: {e}"
    assert not ctx.poisoned
    t_bad_shape.close()

    t_bad_rank = ctx.tensor_from_dlpack(np.arange(10, dtype=np.float64).reshape(2, 5))
    try:
        ctx.scale10(t_bad_rank)
        raise AssertionError("rank-2 tensor into Tensor[Float, Fin[10]] must raise KerError")
    except tmod.KerError as e:
        assert "rank" in str(e).lower(), f"unexpected error: {e}"
    assert not ctx.poisoned
    t_bad_rank.close()

    # Context remains healthy after all validation rejections!
    assert abs(ctx.sum10(tx) - 45.0) < 1e-12
    ty.close()
    tx.close()

print("CLI_SHARED_DLPACK_OK")
"#;
    let run = Command::new("python3").args(["-c", py_check]).arg(&dir.0).output().expect("python3");
    let stdout = text(&run.stdout);
    let stderr = text(&run.stderr);
    assert!(
        run.status.success() && stdout.contains("CLI_SHARED_DLPACK_OK"),
        "CLI shared DLPack test failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );

    // (e) Unconsumed exported capsules left in Python globals at process exit MUST terminate cleanly (exit 0)!
    let py_exit = r#"
import sys
import numpy as np

sys.path.insert(0, sys.argv[1])
import tmod

UNCONSUMED_GLOBALS = []
with tmod.KerContext() as ctx:
    t_small = ctx.tensor_from_dlpack(np.arange(10, dtype=np.float64))
    t_big = ctx.make_big()
    UNCONSUMED_GLOBALS.append(t_small.__dlpack__())
    UNCONSUMED_GLOBALS.append(t_small.__dlpack__(max_version=(1, 0)))
    UNCONSUMED_GLOBALS.append(t_small.__dlpack__(max_version=(1, 0), copy=True))
    UNCONSUMED_GLOBALS.append(t_big.__dlpack__())
    UNCONSUMED_GLOBALS.append(t_big.__dlpack__(max_version=(1, 0)))
    UNCONSUMED_GLOBALS.append(t_big.__dlpack__(max_version=(1, 0), copy=True))
    t_big.close()
    t_small.close()
print("EXIT_CAPSULE_OK")
"#;
    let exit_run = Command::new("python3").args(["-c", py_exit]).arg(&dir.0).output().expect("python3 exit");
    let e_out = text(&exit_run.stdout);
    let e_err = text(&exit_run.stderr);
    assert!(
        exit_run.status.success() && e_out.contains("EXIT_CAPSULE_OK"),
        "Unconsumed capsule process-exit test crashed (status={:?}):\nstdout:\n{e_out}\nstderr:\n{e_err}",
        exit_run.status
    );
}

// ============================================================================
// 2. Overflow, Bounds, Absurd Size, ScatterAdd & Intermediate Integer Overflow
// ============================================================================

#[test]
fn rc2b_window_absurd_size_scatter_and_intermediate_integer_overflows() {
    let dir = TempDir::new("overflows");

    // window start+len integer wraparound MUST trap E_TENSOR_BOUNDS (never leak/ASan)
    assert_traps_both(
        &dir.0,
        "window_wrap",
        r#"fn main() ! Console {
  let t: Tensor[Float, Fin[3]] = tensor::from_array([1.0, 2.0, 3.0])
  with w <- tensor::window(t, 9223372036854775807 - 30, 32)
  println(show(w))
}
"#,
        "E_TENSOR_BOUNDS",
    );

    // Absurd static shapes Fin[99999999999999] and Fin[i64::MAX] trap E_TENSOR_OVERFLOW cleanly
    assert_traps_both(
        &dir.0,
        "absurd_99t",
        r#"fn main() ! Console {
  let t: Tensor[Float, Fin[99999999999999]] = tensor::zeros()
  println(show(tensor::len(t)))
}
"#,
        "E_TENSOR_OVERFLOW",
    );
    assert_traps_both(
        &dir.0,
        "absurd_i64max",
        r#"fn main() ! Console {
  let t: Tensor[Int, Fin[9223372036854775807]] = tensor::zeros()
  println(show(tensor::len(t)))
}
"#,
        "E_TENSOR_OVERFLOW",
    );

    // scatter_add i64 overflow traps E_TENSOR_OVERFLOW cleanly (no UBSan signed overflow)
    assert_traps_both(
        &dir.0,
        "scatter_i64_ovf",
        r#"fn main() ! Console {
  let base: Tensor[Int, (Fin[2], Fin[1])] = tensor::from_array([9223372036854775807, 0])
  let idx: Tensor[Int, Fin[1]] = tensor::from_array([0])
  let upd: Tensor[Int, (Fin[1], Fin[1])] = tensor::from_array([1])
  println(show(tensor::scatter_add(base, idx, upd)))
}
"#,
        "E_TENSOR_OVERFLOW",
    );

    // scatter_add i32 overflow traps E_TENSOR_OVERFLOW cleanly
    assert_traps_both(
        &dir.0,
        "scatter_i32_ovf",
        r#"fn main() ! Console {
  let m32: I32 = 2147483647
  let o32: I32 = 1
  let base: Tensor[I32, (Fin[2], Fin[1])] = tensor::full(m32)
  let idx: Tensor[Int, Fin[1]] = tensor::from_array([0])
  let upd: Tensor[I32, (Fin[1], Fin[1])] = tensor::full(o32)
  println(show(tensor::scatter_add(base, idx, upd)))
}
"#,
        "E_TENSOR_OVERFLOW",
    );

    // scatter_add on Bool rejects cleanly with E_TENSOR_DTYPE on both backends
    assert_traps_both(
        &dir.0,
        "scatter_bool",
        r#"fn main() ! Console {
  let base: Tensor[Bool, (Fin[2], Fin[1])] = tensor::from_array([true, false])
  let idx: Tensor[Int, Fin[1]] = tensor::from_array([0])
  let upd: Tensor[Bool, (Fin[1], Fin[1])] = tensor::from_array([true])
  println(show(tensor::scatter_add(base, idx, upd)))
}
"#,
        "E_TENSOR_DTYPE",
    );

    // Intermediate integer overflow in sum_strict, reduce_sum, dot, matmul, bmm: [MAX, 1, -1]
    assert_traps_both(
        &dir.0,
        "sum_strict_mid_ovf",
        r#"fn main() ! Console {
  let t: Tensor[Int, Fin[3]] = tensor::from_array([9223372036854775807, 1, -1])
  println(show(tensor::sum_strict(t)))
}
"#,
        "E_TENSOR_OVERFLOW",
    );
    assert_traps_both(
        &dir.0,
        "reduce_sum_mid_ovf",
        r#"fn main() ! Console {
  let t: Tensor[Int, Fin[3]] = tensor::from_array([9223372036854775807, 1, -1])
  println(show(tensor::reduce_sum(t)))
}
"#,
        "E_TENSOR_OVERFLOW",
    );
    assert_traps_both(
        &dir.0,
        "dot_mid_ovf",
        r#"fn main() ! Console {
  let a: Tensor[Int, Fin[3]] = tensor::from_array([9223372036854775807, 1, -1])
  let b: Tensor[Int, Fin[3]] = tensor::from_array([1, 1, 1])
  println(show(tensor::dot(a, b)))
}
"#,
        "E_TENSOR_OVERFLOW",
    );
    assert_traps_both(
        &dir.0,
        "matmul_mid_ovf",
        r#"fn main() ! Console {
  let a: Tensor[Int, (Fin[1], Fin[3])] = tensor::from_array([9223372036854775807, 1, -1])
  let b: Tensor[Int, (Fin[3], Fin[1])] = tensor::from_array([1, 1, 1])
  println(show(tensor::matmul(a, b)))
}
"#,
        "E_TENSOR_OVERFLOW",
    );
    assert_traps_both(
        &dir.0,
        "bmm_mid_ovf",
        r#"fn main() ! Console {
  let a: Tensor[Int, (Fin[1], Fin[1], Fin[3])] = tensor::from_array([9223372036854775807, 1, -1])
  let b: Tensor[Int, (Fin[1], Fin[3], Fin[1])] = tensor::from_array([1, 1, 1])
  println(show(tensor::bmm(a, b)))
}
"#,
        "E_TENSOR_OVERFLOW",
    );

    // sum_strict on Bool is rejected cleanly on both backends (never succeeds)
    let bool_sum_file = dir.write(
        "sum_bool.ker",
        r#"fn main() ! Console {
  let t: Tensor[Bool, Fin[2]] = tensor::from_array([true, false])
  println(show(tensor::sum_strict(t)))
}
"#,
    );
    let bs_name = bool_sum_file.file_name().unwrap().to_str().unwrap();
    let bs_ev = ker_in(&dir.0, &["run", "--eval", bs_name]);
    assert_ne!(code(&bs_ev), 0);
    assert!(text(&bs_ev.stderr).contains("E_TENSOR_DTYPE"), "eval bool sum:\n{}", text(&bs_ev.stderr));
    let bs_nat = ker_in(&dir.0, &["run", "--native-only", bs_name]);
    assert_ne!(code(&bs_nat), 0, "native bool sum must be rejected");
}

// ============================================================================
// 3. Exact Int Scale, TrapInfo.category Parity & Native Tensor Concurrency
// ============================================================================

#[test]
fn rc2b_scale_precision_trap_categories_and_tensor_concurrency_parity() {
    let dir = TempDir::new("parity");

    // 3a. Exact Int scaling (2^53 + 1) + TrapInfo.category parity across all trap kinds
    let cat_src = r#"fn cat_of(r: Result[Int, TrapInfo]) -> String {
  match r {
    Ok(v) => "ok {v}",
    Err(t) => "trap {t.category}",
  }
}

fn main() ! Console {
  // Exact 64-bit integer scale (would lose 1 if rounded through f64!)
  let unit_i: Tensor[Int, Fin[1]] = tensor::from_array([1])
  let big_scaled = tensor::scale(9007199254740993, unit_i)
  println(show(big_scaled))

  // TrapInfo.category parity across div/0, overflow, cast_i64(NaN), bounds, Bool scatter_add
  let a: Tensor[Int, Fin[1]] = tensor::from_array([10])
  let z: Tensor[Int, Fin[1]] = tensor::from_array([0])
  println(cat_of(isolate::run(fn() { tensor::sum_strict(tensor::div(a, z)) })))

  let ov: Tensor[Int, Fin[3]] = tensor::from_array([9223372036854775807, 1, -1])
  println(cat_of(isolate::run(fn() { tensor::sum_strict(ov) })))

  let zero_f: Tensor[Float, Fin[1]] = tensor::from_array([0.0])
  let nan_t: Tensor[Float, Fin[1]] = tensor::div(zero_f, zero_f)
  println(cat_of(isolate::run(fn() { tensor::sum_strict(tensor::cast_i64(nan_t)) })))

  let v3: Tensor[Float, Fin[3]] = tensor::from_array([1.0, 2.0, 3.0])
  println(cat_of(isolate::run(fn() {
    with w <- tensor::window(v3, 9223372036854775807 - 30, 32)
    tensor::len(w)
  })))

  let bbase: Tensor[Bool, (Fin[2], Fin[1])] = tensor::from_array([true, false])
  let bidx: Tensor[Int, Fin[1]] = tensor::from_array([0])
  let bupd: Tensor[Bool, (Fin[1], Fin[1])] = tensor::from_array([true])
  println(cat_of(isolate::run(fn() { tensor::len(tensor::scatter_add(bbase, bidx, bupd)) })))
}
"#;
    dir.write("cat_scale.ker", cat_src);
    let out = run_parity(&dir.0, "cat_scale.ker");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "tensor([9007199254740993])");
    assert_eq!(lines[1], "trap arithmetic");
    assert_eq!(lines[2], "trap arithmetic");
    assert_eq!(lines[3], "trap conversion");
    assert_eq!(lines[4], "trap bounds");
    assert_eq!(lines[5], "trap internal");

    // 3b. Native par_map, isolate::run, and shared::new/read/swap on Tensors across ALL 7 dtypes + outline!
    let conc_src = r#"fn main() ! {Console, Sync} {
  let f64_t: Tensor[F64, Fin[3]] = tensor::from_array([1.5, -2.5, 4.0])
  let f32_t: Tensor[F32, Fin[3]] = tensor::cast_f32(f64_t)
  let bf16_t: Tensor[BF16, Fin[3]] = tensor::cast_bf16(f64_t)
  let f16_t: Tensor[F16, Fin[3]] = tensor::cast_f16(f64_t)
  let i64_t: Tensor[I64, Fin[3]] = tensor::from_array([10, -20, 30])
  let three32: I32 = 3
  let i32_t: Tensor[I32, Fin[3]] = tensor::full(three32)
  let bool_t: Tensor[Bool, Fin[3]] = tensor::gt(f64_t, tensor::zeros())
  let big_t: Tensor[F64, Fin[600]] = tensor::full(2.0)

  // par_map over all 7 dtypes + large (>4KB) outline tensor
  println(show(par_map([f64_t], fn(t) { tensor::scale(2.0, t) })))
  println(show(par_map([f32_t], fn(t) { t + t })))
  println(show(par_map([bf16_t], fn(t) { t + t })))
  println(show(par_map([f16_t], fn(t) { t + t })))
  println(show(par_map([i64_t], fn(t) { tensor::scale(3, t) })))
  println(show(par_map([i32_t], fn(t) { t + t })))
  println(show(par_map([bool_t], fn(t) { t })))
  let big_mapped = par_map([big_t, big_t], fn(t) { tensor::scale(0.5, t) })
  println(show(tensor::sum_strict(big_mapped[0])))

  // isolate::run capturing & returning tensors across dtypes + outline
  match isolate::run(fn() { tensor::scale(2.0, f64_t) }) {
    Ok(v) => println(show(v)),
    Err(e) => println("err {e.category}"),
  }
  match isolate::run(fn() { tensor::scale(4, i64_t) }) {
    Ok(v) => println(show(v)),
    Err(e) => println("err {e.category}"),
  }
  match isolate::run(fn() { bool_t }) {
    Ok(v) => println(show(v)),
    Err(e) => println("err {e.category}"),
  }
  match isolate::run(fn() { tensor::scale(1.5, big_t) }) {
    Ok(v) => println(show(tensor::sum_strict(v))),
    Err(e) => println("err {e.category}"),
  }

  // shared::new / read / swap on inline, all dtypes & large outline tensor
  let c_f64 = shared::new(f64_t)
  let old_f64 = shared::swap(c_f64, tensor::scale(3.0, f64_t))
  println(show(old_f64))
  println(show(shared::read(c_f64)))

  let c_f32 = shared::new(f32_t)
  println(show(shared::read(c_f32)))
  let c_bf16 = shared::new(bf16_t)
  println(show(shared::read(c_bf16)))
  let c_f16 = shared::new(f16_t)
  println(show(shared::read(c_f16)))
  let c_i64 = shared::new(i64_t)
  println(show(shared::read(c_i64)))
  let c_i32 = shared::new(i32_t)
  println(show(shared::read(c_i32)))
  let c_bool = shared::new(bool_t)
  println(show(shared::read(c_bool)))

  let c_big = shared::new(big_t)
  let _ = shared::swap(c_big, tensor::scale(2.5, big_t))
  println(show(tensor::sum_strict(shared::read(c_big))))
}
"#;
    dir.write("tensor_conc.ker", conc_src);
    let cout = run_parity(&dir.0, "tensor_conc.ker");
    assert!(cout.contains("600.0"), "{cout}");
    assert!(cout.contains("1800.0"), "{cout}");
    assert!(cout.contains("3000.0"), "{cout}");
}

// ============================================================================
// 4. Direct ASan+UBSan C Glue Harness (`kt_tg_pad`, `kt_tg_slice`, `kt_tg_scatter_new`)
// ============================================================================

#[test]
fn rc2b_c_tensor_glue_pad_slice_scatter_new_asan_ubsan() {
    let dir = TempDir::new("glue_c");
    let opts = RtBuildOpts {
        opt_level: 1,
        sanitize: true,
        pic: false,
        ..RtBuildOpts::default()
    };
    let rt = ensure_libkerrt(&opts).unwrap_or_else(|_| {
        let fb = std::env::temp_dir().join("ker_v08_rc2b_rt_cache");
        ensure_libkerrt_in(&fb, &opts).expect("ensure_libkerrt_in")
    });

    let c_src = r#"#include "rt_tensor_glue.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        abort(); \
    } \
} while (0)

typedef struct {
    void (*body)(KtCtx *);
    uint32_t want;
} GlueTrap;

static void run_body(KtCtx *c, void *arg) {
    ((GlueTrap *)arg)->body(c);
}

static void expect_trap(void (*body)(KtCtx *), uint32_t want) {
    KtCtx *c = kt_ctx_new();
    CHECK(c != NULL);
    GlueTrap gt = { body, want };
    int32_t st = kt_ctx_run(c, run_body, &gt);
    CHECK(st == K_TRAP);
    uint32_t code = 0, span = 0;
    const char *msg = NULL;
    kt_ctx_error(c, &code, &span, &msg);
    CHECK(code == want);
    kt_ctx_free(c);
}

static void trap_pad_negative(KtCtx *c) {
    int64_t dims[1] = { 3 };
    KtStorage *ds = kt_array_new_i64(c, dims, 1);
    KtTensor *t = kt_tg_full_f(c, KT_DTYPE_F64, 1.0, ds);
    int64_t lo[1] = { -1 }, hi[1] = { 0 };
    KtStorage *ls = kt_array_new_i64(c, lo, 1);
    KtStorage *hs = kt_array_new_i64(c, hi, 1);
    (void)kt_tg_pad(c, t, ls, hs);
}

static void trap_pad_overflow(KtCtx *c) {
    int64_t dims[1] = { 3 };
    KtStorage *ds = kt_array_new_i64(c, dims, 1);
    KtTensor *t = kt_tg_full_f(c, KT_DTYPE_F64, 1.0, ds);
    int64_t lo[1] = { INT64_MAX - 1 }, hi[1] = { 10 };
    KtStorage *ls = kt_array_new_i64(c, lo, 1);
    KtStorage *hs = kt_array_new_i64(c, hi, 1);
    (void)kt_tg_pad(c, t, ls, hs);
}

static void trap_slice_overflow(KtCtx *c) {
    int64_t dims[1] = { 3 };
    KtStorage *ds = kt_array_new_i64(c, dims, 1);
    KtTensor *t = kt_tg_full_f(c, KT_DTYPE_F64, 1.0, ds);
    int64_t s0[1] = { INT64_MAX - 30 }, ln[1] = { 32 };
    KtStorage *ss = kt_array_new_i64(c, s0, 1);
    KtStorage *ls = kt_array_new_i64(c, ln, 1);
    (void)kt_tg_slice(c, t, ss, ls);
}

static void trap_scatter_new_bool(KtCtx *c) {
    int64_t idims[1] = { 1 }, udims[2] = { 1, 1 }, odims[2] = { 2, 1 };
    KtStorage *ids = kt_array_new_i64(c, idims, 1);
    KtStorage *uds = kt_array_new_i64(c, udims, 2);
    KtStorage *ods = kt_array_new_i64(c, odims, 2);
    KtTensor *idx = kt_tg_full_i(c, KT_DTYPE_I64, 0, ids);
    KtTensor *upd = kt_tg_full_b(c, 1, uds);
    (void)kt_tg_scatter_new(c, idx, upd, 0, ods);
}

static void test_scatter_new_intlike(KtCtx *c, void *arg) {
    (void)arg;
    int64_t idims[1] = { 2 }, udims[2] = { 2, 2 }, odims[2] = { 3, 2 };
    KtStorage *ids = kt_array_new_i64(c, idims, 1);
    KtStorage *uds = kt_array_new_i64(c, udims, 2);
    KtStorage *ods = kt_array_new_i64(c, odims, 2);
    int64_t iv[2] = { 1, 1 };
    int64_t uv[4] = { 10, 20, 30, 40 };
    KtStorage *is = kt_array_new_i64(c, iv, 2);
    KtStorage *us = kt_array_new_i64(c, uv, 4);
    KtTensor *idx = kt_tg_from_array(c, is, KT_DTYPE_I64, ids);
    KtTensor *upd = kt_tg_from_array(c, us, KT_DTYPE_I64, uds);
    KtTensor *out = kt_tg_scatter_new(c, idx, upd, 0, ods);
    CHECK(kt_tg_get_i(c, out, 2, 0, 0, 0, 0) == 0);
    CHECK(kt_tg_get_i(c, out, 2, 1, 0, 0, 0) == 40);
    CHECK(kt_tg_get_i(c, out, 2, 1, 1, 0, 0) == 60);
    kt_drop(c, &out->h);
    kt_drop(c, &upd->h);
    kt_drop(c, &idx->h);
    kt_drop(c, &us->h);
    kt_drop(c, &is->h);
    kt_drop(c, &ods->h);
    kt_drop(c, &uds->h);
    kt_drop(c, &ids->h);
}

static void test_unused_stride(KtCtx *c, void *arg) {
    (void)arg;
    for (int width = 0; width <= 1; width++) {
        /* No element uses the inner stride. Converting it to bytes would overflow. */
        int64_t dims[] = {2, width}, strides[] = {1, INT64_MAX};
        double data[] = {2.0, 3.0};
        KtStorage *s = kt_storage_new(c, KT_DTYPE_F64, data, sizeof data);
        KtShape *shape = kt_shape_new(c, 2, dims, strides);
        KtTensor *t = kt_tensor_new(c, s, shape, 0);
        CHECK(kt_tg_sum_f(c, t, 1) == (width ? 5.0 : 0.0));
        kt_drop(c, &t->h);
    }
}

int main(void) {
    expect_trap(trap_pad_negative, KT_ERR_BOUNDS);
    expect_trap(trap_pad_overflow, KT_ERR_OVERFLOW);
    expect_trap(trap_slice_overflow, KT_ERR_BOUNDS);
    expect_trap(trap_scatter_new_bool, KT_ERR_INVALID);

    KtCtx *c = kt_ctx_new();
    CHECK(c != NULL);
    CHECK(kt_ctx_run(c, test_scatter_new_intlike, NULL) == K_OK);
    CHECK(kt_ctx_run(c, test_unused_stride, NULL) == K_OK);
    CHECK(kt_stats(c).live_bytes == 0);
    kt_ctx_free(c);
    puts("GLUE_C_ASAN_OK");
    return 0;
}
"#;
    let src_path = dir.write("glue_driver.c", c_src);
    let bin_path = dir.0.join("glue_driver");

    let mut cc = Command::new(&opts.cc[0]);
    cc.args(&opts.cc[1..])
        .args(compile_flags(&opts))
        .arg("-Wpedantic")
        .arg("-fno-sanitize-recover=all")
        .arg("-I")
        .arg(&rt.include_dir)
        .arg(&src_path)
        .arg(&rt.archive_path)
        .args(link_args(&opts))
        .arg("-lm")
        .arg("-o")
        .arg(&bin_path);
    let cc_out = cc.output().expect("compile glue_driver");
    assert!(
        cc_out.status.success(),
        "compile glue_driver failed:\n{}",
        text(&cc_out.stderr)
    );

    let run = Command::new(&bin_path)
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .expect("run glue_driver");
    assert_clean_sanitizers("glue_driver", &text(&run.stderr));
    assert!(
        run.status.success() && text(&run.stdout).contains("GLUE_C_ASAN_OK"),
        "glue_driver failed:\nstdout:\n{}\nstderr:\n{}",
        text(&run.stdout),
        text(&run.stderr)
    );
}
