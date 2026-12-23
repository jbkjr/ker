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

    // scatter_add on Bool is rejected at check time with E_TENSOR_DTYPE
    let sb_file = dir.write(
        "scatter_bool.ker",
        r#"fn main() ! Console {
  let base: Tensor[Bool, (Fin[2], Fin[1])] = tensor::from_array([true, false])
  let idx: Tensor[Int, Fin[1]] = tensor::from_array([0])
  let upd: Tensor[Bool, (Fin[1], Fin[1])] = tensor::from_array([true])
  println(show(tensor::scatter_add(base, idx, upd)))
}
"#,
    );
    let sb_name = sb_file.file_name().unwrap().to_str().unwrap();
    let sb_ev = ker_in(&dir.0, &["run", "--eval", sb_name]);
    assert_ne!(code(&sb_ev), 0);
    assert!(text(&sb_ev.stderr).contains("-- TENSOR DTYPE"), "eval bool scatter_add:\n{}", text(&sb_ev.stderr));
    let sb_nat = ker_in(&dir.0, &["run", "--native-only", sb_name]);
    assert_ne!(code(&sb_nat), 0, "native bool scatter_add must be rejected");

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
    // Rejected by the checker, before any `E_TENSOR_DTYPE` trap at run time.
    assert!(text(&bs_ev.stderr).contains("-- TENSOR DTYPE"), "eval bool sum:\n{}", text(&bs_ev.stderr));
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

#[test]
fn shared_handles_trap_on_double_drop_and_use_after_drop() {
    let dir = TempDir::new("shared_handles");
    let src = r#"let global_arr: Array[Int] = [10, 20, 30, 40]
let global_t: Tensor[Float, Fin[4]] = tensor::full(2.5)

pub fn get_global() -> Array[Int] {
  global_arr
}

pub fn sum_global() -> Int {
  global_arr[0] + global_arr[1] + global_arr[2] + global_arr[3]
}

pub fn read_arr(a: Array[Int]) -> Int {
  a[0]
}

pub fn get_global_tensor() -> Tensor[Float, Fin[4]] {
  global_t
}

pub fn sum_global_tensor() -> Float {
  tensor::sum_strict(global_t)
}
"#;
    dir.write("handles.ker", src);
    let lib_name = if cfg!(target_os = "macos") { "libhandles.dylib" } else { "libhandles.so" };
    let build = ker_in(
        &dir.0,
        &["build", "--shared", "--asan", "-o", lib_name, "--emit-header", "handles.h", "handles.ker"],
    );
    assert_ok("ker build --shared --asan handles.ker", &build);

    let c_src = r#"#include "handles.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    /* 1. Double kt_handle_drop on a global (rc > 1) must trap on the 2nd drop (no UAF). */
    {
        KtCtx *ctx = kt_ctx_new();
        assert(ctx);
        KtOpaqueHandle *h = NULL;
        assert(kt_export_get_global(ctx, &h) == KT_STATUS_OK && h != NULL);
        assert(kt_handle_drop(ctx, h) == KT_STATUS_OK && !kt_ctx_poisoned(ctx));
        assert(kt_handle_drop(ctx, h) == KT_STATUS_TRAP && kt_ctx_poisoned(ctx));
        kt_ctx_free(ctx);
    }

    /* 2. Use-after-drop on an export parameter must trap even while rc > 0 remains in global. */
    {
        KtCtx *ctx = kt_ctx_new();
        assert(ctx);
        KtOpaqueHandle *h = NULL;
        assert(kt_export_get_global(ctx, &h) == KT_STATUS_OK && h != NULL);
        assert(kt_handle_drop(ctx, h) == KT_STATUS_OK && !kt_ctx_poisoned(ctx));
        int64_t v = 0;
        assert(kt_export_read_arr(ctx, h, &v) == KT_STATUS_TRAP && kt_ctx_poisoned(ctx));
        kt_ctx_free(ctx);
    }

    /* 3. Issuing the same global twice allows exactly two drops and keeps the global alive. */
    {
        KtCtx *ctx = kt_ctx_new();
        assert(ctx);
        KtOpaqueHandle *h1 = NULL, *h2 = NULL;
        assert(kt_export_get_global(ctx, &h1) == KT_STATUS_OK);
        assert(kt_export_get_global(ctx, &h2) == KT_STATUS_OK && h1 == h2);
        assert(kt_handle_drop(ctx, h1) == KT_STATUS_OK);
        int64_t v = 0, s = 0;
        assert(kt_export_read_arr(ctx, h2, &v) == KT_STATUS_OK && v == 10);
        assert(kt_handle_drop(ctx, h2) == KT_STATUS_OK);
        assert(kt_export_sum_global(ctx, &s) == KT_STATUS_OK && s == 100);
        assert(kt_handle_drop(ctx, h2) == KT_STATUS_TRAP && kt_ctx_poisoned(ctx));
        kt_ctx_free(ctx);
    }

    /* 4. Tensor shims (_tensor_meta, _tensor_to_dlpack, _tensor_drop) also reject dropped handles. */
    {
        KtCtx *ctx = kt_ctx_new();
        assert(ctx);
        KtHandle th = NULL;
        assert(kt_export_get_global_tensor(ctx, &th) == KT_STATUS_OK && th != NULL);
        handles_tensor_drop(ctx, th);
        assert(!kt_ctx_poisoned(ctx));
        uint16_t dt = 0;
        uint32_t nd = 0;
        int64_t shape[4] = {0};
        assert(handles_tensor_meta(ctx, th, &dt, &nd, shape, 4) == KT_STATUS_INVALID && !kt_ctx_poisoned(ctx));
        DLManagedTensor *dlm = NULL;
        assert(handles_tensor_to_dlpack(ctx, th, &dlm) == KT_STATUS_INVALID && !kt_ctx_poisoned(ctx));
        double sum = 0.0;
        assert(kt_export_sum_global_tensor(ctx, &sum) == KT_STATUS_OK && sum == 10.0);
        /* Second tensor_drop traps and poisons ctx rather than freeing global_t. */
        handles_tensor_drop(ctx, th);
        assert(kt_ctx_poisoned(ctx));
        kt_ctx_free(ctx);
    }

    puts("SHARED_HANDLES_OK");
    return 0;
}
"#;
    let drv_c = dir.write("drv.c", c_src);
    let drv_bin = dir.0.join("drv");
    let lib_path = dir.0.join(lib_name);
    let cc_out = Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"])
        .arg("-I")
        .arg(&dir.0)
        .arg(&drv_c)
        .arg(&lib_path)
        .arg(format!("-Wl,-rpath,{}", dir.0.display()))
        .arg("-o")
        .arg(&drv_bin)
        .output()
        .expect("compile handles drv");
    assert!(cc_out.status.success(), "compile handles drv failed:\n{}", text(&cc_out.stderr));

    let run = Command::new(&drv_bin)
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .expect("run handles drv");
    assert_clean_sanitizers("handles drv", &text(&run.stderr));
    assert!(
        run.status.success() && text(&run.stdout).contains("SHARED_HANDLES_OK"),
        "handles drv failed:\nstdout:\n{}\nstderr:\n{}",
        text(&run.stdout),
        text(&run.stderr)
    );
}

#[test]
fn shared_container_and_closure_handles_are_type_checked() {
    let dir = TempDir::new("shared_types");
    let src = r#"use std::dict
use std::set
use std::sorted_dict

pub struct A { x: Int, y: Int, z: Int }
pub struct B { s: String }

pub fn mk_dict_int() -> Dict[Int, Int] {
  dict::insert(dict::empty(), 1, 99999999)
}

pub fn read_dict_int(d: Dict[Int, Int]) -> Int {
  match dict::get(d, 1) {
    Some(v) => v,
    None => -1,
  }
}

pub fn read_dict_bool(d: Dict[Int, Bool]) -> Bool {
  match dict::get(d, 1) {
    Some(b) => b,
    None => false,
  }
}

pub fn mk_set_int() -> Set[Int] {
  set::insert(set::empty(), 7)
}

pub fn len_set_int(s: Set[Int]) -> Int {
  set::len(s)
}

pub fn len_sdict_ss(d: SortedDict[String, String]) -> Int {
  sorted_dict::len(d)
}

pub fn mk_arr_a() -> Array[A] {
  [A { x: 1, y: 2, z: 3 }]
}

pub fn read_arr_b(xs: Array[B]) -> String {
  xs[0].s
}

pub fn mk_clo_dii() -> (Dict[Int, Int]) -> Int {
  fn(d: Dict[Int, Int]) {
    match dict::get(d, 1) {
      Some(v) => v,
      None => -1,
    }
  }
}

pub fn call_clo_dii(f: (Dict[Int, Int]) -> Int) -> Int {
  f(dict::insert(dict::empty(), 1, 42))
}

pub fn call_clo_dss(f: (Dict[String, String]) -> Int) -> Int {
  f(dict::insert(dict::empty(), "k", "v"))
}
"#;
    dir.write("containers.ker", src);
    let lib_name = if cfg!(target_os = "macos") { "libcontainers.dylib" } else { "libcontainers.so" };
    let build = ker_in(
        &dir.0,
        &[
            "build",
            "--shared",
            "-o",
            lib_name,
            "--emit-header",
            "containers.h",
            "--emit-python",
            "containers.py",
            "containers.ker",
        ],
    );
    assert_ok("ker build --shared containers.ker", &build);

    // 1. C boundary checks reject mismatched Dict, Set vs SortedDict, Array[A] vs Array[B], and closures.
    let c_src = r#"#include "containers.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    /* Valid controls */
    {
        KtCtx *ctx = kt_ctx_new();
        KtOpaqueHandle *d = NULL, *s = NULL, *f = NULL;
        int64_t v = 0, n = 0, r = 0;
        assert(kt_export_mk_dict_int(ctx, &d) == KT_STATUS_OK);
        assert(kt_export_read_dict_int(ctx, d, &v) == KT_STATUS_OK && v == 99999999);
        assert(kt_export_mk_set_int(ctx, &s) == KT_STATUS_OK);
        assert(kt_export_len_set_int(ctx, s, &n) == KT_STATUS_OK && n == 1);
        assert(kt_export_mk_clo_dii(ctx, &f) == KT_STATUS_OK);
        assert(kt_export_call_clo_dii(ctx, f, &r) == KT_STATUS_OK && r == 42);
        assert(kt_handle_drop(ctx, d) == KT_STATUS_OK);
        assert(kt_handle_drop(ctx, s) == KT_STATUS_OK);
        assert(kt_handle_drop(ctx, f) == KT_STATUS_OK);
        kt_ctx_free(ctx);
    }
    /* Dict[Int, Int] -> read_dict_bool(Dict[Int, Bool]) traps */
    {
        KtCtx *ctx = kt_ctx_new();
        KtOpaqueHandle *d = NULL;
        uint8_t b = 0;
        assert(kt_export_mk_dict_int(ctx, &d) == KT_STATUS_OK);
        assert(kt_export_read_dict_bool(ctx, d, &b) == KT_STATUS_TRAP && kt_ctx_poisoned(ctx));
        kt_ctx_free(ctx);
    }
    /* Set[Int] -> len_sdict_ss(SortedDict[String, String]) traps */
    {
        KtCtx *ctx = kt_ctx_new();
        KtOpaqueHandle *s = NULL;
        int64_t n = 0;
        assert(kt_export_mk_set_int(ctx, &s) == KT_STATUS_OK);
        assert(kt_export_len_sdict_ss(ctx, s, &n) == KT_STATUS_TRAP && kt_ctx_poisoned(ctx));
        kt_ctx_free(ctx);
    }
    /* Array[A] -> read_arr_b(Array[B]) traps */
    {
        KtCtx *ctx = kt_ctx_new();
        KtOpaqueHandle *a = NULL;
        KtBytesView out = {0};
        assert(kt_export_mk_arr_a(ctx, &a) == KT_STATUS_OK);
        assert(kt_export_read_arr_b(ctx, a, &out) == KT_STATUS_TRAP && kt_ctx_poisoned(ctx));
        kt_ctx_free(ctx);
    }
    /* (Dict[Int, Int]) -> Int passed to call_clo_dss((Dict[String, String]) -> Int) traps */
    {
        KtCtx *ctx = kt_ctx_new();
        KtOpaqueHandle *f = NULL;
        int64_t r = 0;
        assert(kt_export_mk_clo_dii(ctx, &f) == KT_STATUS_OK);
        assert(kt_export_call_clo_dss(ctx, f, &r) == KT_STATUS_TRAP && kt_ctx_poisoned(ctx));
        kt_ctx_free(ctx);
    }
    puts("CONTAINERS_C_OK");
    return 0;
}
"#;
    let drv_c = dir.write("containers_drv.c", c_src);
    let drv_bin = dir.0.join("containers_drv");
    let lib_path = dir.0.join(lib_name);
    let cc_out = Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra"])
        .arg("-I")
        .arg(&dir.0)
        .arg(&drv_c)
        .arg(&lib_path)
        .arg(format!("-Wl,-rpath,{}", dir.0.display()))
        .arg("-o")
        .arg(&drv_bin)
        .output()
        .expect("compile containers drv");
    assert!(cc_out.status.success(), "compile containers drv failed:\n{}", text(&cc_out.stderr));
    let run = Command::new(&drv_bin).output().expect("run containers drv");
    assert!(
        run.status.success() && text(&run.stdout).contains("CONTAINERS_C_OK"),
        "containers drv failed:\nstdout:\n{}\nstderr:\n{}",
        text(&run.stdout),
        text(&run.stderr)
    );

    // 2. Python KerHandle._kind checks reject every mismatch with TypeError.
    let py_check = r#"
import sys
sys.path.insert(0, sys.argv[1])
import containers as m

with m.KerContext() as ctx:
    d_ii = ctx.mk_dict_int()
    s_i = ctx.mk_set_int()
    a_a = ctx.mk_arr_a()
    f_dii = ctx.mk_clo_dii()

    assert ctx.read_dict_int(d_ii) == 99999999
    assert ctx.len_set_int(s_i) == 1
    assert ctx.call_clo_dii(f_dii) == 42

    for fn, arg, label in [
        (ctx.read_dict_bool, d_ii, "Dict[Int,Int] -> Dict[Int,Bool]"),
        (ctx.len_sdict_ss, s_i, "Set[Int] -> SortedDict[String,String]"),
        (ctx.read_arr_b, a_a, "Array[A] -> Array[B]"),
        (ctx.call_clo_dss, f_dii, "clo(Dict[Int,Int]) -> clo(Dict[String,String])"),
    ]:
        try:
            fn(arg)
            raise AssertionError(f"expected TypeError for {label}")
        except TypeError:
            pass

    d_ii.close()
    s_i.close()
    a_a.close()
    f_dii.close()

print("CONTAINERS_PY_OK")
"#;
    let py_script = dir.write("check_containers.py", py_check);
    let py_run = Command::new("python3")
        .arg(&py_script)
        .arg(&dir.0)
        .output()
        .expect("run python3 containers");
    assert!(
        py_run.status.success() && text(&py_run.stdout).contains("CONTAINERS_PY_OK"),
        "containers python failed:\nstdout:\n{}\nstderr:\n{}",
        text(&py_run.stdout),
        text(&py_run.stderr)
    );
}

#[test]
fn a_null_context_is_refused_and_a_cross_thread_drop_traps() {
    let dir = TempDir::new("null_ctx");
    dir.write("nullctx.ker", "pub fn id(x: Int) -> Int { x }\n");
    let lib_name = if cfg!(target_os = "macos") { "libnullctx.dylib" } else { "libnullctx.so" };
    let build = ker_in(
        &dir.0,
        &["build", "--shared", "--asan", "-o", lib_name, "--emit-header", "nullctx.h", "nullctx.ker"],
    );
    assert_ok("ker build --shared --asan nullctx.ker", &build);

    let c_src = r#"#include "nullctx.h"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>

typedef struct {
    KtCtx *ctx;
    int32_t drop_st;
    int32_t err_ret;
    uint32_t err_code;
    uint32_t err_span;
    const char *err_msg;
} WorkerArg;

static void *worker(void *raw) {
    WorkerArg *a = (WorkerArg *)raw;
    a->drop_st = kt_handle_drop(a->ctx, NULL);
    a->err_ret = kt_ctx_error(a->ctx, &a->err_code, &a->err_span, &a->err_msg);
    return NULL;
}

int main(void) {
    /* 1. NULL KtCtx* guards (fail-closed, no SEGV/UB) */
    assert(kt_ctx_poisoned(NULL) == 1);
    uint32_t code = 99, span = 99;
    const char *msg = "sentinel";
    assert(kt_ctx_error(NULL, &code, &span, &msg) == 0);
    assert(code == 0 && span == 0 && msg == NULL);
    assert(kt_ctx_error(NULL, NULL, NULL, NULL) == 0);

    /* 2. Cross-thread kt_handle_drop(ctx, NULL) traps with KT_ERR_THREAD */
    KtCtx *ctx = kt_ctx_new();
    assert(ctx && !kt_ctx_poisoned(ctx));
    WorkerArg arg = { ctx, 0, 0, 0, 0, NULL };
    pthread_t th;
    assert(pthread_create(&th, NULL, worker, &arg) == 0);
    assert(pthread_join(th, NULL) == 0);
    assert(arg.drop_st == KT_STATUS_TRAP);
    assert(arg.err_ret == 1 && arg.err_code == 4U /* KT_ERR_THREAD */ && arg.err_msg != NULL);
    assert(!kt_ctx_poisoned(ctx));
    assert(kt_handle_drop(ctx, NULL) == KT_STATUS_OK);
    kt_ctx_free(ctx);

    puts("NULLCTX_OK");
    return 0;
}
"#;
    let drv_c = dir.write("nullctx_drv.c", c_src);
    let drv_bin = dir.0.join("nullctx_drv");
    let lib_path = dir.0.join(lib_name);
    let cc_out = Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"])
        .arg("-I")
        .arg(&dir.0)
        .arg(&drv_c)
        .arg(&lib_path)
        .arg(format!("-Wl,-rpath,{}", dir.0.display()))
        .arg("-lpthread")
        .arg("-o")
        .arg(&drv_bin)
        .output()
        .expect("compile nullctx drv");
    assert!(cc_out.status.success(), "compile nullctx drv failed:\n{}", text(&cc_out.stderr));

    let run = Command::new(&drv_bin)
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .expect("run nullctx drv");
    assert_clean_sanitizers("nullctx drv", &text(&run.stderr));
    assert!(
        run.status.success() && text(&run.stdout).contains("NULLCTX_OK"),
        "nullctx drv failed:\nstdout:\n{}\nstderr:\n{}",
        text(&run.stdout),
        text(&run.stderr)
    );
}

#[test]
fn int_conv2d_runs_natively_and_checks_overflow() {
    // Conv2d on Int and I32 tensors must agree on eval and native
    // (including inside total fn) and trap with E_TENSOR_OVERFLOW on integer overflow.
    let dir = TempDir::new("iconv2d");
    let ok_src = r#"total fn iconv64() -> Tensor[Int, (Fin[1], Fin[1], Fin[2], Fin[2])] {
  let x: Tensor[Int, (Fin[1], Fin[1], Fin[3], Fin[3])] = tensor::from_array([1, 2, 3, 4, 5, 6, 7, 8, 9])
  let w: Tensor[Int, (Fin[1], Fin[1], Fin[2], Fin[2])] = tensor::from_array([1, 0, 0, -1])
  tensor::conv2d(x, w)
}

total fn iconv32() -> Tensor[I32, (Fin[1], Fin[1], Fin[1], Fin[1])] {
  let two: I32 = 2
  let three: I32 = 3
  let x: Tensor[I32, (Fin[1], Fin[1], Fin[2], Fin[2])] = tensor::full(two)
  let w: Tensor[I32, (Fin[1], Fin[1], Fin[2], Fin[2])] = tensor::full(three)
  tensor::conv2d(x, w)
}

fn main() ! Console {
  println(show(iconv64()))
  println(show(iconv32()))
}
"#;
    dir.write("iconv_ok.ker", ok_src);
    let out = run_parity(&dir.0, "iconv_ok.ker");
    assert_eq!(out, "tensor([[[[-4, -4], [-4, -4]]]])\ntensor([[[[24]]]])\n");

    assert_traps_both(
        &dir.0,
        "iconv64_ovf",
        r#"fn main() ! Console {
  let x: Tensor[Int, (Fin[1], Fin[1], Fin[1], Fin[2])] = tensor::from_array([9223372036854775807, 1])
  let w: Tensor[Int, (Fin[1], Fin[1], Fin[1], Fin[2])] = tensor::from_array([1, 1])
  let y: Tensor[Int, (Fin[1], Fin[1], Fin[1], Fin[1])] = tensor::conv2d(x, w)
  println(show(y))
}
"#,
        "E_TENSOR_OVERFLOW",
    );
    assert_traps_both(
        &dir.0,
        "iconv32_ovf",
        r#"fn main() ! Console {
  let big: I32 = 2147483647
  let one: I32 = 1
  let x: Tensor[I32, (Fin[1], Fin[1], Fin[1], Fin[2])] = tensor::from_array([big, one])
  let w: Tensor[I32, (Fin[1], Fin[1], Fin[1], Fin[2])] = tensor::from_array([one, one])
  let y: Tensor[I32, (Fin[1], Fin[1], Fin[1], Fin[1])] = tensor::conv2d(x, w)
  println(show(y))
}
"#,
        "E_TENSOR_OVERFLOW",
    );
}

#[test]
fn scatter_add_zero_width_still_bounds_checks_indices() {
    // Scatter_add with a zero-width trailing axis must still trap
    // E_TENSOR_BOUNDS when an index is out of range on both eval and native.
    let dir = TempDir::new("scatter_z");
    assert_traps_both(
        &dir.0,
        "scatter_oob_z",
        r#"fn main() ! Console {
  let base: Tensor[Float, (Fin[1], Fin[0])] = tensor::zeros()
  let ids: Tensor[Int, Fin[1]] = tensor::from_array([9])
  let upd: Tensor[Float, (Fin[1], Fin[0])] = tensor::zeros()
  println(show(tensor::shape(tensor::scatter_add(base, ids, upd))))
}
"#,
        "E_TENSOR_BOUNDS",
    );
    assert_traps_both(
        &dir.0,
        "scatter_neg_z",
        r#"fn main() ! Console {
  let base: Tensor[Float, (Fin[1], Fin[0])] = tensor::zeros()
  let ids: Tensor[Int, Fin[1]] = tensor::from_array([-1])
  let upd: Tensor[Float, (Fin[1], Fin[0])] = tensor::zeros()
  println(show(tensor::shape(tensor::scatter_add(base, ids, upd))))
}
"#,
        "E_TENSOR_BOUNDS",
    );
}

/// A shape the checker cannot tell claims nothing: the elementwise operations
/// compare the shapes when they run, and `softmax` finds its last axis.
#[test]
fn tensors_of_undetermined_shape_combine_when_their_run_time_shapes_agree() {
    let dir = TempDir::new("free_shapes_agree");
    dir.write(
        "diffs.ker",
        r#"fn diffs(xs: Array[Float]) -> Array[Float] {
  let n = len(xs) - 1
  with x <- tensor::sized(xs)
  let next = tensor::slice(x, [1], [n])
  let prev = tensor::slice(x, [0], [n])
  tensor::to_array(next - prev)
}
fn main() ! Console {
  println(show(diffs([1.0, 4.0, 9.0, 16.0])))
  let m: Tensor[Float, (Fin[2], Fin[2])] = tensor::ones()
  let row = tensor::slice(m, [0, 0], [1, 2])
  println(show(tensor::select(tensor::gt(row, row), row, tensor::neg(row))))
  println(show(tensor::softmax(row)))
}
"#,
    );
    assert_eq!(run_parity(&dir.0, "diffs.ker"), "[3.0, 5.0, 7.0]\ntensor([[-1.0, -1.0]])\ntensor([[0.5, 0.5]])\n");
}

#[test]
fn tensors_of_undetermined_shape_trap_when_their_run_time_shapes_differ() {
    let dir = TempDir::new("free_shapes_differ");
    for (name, e, shapes) in [
        ("add", "f(0, 3) + f(3, 1)", "[3] and [1]"),
        ("compare", "tensor::lt(f(0, 1), f(0, 4))", "[1] and [4]"),
        ("select", "tensor::select(tensor::gt(f(0, 2), f(1, 2)), f(0, 2), f(3, 1))", "[2] and [1]"),
    ] {
        let src = format!("fn main() ! Console {{\n  let x: Tensor[Float, Fin[4]] = tensor::from_array([1.0, 2.0, 3.0, 4.0])\n  let f = fn(k: Int, n: Int) {{ tensor::slice(x, [k], [n]) }}\n  println(show({e}))\n}}\n");
        assert_traps_both(&dir.0, name, &src, &format!("E_TENSOR_SHAPE: `{name}` needs tensors of one shape, got {shapes}"));
        let eval = ker_in(&dir.0, &["run", "--eval", &format!("{name}.ker")]);
        assert!(text(&eval.stderr).starts_with("-- RUNTIME ERROR: TENSOR SHAPE -"), "{name}:\n{}", text(&eval.stderr));
    }
}

#[test]
fn from_array_of_a_literal_is_a_vector_when_nothing_else_decides_its_shape() {
    let dir = TempDir::new("literal_shape");
    dir.write(
        "literal.ker",
        r#"fn main() ! Console {
  var total = tensor::reduce_sum(tensor::cast_f32(tensor::from_array([0.0])))
  println(show(total))
  let v = tensor::from_array([1.0, 2.0, 3.0])
  println(show(v + v))
  let m: Tensor[Float, (Fin[2], Fin[2])] = tensor::from_array([1.0, 2.0, 3.0, 4.0])
  println(show(m))
}
"#,
    );
    assert_eq!(run_parity(&dir.0, "literal.ker"), "0.0\ntensor([2.0, 4.0, 6.0])\ntensor([[1.0, 2.0], [3.0, 4.0]])\n");
}

#[test]
fn cast_int_to_f32_and_bf16_single_rounds_without_f64_double_rounding() {
    // Int -> F32 / BF16 must single-round (IEEE 754 RNE), never
    // double-round through f64, on the host and on a device. Exact expected bytes
    // verified against exact rationals.
    let dir = TempDir::new("cast_rne");
    let src = r#"@kernel
total fn casts(a: Tensor[Int, Fin[5]], b: Tensor[Int, Fin[5]]) -> (Tensor[F32, Fin[5]], Tensor[BF16, Fin[5]]) {
  (tensor::cast_f32(a), tensor::cast_bf16(b))
}
fn on_device(a: Tensor[Int, Fin[5]], b: Tensor[Int, Fin[5]]) -> Unit ! {Console, DeviceOpen, Throw[DeviceError]} {
  with dev <- device::open("reference")
  let (x, y) = device::compile(dev, casts)(device::to_device(dev, a), device::to_device(dev, b))
  println("f32={show(tensor::to_bytes(device::to_host(dev, x)))}")
  println("bf16={show(tensor::to_bytes(device::to_host(dev, y)))}")
}
fn main() ! {Console, DeviceOpen, Throw[DeviceError]} {
  let f32_cases: Tensor[Int, Fin[5]] = tensor::from_array([
    9007199791611905,
    9007200865353727,
    -9007199791611905,
    9007199791611904,
    -9223372036854775807 - 1
  ])
  let bf16_cases: Tensor[Int, Fin[5]] = tensor::from_array([
    9042383626829825,
    9112752371007487,
    18084767253659649,
    9042383626829824,
    9223372036854775807
  ])
  println("f32={show(tensor::to_bytes(tensor::cast_f32(f32_cases)))}")
  println("bf16={show(tensor::to_bytes(tensor::cast_bf16(bf16_cases)))}")
  on_device(f32_cases, bf16_cases)
}
"#;
    dir.write("cast_rne.ker", src);
    let out = run_parity(&dir.0, "cast_rne.ker");
    let lines: Vec<&str> = out.lines().collect();
    // F32 LE bytes:
    //   9007199791611905  -> 0x5a000001 -> \x01\x00\x00Z
    //   9007200865353727  -> 0x5a000001 -> \x01\x00\x00Z
    //   -9007199791611905 -> 0xda000001 -> \x01\x00\x00\xda
    //   9007199791611904  -> 0x5a000000 -> \x00\x00\x00Z  (exact midpoint -> tie to even)
    //   -2^63             -> 0xdf000000 -> \x00\x00\x00\xdf
    assert_eq!(
        lines[0],
        r#"f32=b"\x01\x00\x00Z\x01\x00\x00Z\x01\x00\x00\xda\x00\x00\x00Z\x00\x00\x00\xdf""#
    );
    // BF16 LE bytes:
    //   9042383626829825  -> 0x5a01 -> \x01Z
    //   9112752371007487  -> 0x5a01 -> \x01Z
    //   18084767253659649 -> 0x5a81 -> \x81Z
    //   9042383626829824  -> 0x5a00 -> \x00Z  (exact midpoint -> tie to even)
    //   2^63 - 1          -> 0x5f00 -> \x00_  (rounds to 2^63)
    assert_eq!(
        lines[1],
        r#"bf16=b"\x01Z\x01Z\x81Z\x00Z\x00_""#
    );
    assert_eq!(lines[2..], lines[..2], "the device rounds as the host does");
}

#[test]
fn shared_handle_specs_keep_their_surface_types() {
    let dir = TempDir::new("handle_specs");
    dir.write("a.ker", "pub struct Foo { s: String }\n");
    dir.write("b.ker", "pub struct Foo { s: String }\n");
    let src = r#"use a
use b

effect Boom { boom() -> Int }

pub fn mk_arr_int() -> Array[Int] { [-1] }
pub fn mk_tensor() -> Tensor[Float, Fin[4]] { tensor::full(1.0) }
pub total fn read_fin(xs: Array[Fin[4]], t: Tensor[Float, Fin[4]]) -> Float
  requires len(xs) > 0
{ t[xs[0]] }

pub fn mk_some_int() -> Option[Int] { Some(0) }
pub total fn is_none_fin0(o: Option[Fin[0]]) -> Bool { match o { None => true, Some(_) => false } }

pub fn mk_arr_f32() -> Array[F32] { [(100000.0 : F32)] }
pub fn read_f16_len(xs: Array[F16]) -> Int { len(xs) }
pub fn read_bf16_len(xs: Array[BF16]) -> Int { len(xs) }

pub fn mk_clo_pure() -> (() -> Int ! {}) { fn() { 7 } }
pub fn mk_clo_console() -> (() -> Int ! Console) { fn() { println("IMPURE"); 99 } }
pub fn mk_clo_boom() -> (() -> Int ! Boom) { fn() { boom() } }
pub total fn call_total(f: () -> Int ! {}) -> Int { f() }

pub fn mk_clo_rand() -> ((Int) -> Int ! Rand) { fn(x: Int) { x + rand_int(0, 100) } }
pub fn run_par(f: (Int) -> Int) -> Array[Int] ! {Diverge} { par_map([1, 2], f) }

pub fn mk_clo_io1() -> (() -> Int ! {Stdout, Stderr}) { fn() { println("a"); eprintln("b"); 1 } }
pub fn call_io2(f: () -> Int ! {Stderr, Stdout}) -> Int ! {Stdout, Stderr} { f() }

pub fn mk_a() -> a::Foo { a::Foo { s: "a" } }
pub fn mk_b() -> b::Foo { b::Foo { s: "b" } }
pub fn read_b(v: b::Foo) -> String { v.s }
"#;
    dir.write("specs.ker", src);
    let lib_name = if cfg!(target_os = "macos") { "libspecs.dylib" } else { "libspecs.so" };
    let build = ker_in(
        &dir.0,
        &["build", "--shared", "-o", lib_name, "--emit-header", "specs.h", "--emit-python", "specs.py", "specs.ker"],
    );
    assert_ok("ker build --shared specs.ker", &build);

    // 1. Python checks: non-poisoning TypeError on every mismatch, exact kinds, and row-order agreement.
    let py_check = r#"
import sys
sys.path.insert(0, sys.argv[1])
import specs as m

with m.KerContext() as ctx:
    arr_i = ctx.mk_arr_int()
    ten = ctx.mk_tensor()
    some_i = ctx.mk_some_int()
    arr_f32 = ctx.mk_arr_f32()
    clo_pure = ctx.mk_clo_pure()
    clo_con = ctx.mk_clo_console()
    clo_boom = ctx.mk_clo_boom()
    clo_rand = ctx.mk_clo_rand()
    clo_io1 = ctx.mk_clo_io1()
    fa = ctx.mk_a()
    fb = ctx.mk_b()

    assert ctx.call_total(clo_pure) == 7
    assert ctx.call_io2(clo_io1) == 1
    assert ctx.read_b(fb) == b"b"
    assert fa.kind == "a::Foo", fa.kind
    assert fb.kind == "b::Foo", fb.kind

    mismatches = [
        ("Array[Int] -> Array[Fin[4]]", lambda: ctx.read_fin(arr_i, ten)),
        ("Option[Int] -> Option[Fin[0]]", lambda: ctx.is_none_fin0(some_i)),
        ("Array[F32] -> Array[F16]", lambda: ctx.read_f16_len(arr_f32)),
        ("Array[F32] -> Array[BF16]", lambda: ctx.read_bf16_len(arr_f32)),
        ("clo Console -> pure", lambda: ctx.call_total(clo_con)),
        ("clo Boom -> pure", lambda: ctx.call_total(clo_boom)),
        ("clo Rand -> pure par_map", lambda: ctx.run_par(clo_rand)),
        ("a::Foo -> b::Foo", lambda: ctx.read_b(fa)),
    ]
    for label, call in mismatches:
        try:
            call()
            raise AssertionError(f"expected TypeError for {label}")
        except TypeError:
            assert not ctx.poisoned, f"ctx poisoned after TypeError for {label}"

    for h in [arr_i, ten, some_i, arr_f32, clo_pure, clo_con, clo_boom, clo_rand, clo_io1, fa, fb]:
        h.close()

print("SPECS_PY_OK")
"#;
    let py_script = dir.write("check_specs.py", py_check);
    let py_run = Command::new("python3")
        .arg(&py_script)
        .arg(&dir.0)
        .output()
        .expect("run python3 specs");
    assert!(
        py_run.status.success() && text(&py_run.stdout).contains("SPECS_PY_OK"),
        "specs python failed:\nstdout:\n{}\nstderr:\n{}",
        text(&py_run.stdout),
        text(&py_run.stderr)
    );

    // 2. C ABI checks: distinct type_tags reject mismatched handles with KT_STATUS_TRAP / invalid handle.
    let c_src = r#"#include "specs.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static void check_reject(int32_t st, KtCtx *ctx) {
    assert(st == KT_STATUS_TRAP);
    assert(kt_ctx_poisoned(ctx));
    uint32_t code = 0, span = 0;
    const char *msg = NULL;
    assert(kt_ctx_error(ctx, &code, &span, &msg) == 1);
    assert(msg != NULL && strstr(msg, "handle") != NULL);
    kt_ctx_free(ctx);
}

int main(void) {
    {
        KtCtx *ctx = kt_ctx_new();
        KtOpaqueHandle *arr_i = NULL, *ten = NULL;
        assert(kt_export_mk_arr_int(ctx, &arr_i) == KT_STATUS_OK);
        assert(kt_export_mk_tensor(ctx, &ten) == KT_STATUS_OK);
        double out = 0.0;
        int32_t st = kt_export_read_fin(ctx, arr_i, ten, &out);
        check_reject(st, ctx);
    }
    {
        KtCtx *ctx = kt_ctx_new();
        KtOpaqueHandle *arr_f32 = NULL;
        assert(kt_export_mk_arr_f32(ctx, &arr_f32) == KT_STATUS_OK);
        int64_t out = 0;
        int32_t st = kt_export_read_f16_len(ctx, arr_f32, &out);
        check_reject(st, ctx);
    }
    {
        KtCtx *ctx = kt_ctx_new();
        KtOpaqueHandle *clo_boom = NULL;
        assert(kt_export_mk_clo_boom(ctx, &clo_boom) == KT_STATUS_OK);
        int64_t out = 0;
        int32_t st = kt_export_call_total(ctx, clo_boom, &out);
        check_reject(st, ctx);
    }
    {
        KtCtx *ctx = kt_ctx_new();
        KtOpaqueHandle *fa = NULL;
        assert(kt_export_mk_a(ctx, &fa) == KT_STATUS_OK);
        KtBytesView out = {0};
        int32_t st = kt_export_read_b(ctx, fa, &out);
        check_reject(st, ctx);
    }
    printf("SPECS_C_OK\n");
    return 0;
}
"#;
    let drv_c = dir.write("specs_drv.c", c_src);
    let drv_bin = dir.0.join("specs_drv");
    let lib_path = dir.0.join(lib_name);
    let cc_out = Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra"])
        .arg("-I")
        .arg(&dir.0)
        .arg(&drv_c)
        .arg(&lib_path)
        .arg(format!("-Wl,-rpath,{}", dir.0.display()))
        .arg("-o")
        .arg(&drv_bin)
        .output()
        .expect("compile specs drv");
    assert!(cc_out.status.success(), "compile specs drv failed:\n{}", text(&cc_out.stderr));
    let run = Command::new(&drv_bin).output().expect("run specs drv");
    assert!(
        run.status.success() && text(&run.stdout).contains("SPECS_C_OK"),
        "specs c drv failed:\nstdout:\n{}\nstderr:\n{}",
        text(&run.stdout),
        text(&run.stderr)
    );
}

#[test]
fn shared_ffi_rounds_f16_and_bf16_scalar_arguments() {
    let dir = TempDir::new("half_params");
    let src = r#"pub fn id_f16(a: F16) -> F16 { a }
pub fn show_f16(a: F16) -> String { show(a) }
pub fn eq_f16(a: F16, b: F16) -> Bool { a == b }
pub fn f16_via_tensor(a: F16) -> F16 {
  let t: Tensor[F16, Fin[1]] = tensor::full(a)
  let i: Fin[1] = 0
  t[i]
}
pub fn id_bf16(a: BF16) -> BF16 { a }
pub fn show_bf16(a: BF16) -> String { show(a) }
"#;
    dir.write("half.ker", src);
    let lib_name = if cfg!(target_os = "macos") { "libhalf.dylib" } else { "libhalf.so" };
    let build = ker_in(
        &dir.0,
        &[
            "build",
            "--shared",
            "-o",
            lib_name,
            "--emit-header",
            "half.h",
            "--emit-python",
            "half.py",
            "half.ker",
        ],
    );
    assert_ok("ker build --shared half.ker", &build);

    let c_src = r#"#include "half.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    KtCtx *ctx = kt_ctx_new();
    float f = 0.0f;
    KtBytesView sv = {0};
    uint8_t eq = 0;

    assert(kt_export_id_f16(ctx, 100000.0f, &f) == KT_STATUS_OK);
    assert(isinf(f) && f > 0.0f);

    assert(kt_export_show_f16(ctx, 100000.0f, &sv) == KT_STATUS_OK);
    assert(sv.len == 3 && memcmp(sv.data, "inf", 3) == 0);

    float via = 0.0f;
    assert(kt_export_f16_via_tensor(ctx, 100000.0f, &via) == KT_STATUS_OK);
    assert(kt_export_eq_f16(ctx, 100000.0f, via, &eq) == KT_STATUS_OK);
    assert(eq == 1);

    assert(kt_export_f16_via_tensor(ctx, 1.0001f, &via) == KT_STATUS_OK);
    assert(kt_export_eq_f16(ctx, 1.0001f, via, &eq) == KT_STATUS_OK);
    assert(eq == 1);

    assert(kt_export_id_f16(ctx, 1.5f, &f) == KT_STATUS_OK);
    assert(f == 1.5f);

    assert(kt_export_id_bf16(ctx, 1.0001f, &f) == KT_STATUS_OK);
    assert(f == 1.0f);

    assert(kt_export_show_bf16(ctx, 1.0001f, &sv) == KT_STATUS_OK);
    assert(sv.len == 3 && memcmp(sv.data, "1.0", 3) == 0);

    assert(kt_export_id_bf16(ctx, -2.5f, &f) == KT_STATUS_OK);
    assert(f == -2.5f);

    kt_ctx_free(ctx);
    printf("HALF_OK\n");
    return 0;
}
"#;
    let drv_c = dir.write("half_drv.c", c_src);
    let drv_bin = dir.0.join("half_drv");
    let lib_path = dir.0.join(lib_name);
    let cc_out = Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra"])
        .arg("-I")
        .arg(&dir.0)
        .arg(&drv_c)
        .arg(&lib_path)
        .arg(format!("-Wl,-rpath,{}", dir.0.display()))
        .arg("-o")
        .arg(&drv_bin)
        .output()
        .expect("compile half drv");
    assert!(cc_out.status.success(), "compile half drv failed:\n{}", text(&cc_out.stderr));
    let run = Command::new(&drv_bin).output().expect("run half drv");
    assert!(
        run.status.success() && text(&run.stdout).contains("HALF_OK"),
        "half drv failed:\nstdout:\n{}\nstderr:\n{}",
        text(&run.stdout),
        text(&run.stderr)
    );
}

#[test]
fn tensor_shims_check_the_thread_before_poison_or_null_handles() {
    let dir = TempDir::new("shim_thread");
    let src = r#"pub fn make_tensor() -> Tensor[Float, Fin[2]] {
  tensor::full(1.0)
}
pub fn bomb(d: Int) -> Int {
  int::quot(10, d)
}
"#;
    dir.write("shim.ker", src);
    let lib_name = if cfg!(target_os = "macos") { "libshim.dylib" } else { "libshim.so" };
    let build = ker_in(
        &dir.0,
        &[
            "build",
            "--shared",
            "-o",
            lib_name,
            "--emit-header",
            "shim.h",
            "shim.ker",
        ],
    );
    assert_ok("ker build --shared shim.ker", &build);

    let c_src = r#"#include "shim.h"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>

typedef struct {
    KtCtx *ctx;
    KtHandle th;
    int32_t st;
    int32_t er;
    uint32_t code;
    const char *msg;
} Arg;

static void *worker_meta(void *raw) {
    Arg *a = (Arg *)raw;
    uint16_t dt = 0;
    uint32_t nd = 0;
    int64_t sh[4] = {0};
    a->st = shim_tensor_meta(a->ctx, a->th, &dt, &nd, sh, 4);
    a->er = kt_ctx_error(a->ctx, &a->code, NULL, &a->msg);
    return NULL;
}

static void *worker_drop_null(void *raw) {
    Arg *a = (Arg *)raw;
    shim_tensor_drop(a->ctx, NULL);
    a->er = kt_ctx_error(a->ctx, &a->code, NULL, &a->msg);
    return NULL;
}

int main(void) {
    /* 1. Poisoned ctx called from worker thread must report KT_ERR_THREAD (4), not stale KT_ERR_ARITH (7). */
    {
        KtCtx *ctx = kt_ctx_new();
        KtHandle th = NULL;
        int64_t out = 0;
        assert(kt_export_make_tensor(ctx, &th) == KT_STATUS_OK);
        assert(kt_export_bomb(ctx, 0, &out) == KT_STATUS_TRAP && kt_ctx_poisoned(ctx));
        Arg a = { ctx, th, 0, 0, 0, NULL };
        pthread_t t;
        assert(pthread_create(&t, NULL, worker_meta, &a) == 0 && pthread_join(t, NULL) == 0);
        assert(a.st == KT_STATUS_TRAP);
        assert(a.er == 1 && a.code == 4u /* KT_ERR_THREAD */);
        kt_ctx_free(ctx);
    }

    /* 2. Healthy ctx with NULL handle in tensor_drop from worker thread must report KT_ERR_THREAD (4),
     *    while NULL handle on the owner thread remains a clean no-op. */
    {
        KtCtx *ctx = kt_ctx_new();
        shim_tensor_drop(ctx, NULL);
        uint32_t code = 0;
        const char *msg = NULL;
        assert(kt_ctx_error(ctx, &code, NULL, &msg) == 0);
        assert(!kt_ctx_poisoned(ctx));

        Arg a = { ctx, NULL, 0, 0, 0, NULL };
        pthread_t t;
        assert(pthread_create(&t, NULL, worker_drop_null, &a) == 0 && pthread_join(t, NULL) == 0);
        assert(a.er == 1 && a.code == 4u /* KT_ERR_THREAD */);
        kt_ctx_free(ctx);
    }

    printf("SHIM_THREAD_OK\n");
    return 0;
}
"#;
    let drv_c = dir.write("shim_drv.c", c_src);
    let drv_bin = dir.0.join("shim_drv");
    let lib_path = dir.0.join(lib_name);
    let cc_out = Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra", "-pthread"])
        .arg("-I")
        .arg(&dir.0)
        .arg(&drv_c)
        .arg(&lib_path)
        .arg(format!("-Wl,-rpath,{}", dir.0.display()))
        .arg("-o")
        .arg(&drv_bin)
        .output()
        .expect("compile shim drv");
    assert!(cc_out.status.success(), "compile shim drv failed:\n{}", text(&cc_out.stderr));
    let run = Command::new(&drv_bin).output().expect("run shim drv");
    assert!(
        run.status.success() && text(&run.stdout).contains("SHIM_THREAD_OK"),
        "shim drv failed:\nstdout:\n{}\nstderr:\n{}",
        text(&run.stdout),
        text(&run.stderr)
    );
}
