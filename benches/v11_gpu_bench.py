#!/usr/bin/env python3
"""Reproducible GPU vs CPU Benchmark Harness for Ker v1.1 (Metal/MPSGraph vs Accelerate vs NumPy).

Modes:
  --smoke   Small sizes (N in {128, 256}, MLP B=32 D=128 20 steps) verifying live Metal GPU
            execution, F64 DtypeUnsupported rejection, CPU accelerate & NumPy parity,
            numerical checksum verification, device_donations, and zero leaks.
  --full    Production sizes:
              1. Square matmul N in {512, 1024, 2048, 4096} x {F32, F16} (+ F64 n/a on Metal):
                 - Ker Metal GPU (device-resident, warm median of 30 runs after 5 warmups)
                 - Ker Metal GPU (end-to-end: upload + run + download)
                 - Ker Metal GPU cold compile time (separate column)
                 - Ker CPU `accelerate` (AMX/BLAS)
                 - NumPy (F16 explicitly labeled non-BLAS)
              2. 20-step resident MLP training (B=256, D=1024, F32 `ad::value_and_grad`)
                 on Metal GPU vs Ker CPU `accelerate`, reporting `device_donations` and
                 `device_live_bytes=0`.

Flags:
  --smoke        Run fast smoke suite (default if neither --smoke nor --full is given)
  --full         Run full publication suite
  --ker PATH     Path to `ker` binary (default: target/release/ker, then target/debug/ker)
  --out PATH     Optional path to write Markdown benchmark report
  --json PATH    Optional path to write structured JSON report

Safety (always enforced):
  - `KER_MEM_LIMIT_MB=1024` on every compiled Ker subprocess.
  - 30 s wall timeout per subprocess.
  - Live 4 GiB RSS watchdog via macOS `proc_pid_rusage` / Linux `/proc`.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import json
import math
import os
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PLUGINS_DIR = ROOT / "plugins"

MAX_RSS_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
DEFAULT_TIMEOUT_S = 30.0
KER_MEM_LIMIT_MB = "1024"

_IS_MACOS = sys.platform == "darwin"
_IS_LINUX = sys.platform.startswith("linux")

# ---------------------------------------------------------------------------
# System safety: live RSS watchdog (macOS libSystem / Linux /proc)

if _IS_MACOS:
    class _RusageInfoV2(ctypes.Structure):
        _fields_ = [
            ("ri_uuid", ctypes.c_uint8 * 16),
            ("ri_user_time", ctypes.c_uint64),
            ("ri_system_time", ctypes.c_uint64),
            ("ri_pkg_idle_wkups", ctypes.c_uint64),
            ("ri_interrupt_wkups", ctypes.c_uint64),
            ("ri_pageins", ctypes.c_uint64),
            ("ri_wired_size", ctypes.c_uint64),
            ("ri_resident_size", ctypes.c_uint64),
            ("ri_phys_footprint", ctypes.c_uint64),
            ("ri_proc_start_abstime", ctypes.c_uint64),
            ("ri_proc_exit_abstime", ctypes.c_uint64),
            ("ri_child_user_time", ctypes.c_uint64),
            ("ri_child_system_time", ctypes.c_uint64),
            ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
            ("ri_child_interrupt_wkups", ctypes.c_uint64),
            ("ri_child_pageins", ctypes.c_uint64),
            ("ri_child_elapsed_abstime", ctypes.c_uint64),
            ("ri_diskio_bytesread", ctypes.c_uint64),
            ("ri_diskio_byteswritten", ctypes.c_uint64),
        ]

    _LIBSYSTEM = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    _LIBSYSTEM.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    _LIBSYSTEM.proc_pid_rusage.restype = ctypes.c_int
    _LIBSYSTEM.proc_listchildpids.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    _LIBSYSTEM.proc_listchildpids.restype = ctypes.c_int


def _pid_rss_bytes(pid: int) -> int:
    if _IS_MACOS:
        info = _RusageInfoV2()
        rc = _LIBSYSTEM.proc_pid_rusage(pid, 2, ctypes.byref(info))
        if rc == 0:
            return max(int(info.ri_resident_size), int(info.ri_phys_footprint))
        return 0
    if _IS_LINUX:
        try:
            with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            return 0
    return 0


def _tree_rss_bytes(root_pid: int) -> int:
    stack = [root_pid]
    total = 0
    visited = 0
    while stack and visited < 64:
        pid = stack.pop()
        visited += 1
        total += _pid_rss_bytes(pid)
        if _IS_MACOS:
            kids = (ctypes.c_int * 32)()
            n = _LIBSYSTEM.proc_listchildpids(pid, kids, ctypes.sizeof(kids))
            if n > 0:
                for i in range(min(n, 32)):
                    if kids[i] > 0:
                        stack.append(int(kids[i]))
        elif _IS_LINUX:
            try:
                txt = Path(f"/proc/{pid}/task/{pid}/children").read_text(encoding="utf-8")
                for tok in txt.split():
                    stack.append(int(tok))
            except OSError:
                pass
    return total


def _kill_pg(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def run_watched(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rss_bytes: int = MAX_RSS_BYTES,
) -> dict[str, Any]:
    """Run subprocess under wall-timeout + 4 GiB live RSS watchdog."""
    run_env = os.environ.copy()
    run_env["KER_MEM_LIMIT_MB"] = KER_MEM_LIMIT_MB
    if env:
        run_env.update(env)

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )

    peak_rss = 0
    killed_reason: str | None = None
    stop_ev = threading.Event()

    def _watch() -> None:
        nonlocal peak_rss, killed_reason
        while not stop_ev.is_set() and proc.poll() is None:
            rss = _tree_rss_bytes(proc.pid)
            if rss > peak_rss:
                peak_rss = rss
            if rss > max_rss_bytes:
                killed_reason = f"rss_exceeded ({rss / (1024**3):.2f} GiB > {max_rss_bytes / (1024**3):.2f} GiB)"
                _kill_pg(proc.pid)
                return
            if time.monotonic() - t0 > timeout_s:
                killed_reason = f"timeout ({timeout_s:.1f}s)"
                _kill_pg(proc.pid)
                return
            stop_ev.wait(0.05)

    watcher = threading.Thread(target=_watch, daemon=True)
    watcher.start()
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s + 2.0)
    except subprocess.TimeoutExpired:
        killed_reason = killed_reason or f"timeout ({timeout_s:.1f}s)"
        _kill_pg(proc.pid)
        stdout, stderr = proc.communicate()
    finally:
        stop_ev.set()
        watcher.join(timeout=1.0)

    wall_s = time.monotonic() - t0
    return {
        "returncode": proc.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "wall_s": wall_s,
        "peak_rss_mb": peak_rss / (1024.0 * 1024.0),
        "killed_reason": killed_reason,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_ker_binary(arg: str | None) -> Path:
    if arg:
        p = Path(arg).resolve()
        if not p.is_file():
            raise SystemExit(f"error: --ker binary not found: {p}")
        return p
    for cand in [ROOT / "target/release/ker", ROOT / "target/debug/ker"]:
        if cand.is_file():
            return cand.resolve()
    raise SystemExit("error: could not find ker binary (build with `cargo build` or pass --ker PATH)")


def detect_machine_info() -> dict[str, str]:
    info: dict[str, str] = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    if _IS_MACOS:
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            info["cpu"] = chip
        except Exception:
            info["cpu"] = platform.machine()
        try:
            mem = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
            info["ram_gb"] = f"{mem / (1024**3):.0f} GiB"
        except Exception:
            pass
    return info


def parse_kv_lines(stdout: str, prefix: str) -> list[dict[str, str]]:
    rows = []
    for line in stdout.splitlines():
        if not line.startswith(prefix):
            continue
        rest = line[len(prefix):].strip()
        row: dict[str, str] = {}
        for tok in rest.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                row[k] = v
        rows.append(row)
    return rows


def parse_exit_stats(stdout: str) -> dict[str, int]:
    for line in stdout.splitlines():
        if line.starts_with("STATS label=exit ") if hasattr(line, "starts_with") else line.startswith("STATS label=exit "):
            out: dict[str, int] = {}
            for tok in line.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        out[k] = int(v)
                    except ValueError:
                        pass
            return out
    return {}


# ---------------------------------------------------------------------------
# Ker source generators

def gen_metal_matmul_ker(
    n: int,
    dtype: str,
    cast: str,
    warmups: int,
    runs: int,
    rep_lo: int,
    rep_hi: int,
    e2e_warmups: int,
    e2e_runs: int,
    e2e_inner: int,
) -> str:
    return f"""@kernel
total fn mm_resident(
  prev_c: Tensor[{dtype}, (Fin[{n}], Fin[{n}])],
  a: Tensor[{dtype}, (Fin[{n}], Fin[{n}])],
  b: Tensor[{dtype}, (Fin[{n}], Fin[{n}])],
) -> Tensor[{dtype}, (Fin[{n}], Fin[{n}])] {{
  a @ b
}}

@kernel
total fn mm_e2e(
  a: Tensor[{dtype}, (Fin[{n}], Fin[{n}])],
  b: Tensor[{dtype}, (Fin[{n}], Fin[{n}])],
) -> Tensor[{dtype}, (Fin[{n}], Fin[{n}])] {{
  a @ b
}}

fn make_mat(mi: Int, mj: Int) -> Tensor[{dtype}, (Fin[{n}], Fin[{n}])] {{
  let t64: Tensor[Float, (Fin[{n}], Fin[{n}])] = [i, j => to_float(((ix::ordinal(i) * mi + ix::ordinal(j) * mj) % 97) - 48) * 0.01]
  tensor::{cast}(t64)
}}

fn run_bench() -> Unit ! {{Console, Clock, DeviceOpen, Throw[DeviceError]}} {{
  let a = make_mat(31, 17)
  let b = make_mat(13, 29)

  // Cold compile + first GPU run on a fresh session
  var cold_compile_only_ms = 0
  var cold_total_ms = 0
  let _cold = device::open("metal", fn(gpu_cold) {{
    let da0 = device::to_device(gpu_cold, a)
    let db0 = device::to_device(gpu_cold, b)
    let tc0 = now_ms()
    let k0 = device::compile(gpu_cold, mm_e2e)
    let tc1 = now_ms()
    let _c0 = k0(device::donate(da0), db0)
    device::sync(gpu_cold)
    let tc2 = now_ms()
    cold_compile_only_ms = tc1 - tc0
    cold_total_ms = tc2 - tc0
    0
  }})
  println("COLD compile_only_ms={{cold_compile_only_ms}} cold_total_ms={{cold_total_ms}}")

  // Resident benchmark (warmups + timed runs with donated ping-pong buffer reuse)
  var sum_val = 0.0
  var l1_val = 0.0
  var trace_val = 0.0
  var corner_val = 0.0
  let _res = device::open("metal", fn(gpu) {{
    println("INFO {{device::info(gpu)}}")
    let k = device::compile(gpu, mm_resident)
    let da = device::to_device(gpu, a)
    let db = device::to_device(gpu, b)
    var c = device::to_device(gpu, a)

    // Warmups
    for _w in range(0, {warmups}) {{
      c = k(device::donate(c), da, db)
    }}
    device::sync(gpu)

    // Timed resident trials using differencing (rep_hi - rep_lo >= 100 ms total wall time
    // to eliminate integer-ms clock quantization and constant sync overhead)
    for _t in range(0, {runs}) {{
      let t0 = now_ms()
      for _r in range(0, {rep_lo}) {{
        c = k(device::donate(c), da, db)
      }}
      device::sync(gpu)
      let t1 = now_ms()
      let t2 = now_ms()
      for _r in range(0, {rep_hi}) {{
        c = k(device::donate(c), da, db)
      }}
      device::sync(gpu)
      let t3 = now_ms()
      println("SAMPLE kind=resident_diff rep_lo={rep_lo} rep_hi={rep_hi} dt_lo_ms={{t1 - t0}} dt_hi_ms={{t3 - t2}}")
    }}

    let c_host = device::to_host(gpu, c)
    let c64: Tensor[Float, (Fin[{n}], Fin[{n}])] = tensor::cast_f64(c_host)
    sum_val = tensor::reduce_sum(c64)
    l1_val = tensor::reduce_sum(tensor::abs(c64))
    trace_val = sum(for d => c64[d, d])
    corner_val = c64[{n - 1}, {n - 1}]
    0
  }})
  println("CHECKSUM kind=metal sum={{sum_val}} l1={{l1_val}} trace={{trace_val}} corner={{corner_val}}")

  // End-to-end benchmark (upload + run + download)
  let _e2e = device::open("metal", fn(gpu_e2e) {{
    let k = device::compile(gpu_e2e, mm_e2e)
    for _w in range(0, {e2e_warmups}) {{
      let da = device::to_device(gpu_e2e, a)
      let db = device::to_device(gpu_e2e, b)
      let _h = device::to_host(gpu_e2e, k(device::donate(da), db))
    }}
    device::sync(gpu_e2e)
    for _t in range(0, {e2e_runs}) {{
      let t0 = now_ms()
      for _r in range(0, {e2e_inner}) {{
        let da = device::to_device(gpu_e2e, a)
        let db = device::to_device(gpu_e2e, b)
        let _h = device::to_host(gpu_e2e, k(device::donate(da), db))
      }}
      let t1 = now_ms()
      println("SAMPLE kind=e2e inner={e2e_inner} elapsed_ms={{t1 - t0}}")
    }}
    0
  }})
}}

fn main() -> Unit ! {{Console, Clock, DeviceOpen}} {{
  handle {{
    run_bench()
  }} {{
    throw(e) => println("ERROR {{show(e)}}"),
  }}
}}
"""


def gen_metal_f64_reject_ker() -> str:
    return """@kernel
total fn mm_f64(
  a: Tensor[Float, (Fin[4], Fin[4])],
  b: Tensor[Float, (Fin[4], Fin[4])],
) -> Tensor[Float, (Fin[4], Fin[4])] {
  a @ b
}

fn check_f64() -> String ! {DeviceOpen} {
  handle {
    with gpu <- device::open("metal")
    let _k = device::compile(gpu, mm_f64)
    "UNEXPECTED_OK"
  } {
    throw(e) => match e {
      DtypeUnsupported(msg) => "DtypeUnsupported:" ++ msg,
      _ => "OTHER:" ++ show(e),
    },
  }
}

fn main() -> Unit ! {Console, DeviceOpen} {
  println(check_f64())
}
"""


def gen_cpu_matmul_ker(
    n: int,
    dtype: str,
    cast: str,
    warmups: int,
    runs: int,
    inner_reps: int,
) -> str:
    if dtype == "Float":
        make_body = f"  [i, j => to_float(((ix::ordinal(i) * mi + ix::ordinal(j) * mj) % 97) - 48) * 0.01]"
        cast_out = "  let c64 = c"
    else:
        make_body = (
            f"  let t64: Tensor[Float, (Fin[{n}], Fin[{n}])] = "
            f"[i, j => to_float(((ix::ordinal(i) * mi + ix::ordinal(j) * mj) % 97) - 48) * 0.01]\n"
            f"  tensor::{cast}(t64)"
        )
        cast_out = f"  let c64: Tensor[Float, (Fin[{n}], Fin[{n}])] = tensor::cast_f64(c)"

    return f"""fn make_mat(mi: Int, mj: Int) -> Tensor[{dtype}, (Fin[{n}], Fin[{n}])] {{
{make_body}
}}

fn main() -> Unit ! {{Console, Clock}} {{
  let a = make_mat(31, 17)
  let b = make_mat(13, 29)

  var c: Tensor[{dtype}, (Fin[{n}], Fin[{n}])] = tensor::zeros()
  for _w in range(0, {warmups}) {{
    c = a @ b
  }}

  for _t in range(0, {runs}) {{
    let t0 = now_ms()
    for _r in range(0, {inner_reps}) {{
      c = a @ b
    }}
    let t1 = now_ms()
    println("SAMPLE kind=cpu inner={inner_reps} elapsed_ms={{t1 - t0}}")
  }}

{cast_out}
  let sum_val = tensor::reduce_sum(c64)
  let l1_val = tensor::reduce_sum(tensor::abs(c64))
  let trace_val = sum(for d => c64[d, d])
  let corner_val = c64[{n - 1}, {n - 1}]
  println("CHECKSUM kind=cpu sum={{sum_val}} l1={{l1_val}} trace={{trace_val}} corner={{corner_val}}")
}}
"""


def gen_mlp_metal_ker(batch: int, dim: int, steps: int, warmups: int) -> str:
    inv_n = 1.0 / float(batch * dim)
    return f"""total fn mlp_loss(
  p: (
    Tensor[F32, (Fin[{dim}], Fin[{dim}])],
    Tensor[F32, Fin[{dim}]],
    Tensor[F32, (Fin[{dim}], Fin[{dim}])],
    Tensor[F32, Fin[{dim}]],
    Tensor[F32, (Fin[{batch}], Fin[{dim}])],
    Tensor[F32, (Fin[{batch}], Fin[{dim}])],
  ),
) -> F32 {{
  let (w1, b1, w2, b2, x_in, y_in) = p
  let x = ad::stop_gradient(x_in)
  let target = ad::stop_gradient(y_in)
  let b1_b: Tensor[F32, (Fin[{batch}], Fin[{dim}])] = tensor::broadcast(b1)
  let h = tensor::relu(x @ w1 + b1_b)
  let b2_b: Tensor[F32, (Fin[{batch}], Fin[{dim}])] = tensor::broadcast(b2)
  let pred = h @ w2 + b2_b
  let diff = pred - target
  let inv_s: Tensor[F32, Fin[1]] = tensor::cast_f32(tensor::from_array([{inv_n:.12g}]))
  let inv: Tensor[F32, (Fin[{batch}], Fin[{dim}])] = tensor::broadcast(inv_s)
  tensor::reduce_sum(diff * diff * inv)
}}

@kernel
total fn mlp_step(
  w1: Tensor[F32, (Fin[{dim}], Fin[{dim}])],
  b1: Tensor[F32, Fin[{dim}]],
  w2: Tensor[F32, (Fin[{dim}], Fin[{dim}])],
  b2: Tensor[F32, Fin[{dim}]],
  x: Tensor[F32, (Fin[{batch}], Fin[{dim}])],
  target: Tensor[F32, (Fin[{batch}], Fin[{dim}])],
) -> (
  Tensor[F32, (Fin[{dim}], Fin[{dim}])],
  Tensor[F32, Fin[{dim}]],
  Tensor[F32, (Fin[{dim}], Fin[{dim}])],
  Tensor[F32, Fin[{dim}]],
  F32,
) {{
  let (lv, (gw1, gb1, gw2, gb2, _, _)) = ad::value_and_grad(mlp_loss)((w1, b1, w2, b2, x, target))
  let lr_s: Tensor[F32, Fin[1]] = tensor::cast_f32(tensor::from_array([0.05]))
  let lr1: Tensor[F32, (Fin[{dim}], Fin[{dim}])] = tensor::broadcast(lr_s)
  let lrb: Tensor[F32, Fin[{dim}]] = tensor::broadcast(lr_s)
  (w1 - lr1 * gw1, b1 - lrb * gb1, w2 - lr1 * gw2, b2 - lrb * gb2, lv)
}}

fn make_2d_bd(mi: Int, mj: Int, scale: Float) -> Tensor[F32, (Fin[{batch}], Fin[{dim}])] {{
  let t64: Tensor[Float, (Fin[{batch}], Fin[{dim}])] = [i, j => to_float(((ix::ordinal(i) * mi + ix::ordinal(j) * mj + 7) % 89) - 44) * scale]
  tensor::cast_f32(t64)
}}

fn make_2d_dd(mi: Int, mj: Int, scale: Float) -> Tensor[F32, (Fin[{dim}], Fin[{dim}])] {{
  let t64: Tensor[Float, (Fin[{dim}], Fin[{dim}])] = [i, j => to_float(((ix::ordinal(i) * mi + ix::ordinal(j) * mj + 7) % 89) - 44) * scale]
  tensor::cast_f32(t64)
}}

fn make_1d_d(mi: Int, scale: Float) -> Tensor[F32, Fin[{dim}]] {{
  let t64: Tensor[Float, Fin[{dim}]] = [i => to_float(((ix::ordinal(i) * mi + 3) % 41) - 20) * scale]
  tensor::cast_f32(t64)
}}

fn run_mlp() -> Unit ! {{Console, Clock, DeviceOpen, Throw[DeviceError]}} {{
  let x0 = make_2d_bd(19, 7, 0.01)
  let y0 = make_2d_bd(11, 23, 0.01)
  let w1_0 = make_2d_dd(13, 29, 0.002)
  let b1_0 = make_1d_d(5, 0.001)
  let w2_0 = make_2d_dd(17, 31, 0.002)
  let b2_0 = make_1d_d(7, 0.001)

  with gpu <- device::open("metal")
  let tc0 = now_ms()
  let step_k = device::compile(gpu, mlp_step)
  let tc1 = now_ms()

  let dx = device::to_device(gpu, x0)
  let dy = device::to_device(gpu, y0)

  // Warmup on separate throwaway weights so timed run starts from exact initial weights
  var ww1 = device::to_device(gpu, w1_0)
  var wb1 = device::to_device(gpu, b1_0)
  var ww2 = device::to_device(gpu, w2_0)
  var wb2 = device::to_device(gpu, b2_0)
  for _w in range(0, {warmups}) {{
    let (nw1, nb1, nw2, nb2, _lv) = step_k(
      device::donate(ww1),
      device::donate(wb1),
      device::donate(ww2),
      device::donate(wb2),
      dx,
      dy,
    )
    ww1 = nw1
    wb1 = nb1
    ww2 = nw2
    wb2 = nb2
  }}
  device::sync(gpu)
  let tc2 = now_ms()

  // Timed {steps}-step resident training loop
  var w1 = device::to_device(gpu, w1_0)
  var b1 = device::to_device(gpu, b1_0)
  var w2 = device::to_device(gpu, w2_0)
  var b2 = device::to_device(gpu, b2_0)
  var loss0 = 0.0
  var loss_end = 0.0

  let t0 = now_ms()
  for s in range(0, {steps}) {{
    let (nw1, nb1, nw2, nb2, lv_d) = step_k(
      device::donate(w1),
      device::donate(b1),
      device::donate(w2),
      device::donate(b2),
      dx,
      dy,
    )
    w1 = nw1
    b1 = nb1
    w2 = nw2
    b2 = nb2
    if s == 0 {{
      loss0 = tensor::reduce_sum(tensor::cast_f64(device::to_host(gpu, lv_d)))
    }}
    if s == {steps - 1} {{
      loss_end = tensor::reduce_sum(tensor::cast_f64(device::to_host(gpu, lv_d)))
    }}
  }}
  device::sync(gpu)
  let t1 = now_ms()

  let w2_h: Tensor[Float, (Fin[{dim}], Fin[{dim}])] = tensor::cast_f64(device::to_host(gpu, w2))
  let w2_sum = tensor::reduce_sum(w2_h)
  let w2_tr = sum(for d => w2_h[d, d])
  println("MLP kind=metal batch={batch} dim={dim} steps={steps} compile_ms={{tc1 - tc0}} cold_ms={{tc2 - tc0}} elapsed_ms={{t1 - t0}} loss0={{loss0}} loss_end={{loss_end}} w2_sum={{w2_sum}} w2_trace={{w2_tr}}")
}}

fn main() -> Unit ! {{Console, Clock, DeviceOpen}} {{
  handle {{
    run_mlp()
  }} {{
    throw(e) => println("ERROR {{show(e)}}"),
  }}
}}
"""


def gen_mlp_cpu_ker(batch: int, dim: int, steps: int, warmups: int) -> str:
    inv_n = 1.0 / float(batch * dim)
    return f"""total fn mlp_loss(
  p: (
    Tensor[F32, (Fin[{dim}], Fin[{dim}])],
    Tensor[F32, Fin[{dim}]],
    Tensor[F32, (Fin[{dim}], Fin[{dim}])],
    Tensor[F32, Fin[{dim}]],
    Tensor[F32, (Fin[{batch}], Fin[{dim}])],
    Tensor[F32, (Fin[{batch}], Fin[{dim}])],
  ),
) -> F32 {{
  let (w1, b1, w2, b2, x_in, y_in) = p
  let x = ad::stop_gradient(x_in)
  let target = ad::stop_gradient(y_in)
  let b1_b: Tensor[F32, (Fin[{batch}], Fin[{dim}])] = tensor::broadcast(b1)
  let h = tensor::relu(x @ w1 + b1_b)
  let b2_b: Tensor[F32, (Fin[{batch}], Fin[{dim}])] = tensor::broadcast(b2)
  let pred = h @ w2 + b2_b
  let diff = pred - target
  let inv_s: Tensor[F32, Fin[1]] = tensor::cast_f32(tensor::from_array([{inv_n:.12g}]))
  let inv: Tensor[F32, (Fin[{batch}], Fin[{dim}])] = tensor::broadcast(inv_s)
  tensor::reduce_sum(diff * diff * inv)
}}

fn make_2d_bd(mi: Int, mj: Int, scale: Float) -> Tensor[F32, (Fin[{batch}], Fin[{dim}])] {{
  let t64: Tensor[Float, (Fin[{batch}], Fin[{dim}])] = [i, j => to_float(((ix::ordinal(i) * mi + ix::ordinal(j) * mj + 7) % 89) - 44) * scale]
  tensor::cast_f32(t64)
}}

fn make_2d_dd(mi: Int, mj: Int, scale: Float) -> Tensor[F32, (Fin[{dim}], Fin[{dim}])] {{
  let t64: Tensor[Float, (Fin[{dim}], Fin[{dim}])] = [i, j => to_float(((ix::ordinal(i) * mi + ix::ordinal(j) * mj + 7) % 89) - 44) * scale]
  tensor::cast_f32(t64)
}}

fn make_1d_d(mi: Int, scale: Float) -> Tensor[F32, Fin[{dim}]] {{
  let t64: Tensor[Float, Fin[{dim}]] = [i => to_float(((ix::ordinal(i) * mi + 3) % 41) - 20) * scale]
  tensor::cast_f32(t64)
}}

fn main() -> Unit ! {{Console, Clock}} {{
  let x = make_2d_bd(19, 7, 0.01)
  let y = make_2d_bd(11, 23, 0.01)
  let w1_0 = make_2d_dd(13, 29, 0.002)
  let b1_0 = make_1d_d(5, 0.001)
  let w2_0 = make_2d_dd(17, 31, 0.002)
  let b2_0 = make_1d_d(7, 0.001)
  let lr_s: Tensor[F32, Fin[1]] = tensor::cast_f32(tensor::from_array([0.05]))
  let lr1: Tensor[F32, (Fin[{dim}], Fin[{dim}])] = tensor::broadcast(lr_s)
  let lrb: Tensor[F32, Fin[{dim}]] = tensor::broadcast(lr_s)

  // Warmup
  for _w in range(0, {warmups}) {{
    let _ = ad::value_and_grad(mlp_loss)((w1_0, b1_0, w2_0, b2_0, x, y))
  }}

  var w1 = w1_0
  var b1 = b1_0
  var w2 = w2_0
  var b2 = b2_0
  var loss0 = 0.0
  var loss_end = 0.0

  let t0 = now_ms()
  for s in range(0, {steps}) {{
    let (lv, (gw1, gb1, gw2, gb2, _, _)) = ad::value_and_grad(mlp_loss)((w1, b1, w2, b2, x, y))
    if s == 0 {{
      let lt: Tensor[F32, Fin[1]] = tensor::from_array([lv])
      loss0 = tensor::reduce_sum(tensor::cast_f64(lt))
    }}
    if s == {steps - 1} {{
      let lt: Tensor[F32, Fin[1]] = tensor::from_array([lv])
      loss_end = tensor::reduce_sum(tensor::cast_f64(lt))
    }}
    w1 = w1 - lr1 * gw1
    b1 = b1 - lrb * gb1
    w2 = w2 - lr1 * gw2
    b2 = b2 - lrb * gb2
  }}
  let t1 = now_ms()

  let w2_h: Tensor[Float, (Fin[{dim}], Fin[{dim}])] = tensor::cast_f64(w2)
  let w2_sum = tensor::reduce_sum(w2_h)
  let w2_tr = sum(for d => w2_h[d, d])
  println("MLP kind=cpu batch={batch} dim={dim} steps={steps} elapsed_ms={{t1 - t0}} loss0={{loss0}} loss_end={{loss_end}} w2_sum={{w2_sum}} w2_trace={{w2_tr}}")
}}
"""


# ---------------------------------------------------------------------------
# NumPy baseline runner (isolated watched subprocess)

NUMPY_MATMUL_SCRIPT = """
import json, statistics, sys, time
import numpy as np

n = int(sys.argv[1])
dtype_name = sys.argv[2]
warmups = int(sys.argv[3])
runs = int(sys.argv[4])

ii = np.arange(n, dtype=np.int64)[:, None]
jj = np.arange(n, dtype=np.int64)[None, :]
a64 = (((ii * 31 + jj * 17) % 97) - 48).astype(np.float64) * 0.01
b64 = (((ii * 13 + jj * 29) % 97) - 48).astype(np.float64) * 0.01

dt_map = {"F64": np.float64, "F32": np.float32, "F16": np.float16}
dt = dt_map[dtype_name]
a = a64.astype(dt)
b = b64.astype(dt)

# Probe 1 call first so slow non-BLAS float16 adapts run count cleanly under 30s
t_p0 = time.perf_counter_ns()
c = a @ b
probe_ms = (time.perf_counter_ns() - t_p0) / 1e6

if probe_ms > 2000.0:
    eff_warmups = 0
    eff_runs = 1
    samples = [probe_ms]
else:
    eff_warmups = max(warmups - 1, 0)
    eff_runs = runs if probe_ms < 200.0 else min(runs, 5)
    for _ in range(eff_warmups):
        c = a @ b
    samples = []
    for _ in range(eff_runs):
        t0 = time.perf_counter_ns()
        c = a @ b
        samples.append((time.perf_counter_ns() - t0) / 1e6)

c64 = c.astype(np.float64)
print(json.dumps({
    "median_ms": statistics.median(samples),
    "runs": len(samples),
    "sum": float(c64.sum()),
    "l1": float(np.abs(c64).sum()),
    "trace": float(np.trace(c64)),
    "corner": float(c64[-1, -1]),
}))
"""



ORACLE_F16_SCRIPT = """
import json, sys
import numpy as np
n = int(sys.argv[1])
ii = np.arange(n, dtype=np.int64)[:, None]
jj = np.arange(n, dtype=np.int64)[None, :]
a16 = ((((ii * 31 + jj * 17) % 97) - 48).astype(np.float64) * 0.01).astype(np.float16)
b16 = ((((ii * 13 + jj * 29) % 97) - 48).astype(np.float64) * 0.01).astype(np.float16)
c16 = (a16.astype(np.float32) @ b16.astype(np.float32)).astype(np.float16)
c64 = c16.astype(np.float64)
print(json.dumps({
    "sum": float(c64.sum()),
    "l1": float(np.abs(c64).sum()),
    "trace": float(np.trace(c64)),
    "corner": float(c64[-1, -1]),
}))
"""


def run_f16_oracle(n: int) -> dict[str, float]:
    res = run_watched([sys.executable, "-c", ORACLE_F16_SCRIPT, str(n)], timeout_s=DEFAULT_TIMEOUT_S)
    if res["returncode"] != 0:
        raise RuntimeError(f"F16 oracle N={n} failed: {res['stderr']}")
    return json.loads(res["stdout"].strip())


def run_numpy_matmul(n: int, dtype: str, warmups: int, runs: int) -> dict[str, Any]:
    res = run_watched(
        [sys.executable, "-c", NUMPY_MATMUL_SCRIPT, str(n), dtype, str(warmups), str(runs)],
        timeout_s=DEFAULT_TIMEOUT_S,
    )
    if res["killed_reason"]:
        return {
            "status": "timeout",
            "reason": res["killed_reason"],
            "median_ms": None,
            "non_blas": dtype == "F16",
        }
    if res["returncode"] != 0:
        raise RuntimeError(f"NumPy {dtype} N={n} failed: {res['stderr']}")
    data = json.loads(res["stdout"].strip())
    data["status"] = "ok"
    data["non_blas"] = dtype == "F16"
    return data


# ---------------------------------------------------------------------------
# Build & run helpers

def build_and_stage_metal(tmp: Path) -> tuple[Path, Path, str]:
    plugin_dir = tmp / "plugins"
    plugin_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    res = run_watched(
        [sys.executable, str(PLUGINS_DIR / "build_plugins.py"), "--out", str(plugin_dir)],
        cwd=ROOT,
        timeout_s=60.0,
    )
    if res["returncode"] != 0:
        raise RuntimeError(f"build_plugins.py failed:\n{res['stdout']}\n{res['stderr']}")

    metal_dylib = (plugin_dir / "libker_metal.dylib").resolve()
    if not metal_dylib.is_file():
        raise RuntimeError(f"expected {metal_dylib} after build_plugins.py")

    manifest_dst = (plugin_dir / "ker_metal.accel.toml").resolve()
    manifest_dst.write_bytes((PLUGINS_DIR / "ker_metal" / "ker_metal.accel.toml").read_bytes())

    caps_text = (
        "[device.metal]\n"
        f'plugin = "{metal_dylib}"\n'
        f'digest = "sha256:{sha256_file(metal_dylib)}"\n'
        f'manifest = "{manifest_dst}"\n'
        f'manifest_digest = "sha256:{sha256_file(manifest_dst)}"\n'
        "abi = 1\n"
        'target = "metal:0"\n'
    )
    return metal_dylib, manifest_dst, caps_text


def build_ker_binary(
    ker_bin: Path,
    work_dir: Path,
    src_path: Path,
    out_bin: Path,
    *,
    is_package: bool = False,
    stats: bool = True,
) -> None:
    cmd = [str(ker_bin), "build", "--release", "--opt", "2"]
    if stats:
        cmd.append("--stats")
    cmd.extend(["-o", str(out_bin)])
    if not is_package:
        cmd.append(str(src_path))
    else:
        cmd.append(str(work_dir))
    res = run_watched(cmd, cwd=work_dir, timeout_s=60.0)
    if res["returncode"] != 0:
        raise RuntimeError(
            f"`{' '.join(cmd)}` failed (rc={res['returncode']}, killed={res['killed_reason']}):\n"
            f"stdout:\n{res['stdout']}\nstderr:\n{res['stderr']}"
        )


def check_close(label: str, a: float, b: float, tol: float, ref_scale: float = 1.0) -> None:
    if not (math.isfinite(a) and math.isfinite(b)):
        raise RuntimeError(f"non-finite checksum ({label}): a={a!r} b={b!r}")
    diff = abs(a - b)
    scale = max(abs(a), abs(b), abs(ref_scale), 1.0)
    if diff > tol * scale:
        raise RuntimeError(
            f"checksum mismatch ({label}): a={a:.6g} b={b:.6g} diff={diff:.3e} > tol={tol:.1e} * {scale:.3g}"
        )


def gflops_matmul(n: int, ms: float | None) -> float | None:
    if ms is None or ms <= 0.0:
        return None
    return (2.0 * (n ** 3)) / (ms * 1e6)


def fmt_ms(ms: float | None) -> str:
    if ms is None:
        return "n/a"
    if ms < 1.0:
        return f"{ms:.3f} ms"
    if ms < 100.0:
        return f"{ms:.2f} ms"
    return f"{ms:.1f} ms"


def fmt_gf(gf: float | None) -> str:
    if gf is None:
        return "—"
    if gf >= 1000.0:
        return f"{gf / 1000.0:.2f} TF/s"
    return f"{gf:.1f} GF/s"


# ---------------------------------------------------------------------------
# Main benchmark suites

def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    if not _IS_MACOS:
        raise SystemExit("error: benches/v11_gpu_bench.py benchmarks Apple Silicon Metal GPU and requires macOS")

    ker_bin = resolve_ker_binary(args.ker)
    is_full = bool(args.full)
    mode = "full" if is_full else "smoke"

    if is_full:
        sizes = [512, 1024, 2048, 4096]
        warmups = 5
        runs = 30
        mlp_batch, mlp_dim, mlp_steps, mlp_warmups = 256, 1024, 20, 2
    else:
        sizes = [128, 256]
        warmups = 2
        runs = 5
        mlp_batch, mlp_dim, mlp_steps, mlp_warmups = 32, 128, 20, 1

    machine = detect_machine_info()
    report: dict[str, Any] = {
        "mode": mode,
        "ker_binary": str(ker_bin),
        "machine": machine,
        "matmul": [],
        "f64_metal_check": {},
        "mlp": {},
    }

    with tempfile.TemporaryDirectory(prefix="ker-v11-gpu-bench-") as raw_tmp:
        tmp = Path(raw_tmp).resolve()
        metal_dylib, _, caps_text = build_and_stage_metal(tmp)
        print(f"[setup] mode={mode} ker={ker_bin} plugin={metal_dylib.name}", flush=True)

        # 0. Verify F64 is cleanly rejected on Metal with DeviceError::DtypeUnsupported
        f64_dir = tmp / "metal_f64_reject"
        f64_dir.mkdir()
        (f64_dir / "ker.caps").write_text(caps_text, encoding="utf-8")
        f64_src = f64_dir / "f64_reject.ker"
        f64_src.write_text(gen_metal_f64_reject_ker(), encoding="utf-8")
        f64_bin = f64_dir / "f64_reject"
        build_ker_binary(ker_bin, f64_dir, f64_src, f64_bin, stats=True)
        f64_run = run_watched([str(f64_bin)], cwd=f64_dir)
        if f64_run["returncode"] != 0 or "DtypeUnsupported:" not in f64_run["stdout"]:
            raise RuntimeError(
                f"F64 Metal rejection check failed:\nstdout:\n{f64_run['stdout']}\nstderr:\n{f64_run['stderr']}"
            )
        f64_stats = parse_exit_stats(f64_run["stdout"])
        assert f64_stats.get("live_bytes") == 0 and f64_stats.get("device_live_bytes") == 0, f64_stats
        report["f64_metal_check"] = {
            "rejected": True,
            "message": f64_run["stdout"].splitlines()[0].strip(),
            "live_bytes": f64_stats.get("live_bytes", -1),
            "device_live_bytes": f64_stats.get("device_live_bytes", -1),
        }
        print(f"[verify] F64 on Metal rejected cleanly: {report['f64_metal_check']['message']}", flush=True)

        # 1. Square matmul suite: N x {F32, F16} + F64 (n/a on Metal)
        for n in sizes:
            # High-precision rep counts: GPU uses differencing (rep_hi - rep_lo) targeting >= 100 ms
            # total batch delta so integer now_ms() quantization error stays < 1% across every size!
            if n <= 128:
                inner_cpu, e2e_w, e2e_r, e2e_in = 400, 1, 5, 40
            elif n <= 256:
                inner_cpu, e2e_w, e2e_r, e2e_in = 120, 1, 5, 20
            elif n <= 512:
                inner_cpu, e2e_w, e2e_r, e2e_in = 30, 2, 11, 10
            elif n <= 1024:
                inner_cpu, e2e_w, e2e_r, e2e_in = 6, 2, 9, 4
            elif n <= 2048:
                inner_cpu, e2e_w, e2e_r, e2e_in = 2, 1, 7, 2
            else:
                inner_cpu, e2e_w, e2e_r, e2e_in = 1, 1, 5, 1

            for dtype, cast, tol in [
                ("F32", "cast_f32", 1e-3),
                ("F16", "cast_f16", 5e-2),
                ("F64", "cast_f64", 1e-9),
            ]:
                ker_dtype = "Float" if dtype == "F64" else dtype

                # CPU Accelerate package (note: Ker CPU F16 uses generic f64-acc dot_general, not CBLAS)
                cpu_non_blas = dtype == "F16"
                cpu_pkg = tmp / f"cpu_mm_{dtype}_{n}"
                (cpu_pkg / "src").mkdir(parents=True)
                (cpu_pkg / "ker.toml").write_text(
                    '[package]\nname = "cpu_mm"\nversion = "0.1.0"\nedition = "2026"\n\n[numerical]\nbackend = "accelerate"\n',
                    encoding="utf-8",
                )
                if cpu_non_blas:
                    eff_cpu_inner = 1
                    cpu_warmups = 1 if n <= 256 else 0
                    cpu_runs = 3 if n <= 256 else 1
                else:
                    eff_cpu_inner = inner_cpu
                    cpu_runs = runs if n <= 1024 else min(runs, 10)
                    cpu_warmups = warmups if n <= 1024 else min(warmups, 2)
                cpu_src = cpu_pkg / "src" / "main.ker"
                cpu_src.write_text(
                    gen_cpu_matmul_ker(n, ker_dtype, cast, cpu_warmups, cpu_runs, eff_cpu_inner),
                    encoding="utf-8",
                )
                cpu_bin = cpu_pkg / "cpu_mm_bin"
                build_ker_binary(ker_bin, cpu_pkg, cpu_src, cpu_bin, is_package=True, stats=True)
                cpu_res = run_watched([str(cpu_bin)], cwd=cpu_pkg)
                if cpu_res["killed_reason"] and cpu_non_blas:
                    cpu_status = "timeout"
                    cpu_ms = None
                    cpu_chk = None
                elif cpu_res["killed_reason"] or cpu_res["returncode"] != 0:
                    raise RuntimeError(
                        f"CPU accelerate {dtype} N={n} failed (rc={cpu_res['returncode']}, killed={cpu_res['killed_reason']}):\n"
                        f"{cpu_res['stdout']}\n{cpu_res['stderr']}"
                    )
                else:
                    cpu_status = "ok"
                    cpu_samples = [
                        float(r["elapsed_ms"]) / float(r["inner"])
                        for r in parse_kv_lines(cpu_res["stdout"], "SAMPLE ")
                        if r.get("kind") == "cpu"
                    ]
                    cpu_ms = statistics.median(cpu_samples)
                    cpu_chk = parse_kv_lines(cpu_res["stdout"], "CHECKSUM ")[0]
                    cpu_stats = parse_exit_stats(cpu_res["stdout"])
                    assert cpu_stats.get("live_bytes") == 0, f"CPU leak: {cpu_stats}"

                # Reference oracle for checksum verification (always available even if non-BLAS F16 times out)
                if cpu_chk is not None:
                    ref_chk = {
                        "sum": float(cpu_chk["sum"]),
                        "l1": float(cpu_chk["l1"]),
                        "trace": float(cpu_chk["trace"]),
                        "corner": float(cpu_chk["corner"]),
                    }
                else:
                    ref_chk = run_f16_oracle(n)
                ref_l1 = ref_chk["l1"]

                # NumPy baseline
                np_data = run_numpy_matmul(n, dtype, warmups, runs)
                if np_data["status"] == "ok":
                    # NumPy float16 accumulates in f16 (non-BLAS), while Ker CPU & Metal accumulate in f32/f64.
                    np_tol = 2e-2 if dtype == "F16" else tol
                    check_close(f"numpy vs oracle {dtype} N={n} l1", np_data["l1"], ref_l1, np_tol)
                    check_close(f"numpy vs oracle {dtype} N={n} sum", np_data["sum"], ref_chk["sum"], np_tol, ref_scale=ref_l1)
                    check_close(f"numpy vs oracle {dtype} N={n} trace", np_data["trace"], ref_chk["trace"], np_tol, ref_scale=ref_l1 / n)
                    check_close(f"numpy vs oracle {dtype} N={n} corner", np_data["corner"], ref_chk["corner"], np_tol, ref_scale=ref_l1 / (n * n))

                if dtype == "F64":
                    row = {
                        "n": n,
                        "dtype": "F64",
                        "metal_resident_ms": None,
                        "metal_resident_gflops": None,
                        "metal_e2e_ms": None,
                        "metal_cold_compile_ms": None,
                        "metal_note": "n/a on Metal (DtypeUnsupported)",
                        "cpu_accelerate_ms": cpu_ms,
                        "cpu_accelerate_gflops": gflops_matmul(n, cpu_ms),
                        "numpy_ms": np_data.get("median_ms"),
                        "numpy_gflops": gflops_matmul(n, np_data.get("median_ms")),
                        "numpy_non_blas": False,
                        "verified": True,
                    }
                    report["matmul"].append(row)
                    print(
                        f"[matmul] N={n:4d} F64  metal=n/a (DtypeUnsupported)  "
                        f"cpu_accel={fmt_ms(cpu_ms)}  numpy={fmt_ms(np_data.get('median_ms'))}",
                        flush=True,
                    )
                    continue

                # Select (rep_lo, rep_hi, gpu_runs) per (N, dtype) so each trial's
                # (dt_hi - dt_lo) >= 100 ms (< 1% ms-clock quantization) within 30 s watchdog.
                if n <= 128:
                    rep_lo, rep_hi, gpu_runs = (100, 3600, min(runs, 5))
                elif n <= 256:
                    rep_lo, rep_hi, gpu_runs = (100, 3100, min(runs, 5))
                elif n <= 512:
                    rep_lo, rep_hi, gpu_runs = (200, 2200, 15) if dtype == "F16" else (150, 1650, 15)
                elif n <= 1024:
                    rep_lo, rep_hi, gpu_runs = (200, 1800, 15) if dtype == "F16" else (80, 580, 15)
                elif n <= 2048:
                    rep_lo, rep_hi, gpu_runs = (50, 350, 11) if dtype == "F16" else (20, 120, 11)
                else:
                    rep_lo, rep_hi, gpu_runs = (20, 120, 9) if dtype == "F16" else (5, 25, 9)
                inner_gpu = rep_hi - rep_lo

                # Metal GPU binary
                gpu_dir = tmp / f"gpu_mm_{dtype}_{n}"
                gpu_dir.mkdir()
                (gpu_dir / "ker.caps").write_text(caps_text, encoding="utf-8")
                gpu_src = gpu_dir / "gpu_mm.ker"
                gpu_src.write_text(
                    gen_metal_matmul_ker(n, ker_dtype, cast, warmups, gpu_runs, rep_lo, rep_hi, e2e_w, e2e_r, e2e_in),
                    encoding="utf-8",
                )
                gpu_bin = gpu_dir / "gpu_mm_bin"
                build_ker_binary(ker_bin, gpu_dir, gpu_src, gpu_bin, stats=True)
                gpu_res = run_watched([str(gpu_bin)], cwd=gpu_dir)
                if gpu_res["killed_reason"] or gpu_res["returncode"] != 0 or "ERROR " in gpu_res["stdout"]:
                    raise RuntimeError(
                        f"Metal GPU {dtype} N={n} failed (rc={gpu_res['returncode']}, killed={gpu_res['killed_reason']}):\n"
                        f"{gpu_res['stdout']}\n{gpu_res['stderr']}"
                    )

                cold_row = parse_kv_lines(gpu_res["stdout"], "COLD ")[0]
                diff_rows = [
                    r for r in parse_kv_lines(gpu_res["stdout"], "SAMPLE ")
                    if r.get("kind") == "resident_diff"
                ]
                res_delta_ms = [float(r["dt_hi_ms"]) - float(r["dt_lo_ms"]) for r in diff_rows]
                res_samples = [
                    (float(r["dt_hi_ms"]) - float(r["dt_lo_ms"])) / float(int(r["rep_hi"]) - int(r["rep_lo"]))
                    for r in diff_rows
                    if (float(r["dt_hi_ms"]) - float(r["dt_lo_ms"])) > 0.0
                ]
                if not res_samples:
                    raise RuntimeError(f"Metal GPU {dtype} N={n}: zero positive differenced timing samples: {diff_rows}")
                e2e_samples = [
                    float(r["elapsed_ms"]) / float(r["inner"])
                    for r in parse_kv_lines(gpu_res["stdout"], "SAMPLE ")
                    if r.get("kind") == "e2e"
                ]
                gpu_chk = parse_kv_lines(gpu_res["stdout"], "CHECKSUM ")[0]
                gpu_stats = parse_exit_stats(gpu_res["stdout"])

                assert gpu_stats.get("live_bytes") == 0, f"Metal host leak: {gpu_stats}"
                assert gpu_stats.get("device_live_bytes") == 0, f"Metal device leak: {gpu_stats}"

                # Verify numerical checksums against CPU oracle
                gpu_tol = 5e-3 if dtype == "F16" else 1e-4
                check_close(f"metal vs oracle {dtype} N={n} l1", float(gpu_chk["l1"]), ref_l1, gpu_tol)
                check_close(f"metal vs oracle {dtype} N={n} sum", float(gpu_chk["sum"]), ref_chk["sum"], gpu_tol, ref_scale=ref_l1)
                check_close(f"metal vs oracle {dtype} N={n} trace", float(gpu_chk["trace"]), ref_chk["trace"], gpu_tol, ref_scale=ref_l1 / n)
                check_close(f"metal vs oracle {dtype} N={n} corner", float(gpu_chk["corner"]), ref_chk["corner"], gpu_tol, ref_scale=ref_l1 / (n * n))

                res_ms = statistics.median(res_samples)
                e2e_ms = statistics.median(e2e_samples)
                cold_ms = float(cold_row["cold_total_ms"])
                compile_only_ms = float(cold_row["compile_only_ms"])

                row = {
                    "n": n,
                    "dtype": dtype,
                    "metal_resident_ms": res_ms,
                    "metal_resident_gflops": gflops_matmul(n, res_ms),
                    "metal_resident_runs": len(res_samples),
                    "metal_resident_inner": inner_gpu,
                    "metal_resident_rep_lo": rep_lo,
                    "metal_resident_rep_hi": rep_hi,
                    "metal_resident_batch_delta_ms": statistics.median(res_delta_ms),
                    "metal_e2e_ms": e2e_ms,
                    "metal_e2e_runs": len(e2e_samples),
                    "metal_cold_compile_ms": cold_ms,
                    "metal_compile_only_ms": compile_only_ms,
                    "metal_device_donations": gpu_stats.get("device_donations", 0),
                    "metal_device_live_bytes": gpu_stats.get("device_live_bytes", -1),
                    "metal_peak_rss_mb": round(gpu_res["peak_rss_mb"], 1),
                    "cpu_accelerate_ms": cpu_ms,
                    "cpu_accelerate_gflops": gflops_matmul(n, cpu_ms),
                    "cpu_non_blas": cpu_non_blas,
                    "cpu_status": cpu_status,
                    "numpy_ms": np_data.get("median_ms"),
                    "numpy_gflops": gflops_matmul(n, np_data.get("median_ms")),
                    "numpy_non_blas": bool(np_data.get("non_blas", False)),
                    "numpy_status": np_data.get("status", "ok"),
                    "speedup_vs_cpu": (cpu_ms / res_ms) if (cpu_ms is not None and res_ms > 0) else None,
                    "verified": True,
                }
                report["matmul"].append(row)
                np_label = (
                    f"{fmt_ms(np_data['median_ms'])}{' (non-BLAS)' if row['numpy_non_blas'] else ''}"
                    if np_data["status"] == "ok"
                    else f">{DEFAULT_TIMEOUT_S:.0f}s timeout (non-BLAS)"
                )
                cpu_label = (
                    f"{fmt_ms(cpu_ms)}{' (non-BLAS)' if cpu_non_blas else ''}"
                    if cpu_status == "ok"
                    else f">{DEFAULT_TIMEOUT_S:.0f}s timeout (non-BLAS)"
                )
                print(
                    f"[matmul] N={n:4d} {dtype:3s}  metal_res={fmt_ms(res_ms)} ({fmt_gf(row['metal_resident_gflops'])})  "
                    f"metal_e2e={fmt_ms(e2e_ms)}  cold={cold_ms:.0f}ms  "
                    f"cpu_accel={cpu_label}  numpy={np_label}  "
                    f"donations={row['metal_device_donations']} dev_live=0",
                    flush=True,
                )

        # 2. 20-step resident MLP training (F32 ad::value_and_grad): Metal GPU vs CPU accelerate
        mlp_cpu_pkg = tmp / "mlp_cpu"
        (mlp_cpu_pkg / "src").mkdir(parents=True)
        (mlp_cpu_pkg / "ker.toml").write_text(
            '[package]\nname = "mlp_cpu"\nversion = "0.1.0"\nedition = "2026"\n\n[numerical]\nbackend = "accelerate"\n',
            encoding="utf-8",
        )
        mlp_cpu_src = mlp_cpu_pkg / "src" / "main.ker"
        mlp_cpu_src.write_text(gen_mlp_cpu_ker(mlp_batch, mlp_dim, mlp_steps, mlp_warmups), encoding="utf-8")
        mlp_cpu_bin = mlp_cpu_pkg / "mlp_cpu_bin"
        build_ker_binary(ker_bin, mlp_cpu_pkg, mlp_cpu_src, mlp_cpu_bin, is_package=True, stats=True)
        mlp_cpu_res = run_watched([str(mlp_cpu_bin)], cwd=mlp_cpu_pkg)
        if mlp_cpu_res["killed_reason"] or mlp_cpu_res["returncode"] != 0:
            raise RuntimeError(
                f"MLP CPU accelerate failed (rc={mlp_cpu_res['returncode']}, killed={mlp_cpu_res['killed_reason']}):\n"
                f"{mlp_cpu_res['stdout']}\n{mlp_cpu_res['stderr']}"
            )
        mlp_cpu_row = parse_kv_lines(mlp_cpu_res["stdout"], "MLP ")[0]
        mlp_cpu_stats = parse_exit_stats(mlp_cpu_res["stdout"])
        assert mlp_cpu_stats.get("live_bytes") == 0, f"MLP CPU leak: {mlp_cpu_stats}"

        mlp_gpu_dir = tmp / "mlp_gpu"
        mlp_gpu_dir.mkdir()
        (mlp_gpu_dir / "ker.caps").write_text(caps_text, encoding="utf-8")
        mlp_gpu_src = mlp_gpu_dir / "mlp_gpu.ker"
        mlp_gpu_src.write_text(gen_mlp_metal_ker(mlp_batch, mlp_dim, mlp_steps, mlp_warmups), encoding="utf-8")
        mlp_gpu_bin = mlp_gpu_dir / "mlp_gpu_bin"
        build_ker_binary(ker_bin, mlp_gpu_dir, mlp_gpu_src, mlp_gpu_bin, stats=True)
        mlp_gpu_res = run_watched([str(mlp_gpu_bin)], cwd=mlp_gpu_dir)
        if mlp_gpu_res["killed_reason"] or mlp_gpu_res["returncode"] != 0 or "ERROR " in mlp_gpu_res["stdout"]:
            raise RuntimeError(
                f"MLP Metal GPU failed (rc={mlp_gpu_res['returncode']}, killed={mlp_gpu_res['killed_reason']}):\n"
                f"{mlp_gpu_res['stdout']}\n{mlp_gpu_res['stderr']}"
            )
        mlp_gpu_row = parse_kv_lines(mlp_gpu_res["stdout"], "MLP ")[0]
        mlp_gpu_stats = parse_exit_stats(mlp_gpu_res["stdout"])
        assert mlp_gpu_stats.get("live_bytes") == 0, f"MLP Metal host leak: {mlp_gpu_stats}"
        assert mlp_gpu_stats.get("device_live_bytes") == 0, f"MLP Metal device leak: {mlp_gpu_stats}"
        assert mlp_gpu_stats.get("device_donations", 0) >= mlp_steps, f"expected donations >= {mlp_steps}, got {mlp_gpu_stats}"

        # Verify numerical parity between Metal GPU and CPU accelerate oracle
        check_close("mlp loss0", float(mlp_gpu_row["loss0"]), float(mlp_cpu_row["loss0"]), 1e-3)
        check_close("mlp loss_end", float(mlp_gpu_row["loss_end"]), float(mlp_cpu_row["loss_end"]), 1e-3)
        check_close("mlp w2_sum", float(mlp_gpu_row["w2_sum"]), float(mlp_cpu_row["w2_sum"]), 5e-3)
        check_close("mlp w2_trace", float(mlp_gpu_row["w2_trace"]), float(mlp_cpu_row["w2_trace"]), 5e-3)
        assert float(mlp_gpu_row["loss_end"]) < float(mlp_gpu_row["loss0"]), (
            f"expected MLP loss to decrease: {mlp_gpu_row['loss0']} -> {mlp_gpu_row['loss_end']}"
        )

        gpu_mlp_ms = float(mlp_gpu_row["elapsed_ms"])
        cpu_mlp_ms = float(mlp_cpu_row["elapsed_ms"])
        report["mlp"] = {
            "batch": mlp_batch,
            "dim": mlp_dim,
            "steps": mlp_steps,
            "dtype": "F32",
            "metal_elapsed_ms": gpu_mlp_ms,
            "metal_ms_per_step": gpu_mlp_ms / mlp_steps,
            "metal_cold_ms": float(mlp_gpu_row["cold_ms"]),
            "metal_device_donations": mlp_gpu_stats.get("device_donations", 0),
            "metal_device_live_bytes": mlp_gpu_stats.get("device_live_bytes", -1),
            "metal_live_bytes": mlp_gpu_stats.get("live_bytes", -1),
            "cpu_accelerate_elapsed_ms": cpu_mlp_ms,
            "cpu_accelerate_ms_per_step": cpu_mlp_ms / mlp_steps,
            "speedup_vs_cpu": (cpu_mlp_ms / gpu_mlp_ms) if gpu_mlp_ms > 0 else None,
            "loss0": float(mlp_gpu_row["loss0"]),
            "loss_end": float(mlp_gpu_row["loss_end"]),
            "cpu_loss0": float(mlp_cpu_row["loss0"]),
            "cpu_loss_end": float(mlp_cpu_row["loss_end"]),
            "verified": True,
        }
        print(
            f"[mlp]    B={mlp_batch} D={mlp_dim} steps={mlp_steps} F32  "
            f"metal={gpu_mlp_ms:.1f}ms ({gpu_mlp_ms / mlp_steps:.2f}ms/step, cold={mlp_gpu_row['cold_ms']}ms)  "
            f"cpu_accel={cpu_mlp_ms:.1f}ms ({cpu_mlp_ms / mlp_steps:.2f}ms/step)  "
            f"loss={float(mlp_gpu_row['loss0']):.6f}->{float(mlp_gpu_row['loss_end']):.6f}  "
            f"donations={mlp_gpu_stats.get('device_donations', 0)} dev_live=0 live=0",
            flush=True,
        )

    return report


def render_markdown(report: dict[str, Any]) -> str:
    m = report["machine"]
    lines = [
        f"# Ker v1.1 GPU vs CPU Benchmark Report (`--{report['mode']}`)",
        "",
        f"- **Date (UTC):** {m.get('date_utc', '')}",
        f"- **Host:** {m.get('cpu', m.get('os', ''))} ({m.get('ram_gb', 'n/a')}, {m.get('os', '')})",
        f"- **Python:** {m.get('python', '')}",
        f"- **Build flags:** `ker build --release --opt 2 --stats`, `KER_MEM_LIMIT_MB={KER_MEM_LIMIT_MB}`, 30 s timeout / 4 GiB RSS watchdog",
        f"- **F64 Metal check:** rejected cleanly (`{report['f64_metal_check'].get('message', '')}`, `live_bytes=0`, `device_live_bytes=0`)",
        "",
        "## 1. Square Matrix Multiplication (`N x N`)",
        "",
        "| N | Dtype | Ker Metal (Resident) | Metal Throughput | Ker Metal (E2E) | Metal Cold Compile | Ker CPU `accelerate` | NumPy | Metal vs CPU | Verified |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in report["matmul"]:
        if r["dtype"] == "F64":
            np_str = fmt_ms(r["numpy_ms"])
            lines.append(
                f"| {r['n']} | F64 | n/a on Metal (`DtypeUnsupported`) | — | n/a | n/a | "
                f"{fmt_ms(r['cpu_accelerate_ms'])} ({fmt_gf(r['cpu_accelerate_gflops'])}) | "
                f"{np_str} ({fmt_gf(r['numpy_gflops'])}) | — | ok |"
            )
            continue
        if r.get("numpy_status") == "timeout":
            np_str = f">{DEFAULT_TIMEOUT_S:.0f}s timeout (non-BLAS)"
        else:
            suffix = " (non-BLAS)" if r.get("numpy_non_blas") else ""
            np_str = f"{fmt_ms(r['numpy_ms'])} ({fmt_gf(r['numpy_gflops'])}){suffix}"
        if r.get("cpu_status") == "timeout":
            cpu_str = f">{DEFAULT_TIMEOUT_S:.0f}s timeout (non-BLAS)"
            sp = ">30s / GPU"
        else:
            csuf = " (non-BLAS)" if r.get("cpu_non_blas") else ""
            cpu_str = f"{fmt_ms(r['cpu_accelerate_ms'])} ({fmt_gf(r['cpu_accelerate_gflops'])}){csuf}"
            sp = f"{r['speedup_vs_cpu']:.2f}x" if r.get("speedup_vs_cpu") is not None else "—"
        lines.append(
            f"| {r['n']} | {r['dtype']} | {fmt_ms(r['metal_resident_ms'])} | {fmt_gf(r['metal_resident_gflops'])} | "
            f"{fmt_ms(r['metal_e2e_ms'])} | {r['metal_cold_compile_ms']:.0f} ms | "
            f"{cpu_str} | "
            f"{np_str} | {sp} | ok |"
        )

    mlp = report["mlp"]
    sp_mlp = f"{mlp['speedup_vs_cpu']:.2f}x" if mlp.get("speedup_vs_cpu") is not None else "—"
    lines.extend([
        "",
        f"## 2. {mlp['steps']}-Step Resident MLP Training (`B={mlp['batch']}, D={mlp['dim']}`, F32 `ad::value_and_grad`)",
        "",
        "| Backend | Total Time | Per Step | Cold Compile + Warmup | Device Donations | `device_live_bytes` | `live_bytes` | Loss (`step 0 -> end`) | Speedup vs CPU |",
        "|:---|---:|---:|---:|---:|---:|---:|:---|---:|",
        f"| Ker Metal GPU | {mlp['metal_elapsed_ms']:.1f} ms | {mlp['metal_ms_per_step']:.2f} ms | {mlp['metal_cold_ms']:.0f} ms | {mlp['metal_device_donations']} | {mlp['metal_device_live_bytes']} | {mlp['metal_live_bytes']} | `{mlp['loss0']:.6f} -> {mlp['loss_end']:.6f}` | {sp_mlp} |",
        f"| Ker CPU `accelerate` | {mlp['cpu_accelerate_elapsed_ms']:.1f} ms | {mlp['cpu_accelerate_ms_per_step']:.2f} ms | — | — | — | 0 | `{mlp['cpu_loss0']:.6f} -> {mlp['cpu_loss_end']:.6f}` | 1.00x |",
        "",
        "*Notes:*",
        "1. *Every row is published verbatim, including small matrix sizes where Metal command-buffer dispatch overhead exceeds CPU AMX/BLAS. Resident GPU timings use differencing of two larger repetition batches (`rep_hi - rep_lo`, targeting >= 100 ms batch delta per trial) so integer-millisecond clock quantization typically stays below 1% (up to ~3.4% on the smallest 512/1024 matrices).*",
        "2. *Accumulation semantics: Ker CPU `F16` matmul is non-BLAS generic `dot_general` using Ker's locked `f64` round-once accumulation rule (bit-identical to the reference oracle), whereas Metal `F16` GEMM executes on Apple Silicon GPU tensor/matrix hardware with `f32` accumulation (verified at open time by both `4096x1.0` dot and `4096x0.1` reduction probes). NumPy `float16` matmul is non-BLAS and accumulates in `f16`.*",
        "3. *MLP CPU effective throughput: the 20-step `ad::value_and_grad` MLP CPU baseline exhibits lower effective GFLOP/s than raw isolated single-GEMM Accelerate in section 1/9a because each step executes the full forward+backward AD graph (ReLU/mask, broadcast biases, elementwise scaling/loss, SGD updates, and intermediate host tensor allocations) around the GEMM calls, whereas Metal compiles the entire step into one fused MPSGraph executable with donated ping-pong device buffers.*",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ker v1.1 GPU vs CPU Benchmark Harness")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", "--quick", action="store_true", help="Run fast smoke/quick suite (default)")
    group.add_argument("--full", action="store_true", help="Run full benchmark suite (N=512..4096, MLP B=256 D=1024)")
    parser.add_argument("--ker", default=None, help="Path to ker binary")
    parser.add_argument("--out", default=None, help="Optional Markdown output path")
    parser.add_argument("--json", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    report = run_suite(args)
    md = render_markdown(report)
    print("\n" + md)

    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"[written] {args.out}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[written] {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
