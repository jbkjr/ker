#!/usr/bin/env python3
"""Reproducible Adversarial Benchmark Harness for Ker v1.0 (PLAN_V1.md §2.3 & §5).

Modes:
  --smoke   Tiny sizes (< 15s) verifying that every Ker, C, Rust, and Python/NumPy
            benchmark compiles cleanly and produces identical verified checksums,
            zero leaks (`live_bytes=0`), and expected FBIP/effect stats.
  --full    Production sizes (100k & 1M collections/sorts/effects, 10k & 50k ReDoS,
            1/2/4/8-thread par_map scaling, 512x512 & 1024x1024 F64/F32 CPU Tensor
            matmul, and Reverse AD MLP training step), measuring warmup + median of
            N runs, IQR spread, peak RSS, and `--stats` allocation/reuse counts.

Flags:
  --ker PATH     Path to `ker` binary (default: target/release/ker, then target/debug/ker)
  --out PATH     Write publication-grade Markdown report (e.g., BENCHMARKS.md)
  --json PATH    Write raw structured JSON report
  --only LIST    Comma-separated subset of suites to run (default: all 8)
  --runs N       Override timed measurement rounds per benchmark (default: 1 in smoke, 5 in full)
  --warmup N     Override warmup rounds (default: 0 in smoke, 1 in full)

Safety (always enforced):
  - `KER_MEM_LIMIT_MB=1024` on every compiled Ker subprocess.
  - Wall timeout <= 30s (short 3.0s cap on pathological Python `re` ReDoS bomb).
  - Live 4 GiB RSS watchdog via macOS `proc_pid_rusage` / Linux `/proc`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import datetime
import json
import math
import os
import platform
import re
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
BENCHES = ROOT / "benches"
V10_DIR = BENCHES / "v10"
RUNTIME_DIR = ROOT / "runtime"

MAX_RSS_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
DEFAULT_TIMEOUT_S = 30.0
KER_MEM_LIMIT_MB = "1024"

ALL_SUITES = [
    "array_sort",
    "list_sort",
    "dict",
    "sorted_dict",
    "regex",
    "effects_fbip",
    "par_map",
    "tensor_ad",
]

# ---------------------------------------------------------------------------
# System safety: live RSS tree inspector (macOS libSystem / Linux /proc)

_IS_MACOS = sys.platform == "darwin"
_IS_LINUX = sys.platform.startswith("linux")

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
    timeout_s: float = DEFAULT_TIMEOUT_S,
    allow_timeout: bool = False,
    check: bool = True,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute a subprocess with KER_MEM_LIMIT_MB=1024, wall timeout, 4 GiB RSS watchdog, and peak RSS capture."""
    env = os.environ.copy()
    env["KER_MEM_LIMIT_MB"] = KER_MEM_LIMIT_MB
    if extra_env:
        env.update(extra_env)

    t0 = time.perf_counter_ns()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        start_new_session=True,
    )

    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []

    def _drain(stream, sink: list[bytes]) -> None:
        try:
            sink.append(stream.read())
        finally:
            stream.close()

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    oom_killed = False
    peak_live_rss = 0
    ru_maxrss_bytes = 0
    exit_code = -1
    ticks = 0

    while True:
        pid_done, status, rusage = os.wait4(proc.pid, os.WNOHANG)
        if pid_done == proc.pid:
            if os.WIFEXITED(status):
                exit_code = os.WEXITSTATUS(status)
            elif os.WIFSIGNALED(status):
                exit_code = -os.WTERMSIG(status)
            # macOS ru_maxrss is in bytes; Linux ru_maxrss is in KiB
            ru_maxrss_bytes = int(rusage.ru_maxrss) * (1 if _IS_MACOS else 1024)
            break

        elapsed_s = (time.perf_counter_ns() - t0) / 1e9
        if elapsed_s > timeout_s:
            timed_out = True
            _kill_pg(proc.pid)
            _, status, rusage = os.wait4(proc.pid, 0)
            ru_maxrss_bytes = int(rusage.ru_maxrss) * (1 if _IS_MACOS else 1024)
            exit_code = -9
            break

        ticks += 1
        if ticks % 8 == 0:
            rss = _tree_rss_bytes(proc.pid)
            if rss > peak_live_rss:
                peak_live_rss = rss
            if rss > MAX_RSS_BYTES:
                oom_killed = True
                _kill_pg(proc.pid)
                _, status, rusage = os.wait4(proc.pid, 0)
                ru_maxrss_bytes = int(rusage.ru_maxrss) * (1 if _IS_MACOS else 1024)
                exit_code = -9
                break

        time.sleep(0.015)

    wall_ms = (time.perf_counter_ns() - t0) / 1e6
    t_out.join(timeout=2.0)
    t_err.join(timeout=2.0)
    stdout = b"".join(out_chunks).decode("utf-8", errors="replace")
    stderr = b"".join(err_chunks).decode("utf-8", errors="replace")
    rss_mib = round(max(peak_live_rss, ru_maxrss_bytes) / (1024 * 1024), 2)

    if oom_killed:
        raise RuntimeError(f"RSS watchdog (>4 GiB) killed command: {' '.join(cmd)}")
    if timed_out and not allow_timeout:
        raise RuntimeError(f"Wall timeout (>{timeout_s:.1f}s) killed command: {' '.join(cmd)}\nstderr:\n{stderr}")
    if check and not timed_out and exit_code != 0:
        raise RuntimeError(
            f"Command failed (exit {exit_code}): {' '.join(cmd)}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        )

    return {
        "code": exit_code,
        "stdout": stdout,
        "stderr": stderr,
        "wall_ms": wall_ms,
        "rss_mib": rss_mib,
        "timed_out": timed_out,
    }


def first_line(cmd: list[str]) -> str:
    try:
        res = run_watched(cmd, timeout_s=10.0, check=False)
        out = (res["stdout"] or res["stderr"]).strip()
        return out.splitlines()[0] if out else "unknown"
    except Exception as exc:
        return f"unavailable ({exc})"


# ---------------------------------------------------------------------------
# Output parsing (`BENCH ...` and `STATS label=...`)

def parse_bench_lines(stdout: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for line in stdout.splitlines():
        if not line.startswith("BENCH "):
            continue
        fields: dict[str, str] = {}
        for tok in line[6:].split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                fields[k] = v
        name = fields.get("case")
        if name:
            out[name] = fields
    return out


def parse_stats_lines(stdout: str) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for line in stdout.splitlines():
        if not line.startswith("STATS label="):
            continue
        parts = line[6:].split()
        label = ""
        vals: dict[str, int] = {}
        for tok in parts:
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            if k == "label":
                label = v
            else:
                try:
                    vals[k] = int(v)
                except ValueError:
                    pass
        if label:
            out[label] = vals
    return out


# ---------------------------------------------------------------------------
# Fixture parameterization & Ker build helpers

def render_ker_template(template_path: Path, params: dict[str, Any], dims: dict[str, str] | None = None) -> str:
    lines = template_path.read_text(encoding="utf-8").splitlines()
    out_lines: list[str] = []
    for line in lines:
        m = re.search(r"// @PARAM:([A-Z0-9_]+)\s*$", line)
        if m and m.group(1) in params:
            key = m.group(1)
            indent = line[: len(line) - len(line.lstrip())]
            lhs = line.split("=", 1)[0].strip()
            out_lines.append(f"{indent}{lhs} = {params[key]} // @PARAM:{key}")
            continue
        if dims:
            m_dim = re.search(r"// @(DIM:[A-Z0-9_]+|MLP_[A-Z0-9_]+)\s*$", line)
            if m_dim and m_dim.group(1) in dims:
                tag = m_dim.group(1)
                spec = dims[tag]
                if tag == "DIM:N":
                    line = line.replace("Fin[16]", f"Fin[{spec}]")
                elif tag == "MLP_W1":
                    line = line.replace("(Fin[8], Fin[8])", spec)
                elif tag == "MLP_B1":
                    line = line.replace("Fin[8]", spec)
                elif tag == "MLP_W2":
                    line = line.replace("(Fin[8], Fin[2])", spec)
                elif tag == "MLP_B2":
                    line = line.replace("Fin[2]", spec)
                elif tag == "MLP_X":
                    line = line.replace("(Fin[4], Fin[8])", spec)
                elif tag == "MLP_H":
                    line = line.replace("(Fin[4], Fin[8])", spec)
                elif tag == "MLP_Y":
                    line = line.replace("(Fin[4], Fin[2])", spec)
        out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def build_ker_file(
    ker_bin: Path,
    src_text: str,
    work_dir: Path,
    stem: str,
    *,
    stats: bool = False,
) -> tuple[Path, float]:
    src_path = work_dir / f"{stem}.ker"
    src_path.write_text(src_text, encoding="utf-8")
    bin_path = work_dir / f"{stem}{'_stats' if stats else ''}_bin"
    cmd = [
        str(ker_bin),
        "build",
        "--release",
        "--opt",
        "2",
        "--native-only",
        "-o",
        str(bin_path),
    ]
    if stats:
        cmd.append("--stats")
    cmd.append(str(src_path))
    res = run_watched(cmd, cwd=work_dir, timeout_s=30.0)
    return bin_path, res["wall_ms"]


def build_ker_package(
    ker_bin: Path,
    src_text: str,
    work_dir: Path,
    pkg_name: str,
    backend: str,
    *,
    stats: bool = False,
) -> tuple[Path, float]:
    pkg_dir = work_dir / f"pkg_{pkg_name}_{backend}{'_stats' if stats else ''}"
    (pkg_dir / "src").mkdir(parents=True, exist_ok=True)
    toml = (
        f'[package]\nname = "{pkg_name}"\nversion = "0.1.0"\nedition = "2026"\n\n'
        f'[numerical]\nbackend = "{backend}"\n'
    )
    (pkg_dir / "ker.toml").write_text(toml, encoding="utf-8")
    (pkg_dir / "src" / "main.ker").write_text(src_text, encoding="utf-8")
    bin_path = work_dir / f"{pkg_name}_{backend}{'_stats' if stats else ''}_bin"
    cmd = [
        str(ker_bin),
        "build",
        "--release",
        "--opt",
        "2",
        "-o",
        str(bin_path),
    ]
    if stats:
        cmd.append("--stats")
    cmd.append(str(pkg_dir))
    res = run_watched(cmd, cwd=pkg_dir, timeout_s=30.0)
    return bin_path, res["wall_ms"]


# ---------------------------------------------------------------------------
# Timed execution & aggregation helper

def measure_runs(
    cmd: list[str],
    *,
    warmup: int,
    runs: int,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute warmup + N sequential timed runs; aggregate median/IQR per BENCH case + peak RSS."""
    for _ in range(warmup):
        run_watched(cmd, timeout_s=timeout_s, extra_env=extra_env)

    samples_by_case: dict[str, list[float]] = {}
    last_fields: dict[str, dict[str, str]] = {}
    wall_samples: list[float] = []
    peak_rss_mib = 0.0

    for _ in range(runs):
        res = run_watched(cmd, timeout_s=timeout_s, extra_env=extra_env)
        wall_samples.append(res["wall_ms"])
        if res["rss_mib"] > peak_rss_mib:
            peak_rss_mib = res["rss_mib"]
        parsed = parse_bench_lines(res["stdout"])
        for cname, fields in parsed.items():
            last_fields[cname] = fields
            if "elapsed_ms" in fields:
                samples_by_case.setdefault(cname, []).append(float(fields["elapsed_ms"]))

    cases: dict[str, dict[str, Any]] = {}
    for cname, fields in last_fields.items():
        vals = sorted(samples_by_case.get(cname, [0.0]))
        med = statistics.median(vals)
        p25 = vals[len(vals) // 4]
        p75 = vals[(3 * len(vals)) // 4]
        cases[cname] = {
            "median_ms": round(med, 3),
            "p25_ms": round(p25, 3),
            "p75_ms": round(p75, 3),
            "fields": fields,
        }

    return {
        "cases": cases,
        "median_wall_ms": round(statistics.median(wall_samples), 3) if wall_samples else 0.0,
        "peak_rss_mib": round(peak_rss_mib, 2),
    }


def collect_stats(bin_path: Path, timeout_s: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    res = run_watched([str(bin_path)], timeout_s=timeout_s)
    stats = parse_stats_lines(res["stdout"])
    exit_st = stats.get("exit", {})
    live = exit_st.get("live_bytes", -1)
    if live != 0:
        raise AssertionError(
            f"{bin_path.name}: expected live_bytes=0 at exit, got {live}\nstdout:\n{res['stdout']}"
        )
    return {
        "stats": stats,
        "bench": parse_bench_lines(res["stdout"]),
        "rss_mib": res["rss_mib"],
    }


def assert_eq_chk(label: str, a: str, b: str) -> None:
    if a != b:
        raise AssertionError(f"Checksum mismatch for {label}: {a!r} != {b!r}")


def assert_close_float(label: str, a: float, b: float, rtol: float, atol: float = 1e-12) -> None:
    if not (math.isfinite(a) and math.isfinite(b)):
        raise AssertionError(f"Non-finite float for {label}: {a} vs {b}")
    err = abs(a - b)
    tol = atol + rtol * max(abs(a), abs(b))
    if err > tol:
        raise AssertionError(f"Float mismatch for {label}: {a} vs {b} (err={err:.3e} > tol={tol:.3e})")


# ---------------------------------------------------------------------------
# Hardware / environment metadata

def collect_env(ker_bin: Path) -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    ram_gb = "unknown"
    if _IS_MACOS:
        cpu = first_line(["sysctl", "-n", "machdep.cpu.brand_string"]) or cpu
        mem_raw = first_line(["sysctl", "-n", "hw.memsize"])
        try:
            ram_gb = f"{int(mem_raw) / (1024 ** 3):.0f} GiB"
        except ValueError:
            pass
    numpy_ver = first_line(["python3", "-c", "import numpy as np; print(np.__version__)"])
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu,
        "cpu_count": os.cpu_count() or 1,
        "ram": ram_gb,
        "ker_bin": str(ker_bin),
        "ker_version": first_line([str(ker_bin), "--version"]),
        "cc": first_line(["cc", "--version"]),
        "rustc": first_line(["rustc", "--version"]),
        "python3": first_line(["python3", "--version"]),
        "numpy": numpy_ver,
    }


# ---------------------------------------------------------------------------
# Suite runners

def run_suite_array_sort(
    ker_bin: Path, c_bin: Path, rust_bin: Path, tmp: Path, *, smoke: bool, warmup: int, runs: int
) -> dict[str, Any]:
    sizes = [512] if smoke else [100_000, 1_000_000]
    results: dict[str, Any] = {"sizes": {}}

    # Compile all size binaries in parallel
    compiled: dict[int, tuple[Path, Path]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {}
        for n in sizes:
            src = render_ker_template(V10_DIR / "ker_array_sort.ker", {"N": n})
            futs[(n, False)] = ex.submit(build_ker_file, ker_bin, src, tmp, f"array_sort_{n}", stats=False)
            futs[(n, True)] = ex.submit(build_ker_file, ker_bin, src, tmp, f"array_sort_{n}", stats=True)
        for n in sizes:
            b_fast, _ = futs[(n, False)].result()
            b_stat, _ = futs[(n, True)].result()
            compiled[n] = (b_fast, b_stat)

    for n in sizes:
        b_fast, b_stat = compiled[n]
        ker_m = measure_runs([str(b_fast)], warmup=warmup, runs=runs)
        ker_st = collect_stats(b_stat)
        c_m = measure_runs([str(c_bin), "array_sort", str(n)], warmup=warmup, runs=runs)
        rs_m = measure_runs([str(rust_bin), "array_sort", str(n)], warmup=warmup, runs=runs)
        py_m = measure_runs(["python3", str(V10_DIR / "py_baselines.py"), "array_sort", str(n)], warmup=warmup, runs=runs)

        # Verify exact checksums across ALL 4 languages + unique vs aliased
        for dist in ["random", "sorted", "reverse", "duplicates"]:
            k_chk = ker_m["cases"][f"array_sort_unique_{dist}"]["fields"]["checksum"]
            assert ker_m["cases"][f"array_sort_unique_{dist}"]["fields"]["ok"] == "true"
            assert_eq_chk(f"array_sort({n},{dist}) ker vs c_qsort", k_chk, c_m["cases"][f"c_qsort_{dist}"]["fields"]["checksum"])
            assert_eq_chk(f"array_sort({n},{dist}) ker vs c_merge", k_chk, c_m["cases"][f"c_mergesort_{dist}"]["fields"]["checksum"])
            assert_eq_chk(f"array_sort({n},{dist}) ker vs rust", k_chk, rs_m["cases"][f"rust_slice_sort_{dist}"]["fields"]["checksum"])
            assert_eq_chk(f"array_sort({n},{dist}) ker vs python", k_chk, py_m["cases"][f"py_sorted_{dist}"]["fields"]["checksum"])
        for dist in ["random", "sorted", "reverse", "duplicates"]:
            k_u = ker_m["cases"][f"array_sort_unique_{dist}"]["fields"]["checksum"]
            k_a = ker_m["cases"][f"array_sort_aliased_{dist}"]["fields"]["checksum"]
            assert_eq_chk(f"array_sort({n},{dist}) unique vs aliased", k_u, k_a)

        results["sizes"][str(n)] = {
            "ker": ker_m,
            "ker_stats": ker_st["stats"],
            "c": c_m,
            "rust": rs_m,
            "python": py_m,
        }
    return results


def run_suite_list_sort(
    ker_bin: Path, c_bin: Path, rust_bin: Path, tmp: Path, *, smoke: bool, warmup: int, runs: int
) -> dict[str, Any]:
    n = 256 if smoke else 100_000
    src = render_ker_template(V10_DIR / "ker_list_sort.ker", {"N": n})
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_fast = ex.submit(build_ker_file, ker_bin, src, tmp, f"list_sort_{n}", stats=False)
        f_stat = ex.submit(build_ker_file, ker_bin, src, tmp, f"list_sort_{n}", stats=True)
        b_fast, _ = f_fast.result()
        b_stat, _ = f_stat.result()

    ker_m = measure_runs([str(b_fast)], warmup=warmup, runs=runs)
    ker_st = collect_stats(b_stat)
    c_m = measure_runs([str(c_bin), "list_sort", str(n)], warmup=warmup, runs=runs)
    rs_m = measure_runs([str(rust_bin), "array_sort", str(n)], warmup=warmup, runs=runs)
    py_m = measure_runs(["python3", str(V10_DIR / "py_baselines.py"), "array_sort", str(n)], warmup=warmup, runs=runs)

    for dist in ["random", "sorted", "reverse"]:
        k_chk = ker_m["cases"][f"list_sort_unique_{dist}"]["fields"]["checksum"]
        assert ker_m["cases"][f"list_sort_unique_{dist}"]["fields"]["ok"] == "true"
        assert_eq_chk(f"list_sort({n},{dist}) ker vs c", k_chk, c_m["cases"][f"c_list_inplace_{dist}"]["fields"]["checksum"])
        assert_eq_chk(f"list_sort({n},{dist}) ker vs rust", k_chk, rs_m["cases"][f"rust_slice_sort_{dist}"]["fields"]["checksum"])
        assert_eq_chk(f"list_sort({n},{dist}) ker vs python", k_chk, py_m["cases"][f"py_sorted_{dist}"]["fields"]["checksum"])
    for dist in ["random", "sorted", "reverse"]:
        assert_eq_chk(
            f"list_sort({n},{dist}) unique vs aliased",
            ker_m["cases"][f"list_sort_unique_{dist}"]["fields"]["checksum"],
            ker_m["cases"][f"list_sort_aliased_{dist}"]["fields"]["checksum"],
        )
    assert_eq_chk(
        f"list_sort({n},random) ker aliased vs c copy",
        ker_m["cases"]["list_sort_aliased_random"]["fields"]["checksum"],
        c_m["cases"]["c_list_copy_random"]["fields"]["checksum"],
    )
    for dist in ["random", "sorted", "reverse"]:
        st_u = ker_st["stats"].get(f"list_sort_unique_{dist}", {})
        if st_u.get("adt_allocs") != 0:
            raise AssertionError(
                f"list_sort_unique_{dist}({n}) expected adt_allocs=0 (FBIP kt_v6_list_sort), got {st_u}"
            )

    return {
        "n": n,
        "ker": ker_m,
        "ker_stats": ker_st["stats"],
        "c": c_m,
        "rust": rs_m,
        "python": py_m,
    }


def run_suite_dict(
    ker_bin: Path, rust_bin: Path, tmp: Path, *, smoke: bool, warmup: int, runs: int
) -> dict[str, Any]:
    configs = [(256, 256)] if smoke else [(100_000, 100_000), (1_000_000, 100_000)]
    results: dict[str, Any] = {"sizes": {}}

    compiled: dict[int, tuple[Path, Path]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {}
        for n, ops in configs:
            src = render_ker_template(V10_DIR / "ker_dict.ker", {"N": n, "OPS": ops})
            futs[(n, False)] = ex.submit(build_ker_file, ker_bin, src, tmp, f"dict_{n}", stats=False)
            futs[(n, True)] = ex.submit(build_ker_file, ker_bin, src, tmp, f"dict_{n}", stats=True)
        for n, _ in configs:
            compiled[n] = (futs[(n, False)].result()[0], futs[(n, True)].result()[0])

    for n, ops in configs:
        b_fast, b_stat = compiled[n]
        ker_m = measure_runs([str(b_fast)], warmup=warmup, runs=runs)
        ker_st = collect_stats(b_stat)
        rs_m = measure_runs([str(rust_bin), "dict", str(n), str(ops)], warmup=warmup, runs=runs)
        py_m = measure_runs(["python3", str(V10_DIR / "py_baselines.py"), "dict", str(n), str(ops)], warmup=warmup, runs=runs)

        # Cross-verify exact checksums
        for tag in ["random", "adversarial"]:
            assert_eq_chk(
                f"dict_int_insert_{tag}({n}) ker vs rust",
                ker_m["cases"][f"dict_int_insert_{tag}"]["fields"]["checksum"],
                rs_m["cases"][f"rust_hashmap_int_insert_{tag}"]["fields"]["checksum"],
            )
            assert_eq_chk(
                f"dict_int_lookup_{tag}({n}) ker vs rust",
                ker_m["cases"][f"dict_int_lookup_{tag}"]["fields"]["checksum"],
                rs_m["cases"][f"rust_hashmap_int_lookup_{tag}"]["fields"]["checksum"],
            )
            assert_eq_chk(
                f"dict_int_lookup_{tag}({n}) ker vs python",
                ker_m["cases"][f"dict_int_lookup_{tag}"]["fields"]["checksum"],
                py_m["cases"][f"py_dict_int_lookup_{tag}"]["fields"]["checksum"],
            )
        assert_eq_chk(
            f"dict_int_unique_overwrite({n}) ker vs rust",
            ker_m["cases"]["dict_int_unique_overwrite"]["fields"]["checksum"],
            rs_m["cases"]["rust_hashmap_int_overwrite"]["fields"]["checksum"],
        )
        assert_eq_chk(
            f"dict_int_unique_overwrite({n}) ker vs python",
            ker_m["cases"]["dict_int_unique_overwrite"]["fields"]["checksum"],
            py_m["cases"]["py_dict_int_overwrite"]["fields"]["checksum"],
        )
        assert_eq_chk(
            f"dict_int_shared_overwrite({n}) orig preserved",
            ker_m["cases"]["dict_int_shared_overwrite"]["fields"]["orig0"],
            "1",
        )
        assert_eq_chk(
            f"dict_str_lookup({n}) ker vs rust",
            ker_m["cases"]["dict_str_lookup"]["fields"]["checksum"],
            rs_m["cases"]["rust_hashmap_str_lookup"]["fields"]["checksum"],
        )
        assert_eq_chk(
            f"dict_str_lookup({n}) ker vs python",
            ker_m["cases"]["dict_str_lookup"]["fields"]["checksum"],
            py_m["cases"]["py_dict_str_lookup"]["fields"]["checksum"],
        )
        assert_eq_chk(
            f"dict_str_unique_overwrite({n}) ker vs rust",
            ker_m["cases"]["dict_str_unique_overwrite"]["fields"]["checksum"],
            rs_m["cases"]["rust_hashmap_str_overwrite"]["fields"]["checksum"],
        )
        assert_eq_chk(
            f"dict_str_shared_overwrite({n}) orig preserved",
            ker_m["cases"]["dict_str_shared_overwrite"]["fields"]["orig0"],
            "1",
        )

        # Compute per-overwrite microsecond metric for shared COW overwrite
        sh_int_ms = ker_m["cases"]["dict_int_shared_overwrite"]["median_ms"]
        sh_str_ms = ker_m["cases"]["dict_str_shared_overwrite"]["median_ms"]
        results["sizes"][str(n)] = {
            "ops": ops,
            "ker": ker_m,
            "ker_stats": ker_st["stats"],
            "ker_shared_int_us_per_op": round((sh_int_ms * 1000.0) / ops, 3),
            "ker_shared_str_us_per_op": round((sh_str_ms * 1000.0) / ops, 3),
            "rust": rs_m,
            "python": py_m,
        }
    return results


def run_suite_sorted_dict(
    ker_bin: Path, rust_bin: Path, tmp: Path, *, smoke: bool, warmup: int, runs: int
) -> dict[str, Any]:
    configs = [(256, 256)] if smoke else [(100_000, 100_000), (1_000_000, 100_000)]
    results: dict[str, Any] = {"sizes": {}}

    compiled: dict[int, tuple[Path, Path]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {}
        for n, ops in configs:
            src = render_ker_template(V10_DIR / "ker_sorted_dict.ker", {"N": n, "OPS": ops})
            futs[(n, False)] = ex.submit(build_ker_file, ker_bin, src, tmp, f"sdict_{n}", stats=False)
            futs[(n, True)] = ex.submit(build_ker_file, ker_bin, src, tmp, f"sdict_{n}", stats=True)
        for n, _ in configs:
            compiled[n] = (futs[(n, False)].result()[0], futs[(n, True)].result()[0])

    for n, ops in configs:
        b_fast, b_stat = compiled[n]
        ker_m = measure_runs([str(b_fast)], warmup=warmup, runs=runs)
        ker_st = collect_stats(b_stat)
        rs_m = measure_runs([str(rust_bin), "sorted_dict", str(n)], warmup=warmup, runs=runs)

        for kind in ["int", "str"]:
            for op in ["insert", "lookup", "iterate"]:
                assert_eq_chk(
                    f"sdict_{kind}_{op}({n}) ker vs rust",
                    ker_m["cases"][f"sdict_{kind}_{op}"]["fields"]["checksum"],
                    rs_m["cases"][f"rust_btreemap_{kind}_{op}"]["fields"]["checksum"],
                )
            assert_eq_chk(
                f"sdict_{kind}_shared_overwrite({n}) orig preserved",
                ker_m["cases"][f"sdict_{kind}_shared_overwrite"]["fields"]["orig0"],
                "1",
            )

        sh_int_ms = ker_m["cases"]["sdict_int_shared_overwrite"]["median_ms"]
        sh_str_ms = ker_m["cases"]["sdict_str_shared_overwrite"]["median_ms"]
        results["sizes"][str(n)] = {
            "ops": ops,
            "ker": ker_m,
            "ker_stats": ker_st["stats"],
            "ker_shared_int_us_per_op": round((sh_int_ms * 1000.0) / ops, 3),
            "ker_shared_str_us_per_op": round((sh_str_ms * 1000.0) / ops, 3),
            "rust": rs_m,
        }
    return results


def run_suite_regex(
    ker_bin: Path, tmp: Path, *, smoke: bool, warmup: int, runs: int
) -> dict[str, Any]:
    lines = 50 if smoke else 2_000
    redos_small = 18 if smoke else 10_000
    redos_big = 2_000 if smoke else 50_000
    py_redos_sizes = [18] if smoke else [24, 10_000, 50_000]

    src = render_ker_template(
        V10_DIR / "ker_regex.ker",
        {"LINES": lines, "REDOS_SMALL": redos_small, "REDOS_BIG": redos_big},
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_fast = ex.submit(build_ker_file, ker_bin, src, tmp, "regex", stats=False)
        f_stat = ex.submit(build_ker_file, ker_bin, src, tmp, "regex", stats=True)
        b_fast, _ = f_fast.result()
        b_stat, _ = f_stat.result()

    ker_m = measure_runs([str(b_fast)], warmup=warmup, runs=runs)
    ker_st = collect_stats(b_stat)
    py_norm = measure_runs(
        ["python3", str(V10_DIR / "py_baselines.py"), "regex_normal", str(lines)],
        warmup=warmup,
        runs=runs,
    )

    assert_eq_chk(
        "regex_normal matches",
        ker_m["cases"]["regex_normal"]["fields"]["matches"],
        py_norm["cases"]["py_regex_normal"]["fields"]["matches"],
    )
    assert_eq_chk(
        "regex_normal checksum",
        ker_m["cases"]["regex_normal"]["fields"]["checksum"],
        py_norm["cases"]["py_regex_normal"]["fields"]["checksum"],
    )
    assert_eq_chk("regex_redos_small matched", ker_m["cases"]["regex_redos_small"]["fields"]["matched"], "false")
    assert_eq_chk("regex_redos_big matched", ker_m["cases"]["regex_redos_big"]["fields"]["matched"], "false")

    py_redos: dict[str, Any] = {}
    for k in py_redos_sizes:
        # Cap pathological Python backtracking at 3.0s so we record exponential blowup cleanly
        cap_s = 5.0 if k <= 24 else 3.0
        res = run_watched(
            ["python3", str(V10_DIR / "py_baselines.py"), "regex_redos", str(k)],
            timeout_s=cap_s,
            allow_timeout=True,
            check=False,
        )
        if res["timed_out"]:
            py_redos[str(k)] = {"timed_out": True, "timeout_ms": int(cap_s * 1000)}
        else:
            parsed = parse_bench_lines(res["stdout"])
            f = parsed["py_regex_redos"]
            assert_eq_chk(f"py_regex_redos({k}) matched", f["matched"], "false")
            py_redos[str(k)] = {
                "timed_out": False,
                "elapsed_ms": float(f["elapsed_ms"]),
                "matched": f["matched"],
            }

    return {
        "lines": lines,
        "redos_small": redos_small,
        "redos_big": redos_big,
        "ker": ker_m,
        "ker_stats": ker_st["stats"],
        "python_normal": py_norm,
        "python_redos": py_redos,
    }


def run_suite_effects_fbip(
    ker_bin: Path, c_bin: Path, rust_bin: Path, tmp: Path, *, smoke: bool, warmup: int, runs: int
) -> dict[str, Any]:
    params = (
        {
            "TAIL_N": 5_000,
            "ONCE_D1": 200,
            "ONCE_D32": 200,
            "MANY_D1": 200,
            "MANY_D32": 200,
            "REV_N": 500,
            "RB_N": 200,
            "REVAD_N1": 200,
            "REVAD_N2": 500,
        }
        if smoke
        else {
            "TAIL_N": 1_000_000,
            "ONCE_D1": 1_000_000,
            "ONCE_D32": 200_000,
            "MANY_D1": 300_000,
            "MANY_D32": 30_000,
            "REV_N": 100_000,
            "RB_N": 50_000,
            "REVAD_N1": 100_000,
            "REVAD_N2": 1_000_000,
        }
    )
    src = render_ker_template(V10_DIR / "ker_effects_fbip.ker", params)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_fast = ex.submit(build_ker_file, ker_bin, src, tmp, "effects_fbip", stats=False)
        f_stat = ex.submit(build_ker_file, ker_bin, src, tmp, "effects_fbip", stats=True)
        b_fast, _ = f_fast.result()
        b_stat, _ = f_stat.result()

    ker_m = measure_runs([str(b_fast)], warmup=warmup, runs=runs)
    ker_st = collect_stats(b_stat)
    c_tail = measure_runs([str(c_bin), "tail_state", str(params["TAIL_N"])], warmup=warmup, runs=runs)
    py_tail = measure_runs(
        ["python3", str(V10_DIR / "py_baselines.py"), "tail_state", str(params["TAIL_N"])],
        warmup=warmup,
        runs=runs,
    )
    rs_rb = measure_runs([str(rust_bin), "rb_set", str(params["RB_N"])], warmup=warmup, runs=runs)

    # 6a. Tail state exact parity + continuation_allocs == 0
    k_tail_chk = ker_m["cases"]["tail_state"]["fields"]["checksum"]
    assert_eq_chk("tail_state ker vs c", k_tail_chk, c_tail["cases"]["c_tail_state"]["fields"]["checksum"])
    assert_eq_chk("tail_state ker vs python", k_tail_chk, py_tail["cases"]["py_tail_state"]["fields"]["checksum"])
    tail_cont_allocs = ker_st["stats"].get("tail_state", {}).get("continuation_allocs", -1)
    if tail_cont_allocs != 0:
        raise AssertionError(f"Tail state handler allocated continuations: {tail_cont_allocs}")

    # 6b. Once & Many exact checksums
    for cname, ops_key, depth, is_multi in [
        ("once_d1", "ONCE_D1", 1, False),
        ("once_d32", "ONCE_D32", 32, False),
        ("many_d1", "MANY_D1", 1, True),
        ("many_d32", "MANY_D32", 32, True),
    ]:
        ops = params[ops_key]
        want = ops * (2 * depth + 3) if is_multi else ops * (depth + 2)
        assert_eq_chk(f"{cname} checksum", ker_m["cases"][cname]["fields"]["checksum"], str(want))

    # 6c(i). @fbip(0) List reverse: unique (0 fresh adt allocs, N adt_reuses) vs aliased (0 adt_reuses)
    rev_u = ker_m["cases"]["fbip_rev_unique"]["fields"]
    rev_a = ker_m["cases"]["fbip_rev_aliased"]["fields"]
    assert_eq_chk("fbip_rev unique vs aliased checksum", rev_u["checksum"], rev_a["checksum"])
    st_rev_u = ker_st["stats"].get("fbip_rev_unique", {})
    st_rev_a = ker_st["stats"].get("fbip_rev_aliased", {})
    if st_rev_u.get("adt_allocs") != 0 or st_rev_u.get("adt_reuses") != params["REV_N"]:
        raise AssertionError(f"fbip_rev_unique expected adt_allocs=0, adt_reuses={params['REV_N']}, got {st_rev_u}")
    if st_rev_a.get("adt_reuses") != 0 or st_rev_a.get("adt_allocs") != params["REV_N"]:
        raise AssertionError(f"fbip_rev_aliased expected adt_reuses=0, adt_allocs={params['REV_N']}, got {st_rev_a}")

    # 6c(ii). Red-Black tree FBIP unique == aliased == Rust BTreeSet
    rb_u = ker_m["cases"]["rb_unique"]["fields"]
    rb_a = ker_m["cases"]["rb_aliased"]["fields"]
    rb_r = rs_rb["cases"]["rust_btreeset"]["fields"]
    assert_eq_chk("rb unique vs aliased count", rb_u["count"], rb_a["count"])
    assert_eq_chk("rb unique vs aliased checksum", rb_u["checksum"], rb_a["checksum"])
    assert_eq_chk("rb unique vs rust count", rb_u["count"], rb_r["count"])
    assert_eq_chk("rb unique vs rust checksum", rb_u["checksum"], rb_r["checksum"])

    # 6d. Reverse AD effects tape exact analytical checks
    for cname, nkey in [("revad_effects_small", "REVAD_N1"), ("revad_effects_large", "REVAD_N2")]:
        rn = params[nkey]
        f = ker_m["cases"][cname]["fields"]
        assert_eq_chk(f"{cname} nodes", f["nodes"], str(rn + 3))
        assert_close_float(f"{cname} loss", float(f["loss"]), 1.0 + 0.25 * rn, rtol=1e-9)
        assert_close_float(f"{cname} dx", float(f["dx"]), 1.0, rtol=1e-9)
        assert_close_float(f"{cname} db", float(f["db"]), 0.5 * rn, rtol=1e-9)

    return {
        "params": params,
        "ker": ker_m,
        "ker_stats": ker_st["stats"],
        "c_tail": c_tail,
        "python_tail": py_tail,
        "rust_rb": rs_rb,
    }


def run_suite_par_map(
    ker_bin: Path, par_c_bin: Path, rust_bin: Path, tmp: Path, *, smoke: bool, warmup: int, runs: int
) -> dict[str, Any]:
    n = 64 if smoke else 2048
    iters = 50 if smoke else 25_000

    src = render_ker_template(V10_DIR / "ker_par_map.ker", {"N": n, "ITERS": iters})
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_fast = ex.submit(build_ker_file, ker_bin, src, tmp, "par_map", stats=False)
        f_stat = ex.submit(build_ker_file, ker_bin, src, tmp, "par_map", stats=True)
        b_fast, _ = f_fast.result()
        b_stat, _ = f_stat.result()

    ker_m = measure_runs([str(b_fast)], warmup=warmup, runs=runs)
    ker_st = collect_stats(b_stat)
    ker_scaling: dict[str, Any] = {}
    for th in [1, 2, 4, 8]:
        ker_scaling[str(th)] = measure_runs(
            [str(b_fast)], warmup=warmup, runs=runs, extra_env={"KER_THREADS": str(th)}
        )
    rt_m = measure_runs([str(par_c_bin), str(n), str(iters)], warmup=warmup, runs=runs)
    rs_m = measure_runs([str(rust_bin), "par_map", str(n), str(iters)], warmup=warmup, runs=runs)

    chk = ker_m["cases"]["ker_map_1t"]["fields"]["checksum"]
    assert_eq_chk("par_map ker seq vs par", chk, ker_m["cases"]["ker_par_map_all"]["fields"]["checksum"])
    for th in [1, 2, 4, 8]:
        assert_eq_chk(
            f"par_map ker seq vs ker({th}t)",
            chk,
            ker_scaling[str(th)]["cases"]["ker_par_map_all"]["fields"]["checksum"],
        )
        assert_eq_chk(f"par_map ker vs kerrt({th}t)", chk, rt_m["cases"][f"kerrt_par_map_{th}t"]["fields"]["checksum"])
        assert_eq_chk(f"par_map ker vs rust({th}t)", chk, rs_m["cases"][f"rust_threads_{th}t"]["fields"]["checksum"])

    return {
        "n": n,
        "iters": iters,
        "cpu_count": os.cpu_count() or 1,
        "ker": ker_m,
        "ker_scaling": ker_scaling,
        "ker_stats": ker_st["stats"],
        "kerrt_scaling": rt_m,
        "rust_scaling": rs_m,
    }


def run_suite_tensor_ad(
    ker_bin: Path, tmp: Path, *, smoke: bool, warmup: int, runs: int
) -> dict[str, Any]:
    # v1.0-final (Fable H2): Ker's `now_ms()` ticks in whole milliseconds,
    # so a fast backend batches enough repetitions per dtype to run for
    # ~30-60 ms (NumPy runs the same batches); the slow `reference` backend
    # keeps a few. Each entry: (n, reference reps, fast F64 reps, fast F32 reps).
    mm_configs = [(16, 2, 2, 2)] if smoke else [(512, 3, 60, 200), (1024, 2, 15, 40)]

    def mm_reps(backend: str, cfg: tuple[int, int, int, int]) -> dict[str, int]:
        _, ref, fast64, fast32 = cfg
        return {"f64": ref, "f32": ref} if backend == "reference" else {"f64": fast64, "f32": fast32}
    mlp_cfg = (
        {"batch": 4, "in_d": 8, "hid_d": 8, "out_d": 2, "steps": 3}
        if smoke
        else {"batch": 32, "in_d": 64, "hid_d": 128, "out_d": 16, "steps": 10}
    )

    backends = ["reference", "accelerate"] if _IS_MACOS else ["reference"]
    results: dict[str, Any] = {"backends": backends, "matmul": {}, "mlp_ad": {}}

    # Parallel compile all Tensor packages
    mm_bins: dict[tuple[int, str, bool], Path] = {}
    mlp_bins: dict[tuple[str, bool], Path] = {}

    inv_bo = 1.0 / float(mlp_cfg["batch"] * mlp_cfg["out_d"])
    mlp_src = render_ker_template(
        V10_DIR / "ker_tensor_mlp_ad.ker",
        {
            "BATCH": mlp_cfg["batch"],
            "IN_D": mlp_cfg["in_d"],
            "HID_D": mlp_cfg["hid_d"],
            "OUT_D": mlp_cfg["out_d"],
            "STEPS": mlp_cfg["steps"],
            "INV_BO": repr(inv_bo),
        },
        dims={
            "MLP_W1": f"(Fin[{mlp_cfg['in_d']}], Fin[{mlp_cfg['hid_d']}])",
            "MLP_B1": f"Fin[{mlp_cfg['hid_d']}]",
            "MLP_W2": f"(Fin[{mlp_cfg['hid_d']}], Fin[{mlp_cfg['out_d']}])",
            "MLP_B2": f"Fin[{mlp_cfg['out_d']}]",
            "MLP_X": f"(Fin[{mlp_cfg['batch']}], Fin[{mlp_cfg['in_d']}])",
            "MLP_H": f"(Fin[{mlp_cfg['batch']}], Fin[{mlp_cfg['hid_d']}])",
            "MLP_Y": f"(Fin[{mlp_cfg['batch']}], Fin[{mlp_cfg['out_d']}])",
        },
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {}
        for cfg in mm_configs:
            n = cfg[0]
            for b in backends:
                reps = mm_reps(b, cfg)
                mm_src = render_ker_template(
                    V10_DIR / "ker_tensor_matmul.ker",
                    {"N": n, "REPS": reps["f64"], "REPS32": reps["f32"]},
                    dims={"DIM:N": str(n)},
                )
                futs[("mm", n, b, False)] = ex.submit(
                    build_ker_package, ker_bin, mm_src, tmp, f"mm_{n}", b, stats=False
                )
                futs[("mm", n, b, True)] = ex.submit(
                    build_ker_package, ker_bin, mm_src, tmp, f"mm_{n}", b, stats=True
                )
        for b in backends:
            futs[("mlp", b, False)] = ex.submit(build_ker_package, ker_bin, mlp_src, tmp, "mlp_ad", b, stats=False)
            futs[("mlp", b, True)] = ex.submit(build_ker_package, ker_bin, mlp_src, tmp, "mlp_ad", b, stats=True)

        for n, *_ in mm_configs:
            for b in backends:
                mm_bins[(n, b, False)] = futs[("mm", n, b, False)].result()[0]
                mm_bins[(n, b, True)] = futs[("mm", n, b, True)].result()[0]
        for b in backends:
            mlp_bins[(b, False)] = futs[("mlp", b, False)].result()[0]
            mlp_bins[(b, True)] = futs[("mlp", b, True)].result()[0]

    # 8a. Run matmul benchmarks + verify checksums across reference, accelerate, NumPy
    for cfg in mm_configs:
        n = cfg[0]
        np_reps = mm_reps("numpy", cfg)
        np_m = measure_runs(
            ["python3", str(V10_DIR / "py_baselines.py"), "matmul", str(n), str(np_reps["f64"]), str(np_reps["f32"])],
            warmup=warmup,
            runs=runs,
        )
        entry: dict[str, Any] = {
            "reps": {"numpy": np_reps, **{b: mm_reps(b, cfg) for b in backends}},
            "numpy": np_m,
            "ker": {},
            "ker_stats": {},
        }
        for b in backends:
            km = measure_runs([str(mm_bins[(n, b, False)])], warmup=warmup, runs=runs)
            kst = collect_stats(mm_bins[(n, b, True)])
            entry["ker"][b] = km
            entry["ker_stats"][b] = kst["stats"]
            for dtype, rtol in [("f64", 1e-8), ("f32", 1e-3)]:
                kf = km["cases"][f"matmul_{dtype}"]["fields"]
                nf = np_m["cases"][f"numpy_matmul_{dtype}"]["fields"]
                for metric in ["sum", "trace", "corner"]:
                    # Higham-scaled F32 rounding envelope for signed cancellation:
                    # sum accumulates N^2 elements of N-term dot products; trace N; corner 1.
                    if dtype == "f32":
                        scale = (n * n) if metric == "sum" else (n if metric == "trace" else 1)
                        atol = max(1e-4, 4.0 * scale * n * 1.1920929e-7)
                    else:
                        atol = 1e-9 if metric != "sum" else max(1e-9, 4.0 * n * n * 2.220446e-16)
                    assert_close_float(
                        f"matmul({n},{dtype},{b}).{metric} vs numpy",
                        float(kf[metric]),
                        float(nf[metric]),
                        rtol=rtol,
                        atol=atol,
                    )
        results["matmul"][str(n)] = entry

    # 8b. Run MLP AD benchmarks + verify checksums across reference, accelerate, NumPy, pure Python
    py_mlp = measure_runs(
        [
            "python3",
            str(V10_DIR / "py_baselines.py"),
            "mlp_ad",
            str(mlp_cfg["batch"]),
            str(mlp_cfg["in_d"]),
            str(mlp_cfg["hid_d"]),
            str(mlp_cfg["out_d"]),
            str(mlp_cfg["steps"]),
            "1",
        ],
        warmup=warmup,
        runs=runs,
    )
    mlp_entry: dict[str, Any] = {"config": mlp_cfg, "python": py_mlp, "ker": {}, "ker_stats": {}}
    np_f = py_mlp["cases"]["numpy_mlp_ad"]["fields"]
    for b in backends:
        km = measure_runs([str(mlp_bins[(b, False)])], warmup=warmup, runs=runs)
        kst = collect_stats(mlp_bins[(b, True)])
        mlp_entry["ker"][b] = km
        mlp_entry["ker_stats"][b] = kst["stats"]
        kf = km["cases"]["mlp_ad"]["fields"]
        for metric in ["loss0", "loss_end", "gnorm"]:
            assert_close_float(
                f"mlp_ad({b}).{metric} vs numpy",
                float(kf[metric]),
                float(np_f[metric]),
                rtol=1e-7,
                atol=1e-9,
            )
    if smoke and "purepy_mlp_ad" in py_mlp["cases"]:
        assert_close_float(
            "mlp_ad purepy vs numpy loss_end",
            float(py_mlp["cases"]["purepy_mlp_ad"]["fields"]["loss_end"]),
            float(np_f["loss_end"]),
            rtol=1e-7,
            atol=1e-9,
        )
    results["mlp_ad"] = mlp_entry
    return results


# ---------------------------------------------------------------------------
# Publication-grade Markdown report generator (--out BENCHMARKS.md)

def _fmt_ms(v: float) -> str:
    """A time from a sub-millisecond clock (C, Rust, Python, NumPy)."""
    if v < 0.0005:
        return "<0.001 ms"
    return f"{v:.3f} ms" if v < 10.0 else f"{v:.2f} ms"


def _fmt_ker_ms(v: float) -> str:
    """A Ker time: `now_ms()` ticks in whole milliseconds (v1.0-final, Fable
    H2), so a run within one tick reads 0, shown as "<1 ms", never "0.000 ms"."""
    return "<1 ms" if v <= 0.0 else _fmt_ms(v)


def _fmt_ker_per(total_ms: float, k: int) -> str:
    """A Ker time per unit of `k` units that took `total_ms` in all."""
    return f"<{_fmt_ms(1.0 / k)}" if total_ms <= 0.0 else _fmt_ms(total_ms / k)


def _fmt_gflops(n: int, reps: int, ms: float) -> str:
    if ms <= 0.0:
        return "n/a"
    gflops = (2.0 * (n ** 3) * reps) / (ms * 1e-3) / 1e9
    return f"{gflops:.2f} GF/s"


def _fmt_matmul(n: int, reps: int, total_ms: float) -> str:
    """Per-matmul time and throughput of a batch of `reps` taking `total_ms`."""
    if total_ms <= 0.0:
        # A Ker batch that finished within one tick of its whole-millisecond clock.
        return f"{_fmt_ker_per(total_ms, reps)}/op (>{_fmt_gflops(n, reps, 1.0)}, x{reps})"
    return f"{_fmt_ms(total_ms / reps)}/op ({_fmt_gflops(n, reps, total_ms)}, x{reps})"


def render_markdown_report(report: dict[str, Any]) -> str:
    env = report["env"]
    mode = report["mode"]
    suites = report["suites"]
    lines: list[str] = []

    lines.append("# Ker v1.2 Adversarial Benchmark Report")
    lines.append("")
    lines.append(
        "> Generated by `benches/run_benchmarks.py` "
        f"(mode: **`--{mode}`**, warmup: `{report['warmup']}`, timed rounds: `{report['runs']}`)."
    )
    lines.append(
        "> Every figure reports the median of sequential runs with verified cross-language checksums, "
        "peak RSS, and `--stats` allocation/reuse counters (`live_bytes=0` verified on every Ker binary)."
    )
    lines.append(">")
    lines.append(
        "> Ker times itself with `std::time::now_ms()`, which has 1 ms integer resolution, so Ker figures are "
        "whole milliseconds (`<1 ms` when a run finished within one tick) and fast loops such as `matmul` are "
        "batched over many repetitions to keep the quantization error small."
    )
    lines.append("")
    lines.append("## Hardware & Toolchain")
    lines.append("")
    lines.append("| Property | Value |")
    lines.append("|---|---|")
    lines.append(f"| Timestamp | `{env['timestamp_utc']}` |")
    lines.append(f"| OS / Arch | `{env['os']}` (`{env['machine']}`) |")
    lines.append(f"| CPU | `{env['cpu']}` ({env['cpu_count']} logical cores) |")
    lines.append(f"| RAM | `{env['ram']}` |")
    lines.append(f"| Ker | `{env['ker_version']}` (`ker build --release --opt 2`) |")
    lines.append(f"| C compiler | `{env['cc']}` (`cc -std=c11 -O2`) |")
    lines.append(f"| Rust compiler | `{env['rustc']}` (`rustc -O`) |")
    lines.append(f"| Python / NumPy | `{env['python3']}`, NumPy `{env['numpy']}` |")
    lines.append("")
    lines.append("### Exact Reproduction Command")
    lines.append("")
    lines.append("```sh")
    lines.append("cargo build --release --bin ker")
    lines.append(f"python3 benches/run_benchmarks.py --{mode} --out BENCHMARKS.md")
    lines.append("```")
    lines.append("")

    # 1. Array::sort
    if "array_sort" in suites:
        lines.append("## 1. `Array::sort` (Stable Numeric Sort — Unique vs. Aliased Worst-Case)")
        lines.append("")
        for n_str, data in suites["array_sort"]["sizes"].items():
            lines.append(f"### N = {int(n_str):,}")
            lines.append("")
            lines.append("| Distribution | Ker Unique | Ker Aliased (COW) | C `qsort` | C Stable Merge | Rust `slice::sort` | Python `sorted` |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for dist in ["random", "sorted", "reverse", "duplicates"]:
                ku = _fmt_ker_ms(data["ker"]["cases"][f"array_sort_unique_{dist}"]["median_ms"])
                ka = (
                    _fmt_ker_ms(data["ker"]["cases"][f"array_sort_aliased_{dist}"]["median_ms"])
                    if f"array_sort_aliased_{dist}" in data["ker"]["cases"]
                    else "—"
                )
                cq = _fmt_ms(data["c"]["cases"][f"c_qsort_{dist}"]["median_ms"])
                cm = _fmt_ms(data["c"]["cases"][f"c_mergesort_{dist}"]["median_ms"])
                rs = _fmt_ms(data["rust"]["cases"][f"rust_slice_sort_{dist}"]["median_ms"])
                py = _fmt_ms(data["python"]["cases"][f"py_sorted_{dist}"]["median_ms"])
                lines.append(f"| {dist} | {ku} | {ka} | {cq} | {cm} | {rs} | {py} |")
            lines.append("")
            lines.append(
                f"*Peak RSS (N={int(n_str):,}): Ker `{data['ker']['peak_rss_mib']} MiB`, "
                f"C `{data['c']['peak_rss_mib']} MiB`, Rust `{data['rust']['peak_rss_mib']} MiB`, "
                f"Python `{data['python']['peak_rss_mib']} MiB`.*"
            )
            lines.append("")
        lines.append(
            "**Honest note:** Rust's `slice::sort` (driftsort) and C `qsort` mutate raw buffers directly "
            "without reference-count checks or copy-on-write fallback; Ker's `Array::sort` gives persistent "
            "value semantics, sorting in place when unique (`rc == 1`) and transparently copying when aliased."
        )
        lines.append("")

    # 2. List::sort
    if "list_sort" in suites:
        d = suites["list_sort"]
        lines.append(f"## 2. `List::sort` (N = {d['n']:,} — Unique vs. Aliased)")
        lines.append("")
        lines.append("| Distribution | Ker Unique | Ker Aliased | C Natural Merge (In-Place) | C Natural Merge (Copy) | Rust `Vec::sort` | Python `sorted` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for dist in ["random", "sorted", "reverse"]:
            ku = _fmt_ker_ms(d["ker"]["cases"][f"list_sort_unique_{dist}"]["median_ms"])
            ka = (
                _fmt_ker_ms(d["ker"]["cases"][f"list_sort_aliased_{dist}"]["median_ms"])
                if f"list_sort_aliased_{dist}" in d["ker"]["cases"]
                else "—"
            )
            ci = _fmt_ms(d["c"]["cases"][f"c_list_inplace_{dist}"]["median_ms"])
            cc = (
                _fmt_ms(d["c"]["cases"]["c_list_copy_random"]["median_ms"])
                if dist == "random"
                else "—"
            )
            rs = _fmt_ms(d["rust"]["cases"][f"rust_slice_sort_{dist}"]["median_ms"])
            py = _fmt_ms(d["python"]["cases"][f"py_sorted_{dist}"]["median_ms"])
            lines.append(f"| {dist} | {ku} | {ka} | {ci} | {cc} | {rs} | {py} |")
        st_u = d["ker_stats"].get("list_sort_unique_random", {})
        lines.append("")
        lines.append(
            f"*Ker `--stats` (`list_sort_unique_random`): `allocs={st_u.get('allocs', 'n/a')}`, "
            f"`adt_allocs={st_u.get('adt_allocs', 'n/a')}`, `adt_reuses={st_u.get('adt_reuses', 'n/a')}`.*"
        )
        lines.append(
            "**FBIP note:** Ker's `list::sort` dispatches directly to `kt_v6_list_sort` (stable bottom-up natural "
            "merge sort), relinking uniquely owned cons cells in place with `adt_allocs=0` and transparently copying "
            "from the first shared cell onward when aliased."
        )
        lines.append("")

    # 3. Dict
    if "dict" in suites:
        lines.append("## 3. `Dict[Int, Int]` & `Dict[String, Int]` (Wide-Paged COW SipHash)")
        lines.append("")
        for n_str, d in suites["dict"]["sizes"].items():
            ops = d["ops"]
            lines.append(f"### N = {int(n_str):,} (overwrite ops = {ops:,})")
            lines.append("")
            lines.append("| Workload | Ker `Dict` | Rust `HashMap` | Python `dict` | Notes / `--stats` |")
            lines.append("|---|---:|---:|---:|---|")
            u_int_st = d["ker_stats"].get("dict_int_unique_overwrite", {})
            u_str_st = d["ker_stats"].get("dict_str_unique_overwrite", {})
            rows = [
                (
                    "Int insert (random)",
                    _fmt_ker_ms(d["ker"]["cases"]["dict_int_insert_random"]["median_ms"]),
                    _fmt_ms(d["rust"]["cases"]["rust_hashmap_int_insert_random"]["median_ms"]),
                    _fmt_ms(d["python"]["cases"]["py_dict_int_insert_random"]["median_ms"]),
                    "Insertion-ordered + SipHash-1-3",
                ),
                (
                    "Int lookup (random)",
                    _fmt_ker_ms(d["ker"]["cases"]["dict_int_lookup_random"]["median_ms"]),
                    _fmt_ms(d["rust"]["cases"]["rust_hashmap_int_lookup_random"]["median_ms"]),
                    _fmt_ms(d["python"]["cases"]["py_dict_int_lookup_random"]["median_ms"]),
                    "",
                ),
                (
                    "Int insert (adversarial `i << 32`)",
                    _fmt_ker_ms(d["ker"]["cases"]["dict_int_insert_adversarial"]["median_ms"]),
                    _fmt_ms(d["rust"]["cases"]["rust_hashmap_int_insert_adversarial"]["median_ms"]),
                    _fmt_ms(d["python"]["cases"]["py_dict_int_insert_adversarial"]["median_ms"]),
                    "Identical low 32 bits; SipHash resilience",
                ),
                (
                    "Int lookup (adversarial `i << 32`)",
                    _fmt_ker_ms(d["ker"]["cases"]["dict_int_lookup_adversarial"]["median_ms"]),
                    _fmt_ms(d["rust"]["cases"]["rust_hashmap_int_lookup_adversarial"]["median_ms"]),
                    _fmt_ms(d["python"]["cases"]["py_dict_int_lookup_adversarial"]["median_ms"]),
                    "",
                ),
                (
                    "Int unique overwrite",
                    _fmt_ker_ms(d["ker"]["cases"]["dict_int_unique_overwrite"]["median_ms"]),
                    _fmt_ms(d["rust"]["cases"]["rust_hashmap_int_overwrite"]["median_ms"]),
                    _fmt_ms(d["python"]["cases"]["py_dict_int_overwrite"]["median_ms"]),
                    f"`allocs={u_int_st.get('allocs', 'n/a')}` across {ops:,} overwrites (in-place COW)",
                ),
                (
                    "Int shared COW overwrite",
                    f"{_fmt_ker_ms(d['ker']['cases']['dict_int_shared_overwrite']['median_ms'])} ({d['ker_shared_int_us_per_op']:.2f} us/op)",
                    "n/a (mutable; full clone O(N))",
                    "n/a (mutable; full copy O(N))",
                    "Persistent snapshot preserved (`PLAN_V1` <= 5 us/op)",
                ),
                (
                    "String insert",
                    _fmt_ker_ms(d["ker"]["cases"]["dict_str_insert"]["median_ms"]),
                    _fmt_ms(d["rust"]["cases"]["rust_hashmap_str_insert"]["median_ms"]),
                    _fmt_ms(d["python"]["cases"]["py_dict_str_insert"]["median_ms"]),
                    "",
                ),
                (
                    "String lookup",
                    _fmt_ker_ms(d["ker"]["cases"]["dict_str_lookup"]["median_ms"]),
                    _fmt_ms(d["rust"]["cases"]["rust_hashmap_str_lookup"]["median_ms"]),
                    _fmt_ms(d["python"]["cases"]["py_dict_str_lookup"]["median_ms"]),
                    "",
                ),
                (
                    "String unique overwrite",
                    _fmt_ker_ms(d["ker"]["cases"]["dict_str_unique_overwrite"]["median_ms"]),
                    _fmt_ms(d["rust"]["cases"]["rust_hashmap_str_overwrite"]["median_ms"]),
                    _fmt_ms(d["python"]["cases"]["py_dict_str_overwrite"]["median_ms"]),
                    f"`allocs={u_str_st.get('allocs', 'n/a')}` across {ops:,} overwrites",
                ),
                (
                    "String shared COW overwrite",
                    f"{_fmt_ker_ms(d['ker']['cases']['dict_str_shared_overwrite']['median_ms'])} ({d['ker_shared_str_us_per_op']:.2f} us/op)",
                    "n/a (mutable)",
                    "n/a (mutable)",
                    "Persistent snapshot preserved",
                ),
            ]
            for r in rows:
                lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |")
            lines.append("")
        lines.append(
            "**Honest note:** Rust `HashMap` is an unordered mutable flat SwissTable and typically leads on "
            "raw mutable insert/lookup throughput; Ker's `Dict` maintains Python insertion order AND O(1) "
            "persistent snapshots via wide-paged COW."
        )
        lines.append("")

    # 4. SortedDict
    if "sorted_dict" in suites:
        lines.append("## 4. `SortedDict[Int, Int]` & `SortedDict[String, Int]` (Prefix-Head Wide B+ Tree)")
        lines.append("")
        for n_str, d in suites["sorted_dict"]["sizes"].items():
            ops = d["ops"]
            lines.append(f"### N = {int(n_str):,} (shared snapshot ops = {ops:,})")
            lines.append("")
            lines.append("| Workload | Ker `SortedDict` | Rust `BTreeMap` | Notes |")
            lines.append("|---|---:|---:|---|")
            for kind, label in [("int", "Int"), ("str", "String")]:
                for op in ["insert", "lookup", "iterate"]:
                    km = _fmt_ker_ms(d["ker"]["cases"][f"sdict_{kind}_{op}"]["median_ms"])
                    rm = _fmt_ms(d["rust"]["cases"][f"rust_btreemap_{kind}_{op}"]["median_ms"])
                    lines.append(f"| {label} {op} | {km} | {rm} | |")
                us = d["ker_shared_int_us_per_op"] if kind == "int" else d["ker_shared_str_us_per_op"]
                sm = _fmt_ker_ms(d["ker"]["cases"][f"sdict_{kind}_shared_overwrite"]["median_ms"])
                lines.append(f"| {label} shared snapshot overwrite | {sm} ({us:.2f} us/op) | n/a (mutable; clone O(N)) | O(log N) COW path copy |")
            lines.append("")

    # 5. Regex
    if "regex" in suites:
        d = suites["regex"]
        lines.append("## 5. `std::regex` (Pure-Ker Thompson NFA / PikeVM vs. Python `re`)")
        lines.append("")
        lines.append("| Workload | Ker `std::regex` | Python `re` | Notes |")
        lines.append("|---|---:|---:|---|")
        lines.append(
            f"| Normal email scan ({d['lines']:,} lines) | "
            f"{_fmt_ker_ms(d['ker']['cases']['regex_normal']['median_ms'])} | "
            f"{_fmt_ms(d['python_normal']['cases']['py_regex_normal']['median_ms'])} | "
            "C-implemented Python `re` is faster on simple non-backtracking scans |"
        )
        lines.append(
            f"| ReDoS `(a+)+b` on `a^{d['redos_small']:,}c` | "
            f"{_fmt_ker_ms(d['ker']['cases']['regex_redos_small']['median_ms'])} | "
            + (
                f"TIMEOUT (>{d['python_redos'][str(d['redos_small'])]['timeout_ms']} ms)"
                if str(d["redos_small"]) in d["python_redos"] and d["python_redos"][str(d["redos_small"])]["timed_out"]
                else (
                    _fmt_ms(d["python_redos"][str(d["redos_small"])]["elapsed_ms"])
                    if str(d["redos_small"]) in d["python_redos"]
                    else "exponential blowup"
                )
            )
            + " | Linear-time NFA vs backtracking |"
        )
        lines.append(
            f"| ReDoS `(a+)+b` on `a^{d['redos_big']:,}c` | "
            f"{_fmt_ker_ms(d['ker']['cases']['regex_redos_big']['median_ms'])} | "
            + (
                f"TIMEOUT (>{d['python_redos'][str(d['redos_big'])]['timeout_ms']} ms)"
                if str(d["redos_big"]) in d["python_redos"] and d["python_redos"][str(d["redos_big"])]["timed_out"]
                else "exponential blowup"
            )
            + " | Linear scaling; immune to ReDoS |"
        )
        for k_str, pinfo in d["python_redos"].items():
            if k_str not in (str(d["redos_small"]), str(d["redos_big"])):
                val = f"TIMEOUT (>{pinfo['timeout_ms']} ms)" if pinfo["timed_out"] else _fmt_ms(pinfo["elapsed_ms"])
                lines.append(f"| Python `re` reference `(a+)+b` on `a^{int(k_str):,}c` | — | {val} | Shows exponential onset |")
        lines.append("")

    # 6. Effects & FBIP
    if "effects_fbip" in suites:
        d = suites["effects_fbip"]
        p = d["params"]
        st = d["ker_stats"]
        lines.append("## 6. Algebraic Effects & Perceus FBIP")
        lines.append("")
        lines.append("| Workload | Ker Native | Baseline | `--stats` Evidence |")
        lines.append("|---|---:|---:|---|")
        tail_st = st.get("tail_state", {})
        lines.append(
            f"| `Tail` state loop ({p['TAIL_N']:,} steps) | "
            f"{_fmt_ker_ms(d['ker']['cases']['tail_state']['median_ms'])} | "
            f"C: {_fmt_ms(d['c_tail']['cases']['c_tail_state']['median_ms'])}, "
            f"Py: {_fmt_ms(d['python_tail']['cases']['py_tail_state']['median_ms'])} | "
            f"`continuation_allocs={tail_st.get('continuation_allocs', 'n/a')}` |"
        )
        for cname, label, key in [
            ("once_d1", "`Once` (`ctl`) depth 1", "ONCE_D1"),
            ("once_d32", "`Once` (`ctl`) depth 32", "ONCE_D32"),
            ("many_d1", "`Many` (`multi`) depth 1", "MANY_D1"),
            ("many_d32", "`Many` (`multi`) depth 32", "MANY_D32"),
        ]:
            ms = d["ker"]["cases"][cname]["median_ms"]
            ops = p[key]
            ns_op = (ms * 1e6) / ops if ops else 0.0
            cs = st.get(cname, {})
            lines.append(
                f"| {label} ({ops:,} ops) | {_fmt_ker_ms(ms)} ({ns_op:.1f} ns/op) | — | "
                f"`continuation_allocs={cs.get('continuation_allocs', 'n/a')}` |"
            )
        revu = st.get("fbip_rev_unique", {})
        reva = st.get("fbip_rev_aliased", {})
        lines.append(
            f"| `@fbip(0)` List reverse unique ({p['REV_N']:,} cells) | "
            f"{_fmt_ker_ms(d['ker']['cases']['fbip_rev_unique']['median_ms'])} | — | "
            f"`adt_allocs={revu.get('adt_allocs', 'n/a')}`, `adt_reuses={revu.get('adt_reuses', 'n/a')}` |"
        )
        lines.append(
            f"| List reverse aliased worst-case ({p['REV_N']:,} cells) | "
            f"{_fmt_ker_ms(d['ker']['cases']['fbip_rev_aliased']['median_ms'])} | — | "
            f"`adt_allocs={reva.get('adt_allocs', 'n/a')}`, `adt_reuses={reva.get('adt_reuses', 'n/a')}` |"
        )
        rbu = st.get("rb_unique", {})
        rba = st.get("rb_aliased", {})
        lines.append(
            f"| Red-Black Tree FBIP unique ({p['RB_N']:,} inserts) | "
            f"{_fmt_ker_ms(d['ker']['cases']['rb_unique']['median_ms'])} | "
            f"Rust `BTreeSet`: {_fmt_ms(d['rust_rb']['cases']['rust_btreeset']['median_ms'])} | "
            f"`adt_reuses={rbu.get('adt_reuses', 'n/a')}`, `adt_allocs={rbu.get('adt_allocs', 'n/a')}` |"
        )
        lines.append(
            f"| Red-Black Tree FBIP aliased ({p['RB_N']:,} inserts, all snapshots kept) | "
            f"{_fmt_ker_ms(d['ker']['cases']['rb_aliased']['median_ms'])} | — | "
            f"`adt_reuses={rba.get('adt_reuses', 'n/a')}`, `adt_allocs={rba.get('adt_allocs', 'n/a')}` |"
        )
        for cname, key in [("revad_effects_small", "REVAD_N1"), ("revad_effects_large", "REVAD_N2")]:
            rs = st.get(cname, {})
            lines.append(
                f"| Effect-based Reverse AD tape ({p[key]:,} ops) | "
                f"{_fmt_ker_ms(d['ker']['cases'][cname]['median_ms'])} | constant stack | "
                f"`allocs={rs.get('allocs', 'n/a')}`, `live_bytes=0` at exit |"
            )
        lines.append("")

    # 7. par_map scaling
    if "par_map" in suites:
        d = suites["par_map"]
        lines.append(f"## 7. Multi-Core `par_map` Scaling (N = {d['n']:,} items x {d['iters']:,} iters)")
        lines.append("")
        lines.append("| Threads | Ker `par_map` (`KER_THREADS`) | Ker Speedup | `libkerrt` `kt_par_map` | Runtime Speedup | Rust `std::thread::scope` | Rust Speedup |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        k_1t = d["ker_scaling"]["1"]["cases"]["ker_par_map_all"]["median_ms"]
        rt_1t = d["kerrt_scaling"]["cases"]["kerrt_par_map_1t"]["median_ms"]
        rs_1t = d["rust_scaling"]["cases"]["rust_threads_1t"]["median_ms"]
        for th in [1, 2, 4, 8]:
            k_ms = d["ker_scaling"][str(th)]["cases"]["ker_par_map_all"]["median_ms"]
            rt_ms = d["kerrt_scaling"]["cases"][f"kerrt_par_map_{th}t"]["median_ms"]
            rs_ms = d["rust_scaling"]["cases"][f"rust_threads_{th}t"]["median_ms"]
            k_sp = f"{k_1t / k_ms:.2f}x" if k_ms > 0 else "n/a"
            rt_sp = f"{rt_1t / rt_ms:.2f}x" if rt_ms > 0 else "n/a"
            rs_sp = f"{rs_1t / rs_ms:.2f}x" if rs_ms > 0 else "n/a"
            lines.append(f"| {th} | {_fmt_ker_ms(k_ms)} | {k_sp} | {_fmt_ms(rt_ms)} | {rt_sp} | {_fmt_ms(rs_ms)} | {rs_sp} |")
        lines.append("")
        k_seq = d["ker"]["cases"]["ker_map_1t"]["median_ms"]
        k_par = d["ker"]["cases"]["ker_par_map_all"]["median_ms"]
        k_sp = f"{k_seq / k_par:.2f}x" if k_par > 0 else "n/a"
        lines.append(
            f"**End-to-end Ker binary (`map` vs `par_map` on {d['cpu_count']} online cores):** "
            f"`map` = {_fmt_ker_ms(k_seq)}, `par_map` = {_fmt_ker_ms(k_par)} ({k_sp} speedup)."
        )
        lines.append("")

    # 8. CPU Tensor matmul & Reverse AD MLP
    if "tensor_ad" in suites:
        d = suites["tensor_ad"]
        backends = d["backends"]
        lines.append("## 8. CPU `Tensor` `matmul` & Compile-Time Reverse AD")
        lines.append("")
        lines.append("### 8a. Matrix Multiplication (`A @ B`)")
        lines.append("")
        lines.append(
            "Each cell is one batch of `xN` products timed together, divided by `N`: time per product and "
            "throughput. The `reference` backend runs a few products; `accelerate` and NumPy run batches long "
            "enough (about 30-60 ms) for Ker's 1 ms clock."
        )
        lines.append("")
        header_cols = ["Size / Dtype", "Ker `reference`"]
        if "accelerate" in backends:
            header_cols.append("Ker `accelerate`")
        header_cols.append("NumPy")
        lines.append("| " + " | ".join(header_cols) + " |")
        lines.append("|" + "|".join(["---"] + ["---:"] * (len(header_cols) - 1)) + "|")
        for n_str, mdata in d["matmul"].items():
            n = int(n_str)
            reps = mdata["reps"]
            for dtype in ["f64", "f32"]:
                ref_ms = mdata["ker"]["reference"]["cases"][f"matmul_{dtype}"]["median_ms"]
                np_ms = mdata["numpy"]["cases"][f"numpy_matmul_{dtype}"]["median_ms"]
                row = [
                    f"{n}x{n} {dtype.upper()}",
                    _fmt_matmul(n, reps["reference"][dtype], ref_ms),
                ]
                if "accelerate" in backends:
                    acc_ms = mdata["ker"]["accelerate"]["cases"][f"matmul_{dtype}"]["median_ms"]
                    row.append(_fmt_matmul(n, reps["accelerate"][dtype], acc_ms))
                row.append(_fmt_matmul(n, reps["numpy"][dtype], np_ms))
                lines.append("| " + " | ".join(row) + " |")
        lines.append("")

        mlp = d["mlp_ad"]
        cfg = mlp["config"]
        lines.append(
            f"### 8b. Compile-Time Reverse AD MLP Training Step "
            f"(batch={cfg['batch']}, {cfg['in_d']}->{cfg['hid_d']}->{cfg['out_d']}, {cfg['steps']} SGD steps)"
        )
        lines.append("")
        lines.append("| Engine | Total Time | Time / Step | Peak RSS |")
        lines.append("|---|---:|---:|---:|")
        for b in backends:
            ms = mlp["ker"][b]["cases"]["mlp_ad"]["median_ms"]
            rss = mlp["ker"][b]["peak_rss_mib"]
            lines.append(f"| Ker `ad::value_and_grad` (`{b}`) | {_fmt_ker_ms(ms)} | {_fmt_ker_per(ms, cfg['steps'])} | {rss} MiB |")
        np_ms = mlp["python"]["cases"]["numpy_mlp_ad"]["median_ms"]
        lines.append(
            f"| NumPy hand-written backprop | {_fmt_ms(np_ms)} | {_fmt_ms(np_ms / cfg['steps'])} | "
            f"{mlp['python']['peak_rss_mib']} MiB |"
        )
        if "purepy_mlp_ad" in mlp["python"]["cases"]:
            py_f = mlp["python"]["cases"]["purepy_mlp_ad"]
            py_steps = int(py_f["fields"]["steps"])
            py_ms = py_f["median_ms"]
            lines.append(f"| Pure Python loops ({py_steps} steps) | {_fmt_ms(py_ms)} | {_fmt_ms(py_ms / py_steps)} | — |")
        lines.append("")
        lines.append(
            "**Honest note:** NumPy delegates directly to Apple Accelerate / OpenBLAS for GEMM and avoids "
            "per-tensor reference-counting wrapper overhead on small intermediate buffers; Ker's `accelerate` "
            "backend reaches BLAS parity on large matmuls while giving static typed shapes and compile-time AD."
        )
        lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main entrypoint

def main() -> None:
    parser = argparse.ArgumentParser(description="Ker v1.0 reproducible adversarial benchmark harness")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--smoke", action="store_true", help="Fast CI verification mode (<15s, tiny sizes)")
    mode_group.add_argument("--full", action="store_true", help="Full publication benchmark mode")
    parser.add_argument("--ker", type=Path, help="Path to ker binary")
    parser.add_argument("--out", type=Path, help="Write publication-grade Markdown report to PATH")
    parser.add_argument("--json", type=Path, help="Write full raw JSON results to PATH")
    parser.add_argument("--only", type=str, help=f"Comma-separated subset of suites: {','.join(ALL_SUITES)}")
    parser.add_argument("--runs", type=int, help="Override timed runs per benchmark")
    parser.add_argument("--warmup", type=int, help="Override warmup runs per benchmark")
    args = parser.parse_args()

    smoke = not args.full
    mode = "smoke" if smoke else "full"
    runs = args.runs if args.runs is not None else (1 if smoke else 5)
    warmup = args.warmup if args.warmup is not None else (0 if smoke else 1)

    if args.only:
        selected = [s.strip() for s in args.only.split(",") if s.strip()]
        bad = [s for s in selected if s not in ALL_SUITES]
        if bad:
            print(f"Error: unknown suite(s): {bad}. Valid: {ALL_SUITES}", file=sys.stderr)
            sys.exit(2)
    else:
        selected = list(ALL_SUITES)

    if args.ker is not None:
        ker_bin = args.ker.resolve()
        if not ker_bin.is_file():
            print(f"Error: --ker {args.ker} is not a file.", file=sys.stderr)
            sys.exit(2)
    else:
        ker_bin = ROOT / "target" / "release" / "ker"
        if not ker_bin.exists():
            ker_bin = ROOT / "target" / "debug" / "ker"
        if not ker_bin.exists():
            print("Error: build `ker` first (`cargo build --release --bin ker`), or pass --ker PATH.", file=sys.stderr)
            sys.exit(2)

    t_start = time.perf_counter()
    env_info = collect_env(ker_bin)

    with tempfile.TemporaryDirectory(prefix="ker-v10-bench-") as tmpdir:
        tmp = Path(tmpdir)

        # Pre-warm Ker runtimes + compile shared C & Rust baselines in parallel
        c_bin = tmp / "c_baselines"
        par_c_bin = tmp / "par_map_threads"
        rust_bin = tmp / "rust_baselines"

        need_c = any(s in selected for s in ["array_sort", "list_sort", "effects_fbip"])
        need_par_c = "par_map" in selected
        need_rust = any(s in selected for s in ["array_sort", "list_sort", "dict", "sorted_dict", "effects_fbip", "par_map"])

        tiny = 'fn main() ! Console {\n  println("warm")\n}\n'
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            prep_futs = []
            if smoke:
                # Stats changes the generated program, not the runtime cache key.
                # Warm each backend once alongside the independent baselines.
                prep_futs.append(ex.submit(build_ker_file, ker_bin, tiny, tmp, "prewarm_ref", stats=False))
                if _IS_MACOS:
                    prep_futs.append(ex.submit(build_ker_package, ker_bin, tiny, tmp, "prewarm_acc", "accelerate", stats=False))
            else:
                # Preserve the full benchmark's original preparation order.
                build_ker_file(ker_bin, tiny, tmp, "prewarm_ref", stats=False)
                build_ker_file(ker_bin, tiny, tmp, "prewarm_ref_st", stats=True)
                if _IS_MACOS:
                    build_ker_package(ker_bin, tiny, tmp, "prewarm_acc", "accelerate", stats=False)

            if need_c:
                prep_futs.append(
                    ex.submit(
                        run_watched,
                        ["cc", "-std=c11", "-O2", str(V10_DIR / "c_baselines.c"), "-o", str(c_bin)],
                    )
                )
            if need_par_c:
                prep_futs.append(
                    ex.submit(
                        run_watched,
                        [
                            "cc",
                            "-std=c11",
                            "-O2",
                            "-pthread",
                            f"-I{RUNTIME_DIR}",
                            str(V10_DIR / "par_map_threads.c"),
                            str(RUNTIME_DIR / "rt_async.c"),
                            str(RUNTIME_DIR / "rt_rcu.c"),
                            str(RUNTIME_DIR / "rt_net.c"),
                            str(RUNTIME_DIR / "rt_collections.c"),
                            str(RUNTIME_DIR / "rt_tensor.c"),
                            str(RUNTIME_DIR / "runtime_v2.c"),
                            "-lm",
                            "-o",
                            str(par_c_bin),
                        ],
                    )
                )
            if need_rust:
                prep_futs.append(
                    ex.submit(
                        run_watched,
                        ["rustc", "-O", str(V10_DIR / "rust_baselines.rs"), "-o", str(rust_bin)],
                    )
                )
            for f in prep_futs:
                f.result()

        suite_results: dict[str, Any] = {}
        for name in selected:
            ts = time.perf_counter()
            if name == "array_sort":
                suite_results[name] = run_suite_array_sort(ker_bin, c_bin, rust_bin, tmp, smoke=smoke, warmup=warmup, runs=runs)
            elif name == "list_sort":
                suite_results[name] = run_suite_list_sort(ker_bin, c_bin, rust_bin, tmp, smoke=smoke, warmup=warmup, runs=runs)
            elif name == "dict":
                suite_results[name] = run_suite_dict(ker_bin, rust_bin, tmp, smoke=smoke, warmup=warmup, runs=runs)
            elif name == "sorted_dict":
                suite_results[name] = run_suite_sorted_dict(ker_bin, rust_bin, tmp, smoke=smoke, warmup=warmup, runs=runs)
            elif name == "regex":
                suite_results[name] = run_suite_regex(ker_bin, tmp, smoke=smoke, warmup=warmup, runs=runs)
            elif name == "effects_fbip":
                suite_results[name] = run_suite_effects_fbip(ker_bin, c_bin, rust_bin, tmp, smoke=smoke, warmup=warmup, runs=runs)
            elif name == "par_map":
                suite_results[name] = run_suite_par_map(ker_bin, par_c_bin, rust_bin, tmp, smoke=smoke, warmup=warmup, runs=runs)
            elif name == "tensor_ad":
                suite_results[name] = run_suite_tensor_ad(ker_bin, tmp, smoke=smoke, warmup=warmup, runs=runs)
            dt = time.perf_counter() - ts
            print(f"[bench:{mode}] {name}: PASS ({dt:.2f}s)", file=sys.stderr, flush=True)

    total_s = round(time.perf_counter() - t_start, 2)
    report = {
        "mode": mode,
        "warmup": warmup,
        "runs": runs,
        "elapsed_s": total_s,
        "suites_passed": len(suite_results),
        "env": env_info,
        "suites": suite_results,
    }

    if args.out is not None:
        md = render_markdown_report(report)
        args.out.write_text(md, encoding="utf-8")
        print(f"[bench:{mode}] wrote Markdown report to {args.out}", file=sys.stderr)

    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[bench:{mode}] wrote JSON report to {args.json}", file=sys.stderr)

    summary = {
        "ok": True,
        "mode": mode,
        "suites_passed": list(suite_results.keys()),
        "elapsed_s": total_s,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
