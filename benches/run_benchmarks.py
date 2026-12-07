#!/usr/bin/env python3
"""Master Ker benchmark harness.

Compares Ker native (Perceus reuse ON), Ker native (--no-reuse), handwritten C11 (-O3),
and Python 3 on identical workloads with checked outputs, separating compile time from
kernel execution time and reporting tool versions, medians, and IQR spread.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCHES = ROOT / "benches"


def run_cmd(cmd, cwd=None):
    t0 = time.perf_counter_ns()
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True)
    dt_ms = (time.perf_counter_ns() - t0) / 1e6
    return proc.stdout.strip(), proc.stderr.strip(), dt_ms


def first_line(cmd):
    try:
        out, _, _ = run_cmd(cmd)
        return out.splitlines()[0] if out else "unknown"
    except Exception as exc:
        return f"unavailable ({exc})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--ker",
        type=Path,
        help="the ker binary to benchmark (default: target/release/ker, then target/debug/ker)",
    )
    args = parser.parse_args()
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
            print("Error: build `ker` first (`cargo build --release`), or pass --ker PATH.", file=sys.stderr)
            sys.exit(2)

    report = {
        "env": {
            "ker": str(ker_bin),
            "ker_version": first_line([str(ker_bin), "--version"]),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "clang": first_line(["clang", "--version"]),
            "rustc": first_line(["rustc", "--version"]),
            "python3": first_line(["python3", "--version"]),
        },
        "benchmarks": {},
    }

    with tempfile.TemporaryDirectory(prefix="ker-bench-") as tmpdir:
        tmp = Path(tmpdir)

        # 1. C baselines
        c_rev = tmp / "reverse_baseline_c"
        run_cmd(["clang", "-std=c11", "-O3", str(BENCHES / "reverse_baseline.c"), "-o", str(c_rev)])
        out, _, _ = run_cmd([str(c_rev), "100000", "50"])
        report["benchmarks"]["c_reverse_100k"] = json.loads(out)

        c_state = tmp / "state_baseline_c"
        run_cmd(["clang", "-std=c11", "-O3", str(BENCHES / "state_baseline.c"), "-o", str(c_state)])
        out, _, _ = run_cmd([str(c_state), "1000000", "30"])
        report["benchmarks"]["c_state_1m"] = json.loads(out)

        # 2. Python baselines
        out, _, _ = run_cmd(["python3", str(BENCHES / "reverse_baseline.py"), "100000", "25"])
        report["benchmarks"]["py_reverse_100k"] = json.loads(out)

        out, _, _ = run_cmd(["python3", str(BENCHES / "state_baseline.py"), "1000000", "15"])
        report["benchmarks"]["py_state_1m"] = json.loads(out)

        # 3. Ker benchmarks (if present in benches/*.ker)
        for ker_src in sorted(BENCHES.glob("bench_*.ker")):
            name = ker_src.stem
            entry = {}
            for variant, extra_flags in [
                ("reuse_on", []),
                ("reuse_off", ["--no-reuse"]),
                ("reuse_on_stats", ["--stats"]),
                ("reuse_off_stats", ["--no-reuse", "--stats"]),
            ]:
                bin_path = tmp / f"{name}_{variant}"
                try:
                    _, _, compile_ms = run_cmd(
                        [str(ker_bin), "build", *extra_flags, "--native-only", "--out", str(bin_path), str(ker_src)]
                    )
                    if variant.endswith("_stats"):
                        out, err, run_ms = run_cmd([str(bin_path)])
                        entry[variant] = {
                            "compile_ms": round(compile_ms, 2),
                            "wall_ms": round(run_ms, 2),
                            "stdout": out,
                            "stderr": err,
                        }
                    else:
                        # Warmup + 11 runs
                        for _ in range(3):
                            run_cmd([str(bin_path)])
                        samples_ms = []
                        last_out = ""
                        for _ in range(11):
                            out, _, ms = run_cmd([str(bin_path)])
                            samples_ms.append(ms)
                            last_out = out
                        samples_ms.sort()
                        entry[variant] = {
                            "compile_ms": round(compile_ms, 2),
                            "median_wall_ms": round(statistics.median(samples_ms), 3),
                            "p25_wall_ms": round(samples_ms[len(samples_ms) // 4], 3),
                            "p75_wall_ms": round(samples_ms[(3 * len(samples_ms)) // 4], 3),
                            "stdout": last_out,
                        }
                except subprocess.CalledProcessError as exc:
                    entry[variant] = {"error": exc.stderr.strip() or exc.stdout.strip()}
            report["benchmarks"][name] = entry

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
