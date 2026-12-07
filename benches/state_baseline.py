#!/usr/bin/env python3
"""Honest Python 3 baseline for stateful accumulation loop."""

import json
import statistics
import sys
import time


def run_loop(n: int) -> int:
    acc = 0
    for i in range(1, n + 1):
        acc += (i * 3 + 1) ^ (acc & 1023)
    return acc


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    warmups = 2

    for _ in range(warmups):
        run_loop(n)

    times = []
    res = 0
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        res = run_loop(n)
        t1 = time.perf_counter_ns()
        times.append(t1 - t0)

    print(
        json.dumps(
            {
                "python": sys.version.split()[0],
                "n": n,
                "reps": reps,
                "py_state_median_us": round(statistics.median(times) / 1000.0, 3),
                "result": res,
            }
        )
    )


if __name__ == "__main__":
    main()
