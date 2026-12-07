#!/usr/bin/env python3
"""Honest Python 3 reference baseline for Ker FBIP benchmark comparisons.

Measures BOTH:
  1. Immutable linked-cons reversal (2-tuples `(head, tail)` — structurally identical to functional `Cons`)
  2. Idiomatic Python list reversal (`xs[::-1]`, C-backed array copy)
"""

import json
import statistics
import sys
import time


def build_cons_list(n: int):
    acc = None
    for i in range(n, 0, -1):
        acc = (i, acc)
    return acc


def reverse_cons(xs):
    acc = None
    while xs is not None:
        h, xs = xs
        acc = (h, acc)
    return acc


def checksum_cons(xs) -> int:
    s = 0
    idx = 1
    while xs is not None:
        h, xs = xs
        s += h * (idx & 7)
        idx += 1
    return s


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    warmups = 3

    xs = build_cons_list(n)
    for _ in range(warmups):
        xs = reverse_cons(xs)
        xs = reverse_cons(xs)

    cons_ns = []
    check_cons = 0
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        xs = reverse_cons(xs)
        t1 = time.perf_counter_ns()
        cons_ns.append(t1 - t0)
        check_cons ^= checksum_cons(xs)

    arr = list(range(1, n + 1))
    for _ in range(warmups):
        arr = arr[::-1]
        arr = arr[::-1]

    slice_ns = []
    check_slice = 0
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        arr = arr[::-1]
        t1 = time.perf_counter_ns()
        slice_ns.append(t1 - t0)
        check_slice ^= sum(v * ((i + 1) & 7) for i, v in enumerate(arr))

    print(
        json.dumps(
            {
                "python": sys.version.split()[0],
                "n": n,
                "reps": reps,
                "py_cons_median_us": round(statistics.median(cons_ns) / 1000.0, 3),
                "py_slice_median_us": round(statistics.median(slice_ns) / 1000.0, 3),
                "check_cons": check_cons,
                "check_slice": check_slice,
                "final_cons": checksum_cons(xs),
                "final_slice": sum(v * ((i + 1) & 7) for i, v in enumerate(arr)),
            }
        )
    )


if __name__ == "__main__":
    main()
