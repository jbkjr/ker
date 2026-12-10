#!/usr/bin/env python3
"""Python 3 & NumPy reference baselines for Ker v1.0 adversarial benchmark harness.

Covers:
  - Suite 1: Array::sort (`sorted`)
  - Suite 2: List::sort (`sorted`)
  - Suite 3: Dict[Int, Int] & Dict[String, Int] (`dict`)
  - Suite 5: std::regex (`re` normal match + pathological ReDoS `(a+)+b`)
  - Suite 6a: Tail state loop
  - Suite 8a: CPU Tensor matmul (NumPy F64 & F32)
  - Suite 8b: Reverse AD 2-layer MLP training step (NumPy analytic backprop + pure Python)
"""

import re
import sys
import time
import numpy as np

MASK64 = 0xFFFFFFFFFFFFFFFF


def to_i64(u: int) -> int:
    u &= MASK64
    return u - (1 << 64) if u >= (1 << 63) else u


def sm_mix(x: int) -> int:
    x &= MASK64
    z1 = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z2 = ((z1 ^ (z1 >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z2 ^ (z2 >> 31)) & MASK64


def gen_array(n: int, dist: int) -> list[int]:
    out = [0] * n
    st = 123456789
    for i in range(n):
        st = (st + 0x9E3779B97F4A7C15) & MASK64
        r = sm_mix(st) >> 1
        if dist == 0:
            out[i] = r
        elif dist == 1:
            out[i] = i
        elif dist == 2:
            out[i] = n - i
        else:
            out[i] = r % 16
    return out


def array_checksum(xs: list[int]) -> tuple[int, bool]:
    acc = 0
    ok = True
    prev = None
    for i, v in enumerate(xs):
        if prev is not None and prev > v:
            ok = False
        prev = v
        acc = (acc + v * ((i & 7) + 1)) & MASK64
    return to_i64(acc), ok


def bench_array_sort(n: int) -> None:
    for dist, name in [(0, "random"), (1, "sorted"), (2, "reverse"), (3, "duplicates")]:
        xs = gen_array(n, dist)
        t0 = time.perf_counter_ns()
        ys = sorted(xs)
        ms = (time.perf_counter_ns() - t0) / 1e6
        chk, ok = array_checksum(ys)
        print(f"BENCH case=py_sorted_{name} n={n} elapsed_ms={ms:.3f} ok={str(ok).lower()} checksum={chk}")


def bench_dict(n: int, ops: int) -> None:
    for adv, tag in [(False, "random"), (True, "adversarial")]:
        ks = []
        st = 987654321
        for i in range(n):
            if adv:
                ks.append(to_i64(((i + 1) << 32) & MASK64))
            else:
                st = (st + 0x9E3779B97F4A7C15) & MASK64
                ks.append(sm_mix(st) >> 1)
        t0 = time.perf_counter_ns()
        d: dict[int, int] = {}
        for i, k in enumerate(ks):
            d[k] = i + 1
        ins_ms = (time.perf_counter_ns() - t0) / 1e6
        print(f"BENCH case=py_dict_int_insert_{tag} n={n} elapsed_ms={ins_ms:.3f} len={len(d)} checksum={len(d)}")

        t1 = time.perf_counter_ns()
        lsum = 0
        for j in range(n):
            idx = (j * 997 + 13) % n
            lsum = (lsum + d.get(ks[idx], 0)) & MASK64
        get_ms = (time.perf_counter_ns() - t1) / 1e6
        print(f"BENCH case=py_dict_int_lookup_{tag} n={n} elapsed_ms={get_ms:.3f} checksum={to_i64(lsum)}")

        if not adv:
            t2 = time.perf_counter_ns()
            for u in range(ops):
                idx = (u * 997 + 1) % n
                d[ks[idx]] = u + 7
            ov_ms = (time.perf_counter_ns() - t2) / 1e6
            usum = 0
            for k in ks:
                usum = (usum + d.get(k, 0)) & MASK64
            print(f"BENCH case=py_dict_int_overwrite n={n} ops={ops} elapsed_ms={ov_ms:.3f} checksum={to_i64(usum)}")

    skeys = [f"key_{i}_v10" for i in range(n)]
    t0 = time.perf_counter_ns()
    sd: dict[str, int] = {}
    for i, k in enumerate(skeys):
        sd[k] = i + 1
    ins_ms = (time.perf_counter_ns() - t0) / 1e6
    print(f"BENCH case=py_dict_str_insert n={n} elapsed_ms={ins_ms:.3f} len={len(sd)} checksum={len(sd)}")

    t1 = time.perf_counter_ns()
    lsum = 0
    for j in range(n):
        idx = (j * 997 + 13) % n
        lsum = (lsum + sd.get(skeys[idx], 0)) & MASK64
    get_ms = (time.perf_counter_ns() - t1) / 1e6
    print(f"BENCH case=py_dict_str_lookup n={n} elapsed_ms={get_ms:.3f} checksum={to_i64(lsum)}")

    t2 = time.perf_counter_ns()
    for u in range(ops):
        idx = (u * 997 + 1) % n
        sd[skeys[idx]] = u + 7
    ov_ms = (time.perf_counter_ns() - t2) / 1e6
    usum = 0
    for k in skeys:
        usum = (usum + sd.get(k, 0)) & MASK64
    print(f"BENCH case=py_dict_str_overwrite n={n} ops={ops} elapsed_ms={ov_ms:.3f} checksum={to_i64(usum)}")


def bench_regex_normal(lines: int) -> None:
    corpus = [f"req_id={i} user=alice{i}@example.org status=200" for i in range(lines)]
    pat = re.compile(r"[a-z0-9]+@[a-z]+\.[a-z]+")
    t0 = time.perf_counter_ns()
    matches = 0
    span_chk = 0
    for line in corpus:
        m = pat.search(line)
        if m is not None:
            matches += 1
            s, e = m.span()
            span_chk = (span_chk + s * 31 + e) & MASK64
    ms = (time.perf_counter_ns() - t0) / 1e6
    print(f"BENCH case=py_regex_normal n={lines} elapsed_ms={ms:.3f} matches={matches} checksum={to_i64(span_chk)}")


def bench_regex_redos(k: int) -> None:
    pat = re.compile(r"(a+)+b")
    text = "a" * k + "c"
    t0 = time.perf_counter_ns()
    m = pat.search(text) is not None
    ms = (time.perf_counter_ns() - t0) / 1e6
    chk = 1 if m else 0
    print(f"BENCH case=py_regex_redos n={k} elapsed_ms={ms:.3f} matched={str(m).lower()} checksum={chk}")


def bench_tail_state(n: int) -> None:
    t0 = time.perf_counter_ns()
    acc = 0
    for i in range(1, n + 1):
        acc += (i * 3 + 1) ^ (acc & 1023)
    ms = (time.perf_counter_ns() - t0) / 1e6
    print(f"BENCH case=py_tail_state n={n} elapsed_ms={ms:.3f} checksum={acc}")


def build_mat_np(n: int, mult_i: int, mult_j: int) -> np.ndarray:
    ii = np.arange(n, dtype=np.int64)[:, None]
    jj = np.arange(n, dtype=np.int64)[None, :]
    raw = ((ii * mult_i + jj * mult_j) % 97) - 48
    return raw.astype(np.float64) * 0.01


def bench_matmul(n: int, reps: int, reps32: int | None = None) -> None:
    reps32 = reps if reps32 is None else reps32
    a64 = build_mat_np(n, 31, 17)
    b64 = build_mat_np(n, 13, 29)
    _ = a64 @ b64
    t0 = time.perf_counter_ns()
    c64 = a64 @ b64
    for _ in range(1, reps):
        c64 = a64 @ b64
    ms64 = (time.perf_counter_ns() - t0) / 1e6
    print(
        f"BENCH case=numpy_matmul_f64 n={n} reps={reps} elapsed_ms={ms64:.3f} "
        f"sum={float(c64.sum()):.12g} trace={float(np.trace(c64)):.12g} corner={float(c64[-1, -1]):.12g}"
    )

    a32 = a64.astype(np.float32)
    b32 = b64.astype(np.float32)
    _ = a32 @ b32
    t1 = time.perf_counter_ns()
    c32 = a32 @ b32
    for _ in range(1, reps32):
        c32 = a32 @ b32
    ms32 = (time.perf_counter_ns() - t1) / 1e6
    c32_64 = c32.astype(np.float64)
    print(
        f"BENCH case=numpy_matmul_f32 n={n} reps={reps32} elapsed_ms={ms32:.3f} "
        f"sum={float(c32_64.sum()):.12g} trace={float(np.trace(c32_64)):.12g} corner={float(c32_64[-1, -1]):.12g}"
    )


def build_2d_np(rows: int, cols: int, mi: int, mj: int, scale: float) -> np.ndarray:
    ii = np.arange(rows, dtype=np.int64)[:, None]
    jj = np.arange(cols, dtype=np.int64)[None, :]
    return (((ii * mi + jj * mj + 7) % 89) - 44).astype(np.float64) * scale


def build_1d_np(n: int, mi: int, scale: float) -> np.ndarray:
    ii = np.arange(n, dtype=np.int64)
    return (((ii * mi + 3) % 41) - 20).astype(np.float64) * scale


def bench_mlp_ad(batch: int, in_d: int, hid_d: int, out_d: int, steps: int, run_pure_py: bool) -> None:
    lr = 0.01
    inv_n = 1.0 / float(batch * out_d)
    x = build_2d_np(batch, in_d, 19, 7, 0.02)
    y = build_2d_np(batch, out_d, 11, 23, 0.02)
    w1_0 = build_2d_np(in_d, hid_d, 13, 29, 0.01)
    b1_0 = build_1d_np(hid_d, 5, 0.005)
    w2_0 = build_2d_np(hid_d, out_d, 17, 31, 0.01)
    b2_0 = build_1d_np(out_d, 7, 0.005)

    def np_step(w1, b1, w2, b2):
        z1 = x @ w1 + b1
        h = np.maximum(z1, 0.0)
        pred = h @ w2 + b2
        diff = pred - y
        loss = float(np.sum(diff * diff) * inv_n)
        dpred = diff * (2.0 * inv_n)
        gw2 = h.T @ dpred
        gb2 = np.sum(dpred, axis=0)
        dh = dpred @ w2.T
        dz1 = np.where(z1 > 0.0, dh, 0.0)
        gw1 = x.T @ dz1
        gb1 = np.sum(dz1, axis=0)
        return loss, gw1, gb1, gw2, gb2

    loss0, _, _, _, _ = np_step(w1_0, b1_0, w2_0, b2_0)
    w1, b1, w2, b2 = w1_0.copy(), b1_0.copy(), w2_0.copy(), b2_0.copy()
    t0 = time.perf_counter_ns()
    last_loss = loss0
    last_gnorm = 0.0
    for _ in range(steps):
        lv, gw1, gb1, gw2, gb2 = np_step(w1, b1, w2, b2)
        last_loss = lv
        last_gnorm = float(np.sum(gw1 * gw1) + np.sum(gb1 * gb1) + np.sum(gw2 * gw2) + np.sum(gb2 * gb2))
        w1 -= lr * gw1
        b1 -= lr * gb1
        w2 -= lr * gw2
        b2 -= lr * gb2
    ms = (time.perf_counter_ns() - t0) / 1e6
    print(
        f"BENCH case=numpy_mlp_ad batch={batch} in={in_d} hid={hid_d} out={out_d} steps={steps} "
        f"elapsed_ms={ms:.3f} loss0={loss0:.12g} loss_end={last_loss:.12g} gnorm={last_gnorm:.12g}"
    )

    if run_pure_py:
        # Pure Python (no NumPy) scalar-loop backprop on identical weights for honest comparison
        xl = x.tolist()
        yl = y.tolist()
        pw1 = w1_0.tolist()
        pb1 = b1_0.tolist()
        pw2 = w2_0.tolist()
        pb2 = b2_0.tolist()
        py_steps = min(steps, 3)
        t1 = time.perf_counter_ns()
        py_last_loss = 0.0
        for _ in range(py_steps):
            # Forward
            z1 = [[pb1[j] + sum(xl[b][i] * pw1[i][j] for i in range(in_d)) for j in range(hid_d)] for b in range(batch)]
            h = [[v if v > 0.0 else 0.0 for v in row] for row in z1]
            pred = [[pb2[o] + sum(h[b][j] * pw2[j][o] for j in range(hid_d)) for o in range(out_d)] for b in range(batch)]
            diff = [[pred[b][o] - yl[b][o] for o in range(out_d)] for b in range(batch)]
            py_last_loss = sum(d * d for row in diff for d in row) * inv_n
            dpred = [[diff[b][o] * (2.0 * inv_n) for o in range(out_d)] for b in range(batch)]
            gw2 = [[sum(h[b][j] * dpred[b][o] for b in range(batch)) for o in range(out_d)] for j in range(hid_d)]
            gb2 = [sum(dpred[b][o] for b in range(batch)) for o in range(out_d)]
            dz1 = [
                [(sum(dpred[b][o] * pw2[j][o] for o in range(out_d)) if z1[b][j] > 0.0 else 0.0) for j in range(hid_d)]
                for b in range(batch)
            ]
            gw1 = [[sum(xl[b][i] * dz1[b][j] for b in range(batch)) for j in range(hid_d)] for i in range(in_d)]
            gb1 = [sum(dz1[b][j] for b in range(batch)) for j in range(hid_d)]
            for i in range(in_d):
                for j in range(hid_d):
                    pw1[i][j] -= lr * gw1[i][j]
            for j in range(hid_d):
                pb1[j] -= lr * gb1[j]
            for j in range(hid_d):
                for o in range(out_d):
                    pw2[j][o] -= lr * gw2[j][o]
            for o in range(out_d):
                pb2[o] -= lr * gb2[o]
        py_ms = (time.perf_counter_ns() - t1) / 1e6
        print(
            f"BENCH case=purepy_mlp_ad batch={batch} in={in_d} hid={hid_d} out={out_d} steps={py_steps} "
            f"elapsed_ms={py_ms:.3f} loss_end={py_last_loss:.12g}"
        )


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: py_baselines.py <mode> <args...>", file=sys.stderr)
        sys.exit(2)
    mode = sys.argv[1]
    if mode == "array_sort":
        bench_array_sort(int(sys.argv[2]))
    elif mode == "dict":
        bench_dict(int(sys.argv[2]), int(sys.argv[3]))
    elif mode == "regex_normal":
        bench_regex_normal(int(sys.argv[2]))
    elif mode == "regex_redos":
        bench_regex_redos(int(sys.argv[2]))
    elif mode == "tail_state":
        bench_tail_state(int(sys.argv[2]))
    elif mode == "matmul":
        bench_matmul(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else None)
    elif mode == "mlp_ad":
        bench_mlp_ad(
            int(sys.argv[2]),
            int(sys.argv[3]),
            int(sys.argv[4]),
            int(sys.argv[5]),
            int(sys.argv[6]),
            sys.argv[7] == "1" if len(sys.argv) > 7 else False,
        )
    else:
        print(f"unknown mode: {mode}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
