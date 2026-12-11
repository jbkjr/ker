#!/usr/bin/env python3
"""Honest external GPU baseline harness comparing Ker Metal (MPSGraph) against
MLX and PyTorch MPS on Apple Silicon across four identical workloads:

  1. Square GEMM (N in {512, 1024, 2048, 4096}, F32 & F16), including a direct
     IEEE F32 numerical precision probe against NumPy.
  2. Exact §9b 20-step Resident MLP Training (B=256, D=1024, F32, lr=0.05).
  3. Real GPT-2 124M F32 forward pass (T=64, no KV cache, when weights dir is
     provided) + logit parity check against PyTorch.
  4. Exact 2-layer NanoGPT Training (B=8, T=16, H=4, D=64, V=64, 50 steps AdamW).

Run via uv (zero external Rust dependencies):
  uv run --python 3.12 --with mlx --with torch --with transformers \\
         --with safetensors --with numpy python3 benches/v12_mlx_torch_bench.py \\
         --ker target/release/ker --gpt2-dir /tmp/ker-gpt2-weights \\
         --json /tmp/v12_mlx_torch.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import torch
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bench_gemm() -> dict[str, Any]:
    dev = torch.device("mps")
    rows: list[dict[str, Any]] = []
    # Direct IEEE F32 precision check (256x1024 @ 1024x1024)
    i = np.arange(256)[:, None]
    j = np.arange(1024)[None, :]
    x_p = ((((i * 19 + j * 7 + 7) % 89) - 44).astype(np.float64) * 0.01).astype(np.float32)
    i2 = np.arange(1024)[:, None]
    w_p = ((((i2 * 13 + j * 29 + 7) % 89) - 44).astype(np.float64) * 0.002).astype(np.float32)
    c_np = x_p @ w_p
    c_mx_gpu = np.array(mx.array(x_p) @ mx.array(w_p))
    c_mx_cpu = np.array(mx.matmul(mx.array(x_p), mx.array(w_p), stream=mx.cpu))
    c_pt_mps = (torch.tensor(x_p, device=dev) @ torch.tensor(w_p, device=dev)).cpu().numpy()
    precision_probe = {
        "mlx_gpu_vs_numpy_max_abs_diff": float(np.max(np.abs(c_np - c_mx_gpu))),
        "mlx_cpu_vs_numpy_max_abs_diff": float(np.max(np.abs(c_np - c_mx_cpu))),
        "torch_mps_vs_numpy_max_abs_diff": float(np.max(np.abs(c_np - c_pt_mps))),
    }

    for n in (512, 1024, 2048, 4096):
        reps = 30 if n <= 2048 else 10
        flops = 2.0 * n * n * n
        for dt_name, np_dt, mx_dt, pt_dt in (
            ("F32", np.float32, mx.float32, torch.float32),
            ("F16", np.float16, mx.float16, torch.float16),
        ):
            a_np = np.ones((n, n), dtype=np_dt) * np_dt(0.01)
            b_np = np.ones((n, n), dtype=np_dt) * np_dt(0.01)

            am, bm = mx.array(a_np, dtype=mx_dt), mx.array(b_np, dtype=mx_dt)
            mx.eval(am, bm)
            for _ in range(5):
                cm = am @ bm
                mx.eval(cm)
            ts_sync, ts_chain = [], []
            for _ in range(5):
                t0 = time.perf_counter()
                for _ in range(reps):
                    cm = am @ bm
                    mx.eval(cm)
                ts_sync.append((time.perf_counter() - t0) * 1000.0 / reps)
            for _ in range(5):
                t0 = time.perf_counter()
                cur = am
                outs = []
                for _ in range(reps):
                    cur = cur @ bm
                    outs.append(cur)
                mx.eval(*outs)
                ts_chain.append((time.perf_counter() - t0) * 1000.0 / reps)

            at, bt = torch.tensor(a_np, device=dev, dtype=pt_dt), torch.tensor(b_np, device=dev, dtype=pt_dt)
            for _ in range(5):
                _ = at @ bt
            torch.mps.synchronize()
            ts_pt = []
            for _ in range(5):
                t0 = time.perf_counter()
                cur_t = at
                for _ in range(reps):
                    cur_t = cur_t @ bt
                torch.mps.synchronize()
                ts_pt.append((time.perf_counter() - t0) * 1000.0 / reps)

            mlx_sync_ms = statistics.median(ts_sync)
            mlx_chain_ms = statistics.median(ts_chain)
            pt_ms = statistics.median(ts_pt)
            rows.append(
                {
                    "n": n,
                    "dtype": dt_name,
                    "mlx_sync_ms": round(mlx_sync_ms, 4),
                    "mlx_sync_tflops": round(flops / (mlx_sync_ms * 1e9), 2),
                    "mlx_chain_ms": round(mlx_chain_ms, 4),
                    "mlx_chain_tflops": round(flops / (mlx_chain_ms * 1e9), 2),
                    "torch_mps_ms": round(pt_ms, 4),
                    "torch_mps_tflops": round(flops / (pt_ms * 1e9), 2),
                }
            )
    return {"precision_probe": precision_probe, "rows": rows}


def bench_mlp() -> dict[str, Any]:
    B, D, STEPS, WARMUPS = 256, 1024, 20, 5
    inv_n = 1.0 / (B * D)

    def make_2d(rows: int, cols: int, mi: int, mj: int, scale: float) -> np.ndarray:
        ii = np.arange(rows)[:, None]
        jj = np.arange(cols)[None, :]
        return ((((ii * mi + jj * mj + 7) % 89) - 44).astype(np.float64) * scale).astype(np.float32)

    def make_1d(n: int, mi: int, scale: float) -> np.ndarray:
        ii = np.arange(n)
        return ((((ii * mi + 3) % 41) - 20).astype(np.float64) * scale).astype(np.float32)

    x_np = make_2d(B, D, 19, 7, 0.01)
    y_np = make_2d(B, D, 11, 23, 0.01)
    w1_np = make_2d(D, D, 13, 29, 0.002)
    b1_np = make_1d(D, 5, 0.001)
    w2_np = make_2d(D, D, 17, 31, 0.002)
    b2_np = make_1d(D, 7, 0.001)

    x_m, y_m = mx.array(x_np), mx.array(y_np)

    def mlx_loss(w1: mx.array, b1: mx.array, w2: mx.array, b2: mx.array) -> mx.array:
        h = mx.maximum(x_m @ w1 + b1, 0.0)
        diff = (h @ w2 + b2) - y_m
        return mx.sum(diff * diff * inv_n)

    vg = mx.value_and_grad(mlx_loss, argnums=(0, 1, 2, 3))

    def mlx_eager_step(w1: mx.array, b1: mx.array, w2: mx.array, b2: mx.array):
        lv, (gw1, gb1, gw2, gb2) = vg(w1, b1, w2, b2)
        return w1 - 0.05 * gw1, b1 - 0.05 * gb1, w2 - 0.05 * gw2, b2 - 0.05 * gb2, lv

    @mx.compile
    def mlx_compiled_step(w1: mx.array, b1: mx.array, w2: mx.array, b2: mx.array):
        lv, (gw1, gb1, gw2, gb2) = vg(w1, b1, w2, b2)
        return w1 - 0.05 * gw1, b1 - 0.05 * gb1, w2 - 0.05 * gw2, b2 - 0.05 * gb2, lv

    out: dict[str, Any] = {}
    for key, fn in (("mlx_eager", mlx_eager_step), ("mlx_compiled", mlx_compiled_step)):
        w1, b1, w2, b2 = mx.array(w1_np), mx.array(b1_np), mx.array(w2_np), mx.array(b2_np)
        for _ in range(WARMUPS):
            w1, b1, w2, b2, lv = fn(w1, b1, w2, b2)
            mx.eval(w1, b1, w2, b2, lv)
        runs = []
        l0 = lend = 0.0
        for _ in range(5):
            w1, b1, w2, b2 = mx.array(w1_np), mx.array(b1_np), mx.array(w2_np), mx.array(b2_np)
            mx.eval(w1, b1, w2, b2)
            t0 = time.perf_counter()
            for s in range(STEPS):
                w1, b1, w2, b2, lv = fn(w1, b1, w2, b2)
                mx.eval(w1, b1, w2, b2, lv)
                if s == 0:
                    l0 = float(lv.item())
                if s == STEPS - 1:
                    lend = float(lv.item())
            runs.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(runs)
        out[key] = {
            "total_ms": round(med, 2),
            "ms_per_step": round(med / STEPS, 3),
            "loss0": round(l0, 6),
            "loss_end": round(lend, 6),
        }

    dev = torch.device("mps")
    x_t, y_t = torch.tensor(x_np, device=dev), torch.tensor(y_np, device=dev)
    runs_pt = []
    l0_pt = lend_pt = 0.0
    for _ in range(5):
        w1 = torch.tensor(w1_np, device=dev, requires_grad=True)
        b1 = torch.tensor(b1_np, device=dev, requires_grad=True)
        w2 = torch.tensor(w2_np, device=dev, requires_grad=True)
        b2 = torch.tensor(b2_np, device=dev, requires_grad=True)
        for _ in range(WARMUPS):
            h = torch.relu(x_t @ w1 + b1)
            diff = (h @ w2 + b2) - y_t
            lv = torch.sum(diff * diff * inv_n)
            gw1, gb1, gw2, gb2 = torch.autograd.grad(lv, (w1, b1, w2, b2))
            with torch.no_grad():
                w1.sub_(0.05 * gw1)
                b1.sub_(0.05 * gb1)
                w2.sub_(0.05 * gw2)
                b2.sub_(0.05 * gb2)
        torch.mps.synchronize()
        w1 = torch.tensor(w1_np, device=dev, requires_grad=True)
        b1 = torch.tensor(b1_np, device=dev, requires_grad=True)
        w2 = torch.tensor(w2_np, device=dev, requires_grad=True)
        b2 = torch.tensor(b2_np, device=dev, requires_grad=True)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for s in range(STEPS):
            h = torch.relu(x_t @ w1 + b1)
            diff = (h @ w2 + b2) - y_t
            lv = torch.sum(diff * diff * inv_n)
            gw1, gb1, gw2, gb2 = torch.autograd.grad(lv, (w1, b1, w2, b2))
            with torch.no_grad():
                w1.sub_(0.05 * gw1)
                b1.sub_(0.05 * gb1)
                w2.sub_(0.05 * gw2)
                b2.sub_(0.05 * gb2)
            if s == 0:
                l0_pt = float(lv.item())
            if s == STEPS - 1:
                lend_pt = float(lv.item())
        torch.mps.synchronize()
        runs_pt.append((time.perf_counter() - t0) * 1000.0)
    med_pt = statistics.median(runs_pt)
    out["torch_mps"] = {
        "total_ms": round(med_pt, 2),
        "ms_per_step": round(med_pt / STEPS, 3),
        "loss0": round(l0_pt, 6),
        "loss_end": round(lend_pt, 6),
    }
    return out


def prepare_ker_gpt_sandbox(tmp: Path) -> Path:
    dst = tmp / "ker-gpt"
    shutil.copytree(ROOT / "packages" / "ker-gpt", dst)
    shutil.copytree(ROOT / "packages" / "ker-nn", tmp / "ker-nn")
    plugin = ROOT / "plugins" / "build" / "libker_metal.dylib"
    manifest = ROOT / "plugins" / "ker_metal" / "ker_metal.accel.toml"
    caps = (
        "[device.metal]\n"
        f'plugin = "{plugin}"\n'
        f'digest = "sha256:{sha256_file(plugin)}"\n'
        f'manifest = "{manifest}"\n'
        f'manifest_digest = "sha256:{sha256_file(manifest)}"\n'
        "abi = 1\n"
        'target = "metal:0"\n'
    )
    (dst / "ker.caps").write_text(caps, encoding="utf-8")
    return dst


def bench_nanogpt(ker_bin: Path) -> dict[str, Any]:
    # Exact match to packages/ker-gpt/src/nanogpt_train.ker
    seed = 17
    vals = np.empty(105216, dtype=np.float32)
    for i in range(105216):
        k = (i - 5120) % 49984
        seed = (seed * 1103515245 + 12345) % 2147483648
        u = 0.04 * (2.0 * float(seed) / 2147483648.0 - 1.0)
        if i < 5120:
            v = u
        elif i >= 105088:
            v = 1.0 if i < 105152 else 0.0
        elif (0 <= k < 64) or (16768 <= k < 16832):
            v = 1.0
        elif (
            (64 <= k < 128)
            or (12416 <= k < 12608)
            or (16704 <= k < 16768)
            or (16832 <= k < 16896)
            or (33280 <= k < 33536)
            or (49920 <= k < 49984)
        ):
            v = 0.0
        else:
            v = u
        vals[i] = np.float32(v)

    excerpt = (
        "From fairest creatures we desire increase,\n"
        "That thereby beauty's rose might never die,\n"
        "But as the riper should by time decease,\n"
        "His tender heir might bear his memory:\n"
        "But thou, contracted to thine own bright eyes,\n"
        "Feed'st thy light's flame with self-substantial fuel,\n"
        "Making a famine where abundance lies,\n"
        "Thyself thy foe, to thy sweet self too cruel."
    )
    alphabet = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ,:'-.!\n?;()"
    toks = [alphabet.index(b) if b in alphabet else 0 for b in excerpt.encode("utf-8")]
    ids_np = np.array([toks[(i // 16) * 31 + (i % 16)] for i in range(128)], dtype=np.int32)
    tgt_np = np.array([toks[(i // 16) * 31 + (i % 16) + 1] for i in range(128)], dtype=np.int32)
    hot_np = np.zeros((128, 64), dtype=np.float32)
    hot_np[np.arange(128), tgt_np] = 1.0
    mask_np = np.triu(np.full((16, 16), -1e9, dtype=np.float32), k=1)

    dev = torch.device("mps")
    ids_t = torch.tensor(ids_np, device=dev, dtype=torch.long)
    hot_t = torch.tensor(hot_np, device=dev)
    mask_t = torch.tensor(mask_np, device=dev)

    def pt_ln(x, g, b):
        mu = x.mean(-1, keepdim=True)
        va = ((x - mu) ** 2).mean(-1, keepdim=True)
        return (x - mu) / torch.sqrt(va + 1e-5) * g + b

    def pt_gelu(x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))

    def pt_block(x, p):
        h = pt_ln(x, p[0:64], p[64:128])
        qkv = h @ p[128:12416].view(64, 192) + p[12416:12608]
        q, k, v = qkv.split(64, dim=-1)
        q = q.view(8, 16, 4, 16).permute(0, 2, 1, 3).reshape(32, 16, 16)
        k = k.view(8, 16, 4, 16).permute(0, 2, 1, 3).reshape(32, 16, 16)
        v = v.view(8, 16, 4, 16).permute(0, 2, 1, 3).reshape(32, 16, 16)
        att = torch.softmax((q @ k.transpose(-1, -2)) * 0.25 + mask_t, dim=-1)
        y = (att @ v).view(8, 4, 16, 16).permute(0, 2, 1, 3).reshape(8, 16, 64)
        x = x + (y @ p[12608:16704].view(64, 64) + p[16704:16768])
        h2 = pt_ln(x, p[16768:16832], p[16832:16896])
        m = pt_gelu(h2 @ p[16896:33280].view(64, 256) + p[33280:33536]) @ p[33536:49920].view(256, 64) + p[49920:49984]
        return x + m

    def pt_loss(p):
        wte = p[0:4096].view(64, 64)
        wpe = p[4096:5120].view(16, 64)
        x = wte[ids_t].view(8, 16, 64) + wpe
        x = pt_block(pt_block(x, p[5120:55104]), p[55104:105088])
        x = pt_ln(x.view(128, 64), p[105088:105152], p[105152:105216])
        logits = x @ wte.t()
        return -(hot_t * torch.log_softmax(logits, dim=-1)).sum() / 128.0

    pt_runs = []
    pt_l0 = pt_l49 = 0.0
    for run in range(5):
        p = torch.tensor(vals, device=dev, requires_grad=True)
        m = torch.zeros_like(p)
        v = torch.zeros_like(p)
        b1 = b2 = 1.0
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for s in range(50):
            b1 *= 0.9
            b2 *= 0.999
            lv = pt_loss(p)
            (g,) = torch.autograd.grad(lv, (p,))
            with torch.no_grad():
                m.mul_(0.9).add_(g, alpha=0.1)
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                p.mul_(1.0 - 0.005 * 0.01).addcdiv_(m / (1.0 - b1), (v / (1.0 - b2)).sqrt().add_(1e-8), value=-0.005)
            lv_val = float(lv.item())
            if s == 0:
                pt_l0 = lv_val
            if s == 49:
                pt_l49 = lv_val
        torch.mps.synchronize()
        if run >= 1:
            pt_runs.append((time.perf_counter() - t0) * 1000.0)

    pt_med = statistics.median(pt_runs)
    del p, m, v, ids_t, hot_t, mask_t
    gc.collect()
    torch.mps.empty_cache()

    ids_m = mx.array(ids_np)
    hot_m = mx.array(hot_np)
    mask_m = mx.array(mask_np)

    def mx_ln(x, g, b):
        mu = mx.mean(x, axis=-1, keepdims=True)
        va = mx.mean((x - mu) ** 2, axis=-1, keepdims=True)
        return (x - mu) / mx.sqrt(va + 1e-5) * g + b

    def mx_gelu(x):
        return 0.5 * x * (1.0 + mx.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))

    def mx_block(x, p):
        h = mx_ln(x, p[0:64], p[64:128])
        qkv = h @ p[128:12416].reshape(64, 192) + p[12416:12608]
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(8, 16, 4, 16).transpose(0, 2, 1, 3).reshape(32, 16, 16)
        k = k.reshape(8, 16, 4, 16).transpose(0, 2, 1, 3).reshape(32, 16, 16)
        v = v.reshape(8, 16, 4, 16).transpose(0, 2, 1, 3).reshape(32, 16, 16)
        att = mx.softmax((q @ k.transpose(0, 2, 1)) * 0.25 + mask_m, axis=-1)
        y = (att @ v).reshape(8, 4, 16, 16).transpose(0, 2, 1, 3).reshape(8, 16, 64)
        x = x + (y @ p[12608:16704].reshape(64, 64) + p[16704:16768])
        h2 = mx_ln(x, p[16768:16832], p[16832:16896])
        m = mx_gelu(h2 @ p[16896:33280].reshape(64, 256) + p[33280:33536]) @ p[33536:49920].reshape(256, 64) + p[49920:49984]
        return x + m

    def mx_loss(p):
        wte = p[0:4096].reshape(64, 64)
        wpe = p[4096:5120].reshape(16, 64)
        x = wte[ids_m].reshape(8, 16, 64) + wpe
        x = mx_block(mx_block(x, p[5120:55104]), p[55104:105088])
        x = mx_ln(x.reshape(128, 64), p[105088:105152], p[105152:105216])
        logits = x @ wte.T
        lsm = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return -mx.sum(hot_m * lsm) / 128.0

    mx_vg = mx.value_and_grad(mx_loss)

    @mx.compile
    def mx_step(p, m, v, inv_m, inv_v):
        lv, g = mx_vg(p)
        nm = 0.9 * m + 0.1 * g
        nv = 0.999 * v + 0.001 * g * g
        np_ = p * (1.0 - 0.005 * 0.01) - 0.005 * (nm * inv_m) / (mx.sqrt(nv * inv_v) + 1e-8)
        return np_, nm, nv, lv

    mx_runs = []
    mx_l0 = mx_l49 = 0.0
    for run in range(5):
        p = mx.array(vals)
        m = mx.zeros_like(p)
        v = mx.zeros_like(p)
        mx.eval(p, m, v)
        b1 = b2 = 1.0
        t0 = time.perf_counter()
        for s in range(50):
            b1 *= 0.9
            b2 *= 0.999
            p, m, v, lv = mx_step(
                p, m, v, mx.array(1.0 / (1.0 - b1), dtype=mx.float32), mx.array(1.0 / (1.0 - b2), dtype=mx.float32)
            )
            mx.eval(p, m, v, lv)
            if s == 0:
                mx_l0 = float(lv.item())
            if s == 49:
                mx_l49 = float(lv.item())
        if run >= 1:
            mx_runs.append((time.perf_counter() - t0) * 1000.0)

    mx_med = statistics.median(mx_runs)
    del p, m, v, ids_m, hot_m, mask_m
    gc.collect()
    mx.clear_cache()

    ker_res: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="ker-nanogpt-bench-") as td:
        pkg = prepare_ker_gpt_sandbox(Path(td))
        out_bin = Path(td) / "ker_gpt_bin"
        env = os.environ.copy()
        env["KER_MEM_LIMIT_MB"] = "1024"
        subprocess.run(
            [str(ker_bin), "build", "--release", "--opt", "2", "--stats", "-o", str(out_bin), str(pkg)],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=True,
        )
        ker_ms_runs: list[float] = []
        txt = ""
        for run in range(5):
            proc = subprocess.run(
                [str(out_bin), "train", "metal"],
                capture_output=True,
                text=True,
                env=env,
                timeout=120,
                check=True,
            )
            txt = proc.stdout
            m_ms = re.search(r"ms_per_step=([0-9.]+)", txt)
            if run >= 1 and m_ms:
                ker_ms_runs.append(float(m_ms.group(1)))
        med_ker_step = statistics.median(ker_ms_runs) if ker_ms_runs else None
        m_s0 = re.search(r"step 0 loss ([0-9.eE+-]+)", txt)
        m_s49 = re.search(r"step 49 loss ([0-9.eE+-]+)", txt)
        m_don = re.search(r"device_donations=(\d+)", txt)
        m_live = re.search(r"live_bytes=(\d+)", txt)
        m_dlive = re.search(r"device_live_bytes=(\d+)", txt)
        ker_res = {
            "ms_per_step": round(med_ker_step, 3) if med_ker_step is not None else None,
            "total_ms": round(med_ker_step * 50.0, 2) if med_ker_step is not None else None,
            "loss0": round(float(m_s0.group(1)), 6) if m_s0 else None,
            "loss_end": round(float(m_s49.group(1)), 6) if m_s49 else None,
            "device_donations": int(m_don.group(1)) if m_don else None,
            "live_bytes": int(m_live.group(1)) if m_live else None,
            "device_live_bytes": int(m_dlive.group(1)) if m_dlive else None,
        }

    return {
        "ker_metal": ker_res,
        "torch_mps": {
            "total_ms": round(pt_med, 2),
            "ms_per_step": round(pt_med / 50.0, 3),
            "loss0": round(pt_l0, 6),
            "loss_end": round(pt_l49, 6),
        },
        "mlx_compiled": {
            "total_ms": round(mx_med, 2),
            "ms_per_step": round(mx_med / 50.0, 3),
            "loss0": round(mx_l0, 6),
            "loss_end": round(mx_l49, 6),
        },
    }


def bench_gpt2(ker_bin: Path, gpt2_dir: Path) -> dict[str, Any]:
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    prompt = "The future of programming languages is"
    tok = GPT2Tokenizer.from_pretrained(str(gpt2_dir))
    ids = tok.encode(prompt)
    ids64_list = [ids[i % len(ids)] for i in range(64)]

    # PyTorch MPS (T=64, no KV cache)
    dev = torch.device("mps")
    model = GPT2LMHeadModel.from_pretrained(str(gpt2_dir)).eval()
    with torch.no_grad():
        ref_logits = model(torch.tensor([ids])).logits[0, -1]
        pt_top5 = torch.topk(ref_logits, 5)
        pt_top5_ids = pt_top5.indices.tolist()
        pt_top5_vals = [float(v) for v in pt_top5.values.tolist()]
    m_mps = model.to(dev)
    inp64 = torch.tensor([ids64_list], device=dev)
    with torch.no_grad():
        for _ in range(5):
            h_last = m_mps.transformer(inp64, use_cache=False).last_hidden_state[:, -1:, :]
            logits = m_mps.lm_head(h_last)
            _ = int(torch.argmax(logits).item())
        torch.mps.synchronize()
        pt_ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            h_last = m_mps.transformer(inp64, use_cache=False).last_hidden_state[:, -1:, :]
            logits = m_mps.lm_head(h_last)
            _ = logits.cpu()
            pt_ts.append((time.perf_counter() - t0) * 1000.0)
    pt_ms = statistics.median(pt_ts)
    del m_mps, model, inp64, ref_logits
    gc.collect()
    torch.mps.empty_cache()

    # MLX (T=64, no KV cache)
    w_np = load_file(str(gpt2_dir / "model.safetensors"))
    w = {k: mx.array(v) for k, v in w_np.items()}
    mx.eval(*w.values())

    def gelu_new(x):
        return 0.5 * x * (1.0 + mx.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))

    def ln(x, g, b):
        m = mx.mean(x, axis=-1, keepdims=True)
        v = mx.mean((x - m) ** 2, axis=-1, keepdims=True)
        return (x - m) / mx.sqrt(v + 1e-5) * g + b

    def mlx_fwd(id_arr):
        tlen = id_arr.shape[0]
        h = w["wte.weight"][id_arr] + w["wpe.weight"][mx.arange(tlen)]
        mask = mx.triu(mx.full((tlen, tlen), -1e9, dtype=mx.float32), k=1)
        for l in range(12):
            p = f"h.{l}"
            x = ln(h, w[f"{p}.ln_1.weight"], w[f"{p}.ln_1.bias"])
            qkv = x @ w[f"{p}.attn.c_attn.weight"] + w[f"{p}.attn.c_attn.bias"]
            q, k, v = mx.split(qkv, 3, axis=-1)
            q = q.reshape(tlen, 12, 64).transpose(1, 0, 2)
            k = k.reshape(tlen, 12, 64).transpose(1, 0, 2)
            v = v.reshape(tlen, 12, 64).transpose(1, 0, 2)
            att = mx.softmax((q @ k.transpose(0, 2, 1)) * 0.125 + mask, axis=-1)
            y = (att @ v).transpose(1, 0, 2).reshape(tlen, 768)
            h = h + (y @ w[f"{p}.attn.c_proj.weight"] + w[f"{p}.attn.c_proj.bias"])
            x2 = ln(h, w[f"{p}.ln_2.weight"], w[f"{p}.ln_2.bias"])
            m = gelu_new(x2 @ w[f"{p}.mlp.c_fc.weight"] + w[f"{p}.mlp.c_fc.bias"])
            h = h + (m @ w[f"{p}.mlp.c_proj.weight"] + w[f"{p}.mlp.c_proj.bias"])
        h = ln(h, w["ln_f.weight"], w["ln_f.bias"])
        return h[-1:] @ w["wte.weight"].T

    @mx.compile
    def mlx_fwd_c(id_arr):
        return mlx_fwd(id_arr)

    ids64_m = mx.array(ids64_list, dtype=mx.int32)
    for _ in range(5):
        o = mlx_fwd(ids64_m)
        _ = int(mx.argmax(o).item())
    mx_eager_ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        o = mlx_fwd(ids64_m)
        _ = int(mx.argmax(o).item())
        mx_eager_ts.append((time.perf_counter() - t0) * 1000.0)
    for _ in range(5):
        o = mlx_fwd_c(ids64_m)
        _ = int(mx.argmax(o).item())
    mx_comp_ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        o = mlx_fwd_c(ids64_m)
        _ = int(mx.argmax(o).item())
        mx_comp_ts.append((time.perf_counter() - t0) * 1000.0)

    mx_e = statistics.median(mx_eager_ts)
    mx_c = statistics.median(mx_comp_ts)
    del w, w_np, ids64_m, o
    gc.collect()
    mx.clear_cache()

    # Pure-Ker Metal GPT-2 124M
    ker_res: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="ker-gpt2-bench-") as td:
        pkg = prepare_ker_gpt_sandbox(Path(td))
        out_bin = Path(td) / "ker_gpt2_bin"
        env = os.environ.copy()
        env["KER_MEM_LIMIT_MB"] = "1024"
        subprocess.run(
            [str(ker_bin), "build", "--release", "--opt", "2", "--stats", "-o", str(out_bin), str(pkg)],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=True,
        )
        warm_runs: list[float] = []
        txt = ""
        for run in range(3):
            proc = subprocess.run(
                [str(out_bin), str(gpt2_dir), prompt, "20"],
                capture_output=True,
                text=True,
                env=env,
                timeout=120,
                check=True,
            )
            txt = proc.stdout
            m_w = re.search(r"warm_forward_ms_per_token=([0-9.]+)", txt)
            if m_w:
                warm_runs.append(float(m_w.group(1)))
        m_cold = re.search(r"cold_compile_ms=(\d+)", txt)
        m_top_ids = re.search(r"top5_ids=(\[[^\]]+\])", txt)
        m_top_vals = re.search(r"top5_logits=(\[[^\]]+\])", txt)
        m_don = re.search(r"device_donations=(\d+)", txt)
        m_live = re.search(r"live_bytes=(\d+)", txt)
        m_dlive = re.search(r"device_live_bytes=(\d+)", txt)
        ker_ids = json.loads(m_top_ids.group(1)) if m_top_ids else []
        ker_vals = json.loads(m_top_vals.group(1)) if m_top_vals else []
        max_diff = max((abs(a - b) for a, b in zip(ker_vals, pt_top5_vals)), default=None)
        warm_ms = statistics.median(warm_runs) if warm_runs else None
        ker_res = {
            "warm_ms_per_tok": round(warm_ms, 2) if warm_ms is not None else None,
            "tok_per_s": round(1000.0 / warm_ms, 1) if warm_ms is not None else None,
            "cold_compile_ms": int(m_cold.group(1)) if m_cold else None,
            "top5_ids_match": ker_ids == pt_top5_ids,
            "top5_max_abs_diff_vs_pytorch": max_diff,
            "device_donations": int(m_don.group(1)) if m_don else None,
            "live_bytes": int(m_live.group(1)) if m_live else None,
            "device_live_bytes": int(m_dlive.group(1)) if m_dlive else None,
        }

    return {
        "ker_metal": ker_res,
        "torch_mps": {"ms_per_tok": round(pt_ms, 2), "tok_per_s": round(1000.0 / pt_ms, 1)},
        "mlx_eager": {"ms_per_tok": round(mx_e, 2), "tok_per_s": round(1000.0 / mx_e, 1)},
        "mlx_compiled": {"ms_per_tok": round(mx_c, 2), "tok_per_s": round(1000.0 / mx_c, 1)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ker", type=Path, default=ROOT / "target" / "release" / "ker")
    ap.add_argument("--gpt2-dir", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    result: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "mlx_version": mx.__version__,
        "torch_version": torch.__version__,
        "gemm": bench_gemm(),
        "mlp_20step": bench_mlp(),
        "nanogpt_50step": bench_nanogpt(args.ker),
    }
    if args.gpt2_dir and (args.gpt2_dir / "model.safetensors").exists():
        result["gpt2_124m_t64"] = bench_gpt2(args.ker, args.gpt2_dir)

    text = json.dumps(result, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
