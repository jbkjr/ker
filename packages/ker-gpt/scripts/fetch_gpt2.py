#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = [
#   "huggingface-hub==2.7.0",
#   "torch==2.15.0",
#   "transformers==5.27.1",
# ]
# ///
"""Fetch GPT-2 and compare native Ker Metal inference to the CPU PyTorch model."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
PROMPT = "The future of programming languages is"
FILES = ("config.json", "model.safetensors", "vocab.json", "merges.txt")
TOKENIZER_CASES = (
    PROMPT,
    "I'm here. You're there.\n\nWe won't wait?!  Café — 世界🙂\n",
    "  leading\t next\nline\f\u0085  ",
    "<|endoftext|> Numbers 12٣４ and फ़.",
)
# Exact model snapshot and pinned SHA-256 digests used by both the Metal and PyTorch runs.
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
EXPECTED_DIGESTS = {
    "config.json": "sha256:0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    "model.safetensors": "sha256:248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    "vocab.json": "sha256:196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    "merges.txt": "sha256:1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
}


def verify_digests(weights: Path) -> None:
    for name, expected in EXPECTED_DIGESTS.items():
        path = weights / name
        if not path.is_file():
            raise RuntimeError(f"missing {path}")
        actual = digest(path)
        if actual != expected:
            raise RuntimeError(f"digest mismatch for {path}: expected {expected}, got {actual}")


def download(weights: Path) -> None:
    if all((weights / file).is_file() for file in FILES):
        verify_digests(weights)
        return
    from huggingface_hub import snapshot_download

    snapshot_download(
        "openai-community/gpt2",
        revision=REVISION,
        allow_patterns=list(FILES),
        local_dir=weights,
    )
    verify_digests(weights)


def digest(file: Path) -> str:
    with file.open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def stage(path: Path, plugin: Path | None, reference: bool) -> Path:
    for name in ("ker-nn", "ker-gpt"):
        source = ROOT / "packages" / name
        package = path / name
        shutil.copytree(source / "src", package / "src")
        shutil.copy2(source / "ker.toml", package)
    gpt = path / "ker-gpt"
    shutil.copy2(ROOT / "packages/ker-gpt/ker.caps", gpt)
    if reference:
        (gpt / "src/main.ker").write_text(
            'use ker_gpt::nanogpt_train\n'
            'fn main() {\n  with gpu <- device::open("reference")\n'
            '  nanogpt_train::run(gpu)\n}\n'
        )
        return gpt

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("Metal verification requires an Apple Silicon Mac")
    if plugin is None:
        plugin = ROOT / "plugins/build/libker_metal.dylib"
        if not plugin.is_file():
            plugin = path / "plugins/libker_metal.dylib"
            subprocess.run(
                [sys.executable, ROOT / "plugins/build_plugins.py", "--out", plugin.parent],
                check=True,
            )
    plugin = plugin.resolve(strict=True)
    manifest = ROOT / "plugins/ker_metal/ker_metal.accel.toml"
    with (gpt / "ker.caps").open("a") as grants:
        grants.write(
            f"\n[device.metal]\nplugin = {json.dumps(str(plugin))}\n"
            f"digest = {json.dumps(digest(plugin))}\n"
            f"manifest = {json.dumps(str(manifest))}\n"
            f"manifest_digest = {json.dumps(digest(manifest))}\n"
            'abi = 1\ntarget = "metal:0"\n'
        )
    return gpt


def ker_run(ker: Path, package: Path, *args: str, measure_rss: bool = False) -> str:
    command = [str(ker), "run", "--native-only", "--stats", str(package), "--", *args]
    if measure_rss:
        command = ["/usr/bin/time", "-l", *command]
    result = subprocess.run(
        command,
        cwd=package.parent,
        env={**os.environ, "KER_TARGET_DIR": str(package.parent / "build")},
        stdout=subprocess.PIPE,
        text=True,
    )
    print(result.stdout, end="", flush=True)
    result.check_returncode()
    exit_line = next(line for line in result.stdout.splitlines() if line.startswith("STATS label=exit "))
    for key in ("live_bytes", "device_live_bytes"):
        if f"{key}=0" not in exit_line.split():
            raise RuntimeError(f"expected zero {key} in {exit_line}")
    return result.stdout


def field(output: str, name: str):
    prefix = f"{name}="
    return json.loads(next(line[len(prefix):] for line in output.split("\n") if line.startswith(prefix)))


def compare(ker: Path, package: Path, weights: Path, prompt: str, count: int, live: str) -> None:
    import torch
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    tokenizer = GPT2Tokenizer.from_pretrained(weights, local_files_only=True)
    samples = tuple(dict.fromkeys((*TOKENIZER_CASES, prompt)))
    token_run = ker_run(ker, package, "tokenize", str(weights), *samples)
    ids = [json.loads(line.removeprefix("token_ids=")) for line in token_run.split("\n") if line.startswith("token_ids=")]
    decoded = [json.loads(line.removeprefix("decoded=")) for line in token_run.split("\n") if line.startswith("decoded=")]
    wanted = [tokenizer.encode(text) for text in samples]
    if ids != wanted or decoded != list(samples):
        raise RuntimeError(f"GPT-2 tokenizer parity failed\nKer IDs: {ids}\nHugging Face IDs: {wanted}\nKer decoded: {decoded}")

    model = GPT2LMHeadModel.from_pretrained(weights, local_files_only=True, use_safetensors=True).eval()
    x = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    model.generation_config.eos_token_id = None
    with torch.inference_mode():
        logits = model(x).logits[0, -1]
        values, top_ids = logits.topk(5)
        generated = model.generate(
            x, max_new_tokens=count, do_sample=False, pad_token_id=tokenizer.eos_token_id,
            attention_mask=torch.ones_like(x),
        )[0].tolist()
    py_values = values.tolist()
    ker_values = field(live, "top5_logits")
    error = max(abs(a - b) for a, b in zip(ker_values, py_values, strict=True))
    text = tokenizer.decode(generated, clean_up_tokenization_spaces=False)
    print(f"pytorch_top5_logits={json.dumps(py_values)}")
    print(f"top5_max_abs_diff={error!r}")
    print(f"tokenizer_parity_cases={len(samples)}")
    if (
        field(live, "prompt_ids") != x[0].tolist()
        or field(live, "top5_ids") != top_ids.tolist()
        or field(live, "generated_ids") != generated[x.size(1):]
        or field(live, "generated_text") != text
        or error >= 1e-3
    ):
        raise RuntimeError("Metal and PyTorch GPT-2 outputs differ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=Path.home() / ".cache" / "ker-gpt2")
    parser.add_argument("--ker", type=Path, default=ROOT / "target/release/ker")
    parser.add_argument("--metal-plugin", type=Path)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--train", choices=("metal", "reference"))
    options = parser.parse_args()
    ker = options.ker.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="ker-gpt-") as tmp:
        package = stage(Path(tmp), options.metal_plugin, options.train == "reference")
        if options.train:
            out = ker_run(ker, package, "train", options.train)
            if "device_donations=0" in next(line for line in out.splitlines() if line.startswith("STATS label=exit ")).split():
                raise RuntimeError("expected NanoGPT buffer donations")
        else:
            weights = options.weights_dir.resolve()
            download(weights)
            live = ker_run(
                ker, package, str(weights), options.prompt, str(options.max_new_tokens),
                measure_rss=True,
            )
            compare(ker, package, weights, options.prompt, options.max_new_tokens, live)


if __name__ == "__main__":
    main()
