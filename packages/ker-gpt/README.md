# ker_gpt

Pure Ker inference for GPT-2 124M and an end-to-end, two-layer NanoGPT
training example. The GPT-2 kernel loads 148 trained tensors from safetensors
ranges and keeps them on the GPU in one device session. It reuses the block
kernel across all 12 layers and projects only the last position to the
50,257-token vocabulary. Generation uses a 64-token causal context with
absolute positions and runs a fresh forward pass per token.

## Run GPT-2 on Apple Silicon

Build the release Ker compiler first with `cargo build --release --bin ker`.
The Python verifier uses `uv`, PyTorch and Hugging Face. It fetches the pinned
GPT-2 snapshot if needed, builds the Metal plugin if needed and stages the
package with digest-pinned plugin and manifest paths in a temporary directory.

```sh
uv run --python 3.12 --script packages/ker-gpt/scripts/fetch_gpt2.py \
  --weights-dir /tmp/ker-gpt2-weights \
  --prompt "The future of programming languages is" --max-new-tokens 20
```

Pass `--metal-plugin /path/to/libker_metal.dylib` to use an existing build.
The verifier compares the prompt IDs, top-five IDs and logits, greedy
generated IDs and text against the local PyTorch model. It also checks
Hugging Face tokenizer parity on contractions, punctuation, whitespace, newlines,
Unicode and end-of-text. The receipt contains kernel compile time, first forward
time, warm ms/token, peak RSS and host and device exit counters. Metal can
specialize graphs lazily, so first forward time is reported separately.

The executable's authority is `Console`, `Clock`, `Args`, `ReadDir` and
`Device`. The package has no native dependencies or dependency grants.
The Metal plugin itself is a pinned native device backend.

## Train NanoGPT

```sh
uv run --python 3.12 --script packages/ker-gpt/scripts/fetch_gpt2.py --train metal
uv run --python 3.12 --script packages/ker-gpt/scripts/fetch_gpt2.py --train reference
```

Training uses eight 16-token windows from Shakespeare's first sonnet,
two layers, four heads, width 64, and a tied 64-token embedding and head.
A fused kernel differentiates the entire model and applies AdamW to the
parameters and both moment buffers. Each step donates those three resident
buffers. The program prints all 50 losses, measures ms/step and requires the
last loss to be less than half the first.

## Hermetic CI

```sh
KER_MEM_LIMIT_MB=1024 cargo test --no-fail-fast --test v12_ker_nn_gpt
```

The tests synthesize a tiny two-layer checkpoint and exercise eval, native
ASan and the reference device. macOS also runs Metal if the dylib is present
at `plugins/build/libker_metal.dylib` and the host has a Metal GPU. Set
`KER_NN_GPT_METAL_PLUGIN` to require verification with a specific dylib.
The training test checks the first three Metal losses against the reference
losses with absolute tolerance `1e-4`.
