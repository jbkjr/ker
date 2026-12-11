# ker_nn

Pure Ker building blocks for neural-network applications. The package uses
zero host capabilities and has no native dependencies.

- **Safetensors** decodes the eight-byte length prefix, checks the JSON
  header and indexes payload spans. `expect_span` verifies the requested
  dtype and exact shape. The caller supplies the header bytes and owns any
  stream or file access. `encode_safetensors` builds a small file entirely in
  memory from payloads such as `tensor::to_bytes(t)`.
- **Byte-level BPE** loads GPT-2 vocabulary and merges from strings. Its
  byte scanner handles JSON escapes and UTF-16 surrogate pairs. The
  vocabulary and merge dictionaries have hash indexes for expected linear
  construction time. Encoding uses GPT-2 contractions, Unicode letters
  and numbers, whitespace rules and the original byte alphabet. Decoding
  replaces invalid UTF-8 the same way as GPT-2.
- **Tensor ops** provide F32 Conv1D-layout linear layers, layer normalization,
  GELU, causal masks and scaled attention, the pre-norm residual and MLP
  stage, stable mean cross entropy and decoupled AdamW. Kernels supply the
  static QKV slices and attention head layout for their shape.

```sh
ker fmt --check packages/ker-nn
ker check --strict packages/ker-nn
ker audit packages/ker-nn
ker test --no-cache packages/ker-nn
```

`tests/v12_ker_nn_gpt.rs` also runs the same unit-test bodies through a
native ASan executable and checks that its live heap reaches zero.
