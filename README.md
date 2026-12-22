# Ker

> **Status:** Early public release (`v1.2`), dual-licensed under **MIT OR Apache-2.0**, supporting **macOS and Linux** (Windows via WSL2). Website: **[jbkjr.me/ker](https://jbkjr.me/ker/)** · Looking to critique or break the language design? Start with **[CRITIQUE.md](CRITIQUE.md)** or join **[GitHub Discussions](https://github.com/jbkjr/ker/discussions)**.

Ker is a statically typed, capability-secure functional programming language built around one rule: nothing ambient. Every side effect, error, and contract a function relies on appears in its signature, while all data is immutable and updated in place by Perceus reference counting when uniquely owned. It ships as a single zero-dependency Rust binary with an instant-start reference evaluator and an ahead-of-time C11 native compiler (`clang`), combining Python-shaped everyday syntax with algebraic effects, totality checking, shape-typed tensors, and capability-pinned hardware acceleration (`std::device`).

```ker
effect Pricing { price(item: String) -> Int }

/// Total cost in cents for a non-empty order. Pure except for `Pricing` and `Throw[String]`.
total fn checkout(items: Array[String], discount_pct: Int) -> Int ! {Pricing, Throw[String]}
  requires len(items) > 0 and discount_pct >= 0 and discount_pct <= 100
{
  var subtotal = 0
  for item in items {
    let cents = price(item)
    if cents < 0 { throw("unknown item: {item}") }
    subtotal += cents
  }
  floor_div(subtotal * (100 - discount_pct), 100)
}

fn with_catalog(catalog: Dict[String, Int], body: () -> a ! {Pricing | e}) -> a ! e {
  handle body() {
    price(item) => resume(catalog.get_or(item, -1)),
  }
}

fn quote(
  catalog: Dict[String, Int],
  items: Array[String],
  discount_pct: Int,
) -> Result[Int, String]
  requires len(items) > 0 and discount_pct >= 0 and discount_pct <= 100
{
  with with_catalog(catalog)
  with attempt()
  checkout(items, discount_pct)
}

test "checkout computes discounted total and rejects unknown items" {
  let catalog = ["book": 1200, "pen": 300]
  assert quote(catalog, ["book", "pen"], 10) == Ok(1350)
  assert quote(catalog, ["stapler"], 0) == Err("unknown item: stapler")
}

fn main() ! Console {
  let catalog = ["book": 1200, "pen": 300]
  match quote(catalog, ["book", "pen"], 10) {
    Ok(cents) => println("total: ${floor_div(cents, 100)}.{cents % 100:02d}"),
    Err(msg) => println("error: {msg}"),
  }
}
```

Running this program prints `total: $13.50` identically on the evaluator and as a native binary built with AddressSanitizer and UndefinedBehaviorSanitizer (`live_bytes=0`), and its `test` block runs hermetically with no mocks or globals.

## Quick start

Supported platforms: **macOS and Linux** (Windows via WSL2). Requires stable Rust (zero external crates in `Cargo.toml`), Python 3 (for the interactive course checker), and `clang` for native builds.

```sh
git clone https://github.com/jbkjr/ker.git
cd ker
cargo build
alias ker="$PWD/target/debug/ker"     # or `cargo build --release` and put target/release on PATH

ker check examples/01_bank_effects.ker
ker test examples/02_red_black_fbip.ker
ker run examples/00_hello.ker
ker run --native examples/05_reverse_fbip.ker
ker build --release -o hello examples/00_hello.ker
ker doc --test README.md
ker repl
ker audit examples/07_security_audit.ker
ker new my_app
```

Common commands:

| Command | Purpose |
|---|---|
| `ker check [--json] [--strict] [--perf] PATH` | Type-, effect-, and contract-check a file or package; `--perf` reports reuse, loop-copy, TCO, and handler-capture advisories. |
| `ker test [--seed N] [--samples N] PATH` | Run hermetic unit tests, shrinking property tests, executable `law`s, and uncached `itest`s (14-field test cache for packages). |
| `ker run [--eval\|--native] [--record\|--replay TRACE] PATH [-- ARGS...]` | Execute `main` on the evaluator or native C11 backend, or record/replay host effects (including `Args` and `Env`) as a digest-sealed `ker-trace/v2` trace. Everything after `--` reaches the program unchanged through `Args`. |
| `ker build [--release] [--asan] [--shared] [--emit-stablehlo] PATH` | Compile a standalone binary, a C/Python shared library (`--emit-header`, `--emit-python`), or validated StableHLO MLIR for `@kernel` functions. |
| `ker doc [--format md\|html] [--out DIR] PATH` | Render `///` API docs as Markdown or HTML; `ker doc --test PATH` runs fenced `ker` doctests in source or Markdown files. |
| `ker repl` | Interactive session preserving declarations, types, effects, and doc comments across inputs. |
| `ker audit [--json] PATH` | Print the compiler-verified capability manifest, call chains, totality/overflow facts, and foreign-trust summary. |
| `ker new NAME [--lib]` / `ker init` | Scaffold a declarative package (`ker.toml`, `src/`). |
| `ker fmt [--check\|--write] PATH` | Canonical source formatter. |
| `ker lsp` (`kerd`) / `ker mutate` / `ker query` / `ker hash` | Workspace-confined, check-only language server (`?hole` synthesis, references, signature help, semantic tokens, inlay hints), mutation testing, type/effect search, and three-tier content digests. |

Exit codes: `0` ok, `1` compile/test/unhandled-`Throw` error, `2` CLI usage or I/O error, `3` runtime trap (overflow, bounds, failed contract; traps skip `finally` and terminate cleanly on both backends).

## What is in v1.2 (and what is not)

### Included in v1.2

- **Effects and capabilities.** Functions are pure unless their signature lists effects after `!`. One mechanism (`effect`, `handle`, `with`, `ctl`, `multi`, `-> Never`, `finally` with `OneShot[e]`) covers typed errors (`Throw[e]`, `?`, `attempt`), state, generators, test doubles, probabilistic inference, and reverse-mode autodiff. Directory capabilities (`fs::open_read_dir`, `fs::open_write_dir`) are OS-confined beneath a root directory and cannot escape their scope.
- **Value semantics with Perceus in-place reuse.** Local `var`, `for`/`while`, and nested updates (`grid[i][j] = v`, `cfg.port = 8080`) never alias. When a heap value has a single owner, the native C11 backend updates it in place (including bounded cross-call small-helper inlining that drops 50,000-insert Okasaki red-black tree allocations to `50,001`—1.00002 nodes/key, `adt_reuses=854114`); `@fbip(0)` verifies zero fresh allocations at build time, and `ker check --perf` flags copy-on-write regressions.
- **Law Zero, checked arithmetic, and `total fn`.** Equality and ordering agree for every type (`Float` uses NumPy total order; IEEE comparisons live under `float::ieee_*`). 64-bit `Int` traps on overflow in every build (`std::bigint` for arbitrary precision). Marking a function `total fn` statically checks termination and domain preconditions (`requires`, guards, loop bounds). The contracts prover's 64-bit interval and difference-logic transfer functions are proved sound in Lean 4 ([`verification/ProverSoundness.lean`](verification/ProverSoundness.lean), 62 theorems, zero `sorry`s, standard axioms only) and cross-checked over 201 Z3 checks ([`scripts/verify_prover_bv.py`](scripts/verify_prover_bv.py)); the full Rust compiler, C11 runtime, and type system remain tested rather than formally proved.
- **Supply-chain-safe packages and tooling.** `ker.toml` is purely declarative (no build scripts, no macros, no network fetches during builds). Dependencies pin source-tree SHA-256 digests in `ker.lock` and receive zero host authority unless explicitly granted by digest in `ker.caps`. Every diagnostic, hole, audit, and build report supports the versioned JSON protocol v2.
- **Concurrency and standard library.** Deterministic `par_map` over pure functions, `isolate::run` for containing traps across threads, `Shared[a]` cells under the `Sync` effect, cooperative deterministic `task::group`, record/replay of host effects, and stdlib modules for `json`, `csv`, linear-time pure-Ker `regex`, `cli`, `bigint`, `time`, `process`, and TCP `Net`.
- **Tensors, compile-time AD, StableHLO export, and DLPack v1.0.** Pure `Tensor[T, Ix]` values with index sets (`Fin[n]`, `derive(Ix)`, tuples, and scoped `tensor::sized`), compile-time reverse-mode `ad::grad` / `ad::value_and_grad` (preserving F32/F16/BF16 as well as F64), `@exact` reproducibility guards, optional Apple Accelerate / OpenBLAS CPU backends, `@kernel` export to validated StableHLO MLIR, and a copy-by-default DLPack C-ABI / Python `ctypes` bridge (`ker build --shared`) for NumPy, PyTorch, and JAX.
- **Hardware acceleration (`std::device`, v1.1).** Zero-bloat C11 accelerator plugin ABI (`ker_accel_abi.h`, linked only when `Device` is used), scoped `Device[d]` / `DeviceTensor[T, S, d]` capabilities (skolem-checked, `!Send`, `OneShot`, banned in `@exact` and `trust.ker`), buffer donation (`device::donate`), synchronous 64-bit gather/scatter bounds guards with mandatory `2^32 + 1` open-time canary, SHA-256 `[device.*]` pinning in `ker.caps` verified by an `openat(O_NOFOLLOW)` loader that `dlopen`s only a private copy of the bytes it hashed, and Foreign TCB reporting in `ker audit`. Ships with the built-in `"reference"` CPU oracle, live Apple Silicon `libker_metal.dylib` (Metal / MPSGraph, F32/F16/BF16, `kDLMetal` DLPack v1.0 through the C runtime API), and `libker_pjrt` speaking OpenXLA PJRT C-API v0 (CI-verified via `libker_pjrt_cpu_ref`, compatible with standard CUDA, ROCm, TPU, and CPU PJRT providers).

New in v1.2:

- **Program arguments and environment.** The `Args` (`args()`) and `Env` (`env_var(name)`) effects give `main` its command line and environment on both backends. `ker run PATH -- ARGS...` passes arguments through byte for byte, `std::cli::parse_args` reads them, `cli::with_args` / `cli::with_env` / `env::with_vars` fake them in tests, and `ker-trace/v2` records and replays both. A dependency reads only the variables its `ker.caps` grant lists in `env_vars`.
- **No confused deputies.** `read_dirs`, `write_dirs`, `net_hosts` and `env_vars` scopes are checked against every restricted package on an operation's call chain, so a narrowly granted dependency cannot borrow a more trusted one's authority. The chain is tracked statically along direct calls (functions and the top-level constants they read are compiled once per chain) and dynamically through closures, function values and the program's own effects, so handing a trusted package a callback, or taking one from it, launders nothing. Spawned processes inherit only the variables every package on the chain lists.
- **SSRF-safe DNS and binary sockets.** `net::dial(host, port, public_only)` resolves a name once, classifies every address (IPv4-mapped and NAT64 forms included), connects only to an address it approved, and with `public_only = true` refuses loopback, private, link-local and multicast ranges. `net::read_bytes` / `net::write_bytes` carry arbitrary `Bytes`.
- **Calling C from Ker: `extern "C"`.** Packages declare C functions over their own `[native]` sources. The declared C header is authoritative (`E_EXTERN_SIG_MISMATCH` at build time), callers carry the non-erasable `Foreign` effect, and `ker audit` reports every symbol. `trust.ker` certifies a one-extern wrapper (taking and returning no functions) as `trusted pure` against its C symbol, its package's native digest and a source digest covering the wrapper and every same-package helper it reaches; a wrapper without `thread_safe = true` carries that in its type, so it reaches no other thread by any route.
- **Per-OS native packaging.** `[native.macos]` (with `frameworks` and subprocess-free `homebrew` prefixes) and `[native.linux]` subtables, a built-in `.pc` fallback when `pkg-config` is absent, and one native digest shared by both platforms.
- **Device DLPack from C and Python.** `ker build --shared` libraries that use a device export a session API and per-kernel entry points; `KerDeviceTensor` implements `__dlpack__` (copy by default, a read-only pinned `kDLMetal` view with `copy=False`) and `__dlpack_device__`.
- **HTTP and HTTPS: `packages/ker-http`.** An official companion package with a hardened HTTP/1.1 client and server in Ker and a memory-BIO OpenSSL 3 TLS shim (`[native.macos] homebrew = ["openssl@3"]`). Every connection goes through `net::dial`, redirects are off by default, and the `Transport` effect makes client code testable without a network.
- **Pure-Ker Transformers on Metal: `packages/ker-nn` & `packages/ker-gpt`.** `packages/ker-nn` is a zero-capability (`caps = []`) Sans-I/O library providing a streaming `.safetensors` parser, exact GPT-2 byte-level BPE tokenizer, and composable `@kernel`/AD Transformer layers (`gelu_new`, `layernorm`, causal attention, cross-entropy, AdamW) built on `tensor::permute`, `tensor::slice`, and little-endian `tensor::from_bytes`/`to_bytes`. `packages/ker-gpt` runs real GPT-2 124M inference on Apple Silicon Metal (`6.89 ms/tok`, `145.0 tok/s`, matching PyTorch top-5 logits within `4.58e-5`, zero Python, `live_bytes=0`, `device_live_bytes=0`) and trains a 2-layer NanoGPT with `ad::value_and_grad` + `device::donate` (`5.82 ms/step`, 150/150 buffer donations), benchmarked honestly against MLX and PyTorch MPS in [`BENCHMARKS.md`](BENCHMARKS.md) §9c.
- **Hardened `ker lsp` and editor extensions.** The language server never starts a process, reads disk only inside the workspace roots the editor authorized, bounds every frame and document, and versions its edits. It adds references, signature help, semantic tokens, inlay hints and incremental sync. Extensions for VS Code / Cursor ([`editors/vscode`](editors/vscode/README.md)) and Zed ([`editors/zed`](editors/zed/README.md), with the tree-sitter grammar in [`editors/tree-sitter-ker`](editors/tree-sitter-ker/README.md)) run it.

### Explicitly post-v1.2

- **Prebuilt CUDA / ROCm / TPU PJRT provider binaries.** `libker_pjrt` speaks OpenXLA PJRT C-API v0 and is CI-verified end-to-end via `libker_pjrt_cpu_ref`; external vendor PJRT providers (CUDA, ROCm, TPU) are brought and SHA-256-pinned by the user in `ker.caps` rather than bundled in this repository.
- **Hosted central package registry.** Dependencies resolve from local paths, local registry mirrors, and vendored git checkouts rather than a central hosted server.
- **Higher-kinded types, multi-parameter traits, and `dyn Trait`.** Omitted by design to keep inference, error messages, and monomorphized codegen predictable.

## Documentation

- **[Flagship demos (`demos/`)](demos/README.md)** — Three verified end-to-end runs: supply-chain and confused-deputy defense, a Metal GPU trainer served to Python over DLPack, and byte-identical time-travel replay (`python3 demos/run_all.py`).
- **[Interactive Ker Course (`course/`)](course/README.md)** — 20 hands-on Rustlings-style `.ker` exercises across 6 units with tiered hints, a zero-dependency local checker (`python3 course/check.py`), and CI-verified canonical solutions.
- **[TUTORIAL.md](TUTORIAL.md)** — Five-section walkthrough of everyday syntax, collections, local `var`, effects, contracts, `total fn`, and tests.
- **[The Ker Book](docs/book/README.md)** — Conceptual guide, five end-to-end recipes, and migration chapters:
  - [0. How to Think in Ker](docs/book/00-how-to-think-in-ker.md)
  - [1. Cookbook](docs/book/01-cookbook.md)
  - [2. Coming from Python](docs/book/02-coming-from-python.md)
  - [3. Coming from Rust](docs/book/03-coming-from-rust.md)
  - [4. Coming from Haskell](docs/book/04-coming-from-haskell.md)
- **Reference manual (`docs/reference/`)** — Subsystem specifications (every `ker` snippet verified in CI):
  - [Chapter 1: Surface, Values, Effects, and Contracts](docs/reference/01-surface-and-effects.md)
  - [Chapter 2: Memory, In-Place Reuse, and Native Embedding](docs/reference/02-memory-fbip-ffi.md)
  - [Chapter 3: Packages, Builds and Tools](docs/reference/03-packages-and-tools.md)
  - [Chapter 4: Concurrency and the Standard Library](docs/reference/04-concurrency-and-stdlib.md)
  - [Chapter 5: Tensors and Automatic Differentiation](docs/reference/05-tensors-and-ad.md)
  - [Chapter 6: Hardware Acceleration](docs/reference/06-hardware-acceleration.md)
- **Editor extensions (`editors/`)** — [VS Code and Cursor](editors/vscode/README.md), [Zed](editors/zed/README.md), and the [tree-sitter grammar](editors/tree-sitter-ker/README.md), all running `ker lsp`.
- **[BENCHMARKS.md](BENCHMARKS.md)** — Reproducible native, reuse, and worst-case aliased performance measurements.
- **[SECURITY_THREAT_MODEL.md](SECURITY_THREAT_MODEL.md)** — Threat classes T1–T6 covering capability isolation, memory safety, arithmetic/codegen safety, toolchain hardening, confused deputies, and FFI buffer boundaries.
- **[CRITIQUE.md](CRITIQUE.md)** — One-page design and soundness critique brief for functional-programming and compiler researchers.
- **[Website (`site/`)](https://jbkjr.me/ker/)** — Interactive overview, FP & language-design deep dive, course landing page, and verified benchmark tables.

## Provenance & License

Ker v1.2 was directed by John B. Koch Jr. (`jack@jbkjr.me`); LLM agents wrote the code and models from other families reviewed it adversarially (evaluator-vs-native ASan/UBSan parity, differential fuzzing, and threat-model audits; see [`REVIEW_FINDINGS.md`](REVIEW_FINDINGS.md)). The contracts prover's 64-bit interval and difference-logic arithmetic model is proved in Lean 4 ([`verification/ProverSoundness.lean`](verification/ProverSoundness.lean)) and checked in Z3 ([`scripts/verify_prover_bv.py`](scripts/verify_prover_bv.py)); the compiler, runtime, and type system as a whole are tested, not formally proved. Feedback, bug reports, and soundness counterexamples are welcome.

Dual-licensed under **[MIT](LICENSE-MIT)** or **[Apache-2.0](LICENSE-APACHE)** at your option.

## Examples

All ten programs under [`examples/`](examples/) pass `ker fmt --check` and `ker check`. The nine runnable examples (`00`–`05` and `07`–`09`) pass `ker test`. Stdout matches between `ker run --eval` and `ker run --native-only --asan --stats` after excluding the native `STATS` lines. The exit summary reports `live_bytes=0`.

| File | Demonstrates | Tests | Notes |
|---|---|---|---|
| [`examples/00_hello.ker`](examples/00_hello.ker) | Inferred types, pipelines, ADTs, exhaustive `match` | 1 | Eval == native + ASan |
| [`examples/01_bank_effects.ker`](examples/01_bank_effects.ker) | Effects, handler state, rollback controlled by handler order | 1 | Eval == native + ASan |
| [`examples/02_red_black_fbip.ker`](examples/02_red_black_fbip.ker) | Red-black tree, contracts, Law Zero `NaN` keys, property test, FBIP | 3 | Eval == native + ASan |
| [`examples/03_bayesian_inference.ker`](examples/03_bayesian_inference.ker) | One model, two handlers: exact `multi` enumeration and seeded Monte Carlo | 2 | Eval == native + ASan |
| [`examples/04_autodiff.ker`](examples/04_autodiff.ker) | Forward-mode AD via single-parameter traits and polymorphic literals | 2 | Eval == native + ASan |
| [`examples/05_reverse_fbip.ker`](examples/05_reverse_fbip.ker) | In-place list reversal with `--stats` reuse counters | 2 | Eval == native + ASan |
| [`examples/06_typed_hole_demo.ker`](examples/06_typed_hole_demo.ker) | Typed hole `?base_case` synthesis (`ker check --json`) | — | Intentional hole (no `main`) |
| [`examples/07_security_audit.ker`](examples/07_security_audit.ker) | Sandboxed in-memory FS handler and `ker audit` manifest | 1 | Eval == native + ASan |
| [`examples/08_reverse_ad_ml.ker`](examples/08_reverse_ad_ml.ker) | Reverse-mode backpropagation as a pure `ctl` effect handler | 2 | Eval == native + ASan |
| [`examples/09_v02a_showcase.ker`](examples/09_v02a_showcase.ker) | Structs, nested places, `Dict`/`SortedDict`, `Throw[Error]`, `finally` | 0 | Eval == native + ASan |
