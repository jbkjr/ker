# The Ker Book

This book explains Ker as a whole: the ideas it is built on, how to use them on real tasks, and how they compare to the languages you already know. It sits between the [tutorial](../../TUTORIAL.md), which teaches the syntax in five short sections, and the [reference chapters](../reference/), which specify each subsystem in full.

Every fenced `ker` code block in this book is a complete program. CI (`tests/v10_docs_and_book.rs`) checks that each one type-checks, is canonically formatted, passes its tests, and prints the same output on the reference evaluator and as a native binary built with AddressSanitizer and UndefinedBehaviorSanitizer, with every byte of heap memory freed at exit. Blocks marked `ker,compile_fail` are programs that must be rejected, and CI checks that they are. Output shown in `text` blocks was produced by Ker 1.0 / 1.1, with `...` marking where a long line or output (a digest, a trace) was cut; CI does not compare `text` blocks, only the programs. You can run the same checks yourself:

```sh
ker doc --test docs/book/00-how-to-think-in-ker.md
```

## Chapters

| Chapter | What it covers |
|---|---|
| [0. How to Think in Ker](00-how-to-think-in-ker.md) | The thesis ("nothing ambient") and its five primitives; Law Zero; `total fn`; value semantics with in-place reuse; effects and handlers. |
| [1. Cookbook](01-cookbook.md) | Five end-to-end recipes: a JSON/CSV command-line tool, confined file I/O and `ker audit`, deterministic tests and replay, multi-core work and contained failures, tensors with gradients and the Python bridge. |
| [2. Coming from Python](02-coming-from-python.md) | What carries over, what changes (static types, checked integers, no aliasing, effects instead of mocks, shapes as types), and what Python still does better. |
| [3. Coming from Rust](03-coming-from-rust.md) | Value semantics vs the borrow checker, `Throw` and `?` vs `Result`, effects vs traits and `async`, `total fn` vs `unwrap`, builds that never run dependency code, and where Rust still wins. |
| [4. Coming from Haskell](04-coming-from-haskell.md) | Strictness and reference counting vs laziness and GC, handlers vs monad transformers, executable laws, index sets vs `DataKinds`, and what Ker leaves out on purpose. |

## Reading paths

**The 15-minute tour.** Read the showcase in the [repository README](../../README.md#ker), then [How to Think in Ker](00-how-to-think-in-ker.md) sections 1 and 5, then [Recipe 1](01-cookbook.md#recipe-1-a-command-line-tool-over-json-and-csv). If you know Python, Rust or Haskell, skim the matching "Coming from" chapter's first section.

**Numerical computing and machine learning.**

1. [How to Think in Ker](00-how-to-think-in-ker.md), section 2 (how floats compare) and section 4 (in-place updates).
2. [Coming from Python](02-coming-from-python.md), section 3 (shapes as types and the NumPy bridge).
3. [Recipe 5](01-cookbook.md#recipe-5-tensors-gradients-and-the-python-bridge): tensors, `ad::grad`, `@kernel` export to StableHLO, and DLPack.
4. [Reference chapter 5](../reference/05-tensors-and-ad.md): index sets, comprehensions, reductions, automatic differentiation, kernels, numerical backends and the DLPack contract.
5. [Reference chapter 6](../reference/06-hardware-acceleration.md): hardware acceleration (`std::device`), Apple Silicon Metal/MPSGraph and OpenXLA PJRT C-API v0 plugins, buffer donation, and SHA-256 plugin pinning.

**Systems and security.**

1. [How to Think in Ker](00-how-to-think-in-ker.md), sections 1, 4 and 5.
2. Recipes [2](01-cookbook.md#recipe-2-capability-confined-file-io), [3](01-cookbook.md#recipe-3-deterministic-testing-and-replay) and [4](01-cookbook.md#recipe-4-multi-core-work-contained-failures-shared-state): confined I/O and auditing, replay, isolates.
3. [Coming from Rust](03-coming-from-rust.md).
4. Reference chapters [2](../reference/02-memory-fbip-ffi.md) (memory, native effects, embedding in C and Python), [3](../reference/03-packages-and-tools.md) (packages, `ker.caps`, the test cache, tools) and [4](../reference/04-concurrency-and-stdlib.md) (concurrency, network, processes, record and replay, standard library).
5. [SECURITY_THREAT_MODEL.md](../../SECURITY_THREAT_MODEL.md): the threat classes (T1 to T6) that Ker's capability system and runtime are tested against.

## What Ker 1.1 does not include

So that nothing in this book reads as a promise it cannot keep:

- **No bundled CUDA / ROCm / TPU binaries.** Ker 1.1 adds scoped hardware acceleration (`std::device`) with a built-in `"reference"` CPU oracle, live Apple Silicon `libker_metal.dylib` (Metal/MPSGraph), and `libker_pjrt` speaking OpenXLA PJRT C-API v0 (CI-verified with `libker_pjrt_cpu_ref`). Standard CUDA, ROCm, and TPU PJRT providers work through `[device.*]` pinning in `ker.caps`, but their vendor binaries are not bundled in this repository.
- **No hosted package registry.** Dependencies come from local paths, local registry mirrors and vendored git checkouts.
- **No TLS or HTTP client in the standard library.** `Net` provides TCP to IP literals and `localhost`, with no name resolution.
- **No calls from Ker source into C.** C and Python can call Ker (`ker build --shared`), and packages can bundle C sources, but there is no foreign-function declaration syntax yet.
- **No reading of the process's command-line arguments** from a standalone Ker executable; `std::cli` parses an argument array you supply.
- **No higher-kinded types, multi-parameter traits or `dyn Trait`.**
