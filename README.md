# Ker

Ker is a small functional programming language. Version 0.1 has:

- **Inferred types and plain-English error messages.** Ordinary functions need no type annotations, and errors explain what went wrong and suggest a fix.
- **Pure by default.** A function can print, read files, use randomness or the clock only if its signature says so (for example `fn main() ! Console`). The checker rejects anything else, and `ker audit` lists exactly which capabilities each function uses.
- **Effect handlers.** One mechanism (`effect` + `handle`) covers exceptions, state, dependency injection, test doubles and probabilistic inference.
- **Two ways to run a program.** A reference interpreter (instant start, supports every feature) and a native compiler that emits C and builds it with `clang -O3`. The native backend uses reference counting with in-place reuse: when a list or tree has only one owner, "copying" it actually updates the existing memory.
- **Tooling for programs and agents.** Machine-readable diagnostics, typed holes (`?name`) that report the expected type and candidate fills, type-based search, content hashes and a canonical formatter.

It is written in Rust with no external crates.

## Build and quick start

Requires Rust (stable) and, for native builds, `clang`.

```sh
cargo build --release
alias ker="$PWD/target/release/ker"     # or put target/release on PATH

ker run examples/00_hello.ker                   # run with the interpreter
ker run --native examples/05_reverse_fbip.ker   # compile to C, then run
ker run --native --stats examples/05_reverse_fbip.ker   # also print allocation counters
ker build -o hello examples/00_hello.ker        # produce a standalone executable
ker test examples/02_red_black_fbip.ker         # run `test` and `prop` blocks
ker repl                                        # interactive session
```

Other commands:

| Command | What it does |
|---|---|
| `ker check FILE` | Type- and effect-check without running. |
| `ker check --json FILE` | The same, as versioned JSON: diagnostics, spans, suggested repairs and typed holes. |
| `ker audit FILE` | Capability manifest: which effects each function uses, with the call chain that brings each one in. |
| `ker iface FILE` | Signatures only (inferred types, effects, contracts). |
| `ker query '(List[Int], Int) -> Int' FILE` | Find functions by type; `ker query 'exact ! {}' FILE` finds pure functions. |
| `ker hash FILE` | Content digest of every definition (unchanged by renaming local variables). |
| `ker fmt [--check\|--write] FILE` | Canonical formatting. |
| `ker graph FILE`, `ker ir FILE` | Dependency graph; the intermediate representation. |

Exit codes: 0 success, 1 errors or failed tests, 2 usage or I/O error, 3 runtime trap (interpreter and native executables alike).

Start with [TUTORIAL.md](TUTORIAL.md) for the language itself.

## Examples

All nine pass `ker check`, `ker fmt --check` and `ker test`.

| File | Shows | Tests | `ker run` | `--native-only` |
|---|---|---|---|---|
| `00_hello.ker` | Inferred types, pipelines, data types, exhaustive `match` | 1 | exit 0 | same output |
| `01_bank_effects.ker` | Effects, test doubles via handlers, rollback depends on handler order | 1 | exit 0 | same output |
| `02_red_black_fbip.ker` | Red-black tree, contracts, property tests, in-place rotations | 2 | exit 0 | same output |
| `03_bayesian_inference.ker` | One model, two inference handlers (exact enumeration and seeded Monte Carlo) | 2 | exit 0 | not supported (see below) |
| `04_autodiff.ker` | Forward-mode differentiation through one generic function | 1 | exit 0 | same output |
| `05_reverse_fbip.ker` | List reversal that reuses every cell in place | 2 | exit 0 | same output |
| `06_typed_hole_demo.ker` | A typed hole; run `ker check --json` on it | 0 | exit 1 (no `main`, by design) | — |
| `07_security_audit.ker` | Capabilities, a sandboxed file-system handler, `ker audit` | 1 | exit 0 | same output |
| `08_reverse_ad_ml.ker` | Reverse-mode differentiation (backpropagation) as an effect handler; fits a line | 2 | exit 0 | same output |

"Same output" means `ker run --native-only` printed byte-for-byte the same stdout as the interpreter. The native backend does not support multi-shot handlers (a continuation resumed more than once). Example 03's `flip` clause is one, so `--native` and `--native-only` stop with `E_NATIVE_UNSUPPORTED`; run it with the interpreter (the default), or pass `--native --allow-eval-fallback` to fall back to the interpreter explicitly.

## Benchmarks

Measured on 2026-12-07 on an Apple-silicon Mac (arm64, macOS 27.2.1), Apple clang 21.0.0, rustc 1.100.1, Python 3.15.2, with `python3 benches/run_benchmarks.py --ker target/release/ker`. Every implementation computes the same checksum, and the harness checks it.

### Time per operation

| Workload | Ker native, reuse on | Ker native, `--no-reuse` | Handwritten C11 `-O3` | Python 3 |
|---|---|---|---|---|
| Reverse a 100,000-element linked list | 0.12 ms | 0.72 ms | **0.093 ms** (in place, pointer rewiring)<br>0.36 ms (allocating a new list) | 4.49 ms (linked list of tuples)<br>0.17 ms (`list[::-1]` on an array) |
| 1,000,000 steps of a state effect (C: a function updating a struct field) | 2.2 ms | 2.4 ms | **0.705 ms** | 37.1 ms |

How these were measured:

- **Ker:** the program times its own kernel with `now_ms()` (1 ms resolution) over 50 reversals or 10 loops, and the table divides by that count. The harness run reported 6 ms (reuse on) and 36 ms (`--no-reuse`) for 50 reversals, and 22 ms and 24 ms for 10 state loops. Fifteen further runs of the same binaries gave medians of 6 ms (range 6–7), 37 ms (35–44), 22 ms (21–25) and 22 ms (21–24).
- **C:** median of 50 (reversal) or 30 (state) timed repetitions with `clock_gettime`.
- **Python:** median of 25 (reversal) or 15 (state) repetitions with `time.perf_counter_ns`.

What this shows:

- **Handwritten C is faster on both workloads**: about 1.3× on in-place reversal and about 3× on the state loop. The C versions mutate memory directly and have no reference counts, overflow checks or effect machinery.
- In-place reuse makes Ker's reversal about 6× faster than the same Ker code with reuse turned off, and about 3× faster than C that allocates a fresh list.
- Reuse makes no difference to the state loop, which allocates nothing.
- Ker is about 17× (state loop) and 37× (linked-list reversal) faster than Python on the linked-list and loop versions. Python's built-in array reversal (`[::-1]`, 0.17 ms) operates on a contiguous array rather than a linked list, and Ker's in-place linked-list reversal (0.12 ms) still beats it slightly.

Whole-process wall time (median, including process start-up) and compile time are in the harness JSON. Compiling a benchmark to a native binary took 124–571 ms in this run, mostly in `clang`.

### Allocation counters

From `--stats` in the same run (`allocs` = fresh heap cells, `reuses` = cells updated in place):

| Benchmark | Reuse on | `--no-reuse` |
|---|---|---|
| Reverse a uniquely owned 100,000-element list | allocs=0, reuses=100000 | allocs=100000, reuses=0 |
| Reverse a 10,000-element list that is still referenced elsewhere | allocs=10000, reuses=0 | allocs=10000, reuses=0 |
| Reverse a list whose first 6,000 cells are unique and last 4,000 are shared | allocs=4000, reuses=6000 | allocs=10000, reuses=0 |
| 54 reversals of a 100,000-element list (whole program) | allocs=100011, reuses=5400000 | allocs=5500011, reuses=0 |
| 1,000,000-step state effect | continuation_allocs=0 | continuation_allocs=0 |

Every benchmark ends with `live_bytes=0`: all memory is freed. Shared cells are never reused, which is what keeps in-place updates invisible to the program.

Output of `ker run --native --stats examples/05_reverse_fbip.ker`:

```text
STATS label=unique_reverse_10000 allocs=0 adt_allocs=0 reuses=10000 adt_reuses=10000 frees=0 live_bytes=640000 continuation_allocs=0
sum = 50005000
STATS label=exit allocs=2 adt_allocs=0 reuses=10000 adt_reuses=10000 frees=10002 live_bytes=0 continuation_allocs=0
```

The first line is taken while the reversed list is still in use (640,000 bytes live); the last is at exit. With `--no-reuse` the same reversal reports `allocs=10000, reuses=0`.

## Security and testing

- **Effects are checked.** Functions are pure unless their signature lists effects. Tests must be hermetic: a `test` that uses `Rand`, `Clock` or `FS` without a handler is rejected at compile time. Contracts (`requires`, `ensures`, `assert`) must be pure.
- **Arithmetic is checked.** Integer overflow and division by zero stop the program with an error instead of wrapping, and array access is bounds-checked. This is exit code 3 under the interpreter and in native executables, and no `finally` clause runs. `/` is not defined on `Int`; use `quot` and `rem`.
- **The generated C is checked with sanitizers.** `--asan` builds with `-fsanitize=address,undefined`; the test suite runs examples 01, 02, 05 and 07 that way and requires identical output.
- **No external crates.** `Cargo.toml` has no dependencies.
- **Tests.** `cargo test` runs 196 tests, all passing, with zero compiler warnings:

| Suite | Tests |
|---|---|
| unit tests (`--lib`) | 19 |
| `frontend` (parsing, types, effects, diagnostics) | 51 |
| `eval_and_cli` (interpreter and command line) | 54 |
| `native_gates` (C backend, reference counting, reuse) | 25 |
| `differential` (interpreter and native output must match) | 10 |
| `security_regressions` (fixes for review findings) | 37 |
| **Total** | **196** |

## Documents

- [TUTORIAL.md](TUTORIAL.md): the language in four layers, starting from Python-like basics.
- [DESIGN.md](DESIGN.md): syntax, type and effect system, the intermediate representation, the native backend, the agent protocol, and known limitations of v0.1.
- [PLAN.md](PLAN.md): goals, milestones, and the v0.2+ roadmap for portable GPU and accelerator support (lowering pure tensor code to StableHLO/MLIR and running it through XLA/PJRT or IREE on NVIDIA, AMD, AWS Trainium, Google TPU and Apple hardware). None of that exists yet.
- [SECURITY_THREAT_MODEL.md](SECURITY_THREAT_MODEL.md): what the capability system does and does not protect against.
- [REVIEW_FINDINGS.md](REVIEW_FINDINGS.md): findings from the security review and how each was fixed.
- [SWARM_RUNBOOK.md](SWARM_RUNBOOK.md): the staged build plan used to develop v0.1.

## Known limitations

From [DESIGN.md §10](DESIGN.md): no pattern parameters in function heads, no effect subsumption past labels, no user-defined `Show`/`Eq`/`Ord` instances, and 64-bit integers only (no bignums). The native backend does not support handlers that resume more than once or in non-tail position.
