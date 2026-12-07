# Ker — Consequentialist Goal Hierarchy & Mechanical Execution Plan

## Terminal Goal ($G_0$)
Create **Ker** (`ker`, `.ker`): a real, compiled, memory-safe, capability-secure, AI-agent-native functional programming language whose v0.1 demonstrates a strictly better practical Pareto point—clean enough to be "the Python of FP" on Day 1, rigorous enough for mathematicians and AI agents verifying large systems, and fast enough to compile immutable code to in-place native ARM64 machine code.

---

## Objective Hierarchy & Instrumental Justification

| ID | Objective | Why it is instrumentally necessary for $G_0$ | Hard Verification Metric |
|---|---|---|---|
| **$O_1$** | **Low Floor, High Ceiling ("Python of FP")** | Adoption fails if Day-1 code requires monad tutorials or borrow-checker fights. Low-entropy, obvious syntax simultaneously lowers human learning cost *and* LLM token/error rates. | Day-1 scripts run with inferred types and zero imports; human diagnostics explain errors in plain English with hints; interactive `ker repl` works; `examples/00_hello.ker` readable on sight. |
| **$O_2$** | **Small Orthogonal Kernel, Graded Power (K1–K3)** | Resolves the false "simplicity vs. power" duality: one tiny kernel ($\lambda$ + ADTs/`match` + deep algebraic effect handlers + unified row polymorphism for records & effects) replaces 6 overlapping features (exceptions, state, DI, mocks, generators, async). Every surface construct desugars locally. | All 4 flagship programs (bank transactions, red-black tree, Bayesian sprinkler exact+MC inference, forward-mode `Dual` autodiff) typecheck, lower, and execute cleanly on one small core IR. |
| **$O_3$** | **Capability & Memory Security by Construction** | AI-authored and dependency-heavy codebases fail via ambient authority (supply-chain backdoors) and C-style memory/UB bugs. Pure-by-default rows make hidden I/O impossible; checked math + bounds checks + Perceus RC eliminate memory/UB CVEs. | Pure functions reject hidden `Console`/`FS`/`Rand`; `test`/`prop` hermetic by typing; pure erasable contracts; `ker audit` emits complete capability manifest; Clang ASan + UBSan clean; **Daybreak Blue** red-team findings patched & regression-tested. |
| **$O_4$** | **Native C-Tier Speed & Zero-Pause Memory (Perceus / FBIP)** | FP loses mainstream adoption when immutability costs 5–20× allocation overhead or GC pauses. Perceus refcounting + in-place reuse gives immutable semantics with in-place mutation when uniquely owned, plus evidence-passing direct effects with zero continuation allocation. | Unique `reverse(N)` = `N` reuses, **0 fresh cons allocations** (vs `N` with `--no-reuse`); aliased `reverse(N)` = `0` reuses; shared-suffix reuses exact unique prefix; IR ownership verifier passes; honest benchmarks vs handwritten C and Python. |
| **$O_5$** | **AI-Agent-Native Compiler Protocol** | In an AI-coding era, the winning language maximizes *verification precision per token* and turns the compiler into a structured steering/synthesis oracle for agents. | `check --json` (versioned schema, SHA-256 source digest, spans, repair edits, match witnesses), `?hole` ranked synthesis candidates, `iface`, `query`, alpha-equivalent `hash`/`graph`, canonical idempotent `fmt`, seeded shrinking `prop` tests with replay. |

---

## Instrumental Dependency Network (Ordered Mechanical Execution DAG)

```text
M0: Repo + Frozen Plan & Spec
 │
 ▼
M1: Frontend + Static/AI Engines + Frozen Core IR   [Builder: Claude Opus 5.5 xhigh]
 │  Exit gate: `cargo test` green; all 5 showcase programs parse, format idempotently,
 │  type/effect-check, hash, audit, query, synthesize `?holes`, and lower to frozen Core IR.
 │
 ├──────────────────────────────────────────────────┐
 ▼                                                  ▼
M2A: Reference Evaluator, CLI, REPL & Examples     M2B: Native C11 Backend, Perceus/FBIP & Benches
 [Builder: Claude Opus 5.5 xhigh]                   [Builder: GPT-6.2 Sol xhigh]
 Owns: eval.rs, repl.rs, cli.rs, main.rs,           Owns: src/native/*, benches/*,
       examples/*.ker, tests/eval_and_cli.rs              tests/native_gates.rs
 Exit gate: full multi-shot effects (Bayesian       Exit gate: Unique reverse = 0 fresh cons allocs;
 enumerate), stateful handlers, Dual AD, contracts  Shared = 0 reuses; Shared-suffix = exact prefix;
 with blame, shrinking prop tests, full CLI & REPL  Direct & Abort effects; IR verifier; ASan+UBSan
                                                    clean; C vs Ker vs Python benchmarks recorded.
 └───────────────────────┬──────────────────────────┘
                         ▼
M3: Integration & Cross-Backend Differential Gate   [Chair: Neon + Builders]
 │  Exit gate: CLI wired to native backend; Evaluator == Native on values, faults,
 │  nested handlers, and traces; all 6 release gates pass cleanly.
 │
 ▼
M4: Adversarial Security Red-Team & Hardening       [Auditor: Daybreak Blue xhigh -> Patcher]
 │  Attack surfaces: (1) Capability/effect escapes, (2) C11 codegen/runtime memory/UB/injection,
 │  (3) Compiler/CLI/sandbox surface.
 │  Exit gate: Every verified vulnerability patched with permanent regression tests + ASan/UBSan green.
 │
 ▼
M5: Final End-to-End Audit & Plain-English Walkthrough [Chair: Neon]
    Exit gate: Zero failing tests, honest benchmark summary, beginner walkthrough, GOAL_COMPLETE.
```

---

## Release Gates (Non-Negotiable Definition of Done)

1. **Unique & Shared FBIP Gate:** Length-`N` unique list reversal performs `N` cons reuses and `0` fresh cons allocations (`--no-reuse` performs `N` fresh allocations); fully shared list performs `0` reuses; shared-suffix list reuses exactly the unique prefix; live heap bytes return to `0`.
2. **Handler Semantics Gate:** Evaluator and native backend agree on nested same-effect handlers, non-identity `return` clauses, outer ops called inside clauses, and aborts with live heap locals. Evaluator runs multi-shot Bayesian `enumerate` to exact posterior `0.3577` and deterministic `seeded(42)` rejection sampling. `--native-only` cleanly rejects multi-shot handlers with exact span.
3. **Performance Benchmark Gate:** Honest comparison of Ker native (with reuse), Ker `--no-reuse`, direct effect handlers, handwritten C (`-O3`), and Python 3 on checked outputs, separating compile time from kernel time, reporting compiler versions, input sizes, and medians.
4. **AI-Agent Protocol & Security Gate:** Independent JSON parse of `check --json`, applying a structured repair edit, stale-digest rejection, polymorphic `?hole` candidate ranking, `query` by type and effect, `audit` capability manifest, `hash` invariance under local rename vs sensitivity to dependency body change, idempotent `fmt`, and shrinking `prop` replay.
5. **Memory, Arithmetic & Sanitizer Gate:** Native fixtures pass under Clang `-fsanitize=address,undefined` (ASan + UBSan), including deep list destruction (no stack overflow), division by zero, `i64::MIN / -1`, integer overflow traps, and differential fuzzing vs evaluator.
6. **Red-Team Security Gate (Daybreak Blue):** Dedicated adversarial audit completed, every confirmed finding fixed, regression tests committed, full suite re-verified.

---

## v0.2+ Portable GPU & ML Framework Roadmap (Vendor-Agnostic)

Ker v0.1 proves pure functional forward-mode (`Dual`) and reverse-mode (effect-handler backprop) autodiff plus vectorized `Array[Float]` math. To grow into a flagship ML framework without NVIDIA/CUDA lock-in:
1. **Compile-time shape-typed tensors (`Tensor[Float, [Batch, D]]`):** Catch matmul/broadcast shape bugs at compile time.
2. **Portable GPU IR backend (no CUDA lock-in):** Lower pure tensor kernels to **StableHLO / MLIR** (targeting **NVIDIA CUDA, AMD ROCm/HIP, AWS Trainium via Neuron/PJRT, Google TPUs, and Apple Metal** via XLA/PJRT or IREE—same portability model as Futhark/JAX/Nx). Purity enables aggressive automatic kernel fusion (eliminating HBM round-trips, the primary LLM bottleneck) and Perceus-style automatic buffer donation.
3. **Zero-copy C-ABI FFI:** Expose `--shared` `.dylib`/`.so` builds to drop Ker directly into existing Python/PyTorch/JAX pipelines, and wrap vendor BLAS/FlashAttention/MLX kernels behind explicit typed capabilities.

