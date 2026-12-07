# Ker — Mechanical Swarm Runbook (`/goal` Execution Sequence)

This document operationalizes the consequentialist goal hierarchy in `PLAN.md` into an ordered, self-contained sequence of swarm work units. Each stage lists:
- **Instrumental rationale** (which top-level objectives $O_1\text{–}O_5$ it advances and why earlier stages must precede it),
- **Exclusive file ownership** (enabling safe parallel fan-out with zero merge conflicts),
- **Concrete acceptance gate** (machine-checkable pass/fail criteria — no vibes, only verified outputs).

---

## Causal Value Chain (Why This Exact Order)

1. **Why M1 must precede everything else:** Both the Rust reference evaluator (M2A) and the native C11/Perceus backend (M2B) execute the exact same monomorphized ANF intermediate representation (`src/core_ir.rs`) and emit diagnostics via `src/diag.rs`. Freezing `core_ir.rs` and `src/native/mod.rs` first eliminates interface drift and lets M2A and M2B execute simultaneously at full speed.
2. **Why M2A (Evaluator + CLI + Examples) and M2B (Native Perceus/FBIP + C11) run in parallel:**
   - M2A defines the *semantic oracle* (exact observable behavior, including general multi-shot effect handlers like Bayesian exact enumeration, checked arithmetic, and contract blame) and delivers $O_1$ ("Python of FP" REPL + examples) and $O_5$ (CLI agent protocol).
   - M2B delivers $O_4$ (C-tier native speed, Perceus refcounting + in-place reuse, zero-continuation tail-resumptive effects, and honest benchmarks vs. C and Python).
   - Disjoint ownership (`eval/repl/cli/examples` vs. `src/native/*` + `benches/*`) prevents merge conflicts.
3. **Why M3 (Cross-Backend Differential Verification) precedes M4 (Security Red-Team):** Before adversarial testing, the reference evaluator and native compiler must agree on values, traps, nested handlers, and memory accounting under ASan + UBSan.
4. **Why M4 (Daybreak Blue Adversarial Red-Team) precedes M5 (Ship):** Capability security ($O_3$) and memory safety in a C-targeting compiler cannot be asserted by construction alone; they must survive targeted attempts to break effect isolation, Perceus reuse soundness, C codegen escaping, and CLI boundaries.

---

## Stage Cards (Drop-In Mechanical Sequence)

### Stage M1 — Frontend, Type/Effect/Totality Checker, AI Engines & Frozen Core IR
- **Assigned role:** Frontend & Type Systems Builder (`Claude Opus 5.5`, effort `xhigh`)
- **Objectives served:** $O_1, O_2, O_3, O_5$ (plus IR foundation for $O_4$)
- **Exclusive ownership:** `Cargo.toml`, `DESIGN.md`, `src/{lib,sha256,span,diag,lexer,ast,parser,fmt,resolve,hash,types,infer,core_ir,lower}.rs`, frozen stubs `src/{main,eval,repl,cli}.rs` and `src/native/mod.rs`, `tests/frontend.rs`
- **Hard gate:**
  - `cargo test` passes with 0 warnings, 0 external crates.
  - NIST SHA-256 vectors pass.
  - All 5 flagship programs (Bank effects, Red-Black Tree, Bayesian Sprinkler, Forward-mode `Dual` AD, List `reverse` + `?hole`) parse, format idempotently (`fmt(fmt(x)) == fmt(x)`), preserve comments and canonical hashes across `fmt`, type/effect-check, and lower to valid monomorphized `core_ir::Program`.
  - Negative security/safety gates pass: pure fn rejects `Console`/`FS`/`Rand`; non-exhaustive `match` produces concrete witness pattern; impure contract rejected; non-hermetic `test` rejected; handling `Div` rejected; `Int / Int` emits beginner `quot` hint; `?hole` ranks in-scope candidates in JSON; `hash` invariant under local rename and sensitive to dependency body edit; `audit` and `query` return exact results.

### Stage M2A — Reference Evaluator, AI-Agent CLI, REPL & Showcase Examples (Parallel with M2B)
- **Assigned role:** Evaluator, CLI & Developer Experience Builder (`Claude Opus 5.5`, effort `xhigh`)
- **Objectives served:** $O_1, O_2, O_3, O_5$
- **Exclusive ownership:** `src/eval.rs`, `src/repl.rs`, `src/cli.rs`, `src/main.rs`, `examples/*.ker`, `tests/eval_and_cli.rs`
- **Hard gate:**
  - Explicit-stack delimited-continuation evaluator runs all 5 flagship programs including multi-shot Bayesian `enumerate` (exact posterior `0.3577` within `0.0001`), deterministic `seeded(42)` Monte Carlo sampling, `leaky` vs. `atomic` bank transactions, `Dual` autodiff (`deriv(cubic, 2.0) == 8.0`), and Red-Black Tree `prop` tests with shrinking & replay command.
  - Every CLI verb works end-to-end: `check [--json]`, `run`, `build`, `test [--seed --json]`, `fmt [--check]`, `audit [--json]`, `iface`, `query [--json]`, `hash [--json]`, `graph [--json]`, `repl`.
  - End-to-end JSON protocol tests verify independent JSON parsing, applying a structured repair edit, rejecting a stale source digest, polymorphic `?hole` synthesis, and `audit` security manifests.

### Stage M2B — Perceus/FBIP Native C11 Backend, IR Ownership Verifier & Benchmarks (Parallel with M2A)
- **Assigned role:** Systems Compiler & Runtime Builder (`GPT-6.2 Sol`, effort `xhigh`)
- **Objectives served:** $O_3, O_4$
- **Exclusive ownership:** `src/native/{mod,effect_pass,perceus,verify_ir,runtime_c,c_emit}.rs`, `benches/*`, `tests/native_gates.rs`
- **Hard gate:**
  - Effect ABI classifier lowers tail-resumptive handlers to direct evidence-passing C calls (0 continuation allocations), aborting handlers to unwinding `Abort` with proper RC drops, and rejects multi-shot/general handlers under `--native-only` with exact source span.
  - Perceus RC + reuse pass + `verify_ir` ownership checker verified on:
    - Unique list `reverse(N)`: `N` cons reuses, **0 fresh cons allocations** (`--no-reuse`: `N` fresh allocations), live heap bytes return to `0`.
    - Fully shared list `reverse(N)`: `0` reuses, `N` fresh cons allocations, both input and output verified intact.
    - Shared-suffix list: reuses **exact** unique prefix length.
  - All native fixtures pass under Clang `-fsanitize=address,undefined` (ASan + UBSan), including deep list destruction (`N = 100_000` without stack overflow), `i64::MIN / -1`, division by zero, and checked integer overflow traps.
  - Benchmark suite compares Ker native (reuse), Ker `--no-reuse`, direct effect handlers, handwritten C (`-O3`), and Python 3 on checked outputs, reporting compiler versions, flags, input sizes, warmups, and medians.

### Stage M3 — Cross-Backend Integration & Differential Parity Gate
- **Assigned role:** Integration Coordinator (`Neon` + targeted builder fixes if needed)
- **Objectives served:** $O_2, O_3, O_4, O_5$
- **Hard gate:**
  - `ker build` and `ker run --native` work end-to-end via CLI.
  - Evaluator and native C11 backend agree identically on values, traps/faults, nested same-effect handlers, non-identity `return` clauses, outer ops performed inside clauses, and aborts with live heap locals.
  - All 6 release gates in `PLAN.md` pass simultaneously (`cargo test`).

### Stage M4 — Adversarial Security Red-Team & Hardening
- **Assigned role:** Red-Team Auditor (`Daybreak Blue`, effort `xhigh`, `cyberAccessProgram: "daybreakBlue"`) → Patch Builder (`Opus`/`Sol`)
- **Objectives served:** $O_3$ (Cybersecurity & memory/capability soundness)
- **Attack scope:**
  1. **Capability escapes:** attempt to smuggle `FS`/`Console`/`Rand`/`Div` out of pure functions via closures, nested handlers, traits, contracts, or row unification edge cases.
  2. **Memory/UB/C-codegen exploits:** craft hostile `.ker` programs to trigger UAF, double-free, OOB array/string access, refcount overflow, deep-drop stack overflow, C UB, or C syntax/identifier/string injection.
  3. **Compiler/CLI/sandbox exploits:** craft hostile paths, filenames, flags, or pathological inputs to test `clang` invocation safety, `FS` handling, JSON escaping, or resource exhaustion.
- **Hard gate:**
  - Every confirmed vulnerability is patched cleanly with permanent regression tests in `tests/security_regressions.rs`.
  - Full `cargo test` + Clang ASan/UBSan suite re-passes cleanly after hardening.

### Stage M5 — Final Audit, Honest Benchmarks & Beginner Walkthrough
- **Assigned role:** Council Chair (`Neon`)
- **Objectives served:** $O_1\text{–}O_5 \to G_0$
- **Hard gate:**
  - Re-run every CLI demo, `cargo test`, ASan/UBSan gate, `ker fmt --check`, `ker audit`, and benchmark harness from clean state.
  - Verify all claims in `TUTORIAL.md`, `DESIGN.md`, and final user report strictly match actual measured outputs.
  - Emit `<!-- GOAL_COMPLETE -->`.
