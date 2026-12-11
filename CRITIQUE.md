# Ker v1.2 — Design & Soundness Critique Brief

Ker is a strict, effect-typed, Perceus reference-counted language compiled to C11 from a zero-dependency Rust binary (macOS & Linux; Windows via WSL2). It is an **early public release** built to test whether algebraic effects, capability-pinned packages, static FBIP reuse, pragmatic totality checking, and shape-typed AD/devices can fit together cleanly in one small language.

This document is for functional programming and programming-language-theory practitioners who want to know **where the load-bearing design bets are** and **how to try to break them**. If you only have 10 minutes, please attack one of the five areas below.

## Quick repro setup

```sh
git clone https://github.com/jbkjr/ker.git
cd ker
cargo build --release
export PATH="$PWD/target/release:$PATH"
ker test examples/01_bank_effects.ker
ker run --native-only --asan --stats examples/05_reverse_fbip.ker
```

Full semantics and feature matrix: [jbkjr.me/ker/fp.html](https://jbkjr.me/ker/fp.html?lens=fp) (source: [`site/fp.html`](site/fp.html)) · Measured benchmarks including worst cases: [`BENCHMARKS.md`](BENCHMARKS.md).

---

## Five Design Bets We Want Challenged

### 1. Row-polymorphic effects, four declared op kinds, compiler-inserted `Mask[L]`, and `OneShot[e]`
- **What we did:** Function types are `(A) -> B ! {E1, E2 | e}`. Operation kinds (`fun`, `ctl`, `multi`, `-> Never`) are declared on the `effect`, not inferred, so the backend selects calling conventions per operation (direct/evidence call for tail-resumptive ops, heap tape for pure-postlude non-tail `ctl`, heap continuation for `multi`). Generic higher-order functions get compiler-inserted `Mask[L]` so an internal handler cannot accidentally capture a callback's polymorphic `e` (see [`site/snippets/15_mask_parametricity.ker`](site/snippets/15_mask_parametricity.ker)). `finally` blocks constrain the residual row with `OneShot[e]`.
- **Implementation:** `src/infer/`, `src/lower_lir.rs`, `docs/reference/01-surface-and-effects.md`, `docs/reference/02-memory-fbip-ffi.md`.
- **Questions for critics:**
  1. Are there polymorphic-callback, handler-forwarding, or rank-1 escape patterns where our `Mask[L]` insertion still mis-attributes an operation or rejects valid programs unnecessarily?
  2. Does declaring operation kinds up front buy enough predictability over Koka's inference (or Effekt's capability passing), or does it paint libraries into an awkward corner?

### 2. Static call-site `@fbip(0)` on top of runtime Perceus RC
- **What we did:** All values are logically immutable; `var` desugars to local `State@x` and updates reuse unique (`rc == 1`) storage in place. Adding `@fbip(0)` turns zero-allocation reuse into a **static contract on both body and call sites**: the build fails (`E_FBIP`) if the body can allocate or if a caller cannot be shown to pass a uniquely owned argument. Removing `@fbip(0)` falls back to dynamic COW on shared values.
- **Known limitation:** Reuse currently fires reliably on direct match-and-rebuild (`examples/05_reverse_fbip.ker`: `adt_allocs=0, adt_reuses=10000`), while rebalancing through helper functions in our red-black tree benchmark still allocates heavily (`BENCHMARKS.md` §6: `adt_reuses=50000` vs `adt_allocs=1592641`, 28 ms vs Rust `BTreeSet` 3.125 ms).
- **Implementation:** `src/lower/`, `src/c_emit_v2.rs`, `runtime/runtime_v2.c`.
- **Questions for critics:**
  1. Is a static call-site uniqueness obligation on `@fbip(0)` a sweet spot between Koka's dynamic Perceus reuse and Clean/Rust ownership, or does it break composability in larger codebases?
  2. What minimal interprocedural reuse / borrow analysis would close the red-black tree gap without turning Ker into full borrow-checked Rust?

### 3. Law Zero (`Ord : Eq`, total floats) + small interval abstract interpreter for `total fn`
- **What we did:** `==` and `<` agree with `cmp` for all built-in and derived instances (`Float` uses NumPy total order; IEEE equality/comparisons live under `float::ieee_*`, and `-0.0 == 0.0` with five explicit bit/sign observers). `total fn` checks structural/bounded termination and discharges domain preconditions (`requires`, non-zero divisors, array bounds) using a small interval/linear-arithmetic abstract interpreter (no SMT, no proof terms). Proved checks are erased by default, and `--contracts=verify-proved` re-checks every proved fact at runtime, aborting with `E_PROVER_SOUNDNESS_BUG` on any disagreement. Checked `Int` overflow traps in every build (`may_overflow` reported by `ker audit`).
- **Known limitations:** Hand-written `Eq`/`Ord` impls are trusted, not verified, in v1.2; `law` blocks are property-tested (100 seeded cases, shrunk) against concrete impls only (none is proved; `LawStatus::Proved` is reserved); `total fn` vouches for named callees, not arbitrary function-typed arguments.
- **Implementation:** `src/contracts/`, `src/totality.rs`, `src/tools.rs`, `src/proptest.rs`.
- **Questions for critics:**
  1. Can you construct a program where `--contracts=verify-proved` fires `E_PROVER_SOUNDNESS_BUG`?
  2. Is Law Zero worth the surprise for numeric programmers (especially `-0.0 == 0.0` vs `1.0 / x`), and should `Eq`/`Ord` ship with mandatory executable `law`s by default?

### 4. Supply-chain capabilities, confused-deputy call-chain scoping, and `extern "C"` / `trust.ker`
- **What we did:** `ker.toml` has no build scripts or macros; dependencies get zero host authority unless granted by source-tree SHA-256 in `ker.caps`. Scoped grants (`read_dirs`, `write_dirs`, `net_hosts`, `env_vars`) are intersected across every restricted package on the call chain—both statically (per-chain specialization including top-level constants) and dynamically (across closures, function values, and user effects). C interop (`extern "C"`) carries non-erasable `Foreign` unless wrapped and digest-pinned in `trust.ker`; `packages/ker-http` isolates OpenSSL 3 behind a Sans-I/O memory-BIO shim audited against 18 forbidden OS symbols.
- **Implementation:** `src/pkg/caps.rs`, `src/pkg/scope.rs`, `src/extern_c.rs`, `packages/ker-http/`, `SECURITY_THREAT_MODEL.md`.
- **Questions for critics:**
  1. Can a restricted dependency launder authority through closures, trait objects/methods, effect handlers, generics, or `trust.ker` wrappers?
  2. Is per-call-chain intersection too restrictive (or too surprising) for realistic middleware/logging libraries compared to object-capability passing?

### 5. Dex-style `Fin[n]` index sets, compile-time AD, and scoped `std::device` donation
- **What we did:** `Tensor[T, Ix]` tracks shapes via `Fin[n]`, derived index types, tuples, and scoped `tensor::sized` openers (first-class opener aliasing rejected). `ad::grad` / `ad::value_and_grad` are graph-to-graph transforms preserving F32/F16/BF16 dtypes. `std::device` opens a skolem-scoped `Device[d]` / `DeviceTensor[T, S, d]` (`!Send`, `OneShot`, banned in `@exact` and `trust.ker`) over a SHA-256-pinned C11 plugin ABI (`libker_metal.dylib` / `libker_pjrt`) with explicit `device::donate` and synchronous 64-bit bounds guards.
- **Implementation:** `src/tensor/`, `runtime/ker_accel_abi.h`, `runtime/rt_device.c`, `plugins/`, `docs/reference/05-tensors-and-ad.md`, `docs/reference/06-hardware-acceleration.md`.
- **Questions for critics:**
  1. Are there skolem-escape routes for `Device[d]` or `tensor::sized` index sets through closures, mutable `var`s, or effect handlers?
  2. Does splitting pure CPU `Tensor` from scoped `DeviceTensor` strike the right balance, or does it force too much code duplication between host and accelerator kernels?

---

## How this was built (up front)
Ker v1.2 was designed and directed by Jack Koch (`jack@jbkjr.me`) using an intensive multi-agent AI engineering and adversarial cross-family review workflow (evaluator vs. native ASan/UBSan parity, differential fuzzing, and threat-model red-teaming). Please judge the language strictly on the compiler, semantics, tests, and benchmarks—and if you find a soundness hole, an ergonomic dead end, or a flawed premise, open an issue or email `jack@jbkjr.me`.
