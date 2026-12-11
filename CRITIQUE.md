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

Full semantics and feature matrix: [jbkjr.me/ker/fp.html](https://jbkjr.me/ker/fp.html?lens=fp) (source: [`site/fp.html`](site/fp.html)) · Measured benchmarks including worst cases: [`BENCHMARKS.md`](BENCHMARKS.md) · Runnable end-to-end demos: [`demos/`](demos/README.md) · Public critique thread: [GitHub Discussions](https://github.com/jbkjr/ker/discussions).

---

## Five Design Bets I Want Challenged

### 1. Row-polymorphic effects, four declared op kinds, compiler-inserted `Mask[L]`, and `OneShot[e]`
- **What I did:** Function types are `(A) -> B ! {E1, E2 | e}`. Operation kinds (plain, `ctl`, `multi`, and `-> Never`) are declared on the `effect` as a **typing contract**: they constrain which handler clause shapes are legal and let `finally` require `OneShot[e]` on its body, `return`, and `finally` rows so `multi` cannot duplicate cleanup. Native lowering follows each **handler clause's shape** ([`docs/reference/02-memory-fbip-ffi.md`](docs/reference/02-memory-fbip-ffi.md) §3: direct/evidence call for tail-resumptive clauses, heap tape for pure-postlude non-tail `ctl`, heap continuation for `multi`), not the declared kind alone. Generic higher-order functions get compiler-inserted `Mask[L]` so an internal handler cannot accidentally capture a callback's polymorphic `e` (see [`site/snippets/15_mask_parametricity.ker`](site/snippets/15_mask_parametricity.ker)).
- **Implementation:** `src/infer/effects.rs`, `src/infer/handle.rs`, `src/lower_lir.rs`, `docs/reference/01-surface-and-effects.md`, `docs/reference/02-memory-fbip-ffi.md`.
- **Questions for critics:**
  1. Are there polymorphic-callback, handler-forwarding, or higher-order escape patterns where compiler-inserted `Mask[L]` still mis-attributes an operation or rejects valid programs unnecessarily?
  2. Koka declares `fun`/`ctl`/`final ctl` and `linear effect`; Ker instead separates one-shot `ctl` from `multi` on the effect declaration so `OneShot[e]` can guard `finally`. Does that split buy enough predictability, or does it paint libraries into an awkward corner compared with Koka or Effekt's capability passing?

### 2. Static call-site `@fbip(0)` on top of runtime Perceus RC
- **What I did:** All values are logically immutable; `var` desugars to local `State@x` and updates reuse unique (`rc == 1`) storage in place. Adding `@fbip(0)` turns zero fresh heap allocations inside the annotated call into a **static native build contract** ([`docs/reference/02-memory-fbip-ffi.md`](docs/reference/02-memory-fbip-ffi.md) §1.2): the build fails (`E_FBIP`) if the body can allocate under reuse-enabled compilation or if a call site cannot be shown to pass uniquely owned consumed arguments (with one explicit fallback across `multi` resumes). Removing `@fbip(0)` falls back to best-effort Perceus reuse with dynamic COW on shared values.
- **Measured limitation (`ker 1.2.0`):** Direct match-and-rebuild reuses every cell (`examples/05_reverse_fbip.ker`: `adt_allocs=0, adt_reuses=10000`; `BENCHMARKS.md` §6 100k list reverse: `1.000 ms`, `adt_allocs=0, adt_reuses=100000`). On the unannotated Okasaki red-black tree (`benches/v10/ker_effects_fbip.ker`, 50,000 inserts), unboxing tuple-literal `match` scrutinees and propagating reuse across `if` branches cut `adt_allocs` from `1,592,641` to `804,701` and doubled `adt_reuses` from `50,000` to `99,414` (`23.00 ms` unique / `27.00 ms` aliased vs. Rust `BTreeSet` `3.250 ms` in [`BENCHMARKS.md`](BENCHMARKS.md) §6), reusing both matched red `Node` cells in every rotation plus root blackening. The remaining `804,701` allocations (50,000 new leaves plus ~755k ancestor nodes) sit across the `rb_ins` → `rb_balance` call boundary: `rb_ins` drops its matched `Node` before calling `rb_balance`, so `rb_balance` allocates fresh ancestor nodes on both unique and aliased runs.
- **Implementation:** `src/lower/`, `src/lower_lir.rs`, `src/native/mod.rs`, `src/c_emit_v2.rs`, `runtime/runtime_v2.c`, `docs/reference/02-memory-fbip-ffi.md`.
- **Questions for critics:**
  1. Is a static call-site uniqueness obligation on `@fbip(0)` a sweet spot between Koka's dynamic Perceus reuse and Clean/Rust ownership, or does it break composability once helpers like `balance` carry the annotation?
  2. What minimal cross-call reuse mechanism (inlining, drop-specialization, or explicit reuse-token passing across `rb_ins` → `rb_balance`) would close the remaining red-black tree gap without turning Ker into full borrow-checked Rust?

### 3. Law Zero (`Ord : Eq`, total floats) + small interval abstract interpreter for `total fn`
- **What I did:** `==` and `<` agree with `cmp` for all built-in and derived instances (`Float` uses NumPy total order; IEEE equality/comparisons live under `float::ieee_*`, and `-0.0 == 0.0` with five explicit bit/sign observers: `1.0 / x`, `atan2`, `copysign`, `signbit`, and `to_bits`). `total fn` checks structural/bounded termination and discharges domain preconditions (`requires`, non-zero divisors, array bounds) using a small interval/linear-arithmetic abstract interpreter (no SMT, no proof terms). Eligible proved checks can be erased by default (proved `assert`s and `decreases` measures still run in every mode), and `--contracts=verify-proved` re-checks every proved fact at runtime, aborting with `E_PROVER_SOUNDNESS_BUG` on any disagreement. Checked `Int` overflow traps in every build (`may_overflow` reported by `ker audit`).
- **Known limitations:** Hand-written `Eq`/`Ord` impls are trusted, not checked, in v1.2; `law` blocks are property-tested (100 seeded cases, shrunk) against concrete impls only (none is proved; `LawStatus::Proved` is reserved); `total fn` vouches for named callees, not arbitrary function-typed arguments.
- **Implementation:** `src/contracts/`, `src/totality.rs`, `src/tools.rs`, `src/proptest.rs`.
- **Questions for critics:**
  1. Can you construct a program where `--contracts=verify-proved` fires `E_PROVER_SOUNDNESS_BUG`?
  2. Is Law Zero worth the surprise for numeric programmers (especially `-0.0 == 0.0` vs. `1.0 / x`), and should `Eq`/`Ord` ship with mandatory executable `law`s by default?

### 4. Supply-chain capabilities, confused-deputy call-chain scoping, and `extern "C"` / `trust.ker`
- **What I did:** `ker.toml` has no build scripts or macros; dependencies get zero host authority unless granted by source-tree SHA-256 in `ker.caps`. Scoped grants (`read_dirs`, `write_dirs`, `net_hosts`, `env_vars`) are intersected across every restricted package on the call chain—Java-style stack inspection (Wallach–Felten; Fournet–Gordon) rather than object-capability passing—both statically (per-chain specialization including top-level constants) and dynamically (across closures, function values, and user effects). C interop (`extern "C"`) carries non-erasable `Foreign` unless wrapped and digest-pinned in `trust.ker`; `packages/ker-http` isolates OpenSSL 3 behind a Sans-I/O memory-BIO shim whose object file (`kh_tls.o`) is audited by `nm -u` against 18 forbidden OS symbols (that audit covers only the `kh_tls.o` shim, not `libssl`/`libcrypto`: OpenSSL still reads the system trust store from disk when no custom CA bundle is passed).
- **Implementation:** `src/pkg/caps.rs`, `src/pkg/scope.rs`, `src/ffi.rs`, `packages/ker-http/`, `SECURITY_THREAT_MODEL.md`, [`demos/01_supply_chain_defense/`](demos/01_supply_chain_defense/README.md).
- **Questions for critics:**
  1. Can a restricted dependency launder authority through closures, trait methods, effect handlers, generics, top-level constants, or `trust.ker` wrappers? (Please email security or sandbox bypasses privately to `jack@jbkjr.me` first.)
  2. Is per-call-chain intersection too restrictive (or too surprising) for realistic middleware/logging libraries compared with object-capability passing?

### 5. Dex-style `Fin[n]` index sets, compile-time AD, and scoped `std::device` donation
- **What I did:** `Tensor[T, Ix]` tracks shapes via `Fin[n]`, derived index types, tuples, and scoped `tensor::sized` openers (first-class opener aliasing rejected). `ad::grad` / `ad::value_and_grad` are graph-to-graph transforms preserving F32/F16/BF16 dtypes. `std::device` opens a skolem-scoped `Device[d]` / `DeviceTensor[T, S, d]` (`!Send`, `OneShot`, banned in `@exact` and `trust.ker`) over a SHA-256-pinned C11 plugin ABI (`libker_metal.dylib` / `libker_pjrt`) with explicit `device::donate` (identity at runtime; static last-use consumption check `E_DEVICE_DONATE_NOT_LAST_USE`) and synchronous 64-bit bounds guards.
- **Implementation:** `src/tensor/`, `src/infer/device.rs` (scope escape, `E_DEVICE_ESCAPE`), `src/device_checks.rs` (plugin pins, `@exact`, and `device::donate` last-use check), `runtime/ker_accel_abi.h`, `runtime/rt_device.c`, `plugins/`, [`demos/02_metal_gpu_trainer/`](demos/02_metal_gpu_trainer/README.md), `docs/reference/05-tensors-and-ad.md`, `docs/reference/06-hardware-acceleration.md`.
- **Questions for critics:**
  1. Are there skolem-escape routes for `Device[d]` or `tensor::sized` index sets through closures, mutable `var`s, or effect handlers?
  2. Does splitting pure CPU `Tensor` from scoped `DeviceTensor` strike the right balance, or does it force too much code duplication between host and accelerator kernels?

---

## How this was built (up front)
LLM agents wrote the Ker v1.2 codebase under my direction (`jack@jbkjr.me`), while I specified the architecture, contracts, and test gates. Models from other families reviewed the compiler and runtime adversarially (evaluator-vs-native ASan/UBSan parity, differential fuzzing, and threat-model audits; see [`REVIEW_FINDINGS.md`](REVIEW_FINDINGS.md)). Nothing is formally proved. Please treat every claim above as something to test—if you find a soundness hole, an ergonomic dead end, or a flawed premise, post in [GitHub Discussions](https://github.com/jbkjr/ker/discussions), open an issue, or email `jack@jbkjr.me` (please email security or sandbox bypasses privately first).
