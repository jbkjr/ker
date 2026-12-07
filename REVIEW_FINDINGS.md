# Cross-Model Review Findings Ledger

## Part A: Frontend, Type/Effect, Totality, Contracts & Hasher (Audited by GPT-6.2 Astra)

Every bug below was reproduced directly against M1's `ker` binary:

### Critical (Type / Soundness / Verification)
1. **A1 — Unskolemized extra type parameters in trait methods (`infer.rs`):**
   - Repro: `type Box = Boxed; trait Pick[a] { pick(x: a, y: b) -> b, }; impl Pick[Box] { fn pick(x, y) { 1 } }; fn main() -> Bool { pick(Boxed, false) }`
   - Bug: `check` & `ir` accept returning `Int` where `Bool` is expected! Fix: reject or skolemize extra method type parameters properly when checking `impl` bodies against the trait signature.
2. **A2 — Unbound type variable in `type` declaration creates unsound coercion (`resolve.rs`/`infer.rs`):**
   - Repro: `type T = Mk(a); fn extract(x: T) -> Bool { match x { Mk(y) => y, } }; fn g() -> Bool { extract(Mk(17)) }`
   - Bug: `a` is not declared in `type T`'s type parameters (`type T[a]`), yet checker accepts it and casts `Int` to `Bool`! Fix: reject undeclared type variables in `type`, `alias`, `effect`, `trait`, `impl` declarations with `E_UNKNOWN_TYPE`.
3. **A3 — Cyclic `alias` silently degrades to `Ty::Error` wildcard (`resolve.rs`/`infer.rs`):**
   - Repro: `alias X = X; fn f() -> X { 1 }; fn g() -> Bool { f() }`
   - Bug: `ok: no errors`! `X` expands to `Ty::Error` which unifies with both `Int` and `Bool` without emitting an error. Fix: detect alias cycles in `resolve.rs` and emit `E_CYCLIC_ALIAS` error!
4. **A4 — `with f; body` accepted when `f` does not take a thunk (`infer.rs`):**
   - Repro: `fn f(x: Int) -> Int { x }; fn main() -> Int { with f; 1 }`
   - Bug: `ok: no errors`! Fix: ensure `with` desugaring typechecks `f(fn() { rest })` faithfully so passing a thunk to `f(x: Int)` fails with `E_TYPE_MISMATCH`.
5. **A5 — Static contract prover erases false `ensures` under `with` (`contracts.rs`):**
   - Repro: `fn ignore(k: () -> Int) -> Int { 9 }; fn main() -> Int ensures result == 1 { with ignore; 1 }`
   - Bug: `contracts.rs` inspects the block tail `1` ignoring the preceding `with ignore;` statement, proves `result == 1` statically, and erases the runtime check even though `main()` returns `9`! Fix: when a block contains `Stmt::With`, treat its return value as `Interval::Any` (unknown) in `contracts.rs` (or evaluate over the desugared call).
6. **A6 — `ResumeKind` classification under `with` / nested closures (`lower.rs`):**
   - Repro: `effect Ask { ask() -> Int, }; fn twice(k: () -> Int) -> Int { k() + k() }; fn main() -> Int { handle ask() { ask() => { with twice; resume(1) }, } }`
   - Bug: `resume` captured inside a `with` thunk or lambda passed to another function can be called 0, 1, or many times; must be classified `ResumeKind::Many` (never `Tail` or `Once`!).

### High (Totality, Coherence, Kind Safety)
7. **A7 — D2 negative-recursion totality bypass via `let` destructuring (`totality.rs`):**
   - Repro: `type T = Mk((T) -> Int); fn a(x: T) -> Int { let Mk(k) = x; 7 }`
   - Bug: `match` triggers `E_DIVERGENCE`, but `let Mk(k) = x` bypasses D2! Fix: check `Stmt::Let` patterns against `negative_types` too.
8. **A8 — D3 self-referential effect totality bypass through `alias` (`totality.rs`):**
   - Repro: `alias Act = () -> Int ! {E}; effect E { do_it(k: Act) -> Int, }; fn sample() -> Int { handle 1 { do_it(k) => 2, } }`
   - Bug: D3 only inspects unexpanded AST types; aliases hide the self-reference. Fix: expand aliases when computing `self_ref_effects` (and `negative_types`!).
9. **A9 — Self-recursive contract bypasses purity/totality (`totality.rs`/`contracts.rs`):**
   - Repro: `fn sample() -> Int requires sample() == 1 { 1 }`
   - Bug: calling `sample()` inside its own `requires`/`ensures` creates unbounded recursion in a "total" contract! Fix: forbid calling any function in the same recursive SCC (including self) from `requires`/`ensures`/`decreases` contracts (`E_IMPURE_CONTRACT` / `E_DIVERGENCE`).
10. **A10 — `decreases` check bypassed by aliasing recursive function into a local (`totality.rs`/`lower.rs`):**
    - Repro: `fn a(x: Int) -> Int decreases x { let f = a; if x == 0 { 0 } else { f(x - 1) } }`
    - Bug: if a recursive function passes itself as a value (non-direct call position), D1/`decreases` cannot guarantee every call checks the measure — must require `Div`!
11. **A11 — Multiple trait impls on structural record types (`infer.rs`):**
    - Repro: `trait Pick[a] { pick(x: a) -> Int, }; impl Pick[{x: Int}] { fn pick(r) { 1 } }; impl Pick[{y: Int}] { fn pick(r) { 2 } }; fn main() -> Int { pick({y = 7}) }`
    - Verify & fix coherence key + dispatch for record-headed impls (either key coherence on sorted field labels & match properly, or reject record-headed impls cleanly if unsupported).

### Medium (Hashing, Formatting, Kind Checking)
12. **A12 — `dep_digest` collision when two callees swap bodies (`hash.rs`):**
    - Repro: `a()=2, b()=1, sample()=a()-b()` vs `a()=1, b()=2, sample()=a()-b()` produce the **exact same `dep_digest`** for `sample`!
    - Bug: `dep_digest` hashes dependency digests without associating each callee's name/slot with its digest. Fix: hash `(callee_qualified_name, callee_dep_digest)` pairs sorted by `callee_qualified_name`!
13. **A13 — Overflowing float literal `1e999` formats to unparseable `inf` (`lexer.rs`/`fmt.rs`):**
    - Repro: `fn y() -> Float { 1e999 }` formats to `inf`, which fails `ker check` with `E_UNBOUND`.
    - Fix: reject non-finite float literals at lex time (`E_LEX`: "float literal overflows 64-bit IEEE float")!
14. **A14 — Same name used as both Type variable and Row variable (`infer.rs`):**
    - Repro: `fn f(x: e) -> e ! e { x }` accepted with `ok: no errors`.
    - Fix: reject kind mismatch (`E_KIND_MISMATCH`) when the same variable name is used in both type position and row position in a signature!

---

## Part B: Native C11 Backend & Performance Blueprint (Audited by Claude Fable 5.2)

### Correctness Findings
1. **B1 (Critical) — `with` + `resume` multi-shot/stored continuation slips through as `Tail` (`lower.rs:1823`, `effect_pass.rs:10`, `c_emit.rs:349`):**
   - Repro: `ask(x) => { with twice; resume(x * 10) }` silently prints `11` instead of `22` (exit 0!).
   - Fix BOTH sides: in `lower.rs`, a block with `Stmt::With` before `resume` is not tail & counts as stored; in `effect_pass.rs`, independently verify that for `Tail`, `k` appears ONLY as the `k` of a tail `Resume` or passed to a tail `FnKind::Join` (checked recursively), and for `Never`, `k` is unused — else return `E_NATIVE_UNSUPPORTED` with exact `source`/`span`!
2. **B2 (High) — Deep non-tail/mutual recursion hits `SIGSEGV` instead of a clean categorized trap (`c_emit.rs`):**
   - Fix: add stack-depth / stack-limit check in non-leaf prologues raising a categorized `stack overflow` trap!
3. **B3 (Medium) — Handler state is `dup`'d on every clause call (`runtime.c:465`), breaking unique in-place array updates (O(n²) on stateful `push`):**
   - Fix: move state into clause via `V *state` slot (P4 below) so uniquely owned `Array`/`Map`/ADT state stays unique (`rc == 1`) inside clauses!
4. **B4 (Medium) — Float `Show` mismatch vs Rust `{:?}` on asymmetric round-trip intervals (`runtime.c:246`, e.g., `2^-44`):**
   - Fix: when nearest `p`-digit string fails to round-trip, also test its neighbour on the other side of the value before advancing to `p + 1`; update `DESIGN.md` §6.3.1 accordingly.
5. **B5 (Medium) — `rem(i64::MIN, -1)` traps instead of returning `0` per DESIGN.md §6.3 (`runtime.c:419`):**
   - Fix: return `0` for `b == -1` in `IntRem` (matching §6.3 and Rust evaluator!).
6. **B6 (Medium) — `verify_ir.rs` blind spots:**
   - Check `Loop` & `Resume` operand arity/identity, `Handle` operand layout, `arm` token arity > 0, and `Resume` only in `HandlerClause`/`Join` functions; add negative unit tests!
7. **B7 (Low) — `kt_construct` nullary with pending token, `$CC` with args, unreachable `Once`/`Many` over-rejection.**

### Performance Blueprint (Prototyped & Verified on M5 Max: State 39.7 → 2.08 ms, Reverse 0.82 → 0.123 ms!)
- **P1:** Shrink `V` from 24 bytes → **16 bytes** (`_Static_assert(sizeof(V) == 16)`) by storing string literals behind a `const KtLit *` pointer table.
- **P2:** Type-specialized `Compare` for `Int`/`Float`/`Bool` using `arg_types`; omit redundant `ty` test in ADT switches.
- **P3:** Register-returned `V` with `K_TRAP`/`K_ABORT` kinds (dropping 64-byte `R` struct and per-let `if (kt_error)`), direct-call parameter signatures `static V kf_N(Ev *kev, V a0, V a1)` (array-ABI thunks only for closures/handlers), and scalar-typed C locals skipping zero-init/dup/drop!
- **P4:** Direct clause ABI `V fn(Ev *outer, V *args, V *state)` with in-place state slot (fixes B3 O(n²) state copy + eliminates VLA/copies in `kt_perform`).
- **P5:** Inline arity-specialized split & construct with `same_ctor` and unchanged-field reuse mask (preserving field loads for abort safety!).
- **P6:** Heap header diet: `72 → 32` bytes (cons cell `120 → 64` bytes) by deriving size from kind/cap and overlaying mutually exclusive fields in a union.

---

## Part C: Evaluator, CLI & REPL Findings (Audited by GPT-6.2 Astra)

1. **C1 (High) — Cyclic top-level constants silently read `Unit` (`resolve.rs`/`infer.rs`/`eval.rs:936,1014`):**
   - Repro: `let a: Int = a` prints `()` and exits 0.
   - Fix: Reject cyclic top-level `let` constant initializers statically in `resolve.rs`/`infer.rs` (`E_CYCLIC_CONSTANT`), AND represent uninitialized global slots in `eval.rs` as `Option<Val>` (trapping if read before init).
2. **C2 (High) — Property generator mistakes mutually recursive ADTs for base cases (`eval.rs:1944,2052`):**
   - Repro: `type A = Aa(B); type B = Bb(A)` or `type Loop = Next(Loop); type Fine = Yes | Nope(Loop)` with `prop "always" (x: Fine) { true }` reports `E_PROP_GEN` at seed 42 despite `Yes` being finite.
   - Fix: Compute least-fixed-point finite inhabitability across all ADTs/constructors; only choose finitely-inhabitable constructors as base cases, and enforce depth limit independently.
3. **C3 (Medium) — `--native-only` silently falls back to `eval`; invalid flags / extra positional args ignored (`cli.rs:90,474`):**
   - Fix: Make `--native-only` imply native execution, reject invalid `--opt` values and unexpected flags/extra positional args with exit code 2.
4. **C4 (Medium) — `IntRem(i64::MIN, -1)` cross-backend mismatch:** Fixed in M3-Backend (B5) so native returns `0` matching evaluator and §6.3.
5. **C5 (Medium) — `query --json` exits 0 on ill-typed files; `test --json` prints empty stdout on compile error (`cli.rs:222,279`):**
   - Fix: Propagate check errors in `query` (exit 1) and emit versioned JSON diagnostics on stdout when `test --json` fails checking!
6. **C6 (Medium) — REPL redefinition can break existing globals without rollback (`repl.rs:531,537`):**
   - Fix: Re-initialize candidate session globals before committing any declaration replacement (rolling back cleanly on trap).
7. **C7 (Medium) — `build` allows dead functions containing `?hole` (`cli.rs:39,546`):**
   - Fix: Reject `build` if `checked.holes()` is non-empty (matching advertised build policy!).
8. **C8 (Low) — Replay `--filter` substring match & REPL replay text (`eval.rs:1814,1906`, `repl.rs:687`):**
   - Fix: Add `--exact` / exact-name prop selection for replay commands and emit a session-local replay hint in REPL `:test`.
9. **C9 (Low) — Map shrinking skips keys (`eval.rs:2243`):**
   - Fix: Include map key shrinks through the existing candidate-recheck path.
10. **C10 (Low) — macOS `.dSYM` bundle leaked on `ker run --native --asan` (`cli.rs:481,489`):**
    - Fix: Place per-run native binary & sidecars in one temp directory and remove the directory cleanly on exit.




---

## Part D: Stage M4 Adversarial Security, Soundness & Hardening Findings (Fable 5.2 + Astra 6.2 + Neon)

> Note: Daybreak Blue (`gpt-daybreak-blue-latest`) required a refreshed T3 Codex hardware-key session; Stage M4 was executed in full across **Claude Fable 5.2 (`xhigh`)** (T2/T3/T4 C11/Perceus/UB/CLI), **GPT-6.2 Astra (`xhigh`)** (T1/T4 type/effect/totality/contract conformance), and **Gemini 4 Neon** (runtime/tools/JSON audit).

### M4B — Frontend, Contracts, Totality & CLI (Astra 6.2)
- **S1 (Critical — `infer.rs:664`):** Malformed type arity (`alias X = List`) silently returns `Ty::Error` wildcard instead of emitting `E_TYPE_ARITY`, allowing `fn get(x: X) -> Bool = x` to print `7` as a `Bool`.
- **S2 (Critical — `contracts.rs:640`):** `rem(i64::MAX, i64::MIN)` with `ensures result < 9223372036854775807` is falsely marked `Proved` and erased (magnitude bound off by 1; use `unsigned_abs() - 1`).
- **S3 (High — `resolve.rs:1337`, `totality.rs:42`):** Trait dispatch hides recursion from D1 totality & A9 contract cycles (`impl Go[T] { fn go(x) { go(x) } }` checks as `PURE/TOTAL`).
- **S4 (High — `contracts.rs:635, 335`):** `Proved` preconditions can erase guaranteed traps (`requires quot(i64::MIN, -1) == 0` or helper with `assert false; true`). Track `may_trap` and forbid erasing potentially trapping conditions.
- **S5 (High — `infer.rs:2743`):** D2/D3 ADT expansion stops silently at depth 32 instead of using visited-set graph traversal (or conservatively requiring `Div`).
- **S6 (High — `lower.rs:1812`):** `ResumeKind` still emits `Once` for `id({ with twice; resume(1) })` and two failing match guards containing `resume`.
- **S7 (High — `infer.rs:1495`):** `assert { println("ran"); true }` accepts effectful expression (violates §4.7 pure/total contract rule).
- **S8 (High — `infer.rs:2015`):** Structural `Eq`/`Ord`/`Show` accepts closures hidden behind type aliases (`alias F = () -> Int; type Box = K(F); x == x`).
- **S9 (Medium — `hash.rs:60`):** `dep_digest` misses trait-dispatched impl callees.
- **S10 (Medium — `hash.rs:623`):** Record expression hashing sorts fields, dropping observable evaluation order.
- **S11 (Medium — `infer.rs:608`):** Alias parameter kinds unchecked (`alias R[e] = () -> Int ! e` instantiated as `R[Int]`).
- **S12 (Medium — `infer.rs:712`):** Effect-label type-arg arity unchecked in signatures (`effect E[a]; fn f() -> Int ! E = 1`).
- **S13 (Medium — `infer.rs:1768`):** Local `fn` definitions (`Stmt::Fn`) lack §4.2 let-generalization.
- **S14 (Medium — `contracts.rs:327`):** Local `Stmt::Fn` contracts miss static diagnostics and call-site checks.
- **S15 (Medium — `resolve.rs:1138`):** C1 constant cycle check over-approximates across all trait impls instead of following selected concrete impls.
- **S16 (Low — `exhaust.rs:65`):** Signed zero `0.0` vs `-0.0` hides redundant match arm (`W_REDUNDANT_ARM`).
- **S17 (Low — `cli.rs:148`):** `ker version stray` skips positional arg validation.
- **S18 (Test — `tests/eval_and_cli.rs`):** `c10_*` isolated-`TMPDIR` check should ignore macOS `xcrun_db` launcher cache.

### M4A — Native C11/Perceus, DoS & CLI (Fable 5.2)
- **F1 (High — `types.rs:239-273`, `infer.rs:2232`):** 182-byte `f0..f5` doubly-exponential type-tree blowup allocates 7.7 GB/s during `check`/`hash`/`audit`. Fix: node budget on zonking/unification -> `E_TYPE_TOO_LARGE`.
- **F2 (High — `lower.rs:21, 299-310, 492-507`):** 146-byte polymorphic recursion `f((x, x), n - 1)` exhausts RAM before `MAX_INSTANCES` (20,000). Fix: bound type-arg size/depth in `instance()` -> `E_MONO_LIMIT`.
- **F3 (High — `runtime.c:790-799`, `c_emit.rs:147, 227, 1063`):** Frames > 1 MiB (huge literals or 4,000 call sites) bypass `KT_STACK_LOW()` -> SIGBUS at `-O0`/`-O2`/`-O3`/`--asan`. Fix: heap-direct large literals, block-scope temp arrays, per-function frame margin + large-leaf check, safe small-`RLIMIT_STACK` margin.
- **F4 (High — `totality.rs:116-123`):** `collect_local_expr` re-walks nested blocks exponentially ($O(2^n)$: 34 nested blocks takes 90.7 s). Fix: single $O(n)$ traversal.
- **F5 (Medium — `parser.rs`, `main.rs`):** Unbounded parser/AST recursion overflows Rust stack at ~2,679 nesting levels. Fix: parser nesting depth cap (`E_PARSE`) + big-stack thread for CLI pipeline.
- **F6 (Medium — `native/perceus.rs`, `verify_ir.rs`, `c_emit.rs`, `main.rs`):** 12,000 sequential `let`s overflow Rust stack and run quadratically in liveness. Fix: iterative `Let`-spine walkers + cached bottom-up liveness + big-stack CLI thread.
- **F7 (Medium — `cli.rs:684-687`):** `ker build prog` (no extension) overwrites source file `prog` with compiled Mach-O binary. Fix: refuse when resolved output path equals input path.
- **F8 (Low — `native/c_emit.rs:227-235`):** 40k-element array literal emits giant stack initializer, taking 61.7 s in clang. Fix: heap-direct init for >16 elements.
- **F9 (Low — `lower.rs:301`):** `MAX_INSTANCES` counts total functions instead of per-definition instances.
- **F10 (Low — `eval.rs:631-640`, `runtime.c:655-665`):** `read_line()` CRLF stripping and invalid UTF-8 mismatch between eval and native. Fix: both strip optional single `\r` before `\n` and trap cleanly on invalid UTF-8.
- **F11 (Low — `json.rs:378-383, 266-324`):** `Json::parse` panics on truncated surrogate (`"\ud800\u12`), underflows on non-low surrogate (`"\ud800\u0041"`), lacks nesting depth cap & raw-control-char rejection.
- **F12 (Low — `cli.rs:359-368`):** `ker check --json nope.ker` emits empty stdout instead of versioned JSON error.
- **F13 (Low — `diag.rs`):** Human diagnostic renderer echoes raw C0/ESC terminal bytes from filenames/source excerpts.

### Neon Direct Audit Findings
- **N1 (`native/runtime.c:172`):** Remove C VLA in `kt_indirect` (use `V small[8]` + heap fallback).
- **N2 (`native/runtime.c:293`):** Fix `kt_sci_step` step-down when `n == 1 && digits[0] == '1'`.
- **N4 (`tools.rs:319`):** `ker query 'subset ! {...}'` must require `!poly` (open row vars are not subsets of a closed capability set).
- **N6 (`tools.rs:394`):** `ker query` type pattern with unknown effect label silently drops the label instead of failing to match.
- **O2 (`native/mod.rs`):** Pass `-Wno-tautological-compare` so generated `x == x` doesn't spam stderr on `ker run --native`.


### Stage M4 Hardening Resolution (Completed 2026-12-07)
- **M4-Harden-B (Claude Fable 5.2 `xhigh`):** Fixed `F3` (emitted-C-text frame bound verified across 11 compiler configs with ≥1.9× headroom + safe small-stack margin), `F6` (iterative `Let`-spine passes, bottom-up liveness, 32-stmt basic-block splitting), `F8` (heap-direct literals >16 operands: 20k literal compiles in 80–170 ms), `F10`-native, `N1` (removed `kt_indirect` VLA), `N2` (`kt_sci_step`), `O2` (`-Wno-tautological-compare`), adding 10 permanent tests (`+1` lib, `+9` `native_gates.rs`) with zero benchmark regression.
- **M4-Harden-A (Claude Opus 5.5 `xhigh`):** Fixed ALL remaining findings (`S1–S18`, `F1`, `F2`, `F4`, `F5`, `F6`-frontend/IR/CLI, `F7`, `F9`, `F10`-eval, `F11`, `F12`, `F13`, `N4`, `N6`) plus bonus local-fn type-bomb hardening, two quadratic compiler hotspots, and dispatch-ordered global initialization. Added 37 permanent regression tests in `tests/security_regressions.rs`.
- **Host test update (`tests/native_gates.rs:510-511`):** Hoisted `now_ms()` and `rand_int(5, 5)` out of `assert` to comply with S7 pure-contract enforcement.

---

## Part E — Daybreak Blue M4 Cyber Audit Findings (D1–D3, Fixed in v0.1.1)

> Reported by OpenAI Daybreak Blue (`gpt-daybreak-blue-latest`) against v0.1 with reproducible PoCs; all three reproduced before the fix. Each has a permanent regression test in `tests/security_regressions.rs` (`d1_*`, `d2_*`, `d3_*`).

- **D1 (High — `infer.rs` `select_impls`; consumers `totality.rs`, `infer.rs` A9, `hash.rs`, `tools.rs`):** Impl selection for trait dispatch stopped silently at depth 32, dropping the terminal impl of a 33-level `W(W(...K))` chain. `fn f() -> Int = m(W^33(K))` with `impl T[K] { fn m(x) = f() }` audited as `PURE/TOTAL` (an infinite loop), the contract variant `requires m(W^33(K)) == 0` passed A9, and editing `impl T[K]` left `f`'s `dep_digest` unchanged.
  **Fix:** a worklist with a visited set keyed by `(trait, instantiated type, method)` follows chains of any finite length. Past the budget (4,096 distinct selections, chain depth 256, or the type size limits) the use gets `E_TRAIT_TOO_COMPLEX` and conservatively reaches every impl method, so no dispatch edge is silently dropped.
- **D2 (High — `infer.rs` `solve`):** Cyclic (`impl Mark[W[a]] where Mark[W[a]]`) and growing (`where Mark[W[W[a]]]`) impl bounds ran the solver to its 100,000-goal guard (about 22.7 s of CPU in release), then a bare `break` discarded the pending goals and the program checked as `ok: no errors`.
  **Fix:** each constraint is proved depth-first with its derivation path tracked as in-progress goals. A goal that recurs on its own path is a non-coinductive cycle, and the path depth (256), the steps per constraint (4,096) and the goal type size are bounded. Hitting any of these emits `E_TRAIT_TOO_COMPLEX`; nothing is dropped silently. Fully proved ground goals are cached within a solve, so duplicate goals are proved once. Both PoCs now fail in well under 0.1 s (debug build).
- **D3 (Medium — `tools.rs` audit/provenance):** `ker audit` read only each function's execution row and stopped provenance at pure callees. `fn make() -> () -> String ! {FS} = fn() { read_file("/etc/hosts") }; fn main() -> String ! {FS} = make()()` listed `make` as `PURE/TOTAL` and traced `main`'s `FS` only to "(effect from a function argument or handler)".
  **Fix:** the audit collects the latent effects and open-row polymorphism (`latent_polymorphic`) of functions in a definition's result type (directly, or inside tuples, records, arrays, instantiated data-type fields, and functions those functions return). Text output shows `make  EXECUTION-PURE; RETURNS CLOSURE WITH FS` (or `polymorphic effects`) plus the closure's chain, and JSON adds `latent_effects`, `latent_polymorphic`, and `latent_provenance` with all existing fields kept (`pure_total` is now false when latent effects or polymorphic returned closures exist). Provenance also follows callees whose result carries the effect, so `main` reports `main -> make -> FS.read_file`.

**Resolution (Claude Opus 5.5 + Daybreak Blue re-verification follow-up, 2026-12-07):** all three findings (including Daybreak Blue's effect-polymorphic returned-closure follow-up on D3) fixed with `E_TRAIT_TOO_COMPLEX`, permanent regression tests, and `T5`/`T6` added to `SECURITY_THREAT_MODEL.md` per `PLAN_V1.md` §4.
