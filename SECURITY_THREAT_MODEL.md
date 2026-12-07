# Ker v0.1 — Security Threat Model & Red-Team Checklist (M4 / Daybreak Blue)

Ker is designed to run untrusted libraries and AI-generated modules safely at native speed. This document enumerates the concrete threat classes and invariants that **Daybreak Blue** will actively attempt to break during Stage M4, and that must be covered by regression tests before release.

---

## T1. Capability & Effect Isolation Escapes

**Security Invariant:** A function whose inferred/checked effect row omits capability $E \in \{\text{Console}, \text{FS}, \text{Clock}, \text{Rand}, \text{Div}\}$ (and is not polymorphic in an open row variable instantiated by a caller with $E$) must be **mathematically unable** to invoke any operation of $E$ at runtime—directly, transitively, via closures, or via traits.

**Adversarial attack vectors to test:**
1. **Closure smuggling:** Returning a closure that performs `FS::read_file` from a supposedly pure function, or passing an effectful closure into a higher-order function expecting `(a) -> b` (total/pure arrow).
2. **Nested same-effect handler shadowing & outer-op escape:** Handler A wraps Handler B for the same effect `Store`; verify an op inside B's clause executes under A's evidence (not B's recursively!), and verify removing one layer does not erase an outer effect obligation.
3. **Contract purity escape:** Attempting to perform `Console`/`FS`/`Rand` or invoke a `Div` function inside `requires`, `ensures`, or `decreases`.
4. **Hermetic test escape:** Attempting to run unhandled `FS`, `Clock`, `Rand`, or `Console` inside `test` or `prop`.
5. **Trait impl effect smuggling:** Defining an `impl Num[MyType]` whose `add` method performs an unhandled side effect or diverges silently.
6. **`Div` handling bypass:** Attempting `handle ... { ... }` over `Div` or constructing infinite recursion via negative recursive types (D2) or self-referential effects (D3) without `Div` appearing in the row.
7. **`ker audit` under-reporting:** Verifying `ker audit` never misses a transitive capability through indirect calls, closures, `with` sugar, or monomorphized traits.

---

## T2. Memory Safety & Perceus / FBIP Reuse Soundness (C11 Backend)

**Security Invariant:** No valid Ker program may trigger use-after-free (UAF), double-free, buffer overflow, uninitialized read, memory leak after normal/abort exit, or stack overflow on deep data destruction when compiled with `ker build` and checked under Clang `-fsanitize=address,undefined`.

**Adversarial attack vectors to test:**
1. **Aliased reuse corruption:** Passing a shared/aliased `List` or `Tree` (or partially shared suffix) into a reuse-eligible function (`reverse`, `balance`, `insert`), reading both old and new values afterward.
2. **Child lifetime inversion on shared drop:** On the shared branch of a `match`, failing to retain extracted child fields *before* decrementing the parent refcount (which could drop the child if another edge dropped the parent).
3. **Double reuse / escaped reuse token:** Branching control flow or nested `match` arms trying to consume the same reuse token twice or dropping a token along an abort edge without freeing the underlying block.
4. **Abort unwinding leaks:** Raising `Fail` inside deeply nested calls with live heap-allocated lists, strings, closures, and arrays on the stack; verify zero leaks under LeakSanitizer / ASan and zero UAF.
5. **Deep destruction stack overflow:** Dropping a 100,000+ element `List[Int]` or degenerate 100,000-node `Tree` must NOT overflow the C call stack (iterative drop required).
6. **Array & string bounds:** Negative indices, `idx == len`, `idx == i64::MAX`, `str_slice` with inverted (`start > end`), negative, out-of-bounds, or mid-UTF-8-codepoint byte indices.
7. **Closure capture ownership:** Closures capturing heap values called 0 times, 1 time, and $N$ times (multi-use must dup captures cleanly; 0-use must drop captures cleanly).

---

## T3. Arithmetic & C11 Undefined Behavior + Codegen Injection

**Security Invariant:** No Ker program may cause C11 Undefined Behavior (UB) or inject arbitrary C syntax into the generated `.c` translation unit.

**Adversarial attack vectors to test:**
1. **Checked `i64` boundary traps:**
   - `9223372036854775807 + 1` (`i64::MAX + 1`)
   - `-9223372036854775807 - 2` (`i64::MIN - 1`)
   - `(-9223372036854775807 - 1) * -1` (`i64::MIN * -1`)
   - `-(-9223372036854775807 - 1)` (unary `-i64::MIN`)
   - `quot(-9223372036854775807 - 1, -1)` and `rem(i64::MIN, -1)`
   - `quot(1, 0)` and `rem(1, 0)`
   - `bit_shl(1, 64)`, `bit_shl(1, -1)`, `bit_shr(1, 64)`, `bit_shr(1, -1)`
2. **C identifier collision & injection:** Ker identifiers matching C keywords (`int`, `return`, `struct`, `volatile`, `main`, `printf`, `free`, `abort`, `stdin`, `NULL`, `__LINE__`) or containing underscores/prefixes colliding with runtime symbols (`ker_*`). Every emitted C symbol MUST be unambiguously namespaced/mangled.
3. **C string/comment literal injection:** Ker strings containing `"`, `\`, `\n`, `\r`, `\0` (NUL bytes!), `*/`, trigraphs (`??/`), or non-ASCII UTF-8 bytes; Ker test/function names embedded in C diagnostics or `bench_report_stats`.

---

## T4. Compiler, CLI & Toolchain Attack Surface

**Security Invariant:** Untrusted `.ker` source files and filenames cannot execute arbitrary shell commands during `check`/`fmt`/`audit`/`build`, corrupt JSON protocol output, or hang/crash the compiler on malicious syntax/types.

**Adversarial attack vectors to test:**
1. **`clang` argument / shell injection:** Filenames starting with `-` (e.g., `-Wl,...` or `--version`), containing spaces, quotes, semicolons, or `$()` passed to `ker build --out ...`. `clang` must be spawned via `std::process::Command` directly (never a shell) with safe path handling.
2. **Occurs check & pathological types:** Self-referential infinite types (`fn bad(x) { x(x) }`) and cyclic rows must terminate cleanly with a type error rather than stack-overflowing the unifier.
3. **Deeply nested syntax / parser DoS:** Deeply nested parentheses/blocks/matches must degrade gracefully (bounded recursion depth or clean error) rather than crashing uncontrollably.
4. **JSON protocol escaping & stale-digest enforcement:** Control characters, quotes, backslashes, and Unicode inside identifiers/messages/holes must produce strictly valid JSON (`json.loads` succeeds cleanly). Applying a repair edit with a mismatched `required_digest` must be rejected.
5. **Semantic hash integrity:** Canonical SHA-256 digests must not collide trivially between distinct AST structures (length-delimited canonical serialization prevents concatenation ambiguity!).
