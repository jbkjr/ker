# Ker v1.2 — Security Threat Model & Red-Team Checklist (M4 / Daybreak Blue)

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
6. **Language server on an untrusted workspace (v1.2):** `ker lsp` must never start a process while serving a request (no C compiler, `pkg-config`, test or program: `E_LSP_NO_EXEC`), and must read the disk only inside the roots the client authorized in `initialize` (a package input outside them is `E_WORKSPACE_CONFINED`; a document outside them, or every document when `trusted = false`, is checked from its buffer alone). Attack with symlinks inside the workspace that point out of it, `..` and non-local `file:` authorities, and with a live swap of a checked file or directory for a symlink between the confinement check and the read: unopened modules are read through a descriptor on the authorized root with every component opened `O_NOFOLLOW`, so the swap fails instead of being followed. Oversized frames and document floods must end the session or be refused after bounded bytes. The VS Code client must take `ker.server.path` from user settings only and resolve a bare `ker` on absolute `PATH` entries, so a `ker` planted in the workspace (which is the server's working directory) never runs.

---

## T5. Misuse Within Granted Authority (Confused Deputies, Path Traversal, Handler-Order Inversion)

**Security Invariant:** A capability is used only for the purpose and scope it was granted. Code holding authority cannot be steered by less-trusted inputs or modules into exercising that authority on their behalf, outside its scope, or in an order that breaks a policy the program states. `ker audit` reports every place authority flows, including authority carried by returned or captured closures.

**Adversarial attack vectors to test:**
1. **Confused deputy:** A trusted function holding `FS` takes a caller-chosen path or callback and performs the operation for an untrusted caller, or a pure-looking API returns an `FS`-capable closure (`EXECUTION-PURE; RETURNS CLOSURE WITH FS` must appear in `ker audit`; Daybreak Blue D3).
2. **Path traversal and scope escape:** `../`, absolute paths, symlinks, and TOCTOU swaps against scoped `ReadDir`/`WriteDir` handles; confinement must be OS-level beneath-root, not string prefix checks.
3. **Handler hijacking:** A downstream handler intercepting a scoped capability (`ReadDir@s`) it was not given; scoped named handlers must mint a fresh, unforgeable instance.
4. **Handler-order inversion:** Reordering nested handlers so a policy silently weakens (the `01_bank_effects.ker` `atomic` vs `leaky` rollback); named policy combinators (`transactional`, `with_timeout`, `with_temp_dir`) must keep their documented order.
5. **Authority-widening repairs:** A repair edit that adds `! {FS}`, weakens `@total`, or widens a `pub` bound must be classified `authority-change` / `widens-api`, never applied automatically, and ranked below boundary-preserving alternatives.
6. **Audit under-reporting through dispatch:** Trait dispatch, generic bounds, and long impl chains must never drop an edge from totality, contracts, `ker audit`, or `dep_digest` (Daybreak Blue D1/D2: fail with `E_TRAIT_TOO_COMPLEX` rather than omit).
7. **Dependency confused deputies (v1.2):** `read_dirs`, `write_dirs`, `net_hosts` and `env_vars` scopes apply to every restricted package on an operation's call chain, on both back ends, so a narrowly granted dependency A cannot reach a file, host or variable through a more trusted dependency B. The chain is tracked **statically** along direct calls (functions are compiled once per chain, and so is the initializer of every top-level `let` such a function reads, so a constant is never served from a value computed under a wider scope) and **dynamically** for calls the compiler cannot follow: while restricted code calls a function value or performs one of the program's own effects, its packages stay in force for everything that call runs, including B's code receiving A's closure or A calling a closure B handed it. Attack with closures passed down and returned up, callbacks stored in records and lists, higher-order standard-library functions (`map`), constants whose initializers read files, user effects whose handlers live in a trusted package, and aborts or `throw`s caught mid-call (a handler must restore the scope it was installed under, so a denied operation never leaves a narrower or wider scope behind). A process a dependency spawns inherits only the variables every package on the chain lists in `env_vars`; an `Env` lookup outside the list is `E_ENV_DENIED` whether or not the variable is set, before the environment or a replayed trace is consulted. `Args` is granted whole.

---

## T6. Foreign / FFI & Cross-Runtime Buffer Trust Boundary

**Ker 1.2's foreign boundary.** Foreign code meets Ker in these places:
- **Packaged C sources.** A package's `[native]` table in `ker.toml`, with optional `[native.macos]` (frameworks, subprocess-free `homebrew` prefixes) and `[native.linux]` subtables, lists C sources, include directories, headers, libraries and `pkg-config` names as data (never compiler flags or commands). Such a package needs the `NativeFFI` capability, which every consumer must grant in `ker.caps` pinned to the package's exact `ker.lock` digest, so editing the C code voids the grant. Its native digest covers every C source and declared header, every file an `#include` can reach inside the package, and the library, `pkg-config`, framework and Homebrew names of both subtables; it is the same on macOS and Linux, so one lock serves both.
- **`extern "C"` declarations (v1.2).** A package declares C functions over its own `[native]` sources. The declared C header is authoritative: the build compiles a check unit that redeclares every extern's exact prototype against it (`E_EXTERN_SIG_MISMATCH`). Strings and bytes are borrowed `(ptr, len)` pairs; an extern has at most one `out buf: Bytes` parameter (fresh zeroed storage, `*out_len > cap` traps; a second is `E_EXTERN_TYPE`, as are callbacks, variadics, raw pointers, structs and `String` results). A pointer C returns for `type T drop f` never becomes a Ker value: it lives in a per-context handle table behind an unguessable, type-tagged 63-bit ID, and a stale, closed, wrong-type or other-context ID traps before any C runs; `f` runs exactly once. Every extern carries the non-erasable `Foreign` effect and `Diverge`, runs natively only (`E_EVAL_FOREIGN` under `--eval`, `--record`, `--replay` and the REPL), and is listed by `ker audit`.
- **`trust.ker`.** Each package's audited `trusted pure` wrappers, verified whenever that package is checked, as the root or as a dependency. An entry names exactly one function that calls exactly one extern directly, and is checked against the code: the C `symbol` (`E_TRUST_SYMBOL_MISMATCH`), the package's current native digest as `foreign_lib_digest`, and a `source_digest` covering the wrapper's text and that of every same-package helper it reaches (`E_TRUST_DIGEST_MISMATCH`). Wrappers that touch foreign handles (`E_TRUST_FOREIGN_HANDLE`), take or return a function, perform `Foreign` without an extern (`E_TRUST_FOREIGN`) or run device code (`E_TRUST_DEVICE`) cannot be certified. Only the wrapper's own call of its extern drops `Foreign` and `Diverge`; the extern anywhere else keeps both. `trusted pure` is not thread safety: without `thread_safe = true` the wrapper carries a hidden marker in its type that no thread-crossing function type admits, so it reaches no other thread by any route (`E_FOREIGN_NOT_THREAD_SAFE`).
- **`ker_http` TLS.** The companion package `packages/ker-http` speaks HTTPS through a small OpenSSL 3 shim in its `[native]` sources. The shim is Sans-I/O: it works on in-memory buffers only, and every socket, DNS lookup and `net_hosts` check goes through `net::dial`, so the SSRF rules and the scope chain of every package on the call chain apply to each request and each redirect hop.
- **Embedders.** `ker build --shared` exports a file's `pub fn`s as a C library with a generated header and Python module; tensors cross through the DLPack v1.0 bridge (`<m>_tensor_*`), by copy or as a read-only view. A library that uses a device exports a session API and per-kernel entry points, and its `KerDeviceTensor` implements `__dlpack__` (a copy by default, a read-only pinned `kDLMetal` view with `copy=False`) and `__dlpack_device__`.
- **Accelerator plugins (`std::device`, v1.1).** Programs that open non-`"reference"` devices link `runtime/rt_device.c` (non-`Device` binaries never link `rt_device` or `dlopen`) and load SHA-256-pinned plugins implementing `KerAccelV1` (`runtime/ker_accel_abi.h`): `libker_metal.dylib` (live on Apple Silicon Metal/MPSGraph) and `libker_pjrt` (OpenXLA PJRT C-API v0, CI-verified via `libker_pjrt_cpu_ref`, compatible with standard CUDA/ROCm/TPU PJRT providers). Pins live exclusively in the application root's `ker.caps` (`[device.<name>]`, baked at compile time with zero runtime environment-variable lookup), verified via `openat(O_NOFOLLOW)` from `/` (no symlinks, no `.`/`..` components; `ker.caps` refuses `..` for every backend) + owner/mode checks + SHA-256 of the bytes read through the held descriptor, then loaded from a **private verified copy**: the hashed bytes are written into a fresh `mkdtemp` directory (`0700`, file created `O_CREAT | O_EXCL | O_NOFOLLOW`, made `0500`), that copy is `dlopen`ed and then unlinked, so the code mapped is the code hashed; then ABI/caps check + live `i64` `2^32 + 1` gather-guard canary and F16 accumulation probe. `Device` is a non-erasable Foreign TCB (`ker audit` lists it explicitly along with unpinned transitive system frameworks, and `trust.ker` rejects device code with `E_TRUST_DEVICE`).

**Security Invariant:** Foreign code (packaged `[native]` C and the externs that call it, the `ker_http` TLS shim, embedders using the `--shared` C ABI, DLPack peers such as NumPy or PyTorch, and `std::device` accelerator plugins/providers) is part of the trusted computing base. That trust is explicit and auditable (a digest-pinned `NativeFFI` grant, `[device.*]` pin + `Device` grant, or `trust.ker` entry — with `trust.ker` forbidden for `Device`), it is never erased by wrappers, and foreign code cannot change a pure Ker value or leak host/device resources.

**Same-uid boundary (accelerator loader).** The plugin loader trusts files and directories owned by root or by the process's effective uid, and defends against other users and against path tricks (symlinks, `..`, swapping a file after it was hashed). An attacker running as the *same* uid is out of scope: that process can already rewrite the user's own plugin files, write into the private copy's directory before `dlopen`, or attach to the Ker process. Deployments that need more must keep plugin directories root-owned and run Ker as a separate user.

**Adversarial attack vectors to test:**
1. **Taint and grant erasure:** A dependency with a `[native]` table building without a `NativeFFI` grant, or keeping its grant after its C sources change; a `trust.ker` entry surviving an edit to its wrapper's source, to a same-package helper the wrapper calls, to the C sources or to the wrapped symbol; a certificate laundering a callback's effects or the extern itself (a wrapper that takes or returns a function, an alias or value of the extern outside its wrapper); `ker audit` under-reporting what reaches foreign code.
2. **Buffer aliasing across runtimes:** Mutating a NumPy/PyTorch array after zero-copy import must not alter a pure Ker `Tensor`; foreign-writable buffers are copied, or borrowed under a lease/fence that forbids Perceus in-place reuse while shared. A read-only DLPack v1.0 export must carry `DLPACK_FLAG_BITMASK_READ_ONLY`.
3. **Lease and lifetime misuse:** Foreign code retaining a borrowed `KtStorage` past its lease, double-releasing it, or racing a donated buffer; checked under ASan/TSan.
4. **Thread-affinity smuggling:** Embedder callbacks, context-bound RNG, and thread-affine handles crossing threads via `task::spawn`/`par_map`/`isolate::run`, or a `KtCtx` called from a thread other than its creator (refused with `KT_ERR_THREAD` without poisoning the context).
5. **Trap cleanup in embedded hosts:** A Ker trap inside a `--shared` embedding must run the runtime's emergency unwinder (close file descriptors, release foreign leases, unlock runtime locks, poison the `KtCtx`) so no host resource leaks back to the embedder.
6. **ABI and cache integrity:** Foreign library digests and the runtime ABI hash must be part of test-cache keys, so a swapped foreign library is never served a stale cached result.
7. **Accelerator plugin & guard integrity (v1.1):** Tampered plugin/manifest/provider bytes (`E_DEVICE_PLUGIN_DIGEST_MISMATCH`), symlinked paths (`E_DEVICE_PLUGIN_SYMLINK`), group/world-writable files or directories (`E_DEVICE_PLUGIN_MUTABLE`), swapping the pinned file between hashing and `dlopen` (defeated by loading only the private verified copy), `..` in pinned paths (`E_CAPS_SYNTAX`), a pin whose `target` disagrees with its manifest (`E_DEVICE_TARGET_MISMATCH`), unpinned devices (`E_DEVICE_PLUGIN_UNPINNED`), ungranted dependency devices, including `device::open` calls hidden by spacing, comments, closures, `impl` methods or trait defaults (`E_CAPS_UNGRANTED`), `trust.ker` erasure, including a vouched function that returns a device closure (`E_TRUST_DEVICE`), skolem escape through a scope's result, an outer `var`, closure or handler (`E_DEVICE_ESCAPE`), cross-thread `Device`/`DeviceTensor` sends (`E_NOT_SEND`), silent 32-bit gather index truncation (`2^32 + 1` canary and synchronous `bounds: tensor index` trap before publishing outputs), lying F16 accumulation probes, and `kDLMetal` DLPack pinned-buffer donation races.
8. **Extern ABI integrity (v1.2):** A Ker declaration that disagrees with the C header (width, signedness, a missing or extra parameter) must fail the build (`E_EXTERN_SIG_MISMATCH`); an `out` buffer overrun (`*out_len > cap`) must trap before Ker sees the bytes; a second `out` parameter must be refused (`E_EXTERN_TYPE`); a forged, stale, closed, wrong-type or other-context handle ID must trap before any C runs, and every handle's finalizer must run exactly once (last use, `ffi::close`, trap drain or context free), under ASan and UBSan.
9. **Foreign thread affinity (v1.2):** A `trusted pure` wrapper without `thread_safe = true` reaching `par_map`, `isolate::run` or `task::spawn` by any route: directly, by method syntax, through an alias of `par_map`, a named function, a parameter, a record field, a closure or a variable holding the thunk. Each must be `E_FOREIGN_NOT_THREAD_SAFE` while same-thread use (named functions, tests, `map`) keeps working.
