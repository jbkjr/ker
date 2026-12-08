# Ker Reference — Chapter 2: Memory, In-Place Reuse, and Native Embedding (`v0.2b`)

Ker values are immutable, but their storage need not be. The native compiler can reuse storage that nobody else can observe. This chapter describes the native backend in `v0.2b`; the reference evaluator implements the same value semantics, not the same memory layout or cost model.

---

## 1. Reference Counting and Functional But In-Place (FBIP)

Perceus is Ker's native reference-counting strategy: the compiler tracks which references own a value and inserts retains and drops where needed. A heap object's reference count (`rc`) records its ownership; when the last owning reference is dropped, its storage can be freed. There is no tracing garbage collector.

When the compiler consumes a value and needs another of a compatible layout, it can recycle the old allocation if it is uniquely owned (`rc == 1`). For collection updates, the runtime also checks that reuse is safe (e.g. no outstanding storage borrow and enough capacity for growth). If storage is shared, the update copies the affected storage instead: **copy-on-write (COW)**. A previously saved value never changes.

```ker
fn main() ! Console {
  var xs = [1, 2, 3]
  let snapshot = xs
  xs[0] = 10
  println(show(snapshot))
  println(show(xs))
}
```

The two lines show `[1, 2, 3]` and `[10, 2, 3]`. Once the snapshot is no longer needed, the compiler may avoid copying.

### 1.1 Measuring reuse

A list reversal can consume a list one cell at a time and reuse those cells to build the reversed list. The following program resets the counters after initial list construction, then measures the reversal.

```ker
use std::list::{List, Cons, Nil}

fn reverse(xs: List[Int], acc: List[Int]) -> List[Int] {
  match xs {
    Nil => acc,
    Cons(h, t) => reverse(t, Cons(h, acc)),
  }
}

test "reverse preserves values" {
  assert reverse(Cons(1, Cons(2, Nil)), Nil) == Cons(2, Cons(1, Nil))
}

fn main() ! {Console, RuntimeStats} {
  let xs = Cons(1, Cons(2, Cons(3, Nil)))
  bench_reset_stats()
  let ys = reverse(xs, Nil)
  bench_report_stats("reverse")
  println(show(ys))
}
```

| Command / operation | Meaning |
|---|---|
| `ker run --native --stats FILE` | Compile and run with allocation statistics reporting enabled. |
| `ker run --native --stats --no-reuse FILE` | Disable constructor and array-storage reuse; compare the counters on the same input. Map and set node updates have their own COW rules. |
| `bench_reset_stats()` or `runtime_stats::reset()` | Reset allocation, reuse, free and node-copy counters. |
| `bench_report_stats(label)` or `runtime_stats::report(label)` | Report the counters since reset, with a label. |

The statistics reset/report operations belong to the `RuntimeStats` effect, separate from `Console`. Their actual names are `bench_reset_stats` and `bench_report_stats`, not `stats_reset` and `stats_report`. Native reporting prints a `STATS` line containing `allocs`, `adt_allocs` (allocations of user-defined data and list cells), `reuses`, `adt_reuses`, `frees`, `live_bytes` and `continuation_allocs`. Live bytes describe currently live storage, not just allocations made after reset. Reporting itself can incur costs, including constructing its label. For the three-cell reversal above, expect `adt_allocs=0 adt_reuses=3` with reuse enabled, versus `adt_allocs=3 adt_reuses=0` with `--no-reuse`. Native `--stats` also emits an exit summary. The reference evaluator reports explicit benchmarks to stderr and accepts `--stats` for a total summary; its counters are not a measure of native heap reuse.

See [examples/05_reverse_fbip.ker](../../examples/05_reverse_fbip.ker) for the 10,000-cell reversal benchmark.

### 1.2 A compile-time allocation guarantee

`@fbip` and `@fbip(0)` mean the same thing: **zero fresh heap allocations in the annotated function**. Unlike ordinary reuse, this is a native compile-time check, not merely an optimization hint or a benchmark result. The guarantee assumes normal reuse-enabled compilation; `--no-reuse` is a diagnostic override.

The native verifier rejects fresh allocations, reuse that might need to fall back to allocating, and calls for which it cannot establish a zero-allocation guarantee. Where an annotated function relies on consuming uniquely owned heap data, the verifier must establish that ownership at its native Ker call sites. Functions with such ownership requirements cannot be exported directly through the C ABI. An ordinary function may accept shared data and copy as needed; an annotated function cannot rely on that fallback. The annotation does not promise that an entire program (including its input construction and printing) allocates nothing.

```ker
@fbip(0)
fn add(a: Int, b: Int) -> Int {
  a + b
}

fn main() ! Console {
  println(show(add(20, 22)))
}
```

`ker check` accepts the annotation, but the native build performs the allocation verification. Checked integer addition may still overflow; zero allocation does not imply trap-free execution. Positive budgets (`@fbip(n)` for `n > 0`), `@tco`, and `@kernel` remain reserved for later milestones.

---

## 2. Native Memory Layout

An unboxed value is stored directly in a local, register, or containing value, without a separate heap allocation for the value itself.

| Value | Native representation |
|---|---|
| Scalars (`Int`, `Float`, `Bool`, fixed-width numbers) | Unboxed machine values in typed code. |
| A single-constructor `Dual(Float, Float)` | Two unboxed 64-bit floats; no heap allocation to construct or pass the typed pair. |
| `List[Int]` | Compact `Cons` cells of at most 32 bytes (16-byte reference-counted header, head integer, tail pointer), excluding allocator overhead. |
| `Array[Float]` | Contiguous, 64-byte-aligned native buffer of unboxed 64-bit floats, 8 bytes apart. |
| `Array`, `Dict`, `SortedDict`, `Set` | Reference-counted storage; reuse unique storage and copy changed storage when shared. Maps and sets can share unchanged portions rather than copying the entire collection. |

Passing unboxed values through a generic runtime representation can still require boxing (allocating storage for a value that cannot fit directly in that representation).

```ker
type Dual = Dual(Float, Float)

@fbip
fn multiply(x: Dual, y: Dual) -> Dual {
  let Dual(a, da) = x
  let Dual(b, db) = y
  Dual(a * b, a * db + da * b)
}

fn main() ! Console {
  let Dual(v, dv) = multiply(Dual(3.0, 1.0), Dual(3.0, 1.0))
  assert v == 9.0
  assert dv == 6.0
  println(show(v == 9.0 and dv == 6.0))
}
```

The two-field value carries a number and its derivative without allocating an object for each multiplication. `kt_array_f64(const KtStorage *, size_t *)` is the native runtime's read-only, zero-copy view of a float array: it returns a `const double *` and writes the element count, with stride 8 bytes. This is an internal storage API, not an arbitrary foreign pointer that can be written through or retained indefinitely.

---

## 3. Which Effects Compile Natively?

The evaluator supports the effect-handler semantics described in [Chapter 1](01-surface-and-effects.md). Native compilation in `v0.2b` distinguishes the following clause shapes, based on how a handler uses `resume` (the rest of the handled computation).

| Clause shape | Native implementation |
|---|---|
| Call-like (`Tail`): resumes once in tail position | Direct calls with evidence (information selecting the correct enclosing handler). Handler state moves into and back out of the clause; no continuation allocations. |
| Abortive (`-> Never`) | The `KtCtx` status channel carries the abort and its target up through enclosing frames; inner `finally` clauses run last-in, first-out under their own enclosing handlers. |
| Restricted local one-shot (`Once`, from `ctl`) | Record a pure post-`resume` computation and its needed values on a tape, then apply those records in reverse order. Constant stack space for the chain of handled operations, but tape records consume heap memory (the native `continuation_allocs=0` counter does not count them). |
| General suspending `Once` or multi-shot `Many` | Unsupported in the `v0.2b` native backend; full native support is planned for `v0.3`. |

A simple call-like operation:

```ker
effect Counter { next() -> Int }

fn main() ! Console {
  let n = handle {
    let a = next()
    a + next()
  } state i = 0 {
    next() => {
      i += 1
      resume(i)
    }
  }
  println(show(n))
}
```

An abort cleans up the inner handler before delivering its answer:

```ker
effect Stop { stop() -> Never }

effect Scope { enter() -> Unit }

fn main() ! Console {
  let n = handle {
    handle {
      enter()
      stop()
    } {
      enter() => resume(),
      finally => println("cleanup"),
    }
  } {
    stop() => 42,
  }
  println(show(n))
}
```

The restricted local one-shot transform requires a single local `resume` in an accepted clause shape, with a pure postlude (code after `resume`) and ordinary capturable values. It cannot let the continuation escape, read handler state after resuming, cross an active inner finalizer, or have a `finally` on that handler. See [examples/08_reverse_ad_ml.ker](../../examples/08_reverse_ad_ml.ker) for reverse-mode automatic differentiation using this transform.

The `tick`/`stop` witness exercises a subtle boundary: the abort supplies 40 to the same handler, but the pending `tick` postlude must still add 1.

```ker
effect TickStop {
  ctl tick() -> Unit
  stop() -> Never
}

fn main() ! Console {
  let answer = handle {
    tick()
    stop()
  } {
    tick() => {
      let r = resume()
      r + 1
    }
    stop() => 40,
  }
  assert answer == 41
  println(show(answer))
}
```

| Command | Backend |
|---|---|
| `ker run FILE` or `ker run --eval FILE` | Reference evaluator (the default). |
| `ker run --native FILE` or `ker run --native-only FILE` | Native compilation; unsupported clause shapes report `E_NATIVE_UNSUPPORTED`. |
| `ker run --native --allow-eval-fallback FILE` | Explicitly permit evaluator fallback on unsupported native features. |
| `ker run --native --native-only --asan FILE` | Native only, with address and undefined-behavior sanitizers enabled. |

There is no silent native-to-evaluator fallback. `--native-only` prevents fallback even if the fallback flag is also present.

---

## 4. Embedding Ker in C and Python

The foreign function interface (FFI) is a generated C application binary interface (ABI): it specifies the symbols and machine-level types a host program can call. Save this example as `arithmetic.ker`:

```ker
fn add_checked(a: Int, b: Int) -> Int {
  a + b
}

fn main() ! Console {
  println(show(add_checked(20, 22)))
}
```

```sh
ker build --shared -o libarithmetic --emit-header arithmetic.h --emit-python arithmetic.py arithmetic.ker
```

This produces `libarithmetic.dylib` on macOS or `libarithmetic.so` on Linux, plus a C header and Python `ctypes` module. The library exports the entry file's non-generic functions (excluding `main`); a library does not need a `main`. The generated header specifies an ABI version and hash and keeps runtime object headers private.

The example's entry point is `int32_t kt_export_add_checked(KtCtx *ctx, int64_t p0, int64_t p1, int64_t *out)`. The return code is a status, not the Ker function's result; read the output parameter only on success. A `Unit` result needs no output parameter.

| Runtime status (`runtime_v2.h`) | Generated header status | Meaning |
|---|---|---|
| `K_OK` = 0 | `KT_STATUS_OK` | Success. |
| `K_ABORT` = 1 | `KT_STATUS_ABORT` | Unhandled abort (e.g. `Throw`); discard it before reusing the context. |
| `K_TRAP` = 3 | `KT_STATUS_TRAP` | Fatal trap or rejected entry; inspect the context for diagnostics. |

Status 2 (`K_YIELD` / `KT_STATUS_YIELD`) is reserved by the runtime interface; general native suspension is not supported in this milestone.

### 4.1 Context lifecycle

Each opaque `KtCtx` owns its own heap, globals, and error state. Only use a context on its creating thread, one call at a time. Do not share pointers or handles between contexts. If Ker actually traps (overflow, failed contract, out of memory, etc.), it poisons that context, drains registered resources (including file descriptors and locks), and frees its managed heap. Other contexts remain healthy. Free the poisoned context and create a new one; there is no reset to a usable state.

| C function | Purpose |
|---|---|
| `kt_ctx_new()` | Create a context; returns NULL on failure. |
| `kt_ctx_free(ctx)` | Release the context and remaining resources. |
| `kt_ctx_poisoned(ctx)` | Check whether it has trapped. |
| `kt_ctx_error(ctx, &code, &span, &message)` | Read the error code, source span ID and static diagnostic string; returns nonzero when an error is recorded. Any output pointer may be NULL. |
| `kt_ctx_abort_discard(ctx)` | Drop the pending abort packet and restore the context to success status after an unhandled abort. |
| `kt_ctx_set_memory_limit(ctx, max_bytes)` | Set a per-context managed slab memory cap (`SIZE_MAX` = unlimited). Declared in `runtime_v2.h` (with `KER_RT_EMBEDDER_ONLY` defined by the embedder), not the generated header; it is not a cap on total host process memory. |

For C:

```c
#include "arithmetic.h"
#include <assert.h>

int main(void) {
    KtCtx *ctx = kt_ctx_new();
    if (!ctx) return 1;
    int64_t result;
    int32_t status = kt_export_add_checked(ctx, 20, 22, &result);
    assert(status == KT_STATUS_OK && result == 42);
    kt_ctx_free(ctx);
    return 0;
}
```

For Python, use the generated wrapper alongside its library:

```python
from arithmetic import KerContext

with KerContext() as ctx:
    assert ctx.add_checked(20, 22) == 42
```

The Python wrapper releases the context when the `with` block ends. It translates an unhandled abort to `KerAbortError` (discarding the abort packet), and a trap to `KerTrapError` with its diagnostic fields.

Typed scalar values cross directly. Two-float pairs use `KtAbiDual` (Python `Dual`); bytes and UTF-8 strings use `KtBytesView`, float arrays use `KtF64Slice` (pointer and element count). C input slices are copied into Ker storage; returned byte and float views borrow context-owned storage, valid until it is replaced by another returned view or invalidated by a trap or context destruction. Copy them if needed beyond that lifetime. Python marshals sequences into buffers and copies returned slices into Python objects; it does not promise end-to-end zero-copy. Other supported heap objects cross as opaque handles, not exposed mutable structs.

---

## 5. Verification and the Prover Oracle

The contract prover can discharge a check statically, meaning it establishes that the condition always holds in the checked domain. Normally the compiled program can omit proved checks. `--contracts=verify-proved` instead keeps proved `requires`/`ensures` and proved index, key, divisor and `array::dot` length checks live, so running a program can also test the prover's soundness (its ability to prove only true claims). If a statically proved check fails at runtime, the diagnostic is `E_PROVER_SOUNDNESS_BUG`, not an ordinary contract or bounds failure. This is a valuable regression check, not a proof that the compiler has no bugs.

```ker
total fn first(xs: Array[Int]) -> Int
  requires len(xs) > 0
{
  xs[0]
}

test "first" {
  assert first([10, 20]) == 10
}

fn main() ! Console {
  println(show(first([10, 20])))
}
```

```sh
ker run --native-only --contracts=verify-proved first.ker
ker run --eval --contracts=verify-proved first.ker
ker test --contracts=verify-proved first.ker
ker audit --json first.ker
```

`ker audit` reports the capability manifest with call-chain provenance and, per definition, these contract and cost-related fields:

| Field | Meaning |
|---|---|
| `proved_obligations` | Domain checks in a total context proved statically (indices, keys, divisors, dot-product lengths, callee preconditions and assertions). |
| `unproved_domain_obligations` | Domain sites not proved, including every such site in a plain function. |
| `proved_ensures` / `total_ensures` | Number of proved postconditions vs. all postconditions (including spec postconditions, which are never assumed by the prover and are erased in release builds). |
| `termination` | `proved`, `guarded` (runtime decreases check), or `may-diverge`. |
| `may_trap` / `may_overflow` | Conservative summaries of potential traps and checked integer arithmetic overflow. |

Totality and allocation guarantees are distinct: a `total fn` establishes termination and domain safety, while `@fbip(0)` checks the native allocation budget. A proved domain check does not rule out representation limits such as integer overflow or out-of-memory traps.
