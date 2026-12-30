# Ker Reference — Chapter 2: Memory, In-Place Reuse, and Native Embedding (`v0.3`)

Ker values are immutable, but their storage need not be. The native compiler can reuse storage that nobody else can observe. This chapter describes the native backend in `v0.3`; the reference evaluator implements the same value semantics, not the same memory layout or cost model.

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

`ker check` accepts the annotation, but the native build performs the allocation verification. Checked integer addition may still overflow; zero allocation does not imply trap-free execution. Positive budgets (`@fbip(n)` for `n > 0`) remain reserved (`E_RESERVED_ATTRIBUTE`). `@fbip` and `@tco` (section 1.3) may mark any function: a top-level one, a local `fn`, an impl method or a trait method's default body.

The guarantee is stated *at entry*: it holds for a call whose consumed parameters are uniquely owned when the call starts, which the verifier establishes at each native call site. Reuse itself is still checked at run time, so a value that turns out to be shared is copied rather than overwritten. One case reaches an annotated function with shared input although every call site passes a unique value: a computation resumed from a `multi` continuation. Resuming shares everything the continuation captured with the continuation itself (so it can be resumed again), so an `@fbip(0)` function running in a resumed copy finds its input shared and falls back to allocating a copy, on every resume. The result is correct and memory safe, but the zero-allocation guarantee does not extend across a `multi` resume.

### 1.3 Guaranteed tail calls and `@tco`

A call in tail position (the last thing a function does before returning) never grows the native stack:

| Tail call | Native implementation |
|---|---|
| A function calling itself | A loop inside the function, including when its arguments reuse the cells it just matched. |
| A cycle of functions calling each other (mutual recursion) | Each member's body is a step of a shared loop, so the cycle runs in constant stack space. |
| A call through a function value or closure | A trampoline: the caller returns a request naming the next function and its arguments, and the loop that drives the cycle makes the call. Closures created along the way are freed as the loop moves on. |

So the three functions below run a million steps (or ten million) in constant stack space. Each step of the indirect `hop` and `bounce` cycle goes through a function value.

```ker
@tco
fn count(n: Int, acc: Int) -> Int {
  if n == 0 { acc } else { count(n - 1, acc + 1) }
}

@tco
fn is_even(n: Int) -> Bool {
  if n == 0 { true } else { is_odd(n - 1) }
}

fn is_odd(n: Int) -> Bool {
  if n == 0 { false } else { is_even(n - 1) }
}

fn bounce(n: Int, k: (Int) -> Int) -> Int {
  if n == 0 { 0 } else { k(n - 1) }
}

fn hop(n: Int) -> Int {
  bounce(n, hop)
}

fn main() ! Console {
  println(show(count(100000, 0)))
  println(show(is_even(100000)))
  println(show(hop(100000)))
}
```

A call in the scope of a `var` that a closure, handler or `with` captures is not a tail call, even as the last thing in its block: the variable is held by a handler that ends with the block. Compute the value the call needs in a helper function or an inner block, so that the `var`'s scope ends before the call.

A large cycle, or one whose members perform effect operations, is not merged into one loop (that would copy every member into every other); its members pass each step to the trampoline instead, which also runs in constant stack space. A step carries up to 64 arguments, including structs and tuples passed by value.

Tail calls are optimized whether or not a function is annotated. `@tco` turns the optimization into a checked promise: every recursive call across an `@tco` function's recursive cycle must be a tail call (or, for a directly self-recursive function not in a mutual cycle, a constructor around a direct self-call, see 1.4). Otherwise `ker check` and every native build reject the program with `E_TCO`, naming the function and the offending call:

```text
error[E_TCO]: `depth` is marked `@tco`, but this recursive call is not in tail position: it would use stack space for every step instead of running as a loop.
  --> depth.ker:3:30
```

The check has two parts, and a program must pass both:

- **Position (source).** A call is in tail position when the function's result is the call's value. `return f(x)` is a tail call of the function only where `return` leaves the function itself: inside a lambda, a handler, a `for` body or the rest of a block after `with` (each its own function natively), `return` leaves only that piece, so the call is not in the function's tail position. A function with an `ensures` postcondition checks it after its body returns, so none of its calls is in tail position. A constructor whose type has an `invariant` checks it once its arguments are computed, so a recursive call inside one is not in tail position either. `x |> f` is a direct call of `f`. A local `fn` that calls back into the cycle counts as a member of it: its own call into the cycle must be a tail call, and so must every call of it.
- **Compilation (native).** After lowering, the compiler checks that every recursive call in the `@tco` function and every other member of its recursive cycle became a loop jump, a direct self-recursive constructor loop (1.4), or a trampoline step (constructor loops are unavailable to members of a mutual `@tco` cycle). A call it could not compile that way is `E_TCO` too, from `ker check` as well as from a build. One known case: a mutual cycle of `@fbip(0)` functions with uniquely owned parameters is not merged, because cycles are merged before the verifier proves those parameters unique (a single `@fbip(0)` function calling itself is fine). Drop `@fbip(0)` from the cycle's members (their cells are still reused in place whenever they are unique at run time), or drop `@tco` from the cycle.

A tail call keeps constant stack space only while the call is made in tail position *at run time*: values the function owns are released before the call, and a heap argument the callee only reads is passed owned rather than borrowed when the caller would otherwise have to release it after the call returns (1.5).

### 1.4 Constructor tail calls (TRMC) with in-place reuse

A recursive call whose result goes straight into a constructor, as in `Cons(f(x), map(rest, f))`, is not a tail call in the usual sense: the constructor is built after the call returns. Native code compiles such calls in *destination-passing style*: it builds the constructor first with an empty hole where the recursive result belongs, then fills the hole on the next step of a loop. This is tail recursion modulo cons (TRMC). It applies to `list::map`, `list::filter`, `list::append` (the same as `++` on lists) and to your own functions over lists and user-defined (also generic) data types, so they run in constant stack space on inputs of any length.

TRMC combines with FBIP reuse. When the input is uniquely owned, each matched cell becomes the new cell that is written into the hole, so a whole traversal allocates nothing. The `@fbip(0)` check accepts such a function, and its uniqueness requirement makes the loop allocation-free. When the input is shared, the loop allocates fresh cells and the original stays unchanged:

```ker
use std::list::{List, Cons, Nil}

@fbip(0)
fn inc_all(xs: List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(x, rest) => Cons(x + 1, inc_all(rest)),
  }
}

fn upto(n: Int, acc: List[Int]) -> List[Int] {
  if n == 0 { acc } else { upto(n - 1, Cons(n, acc)) }
}

fn main() ! {Console, RuntimeStats} {
  let xs = upto(3, Nil)
  let label = "inc_all"
  bench_reset_stats()
  let ys = inc_all(xs)
  bench_report_stats(label)
  println(show(ys))
  let kept = upto(3, Nil)
  let doubled = list::map(kept, fn(x: Int) { x * 2 })
  println(show(kept))
  println(show(doubled))
}
```

Natively, the `inc_all` report shows `allocs=0 adt_reuses=3`; on a million-cell list it shows `adt_reuses=1000000` and still no allocations. `kept` prints unchanged after `list::map`. A partially built result is always well formed (its hole is empty), so if the traversal is interrupted, for example by an abortive effect in the mapped function or a trap, everything already built is freed.

### 1.5 Borrowed parameters

A function that only reads a heap parameter (matches it, reads its fields and passes them on to further reads) does not need to own it. The native compiler infers this across functions: such a parameter is *borrowed*, so the caller keeps its reference and neither side adjusts reference counts. Traversals such as summing a list, measuring its length or folding over a tree therefore run without a single retain or release on the structure they walk, and the caller can keep using the value afterwards. The inference is conservative. A parameter stays owned when the function stores it, returns it, passes it to a function that consumes it, or rebuilds the same type in its body (so the cell could be reused), and in `@fbip` functions and functions with contracts. It also stays owned when a tail call within a recursive cycle passes it a value the caller owns (a freshly built list, say): borrowing would leave the caller to release that value after the call, so the call would no longer be a tail call.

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

The evaluator supports the effect-handler semantics described in [Chapter 1](01-surface-and-effects.md), and so does native compilation. Native code distinguishes the following clause shapes, based on how a handler uses `resume` (the rest of the handled computation), and picks the cheapest implementation each one allows.

| Clause shape | Native implementation |
|---|---|
| Call-like (`Tail`): resumes once in tail position | Direct calls with evidence (information selecting the correct enclosing handler). Handler state moves into and back out of the clause; no continuation allocations. |
| Abortive (`-> Never`) | The `KtCtx` status channel carries the abort and its target up through enclosing frames; inner `finally` clauses run last-in, first-out under their own enclosing handlers. The catching handler's own `finally` runs after its clause (an abort it does not catch runs it before propagating). |
| Non-resuming `ctl` clause | The clause body runs at the perform site, before the inner `finally` clauses the abort then unwinds, as in the evaluator. A clause that only returns a literal or variable may run after them (the order is not observable). Such a clause on a handler whose result is generic or borrowed reports `E_NATIVE_UNSUPPORTED`. |
| Restricted local one-shot (`Once`, from `ctl`) | Record a pure post-`resume` computation and its needed values on a tape, then apply those records in reverse order. Constant stack space for the chain of handled operations, but tape records consume heap memory (the native `continuation_allocs=0` counter does not count them). |
| General one-shot (`Once`, from `ctl`) | The perform captures the rest of the handled computation as a heap continuation (counted by `continuation_allocs`) up to the handler, which may resume it at most once, anywhere in its clause, including after reading or updating handler state. Resuming twice traps. |
| Multi-shot (`Many`, from `multi`) | The same capture, but the continuation can be resumed any number of times, each time continuing from the captured point. |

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

Order of cleanup when the catching handler has its own `finally`: the clause runs first, then that handler's `finally`:

```ker
type Err = Oops

fn main() ! Console {
  let r = handle {
    handle {
      throw(Oops)
      0
    } {
      finally => println("inner cleanup"),
    }
  } {
    throw(e) => {
      println("caught")
      -1
    }
    finally => println("handler cleanup"),
  }
  println(show(r))
}
```

This prints `inner cleanup`, `caught`, `handler cleanup`, then `-1`.

A call-like clause is specialized at each perform site the compiler can resolve. When the handler in scope is the expected one, the perform calls the clause directly with its typed arguments, without searching the handler stack or boxing values; a stateful handler's state is read and written in place. A loop of a million `State`-style operations takes about a millisecond natively (`--opt 2`) and captures no continuations. Other handlers take the general path.

General `Once` and `Many` clauses compile natively too. Here `ask` resumes once in a non-tail position, and `flip` resumes twice:

```ker
effect Ask { ctl ask() -> Int }

effect Flip { multi flip() -> Bool }

fn twice_asked() -> Int ! Ask {
  ask() + ask()
}

fn both() -> Int ! Flip {
  if flip() { 1 } else { 2 }
}

fn main() ! Console {
  let once = handle twice_asked() {
    ask() => resume(10) + 1,
  }
  let many = handle both() {
    flip() => resume(true) * 10 + resume(false),
  }
  println(show(once))
  println(show(many))
}
```

This prints `22` and `12`.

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
| `ker run --native FILE` or `ker run --native-only FILE` | Native compilation; the few remaining native limits (such as the non-resuming clause above) report `E_NATIVE_UNSUPPORTED`. |
| `ker run --native --allow-eval-fallback FILE` | Explicitly permit evaluator fallback on unsupported native features. |
| `ker run --native --native-only --asan FILE` | Native only, with address and undefined-behavior sanitizers enabled. |

There is no silent native-to-evaluator fallback. `--native-only` prevents fallback even if the fallback flag is also present.

### 3.1 Traps are fatal

A trap (integer overflow, a failed contract, an out-of-bounds index, stack exhaustion, running out of the context's memory, and so on) ends the computation: no further Ker code runs, including any `finally` clause that is still pending, in the evaluator and natively alike. The runtime still releases what it registered (open files, directory handles, locks) and frees the context's heap. A native executable prints the trap's category line on stderr and exits with status 3, the evaluator's exit status for a trap; a `--shared` library returns `KT_STATUS_TRAP` and poisons the context (section 4.1).

Deep recursion traps cleanly instead of crashing: every generated function checks its frame against a stack limit on entry. Native executables run on a 256 MiB stack; a `--shared` entry point measures the calling thread's stack and keeps a reserve below the limit for the trap path, so a host thread with a small stack traps early rather than overflowing.

### 3.2 Host effects

`Console`, `Clock`, `Rand`, `RuntimeStats`, `ReadFS` (`read_file`) and `WriteFS` (`write_file`) run natively with the same results as the evaluator, including the `IoError` values of failed file operations; so do the v1.2 `Args` (the arguments, snapshotted once before `main` and before any thread starts), `Env` and the byte-level `Net` operations, with the same `ker.caps` scope checks. The ambient `read_file` and `write_file` resolve paths against the working directory, as the evaluator does; for confinement, open a directory capability (`fs::open_read_dir` / `fs::open_write_dir`), whose operations cannot leave its root. A program may also handle these effects itself (for instance to mock files); performs its handlers do not catch still reach the host.

---

## 4. Embedding Ker in C and Python

The foreign function interface (FFI) is a generated C application binary interface (ABI): it specifies the symbols and machine-level types a host program can call. Save this example as `arithmetic.ker`:

```ker
pub fn add_checked(a: Int, b: Int) -> Int {
  a + b
}

fn main() ! Console {
  println(show(add_checked(20, 22)))
}
```

```sh
ker build --shared -o libarithmetic --emit-header arithmetic.h --emit-python arithmetic.py arithmetic.ker
```

This produces `libarithmetic.dylib` on macOS or `libarithmetic.so` on Linux, plus a C header and Python `ctypes` module. The library exports the entry file's non-generic `pub` functions (excluding `main`); private helpers stay internal, and a library does not need a `main`. Two exports whose names map to the same C symbol are a compile error (`E_NATIVE_UNSUPPORTED`); rename one. The generated header specifies an ABI version and hash and keeps runtime object headers private.

An exported function may perform only host effects (`Console`, `Clock`, `Rand`, `ReadFS`, `WriteFS`, `RuntimeStats`) besides diverging. A `pub fn` that performs a user effect (including `Throw`) is rejected with `E_NATIVE_UNSUPPORTED`, because nothing at the library boundary could handle it: handle the effect inside the library and export the handled function instead. `KT_STATUS_ABORT` is therefore not produced by exports. An export may not read `Args` or `Env` either (v1.2): a library cannot read the host process's command line or environment, so the host passes what it needs as arguments.

The example's entry point is `int32_t kt_export_add_checked(KtCtx *ctx, int64_t p0, int64_t p1, int64_t *out)`. The return code is a status, not the Ker function's result; read the output parameter only on success. A `Unit` result needs no output parameter.

| Runtime status (`runtime_v2.h`) | Generated header status | Meaning |
|---|---|---|
| `K_OK` = 0 | `KT_STATUS_OK` | Success. |
| `K_ABORT` = 1 | `KT_STATUS_ABORT` | Unhandled abort; reserved (exports cannot perform user effects). Discard it with `kt_ctx_abort_discard` before reusing the context. |
| `K_TRAP` = 3 | `KT_STATUS_TRAP` | Fatal trap or rejected entry; inspect the context for diagnostics. |

Status 2 (`K_YIELD` / `KT_STATUS_YIELD`) is how a native program carries a captured continuation (a `ctl` or `multi` operation's clause) from the operation to its handler. It never leaves a library call: exports cannot perform user effects, so every operation is handled inside the call that performs it.

### 4.1 Context lifecycle

Each opaque `KtCtx` owns its own heap, globals, and error state. Only use a context on its creating thread, one call at a time, and free it on that thread when no call is running. A call from another thread runs nothing and returns `KT_STATUS_TRAP`; `kt_ctx_error` on that thread then reports code 4 (`KT_ERR_THREAD`) with a message saying the context is pinned to its creating thread, and the context is not poisoned. `kt_ctx_free` from another thread does nothing. The runtime does not detect other misuse. Do not share pointers or handles between contexts. If Ker actually traps (overflow, failed contract, out of memory, etc.), it poisons that context, drains registered resources (including file descriptors and locks), and frees its managed heap. Other contexts remain healthy. Free the poisoned context and create a new one; there is no reset to a usable state.

| C function | Purpose |
|---|---|
| `kt_ctx_new()` | Create a context; returns NULL on failure. |
| `kt_ctx_free(ctx)` | Release the context and remaining resources. |
| `kt_ctx_poisoned(ctx)` | Check whether it has trapped. |
| `kt_ctx_error(ctx, &code, &span, &message)` | Read the error code, source span ID and static diagnostic string; returns nonzero when an error is recorded. Any output pointer may be NULL. |
| `kt_ctx_abort_discard(ctx)` | Drop the pending abort packet and restore the context to success status after an unhandled abort. |
| `kt_handle_drop(ctx, handle)` | Release an opaque handle an export returned (NULL is a no-op). Each handle is dropped once, on the context that produced it. |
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

The Python wrapper checks arguments before calling into the library: an `Int` (or sized integer) argument must be a Python `int` (not `bool`) within the parameter's range, or the call raises `TypeError` / `OverflowError` (for example `2**64 + 5` for an `Int`).

Typed scalar values cross directly. Two-float pairs use `KtAbiDual` (Python `Dual`); bytes and UTF-8 strings use `KtBytesView`, float arrays use `KtF64Slice` (pointer and element count). C input slices are copied into Ker storage; returned byte and float views borrow context-owned storage, valid until it is replaced by another returned view or invalidated by a trap or context destruction. Copy them if needed beyond that lifetime. Python marshals sequences into buffers and copies returned slices into Python objects; it does not promise end-to-end zero-copy. Other supported heap objects cross as opaque handles (`KtOpaqueHandle *`), not exposed mutable structs.

### 4.2 Validation at the boundary

Every export validates its arguments before running Ker code, and a rejected argument is a trap (`KT_STATUS_TRAP`, error code `KT_ERR_INVALID`) that poisons only that context:

- a handle must name an object that this context has returned at the parameter's type and that the host still holds a handle to from this context. NULL and any other handle are rejected, and so is a handle already dropped, as long as its memory has not been reused. A handle is the address of its object, and an object may have several types (the `None` of `Option[Int]` and of `Option[Fin[3]]` is one object): while the host holds any handle to it, the object is accepted at every type it was returned at. A value with no fields of its own (`None`, `Nil`, a function that captures nothing) is one object in every context, so its handle from one context is also valid in another that has returned it. Such an object never changes and holds nothing that belongs to a context. Every other object belongs to one context, and its handle is rejected in the others. A dropped handle must never be used again: the context may reuse its address for a new object, which the check then accepts;
- a `Char` must be a Unicode scalar value (not a surrogate, at most `0x10FFFF`);
- a `Fin[n]` must be in the range `0` to `n - 1`;
- a `KtBytesView` or `KtF64Slice` with a NULL `data` pointer must have length 0.

A `Bool` argument is normalised: any nonzero byte is `true`. A host owns each handle an export returns and must release it once with `kt_handle_drop`; the handle stays valid until then (or until the context traps or is freed). Dropping 100,000 handles in a loop leaves the context's `live_bytes` where it started.

In Python, handles are `KerHandle` objects. A method taking a handle accepts only a `KerHandle` of the parameter's type (otherwise, including for a raw integer, it raises `TypeError`) that is still open and belongs to the same context (otherwise `ValueError`). `KerHandle.close()` releases it (idempotent; also on garbage collection and at the end of a `with` block), and closing a `KerContext` invalidates its handles.

### 4.3 Calling C from Ker: `extern "C"` (v1.2)

The other direction: Ker code calls C functions that a package compiles from its own `[native]` sources ([Chapter 3](03-packages-and-tools.md), section 1.6). An `extern "C"` block declares them:

```text
// cmath/src/lib.ker, in a package whose ker.toml has
//   [native]  c_sources = ["csrc/cm.c"]  headers = ["csrc/cm.h"]
pub extern "C" {
  type Counter drop cm_counter_free
  fn cm_add(a: Int, b: Int) -> Int ! Foreign
  fn half(x: Float) -> Float = "cm_half" ! Foreign
  fn cm_str_len(s: String) -> Int ! Foreign
  fn cm_fill(k: Int, out buf: Bytes) -> I32 ! Foreign
  fn cm_counter_new(start: Int) -> Option[Counter] ! Foreign
  fn cm_counter_bump(c: Counter) -> Int ! Foreign
}
```

Each `fn` names its C symbol (the Ker name, or the string after `=`) and carries the operation-less `Foreign` effect. A block or an item may be `pub`.

**Where externs may appear.** Only in a package whose `ker.toml` has a non-empty `[native]` table (`E_EXTERN_NO_NATIVE`), so every package that reaches C needs `NativeFFI`, and its callers need `Foreign`, granted in `ker.caps` and pinned to its digest. The ABI string must be `"C"` (`E_EXTERN_ABI`). A symbol may not be `main`, a `kt_` runtime name, or a C11/POSIX reserved name such as `malloc`, `free`, `getenv`, `system` or `sqrt` (`E_EXTERN_SYMBOL`): wrap a libc function in a package shim with its own prefix. A symbol is declared once per package (`E_EXTERN_DUPLICATE`), and a handle's drop function (`type T drop f`) may not also be declared as a callable `fn`, in this package or another (`E_EXTERN_DUPLICATE`; close a handle early with `ffi::close(h)`). A single file has no `[native]` table, so it cannot declare externs:

```ker,compile_fail
extern "C" {
  fn cm_half(x: Float) -> Float ! Foreign
}

fn main() ! {Console, Foreign} {
  println(show(cm_half(2.0)))
}
```

**The header is the authority.** A package with externs must list its C headers in `[native] headers` (`E_EXTERN_NO_HEADER`). At build time Ker compiles a check unit that includes those headers and redeclares every extern's exact C prototype, so a mismatch between the Ker declaration and the C header (a wrong width, a missing parameter) fails the build with `E_EXTERN_SIG_MISMATCH` instead of corrupting the stack at run time. Two packages that declare one C symbol with different prototypes fail the same way.

**Marshaling.**

| Ker parameter or result | C |
|---|---|
| `Int`, `I8` … `U64` | `int64_t`, `int8_t` … `uint64_t`, by value |
| `Bool` | `uint8_t` (a result other than 0 or 1 traps) |
| `Float`, `F32` | `double`, `float` |
| `Unit` result | `void` |
| `String`, `Bytes` parameter | two arguments, `const uint8_t *ptr, size_t len`: borrowed for the call, never NUL-terminated (embedded NULs pass through) |
| `out buf: Bytes` parameter | the caller passes a capacity; C receives `uint8_t *buf, size_t cap, size_t *out_len` over fresh zeroed storage. Writing `*out_len > cap` traps; the call returns the `Bytes` (or `(result, Bytes)`). An extern has at most one `out` parameter |
| `type T drop f` | a foreign handle (below); `Option[T]` maps C `NULL` to `None` |

Callbacks, variadic functions, raw pointers, C structs, `String` results and a second `out` parameter are refused (`E_EXTERN_TYPE`).

**Foreign handles.** A pointer C returns for `type T drop f` never becomes a Ker value. The runtime stores it in a per-context handle table and gives Ker an unguessable 63-bit ID tagged with its type; `T` is opaque, distinct from every other handle type, and neither `Send`, `Eq` nor data. The pointer is passed back to C only for a live ID of the right type from the same context; a stale, closed, wrong-type or foreign-context ID traps before any C runs. `f(ptr)` runs exactly once: at the handle's last use (Perceus drop), at `ffi::close(h)` (idempotent), when a trap drains the context, or when the context is freed. A C function returning `NULL` for a non-`Option` handle traps.

**Effects, totality and trust.** `Foreign` stays in the row of every caller, and `ker audit` reports it (with each symbol, the package's native digest and its trust status) and never erases it. Every extern also carries `Diverge`: a `total fn` may not call an uncertified extern (`E_DIVERGENCE`), and `@exact` code may not run foreign code at all (`E_EXACT_FOREIGN`, checked like its fast contractions: Chapter 5). An explicit `ffi::close` in `@exact` code counts, since it runs the handle's drop function; a handle dropped at the end of its scope is memory management, which `@exact` allows. A handle's `drop` function is trusted to return and adds no `Diverge`, so a `total fn` may hold a handle and let it go. A `trust.ker` entry (Chapter 3, section 1.3) in the wrapper's own package certifies it as `trusted pure`: that wrapper's row drops `Foreign` and `Diverge`, so pure and `total` code may call it, while the audit still lists it, with every definition that may run it: its callers, a trait default that reaches it through another default, and a generic function whose bound may select an impl that reaches it. Only the wrapper's own call is certified: the extern called anywhere else, or taken as a value, keeps both effects, and a wrapper that takes or returns a function cannot be certified (`E_TRUST_FOREIGN`). Wrappers that touch foreign handles cannot be certified (`E_TRUST_FOREIGN_HANDLE`), and a certified wrapper reaches another thread (`par_map`, `isolate`, `task::spawn`, by any route: an alias, a closure, a parameter or a field) only with `thread_safe = true` (`E_FOREIGN_NOT_THREAD_SAFE`): pure is not the same as thread-safe.

**Running.** Foreign code runs natively only. Whether code calls C is read from the lowered program, which both back ends run: every call in it is to one known function, so it says exactly what runs. Plain `ker run` compiles and runs natively when `main` or a top-level `let` runs an extern (a parameter default runs only where a call omits the argument, a generic function only through the impls its call's types select: `get(31)` runs `Val[Int]`, even when `Val[Bool]` calls C, and a supertrait method or an iterator only where the selected impls run it); `--eval`, `--record`, `--replay` and the REPL refuse it before running anything (`E_EVAL_FOREIGN`, exit 2). A hermetic unit test reaches C only through certified wrappers. An `itest` may call externs directly and is never cached. In `ker test` and `ker doc --test`, a top-level constant whose initializer calls an extern is not built on the evaluator, so the tests and examples that never read it still run there. `ker test` runs a test that reaches an extern natively; a documentation example runs only on the evaluator, so one that reads such a constant fails with `E_EVAL_FOREIGN` (an example with neither `main` nor tests reads the constants it declares).

`ker test --asan --no-cache PACKAGE_DIR` rebuilds or reuses instrumented native objects and reruns the selected tests. ASan and UBSan apply to native tests that reach C. Other tests still run on the evaluator. Without `--no-cache`, native passes are cached separately for sanitized and ordinary builds. A selection with no native tests produces `E_NO_NATIVE_TESTS` under `--asan`.

The evaluator handles property sampling, shrinking and replay. A selected property that runs C, even through a certified wrapper, produces `E_NATIVE_PROPERTY_UNSUPPORTED` before any tests run. Checking a property runs more than its body: building each generated `Set`, `Dict` or `SortedDict` compares its elements with their `Ord` impl (also while shrinking), each generated value whose type has an `invariant` is checked, and an effect law compares its observations and its handlers' states with their `Eq` impls; a property counts as running C when any of these does. Use a unit test for that call or select other tests with `--filter`.

---

## 5. Verification and the Prover Oracle

The contract prover can discharge a check statically, meaning it establishes that the condition always holds in the checked domain. Normally the compiled program can omit proved checks. `--contracts=verify-proved` instead checks at run time everything the prover discharged, marked as proved: a function's proved (non-`spec`) `requires` and `ensures`, proved `assert`s and `decreases` measures (which run in every mode; this mode only changes what their failure means), and the proved domain obligations of indexing (array indices, also in assignment targets, and `Dict` / `SortedDict` / `Index` key reads), divisors (`%`, `int::quot`, `int::rem`) and `array::dot` lengths, also when written as a pipe or a method call. A proved callee precondition is covered by the callee's own `requires` check. Domain obligations are proved only in `total` contexts (in a plain `fn` they keep their ordinary checks), and `spec` contracts are never treated as proved (`--release` erases them). Running a program this way tests the prover's soundness (its ability to prove only true claims). If a statically proved check fails at runtime, the diagnostic is `E_PROVER_SOUNDNESS_BUG`, not an ordinary contract or bounds failure. This is a valuable regression check, not a proof that the compiler has no bugs.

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
| `may_trap` / `may_overflow` | Conservative summaries of potential traps and checked integer arithmetic overflow in the code a row runs, through every function, impl method, trait default body and local `fn` it may call; a definition that `may_overflow` also `may_trap`. |

Totality and allocation guarantees are distinct: a `total fn` establishes termination and domain safety, while `@fbip(0)` checks the native allocation budget. A proved domain check does not rule out representation limits such as integer overflow or out-of-memory traps.
