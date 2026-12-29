# Coming from Rust

Rust and Ker agree on a lot: no null, no data races, algebraic data types with exhaustive `match`, errors as values with `?`, traits with associated types and an orphan rule, and native code through an ahead-of-time compiler. They disagree on how to make mutation safe. Rust gives each value one owner and checks borrows at compile time. Ker makes every value immutable and recovers in-place updates by counting references at run time. This chapter maps the Rust habits you have onto Ker, and says plainly where Rust remains the better tool.

Every `ker` block is a complete program, checked in CI on both of Ker's backends.

---

## 1. Ownership and borrowing vs value semantics

In Rust, mutating a vector means holding the only mutable borrow of it, and the borrow checker proves no one else can observe the change. In Ker there is nothing to borrow: you write the update, and the language guarantees no other name can see it.

```rust
struct Vec2 { x: f64, y: f64 }
struct Particle { pos: Vec2, vel: Vec2 }

fn step(ps: &mut [Particle], dt: f64) {
    for p in ps.iter_mut() {
        p.pos.x += p.vel.x * dt;
        p.pos.y += p.vel.y * dt;
    }
}
```

```ker
struct Vec2 { x: Float, y: Float }

struct Particle { pos: Vec2, vel: Vec2 }

/// Advance every particle by `dt`; uniquely owned input is updated in place.
fn step(ps: Array[Particle], dt: Float) -> Array[Particle] {
  var out = ps
  for i in range(0, len(out)) {
    out[i].pos.x += out[i].vel.x * dt
    out[i].pos.y += out[i].vel.y * dt
  }
  out
}

fn main() ! Console {
  let start = [Particle { pos: Vec2 { x: 0.0, y: 0.0 }, vel: Vec2 { x: 1.0, y: 2.0 } }]
  let later = step(step(start, 0.5), 0.5)
  println("{later[0].pos.x} {later[0].pos.y}; start is still {start[0].pos.x}")
}
```

This prints `1.0 2.0; start is still 0.0`. `start` is still in use after the call, so the first `step` copies the array once and the second updates that copy in place. In Rust you would have had to write `.clone()` yourself to keep `start`; in Ker the copy happens exactly when it is needed and never otherwise.

How it works: the native compiler uses **Perceus** reference counting. Every heap value carries a count of references; an update that consumes the last reference (count 1) reuses the memory in place, and an update of a shared value copies only the part that changes. There are no lifetimes, no `&` versus `&mut`, and no `Rc<RefCell<T>>`, because there is no shared mutable state to manage.

The trade, stated plainly:

- Rust's guarantee is static and free at run time. Ker's in-place reuse is decided by a reference-count check when the program runs. The check is cheap, but reference counting itself costs increments and decrements that Rust does not pay, and values shared between threads use atomic counts.
- You can make reuse a compile-time promise: `@fbip(0)` on a function means "zero fresh allocations on uniquely owned input", and the native build rejects the function if it cannot verify that. `ker check --perf` points at the exact place where a second reference forces a copy. See [How to Think in Ker, section 4](00-how-to-think-in-ker.md#4-values-without-aliasing-mutation-without-copies).
- Ker never gives you a raw pointer or `unsafe`. You cannot hand-tune memory layout the way `#[repr(C)]` and pointer arithmetic allow.

---

## 2. `Result` plumbing vs `Throw[e]` and `?`

Ker's `?` does what Rust's does, but the error travels as an effect, `Throw[E]`, instead of in the return type. A function that may fail says so after `!`, its return type stays the success type, and `attempt` turns the effect back into a `Result` wherever you want one.

```rust
#[derive(Debug)]
enum ParseError { Empty, NotANumber(String) }

fn parse_age(s: &str) -> Result<i64, ParseError> {
    let t = s.trim();
    if t.is_empty() { return Err(ParseError::Empty); }
    t.parse().map_err(|_| ParseError::NotANumber(t.to_string()))
}
```

```ker
type ParseError = Empty | NotANumber(String)

fn parse_age(s: String) -> Int ! Throw[ParseError] {
  let t = str::trim(s)
  if t == "" { throw(Empty) }
  match str::parse_int(t) {
    Ok(n) => n,
    Err(_) => throw(NotANumber(t)),
  }
}

/// Generic over any effects `e` the body has: `retry` adds none of its own.
fn retry(times: Int, body: () -> Result[a, x] ! e) -> Result[a, x] ! e
  requires times > 0
{
  var last = body()
  for _ in range(1, times) {
    match last {
      Ok(_) => return last,
      Err(_) => {
        last = body()
      }
    }
  }
  last
}

fn main() ! Console {
  println(show(attempt(fn() { parse_age(" 42 ") })))
  println(show(attempt(fn() { parse_age("") })))
  println(show(attempt(fn() { parse_age("forty") })))
  var calls = 0
  let r = retry(3, fn() {
    calls += 1
    if calls < 2 { Err("flaky") } else { Ok(calls) }
  })
  println(show(r))
}
```

Output:

```text
Ok(42)
Err(Empty)
Err(NotANumber("forty"))
Ok(2)
```

Differences worth knowing:

- **Conversion.** Rust's `?` converts errors through `From`. Ker's converts through the single-parameter trait `ToError[t]`, and only into the standard `Error` type: a function or method whose row has `Throw[Error]` accepts any `Throw[t]` that has a `ToError[t]` impl. Different error types can also coexist in one signature (`! {Throw[IoError], Throw[ParseError]}`) and be handled separately, without an enum that wraps them all.
- **Panics.** Rust's `panic!` and Ker's *traps* (overflow, an index out of range, a failed contract, `panic(...)`) both stop the computation. Ker has no `catch_unwind`: a trap ends the program with exit code 3 and runs no cleanup code. To survive one, run the code in an isolate (`isolate::run`), which returns the trap as an `Err` at a boundary you chose.
- **Overflow.** Rust checks integer overflow in debug builds and wraps silently in release builds unless you opt in. Ker checks `Int` arithmetic in every build.

---

## 3. Traits, generics and async vs effects

Rust abstracts over "what a function may do" with traits: inject a `&dyn Clock` or a generic `C: Clock` to make time testable, and use `async fn` for code that waits. Ker uses effects for both, and because a generic function can be polymorphic in its callback's effects (the `! e` in `retry` above), one helper works with callbacks that print, fail, read files or do nothing at all. Rust cannot write one `retry` that works for both a synchronous closure and an `async` one; Ker has no such split, because there is no `async` keyword: a function that waits performs an effect, and its row says so.

```rust
trait Clock { fn now_ms(&self) -> i64; }

fn seconds_left(clock: &dyn Clock, deadline_ms: i64) -> i64 {
    (deadline_ms - clock.now_ms()).div_euclid(1000)
}
```

In Ker the clock is the built-in `Clock` effect, and a test answers it with a handler (the [Python guide](02-coming-from-python.md#tests-use-handlers-not-mocks) shows the full program). Nothing is threaded through parameters, and production code calls the real clock with no wrapper type.

Ker's traits are deliberately smaller than Rust's:

- one type parameter per trait (no multi-parameter traits), with associated types;
- no `dyn Trait`: for a list of things with different behaviour, use a record of functions;
- no higher-kinded types, so no generic `Iterator` adaptors over arbitrary containers; `map`, `filter` and `fold` are resolved by the container's type;
- an orphan rule like Rust's: an `impl` lives with the trait or with the type;
- traits can state executable **laws** that `ker test` checks against every impl ([reference chapter 3, section 4.2](../reference/03-packages-and-tools.md#42-l1-executable-laws-and-unlawful)).

For concurrency, Ker 1.0 has `par_map` (data parallelism over pure functions on a work-stealing pool), isolates (`isolate::run`, threads that share no mutable state), `Shared` cells for read-mostly shared state, and cooperative, deterministic task groups (`task::group`). It has no async I/O runtime comparable to Tokio.

---

## 4. `unwrap` vs `total fn` and contracts

Rust makes failure explicit in types (`Option`, `Result`), but indexing (`v[i]`) and `.unwrap()` still panic at run time. Ker has the same run-time checks in a plain `fn`, and a stronger mode for code that should never fail: a `total fn` must terminate and must prove, before the program runs, that every index, key, divisor and callee precondition is valid.

```ker
total fn clamp(x: Int, lo: Int, hi: Int) -> Int
  requires lo <= hi
  ensures result >= lo and result <= hi
{
  if x < lo { lo } else if x > hi { hi } else { x }
}

total fn first_or(xs: Array[Int], fallback: Int) -> Int {
  if len(xs) > 0 { xs[0] } else { fallback }
}

test "clamp and first_or" {
  assert clamp(15, 0, 10) == 10
  assert clamp(-3, 0, 10) == 0
  assert first_or([], 7) == 7
}

test "clamp stays in range" (x: Int, lo: Int, span: Int) {
  span < 0 or (clamp(x, lo, lo + span) >= lo and clamp(x, lo, lo + span) <= lo + span)
}
```

`requires` states what callers must establish; inside a `total fn` the caller's own facts must prove it. `ensures` states what the function guarantees (`result` is the return value); when the prover cannot establish it, it stays a run-time check. `xs[0]` in `first_or` needs no `unwrap` and cannot panic, because the guard proves the index valid. Remove the guard and the function no longer compiles (`E_TOTAL_OBLIGATION`).

Integer overflow, running out of memory and stack exhaustion are outside what `total fn` proves; `ker audit` reports them separately (`may_overflow`, `may_trap`).

---

## 5. Cargo, `build.rs` and supply-chain trust

Cargo runs code at build time: `build.rs` scripts and procedural macros from any crate in the dependency tree execute with your user's full authority when you build. Ker's package manager is built so that **building never runs code from a package or its dependencies**:

- `ker.toml` is declarative. Keys such as `build`, `build-script`, `scripts`, `hooks` or `proc-macro` are rejected (`E_BUILD_SCRIPT_FORBIDDEN`), and Ker has no macros.
- Dependencies resolve from local paths, local registry mirrors and vendored git checkouts, never the network. `ker.lock` pins each one by the SHA-256 digest of its source tree.
- A dependency gets no capabilities (file system, network, processes, console, clock, randomness) unless the root package grants them in `ker.caps`, pinned to that dependency's digest. An upgraded or modified dependency loses its grant.

C code is packaged as data. A package's `[native]` table lists C sources, include directories, headers, libraries and `pkg-config` names, never compiler flags or commands:

```toml
[native]
c_sources = ["csrc/fast_add.c"]
include_dirs = ["csrc"]
libs = ["m"]
```

Such a package requires the `NativeFFI` capability, and every consumer must grant it for the package's exact digest in `ker.caps`; editing the C file changes the digest and invalidates the grant, so a change to native code always gets a new review.

**Boundary:** Ker 1.0 can package and link C code this way, and C or Python can call into Ker (`ker build --shared` generates a C header and a Python module). But Ker source has no syntax yet for declaring and calling a foreign C function. Rust's `extern "C"` blocks have no Ker equivalent in this release.

---

## 6. Where Rust still wins

- **Control over cost.** No reference counting, no checked arithmetic unless you ask, `#[repr(C)]` layouts, raw pointers and `unsafe` when you need them, and zero-cost static borrowing. Ker's own benchmark report, [BENCHMARKS.md](../../BENCHMARKS.md), measures this on one machine: Rust's `slice::sort` beats Ker's native `Array::sort` on random input, Rust's `HashMap` beats Ker's `Dict` on inserts and lookups, and a handwritten C natural merge sort beats Ker's `list::sort`. Ker's sorts and dictionaries also keep value semantics (an aliased collection is copied, never mutated), which the Rust and C versions do not pay for.
- **Ecosystem and platforms.** crates.io, mature async I/O (Tokio), GPU and SIMD crates, embedded targets and Windows. Ker targets macOS and Linux through a C compiler and has no hosted package registry. Tensors run on the CPU by default; since v1.1, `std::device` runs `@kernel` functions on opt-in GPU and accelerator plugins (Apple Silicon Metal, OpenXLA PJRT) that `ker.caps` pins by SHA-256, beside StableHLO export and DLPack. That covers whole-kernel offload, not the breadth of Rust's GPU and SIMD crates.
- **Calling C.** Rust can declare and call any C function today; Ker can be called from C but cannot yet call C from Ker source.

What Ker offers in return: value semantics without lifetime annotations, effects in every signature (so `ker audit` can say exactly what a dependency can do), builds that never execute dependency code, totality checking, and one mechanism for errors, state, generators, dependency injection and test doubles.

---

## Quick reference

| Rust | Ker |
|---|---|
| `let mut x = 1;` | `var x = 1` |
| `struct P { x: f64 }` / `P { x: 1.0 }` | `struct P { x: Float }` / `P { x: 1.0 }` |
| `P { x: 5.0, ..p }` | `P { ..p, x: 5.0 }` |
| `enum E { A, B(i64) }` | `type E = A \| B(Int)` |
| `Option<T>` / `Result<T, E>` | `Option[T]` / `Result[T, E]` |
| `fn f() -> Result<T, E>` + `?` | `fn f() -> T ! Throw[E]` + `?` |
| `.unwrap()` | `match`, or a `total fn` that proves the case away |
| `impl Trait for T` | `impl Trait[T] { ... }` |
| `fn f<T: Ord>(x: T)` | `fn f(x: a) where Ord[a]` |
| `&dyn Trait` | a record of functions, or an effect |
| `#[test]` / `proptest!` | `test "name" { ... }` / `test "name" (x: Int) { ... }` |
| `rayon::par_iter().map(f)` | `par_map(xs, f)` |
| `std::panic::catch_unwind` | `isolate::run(f)` |
| `build.rs` | none: builds never run package code; `[native]` declares C sources as data |
