# Ker Tutorial — Notation as a Tool of Thought

Ker is a compiled functional language built around one rule: **nothing ambient**.

Everything a function can do, need, assume, and guarantee appears in its signature. Everything else is an immutable value. Five primitives carry the whole language: **values**, **functions**, **questions (`effect`)**, **answers (`handle` / `with`)**, and **propositions (`requires` / `ensures` / `test`)**.

> **Quick CLI map:** `ker run file.ker` runs a program · `ker check file.ker` checks types, effects, and contracts · `ker test file.ker` runs unit and property tests · `ker fmt file.ker` formats to stdout (`--write` in place, `--check` in CI) · `ker audit file.ker` lists every effect, capability, and overflow/trap site · `ker doc --test file.md` runs fenced `ker` doctests · `ker repl` starts an interactive session. For deeper conceptual guides see [The Ker Book](docs/book/README.md); for the full spec see [docs/reference/01-surface-and-effects.md](docs/reference/01-surface-and-effects.md).

---

## Why Think in Ker? Three 15-Line Programs

### 1. Handler order *is* transaction semantics

A function asks typed questions (`load`, `save`, `fail`) without knowing who answers them:

```ker
alias Bank = Dict[String, Int]

effect Store {
  load(key: String) -> Int
  save(key: String, value: Int) -> Unit
}

effect Fail { fail(msg: String) -> Never }

pub total fn transfer(from: String, to: String, amount: Int) ! {Store, Fail}
  requires amount > 0
{
  save(from, load(from) - amount)
  save(to, load(to) + amount)
  if load(from) < 0 { fail("overdraft: {from}") }
}
```

Handle `Fail` *inside* `Store`, and a failed transfer keeps its partial writes. Flip the two lines so `Fail` is *outside* `Store`, and a failed transfer rolls back atomically — no `try`/`catch`, no mock framework, no mutable globals (full runnable version in [examples/01_bank_effects.ker](examples/01_bank_effects.ker)).

### 2. One probabilistic model, two inference engines

Write the generative model once using a `multi` effect (`flip` can resume twice; `reject` returns `Never`):

```ker
effect Dist {
  multi flip(p: Float) -> Bool
  reject() -> Never
}

pub total fn rain_given_wet() -> Bool ! Dist {
  let rain = flip(0.2)
  let p_wet = if rain { 0.8 } else { 0.1 }
  if flip(p_wet) { rain } else { reject() }
}
```

Answer `flip` by resuming *both* `true` and `false` and weighting the answers, and you get **exact Bayesian inference**. Answer `flip` with `uniform() < p` and you get **Monte Carlo rejection sampling** on the exact same `rain_given_wet` function (see [examples/03_bayesian_inference.ker](examples/03_bayesian_inference.ker)).

### 3. Backpropagation as a 20-line pure handler

With `ctl` operations, code *before* `resume` is the forward pass, and code *after* `resume` is the backward pass — reverse-mode automatic differentiation with zero global mutable tapes (see [examples/08_reverse_ad_ml.ker](examples/08_reverse_ad_ml.ker)).

---

## 1. Values, Numbers, and Law Zero

Primitive types: `Int` (64-bit signed, traps on overflow; fixed-width `I8`/`I16`/`I32`/`U8`/`U16`/`U32`/`U64` also exist), `Float` (64-bit IEEE-754; also `F32`), `Bool`, `String` (UTF-8), `Bytes`, `Unit` (`()`).

```ker
fn square(x: Float) -> Float = x * x

fn main() ! Console {
  let y = square(3.5)
  println("3.5^2 = {y:.2f}")
}
```

### Everyday syntax rules
- **Separate statements** with a newline or, on the same line, `;`. A block takes the value of its final expression without a trailing `;`. Braces also enclose records like `{ x: 1 }`. Discarding a non-`Unit` value is a compile error — write `let _ = expr` when you mean to ignore it.
- **Booleans:** `and`, `or`, `not` (with `==`, `!=`, `<`, `<=`, `>`, `>=`).
- **Division & modulo:** `/` is real (`Float`) division — `Int / Int` is a compile error. Use `floor_div(a, b)` for Python-style floored integer division and `%` for floored modulo (`-1 % 5 == 4`). Truncating division lives in `std::int` (`int::quot`, `int::rem`).
- **Comments:** `// line comment` and `/// doc comment`.
- **Strings & formatting:** `"{name}: {loss:.4f}"` supports Python-style format specs (`.4f`, `04d`, `>10`, `.2e`, `.1%`). Escape literal braces as `{{` / `}}`, or use raw strings `r"\d{4}"` / `r#"say "hi""#`. `len(s)` is O(1) UTF-8 byte length; use `str::char_len(s)` or `str::chars(s)` for Unicode code points.

### Law Zero: One coherent `==` and `<` everywhere
In Ker, `Ord` is a true refinement of `Eq`: **`a == b` iff `cmp(a, b) == Equal`**, and **`a < b` iff `cmp(a, b) == Less`**.

- **`Float` and `F32`:** Arithmetic (`+`, `-`, `*`, `/`, `sqrt`) uses standard IEEE-754 hardware instructions (`1.0 / 0.0 == inf`). Comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`, and `Ord::cmp`) use **NumPy total order everywhere**: `-0.0 == 0.0`, `-inf < finite < +inf`, and all `NaN`s are equal and sort strictly last. Sorting or putting floats in a search tree or `Dict` never silently breaks on `NaN`.
- When you specifically want IEEE-754 unordered comparisons (`NaN != NaN`), call `float::ieee_eq`, `float::ieee_lt`, etc., or `float::is_nan(x)` / `float::is_finite(x)`.

---

## 2. Structs, Sum Types, and Collections

Structs and structural records use **`:`** everywhere (declarations, literals, updates, and patterns):

```ker
struct Point { x: Float, y: Float }

type Shape = Circle { radius: Float } | Rect { width: Float, height: Float }

total fn area(s: Shape) -> Float {
  match s {
    Circle { radius } => 3.141592653589793 * radius * radius,
    Rect { width, height } => width * height,
  }
}
```

- **Tuples & patterns:** Destructure tuples (`let (a, b) = pair`) or index them (`pair.0`, `pair.1`). Bind whole matched values with `pat as name` (`Some(x) as opt => ...`).
- **Updates & dot calls:** Immutable copy-with-update is `Point { ..p, x: 5.0 }` (or `{ ..r, x: 5.0 }` for anonymous records). Any function in `Point`'s module taking `Point` first can be called as `p.norm()`.
- **Encapsulation (`opaque`):** `pub opaque struct Secret { ... }` hides fields outside its module and does not auto-derive external `Eq`/`Ord`/`Show` unless the module opts in.
- **Aliases (`alias`):** `pub alias` works for both types (`alias Bank = Dict[String, Int]`) and effect rows (`alias Console = {Stdout, Stderr, Stdin}`).

### Collections (`[...]` for data, `{...}` for blocks & records)

| Collection | Literal / Constructor | Ordering & Equality | Notes |
|---|---|---|---|
| `Array[a]` | `[1, 2, 3]` | Indexed `0..len(xs) - 1` | Contiguous COW buffer; `xs.map(f)`, `xs.filter(p)`, `xs.push(v)`, `array::unique(xs)` |
| `Dict[k, v]` | `["a": 1, "b": 2]`, empty `[:]` | **Insertion-ordered**; `==` is **order-sensitive** (`d1 == d2 <=> d1.entries() == d2.entries()`) | Derives `Ord`; use `dict::same_bindings(a, b)` for order-independent equality |
| `SortedDict[k, v]` | typed `["a": 1]` or `sorted_dict::empty()` | **Sorted key order**; canonical order-independent `==` & `Ord` | `sd.range(lo, hi)` (half-open `[lo, hi)`), `min_entry()`, `max_entry()` |
| `Set[k]` | `set::empty()` | **Canonical sorted set** (order-independent `==`, sorted iteration, `Ord`) | Use `array::unique(xs)` when you want insertion-order deduplication |
| `std::list::List[a]` | `use std::list::{List, Cons, Nil}` | Algebraic singly-linked list | Opt-in via `std::list` for recursive/FBIP algorithms |

```ker
fn bump_scores(scores: Dict[String, Int]) -> Dict[String, Int] {
  var out: Dict[String, Int] = [:]
  for (name, score) in scores {
    out[name] = score + 1
  }
  out
}
```

Iterating a `Dict` or `SortedDict` yields `(key, value)` pairs directly. `len(x)` works on any type implementing `trait Len` (`String`, `Bytes`, `Array`, `Dict`, `SortedDict`, `Set`).

---

## 3. Local `var`, Loops, and `with`

Every value in Ker is logically immutable — copying `let snap = grid` never aliases later updates — yet writing imperative loops feels completely natural:

```ker
total fn sum_squares(n: Int) -> Int {
  var total = 0
  for i in range(0, n) {
    total += i * i
  }
  total
}
```

- **Zero-copy updates:** `cfg.port = 8080`, `grid[i][j] = v`, and `particles[i].pos.x += dx` mutate uniquely owned values **in place** (via Perceus reuse), and copy only the touched path if another variable still holds a snapshot.
- **`for` snapshot rule:** `for x in xs { ... }` iterates over the value of `xs` at loop entry; updating `xs` inside the loop never invalidates iteration.
- **`var` as a scoped `State@x` handler:**
  - An uncaptured local `var` compiles as a plain zero-overhead local variable — pure functions stay pure.
  - When a closure or `with` block captures an outer `var`, it works like a scoped effect handler installed at that `var` declaration. The closure can read and update the `var` while the `var` is in scope, and the compiler prevents the closure from escaping that scope or crossing thread boundaries (not `Send`) — using the exact same check as scoped file capabilities.
- **`with` is literally a callback desugaring:**
  - `with f(args)` followed by `rest` means **`f(args, fn() { rest })`**.
  - `with x <- f(args)` followed by `rest` means **`f(args, fn(x) { rest })`**.

Because captured `var`s are scoped effects, `with` has zero magic exceptions — it obeys the literal rewrite everywhere.

---

## 4. Effects, Handlers, Capabilities, and Errors

Side effects appear after `!` in a function's signature (`fn greet(s: String) ! Stdout`). No `!` clause means **pure**: no I/O, no ambient state, no unhandled errors.

### Four operation kinds

```ker
// plain: call-like (tail-resumptive by default)
effect Meter { tick() -> Unit }

// ctl: one-shot control (may skip or run code after resume)
effect Yield[a] { ctl yield(value: a) -> Unit }

// multi: may resume more than once; `-> Never`: abortive (unwinds + runs finally)
effect Choice {
  multi choose() -> Bool
  fail() -> Never
}

// cap: must hold an explicit handle `v: Vault@s`
cap effect Vault { read_secret(name: String) -> Result[String, String] }
```

- **Plain operations (the 95% case):** Every path in a plain op's handler clause must end in **either a tail `resume(...)` or a `Never` expression** (such as `throw(...)`). Forgetting `resume()` is caught at compile time.
- **`ctl` operations:** One-shot control — omit `resume`, defer it, or run post-processing after `resume(v)` (as in `RevAD`).
- **`multi` operations:** May resume zero, one, or many times (as in `Dist::flip`).
- **`-> Never` operations:** Unwind inner `finally` clauses in LIFO order before running the handler clause; `resume` is not bound.
- **`cap effect`:** No anonymous performs. Opening a capability (`with dir <- fs::open_read_dir("./data")`) mints a confined handle enforced by the OS kernel (`openat2` / dirfd) that cannot escape its `with` block or follow `..`/symlinks outside `./data`.

### Handler state & deterministic `finally`

```ker
effect Tick { tick() -> Unit }

total fn counted(body: () -> a ! {Tick | e}) -> (a, Int) ! e {
  handle body() state n = 0 {
    return(x) => (x, n),
    tick() => {
      n += 1
      resume()
    }
  }
}

total fn run_counted() -> (Int, Int) {
  with counted()
  tick()
  tick()
  42
}

test "handler state counts ticks" {
  assert run_counted() == (42, 2)
}
```

- Handler `state` travels **per branch** if a `multi` effect forks a continuation, whereas an outer `var` is shared across branches.
- Add `finally => cleanup()` to run deterministic cleanup on normal return, abort/`Throw`, or cancellation (with handler `state` in scope). For row-polymorphic handlers with `finally`, add `where OneShot[e]` so outer `multi` effects cannot duplicate cleanup.
- **Fatal traps skip `finally`.** A trap (integer overflow, an out-of-bounds index, division by zero, a failed contract check) ends the program immediately with exit code `3`, in the interpreter and in native executables alike, and no `finally` clause runs, not even an outer one when the trap happens inside a `finally`. An unhandled `Throw` also ends the program without running `finally`. `finally` is for cleanup on the paths the program itself controls: normal return, a handled `Throw` or `-> Never` abort, and a `ctl` clause that drops its continuation.

The cleanup callback below runs in the caller's row `e`, and an outer `-> Never` operation unwinds it *before* its own clause runs (`state` may carry a type: `state n: Int = 0`):

```ker
effect Tick { tick() -> Unit }

effect Stop { stop() -> Never }

fn metered(body: () -> a ! {Tick | e}, cleanup: (Int) -> Unit ! e) -> a ! e where OneShot[e] {
  handle body() state n: Int = 0 {
    return(x) => x,
    tick() => {
      n += 1
      resume()
    }
    finally => cleanup(n),
  }
}

test "inner `finally` runs before the outer `-> Never` clause" {
  var log = []
  let code = handle {
    let _ = metered(fn() {
      tick()
      stop()
    }, fn(n) {
      log = log.push("cleanup {n}")
    })
    0
  } {
    return(x) => x,
    stop() => {
      log = log.push("stop")
      1
    }
  }
  assert code == 1 and log == ["cleanup 1", "stop"]
}
```

### Typed errors: `Throw`, `?`, and `attempt`
- `?` turns `Result[a, e]` into `a ! Throw[e]`.
- Inside a function or method whose row has `Throw[Error]`, any `Throw[t]` with a `ToError[t]` impl converts automatically at the boundary.
- `with attempt()` is the exact inverse of `?`: it converts `Throw[e]` back into `Result[a, e]`.
- Unhandled `Throw` in `main` prints a clean message and exits with code **`1`**; fatal traps (e.g. out-of-bounds or integer overflow) exit with **`3`**.

```ker
fn check_port(n: Int) -> Result[Int, String] {
  if n > 0 and n < 65536 { Ok(n) } else { Err("invalid port") }
}

fn load_port(n: Int) -> Int ! Throw[Error] {
  check_port(n)?
}

fn try_load(n: Int) -> Result[Int, Error] {
  with attempt()
  load_port(n)
}

test "attempt inverts ?" {
  assert try_load(8080) == Ok(8080)
  match try_load(-1) {
    Ok(_) => assert false,
    Err(e) => assert e.message() == "invalid port",
  }
}
```

---

## 5. Contracts, Mathematical `total fn`, and Unified `test`

- **`requires` / `ensures` / `invariant`:** Non-recursive O(1) pure predicates verified statically where possible and checked at runtime otherwise (`result` is bound contextually inside `ensures`). An `invariant` is checked wherever a value of its type is made, and a field assignment makes one: change fields that depend on each other in one update, `p = P { ..p, a: 1, b: 2 }`.
- **`spec requires` / `spec ensures` / `spec invariant`:** Arbitrary (even recursive) specifications checked in `ker test` and debug builds, erased in `--release`.
- **Mathematical `total fn`:** Marking a function `total fn` is a real mathematical guarantee:
  1. **Termination is proved statically** (structural recursion or a proved decreasing measure — no hidden runtime termination traps).
  2. **Every domain precondition is discharged statically** (`xs[i]`, `d[k]`, division/modulo by zero, `last` on empty, callee `requires`) via `requires`, branch guards, `for i in range(0, len(xs))`, `indices()`, `enumerate()`, or `.get()` — otherwise the compiler asks you to prove or lift it (`E_TOTAL_OBLIGATION`).
  3. **Plain `fn`** keeps Day-1 runtime checks so prototypes stay effortless. Hardware limits (64-bit `Int` overflow, OOM, stack limit) sit outside `total fn` and are surfaced explicitly by `ker audit`.
- **Unified `test` (unit & property tests):** A unit test has no parameters; a property test adds typed parameters and returns `Bool` so the runner can generate random cases and shrink counterexamples automatically. Tests are hermetic (no direct host I/O).

```ker
total fn safe_avg(xs: Array[Int]) -> Int
  requires len(xs) > 0
{
  var acc = 0
  for i in range(0, len(xs)) {
    acc += xs[i]
  }
  floor_div(acc, len(xs))
}

test "safe_avg unit" {
  assert safe_avg([10, 20, 30]) == 20
}

test "abs_val is non-negative" (x: Int) {
  x <= -1000000 or abs(x) >= 0
}
```

---

## Next Steps

- **Read [The Ker Book](docs/book/README.md):**
  - [How to Think in Ker](docs/book/00-how-to-think-in-ker.md) — value semantics, Perceus reuse, Law Zero, `total fn`, and effect handlers in depth.
  - [Cookbook](docs/book/01-cookbook.md) — five complete recipes: JSON/CSV CLI, confined file I/O + `ker audit`, deterministic replay, `par_map`/isolates/`Shared`, and CPU tensors + `ad::grad` + StableHLO + DLPack.
  - Migration guides: [Coming from Python](docs/book/02-coming-from-python.md), [Coming from Rust](docs/book/03-coming-from-rust.md), and [Coming from Haskell](docs/book/04-coming-from-haskell.md).
- **Consult the Reference Manual (`docs/reference/`):**
  - [Chapter 1: Surface, Values, Effects, and Contracts](docs/reference/01-surface-and-effects.md)
  - [Chapter 2: Memory, In-Place Reuse, and Native Embedding](docs/reference/02-memory-fbip-ffi.md)
  - [Chapter 3: Packages, Builds and Tools](docs/reference/03-packages-and-tools.md)
  - [Chapter 4: Concurrency and the Standard Library](docs/reference/04-concurrency-and-stdlib.md)
  - [Chapter 5: Tensors and Automatic Differentiation](docs/reference/05-tensors-and-ad.md)
- **Explore [`examples/`](examples/)** and **[SECURITY_THREAT_MODEL.md](SECURITY_THREAT_MODEL.md)**.
