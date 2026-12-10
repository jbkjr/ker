# How to Think in Ker

In his 1979 Turing Award lecture, *Notation as a Tool of Thought*, Kenneth Iverson argued that a good notation does more than record ideas you already had: it makes some ideas easy to have. Ker tries to be that kind of notation for programs that compute, talk to the outside world and must be trusted afterwards. This chapter covers the five ideas the rest of the language is built from, and the habits of thought each one rewards.

Every fenced `ker` block in this chapter is a complete program. CI runs each one on the reference evaluator and as a native binary under the address and undefined-behaviour sanitizers, and requires the same output from both. Output quoted in the text and in `text` blocks was produced by Ker 1.0, with `...` where a long output is cut.

---

## 1. Nothing ambient

Most languages let any function reach things that are not in its signature: global variables, the file system, the clock, the network, exceptions thrown from deep inside a library. Those things are *ambient*: always there, never declared. Ker has one rule against them:

> **Everything a function can do, need, assume and guarantee appears in its signature. Everything else is an immutable value.**

There is one deliberate exception, for development only: `debug_trace(label, v)` prints `label` and `v` to standard error and returns `v` without declaring an effect, so you can trace a pure function without changing its signature. It is a compile error in a `--release` build (`ker build --release`, `ker check --release`), and `ker audit` marks every function that reaches it.

Five primitives carry that rule:

| Primitive | Written as | What it is |
|---|---|---|
| Values | `42`, `[1, 2]`, `["a": 1]`, structs, sum types | Immutable data. Copying a value never lets two names see each other's changes. |
| Functions | `fn`, `total fn` | Pure by default. `total fn` adds a checked promise to terminate and never trap on its inputs' domain. |
| Questions | `effect` | The typed operations a computation may ask its surroundings: read a file, print, roll a die, fail. |
| Answers | `handle`, `with` | Code that answers those questions. A handler decides what each question means. |
| Propositions | `requires`, `ensures`, `test`, `law` | Claims about values and functions, checked by the compiler, by tests or at run time. |

A function's effects come after `!`. This one asks one question, `price`, and nothing else: it cannot print, read a file or keep a global counter, and the compiler rejects any attempt.

```ker
effect Price { price(item: String) -> Float }

total fn basket(items: Array[String]) -> Float ! Price {
  var acc = 0.0
  for it in items {
    acc += price(it)
  }
  acc
}

fn main() ! Console {
  let catalog = ["apple": 0.5, "bread": 2.25]
  let cost = handle basket(["apple", "apple", "bread"]) {
    price(it) => resume(catalog.get_or(it, 0.0)),
  }
  println("total {cost:.2f}")
}
```

`basket` never learns where prices come from. In production a handler could look them up in a file; in a test, a handler answers from a `Dict`, as here. No mocking library, dependency-injection framework or global setup is involved, because there was never anything ambient to replace.

`ker audit` reads this information back out of a whole program: which effects each function may perform, and the call chain that brings each one in. Section 2 of the [cookbook](01-cookbook.md#recipe-2-capability-confined-file-io) shows its output.

---

## 2. Law Zero: one meaning for `==` and `<`

Sorting, deduplication, dictionaries and search trees all depend on equality and ordering agreeing with each other. In most languages they do not, for floating-point numbers: under IEEE-754, `NaN != NaN`, and every comparison with `NaN` is false. Sorting a list that contains a `NaN` gives an order that depends on where the `NaN` started, and a `NaN` key can be inserted into a hash map many times.

Ker's first law, called Law Zero, rules this out for the built-in and derived `Eq` and `Ord` instances: those of the primitive types and collections, and the structural ones every tuple, record, struct and sum type gets without a hand-written `impl`. For them, `a == b` exactly when `cmp(a, b) == Equal`, `a < b` exactly when `cmp(a, b) == Less`, and `==` is an equivalence. For `Float` and `F32` this means comparisons use the total order NumPy's sort uses: `-0.0 == 0.0`, every `NaN` equals every other `NaN`, and `NaN` sorts after everything else. Arithmetic is unchanged IEEE-754 (`1.0 / 0.0` is infinity), so numeric results match the hardware, BLAS and accelerator compilers. A hand-written `impl Eq[T]` or `impl Ord[T]` can define any behaviour, as in Haskell or Rust; the law covers the instances Ker provides.

```ker
fn main() ! Console {
  let nan = 0.0 / 0.0
  println(show(nan == nan))
  println(show(-0.0 == 0.0))
  println(show(sort([3.0, nan, -1.0, 0.0])))
  println(show(float::ieee_eq(nan, nan)))
  println(show(float::is_nan(nan)))

  let a = ["x": 1, "y": 2]
  let b = ["y": 2, "x": 1]
  println(show(a == b))
  println(show(dict::same_bindings(a, b)))

  let sa: SortedDict[String, Int] = ["x": 1, "y": 2]
  let sb: SortedDict[String, Int] = ["y": 2, "x": 1]
  println(show(sa == sb))
  let s1 = set::insert(set::insert(set::empty(), 2), 1)
  let s2 = set::insert(set::insert(set::empty(), 1), 2)
  println(show(s1 == s2))
  println(show(array::unique([3, 1, 3, 2, 1])))
}
```

This prints `true`, `true`, `[-1.0, 0.0, 3.0, NaN]`, `false`, `true`, then `false`, `true`, `true`, `true` and `[3, 1, 2]`.

The same law decides how the three collections compare:

- **`Dict`** remembers insertion order, like a Python `dict`, and iterates in that order. Because the order is observable, `==` compares it: two dictionaries with the same bindings inserted in different orders are *not* equal. When you mean "same bindings", say so with `dict::same_bindings(a, b)`.
- **`SortedDict`** keeps its keys sorted. Its order is a function of its contents, so `==` ignores insertion history.
- **`Set`** is always sorted, for the same reason. For order-preserving deduplication of an array, use `array::unique`.

The cost is honest and small. Code that relies on IEEE `NaN != NaN` must ask for it by name (`float::ieee_eq`, `float::ieee_lt`, and so on, or `float::is_nan`). Five operations can still tell `-0.0` from `0.0` because the hardware does (`1.0 / x`, `atan2`, `copysign`, `signbit`, `to_bits`); `float::same_bits` compares bits when you need that.

---

## 3. `total fn` and plain `fn`

A plain `fn` is what you write while exploring. Indexing, division and preconditions are checked when the program runs, and a failed check is a *trap*: the program stops with exit code 3 and a message saying what went wrong. Nothing is silently wrong, and you are not asked to prove anything.

When code hardens, mark it `total fn`. That is a promise the compiler checks before the program runs:

1. The function **terminates**. Recursion must be structural (on a smaller piece of the input) or follow a measure the checker can prove decreases.
2. **Every domain precondition is discharged statically**: each array index is in range, each dictionary key is present, no divisor is zero, and each callee's `requires` holds. The proof comes from your own `requires` clauses, from `if` guards, and from loops such as `for i in range(0, len(xs))`.

```ker
fn mean_plain(xs: Array[Int]) -> Int {
  floor_div(sum(xs), len(xs))
}

total fn mean(xs: Array[Int]) -> Int
  requires len(xs) > 0
{
  floor_div(sum(xs), len(xs))
}

total fn mean_or(xs: Array[Int], fallback: Int) -> Int {
  if len(xs) == 0 { fallback } else { floor_div(sum(xs), len(xs)) }
}

test "mean" {
  assert mean([2, 4, 9]) == 5
  assert mean_or([], -1) == -1
  assert mean_plain([1, 2]) == 1
}
```

`mean_plain([])` traps at run time. `mean` moves the obligation to its callers through `requires`; `mean_or` discharges it with a guard. Dropping both is a compile-time error, not a crash in production:

```ker,compile_fail
total fn mean(xs: Array[Int]) -> Int {
  floor_div(sum(xs), len(xs))
}
```

```text
-- TOTAL OBLIGATION ----------------------------------------- mean.ker:2:3

Cannot prove precondition `requires b != 0` of `floor_div` inside `total fn mean`.

hint: Add a guard (`if ... { ... }`), lift the precondition into `requires`, or drop `total`.
```

What `total fn` does not promise: 64-bit `Int` overflow, running out of memory and running out of stack are limits of the machine, not of the function's domain, so they stay run-time traps. `ker audit` reports each function's `termination` and `may_overflow` separately, so you can see which guarantees you have. Postconditions (`ensures`) that the prover cannot establish stay as run-time checks.

---

## 4. Values without aliasing, mutation without copies

Every value in Ker is immutable, yet you write updates the way you would in Python: `var`, `xs[i] = v`, `grid[i][j] = v`, `cfg.port = 8080`. The rule is that an update changes the variable you wrote, and nothing else. A copy you took earlier keeps its old value:

```ker
fn main() ! Console {
  var grid = [[0, 0], [0, 0]]
  let before = grid
  grid[1][0] = 7
  println(show(before))
  println(show(grid))

  let row = [1, 2]
  var shared = [row, row]
  shared[0][0] = 99
  println(show(shared))
  println(show(row))
}
```

This prints `[[0, 0], [0, 0]]`, `[[0, 0], [7, 0]]`, `[[99, 2], [1, 2]]` and `[1, 2]`. There is no aliasing bug to have: `before` and `row` cannot change behind your back.

That would be expensive if every update copied. It does not. The native compiler uses **Perceus reference counting**: each heap object counts the references to it, and when an update consumes the only reference (the count is 1), the compiler reuses that memory in place. Only when something else still holds the value is the changed part copied (copy-on-write). The result is mutation-speed code with value semantics. This style is called *functional but in-place* (FBIP).

You can make the in-place behaviour a checked promise. `@fbip(0)` means "this function makes zero fresh heap allocations when its inputs are uniquely owned", and the native build rejects the function if it cannot verify that:

```ker
use std::list::{List, Cons, Nil}

/// Multiply every element by `k`, reusing each cell of a uniquely owned list.
@fbip(0)
fn scale_all(xs: List[Int], k: Int) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(x, rest) => Cons(x * k, scale_all(rest, k)),
  }
}

fn main() ! {Console, RuntimeStats} {
  let xs = Cons(1, Cons(2, Cons(3, Nil)))
  let label = "scale_all"
  bench_reset_stats()
  let ys = scale_all(xs, 10)
  bench_report_stats(label)
  println(show(ys))
}
```

`ker run --native --stats` reports what happened (`adt_*` counts list cells):

```text
STATS label=scale_all allocs=0 adt_allocs=0 reuses=3 adt_reuses=3 frees=0 live_bytes=320 continuation_allocs=0
Cons(10, Cons(20, Cons(30, Nil)))
```

With `--no-reuse` the same call reports `adt_allocs=3 adt_reuses=0`. The guarantee is about this function's allocations given unique input; it says nothing about overflow, and a value that turns out to be shared is copied rather than overwritten, so correctness never depends on the optimization.

When reuse is lost, `ker check --perf` says where and why. Here, keeping `prev` alive forces a copy of `xs` on every iteration:

```ker
/// The array after `n` steps, and the array one step earlier.
fn steps(n: Int) -> (Array[Int], Array[Int]) {
  var xs = [0, 0, 0]
  var prev = xs
  for i in range(0, n) {
    prev = xs
    xs[i % 3] += 1
  }
  (xs, prev)
}

fn main() ! Console {
  println(show(steps(4)))
}
```

```text
-- PERF COPY IN LOOP -------------------------------------- steps.ker:7:5

`xs` is updated in place inside a loop while another reference to it (`xs` at line 6, column 12) is still alive, so every iteration copies the whole collection (copy-on-write).

hint: Read what you need from the collection before the update (or copy only the element you need), so the loop updates a unique collection in place.
```

The program is correct either way. The advisory is about cost, and the copy is exactly what value semantics requires here, because `prev` must not change. The habit this teaches: think about who still holds a value, not about whether a write is "allowed".

---

## 5. Effects are questions; handlers are answers

An effect declares operations; a handler gives them meaning. A useful way to see it: a computation that performs effects describes a *tree of questions* (each operation is a node, each possible answer a branch), and a handler is a fold over that tree. Ordinary exceptions, generators, state, async scheduling, backtracking search and probabilistic inference are all particular folds. Ker has one mechanism for all of them, with four kinds of operation:

| Declared as | Handler clause must | Typical use |
|---|---|---|
| `op(...) -> T` (plain) | end every path in `resume(...)` in tail position, or in an expression of type `Never` | state, logging, configuration, test doubles (most effects) |
| `op(...) -> Never` | not resume (there is nothing to resume to) | failure, early exit |
| `ctl op(...) -> T` | resume at most once, anywhere, or not at all | generators, early stopping, schedulers |
| `multi op(...) -> T` | resume any number of times | search over choices, exact probabilistic inference |

The plain kind is the default because it is the common case and the cheapest: the native backend compiles it to a direct function call with no captured continuation. Forgetting `resume` in a plain clause is a compile-time error rather than a silent hang.

The other three, in one program:

```ker
effect Emit { ctl emit(value: Int) -> Unit }

fn naturals() ! Emit {
  var n = 0
  while true {
    emit(n)
    n += 1
  }
}

/// Keep the first `k` values `body` emits, then stop it for good.
fn take(k: Int, body: () -> Unit ! {Emit | e}) -> Array[Int] ! e {
  handle body() state got = [] {
    return(_) => got,
    emit(v) => {
      got = got.push(v)
      if len(got) >= k { got } else { resume() }
    }
  }
}

effect Coin { multi flip() -> Bool }

fn heads() -> Int ! Coin {
  let a = if flip() { 1 } else { 0 }
  let b = if flip() { 1 } else { 0 }
  a + b
}

/// Every outcome: each `flip` is answered both ways.
fn outcomes(body: () -> Int ! {Coin | e}) -> Array[Int] ! e {
  handle body() {
    return(x) => [x],
    flip() => resume(true) ++ resume(false),
  }
}

effect Stop { stop(reason: String) -> Never }

fn guarded(name: String, body: () -> a ! {Console | e}) -> a ! {Console | e} where OneShot[e] {
  handle body() {
    finally => println("release {name}"),
  }
}

fn main() ! Console {
  println(show(take(4, naturals)))
  println(show(outcomes(heads)))
  let r = handle {
    guarded("db", fn() {
      guarded("file", fn() {
        println("working")
        stop("disk full")
      })
    })
  } {
    stop(reason) => "stopped: {reason}",
  }
  println(r)
}
```

This prints `[0, 1, 2, 3]`, `[2, 1, 1, 0]`, `working`, `release file`, `release db` and `stopped: disk full`.

- `take` stops an infinite producer by not resuming it: a `ctl` clause may drop its continuation.
- `outcomes` answers each `flip` twice and concatenates both futures: the four results are the leaves of the question tree.
- `stop` returns `Never`, so it unwinds. Each `finally` between the `stop` and its handler runs first, innermost first, and then the handler's clause runs. `where OneShot[e]` tells the checker that nothing in `e` can resume a continuation twice, which would run a `finally` twice; the checker requires it on any handler with a `finally`.

### Handler order is meaning

Because handlers are ordinary code that wraps a computation, the order you nest them in decides what a failure means. In [examples/01_bank_effects.ker](../../examples/01_bank_effects.ker), the same `transfer` function keeps its partial writes when the failure handler sits inside the storage handler, and rolls back atomically when it sits outside. The prelude names the common orders (`attempt`, `transactional`, `with_timeout`) so a call site cannot get them backwards by accident.

### Abstraction safety

A handler only sees the questions its body's type says it may ask. A function that is generic over its callback's effects (`e` below) cannot intercept a question the callback asks on behalf of someone else, even one with the same name as the effect it handles. Here `hush` tries to swallow every `Log`, but the log reaches the caller's handler anyway:

```ker
effect Log { log(msg: String) -> Unit }

// Tries to silence every `Log` inside `body`. But `body`'s row is the
// abstract `e`, which says nothing about `Log`, so this handler cannot see
// the caller's logs: they pass straight through to the caller's handler.
fn hush(body: () -> a ! e) -> a ! e {
  handle body() {
    log(m) => resume(),
  }
}

fn main() ! Console {
  let n = handle hush(fn() {
    log("still heard")
    7
  }) {
    log(m) => {
      println("log: {m}")
      resume()
    }
  }
  println(show(n))
}
```

The compiler inserts a *mask* when a computation with an abstract effect row passes through a handler: the masked operations skip exactly one matching handler. You never write the mask; it is why a library's internal handlers cannot spy on or forge the effects of the code you pass it.

### Deterministic replay

Every effect `E` gets `E::record(body)`, which runs `body` and returns its result with a transcript of every question and answer, and `E::replay(transcript, body)`, which runs `body` again answering from the transcript. At the whole-program level, `ker run --record trace.ndjson` records every host effect (console, files, clock, randomness, network, processes) and `ker run --replay` reruns the program with no host access, reproducing a failure bit for bit. Both are in the [cookbook](01-cookbook.md#recipe-3-deterministic-testing-and-replay).

### What effects do not do

- **Traps are not effects.** Integer overflow, an out-of-bounds index or a failed contract ends the program (exit code 3) without running any `finally`. Cleanup that must survive a crash belongs outside the process. To survive a trap in a piece of code, run it in an isolate (`isolate::run`), which reports the trap as a value; there is no `try`/`catch` for traps inside a computation.
- **Effects are not free in every shape.** Plain operations cost a function call. A `ctl` clause that resumes later, or any `multi` clause, captures the rest of the computation as a heap object; `ker check --perf` flags those clauses (`non_tail_handler`) so the cost is never hidden.

---

## Summary: the moves Ker rewards

| Instead of | Think |
|---|---|
| "Which globals does this touch?" | Read the signature; run `ker audit`. |
| Mocking frameworks and monkey-patching | Write a handler. |
| Defensive copies and aliasing bugs | Values never alias; check `--perf` for cost. |
| Catching every exception | `Throw[e]` and `?` for errors you expect; isolates for traps you don't. |
| "It's probably never empty" | `total fn` and `requires`: prove it, or guard it. |
| Hoping `==` and `sort` agree | Law Zero: for built-in and derived instances, they always do. |

Next: [the cookbook](01-cookbook.md) puts these ideas to work on five end-to-end tasks.
