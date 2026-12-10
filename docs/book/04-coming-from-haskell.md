# Coming from Haskell

If you write Haskell, much of Ker will feel familiar: purity by default, algebraic data types, type inference, type classes with laws, and side effects tracked in types. The differences are in how those ideas are delivered. Ker is strict, not lazy. Effects are rows of operations handled by ordinary functions, not a stack of monad transformers. Laws are executable. And the type system is deliberately smaller: no higher-kinded types, no type families, no type-level arithmetic. This chapter maps one to the other and says what you give up.

Every `ker` block is a complete program, checked in CI on both of Ker's backends.

---

## 1. Strict evaluation and reference counting

Ker evaluates arguments before calls, like most languages and unlike Haskell. There are no thunks, so there are no space leaks from unevaluated thunks piling up, and the cost of a line of code is visible where it is written. Memory is managed by reference counting (Perceus), not a tracing garbage collector: a value is freed the moment its last reference goes, and an update of a value nobody else holds happens in place.

What you lose is laziness as a default control structure: no infinite lists, no `take 5 (filter p xs)` over an unbounded producer, no knot-tying. Ker's answer is explicit: `range(a, b)` is a lazy iterator that never builds an array, and an unbounded producer is a computation that performs a `ctl` effect, with the consumer as its handler. A `ctl` clause may stop the producer by not resuming it.

```haskell
takeWhile (< 100) (iterate (* 2) 1)    -- [1,2,4,8,16,32,64]
```

```ker
effect Yield { ctl yield(value: Int) -> Unit }

/// An unbounded producer, like Haskell's `iterate (* 2) 1`.
fn powers_of_two() ! Yield {
  var x = 1
  while true {
    yield(x)
    x *= 2
  }
}

/// `takeWhile`, as a handler: stop the producer at the first rejected value.
fn take_while(keep: (Int) -> Bool, body: () -> Unit ! {Yield | e}) -> Array[Int] ! e {
  handle body() state got = [] {
    return(_) => got,
    yield(v) => {
      if keep(v) {
        got = got.push(v)
        resume()
      } else {
        got
      }
    }
  }
}

fn main() ! Console {
  println(show(take_while(fn(v) { v < 100 }, powers_of_two)))
  println(show(fold(range(0, 1000001), 0, fn(acc, i) { acc + i })))
}
```

This prints `[1, 2, 4, 8, 16, 32, 64]` and `500000500000`. The `fold` runs in constant space: there is no `foldl` versus `foldl'` distinction to remember, because nothing is deferred.

---

## 2. Monad transformers vs effect handlers

In Haskell, a computation that keeps state and may fail has a type such as `StateT Int (Either String) a`, and the order of the transformers decides what a failure does to the state. In Ker the same computation has the row `! {Counter, Throw[String]}`, its operations are called directly (no `lift`, no `do`), and the order decides the same thing, but it is chosen where the handlers are installed, not baked into the type.

```haskell
work :: (MonadState Int m, MonadError String m) => m Int
work = do { modify (+1); modify (+1); throwError "gave up" }

-- runExcept (runStateT work 0)  :: Either String (Int, Int)  -- Left "gave up": state lost
-- runState (runExceptT work) 0  :: (Either String Int, Int)  -- (Left "gave up", 2): state kept
```

```ker
effect Counter { bump() -> Unit }

fn count(body: () -> a ! {Counter | e}) -> (a, Int) ! e {
  handle body() state n = 0 {
    return(x) => (x, n),
    bump() => {
      n += 1
      resume()
    }
  }
}

fn work() -> Int ! {Counter, Throw[String]} {
  bump()
  bump()
  throw("gave up")
}

fn main() ! Console {
  let lost = attempt(fn() { count(work) })
  let kept = count(fn() { attempt(work) })
  println(show(lost))
  println(show(kept))
}
```

This prints `Err("gave up")` and `(Err("gave up"), 2)`. The handler installed innermost runs first, like the transformer applied first: `count` inside `attempt` corresponds to `StateT Int (Either String)`.

What handlers add over transformers:

- **No lifting, no `mtl` instance boilerplate.** Each operation finds its handler by its effect's name and type arguments; `{Throw[IoError], Throw[ParseError]}` can sit in one row and be handled separately.
- **Abstraction safety.** A function generic in its callback's row `e` cannot intercept that callback's effects, even with a handler for the same effect name. The compiler inserts a *mask* so such operations skip exactly one matching handler ([How to Think in Ker](00-how-to-think-in-ker.md#abstraction-safety)). This is the property that makes `mtl`-style code hard to get right by hand.
- **Multi-shot and one-shot are distinguished.** A `multi` operation may resume its continuation many times (like the list monad); a `ctl` operation at most once. A handler with a `finally` clause requires `OneShot[e]` of the effects it passes through, so cleanup can never run twice because some outer handler replayed a continuation. Haskell's `bracket` has no such check against `ListT`.

What they cost: there is no `Monad` class, so no generic `traverse`, `mapM` or `foldM` over arbitrary effects. You write the loop.

---

## 3. Law Zero, totality and executable laws

**Equality.** In Haskell, `(0/0 :: Double) == 0/0` is `False`, so `Eq Double` breaks reflexivity, and `compare` on a `NaN` disagrees with `==`. Ker's *Law Zero* makes `==` and `<` agree with `cmp` for every built-in and derived `Eq` and `Ord` instance; floats compare in the total order NumPy's sort uses, with every `NaN` equal and sorted last ([How to Think in Ker, section 2](00-how-to-think-in-ker.md#2-law-zero-one-meaning-for--and-)). A hand-written `impl Eq[T]` can still define any behaviour, as a hand-written `instance Eq` can in Haskell.

**Partiality.** `head []` type-checks in Haskell and fails at run time. In Ker a plain `fn` checks such things when it runs; a `total fn` must prove, before the program runs, that it terminates and that every index, key, divisor and callee precondition is valid. It is closer to a Liquid Haskell refinement than to a type-class constraint, but it is built in and limited to what the checker can prove from guards, `requires` clauses and loop bounds.

**Laws.** Haskell's type-class laws are documentation. Ker's traits and effects state laws as code, and `ker test` checks every law against every impl with generated inputs and shrinking:

```ker
trait Combine[a] {
  fn unit() -> a
  fn combine(x: a, y: a) -> a

  law left_unit(x: a) { combine(unit(), x) == x }
  law assoc(x: a, y: a, z: a) { combine(combine(x, y), z) == combine(x, combine(y, z)) }
}

/// Keep the longer word; on a tie, keep the left one.
struct Longest { word: String }

impl Combine[Longest] {
  fn unit() -> Longest = Longest { word: "" }

  fn combine(x: Longest, y: Longest) -> Longest {
    if str::len(y.word) > str::len(x.word) { y } else { x }
  }
}

test "longest of three" {
  let w = combine(combine(Longest { word: "ab" }, Longest { word: "abcd" }), Longest { word: "xyzw" })
  assert w.word == "abcd"
}
```

```text
running 3 test(s) from combine.ker (seed 42, 100 samples per prop)
  ok    test "longest of three"
  ok    law Combine[Longest]::left_unit (100 samples, tested)
  ok    law Combine[Longest]::assoc (100 samples, tested)

result: 3 passed, 0 failed
```

A law that sampling supports is marked `tested`, not `proved`, and only proved laws may license compiler rewrites. An impl can opt out of a law with `@unlawful(law, "reason")`, and `ker audit` lists every opt-out. Effects get laws too, checked against a handler with `test laws E for handler`.

---

## 4. Index sets vs `DataKinds` and singletons

Shape-checked arrays in Haskell usually mean `DataKinds`, `GHC.TypeLits`, and singletons to connect run-time sizes to type-level ones. Ker gives tensors a shape made of *index sets*, which are ordinary types: `Fin[n]` for a literal `n`, a fieldless enum with `derive(Ix)`, or a tuple of those. There is no type-level arithmetic (no `n + m`), which keeps inference and error messages simple, and the price is that a function cannot promise "the result has `n + 1` rows".

A size known only at run time gets a fresh index set from `with x <- tensor::sized(xs)`. That is an existential type opened with a rank-2 continuation, as in `withSomeSNat`, and like any skolem it cannot escape its scope:

```ker
/// The sum of squares of a run-time-sized vector.
fn norm2(xs: Array[Float]) -> Float {
  with x <- tensor::sized(xs)
  sum(for i => x[i] * x[i])
}

fn main() ! Console {
  println(show(norm2([3.0, 4.0])))
}
```

Two separately opened index sets are different types, even when their lengths happen to agree at run time:

```ker,compile_fail
fn mix(xs: Array[Float], ys: Array[Float]) -> Float {
  with x <- tensor::sized(xs)
  with y <- tensor::sized(ys)
  sum(for i => x[i] * y[i])
}
```

```text
-- TYPE MISMATCH ---------------------- mix.ker:4:25

I expected this to be `n#1`, but it is `n#2`.
```

Indexing a tensor with a value of its own index set cannot go out of range, so it needs no bounds check and no proof. See [reference chapter 5](../reference/05-tensors-and-ad.md) for comprehensions, automatic differentiation and StableHLO export.

---

## 5. What Ker leaves out, on purpose

- **No higher-kinded types.** No `Functor`, `Applicative`, `Monad` or `Traversable`. `map` and `filter` resolve by the container's type (`Array`, `List`, `Option`, `Result`).
- **Single-parameter traits** with associated types, no functional dependencies, no type families, no GADTs, no rank-N types in user code (the language uses rank-2 internally for scoped capabilities and index sets).
- **No orphan instances.** An `impl` lives in the package that defines the trait or the one that defines the type, so adding a dependency can never change which instance is chosen.
- **No `do`-notation or `IO` monad.** Effectful code is written in direct style, and the effects appear in the function's row: `fn main() ! Console`.
- **Mutation syntax.** `var`, `xs[i] = v` and `for` loops exist because they are often the clearest way to write an algorithm. They do not break purity: an uncaptured `var` is a local value, and one captured by a closure becomes a scoped state effect that shows in the closure's type.

## Where Haskell still wins

- **Types.** GADTs, type families, rank-N types and higher-kinded abstraction express invariants Ker cannot.
- **Laziness when you want it.** Some algorithms (dynamic programming over lazy arrays, infinite structures shared between consumers) are simpler lazily.
- **Runtime and ecosystem.** GHC's optimizer and fusion, green threads with STM, and Hackage. Ker has no software transactional memory and no hosted package registry. Its GPU support is opt-in: since v1.1, `std::device` runs `@kernel` tensor functions on accelerator plugins (Apple Silicon Metal, OpenXLA PJRT) pinned by SHA-256 in `ker.caps`, inside scoped device sessions.

What Ker offers in return: effects without transformer stacks, cleanup that cannot run twice, value semantics with in-place updates and predictable memory, laws that run, equality that is an equivalence for every built-in and derived instance, and a capability manifest (`ker audit`) for every program.
