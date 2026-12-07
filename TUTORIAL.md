# Welcome to Ker — A Zero-Jargon Guide (for Python & Math Folks)

Ker (named after mathematical $\ker f$ and "small trusted kernel") is designed to feel as approachable as Python on Day 1, while quietly giving you mathematical certainty, capability security, AI-agent superpowers, and C-tier native speed whenever you need them.

You unlock Ker in **four gentle layers** — you never have to learn Layer 3 just to write a Day-1 script.

---

## Layer 1 (Day 1): Clean Math & Python-Friendly Basics

No imports, no classes, no ceremony. Types are inferred for ordinary functions, and pipelines (`|>`) read left-to-right just like chaining transformations on data:

```ker
fn square(x) = x * x

fn total(xs) = fold(xs, 0, fn(acc, x) { acc + x })

fn sum_of_squares(xs) {
  xs |> map(square) |> total
}

fn main() ! Console {
  let nums = [1, 2, 3, 4, 5]
  println("Sum of squares: " ++ show(sum_of_squares(nums)))
}
```

**Notice two small, intentional differences from Python:**
1. **No silent `Int` division traps:** `Int` has `quot(a, b)` and `rem(a, b)`, while `/` is for `Float` (because $\mathbb{Z}$ isn't a field!). If you forget and write `5 / 2`, Ker explains it in plain English and suggests `quot(5, 2)` or `to_float(5) / to_float(2)`.
2. **Checked math:** Integer overflow traps cleanly instead of silently wrapping around into a security bug.

---

## Layer 2 (Day 2): Data Shapes Without `None` Crashes

Instead of juggling `None`, fragile dicts, and runtime `AttributeError`s, you describe exact data shapes with `type` and unpack them with `match`:

```ker
type Shape = Circle(Float) | Rect(Float, Float)

fn area(s: Shape) -> Float {
  match s {
    Circle(r)  => 3.141592653589793 * r * r,
    Rect(w, h) => w * h,
  }
}
```

If you add `Triangle(Float, Float)` later and forget to update `area`, **Ker catches it before your code ever runs** and tells you the exact missing case (`Triangle(_, _)`).

---

## Layer 3 (Week 1): Effects — Safe Side Effects & Effortless Testing

In Python, *any* function can secretly print, read your SSH keys, roll random numbers, or call the internet. In Ker, functions are **pure by default**. Any side effect appears right in the signature after `!`:

```ker
effect Store {
  load(key: String) -> Int
  save(key: String, value: Int) -> Unit
}

effect Fail { fail(msg: String) -> a }

// Guaranteed: this function can ONLY talk to Store and Fail.
// It mathematically CANNOT touch files, the network, or the clock.
fn transfer(from: String, to: String, amount: Int) ! {Store, Fail}
  requires amount > 0
{
  save(from, load(from) - amount)
  save(to, load(to) + amount)
  if load(from) < 0 { fail("overdraft: " ++ from) }
}
```

Think of `handle` as a supercharged Python `with` + `try/except`: you decide *how* an effect runs. Want to test `transfer` against a pure in-memory dictionary with zero mocks or databases? Swap the handler:

```ker
use std::map

fn in_memory(
  bank0: map::Map[String, Int],
  body: () -> a ! {Store | e},
) -> (a, map::Map[String, Int]) ! e {
  handle body() state bank = bank0 {
    return(x) => (x, bank),
    load(k) => resume(map::find_or(bank, k, 0)),
    save(k, v) => {
      bank = map::insert(bank, k, v) // update the state, then resume
      resume()
    }
  }
}
```

Even better: **tests in Ker are deterministic by typing.** If you write a `test` block and forget to handle `Rand`, `Clock`, or `FS`, it won't even compile—making flaky tests structurally impossible.

---

## Layer 4 (Power Mode): Mathematician & AI-Agent Superpowers

### 1. One Probabilistic Model, Two Inference Algorithms (Just Swap Handlers!)
Because handlers can resume a computation *more than once*, a 5-line Bayesian network runs through **exact mathematical enumeration** AND **seeded Monte Carlo sampling** without changing the model:

```ker
effect Dist {
  flip(p: Float) -> Bool
  reject() -> a
}

fn model() -> Bool ! Dist {
  let rain = flip(0.2)
  let sprinkler = flip(if rain { 0.01 } else { 0.4 })
  let p_wet = if sprinkler and rain { 0.99 } else if sprinkler { 0.9 } else if rain { 0.8 } else { 0.0 }
  if flip(p_wet) { rain } else { reject() }
}
```

### 2. Contracts, Property Tests & Typed Holes (`?blank`)
* Add `requires` / `ensures` to check mathematical invariants automatically.
* Add `prop "name" (xs: Array[Int]) { ... }` to automatically fuzz-test properties and shrink counterexamples to the smallest failing input.
* Stuck in the middle of an expression? Write `?todo`, run `ker check --json`, and Ker hands you (or your AI agent) the exact required type, allowed effects, and ranked in-scope expressions that fit!

### 3. Security Audit & Native Speed for Free
* `ker audit file.ker` prints the exact capability manifest of every function (proving which parts of your codebase are 100% pure and sealed off from `FS`/`Console`/`Rand`).
* `ker build file.ker` compiles immutable Ker code down to native machine code (`clang -O3`) where uniquely owned lists and trees are **secretly reused in place**—giving you C-level speed with zero tracing-GC pauses and zero borrow-checker fights.
