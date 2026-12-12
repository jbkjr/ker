# Ker Reference — Chapter 1: Surface, Values, Effects, and Contracts (`v0.2a`)

Ker is built on one core thesis: **nothing ambient**. Everything a function can do, need, assume, and guarantee appears in its signature; everything else is a plain immutable value.

Five primitives carry the entire language:
1. **Values** — immutable data (`Int`, `Float`, `Bool`, `String`, `Bytes`, `Array`, `Dict`, `SortedDict`, `Set`, structs, sum types, tuples).
2. **Functions** — pure computations by default, with optional `total` guarantees.
3. **Questions (`effect`)** — typed operations a computation may ask its surrounding context.
4. **Answers (`handle` / `with`)** — folds over the tree of questions asked by a computation.
5. **Propositions (`requires` / `ensures` / `spec`)** — preconditions, postconditions, invariants, and tests.

---

## 1. Values, Numeric Rules, and Law Zero

### 1.1 Law Zero (Equality and ordering)
For types with `Ord`, ordering must agree with equality (`Ord : Eq`).

- `a == b` if and only if `cmp(a, b) == Equal`
- `a < b` if and only if `cmp(a, b) == Less`

Law Zero governs comparisons. Even a pure function can distinguish equal floats by their representations.

### 1.2 Numbers
- **`Int`** represents $\mathbb{Z}$ with a 64-bit signed machine limit (overflow traps with exit code `3` rather than silently wrapping). Fixed-width scalars `I8`, `I16`, `I32`, `U8`, `U16`, `U32`, `U64`, and `F32` are ordinary types; `Int == I64` and `Float == F64`.
- **Division & modulo:**
  - `/` is real (`Float`) division. `Int / Int` is a compile error.
  - `floor_div(a, b)` is Python-style floored integer division; `%` is Python-style floored modulo (`-1 % 5 == 4`).
  - Truncating-toward-zero division lives in `std::int` (`int::quot`, `int::rem`).
- **`Float` & `F32`:**
  - Arithmetic (`+`, `-`, `*`, `/`, `sqrt`, `exp`, `log`) follows standard IEEE-754 hardware semantics (matching CPU/SIMD/BLAS/StableHLO).
  - **`==`, `!=`, `<`, `<=`, `>`, `>=`, and `Ord::cmp` use NumPy total order everywhere:** `-0.0 == 0.0`, `-inf < finite < +inf`, and all `NaN` values are equal to each other and sort strictly last. Comparing `NaN` never crashes and never corrupts trees or sorts.
  - Explicit IEEE-754 comparisons (`NaN != NaN`) live in `std::float`: `float::ieee_eq`, `float::ieee_ne`, `float::ieee_lt`, `float::ieee_le`, `float::ieee_gt`, `float::ieee_ge`, alongside `float::is_nan` and `float::is_finite`.
  - `1.0 / x` and `show(x)` distinguish `-0.0` from `0.0`. For floating-point tensors, `tensor::to_bytes` preserves the sign of zero and the payload bits of NaNs.

### 1.3 Strings and Collections
| Collection | Literal / Constructor | Ordering & Equality | Key Operations |
|---|---|---|---|
| `String` | `"hi {x:.2f}"`, `r#"raw"#` | UTF-8; `len(s)` is $O(1)$ UTF-8 bytes | `str::char_len`, `str::chars`, `trim`, `split`, `join`, `starts_with`, `ends_with`, `contains`, `slice`, `parse_int`, `parse_float` |
| `Array[a]` | `[1, 2, 3]` | Contiguous COW buffer | `xs[i]`, `xs[i] = v`, `push`, `len`, `sort`, `sum`, `array::unique`, `indices`, `enumerate` |
| `Dict[k, v]` | `["a": 1]`, empty `[:]` | **Insertion-ordered**; `==` is **order-sensitive** (`d1 == d2 <=> d1.entries() == d2.entries()`); derives `Ord` | `d[k]`, `d.get(k)`, `d[k] = v`, `keys`, `values`, `entries`, `dict::same_bindings(a, b)` |
| `SortedDict[k, v]` | `sorted_dict::empty()` | **Sorted key order**; canonical order-independent map (`d1 == d2 <=> d1.entries() == d2.entries()`); derives `Ord` | `range(lo, hi)` (half-open `[lo, hi)`), `min_entry`, `max_entry`, `keys`, `values`, `entries` |
| `Set[k]` | `set::empty()` | **Canonical sorted set** (`{1, 2} == {2, 1}`, sorted iteration, derives `Ord`) | `insert`, `remove`, `contains`, `len` |
| `std::list::List[a]` | `use std::list::{List, Cons, Nil}` | Algebraic singly-linked list (out of bare prelude) | `list::map`, `list::filter`, `list::fold`, `list::to_array` |

### 1.4 Structs, Sum Types, Tuples, and `opaque`
- Structs and structural records use `:` everywhere: `struct Point { x: Float, y: Float }`, `Point { x: 1.0, y: 2.0 }`, shorthand `Point { x, y }`, immutable update `Point { ..p, x: 5.0 }`.
- Sum types: `type Shape = Circle { r: Float } | Rect { w: Float, h: Float }`.
- Tuples support destructuring (`let (a, b) = p`) and positional indexing (`p.0`, `p.1`). Patterns support `pat as name` bindings.
- `pub opaque struct Secret { ... }` hides fields outside its module and auto-derives nothing externally unless the owning module opts in via `derive(...)` or an `impl`.
- `pub alias Name = ...` defines either a **type alias** or a **row alias** (e.g. `pub alias Console = {Stdout, Stderr, Stdin}`, `pub alias FS = {ReadFS, WriteFS}`) depending on its right-hand side.

### 1.5 Singleton tuples and function parameters

A comma makes a one-element tuple. In `let p: (Int,) = (42,)`, both
`p.0` and the `n` in `let (n,) = p` give the integer 42. Without the
comma, `(Int)` groups a type and `(42)` groups a value. The empty tuple
`()` is unit.

Immediately before `->`, parentheses list **parameters**. Both
`(Int) -> Bool` and `(Int,) -> Bool` take one integer. Use
`((Int,)) -> Bool` for one singleton tuple, and `(Int) -> (Bool,)` to
return one.

### 1.6 Operator precedence and line breaks

From tightest to loosest, operators on the same line below share a level.
Binary operators associate to the left.

1. Postfix calls `f(x)`, indexing `xs[i]`, field access `x.name` and try `x?`
2. Prefix `-` and `not`
3. `*`, `/`, `%` and matrix multiplication `@`
4. `+` and `-`
5. `++`
6. `==`, `!=`, `<`, `<=`, `>` and `>=`
7. `and`
8. `or`
9. `|>`

Write `not (x == y)` to negate a comparison and `(x |> f) == y` to
compare the output of a pipe. Ker reads `a < b < c` as `(a < b) < c`.
For a range check, write `a < b and b < c`. Bind a computed middle value
to a local first so it runs once. Separate `<` and `-` in `n < -1`,
since `<-` is the binding arrow in `with`. Two slashes always start a
comment. Use `floor_div(a, b)` for integer floor division.

In a block or an expression-bodied function, a newline after a complete
expression ends it unless the next line starts with `.`, `|>`, `++`, `and`
or `or`. A leading `-` starts a negation. For subtraction or matrix
multiplication across lines, put the operator at the end of the first
line or wrap the expression in parentheses. Newlines inside parentheses
and brackets do not separate statements. A final expression supplies a
block's value. A trailing `;` discards it. An empty block or a block
ending with a declaration or assignment yields `()`.

### 1.7 Pipe evaluation and migration

The input runs once, then the computed function or method receiver,
then the remaining arguments from left to right. In `x() |> make()(y())`,
the call to `make` returns a function that receives the values of `x`
and `y` in that order. In `x() |> make()(y(), _)`, evaluation still
runs `x`, `make`, `y`. The placeholder changes the parameter position
only. A method such as `x() |> receiver().f(y())` gets the receiver as
its first parameter and the input as its second.

**Migrating existing code.** Earlier versions treated `(T,)` as `T`
outside parameter lists. Remove the comma to keep the scalar type.
In particular, `Tensor[F32, Fin[2]]` and `Tensor[F32, (Fin[2],)]`
have different index types even though both have two elements.
Update expected text for singleton tuples, since `show((42,))` now
produces `"(42,)"`. Implicit pipes used to evaluate a computed callee
before the input. To keep that order, bind `let f = make()` before
`x() |> f(y())`. If an argument reassigns a mutable function variable,
the pipe now uses the function selected immediately after the input.
Bind the arguments and the desired function explicitly if order matters.

---

## 2. Local `var`, Loops, and `with`

- `var x = init` declares a block-local mutable binding supporting `=`, `+=`, `-=`, `*=`, `/=` and nested place updates (`cfg.port = 8080`, `grid[i][j] = v`). Under Perceus FBIP, uniquely owned values update in place with zero copies while shared snapshots stay intact.
- **`var` as a scoped `State@x` handler:**
  - When no closure or `with` continuation captures a `var`, it compiles as a plain zero-cost local (keeping pure functions pure and `total fn` proofs direct).
  - When a closure or `with` continuation captures a `var` mutably, it carries a fresh scoped `State@x` instance in its effect row and cannot escape the `var`'s lexical scope (enforced by the same skolem-escape and `!Send` check as scoped capabilities).
- **`with` has strictly two literal callback expansions:**
  - `with f(args)` followed by `rest` expands literally to `f(args, fn() { rest })`.
  - `with x <- f(args)` followed by `rest` expands literally to `f(args, fn(x) { rest })`.
- `for x in xs { ... }` iterates over the value snapshot of `xs` taken at loop entry. `range(lo, hi)` is lazy.

---

## 3. Algebraic Effects and Capabilities

Side effects appear after `!` in signatures (`fn main() ! Console`, `fn f() -> Int ! {ReadFS, Throw[IoError]}`). Functions with no `!` clause are pure.

### 3.1 Four Operation Kinds
```ker
effect Store {
  load(key: String) -> Int              // plain: call-like (tail-resumptive by default)
  save(key: String, value: Int) -> Unit // plain: call-like
}

effect Yield[a] {
  ctl yield(value: a) -> Unit           // ctl: one-shot control (may skip, defer, or post-process)
}

effect Dist {
  multi flip(p: Float) -> Bool          // multi: may resume more than once
  reject() -> Never                     // -> Never: abortive (unwinds + runs finally before clause; no resume)
}

cap effect Vault {                      // cap: no anonymous perform; must hold explicit handle `v: Vault@s`
  read_secret(name: String) -> Result[String, String]
}
```

- **Plain (call-like) default:** Every control-flow path in a handler clause for a plain op must end in **either a tail `resume(...)` or an expression of type `Never`** (such as `throw(...)`). Accidentally forgetting `resume()` is a compile error.
- **`ctl`:** One-shot control. Handler may omit `resume`, store the one-shot continuation, or run code after `resume(v)`.
- **`multi`:** May invoke `resume` zero, one, or many times.
- **`-> Never`:** Unwinds the handled computation and executes inner `finally` clauses in LIFO order *before* running the clause; `resume` is not bound.
- **Unwind order:** A `-> Never` op runs the inner `finally` clauses *before* its clause, while a `ctl` clause that never calls `resume` runs them *after* its body returns; in every case each inner `finally` executes under its own enclosing handlers, so an operation it performs reaches the handler that was around it (a sandbox, say), never an outer one.
- **Abort inside `finally`:** If a `finally` clause performs an abort (`-> Never`) to a handler inside the unwinding region, that new abort replaces the abort in flight (as in Java and Python).
- **Fatal traps skip `finally`:** A fatal trap (integer overflow, an out-of-bounds index, division by zero, a failed contract check) stops the program at once with exit code `3` under both the evaluator and native executables. It does not unwind, so no user `finally` runs, and a trap inside a `finally` stops the program the same way without running the outer ones. An unhandled `Throw` or other unhandled effect also stops the program where it was performed, without running `finally`. Put cleanup that must survive a crash outside the process.
- **`cap effect`:** Disallows bare/anonymous performs; handlers must be named (`handle ... as h`), minting a fresh non-escaping skolem instance `E@s`.

### 3.2 Handlers, `state`, `finally`, `Mask`, and `OneShot`
- **Single handler-state protocol:** `handle body() state n = 0 { return(x) => (x, n), ... }`. Inside clauses, `n` is a clause-scoped `var` and `resume(v)` (or `resume()` for `Unit`) passes only the operation's result. Handler state travels per-branch with continuations under `multi` effects. The handler's state is updated only when a clause `resume`s: a non-resuming clause (a `-> Never` operation, or a `ctl` clause that drops its continuation) sees the state as last committed (a `-> Never` clause runs after the inner `finally` clauses, so it sees their `resume`d updates), and its own writes to `n` are local to the clause, so the handler's `finally` sees the last state a `resume` committed, including updates made by inner `finally` clauses.
- **`finally => cleanup()`:** Runs deterministically once per acquisition (in LIFO order) on normal return, abort/`Throw` (handled by an enclosing handler), or cancellation (a `ctl` clause that drops its continuation), with handler `state` in scope. Fatal traps do not run it (§3.1). Requires `OneShot` on body, `return`, and `finally` rows so `multi` effects cannot duplicate cleanup.
- **Abstraction safety (`Mask` & `Dup`):** Weakening a computation over a rigid row variable `e` inserts `Mask[L]` (skip depth +1), so no handler can silently intercept effects hidden inside a caller's abstract row `e`. When the callee's own row already carries `k` copies of `L` in front of `e` (a forwarding handler over `body: () -> a ! {L | e}`), the mask is `MaskBehind[L, k]`: the callee's own `L`s still reach the nearest handler, and only an `L` from `e` is lifted past it. When the row being weakened has a flexible tail, Ker contracts a duplicate label onto the one already there (`Dup[L]`) rather than extending the tail with a second copy, so in `const7(fn() { with_extra(fn() { ask() }) })` both `Ask`s go to `const7`'s handler.
- **Errors (`Throw[e]`, `?`, `attempt`):** `?` turns `Result[a, e]` into `a ! Throw[e]`; `with attempt()` turns `Throw[e]` back into `Result[a, e]`. Unhandled `Throw` in `main` exits with code `1`; fatal traps exit with code `3`.

---

## 4. Contracts, Mathematical `total fn`, and Tests

- **Ordinary contracts (`requires` / `ensures` / `invariant`):** Non-recursive $O(1)$ pure predicates checked statically where possible (`Proved`) and kept at runtime otherwise (`RuntimeCheck`). `result` is bound contextually inside `ensures`.
- **Spec contracts (`spec requires` / `spec ensures` / `spec invariant`):** Arbitrary (including recursive) pure specifications checked in `ker test` and debug builds, erased in `--release`, and never assumed by the prover.
- **Mathematical `total fn`:**
  - Must prove termination statically (structural recursion or proved decreasing measure — no runtime `decreases` traps).
  - Must statically discharge domain preconditions (`xs[i]`, `d[k]`, division/modulo by zero, empty `last`, callee `requires`) via `requires`, guards, `for i in range(0, len(xs))`, `indices()`, `enumerate()`, or `.get()` — otherwise emits `E_TOTAL_OBLIGATION`.
  - In short, `total fn` statically discharges termination and the domain obligations (`xs[i]`, `d[k]`, div/mod, `assert`, callee `requires`, impls of `total` trait methods such as `Eq::eq` or `Add::add` even when the impl omits `total`, and non-`total` helpers whether called or passed as values); unproved `ensures` postconditions and `invariant` checks remain runtime checks unless statically `Proved`.
  - A `total fn` vouches for its own body and the named functions it calls or passes as values, not arbitrary function values supplied from outside (including closures captured from an enclosing plain `fn`).
  - `ker audit` reports, per definition, `proved_obligations` and `unproved_domain_obligations` (every domain site in a plain `fn` is unproved) and `proved_ensures` of `total_ensures`; `--contracts=verify-proved` re-checks every statically proved `requires`/`ensures` and every proved index, key, divisor and `array::dot` length at run time, where a failure is `E_PROVER_SOUNDNESS_BUG`.
  - Plain `fn` keeps runtime checks for zero Day-1 friction.
  - Hardware representation limits (64-bit `Int` overflow, OOM, stack limit) sit outside `total fn` and are reported separately in `ker audit` (`may_overflow`).
- **Unified `test` (unit & property tests):**
  - Unit test: `test "addition" { assert 1 + 1 == 2 }`
  - Property test: `test "floor_mod range" (a: Int, b: Int) { b <= 0 or (a % b >= 0 and a % b < b) }` (returns `Bool` so the shrinker can find minimal counterexamples).
  - Tests are hermetic: direct host I/O effects are forbidden inside `test` blocks.

---

## 5. Core Traits & CLI Summary

- **Core traits:** `Eq`, `Ord : Eq`, `Show`, `Display`, `Arbitrary`, `Len`, `Index` (with `has(self, k)`), `IndexSet`, `Iterator`, `Iterable`, `Send`, `Data`.
- **Host effects for the process (v1.2):** `Args.args() -> Array[String]` gives the program's arguments (never the program name): those after the first `--` in `ker run prog.ker -- ARGS`, or a built binary's own. When `main`'s effects include `Args`, a non-UTF-8 argument stops the program before `main` with `error[E_ARGS_NOT_UTF8]: program argument N is not valid UTF-8` (exit 2), on the evaluator and in native binaries alike. `Env.env_var(name) -> Result[Option[String], IoError]` reads one variable (`Ok(None)` when unset); an empty name or one containing `=` or NUL is `E_ENV_NAME`, a value that is not UTF-8 is `E_ENV_NOT_UTF8` (both `InvalidInput`). There is no way to list or set variables. `test` and `prop` may not use `Args` or `Env` (`E_NONHERMETIC_TEST`; fake them with `cli::with_args` and `env::with_vars`), `itest` may, and a `--shared` export may not. `Foreign` is an operation-less marker effect that `ker audit` never erases.
- **CLI:** `ker check` (`--strict`, `--json`), `ker run` (`--contracts=verify-proved`, `-- ARGS`), `ker test` (`--seed`, `--samples`), `ker fmt` (`--check`, `--write`), `ker audit` (`--json`), `ker iface`, `ker hash`, `ker graph`, `ker query`, `ker repl`.
