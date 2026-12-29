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

`==` and `!=` call the type's `Eq` and `<`, `cmp` and key order call its `Ord`, hand-written or derived, and neither ever asks the other, so the two agree only if the impls do: a type with a hand-written `Ord` that ignores a field should have an `Eq` that ignores it too.

Law Zero governs comparisons. Even a pure function can distinguish equal floats by their representations.

### 1.2 Numbers
- **`Int`** represents $\mathbb{Z}$ with a 64-bit signed machine limit (overflow traps with exit code `3` rather than silently wrapping). The literal `-9223372036854775808` is the minimum `Int`; negating it overflows and traps, so `--9223372036854775808` traps too. Fixed-width scalars `I8`, `I16`, `I32`, `U8`, `U16`, `U32`, `U64`, and `F32` are ordinary types; `Int == I64` and `Float == F64`. An integer literal must fit the type it is given, or checking fails at the literal with `E_INT_LITERAL_RANGE`: `let b: U8 = 256` and, for a `U8` `x`, `x < 300` are errors, and `-128` is the literal −128, so it is an `I8` while `128` is not. A literal at a type parameter becomes `from_int(n)` at whatever type the caller picks, which traps when it runs if `n` does not fit.
- **Division & modulo:**
  - `/` is real (`Float`) division. `Int / Int` is a compile error.
  - `floor_div(a, b)` is Python-style floored integer division; `%` is Python-style floored modulo (`-1 % 5 == 4`).
  - Truncating-toward-zero division lives in `std::int` (`int::quot`, `int::rem`).
- **`Float` & `F32`:**
  - Arithmetic (`+`, `-`, `*`, `/`, `sqrt`, `exp`, `log`) follows standard IEEE-754 hardware semantics (matching CPU/SIMD/BLAS/StableHLO).
  - **`==`, `!=`, `<`, `<=`, `>`, `>=`, and `Ord::cmp` use NumPy total order everywhere:** `-0.0 == 0.0`, `-inf < finite < +inf`, and all `NaN` values are equal to each other and sort strictly last. Comparing `NaN` never crashes and never corrupts trees or sorts.
  - Explicit IEEE-754 comparisons (`NaN != NaN`) live in `std::float`: `float::ieee_eq`, `float::ieee_ne`, `float::ieee_lt`, `float::ieee_le`, `float::ieee_gt`, `float::ieee_ge`, alongside `float::is_nan` and `float::is_finite`.
  - `to_int(x)` truncates toward zero and traps on `NaN` or a value outside `Int`; `float::checked_to_int(x)` returns `None` for those instead, so `total fn` code can convert.
  - `1.0 / x` and `show(x)` distinguish `-0.0` from `0.0`. For floating-point tensors, `tensor::to_bytes` preserves the sign of zero and the payload bits of NaNs.

### 1.3 Strings and Collections
| Collection | Literal / Constructor | Ordering & Equality | Key Operations |
|---|---|---|---|
| `String` | `"hi {x:.2f}"`, `r#"raw"#` | UTF-8; `len(s)` is $O(1)$ UTF-8 bytes | `str::char_len`, `str::chars`, `trim`, `split`, `join`, `starts_with`, `ends_with`, `contains`, `slice`, `parse_int`, `parse_float` |
| `Array[a]` | `[1, 2, 3]` | Contiguous COW buffer | `xs[i]`, `xs[i] = v`, `push`, `len`, `sort`, `sum`, `array::unique`, `indices`, `enumerate` |
| `Dict[k, v]` | `["a": 1]`, empty `[:]` | **Insertion-ordered**; `==` is **order-sensitive** (`d1 == d2 <=> d1.entries() == d2.entries()`); derives `Ord` | `d[k]`, `d.get(k)`, `d[k] = v` (all need `Ord[k]`, so a generic function indexing a `Dict[k, v]` declares `where Ord[k]`), `keys`, `values`, `entries`, `dict::same_bindings(a, b)` |
| `SortedDict[k, v]` | `sorted_dict::empty()` | **Sorted key order**; canonical order-independent map (`d1 == d2 <=> d1.entries() == d2.entries()`); derives `Ord` | `range(lo, hi)` (half-open `[lo, hi)`), `min_entry`, `max_entry`, `keys`, `values`, `entries` |
| `Set[k]` | `set::empty()` | **Canonical sorted set** (`{1, 2} == {2, 1}`, sorted iteration, derives `Ord`) | `insert`, `remove`, `contains`, `len` |
| `std::list::List[a]` | `use std::list::{List, Cons, Nil}` | Algebraic singly-linked list (out of bare prelude) | `list::map`, `list::filter`, `list::fold`, `list::to_array` |

Format specs in interpolations follow Python's (`.2f`, `>8`, `04d`, `,`, `.1%`). A spec that does not fit its value's type, such as `"{n:.2}"` on an `Int` or `"{s:05}"` on a `String`, is `E_FORMAT_SPEC` when the program is checked. Integers and floats take numeric specs; every other type is formatted through its `Display` text, which takes width, fill, alignment and `.n` truncation. On a value whose type is a type parameter, only width, fill and alignment fit every type: any other spec traps at run time when it doesn't fit the instantiated type, so a `total fn` refuses it (`E_TOTAL_OBLIGATION`).

### 1.4 Structs, Sum Types, Tuples, and `opaque`
- Structs and structural records use `:` everywhere: `struct Point { x: Float, y: Float }`, `Point { x: 1.0, y: 2.0 }`, shorthand `Point { x, y }`, immutable update `Point { ..p, x: 5.0 }`.
- Sum types: `type Shape = Circle { r: Float } | Rect { w: Float, h: Float }`.
- Tuples support destructuring (`let (a, b) = p`) and positional indexing (`p.0`, `p.1`). Patterns support `pat as name` bindings.
- A `match` must cover every value of its scrutinee (`E_NONEXHAUSTIVE` names a value it misses), and a pattern in a `let` or a parameter must match every value (`E_REFUTABLE_PATTERN`, `E_REFUTABLE_PARAM`). A `match` too large to check within a fixed work budget is `E_MATCH_TOO_COMPLEX`: split it into nested matches or add a catch-all `_` arm.
- `pub opaque struct Secret { ... }` hides fields outside its module and auto-derives nothing externally unless the owning module opts in via `derive(...)` or an `impl`.
- A parameter of a data type, alias, effect or row alias is an effect row (or a record row) when its body uses it as one, including a use passed on to another declaration's row parameter: in `type Work[e] = Work(() -> Unit ! e)` and `type Jobs[e] = Jobs(Array[Work[e]])`, both `e` are effect rows, whichever is declared first. Kinds are inferred over all declarations together, so neither the order of declarations nor the order of fields matters: in `type L[e] = Nil | Cons(L[e], () -> Int ! e)` and in a mutually recursive pair, `e` is an effect row. A parameter nothing constrains is a type. Using one at two kinds in a declaration (for an effect, in any of its operations) is `E_KIND_MISMATCH`.
- A data type may contain itself at a type argument that wraps its parameter (`type Nest[a] = Leaf(a) | Node(Nest[Array[a]])`, a *nested* data type), and a family of data types in which each level holds the one below at new arguments (`T1[a] = A(T0[(a, a)]) | B(T0[Array[a]])`, `T2` holding `T1` the same way, and so on) can hold exponentially many instantiations (more than 100000 counts as too many). Native code cannot specialize either kind: `ker run --native-only` and `ker build` report `E_NATIVE_UNSUPPORTED` with the reason (for a nested type, the occurrence that wraps the parameter), and `ker run --eval` runs it. On the evaluator, `==`, `<` and `show` on such a value are refused when a type whose instantiation grows with the nesting (`Box[a]` in `Nest[a]`) can have a hand-written impl of that trait; a type written out in full (`Box[Int]`) runs its impl.
- Visibility: an item without `pub` is private to its module; `pub` exports it to every module that can name the module; `pub(pkg)` exports it to the other modules of its own package only. `pub(pkg)` applies to every item that takes `pub` (functions, `let`s, structs, types, aliases, effects, traits) and to `use`: `pub(pkg) use other::{f}` re-exports `f` within the package, and `pub use` never widens a `pub(pkg)` item. Each level (the module itself, its package, other packages) binds its own imports by the same rule: a name a `use` writes wins over an operation that an imported effect brings along, whatever the order of the `use` lines, so a private `use b::op` wins inside the module over the `op` that `pub use a::E1` brings along, while other modules see only E1's `op`. Of two operations with the same name that two imported effects bring along, the one from the later `use` wins, so there the order changes what the module exports. Another package that names a `pub(pkg)` item, or a path through a `pub(pkg)` module, is told the item is `pub(pkg)` (Chapter 3, section 1.3).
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

Outside a block, in a top-level `let` initializer or a type's
`invariant`, newlines do not end an expression, with one exception: a
line that starts with an item attribute written against its `@`
(`@tco`, `@exact`, `@kernel`, `@fbip`, `@unlawful`) begins the next
item. To multiply by a variable of one of those names at the start of a
line, write `@ kernel` with a space or put the `@` at the end of the
previous line.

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
- **`ctl`:** One-shot control. Handler may omit `resume`, or run code after `resume(v)`. Within the clause it may bind the continuation to a local (`let k = resume`), keep it in a value, and call it from there. It cannot keep it for later: the handler's own state refuses it (`E_STATE_AFTER_RESUME`), an outer `var` cannot hold it (the `var`'s type would contain itself, `E_INFINITE_TYPE`), and a closure that calls it after the handler has exited stops the program (`E_PROMPT_EXITED`). A second `resume` of the same continuation stops the program, so a closure that calls the `resume` of a `ctl` (or plain) clause has the `Diverge` effect: it cannot be given where a `total` function type, or one whose effects are written out without `Diverge`, is expected (`E_DIVERGENCE`). Write `Diverge`, or a row variable (`| e`), in that type's effects to accept it.
- **`multi`:** May invoke `resume` zero, one, or many times.
- **`-> Never`:** Unwinds the handled computation and executes inner `finally` clauses in LIFO order *before* running the clause; `resume` is not bound. `Never` here is the built-in type, also through an alias (`alias Bot = Never`); a user type named `Never` is an ordinary result. Such an operation takes no `ctl` or `multi` modifier (`E_OP_MODIFIER`).
- **Unwind order:** A `-> Never` op runs the inner `finally` clauses *before* its clause, while a `ctl` clause that never calls `resume` runs them *after* its body returns; in every case each inner `finally` executes under its own enclosing handlers, so an operation it performs reaches the handler that was around it (a sandbox, say), never an outer one.
- **Abort inside `finally`:** If a `finally` clause performs an abort (`-> Never`) to a handler inside the unwinding region, that new abort replaces the abort in flight (as in Java and Python).
- **Fatal traps skip `finally`:** A fatal trap (integer overflow, an out-of-bounds index, division by zero, a failed contract check) stops the program at once with exit code `3` under both the evaluator and native executables. It does not unwind, so no user `finally` runs, and a trap inside a `finally` stops the program the same way without running the outer ones. An unhandled `Throw` or other unhandled effect also stops the program where it was performed, without running `finally`. Put cleanup that must survive a crash outside the process.
- **`cap effect`:** Disallows bare/anonymous performs; handlers must be named (`handle ... as h`), minting a fresh non-escaping skolem instance `E@s`.

### 3.2 Handlers, `state`, `finally`, `Mask`, and `OneShot`
- **Handler state:** `handle body() state n = 0 { return(x) => (x, n), ... }` gives a handler one state variable.
  - Inside clauses, `n` is a clause-scoped `var`, and `resume(v)` (or `resume()` for `Unit`) passes only the operation's result.
  - Under `multi` effects, the state travels per branch with each continuation.
  - The state changes only when a clause `resume`s. A clause that does not resume (a `-> Never` operation, or a `ctl` clause that drops its continuation) sees the state as last committed, and its own writes to `n` stay local to the clause. A `-> Never` clause runs after the inner `finally` clauses, so it sees the updates they `resume`d with, and so does the handler's `finally`.
  - `resume` takes the state as it is where the clause uses it, whether it is called there (`resume(v)`, `v |> resume`) or taken as a value (`let k = resume`, `fn() { resume(v) }`, an argument, a field). An assignment to the state that can run after that is refused (`E_STATE_AFTER_RESUME`), also one further up in the same loop, which may run again: update the state first.
- **Named handlers:**
  - An operation through a handle (`h.op()`), like one on a captured `var`, reaches the handler activation the handle was made for, also in recursive functions.
  - If that handler has returned, the operation traps (`E_PROMPT_EXITED`). A `par_map` task, an `isolate::run` thunk and a `Show`, `Eq` or `Ord` impl called by a builtin run on a stack of their own, so a handler outside them counts as gone.
  - The handle and the capability `E@s` stay inside the handled body. The body's value may not use them, even when a `return` clause drops that part of it: `handle { (h.op(1), fn() { h.op(2) }) } as h { ..., return(p) => p.0 }` is refused (`E_SKOLEM_ESCAPE`), because the check reads the value's type, not what the `return` clause does with it.
- **`finally => cleanup()`:** Runs deterministically once per acquisition (in LIFO order) on normal return, abort/`Throw` (handled by an enclosing handler), or cancellation (a `ctl` clause that drops its continuation), with handler `state` in scope. Fatal traps do not run it (§3.1). Requires `OneShot` on body, `return`, and `finally` rows so `multi` effects cannot duplicate cleanup.
- **Abstraction safety (`Mask` and `Reindex`):** A call whose effect row is weakened into its caller's row carries evidence for each label whose position changes (`ker ir` shows it). Labels are compared with their type arguments as instantiated: `Ask[a]` at `a = Int` is `Ask[Int]`, while `Query[{v: Int}]` and `Query[{z: Bool}]` are different labels.
  - Weakening a computation over a rigid row variable `e` inserts `Mask[L]` (skip depth +1), so no handler can silently intercept effects hidden inside a caller's abstract row `e`.
  - When the callee's own row already carries `k` copies of `L` in front of `e` (a forwarding handler over `body: () -> a ! {L | e}`), the mask is `MaskBehind[L, k]`: the callee's own `L`s still reach the nearest handler, and only an `L` from `e` is lifted past it.
  - Any other change of position is `Reindex[L]`. When the row being weakened has a flexible tail, Ker contracts a duplicate label onto the one already there rather than extending the tail with a second copy, so in `const7(fn() { with_extra(fn() { ask() }) })` both `Ask`s go to `const7`'s handler. When a callee lists labels of one effect in another order (`{Ask[b], Ask[a] | e}` called from `{Ask[a], Ask[b] | e}`), each operation still reaches the handler its own position names.
- **Repeated effects keep their order across function values:** A row may list one effect more than once (`{Ask[b], Ask[a] | e}`), and an operation reaches its handler by position. A call reorders the occurrences through its evidence, but a function value can't: using one at a type that lists two occurrences that may be the same effect in the other order is `E_EFFECT_MISMATCH`. Occurrences that can never coincide, such as `Throw[IoError]` and `Throw[String]`, reorder freely. To pass such a function, wrap it in a lambda that calls it: `fn(f, g) { callee(f, g) }`.
- **Errors (`Throw[e]`, `?`, `attempt`):** `?` turns `Result[a, e]` into `a ! Throw[e]`; `with attempt()` turns `Throw[e]` back into `Result[a, e]`. Unhandled `Throw` in `main` exits with code `1`; fatal traps exit with code `3`.
- **Converting errors at a boundary (`ToError`):** In a named function whose only declared `Throw` is `Throw[Error]`, a `Throw[t]` from its body converts through `ToError[t]` (`impl ToError[Error]` is the identity, and costs nothing). This holds whether `t` is known at the `?` or settles later, and a `t` that nothing settles is `Error`; a `t` without a `ToError` impl is `E_NO_IMPL`. A lambda is not a boundary: its throws reach its caller unchanged.

---

## 4. Contracts, Mathematical `total fn`, and Tests

- **Ordinary contracts (`requires` / `ensures` / `invariant`):** Non-recursive $O(1)$ pure predicates checked statically where possible (`Proved`) and kept at runtime otherwise (`RuntimeCheck`). `result` is bound contextually inside `ensures`.
  - **An `invariant` is checked where a value of its type is made:** at a literal, an update `P { ..p, n: 1 }`, a constructor call, a constructor used as a function (`xs.map(Mk)`), an input `ker test` generates, and a list of an index set's values (a comprehension over a `derive(Ix)` enum, or `ix::from_int`). A clause that doesn't hold stops the program (`E_CONTRACT_INVARIANT`).
  - Assigning a field of a `var` makes a new value of the struct that holds the field and of each struct around it, so every assignment checks their invariants, the innermost struct first. There is no exception between two assignments: change fields that depend on each other in one update, `p = P { ..p, a: 1, b: 2 }`.
  - An `invariant` names the fields of a `struct`, or of a `type` whose only constructor has named fields; in any other type it sees no field. One known to be broken by the values given is `E_CONTRACT_VIOLATION` at compile time, one that is always false is `E_CONTRACT_FAILS`, and one that isn't $O(1)$ is `E_INVARIANT_NOT_O1` (write `spec invariant`). One that makes a value of its own type, itself or in code it calls, is `E_IMPURE_CONTRACT`, since checking that value would check the clause again.
  - A call through a trait method counts as $O(1)$ when it selects an $O(1)$ impl; through a type parameter, where any impl may run, it counts only when the trait declares the method `total`, and its impls are not consulted.
  - A contract, an `assert` and a law body are expressions, not function bodies: `return` there is `E_RETURN_OUTSIDE_FN`, and `break` or `continue` cannot leave them for an enclosing loop (`E_BREAK_OUTSIDE_LOOP`). They may not assign an outer `var` or call `resume`, directly or through a closure (`E_IMPURE_CONTRACT`).
  - A contract and an `assert` must also finish, so they may not call a function that carries `Diverge`: one whose recursion the checker cannot prove, or a `pub fn` that is not declared `total` (`ker iface` shows the effect). Calling one is `E_IMPURE_CONTRACT`; compute the value first (`let ok = ...`) and `assert ok`.
- **Trait methods take no `requires`:** a trait method cannot declare one, and an impl method cannot add one (`E_IMPL_REQUIRES`), because a caller through the trait sees only the trait's signature. Handle every argument in the impl, returning an `Option` or `Result` for the bad ones, or put the checked operation in a plain function with its own `requires`.
- **Spec contracts (`spec requires` / `spec ensures` / `spec invariant`):** Arbitrary (including recursive) pure specifications checked in `ker test` and debug builds, erased in `--release`, and never assumed by the prover.
- **Mathematical `total fn`:** statically discharges termination and every domain obligation; unproved `ensures` postconditions and `invariant` checks remain runtime checks unless statically `Proved`. Computing an `invariant` must not trap there: making a value whose clause may (`invariant 10 % n == 0`, unless `n` is known not to be 0) is `E_TOTAL_OBLIGATION`.
  - **Termination** must be proved statically (structural recursion or a proved decreasing measure; no runtime `decreases` traps). A function has at most one `decreases` clause (`E_DUPLICATE_DECREASES`).
  - **Helpers count.** The proof covers the functions a `total fn` calls or passes as values, `total` or not: a plain `fn` with a `decreases` must decrease it provably at each recursive call to be usable from a `total fn`, and an impl of a `total` trait method (`Eq::eq`, `Add::add`) is checked as total code even when the impl omits `total`. Only a private top-level `fn` is judged by its body in this way: a `pub fn`, a `pub(pkg) fn` or a local `fn` that is not declared `total fn` counts as a function that may run forever, whatever its body is, so calling it, or handing it to a function that runs it (`xs.map(h)`), is refused: `total fn g() -> Int { fn h() -> Int { 1 }; h() }` (write `total fn h`, or the lambda `let h = fn() { 1 }`).
  - **`total` and `Diverge` contradict each other:** a function, a method or a function type written `total` may not have `Diverge` among its own effects, the ones after its `!` (`E_NOT_TOTAL`), though it may have an effect variable (`! e`: it finishes if what it is handed does) and may mention `Diverge` inside the type of a parameter or of its result.
  - **`total` on an impl's method binds that impl:** where the trait leaves the method plain, the body of an impl that writes `total` must pass this whole list. A call of the method still goes by the trait's declaration and so may run forever, in that body too: such a method can't call itself, even on a part of its argument. Its recursion goes in a function of its own that it calls, or the trait declares the method `total`, which binds every impl.
  - **Recursion follows what type checking chose:** a dot-call `x.f()` calls the `f` its receiver's type selects, not every function named `f`, and a use of a trait (an operator, `+=`, interpolation, `for`, indexing, `throw`, a `where` bound) calls the impl methods its constraint's proof runs, including the trait defaults an impl inherits. For a `where` bound of a function (or local `fn`, or an impl's bound), those are the methods of the impl and of its supertraits' impls that the code it is passed to can call on its type parameter, itself or through what it calls: `fn available(x: a) -> Bool where Sellable[a] { active(x) }` doesn't call `Sellable`'s supertrait `Priced`, so an impl of `Priced` may call `available` without recursing. Each bound is passed its own: with `where Sellable[a], Priced[b]`, a call of `price` on `b` runs only the `Priced` impl of the type passed for `b`. The code a bound is passed to includes a local `fn`, or a lambda a `let` binds directly to one name, only if the function's own code reaches it: by calling it, by mentioning its name, or through another such local function it reaches. A bound passed to a built-in operation can run all of them. `ker graph` lists these edges.
  - **Which functions finish, and the types, decide each other:** a plain `fn` whose recursion is not proved gets `Diverge`, and the effects in a function type decide whether a trait call finds an impl for it, which decides the calls the recursion check follows. So the program is checked again under each answer until the answer stops changing. One whose answer comes back to an answer it gave before is refused (`E_DIVERGENCE`, "I can't settle whether ... might run forever"): this happens when a function handed to a trait call finds the call's only impl, written for `total` or `! {}` functions, only while it is known to finish, and that impl's code calls back into the function so that it is no longer known to finish. Write the impl for functions with any effects (`! e`) and the call finds it either way.
  - **Structural recursion** ends when, however the calls of a function (or of a group of functions calling each other) follow one another, some parameter is passed a strict part of its own value each time round. A strict part is a piece a pattern, a field read, a `for` loop or an index read takes out of the parameter. Numbers are not sizes: `f(n - 1)` needs a `decreases` clause, which covers a function calling itself directly, not a group. A use of the function the check cannot follow (stored in a value, handed to code it does not read) is refused. The cases:
    - **Calls in any order:** Each call is followed only as far as what it passes says: in `merge(a, b)`, the call `merge(xs, b)` passes a part of `a` and `b` itself, and `merge(a, ys)` passes `a` itself and a part of `b`, so any run of calls shrinks `a` or `b` and the function ends; `interleave(b, xs)`, which swaps the two lists and shrinks one, ends too, and `f(b, a)`, which only swaps them, is refused. (This is the size-change principle of Lee, Jones and Ben-Amram, 2001.)
    - **Parts:** A strict part of a parameter is a variable a constructor, tuple or record pattern binds from it (`Node(kids)`, `for (name, k) in kids`), a field of a struct, record or tuple read from it (`t.kids`, so `for k in t.kids { size(k) }` recurses on parts), or an element of such a part or of the parameter itself: what a `for` loop over a standard collection binds (the elements of an array, a list or a set, the keys and values of a `Dict` or a `SortedDict`, so `for (name, k) in d { size(k) }` recurses on parts), as that collection's own `Iterable` impl in the standard library shows, a built-in index read (`kids[i]`, `d["k"]` on a dict), or what a built-in instance compares or shows. A loop over a user `Iterable` and a read through a user `Index` impl give whatever that impl's code returns, so they are not parts.
    - **Values out of a call:** A value read out of the result of a call (by a pattern, a `for`, a field or an index) is a part of what the call was given when the callee is a standard-library function that only hands back values of that type it is given: `for k in filter(kids, p) { size(k) }`, `map(dict::values(d), show)`, `match dict::get(d, key) { Some(ks) => sum(map(ks, size)), None => 0 }` and a lambda that `fold` hands the elements of `array::enumerate(kids)` recurse on parts, while a pair out of `enumerate` is a new value, no part of anything. Which standard-library functions do this is decided from their code and fixed in the compiler's own tests.
    - **Values built in place:** A value built where it is written holds what it was built from: a literal array, tuple or record, and a constructor or a struct literal in the fields declared with a type parameter that the type holds only as data (`v: a`, `v: Array[a]`), so `let kids = [k]` then `kids.map(show)` recurses on `k`, as do `show(Cons(k, Nil))` (a constructor with no fields, such as `Nil` or `[]`, holds nothing) and `{v: k}.v`; a field of a record whose type lists only some of its fields (`{x: a | r}`) is not known.
    - **Not followed yet:** what a generic function written in your program hands back, so with `fn pick(xs: Array[a]) -> Array[a] { filter(xs, p) }`, `for k in pick(kids) { size(k) }` is refused (call `filter` directly); and what a callback returns, so `map(map(kids, fn(k) { k }), size)` is refused. Nor is any of these followed:
      - What a pattern binds in the parameter list of a named function (the recursive one itself, or a helper it hands a function to): with `struct P { kids: Array[P] }`, `total fn n(P { kids }: P) -> Int { fold(kids, 0, fn(m, k) { max(m, n(k)) }) }` is refused. Name the parameter and take it apart in the body, with a `match` or `let P { kids } = p`. (A pattern in the parameter list of a lambda or a local `fn` that `n` calls or hands to a function does bind parts of what it is passed, when that is a parameter or a part of one and not a value built at the call.)
      - What is put in a field whose declaration writes its type out: with `struct W { v: N }`, `f(W { v: k }.v)` is refused. Fields declared with the same type parameter share what is known of them, so with `struct W[a] { v: a, other: a }`, `f(W { v: k, other: n }.v)` is refused too; a type parameter that the type also uses inside a function type (`g: (a) -> Int`) is followed in none of its fields; and neither is a struct built from another with `..base`. And a value built where it is written gives `show`, `==` and `cmp` nothing to follow when its type has a field written out with a type that can hold what the impl is for, whatever the value holds: in `impl Show[T]`, `show(W { v: ks })` with `struct W { v: Array[T] }` is refused, and so is `==` or `cmp` between two such values, while `W { v: x.v } == y`, with `y` a part of the right operand `b` of `fn eq(a, b)`, is followed through `y`. (A value of such a type that is itself a part of the parameter is followed as any part is.) Pass `k` itself, put it in a tuple or a record (`f({v: k}.v)`), or give the type a type parameter of its own for each such field (`struct W[a] { v: a }`).
      - An empty value (`[]`, `None`, a constructor with no fields) where something has to shrink: it is no part of anything, and each operand counts in its own position. With `x` a part of the left operand `a` of `fn eq(a, b)`, `x == []` is followed and `[] == x` is refused; with `y` a part of `b`, `[] == y` is followed and `y == []` is refused; an `eq` that makes both `x == []` and `[] == y` is refused; and `cmp` goes the same way. `show` of an empty value whose type can hold what the impl is for is refused as well: in `impl Show[T]`, `let e: Array[T] = []` then `show(e)`, or `show(R)` with `type Q = Q(Array[T]) | R`. Write `len(x) == 0`, a `match`, or the text itself (`"[]"`).
      - An impl written by hand for a generic container at any element type, when it calls the elements' impl: with `type L[a] = E | C(a, L[a])`, `type T = Leaf | Node(L[T])` and an `impl Show[L[a]] where Show[a]` that shows the elements, `Node(ks) => show(ks)` in `impl Show[T]` is refused, and using the derived `show` of `T` is `E_TRAIT_TOO_COMPLEX`. Leave `L`'s impl out, so that it is derived, write it for the one element type (`impl Show[L[T]]`), or, in a hand-written `impl Show[T]`, go through the elements with a function of your own that calls itself on the rest of the list.
    - **A call whose head is not a name:** A call whose head is a block or an ascription rather than a function's name, as `({ size })(k)`, is a call through a value: it is followed like the other calls through a value below, and a `decreases` measure does not cover it.
    - **A block with a `with`:** A block with a `with` among its statements is worth what the `with` function hands back, not the function its last expression names, so `size` at the end of a block that holds `with change()` is a use of `size` as a value, called on anything.
    - **Functions bound by `let`, and local functions:** A lambda or a function's name that a `let` binds, or a local `fn`, runs where it is used: at each call, on what that call passes, so `let one = fn(k) { size(k) }` then `one(k)` in a loop over `kids` recurses on a part; handed to a function, as that function calls it (below); and a name for such a name the same way (`let a = show; let b = a`). Used in any other way (put in an array or a tuple, returned from a block), it may be called anywhere on anything, so a call it makes of the recursive function passes nothing known; one never used never runs. (A call through such a name is not a direct call, so a `decreases` measure does not cover it.)
    - **Functions handed to other functions:** A function handed to another function as an argument (`map(kids, show)`, a lambda given to `fold`) is followed into that function's code: its calls of what it was handed, on parts of its own parameters, are the calls made through the hand-over, so `map(kids, show)` and `fold(kids, 0, fn(n, k) { n + size(k) })` recurse on elements of `kids`, while `map([t], show)` and `map(kids, fn(k) { show(t) })` are refused. This holds when the function it is handed to only calls it, or hands it on to another such function, and passes it on unchanged in the same position when it calls itself; one that returns it, stores it, hands it to a built-in or an effect, or is recursive together with other functions is not followed, and the hand-over is refused. Its contracts count as its code. A call made this way is not a direct call, so a `decreases` measure does not cover it; and a function from another package is followed in the same way (to be called from code that must finish it has to be a `pub total fn`, as any `pub fn` does).
    - **Built-in instances of `Eq`, `Ord`, `Show` and `Display`:** A use of `Eq`, `Ord`, `Show` or `Display` on an array, option, dict, tuple, record or derived data type calls the impls inside it on the elements of its operands, each in its operand's position, so in `impl Eq[Json]` the arm `(JArr(xs), JArr(ys)) => xs == ys` calls `eq` on elements of `xs` and `ys`, which shrink; `[a] == [b]` calls it on `a` and `b` again and is refused.
    - **Impls handed through a `where` bound:** An impl handed to a generic function through its `where` bound is followed the same way: the prelude's `eq(xs, ys)`, or a helper `fn same(a: t, b: t) -> Bool where Eq[t] { a == b }` called as `same(xs, ys)`, compares elements of `xs` and `ys` (whichever package `same` is from), since the bound's `==` at `Array[Tr]` is the built-in one, which calls `eq` on elements; a generic function handed by name (`zip_with(xs, ys, eq)`) calls the impl as its own code says, on what it is given; and a trait method handed by name at such a type (`map(kids, show)` over pairs `(String, Tr)`) calls the impl on parts of what it is given. This holds when the function uses the bound only by calling, on values of the bound's own type `t`, a method that runs the impl's (`==`, `cmp`, `show`; `"{x}"` under a `Display` bound, which shows with `show`; a supertrait's method under a subtrait's bound), or passes it on, at `t`, to another such function. A use at a type built from `t` (`xs == ys` on `Array[Wrap[t]]`, `[a] == [b]`), of another method of the trait, or through a trait default method is not followed, and that hand-over is refused: write the operator or `show(xs)` on the values themselves. A `Display` impl handed for a `Display` bound also runs its type's `Show` impl wherever the function shows a value holding ones of the bound's type, since interpolation shows parts with `Show`: `"{[x]}"` or `"{Some(x)}"` there calls `show` on `x`, so a `show` that hands its own value to such a function is refused, while one handing it a part (`pr(kids)` where `pr` shows `"{xs}"`, or `pr(k)` for an element `k` where `pr` shows `"{["a": x]}"`) recurses on parts. Nor is a generic function that calls itself, such as `leq(xs: L[t], ys: L[t]) where Eq[t]` recursing on the tails of a list of your own: each of its calls of itself passes its own bound on to itself, so an impl handed to it is refused.
    - **Size:** The check follows the distinct ways the parameters of a group's members relate across any run of calls, each way relating every parameter of the function called. It refuses a group as too large to follow (split it into smaller groups) once there are more than 10,000 such ways and they relate more than 1,000,000 parameters in all. A group of `n` functions that each pass one argument on has `n × n` ways of one parameter each, so a thousand such functions are followed; a function of sixty parameters that passes them on in many orders is refused after about 16,700 ways. A function that another function is handed to, or a generic function an impl is handed to through a bound, is followed only while it calls what it is handed in at most 10,000 distinct ways. A lambda or a local `fn` handed to a function that calls it in more than 64 distinct ways is treated as called on anything, so there `fn(a, b) { f(a) }` is refused, while `f` handed by its own name is still followed.
  - **`for` loops:** `total` does not yet check that a loop over a user-defined iterator finishes.
  - **Built-ins that run a function** finish only if it does: `map`, `par_map` and `isolate::run` carry the `Diverge` of the function they are given. `isolate::run` contains a stack overflow, which is a trap, but not a loop that never ends.
  - **Domain obligations** (`xs[i]`, `d[k]`, division and modulo by zero, empty `last`, `assert`, `rand_int(lo, hi)` needing `lo <= hi`, callee `requires`) must be discharged via `requires`, guards, `for i in range(0, len(xs))`, `indices()`, `enumerate()`, or `.get()`; otherwise the checker emits `E_TOTAL_OBLIGATION`. So must a format spec that may not fit its value's type (section 1.3).
  - **Float to `Int`:** `to_int(x)` traps on `NaN` and on values outside `Int`. Use `float::checked_to_int(x)`, which returns `None` for those, or bound `x` on both sides first: `if x >= -9223372036854775808.0 and x < 9223372036854775808.0 { to_int(x) } else { ... }`. The prover follows the range of every `Float` value through literals, `to_float`, `+ - * /`, `sqrt` of a non-negative value, `min` and `max` (in the same order, so the clamp `to_int(min(max(x, 0.0), 10.0))` checks: `min(NaN, 10.0)` is `10.0`), `requires`, and guards on a local, a `var` or a field, so `to_int(to_float(c) * 1.8 + 32.0)` checks under `requires c >= -1000 and c <= 1000`. A lower bound alone never rules out `NaN`, which sorts last, and a divisor that may be zero (including `-0.0`) gives no range.
  - **A `var` written in a branch:** after an `if` (with or without `else`, or an `else if` chain), a `match`, or `and`/`or` whose right side writes a `var`, the prover knows what every path that reaches the end leaves known about it, its range and how it compares with other values; a missing `else` is the path on which the condition is false. So the clamp `var y = x; if y < 0.0 { y = 0.0 }; if y > 10.0 { y = 10.0 }; to_int(y)` checks, as does `var i = k; if i < 0 or i >= len(xs) { i = 0 }; xs[i]` under `requires len(xs) > 0`. A loop that writes a `var` forgets what was known about it.
  - A `total fn` vouches for its own body and the named functions it calls or passes as values, not arbitrary function values supplied from outside (including closures captured from an enclosing plain `fn`). It vouches for its parameters' default values too, even if every call supplies the argument: where `lp` may not finish, `total fn f(n: Int = lp(3)) -> Int { n }` is refused, while the default of a plain `fn` is checked only where code that must finish leaves the argument out of a call.
  - A top-level `let` it uses counts as such a named function when the binding's type may hold a function: its whole initializer must then pass as `total` code, including parts that only run at startup. Reading only function-free data out of the binding (`cfg.n`, `let (n, _) = p`) needs nothing, and a binding whose type holds no function is never checked.
  - `ker audit` reports, per definition, `proved_obligations` and `unproved_domain_obligations` (every domain site in a plain `fn` is unproved) and `proved_ensures` of `total_ensures`; `--contracts=verify-proved` re-checks every statically proved `requires`/`ensures` and every proved index, key, divisor and `array::dot` length at run time, where a failure is `E_PROVER_SOUNDNESS_BUG`.
  - Plain `fn` keeps runtime checks for zero Day-1 friction.
  - Hardware representation limits (64-bit `Int` overflow, OOM, stack limit) sit outside `total fn` and are reported separately in `ker audit` (`may_overflow`).
- **Unified `test` (unit & property tests):**
  - Unit test: `test "addition" { assert 1 + 1 == 2 }`. Its body has type `()`: `test "x" { 1 == 2 }` is a type error rather than a discarded result, so write `assert`.
  - Property test: `test "floor_mod range" (a: Int, b: Int) { b <= 0 or (a % b >= 0 and a % b < b) }` (returns `Bool` so the shrinker can find minimal counterexamples).
  - Inputs are generated from each parameter's type, so every parameter needs a concrete one: a parameter whose type still has a type variable (`x: a`, or no annotation that inference can settle) is refused with `E_PROP_POLY`.
  - What generation needs is checked where the property (or a law's property) is declared, with the ordinary trait rules, and a lack is `E_PROP_GEN` before anything runs. Every input type needs `Arbitrary` (function-free data; an opaque type from another module needs its owner's `derive(Arbitrary)`, and a derived opaque type's type arguments need it too), and the key type of each `Set`, `Dict` or `SortedDict` inside an input needs `Ord`.
  - An input holding `Fin[n]`, `DynFin` or `F16` / `BF16` is refused as well (`E_PROP_GEN`), since the run time carries them as `Int` and `F32`: take an `Int` and use `ix::from_int(n)`, or an `F32`. A phantom type argument such as `Tag[Fin[4]]` holds no value and is fine.
  - A nested data type (one whose recursion wraps its parameter, as in `Nest[a] = Leaf(a) | Node(Nest[Array[a]])`) is generated level by level, and what it can hold at any level is checked the same way; a `Set`, `Dict` or `SortedDict` inside one whose key type mentions the type's parameter (`Here(Set[a])`) is refused, since its key type isn't known before the run, while one with a written-out key type (`Here(Set[Int])`) is generated. A generic type with an `invariant` inside one follows the same rule.
  - Generated inputs, and the smaller ones tried after a failure, keep the invariants of their types (a `spec invariant` not in `--release`). The fields a broken clause names are generated again, those that hold values with invariants of their own less often than the others. Every broken clause counts as a try, and the tries of all the values that one parameter's input holds, nested ones included, count together: the more there are, the shorter the arrays and the smaller the nested values still to be made, and after 1000 the property fails with `E_PROP_GEN`. For a clause that few values keep, take the fields as inputs and build the value inside the property.
  - Tests are hermetic: direct host I/O effects are forbidden inside `test` blocks.

---

## 5. Core Traits & CLI Summary

- **Core traits:** `Eq`, `Ord : Eq`, `Show`, `Display`, `Arbitrary`, `Len`, `Index` (with `has(self, k)`), `IndexSet`, `Iterator`, `Iterable`, `Send`, `Data`. The owner of a type may write its own `Eq`, `Ord`, `Show`, `Display` or `Arbitrary` impl; those methods are `total`, so an impl is checked as total code even without `total`. `arbitrary` cannot be called by name: only the property runner calls it, never with a negative size, so an impl may assume `size >= 0`.
- **Bounds on the rest of a record:** in `fn same(a: {x: Int | r}, b: {x: Int | r}) -> Bool where Eq[r]`, the bound `Eq[r]` (likewise `Ord`, `Show`, `Display`, `Arbitrary`, `Send` and `Data`) asks the trait of every field in `r`. Without it, `a == b` is `E_MISSING_BOUND`, since `r` may hold a function; each caller supplies fields that satisfy it.
- **Impls and instance selection:**
  - An impl is selected for a constraint by its full head, and the chosen impl's `where` bounds and associated-type equalities must all hold where it is used. When the type still has unknown parts, an impl is chosen only if its head is the one that fits: with `impl T[Box[Int]]` and `impl T[Box[String]]`, `B([]).t()` waits for something else to settle the element type, an unannotated function keeps the constraint (`fn f(xs) { B(xs).t() }` works for both), and if nothing settles it the use is `E_AMBIGUOUS_IMPL`, which names a type to write. The candidates are the impls the code's own package sees, which are its own, its dependencies' and `std`'s, so an impl a client adds never changes how its library checks. The order of impls never matters. A type parameter is matched like any type: a blanket `impl C[a]` proves `C[t]` for a type parameter `t` without a `where C[t]`, and its own `where` bounds are then needed of `t`. A variable written twice in a head (the `r` of `impl C[({ x: Int | r }, { y: Int | r })]`) matches only where both places hold the same type (rows equal up to field order). A closed record in a head (`impl T[{x: Int}]`) matches only a closed record: `{x: Int | r}` may hold more fields, so it needs a bound or an impl of its own.
  - Effects never tell two impls apart. Two impls whose heads differ only in the effects of their function types overlap (`E_COHERENCE`; wrap one of the types in its own `struct`). An impl written for function types with particular effects (`impl Show[Wrap[() -> Int ! {}]]`) is refused where the type at the use has other effects (`E_NO_IMPL`); write the impl for any effects, `! e`, to cover them all. For the same reason an impl can't take a type from the effects: a type variable that its head mentions only inside effects (the `a` of `impl T[() -> Int ! {Throw[a] | e}]`) is `E_IMPL_EFFECT_PARAM`. Mention it outside them too, or write a generic function, which gets the type from each call.
  - An impl of a derivable trait (`Eq`, `Ord`, `Show`, `Display`) for only some instances of a type (`impl Show[W[Option[t]]]`) may not need more than the derived instance for those types needs (`E_SPECIALIZED_IMPL_BOUND`); an impl for every instance (`impl Show[W[t]]`) may.
  - The `Iterable` instances of the built-in collections are ordinary prelude impls: an `Array` or a `List` walks itself (`Iter` is `Cursor[Array[a]]` or `Cursor[List[a]]`), and a `Dict`, `SortedDict` or `Set` walks a snapshot of its entries or elements (`Iter` is `Cursor[Array[Item]]`), so `Iterator`'s `Item` is the element type.
- **Associated types:** an associated type (`c::Item` in a signature, or the `Item` a trait method returns) has one meaning at any type, a type variable or a compound type such as `W[c]` alike. It is, in order:
  - what a `where` equation in scope says (`where It[W[c], Item = String]`, a supertrait's associated type included, and an enclosing function's equations inside a local `fn`);
  - otherwise, what the instance selected for that type says;
  - otherwise, under a bound without an equation (`where It[W[c]]`), an abstract type that is the same at every use.

  Each caller proves every equation of what it calls, so a function whose equations contradict each other or an impl can't be called. Without a bound on `c`, `c::Elt` means the only trait that declares an `Elt`, and each use needs that trait; when several traits do, `E_MISSING_BOUND` lists them and the signature must say which. A local `fn`'s `where` bounds are checked on any type, not only on a variable.
- **Hand-written core impls inside data:** a hand-written `Eq`, `Ord` or `Show` impl, generic (`impl Eq[Box[a]] where Eq[a]`) or for one instantiation (`impl Eq[Box[Int]]`), also runs where `==`, `<`, `cmp`, `show`, `debug_trace` or string interpolation meets its type inside an array, tuple, record or other data type, on both backends; each instantiation uses its own impl, a type holding a tensor whose size is known only at run time (`with v <- tensor::sized(xs)`) included. Interpolation shows the parts of a container with `Show`, never with their `Display`: `"{[x]}"` inside `X`'s own `display` runs `X`'s `show`, and needs what that `show` needs. The run time carries `Fin[n]` as an `Int` and `F16` / `BF16` as an `F32`, so a program that meets two types differing only there inside containers, one of them with an impl (`[Box { v: i }] == ...` with `i: Fin[2]` beside `impl Eq[Box[Int]]`), is refused (`E_UNSUPPORTED_RUNTIME`, naming both). An effect law's comparison uses only the impls without type parameters (Chapter 3, section 4.2).
- **Generalization:**
  - A definition without a complete signature is typed from its own body and generalized with the bounds its body needs. One with a complete signature (every parameter and the return type written) is checked against it.
  - A type the body leaves unknown (the elements of a `[]` nothing else fixes) is settled first, by the default the constraints on it give, whatever their order: `ToError` gives `Error`; else `Div`, `Real` or `FromFloat` gives `Float`, even beside `Add`; else the other arithmetic traits give `Int`; else `Concat` gives `String`; else it is `()`. Only then is the definition generalized, so the `where` bounds of an impl that a default selects (with `impl Table[Col[k, Int]] where Name[k]`, `table(Col { key: key, vals: [] })` once `+` on the elements makes them `Int`) are part of its type and checked at every use.
  - A top-level `let` has one type, and its own initializer settles it, with the default of a number literal where one is needed. `let empty = []`, `let none = None` and `let same = fn(x) { x }` leave a type unknown, and so does `let get_x = fn(r) { r.x + 1 }`, the rest of the record: each is `E_UNSETTLED_LET` at the `let`, whatever its uses say. Annotate it (`let empty: Array[Int] = []`), or write a function with `fn`, which works at many types (`fn same(x) { x }`). Unknown effects are no reason to refuse it: `let k = fn() { 1 }` is accepted.
  - In a recursive group, calling a definition with a complete signature does not tie the caller's types to it, so an inferred definition can still be used at several types inside the group: `fn ident(x)` may be called at `Int` and at `String` from `fn loop_n(n: Int) -> Int`, even when `ident` calls `loop_n`. Without that signature, both uses share one type. A type that a definition's own type leaves out but another member's has (the elements of the `[]` that `f` passes in `g(n - 1, [])`) is fixed by nothing in that definition, and is settled there as outside a group, from its own constraints and the bounds of the member it is passed to: by their default (`Add` gives `Int`), as `()` when nothing asks anything of it, or as `E_AMBIGUOUS_IMPL` when several impls fit. A bound with no default is then checked at `()`, as outside a group: `g(n - 1, None)`, where `g` takes the length of the option's content, is refused because `g` needs `Len[Unit]`.
  - A local `fn` is generalized the same way: its written `where` bounds, and the constraints its body leaves on its own type variables, become part of its type, and each use must meet them. A local variable stays monomorphic when it is captured from the enclosing definition, types a literal, or is part of a constraint still waiting to know which impl applies: unlike a top-level function, an unannotated local `fn f(xs) { B(xs).t() }` is not generalized over `T[Box[a]]`, so its uses settle one element type for all of them.
- **Host effects for the process (v1.2):**
  - `Args.args() -> Array[String]` gives the program's arguments (never the program name): those after the first `--` in `ker run prog.ker -- ARGS`, or a built binary's own. When `main`'s effects include `Args`, a non-UTF-8 argument stops the program before `main` with `error[E_ARGS_NOT_UTF8]: program argument N is not valid UTF-8` (exit 2), on the evaluator and in native binaries alike.
  - `Env.env_var(name) -> Result[Option[String], IoError]` reads one variable (`Ok(None)` when unset); an empty name or one containing `=` or NUL is `E_ENV_NAME`, a value that is not UTF-8 is `E_ENV_NOT_UTF8` (both `InvalidInput`). There is no way to list or set variables.
  - `test` and `prop` may not use `Args` or `Env` (`E_NONHERMETIC_TEST`; fake them with `cli::with_args` and `env::with_vars`), `itest` may, and a `--shared` export may not.
  - `Foreign` is an operation-less marker effect that `ker audit` never erases.
- **CLI:** `ker check` (`--strict`, `--json`), `ker run` (`--contracts=verify-proved`, `-- ARGS`), `ker test` (`--seed`, `--samples`), `ker fmt` (`--check`, `--write`), `ker audit` (`--json`), `ker iface`, `ker hash`, `ker graph`, `ker query`, `ker repl`.
