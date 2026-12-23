# Ker 0.1 — Design

Ker (`ker`, `.ker`) is a small, effect-typed, capability-secure functional
language with a compiler that doubles as a structured oracle for AI agents.
This document is the unified specification for v0.1: the language kernel,
how its power is disclosed progressively, the security model, the frozen
Core IR shared by both back ends, the native architecture, and the agent
protocol. `PLAN.md` holds the goals and milestones; this file says what the
implementation does. Where the two differ, this file describes the code.

Status at v0.1: the front end, static/AI engines (`check --json`, `?holes`,
`iface`, `query`, `hash`, `audit`, `fmt`), frozen Core IR, multi-shot
reference evaluator, shrinking property-test runner, REPL, native C11/Perceus
FBIP compiler, and hardening regression suite are all implemented and verified.

---

## 1. Pipeline

```
source ─ lexer ─ parser ─ AST ─┬─ fmt (canonical text, comments kept)
                               └─ resolve ─ totality ─ infer ─ contracts ─ Checked
                                                                         │
     hash · audit · query · iface · check --json  ◄──────────────────────┤
                                                                         ▼
                                                   lower (monomorphize, ANF,
                                                   closure-convert, match → switch)
                                                                         │
                                                              Core IR v1 (verify)
                                                               ┌─────────┴─────────┐
                                                           eval (M2A)        native → C11 (M2B)
```

Type checking and the recursion check decide each other: a function that
may run forever carries `Div`, and types decide which impl and which
function each call runs. So the driver (`check_with_foreign`) runs them in
rounds, each type check under the previous round's answer, until a round's
answer is the one it ran under; a program whose answer comes back to an
earlier one is refused.

| Module | Role |
|---|---|
| `sha256` | FIPS 180-4 SHA-256 (source digests, content hashes) |
| `span` | byte spans, `SourceMap`, line/column |
| `diag` | diagnostics, repairs, holes; Elm-style text and JSON schema v1 |
| `lexer`, `ast`, `parser` | tokens with trivia; AST with stable node ids; recursive-descent parser with recovery |
| `fmt` | canonical, idempotent, comment-preserving formatter |
| `resolve` | names → typed ids (`DefId`, `TypeId`, `EffectId`, `TraitId`, …), prelude, multi-file `use`, dependency graph |
| `totality` | divergence analysis (D1–D3, §4.6) |
| `types`, `infer` | HM inference with scoped-label rows for records and effects, traits, handlers, holes |
| `exhaust` | Maranget usefulness: exhaustiveness witnesses, redundant arms |
| `contracts` | purity and static discharge of `requires`/`ensures`/`decreases`/`assert` |
| `hash` | alpha-equivalent definition digests and transitive dependency digests |
| `tools` | `audit`, `query`, `iface`, signatures |
| `core_ir`, `lower` | frozen IR and the lowering into it |
| `driver` | load → check orchestration |
| `json` | dependency-free JSON value, printer and parser |
| `eval`, `repl`, `cli`, `main` | multi-shot delimited-continuation evaluator, shrinking `prop` runner, CLI, REPL |
| `native` | Perceus/FBIP reference counting, evidence-passing direct effects, C11 emitter & runtime |

The package has no dependencies. Everything — hashing, JSON, the C
toolchain driver — is in-tree.

---

## 2. The kernel (K1–K3)

Ker has one small core. Every surface construct desugars locally into it.

**K1 — pure functional core.** Functions and closures, `let`, algebraic
data types, `match`, records, tuples, arrays, strings, Int (64-bit,
checked) and Float (IEEE binary64). A function whose signature has no
`!` is *pure and total*.

**K2 — effects.** User-declared algebraic effects with *deep* handlers,
optional handler state, and resumptions that may be called zero, one or
many times. Effect rows and record types share one mechanism: Leijen-style
scoped-label rows with row variables. Effects replace exceptions
(`Fail`), mutable state (`Store` + a stateful handler), dependency
injection and mocking (swap the handler), generators and nondeterminism
(multi-shot `resume`).

**K3 — graded power.** Traits with monomorphized instances, contracts,
termination measures, hermetic `test`/`prop` declarations, modules.

Local desugarings (all performed by the checker/lowering, none needs new
core forms):

| Surface | Core |
|---|---|
| `a + b`, `a - b`, `a * b`, `-a` | `Num` methods (`Int`, `Float` builtin; user impls such as `Num[Dual]`) |
| `a / b` | `Real.div` (Float, `Array[Float]`); `Int / Int` is an error with a `quot` repair |
| `a ++ b` | `Concat.concat` (String, Array, List) |
| `==`, `<`, … | structural comparison (§7.3) |
| `x \|> f(a)` | `f(x, a)` |
| `a and b`, `a or b` | `if` (short-circuit); `&&` / `\|\|` are errors with a repair |
| `not x` | `x == false` |
| `with f(args); rest` | `f(args, fn() { rest })` |
| `{ ..r, x: 1 }` (record update) | record construction from the old fields |
| `assert e` | contract check (`Assert`) |
| `if c { a } else { b }` | `match` on Bool |

### 2.1 Syntax at a glance

```ker
// line comment; `///` is a doc comment attached to the next item
use std::map // modules: `use a::b`, items are `pub` to export

type Shape = Circle(Float) | Rect(Float, Float)

alias Point = {x: Float, y: Float} // records are structural

alias Pair[a] = (a, a)

effect Fail {
  fail(msg: String) -> Never // never returns: aborts to its handler
}

trait Area[t] {
  fn area(x: t) -> Float
}

impl Area[Shape] {
  fn area(s) {
    match s {
      Circle(r) => 3.14159 * r * r,
      Rect(w, h) => w * h,
    }
  }
}

fn safe_div(a: Float, b: Float) -> Float ! Fail
  requires true
{
  if b == 0.0 { fail("division by zero") } else { a / b }
}

fn attempt(action: () -> a ! {Fail | e}) -> Result[a, String] ! e {
  handle action() {
    return(x) => Ok(x),
    fail(msg) => Err(msg),
  }
}

test "dividing by zero fails" {
  assert attempt(fn() { safe_div(1.0, 0.0) }) == Err("division by zero")
}

test "max is an upper bound" (a: Int, b: Int) {
  max(a, b) >= a and max(a, b) >= b
}

fn main() ! Console {
  println(show(attempt(fn() { safe_div(1.0, 4.0) })))
}
```

Keywords: `fn let match if else type alias effect handle return resume trait
impl where requires ensures decreases result test prop assert use pub opaque
with not`. Statements in a block are separated by `;`; the last expression
is the block's value. Match arms and handler clauses are separated by `,`.
Ker is not layout-sensitive.

Parameters are names (optionally annotated); destructuring happens with
`let` or `match`. Annotations are optional everywhere except on effect
operations and trait methods.

Shorthands (the formatter prints the long form): a body that is one
expression can follow `=` (`fn square(x) = x * x` is
`fn square(x) { x * x }`); a single effect needs no braces (`! Console` is
the closed row `! {Console}`, while a lowercase `! e` is a row variable);
and `if c { … }` without `else` has type `Unit` (its branch must be `Unit`).

---

## 3. Progressive disclosure ("the Python of FP")

Each level is usable on its own; nothing from a later level is needed to
read or write code at an earlier one.

1. **Day 1 — scripts.** `fn main() -> Unit ! {Console} { println("hi") }`.
   Types are inferred (`fn id(x) { x }` is `fn id(x: a) -> a`); no imports
   for the prelude (`Option`, `Result`, `List`, `map`, `filter`, `fold`,
   `range`, `show`, `std::map`, …). Errors are plain English with a hint and,
   when possible, a concrete fix.
2. **Week 1 — data and patterns.** ADTs, records, `match` with exhaustiveness
   witnesses ("this `match` doesn't handle `Tri(_, _)`").
3. **Week 2 — effects as capabilities.** A function that prints says
   `! {Console}`; the checker tells you exactly which call needs it and
   offers the signature edit. `test` blocks are hermetic; `seeded(42, …)`
   makes randomness deterministic.
4. **Month 1 — your own effects and handlers.** State, failure,
   transactions, mocking, probabilistic programming (`flip` resumed twice).
5. **Expert — traits, contracts, termination, content hashes.** Generic code
   (`fn cubic(x) { x * x * x - x }` is `where Num[a]` and is monomorphized
   at each use), `requires`/`ensures` proved statically when possible,
   `decreases` measures, `iface`/`query`/`hash`/`audit` for large systems
   and for agents.

---

## 4. Static semantics

### 4.1 Types

Base types `Int`, `Float`, `Bool`, `String`, `Unit` (`()`); `Array[a]`,
`Dict[k, v]` (insertion-ordered) and `SortedDict[k, v]` (key-ordered); tuples; records `{x: Int, y: Float}`
(open records `{x: Int | r}` in signatures); user ADTs; functions
`(a, b) -> c ! row`. There are no implicit numeric conversions; `to_float`
and `to_int` convert explicitly.

### 4.2 Inference

Bidirectional Hindley–Milner with let-generalization at top-level and
local `fn` definitions.

* Annotations on a top-level function are checked against its body: a
  fully annotated function's type variables are rigid (skolems), so
  `fn id(x: a) -> a { 1 }` is rejected.
* Rows (records and effects) are scoped-label rows with a tail variable.
  When a function value's *closed* effect row meets a call site it is
  opened, so a pure function may be passed where an effectful one is
  expected. Rows are closed again at generalization.
* Residual trait constraints on generalized variables become the scheme's
  `where` bounds. Unresolved numeric constraints default: `Num` → `Int`,
  `Real` → `Float`, `Concat` → `String`.
* **No subsumption past labels.** A callee with row `{Dist | e}` cannot be
  called where the ambient row is `{Dist, Rand | e}` with rigid `e`; write
  the parameter as `() -> a ! {Dist, Rand | e}` (as `c_sprinkler` does).
  Skipping labels would let a polymorphic callee's operations be caught by
  an unrelated handler — and with parameterized effects (`State[Int]`
  vs `State[String]`) that is a type-safety hole. A sound, restricted
  subsumption (non-parameterized labels from the enclosing function's own
  row) is a candidate for a later version.

### 4.3 Effects and handlers

* A signature `-> T` with no `!` means *no effects and total*. `! {E1, E2}`
  lists effects; `! e` or `! {E | e}` is effect-polymorphic.
* `handle body [state s = init] { [return(x) => …,] op(args) => …, … [finally => …] }`
  installs a deep handler around `body`. In a clause, `resume(v)`
  (`resume()` is `resume(())`) continues the computation; the continuation
  reinstalls the handler. Handler state is a clause-scoped `var`: a clause
  updates it with `s = next` *before* `resume` (`E_STATE_AFTER_RESUME`
  after), and the continuation carries the new value. The `return` clause
  and `finally` read the state by name. Every operation of the effect must have a clause
  (`E_MISSING_OP`); clauses run outside the handler.
* Typing: if the handler's effect is `E` and the surrounding row is `ρ`,
  the body runs with `{E | ρ}`, clauses run with `ρ`, and the handle
  expression has the `return` clause's type.
* The resumption is classified for back ends (§6.5): `Never` (no resume:
  abort), `Tail` (resume once, in tail position), `Once`, `Many`.
* `Div` (possible non-termination) is an effect that **cannot be handled**
  (`E_HANDLE_DIV`): no handler can decide whether its body terminates.

### 4.4 Traits

Traits declare methods; `impl Trait[T]` provides them. Instances are
resolved statically and every generic function is **monomorphized** — there
are no dictionaries at run time. Coherence: at most one impl per
(trait, head) in the whole program (`E_COHERENCE`). Builtin instances:
`Num[Int]`, `Num[Float]`, `Real[Float]`, `Concat[String]`,
`Concat[Array[a]]`. Prelude impls: `Num[Array[a]] where Num[a]`
(element-wise), `Real[Array[Float]]`, `Concat[List[a]]`. `Eq`, `Ord` and
`Show` are structural pseudo-traits: any function-free type satisfies them,
but a generic function must still state `where Ord[k]` (`E_MISSING_BOUND`).

### 4.5 Patterns

Constructor, literal, tuple, record, wildcard and binder patterns.
Exhaustiveness and redundancy use Maranget's usefulness algorithm; a
non-exhaustive match reports a concrete witness (`E_NONEXHAUSTIVE`, e.g.
`Tri(_, _)`), an unreachable arm is a warning (`W_REDUNDANT_ARM`). `let`
patterns must be irrefutable (`E_REFUTABLE_PATTERN`).

### 4.6 Totality

The word `total` on a function or a trait method promises that it
terminates, and so does a function type marked `total` or with its effects
written out without `Div` (`() -> Int ! {}`; a row variable in them may still
stand for `Div`). The effects written on a plain `fn` declaration promise
nothing: a `pub fn` not declared `total` may run forever whatever it writes,
and a private top-level one is judged by its body. Code that must terminate
keeps to these rules, and a plain `fn` that breaks one has `Div`:

* **D1** recursion must shrink a value. Functions that call each other,
  directly, through functions they are handed to, or through the trait
  impls they reach, form a group; a function calling itself is a group of
  one. However the group's calls follow one another, some parameter must
  be passed a strict part of its own value each time round (the
  size-change principle): a variable a pattern binds from it, a field or
  element read from it, or a value read back out of a standard-library
  call that only hands back what it is given. The parameter that shrinks
  may differ from call to call, so `merge(xs, b)` beside `merge(a, ys)`,
  and a pair of functions calling each other on parts, both end. A
  function that calls itself directly may instead carry `decreases m`, an
  `Int` measure that must be `>= 0` and smaller at each such call (proved
  in a `total fn`, checked at run time in a plain `fn`); it covers no
  other member of a group and no call through a value. A use the check
  cannot follow (the function stored or returned as a value, handed to
  code it does not read, or reached through a dispatch it cannot account
  for) counts as one that does not shrink. The cases are in
  `docs/reference/01-surface-and-effects.md`, section 4, under
  "Structural recursion";
* **D2** matching on a negatively recursive type (a value of it can meet a
  value of the same type through a flip: to the left of an arrow, or
  through an argument of a data type or effect that takes it in, at any
  depth) is `Div`. An effect's argument goes the way it occurs in the
  operations: out through a parameter, in through a result, both ways
  when it occurs both ways. An argument `t` of `E[t]@s` that mentions the
  instance `s` goes nowhere, since no handler can supply it. A type that
  does not show what it holds (`Shared`) holds its parameter as a field
  would. A path through an effect's own operations is not D2's: D3 asks at
  every handler of that effect, refusing a path that brings a function
  performing it in (an odd number of flips) and accepting one that only
  hands such a function out (an even number);
* **D3** handling a self-referential effect is `Div`: one whose operations
  can hand a function performing that effect to the code that performs
  it. An effect whose declaration alone does so is refused whatever the
  handler's arguments are. Otherwise the question is asked at the
  handler's arguments, where a type variable a generic function is
  written over is apart from every other type (a value made at it is the
  data-type rule's business where it is taken apart). An operation's own
  type variable may be anything in the operation's result, which its
  performer gets back at what it chose; in one of its parameters, a
  function performing an effect at it, or at it as the instance, is taken
  to reach no handler. That rests on two facts: every handler makes a
  fresh instance, and the label check (`Lowerer::label_args`) refuses a
  handler at a label whose argument names an operation's own type
  variable, which the running program does not know. If such a handler
  becomes installable (by passing operations' type variables at run
  time), this must be derived again. The question gives up past
  fixed limits on the size of the arguments it follows and the number of
  declarations it visits, and giving up counts as self-referential.

A violation in a function declared `total` is `E_NOT_TOTAL`, with a repair
(applicability `authority-change`) that drops the word when the function is a
top-level one; a `decreases` measure that is not proved there is
`E_TOTAL_OBLIGATION`. In an impl of a `total` trait method, and where a
`total fn` calls a function that may not terminate and lacks no other
effect for the call, it is `E_DIVERGENCE`, with a hint and no repair. `Div`
propagates through callers like any effect.

### 4.7 Contracts

`requires` (checked at entry), `ensures` (checked before return, with
`result` bound), `decreases`, and `assert`. Contract expressions must be
pure and total (`E_IMPURE_CONTRACT`). The interval prover classifies each
contract as **Proved** (check erased), **RuntimeCheck** (kept as an IR
contract check with blame), or a static failure: a call whose arguments
violate a callee's precondition is `E_CONTRACT_VIOLATION`; a precondition
that is always false, or a postcondition that can never hold for the value
the body returns, is `E_CONTRACT_FAILS`.

### 4.8 Tests and properties

`test "name" { … }` and `prop "name" (x: T, …) { bool-expr }` may use only
`Div` — no host effects. A test that prints or draws random numbers is
`E_NONHERMETIC_TEST` (the hint suggests `seeded`). Properties are run by
the evaluator with seeded generation, shrinking and a replay command (M2A).

### 4.9 Holes

`?name` is a typed hole. The checker reports its expected type, the allowed
effect row, the variables in scope, and ranked candidate fills: in-scope
variables (closest first), nullary constructors, constructors and functions
whose result unifies (with their remaining sub-holes). A program with holes
is a warning, still lowers, and traps if a hole is reached.

---

## 5. Capability security

Ambient authority does not exist: a function can only perform the effects
in its type, and the type is checked.

* **Host effects** are ordinary prelude effects marked `host`:
  `Console` (`println`, `print`, `read_line`, `bench_reset_stats`,
  `bench_report_stats`), `FS` (`read_file`, `write_file`), `Clock`
  (`now_ms`), `Rand` (`uniform`, `rand_int`). Unhandled host operations
  fall through to the runtime; any handler can intercept them (sandboxed
  FS, mocked clock, `seeded` randomness).
* **Pure by default.** A pure function calling `println`, `read_file` or
  `uniform` is rejected (`E_UNHANDLED_EFFECT`) with the call chain in the
  message and a digest-guarded repair adding the effect to the signature.
* **Constants** (top-level `let`) must be pure (`E_IMPURE_CONSTANT`).
* **`main`** takes no parameters (`E_MAIN_SIGNATURE`) and may perform only
  host effects and `Div`; any other effect must be handled inside it.
* **Contracts** are pure and erasable; **tests** are hermetic (§4.7–4.8).
* **`ker audit`** emits a capability manifest: for every definition its
  effect set (`PURE/TOTAL` when empty and total), whether it is
  effect-polymorphic, and for each effect a provenance chain to the
  operation that needs it (`greet -> shout -> Console.println`;
  `caller -> spin -> possible non-termination`), plus the host effects the
  whole program can reach from `main`. Effects of functions a definition
  returns (directly or inside tuples, records, arrays and data types) are
  reported separately as latent effects (`EXECUTION-PURE; RETURNS CLOSURE
  WITH FS`, with the chain into the closure), and provenance follows callees
  that return such closures (`main -> make -> FS.read_file`). Each entry
  carries its content digest so a reviewer can pin what was audited.
* **Memory safety.** No null, no unchecked indexing (array access traps),
  checked Int arithmetic (overflow, division by zero and
  `i64::MIN / -1` trap), and no user-visible pointers. The native back end
  must uphold the same guarantees under ASan + UBSan.

The red-team scope is in `SECURITY_THREAT_MODEL.md`.

---

## 6. Core IR v1 (frozen)

`src/core_ir.rs` is the contract between the front end and both back ends.
Its module documentation lists the invariants; `core_ir::verify` checks
them and `lower_program` runs it on every lowered program
(`E_INTERNAL_IR` on failure).

### 6.1 Shape

* `Program { types, effects, functions, globals, tests, props, entry,
  source_digest, sources }`. Types, effects and functions are referenced
  by index newtypes (`TypeIdx`, `EffectIdx`, `FnId`, `GlobalId`); locals by
  per-function `LocalId`.
* **Monomorphic, A-normal form, closure-converted.** Every value is named
  by `Let`; operands are `Atom`s; control flow is `Switch`.
* **Calling convention.** A function's `captures` come first, then its
  `params`. `CallDirect` passes `captures ++ params`; `MakeClosure` packs
  captures; `CallIndirect` passes params only.
* **Handlers.** `Handle(Handler { effect, state, body, body_ty, ret,
  clauses, result_ty })`: `body` is a closure `fn(captures) -> body_ty`;
  `ret` is `fn(captures, value[, state])`; each clause is
  `fn(captures, args…, k: Cont[, state])` with a `ResumeKind`. Clauses
  are sorted by operation index and cover every operation.
  `Resume { k, args }` passes `[v]` or `[v, new_state]`.
* **Effects are dynamic.** Rows are erased; `Perform` finds the innermost
  handler for its effect; handlers are deep.
* **Contracts.** `ContractCheck { kind, cond, message, source, blame }`
  for every contract not proved statically.
* **Holes and impossible paths.** `Hole { name, ty }` traps with the hole's
  name; `Trap { message }` marks unreachable code.

### 6.2 Naming (stable, used by tests and benchmarks)

Instances are `name<T1, T2>` (`cubic<Dual>`, `insert<Int>`); a
non-generic definition keeps its plain name. Lifted children are
`parent#lambdaN`, `parent#withN`, `parent#handleN.body1`,
`parent#handleN.return1`, `parent#handleN.<op>1`, `parent#armN` (shared
match arms), `parent#measureN`, `parent#<localfn>N`. Tests are `test#i`,
properties `prop#i`, global initializers `<name>#init`.

### 6.3 Semantics of builtins

Arguments are evaluated before the operation. "Traps" means a runtime error
that aborts the program (exit code non-zero) with a message and, when known,
a source span; both back ends must produce the same trap *category* for the
same program (§6.4).

* **Int**: `IntAdd/Sub/Mul/Neg/Abs` trap on overflow; `IntQuot` truncates
  toward zero and traps on zero divisor or `i64::MIN / -1`; `IntRem` has the
  dividend's sign and traps on zero; `Wrapping*` wrap; shifts trap unless
  `0 <= n < 64`; `BitShr` is logical.
* **Float**: IEEE binary64 with round-to-nearest; `ToInt` truncates and
  traps on NaN or out-of-range; `Approx(a, b, tol)` is `|a - b| <= tol`.
* **Arrays**: `ArrayGet`/`ArraySet` trap out of range; arrays are values
  (`ArraySet`/`ArrayPush` return a new array; a back end may update in
  place when the array is uniquely owned).
* **Maps**: persistent and ordered by the structural order of keys (§6.3.2);
  `MapGet` returns std `Option` (tag 0 `None`, tag 1 `Some`).

#### 6.3.1 Show

`Show` renders a function-free value structurally, as Ker-like source:

| Type | Rendering |
|---|---|
| Int | decimal, `-` for negatives (`-42`) |
| Float | below |
| Bool | `true` / `false` |
| String | quoted; `\n \t \r \\ \"` escaped, everything else verbatim (`"a\"b"`) |
| Unit | `()` |
| Tuple | `(1, "x")` |
| Array | `[1, 2, 3]` (`[]` when empty) |
| Record | `{x = 1.5, y = 2}`, labels sorted |
| ADT | `None`, `Some(3)`, `Cons(1, Cons(2, Nil))`, `Dual(2.0, 1.0)` |
| Map | `map{"alice" => 100, "bob" => 50}` in key order (`map{}` when empty) |

Fields are separated by `", "`; nested values use the same rules (strings
inside structures are quoted too). **Float** uses the shortest decimal
digit string that round-trips to the same binary64 value: zero prints
`0.0` or `-0.0`; if `1e-4 <= |x| < 1e16` it is printed positionally with
at least one digit after the point (`1.0`, `0.3577`, `8.0`, `1234.5`);
otherwise in scientific form `d[.ddd]e[-]x` with no `+` and no leading
zeros in the exponent (`1e16`, `1.5e-5`, `-2.5e20`); NaN prints `NaN`,
infinities `inf` and `-inf`. This is exactly Rust's `{:?}` for `f64`:
among the shortest digit strings that round-trip, the one closest to the
value, an exact decimal tie going to the larger magnitude (so `2^-44`
prints `5.684341886080802e-14`, not the 17-digit
`5.6843418860808015e-14`). A C implementation, for each `p` in 0..=16:
print `%.{p}e` (`p + 1` significant digits, correctly rounded); if it
round-trips through `strtod`, keep it, except that when `printf` settled an
exact decimal tie by rounding down (half to even) the digit string one unit
higher is used if it also round-trips. If it does not round-trip, test its
neighbour one unit in the last place on the other side of the value before
moving to `p + 1`: just above a power of two the rounding interval is
asymmetric, and that neighbour can round-trip when the nearest string does
not (Review B4). Lay out the chosen digits by the rule above.

#### 6.3.2 Comparison

`Compare(op)` compares two values of `arg_types[0]`: numbers numerically,
`false < true`, strings by Unicode scalar values (equivalently, bytewise
UTF-8), arrays, tuples and lists lexicographically, constructors by tag then
fields left to right, records by sorted labels, maps by their sorted entry
sequences. Floats follow IEEE at the leaves: `NaN` is unequal to
everything, so a compound value containing `NaN` is unequal to itself, and
an ordering decided by a pair involving `NaN` is false for `<`, `<=`, `>`,
`>=`. Map keys are ordered by the same comparison except that Float keys
use IEEE `totalOrder` (so `-0.0` and `0.0` are distinct keys and `NaN`
keys are well-behaved).

### 6.4 Runtime errors

Trap categories shared by both back ends: arithmetic (overflow, division by
zero), bounds (array index, shift), conversion (`to_int`), contract
(`requires`/`ensures`/`assert`/`decreases`, with blame span), hole
reached, unhandled user effect (impossible in checked programs, still
defined), and internal. Messages may differ in wording; categories and
source spans must agree (M3 differential gate).

### 6.5 Effect strategy hints

`ResumeKind` lets a back end pick an implementation per clause without
re-analysing the program: **Never** — abort to the handler (unwind,
dropping owned values); **Tail** — call the clause directly at the perform
site and continue (evidence passing, no continuation allocated);
**Once** — one-shot continuation; **Many** — multi-shot continuation that
must be copyable.

---

## 7. Native architecture (M2B)

The native back end compiles a Core IR `Program` to one self-contained C11
translation unit and invokes the system C compiler
(`native::compile_to_c`, `native::build_binary`; options in
`NativeOptions`).

### 7.1 Representation

Scalars (`Int`, `Float`, `Bool`, `Unit`) are unboxed. Heap values — ADT
constructors with fields, tuples, records, strings, arrays, maps,
closures, continuations — are reference-counted cells with a header
(refcount, tag, size class). Nullary constructors are immediate.

### 7.2 Perceus reference counting

Ownership is explicit in the generated code: every variable is owned
exactly once; `dup` is inserted before a non-final use and `drop` after
the last use on every path (including both arms of a switch and abort
paths of effect clauses). Parameters may be *borrowed* when the callee
never stores or returns them. An IR-level ownership verifier checks the
inserted operations before C emission (no use after the last owned drop,
balanced paths).

### 7.3 FBIP reuse

When a cell's refcount is 1 at a `drop` that is followed by a construction
of the same size class, the cell is reused in place ("drop-reuse"):
`reverse` on a unique list performs N reuses and zero fresh allocations;
on a shared list it performs zero reuses and leaves the input intact; on a
shared suffix it reuses exactly the unique prefix. `ArraySet`/`ArrayPush`
mutate in place when unique. `--no-reuse` (`NativeOptions::reuse = false`)
disables the optimisation for comparison. `stats` counts allocations,
reuses and frees, reported by `Console.bench_report_stats`.

### 7.4 Effects

`Tail` clauses compile to direct calls through an evidence vector (no
continuation allocation); `Never` clauses compile to a non-local exit to
the handler frame with RC-correct unwinding; `Once`/`Many` require
captured continuations. A clause shape the back end does not support is
rejected with `E_NATIVE_UNSUPPORTED` carrying the clause's source and span
(never a silent miscompile); the reference evaluator remains the semantic
oracle for every program.

### 7.5 Safety

Generated C must be free of undefined behaviour: checked arithmetic via
compiler builtins, explicit bounds checks, escaped string literals,
iterative destruction of long lists (no stack overflow on `N = 100_000`),
and a clean run under `-fsanitize=address,undefined`.

---

## 8. AI-agent protocol

The compiler is a deterministic, versioned oracle. Every JSON document
carries `schema_version: 1` and is byte-for-byte deterministic for the
same input (sorted diagnostics, sorted keys where order is not semantic).

### 8.1 `ker check --json`

```json
{
  "schema_version": 1, "tool": "ker", "tool_version": "0.1.0",
  "file": "x.ker", "source_digest": "<sha256 of the file>",
  "ok": false, "error_count": 1, "warning_count": 0,
  "diagnostics": [{
    "code": "E_UNHANDLED_EFFECT", "severity": "error",
    "message": "`load` is declared pure …, but it calls `read_file`, which needs `FS` …",
    "hint": "Add `FS` to the signature of `load` (`! {FS}`), or handle the effect inside it.",
    "file": "x.ker",
    "span": {"start": 33, "end": 45, "line": 2, "col": 3, "end_line": 2, "end_col": 15},
    "source_digest": "<sha256>",
    "expected": null, "actual": null, "witness": null, "notes": [],
    "repairs": [{
      "description": "allow FS in the signature",
      "start": 28, "end": 28, "replacement": " ! {FS}",
      "required_digest": "<sha256>", "applicability": "machine-applicable"
    }]
  }],
  "holes": [{
    "name": "acc_hole", "file": "…", "span": {…},
    "expected_type": "List[Int]", "allowed_row": "{}",
    "scope": [{"name": "xs", "type": "List[Int]"}, {"name": "acc", "type": "List[Int]"}],
    "candidates": [
      {"expr": "acc", "type": "List[Int]", "required_effects": [], "remaining_holes": [], "rank": 1},
      {"expr": "Cons(?arg1, ?arg2)", "type": "List[Int]", "required_effects": [],
       "remaining_holes": ["?arg1 : Int", "?arg2 : List[Int]"], "rank": 4}
    ]
  }]
}
```

Diagnostics with a type mismatch also carry `expected_type`/`actual_type`
as structured type descriptions. Spans are UTF-8 byte offsets with 1-based
lines and columns. **Repairs** are byte-range edits guarded by
`required_digest`: applying one to a file whose SHA-256 differs is refused
(`RepairEdit::apply`), so an agent can never apply a stale edit.
Applicability is `machine-applicable` (safe to apply blindly) or
`maybe-incorrect` (a suggestion, e.g. `quot(a + b, 2)` vs
`to_float(a + b) / 2.0`).

### 8.2 `?holes`

Candidates are ranked: in-scope variables (closest binding first), then
nullary constructors, then constructors and functions by number of
remaining sub-holes. Every candidate's `required_effects` fit the hole's
`allowed_row`.

### 8.3 `ker iface`

Signatures only, with inferred types, effects, bounds and contracts:
`fn cubic(x: a) -> a where Num[a]`, `fn main() -> Unit ! {Console}`. It is
the cheapest complete description of a module for a model's context.

### 8.4 `ker query`

* A **type pattern** `(Int) -> Int`, `(List[a]) -> List[a]`: definitions
  whose type unifies with the pattern (pattern variables are flexible). A
  pattern without `!` matches any effects; with `! {…}` the effect labels
  must match exactly (`(Int) -> Int ! {}` finds only pure functions).
* An **effect query**: `! {Console}` (performs at least these),
  `exact ! {}` (exactly these, not effect-polymorphic),
  `subset ! {Console, Rand}` (performs only effects from this set).

Results are sorted by name and carry kind, signature, location and digest.

### 8.5 `ker hash`

Every definition has a **definition digest** — SHA-256 of a canonical
serialization of its body with local binders replaced by de Bruijn-style
indices, type variables renamed in order of appearance, record and row
labels sorted, and references to other definitions by name — and a
**dependency digest** that also covers the digests of everything it
transitively uses (strongly connected components are hashed as a unit, so
mutual recursion is order-independent). Consequences: renaming locals or
reformatting changes nothing; editing a callee's body leaves the caller's
definition digest unchanged but changes its dependency digest. The module
hash combines the entry module's definitions.

### 8.6 `ker fmt`

One canonical layout: idempotent (`fmt(fmt(x)) == fmt(x)`), preserves every
comment in order, never changes the semantic hash. `fmt --check` exits 1 on
unformatted input.

### 8.7 `ker audit --json`

`{schema_version, tool: "ker audit", file, program: [host effects],
definitions: [{name, signature, pure_total, effects, polymorphic,
provenance: [{effect, chain}], latent_effects, latent_polymorphic,
latent_provenance: [{effect, chain}], digest}]}`. `pure_total` is true
only when `effects` and `latent_effects` are both empty and neither the
execution row nor any returned closure's row is open/polymorphic.

---

## 9. Diagnostics catalog

Errors: `E_LEX`, `E_PARSE`, `E_DUPLICATE`, `E_UNBOUND`, `E_UNKNOWN_TYPE`,
`E_UNKNOWN_EFFECT`, `E_UNKNOWN_TRAIT`, `E_UNKNOWN_OP`, `E_UNKNOWN_METHOD`,
`E_UNKNOWN_MODULE`, `E_UNKNOWN_IMPORT`, `E_NOT_A_VALUE`, `E_NOT_A_FUNCTION`,
`E_ARITY`, `E_TYPE_ARITY`, `E_TYPE_MISMATCH`, `E_INFINITE_TYPE`,
`E_RECORD_FIELD`, `E_RECORD_DUP`, `E_INT_DIV`, `E_NOT_COMPARABLE`,
`E_NO_IMPL`, `E_MISSING_BOUND`, `E_MISSING_METHOD`, `E_COHERENCE`,
`E_UNHANDLED_EFFECT`, `E_EFFECT_MISMATCH`, `E_MISSING_OP`,
`E_DUPLICATE_CLAUSE`, `E_HANDLER_MIXED`, `E_HANDLE_DIV`,
`E_RESUME_OUTSIDE_HANDLER`, `E_RESULT_OUTSIDE_ENSURES`, `E_NONEXHAUSTIVE`,
`E_REFUTABLE_PATTERN`, `E_DIVERGENCE`, `E_IMPURE_CONTRACT`,
`E_CONTRACT_VIOLATION`, `E_CONTRACT_FAILS`, `E_NONHERMETIC_TEST`,
`E_IMPURE_CONSTANT`, `E_CYCLIC_CONSTANT` (a top-level `let` that depends
on itself), `E_CYCLIC_ALIAS`, `E_KIND_MISMATCH` (a type variable used both as a type and as an effect row),
`E_TYPE_TOO_DEEP`, `E_TYPE_TOO_LARGE` (type-node budget exceeded),
`E_TRAIT_TOO_COMPLEX` (impl `where` bounds that form a cycle, or trait
solving or dispatch selection past its depth or step budget),
`E_MAIN_SIGNATURE`, `E_MONO_LIMIT` (more than 20,000 instances per definition
or concrete type-argument budget exceeded), `E_INTERNAL_IR`, `E_UNIMPL`.
Warnings: `W_REDUNDANT_ARM`, typed holes.
Back ends add `E_NATIVE_UNSUPPORTED`, `E_CC_NOT_FOUND`, `E_CC_FAILED`,
`E_IO` and runtime trap categories (§6.4).

---

## 10. Known limitations of v0.1

* No pattern parameters (`fn add(Dual(a, da), …)`); destructure with
  `let`/`match`.
* No effect subsumption past labels (§4.2).
* No user-defined `Show`/`Eq`/`Ord` instances; these are structural.
* Integer literals are 64-bit; there is no bignum type.
