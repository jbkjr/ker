# Ker Tutorial — Day-1 Guide for Python & ML Engineers

Ker is a compiled functional programming language designed so you get **Python-like clarity, strong static guarantees, and C-level native speed** without choosing between them. Values are immutable by default, side effects appear right in function signatures, and ordinary loops and local variables work naturally without borrow-checker annotations.

> **Quick command map:** `ker run file.ker` runs a program, `ker check file.ker` checks types/effects/contracts, `ker test file.ker` runs unit tests and property tests, `ker fmt file.ker` prints canonically formatted source to stdout (`ker fmt --write file.ker` edits in place; `--check` verifies formatting), `ker audit file.ker` lists every side effect and capability a program can use, and `ker repl` starts an interactive session. Run `ker <command> --help` for options.

---

## 1. Functions, Values, and Basic Types

Primitive types: `Int` (64-bit signed, traps on overflow; also `I8`/`I16`/`I32`/`U8`/`U16`/`U32`/`U64`), `Float` (IEEE-754 64-bit; also `F32`), `Bool`, `String` (UTF-8), `Bytes`, `Unit` (`()`).

```ker
fn square(x: Float) -> Float = x * x

fn main() ! Console {
  let y = square(3.5)
  println("3.5^2 = {y:.2f}")
}
```

### Key Day-1 rules (and differences from Python)
- **Statements:** Newlines end statements (`;` is optional for multiple statements on one line). Blocks use `{ ... }`, and the final expression is the block's value. Discarding a non-`Unit` expression is a compile error — write `let _ = expr` if you genuinely want to discard a result.
- **Booleans:** `and`, `or`, `not` (with `==`, `!=`, `<`, `<=`, `>`, `>=`).
- **Division & modulo:** `/` is real (`Float`) division. Dividing `Int` by `Int` with `/` is a compile error — write `floor_div(a, b)` for Python-style floored integer division (or `quot(a, b)` for truncation toward zero), or `to_float(a) / to_float(b)`. `%` is Python-style floored modulo (`-1 % 5 == 4`).
- **Comments:** `// line comment` and `/// doc comment`. Writing `a // 2` triggers a helpful lint warning in case you meant `floor_div(a, 2)`.
- **String length & utilities:** `len(s)` returns the **$O(1)$ UTF-8 byte length** (so `len("héllo") == 6`). For Unicode characters, use `str::char_len(s)` or `for ch in str::chars(s)`. Common helpers live in `str::` (and work with dot syntax): `s.trim()`, `s.split(sep)`, `str::join(parts, sep)`, `s.starts_with(p)`, `s.ends_with(p)`, `s.contains(sub)`, `s.slice(lo, hi)`, `str::parse_int(s)` (→ `Result[Int, Error]`), `str::parse_float(s)` (→ `Result[Float, Error]`).
- **Numeric helpers:** `abs(x)`, `min(a, b)`, `max(a, b)`, `sum(xs)`, and `sort(xs)` (stable ascending sort returning a new `Array`) are available in the prelude.
- **Strings, raw strings, and interpolation:**
  - `"{name}: {loss:.4f}"` interpolates expressions with Python format specs (`.4f`, `04d`, `>10`, `.2e`, `.1%`).
  - Escape literal braces with `{{` and `}}`.
  - Use raw strings `r"\d{4}"` or `r#"say "hi""#` for regexes and literal strings (no escapes, no interpolation). A bare literal like `"{4}"` inside a normal string is a compile error (`E_INTERP_LITERAL`) so regex quantifiers never silently interpolate.

---

## 2. Structs, Records, Sum Types (`type`), and Pattern Matching

Structs and structural records use **`:`** everywhere (declarations, literals, updates, and patterns):

```ker
struct Point {
  x: Float,
  y: Float,
}

type Shape =
  | Circle { radius: Float }
  | Rect { width: Float, height: Float }

total fn area(s: Shape) -> Float {
  match s {
    Circle { radius } => 3.141592653589793 * radius * radius,
    Rect { width, height } => width * height,
  }
}
```

- **Tuples & pattern bindings:** Tuples support both destructuring (`let (a, b) = pair`) and positional access (`pair.0`, `pair.1`). Inside `match`, use `pat as name` to bind the matched value while also destructuring it (e.g., `Some(x) as opt => ...`).
- **Construction & update:** `Point { x: 1.0, y: 2.0 }`, shorthand `Point { x, y }`, immutable copy-with-update `Point { ..p, x: 5.0 }` (or `{ ..r, x: 5.0 }` for anonymous records `{ x: 1.0, y: 2.0 }`).
- **Methods:** Any function in `Point`'s module taking `Point` first can be called with dot syntax: `p.norm()`.
- **Encapsulation (`opaque`):** `pub opaque struct Secret { ... }` hides fields outside its module and does **not** auto-derive `Eq`/`Ord`/`Show`. The owning module opts in via `derive(Eq, Show)` or an explicit `impl`.

---

## 3. Local `var`, Loops, and Value Semantics

Everything in Ker has **value semantics** (no surprise aliasing bugs), yet updating local state in loops looks familiar:

```ker
total fn sum_squares(n: Int) -> Int {
  var total = 0
  for i in range(0, n) {
    total += i * i
  }
  total
}
```

- `var x = init` declares a block-local mutable binding; `=`, `+=`, `-=`, `*=`, `/=` work as expected.
- Nested field and index updates work directly on `var` bindings: `cfg.port = 8080`, `grid[i][j] = v`, `particles[i].pos.x += dx`. Under the hood, Ker updates uniquely-owned values **in place** (zero copy via Perceus FBIP) and copies only when another variable still holds a snapshot!
- **Snapshot semantics for `for` loops:** `for x in xs { xs = xs.push(x) }` iterates over the snapshot of `xs` taken when the loop began.
- **Closures vs `with`:** Lambdas (`fn(x) { ... }`) capture a read-only snapshot of outer `var`s. Inside `with` continuations (Section 5), mutating an outer `var` and using `return`/`break`/`continue` work naturally.

---

## 4. Collections: `Array`, `Dict`, and `SortedDict`

Square brackets `[...]` are for collections (arrays and dicts); curly braces `{...}` are for blocks, structs, and records:

| Collection | Literal | Ordering | Notes |
|---|---|---|---|
| `Array[a]` | `[1, 2, 3]` | Index `0..len-1` | Contiguous COW buffer; negative index is an error (`xs.last()`) |
| `Dict[k, v]` | `["a": 1, "b": 2]`, empty `[:]` | **Insertion order** (like Python 3.7+) | Deterministic iteration, HashDoS-resistant, `Eq` is order-independent |
| `SortedDict[k, v]` | typed `["a": 1]` or `sorted_dict::empty()` | **Sorted key order** | `range(lo, hi)` (half-open `[lo, hi)` → `Array[(k, v)]`), `min_entry()`, `max_entry()`, canonical `Eq`/`Ord`/`Show`, usable as map key |

```ker
fn demo_dicts() -> Dict[String, Int] {
  let scores = ["alice": 95, "bob": 88]
  var counts: Dict[String, Int] = [:]
  for (name, score) in scores {
    counts[name] = score + 1
  }
  counts
}
```

- **Iterating dicts (`for (k, v) in d`):** Unlike Python's keys-only `for k in d`, iterating a `Dict` or `SortedDict` yields `(key, value)` pairs directly: `for (k, v) in d { ... }`. You can also call `d.keys()`, `d.values()`, and `d.entries()` (on both `Dict` and `SortedDict`).
- **Sorted range queries:** `sorted_dict::range(sd, lo, hi)` (or `sd.range(lo, hi)`) is **half-open `[lo, hi)`** — it includes keys `k >= lo` and excludes `k >= hi` — and returns `Array[(k, v)]` in sorted key order.
- **Float keys (`-0.0` and `NaN`):** `==` and `<` on `Float` obey IEEE-754 (`NaN != NaN`), while `Ord[Float]::cmp` (used by `Dict`, `SortedDict`, and `sort`) uses NumPy total order (`-0.0` equivalent to `+0.0`, all `NaN`s equal and sorted last, preserving the first-inserted key representative).
- **Sets:** `Set[k]` (insertion-ordered) and `SortedSet[k]` (sorted).

---

## 5. Effects, `with`, Capabilities, and Errors (`Throw` + `?`)

Side effects appear after `!` in a function's signature. Single effects don't need braces:

```ker
fn greet(name: String) ! Stdout {
  println("hi {name}")
}
```

If a function has no `! ...` clause, it is **pure** — guaranteed to perform no I/O, throw no unhandled errors, and access no ambient state.

### Typed errors with `Throw`, `?`, and `attempt`
- `?` turns `Result[a, e]` into `a ! Throw[e]`.
- When a function declares `Throw[Error]`, any `Throw[t]` inside its body where `ToError[t]` is implemented converts automatically at the function boundary.
- `with attempt()` is the exact inverse of `?`: it converts `Throw[e]` back into `Result[a, e]`.
- **`Error` and `IoError`:** Both `Error` and `IoError` are `opaque` standard types; inspect them with `err.message()`, `io_err.kind()` (`IoErrorKind`), and `io_err.path()` (`Option[String]`). Direct I/O operations (`read_file`, `write_file`, `dir.read_at`, `dir.list_at`) return `Result[_, IoError]` and compose cleanly with `?`. Scoped capability openers like `with dir <- fs::open_read_dir(path)` return the body's value and raise `Throw[IoError]` if opening fails (wrap with `with attempt()` to catch open errors as `Result`).
- **Hermetic tests:** `test` and `prop` blocks disallow direct host filesystem/I/O effects (`E_NONHERMETIC_TEST`); test I/O logic through mock handlers or verify real filesystem paths with `ker run`.
- **Unhandled `Throw`:** Unhandled `Throw` in `main` prints a clean error message and exits with code **`1`** (fatal traps like out-of-bounds or overflow exit with **`3`**).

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
```

### Handling effects & scoped capabilities
Handlers rhyme with `match`, and `with` flattens nested callbacks cleanly:

```ker
effect Meter {
  tail tick() -> Unit
}

total fn counted(body: () -> a ! {Meter | e}) -> (a, Int) ! e {
  handle body() state n = 0 {
    return(x) => (x, n),
    tick() => {
      n += 1
      resume()
    },
  }
}

fn run_demo() -> (Int, Int) {
  with counted()
  tick()
  tick()
  42
}
```

- **`finally => cleanup()` & `where OneShot[e]`:** A `finally` clause runs deterministically on normal return, abort/`Throw`, or cancellation, with the handler's `state` variable directly in scope. When adding `finally` to a handler polymorphic over an outer effect row `e`, add `where OneShot[e]` (for example `fn with_resource(body: () -> a ! {MyEff | e}) -> a ! e where OneShot[e]`) so the compiler knows outer effects cannot resume the block multiple times and duplicate cleanup.
- **Scoped capabilities (`cap effect`):** `with dir <- fs::open_read_dir("./data")` mints a confined handle (`dir.read_at(path)`, `dir.list_at(".")`, returning `Result[_, IoError]` on fallible I/O ops) enforced by the OS kernel (`openat2` / dirfd traversal) so code holding `dir` can never escape `./data` via `..` or symlinks.

---

## 6. Contracts, Totality, and Testing

- **`requires` / `ensures` / `invariant`:** Non-recursive $O(1)$ pure predicates verified statically where possible and checked at runtime otherwise (`result` is bound automatically inside `ensures`, and remains an ordinary variable name everywhere else!).
- **`spec requires` / `spec ensures` / `spec invariant`:** Arbitrary (even recursive) specifications checked in `ker test`, `ker prop`, and debug builds, erased in `--release`.
- **`total fn`:** Guarantees termination (structural recursion or `decreases` measure) and forbids hidden divergence. Performance assertions use `@fbip`, `@tco`, and `@kernel`.
- **First-class `test` and `prop`:** `test` blocks use `assert` statements; **`prop` bodies return `Bool` directly** (do not use `assert` inside `prop`, because the runner shrinks failing inputs by testing when the `Bool` expression returns `false`):

```ker
total fn abs_val(x: Int) -> Int
  ensures result >= 0
{
  if x < 0 { 0 - x } else { x }
}

test "abs_val basic" {
  assert abs_val(-5) == 5
  assert abs_val(0) == 0
}

prop "abs_val is non-negative and even" (x: Int) {
  x <= -1000000 or (abs_val(x) >= 0 and abs_val(0 - x) == abs_val(x))
}
```
