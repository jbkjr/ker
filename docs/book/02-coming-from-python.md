# Coming from Python

Ker's everyday syntax was designed so that Python programmers can read it on day one: `for` and `while`, local variables you can reassign, `"{x}"` string interpolation, insertion-ordered dictionaries, `%` that rounds the way Python's does, and no type annotations on local code. What changes is underneath: types are checked before the program runs, values never alias, and a function's side effects are part of its type. This chapter goes through both halves, with each Ker program next to the Python you would have written.

Every `ker` block is a complete program, checked in CI on both of Ker's backends.

---

## 1. What carries over

```python
def word_lengths(text):
    out = {}
    for w in text.split(" "):
        out[w] = len(w)
    return out

lengths = word_lengths("nothing is ambient")
for word, n in lengths.items():
    print(f"{word:>8}: {n}")
print(-7 % 3, -7 // 2, 7 / 2)
```

```ker
fn word_lengths(text: String) -> Dict[String, Int] {
  var out: Dict[String, Int] = [:]
  for w in str::split(text, " ") {
    out[w] = str::len(w)
  }
  out
}

fn main() ! Console {
  let lengths = word_lengths("nothing is ambient")
  for (word, n) in lengths {
    println("{word:>8}: {n}")
  }
  let longest = lengths["ambient"]
  println("{-7 % 3} {floor_div(-7, 2)} {7.0 / 2.0} {to_float(7) / 2.0}")
  println(show(longest > 3 and not (longest == 9)))
  println(show(lengths.get("missing")))
  println(show(lengths.get_or("missing", 0)))
}
```

Output:

```text
 nothing: 7
      is: 2
 ambient: 7
2 -4 3.5 3.5
true
None
0
```

| Python | Ker | Notes |
|---|---|---|
| `x = 1`, then `x = 2` | `var x = 1; x = 2` | Use a newline or `;` between statements. Use `let` for names that never change. |
| `f"{x:.2f}"` | `"{x:.2f}"` | Ordinary string literals interpolate (raw strings `r"..."` do not); write `{{` and `}}` for literal braces. Format specs follow Python's (`.4f`, `>8`, `04d`, `.1%`). |
| `{}` / `{"a": 1}` | `[:]` / `["a": 1]` | Insertion-ordered, like Python 3.7+. Braces enclose blocks and records such as `{ x: 1 }`. |
| `for k, v in d.items()` | `for (k, v) in d` | Iterating a `Dict` yields pairs. |
| `d.get(k)` / `d.get(k, 0)` | `d.get(k)` / `d.get_or(k, 0)` | `get` returns `Option`: `Some(v)` or `None`. `d[k]` on a missing key is a run-time error in a plain `fn`. |
| `-7 % 3 == 2`, `-7 // 2 == -4` | `-7 % 3 == 2`, `floor_div(-7, 2) == -4` | Same rounding as Python. `//` starts a comment in Ker. |
| `and`, `or`, `not` | `and`, `or`, `not` | |
| `def f(x, scale=1)`, `f(x, scale=2)` | `fn f(x: Int, scale: Int = 1)`, `f(x, scale: 2)` | Named and default arguments. |
| `len(s)` | `len(s)` | For a `String` this is the number of UTF-8 **bytes**; `str::char_len(s)` counts Unicode code points. |

---

## 2. What changes

### Types are checked before anything runs

Ker infers types inside function bodies, so local code needs no annotations. Function signatures are written out (required on `pub` functions, the ones other modules can call), and the whole program is checked when you run `ker check`, `ker run` or `ker test`. A typo in a rarely used branch is a compile error, not a crash next month.

`Int` and `Float` never mix silently. `/` is always real division and is not defined on `Int`; asking what `7 / 2` should be is a compile error with suggested fixes:

```ker,compile_fail
fn half(n: Int) -> Int {
  n / 2
}
```

```text
-- INT DIV ----------------------------- half.ker:2:3

`/` is real division, which isn't defined for Int (what should 7 / 2 be?).

hint: Use `floor_div(a, b)` for whole-number division (rounding down; `a % b` for the remainder; `int::quot`/`int::rem` truncate toward zero), or `to_float(a) / to_float(b)` for a Float result.
```

### Integers are 64-bit and checked

Python integers grow without limit. Ker's `Int` is a 64-bit integer, and overflow stops the program with an error (a *trap*, exit code 3) instead of wrapping around to a wrong answer. For arbitrary precision, use `std::bigint`.

### Values never alias

In Python, assignment shares an object, so changing it through one name changes it for all of them. In Ker, every value is immutable, and an update changes only the variable you wrote:

```python
a = [1, 2]
b = a
b.append(3)
print(a, b)   # [1, 2, 3] [1, 2, 3]
```

```ker
fn main() ! Console {
  let a = [1, 2]
  var b = a
  b = b.push(3)
  println("a = {a}, b = {b}")
  let big = 4611686018427387904
  match isolate::run(fn() { big * 2 }) {
    Ok(v) => println("{v}"),
    Err(t) => println("trapped: {t.category}"),
  }
}
```

This prints `a = [1, 2], b = [1, 2, 3]` and `trapped: arithmetic` (the second half shows integer overflow being caught at an isolate boundary, section 4 of the [cookbook](01-cookbook.md#recipe-4-multi-core-work-contained-failures-shared-state)).

This does not make updates slow. When nothing else holds the old value, the native compiler updates it in place; it copies only when a second name still needs the old version. See [How to Think in Ker, section 4](00-how-to-think-in-ker.md#4-values-without-aliasing-mutation-without-copies). The classic Python traps (a mutable default argument shared between calls, a list modified while another function holds it, a dictionary changed during iteration) cannot happen.

### Side effects are in the signature

A Python function can print, read files, call `time.time()` or mutate a global without saying so. A Ker function can do none of these unless its signature lists the effect after `!`. `fn f(x: Int) -> Int` is pure: same input, same output, no I/O. `fn main() ! Console` may use the console and nothing else.

### Tests use handlers, not mocks

Because effects are declared, a test replaces them by handling them, not by patching a module at run time:

```python
import time
from unittest import mock

def seconds_left(deadline_ms):
    return (deadline_ms - int(time.time() * 1000)) // 1000

with mock.patch("time.time", return_value=1.0):
    assert seconds_left(61000) == 60
```

```ker
/// Whole seconds left before `deadline_ms`, by the clock.
fn seconds_left(deadline_ms: Int) -> Int ! Clock {
  floor_div(deadline_ms - now_ms(), 1000)
}

/// Answer every clock question with the same instant.
fn frozen_clock(at_ms: Int, body: () -> a ! {Clock | e}) -> a ! e {
  handle body() {
    now_ms() => resume(at_ms),
  }
}

test "seconds_left with a frozen clock" {
  assert frozen_clock(1000, fn() { seconds_left(61000) }) == 60
}
```

The patch in Python depends on the name `time.time` being looked up at call time; rename an import and the test silently stops mocking. In Ker, the type of `seconds_left` says it asks the clock, and a test that forgets to answer is rejected at compile time: tests may not reach the real clock, file system or random number generator.

### Errors are typed

Python's `raise`/`try` is replaced by two mechanisms. Errors you expect (a missing file, a malformed number) are values of a declared type: a function that may raise them declares `Throw[E]`, `expr?` raises the error inside a `Result`, and `attempt(...)` turns it back into a `Result`. Bugs (an index out of range, a failed assertion, overflow) are traps that stop the program; there is no `except Exception`. The cookbook's [first recipe](01-cookbook.md#recipe-1-a-command-line-tool-over-json-and-csv) shows a whole tool written this way.

---

## 3. Shapes instead of shape bugs

NumPy checks array shapes when the code runs, so a mismatched shape is found by the first run that reaches it. A Ker tensor's shape is part of its type, so the mismatch is found before anything runs:

```python
a = np.zeros(3)
b = np.zeros(4)
a + b        # ValueError at run time: operands could not be broadcast
```

```ker,compile_fail
fn main() ! Console {
  let a: Tensor[Float, Fin[3]] = tensor::zeros()
  let b: Tensor[Float, Fin[4]] = tensor::zeros()
  println(show(a + b))
}
```

```text
-- TYPE MISMATCH ---------------------- shapes.ker:4:20

I expected this to be `Tensor[Float, Fin[3]]`, but it is `Tensor[Float, Fin[4]]`.
```

When a size is known only at run time (it came from a file, say), `with x <- tensor::sized(xs)` gives the tensor a fresh index set of its own. Two tensors opened that way have different index sets even if their lengths happen to match, so indexing one with the other's indices is a compile error:

```ker,compile_fail
fn mix(xs: Array[Float], ys: Array[Float]) -> Float {
  with x <- tensor::sized(xs)
  with y <- tensor::sized(ys)
  sum(for i => x[i] * y[i])
}
```

Ker does not replace NumPy, PyTorch or JAX. It runs tensor code on the CPU, and compiled `@kernel` functions on a GPU through `std::device`; the bridge between Ker and those libraries is [DLPack](https://dmlc.github.io/dlpack/latest/): a Ker library built with `ker build --shared --emit-python` takes and returns tensors that NumPy, PyTorch and JAX can read without copying, and it copies whatever comes in, so changing a NumPy array afterwards cannot change a Ker value. The [cookbook's fifth recipe](01-cookbook.md#recipe-5-tensors-gradients-and-the-python-bridge) walks through it end to end.

---

## 4. What Python still does better

- **Ecosystem.** Ker has a standard library (JSON, CSV, regular expressions, big integers, time, processes, TCP, command-line parsing) and a package manager, but no hosted package registry: dependencies come from local paths, local mirrors or vendored git checkouts. There is nothing like PyPI.
- **Exploration.** `ker repl` keeps declarations across inputs and `ker run` starts instantly on the evaluator, but there is no notebook integration, and `ker run` checks the whole program before running any of it.
- **Dynamic tricks.** There is no `eval`, no monkey-patching, no `getattr` by string and no metaclasses. That is deliberate: each would make a function's behaviour depend on something outside its signature.
- **GPUs.** PyTorch and JAX bring years of hand-tuned GPU kernels, multi-GPU training and a wide choice of hardware. Since 1.1, Ker runs `@kernel` functions and their gradients on a GPU through `std::device` (Apple Silicon Metal, or an OpenXLA PJRT provider, each a SHA-256-pinned plug-in; see [reference chapter 6](../reference/06-hardware-acceleration.md)), but it has no tuned kernel library and no multi-device training, and a Ker program cannot hand a GPU tensor to PyTorch or JAX: its DLPack bridge carries host tensors.

---

## Quick reference

| Python | Ker |
|---|---|
| `print(x)` | `println("{x}")` or `println(show(x))` in a function with `! Console` |
| `def f(x): ...` | `fn f(x: Int) -> Int { ... }` |
| `lambda x: x + 1` | `fn(x) { x + 1 }` |
| `[f(x) for x in xs]` | `xs.map(f)` or `map(xs, f)` |
| `[x for x in xs if p(x)]` | `xs.filter(p)` |
| `xs.append(v)` | `xs = xs.push(v)` |
| `xs[i] = v` | `xs[i] = v` (on a `var`) |
| `class Point: ...` | `struct Point { x: Float, y: Float }` |
| `Point(x=1.0, y=2.0)` | `Point { x: 1.0, y: 2.0 }` |
| `dataclasses.replace(p, x=5.0)` | `Point { ..p, x: 5.0 }` |
| `None` / `Optional[int]` | `None` / `Option[Int]` |
| `raise ValueError(...)` | `throw(...)` in a function with `! Throw[E]` |
| `try: ... except E: ...` | `attempt(fn() { ... })`, then `match` on `Ok` / `Err` |
| `assert cond` | `assert cond` |
| `pytest` / `hypothesis` | `test "name" { ... }` / `test "name" (x: Int) { ... }` |
| `mock.patch` | a handler |
| `with open(path) as f:` | `with dir <- fs::open_read_dir(root)` for confined access, or `fs::read_text(path)` |
| `threading` / `multiprocessing` | `par_map`, `isolate::run`, `task::group` |
