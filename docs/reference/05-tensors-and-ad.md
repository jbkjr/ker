# Ker Reference, Chapter 5: Tensors and Automatic Differentiation (v0.8)

This chapter covers what v0.8 adds: typed index sets, `Tensor` as a pure value, comprehensions and reductions, matrix multiplication, compile-time automatic differentiation, `@exact` and `@kernel` functions, StableHLO export with `ker build --emit-stablehlo`, and the `[numerical]` backend of a package.

Every fenced `ker` block in this chapter is a complete program. CI checks each one, requires canonical formatting, and runs its `main` on the reference evaluator and as a native binary, requiring the same output from both. `ker doc --test docs/reference/05-tensors-and-ad.md` runs the same blocks as doctests.

---

## 1. Index sets

A tensor's shape is a type. Each axis is an *index set*: a type whose values are the positions along that axis. The trait `Ix` marks index sets, and it is sealed. The compiler provides every instance, and writing `impl Ix[...]` by hand is `E_SEALED_TRAIT`. There are four kinds of index set:

* `Fin[n]` for a literal `n`: the positions `0` to `n - 1`. `Fin[0]` is empty. An integer appears in a type only as the size of a `Fin` (`E_INDEX_SET_LITERAL` elsewhere), and sizes are never computed: there is no type-level arithmetic.
* A fieldless enum that writes `derive(Ix)`. Its constructors are its positions, in declaration order.
* A flat tuple of index sets, `(Fin[2], Fin[3])`, ordered row-major (the last axis varies fastest). A tuple shape is a matrix; a three-element tuple is a rank-3 tensor. A tuple nested inside a shape, `((Fin[2], Fin[3]), Fin[4])`, is not an axis (`E_NESTED_INDEX_SET`): flatten it to `(Fin[2], Fin[3], Fin[4])`.
* A runtime index set, opened by `with x <- tensor::sized(xs)` (section 2.4). Its size is known only when the program runs.

`ix::ordinal(i)` is the position of index `i` as an `Int`. `ix::from_int(n)` goes the other way and returns `None` when `n` is out of range.

```ker
type Channel = Red | Green | Blue derive(Ix)

fn main() ! Console {
  println(show(ix::ordinal(Blue)))
  let k: Option[Channel] = ix::from_int(1)
  println(show(k))
  let none: Option[Fin[3]] = ix::from_int(7)
  println(show(none))
}
```

## 2. Tensors

`Tensor[T, S]` is an immutable value: a dense array of elements of type `T` over the shape `S`. The element type is one of seven dtypes:

| Element type | dtype | Notes |
| --- | --- | --- |
| `Float` | f64 | |
| `F32` | f32 | |
| `BF16` | bf16 | stored as bf16, computed in f64 and rounded to nearest even |
| `F16` | f16 | as `BF16` |
| `Int` | i64 | |
| `I32` | i32 | |
| `Bool` | bool | |

Tensors follow Law Zero like every other value. `==` and `<` compare them structurally (the shape, then the elements in row-major order), `show` prints them, and they are `Send` and `Data`, so they cross isolates and threads, and live in `Dict`s and sets. Changing a tensor makes a new one. The native backend reuses the old storage in place when nothing else refers to it.

### 2.1 Building and reading

`tensor::zeros()`, `tensor::ones()` and `tensor::full(x)` take their dtype and shape from the expected type. `tensor::from_array(xs)` takes the elements in row-major order and traps unless there are exactly as many as the shape holds; an array literal whose shape nothing else decides makes a vector of its length (`tensor::from_array([1.0, 2.0])` is a `Tensor[Float, Fin[2]]`). `tensor::to_array(t)` and `tensor::shape(t)` read a tensor back. `tensor::from_bytes(b)` and `tensor::to_bytes(t)` decode and encode row-major little-endian wire bytes directly for all seven dtypes (preserving `-0.0` and NaN payloads, validating `Bool` bytes are `0`/`1`, and trapping with `E_TENSOR_SHAPE` on byte-length mismatches).

`t[i]` reads one element. The index is a value of the axis's index set, so the read cannot go out of range: it is total, and needs no proof obligation even inside a `total fn`. A matrix takes one index per axis, `m[i, j]`. A literal position must fit the axis when the program is checked.

```ker
total fn trace(m: Tensor[Float, (Fin[3], Fin[3])]) -> Float {
  m[0, 0] + m[1, 1] + m[2, 2]
}

fn main() ! Console {
  let m: Tensor[Float, (Fin[3], Fin[3])] = tensor::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
  println(show(m))
  println(show(trace(m)))
  println(show(tensor::shape(m)))
  let ones: Tensor[Int, (Fin[2], Fin[2])] = tensor::ones()
  println(show(tensor::to_array(ones)))
  let half: Tensor[Float, Fin[2]] = tensor::full(0.5)
  println(show(half))
  println(show(m == m))
}
```

### 2.2 Shapes are checked

Operations whose shapes must agree say so in their types. Adding a `Tensor[Float, Fin[3]]` to a `Tensor[Float, Fin[4]]` is `E_TYPE_MISMATCH` when the program is checked, not a trap when it runs:

```text
let a: Tensor[Float, Fin[3]] = tensor::zeros()
let b: Tensor[Float, Fin[4]] = tensor::zeros()
a + b    // E_TYPE_MISMATCH: `Fin[3]` is not `Fin[4]`
```

When the checker cannot tell a tensor's shape (an unannotated `slice`, `permute` or `concatenate`), the same rule applies when the program runs: the operators, `tensor::lt`, `tensor::gt` and `tensor::select` take tensors of one shape, never stretch one to fit another, and trap with `E_TENSOR_SHAPE` when the shapes differ. Only `tensor::broadcast` stretches a tensor to a larger shape; `tensor::scale(k, t)` takes `k` as a scalar, not as a tensor to stretch. A function that `ad::grad` or another `ad::` operation differentiates is run on shapes alone when its derivative is built, so there `E_TENSOR_SHAPE` is an error of `ker check`, as of `ker run`, at the `ad::` call. A kernel is a `total fn`, where such a result is `E_TOTAL_OBLIGATION` until its type is written, so a kernel's shapes are always checked before it runs.

```text
let x: Tensor[Float, Fin[4]] = tensor::ones()
let f = fn(start: Int, n: Int) { tensor::slice(x, [start], [n]) }
f(0, 3) + f(1, 3)    // adds two tensors of 3 elements
f(0, 3) + f(3, 1)    // traps: E_TENSOR_SHAPE
```

`tensor::reshape` (same number of elements), `tensor::broadcast` (NumPy's right-aligned rule), `tensor::transpose`, `tensor::permute(t, axes)` (arbitrary rank-N axis permutation), and `tensor::slice(t, starts, lens)` (rank-N strided sub-tensor) change a shape; `permute` and `slice` differentiate through `ad::grad` and lower to `@kernel` StableHLO. `tensor::concatenate` joins two tensors along the first axis.

`ker check` rejects a statically impossible slice with `E_TYPE_MISMATCH`, even outside a `total fn`. Each axis needs a nonnegative start and length, their sum must fit the input, and the length must match the result dimension. Literal entries and simple immutable bindings can establish a contradiction even if other entries are dynamic. A zero-length slice at the end is valid. Unknown sizes are checked at specialization or runtime. A total function still needs a proof.

### 2.3 Operations

The arithmetic operators work elementwise on tensors of the same shape and dtype, as do `tensor::neg`, `abs`, `exp`, `log`, `sqrt`, `tanh` and `relu`. `tensor::scale(k, t)` multiplies every element by a scalar. `tensor::lt` and `tensor::gt` compare elementwise into a `Bool` tensor, and `tensor::select(c, a, b)` takes `a` where `c` holds and `b` elsewhere. The side not selected never reaches the result, so `select` keeps a `NaN` or infinity out of the other branch. `tensor::softmax` and `tensor::layernorm(x, gamma, beta, eps)` work over the last axis. `tensor::gather(table, ids)` picks rows by index (an embedding lookup) and traps on an out-of-range id; `tensor::scatter_add` adds rows back.

`tensor::exp`, `log`, `sqrt`, `tanh`, `softmax`, `layernorm`, `row_max_detached` and `mean_opt` require Float, F32, F16 or BF16 elements. A helper may leave that type generic. The checker follows the constraint through function values and wrappers and reports `E_TENSOR_DTYPE` at an incompatible use. Lowering checks the concrete implementation again. `mean_opt` uses the strict sum and returns `None` for an empty tensor.

`tensor::row_max_detached(x)` fills each row of a floating-point matrix with its maximum. It preserves shape, including empty dimensions. NaN propagates and +0 wins a tie with −0. Its JVP and VJP are zero even at ties. Use it to shift logits before exponentiation.

For F16 and BF16, layer normalization uses F32 internally, including centering, population variance, the affine transformation and the forward and reverse derivative calculations. Inputs and epsilon retain their declared precision. Results and each input gradient round back to that precision. Extreme BF16 rows use a power-of-two scale with correspondingly adjusted epsilon to keep the variance in range. Large constant rows shift to zero so epsilon survives. These kernels run on devices without f64. Intermediate arithmetic and final conversion can still overflow, and small gradients can round to zero. Float and F32 keep their existing arithmetic. Layer normalization follows IEEE arithmetic for nonfinite inputs and invalid denominators. For instance, a constant row with zero epsilon produces NaNs.

```ker
fn main() ! Console {
  let x: Tensor[Float, (Fin[2], Fin[3])] = tensor::from_array([1.0, -2.0, 3.0, -4.0, 5.0, -6.0])
  let bias: Tensor[Float, Fin[3]] = tensor::from_array([0.5, 0.5, 0.5])
  let b: Tensor[Float, (Fin[2], Fin[3])] = tensor::broadcast(bias)
  println(show(tensor::relu(x + b)))
  let zero: Tensor[Float, (Fin[2], Fin[3])] = tensor::zeros()
  println(show(tensor::select(tensor::gt(x, zero), x, zero)))
  println(show(tensor::softmax(tensor::scale(0.1, x))))
  let table: Tensor[Float, (Fin[4], Fin[2])] = tensor::from_array([0.0, 0.1, 1.0, 1.1, 2.0, 2.1, 3.0, 3.1])
  let ids: Tensor[Int, Fin[3]] = tensor::from_array([3, 0, 3])
  println(show(tensor::gather(table, ids)))
  let t: Tensor[Float, (Fin[3], Fin[2])] = tensor::transpose(x)
  println(show(t))
}
```

### 2.4 Sizes known at run time

When a size comes from data, `with x <- tensor::sized(xs)` turns an array into a rank-1 tensor over a fresh index set, valid for the rest of the block. `tensor::refine_shape(xs, (r, c))` makes a matrix (and traps unless `r * c` is the array's length), and `tensor::window(t, start, len)` views part of a rank-1 tensor (trapping when it does not fit). Each fresh index set is a distinct type, and it cannot escape its block: a function that tried to return `x` would expose a type with no name outside it. Two tensors opened separately never share an index set, so their elements cannot be mixed up by index. For the same reason `tensor::sized`, `refine_shape` and `window` must be called directly: storing, passing or calling one indirectly is `E_TENSOR_SET_VALUE`.

Inside a `total fn`, every tensor builtin that can trap is a proof obligation (`E_TOTAL_OBLIGATION`), like an array index. The checker proves `tensor::from_array(xs)` when `xs` has a known length equal to the shape's size, and `tensor::window(t, start, len)` when it can prove `0 <= start`, `0 <= len` and `start + len <= dim`. For a runtime-sized `t`, `dim` is `tensor::len(t)`, and the facts can come from a `requires` (`len(xs) >= 2` when `t` was opened by `tensor::sized(xs)`) or from an enclosing `if start + len <= tensor::len(t)`. `tensor::reshape`, `broadcast`, `concatenate`, `layernorm` and `conv2d` are proved when the checker can match their shapes: static sizes that agree, or the same index set on both sides. Runtime sizes that merely happen to agree are not enough; outside a `total fn` such a call checks the sizes when it runs and traps with `E_TENSOR_SHAPE` when they disagree. `tensor::refine_shape`, `gather`, `scatter_add`, integer `tensor::div` and `tensor::cast_i64` from a float tensor need literal arguments it can check. A `@kernel` may `gather` and `scatter_add` with any indices, because its exported module reports their validity (section 5). So may a `total fn` reached only from kernels, such as a helper a kernel calls or the target of an `ad::grad` inside one; a function also called from outside a kernel must discharge the obligation itself.

```ker
fn main() ! Console {
  let readings = [2.0, 4.0, 6.0, 8.0]
  with x <- tensor::sized(readings)
  let doubled = [i => x[i] * 2.0]
  println(show(tensor::to_array(doubled)))
  println(show(sum(for i => x[i])))
  with m <- tensor::refine_shape([1, 2, 3, 4, 5, 6], (2, 3))
  println(show(m))
  with w <- tensor::window(x, 1, 2)
  println(show(w))
}
```

## 3. Comprehensions and reductions

`[i => e]` builds a tensor by evaluating `e` once for each index `i` of the result's index set. `[i, j => e]` and `[i, j, k => e]` build rank-2 and rank-3 tensors, visiting indices in row-major order. The index set comes from the expected type, or from the tensors `e` reads with `i`. A comprehension binds one index per axis: a binder over a whole tuple shape (`[p => m[p]]` on a matrix), or an index whose set nothing determines, is `E_COMPREHENSION_SHAPE`. Annotate the result or index a tensor with the binder.

`sum(for i => e)` adds `e` over every index, strictly from left to right in row-major order, starting from `-0.0` when non-empty (and `+0.0` when empty). The result is bit-reproducible on every backend and does not depend on the size of the machine. Starting a non-empty sum from `-0.0` preserves `-0.0` when every element is `-0.0`, while adding it changes nothing else (`-0.0 + x` is `x` for every `x`, including `0.0`). No intermediate tensor is built.

`reduce_sum(for i => e)` and `tensor::reduce_sum(t)` are the fast sums. They may reassociate the additions (pairwise on the CPU, a tree on an accelerator), so their low bits can differ from the strict sum. `tensor::sum_strict(t)` is the strict sum of a whole tensor.

`a @ b` is `tensor::matmul(a, b)`. It binds like `*`. Matrix multiplication, `tensor::bmm`, `tensor::dot` and `tensor::conv2d` are fast contractions: they also may reassociate. On the CPU (the evaluator, the native backend and the `"reference"` device), float contractions, `reduce_sum`, the sums inside `softmax` and `layernorm`, and each destination of `scatter_add` accumulate in `f64` and round to the result dtype once.

On these CPU paths, a nonempty fast sum of all `-0.0` values, including the reverse of a broadcast, preserves `-0.0`. An empty sum returns `+0.0`. Equality identifies the two zeros, while rendering and tensor bytes can distinguish them. This sign guarantee does not extend to third-party fast reductions.

```ker
total fn dot(a: Tensor[Float, Fin[3]], b: Tensor[Float, Fin[3]]) -> Float {
  sum(for l => a[l] * b[l])
}

fn main() ! Console {
  let a: Tensor[Float, (Fin[2], Fin[3])] = tensor::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
  let twice: Tensor[Float, (Fin[2], Fin[3])] = [i, j => a[i, j] * 2.0]
  println(show(twice))
  let v: Tensor[Float, Fin[3]] = tensor::from_array([1.0, 0.0, -1.0])
  println(show(dot(v, v)))
  println(show(a @ tensor::transpose(a)))
  println(show(reduce_sum(for i, j => a[i, j])))
  let negz: Tensor[Float, Fin[2]] = tensor::from_array([-0.0, -0.0])
  println(show(float::same_bits(sum(for i => negz[i]), -0.0)))
  let none: Tensor[Float, Fin[0]] = tensor::zeros()
  println(show(float::same_bits(tensor::sum_strict(none), 0.0)))
}
```

`float::same_bits(a, b)` compares the bits of two floats. It tells `-0.0` from `0.0`, which `==` treats as equal.

### 3.1 `@exact`

A function marked `@exact` promises a bit-reproducible result. No fast contraction may run inside it or in any function it runs: `@`, `tensor::matmul`, `bmm`, `dot`, `conv2d`, `reduce_sum` and `reduce_sum(for ...)` are `E_EXACT_FAST_OP` there, with the call named. Write the contraction as a strict `sum(for ...)` instead. The compiler checks the function's own parameter defaults. For a generic default, checks that need a concrete type (such as checking a derivative) run when a call omits the argument and instantiates the default. A call to another function counts only the defaults it uses. Defaults count as code the function runs, and so does a derivative it takes: one whose graph needs a fast contraction (that of `softmax`, say) is `E_EXACT_FAST_OP`. Foreign code (`E_EXACT_FOREIGN`, an explicit `ffi::close` included, since it runs the handle's C drop function) and device code (`E_EXACT_DEVICE`) are refused the same way.

A call through a function value runs whatever function the value holds. A function value the `@exact` function makes itself, or that code it runs makes (a lambda, a named function, a local `fn`, the result of `adder(3)`), is code it runs and is checked like the rest: `adder(3)(x)`, `xs.map(adder(3))`, `let f = if c { g } else { h }; f(x)` and `apply(fn(y) { y + 1.0 }, x)` are fine. A function value that comes in from outside could be anything: one in its parameters (directly, or inside a struct, an enum, an array or a tuple), one an `@exact` local `fn` captures, or one read out of a `Shared` cell. A call that may run such a function is `E_EXACT_INDIRECT_CALL`, wherever it is: in the function's own code, or in a function it runs, `map` included. The checker follows a function value back to where it came from: through `let`, `if`, `match` and `var`, into the closures that capture it, into the parameters of a function that is only ever called directly and only with such values (`apply`, `map`), and out of what such a function returns (`adder(3)`). A value that can only be a function made in code the `@exact` function runs is checked like the rest. Where the trail ends anywhere else (a value read out of a struct, an enum, an array, a tuple, a `Shared` cell or a global, or the result of a call through a function value), the checker tells them apart by type: a call through it is refused when the function's parameters, or a `Shared` cell it reads, can hold a function of that type, even if the value is in fact one of its own. Holding such a function or returning it uncalled is fine. Pass the function only the data it needs, or call a named function.

A trait method dispatched at a type parameter of the `@exact` function (in its own code, its parameter defaults or a local `fn`) runs an impl its caller chooses, so it is `E_EXACT_INDIRECT_CALL` too, whether the function wrote the bound or kept it unannotated (`fn f(y, x) { y.tt(x) }`). A callee's dispatch is settled by the call: `@exact fn e(xs: Array[Float]) -> Float { add_all(xs, 0.0) }` checks `Add[Float]`, and a generic local `fn` called at `Int` checks the `Int` impls, however it dispatches (a method, an operator, interpolation, `+=`, `==`, `show`, `for`). A bound runs only the methods the code behind it calls: an impl's own method replaces the default it overrides, and a default nobody calls is not run. A trait method an impl inherits is followed into the trait's default body (`ker audit` lists a fast contraction there as `Trait.method`).

What the function runs is read from the lowered program, which both back ends execute. Every instance of the `@exact` function there (it is compiled whether or not anything calls it, unless it is generic) is checked through every function it really runs; `ker check` compiles it too. The function's own code, and the code of each function it names, are checked with the program. An error is reported in the `@exact` function: at the call there that leads to the problem, or at the attribute. A generic `@exact` function is checked at each instance a program makes; with none, only its own code and the functions it names are, with the trait dispatches at its type parameters and the calls of its function-typed parameters.

`@exact` works on a top-level function, an impl method, a trait method and a local `fn`. On a trait method it binds every impl of it: an impl's method keeps the promise without repeating it, is checked at its own code, and its errors say that its trait declares the promise.

An `@exact` function's own effects must not let a caller's code run inside it. An effect left in its row whose operations can resume, a user effect or a host effect such as `Console` or `Clock`, is `E_EXACT_INDIRECT_CALL`: the caller's handler could run a fast contraction and then resume it. So is an open row `! e`. Handle the effect inside the function, return the value and perform the effect in a caller, or put `@exact` on the caller that handles it, since an `@exact` function checks every function it calls. `Throw`, whose operation never resumes, divergence and local `var` state may stay in the row.

```ker
@exact
total fn matvec(
  m: Tensor[Float, (Fin[2], Fin[2])],
  v: Tensor[Float, Fin[2]],
) -> Tensor[Float, Fin[2]] {
  [i => sum(for k => m[i, k] * v[k])]
}

fn main() ! Console {
  let m: Tensor[Float, (Fin[2], Fin[2])] = tensor::from_array([1.0, 2.0, 3.0, 4.0])
  let v: Tensor[Float, Fin[2]] = tensor::from_array([0.5, -1.0])
  println(show(matvec(m, v)))
}
```

## 4. Automatic differentiation

`std::ad` differentiates ordinary Ker functions of tensors and floats. The derivative is computed when the program is compiled: the compiler traces the function into a graph, differentiates the graph, and emits the result as a new function, so a derivative costs what hand-written code would.

* `ad::grad(f)` is the gradient of a function `f` from a parameter to a `Float`. The parameter may be a tensor, a `Float`, or a tuple of them, and the gradient has the same shape.
* `ad::value_and_grad(f)` returns `f`'s value along with the gradient.
* `ad::jvp(f, x, v)` is forward mode: `f(x)` and its derivative along `v`.
* `ad::vjp(f, x, ct)` is reverse mode: `f(x)` and the cotangent `ct` pulled back to `x`.
* `ad::stop_gradient(x)` is `x`, with no gradient flowing through it.

Reverse-mode AD undoes a broadcast with one fast sum over all expanded axes, so a bias added to every row gets the sum of the rows' gradients. The CPU sums each output element's contributions pairwise in `f64` and rounds once to the gradient dtype. `ad::grad(ad::grad(f))` is the second derivative.

The traced graph is straight-line, so the function's control flow must not depend on the values being differentiated. An `if`, `match` or `while` that tests a differentiated value (or compares one with `==` or `<`, directly or inside a tuple, record, constructor or array) is `E_AD_UNSUPPORTED`, and so are an array `sum` over differentiated values (build a tensor with `tensor::from_array` and reduce it instead) and a tensor whose size is known only at run time. A contract clause or a type's `invariant` that tests a differentiated value is refused for the same reason, and the message names it: `Gauss { mu, sigma }` with `invariant sigma > 0.0` can be differentiated in `mu`, not in `sigma`. Use `tensor::select` for a data-dependent choice.

During AD and kernel tracing, `show` and string interpolation reject traced values even when nested inside a container. Formatting constants is allowed.

```ker
total fn loss(p: (Tensor[Float, (Fin[3], Fin[2])], Tensor[Float, Fin[2]])) -> Float {
  let (w, b) = p
  let x: Tensor[Float, (Fin[4], Fin[3])] = tensor::from_array([0.5, -1.0, 2.0, 1.5, 0.0, -0.5, -2.0, 1.0, 0.25, 0.75, 0.5, -1.25])
  let bias: Tensor[Float, (Fin[4], Fin[2])] = tensor::broadcast(b)
  let h = tensor::relu(x @ w + bias)
  tensor::sum_strict(h * h)
}

total fn cube(x: Float) -> Float {
  x * x * x
}

fn main() ! Console {
  let w: Tensor[Float, (Fin[3], Fin[2])] = tensor::from_array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6])
  let b: Tensor[Float, Fin[2]] = tensor::from_array([0.01, -0.02])
  let (value, (gw, gb)) = ad::value_and_grad(loss)((w, b))
  println(show(value))
  println(show(gw))
  println(show(gb))
  println(show(ad::grad(ad::grad(cube))(2.0)))
  println(show(ad::jvp(cube, 3.0, 1.0)))
  println(show(ad::vjp(cube, 2.0, 1.0)))
}
```

### 4.1 Masks, convolutions and attention

`tensor::select` differentiates into each branch only where that branch was selected. Guarding a `log` with a second `select`, so that the unselected input is a safe value, keeps a `NaN` out of the gradient as well as the value. The same works for `tensor::conv2d`, `gather`, `softmax` and `layernorm`, the pieces of a convolutional network or a transformer block. The guard below tests `x > 0`, and under Law Zero's total order a `NaN` sorts above `0.0`: a `NaN` element passes the guard and its `log` stays `NaN`, as it should.

```ker
total fn safe_log_sum(x: Tensor[Float, Fin[3]]) -> Float {
  let zero: Tensor[Float, Fin[3]] = tensor::zeros()
  let one: Tensor[Float, Fin[3]] = tensor::ones()
  let ok = tensor::gt(x, zero)
  let safe = tensor::select(ok, x, one)
  tensor::sum_strict(tensor::select(ok, tensor::log(safe), zero))
}

total fn conv_loss(k: Tensor[Float, (Fin[2], Fin[1], Fin[2], Fin[2])]) -> Float {
  let img: Tensor[Float, (Fin[1], Fin[1], Fin[3], Fin[3])] = tensor::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
  let y: Tensor[Float, (Fin[1], Fin[2], Fin[2], Fin[2])] = tensor::conv2d(img, k)
  tensor::sum_strict(tensor::tanh(y))
}

total fn attention_loss(emb: Tensor[Float, (Fin[4], Fin[2])]) -> Float {
  let ids: Tensor[Int, Fin[3]] = tensor::from_array([3, 0, 2])
  let x = tensor::gather(emb, ids)
  let scores = tensor::softmax(x @ tensor::transpose(x))
  let gamma: Tensor[Float, Fin[2]] = tensor::ones()
  let beta: Tensor[Float, Fin[2]] = tensor::zeros()
  let y = tensor::layernorm(scores @ x, gamma, beta, 1e-5)
  tensor::sum_strict(y * y)
}

fn main() ! Console {
  let xs: Tensor[Float, Fin[3]] = tensor::from_array([1.0, 0.0, -1.0])
  println(show(ad::grad(safe_log_sum)(xs)))
  let k: Tensor[Float, (Fin[2], Fin[1], Fin[2], Fin[2])] = tensor::from_array([0.1, 0.2, -0.3, 0.4, 0.05, -0.05, 0.1, 0.0])
  println(show(ad::grad(conv_loss)(k)))
  let emb: Tensor[Float, (Fin[4], Fin[2])] = tensor::from_array([0.1, 0.2, 0.3, 0.4, -0.1, 0.5, 0.2, 0.0])
  println(show(ad::grad(attention_loss)(emb)))
}
```

### 4.2 Effects inside a differentiated function

The function being differentiated must not perform effects that escape it: a derivative is a pure computation. Differentiating a function whose own row has an effect is `E_AD_OUTER_EFFECT`. An effect handled inside the function is fine, and a handler that resumes a finite `multi` operation once per choice differentiates as the weighted sum of the branches. That is how an expectation over a discrete choice is written. A `multi` operation whose result type is not finite (an `Int`, say) could resume without bound, and is `E_AD_UNBOUNDED_MULTI`. Both are reported at the `ad::` call when the program is checked.

```ker
effect Choose { multi pick() -> Fin[3] }

total fn expected_square(w: Tensor[Float, Fin[3]]) -> Float {
  let probs: Tensor[Float, Fin[3]] = tensor::from_array([0.2, 0.5, 0.3])
  handle {
    let k = pick()
    w[k] * w[k]
  } {
    return(v) => v,
    pick() => sum(for i => probs[i] * resume(i)),
  }
}

fn main() ! Console {
  let w: Tensor[Float, Fin[3]] = tensor::from_array([1.0, 2.0, 3.0])
  println(show(expected_square(w)))
  println(show(ad::grad(expected_square)(w)))
}
```

## 5. Kernels and StableHLO

A `@kernel` function is a pure `total fn` over tensors that `ker build --emit-stablehlo` exports as a StableHLO MLIR module, for accelerator compilers such as XLA and IREE. A kernel that is not a `total fn`, or that performs effects, is `E_KERNEL_NOT_PURE`. StableHLO has no reduction with a fixed order, so a strict sum inside a kernel or anything it calls (`sum(for ...)`, `tensor::sum_strict`), its own parameter defaults and a callee's default at a call that omits the argument included as for `@exact`, is `E_KERNEL_STRICT_SUM`. Use `reduce_sum` there. A kernel may take its gradient with `ad::grad`; the exported module computes the gradient. Each kernel's tensors need static shapes. A kernel is a top-level function with one signature: a generic kernel, one that takes or returns a function, or a trait or `impl` method is `E_KERNEL_SIGNATURE` (`@kernel` on a trait method binds every impl of it, as `@exact` does). Integer arithmetic traps on overflow in Ker but wraps in StableHLO, so a kernel computes in a float dtype (`E_STABLEHLO_UNSUPPORTED` otherwise). A kernel that gathers or scatters returns one more result, a `tensor<i1>` that is true when every index was in range, since StableHLO clamps an out-of-range index instead of trapping. A package exports its own kernels, not its dependencies'; two kernels with the same name are exported as `module__name`.

```ker
@kernel
total fn layer(
  w: Tensor[F32, (Fin[3], Fin[2])],
  x: Tensor[F32, (Fin[4], Fin[3])],
) -> Tensor[F32, (Fin[4], Fin[2])] {
  tensor::relu(x @ w)
}

total fn loss(w: Tensor[Float, (Fin[3], Fin[2])]) -> Float {
  let x: Tensor[Float, (Fin[4], Fin[3])] = tensor::from_array([0.5, -1.0, 2.0, 1.5, 0.0, -0.5, -2.0, 1.0, 0.25, 0.75, 0.5, -1.25])
  let h = tensor::relu(x @ w)
  tensor::reduce_sum(h * h)
}

@kernel
total fn loss_grad(w: Tensor[Float, (Fin[3], Fin[2])]) -> Tensor[Float, (Fin[3], Fin[2])] {
  ad::grad(loss)(w)
}

@kernel
total fn embed(
  table: Tensor[Float, (Fin[5], Fin[4])],
  ids: Tensor[Int, Fin[3]],
) -> Tensor[Float, (Fin[3], Fin[4])] {
  tensor::gather(table, ids)
}

fn main() ! Console {
  let w: Tensor[Float, (Fin[3], Fin[2])] = tensor::from_array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6])
  println(show(loss_grad(w)))
}
```

```sh
ker build --emit-stablehlo model.ker -o model.mlir
ker build --emit-stablehlo --json model.ker      # protocol 2: kernels, types, op counts
ker build --emit-stablehlo my_package/           # every kernel of a package
```

Each kernel becomes one module named after it, with a function `@main`. Several kernels are separated by `// -----` lines, the convention of `mlir-opt --split-input-file`. Every module is validated before it is written: types, operand counts, regions and the result signature. A `gather` or `scatter` cannot trap on an accelerator the way it does on the CPU, so a module that contains one returns an extra `tensor<i1>` result: true exactly when every index was in range. The `embed` kernel above returns `(tensor<3x4xf64>, tensor<i1>)`. Check the flag before trusting the other results.

## 6. Numerical backends

The fast contractions of a native build run on the package's numerical backend, chosen in `ker.toml`:

```toml
[numerical]
backend = "accelerate"    # "reference" (default), "accelerate" or "openblas"
```

* `reference` is a portable loop. It gives the evaluator's results bit for bit.
* `accelerate` calls Apple's Accelerate framework on macOS (the build adds `-DKT_USE_ACCELERATE` and links `-framework Accelerate`). Elsewhere it falls back to `reference`.
* `openblas` calls OpenBLAS (`-DKT_USE_OPENBLAS`, `-lopenblas`), which must be installed.

A BLAS library sums in its own order, so `@` may differ from the reference result in the last bits. Strict sums, comprehensions and `@exact` functions never use the backend, so they agree everywhere. The backend is pinned in the package's build fingerprint and its `.kiface` (format 4): changing it rebuilds the package. A binary links one backend, and the root package's `[numerical] backend` governs it: a dependency's fast contractions run on the root's backend, whatever its own manifest says. `ker audit` reports the backend, every fast contraction in the package and its dependencies with its module, file and line, and the `@exact` and `@kernel` functions.

## 7. Backend notes

Tensors behave the same on the evaluator and the native backend: the same values, the same traps and the same printed output, which CI checks for every program in this chapter. On the native backend, an elementwise operation on a tensor nothing else refers to writes into its storage in place (Perceus reuse), and `ker run --native --stats` reports those reuses. Every tensor is freed when its last reference goes, so `--stats` ends with `live_bytes=0`.

BF16 and F16 elements are stored in their own format and computed in f64. Each result is rounded once to nearest even. Integer tensors trap on overflow, like `Int`. Casting a float tensor to `Int` with `tensor::cast_i64` truncates toward zero and traps on `NaN` or a value out of range.

## 8. DLPack and `--shared` C/Python interop

`ker build --shared` turns the `pub fn`s of a file into a C library (chapter 2, section 4), and exports that take or return tensors exchange them through [DLPack](https://dmlc.github.io/dlpack/latest/), the tensor format NumPy, PyTorch and JAX share:

```sh
ker build --shared -o libmodel --emit-header model.h --emit-python model.py model.ker
```

The header declares a DLPack bridge named after the library, `<m>_tensor_*` with `<m>` the output name without `lib` (`model_tensor_to_dlpack` here). Every tensor crosses the boundary by copy unless a read-only view is asked for:

* **Import copies.** `<m>_tensor_from_dlpack` and `<m>_tensor_from_dlpack_versioned` copy the producer's data into Ker storage and call its deleter exactly once, even on error. An export refuses a tensor argument whose dtype, rank or static shape differs from its parameter (`KerError` in Python), without poisoning the context.
* **Legacy export copies.** `<m>_tensor_to_dlpack` and `<m>_tensor_to_dlpack_copy` always return a private, writable `DLManagedTensor`: the legacy struct has no read-only flag, so writing through it can never change a Ker tensor.
* **DLPack v1.0 export can share.** `<m>_tensor_to_dlpack_versioned(ctx, h, force_copy, &out)` with `force_copy == 0` shares Ker's storage and sets `DLPACK_FLAG_BITMASK_READ_ONLY`; never write through it. `force_copy == 1` returns a writable copy.
* An exported tensor no longer depends on its context: its deleter may run on any thread, even after `kt_ctx_free`.

The Python module wraps these. An export taking a tensor accepts a `KerTensor`, made with `ctx.tensor_from_dlpack(obj)` (a copy) from any object with `__dlpack__`, and an export returning one gives a `KerTensor`, which implements `__dlpack__`:

| Call | Result |
| --- | --- |
| `np.from_dlpack(t)`, from a consumer that asks for DLPack v1.0 (current NumPy does) | zero-copy view, read-only |
| `np.from_dlpack(t, copy=False)` | zero-copy view, read-only |
| `np.from_dlpack(t, copy=True)` | private writable copy |
| `t.__dlpack__()` with no `max_version` (older consumers) | private writable copy |
| `t.__dlpack__(copy=False)` with no `max_version` | `BufferError`: a legacy capsule cannot be read-only |

A context is pinned to the thread that created it. A call from another thread runs no Ker code and is refused: C sees `KT_STATUS_TRAP` with error code 4 (`KT_ERR_THREAD`), and Python raises `KerTrapError` saying the context is pinned to its creating thread. The refusal does not poison the context, so its own thread can keep using it. Give each thread its own `KerContext`; exported DLPack capsules are not pinned and may move between threads.

## 9. Error codes

The diagnostics this chapter introduces, in the order they appear:

| Code | Raised when |
| --- | --- |
| `E_SEALED_TRAIT` | an `impl Ix[...]` is written by hand |
| `E_INDEX_SET_LITERAL` | an integer appears in a type other than as the size of a `Fin` |
| `E_NESTED_INDEX_SET` | a tuple is nested inside a tensor shape |
| `E_TENSOR_SET_VALUE` | `tensor::sized`, `refine_shape` or `window` is used as a value instead of called directly |
| `E_TOTAL_OBLIGATION` | a `total fn` calls a tensor builtin that can trap and the checker cannot prove it won't |
| `E_COMPREHENSION_SHAPE` | a comprehension binder ranges over a whole tuple shape, or nothing fixes its index set |
| `E_EXACT_FAST_OP` | an `@exact` function, or anything it calls or differentiates, uses a fast contraction |
| `E_EXACT_INDIRECT_CALL` | an `@exact` function may call a function value from outside it, dispatches a trait at its own type parameter, or leaves an effect that can resume it (or an open row) to its callers |
| `E_AD_UNSUPPORTED` | differentiated values steer control flow, are compared, are summed as an array, or have a runtime size |
| `E_AD_OUTER_EFFECT` | the differentiated function's own row has an effect |
| `E_AD_UNBOUNDED_MULTI` | a `multi` operation inside the differentiated function has an infinite result type |
| `E_KERNEL_NOT_PURE` | a `@kernel` is not a `total fn` or performs effects |
| `E_KERNEL_STRICT_SUM` | a kernel, or anything it calls, uses a strict sum |
| `E_KERNEL_SIGNATURE` | a kernel is generic, takes or returns a function, or is a trait method, an `impl` method or a local function |
| `E_STABLEHLO_UNSUPPORTED` | a kernel uses something StableHLO cannot express, such as integer arithmetic or comparing a kernel input |

`E_TENSOR_SHAPE` is the trap of a tensor operation whose sizes disagree when the program runs. Inside a function that an `ad::` operation differentiates it is a check-time error instead (section 2.2).
