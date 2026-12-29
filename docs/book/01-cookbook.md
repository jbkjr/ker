# Cookbook

Five end-to-end recipes. Each `ker` block is a complete program that CI checks, formats, tests, and runs on both the reference evaluator and the native backend (under AddressSanitizer), requiring identical output and no leaked memory. Shell, TOML, Python and output blocks show commands and their real output from Ker 1.0.

| Recipe | You will use |
|---|---|
| [1. A command-line tool over JSON and CSV](#recipe-1-a-command-line-tool-over-json-and-csv) | `std::cli`, `std::json`, `std::csv`, `Throw[Error]`, `?`, `attempt` |
| [2. Capability-confined file I/O](#recipe-2-capability-confined-file-io) | `fs::open_read_dir`, `with_temp_dir`, `ker audit`, `ker.caps` |
| [3. Deterministic testing and replay](#recipe-3-deterministic-testing-and-replay) | property tests, `law`, `E::record` / `E::replay`, `ker run --record` / `--replay` |
| [4. Multi-core work, contained failures, shared state](#recipe-4-multi-core-work-contained-failures-shared-state) | `par_map`, `isolate::run`, `Shared` |
| [5. Tensors, gradients and the Python bridge](#recipe-5-tensors-gradients-and-the-python-bridge) | `Tensor`, `Fin[n]`, `derive(Ix)`, `tensor::sized`, `ad::grad`, `@kernel`, StableHLO, DLPack |

---

## Recipe 1: A command-line tool over JSON and CSV

The tool reads a JSON settings file and a CSV of orders, and prints a total. Every way it can fail is a typed error, raised with `throw` or with the postfix `?` operator, and the caller decides what to do with it.

The rules that make this short:

- `expr?` on a `Result[a, e]` gives the `a`, or performs `throw(err)` with the error.
- A function or method whose row has `Throw[Error]` accepts any `Throw[t]` in its body for which `ToError[t]` exists, converting at the boundary. The prelude has `ToError` for `Error`, `IoError` and `String`, so `fs::read_text` (which throws `IoError`) and `str::parse_int` (which returns `Result[Int, Error]`) both work with `?` here.
- `attempt(body)` is the inverse of `?`: it turns `Throw[e]` back into `Result[a, e]`.

```ker
use std::cli
use std::cli::{Parsed, Help, Failed}
use std::csv
use std::json

struct Settings { currency: String, min_qty: Int }

struct Order { item: String, qty: Int, cents: Int }

/// A decode failure as text; `?` converts a `String` error into `Error`.
fn decoded(r: Result[a, json::DecodeError]) -> Result[a, String] {
  match r {
    Ok(v) => Ok(v),
    Err(e) => Err("settings{e.path}: {e.message}"),
  }
}

fn parse_settings(text: String) -> Settings ! Throw[Error] {
  let doc = match json::parse(text) {
    Ok(d) => d,
    Err(e) => throw(error::new("settings are not JSON ({e.code}): {e.message}")),
  }
  decoded(json::only_fields(doc, ["currency", "min_qty"]))?
  let currency = decoded(json::field(doc, "currency", json::as_str))?
  let min_qty = decoded(json::field(doc, "min_qty", json::as_int))?
  Settings { currency, min_qty }
}

fn parse_orders(text: String) -> Array[Order] ! Throw[Error] {
  let rows = match csv::parse(text) {
    Ok(rows) => rows,
    Err(e) => throw(error::new("orders.csv line {e.line}: {e.message}")),
  }
  var out = []
  for i in range(1, len(rows)) {
    let row = rows[i]
    if len(row) != 3 { throw(error::new("expected item,qty,cents but got {row}")) }
    let qty = str::parse_int(row[1])?
    let cents = str::parse_int(row[2])?
    out = out.push(Order { item: row[0], qty, cents })
  }
  out
}

fn spec() -> cli::CliSpec {
  var s = cli::spec("orders", "Summarise an orders CSV.")
  s = cli::with_arg(s, cli::flag("verbose", "v", "Print every order."))
  s = cli::with_arg(s, cli::positional("file", "The CSV file to read.", true))
  s
}

/// The whole tool. Every failure is a typed `Throw[Error]`; nothing here can
/// print or touch files except through the effects in its signature.
fn run(argv: Array[String]) -> String ! {ReadFS, Throw[Error]} {
  let m = match cli::parse(spec(), argv) {
    Parsed(m) => m,
    Help(text) => return text,
    Failed(code, msg) => throw(error::new("{code}: {msg}")),
  }
  let settings = parse_settings(fs::read_text("settings.json"))
  let file = m.values["file"]
  var total = 0
  var report = []
  for o in parse_orders(fs::read_text(file)) {
    if o.qty >= settings.min_qty {
      total += o.qty * o.cents
      if cli::has_flag(m, "verbose") {
        report = report.push("  {o.item:<8} x{o.qty}")
      }
    }
  }
  let lines = str::join(report, "\n")
  "{lines}\ntotal: {floor_div(total, 100)}.{total % 100:02d} {settings.currency}"
}

fn main() ! Console {
  // An in-memory directory stands in for the disk, so this example is
  // reproducible; a real tool calls `run` directly.
  with_temp_dir(fn() {
    let _ = write_file("settings.json", "{{\"currency\": \"EUR\", \"min_qty\": 2}}")
    let _ = write_file("orders.csv", "item,qty,cents\nbolt,4,25\nnut,1,10\ngear,2,1250\n")
    for argv in [["-v", "orders.csv"], ["missing.csv"], ["--frobnicate"]] {
      match attempt(fn() { run(argv) }) {
        Ok(out) => println(out),
        Err(e) => println("error: {e.message()}"),
      }
    }
  })
}
```

Output:

```text
  bolt     x4
  gear     x2
total: 26.00 EUR
error: I/O error: missing.csv: no such file in the temporary directory
error: E_CLI_UNKNOWN: unknown option `--frobnicate`
```

Notes:

- `with_temp_dir` is a prelude handler that answers `ReadFS` and `WriteFS` from an in-memory directory. `run` cannot tell the difference, because it only ever asked the questions in its signature. The same function runs against the real disk when you call it directly from a `main` that declares `ReadFS`.
- **Command-line arguments (v1.2).** `std::cli::parse` takes an `Array[String]`, so a parser can be tested exactly as above. A program reads its own arguments with `cli::parse_args(spec())` (or `args()`), which needs the `Args` effect: `ker run orders.ker -- --verbose orders.csv` passes everything after `--`, and a built binary passes its own `argv` (never the program name). `cli::with_args([...], fn() { ... })` supplies fixed arguments in a test. A `--shared` library cannot read them; its host passes them in.
- **Boundary: no derived JSON codecs.** Ker 1.0 has no `derive(Encode, Decode)`; the derivable traits are `Eq`, `Ord`, `Show`, `Display`, `Arbitrary` and (for index sets) `Ix`. Decoding is written with the `std::json` combinators shown here, which report a JSON-Pointer-style path (`settings/min_qty`) on failure. `json::only_fields` rejects unknown fields, and `json::decode_checked` tests what was decoded: decode the fields of a type with an `invariant`, test them there, and build the value from the `Ok`, since making a value that breaks its `invariant` stops the program. `json::format` writes a `Json` value back out.
- `std::csv` also parses incrementally (`csv::new_parser`, `csv::feed`, `csv::finish`) in chunks. Each call to `feed` holds the chunk’s characters and returns a batch of completed records. The parser carries any unfinished record forward. Memory use depends on both chunk size and record size, plus input and output you retain.

---

## Recipe 2: Capability-confined file I/O

There are two ways to touch files, and they differ in how much authority they carry.

- **Ambient file effects** (`ReadFS`, `WriteFS`, together the row alias `FS`): `read_file(path)`, `write_file(path, text)` and the `fs::read_text` family. Any path the process can reach.
- **Directory capabilities** (`ReadDir`, `WriteDir`): `with dir <- fs::open_read_dir(root)` gives you a handle `dir` whose operations (`dir.read_at`, `dir.list_at`) can only name paths beneath `root`. The handle cannot escape the block that opened it: returning it, or a closure that uses it, is a compile error (`E_SKOLEM_ESCAPE`).

Confinement is enforced by the operating system, not by string checks: on Linux with `openat2(RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_XDEV)`, on macOS with a component-by-component `openat` walk that refuses `..`, absolute paths, symlinks and mount crossings.

```ker
/// Word count of a file, through the ambient `ReadFS` capability.
fn word_count(path: String) -> Int ! {ReadFS, Throw[IoError]} {
  let text = fs::read_text(path)
  len(str::split(str::trim(text), " "))
}

/// Read `name` from inside `root` and nowhere else: the handle `dir` can
/// only name paths beneath `root`, and it cannot outlive this block.
fn read_inside(root: String, name: String) -> String ! {ReadFS, Throw[IoError]} {
  with dir <- fs::open_read_dir(root)
  match dir.read_at(name) {
    Ok(text) => "read {str::len(text)} bytes of {name}",
    Err(e) => "refused {name}: {e.kind()}",
  }
}

test "word_count, against an in-memory directory" {
  let n = with_temp_dir(fn() {
    let _ = write_file("notes.txt", "nothing ambient at all")
    attempt(fn() { word_count("notes.txt") })
  })
  assert n == Ok(4)
}

fn main() ! {Console, ReadFS} {
  for name in ["../outside.txt", "/etc/passwd", "a/../../b.txt"] {
    match attempt(fn() { read_inside(".", name) }) {
      Ok(msg) => println(msg),
      Err(e) => println("cannot open the directory: {e.message()}"),
    }
  }
}
```

Output:

```text
refused ../outside.txt: PathEscape
refused /etc/passwd: PathEscape
refused a/../../b.txt: PathEscape
```

Tests are hermetic: a `test` block may not use the real file system, clock or randomness unless a handler answers them, so `word_count` is tested against `with_temp_dir`. Integration tests that must touch the real world are written `itest` and are never cached ([reference chapter 3](../reference/03-packages-and-tools.md#23-the-hermetic-test-cache)).

### Auditing what a program can do

`ker audit` prints the capability manifest: every effect each function may perform, and the call chain that brings it in. An excerpt for the program above:

```text
program (main) needs: ReadFS, Stderr, Stdin, Stdout

  read_inside  ReadFS, Throw
                 termination: proved, may_trap: true, may_overflow: false
                 ReadFS: read_inside -> (declared in the signature)
                 Throw: read_inside -> (declared in the signature)
  word_count   ReadFS, Throw
                 termination: proved, may_trap: true, may_overflow: false
                 obligations: 0 proved, 1 unproved; ensures: 0/0 proved
                 leaf sinks: ReadFS.read_file
                 ReadFS: word_count -> fs::read_text -> ReadFS.read_file
```

`--json` gives the same report in the versioned JSON protocol, for CI policies and agents.

### Granting authority to dependencies

In a package, a dependency gets no capabilities unless the root package grants them in `ker.caps`. Each grant pins the dependency's exact source digest from `ker.lock`, so an upgraded or tampered dependency loses its grant (`E_CAPS_DIGEST_MISMATCH`) instead of silently inheriting it, and file and network grants can be narrowed to directories and hosts:

```toml
[grant.report_lib]
digest = "sha256:..."
caps = ["ReadFS", "WriteFS"]
read_dirs = ["data"]
write_dirs = ["out/reports"]
```

A dependency that needs a capability it was not granted fails `check`, `build`, `run` and `test` with `E_CAPS_UNGRANTED`. Directory scopes are enforced when the program runs, on both backends: a granted `ReadFS` dependency that asks for `../secrets.txt` gets `Err(IoError(PermissionDenied, ...))`. Building a package never runs code from the package or its dependencies: a manifest has no build scripts, and dependencies resolve from local paths, local registry mirrors or vendored git checkouts, never the network. The details, including `trust.ker` for audited foreign wrappers, are in [reference chapter 3](../reference/03-packages-and-tools.md#13-capabilities-kercaps-and-trustker).

---

## Recipe 3: Deterministic testing and replay

A computation's effects are the only way it can observe the world, so pinning the answers to those effects pins the computation. Ker uses that in three places.

**Unit and property tests.** A `test` with no parameters is a unit test. A `test` with typed parameters returns `Bool`, and `ker test` runs it on generated inputs (100 by default, seeded) and shrinks any failure to a small counterexample.

**Laws.** An `effect` (or a `trait`) can state laws, and `test laws E for handler` checks a handler against them with generated inputs.

**Record and replay.** Every effect `E` gets `E::record(body)` and `E::replay(transcript, body)`.

```ker
effect Dice {
  roll() -> Int

  law in_range() {
    let r = roll()
    r >= 1 and r <= 6
  }
}

/// Seeded pseudo-random dice: the same seed always gives the same rolls.
fn seeded_dice(seed: Int, body: () -> a ! {Dice | e}) -> a ! e {
  handle body() state s = seed {
    roll() => {
      s = (s * 1103515245 + 12345) % 2147483648
      resume(s % 6 + 1)
    }
  }
}

fn game() -> Int ! Dice {
  roll() + roll() + roll()
}

fn dice7(body: () -> a ! {Dice | e}) -> a ! e {
  seeded_dice(7, body)
}

test laws Dice for dice7

test "a game is between 3 and 18" (seed: Int) {
  let score = seeded_dice(seed, game)
  score >= 3 and score <= 18
}

fn main() ! Console {
  let (score, trace) = seeded_dice(42, fn() { Dice::record(game) })
  println("score {score} from {len(trace)} rolls")
  let again = Dice::replay(trace, game)
  println("replayed score {again}")
}
```

`main` prints `score 13 from 3 rolls` and `replayed score 13`: the replay ran `game` again with no `Dice` handler at all, answering each `roll` from the transcript. `ker test` reports:

```text
running 2 test(s) from dice.ker (seed 42, 100 samples per prop)
  ok    test "a game is between 3 and 18" (100 samples)
  ok    law Dice::in_range for dice7 (100 samples, tested)

result: 2 passed, 0 failed
```

When a property fails, the report gives the shrunk counterexample and the exact command that reruns it. For a `clamp(x, 0, 10)` whose property wrongly says the result is `> 0`:

```text
  FAIL  test "clamp stays in range" (1 samples)
        failed after 0 passing sample(s): returned false
        counterexample:  x = 0
        shrunk (0 step(s)): x = 0
        replay: ker test --seed 42 --exact --filter 'clamp stays in range' bad.ker
```

**Whole programs.** `ker run --record trace.ndjson FILE` records every host effect a run performs (console, files, clock, randomness, network, processes) into a digest-sealed trace, and `ker run --replay trace.ndjson FILE` reruns it with no host access:

```text
$ ker run --record t.ndjson roll.ker
rolled 3
$ ker run --replay t.ndjson roll.ker
rolled 3
$ head -3 t.ndjson
{"kind":"header","format":"ker-trace/v1","program":"roll.ker","masked":[],"program_hash":"sha256:fd86..."}
{"kind":"call","seq":0,"effect":"Rand","op":"rand_int","args":[1,7]}
{"kind":"reply","seq":0,"value":3}
```

Replay is strict: an edited trace (`E_TRACE_DIGEST`), a run that asks a different question than the one recorded (`E_REPLAY_MISMATCH`) or one that stops early (`E_REPLAY_UNCONSUMED`) is an error, never a silent divergence. `--trace-mask Clock,Rand` leaves chosen effects live. Recording and replay run on the evaluator only; see [reference chapter 4](../reference/04-concurrency-and-stdlib.md#2-recording-and-replaying-a-run).

---

## Recipe 4: Multi-core work, contained failures, shared state

A function with no effects cannot observe the order it runs in, so Ker can run it in parallel without changing its meaning.

- `par_map(xs, f)` is `map(xs, f)` for a pure `f`. The native backend runs it on a work-stealing thread pool and returns results in input order; the evaluator runs it in order. The output is the same.
- `isolate::run(f)` runs `f` in a fresh isolate (natively: its own context and thread, sharing no mutable state) and turns a trap inside it into `Err(TrapInfo)`. This is the only way to survive a trap, and it works at a boundary you choose, like a process boundary.
- A `Shared[a]` cell holds one value that readers see atomically. Every operation on it performs the `Sync` effect, which marks the functions whose result can depend on scheduling. Native reads lock the cell for reader registration and removal. Only the snapshot load is lock-free. Handles keep the cell alive across transfers, and a registered reader can finish after the last handle is dropped. Check `shared_cells` and `snapshot_bytes` with `--stats`. A swap that would create a cycle of cells traps.

```ker
/// Score one document: the number of words longer than four characters.
fn score(doc: String) -> Int {
  var n = 0
  for w in str::split(doc, " ") {
    if str::len(w) > 4 {
      n += 1
    }
  }
  n
}

/// A plug-in we do not trust: it indexes past the end on short input.
fn risky_plugin(xs: Array[Int]) -> Int {
  xs[0] + xs[3]
}

fn run_plugin(xs: Array[Int]) -> String {
  match isolate::run(fn() { risky_plugin(xs) }) {
    Ok(v) => "plugin returned {v}",
    Err(t) => "plugin trapped ({t.category}); carrying on",
  }
}

fn main() ! {Console, Sync} {
  let docs = ["effects are folds", "values never alias", "handlers answer questions"]
  println(show(par_map(docs, score)))

  println(run_plugin([1, 2, 3, 4]))
  println(run_plugin([1]))

  let limits = shared::new(["requests": 100])
  let old = shared::swap(limits, ["requests": 250])
  let now = shared::read(limits)
  println("limit {old["requests"]} -> {now["requests"]}")
}
```

Output:

```text
[2, 3, 3]
plugin returned 5
plugin trapped (bounds); carrying on
limit 100 -> 250
```

Boundaries worth knowing:

- Values that cross into a native `par_map` or isolate must be transferable: numbers, strings, arrays, tuples, records, structs, `Dict`, `SortedDict`, `Set` and tensors. Closures and handles (files, sockets, processes) are not.
- The checker tracks this as `Send`. Generic code that calls `par_map`, `isolate::run` or `task::spawn` passes the obligation on with a bound: `fn par_apply(xs: Array[a], f: (a) -> b) -> Array[b] where Send[a], Send[b] { par_map(xs, f) }`. Without it, `ker check` reports `E_NOT_SEND` and suggests the bound. `KER_THREADS=N` (1 to 64) sets the native pool's worker count.
- A `par_map` callback and an isolate thunk must be pure, so neither can touch a `Shared` cell. Shared state lives in the effectful code that coordinates the work.
- For structured concurrency with cancellation and cleanup (`task::group`, `task::spawn`, `task::join`, `task::cancel`), see [reference chapter 4](../reference/04-concurrency-and-stdlib.md#14-structured-task-groups). Task groups are cooperative and deterministic, so their output is the same on every run and both backends.

---

## Recipe 5: Tensors, gradients and the Python bridge

Ker has CPU tensors as pure values, compile-time automatic differentiation, export of pure tensor kernels to StableHLO (the input format of the XLA and IREE accelerator compilers), and a copy-by-default DLPack bridge to NumPy, PyTorch and JAX. Since 1.1 it also runs `@kernel` functions and their gradients on accelerators itself, through `std::device`: Apple Silicon Metal, or an OpenXLA PJRT provider, each loaded as a SHA-256-pinned plug-in ([reference chapter 6](../reference/06-hardware-acceleration.md)). You can still export a `@kernel` to StableHLO and compile it with XLA or IREE yourself, or hand host tensors to PyTorch or JAX through DLPack. This recipe stays on the CPU.

### Shapes are types

A tensor's shape is part of its type, built from *index sets*: `Fin[n]` (positions `0` to `n - 1`), a fieldless enum that writes `derive(Ix)`, a tuple of those (a matrix, a rank-3 tensor), or a set whose size is known only at run time, opened with `with x <- tensor::sized(xs)`. Indexing with a value of the right index set cannot go out of range, so it needs no bounds check and no proof. Adding a `Tensor[Float, Fin[3]]` to a `Tensor[Float, Fin[4]]` is a compile-time type error.

```ker
type Species = Setosa | Versicolor | Virginica derive(Ix)

alias Weights = Tensor[Float, (Fin[4], Species)]

/// One score per species for one flower's four measurements.
total fn logits(w: Weights, x: Tensor[Float, Fin[4]]) -> Tensor[Float, Species] {
  [s => sum(for f => x[f] * w[f, s])]
}

/// Cross-entropy of the right answer (this flower is a Setosa).
total fn loss(w: Weights) -> Float {
  let x: Tensor[Float, Fin[4]] = tensor::from_array([5.1, 3.5, 1.4, 0.2])
  let p = tensor::softmax(logits(w, x))
  0.0 - log(p[Setosa])
}

/// Centre measurements whose count is known only at run time.
fn centred(readings: Array[Float]) -> Array[Float] {
  with x <- tensor::sized(readings)
  let mean = sum(for i => x[i]) / to_float(tensor::len(x))
  tensor::to_array([i => x[i] - mean])
}

fn main() ! Console {
  var w: Weights = tensor::zeros()
  println("loss before: {loss(w):.4f}")
  for step in range(0, 20) {
    w = w - tensor::scale(0.05, ad::grad(loss)(w))
  }
  println("loss after:  {loss(w):.4f}")
  println(show(centred([1.0, 2.0, 6.0])))
}
```

Output:

```text
loss before: 1.0986
loss after:  0.0159
[-2.0, -1.0, 3.0]
```

- `[s => e]` builds a tensor by evaluating `e` at every index; `sum(for f => e)` adds strictly left to right, so the result is bit-for-bit reproducible on every backend. `reduce_sum`, `@` (matrix multiply) and the other *fast contractions* may reorder additions for speed; mark a function `@exact` to forbid them in it.
- `ad::grad(loss)` is computed when the program is compiled: the compiler traces `loss` into a graph, differentiates it, and emits a new function. Because the graph is traced, the function's control flow must not depend on the values being differentiated: an `if` on a differentiated value is `E_AD_UNSUPPORTED`. Use `tensor::select` for data-dependent choices.
- The runtime-sized index set opened by `tensor::sized` cannot escape its block, so two tensors of unrelated runtime lengths can never be mixed up by index.

### Expectations, kernels and export

A handler for a `multi` operation whose result is a finite index set differentiates as the weighted sum of its branches. That is how an expectation over a discrete choice is written. A `@kernel` is a pure `total fn` over statically shaped tensors that `ker build --emit-stablehlo` exports. A `pub fn` over tensors is exported through the C ABI by `ker build --shared`.

```ker
type Species = Setosa | Versicolor | Virginica derive(Ix)

effect Pick { multi pick() -> Species }

/// Expected payoff when the species is drawn from the model's prediction:
/// a finite `multi` handler resumes once per species and weights each answer.
total fn expected_payoff(w: Tensor[Float, (Fin[4], Species)]) -> Float {
  let x: Tensor[Float, Fin[4]] = tensor::from_array([5.1, 3.5, 1.4, 0.2])
  let p = tensor::softmax([s => sum(for f => x[f] * w[f, s])])
  let payoff: Tensor[Float, Species] = tensor::from_array([1.0, 0.5, 0.0])
  handle {
    let s = pick()
    payoff[s]
  } {
    return(v) => v,
    pick() => sum(for s => p[s] * resume(s)),
  }
}

/// Batched prediction, exported to StableHLO by `ker build --emit-stablehlo`.
@kernel
total fn predict(
  w: Tensor[F32, (Fin[4], Fin[3])],
  x: Tensor[F32, (Fin[2], Fin[4])],
) -> Tensor[F32, (Fin[2], Fin[3])] {
  tensor::softmax(x @ w)
}

/// Exported through the C ABI by `ker build --shared`; tensors cross as DLPack.
pub fn predict_batch(
  w: Tensor[Float, (Fin[4], Fin[3])],
  x: Tensor[Float, (Fin[2], Fin[4])],
) -> Tensor[Float, (Fin[2], Fin[3])] {
  tensor::softmax(x @ w)
}

fn main() ! Console {
  let w: Tensor[Float, (Fin[4], Species)] = tensor::zeros()
  println("payoff {expected_payoff(w):.4f}")
  println(show(ad::grad(expected_payoff)(w)))
  let wf: Tensor[F32, (Fin[4], Fin[3])] = tensor::zeros()
  let xf: Tensor[F32, (Fin[2], Fin[4])] = tensor::ones()
  println(show(predict(wf, xf)))
}
```

Save it as `iris.ker`. Exporting the kernel writes one validated MLIR module per `@kernel`:

```text
$ ker build --emit-stablehlo iris.ker -o iris.mlir
wrote 1 validated StableHLO kernel to iris.mlir
$ head -3 iris.mlir
module @predict {
  func.func @main(%arg0: tensor<4x3xf32>, %arg1: tensor<2x4xf32>) -> (tensor<2x3xf32>) {
    %v0 = "stablehlo.dot_general"(%arg1, %arg0) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
```

Kernels have rules that follow from StableHLO: no effects, static shapes, float dtypes only (integer arithmetic traps in Ker but wraps in StableHLO), and fast reductions only (StableHLO has no fixed-order sum). A kernel that gathers or scatters returns an extra `tensor<i1>` that is true only when every index was in range, because accelerators clamp an out-of-range index instead of trapping.

Building a shared library also writes a C header and a Python `ctypes` module:

```sh
ker build --shared -o libiris --emit-header iris.h --emit-python iris.py iris.ker
```

```python
import numpy as np
from iris import KerContext

w = np.zeros((4, 3))
x = np.ones((2, 4))

with KerContext() as ctx:
    probs = ctx.predict_batch(ctx.tensor_from_dlpack(w), ctx.tensor_from_dlpack(x))
    view = np.from_dlpack(probs)              # zero-copy, read-only
    print(view)
    print(view.flags.writeable)
    mine = np.from_dlpack(probs, copy=True)   # private, writable copy
    mine[0, 0] = 1.0
    print(mine.flags.writeable, np.from_dlpack(probs)[0, 0])
```

```text
[[0.33333333 0.33333333 0.33333333]
 [0.33333333 0.33333333 0.33333333]]
False
True 0.3333333333333333
```

The bridge's rules protect Ker's value semantics: tensors coming *in* are always copied, so changing the NumPy array afterwards cannot change a Ker tensor; tensors going *out* through DLPack 1.0 are shared read-only (`DLPACK_FLAG_BITMASK_READ_ONLY`) or copied on request, and the legacy DLPack format, which has no read-only flag, always gets a copy. A context is pinned to the thread that created it. The full contract is in [reference chapter 5, section 8](../reference/05-tensors-and-ad.md#8-dlpack-and---shared-cpython-interop).

**Choosing a CPU backend.** Fast contractions run on a portable reference loop by default (bit-identical to the evaluator). A package can choose Apple Accelerate or OpenBLAS in `ker.toml` (`[numerical] backend = "accelerate"`); strict sums and `@exact` functions never use it.
