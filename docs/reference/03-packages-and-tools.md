# Ker Reference, Chapter 3: Packages, Builds and Tools (v0.4)

This chapter covers what v0.4 adds around the language: packages and their capabilities, separate compilation, the hermetic test cache, and the tools built on the compiler (`kerd`, `ker doc`, `ker check --perf`, `ker repl`, the JSON protocol). It ends with the v0.4 language additions those tools rely on: named and default arguments, struct field defaults, executable laws and `ker audit`.

Every fenced `ker` block in this chapter is a complete program. CI checks each one, runs its tests and `main`, and `ker doc --test docs/reference/03-packages-and-tools.md` runs the same blocks as doctests.

---

## 1. Packages

### 1.1 Layout and `ker.toml`

A package is a directory with a `ker.toml` manifest and its sources under `src/`. A binary package has `src/main.ker` (with `fn main`); a library has `src/lib.ker`, and further modules live beside it (`src/geometry.ker` is the module `<package>::geometry`).

```text
mathlib/
  ker.toml
  ker.caps          capability grants for this package (section 1.3)
  ker.lock          exact resolved versions and digests (section 1.2)
  src/lib.ker       module `mathlib`
  src/list.ker      module `mathlib::list`
  target/           build output (never checked in)
```

The manifest is declarative TOML. `edition = "2026"` is the v0.4 edition:

```toml
[package]
name = "mathlib"
version = "0.1.0"
edition = "2026"

[dependencies]
geometry = { path = "../geometry" }

[dev-dependencies]
fixtures = { path = "../fixtures" }
```

A manifest has no build scripts, procedural macros or hooks: keys such as `build`, `build-script`, `build-dependencies`, `scripts`, `pre-build`, `hooks`, `install` or `proc-macro` are rejected (`E_BUILD_SCRIPT_FORBIDDEN`). **Building a Ker package never runs code from the package or its dependencies**, and resolving dependencies never reaches the network: `path` dependencies, local registry mirrors and vendored `git` checkouts are read from disk. The only programs a build runs are the compiler itself and the system C toolchain on generated C.

### 1.2 `ker.lock`

`ker.lock` pins every package in the dependency graph to its name, version, source and the SHA-256 digest of its source tree. A dependency whose sources no longer match the locked digest is rejected (`E_LOCK_DIGEST_MISMATCH`), so two machines with the same lock build the same program. The resolver rejects dependency cycles (`E_DEP_CYCLE`) and conflicting sources for one package (`E_DEP_CONFLICT`).

### 1.3 Capabilities: `ker.caps` and `trust.ker`

Effects are capabilities, and a dependency gets none unless the root package grants it. Each grant in `ker.caps` pins the dependency's `ker.lock` digest, so an upgraded or tampered dependency never inherits an older grant (`E_CAPS_DIGEST_MISMATCH`), lists its capabilities, and narrows the scoped ones: file-system capabilities reach only the listed directories and `Net` only the listed hosts.

```toml
[grant.http_client]
digest = "sha256:..."
caps = ["Net", "Clock"]
net_hosts = ["api.example.com", "*.cdn.example.com"]
read_dirs = ["data"]
write_dirs = ["out/cache"]
```

A dependency whose interface requires a capability it was not granted fails the workspace build (`E_CAPS_UNGRANTED`) before any of its code is compiled.

`trust.ker` records the audited foreign wrappers a workspace accepts as pure. Each `trusted pure` entry pins the C symbol it wraps, the digest of the foreign library, the digest of the wrapper's source, a reviewer and a note; a wrapper whose library or source changed since review is rejected (`E_TRUST_DIGEST_MISMATCH`).

```text
trusted pure fast_sqrt {
  symbol = "sqrt"
  foreign_lib_digest = "sha256:..."
  source_digest = "sha256:..."
  reviewer = "jack"
  note = "libm sqrt: pure, total on all doubles"
}
```

### 1.4 `ker new` and `ker init`

```sh
ker new hello          # binary package in ./hello (src/main.ker with a test)
ker new mathlib --lib  # library package (src/lib.ker)
ker init               # make the current directory a package
ker init --lib --name tools
```

Both write `ker.toml`, `ker.caps` and a starter source file with a passing test. `ker new` refuses a non-empty directory and `ker init` refuses to overwrite any file (`E_SCAFFOLD_EXISTS`).

### 1.5 Commands on a package

`build`, `run`, `check`, `test`, `hash`, `graph`, `iface`, `query` and `audit` take a `.ker` file or a package directory. With no path they use the current directory when it has a `ker.toml`:

```sh
cd hello
ker check              # type- and effect-check the package and its dependencies
ker test               # run its tests (cached, section 2.3)
ker run                # run `main` on the reference evaluator
ker run --native       # compile natively and run
ker build              # native executable at target/bin/hello
ker build --json       # the same, with a machine-readable build report
```

Build output goes to `target/` in the package (`--target-dir DIR` or `KER_TARGET_DIR` move it).

---

## 2. Separate compilation and caching

### 2.1 `.kiface` interfaces and native objects

Each dependency is compiled once into two artifacts under `target/<package>/`:

* a **`.kiface`**: the package's exported types, effects, traits and function signatures, the generic function templates clients specialize, and each function's parameter passing modes (`Owned` or `Borrowed`, taken from the back end's borrow inference, so a client calls a dependency exactly as the dependency compiled itself);
* a **native object** (`<package>.o`) holding the compiled code of its non-generic functions, with a symbol manifest.

A client is checked against its dependencies' `.kiface` files and never re-reads their sources. Generic code (`map_pair[a, b]`, `list::map`) is specialized inside the client from the templates; everything else is called through the linker. The final executable links the client's own object, the dependency objects and the cached runtime library.

### 2.2 Three-tier hashing

Every definition has three hashes, and each decides a different kind of rebuild:

| Tier | Covers | A change means |
|---|---|---|
| `ast_def_hash` | the definition's own syntax | its own code is recompiled |
| `abi_iface_hash` | its exported signature, layout and passing modes | clients must be re-checked |
| `semantic_dep_hash` | everything compiling it consumes, transitively | anything specialized from it is rebuilt |

Editing the body of a private, non-generic helper changes only its package's object: the ABI hash is unchanged, clients stay warm and only the final link is redone. Editing a private helper that an exported **generic** function calls changes the generic's `semantic_dep_hash`, so exactly the clients that specialized it rebuild, and a warm build produces the same output as a clean one.

`ker hash` prints the three tiers of every definition of a package (`--json` for the full report); `ker graph` shows the package graph in build order and each definition's dependencies.

### 2.3 The hermetic test cache

`ker test` on a package caches each passing test and property under a key of exactly twelve fields:

```text
semantic_dep_hash  compiler_build_id  runtime_abi_hash  target_triple
backend  profile_opt_level  cc_id_and_flags_incl_sanitizers  contract_mode
foreign_lib_digests  fixture_digests  seed  samples
```

A test whose key is unchanged is reported as `ok ... (cached)` without running; changing anything the test's code depends on, the seed, the sample count or the compiler makes it run again. Failures are never cached. `ker test --no-cache` runs everything.

**Integration tests are never cached.** An `itest` observes the outside world (files, clocks, the network), so its result cannot be keyed by its code:

```ker
total fn parse_port(s: String) -> Int {
  if s == "http" { 80 } else { 443 }
}

test "ports are positive" {
  assert(parse_port("http") > 0)
}

itest "the live configuration parses" {
  assert(parse_port("https") == 443)
}
```

A second `ker test` on a package with this file reports one cache hit and runs the `itest` again:

```text
running 2 test(s) from package demo (seed 42, 100 samples per prop; 1 cached)
  ok    test "ports are positive" (cached: ok)
  ok    test "the live configuration parses"
cache: 1 hit(s), 1 ran, 1 itest (never cached)
result: 2 passed (1 cached), 0 failed
```

---

## 3. Tools

### 3.1 `kerd`: the language server

`ker lsp` (also installed as `kerd`) speaks the Language Server Protocol over stdin and stdout: diagnostics on open and change, hover types and effects, go to definition, completion, formatting, document symbols and code actions. On a typed hole the code action offers the ranked candidates of **`?hole` synthesis**: terms built from the variables and functions in scope whose type and effects fit the hole. `ker check --json` reports the same candidates under `holes`.

```ker,ignore
fn area(w: Int, h: Int) -> Int {
  ?answer
}
```

`ker check --strict`, `ker build` and `ker test` refuse programs with holes; `ker run` runs a program up to its first hole.

### 3.2 `ker doc` and `ker doc --test`

`ker doc PATH` renders the `///` documentation of a file or package as Markdown (`--format html` for HTML; `--out DIR` writes one file per module). `ker doc --test PATH` runs every fenced `ker` example in the documentation comments (or, for a `.md` file, in the Markdown) as a doctest: an example must check, its tests must pass and its `main` must run. Fences tagged `ker,ignore` are skipped and `ker,compile_fail` examples must fail to compile.

```ker
/// Doubles a number.
///
/// ```ker
/// test "doubles" { assert(2 * 21 == 42) }
/// ```
total fn double(n: Int) -> Int {
  n * 2
}

test "double" {
  assert(double(21) == 42)
}
```

### 3.3 `ker check --perf`

`ker check --perf` adds performance advisories to the usual check. They are warnings: the program still checks, builds and runs, and the exit code is 0 unless there are real errors. Each one points at the exact span responsible:

| Kind | Code | Points at |
|---|---|---|
| `reuse_lost` | `W_PERF_REUSE_LOST` | a reference to a matched value inside the arm that rebuilds it, which keeps the cell alive and prevents in-place reuse |
| `copy_in_loop` | `W_PERF_COPY_IN_LOOP` | an in-place update (`xs[i] = v`, `xs = push(xs, v)`) inside a loop whose iteration also keeps another reference to the collection, so each iteration copies it |
| `tco_broken` | `W_PERF_TCO_BROKEN` | a recursive call that is not in tail position (constructor tail calls, section 1.4 of Chapter 2, are not reported) |
| `non_tail_handler` | `W_PERF_NON_TAIL_HANDLER` | a `ctl` or `multi` handler clause that captures its continuation instead of resuming in tail position |

This program triggers `tco_broken` once, at `sum(t)`; the accumulator version below it is silent:

```ker
use std::list::{List, Cons, Nil}

fn sum(xs: List[Int]) -> Int {
  match xs {
    Nil => 0,
    Cons(h, t) => h + sum(t),
  }
}

fn sum_acc(xs: List[Int], acc: Int) -> Int {
  match xs {
    Nil => acc,
    Cons(h, t) => sum_acc(t, acc + h),
  }
}

fn main() ! Console {
  let xs = Cons(1, Cons(2, Cons(3, Nil)))
  println(show(sum(xs) == sum_acc(xs, 0)))
}
```

`--json` adds a `perf` object with `advisory_count`, a count per kind and the advisories (each with `kind`, `code`, `span`, `message` and `hint`).

### 3.4 `ker repl`

The REPL keeps every declaration across inputs: `let`, `var`, `fn`, `type`, `enum`, `struct`, `effect`, `trait`, `impl`, `use` and tests, with named and default arguments and struct field defaults. Statements, `handle` expressions and `with` run as typed. Input continues over several lines while a bracket is open, and `///` comments attach to the declaration that follows.

```text
ker> enum Shape { Circle(Int), Square(Int) }
defined type Shape
ker> /// Area, rounded.
...> fn area(s: Shape, scale: Int = 1) -> Int {
...>   match s { Circle(r) => 3 * r * r * scale, Square(w) => w * w * scale }
...> }
defined fn area(s: Shape, scale: Int = 1) -> Int
ker> area(Square(4), scale: 2)
32 : Int
ker> :doc area
fn area(s: Shape, scale: Int = 1) -> Int
  Area, rounded.
```

Commands: `:type EXPR`, `:effects [EXPR]`, `:doc NAME`, `:list`, `:load FILE`, `:test`, `:audit`, `:iface`, `:reset`, `:help` and `:quit`. With input piped in, the REPL prints no prompts or banner, so a session can be scripted.

### 3.5 JSON protocol v2

`check`, `test`, `audit`, `iface`, `query`, `hash`, `graph`, `build` (packages) and `doc --test` accept `--json` and print one JSON document on stdout. Every document carries `"protocol": 2` next to its `schema_version`, plus `tool` and `tool_version`. For `check`, `test`, `audit`, `iface`, `query`, `hash` and `graph`, a file that cannot be read still produces a document (`"code": "E_IO"`, exit 2).

---

## 4. Language additions used by the tools

### 4.1 Named and default arguments, struct field defaults

A parameter may have a default value, and a call may name its arguments. Named arguments can come in any order after the positional ones; defaults are evaluated afresh at each call that omits them. Struct fields may have defaults too, so `Config {}` fills every field.

```ker
struct Config {
  host: String = "localhost",
  port: Int = 8080,
}

fn step(x: Int, delta: Int = 1, scale: Int = 2) -> Int {
  (x + delta) * scale
}

fn main() ! Console {
  let c = Config { port: 9000 }
  println("{c.host}:{c.port}")
  println(show(step(1)))
  println(show(step(1, scale: 10)))
  println(show(step(scale: 3, x: 2, delta: 0)))
}

test "defaults" {
  assert(step(1) == 4)
  assert(Config {}.port == 8080)
}
```

### 4.2 L1 executable laws and `@unlawful`

A trait can state laws. `ker test` generates one property test per law and concrete `impl`, and a failing law reports a shrunk counterexample naming the trait, the impl and the law. `@unlawful(law, "reason")` opts one impl out of one law (`@unlawful("reason")` out of all of them); the reason is mandatory, and `ker audit` lists every opt-out. Sampling marks a law `tested`; only `proved` laws license rewrites.

```ker
trait Monoid[a] {
  fn empty() -> a
  fn combine(x: a, y: a) -> a
  law left_id(x: a) { combine(empty(), x) == x }
  law right_id(x: a) { combine(x, empty()) == x }
  law assoc(x: a, y: a, z: a) { combine(combine(x, y), z) == combine(x, combine(y, z)) }
}

impl Monoid[Int] {
  fn empty() -> Int = 0
  fn combine(x: Int, y: Int) -> Int = x + y
}

@unlawful(assoc, "subtraction is not associative")
impl Monoid[String] {
  fn empty() -> String = ""
  fn combine(x: String, y: String) -> String = x ++ y
}

test "combine" {
  let five = combine(2, 3)
  assert(five == 5)
}
```

### 4.3 Effect laws, `E::record` and `E::replay`

An effect can state laws about its operations, and `test laws E[T] for handler` checks a handler against them with a record/replay harness that compares results, final state and the outer trace. Every effect also gets two ordinary functions: `E::record(body)` runs `body` and returns its result with the transcript of `(Call, Reply)` pairs, and `E::replay(transcript, body)` runs `body` again answering each operation from the transcript.

```ker
effect State[s] {
  get() -> s
  put(v: s) -> Unit
  law get_put(v: s) {
    put(v)
    get() == v
  }
  law put_put(a: s, b: s) { put(a); put(b) } == { put(b) }
}

fn run_state(init: Int, body: () -> a ! {State[Int] | e}) -> (a, Int) ! e {
  handle body() state s = init {
    get() => resume(s),
    put(v) => {
      s = v
      resume(())
    },
    return(x) => (x, s),
  }
}

test laws State[Int] for run_state

fn main() ! Console {
  let ((r, trace), s) = run_state(5, fn() { State::record(fn() { put(get() + 1); get() }) })
  println("{r} {s}")
  let again = State::replay(trace, fn() { put(get() + 1); get() })
  println(show(again))
}
```

### 4.4 `ker audit`

`ker audit` prints a program's or package's capability manifest: which effects `main` and each public function may perform, with the call chain that brings each one in, the laws of every trait and effect with their status (`proved`, `tested`, `unlawful` or `unchecked`), and every `@unlawful` reason. `--json` gives the same report as protocol v2 JSON.
