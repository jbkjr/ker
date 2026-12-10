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

A package name must be an identifier that is not a keyword (`fn`, `test`, `itest`, `true`, ...). For a dependency resolved from a registry, the manifest's name and version must match its directory and satisfy the version requirement (`E_DEP_NAME_MISMATCH`, `E_DEP_VERSION_MISMATCH`). Every `.ker` file under `src/` is part of the package and is type-checked, whether or not anything imports it. `ker test` also loads `tests/**/*.ker` (as `<pkg>::tests::...`) and the dev-dependencies.

A manifest has no build scripts, procedural macros or hooks: keys such as `build`, `build-script`, `build-dependencies`, `scripts`, `pre-build`, `hooks`, `install` or `proc-macro` are rejected (`E_BUILD_SCRIPT_FORBIDDEN`). **Building a Ker package never runs code from the package or its dependencies**, and resolving dependencies never reaches the network: `path` dependencies, local registry mirrors and vendored `git` checkouts are read from disk. The only programs a build runs are the compiler itself and the system C toolchain on generated C.

### 1.2 `ker.lock`

`ker.lock` pins every package in the dependency graph to its name, version, source and the SHA-256 digest of its source tree. A dependency whose sources no longer match the locked digest is rejected (`E_LOCK_DIGEST_MISMATCH`), so two machines with the same lock build the same program. The resolver rejects dependency cycles (`E_DEP_CYCLE`) and conflicting sources for one package (`E_DEP_CONFLICT`).

### 1.3 Capabilities: `ker.caps` and `trust.ker`

Effects are capabilities, and a dependency gets none unless the root package grants it. Each grant in `ker.caps` pins the dependency's `ker.lock` digest, so an upgraded or tampered dependency never inherits an older grant (`E_CAPS_DIGEST_MISMATCH`), lists its capabilities, and narrows the scoped ones: file-system capabilities reach only the listed directories, `Net` only the listed hosts and `Env` only the listed environment variables.

```toml
[grant.http_client]
digest = "sha256:..."
caps = ["Net", "Clock", "Env"]
net_hosts = ["api.example.com", "*.cdn.example.com"]
env_vars = ["HTTP_PROXY", "MYAPP_PORT"]
read_dirs = ["data"]
write_dirs = ["out/cache"]
```

`env_vars` (v1.2) lists exact, case-sensitive variable names. A wildcard or glob character, an empty name, or a name containing `=` or NUL is `E_CAPS_SYNTAX`, and so is `env_vars` in a grant without `Env`. An `Env` grant with no `env_vars` (or `env_vars = []`) reads no variable. A lookup outside the list returns `Err(IoError(PermissionDenied, "", "E_ENV_DENIED: ..."))` whether or not the variable is set, before the environment (or a replayed trace) is consulted. `Args` (reading the command line) is granted whole, without a scope.

A dependency that needs a capability it was not granted fails `check`, `build`, `run` and `test` (`E_CAPS_UNGRANTED`) before any of the root's code is compiled. What a dependency needs is computed from the whole package, not from its exported signatures: every expression of every item in its library modules counts, public or private (functions, impl methods, trait default methods, `let` initializers, closures, contracts and default arguments), and so do transitive dependencies and `RuntimeStats`. A trait default method that calls `println` needs `Console` even when no client overrides it or calls it. A library's tests, properties and `itest`s do not count (they run only under its own `ker test`), and neither does a `src/main.ker` it also has, which no client can reach. A grant must name a dependency of the workspace (`E_CAPS_UNKNOWN_DEP`; a dev-dependency counts) and, when there is a `ker.lock`, pin the digest the lock records (`E_CAPS_DIGEST_MISMATCH`).

**Directory scopes are enforced when the program runs.** With `read_dirs` (or `write_dirs`) a dependency's file operations reach only files under those directories, which are resolved against the root package's directory. This applies to direct `read_file` / `write_file` performs, to `fs::open_read_dir` / `fs::open_write_dir`, and to the standard-library wrappers (`fs::read_text` and the rest) it calls, on the evaluator (`ker run`, `ker test`) and in native code (`ker run --native`, `ker build`) alike. Before each such operation the dependency's code asks the host whether the path resolves under a granted directory. The host resolves the path component by component and follows every symlink, `..` and dangling link included: `.shared/dang -> ../secret/x` resolves to `secret/x` even before `secret/x` exists, so it is denied for a `write_dirs = [".shared"]` grant and nothing is created in `secret/`. An allowed operation then uses that fully resolved path, so it opens exactly the file that was checked. A path that does not resolve under a granted directory is refused with `Err(IoError(PermissionDenied, ...))` and a `ker.caps: denied: ...` line on standard error, on both back ends. `fs::open_read_dir` and `fs::open_write_dir` are scoped like files: a `ReadFS` (or `ReadDir`) grant opens a directory handle for a directory inside `read_dirs`, a `WriteFS` (or `WriteDir`) grant one inside `write_dirs`, and a directory outside them is refused with `PermissionDenied`. `ker check` applies the same rule: a `ReadFS` grant covers the `ReadDir` a package needs for its directory handles, and a standalone `ReadDir` grant covers the `ReadFS` that `fs::open_read_dir` is typed with (likewise `WriteFS` and `WriteDir`). A standalone `ReadDir` grant opens directory handles and nothing else: the package's plain `read_file` calls are refused at run time. A grant without a directory list leaves that capability unscoped. A symlink with an empty target (`.d/e -> ""`) resolves to nothing and is refused on both back ends.

**Scopes apply to every restricted package on the call chain (v1.2).** A scoped operation is checked against the grant of each dependency on its static call chain, not only the one whose code performs it. A dependency A limited to `data_a` that calls a function of dependency B, which reads a file itself, can reach only what *both* A and B were granted, so A cannot use a more trusted B as a confused deputy. The same holds for `net_hosts` (`net_connect`, `net_listen`, `net_dial`) and `env_vars` (`env_var`). Functions reached from several chains are compiled once per chain, and the first package that refuses names itself in the error. The root package itself is never restricted. A handler the program installs cannot intercept the scope check, though it does still intercept the dependency's operation.

A process a restricted dependency spawns (`std::process`) inherits only the environment variables every package on its call chain lists in `env_vars` (none without an `Env` grant), plus the ones the `ProcessSpec` sets explicitly.

`trust.ker` records the audited foreign wrappers a workspace accepts as pure. Each `trusted pure` entry pins the C symbol it wraps, the digest of the foreign library, the digest of the wrapper's source, a reviewer and a note. When the root package has a `trust.ker`, `check`, `build`, `run` and `test` load and verify it. Each entry must name a function of the root package (`E_TRUST_UNKNOWN`), and that function's source text must still have the reviewed `source_digest` (`E_TRUST_DIGEST_MISMATCH`, which prints the current digest). Ker has no foreign-import syntax yet, so `symbol` and `foreign_lib_digest` are recorded but cannot be checked against code.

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

Both write `ker.toml`, `ker.caps` and a starter source file with a passing test. `ker new` refuses a non-empty directory and `ker init` refuses to overwrite any file (`E_SCAFFOLD_EXISTS`). Neither writes through a symlink: when the package directory, `src`, `ker.toml`, `ker.caps`, `src/main.ker` or `src/lib.ker` is a symlink, they stop with `E_TREE_SYMLINK` before creating any file.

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

Build output goes to `target/` in the package (`--target-dir DIR` or `KER_TARGET_DIR` move it). Nothing is written through a symlink there: when the target directory itself, `target/<package>`, `target/bin` or any directory below them is a symlink, the build stops with `E_TREE_SYMLINK` before it creates any file or directory. The linker writes a private temporary file beside the executable, which is renamed onto `target/bin/<name>` (or the `--out` path) once it is complete, so concurrent builds sharing a target directory never observe a partial or missing executable. `ker --version` prints the toolchain version (`ker 0.4.0`), the same as every JSON report's `tool_version`.

---

## 2. Separate compilation and caching

### 2.1 `.kiface` interfaces and native objects

Each dependency is compiled once into two artifacts under `target/<package>/`:

* a **`.kiface`**: the package's exported types, effects, traits and function signatures, the generic function templates clients specialize, and each function's parameter passing modes (`Owned` or `Borrowed`, taken from the back end's borrow inference, so a client calls a dependency exactly as the dependency compiled itself);
* a **native object** holding the compiled code of its non-generic functions, with a symbol manifest. It lives under `target/<package>/native/<profile>/`, where the profile covers the C compiler and its flags, sanitizers, the runtime and the root's `--release` and `--contracts` mode: a dependency is lowered under the same mode as the root, so a release binary skips a dependency's debug-only `spec` contracts as it skips the root's, and `--contracts=verify-proved` builds its own dependency objects. Each object is named by its own content (`<package>-<sha256 prefix>.o`) and never rewritten with other bytes, so concurrent builds sharing a target directory each link exactly the objects they built or verified.

A client is checked against its dependencies' `.kiface` files and never re-reads their sources. Only a narrow class of dependency functions is called through the linker: non-generic top-level functions whose compiled code does not depend on the translation unit's own numbering. Such a function takes and returns only scalars, performs no effect, allocates nothing, installs no handler, reads no global and calls only primitives and other such functions. Everything else, including generic code (`map_pair[a, b]`, `list::map`), effectful code, closures and anything that allocates, is compiled inside the client from the templates. The final executable links the client's own object, the dependency objects and the cached runtime library.

Objects are published atomically, and their stamp records the SHA-256 of the `.o` and its symbol manifest (and of the client object). An output that was corrupted or replaced is rebuilt, never linked. A warm rebuild (a change that leaves every hash below unchanged) also requires the package's capability set and the compiler build to be unchanged: a `.kiface` written by another `ker` executable is never reused. What clients compile against includes the set of importable modules (an empty `src/empty.ker` is still `use dep::empty`-able, so adding or removing one is never warm), `pub use` re-exports, the parameter names and default arguments of trait methods and effect operations, and whether a declaration is a `test` or an `itest`, so changing any of them is never warm.

### 2.2 Three-tier hashing

Every definition has three hashes, and each decides a different kind of rebuild:

| Tier | Covers | A change means |
|---|---|---|
| `ast_def_hash` | the definition's own syntax, including public parameter names, default arguments and trait / effect law bodies | its own code is recompiled |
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

`ker test` runs the root package's own tests, properties and `itest`s (`src/**` and `tests/**`); a dependency's tests run only under `ker test` of that dependency, so a dependency's `itest` never runs, with its host effects, inside a client. `ker test --release` runs them under the release profile. A test whose key is unchanged is reported as `ok ... (cached)` without running. Changing anything the test's code depends on makes it run again, and so does changing the seed, the sample count, `--contracts`, `--release` or the compiler (whose build id includes a digest of the `ker` executable). The code a test depends on includes the impl methods its trait calls dispatch to, and every `impl` body of the package. Failures are never cached. `ker test --no-cache` runs everything. A test is identified by its module and its name, so two modules may each have a test called `"parses"`. `ker test` refuses a package with typed holes (`E_HOLE_IN_TEST`), as `ker build` does (`E_HOLE_IN_BUILD`).

**Integration tests are never cached.** An `itest` observes the outside world, so its result cannot be keyed by its code. It may use the host effects (`Console`, `FS`, `Clock`, `Rand`, `RuntimeStats`) without handling them (no `E_NONHERMETIC_TEST`). It runs on the real host, under the root's `ker.caps` scopes, and is never cached or skipped:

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

`ker lsp` (also installed as `kerd`) speaks the Language Server Protocol over stdin and stdout: diagnostics on open and change, hover types and effects, go to definition, completion, formatting, document symbols and code actions. On a typed hole the code action offers the ranked candidates of **`?hole` synthesis**: terms built from the variables and functions in scope whose type and effects fit the hole. `ker check --json` lists every hole under `holes` with its expected type, allowed effects, the variables in scope and ranked `candidates`. The CLI's candidates come from the checker's own search, not the editor's: the two lists can differ, and a CLI candidate is not re-checked before it is reported. Treat it as a hint, and use the code action for fills that are checked.

```ker,compile_fail
fn area(w: Int, h: Int) -> Int {
  ?answer
}
```

`ker check --strict`, `ker build` and `ker test` refuse programs with holes, for files and packages alike; `ker run` runs a program up to its first hole. In package mode `check` takes `--strict` and `--release`, `build` takes `--release`, and every command takes `--contracts`, just as for a single file.

### 3.2 `ker doc` and `ker doc --test`

`ker doc PATH` renders the `///` documentation of a file or package as Markdown (`--format html` for HTML; `--out DIR` writes one file per module, and refuses with `E_TREE_SYMLINK` before writing anything when `DIR`, a directory leading to a relative `DIR`, or an output file is a symlink). `ker doc --test PATH` runs every fenced `ker` example in the documentation comments (or, for a `.md` file, in the Markdown) as a doctest: an example must check, its tests must pass and its `main` must run. Fences tagged `ker,ignore` are skipped and `ker,compile_fail` examples must fail to compile. An example compiles against the documented code: in a package it may `use` the package's own modules and its dependencies, and for a file the modules beside it. A Markdown file inside a package (a `ker.toml` in its directory or a parent) compiles against that package. With `--json` every outcome is a protocol-2 document on standard output, including a malformed manifest, an unreadable file or documented code that does not type-check (`ok: false`, with `phase`, `code` and `diagnostics`). A law whose `requires` guard accepts no sample fails with `E_PROP_VACUOUS` (category `property`).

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

`check`, `test`, `audit`, `iface`, `query`, `hash`, `graph`, `build` (packages) and `doc --test` accept `--json` and print one JSON document on stdout. Every document carries `"protocol": 2` next to its `schema_version`, plus `tool` and `tool_version`. For `check`, `test`, `audit`, `iface`, `query`, `hash` and `graph`, a file that cannot be read still produces a document (`"code": "E_IO"`, exit 2). On a package, a failure before any source is checked (manifest, lock, `ker.caps`, `trust.ker` or a dependency's build) also produces one: `"ok": false`, `"phase": "package"`, the error's `code` and `error`, and one entry in `diagnostics`. The v0.4 reports carry `"tool_version": "0.4.0"`.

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

A trait can state laws. `ker test` generates one property test per law and concrete `impl`, and a failing law reports a shrunk counterexample naming the trait, the impl and the law. `@unlawful(law, "reason")` opts one impl out of one law (`@unlawful("reason")` out of all of them); the reason is mandatory, and `ker audit` lists every opt-out. Sampling marks a law `tested`; only `proved` laws license rewrites. A sample that a law's `requires` guard rejects does not count, and a law whose guard rejects every sample fails (`E_PROP_VACUOUS`) instead of passing vacuously.

The generators are bounded. An `Int` is usually within the current size (which grows to 30 over the run), with occasional edge values (0, ±1, ±2) and occasional values anywhere in ±1,000,000. `Float`s follow the same pattern. A `String` has at most 16 characters, and an `Array` at most 32 elements (and no more than the current size).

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

The final handler state is compared by default, with the state type's own `Eq` impl when it has one. A handler that deliberately keeps a representation the laws should not see says so in the binding: `test laws E for h without state` compares results and output only, and `test laws E for h by obs` compares what `obs()` returns when run under the handler after each side instead of the raw state. `ker audit` lists both opt-outs next to the law (`"observe"` in `--json`).

```ker
effect Writer {
  tell(w: String) -> Unit
  contents() -> String

  law tell_tell(a: String, b: String) {
    tell(a)
    tell(b)
  } == { tell(a ++ b) }
}

fn chunked(body: () -> a ! {Writer | e}) -> a ! e {
  handle body() state out = [] {
    tell(w) => {
      out = push(out, w)
      resume(())
    }
    contents() => resume(str::join(out, "")),
  }
}

fn written() -> String ! Writer = contents()

effect Sq {
  sq(n: Int) -> Int

  law pure(n: Int) { sq(n) } == { n * n }
}

fn counted(body: () -> a ! {Sq | e}) -> a ! e {
  handle body() state calls = 0 {
    sq(n) => {
      calls = calls + 1
      resume(n * n)
    }
  }
}

test laws Writer for chunked by written

test laws Sq for counted without state
```

### 4.4 `ker audit`

`ker audit` prints a program's or package's capability manifest: which effects `main` and each public function may perform, with the call chain that brings each one in, the laws of every trait and effect with their status (`proved`, `tested`, `unlawful` or `unchecked`), and every `@unlawful` reason. Its header names the toolchain release (`ker 0.4.0`). On a package it also lists each dependency with the capabilities its `.kiface` requires and those the root's `ker.caps` grants (with the grant's `read_dirs`, `write_dirs` and `net_hosts`, and whether the grant pins the dependency's current digest). `--json` gives the same report as protocol v2 JSON, the dependencies under `"dependencies"`.
