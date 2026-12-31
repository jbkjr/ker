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

**Modules and paths.** A module is loaded when a `use` names it or a qualified path (`dep::geometry::area(s)`, `std::json::parse(t)`) goes through it. A module's path can be at most 255 bytes, and a longer one names no module. Loading a module does not import anything: only `use` puts names in scope, and only in the module that writes it. Because every top-level `let` of a loaded module is evaluated at start-up, nothing else is loaded, with one exception: a dependency's module that declares an `impl` of a trait or for a type it does not itself declare is loaded together with any module of that dependency, so the impl is never missing.

A qualified path starts at a module in scope and walks its exported submodules. `std` is always in scope, so `std::json::parse(t)` works without `use std::json`. Any other module is in scope once a `use` imports the module itself: after `use geometry`, the path `geometry::shapes::Circle` reaches the `pub` module `shapes` of `geometry` without a `use` of its own. `use geometry::{area}` imports `area`, not `geometry`, so `geometry::shapes::Circle` is then unbound.

`use m::{Log}` of an effect brings the effect's operations along. A name imported explicitly wins over such an operation, whichever `use` comes first; two different items imported explicitly under one name are `E_DUPLICATE`.

A package name must be an identifier that is not a keyword (`fn`, `test`, `itest`, `true`, ...). For a dependency resolved from a registry, the manifest's name and version must match its directory and satisfy the version requirement (`E_DEP_NAME_MISMATCH`, `E_DEP_VERSION_MISMATCH`). Every `.ker` file under `src/` whose path names a module is part of the package and is type-checked, whether or not anything imports it; a file with an invalid segment name or a module path over 255 bytes is skipped. `ker test` also loads `tests/**/*.ker` (as `<pkg>::tests::...`) and the dev-dependencies.

A manifest has no build scripts, procedural macros or hooks: keys such as `build`, `build-script`, `build-dependencies`, `scripts`, `pre-build`, `hooks`, `install` or `proc-macro` are rejected (`E_BUILD_SCRIPT_FORBIDDEN`). **Building a Ker package never runs code from the package or its dependencies**, and resolving dependencies never reaches the network: `path` dependencies, local registry mirrors and vendored `git` checkouts are read from disk. The only programs a build runs are the compiler itself and the system C toolchain on generated C.

### 1.2 `ker.lock`

Run `ker lock [DIR]` in a package (or pass its directory) to write a deterministic `ker.lock`. Check it into version control. Locking only resolves local files. It includes the root's dependencies and dev-dependencies and their ordinary transitive dependencies. `ker test`, `ker audit` and language-server checks of files under `tests/` use the dev graph. Other builds can use the same lock without installing dev-only packages.

```toml
[dependencies]
geometry = { registry = "../mirror", version = "^0.1.0" }
colors = { git = "https://example.invalid/colors", rev = "abcdef0" }
```

* Without a lock, Ker selects the highest compatible version installed at `../mirror/geometry/<version>/ker.toml`. Ordinary commands leave the workspace unlocked.
* With a lock, the CLI and language server use the exact version from the same mirror even after a newer version appears. The lock pins each package's name, version, source, SHA-256 tree digest and any declared native inputs. Missing entries or files, incompatible versions, changed sources and modified dependency trees fail resolution. The root digest is informational so you can edit your project.
* After adding or removing dependencies, run `ker lock [DIR]`. It verifies each retained pin, selects the highest compatible installed registry version for new names, and removes packages the graph no longer needs. For example, adding `colors` keeps a locked `geometry` at 0.1.0 even if 0.1.1 is available. A missing checkout, changed source, incompatible constraint, digest mismatch or broken reference in the old lock stops the rewrite. Ordinary build and editor commands continue to report stale locks until you reconcile them.
* Run `ker lock --update [DIR]` to deliberately reselect **all** dependencies and accept current contents. Review the changes, including path and Git digests. A failed resolution leaves the lock intact. Neither command changes `ker.caps` or `trust.ker`.
* Supply `--git-cache DIR` on each invocation that needs Git packages, including `ker lock`, `ker check`, `ker doc` and `ker lsp` (alias `kerd`). Relative cache paths start at the process working directory. Place the checkout at `DIR/https___example.invalid_colors/abcdef0/` for the example above. Ker replaces each URL character outside ASCII letters, digits, dot and hyphen with `_`, then uses the lowercase revision or literal tag as the next directory. Ker trusts the supplied checkout on first lock and verifies its contents thereafter. It never calls Git or fetches missing files (`E_DEP_GIT_NOT_VENDORED`). The cache location is local and stays out of Git source IDs. For the language server, include mirrors and vendor directories in the editor's authorized workspace roots.

**Migrating version 1 locks.** Run plain `ker lock` to fill in dev-dependencies omitted by an older lock. When a path and a registry or vendored Git edge name the same canonical checkout, normal dependencies take precedence over dev-only aliases. If an older lock recorded the dev source instead, verify the intended normal source and use `ker lock --update`. Review the full diff because other packages may also advance.

The resolver rejects dependency cycles (`E_DEP_CYCLE`) and conflicting sources for one package (`E_DEP_CONFLICT`). Each version requirement must accept the selected version. A registry alias of an already selected path uses that checkout if compatible. Otherwise unlocked registry edges choose their highest match independently and report conflicts without backtracking.

### 1.3 Capabilities: `ker.caps` and `trust.ker`

**What a package exposes.** Another package reaches only the `pub` items of a package's modules. A `pub(pkg)` item (`pub(pkg) fn`, `pub(pkg) struct`, `pub(pkg) use`, ...) is visible to every module of its own package and to no other package: importing it, naming it by a qualified path, calling it as a dot-call method, or reaching it through a `pub use` re-export from another package is refused, with the message that the item is `pub(pkg)`. A `pub(pkg) use` of a module keeps the whole module out of other packages' reach. The language server follows the same rule: completion in a dependent package offers a dependency's `pub` items only.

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

`env_vars` (v1.2) lists exact, case-sensitive variable names. A wildcard or glob character, an empty name, or a name containing `=` or a control character (NUL, a newline, ...) is `E_CAPS_SYNTAX`, and so is `env_vars` in a grant without `Env`. An `Env` grant with no `env_vars` (or `env_vars = []`) reads no variable. A lookup outside the list returns `Err(IoError(PermissionDenied, "", "E_ENV_DENIED: ..."))` whether or not the variable is set, before the environment (or a replayed trace) is consulted. `Args` (reading the command line) is granted whole, without a scope.

A dependency that needs a capability it was not granted fails `check`, `build`, `run` and `test` (`E_CAPS_UNGRANTED`) before any of the root's code is compiled. What a dependency needs is computed from the whole package, not from its exported signatures: every expression of every item in its library modules counts, public or private (functions, impl methods, trait default methods, `let` initializers, closures, contracts and default arguments), and so do transitive dependencies and `RuntimeStats`. A trait default method that calls `println` needs `Console` even when no client overrides it or calls it. A library's tests, properties and `itest`s do not count (they run only under its own `ker test`), and neither does a `src/main.ker` it also has, which no client can reach. A grant must name a dependency of the workspace (`E_CAPS_UNKNOWN_DEP`; a dev-dependency counts) and, when there is a `ker.lock`, pin the digest the lock records (`E_CAPS_DIGEST_MISMATCH`).

**Directory scopes are enforced when the program runs.** With `read_dirs` (or `write_dirs`) a dependency's file operations reach only files under those directories, which are resolved against the root package's directory. This applies to direct `read_file` / `write_file` performs, to `fs::open_read_dir` / `fs::open_write_dir`, and to the standard-library wrappers (`fs::read_text` and the rest) it calls, on the evaluator (`ker run`, `ker test`) and in native code (`ker run --native`, `ker build`) alike. Before each such operation the dependency's code asks the host whether the path resolves under a granted directory. The host resolves the path component by component and follows every symlink, `..` and dangling link included: `.shared/dang -> ../secret/x` resolves to `secret/x` even before `secret/x` exists, so it is denied for a `write_dirs = [".shared"]` grant and nothing is created in `secret/`. An allowed operation then uses that fully resolved path, so it opens exactly the file that was checked. A path that does not resolve under a granted directory is refused with `Err(IoError(PermissionDenied, ...))` and a `ker.caps: denied: ...` line on standard error, on both backends. Either way the `IoError`'s path is the one the dependency passed, not the resolved one. `fs::open_read_dir` and `fs::open_write_dir` are scoped like files: a `ReadFS` (or `ReadDir`) grant opens a directory handle for a directory inside `read_dirs`, a `WriteFS` (or `WriteDir`) grant one inside `write_dirs`, and a directory outside them is refused with `PermissionDenied`. `ker check` applies the same rule: a `ReadFS` grant covers the `ReadDir` a package needs for its directory handles, and a standalone `ReadDir` grant covers the `ReadFS` that `fs::open_read_dir` is typed with (likewise `WriteFS` and `WriteDir`). A standalone `ReadDir` grant opens directory handles and nothing else: the package's plain `read_file` calls are refused at run time. A grant without a directory list leaves that capability unscoped, while `read_dirs = []` grants no directory at all. An empty entry (`""`) is `E_CAPS_SYNTAX`: write `"."` for the root package's directory. `ker audit --json` shows an unscoped list as `null`. A symlink with an empty target (`.d/e -> ""`) resolves to nothing and is refused on both backends.

**Scopes apply to every restricted package on the call chain (v1.2).** A scoped operation is checked against the grant of each dependency on its call chain, not only the one whose code performs it. A dependency A limited to `data_a` that calls a function of dependency B, which reads a file itself, can reach only what *both* A and B were granted, so A cannot use a more trusted B as a confused deputy. The same holds for `net_hosts` (`net_connect`, `net_listen`, `net_dial`) and `env_vars` (`env_var`). The chain is tracked in two complementary ways, on both backends:

* **Statically**, along direct calls. Functions reached from several chains are compiled once per chain, and so is the initializer of every top-level `let` such a function reads: a constant whose initializer reads a file is evaluated again under the reading package's scope, never served from a value computed under a wider one.
* **Dynamically**, for calls the compiler cannot follow. When restricted code calls a function value (a closure, a function passed as a parameter or kept in a field or list) or performs one of the program's own effects, the packages on its chain stay in force for everything the call runs, including code of a more trusted package that receives the closure, so A cannot launder B's authority by handing B a callback or by taking one from it. The scope of a call ends with the call, and also when a handler catches an abort or a `throw` out of it, so a denied or failed operation never leaves a narrower or wider scope behind.

The first package that refuses names itself in the error. The root package itself is never restricted, and code it runs on its own behalf (outside any call from a restricted dependency) keeps its full authority. A handler the program installs cannot intercept the scope check, though it does still intercept the dependency's operation.

A process a restricted dependency spawns (`std::process`) inherits only the environment variables every package on its chain, static and dynamic, lists in `env_vars` (none without an `Env` grant), plus the ones the `ProcessSpec` sets explicitly.

`trust.ker` records the audited foreign wrappers a package accepts as pure. It lives in the package that defines the wrappers, beside its `ker.toml`, and `check`, `build`, `run` and `test` verify it whenever that package is checked, as the root or as a dependency. Each `trusted pure` entry names one function of the package, bare (`c_sqrt`) or qualified (`c_math::shim::c_sqrt`, needed when the bare name is ambiguous), and pins what was reviewed: the C symbol it wraps, the package's `[native]` digest (section 1.6) as `foreign_lib_digest`, the digest of the wrapper's own source, a reviewer and a note. Since v1.2 every field is checked against the code:

* The entry must name exactly one function of the package (`E_TRUST_UNKNOWN`).
* A wrapper that reaches an `extern "C"` function (Chapter 2, section 4.3) must call exactly that one extern, directly (`E_TRUST_FOREIGN`), declare its result type and row (`-> Float`, or `-> T ! {...}` for its other effects), and keep foreign handles out of its signature (`E_TRUST_FOREIGN_HANDLE`): a handle's C state can change between calls, so such a wrapper is never pure.
* A wrapper must have a concrete signature, with no type parameters or `where` bounds, and its row may not hold an effect with a `ctl` or `multi` operation (`E_TRUST_FOREIGN`).
* A wrapper may neither take nor return a function (`E_TRUST_FOREIGN`). The certificate covers the wrapper's own call of its extern and nothing else: a callback parameter's effects are never absorbed, and the extern can't be handed out as a value that escapes the reviewed call.
* The extern's C symbol must be the reviewed `symbol` (`E_TRUST_SYMBOL_MISMATCH`), and the package's current `[native]` digest must be the reviewed `foreign_lib_digest`, so editing the C sources, headers or library names voids the certificate (`E_TRUST_DIGEST_MISMATCH`, which prints the current digest).
* The reviewed `source_digest` must still match (`E_TRUST_DIGEST_MISMATCH`). It covers the wrapper's source text and, since v1.2, that of every function of the same package the wrapper reaches (its helpers, through calls, references and trait dispatch, transitively): editing a helper voids the certificate just as editing the wrapper does. The digest is SHA-256 of the wrapper's text followed by `"\n\0ker.trust.helpers/v1\0"` and, for each helper in order of qualified name, its name, a NUL, its text and a NUL; a wrapper with no helpers keeps the digest of its own text.
* A function that performs `Foreign` without an extern, or that runs device code, cannot be certified (`E_TRUST_FOREIGN`, `E_TRUST_DEVICE`): those trusted computing bases are never erased.

A verified wrapper's row drops `Foreign` (and the `Diverge` every extern carries), so pure and `total` code may call it, and `ker audit` still reports the extern behind it with the reviewer. The erasure is the wrapper's alone: the extern itself, called anywhere else or taken as a value, keeps `Foreign` and `Diverge`.

`trusted pure` is not a claim of thread safety. A wrapper whose entry does not also say `thread_safe = true` carries a hidden marker in its type that stays with it however it travels: called directly, through an alias, as a function value, a parameter, a record field or a closure that calls it. A named function (top-level or local) or a test may call it and absorbs the marker, but a function type that crosses a thread (the callback of `par_map`, the thunk of `isolate::run` or `task::spawn`) has no room for it, so no route lets such a wrapper run on another thread (`E_FOREIGN_NOT_THREAD_SAFE`). Only that function crosses: the arguments a call computes before it starts run on the calling thread, so `par_map([c_math::c_sqrt(2.0), 1.0], fn(x) { x + 1.0 })` is fine. Neither may a lambda or impl method whose fixed type omits it.

```text
// c_math/trust.ker
trusted pure c_sqrt {
  symbol = "cm_sqrt"
  foreign_lib_digest = "sha256:..."
  source_digest = "sha256:..."
  reviewer = "jack"
  note = "cm_sqrt wraps libm sqrt: pure, total on all doubles, no global state"
  thread_safe = true
}
```

### 1.4 `ker new` and `ker init`

```sh
ker new hello          # binary package in ./hello (src/main.ker with a test)
ker new mathlib --lib  # library package (src/lib.ker)
ker init               # make the current directory a package
ker init --lib --name tools
```

Both write `ker.toml`, `ker.caps` and a starter source file with a passing test. `ker new` refuses a non-empty directory and `ker init` refuses to overwrite any file (`E_SCAFFOLD_EXISTS`). Neither writes through a symlink: when a directory on the path it is given (other than the system links `/tmp`, `/var` and `/etc` on macOS), the package directory, `src`, `ker.toml`, `ker.caps`, `src/main.ker` or `src/lib.ker` is a symlink, they stop with `E_TREE_SYMLINK` before creating any file.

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

Build output goes to `target/` in the package (`--target-dir DIR` or `KER_TARGET_DIR` move it). Nothing is written through a symlink there: when the target directory itself, `target/<package>`, `target/bin` or any directory below them is a symlink, the build stops with `E_TREE_SYMLINK` before it creates any file or directory. The linker writes a private temporary file beside the executable, which is renamed onto `target/bin/<name>` (or the `--out` path) once it is complete, so concurrent builds sharing a target directory never observe a partial or missing executable. `ker --version` prints the toolchain version (`ker 1.2.0`), the same as every JSON report's `tool_version`.

### 1.6 Native C sources: `[native]`

A package can ship C code with its Ker sources. Its `[native]` table lists C translation units, include directories, headers, libraries and `pkg-config` names, all as data. A compiler flag, command or script there (`cflags`, `ldflags`, `command`, ...) is `E_NATIVE_EXEC_FORBIDDEN`. Paths are relative to the package root and stay inside it: an absolute path, `..` or a path into the build output is `E_NATIVE_PATH_ESCAPE`, and a symlink on the way is `E_TREE_SYMLINK`. Library and `pkg-config` names are plain names, never flags (`E_NATIVE_INVALID_LIB`).

```toml
[native]
c_sources = ["csrc/cm.c"]
include_dirs = ["csrc"]
headers = ["csrc/cm.h"]
libs = ["m"]

[native.macos]
frameworks = ["Accelerate"]
homebrew = ["openssl@3"]

[native.linux]
libs = ["ssl", "crypto"]
pkg_config = ["libssl"]
```

v1.2 adds the platform subtables `[native.macos]` and `[native.linux]`. Each takes the same keys as `[native]`, and a build on that OS adds them to the common table. `frameworks` (linked as `-framework <Name>`) and `homebrew` are macOS-only: in `[native]` or `[native.linux]` they are `E_NATIVE_INVALID`, and any other subtable name is `E_MANIFEST_UNKNOWN_SECTION`. A `homebrew` formula is resolved with no subprocess, only under `/opt/homebrew/opt/<name>` and then `/usr/local/opt/<name>`, and contributes that prefix's `include/` and `lib/` (`E_NATIVE_HOMEBREW` when neither has both). A `pkg_config` name runs the system `pkg-config`, whose output may only add `-I`, `-L`, `-l` and `-D` (`E_NATIVE_PKG_CONFIG_FLAG`). When `pkg-config` is not installed, Ker reads the `.pc` file itself from a fixed list of system and Homebrew directories.

A package whose `[native]` table or either subtable declares anything needs the `NativeFFI` capability, which every consumer grants in `ker.caps`, pinned to the package's digest. The package's **native digest** covers every C source and declared header, every file an `#include` can reach inside the package, and all library, `pkg-config`, framework and Homebrew names from both subtables. It is the same on macOS and Linux, so one `ker.lock` serves both. It keys the compiled C objects and the `.kiface`, and `trust.ker` records it as `foreign_lib_digest` (section 1.3). The externs that call this code are described in Chapter 2, section 4.3.

Building the C, Ker reads the compiler's dependency list and refuses an `#include` that reaches a file outside the package, other than a system header or a header from a declared library (`E_NATIVE_PATH_ESCAPE`). It also scans the compiler's assembly output and refuses directives that read files (`.incbin`, `.include`), define assembler macros (`.macro`, `.irp` and the like), or pass options to the linker (`.linker_option`, `.deplibs` and the like): `E_NATIVE_FORBIDDEN_ASM`. The scan goes by the names of directives, which it can do only in text without assembler macros: write such a macro in C (`#define` or an inline function), or write out what it expands to. Data belongs in a C array, and libraries in the `[native]` table. That scan is a safeguard, not a guarantee. With GCC, the object is assembled from the scanned text. Clang's text does not always assemble back, so Clang reads the C once, and makes both the text that is scanned and the object from that one result; the scan relies on Clang generating the same code both times and writing inline assembly into the text as it assembles it. The scan recognizes a fixed list of known directives and does not confine the compiler, assembler or linker, so `[native]` code remains trusted code, which is why it needs `NativeFFI`.

---

## 2. Separate compilation and caching

### 2.1 `.kiface` interfaces and native objects

Each dependency is compiled once into two artifacts under `target/<package>/`:

* a **`.kiface`**: the package's exported types, effects, traits and function signatures, the generic function templates clients specialize, and each function's parameter passing modes (`Owned` or `Borrowed`, taken from the back end's borrow inference, so a client calls a dependency exactly as the dependency compiled itself);
* a **native object** holding the compiled code of its non-generic functions, with a symbol manifest. It lives under `target/<package>/native/<profile>/`, where the profile covers the C compiler and its flags, sanitizers, the runtime and the root's `--release` and `--contracts` mode: a dependency is lowered under the same mode as the root, so a release binary skips a dependency's debug-only `spec` contracts as it skips the root's, and `--contracts=verify-proved` builds its own dependency objects. Each object is named by its own content (`<package>-<sha256 prefix>.o`) and never rewritten with other bytes, so concurrent builds sharing a target directory each link exactly the objects they built or verified.

A client is checked against its dependencies' `.kiface` files and never re-reads their sources. Only a narrow class of dependency functions is called through the linker: non-generic top-level functions whose compiled code does not depend on the translation unit's own numbering. Such a function takes and returns only scalars, performs no effect, allocates nothing, installs no handler, reads no global and calls only primitives and other such functions. Everything else, including generic code (`map_pair[a, b]`, `list::map`), effectful code, closures and anything that allocates, is compiled inside the client from the templates. The final executable links the client's own object, the dependency objects and the cached runtime library.

A comment-only edit refreshes the dependency's source templates and their digests, so diagnostics use current locations. Unchanged semantic interfaces let clients skip frontend work. Native objects that can embed those locations also track the exact template digests.

Objects are published atomically, and their stamp records the SHA-256 of the `.o` and its symbol manifest (and of the client object). An output that was corrupted or replaced is rebuilt, never linked. A warm rebuild (a change that leaves every hash below unchanged) also requires the package's capability set and the compiler build to be unchanged: a `.kiface` written by another `ker` executable is never reused. What clients compile against includes the set of importable modules (an empty `src/empty.ker` is still `use dep::empty`-able, so adding or removing one is never warm), `pub use` re-exports, the parameter names and default arguments of trait methods and effect operations, and whether a declaration is a `test` or an `itest`, so changing any of them is never warm.

### 2.2 Three-tier hashing

Every definition has three hashes, and each decides a different kind of rebuild:

| Tier | Covers | A change means |
|---|---|---|
| `ast_def_hash` | the definition's own syntax, including public parameter names, default arguments and trait / effect law bodies | its own code is recompiled |
| `abi_iface_hash` | its exported signature, layout and passing modes | clients must be re-checked |
| `semantic_dep_hash` | everything compiling it consumes, transitively | anything specialized from it is rebuilt |

Editing the body of a private, non-generic helper changes only its package's object: the ABI hash is unchanged, clients stay warm and only the final link is redone. Editing a private helper that an exported **generic** function calls changes the generic's `semantic_dep_hash`, so exactly the clients that specialized it rebuild, and a warm build produces the same output as a clean one.

`ker hash` prints the three tiers of every definition of a package (`--json` for the full report); `ker graph` shows the package graph in build order and each definition's dependencies, including the impl methods its trait uses run and the callees its dot-calls resolve to.

### 2.3 The hermetic test cache

`ker test` on a package caches each passing test and property under a key of fourteen fields:

```text
semantic_dep_hash  compiler_build_id  runtime_abi_hash  target_triple
backend  profile_opt_level  cc_id_and_flags_incl_sanitizers  contract_mode
caps_scope  run_env  foreign_lib_digests  fixture_digests  seed  samples
```

`caps_scope` is a digest of the directory, network-host and environment-variable scopes the root's `ker.caps` grants. `run_env` holds `KER_MEM_LIMIT_MB` and, for a native test, the working directory and the dynamic-loader variables (`DYLD_*`, `LD_LIBRARY_PATH`, `LD_PRELOAD`), since foreign code can observe them. The working directory is keyed as a path from the package root, so moving or renaming the checkout does not change it.

`ker test` runs the root package's own tests, properties and `itest`s (`src/**` and `tests/**`); a dependency's tests run only under `ker test` of that dependency, so a dependency's `itest` never runs, with its host effects, inside a client. `ker test --release` runs them under the release profile. A test whose key is unchanged is reported as `ok ... (cached)` without running. Changing anything the test's code depends on makes it run again, and so does changing the seed, the sample count, `--contracts`, `--release` or the compiler (whose build id includes a digest of the `ker` executable). The code a test depends on includes the impl methods its trait calls dispatch to, and every `impl` body of the package. Failures are never cached. `ker test --no-cache` runs everything. A test is identified by its module and its name, so two modules may each have a test called `"parses"`, but two tests, properties or `itest`s in one module may not share a name (`E_DUPLICATE`). When two modules share a name, the report names each test's source (`ok    test "parses" in pkg:app/src/a.ker`), and the replay command of a failing property adds `--in pkg:app/src/a.ker`, which runs only the tests of that source; a name that is no source of the program is `E_TEST_UNKNOWN_SOURCE`. `ker test` refuses a package with typed holes (`E_HOLE_IN_TEST`), as `ker build` does (`E_HOLE_IN_BUILD`).

Before reusing a native test pass, Ker checks the workspace's C objects and extern prototypes. Both record the non-system files the compiler reports with `-MMD`, including transitive headers from local `pkg-config` and Homebrew include directories. Their contents enter the test key. A changed typedef that conflicts with a Ker declaration triggers `E_EXTERN_SIG_MISMATCH` on warm builds too. These host-specific inputs stay out of `ker.lock`. Use a fresh target and `--no-cache` after changing system headers or installing a library in place.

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

`ker lsp` (also installed as `kerd`) speaks the Language Server Protocol over stdin and stdout: diagnostics on open and change, hover types and effects, go to definition, completion, formatting, document symbols and code actions. v1.2 adds find references, signature help (also inside a string's `{expr}` interpolation), semantic tokens, inlay hints (the inferred types of `let` bindings and the inferred effect rows of functions that leave theirs implicit), and incremental document sync. Positions are UTF-16 code units, as LSP requires, and diagnostics carry the document version they were computed for.

Go to definition and find references work on a type's name wherever the checker resolved it: in a signature (a trait method's and an effect operation's included), an alias, an annotation, a struct literal and a struct pattern.

The v1.2 server treats a workspace as untrusted input:

* **Check only.** It type- and effect-checks and never starts a process: no C compiler, `pkg-config`, test or program runs while it serves a request (`E_LSP_NO_EXEC` if any code path tries).
* **Confined to the workspace.** Only `file:` URIs with an empty or `localhost` authority are local. Disk reads, including the walk up to the nearest `ker.toml`, stay inside the roots the client named in `initialize` (`rootUri`, `workspaceFolders`). A document outside them is checked from its editor buffer only, and a package input outside them is `E_WORKSPACE_CONFINED`. An unopened module is read from a descriptor on its authorized root, re-resolving the checked path one component at a time and refusing every symlink, so a file or directory swapped for a link out of the workspace after the check is never followed. A client that sends `initializationOptions.trusted = false` grants no roots at all.
* **Bounded.** A frame header is at most 8 KiB and a body at most 16 MiB; at most 256 documents of at most 8 MiB each (64 MiB in all) are open at once. Exceeding a framing limit ends the session.
* **Versioned edits.** Code-action edits are `documentChanges` bound to the document version they were computed from, and closing a document clears its diagnostics.

The editor extensions under `editors/` run this server: `editors/vscode` for VS Code and Cursor (no npm dependencies; it reads `ker.server.path` only from user settings, never from a workspace, and looks a bare name up on the absolute `PATH` entries itself, so a `ker` inside the workspace never runs; it restarts the server once if it exits, also when it dies before answering `initialize`, and registers its features afresh after every successful start) and `editors/zed` for Zed, with the tree-sitter grammar in `editors/tree-sitter-ker`. Each has a README with install steps.

On a typed hole the code action offers the ranked candidates of **`?hole` synthesis**: terms built from the variables and functions in scope whose type and effects fit the hole. `ker check --json` lists every hole under `holes` with its expected type, allowed effects, the variables in scope and ranked `candidates`. The CLI's candidates come from the checker's own search, not the editor's: the two lists can differ, and a CLI candidate is not re-checked before it is reported. Treat it as a hint, and use the code action for fills that are checked. A fill is marked preferred (applied by an editor's auto fix) only when it is the one candidate of a search that ran to completion; otherwise every fill is offered and none is preferred.

```ker,compile_fail
fn area(w: Int, h: Int) -> Int {
  ?answer
}
```

`ker check --strict`, `ker build` and `ker test` refuse programs with holes. `ker run` runs a program up to its first hole. For both files and packages, `check`, `build` and `test` accept `--release`. Only `check`, `run`, `build` and `test` accept `--contracts`.

### 3.2 `ker doc` and `ker doc --test`

Both commands use `--target-dir DIR` or `KER_TARGET_DIR` for package build artifacts. Use `--out DIR` for the rendered documentation.

`ker doc PATH` renders the `///` documentation of a file or package as Markdown (`--format html` for HTML; `--out DIR` writes one file per module, and refuses with `E_TREE_SYMLINK` before writing anything when `DIR`, a directory leading to a relative `DIR`, or an output file is a symlink). `ker doc --test PATH` runs every fenced `ker` example in the documentation comments (or, for a `.md` file, in the Markdown) as a doctest: an example must check, its tests must pass and its `main` must run. Fences tagged `ker,ignore` are skipped and `ker,compile_fail` examples must fail to compile. An example compiles against the documented code: in a package it may `use` the package's own modules and its dependencies, and for a file the modules beside it. A Markdown file inside a package (a `ker.toml` in its directory or a parent) compiles against that package. With `--json` every outcome is a protocol-2 document on standard output, including a malformed manifest, an unreadable file or documented code that does not type-check (`ok: false`, with `phase`, `code` and `diagnostics`). A law or property that accepts no sample fails with `E_PROP_VACUOUS` (category `property`).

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

`check`, `test`, `audit`, `iface`, `query`, `hash`, `graph`, `build` (packages) and `doc --test` accept `--json` and print one JSON document on stdout. Every document carries `"protocol": 2` next to its `schema_version`, plus `tool` and `tool_version`. For `check`, `test`, `audit`, `iface`, `query`, `hash` and `graph`, a file that cannot be read still produces a document (`"code": "E_IO"`, exit 2). Each report names its input in `file` and `source_digest` (`ker audit` prints the same digest on its `source digest:` line). For a file or a binary package these are the entry file (`src/main.ker`) and the SHA-256 of its bytes; for a library package they are `pkg:NAME/<package>` and a digest of the package's content as `ker.lock` records it, so editing any of its files changes it. On a package, a failure before any source is checked (manifest, lock, `ker.caps`, `trust.ker` or a dependency's build) also produces one: `"ok": false`, `"phase": "package"`, the error's `code` and `error`, and one entry in `diagnostics`. The v1.2 reports carry `"tool_version": "1.2.0"`.

### 3.6 `ker query`

`ker query Q FILE` lists the functions whose signature fits `Q`. An effect query asks for the effects a function may perform: `! {Console}` (at least these), `exact ! {Console}` or `subset ! {Console, Rand}`. Names are read in the entry module of a file, and in a package in its root module (`src/main.ker`, or `src/lib.ker` of a library), where the package's name also names its modules: `units::Qty` and `units::qty::Qty` both work, as `use` lines spell them. An effect name stands for the effect it names there, so two effects of one name in different modules stay apart, and a row alias stands for the effects its members name in the module that declares it. Any other query is a type pattern, written as a type in that scope, with its aliases, row aliases, effect arguments and `Fin[n]` index sets, and lowered as the checker lowers a signature. A lowercase name the module does not declare is a pattern variable: `(Array[a]) -> a`. An arrow written without `!` matches any effects, while a closed row (`! {}`, `! {Console}`, or an alias of a type with one) does not match an effect-polymorphic function. An unknown type or effect name, or a type given the wrong number of arguments, is an error rather than an empty result.

---

## 4. Language additions used by the tools

### 4.1 Named and default arguments, struct field defaults

A parameter may have a default value, and a call may name its arguments. Named arguments can come in any order after the positional ones; defaults are evaluated afresh at each call that omits them. Only such a call runs the default, so a default may call its own function with the argument given (`total fn choose(x: Int = choose(5)) -> Int = x` is total), while `fn f(x: Int = f())` makes the default call itself. Hashing, `ker audit` and `trust.ker` still count what a function's defaults call as part of the function. The checks on what code runs (`@exact`, `@kernel`, whether a run or a property reaches foreign code, which devices a test opens) read the lowered program, where a callee's default runs only at a call that omits it; `@exact` and `@kernel` also count a function's own defaults, which its callers may omit. A dot-call `x.f(b: 1)` takes its parameter names and defaults from the function or trait method the receiver's type selects, and an effect operation call `h.op(...)` from the operation. A call's arguments run in the order written (a dot-call's receiver first, and a piped value before both), then the defaults it omits, in parameter order. Struct fields may have defaults too, so `Config {}` fills every field.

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

A trait can state laws. `ker test` generates one property test per law and concrete `impl`, and a failing law reports a shrunk counterexample naming the trait, the impl and the law. The name identifies the law, so two laws of one trait or effect cannot share one (`E_DUPLICATE`); laws of different traits and effects can. The test of a law is named `law Monoid[Int]::left_id`, or `law State[Int]::get_put for run_state` for an effect's; a law of a trait or effect from another module carries that module (`law dep::Monoid[Int]::left_id`), however the program imports it, and a written test that takes such a name is `E_DUPLICATE`. A law is checked once, where it is written, as a function generic over the trait's parameter: its body may use the trait's methods (and its supertraits'), and any other trait it uses on `a` (such as `Eq` for `==`) becomes something every instance must have. A body that only type-checks at one type (comparing `x: a` with `0`, say) is refused at the law (`E_LAW_NOT_GENERIC`), and an impl whose type lacks a trait the law needs is refused at the impl (`E_NO_IMPL`, naming the law). A dependency's laws are checked when the program implements its trait. `@unlawful(law, "reason")` opts one impl out of one law (`@unlawful("reason")` out of all of them); the reason is mandatory, and `ker audit` lists every opt-out. Sampling marks a law `tested`; only `proved` laws license rewrites. A sample that a law's `requires` guard rejects does not count, and a law or property that rejects every sample fails (`E_PROP_VACUOUS`) instead of passing vacuously.

The generators are bounded. An `Int` is usually within the current size (which grows to 30 over the run), with occasional edge values (0, ±1, ±2) and occasional values anywhere in ±1,000,000. `Float`s follow the same pattern. A `String` has at most 16 characters, and an `Array` at most 32 elements (and no more than the current size). A `Set`, `Dict` or `SortedDict` is exactly what its `from_array` returns for a generated array of entries, so it runs the key type's own `Ord` (a trap there fails the property), and a shrunk one is rebuilt the same way. An effect law compares its two sides' observations and handler states by structure, except that a value of a data type with a hand-written `Eq` impl that has no type parameters (`impl Eq[Version]`, `impl Eq[Box[Int]]`) is compared with that impl wherever it occurs in them. A generic impl (`impl Eq[Box[t]] where Eq[t]`) is never used there, whatever else the program compares, so the law is the stricter one. A function value compares by its code, then by its captures, each the same way. The comparison runs on the evaluator, so an impl it uses that reaches `extern "C"` code fails the law when it runs (`E_EVAL_FOREIGN`).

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

An effect can state laws about its operations, and `test laws E[T] for handler` checks a handler against them with a record/replay harness that compares results, final state and the outer trace. Every effect whose operations each resume exactly once (call-like or `ctl`) also gets two ordinary functions: `E::record(body)` runs `body` and returns its result with the transcript of `(Call, Reply)` pairs, and `E::replay(transcript, body)` runs `body` again answering each operation from the transcript. Naming them for a `cap effect` (which only a named handler can handle) or for an effect with an abortive operation (one whose result type is `Never`, directly or through an alias) or a `multi` one is an error (`E_NOT_RECORDABLE`) that names the operation. So is naming them for an effect with two operations that a transcript would show alike: `get_x` and `getX` are both `Call::GetX`.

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

The handler's setup arguments (`init` above) are generated beside the law's parameters and keep the handler's names in a counterexample; one that a law parameter also names is shown as `$handler_<name>`, a name no program can write. A sample on which the handler runs the law's body on neither side (a handler that may skip its computation) is rejected rather than passed, so a handler that never runs it fails as vacuous; when only one side runs it, the sides differ. The final handler state is compared by default, with the state type's own `Eq` impl when it has one. A handler that deliberately keeps a representation the laws should not see says so in the binding: `test laws E for h without state` compares results and output only, and `test laws E for h by obs` compares what `obs()` returns when run under the handler after each side instead of the raw state. `ker audit` lists both opt-outs next to the law (`"observe"` in `--json`).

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

`ker audit` prints a program's or package's capability manifest: which effects each function, top-level `let` and trait method with a default body (listed as `Trait.method`) may perform, with the call chain that brings each one in, the laws of every trait and effect with their status (`proved`, `tested`, `unlawful` or `unchecked`), and every `@unlawful` reason. Its header names the toolchain release (`ker 1.2.0`).

For each dependency, `ker audit` lists the capabilities and devices (`required_devices`) in its `.kiface` alongside the root's `ker.caps` grant. It shows the grant's scopes (`read_dirs`, `write_dirs`, `net_hosts`, `env_vars`, `devices`) and whether the grant pins the current digest. `--json` puts these entries under `"dependencies"` in the protocol v2 report.
