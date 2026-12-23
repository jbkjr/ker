# Ker Reference, Chapter 4: Concurrency and the Standard Library (v0.6)

This chapter covers what v0.6 adds: parallel and isolated computation, shared cells, structured task groups, the network and process capabilities, recording and replaying a run, the standard-library modules you import with `use std::...`, and mutation testing with `ker mutate`.

Every fenced `ker` block in this chapter is a complete program. CI checks each one, requires canonical formatting, runs its tests, and runs its `main` on the reference evaluator and as a native binary, requiring the same output from both. `ker doc --test docs/reference/04-concurrency-and-stdlib.md` runs the same blocks as doctests.

---

## 1. Concurrency

Ker's concurrency follows from its effect system. A function with no effects in its signature cannot observe the order in which it runs, so the compiler may run it in parallel. Everything that does observe the outside world (output, files, the network, other processes) is an effect, so it shows in the signature of every function on the way to `main`, and a handler can replace it in a test.

### 1.1 `par_map`

`par_map(xs, f)` is `map(xs, f)` for a pure `f`. The native backend evaluates it on a work-stealing pool and returns the results in input order whatever the schedule. The evaluator runs it in order. Both give the same array.

```ker
fn collatz(n: Int) -> Int {
  var x = n
  var steps = 0
  while x != 1 {
    x = if x % 2 == 0 { int::quot(x, 2) } else { 3 * x + 1 }
    steps += 1
  }
  steps
}

fn main() ! Console {
  let steps = par_map([6, 7, 27, 97], collatz)
  println(show(steps))
}
```

A trap inside `f` ends the program on both backends. Contain it with `isolate::run` (section 1.2). On the native backend, inputs, captured values and results cross threads, so they must be transferable: numbers, strings, arrays, tuples, records and structs of those, and `Dict`, `SortedDict` and `Set` (deep-copied with their key order). Closures and handles (`Net`, `Process`, directories) are not transferable.

The checker enforces this with the built-in `Send` predicate. `par_map` requires `Send[a]` and `Send[b]` of its element and result types and `Send[(a) -> b ! e]` of its callback, `isolate::run` requires `Send[a]` of the result and `Send[() -> a ! e]` of the thunk, `task::spawn` and `task::spawn_finally` require `Send[a]` of the result and `Send[() -> a]` of the thunk, and `shared::new` and `shared::swap` require `Send[a]` of the value stored in a cell. Concrete types are checked directly. A continuation (`resume`), a scoped capability that is not thread-safe, a device tensor and a foreign handle are never `Send`, and neither is a type that holds one, or a function type whose effects are not thread-safe. A type parameter is `Send` only when the enclosing function says so, so generic code that calls these functions passes the obligation on to its own callers with `where Send[a]`. Without the bound, `ker check` reports `E_NOT_SEND` with the hint to add it.

A `par_map` callback and an `isolate::run` thunk must also be pure, and the call finishes only if the function does. Their signatures say both with the built-in `Pure` predicate on the function's effect row, which holds when the row has no effect but the hidden `Diverge` (it may not terminate, and it does nothing else): `par_map(xs: Array[a], f: (a) -> b ! e) -> Array[b] ! e` and `isolate::run(f: () -> a ! e) -> Result[a, TrapInfo] ! e`, both `where Pure[e]` and declared `total`. Like `map`, each call carries the `Diverge` of the function it is given, so a `total fn` may call them with a function that always finishes and not with one that may not. A helper that hands a function to `isolate::run` or `par_map` carries that function's row the same way, with nothing to write: a closure or helper whose types are inferred may not finish exactly when the function it was given may not, and it can still be used where other effects are allowed. An effect inside a lambda passed to them is `E_UNHANDLED_EFFECT` where it is performed, and a function value that performs one is `E_EFFECT_MISMATCH`. A row parameter is `Pure` only when the enclosing function says so, so a wrapper passes the obligation on with `where Pure[e]` as it does with `Send`; without the bound, `ker check` reports `E_NOT_PURE` with the hint to add it. `Pure`, like `Send`, `Data`, `OneShot` and `ThreadSafe`, is sealed: an `impl` of it is `E_SEALED_TRAIT`.

```ker
fn guarded(f: () -> a ! e) -> Result[a, TrapInfo] ! e where Pure[e], Send[a], Send[() -> a ! e] {
  isolate::run(f)
}

total fn total_of(xs: Array[Int]) -> Int {
  match guarded(fn() {
    var s = 0
    for x in xs {
      s += x
    }
    s
  }) {
    Ok(v) => v,
    Err(_) => 0,
  }
}

fn main() ! Console {
  println(show(total_of([1, 2, 3])))
}
```

A function type says nothing about what a closure captures, so the checker looks at the closure itself where it can see it. When a function asks `Send` of a parameter's type (`par_map`'s `f` under `Send[(a) -> b]`), an argument that is a lambda or a local `fn`, written in the call or bound to a local by a chain of plain `let`s, may not capture a value that is not `Send`, nor capture another such lambda or local `fn` (at any depth) that does: `ker check` reports `E_NOT_SEND` and names the captured value. The same holds for the rest of the block after `with x <- par_map(xs)`. A wrapper that hands its own callback to one of these functions gets this check for its callers only if its signature asks for it:

```ker
fn par_apply(xs: Array[a], f: (a) -> b) -> Array[b] where Send[a], Send[b], Send[(a) -> b] {
  par_map(xs, f)
}

fn main() ! Console {
  println(show(par_apply([1, 2, 3], fn(x) { x * x })))
  println(show(par_apply(["a", "bb", "ccc"], str::len)))
}
```

The checker sees into no other closure: one held in a data structure, returned by a call, taken apart by a pattern, built inside a block or an `if`, or reached through a function's parameter, a `var`, a cell or a called function's body. Such a closure is checked when it crosses to another thread. A continuation, a device tensor or a foreign handle that reaches the pool traps with `par_map: a continuation cannot cross threads (nor can a device tensor or foreign handle)` (`E_CONT_THREAD`) on both backends, one that reaches `shared::new` or `shared::swap` traps with `shared::new: the value cannot be shared` (or `shared::swap: ...`, `E_TRAP_SHARED`), and `isolate::run` returns it as `Err(TrapInfo)` with category `"internal"` and the message that the input or result cannot cross the isolate boundary. A scoped capability or a device session that crosses unused is harmless: code that uses one performs its effect, which is not thread-safe, so that code's type is not `Send`. Tasks run cooperatively on the thread of their `task::group` (section 1.4), so a task crosses no thread and nothing is checked where one starts: a closure spawned as a task that the checker lets through runs inside the task, and a continuation it resumes there is still one-shot.

The native pool starts one worker per online core, up to 64. Set the `KER_THREADS` environment variable to an integer from 1 to 64 to choose the number of workers instead: values below 1 mean 1, values above 64 mean 64, and an empty or non-integer value falls back to the core count. The worker count changes only the schedule, never a `par_map` result.

Only one map at a time can submit work to the pool. A map called on a worker, or while the pool is busy, runs sequentially on the calling thread. This lets an isolate launched by a worker finish a nested map even if every worker is waiting for an isolate. Empty maps and maps without a pool also take the sequential path.

### 1.2 `isolate::run`

`isolate::run(f)` runs the thunk `f` in a fresh isolate. On the native backend, that is its own context and thread, sharing no mutable state with the caller. A trap inside `f` is contained and returned as `Err(TrapInfo)`, and the caller carries on. This covers division by zero, an out-of-bounds index, `panic` and stack overflow. A loop that never ends is not a trap: `isolate::run(f)` finishes only if `f` does, so it carries `f`'s hidden `Diverge` (section 1.1). `TrapInfo.category` is the same on both backends: `"arithmetic"`, `"bounds"`, `"panic"`, `"stack-overflow"`, `"key"`, `"conversion"`, `"contract"` and so on. The `message` text may differ between backends.

```ker
fn ratio(a: Int, b: Int) -> Int {
  int::quot(a, b)
}

fn describe(r: Result[Int, TrapInfo]) -> String {
  match r {
    Ok(v) => "ok {v}",
    Err(t) => "trapped ({t.category})",
  }
}

fn main() ! Console {
  println(describe(isolate::run(fn() { ratio(10, 2) })))
  println(describe(isolate::run(fn() { ratio(1, 0) })))
  let xs = [1, 2, 3]
  println(describe(isolate::run(fn() { xs[5] })))
  println(describe(isolate::run(fn() {
    panic("gave up")
    0
  })))
}
```

There is no way to catch a trap within the same computation. The boundary is the isolate.

### 1.3 Shared cells

A `Shared[a]` holds one value that readers see atomically:

- `shared::new(v)` makes a cell (requires `Send[a]`).
- `shared::read(s)` returns its current value.
- `shared::swap(s, v)` installs `v` and returns the previous value, atomically (requires `Send[a]`): when several threads swap the same cell, each previous value is returned to exactly one of them.

The `Send[a]` bound is there because any thread holding the cell handle may read the value: continuations, thread-affine handles and closures that are not `Send` cannot be stored, and generic callers carry `where Send[a]`.

Every operation on a cell performs the `Sync` effect. A cell's value depends on when other code swapped it, so `Sync` marks the functions whose result can depend on the schedule. A `par_map` callback and an `isolate::run` thunk must be pure, so neither can touch a cell, and a `par_map` result never depends on how its work was scheduled. A top-level `let` cannot perform `Sync` either, so a cell is made at run time and passed to whoever needs it. `main` lists `Sync` like any other effect it allows. In a package, a dependency needs the `Sync` capability granted in `ker.caps`.

Passing or copying a handle keeps the same cell alive. A handle may travel through a worker, an isolate or another cell. A swap that would create a cycle of cell references traps before publication. For instance, if A contains B, B cannot store A until A drops its reference to B.

Native `shared::read` takes the cell lock to register a reader, pins the snapshot without a lock using read-copy-update (RCU), copies the value out and takes the cell lock again to unregister. Writers serialize on the cell. Swaps that add or remove references to other cells also lock the graph of references during cycle checking and publication. A pinned snapshot survives swaps and the loss of the last handle. Swaps and reader removal reclaim retired snapshots once no reader can still use them. The cell is freed when its last handle, transfer and registered reader are gone. The evaluator shares immutable values by reference and releases the cell with the last handle.

```ker
fn main() ! {Console, Sync} {
  let config = shared::new(("v1", 10))
  let (was, _) = shared::swap(config, ("v2", 20))
  let (name, limit) = shared::read(config)
  println("{was} -> {name} (limit {limit})")
}
```

### 1.4 Structured task groups

`task::group(body)` runs `body` as a task scope. Inside it:

- `task::spawn(work)` starts a task.
- `task::spawn_finally(work, fin)` starts one with a cleanup.
- `task::join(t)` waits for a task.
- `task::cancel(t)` cancels one that has not run yet.
- `task::yield_now()` and `task::sleep(ms)` let waiting tasks run.

Tasks run cooperatively, in a deterministic order: spawn order, at each `join`, `yield_now` and `sleep`, and at the end of the scope. No task outlives its scope: every task still waiting when `body` returns runs before `group` returns. `group` returns `body`'s value and every task's `Outcome`, in spawn order. If `body` aborts instead (an uncaught `throw`, say), the tasks still waiting never run, but the `finally` of each one spawned with `task::spawn_finally` still runs, newest first, before the abort continues. Because a cleanup must run only once, `body` may not use a `multi` effect (`group` requires `OneShot` of the effects it passes through).

A task cancelled before it runs reports `Cancelled(None)`, or `Cancelled(Some(v))` when it was spawned with a `finally` that returned `v`. `task::sleep` advances the group's virtual clock (`task::now`), so timing logic is testable and reproducible.

```ker
fn describe(o: Outcome[Int]) -> String {
  match o {
    Done(v) => "done {v}",
    InvalidTask => "invalid task",
    Cancelled(None) => "cancelled",
    Cancelled(Some(v)) => "cancelled, finally {v}",
  }
}

fn main() ! Console {
  let (sum, outcomes) = task::group(fn() {
    let a = task::spawn(fn() { 10 * 10 })
    let b = task::spawn(fn() { 7 })
    let c = task::spawn_finally(fn() { 1000 }, fn() { -1 })
    let d = task::spawn(fn() { 3 })
    task::cancel(c)
    task::cancel(d)
    task::sleep(25)
    let t = task::now()
    match (task::join(a), task::join(b)) {
      (Done(x), Done(y)) => x + y + t,
      _ => 0,
    }
  })
  println("sum {sum}")
  for o in outcomes {
    println(describe(o))
  }
}
```

A handle can escape, but its work cannot. Only the group that spawned it can use it. Joining an expired handle or joining an outer task from an inner group returns `InvalidTask` before running any work. This result never appears in the group's array. Cancelling such a handle has no effect. Use `task::try_cancel(t)` to check group membership as you cancel. It returns `false` for an invalid handle and `true` for a local one, even if it already finished.

**Migration.** Keep the opaque `Task` returned by spawn. Code that constructed or matched `Task(i)` should keep its own index alongside the handle. Use that index for comparisons, sorting and display within a group. The handle no longer exposes structural equality, ordering, formatting or arbitrary generation. Add `InvalidTask` to exhaustive `Outcome` matches. The `task::cancel` wrapper still returns `Unit`. The underlying `async_cancel` operation now returns `Bool`.

### 1.5 The network: `Net`

`Net` is a host effect with TCP operations:

- `net::listen(host, port)` and `net::port(listener)`
- `net::accept(listener)` and `net::connect(host, port)`
- `net::read(conn, max)` and `net::write(conn, data)`
- `net::close(conn)` and `net::close_listener(listener)`
- `net::dial(host, port, public_only)`, `net::read_bytes(conn, max)` and `net::write_bytes(conn, data: Bytes)` (v1.2)

Each operation returns `Result[_, IoError]`, except `port` and the two closes. For `listen` and `connect`, hosts are IP literals or `localhost`, and there is no name resolution. An IPv4 literal is four decimal numbers from 0 to 255 with no leading zeros (`010.0.0.1` is refused rather than read as octal), and an IPv6 literal may be written bare or in brackets (`::1` or `[::1]`). A handle names one socket and nothing else: closing it twice does nothing, and a closed or made-up handle fails with `E_NET_CLOSED`. Each failure has a code at the start of its message:

| Code | Meaning |
|------|---------|
| `E_NET_DENIED` | `ker.caps` does not allow the host |
| `E_NET_INVALID` | the port is out of range, or the host is not an IP literal or `localhost` |
| `E_NET_IO` | the read or write failed |
| `E_NET_CLOSED` | the handle is already closed |
| `E_NET_RESOLVE` | `net::dial`: the name does not resolve |

**`net::dial` (v1.2)** resolves a DNS name once and connects to an address it approved, so a check and the connection can never see different answers. The host is an IP literal or a lowercase LDH name (labels of 1 to 63 bytes of `[a-z0-9-]`, not starting or ending with `-`, at most 253 bytes, and a last label that is not all digits, so `0x7f.1` and `2130706433` are refused rather than read as numbers by a resolver). For a dependency, its `net_hosts` (and those of every package on its call chain, static and dynamic: Chapter 3, section 1.3) are checked before any DNS query. Every resolved address is then classified, looking through IPv4-mapped (`::ffff:0:0/96`) and NAT64 (`64:ff9b::/96`) forms. With `public_only = true`, an address in `0/8`, `10/8`, `100.64/10`, `127/8`, `169.254/16`, `172.16/12`, `192.168/16`, `224/4`, `240/4`, `::`, `::1`, `fc00::/7`, `fe80::/10` or `ff00::/8` refuses the whole dial with `E_NET_DENIED` and nothing is connected. For a restricted dependency with `public_only = false`, a non-public address must also be listed literally in `net_hosts`. `read_bytes` and `write_bytes` carry arbitrary binary data (NULs included) as `Bytes`.

Because `Net` is an effect, code that talks to the network can be tested against a handler, with no sockets at all. A handler covers every operation of `Net`, including the v1.2 `net_dial`, `net_read_bytes` and `net_write_bytes`:

```ker
/// Send `msg` and return the reply.
fn ask(port: Int, msg: String) -> Result[String, IoError] ! Net {
  match net::connect("127.0.0.1", port) {
    Err(e) => Err(e),
    Ok(c) => {
      let reply = match net::write(c, msg) {
        Ok(_) => net::read(c, 4096),
        Err(e) => Err(e),
      }
      net::close(c)
      reply
    }
  }
}

/// A fake peer that answers every message with `echo: <message>`.
fn fake_peer(body: () -> a ! {Net | e}) -> a ! e {
  handle body() state last = "" {
    net_listen(h, p) => resume(Ok(1)),
    net_port(l) => resume(4000),
    net_accept(l) => resume(Ok(2)),
    net_connect(h, p) => resume(Ok(3)),
    net_dial(h, p, public_only) => resume(Ok(3)),
    net_read(c, max) => resume(Ok("echo: {last}")),
    net_read_bytes(c, max) => resume(Ok(bytes::from_string("echo: {last}"))),
    net_write_bytes(c, data) => resume(Ok(len(data))),
    net_write(c, data) => {
      last = data
      resume(Ok(str::len(data)))
    }
    net_close(id) => resume(()),
  }
}

test "ask writes the message and returns the reply" {
  let r = fake_peer(fn() { ask(4000, "ping") })
  let ok = r == Ok("echo: ping")
  assert ok
}
```

**Capabilities.** The root package may use `Net` freely. A dependency may use it only when the root's `ker.caps` grants `Net` and lists the hosts it may reach in `net_hosts`. A pattern is an exact host or `*.suffix`, matched textually and case-insensitively (so an IPv6 host in a call must use the same spelling as its grant, e.g. `::1` or `[::1]`). Access is denied by default: a granted dependency with no `net_hosts` reaches no host. An entry is an IP address, a DNS name or `*.suffix`, with no port. A DNS label holds letters, digits and `-`, and neither starts nor ends with `-`; a name whose last label is a number (`host.123`, `host.0x1f`) is refused, since it reads as an address. A malformed entry is `E_CAPS_SYNTAX`. A connection made on a dependency's behalf, directly or by a more trusted package running its callback, must be allowed by the `net_hosts` of every restricted package on the chain (Chapter 3, section 1.3). The check runs before any socket is created, on both backends:

```toml
[grant.netlib]
digest = "sha256:..."
caps = ["Net"]
net_hosts = ["127.0.0.1"]
```

```text
$ ker run app
connected
ker.caps: denied: dependency `netlib` may connect to only `127.0.0.1` (not `10.255.255.1`)
refused: IoError(PermissionDenied, "", "E_NET_DENIED: ker.caps: dependency `netlib` may connect to only `127.0.0.1` (not `10.255.255.1`)")
```

### 1.6 Processes: `std::process`

`std::process` runs programs by argument vector, never through a shell. Building a spec uses these functions:

- `process::command(program)` starts a spec.
- `arg`, `args`, `env`, `clear_env`, `in_dir` and `with_stdin` refine it.

`process::run(spec, timeout_ms)` validates the spec, runs it and kills it after the timeout. It returns `ProcessOutput { status, stdout, stderr }` or a `ProcessError` with one of these codes:

| Code | Meaning |
|------|---------|
| `E_PROCESS_SHELL` | the program is a shell |
| `E_PROCESS_SPEC` | the program is empty or an environment name is malformed |
| `E_PROCESS_SPAWN` | the program could not start |
| `E_PROCESS_TIMEOUT` | the program ran past the timeout |

Shells (`sh`, `bash`, `zsh`, `cmd`, `powershell`, `env`, ...) are refused because they run their arguments as code; the native host also refuses them by base name ignoring case (`/bin/SH`). The program runs in its own process group. When the timeout passes, the whole group is killed, including anything the program started, and `run` returns `E_PROCESS_TIMEOUT`. That holds even after the program itself has exited, if something it started still holds its output open. Running anything performs the `process::Process` effect. A dependency needs the `Process` capability in `ker.caps` before its code may spawn anything. As with `Net`, a handler stands in for the host in tests:

```ker
use std::process

fn head_commit(dir: String) -> Result[String, String] ! {process::Process} {
  let spec = process::in_dir(process::args(process::command("git"), ["rev-parse", "HEAD"]), dir)
  match process::run(spec, 5000) {
    Ok(out) => if out.status == 0 { Ok(str::trim(out.stdout)) } else { Err(out.stderr) },
    Err(e) => Err(e.code),
  }
}

/// Answers every spawn with a fixed commit id, as `git` would.
fn fake_git(body: () -> a ! {process::Process | e}) -> a ! e {
  handle body() {
    process::spawn(spec, timeout) => resume(Ok(process::ProcessOutput { status: 0, stdout: "4f2a9c1\n", stderr: "" })),
  }
}

test "head_commit trims the output" {
  let r = fake_git(fn() { head_commit("/src/ker") })
  let ok = r == Ok("4f2a9c1")
  assert ok
}

test "a shell is refused before anything runs" {
  let r = fake_git(fn() {
    process::run(process::args(process::command("/bin/sh"), ["-c", "id"]), 1000)
  })
  let ok = match r {
    Err(e) => e.code == "E_PROCESS_SHELL",
    Ok(_) => false,
  }
  assert ok
}
```

On the native backend, `process::run` mirrors the evaluator in each of these:

- argument vector and `PATH` search
- environment ordering
- the timeout
- lossy UTF-8 decoding of the output
- the error messages

### 1.7 HTTP and HTTPS: the `ker_http` package (v1.2)

HTTP is not in the standard library. The companion package `packages/ker-http` (`ker_http`) provides an HTTP/1.1 client and a one-connection server written in Ker, with HTTPS through a small OpenSSL 3 shim in its `[native]` sources. The shim works only on in-memory buffers: every socket, DNS lookup and `net_hosts` check goes through `net::dial`, so the SSRF rules of section 1.5 and the grants of every package on the call chain (including the packages whose closures a request runs under, Chapter 3, section 1.3) apply to each request and each redirect hop. A client adds it as a path dependency in `ker.toml`:

```toml
[dependencies]
ker_http = { path = "../packages/ker-http" }
```

and grants it in `ker.caps`:

```toml
[grant.ker_http]
digest = "sha256:..."
caps = ["Net", "NativeFFI", "Foreign"]
net_hosts = ["api.example.com"]
```

Requests are written against the `Transport` effect (`dial`, `send`, `recv`, `close`). `ker_http::with_net` handles it with `Net` and the TLS shim. `ker_http::with_mock(replies, body)` handles it with scripted replies and returns the result together with what was sent on each connection, so client code is tested on the evaluator with no network:

```text
use ker_http

fn main() -> () ! {Console, Net, Foreign, Diverge} {
  let cfg = ker_http::default_config()
  match ker_http::with_net(fn() { ker_http::get("https://api.example.com/status", cfg) }) {
    Ok(resp) => println("status={resp.status} bytes={len(resp.body)}"),
    Err(err) => println("http error: {show(err)}"),
  }
}
```

The client API is `request`, `get`, `get_with_headers` and `post`, configured by a `ClientConfig`. `default_config()` sets `public_only = true`, turns redirects off, caps a body at 16 MiB and trusts the system root certificates (`ca_pem` takes a PEM bundle as `Bytes` instead). The client sets the `Host`, `Content-Length`, `Transfer-Encoding` and `Connection: close` headers itself. It sends one request per connection and reads no proxy environment variables. It rejects:

- CRLF injection
- `Transfer-Encoding` together with `Content-Length`
- duplicate or overflowing lengths
- obsolete line folding
- bare CR or LF

It also enforces the header and body limits before allocating. TLS is version 1.2 or later, with peer verification always on, SNI, and strict host-name or IP matching.

With `follow_redirects = true`, the client follows at most `max_redirects` hops (10 by default). It refuses an HTTPS-to-HTTP downgrade, drops `Authorization`, `Cookie` and `Proxy-Authorization` when the origin changes, and dials afresh for each hop. Errors are `HttpError` values (`InvalidUrl`, `SmugglingError`, `LimitExceeded`, `RedirectError`, `TlsError`, ...).

On the server side, `serve_once(listener, handler)` and `serve_raw_once` accept one plain HTTP/1.1 connection from `net::listen`. They parse the request under the same rules and write the handler's response. On top of those rules:

- an HTTP/1.1 request needs exactly one valid `Host` (two are a `SmugglingError`, a missing or malformed one a `ProtocolError`); an empty `Host` is valid, as a client sends one when the target has no authority (RFC 9112 §3.2);
- `Transfer-Encoding` in an HTTP/1.0 request, or in an HTTP/1.0 response the client reads, is a `SmugglingError`.

`serialize_response` refuses a body on a `1xx`, `204` or `304` response and writes no `Content-Length` on one; `serialize_chunked_response` refuses those statuses.

---

## 2. Recording and replaying a run

`ker run --record trace.ndjson FILE` runs `main` on the evaluator and records every host effect it performs to a trace:

| Effects | Covers |
|---------|--------|
| `Stdout`, `Stderr`, `Stdin` | the console |
| `ReadFS`, `WriteFS` | files |
| `Clock`, `Rand` | time and randomness |
| `Net`, `Process` | the network and other processes |
| `Args`, `Env` | the command line and environment variables (v1.2) |

`ker run --replay trace.ndjson FILE` runs the program again with no host access for recorded effects (live `ker.caps` scope checks and any effects explicitly passed to `--trace-mask` still run against the host). Every recorded effect is answered from the trace, so a failure reproduces bit for bit, including a trap. Both flags work on a single file and on a package (`ker run --record t.ndjson app/`).

```text
$ ker run --record t.ndjson roll.ker
roll 407386 at 1796829070809
$ ker run --replay t.ndjson roll.ker
roll 407386 at 1796829070809
```

A trace is canonical NDJSON:

- a header naming the format (`ker-trace/v2`; `ker-trace/v1` traces still replay), the program and the masked effects
- one line per call and one per reply
- a trailer carrying the SHA-256 of everything before it

Floats are stored as their IEEE-754 bits. Replay is strict and stops at the first problem:

| Error | Cause |
|-------|-------|
| `E_TRACE_DIGEST` | the trace was edited or truncated, so its digest does not match |
| `E_REPLAY_MISMATCH` | the run asked for something other than the next recorded call; the error names the call number, what was recorded and what was asked |
| `E_REPLAY_UNCONSUMED` | the run ended with recorded calls left over |

`--trace-mask Clock,Rand` leaves effects outside the trace. A masked effect is passed to the live host while recording, is never written to the trace, and is served live again on replay. A trace that contains an event for a masked effect is refused, so a trace can neither observe nor inject an answer for a masked effect. A replay needs the same `--trace-mask` the recording used (`ker run --replay t.ndjson --trace-mask Clock,Rand FILE`): the mask decides which effects reach the live host, so it comes from the command line, never from the trace file, and a replay whose mask differs from the trace's is refused. Recording and replay run on the evaluator: `--record` and `--replay` cannot be combined with the native-only options.

A trace records the exact replies of `Args` and `Env`, so a replay sees the recorded command line and environment whatever the live ones are; `--replay` therefore takes no program arguments after `--` (exit 2). Trace files are created with mode `0600`. `ker.caps` grant checks run live before a replayed answer is used, so a grant revoked since the recording fails closed. An operation `ker.caps` denied (a file, directory, host or environment variable) is refused before it reaches the host, so it is never written to a trace or answered from one. A masked `Args` or `Env` is refused on replay (`E_REPLAY_MASKED`) rather than read live.

---

## 3. The standard library

`use std::<module>` loads a module of the standard library, written in Ker and embedded in the compiler. Imports work in single files, packages, `ker test`, `ker doc --test`, the REPL and the language server. Programs that use these modules run the same on both backends.

| Module | Contents |
|--------|----------|
| `std::bigint` | arbitrary-precision integers: `from_int`, `parse`, `add`, `sub`, `mul`, `div_rem`, `pow`, `compare`, `sort_numeric`, `to_string` |
| `std::regex` | linear-time regular expressions (Thompson NFA, PikeVM): `compile`, `is_match`, `find`, `find_all`, `captures`, `replace_all` |
| `std::arena` | `Arena[t]` with generational `Id[t]` handles for graphs and cyclic structures |
| `std::csv` | RFC 4180 parsing (streaming `feed` / `finish`) and writing (`format_record`, `try_format_record`) |
| `std::json` | `parse`, `format`, `format_strict` and typed decoders (`as_int`, `field`, ...) with error paths |
| `std::bytes` | fixed-width integer and float packing (`pack_int`, `unpack_float`, ...) in either byte order |
| `std::fs` | path algebra (`normalize`, `join_within`, `extension`, ...) and text-file helpers; the directory capabilities `fs::open_read_dir` and `fs::open_write_dir` are built in |
| `std::time` | `Instant`, `Duration`, ISO 8601 / RFC 3339 formatting and parsing |
| `std::process` | argv-only processes (section 1.6) |
| `std::cli` | declarative command-line parsing with generated help; `parse_args` reads the program's own arguments (`Args`), and `with_args` / `with_env` fake them in tests |

`fs::open_read_dir(root, fn(dir) { ... })` and `fs::open_write_dir` open a directory handle that lives only for its callback. Call them directly, or write `with dir <- fs::open_read_dir(root)`; taking one as a value (storing it, passing it, calling it through a variable) is `E_DIR_CAP_VALUE`.

Use `bigint::compare(a, b)` for numeric comparison (−1, 0, 1) and `bigint::sort_numeric(xs)` for ascending numeric order. For example, `bigint::sort_numeric(map([1, 1000000000, -2], bigint::from_int))` puts −2 first. Generic `sort` and comparison operators use structural order on `BigInt`, comparing the sign flag and then the array of base-10⁹ limbs starting at the least significant limb. This puts 1000000000 before 1.

CSV delimiters must be one Unicode scalar other than double quote, CR or LF. For a delimiter supplied at runtime, `csv::try_format_record` and `csv::try_quote_field` return a `CsvError` on invalid input, as do `csv::parse_with` and `csv::finish`. The string-returning `csv::format_record` and `csv::quote_field` trap on invalid delimiters. Each `feed` call materializes a chunk’s characters and a batch of completed records. `fold_records` takes an array of chunks and also retains its accumulator.

JSON integer tokens must fit a signed 64-bit `Int` (−9223372036854775808 through 9223372036854775807). Overflow gives `E_JSON_NUMBER`. A decimal point or exponent makes a token a float, so `json::as_int` rejects `1.0` and `1e0` with `E_DECODE_TYPE`. The generated `SInt` schema includes both bounds. JSON Schema alone cannot distinguish these spellings from `1`.

`json::parse` rejects repeated keys in an object. `json::format` preserves all fields in order, including duplicates. Use `json::format_strict` to reject duplicates with `E_JSON_DUPLICATE_KEY` at any nesting level. Separate objects may reuse a key.

**Migration.** Encode unsigned IDs larger than `Int` as decimal strings to preserve every digit. Earlier versions silently rounded some of these IDs to floats. For CSV, replace multi-character separators such as `", "` with a single scalar such as `","`. Use the `try_` writers if the caller supplies the separator.

In the evaluator, strict duplicate checking can take quadratic time in the number of keys in one object. For large objects that require strict checking, prefer native execution.

```ker
use std::bigint
use std::json
use std::regex
use std::time

fn factorial(n: Int) -> bigint::BigInt {
  var acc = bigint::from_int(1)
  var k = 2
  while k <= n {
    acc = bigint::mul(acc, bigint::from_int(k))
    k += 1
  }
  acc
}

fn main() ! Console {
  println(bigint::to_string(factorial(25)))
  match json::parse("{{\"name\": \"ker\", \"version\": 6}}") {
    Ok(doc) => {
      match json::field(doc, "version", json::as_int) {
        Ok(v) => println("version {v}"),
        Err(e) => println("bad document"),
      }
    }
    Err(e) => println("not JSON"),
  }
  match regex::compile("(\\w+)@(\\w+)") {
    Ok(re) => println(regex::replace_all(re, "ann@x bob@y", "$2:$1")),
    Err(e) => println("bad pattern"),
  }
  match time::parse_iso8601("2026-12-09T03:30:00-07:00") {
    Some(t) => println(time::format_iso8601(t)),
    None => println("bad timestamp"),
  }
}
```

---

## 4. Mutation testing: `ker mutate`

`ker mutate <file|package>` checks how well the tests pin down the code. It makes small changes to the program one at a time and reruns the tests after each change. The changes are mutants:

- flipping a comparison
- swapping `and` and `or`
- moving a boundary literal by one
- negating a branch

A mutant is *killed* when a test fails or times out, *survives* when every test still passes, and is *unviable* when it no longer type-checks. The report lists every survivor with its position. Each survivor is either a missing test or code that does not affect behaviour.

```text
$ ker mutate src/stdlib/ker/time.ker
mutate: src/stdlib/ker/time.ker: 233 mutants: 212 killed (6 by timeout), 0 survived, 21 unviable
kill rate: 100.0% (212/212)
```

| Option | Effect |
|--------|--------|
| `--json` | prints the report in the tool protocol (protocol 2, `tool_version` 1.2.0) |
| `--min-kill N` | fails when the kill rate is below N percent |
| `--timeout SECS` | bounds each test run |
| `--list` | shows the mutants without running anything |

Every module of the standard library is held to at least 80% under `ker mutate`.

---

## 5. Backend notes

- What crosses into a native `par_map` or `isolate::run` must be transferable (section 1.1). `Dict`, `SortedDict` and `Set` are, and arrive as deep copies.
- Top-level `let` values are computed once per run, also on the native backend: `par_map` workers and isolates read the program's values rather than computing their own.
- Native `Dict`, `SortedDict` and `Set` have fast paths for scalar keys and values (`Int`, `Float`, `Bool`, `String` and `Bytes`). Other instantiations (tuple or record keys, say) use the generic prelude implementation, with the same results.
- `TrapInfo.category` is identical on both backends; `TrapInfo.message` may differ.
- `--stats` and `runtime_stats::report` include live `shared_cells` and `snapshot_bytes`. These gauges survive a counter reset. Native counts are runtime-wide. Snapshot bytes include current and retired snapshot records, their handle lists and live allocations on their private heaps. `live_bytes` covers only the reporting context. The evaluator reports logical value slots and string, byte and tensor payloads per snapshot, counting shared backing data once within a snapshot. Neither measure includes allocator reserves or predicts process memory.
- Task groups are deterministic and cooperative, so their output is identical on both backends.
- `Net` and `Process` handles on the native backend are process-wide. A native `Net` handle is a random 63-bit token, so it reveals nothing about other sockets and cannot be guessed. A socket is closed when the context that opened it traps, and when `main` returns.
- `--record` and `--replay` run on the evaluator.
