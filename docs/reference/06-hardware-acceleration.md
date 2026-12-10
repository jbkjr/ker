# Ker Reference, Chapter 6: Hardware Acceleration (v1.1)

This chapter covers what v1.1 adds: scoped accelerator sessions (`std::device`), the zero-bloat C11 accelerator plugin ABI (`ker_accel_abi.h`), compile-time kernel baking and F32/F16/BF16 automatic differentiation on devices, buffer donation (`device::donate`), numerical precision contracts and synchronous 64-bit bounds guards, `ker.caps` SHA-256 plugin pinning, the verified in-place `openat(O_NOFOLLOW)` loader, `ker audit` Foreign TCB reporting, and building the Apple Silicon Metal/MPSGraph and OpenXLA PJRT plugins.

Every runnable fenced `ker` block in this chapter is a complete program using the built-in `"reference"` CPU oracle. CI checks each one with `ker fmt --check`, `ker check --strict`, `ker test` (when tests are present), and `ker run --eval` against `ker run --native-only --asan --stats` (`live_bytes=0`, `device_live_bytes=0`). Blocks marked `ker,compile_fail` are programs that the checker must reject. `ker doc --test docs/reference/06-hardware-acceleration.md` runs every `ker`, `ker,no_run`, and `ker,compile_fail` block with zero skipped and zero failed.

---

## 1. Architecture and zero-bloat plugin boundary

Ker separates device execution from the core language along a narrow, frozen C11 ABI (`runtime/ker_accel_abi.h`, ABI v1.0, magic `KERACCL1` / `0x4B45524143434C31`):

```text
  Ker program (`std::device`)
       │  baked KtDevicePin[] + KtKernelSpec[] (validated StableHLO MLIR)
       ▼
  runtime/rt_device.c   (linked ONLY when the unit uses `Device`)
       ├── "reference"  ──▶ built-in deterministic CPU StableHLO oracle (zero dlopen)
       └── pinned name  ──▶ verified openat(O_NOFOLLOW) + SHA-256 + dlopen(KerAccelV1)
                              ├── libker_metal.dylib       (Apple Silicon Metal / MPSGraph)
                              └── libker_pjrt.{dylib,so}   (OpenXLA PJRT C-API v0 adapter)
                                     └── pinned provider   (libker_pjrt_cpu_ref / CUDA / ROCm / TPU)
```

Three design boundaries hold in every build:

* **Zero bloat when unused.** A Ker program that does not use `std::device` never emits `#include "rt_device.h"`, never compiles or links `runtime/rt_device.c`, and never links `-ldl` or GPU frameworks. Inspecting a compiled non-`Device` binary with `nm` shows zero references to `kt_device_`, `dlopen`, `MTLCreateSystemDefaultDevice`, or `MPSGraph`.
* **No ambient discovery.** Neither the compiler nor the runtime reads `PATH`, `LD_LIBRARY_PATH`, `DYLD_LIBRARY_PATH`, or `KER_*` environment variables to locate accelerator libraries. Every non-`"reference"` device is selected by a literal name pinned by SHA-256 in the application root's `ker.caps` at build time and baked into a static `KtDevicePin[]` table.
* **Two execution paths, one semantics.** Under `ker run --eval`, every session runs its kernels on the host CPU tensor evaluator while still enforcing the pinned `.accel.toml` manifest (such as rejecting `F64` on `"metal"`). Under `ker run --native-only` and `ker build`, the built-in `"reference"` device executes the baked StableHLO inside `rt_device.c` without `dlopen`, and pinned devices dispatch to the verified plugin.

## 2. Sessions, capabilities, and static safety

Device access uses two effects and two types defined in the prelude:

* `effect DeviceOpen {}` — the host authority required to open an accelerator session (`device::open`). In packages, `ker.caps` grants it under `caps = ["Device"]` and restricts non-reference devices via `devices = [...]`.
* `cap effect Device {}` — opening a session with `with gpu <- device::open("...")` mints a fresh rigid session skolem `d`, a handle `gpu: Device[d]`, and the scoped capability effect `Device@d` for the rest of the block.
* `opaque type DeviceTensor[T, S, d]` — an immutable tensor resident on session `d`'s device, with element dtype `T` and static shape `S`.
* `type DeviceError` — recoverable device failure reported through `Throw[DeviceError]` (with `impl ToError[DeviceError]`):

| Constructor | Meaning |
| --- | --- |
| `Unavailable(String)` | no hardware device or plugin file available |
| `Oom(String)` | device or host bounce-buffer allocation failed |
| `DtypeUnsupported(String)` | tensor or kernel uses a dtype the device rejects (e.g. `F64` on Metal) |
| `OpUnsupported(String)` | kernel uses an operation or limit the device cannot lower |
| `Lost(String)` | closed session, donated/invalid handle, timeout, or GPU command-buffer error |
| `PluginError(String)` | loader security rejection, ABI mismatch, caps mismatch, or canary failure |

The session closes automatically when its `with` block exits—normally, on `throw`, or via runtime trap drainage—waiting for pending work and releasing every remaining `DeviceTensor` and compiled program on that session.

```ker
@kernel
total fn scale_bias(
  x: Tensor[F32, (Fin[2], Fin[3])],
  b: Tensor[F32, Fin[3]],
) -> Tensor[F32, (Fin[2], Fin[3])] {
  let bb: Tensor[F32, (Fin[2], Fin[3])] = tensor::broadcast(b)
  let two: Tensor[F32, (Fin[2], Fin[3])] = tensor::cast_f32(tensor::full(2.0))
  tensor::relu(x * two + bb)
}

fn run_session() -> Tensor[F32, (Fin[2], Fin[3])] ! {DeviceOpen, Throw[DeviceError]} {
  let x0: Tensor[F32, (Fin[2], Fin[3])] = tensor::cast_f32(tensor::from_array([1.0, -2.0, 0.5, -0.5, 3.0, -1.0]))
  let b0: Tensor[F32, Fin[3]] = tensor::cast_f32(tensor::from_array([0.5, 1.0, -0.5]))
  with gpu <- device::open("reference")
  let k = device::compile(gpu, scale_bias)
  let dx = device::to_device(gpu, x0)
  let db = device::to_device(gpu, b0)
  let dy = k(dx, db)
  device::sync(gpu)
  device::to_host(gpu, dy)
}

test "reference session runs a compiled kernel" {
  let res = handle { Ok(run_session()) } {
    throw(e) => Err(e),
  }
  assert match res {
    Ok(t) => tensor::shape(t) == [2, 3],
    Err(_) => false,
  }
}

fn main() ! {Console, DeviceOpen} {
  handle { println(show(run_session())) } {
    throw(e) => println("error: {show(e)}"),
  }
}
```

### 2.1 Static safety invariants

Every lifetime, concurrency, continuation, and reproducibility invariant is enforced at check time:

* **No skolem escape (`E_DEVICE_ESCAPE`).** Neither `Device[d]`, `DeviceTensor[T, S, d]`, nor a closure performing `Device@d` may leave the `device::open` block. Copy values back with `device::to_host(gpu, t)` before returning.
* **Thread-affine (`!Send`, `E_NOT_SEND`).** `Device[d]` and `DeviceTensor[T, S, d]` are neither `Send` nor `Data`, so they cannot cross `par_map`, `isolate::run`, or `task::spawn`.
* **One-shot scopes (`OneShot`, `E_NOT_ONESHOT`).** Because a device session closes in a `finally` handler, a `multi` effect cannot resume inside a `device::open` block.
* **No `@exact` device execution (`E_EXACT_DEVICE`).** Functions marked `@exact` promise host bit-reproducibility and cannot call device operations or carry `DeviceOpen` / `Device@d`.
* **Static device names (`E_DEVICE_NAME_DYNAMIC`) and kernels (`E_DEVICE_KERNEL_VALUE`).** `device::open` requires a string literal, and `device::compile` requires a statically named non-generic `@kernel` or `ad::grad` / `ad::value_and_grad` of a non-generic `total fn`. `device::*` operations cannot be used as first-class values (`E_DEVICE_VALUE`).

```ker,compile_fail
total fn x0() -> Tensor[F32, Fin[2]] {
  tensor::cast_f32(tensor::from_array([1.0, 2.0]))
}

fn escape_tensor() -> Int ! {DeviceOpen, Throw[DeviceError]} {
  let _t = device::open("reference", fn(gpu) { device::to_device(gpu, x0()) })
  0
}

fn main() -> Unit {}
```

```ker,compile_fail
@exact
fn exact_on_device() -> Int ! {DeviceOpen, Throw[DeviceError]} {
  with gpu <- device::open("reference")
  device::sync(gpu)
  0
}

fn main() -> Unit {}
```

```ker,compile_fail
effect Coin { multi flip() -> Bool }

fn multi_in_device() -> Int ! {Coin, DeviceOpen, Throw[DeviceError]} {
  with gpu <- device::open("reference")
  device::sync(gpu)
  if flip() { 1 } else { 0 }
}

fn main() -> Unit {}
```

```ker,compile_fail
fn send_device_handle() -> Int ! {DeviceOpen, Throw[DeviceError]} {
  with gpu <- device::open("reference")
  let _ys = par_map([1, 2], fn(i) {
    device::sync(gpu)
    i
  })
  0
}

fn main() -> Unit {}
```

## 3. Compiling kernels and AD in F32, F16, BF16, and F64

`std::device` exposes seven operations:

| Operation | Signature shape | Notes |
| --- | --- | --- |
| `device::open("name")` | `with gpu <- device::open("name")` | opens session `Device[d]` (`DeviceOpen`, `Throw[DeviceError]`, `OneShot`) |
| `device::compile(gpu, k)` | `k`: `@kernel`, `ad::grad(f)`, or `ad::value_and_grad(f)` | traces to validated StableHLO at build time; cached per session by MLIR SHA-256 |
| `device::to_device(gpu, x)` | `Tensor[T, S] -> DeviceTensor[T, S, d]` | copies host data via bounce buffer (never borrows `KtCtx` slabs) |
| `device::to_host(gpu, t)` | `DeviceTensor[T, S, d] -> Tensor[T, S]` | waits on `t`'s fence and copies to an owned host tensor |
| `device::donate(t)` | `DeviceTensor[T, S, d] -> DeviceTensor[T, S, d]` | statically checked last-use marker that transfers ownership to the next run |
| `device::sync(gpu)` | `Device[d] -> Unit` | waits for all queued device work on `gpu` |
| `device::info(gpu)` | `Device[d] -> String` | returns the verified capability string (pure in `Device@d`) |

When `device::compile` lifts a kernel signature to the device, each `Tensor[T, S]` becomes `DeviceTensor[T, S, d]`, each scalar (`Float`, `F32`, `F16`, `BF16`, `Int`, `Bool`) becomes a rank-0 `DeviceTensor[Scalar, Unit, d]`, and tuples lift componentwise.

In v1.1, `ad::grad` and `ad::value_and_grad` preserve the dtype of `F32`, `F16`, and `BF16` scalar losses without silently promoting to `F64`, so compiled reverse-mode gradients emit pure `f32`/`f16`/`bf16` StableHLO modules that run natively on accelerators without 64-bit float support.

```ker
total fn quad_f32(w: Tensor[F32, (Fin[2], Fin[2])]) -> F32 {
  let target: Tensor[F32, (Fin[2], Fin[2])] = tensor::cast_f32(tensor::from_array([1.0, 0.0, 0.0, 1.0]))
  let diff = w - target
  tensor::reduce_sum(diff * diff)
}

total fn quad_f16(w: Tensor[F16, (Fin[2], Fin[2])]) -> F16 {
  let target: Tensor[F16, (Fin[2], Fin[2])] = tensor::cast_f16(tensor::from_array([1.0, 0.0, 0.0, 1.0]))
  let diff = w - target
  tensor::reduce_sum(diff * diff)
}

total fn quad_bf16(w: Tensor[BF16, (Fin[2], Fin[2])]) -> BF16 {
  let target: Tensor[BF16, (Fin[2], Fin[2])] = tensor::cast_bf16(tensor::from_array([1.0, 0.0, 0.0, 1.0]))
  let diff = w - target
  tensor::reduce_sum(diff * diff)
}

total fn quad_f64(w: Tensor[Float, (Fin[2], Fin[2])]) -> Float {
  let target: Tensor[Float, (Fin[2], Fin[2])] = tensor::from_array([1.0, 0.0, 0.0, 1.0])
  let diff = w - target
  tensor::reduce_sum(diff * diff)
}

fn run_dtypes() ! {Console, DeviceOpen, Throw[DeviceError]} {
  let w0: Tensor[Float, (Fin[2], Fin[2])] = tensor::from_array([2.0, -1.0, 0.5, 3.0])
  with dev <- device::open("reference")
  println(device::info(dev))
  let g32 = device::compile(dev, ad::grad(quad_f32))
  let g16 = device::compile(dev, ad::grad(quad_f16))
  let gbf = device::compile(dev, ad::grad(quad_bf16))
  let g64 = device::compile(dev, ad::grad(quad_f64))
  println(show(device::to_host(dev, g32(device::to_device(dev, tensor::cast_f32(w0))))))
  println(show(device::to_host(dev, g16(device::to_device(dev, tensor::cast_f16(w0))))))
  println(show(device::to_host(dev, gbf(device::to_device(dev, tensor::cast_bf16(w0))))))
  println(show(device::to_host(dev, g64(device::to_device(dev, w0)))))
}

fn main() ! {Console, DeviceOpen} {
  handle { run_dtypes() } {
    throw(e) => println("error: {show(e)}"),
  }
}
```

A function parameterized over a session handle `Device[d]` can be compiled as library code without opening a specific device:

```ker,no_run
@kernel
total fn relu_mm(
  x: Tensor[F32, (Fin[4], Fin[4])],
  w: Tensor[F32, (Fin[4], Fin[4])],
) -> Tensor[F32, (Fin[4], Fin[4])] {
  tensor::relu(x @ w)
}

pub fn run_on_reference(
  x: Tensor[F32, (Fin[4], Fin[4])],
  w: Tensor[F32, (Fin[4], Fin[4])],
) -> Tensor[F32, (Fin[4], Fin[4])] ! {DeviceOpen, Throw[DeviceError]} {
  with dev <- device::open("reference")
  let k = device::compile(dev, relu_mm)
  device::to_host(dev, k(device::to_device(dev, x), device::to_device(dev, w)))
}
```

## 4. Buffer donation and Perceus reuse

Every compiled kernel records compile-time `KaAliasPair` metadata pairing each input with the first unused output of the same dtype and static shape. At runtime, `rt_device` passes `donate_flags[i] = 1` to the plugin whenever all five conditions hold:

1. Input `i` is listed in the kernel's alias pairs.
2. The caller transferred ownership (`owned_mask[i] = 1`, marked by `device::donate(x)`).
3. The input is uniquely owned (`rc == 1`) and has zero external DLPack pins (`external_pins == 0`).
4. The same tensor handle is not passed twice in the same kernel call.
5. Storage reuse is enabled (not `--no-reuse`).

When `donate_flags[i] == 1` and the plugin's `execute` succeeds (`KA_OK`), ownership of that device buffer moves into the plugin—for example, `libker_metal.dylib` returns the `MTLBuffer` into a fenced power-of-2 pool keyed by its command buffer's `MTLEvent` signal value, enabling hazard-free async ping-pong reuse with zero CPU stalls. On error, ownership stays with `rt_device` and is dropped cleanly.

`device::donate(x)` serves as both the ownership-transfer marker and a static last-use assertion:

* Using `x` again before reassigning it—across statements, branches, or a loop back-edge—is rejected at check time with `E_DEVICE_DONATE_NOT_LAST_USE`.
* Reassigning a `DeviceTensor` from a kernel call without donating it (`w = k(w, g)`) is legal, keeps the old buffer alive until session close, increments `device_donation_misses`, and emits the `--perf` advisory `W_DEVICE_NO_DONATE`.
* `ker run --native-only --stats` reports `device_live_bytes`, `device_donations`, and `device_donation_misses` on the `STATS label=exit` line.

```ker
total fn mse_loss(w: Tensor[F32, (Fin[2], Fin[2])]) -> F32 {
  let target: Tensor[F32, (Fin[2], Fin[2])] = tensor::cast_f32(tensor::from_array([1.0, 2.0, 3.0, 4.0]))
  let diff = w - target
  tensor::reduce_sum(diff * diff)
}

@kernel
total fn sgd_update(
  w: Tensor[F32, (Fin[2], Fin[2])],
  g: Tensor[F32, (Fin[2], Fin[2])],
) -> Tensor[F32, (Fin[2], Fin[2])] {
  let lr: Tensor[F32, (Fin[2], Fin[2])] = tensor::cast_f32(tensor::full(0.1))
  w - lr * g
}

fn train_steps() -> (F32, Tensor[F32, (Fin[2], Fin[2])]) ! {DeviceOpen, Throw[DeviceError]} {
  let w0: Tensor[F32, (Fin[2], Fin[2])] = tensor::zeros()
  with dev <- device::open("reference")
  let vg = device::compile(dev, ad::value_and_grad(mse_loss))
  let upd = device::compile(dev, sgd_update)
  var w = device::to_device(dev, w0)
  var last_loss = tensor::reduce_sum(tensor::cast_f32(tensor::from_array([0.0])))
  for i in range(0, 10) {
    let (lv, g) = vg(w)
    w = upd(device::donate(w), g)
    if i == 9 {
      last_loss = tensor::reduce_sum(device::to_host(dev, lv))
    }
  }
  (last_loss, device::to_host(dev, w))
}

fn main() ! {Console, DeviceOpen} {
  handle {
    let (loss, w) = train_steps()
    println("loss={show(loss)}")
    println(show(w))
  } {
    throw(e) => println("error: {show(e)}"),
  }
}
```

Using a donated tensor again without reassigning it is rejected statically:

```ker,compile_fail
@kernel
total fn sq(x: Tensor[F32, Fin[2]]) -> Tensor[F32, Fin[2]] {
  x * x
}

fn reuse_after_donate() -> Tensor[F32, Fin[2]] ! {DeviceOpen, Throw[DeviceError]} {
  let x0: Tensor[F32, Fin[2]] = tensor::cast_f32(tensor::from_array([1.0, 2.0]))
  with dev <- device::open("reference")
  let k = device::compile(dev, sq)
  let w = device::to_device(dev, x0)
  let _y = k(device::donate(w))
  device::to_host(dev, w)
}

fn main() -> Unit {}
```

## 5. Numerical precision contract and synchronous bounds guards

Every device advertises its numerical contract in its `.accel.toml` manifest and runtime `KerAccelV1::caps` string, which `rt_device` verifies for exact equality on open (`E_DEVICE_PLUGIN_CAPS_MISMATCH`):

| Device | `caps` numerics | Supported dtypes | F16 / BF16 accumulation |
| --- | --- | --- | --- |
| `"reference"` (built-in) | `exact-oracle` | `f64,f32,bf16,f16,i64,i32,i1` | `f64` / `f64` |
| `libker_pjrt` + `ker_pjrt_cpu_ref` | `exact-oracle` | `f64,f32,bf16,f16,i64,i32,i1` | `f64` / `f64` |
| `libker_metal.dylib` (Apple Silicon) | `fast-v1` | `f32,f16,bf16,i64,i32,i1` | `f32` / `f32` |

Key guarantees:

* **`fast-v1` F16/BF16 accumulation probe.** On Metal, reductions and matrix multiplications may reassociate, and half-precision contractions accumulate in `f32` rather than overflowing `f16` at 2048. Whenever a plugin advertises `acc_f16=f32`, `kt_device_open` runs a live dot-product probe summing 4096 ones (`1.0_f16 * 1.0_f16`) and rejects the plugin with `E_DEVICE_PLUGIN_PROTOCOL` unless the result equals `4096.0`.
* **Hard `F64` rejection on Metal.** Apple Silicon GPUs have no native `f64` execution; `libker_metal.dylib` and `ker_metal.accel.toml` omit `f64`. Attempting to compile an `F64` kernel or upload an `F64` tensor throws `DeviceError::DtypeUnsupported` identically under `--eval` (checked against the manifest) and `--native-only`.
* **Synchronous 64-bit `gather` / `scatter` bounds guard.** StableHLO clamps out-of-range gather/scatter indices rather than trapping. Ker therefore appends a trailing scalar `tensor<i1>` guard to every kernel containing `gather` or `scatter`, computed in signed 64-bit `i64` arithmetic as the conjunction `all(0 <= idx && idx < dim)`. Before returning any user output tensor, `kt_device_run` synchronously waits on the fence, checks that the guard buffer has `rank == 0` and `KA_DTYPE_BOOL`, downloads 1 byte into a `0xFF` sentinel, traps `KT_ERR_INVALID` on any byte other than `0x00`/`0x01`, and traps `KT_ERR_BOUNDS` (exit code `3`, `bounds: tensor index`) on `0x00`.
* **Mandatory `2^32 + 1` canary at `device::open`.** Every non-`"reference"` plugin must pass a live `i64` gather-guard canary during `kt_device_open` testing an in-bounds index, `-1`, `dim`, and `4294967297` (`2^32 + 1`), catching any backend that silently narrows 64-bit indices to 32 bits. Failure aborts `device::open` with `E_DEVICE_PLUGIN_PROTOCOL`.
* **Deterministic ordered `scatter_add`.** On Metal, `ker_metal` lowers Ker's single-axis `scatter_add` sequentially in index order (up to a static unroll limit of 4096 elements, above which it reports `OpUnsupported`), matching the CPU oracle on duplicate indices without floating-point atomic races.

```ker
@kernel
total fn embed_lookup(
  table: Tensor[F32, (Fin[4], Fin[2])],
  ids: Tensor[Int, Fin[3]],
) -> Tensor[F32, (Fin[3], Fin[2])] {
  tensor::gather(table, ids)
}

fn run_embed() -> Tensor[F32, (Fin[3], Fin[2])] ! {DeviceOpen, Throw[DeviceError]} {
  let table: Tensor[F32, (Fin[4], Fin[2])] = tensor::cast_f32(tensor::from_array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]))
  let ids: Tensor[Int, Fin[3]] = tensor::from_array([3, 0, 2])
  with dev <- device::open("reference")
  let k = device::compile(dev, embed_lookup)
  device::to_host(dev, k(device::to_device(dev, table), device::to_device(dev, ids)))
}

fn main() ! {Console, DeviceOpen} {
  handle { println(show(run_embed())) } {
    throw(e) => println("error: {show(e)}"),
  }
}
```

## 6. `ker.caps` pinning, verified loader, `ker audit`, and test caching

Every device other than `"reference"` must be pinned in the application root's `ker.caps` under `[device.<name>]`. Relative paths resolve against the application root; `~`, `$VAR`, and `\` are rejected (`E_CAPS_SYNTAX`).

```toml
# ker.caps — Apple Silicon Metal plugin
[device.metal]
plugin = "plugins/build/libker_metal.dylib"
digest = "sha256:<64 lowercase hex digits>"
manifest = "plugins/ker_metal/ker_metal.accel.toml"
manifest_digest = "sha256:<64 lowercase hex digits>"
abi = 1
target = "metal:0"

# ker.caps — OpenXLA PJRT adapter + pinned provider
[device.pjrt_ref]
plugin = "plugins/build/libker_pjrt.dylib"
digest = "sha256:<64 lowercase hex digits>"
manifest = "plugins/ker_pjrt/ker_pjrt_cpu_ref.accel.toml"
manifest_digest = "sha256:<64 lowercase hex digits>"
provider = "plugins/build/libker_pjrt_cpu_ref.dylib"
provider_digest = "sha256:<64 lowercase hex digits>"
abi = 1
target = "pjrt:cpu_ref"

# Granting a dependency access to a root-pinned device
[grant.trainer]
digest = "sha256:<ker.lock package digest>"
caps = ["Device"]
devices = ["metal"]
```

A dependency cannot pin its own plugin: only the root `ker.caps` declares `[device.<name>]`, and `[grant.<dep>]` must list both `caps = ["Device"]` and every non-reference device name in `devices = [...]` (`E_CAPS_UNGRANTED` otherwise).

### 6.1 Verified in-place loader (`openat(O_NOFOLLOW)`)

At compile time, `ker` verifies the plugin, manifest, and optional provider SHA-256 digests and bakes their resolved absolute paths and digests into `KtDevicePin[]`. At runtime, `kt_device_open` re-verifies every pinned file before calling `dlopen`:

1. Walks from `/` component-by-component using `openat(..., O_NOFOLLOW)` (canonicalizing only macOS's root-owned system symlinks `/tmp`, `/var`, `/etc`). Any symlink directory or file is rejected with `E_DEVICE_PLUGIN_SYMLINK`.
2. Checks `fstat` ownership (`uid == 0` or `uid == euid`) and mode bits on every traversed directory and the final regular file (rejecting group/world-writable paths with `E_DEVICE_PLUGIN_MUTABLE`, while permitting root-owned sticky temp directories such as `/private/tmp`).
3. Streams SHA-256 directly from the held open file descriptor and compares in constant time against the baked digest (`E_DEVICE_PLUGIN_DIGEST_MISMATCH`).
4. Calls `dlopen` and resolves `ker_accel_v1_entry` (and `GetPjrtApi` for a pinned PJRT provider).
5. Calls `dladdr` on the resolved symbol and `stat`s `dli_fname`, asserting `st_dev` and `st_ino` match the held open file descriptor (`E_DEVICE_PLUGIN_TOCTOU`).
6. Negotiates `KerAccelV1` (`magic`, `abi_major == 1`, `struct_size`, non-NULL vtable slots: `E_DEVICE_PLUGIN_ABI`), checks `vt.caps` against the manifest (`E_DEVICE_PLUGIN_CAPS_MISMATCH`), opens the hardware session, and runs the mandatory `i64` guard canary and F16 accumulation probe (`E_DEVICE_PLUGIN_PROTOCOL`).

### 6.2 `ker audit`, `trust.ker` ban, and test caching

* **`ker audit` (text and JSON protocol 2).** Any program that opens a device reports `device: Device (Foreign TCB, non-erasable)` (JSON: `capability: "Device"`, `tcb: "Foreign"`, `erasable: false`, `accel_abi_version: 1`), every opened device's target and SHA-256 pins, every compiled kernel's StableHLO SHA-256, and an explicit note that `system frameworks / transitive dynamic deps: unpinned`.
* **`trust.ker` ban (`E_TRUST_DEVICE`).** Device execution is a non-erasable Foreign TCB; a `trusted pure` entry in `trust.ker` cannot wrap a function that uses `std::device`.
* **Test caching vs `itest`.** A `test` reaching only `"reference"` or a deterministic `target = "pjrt:cpu_ref"` pin remains hermetic and cacheable, with `accel_abi_version=1` and the plugin/manifest/provider digests hashed into its test-cache key. A test reaching any live hardware device (such as `"metal"`) is automatically treated as an uncached `itest`.

## 7. Building and using plugins (`ker_metal` and `ker_pjrt`) and `kDLMetal` DLPack

Build all plugins deterministically with `plugins/build_plugins.py`:

```sh
python3 plugins/build_plugins.py --out /path/to/plugins
# Prints SHA-256 digests for ker.caps and verifies manifest `caps` strings:
#   libker_metal.dylib              (macOS only: Apple Silicon Metal / MPSGraph)
#   libker_pjrt.{dylib,so}          (macOS + Linux: OpenXLA PJRT C-API v0 adapter)
#   libker_pjrt_cpu_ref.{dylib,so}  (macOS + Linux: async PJRT CPU ref provider)
```

* **`plugins/ker_metal` (`libker_metal.dylib`, macOS Apple Silicon).** Lowers all 37 canonical Ker StableHLO ops to Apple `MPSGraph`, executes asynchronously on an `MTLCommandQueue` with `MTLEvent`-fenced power-of-2 buffer pooling, enforces hard `F64` rejection, and exposes `kDLMetal` DLPack v1.0 interop (`dl_tensor.data` carries the `MTLBuffer` handle directly, with `DLPACK_FLAG_BITMASK_READ_ONLY` zero-copy pinned views that block Perceus donation until the consumer runs the deleter, or `DLPACK_FLAG_BITMASK_IS_COPIED` copies).
* **`plugins/ker_pjrt` (`libker_pjrt.{dylib,so}`, macOS and Linux).** Speaks the standard OpenXLA PJRT C-API v0 (`plugins/ker_pjrt/pjrt_c_api.h`), receiving the host-verified `GetPjrtApi` symbol pointer via `KaOpenOpts::pjrt_get_api`. CI verifies the full PJRT path end-to-end against `libker_pjrt_cpu_ref`; standard OpenXLA PJRT providers for CUDA, ROCm, TPU, and CPU plug in through the same `[device.*]` `provider` + `provider_digest` pin without rebuilding Ker.

Once `ker.caps` pins `"metal"`, running on Apple Silicon GPU uses the same `ker run` / `ker build` workflow as `"reference"`:

```text
@kernel
total fn matmul_f32(
  a: Tensor[F32, (Fin[512], Fin[512])],
  b: Tensor[F32, (Fin[512], Fin[512])],
) -> Tensor[F32, (Fin[512], Fin[512])] {
  a @ b
}

// In a directory with `[device.metal]` pinned in `ker.caps`:
//   with gpu <- device::open("metal")
//   let k = device::compile(gpu, matmul_f32)
//   let c = device::to_host(gpu, k(device::to_device(gpu, a), device::to_device(gpu, b)))
```

```sh
ker audit model.ker
ker run --native-only --stats model.ker
ker build --release --opt 2 -o model model.ker
```

## 8. Error codes

Compile-time diagnostics, advisories, and runtime loader error prefixes introduced by `std::device`:

| Code | Phase | Meaning |
| --- | --- | --- |
| `E_DEVICE_ESCAPE` | check | `Device[d]`, `DeviceTensor[T, S, d]`, or a `Device@d` closure leaves its `device::open` scope |
| `E_DEVICE_NAME_DYNAMIC` | check | `device::open` argument is not a string literal |
| `E_DEVICE_KERNEL_VALUE` | check | `device::compile` kernel is generic, computed, or has unsupported parameter/result types |
| `E_DEVICE_VALUE` | check | a `device::*` operation is used as a first-class value instead of called directly |
| `E_DEVICE_DONATE_NOT_LAST_USE` | check | a tensor passed to `device::donate` is used again before being reassigned |
| `E_EXACT_DEVICE` | check | an `@exact` function performs device operations or carries `DeviceOpen` / `Device@d` |
| `E_NOT_SEND` | check | `Device[d]` or `DeviceTensor[T, S, d]` is captured across a thread boundary |
| `E_NOT_ONESHOT` | check | a `multi` effect may resume inside a `device::open` scope |
| `E_TRUST_DEVICE` | check | `trust.ker` attempts to vouch for a function using `std::device` |
| `E_DEVICE_PLUGIN_UNPINNED` | check / runtime | non-`"reference"` device is not pinned in root `ker.caps` (or granted without a pin) |
| `E_DEVICE_PLUGIN_MISSING` | check | pinned plugin, manifest, or provider file cannot be read |
| `E_DEVICE_PLUGIN_DIGEST_MISMATCH` | check / runtime | plugin or provider SHA-256 disagrees with `ker.caps` / baked pin |
| `E_DEVICE_MANIFEST_DIGEST_MISMATCH` | check / runtime | `.accel.toml` manifest SHA-256 disagrees with `ker.caps` |
| `E_DEVICE_MANIFEST_INVALID` | check | `.accel.toml` manifest is not valid UTF-8, TOML, or omits valid `dtypes` |
| `E_CAPS_UNGRANTED` | check | a dependency opens a device not granted in `[grant.<dep>]` (`caps` + `devices`) |
| `W_DEVICE_NO_DONATE` | `check --perf` | advisory: a `DeviceTensor` is replaced by a kernel call without `device::donate` |
| `E_DEVICE_PLUGIN_SYMLINK` | runtime (`PluginError`) | `openat(O_NOFOLLOW)` encountered a symlink in the plugin/provider/manifest path |
| `E_DEVICE_PLUGIN_MUTABLE` | runtime (`PluginError`) | traversed directory or plugin file is group/world-writable or untrusted owner |
| `E_DEVICE_PLUGIN_TOCTOU` | runtime (`PluginError`) | `dladdr` + `stat` `st_dev`/`st_ino` disagreed with the verified open file descriptor |
| `E_DEVICE_PLUGIN_ABI` | runtime (`PluginError`) | plugin ABI negotiation failed or left mandatory `KerAccelV1` vtable slots NULL |
| `E_DEVICE_PLUGIN_CAPS_MISMATCH` | runtime (`PluginError`) | runtime `KerAccelV1::caps` disagreed with the pinned manifest's `caps` string |
| `E_DEVICE_PLUGIN_PROTOCOL` | runtime (`PluginError`) | loader path error, missing symbol, `i64` guard canary failure, or F16 probe failure |
| `E_DEVICE_DTYPE_UNSUPPORTED` | runtime (`DtypeUnsupported`) | plugin rejected a tensor or kernel dtype (such as `F64` on Metal) |
| `KT_ERR_BOUNDS` (`exit 3`) | runtime trap | guarded `gather`/`scatter` index out of `[0, dim)` (`bounds: tensor index`) |
