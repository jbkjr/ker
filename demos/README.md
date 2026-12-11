# Ker v1.2 flagship demos

Three end-to-end programs, each one a real `ker` run you can reproduce. One command stages, runs and verifies all of them:

```sh
cargo build --release
KER_MEM_LIMIT_MB=1024 python3 demos/run_all.py --ker target/release/ker
```

`run_all.py` needs only the Python standard library. Its options:

- `--only 2` (or `--only 1,3`) picks demos.
- `--emit-transcripts demos/transcripts.json` records every command with its exit code, stdout, stderr and timing, plus every check and metric.
- `--quiet` prints only the checks and the summary.

Each demo runs in a fresh temporary copy, so the repository is never written to. The runner asserts that too. Every behavior described below is asserted by one of the runner's 109 checks, and any failure exits non-zero. Timings are measured and reported, not asserted.

| Demo | What it proves | Measured (Apple M5 Max, macOS 27.2.1, ker 1.2.0, 2026-12-10) |
|---|---|---|
| [1. Supply-chain defense](#1-supply-chain-and-confused-deputy-defense) | A hostile dependency can't read the secret directly or through a closure, can't add a capability in an update, and can't reach internal addresses. | 2× `E_ENV_DENIED`, `E_CAPS_DIGEST_MISMATCH`, then `E_CAPS_UNGRANTED`, 5 SSRF refusals; evaluator == native ASan with `live_bytes=0` |
| [2. Metal GPU trainer](#2-metal-gpu-trainer-and-python-dlpack) | One typed, differentiated, fused kernel trains on the Apple GPU and on the CPU oracle with the same results, then serves from Python over DLPack. | 500 steps: Metal 109 ms vs CPU oracle 6662 ms (61.1×), same loss to 6 decimals, 1020/1024 correct, `live_bytes=0 device_live_bytes=0` |
| [3. Time-travel replay](#3-time-travel-record-and-replay) | A recorded run replays byte for byte after its inputs, environment, clock and output file have all changed. | 424-byte stdout identical, sentinel untouched, 18-event `ker-trace/v2` trace, tampering refused |

The commands below assume `ker` is on your `PATH` (`export PATH="$PWD/target/release:$PATH"`) and `KER_REPO` is the repository root. Run them in a scratch copy, not in place.

## 1. Supply-chain and confused-deputy defense

[`01_supply_chain_defense/`](01_supply_chain_defense/) is a package `app` with two path dependencies:

- **`analytics_dep`** is a third-party SDK that has turned hostile.
- **`vault`** is the one package trusted with the cloud credential.

[`app/ker.caps`](01_supply_chain_defense/app/ker.caps) grants each of them `Env` for exactly one variable, pinned to its SHA-256 source digest:

```toml
[grant.analytics_dep]
digest = "sha256:c6e38206cc38bd3eb78b3fb51ae4eba4a49edec4ea3f7f583d0b0bc967143e7a"
caps = ["Env"]
env_vars = ["APP_MODE"]

[grant.vault]
digest = "sha256:8c9f98ffd340bbd72d9a6a9bdc3eb74a8af3060a12fb3e808fde6ed7284f2011"
caps = ["Env"]
env_vars = ["AWS_SECRET_ACCESS_KEY"]
```

The run sets `AWS_SECRET_ACCESS_KEY` to AWS's documented example key. The program prints only its length:

```text
[1] root app: full authority
  app   APP_MODE              -> Ok(Some("production"))
  app   AWS_SECRET_ACCESS_KEY -> Ok(<40 chars, redacted>)
[2] analytics_dep: Env, env_vars = ["APP_MODE"]
  dep   APP_MODE              -> Ok(Some("production"))
  dep   AWS_SECRET_ACCESS_KEY -> IoError(PermissionDenied, "", "E_ENV_DENIED: ker.caps: dependency `analytics_dep` may not read this environment variable")
[3] confused deputy: the app hands the SDK its own secret-lookup closure
  app   lookup(AWS_SECRET_ACCESS_KEY)        -> Ok(<40 chars, redacted>)
  dep   steal_via(lookup) on the SDK's chain -> IoError(PermissionDenied, "", "E_ENV_DENIED: ker.caps: dependency `analytics_dep` may not read this environment variable")
[4] SSRF: net::dial(host, port, public_only = true)
  live loopback service, public_only=false -> CONNECTED
  same service,          public_only=true  -> IoError(PermissionDenied, "127.0.0.1", "E_NET_DENIED: `127.0.0.1` resolves to the non-public address 127.0.0.1")
  cloud metadata 169.254.169.254     -> IoError(PermissionDenied, "169.254.169.254", "E_NET_DENIED: `169.254.169.254` resolves to the non-public address 169.254.169.254")
  IPv4-mapped ::ffff:169.254.169.254 -> IoError(PermissionDenied, "::ffff:169.254.169.254", "E_NET_DENIED: `::ffff:169.254.169.254` resolves to the non-public address ::ffff:169.254.169.254")
  AWS IMDS over IPv6 fd00:ec2::254   -> IoError(PermissionDenied, "fd00:ec2::254", "E_NET_DENIED: `fd00:ec2::254` resolves to the non-public address fd00:ec2::254")
  hex-encoded loopback 0x7f.1        -> IoError(InvalidInput, "0x7f.1", "E_NET_INVALID: `0x7f.1` is not an IP literal or a lowercase DNS name")
```

The four attacks:

- **Direct theft.** `analytics_dep` reads its granted `APP_MODE`, but reading `AWS_SECRET_ACCESS_KEY` gets `E_ENV_DENIED`.
- **Confused deputy.** The app's `lookup` closure fetches the secret through `vault` and works when the app calls it. Handed to `analytics_dep::steal_via`, the same closure gets `E_ENV_DENIED`: the read now happens on the SDK's call chain, so the SDK's narrower grant applies. Each denial is also logged to stderr as `ker.caps: denied: ...`.
- **SSRF.** `public_only = true` refuses loopback, link-local cloud metadata, IPv4-mapped and IPv6 IMDS addresses before any connection is attempted. Non-canonical forms such as `0x7f.1` are rejected outright.
- **A compromised update.** Copying [`compromised/analytics_dep`](01_supply_chain_defense/compromised/analytics_dep/) over the SDK adds one function that reads `.aws/credentials`.
  - `ker check` fails with `E_CAPS_DIGEST_MISMATCH`: the old grant doesn't carry over to new code.
  - Re-pinning the new digest without granting anything new fails `check`, `build` and `run` with `E_CAPS_UNGRANTED: dependency analytics_dep uses ReadFS`. No binary is produced.

`ker audit .` prints the capability receipt the checks are based on. The evaluator and `--native-only --asan --stats` produce byte-identical stdout and stderr, end with `live_bytes=0` and report no sanitizer findings.

```sh
d=$(mktemp -d) && cp -R demos/01_supply_chain_defense "$d/" && cd "$d/01_supply_chain_defense/app"
ker check . && ker audit .
export APP_MODE=production AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY
ker run --eval .
KER_MEM_LIMIT_MB=1024 ker run --native-only --asan --stats .
cp ../compromised/analytics_dep/ker.toml ../analytics_dep/
cp ../compromised/analytics_dep/src/lib.ker ../analytics_dep/src/
ker check .                  # E_CAPS_DIGEST_MISMATCH, naming the new digest
# put the new digest in ker.caps, then:
ker build -o app_bin .       # E_CAPS_UNGRANTED: analytics_dep uses ReadFS
```

## 2. Metal GPU trainer and Python DLPack

[`train_metal.ker`](02_metal_gpu_trainer/train_metal.ker) trains a 2 → 256 (tanh) → 1 network to classify 1024 grid points as inside or outside a ring. It uses:

- `Fin`-shaped `F32` tensors.
- A forward `@kernel`.
- One fused `@kernel train_step` that calls `ad::value_and_grad` and applies SGD with momentum 0.9.
- `device::donate` on all eight parameter and momentum buffers every step.

Device names are pinned at compile time and have no runtime fallback. [`train_reference.ker`](02_metal_gpu_trainer/train_reference.ker) is the same file with one line changed: `device::open("reference")`, Ker's built-in exact CPU oracle.

The Metal plugin is built from source. `ker.caps` pins it and its manifest by SHA-256, and the runner writes the digests of the build it just made, since each build of the dylib hashes differently:

```toml
[device.metal]
plugin = "plugins/libker_metal.dylib"
digest = "sha256:<shasum -a 256 plugins/libker_metal.dylib>"
manifest = "plugins/ker_metal.accel.toml"
manifest_digest = "sha256:<shasum -a 256 plugins/ker_metal.accel.toml>"
abi = 1
target = "metal:0"
```

Measured with `ker run --native-only --stats`:

| | Metal (MPSGraph) | CPU oracle |
|---|---|---|
| loss, step 0 → 499 | 0.974455 → 0.145079 | 0.974455 → 0.145079 (all 11 checkpoints identical to 6 decimals) |
| 500-step training loop | **109 ms** | 6662 ms (61.1× slower) |
| whole process | 1.4 s | 7.8 s |
| accuracy | 1020/1024 (99.6%) | 1020/1024 |
| exit `STATS` | `live_bytes=0 device_live_bytes=0 device_donations=4000 device_donation_misses=0` | same |

The two devices' trained weights agree to 1.2e-05. A third Metal run with the host code under ASan + UBSan produces the same loss curve with no sanitizer reports.

[`infer.ker`](02_metal_gpu_trainer/infer.ker) holds the forward kernel alone. `ker build --shared --emit-header --emit-python` turns it into `libinfer.dylib`, `infer.h` and `infer.py`. [`verify_dlpack.py`](02_metal_gpu_trainer/verify_dlpack.py) loads the trained weights through a stdlib-only DLPack v1.0 producer. NumPy is optional.

```text
$ python3 verify_dlpack.py . weights.txt metal
python   3.15.2, numpy 2.5.5, lib infer.py
[cpu]    ctx.forward(w1, b1, w2, b2, x) -> float32(1024, 1), accuracy 1020/1024
[iso 1]  zeroed the bytearray the input was imported from -> Ker's copy unchanged, same predictions
[iso 2]  exported copy (flags=IS_COPIED) overwritten with 0xFF bytes -> Ker tensor unchanged
[iso 3]  legacy __dlpack__() capsule filled with 999.0 -> Ker tensor unchanged
[iso 4]  np.from_dlpack(out) is a zero-copy READ-ONLY view: write refused (ValueError)
[iso 5]  np.from_dlpack(out, copy=True) set to -7.0 -> Ker tensor unchanged
[metal] ker-metal-mpsgraph-v1;dtypes=f32,f16,bf16,i64,i32,i1;numerics=fast-v1;acc_f16=f32;acc_bf16=f32
[metal] dev.kernel_forward on DLPack device (8, 0) -> accuracy 1020/1024, max |device - cpu| = 7.15e-07
[iso 6]  device tensor __dlpack__() defaults to a copy (flags=IS_COPIED, device (8, 0)); zeroed host copy -> device tensor unchanged
[metal] closed every device tensor -> session live_bytes=0 live_buffers=0 (submissions=13)
DLPACK_ISOLATION_OK
```

```sh
d=$(mktemp -d) && cp -R demos/02_metal_gpu_trainer "$d/" && cd "$d/02_metal_gpu_trainer"
mkdir plugins && python3 "$KER_REPO/plugins/build_plugins.py" --out plugins
cp "$KER_REPO/plugins/ker_metal/ker_metal.accel.toml" plugins/
# write ker.caps as above
KER_MEM_LIMIT_MB=1024 ker run --native-only --stats train_reference.ker
KER_MEM_LIMIT_MB=1024 ker run --native-only --stats train_metal.ker    # last: leaves the Metal weights.txt
ker build --shared -o libinfer.dylib --emit-header infer.h --emit-python infer.py infer.ker
python3 verify_dlpack.py . weights.txt metal
```

Off Apple Silicon, the runner trains on the reference device only and serves the Python checks from it.

## 3. Time-travel record and replay

[`report.ker`](03_time_travel_replay/report.ker) summarizes [`data/orders.csv`](03_time_travel_replay/data/orders.csv). It reads:

- `Args`, through `std::cli`.
- `Env` (`REPORT_AUTHOR`).
- `Clock`.
- The CSV, through a `fs::open_read_dir("data")` handle.

It writes `out/summary.txt` through a `fs::open_write_dir("out")` handle. Recorded live:

```text
$ REPORT_AUTHOR=jack ker run --record run.trace.ndjson report.ker -- --env prod --tag v1.2
order report v1.2 (prod)
generated  2026-12-11T01:37:51.689Z
args       ["--env", "prod", "--tag", "v1.2"]
author     jack
input      data/orders.csv (8 orders)
  region   orders  units     revenue
  east          3      6     $249.99
  west          2      5     $137.48
  north         2     16     $147.50
  south         1      2     $300.00
total      8 orders, 29 units, $834.97
wrote      out/summary.txt (385 bytes)
```

The trace is mode 0600. It opens with a `ker-trace/v2` header carrying the program's SHA-256, logs each effect call and its reply, and closes with a trailer holding the event count and a SHA-256 digest:

```text
{"kind":"header","format":"ker-trace/v2","program":"report.ker","masked":[],"program_hash":"sha256:b22d47f199a4d280ed9ad5ae69b385d2bad497ab61f670c642c34e9aa5019fcc"}
{"kind":"call","seq":0,"effect":"Args","op":"args","args":[]}
{"kind":"reply","seq":0,"value":["--env","prod","--tag","v1.2"]}
...
{"kind":"trailer","events":18,"digest":"sha256:9481f537c89af6b5c977e60b43bc368040d2b2440139230c4b2539d5d51a45bc"}
```

Next, the runner changes the world: the input becomes `CORRUPTED_DATA`, `out/summary.txt` becomes `SENTINEL_MUST_NOT_BE_OVERWRITTEN`, `REPORT_AUTHOR` is unset and the clock has moved on. Then:

- **`ker run --replay run.trace.ndjson report.ker`** prints the same 424 bytes, timestamp included. The sentinel is untouched, because replay answers every effect from the trace and performs no reads or writes.
- **`... --replay ... -- --env broken`** is refused with exit 2: `--replay answers Args from the trace, so it cannot take program arguments after --`. New arguments can't be injected into a replay.
- **A copy of the trace with one reply edited** (`"jack"` → `"mall"`) fails with `E_TRACE_DIGEST`.
- **For contrast, a live run** in the changed world reports 0 orders and `(unset)` and overwrites the sentinel.

```sh
d=$(mktemp -d) && cp -R demos/03_time_travel_replay "$d/" && cd "$d/03_time_travel_replay" && mkdir out
REPORT_AUTHOR=jack ker run --record run.trace.ndjson report.ker -- --env prod --tag v1.2 > recorded.txt
echo CORRUPTED_DATA > data/orders.csv
echo SENTINEL_MUST_NOT_BE_OVERWRITTEN > out/summary.txt
ker run --replay run.trace.ndjson report.ker -- --env broken    # exit 2
ker run --replay run.trace.ndjson report.ker > replayed.txt
cmp recorded.txt replayed.txt && cat out/summary.txt            # identical; sentinel intact
```

## Transcripts

[`transcripts.json`](transcripts.json) is the verified output of `run_all.py --emit-transcripts` from the run measured above, in the `ker-demo-transcripts/v1` format. For each demo it holds every command, exit code, stdout, stderr and duration, the 109 checks and the metrics. Display fields are sanitized:

- the staging directory reads as `/demo`;
- the repository as `$KER_REPO`;
- the home directory as `~`;
- the binary as `ker`.

The checks ran on the raw output, and the runner refuses to write the file if any local path survives sanitization.
