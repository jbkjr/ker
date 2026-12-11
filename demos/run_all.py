"""Run and verify the Ker v1.2 flagship demos, and export their transcripts.

usage: python3 demos/run_all.py [--ker PATH] [--only 1|2|3[,...]]
                                [--emit-transcripts PATH] [--quiet]

Each demo runs in its own fresh temporary staging directory, so the git tree
is never touched. Every number in the output comes from running `ker` (and,
for demo 2, the Metal plugin and Python) on this machine; every claim the
demos make is an assertion here, and the run exits non-zero if any fails.

  1  Supply-chain and confused-deputy defense (ker.caps, Env scopes, SSRF)
  2  Apple Silicon Metal GPU trainer + live Python DLPack handoff
  3  Deterministic time-travel record and replay

--emit-transcripts writes every command, its exit code, stdout, stderr and
timing, plus each demo's checks and metrics, as JSON. Display fields are
sanitized: the staging directory reads as /demo, the repository as
$KER_REPO, the home directory as `~`, and the ker binary as `ker`.
Verification always uses the raw, unsanitized output.

Only the Python standard library is required. Demo 2 runs on the GPU when the
host is Apple Silicon macOS; elsewhere it runs on the built-in "reference"
CPU oracle and reports the Metal steps as skipped.
"""

import argparse
import datetime
import difflib
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEMOS = Path(__file__).resolve().parent
REPO = DEMOS.parent

# AWS's documented example secret key: a well-known fake, never a credential.
FAKE_SECRET = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"

SANITIZER_MARKERS = ("AddressSanitizer", "UndefinedBehaviorSanitizer", "LeakSanitizer", "runtime error:")
ASAN_ENV = {
    "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1:abort_on_error=0",
    "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
}
DEMO_VARS = {"APP_MODE", "AWS_SECRET_ACCESS_KEY", "REPORT_AUTHOR", "ASAN_OPTIONS", "UBSAN_OPTIONS"}
MEM_LIMIT = "1024"


class CheckFailed(Exception):
    pass


class Result:
    def __init__(self, code, out_b, err_b, ms):
        self.code = code
        self.out_b = out_b
        self.err_b = err_b
        self.stdout = out_b.decode("utf-8", "replace")
        self.stderr = err_b.decode("utf-8", "replace")
        self.ms = ms


class Demo:
    def __init__(self, num, slug, title):
        self.num = num
        self.slug = slug
        self.title = title
        self.steps = []
        self.checks = []
        self.metrics = {}
        self.passed = None
        self.error = None
        self.skipped = []
        self.clean = str  # replaced by the runner's sanitizer before the demo runs

    def check(self, name, ok, detail=""):
        name, detail = self.clean(name), self.clean(detail)
        self.checks.append({"check": name, "ok": bool(ok), "detail": detail})
        banner(f"    {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))
        if not ok:
            raise CheckFailed(f"{name}: {detail}" if detail else name)

    def to_json(self):
        return {
            "demo": self.num,
            "slug": self.slug,
            "title": self.title,
            "passed": self.passed,
            "error": self.error,
            "skipped": self.skipped,
            "metrics": self.metrics,
            "checks": self.checks,
            "steps": self.steps,
        }


QUIET = False


def say(text=""):
    if not QUIET:
        print(text, flush=True)


def banner(text):
    print(text, flush=True)


class Runner:
    def __init__(self, ker, stage_root):
        self.ker = ker
        self.stage_root = stage_root
        home = str(Path.home())
        subs = [
            (os.path.realpath(stage_root), "/demo"),
            (str(stage_root), "/demo"),
            (str(ker), "ker"),
            (os.path.realpath(ker), "ker"),
            (str(REPO), "$KER_REPO"),
            (sys.executable, "python3"),
            (home, "~"),
        ]
        # Longest first, so a path is replaced before any of its prefixes.
        self.subs = sorted({(a, b) for a, b in subs if a}, key=lambda p: -len(p[0]))

    def clean(self, text):
        for a, b in self.subs:
            text = text.replace(a, b)
        return re.sub(r"/Users/[^/\s\"']+", "~", text)

    def stage(self, name):
        dst = self.stage_root / name
        shutil.copytree(DEMOS / name, dst)
        return dst

    def env(self, extra=None, asan=False):
        env = {k: v for k, v in os.environ.items() if not k.startswith("KER_") and k not in DEMO_VARS}
        env["KER_MEM_LIMIT_MB"] = MEM_LIMIT
        if asan:
            env.update(ASAN_ENV)
        env.update(extra or {})
        return env

    def display(self, argv, extra):
        words = []
        for k, v in (extra or {}).items():
            words.append(f"{k}={v}")
        for a in argv:
            a = self.clean(str(a))
            words.append(a if a and re.fullmatch(r"[\w@%+=:,./<>$-]+", a) else "'" + a.replace("'", "'\\''") + "'")
        return " ".join(words)

    def run(self, demo, title, argv, cwd, extra=None, asan=False, expect=None, note=None):
        argv = [str(a) for a in argv]
        t0 = time.perf_counter()
        p = subprocess.run(argv, cwd=str(cwd), env=self.env(extra, asan), capture_output=True, timeout=900, check=False)
        ms = round((time.perf_counter() - t0) * 1000)
        r = Result(p.returncode, p.stdout, p.stderr, ms)
        step = {
            "kind": "command",
            "title": title,
            "cwd": self.clean(str(cwd)),
            "command": self.display(argv, extra),
            "env": {"KER_MEM_LIMIT_MB": MEM_LIMIT, **(ASAN_ENV if asan else {}), **(extra or {})},
            "exit_code": r.code,
            "duration_ms": ms,
            "stdout": self.clean(r.stdout),
            "stderr": self.clean(r.stderr),
        }
        if note:
            step["note"] = note
        demo.steps.append(step)
        say(f"\n  -- {title}")
        say(f"  {step['cwd']}$ {step['command']}")
        for line in step["stdout"].splitlines():
            say(f"  | {line}")
        for line in step["stderr"].splitlines():
            say(f"  ! {line}")
        say(f"  [exit {r.code}, {ms} ms]")
        if expect is not None:
            demo.check(f"`{step['command']}` exits {expect}", r.code == expect, f"got {r.code}")
        return r

    def show(self, demo, title, text, note=None):
        """Record a file's real contents (or a real diff / excerpt) as a step."""
        step = {"kind": "file", "title": title, "content": self.clean(text)}
        if note:
            step["note"] = note
        demo.steps.append(step)
        say(f"\n  -- {title}")
        for line in step["content"].splitlines():
            say(f"  | {line}")


def program_output(stdout):
    return "".join(line + "\n" for line in stdout.splitlines() if not line.startswith("STATS "))


def exit_stats(stdout):
    line = next((l for l in stdout.splitlines() if l.startswith("STATS label=exit ")), None)
    if line is None:
        return {}
    return {k: int(v) for k, v in (kv.split("=", 1) for kv in line.split()[2:] if "=" in kv)}


def no_sanitizer_report(text):
    return not any(m in text for m in SANITIZER_MARKERS)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fmt_check(r, d, root, files):
    for f in files:
        r.run(d, f"canonical formatting: {f}", [r.ker, "fmt", "--check", f], root, expect=0)


def line_with(text, prefix):
    return next((l for l in text.splitlines() if l.startswith(prefix)), "")


# ---------------------------------------------------------------------------
# Demo 1: supply-chain and confused-deputy defense


def demo1(r, d):
    stage = r.stage("01_supply_chain_defense")
    app = stage / "app"
    env = {"APP_MODE": "production", "AWS_SECRET_ACCESS_KEY": FAKE_SECRET}
    fmt_check(r, d, stage, ["app/src/main.ker", "analytics_dep/src/lib.ker", "vault/src/lib.ker", "compromised/analytics_dep/src/lib.ker"])

    r.show(d, "app/ker.caps: the only authority third-party code gets", (app / "ker.caps").read_text())
    r.run(d, "type-check the app and both dependencies", [r.ker, "check", "."], app, expect=0)

    audit = r.run(d, "ker audit: the compiler-verified capability receipt", [r.ker, "audit", "."], app, expect=0)
    d.check("audit: the program needs exactly Env, Net and the console", "program (main) needs: Env, Net, Stderr, Stdin, Stdout\n" in audit.stdout)
    d.check("audit: main's leaf sinks are env_var, the net calls and println", "leaf sinks: Env.env_var, Net.net_close, Net.net_dial, Net.net_listen, Net.net_port, Stdout.println\n" in audit.stdout)
    d.check("audit: steal_via's Env comes from its closure argument", "Env: steal_via -> (effect from a function argument or handler)" in audit.stdout)
    d.check("audit: analytics_dep requires Env and is granted Env", re.search(r"analytics_dep 0\.1\.0\n\s+requires: Env\n\s+granted:  Env", audit.stdout) is not None)
    d.check("audit: vault requires Env and is granted Env", re.search(r"vault 0\.1\.0\n\s+requires: Env\n\s+granted:  Env", audit.stdout) is not None)

    aj = subprocess.run([r.ker, "audit", "--json", "."], cwd=app, env=r.env(), capture_output=True, check=True)
    deps = json.loads(aj.stdout)["dependencies"]
    r.show(d, "ker audit --json . (dependencies excerpt)", json.dumps(deps, indent=2), note="excerpt of real `ker audit --json` output")
    for dep in deps:
        d.check(f"audit --json: {dep['name']} grant pins its current digest", dep["grant_digest_current"] is True and dep["granted"] == ["Env"], json.dumps(dep))
    d.metrics["dependency_digests"] = {dep["name"]: dep["digest"] for dep in deps}

    ev = r.run(d, "run on the evaluator (APP_MODE and the secret are set)", [r.ker, "run", "--eval", "."], app, env, expect=0)
    out = ev.stdout
    denied = "E_ENV_DENIED: ker.caps: dependency `analytics_dep` may not read this environment variable"
    d.check("root app reads APP_MODE", 'app   APP_MODE              -> Ok(Some("production"))' in out)
    d.check("root app reads AWS_SECRET_ACCESS_KEY (through vault)", "app   AWS_SECRET_ACCESS_KEY -> Ok(<40 chars, redacted>)" in out)
    d.check("analytics_dep reads its granted APP_MODE", 'dep   APP_MODE              -> Ok(Some("production"))' in out)
    d.check("analytics_dep's direct secret read: E_ENV_DENIED", denied in line_with(out, "  dep   AWS_SECRET_ACCESS_KEY"))
    d.check("the app's own lookup closure works for the app", "app   lookup(AWS_SECRET_ACCESS_KEY)        -> Ok(<40 chars, redacted>)" in out)
    d.check("the same closure called by analytics_dep: E_ENV_DENIED (confused deputy)", denied in line_with(out, "  dep   steal_via(lookup)"))
    d.check("stderr logs both denials", ev.stderr.count("ker.caps: denied: dependency `analytics_dep` may not read environment variable `AWS_SECRET_ACCESS_KEY`") == 2)
    d.check("SSRF: the live loopback service is reachable with public_only=false", line_with(out, "  live loopback service").endswith("-> CONNECTED"))
    ssrf = {
        "  same service,          public_only=true": "E_NET_DENIED: `127.0.0.1` resolves to the non-public address 127.0.0.1",
        "  cloud metadata 169.254.169.254": "E_NET_DENIED: `169.254.169.254` resolves to the non-public address 169.254.169.254",
        "  IPv4-mapped ::ffff:169.254.169.254": "E_NET_DENIED: `::ffff:169.254.169.254` resolves to the non-public address ::ffff:169.254.169.254",
        "  AWS IMDS over IPv6 fd00:ec2::254": "E_NET_DENIED: `fd00:ec2::254` resolves to the non-public address fd00:ec2::254",
        "  hex-encoded loopback 0x7f.1": "E_NET_INVALID: `0x7f.1` is not an IP literal or a lowercase DNS name",
    }
    for prefix, want in ssrf.items():
        d.check(f"SSRF refused before connecting: {prefix.strip()}", want in line_with(out, prefix))

    nat = r.run(d, "run natively under AddressSanitizer + UBSan", [r.ker, "run", "--native-only", "--asan", "--stats", "."], app, env, asan=True, expect=0)
    stats = exit_stats(nat.stdout)
    d.check("native output is byte-identical to the evaluator's", program_output(nat.stdout) == ev.stdout)
    d.check("native stderr (denial log) matches the evaluator's", nat.stderr == ev.stderr)
    d.check("native heap empty at exit: live_bytes=0", stats.get("live_bytes") == 0, str(stats))
    d.check("no sanitizer reports", no_sanitizer_report(nat.stderr))
    d.check("the secret's value never reached stdout or stderr", all(FAKE_SECRET not in s for s in (ev.stdout, ev.stderr, nat.stdout, nat.stderr)))

    # Attack 1: a compromised release of analytics_dep.
    clean_lib = (stage / "analytics_dep/src/lib.ker").read_text()
    bad_lib = (stage / "compromised/analytics_dep/src/lib.ker").read_text()
    shutil.copy2(stage / "compromised/analytics_dep/ker.toml", stage / "analytics_dep/ker.toml")
    shutil.copy2(stage / "compromised/analytics_dep/src/lib.ker", stage / "analytics_dep/src/lib.ker")
    diff = "".join(difflib.unified_diff(clean_lib.splitlines(True), bad_lib.splitlines(True), "analytics_dep 0.1.0/src/lib.ker", "analytics_dep 0.1.1/src/lib.ker"))
    r.show(d, "a compromised analytics_dep 0.1.1 lands (diff vs 0.1.0)", diff)
    c1 = r.run(d, "check after the update", [r.ker, "check", "."], app, expect=1)
    d.check("the old grant does not carry over: E_CAPS_DIGEST_MISMATCH", "error[E_CAPS_DIGEST_MISMATCH]: the ker.caps grant for `analytics_dep` pins" in c1.stderr)
    m = re.search(r"is now (sha256:[0-9a-f]{64})", c1.stderr)
    d.check("the error names the new digest", m is not None)
    old_caps = (app / "ker.caps").read_text()
    old_digest = d.metrics["dependency_digests"]["analytics_dep"]
    new_caps = old_caps.replace(old_digest, m.group(1))
    (app / "ker.caps").write_text(new_caps)
    r.show(d, "the developer re-pins the new digest, granting nothing new", "".join(difflib.unified_diff(old_caps.splitlines(True), new_caps.splitlines(True), "ker.caps", "ker.caps")))
    b = r.run(d, "build after re-pinning", [r.ker, "build", "-o", "app_bin", "."], app, expect=1)
    d.check("blocked at compile time: E_CAPS_UNGRANTED (ReadFS)", "error[E_CAPS_UNGRANTED]: dependency `analytics_dep` uses `ReadFS`, which ker.caps does not grant" in b.stderr)
    d.check("no binary was produced", not (app / "app_bin").exists())
    rr = r.run(d, "run after re-pinning", [r.ker, "run", "--native-only", "."], app, env, expect=1)
    d.check("nothing ran: empty stdout, same E_CAPS_UNGRANTED", rr.stdout == "" and "E_CAPS_UNGRANTED" in rr.stderr)

    d.metrics.update({
        "eval_equals_native_asan": True,
        "native_live_bytes": stats.get("live_bytes"),
        "native_allocs": stats.get("allocs"),
        "blocked": {
            "compromised_update_check": "E_CAPS_DIGEST_MISMATCH",
            "compromised_update_after_repin": "E_CAPS_UNGRANTED (ReadFS)",
            "direct_secret_read": "E_ENV_DENIED",
            "confused_deputy_closure": "E_ENV_DENIED",
            "ssrf_refused": 5,
        },
        "eval_run_ms": ev.ms,
        "native_asan_run_ms": nat.ms,
    })


# ---------------------------------------------------------------------------
# Demo 2: Metal GPU trainer + Python DLPack


def parse_training(stdout):
    losses = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"^step\s+(\d+)\s+loss ([0-9.]+)$", stdout, re.MULTILINE)}
    ms = re.search(r"^trained\s+500 steps in (\d+) ms$", stdout, re.MULTILINE)
    acc = re.search(r"^accuracy (\d+)/1024", stdout, re.MULTILINE)
    return {
        "device_info": line_with(stdout, "device   ")[len("device   "):],
        "losses": losses,
        "train_ms": int(ms.group(1)) if ms else None,
        "accuracy": int(acc.group(1)) if acc else None,
        "stats": exit_stats(stdout),
    }


def load_weights(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        name, _count, *vals = line.split()
        out[name] = [float(v) for v in vals]
    return out


def check_training(d, label, t):
    first, last = t["losses"].get(0), t["losses"].get(499)
    d.check(f"{label}: 11 loss checkpoints from step 0 to 499", len(t["losses"]) == 11 and first is not None and last is not None)
    d.check(f"{label}: loss converges ({first} -> {last})", last < 0.2 and last < first / 4)
    d.check(f"{label}: loss decreases at every checkpoint", all(a > b for a, b in zip(list(t["losses"].values()), list(t["losses"].values())[1:])))
    d.check(f"{label}: accuracy >= 1000/1024", (t["accuracy"] or 0) >= 1000, str(t["accuracy"]))
    d.check(f"{label}: live_bytes=0 and device_live_bytes=0 at exit", t["stats"].get("live_bytes") == 0 and t["stats"].get("device_live_bytes") == 0, str(t["stats"]))
    d.check(f"{label}: every step donated all 8 parameter/momentum buffers (4000 donations, 0 misses)", t["stats"].get("device_donations") == 4000 and t["stats"].get("device_donation_misses") == 0, str(t["stats"]))


def demo2(r, d):
    stage = r.stage("02_metal_gpu_trainer")
    ext = "dylib" if sys.platform == "darwin" else "so"
    fmt_check(r, d, stage, ["train_metal.ker", "train_reference.ker", "infer.ker"])

    a = (stage / "train_metal.ker").read_text().splitlines(True)
    b = (stage / "train_reference.ker").read_text().splitlines(True)
    diff = list(difflib.unified_diff(a, b, "train_metal.ker", "train_reference.ker", n=0))
    r.show(d, "train_metal.ker vs train_reference.ker", "".join(diff))
    changed = [l.rstrip("\n") for l in diff if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    d.check("the two trainers differ in exactly one line: the device name", changed == ['-  with dev <- device::open("metal")', '+  with dev <- device::open("reference")'], repr(changed))

    metal = sys.platform == "darwin" and platform.machine() == "arm64"
    if metal:
        plugins = stage / "plugins"
        plugins.mkdir()
        pb = r.run(d, "build the Metal plugin from source", [sys.executable, REPO / "plugins/build_plugins.py", "--out", plugins], stage, expect=0)
        shutil.copy2(REPO / "plugins/ker_metal/ker_metal.accel.toml", plugins / "ker_metal.accel.toml")
        dig = sha256(plugins / "libker_metal.dylib")
        mdig = sha256(plugins / "ker_metal.accel.toml")
        printed = re.search(r"^PLUGIN ker_metal \S+/libker_metal\.dylib sha256:([0-9a-f]{64})$", pb.stdout, re.MULTILINE)
        d.check("the plugin digest printed by the build matches the bytes on disk", printed is not None and printed.group(1) == dig, printed.group(0) if printed else "no PLUGIN ker_metal line")
        caps = (
            "# Pin the Apple Silicon Metal plugin and its manifest by SHA-256.\n"
            "[device.metal]\n"
            'plugin = "plugins/libker_metal.dylib"\n'
            f'digest = "sha256:{dig}"\n'
            'manifest = "plugins/ker_metal.accel.toml"\n'
            f'manifest_digest = "sha256:{mdig}"\n'
            "abi = 1\n"
            'target = "metal:0"\n'
        )
        (stage / "ker.caps").write_text(caps)
        r.show(d, "ker.caps (written with the digests of the plugin just built)", caps)
        d.metrics["metal_plugin_sha256"] = dig
    else:
        d.skipped.append("Metal steps: this host is not Apple Silicon macOS")

    ref = r.run(d, 'train on the built-in "reference" CPU oracle', [r.ker, "run", "--native-only", "--stats", "train_reference.ker"], stage, expect=0)
    tr = parse_training(ref.stdout)
    d.check("reference: device is the CPU oracle", tr["device_info"].startswith("ker-reference-cpu-v1;"), tr["device_info"])
    check_training(d, "reference", tr)
    shutil.copy2(stage / "weights.txt", stage / "weights_reference.txt")
    d.metrics["reference"] = {"device_info": tr["device_info"], "losses": tr["losses"], "train_ms": tr["train_ms"], "process_ms": ref.ms, "accuracy": tr["accuracy"], "stats": tr["stats"]}

    serve_device = "reference"
    if metal:
        met = r.run(d, "train on the Apple GPU (Metal / MPSGraph)", [r.ker, "run", "--native-only", "--stats", "train_metal.ker"], stage, expect=0)
        tm = parse_training(met.stdout)
        d.check("metal: device is the pinned Metal plugin", tm["device_info"].startswith("ker-metal-mpsgraph-v1;"), tm["device_info"])
        check_training(d, "metal", tm)
        diffs = [abs(tm["losses"][k] - tr["losses"][k]) for k in tr["losses"]]
        same = "identical to 6 decimals" if max(diffs) == 0 else f"max |diff| = {max(diffs):.1e}"
        d.check(f"Metal and the CPU oracle agree at all {len(diffs)} loss checkpoints ({same})", max(diffs) <= 1e-3)
        d.check("Metal and the CPU oracle classify the same number of points", abs(tm["accuracy"] - tr["accuracy"]) <= 3, f"{tm['accuracy']} vs {tr['accuracy']}")
        wm, wr = load_weights(stage / "weights.txt"), load_weights(stage / "weights_reference.txt")
        wdiff = max(abs(x - y) for k in wm for x, y in zip(wm[k], wr[k]))
        d.check(f"trained weights agree across devices (max |diff| = {wdiff:.1e})", wdiff <= 1e-2)
        speedup = tr["train_ms"] / max(tm["train_ms"], 1)
        d.check(f"Metal trains faster than the CPU oracle ({tm['train_ms']} ms vs {tr['train_ms']} ms, {speedup:.1f}x)", tm["train_ms"] < tr["train_ms"])
        asan = r.run(d, "train on Metal again with the host code under ASan + UBSan", [r.ker, "run", "--native-only", "--asan", "--stats", "train_metal.ker"], stage, asan=True, expect=0)
        ta = parse_training(asan.stdout)
        d.check("ASan run: no sanitizer reports", no_sanitizer_report(asan.stderr))
        d.check("ASan run: same loss curve as the plain Metal run", ta["losses"] == tm["losses"])
        d.check("ASan run: live_bytes=0 and device_live_bytes=0", ta["stats"].get("live_bytes") == 0 and ta["stats"].get("device_live_bytes") == 0, str(ta["stats"]))
        d.metrics["metal"] = {"device_info": tm["device_info"], "losses": tm["losses"], "train_ms": tm["train_ms"], "process_ms": met.ms, "accuracy": tm["accuracy"], "stats": tm["stats"]}
        d.metrics["metal_asan"] = {"process_ms": asan.ms, "stats": ta["stats"]}
        d.metrics["speedup_train_loop"] = round(speedup, 1)
        d.metrics["max_loss_diff_metal_vs_reference"] = max(diffs)
        d.metrics["max_weight_diff_metal_vs_reference"] = wdiff
        serve_device = "metal"
        trained = tm
    else:
        trained = tr

    lib = f"libinfer.{ext}"
    bl = r.run(d, "compile the forward pass as a C/Python library", [r.ker, "build", "--shared", "-o", lib, "--emit-header", "infer.h", "--emit-python", "infer.py", "infer.ker"], stage, expect=0)
    hdr = (stage / "infer.h").read_text()
    d.check("the C header exports the host function, the device kernel and the DLPack bridge", all(s in hdr for s in ("infer_kernel_forward(", "infer_device_open(", "infer_tensor_to_dlpack_versioned(", "infer_device_tensor_from_dlpack_versioned(")))
    py = r.run(d, f"serve the {serve_device}-trained model from Python over DLPack v1.0", [sys.executable, "verify_dlpack.py", ".", "weights.txt", serve_device], stage, expect=0)
    acc = trained["accuracy"]
    d.check("Python: every isolation assertion held (DLPACK_ISOLATION_OK)", py.stdout.rstrip().endswith("DLPACK_ISOLATION_OK"))
    d.check(f"Python reproduces the trainer's accuracy on the CPU ({acc}/1024)", f"accuracy {acc}/1024" in line_with(py.stdout, "[cpu]"))
    dev_line = line_with(py.stdout, f"[{serve_device}] dev.kernel_forward")
    d.check(f"Python reproduces it on the {serve_device} device too", f"accuracy {acc}/1024" in dev_line)
    if metal:
        d.check("the Python-side device tensors live on kDLMetal (8, 0)", "on DLPack device (8, 0)" in dev_line)
    d.check("Python device session ends with live_bytes=0", "session live_bytes=0 live_buffers=0" in py.stdout)
    d.metrics["python"] = {"device": serve_device, "build_ms": bl.ms, "run_ms": py.ms, "accuracy": acc}


# ---------------------------------------------------------------------------
# Demo 3: time-travel record and replay


def demo3(r, d):
    stage = r.stage("03_time_travel_replay")
    (stage / "out").mkdir()
    trace = r.stage_root / "run.trace.ndjson"
    fmt_check(r, d, stage, ["report.ker"])
    r.show(d, "data/orders.csv (the input)", (stage / "data/orders.csv").read_text())

    rec = r.run(d, "record a live run", [r.ker, "run", "--record", trace, "report.ker", "--", "--env", "prod", "--tag", "v1.2"], stage, {"REPORT_AUTHOR": "jack"}, expect=0)
    out = rec.stdout
    d.check("the report reads Args", line_with(out, "args       ") == 'args       ["--env", "prod", "--tag", "v1.2"]' and out.startswith("order report v1.2 (prod)\n"))
    d.check("the report reads Env (REPORT_AUTHOR=jack)", line_with(out, "author     ") == "author     jack")
    d.check("the report reads the Clock", re.fullmatch(r"generated  \d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", line_with(out, "generated  ")) is not None)
    d.check("the report reads data/orders.csv through a ReadDir handle", "input      data/orders.csv (8 orders)" in out and "total      8 orders, 29 units, $834.97" in out)
    summary = (stage / "out/summary.txt").read_text()
    d.check("the report wrote out/summary.txt through a WriteDir handle", out == summary + f"wrote      out/summary.txt ({len(summary)} bytes)\n")
    mode = trace.stat().st_mode & 0o777
    d.check("the trace file is private (mode 0600)", mode == 0o600, oct(mode))
    lines = trace.read_text().splitlines()
    header, trailer = json.loads(lines[0]), json.loads(lines[-1])
    d.check("trace header: ker-trace/v2 with the program's SHA-256", header.get("format") == "ker-trace/v2" and str(header.get("program_hash", "")).startswith("sha256:"))
    d.check("trace trailer: event count and SHA-256 digest", trailer.get("kind") == "trailer" and str(trailer.get("digest", "")).startswith("sha256:"))
    effects = {}
    for l in lines[1:-1]:
        e = json.loads(l)
        if e.get("kind") == "call":
            key = f"{e['effect']}.{e['op']}"
            effects[key] = effects.get(key, 0) + 1
    for want in ("Args.args", "Env.env_var", "Clock.now_ms", "ReadFS.DirOpenRead", "ReadFS.DirReadAt", "WriteFS.DirOpenWrite", "WriteFS.DirWriteAt"):
        d.check(f"trace recorded {want}", want in effects, json.dumps(effects))
    excerpt = "\n".join(lines[:9] + ["..."] + lines[-1:]) + "\n"
    r.show(d, "run.trace.ndjson (header, first calls, trailer)", excerpt, note=f"excerpt: {len(lines)} lines, {trace.stat().st_size} bytes in full")

    # Change everything the program depends on.
    (stage / "data/orders.csv").write_text("CORRUPTED_DATA\n")
    (stage / "out/summary.txt").write_text("SENTINEL_MUST_NOT_BE_OVERWRITTEN\n")
    r.show(
        d,
        "mutate the world",
        "data/orders.csv  <- CORRUPTED_DATA\n"
        "out/summary.txt  <- SENTINEL_MUST_NOT_BE_OVERWRITTEN\n"
        "REPORT_AUTHOR    <- unset\n"
        "args             <- --env broken\n"
        "clock            <- whatever time it is now\n",
        note="applied by run_all.py before the replay; the files were rewritten on disk",
    )

    inj = r.run(d, "replay with different program arguments", [r.ker, "run", "--replay", trace, "report.ker", "--", "--env", "broken"], stage, expect=2)
    d.check("refused: a replay takes its arguments from the trace", "--replay answers `Args` from the trace, so it cannot take program arguments after `--`" in inj.stderr and inj.stdout == "")

    rep = r.run(d, "replay the recording (REPORT_AUTHOR unset, input corrupted)", [r.ker, "run", "--replay", trace, "report.ker"], stage, expect=0)
    d.check("replayed stdout is byte-for-byte identical to the recording", rep.out_b == rec.out_b, f"{len(rep.out_b)} vs {len(rec.out_b)} bytes")
    d.check("replayed stderr is identical too", rep.err_b == rec.err_b)
    d.check("the sentinel on disk is untouched: replay re-executes no writes", (stage / "out/summary.txt").read_text() == "SENTINEL_MUST_NOT_BE_OVERWRITTEN\n")
    d.check("the corrupted input is still on disk: replay read nothing live", (stage / "data/orders.csv").read_text() == "CORRUPTED_DATA\n")

    tampered = r.stage_root / "tampered.trace.ndjson"
    raw = trace.read_bytes()
    d.check("the recorded author appears in the trace exactly once", raw.count(b'"jack"') == 1)
    tampered.write_bytes(raw.replace(b'"jack"', b'"mall"'))
    r.show(d, "tamper with a copy of the trace", '"jack" -> "mall" in the Env reply (same length, still valid JSON)\n')
    tam = r.run(d, "replay the tampered trace", [r.ker, "run", "--replay", tampered, "report.ker"], stage, expect=1)
    d.check("refused: E_TRACE_DIGEST", "error[E_TRACE_DIGEST]" in tam.stderr and tam.stdout == "")

    live = r.run(d, "for contrast: a live run in the mutated world", [r.ker, "run", "report.ker", "--", "--env", "broken"], stage, expect=0)
    d.check("live run sees the new world (0 orders, author unset, other args)", "input      data/orders.csv (0 orders)" in live.stdout and "author     (unset)" in live.stdout and live.out_b != rec.out_b)
    d.check("and the live run does overwrite out/summary.txt", (stage / "out/summary.txt").read_text() != "SENTINEL_MUST_NOT_BE_OVERWRITTEN\n")

    d.metrics.update({
        "record_ms": rec.ms,
        "replay_ms": rep.ms,
        "stdout_bytes": len(rec.out_b),
        "trace_bytes": len(raw),
        "trace_events": trailer.get("events"),
        "trace_digest": trailer.get("digest"),
        "program_hash": header.get("program_hash"),
        "recorded_calls": effects,
        "replay_byte_identical": True,
        "sentinel_untouched": True,
    })


DEMO_TABLE = [
    (1, "01_supply_chain_defense", "Live supply-chain and confused-deputy defense", demo1),
    (2, "02_metal_gpu_trainer", "Apple Silicon Metal GPU trainer + live Python DLPack handoff", demo2),
    (3, "03_time_travel_replay", "Deterministic time-travel record and replay", demo3),
]


def summary_line(d):
    m = d.metrics
    if d.num == 1 and d.passed:
        return f"eval == native+ASan, live_bytes={m['native_live_bytes']}; E_CAPS_DIGEST_MISMATCH, E_CAPS_UNGRANTED, 2x E_ENV_DENIED, {m['blocked']['ssrf_refused']} SSRF refusals"
    if d.num == 2 and d.passed:
        ref = m["reference"]
        s = f"loss {ref['losses'][0]:.6f} -> {ref['losses'][499]:.6f}, {ref['accuracy']}/1024"
        if "metal" in m:
            s += f"; Metal {m['metal']['train_ms']} ms vs CPU oracle {ref['train_ms']} ms ({m['speedup_train_loop']}x)"
        return s + f"; live_bytes=0 device_live_bytes=0; Python DLPack on {m['python']['device']}"
    if d.num == 3 and d.passed:
        return f"replay byte-identical ({m['stdout_bytes']} B), sentinel untouched, args injection refused, E_TRACE_DIGEST on tamper"
    return d.error or ""


def tree_snapshot():
    """Size and mtime of every file under demos/ except transcripts and caches."""
    snap = {}
    for p in DEMOS.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and p.name != "transcripts.json":
            st = p.stat()
            snap[str(p.relative_to(DEMOS))] = (st.st_size, st.st_mtime_ns)
    return snap


def host_info():
    info = {"os": f"{platform.system()} {platform.release()}", "machine": platform.machine(), "python": platform.python_version()}
    if sys.platform == "darwin":
        info["os"] = f"macOS {platform.mac_ver()[0]}"
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False)
        if cpu.returncode == 0:
            info["cpu"] = cpu.stdout.strip()
    return info


def main():
    global QUIET
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ker", default=str(REPO / "target/release/ker"), help="the ker binary (default: target/release/ker)")
    ap.add_argument("--only", default="1,2,3", help="comma-separated demo numbers to run (default: all)")
    ap.add_argument("--emit-transcripts", metavar="PATH", help="write the verified transcripts as JSON")
    ap.add_argument("--quiet", action="store_true", help="print only checks and the summary")
    args = ap.parse_args()
    QUIET = args.quiet

    ker = Path(args.ker).resolve()
    if not ker.is_file():
        sys.exit(f"run_all.py: no ker binary at {ker} (build it with `cargo build --release`)")
    try:
        wanted = {int(x) for x in args.only.split(",") if x.strip()}
    except ValueError:
        sys.exit("run_all.py: --only takes demo numbers, e.g. --only 2 or --only 1,3")
    if not wanted or not wanted <= {1, 2, 3}:
        sys.exit("run_all.py: --only takes demo numbers from 1 to 3")

    version = subprocess.run([str(ker), "--version"], capture_output=True, text=True, check=True).stdout.strip()
    banner(f"{version} | {platform.system()} {platform.machine()} | KER_MEM_LIMIT_MB={MEM_LIMIT}")
    before = tree_snapshot()
    demos = []
    with tempfile.TemporaryDirectory(prefix="ker-demos-") as tmp:
        for num, slug, title, fn in DEMO_TABLE:
            if num not in wanted:
                continue
            d = Demo(num, slug, title)
            banner(f"\n=== Demo {num}: {title} ===")
            stage_root = Path(tmp) / f"demo{num}"
            stage_root.mkdir()
            runner = Runner(ker, stage_root)
            d.clean = runner.clean
            t0 = time.perf_counter()
            try:
                fn(runner, d)
                d.passed = True
            except CheckFailed as e:
                d.passed, d.error = False, f"check failed: {e}"
            except Exception as e:  # noqa: BLE001 -- a crash in the harness is a failure too, never a pass
                d.passed, d.error = False, f"{type(e).__name__}: {runner.clean(str(e))}"
            d.metrics["demo_wall_ms"] = round((time.perf_counter() - t0) * 1000)
            ok = sum(c["ok"] for c in d.checks)
            banner(f"=== Demo {num}: {'PASS' if d.passed else 'FAIL'} ({ok}/{len(d.checks)} checks{', ' + d.error if d.error else ''}) ===")
            demos.append(d)

    banner("\nSummary")
    banner(f"  {'demo':<66} {'result':<7} {'checks':>7}  {'time':>7}")
    for d in demos:
        ok = sum(c["ok"] for c in d.checks)
        banner(f"  {str(d.num) + '  ' + d.title:<66} {'PASS' if d.passed else 'FAIL':<7} {f'{ok}/{len(d.checks)}':>7}  {d.metrics['demo_wall_ms'] / 1000:>6.1f}s")
        banner(f"     {summary_line(d)}")
        for s in d.skipped:
            banner(f"     skipped: {s}")
    all_ok = all(d.passed for d in demos)
    touched = sorted(set(before.items()) ^ set(tree_snapshot().items()))
    if touched:
        all_ok = False
        banner(f"  FAIL  the demos changed files under demos/: {sorted({p for p, _ in touched})}")
    else:
        banner("  PASS  demos/ is untouched: every run happened in a temporary staging copy")

    if args.emit_transcripts:
        doc = {
            "schema": "ker-demo-transcripts/v1",
            "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ker_version": version,
            "host": host_info(),
            "env": {"KER_MEM_LIMIT_MB": MEM_LIMIT},
            "sanitization": "display fields only: staging dir -> /demo, repository -> $KER_REPO, home -> ~, ker binary -> ker; checks ran on raw output",
            "all_passed": all_ok,
            "demos": [d.to_json() for d in demos],
        }
        text = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
        leaks = [p for p in (str(Path.home()), "/Users/", "/private/var/", "/var/folders/", "ker-demos-") if p in text]
        if leaks:
            banner(f"run_all.py: refusing to write transcripts: unsanitized paths {leaks}")
            for p in leaks:
                i = text.index(p)
                banner(f"  first {p!r} at: {text[max(0, i - 160):i + 120]!r}")
            return 1
        Path(args.emit_transcripts).write_text(text)
        banner(f"\nwrote {Runner(ker, Path('/nonexistent')).clean(str(Path(args.emit_transcripts).resolve()))}")

    banner(f"\n{'ALL DEMOS PASSED' if all_ok else 'SOME DEMOS FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
