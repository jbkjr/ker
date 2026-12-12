#!/usr/bin/env python3
"""Build and run the six standalone C harnesses on macOS or Linux."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RT = ROOT / "runtime"
CC = os.environ.get("CC", "clang")
FLAGS = [
    "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
    "-ffp-contract=off", "-pthread", "-fsanitize=address,undefined",
    "-fno-sanitize-recover=all", "-fno-omit-frame-pointer",
]

# Each harness must finish its assertions. In particular a skipped backend
# or an early exit(0) must not make the device job green.
SUITES = {
    "runtime_v2": ([], ["ALL RUNTIME V2 TESTS PASSED"]),
    "ffi_v12": (["ffi"], ["ALL FFI V1.2 TESTS PASSED"]),
    "tensor_v8": (["tensor"], ["ALL TENSOR V8 TESTS PASSED"]),
    "collections_v6": (["collections"], ["all collection tests passed"]),
    "async_v6": (["async", "net", "rcu", "collections", "tensor"], ["ALL V0.6 ASYNC RUNTIME TESTS PASSED"]),
    "device_v11": (["device", "tensor"], ["PASS 1/5:", "PASS 2/5:", "PASS 3/5:", "PASS 5/5:"]),
}


def main(tmp):
    if len(SUITES) != 6 or set(RT.glob("test_*.c")) != {RT / f"test_{s}.c" for s in SUITES}:
        sys.exit("standalone harness inventory changed, update SUITES")
    env = dict(os.environ, KER_SKIP_METAL_TEST="1",
               UBSAN_OPTIONS="halt_on_error=1", ASAN_OPTIONS="halt_on_error=1")
    objects = {}
    for suite, (units, markers) in SUITES.items():
        print(f"== {suite}", flush=True)
        sources = ["runtime_v2"] + ["rt_" + u for u in units]
        for src in sources:
            if src not in objects:
                obj = tmp / (src + ".o")
                subprocess.run([CC, *FLAGS, "-c", RT / (src + ".c"), "-o", obj], check=True)
                objects[src] = obj
        exe = tmp / ("test_" + suite)
        libs = ["-lm"]
        args = []
        if suite == "device_v11":
            if sys.platform.startswith("linux"):
                libs.append("-ldl")
            # The loader checks every directory up to /. Runner workspaces
            # may allow group writes, so stage the real manifest with the plugins.
            manifest = Path("plugins/ker_pjrt/ker_pjrt_cpu_ref.accel.toml")
            (tmp / manifest.parent).mkdir(parents=True)
            shutil.copyfile(ROOT / manifest, tmp / manifest)
            plugins = tmp / "plugins"
            subprocess.run([sys.executable, ROOT / "plugins/build_plugins.py", "--cc", CC,
                            "--cpu-only", "--san", "asan", "--out", plugins], check=True)
            args = [plugins, tmp]
        subprocess.run([CC, *FLAGS, RT / (exe.name + ".c"), *[objects[s] for s in sources],
                        *libs, "-o", exe], check=True)
        for limit in (["1024", None] if suite == "ffi_v12" else ["1024"]):
            print(f"KER_MEM_LIMIT_MB={limit or 'unset'}", flush=True)
            run_env = env.copy()
            if limit is None:
                run_env.pop("KER_MEM_LIMIT_MB", None)
            else:
                run_env["KER_MEM_LIMIT_MB"] = limit
            run = subprocess.run([exe, *args], cwd=tmp, env=run_env, text=True, stdout=subprocess.PIPE)
            print(run.stdout, end="", flush=True)
            run.check_returncode()
            for marker in markers:
                if marker not in run.stdout:
                    sys.exit(f"{suite}: missing completion marker {marker}")
    print("All six standalone suites passed")


if __name__ == "__main__":
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="ker-runtime-", dir="/tmp") as work:
        main(Path(work).resolve())
