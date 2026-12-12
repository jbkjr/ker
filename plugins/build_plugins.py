#!/usr/bin/env python3
"""Deterministic cross-platform builder for Ker v1.1 accelerator plugins.

Builds:
  - libker_metal.dylib          (macOS only, Metal + MPSGraph)
  - libker_pjrt.{dylib,so}      (macOS + Linux, OpenXLA PJRT C-API v0 adapter)
  - libker_pjrt_cpu_ref.{dylib,so} (macOS + Linux, async PJRT CPU ref provider)
  - libmock_accel.{dylib,so}    (macOS + Linux, fault-injection mock plugin)
  - libmock_bad_abi.{dylib,so}  (macOS + Linux, ABI-mismatch mock plugin)

Prints SHA-256 digests of every built plugin and verifies manifest caps strings.
"""

import argparse
import hashlib
import os
import platform
import re
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def verify_manifest_caps(manifest_path: Path, src_path: Path) -> str:
    m_txt = manifest_path.read_text(encoding="utf-8")
    m_match = re.search(r'^caps\s*=\s*"([^"]+)"', m_txt, re.MULTILINE)
    if not m_match:
        raise RuntimeError(f"Missing caps = \"...\" in {manifest_path}")
    m_caps = m_match.group(1)
    s_txt = src_path.read_text(encoding="utf-8")
    if f'"{m_caps}"' not in s_txt:
        raise RuntimeError(
            f"Manifest caps mismatch between {manifest_path} ('{m_caps}') and {src_path}"
        )
    return sha256_file(manifest_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Ker v1.1 accelerator plugins")
    parser.add_argument(
        "--out",
        "--out-dir",
        dest="out_dir",
        default=None,
        help="Output directory for compiled plugins (default: plugins/build)",
    )
    parser.add_argument(
        "--san",
        choices=["none", "asan", "tsan"],
        default="none",
        help="Optional sanitizer instrumentation for test builds",
    )
    parser.add_argument(
        "--cc",
        default=None,
        help="C compiler override (default: clang on macOS, cc on Linux)",
    )
    parser.add_argument("--cpu-only", action="store_true", help="Omit the macOS Metal plugin")
    args = parser.parse_args()

    plugins_dir = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (plugins_dir / "build")
    out_dir.mkdir(parents=True, exist_ok=True)

    is_macos = platform.system() == "Darwin"
    ext = ".dylib" if is_macos else ".so"
    cc = args.cc or ("clang" if is_macos else "cc")

    opt = ["-O2"] if args.san == "none" else ["-O1", "-g"]
    san_flags: list[str] = []
    if args.san == "asan":
        san_flags = ["-fsanitize=address,undefined"]
    elif args.san == "tsan":
        san_flags = ["-fsanitize=thread"]

    c_common = [
        cc,
        "-std=c11",
        "-shared",
        "-fPIC",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wpedantic",
        *opt,
        *san_flags,
    ]
    c_libs = ["-lm", "-lpthread"]

    khlo_parse = str(plugins_dir / "common" / "khlo_parse.c")
    khlo_eval = str(plugins_dir / "common" / "khlo_eval.c")

    built: list[tuple[str, Path]] = []

    # 1. Apple Silicon Metal / MPSGraph plugin (macOS only)
    if is_macos and not args.cpu_only:
        metal_out = out_dir / f"libker_metal{ext}"
        metal_src = plugins_dir / "ker_metal" / "ker_metal.m"
        metal_manifest = plugins_dir / "ker_metal" / "ker_metal.accel.toml"
        m_digest = verify_manifest_caps(metal_manifest, metal_src)
        metal_cmd = [
            "clang",
            "-fobjc-arc",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            *opt,
            *san_flags,
            str(metal_src),
            khlo_parse,
            "-o",
            str(metal_out),
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-framework",
            "MetalPerformanceShaders",
            "-framework",
            "MetalPerformanceShadersGraph",
            "-lm",
            "-lpthread",
        ]
        run_cmd(metal_cmd)
        built.append(("ker_metal", metal_out))
        print(f"MANIFEST ker_metal.accel.toml sha256:{m_digest}")

    # 2. OpenXLA PJRT C-API v0 adapter
    pjrt_out = out_dir / f"libker_pjrt{ext}"
    pjrt_src = plugins_dir / "ker_pjrt" / "ker_pjrt.c"
    pjrt_manifest = plugins_dir / "ker_pjrt" / "ker_pjrt_cpu_ref.accel.toml"
    p_digest = verify_manifest_caps(pjrt_manifest, pjrt_src)
    run_cmd([*c_common, str(pjrt_src), "-o", str(pjrt_out), *c_libs])
    built.append(("ker_pjrt", pjrt_out))
    print(f"MANIFEST ker_pjrt_cpu_ref.accel.toml sha256:{p_digest}")

    # 3. Real OpenXLA PJRT CPU reference provider
    pjrt_ref_out = out_dir / f"libker_pjrt_cpu_ref{ext}"
    pjrt_ref_src = plugins_dir / "ker_pjrt_cpu_ref" / "ker_pjrt_cpu_ref.c"
    run_cmd([*c_common, str(pjrt_ref_src), khlo_parse, khlo_eval, "-o", str(pjrt_ref_out), *c_libs])
    built.append(("ker_pjrt_cpu_ref", pjrt_ref_out))

    # 4. Fault-injection mock plugin
    mock_out = out_dir / f"libmock_accel{ext}"
    mock_src = plugins_dir / "mock_accel" / "mock_accel.c"
    run_cmd([*c_common, str(mock_src), khlo_parse, khlo_eval, "-o", str(mock_out), *c_libs])
    built.append(("mock_accel", mock_out))

    # 5. ABI-mismatch mock plugin
    bad_abi_out = out_dir / f"libmock_bad_abi{ext}"
    bad_abi_src = plugins_dir / "mock_accel" / "mock_bad_abi.c"
    run_cmd([*c_common, str(bad_abi_src), "-o", str(bad_abi_out)])
    built.append(("mock_bad_abi", bad_abi_out))

    # 6. Hostile constructor fixture for loader TOCTOU swap-race verification
    hostile_out = out_dir / f"libmock_hostile_ctor{ext}"
    hostile_src = plugins_dir / "mock_accel" / "mock_hostile_ctor.c"
    run_cmd([*c_common, str(hostile_src), "-o", str(hostile_out)])
    built.append(("mock_hostile_ctor", hostile_out))

    print("\n=== Built Ker v1.1 Accelerator Plugins ===")
    for name, path in built:
        digest = sha256_file(path)
        print(f"PLUGIN {name} {path} sha256:{digest}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
