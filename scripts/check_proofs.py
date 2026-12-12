#!/usr/bin/env python3
"""Run the pinned Lean and Z3 gates. See verification/README.md."""

import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

PROOFS = Path(__file__).resolve().parents[1] / "verification"


def lean():
    def run(*args):
        proc = subprocess.run(
            ["lean", *args], cwd=PROOFS, env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        print(proc.stdout, end="", flush=True)
        proc.check_returncode()
        if "warning:" in proc.stdout:
            sys.exit("Lean issued a warning")
        return proc.stdout.strip()

    with tempfile.TemporaryDirectory() as tmp:
        pin = (PROOFS / "lean-toolchain").read_text().strip()
        env = dict(os.environ, LEAN_PATH=tmp, ELAN_TOOLCHAIN=pin)
        if run("--short-version") != pin.split(":v")[1]:
            sys.exit(f"expected {pin}")
        flags = ["-j2", "-DwarningAsError=true"]
        run(*flags, "-o", str(Path(tmp) / "ProverSoundness.olean"), "ProverSoundness.lean")
        report = run(*flags, "Audit.lean")
        if not re.fullmatch(r"Lean: 62 required theorems, [1-9]\d* declarations audited", report):
            sys.exit("missing or incomplete Lean axiom audit")


def z3_checks():
    import z3
    import verify_prover_bv as bv

    pin = (PROOFS / "requirements.txt").read_text().strip().split("==")[1]
    if version("z3-solver") != pin or ".".join(map(str, z3.get_version())) != pin:
        sys.exit(f"expected z3-solver and Z3 {pin}")
    print(f"Z3 {pin}")
    if bv.main() != 0:
        sys.exit("Z3 verification failed")
    counts = Counter(kind for _, kind, ok in bv.RESULTS if ok)
    expected = {"proof": 193, "witness": 3, "mutant": 5}
    if counts != expected or len(bv.RESULTS) != 201 or len({n for n, _, _ in bv.RESULTS}) != 201:
        sys.exit(f"expected 201 distinct successful checks {expected}, got {counts}")
    print("Z3: 193 proofs, 3 witnesses, 5 killed mutants")


if __name__ == "__main__":
    if len(sys.argv) != 1 or not __debug__:
        sys.exit("run check_proofs.py without arguments or Python optimization")
    lean()
    z3_checks()
