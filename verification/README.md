# Reproducing the CI checks

Run these commands from the repository root. The two checks are independent
of Cargo and leave their builds in temporary directories.

## Arithmetic proofs

Use Python 3.12 and Lean 4.36.0. With elan and uv installed, run

```sh
elan toolchain install "$(cat verification/lean-toolchain)"
uv run --no-project --python 3.12 --with-requirements verification/requirements.txt python -B scripts/check_proofs.py
```

Alternatively put the pinned Lean binary on PATH, install
`python3 -m pip install -r verification/requirements.txt` in an activated
virtual environment and run `python3 -B scripts/check_proofs.py`.

The runner builds a fresh Lean module with warnings as errors. Audit.lean
requires 62 named theorems and checks the axiom dependencies of every
declaration, including helpers. Only `propext`, `Classical.choice` and
`Quot.sound` are allowed. The gate then runs z3-solver 5.5.0.0 and requires
201 distinct results. For 193 claims it checks for unsatisfiable
counterexample queries and satisfiable premises. Three historical witnesses
and five deliberately wrong variants must yield satisfiable queries.

This covers the arithmetic models. Compiler traversal, fact invalidation and
the correspondence between the models and the implementation still need
compiler regression tests. For a focused solver run in the same environment,
use e.g. `python3 scripts/verify_prover_bv.py checks_iv`. A subset does not
satisfy the CI gate.

## Standalone C runtime

```sh
CC=clang python3 scripts/check_runtime.py
```

Use Linux or macOS with Python 3.9+, Clang, ASan and UBSan. The async suite
needs local loopback sockets. The runner builds strict C11 with assertions
enabled and checks completion of runtime, FFI, tensor, collections, async
and device tests. The device suite uses loader fixtures, the built-in
reference device and the PJRT CPU reference provider. It skips Metal.

Each run uses `KER_MEM_LIMIT_MB=1024`. FFI also runs with the variable unset.
Only the oversized buffer test limits its own context to 1 MiB so the Ker
trap precedes any oversized allocator request. To run FFI alone, use the
commands in [test_ffi_v12.c](../runtime/test_ffi_v12.c).
