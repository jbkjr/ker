# The Ker course

Twenty short lessons. Each one is a Ker file that does not compile, or does not pass its tests, until you finish it. A small checker tells you what is still wrong, offers hints in tiers, and marks the lesson done when it passes.

The course assumes you can program, most likely in Python. It does not assume you know functional programming, effect systems or Rust. Each lesson opens by naming the habit from Python (or PyTorch, NumPy, Rust) that Ker asks you to change, then gives you something small to make work.

## What you need

- A `ker` binary. From the repository root, `cargo build --release` builds `target/release/ker`. The checker uses that, then `target/debug/ker`, then a `ker` on your `PATH`; `--ker PATH` picks one explicitly.
- Python 3. The checker uses only the standard library.
- `clang`, for the lessons that also build natively (Lesson 16 does this as part of the check; Lessons 17 and 20 suggest it as an extra).

## Quickstart

```sh
cargo build --release
python3 course/check.py               # find the first lesson you have not finished
python3 course/check.py --lesson 03   # check one lesson
python3 course/check.py --hint 03     # its hints, all tiers
python3 course/check.py --hint 03 --tier 1   # only the first hint
python3 course/check.py --list        # a [x] / [ ] checklist of all 20 lessons
python3 course/check.py --reset 03    # restore the starter file (your version is kept)
```

You edit the files in `course/exercises/`. Nothing else needs to change.

## How a lesson works

Every exercise starts with a comment block in the same shape:

- **THE SHIFT** explains the idea, starting from what you would do in Python or another language you know.
- **YOUR TASK** lists what to do, and usually ends with an extra command to try afterwards.
- **HINT 1, HINT 2, HINT 3** are tiered: each gives away more than the one before. The last one usually gives the answer. `--hint NN --tier 1` shows only the first.

Inside the file you will meet three kinds of task:

- **Typed holes.** `?todo` (or `?name`) stands for an expression you have to write. The compiler knows what type the hole needs and what is in scope there, and the checker prints both. `ker check --json FILE` shows the same, with suggestions.
- **Errors to read.** Some lessons ship with a deliberate compile error, such as a missing `Send` bound or an `@exact` function that uses a fast sum. The task is to read the diagnostic and fix what it points at.
- **Predictions.** A hole in a test (`assert xs == ?after_sharing`) asks what you expect a value to be. Write your guess; the test tells you if you were right.

The checker runs, in order, `ker check --strict`, then `ker test` if the file has tests, then `ker run` if it has a `main`, and stops at the first failure. Lesson 16 also builds natively, because only the native compiler checks its `@fbip` promise. Every `ker` run gets `KER_MEM_LIMIT_MB=1024` and a 30-second time limit (`--timeout SECS` changes it).

`--reset NN` puts the starter file back from git (it needs a git checkout of the repository) and saves your version in `course/.backup/` first.

Reference solutions are in `course/solutions/`, under the same file names. Each starts with a short "Why it works" note. They are most useful after you finish a lesson, to compare approaches.

## The lessons

| Unit | # | Lesson | What you practise |
| --- | --- | --- | --- |
| 1. Values & Processes (the Python bridge) | 01 | Values and arithmetic | Immutable bindings; `floor_div`, `%` and `/` that mean one thing each; formatted strings |
| | 02 | Pipelines and local `var` | `\|>` pipelines; a `var` that stays local, so the function is still pure |
| | 03 | Collections and snapshots | Arrays and dicts as values: updating one never changes a copy someone else holds |
| | 04 | Structs and algebraic data types | Struct update syntax; sum types; the compiler finding a missing `match` case |
| 2. Algebraic Structure & Laws | 05 | Option, Result, Throw and `?` | Absence and failure as values; `Throw` as an effect; `?` to propagate |
| | 06 | Iterators and higher-order functions | `map`, `filter`, `fold` and `group_by`; closures and composition |
| | 07 | Traits and Law Zero | Traits; one total order for `==` and `<`, `NaN` included |
| | 08 | Executable laws | Writing a lawful monoid; generated law checks finding a bug examples miss |
| 3. Algebraic Effects & Handlers | 09 | State as an effect | Declaring an effect and writing the handler that gives it meaning |
| | 10 | Handler order and rollback | Stacking handlers; how their order decides whether a failure rolls state back |
| | 11 | Effects instead of mocks | Test handlers in place of mocking libraries |
| | 12 | Multi-shot effects and probability | Resuming more than once: exact inference and sampling from one model |
| 4. Nothing Ambient: Capabilities, Totality & Proof | 13 | Honest effect rows | Signatures that state every effect; a pure core with effects at the edge |
| | 14 | Scoped capabilities | Capabilities that exist only inside a scope; `finally` cleanup |
| | 15 | Totality and contracts | `total fn`, `requires`, `ensures` and `decreases`, checked before anything runs |
| 5. Performance Without a Borrow Checker | 16 | FBIP: in-place reuse | Reference counting that updates unique values in place; the `@fbip(0)` promise |
| | 17 | Concurrency and isolates | `par_map` for pure functions; `Send` bounds; containing traps with `isolate::run` |
| 6. Tensors, Gradients & Devices | 18 | Typed tensors and shapes | `Fin[n]` and `derive(Ix)` axes; comprehensions; strict `sum` vs fast `reduce_sum`; `@exact`; `tensor::sized` |
| | 19 | Automatic differentiation | `ad::value_and_grad`, `ad::grad(ad::grad(f))`, gradient descent in `F32`, `tensor::select` instead of `if` |
| | 20 | Kernels and devices | `@kernel`, `device::open`, `compile`, `to_device`, `donate`, `to_host`, on the built-in `"reference"` device |

The lessons build on each other, so doing them in order works best. Units 5 and 6 lean on Units 3 and 4: effects, effect rows and totality come up again in parallelism, AD and device sessions.

Lesson 20 runs on `"reference"`, the exact CPU device built into Ker, so it needs no GPU and gives the same results everywhere. Its header explains how to pin the Metal plugin in a `ker.caps` file and run the same program on an Apple Silicon GPU.

## For maintainers

`--verify-solutions` is the course's own gate. For every lesson it checks that:

- the solution passes `ker fmt --check`, `ker check --strict` and `ker test`, and that `ker run --eval` prints exactly what `ker run --native-only --asan --stats` prints, with no sanitizer report and `live_bytes=0` at exit;
- the starter is canonically formatted, has at least two hints, and fails as distributed (`ker check --strict` or `ker test` fails);
- `exercises/` and `solutions/` both hold lessons 01 to 20 under matching file names.

```sh
python3 course/check.py --verify-solutions              # all lessons
python3 course/check.py --verify-solutions --lesson 18  # one lesson
python3 course/check.py --verify-solutions --jobs 8     # more parallel checks
```

CI runs the same gate, plus the per-file checks, with `cargo test --test v11_course_exercises`.

The checker reads each exercise's header, so keep its shape when you edit a lesson: the first line is `// NN · Title`, the second `// Unit N · Name`, and each hint starts with `// HINT n:`, with continuation lines indented by two more spaces.
