#!/usr/bin/env python3
"""The Ker course runner: check your progress, read hints, verify solutions.

Python 3 standard library only. Run it from anywhere:

    python3 course/check.py                  # find the next unfinished lesson
    python3 course/check.py --next           # the same
    python3 course/check.py --list           # a checklist of all 20 lessons
    python3 course/check.py --lesson 03      # check one lesson
    python3 course/check.py --hint 03        # its hints (--tier 1 for the first only)
    python3 course/check.py --reset 03       # restore the starter file (keeps a backup)
    python3 course/check.py --verify-solutions   # the course's own CI gate

Every `ker` run gets KER_MEM_LIMIT_MB=1024 and a time limit (30 s by default).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

COURSE = Path(__file__).resolve().parent
ROOT = COURSE.parent
EXERCISES = COURSE / "exercises"
SOLUTIONS = COURSE / "solutions"
BACKUPS = COURSE / ".backup"
LESSON_COUNT = 20
LESSON_FILE = re.compile(r"^(\d\d)_[a-z0-9_]+\.ker$")
HINT_LINE = re.compile(r"^HINT (\d+):\s?(.*)$")
SANITIZER_MARKERS = ("AddressSanitizer", "runtime error:", "LeakSanitizer", "UndefinedBehaviorSanitizer")


# ---------------------------------------------------------------------------
# Running ker


@dataclass
class Run:
    """The outcome of one `ker` invocation."""

    args: list[str]
    code: int | None  # None when the run timed out
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.code == 0

    def output(self) -> str:
        text = (self.stdout + self.stderr).strip()
        return text if text else "(no output)"


def run_bounded(cmd: list[str], timeout: float, cwd: Path | None = None, env: dict[str, str] | None = None) -> tuple[int | None, str, str]:
    """Run `cmd` in a session of its own and return (exit code, stdout,
    stderr); the code is None when it timed out. On a timeout the whole
    process group is killed, so `ker`'s C compiler or the native program it
    started cannot outlive the check."""
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            out, err = p.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            # A descendant left the group and still holds the pipes.
            p.kill()
            for stream in (p.stdout, p.stderr):
                if stream is not None:
                    stream.close()
            p.wait()
            out, err = "", ""
        return None, out or "", err or ""
    return p.returncode, out, err


class Ker:
    def __init__(self, binary: Path, timeout: float):
        self.binary = binary
        self.timeout = timeout

    def __call__(self, *args: str, extra_env: dict[str, str] | None = None) -> Run:
        env = dict(os.environ)
        env["KER_MEM_LIMIT_MB"] = "1024"
        if extra_env:
            env.update(extra_env)
        cmd = [str(self.binary), *args]
        code, out, err = run_bounded(cmd, self.timeout, cwd=ROOT, env=env)
        if code is None:
            return Run(list(args), None, out, f"timed out after {self.timeout:g} s: ker {' '.join(args)}")
        return Run(list(args), code, out, err)


def find_ker(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            die(f"--ker {explicit}: no such file")
        return p.resolve()
    for rel in ("target/release/ker", "target/debug/ker"):
        p = ROOT / rel
        if p.is_file():
            return p
    found = shutil.which("ker")
    if found:
        return Path(found)
    die("no `ker` binary found: run `cargo build --release` at the repository root, or pass --ker PATH")
    raise AssertionError  # unreachable


def die(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(2)


# ---------------------------------------------------------------------------
# Lessons


@dataclass
class Lesson:
    number: str
    path: Path
    title: str
    unit: str
    description: list[str] = field(default_factory=list)
    hints: list[str] = field(default_factory=list)

    @property
    def rel(self) -> str:
        return str(self.path.relative_to(ROOT))


def discover(directory: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not directory.is_dir():
        return found
    for p in sorted(directory.iterdir()):
        m = LESSON_FILE.match(p.name)
        if m and p.is_file():
            found[m.group(1)] = p
    return found


def parse_header(path: Path) -> Lesson:
    """Read the leading `//` comment block: title, unit, text and hints."""
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.startswith("//") or raw.startswith("///"):
            break
        lines.append(raw[2:][1:] if raw[2:].startswith(" ") else raw[2:])
    number = path.name[:2]
    title = lines[0] if lines else path.stem
    unit = lines[1] if len(lines) > 1 and lines[1].startswith("Unit") else ""
    body = lines[2:] if unit else lines[1:]
    description: list[str] = []
    hints: list[str] = []
    in_hint = False
    for line in body:
        m = HINT_LINE.match(line)
        if m:
            hints.append(m.group(2).strip())
            in_hint = True
        elif in_hint and line.startswith("  ") and line.strip():
            hints[-1] += " " + line.strip()
        else:
            in_hint = False
            description.append(line)
    while description and not description[-1].strip():
        description.pop()
    return Lesson(number, path, title, unit, description, hints)


def has_main(src: str) -> bool:
    return re.search(r"^fn main\(", src, re.M) is not None


def has_tests(src: str) -> bool:
    return re.search(r'^(test "|test laws |itest "|\s*law )', src, re.M) is not None


TEST_RESULT = re.compile(r"^result: (\d+) passed, (\d+) failed", re.M)


def tests_run(r: Run) -> int:
    """How many tests a `ker test` run executed (0 when it printed no
    `result:` line, so an unreadable report never counts as tested)."""
    m = TEST_RESULT.search(r.stdout)
    return int(m.group(1)) + int(m.group(2)) if m else 0


def solution_has_tests(path: Path) -> bool:
    """Whether lesson `path`'s canonical solution is checked by tests."""
    solution = SOLUTIONS / path.name
    try:
        return has_tests(solution.read_text(encoding="utf-8"))
    except OSError:
        return False


def resolve(number: str) -> str:
    n = number.strip()
    if not n.isdigit() or not 1 <= int(n) <= LESSON_COUNT:
        die(f"lesson must be a number from 01 to {LESSON_COUNT}, not `{number}`")
    return f"{int(n):02d}"


def exercise(number: str) -> Path:
    path = discover(EXERCISES).get(number)
    if path is None:
        die(f"no exercise {number} in {EXERCISES.relative_to(ROOT)}/")
    assert path is not None
    return path


# ---------------------------------------------------------------------------
# Checking a learner's lesson


@dataclass
class Verdict:
    done: bool
    stage: str  # the step that failed, or "done"
    run: Run | None


def target_of(path: Path) -> str:
    """The path ker is given: relative to the repository root (its working
    directory), so diagnostics name `course/exercises/...`."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def without_hole_blocks(report: str) -> str:
    """Drop the per-hole blocks (`-- HOLE ...`) from a `ker check --strict`
    report, keeping the real errors; `hole_summary` lists the holes compactly."""
    blocks: list[list[str]] = [[]]
    for line in report.splitlines():
        if line.startswith("-- "):
            blocks.append([])
        blocks[-1].append(line)
    kept = [b for b in blocks if b and not b[0].startswith("-- HOLE")]
    return "\n\n".join("\n".join(b).rstrip() for b in kept if "".join(b).strip())


def hole_summary(ker: Ker, path: Path) -> str | None:
    """List the typed holes left in `path` compactly, from `ker check --json`;
    None when there are none (or the JSON is unavailable)."""
    r = ker("check", "--json", target_of(path))
    try:
        doc = json.loads(r.stdout)
    except ValueError:
        return None
    holes = doc.get("holes") or []
    if not holes:
        return None
    out = [f"{len(holes)} typed hole(s) left to fill. Each one says what it needs:\n"]
    for h in holes:
        span = h.get("span", {})
        out.append(f"  {target_of(path)}:{span.get('line')}:{span.get('col')}  ?{h.get('name')} needs `{h.get('expected_type')}`")
        scope = ", ".join(f"{v.get('name')}: {v.get('type')}" for v in (h.get("scope") or [])[:6])
        if scope:
            out.append(f"      in scope: {scope}")
        row = h.get("allowed_row")
        if row and row != "{}":
            out.append(f"      effects allowed here: {row}")
    return "\n".join(out)


def check_lesson(ker: Ker, path: Path) -> Verdict:
    """`ker check --strict`, then `ker test`, then `ker run` when there is a
    `main`. A lesson that promises `@fbip` also builds natively, because only
    the native compiler verifies that promise, and shows the reuse counters.
    A lesson whose solution has tests is done only when `ker test` runs at
    least one: deleting the tests does not finish it."""
    src = path.read_text(encoding="utf-8")
    target = target_of(path)
    r = ker("check", "--strict", target)
    if not r.ok:
        return Verdict(False, "ker check --strict", r)
    needs_tests = solution_has_tests(path)
    if needs_tests or has_tests(src):
        r = ker("test", "--no-cache", target)
        if not r.ok:
            return Verdict(False, "ker test", r)
        if needs_tests and tests_run(r) < 1:
            msg = (
                f"This lesson is checked by its tests, but `ker test` ran none: put back the `test` blocks "
                f"(python3 course/check.py --reset {path.name[:2]} restores the starter and backs up your version)."
            )
            return Verdict(False, "ker test", Run(r.args, 1, r.stdout, msg))
    last = r
    if has_main(src):
        last = ker("run", target)
        if not last.ok:
            return Verdict(False, "ker run", last)
        if "@fbip" in src:
            last = ker("run", "--native-only", "--stats", target)
            if not last.ok:
                return Verdict(False, "ker run --native-only --stats", last)
    return Verdict(True, "done", last)


def show_lesson(ker: Ker, lesson: Lesson, verdict: Verdict) -> None:
    rule = "=" * 72
    print(rule)
    print(f"Lesson {lesson.title}")
    if lesson.unit:
        print(lesson.unit)
    print(f"file: {lesson.rel}")
    print(rule)
    for line in lesson.description:
        print(f"  {line}" if line else "")
    print()
    if verdict.done:
        print(f"[x] Lesson {lesson.number} is complete.")
        if verdict.run is not None and verdict.run.stdout.strip():
            print("\nIts program printed:\n")
            print(verdict.run.stdout.rstrip())
        return
    assert verdict.run is not None
    report = verdict.run.output()
    if verdict.stage == "ker check --strict":
        holes = hole_summary(ker, lesson.path)
        errors = without_hole_blocks(report) if holes else report
        if errors.strip():
            print(f"[ ] Not done yet: `{verdict.stage}` reports:\n")
            print(errors)
            if holes:
                print(f"\nAfter that, {holes[0].lower()}{holes[1:]}")
        elif holes:
            print(f"[ ] Not done yet: {holes}")
        else:
            print(f"[ ] Not done yet: `{verdict.stage}` reports:\n")
            print(report)
    else:
        print(f"[ ] Not done yet: `{verdict.stage}` reports:\n")
        print(report)
    print()
    print(f"Stuck? python3 course/check.py --hint {lesson.number}")
    print(f"See every hole's expected type: ker check --json {lesson.rel}")


def cmd_lesson(ker: Ker, number: str) -> int:
    lesson = parse_header(exercise(number))
    verdict = check_lesson(ker, lesson.path)
    show_lesson(ker, lesson, verdict)
    return 0 if verdict.done else 1


def cmd_next(ker: Ker) -> int:
    lessons = discover(EXERCISES)
    if not lessons:
        die(f"no exercises in {EXERCISES.relative_to(ROOT)}/")
    for number, path in lessons.items():
        verdict = check_lesson(ker, path)
        if not verdict.done:
            done = int(number) - 1
            print(f"Progress: {done}/{len(lessons)} lessons complete.\n")
            show_lesson(ker, parse_header(path), verdict)
            return 1
        print(f"[x] {number} {parse_header(path).title}")
    print(f"\nAll {len(lessons)} lessons complete. You now think in values, laws, effects and proofs.")
    return 0


def cmd_list(ker: Ker, jobs: int) -> int:
    lessons = discover(EXERCISES)
    if not lessons:
        die(f"no exercises in {EXERCISES.relative_to(ROOT)}/")
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        verdicts = dict(zip(lessons, pool.map(lambda p: check_lesson(ker, p), lessons.values())))
    unit = None
    for number, path in lessons.items():
        lesson = parse_header(path)
        if lesson.unit and lesson.unit != unit:
            unit = lesson.unit
            print(f"\n{unit}")
        mark = "x" if verdicts[number].done else " "
        print(f"  [{mark}] {lesson.title}")
    complete = sum(v.done for v in verdicts.values())
    print(f"\n{complete}/{len(lessons)} lessons complete.")
    return 0


def cmd_hint(number: str, tier: int | None) -> int:
    lesson = parse_header(exercise(number))
    if not lesson.hints:
        print(f"Lesson {number} has no hints.")
        return 0
    shown = lesson.hints[: tier or len(lesson.hints)]
    print(f"Hints for lesson {lesson.title}\n")
    for i, hint in enumerate(shown, 1):
        print(f"HINT {i}: {hint}")
    if len(shown) < len(lesson.hints):
        print(f"\n({len(lesson.hints) - len(shown)} more: python3 course/check.py --hint {number} --tier {len(shown) + 1})")
    return 0


def open_pinned_dir(path: Path, create: bool = False) -> int:
    """Open directory `path` for `dir_fd` use, refusing a symlink or a
    non-directory there (`lstat`, then `O_NOFOLLOW`, then a check that the
    descriptor is the directory `lstat` saw), so every later step works in
    this one directory however its path changes meanwhile."""
    shown = target_of(path)
    if create:
        try:
            os.mkdir(path, 0o700)
        except FileExistsError:
            pass
        except OSError as e:
            die(f"cannot create {shown}/: {e}")
    try:
        st = os.lstat(path)
    except OSError as e:
        die(f"cannot inspect {shown}/: {e}")
        raise AssertionError  # unreachable
    if stat.S_ISLNK(st.st_mode):
        die(f"refusing to use {shown}: it is a symbolic link, not a directory of this course")
    if not stat.S_ISDIR(st.st_mode):
        die(f"refusing to use {shown}: it is not a directory")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as e:
        die(f"cannot open {shown}/: {e}")
        raise AssertionError  # unreachable
    now = os.fstat(fd)
    if (now.st_dev, now.st_ino) != (st.st_dev, st.st_ino):
        os.close(fd)
        die(f"refusing to use {shown}: it changed while it was being opened")
    return fd


def regular_file_in(dfd: int, name: str, shown: str) -> os.stat_result | None:
    """`lstat` of `name` in directory `dfd`: None when absent; refuses a
    symlink or anything but a regular file."""
    try:
        st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode):
        die(f"refusing to touch {shown}: it is a symbolic link")
    if not stat.S_ISREG(st.st_mode):
        die(f"refusing to touch {shown}: it is not a regular file")
    return st


def write_new(dfd: int, name: str, data: bytes, mode: int) -> None:
    """Create `name` in directory `dfd` (it must not exist: `O_EXCL`, and
    `O_NOFOLLOW` so not even a dangling symlink is followed) and fill it."""
    fd = os.open(name, os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=dfd)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fchmod(f.fileno(), mode)
        os.fsync(f.fileno())


def cmd_reset(number: str) -> int:
    path = exercise(number)
    name = path.name
    rel = f"./{path.relative_to(COURSE).as_posix()}"
    try:
        code, starter, err = run_bounded(["git", "-C", str(COURSE), "show", f"HEAD:{rel}"], 30)
    except OSError as e:
        die(f"cannot run git to restore {name}: {e}")
        raise AssertionError  # unreachable
    if code is None:
        die(f"git timed out restoring {name}")
    if code != 0:
        die(f"git has no committed starter for {name}: {err.strip()}")
    ex_shown = target_of(path)
    backup_shown = target_of(BACKUPS / name)
    exfd = open_pinned_dir(EXERCISES)
    try:
        st = regular_file_in(exfd, name, ex_shown)
        if st is None:
            die(f"no exercise {ex_shown}")
            raise AssertionError  # unreachable
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=exfd)
        except OSError as e:
            die(f"refusing to read {ex_shown}: {e}")
            raise AssertionError  # unreachable
        with os.fdopen(fd, "rb") as f:
            current = f.read().decode("utf-8", errors="surrogateescape")
        if current == starter:
            print(f"{name} is already the starter file.")
            return 0
        bfd = open_pinned_dir(BACKUPS, create=True)
        try:
            # The previous backup (a regular file only) gives way to this one.
            if regular_file_in(bfd, name, backup_shown) is not None:
                try:
                    os.unlink(name, dir_fd=bfd)
                except FileNotFoundError:
                    pass
            try:
                write_new(bfd, name, current.encode("utf-8", errors="surrogateescape"), 0o600)
            except FileExistsError:
                die(f"refusing to touch {backup_shown}: something was created there meanwhile")
        finally:
            os.close(bfd)
        # The starter goes to a fresh sibling first, then replaces the
        # exercise in one step: never a half-written lesson.
        tmp = f".{name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        try:
            write_new(exfd, tmp, starter.encode("utf-8"), stat.S_IMODE(st.st_mode))
            os.replace(tmp, name, src_dir_fd=exfd, dst_dir_fd=exfd)
        except BaseException:
            try:
                os.unlink(tmp, dir_fd=exfd)
            except FileNotFoundError:
                pass
            raise
    finally:
        os.close(exfd)
    print(f"Restored {ex_shown}; your previous version is in {backup_shown}.")
    return 0


# ---------------------------------------------------------------------------
# Verifying the course itself


def native_parity(ker: Ker, target: str, evaluated: Run) -> list[str]:
    """`--eval` output equals `--native-only --asan --stats` output, with `live_bytes=0`."""
    nat = ker(
        "run",
        "--native-only",
        "--asan",
        "--stats",
        target,
        extra_env={
            "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1:abort_on_error=0",
            "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
        },
    )
    problems: list[str] = []
    for marker in SANITIZER_MARKERS:
        if marker in nat.stderr:
            problems.append(f"native run triggered a sanitizer ({marker}):\n{nat.stderr.strip()}")
    if not nat.ok:
        problems.append(f"`ker run --native-only --asan --stats` failed:\n{nat.output()}")
        return problems
    lines = nat.stdout.splitlines()
    native_out = "".join(f"{line}\n" for line in lines if not line.startswith("STATS "))
    if native_out != evaluated.stdout:
        problems.append(f"--eval and native output differ.\n--- eval ---\n{evaluated.stdout}--- native ---\n{native_out}")
    exits = [line for line in lines if line.startswith("STATS label=exit ")]
    if not exits:
        problems.append(f"native run printed no `STATS label=exit` line:\n{nat.stdout}")
    else:
        m = re.search(r"\blive_bytes=(-?\d+)", exits[-1])
        if not m or int(m.group(1)) != 0:
            problems.append(f"native run leaked memory: {exits[-1]}")
    return problems


def verify_solution(ker: Ker, path: Path) -> list[str]:
    src = path.read_text(encoding="utf-8")
    target = target_of(path)
    problems: list[str] = []
    for args, label in ((("fmt", "--check", target), "ker fmt --check"), (("check", "--strict", target), "ker check --strict")):
        r = ker(*args)
        if not r.ok:
            problems.append(f"`{label}` failed:\n{r.output()}")
    if problems:
        return problems
    if has_tests(src):
        r = ker("test", "--no-cache", target)
        if not r.ok:
            problems.append(f"`ker test` failed:\n{r.output()}")
    if has_main(src):
        ev = ker("run", "--eval", target)
        if not ev.ok:
            problems.append(f"`ker run --eval` failed:\n{ev.output()}")
        else:
            problems.extend(native_parity(ker, target, ev))
    return problems


def verify_starter(ker: Ker, path: Path) -> list[str]:
    """A starter must parse and be canonically formatted, carry at least two
    hints, and fail as distributed (`ker check --strict` or `ker test`)."""
    target = target_of(path)
    problems: list[str] = []
    r = ker("fmt", "--check", target)
    if not r.ok:
        problems.append(f"starter is not canonically formatted (or does not parse):\n{r.output()}")
    if len(parse_header(path).hints) < 2:
        problems.append("starter needs at least two `// HINT n:` lines in its header")
    strict = ker("check", "--strict", target)
    if strict.ok:
        tested = ker("test", "--no-cache", target)
        if tested.ok:
            problems.append("starter passes `ker check --strict` and `ker test` as distributed: it is already solved")
    return problems


def cmd_verify(ker: Ker, jobs: int, only: str | None) -> int:
    exercises = discover(EXERCISES)
    solutions = discover(SOLUTIONS)
    failures: list[str] = []
    expected = [f"{i:02d}" for i in range(1, LESSON_COUNT + 1)]
    if only is None and sorted(exercises) != expected:
        failures.append(f"exercises/ must hold lessons 01..{LESSON_COUNT}, found {sorted(exercises)}")
    if only is None and sorted(solutions) != expected:
        failures.append(f"solutions/ must hold lessons 01..{LESSON_COUNT}, found {sorted(solutions)}")
    if only is not None and (only not in exercises or only not in solutions):
        failures.append(f"lesson {only} needs both an exercise and a solution")
    for number in sorted(set(exercises) & set(solutions)):
        if exercises[number].name != solutions[number].name:
            failures.append(f"lesson {number}: exercise `{exercises[number].name}` and solution `{solutions[number].name}` differ in name")
    numbers = [n for n in expected if n in exercises and n in solutions and (only is None or n == only)]
    tasks = [("solution", n, solutions[n]) for n in numbers] + [("starter", n, exercises[n]) for n in numbers]

    def work(task: tuple[str, str, Path]) -> tuple[str, str, Path, list[str]]:
        kind, number, path = task
        problems = verify_solution(ker, path) if kind == "solution" else verify_starter(ker, path)
        return kind, number, path, problems

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(work, tasks))
    for kind, number, path, problems in results:
        status = "ok  " if not problems else "FAIL"
        what = "passes every gate" if kind == "solution" else "fails as distributed"
        print(f"{status} {kind:<8} {number} {path.name}: {what if not problems else 'see below'}")
        for p in problems:
            failures.append(f"{kind} {path.relative_to(ROOT)}: {p}")
    print()
    if failures:
        for f in failures:
            print(f"FAIL {f}\n")
        print(f"verify-solutions: {len(failures)} problem(s)")
        return 1
    print(f"verify-solutions: {len(numbers)} solution(s) pass fmt, strict check, tests and eval/native ASan parity "
          f"(live_bytes=0); {len(numbers)} starter(s) fail as distributed")
    return 0


# ---------------------------------------------------------------------------


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python3 course/check.py", description="The hands-on Ker course runner.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--next", action="store_true", help="check lessons in order and show the first unfinished one (the default)")
    mode.add_argument("--list", action="store_true", help="show a [x]/[ ] checklist of every lesson")
    mode.add_argument("--hint", metavar="NN", help="print the tiered hints of lesson NN")
    mode.add_argument("--reset", metavar="NN", help="restore lesson NN's starter file from git (your version is backed up)")
    mode.add_argument("--verify-solutions", action="store_true", help="check every solution and every starter (the course's CI gate)")
    ap.add_argument("--lesson", metavar="NN", help="check lesson NN only (with --verify-solutions: verify only NN)")
    ap.add_argument("--tier", type=int, metavar="N", help="with --hint: show only the first N hints")
    ap.add_argument("--ker", metavar="PATH", help="the ker binary (default: target/release/ker, then target/debug/ker, then PATH)")
    ap.add_argument("--timeout", type=float, default=30.0, metavar="SECS", help="time limit for each ker run (default 30)")
    ap.add_argument("--jobs", type=int, default=4, metavar="N", help="parallel checks for --list and --verify-solutions (default 4)")
    args = ap.parse_args(argv)

    if args.hint:
        return cmd_hint(resolve(args.hint), args.tier)
    if args.reset:
        return cmd_reset(resolve(args.reset))
    ker = Ker(find_ker(args.ker), args.timeout)
    jobs = max(1, args.jobs)
    if args.verify_solutions:
        return cmd_verify(ker, jobs, resolve(args.lesson) if args.lesson else None)
    if args.list:
        return cmd_list(ker, jobs)
    if args.lesson:
        return cmd_lesson(ker, resolve(args.lesson))
    return cmd_next(ker)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
