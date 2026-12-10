//! v1.1 Wave 11-2B: the interactive Ker course (`course/`).
//!
//! The CI gate for the course: every lesson has a starter exercise and a
//! reference solution under the same name; every starter fails as
//! distributed; every solution passes `ker fmt --check`, `ker check
//! --strict` and `ker test`, and prints the same output on the evaluator as
//! on a native ASan build that ends with `live_bytes=0`. The Python checker
//! (`course/check.py`) is driven end to end as well.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const KER: &str = env!("CARGO_BIN_EXE_ker");
const LESSONS: usize = 20;
const SANITIZER_MARKERS: [&str; 4] = ["AddressSanitizer", "runtime error:", "LeakSanitizer", "UndefinedBehaviorSanitizer"];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn course() -> PathBuf {
    root().join("course")
}

/// The lesson files of `course/<sub>/`, by two-digit number.
fn lessons(sub: &str) -> BTreeMap<String, PathBuf> {
    let dir = course().join(sub);
    let mut found = BTreeMap::new();
    for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display())) {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let numbered = name.len() > 3 && name.as_bytes()[..2].iter().all(u8::is_ascii_digit) && name.as_bytes()[2] == b'_';
        if numbered && name.ends_with(".ker") {
            let previous = found.insert(name[..2].to_string(), path.clone());
            assert!(previous.is_none(), "two files for lesson {} in {}", &name[..2], dir.display());
        }
    }
    found
}

fn expected_numbers() -> Vec<String> {
    (1..=LESSONS).map(|n| format!("{n:02}")).collect()
}

/// The path ker is given: relative to the repository root, its working
/// directory, as `course/check.py` does.
fn rel(path: &Path) -> String {
    path.strip_prefix(root()).unwrap_or(path).to_string_lossy().into_owned()
}

fn ker(args: &[&str], extra_env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(KER);
    cmd.args(args).current_dir(root()).env("KER_MEM_LIMIT_MB", "1024");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().unwrap_or_else(|e| panic!("spawn ker {args:?}: {e}"))
}

fn check_py(args: &[&str]) -> Output {
    Command::new("python3")
        .arg("course/check.py")
        .args(args)
        .current_dir(root())
        .env("KER_MEM_LIMIT_MB", "1024")
        .output()
        .unwrap_or_else(|e| panic!("spawn python3 course/check.py {args:?}: {e}"))
}

fn report(o: &Output) -> String {
    format!(
        "exit {:?}\n--- stdout ---\n{}\n--- stderr ---\n{}",
        o.status.code(),
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

fn has_main(src: &str) -> bool {
    src.lines().any(|l| l.starts_with("fn main("))
}

fn has_tests(src: &str) -> bool {
    src.lines().any(|l| {
        l.starts_with("test \"") || l.starts_with("test laws ") || l.starts_with("itest \"") || l.trim_start().starts_with("law ")
    })
}

/// The `// HINT n:` lines of a lesson's leading comment block.
fn hint_count(src: &str) -> usize {
    src.lines()
        .take_while(|l| l.starts_with("//") && !l.starts_with("///"))
        .filter(|l| l.strip_prefix("// HINT ").is_some_and(|rest| rest.split_once(':').is_some_and(|(n, _)| n.parse::<u32>().is_ok())))
        .count()
}

/// Run `f` on every item on a small worker pool; the problems it reports,
/// in item order.
fn par_problems<T: Sync>(items: &[T], f: impl Fn(&T) -> Vec<String> + Sync) -> Vec<String> {
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<(usize, Vec<String>)>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= items.len() {
                    break;
                }
                let problems = f(&items[i]);
                results.lock().unwrap().push((i, problems));
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|(i, _)| *i);
    results.into_iter().flat_map(|(_, p)| p).collect()
}

fn assert_no_problems(what: &str, problems: Vec<String>) {
    assert!(problems.is_empty(), "{what}: {} problem(s)\n\n{}", problems.len(), problems.join("\n\n"));
}

// ---------------------------------------------------------------------------
// Layout

#[test]
fn every_lesson_has_an_exercise_and_a_solution_with_matching_names() {
    let exercises = lessons("exercises");
    let solutions = lessons("solutions");
    let expected = expected_numbers();
    assert_eq!(exercises.keys().cloned().collect::<Vec<_>>(), expected, "course/exercises/ must hold lessons 01..{LESSONS}");
    assert_eq!(solutions.keys().cloned().collect::<Vec<_>>(), expected, "course/solutions/ must hold lessons 01..{LESSONS}");
    let mut units = Vec::new();
    for n in &expected {
        let (ex, sol) = (&exercises[n], &solutions[n]);
        assert_eq!(ex.file_name(), sol.file_name(), "lesson {n}: exercise and solution names differ");
        let ex_src = std::fs::read_to_string(ex).unwrap();
        let sol_src = std::fs::read_to_string(sol).unwrap();
        let ex_lines: Vec<&str> = ex_src.lines().take(2).collect();
        let sol_lines: Vec<&str> = sol_src.lines().take(2).collect();
        assert!(ex_lines[0].starts_with(&format!("// {n} · ")), "{}: first line must be `// {n} · Title`, not {:?}", rel(ex), ex_lines[0]);
        assert!(
            sol_lines[0].starts_with(&format!("// Lesson {n} · ")) && sol_lines[0].ends_with("(reference solution)"),
            "{}: first line must be `// Lesson {n} · Title (reference solution)`, not {:?}",
            rel(sol),
            sol_lines[0]
        );
        for (path, line) in [(ex, ex_lines[1]), (sol, sol_lines[1])] {
            assert!(line.starts_with("// Unit "), "{}: second line must name the unit, not {line:?}", rel(path));
        }
        units.push(ex_lines[1].split(" · ").next().unwrap().to_string());
    }
    let mut seen = units.clone();
    seen.dedup();
    let want: Vec<String> = (1..=6).map(|u| format!("// Unit {u}")).collect();
    assert_eq!(seen, want, "the lessons must run through Units 1..6 in order");
    assert!(course().join("README.md").is_file(), "course/README.md is missing");
}

// ---------------------------------------------------------------------------
// Starters

#[test]
fn every_starter_fails_as_distributed() {
    let exercises: Vec<(String, PathBuf)> = lessons("exercises").into_iter().collect();
    assert_eq!(exercises.len(), LESSONS);
    let problems = par_problems(&exercises, |(n, path)| {
        let target = rel(path);
        let src = std::fs::read_to_string(path).unwrap();
        let mut problems = Vec::new();
        let fmt = ker(&["fmt", "--check", &target], &[]);
        if !fmt.status.success() {
            problems.push(format!("starter {n} ({target}) is not canonically formatted, or does not parse:\n{}", report(&fmt)));
        }
        if hint_count(&src) < 2 {
            problems.push(format!("starter {n} ({target}) needs at least two `// HINT n:` lines in its header"));
        }
        let strict = ker(&["check", "--strict", &target], &[]);
        if strict.status.success() {
            if !has_tests(&src) {
                problems.push(format!("starter {n} ({target}) passes `ker check --strict` and has no tests: it is already solved"));
            } else {
                let tested = ker(&["test", "--no-cache", &target], &[]);
                if tested.status.success() {
                    problems.push(format!("starter {n} ({target}) passes `ker check --strict` and `ker test`: it is already solved"));
                }
            }
        }
        problems
    });
    assert_no_problems("starters", problems);
}

// ---------------------------------------------------------------------------
// Solutions

#[test]
fn every_solution_passes_fmt_strict_check_and_its_tests() {
    let solutions: Vec<(String, PathBuf)> = lessons("solutions").into_iter().collect();
    assert_eq!(solutions.len(), LESSONS);
    let problems = par_problems(&solutions, |(n, path)| {
        let target = rel(path);
        let src = std::fs::read_to_string(path).unwrap();
        let mut problems = Vec::new();
        for (args, label) in [(vec!["fmt", "--check", target.as_str()], "ker fmt --check"), (vec!["check", "--strict", target.as_str()], "ker check --strict")] {
            let o = ker(&args, &[]);
            if !o.status.success() {
                problems.push(format!("solution {n} ({target}): `{label}` failed:\n{}", report(&o)));
            }
        }
        if !has_tests(&src) {
            problems.push(format!("solution {n} ({target}) has no tests"));
        } else if problems.is_empty() {
            let o = ker(&["test", "--no-cache", &target], &[]);
            let out = String::from_utf8_lossy(&o.stdout);
            if !o.status.success() || !out.contains(" 0 failed") {
                problems.push(format!("solution {n} ({target}): `ker test` failed:\n{}", report(&o)));
            }
        }
        problems
    });
    assert_no_problems("solutions", problems);
}

/// `ker run --eval` and `ker run --native-only --asan --stats` print the
/// same lines (apart from `STATS`), no sanitizer fires, and the native run
/// ends with `live_bytes=0`.
fn eval_native_parity(n: &str, path: &Path) -> Vec<String> {
    let target = rel(path);
    let ev = ker(&["run", "--eval", &target], &[]);
    if !ev.status.success() {
        return vec![format!("solution {n} ({target}): `ker run --eval` failed:\n{}", report(&ev))];
    }
    let nat = ker(
        &["run", "--native-only", "--asan", "--stats", &target],
        &[("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0"), ("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")],
    );
    let mut problems = Vec::new();
    let nat_err = String::from_utf8_lossy(&nat.stderr);
    for marker in SANITIZER_MARKERS {
        if nat_err.contains(marker) {
            problems.push(format!("solution {n} ({target}): the native run triggered a sanitizer ({marker}):\n{nat_err}"));
        }
    }
    if !nat.status.success() {
        problems.push(format!("solution {n} ({target}): `ker run --native-only --asan --stats` failed:\n{}", report(&nat)));
        return problems;
    }
    let nat_out = String::from_utf8_lossy(&nat.stdout);
    let native_lines: String = nat_out.lines().filter(|l| !l.starts_with("STATS ")).map(|l| format!("{l}\n")).collect();
    let eval_out = String::from_utf8_lossy(&ev.stdout);
    if native_lines != eval_out {
        problems.push(format!("solution {n} ({target}): --eval and native output differ\n--- eval ---\n{eval_out}--- native ---\n{native_lines}"));
    }
    match nat_out.lines().filter(|l| l.starts_with("STATS label=exit ")).last() {
        None => problems.push(format!("solution {n} ({target}): the native run printed no `STATS label=exit` line:\n{nat_out}")),
        Some(exit) => {
            let live = exit.split_whitespace().find_map(|kv| kv.strip_prefix("live_bytes=")).and_then(|v| v.parse::<i64>().ok());
            if live != Some(0) {
                problems.push(format!("solution {n} ({target}): the native run leaked memory: {exit}"));
            }
        }
    }
    problems
}

#[test]
fn every_solution_runs_the_same_on_eval_and_native_asan_without_leaks() {
    let solutions: Vec<(String, PathBuf)> = lessons("solutions").into_iter().collect();
    assert_eq!(solutions.len(), LESSONS);
    let problems = par_problems(&solutions, |(n, path)| {
        let src = std::fs::read_to_string(path).unwrap();
        if !has_main(&src) {
            return vec![format!("solution {n} ({}) has no `main` to run", rel(path))];
        }
        eval_native_parity(n, path)
    });
    assert_no_problems("eval/native parity", problems);
}

// ---------------------------------------------------------------------------
// The Python checker

#[test]
fn the_checker_verifies_every_solution_and_starter() {
    let o = check_py(&["--verify-solutions", "--ker", KER]);
    assert!(o.status.success(), "python3 course/check.py --verify-solutions failed:\n{}", report(&o));
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(
        out.contains(&format!("verify-solutions: {LESSONS} solution(s) pass")) && out.contains(&format!("{LESSONS} starter(s) fail as distributed")),
        "{out}"
    );
}

#[test]
fn the_checker_lists_every_lesson_by_unit() {
    let o = check_py(&["--list", "--ker", KER]);
    assert!(o.status.success(), "python3 course/check.py --list failed:\n{}", report(&o));
    let out = String::from_utf8_lossy(&o.stdout);
    for unit in 1..=6 {
        assert!(out.contains(&format!("\nUnit {unit} · ")), "--list is missing Unit {unit}:\n{out}");
    }
    let rows = out.lines().filter(|l| l.starts_with("  [x] ") || l.starts_with("  [ ] ")).count();
    assert_eq!(rows, LESSONS, "--list must show one row per lesson:\n{out}");
    for n in expected_numbers() {
        assert!(out.contains(&format!("] {n} · ")), "--list is missing lesson {n}:\n{out}");
    }
    assert!(out.contains(&format!("/{LESSONS} lessons complete.")), "{out}");
}

#[test]
fn the_checker_prints_tiered_hints() {
    let o = check_py(&["--hint", "01"]);
    assert!(o.status.success(), "python3 course/check.py --hint 01 failed:\n{}", report(&o));
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(out.contains("Hints for lesson 01 · ") && out.contains("HINT 1: ") && out.contains("HINT 2: "), "{out}");

    let o = check_py(&["--hint", "20", "--tier", "1"]);
    assert!(o.status.success(), "python3 course/check.py --hint 20 --tier 1 failed:\n{}", report(&o));
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(out.contains("HINT 1: ") && !out.contains("HINT 2: ") && out.contains("--hint 20 --tier 2"), "{out}");
}

#[test]
fn the_checker_reports_an_unfinished_lesson() {
    let o = check_py(&["--lesson", "18", "--ker", KER]);
    let out = String::from_utf8_lossy(&o.stdout);
    assert_eq!(o.status.code(), Some(1), "an unfinished lesson exits 1:\n{}", report(&o));
    assert!(out.contains("Lesson 18 · Typed tensors and shapes") && out.contains("[ ] Not done yet"), "{out}");
    assert!(out.contains("typed hole(s) left to fill") && out.contains("python3 course/check.py --hint 18"), "{out}");
}

static COPIES: AtomicUsize = AtomicUsize::new(0);

/// A throwaway copy of the course (the checker, exercises and solutions)
/// committed to a git repository of its own, so `--reset` and edited
/// lessons never touch the real course. Removed on drop.
struct CourseCopy(PathBuf);

impl CourseCopy {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("ker-v11-course-{tag}-{}-{}", std::process::id(), COPIES.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dir = dir.canonicalize().unwrap();
        let copy = CourseCopy(dir);
        std::fs::create_dir_all(copy.course()).unwrap();
        std::fs::copy(course().join("check.py"), copy.course().join("check.py")).unwrap();
        for sub in ["exercises", "solutions"] {
            std::fs::create_dir_all(copy.course().join(sub)).unwrap();
            for path in lessons(sub).values() {
                std::fs::copy(path, copy.course().join(sub).join(path.file_name().unwrap())).unwrap();
            }
        }
        copy.git(&["init", "-q"]);
        copy.git(&["add", "course"]);
        copy.git(&["-c", "user.name=course", "-c", "user.email=course@example.invalid", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "starters"]);
        copy
    }

    fn course(&self) -> PathBuf {
        self.0.join("course")
    }

    fn git(&self, args: &[&str]) {
        let o = Command::new("git")
            .args(args)
            .current_dir(&self.0)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .output()
            .unwrap_or_else(|e| panic!("spawn git {args:?}: {e}"));
        assert!(o.status.success(), "git {args:?}:\n{}", report(&o));
    }

    fn check_py(&self, args: &[&str]) -> Output {
        Command::new("python3")
            .arg("course/check.py")
            .args(args)
            .current_dir(&self.0)
            .env("KER_MEM_LIMIT_MB", "1024")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .output()
            .unwrap_or_else(|e| panic!("spawn python3 course/check.py {args:?}: {e}"))
    }
}

impl Drop for CourseCopy {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// `--reset` refuses a symlinked exercise, backup file or either parent
/// directory, and writes nothing through it: an outside file the link
/// points at keeps its bytes, and so does the learner's exercise. With
/// plain directories it restores the starter and keeps a private backup.
#[test]
fn the_checker_reset_refuses_symlinks_without_clobbering_outside_files() {
    use std::os::unix::fs::{symlink, PermissionsExt};
    let c = CourseCopy::new("reset");
    let name = "01_values_and_arithmetic.ker";
    let ex = c.course().join("exercises").join(name);
    let backups = c.course().join(".backup");
    let starter = read(&ex);
    let edited = format!("{starter}// my own work\n");
    std::fs::write(&ex, &edited).unwrap();
    let outside = c.0.join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    let sentinel = outside.join(name);
    std::fs::write(&sentinel, "SENTINEL\n").unwrap();
    let refused = |what: &str| {
        let o = c.check_py(&["--reset", "01"]);
        let err = String::from_utf8_lossy(&o.stderr).into_owned();
        assert!(!o.status.success(), "{what}: --reset must refuse:\n{}", report(&o));
        assert!(err.contains("symbolic link"), "{what}:\n{}", report(&o));
        assert_eq!(read(&sentinel), "SENTINEL\n", "{what}: the outside file was written");
    };

    // 1. `.backup/<lesson>` is a symlink to an outside file.
    std::fs::create_dir_all(&backups).unwrap();
    symlink(&sentinel, backups.join(name)).unwrap();
    refused(".backup/<lesson> symlink");
    assert_eq!(read(&ex), edited, "the exercise must be untouched when the backup is refused");
    std::fs::remove_file(backups.join(name)).unwrap();
    std::fs::remove_dir(&backups).unwrap();

    // 2. `.backup` itself is a symlink to an outside directory.
    symlink(&outside, &backups).unwrap();
    refused(".backup symlink");
    assert_eq!(read(&ex), edited);
    std::fs::remove_file(&backups).unwrap();

    // 3. The exercise is a symlink to an outside file.
    std::fs::remove_file(&ex).unwrap();
    symlink(&sentinel, &ex).unwrap();
    refused("exercise symlink");
    assert!(!backups.join(name).exists(), "nothing may be backed up through a refused exercise");
    std::fs::remove_file(&ex).unwrap();
    std::fs::write(&ex, &edited).unwrap();

    // 4. `exercises/` is a symlink to a directory elsewhere.
    let real = c.course().join("exercises-real");
    std::fs::rename(c.course().join("exercises"), &real).unwrap();
    symlink(&real, c.course().join("exercises")).unwrap();
    refused("exercises/ symlink");
    assert_eq!(read(&real.join(name)), edited);
    std::fs::remove_file(c.course().join("exercises")).unwrap();
    std::fs::rename(&real, c.course().join("exercises")).unwrap();

    // Plain directories: the starter is back, the edit is in a private backup.
    let o = c.check_py(&["--reset", "01"]);
    assert!(o.status.success(), "{}", report(&o));
    assert_eq!(read(&ex), starter);
    assert_eq!(read(&backups.join(name)), edited);
    let mode = std::fs::symlink_metadata(backups.join(name)).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600, "the backup is private");
    // A second edit replaces the (regular) backup.
    std::fs::write(&ex, format!("{starter}// second try\n")).unwrap();
    let o = c.check_py(&["--reset", "01"]);
    assert!(o.status.success(), "{}", report(&o));
    assert_eq!(read(&backups.join(name)), format!("{starter}// second try\n"));
    assert_eq!(read(&sentinel), "SENTINEL\n");
    let leftovers: Vec<String> = std::fs::read_dir(c.course().join("exercises"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "temporary files left behind: {leftovers:?}");
}

/// The canonical solution without its `test` blocks still passes `ker
/// check --strict` and `ker test` (which then runs nothing), but the lesson
/// is not complete: its tests are part of what it asks for.
#[test]
fn the_checker_does_not_complete_a_lesson_whose_tests_were_deleted() {
    let c = CourseCopy::new("notests");
    let name = "02_pipelines_and_local_var.ker";
    let solution = read(&course().join("solutions").join(name));
    let ex = c.course().join("exercises").join(name);

    std::fs::write(&ex, &solution).unwrap();
    let o = c.check_py(&["--lesson", "02", "--ker", KER]);
    assert!(o.status.success(), "the solution completes the lesson:\n{}", report(&o));
    assert!(String::from_utf8_lossy(&o.stdout).contains("Lesson 02 is complete"), "{}", report(&o));

    let mut stripped = String::new();
    let mut in_test = false;
    for line in solution.lines() {
        if line.starts_with("test \"") || line.starts_with("test laws ") || line.starts_with("itest \"") {
            in_test = true;
        }
        if !in_test {
            stripped.push_str(line);
            stripped.push('\n');
        }
        if in_test && line == "}" {
            in_test = false;
        }
    }
    assert!(!stripped.contains("test \"") && stripped.len() < solution.len(), "{stripped}");
    std::fs::write(&ex, &stripped).unwrap();
    let o = c.check_py(&["--lesson", "02", "--ker", KER]);
    let out = String::from_utf8_lossy(&o.stdout);
    assert_eq!(o.status.code(), Some(1), "a lesson without its tests is unfinished:\n{}", report(&o));
    assert!(out.contains("[ ] Not done yet") && out.contains("ran none"), "{}", report(&o));
}
