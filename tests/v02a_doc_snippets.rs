//! CI doc-test gate (PLAN_V1.md §8.3):
//! - Every fenced ```ker block in TUTORIAL.md and docs/reference/*.md
//!   must typecheck with zero errors, run its `test` blocks cleanly (if any), and execute
//!   `main` cleanly (if present). Chapter 2 additionally requires canonical formatting
//!   and native execution with exact evaluator/native stdout parity.
//! - Every `examples/*.ker` file must pass `ker fmt --check` and `ker check`; examples
//!   with `test` blocks must pass `ker test`; runnable examples (all except the intentional
//!   typed-hole demo `06_typed_hole_demo.ker`) must pass `ker run`.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::BuiltCommandExt;

use ker::driver;
use ker::eval::{self, CaptureHost};
use ker::lower;
use ker::native::{self, NativeOptions};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn ker_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ker"))
}

fn extract_ker_fences(markdown: &str) -> Vec<(usize, String)> {
    let mut blocks = Vec::new();
    let mut in_ker = false;
    let mut start_line = 0;
    let mut buf = String::new();
    for (idx, line) in markdown.lines().enumerate() {
        let trimmed = line.trim();
        if !in_ker {
            if trimmed == "```ker" {
                in_ker = true;
                start_line = idx + 1;
                buf.clear();
            }
        } else if trimmed == "```" {
            blocks.push((start_line, buf.clone()));
            in_ker = false;
        } else {
            buf.push_str(line);
            buf.push('\n');
        }
    }
    assert!(!in_ker, "unterminated ```ker code fence");
    blocks
}

fn check_doc_snippets(rel_path: &str, min_blocks: usize, native_parity: bool) {
    check_doc_snippets_inner(rel_path, min_blocks, native_parity, false);
}

fn check_doc_snippets_inner(rel_path: &str, min_blocks: usize, native_parity: bool, asan_stats: bool) {
    let path = repo_root().join(rel_path);
    let md = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", path.display(), e));
    let blocks = extract_ker_fences(&md);
    assert!(
        blocks.len() >= min_blocks,
        "{} had only {} ```ker blocks (expected >= {})",
        rel_path,
        blocks.len(),
        min_blocks
    );

    let safe_tag = rel_path.replace(['/', '.', '-'], "_");
    let tmp_dir = std::env::temp_dir().join(format!("ker-doctest-{}-{}", std::process::id(), safe_tag));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    for (i, (line, src)) in blocks.iter().enumerate() {
        let label = format!("{}:L{} (block #{})", rel_path, line, i + 1);
        let checked = driver::check_str(&label, src);
        assert!(
            checked.ok(),
            "doc snippet {} failed `ker check`:\n{}\n--- source ---\n{}",
            label,
            checked.render(),
            src
        );

        let file_path = tmp_dir.join(format!("doc_{}_{}.ker", rel_path.replace(['/', '.'], "_"), i));
        std::fs::write(&file_path, src).unwrap();

        if native_parity {
            let out = Command::new(ker_bin())
                .args(["fmt", "--check", file_path.to_str().unwrap()])
                .output()
                .expect("spawn ker fmt --check");
            assert!(
                out.status.success(),
                "doc snippet {} failed `ker fmt --check`:\n{}",
                label,
                String::from_utf8_lossy(&out.stderr),
            );
        }

        if src.contains("fn main(") {
            let prog = lower::lower_program(&checked).unwrap_or_else(|ds| {
                panic!(
                    "doc snippet {} failed lowering: {:?}",
                    label,
                    ds.iter().map(|d| d.message.clone()).collect::<Vec<_>>()
                )
            });
            let mut host = CaptureHost::default();
            eval::run_main_with(&prog, &mut host)
                .unwrap_or_else(|e| panic!("doc snippet {} trapped in main: {}", label, e));

            if native_parity {
                if asan_stats {
                    let ev = Command::new(ker_bin())
                        .args(["run", "--eval", file_path.to_str().unwrap()])
                        .output()
                        .expect("spawn ker run --eval");
                    assert!(
                        ev.status.success(),
                        "doc snippet {} failed `ker run --eval`:\nstdout:\n{}\nstderr:\n{}",
                        label,
                        String::from_utf8_lossy(&ev.stdout),
                        String::from_utf8_lossy(&ev.stderr),
                    );
                    let nat = Command::new(ker_bin())
                        .args(["run", "--native-only", "--asan", "--stats", file_path.to_str().unwrap()])
                        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
                        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
                        .output()
                        .expect("spawn ker run --native-only --asan --stats");
                    let nat_err = String::from_utf8_lossy(&nat.stderr);
                    for bad in ["AddressSanitizer", "runtime error:", "LeakSanitizer", "UndefinedBehaviorSanitizer"] {
                        assert!(!nat_err.contains(bad), "doc snippet {} sanitizer report:\n{}", label, nat_err);
                    }
                    assert!(
                        nat.status.success(),
                        "doc snippet {} failed `ker run --native-only --asan --stats`:\nstdout:\n{}\nstderr:\n{}",
                        label,
                        String::from_utf8_lossy(&nat.stdout),
                        nat_err,
                    );
                    let ev_out = String::from_utf8_lossy(&ev.stdout);
                    let nat_raw = String::from_utf8_lossy(&nat.stdout);
                    let nat_out: String = nat_raw.lines().filter(|l| !l.starts_with("STATS ")).map(|l| format!("{l}\n")).collect();
                    assert_eq!(
                        ev_out.as_ref(),
                        nat_out.as_str(),
                        "doc snippet {} evaluator/native stdout mismatch",
                        label,
                    );
                    assert_eq!(
                        host.stdout,
                        ev_out.as_ref(),
                        "doc snippet {} in-process/CLI evaluator stdout mismatch",
                        label,
                    );
                    let exit_line = nat_raw
                        .lines()
                        .find(|l| l.starts_with("STATS label=exit "))
                        .unwrap_or_else(|| panic!("doc snippet {} missing STATS label=exit line:\n{}", label, nat_raw));
                    let live_bytes: i64 = exit_line
                        .split_whitespace()
                        .find_map(|kv| kv.strip_prefix("live_bytes="))
                        .and_then(|v| v.parse().ok())
                        .unwrap_or_else(|| panic!("doc snippet {} missing live_bytes in: {}", label, exit_line));
                    assert_eq!(live_bytes, 0, "doc snippet {} leaked native heap bytes:\n{}", label, exit_line);
                    if let Some(dev_live) = exit_line
                        .split_whitespace()
                        .find_map(|kv| kv.strip_prefix("device_live_bytes="))
                        .and_then(|v| v.parse::<i64>().ok())
                    {
                        assert_eq!(dev_live, 0, "doc snippet {} leaked device bytes:\n{}", label, exit_line);
                    }
                } else {
                    let report = native::build_binary(
                        &prog,
                        &NativeOptions {
                            output: tmp_dir.join(format!("doc_native_{}", i)),
                            ..NativeOptions::default()
                        },
                    )
                    .unwrap_or_else(|e| panic!("doc snippet {} failed native build: {}", label, e));
                    let out = Command::new(&report.binary_path)
                        .output_built()
                        .expect("run native doc snippet");
                    assert!(
                        out.status.success(),
                        "doc snippet {} failed native run:\nstdout:\n{}\nstderr:\n{}",
                        label,
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr),
                    );
                    assert_eq!(
                        host.stdout.as_bytes(),
                        out.stdout.as_slice(),
                        "doc snippet {} evaluator/native stdout mismatch",
                        label,
                    );
                    let _ = std::fs::remove_file(&report.binary_path);
                }
            }
        }

        if src.contains("\ntest \"") || src.starts_with("test \"") {
            let out = Command::new(ker_bin())
                .args(["test", file_path.to_str().unwrap()])
                .output()
                .expect("spawn ker test");
            assert!(
                out.status.success(),
                "doc snippet {} failed `ker test`:\nstdout:\n{}\nstderr:\n{}",
                label,
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
        }

        let _ = std::fs::remove_file(&file_path);
    }
    let _ = std::fs::remove_dir(&tmp_dir);
}

#[test]
fn tutorial_ker_snippets_all_check_test_and_run() {
    check_doc_snippets("TUTORIAL.md", 8, false);
}

#[test]
fn reference_ch1_ker_snippets_check() {
    check_doc_snippets("docs/reference/01-surface-and-effects.md", 1, false);
}

#[test]
fn reference_ch2_ker_snippets_check_and_run_natively() {
    check_doc_snippets("docs/reference/02-memory-fbip-ffi.md", 6, true);
}

#[test]
fn reference_ch3_ker_snippets_check_test_and_run() {
    check_doc_snippets("docs/reference/03-packages-and-tools.md", 6, false);
}

/// `ker doc --test` runs the same chapter as doctests (v0.4).
#[test]
fn reference_ch3_passes_ker_doc_test() {
    let out = Command::new(ker_bin())
        .args(["doc", "--test", "docs/reference/03-packages-and-tools.md"])
        .current_dir(repo_root())
        .output()
        .expect("spawn ker doc --test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "ker doc --test failed:\n{}\n{}", stdout, String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("0 failed"), "{}", stdout);
}

/// Chapter 4 (v0.6): concurrency, `Net`, `std::process`, record/replay and
/// the `use std::...` modules. Every block is canonically formatted and
/// runs on both backends with identical stdout.
#[test]
fn reference_ch4_ker_snippets_check_test_and_run_natively() {
    // v1.0-final: 8 with the `where Send[a]` example (section 1.1); 9 with
    // the `where Pure[e]` one.
    check_doc_snippets("docs/reference/04-concurrency-and-stdlib.md", 9, true);
}

#[test]
fn reference_ch4_passes_ker_doc_test() {
    let out = Command::new(ker_bin())
        .args(["doc", "--test", "docs/reference/04-concurrency-and-stdlib.md"])
        .current_dir(repo_root())
        .output()
        .expect("spawn ker doc --test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "ker doc --test failed:\n{}\n{}", stdout, String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("9 passed, 0 failed"), "{}", stdout);
}

/// Chapter 5 (v0.8): typed index sets, pure tensors, comprehensions,
/// compile-time AD, `@exact`/`@kernel`, StableHLO export and `[numerical]`.
/// Every block is canonically formatted and passes `--eval == --native-only --asan --stats`
/// with `live_bytes == 0`.
#[test]
fn reference_ch5_ker_snippets_check_test_and_run_natively() {
    check_doc_snippets_inner("docs/reference/05-tensors-and-ad.md", 10, true, true);
}

#[test]
fn reference_ch5_passes_ker_doc_test() {
    let out = Command::new(ker_bin())
        .args(["doc", "--test", "docs/reference/05-tensors-and-ad.md"])
        .current_dir(repo_root())
        .output()
        .expect("spawn ker doc --test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "ker doc --test failed:\n{}\n{}", stdout, String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("10 passed, 0 failed"), "{}", stdout);
}

/// Chapter 6 (v1.1): hardware acceleration, scoped `Device@d` sessions,
/// F32/F16/BF16/F64 AD kernels, buffer donation, synchronous bounds guards,
/// and `ker.caps` SHA-256 plugin pinning. Every runnable block is canonically
/// formatted and passes `--eval == --native-only --asan --stats` with
/// `live_bytes == 0` and `device_live_bytes == 0`.
#[test]
fn reference_ch6_ker_snippets_check_test_and_run_natively() {
    check_doc_snippets_inner("docs/reference/06-hardware-acceleration.md", 4, true, true);
}

#[test]
fn reference_ch6_passes_ker_doc_test() {
    let out = Command::new(ker_bin())
        .args(["doc", "--test", "docs/reference/06-hardware-acceleration.md"])
        .current_dir(repo_root())
        .env("KER_MEM_LIMIT_MB", "1024")
        .output()
        .expect("spawn ker doc --test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "ker doc --test failed:\n{}\n{}", stdout, String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("10 passed, 0 failed, 0 skipped"), "{}", stdout);
}

#[test]
fn all_examples_pass_fmt_check_test_and_run() {
    let examples_dir = repo_root().join("examples");
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&examples_dir)
        .expect("read examples/")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("ker"))
        .collect();
    entries.sort();
    assert!(entries.len() >= 10, "expected >= 10 examples, got {}", entries.len());

    let bin = ker_bin();
    for path in entries {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let src = std::fs::read_to_string(&path).unwrap();

        // 1. Canonical formatting
        let fmt = Command::new(&bin)
            .args(["fmt", "--check", path.to_str().unwrap()])
            .output()
            .expect("spawn ker fmt --check");
        assert!(
            fmt.status.success(),
            "example {} failed `ker fmt --check`:\n{}",
            name,
            String::from_utf8_lossy(&fmt.stderr)
        );

        // 2. Type/effect/contract check
        let chk = Command::new(&bin)
            .args(["check", path.to_str().unwrap()])
            .output()
            .expect("spawn ker check");
        assert!(
            chk.status.success(),
            "example {} failed `ker check`:\n{}{}",
            name,
            String::from_utf8_lossy(&chk.stdout),
            String::from_utf8_lossy(&chk.stderr)
        );

        // 3. Unit & property tests (when present)
        if src.contains("\ntest \"") || src.starts_with("test \"") {
            let tst = Command::new(&bin)
                .args(["test", path.to_str().unwrap()])
                .output()
                .expect("spawn ker test");
            assert!(
                tst.status.success(),
                "example {} failed `ker test`:\n{}{}",
                name,
                String::from_utf8_lossy(&tst.stdout),
                String::from_utf8_lossy(&tst.stderr)
            );
        }

        // 4. Runnable main (all except intentional typed-hole demo)
        if Path::new(&name).file_name().and_then(|s| s.to_str()) != Some("06_typed_hole_demo.ker")
            && src.contains("fn main(")
        {
            let run = Command::new(&bin)
                .args(["run", path.to_str().unwrap()])
                .output()
                .expect("spawn ker run");
            assert!(
                run.status.success(),
                "example {} failed `ker run`:\n{}{}",
                name,
                String::from_utf8_lossy(&run.stdout),
                String::from_utf8_lossy(&run.stderr)
            );
        }
    }
}
