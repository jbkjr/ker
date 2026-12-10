//! v1.0 CI Documentation & Book Verification Gate:
//! 1. `ker doc --test --json` passes with 0 failed and 0 skipped across `README.md`,
//!    `TUTORIAL.md`, every `docs/reference/*.md`, and every `docs/book/*.md`, with
//!    non-zero doctests in each of the four documentation sets.
//! 2. Every runnable `ker` snippet in `README.md` and `docs/book/*.md` passes
//!    `ker check --strict`, `ker fmt --check`, `ker test` (when tests/laws exist),
//!    and `--eval == --native-only --asan --stats` (`live_bytes=0`, zero sanitizer findings);
//!    every `ker,compile_fail` snippet passes `ker fmt --check` and fails `ker check --strict`.
//! 3. `ker doc --format html` and `ker doc --format md` generate clean documentation
//!    for a multi-module package with `///` doc comments, links, HTML escaping, and doctests.
//! 4. Every `examples/*.ker` passes `ker fmt --check`, `ker check`, `ker test` (for
//!    hole-free examples), and `--eval == --native-only --asan --stats` (`live_bytes=0`).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use ker::json::Json;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let base = std::env::temp_dir()
            .canonicalize()
            .unwrap_or_else(|_| std::env::temp_dir());
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("ker-v10-docs-{}-{}-{}", std::process::id(), tag, id));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn ker_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ker"))
}

fn ker_cmd() -> Command {
    let mut cmd = Command::new(ker_bin());
    if std::env::var_os("KER_MEM_LIMIT_MB").is_none() {
        cmd.env("KER_MEM_LIMIT_MB", "1024");
    }
    cmd
}

fn run_ker(cwd: &Path, args: &[&str]) -> Output {
    ker_cmd()
        .args(args)
        .current_dir(cwd)
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn ker {:?}: {}", args, e))
}

fn sorted_markdown_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", dir.display(), e))
        .map(|entry| entry.expect("dir entry").path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("md"))
        .collect();
    files.sort();
    files
}

fn run_doc_test_json(rel_path: &str) -> (usize, usize, usize) {
    let root = repo_root();
    let out = run_ker(&root, &["doc", "--test", "--json", rel_path]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "`ker doc --test --json {}` failed (exit {:?}):\nstdout:\n{}\nstderr:\n{}",
        rel_path,
        out.status.code(),
        stdout,
        stderr
    );
    assert!(
        stderr.trim().is_empty(),
        "`ker doc --test --json {}` wrote unexpected stderr:\n{}",
        rel_path,
        stderr
    );
    let doc = Json::parse(&stdout)
        .unwrap_or_else(|e| panic!("invalid JSON from `ker doc --test --json {}`: {}\n{}", rel_path, e, stdout));
    assert_eq!(
        doc.get("ok").and_then(Json::as_bool),
        Some(true),
        "`ker doc --test --json {}` reported ok != true:\n{}",
        rel_path,
        stdout
    );
    let passed = doc
        .get("passed")
        .and_then(Json::as_i64)
        .expect("missing passed count") as usize;
    let failed = doc
        .get("failed")
        .and_then(Json::as_i64)
        .expect("missing failed count") as usize;
    let skipped = doc
        .get("skipped")
        .and_then(Json::as_i64)
        .expect("missing skipped count") as usize;
    assert_eq!(failed, 0, "`ker doc --test` had failures in {}:\n{}", rel_path, stdout);
    assert_eq!(skipped, 0, "`ker doc --test` had skipped blocks in {}:\n{}", rel_path, stdout);
    (passed, failed, skipped)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FenceKind {
    Run,
    CompileFail,
}

fn extract_ker_fences(rel_path: &str, markdown: &str) -> Vec<(usize, FenceKind, String)> {
    let mut blocks = Vec::new();
    let mut in_fence: Option<(usize, FenceKind)> = None;
    let mut buf = String::new();
    for (idx, line) in markdown.lines().enumerate() {
        let trimmed = line.trim();
        if let Some((start_line, kind)) = in_fence {
            if trimmed == "```" {
                blocks.push((start_line, kind, std::mem::take(&mut buf)));
                in_fence = None;
            } else {
                buf.push_str(line);
                buf.push('\n');
            }
        } else if let Some(rest) = trimmed.strip_prefix("```ker") {
            if rest.is_empty() {
                in_fence = Some((idx + 1, FenceKind::Run));
                buf.clear();
            } else if rest == ",compile_fail" {
                in_fence = Some((idx + 1, FenceKind::CompileFail));
                buf.clear();
            } else if rest.starts_with(',') || rest.starts_with(' ') {
                panic!(
                    "unsupported/skipped ker fence `{}` at {}:L{}",
                    trimmed,
                    rel_path,
                    idx + 1
                );
            }
        }
    }
    assert!(in_fence.is_none(), "unterminated ```ker fence in {}", rel_path);
    blocks
}

fn has_tests_or_laws(src: &str) -> bool {
    src.lines().any(|line| {
        let t = line.trim_start();
        t.starts_with("test \"")
            || t.starts_with("test laws ")
            || t.starts_with("law ")
            || t.starts_with("itest \"")
    })
}

fn assert_eval_native_asan_parity(label: &str, cwd: &Path, file: &Path) {
    let file_str = file.to_str().expect("utf-8 file path");

    let ev = run_ker(cwd, &["run", "--eval", file_str]);
    let ev_stdout = String::from_utf8_lossy(&ev.stdout);
    let ev_stderr = String::from_utf8_lossy(&ev.stderr);
    assert!(
        ev.status.success(),
        "{} failed `ker run --eval`:\nstdout:\n{}\nstderr:\n{}",
        label,
        ev_stdout,
        ev_stderr
    );

    let nat = ker_cmd()
        .args(["run", "--native-only", "--asan", "--stats", file_str])
        .current_dir(cwd)
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .expect("spawn ker run --native-only --asan --stats");
    let nat_raw = String::from_utf8_lossy(&nat.stdout);
    let nat_err = String::from_utf8_lossy(&nat.stderr);
    for marker in [
        "AddressSanitizer",
        "runtime error:",
        "LeakSanitizer",
        "UndefinedBehaviorSanitizer",
    ] {
        assert!(
            !nat_err.contains(marker),
            "{} triggered sanitizer ({}):\n{}",
            label,
            marker,
            nat_err
        );
    }
    assert!(
        nat.status.success(),
        "{} failed `ker run --native-only --asan --stats`:\nstdout:\n{}\nstderr:\n{}",
        label,
        nat_raw,
        nat_err
    );

    let nat_clean: String = nat_raw
        .lines()
        .filter(|l| !l.starts_with("STATS "))
        .map(|l| format!("{l}\n"))
        .collect();
    assert_eq!(
        ev_stdout.as_ref(),
        nat_clean.as_str(),
        "{} evaluator vs native stdout mismatch",
        label
    );

    let exit_line = nat_raw
        .lines()
        .find(|l| l.starts_with("STATS label=exit "))
        .unwrap_or_else(|| panic!("{} missing `STATS label=exit ` line:\n{}", label, nat_raw));
    let live_bytes: i64 = exit_line
        .split_whitespace()
        .find_map(|kv| kv.strip_prefix("live_bytes="))
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("{} missing `live_bytes=` in: {}", label, exit_line));
    assert_eq!(
        live_bytes, 0,
        "{} leaked native heap memory (`live_bytes != 0`):\n{}",
        label, exit_line
    );
    if let Some(dev_live) = exit_line
        .split_whitespace()
        .find_map(|kv| kv.strip_prefix("device_live_bytes="))
        .and_then(|v| v.parse::<i64>().ok())
    {
        assert_eq!(
            dev_live, 0,
            "{} leaked device memory (`device_live_bytes != 0`):\n{}",
            label, exit_line
        );
    }
}

/// Test 1: `ker doc --test` passes with 0 failed and 0 skipped across `README.md`,
/// `TUTORIAL.md`, every `docs/reference/*.md`, and every `docs/book/*.md`.
#[test]
fn test1_ker_doc_test_all_markdown_docs_zero_failed_zero_skipped() {
    let root = repo_root();

    let (readme_pass, _, _) = run_doc_test_json("README.md");
    assert!(readme_pass > 0, "README.md must have at least 1 runnable doctest");

    let (tutorial_pass, _, _) = run_doc_test_json("TUTORIAL.md");
    assert!(tutorial_pass >= 11, "TUTORIAL.md expected >= 11 doctests, got {}", tutorial_pass);

    let ref_files = sorted_markdown_files(&root.join("docs/reference"));
    assert!(ref_files.len() >= 6, "expected >= 6 reference chapters, got {}", ref_files.len());
    assert!(
        ref_files.iter().any(|p| p.file_name().and_then(|s| s.to_str()) == Some("06-hardware-acceleration.md")),
        "missing docs/reference/06-hardware-acceleration.md"
    );
    let mut ref_total = 0;
    for path in &ref_files {
        let rel = path.strip_prefix(&root).unwrap().to_str().unwrap();
        let (p, _, _) = run_doc_test_json(rel);
        ref_total += p;
    }
    assert!(ref_total > 0, "docs/reference/*.md must contain non-zero doctests");

    let book_files = sorted_markdown_files(&root.join("docs/book"));
    assert!(book_files.len() >= 6, "expected >= 6 book files, got {}", book_files.len());
    let mut book_total = 0;
    for path in &book_files {
        let rel = path.strip_prefix(&root).unwrap().to_str().unwrap();
        let (p, _, _) = run_doc_test_json(rel);
        book_total += p;
    }
    assert!(book_total >= 25, "docs/book/*.md expected >= 25 doctests, got {}", book_total);
}

/// Test 2: Every runnable `ker` snippet from `README.md` and `docs/book/*.md`
/// passes `ker check --strict`, `ker fmt --check`, `ker test` (if present), and
/// `--eval == --native-only --asan --stats` (`live_bytes=0`).
#[test]
fn test2_book_and_readme_snippets_fmt_check_test_and_native_asan_parity() {
    let root = repo_root();
    let tmp = TempDir::new("book-snippets");

    let mut targets = vec![root.join("README.md")];
    targets.extend(sorted_markdown_files(&root.join("docs/book")));

    let mut runnable_count = 0usize;
    let mut native_main_count = 0usize;
    let mut compile_fail_count = 0usize;

    for path in targets {
        let rel = path.strip_prefix(&root).unwrap().to_str().unwrap();
        let md = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {}", rel, e));
        let blocks = extract_ker_fences(rel, &md);

        for (i, (line, kind, src)) in blocks.iter().enumerate() {
            let label = format!("{}:L{} (block #{})", rel, line, i + 1);
            let safe_name = format!(
                "{}_b{}.ker",
                rel.replace(['/', '.', '-'], "_"),
                i + 1
            );
            let snippet_path = tmp.path().join(safe_name);
            std::fs::write(&snippet_path, src).expect("write snippet");
            let snippet_str = snippet_path.to_str().unwrap();

            // Canonical formatting applies to both runnable and compile_fail examples.
            let fmt = run_ker(tmp.path(), &["fmt", "--check", snippet_str]);
            assert!(
                fmt.status.success(),
                "{} failed `ker fmt --check`:\n{}",
                label,
                String::from_utf8_lossy(&fmt.stderr)
            );

            match kind {
                FenceKind::CompileFail => {
                    compile_fail_count += 1;
                    let chk = run_ker(tmp.path(), &["check", "--strict", snippet_str]);
                    assert!(
                        !chk.status.success(),
                        "{} is marked `ker,compile_fail` but passed `ker check --strict`",
                        label
                    );
                }
                FenceKind::Run => {
                    runnable_count += 1;
                    let chk = run_ker(tmp.path(), &["check", "--strict", snippet_str]);
                    assert!(
                        chk.status.success(),
                        "{} failed `ker check --strict`:\nstdout:\n{}\nstderr:\n{}",
                        label,
                        String::from_utf8_lossy(&chk.stdout),
                        String::from_utf8_lossy(&chk.stderr)
                    );

                    if has_tests_or_laws(src) {
                        let tst = run_ker(tmp.path(), &["test", snippet_str]);
                        let tst_out = String::from_utf8_lossy(&tst.stdout);
                        assert!(
                            tst.status.success() && tst_out.contains("0 failed"),
                            "{} failed `ker test`:\nstdout:\n{}\nstderr:\n{}",
                            label,
                            tst_out,
                            String::from_utf8_lossy(&tst.stderr)
                        );
                    }

                    if src.contains("fn main(") {
                        native_main_count += 1;
                        assert_eval_native_asan_parity(&label, tmp.path(), &snippet_path);
                    }
                }
            }
        }
    }

    assert!(runnable_count >= 25, "expected >= 25 runnable snippets, got {}", runnable_count);
    assert!(native_main_count >= 20, "expected >= 20 native-checked mains, got {}", native_main_count);
    assert!(compile_fail_count >= 5, "expected >= 5 compile_fail snippets, got {}", compile_fail_count);
}

/// Test 3: `ker doc --format html` and `ker doc --format md` on a sample multi-module
/// package with `///` doc comments, cross-links, HTML entities, and runnable doctests.
#[test]
fn test3_ker_doc_html_and_markdown_generation_for_sample_package() {
    let tmp = TempDir::new("docgen-pkg");
    let pkg = tmp.path().join("doc_sample");
    std::fs::create_dir_all(pkg.join("src")).expect("create src dir");

    std::fs::write(
        pkg.join("ker.toml"),
        "[package]\nname = \"doc_sample\"\nversion = \"1.0.0\"\nedition = \"2026\"\n",
    )
    .expect("write ker.toml");

    std::fs::write(
        pkg.join("src/lib.ker"),
        r#"//! Sample library documenting public APIs and [math helpers](doc_sample__math.html).

use doc_sample::math

total fn hidden_helper(x: Int) -> Int {
  x + 1
}

/// Closed integer interval with bounds `lo <= hi`.
/// See [The Ker Book](https://example.invalid/ker/book) and `doc_sample::math::clamp`.
pub struct Bounds { lo: Int, hi: Int }

/// Emit an audit record (`<tag> & "quote"` must be HTML-escaped).
pub effect Audit { record(entry: String) -> Unit }

/// Summarize `x` clipped into `b` (falling back to `x` if `b.lo > b.hi`).
///
/// ```ker
/// use doc_sample
/// test "clip_and_format clips cleanly" {
///   let b = doc_sample::Bounds { lo: 0, hi: 10 }
///   assert doc_sample::clip_and_format(b, 42) == "value=10"
/// }
/// ```
pub total fn clip_and_format(b: Bounds, x: Int) -> String {
  let lo = b.lo
  let hi = b.hi
  let v = if lo <= hi { math::clamp(x, lo, hi) } else { x }
  let _ = hidden_helper(0)
  "value={v}"
}
"#,
    )
    .expect("write src/lib.ker");

    std::fs::write(
        pkg.join("src/math.ker"),
        r#"//! Pure math utilities linked from [doc_sample](doc_sample.html).

/// Restrict `x` to the inclusive range `[lo, hi]`.
///
/// ```ker
/// use doc_sample::math
/// test "clamp respects bounds" {
///   assert math::clamp(-5, 0, 10) == 0
///   assert math::clamp(7, 0, 10) == 7
///   assert math::clamp(99, 0, 10) == 10
/// }
/// ```
pub total fn clamp(x: Int, lo: Int, hi: Int) -> Int
  requires lo <= hi
  ensures result >= lo and result <= hi
{
  if x < lo { lo } else if x > hi { hi } else { x }
}
"#,
    )
    .expect("write src/math.ker");

    let pkg_str = pkg.to_str().unwrap();

    // 1. HTML output to directory
    let out_html = tmp.path().join("site_html");
    let html_res = run_ker(
        tmp.path(),
        &["doc", "--format", "html", "--out", out_html.to_str().unwrap(), pkg_str],
    );
    assert!(
        html_res.status.success(),
        "`ker doc --format html` failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&html_res.stdout),
        String::from_utf8_lossy(&html_res.stderr)
    );
    assert!(
        String::from_utf8_lossy(&html_res.stderr).trim().is_empty(),
        "unexpected stderr from `ker doc --format html`: {}",
        String::from_utf8_lossy(&html_res.stderr)
    );

    let lib_html = std::fs::read_to_string(out_html.join("doc_sample.html"))
        .expect("read doc_sample.html");
    let math_html = std::fs::read_to_string(out_html.join("doc_sample__math.html"))
        .expect("read doc_sample__math.html");

    assert!(lib_html.contains("<!DOCTYPE html>"), "{}", lib_html);
    assert!(lib_html.contains("struct Bounds"), "{}", lib_html);
    assert!(lib_html.contains("effect Audit"), "{}", lib_html);
    assert!(lib_html.contains("fn clip_and_format"), "{}", lib_html);
    assert!(lib_html.contains("doc_sample__math.html"), "missing cross-module link:\n{}", lib_html);
    assert!(lib_html.contains("https://example.invalid/ker/book"), "missing doc link:\n{}", lib_html);
    assert!(lib_html.contains("&lt;tag&gt; &amp; &quot;quote&quot;"), "HTML not escaped:\n{}", lib_html);
    assert!(!lib_html.contains("<tag>"), "raw HTML leaked:\n{}", lib_html);
    assert!(!lib_html.contains("hidden_helper"), "private item leaked into docs:\n{}", lib_html);

    assert!(math_html.contains("<!DOCTYPE html>"), "{}", math_html);
    assert!(math_html.contains("fn clamp"), "{}", math_html);
    assert!(math_html.contains("doc_sample.html"), "missing back-link:\n{}", math_html);

    // 2. Markdown output to directory
    let out_md = tmp.path().join("site_md");
    let md_res = run_ker(
        tmp.path(),
        &["doc", "--format", "md", "--out", out_md.to_str().unwrap(), pkg_str],
    );
    assert!(
        md_res.status.success(),
        "`ker doc --format md` failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&md_res.stdout),
        String::from_utf8_lossy(&md_res.stderr)
    );
    assert!(
        String::from_utf8_lossy(&md_res.stderr).trim().is_empty(),
        "unexpected stderr from `ker doc --format md`: {}",
        String::from_utf8_lossy(&md_res.stderr)
    );

    let lib_md = std::fs::read_to_string(out_md.join("doc_sample.md"))
        .expect("read doc_sample.md");
    let math_md = std::fs::read_to_string(out_md.join("doc_sample__math.md"))
        .expect("read doc_sample__math.md");

    assert!(lib_md.contains("# Module `doc_sample`"), "{}", lib_md);
    assert!(lib_md.contains("## `struct Bounds`"), "{}", lib_md);
    assert!(lib_md.contains("## `effect Audit`"), "{}", lib_md);
    assert!(lib_md.contains("## `fn clip_and_format`"), "{}", lib_md);
    assert!(lib_md.contains("[math helpers](doc_sample__math.html)"), "{}", lib_md);
    assert!(lib_md.contains("[The Ker Book](https://example.invalid/ker/book)"), "{}", lib_md);
    assert!(!lib_md.contains("hidden_helper"), "private item leaked into markdown:\n{}", lib_md);

    assert!(math_md.contains("# Module `doc_sample::math`"), "{}", math_md);
    assert!(math_md.contains("## `fn clamp`"), "{}", math_md);
    assert!(math_md.contains("[doc_sample](doc_sample.html)"), "{}", math_md);

    // 3. Stdout mode works cleanly for both formats
    for fmt in ["html", "md"] {
        let out = run_ker(tmp.path(), &["doc", "--format", fmt, pkg_str]);
        assert!(out.status.success(), "`ker doc --format {}` stdout failed", fmt);
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(text.contains("clip_and_format") && text.contains("clamp"), "{}", text);
    }

    // 4. `ker doc --test --json` runs the package's `///` doctests with 0 failed / 0 skipped
    let dt = run_ker(tmp.path(), &["doc", "--test", "--json", pkg_str]);
    let dt_out = String::from_utf8_lossy(&dt.stdout);
    assert!(
        dt.status.success(),
        "`ker doc --test` on sample package failed:\nstdout:\n{}\nstderr:\n{}",
        dt_out,
        String::from_utf8_lossy(&dt.stderr)
    );
    let dt_json = Json::parse(&dt_out).expect("parse doc --test json");
    assert_eq!(dt_json.get("ok").and_then(Json::as_bool), Some(true), "{}", dt_out);
    assert_eq!(dt_json.get("failed").and_then(Json::as_i64), Some(0), "{}", dt_out);
    assert_eq!(dt_json.get("skipped").and_then(Json::as_i64), Some(0), "{}", dt_out);
    assert!(
        dt_json.get("passed").and_then(Json::as_i64).unwrap_or(0) >= 2,
        "expected >= 2 passing package doctests:\n{}",
        dt_out
    );
}

/// Test 4: Every `examples/*.ker` passes `ker fmt --check`, `ker check`, `ker test`
/// (except the intentional typed-hole demo `06_typed_hole_demo.ker`, verified via
/// `ker check --json`), and `--eval == --native-only --asan --stats` (`live_bytes=0`).
#[test]
fn test4_all_examples_pass_fmt_check_test_and_native_asan_parity() {
    let root = repo_root();
    let examples_dir = root.join("examples");
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&examples_dir)
        .expect("read examples/")
        .map(|e| e.expect("example dir entry").path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("ker"))
        .collect();
    entries.sort();
    assert!(entries.len() >= 10, "expected >= 10 examples, got {}", entries.len());

    let mut native_verified = 0usize;

    for path in entries {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let path_str = path.to_str().unwrap();
        let src = std::fs::read_to_string(&path).expect("read example");

        // 1. Canonical formatting
        let fmt = run_ker(&root, &["fmt", "--check", path_str]);
        assert!(
            fmt.status.success(),
            "example {} failed `ker fmt --check`:\n{}",
            name,
            String::from_utf8_lossy(&fmt.stderr)
        );

        // 2. Type/effect/contract check
        let chk = run_ker(&root, &["check", path_str]);
        assert!(
            chk.status.success(),
            "example {} failed `ker check`:\nstdout:\n{}\nstderr:\n{}",
            name,
            String::from_utf8_lossy(&chk.stdout),
            String::from_utf8_lossy(&chk.stderr)
        );

        if name == "06_typed_hole_demo.ker" {
            // Intentional typed-hole showcase: verify JSON hole synthesis reports `?base_case`.
            let cj = run_ker(&root, &["check", "--json", path_str]);
            let cj_out = String::from_utf8_lossy(&cj.stdout);
            assert!(cj.status.success(), "06_typed_hole_demo `check --json` failed:\n{}", cj_out);
            let parsed = Json::parse(&cj_out).expect("parse check --json");
            let holes = parsed.get("holes").and_then(Json::as_array).expect("holes array");
            assert_eq!(holes.len(), 1, "expected 1 typed hole in 06_typed_hole_demo:\n{}", cj_out);
            assert!(cj_out.contains("base_case"), "{}", cj_out);
            let tst = run_ker(&root, &["test", path_str]);
            assert!(!tst.status.success(), "06_typed_hole_demo should be refused by `ker test`");
            continue;
        }

        // 3. Strict check + hermetic `ker test`
        let strict = run_ker(&root, &["check", "--strict", path_str]);
        assert!(
            strict.status.success(),
            "example {} failed `ker check --strict`:\nstdout:\n{}\nstderr:\n{}",
            name,
            String::from_utf8_lossy(&strict.stdout),
            String::from_utf8_lossy(&strict.stderr)
        );

        let tst = run_ker(&root, &["test", path_str]);
        let tst_out = String::from_utf8_lossy(&tst.stdout);
        assert!(
            tst.status.success() && tst_out.contains("0 failed"),
            "example {} failed `ker test`:\nstdout:\n{}\nstderr:\n{}",
            name,
            tst_out,
            String::from_utf8_lossy(&tst.stderr)
        );

        // 4. Dual-backend ASan + UBSan parity with live_bytes == 0
        assert!(
            src.contains("fn main("),
            "expected runnable `main` in non-hole example {}",
            name
        );
        assert_eval_native_asan_parity(&format!("examples/{}", name), &root, &path);
        native_verified += 1;
    }

    assert!(native_verified >= 9, "expected >= 9 native-verified examples, got {}", native_verified);
}

/// Test 5 (v1.1): Reference Chapter 6 (`docs/reference/06-hardware-acceleration.md`)
/// passes `ker doc --test --json` (0 failed, 0 skipped), `ker fmt --check`,
/// `ker check --strict`, `ker test`, and `--eval == --native-only --asan --stats`
/// with `live_bytes == 0` and `device_live_bytes == 0`.
#[test]
fn test5_reference_ch6_hardware_acceleration_docs_gate() {
    let root = repo_root();
    let rel = "docs/reference/06-hardware-acceleration.md";
    let (passed, _, _) = run_doc_test_json(rel);
    assert!(passed >= 10, "{} expected >= 10 doctests, got {}", rel, passed);

    let md = std::fs::read_to_string(root.join(rel)).expect("read ch6");
    let tmp = TempDir::new("ch6-snippets");
    let mut in_fence: Option<(usize, &str)> = None;
    let mut buf = String::new();
    let mut runnable = 0usize;
    let mut compile_fail = 0usize;
    for (idx, line) in md.lines().enumerate() {
        let trimmed = line.trim();
        if let Some((start_line, kind)) = in_fence {
            if trimmed == "```" {
                let src = std::mem::take(&mut buf);
                let label = format!("{}:L{}", rel, start_line);
                let f = tmp.path().join(format!("ch6_{}.ker", start_line));
                std::fs::write(&f, &src).expect("write ch6 snippet");
                let fs = f.to_str().unwrap();

                let fmt = run_ker(tmp.path(), &["fmt", "--check", fs]);
                assert!(fmt.status.success(), "{} failed `ker fmt --check`:\n{}", label, String::from_utf8_lossy(&fmt.stderr));

                if kind == "compile_fail" {
                    compile_fail += 1;
                    let chk = run_ker(tmp.path(), &["check", "--strict", fs]);
                    assert!(!chk.status.success(), "{} compile_fail passed `ker check --strict`", label);
                } else if kind == "run" {
                    runnable += 1;
                    let chk = run_ker(tmp.path(), &["check", "--strict", fs]);
                    assert!(chk.status.success(), "{} failed `ker check --strict`:\n{}{}", label, String::from_utf8_lossy(&chk.stdout), String::from_utf8_lossy(&chk.stderr));
                    if has_tests_or_laws(&src) {
                        let tst = run_ker(tmp.path(), &["test", fs]);
                        let tout = String::from_utf8_lossy(&tst.stdout);
                        assert!(tst.status.success() && tout.contains("0 failed"), "{} failed `ker test`:\n{}{}", label, tout, String::from_utf8_lossy(&tst.stderr));
                    }
                    if src.contains("fn main(") {
                        assert_eval_native_asan_parity(&label, tmp.path(), &f);
                    }
                } else if kind == "no_run" {
                    let chk = run_ker(tmp.path(), &["check", "--strict", fs]);
                    assert!(chk.status.success(), "{} no_run failed `ker check --strict`:\n{}{}", label, String::from_utf8_lossy(&chk.stdout), String::from_utf8_lossy(&chk.stderr));
                }
                in_fence = None;
            } else {
                buf.push_str(line);
                buf.push('\n');
            }
        } else if trimmed == "```ker" {
            in_fence = Some((idx + 1, "run"));
        } else if trimmed == "```ker,compile_fail" {
            in_fence = Some((idx + 1, "compile_fail"));
        } else if trimmed == "```ker,no_run" {
            in_fence = Some((idx + 1, "no_run"));
        }
    }
    assert!(in_fence.is_none(), "unterminated fence in {}", rel);
    assert!(runnable >= 4, "expected >= 4 runnable blocks in ch6, got {}", runnable);
    assert!(compile_fail >= 5, "expected >= 5 compile_fail blocks in ch6, got {}", compile_fail);
}
