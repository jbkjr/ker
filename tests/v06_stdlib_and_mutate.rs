//! v0.6 Wave 6-1C: the standard library modules (Rust and pure Ker), the
//! L5 record/replay trace engine driven by a real Ker program, and
//! `ker mutate` on a real pure-Ker stdlib module.

use std::path::{Path, PathBuf};

use ker::host::CaptureHost;
use ker::mutate::{self, MutateOptions};
use ker::stdlib::{self, bigint::BigInt};
use ker::trace::{EffectKind, RecordingHost, ReplayHost, Trace, TracePolicy};

const KER: &str = env!("CARGO_BIN_EXE_ker");

fn stdlib_file(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/stdlib/ker").join(name)
}

#[test]
fn every_registered_module_checks_and_passes_its_own_tests() {
    let paths: Vec<&str> = stdlib::MODULES.iter().map(|m| m.path).collect();
    for want in ["std::bigint", "std::regex", "std::arena", "std::csv", "std::json", "std::bytes", "std::fs", "std::time", "std::process", "std::cli"] {
        assert!(paths.contains(&want), "{want} is registered");
    }
    for m in stdlib::MODULES {
        let report = stdlib::test_module(m, 7, 25).unwrap_or_else(|e| panic!("{} does not check:\n{e}", m.path));
        assert!(report.ok(), "{} has failing tests", m.path);
        assert!(report.failed() == 0);
    }
}

#[test]
fn bigint_agrees_between_ker_and_rust() {
    let m = stdlib::module("std::bigint").unwrap();
    let cases = [("123456789012345678901234567890", "987654321098765432109876543210"), ("-99999999999999999999", "3"), ("0", "-17"), ("1000000000", "999999999")];
    for (a, b) in cases {
        let main = format!(
            "fn show_qr(r: Option[(BigInt, BigInt)]) -> String {{\n    match r {{\n        Some((q, m)) => \"{{to_string(q)}} {{to_string(m)}}\",\n        None => \"none\",\n    }}\n}}\n\nfn main() -> () ! {{Stdout}} {{\n    match (parse(\"{a}\"), parse(\"{b}\")) {{\n        (Some(x), Some(y)) => {{\n            println(to_string(add(x, y)));\n            println(to_string(sub(x, y)));\n            println(to_string(mul(x, y)));\n            println(show_qr(div_rem(x, y)))\n        }},\n        _ => println(\"parse failed\"),\n    }}\n}}\n"
        );
        let ker_out = stdlib::run_with_module(m, &main).unwrap_or_else(|e| panic!("{e}"));
        let (x, y): (BigInt, BigInt) = (a.parse().unwrap(), b.parse().unwrap());
        let div = match x.div_rem(&y) {
            Some((q, r)) => format!("{q} {r}"),
            None => "none".into(),
        };
        let rust_out = format!("{}\n{}\n{}\n{}\n", x.add(&y), x.sub(&y), x.mul(&y), div);
        assert_eq!(ker_out, rust_out, "{a} op {b}");
    }
}

const TRACED: &str = "fn main() -> () ! {Stdout, Stdin, Clock, Rand, ReadFS, WriteFS} {\n    let name = read_line();\n    let t = now_ms();\n    let r = rand_int(1, 6);\n    match write_file(\"out.txt\", \"hello {name}\") {\n        Ok(_) => println(\"wrote\"),\n        Err(_) => println(\"write failed\"),\n    }\n    match read_file(\"out.txt\") {\n        Ok(s) => println(\"{s} at {t} rolled {r}\"),\n        Err(_) => println(\"read failed\"),\n    }\n}\n";

fn program(src: &str) -> ker::core_ir::Program {
    let c = ker::driver::check_str("traced.ker", src);
    assert!(c.ok(), "{}", c.render());
    ker::lower::lower_program(&c).unwrap()
}

fn live_host() -> CaptureHost {
    let mut h = CaptureHost::default();
    h.stdin.push_back("ada".to_string());
    h.clock_ms = 1_796_812_200_000;
    h
}

#[test]
fn a_recorded_ker_run_replays_exactly_and_strictly() {
    let p = program(TRACED);
    let mut rec = RecordingHost::new(live_host(), "traced.ker", &TracePolicy::record_all());
    ker::eval::run_main_with(&p, &mut rec).unwrap();
    let (live, trace) = rec.finish();
    let text = trace.to_ndjson();
    for effect in ["Stdin", "Clock", "Rand", "WriteFS", "ReadFS", "Stdout"] {
        assert!(text.contains(&format!("\"effect\":\"{effect}\"")), "{effect} recorded:\n{text}");
    }

    // Replay from the parsed text alone: same output, nothing left over.
    let parsed = Trace::from_ndjson(&text).unwrap();
    let mut rep = ReplayHost::new(parsed.clone(), CaptureHost::default()).unwrap();
    ker::eval::run_main_with(&p, &mut rep).unwrap();
    rep.finish().unwrap();
    assert_eq!(rep.stdout, live.stdout);
    assert!(rep.stdout.contains("hello ada at 1796812200000 rolled"));

    // A different program asks different questions.
    let other = program(&TRACED.replace("\"out.txt\", \"hello", "\"other.txt\", \"hello"));
    let mut rep = ReplayHost::new(parsed.clone(), CaptureHost::default()).unwrap();
    let _ = ker::eval::run_main_with(&other, &mut rep);
    assert_eq!(rep.finish().unwrap_err().code, "E_REPLAY_MISMATCH");

    // A program that stops early leaves recorded calls unconsumed.
    let short = program("fn main() -> () ! {Stdin} {\n    let _ = read_line();\n    ()\n}\n");
    let mut rep = ReplayHost::new(parsed, CaptureHost::default()).unwrap();
    ker::eval::run_main_with(&short, &mut rep).unwrap();
    assert_eq!(rep.finish().unwrap_err().code, "E_REPLAY_UNCONSUMED");

    // An edited trace fails its digest.
    assert_eq!(Trace::from_ndjson(&text.replace("ada", "bob")).unwrap_err().code, "E_TRACE_DIGEST");
}

#[test]
fn masked_effects_are_neither_recorded_nor_served_from_the_trace() {
    let p = program(TRACED);
    let policy = TracePolicy::masking(&[EffectKind::Clock, EffectKind::Rand, EffectKind::Stdout]);
    let mut rec = RecordingHost::new(live_host(), "traced.ker", &policy);
    ker::eval::run_main_with(&p, &mut rec).unwrap();
    let (live, trace) = rec.finish();
    assert!(live.stdout.contains("hello ada at 1796812200000"), "masked effects still reach the live host");
    let text = trace.to_ndjson();
    for masked in ["Clock", "Rand", "Stdout"] {
        assert!(!text.contains(&format!("\"effect\":\"{masked}\"")), "{masked} stays out of the trace:\n{text}");
    }
    assert!(text.contains("\"effect\":\"Stdin\"") && text.contains("\"masked\":[\"Stdout\",\"Clock\",\"Rand\"]"), "{text}");

    // Replay answers Stdin and the file system from the trace (the live
    // host has no input queued), while the masked Clock, Rand and Stdout
    // go to the live host.
    let mut live = CaptureHost::default();
    live.clock_ms = 42;
    let mut rep = ReplayHost::new(Trace::from_ndjson(&text).unwrap(), live).unwrap();
    ker::eval::run_main_with(&p, &mut rep).unwrap();
    rep.finish().unwrap();
    assert!(rep.stdout.is_empty(), "masked output is never served from the trace");
    assert!(rep.live.stdout.contains("hello ada at 42 rolled"), "{}", rep.live.stdout);
}

#[test]
fn mutation_testing_kills_at_least_80_percent_of_a_stdlib_modules_mutants() {
    // std::csv: the streaming RFC 4180 parser and writer (96 mutants).
    let file = stdlib_file("csv.ker");
    let mut opts = MutateOptions::new(KER);
    opts.seed = 7;
    opts.samples = Some(50);
    let report = mutate::run(&file, &opts).unwrap_or_else(|e| panic!("{e}"));
    let text = report.render();
    eprintln!("{text}");
    assert!(report.results.len() >= 40, "a real module yields many mutants: {}", report.results.len());
    assert!(report.kill_rate() >= 0.80, "kill rate below 80%:\n{text}");
    assert!(text.contains("kill rate:"));
    for m in report.survivors() {
        assert!(text.contains(&format!(":{}:{}: ", m.line, m.col)), "every survivor is listed");
    }
}

#[test]
fn ker_mutate_cli_lists_mutants_and_enforces_a_minimum_kill_rate() {
    let file = stdlib_file("arena.ker");
    let args = |extra: &[&str]| -> Vec<String> { std::iter::once(file.display().to_string()).chain(extra.iter().map(|s| s.to_string())).collect() };
    let (mut out, mut err) = (Vec::new(), Vec::new());
    assert_eq!(mutate::run_cli(Path::new(KER), &args(&["--list"]), &mut out, &mut err), 0);
    let listed = String::from_utf8(out).unwrap();
    assert!(listed.lines().count() >= 10 && listed.contains("#1 "), "{listed}");

    let (mut out, mut err) = (Vec::new(), Vec::new());
    assert_eq!(mutate::run_cli(Path::new(KER), &args(&["--json", "--seed", "7"]), &mut out, &mut err), 0);
    let json = ker::stdlib::json_codec::parse(&String::from_utf8(out).unwrap()).unwrap();
    let rate = match json.get("kill_rate") {
        Some(ker::json::Json::Float(f)) => *f,
        Some(ker::json::Json::Int(i)) => *i as f64,
        other => panic!("kill_rate: {other:?}"),
    };
    assert!(json.get("results").and_then(|r| r.as_array()).is_some_and(|r| !r.is_empty()));

    // A minimum above the achieved rate fails with exit 1; at or below it passes.
    let pct = (rate * 100.0).floor() as u64;
    let (mut out, mut err) = (Vec::new(), Vec::new());
    assert_eq!(mutate::run_cli(Path::new(KER), &args(&["--seed", "7", "--min-kill-rate", &pct.to_string()]), &mut out, &mut err), 0);
    if rate < 1.0 {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        assert_eq!(mutate::run_cli(Path::new(KER), &args(&["--seed", "7", "--min-kill-rate", "100"]), &mut out, &mut err), 1);
    }
    let (mut out, mut err) = (Vec::new(), Vec::new());
    assert_eq!(mutate::run_cli(Path::new(KER), &["--bogus".to_string()], &mut out, &mut err), 2);
}

#[test]
fn ker_mutate_refuses_a_failing_baseline() {
    let dir = std::env::temp_dir().join(format!("ker-mutate-baseline-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("bad.ker");
    std::fs::write(&file, "fn one() -> Int { 1 }\n\ntest \"wrong\" {\n    assert one() == 2\n}\n").unwrap();
    let e = mutate::run(&file, &MutateOptions::new(KER)).unwrap_err();
    assert_eq!(e.code, "E_MUTATE_BASELINE");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ker_mutate_package_classifies_test_type_errors_as_unviable() {
    // A mutant in `src/lib.ker` that breaks type-checking in
    // `tests/t.ker` must be counted as Unviable, never as Killed.
    let dir = std::env::temp_dir().join(format!("ker-mutate-unviable-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("src")).unwrap();
    std::fs::create_dir_all(dir.join("tests")).unwrap();
    std::fs::write(
        dir.join("ker.toml"),
        "[package]\nname = \"mutpkg\"\nversion = \"0.1.0\"\nedition = \"2026\"\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("src/lib.ker"),
        "pub fn pass_through(x) {\n  return x\n}\npub total fn add1(n: Int) -> Int = n + 1\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("tests/t.ker"),
        "use mutpkg::{pass_through, add1}\ntest \"t\" {\n  let v = pass_through(1)\n  assert(v + 1 == 2)\n  assert(add1(1) == 2)\n}\n",
    )
    .unwrap();
    let mut opts = MutateOptions::new(KER);
    opts.jobs = 1;
    let report = mutate::run(&dir, &opts).unwrap_or_else(|e| panic!("{e}"));
    let pt_results: Vec<_> = report.results.iter().filter(|r| r.mutant.item.contains("pass_through")).collect();
    assert!(!pt_results.is_empty(), "expected mutant in pass_through: {:?}", report.results);
    for r in &pt_results {
        assert!(
            matches!(r.outcome, mutate::Outcome::Unviable(_)),
            "type-invalid src/lib.ker mutant breaking tests/t.ker must be Unviable, got {:?}",
            r.outcome
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ker_mutate_package_only_mutates_src_tree() {
    // `ker mutate` on a package must mutate only
    // `src/**/*.ker`, never `tests/*.ker` or nested/vendored dependencies.
    let dir = std::env::temp_dir().join(format!("ker-mutate-src-only-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("src")).unwrap();
    std::fs::create_dir_all(dir.join("tests")).unwrap();
    std::fs::create_dir_all(dir.join("local_deps/subdep/src")).unwrap();
    std::fs::write(
        dir.join("ker.toml"),
        "[package]\nname = \"mpkg\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\nsubdep = { path = \"local_deps/subdep\" }\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("local_deps/subdep/ker.toml"),
        "[package]\nname = \"subdep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n",
    )
    .unwrap();
    std::fs::write(dir.join("local_deps/subdep/src/lib.ker"), "pub total fn add1(x: Int) -> Int = x + 1\n").unwrap();
    std::fs::write(dir.join("src/lib.ker"), "use subdep::{add1}\npub total fn bump(x: Int) -> Int = add1(x) + 1\n").unwrap();
    std::fs::write(
        dir.join("tests/helper.ker"),
        "use mpkg::{bump}\nfn helper(x: Int) -> Int { return x }\ntest \"t\" { assert(bump(helper(1)) == 3) }\n",
    )
    .unwrap();

    let (mut out, mut err) = (Vec::new(), Vec::new());
    let rc = mutate::run_cli(Path::new(KER), &["--list".to_string(), dir.to_string_lossy().into_owned()], &mut out, &mut err);
    assert_eq!(rc, 0, "stderr: {}", String::from_utf8_lossy(&err));
    let listed = String::from_utf8(out).unwrap();
    assert!(listed.contains("src/lib.ker:"), "expected src/lib.ker mutants:\n{listed}");
    assert!(!listed.contains("tests/"), "must not mutate tests/:\n{listed}");
    assert!(!listed.contains("local_deps/"), "must not mutate nested deps:\n{listed}");

    let mut opts = MutateOptions::new(KER);
    opts.jobs = 1;
    let report = mutate::run(&dir, &opts).unwrap_or_else(|e| panic!("{e}"));
    assert!(!report.results.is_empty());
    assert!(report.results.iter().all(|r| r.mutant.item.starts_with("src/")), "{:?}", report.results);
    let survived = report.results.iter().filter(|r| matches!(r.outcome, mutate::Outcome::Survived)).count();
    assert_eq!(survived, 0, "all src/lib.ker mutants should be killed: {}", report.render());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ker_mutate_package_runs_in_scratch_cwd_for_caps_read_dirs() {
    // A package whose test reads a relative path allowed by
    // `ker.caps` `read_dirs` must run in the scratch copy's working directory.
    let dir = std::env::temp_dir().join(format!("ker-mutate-scratch-cwd-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let dep = dir.join("dep");
    let app = dir.join("app");
    std::fs::create_dir_all(dep.join("src")).unwrap();
    std::fs::create_dir_all(app.join("src")).unwrap();
    std::fs::create_dir_all(app.join("data")).unwrap();
    std::fs::write(dep.join("ker.toml"), "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n").unwrap();
    std::fs::write(dep.join("src/lib.ker"), "pub fn read_n(p: String) -> String ! {ReadFS, Throw[IoError]} = fs::read_text(p)\n").unwrap();
    std::fs::write(
        app.join("ker.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\ndep = { path = \"../dep\" }\n",
    )
    .unwrap();
    std::fs::write(app.join("data/v.txt"), "7").unwrap();
    std::fs::write(
        app.join("src/lib.ker"),
        "use dep::{read_n}\npub fn add1(x: Int) -> Int = x + 1\nitest \"read_file\" {\n  let s = handle { read_n(\"data/v.txt\") } { throw(_) => \"\" }\n  let r = add1(6)\n  assert(s == \"7\" and r == 7)\n}\n",
    )
    .unwrap();
    let g = ker::pkg::lock::resolve_workspace(&app, &ker::pkg::lock::ResolveOptions { include_dev: true, ..Default::default() }).unwrap();
    let lock = g.to_lockfile();
    lock.write(&app).unwrap();
    let dep_digest = &lock.packages["dep"].digest;
    std::fs::write(
        app.join("ker.caps"),
        format!("[grant.dep]\ndigest = \"{dep_digest}\"\ncaps = [\"ReadFS\"]\nread_dirs = [\"data\"]\n"),
    )
    .unwrap();

    let mut opts = MutateOptions::new(KER);
    opts.jobs = 1;
    let report = mutate::run(&app, &opts).unwrap_or_else(|e| panic!("mutate failed: {e}"));
    assert!(report.killed() >= 2, "expected src mutants killed: {}", report.render());
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn ker_mutate_kills_process_group_on_timeout_and_cleans_scratch_on_sigint() {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    // Native test grandchild spinning on a timed-out mutant must
    // be killed with its process group, not left running as an orphan.
    let dir = std::env::temp_dir().join(format!("ker-mutate-signals-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let pkg = dir.join("pkg");
    std::fs::create_dir_all(pkg.join("src")).unwrap();
    std::fs::create_dir_all(pkg.join("c")).unwrap();
    std::fs::write(
        pkg.join("ker.toml"),
        "[package]\nname = \"spinpkg\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"c/spin.c\"]\nheaders = [\"c/spin.h\"]\n",
    )
    .unwrap();
    std::fs::write(pkg.join("c/spin.h"), "#include <stdint.h>\nint64_t c_check(int64_t x);\n").unwrap();
    std::fs::write(
        pkg.join("c/spin.c"),
        "#include \"spin.h\"\n#include <stdio.h>\n#include <stdlib.h>\n#include <unistd.h>\nint64_t c_check(int64_t x) {\n  if (x <= 0) {\n    const char *p = getenv(\"KER_SPIN_PID_FILE\");\n    if (p) { FILE *f = fopen(p, \"w\"); if (f) { fprintf(f, \"%d\\n\", (int)getpid()); fclose(f); } }\n    while (1) { sleep(1); }\n  }\n  return x;\n}\n",
    )
    .unwrap();
    std::fs::write(
        pkg.join("src/lib.ker"),
        "extern \"C\" {\n  fn c_check(x: Int) -> Int ! Foreign\n}\npub fn one() -> Int = 1\nitest \"nat_spin\" {\n  let r = c_check(one())\n  assert(r == 1)\n}\n",
    )
    .unwrap();
    let pid_file = dir.join("grandchild.pid");
    // No `--timeout-ms`: a mutant's limit covers its C build too, and the
    // default, ten times the unmutated suite's own time, grows with the
    // machine's. The deadlines here only end a run that hangs.
    let (out_file, err_file) = (dir.join("mutate.out"), dir.join("mutate.err"));
    let mut mutate = std::process::Command::new(KER)
        .args(["mutate", "--jobs", "1", "--json"])
        .arg(&pkg)
        .env("KER_SPIN_PID_FILE", &pid_file)
        .env("KER_MEM_LIMIT_MB", "1024")
        .stdout(std::fs::File::create(&out_file).unwrap())
        .stderr(std::fs::File::create(&err_file).unwrap())
        .spawn()
        .unwrap();
    let poll = |secs: u64, done: &mut dyn FnMut() -> bool| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(secs);
        while !done() {
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        true
    };
    let mut status = None;
    let ended = poll(600, &mut || {
        status = mutate.try_wait().unwrap();
        status.is_some()
    });
    if !ended {
        let _ = mutate.kill();
        let _ = mutate.wait();
    }
    let pid: Option<i32> = std::fs::read_to_string(&pid_file).ok().and_then(|p| p.trim().parse().ok());
    let gone = pid.map_or(true, |pid| poll(30, &mut || unsafe { kill(pid, 0) != 0 }));
    if let (Some(pid), false) = (pid, gone) {
        unsafe { kill(pid, 9); }
    }
    let log = format!("stdout:\n{}\nstderr:\n{}", std::fs::read_to_string(&out_file).unwrap(), std::fs::read_to_string(&err_file).unwrap());
    assert!(ended, "ker mutate did not finish in 600 s\n{log}");
    assert!(status.unwrap().success(), "{log}");
    let pid = pid.unwrap_or_else(|| panic!("timed-out native test should have written its PID\n{log}"));
    assert!(gone, "native test grandchild PID {pid} was left alive after ker mutate timeout");

    // SIGINT to ker mutate cleans up its scratch directory.
    let tmp_dir = dir.join("tmpdir");
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let loop_ker = dir.join("loop.ker");
    std::fs::write(
        &loop_ker,
        "fn count_up(n: Int) -> Int {\n  var i = 0\n  while i < n { i += 1 }\n  i\n}\ntest \"c\" { let r = count_up(3); assert(r == 3) }\n",
    )
    .unwrap();
    let mut child = std::process::Command::new(KER)
        .args(["mutate", "--jobs", "1", "--timeout-ms", "10000"])
        .arg(&loop_ker)
        .env("TMPDIR", &tmp_dir)
        .env("KER_MEM_LIMIT_MB", "1024")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    let mut saw_scratch = false;
    while std::time::Instant::now() < deadline {
        if std::fs::read_dir(&tmp_dir).unwrap().flatten().any(|e| e.file_name().to_string_lossy().starts_with("ker-mutate-")) {
            saw_scratch = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(saw_scratch, "expected ker-mutate-* scratch directory to appear in TMPDIR");
    unsafe { kill(child.id() as i32, 2); } // SIGINT
    let _ = child.wait();
    let leftovers: Vec<String> = std::fs::read_dir(&tmp_dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("ker-mutate-"))
        .collect();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(leftovers.is_empty(), "ker mutate leaked scratch dirs after SIGINT: {leftovers:?}");
}
