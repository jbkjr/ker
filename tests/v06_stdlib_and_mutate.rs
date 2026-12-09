//! v0.6 Wave 6-1C: the standard library modules (Rust and pure Ker), the
//! L5 record/replay trace engine driven by a real Ker program, and
//! `ker mutate` on a real pure-Ker stdlib module.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ker::host::CaptureHost;
use ker::mutate::{self, MutateOptions};
use ker::stdlib::{self, bigint::BigInt, regex::Regex};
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

#[test]
fn regex_is_linear_on_catastrophic_patterns() {
    let hay = "a".repeat(50_000);
    for pat in ["(a+)+b", "(a|aa)*c", "(a*)*b"] {
        let re = Regex::new(pat).unwrap();
        let t = Instant::now();
        assert!(!re.is_match(&hay));
        let took = t.elapsed();
        let limit = if cfg!(debug_assertions) { Duration::from_millis(500) } else { Duration::from_millis(50) };
        assert!(took < limit, "{pat} on 50k a's took {took:?}");
    }
    let re = Regex::new(r"(\w+)@(\w+)\.com").unwrap();
    let hay2 = "mail ada@example.com now";
    let caps = re.captures(hay2).unwrap();
    assert_eq!((caps.text(hay2, 1), caps.text(hay2, 2)), (Some("ada"), Some("example")));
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
