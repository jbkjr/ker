//! Tests for running the termination pass inside `driver::check`.

#[global_allocator]
static ALLOC: ker::alloc_meter::Counting = ker::alloc_meter::Counting;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use ker::driver;
use ker::json::Json;
use ker::termination::{self, Unsupported};
use ker::termination::graph::SeedKind;

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A scratch directory unique to this test, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!(
            "ker-term-check-{}-{}-{}",
            std::process::id(),
            tag,
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let p = self.0.join(name);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, text).unwrap();
        p
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn ker_in(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ker"))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("failed to start ker")
}

const OBJECTED: &str = "\
fn spin() -> Int { while false {}; 1 }
total fn f() { var g = fn() { 1 }; let a = g(); g = spin; a }
";

#[test]
fn termination_result_is_kept_and_cli_ignores_it() {
    let checked = driver::check_str("objected.ker", OBJECTED);
    assert!(checked.ok(), "{}", checked.render());
    assert!(checked.diagnostics.is_empty(), "expected no diagnostics, got:\n{}", checked.render());

    let res = checked.termination.as_ref().expect("expected termination result");
    assert!(res.unsupported.is_empty(), "unexpected unsupported: {:?}", res.unsupported);
    assert_eq!(res.objections.len(), 1, "expected one objection, got {:?}", res.objections);
    assert_eq!(res.objections[0].owner_name(), "f");
    assert_eq!(res.objections[0].seed.kind, SeedKind::While);

    let dir = Scratch::new("cli");
    let file = dir.write("objected.ker", OBJECTED);
    let path_str = file.to_str().unwrap();

    let plain = ker_in(&dir.0, &["check", path_str]);
    assert!(plain.status.success(), "stderr: {}", String::from_utf8_lossy(&plain.stderr));
    let plain_out = String::from_utf8_lossy(&plain.stdout);
    assert!(plain_out.contains("ok: no errors"), "unexpected stdout: {plain_out}");

    let json_out = ker_in(&dir.0, &["check", "--json", path_str]);
    assert!(json_out.status.success(), "stderr: {}", String::from_utf8_lossy(&json_out.stderr));
    let parsed = Json::parse(&String::from_utf8_lossy(&json_out.stdout)).expect("valid json");
    let diags = parsed.get("diagnostics").and_then(Json::as_array).expect("diagnostics array");
    assert!(diags.is_empty(), "expected empty diagnostics array, got {:?}", diags);
}

#[test]
fn late_error_does_not_stop_termination_pass() {
    let with_tco = format!(
        "{OBJECTED}\n@tco\nfn count(n: Int) -> Int {{ if n <= 0 {{ 0 }} else {{ 1 + count(n - 1) }} }}\n"
    );
    let c_tco = driver::check_str("tco.ker", &with_tco);
    let codes: Vec<&str> = c_tco.diagnostics.iter().map(|d| d.code.as_str()).collect();
    assert_eq!(codes, vec!["E_TCO"], "{}", c_tco.render());
    let res = c_tco.termination.as_ref().expect("expected termination result with E_TCO");
    assert_eq!(res.objections.len(), 1);
    assert_eq!(res.objections[0].owner_name(), "f");
    assert_eq!(res.objections[0].seed.kind, SeedKind::While);

    let with_contract = format!(
        "{OBJECTED}\ntype Nat = Zero | Succ(Nat)\ntotal fn self_check(n: Nat) -> Int\n  ensures match n {{ Zero => true, Succ(m) => self_check(m) == 0 }}\n{{ 0 }}\n"
    );
    let c_contract = driver::check_str("contract.ker", &with_contract);
    let contract_codes: Vec<&str> = c_contract.diagnostics.iter().map(|d| d.code.as_str()).collect();
    assert_eq!(contract_codes, vec!["E_IMPURE_CONTRACT"], "{}", c_contract.render());
    let res = c_contract.termination.as_ref().expect("expected termination result with E_IMPURE_CONTRACT");
    assert_eq!(res.objections.len(), 1);
    assert_eq!(res.objections[0].owner_name(), "f");
    assert_eq!(res.objections[0].seed.kind, SeedKind::While);
}

#[test]
fn no_termination_result_without_settled_types() {
    for (name, src) in [
        ("type_error.ker", "fn f() -> Int { \"x\" }\n"),
        ("unknown_name.ker", "fn f() -> Int { missing_name }\n"),
        ("cyclic_consts.ker", "let a: Int = b\nlet b: Int = a\n"),
    ] {
        let checked = driver::check_str(name, src);
        assert!(!checked.ok(), "expected error for {name}");
        assert!(checked.termination.is_none(), "expected None for {name}, got {:?}", checked.termination);
    }

    let with_hole = driver::check_str("hole.ker", "fn f() -> Int { ?x }\n");
    assert!(with_hole.ok(), "{}", with_hole.render());
    assert!(with_hole.termination.is_some(), "expected Some for program with typed hole");
}

// On a 4 MiB thread in a release build, running the termination pass directly
// overflows the stack and ends the test process; running it on its own stack
// inside `check` completes cleanly.
#[cfg(not(debug_assertions))]
#[test]
fn long_with_chain_runs_on_own_stack() {
    let mut src = String::from("fn w(k: () -> Int ! e) -> Int ! e { k() }\nfn deep() -> Int {\n");
    for _ in 0..1_250 {
        src.push_str("    with w()\n");
    }
    src.push_str("    1\n}\n");

    let handle = std::thread::Builder::new()
        .name("with-chain-4m".into())
        .stack_size(4 << 20)
        .spawn(move || {
            let checked = driver::check_str("deep_with.ker", &src);
            assert!(checked.ok(), "{}", checked.render());
            assert!(checked.termination.is_some(), "expected termination result");
        })
        .expect("spawn 4 MiB thread");
    handle.join().expect("4 MiB thread panicked");
}

#[test]
fn short_op_scheme_reports_malformed_op_scheme() {
    let src = "\
effect Box[a] { put() -> Int }
fn f() -> Int ! Box[Int] { put() }
";
    let mut checked = driver::check_labels_off(driver::load("op.ker", src, &driver::no_loader));
    assert!(checked.ok(), "{}", checked.render());
    for scheme in &mut checked.typed.op_schemes {
        scheme.kinds.clear();
    }
    let res = termination::check(&checked.resolved, &checked.typed, &checked.sources, true);
    let kinds: Vec<&'static str> = res.unsupported.iter().map(|u| u.kind).collect();
    assert_eq!(kinds, vec!["malformed_op_scheme"]);
}

fn assert_cli_check_ok(tag: &str, file_name: &str, src: &str) {
    let dir = Scratch::new(tag);
    let file = dir.write(file_name, src);
    let path_str = file.to_str().unwrap();

    let plain = ker_in(&dir.0, &["check", path_str]);
    assert!(plain.status.success(), "stderr: {}", String::from_utf8_lossy(&plain.stderr));
    assert_eq!(String::from_utf8_lossy(&plain.stdout).trim(), "ok: no errors");
    assert!(plain.stderr.is_empty(), "unexpected stderr: {}", String::from_utf8_lossy(&plain.stderr));

    let json_out = ker_in(&dir.0, &["check", "--json", path_str]);
    assert!(json_out.status.success(), "stderr: {}", String::from_utf8_lossy(&json_out.stderr));
    let parsed = Json::parse(&String::from_utf8_lossy(&json_out.stdout)).expect("valid json");
    assert_eq!(parsed.get("ok").and_then(Json::as_bool), Some(true));
    let diags = parsed.get("diagnostics").and_then(Json::as_array).expect("diagnostics array");
    assert!(diags.is_empty(), "expected empty diagnostics array, got {:?}", diags);
}

#[test]
fn spending_the_unit_limit_leaves_check_unchanged() {
    let k = 6usize;
    let mut src = String::from("alias T0 = () -> Int ! {}\n");
    for i in 1..=k {
        src.push_str(&format!("alias T{i} = (T{}, T{})\n", i - 1, i - 1));
    }
    src.push_str("fn sw1(b: Bool, x: T1) -> T1 { let (l, r) = x; if b { (l, r) } else { (r, l) } }\n");
    for i in 2..=k {
        src.push_str(&format!(
            "fn sw{i}(b: Bool, x: T{i}) -> T{i} {{ let (l, r) = x; if b {{ (sw{p}(b, l), sw{p}(b, r)) }} else {{ (sw{p}(b, r), sw{p}(b, l)) }} }}\n",
            p = i - 1
        ));
    }
    src.push_str(&format!("fn use_it(b: Bool, x: T{k}) -> T{k} {{\n"));
    for _ in 0..20 {
        src.push_str(&format!("    let x = sw{k}(b, x)\n"));
    }
    src.push_str("    x\n}\n");

    let checked = driver::check_str("limit.ker", &src);
    assert!(checked.ok(), "{}", checked.render());
    assert!(checked.diagnostics.is_empty(), "expected no diagnostics, got:\n{}", checked.render());
    let res = checked.termination.as_ref().expect("expected termination result");
    assert!(res.objections.is_empty(), "expected no objections, got {:?}", res.objections);
    assert_eq!(res.unsupported, vec![Unsupported::new("too_large", 1)]);

    let (direct, run) =
        termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, false);
    assert!(direct.objections.is_empty(), "expected no objections, got {:?}", direct.objections);
    assert_eq!(direct.unsupported, vec![Unsupported::new("too_large", 1)]);
    assert!(run.used > run.limit, "expected units over limit: {run:?}");
    assert!(run.requested < run.limit_requested, "expected requested bytes under limit: {run:?}");
    assert!(run.peak < run.limit_peak, "expected peak bytes under limit: {run:?}");

    assert_cli_check_ok("limit", "limit.ker", &src);
}

#[test]
fn spending_the_byte_limit_leaves_check_unchanged() {
    let n = 290usize;
    let mut src = String::from("fn f0() -> Int ! {} { 1 }\nfn go() -> Int {\n");
    for i in 1..=n {
        src.push_str(&format!("    let f{i}: () -> Int ! {{}} = f{}\n", i - 1));
    }
    src.push_str(&format!("    f{n}()\n}}\n"));

    let checked = driver::check_str("byte_limit.ker", &src);
    assert!(checked.ok(), "{}", checked.render());
    assert!(checked.diagnostics.is_empty(), "expected no diagnostics, got:\n{}", checked.render());
    let res = checked.termination.as_ref().expect("expected termination result");
    assert!(res.objections.is_empty(), "expected no objections, got {:?}", res.objections);
    assert_eq!(res.unsupported, vec![Unsupported::new("too_large", 1)]);

    let (direct, run) =
        termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, false);
    assert!(direct.objections.is_empty(), "expected no objections, got {:?}", direct.objections);
    assert_eq!(direct.unsupported, vec![Unsupported::new("too_large", 1)]);
    assert!(run.peak > run.limit_peak, "expected peak bytes over limit: {run:?}");
    assert!(run.used < run.limit, "expected units under limit: {run:?}");

    assert_cli_check_ok("byte_limit", "byte_limit.ker", &src);
}
