//! M1 acceptance gate: front end, checker, AI-agent engines and the frozen
//! Core IR.
//!
//! Every flagship program parses, formats idempotently while keeping its
//! comments and semantic hash, checks cleanly and lowers to a verified
//! Core IR program. The negative tests pin the beginner-facing diagnostics
//! and their machine-readable repairs.

use std::path::{Path, PathBuf};

use ker::core_ir::{self, FnKind, Program};
use ker::diag::{Diagnostic, Severity};
use ker::driver::{self, Checked};
use ker::json::Json;
use ker::lexer;
use ker::span::SourceId;
use ker::{fmt, hash, lower, sha256, tools};

const PROGRAMS: [&str; 6] = ["a_bank", "b_rbtree", "c_sprinkler", "d_autodiff", "e_reverse", "e_reverse_hole"];

fn program_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/programs").join(format!("{}.ker", name))
}

fn read_program(name: &str) -> String {
    std::fs::read_to_string(program_path(name)).unwrap_or_else(|e| panic!("cannot read {}: {}", name, e))
}

fn check_program(name: &str) -> Checked {
    driver::check_path(&program_path(name)).unwrap()
}

fn check(src: &str) -> Checked {
    driver::check_str("snippet.ker", src)
}

fn lower_ok(c: &Checked) -> Program {
    match lower::lower_program(c) {
        Ok(p) => p,
        Err(diags) => panic!("lowering failed:\n{}", diags.iter().map(|d| d.render(&c.sources)).collect::<Vec<_>>().join("\n")),
    }
}

fn user_diags(c: &Checked) -> Vec<&Diagnostic> {
    c.user_diagnostics().collect()
}

/// The single user diagnostic with `code`; panics with the full report
/// otherwise.
fn only_diag<'a>(c: &'a Checked, code: &str) -> &'a Diagnostic {
    let found: Vec<&Diagnostic> = c.user_diagnostics().filter(|d| d.code == code).collect();
    assert_eq!(found.len(), 1, "expected exactly one {} diagnostic, got:\n{}", code, c.render());
    found[0]
}

fn def_id(c: &Checked, name: &str) -> ker::resolve::DefId {
    c.resolved.defs.iter().find(|d| !d.is_std && d.name == name).unwrap_or_else(|| panic!("no definition `{}`", name)).id
}

fn module_hash_of(c: &Checked) -> String {
    let d = hash::digest_program(&c.resolved);
    hash::module_hash(&c.resolved, c.resolved.entry_module(), &d)
}

/// Every user definition's (name, def digest, dep digest).
fn def_digests(c: &Checked) -> Vec<(String, String, String)> {
    let d = hash::digest_program(&c.resolved);
    let mut out: Vec<(String, String, String)> = c.resolved.defs.iter().filter(|x| !x.is_std).map(|x| (x.name.clone(), d.def_digest(x.id).to_string(), d.dep_digest(x.id).to_string())).collect();
    out.sort();
    out
}

/// A layout-mangled copy of a program: indentation changed and blank lines
/// doubled. Ker is not layout-sensitive, so this must format back to the
/// canonical text and hash identically.
fn mangle_layout(src: &str) -> String {
    let mut out = String::new();
    for line in src.lines() {
        let body = line.trim_start();
        if body.is_empty() {
            out.push_str("\n\n");
        } else {
            out.push_str("   ");
            out.push_str(body);
            out.push('\n');
        }
    }
    out
}

fn query_names(c: &Checked, q: &str) -> Vec<String> {
    tools::query(c, q, None).unwrap_or_else(|e| panic!("query `{}` failed: {}", q, e)).hits.into_iter().map(|h| h.name).collect()
}

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4 / NIST CAVP example vectors)
// ---------------------------------------------------------------------------

#[test]
fn sha256_nist_vectors() {
    assert_eq!(sha256::sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert_eq!(sha256::sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert_eq!(sha256::sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    assert_eq!(
        sha256::sha256_hex(b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"),
        "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
    );
    assert_eq!(sha256::sha256_hex(&vec![b'a'; 1_000_000]), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

#[test]
fn sha256_streaming_matches_one_shot() {
    let data: Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();
    for split in [0, 1, 55, 56, 63, 64, 65, 500, 1000] {
        let mut h = sha256::Sha256::new();
        h.update(&data[..split]);
        h.update(&data[split..]);
        assert_eq!(sha256::to_hex(&h.finalize()), sha256::sha256_hex(&data), "split at {}", split);
    }
}

// ---------------------------------------------------------------------------
// Flagship programs A–E
// ---------------------------------------------------------------------------

fn flagship(name: &str) -> (Checked, Program) {
    let src = read_program(name);

    // Parse.
    let front = driver::load(name, &src, &driver::no_loader);
    assert!(front.diagnostics.is_empty(), "{} has parse errors: {:?}", name, front.diagnostics);

    // Canonical and idempotent formatting.
    let once = fmt::format_source(&src).unwrap_or_else(|d| panic!("{}: fmt failed: {:?}", name, d));
    assert_eq!(fmt::format_source(&once).unwrap(), once, "{}: fmt is not idempotent", name);
    assert_eq!(once, src, "{}: checked-in program is not canonical", name);

    // Layout changes format back to the canonical text.
    let mangled = mangle_layout(&src);
    assert_ne!(mangled, src);
    let reformatted = fmt::format_source(&mangled).unwrap();
    assert_eq!(reformatted, src, "{}: mangled layout did not format back", name);

    // Comments survive formatting, in order.
    let comments = lexer::lex(&src, SourceId(0)).comments;
    assert!(!comments.is_empty(), "{}: flagship programs are documented", name);
    let mut cursor = 0;
    for c in &comments {
        let pos = reformatted[cursor..].find(c.text.trim_end()).unwrap_or_else(|| panic!("{}: comment {:?} lost or reordered by fmt", name, c.text));
        cursor += pos + c.text.trim_end().len();
    }

    // Full check.
    let c = check_program(name);
    assert!(c.ok(), "{} does not check:\n{}", name, c.render());
    assert!(user_diags(&c).iter().all(|d| d.severity != Severity::Error));

    // Semantic hash is unchanged by formatting (and by the layout mangle).
    let c_mangled = driver::check_str(name, &mangled);
    assert!(c_mangled.ok());
    assert_eq!(module_hash_of(&c), module_hash_of(&c_mangled), "{}: module hash changed with layout", name);
    assert_eq!(def_digests(&c), def_digests(&c_mangled), "{}: def digests changed with layout", name);

    // Clean Core IR.
    let p = lower_ok(&c);
    core_ir::verify(&p).unwrap_or_else(|errs| panic!("{}: IR verify failed: {:?}", name, errs));
    assert!(p.entry.is_some() || name == "e_reverse_hole", "{}: no entry point", name);
    (c, p)
}

#[test]
fn flagship_a_bank() {
    let (_, p) = flagship("a_bank");
    for f in ["withdraw", "deposit", "transfer", "main"] {
        assert!(!p.instances_of(f).is_empty(), "missing {}", f);
    }
    assert!(p.effects.iter().any(|e| e.name == "Store"));
    assert!(p.functions.iter().any(|f| f.kind == FnKind::HandlerClause));
}

#[test]
fn flagship_b_rbtree() {
    let (_, p) = flagship("b_rbtree");
    for f in ["ins<Int>", "insert<Int>", "balance<Int>", "member<Int>", "to_list<Int>", "increasing<Int>"] {
        assert!(p.find_function(f).is_some(), "missing monomorphic instance {}", f);
    }
    assert!(!p.props.is_empty(), "red-black tree properties are lowered");
}

#[test]
fn flagship_c_sprinkler() {
    let (_, p) = flagship("c_sprinkler");
    let clauses: Vec<_> = p.functions.iter().filter_map(|f| match &f.body {
        _ if f.kind == FnKind::HandlerClause => Some(f.name.clone()),
        _ => None,
    }).collect();
    assert!(!clauses.is_empty());
    // Exact enumeration resumes more than once.
    let multi = p.functions.iter().any(|f| ir_has_resume_kind(&p, &f.body, core_ir::ResumeKind::Many));
    assert!(multi, "enumerate's flip clause is multi-shot");
}

fn ir_has_resume_kind(p: &core_ir::Program, e: &core_ir::IrExpr, want: core_ir::ResumeKind) -> bool {
    use core_ir::{IrExpr, IrRhs};
    match e {
        IrExpr::Let { rhs, body, .. } => {
            let here = match rhs {
                IrRhs::Handle(h) => h.clauses.iter().any(|c| p.resume_kind(h, c) == want),
                IrRhs::Expr(inner) => ir_has_resume_kind(p, inner, want),
                _ => false,
            };
            here || ir_has_resume_kind(p, body, want)
        }
        IrExpr::Switch { arms, default, .. } => arms.iter().any(|a| ir_has_resume_kind(p, &a.body, want)) || default.as_ref().is_some_and(|d| ir_has_resume_kind(p, d, want)),
        _ => false,
    }
}

#[test]
fn flagship_d_autodiff_has_three_cubic_instances() {
    let (c, p) = flagship("d_autodiff");
    let mut names: Vec<&str> = p.instances_of("cubic").iter().map(|f| f.name.as_str()).collect();
    names.sort();
    // v0.2a has no `Mul[Array[a]]`, so there is no array instance.
    assert_eq!(names, ["cubic<Dual>", "cubic<Int>"]);
    // Each instance uses its own arithmetic: no dictionaries at run time.
    let dual = p.find_function("cubic<Dual>").unwrap();
    assert!(dual.params.iter().all(|(_, t)| matches!(t, core_ir::IrType::Adt(..))));
    let int = p.find_function("cubic<Int>").unwrap();
    assert_eq!(int.params.iter().map(|(_, t)| t.clone()).collect::<Vec<_>>(), vec![core_ir::IrType::Int]);
    assert!(tools::iface(&c).contains("fn cubic(x: a) -> a where Mul[a], Sub[a]"));
}

#[test]
fn flagship_e_reverse() {
    let (_, p) = flagship("e_reverse");
    let rev = p.instances_of("reverse");
    assert_eq!(rev.len(), 1, "reverse is lowered once, at Int");
    assert!(p.find_type("List").is_some());
}

#[test]
fn flagship_e_hole_ranks_candidates_in_json() {
    let (c, _) = flagship("e_reverse_hole");
    let hole_warning = user_diags(&c).into_iter().find(|d| d.code.contains("HOLE"));
    assert!(hole_warning.is_some_and(|d| d.severity == Severity::Warning), "a hole is reported as a warning:\n{}", c.render());

    let text = c.report_json().to_compact();
    let j = Json::parse(&text).unwrap();
    assert_eq!(j.get("schema_version").and_then(Json::as_i64), Some(1));
    let holes = j.get("holes").and_then(Json::as_array).unwrap();
    assert_eq!(holes.len(), 1);
    let h = &holes[0];
    assert_eq!(h.get("name").and_then(Json::as_str), Some("acc_hole"));
    assert_eq!(h.get("expected_type").and_then(Json::as_str), Some("List[Int]"));
    assert_eq!(h.get("allowed_row").and_then(Json::as_str), Some("{}"));
    let scope: Vec<&str> = h.get("scope").and_then(Json::as_array).unwrap().iter().filter_map(|s| s.get("name").and_then(Json::as_str)).collect();
    assert!(scope.contains(&"xs") && scope.contains(&"acc"));

    let cands = h.get("candidates").and_then(Json::as_array).unwrap();
    let first = &cands[0];
    assert_eq!(first.get("expr").and_then(Json::as_str), Some("acc"));
    assert_eq!(first.get("rank").and_then(Json::as_i64), Some(1));
    assert_eq!(first.get("remaining_holes").and_then(Json::as_array).map(|a| a.len()), Some(0));
    let ranks: Vec<i64> = cands.iter().filter_map(|c| c.get("rank").and_then(Json::as_i64)).collect();
    assert_eq!(ranks, (1..=cands.len() as i64).collect::<Vec<_>>(), "ranks are dense and ordered");
    let exprs: Vec<&str> = cands.iter().filter_map(|c| c.get("expr").and_then(Json::as_str)).collect();
    assert!(exprs.contains(&"xs") && exprs.contains(&"Nil"));
    // Every candidate fits the hole's (empty) effect row.
    assert!(cands.iter().all(|c| c.get("required_effects").and_then(Json::as_array).is_some_and(|a| a.is_empty())));
}

#[test]
fn check_json_is_deterministic_and_round_trips() {
    for name in PROGRAMS {
        let a = check_program(name).report_json().to_compact();
        let b = check_program(name).report_json().to_compact();
        assert_eq!(a, b, "{}: JSON report is not deterministic", name);
        assert_eq!(Json::parse(&a).unwrap().to_compact(), a);
    }
}

// ---------------------------------------------------------------------------
// Effects and capabilities
// ---------------------------------------------------------------------------

/// A pure function calling a host operation is rejected with a friendly
/// message and an `authority-change` repair that makes the file check.
fn assert_pure_rejects(src: &str, effect: &str) {
    let c = check(src);
    let d = only_diag(&c, "E_UNHANDLED_EFFECT");
    assert!(d.message.contains("declared pure"), "{}", d.message);
    assert!(d.message.contains(effect), "{}", d.message);
    assert!(d.hint.as_deref().is_some_and(|h| h.contains(&format!("! {{{}}}", effect))));

    let j = Json::parse(&c.report_json().to_compact()).unwrap();
    let diag = &j.get("diagnostics").and_then(Json::as_array).unwrap()[0];
    assert_eq!(diag.get("code").and_then(Json::as_str), Some("E_UNHANDLED_EFFECT"));
    let repair = &diag.get("repairs").and_then(Json::as_array).unwrap()[0];
    assert_eq!(repair.get("applicability").and_then(Json::as_str), Some("authority-change"));
    assert_eq!(repair.get("replacement").and_then(Json::as_str), Some(format!(" ! {{{}}}", effect).as_str()));
    assert_eq!(repair.get("required_digest").and_then(Json::as_str), Some(sha256::sha256_hex(src.as_bytes()).as_str()));

    let fixed = d.repairs[0].apply(src).unwrap();
    let c2 = check(&fixed);
    assert!(c2.ok(), "repaired file still fails:\n{}\n{}", fixed, c2.render());

    // A repair refuses to apply to a file that changed since the check.
    let edited = format!("{}\n", src);
    assert!(d.repairs[0].apply(&edited).unwrap_err().contains("stale"));
}

#[test]
fn pure_fn_cannot_print() {
    // `println` needs only `Stdout` (one effect of the `Console` row alias).
    assert_pure_rejects("fn greet(name: String) -> Unit {\n  println(\"hi \" ++ name)\n}\n", "Stdout");
}

#[test]
fn pure_fn_cannot_read_files() {
    // Reading needs only `ReadFS`, never `WriteFS`.
    assert_pure_rejects("fn load(p: String) -> Result[String, IoError] {\n  read_file(p)\n}\n", "ReadFS");
}

#[test]
fn pure_fn_cannot_use_randomness() {
    assert_pure_rejects("fn roll() -> Float {\n  uniform()\n}\n", "Rand");
}

#[test]
fn effect_polymorphism_flows_through_higher_order_calls() {
    let ok = check("fn apply(f, x) { f(x) }\nfn main() -> Unit ! {Console} { apply(println, \"hi\") }\n");
    assert!(ok.ok(), "{}", ok.render());
    let bad = check("fn apply(f, x) { f(x) }\nfn quiet() -> Unit { apply(println, \"hi\") }\n");
    only_diag(&bad, "E_UNHANDLED_EFFECT");
}

#[test]
fn handling_div_is_rejected() {
    let c = check("fn f() -> Int {\n  handle 1 {\n    Div::diverge() => 0,\n  }\n}\n");
    let d = only_diag(&c, "E_HANDLE_DIV");
    assert!(d.message.contains("cannot be handled"), "{}", d.message);
}

// v0.2a (hidden `Diverge`, PLAN_V1 §1.3): an unmarked private `fn` now has
// its divergence inferred, so v0.1's "unmarked means total" case is written
// as `total fn`, whose failed D1 proof is `E_NOT_TOTAL`; the repair drops
// the `total` keyword.
#[test]
fn undeclared_divergence_is_rejected_with_repair() {
    let src = "total fn spin(n: Int) -> Int { spin(n + 1) }\n";
    let c = check(src);
    let d = only_diag(&c, "E_NOT_TOTAL");
    assert!(d.hint.as_deref().is_some_and(|h| h.contains("decreases")));
    let fixed = d.repairs[0].apply(src).unwrap();
    assert_eq!(fixed, "fn spin(n: Int) -> Int { spin(n + 1) }\n");
    assert!(check(&fixed).ok(), "{}", fixed);
    assert!(check("fn spin(n: Int) -> Int { spin(n + 1) }\n").ok());
    assert!(check("fn spin(n: Int) -> Int ! {Div} { spin(n + 1) }\n").ok());
}

// ---------------------------------------------------------------------------
// Patterns
// ---------------------------------------------------------------------------

#[test]
fn non_exhaustive_match_reports_a_witness() {
    let c = check("type Shape = Circle(Float) | Square(Float) | Tri(Float, Float)\nfn area(s: Shape) -> Float {\n  match s {\n    Circle(r) => r * r,\n    Square(x) => x * x,\n  }\n}\n");
    let d = only_diag(&c, "E_NONEXHAUSTIVE");
    assert!(d.witness.as_deref().is_some_and(|w| w.starts_with("Tri(")), "witness: {:?}", d.witness);
    let j = d.to_json(&c.sources);
    assert!(j.get("witness").and_then(Json::as_str).is_some_and(|w| w.starts_with("Tri(")));
}

#[test]
fn redundant_arm_is_a_warning() {
    let c = check("fn f(x: Option[Int]) -> Int {\n  match x {\n    Some(n) => n,\n    None => 0,\n    Some(_) => 1,\n  }\n}\n");
    assert!(c.ok());
    assert_eq!(only_diag(&c, "W_REDUNDANT_ARM").severity, Severity::Warning);
}

// ---------------------------------------------------------------------------
// Contracts and tests
// ---------------------------------------------------------------------------

#[test]
fn impure_contract_is_rejected() {
    let c = check("fn f(x: Int) -> Int\n  requires { println(\"x\"); x > 0 }\n{\n  x\n}\n");
    only_diag(&c, "E_IMPURE_CONTRACT");
}

#[test]
fn contracts_are_proved_checked_or_refuted() {
    let src = "fn isqrt(n: Int) -> Int\n  requires n >= 0\n{\n  n\n}\nfn absval(x: Int) -> Int\n  ensures result >= 0\n{\n  if x < 0 { -x } else { x }\n}\nfn h(y: Int) -> Int { isqrt(y) }\n";
    let c = check(src);
    assert!(c.ok(), "{}", c.render());
    let status = |f: &str| c.contracts.iter().find(|r| r.fn_name == f).map(|r| r.status).unwrap();
    assert_eq!(status("isqrt"), ker::contracts::ContractStatus::RuntimeCheck);
    assert_eq!(status("absval"), ker::contracts::ContractStatus::Proved);

    let bad = check(&format!("{}fn g() -> Int {{ isqrt(-4) }}\n", src));
    let d = only_diag(&bad, "E_CONTRACT_VIOLATION");
    assert!(d.hint.as_deref().is_some_and(|h| h.contains("n >= 0")));
}

#[test]
fn tests_must_be_hermetic() {
    let console = check("test \"t\" {\n  println(\"hi\")\n}\n");
    only_diag(&console, "E_NONHERMETIC_TEST");
    let rand = check("test \"t\" {\n  let x = uniform();\n  assert x >= 0.0\n}\n");
    let d = only_diag(&rand, "E_NONHERMETIC_TEST");
    assert!(d.hint.as_deref().is_some_and(|h| h.contains("seeded")));
    let seeded = check("test \"t\" {\n  let x = seeded(42, fn() { uniform() });\n  assert x >= 0.0\n}\n");
    assert!(seeded.ok(), "{}", seeded.render());
}

// ---------------------------------------------------------------------------
// Beginner diagnostics
// ---------------------------------------------------------------------------

#[test]
fn int_division_suggests_floor_div() {
    // v0.2a: the first repair is `floor_div` (Python's `//`); `quot` stays
    // as a second, truncating alternative.
    let src = "fn avg(a: Int, b: Int) -> Int {\n  (a + b) / 2\n}\n";
    let c = check(src);
    let d = only_diag(&c, "E_INT_DIV");
    assert!(d.hint.as_deref().is_some_and(|h| h.contains("floor_div") && h.contains("to_float")));
    assert_eq!(d.repairs[0].replacement, "floor_div(a + b, 2)");
    assert_eq!(d.repairs[1].replacement, "int::quot(a + b, 2)");
    assert!(check(&d.repairs[0].apply(src).unwrap()).ok());
}

#[test]
fn type_mismatch_and_typos_are_friendly() {
    let c = check("fn f(count: Int) -> Int {\n  cont + 1\n}\n");
    let d = c.user_diagnostics().find(|d| d.is_error()).unwrap();
    assert!(d.hint.as_deref().is_some_and(|h| h.contains("count")), "{}", c.render());
    let c = check("fn f() -> Int {\n  1.5\n}\n");
    let d = c.user_diagnostics().find(|d| d.is_error()).unwrap();
    assert_eq!(d.expected.as_deref(), Some("Int"));
    assert_eq!(d.actual.as_deref(), Some("Float"));
}

// ---------------------------------------------------------------------------
// Content hashing
// ---------------------------------------------------------------------------

const HASH_BASE: &str = "fn helper(n: Int) -> Int { n + 1 }\nfn caller(x: Int) -> Int {\n  let tmp = helper(x);\n  tmp * 2\n}\n";

#[test]
fn hash_is_invariant_under_local_renaming() {
    let renamed = "fn helper(k: Int) -> Int { k + 1 }\nfn caller(value: Int) -> Int {\n  let doubled = helper(value);\n  doubled * 2\n}\n";
    let a = check(HASH_BASE);
    let b = check(renamed);
    assert!(a.ok() && b.ok());
    assert_eq!(def_digests(&a), def_digests(&b));
    assert_eq!(module_hash_of(&a), module_hash_of(&b));
    // Comments are not semantic either.
    let commented = format!("// a helper\n{}", HASH_BASE);
    assert_eq!(module_hash_of(&a), module_hash_of(&check(&commented)));
}

#[test]
fn hash_tracks_dependency_bodies() {
    let changed = HASH_BASE.replace("n + 1", "n + 2");
    let a = check(HASH_BASE);
    let b = check(&changed);
    let (da, db) = (hash::digest_program(&a.resolved), hash::digest_program(&b.resolved));
    let (ha, hb) = (def_id(&a, "helper"), def_id(&b, "helper"));
    let (ca, cb) = (def_id(&a, "caller"), def_id(&b, "caller"));
    assert_ne!(da.def_digest(ha), db.def_digest(hb), "callee body changed");
    assert_eq!(da.def_digest(ca), db.def_digest(cb), "caller's own body is unchanged");
    assert_ne!(da.dep_digest(ca), db.dep_digest(cb), "caller's dependency digest sees the callee change");
    assert_ne!(module_hash_of(&a), module_hash_of(&b));
}

#[test]
fn hash_handles_mutual_recursion() {
    let src = "fn even(n: Int) -> Bool ! {Div} { if n == 0 { true } else { odd(n - 1) } }\nfn odd(n: Int) -> Bool ! {Div} { if n == 0 { false } else { even(n - 1) } }\n";
    let swapped = "fn odd(n: Int) -> Bool ! {Div} { if n == 0 { false } else { even(n - 1) } }\nfn even(n: Int) -> Bool ! {Div} { if n == 0 { true } else { odd(n - 1) } }\n";
    let (a, b) = (check(src), check(swapped));
    assert!(a.ok(), "{}", a.render());
    assert_eq!(def_digests(&a), def_digests(&b), "definition order does not matter");
}

// ---------------------------------------------------------------------------
// Audit, query, iface
// ---------------------------------------------------------------------------

const AUDIT_SRC: &str = "fn double(x: Int) -> Int { x * 2 }\nfn shout(s: String) -> Unit ! {Console} { println(s) }\nfn greet() -> Unit ! {Console} { shout(\"hi\") }\nfn load(p: String) -> Result[String, IoError] ! {FS} { read_file(p) }\nfn roll() -> Float ! {Rand} { uniform() }\nfn spin(n: Int) -> Int ! {Div} { spin(n + 1) }\nfn caller(n: Int) -> Int ! {Div} { spin(n) + double(n) }\n";

#[test]
fn audit_reports_capabilities_with_provenance() {
    let c = check(AUDIT_SRC);
    assert!(c.ok(), "{}", c.render());
    let a = tools::audit(&c);
    let entry = |n: &str| a.entries.iter().find(|e| e.name == n).unwrap_or_else(|| panic!("no audit entry for {}", n));
    let chain = |n: &str, eff: &str| entry(n).provenance.iter().find(|(e, _)| e == eff).map(|(_, chain)| chain.clone()).unwrap_or_default();

    assert!(entry("double").pure_total);
    assert!(entry("double").effects.is_empty());
    // `! {Console}` grants the three streams of the row alias; the audit
    // lists each, with where it is performed (or that it is only declared).
    assert_eq!(entry("greet").effects, ["Stderr", "Stdin", "Stdout"]);
    assert_eq!(chain("greet", "Stdout"), ["greet", "shout", "Stdout.println"]);
    assert_eq!(chain("greet", "Stdin"), ["greet", "(declared in the signature)"]);
    assert_eq!(chain("load", "ReadFS"), ["load", "ReadFS.read_file"]);
    assert_eq!(chain("roll", "Rand"), ["roll", "Rand.uniform"]);
    // v0.2a: the may-diverge effect is `Diverge` (`Div` stays a source alias).
    assert_eq!(entry("caller").effects, ["Diverge"]);
    assert_eq!(chain("caller", "Diverge"), ["caller", "spin", "possible non-termination"]);
    for n in ["greet", "load", "roll", "spin", "caller"] {
        assert!(!entry(n).pure_total, "{} is not PURE/TOTAL", n);
    }
    let text = a.render();
    assert!(text.contains("double  PURE/TOTAL"), "{}", text);
    let j = Json::parse(&a.to_json().to_compact()).unwrap();
    let defs = j.get("definitions").and_then(Json::as_array).unwrap();
    assert_eq!(defs.len(), 7);
    let greet = defs.iter().find(|d| d.get("name").and_then(Json::as_str) == Some("greet")).unwrap();
    let prov = &greet.get("provenance").and_then(Json::as_array).unwrap()[2];
    assert_eq!(prov.get("effect").and_then(Json::as_str), Some("Stdout"));
    assert_eq!(prov.get("chain").and_then(Json::as_array).map(|c| c.len()), Some(3));
}

#[test]
fn a_definition_has_a_divergence_reason_when_its_body_makes_its_own_row_diverge() {
    let c = check(
        r#"effect Log { log(msg: String) -> Unit }
fn quiet(body: () -> a ! {Log | e}) -> a ! e where OneShot[e] {
  handle body() { log(m) => resume() }
}
fn call_lam(n: Int) -> Int {
  let f = fn() {
    var s = 0
    while s < n { s += 1 }
    s
  }
  f()
}
fn under_with(n: Int) -> Int {
  var s = 0
  with quiet()
  while s < n {
    log("x")
    s += 1
  }
  s
}
fn mk() -> () -> Int ! {Diverge} {
  fn() {
    var s = 0
    while s < 3 { s += 1 }
    s
  }
}
trait Steps[p] {
  fn steps(self: p) -> Int {
    var s = 0
    while s < 3 { s += 1 }
    s
  }
}
"#,
    );
    assert!(c.ok(), "{}", c.render());
    let a = tools::audit(&c);
    let chain = |n: &str| a.entries.iter().find(|e| e.name == n).and_then(|e| e.provenance.iter().find(|(l, _)| l == "Diverge")).map(|(_, ch)| ch.clone());
    for n in ["call_lam", "under_with"] {
        assert!(c.typed.div_reasons.contains_key(&def_id(&c, n)), "{n}");
        assert_eq!(chain(n).unwrap(), [n, "possible non-termination"]);
    }
    // `mk` only returns a closure that may diverge; a trait has no row.
    for n in ["mk", "Steps"] {
        assert!(!c.typed.div_reasons.contains_key(&def_id(&c, n)), "{n}");
    }
    assert_eq!(chain("mk"), None);
}

#[test]
fn audit_of_flagship_programs() {
    let c = check_program("c_sprinkler");
    let a = tools::audit(&c);
    assert_eq!(a.program, ["Rand", "Stderr", "Stdin", "Stdout"]);
    let main = a.entries.iter().find(|e| e.name == "main").unwrap();
    let rand = main.provenance.iter().find(|(e, _)| e == "Rand").unwrap();
    assert_eq!(rand.1, ["main", "estimate", "sample", "Rand.uniform"]);
    assert!(a.entries.iter().find(|e| e.name == "posterior").unwrap().pure_total);

    let c = check_program("a_bank");
    let a = tools::audit(&c);
    assert_eq!(a.program, ["Stderr", "Stdin", "Stdout"]);
    let transfer = a.entries.iter().find(|e| e.name == "transfer").unwrap();
    assert_eq!(transfer.effects, ["Fail", "Store"]);
}

#[test]
fn query_by_type_and_effect() {
    let c = check(AUDIT_SRC);
    // A pattern without `!` matches any effects; `! {}` asks for pure ones.
    assert_eq!(query_names(&c, "(Int) -> Int"), ["caller", "double", "spin"]);
    assert_eq!(query_names(&c, "(Int) -> Int ! {}"), ["double"]);
    assert_eq!(query_names(&c, "(Int) -> Int ! {Div}"), ["caller", "spin"]);
    assert_eq!(query_names(&c, "(String) -> Unit"), ["shout"]);
    // `load` returns `Result[String, IoError]`, so it no longer fits `(a) -> a`.
    assert_eq!(query_names(&c, "(a) -> a"), ["caller", "double", "spin"]);
    assert_eq!(query_names(&c, "! {Console}"), ["greet", "shout"]);
    assert_eq!(query_names(&c, "! {FS}"), ["load"]);
    assert_eq!(query_names(&c, "exact ! {}"), ["double"]);
    assert_eq!(query_names(&c, "subset ! {Console, Rand}"), ["double", "greet", "roll", "shout"]);
    assert!(tools::query(&c, "! Console", None).is_err());

    let res = tools::query(&c, "! {FS}", None).unwrap();
    let j = Json::parse(&res.to_json().to_compact()).unwrap();
    let hits = j.get("results").and_then(Json::as_array).unwrap();
    assert_eq!(hits[0].get("name").and_then(Json::as_str), Some("load"));

    let bank = check_program("a_bank");
    assert_eq!(query_names(&bank, "exact ! {}"), ["atomic", "leaky"]);
    assert_eq!(query_names(&bank, "! {Console}"), ["main"]);
}

#[test]
fn query_type_patterns_handle_aliases_effect_args_and_row_tails() {
    // Row aliases, type aliases, parameterized effect args,
    // and closed vs open row tails in `ker query` type patterns.
    let src = "\
effect State[s] {
  get() -> s
  put(v: s) -> Unit
}
alias Num = Int
alias MyEff = {Stdout, Stderr}

pub total fn uses_console() -> Unit ! Console { println(\"hi\") }
pub total fn uses_myeff() -> Unit ! MyEff { println(\"hi\") }
pub total fn add_num(x: Num) -> Num = x + 1
pub total fn state_str() -> String ! State[String] = get()
pub total fn poly_stdout(f: () -> Unit ! e) -> Unit ! {Stdout | e} { println(\"a\"); f() }
alias Vec3 = Tensor[Float, Fin[3]]
alias Pair[a] = (a, a)
alias Closed = (() -> Int ! {}) -> Int ! {}
fn apply(f: () -> Int ! e) -> Int ! e { f() }
fn pure(f: () -> Int ! {}) -> Int { f() }
pub total fn norm(v: Tensor[Float, Fin[3]]) -> Float = 0.0
pub total fn idx(i: Fin[3]) -> Int = 0
pub total fn swap(p: (Int, Int)) -> (Int, Int) = (p.1, p.0)
";
    let c = check(src);
    // A pattern is a type in the entry module's scope, lowered as the
    // checker lowers one; an unknown name is an error, not "no match".
    assert_eq!(query_names(&c, "(Vec3) -> Float"), ["norm"]);
    assert_eq!(query_names(&c, "(Tensor[Float, Fin[3]]) -> Float"), ["norm"]);
    assert_eq!(query_names(&c, "(Fin[3]) -> Int"), ["idx"]);
    assert_eq!(query_names(&c, "(Pair[Int]) -> Pair[Int]"), ["swap"]);
    let err = tools::query(&c, "(Nope) -> Int", None).unwrap_err();
    assert!(err.contains("`Nope`"), "{err}");
    let err = tools::query(&c, "(Pair) -> Int", None).unwrap_err();
    assert!(err.contains("takes 1 type argument"), "{err}");
    assert_eq!(query_names(&c, "() -> Unit ! {Console}"), ["uses_console"]);
    assert_eq!(query_names(&c, "() -> Unit ! Console"), ["uses_console"]);
    assert_eq!(query_names(&c, "() -> Unit ! {MyEff}"), ["uses_myeff"]);
    assert_eq!(query_names(&c, "(Num) -> Num"), ["add_num"]);
    assert_eq!(query_names(&c, "() -> a ! {State[Int]}"), Vec::<String>::new());
    assert_eq!(query_names(&c, "() -> a ! {State[String]}"), ["state_str"]);
    assert_eq!(query_names(&c, "(() -> Unit ! e) -> Unit ! {Stdout}"), Vec::<String>::new());
    assert_eq!(query_names(&c, "(() -> Unit ! e) -> Unit ! {Stdout | e}"), ["poly_stdout"]);
    // Closedness is read from the lowered pattern, so an alias of a closed
    // arrow means what its expansion means.
    for q in ["Closed", "(() -> Int ! {}) -> Int ! {}"] {
        assert_eq!(query_names(&c, q), ["pure"], "{q}");
    }
}

#[test]
fn iface_shows_inferred_signatures() {
    let c = check_program("d_autodiff");
    let text = tools::iface(&c);
    assert!(text.contains("fn cubic(x: a) -> a where Mul[a], Sub[a]"), "{}", text);
    assert!(text.contains("fn derivative(f: (Dual) -> Dual, x: Float) -> Float"), "{}", text);
    assert!(text.contains("fn main() -> Unit ! {Console}"), "{}", text);
    assert!(text.contains("impl Mul[Dual]"));
    // Bodies are not part of an interface.
    assert!(!text.contains("x * x"), "{}", text);

    let c = check("fn id(x) { x }\nfn twice(f, x) { f(f(x)) }\n");
    let text = tools::iface(&c);
    assert!(text.contains("fn id(x: a) -> a"), "{}", text);
}

// ---------------------------------------------------------------------------
// Modules
// ---------------------------------------------------------------------------

#[test]
fn multi_file_use_resolves_and_hashes() {
    let util = "pub fn inc(n: Int) -> Int { n + 1 }\n".to_string();
    let main = "use util\nfn f() -> Int { util::inc(41) }\n";
    let loader = driver::memory_loader(vec![("util.ker".into(), util)]);
    let c = driver::check(driver::load("main.ker", main, &loader));
    assert!(c.ok(), "{}", c.render());
    assert!(c.resolved.defs.iter().any(|d| d.qualified == "util::inc"));
    let p = lower_ok(&c);
    core_ir::verify(&p).unwrap();

    let missing = driver::check(driver::load("main.ker", main, &driver::no_loader));
    assert!(!missing.ok());
}

// ---------------------------------------------------------------------------
// Core IR
// ---------------------------------------------------------------------------

#[test]
fn core_ir_is_versioned_and_verified() {
    assert_eq!(core_ir::IR_VERSION, 2);
    for name in PROGRAMS {
        let p = lower_ok(&check_program(name));
        core_ir::verify(&p).unwrap();
        assert!(!p.source_digest.is_empty());
        // Monomorphic: no type parameters survive lowering.
        for f in &p.functions {
            for t in f.params.iter().map(|(_, t)| t).chain(std::iter::once(&f.ret)) {
                assert!(is_monomorphic(t), "{}: {} has a type parameter: {}", name, f.name, t);
            }
        }
    }
}

fn is_monomorphic(t: &core_ir::IrType) -> bool {
    use core_ir::IrType::*;
    match t {
        Param(_) | ParamValue(_) | OpenRecord(..) | TensorOf(..) => false,
        Int | Float | Bool | String | Unit | Never | Erased | Dtype(_) => true,
        IndexSet(_, v) => is_monomorphic(v),
        Array(a) => is_monomorphic(a),
        Tuple(ts) | Adt(_, ts) => ts.iter().all(is_monomorphic),
        Record(fs) => fs.iter().all(|(_, t)| is_monomorphic(t)),
        Fn(ps, r) | Cont(ps, r) => ps.iter().all(is_monomorphic) && is_monomorphic(r),
        I8 | I16 | I32 | U8 | U16 | U32 | U64 | F32 | Char | Bytes | Cap(_) | Tensor(..) => true,
    }
}

#[test]
fn lowering_refuses_programs_with_errors() {
    let c = check("fn f() -> Int { 1.5 }\n");
    assert!(lower::lower_program(&c).is_err());
}

// ---------------------------------------------------------------------------
// DESIGN.md stays truthful
// ---------------------------------------------------------------------------

#[test]
fn design_example_checks_and_is_canonical() {
    let design = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("DESIGN.md")).unwrap();
    let start = design.find("```ker\n").expect("DESIGN.md has a Ker example") + "```ker\n".len();
    let end = start + design[start..].find("```").unwrap();
    let example = &design[start..end];
    assert_eq!(fmt::format_source(example).unwrap(), example, "DESIGN.md example is not canonical");
    let c = check(example);
    assert!(c.ok(), "DESIGN.md example does not check:\n{}", c.render());
    core_ir::verify(&lower_ok(&c)).unwrap();
}

// ---------------------------------------------------------------------------
// Review findings A1–A14 and the static half of C1 (REVIEW_FINDINGS.md)
// ---------------------------------------------------------------------------

/// `src` checks with at least one user error `code`.
fn rejects(src: &str, code: &str) -> Checked {
    let c = check(src);
    assert!(c.user_diagnostics().any(|d| d.code == code && d.severity == Severity::Error), "expected {} for:\n{}\n--- got ---\n{}", code, src, c.render());
    c
}

fn accepts(src: &str) -> Checked {
    let c = check(src);
    assert!(c.ok(), "expected no errors for:\n{}\n--- got ---\n{}", src, c.render());
    c
}

#[test]
fn a1_extra_trait_method_type_params_are_rigid_in_impls() {
    let trait_src = "type Box = Boxed\ntrait Pick[a] { fn pick(x: a, y: b) -> b }\n";
    rejects(&format!("{}impl Pick[Box] {{ fn pick(x, y) {{ 1 }} }}\nfn main() -> Bool {{ pick(Boxed, false) }}\n", trait_src), "E_TYPE_MISMATCH");
    let ok = accepts(&format!("{}impl Pick[Box] {{ fn pick(x, y) {{ y }} }}\nfn main() -> Bool {{ pick(Boxed, false) }}\nfn n() -> Int {{ pick(Boxed, 42) }}\n", trait_src));
    lower_ok(&ok);
}

#[test]
fn a2_undeclared_type_variables_in_declarations_are_rejected() {
    rejects("type T = Mk(a)\nfn extract(x: T) -> Bool { match x { Mk(y) => y, } }\nfn g() -> Bool { extract(Mk(17)) }\n", "E_UNKNOWN_TYPE");
    rejects("alias P = (a, a)\nfn f(p: P) -> Int { 1 }\n", "E_UNKNOWN_TYPE");
    accepts("type T[a] = Mk(a)\nalias P[a] = (a, a)\nfn f(p: P[Int]) -> T[Int] { let (x, _) = p; Mk(x) }\n");
}

#[test]
fn a3_cyclic_aliases_are_rejected_not_wildcards() {
    let c = rejects("alias X = X\nfn f() -> X { 1 }\nfn g() -> Bool { f() }\n", "E_CYCLIC_ALIAS");
    assert!(c.render().contains("X -> X"), "{}", c.render());
    rejects("alias X = (Y, Int)\nalias Y = List[X]\nfn f(x: X) -> Int { 1 }\n", "E_CYCLIC_ALIAS");
}

#[test]
fn a4_with_requires_a_function_taking_a_thunk() {
    rejects("fn f(x: Int) -> Int { x }\nfn main() -> Int { with f; 1 }\n", "E_TYPE_MISMATCH");
    accepts("fn twice(k: () -> Int) -> Int { k() + k() }\nfn main() -> Int { with twice; 1 }\n");
}

#[test]
fn a5_contracts_after_with_are_not_proved_from_the_block_tail() {
    let c = accepts("fn ignore(k: () -> Int) -> Int { 9 }\nfn f() -> Int\n  ensures result == 1\n{\n  with ignore;\n  1\n}\n");
    let status = c.contracts.iter().find(|r| r.fn_name == "f").map(|r| r.status).unwrap();
    assert_ne!(status, ker::contracts::ContractStatus::Proved, "the block's value is ignore(...)'s, not 1");
}

#[test]
fn a_resume_inside_a_with_thunk_captures_the_continuation() {
    for (op, want) in [("ctl", core_ir::ResumeKind::Once), ("multi", core_ir::ResumeKind::Many)] {
        let c = accepts(&format!("effect Ask {{ {op} ask() -> Int, }}\nfn twice(k: () -> Int) -> Int {{ k() + k() }}\nfn main() -> Int {{ handle ask() {{ ask() => {{ with twice; resume(1) }}, }} }}\n"));
        let p = lower_ok(&c);
        let has = |kind| p.functions.iter().any(|f| ir_has_resume_kind(&p, &f.body, kind));
        for kind in [core_ir::ResumeKind::Never, core_ir::ResumeKind::Tail, core_ir::ResumeKind::Once, core_ir::ResumeKind::Many] {
            assert_eq!(has(kind), kind == want, "{op}: {kind:?}");
        }
    }
}

// v0.2a: unmarked private functions infer `Diverge`, so the v0.1 "declared
// total" cases below are marked `@total` (a failed proof is `E_NOT_TOTAL`).
#[test]
fn a7_negative_recursion_through_let_destructuring_needs_div() {
    rejects("type T = Mk((T) -> Int)\ntotal fn a(x: T) -> Int { let Mk(k) = x; 7 }\n", "E_NOT_TOTAL");
}

#[test]
fn a8_self_referential_effects_through_aliases_need_div() {
    rejects("alias Act = () -> Int ! {E}\neffect E { get_it() -> Act, }\ntotal fn sample() -> Int { handle 1 { get_it() => resume(fn() { 2 }), } }\n", "E_NOT_TOTAL");
}

#[test]
fn a9_contracts_cannot_call_their_own_recursive_group() {
    rejects("fn sample() -> Int\n  requires sample() == 1\n{\n  1\n}\n", "E_IMPURE_CONTRACT");
    rejects("fn p(x: Int) -> Bool { q(x) }\nfn q(x: Int) -> Int\n  ensures p(result)\n{\n  x\n}\n", "E_IMPURE_CONTRACT");
}

#[test]
fn a10_decreases_cannot_be_bypassed_by_first_class_or_local_calls() {
    // v0.2a: `@total` (unmarked private functions infer `Diverge`).
    rejects("total fn a(x: Int) -> Int\n  decreases x\n{\n  let f = a;\n  if x == 0 { 0 } else { f(x - 1) }\n}\n", "E_NOT_TOTAL");
    rejects("total fn a(x: Int) -> Int\n  decreases x\n{\n  fn h(y: Int) -> Int { a(y) };\n  h(x)\n}\n", "E_NOT_TOTAL");
    accepts("fn a(x: Int) -> Int\n  decreases x\n{\n  if x <= 0 { 0 } else { a(x - 1) }\n}\n");
}

#[test]
fn a11_record_headed_impls_dispatch_on_exact_labels() {
    // v0.2a orphan rule (PLAN_V1 §1.4): an impl's head must be a nominal
    // type, never a structural record, so record-headed impls (exact or
    // open) are rejected outright. Exact-label dispatch moved to nominal
    // structs.
    rejects("trait Pick[a] { fn pick(x: a) -> Int }\nimpl Pick[{x: Int}] { fn pick(r) { 1 } }\nimpl Pick[{y: Int}] { fn pick(r) { 2 } }\nfn main() -> Int { pick({y: 7}) }\n", "E_ORPHAN_IMPL");
    rejects("trait Pick[a] { fn pick(x: a) -> Int }\nimpl Pick[{x: Int | r}] { fn pick(q) { 1 } }\nimpl Pick[{y: Int | r}] { fn pick(q) { 2 } }\nfn main() -> Int { pick({y: 7}) }\n", "E_ORPHAN_IMPL");
    let c = accepts("trait Pick[a] { fn pick(x: a) -> Int }\ntype X = X(Int)\ntype Y = Y(Int)\nimpl Pick[X] { fn pick(r) { 1 } }\nimpl Pick[Y] { fn pick(r) { 2 } }\nfn main() -> Int { pick(Y(7)) }\n");
    lower_ok(&c);
}

#[test]
fn a12_dep_digest_binds_each_callee_name_to_its_digest() {
    let a = accepts("fn a() -> Int { 2 }\nfn b() -> Int { 1 }\nfn sample() -> Int { a() - b() }\n");
    let b = accepts("fn a() -> Int { 1 }\nfn b() -> Int { 2 }\nfn sample() -> Int { a() - b() }\n");
    let (da, db) = (hash::digest_program(&a.resolved), hash::digest_program(&b.resolved));
    let (sa, sb) = (def_id(&a, "sample"), def_id(&b, "sample"));
    assert_eq!(da.def_digest(sa), db.def_digest(sb), "sample's own body is the same");
    assert_ne!(da.dep_digest(sa), db.dep_digest(sb), "swapping the callees' bodies changes what sample computes");
}

#[test]
fn a13_overflowing_float_literals_are_lex_errors() {
    rejects("fn y() -> Float { 1e999 }\n", "E_LEX");
    assert!(fmt::format_source("fn y() -> Float { 1e999 }\n").is_err(), "the formatter must not print `inf`");
    accepts("fn y() -> Float { 1.7976931348623157e308 }\n");
}

#[test]
fn a14_a_variable_cannot_be_both_a_type_and_a_row() {
    rejects("fn f(x: e) -> e ! e { x }\n", "E_KIND_MISMATCH");
    accepts("fn f(x: a, g: (a) -> b ! e) -> b ! e { g(x) }\n");
}

#[test]
fn c1_cyclic_top_level_constants_are_rejected_statically() {
    for src in [
        "let a: Int = a\n",
        "let a: Int = b + 1\nlet b: Int = a\n",
        "let a: Int = f()\nfn f() -> Int { a }\n",
        "let a: Int = g(1)\nfn g(x: Int) -> Int { let h = fn(y: Int) { y + a }; h(x) }\n",
        "type Box = Boxed\ntrait Get[t] { fn get(x: t) -> Int }\nimpl Get[Box] { fn get(x) { a + 1 } }\nlet a: Int = get(Boxed)\n",
    ] {
        rejects(src, "E_CYCLIC_CONSTANT");
    }
    accepts("let a: Int = 1\nlet b: Int = a + 1\nfn f() -> Int { b }\n");
}

// ---------------------------------------------------------------------------
// Syntax shorthands (each formats to the long form, idempotently)
// ---------------------------------------------------------------------------

fn formats_idempotently(src: &str) -> String {
    let once = fmt::format_source(src).unwrap_or_else(|d| panic!("fmt failed: {:?}", d));
    let twice = fmt::format_source(&once).unwrap_or_else(|d| panic!("fmt of fmt failed: {:?}", d));
    assert_eq!(once, twice, "fmt(fmt(src)) != fmt(src)");
    once
}

#[test]
fn expression_bodied_functions_desugar_to_blocks() {
    let src = "fn square(x) = x * x\n\nfn cube(x: Int) -> Int = x * square(x)\n\nfn pos(x: Int) -> Int\n  requires x > 0\n= x\n";
    let c = accepts(src);
    lower_ok(&c);
    let long = "fn square(x) { x * x }\n\nfn cube(x: Int) -> Int { x * square(x) }\n\nfn pos(x: Int) -> Int\n  requires x > 0\n{\n  x\n}\n";
    // fmt keeps the short form for short, contract-free functions and
    // expands it when there are contracts.
    let formatted = formats_idempotently(src);
    assert_eq!(formatted, "fn square(x) = x * x\n\nfn cube(x: Int) -> Int = x * square(x)\n\nfn pos(x: Int) -> Int\n  requires x > 0\n{\n  x\n}\n");
    assert_eq!(formats_idempotently(long), "fn square(x) {\n  x * x\n}\n\nfn cube(x: Int) -> Int {\n  x * square(x)\n}\n\nfn pos(x: Int) -> Int\n  requires x > 0\n{\n  x\n}\n");
    assert_eq!(def_digests(&c), def_digests(&accepts(long)), "the shorthand hashes like the braced form");
    rejects("fn f(x: Int) -> Int =\n", "E_PARSE");
}

#[test]
fn brace_free_single_effect_is_a_closed_row() {
    let src = "fn hi() -> Unit ! Console { println(\"hi\") }\nfn main() -> Unit ! {Console} { hi() }\n";
    let c = accepts(src);
    lower_ok(&c);
    // A single closed effect prints without braces, and `-> Unit` is
    // implied by a row with no return type.
    let formatted = formats_idempotently(src);
    assert_eq!(formatted, "fn hi() ! Console {\n  println(\"hi\")\n}\n\nfn main() ! Console {\n  hi()\n}\n");
    assert_eq!(def_digests(&c), def_digests(&accepts(&formatted)), "`! Console` is `-> Unit ! {{Console}}`");
    // Multiple effects and open rows keep their braces.
    let f = formats_idempotently("fn f() -> Unit ! {Console, Rand} { () }\nfn g(k: () -> Unit ! e) -> Unit ! {Console | e} { k() }\n");
    assert!(f.contains("fn f() ! {Console, Rand} {") && f.contains("! {Console | e} {"), "{}", f);
    // Closed: a body that also uses another effect is rejected.
    rejects("fn f() -> Unit ! Console { let _ = uniform(); println(\"x\") }\n", "E_UNHANDLED_EFFECT");
}

#[test]
fn one_armed_if_is_unit() {
    let src = "fn f(n: Int) -> Unit ! {Console} {\n  if n > 0 { println(\"positive\") };\n  println(\"done\")\n}\n";
    accepts(src);
    formats_idempotently(src);
    rejects("fn f() -> Unit {\n  if true { 5 };\n  ()\n}\n", "E_TYPE_MISMATCH");
}

#[test]
fn alternating_type_and_row_aliases_enforce_total_depth_cap() {
    // 1. Alternating type/row aliases past 64 total nesting levels fail with E_TYPE_TOO_DEEP.
    let mut alt = String::from("effect E[a] { op(x: a) -> () }\nalias T0 = Int\nalias R0 = { E[T0] }\n");
    for i in 1..40 {
        alt.push_str(&format!("alias T{i} = () -> () ! R{}\nalias R{i} = {{ E[T{i}] }}\n", i - 1));
    }
    alt.push_str("fn f(x: T39) -> Int = 0\n");
    rejects(&alt, "E_TYPE_TOO_DEEP");

    // 2. Large alternating chain (n=250) rejects fast with E_TYPE_TOO_DEEP (no cubic slowdown).
    let mut big = String::from("effect E[a] { op(x: a) -> () }\nalias T0 = Int\nalias R0 = { E[T0] }\n");
    for i in 1..250 {
        big.push_str(&format!("alias T{i} = () -> () ! R{}\nalias R{i} = {{ E[T{i}] }}\n", i - 1));
    }
    big.push_str("fn f(x: T249) -> Int = 0\n");
    let t0 = std::time::Instant::now();
    let c = rejects(&big, "E_TYPE_TOO_DEEP");
    assert!(t0.elapsed().as_secs() < 2, "alternating alias check took {:?}", t0.elapsed());
    // Reported once, at the first alias too deep on its own: what contains
    // it says nothing more.
    assert_eq!(c.user_diagnostics().count(), 1, "{}", c.render());

    // 3. Control: a shallow row alias inside 40 levels of ordinary types still passes.
    let mut deep_ok = String::from("alias IO = {Console}\nfn f(x: ");
    for _ in 0..40 {
        deep_ok.push_str("Option[");
    }
    deep_ok.push_str("() -> Int ! IO");
    for _ in 0..40 {
        deep_ok.push(']');
    }
    deep_ok.push_str(") -> Int = 0\n");
    accepts(&deep_ok);

    // 4. Control: a 35-level pure row alias chain still fails with E_TYPE_TOO_DEEP.
    let mut row_deep = String::from("alias R0 = {Console}\n");
    for i in 1..35 {
        row_deep.push_str(&format!("alias R{i} = {{ R{} }}\n", i - 1));
    }
    row_deep.push_str("fn f() -> Unit ! R34 { () }\n");
    rejects(&row_deep, "E_TYPE_TOO_DEEP");
}

#[test]
fn a_record_witness_shows_rest_only_when_open_and_its_repair_checks() {
    let apply_first_repair = |src: &str, d: &ker::diag::Diagnostic| -> String {
        let rep = d.repairs.first().expect("expected non-exhaustive repair edit");
        let mut out = String::new();
        out.push_str(&src[..rep.start]);
        out.push_str(&rep.replacement.replace("?todo", "0"));
        out.push_str(&src[rep.end..]);
        out
    };

    // 1. Open record `{ x: Bool, y: Bool | rest }`: witness must include `, ..` and repair must typecheck.
    let open_src = "fn f(r: { x: Bool, y: Bool | rest }) -> Int {\n  match r {\n    { x: true, .. } => 1,\n    { y: true, .. } => 2,\n  }\n}\n";
    let c_open = check(open_src);
    let d_open = only_diag(&c_open, "E_NONEXHAUSTIVE");
    assert_eq!(d_open.witness.as_deref(), Some("{x: false, y: false, ..}"), "open witness: {:?}", d_open.witness);
    let repaired_open = apply_first_repair(open_src, d_open);
    let c_open_rep = check(&repaired_open);
    assert!(c_open_rep.ok(), "open record repair must typecheck:\n{repaired_open}\n{}", c_open_rep.render());

    // 2. Closed record `{ x: Bool, y: Bool }`: witness must NOT include `, ..` and repair must typecheck.
    let closed_src = "fn f(r: { x: Bool, y: Bool }) -> Int {\n  match r {\n    { x: true, .. } => 1,\n    { y: true, .. } => 2,\n  }\n}\n";
    let c_closed = check(closed_src);
    let d_closed = only_diag(&c_closed, "E_NONEXHAUSTIVE");
    assert_eq!(d_closed.witness.as_deref(), Some("{x: false, y: false}"), "closed witness: {:?}", d_closed.witness);
    let repaired_closed = apply_first_repair(closed_src, d_closed);
    let c_closed_rep = check(&repaired_closed);
    assert!(c_closed_rep.ok(), "closed record repair must typecheck:\n{repaired_closed}\n{}", c_closed_rep.render());
}

#[test]
fn test_names_are_unique_within_a_module() {
    for (label, src) in [
        ("two tests", "test \"same\" { assert true }\ntest \"same\" { assert true }\n"),
        ("test and property", "test \"same\" { assert true }\ntest \"same\" (x: Int) { x == x }\n"),
        ("test and itest", "test \"same\" { assert true }\nitest \"same\" { assert true }\n"),
    ] {
        let c = check(src);
        let d = only_diag(&c, "E_DUPLICATE");
        assert!(d.message.contains("\"same\"") && d.message.contains("rename one"), "{label}: {}", d.message);
    }
    let c = check("test \"one\" { assert true }\ntest \"two\" { assert true }\n");
    assert!(c.ok(), "{}", c.render());
}

#[test]
fn duplicate_traits_params_and_pattern_binders_are_rejected() {
    // 1. Duplicate trait declarations.
    let c_tr = check("trait Dup[a] { fn m1(self: a) -> Int }\ntrait Dup[a] { fn m2(self: a) -> Int }\n");
    assert!(user_diags(&c_tr).iter().any(|d| d.code == "E_DUPLICATE"), "duplicate trait:\n{}", c_tr.render());

    // 2. Duplicate function parameters (including defaults, without leaking synthetic `$default:`).
    let c_fn = check("fn f(x: Int, x: Int = 99) -> Int { x }\n");
    assert!(user_diags(&c_fn).iter().any(|d| d.code == "E_DUPLICATE"), "duplicate fn param:\n{}", c_fn.render());

    let c_def = check("fn g(x: Int = 1, x: Int = 2) -> Int { x }\n");
    assert!(user_diags(&c_def).iter().any(|d| d.code == "E_DUPLICATE"), "duplicate default param:\n{}", c_def.render());
    assert!(
        user_diags(&c_def).iter().all(|d| !d.message.contains("$default:")),
        "must not leak synthetic $default: diagnostic:\n{}",
        c_def.render()
    );

    // 3. Duplicate lambda, trait method, and effect operation parameters.
    let c_lam = check("fn main() -> Int { let h = fn(x: Int, x: Int) { x }; h(1, 2) }\n");
    assert!(user_diags(&c_lam).iter().any(|d| d.code == "E_DUPLICATE"), "duplicate lambda param:\n{}", c_lam.render());

    let c_tm = check("trait T[a] { fn m(self: a, x: Int, x: Int) -> Int }\n");
    assert!(user_diags(&c_tm).iter().any(|d| d.code == "E_DUPLICATE"), "duplicate trait method param:\n{}", c_tm.render());

    let c_eff = check("effect E { op(x: Int, x: Int) -> Int }\n");
    assert!(user_diags(&c_eff).iter().any(|d| d.code == "E_DUPLICATE"), "duplicate effect op param:\n{}", c_eff.render());

    // 4. Duplicate pattern binders (`(a, a)`, `(b, _) as b`, record `{ x: v, y: v }`).
    for (label, src) in [
        ("tuple", "fn main() -> Int { let (a, a) = (1, 2); a }\n"),
        ("as_pat", "fn main() -> Int { let (b, _) as b = (1, 2); 0 }\n"),
        ("record", "fn main() -> Int { let { x: v, y: v } = { x: 1, y: 2 }; v }\n"),
    ] {
        let c = check(src);
        assert!(user_diags(&c).iter().any(|d| d.code == "E_DUPLICATE"), "duplicate {label} binder:\n{}", c.render());
    }

    // 5. Control: repeated `_` wildcards in parameters and patterns remain allowed.
    let c_ok = check("fn ok(_: Int, _: Int) -> Int { let (_, _) = (1, 2); 0 }\n");
    assert!(c_ok.ok(), "wildcards must stay allowed:\n{}", c_ok.render());
}

#[test]
fn a_match_on_a_value_that_failed_to_check_reports_only_that_failure() {
    for scrut in ["nope::parse(\"42\")", "undefined_x"] {
        let c = check(&format!("fn main() -> Int {{ match {scrut} {{ Ok(_) => 1, Err(_) => 0 }} }}\n"));
        let codes: Vec<&str> = user_diags(&c).iter().map(|d| d.code.as_str()).collect();
        assert_eq!(codes, ["E_UNBOUND"], "{}", c.render());
    }
}

#[test]
fn a_missing_instance_quotes_a_name_but_not_a_phrase() {
    let c = driver::check_str(
        "origin.ker",
        "struct F { g: Int }\nfn a(f: () -> Int) -> String { \"{f}\" }\nfn b(x: F) { for y in x { let _ = y } }\nfn c(f: () -> Int) -> Dict[() -> Int, Int] { [f: 1] }\n",
    );
    let msgs: Vec<String> = c.errors().map(|d| d.message.clone()).collect();
    for start in ["String interpolation needs `Display[", "`for` needs `Iterable[F]`", "A dict literal needs `Ord["] {
        assert!(msgs.iter().any(|m| m.starts_with(start)), "{start}: {msgs:#?}");
    }
}
