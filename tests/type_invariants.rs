//! A type's `invariant`: where it is checked, what its clauses may do, what
//! the prover makes of them, and what `ker test` generates for the type.

use ker::diag::Diagnostic;
use ker::driver::{self, Checked};
use ker::resolve::CallableId;
use ker::tools;

fn check(src: &str) -> Checked {
    driver::check_str("test.ker", src)
}

fn ok(src: &str) -> Checked {
    let c = check(src);
    assert!(c.ok(), "expected no errors for:\n{src}\n{}", c.render());
    c
}

/// The one error of `src`, which has the code `code`.
fn rejects(src: &str, code: &str) -> Diagnostic {
    let c = check(src);
    let errors: Vec<&Diagnostic> = c.errors().collect();
    assert!(errors.len() == 1 && errors[0].code == code, "expected {code} alone for:\n{src}\n{}", c.render());
    errors[0].clone()
}

/// The text `d` points at.
fn at<'a>(src: &'a str, d: &Diagnostic) -> &'a str {
    &src[d.span.start..d.span.end]
}

/// `ker audit`'s entry for `name`.
fn audited(c: &Checked, name: &str) -> tools::AuditEntry {
    tools::audit(c).entries.into_iter().find(|e| e.name == name).unwrap_or_else(|| panic!("no audit entry for `{name}`"))
}

/// The types whose invariants the function `name` runs itself, sorted.
fn invariants_run_by(c: &Checked, name: &str) -> Vec<String> {
    let r = &c.resolved;
    let f = r.defs.iter().find(|d| d.name == name && d.module == r.entry_module()).unwrap_or_else(|| panic!("no `{name}`")).id;
    let types = |d| r.types.iter().find(|t| t.def == Some(d)).map(|t| t.name.clone());
    let mut out: Vec<String> = r.callables.calls(CallableId::Def(f)).iter().filter_map(|(x, _)| if let CallableId::Def(d) = x { types(*d) } else { None }).collect();
    out.sort();
    out
}

// ---------------------------------------------------------------------------
// What makes a value of a type

const NESTED: &str = "\
struct Pos { n: Int }
  invariant n > 0
struct Pair { p: Pos, m: Int }
  invariant m >= 0
struct Plain { n: Int, q: Pair }
";

#[test]
fn assigning_a_field_runs_the_invariant_of_each_type_around_it() {
    let c = ok(&format!(
        "{NESTED}\
fn inner(q0: Pair, v: Int) -> Pair {{ var q = q0; q.p.n = v; q }}
fn outer(q0: Pair, v: Pos) -> Pair {{ var q = q0; q.p = v; q }}
fn from_plain(a0: Plain, v: Int) -> Plain {{ var a = a0; a.q.m = v; a }}
fn in_array(xs0: Array[Pos], v: Int) -> Array[Pos] {{ var xs = xs0; xs[0].n = v; xs }}
fn in_lambda(p: Pos) -> (Int) -> Pos {{ fn(v: Int) {{ var q = p; q.n = v; q }} }}
fn no_invariant(a0: Plain, v: Int) -> Plain {{ var a = a0; a.n = v; a }}
fn whole(p: Pos, v: Pos) -> Pos {{ var q = p; q = v; q }}
"
    ));
    assert_eq!(invariants_run_by(&c, "inner"), ["Pair", "Pos"]);
    assert_eq!(invariants_run_by(&c, "outer"), ["Pair"]);
    assert_eq!(invariants_run_by(&c, "from_plain"), ["Pair"]);
    assert_eq!(invariants_run_by(&c, "in_array"), ["Pos"]);
    assert_eq!(invariants_run_by(&c, "in_lambda"), ["Pos"]);
    assert!(invariants_run_by(&c, "no_invariant").is_empty());
    assert!(invariants_run_by(&c, "whole").is_empty());
}

#[test]
fn a_local_fn_runs_the_invariants_of_its_own_assignments() {
    let c = ok(&format!("{NESTED}fn f(p: Pos) -> Pos {{\n  fn set(v: Int) -> Pos {{ var q = p; q.n = v; q }}\n  set(3)\n}}\n"));
    assert!(invariants_run_by(&c, "f").is_empty());
    let r = &c.resolved;
    let local = *r.local_fns.keys().find(|b| r.local_fn(**b).is_some_and(|f| f.name == "set")).expect("the local `fn`");
    let pos = r.types.iter().find(|t| t.name == "Pos").and_then(|t| t.def).unwrap();
    assert!(r.callables.calls(CallableId::Local(local)).iter().any(|(x, _)| *x == CallableId::Def(pos)));
}

#[test]
fn audit_says_an_assignment_that_runs_an_invariant_may_trap() {
    let c = ok(&format!(
        "{NESTED}\
fn set_pos(p: Pos, v: Int) -> Pos {{ var q = p; q.n = v; q }}
fn set_inner(q0: Pair, v: Int) -> Pair {{ var q = q0; q.p.n = v; q }}
fn set_plain(a0: Plain, v: Int) -> Plain {{ var a = a0; a.n = v; a }}
"
    ));
    assert!(audited(&c, "set_pos").may_trap);
    assert!(audited(&c, "set_inner").may_trap);
    assert!(!audited(&c, "set_plain").may_trap);
}

// ---------------------------------------------------------------------------
// An invariant makes no value of its own type

#[test]
fn an_invariant_may_not_make_a_value_of_its_own_type() {
    // (program, what the error points at, what the message says)
    for (src, points_at, says) in [
        ("struct P { n: Int }\n  invariant P { n: 1 }.n <= n\n", "P { n: 1 }", "makes a value of `P`"),
        ("struct P { n: Int }\n  spec invariant P { n: 1 }.n <= n\n", "P { n: 1 }", "makes a value of `P`"),
        ("type P = Mk { n: Int }\n  spec invariant len(map([n], Mk)) == 1\n", "Mk", "makes a value of `P`"),
        ("struct P { n: Int }\n  invariant n > 0\n  invariant same(n)\ntotal fn same(n: Int) -> Bool { P { n }.n == n }\n", "same", "calls `same`, which makes a value of `P`"),
        (
            "struct P { n: Int, kids: Array[P] }\n  invariant first(kids)\ntotal fn first(ps: Array[P]) -> Bool { if len(ps) > 0 { var p = ps[0]; p.n = 1; p.n > 0 } else { true } }\n",
            "first",
            "calls `first`, which makes a value of `P`",
        ),
        (
            "struct P { n: Int }\n  invariant far(n)\ntotal fn far(n: Int) -> Bool { near(n) == n }\ntotal fn near(n: Int) -> Int { P { n }.n }\n",
            "far",
            "calls `far`, which leads to making a value of `P`",
        ),
    ] {
        let d = rejects(src, "E_IMPURE_CONTRACT");
        assert_eq!(at(src, &d), points_at, "{src}");
        assert!(d.message.contains(says), "{src}\n{}", d.message);
    }
}

#[test]
fn two_types_may_not_make_each_other_in_their_invariants() {
    let src = "struct P { n: Int }\n  invariant Q { n }.n == n\nstruct Q { n: Int }\n  invariant P { n }.n == n\n";
    let c = check(src);
    let errors: Vec<&Diagnostic> = c.errors().collect();
    assert!(errors.len() == 2 && errors.iter().all(|d| d.code == "E_IMPURE_CONTRACT"), "{}", c.render());
    assert!(errors[0].message.contains("makes a value of `Q`, whose invariant makes a value of `P`"), "{}", errors[0].message);
}

#[test]
fn an_invariant_may_not_read_a_constant_that_makes_its_type() {
    let c = check("struct P { n: Int }\n  invariant n <= top.n\nlet top: P = P { n: 10 }\n");
    let mut codes: Vec<&str> = c.errors().map(|d| d.code.as_str()).collect();
    codes.sort();
    assert_eq!(codes, ["E_CYCLIC_CONSTANT", "E_IMPURE_CONTRACT"], "{}", c.render());
    assert!(c.errors().any(|d| d.message.contains("reads `top`, which makes a value of `P`")), "{}", c.render());
}

#[test]
fn an_invariant_answers_for_the_impls_its_calls_select() {
    let bounds = "trait Mk[a] { total fn ok(self: a) -> Bool }\ntotal fn good(x: a) -> Bool where Mk[a] { ok(x) }\nimpl Mk[Int] { total fn ok(self) { P { n: 1 }.n == self } }\nimpl Mk[Bool] { total fn ok(self) { self } }\n";
    let d = rejects(&format!("{bounds}struct P {{ n: Int }}\n  invariant good(n)\n"), "E_IMPURE_CONTRACT");
    assert!(d.message.contains("which makes a value of `P`"), "{}", d.message);
    // The impl it selects here makes no `P`.
    ok(&format!("{bounds}struct P {{ n: Int }}\n  invariant good(true) and n > 0\n"));
    let shown = "struct Q { k: Int }\nimpl Show[Q] { fn show(self) -> String { \"{P { n: 1, q: self }.n}\" } }\n";
    rejects(&format!("{shown}struct P {{ n: Int, q: Q }}\n  spec invariant show(q) != \"\"\n"), "E_IMPURE_CONTRACT");
}

#[test]
fn an_invariant_may_read_its_own_type_and_make_values_of_others() {
    ok("struct P { n: Int, next: Option[P] }\n  invariant match next { Some(P { n: m, .. }) => m < n, None => true }\n");
    ok("struct P { n: Int }\n  invariant Q { k: n }.k > 0\nstruct Q { k: Int }\n  invariant k > 0\n");
    // Assigning a whole variable makes nothing.
    ok("struct P { n: Int, kids: Array[P] }\n  spec invariant swap(kids)\ntotal fn swap(ps: Array[P]) -> Bool { if len(ps) > 0 { var p = ps[0]; p = ps[0]; p.n > 0 } else { true } }\n");
}

// ---------------------------------------------------------------------------
// The cost rule of contracts

#[test]
fn an_invariant_obeys_the_cost_rule_of_contracts() {
    let helpers = "\
fn all_pos(xs: Array[Int]) -> Bool { var ok = true; for x in xs { if x <= 0 { ok = false } }; ok }
fn quick(xs: Array[Int]) -> Bool { all_pos(xs) }
total fn small(xs: Array[Int]) -> Bool { len(xs) < 9 }
";
    // (clause, what the error points at, what the message says)
    for (clause, points_at, says) in [
        ("all_pos(xs)", "all_pos(xs)", "calls `all_pos`"),
        ("quick(xs)", "quick(xs)", "calls `quick`"),
        ("{ for x in xs { let _ = x }; true }", "for x in xs { let _ = x }", "contains a `for` loop"),
        ("xs == ys", "xs == ys", "structural comparison"),
        ("len(xs ++ ys) < 9", "xs ++ ys", "uses `++`"),
        ("{ let f = fn(x: Int) { x }; len(xs) < 9 }", "fn(x: Int) { x }", "makes a lambda"),
        ("{ fn f(x: Int) -> Int { x }; len(xs) < 9 }", "{ fn f(x: Int) -> Int { x }; len(xs) < 9 }", "declares a local `fn`"),
    ] {
        let src = format!("{helpers}struct S {{ xs: Array[Int], ys: Array[Int] }}\n  invariant {clause}\n");
        let d = rejects(&src, "E_INVARIANT_NOT_O1");
        assert_eq!(at(&src, &d), points_at, "{src}");
        assert!(d.message.contains(says) && d.message.contains("`invariant` on `S`"), "{src}\n{}", d.message);
        assert!(d.hint.as_deref().is_some_and(|h| h.contains("`spec invariant`")), "{src}");
        ok(&src.replace("  invariant", "  spec invariant"));
    }
    ok(&format!("{helpers}struct S {{ xs: Array[Int], ys: Array[Int] }}\n  invariant small(xs) and len(xs) == len(ys)\n"));
    // A helper may read other values of the type.
    ok("struct P { n: Int, kids: Array[P] }\n  invariant first(kids)\ntotal fn first(ps: Array[P]) -> Bool { if len(ps) > 0 { ps[0].n > 0 } else { true } }\n");
}
