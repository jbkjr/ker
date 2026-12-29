//! A type's `invariant`: where it is checked, what its clauses may do, what
//! the prover makes of them, and what `ker test` generates for the type.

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
