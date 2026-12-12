//! Check-only regressions for pipe arguments, dictionary facts and trait defaults.
//! In particular, never execute the non-decreasing recursive examples.

use ker::contracts::ContractStatus;
use ker::driver::{self, Checked};

fn checks(src: &str) -> Checked {
    let c = driver::check_str("audit.ker", src);
    assert!(c.ok(), "{src}\n{}", c.render());
    c
}

fn rejects(src: &str, code: &str) {
    let c = driver::check_str("audit.ker", src);
    assert!(c.errors().any(|d| d.code == code), "expected {code} for {src}\n{}", c.render());
}

#[test]
fn recursive_pipes_use_the_actual_parameter_position() {
    let bad = "type Nat = Z | S(Nat)
total fn f(n: Nat, acc: Nat) -> Int {
    match n { Z => 0, S(p) => p |> f(n, _), }
}";
    rejects(bad, "E_NOT_TOTAL");
    checks(&bad.replace("p |> f(n, _)", "n |> f(p, _)"));
    checks(&bad.replace("p |> f(n, _)", "p |> f(_, n)"));
    checks(&bad.replace("p |> f(n, _)", "p |> f(n)"));
}

#[test]
fn piped_membership_proves_only_the_guarded_index() {
    let src = "total fn pick(xs: Array[Int], i: Int) -> Int {
    if i |> array::has(xs, _) { xs[i] } else { 0 }
}";
    checks(src);
    checks(&src.replace("array::has(xs, _)", "xs.has(_)"));
    rejects(&src.replace("xs[i]", "xs[i + 1]"), "E_TOTAL_OBLIGATION");
}

#[test]
fn self_insert_forgets_only_stale_keys() {
    let src = "fn bad() -> Bool ensures result {
    var d: Dict[Int, Int] = [:]
    d = d.insert(1, { d = [2: 0]; 7 })
    d.contains(2)
}";
    let status = |s: &str| checks(s).contracts.iter().find(|r| r.fn_name == "bad").unwrap().status;
    assert_eq!(status(src), ContractStatus::RuntimeCheck);
    assert_eq!(status(&src.replace("d.insert(1", "dict::insert(d, 1")), ContractStatus::RuntimeCheck);
    assert_eq!(status(&src.replace("contains(2)", "contains(1)")), ContractStatus::Proved);
    let stable = src.replace("[:]", "[2: 0]").replace("{ d = [2: 0]; 7 }", "7");
    assert_eq!(status(&stable), ContractStatus::Proved);
    let unrelated = stable.replace("var d:", "var x = 0; var d:").replace("insert(1, 7)", "insert(1, { x = 1; x })");
    assert_eq!(status(&unrelated), ContractStatus::Proved);
    // An indexed write reads its receiver after the RHS.
    assert_eq!(status(&src.replace("d = d.insert(1, ", "d[1] = ").replace("7 })", "7 }")), ContractStatus::Proved);
}

#[test]
fn default_methods_check_domains_once_with_generic_parameters() {
    let src = "trait T[a] { total fn bad(x: a, xs: Array[Int]) -> Int { xs[0] } }
impl T[Int] {}";
    rejects(src, "E_TOTAL_OBLIGATION");
    checks(&src.replace("total fn", "fn"));
    checks(&src.replace("xs[0]", "if len(xs) > 0 { xs[0] } else { 0 }"));
    checks("trait T[a] { total fn pick(x: a, xs: Array[a]) -> a {
        if len(xs) > 0 { xs[0] } else { x }
    } }
    impl T[Int] {}
    impl T[Bool] {}");
    rejects(&src.replace("xs[0]", "int::quot(1, len(xs))"), "E_TOTAL_OBLIGATION");
    rejects(&src.replace("xs[0]", "fn inner() -> Int { xs[0] }; inner()"), "E_TOTAL_OBLIGATION");
}

#[test]
fn default_methods_must_terminate() {
    let src = "trait T[a] { total fn bad(x: a) -> Int { bad(x) } }
impl T[Int] {}";
    for body in ["bad(x)", "x.bad()", "while true {} 0"] {
        rejects(&src.replace("{ bad(x) }", &format!("{{ {body} }}")), "E_NOT_TOTAL");
    }
    let siblings = "trait T[a] {
        total fn foo(x: a) -> Int { bar(x) }
        total fn bar(x: a) -> Int { 3 }
    }
    impl T[Int] {}";
    checks(siblings);
    rejects(&siblings.replace("{ 3 }", "{ foo(x) }"), "E_NOT_TOTAL");
    checks("type Nat = Z | S(Nat)
    trait T[a] { total fn walk(x: a, n: Nat) -> Int {
        match n { Z => 0, S(p) => walk(x, p), }
    } }
    impl T[Int] {}");
}
