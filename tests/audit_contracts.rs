//! Regressions for pipe arguments, dictionary facts and trait defaults.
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
fn piped_methods_evaluate_input_then_receiver_then_arguments_once() {
    let c = checks(r#"
total fn pick(xs: Array[Int], i: Int) -> Int {
    if i |> xs.has(_) { i |> xs.index(_) } else { 0 }
}
struct Boxed { f: (Int) -> Int }
trait Digits[a] { fn digits(x: a, y: Int, z: Int, w: Int) -> Int }
impl Digits[Int] { fn digits(x, y, z, w) { 1000 * x + 100 * y + 10 * z + w } }
fn mark(n: Int) -> Int ! Console { println(show(n)); n }
fn main() ! Console {
    let xs = [7]
    println(show(pick(xs, 0)))
    println(show(pick(xs, 1)))
    println(show(3 |> xs.push(_)))
    println(show(mark(1) |> mark(2).digits(mark(3), _, mark(4))))
    println(show(mark(5) |> mark(6).digits(7, 8)))
    let boxed = Boxed { f: fn(x: Int) { x + 1 } }
    println(show(4 |> (boxed.f)(_)))
}
"#);
    for verify in [false, true] {
        let p = ker::lower::lower_program_with(&c, false, verify).unwrap();
        let mut host = ker::eval::CaptureHost::default();
        ker::eval::run_main_with(&p, &mut host).unwrap();
        assert_eq!(host.stdout, "7\n0\n[7, 3]\n1\n2\n3\n4\n2314\n5\n6\n6578\n5\n");
    }
}

#[test]
fn computed_pipes_evaluate_input_then_callee_then_other_arguments_once() {
    for (src, want) in [
        (r#"fn mark(n: Int) -> Int ! Console { println(show(n)); n }
fn digits(x: Int, y: Int, z: Int) -> Int { 100 * x + 10 * y + z }
fn main() ! Console {
    println(show(mark(1) |> { println("callee"); digits }(mark(3), mark(4))))
    println(show(mark(5) |> { println("callee"); digits }(mark(7), _, mark(8))))
    println(show({ println("ordinary"); digits }(mark(1), mark(2), mark(3))))
}"#, "1\ncallee\n3\n4\n134\n5\ncallee\n7\n8\n758\nordinary\n1\n2\n3\n123\n"),
        (r#"fn add(x: Int, y: Int) -> Int = x + y
fn sub(x: Int, y: Int) -> Int = x - y
fn main() ! Console {
    var f = sub
    println(show({ f = add; 7 } |> f({ f = sub; 2 })))
    println(show({ f = add; 7 } |> f({ f = sub; 2 }, _)))
}"#, "9\n9\n"),
    ] {
        let c = checks(src);
        for verify in [false, true] {
            let p = ker::lower::lower_program_with(&c, false, verify).unwrap();
            let mut host = ker::eval::CaptureHost::default();
            ker::eval::run_main_with(&p, &mut host).unwrap();
            assert_eq!(host.stdout, want);
        }
    }
}

#[test]
fn computed_pipe_proofs_observe_callee_mutations_after_the_input() {
    let src = "fn sum2(a: Int, b: Int) -> Int = a + b
fn order() -> Int ensures result == 2 {
    var x = 0
    let _ = { x = 1; 0 } |> { x = 2; sum2 }(x)
    x
}";
    for call in [src.to_string(), src.replace("sum2 }(x)", "sum2 }(x, _)")] {
        let c = checks(&call);
        assert!(c.contracts.iter().any(|r| r.fn_name == "order" && r.status == ContractStatus::Proved));
        rejects(&call.replace("result == 2", "result == 1"), "E_CONTRACT_FAILS");
    }
}

#[test]
fn implicit_method_pipe_also_proves_input_before_receiver() {
    let src = "fn order() -> Int ensures result == 2 {
    var x = 0
    let _ = { x = 1; 0 } |> { x = 2; [7] }.has()
    x
}";
    checks(src);
    rejects(&src.replace("result == 2", "result == 1"), "E_CONTRACT_FAILS");
}

#[test]
fn verify_proved_guards_piped_method_arguments() {
    let mut c = checks("fn at(xs: Array[Int], i: Int) -> Int { i |> xs.index(_) }
fn main() ! Console { println(show(at([7], 1))) }");
    // A false proof must trigger the proved guard before the ordinary bounds trap.
    for site in &mut c.obligations.sites {
        site.proved = true;
    }
    let p = ker::lower::lower_program_with(&c, false, true).unwrap();
    let err = ker::eval::run_main_with(&p, &mut ker::eval::CaptureHost::default()).expect_err("out of bounds");
    assert_eq!(err.code, "E_PROVER_SOUNDNESS_BUG", "{err}");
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
