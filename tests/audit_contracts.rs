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

/// As `ker check` reports it: what an `@exact` or `@kernel` function runs
/// beyond its own code is checked on the lowered program.
fn rejects_lowered(src: &str, code: &str) {
    let mut c = driver::check_str("audit.ker", src);
    driver::check_backend(&mut c);
    assert!(c.errors().any(|d| d.code == code), "expected {code} for {src}\n{}", c.render());
}

fn rejects_with_hint(src: &str, hint: &str) {
    let c = driver::check_str("audit.ker", src);
    assert!(c.errors().any(|d| d.hint.as_deref().is_some_and(|h| h.contains(hint))), "expected a hint with {hint} for {src}\n{}", c.render());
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

#[test]
fn with_and_handle_do_not_leak_continuation_assumptions() {
    let run_trap = |src: &str, want_code: &str| {
        let c = checks(src);
        for verify in [false, true] {
            let p = ker::lower::lower_program_with(&c, false, verify).unwrap();
            let err = ker::eval::run_main_with(&p, &mut ker::eval::CaptureHost::default())
                .expect_err(&format!("expected trap (verify={verify}) for:\n{src}"));
            assert_eq!(err.code, want_code, "verify={verify} err={err}\n{src}");
            assert_ne!(err.code, "E_PROVER_SOUNDNESS_BUG", "verify={verify} err={err}\n{src}");
        }
    };

    // A post-`with` assert must not leak out when `with` runs the rest zero times.
    let src = r#"
fn ignore(k: () -> Int ! e) -> Int ! e { 0 }
fn boom(y: Int) -> Int
  ensures result == 2
{
  var x = y
  let _ = {
    x = y
    with ignore()
    assert x == 2
    0
  }
  x
}
fn main() ! Console { println(show(boom(0))) }
"#;
    let c = checks(src);
    assert_eq!(
        c.contracts.iter().find(|r| r.fn_name == "boom").unwrap().status,
        ContractStatus::RuntimeCheck
    );
    run_trap(src, "E_CONTRACT_ENSURES");

    // Without pre-`with` assignment: `x` is still in `outer_mut` via `captured_vars`.
    run_trap(&src.replace("    x = y\n", ""), "E_CONTRACT_ENSURES");

    // Early return after `with` must not leak the negated condition out of the block.
    run_trap(&src.replace("assert x == 2", "if x != 2 { return 2 }"), "E_CONTRACT_ENSURES");

    // Nested `with` must not leak assumptions from the inner continuation.
    run_trap(&src.replace("with ignore()", "with ignore()\n    with ignore()"), "E_CONTRACT_ENSURES");

    // `with` inside one branch of `if` must not leak into the join.
    run_trap(
        r#"
fn ignore(k: () -> Int ! e) -> Int ! e { 0 }
fn boom(cond: Bool, y: Int) -> Int
  ensures result == 2
{
  var x = y
  let _ = if cond {
    with ignore()
    assert x == 2
    0
  } else {
    x = 2
    0
  }
  x
}
fn main() ! Console { println(show(boom(true, 0))) }
"#,
        "E_CONTRACT_ENSURES",
    );

    // Bare `with trap_with` (no parens) in a contract must not be treated as trap-free.
    run_trap(
        r#"
fn trap_with(k: () -> Int) -> Int {
  let xs = [1]
  xs[99]
}
fn caller() -> Int
  requires { let _ = { with trap_with; 0 }; true }
{
  42
}
fn main() ! Console { println(show(caller())) }
"#,
        "E_TRAP_BOUNDS",
    );

    // `total fn`: post-`with` guard must not prove divisor after the block.
    rejects(
        r#"
fn ignore(k: () -> Int ! e) -> Int ! e { 0 }
total fn boom(y: Int) -> Int {
  var x = y
  let _ = {
    x = y
    with ignore()
    if x == 0 { return 0 }
    0
  }
  10 % x
}
"#,
        "E_TOTAL_OBLIGATION",
    );

    // `with` running a continuation multiple times must not trust pre-`with` var values mutated inside.
    rejects(
        r#"
fn twice(k: () -> Int ! e) -> Int ! e {
  let _ = k()
  k()
}
total fn boom(xs: Array[Int]) -> Int
  requires len(xs) > 0
{
  var i = 0
  with twice()
  let v = xs[i]
  i = 99
  v
}
"#,
        "E_TOTAL_OBLIGATION",
    );

    // Sibling: `handle` body assignments after an effect op must not leak into handler clauses or `finally`.
    rejects(
        r#"
effect Abort { ctl abort() -> Int }
total fn boom_clause(xs: Array[Int], y: Int) -> Int
  requires len(xs) > 0
{
  var x = y
  handle {
    let _ = abort()
    x = 0
    0
  } {
    abort() => xs[x]
  }
}
"#,
        "E_TOTAL_OBLIGATION",
    );
    rejects(
        r#"
effect Abort { ctl abort() -> Int }
total fn boom_finally(xs: Array[Int], y: Int) -> Int
  requires len(xs) > 0
{
  var x = y
  handle {
    let _ = abort()
    x = 0
    0
  } {
    abort() => 0,
    finally => { let _ = xs[x]; () }
  }
}
"#,
        "E_TOTAL_OBLIGATION",
    );

    // Valid: `with x <- tensor::sized(xs)` keeps `tensor::len(x) == len(xs)` inside its continuation.
    checks(
        r#"
total fn win(xs: Array[Float]) -> Float
  requires len(xs) >= 2
{
  with x <- tensor::sized(xs)
  with w <- tensor::window(x, 0, 2)
  sum(for i => w[i])
}
"#,
    );
}

#[test]
fn untrusted_ord_impls_do_not_prove_dict_or_sorted_dict_membership() {
    let bad_hdr = r#"
struct Bad { x: Int }
impl Eq[Bad] { total fn eq(a: Bad, b: Bad) -> Bool = false }
impl Ord[Bad] { total fn cmp(a: Bad, b: Bad) -> Ordering = Less }
"#;

    // `sorted_dict::insert` with a hand-written `Ord`.
    rejects(
        &format!(
            "{bad_hdr}
total fn lookup(k: Bad) -> Int {{
  let d = sorted_dict::insert(sorted_dict::empty(), k, 42)
  d[k]
}}"
        ),
        "E_TOTAL_OBLIGATION",
    );

    // `dict::insert`, dot `insert`, self-reassignment, `d[k] = v`, dict literals, inline literal.
    for body in [
        "let d = dict::insert(dict::empty(), k, 42)\n  d[k]",
        "let d0: Dict[Bad, Int] = [:]\n  let d = d0.insert(k, 42)\n  d[k]",
        "var d: Dict[Bad, Int] = [:]\n  d = d.insert(k, 42)\n  d[k]",
        "var d: SortedDict[Bad, Int] = sorted_dict::empty()\n  d = d.insert(k, 42)\n  d[k]",
        "var d: Dict[Bad, Int] = [:]\n  d[k] = 42\n  d[k]",
        "var d: SortedDict[Bad, Int] = sorted_dict::empty()\n  d[k] = 42\n  d[k]",
        "let d: Dict[Bad, Int] = [k: 42]\n  d[k]",
        "let d: SortedDict[Bad, Int] = [k: 42]\n  d[k]",
        "[k: 42][k]",
    ] {
        rejects(&format!("{bad_hdr}\ntotal fn lookup(k: Bad) -> Int {{\n  {body}\n}}"), "E_TOTAL_OBLIGATION");
    }

    // Plain `fn` with `ensures`: `d.contains(k)` must not be statically proved true.
    let ens_src = format!(
        "{bad_hdr}
fn check_has(k: Bad) -> Bool
  ensures result
{{
  let d = sorted_dict::insert(sorted_dict::empty(), k, 42)
  d.contains(k)
}}
fn main() ! Console {{ println(show(check_has(Bad {{ x: 1 }}))) }}"
    );
    let c = checks(&ens_src);
    assert_eq!(
        c.contracts.iter().find(|r| r.fn_name == "check_has").unwrap().status,
        ContractStatus::RuntimeCheck
    );
    for verify in [false, true] {
        let p = ker::lower::lower_program_with(&c, false, verify).unwrap();
        let err = ker::eval::run_main_with(&p, &mut ker::eval::CaptureHost::default()).expect_err("must trap");
        assert_eq!(err.code, "E_CONTRACT_ENSURES", "verify={verify} err={err}");
    }

    // Reflexive but asymmetric `Ord`: inserting another key can break binary search for an existing key.
    let asym_hdr = r#"
struct Asym { x: Int }
impl Eq[Asym] { total fn eq(a: Asym, b: Asym) -> Bool = a.x == b.x }
impl Ord[Asym] {
  total fn cmp(a: Asym, b: Asym) -> Ordering {
    if a.x == b.x { Equal } else { Less }
  }
}
"#;
    for body in [
        "let d = sorted_dict::insert(d0, k2, 99)\n  d[k1]",
        "var d = d0\n  d = d.insert(k2, 99)\n  d[k1]",
        "var d = d0\n  d[k2] = 99\n  d[k1]",
        "var d = d0\n  for _ in range(0, 1) { d[k2] = 99 }\n  d[k1]",
    ] {
        rejects(
            &format!(
                "{asym_hdr}
total fn lose_key(d0: SortedDict[Asym, Int], k1: Asym, k2: Asym) -> Int
  requires d0.contains(k1)
{{
  {body}
}}"
            ),
            "E_TOTAL_OBLIGATION",
        );
    }

    // Siblings: derived wrapper around `Bad`, tuple `(Bad, Int)`, generic key `k where Ord[k]`,
    // and `FromInt` dict literal passed directly to a callee requiring `d.contains(1)`.
    rejects(
        &format!(
            "{bad_hdr}
struct Wrap {{ b: Bad }} derive(Eq, Ord)
total fn wrap_lookup(w: Wrap) -> Int {{
  let d = sorted_dict::insert(sorted_dict::empty(), w, 1)
  d[w]
}}"
        ),
        "E_TOTAL_OBLIGATION",
    );
    rejects(
        &format!(
            "{bad_hdr}
total fn tuple_lookup(k: Bad) -> Int {{
  let p = (k, 0)
  let d = dict::insert(dict::empty(), p, 1)
  d[p]
}}"
        ),
        "E_TOTAL_OBLIGATION",
    );
    rejects(
        r#"
total fn generic_lookup(k: k) -> Int where Ord[k] {
  let d = sorted_dict::insert(sorted_dict::empty(), k, 1)
  d[k]
}
"#,
        "E_TOTAL_OBLIGATION",
    );
    rejects(
        &format!(
            "{bad_hdr}
impl FromInt[Bad] {{ total fn from_int(n: Int) -> Bad = Bad {{ x: n }} }}
total fn need_one(d: Dict[Bad, Int]) -> Int
  requires d.contains(1)
{{
  d[1]
}}
total fn call_lit() -> Int {{
  need_one([1: 42])
}}"
        ),
        "E_TOTAL_OBLIGATION",
    );

    // Valid: built-in/derived keys still prove insert, upsert, literal, and loop preservation;
    // explicit `d.contains(k)` guards still prove `d[k]` even for hand-written or generic `Ord`.
    checks(&format!(
        "{bad_hdr}
struct Good {{ x: Int }} derive(Eq, Ord)
total fn good_dict(k: Good, k2: Good) -> Int {{
  var d = sorted_dict::insert(sorted_dict::empty(), k, 10)
  for _ in range(0, 2) {{ d[k2] = 20 }}
  d[k] + [k: 5][k]
}}
total fn guarded_bad(d: SortedDict[Bad, Int], k: Bad) -> Int {{
  if d.contains(k) {{ d[k] }} else {{ 0 }}
}}
total fn guarded_generic(d: SortedDict[k, Int], key: k) -> Int where Ord[k] {{
  if d.contains(key) {{ d[key] }} else {{ 0 }}
}}"
    ));
}

#[test]
fn decreases_measure_traps_prevent_contract_erasure() {
    let assert_runtime_and_trap = |src: &str, fn_name: &str, want_code: &str| {
        let c = checks(src);
        let rep = c.contracts.iter().find(|r| r.fn_name == fn_name).unwrap();
        assert_eq!(rep.status, ContractStatus::RuntimeCheck, "expected RuntimeCheck for {fn_name}:\n{src}");
        for verify in [false, true] {
            let p = ker::lower::lower_program_with(&c, false, verify).unwrap();
            let err = ker::eval::run_main_with(&p, &mut ker::eval::CaptureHost::default())
                .expect_err(&format!("expected trap (verify={verify}) for:\n{src}"));
            assert_eq!(err.code, want_code, "verify={verify} err={err}\n{src}");
            assert_ne!(err.code, "E_PROVER_SOUNDNESS_BUG", "verify={verify} err={err}\n{src}");
        }
    };

    // A bounds trap inside the callee's `decreases` measure.
    assert_runtime_and_trap(
        r#"
fn trap_in_dec(x: Int) -> Int
  decreases [1][99]
{ 1 }
fn caller() -> Int
  requires trap_in_dec(0) == 1
{ 42 }
fn main() ! Console { println(show(caller())) }
"#,
        "caller",
        "E_TRAP_BOUNDS",
    );

    // Overflow trap inside callee's `decreases` measure.
    assert_runtime_and_trap(
        r#"
fn ovf_dec(x: Int) -> Int
  decreases x + 1
{ 1 }
fn caller() -> Int
  requires ovf_dec(9223372036854775807) == 1
{ 42 }
fn main() ! Console { println(show(caller())) }
"#,
        "caller",
        "E_TRAP_OVERFLOW",
    );

    // Division-by-zero trap inside callee's `decreases` measure.
    assert_runtime_and_trap(
        r#"
fn div_dec(x: Int) -> Int
  decreases 10 % x
{ 1 }
fn caller() -> Int
  requires div_dec(0) == 1
{ 42 }
fn main() ! Console { println(show(caller())) }
"#,
        "caller",
        "E_TRAP_DIV_ZERO",
    );

    // Transitive call to a function with a trapping `decreases` measure.
    assert_runtime_and_trap(
        r#"
fn trap_in_dec(x: Int) -> Int
  decreases [1][99]
{ 1 }
fn mid(x: Int) -> Int { trap_in_dec(x) }
fn caller() -> Int
  requires mid(0) == 1
{ 42 }
fn main() ! Console { println(show(caller())) }
"#,
        "caller",
        "E_TRAP_BOUNDS",
    );

    // Postcondition (`ensures`) calling a function with a trapping `decreases`.
    assert_runtime_and_trap(
        r#"
fn trap_in_dec(x: Int) -> Int
  decreases [1][99]
{ 1 }
fn caller() -> Int
  ensures trap_in_dec(result) == 1
{ 0 }
fn main() ! Console { println(show(caller())) }
"#,
        "caller",
        "E_TRAP_BOUNDS",
    );

    // Short-circuit `or true` must still retain trap on the LHS.
    assert_runtime_and_trap(
        r#"
fn trap_in_dec(x: Int) -> Int
  decreases [1][99]
{ 1 }
fn caller() -> Int
  requires trap_in_dec(0) == 99 or true
{ 42 }
fn main() ! Console { println(show(caller())) }
"#,
        "caller",
        "E_TRAP_BOUNDS",
    );

    // Nested `decreases` calling another function with a trapping `decreases`.
    assert_runtime_and_trap(
        r#"
fn inner_dec(x: Int) -> Int
  decreases [1][99]
{ 0 }
fn outer_dec(x: Int) -> Int
  decreases inner_dec(x)
{ 1 }
fn caller() -> Int
  requires outer_dec(0) == 1
{ 42 }
fn main() ! Console { println(show(caller())) }
"#,
        "caller",
        "E_TRAP_BOUNDS",
    );

    // Non-trapping `decreases` still runs cleanly in both modes.
    let ok = checks(
        r#"
fn safe_dec(x: Int) -> Int
  decreases x
{ 1 }
fn caller() -> Int
  requires safe_dec(0) == 1
{ 42 }
fn main() ! Console { println(show(caller())) }
"#,
    );
    for verify in [false, true] {
        let p = ker::lower::lower_program_with(&ok, false, verify).unwrap();
        let mut host = ker::eval::CaptureHost::default();
        ker::eval::run_main_with(&p, &mut host).unwrap();
        assert_eq!(host.stdout, "42\n");
    }
}

#[test]
fn total_fn_contract_expressions_and_callee_requires_check_domain_obligations() {
    // An unproved index inside `requires` of a `total fn`, and `CalleeRequires` ignoring `may_trap`.
    let src = r#"
total fn tricky(xs: Array[Int]) -> Int
  requires xs[0] == 1 or true
{ 0 }
total fn caller() -> Int {
  tricky([])
}
"#;
    let c = driver::check_str("audit.ker", src);
    assert!(c.errors().any(|d| d.code == "E_TOTAL_OBLIGATION"), "{}", c.render());
    let callee_req_sites: Vec<_> = c
        .obligations
        .sites
        .iter()
        .filter(|s| s.kind == ker::contracts::DomainKind::CalleeRequires)
        .collect();
    assert!(!callee_req_sites.is_empty());
    assert!(callee_req_sites.iter().all(|s| !s.proved), "CalleeRequires with may_trap must not be proved: {callee_req_sites:?}");

    // Plain `fn` with trapping `requires` called from `total fn` must still reject at `CalleeRequires`.
    let plain_tricky = r#"
fn tricky(xs: Array[Int]) -> Int
  requires xs[0] == 1 or true
{ 0 }
total fn caller() -> Int {
  tricky([])
}
"#;
    let c2 = driver::check_str("audit.ker", plain_tricky);
    assert!(c2.errors().any(|d| d.code == "E_TOTAL_OBLIGATION"), "{}", c2.render());
    assert!(
        c2.obligations
            .sites
            .iter()
            .filter(|s| s.kind == ker::contracts::DomainKind::CalleeRequires)
            .all(|s| !s.proved)
    );

    // Unproved domain obligations in `requires`, `decreases`, `ensures`.
    for bad in [
        "total fn f(xs: Array[Int]) -> Int requires xs[0] == 1 or true { 0 }",
        "total fn f(n: Int) -> Int decreases [1][99] { 0 }",
        "total fn f(n: Int) -> Int decreases 10 % n { 0 }",
        "total fn f() -> Int ensures [1][99] == 0 or true { 0 }",
        "total fn f(xs: Array[Int]) -> Int ensures xs[0] == 0 or true { 0 }",
        // `decreases` written before `requires` runs before `requires` at runtime.
        "total fn f(xs: Array[Int]) -> Int decreases xs[0] requires len(xs) > 0 { 0 }",
        // Local `total fn` contracts must also be checked.
        "total fn outer() -> Int { total fn inner(xs: Array[Int]) -> Int requires xs[0] == 1 or true { 0 }; 0 }",
        "total fn outer() -> Int { total fn inner(n: Int) -> Int decreases [1][99] { 0 }; 0 }",
        "total fn outer() -> Int { total fn inner() -> Int ensures [1][99] == 0 or true { 0 }; 0 }",
        // Impl of a `total fn` trait method must check its own contracts too.
        "trait T[a] { total fn m(self: a, xs: Array[Int]) -> Int }
impl T[Int] { fn m(self, xs) ensures [1][99] == 0 or true { 0 } }",
        // Plain `fn` with trapping `decreases` or `ensures` called from a `total fn`.
        "fn bad_dec() -> Int decreases [1][99] { 0 }
total fn caller() -> Int { bad_dec() }",
        "fn bad_ens() -> Int ensures [1][99] == 0 { 0 }
total fn caller() -> Int { bad_ens() }",
    ] {
        rejects(bad, "E_TOTAL_OBLIGATION");
    }

    // `spec` clauses are run-time checks (erased in `--release`), so they carry no obligations.
    checks(
        r#"
total fn all_le(xs: Array[Int], lo: Int, hi: Int, p: Int) -> Bool
  requires 0 <= lo and lo <= hi and hi <= len(xs)
  decreases hi - lo
{
  if lo >= hi { true } else { xs[lo] <= p and all_le(xs, lo + 1, hi, p) }
}
total fn split(xs: Array[Int], p: Int) -> (Array[Int], Int)
  spec requires xs[0] == 1
  spec ensures all_le(result.0, 0, result.1, p)
{
  (xs, 0)
}
fn main() ! Console { println(show(split([1], 3).1)) }
"#,
    );

    // Valid: guarded contract expressions in `total fn` still check and run under `verify-proved`.
    let valid = checks(
        r#"
total fn ok_short_circuit(xs: Array[Int]) -> Int
  requires len(xs) > 0 and xs[0] > 0
{
  xs[0]
}
total fn ok_chain(xs: Array[Int]) -> Array[Int]
  requires len(xs) > 0
  requires xs[0] >= 0
  decreases xs[0]
  ensures len(result) > 0
  ensures result[0] == xs[0]
{
  xs
}
fn plain_allowed(xs: Array[Int]) -> Int
  requires xs[0] == 1 or true
{ 0 }
fn main() ! Console {
  println(show(ok_short_circuit([5])))
  println(show(ok_chain([7])))
}
"#,
    );
    for verify in [false, true] {
        let p = ker::lower::lower_program_with(&valid, false, verify).unwrap();
        let mut host = ker::eval::CaptureHost::default();
        ker::eval::run_main_with(&p, &mut host).unwrap();
        assert_eq!(host.stdout, "5\n[7]\n");
    }
}

#[test]
fn direct_dot_piped_and_generic_set_at_enforce_bounds_obligations() {
    let custom_hdr = r#"
struct PairBox { a: Int, b: Int }
impl Index[PairBox] {
  type Key = Int
  type Val = Int
  total fn index(self, k) { if k == 0 { self.a } else { self.b } }
  total fn has(self, k) { k == 0 or k == 1 }
}
impl IndexSet[PairBox] {
  total fn set_at(self, k, v) {
    if k == 0 { PairBox { a: v, b: self.b } } else { PairBox { a: self.a, b: v } }
  }
}
"#;

    // Direct, dot, piped, generic, and custom `set_at`.
    for bad in [
        "total fn boom() -> Array[Int] { set_at([1, 2], 99, 0) }".to_string(),
        "total fn boom() -> Array[Int] { [1, 2].set_at(99, 0) }".to_string(),
        "total fn boom() -> Array[Int] { [1, 2] |> set_at(99, 0) }".to_string(),
        "total fn boom() -> Array[Int] { 99 |> set_at([1, 2], _, 0) }".to_string(),
        "total fn boom() -> Array[Int] { 99 |> [1, 2].set_at(_, 0) }".to_string(),
        "total fn boom(xs: Array[Int], i: Int) -> Array[Int] { set_at(xs, i, 0) }".to_string(),
        "total fn boom(c: c, k: c::Key, v: c::Val) -> c where IndexSet[c] { set_at(c, k, v) }".to_string(),
        format!("{custom_hdr}\ntotal fn boom(p: PairBox, k: Int, v: Int) -> PairBox {{ set_at(p, k, v) }}"),
    ] {
        rejects(&bad, "E_TOTAL_OBLIGATION");
    }

    // Valid: guarded `set_at`, Dict/SortedDict total upsert, guarded generic/custom `IndexSet`, and plain `fn`.
    let valid = checks(&format!(
        "{custom_hdr}
total fn ok_arr(xs: Array[Int], i: Int, v: Int) -> Array[Int]
  requires 0 <= i and i < len(xs)
{{
  let _ = set_at(xs, i, v)
  let _ = xs.set_at(i, v + 1)
  i |> xs.set_at(_, v + 2)
}}
total fn ok_dict(d: Dict[String, Int], sd: SortedDict[String, Int]) -> (Dict[String, Int], SortedDict[String, Int]) {{
  (set_at(d, \"a\", 1), set_at(sd, \"b\", 2))
}}
total fn ok_gen(c: c, k: c::Key, v: c::Val) -> c where IndexSet[c]
  requires c.has(k)
{{
  set_at(c, k, v)
}}
total fn ok_custom(p: PairBox, k: Int, v: Int) -> PairBox
  requires p.has(k)
{{
  set_at(p, k, v)
}}
fn plain_set_at(xs: Array[Int], i: Int, v: Int) -> Array[Int] {{
  set_at(xs, i, v)
}}
fn main() ! Console {{
  println(show(ok_arr([10, 20], 1, 5)))
  let (d, sd) = ok_dict([:], sorted_dict::empty())
  println(show(d.get_or(\"a\", 0) + sd.get_or(\"b\", 0)))
  let p = ok_custom(PairBox {{ a: 1, b: 2 }}, 0, 9)
  let p2 = ok_gen(p, 1, 8)
  println(show(p2.a + p2.b))
}}"
    ));
    for verify in [false, true] {
        let p = ker::lower::lower_program_with(&valid, false, verify).unwrap();
        let mut host = ker::eval::CaptureHost::default();
        ker::eval::run_main_with(&p, &mut host).unwrap();
        assert_eq!(host.stdout, "[10, 7]\n3\n17\n");
    }

    // Forged proof on `set_at` must trigger E_PROVER_SOUNDNESS_BUG under verify-proved.
    let mut c = checks("fn put(xs: Array[Int], i: Int, v: Int) -> Array[Int] { set_at(xs, i, v) }
fn main() ! Console { println(show(put([7], 1, 0))) }");
    assert!(!c.obligations.sites.is_empty(), "set_at must record an ArrayIndex site");
    for site in &mut c.obligations.sites {
        site.proved = true;
    }
    let p = ker::lower::lower_program_with(&c, false, true).unwrap();
    let err = ker::eval::run_main_with(&p, &mut ker::eval::CaptureHost::default()).expect_err("out of bounds");
    assert_eq!(err.code, "E_PROVER_SOUNDNESS_BUG", "{err}");
}

#[test]
fn top_level_let_aliases_enforce_total_fn_value_obligations() {
    let bad_fn = "fn bad(x: Int) -> Int {\n  let xs = [1]\n  xs[x]\n}\n";
    let req_fn = "total fn need_pos(x: Int) -> Int\n  requires x > 0\n{\n  x\n}\n";

    // Direct call, pipe, first-class arg, requires-guarded,
    // domain builtins/methods, trapping lambda, chained let, containers, helper-returned, transitive wrapper.
    for src in [
        format!("{bad_fn}let f = bad\ntotal fn boom() -> Int {{ f(99) }}"),
        format!("{bad_fn}let f = bad\ntotal fn boom() -> Int {{ 99 |> f }}"),
        format!("{bad_fn}let f = bad\ntotal fn boom() -> Array[Int] {{ [99].map(f) }}"),
        format!("{req_fn}let f = need_pos\ntotal fn boom() -> Int {{ f(-1) }}"),
        format!("{req_fn}let f = need_pos\ntotal fn boom() -> Int {{ f(5) }}"),
        format!("{req_fn}let f = need_pos\ntotal fn boom() -> Array[Int] {{ [1].map(f) }}"),
        "let q = int::quot\ntotal fn boom() -> Int { q(1, 0) }".to_string(),
        "let idx = index\ntotal fn boom() -> Int { idx([1], 99) }".to_string(),
        "let sa = set_at\ntotal fn boom() -> Array[Int] { sa([1], 99, 0) }".to_string(),
        "let f = fn(x: Int) { [1][x] }\ntotal fn boom() -> Int { f(99) }".to_string(),
        format!("{bad_fn}let f = bad\nlet g = f\ntotal fn boom() -> Int {{ g(99) }}"),
        format!("{bad_fn}struct Box {{ run: (Int) -> Int ! {{}} }}\nlet b = Box {{ run: bad }}\ntotal fn boom() -> Int {{ (b.run)(99) }}"),
        format!("{bad_fn}let fs = [bad]\ntotal fn boom() -> Int {{ (fs[0])(99) }}"),
        format!("{bad_fn}let p = (bad, 0)\ntotal fn boom() -> Int {{ let (g, _) = p; g(99) }}"),
        format!("{bad_fn}let o = Some(bad)\ntotal fn boom() -> Int {{ match o {{ Some(g) => g(99), None => 0 }} }}"),
        format!("{bad_fn}fn make_bad() -> (Int) -> Int ! {{}} {{ bad }}\nlet f = make_bad()\ntotal fn boom() -> Int {{ f(99) }}"),
        format!("{bad_fn}let f = bad\nfn wrap() -> Int {{ f(99) }}\ntotal fn boom() -> Int {{ wrap() }}"),
    ] {
        rejects(&src, "E_TOTAL_OBLIGATION");
    }

    // Valid: top-level `let` holding total functions without `requires`, safe lambdas,
    // or pure data constants remain accepted in `total fn`.
    let valid = checks(
        r#"
total fn good(x: Int) -> Int { x + 1 }
fn init_data() -> Int {
  let xs = [10, 20]
  assert len(xs) > 1
  xs[1]
}
struct Box { run: (Int) -> Int ! {} }
let f = good
let lam = fn(x: Int) { x * 2 }
let b = Box { run: good }
let n = 42
let data = init_data()

total fn ok() -> Int {
  f(1) + lam(2) + (b.run)(3) + n + data
}
fn main() ! Console {
  println(show(ok()))
}
"#,
    );
    for verify in [false, true] {
        let p = ker::lower::lower_program_with(&valid, false, verify).unwrap();
        let mut host = ker::eval::CaptureHost::default();
        ker::eval::run_main_with(&p, &mut host).unwrap();
        assert_eq!(host.stdout, "72\n");
    }
}

/// After a branch that may write a `var`, what is known about it is what
/// every path that reaches the end leaves known; a missing `else` is the
/// path on which the condition is false and nothing is written.
#[test]
fn a_var_written_in_a_branch_keeps_what_every_path_leaves_known() {
    let f = |body: &str| format!("total fn f(x: Float, xs: Array[Int], k: Int) -> Int requires len(xs) > 0 {{ {} }}\n", body);
    for ok in [
        // `NaN` is the greatest `Float`, so `y > 10.0` catches it.
        "var y = x; if y < 0.0 { y = 0.0 }; if y > 10.0 { y = 10.0 }; to_int(y)",
        "var y = x; if y > 10.0 { y = 10.0 }; if not (y >= 0.0) { y = 0.0 }; to_int(y)",
        "var y = x; if y < 0.0 { y = 0.0 } else if y > 10.0 { y = 10.0 }; to_int(y)",
        "var i = k; if i < 0 or i >= len(xs) { i = 0 }; xs[i]",
        "var i = 0; if k >= 0 and k < len(xs) { i = k }; xs[i]",
        "var i = k; if i >= len(xs) { return 0 }; if i < 0 { i = len(xs) - 1 }; xs[i]",
        "var i = k; match k { _ if i >= 0 and i < len(xs) => {}, _ => { i = 0 } }; xs[i]",
        "var i = k; match k { 0 => { i = 0 }, _ => { if i < 0 or i >= len(xs) { i = 0 } } }; xs[i]",
        // Later arms run where an earlier `_` arm's guard is false.
        "var y = x; match 0 { _ if y < 0.0 => { y = 0.0 }, _ => {} }; if y > 10.0 { y = 10.0 }; to_int(y)",
        "let y = match 0 { _ if x < 0.0 => 0.0, _ if x > 10.0 => 10.0, _ => x }; to_int(y)",
        "var y = 5.0; match 0 { _ if y > 10.0 => { y = 1.0e300 }, _ => {} }; to_int(y)",
        "var i = 0; let _ = k >= 0 and k < len(xs) and { i = k; true }; xs[i]",
    ] {
        let _ = checks(&f(ok));
    }
    for bad in [
        // One side only: `NaN` and `+inf` pass `y < 0.0`.
        "var y = x; if y < 0.0 { y = 0.0 }; to_int(y)",
        "var y = x; if y < 0.0 { y = 0.0 } else { y = 1.0e300 }; to_int(y)",
        "var i = k; if i < 0 { i = 0 }; xs[i]",
        "var i = k; if i < 0 or i >= len(xs) { i = len(xs) }; xs[i]",
        "var i = k; match k { _ if i >= 0 => {}, _ => { i = 0 } }; xs[i]",
        "var y = x; match 0 { _ if y < 0.0 => { y = 0.0 }, _ => {} }; to_int(y)",
        "var i = k; match k { 0 => {}, _ if i < 0 => { i = 0 }, _ => {} }; xs[i]",
        "var i = k; let _ = i < 0 and { i = 0; true }; xs[i]",
        // A loop that writes the `var` drops what was known about it.
        "var i = 0; for _ in range(0, 2) { i = i + 1 }; xs[i]",
    ] {
        rejects(&f(bad), "E_TOTAL_OBLIGATION");
    }
}

/// A clause's handler state is a mutable local: a write to it in a branch or
/// loop drops what a guard proved about it, like a write to a `var`.
#[test]
fn handler_state_written_in_a_branch_forgets_guard_facts() {
    let clause = |state: &str, init: &str, body: &str| {
        format!(
            "effect E {{ ctl op(k: String) -> Int }}\n\
             total fn f(c: Bool) -> Int {{ handle {{ E::op(\"a\") }} state {state} = {init} {{ op(k) => {{ {body} }} }} }}\n"
        )
    };
    for (state, init, guard, write, read) in [
        ("xs", "[1]", "len(xs) > 0", "xs = []", "xs[0]"),
        ("d", "[\"a\": 1]", "d.contains(k)", "d = [:]", "d[k]"),
        ("i", "5", "i != 0", "i = 0", "10 % i"),
    ] {
        let _ = checks(&clause(state, init, &format!("if {guard} {{ resume({read}) }} else {{ resume(0) }}")));
        for w in [
            write.to_string(),
            format!("if c {{ {write} }}"),
            format!("match c {{ true => {{ {write} }}, false => {{}} }}"),
            format!("for _ in range(0, 2) {{ {write} }}"),
            format!("let _ = {{ {write}; 0 }}"),
            format!("let _ = c and {{ {write}; true }}"),
        ] {
            rejects(&clause(state, init, &format!("if {guard} {{ {w}; resume({read}) }} else {{ resume(0) }}")), "E_TOTAL_OBLIGATION");
        }
    }
}

/// `std`'s square root of a `Float` never traps (a negative gives `NaN`),
/// so a contract that uses it can still be proved and erased.
#[test]
fn a_float_square_root_does_not_trap() {
    let status = |src: &str| checks(src).contracts.iter().find(|r| r.fn_name == "r" && r.kind == ker::ast::ContractKind::Ensures).map(|r| r.status).expect("ensures of r");
    let src = "fn r(k: Float) -> Float requires k >= 0.0 and k <= 100.0 ensures sqrt(result) <= 10.5 { k }\n";
    assert_eq!(status(src), ContractStatus::Proved);
    assert_ne!(status(&src.replace("10.5", "9.5")), ContractStatus::Proved);
}

/// An integer literal compared with a `Float` is a `Float`, whichever side
/// it is written on.
#[test]
fn integer_literals_in_float_guards_are_floats() {
    let _ = checks("total fn f(x: Float) -> Int { if 0 <= x and 9 > x { to_int(x) } else { 0 } }\n");
    let _ = checks("fn pos(xs: Array[Float]) -> Array[Float] { filter(xs, fn(k) { k > 0 }) }\n");
}

/// `Float` comparisons are a total order with `NaN` last, so two comparisons
/// against literals bound a value on both sides and exclude `NaN`.
#[test]
fn to_int_accepts_a_range_guard_on_both_sides() {
    let f = |body: &str| format!("total fn f(x: Float, y: Float) -> Int {{ {} }}\n", body);
    for ok in [
        "if x >= -1.0e9 and x <= 1.0e9 { to_int(x) } else { 0 }",
        "if -10.0 < x and 10.0 > x { to_int(x) } else { 0 }",
        "if not (x < -9223372036854775808.0) and x < 9223372036854775808.0 { to_int(x) } else { 0 }",
        "let q = x / y; if q < -1.0e15 or q > 1.0e15 { return 0 }; to_int(q)",
        "match Some(x) { Some(v) if v > 0.0 and v < 5.0 => to_int(v), _ => 0 }",
        // A clamp: `min(NaN, 10.0)` is `10.0`, as `NaN` sorts last.
        "to_int(min(max(x, 0.0), 10.0))",
        "to_int(max(min(x, 10.0), -10.0)) + to_int(min(10.0, max(-1.0e9, x)))",
    ] {
        let _ = checks(&f(ok));
    }
    let _ = checks("total fn f(x: Float) -> Int\n  requires x >= 0.0 and x < 100.0\n{ to_int(x) }\n");
    for bad in [
        // One side only: `NaN` and `+inf` pass the first, `-inf` the second.
        "if x > -1.0e9 { to_int(x) } else { 0 }",
        "if x < 1.0e9 { to_int(x) } else { 0 }",
        "if x >= 0.0 and y < 9.0 { to_int(x) } else { 0 }",
        "if x >= 0.0 or x < 9.0 { to_int(x) } else { 0 }",
        // `max(NaN, 0.0)` is `NaN`; `min` alone leaves `-inf`.
        "to_int(max(min(x, 10.0), y))",
        "to_int(min(x, 10.0))",
        // `2^63` itself does not fit.
        "if x >= 0.0 and x <= 9223372036854775808.0 { to_int(x) } else { 0 }",
        // The guard's facts end with its branch, and at a new binding or value.
        "if x >= 0.0 and x < 9.0 { 1 } else { to_int(x) }",
        "let k = if x >= 0.0 and x < 9.0 { 1 } else { 2 }; k + to_int(x)",
        "if x >= 0.0 and x < 9.0 { let x = x * 1.0e300; to_int(x) } else { 0 }",
        "var v = x; if v >= 0.0 and v < 9.0 { v = v * 1.0e300; to_int(v) } else { 0 }",
    ] {
        rejects(&f(bad), "E_TOTAL_OBLIGATION");
    }
    // IEEE comparisons are false on `NaN` both ways.
    rejects("use std::float\ntotal fn f(x: Float) -> Int { if not float::ieee_lt(x, 0.0) and not float::ieee_gt(x, 9.0) { to_int(x) } else { 0 } }\n", "E_TOTAL_OBLIGATION");
}

#[test]
fn to_int_requires_proved_finite_in_range_argument_in_total_fn() {
    // Unproved direct, piped, and first-class `to_int` rejected in `total fn`.
    rejects("total fn boom() -> Int { to_int(0.0 / 0.0) }\n", "E_TOTAL_OBLIGATION");
    rejects("total fn boom(x: Float) -> Int { to_int(x) }\n", "E_TOTAL_OBLIGATION");
    rejects("total fn boom(x: Float) -> Int { x |> to_int }\n", "E_TOTAL_OBLIGATION");
    rejects("total fn boom() -> Int { let g = to_int; g(0.0 / 0.0) }\n", "E_TOTAL_OBLIGATION");
    rejects("total fn boom() -> Int { to_int(9223372036854775808.0) }\n", "E_TOTAL_OBLIGATION");
    rejects("total fn boom() -> Int { to_int(1e30) }\n", "E_TOTAL_OBLIGATION");
    rejects("total fn boom() -> Int { to_int(-1e30) }\n", "E_TOTAL_OBLIGATION");
    // Controls: literal finite in-range floats (and immutable let aliases, bounded to_float) succeed; plain fn stays ok.
    let _ = checks("total fn ok() -> Int {\n\
  let a = to_int(3.5);\n\
  let b = to_int(-42.9);\n\
  let c = to_int(-9223372036854775808.0);\n\
  let x = 7.25;\n\
  let d = to_int(x);\n\
  a + b + c + d\n\
}\n");
    let _ = checks("total fn from_small_int(n: Int) -> Int requires -1000 <= n and n <= 1000 { to_int(to_float(n)) }\n");
    let _ = checks("fn plain_ok(x: Float) -> Int { to_int(x) }\n");
}

#[test]
fn with_statements_check_callee_requires_and_domain_obligations() {
    // `with f(args)` must check callee `requires`, non-total callee
    // domain obligations, and local fn `requires`/domain obligations.
    rejects(
        "total fn guarded(n: Int, k: total (Int) -> Int) -> Int requires n > 0 { k(n) }\n\
total fn boom() -> Int {\n\
  with x <- guarded(0)\n\
  x\n\
}\n",
        "E_CONTRACT_VIOLATION",
    );
    rejects(
        "total fn guarded(n: Int, k: total (Int) -> Int) -> Int requires n > 0 { k(n) }\n\
total fn boom(n: Int) -> Int {\n\
  with x <- guarded(n)\n\
  x\n\
}\n",
        "E_TOTAL_OBLIGATION",
    );
    rejects(
        "fn oob(k: total () -> Int) -> Int { let _ = [1][9]; k() }\n\
total fn boom() -> Int {\n\
  with oob()\n\
  1\n\
}\n",
        "E_TOTAL_OBLIGATION",
    );
    rejects(
        "total fn boom(n: Int) -> Int {\n\
  total fn local_guarded(m: Int, k: total (Int) -> Int) -> Int requires m > 0 { k(m) }\n\
  with x <- local_guarded(n)\n\
  x\n\
}\n",
        "E_TOTAL_OBLIGATION",
    );
    // Control: satisfied precondition in `with` stays accepted.
    let _ = checks(
        "total fn guarded(n: Int, k: total (Int) -> Int) -> Int requires n > 0 { k(n) }\n\
total fn ok(n: Int) -> Int requires n > 0 {\n\
  with x <- guarded(n)\n\
  x\n\
}\n",
    );
}

#[test]
fn shared_new_and_swap_enforce_send_and_cycle_freedom_in_total_fn() {
    // Cyclic Shared[Node] swap in a total fn must be rejected.
    rejects(
        "type Node = Empty | Link(Shared[Node])\n\
total fn boom() -> Unit ! Sync {\n\
  let a = shared::new(Empty);\n\
  let b = shared::new(Link(a));\n\
  let _ = shared::swap(a, Link(b));\n\
  ()\n\
}\n",
        "E_TOTAL_OBLIGATION",
    );
    // First-class shared::swap on a potentially cyclic type in total fn.
    rejects(
        "type Node = Empty | Link(Shared[Node])\n\
total fn boom() -> Unit ! Sync {\n\
  let a = shared::new(Empty);\n\
  let f = shared::swap;\n\
  let _ = f(a, Link(a));\n\
  ()\n\
}\n",
        "E_TOTAL_OBLIGATION",
    );
    // Generic `a` or closure type passed to shared::new / shared::swap in total fn.
    rejects(
        "total fn gen_swap(c: Shared[a], v: a) -> a ! Sync where Send[a] { shared::swap(c, v) }\n",
        "E_TOTAL_OBLIGATION",
    );
    rejects(
        "total fn fn_new(f: () -> Int ! {}) -> Shared[() -> Int ! {}] ! Sync { shared::new(f) }\n",
        "E_TOTAL_OBLIGATION",
    );
    // Non-Send value (continuation) rejected by `where Send[a]` on shared::new / shared::swap.
    rejects(
        "effect E { ctl op() -> Int }\n\
total fn boom() -> Int ! Sync {\n\
  handle op() {\n\
    op() => { let _ = shared::new(resume); resume(1) },\n\
  }\n\
}\n",
        "E_NOT_SEND",
    );
    // Controls: plain data Shared[Int] / Shared[Array[String]] stays total; cyclic swap in plain fn still checks.
    let _ = checks(
        "total fn bump(c: Shared[Int]) -> Int ! Sync {\n\
  let c2 = shared::new([\"a\", \"b\"]);\n\
  let _ = shared::swap(c2, [\"c\"]);\n\
  shared::swap(c, shared::read(c) + 1)\n\
}\n",
    );
    let _ = checks(
        "type Node = Empty | Link(Shared[Node])\n\
fn plain_cycle() -> Unit ! Sync {\n\
  let a = shared::new(Empty);\n\
  let b = shared::new(Link(a));\n\
  let _ = shared::swap(a, Link(b));\n\
  ()\n\
}\n",
    );
}

#[test]
fn rand_int_requires_non_empty_range_in_total_fn_and_seeded_handles_full_i64_range() {
    // Direct, piped, first-class, and seeded `rand_int` in `total fn` must prove `lo <= hi`.
    for bad in [
        "total fn boom() -> Int ! {Rand} { rand_int(5, 1) }\n",
        "total fn boom(lo: Int, hi: Int) -> Int ! {Rand} { rand_int(lo, hi) }\n",
        "total fn boom(lo: Int, hi: Int) -> Int ! {Rand} { lo |> rand_int(_, hi) }\n",
        "total fn boom() -> Int ! {Rand} { let f = rand_int; f(5, 1) }\n",
        "total fn boom() -> Int { seeded(42, fn() { rand_int(5, 1) }) }\n",
        "total fn boom() -> Int { seeded(42, fn() { rand_int(2, 1) }) }\n",
        "fn helper() -> Int ! {Rand} { rand_int(5, 1) }\ntotal fn boom() -> Int { seeded(42, helper) }\n",
    ] {
        rejects(bad, "E_TOTAL_OBLIGATION");
    }

    // A proved `lo <= hi` passes in `total fn`, including wide ranges up to full i64,
    // and `seeded` must stay within `[lo, hi]` without overflowing or dividing by zero;
    // invalid ranges in plain `fn` must trap instead of returning out-of-range values.
    let valid = checks(
        "total fn ok_ranges(lo: Int, hi: Int) -> Int ! {Rand}\n\
  requires lo <= hi\n\
{\n\
  let a = rand_int(lo, hi)\n\
  let b = rand_int(0, 9223372036854775807)\n\
  let c = rand_int(-9223372036854775808, 9223372036854775807)\n\
  let d = rand_int(-10, 9223372036854775807)\n\
  let e = rand_int(-9223372036854775808, 0)\n\
  let f = if lo <= hi { rand_int(lo, hi) } else { lo }\n\
  if a >= lo and a <= hi and b >= 0 and d >= -10 and e <= 0 and f >= lo and f <= hi and c == c { 1 } else { 0 }\n\
}\n\
fn plain_bad_empty() -> Int { seeded(42, fn() { rand_int(5, 1) }) }\n\
fn plain_bad_zero() -> Int { seeded(42, fn() { rand_int(2, 1) }) }\n\
fn main() ! Console {\n\
  let ok = seeded(42, fn() { ok_ranges(-5, 5) })\n\
  let r1 = match isolate::run(plain_bad_empty) { Ok(_) => \"ok\", Err(_) => \"trapped\" }\n\
  let r2 = match isolate::run(plain_bad_zero) { Ok(_) => \"ok\", Err(_) => \"trapped\" }\n\
  println(\"{ok} {r1} {r2}\")\n\
}\n",
    );
    let p = ker::lower::lower_program_with(&valid, false, false).unwrap();
    let mut host = ker::eval::CaptureHost::default();
    ker::eval::run_main_with(&p, &mut host).unwrap();
    assert_eq!(host.stdout, "1 trapped trapped\n");
}

#[test]
fn format_specifiers_are_validated_in_total_fn() {
    // A format specifier that doesn't fit its operand's known type is refused
    // in every function, `total` or not.
    for bad in [
        "fn bad_fmt(n: Int) -> String { \"{n:.2d}\" }\n",
        "fn bad_fmt(n: Int) -> String { \"{n:,x}\" }\n",
        "fn bad_fmt(n: Int) -> String { \"{n:s}\" }\n",
        "fn bad_fmt(n: Int) -> String { \"{n:10001d}\" }\n",
        "fn bad_fmt(s: String) -> String { \"{s:.2f}\" }\n",
        "fn bad_fmt(s: String) -> String { \"{s:+s}\" }\n",
        "fn bad_fmt(s: String) -> String { \"{s:08s}\" }\n",
        "fn bad_fmt(x: Float) -> String { \"{x:d}\" }\n",
        "fn bad_fmt(x: Float) -> String { \"{x:x}\" }\n",
        "fn bad_fmt(x: Float) -> String { \"{x:.1001f}\" }\n",
        "fn bad_fmt(b: Bool) -> String { \"{b:.2d}\" }\n",
        "total fn bad_fmt(n: Int) -> String { \"{n:.2d}\" }\n",
    ] {
        rejects(bad, "E_FORMAT_SPEC");
    }
    // On a type parameter, a specifier other than width, fill and alignment
    // traps for some instantiation: a `total fn` obligation.
    for bad in [
        "total fn bad_fmt(x: a) -> String where Display[a] { \"{x:.2f}\" }\n",
        "total fn bad_fmt(x: a) -> String where Display[a] { \"{x:04d}\" }\n",
        "total fn bad_fmt(x: a) -> String where Display[a] { \"{x:.3}\" }\n",
        "fn helper(x: a) -> String where Display[a] { \"{x:.2d}\" }\ntotal fn bad_call(n: Int) -> String { helper(n) }\n",
    ] {
        rejects(bad, "E_TOTAL_OBLIGATION");
    }

    // Controls: valid specs per type, type-universal alignment/width on generics, and
    // a plain generic `fn` keeping the run-time E_FORMAT_SPEC check.
    let valid = checks(
        "total fn ok_specs(n: Int, u: U64, x: Float, f: F32, s: String, b: Bool) -> String {\n\
  \"{n:04d} {n:,} {n:#06x} {n:.2f} {u:04d} {x:.2f} {x:.1%} {x:,.2e} {f:.1f} {s:>5} {s:.3s} {b:^6}\"\n\
}\n\
total fn ok_poly(x: a) -> String where Display[a] {\n\
  \"{x:>8}\"\n\
}\n\
fn plain_poly_fmt(x: a) -> String where Display[a] {\n\
  \"{x:.2d}\"\n\
}\n\
fn main() ! Console {\n\
  println(ok_specs(42, 7, 0.125, 1.5, \"hello\", true))\n\
  println(ok_poly(99))\n\
}\n",
    );
    let p = ker::lower::lower_program_with(&valid, false, false).unwrap();
    let mut host = ker::eval::CaptureHost::default();
    ker::eval::run_main_with(&p, &mut host).unwrap();
    assert_eq!(host.stdout, "0042 42 0x002a 42.00 0007 0.12 12.5% 1.25e-01 1.5 hello hel  true \n      99\n");
}

#[test]
fn higher_order_builtins_invalidate_captured_vars() {
    // Higher-order builtins execute callback bodies that may
    // mutate captured `var`s, so facts about captured `var`s must be dropped
    // and `env.mutations` updated.
    for ensures_src in [
        "fn f() -> Int ensures result == 1 {\n  var x = 1\n  let _: Tensor[Float, Fin[1]] = [i => { x = 2; 1.0 }]\n  x\n}",
        "fn f() -> Int ! {FS, Throw[IoError]} ensures result == 1 {\n  var x = 1\n  let _ = fs::open_read_dir(\".\", fn(_d) { x = 2; 0 })\n  x\n}",
        "fn f() -> Int ! {DeviceOpen, Throw[DeviceError]} ensures result == 1 {\n  var x = 1\n  let _ = device::open(\"reference\", fn(_g) { x = 2; 0 })\n  x\n}",
    ] {
        let c = checks(ensures_src);
        let rep = c.contracts.iter().find(|r| r.fn_name == "f").expect("ensures report");
        assert_eq!(
            rep.status,
            ContractStatus::RuntimeCheck,
            "false ensures must not be proved:\n{ensures_src}"
        );
    }

    for bad_total in [
        "total fn f() -> Int {\n  var xs = [1]\n  let _: Tensor[Float, Fin[1]] = [i => { xs = []; 1.0 }]\n  xs[0]\n}",
        "total fn f() -> Int {\n  var xs = [1]\n  let _: Tensor[Float, (Fin[1], Fin[1])] = [i, j => { xs = []; 1.0 }]\n  xs[0]\n}",
        "total fn f(t: Tensor[Float, Fin[1]]) -> Int {\n  var xs = [1]\n  let _ = sum(for i => { xs = []; t[i] })\n  xs[0]\n}",
        "total fn f(t: Tensor[Float, Fin[1]]) -> Int {\n  var xs = [1]\n  let _ = reduce_sum(for i => { xs = []; t[i] })\n  xs[0]\n}",
        "total fn f() -> Int {\n  var xs = [1]\n  let _ = tensor::sized([1.0], fn(_t) { xs = []; 0 })\n  xs[0]\n}",
        "total fn f() -> Int {\n  var xs = [1]\n  let _ = tensor::refine_shape([1.0], (1, 1), fn(_t) { xs = []; 0 })\n  xs[0]\n}",
        "total fn f(t: Tensor[Float, Fin[1]]) -> Int {\n  var xs = [1]\n  let _ = tensor::window(t, 0, 1, fn(_w) { xs = []; 0 })\n  xs[0]\n}",
        "total fn f() -> Int ! {FS, Throw[IoError]} {\n  var xs = [1]\n  let _ = fs::open_read_dir(\".\", fn(_d) { xs = []; 0 })\n  xs[0]\n}",
        "total fn f() -> Int ! {WriteFS, Throw[IoError]} {\n  var xs = [1]\n  let _ = fs::open_write_dir(\".\", fn(_d) { xs = []; 0 })\n  xs[0]\n}",
        "total fn f() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  var xs = [1]\n  let _ = device::open(\"reference\", fn(_g) { xs = []; 0 })\n  xs[0]\n}",
        // Pre-bound closure mutating captured var inside higher-order builtin in argument position:
        "total fn take(_t: Tensor[Float, Fin[1]], a: Array[Int]) -> Int requires len(a) > 0 { a[0] }\n\
         total fn f() -> Int {\n  var xs = [1]\n  let cb = fn(_i: Fin[1]) { xs = []; 1.0 }\n  take(tensor::__comp1(cb), xs)\n}",
        // Mutation inside condition via higher-order builtin:
        "total fn f() -> Int {\n  var xs = [1]\n  if len(xs) > 0 and { let _: Tensor[Float, Fin[1]] = [i => { xs = []; 1.0 }]; true } { xs[0] } else { 0 }\n}",
    ] {
        rejects(bad_total, "E_TOTAL_OBLIGATION");
    }

    // Positive control: first-order builtins still preserve facts about captured vars.
    checks(
        "total fn ok() -> Int {\n\
           var xs = [42]\n\
           let _peek = fn() { len(xs) }\n\
           let _ = str::char_len(\"abc\")\n\
           xs[0]\n\
         }",
    );
}

#[test]
fn a_lambda_keeps_the_handler_state_it_copied_and_a_local_fn_reads_it_live() {
    // A local `total fn` inside a stateful handler clause reads
    // `c.state_id` at call time (`Bind::LocalFn`), so pre-mutation facts must be
    // dropped inside its body.
    rejects(
        "effect E { op() -> Int }\n\
         total fn main() {\n\
           let _ = handle { E::op() } state xs = [1] {\n\
             op() => if len(xs) > 0 {\n\
               total fn first() -> Int { xs[0] }\n\
               xs = []\n\
               resume(first())\n\
             } else { resume(0) }\n\
           }\n\
         }",
        "E_TOTAL_OBLIGATION",
    );
    // A lambda is given the state as it is where the lambda is made, so what
    // is known there holds whenever it runs.
    let c = checks(
        "effect E { op() -> Int }\n\
         total fn f() -> Int {\n\
           handle { E::op() } state xs = [1] {\n\
             op() => if len(xs) > 0 {\n\
               let first = fn() { xs[0] }\n\
               xs = []\n\
               resume(first() + len(xs))\n\
             } else { resume(0) }\n\
           }\n\
         }\n\
         fn main() ! Console { println(show(f())) }",
    );
    let p = ker::lower::lower_program_with(&c, false, true).unwrap();
    let mut host = ker::eval::CaptureHost::default();
    ker::eval::run_main_with(&p, &mut host).unwrap();
    assert_eq!(host.stdout, "1\n");
    checks(
        "effect Scale { scaled(xs: Array[Int]) -> Array[Int] }\n\
         total fn f(d0: Int) -> Array[Int] {\n\
           handle { Scale::scaled([10, 20]) } state d = d0 {\n\
             scaled(xs) => if d != 0 { resume(map(xs, fn(x) { x % d })) } else { resume(xs) }\n\
           }\n\
         }",
    );
    // A local `fn` inside the lambda reads the lambda's copy.
    checks(
        "effect E { op() -> Int }\n\
         total fn f() -> Int {\n\
           handle { E::op() } state xs = [1] {\n\
             op() => if len(xs) > 0 {\n\
               let mk = fn() {\n\
                 total fn first() -> Int { xs[0] }\n\
                 first()\n\
               }\n\
               xs = []\n\
               resume(mk())\n\
             } else { resume(0) }\n\
           }\n\
         }",
    );
    // What is learned after the lambda is made says nothing about its copy.
    rejects(
        "effect E { op() -> Int }\n\
         total fn main() {\n\
           let _ = handle { E::op() } state xs = [] {\n\
             op() => {\n\
               let first = fn() { xs[0] }\n\
               xs = [1]\n\
               resume(first())\n\
             }\n\
           }\n\
         }",
        "E_TOTAL_OBLIGATION",
    );
    // A captured `var` is not copied: a lambda reads it when it runs.
    rejects(
        "total fn main() -> Int {\n\
           var xs = [1]\n\
           let first = fn() { xs[0] }\n\
           xs = []\n\
           first()\n\
         }",
        "E_TOTAL_OBLIGATION",
    );
    // Nothing assigns this state or this `var`, so a local `fn` and a lambda
    // find them as they are here.
    checks(
        "effect E { op(k: Int) -> Int }\n\
         total fn f(k: Int) -> Int {\n\
           handle { E::op(9) } state m = k {\n\
             op(x) => if m > 0 {\n\
               total fn g(y: Int) -> Int { y % m }\n\
               resume(g(x))\n\
             } else { resume(0) }\n\
           }\n\
         }\n\
         total fn h(xs: Array[Int]) -> Array[Int] requires len(xs) > 0 {\n\
           var ys = xs\n\
           map([1, 2], fn(x) { x + ys[0] })\n\
         }",
    );
    // Positive control: `return` clause handler state is read-only (`readonly_state`),
    // so a local `total fn` inside `return(...)` may still rely on a guard on it.
    checks(
        "effect E { op() -> Int }\n\
         total fn ok() -> Int {\n\
           handle { E::op() } state xs = [1] {\n\
             return(_) => if len(xs) > 0 {\n\
               total fn first() -> Int { xs[0] }\n\
               first()\n\
             } else { 0 },\n\
             op() => resume(0),\n\
           }\n\
         }",
    );
}

#[test]
fn handle_state_init_facts_do_not_leak_across_handler_mutations() {
    // In `ExprKind::Handle`, `state s = init` runs before
    // `body`/`clauses`/`ret`/`finally`, so facts established by `init` about an
    // outer `var` must be invalidated before checking `body`/`clauses`/`ret`/`finally`.
    for bad in [
        "effect E { op() -> Int }\n\
         total fn main() {\n\
           var xs = []\n\
           let _ = handle { xs = []; E::op() } state s = { xs = [1]; 0 } {\n\
             op() => resume(xs[0])\n\
           }\n\
         }",
        "effect E { op() -> Int }\n\
         total fn main() {\n\
           var xs = []\n\
           let _ = handle { xs = []; 0 } state s = { xs = [1]; 0 } {\n\
             return(_) => xs[0],\n\
             op() => resume(0),\n\
           }\n\
         }",
        "effect E { op() -> Int }\n\
         total fn main() {\n\
           var xs = []\n\
           let _ = handle { xs = []; 0 } state s = { xs = [1]; 0 } {\n\
             op() => resume(0),\n\
             finally => { let _ = xs[0]; () }\n\
           }\n\
         }",
    ] {
        rejects(bad, "E_TOTAL_OBLIGATION");
    }
    // Positive control: re-guarding `xs` inside the clause/return still checks.
    checks(
        "effect E { op() -> Int }\n\
         total fn ok() -> Int {\n\
           var xs = []\n\
           handle { xs = []; E::op() } state s = { xs = [1]; 0 } {\n\
             op() => resume(if len(xs) > 0 { xs[0] } else { 0 })\n\
           }\n\
         }",
    );
}

#[test]
fn decreases_substitutes_char_len_and_refuses_unhandled_forms() {
    // `eval_linear_subst` must substitute
    // `str::char_len` arguments and never fall back to unsubstituted `eval_linear`.
    for bad in [
        "total fn f(s: String, n: Int) -> Int decreases n - str::char_len(s) {\n  if n > str::char_len(s) { f(\"\", n - 1) } else { 0 }\n}",
        "total fn f(s: String, n: Int) -> Int decreases n - s.char_len() {\n  if n > s.char_len() { f(\"\", n - 1) } else { 0 }\n}",
        "total fn f(s: String, n: Int) -> Int decreases n - (s |> str::char_len) {\n  if n > str::char_len(s) { f(\"\", n - 1) } else { 0 }\n}",
        "total fn f(s: String, n: Int) -> Int decreases str::char_len(s) - n {\n  if n < str::char_len(s) { f(\"abc\", n + 1) } else { 0 }\n}",
        "total fn outer(s: String, n: Int) -> Int {\n  total fn f(t: String, k: Int) -> Int decreases k - str::char_len(t) {\n    if k > str::char_len(t) { f(\"\", k - 1) } else { 0 }\n  }\n  f(s, n)\n}",
    ] {
        rejects(bad, "E_TOTAL_OBLIGATION");
    }

    // Positive controls: unchanged string or strictly smaller string literal still prove.
    let c = checks(
        "total fn walk(s: String, n: Int) -> Int\n\
           decreases str::char_len(s) - n\n\
         {\n\
           if 0 <= n and n < str::char_len(s) { walk(s, n + 1) } else { n }\n\
         }\n\
         total fn shrink(s: String) -> Int decreases str::char_len(s) {\n\
           if str::char_len(s) > 0 { shrink(\"\") } else { 0 }\n\
         }",
    );
    assert!(c.contracts.iter().any(|r| r.fn_name == "walk" && r.kind == ker::ast::ContractKind::Decreases && r.status == ContractStatus::Proved));
    assert!(c.contracts.iter().any(|r| r.fn_name == "shrink" && r.kind == ker::ast::ContractKind::Decreases && r.status == ContractStatus::Proved));
}

#[test]
fn decreases_checks_recursive_with_calls() {
    // `check_total_decreases_call` must account for the
    // implicit trailing continuation parameter on `with` recursive calls.
    for bad in [
        "total fn f(n: Int, k: () -> Int) -> Int decreases n {\n  with f(n)\n  k()\n}",
        "total fn f(n: Int, k: total () -> Int) -> Int decreases n {\n  if n == 0 { k() } else { with f(n); k() }\n}",
        "total fn outer(n: Int) -> Int {\n  total fn f(m: Int, k: total () -> Int) -> Int decreases m {\n    if m == 0 { k() } else { with f(m); k() }\n  }\n  f(n, fn() { 0 })\n}",
    ] {
        rejects(bad, "E_TOTAL_OBLIGATION");
    }

    // Positive control: decreasing `with` recursion checks and proves its measure.
    let c = checks(
        "total fn down(n: Int, k: total () -> Int) -> Int\n\
           requires n >= 0\n\
           decreases n\n\
         {\n\
           if n == 0 { k() } else { with down(n - 1); k() }\n\
         }",
    );
    assert!(c.contracts.iter().any(|r| r.fn_name == "down" && r.kind == ker::ast::ContractKind::Decreases && r.status == ContractStatus::Proved));
}

#[test]
fn duplicate_decreases_clauses_are_rejected() {
    // Multiple `decreases` clauses on one function must not make the prover
    // and lowering disagree (first vs last) or be dropped silently in plain `fn`.
    for bad in [
        "total fn f(n: Int) -> Int decreases n decreases 0 {\n  if n > 0 { f(n - 1) } else { 0 }\n}",
        "fn boom(n: Int) -> Int decreases 0 decreases n {\n  if n > 0 { boom(n - 1) } else { 0 }\n}",
        "total fn outer(n: Int) -> Int {\n  total fn f(m: Int) -> Int decreases m decreases 0 {\n    if m > 0 { f(m - 1) } else { 0 }\n  }\n  f(n)\n}",
        "fn outer(n: Int) -> Int {\n  fn f(m: Int) -> Int decreases 0 decreases m {\n    if m > 0 { f(m - 1) } else { 0 }\n  }\n  f(n)\n}",
        "trait T[a] { fn go(x: a, n: Int) -> Int }\n\
         struct S { x: Int }\n\
         impl T[S] {\n\
           fn go(self, n) decreases 0 decreases n {\n\
             if n > 0 { self.go(n - 1) } else { 0 }\n\
           }\n\
         }",
    ] {
        rejects(bad, "E_DUPLICATE_DECREASES");
    }
    checks("total fn ok(n: Int) -> Int requires n >= 0 decreases n { if n > 0 { ok(n - 1) } else { 0 } }");
}

#[test]
fn to_int_rejects_stale_var_through_to_float_and_let_alias() {
    // A `Float` bound from a `var` or handler `state` keeps the value it had
    // when it was bound, not the variable's later one.
    for bad in [
        "total fn main() {\n  var n = 9223372036854775807\n  let f = to_float(n)\n  n = 0\n  let _ = to_int(f)\n}",
        "total fn main() {\n  var n = 9223372036854775807\n  let m = n\n  n = 0\n  let _ = to_int(to_float(m))\n}",
        "total fn main() {\n  var n = 9223372036854775807\n  let f = n |> to_float\n  n = 0\n  let _ = f |> to_int\n}",
        "total fn bad_branch(c: Bool) -> Int {\n  var n = 9223372036854775807\n  let f = to_float(n)\n  if c { n = 0 }\n  if n == 0 { to_int(f) } else { 0 }\n}",
        "effect E { op() -> Int }\n\
         total fn main() {\n\
           let _ = handle { E::op() } state n = 9223372036854775807 {\n\
             op() => {\n\
               let f = to_float(n)\n\
               n = 0\n\
               resume(to_int(f))\n\
             }\n\
           }\n\
         }",
    ] {
        rejects(bad, "E_TOTAL_OBLIGATION");
    }

    // Positive controls: binding-time in-range `to_float(var)`, post-mutation
    // direct `to_int(to_float(var))`, and a guarded parameter still check.
    checks(
        "total fn ok1() -> Int {\n\
           var n = 5\n\
           let f = to_float(n)\n\
           n = 9223372036854775807\n\
           to_int(f)\n\
         }\n\
         total fn ok2() -> Int {\n\
           var n = 9223372036854775807\n\
           n = 5\n\
           to_int(to_float(n))\n\
         }\n\
         total fn ok3(n: Int) -> Int {\n\
           if n >= -10 and n <= 10 {\n\
             let f = to_float(n)\n\
             to_int(f)\n\
           } else { 0 }\n\
         }",
    );
}

#[test]
fn range_len_overflow_prevents_contract_erasure() {
    // `range__len` computes `end - cur`, which can overflow
    // `Int`, so contracts calling `len(r)` / `range::len(r)` must stay RuntimeCheck.
    for src in [
        "fn f(r: Range) -> Int requires len(r) >= 0 { 0 }\nfn main() { let _ = f(range(-1, 9223372036854775807)) }",
        "fn f(r: Range) -> Int requires r.len() >= 0 { 0 }\nfn main() { let _ = f(range(-1, 9223372036854775807)) }",
        "fn f(r: Range) -> Int requires range::len(r) >= 0 { 0 }\nfn main() { let _ = f(range(-1, 9223372036854775807)) }",
        "fn f(r: Range) -> Int ensures len(r) >= 0 { 0 }\nfn main() { let _ = f(range(-1, 9223372036854775807)) }",
    ] {
        let c = checks(src);
        let rep = c.contracts.iter().find(|r| r.fn_name == "f").expect("contract report");
        assert_eq!(rep.status, ContractStatus::RuntimeCheck, "must not erase overflowable range len:\n{src}");
        for verify in [false, true] {
            let p = ker::lower::lower_program_with(&c, false, verify).unwrap();
            let err = ker::eval::run_main_with(&p, &mut ker::eval::CaptureHost::default())
                .expect_err(&format!("expected overflow trap (verify={verify}):\n{src}"));
            assert_eq!(err.code, "E_TRAP_OVERFLOW", "verify={verify} err={err}");
        }
    }
    // Positive control: `len(r)` still participates in body bounds proofs.
    checks("total fn ok(r: Range, xs: Array[Int]) -> Int requires len(r) < len(xs) { xs[len(r)] }");
}

#[test]
fn polymorphic_dict_membership_traps_prevent_contract_erasure() {
    // `Dict`/`SortedDict`/`Set` `.contains`/`.has` on
    // polymorphic or user-Ord keys may run a trapping user `Ord` impl and must
    // not be erased in `requires`/`ensures`.
    let hdr = "struct B { x: Int }\n\
               impl Ord[B] {\n\
                 total fn cmp(a: B, b: B) -> Ordering {\n\
                   let _ = 9223372036854775807 + a.x\n\
                   Equal\n\
                 }\n\
               }\n";
    let main_repro = format!(
        "{hdr}\
         fn f(d: Dict[a, Int], k: a) -> Int where Ord[a] ensures d.contains(k) or true {{ 0 }}\n\
         fn main() {{ let b = B {{ x: 1 }}; let _ = f([b: 1], b) }}"
    );
    let c = checks(&main_repro);
    let rep = c.contracts.iter().find(|r| r.fn_name == "f").expect("ensures report");
    assert_eq!(rep.status, ContractStatus::RuntimeCheck);
    for verify in [false, true] {
        let p = ker::lower::lower_program_with(&c, false, verify).unwrap();
        let err = ker::eval::run_main_with(&p, &mut ker::eval::CaptureHost::default())
            .expect_err(&format!("expected overflow trap (verify={verify})"));
        assert_eq!(err.code, "E_TRAP_OVERFLOW", "verify={verify} err={err}");
    }

    for src in [
        "fn f(d: SortedDict[a, Int], k: a) -> Int where Ord[a] ensures d.contains(k) or true { 0 }",
        "fn f(s: Set[a], k: a) -> Int where Ord[a] ensures s.contains(k) or true { 0 }",
        "fn f(d: Dict[a, Int], k: a) -> Int where Ord[a] ensures d.has(k) or true { 0 }",
        "fn f(d: SortedDict[a, Int], k: a) -> Int where Ord[a] ensures d.has(k) or true { 0 }",
        "fn f(d: Dict[Option[a], Int], k: Option[a]) -> Int where Ord[a] requires d.contains(k) or true { 0 }",
    ] {
        let c = checks(src);
        let rep = c.contracts.iter().find(|r| r.fn_name == "f").expect("report");
        assert_eq!(rep.status, ContractStatus::RuntimeCheck, "must not erase:\n{src}");
    }

    // Positive controls: concrete built-in keys and polymorphic `Array[a].has(i)` stay Proved.
    for ok_src in [
        "fn f(d: Dict[Int, Int], k: Int) -> Int ensures d.contains(k) or true { 0 }",
        "fn f(xs: Array[a]) -> Int ensures xs.has(0) or true { 0 }",
    ] {
        let c = checks(ok_src);
        let rep = c.contracts.iter().find(|r| r.fn_name == "f").expect("report");
        assert_eq!(rep.status, ContractStatus::Proved, "should stay Proved:\n{ok_src}");
    }
}

#[test]
fn callee_requires_allows_int_overflow_but_refuses_domain_traps() {
    // Checked-Int overflow sits outside `total fn` obligations, so
    // `CalleeRequires` must discharge valid arithmetic and Range len
    // preconditions while still refusing real domain traps (including trapping
    // user `Ord` impls) and keeping overflowable contracts un-erased.
    checks(
        "total fn f(lo: Int, hi: Int) -> Int requires lo + 1 <= hi = lo\n\
         total fn g(lo: Int, hi: Int) -> Int requires lo + 1 <= hi = f(lo, hi)\n\
         total fn f_neg(a: Int, b: Int) -> Int requires -a <= -b = a\n\
         total fn g_neg(a: Int, b: Int) -> Int requires -a <= -b = f_neg(a, b)\n\
         total fn f_rng(r: Range) -> Int requires len(r) > 0 = 0\n\
         total fn g_rng(r: Range) -> Int requires len(r) > 0 = f_rng(r)\n\
         total fn f_dict(d: Dict[Int, Int], k: Int) -> Int requires d.contains(k) = d[k]\n\
         total fn g_dict(d: Dict[Int, Int], k: Int) -> Int requires d.contains(k) = f_dict(d, k)",
    );

    // Nearby refused: weaker precondition, a real domain trap inside `requires`,
    // or a user `Ord` impl with a domain trap inside `requires`.
    for bad in [
        "total fn f(lo: Int, hi: Int) -> Int requires lo + 1 <= hi = lo\n\
         total fn bad(lo: Int, hi: Int) -> Int requires lo <= hi = f(lo, hi)",
        "total fn f(xs: Array[Int]) -> Int requires xs[0] > 0 or true = 0\n\
         total fn bad(xs: Array[Int]) -> Int = f(xs)",
        "struct Boom { x: Int }\n\
         impl Eq[Boom] { fn eq(a: Boom, b: Boom) -> Bool = true }\n\
         impl Ord[Boom] { fn cmp(a: Boom, b: Boom) -> Ordering { let _ = [1][99]; Equal } }\n\
         fn f(d: Dict[Boom, Int], k: Boom) -> Int requires d.contains(k) or true = 0\n\
         total fn bad(d: Dict[Boom, Int], k: Boom) -> Int = f(d, k)",
    ] {
        rejects(bad, "E_TOTAL_OBLIGATION");
    }

    // Overflowable `requires` itself must still stay RuntimeCheck (never erased).
    let c = checks("fn h(lo: Int, hi: Int) -> Int requires lo + 1 <= hi or true = 0");
    let rep = c.contracts.iter().find(|r| r.fn_name == "h").expect("requires report");
    assert_eq!(rep.status, ContractStatus::RuntimeCheck);
}

#[test]
fn top_level_let_may_discard_a_higher_order_result() {
    // A higher-order call whose result is discarded is still part of the
    // initializer, so it must not trap.
    let hdr = "total fn inc(x: Int) -> Int = x + 1\n\
               fn apply(xs: Array[Int], f: total (Int) -> Int) -> Int = if len(xs) > 0 { f(xs[0]) } else { 0 }\n\
               fn pick(xs: Array[Int], f: total (total (Int) -> Int) -> total (Int) -> Int) -> total (Int) -> Int = f(fn(i: Int) { xs[i] })\n";
    let discard = format!("{hdr}let f: total (Int) -> Int = {{\n  let _ = apply([10], fn(v: Int) {{ v + 1 }})\n  inc\n}}\ntotal fn get() -> Int = f(1)");
    checks(&discard);
    rejects(&discard.replace("if len(xs) > 0 { f(xs[0]) } else { 0 }", "f(xs[0])"), "E_TOTAL_OBLIGATION");
    rejects(&format!("{hdr}let f: total (Int) -> Int = pick([10], fn(g) {{ g }})\ntotal fn get() -> Int = f(5)"), "E_TOTAL_OBLIGATION");
}

#[test]
fn top_level_let_non_callable_field_and_startup_closure_in_total_fn() {
    // Reading a non-callable field of a top-level `let` struct and calling a
    // closure computed by total startup code are both sound in `total fn`.
    checks(
        "fn bad(x: Int) -> Int = [1][x]\n\
         struct Sub { n: Int, g: (Int) -> Int ! {} }\n\
         struct Cfg { n: Int, f: (Int) -> Int ! {}, sub: Sub }\n\
         let cfg = Cfg { n: 42, f: bad, sub: Sub { n: 7, g: bad } }\n\
         total fn read_n() -> Int = cfg.n + cfg.sub.n\n\
         fn pick(xs: Array[Int], i: Int) -> Int = if i >= 0 and i < len(xs) { xs[i] } else { 0 }\n\
         let adder: total (Int) -> Int = {\n\
           let c = pick([10, 20], 1)\n\
           fn(n: Int) { n + c }\n\
         }\n\
         total fn mk_add(c: Int) -> total (Int) -> Int = fn(n) { n + c }\n\
         let adder2 = mk_add(pick([10, 20], 1))\n\
         total fn use_adders(x: Int) -> Int = adder(x) + adder2(x)",
    );

    // Nearby refused: extracting a callable field or whole struct, a startup
    // closure/factory whose returned callable itself traps, or partial code
    // run while computing a closure.
    let hdr = "fn bad(x: Int) -> Int = [1][x]\n\
               fn pick(xs: Array[Int], i: Int) -> Int = xs[i]\n\
               struct Sub { n: Int, g: (Int) -> Int ! {} }\n\
               struct Cfg { n: Int, f: (Int) -> Int ! {}, sub: Sub }\n\
               let cfg = Cfg { n: 42, f: bad, sub: Sub { n: 7, g: bad } }\n";
    for bad in [
        format!("{hdr}total fn t(x: Int) -> Int = (cfg.f)(x)"),
        format!("{hdr}total fn t() -> Cfg = cfg"),
        format!("{hdr}total fn t() -> Sub = cfg.sub"),
        format!(
            "{hdr}let bad_adder = {{ let c = pick([10, 20], 1); fn(n: Int) {{ [1][n] + c }} }}\n\
             total fn t(x: Int) -> Int = bad_adder(x)"
        ),
        "fn make_bad() -> (Int) -> Int = fn(n) { [1][n] }\n\
         let g = make_bad()\n\
         total fn t(x: Int) -> Int = g(x)".to_string(),
        format!(
            "{hdr}let adder: total (Int) -> Int = {{ let c = pick([10, 20], 1); fn(n: Int) {{ n + c }} }}\n\
             total fn t(x: Int) -> Int = adder(x)"
        ),
        format!(
            "{hdr}total fn mk_add(c: Int) -> total (Int) -> Int = fn(n) {{ n + c }}\n\
             let adder2 = mk_add(pick([10, 20], 1))\n\
             total fn t(x: Int) -> Int = adder2(x)"
        ),
    ] {
        rejects(&bad, "E_TOTAL_OBLIGATION");
    }
}

#[test]
fn ensures_proves_returned_array_and_collection_domains() {
    // Single-exit bodies propagate returned container length and key
    // facts onto `result` for `ensures`.
    checks(
        "total fn mk() -> Array[Int] ensures result[0] == 1 = [1, 2]\n\
         total fn id_arr(xs: Array[Int]) -> Array[Int] requires len(xs) > 0 ensures result[0] == xs[0] = xs\n\
         total fn mk2() -> Array[Int] ensures result[1] == 2 { let ys = [1, 2]; ys }\n\
         total fn append1(xs: Array[Int], x: Int) -> Array[Int] ensures result[0] == result[0] = xs.push(x)\n\
         total fn mk_dict() -> Dict[String, Int] ensures result[\"a\"] == 1 = [\"a\": 1]",
    );

    // Nearby refused: out-of-bounds index, missing requires, early return, or `with` tail.
    for bad in [
        "total fn bad_mk() -> Array[Int] ensures result[2] == 1 = [1, 2]",
        "total fn bad_id(xs: Array[Int]) -> Array[Int] ensures result[0] == 1 = xs",
        "total fn bad_early(c: Bool) -> Array[Int] ensures result[0] == 1 { if c { return [] }; [1, 2] }",
        "total fn ignore_k(_k: total () -> Array[Int]) -> Array[Int] = []\n\
         total fn bad_with() -> Array[Int] ensures result[0] == 1 { with ignore_k(); [1, 2] }",
    ] {
        rejects(bad, "E_TOTAL_OBLIGATION");
    }
}

#[test]
fn to_int_is_proved_from_the_argument_float_interval() {
    // A `Float` value carries an interval and whether it may be `NaN`,
    // through `var`s, fields, callee `requires`, literals and arithmetic.
    checks(
        "total fn guarded_var(a: Float) -> Int { var x = a; if x > -1.0e15 and x < 1.0e15 { to_int(x) } else { 0 } }\n\
         total fn guarded_field(p: (Float, Int)) -> Int { if p.0 > -1.0e15 and p.0 < 1.0e15 { to_int(p.0) } else { 0 } }\n\
         total fn conv(x: Float) -> Int requires x > -1.0e15 and x < 1.0e15 { to_int(x) }\n\
         total fn caller() -> Int { conv(2.5) }\n\
         total fn literals() -> Int { to_int(-2.5) + to_int(to_float(3) * 2.0) }\n\
         total fn isqrt(n: Int) -> Int requires n >= 0 { to_int(sqrt(to_float(n))) }\n\
         total fn fahrenheit(c: Int) -> Int requires c >= -1000 and c <= 1000 = to_int(to_float(c) * 1.8 + 32.0)\n\
         total fn recip(x: Float) -> Int { if x >= 1.0 and x <= 2.0 { to_int(1.0 / x) } else { 0 } }\n\
         total fn edge(x: Float) -> Int { if x >= -9223372036854775808.0 and x < 9223372036854775808.0 { to_int(x) } else { 0 } }",
    );
    for bad in [
        // `NaN` sorts last, so a lower bound alone does not exclude it.
        "total fn f(x: Float) -> Int { if x >= -10.0 { to_int(x) } else { 0 } }",
        // The guard held for the old value.
        "total fn f(a: Float) -> Int { var x = 1.0; if x > -10.0 and x < 10.0 { x = a; to_int(x) } else { 0 } }",
        "struct P { x: Float }\n\
         total fn f(a: Float) -> Int { var p = P { x: 1.0 }; if p.x < 10.0 and p.x > -10.0 { p = P { x: a }; to_int(p.x) } else { 0 } }",
        // `sqrt` of a negative number is `NaN`.
        "total fn f(x: Float) -> Int { if x >= -1.0 and x <= 4.0 { to_int(sqrt(x)) } else { 0 } }",
        // `x >= 0.0` admits `-0.0`, and `1.0 / -0.0` is `-inf`.
        "total fn f(x: Float) -> Int { if x >= 0.0 and x <= 1.0 { to_int(1.0 / x) } else { 0 } }",
        // `inf * 0.0` is `NaN`; `1e308 + 1e308` is `inf`.
        "total fn f(x: Float) -> Int { if x >= 0.0 and x <= 1.0 { to_int(x * (1.0 / 0.0) * 0.0) } else { 0 } }",
        "total fn f(x: Float, y: Float) -> Int { if x >= 0.0 and y >= 0.0 and x <= 1.0e308 and y <= 1.0e308 { to_int(x + y) } else { 0 } }",
        // 2^63 itself, and products that round up to it, do not fit.
        "total fn f(x: Float) -> Int { if x >= 0.0 and x <= 9223372036854775808.0 { to_int(x) } else { 0 } }",
        "total fn f(x: Float) -> Int { if x >= 0.0 and x < 9223372036854775808.0 { to_int(x * 1.0000000000000002) } else { 0 } }",
        "total fn f(n: Int) -> Int requires n >= 0 = to_int(to_float(n))",
        // The caller passes a value the callee's `requires` may not hold for.
        "total fn conv(x: Float) -> Int requires x > -1.0e15 and x < 1.0e15 { to_int(x) }\n\
         total fn f(y: Float) -> Int { if y >= 0.0 { conv(y) } else { 0 } }",
    ] {
        rejects(bad, "E_TOTAL_OBLIGATION");
    }
}

#[test]
fn to_int_proves_immutable_aliases_named_bounds_and_linear_to_float() {
    // `to_int` accepts immutable aliases, named bound constants, and
    // bounded linear expressions inside `to_float(...)`.
    checks(
        "total fn alias_after_guard(x: Float) -> Int {\n\
           if x >= -10.0 and x <= 10.0 {\n\
             let y = x\n\
             let z = y\n\
             to_int(z)\n\
           } else { 0 }\n\
         }\n\
         total fn alias_before_guard(x: Float) -> Int {\n\
           let y = x\n\
           if x >= -10.0 and x <= 10.0 { to_int(y) } else { 0 }\n\
         }\n\
         total fn named_bounds(x: Float) -> Int {\n\
           let lo = -10.0\n\
           let hi = 10.0\n\
           if x >= lo and x <= hi { to_int(x) } else { 0 }\n\
         }\n\
         total fn to_float_expr(n: Int) -> Int requires n >= -100 and n <= 100 = to_int(to_float(n + 1))\n\
         total fn to_float_pipe(n: Int) -> Int requires n >= -100 and n <= 100 = (n - 1) |> to_float |> to_int",
    );

    // Nearby refused: mutable bound var, i64::MAX rounding to 2^63, one-sided bound,
    // or stale mutable `var` inside `let f = to_float(n + 1)`.
    for bad in [
        "total fn bad_mut_bound(x: Float) -> Int {\n  var lo = -10.0\n  lo = -1.0e300\n  if x >= lo and x <= 10.0 { to_int(x) } else { 0 }\n}",
        "total fn bad_hi(n: Int) -> Int requires n >= 0 and n <= 9223372036854775806 = to_int(to_float(n + 1))",
        "total fn bad_one_sided(x: Float) -> Int {\n  if x >= -10.0 { let y = x; to_int(y) } else { 0 }\n}",
        "total fn bad_stale_linear() -> Int {\n  var n = 9223372036854775806\n  let f = to_float(n + 1)\n  n = 0\n  to_int(f)\n}",
    ] {
        rejects(bad, "E_TOTAL_OBLIGATION");
    }
}

#[test]
fn shared_new_accepts_data_bound_in_total_fn_while_swap_refuses() {
    // `Data[a]` rules out closures/continuations for `shared::new`,
    // whereas `shared::swap` must still refuse `Data[a]` (since `Shared[Int]`
    // satisfies `Data` and can form a cycle).
    checks(
        "total fn mk(x: a) -> Shared[a] ! Sync where Data[a], Send[a] = shared::new(x)\n\
         total fn mk_arr(xs: Array[a]) -> Shared[Array[a]] ! Sync where Data[a], Send[a] = shared::new(xs)\n\
         total fn mk_comp(xs: Array[a]) -> Shared[Array[a]] ! Sync where Data[Array[a]], Send[Array[a]] = shared::new(xs)\n\
         total fn mk_local(x: a) -> Shared[a] ! Sync where Data[a], Send[a] {\n\
           total fn inner() -> Shared[a] ! Sync = shared::new(x)\n\
           inner()\n\
         }",
    );

    // Nearby refused: `shared::swap` under `Data[a]`, or `shared::new` without `Data[a]`.
    for bad in [
        "total fn bad_swap(s: Shared[a], x: a) -> a ! Sync where Data[a], Send[a] = shared::swap(s, x)",
        "total fn bad_no_data(x: a) -> Shared[a] ! Sync where Send[a] = shared::new(x)",
    ] {
        rejects(bad, "E_TOTAL_OBLIGATION");
    }
}

#[test]
fn local_fn_static_contracts_and_domain_traps_seed_captured_vars() {
    // `static_contracts` and `domain_traps` must seed captured
    // outer `var`s in `Env` so branch/loop/call invalidation drops stale facts.
    checks(
        "fn main() {\n\
           var xs = [1]\n\
           fn f_if(c: Bool) -> Int ensures result == 0 {\n\
             if len(xs) > 0 {\n\
               if c { xs = [] }\n\
               if len(xs) == 0 { 0 } else { 1 }\n\
             } else { 1 }\n\
           }\n\
           fn clear() { xs = [] }\n\
           fn f_call() -> Int ensures result == 0 {\n\
             if len(xs) > 0 {\n\
               clear()\n\
               if len(xs) == 0 { 0 } else { 1 }\n\
             } else { 1 }\n\
           }\n\
           var d = 1\n\
           fn f_for() -> Int ensures result == 0 {\n\
             if d != 0 {\n\
               for _ in range(0, 1) { d = 0 }\n\
               if d == 0 { 0 } else { 1 }\n\
             } else { 1 }\n\
           }\n\
           let _ = f_if(true) + f_call() + f_for()\n\
         }",
    );

    // Nearby refused: truly unsatisfiable `ensures` on a local `fn`, and unsafe
    // access after conditional mutation in a local `total fn`.
    rejects(
        "fn main() {\n\
           var xs = [1]\n\
           fn bad() -> Int ensures result == 0 {\n\
             if len(xs) > 0 { 1 } else { 1 }\n\
           }\n\
           let _ = bad()\n\
         }",
        "E_CONTRACT_FAILS",
    );
    rejects(
        "total fn boom(c: Bool) -> Int {\n\
           var xs = [1]\n\
           total fn helper() -> Int {\n\
             if len(xs) > 0 {\n\
               if c { xs = [] }\n\
               xs[0]\n\
             } else { 0 }\n\
           }\n\
           helper()\n\
         }",
        "E_TOTAL_OBLIGATION",
    );
}

#[test]
fn struct_field_and_tuple_projection_paths_prove_domains() {
    // Guards, loops, `requires`, callee preconditions, `decreases`, `let`
    // aliases, `to_int`, `str::slice`/`split`, `Dict` keys, and constructed
    // tuple/struct `ensures` all track pure projection paths `s.f1.f2` / `r.0`.
    let ok_src = r#"
struct Boxed { items: Array[Int], other: Array[Int] }
struct Stats { total_ms: Int, total: Int }
struct UF { parent: Array[Int], rank: Array[Int] }
struct Rat { num: Int, den: Int }
struct Bag { m: Dict[String, Int], k: String, text: String, sep: String, f: Float }

total fn get_or_zero(s: Boxed, idx: Int) -> Int {
  if idx >= 0 and idx < len(s.items) { s.items[idx] } else { 0 }
}

total fn sum_via_indices(s: Boxed) -> Int {
  var acc = 0
  for i in s.items.indices() { acc += s.items[i] }
  acc
}

total fn sum_via_range(s: Boxed) -> Int {
  var acc = 0
  for i in range(0, len(s.items)) { acc += s.items[i] }
  acc
}

total fn early_return_div(s: Stats) -> Int {
  if s.total <= 0 { return 0 }
  s.total_ms % s.total
}

total fn avg_ms(ms: Int, count: Int) -> Int requires count > 0 = ms % count

total fn call_with_field(s: Stats) -> Int {
  if s.total > 0 { avg_ms(s.total_ms, s.total) } else { 0 }
}

total fn stack_peek(s: Boxed) -> Int requires len(s.items) > 0 {
  let xs = s.items
  xs[len(xs) - 1]
}

total fn uf_leaf(uf: UF, x: Int) -> Int
  requires 0 <= x and x < len(uf.parent)
= uf.parent[x]

total fn uf_caller(uf: UF, x: Int) -> Int
  requires 0 <= x and x < len(uf.parent)
= uf_leaf(uf, x)

total fn dict_str_float_fields(b: Bag) -> Int {
  let v = if b.m.contains(b.k) { b.m[b.k] } else { 0 }
  let sl = if 0 < str::char_len(b.text) { str::slice(b.text, 0, 1) } else { "" }
  let sp = if len(b.sep) > 0 { len(str::split(sl, b.sep)) } else { 0 }
  let fi = if b.f >= -10.0 and b.f <= 10.0 { to_int(b.f) } else { 0 }
  v + sp + fi
}

total fn walk_items(s: Boxed, i: Int) -> Int
  requires 0 <= i and i <= len(s.items)
  decreases len(s.items) - i
{
  if i == len(s.items) { 0 } else { s.items[i] + walk_items(s, i + 1) }
}

total fn mk_tup(a: Int) -> (Int, Int)
  ensures result.0 > 0 and a % result.0 == 0
= (1, 0)

total fn rat_neg(x: Rat) -> Rat
  requires x.den > 0
  ensures result.den > 0
= Rat { num: -x.num, den: x.den }

total fn id_boxed(s: Boxed) -> Boxed
  requires len(s.items) > 0
  ensures result.items[0] == s.items[0]
= s

fn main() -> Int {
  let b = Boxed { items: [10, 20], other: [1] }
  let st = Stats { total_ms: 10, total: 3 }
  let uf = UF { parent: [0, 1], rank: [0, 0] }
  let r = rat_neg(Rat { num: 3, den: 4 })
  let t = mk_tup(6)
  get_or_zero(b, 1) + sum_via_indices(b) + sum_via_range(b) + early_return_div(st) +
    call_with_field(st) + stack_peek(b) + uf_caller(uf, 1) + walk_items(b, 0) +
    id_boxed(b).items[0] + r.den + t.0
}
"#;
    let c = checks(ok_src);
    assert_eq!(
        c.contracts
            .iter()
            .find(|r| r.fn_name == "rat_neg" && r.kind == ker::ast::ContractKind::Ensures)
            .expect("rat_neg ensures")
            .status,
        ContractStatus::Proved,
        "rat_neg ensures result.den > 0 should be statically proved"
    );
    for verify in [false, true] {
        let p = ker::lower::lower_program_with(&c, false, verify).unwrap();
        ker::eval::run_main_with(&p, &mut ker::eval::CaptureHost::default()).unwrap();
    }

    // Handler clause mutable struct state: guarded field read works, mutation drops it.
    checks(
        "struct Boxed { items: Array[Int] }\n\
         effect E { ctl op() -> Int }\n\
         total fn ok() -> Int {\n\
           handle { E::op() } state s = (Boxed { items: [1] }) {\n\
             op() => { if len(s.items) > 0 { resume(s.items[0]) } else { resume(0) } }\n\
           }\n\
         }",
    );
    rejects(
        "struct Boxed { items: Array[Int] }\n\
         effect E { ctl op() -> Int }\n\
         total fn bad(c: Bool) -> Int {\n\
           handle { E::op() } state s = (Boxed { items: [1] }) {\n\
             op() => {\n\
               if len(s.items) > 0 {\n\
                 if c { s = Boxed { items: [] } }\n\
                 resume(s.items[0])\n\
               } else { resume(0) }\n\
             }\n\
           }\n\
         }",
        "E_TOTAL_OBLIGATION",
    );

    // Nearby programs that MUST still be refused (`E_TOTAL_OBLIGATION`):
    let hdr = "struct Boxed { items: Array[Int], other: Array[Int] }\n\
               total fn mk_box() -> Boxed = Boxed { items: [1], other: [] }\n";
    for bad in [
        // Whole reassignment of `var s` drops field facts.
        format!(
            "{hdr}total fn bad(c: Bool) -> Int {{\n\
               var s = Boxed {{ items: [1, 2], other: [] }}\n\
               if 0 < len(s.items) {{\n\
                 if c {{ s = Boxed {{ items: [], other: [] }} }}\n\
                 s.items[0]\n\
               }} else {{ 0 }}\n\
             }}"
        ),
        // Field assignment `s.items = []` drops facts on `s.items`.
        format!(
            "{hdr}total fn bad() -> Int {{\n\
               var s = Boxed {{ items: [1, 2], other: [] }}\n\
               if 0 < len(s.items) {{ s.items = []; s.items[0] }} else {{ 0 }}\n\
             }}"
        ),
        // Subexpression mutation inside index operand (`s.items[{ s = ...; 0 }]`).
        format!(
            "{hdr}total fn bad() -> Int {{\n\
               var s = Boxed {{ items: [1, 2], other: [] }}\n\
               if 0 < len(s.items) {{ s.items[{{ s = Boxed {{ items: [], other: [] }}; 0 }}] }} else {{ 0 }}\n\
             }}"
        ),
        // Loop mutating `s` invalidates `for i in s.items.indices()`.
        format!(
            "{hdr}total fn bad() -> Int {{\n\
               var s = Boxed {{ items: [1, 2], other: [] }}\n\
               var acc = 0\n\
               for i in s.items.indices() {{\n\
                 s = Boxed {{ items: [], other: [] }}\n\
                 acc += s.items[i]\n\
               }}\n\
               acc\n\
             }}"
        ),
        // Wrong field guarded (`s.other` vs `s.items`).
        format!(
            "{hdr}total fn bad(s: Boxed, idx: Int) -> Int {{\n\
               if idx >= 0 and idx < len(s.other) {{ s.items[idx] }} else {{ 0 }}\n\
             }}"
        ),
        // Off-by-one guard (`idx <= len(s.items)`).
        format!(
            "{hdr}total fn bad(s: Boxed, idx: Int) -> Int {{\n\
               if idx >= 0 and idx <= len(s.items) {{ s.items[idx] }} else {{ 0 }}\n\
             }}"
        ),
        // Non-path base (`mk_box().items[idx]`) must stay refused.
        format!(
            "{hdr}total fn bad(idx: Int) -> Int {{\n\
               if idx >= 0 and idx < len(mk_box().items) {{ mk_box().items[idx] }} else {{ 0 }}\n\
             }}"
        ),
        // Tuple `ensures` dividing by the zero field (`result.1`), or sibling mutation in tuple literal.
        "total fn bad_tup(a: Int) -> (Int, Int) ensures a % result.1 == 0 = (1, 0)".to_string(),
        "total fn bad_sibling(a: Int) -> (Int, Int) ensures a % result.0 == 0 {\n\
           var x = 1\n\
           (x, { x = 0; 1 })\n\
         }".to_string(),
    ] {
        rejects(&bad, "E_TOTAL_OBLIGATION");
    }

    // Hint for non-path base (`mk_box().items[idx]`) should suggest binding a local `let`.
    let non_path = format!(
        "{hdr}total fn bad(idx: Int) -> Int {{\n\
           if idx >= 0 and idx < len(mk_box().items) {{ mk_box().items[idx] }} else {{ 0 }}\n\
         }}"
    );
    let c = driver::check_str("audit.ker", &non_path);
    let diag = c.errors().find(|d| d.code == "E_TOTAL_OBLIGATION").expect("E_TOTAL_OBLIGATION");
    assert!(
        diag.hint.as_deref().is_some_and(|h| h.contains("let xs =")),
        "expected non-path hint to suggest binding a local `let`, got: {:?}",
        diag.hint
    );
}

#[test]
fn dict_builtin_index_and_set_at_track_ord_impls() {
    // Built-in Index/IndexSet on Dict/SortedDict dispatch into
    // Ord[K]::cmp, so recursion cycles through it (E_DIVERGENCE) are tracked.
    for bad in [
        "type Bad = B\n\
         impl Ord[Bad] {\n\
           total fn cmp(self: Bad, other: Bad) -> Ordering {\n\
             let d: Dict[Bad, Int] = [:]\n\
             let _ = d.set_at(self, 1).set_at(other, 2)\n\
             Equal\n\
           }\n\
         }",
        "type Bad = B\n\
         impl Ord[Bad] {\n\
           total fn cmp(self: Bad, other: Bad) -> Ordering {\n\
             let d: SortedDict[Bad, Int] = sorted_dict::empty()\n\
             let _ = d.set_at(self, 1).set_at(other, 2)\n\
             Equal\n\
           }\n\
         }",
        "type Bad = B\n\
         impl Ord[Bad] {\n\
           total fn cmp(self: Bad, other: Bad) -> Ordering {\n\
             let d: Dict[Bad, Int] = [:]\n\
             let _ = d.has(other)\n\
             Equal\n\
           }\n\
         }",
        "type Bad = B\n\
         impl Ord[Bad] {\n\
           total fn cmp(self: Bad, other: Bad) -> Ordering {\n\
             var d: Dict[Bad, Int] = [:]\n\
             d[self] = 1\n\
             d[other] = 2\n\
             Equal\n\
           }\n\
         }",
    ] {
        rejects(bad, "E_DIVERGENCE");
    }
    // Positive control: a total non-recursive Ord works.
    checks(
        "struct Good { n: Int }\n\
         impl Ord[Good] { total fn cmp(self: Good, other: Good) -> Ordering { cmp(self.n, other.n) } }\n\
         total fn ok(d: Dict[Good, Int], k: Good) -> Dict[Good, Int] { d.set_at(k, 2) }",
    );
}

#[test]
fn fin_and_dynfin_format_specifiers_use_int_kind() {
    // `Fin[n]` and runtime `DynFin` lower to `IrType::Int`
    // and format as integers at runtime, so `:s` must be refused
    // while integer specs (`:04d`, `:x`) are accepted.
    rejects("fn boom(i: Fin[5]) -> String { \"{i:s}\" }", "E_FORMAT_SPEC");
    let c = checks(
        "total fn ok(i: Fin[5]) -> String { \"{i:04d} {i:x}\" }\n\
         fn main() -> String { ok(0) }",
    );
    let p = ker::lower::lower_program_with(&c, false, false).unwrap();
    let mut host = ker::eval::CaptureHost::default();
    let out = ker::eval::run_main_with(&p, &mut host).unwrap();
    assert_eq!(out.value, "\"0000 0\"");
}

#[test]
fn array_set_at_preserves_length_for_bindings_reassignments_and_ensures() {
    // Built-in `Array::set_at` preserves
    // array length across `let` bindings, self-reassignments, and `ensures`.
    checks(
        "total fn ok_chain(xs: Array[Int], i: Int) -> Array[Int] requires 0 <= i and i < len(xs) {\n\
           let a = xs.set_at(i, 99)\n\
           a.set_at(i, 100)\n\
         }\n\
         total fn ok_read(xs: Array[Int], i: Int) -> Int requires 0 <= i and i < len(xs) {\n\
           let a = set_at(xs, i, 99)\n\
           let b = a |> set_at(i, 100)\n\
           b[i]\n\
         }\n\
         total fn ok_self(xs: Array[Int], i: Int) -> Array[Int] requires 0 <= i and i < len(xs) {\n\
           var a = xs\n\
           a = a.set_at(i, 99)\n\
           a.set_at(i, 100)\n\
         }\n\
         total fn ok_ensures(xs: Array[Int], i: Int) -> Array[Int]\n\
           requires 0 <= i and i < len(xs)\n\
           ensures result[i] == result[i]\n\
         = xs.set_at(i, 99)",
    );

    // Negative controls: out-of-bounds read, stale receiver mutated by argument,
    // and custom `IndexSet` (which may change `len`) must all still be refused.
    for bad in [
        "total fn bad_oob(xs: Array[Int], i: Int) -> Int requires 0 <= i and i < len(xs) {\n\
           let a = xs.set_at(i, 99)\n\
           a[len(xs)]\n\
         }",
        "total fn bad_stale() -> Int {\n\
           var xs = [1]\n\
           let a = xs.set_at({ xs = [1, 2, 3]; 0 }, 99)\n\
           a[2]\n\
         }",
        "total fn bad_self_stale() -> Int {\n\
           var a = [1, 2]\n\
           a = a.set_at({ a = [1, 2, 3, 4]; 0 }, 99)\n\
           a[3]\n\
         }",
        "struct C { xs: Array[Int] }\n\
         impl Len[C] { total fn len(self: C) -> Int { len(self.xs) } }\n\
         impl Index[C] {\n\
           type Key = Int\n\
           type Val = Int\n\
           total fn index(self: C, k: Int) -> Int { 0 }\n\
           total fn has(self: C, k: Int) -> Bool { true }\n\
         }\n\
         impl IndexSet[C] {\n\
           total fn set_at(self: C, k: Int, v: Int) -> C { C { xs: [] } }\n\
         }\n\
         total fn bad_custom(c: C, xs: Array[Int]) -> Int requires len(c) == len(xs) and len(c) > 0 {\n\
           let c2 = c.set_at(0, 1)\n\
           xs[len(c2) - 1]\n\
         }",
    ] {
        rejects(bad, "E_TOTAL_OBLIGATION");
    }
}

#[test]
fn a_tail_that_changes_its_receiver_proves_nothing_about_result() {
    // `result` is bound to the tail as a `let` is: when an argument of the
    // tail reassigns the receiver, nothing known about the receiver after
    // that assignment holds for `result`.
    for src in [
        "total fn boom() -> Array[Int] ensures len(result) == 5 {\n\
           var a = [1]\n\
           a.push({ a = [1, 2, 3, 4]; 0 })\n\
         }",
        "fn boom() -> Array[Int] ensures len(result) == 4 {\n\
           var a = [1]\n\
           a.set_at(0, { a = [1, 2, 3, 4]; 0 })\n\
         }",
        "total fn boom() -> Dict[Int, Int] ensures result.contains(1) {\n\
           var d: Dict[Int, Int] = [:]\n\
           d.insert(2, { d = [1: 1]; 0 })\n\
         }",
        "total fn boom() -> Dict[Int, Int] ensures result.contains(1) {\n\
           var d: Dict[Int, Int] = [:]\n\
           d.insert({ d = [1: 1]; 2 }, 0)\n\
         }",
        "total fn boom() -> Dict[Int, Int] ensures result.contains(1) {\n\
           var d: Dict[Int, Int] = [:]\n\
           d |> dict::insert(2, { d = [1: 1]; 0 })\n\
         }",
        "struct S { d: Dict[Int, Int] }\n\
         total fn boom() -> Dict[Int, Int] ensures result.contains(1) {\n\
           var s = S { d: [:] }\n\
           let s2 = S { d: [1: 1] }\n\
           s.d.insert(2, { s = s2; 0 })\n\
         }",
    ] {
        let c = checks(src);
        let statuses: Vec<ContractStatus> = c.contracts.iter().map(|r| r.status).collect();
        assert!(
            statuses.iter().all(|s| *s != ContractStatus::Proved),
            "false ensures must not be proved:\n{src}\nstatuses: {statuses:?}"
        );
    }
    // Positive control: unmutated receiver still proves `ensures result.contains(1)`.
    let ok = checks(
        "total fn good() -> Dict[Int, Int] ensures result.contains(1) {\n\
           var d: Dict[Int, Int] = [1: 1]\n\
           d.insert(2, 0)\n\
         }",
    );
    assert!(ok.contracts.iter().any(|r| r.status == ContractStatus::Proved));
}

#[test]
fn top_level_let_cannot_smuggle_partial_fn_via_callback_with_or_handle() {
    // Callbacks, `with`, `handle`/effects, and local `fn`s
    // in a top-level `let` initializer must not smuggle a partial function into
    // a callable binding called by a `total fn`.
    for bad in [
        // Non-fn-returning callback smuggling into a local `var`.
        "fn bad(x: Int) -> Int = [1][x]\n\
         fn give(cb: (total (Int) -> Int) -> Unit ! e) -> Unit ! e = cb(bad)\n\
         let f: total (Int) -> Int = {\n\
           var s: total (Int) -> Int = fn(x) { x }\n\
           give(fn(h) { s = h })\n\
           s\n\
         }\n\
         total fn boom() -> Int = f(5)",
        // `with` smuggling with Unit return.
        "fn bad(x: Int) -> Int = [1][x]\n\
         fn give(cb: (total (Int) -> Int) -> Unit ! e) -> Unit ! e = cb(bad)\n\
         let f: total (Int) -> Int = {\n\
           var s: total (Int) -> Int = fn(x) { x }\n\
           { with h <- give(); s = h }\n\
           s\n\
         }\n\
         total fn boom() -> Int = f(5)",
        // Effect / `handle` smuggling with zero `var`s and zero callbacks.
        "effect Put { ctl put(h: total (Int) -> Int) -> Unit }\n\
         fn bad(x: Int) -> Int = [1][x]\n\
         fn send_bad() -> Int ! Put { put(bad); 0 }\n\
         let f: total (Int) -> Int = handle send_bad() {\n\
           put(h) => h,\n\
           return(_) => fn(x) { x },\n\
         }\n\
         total fn boom() -> Int = f(5)",
        // Local `fn` capturing a `var` holding a callable.
        "fn bad(x: Int) -> Int = [1][x]\n\
         let f: total (Int) -> Int = {\n\
           var s: total (Int) -> Int = fn(x) { x }\n\
           fn write() -> Unit { s = bad }\n\
           write()\n\
           s\n\
         }\n\
         total fn boom() -> Int = f(5)",
    ] {
        rejects(bad, "E_TOTAL_OBLIGATION");
    }
}

#[test]
fn default_divergence_and_o1_contracts_walk_all_dispatch_sites() {
    // Trait default divergence must follow indexed assignment, string
    // interpolation and compound-assignment dispatches.
    for bad in [
        // Custom `IndexSet` via `b[0] = 1`.
        "struct Box[a] { v: a }\n\
         trait LoopT[a] {\n\
           total fn g(self: a) -> Int {\n\
             var b = Box { v: self }\n\
             if b.has(0) { b[0] = 1 }\n\
             0\n\
           }\n\
         }\n\
         type X = X\n\
         impl LoopT[X] {}\n\
         impl Index[Box[a]] where LoopT[a] {\n\
           type Key = Int\n\
           type Val = Int\n\
           total fn index(self: Box[a], k: Int) -> Int { 0 }\n\
           total fn has(self: Box[a], k: Int) -> Bool { true }\n\
         }\n\
         impl IndexSet[Box[a]] where LoopT[a] {\n\
           total fn set_at(self: Box[a], k: Int, v: Int) -> Box[a] { let _ = self.v.g(); self }\n\
         }\n\
         total fn boom() -> Int { X.g() }",
        // Dict `Ord` via `m[Box { v: self }] = 1`.
        "struct Box[a] { v: a }\n\
         trait LoopT[a] {\n\
           total fn g(self: a) -> Int {\n\
             var m: Dict[Box[a], Int] = [:]\n\
             m[Box { v: self }] = 1\n\
             m[Box { v: self }] = 2\n\
             0\n\
           }\n\
         }\n\
         type X = X\n\
         impl LoopT[X] {}\n\
         impl Ord[Box[a]] where LoopT[a] {\n\
           total fn cmp(self: Box[a], other: Box[a]) -> Ordering { let _ = self.v.g(); Equal }\n\
         }\n\
         total fn boom() -> Int { X.g() }",
        // String interpolation via `"{b}"`.
        "struct Box[a] { v: a }\n\
         trait LoopT[a] {\n\
           total fn g(self: a) -> Int {\n\
             let b = Box { v: self }\n\
             let _ = \"{b}\"\n\
             0\n\
           }\n\
         }\n\
         type X = X\n\
         impl LoopT[X] {}\n\
         impl Display[Box[a]] where LoopT[a] {\n\
           total fn display(self: Box[a]) -> String { let _ = self.v.g(); \"\" }\n\
         }\n\
         total fn boom() -> Int { X.g() }",
        // Compound assignment `b += ...` (`Stmt::Assign` `target.id`).
        "struct Box[a] { v: a }\n\
         trait LoopT[a] {\n\
           total fn g(self: a) -> Int {\n\
             var b = Box { v: self }\n\
             b += Box { v: self }\n\
             0\n\
           }\n\
         }\n\
         type X = X\n\
         impl LoopT[X] {}\n\
         impl Add[Box[a]] where LoopT[a] {\n\
           total fn add(self: Box[a], o: Box[a]) -> Box[a] { let _ = self.v.g(); self }\n\
         }\n\
         total fn boom() -> Int { X.g() }",
    ] {
        rejects(bad, "E_NOT_TOTAL");
    }

    // Ordinary contracts must reject O(n) / recursive
    // compound-assignment operator dispatches (`target.id`) both directly and
    // transitively.
    for bad in [
        "type S = S\n\
         impl Add[S] {\n\
           total fn add(self: S, o: S) -> S {\n\
             var k = 0\n\
             for i in range(0, 10) { k = k + i }\n\
             S\n\
           }\n\
         }\n\
         fn ok(n: Int) -> Int requires ({ var s = S; s += S; true }) { n }",
        "type S = S\n\
         impl Add[S] {\n\
           total fn add(self: S, o: S) -> S {\n\
             var k = 0\n\
             for i in range(0, 10) { k = k + i }\n\
             S\n\
           }\n\
         }\n\
         fn helper() -> Bool { var s = S; s += S; true }\n\
         fn ok(n: Int) -> Int requires helper() { n }",
    ] {
        rejects(bad, "E_RECURSIVE_CONTRACT");
    }
    // Self-recursive contract via compound assignment (`contract_recursion` uses the same walk).
    rejects(
        "type S = S\n\
         impl Add[S] {\n\
           total fn add(self: S, o: S) -> S requires ({ var s = S; s += S; true }) { S }\n\
         }",
        "E_IMPURE_CONTRACT",
    );
}

#[test]
fn polymorphic_from_int_and_from_float_in_contracts_are_not_erased() {
    // Polymorphic `FromInt[a]` / `FromFloat[a]` literals
    // dispatch via `u.poly` and may trap inside a user impl, so contracts that
    // evaluate them must not be marked `Proved` and erased.
    for src in [
        "struct Boom { n: Int }\n\
         impl FromInt[Boom] {\n\
           total fn from_int(n: Int) -> Boom ensures result.n > 100 { Boom { n } }\n\
         }\n\
         fn f(x: a) -> Int where FromInt[a] ensures ({ let _: a = 1; true }) { 0 }",
        "struct Boom { x: Float }\n\
         impl FromFloat[Boom] {\n\
           total fn from_float(x: Float) -> Boom ensures result.x > 100.0 { Boom { x } }\n\
         }\n\
         fn f(x: a) -> Int where FromFloat[a] ensures ({ let _: a = 1.0; true }) { 0 }",
        "struct Boom { n: Int }\n\
         impl FromInt[Boom] {\n\
           total fn from_int(n: Int) -> Boom { Boom { n: 9223372036854775807 + n } }\n\
         }\n\
         fn f(x: a) -> Int where FromInt[a] requires ({ let _: a = 1; true }) { 0 }",
    ] {
        let c = checks(src);
        assert!(
            c.contracts.iter().all(|r| r.fn_name != "f" || r.status != ContractStatus::Proved),
            "polymorphic literal contract must not be proved:\n{src}"
        );
    }
    // Positive control: concrete `Float` literal (`FromInt[Float]` is built-in) still proves.
    let ok = checks("fn f() -> Int ensures ({ let _: Float = 1; true }) { 0 }");
    assert!(ok.contracts.iter().any(|r| r.fn_name == "f" && r.status == ContractStatus::Proved));
}

#[test]
fn large_struct_calls_ensures_and_alias_chains_check_fast_without_losing_proofs() {
    // 60-field structs with repeated calls,
    // multiple `ensures`, and alias chains must check well under 1s while
    // keeping all unary and relational field proofs intact.
    let fields: String = (0..60).map(|i| format!("f{i}: Int")).collect::<Vec<_>>().join(", ");
    let struct_def = format!("struct Big {{ {fields} }}\n");
    let gt0: String = (0..60).map(|i| format!("s.f{i} > 0")).collect::<Vec<_>>().join(" and ");
    let two_sided: String = (0..60).map(|i| format!("s.f{i} > 0 and s.f{i} < 100")).collect::<Vec<_>>().join(" and ");

    // 20 calls on a 60-field struct (two-sided bounds too).
    let calls: String = (0..20).map(|_| "  let _ = helper(s)\n").collect();
    let many_calls = format!(
        "{struct_def}\
         total fn helper(s: Big) -> Int requires s.f0 > 0 and s.f59 < 100 = s.f0\n\
         total fn caller(s: Big) -> Int requires {two_sided} {{\n{calls}  s.f0\n}}"
    );
    let t0 = std::time::Instant::now();
    checks(&many_calls);
    let d3 = t0.elapsed();
    assert!(d3.as_millis() < 500, "many calls took {}ms (expected < 500ms)", d3.as_millis());

    // 15 `ensures` clauses on a 60-field struct.
    let ensures: String = (0..15).map(|i| format!("  ensures result.f{i} > 0\n")).collect();
    let many_ensures = format!(
        "{struct_def}\
         total fn id(s: Big) -> Big\n  requires {gt0}\n{ensures}= s"
    );
    let t0 = std::time::Instant::now();
    let c4 = checks(&many_ensures);
    let d4 = t0.elapsed();
    assert!(d4.as_millis() < 500, "many ensures took {}ms (expected < 500ms)", d4.as_millis());
    let proved = c4.contracts.iter().filter(|r| r.fn_name == "id" && r.status == ContractStatus::Proved).count();
    assert!(proved >= 15, "expected all 15 ensures proved, got {proved}");

    // 20 `let` aliases from a `var` 60-field struct, plus a 20-`var` chain.
    let s0_gt0 = gt0.replace("s.", "s0.");
    let let_chain: String = (1..=20).map(|i| format!("    let s{i} = s{}\n", i - 1)).collect();
    let let_aliases = format!(
        "{struct_def}\
         total fn f(a: Big) -> Int {{\n\
           var s0 = a\n\
           if {s0_gt0} {{\n{let_chain}    s20.f0\n  }} else {{ 0 }}\n\
         }}\n\
         fn g(a: Big) -> Int = f(a)"
    );
    let var_chain: String = (1..=20).map(|i| format!("    var s{i} = s{}\n", i - 1)).collect();
    let var_aliases = format!(
        "{struct_def}\
         total fn f(a: Big) -> Int {{\n\
           var s0 = a\n\
           if {s0_gt0} {{\n{var_chain}    s20.f0\n  }} else {{ 0 }}\n\
         }}"
    );
    for (label, src) in [("let aliases", &let_aliases), ("var aliases", &var_aliases)] {
        let t0 = std::time::Instant::now();
        checks(src);
        let dt = t0.elapsed();
        assert!(dt.as_millis() < 500, "{label} took {}ms (expected < 500ms)", dt.as_millis());
    }

    // Proof-preservation controls: relational field proofs across calls, ensures, and aliases.
    let ctrl = checks(
        "struct Pair { a: Int, b: Int, xs: Array[Int] }\n\
         total fn need_rel(p: Pair, q: Pair) -> Int\n\
           requires p.a < p.b and p.a == q.a and len(p.xs) == len(q.xs) and len(p.xs) > 0\n\
         = p.xs[0] + int::quot(10, p.b - p.a)\n\
         total fn call_rel(p: Pair) -> Int requires p.a < p.b and len(p.xs) > 0 = need_rel(p, p)\n\
         total fn ret_rel(p: Pair) -> Pair\n\
           requires p.a > 0 and p.a < p.b\n\
           ensures result.a > 0\n\
           ensures result.a < result.b\n\
           ensures result.a == p.a\n\
         = p\n\
         total fn alias_rel(p: Pair) -> Int requires p.a > 0 and len(p.xs) > 0 {\n\
           var s0 = p\n\
           let s1 = s0\n\
           let s2 = s1\n\
           s0 = Pair { a: 0, b: 0, xs: [] }\n\
           s2.xs[0] + int::quot(10, s2.a)\n\
         }",
    );
    let proved_ret = ctrl.contracts.iter().filter(|r| r.fn_name == "ret_rel" && r.status == ContractStatus::Proved).count();
    assert!(proved_ret >= 3, "expected all 3 ensures on ret_rel proved, got {proved_ret}");
}

#[test]
fn device_compile_allows_ad_grad_and_value_and_grad_of_kernel_with_gather() {
    // `device::compile(gpu, ad::grad(gk))` and
    // `ad::value_and_grad(gk)` (direct or piped) export a `@kernel` through
    // `device::compile`, so its unproved `gather`/`scatter_add` guard applies.
    let hdr = "@kernel\n\
               total fn gk(t: Tensor[Float, (Fin[2], Fin[1])]) -> Float {\n\
                 let ix: Tensor[Int, Fin[2]] = tensor::zeros()\n\
                 let ix2 = ix + ix\n\
                 tensor::reduce_sum(tensor::gather(t, ix2))\n\
               }\n";
    for ok in [
        format!(
            "{hdr}\
             total fn run_grad() -> Array[Float] ! {{DeviceOpen, Throw[DeviceError]}} {{\n\
               with gpu <- device::open(\"reference\")\n\
               let k = device::compile(gpu, ad::grad(gk))\n\
               let t: Tensor[Float, (Fin[2], Fin[1])] = tensor::from_array([1.0, 2.0])\n\
               tensor::to_array(device::to_host(gpu, k(device::to_device(gpu, t))))\n\
             }}"
        ),
        format!(
            "{hdr}\
             total fn run_vg() -> Array[Float] ! {{DeviceOpen, Throw[DeviceError]}} {{\n\
               with gpu <- device::open(\"reference\")\n\
               let k = device::compile(gpu, ad::value_and_grad(gk))\n\
               let t: Tensor[Float, (Fin[2], Fin[1])] = tensor::from_array([1.0, 2.0])\n\
               let (_, g) = k(device::to_device(gpu, t))\n\
               tensor::to_array(device::to_host(gpu, g))\n\
             }}"
        ),
        format!(
            "{hdr}\
             total fn run_piped() -> Array[Float] ! {{DeviceOpen, Throw[DeviceError]}} {{\n\
               with gpu <- device::open(\"reference\")\n\
               let k = ad::grad(gk) |> device::compile(gpu, _)\n\
               let t: Tensor[Float, (Fin[2], Fin[1])] = tensor::from_array([1.0, 2.0])\n\
               tensor::to_array(device::to_host(gpu, k(device::to_device(gpu, t))))\n\
             }}"
        ),
        format!(
            "{hdr}\
             total fn run_piped_gpu() -> Array[Float] ! {{DeviceOpen, Throw[DeviceError]}} {{\n\
               with gpu <- device::open(\"reference\")\n\
               let k = gpu |> device::compile(_, ad::grad(gk))\n\
               let t: Tensor[Float, (Fin[2], Fin[1])] = tensor::from_array([1.0, 2.0])\n\
               tensor::to_array(device::to_host(gpu, k(device::to_device(gpu, t))))\n\
             }}"
        ),
    ] {
        checks(&ok);
    }
    // Negative control: `ad::grad(gk)` outside `device::compile` is still rejected.
    rejects(
        &format!(
            "{hdr}\
             total fn bad_cpu(t: Tensor[Float, (Fin[2], Fin[1])]) -> Tensor[Float, (Fin[2], Fin[1])] {{\n\
               ad::grad(gk)(t)\n\
             }}"
        ),
        "E_TOTAL_OBLIGATION",
    );
}

#[test]
fn array_set_at_in_for_loop_and_chains_preserves_length() {
    // `a = a.set_at(i, 0)` inside a `for` loop,
    // chained `set_at`, local-receiver `set_at`, and array-literal `set_at`
    // must preserve array length without loosening stale-mutation checks.
    let c = checks(
        "total fn zero_all(xs: Array[Int]) -> Array[Int] {\n\
           var a = xs\n\
           for i in range(0, len(xs)) {\n\
             a = a.set_at(i, 0)\n\
           }\n\
           a\n\
         }\n\
         total fn chain_local(xs: Array[Int], i: Int) -> Array[Int]\n\
           requires i >= 0 and i < len(xs)\n\
           ensures len(result) == len(xs)\n\
         {\n\
           let a = xs.set_at(i, 1)\n\
           a.set_at(i, 2)\n\
         }\n\
         total fn chain_direct(xs: Array[Int], i: Int) -> Array[Int]\n\
           requires i >= 0 and i < len(xs)\n\
           ensures len(result) == len(xs)\n\
         {\n\
           xs.set_at(i, 1).set_at(i, 2)\n\
         }\n\
         total fn lit_set_at() -> Int {\n\
           let a = [1, 2, 3].set_at(0, 99)\n\
           a[2]\n\
         }",
    );
    for fname in ["chain_local", "chain_direct"] {
        assert!(
            c.contracts.iter().any(|r| r.fn_name == fname && r.status == ContractStatus::Proved),
            "expected ensures on `{fname}` to be proved"
        );
    }
    // Negative control: mutating `a` inside a `set_at` argument in the loop must still invalidate `len(a)`.
    rejects(
        "total fn bad_loop(xs: Array[Int]) -> Array[Int] {\n\
           var a = xs\n\
           for i in range(0, len(xs)) {\n\
             a = a.set_at(i, { a = []; 0 })\n\
           }\n\
           a\n\
         }",
        "E_TOTAL_OBLIGATION",
    );
    // An indirect `summary()` trap through a polymorphic `FromInt[a]`.
    let indirect = checks(
        "type B = B\n\
         impl FromInt[B] { total fn from_int(n: Int) -> B ensures n > 9 { B } }\n\
         total fn mk(x: a) -> a where FromInt[a] { 1 }\n\
         fn f(x: a) -> Int where FromInt[a] ensures ({ let _ = mk(x); true }) { 0 }",
    );
    assert!(
        indirect.contracts.iter().all(|r| r.fn_name != "f" || r.status != ContractStatus::Proved),
        "an indirect polymorphic FromInt helper must not allow contract erasure"
    );
}

#[test]
fn o1_contract_check_walks_every_dispatch_form() {
    // `compute_non_o1` and `check_o1_contract` look at what every trait-dispatch
    // form runs: operators, interpolation, `show`, indexing (`Index::has`),
    // place assignment, compound assignment, literals, dict literals, and
    // transitive generic helpers like `ToError`. At a known type that is the
    // selected impl; through a type parameter it is the trait's declaration,
    // and these traits declare their methods `total`.
    let hdr = "type S = S\n\
               impl Add[S] { total fn add(self: S, o: S) -> S { for _ in range(0, 10) {} S } }\n\
               impl Display[S] { total fn display(self: S) -> String { for _ in range(0, 10) {} \"s\" } }\n\
               impl Show[S] { total fn show(self: S) -> String { for _ in range(0, 10) {} \"s\" } }\n\
               impl Ord[S] { total fn cmp(self: S, o: S) -> Ordering { for _ in range(0, 10) {} Equal } }\n\
               impl Index[S] {\n\
                 type Key = Int\n\
                 type Val = Int\n\
                 total fn index(self: S, k: Int) -> Int { for _ in range(0, 10) {} 0 }\n\
                 total fn has(self: S, k: Int) -> Bool { for _ in range(0, 10) {} true }\n\
               }\n\
               impl IndexSet[S] { total fn set_at(self: S, k: Int, v: Int) -> S { for _ in range(0, 10) {} S } }\n\
               impl FromInt[S] { total fn from_int(n: Int) -> S { for _ in range(0, 10) {} S } }\n\
               impl FromFloat[S] { total fn from_float(x: Float) -> S { for _ in range(0, 10) {} S } }\n\
               impl ToError[S] { total fn to_error(self: S) -> Error { for _ in range(0, 10) {} error::new(\"\") } }\n\
               total fn w(x: a) -> Int ! Throw[Error] where ToError[a] { throw(x) }\n";
    let generic = [
        "fn r_add(x: a) -> Int where Add[a] requires ({ let _ = x + x; true }) { 1 }",
        "fn r_interp(x: a) -> Int where Display[a] requires ({ let _ = \"{x}\"; true }) { 1 }",
        "fn r_show(x: a) -> Int where Show[a] requires ({ let _ = show(x); true }) { 1 }",
        "fn r_index(x: a) -> Int where Index[a, Key = Int, Val = Int] requires ({ let _ = x[0]; true }) { 1 }",
        "fn r_has(x: a) -> Int where Index[a, Key = Int, Val = Int] requires x.has(0) { 1 }",
        "fn r_place_idx(x: a) -> Int where IndexSet[a, Key = Int, Val = Int] requires ({ var v = x; v[0] = 1; true }) { 1 }",
        "fn r_compound(x: a) -> Int where Add[a] requires ({ var v = x; v += x; true }) { 1 }",
        "fn r_from_int(x: a) -> Int where FromInt[a] requires ({ let _: a = 1; true }) { 1 }",
        "fn r_from_float(x: a) -> Int where FromFloat[a] requires ({ let _: a = 1.0; true }) { 1 }",
        "fn r_dict(x: a) -> Int where Ord[a] requires ({ let _ = [x: 1, x: 2]; true }) { 1 }",
        "fn r_to_error(x: a) -> Int where ToError[a] requires ({ let _ = handle w(x) { throw(_) => 0 }; true }) { 1 }",
    ];
    for row in generic {
        checks(&format!("{hdr}{row}"));
    }
    for row in [
        "fn r_add(x: S) -> Int requires ({ let _ = x + x; true }) { 1 }",
        "fn r_interp(x: S) -> Int requires ({ let _ = \"{x}\"; true }) { 1 }",
        "fn r_show(x: S) -> Int requires ({ let _ = show(x); true }) { 1 }",
        "fn r_index(x: S) -> Int requires ({ let _ = x[0]; true }) { 1 }",
        "fn r_has(x: S) -> Int requires x.has(0) { 1 }",
        "fn r_place_idx(x: S) -> Int requires ({ var v = x; v[0] = 1; true }) { 1 }",
        "fn r_compound(x: S) -> Int requires ({ var v = x; v += x; true }) { 1 }",
        "fn r_from_int(x: S) -> Int requires ({ let _: S = 1; true }) { 1 }",
        "fn r_from_float(x: S) -> Int requires ({ let _: S = 1.0; true }) { 1 }",
        "fn r_dict(x: S) -> Int requires ({ let _ = [x: 1, x: 2]; true }) { 1 }",
        "fn r_to_error(x: S) -> Int requires ({ let _ = handle w(x) { throw(_) => 0 }; true }) { 1 }",
    ] {
        rejects(&format!("{hdr}{row}"), "E_RECURSIVE_CONTRACT");
    }
    rejects(
        &format!("{hdr}fn f() -> Int {{ total fn h() -> Bool {{ var s = S; s += S; true }} fn g() -> Int requires h() {{ 1 }} g() }}"),
        "E_RECURSIVE_CONTRACT",
    );
    // Positive control: O(1) user impls pass at a known type.
    checks(
        "type Ok = Ok\n\
         impl Add[Ok] { total fn add(self: Ok, o: Ok) -> Ok { Ok } }\n\
         fn r_ok(x: Ok) -> Int requires ({ let _ = x + x; true }) { 1 }",
    );
}

#[test]
fn exact_walks_all_dispatch_sites_and_rejects_polymorphic_and_mixed_dispatches() {
    // Concrete indexed assignment (custom `IndexSet`, `Dict` `Ord`) and
    // compound assignment inside `@exact`.
    let s05a_hdr = "type B = B\n\
                    fn fast() -> Float {\n\
                      let t: Tensor[Float, Fin[2]] = tensor::from_array([1.0, 2.0])\n\
                      tensor::reduce_sum(t)\n\
                    }\n\
                    impl Index[B] {\n\
                      type Key = Int\n\
                      type Val = Int\n\
                      total fn index(self: B, k: Int) -> Int { 0 }\n\
                      total fn has(self: B, k: Int) -> Bool { true }\n\
                    }\n\
                    impl IndexSet[B] { total fn set_at(self: B, k: Int, v: Int) -> B { let _ = fast(); self } }\n\
                    impl Ord[B] { total fn cmp(self: B, o: B) -> Ordering { let _ = fast(); Equal } }\n\
                    impl Add[B] { total fn add(self: B, o: B) -> B { let _ = fast(); self } }\n";
    for bad in [
        "@exact fn e_place_idx() -> Int { var b = B; b[0] = 1; 0 }",
        "@exact fn e_dict_place(m0: Dict[B, Int]) -> Int { var m = m0; m[B] = 2; 0 }",
        "@exact fn e_compound() -> Int { var b = B; b += B; 0 }",
    ] {
        rejects_lowered(&format!("{s05a_hdr}{bad}"), "E_EXACT_FAST_OP");
    }

    // Polymorphic `Index`, `PlaceIndex`, compound assign,
    // `For`, `Dict` literal, and `ToError` inside `@exact`.
    for bad in [
        "@exact fn e_idx(c: a) -> Int where Index[a, Key = Int, Val = Int] { c[0] }",
        "@exact fn e_pidx(c: a) -> a where IndexSet[a, Key = Int, Val = Int] { var x = c; x[0] = 1; x }",
        "@exact fn e_add(x: a) -> a where Add[a] { var v = x; v += x; v }",
        "@exact fn e_for(x: a) -> Int where Iterable[a] { for _ in x {} 0 }",
        "@exact fn e_dict(k: a) -> Dict[a, Int] where Ord[a] { [k: 1, k: 2] }",
        "@exact fn e_err(x: a) -> Int ! Throw[Error] where ToError[a] { throw(x) }",
    ] {
        rejects(bad, "E_EXACT_INDIRECT_CALL");
    }

    // Mixed concrete + polymorphic dispatches (`{(G, x)}`,
    // `show((G, x))`, `(G, x) == (G, x)`) where `u.all` is non-empty alongside `u.poly`.
    let s05c_hdr = "type G = G\n\
                    impl Show[G] { total fn show(self: G) -> String { \"g\" } }\n\
                    impl Eq[G] { total fn eq(self: G, o: G) -> Bool { true } }\n";
    for bad in [
        "@exact fn e_interp(x: a) -> String where Display[a] { \"{(G, x)}\" }",
        "@exact fn e_show(x: a) -> String where Show[a] { show((G, x)) }",
        "@exact fn e_eq(x: a) -> Bool where Eq[a] { (G, x) == (G, x) }",
    ] {
        rejects(&format!("{s05c_hdr}{bad}"), "E_EXACT_INDIRECT_CALL");
    }

    // Positive controls: concrete exact impls and built-in container ops still pass `@exact`.
    checks(
        "type G = G\n\
         impl Show[G] { total fn show(self: G) -> String { \"g\" } }\n\
         impl Eq[G] { total fn eq(self: G, o: G) -> Bool { true } }\n\
         @exact fn ok(x: Tensor[F64, Fin[2]]) -> (String, Bool, Float) {\n\
           (\"{G}\", G == G, sum(for i => x[i]))\n\
         }",
    );
}

#[test]
fn dynfin_indices_support_display_show_eq_ord_and_int_format_specifiers() {
    // `DynFin[n]` carries a phantom runtime-size skolem `n`,
    // so structural traits (`Display`, `Show`, `Eq`, `Ord`) must not require
    // `Display[n]`/`Eq[n]` and `"{i:04d}"` must work (even in `total fn` / `@exact`).
    checks(
        "total fn fmt_and_cmp(xs: Array[Float]) -> Array[Float] {\n\
           with v <- tensor::sized(xs)\n\
           let t = [i => {\n\
             let _ = \"{i:04d}\"\n\
             let _ = show(i)\n\
             if i == i and i <= i { v[i] } else { 0.0 }\n\
           }]\n\
           tensor::to_array(t)\n\
         }\n\
         @exact\n\
         total fn exact_diag(xs: Array[Float]) -> Array[Float] {\n\
           with v <- tensor::sized(xs)\n\
           let t = [i => if i == i { v[i] } else { 0.0 }]\n\
           tensor::to_array(t)\n\
         }",
    );
    // An invalid format specifier on `DynFin[n]` is refused.
    rejects(
        "fn bad_fmt(xs: Array[Float]) -> Array[Float] {\n\
           with v <- tensor::sized(xs)\n\
           let t = [i => { let _ = \"{i:.2d}\"; v[i] }]\n\
           tensor::to_array(t)\n\
         }",
        "E_FORMAT_SPEC",
    );
}

#[test]
fn to_int_proves_top_level_float_constants_and_negated_local_bounds() {
    // Top-level `let` float constants and negated local
    // float constants (`-b` where `let b = 10.0`) must discharge `to_int` range proofs.
    checks(
        "let lo: Float = -10.0\n\
         let hi: Float = 10.0\n\
         total fn top_c(x: Float) -> Int = if x >= lo and x <= hi { to_int(x) } else { 0 }\n\
         total fn neg_top(x: Float) -> Int = if x >= -hi and x <= hi { to_int(x) } else { 0 }\n\
         total fn neg_c(x: Float) -> Int {\n\
           let b = 10.0\n\
           if x >= -b and x <= b { to_int(x) } else { 0 }\n\
         }",
    );
    // Negative control: a `var` bound reassigned out of range is rejected.
    rejects(
        "total fn bad_var(x: Float) -> Int {\n\
           var b = 10.0\n\
           b = 1.0e300\n\
           if x >= -b and x <= b { to_int(x) } else { 0 }\n\
         }",
        "E_TOTAL_OBLIGATION",
    );
    // Negative control: out-of-i64-range top-level float constant must still be rejected.
    rejects(
        "let huge: Float = 1e30\n\
         total fn bad_huge(x: Float) -> Int = if x >= -huge and x <= huge { to_int(x) } else { 0 }",
        "E_TOTAL_OBLIGATION",
    );
}

#[test]
fn destructuring_non_callable_fields_of_top_level_let_allowed_in_total_fn() {
    // Destructuring only non-callable fields from a top-level
    // `let` tuple, struct, or match scrutinee does not extract any partial callable.
    checks(
        "fn bad(x: Int) -> Int = [1][x]\n\
         struct Cfg { n: Int, f: (Int) -> Int }\n\
         let p: (Int, (Int) -> Int) = (42, bad)\n\
         let cfg: Cfg = Cfg { n: 42, f: bad }\n\
         total fn ok_tuple() -> Int { let (n, _) = p; n }\n\
         total fn ok_struct() -> Int { let Cfg { n, .. } = cfg; n }\n\
         total fn ok_match() -> Int = match p { (n, _) => n }\n\
         total fn ok_discard() -> Int { let _ = p; 0 }",
    );
    // Negative controls: binding the callable field or the whole pair via `@` must still be rejected.
    let hdr = "fn bad(x: Int) -> Int = [1][x]\n\
               struct Cfg { n: Int, f: (Int) -> Int }\n\
               let p: (Int, (Int) -> Int) = (42, bad)\n\
               let cfg: Cfg = Cfg { n: 42, f: bad }\n";
    for bad in [
        "total fn bad_tuple() -> Int { let (n, f) = p; f(n) }",
        "total fn bad_as() -> Int { let (n, _) as all = p; all.1(n) }",
        "total fn bad_struct() -> Int { let Cfg { n, f } = cfg; f(n) }",
        "total fn bad_match() -> Int = match p { (0, _) => 0, (n, f) => f(n) }",
    ] {
        rejects(&format!("{hdr}{bad}"), "E_TOTAL_OBLIGATION");
    }
}

#[test]
fn a_function_valued_top_level_let_is_checked_as_total_code_throughout() {
    // A top-level `let` whose value may hold a function has its whole
    // initializer checked as `total` code when a `total fn` uses it, even
    // the parts that only run at startup.
    checks(
        "total fn inc(x: Int) -> Int = x + 1\n\
         let f1: total (Int) -> Int = {\n\
           let _ = (fn(a: Array[Int]) { if len(a) > 0 { a[0] } else { 0 } })([42])\n\
           inc\n\
         }\n\
         let f2: total (Int) -> Int = {\n\
           let _ = map([[42]], fn(a: Array[Int]) { if len(a) > 0 { a[0] } else { 0 } })\n\
           inc\n\
         }\n\
         total fn ok() -> Int = f1(1) + f2(1)",
    );
    // Refused: partial code anywhere in the initializer, escaping lambdas,
    // callbacks mutating fn-typed `var`s, and local functions capturing
    // fn-typed `var`s.
    let hdr = "fn bad(x: Int) -> Int = [1][x]\n\
               total fn inc(x: Int) -> Int = x + 1\n";
    for bad in [
        "let f: total (Int) -> Int = {\n\
           let _ = (fn(a: Array[Int]) { a[0] })([42])\n\
           inc\n\
         }\n\
         total fn caller() -> Int = f(0)",
        "let f: total (Int) -> Int = {\n\
           let _ = map([[42]], fn(a: Array[Int]) { a[0] })\n\
           inc\n\
         }\n\
         total fn caller() -> Int = f(0)",
        "let f: (Int) -> Int = (fn() { fn(x: Int) { [1][x] } })()\n\
         total fn caller() -> Int = f(0)",
        "let f: (Int) -> Int = {\n\
           var g: (Int) -> Int = inc\n\
           let _ = map([0], fn(_) { g = bad; 0 })\n\
           g\n\
         }\n\
         total fn caller() -> Int = f(0)",
        "let f: (Int) -> Int = {\n\
           var g: (Int) -> Int = inc\n\
           (fn() { g = bad })()\n\
           g\n\
         }\n\
         total fn caller() -> Int = f(0)",
        "let f: (Int) -> Int = {\n\
           var g: (Int) -> Int = inc\n\
           fn set(h: (Int) -> Int) -> Int { g = h; 0 }\n\
           let _ = set(fn(x: Int) { [1][x] })\n\
           g\n\
         }\n\
         total fn caller() -> Int = f(0)",
        "let f: (Int) -> Int = {\n\
           let fs = map([0], fn(_) { fn(x: Int) { [1][x] } })\n\
           fs[0]\n\
         }\n\
         total fn caller() -> Int = f(0)",
    ] {
        rejects(&format!("{hdr}{bad}"), "E_TOTAL_OBLIGATION");
    }
}

#[test]
fn a_result_read_before_a_change_proves_nothing_about_the_changed_variable() {
    for body in ["var x = n; x - ({ x = 10; 0 } % 1)", "var xs = [n]; len(xs) - ({ xs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; 0 } % 1)"] {
        let c = checks(&format!("fn bad(n: Int) -> Int ensures result == 10 {{ {body} }}\n"));
        assert_eq!(c.contracts.iter().find(|r| r.fn_name == "bad").unwrap().status, ContractStatus::RuntimeCheck, "{body}");
    }
}

#[test]
fn a_default_method_makes_only_its_own_callers_costly_in_contracts() {
    let hdr = "fn spin(n: Int) -> Bool { var i = 0\n  while i < n { i += 1 }\n  i > 0 }\n\
         trait P[w] { total fn add(a: w, b: w) -> w\n  fn ok(a: w) -> Bool\n  fn double(a: w) -> w { add(a, a) }\n  fn slow(a: w) -> Bool { spin(100) } }\n";
    // `ok` never runs a default method, though `P` has ones that loop or call
    // other methods of `P`.
    let cheap = format!("{hdr}impl P[Int] {{ fn add(a: Int, b: Int) -> Int = a + b\n  fn ok(a: Int) -> Bool = a >= 0 }}\n");
    for f in ["fn f(x: Int) -> Int requires ok(x) { x }", "fn f(x: Int) -> Int requires x.ok() { x }"] {
        let c = checks(&format!("{}{f}\n", cheap.replace("fn ok(a: w) -> Bool\n", "total fn ok(a: w) -> Bool\n")));
        assert!(!c.diagnostics.iter().any(|d| d.is_error()), "{f}: {:?}", c.diagnostics);
    }
    let c = checks(&format!("{}fn f(x: w) -> w where P[w] requires ok(x) {{ x }}\n", cheap.replace("fn ok(a: w) -> Bool\n", "total fn ok(a: w) -> Bool\n")));
    assert!(!c.diagnostics.iter().any(|d| d.is_error()), "{:?}", c.diagnostics);
    // One that does is refused, called either way.
    for body in ["slow(a)", "a.slow()"] {
        rejects(
            &format!("{hdr}impl P[Int] {{ fn add(a: Int, b: Int) -> Int = a + b\n  fn ok(a: Int) -> Bool = {body} }}\nfn f(x: Int) -> Int requires ok(x) {{ x }}\n"),
            "E_RECURSIVE_CONTRACT",
        );
    }
}

#[test]
fn proofs_do_not_depend_on_the_order_facts_are_stored_in() {
    // Hash order varies from run to run, so check each program several times.
    let ones = vec!["1"; 104].join(", ");
    let ints = vec!["Int"; 104].join(", ");
    let wide = format!(
        "fn take(p: ({ints})) -> Int requires p.0 > 0 and p.103 > 0 {{ p.0 }}
total fn check() -> Int {{
    let t = ({ones})
    take(t)
}}"
    );
    let params: Vec<String> = (0..=64).map(|i| format!("x{i}: Int")).collect();
    let guards: Vec<String> = (0..64).map(|i| format!("x{i} < x{}", i + 1)).collect();
    let chain = format!(
        "total fn chain({}) -> Int requires {} {{
    assert x0 < x64
    0
}}",
        params.join(", "),
        guards.join(" and ")
    );
    for _ in 0..8 {
        checks(&wide);
        checks(&chain);
    }
    rejects(&chain.replace("assert x0 < x64", "assert x0 < x0"), "E_TOTAL_OBLIGATION");
}

#[test]
fn an_immutable_alias_shares_the_facts_of_the_place_it_copies() {
    let src = "struct P { xs: Array[Int] }
total fn pick(p: P, k: Int) -> Int {
    let q = p
    let ys = q.xs
    if 0 <= k and k < len(p.xs) { ys[k] + q.xs[k] } else { 0 }
}";
    checks(src);
    checks(&src.replace("k < len(p.xs)", "k < len(ys)"));
    rejects(&src.replace("k < len(p.xs)", "k <= len(p.xs)"), "E_TOTAL_OBLIGATION");
    // A copy of a `var` is not the `var`: assigning the `var` keeps the copy.
    rejects(
        "total fn f(xs: Array[Int]) -> Int {
    var v = xs
    let a = v
    if len(a) > 0 { v = []; v[0] } else { 0 }
}",
        "E_TOTAL_OBLIGATION",
    );
    checks(
        "total fn f(xs: Array[Int]) -> Int {
    var v = xs
    let a = v
    if len(a) > 0 { v = []; a[0] } else { 0 }
}",
    );
}

#[test]
fn an_impl_method_cannot_add_a_precondition_to_its_trait_method() {
    let user = "trait Shape[a] { fn scaled(x: a, k: Int) -> Int }
struct Sq { side: Int }
impl Shape[Sq] { fn scaled(x: Sq, k: Int) -> Int requires k > 0 { x.side * k } }
fn main() { let _ = scaled(Sq { side: 2 }, 3) }";
    rejects(user, "E_IMPL_REQUIRES");
    checks(&user.replace("requires k > 0 ", ""));
    // The same holds for the built-in traits, total methods and inherited ones.
    for imp in [
        "impl Show[Bad] { total fn show(self: Bad) -> String requires self.n > 0 { \"b\" } }",
        "impl Eq[Bad] { fn eq(a: Bad, b: Bad) -> Bool requires a.n > 0 { a.n == b.n } }",
        "impl Ord[Bad] { total fn cmp(self: Bad, o: Bad) -> Ordering requires self.n > 0 { cmp(self.n, o.n) } }",
        "impl FromInt[Bad] { total fn from_int(n: Int) -> Bad requires n > 0 { Bad { n } } }",
        "impl FromFloat[Bad] { total fn from_float(x: Float) -> Bad requires x > 0.0 { Bad { n: 1 } } }",
        "impl ToError[Bad] { total fn to_error(self: Bad) -> Error requires self.n > 0 { error::new(\"b\") } }",
        "impl Add[Bad] { total fn add(self: Bad, o: Bad) -> Bad requires o.n > 0 = Bad { n: self.n + o.n } }",
        "impl Index[Bad] { type Key = Int\n type Val = Int\n total fn index(self: Bad, k: Int) -> Int requires k >= 0 { k }\n total fn has(self: Bad, k: Int) -> Bool { k >= 0 } }",
        "impl Index[Bad] { type Key = Int\n type Val = Int\n total fn index(self: Bad, k: Int) -> Int { k }\n total fn has(self: Bad, k: Int) -> Bool { k >= 0 } }\n\
         impl IndexSet[Bad] { total fn set_at(self: Bad, k: Int, v: Int) -> Bad requires k >= 0 { self } }",
    ] {
        rejects(&format!("struct Bad {{ n: Int }}\n{imp}\nfn main() {{}}"), "E_IMPL_REQUIRES");
    }
    rejects(
        "trait Sup[a] { total fn f(x: a, k: Int) -> Int }
trait Sub[a] : Sup[a] { total fn g(x: a) -> Int = 0 }
impl Sup[Int] { total fn f(x: Int, k: Int) -> Int requires k > 0 { k } }
impl Sub[Int] {}
fn main() {}",
        "E_IMPL_REQUIRES",
    );
    // The same operation as a plain function keeps its precondition.
    checks(
        "struct Sq { side: Int }
fn scaled(x: Sq, k: Int) -> Int requires k > 0 { x.side * k }
fn main() { let _ = scaled(Sq { side: 2 }, 3) }",
    );
}

#[test]
fn a_generic_contract_is_judged_by_the_trait_method_not_by_its_impls() {
    let src = "trait Weight[a] { total fn weight(x: a) -> Int }
trait Small[a] { total fn tag(x: a) -> Int }
impl Weight[Int] { total fn weight(x: Int) -> Int { x } }
impl Small[Int] { total fn tag(x: Int) -> Int { 1 } }
impl Weight[Array[Int]] {
  total fn weight(xs: Array[Int]) -> Int {
    var s = 0
    for x in xs { s += x }
    s
  }
}
fn use_small(x: a) -> Int where Weight[a], Small[a] requires weight(x) > 0 { weight(x) + tag(x) }
fn main() { let _ = use_small(5) }";
    checks(src);
    // A generic helper the contract calls is judged the same way.
    checks(&src.replace(
        "requires weight(x) > 0",
        "requires w(x) > 0",
    ).replace("fn main()", "fn w(x: a) -> Int where Weight[a] { weight(x) }\nfn main()"));
    // A call that selects the looping impl is still refused.
    rejects(
        &src.replace("fn main()", "fn sum_pos(xs: Array[Int]) -> Int requires weight(xs) > 0 { 1 }\nfn main()"),
        "E_RECURSIVE_CONTRACT",
    );
}

#[test]
fn a_total_fn_proves_the_measure_of_the_helpers_it_calls() {
    let ok = "fn down(n: Int) -> Int decreases n { if n <= 0 { 0 } else { down(n - 1) } }
total fn certified() -> Int { down(3) }
fn main() { let _ = certified() }";
    checks(ok);
    for bad in [
        // The measure does not decrease, so `spin` would stop at a runtime check.
        ok.replace("down(n - 1)", "down(n)"),
        // The same helper passed as a value.
        ok.replace("total fn certified() -> Int { down(3) }", "total fn certified() -> Int { let f = down; f(3) }")
            .replace("down(n - 1)", "down(n)"),
        // A local helper.
        "total fn certified() -> Int {
  fn spin(n: Int) -> Int decreases n { if n <= 0 { 0 } else { spin(n) } }
  spin(3)
}
fn main() { let _ = certified() }"
            .to_string(),
        // A helper of a helper.
        ok.replace("down(n - 1)", "down(n)").replace("total fn certified() -> Int { down(3) }", "fn mid() -> Int { down(3) }\ntotal fn certified() -> Int { mid() }"),
    ] {
        rejects(&bad, "E_TOTAL_OBLIGATION");
    }
    // Outside total code the runtime check stays.
    checks(&ok.replace("down(n - 1)", "down(n)").replace("total fn", "fn"));
    // Mutual recursion is not justified by measures at all.
    rejects(
        "fn ping(n: Int) -> Int decreases n { if n <= 0 { 0 } else { pong(n - 1) } }
fn pong(n: Int) -> Int decreases n { ping(n) }
total fn certified() -> Int { ping(3) }",
        "E_DIVERGENCE",
    );
}

#[test]
fn a_top_level_let_hands_a_total_fn_only_functions_its_initializer_checks() {
    let hdr = "fn bad(x: Int) -> Int { let xs = [1]\n xs[x] }
total fn good(x: Int) -> Int { x + 1 }
fn cond() -> Bool { false }
fn pick(b: Bool) -> (Int) -> Int ! {} { if b { bad } else { good } }
fn id(x: a) -> a { x }
fn twice(g: (Int) -> Int ! {}) -> (Int) -> Int ! {} { fn(x: Int) { g(g(x)) } }
fn mk(k: Int) -> (Int) -> Int ! {} { fn(x: Int) { x + k } }
";
    for init in [
        "pick(false)",
        "id(bad)",
        "{ let g = bad\n g }",
        "twice(bad)",
        "if cond() { good } else { bad }",
        "match cond() { true => good, false => bad }",
        "if false { good } else { bad }",
    ] {
        rejects(&format!("{hdr}let f = {init}\ntotal fn boom() -> Int {{ f(99) }}"), "E_TOTAL_OBLIGATION");
    }
    rejects(
        &format!("{hdr}let d = dict::insert(dict::empty(), \"k\", bad)\ntotal fn boom() -> Int {{ match dict::get(d, \"k\") {{ Some(h) => h(99), None => 0 }} }}"),
        "E_TOTAL_OBLIGATION",
    );
    for init in ["if true { good } else { bad }", "mk(5)", "{ let scale = 3\n fn(x: Int) { x * scale } }"] {
        checks(&format!("{hdr}let f = {init}\ntotal fn fine() -> Int {{ f(2) }}"));
    }
}

#[test]
fn an_impl_cannot_change_the_verdict_on_a_generic_total_fn() {
    // A call through a type parameter is judged by the trait's declaration
    // alone: adding a trapping impl anywhere adds no error to `both`.
    let trait_decl = "trait Pick[a] { fn pick(x: a) -> Int }\n";
    let bad_impl = "impl Pick[Array[Int]] { fn pick(x: Array[Int]) -> Int { x[5] } }\n";
    for body in [
        "pick(x)",
        "x.pick()",
        "x |> pick",
        "{ let f = pick; f(x) }",
    ] {
        let src = format!("{trait_decl}total fn both(x: a) -> Int where Pick[a] {{ {body} }}\n");
        let codes = |src: &str| {
            let c = driver::check_str("audit.ker", src);
            c.errors().filter(|d| d.span.start >= trait_decl.len()).map(|d| (d.code.clone(), d.message.clone())).collect::<Vec<_>>()
        };
        let without = codes(&src);
        assert!(without.iter().any(|(code, _)| code == "E_DIVERGENCE"), "{src}: {without:?}");
        let with = codes(&format!("{src}{bad_impl}"));
        assert_eq!(without, with, "{src}");
    }
}

#[test]
fn an_impl_of_a_total_trait_method_gets_hints_it_can_follow() {
    // The built-in `Arbitrary` promises `size >= 0`.
    checks("type Money = Money(Int, String)\nimpl Arbitrary[Money] { fn arbitrary(size) { Money(rand_int(0, size), \"USD\") } }");
    let c = driver::check_str(
        "audit.ker",
        "type B = B(Int)\nimpl Eq[B] { fn eq(x, y) { let B(a) = x; let B(b) = y; [1][a] == b } }\n",
    );
    let d = c.errors().find(|d| d.code == "E_TOTAL_OBLIGATION").expect("the unguarded index is refused");
    let hint = d.hint.as_deref().unwrap_or_default();
    assert!(hint.starts_with("Add a guard"), "{hint}");
    assert!(!hint.contains("drop `total`") && !hint.contains("requires"), "{hint}");
    assert!(d.notes.iter().any(|n| n.contains("declares `eq` `total`")), "{:?}", d.notes);
    // A `total fn` the user wrote keeps the full hint.
    rejects_with_hint(
        "total fn f(xs: Array[Int], i: Int) -> Int { xs[i] }",
        "Add a guard (`if 0 <= i and i < len(xs) { ... }`), loop with `for i in xs.indices()`, lift `requires 0 <= i and i < len(xs)` into the signature, or drop `total`.",
    );
    // So does one written inside such an impl: it is its own function.
    let c = driver::check_str(
        "audit.ker",
        "type B = B(Int)\nimpl Eq[B] { fn eq(x, y) { total fn g(xs: Array[Int], i: Int) -> Int { xs[i] }\n  let B(a) = x; let B(b) = y; a == b } }\n",
    );
    let d = c.errors().find(|d| d.code == "E_TOTAL_OBLIGATION").expect("the local fn's index is refused");
    let hint = d.hint.as_deref().unwrap_or_default();
    assert!(hint.contains("into the signature") && hint.ends_with("or drop `total`."), "{hint}");
    assert!(d.notes.is_empty(), "{:?}", d.notes);
    // An impl that writes `total` on a method the trait leaves partial may
    // drop it again, but can't add a `requires`.
    let c = driver::check_str(
        "audit.ker",
        "type B = B(Int)\ntrait Pick[a] { fn pick(x: a) -> Int }\nimpl Pick[B] { total fn pick(x) { let B(a) = x; [1][a] } }\n",
    );
    let d = c.errors().find(|d| d.code == "E_TOTAL_OBLIGATION").expect("the unguarded index is refused");
    let hint = d.hint.as_deref().unwrap_or_default();
    assert!(hint.ends_with(", or drop `total`.") && !hint.contains("requires"), "{hint}");
}

#[test]
fn user_code_cannot_call_an_arbitrary_impl() {
    // `arbitrary` may assume `size >= 0` only because nothing but the
    // property runner, which never passes a negative size, can call it.
    let money = "type Money = Money(Int, String)\nimpl Arbitrary[Money] { fn arbitrary(size) { Money(rand_int(0, size), \"USD\") } }\n";
    for (call, code) in [
        ("fn main() ! {Rand} { let m: Money = arbitrary(-5) }", "E_UNBOUND"),
        ("fn main() ! {Rand} { let m: Money = Arbitrary.arbitrary(-5) }", "E_UNBOUND"),
        ("fn main() ! {Rand} { let f = arbitrary }", "E_UNBOUND"),
        ("fn gen(n: Int) -> a ! {Rand} where Arbitrary[a] { arbitrary(n) }\nfn main() ! {Rand} { let m: Money = gen(-5) }", "E_UNBOUND"),
        ("fn main() ! {Rand} { let m = Money.arbitrary(-5) }", "E_NO_METHOD"),
    ] {
        rejects(&format!("{money}{call}"), code);
    }
}

#[test]
fn code_whose_condition_contradicts_the_known_facts_needs_no_proof() {
    // Each path marked `xs[9]` cannot run, so its index needs no proof. The
    // second program of each pair is the same with a condition under which
    // the path does run.
    let f = |requires: &str, body: &str| format!("total fn f(n: Int, xs: Array[Int], ys: Array[Int]) -> Int requires {requires} {{\n{body}\n}}");
    for (never, runs, body) in [
        ("n > 0", "n >= 0", "match n { 0 => xs[9], 1 => 1, _ => n }"),
        ("n >= 0", "n >= -1", "match n { -1 => xs[9], _ => n }"),
        ("n > len(ys)", "n >= len(ys)", "match n { 0 => xs[9], _ => n }"),
        // The arms before `_` take every value.
        ("n >= -1 and n <= 1", "n >= -1 and n <= 2", "match n { 0 => 0, -1 => 1, 1 => 2, _ => xs[9] }"),
        ("n > 0", "n >= 0", "match n { _ if n > 0 => 1, _ => xs[9] }"),
        ("n > 0", "n >= 0", "if n == 0 and xs[9] > 0 { 1 } else { 0 }"),
        ("n > 0", "n >= 0", "if n != 0 or xs[9] > 0 { 1 } else { 0 }"),
        // Loops that never start.
        ("n <= 3", "n <= 4", "var s = 0\nfor i in range(3, n) { s = xs[9] }\ns"),
        ("len(ys) == 0", "len(ys) <= 1", "var s = 0\nfor i in ys.indices() { s = xs[9] }\ns"),
        ("len(ys) == 0", "len(ys) <= 1", "var s = 0\nfor (i, y) in ys.enumerate() { s = xs[9] }\ns"),
        // `ys.has(n)` puts `n` below `len(ys)`.
        ("n >= len(ys)", "n >= len(ys) - 1", "if ys.has(n) { xs[9] } else { 0 }"),
        ("n >= len(ys)", "n >= len(ys) - 1", "match n { _ if ys.has(n) => xs[9], _ => 0 }"),
    ] {
        checks(&f(never, body));
        rejects(&f(runs, body), "E_TOTAL_OBLIGATION");
    }
    // A loop whose condition is false before it starts, also about `Float`s.
    let whiles = |cond: &str| format!("fn pos(n: Int) -> Int requires n > 0 {{ n }}\nfn f(x: Float) -> Int requires x > 1.0 {{ while {cond} {{ let _ = pos(0) }}\n0 }}");
    checks(&whiles("false"));
    checks(&whiles("x < 0.0"));
    rejects(&whiles("x < 2.0"), "E_CONTRACT_VIOLATION");
    // The code after a skipped path keeps its own obligations, and a skipped
    // path adds nothing to what is known after it.
    rejects(&f("n > 0", "var i = 0\nmatch n { 0 => { i = 5 }, _ => {} }\nxs[i]"), "E_TOTAL_OBLIGATION");
    checks(&f("n > 0 and len(xs) > 0", "var i = 0\nmatch n { 0 => { i = 5 }, _ => {} }\nxs[i]"));
    // Facts that contradict each other before a branch rule out neither side:
    // this function never gets past its `assert`, and its `ensures` is still
    // proved from the values the `if` can give.
    let c = checks("fn f(b: Int) -> Int requires b > 0 ensures result >= 0 { let xs: Array[Int] = []\nassert len(xs) > 1\nif b > 0 { b } else { 0 } }");
    assert!(c.contracts.iter().any(|r| r.fn_name == "f" && r.kind.is_ensures() && r.status == ContractStatus::Proved), "{:?}", c.contracts);
    // The arms are matched against the value `n` had, not one a guard writes.
    rejects(
        "total fn f(k: Int, xs: Array[Int]) -> Int requires k == 5 {
    var n = k
    match n { _ if { n = 9
        n > 100 } => 1, 5 => xs[0], _ => 0 }
}",
        "E_TOTAL_OBLIGATION",
    );
}

/// The prover keeps facts about handler state in a lambda because lowering
/// gives each lambda its own copy, and assumes nothing about what a local `fn`
/// sees. Every shape it accepts gives the same result on both back ends, with
/// each proved fact checked, wherever the clause keeps the state.
#[test]
fn what_is_proved_about_handler_state_in_a_nested_function_holds_when_it_runs() {
    let dir = std::env::temp_dir().join(format!("ker-state-shapes-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("p.ker");
    // In a plain local, in a cell for a captured `var`, and in one that a
    // `with` crosses.
    let clauses = [("", ""), ("", "var n = 0\nlet touch = fn() { n = n + 1 }\ntouch()\n"), ("multi ", "with run();\n")];
    // Each `make` returns a function; the state changes before it runs.
    for (accepted, make) in [
        (true, "fn() { xs[0] }"),
        (false, "total fn g() -> Int { xs[0] }\nfn() { g() }"),
        (true, "fn() { total fn g() -> Int { xs[0] }\ng() }"),
        (false, "total fn g() -> Int { xs[0] }\ng"),
        (false, "total fn g() -> Int { total fn h() -> Int { xs[0] }\nh() }\ng"),
    ] {
        for in_local_fn in [false, true] {
            for (multi, before) in clauses {
                let value = format!("if len(xs) > 0 {{ {make} }} else {{ fn() {{ 0 }} }}");
                let made = if in_local_fn { format!("total fn outer() -> (() -> Int ! {{}}) {{ {value} }}\nlet f = outer()") } else { format!("let f = {value}") };
                let src = format!(
                    "effect E {{ {multi}op() -> Int }}
total fn run(f: () -> Int ! {{}}) -> Int {{ f() }}
total fn a() -> Int {{
  handle {{ E::op() }} state xs = [42] {{
    op() => {{
      {before}{made}
      xs = []
      resume(f() + len(xs))
    }}
  }}
}}
fn main() ! Console {{ println(show(a())) }}"
                );
                if !accepted {
                    rejects(&src, "E_TOTAL_OBLIGATION");
                    continue;
                }
                checks(&src);
                std::fs::write(&file, &src).unwrap();
                for backend in [&["--eval"][..], &["--native", "--native-only"]] {
                    let o = std::process::Command::new(env!("CARGO_BIN_EXE_ker")).arg("run").args(backend).arg("--contracts=verify-proved").arg(&file).output().unwrap();
                    assert_eq!(String::from_utf8_lossy(&o.stdout), "42\n", "{backend:?}\n{src}\n{}", String::from_utf8_lossy(&o.stderr));
                }
            }
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_struct_or_tuple_proof_does_not_depend_on_other_functions() {
    // `other` has a `var` that a closure writes; nothing in `last` touches it.
    let other = "fn other() -> Int { var n = 0; let bump = fn() { n = n + 1 }; bump(); n }\n";
    let decls = "struct P { xs: Array[Int], i: Int }\ntotal fn at(p: P) -> Int requires p.i >= 0 and p.i < len(p.xs) { p.xs[p.i] }\n";
    let last = |body: &str| format!("{decls}{other}total fn last(ys: Array[Int]) -> Int requires len(ys) > 0 {{\n{body}\n}}");
    checks(&last("let p = P { xs: ys, i: len(ys) - 1 }\np.xs[p.i]"));
    checks(&last("let p = (ys, len(ys) - 1)\np.0[p.1]"));
    checks(&last("at(P { xs: ys, i: len(ys) - 1 })"));
    rejects(&last("let p = P { xs: ys, i: len(ys) }\np.xs[p.i]"), "E_TOTAL_OBLIGATION");
    // A field read before a later field's write says nothing about the
    // variable's new value, and the other way round.
    let writes = "var i = 0\nlet set = fn() { i = 9\n0 }\n";
    rejects(&last(&format!("{writes}let p = (i, set())\nif p.0 == 0 {{ ys[i] }} else {{ 0 }}")), "E_TOTAL_OBLIGATION");
    rejects(&last(&format!("{writes}let p = (i, {{ i = 9; i }})\nif p.0 < len(ys) {{ ys[i] }} else {{ 0 }}")), "E_TOTAL_OBLIGATION");
    rejects(&last("var p = (0, 9)\np = (p.1, p.0)\nys[p.0]"), "E_TOTAL_OBLIGATION");
    checks(&last("var p = (0, 9)\np = (9, 0)\nys[p.1]"));
}

#[test]
fn a_function_valued_let_whose_initializer_may_stop_names_the_operation() {
    let message = |src: &str| {
        let c = driver::check_str("audit.ker", src);
        let d = c.errors().find(|d| d.code == "E_TOTAL_OBLIGATION").unwrap_or_else(|| panic!("expected a refusal of {src}")).clone();
        (d.message, d.hint.unwrap_or_default())
    };
    let first = "fn first(xs: Array[Int]) -> Int { xs[0] }\n";
    let uses = "total fn area(w: Int, h: Int) -> Int { scale(w) * h }\n";
    let (msg, hint) = message(&format!("{first}let scale: total (Int) -> Int = {{\n  let k = first([3, 4])\n  fn(n: Int) {{ n * k }}\n}}\n{uses}"));
    assert!(msg.contains("`first([3, 4])` in it (audit.ker:3:11) may stop the program"), "{msg}");
    assert!(hint.starts_with("Move `first([3, 4])` to a top-level `let` of its own"), "{hint}");
    assert!(hint.contains("make the function it uses a `total fn`"), "{hint}");
    // Following either suggestion works.
    checks(&format!("{first}let k = first([3, 4])\nlet scale: total (Int) -> Int = fn(n: Int) {{ n * k }}\n{uses}"));
    checks(&format!(
        "total fn first(xs: Array[Int]) -> Int {{ if len(xs) > 0 {{ xs[0] }} else {{ 0 }} }}\nlet scale: total (Int) -> Int = {{\n  let k = first([3, 4])\n  fn(n: Int) {{ n * k }}\n}}\n{uses}"
    ));
    // A function that may stop is no constant to move.
    let (msg, hint) = message(
        "fn bad(x: Int) -> Int = [1][x]\nfn pick(b: Bool) -> (Int) -> Int ! {} { if b { bad } else { bad } }\nlet f = pick(false)\ntotal fn boom() -> Int { f(99) }\n",
    );
    assert!(msg.contains("`pick(false)` in it"), "{msg}");
    assert!(!hint.contains("of its own"), "{hint}");
    // Nor is a constant that the initializer does not always compute: in a
    // `let` of its own it would run, and stop the program, at startup.
    for init in ["fn(n: Int) { if n == 9 { first([]) } else { n } }", "{ let k = if len(show(1.5)) > 9 { first([]) } else { 2 }\nfn(n: Int) { n * k } }"] {
        let (msg, hint) = message(&format!("{first}let scale = {init}\n{uses}"));
        assert!(msg.contains("`first([])` in it"), "{msg}");
        assert!(hint.starts_with("Make the function it uses a `total fn`"), "{hint}");
    }
}

#[test]
fn counting_a_top_level_let_runs_none_of_the_functions_in_it() {
    let ops = "fn head(xs: Array[Int]) -> Int { xs[0] }
struct Op { k: Int, run: total (Int) -> Int }
total fn inc(x: Int) -> Int = x + 1
let ops = [Op { k: head([1]), run: inc }]
";
    for count in ["len(ops)", "ops.len()", "ops |> len"] {
        checks(&format!("{ops}total fn count() -> Int {{ {count} }}"));
    }
    // Taking a function out of it still needs the initializer.
    rejects(&format!("{ops}total fn go() -> Int {{ if len(ops) > 0 {{ (ops[0].run)(1) }} else {{ 0 }} }}"), "E_TOTAL_OBLIGATION");
    // A hand-written `Len` is code that may use them.
    rejects(
        "fn head(xs: Array[Int]) -> Int { xs[0] }
struct Bag { run: total (Int) -> Int }
impl Len[Bag] { fn len(b) { (b.run)(3) } }
let bag = { let k = head([1]); Bag { run: fn(x: Int) { x * k } } }
total fn count() -> Int { len(bag) }",
        "E_TOTAL_OBLIGATION",
    );
}
