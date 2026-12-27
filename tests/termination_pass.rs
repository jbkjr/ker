//! Tests for the post-inference termination pass (functions and closures).

use ker::driver::{self, Checked};
use ker::termination::graph::SeedKind;
use ker::termination::{self, CheckResult};

fn check_labels_off(src: &str) -> (Checked, CheckResult) {
    let front = driver::load("test.ker", src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(
        checked.ok(),
        "expected labels-off inference to succeed for:\n{src}\n{}",
        checked.render()
    );
    let res = termination::check(&checked.resolved, &checked.typed, &checked.sources, true);
    (checked, res)
}

fn check_on_main(src: &str) -> (Checked, CheckResult) {
    let checked = driver::check_str("test.ker", src);
    assert!(
        checked.ok(),
        "expected standard inference to succeed for:\n{src}\n{}",
        checked.render()
    );
    let res = termination::check(&checked.resolved, &checked.typed, &checked.sources, false);
    (checked, res)
}

#[test]
fn accepts_plain_and_total_functions_without_loops() {
    let src = "\
total fn add_one(x: Int) -> Int {
    let y = x + 1
    y * 2
}
fn main() {
    let _ = add_one(4)
}
";
    let (_, j) = check_on_main(src);
    assert!(j.is_accepted(), "expected J accepted, got {:?}", j);
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected S accepted, got {:?}", s);
}

#[test]
fn objects_to_while_loop_in_total_fn() {
    let src = "\
total fn looper() -> Int {
    while false {}
    1
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(s.objections.len(), 1, "expected 1 objection: {:?}", s.objections);
    let o = &s.objections[0];
    assert_eq!(o.owner_name, "looper");
    assert_eq!(o.owner_line, 1);
    assert_eq!(o.seed.kind, SeedKind::While);
    assert_eq!(o.seed_line, 2);
}

#[test]
fn accepts_unused_choice_with_looping_closure_in_total_fn() {
    let src = "\
total fn keep(flag: Bool, cb: () -> Int ! e) -> Int ! e {
    let _ = if flag { cb } else { fn() { while false {}; 1 } }
    cb()
}
fn main() {
    let _ = keep(true, fn() { 1 })
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected S accepted, got {:?}", s);
}

#[test]
fn objects_to_called_choice_with_looping_arm() {
    let src = "\
fn spin() {
    while false {}
    1
}
total fn run(flag: Bool) -> Int {
    let f = if flag { fn() { 1 } } else { spin }
    f()
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(s.objections.len(), 1, "expected 1 objection: {:?}", s.objections);
    assert_eq!(s.objections[0].owner_name, "run");
    assert_eq!(s.objections[0].owner_line, 5);
    assert_eq!(s.objections[0].seed.kind, SeedKind::While);
    assert_eq!(s.objections[0].seed_line, 2);
}

#[test]
fn accepts_open_total_fn_passed_looping_callback_from_plain_fn() {
    let src = "\
fn spin() {
    while false {}
    1
}
total fn apply(cb) {
    cb()
}
fn main() {
    let _ = apply(spin)
}
";
    let (_, j) = check_on_main(src);
    assert!(j.is_accepted(), "expected J accepted, got {:?}", j);
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected S accepted, got {:?}", s);
}

#[test]
fn accepts_open_row_param_total_fn_from_plain_fn() {
    let src = "\
fn spin() {
    while false {}
    1
}
total fn apply(cb: () -> Int ! e) -> Int ! e {
    cb()
}
fn main() {
    let _ = apply(spin)
}
";
    let (_, j) = check_on_main(src);
    assert!(j.is_accepted(), "expected J accepted, got {:?}", j);
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected S accepted, got {:?}", s);
}

#[test]
fn objects_to_closed_total_fn_passed_looping_callback() {
    let src = "\
fn spin() {
    while false {}
    1
}
total fn apply(cb) -> Int {
    cb()
}
fn caller() {
    let _ = apply(spin)
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(s.objections.len(), 1, "expected 1 objection: {:?}", s.objections);
    assert_eq!(s.objections[0].owner_name, "caller");
    assert_eq!(s.objections[0].owner_line, 8);
    assert_eq!(s.objections[0].seed.kind, SeedKind::While);
    assert_eq!(s.objections[0].seed_line, 2);
}

#[test]
fn accepts_closed_total_fn_when_callback_is_not_called() {
    let src = "\
fn spin() {
    while false {}
    1
}
total fn ignore_cb(cb) -> Int {
    let _ = fn() { cb() }
    1
}
fn main() {
    let _ = ignore_cb(spin)
}
";
    let (_, j) = check_on_main(src);
    assert!(j.is_accepted(), "expected J accepted, got {:?}", j);
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected S accepted, got {:?}", s);
}

#[test]
fn objects_to_written_plain_fn_param_called_in_total_fn() {
    let src = "\
total fn run(cb: () -> Int) -> Int {
    cb()
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(s.objections.len(), 1, "expected 1 objection: {:?}", s.objections);
    assert_eq!(s.objections[0].owner_name, "run");
    assert_eq!(s.objections[0].seed.kind, SeedKind::WrittenFn);
    assert_eq!(s.objections[0].seed_line, 1);
}

#[test]
fn objects_to_written_total_param_given_looping_fn() {
    let src = "\
fn spin() {
    while false {}
    1
}
fn need_total(cb: total () -> Int) -> Int {
    cb()
}
fn caller() {
    let _ = need_total(spin)
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(s.objections.len(), 1, "expected 1 objection: {:?}", s.objections);
    assert_eq!(s.objections[0].owner_name, "caller");
    assert_eq!(s.objections[0].seed.kind, SeedKind::While);
    assert_eq!(s.objections[0].seed_line, 2);
}

#[test]
fn objects_only_to_inner_local_total_fn_not_enclosing_total_fn() {
    let src = "\
total fn outer() -> Int {
    total fn inner() -> Int {
        while false {}
        1
    }
    inner()
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(s.objections.len(), 1, "expected only inner to object: {:?}", s.objections);
    assert_eq!(s.objections[0].owner_name, "inner");
    assert_eq!(s.objections[0].owner_line, 2);
    assert_eq!(s.objections[0].seed.kind, SeedKind::While);
    assert_eq!(s.objections[0].seed_line, 3);
}

#[test]
fn accepts_open_local_total_fn_capturing_param_from_plain_fn() {
    let src = "\
fn spin() {
    while false {}
    1
}
fn outer(k) {
    total fn step() {
        k()
    }
    step()
}
fn main() {
    let _ = outer(spin)
}
";
    let (_, j) = check_on_main(src);
    assert!(j.is_accepted(), "expected J accepted, got {:?}", j);
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected S accepted, got {:?}", s);
}

#[test]
fn objects_to_closed_local_total_fn_capturing_param() {
    let src = "\
fn spin() {
    while false {}
    1
}
fn outer(k) -> Int {
    total fn step() -> Int {
        k()
    }
    1
}
fn caller() {
    let _ = outer(spin)
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(s.objections.len(), 1, "expected 1 objection: {:?}", s.objections);
    assert_eq!(s.objections[0].owner_name, "caller");
    assert_eq!(s.objections[0].seed.kind, SeedKind::While);
    assert_eq!(s.objections[0].seed_line, 2);
}

#[test]
fn accepts_let_bound_lambda_reused_with_separate_qualifiers() {
    let src = "\
fn spin() {
    while false {}
    1
}
fn ok() {
    1
}
total fn go() -> Int {
    let ap = fn(k) { k() }
    let _ = fn() { ap(spin) }
    ap(ok)
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected S accepted, got {:?}", s);
}

#[test]
fn accepts_let_bound_fn_name_reused_with_separate_qualifiers() {
    let src = "\
fn spin() {
    while false {}
    1
}
fn ok() {
    1
}
fn wrap(f) {
    fn() { f() }
}
total fn go() -> Int {
    let w = wrap
    let _ = fn() { w(spin) }
    w(ok)()
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected S accepted, got {:?}", s);
}

#[test]
fn accepts_generic_pair_selecting_finishing_component() {
    let src = "\
fn spin() {
    while false {}
    1
}
fn ok() {
    1
}
fn first(a, b) {
    let p = (a, b)
    p.0
}
total fn go() -> Int {
    let f = first(ok, spin)
    f()
}
";
    let (_, j) = check_on_main(src);
    assert!(j.is_accepted(), "expected J accepted, got {:?}", j);
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected S accepted, got {:?}", s);
}

#[test]
fn objects_to_array_element_loop_indexed_in_total_fn() {
    let src = "\
fn spin() {
    while false {}
    1
}
total fn go() -> Int {
    let fs = [fn() { 1 }, spin]
    fs[0]()
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(s.objections.len(), 1, "expected 1 objection: {:?}", s.objections);
    assert_eq!(s.objections[0].owner_name, "go");
    assert_eq!(s.objections[0].seed.kind, SeedKind::While);
    assert_eq!(s.objections[0].seed_line, 2);
}

#[test]
fn objects_to_tuple_projection_calling_looping_component() {
    let src = "\
fn spin() {
    while false {}
    1
}
total fn go() -> Int {
    let pair = (fn() { 1 }, spin)
    (pair.1)()
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(s.objections.len(), 1, "expected 1 objection: {:?}", s.objections);
    assert_eq!(s.objections[0].owner_name, "go");
    assert_eq!(s.objections[0].seed.kind, SeedKind::While);
    assert_eq!(s.objections[0].seed_line, 2);
}

#[test]
fn objects_to_closure_escaping_recursive_group_in_tuple() {
    let src = "\
fn ping(n: Int) {
    if n <= 0 {
        (1, fn() { pong(n) })
    } else {
        let _ = pong(n - 1)
        (2, fn() { 0 })
    }
}
fn pong(n: Int) {
    let p = ping(n)
    p.0
}
total fn go() -> Int {
    let p = ping(0)
    (p.1)()
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(s.objections.len(), 1, "expected 1 objection: {:?}", s.objections);
    assert_eq!(s.objections[0].owner_name, "go");
    assert_eq!(s.objections[0].seed.kind, SeedKind::Recursion);
}

#[test]
fn honors_written_marks_through_type_aliases() {
    let src = "\
alias Task = () -> Int
alias PureTask = total () -> Int
total fn run_plain(t: Task) -> Int {
    t()
}
total fn run_pure(t: PureTask) -> Int {
    t()
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(s.objections.len(), 1, "expected only run_plain to object: {:?}", s.objections);
    assert_eq!(s.objections[0].owner_name, "run_plain");
    assert_eq!(s.objections[0].seed.kind, SeedKind::WrittenFn);
}

#[test]
fn reports_unsupported_for_deferred_forms() {
    let cases = [
        ("fn f() { var x = 1; x = 2; x }", "var_stmt"),
        ("struct Box { x: Int }\nfn f() { 1 }", "type_decl"),
        ("fn f(x: Int) -> Int { match x { _ => 1 } }", "match_expr"),
        ("effect Ping { ping() -> Int }\nfn f() { 1 }", "effect_decl"),
        ("total fn f(x: Int) -> Int requires (x > 0) { x }", "contract"),
    ];
    for (src, expected_kind) in cases {
        let (_, s) = check_labels_off(src);
        assert!(
            s.unsupported.iter().any(|u| u.kind == expected_kind),
            "expected unsupported `{expected_kind}` for:\n{src}\ngot {:?}",
            s
        );
    }
}

#[test]
fn accepts_polymorphic_arithmetic_through_total_trait() {
    let src = "\
total fn sum_calls(f, g) {
    f() + g()
}
fn main() {
    let _ = sum_calls(fn() { 1 }, fn() { 2 })
}
";
    let (_, j) = check_on_main(src);
    assert!(j.is_accepted(), "expected J accepted, got {:?}", j);
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected S accepted, got {:?}", s);
}

#[test]
fn accepts_unused_written_row_callback_in_total_fn() {
    let src = "\
fn spin() {
    while false {}
    1
}
fn ignore_cb(cb: () -> Int ! e) -> Int ! e {
    1
}
total fn go() -> Int {
    ignore_cb(spin)
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected S accepted, got {:?}", s);
}

#[test]
fn accepts_two_written_row_callbacks_calling_only_finishing_one() {
    let src = "\
fn spin() {
    while false {}
    1
}
fn ok() {
    1
}
fn call_second(a: () -> Int ! e, b: () -> Int ! e) -> Int ! e {
    b()
}
total fn go() -> Int {
    call_second(spin, ok)
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected S accepted, got {:?}", s);
}

#[test]
fn sub_reports_shape_mismatch_instead_of_dropping_flow() {
    use ker::termination::graph::{EdgeWhy, Graph};
    use ker::termination::qty::QTy;
    use ker::termination::sub::sub;
    use ker::span::Span;

    let mut g = Graph::new();
    let f = QTy::Fn { params: vec![], ret: Box::new(QTy::Plain), own: g.fresh() };
    assert_eq!(sub(&f, &QTy::Plain, EdgeWhy::Ret(Span::DUMMY), &mut g), Err("sub_into_plain"));
    let tup = QTy::Tuple(vec![QTy::Plain]);
    assert_eq!(sub(&f, &tup, EdgeWhy::Ret(Span::DUMMY), &mut g), Err("sub_shape_mismatch"));
}

#[test]
fn labels_off_leaves_no_diverge_in_typed() {
    let src = "\
pub fn pub_loop() -> Int {
    while false {}
    1
}
fn with_div(f: () -> Int ! {Diverge}) -> Int ! {Diverge} {
    f()
}
";
    let (checked, _) = check_labels_off(src);
    assert!(
        !termination::any_diverge_label_in_typed(&checked.typed),
        "found leftover Diverge label in Typed under labels_off"
    );
}
