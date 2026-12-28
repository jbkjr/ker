//! Tests for the post-inference termination pass (functions and closures).
//!
//! Each program can be checked in three ways:
//! - the standard compiler check (`driver::check_str`),
//! - the termination pass on standard inference with loop labels enabled
//!   (`check_with_labels`), and
//! - the termination pass on inference with loop labels switched off
//!   (`check_labels_off`).

use ker::driver::{self, Checked};
use ker::resolve::STD_PRIVATE_SUB;
use ker::termination::graph::{Graph, QId, SeedKind};
use ker::termination::qty::{qualify_ty, QArgs, QTy, QualCtx};
use ker::termination::solve::NestedSinks;
use ker::termination::summary::build_builtin_summary;
use ker::termination::walk::CallableId;
use ker::termination::{self, CheckResult};
use ker::types::Ty;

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

fn check_with_labels(src: &str) -> (Checked, CheckResult) {
    let checked = driver::check_str("test.ker", src);
    assert!(
        checked.ok(),
        "expected standard inference to succeed for:\n{src}\n{}",
        checked.render()
    );
    let res = termination::check(&checked.resolved, &checked.typed, &checked.sources, false);
    (checked, res)
}

fn owner_names(res: &CheckResult) -> Vec<String> {
    res.objections.iter().map(|o| o.owner_name.clone()).collect()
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
    assert!(s.is_accepted(), "expected pass with labels off accepted, got {:?}", s);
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
    let (_, with_labels) = check_with_labels(src);
    assert!(with_labels.is_accepted(), "expected pass with labels accepted, got {:?}", with_labels);
    let (_, labels_off) = check_labels_off(src);
    assert!(labels_off.is_accepted(), "expected pass with labels off accepted, got {:?}", labels_off);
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
    let (_, with_labels) = check_with_labels(src);
    assert!(with_labels.is_accepted(), "expected pass with labels accepted, got {:?}", with_labels);
    let (_, labels_off) = check_labels_off(src);
    assert!(labels_off.is_accepted(), "expected pass with labels off accepted, got {:?}", labels_off);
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
    let (_, with_labels) = check_with_labels(src);
    assert!(with_labels.is_accepted(), "expected pass with labels accepted, got {:?}", with_labels);
    let (_, labels_off) = check_labels_off(src);
    assert!(labels_off.is_accepted(), "expected pass with labels off accepted, got {:?}", labels_off);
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
    let (_, with_labels) = check_with_labels(src);
    assert!(with_labels.is_accepted(), "expected pass with labels accepted, got {:?}", with_labels);
    let (_, labels_off) = check_labels_off(src);
    assert!(labels_off.is_accepted(), "expected pass with labels off accepted, got {:?}", labels_off);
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
    assert!(s.is_accepted(), "expected pass with labels off accepted, got {:?}", s);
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
    assert!(s.is_accepted(), "expected pass with labels off accepted, got {:?}", s);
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
    let (_, with_labels) = check_with_labels(src);
    assert!(with_labels.is_accepted(), "expected pass with labels accepted, got {:?}", with_labels);
    let (_, labels_off) = check_labels_off(src);
    assert!(labels_off.is_accepted(), "expected pass with labels off accepted, got {:?}", labels_off);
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
fn reads_underscore_row_argument_as_open_row() {
    // `_` for an alias's row parameter writes no promise: the row is open.
    let src = "\
alias Cb[e] = () -> Int ! e
alias Out[e] = {Stdout | e}
fn spin() -> Int {
    while false {}
    1
}
total fn keep(k: Cb[_]) -> Int {
    1
}
total fn run(k: Cb[_]) -> Int ! {Out[_]} {
    k()
}
total fn keeps() -> Int {
    keep(spin)
}
fn plain() -> Int ! {Stdout} {
    run(spin)
}
total fn runs() -> Int ! {Stdout} {
    run(spin)
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), ["runs"], "expected only runs to object: {:?}", s.objections);
    assert_eq!(s.objections[0].seed.kind, SeedKind::While);
}

#[test]
fn reports_unsupported_for_deferred_forms() {
    let cases = [
        ("trait Boxed[a] { fn id(self: a) -> Int }\nfn f() -> Int { 1 }", "trait_decl"),
        ("fn f(xs: Array[Int]) -> Int { len(xs) }", "trait_method_value"),
        ("effect Box[a] { get() -> a }\nfn f() { 1 }", "effect_decl"),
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
    let (_, with_labels) = check_with_labels(src);
    assert!(with_labels.is_accepted(), "expected pass with labels accepted, got {:?}", with_labels);
    let (_, labels_off) = check_labels_off(src);
    assert!(labels_off.is_accepted(), "expected pass with labels off accepted, got {:?}", labels_off);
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
    assert!(s.is_accepted(), "expected pass with labels off accepted, got {:?}", s);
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
    assert!(s.is_accepted(), "expected pass with labels off accepted, got {:?}", s);
}

#[test]
fn sub_reports_shape_mismatch_instead_of_dropping_flow() {
    use ker::termination::graph::{EdgeWhy, Graph};
    use ker::termination::qty::{Dir, ERow, QTy};
    use ker::termination::sub::sub;
    use ker::span::Span;
    use std::rc::Rc;

    let mut g = Graph::new();
    let f = QTy::Fn {
        params: vec![],
        ret: Box::new(QTy::Plain),
        own: g.fresh(),
        row: Rc::new(ERow::default()),
    };
    assert_eq!(
        sub(&f, &QTy::Plain, Dir::Forward, &[], EdgeWhy::Ret(Span::DUMMY), &mut g),
        Err("sub_into_plain")
    );
    assert_eq!(
        sub(&QTy::Plain, &f, Dir::Both, &[], EdgeWhy::Ret(Span::DUMMY), &mut g),
        Err("sub_shape_mismatch")
    );
    assert_eq!(
        sub(&f, &QTy::Plain, Dir::Both, &[], EdgeWhy::Ret(Span::DUMMY), &mut g),
        Err("sub_shape_mismatch")
    );
    let tup = QTy::Tuple(vec![QTy::Plain]);
    assert_eq!(
        sub(&f, &tup, Dir::Forward, &[], EdgeWhy::Ret(Span::DUMMY), &mut g),
        Err("sub_shape_mismatch")
    );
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

#[test]
fn accepts_looping_argument_handed_inside_recursive_group() {
    let src = "\
fn spin() {
    while false {}
    1
}
total fn a(k) {
    let u = fn() { b() }
    k()
}
fn b() {
    a(spin)
}
fn main() {
    let _ = b()
}
";
    let (_, with_labels) = check_with_labels(src);
    assert!(with_labels.is_accepted(), "expected pass with labels accepted, got {:?}", with_labels);
    let (_, labels_off) = check_labels_off(src);
    assert!(labels_off.is_accepted(), "expected pass with labels off accepted, got {:?}", labels_off);
}

#[test]
fn objects_to_local_total_fn_calling_group_member() {
    let src = "\
fn spin() {
    while false {}
    1
}
fn b() {
    let _ = fn() { a() }
    spin()
}
fn a() {
    total fn step() {
        b()
    }
    step()
}
";
    let (_, res) = check_labels_off(src);
    assert!(res.unsupported.is_empty(), "unexpected unsupported: {:?}", res.unsupported);
    assert_eq!(owner_names(&res), vec!["step"]);
}

#[test]
fn definition_order_gives_same_objection_and_owner() {
    let a_first = "\
total fn a() -> Int {
    b()
}
total fn b() -> Int {
    let u = fn() { a() }
    while false {}
    1
}
";
    let b_first = "\
total fn b() -> Int {
    let u = fn() { a() }
    while false {}
    1
}
total fn a() -> Int {
    b()
}
";
    let (_, r1) = check_labels_off(a_first);
    let (_, r2) = check_labels_off(b_first);
    assert!(r1.unsupported.is_empty() && r2.unsupported.is_empty());
    assert_eq!(owner_names(&r1), vec!["b"]);
    assert_eq!(owner_names(&r2), vec!["b"]);
}

#[test]
fn statement_order_gives_same_objection_and_owner() {
    let late = "\
fn spin() -> Int {
    while false {}
    1
}
fn outer() -> Int {
    let fs = (fn(k) { k() }, 0)
    total fn inner() -> Int {
        (fs.0)(fn() { 1 })
    }
    let _ = (fs.0)(spin)
    inner()
}
";
    let early = "\
fn spin() -> Int {
    while false {}
    1
}
fn outer() -> Int {
    let fs = (fn(k) { k() }, 0)
    let _ = (fs.0)(spin)
    total fn inner() -> Int {
        (fs.0)(fn() { 1 })
    }
    inner()
}
";
    // Once as written, and once with no return type written on `inner`.
    for inner_head in ["inner() -> Int", "inner()"] {
        let late = late.replace("inner() -> Int", inner_head);
        let early = early.replace("inner() -> Int", inner_head);
        let (_, r1) = check_labels_off(&late);
        let (_, r2) = check_labels_off(&early);
        assert!(r1.unsupported.is_empty() && r2.unsupported.is_empty());
        assert_eq!(owner_names(&r1), vec!["inner"], "late, `{inner_head}`");
        assert_eq!(owner_names(&r2), vec!["inner"], "early, `{inner_head}`");
    }
}

#[test]
fn composes_total_and_diverge_on_a_written_declaration() {
    // On a function type the two are refused where the type is read. On a
    // declaration with a body the pass holds both against the function.
    let closed_div = "\
total fn outer() -> Int ! {Diverge} {
    1
}
";
    let (_, r_closed) = check_labels_off(closed_div);
    assert!(r_closed.unsupported.is_empty(), "unexpected unsupported: {:?}", r_closed.unsupported);
    assert_eq!(owner_names(&r_closed), vec!["outer"]);

    let open = "\
fn outer(k: total () -> Int ! {Stdout | e}) {
    1
}
";
    let (_, r_open) = check_labels_off(open);
    assert!(
        r_open.unsupported.iter().any(|u| u.kind == "total_fn_type_open_row"),
        "expected total_fn_type_open_row, got {:?}",
        r_open
    );
}

#[test]
fn annotated_let_keeps_per_use_copies_and_judges_in_enclosing_fn() {
    let reused = "\
fn spin() {
    while false {}
    1
}
fn ok() {
    1
}
total fn go() -> Int {
    let ap: _ = fn(k) { k() }
    let _ = fn() { ap(spin) }
    ap(ok)
}
";
    let (_, r_reused) = check_labels_off(reused);
    assert!(r_reused.is_accepted(), "expected pass with labels off accepted, got {:?}", r_reused);

    let broken = "\
fn spin() -> Int {
    while false {}
    1
}
fn outer() {
    let g: total () -> Int = spin
    let _ = fn() { g() }
    let _ = fn() { g() }
}
";
    let (_, r_broken) = check_labels_off(broken);
    assert!(r_broken.unsupported.is_empty(), "unexpected unsupported: {:?}", r_broken.unsupported);
    assert_eq!(owner_names(&r_broken), vec!["outer"]);
}

#[test]
fn refused_total_fn_suppresses_cascade_but_keeps_callers_own_mistake() {
    let clean_caller = "\
total fn bad(k) {
    while false {}
    k()
}
total fn go() {
    bad(fn() { 1 })
}
";
    let (_, r_clean) = check_labels_off(clean_caller);
    assert!(r_clean.unsupported.is_empty(), "unexpected unsupported: {:?}", r_clean.unsupported);
    assert_eq!(owner_names(&r_clean), vec!["bad"]);

    let looping_caller = "\
total fn bad(k) {
    while false {}
    k()
}
total fn go() {
    bad(fn() { while false {}; 1 })
}
";
    let (_, r_both) = check_labels_off(looping_caller);
    assert!(r_both.unsupported.is_empty(), "unexpected unsupported: {:?}", r_both.unsupported);
    assert_eq!(owner_names(&r_both), vec!["bad", "go"]);
}

#[test]
fn lambda_with_local_total_fn_gives_same_answer_direct_let_and_tuple() {
    let direct = "\
fn spin() -> Int {
    while false {}
    1
}
fn outer() {
    let _ = (fn(k) {
        total fn step() -> Int { k() }
        step()
    })(spin)
}
";
    let bound = "\
fn spin() -> Int {
    while false {}
    1
}
fn outer() {
    let g = fn(k) {
        total fn step() -> Int { k() }
        step()
    }
    let _ = g(spin)
}
";
    let in_tuple = "\
fn spin() -> Int {
    while false {}
    1
}
fn outer() {
    let fs = (fn(k) {
        total fn step() -> Int { k() }
        step()
    }, 0)
    let _ = (fs.0)(spin)
}
";
    let (_, r_direct) = check_labels_off(direct);
    let (_, r_bound) = check_labels_off(bound);
    let (_, r_tuple) = check_labels_off(in_tuple);
    assert!(r_direct.unsupported.is_empty());
    assert!(r_bound.unsupported.is_empty());
    assert!(r_tuple.unsupported.is_empty());
    assert_eq!(owner_names(&r_direct), vec!["outer"]);
    assert_eq!(owner_names(&r_bound), vec!["outer"]);
    assert_eq!(owner_names(&r_tuple), vec!["outer"]);
}

fn chained_tuple_closures_program(callee_def: &str, callee_name: &str) -> String {
    use std::fmt::Write;
    let mut src = String::new();
    writeln!(src, "{callee_def}").unwrap();
    writeln!(src, "fn o() -> Int {{").unwrap();
    writeln!(src, "    let f0 = (fn(j) {{ j() }}, 0)").unwrap();
    for i in 1..40 {
        writeln!(src, "    let f{i} = (fn(j) {{ (f{prev}.0)(j) }}, 0)", prev = i - 1).unwrap();
    }
    writeln!(src, "    total fn t() -> Int {{ (f39.0)({callee_name}) }}").unwrap();
    writeln!(src, "    t()").unwrap();
    writeln!(src, "}}").unwrap();
    src
}

#[test]
fn objects_when_loop_reaches_closed_total_fn_through_chained_tuple_closures() {
    let src = chained_tuple_closures_program("fn spin() -> Int { while true {}; 1 }", "spin");
    let (_, res) = check_labels_off(&src);
    assert!(res.unsupported.is_empty(), "unexpected unsupported: {:?}", res.unsupported);
    assert_eq!(res.objections.len(), 1, "expected 1 objection: {:?}", res.objections);
    assert_eq!(res.objections[0].owner_name, "t");
    assert_eq!(res.objections[0].seed.kind, SeedKind::While);
    assert_eq!(res.objections[0].seed_line, 1);
}

#[test]
fn accepts_finishing_fn_passed_through_chained_tuple_closures() {
    let src = chained_tuple_closures_program("fn one() -> Int { 1 }", "one");
    let (_, with_labels) = check_with_labels(&src);
    assert!(with_labels.is_accepted(), "expected pass with labels accepted, got {:?}", with_labels);
    let (_, labels_off) = check_labels_off(&src);
    assert!(labels_off.is_accepted(), "expected pass with labels off accepted, got {:?}", labels_off);
}

#[test]
fn objects_when_two_fields_of_one_type_param_share_qualifier() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
type Pick[a] = One(a) | Two(a, a)
total fn go() -> Int { match Two(fn() { 1 }, spin) { One(f) => 0, Two(f, g) => f() } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn accepts_two_separate_values_of_same_user_type() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
type Box[a] = Box(a)
total fn go() -> Int { let a = Box(spin); match Box(fn() { 1 }) { Box(f) => f() } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
}

#[test]
fn objects_to_loop_flowing_back_through_contravariant_type_param() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
type Sink[a, f] = Sink((a) -> Int ! f)
fn hand(s) { match s { Sink(put) => put(spin) } }
total fn go() -> Int { hand(Sink(fn(k) { k() })) }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn accepts_contravariant_type_param_when_callback_not_called() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
type Sink[a, f] = Sink((a) -> Int ! f)
fn hand(s) { match s { Sink(put) => put(spin) } }
total fn go() -> Int { hand(Sink(fn(k) { 3 })) }
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
}

#[test]
fn objects_to_loop_through_unused_type_param_in_nested_wrapper() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
type Tag[a] = Tag(Int)
type Wrap[a] = Wrap(Tag[a])
fn tag(x: a) -> Wrap[a] { Wrap(Tag(1)) }
fn untag(t: Wrap[a], y: a) -> a { y }
total fn go() -> Int { untag(tag(spin), fn() { 1 })() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn objects_when_callee_seeds_two_way_type_parameter_slot() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
type Tag[a] = Tag(Int)
fn link(t: Tag[a], y: a) -> Int { 0 }
fn get(t: Tag[a], y: a) -> a { y }
fn put(t) { link(t, spin) }
total fn go() -> Int { let t = Tag(1); let _ = put(t); get(t, fn() { 1 })() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn objects_to_builder_for_total_field_mark_and_accepts_reader() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
type Task = Task(total () -> Int)
fn build() -> Task { Task(spin) }
total fn go(t: Task) -> Int { match t { Task(k) => k() } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["build"]);
}

#[test]
fn objects_when_reading_and_calling_plain_fn_field() {
    let src = "\
type Work = Work(() -> Int)
total fn go(w: Work) -> Int { match w { Work(k) => k() } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn accepts_match_over_nested_generic_type() {
    let src = "\
type Nest[a] = Leaf(a) | Node(Nest[Array[a]])
total fn go(n: Nest[() -> Int ! e]) -> Int { match n { Leaf(f) => 1, Node(Leaf(fs)) => 2, Node(Node(_)) => 3 } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
}

#[test]
fn objects_to_loop_through_negatively_recursive_type() {
    let src = "\
type D[e] = D((D[e]) -> Int ! e)
fn open(d) { match d { D(f) => f(d) } }
total fn go() -> Int { open(D(fn(x) { 1 })) }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn objects_only_to_total_caller_for_open_total_fn_with_param_pattern() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
type Box[a] = Box(a)
total fn run(Box(f)) { f() }
fn plain() -> Int { run(Box(spin)) }
total fn strict() -> Int { run(Box(spin)) }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["strict"]);
}

#[test]
fn objects_to_looping_match_guard_in_total_fn() {
    let src = "\
fn slow(n: Int) -> Bool { while false {}; true }
total fn go(o: Option[Int]) -> Int { match o { Some(n) if slow(n) => 1, _ => 0 } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn accepts_match_joining_nullary_and_payload_constructors() {
    let src = "\
type Opt[a] = No | Yes(a)
total fn go(n: Int) -> Int { let o = if n == 0 { No } else { Yes(fn() { 1 }) }; match o { No => 0, Yes(f) => f() } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
}

#[test]
fn objects_when_constructor_passed_as_value_wraps_looping_fn() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
type Box[a] = Box(a)
fn ap(mk, x) { mk(x) }
total fn go() -> Int { let Box(f) = ap(Box, spin); f() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn accepts_tuple_literal_match_with_unused_looping_part() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { let t = (spin, 1); match t { (f, 0) => 0, (_, n) => n } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
}

#[test]
fn accepts_let_bound_constructor_alias_with_separate_copies() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
type Box[a] = Box(a)
total fn go() -> Int { let mk = Box; let a = mk(spin); let Box(g) = mk(fn() { 1 }); g() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
}

#[test]
fn reports_type_invariant_for_type_with_invariant() {
    let src = "\
opaque struct Pos { n: Int } invariant n > 0
fn f() -> Int { 1 }
";
    let (_, s) = check_labels_off(src);
    assert!(
        s.unsupported.iter().any(|u| u.kind == "type_invariant"),
        "expected type_invariant, got {:?}",
        s
    );
}

#[test]
fn objects_to_match_on_parameter_written_as_underscore() {
    let src = "\
type Work = Work(() -> Int)
total fn go(w: _) -> Int { match w { Work(k) => k() } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn objects_when_underscore_parameter_hands_loop_to_marked_field() {
    let src = "\
type H = H((total () -> Int) -> Int)
fn spin() -> Int { while false {}; 1 }
fn go(h: _) -> Int { match h { H(f) => f(spin) } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn calls_parameter_written_as_underscore() {
    let src = "total fn go(f: _) -> Int { f() }\n";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected pass with labels off accepted, got {:?}", s);
}

#[test]
fn pattern_over_value_that_never_arrives_opens_declared_fields() {
    let src = "\
type Work = Work(() -> Int)
total fn go() -> Int { match (return 1, 2) { (Work(k), n) => k() } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn struct_pattern_opens_declared_fields() {
    let plain = "\
struct Job { run: () -> Int, n: Int }
total fn go(j: Job) -> Int { match j { Job { run, n } => run() + n } }
";
    let (_, s_plain) = check_labels_off(plain);
    assert!(s_plain.unsupported.is_empty(), "unexpected unsupported: {:?}", s_plain.unsupported);
    assert_eq!(owner_names(&s_plain), vec!["go"]);

    let total = "\
struct Job { run: total () -> Int, n: Int }
total fn go(j: Job) -> Int { match j { Job { run, n } => run() + n } }
";
    let (_, s_total) = check_labels_off(total);
    assert!(s_total.is_accepted(), "expected accepted, got {:?}", s_total);
}

#[test]
fn as_pattern_binds_whole_value_and_parts() {
    let plain = "\
type Work = Work(() -> Int)
total fn pass(w: Work) -> Work { w }
total fn go(w: Work) -> Int { match w { Work(_) as whole => match pass(whole) { Work(k) => k() } } }
";
    let (_, s_plain) = check_labels_off(plain);
    assert!(s_plain.unsupported.is_empty(), "unexpected unsupported: {:?}", s_plain.unsupported);
    assert_eq!(owner_names(&s_plain), vec!["go"]);

    let total = "\
type Work = Work(total () -> Int)
total fn pass(w: Work) -> Work { w }
total fn go(w: Work) -> Int { match w { Work(_) as whole => match pass(whole) { Work(k) => k() } } }
";
    let (_, s_total) = check_labels_off(total);
    assert!(s_total.is_accepted(), "expected accepted, got {:?}", s_total);
}

#[test]
fn objects_when_two_struct_fields_share_effect_row_param() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
struct Job[e] { go: () -> Int ! e, alt: () -> Int ! e }
total fn go() -> Int { let j = Job { go: fn() { 1 }, alt: spin }; (j.go)() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn objects_when_struct_update_replaces_looping_field() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
struct Box[a] { v: a, n: Int }
total fn go() -> Int { let b = Box { v: spin, n: 1 }; (Box { ..b, v: fn() { 1 } }.v)() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn accepts_record_fields_with_separate_qualifiers() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { let r = { f: fn() { 1 }, g: spin }; (r.f)() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
}

#[test]
fn objects_when_open_record_extra_field_loops() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
fn setn(r: { n: Int | s }) -> { n: Int | s } { { ..r, n: 2 } }
total fn go() -> Int { (setn({ n: 1, f: spin }).f)() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn accepts_match_over_never_value_with_record_field() {
    let src = "\
type R = R({x: Int}, Int)
total fn go() -> Int { match return 1 { R(_, n) => n } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
}

#[test]
fn objects_to_struct_field_read_through_underscore_param() {
    let src = "\
struct Job { run: () -> Int }
fn take_job(j: Job) -> Int { 1 }
total fn go(w: _) -> Int { let _ = take_job(w); (w.run)() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn objects_to_builder_for_total_struct_field_mark() {
    let src = "\
struct Job { run: total () -> Int }
fn spin() -> Int { while false {}; 1 }
fn build() -> Job { Job { run: spin } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["build"]);
}

#[test]
fn record_pattern_keeps_fields_separate_in_match_and_let() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { match { f: fn() { 1 }, g: spin } { { f, g } => g() } }
total fn ok() -> Int { let { f, g } = { f: fn() { 1 }, g: spin }; f() }
total fn renamed() -> Int { let { f: a, g: b } = { f: fn() { 1 }, g: spin }; b() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go", "renamed"]);
}

#[test]
fn accepts_record_field_read_directly_on_return() {
    let src = "\
struct Job { run: () -> Int }
total fn go() -> Int { ((return 1).run)() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
}

#[test]
fn record_update_flows_base_and_updated_fields() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
total fn from_base() -> Int {
    let r = { f: spin, n: 1 }
    let r2 = { ..r, f: fn() { 1 } }
    (r2.f)()
}
total fn from_new() -> Int {
    let r = { f: fn() { 1 }, n: 1 }
    let r2 = { ..r, f: spin }
    (r2.f)()
}
total fn untouched_ok() -> Int {
    let r = { f: fn() { 1 }, g: spin, n: 1 }
    let r2 = { ..r, n: 2 }
    (r2.f)()
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["from_base", "from_new"]);
}

#[test]
fn record_written_type_marks_and_underscore_row_alias() {
    let src = "\
alias Rec[s] = { n: Int | s }
fn spin() -> Int { while false {}; 1 }
total fn plain_field(r: { f: () -> Int }) -> Int { (r.f)() }
fn build_total() -> { f: total () -> Int } { { f: spin } }
total fn alias_ok() -> Int { let r: Rec[_] = { n: 1, f: fn() { 1 } }; (r.f)() }
total fn alias_bad() -> Int { let r: Rec[_] = { n: 1, f: spin }; (r.f)() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["plain_field", "build_total", "alias_bad"]);
}

#[test]
fn open_record_row_in_struct_and_constructor_splices_extra_fields() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
struct Wrap[s] { rec: { n: Int | s } }
type BoxRec[s] = BoxRec({ n: Int | s })
struct SinkRec[s, e] { put: ({ n: Int | s }) -> Int ! e }
total fn bad_struct() -> Int { let w = Wrap { rec: { n: 1, f: spin } }; (w.rec.f)() }
total fn ok_struct() -> Int { let w = Wrap { rec: { n: 1, f: fn() { 1 } } }; (w.rec.f)() }
total fn bad_ctor() -> Int { let b = BoxRec({ n: 1, f: spin }); match b { BoxRec(r) => (r.f)() } }
total fn bad_contra() -> Int { let s = SinkRec { put: fn(r) { (r.f)() } }; (s.put)({ n: 1, f: spin }) }
total fn ok_contra() -> Int { let s = SinkRec { put: fn(r) { r.n } }; (s.put)({ n: 1, f: spin }) }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["bad_struct", "bad_ctor", "bad_contra"]);
}

#[test]
fn never_arriving_values_open_struct_and_record_parts() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
struct Job { run: () -> Int }
struct Box[a] { v: a, n: Int }
fn take_job(j: Job) -> Int { 1 }
total fn unannotated_job() -> Int { let j = return 1; let _ = take_job(j); (j.run)() }
total fn never_record_pat() -> Int { match return 1 { { j } => { let _ = take_job(j); (j.run)() } } }
total fn never_record_update() -> Int { ({ ..return 1, f: spin }.f)() }
total fn never_struct_update() -> Int { (Box { ..return 1, v: spin }.v)() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(
        owner_names(&s),
        vec!["unannotated_job", "never_record_pat", "never_record_update", "never_struct_update"]
    );
}

#[test]
fn record_subtyping_flips_direction_for_contravariant_param() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
fn pass(f: ({ g: () -> Int ! e }) -> Int ! e) -> Int ! e { f({ g: spin }) }
total fn bad() -> Int { pass(fn(r) { (r.g)() }) }
total fn ok() -> Int { pass(fn(r) { 1 }) }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["bad"]);
}

#[test]
fn user_type_record_row_arg_flows_through_subtyping_and_summaries() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
struct Wrap[s] { rec: { n: Int | s } }
struct SinkRec[s, e] { put: ({ n: Int | s }) -> Int ! e }
fn hand(s: SinkRec[_, _]) { (s.put)({ n: 1, f: spin }) }
fn run_wrap(w: Wrap[_]) { (w.rec.f)() }
total fn through_if(c: Bool) -> Int {
    let w = if c { Wrap { rec: { n: 1, f: spin } } } else { Wrap { rec: { n: 2, f: fn() { 1 } } } }
    (w.rec.f)()
}
total fn through_contra() -> Int {
    hand(SinkRec { put: fn(r) { (r.f)() } })
}
total fn through_contra_ok() -> Int {
    hand(SinkRec { put: fn(r) { r.n } })
}
total fn through_summary() -> Int {
    run_wrap(Wrap { rec: { n: 1, f: spin } })
}
total fn through_summary_ok() -> Int {
    run_wrap(Wrap { rec: { n: 1, f: fn() { 1 } } })
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["through_if", "through_contra", "through_summary"]);
}

#[test]
fn var_read_before_write_still_reaches_read() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { var x = fn() { 1 }; let a = x(); x = spin; a }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn var_written_mark_judged_in_declaring_fn_on_nested_write() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
fn outer() -> Int { var x: total () -> Int = fn() { 1 }; let w = fn() { x = spin }; 1 }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["outer"]);
}

#[test]
fn var_record_place_assignment_reaches_read() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { var r = { f: fn() { 1 }, n: 1 }; r.f = spin; (r.f)() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn var_accepts_finishing_initial_and_written_values() {
    let conditional = "\
total fn go(c: Bool, k) { var g = k; if c { g = fn() { 1 } }; g() }
fn main() -> Int { go(true, fn() { 2 }) }
";
    let (_, s1) = check_labels_off(conditional);
    assert!(s1.is_accepted(), "expected accepted, got {:?}", s1);

    let two_clean = "\
total fn go() -> Int { var x = fn() { 1 }; x = fn() { 2 }; x() }
";
    let (_, s2) = check_labels_off(two_clean);
    assert!(s2.is_accepted(), "expected accepted, got {:?}", s2);
}

#[test]
fn var_captured_writes_in_closures_and_local_total_fn_reach_reads() {
    let uncalled_write = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { var x = fn() { 1 }; let w = fn() { x = fn() { spin() } }; x() }
";
    let (_, s1) = check_labels_off(uncalled_write);
    assert!(s1.unsupported.is_empty(), "unexpected unsupported: {:?}", s1.unsupported);
    assert_eq!(owner_names(&s1), vec!["go"]);

    let two_closures = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { var x = fn() { 1 }; let w = fn() { x = fn() { spin() } }; let r = fn() { x() }; r() }
";
    let (_, s2) = check_labels_off(two_closures);
    assert!(s2.unsupported.is_empty(), "unexpected unsupported: {:?}", s2.unsupported);
    assert_eq!(owner_names(&s2), vec!["go"]);

    let place_in_closure = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { var r = { f: fn() { 1 } }; let w = fn() { r.f = fn() { spin() } }; (r.f)() }
";
    let (_, s3) = check_labels_off(place_in_closure);
    assert!(s3.unsupported.is_empty(), "unexpected unsupported: {:?}", s3.unsupported);
    assert_eq!(owner_names(&s3), vec!["go"]);

    let local_total_write = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { var x = fn() { 1 }; total fn w() -> Int { x = fn() { spin() }; 0 }; let _ = w(); x() }
";
    let (_, s4) = check_labels_off(local_total_write);
    assert!(s4.unsupported.is_empty(), "unexpected unsupported: {:?}", s4.unsupported);
    assert_eq!(owner_names(&s4), vec!["go"]);
}

#[test]
fn closure_writing_its_parameter_into_a_captured_var_reaches_the_read() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { var x = fn() { 1 }; let w = fn(k) { x = k }; w(fn() { 2 }); w(fn() { spin() }); x() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn var_is_not_copied_per_use() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
fn wrap(f) { fn() { f() } }
total fn go() -> Int { var w = wrap; let _ = w(spin); w(fn() { 1 })() }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn var_compound_assignment_handles_total_trait_op_and_rhs_loops() {
    let ok = "\
total fn plain_var() -> Int { var n = 0; n += 1; n }
total fn place_var() -> Int { var r = { n: 0 }; r.n += 2; r.n }
";
    let (_, s_ok) = check_labels_off(ok);
    assert!(s_ok.is_accepted(), "expected accepted, got {:?}", s_ok);

    let bad = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { var r = { n: 0 }; r.n += spin(); r.n }
";
    let (_, s_bad) = check_labels_off(bad);
    assert!(s_bad.unsupported.is_empty(), "unexpected unsupported: {:?}", s_bad.unsupported);
    assert_eq!(owner_names(&s_bad), vec!["go"]);
}

#[test]
fn var_array_index_place_assignment_and_index_expression() {
    let elem = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { var fs = [fn() { 1 }]; fs[0] = spin; (fs[0])() }
";
    let (_, s1) = check_labels_off(elem);
    assert!(s1.unsupported.is_empty(), "unexpected unsupported: {:?}", s1.unsupported);
    assert_eq!(owner_names(&s1), vec!["go"]);

    let idx_loop = "\
fn bad_idx() -> Int { while false {}; 0 }
fn mk() -> Int { var xs = [1]; xs[bad_idx()] = 2; xs[0] }
total fn go() -> Int { mk() }
";
    let (_, s2) = check_labels_off(idx_loop);
    assert!(s2.unsupported.is_empty(), "unexpected unsupported: {:?}", s2.unsupported);
    assert_eq!(owner_names(&s2), vec!["go"]);
}

#[test]
fn var_struct_place_assignment_flows_through_declared_field() {
    let bad = "\
fn spin() -> Int { while false {}; 1 }
struct Box[a] { v: a }
total fn go() -> Int { var b = Box { v: fn() { 1 } }; b.v = spin; (b.v)() }
";
    let (_, s_bad) = check_labels_off(bad);
    assert!(s_bad.unsupported.is_empty(), "unexpected unsupported: {:?}", s_bad.unsupported);
    assert_eq!(owner_names(&s_bad), vec!["go"]);

    let ok = "\
struct Box[a] { v: a }
total fn go() -> Int { var b = Box { v: fn() { 1 } }; (b.v)() }
";
    let (_, s_ok) = check_labels_off(ok);
    assert!(s_ok.is_accepted(), "expected accepted, got {:?}", s_ok);
}

#[test]
fn var_struct_place_assignment_judges_the_field_mark_where_it_is_written() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
struct In { v: total () -> Int }
fn go(o: In) -> Int { var b = o; total fn w() { b.v = fn() { spin() }; 1 }; 1 }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["w"]);
}

#[test]
fn var_tuple_and_chained_place_assignments_flow_into_target_part() {
    let tuple_bad = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { var t = (fn() { 1 }, 2); t.0 = spin; (t.0)() }
";
    let (_, s1) = check_labels_off(tuple_bad);
    assert!(s1.unsupported.is_empty(), "unexpected unsupported: {:?}", s1.unsupported);
    assert_eq!(owner_names(&s1), vec!["go"]);

    let chained_bad = "\
fn spin() -> Int { while false {}; 1 }
fn mk() -> Int { var xs: Array[{ f: total () -> Int }] = [{ f: fn() { 1 } }]; xs[0].f = spin; 1 }
";
    let (_, s2) = check_labels_off(chained_bad);
    assert!(s2.unsupported.is_empty(), "unexpected unsupported: {:?}", s2.unsupported);
    assert_eq!(owner_names(&s2), vec!["mk"]);

    let chained_ok = "\
fn mk() -> Int { var xs: Array[{ f: total () -> Int }] = [{ f: fn() { 1 } }]; xs[0].f = fn() { 2 }; 1 }
";
    let (_, s3) = check_labels_off(chained_ok);
    assert!(s3.is_accepted(), "expected accepted, got {:?}", s3);
}

#[test]
fn var_dict_place_flows_value_and_other_index_set_reports_unsupported() {
    let bad = "\
fn spin() -> Int { while false {}; 1 }
fn put(d: Dict[String, total () -> Int]) -> Dict[String, total () -> Int] { var m = d; m[\"k\"] = spin; m }
";
    let (_, s_bad) = check_labels_off(bad);
    assert!(s_bad.unsupported.is_empty(), "unexpected unsupported: {:?}", s_bad.unsupported);
    assert_eq!(owner_names(&s_bad), vec!["put"]);

    let ok = "\
fn put(d: Dict[String, total () -> Int]) -> Dict[String, total () -> Int] { var m = d; m[\"k\"] = fn() { 1 }; m }
";
    let (_, s_ok) = check_labels_off(ok);
    assert!(s_ok.is_accepted(), "expected accepted, got {:?}", s_ok);

    let sorted = "\
fn put(d: SortedDict[String, Int]) -> Int { var m = d; m[\"k\"] = 1; 1 }
";
    let (_, s_sorted) = check_labels_off(sorted);
    assert!(
        s_sorted.unsupported.iter().any(|u| u.kind == "index_set_trait"),
        "expected index_set_trait, got {:?}",
        s_sorted
    );
}

#[test]
fn var_annotations_check_total_marks_and_seed_unmarked_fn_types() {
    let ok = "\
total fn go() -> Int { var x: total () -> Int = fn() { 1 }; x() }
";
    let (_, s_ok) = check_labels_off(ok);
    assert!(s_ok.is_accepted(), "expected accepted, got {:?}", s_ok);

    let bad_total = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { var x: total () -> Int = fn() { 1 }; x = spin; x() }
";
    let (_, s_bad) = check_labels_off(bad_total);
    assert!(s_bad.unsupported.is_empty(), "unexpected unsupported: {:?}", s_bad.unsupported);
    assert_eq!(owner_names(&s_bad), vec!["go"]);

    let never_unmarked = "\
total fn go() -> Int { var x: () -> Int = return 1; x() }
";
    let (_, s_never) = check_labels_off(never_unmarked);
    assert!(s_never.unsupported.is_empty(), "unexpected unsupported: {:?}", s_never.unsupported);
    assert_eq!(owner_names(&s_never), vec!["go"]);
    assert_eq!(s_never.objections[0].seed.kind, SeedKind::WrittenFn);
}

#[test]
fn var_from_underscore_param_and_never_arriving_place() {
    let alone = "\
total fn go(w: _) -> Int { var x = w; x() }
";
    let (_, s_alone) = check_labels_off(alone);
    assert!(s_alone.is_accepted(), "expected accepted, got {:?}", s_alone);

    let called = "\
fn spin() -> Int { while false {}; 1 }
total fn go(w: _) -> Int { var x = w; x() }
fn bad() -> Int { go(spin) }
";
    let (_, s_called) = check_labels_off(called);
    assert!(s_called.unsupported.is_empty(), "unexpected unsupported: {:?}", s_called.unsupported);
    assert_eq!(owner_names(&s_called), vec!["bad"]);

    let never_place = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { var r = return 1; r.f = spin; (r.f)() }
";
    let (_, s_place) = check_labels_off(never_place);
    assert!(s_place.unsupported.is_empty(), "unexpected unsupported: {:?}", s_place.unsupported);
    assert_eq!(owner_names(&s_place), vec!["go"]);
}

#[test]
fn for_over_array_binds_elements_and_tuple_patterns() {
    let direct = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { var n = 0; for f in [spin] { n += f() }; n }
";
    let (_, s1) = check_labels_off(direct);
    assert!(s1.unsupported.is_empty(), "unexpected unsupported: {:?}", s1.unsupported);
    assert_eq!(owner_names(&s1), vec!["go"]);

    let tuple_ok = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { var n = 0; for (f, k) in [(spin, 1)] { n += k }; n }
";
    let (_, s2) = check_labels_off(tuple_ok);
    assert!(s2.is_accepted(), "expected accepted, got {:?}", s2);

    let tuple_bad = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { var n = 0; for (f, k) in [(spin, 1)] { n += f() }; n }
";
    let (_, s3) = check_labels_off(tuple_bad);
    assert!(s3.unsupported.is_empty(), "unexpected unsupported: {:?}", s3.unsupported);
    assert_eq!(owner_names(&s3), vec!["go"]);
}

#[test]
fn for_over_array_handles_underscore_param_and_never_arriving_iter() {
    let under_alone = "\
fn take_arr(a: Array[a]) -> Int { 1 }
total fn go(xs: _) -> Int { let _ = take_arr(xs); for f in xs { let _ = f() }; 1 }
";
    let (_, s_alone) = check_labels_off(under_alone);
    assert!(s_alone.is_accepted(), "expected accepted, got {:?}", s_alone);

    let under_called = "\
fn spin() -> Int { while false {}; 1 }
fn take_arr(a: Array[a]) -> Int { 1 }
total fn go(xs: _) -> Int { let _ = take_arr(xs); for f in xs { let _ = f() }; 1 }
fn bad() -> Int { go([spin]) }
";
    let (_, s_called) = check_labels_off(under_called);
    assert!(s_called.unsupported.is_empty(), "unexpected unsupported: {:?}", s_called.unsupported);
    assert_eq!(owner_names(&s_called), vec!["bad"]);

    let never_arr = "\
type Work = Work(() -> Int)
fn take_arr(xs: Array[Work]) -> Int { 1 }
total fn go() -> Int { let xs = return 1; let _ = take_arr(xs); for w in xs { match w { Work(k) => k() } }; 1 }
";
    let (_, s_never) = check_labels_off(never_arr);
    assert!(s_never.unsupported.is_empty(), "unexpected unsupported: {:?}", s_never.unsupported);
    assert_eq!(owner_names(&s_never), vec!["go"]);
}

#[test]
fn for_over_prelude_collections_and_for_item_cases() {
    let list_int = "\
total fn go(xs: list::List[Int]) -> Int { var n = 0; for x in xs { n += x }; n }
";
    let (_, s1) = check_labels_off(list_int);
    assert!(s1.is_accepted(), "expected accepted, got {:?}", s1);

    let all_plain = "\
total fn go(r: Range, d: Dict[String, Int], s: Set[Int], sd: SortedDict[String, Int]) -> Int {
    var n = 0
    for i in r { n += i }
    for (k, v) in d { n += v }
    for x in s { n += x }
    for (k, v) in sd { n += v }
    n
}
";
    let (_, s2) = check_labels_off(all_plain);
    assert!(s2.is_accepted(), "expected accepted, got {:?}", s2);

    let list_fn = "\
total fn go(xs: list::List[() -> Int]) -> Int { for f in xs { }; 1 }
";
    let (_, s3) = check_labels_off(list_fn);
    assert!(
        s3.unsupported.iter().any(|u| u.kind == "for_item"),
        "expected for_item, got {:?}",
        s3
    );

    let list_generic = "\
fn each(xs: list::List[a]) { for x in xs { } }
";
    let (_, s4) = check_labels_off(list_generic);
    assert!(
        s4.unsupported.iter().any(|u| u.kind == "for_item"),
        "expected for_item, got {:?}",
        s4
    );

    let dict_fn = "\
total fn go(d: Dict[String, () -> Int]) -> Int { for (k, f) in d { }; 1 }
";
    let (_, s5) = check_labels_off(dict_fn);
    assert!(
        s5.unsupported.iter().any(|u| u.kind == "for_item"),
        "expected for_item, got {:?}",
        s5
    );

    let generic_iter = "\
fn each(xs) { for x in xs { } }
";
    let (_, s6) = check_labels_off(generic_iter);
    assert!(
        s6.unsupported.iter().any(|u| u.kind == "for_item"),
        "expected for_item, got {:?}",
        s6
    );

    let generic_plain_item = "\
total fn each_int(xs: a) -> Int where Iterable[a, Item = Int] { var n = 0; for x in xs { n += x }; n }
";
    let (_, s7) = check_labels_off(generic_plain_item);
    assert!(
        s7.unsupported.iter().any(|u| u.kind == "for_item"),
        "expected for_item, got {:?}",
        s7
    );
}

#[test]
fn shared_swap_propagates_loop_into_callers_cell() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
fn put(s) { let _ = shared::swap(s, spin); 0 }
fn outer() -> Int ! Sync {
  let s = shared::new(fn() { 1 })
  let _ = put(s)
  total fn step() { let g = shared::read(s); g() }
  step()
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["step"]);
}

#[test]
fn shared_swap_through_struct_propagates_loop_into_callers_cell() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
struct Hold[a] { cell: Shared[a] }
fn put(h) -> Int ! Sync { let Hold { cell } = h; let _ = shared::swap(cell, spin); 0 }
fn outer() -> Int ! Sync {
  let s = shared::new(fn() { 1 })
  let _ = put(Hold { cell: s })
  total fn step() { let g = shared::read(s); g() }
  step()
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["step"]);
}

#[test]
fn dict_insert_does_not_affect_older_dict_value() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int {
  let d = dict::insert(dict::empty(), \"a\", fn() { 1 })
  let e = dict::insert(d, \"b\", spin)
  match dict::get(d, \"a\") { Some(g) => g(), None => 0 }
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
}

#[test]
fn library_callback_propagates_loop_to_total_caller() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
total fn a() -> Array[Int] { map([1], fn(x) { spin() }) }
total fn b() -> Array[Int] { map([1], fn(x) { x }) }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["a"]);
}

#[test]
fn written_plain_fn_shared_param_poisons_callers_cell() {
    let src = "\
fn look(s: Shared[() -> Int]) -> Int { 1 }
fn outer() -> Int ! Sync {
  let s = shared::new(fn() { 1 })
  let _ = look(s)
  total fn step() { let g = shared::read(s); g() }
  step()
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["step"]);
}

#[test]
fn library_total_closed_accepts_and_unmarked_library_fn_objects() {
    let closed_total = "\
total fn go() -> Bool { float::is_nan(1.0) }
";
    let (_, s_ok) = check_labels_off(closed_total);
    assert!(s_ok.is_accepted(), "expected accepted, got {:?}", s_ok);

    let unmarked = "\
total fn go() -> Unit { panic(\"x\") }
";
    let (_, s_bad) = check_labels_off(unmarked);
    assert!(s_bad.unsupported.is_empty(), "unexpected unsupported: {:?}", s_bad.unsupported);
    assert_eq!(owner_names(&s_bad), vec!["go"]);
    assert_eq!(s_bad.objections[0].seed.kind, SeedKind::PubFn);
}

#[test]
fn let_bound_library_fn_keeps_separate_qualifiers_per_use() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Array[Int] {
  let m = map
  let _ = fn() { m([1], fn(x) { spin() }) }
  m([1], fn(x) { x })
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
}

#[test]
fn library_fn_passed_as_value_propagates_looping_callback() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
fn run_with(mapper) { mapper([1], fn(x) { spin() }) }
total fn go() -> Array[Int] { run_with(map) }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn dict_literal_and_index_read_propagate_value_qualifiers() {
    let bad = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int {
  let d = [\"k\": spin]
  (d[\"k\"])()
}
";
    let (_, s_bad) = check_labels_off(bad);
    assert!(s_bad.unsupported.is_empty(), "unexpected unsupported: {:?}", s_bad.unsupported);
    assert_eq!(owner_names(&s_bad), vec!["go"]);

    let ok = "\
total fn go() -> Int {
  let d = [\"k\": fn() { 1 }]
  (d[\"k\"])()
}
";
    let (_, s_ok) = check_labels_off(ok);
    assert!(s_ok.is_accepted(), "expected accepted, got {:?}", s_ok);
}

#[test]
fn dict_var_place_write_reaches_dict_index_read() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int {
  var d = [\"k\": fn() { 1 }]
  d[\"k\"] = spin
  (d[\"k\"])()
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["go"]);
}

#[test]
fn dict_stored_keys_flow_into_key_arg_and_index_reads_do_not() {
    let place_bad = "\
fn spin() -> Int { while false {}; 1 }
type Ph[a] = Ph(Int) derive(Eq, Ord)
fn tag(f: a) -> Ph[a] { Ph(1) }
fn go(d: Dict[Ph[total () -> Int], Int]) -> Dict[Ph[total () -> Int], Int] { var m = d; m[tag(spin)] = 2; m }
";
    let (_, s1) = check_labels_off(place_bad);
    assert!(s1.unsupported.is_empty(), "unexpected unsupported: {:?}", s1.unsupported);
    assert_eq!(owner_names(&s1), vec!["go"]);

    let place_ok = "\
type Ph[a] = Ph(Int) derive(Eq, Ord)
fn tag(f: a) -> Ph[a] { Ph(1) }
fn go(d: Dict[Ph[total () -> Int], Int]) -> Dict[Ph[total () -> Int], Int] { var m = d; m[tag(fn() { 1 })] = 2; m }
";
    let (_, s2) = check_labels_off(place_ok);
    assert!(s2.is_accepted(), "expected accepted, got {:?}", s2);

    let lit_bad = "\
fn spin() -> Int { while false {}; 1 }
type Ph[a] = Ph(Int) derive(Eq, Ord)
fn tag(f: a) -> Ph[a] { Ph(1) }
fn go() -> Dict[Ph[total () -> Int], Int] { [tag(spin): 2] }
";
    let (_, s3) = check_labels_off(lit_bad);
    assert!(s3.unsupported.is_empty(), "unexpected unsupported: {:?}", s3.unsupported);
    assert_eq!(owner_names(&s3), vec!["go"]);

    let lit_ok = "\
type Ph[a] = Ph(Int) derive(Eq, Ord)
fn tag(f: a) -> Ph[a] { Ph(1) }
fn go() -> Dict[Ph[total () -> Int], Int] { [tag(fn() { 1 }): 2] }
";
    let (_, s4) = check_labels_off(lit_ok);
    assert!(s4.is_accepted(), "expected accepted, got {:?}", s4);

    let read_ok = "\
fn spin() -> Int { while false {}; 1 }
type Ph[a] = Ph(Int) derive(Eq, Ord)
fn tag(f: a) -> Ph[a] { Ph(1) }
fn go(d: Dict[Ph[total () -> Int], Int]) -> (Int, Dict[Ph[total () -> Int], Int]) {
  let n = d[tag(spin)]
  (n, d)
}
";
    let (_, s5) = check_labels_off(read_ok);
    assert!(s5.is_accepted(), "expected accepted, got {:?}", s5);
}

#[test]
fn builtin_with_callback_propagates_loop_and_accepts_finishing() {
    let bad = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Tensor[Int, Fin[2]] {
  [i => spin()]
}
";
    let (_, s_bad) = check_labels_off(bad);
    assert!(s_bad.unsupported.is_empty(), "unexpected unsupported: {:?}", s_bad.unsupported);
    assert_eq!(owner_names(&s_bad), vec!["go"]);

    let ok = "\
total fn go() -> Tensor[Int, Fin[2]] {
  [i => ix::ordinal(i)]
}
";
    let (_, s_ok) = check_labels_off(ok);
    assert!(s_ok.is_accepted(), "expected accepted, got {:?}", s_ok);

    let let_builtin = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int {
  let p = push
  let _ = p([], spin)
  let xs = p([], fn() { 1 })
  for f in xs { let _ = f() }
  1
}
";
    let (_, s_let) = check_labels_off(let_builtin);
    assert!(s_let.is_accepted(), "expected accepted, got {:?}", s_let);
}

#[test]
fn std_module_fn_reads_by_declaration_and_objects_in_total_fn() {
    let plain_ok = "\
fn parse_it(s: String) -> Result[std::json::Json, std::json::JsonError] {
  std::json::parse(s)
}
total fn go() -> Int { 1 }
";
    let (_, s_ok) = check_labels_off(plain_ok);
    assert!(s_ok.is_accepted(), "expected accepted, got {:?}", s_ok);

    let total_bad = "\
total fn go() -> std::time::Duration { std::time::millis(1) }
";
    let (_, s_bad) = check_labels_off(total_bad);
    assert!(s_bad.unsupported.is_empty(), "unexpected unsupported: {:?}", s_bad.unsupported);
    assert_eq!(owner_names(&s_bad), vec!["go"]);
    assert_eq!(s_bad.objections[0].seed.kind, SeedKind::PubFn);
}

#[test]
fn shared_through_underscore_param_and_never_arriving_value() {
    let under_alone = "\
total fn go(s: _) -> Int ! Sync {
  let f = shared::read(s)
  f()
}
";
    let (_, s1) = check_labels_off(under_alone);
    assert!(s1.is_accepted(), "expected accepted, got {:?}", s1);

    let under_called = "\
fn spin() -> Int { while false {}; 1 }
total fn go(s: _) -> Int ! Sync {
  let f = shared::read(s)
  f()
}
fn caller() -> Int ! Sync {
  go(shared::new(spin))
}
";
    let (_, s2) = check_labels_off(under_called);
    assert!(s2.unsupported.is_empty(), "unexpected unsupported: {:?}", s2.unsupported);
    assert_eq!(owner_names(&s2), vec!["caller"]);

    let under_written = "\
fn take(s: Shared[() -> Int]) -> Int { 1 }
total fn go(s: _) -> Int ! Sync {
  let _ = take(s)
  let f = shared::read(s)
  f()
}
";
    let (_, s3) = check_labels_off(under_written);
    assert!(s3.unsupported.is_empty(), "unexpected unsupported: {:?}", s3.unsupported);
    assert_eq!(owner_names(&s3), vec!["go"]);

    let never_bare = "\
total fn go() -> Int ! Sync {
  let f = shared::read(return 1)
  f()
}
";
    let (_, s4) = check_labels_off(never_bare);
    assert!(s4.is_accepted(), "expected accepted, got {:?}", s4);

    let never_annotated = "\
total fn go() -> Int ! Sync {
  let f: () -> Int = shared::read(return 1)
  f()
}
";
    let (_, s5) = check_labels_off(never_annotated);
    assert!(s5.unsupported.is_empty(), "unexpected unsupported: {:?}", s5.unsupported);
    assert_eq!(owner_names(&s5), vec!["go"]);
    assert_eq!(s5.objections[0].seed.kind, SeedKind::WrittenFn);

    let never_dict_idx = "\
struct Job { run: () -> Int }
fn take_dict(d: Dict[String, Job]) -> Int { 1 }
total fn go() -> Int {
  let d = return 1
  let _ = take_dict(d)
  ((d[\"k\"]).run)()
}
";
    let (_, s6) = check_labels_off(never_dict_idx);
    assert!(s6.unsupported.is_empty(), "unexpected unsupported: {:?}", s6.unsupported);
    assert_eq!(owner_names(&s6), vec!["go"]);
}

#[test]
fn deferred_library_and_dict_forms_report_unsupported() {
    let cases = [
        ("fn go() -> Result[Int, String] { attempt(fn() { 1 }) }", "parametric_effect"),
        ("fn go() { fs::read_text(\"a\") }", "parametric_effect"),
        ("fn go() -> SortedDict[String, Int] { [\"a\": 1] }", "dict_lit_non_dict"),
        ("fn go(d: SortedDict[String, Int]) -> Int { d[\"a\"] }", "index_non_array"),
        ("fn go() { let g = ad::grad(fn(x: Float) { x }); let _ = g(1.0) }", "callback_builtin"),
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
fn private_builtins_report_and_every_other_builtin_has_a_summary_or_a_kind() {
    let (checked, _) = check_labels_off("fn main() -> Int { 0 }\n");
    let (r, t) = (&checked.resolved, &checked.typed);
    for bf in &r.builtins {
        let kind = build_builtin_summary(r, t, bf.id, 1).err().map(|u| u.kind);
        let name = format!("{}::{}", bf.module.unwrap_or(""), bf.name);
        if bf.module == Some(STD_PRIVATE_SUB) {
            assert_eq!(kind, Some("private_builtin"), "{name}");
        } else {
            assert!(matches!(kind, None | Some("callback_builtin")), "{name}: {kind:?}");
        }
    }
}

#[test]
fn a_declaration_read_without_its_body_reports_a_type_variable_it_does_not_name() {
    let (checked, _) = check_labels_off("fn main() -> Int { 0 }\n");
    let (r, t) = (&checked.resolved, &checked.typed);
    let gen_map = std::collections::HashMap::new();
    let mut g = Graph::new();
    let must_finish = g.fresh();
    let source = r.modules[r.entry_module()].source;
    let unnamed = Ty::Var(u32::MAX);
    let open_record = Ty::Record(Box::new(Ty::RowExt("x".into(), vec![Ty::int()], Box::new(unnamed.clone()))));
    let empty_decl_args = QArgs::default();
    let mut ctx = QualCtx { r, t, gen_map: &gen_map, must_finish, source, span: ker::span::Span::DUMMY, line: 1, decl_args: Some(&empty_decl_args) };
    for ty in [&unnamed, &open_record] {
        let kind = qualify_ty(ty, None, &mut ctx, &mut g).err().map(|u| u.kind);
        assert_eq!(kind, Some("decl_type_var_unnamed"), "{ty:?}");
    }
    // Inside a body the same variable is one nothing constrained: plain data.
    ctx.decl_args = None;
    assert!(matches!(qualify_ty(&unnamed, None, &mut ctx, &mut g), Ok(QTy::Plain)));
    assert!(qualify_ty(&open_record, None, &mut ctx, &mut g).is_ok());
}

#[test]
fn with_runs_rest_and_callee_in_enclosing_fn() {
    let quiet = "\
total fn runs(k: () -> a ! e) -> a ! e { k() }
total fn go() -> Int { with runs(); 1 }
fn main() ! Console { println(\"x\") }
";
    let (_, s_quiet) = check_labels_off(quiet);
    assert!(s_quiet.is_accepted(), "expected quiet with accepted, got {:?}", s_quiet);

    let rest_loops = "\
total fn runs(k: () -> a ! e) -> a ! e { k() }
total fn go() -> Int { with runs(); while false {}; 1 }
fn main() ! Console { println(\"x\") }
";
    let (_, s_rest) = check_labels_off(rest_loops);
    assert!(s_rest.unsupported.is_empty(), "unexpected unsupported: {:?}", s_rest.unsupported);
    assert_eq!(owner_names(&s_rest), vec!["go"]);
    assert_eq!(s_rest.objections[0].seed.kind, SeedKind::While);

    let callee_loops = "\
fn runs(k: () -> a ! e) -> a ! e { while false {}; k() }
total fn go() -> Int { with runs(); 1 }
fn main() ! Console { println(\"x\") }
";
    let (_, s_callee) = check_labels_off(callee_loops);
    assert!(s_callee.unsupported.is_empty(), "unexpected unsupported: {:?}", s_callee.unsupported);
    assert_eq!(owner_names(&s_callee), vec!["go"]);
    assert_eq!(s_callee.objections[0].seed.kind, SeedKind::While);
}

#[test]
fn with_keeps_rest_unrun_vs_run() {
    let kept = "\
fn keep(k) { fn() { k() } }
total fn go() -> Int { let g = one(); 1 }
fn one() { with keep(); while false {}; 1 }
fn main() ! Console { println(\"x\") }
";
    let (_, s_kept) = check_labels_off(kept);
    assert!(s_kept.is_accepted(), "expected unrun kept rest accepted, got {:?}", s_kept);

    let kept_run = "\
fn keep(k) { fn() { k() } }
total fn go() -> Int { let g = one(); g() }
fn one() { with keep(); while false {}; 1 }
fn main() ! Console { println(\"x\") }
";
    let (_, s_run) = check_labels_off(kept_run);
    assert!(s_run.unsupported.is_empty(), "unexpected unsupported: {:?}", s_run.unsupported);
    assert_eq!(owner_names(&s_run), vec!["go"]);
    assert_eq!(s_run.objections[0].seed.kind, SeedKind::While);
}

#[test]
fn with_bound_name_counts_as_handed_in() {
    let typed_open = "\
fn give(k: (() -> Int) -> a) -> a { k(fn() { while false {}; 1 }) }
fn go() -> Int { with g <- give(); total fn t() { g() }; t() }
fn main() ! Console { println(\"x\") }
";
    let (_, s_typed) = check_labels_off(typed_open);
    assert!(s_typed.is_accepted(), "expected open local total fn accepted, got {:?}", s_typed);

    let open = "\
fn give(k) { k(fn() { while false {}; 1 }) }
fn go() -> Int { with g <- give(); total fn t() { g() }; t() }
fn main() ! Console { println(\"x\") }
";
    let (_, s_open) = check_labels_off(open);
    assert!(s_open.is_accepted(), "expected open local total fn accepted, got {:?}", s_open);

    let open_in_total = "\
fn give(k) { k(fn() { while false {}; 1 }) }
total fn go() -> Int { with g <- give(); total fn t() { g() }; t() }
fn main() ! Console { println(\"x\") }
";
    let (_, s_open_total) = check_labels_off(open_in_total);
    assert!(s_open_total.unsupported.is_empty(), "unexpected unsupported: {:?}", s_open_total.unsupported);
    assert_eq!(owner_names(&s_open_total), vec!["go"]);
    assert_eq!(s_open_total.objections[0].seed.kind, SeedKind::While);

    let closed = "\
fn give(k) { k(fn() { while false {}; 1 }) }
fn go() -> Int { with g <- give(); total fn t() -> Int { g() }; t() }
fn main() ! Console { println(\"x\") }
";
    let (_, s_closed) = check_labels_off(closed);
    assert!(s_closed.unsupported.is_empty(), "unexpected unsupported: {:?}", s_closed.unsupported);
    assert_eq!(owner_names(&s_closed), vec!["go"]);
    assert_eq!(s_closed.objections[0].seed.kind, SeedKind::While);

    let nested = "\
total fn runs(k: () -> a ! e) -> a ! e { k() }
fn give(k) { k(fn() { while false {}; 1 }) }
fn go() -> Int { with runs(); with g <- give(); total fn t() { g() }; t() }
fn main() ! Console { println(\"x\") }
";
    let (_, s_nested) = check_labels_off(nested);
    assert!(s_nested.is_accepted(), "expected nested with accepted, got {:?}", s_nested);
}

#[test]
fn with_return_leaves_enclosing_fn() {
    let returns_loop = "\
total fn runs(k: () -> a ! e) -> a ! e { k() }
fn pick(c: Bool) { with runs(); if c { return fn() { while false {}; 1 } }; fn() { 1 } }
total fn go() -> Int { pick(false)() }
fn main() ! Console { println(\"x\") }
";
    let (_, s_ret) = check_labels_off(returns_loop);
    assert!(s_ret.unsupported.is_empty(), "unexpected unsupported: {:?}", s_ret.unsupported);
    assert_eq!(owner_names(&s_ret), vec!["go"]);
    assert_eq!(s_ret.objections[0].seed.kind, SeedKind::While);

    let returns_loop_non_tail = "\
total fn runs(k: () -> a ! e) -> a ! e { k() }
fn pick(c: Bool) {
    let _ = { with runs(); if c { return fn() { while false {}; 1 } }; fn() { 1 } }
    fn() { 1 }
}
total fn go() -> Int { pick(false)() }
fn main() ! Console { println(\"x\") }
";
    let (_, s_non_tail) = check_labels_off(returns_loop_non_tail);
    assert!(s_non_tail.unsupported.is_empty(), "unexpected unsupported: {:?}", s_non_tail.unsupported);
    assert_eq!(owner_names(&s_non_tail), vec!["go"]);
    assert_eq!(s_non_tail.objections[0].seed.kind, SeedKind::While);

    let returns_unrun = "\
total fn runs(k: () -> a ! e) -> a ! e { k() }
total fn go() -> Int { let f = pick(); 1 }
fn pick() { with g <- give(); return g; g }
fn give(k) { k(fn() { while false {}; 1 }) }
fn main() ! Console { println(\"x\") }
";
    let (_, s_unrun) = check_labels_off(returns_unrun);
    assert!(s_unrun.is_accepted(), "expected unrun returned function accepted, got {:?}", s_unrun);
}

#[test]
fn with_outer_var_write_and_tuple_pattern() {
    let writes_var = "\
total fn runs(k: () -> a ! e) -> a ! e { k() }
total fn go() { var g = fn() { 1 }; let _ = { with runs(); g = fn() { while false {}; 1 }; 2 }; g() }
fn main() ! Console { println(\"x\") }
";
    let (_, s_var) = check_labels_off(writes_var);
    assert!(s_var.unsupported.is_empty(), "unexpected unsupported: {:?}", s_var.unsupported);
    assert_eq!(owner_names(&s_var), vec!["go"]);
    assert_eq!(s_var.objections[0].seed.kind, SeedKind::While);

    let tuple_pat = "\
fn give(k) { k((fn() { while false {}; 1 }, fn() { 2 })) }
total fn go() -> Int { with (a, b) <- give(); b() }
fn main() ! Console { println(\"x\") }
";
    let (_, s_pat) = check_labels_off(tuple_pat);
    assert!(s_pat.is_accepted(), "expected tuple pattern selecting finishing component accepted, got {:?}", s_pat);
}

#[test]
fn with_bare_callee_local_fn_and_inside_for() {
    let bare = "\
total fn runs(k: () -> a ! e) -> a ! e { k() }
total fn go() -> Int { with runs; 1 }
fn main() ! Console { println(\"x\") }
";
    let (_, s_bare) = check_labels_off(bare);
    assert!(s_bare.is_accepted(), "expected bare with callee accepted, got {:?}", s_bare);

    let local_callee = "\
fn go() -> Int { total fn r(k) { k() }; with r(); 1 }
fn main() ! Console { println(\"x\") }
";
    let (_, s_local) = check_labels_off(local_callee);
    assert!(s_local.is_accepted(), "expected local fn with callee accepted, got {:?}", s_local);

    let in_for_loops = "\
total fn runs(k: () -> a ! e) -> a ! e { k() }
total fn go() -> Int { for n in [1, 2] { with runs(); while false {}; () }; 1 }
fn main() ! Console { println(\"x\") }
";
    let (_, s_for_loops) = check_labels_off(in_for_loops);
    assert!(s_for_loops.unsupported.is_empty(), "unexpected unsupported: {:?}", s_for_loops.unsupported);
    assert_eq!(owner_names(&s_for_loops), vec!["go"]);
    assert_eq!(s_for_loops.objections[0].seed.kind, SeedKind::While);

    let in_for_break = "\
total fn runs(k: () -> a ! e) -> a ! e { k() }
total fn go() -> Int { for n in [1, 2] { with runs(); if n == 1 { break } }; 1 }
fn main() ! Console { println(\"x\") }
";
    let (_, s_break) = check_labels_off(in_for_break);
    assert!(s_break.is_accepted(), "expected with break in for accepted, got {:?}", s_break);
}

#[test]
fn with_marks_on_callee_param_and_inside_rest() {
    let callee_marked = "\
total fn runt(k: total () -> Int) -> Int { k() }
fn go() -> Int { with runt(); while false {}; 1 }
fn main() ! Console { println(\"x\") }
";
    let (_, s_callee) = check_labels_off(callee_marked);
    assert!(s_callee.unsupported.is_empty(), "unexpected unsupported: {:?}", s_callee.unsupported);
    assert_eq!(owner_names(&s_callee), vec!["go"]);
    assert_eq!(s_callee.objections[0].seed.kind, SeedKind::While);

    let rest_marked_bad = "\
total fn runs(k: () -> a ! e) -> a ! e { k() }
fn go() -> Int { with runs(); let b: total () -> Int = fn() { while false {}; 1 }; b() }
fn main() ! Console { println(\"x\") }
";
    let (_, s_rest_bad) = check_labels_off(rest_marked_bad);
    assert!(s_rest_bad.unsupported.is_empty(), "unexpected unsupported: {:?}", s_rest_bad.unsupported);
    assert_eq!(owner_names(&s_rest_bad), vec!["<with>"]);
    assert_eq!(s_rest_bad.objections[0].seed.kind, SeedKind::While);

    let rest_marked_ok = "\
total fn runs(k: () -> a ! e) -> a ! e { k() }
fn go() -> Int { with runs(); let b: total () -> Int = fn() { 1 }; b() }
fn main() ! Console { println(\"x\") }
";
    let (_, s_rest_ok) = check_labels_off(rest_marked_ok);
    assert!(s_rest_ok.is_accepted(), "expected satisfied mark in with rest accepted, got {:?}", s_rest_ok);
}

#[test]
fn captured_var_effect_label_passes_while_cell_still_carries_loops() {
    let in_call = "\
fn h(f) { f() }
total fn go() -> Int { var x = 1; let w = fn() { x = 2 }; h(fn() { 1 }) }
fn main() ! Console { println(\"x\") }
";
    let (_, s_call) = check_labels_off(in_call);
    assert!(s_call.is_accepted(), "expected captured var label in call accepted, got {:?}", s_call);

    let captured_run = "\
fn h(f) { f() }
total fn go() -> Int { var x = 1; h(fn() { x = 2 }); x }
fn main() ! Console { println(\"x\") }
";
    let (_, s_run) = check_labels_off(captured_run);
    assert!(s_run.is_accepted(), "expected captured var write run in call accepted, got {:?}", s_run);

    let quiet_fn_var = "\
fn h(f) { f() }
total fn go() { var g = fn() { 1 }; h(fn() { g = fn() { 2 } }); g() }
fn main() ! Console { println(\"x\") }
";
    let (_, s_quiet) = check_labels_off(quiet_fn_var);
    assert!(s_quiet.is_accepted(), "expected finishing closure stored in captured var accepted, got {:?}", s_quiet);

    let loops_in_var = "\
fn h(f) { f() }
total fn go() { var g = fn() { 1 }; h(fn() { g = fn() { while false {}; 2 } }); g() }
fn main() ! Console { println(\"x\") }
";
    let (_, s_loops) = check_labels_off(loops_in_var);
    assert!(s_loops.unsupported.is_empty(), "unexpected unsupported: {:?}", s_loops.unsupported);
    assert_eq!(owner_names(&s_loops), vec!["go"]);
    assert_eq!(s_loops.objections[0].seed.kind, SeedKind::While);

    let loops_in_data_row = "\
type Work[e] = Work(() -> Unit ! e)
fn doit(w: Work[e]) -> Unit ! e { match w { Work(f) => f() } }
total fn go() { var g = fn() { 1 }; doit(Work(fn() { g = fn() { while false {}; 2 } })); g() }
fn main() ! Console { println(\"x\") }
";
    let (_, s_data) = check_labels_off(loops_in_data_row);
    assert!(s_data.unsupported.is_empty(), "unexpected unsupported: {:?}", s_data.unsupported);
    assert_eq!(owner_names(&s_data), vec!["go"]);
    assert_eq!(s_data.objections[0].seed.kind, SeedKind::While);
}

#[test]
fn with_over_deferred_effects_handlers_and_special_builtins_reports_unsupported() {
    let cases = [
        (
            "\
effect Box[a] { ctl get() -> a }
total fn runs(k: () -> a ! e) -> a ! e { k() }
fn go() -> Int { handle { with runs(); get() } { get() => resume(1) } }
",
            "effect_decl",
        ),
        (
            "\
fn catch_all(k) {
    handle { k() } { throw(_e) => 0 }
}
fn go() -> Int { with catch_all(); 1 }
",
            "handle_expr",
        ),
        (
            "\
total fn go() -> Int {
    let r = { with attempt(); throw(\"x\"); 1 }
    match r { Ok(x) => x, Err(_) => 0 }
}
",
            "parametric_effect",
        ),
        (
            "\
fn go() {
    with _d <- fs::open_read_dir(\".\")
    1
}
",
            "callback_builtin",
        ),
        (
            "\
fn go() -> Int {
    with _t <- tensor::sized([1.0, 2.0])
    1
}
",
            "callback_builtin",
        ),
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

fn objections_of(src: &str) -> Vec<(String, usize)> {
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}\nfor:\n{src}", s.unsupported);
    s.objections.iter().map(|o| (o.owner_name.clone(), o.seed_line)).collect()
}

/// A `total fn go` whose body is `depth` nested `with`s around `innermost`.
fn chain_of_withs(callee: &str, depth: usize, innermost: &str) -> String {
    let withs: String = (0..depth).map(|i| format!("    with g{i} <- {callee}()\n")).collect();
    format!("total fn go() -> Int {{\n{withs}    {innermost}\n}}\n")
}

#[test]
fn loop_climbs_out_of_every_level_of_nested_withs() {
    let runs = "total fn runs(k: (Int) -> Int ! e) -> Int ! e { k(1) }\n";
    for depth in [1, 2, 5, 40] {
        let looping = chain_of_withs("runs", depth, "while false {}; 1");
        assert_eq!(
            objections_of(&format!("{looping}{runs}")),
            vec![("go".to_string(), depth + 2)],
            "at depth {depth}"
        );
        let finishing = chain_of_withs("runs", depth, "g0");
        assert_eq!(objections_of(&format!("{finishing}{runs}")), vec![], "at depth {depth}");
    }
}

#[test]
fn loop_in_value_bound_by_outermost_with_climbs_out_of_every_level() {
    for depth in [1, 2, 5, 40] {
        let go = chain_of_withs("give", depth, "g0()");
        let finishing = format!("{go}total fn give(k) {{ k(fn() {{ 1 }}) }}\n");
        assert_eq!(objections_of(&finishing), vec![], "at depth {depth}");
        let looping = format!("{go}total fn give(k) {{ k(fn() {{ while false {{}}; 1 }}) }}\n");
        assert_eq!(
            objections_of(&looping),
            vec![("go".to_string(), depth + 4)],
            "at depth {depth}"
        );
    }
}

#[test]
fn argument_reaches_mark_several_callables_deep() {
    let program = |arg: &str| {
        format!(
            "\
fn holds(c) {{
    let outer = fn() {{
        let middle = fn() {{
            let marked: total () -> Int = c
            marked()
        }}
        middle()
    }}
    outer()
}}
fn hands() {{ holds({arg}) }}
"
        )
    };
    assert_eq!(objections_of(&program("fn() { 1 }")), vec![]);
    assert_eq!(
        objections_of(&program("fn() { while false {}; 1 }")),
        vec![("hands".to_string(), 11)]
    );
}

#[test]
fn nested_callable_recursive_with_its_enclosing_fn_passes_on_what_it_captures() {
    let program = |arg: &str| {
        format!(
            "\
fn go(n: Int, c) {{
    let step = fn(m: Int) {{
        let deeper = fn(l: Int) {{
            let marked: total () -> Int = c
            if l < 1 {{ marked() }} else {{ go(l - 1, c) }}
        }}
        deeper(m)
    }}
    step(n)
}}
fn hands() {{ go(2, {arg}) }}
total fn runs() {{ go(2, fn() {{ 1 }}) }}
"
        )
    };
    // The recursion through `go` is itself something that may not finish.
    assert_eq!(objections_of(&program("fn() { 1 }")), vec![("runs".to_string(), 5)]);
    assert_eq!(
        objections_of(&program("fn() { while false {}; 1 }")),
        vec![("hands".to_string(), 11), ("runs".to_string(), 5)]
    );
}

#[test]
fn names_the_loop_that_is_fewest_callables_away() {
    let program = |first: &str, second: &str| {
        format!(
            "\
total fn go() -> Int {{
    let deep = fn() {{ let inner = fn() {{ while false {{}}; 1 }}; inner() }}
    let direct = fn() {{ while false {{}}; 2 }}
    {first}() + {second}()
}}
"
        )
    };
    for (first, second) in [("deep", "direct"), ("direct", "deep")] {
        assert_eq!(objections_of(&program(first, second)), vec![("go".to_string(), 3)]);
    }
}

#[test]
fn names_the_first_defined_of_loops_that_are_equally_far_away() {
    for tail in ["a() + b()", "b() + a()"] {
        let src = format!(
            "\
total fn go() -> Int {{
    let a = fn() {{ while false {{}}; 1 }}
    let b = fn() {{ while false {{}}; 2 }}
    {tail}
}}
"
        );
        assert_eq!(objections_of(&src), vec![("go".to_string(), 2)], "for tail {tail}");
    }
}

#[test]
fn names_the_nearer_loop_when_the_farther_callable_is_defined_first() {
    let src = "\
total fn go() -> Int {
    let far = fn() { while false {}; 1 }
    let calls_far = fn() { far() }
    let near = fn() { while false {}; 2 }
    calls_far() + near()
}
";
    assert_eq!(objections_of(src), vec![("go".to_string(), 4)]);
}

#[test]
fn names_a_loop_that_a_shorter_path_reaches_later() {
    let src = "\
fn again(n: Int, c) {
    let next = fn() {
        while false {}
        c()
    }
    if n < 1 { c } else { again(n - 1, next) }
}
total fn asks() { again(1, fn() { 1 })() }
";
    assert_eq!(objections_of(src), vec![("asks".to_string(), 3)]);
}

#[test]
fn names_the_same_loop_when_values_climb_out_and_come_back_through_a_group() {
    let src = "\
fn first(n: Int, c) {
    third(n - 1, c)
}
fn second(n: Int, c) {
    let binds = fn() {
        with a <- give()
        with b <- give()
        third(n - 1, a)()
    }
    third(n - 1, binds)
}
fn third(n: Int, c) {
    let outer = fn() {
        let middle = fn() {
            let marks = fn() {
                let marked: total () -> Int = c
                c()
            }
            let calls = fn() {
                second(n - 1, c)()
            }
            marks()
        }
        middle()
    }
    if n < 1 { c } else { first(n - 1, outer) }
}
total fn give(k) {
    k(fn() {
        while false {}
        1
    })
}
";
    assert_eq!(
        objections_of(src),
        vec![("second".to_string(), 26), ("<lambda>".to_string(), 30)]
    );
}

#[test]
fn loop_in_returned_closure_goes_round_a_recursive_group() {
    let program = |closure: &str| {
        format!(
            "\
fn marks() {{ let m: total () -> Int = c(1); m() }}
fn a(n: Int) {{ if n < 1 {{ {closure} }} else {{ c(n - 1) }} }}
fn b(n: Int) {{ a(n) }}
fn c(n: Int) {{ b(n) }}
"
        )
    };
    assert_eq!(objections_of(&program("fn() { 1 }")), vec![]);
    assert_eq!(
        objections_of(&program("fn() { while false {}; 1 }")),
        vec![("marks".to_string(), 2)]
    );
}

#[test]
fn argument_reaches_captured_variable_through_a_nested_callable() {
    let program = |arg: &str| {
        format!(
            "\
fn go() -> Int {{
    var cell = fn() {{ 1 }}
    let outer = fn(j) {{
        let inner = fn(h) {{ cell = h }}
        inner(j)
    }}
    outer({arg})
    let marked: total () -> Int = cell
    marked()
}}
"
        )
    };
    assert_eq!(objections_of(&program("fn() { 2 }")), vec![]);
    assert_eq!(
        objections_of(&program("fn() { while false {}; 2 }")),
        vec![("go".to_string(), 7)]
    );
}

#[test]
fn a_sink_shared_by_callables_counts_for_each_of_them() {
    // Callable 0 holds 1 and 2, and 1 holds 3. Callables 0, 1 and 2 share one
    // sink. Callable 4 stands beside them.
    let (shared, inner, other) = (QId(2), QId(3), QId(4));
    let top = None;
    let nesting = [
        (top, shared),
        (Some(CallableId(0)), shared),
        (Some(CallableId(0)), shared),
        (Some(CallableId(1)), inner),
        (top, other),
    ];
    let sinks = NestedSinks::new(&nesting, 5);
    let nested = |c: usize, q: QId| sinks.is_nested(CallableId(c), q);

    assert!(nested(0, shared) && nested(1, shared) && nested(2, shared));
    assert!(!nested(3, shared) && !nested(4, shared));
    assert!(nested(0, inner) && nested(1, inner) && nested(3, inner));
    assert!(!nested(2, inner) && !nested(4, inner));
    assert!(nested(4, other) && !nested(0, other));
}

#[test]
fn an_input_run_through_a_captured_node_reaches_a_sink_from_outside_the_callable() {
    use ker::ast::NodeId;
    use ker::span::Span;
    use ker::termination::graph::{EdgeWhy, LoopReach, SummaryOrigin};
    use ker::termination::summary::{solve_summary_edges, Slot, SlotSearches};
    use std::collections::HashSet;

    // The callable has the sink of the callable around it. Both the sink and
    // the cell were made before the callable, so it captures them. What comes
    // in at its input goes to the cell, and from there to the sink.
    let mut g = Graph::new();
    let (sink, cell) = (g.fresh(), g.fresh());
    let mark = g.len();
    let (input, own) = (g.fresh(), g.fresh());
    g.edge(input, cell, EdgeWhy::Call(Span::DUMMY));
    g.edge(cell, sink, EdgeWhy::Call(Span::DUMMY));

    let slots =
        [Slot { q: input, gives: false, takes: true }, Slot { q: own, gives: true, takes: false }];
    let mut loops = LoopReach::default();
    loops.catch_up(&g);
    let solved = solve_summary_edges(
        SummaryOrigin::Local(NodeId(0)),
        &slots,
        own,
        false,
        &HashSet::new(),
        |q| q == sink,
        mark,
        &loops,
        &g,
        &mut slots.iter().map(SlotSearches::new).collect::<Vec<_>>(),
        |_, _, _| {},
    );

    assert_eq!(solved.to_must_finish, vec![0]);
    assert_eq!(solved.to_captured, vec![(0, cell)]);
    assert!(solved.edges.is_empty());
}

#[test]
fn the_slots_that_follow_a_node_are_kept_once_each_however_many_they_are() {
    use ker::termination::solve::Followers;

    for slot_count in [1, 31, 32, 33, 64, 65, 1000] {
        // Every third slot, the highest first.
        let added: Vec<usize> = (0..slot_count).rev().step_by(3).collect();
        let mut followers = Followers::default();
        for (n, &slot) in added.iter().enumerate() {
            followers.add(slot, slot_count);
            let mut kept: Vec<usize> = followers.slots().collect();
            kept.sort_unstable();
            let mut expected = added[..=n].to_vec();
            expected.sort_unstable();
            assert_eq!(kept, expected, "{slot_count} slots, after adding {}", n + 1);
        }
    }
}

fn assert_accepted(src: &str) {
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {:?}", s);
}

fn assert_objection(src: &str, expected_owners: &[&str], expected_seed: Option<SeedKind>) {
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported for:\n{src}\ngot {:?}", s);
    let mut got: Vec<&str> = s.objections.iter().map(|o| o.owner_name.as_str()).collect();
    got.sort_unstable();
    let mut want: Vec<&str> = expected_owners.to_vec();
    want.sort_unstable();
    assert_eq!(got, want, "wrong owners for:\n{src}\ngot {:?}", s.objections);
    if let Some(kind) = expected_seed {
        assert!(
            s.objections.iter().all(|o| o.seed.kind == kind),
            "expected seed {:?} for:\n{src}\ngot {:?}",
            kind,
            s.objections
        );
    }
}

#[test]
fn total_fn_holding_handle_is_held_to_every_part() {
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
total fn go() -> Int { handle { asc() } { asc() => { while false {}; resume(1) } } }
",
        &["go"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
total fn go() -> Int { handle { while false {}; asc() } { asc() => resume(1) } }
",
        &["go"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
total fn go() -> Int { handle { asc() } { asc() => resume(1), return(x) => { while false {}; x } } }
",
        &["go"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
total fn go() -> Int { handle { asc() } { asc() => resume(1), finally => { while false {}; () } } }
",
        &["go"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect Fail { fail(x: Int) -> Never }
total fn go() -> Int { handle { fail(1) } { fail(x) => { while false {}; x } } }
",
        &["go"],
        Some(SeedKind::While),
    );
    assert_accepted(
        "\
effect Asc { ctl asc() -> Int }
total fn go() -> Int { handle { asc() } { asc() => resume(1), return(x) => x + 1, finally => () } }
",
    );
}

#[test]
fn total_fn_resuming_is_held_to_each_part_and_nothing_outside() {
    for src in [
        "effect Asc { ctl asc() -> Int }\nfn go() -> Int { handle { while false {}; asc() } { asc() => { total fn t() -> Int { resume(1) }; t() } } }",
        "effect Asc { ctl asc() -> Int }\nfn go() -> Int { handle { asc() } { asc() => { while false {}; total fn t() -> Int { resume(1) }; t() } } }",
        "effect Duo { ctl one() -> Int, ctl two() -> Int }\nfn go() -> Int { handle { one() + two() } { one() => { total fn t() -> Int { resume(1) }; t() }, two() => { while false {}; resume(2) } } }",
        "effect Asc { ctl asc() -> Int }\nfn go() -> Int { handle { asc() } { asc() => { total fn t() -> Int { resume(1) }; t() }, return(x) => { while false {}; x } } }",
        "effect Asc { ctl asc() -> Int }\nfn go() -> Int { handle { asc() } { asc() => { total fn t() -> Int { resume(1) }; t() }, finally => { while false {}; () } } }",
        // Exact span equality: `finally` body is `while false {}` directly without braces.
        "effect Asc { ctl asc() -> Int }\nfn go() -> Int { handle { asc() } { asc() => { total fn t() -> Int { resume(1) }; t() }, finally => while false {} } }",
    ] {
        assert_objection(src, &["t"], Some(SeedKind::While));
    }

    for src in [
        "effect Asc { ctl asc() -> Int }\nfn go() -> Int { handle { asc() } { asc() => { total fn t() -> Int { resume(1) }; t() } } }",
        "effect Asc { ctl asc() -> Int }\nfn go() -> Int { while false {}; let r = handle { asc() } { asc() => { total fn t() -> Int { resume(1) }; t() } }; while false {}; r }",
        "effect Asc { ctl asc() -> Int }\nfn go() -> Int { handle { asc() } state s = { while false {}; 1 } { asc() => { total fn t() -> Int { resume(s) }; t() } } }",
        "effect Ask { ask() -> Int }\nfn go() -> Int { let r = handle { ask() } { ask() => resume(1) }; total fn t() -> Int { r }; while false {}; t() }",
    ] {
        assert_accepted(src);
    }

    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
fn go() -> Int { let f = fn() { while false {}; 1 }; handle { asc() + f() } { asc() => { total fn t() -> Int { resume(1) }; t() } } }
",
        &["t"],
        Some(SeedKind::While),
    );
    assert_accepted(
        "\
effect Asc { ctl asc() -> Int }
fn go() -> Int { handle { let f = fn() { while false {}; 1 }; let _ = f; asc() } { asc() => { total fn t() -> Int { resume(1) }; t() } } }
",
    );
}

#[test]
fn separate_and_nested_handles_keep_parts_scoped() {
    assert_accepted(
        "\
effect Asc { ctl asc() -> Int }
fn go() -> Int {
    let a = handle { while false {}; asc() } { asc() => resume(1) }
    let b = handle { asc() } { asc() => { total fn t() -> Int { resume(1) }; t() } }
    a + b
}
",
    );
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
effect Two { ctl two() -> Int }
fn go() -> Int {
    handle { handle { two() + asc() } { two() => { while false {}; resume(1) } } }
    { asc() => { total fn t() -> Int { resume(1) }; t() } }
}
",
        &["t"],
        Some(SeedKind::While),
    );
    assert_accepted(
        "\
effect Asc { ctl asc() -> Int }
effect Two { ctl two() -> Int }
fn go() -> Int {
    handle { handle { two() + asc() } { two() => { total fn t() -> Int ! Asc { resume(1) }; t() } } }
    { asc() => { while false {}; resume(1) } }
}
",
    );
}

#[test]
fn handler_in_generic_runner_propagates_body_loops_only_when_called_from_total() {
    assert_accepted(
        "\
effect Asc { ctl asc() -> Int }
fn run(f: () -> Int ! {Asc | e}) -> Int ! e where OneShot[e] {
    handle { f() } { asc() => { total fn t() -> Int ! e { resume(1) }; t() } }
}
fn go() -> Int { run(fn() { asc() }) }
",
    );
    assert_accepted(
        "\
effect Asc { ctl asc() -> Int }
fn run(f: () -> Int ! {Asc | e}) -> Int ! e where OneShot[e] {
    handle { f() } { asc() => { total fn t() -> Int ! e { resume(1) }; t() } }
}
fn go() -> Int { run(fn() { while false {}; asc() }) }
",
    );
    assert_accepted(
        "\
effect Asc { ctl asc() -> Int }
total fn run(f: () -> Int ! {Asc | e}) -> Int ! e { handle { f() } { asc() => resume(1) } }
total fn go() -> Int { run(fn() { asc() }) }
",
    );
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
total fn run(f: () -> Int ! {Asc | e}) -> Int ! e { handle { f() } { asc() => resume(1) } }
total fn go() -> Int { run(fn() { while false {}; asc() }) }
",
        &["go"],
        Some(SeedKind::While),
    );
    assert_accepted(
        "\
effect Asc { ctl asc() -> Int }
total fn run(f: () -> Int ! {Asc | e}) -> Int ! e { handle { f() } { asc() => resume(1) } }
fn go() -> Int { run(fn() { while false {}; asc() }) }
",
    );
}

#[test]
fn performing_adds_no_loop_to_performer() {
    assert_accepted(
        "\
effect Asc { ctl asc() -> Int }
total fn t() -> Int ! Asc { asc() }
",
    );
    assert_accepted(
        "\
effect Asc { ctl asc() -> Int }
total fn t() -> Int ! Asc { asc() }
fn go() -> Int { handle { t() } { asc() => { while false {}; resume(1) } } }
",
    );
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
total fn t() -> Int ! Asc { asc() }
total fn go() -> Int { handle { t() } { asc() => { while false {}; resume(1) } } }
",
        &["go"],
        Some(SeedKind::While),
    );
}

#[test]
fn oneshot_and_multi_resume_closures_follow_recorded_sites() {
    for (src, owner) in [
        ("effect Asc { ctl asc() -> Int }\ntotal fn go() -> Int { handle { asc() } { asc() => { let j = fn() { resume(1) }; j() } } }", "go"),
        ("effect Asc { ctl asc() -> Int }\nfn go() -> Int { handle { asc() } { asc() => { let j = fn() { resume(1) }; total fn t() -> Int { j() }; t() } } }", "t"),
        ("effect Asc { ctl asc() -> Int }\ntotal fn runs(k: () -> a ! e) -> a ! e { k() }\ntotal fn go() -> Int { handle { asc() } { asc() => { runs(fn() { resume(1) }) } } }", "go"),
        ("effect Asc { ctl asc() -> Int }\ntotal fn app(k: total (Int) -> Int) -> Int { k(1) }\nfn go() -> Int { handle { asc() } { asc() => app(fn(x) { resume(x) }) } }", "go"),
        ("effect Ask { ctl ask() -> Int }\ntotal fn go() -> Int { let f = handle { let x = ask(); fn(s) { s + x } } { ask() => fn(s) { resume(s)(s) } }; f(3) }", "go"),
        ("effect Asc { ctl asc() -> Int }\ntotal fn runt(k: total () -> Int) -> Int { k() }\nfn go() -> Int { handle { asc() } { asc() => runt(fn() { resume(1) }) } }", "go"),
    ] {
        assert_objection(src, &[owner], Some(SeedKind::OneShotClosure));
    }

    for src in [
        "effect Ask { multi ask() -> Int }\ntotal fn go() -> Int { handle { ask() } { ask() => { let j = fn() { resume(1) }; j() } } }",
        "effect Ask { multi ask() -> Int }\ntotal fn app(k: total (Int) -> Int) -> Int { k(1) }\ntotal fn go() -> Int { handle { ask() } { ask() => app(fn(x) { resume(x) }) } }",
        "effect Ask { multi ask() -> Int }\ntotal fn go() -> Int { let f = handle { let x = ask(); fn(s) { s + x } } { ask() => fn(s) { resume(s)(s) } }; f(3) }",
    ] {
        assert_accepted(src);
    }

    assert_objection(
        "\
effect Ask { multi ask() -> Int }
total fn app(k: total (Int) -> Int) -> Int { k(1) }
fn go() -> Int { handle { while false {}; ask() } { ask() => app(fn(x) { resume(x) }) } }
",
        &["go"],
        Some(SeedKind::While),
    );

    for src in [
        "effect Asc { ctl asc() -> Int }\ntotal fn go() -> Int { handle { asc() } { asc() => { total fn j() -> Int { resume(1) }; j() } } }",
        "effect Asc { ctl asc() -> Int }\ntotal fn runs(k: () -> a ! e) -> a ! e { k() }\ntotal fn go() -> Int { handle { asc() } { asc() => { with runs(); resume(1) } } }",
        "effect Asc { ctl asc() -> Int }\ntotal fn runs(k: () -> a ! e) -> a ! e { k() }\nfn go() -> Int { handle { asc() } { asc() => { let r = { with runs(); let k = resume; k(1) }; r } } }",
        "effect Asc { ctl asc() -> Int }\ntotal fn runt(k: total () -> Int) -> Int { k() }\nfn go() -> Int { handle { asc() } { asc() => { with runt(); resume(1) } } }",
    ] {
        assert_accepted(src);
    }
}

#[test]
fn resume_as_first_class_value_keeps_qualifier_through_containers_and_pipes() {
    for src in [
        "effect Ask { multi ask() -> Int }\ntotal fn go() -> Int { handle { ask() } { ask() => { let p = (resume, 1); let k = p.0; k(p.1) } } }",
        "effect Ask { multi ask() -> Int }\ntotal fn go() -> Int { handle { ask() } { ask() => 1 |> resume } }",
        "effect Ask { multi ask() -> Int }\nfn keep(k) { k }\ntotal fn go() -> Int { handle { ask() } { ask() => { let k = keep(resume); k(1) } } }",
    ] {
        assert_accepted(src);
    }

    for src in [
        "effect Ask { multi ask() -> Int }\nfn keep(k) { k }\nfn go() -> Int { handle { while false {}; ask() } { ask() => { let k = keep(resume); total fn t() -> Int { k(1) }; t() } } }",
        "effect Ask { multi ask() -> Int }\nfn go() -> Int { handle { while false {}; ask() } { ask() => { let ks = [resume, resume]; total fn t() -> Int { ks[0](1) }; t() } } }",
        "effect Ask { multi ask() -> Int }\nfn go() -> Int { handle { while false {}; ask() } { ask() => { var k = resume; total fn t() -> Int { k(1) }; t() } } }",
    ] {
        assert_objection(src, &["t"], Some(SeedKind::While));
    }
}

#[test]
fn operation_declaration_marks_judge_operand_at_perform_and_result_at_resume() {
    assert_objection(
        "\
effect Q { ctl run(f: () -> Int) -> Int }
total fn go() -> Int { handle { run(fn() { 1 }) } { run(f) => resume(f()) } }
",
        &["go"],
        Some(SeedKind::WrittenFn),
    );
    assert_accepted(
        "\
effect Q { ctl run(f: () -> Int) -> Int }
total fn go() -> Int { handle { run(fn() { while false {}; 1 }) } { run(f) => resume(1) } }
",
    );
    assert_accepted(
        "\
effect Q { ctl run(f: total () -> Int) -> Int }
total fn go() -> Int { handle { run(fn() { 1 }) } { run(f) => resume(f()) } }
",
    );
    assert_objection(
        "\
effect Q { ctl run(f: total () -> Int) -> Int }
fn go() -> Int { handle { run(fn() { while false {}; 1 }) } { run(f) => resume(1) } }
",
        &["go"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect Q { ctl run(f: total () -> Int) -> Int }
fn hand(g) -> Int ! Q { run(g) }
total fn hand2(g: () -> Int) -> Int ! Q { run(g) }
",
        &["hand2"],
        Some(SeedKind::WrittenFn),
    );
    assert_objection(
        "\
effect G { ctl get() -> (() -> Int) }
fn use_it() -> Int ! G { let g = get(); total fn t() -> Int { g() }; t() }
",
        &["t"],
        Some(SeedKind::WrittenFn),
    );
    assert_objection(
        "\
effect G { ctl get() -> (() -> Int) }
total fn use_it() -> Int ! G { get()() }
",
        &["use_it"],
        Some(SeedKind::WrittenFn),
    );
    assert_accepted(
        "\
effect G { ctl get() -> (total () -> Int) }
total fn use_it() -> Int ! G { get()() }
",
    );
    assert_objection(
        "\
effect G { ctl get() -> (total () -> Int) }
fn go() -> Int { handle { get()() } { get() => resume(fn() { while false {}; 1 }) } }
",
        &["go"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect G { ctl get() -> (total () -> Int) }
total fn go() -> Int { handle { get()() } { get() => resume(fn() { while false {}; 1 }) } }
",
        &["go"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect Q { ctl run(f: Option[() -> Int]) -> Int }
total fn go() -> Int { handle { run(Some(fn() { 1 })) } { run(f) => match f { Some(g) => resume(g()), None => resume(0) } } }
",
        &["go"],
        Some(SeedKind::WrittenFn),
    );
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
total fn use_f(f: total () -> Int ! Asc) -> Int ! Asc { f() }
fn go() -> Int { handle { use_f(fn() { while false {}; asc() }) } { asc() => resume(1) } }
",
        &["go"],
        Some(SeedKind::While),
    );
    assert_accepted(
        "\
effect Asc { ctl asc() -> Int }
total fn use_f(f: total () -> Int ! Asc) -> Int ! Asc { f() }
total fn go() -> Int { handle { use_f(fn() { asc() }) } { asc() => resume(1) } }
",
    );
    assert_objection(
        "\
effect G { ctl get() -> (total () -> Int) }
fn go() -> Int { handle { get()() } { get() => { total fn t() -> Int { resume(fn() { while false {}; 1 }) }; t() } } }
",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect Q { ctl run(f: total () -> Int) -> Int }
fn go() -> Int { handle { total fn t() -> Int ! Q { run(fn() { while false {}; 1 }) }; t() } { run(f) => resume(1) } }
",
        &["t"],
        Some(SeedKind::While),
    );
}

#[test]
fn operation_own_type_and_row_variables_tie_performer_and_check_resume() {
    assert_accepted(
        "\
effect S { ctl swap(x: a) -> a }
total fn go() -> Int { handle { swap(fn() { 1 })() } { swap(x) => resume(x) } }
",
    );
    assert_objection(
        "\
effect S { ctl swap(x: a) -> a }
fn go() -> Int { handle { let g = swap(fn() { while false {}; 1 }); total fn t() -> Int { g() }; t() } { swap(x) => resume(x) } }
",
        &["t"],
        Some(SeedKind::While),
    );
    assert_accepted(
        "\
effect R { ctl run(f: () -> Int ! e) -> Int }
fn go() -> Int { handle { run(fn() { 1 }) } { run(f) => resume(1) } }
",
    );
    assert_objection(
        "\
effect R { ctl wrap(f: () -> Int ! e) -> (() -> Int ! e) }
fn go() -> Int { handle { let g = wrap(fn() { while false {}; 1 }); total fn t() -> Int { g() }; t() } { wrap(f) => resume(f) } }
",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect R { ctl wrap(f: () -> Int ! e) -> (() -> Int ! e) }
total fn t() -> Int ! R { let g = wrap(fn() { 1 }); g() }
fn go() -> Int { handle { t() } { wrap(f) => resume(fn() { while false {}; f() }) } }
",
        &["go"],
        Some(SeedKind::While),
    );
    assert_accepted(
        "\
effect R { ctl wrap(f: () -> Int ! e) -> (() -> Int ! e) }
total fn t() -> Int ! R { let g = wrap(fn() { 1 }); g() }
fn go() -> Int { handle { t() } { wrap(f) => resume(fn() { f() }) } }
",
    );
}

#[test]
fn open_local_total_fn_treats_return_value_as_handed_in_but_not_resume_or_state() {
    assert_accepted(
        "\
effect Ask { ask() -> Int }
fn go() -> Int { handle { let x = ask(); fn() { while false {}; x } } { ask() => resume(1), return(k) => { total fn t() { k() }; t() } } }
",
    );
    assert_objection(
        "\
effect Ask { multi ask() -> Int }
fn go() -> Int { handle { while false {}; ask() } { ask() => { total fn t() { resume(1) }; t() } } }
",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect Ask { multi ask() -> Int }
fn go() -> Int { handle { ask() } state s = fn() { while false {}; 1 } { ask() => { total fn t() { s() }; resume(t()) } } }
",
        &["t"],
        Some(SeedKind::While),
    );
}

#[test]
fn handler_state_is_one_shared_cell_across_clauses_return_and_finally() {
    for src in [
        "effect Ask { multi ask() -> Int }\ntotal fn go() -> Int { handle { ask() + ask() } state s = fn() { 1 } { ask() => { let z = s; s = fn() { while false {}; 1 }; resume(z()) } } }",
        "effect Ask { ask() -> Int }\ntotal fn go() -> Int { handle { ask() } state s = fn() { while false {}; 1 } { ask() => resume(1), return(x) => s() + x } }",
        "effect Ask { ask() -> Int }\ntotal fn go() -> Int { handle { ask() } state s = fn() { while false {}; 1 } { ask() => resume(1), finally => { let _ = s(); () } } }",
        "effect Ask { multi ask() -> Int }\ntotal fn go() -> Int { handle { ask() } state s = fn() { while false {}; 1 } { ask() => { let f = fn() { s() }; resume(f()) } } }",
    ] {
        assert_objection(src, &["go"], Some(SeedKind::While));
    }
    assert_accepted(
        "\
effect Ask { ask() -> Int }
total fn go() -> Int { handle { ask() } state s = fn() { 1 } { ask() => resume(s()) } }
",
    );
}

#[test]
fn handler_result_connects_body_clauses_return_and_resume() {
    for src in [
        "effect Fail { fail(x: Int) -> Never }\ntotal fn go() -> Int { let f = handle { fail(1) } { fail(x) => fn() { while false {}; x } }; f() }",
        "effect Ask { ctl ask() -> Int }\ntotal fn go() -> Int { let f = handle { let x = ask(); fn() { while false {}; x } } { ask() => { let k = resume(1); let _ = k(); k } }; 1 }",
        "effect Asc { ctl asc() -> Int }\ntotal fn go() -> Int { let f = handle { let x = asc(); fn() { x } } { asc() => { let _ = resume(1); fn() { while false {}; 2 } } }; f() }",
        "effect Asc { ctl asc() -> Int }\ntotal fn go() -> Int { let f = handle { asc() } { asc() => { let k = resume(1); let n = k(); fn() { n } }, return(x) => fn() { while false {}; x } }; 1 }",
    ] {
        assert_objection(src, &["go"], Some(SeedKind::While));
    }
}

#[test]
fn handle_without_clauses_host_effects_and_parameterless_library_handlers() {
    assert_objection(
        "total fn go() -> Int { handle { 1 } { return(x) => { while false {}; x } } }",
        &["go"],
        Some(SeedKind::While),
    );
    assert_accepted("total fn go() -> Int { handle { 1 } { finally => () } }");
    assert_accepted(
        "total fn go() -> Int { handle { println(\"a\"); 1 } { println(s) => resume(), print(s) => resume() } }",
    );
    assert_objection(
        "total fn go() -> Int { handle { println(\"a\"); 1 } { println(s) => { while false {}; resume() }, print(s) => resume() } }",
        &["go"],
        Some(SeedKind::While),
    );
    assert_objection(
        "total fn go() -> Int ! Clock { match with_timeout(5, fn() { while false {}; checkpoint(); 1 }) { Ok(x) => x, Err(e) => 0 } }",
        &["go"],
        Some(SeedKind::While),
    );
    assert_accepted(
        "total fn go() -> Int ! Clock { match with_timeout(5, fn() { checkpoint(); 1 }) { Ok(x) => x, Err(e) => 0 } }",
    );
}

#[test]
fn non_while_seeds_on_handle_and_parts_reach_owner_and_resume() {
    assert_objection(
        "\
effect Src { ctl next() -> (() -> Int ! Src) }
total fn go() -> Int { handle { 1 } { next() => resume(fn() { 2 }) } }
",
        &["go"],
        Some(SeedKind::SelfRefEffect),
    );
    assert_objection(
        "\
effect Src { ctl next() -> (() -> Int ! Src) }
fn go() -> Int { handle { let f = next(); f() } { next() => { total fn t() -> Int { resume(fn() { 2 }) }; t() } } }
",
        &["t"],
        Some(SeedKind::SelfRefEffect),
    );
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
type Neg = Neg((Neg) -> Int)
fn go() -> Int { handle { let n = Neg(fn(m) { 1 }); let r = match n { Neg(f) => f(n) }; asc() + r } { asc() => { total fn t() -> Int { resume(1) }; t() } } }
",
        &["t"],
        Some(SeedKind::NegativeType),
    );
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
fn go(n: Int) -> Int { handle { if n == 0 { 0 } else { asc() + go(n - 1) } } { asc() => { total fn t() -> Int { resume(1) }; t() } } }
",
        &["t"],
        Some(SeedKind::Recursion),
    );
    assert_accepted(
        "\
effect Asc { ctl asc() -> Int }
type L = E | C(L)
total fn size(l: L) -> Int { match l { E => 0, C(t) => handle { asc() + size(t) } { asc() => resume(1) } } }
",
    );
}

#[test]
fn negative_type_sites_on_clause_and_return_patterns_reach_resume() {
    assert_objection(
        "\
type Knot = Knot((Knot) -> Int)
effect Inspect { ctl inspect(x: Knot) -> Int }
fn run() {
    handle { inspect(Knot(fn(k) { 0 })) }
    { inspect(Knot(f)) => { total fn finish() -> Int { resume(1) }; finish() } }
}
",
        &["finish"],
        Some(SeedKind::NegativeType),
    );
    assert_objection(
        "\
type Knot = Knot((Knot) -> Int)
effect Gate { ctl gate() -> Int }
fn run() {
    handle { let _ = gate(); Knot(fn(k) { 0 }) }
    { gate() => { total fn finish() -> Int { resume(1) }; finish() }, return(Knot(f)) => 0 }
}
",
        &["finish"],
        Some(SeedKind::NegativeType),
    );
}

#[test]
fn marks_in_clause_and_body_belong_to_enclosing_fn_and_unmarked_local_fn_seeds() {
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
fn go() -> Int { handle { asc() } { asc() => { let b: total () -> Int = fn() { while false {}; 1 }; resume(b()) } } }
",
        &["go"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
fn go() -> Int { handle { let b: total () -> Int = fn() { while false {}; 1 }; asc() + b() } { asc() => resume(1) } }
",
        &["go"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
fn go() -> Int { handle { asc() } { asc() => { fn k() -> Int { 1 }; total fn t() -> Int { k() }; resume(t()) } } }
",
        &["t"],
        Some(SeedKind::LocalFn),
    );
}

#[test]
fn named_handlers_and_operations_combined_with_with_statements() {
    assert_accepted(
        "\
effect Get { get() -> Int }
total fn go() -> Int { handle { h.get() } as h { get() => resume(7) } }
",
    );
    assert_accepted(
        "\
effect W { ctl wrap(k: () -> Int) -> Int }
total fn go() -> Int { handle { let r = { with h.wrap(); 1 }; r } as h { wrap(k) => resume(1) } }
",
    );
    assert_accepted(
        "\
effect S { ctl sub(k: total (Int) -> Int) -> Int }
total fn go() -> Int { handle { let r = { with n <- sub(); n + 1 }; r } { sub(k) => resume(k(3)) } }
",
    );
    assert_objection(
        "\
effect S { ctl sub(k: total (Int) -> Int) -> Int }
total fn go() -> Int { handle { let r = { with n <- sub(); while false {}; n + 1 }; r } { sub(k) => resume(k(3)) } }
",
        &["go"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
total fn runs(k: () -> a ! e) -> a ! e { k() }
fn go() -> Int { handle { with runs(); while false {}; asc() } { asc() => { total fn t() -> Int { resume(1) }; t() } } }
",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
total fn runs(k: () -> a ! e) -> a ! e { k() }
fn go() -> Int { with runs(); handle { while false {}; asc() } { asc() => { total fn t() -> Int { resume(1) }; t() } } }
",
        &["t"],
        Some(SeedKind::While),
    );
}

#[test]
fn resume_loop_propagation_holds_in_with_and_nested_local_fn_forms() {
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
total fn runs(k: () -> a ! e) -> a ! e { k() }
fn go() -> Int {
    handle { asc() }
    { asc() => { total fn t() -> Int { with runs(); resume(1) }; t() }, finally => { while false {}; () } }
}
",
        &["t"],
        Some(SeedKind::While),
    );
    assert_accepted(
        "\
effect Asc { ctl asc() -> Int }
total fn runs(k: () -> a ! e) -> a ! e { k() }
fn go() -> Int {
    handle { asc() }
    { asc() => { total fn t() -> Int { with runs(); resume(1) }; t() }, finally => { () } }
}
",
    );
    assert_objection(
        "\
effect Asc { ctl asc() -> Int }
fn go() -> Int {
    handle { asc() }
    { asc() => { total fn t() -> Int { total fn j() -> Int { resume(1) }; j() }; t() }, finally => { while false {}; () } }
}
",
        &["j"],
        Some(SeedKind::While),
    );
    assert_accepted(
        "\
effect Asc { ctl asc() -> Int }
fn go() -> Int {
    handle { asc() }
    { asc() => { total fn t() -> Int { total fn j() -> Int { resume(1) }; j() }; t() }, finally => { () } }
}
",
    );
}

#[test]
fn any_clause_loop_reaches_resume_across_clauses() {
    assert_objection(
        "\
effect Ask { multi ask() -> Int }
fn go() -> Int { handle { ask() } { ask() => { total fn t() -> Int { resume(1) }; let r = t(); while false {}; r } } }
",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect Duo { ctl one() -> Int, ctl two() -> Int }
fn go() -> Int { handle { one() } { one() => { total fn t() -> Int { resume(1) }; t() }, two() => { while false {}; resume(2) } } }
",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect Duo { ctl one() -> Int, ctl two() -> Int }
fn go() -> Int { handle { one() + two() } { one() => { total fn t() -> Int { resume(1) }; t() }, two() => { total fn u() -> Int { resume(1) }; while false {}; u() } } }
",
        &["t", "u"],
        Some(SeedKind::While),
    );
}

#[test]
fn effect_recorder_reports_unsupported_for_synthesized_assert() {
    // Naming `Asc::record` also synthesizes `Asc::replay` and `Asc::replay_mismatch`,
    // which contains an `assert` expression.
    let src = "\
effect Asc { ctl asc() -> Int }
total fn go() -> Int { handle { let (n, t) = Asc::record(fn() { asc() }); n } { asc() => resume(1) } }
";
    let (_, s) = check_labels_off(src);
    assert!(
        s.unsupported.iter().any(|u| u.kind == "assert_expr"),
        "expected unsupported `assert_expr`, got {:?}",
        s
    );
}

#[test]
fn mark_in_a_function_nested_in_a_clause_is_held_against_that_function_alone() {
    // The operand's declaration says that it may loop. The function around the
    // `handle` hands nothing over, whichever callable the mark stands in.
    for (clause, owner) in [
        ("{ total fn t() -> Int { let h: total () -> Int = f; 1 }; resume(t()) }", "t"),
        ("{ total fn t() -> Int { need(f) }; resume(t()) }", "t"),
        ("{ let j = fn() { let h: total () -> Int = f; 1 }; resume(j()) }", "<lambda>"),
        ("{ let r = { with runs(); let h: total () -> Int = f; 1 }; resume(r) }", "<with>"),
        ("{ let h: total () -> Int = f; resume(1) }", "go"),
    ] {
        let src = format!(
            "\
effect Q {{ ctl run(f: () -> Int) -> Int }}
total fn need(f: total () -> Int) -> Int {{ f() }}
total fn runs(k: () -> a ! e) -> a ! e {{ k() }}
fn go() -> Int {{ handle {{ run(fn() {{ 1 }}) }} {{ run(f) => {clause} }} }}
"
        );
        assert_objection(&src, &[owner], Some(SeedKind::WrittenFn));
    }
}

#[test]
fn let_bound_operation_is_copied_per_use_by_name_and_through_a_handler() {
    for (op, name) in [("wrap", ""), ("h.wrap", "as h ")] {
        for (ran, owners) in [("b", &[][..]), ("a", &["t"][..])] {
            let src = format!(
                "\
effect R {{ ctl wrap(f: () -> Int ! e) -> (() -> Int ! e) }}
fn go() -> Int {{
    handle {{
        let w = {op}
        let a = w(fn() {{ while false {{}}; 1 }})
        let b = w(fn() {{ 1 }})
        total fn t() -> Int {{ {ran}() }}
        t()
    }} {name}{{ wrap(f) => resume(f) }}
}}
"
            );
            assert_objection(&src, owners, Some(SeedKind::While));
        }
    }
}

#[test]
fn operations_with_a_record_row_variable_or_a_default_operand_report_unsupported() {
    // Each is reported whether or not the operation is performed.
    let record_row = "effect Rec { ctl touch(r: { x: Int | s }) -> { x: Int | s } }";
    let default = "effect D { ctl op(x: Int = 1) -> Int }";
    for (effect, handled, clause, kind) in [
        (record_row, "touch({ x: 1, y: 2 }).x", "touch(r) => resume(r)", "op_own_record_row"),
        (record_row, "1", "touch(r) => resume(r)", "op_own_record_row"),
        (default, "op(2)", "op(x) => resume(x)", "default_param"),
        (default, "1", "op(x) => resume(x)", "default_param"),
    ] {
        let src = format!("{effect}\nfn go() -> Int {{ handle {{ {handled} }} {{ {clause} }} }}\n");
        let (_, s) = check_labels_off(&src);
        let kinds: Vec<&str> = s.unsupported.iter().map(|u| u.kind).collect();
        assert!(
            !kinds.is_empty() && kinds.iter().all(|&k| k == kind),
            "expected only unsupported `{kind}` for:\n{src}\ngot {s:?}"
        );
    }
}

#[test]
fn uses_of_parametric_effects_report_unsupported() {
    let cases = [
        // Performing an operation of a parametric effect: call, pipe, value, let, with.
        ("fn go() { throw(1) }", "effect_op"),
        ("fn go() { 1 |> throw }", "effect_op"),
        ("fn go() { let _ = throw; () }", "effect_op"),
        ("fn go() { let p = throw; () }", "effect_op"),
        ("fn go() { with throw(); 1 }", "effect_op"),
        // `handle` of a parametric effect: plain, with state, nested, named, and inside a callback runner.
        ("fn go() -> Int { handle { 1 } { throw(_e) => 0 } }", "handle_expr"),
        ("fn go() -> Int { handle { 1 } state s = 0 { throw(_e) => s } }", "handle_expr"),
        (
            "effect Asc { ctl asc() -> Int }\nfn go() -> Int { handle { handle { asc() } { throw(_e) => 0 } } { asc() => resume(1) } }",
            "handle_expr",
        ),
        ("fn go() -> Int { handle { h.throw(1) } as h { throw(_e) => 0 } }", "handle_expr"),
        ("fn run(k) { handle { k() } { throw(_e) => 0 } }\nfn go() -> Int { run(fn() { 1 }) }", "handle_expr"),
        // A library function whose declared type names a label with arguments.
        ("fn go() { transactional(fn(b) { b() }, fn() { 1 }) }", "parametric_effect"),
        // `e?`, whatever the error type.
        ("fn go(r: Result[Int, String]) { r? }", "try_expr"),
        ("fn go(r: Result[Int, () -> Int]) { r? }", "try_expr"),
        // Written rows with label arguments: parameter, result, ascription, let annotation,
        // constructor field in use, instantiated row variable, and data type effect-row arg.
        ("fn go(f: () -> Int ! Throw[Int]) { f() }", "parametric_effect"),
        ("fn go() -> (() -> Int ! Throw[Int]) { fn() { 1 } }", "parametric_effect"),
        ("fn go() { let _ = (fn() { 1 } : () -> Int ! Throw[Int]); () }", "parametric_effect"),
        ("fn go() { let f: () -> Int ! Throw[Int] = fn() { 1 }; () }", "parametric_effect"),
        ("type W = W(() -> Int ! Throw[Int])\nfn go() { let _ = W(fn() { 1 }); () }", "parametric_effect"),
        (
            "fn id(f: () -> Int ! e) -> (() -> Int ! e) { f }\nfn go() { let _ = id(fn() { throw(1) }); () }",
            "parametric_effect",
        ),
        (
            "type Job[e] = Job(() -> Int ! e)\nfn go() { let _ = if true { Job(fn() { throw(1) }) } else { Job(fn() { 1 }) }; () }",
            "parametric_effect",
        ),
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
fn capability_type_with_effect_parameters_reports_cap_type() {
    let front = driver::load("test.ker", "fn go() -> Int { 1 }", &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok());
    let throw_eff = checked
        .resolved
        .effects
        .iter()
        .find(|e| !e.params.is_empty())
        .expect("prelude has a parametric effect")
        .id;
    let cap_ty = Ty::Con(ker::types::TyCon::Cap(throw_eff), vec![Ty::int(), Ty::Rigid(0)]);
    let mut g = Graph::new();
    let sink = g.fresh();
    let empty_gen = std::collections::HashMap::new();
    let mut ctx = QualCtx {
        r: &checked.resolved,
        t: &checked.typed,
        gen_map: &empty_gen,
        must_finish: sink,
        source: checked.resolved.modules[checked.resolved.entry_module()].source,
        span: ker::span::Span::DUMMY,
        line: 1,
        decl_args: None,
    };
    let err = qualify_ty(&cap_ty, None, &mut ctx, &mut g)
        .expect_err("expected cap_type for parametric effect capability");
    assert_eq!(err.kind, "cap_type");
}

#[test]
fn adt_effect_row_arg_with_parametric_label_reports_parametric_effect() {
    let front = driver::load(
        "test.ker",
        "type Job[e] = Job(() -> Int ! e)\nfn go() -> Int { 1 }\n",
        &driver::no_loader,
    );
    let checked = driver::check_labels_off(front);
    assert!(checked.ok());
    let job_tid = checked
        .resolved
        .types
        .iter()
        .find(|t| t.name == "Job")
        .expect("Job type exists")
        .id;
    let throw_label = checked
        .resolved
        .effects
        .iter()
        .find(|e| !e.params.is_empty())
        .expect("prelude has a parametric effect")
        .label
        .clone();
    let row = Ty::RowExt(throw_label, vec![Ty::int()], Box::new(Ty::RowEmpty));
    let job_ty = Ty::Con(ker::types::TyCon::Adt(job_tid), vec![row]);
    let mut g = Graph::new();
    let sink = g.fresh();
    let empty_gen = std::collections::HashMap::new();
    let mut ctx = QualCtx {
        r: &checked.resolved,
        t: &checked.typed,
        gen_map: &empty_gen,
        must_finish: sink,
        source: checked.resolved.modules[checked.resolved.entry_module()].source,
        span: ker::span::Span::DUMMY,
        line: 1,
        decl_args: None,
    };
    let err = qualify_ty(&job_ty, None, &mut ctx, &mut g)
        .expect_err("expected parametric_effect for data type effect-row arg");
    assert_eq!(err.kind, "parametric_effect");
}
